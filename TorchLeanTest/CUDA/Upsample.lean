/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Batch
public import TorchLeanTest.Harness.Sequence

/-!
# Nearest-neighbour upsampling and pixel shuffle on CUDA

`nn.functional.upsampleNearest` and `nn.functional.pixelShuffle` are views, broadcasts and axis
swaps, so a CUDA session runs them with its existing entries. These checks:

* compare the value and the input pullback of each on a CPU session and on a CUDA session, word
  for word, at one and two spatial axes and behind a batch axis;
* check the upsampled values against the definition, output entry `o` reading input entry
  `o / factor` along each axis, and the pixel shuffle's against PyTorch's index map;
* train a decoder block, a DDPM-style U-Net up block
  (nearest upsampling, a 3 by 3 convolution with the default initialization, ReLU, a pixel shuffle,
  average pooling and a linear head), five Adam steps on CUDA and on the CPU: the losses agree to
  binary32 rounding and decrease.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Upsample
open TorchLean
open TorchLeanTest.Harness (isClose assertFloatArrayEq)

/-- An input entry: distinct small multiples of `1/8`. -/
def entry (i : List Nat) : Float :=
  Float.ofNat ((i.foldl (fun acc j => acc * 7 + j) 1 * 37) % 61) / 8 - 3

/-- The value and input pullback of `f` on a session of `device` (`Harness.Sequence.pullback`),
with the cotangent `v mod 9 - 4`, `v` the coordinates folded in base 3 from 2; entries repeat. -/
def onSession {s t : Shape} (device : Backend.Device)
    (f : Ops.Ref (m := SessionM Float) (α := Float) s →
      SessionM Float (Ops.Ref (m := SessionM Float) (α := Float) t)) :
    IO (Array Float × Array Float) :=
  Harness.Sequence.pullback device f
    (Tensor.ofCoordFn (s := s) fun i => entry (Shape.Coord.toList _ i))
    (Tensor.ofCoordFn fun i =>
      Float.ofNat ((Shape.Coord.toList _ i).foldl (fun acc j => acc * 3 + j) 2 % 9) - 4)

/-- `f` on the CPU and on CUDA: equal words of the value and of the pullback; the CPU value is
returned. -/
def same {s t : Shape} (label : String)
    (f : Ops.Ref (m := SessionM Float) (α := Float) s →
      SessionM Float (Ops.Ref (m := SessionM Float) (α := Float) t)) : IO (Array Float) := do
  let cpu ← onSession .cpu f
  let cuda ← onSession .cuda f
  assertFloatArrayEq s!"{label}: value" (FloatArray.mk cuda.1) (FloatArray.mk cpu.1)
  assertFloatArrayEq s!"{label}: input pullback" (FloatArray.mk cuda.2) (FloatArray.mk cpu.2)
  pure cpu.1

/-- Row-major coordinates of a shape. -/
def coords : List Nat → List (List Nat)
  | [] => [[]]
  | n :: rest => (List.range n).flatMap fun i => (coords rest).map (i :: ·)

/-- Upsampling `[2, 3, 3, 4]` by `(2, 3)` behind the batch axis and `[2, 5]` by `4` at one axis,
and the pixel shuffle of `[2, 8, 3, 2]` with factor 2. -/
def checkFunctional : IO Unit := do
  let up ← same "upsample (2, 3)" fun x =>
    nn.functional.upsampleNearest (leading := [2]) (channels := 3) [(3, 2), (4, 3)] x
  let want := (coords [2, 3, 6, 12]).map fun
    | [n, c, h, w] => entry [n, c, h / 2, w / 3]
    | _ => 0
  assertFloatArrayEq "upsample (2, 3): entries" (FloatArray.mk up) (FloatArray.mk want.toArray)
  discard <| same "upsample 4, one axis" fun x =>
    nn.functional.upsampleNearest (leading := []) (channels := 2) [(5, 4)] x
  let shuffled ← same "pixel shuffle 2" fun x =>
    nn.functional.pixelShuffle (leading := [2]) (channels := 2) (height := 3) (width := 2) 2 x
  let want := (coords [2, 2, 6, 4]).map fun
    | [n, c, h, w] => entry [n, c * 4 + (h % 2) * 2 + w % 2, h / 2, w / 2]
    | _ => 0
  assertFloatArrayEq "pixel shuffle 2: entries" (FloatArray.mk shuffled)
    (FloatArray.mk want.toArray)

/-- A U-Net up block: `[3, 2, 3, 3]`, nearest upsampling by 2, a 3 by 3 convolution to 4
channels, ReLU, a pixel shuffle back to one channel at `12 × 12`, 4 by 4 average pooling and a
linear head to 5 outputs. -/
def upBlock : nn.Builder (nn.Sequential [Batch.batchSize, 2, 3, 3] [Batch.batchSize, 5]) :=
  nn.Sequential![
    nn.upsampleNearest (channels := 2) [(3, 2), (3, 2)] (batchShape := [Batch.batchSize]),
    nn.conv ([6, 6] : Tensor Nat [2]) { outChannels := 4, kernel := ![3, 3], padLow := ![1, 1] }
      (batchShape := [Batch.batchSize]) (inChannels := 2),
    nn.op .relu,
    nn.pixelShuffle (channels := 1) (height := 6) (width := 6) 2 (batchShape := [Batch.batchSize]),
    nn.avgPool ([12, 12] : Tensor Nat [2]) { kernel := ![4, 4], stride := ![4, 4] }
      (batchShape := [Batch.batchSize]) (channels := 1),
    nn.op (.reshape (Shape.size_append_eq_size_append_singleton [Batch.batchSize] [1, 3, 3])),
    nn.linear 9 5 (batchShape := [Batch.batchSize])]

/-- The losses of five Adam steps of `upBlock` on `device`. -/
def trainUpBlock (device : Backend.Device) : IO (Array Float) := do
  let sample : Sample.Supervised Float [Batch.batchSize, 2, 3, 3] [Batch.batchSize, 5] :=
    { input := Harness.Model.pattern 5, target := Harness.Model.pattern 17 }
  let session ← (Trainer.create upBlock
    { backend := .maintained device, seed := 7, deterministic := true
      optimizer := optim.adam { lr := 0.01 } }).open
  let mut losses := #[]
  for _ in [0:5] do
    losses := losses.push (← session.step sample (loss := true))
  pure losses

/-- The up block trains on CUDA as on the CPU: losses within `1e-5` relative (the trainer computes
in binary32, whose sums ATen orders its own way), and the last below the first. -/
def checkUpBlock : IO Unit := do
  let cpu ← trainUpBlock .cpu
  let cuda ← trainUpBlock .cuda
  unless cpu.size == cuda.size && (cpu.zip cuda).all fun (a, b) => isClose a b 1e-6 1e-5 do
    throw <| IO.userError s!"U-Net up block: CUDA losses {cuda} against the CPU's {cpu}"
  unless cuda.back! < cuda[0]! do
    throw <| IO.userError s!"U-Net up block: the loss did not decrease: {cuda}"

/-- Run the checks of this file. -/
def run : IO Unit := do
  checkFunctional
  checkUpBlock

end TorchLeanTest.CUDA.Upsample

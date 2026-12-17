/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Image

/-!
# ResNet-20 of He et al. on CIFAR-10

`bench_resnet20` trains the CIFAR-10 network of He, Zhang, Ren and Sun (2016, Section 4.2) with
their recipe. The network is a `3 × 3` convolution into 16 channels, three stages of three basic
blocks at 16, 32 and 64 channels on grids of 32, 16 and 8, global average pooling and a linear
layer into the ten classes. A block is `conv, BN, ReLU, conv, BN` plus the shortcut, then a ReLU;
every convolution is `3 × 3` with padding 1 and no bias and is followed by batch normalization
(`nn.batchNorm`, momentum 0.1, eps `1e-5`), and the first block of the second and third stages
has stride 2. Its shortcut is option A: the input subsampled by 2 (`nn.avgPool` of a `1 × 1`
window with stride 2) with zero channels appended (`x - x`) to double the width.

The recipe: SGD with momentum 0.9 and weight decay `1e-4` on minibatches of 128, learning rate 0.1
divided by 10 at 32,000 and 48,000 updates, 64,000 updates on 45,000 training images (the first
45,000; He et al.'s 45k/5k split), the per-pixel mean of those images subtracted, 4-pixel zero
padding, random `32 × 32` crops and horizontal flips. The images are read from
`data/cifar10/cifar10_{train,test}_X_centered.npy`, which
`scripts/datasets/prepare_bench_data.py cifar10_centered` writes; the crops and flips
come from `--augment` as in `TorchLeanExamples.Bench.Image`.

It trains through `TorchLeanExamples.Bench.Image.runCIFAR`, whose recipe flags it takes over the
defaults above; the protocol flags are those of `CLI.Training.ReplayOptions`, and the test accuracy
over the 10,000 test images is logged every `--eval-every` updates and at the end.
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLeanExamples.Bench.ResNet20
open TorchLean

/-- The command's name. -/
def exeName : String := "bench_resnet20"

/-- A `3 × 3` convolution with padding 1 and no bias, of stride `stride`. -/
abbrev conv3 (outChannels stride : Nat) : nn.Conv.Config 2 :=
  { outChannels, kernel := ![3, 3], stride := ![stride, stride], padLow := ![1, 1], bias := false }

/-- Zeros of the input's shape, `x - x`, with no state. -/
def zerosLike (s : Shape) : nn.Sequential s s :=
  nn.Sequential.fromLayer <| nn.Layer.combineBranches "Zeros" (.id s) (.id s)
    fun {α} _ _ {m} _ _ a b => Ops.apply (m := m) (α := α) (.sub (s := s)) (a, b, ())

/-- `conv3 c stride` then batch normalization, from `c₀` channels on an `n × n` grid to `c` on
`n' × n'`. -/
def convBN (batch c₀ c n n' stride : Nat)
    (h : (conv3 c stride).convOutputSpatial ([n, n] : Tensor Nat [2]) =
      ([n', n'] : Tensor Nat [2])) :
    nn.Builder (nn.Sequential [batch, c₀, n, n] [batch, c, n', n']) := do
  let conv ← nn.conv ([n, n] : Tensor Nat [2]) (conv3 c stride) [batch] (inChannels := c₀)
    (outSpatial := ([n', n'] : Tensor Nat [2]))
    (hOut := h)
  let norm ← nn.batchNorm (channels := c) ([n', n'] : Tensor Nat [2]) (batchShape := [batch])
  pure (nn.compose![conv, norm])

/-- A basic block that keeps `c` channels on an `n × n` grid, with the identity shortcut. -/
def block (batch c n : Nat)
    (h : (conv3 c 1).convOutputSpatial ([n, n] : Tensor Nat [2]) = ([n, n] : Tensor Nat [2])) :
    nn.Builder (nn.Sequential [batch, c, n, n] [batch, c, n, n]) := do
  let first ← convBN batch c c n n 1 h
  let relu ← nn.activation (s := [batch, c, n, n]) .relu
  let second ← convBN batch c c n n 1 h
  let out ← nn.activation (s := [batch, c, n, n]) .relu
  pure (nn.compose![nn.addBranches (nn.compose![first, relu, second]) (.id _), out])

/-- The first block of a stage that doubles `c` channels on an `n × n` grid to `c + c` on `m × m`,
with the option-A shortcut. -/
def downBlock (batch c n m : Nat)
    (h₁ : (conv3 (c + c) 2).convOutputSpatial ([n, n] : Tensor Nat [2]) = ([m, m] : Tensor Nat [2]))
    (h₂ : (conv3 (c + c) 1).convOutputSpatial ([m, m] : Tensor Nat [2]) = ([m, m] : Tensor Nat [2]))
    (hPool : ({ kernel := ![1, 1], stride := ![2, 2] } : Shape.Window 2).poolOutputSpatial
      ([n, n] : Tensor Nat [2]) false = ([m, m] : Tensor Nat [2])) :
    nn.Builder (nn.Sequential [batch, c, n, n] [batch, c + c, m, m]) := do
  let first ← convBN batch c (c + c) n m 2 h₁
  let relu ← nn.activation (s := [batch, c + c, m, m]) .relu
  let second ← convBN batch (c + c) (c + c) m m 1 h₂
  let pool ← nn.avgPool (channels := c) ([n, n] : Tensor Nat [2])
    { kernel := ![1, 1], stride := ![2, 2] } [batch]
  have hShape : [batch] ++ Shape.dim c
      ((({ kernel := ![1, 1], stride := ![2, 2] } : Shape.Window 2).poolOutputSpatial
        ([n, n] : Tensor Nat [2]) false).to Shape) = [batch, c, m, m] := by
    rw [hPool]; rfl
  let pool : nn.Sequential [batch, c, n, n] [batch, c, m, m] := hShape ▸ pool
  let shortcut : nn.Sequential [batch, c, n, n] [batch, c + c, m, m] :=
    nn.concatBranches (batchShape := [batch]) (s := [m, m]) pool
      (nn.compose![pool, zerosLike [batch, c, m, m]])
  let out ← nn.activation (s := [batch, c + c, m, m]) .relu
  pure (nn.compose![nn.addBranches (nn.compose![first, relu, second]) shortcut, out])

/-- ResNet-20 on minibatches of `batch` images of `3 × 32 × 32`. -/
def model (batch : Nat) : nn.Builder (nn.Sequential [batch, 3, 32, 32] [batch, 10]) := do
  let stem ← convBN batch 3 16 32 32 1 (by rfl)
  let stemRelu ← nn.activation (s := [batch, 16, 32, 32]) .relu
  let s1a ← block batch 16 32 (by rfl)
  let s1b ← block batch 16 32 (by rfl)
  let s1c ← block batch 16 32 (by rfl)
  let s2a ← downBlock batch 16 32 16 (by rfl) (by rfl) (by rfl)
  let s2b ← block batch 32 16 (by rfl)
  let s2c ← block batch 32 16 (by rfl)
  let s3a ← downBlock batch 32 16 8 (by rfl) (by rfl) (by rfl)
  let s3b ← block batch 64 8 (by rfl)
  let s3c ← block batch 64 8 (by rfl)
  let pool ← nn.globalAvgPool (channels := 64) ([8, 8] : Tensor Nat [2]) (batchShape := [batch])
  let head ← nn.linear 64 10 [batch]
  pure (nn.compose![stem, stemRelu, s1a, s1b, s1c, s2a, s2b, s2c, s3a, s3b, s3c, pool, head])

/-- Parse the command's flags: He et al.'s recipe as `Image.Flags` (SGD with momentum 0.9 and
coupled weight decay `1e-4`, learning rate 0.1 divided by 10 at `--decay-at` and
`--decay-again-at`, the centred images, the first `--train-rows` training images, the test
accuracy every `--eval-every` updates), and the other flags of `TorchLeanExamples.Bench.Image`
(those of `CLI.Training.RecipeOptions` among them) over these defaults. -/
def parse (args : List String) : Except String (Image.Flags × List String) := do
  if CLI.isFlagPresent args "milestones" then
    throw s!"{exeName}: the decays are --decay-at and --decay-again-at, not --milestones"
  let (first, args) ← CLI.takePositiveNatFlag args exeName "decay-at" (default := 32000)
  let (second, args) ← CLI.takePositiveNatFlag args exeName "decay-again-at" (default := 48000)
  let (evalEvery, args) ← CLI.takePositiveNatFlag args exeName "eval-every" (default := 2000)
  let (trainRows, args) ← CLI.takePositiveNatFlag args exeName "train-rows" (default := 45000)
  Image.parseOver exeName
    { dataDir := "data", batch := 128, trainRows := some trainRows, centered := true
      recipe :=
        { lr := 0.1, momentum := some 0.9, weightDecay := 1e-4, milestones := [first, second] }
      evalEvery? := some evalEvery, protocol := {} }
    args

/-- `bench_resnet20`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})")
    (Image.runCIFAR exeName model) pure

end TorchLeanExamples.Bench.ResNet20

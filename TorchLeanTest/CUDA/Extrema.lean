/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Replay
public import TorchLeanTest.Harness.Sequence

/-!
# Maxima, minima and top-k masks along an axis on CUDA

`Op.reduce .max` and `.min` along one axis have a CUDA entry (`Buffer.extremumAxis`), and the
top-k mask (`Buffer.topkMaskByRow`) is one stable sort per row. These checks compare, on a CPU
session (the rule) and on a CUDA session:

* the maximum and the minimum along each axis of a `[3, 4, 5]` tensor with ties, NaNs and both
  zeros, kept or not, and their input pullbacks, word for word;
* `nn.functional.normalize` along each axis, whose detached scale is that maximum of the
  magnitudes, value and input pullback within `1e-12` relative (its sums of squares run in ATen's
  order on CUDA);
* the top-k mask of rows with ties, NaNs, both zeros and `k` from `0` to past the row length, word
  for word, on rows of 7 and of 1500 entries (2.25 million pairs per row for a kernel that compared
  every pair);
* both native calls inside a replay region: the replay captures them and later regions give the
  eager bits (`Replay.compare`'s check).

`Op.reduce .max` has a CUDA entry, so `nn.functional.normalize` and the RMS scale take one maximum
reduction, not a top-1 mask.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Extrema
open TorchLean

open TorchLean.LibTorch

/-- An entry of the `[3, 4, 5]` test input: small multiples of `1/4` with repeats, a NaN at two
coordinates, and `0` and `-0` in one fiber of every axis. -/
def entry (i : List Nat) : Float :=
  match i with
  | [0, 1, 2] | [2, 3, 0] => 0.0 / 0.0
  | [1, 2, _] => if i.getLast! % 2 == 0 then 0 else -0.0
  | _ => Float.ofNat ((i.foldl (fun acc j => acc * 5 + j) 3) % 6) / 4 - 0.5

/-- The words of a float array. -/
def wordsOf (xs : Array Float) : Array UInt64 := xs.map (·.toBits)

/-- The value and input pullback of `f` on the test input, on a session of `device`
(`Harness.Sequence.pullback`), with the cotangent `v mod 7 - 3`, `v` the coordinates folded in base
3 from 1; entries repeat, so it shows a pullback sent to a wrong entry where the two values
differ. -/
def onSession {t : Shape} (device : Backend.Device)
    (f : Ops.Ref (m := SessionM Float) (α := Float) [3, 4, 5] →
      SessionM Float (Ops.Ref (m := SessionM Float) (α := Float) t)) :
    IO (Array Float × Array Float) :=
  Harness.Sequence.pullback device f
    (Tensor.ofCoordFn (s := [3, 4, 5]) fun i => entry (Shape.Coord.toList _ i))
    (Tensor.ofCoordFn fun i =>
      Float.ofNat ((Shape.Coord.toList _ i).foldl (fun acc j => acc * 3 + j) 1 % 7) - 3)

/-- `f` on a CPU and a CUDA session: equal words of the value and of the input pullback, NaNs
compared after both sides are canonicalized, so a NaN must stand where the CPU has one but its
payload may differ. -/
def same {t : Shape} (label : String)
    (f : Ops.Ref (m := SessionM Float) (α := Float) [3, 4, 5] →
      SessionM Float (Ops.Ref (m := SessionM Float) (α := Float) t)) : IO Unit := do
  let cpu ← onSession .cpu f
  let cuda ← onSession .cuda f
  let canonical := fun (xs : Array Float) => xs.map fun v => if v.isNaN then (0.0 / 0.0) else v
  unless wordsOf (canonical cuda.1) == wordsOf (canonical cpu.1) do
    throw <| IO.userError s!"{label}: value {cuda.1} against the CPU's {cpu.1}"
  unless wordsOf (canonical cuda.2) == wordsOf (canonical cpu.2) do
    throw <| IO.userError s!"{label}: input pullback {cuda.2} against the CPU's {cpu.2}"

/-- `f` on a CPU and a CUDA session: the same NaNs, and every other entry of the value and of the
input pullback within `1e-12` relative. `normalize`'s sums of squares run in ATen's order on CUDA
and in the left fold on the CPU, so their words can differ. -/
def near {t : Shape} (label : String)
    (f : Ops.Ref (m := SessionM Float) (α := Float) [3, 4, 5] →
      SessionM Float (Ops.Ref (m := SessionM Float) (α := Float) t)) : IO Unit := do
  let cpu ← onSession .cpu f
  let cuda ← onSession .cuda f
  let close := fun (a b : Array Float) => a.size == b.size && (a.zip b).all fun (x, y) =>
    (x.isNaN && y.isNaN) || Harness.isClose x y 1e-300 1e-12
  unless close cuda.1 cpu.1 && close cuda.2 cpu.2 do
    throw <| IO.userError s!"{label}: CUDA {cuda} against the CPU's {cpu}"

/-- The maximum and the minimum along each axis, kept or not, and `normalize` along each axis. -/
def checkReductions : IO Unit := do
  have hall : ∀ d : Fin (Shape.rank [3, 4, 5]), 0 < Shape.extent [3, 4, 5] d := by decide
  for axis in List.finRange (Shape.rank [3, 4, 5]) do
    let a := axis.val
    have hpos : ∀ d ∈ [axis], 0 < Shape.extent [3, 4, 5] d := fun d _ => hall d
    for keepdim in [false, true] do
      same s!"maximum along axis {a}, keepdim {keepdim}" fun x =>
        Ops.apply (.reduce .max [axis] keepdim fun _ => hpos) (x, ())
      same s!"minimum along axis {a}, keepdim {keepdim}" fun x =>
        Ops.apply (.reduce .min [axis] keepdim fun _ => hpos) (x, ())
    near s!"normalize along axis {a}" fun x => nn.functional.normalize x axis

/-- The top-k mask of `rows` rows of `cols` entries on the host (`MoE.topkMaskVec` of each row). -/
def hostMask (xs : Array Float) (rows cols k : Nat) : Array Float := Id.run do
  let mut out := #[]
  for r in [0:rows] do
    let row : Fin cols → Float := fun j => xs[r * cols + j.val]!
    for i in List.finRange cols do
      out := out.push (if MoE.isKept k row i then 1 else 0)
  return out

/-- The CUDA top-k mask against the host's, on rows with ties, NaNs and both zeros. -/
def checkTopk : IO Unit := do
  for (rows, cols) in [(4, 7), (3, 1500)] do
    let xs := Array.ofFn fun i : Fin (rows * cols) =>
      if i.val % 97 == 13 then 0.0 / 0.0
      else if i.val % 11 == 4 then -0.0
      else Float.ofNat (i.val * 7919 % 23) / 4 - 2
    let b ← Buffer.ofFloatArrayIO (FloatArray.mk xs)
    for k in [0, 1, 2, 6, 7, 8, cols + 3] do
      let got := (← Buffer.toFloatArrayIO
        (Buffer.topkMaskByRow b rows.toUInt32 cols.toUInt32 k.toUInt32)).data
      unless wordsOf got == wordsOf (hostMask xs rows cols k) do
        throw <| IO.userError s!"top-k mask: rows of {cols}, k = {k}: differs from MoE.isKept"

/-- A region of a top-1 mask and a maximum along an axis, eagerly and in `replay`: whether the
replay stands and gives the eager bits. -/
def compareRegion (replay : Replay) (step : Nat) : IO Bool := do
  let input := Replay.values 4096 fun i => Float.sin (i.toFloat * 0.37 + step.toFloat)
  let calls := fun (x : Buffer) => do
    let mask ← Replay.now (Buffer.topkMaskByRow x 64 64 1)
    let largest ← Replay.now (Buffer.extremumAxis (Buffer.abs x) 64 64 1 true)
    pure (mask, largest)
  let (mask, largest) ← calls (← Buffer.ofFloatArrayIO input)
  let expected := (← Replay.bits mask) ++ (← Replay.bits largest)
  let x ← Buffer.ofFloatArrayIO input
  replay.begin
  let (mask, largest) ← calls x
  let stands ← replay.finish
  pure (stands && (← Replay.bits mask) ++ (← Replay.bits largest) == expected)

/-- Six regions: the first records and captures, the others replay with the eager bits. -/
def checkReplay : IO Unit := do
  let replay ← Replay.new
  let mut same := true
  for step in [0:6] do
    same := same && (← compareRegion replay step)
  let stats ← replay.stats
  unless same && stats.captures == 1 && stats.replays == 5 && stats.divergences == 0 do
    throw <| IO.userError s!"top-k mask and maximum: a replayed region differs or did not \
      replay: {repr stats}"

/-- Run the checks of this file. -/
def run : IO Unit := do
  checkReductions
  checkTopk
  checkReplay

end TorchLeanTest.CUDA.Extrema

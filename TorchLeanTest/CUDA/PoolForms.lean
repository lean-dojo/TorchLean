/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Graph

/-!
# Every pooling window on CUDA

The CUDA pool entries take the whole `Shape.Window` of a pool, ceil mode and an average's
`count_include_pad`. For one and two spatial axes behind `[]` and `[2]`, these checks run
`nn.functional.pool` (maximum, average with and without counted padding) and
`nn.functional.smoothMaxPool` on a CPU session, whose value is the rule's (`Tensor.pool`), and on a
CUDA session, and compare every word of the value and of the input pullback for the cotangent of the
value itself. The windows are the forms PyTorch's pools take beyond the floor-mode symmetric ones
(ceil mode, dilation, an average that does not count padding) and the forms they do not take
(padding that differs before and after an axis, a dilated average), so a CUDA session runs every
such pool (without an entry its first forward fails with `kernel selection failed for pool`).

The inputs are distinct multiples of `2^-8` of small magnitude, so every window sum is exact in
binary64 and the words do not depend on the order of the additions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.PoolForms
open TorchLean

/-- A pool form: its window over two spatial axes, its input extents and ceil mode. -/
structure Form where
  name : String
  window : Shape.Window 2
  spatial : Tensor Nat [2]
  ceilMode : Bool := false

/-- The forms: ceil mode, dilation, padding that differs before and after an axis, and all of
them at once. -/
def forms : List Form := [
  { name := "floor, padded", spatial := Tensor.from (#[5, 6] : Array Nat),
    window := { kernel := ![3, 2], stride := ![2, 2], padLow := ![1, 1] } },
  { name := "ceil mode", spatial := Tensor.from (#[5, 6] : Array Nat), ceilMode := true,
    window := { kernel := ![2, 3], stride := ![2, 2], padLow := ![1, 1] } },
  { name := "dilation 2", spatial := Tensor.from (#[6, 7] : Array Nat),
    window := { kernel := ![2, 3], stride := ![1, 2], padLow := ![1, 1], dilation := ![2, 2] } },
  { name := "asymmetric padding", spatial := Tensor.from (#[5, 6] : Array Nat),
    window := { kernel := ![3, 3], stride := ![2, 1], padLow := ![1, 0], padHigh := ![0, 1] } },
  { name := "asymmetric, dilated, ceil", spatial := Tensor.from (#[6, 5] : Array Nat),
    ceilMode := true,
    window :=
      { kernel := ![3, 2], stride := ![2, 2], padLow := ![0, 1], padHigh := ![1, 0],
        dilation := ![2, 1] } }]

/-- The pools of a form: maximum, average counting padding, average without it, smooth maximum. -/
inductive Kind
  | max | avg (countIncludePad : Bool) | smooth
  deriving Repr

/-- The value and the input pullback of a pool of `form` on a session of `device`, behind
`lead`. -/
def poolOf (form : Form) (kind : Kind) (lead : Shape) (device : Backend.Device) :
    IO (Array Float × Array Float) := do
  let inSpatial : Tensor Nat [2] := form.spatial
  let session ← Session.create (α := Float) { backend := .maintained device }
  let x ← session.input (Tensor.ofCoordFn (s := lead ++ (2 :: Tensor.to inSpatial (List Nat)))
    fun i => Float.ofNat (((Shape.Coord.toList _ i).foldl (fun acc j => acc * 7 + j) 0 * 1237) %
      4001) / 256 - 8)
    (requiresGrad := true)
  let y ← (match kind with
    | .max => nn.functional.pool (m := SessionM Float) (α := Float) (leadingShape := lead)
        (inSpatial := inSpatial) .max form.window x form.ceilMode
    | .avg counted => nn.functional.pool (m := SessionM Float) (α := Float)
        (leadingShape := lead) (inSpatial := inSpatial) (.avg counted) form.window x
        form.ceilMode
    | .smooth => nn.functional.smoothMaxPool (m := SessionM Float) (α := Float)
        (leadingShape := lead) (inSpatial := inSpatial) form.window x 4 form.ceilMode).run session
  let value ← session.getValue y
  let grads ← session.backwardDenseAll y value
  pure (Tensor.toArray value, Tensor.toArray (← Session.grad grads x))

/-- The words of `got` and `want` agree, or, for the smooth maximum, which ATen's `exp` and `log`
compute, each entry is within `1e-12`. -/
def compare (label : String) (exact : Bool) (got want : Array Float) : IO Unit := do
  if exact then
    Harness.assertFloatArrayEq label (FloatArray.mk got) (FloatArray.mk want)
  else
    unless got.size == want.size &&
        (got.zip want).all fun (a, e) => Harness.isClose a e 1e-12 1e-12 do
      throw <| IO.userError s!"{label}: {got} against the CPU's {want}"

/-- Every form and pool behind `[]` and `[2]`: the CUDA value and input pullback against the CPU
session's. -/
def checkForms : IO Unit := do
  for form in forms do
    for kind in [Kind.max, .avg true, .avg false, .smooth] do
      for lead in ([[], [2]] : List Shape) do
        let cpu ← poolOf form kind lead .cpu
        let cuda ← poolOf form kind lead .cuda
        let exact := match kind with | .smooth => false | _ => true
        let label := s!"pool {repr kind} {form.name} behind {lead}"
        compare s!"{label}: value" exact cuda.1 cpu.1
        compare s!"{label}: input pullback" exact cuda.2 cpu.2

/-- Run the checks of this file. -/
def run : IO Unit := checkForms

end TorchLeanTest.CUDA.PoolForms

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Trainer
public import TorchLeanTest.Harness

/-!
# Native float conversion

`run` checks that `ofFloat` on `Float32` at round-to-nearest, which goes through the native
binary64 to binary32 conversion, rounds 0.1 up to the bit pattern `0x3DCCCCCD`. It also checks that
`Verification.inputBoxFromFloat` contains the ball it is given where rounding to nearest would lose
it: around `0.3`, whose binary64 spacing is `2⁻⁵⁴`, the binary64 box of radius `2⁻⁵⁶` has `0.3`
strictly inside, although `0.3 ± 2⁻⁵⁶` rounds to `0.3`, and the binary32 box of radius `2⁻³⁰`, well
below the binary32 spacing `2⁻²⁵` there, contains `[0.3 - 2⁻³⁰, 0.3 + 2⁻³⁰]`.
-/

@[expose] public section

open FloatLib.Floats.Formats.BinaryInterchange (Model)

namespace TorchLeanTest
open TorchLean
open TorchLeanTest.Harness (expect)
namespace Floats.DirectedConversion

/-- The binary32 word of a native conversion. -/
def word (x : Float) (mode : Model.IEEERoundingMode) : UInt32 :=
  (ofFloat (α := Float32) x mode).toBits

/-- Run the native conversion check and the checks of the outward input boxes. -/
def run : IO Unit := do
  expect "native RN(0.1) rounds up" (word 0.1 .nearest == 0x3DCCCCCD)
  let center : Tensor Float [1] := Tensor.full [1] 0.3
  let tiny := Float.scaleB 1 (-56)
  let box64 : CROWN.FlatBox Float := Verification.inputBoxFromFloat center tiny
  expect "the binary64 box of radius 2⁻⁵⁶ around 0.3 has 0.3 inside"
    (box64.box.lo.toArray.size == 1 && box64.box.lo.toArray.all (· < 0.3) &&
      box64.box.hi.toArray.all (· > 0.3))
  let small := Float.scaleB 1 (-30)
  let box32 : CROWN.FlatBox Float32 := Verification.inputBoxFromFloat center small
  expect "the binary32 box of radius 2⁻³⁰ around 0.3 contains the ball"
    (box32.box.lo.toArray.size == 1 && box32.box.lo.toArray.all (·.toFloat ≤ 0.3 - small) &&
      box32.box.hi.toArray.all (·.toFloat ≥ 0.3 + small))

end Floats.DirectedConversion
end TorchLeanTest

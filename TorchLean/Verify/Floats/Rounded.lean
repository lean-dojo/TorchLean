/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Error
public import FloatLib.Floats.Formats.Flocq

/-!
# Rounded reals of a binary format (`Rounded`)

`Rounded format` specializes FloatLib's `NF` to the precision and gradual-underflow grid of a binary
format, with no upper exponent bound. Each arithmetic operation rounds its real result to this grid,
and `max` and `min` select an operand without rounding it. The type stores a real value with no
representability invariant, so round an input with `NF.ofReal`: the stored `1 + 2^-24` of
`Rounded .binary32` lies halfway between two binary32 neighbors, its negation and absolute value
round to `-1` and `1`, and its maximum with itself is `1 + 2^-24`.

The grid is Flocq's FLT grid `Model.fexpOf format`. At `FloatFormat.binary32` it has 24
significant bits down to the subnormal spacing `2^-149`. `nearestEven` makes each step
IEEE 754-2019's roundTiesToEven (4.3.1), and the rounding is FloatLib's `Model.roundAt format`.
The missing upper bound shows in `2^127 + 2^127`, which is `2^128` in `Rounded .binary32` and
overflows to `+∞` in binary32.

The rounding theorems come straight from FloatLib: `Model.abs_roundAt_sub_le format` bounds one
rounding step, and `round_nearestEven_computed` gives its mantissa/exponent form. `Rounded.val_add`
and its siblings read an operation of `Rounded format` as `Model.roundAt format` of the real
operation on the values, `Rounded.val_ofReal` reads every operation that `NF.ofReal` defines that
way, and `Rounded.roundAt_roundAt` says rounding the result of a rounding changes nothing. Bit-level
encodings and exceptional values (infinities, NaNs) belong to `ExecFloat.Binary`, and
`IEEE754.toRounded` reads a finite configured value of the format, given its finiteness proof, as a
rounded real.
-/

@[expose] public section

open FloatLib.Numerics FloatLib.Floats.Formats.Flocq
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean

/-- Rounded-real arithmetic on the grid of `format`, without an upper exponent bound. -/
abbrev Rounded (format : FloatFormat) : Type := NF binaryRadix (Model.fexpOf format) nearestEven

namespace Rounded

/-- Rounding `0` is exact. -/
@[simp] theorem val_zero (format : FloatFormat) : (0 : Rounded format).val = 0 :=
  Model.roundAt_zero format

/-- Rounding `1` is exact. -/
theorem val_one (format : FloatFormat) : (1 : Rounded format).val = 1 :=
  Model.roundAt_one format

variable {format : FloatFormat}

/-- A real enters the grid by one rounding. The operations that `TorchLean.NF` defines through
`NF.ofReal`, such as `+` and `exp`, round their real result this way; `max` and `min` select an
operand (`val_max`, `val_min`). -/
theorem val_ofReal (x : ℝ) : (NF.ofReal x : Rounded format).val = Model.roundAt format x := rfl

/-- A sum rounds the real sum of the values once. -/
theorem val_add (a b : Rounded format) : (a + b).val = Model.roundAt format (a.val + b.val) := rfl

/-- A difference rounds the real difference of the values once. -/
theorem val_sub (a b : Rounded format) : (a - b).val = Model.roundAt format (a.val - b.val) := rfl

/-- A product rounds the real product of the values once. -/
theorem val_mul (a b : Rounded format) : (a * b).val = Model.roundAt format (a.val * b.val) := rfl

/-- A quotient rounds the real quotient of the values once. -/
theorem val_div (a b : Rounded format) : (a / b).val = Model.roundAt format (a.val / b.val) := rfl

/-- A negation rounds the negated value once. The rounding is exact at a value on the grid, such as
one from `NF.ofReal`. -/
theorem val_neg (a : Rounded format) : (-a).val = Model.roundAt format (-a.val) := rfl

/-- The exponential rounds the real exponential of the value once. -/
theorem val_exp (a : Rounded format) :
    (MathFunctions.exp a).val = Model.roundAt format (Real.exp a.val) := rfl

/-- The square root rounds the real square root of the value once. -/
theorem val_sqrt (a : Rounded format) :
    (MathFunctions.sqrt a).val = Model.roundAt format √a.val := rfl

/-- The absolute value rounds the real absolute value of the value once. The rounding is exact at a
value on the grid (`roundAt_abs_roundAt`). -/
theorem val_abs (a : Rounded format) :
    (MathFunctions.abs a).val = Model.roundAt format |a.val| := rfl

/-- The order of `Rounded format` is the order of the values, so `max` selects the larger value. -/
theorem val_max (a b : Rounded format) : (max a b).val = max a.val b.val :=
  Monotone.map_max fun _ _ h => h

/-- The order of `Rounded format` is the order of the values, so `min` selects the smaller value. -/
theorem val_min (a b : Rounded format) : (min a b).val = min a.val b.val :=
  Monotone.map_min fun _ _ h => h

/-- The result of a rounding is on the grid, so rounding it again leaves it. -/
theorem roundAt_roundAt (x : ℝ) :
    Model.roundAt format (Model.roundAt format x) = Model.roundAt format x :=
  Model.roundAt_of_genericFormat format (Model.genericFormat_roundAt format x)

/-- The absolute value of the result of a rounding is on the grid, so rounding it leaves it. -/
theorem roundAt_abs_roundAt (x : ℝ) :
    Model.roundAt format |Model.roundAt format x| = |Model.roundAt format x| :=
  Model.roundAt_of_genericFormat format
    ((genericRepresentable_abs_iff _).2 (Model.genericFormat_roundAt format x))

end Rounded

end TorchLean

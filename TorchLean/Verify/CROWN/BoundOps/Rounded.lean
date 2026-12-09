/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.Rounded
public import TorchLean.Tensor.NF
public import TorchLean.Verify.CROWN.BoundOps.Interval
public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Constants

/-!
# Bound-propagation instances for `Rounded format`

`BoundOps`, `LawfulBoundOps`, `NonlinearBoundOps` and `LawfulNonlinearBoundOps` instances for the
rounded reals `Rounded format` of every binary format. Each applies the outward-rounding
construction of `TorchLean.Verify.CROWN.BoundOps.Interval` at the rounder of the format: the exact
real operation or transfer, with lower endpoints rounded down and upper endpoints rounded up to the
grid of the format.

Because `Rounded format` holds a real number, the arithmetic instances are `noncomputable` and
serve proofs only. At `Rounded .binary32` they let a proof state soundness for float32 semantics
without mentioning Lean's `Float`.

`Rounded format` has the precision and gradual underflow of the format with an unbounded exponent:
no overflow, infinities or NaNs. The nonlinear bounds use `Real.exp` and other real functions, so
results here hold for this proof model and say nothing about overflow on hardware.
-/

@[expose] public section

open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Floats.Interval (formatRounder)

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

namespace TorchLean.CROWN

variable {format : FloatFormat}

/-- Exact real endpoint arithmetic rounded outward to the grid of the format. -/
noncomputable instance : BoundOps (Rounded format) :=
  .outward (formatRounder binaryRadix (Model.fexpOf format))

/--
The endpoint operations enclose exact real arithmetic, and `1` is a value of every format. Sound
rounded CROWN statements over `Rounded format` use these laws.
-/
noncomputable instance : LawfulBoundOps (Rounded format) :=
  .outward (formatRounder binaryRadix (Model.fexpOf format)) <| by
    simpa using Model.toReal_genericFormat_of_isFinite (Model.posOne format)
      (Model.isFinite_posOne format)

/-- Exact real nonlinear transfers rounded outward to the grid of the format. -/
noncomputable instance : NonlinearBoundOps (Rounded format) :=
  .outward (formatRounder binaryRadix (Model.fexpOf format))

/-- The nonlinear transfers enclose the real functions they bound. -/
instance : LawfulNonlinearBoundOps (Rounded format) :=
  .outward (formatRounder binaryRadix (Model.fexpOf format)) _

end TorchLean.CROWN

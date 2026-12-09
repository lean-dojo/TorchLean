/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Exact
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public import FloatLib.Floats.Formats.BinaryInterchange.Model.ERealSemantics
import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.NaN
import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Saturating

/-!
# The four standard floating formats

`TorchLean.Precision` names the four formats a run can compute in, binary32, binary64, binary16
and bfloat16, whichever arithmetic carries them. Each is its FloatLib descriptor
(`Precision.format`), which IR element types, configured binary scalars and encoded CUDA buffers
use too, and its size and exact embeddings are read from the descriptor. The native tape tag of a
precision (`Precision.dtype`) and the tag's native code (`LibTorch.DType.code`) belong to the CUDA
boundary, `TorchLean.CUDA.LibTorch.Buffer`, and the native formats of emitted kernels,
`Kernel.CUDA.Format`, are two of the precisions (`Kernel.CUDA.Format.precision`).
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat Model)

/-- Whether every value of the binary format `narrow` is a value of `wide`, so that converting
from `narrow` to `wide` is exact. `wide` extends `narrow` (`FloatFormat.Extends`: at least
`narrow`'s fraction bits, a least subnormal exponent at most `narrow`'s and a largest finite value
at least `narrow`'s), and `wide` has infinities, NaNs and a negative zero when `narrow` has them.
For an IEEE `wide`, `cast_exact_of_formatEmbedsIn` proves FloatLib's cast exact. For another
`wide`, such as `e4m3`, which embeds in itself, no theorem here states it: FloatLib's results on
the exactness and finiteness of a cast between extending formats assume an IEEE destination. -/
def formatEmbedsIn (narrow wide : FloatFormat) : Bool :=
  decide (narrow.Extends wide) && (!narrow.supportsInfinity || wide.supportsInfinity) &&
    (!narrow.supportsNaN || wide.supportsNaN) &&
    (!narrow.supportsSignedZero || wide.supportsSignedZero)

/-- A format that `narrow` embeds in extends it, so FloatLib's results on `FloatFormat.Extends`
apply. -/
theorem extends_of_formatEmbedsIn {narrow wide : FloatFormat}
    (h : formatEmbedsIn narrow wide = true) : narrow.Extends wide := by
  simp only [formatEmbedsIn, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1

open FloatLib.Floats.Formats.BinaryInterchange.Model in
/-- Cast into an IEEE format that `narrow` embeds in, in any rounding direction, every value of
`narrow` keeps its extended real value and its sign: a finite value its real value, a zero and an
infinity their sign, and a NaN stays a NaN of the same sign. Only a NaN payload can change. -/
theorem cast_exact_of_formatEmbedsIn {narrow wide : FloatFormat}
    (h : formatEmbedsIn narrow wide = true) (hwide : wide.isIEEE = true) (x : Model narrow)
    (mode : Model.IEEERoundingMode) :
    toEReal? (cast narrow wide x mode) = toEReal? x ∧
      signBit (cast narrow wide x mode) = signBit x := by
  have hext := extends_of_formatEmbedsIn h
  have hencoding := ((FloatFormat.isIEEE_eq_true_iff wide).mp hwide).1
  by_cases hnan : isNaN x = true
  · rw [cast_of_isNaN x hnan mode]
    have hresult := isNaN_propagatedNaN wide (signBit x) (nanPayload x) (by simp [hencoding])
    refine ⟨?_, by simp [propagatedNaN, hencoding]⟩
    rw [(toEReal?_eq_none_iff_isNaN_eq_true _).2 hresult,
      (toEReal?_eq_none_iff_isNaN_eq_true _).2 hnan]
  by_cases hinf : isInfinite x = true
  · rw [cast_of_isInfinite hinf mode, nativeOverflow_eq_signedInf_of_isIEEE wide hwide]
    have hsupports := FloatFormat.supportsInfinity_eq_true_of_isIEEE wide hwide
    cases hsign : signBit x <;>
      simp [toEReal?, hinf, hsign, hsupports, isNaN_eq_false_of_isInfinite_eq_true _ hinf]
  have hx := isFinite_eq_true_of_isNaN_eq_false_of_isInfinite_eq_false x
    (Bool.eq_false_of_not_eq_true hnan) (Bool.eq_false_of_not_eq_true hinf)
  have hfinite := isFinite_cast_of_extends hext hwide mode hx
  have hvalue := cast_exact_of_extends hext hwide mode hx
  refine ⟨?_, ?_⟩
  · rw [toEReal?_eq_some_toReal_of_isFinite_eq_true _ hfinite,
      toEReal?_eq_some_toReal_of_isFinite_eq_true _ hx, hvalue]
  cases hzero : isZero x
  · have hne : toReal x ≠ 0 := fun h0 => by
      simp [(isZero_eq_true_iff_toReal_eq_zero x hx).2 h0] at hzero
    rcases lt_or_gt_of_ne hne with hneg | hpos
    · rw [signBit_eq_true_of_toReal_neg (hvalue ▸ hneg), signBit_eq_true_of_toReal_neg hneg]
    · rw [signBit_eq_false_of_toReal_pos hfinite (hvalue ▸ hpos),
        signBit_eq_false_of_toReal_pos hx hpos]
  · rw [cast_of_isZero mode hzero, signBit_zero,
      FloatFormat.supportsSignedZero_eq_true_of_isIEEE wide hwide, Bool.and_true]

/--
The floating-point format a run computes in. `native` arithmetic uses Lean's `Float32` or `Float`,
or TorchLean's `Half` or `BFloat16`, on the CPU and the same device format on CUDA; `ieee` uses
FloatLib's software format of the same width. `complex` arithmetic is binary32 only.

It is not the kernel's `TorchLean.Kernel.ScalarFormat`, which says how a scalar type's values are
represented in emitted CUDA code (a native `float` or `double`, or a configured binary format in
software) and has no native binary16 or bfloat16; this type names one of four run formats,
whichever arithmetic carries it.
-/
inductive Precision where
  /-- IEEE binary32, PyTorch's `float32`. -/
  | binary32
  /-- IEEE binary64, PyTorch's `float64`. -/
  | binary64
  /-- IEEE binary16, PyTorch's `float16`. -/
  | binary16
  /-- Bfloat16: binary32's exponent range with 8 significand bits. -/
  | bfloat16
  deriving Repr, DecidableEq

namespace Precision

/-- The FloatLib descriptor of a format. -/
def format : Precision → FloatFormat
  | .binary32 => .binary32
  | .binary64 => .binary64
  | .binary16 => .binary16
  | .bfloat16 => .bfloat16

/-- Stable spelling used by command-line flags. -/
def cliName : Precision → String
  | .binary32 => "binary32"
  | .binary64 => "binary64"
  | .binary16 => "binary16"
  | .bfloat16 => "bfloat16"

instance : ToString Precision where
  toString := cliName

/-- Bytes per value. -/
def bytes (precision : Precision) : Nat :=
  precision.format.bitWidth / 8

/-- Whether every value of `narrow` is a value of `wide` (`formatEmbedsIn`). Binary16 and bfloat16
embed in neither direction. -/
def embedsIn (narrow wide : Precision) : Bool :=
  formatEmbedsIn narrow.format wide.format

/-- Whether `narrow` is a different format whose every value is a value of `wide`. -/
def isStrictlyEmbeddedIn (narrow wide : Precision) : Bool :=
  narrow != wide && narrow.embedsIn wide

end Precision

end TorchLean

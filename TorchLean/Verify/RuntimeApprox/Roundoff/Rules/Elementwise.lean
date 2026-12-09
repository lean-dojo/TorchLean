/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.SignedSemantics.Core
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Algebraic.Proof
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Operations.Proof
public import FloatLib.Floats.Formats.BinaryInterchange.Dyadic.Classification
public import FloatLib.Floats.Formats.BinaryInterchange.Model.Packing.Special
public import FloatLib.Floats.Formats.BinaryInterchange.Operations.Proof.RoundToIntegral.Encoding
public import FloatLib.Floats.Formats.BinaryInterchange.Operations.Proof.RoundToIntegral.Real
public import FloatLib.Floats.Formats.IEEE754.Native.Representation
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import TorchLean.Verify.RuntimeApprox.Elementary
public import TorchLean.Verify.RuntimeApprox.Roundoff.Recovery
public import TorchLean.Verify.RuntimeApprox.Roundoff.MulDiv
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.Floats.Rounded
public import TorchLean.Tensor.NF
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Elementwise operators for `roundoff`

This module registers as `roundoff` rules the read lemmas of the elementwise operators of
`TorchLean.Tensor.Elementwise` and of `zipWith3`. Each states that a coordinate of the
result is the scalar function at the operands' entries there, so the analysis reads through these
operators at every shape and continues with the scalar function.

It also registers the integral roundings of a configured scalar as exact: in an IEEE format, on a
finite operand of value `a`, `floor`, `ceil`, `trunc` and `round` return `⌊a⌋`, `⌈a⌉`, the
truncation of `a` and the nearest integer with ties to even, and the result is finite. The operand
must be exact, since these functions are not continuous. `floor`, `ceil` and `round` also need the
format's integers to reach its precision, `fracWidth ≤ maxNormalExponent`, as every IEEE interchange
format has, and truncation needs nothing more.

`copysign x y` of a finite `x` is `x` when the sign bits of `x` and `y` agree and `-x` otherwise,
and the result is finite with the error of `x`. The absolute value `Algebraic.abs` of a finite value
is finite (`isFinite_abs`), as FloatLib's rule states for `MathFunctions.abs`. A finite value is
neither a NaN nor an infinity, so the predicates `isNaN` and `isInf`, the self-comparison
`!(x == x)` of a maximum fold, and the branches that test them in `maximum`, `fmax` or `nanToNum`,
are decided on finite operands. `quietNaN` changes only a NaN, whose real value is zero like that of
the quiet NaN it becomes, so it carries the bound of its operand unchanged.

The IEEE maximum and minimum of finite values with real values `a` and `b` are finite, with the real
values `max a b` and `min a b`. The maximum of a finite value and zero, the clamp of a
normalization's variance, has the real value `max a 0`. The analysis uses these rules at the steps
of the maxima and minima of `reduce` and `scatter` and of `Softmax.maxVec`, and at the extrema of
computed values. Outside a loop step, the analysis in `TorchLean.Verify.RuntimeApprox.Roundoff`
reads an extremum of exact data through its cases. In an IEEE format the configured value of the
rational `1 / 2`, the weight of a tie in the gradients of `max` and `min`, is finite with the real
value `1 / 2` (`toReal_ratCast_half`), since one half is `2 ^ (-1)`.

`Algebraic.mulDiv a b c` rounds a quotient and then a product, so it is not one rounding of the
exact `a * b / c` of its operands' values. In a configured IEEE format, where those values and
`a * b / c` are normal and `a * b / c` is at most the largest finite value, it is finite and within
relative error `5 * u + 3 * u ^ 2` of `a * b / c` for the unit roundoff `u` (`isFinite_mulDiv`,
`mixedError_toReal_mulDiv`). The analysis reads it as one operation with that local error, and the
two `mulDiv`s of `Context.mulDivSquare` as two such operations.

The comparisons of finite native values are those of their imports' real values
(`lt_iff_toReal_ofFloat32_lt`, `le_iff_toReal_ofFloat32_le`): over every IEEE format the unpacked
model of a finite word has a mantissa below `2 ^ (p + 1)` for the fraction width `p`, and at least
`2 ^ p` above the least exponent (`toModel_eq_finite_bounds`, from FloatLib's decoding), so core's
comparison of the unpacked models of finite words is the comparison of their real values
(`compare_toModel_eq`, `le_toModel_iff`). The unpacked model of FloatLib's `Model.abs` is the
unpacked absolute value on every word (`toModel_abs_eq_unpackedAbs`), so the import of a native
absolute value, `MathFunctions.abs`, is the configured absolute value of the import
(`toModel_ofFloat32_abs`), which at a finite value is finite with the absolute real value
(`isFinite_ofFloat32_abs`, `toReal_ofFloat32_abs`).

`hypot` of exact operands of values `a` and `b` rounds `√(a² + b²)` once when the result is finite,
by FloatLib's `toReal_hypot_eq_roundAt`. For operands within `εx` and `εy` of `a` and `b`, it is
within half an ulp of its exact value plus `εx + εy` of `√(a² + b²)`.

A finite fused multiply-add of configured values rounds the exact `x y + z` of their values once
(`ConfiguredBinary.toReal_fma`), so it is within half an ulp of it and has the mixed error of one
rounding (`abs_toReal_fma_sub_le`, `fma_rounding`). These are local rules, as FloatLib's for a
product, which the analysis composes with the errors of the operands. They are stated on FloatLib's
selected kernel `ExecFloat.fma`, which the configured `FMA` runs; FloatLib's reference
`Configured.Spec.fma` computes the same words (`configuredSpecFma_eq_fma`), an equality the
analysis reads in its place.

The configured cube root, FloatLib's `rootn x 3`, of a finite value rounds the real cube root
`cbrt` of its value once when the result is finite (`toReal_cbrt`). For an exact finite
operand that is within half an ulp and has the mixed error of one rounding
(`abs_toReal_cbrt_sub_le`, `mixedError_toReal_cbrt`). The operand must be exact, as the cube root
has no Lipschitz bound at zero.

In an IEEE format the configured `sigmoid` of a finite value within `ε` of `a` is finite and within
`ε / 4 + 3 * (u + η)` of `Real.sigmoid a`, for the unit roundoff `u` and the underflow error `η`
(`isFinite_sigmoid`, `abs_toReal_sigmoid_sub_le`). Its exponential has an argument at most zero, so
it rounds a value in `(0, 1]` and the denominator `1 + exp w` is at least one. Where the checked sum
in the denominator raises a flag, `recover` rounds the exact quotient once (`configured_recover`).
The logistic function is `1 / 4`-Lipschitz, so the operand need not be exact. There is no mixed
rule: the mixed analysis falls back to this one, a mixed bound with no relative part.

`tan`, `exp2`, `log2`, `log10`, `asinh`, `acosh` and `atanh` of an exact finite operand in the
domain round the real function once, `asinh` and `acosh` always and the others when the result is
finite (`TorchLean.Verify.RuntimeApprox.Elementary`). The finiteness rules `isFinite_tan`,
`isFinite_exp2`, `isFinite_log2`, `isFinite_log10` and `isFinite_atanh` give that finite result
when the real function is below the overflow threshold in magnitude, and `isFinite_asinh` and
`isFinite_acosh` give it in the domain. The absolute bounds take the domain and this range
condition. The mixed bounds take as premise the finite result, which implies the domain, because
mixed analysis proves an order premise or rejects the rule but keeps a finiteness premise open. The
finiteness rules turn that premise into conditions on the operand.

In an IEEE format, C's `fmod` of finite exact operands with a nonzero divisor is exact and finite:
FloatLib's IEEE remainder is the dividend minus an integer multiple of the divisor, at most half the
divisor in magnitude, and the correction by the divisor's magnitude is an exact addition
(`toReal_fmod`). Python's `remainder` corrects that result by one more addition, which may round.
We keep the definitions of Lean's native `Float32` folded in the analysis (`nativeFloat32`), as
FloatLib's arithmetic is. Evaluating core's bit-level model of a native comparison with a literal
by reduction, such as dropout's guard `Context.isAtLeast p 1`, exceeds the default heartbeat budget.

The analysis reads the rounded reals `Rounded format` through their values (`roundedReals`): the
value of a stored rounded real is an input, and the value of an operation is
`Model.roundAt format` of the real operation on the values of its operands (`Rounded.val_add` and
its siblings, and `Rounded.val_ofReal` for the operations of `TorchLean.NF`'s instances, each
`NF.ofReal` of a real result). FloatLib's propagation rules bound such a rounding by
`Model.abs_roundAt_sub_le`. A rounded real has no upper exponent bound, so no finiteness premise
arises. `max` and `min` select a value exactly (`Rounded.val_max`, `Rounded.val_min`). A rounded
real is never a NaN, so the IEEE `Context.maximum` and `Context.minimum` of rounded reals are `max`
and `min` (`val_maximum_rounded`, `val_minimum_rounded`).
-/

public section

attribute [roundoff_rule]
  TorchLean.Tensor.zipWith3_apply
  TorchLean.Tensor.select_apply
  TorchLean.Tensor.sign_apply
  TorchLean.Tensor.reciprocal_apply
  TorchLean.Tensor.sqrt_apply
  TorchLean.Tensor.rsqrt_apply
  TorchLean.Tensor.floor_apply
  TorchLean.Tensor.ceil_apply
  TorchLean.Tensor.round_apply
  TorchLean.Tensor.trunc_apply
  TorchLean.Tensor.frac_apply
  TorchLean.Tensor.exp2_apply
  TorchLean.Tensor.expm1_apply
  TorchLean.Tensor.log2_apply
  TorchLean.Tensor.log10_apply
  TorchLean.Tensor.log1p_apply
  TorchLean.Tensor.tan_apply
  TorchLean.Tensor.asinh_apply
  TorchLean.Tensor.acosh_apply
  TorchLean.Tensor.atanh_apply
  TorchLean.Tensor.isNaN_apply
  TorchLean.Tensor.isInf_apply
  TorchLean.Tensor.isFinite_apply
  TorchLean.Tensor.maximum_apply
  TorchLean.Tensor.minimum_apply
  TorchLean.Tensor.fmax_apply
  TorchLean.Tensor.fmin_apply
  TorchLean.Tensor.fmod_apply
  TorchLean.Tensor.remainder_apply
  TorchLean.Tensor.copysign_apply
  TorchLean.Tensor.hypot_apply
  TorchLean.Tensor.eq_apply
  TorchLean.Tensor.ne_apply
  TorchLean.Tensor.lt_apply
  TorchLean.Tensor.le_apply
  TorchLean.Tensor.gt_apply
  TorchLean.Tensor.ge_apply
  TorchLean.Tensor.clamp_apply
  TorchLean.Tensor.lerp_apply
  TorchLean.Tensor.addcmul_apply
  TorchLean.Tensor.addcdiv_apply
  TorchLean.Tensor.nanToNum_apply
  TorchLean.Tensor.atan2_apply
  TorchLean.Tensor.atan_apply
  TorchLean.Tensor.asin_apply
  TorchLean.Tensor.acos_apply
  TorchLean.Tensor.erf_apply

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toModel toReal isFinite)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- The floor of a finite configured value is finite. -/
theorem isFinite_floor {x : Value} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : isFinite x = true) :
    isFinite (Rounding.floor x) = true := by
  unfold isFinite at *
  exact (ExecFloat.Binary.toModel_roundToIntegral x .down) ▸
    Model.isFinite_roundToIntegral hformat hrange _ _ hx

/-- The ceiling of a finite configured value is finite. -/
theorem isFinite_ceil {x : Value} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : isFinite x = true) :
    isFinite (Rounding.ceil x) = true := by
  unfold isFinite at *
  exact (ExecFloat.Binary.toModel_roundToIntegral x .up) ▸
    Model.isFinite_roundToIntegral hformat hrange _ _ hx

/-- The rounding to nearest of a finite configured value is finite. -/
theorem isFinite_round {x : Value} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : isFinite x = true) :
    isFinite (Rounding.round x) = true := by
  unfold isFinite at *
  exact (ExecFloat.Binary.toModel_roundToIntegral x .nearest) ▸
    Model.isFinite_roundToIntegral hformat hrange _ _ hx

/-- The truncation of a finite configured value is finite. -/
theorem isFinite_trunc {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true) :
    isFinite (Rounding.trunc x) = true := by
  unfold isFinite at *
  exact (ExecFloat.Binary.toModel_roundToIntegral x .towardZero) ▸
    Model.isFinite_roundToIntegral_towardZero hformat _ hx

/-- A finite configured value of value `a` has floor `⌊a⌋`. -/
theorem toReal_floor {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : toReal x = a)
    (hfinite : isFinite x = true) : toReal (Rounding.floor x) = (⌊a⌋ : ℝ) := by
  subst hx
  unfold toReal isFinite at *
  change Model.toReal (toModel (ExecFloat.Binary.roundToIntegral x .down)) = _
  rw [ExecFloat.Binary.toModel_roundToIntegral]
  exact Model.toReal_roundToIntegral_down hformat hrange _ hfinite

/-- A finite configured value of value `a` has ceiling `⌈a⌉`. -/
theorem toReal_ceil {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : toReal x = a)
    (hfinite : isFinite x = true) : toReal (Rounding.ceil x) = (⌈a⌉ : ℝ) := by
  subst hx
  unfold toReal isFinite at *
  change Model.toReal (toModel (ExecFloat.Binary.roundToIntegral x .up)) = _
  rw [ExecFloat.Binary.toModel_roundToIntegral]
  exact Model.toReal_roundToIntegral_up hformat hrange _ hfinite

/-- A finite configured value of value `a` rounds to the nearest integer with ties to even. -/
theorem toReal_round {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : toReal x = a)
    (hfinite : isFinite x = true) :
    toReal (Rounding.round x) = (FloatLib.Floats.Formats.Flocq.nearestEven a : ℝ) := by
  subst hx
  unfold toReal isFinite at *
  change Model.toReal (toModel (ExecFloat.Binary.roundToIntegral x .nearest)) = _
  rw [ExecFloat.Binary.toModel_roundToIntegral]
  exact Model.toReal_roundToIntegral_nearest hformat hrange _ hfinite

/-- A finite configured value of value `a` truncates to
`FloatLib.Floats.Formats.Flocq.truncRound a`. -/
theorem toReal_trunc {x : Value} {a : ℝ} (hformat : format.isIEEE = true) (hx : toReal x = a)
    (hfinite : isFinite x = true) :
    toReal (Rounding.trunc x) = (FloatLib.Floats.Formats.Flocq.truncRound a : ℝ) := by
  subst hx
  unfold toReal isFinite at *
  change Model.toReal (toModel (ExecFloat.Binary.roundToIntegral x .towardZero)) = _
  rw [ExecFloat.Binary.toModel_roundToIntegral,
    Model.toReal_roundToIntegral_towardZero hformat _ hfinite]
  unfold FloatLib.Floats.Formats.Flocq.truncRound
  split_ifs <;> first | rfl | (exfalso; linarith)

/-- `toReal_floor` as an absolute bound for an exact operand. -/
theorem abs_toReal_floor_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : |toReal x - a| ≤ 0)
    (hfinite : isFinite x = true) : |toReal (Rounding.floor x) - (⌊a⌋ : ℝ)| ≤ 0 := by
  rw [toReal_floor hformat hrange (by simpa [sub_eq_zero] using hx) hfinite, sub_self, abs_zero]

/-- `toReal_ceil` as an absolute bound for an exact operand. -/
theorem abs_toReal_ceil_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : |toReal x - a| ≤ 0)
    (hfinite : isFinite x = true) : |toReal (Rounding.ceil x) - (⌈a⌉ : ℝ)| ≤ 0 := by
  rw [toReal_ceil hformat hrange (by simpa [sub_eq_zero] using hx) hfinite, sub_self, abs_zero]

/-- `toReal_round` as an absolute bound for an exact operand. -/
theorem abs_toReal_round_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent) (hx : |toReal x - a| ≤ 0)
    (hfinite : isFinite x = true) :
    |toReal (Rounding.round x) - (FloatLib.Floats.Formats.Flocq.nearestEven a : ℝ)| ≤ 0 := by
  rw [toReal_round hformat hrange (by simpa [sub_eq_zero] using hx) hfinite, sub_self, abs_zero]

/-- `toReal_trunc` as an absolute bound for an exact operand. -/
theorem abs_toReal_trunc_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0) (hfinite : isFinite x = true) :
    |toReal (Rounding.trunc x) - (FloatLib.Floats.Formats.Flocq.truncRound a : ℝ)| ≤ 0 := by
  rw [toReal_trunc hformat (by simpa [sub_eq_zero] using hx) hfinite, sub_self, abs_zero]

/-- `toReal_floor` as a mixed bound for an exact operand. -/
theorem mixedError_toReal_floor {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent)
    (hx : MixedError (toReal x) a 0 0) (hfinite : isFinite x = true) :
    MixedError (toReal (Rounding.floor x)) (⌊a⌋ : ℝ) 0 0 :=
  mixedError_zero_zero_iff.mpr
    (toReal_floor hformat hrange (mixedError_zero_zero_iff.mp hx) hfinite)

/-- `toReal_ceil` as a mixed bound for an exact operand. -/
theorem mixedError_toReal_ceil {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent)
    (hx : MixedError (toReal x) a 0 0) (hfinite : isFinite x = true) :
    MixedError (toReal (Rounding.ceil x)) (⌈a⌉ : ℝ) 0 0 :=
  mixedError_zero_zero_iff.mpr
    (toReal_ceil hformat hrange (mixedError_zero_zero_iff.mp hx) hfinite)

/-- `toReal_round` as a mixed bound for an exact operand. -/
theorem mixedError_toReal_round {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hrange : (format.fracWidth : Int) ≤ format.maxNormalExponent)
    (hx : MixedError (toReal x) a 0 0) (hfinite : isFinite x = true) :
    MixedError (toReal (Rounding.round x)) (FloatLib.Floats.Formats.Flocq.nearestEven a : ℝ) 0 0 :=
  mixedError_zero_zero_iff.mpr
    (toReal_round hformat hrange (mixedError_zero_zero_iff.mp hx) hfinite)

/-- `toReal_trunc` as a mixed bound for an exact operand. -/
theorem mixedError_toReal_trunc {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0) (hfinite : isFinite x = true) :
    MixedError (toReal (Rounding.trunc x)) (FloatLib.Floats.Formats.Flocq.truncRound a : ℝ) 0 0 :=
  mixedError_zero_zero_iff.mpr (toReal_trunc hformat (mixedError_zero_zero_iff.mp hx) hfinite)

/-- The absolute value of a finite configured value is finite. FloatLib's
`ExecFloat.Binary.isFinite_abs` states it for `MathFunctions.abs`, and the generic code reads
`Algebraic.abs`. -/
theorem isFinite_abs {x : Value} (hx : isFinite x = true) : isFinite (Algebraic.abs x) = true :=
  ExecFloat.Binary.isFinite_abs hx

/-- Copying a sign keeps a configured value finite. -/
theorem isFinite_copysign {x y : Value} (hx : isFinite x = true) :
    isFinite (Algebraic.copysign x y) = true := by
  unfold isFinite at *
  change Model.isFinite (toModel (ExecFloat.Binary.copySign x y)) = true
  rw [ExecFloat.Binary.toModel_copySign, Model.isFinite_copySign]
  exact hx

/-- In an IEEE format, `copysign x y` of a finite `x` is `x` when the sign bits agree and `-x`
otherwise. -/
theorem toReal_copysign {x y : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true) :
    toReal (Algebraic.copysign x y) =
      if ExecFloat.Binary.signBit x == ExecFloat.Binary.signBit y then toReal x
      else -toReal x := by
  unfold toReal isFinite at *
  change Model.toReal (toModel (ExecFloat.Binary.copySign x y)) = _
  rw [ExecFloat.Binary.toModel_copySign]
  have hsigned := FloatFormat.supportsSignedZero_eq_true_of_isIEEE format hformat
  unfold Model.copySign ExecFloat.Binary.signBit
  simp only [hsigned, Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
  split_ifs
  · rfl
  · rw [← Model.neg_eq_toggleSign_of_supportsSignedZero _ hsigned, Model.toReal_neg _ hx]

/-- `toReal_copysign` as a mixed bound: the result carries the error of `x`, against `x₀` or
`-x₀` as the sign bits decide. -/
theorem mixedError_toReal_copysign {x y : Value} {x₀ r a : ℝ} (hformat : format.isIEEE = true)
    (hx : isFinite x = true) (ex : MixedError (toReal x) x₀ r a) :
    MixedError (toReal (Algebraic.copysign x y))
      (if ExecFloat.Binary.signBit x == ExecFloat.Binary.signBit y then x₀ else -x₀) r a := by
  rw [toReal_copysign hformat hx]
  split_ifs
  · exact ex
  · exact ex.neg

/-- `toReal_copysign` as an absolute bound: the result carries the error of `x`. -/
theorem abs_toReal_copysign_sub_le {x y : Value} {x₀ ε : ℝ} (hformat : format.isIEEE = true)
    (hx : isFinite x = true) (ex : |toReal x - x₀| ≤ ε) :
    |toReal (Algebraic.copysign x y) -
        (if ExecFloat.Binary.signBit x == ExecFloat.Binary.signBit y then x₀ else -x₀)| ≤ ε := by
  rw [toReal_copysign hformat hx]
  split_ifs
  · exact ex
  · rw [show -toReal x - -x₀ = -(toReal x - x₀) by ring, abs_neg]
    exact ex

end TorchLean.Roundoff

namespace TorchLean
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.ExecFloat.Binary (toModel toReal isFinite)
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- `FloatLib.Floats.Formats.Flocq.truncRound q` is `m` when `q` is nonnegative and in
`[m, m + 1)`, or negative and in `(m - 1, m]`. -/
theorem truncRound_eq_of_mem {q : ℝ} {m : ℤ}
    (h : (0 ≤ q ∧ (m : ℝ) ≤ q ∧ q < m + 1) ∨ (q < 0 ∧ (m : ℝ) - 1 < q ∧ q ≤ m)) :
    FloatLib.Floats.Formats.Flocq.truncRound q = m := by
  unfold FloatLib.Floats.Formats.Flocq.truncRound
  rcases h with ⟨hq, h1, h2⟩ | ⟨hq, h1, h2⟩
  · simp only [not_lt.mpr hq, ↓reduceIte, Int.floor_eq_iff]; exact ⟨h1, h2⟩
  · simp only [hq, ↓reduceIte, Int.ceil_eq_iff]; exact ⟨h1, h2⟩

/-- C's `fmod` from a remainder of integer quotient: if `r = a - k b` with `|r| ≤ |b| / 2`, then
`fmod a b` is `r` when `r` is zero or has the sign of `a`, and `r` plus `|b|` with the sign of
`a` otherwise. -/
theorem fmod_eq_of_remainder {a b r : ℝ} {k : ℤ} (hb : b ≠ 0)
    (hr : r = a - k * b) (habs : |r| ≤ |b| / 2) :
    ((r = 0 ∨ (r < 0 ↔ a < 0)) → fmod a b = r) ∧
      (r ≠ 0 → ¬(r < 0 ↔ a < 0) →
        fmod a b = r + if a < 0 then -|b| else |b|) := by
  unfold fmod
  set q := a / b with hq
  have ha : a = q * b := by rw [hq, div_mul_cancel₀ a hb]
  set d := q - k with hd
  have hrd : r = d * b := by rw [hr, ha, hd]; ring
  have hbabs : 0 < |b| := abs_pos.mpr hb
  have hdabs : |d| ≤ 1 / 2 := by
    rw [hrd, abs_mul] at habs
    by_contra h
    push Not at h
    nlinarith
  obtain ⟨hdlo, hdhi⟩ := abs_le.mp hdabs
  have hqk : q = k + d := by rw [hd]; ring
  -- A zero quotient has a zero remainder.
  have hq0 : q = 0 → d = 0 := by
    intro h0
    have hk : |(k : ℝ)| ≤ 1 / 2 := by
      rw [show (k : ℝ) = -d by linarith, abs_neg]; exact hdabs
    rw [(Int.abs_lt_one_iff (a := k)).mp (by exact_mod_cast hk.trans_lt one_half_lt_one)] at hqk
    simp only [Int.cast_zero, zero_add] at hqk
    rw [← hqk, h0]
  have hfmod (m : ℤ) (hm : FloatLib.Floats.Formats.Flocq.truncRound q = m) :
      a - b * (m : ℝ) = r + (k - m) * b := by
    rw [hrd, ha, hqk]; ring
  rcases lt_or_gt_of_ne hb with hbneg | hbpos
  · -- A negative divisor reverses the signs of `r` against `d` and of `a` against `q`.
    have hr_neg : r < 0 ↔ 0 < d := ⟨fun h => by nlinarith, fun h => by nlinarith⟩
    have ha_neg : a < 0 ↔ 0 < q := ⟨fun h => by nlinarith, fun h => by nlinarith⟩
    have hr0 : r = 0 ↔ d = 0 := by
      rw [hrd]; exact ⟨fun h => (mul_eq_zero.mp h).resolve_right hb, fun h => by rw [h, zero_mul]⟩
    have habs_b : |b| = -b := abs_of_neg hbneg
    refine ⟨fun h => ?_, fun hr0' hsign => ?_⟩
    · have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k := by
        apply truncRound_eq_of_mem
        rcases h with h | h
        · have := hr0.mp h; rcases le_or_gt 0 q with h' | h'
          · exact Or.inl ⟨h', by linarith, by linarith⟩
          · exact Or.inr ⟨h', by linarith, by linarith⟩
        · rcases le_or_gt 0 q with h' | h'
          · by_cases hz : q = 0
            · have := hq0 hz; exact Or.inl ⟨h', by linarith, by linarith⟩
            · have hqpos : 0 < q := lt_of_le_of_ne h' (Ne.symm hz)
              have : 0 < d ∨ d = 0 := by
                rcases lt_trichotomy d 0 with hd' | hd' | hd'
                · exfalso
                  have : ¬ r < 0 := fun hr' => by linarith [hr_neg.mp hr']
                  exact this (h.mpr (ha_neg.mpr hqpos))
                · exact Or.inr hd'
                · exact Or.inl hd'
              exact Or.inl ⟨h', by rcases this with h'' | h'' <;> linarith, by linarith⟩
          · have : d ≤ 0 := by
              by_contra hd'
              push Not at hd'
              have := h.mp (hr_neg.mpr hd')
              linarith [ha_neg.mp this]
            exact Or.inr ⟨h', by linarith, by linarith⟩
      rw [hm, hfmod k hm]; ring
    · have hd0 : d ≠ 0 := fun h => hr0' (hr0.mpr h)
      have hqne : q ≠ 0 := fun h => hd0 (hq0 h)
      rcases lt_or_gt_of_ne hqne with hqneg | hqpos
      · -- `a > 0`, so `r` is negative and `d` positive: the truncation is `k + 1`.
        have ha' : ¬ a < 0 := fun h => by linarith [ha_neg.mp h]
        have hdpos : 0 < d := by
          by_contra hd'
          push Not at hd'
          exact hsign ⟨fun h => absurd (hr_neg.mp h) (by linarith), fun h => absurd h ha'⟩
        have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k + 1 := by
          apply truncRound_eq_of_mem; push_cast;
            exact Or.inr ⟨hqneg, by linarith, by linarith⟩
        rw [hm, hfmod (k + 1) hm, habs_b]; simp only [ha', ↓reduceIte]; push_cast; ring
      · have ha' : a < 0 := ha_neg.mpr hqpos
        have hdneg : d < 0 := by
          by_contra hd'
          push Not at hd'
          rcases hd'.lt_or_eq with hd'' | hd''
          · exact hsign ⟨fun _ => ha', fun _ => hr_neg.mpr hd''⟩
          · exact hd0 hd''.symm
        have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k - 1 := by
          apply truncRound_eq_of_mem; push_cast;
            exact Or.inl ⟨hqpos.le, by linarith, by linarith⟩
        rw [hm, hfmod (k - 1) hm, habs_b]; simp only [ha', ↓reduceIte]; push_cast; ring
  · have hr_neg : r < 0 ↔ d < 0 := ⟨fun h => by nlinarith, fun h => by nlinarith⟩
    have ha_neg : a < 0 ↔ q < 0 := ⟨fun h => by nlinarith, fun h => by nlinarith⟩
    have hr0 : r = 0 ↔ d = 0 := by
      rw [hrd]; exact ⟨fun h => (mul_eq_zero.mp h).resolve_right hb, fun h => by rw [h, zero_mul]⟩
    have habs_b : |b| = b := abs_of_pos hbpos
    refine ⟨fun h => ?_, fun hr0' hsign => ?_⟩
    · have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k := by
        apply truncRound_eq_of_mem
        rcases h with h | h
        · have := hr0.mp h; rcases le_or_gt 0 q with h' | h'
          · exact Or.inl ⟨h', by linarith, by linarith⟩
          · exact Or.inr ⟨h', by linarith, by linarith⟩
        · rcases le_or_gt 0 q with h' | h'
          · have : 0 ≤ d := by
              by_contra hd'
              push Not at hd'
              have := ha_neg.mp (h.mp (hr_neg.mpr hd'))
              linarith
            exact Or.inl ⟨h', by linarith, by linarith⟩
          · have : d ≤ 0 := by
              by_contra hd'
              push Not at hd'
              have := h.mpr (ha_neg.mpr h')
              linarith [hr_neg.mp this]
            exact Or.inr ⟨h', by linarith, by linarith⟩
      rw [hm, hfmod k hm]; ring
    · have hd0 : d ≠ 0 := fun h => hr0' (hr0.mpr h)
      have hqne : q ≠ 0 := fun h => hd0 (hq0 h)
      rcases lt_or_gt_of_ne hqne with hqneg | hqpos
      · have ha' : a < 0 := ha_neg.mpr hqneg
        have hdpos : 0 < d := by
          by_contra hd'
          push Not at hd'
          rcases hd'.lt_or_eq with hd'' | hd''
          · exact hsign ⟨fun _ => ha', fun _ => hr_neg.mpr hd''⟩
          · exact hd0 hd''
        have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k + 1 := by
          apply truncRound_eq_of_mem; push_cast;
            exact Or.inr ⟨hqneg, by linarith, by linarith⟩
        rw [hm, hfmod (k + 1) hm, habs_b]; simp only [ha', ↓reduceIte]; push_cast; ring
      · have ha' : ¬ a < 0 := fun h => by linarith [ha_neg.mp h]
        have hdneg : d < 0 := by
          by_contra hd'
          push Not at hd'
          exact hsign ⟨fun h => absurd (hr_neg.mp h) (by linarith), fun h => absurd h ha'⟩
        have hm : FloatLib.Floats.Formats.Flocq.truncRound q = k - 1 := by
          apply truncRound_eq_of_mem; push_cast;
            exact Or.inl ⟨hqpos.le, by linarith, by linarith⟩
        rw [hm, hfmod (k - 1) hm, habs_b]; simp only [ha', ↓reduceIte]; push_cast; ring

end TorchLean

namespace TorchLean.Roundoff
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toModel toReal isFinite)
variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- A finite nonzero configured value has its sign bit set exactly when it is negative. -/
theorem signBit_eq_decide {x : Value} (hx : isFinite x = true)
    (hzero : ExecFloat.Binary.isZero x = false) :
    ExecFloat.Binary.signBit x = decide (toReal x < 0) := by
  unfold isFinite at hx
  unfold ExecFloat.Binary.isZero at hzero
  obtain ⟨d, hd⟩ := Model.exists_toDyadic?_of_isFinite hx
  have hsig := Model.significand_ne_zero_of_toDyadic?_some_of_isZero_eq_false hd hzero
  have hsign := Model.sign_eq_signBit_of_toDyadic?_some hd
  have hval : toReal x = d.toReal := by
    unfold toReal; simp [Model.toReal_eq, hd]
  unfold ExecFloat.Binary.signBit
  rw [← hsign, hval]
  cases hneg : d.negative
  · exact (decide_eq_false (not_lt.mpr
      (Model.Dyadic.toReal_pos_of_negative_eq_false hneg hsig).le)).symm
  · exact (decide_eq_true (Model.Dyadic.toReal_lt_zero_of_negative_eq_true hneg hsig)).symm

/-- In an IEEE format, the IEEE remainder of finite configured values with a nonzero divisor is
finite. -/
theorem isFinite_remainder {x y : Value} (hformat : format.isIEEE = true)
    (hx : isFinite x = true) (hy : isFinite y = true) (hy0 : ExecFloat.Binary.isZero y = false) :
    isFinite (ExecFloat.Binary.remainder x y) = true := by
  unfold isFinite; rw [ExecFloat.Binary.toModel_remainder]
  obtain ⟨X, hX⟩ := Model.exists_toDyadic?_of_isFinite hx
  obtain ⟨Y, hY⟩ := Model.exists_toDyadic?_of_isFinite hy
  exact (Model.remainder_exact hformat _ _ X Y (Model.exactValue_eq_finite_iff.mpr hX)
    (Model.exactValue_eq_finite_iff.mpr hY)
    (Model.significand_ne_zero_of_toDyadic?_some_of_isZero_eq_false hY hy0)).1

/-- In an IEEE format, C's `fmod` of finite configured values with a nonzero divisor is finite
and exact: it decodes to `fmod` of the operands' values. -/
theorem toReal_fmod {x y : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hy : isFinite y = true) (hy0 : ExecFloat.Binary.isZero y = false) :
    isFinite (Rounding.fmod x y) = true ∧
      toReal (Rounding.fmod x y) = fmod (toReal x) (toReal y) := by
  change isFinite (fmodSchedule (ExecFloat.Binary.remainder · ·) ExecFloat.Binary.isZero
      ExecFloat.Binary.signBit ExecFloat.Binary.copySign x y) = true ∧
    toReal (fmodSchedule (ExecFloat.Binary.remainder · ·) ExecFloat.Binary.isZero
      ExecFloat.Binary.signBit ExecFloat.Binary.copySign x y) =
      fmod (toReal x) (toReal y)
  have hrM : toModel (ExecFloat.Binary.remainder x y) =
      Model.remainder (toModel x) (toModel y) := ExecFloat.Binary.toModel_remainder x y
  obtain ⟨k, hk⟩ := Model.exists_toReal_remainder_eq_sub hformat (toModel x) (toModel y) hx hy hy0
  have hk' : toReal (ExecFloat.Binary.remainder x y) = toReal x - k * toReal y := by
    unfold toReal; rw [hrM]; exact hk
  have habs : |toReal (ExecFloat.Binary.remainder x y)| ≤ |toReal y| / 2 := by
    unfold toReal; rw [hrM]
    exact Model.abs_toReal_remainder_le hformat (toModel x) (toModel y) hx hy hy0
  have hrfin := isFinite_remainder hformat hx hy hy0
  have hyreal : toReal y ≠ 0 := fun h => by
    have := (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hy).mpr h
    rw [hy0] at this; exact absurd this (by decide)
  obtain ⟨hsame, hdiff⟩ := fmod_eq_of_remainder hyreal hk' habs
  -- A nonzero remainder has a nonzero dividend: a zero dividend leaves a multiple of the
  -- divisor of magnitude at most half the divisor, which is zero.
  have hdividend : toReal (ExecFloat.Binary.remainder x y) ≠ 0 → toReal x ≠ 0 := by
    intro hr hx0
    apply hr
    have hkb : |(k : ℝ)| * |toReal y| ≤ |toReal y| / 2 := by
      rw [← abs_mul, ← abs_neg, show -(↑k * toReal y) = toReal x - k * toReal y by rw [hx0]; ring,
        ← hk']
      exact habs
    have hk0 : |(k : ℝ)| ≤ 1 / 2 := by
      have := abs_pos.mpr hyreal
      by_contra h; push Not at h; nlinarith
    rw [hk', hx0, (Int.abs_lt_one_iff (a := k)).mp
      (by exact_mod_cast hk0.trans_lt one_half_lt_one)]; simp
  unfold fmodSchedule
  simp only
  rcases hz : ExecFloat.Binary.isZero (ExecFloat.Binary.remainder x y) with _ | _
  · have hr0 : toReal (ExecFloat.Binary.remainder x y) ≠ 0 := fun h => by
      have := (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hrfin).mpr h
      rw [hz] at this; exact absurd this (by decide)
    have hx0 := hdividend hr0
    have hxz : ExecFloat.Binary.isZero x = false := by
      rcases h : ExecFloat.Binary.isZero x
      · rfl
      · exact absurd ((ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hx).mp h) hx0
    rw [signBit_eq_decide hrfin hz, signBit_eq_decide hx hxz]
    by_cases hs : (toReal (ExecFloat.Binary.remainder x y) < 0 ↔ toReal x < 0)
    · have hdec : decide (toReal (ExecFloat.Binary.remainder x y) < 0) = decide (toReal x < 0) :=
        Bool.eq_iff_iff.mpr (by simpa using hs)
      simp only [hdec, bne_self_eq_false, Bool.not_false, Bool.and_false, Bool.false_eq_true,
        ↓reduceIte]
      exact ⟨hrfin, (hsame (Or.inr hs)).symm⟩
    · have hdec : (decide (toReal (ExecFloat.Binary.remainder x y) < 0) !=
          decide (toReal x < 0)) = true := by
        rw [bne_iff_ne, ne_eq, Bool.eq_iff_iff]; simpa using hs
      simp only [Bool.not_false, hdec, Bool.and_self, ↓reduceIte]
      have hsign : Model.signBit (Model.remainder (toModel x) (toModel y)) ≠
          Model.signBit (toModel x) := by
        intro h; apply hs
        have h' : ExecFloat.Binary.signBit (ExecFloat.Binary.remainder x y) =
            ExecFloat.Binary.signBit x := by
          unfold ExecFloat.Binary.signBit; rw [hrM]; exact h
        rw [signBit_eq_decide hrfin hz, signBit_eq_decide hx hxz] at h'
        simpa using Bool.eq_iff_iff.mp h'
      have hzM : Model.isZero (Model.remainder (toModel x) (toModel y)) = false := by
        rw [← hrM]; exact hz
      obtain ⟨hfin, hval⟩ := Model.remainder_add_copySign_exact hformat (toModel x) (toModel y)
        hx hy hy0 hzM hsign
      have hadd : toModel (ExecFloat.Binary.remainder x y + ExecFloat.Binary.copySign y x) =
          Model.add (Model.remainder (toModel x) (toModel y))
            (Model.copySign (toModel y) (toModel x)) := by
        rw [ExecFloat.Binary.toModel_hAdd (ExecFloat.Binary.remainder x y)
          (ExecFloat.Binary.copySign y x), hrM, ExecFloat.Binary.toModel_copySign]
      refine ⟨by unfold isFinite; rw [hadd]; exact hfin, ?_⟩
      have hcopy : toReal (ExecFloat.Binary.copySign y x) =
          if toReal x < 0 then -|toReal y| else |toReal y| := by
        have h := toReal_copysign (x := y) (y := x) hformat hy
        change toReal (ExecFloat.Binary.copySign y x) = _ at h
        rw [h, signBit_eq_decide hy hy0, signBit_eq_decide hx hxz]
        rcases lt_or_gt_of_ne hyreal with hyn | hyp
        · by_cases hxn : toReal x < 0 <;> simp [hyn, hxn, abs_of_neg hyn]
        · by_cases hxn : toReal x < 0 <;> simp [hxn, abs_of_pos hyp, not_lt.mpr hyp.le]
      rw [hdiff hr0 hs, ← hcopy]
      unfold toReal at *
      rw [hadd, hval, ← hrM, ExecFloat.Binary.toModel_copySign]
  · simp only [Bool.not_true, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    exact ⟨hrfin, (hsame (Or.inl
      ((ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hrfin).mp hz))).symm⟩

/-- In an IEEE format, C's `fmod` of finite configured values with a nonzero divisor is finite. -/
theorem isFinite_fmod {x y : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hy : isFinite y = true) (hy0 : ExecFloat.Binary.isZero y = false) :
    isFinite (Rounding.fmod x y) = true :=
  (toReal_fmod hformat hx hy hy0).1

/-- `toReal_fmod` as an absolute bound for exact operands. -/
theorem abs_toReal_fmod_sub_le {x y : Value} {a b : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0) (hy : |toReal y - b| ≤ 0) (hxfinite : isFinite x = true)
    (hyfinite : isFinite y = true) (hy0 : ExecFloat.Binary.isZero y = false) :
    |toReal (Rounding.fmod x y) - fmod a b| ≤ 0 := by
  rw [(toReal_fmod hformat hxfinite hyfinite hy0).2,
    (by simpa [sub_eq_zero] using hx : toReal x = a),
    (by simpa [sub_eq_zero] using hy : toReal y = b), sub_self, abs_zero]

/-- `toReal_fmod` as a mixed bound for exact operands. -/
theorem mixedError_toReal_fmod {x y : Value} {a b : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0) (hy : MixedError (toReal y) b 0 0)
    (hxfinite : isFinite x = true) (hyfinite : isFinite y = true)
    (hy0 : ExecFloat.Binary.isZero y = false) :
    MixedError (toReal (Rounding.fmod x y)) (fmod a b) 0 0 :=
  mixedError_zero_zero_iff.mpr <| by
    rw [(toReal_fmod hformat hxfinite hyfinite hy0).2, mixedError_zero_zero_iff.mp hx,
      mixedError_zero_zero_iff.mp hy]

/-- A finite configured value is not a NaN. -/
theorem isNaN_eq_false_of_isFinite {x : Value} (hx : isFinite x = true) :
    Algebraic.isNaN x = false :=
  Model.isNaN_eq_false_of_isFinite_eq_true _ hx

/-- A finite configured value is not an infinity. -/
theorem isInf_eq_false_of_isFinite {x : Value} (hx : isFinite x = true) :
    Algebraic.isInf x = false :=
  Model.isInfinite_eq_false_of_isFinite_eq_true _ hx

/-- A finite configured value is finite in the sense of `Context.isFinite`. -/
theorem context_isFinite_of_isFinite {x : Value} (hx : isFinite x = true) :
    Context.isFinite x = true := by
  rw [Context.isFinite, isNaN_eq_false_of_isFinite hx, isInf_eq_false_of_isFinite hx]
  rfl

/-- A finite configured value equals itself, so the NaN test `!(x == x)` of a maximum fold such as
`Tensor.maxAbs` is false at it. -/
theorem not_beq_self_of_isFinite {x : Value} (hx : isFinite x = true) : (!(x == x)) = false := by
  have hnan : ExecFloat.Binary.isNaN x = false := Model.isNaN_eq_false_of_isFinite_eq_true _ hx
  have hself : (x == x) = true := by
    show ExecFloat.compareEqual x x = true
    simp only [ExecFloat.compareEqual, ExecFloat.Binary.compare_eq_compare_toModel,
      Model.compare_self_of_isNaN_eq_false _ hnan]
    rfl
  rw [hself]
  rfl

/-- `Algebraic.quietNaN` of a configured value is FloatLib's `Model.quietNaN` of its model. -/
theorem toModel_quietNaN (x : Value) :
    toModel (Algebraic.quietNaN x) = Model.quietNaN (toModel x) := by
  show toModel (ExecFloat.Binary.ofModel (Model.quietNaN (toModel x))) = _
  exact ExecFloat.Binary.toModel_ofModel _

/-- Quieting returns a finite value unchanged. -/
theorem isFinite_quietNaN {x : Value} (hx : isFinite x = true) :
    isFinite (Algebraic.quietNaN x) = true := by
  unfold isFinite at *
  rw [toModel_quietNaN, Model.quietNaN_eq_self_of_isNaN_eq_false _
    (Model.isNaN_eq_false_of_isFinite_eq_true _ hx)]
  exact hx

/-- Quieting keeps the real value: a NaN and its quiet NaN both have real value zero. -/
theorem toReal_quietNaN (x : Value) : toReal (Algebraic.quietNaN x) = toReal x := by
  cases hnan : Model.isNaN (toModel x)
  · unfold toReal
    rw [toModel_quietNaN, Model.quietNaN_eq_self_of_isNaN_eq_false _ hnan]
  · have zero {v : Value} (h : Model.isNaN (toModel v) = true) : toReal v = 0 := by
      have hfinite : isFinite v = false := by
        cases hf : isFinite v
        · rfl
        · have := Model.isNaN_eq_false_of_isFinite_eq_true _ hf
          rw [h] at this
          exact absurd this (by decide)
      have hnone := (ExecFloat.Binary.toReal?_eq_none_iff v).2 hfinite
      unfold ExecFloat.Binary.toReal? at hnone
      unfold toReal Model.toReal
      rw [hnone]
    rw [zero hnan, zero (by rw [toModel_quietNaN, Model.isNaN_quietNaN]; exact hnan)]

/-- `toReal_quietNaN` as an absolute bound: the result carries the error of `x`. -/
theorem abs_toReal_quietNaN_sub_le {x : Value} {x₀ ε : ℝ} (ex : |toReal x - x₀| ≤ ε) :
    |toReal (Algebraic.quietNaN x) - x₀| ≤ ε := by
  rw [toReal_quietNaN]
  exact ex

/-- `toReal_quietNaN` as a mixed bound: the result carries the error of `x`. -/
theorem mixedError_toReal_quietNaN {x : Value} {x₀ r a : ℝ} (ex : MixedError (toReal x) x₀ r a) :
    MixedError (toReal (Algebraic.quietNaN x)) x₀ r a := by
  rw [toReal_quietNaN]
  exact ex

/-- The tie result of an extremum of configured values is the result itself. -/
theorem isFinite_extremaTie {x y r : Value} (hr : isFinite r = true) :
    isFinite (Algebraic.extremaTie x y r) = true := hr

/-- The tie result carries the absolute error of the result. -/
theorem abs_toReal_extremaTie_sub_le {x y r : Value} {r₀ ε : ℝ} (er : |toReal r - r₀| ≤ ε) :
    |toReal (Algebraic.extremaTie x y r) - r₀| ≤ ε := er

/-- The tie result carries the mixed error of the result. -/
theorem mixedError_toReal_extremaTie {x y r : Value} {r₀ e a : ℝ}
    (er : MixedError (toReal r) r₀ e a) :
    MixedError (toReal (Algebraic.extremaTie x y r)) r₀ e a := er

/-- The IEEE maximum of finite configured values has the real value `max (toReal x) (toReal y)`. -/
theorem toReal_maximum {x y : Value} (hx : isFinite x = true) (hy : isFinite y = true) :
    toReal (Context.maximum x y) = max (toReal x) (toReal y) := by
  have hr : ∀ r : Value, Algebraic.extremaTie x y r = r := fun _ => rfl
  have hlt := ExecFloat.Binary.lt_iff_toReal_lt hx hy
  have hgt := ExecFloat.Binary.lt_iff_toReal_lt hy hx
  unfold Context.maximum
  rw [isNaN_eq_false_of_isFinite hx, isNaN_eq_false_of_isFinite hy]
  simp only [Bool.false_eq_true, ↓reduceIte, hr]
  by_cases h1 : y > x
  · simp only [h1, ↓reduceIte]
    exact (max_eq_right (hlt.1 h1).le).symm
  · by_cases h2 : x > y
    · simp only [h1, h2, ↓reduceIte]
      exact (max_eq_left (hgt.1 h2).le).symm
    · simp only [h1, h2, ↓reduceIte]
      have he : toReal x = toReal y :=
        le_antisymm (not_lt.1 (mt hgt.2 h2)) (not_lt.1 (mt hlt.2 h1))
      split_ifs <;> simp [he]

/-- The IEEE maximum of finite configured values is finite. -/
theorem isFinite_maximum {x y : Value} (hx : isFinite x = true) (hy : isFinite y = true) :
    isFinite (Context.maximum x y) = true := by
  have hr : ∀ r : Value, Algebraic.extremaTie x y r = r := fun _ => rfl
  unfold Context.maximum
  rw [isNaN_eq_false_of_isFinite hx, isNaN_eq_false_of_isFinite hy]
  simp only [Bool.false_eq_true, ↓reduceIte, hr]
  split_ifs <;> assumption

/-- The IEEE minimum of finite configured values has the real value `min (toReal x) (toReal y)`. -/
theorem toReal_minimum {x y : Value} (hx : isFinite x = true) (hy : isFinite y = true) :
    toReal (Context.minimum x y) = min (toReal x) (toReal y) := by
  have hr : ∀ r : Value, Algebraic.extremaTie x y r = r := fun _ => rfl
  have hlt := ExecFloat.Binary.lt_iff_toReal_lt hx hy
  have hgt := ExecFloat.Binary.lt_iff_toReal_lt hy hx
  unfold Context.minimum
  rw [isNaN_eq_false_of_isFinite hx, isNaN_eq_false_of_isFinite hy]
  simp only [Bool.false_eq_true, ↓reduceIte, hr]
  by_cases h1 : x > y
  · simp only [h1, ↓reduceIte]
    exact (min_eq_right (hgt.1 h1).le).symm
  · by_cases h2 : y > x
    · simp only [h1, h2, ↓reduceIte]
      exact (min_eq_left (hlt.1 h2).le).symm
    · simp only [h1, h2, ↓reduceIte]
      have he : toReal x = toReal y :=
        le_antisymm (not_lt.1 (mt hgt.2 h1)) (not_lt.1 (mt hlt.2 h2))
      split_ifs <;> simp [he]

/-- The IEEE minimum of finite configured values is finite. -/
theorem isFinite_minimum {x y : Value} (hx : isFinite x = true) (hy : isFinite y = true) :
    isFinite (Context.minimum x y) = true := by
  have hr : ∀ r : Value, Algebraic.extremaTie x y r = r := fun _ => rfl
  unfold Context.minimum
  rw [isNaN_eq_false_of_isFinite hx, isNaN_eq_false_of_isFinite hy]
  simp only [Bool.false_eq_true, ↓reduceIte, hr]
  split_ifs <;> assumption

/-- On a finite configured value, the IEEE maximum against zero, a clamp at zero, has the real
value `max (toReal x) 0`. -/
theorem toReal_maximum_zero {x : Value} (hx : isFinite x = true) :
    toReal (Context.maximum x 0) = max (toReal x) 0 := by
  rw [toReal_maximum hx ExecFloat.Binary.isFinite_zero, ExecFloat.Binary.toReal_zero]

/-- The IEEE maximum of a finite configured value and zero is finite. -/
theorem isFinite_maximum_zero {x : Value} (hx : isFinite x = true) :
    isFinite (Context.maximum x 0) = true :=
  isFinite_maximum hx ExecFloat.Binary.isFinite_zero

/-- Rounding one half to a format returns one half: it is `2 ^ (-1)`, and the format's least
exponent is at most `-1`. -/
private theorem roundAt_half : Model.roundAt format (1 / 2) = 1 / 2 := by
  have hb : (1 / 2 : ℝ) = Formats.Flocq.bpow binaryRadix (-1) := by
    simp [Formats.Flocq.bpow, binaryRadix, Radix.toReal]
  rw [Model.roundAt_eq_round, hb]
  apply Formats.Flocq.round_preserves_generic
  apply Formats.Flocq.genericRepresentable_bpow
  have := format.exponentBias_pos
  have := format.fracWidth_pos
  simp only [Model.fexpOf, Formats.Flocq.fltExp, FloatFormat.minSubnormalExponent,
    FloatFormat.minNormalExponent, Int.ofNat_eq_natCast, max_le_iff]
  omega

/-- In an IEEE format the configured value of the rational `1 / 2` is finite. -/
theorem isFinite_ratCast_half (hformat : format.isIEEE = true) :
    isFinite ((1 / 2 : ℚ) : Value) = true :=
  ExecFloat.Binary.isFinite_ofRat (1 / 2)
    (le_trans (by norm_num) (Model.one_le_toReal_posMaxFinite format)) hformat

/-- In an IEEE format the configured value of the rational `1 / 2` has the real value `1 / 2`. -/
theorem toReal_ratCast_half (hformat : format.isIEEE = true) :
    toReal ((1 / 2 : ℚ) : Value) = ((1 / 2 : ℚ) : ℝ) := by
  have h := ExecFloat.Binary.toReal_ofRat_eq_roundAt (plan := plan) (code := code) (1 / 2)
    (isFinite_ratCast_half hformat) hformat
  have hq : (((1 / 2 : ℚ) : ℝ)) = 1 / 2 := by norm_num
  rw [hq, roundAt_half] at h
  rw [hq]
  exact h

section Compare

open Float.Model (UnpackedFloat)

/-- A finite nonzero word unpacks to a mantissa below `2 ^ (p + 1)` for the fraction width `p`
and an exponent at least the least subnormal one, the mantissa being at least `2 ^ p` above that
exponent: the canonical form that core's `UnpackedFloat.compare` assumes. -/
theorem toModel_eq_finite_bounds {fmt : FloatFormat} (x : Model fmt)
    {sign : UnpackedFloat.Sign} {mantissa : Nat} {exponent : Int} {hmantissa : 0 < mantissa}
    (hx : Model.toModel x = .finite sign mantissa exponent hmantissa) :
    mantissa < 2 ^ (fmt.fracWidth + 1) ∧ FloatFormat.ieeeMinSubnormalExponent fmt ≤ exponent ∧
      (exponent = FloatFormat.ieeeMinSubnormalExponent fmt ∨ 2 ^ fmt.fracWidth ≤ mantissa) := by
  have hdecode := Model.ieeeToDyadic?_eq_unpackedToDyadic?_toModel x
  have hf := Model.fracField_lt_pow2 x
  rw [hx] at hdecode
  simp only [Model.unpackedToDyadic?, Model.ieeeToDyadic?] at hdecode
  have hpow : 2 ^ (fmt.fracWidth + 1) = 2 ^ fmt.fracWidth + 2 ^ fmt.fracWidth := by
    rw [Nat.pow_succ]; omega
  split_ifs at hdecode with h1 h2 h3 <;>
    simp only [Option.some.injEq, FloatLib.Numerics.Dyadic.mk.injEq] at hdecode
  · exact absurd hdecode.2.1.symm hmantissa.ne'
  · obtain ⟨-, hm, he⟩ := hdecode
    exact ⟨by omega, he.le, Or.inl he.symm⟩
  · obtain ⟨-, hm, he⟩ := hdecode
    rw [Model.pow2_eq_two_pow] at hm
    have he0 : Model.expField x ≠ 0 := by simpa using h2
    simp only [FloatFormat.ieeeMinSubnormalExponent, FloatFormat.ieeeNormalMantissaExpOffset,
      Int.ofNat_eq_natCast] at he ⊢
    exact ⟨by omega, by omega, Or.inr (by omega)⟩

/-- Of two canonical positive values, the one of smaller exponent is the smaller. -/
private theorem lt_of_exponent_lt {P : Nat} {E : Int} {m₁ m₂ : Nat} {e₁ e₂ : Int}
    (hm₁ : m₁ < 2 ^ (P + 1)) (he₁ : E ≤ e₁) (hn₂ : e₂ = E ∨ 2 ^ P ≤ m₂) (he : e₁ < e₂) :
    (m₁ : ℝ) * 2 ^ e₁ < m₂ * 2 ^ e₂ := by
  have hm₂ : 2 ^ P ≤ m₂ := hn₂.resolve_left (by omega)
  have h2 : (0 : ℝ) < 2 := two_pos
  calc (m₁ : ℝ) * 2 ^ e₁ < (2 : ℝ) ^ ((P + 1 : Nat) : Int) * 2 ^ e₁ := by
        rw [zpow_natCast]
        exact mul_lt_mul_of_pos_right (by exact_mod_cast hm₁) (zpow_pos h2 _)
    _ = 2 ^ ((P : Int) + 1 + e₁) := by rw [← zpow_add₀ h2.ne']; push_cast; ring_nf
    _ ≤ 2 ^ ((P : Int) + e₂) := zpow_le_zpow_right₀ (by norm_num) (by omega)
    _ = (2 : ℝ) ^ ((P : Nat) : Int) * 2 ^ e₂ := by rw [← zpow_add₀ h2.ne']
    _ ≤ m₂ * 2 ^ e₂ := by
        rw [zpow_natCast]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast hm₂) (zpow_pos h2 _).le

/-- Core's comparison of canonical positive values, exponents first, is the comparison of their
real values. -/
private theorem then_compare_eq {P : Nat} {E : Int} {m₁ m₂ : Nat} {e₁ e₂ : Int}
    (b₁ : m₁ < 2 ^ (P + 1) ∧ E ≤ e₁ ∧ (e₁ = E ∨ 2 ^ P ≤ m₁))
    (b₂ : m₂ < 2 ^ (P + 1) ∧ E ≤ e₂ ∧ (e₂ = E ∨ 2 ^ P ≤ m₂)) :
    (compare e₁ e₂).then (compare m₁ m₂) = compare ((m₁ : ℝ) * 2 ^ e₁) ((m₂ : ℝ) * 2 ^ e₂) := by
  have hz : ∀ e : Int, (0 : ℝ) < 2 ^ e := fun e => zpow_pos two_pos e
  rcases lt_trichotomy e₁ e₂ with he | rfl | he
  · rw [Int.compare_eq_lt.mpr he, compare_lt_iff_lt.mpr (lt_of_exponent_lt b₁.1 b₁.2.1 b₂.2.2 he)]
    rfl
  · rw [Int.compare_eq_eq.mpr rfl]
    show compare m₁ m₂ = _
    rcases lt_trichotomy m₁ m₂ with hm | rfl | hm
    · rw [Nat.compare_eq_lt.mpr hm, compare_lt_iff_lt.mpr]
      exact mul_lt_mul_of_pos_right (by exact_mod_cast hm) (hz _)
    · rw [Nat.compare_eq_eq.mpr rfl, compare_eq_iff_eq.mpr rfl]
    · rw [Nat.compare_eq_gt.mpr hm, compare_gt_iff_gt.mpr]
      exact mul_lt_mul_of_pos_right (by exact_mod_cast hm) (hz _)
  · rw [Int.compare_eq_gt.mpr he, compare_gt_iff_gt.mpr (lt_of_exponent_lt b₂.1 b₂.2.1 b₁.2.2 he)]
    rfl

/-- Core's IEEE comparison of the unpacked models of finite words of an IEEE format is the
comparison of their real values. -/
theorem compare_toModel_eq {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true) :
    (Model.toModel x).compare (Model.toModel y) =
      some (compare (Model.toReal x) (Model.toReal y)) := by
  have hfx := (Model.isFinite_toModel hfmt x).trans hx
  have hfy := (Model.isFinite_toModel hfmt y).trans hy
  have bx := @toModel_eq_finite_bounds fmt x
  have by' := @toModel_eq_finite_bounds fmt y
  rw [Model.toReal_eq_unpackedToReal_toModel hfmt x, Model.toReal_eq_unpackedToReal_toModel hfmt y]
  generalize Model.toModel x = a at hfx bx ⊢
  generalize Model.toModel y = b at hfy by' ⊢
  have hz : ∀ e : Int, (0 : ℝ) < 2 ^ e := fun e => zpow_pos two_pos e
  rcases a with s₁ | _ | s₁ | ⟨s₁, m₁, e₁, hm₁⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfx <;>
  rcases b with s₂ | _ | s₂ | ⟨s₂, m₂, e₂, hm₂⟩ <;> simp only [UnpackedFloat.isFinite,
    Bool.false_eq_true] at hfy
  · cases s₁ <;> cases s₂ <;> simp [UnpackedFloat.compare]
  · have hv : (0 : ℝ) < m₂ * 2 ^ e₂ := mul_pos (by exact_mod_cast hm₂) (hz e₂)
    cases s₁ <;> cases s₂ <;> simp [UnpackedFloat.compare, Formats.Flocq.bpow_binaryRadix] <;>
      first
      | exact (compare_gt_iff_gt.mpr (by linarith)).symm
      | exact (compare_lt_iff_lt.mpr (by linarith)).symm
  · have hv : (0 : ℝ) < m₁ * 2 ^ e₁ := mul_pos (by exact_mod_cast hm₁) (hz e₁)
    cases s₁ <;> cases s₂ <;> simp [UnpackedFloat.compare, Formats.Flocq.bpow_binaryRadix] <;>
      first
      | exact (compare_gt_iff_gt.mpr (by linarith)).symm
      | exact (compare_lt_iff_lt.mpr (by linarith)).symm
  · have hv₁ : (0 : ℝ) < m₁ * 2 ^ e₁ := mul_pos (by exact_mod_cast hm₁) (hz e₁)
    have hv₂ : (0 : ℝ) < m₂ * 2 ^ e₂ := mul_pos (by exact_mod_cast hm₂) (hz e₂)
    have b₁ := bx rfl
    have b₂ := by' rfl
    cases s₁ <;> cases s₂ <;> simp only [UnpackedFloat.compare,
      Model.unpackedToReal_finite, Model.modelSignBit_positive, Model.modelSignBit_negative,
      Formats.Flocq.bpow_binaryRadix, Bool.false_eq_true, ite_false, ite_true, one_mul, neg_mul,
      Option.some.injEq]
    · rw [then_compare_eq b₁ b₂]
      rcases lt_trichotomy ((m₁ : ℝ) * 2 ^ e₁) (m₂ * 2 ^ e₂) with h | h | h
      · rw [compare_lt_iff_lt.mpr h, compare_gt_iff_gt.mpr (neg_lt_neg h)]; rfl
      · rw [compare_eq_iff_eq.mpr h, compare_eq_iff_eq.mpr (by rw [h])]; rfl
      · rw [compare_gt_iff_gt.mpr h, compare_lt_iff_lt.mpr (neg_lt_neg h)]; rfl
    · exact (compare_lt_iff_lt.mpr (by linarith)).symm
    · exact (compare_gt_iff_gt.mpr (by linarith)).symm
    · rw [then_compare_eq b₁ b₂]

/-- Core's IEEE order of the unpacked models of finite words of an IEEE format is the order of
their real values. -/
theorem le_toModel_iff {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) {x y : Model fmt}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true) :
    (Model.toModel x).le (Model.toModel y) = true ↔ Model.toReal x ≤ Model.toReal y := by
  unfold UnpackedFloat.le
  rw [compare_toModel_eq hfmt hx hy, Option.any_some]
  rcases lt_trichotomy (Model.toReal x) (Model.toReal y) with h | h | h
  · rw [compare_lt_iff_lt.mpr h]; exact ⟨fun _ => h.le, fun _ => rfl⟩
  · rw [compare_eq_iff_eq.mpr h]; exact ⟨fun _ => h.le, fun _ => rfl⟩
  · rw [compare_gt_iff_gt.mpr h]
    exact ⟨fun h' => absurd h' (by decide), fun h' => absurd h' (not_le.2 h)⟩

end Compare

/-- The unpacked value of a native `Float32` value is the unpacked model of its import. -/
theorem unpack_eq_toModel_ofFloat32 (x : Float32) :
    x.toModel.unpack = Model.toModel (toModel (ExecFloat.Binary.ofFloat32 x : Binary32)) := by
  rw [ExecFloat.Binary.toModel_ofFloat32]
  exact (Model.toModel_ofFloat32Model _).symm

/-- Of finite native `Float32` values, `x < y` exactly when the real value of the import of `x` is
below that of `y`. -/
theorem lt_iff_toReal_ofFloat32_lt {x y : Float32} (hx : x.isFinite = true)
    (hy : y.isFinite = true) :
    x < y ↔ toReal (ExecFloat.Binary.ofFloat32 x : Binary32) <
      toReal (ExecFloat.Binary.ofFloat32 y : Binary32) := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at hx hy
  unfold isFinite at hx hy
  unfold toReal
  change (x.toModel.unpack.compare y.toModel.unpack == some .lt) = true ↔ _
  rw [unpack_eq_toModel_ofFloat32, unpack_eq_toModel_ofFloat32,
    compare_toModel_eq (by decide) hx hy, beq_iff_eq, Option.some.injEq, compare_lt_iff_lt]

/-- Of finite native `Float32` values, `x ≤ y` exactly when the real value of the import of `x` is
at most that of `y`. -/
theorem le_iff_toReal_ofFloat32_le {x y : Float32} (hx : x.isFinite = true)
    (hy : y.isFinite = true) :
    x ≤ y ↔ toReal (ExecFloat.Binary.ofFloat32 x : Binary32) ≤
      toReal (ExecFloat.Binary.ofFloat32 y : Binary32) := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at hx hy
  unfold isFinite at hx hy
  change x.toModel.unpack.le y.toModel.unpack = true ↔ _
  rw [unpack_eq_toModel_ofFloat32, unpack_eq_toModel_ofFloat32]
  exact le_toModel_iff (by decide) hx hy

/-- For an IEEE format, the unpacked model of FloatLib's absolute value is the unpacked absolute
value of the model, on every word. -/
theorem toModel_abs_eq_unpackedAbs {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (x : Model fmt) :
    Model.toModel (Model.abs x) = Float.Model.UnpackedFloat.abs (Model.toModel x) := by
  have hsigned := FloatFormat.supportsSignedZero_eq_true_of_isIEEE fmt hfmt
  have hsign := Model.modelSignBit_ofBitVec_unpackSign x
  unfold Model.abs Model.copySign
  simp only [hsigned, Bool.not_true, Bool.false_and, Bool.false_eq_true, ite_false,
    Model.signBit_posZero]
  cases hb : Model.signBit x
  · simp only [beq_self_eq_true, ite_true]
    rw [hb] at hsign
    have hpos : Float.Model.UnpackedFloat.Sign.ofBitVec (Float.Model.UnpackedFloat.unpackSign
        (spec := FloatFormat.toModel fmt) (Model.toModelBits x)) = .positive := by
      revert hsign
      cases Float.Model.UnpackedFloat.Sign.ofBitVec (Float.Model.UnpackedFloat.unpackSign
        (spec := FloatFormat.toModel fmt) (Model.toModelBits x)) <;> simp [Model.modelSignBit]
    unfold Model.toModel Float.Model.UnpackedFloat.unpack
    simp only [hpos]
    split_ifs <;> rfl
  · simp only [show (true == false) = false from rfl, Bool.false_eq_true, ite_false]
    rw [← Model.neg_eq_toggleSign_of_supportsSignedZero x hsigned, Model.toModel_neg hfmt]
    rw [hb] at hsign
    have hneg : Float.Model.UnpackedFloat.Sign.ofBitVec (Float.Model.UnpackedFloat.unpackSign
        (spec := FloatFormat.toModel fmt) (Model.toModelBits x)) = .negative := by
      revert hsign
      cases Float.Model.UnpackedFloat.Sign.ofBitVec (Float.Model.UnpackedFloat.unpackSign
        (spec := FloatFormat.toModel fmt) (Model.toModelBits x)) <;> simp [Model.modelSignBit]
    unfold Model.toModel Float.Model.UnpackedFloat.unpack
    simp only [hneg]
    split_ifs <;> rfl

/-- The import of the absolute value (`MathFunctions.abs`, Lean's `Float32.abs`) of a native
`Float32` value is FloatLib's absolute value of the import, with its NaN canonicalized, for every
input. -/
theorem toModel_ofFloat32_abs (x : Float32) :
    toModel (ExecFloat.Binary.ofFloat32 (MathFunctions.abs x) : Binary32) =
      Model.canonicalizeModel (Model.abs (toModel (ExecFloat.Binary.ofFloat32 x : Binary32))) := by
  rw [ExecFloat.Binary.toModel_ofFloat32, ExecFloat.Binary.toModel_ofFloat32]
  change Model.ofFloat32Model (Float32.Model.abs x.toModel) = _
  rw [Float32.Model.abs, Model.ofFloat32Model_pack]
  have h := congrArg (Model.ofModel FloatFormat.binary32) (toModel_abs_eq_unpackedAbs
    (fmt := FloatFormat.binary32) (by decide) (Model.ofFloat32Model x.toModel))
  rw [Model.toModel_ofFloat32Model] at h
  exact h.symm

/-- The import of the absolute value (`MathFunctions.abs`, Lean's `Float32.abs`) of a finite native
`Float32` value is finite. -/
theorem isFinite_ofFloat32_abs {x : Float32} (hx : x.isFinite = true) :
    isFinite (ExecFloat.Binary.ofFloat32 (MathFunctions.abs x) : Binary32) = true := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at hx
  unfold isFinite at hx ⊢
  rw [toModel_ofFloat32_abs, Model.isFinite_canonicalizeModel (by decide), Model.isFinite_abs]
  exact hx

/-- The import of the absolute value (`MathFunctions.abs`, Lean's `Float32.abs`) of a finite native
`Float32` value has the absolute real value of the import of the value. -/
theorem toReal_ofFloat32_abs {x : Float32} (hx : x.isFinite = true) :
    toReal (ExecFloat.Binary.ofFloat32 (MathFunctions.abs x) : Binary32) =
      |toReal (ExecFloat.Binary.ofFloat32 x : Binary32)| := by
  rw [← ExecFloat.Binary.isFinite_ofFloat32] at hx
  rw [← (isFinite_and_toReal_abs (by decide) hx).2]
  unfold toReal
  rw [toModel_ofFloat32_abs, Model.toReal_canonicalizeModel (by decide)]
  exact congrArg Model.toReal (ExecFloat.ModelCodec.decode_liftUnary Model.abs _).symm

section Native

open ExecFloat.Binary (ofFloat32)

/-- The import of the native binary32 one is the binary32 one. -/
theorem ofFloat32_one : (ofFloat32 (1 : Float32) : Binary32) = 1 := by
  rw [show (1 : Float32) = Float32.ofNat 1 from rfl, ExecFloat.Binary.ofFloat32_ofNat]
  rfl

/-- The import of the native binary32 zero is the binary32 zero. -/
theorem ofFloat32_zero : (ofFloat32 (0 : Float32) : Binary32) = 0 := by
  rw [show (0 : Float32) = Float32.ofNat 0 from rfl, ExecFloat.Binary.ofFloat32_ofNat]
  rfl

end Native

/-- A left fold of the IEEE maximum over finite values is finite and decodes to the left fold of
`max` over their real values. -/
theorem toReal_foldl_maximum {ι : Type} (f : ι → ExecFloat (Configured.Family format code plan)) :
    ∀ (l : List ι) (start : ExecFloat (Configured.Family format code plan)),
      isFinite start = true → (∀ i ∈ l, isFinite (f i) = true) →
      isFinite (l.foldl (fun acc i => Context.maximum acc (f i)) start) = true ∧
        toReal (l.foldl (fun acc i => Context.maximum acc (f i)) start) =
          l.foldl (fun acc i => max acc (toReal (f i))) (toReal start)
  | [], _, hstart, _ => ⟨hstart, rfl⟩
  | a :: l, start, hstart, hf => by
      have ha := hf a (List.mem_cons_self ..)
      obtain ⟨hfinite, hreal⟩ := toReal_foldl_maximum f l (Context.maximum start (f a))
        (isFinite_maximum hstart ha) (fun i hi => hf i (List.mem_cons_of_mem _ hi))
      exact ⟨hfinite, by
        rw [List.foldl_cons, List.foldl_cons, hreal, toReal_maximum hstart ha]⟩

/-- A finite `hypot` of operands of values `a` and `b` is `√(a² + b²)` rounded once. -/
theorem toReal_hypot {x y : Value} {a b : ℝ} (hformat : format.isIEEE = true)
    (hx : toReal x = a) (hy : toReal y = b) (hfinite : isFinite (Context.hypot x y) = true) :
    toReal (Context.hypot x y) = Model.roundAt format (√(a ^ 2 + b ^ 2)) := by
  subst hx hy
  exact ExecFloat.Binary.toReal_hypot_eq_roundAt x y hfinite

/-- `toReal_hypot` as an absolute bound for exact operands. -/
theorem abs_toReal_hypot_sub_le {x y : Value} {a b : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0) (hy : |toReal y - b| ≤ 0)
    (hfinite : isFinite (Context.hypot x y) = true) :
    |toReal (Context.hypot x y) - √(a ^ 2 + b ^ 2)| ≤
      Model.halfUlpAt format (√(a ^ 2 + b ^ 2)) := by
  rw [toReal_hypot hformat (by simpa [sub_eq_zero] using hx) (by simpa [sub_eq_zero] using hy)
    hfinite]
  exact Model.abs_roundAt_sub_le _ _

/-- `toReal_hypot` as a mixed bound for exact operands. -/
theorem mixedError_toReal_hypot {x y : Value} {a b : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0) (hy : MixedError (toReal y) b 0 0)
    (hfinite : isFinite (Context.hypot x y) = true) :
    MixedError (toReal (Context.hypot x y)) (√(a ^ 2 + b ^ 2)) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| toReal_hypot hformat
    (mixedError_zero_zero_iff.mp hx) (mixedError_zero_zero_iff.mp hy) hfinite

/-- A finite `hypot` of operands within `εx` and `εy` of `a` and `b` is within half an ulp of its
exact value plus `εx + εy` of `√(a² + b²)`, the norm being 1-Lipschitz in each coordinate. -/
theorem abs_toReal_hypot_sub_le_add {x y : Value} {a b εx εy : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ εx) (hy : |toReal y - b| ≤ εy)
    (hfinite : isFinite (Context.hypot x y) = true) :
    |toReal (Context.hypot x y) - √(a ^ 2 + b ^ 2)| ≤
      Model.halfUlpAt format (√(toReal x ^ 2 + toReal y ^ 2)) + (εx + εy) := by
  rw [toReal_hypot hformat rfl rfl hfinite]
  have h := (abs_norm_sub_norm_le (⟨toReal x, toReal y⟩ : ℂ) ⟨a, b⟩).trans
    (Complex.norm_le_abs_re_add_abs_im _)
  simp only [Complex.norm_def, Complex.normSq_mk, Complex.sub_re, Complex.sub_im] at h
  rw [show toReal x * toReal x + toReal y * toReal y = toReal x ^ 2 + toReal y ^ 2 by ring,
    show a * a + b * b = a ^ 2 + b ^ 2 by ring] at h
  calc _ ≤ |Model.roundAt format (√(toReal x ^ 2 + toReal y ^ 2)) -
          √(toReal x ^ 2 + toReal y ^ 2)| +
        |√(toReal x ^ 2 + toReal y ^ 2) - √(a ^ 2 + b ^ 2)| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add (Model.abs_roundAt_sub_le _ _) (h.trans (add_le_add hx hy))

/-- In an IEEE format, `tan` of a finite configured value is finite when the tangent is below the
overflow threshold in magnitude. -/
theorem isFinite_tan {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hrange : |Real.tan (toReal x)| < Model.Transcendentals.Certified.overflowThreshold format) :
    isFinite (Context.tan x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.tan, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  exact TorchLean.ConfiguredBinary.Elementary.isFinite_tan hformat hx hrange

/-- In an IEEE format, `tan` of an exact finite operand of value `a` with `|tan a|` below the
overflow threshold is within half an ulp of `tan a`. -/
theorem abs_toReal_tan_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true)
    (hrange : |Real.tan a| < Model.Transcendentals.Certified.overflowThreshold format) :
    |toReal (Context.tan x) - Real.tan a| ≤ Model.halfUlpAt format (Real.tan a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  have hfinite := isFinite_tan hformat hxf (ha ▸ hrange)
  rw [ConfiguredBinary.toReal_tan hxf hfinite hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite `tan` of an exact finite operand is rounded once: a mixed bound. -/
theorem mixedError_toReal_tan {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true)
    (hfinite : isFinite (Context.tan x) = true) :
    MixedError (toReal (Context.tan x)) (Real.tan a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_tan hxf hfinite hformat, ha]

/-- In an IEEE format, `exp2` of a finite configured value `x` is finite when `2 ^ x` is below
the overflow threshold. -/
theorem isFinite_exp2 {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hrange : (2 : ℝ) ^ toReal x < Model.Transcendentals.Certified.overflowThreshold format) :
    isFinite (Context.exp2 x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.exp2, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  exact TorchLean.ConfiguredBinary.Elementary.isFinite_exp2 hformat hx hrange

/-- In an IEEE format, `exp2` of an exact finite operand of value `a` with `2 ^ a` below the
overflow threshold is within half an ulp of `2 ^ a`. -/
theorem abs_toReal_exp2_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true)
    (hrange : (2 : ℝ) ^ a < Model.Transcendentals.Certified.overflowThreshold format) :
    |toReal (Context.exp2 x) - (2 : ℝ) ^ a| ≤ Model.halfUlpAt format ((2 : ℝ) ^ a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  have hfinite := isFinite_exp2 hformat hxf (ha ▸ hrange)
  rw [ConfiguredBinary.toReal_exp2 hxf hfinite hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite `exp2` of an exact finite operand is rounded once: a mixed bound. -/
theorem mixedError_toReal_exp2 {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true)
    (hfinite : isFinite (Context.exp2 x) = true) :
    MixedError (toReal (Context.exp2 x)) ((2 : ℝ) ^ a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_exp2 hxf hfinite hformat, ha]

/-- In an IEEE format, `log2` of a positive finite configured value `x` is finite when
`logb 2 x` is below the overflow threshold in magnitude. -/
theorem isFinite_log2 {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hpositive : 0 < toReal x)
    (hrange :
      |Real.logb 2 (toReal x)| < Model.Transcendentals.Certified.overflowThreshold format) :
    isFinite (Context.log2 x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.log2, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  refine TorchLean.ConfiguredBinary.Elementary.isFinite_logb hformat (by norm_num) hx hpositive ?_
  exact_mod_cast hrange

/-- In an IEEE format, `log2` of an exact finite operand of positive value `a` with
`|logb 2 a|` below the overflow threshold is within half an ulp of `logb 2 a`. -/
theorem abs_toReal_log2_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true) (hpositive : 0 < a)
    (hrange : |Real.logb 2 a| < Model.Transcendentals.Certified.overflowThreshold format) :
    |toReal (Context.log2 x) - Real.logb 2 a| ≤ Model.halfUlpAt format (Real.logb 2 a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  have hfinite := isFinite_log2 hformat hxf (ha ▸ hpositive) (ha ▸ hrange)
  simp only [Context.log2] at hfinite ⊢
  rw [ConfiguredBinary.toReal_logb (by norm_num) hxf (ha ▸ hpositive)
      hfinite hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite `log2` of an exact finite operand is rounded once: a mixed bound. The finite result
makes the operand positive. -/
theorem mixedError_toReal_log2 {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true)
    (hfinite : isFinite (Context.log2 x) = true) :
    MixedError (toReal (Context.log2 x)) (Real.logb 2 a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  simp only [Context.log2] at hfinite ⊢
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_logb (by norm_num) hxf
      (ConfiguredBinary.toReal_pos_of_isFinite_logb hxf hfinite hformat) hfinite
      hformat, ha]
    norm_num

/-- In an IEEE format, `log10` of a positive finite configured value `x` is finite when
`logb 10 x` is below the overflow threshold in magnitude. -/
theorem isFinite_log10 {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hpositive : 0 < toReal x)
    (hrange :
      |Real.logb 10 (toReal x)| < Model.Transcendentals.Certified.overflowThreshold format) :
    isFinite (Context.log10 x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.log10, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  refine TorchLean.ConfiguredBinary.Elementary.isFinite_logb hformat (by norm_num) hx hpositive ?_
  exact_mod_cast hrange

/-- In an IEEE format, `log10` of an exact finite operand of positive value `a` with
`|logb 10 a|` below the overflow threshold is within half an ulp of `logb 10 a`. -/
theorem abs_toReal_log10_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true) (hpositive : 0 < a)
    (hrange : |Real.logb 10 a| < Model.Transcendentals.Certified.overflowThreshold format) :
    |toReal (Context.log10 x) - Real.logb 10 a| ≤ Model.halfUlpAt format (Real.logb 10 a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  have hfinite := isFinite_log10 hformat hxf (ha ▸ hpositive) (ha ▸ hrange)
  simp only [Context.log10] at hfinite ⊢
  rw [ConfiguredBinary.toReal_logb (by norm_num) hxf (ha ▸ hpositive)
      hfinite hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite `log10` of an exact finite operand is rounded once: a mixed bound. The finite result
makes the operand positive. -/
theorem mixedError_toReal_log10 {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true)
    (hfinite : isFinite (Context.log10 x) = true) :
    MixedError (toReal (Context.log10 x)) (Real.logb 10 a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  simp only [Context.log10] at hfinite ⊢
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_logb (by norm_num) hxf
      (ConfiguredBinary.toReal_pos_of_isFinite_logb hxf hfinite hformat) hfinite
      hformat, ha]
    norm_num

/-- In an IEEE format, `asinh` of a finite configured value is finite. -/
theorem isFinite_asinh {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true) :
    isFinite (Context.asinh x) = true := by
  unfold ExecFloat.Binary.isFinite at *
  simp only [Context.asinh, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  exact TorchLean.ConfiguredBinary.Elementary.isFinite_asinh hformat hx

/-- `asinh` of an exact finite operand is rounded once: an absolute bound. -/
theorem abs_toReal_asinh_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true) :
    |toReal (Context.asinh x) - Real.arsinh a| ≤ Model.halfUlpAt format (Real.arsinh a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  rw [ConfiguredBinary.toReal_asinh hxf hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- `asinh` of an exact finite operand is rounded once: a mixed bound. -/
theorem mixedError_toReal_asinh {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true) :
    MixedError (toReal (Context.asinh x)) (Real.arsinh a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_asinh hxf hformat, ha]

/-- `acosh` of an exact finite operand is rounded once: an absolute bound. -/
theorem abs_toReal_acosh_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true) (hdomain : 1 ≤ a) :
    |toReal (Context.acosh x) - Real.arcosh a| ≤ Model.halfUlpAt format (Real.arcosh a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  rw [ConfiguredBinary.toReal_acosh hxf (ha ▸ hdomain) hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- `acosh` of a finite configured value at least one is finite. -/
theorem isFinite_acosh {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hdomain : 1 ≤ toReal x) : isFinite (Context.acosh x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.acosh, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  exact ConfiguredBinary.Elementary.isFinite_acosh hformat hx hdomain

/-- A finite `acosh` of an exact finite operand is rounded once: a mixed bound. The finite result
makes the operand at least one. -/
theorem mixedError_toReal_acosh {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true) (hfinite : isFinite (Context.acosh x) = true) :
    MixedError (toReal (Context.acosh x)) (Real.arcosh a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_acosh hxf
      (ConfiguredBinary.one_le_toReal_of_isFinite_acosh hxf hfinite hformat)
      hformat, ha]

/-- In an IEEE format, `atanh` of a finite configured value `x` in `(-1, 1)` is finite when
`artanh x` is below the overflow threshold in magnitude. -/
theorem isFinite_atanh {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hdomain : |toReal x| < 1)
    (hrange : |Real.artanh (toReal x)| < Model.Transcendentals.Certified.overflowThreshold format) :
    isFinite (Context.atanh x) = true := by
  unfold ExecFloat.Binary.isFinite ExecFloat.Binary.toReal at *
  simp only [Context.atanh, ExecFloat.Binary.toModel,
    Configured.Family.toModel, ExecFloat.ModelCodec.decode_liftUnary] at *
  exact TorchLean.ConfiguredBinary.Elementary.isFinite_atanh hformat hx hdomain hrange

/-- In an IEEE format, `atanh` of an exact finite operand of value `a` in `(-1, 1)` with
`|artanh a|` below the overflow threshold is within half an ulp of `artanh a`. -/
theorem abs_toReal_atanh_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0)
    (hxf : isFinite x = true) (hdomain : |a| < 1)
    (hrange : |Real.artanh a| < Model.Transcendentals.Certified.overflowThreshold format) :
    |toReal (Context.atanh x) - Real.artanh a| ≤ Model.halfUlpAt format (Real.artanh a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  have hfinite := isFinite_atanh hformat hxf (ha ▸ hdomain) (ha ▸ hrange)
  rw [ConfiguredBinary.toReal_atanh hxf (ha ▸ hdomain) hfinite hformat, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite `atanh` of an exact finite operand is rounded once: a mixed bound. The finite result
puts the operand in `(-1, 1)`. -/
theorem mixedError_toReal_atanh {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0)
    (hxf : isFinite x = true)
    (hfinite : isFinite (Context.atanh x) = true) :
    MixedError (toReal (Context.atanh x)) (Real.artanh a) (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [ConfiguredBinary.toReal_atanh hxf
      (ConfiguredBinary.abs_toReal_lt_one_of_isFinite_atanh hxf hfinite hformat)
      hfinite hformat, ha]

/-- A finite configured fused multiply-add is within half an ulp of the exact `x y + z` of its
operands' values, which it rounds once (`ConfiguredBinary.toReal_fma`): the local rounding, which
`roundoff` composes with the operands' errors as it composes FloatLib's `abs_toReal_mul_sub_le`
for a product. -/
theorem abs_toReal_fma_sub_le {x y z : Value} (hformat : format.isIEEE = true)
    (hfinite : isFinite (ExecFloat.fma x y z) = true) :
    |toReal (ExecFloat.fma x y z) - (toReal x * toReal y + toReal z)| ≤
      Model.halfUlpAt format (toReal x * toReal y + toReal z) := by
  have h : toReal (ExecFloat.fma x y z) =
      Model.roundAt format (toReal x * toReal y + toReal z) :=
    ConfiguredBinary.toReal_fma x y z hfinite hformat
  rw [h]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite configured fused multiply-add has the mixed error of one rounding against the exact
`x y + z` of its operands' values, as FloatLib's `mul_rounding` for a product. -/
theorem fma_rounding {x y z : Value} (hformat : format.isIEEE = true)
    (hfinite : isFinite (ExecFloat.fma x y z) = true) :
    MixedError (toReal (ExecFloat.fma x y z)) (toReal x * toReal y + toReal z)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt
    (ConfiguredBinary.toReal_fma x y z hfinite hformat)

/-- FloatLib's reference fused multiply-add, the specification of its selected kernel's capability,
computes the kernel's words, so `roundoff` reads a reference written out as the kernel and bounds it
with `abs_toReal_fma_sub_le` and `fma_rounding`. -/
theorem configuredSpecFma_eq_fma (x y z : Value) :
    Configured.Spec.fma x y z = ExecFloat.fma x y z := by
  rw [ExecFloat.Proof.fma_eq_spec, ExecFloat.Spec.fma, ExecFloat.Fma.spec,
    ExecFloat.Capability.HasSpec.spec_eq (spec := Configured.Spec.fma)]

/-- A finite configured cube root, FloatLib's `rootn x 3`, of a finite value rounds the real cube
root of its value once. FloatLib's `toReal_rootn_eq_roundAt` rounds `-|a| ^ (1 / 3)` where the sign
bit is set and `|a| ^ (1 / 3)` elsewhere, which is `cbrt a` at every finite value, a
zero of either sign included. -/
theorem toReal_cbrt {x : Value} (hformat : format.isIEEE = true) (hx : isFinite x = true)
    (hfinite : isFinite (ExecFloat.Binary.rootn x 3) = true) :
    toReal (ExecFloat.Binary.rootn x 3) = Model.roundAt format (cbrt (toReal x)) := by
  rw [ExecFloat.Binary.toReal_rootn_eq_roundAt x 3 hx hfinite hformat]
  congr 1
  unfold cbrt
  rcases lt_or_ge (toReal x) 0 with hneg | hnonneg
  · have hsign : ExecFloat.Binary.signBit x = true := by
      by_contra h
      exact absurd hneg (not_lt.mpr
        (Model.toReal_nonneg_of_signBit_eq_false (x := toModel x)
          (by simpa [ExecFloat.Binary.signBit] using h)))
    simp [hsign, hneg, abs_of_neg hneg, one_div]
  · rcases ExecFloat.Binary.isZero_or_signBit_eq_false_of_toReal_nonneg hx hnonneg with hz | hsign
    · rw [(ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hx).mp hz]
      simp [Real.zero_rpow]
    · simp [hsign, not_lt.mpr hnonneg, abs_of_nonneg hnonneg, one_div]

/-- A finite cube root of an exact finite operand is rounded once: an absolute bound. -/
theorem abs_toReal_cbrt_sub_le {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ 0) (hxf : isFinite x = true)
    (hfinite : isFinite (ExecFloat.Binary.rootn x 3) = true) :
    |toReal (ExecFloat.Binary.rootn x 3) - cbrt a| ≤
      Model.halfUlpAt format (cbrt a) := by
  have ha : toReal x = a := by simpa [sub_eq_zero] using hx
  rw [toReal_cbrt hformat hxf hfinite, ha]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite cube root of an exact finite operand is rounded once: a mixed bound. -/
theorem mixedError_toReal_cbrt {x : Value} {a : ℝ} (hformat : format.isIEEE = true)
    (hx : MixedError (toReal x) a 0 0) (hxf : isFinite x = true)
    (hfinite : isFinite (ExecFloat.Binary.rootn x 3) = true) :
    MixedError (toReal (ExecFloat.Binary.rootn x 3)) (cbrt a)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) := by
  have ha := mixedError_zero_zero_iff.mp hx
  exact ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <| by
    rw [toReal_cbrt hformat hxf hfinite, ha]

/-- The logistic function is `1 / 4`-Lipschitz: its derivative `σ (1 - σ)` is at most `1 / 4`. -/
private theorem abs_sigmoid_sub_sigmoid_le (x a : ℝ) :
    |Real.sigmoid x - Real.sigmoid a| ≤ |x - a| / 4 := by
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (s := Set.univ) (f := Real.sigmoid)
    (C := 1 / 4) (fun _ _ => differentiableAt_sigmoid)
    (fun t _ => by
      have h0 := Real.sigmoid_pos t
      have h1 := Real.sigmoid_lt_one t
      simp only [Real.deriv_sigmoid, Real.norm_eq_abs]
      rw [abs_of_pos (mul_pos h0 (by linarith))]
      nlinarith [sq_nonneg (Real.sigmoid t - 1 / 2)])
    convex_univ (Set.mem_univ a) (Set.mem_univ x)
  simp only [Real.norm_eq_abs] at h
  linarith

/-- For `z` and `e` nonnegative, `1 / (1 + z)` and `z / (1 + z)` are within `|z - e|` of the same
quotients at `e`. -/
private theorem abs_sigmoid_quotient_sub_le {z e : ℝ} (hz : 0 ≤ z) (he : 0 ≤ e) (positive : Bool) :
    |(if positive then 1 else z) / (1 + z) - (if positive then 1 else e) / (1 + e)| ≤ |z - e| := by
  have hd : 1 ≤ (1 + z) * (1 + e) := by nlinarith
  have hpos : 0 < (1 + z) * (1 + e) := by linarith
  have hz1 : 1 + z ≠ 0 := by linarith
  have he1 : 1 + e ≠ 0 := by linarith
  cases positive
  · have h : z / (1 + z) - e / (1 + e) = (z - e) / ((1 + z) * (1 + e)) := by
      field_simp
      ring
    simp only [Bool.false_eq_true, ↓reduceIte, h, abs_div, abs_of_pos hpos]
    exact div_le_self (abs_nonneg _) hd
  · have h : 1 / (1 + z) - 1 / (1 + e) = -(z - e) / ((1 + z) * (1 + e)) := by
      field_simp
      ring
    simp only [↓reduceIte, h, abs_div, abs_neg, abs_of_pos hpos]
    exact div_le_self (abs_nonneg _) hd

/-- If `d` is `1 + z` rounded, with `1 ≤ d`, `0 ≤ z` and `0 ≤ N ≤ 1`, then `N / d` rounded is within
`2 (u + η)` of `N / (1 + z)`. -/
private theorem abs_roundAt_div_sub_le {N z d : ℝ} (hN0 : 0 ≤ N) (hN1 : N ≤ 1) (hz : 0 ≤ z)
    (hd1 : 1 ≤ d) (hd : d = Model.roundAt format (1 + z)) :
    |Model.roundAt format (N / d) - N / (1 + z)| ≤
      2 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have hη := (Model.underflowErrorAt_pos format).le
  have hz1 : (0 : ℝ) < 1 + z := by linarith
  have hd0 : (0 : ℝ) < d := by linarith
  have hround := Model.abs_roundAt_sub_le_unitRoundoffAt format (1 + z)
  rw [← hd, abs_of_pos hz1] at hround
  have hsplit : N / d - N / (1 + z) = N / d * ((1 + z - d) / (1 + z)) := by
    field_simp
  have hq : |N / d| ≤ 1 := by
    rw [abs_of_nonneg (div_nonneg hN0 hd0.le), div_le_one hd0]
    linarith
  have hrel : |(1 + z - d) / (1 + z)| ≤
      Model.unitRoundoffAt format + Model.underflowErrorAt format := by
    rw [abs_div, abs_of_pos hz1, div_le_iff₀ hz1, abs_sub_comm]
    nlinarith [mul_nonneg hη hz]
  calc |Model.roundAt format (N / d) - N / (1 + z)|
      ≤ |Model.roundAt format (N / d) - N / d| + |N / d - N / (1 + z)| := abs_sub_le _ _ _
    _ ≤ (Model.unitRoundoffAt format * |N / d| + Model.underflowErrorAt format) +
        |N / d| * |(1 + z - d) / (1 + z)| := by
      rw [hsplit, abs_mul]
      exact add_le_add (Model.abs_roundAt_sub_le_unitRoundoffAt format _) le_rfl
    _ ≤ (Model.unitRoundoffAt format * 1 + Model.underflowErrorAt format) +
        1 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by
      gcongr
    _ = 2 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by ring

/-- In an IEEE format the configured exponential of a finite nonpositive value `w` is finite and
rounds `exp w` once, to a value in `[0, 1]`. -/
private theorem exp_of_nonpos {w : Value} (hformat : format.isIEEE = true)
    (hw : isFinite w = true) (hnonpos : toReal w ≤ 0) :
    isFinite (MathFunctions.exp w) = true ∧
      toReal (MathFunctions.exp w) = Model.roundAt format (Real.exp (toReal w)) ∧
      0 ≤ toReal (MathFunctions.exp w) ∧ toReal (MathFunctions.exp w) ≤ 1 := by
  rw [ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE w hformat]
  have hexp1 : Real.exp (toReal w) ≤ 1 := Real.exp_le_one_iff.mpr hnonpos
  have hreal := ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt (budget := {}) hw
    (hexp1.trans_lt (Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat))
    hformat
  refine ⟨ExecFloat.Binary.CorrectlyRounded.isFinite_exp_of_nonpos hw hnonpos hformat, hreal,
    ?_, ?_⟩
  · rw [hreal]
    exact Model.roundAt_nonneg format (Real.exp_pos _).le
  · rw [hreal]
    calc _ ≤ Model.roundAt format 1 := Model.roundAt_mono format hexp1
      _ = 1 := Model.roundAt_one format

/-- If `z` and `e` are nonnegative and within `u + η`, `N` is `1` or `z`, and `r` is within
`2 (u + η)` of `N / (1 + z)`, then `r` is within `3 (u + η)` of the same quotient at `e`. -/
private theorem abs_sub_sigmoid_quotient_le {r N z e : ℝ} (positive : Bool)
    (hN : N = if positive then 1 else z) (hz : 0 ≤ z) (he : 0 ≤ e)
    (hze : |z - e| ≤ Model.unitRoundoffAt format + Model.underflowErrorAt format)
    (hr : |r - N / (1 + z)| ≤ 2 * (Model.unitRoundoffAt format + Model.underflowErrorAt format)) :
    |r - (if positive then 1 else e) / (1 + e)| ≤
      3 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by
  have h := abs_sigmoid_quotient_sub_le hz he positive
  rw [← hN] at h
  calc _ ≤ |r - N / (1 + z)| + |N / (1 + z) - (if positive then 1 else e) / (1 + e)| :=
        abs_sub_le _ _ _
    _ ≤ _ := by linarith

/-- In an IEEE format the configured `sigmoid` of a finite value is finite and within `3 (u + η)`
of `Real.sigmoid` of its value. -/
private theorem isFinite_and_abs_sigmoid_sub_le {x : Value} (hformat : format.isIEEE = true)
    (hxf : isFinite x = true) :
    isFinite (Context.sigmoid x) = true ∧
      |toReal (Context.sigmoid x) - Real.sigmoid (toReal x)| ≤
        3 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have hη := (Model.underflowErrorAt_pos format).le
  have hneg : toReal (-x) = -toReal x := mixedError_zero_zero_iff.mp
    (ExecFloat.Binary.mixedError_toReal_neg hxf (mixedError_zero_zero_iff.mpr rfl))
  -- the exponent `w` is `-x` where `x` is positive and `x` otherwise, so it is at most zero, and
  -- `σ x` is `n / (1 + exp w)` with `n` one or `exp w`
  have hbranch : ∀ positive : Bool, decide (x > 0) = positive →
      isFinite (if positive then -x else x) = true ∧ toReal (if positive then -x else x) ≤ 0 ∧
        Real.sigmoid (toReal x) =
          (if positive then 1 else Real.exp (toReal (if positive then -x else x))) /
            (1 + Real.exp (toReal (if positive then -x else x))) := by
    have hlt : (0 : Value) < x ↔ 0 < toReal x := by
      have h := ExecFloat.Binary.lt_iff_toReal_lt (left := (0 : Value)) (right := x)
        ExecFloat.Binary.isFinite_zero hxf
      rwa [ExecFloat.Binary.toReal_zero] at h
    have he := Real.exp_pos (toReal x)
    rintro (_ | _) hp
    · have hle : toReal x ≤ 0 := not_lt.mp fun h => absurd (hlt.mpr h) (of_decide_eq_false hp)
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine ⟨hxf, hle, ?_⟩
      rw [Real.sigmoid_def, Real.exp_neg]
      field_simp
      ring
    · have h := hlt.mp (of_decide_eq_true hp)
      simp only [↓reduceIte, ExecFloat.Binary.isFinite_neg, hneg]
      exact ⟨hxf, by linarith, by rw [Real.sigmoid_def, one_div]⟩
  rw [show Context.sigmoid x = Numeric.sigmoid x from rfl]
  unfold Numeric.sigmoid
  simp only [configured_supported hformat, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  generalize hp : decide (x > 0) = positive
  obtain ⟨hwf, hw0, hsig⟩ := hbranch positive hp
  rw [hsig]
  generalize (if positive then -x else x) = w at hwf hw0 ⊢
  obtain ⟨hzf, hz, hz0, hz1⟩ := exp_of_nonpos hformat hwf hw0
  have he0 : 0 ≤ Real.exp (toReal w) := (Real.exp_pos _).le
  have hze : |toReal (MathFunctions.exp w) - Real.exp (toReal w)| ≤
      Model.unitRoundoffAt format + Model.underflowErrorAt format := by
    rw [hz]
    refine (Model.abs_roundAt_sub_le_unitRoundoffAt format _).trans ?_
    rw [abs_of_nonneg he0]
    nlinarith [Real.exp_le_one_iff.mpr hw0]
  generalize MathFunctions.exp w = z at hzf hz hz0 hz1 hze ⊢
  rw [configured_addWithFlags_fst]
  have hNr : toReal (if positive = true then (1 : Value) else z) =
      if positive = true then 1 else toReal z := by
    cases positive <;> simp [ExecFloat.Binary.toReal_one hformat]
  have hNf : isFinite (if positive = true then (1 : Value) else z) = true := by
    cases positive <;> simp [ExecFloat.Binary.isFinite_one hformat, hzf]
  generalize (if positive = true then (1 : Value) else z) = N at hNr hNf ⊢
  have hN0 : 0 ≤ toReal N := by
    rw [hNr]
    split <;> linarith
  have hN1 : toReal N ≤ 1 := by
    rw [hNr]
    split <;> linarith
  have hd1 : 1 ≤ Model.roundAt format (1 + toReal z) :=
    calc (1 : ℝ) = Model.roundAt format 1 := (Model.roundAt_one format).symm
      _ ≤ _ := Model.roundAt_mono format (by linarith)
  have hbound : ∀ r : ℝ,
      |r - toReal N / (1 + toReal z)| ≤
        2 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) →
      |r - (if positive = true then 1 else Real.exp (toReal w)) / (1 + Real.exp (toReal w))| ≤
        3 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) :=
    fun _ hr => abs_sub_sigmoid_quotient_le positive hNr hz0 he0 hze hr
  generalize (if positive = true then 1 else Real.exp (toReal w)) / (1 + Real.exp (toReal w)) =
    target at hbound ⊢
  split_ifs with hflags
  · -- no range flag: `1 + z` is finite and at least one, and the quotient rounds once
    obtain ⟨hdf, -⟩ := isFinite_add_of_flags_eq_zero (beq_iff_eq.mp hflags)
    have hd := ExecFloat.Binary.toReal_add_eq_roundAt hdf hformat
    rw [ExecFloat.Binary.toReal_one hformat] at hd
    have hdz : ExecFloat.Binary.isZero (1 + z) = false := by
      cases h : ExecFloat.Binary.isZero (1 + z)
      · rfl
      · have := (ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hdf).mp h
        linarith
    have hqf : isFinite (N / (1 + z)) = true :=
      ExecFloat.Binary.isFinite_div_of_mixedError hNf hdf hdz (mixedError_zero_zero_iff.mpr rfl)
        (by
          simp only [add_zero, one_mul]
          rw [hd, abs_div, abs_of_nonneg hN0, abs_of_pos (by linarith)]
          exact ((div_le_one (by linarith)).mpr (hN1.trans hd1)).trans
            (Model.one_le_toReal_posMaxFinite format))
        hformat
    refine ⟨hqf, hbound _ ?_⟩
    rw [ExecFloat.Binary.toReal_div_eq_roundAt hdf hqf hformat, hd]
    exact abs_roundAt_div_sub_le hN0 hN1 hz0 hd1 rfl
  · -- a range flag: `recover` rounds the exact `N / (1 + z)` once
    have hflags' : (Numeric.QuotientArithmetic.addWithFlags 1 z).2 ≠ 0 :=
      fun h => hflags (beq_iff_eq.mpr h)
    have hcast : ∀ v : Value, (((ExecFloat.Binary.toRat? v).getD 0 : ℚ) : ℝ) = toReal v :=
      cast_toRat_eq_toReal
    have hq : (((ExecFloat.Binary.toRat? N).getD 0 /
        ((ExecFloat.Binary.toRat? (1 : Value)).getD 0 + (ExecFloat.Binary.toRat? z).getD 0) : ℚ) :
          ℝ) = toReal N / (1 + toReal z) := by
      rw [Rat.cast_div, Rat.cast_add, hcast, hcast, hcast, ExecFloat.Binary.toReal_one hformat]
    have hden : (ExecFloat.Binary.toRat? (1 : Value)).getD 0 +
        (ExecFloat.Binary.toRat? z).getD 0 ≠ 0 := by
      intro h
      have h' := congrArg (fun v : ℚ => (v : ℝ)) h
      simp only [Rat.cast_add, hcast, ExecFloat.Binary.toReal_one hformat, Rat.cast_zero] at h'
      linarith
    have hq1 : |toReal N / (1 + toReal z)| ≤ 1 := by
      rw [abs_of_nonneg (div_nonneg hN0 (by linarith))]
      exact (div_le_one (by linarith)).mpr (by linarith)
    obtain ⟨hDf, hD⟩ : isFinite (ExecFloat.Binary.ofModel (Model.ofRat format
          ((ExecFloat.Binary.toRat? N).getD 0 / ((ExecFloat.Binary.toRat? (1 : Value)).getD 0 +
            (ExecFloat.Binary.toRat? z).getD 0))) : Value) = true ∧
        toReal (ExecFloat.Binary.ofModel (Model.ofRat format
          ((ExecFloat.Binary.toRat? N).getD 0 / ((ExecFloat.Binary.toRat? (1 : Value)).getD 0 +
            (ExecFloat.Binary.toRat? z).getD 0))) : Value) =
          Model.roundAt format (toReal N / (1 + toReal z)) := by
      rw [← hq]
      exact configured_decode_rounding (format := format) (plan := plan) (code := code) _ hformat
        (by rw [hq]; exact hq1.trans (Model.one_le_toReal_posMaxFinite format))
        (configured_decode _)
    rw [configured_recover (q := (ExecFloat.Binary.toRat? N).getD 0 /
        ((ExecFloat.Binary.toRat? (1 : Value)).getD 0 + (ExecFloat.Binary.toRat? z).getD 0))
      hflags' ?_ ?_]
    · split_ifs with hrz
      · obtain ⟨hq0, hO⟩ := hrz
        have hreal := congrArg (fun v : ℚ => (v : ℝ)) hq0
        simp only [hq, Rat.cast_zero] at hreal
        have hO0 : toReal (N / (1 + z)) = 0 := by
          rw [← hcast, hO, Option.getD_some, Rat.cast_zero]
        refine ⟨Model.Algebraic.isFinite_of_toRat?_eq_some hO, hbound _ ?_⟩
        rw [hO0, hreal, sub_self, abs_zero]
        positivity
      · refine ⟨hDf, hbound _ ?_⟩
        rw [hD]
        calc _ ≤ Model.unitRoundoffAt format * |toReal N / (1 + toReal z)| +
              Model.underflowErrorAt format := Model.abs_roundAt_sub_le_unitRoundoffAt format _
          _ ≤ Model.unitRoundoffAt format * 1 + Model.underflowErrorAt format := by gcongr
          _ ≤ _ := by linarith
    · intro i
      fin_cases i
      exacts [hNf, ExecFloat.Binary.isFinite_one hformat, hzf]
    · refine congrArg₂ Numeric.Exact.mk rfl ?_
      change (TorchLean.Numeric.CoefficientTree.primal (Numeric.Coefficients.scalar
        ((ExecFloat.Binary.toRat? (1 : Value)).getD 0 + (ExecFloat.Binary.toRat? z).getD 0)) !=
          0) = true
      simpa [TorchLean.Numeric.CoefficientTree.primal] using hden

/-- In an IEEE format the configured `sigmoid` of a finite value is finite. -/
theorem isFinite_sigmoid {x : Value} (hformat : format.isIEEE = true) (hxf : isFinite x = true) :
    isFinite (Context.sigmoid x) = true :=
  (isFinite_and_abs_sigmoid_sub_le hformat hxf).1

/-- In an IEEE format the configured `sigmoid` of a finite value within `ε` of `a` is within
`ε / 4 + 3 * (u + η)` of `Real.sigmoid a`, for the unit roundoff `u` and the underflow error `η`. -/
theorem abs_toReal_sigmoid_sub_le {x : Value} {a ε : ℝ} (hformat : format.isIEEE = true)
    (hx : |toReal x - a| ≤ ε) (hxf : isFinite x = true) :
    |toReal (Context.sigmoid x) - Real.sigmoid a| ≤
      ε / 4 + 3 * (Model.unitRoundoffAt format + Model.underflowErrorAt format) := by
  have h := (isFinite_and_abs_sigmoid_sub_le hformat hxf).2
  have hl := abs_sigmoid_sub_sigmoid_le (toReal x) a
  calc _ ≤ |toReal (Context.sigmoid x) - Real.sigmoid (toReal x)| +
        |Real.sigmoid (toReal x) - Real.sigmoid a| := abs_sub_le _ _ _
    _ ≤ _ := by linarith

attribute [roundoff_rule] isFinite_floor isFinite_ceil isFinite_round isFinite_trunc
  abs_toReal_floor_sub_le abs_toReal_ceil_sub_le abs_toReal_round_sub_le abs_toReal_trunc_sub_le
  mixedError_toReal_floor mixedError_toReal_ceil mixedError_toReal_round mixedError_toReal_trunc
  isFinite_abs isFinite_copysign mixedError_toReal_copysign abs_toReal_copysign_sub_le
  isNaN_eq_false_of_isFinite isInf_eq_false_of_isFinite not_beq_self_of_isFinite
      abs_toReal_hypot_sub_le
  mixedError_toReal_hypot isFinite_quietNaN abs_toReal_quietNaN_sub_le mixedError_toReal_quietNaN
  isFinite_extremaTie abs_toReal_extremaTie_sub_le mixedError_toReal_extremaTie
  toReal_maximum_zero isFinite_maximum_zero toReal_maximum isFinite_maximum toReal_minimum
  isFinite_minimum isFinite_ratCast_half toReal_ratCast_half
  isFinite_mulDiv abs_toReal_mulDiv_sub_le mixedError_toReal_mulDiv
  isFinite_fmod abs_toReal_fmod_sub_le mixedError_toReal_fmod
  isFinite_tan abs_toReal_tan_sub_le mixedError_toReal_tan
  isFinite_exp2 abs_toReal_exp2_sub_le mixedError_toReal_exp2
  isFinite_log2 abs_toReal_log2_sub_le mixedError_toReal_log2
  isFinite_log10 abs_toReal_log10_sub_le mixedError_toReal_log10
  isFinite_asinh abs_toReal_asinh_sub_le mixedError_toReal_asinh
  abs_toReal_acosh_sub_le isFinite_acosh mixedError_toReal_acosh
  isFinite_atanh abs_toReal_atanh_sub_le mixedError_toReal_atanh
  abs_toReal_fma_sub_le fma_rounding configuredSpecFma_eq_fma
  abs_toReal_cbrt_sub_le mixedError_toReal_cbrt
  isFinite_sigmoid abs_toReal_sigmoid_sub_le

-- After `abs_toReal_hypot_sub_le`, which keeps the a priori budget of exact operands.
attribute [roundoff_rule] abs_toReal_hypot_sub_le_add

section RoundedExtrema

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- A rounded real is never a NaN (`NF.maximum_eq_max`), so the IEEE maximum of rounded reals has
the larger value. -/
theorem val_maximum_rounded {format : FloatFormat} (a b : Rounded format) :
    (Context.maximum a b).val = max a.val b.val := by
  rw [TorchLean.NF.maximum_eq_max, Rounded.val_max]

/-- A rounded real is never a NaN (`NF.minimum_eq_min`), so the IEEE minimum of rounded reals has
the smaller value. -/
theorem val_minimum_rounded {format : FloatFormat} (a b : Rounded format) :
    (Context.minimum a b).val = min a.val b.val := by
  rw [TorchLean.NF.minimum_eq_min, Rounded.val_min]

end RoundedExtrema

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

/-- Lean's native `Float32` as storage: the analysis keeps its definitions folded, as it keeps
FloatLib's arithmetic, and reads a native literal or comparison as written. -/
def nativeFloat32 : FloatLib.Floats.Formats.BinaryInterchange.Roundoff.Extension where
  storage := #[`Float32]

attribute [roundoff_extension] nativeFloat32

/-- The rounded reals `Rounded format` for `roundoff`: `NF.val` observes a rounded real, so the
value of a stored one is an input. -/
def roundedReals : FloatLib.Floats.Formats.BinaryInterchange.Roundoff.Extension where
  observations := #[``FloatLib.Floats.Formats.Flocq.NF.val]

attribute [roundoff_extension] roundedReals

end TorchLean.Roundoff

namespace TorchLean.Roundoff

attribute [roundoff_rule] Rounded.val_zero Rounded.val_one Rounded.val_add Rounded.val_sub
  Rounded.val_mul Rounded.val_div Rounded.val_neg Rounded.val_max Rounded.val_min
  Rounded.val_ofReal val_maximum_rounded val_minimum_rounded

end TorchLean.Roundoff

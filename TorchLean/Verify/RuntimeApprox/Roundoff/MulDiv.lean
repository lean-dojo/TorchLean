/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Verify.RuntimeApprox.Roundoff.Recovery

/-!
# Products over a quotient

`Algebraic.mulDiv a b c` computes `a * b / c` from the two roundings of `Numeric.mulDivFactors`, as
`a / c * b` or `a * (b / c)`: where `|c| > 1` it divides the larger of `|a|` and `|b|` by `c`, and
elsewhere the smaller. In an IEEE format the configured context computes `Numeric.mulDiv`, which
takes the two roundings in checked arithmetic. Where either is subnormal or not finite or rounds a
nonzero value to zero, at finite inputs with a nonzero divisor, it rounds the exact `a * b / c`
once instead (`configured_recover`); elsewhere it keeps the two roundings, as at `a = b = 1` and
`c = 0`, where the quotient is not finite and there is no exact value to round.
The pullbacks of `Op.div` to its divisor `y`, of `Op.mulDiv` to its divisor `c` and of
`Op.addcdiv` to its divisor `b` are `-(Context.mulDivSquare g x 1 y)`,
`-(Context.mulDivSquare g a b c)` and `-(Context.mulDivSquare g value a b)`, each two `mulDiv`s.

In an IEEE format with largest finite value `M`, with `u` the unit roundoff and `η` the underflow
error, call a real normal when `η ≤ u * |x|`, that is when it is at least the smallest positive
normal value `η / u` in magnitude. For exact finite operands of normal values `x`, `y` and `z`
with `x * y / z` normal and at most `M` in magnitude, `Algebraic.mulDiv a b c` is finite and
within relative error `5 * u + 3 * u ^ 2` of `x * y / z` (`isFinite_and_mixedError_mulDiv`).
With the operands' own values as `x`, `y` and `z`, that is the local error with which `roundoff`
reads `Algebraic.mulDiv` as one operation (`mixedError_toReal_mulDiv`); it bounds two roundings
and is not one rounding of `x * y / z`.

The quotient it rounds first is at most `M` and at least `η / (2 * u)` in magnitude, so it does
not overflow and loses at most `2 * u` times its magnitude to underflow. With `|z| > 1` it divides
the larger operand, so the quotient is below that operand and its square times `|z|` is at least
`|x * y / z|`. With `|z| ≤ 1` it divides the smaller, so the quotient is at least that operand and
at most `|x * y / z|` or `1 / |z|`. The two bounds use `u ≤ η * M ≤ 4 * u`, which holds in every
IEEE format. Each order alone leaves the range at some such operands, and the result is then the
single rounding: in binary64, `2 ^ 1000 * (2 ^ -1000 / 2 ^ -100)` gives `2 ^ 100`, but
`2 ^ 1000 / 2 ^ -100 * 2 ^ -1000` overflows, and `2 ^ 500 * (2 ^ -300 / 2 ^ 800)` underflows to
zero for `2 ^ -600`. Where no step is flagged, the quotient is within `3 * u` of its exact value
and the product of the factors is normal, which gives the relative error `5 * u + 3 * u ^ 2`.
The product can still overflow, as in binary64 at `x = M` and `y = z = 3`, where `M / 3` rounds
up and `M / 3 * 3` is `∞`; the result is then the rounding `M` of `x * y / z`, within `u` of it.

`Context.mulDivSquare a b c d` rounds `r = a * b * c / d ^ 2` as two `Algebraic.mulDiv`s, the
largest and the smallest of `|a|`, `|b|` and `|c|` over `d` first. That quotient `q` has
`q ^ 2 = l * s * r / m` for the largest, smallest and middle factors, so `|q|` lies between
`√|s * r|` and `√|l * r|` and is normal and at most `M` where the factors and `r` are. With
`k = 5 * u + 3 * u ^ 2`, in a format whose unit roundoff is at most `1 / 8`, the result is finite
and within `2 * k + k ^ 2` of `r` where `a`, `b`, `c` and `d` are normal and `r` is normal and in
range with room for the rounding of `q` (`isFinite_and_mixedError_mulDivSquare`).
-/

@[expose] public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toReal isFinite)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- In an IEEE format the underflow error times the largest finite value is between the unit
roundoff and four times it. -/
private theorem unitRoundoffAt_le_underflowErrorAt_mul (hformat : format.isIEEE = true) :
    Model.unitRoundoffAt format ≤
        Model.underflowErrorAt format * Model.toReal (Model.posMaxFinite format) ∧
      Model.underflowErrorAt format * Model.toReal (Model.posMaxFinite format) ≤
        4 * Model.unitRoundoffAt format := by
  have hbias := FloatFormat.exponentBias_eq_bias_of_isIEEE format hformat
  rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq,
    Model.toReal_posMaxFinite_ieee format hformat]
  simp only [FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent, hbias,
    FloatFormat.ieeeMaxNormalExponent, Model.pow2_eq_two_pow, Model.bpow,
    FloatLib.Floats.Formats.Flocq.bpow_binaryRadix, Int.ofNat_eq_natCast]
  rw [Nat.cast_sub Nat.one_le_two_pow]
  push_cast
  have ht : (2 : ℝ) ≤ 2 ^ format.fracWidth := by
    calc (2 : ℝ) = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ format.fracWidth := pow_le_pow_right₀ one_le_two format.fracWidth_pos
  have hu : (2 : ℝ) ^ (-((format.fracWidth : ℤ) + 1)) = 1 / (2 * 2 ^ format.fracWidth) := by
    rw [zpow_neg, zpow_add₀ two_ne_zero, zpow_natCast, zpow_one, one_div, mul_comm]
  have hη : (2 : ℝ) ^ (1 - (format.bias : ℤ) - format.fracWidth - 1) =
      1 / (2 ^ format.bias * 2 ^ format.fracWidth) := by
    rw [show (1 - (format.bias : ℤ) - format.fracWidth - 1) =
        -((format.bias : ℤ) + format.fracWidth) by ring, zpow_neg, zpow_add₀ two_ne_zero,
      zpow_natCast, zpow_natCast, one_div]
  have hM : (2 : ℝ) ^ ((format.bias : ℤ) - format.fracWidth) =
      2 ^ format.bias / 2 ^ format.fracWidth := by
    rw [zpow_sub₀ two_ne_zero, zpow_natCast, zpow_natCast]
  have hηM : 1 / (2 ^ format.bias * 2 ^ format.fracWidth) *
      ((2 ^ (format.fracWidth + 1) - 1) * (2 ^ format.bias / 2 ^ format.fracWidth)) =
        (2 * 2 ^ format.fracWidth - 1) / ((2 : ℝ) ^ format.fracWidth) ^ 2 := by
    rw [pow_succ]
    field_simp
  rw [hu, hη, hM, hηM]
  generalize (2 : ℝ) ^ format.fracWidth = t at ht ⊢
  have ht0 : 0 < t := by linarith
  constructor
  · rw [div_le_div_iff₀ (by linarith) (pow_pos ht0 2)]
    nlinarith
  · rw [show 4 * (1 / (2 * t)) = 2 / t by field_simp; ring,
      div_le_div_iff₀ (pow_pos ht0 2) ht0]
    nlinarith

/-- The underflow error is the unit roundoff times the smallest positive normal value. -/
private theorem underflowErrorAt_eq_mul :
    Model.underflowErrorAt format = Model.unitRoundoffAt format * Model.minNormalAt format := by
  rw [Model.underflowErrorAt_eq, Model.unitRoundoffAt_eq, Model.minNormalAt,
    FloatLib.Floats.Formats.Flocq.bpow_binaryRadix, ← zpow_add₀ two_ne_zero]
  simp only [FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent,
    Int.ofNat_eq_natCast]
  congr 1
  ring

/-- A normal real is at least the smallest positive normal value in magnitude. -/
private theorem minNormalAt_le_of_underflowErrorAt_le {t : ℝ}
    (h : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |t|) :
    Model.minNormalAt format ≤ |t| := by
  rw [underflowErrorAt_eq_mul] at h
  exact le_of_mul_le_mul_left h (Model.unitRoundoffAt_pos format)

/-- The unit roundoff is at most `1 / 4`. -/
private theorem unitRoundoffAt_le_quarter : Model.unitRoundoffAt format ≤ 1 / 4 := by
  rw [Model.unitRoundoffAt_eq]
  calc (2 : ℝ) ^ (-((format.fracWidth : ℤ) + 1)) ≤ 2 ^ (-2 : ℤ) :=
        zpow_le_zpow_right₀ one_le_two (by have := format.fracWidth_pos; omega)
    _ = 1 / 4 := by norm_num

/-- A factor within `k * |T|` of `T` gives a product within `k * |T * q|` of `T * q`, on either
side. -/
private theorem abs_mul_sub_le {k t T q : ℝ} (h : |t - T| ≤ k * |T|) :
    |t * q - T * q| ≤ k * |T * q| ∧ |q * t - q * T| ≤ k * |q * T| := by
  rw [← sub_mul, ← mul_sub]
  simp only [abs_mul]
  constructor
  · calc |t - T| * |q| ≤ k * |T| * |q| := mul_le_mul_of_nonneg_right h (abs_nonneg q)
      _ = _ := by ring
  · calc |q| * |t - T| ≤ |q| * (k * |T|) := mul_le_mul_of_nonneg_left h (abs_nonneg q)
      _ = _ := by ring

/-- The quotient `p / z` that `Algebraic.mulDiv` rounds first, of the operand `p` it divides and the
other operand `q`, is at most `M` and at least `η / (2 * u)` in magnitude when `p`, `z` and
`p * q / z` are normal, `|p * q / z|`, `|p|` and `|z|` are at most `M`, and either `|z| > 1` and
`|q| ≤ |p|` or `|z| ≤ 1` and `|p| ≤ |q|`. -/
private theorem mulDiv_quotient_bounds {u η M p q z : ℝ} (hu : 0 < u) (hη : 0 < η)
    (hηM : u ≤ η * M) (hηM4 : η * M ≤ 4 * u) (hp : η ≤ u * |p|) (hz : η ≤ u * |z|)
    (hpqz : η ≤ u * |p * q / z|) (hrange : |p * q / z| ≤ M) (hpM : |p| ≤ M) (hzM : |z| ≤ M)
    (horder : 1 < |z| ∧ |q| ≤ |p| ∨ |z| ≤ 1 ∧ |p| ≤ |q|) :
    |p / z| ≤ M ∧ η ≤ 2 * u * |p / z| := by
  have hz0 : 0 < |z| := by
    by_contra h
    rw [le_antisymm (not_lt.mp h) (abs_nonneg z), mul_zero] at hz
    exact absurd hz (not_le.mpr hη)
  have hM : 0 < M := lt_of_lt_of_le hz0 hzM
  have hpqz' : |p * q / z| = |p| * |q| / |z| := by rw [abs_div, abs_mul]
  rw [abs_div]
  rw [hpqz'] at hpqz hrange
  rcases horder with ⟨hz1, hqp⟩ | ⟨hz1, hpq⟩
  · refine ⟨(div_le_self (abs_nonneg p) hz1.le).trans hpM, ?_⟩
    have hz0' : |z| ≠ 0 := hz0.ne'
    set T := |p| / |z| with hT_def
    have hT : 0 ≤ T := by positivity
    have hsq : |p| * |q| / |z| ≤ T ^ 2 * M := by
      have e : T ^ 2 * |z| = |p| * |p| / |z| := by
        rw [hT_def]
        field_simp
      calc |p| * |q| / |z| ≤ |p| * |p| / |z| :=
            div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hqp (abs_nonneg p)) hz0.le
        _ = T ^ 2 * |z| := e.symm
        _ ≤ T ^ 2 * M := mul_le_mul_of_nonneg_left hzM (sq_nonneg T)
    have hηT : η ≤ u * (T ^ 2 * M) := hpqz.trans (mul_le_mul_of_nonneg_left hsq hu.le)
    by_contra hlt
    rw [not_le] at hlt
    have h1 : (2 * u * T) ^ 2 < η ^ 2 := pow_lt_pow_left₀ hlt (by positivity) two_ne_zero
    have h2 : 4 * u * η ≤ M * (2 * u * T) ^ 2 :=
      calc 4 * u * η ≤ 4 * u * (u * (T ^ 2 * M)) := mul_le_mul_of_nonneg_left hηT (by linarith)
        _ = M * (2 * u * T) ^ 2 := by ring
    have h3 : 4 * u * η < M * η ^ 2 := lt_of_le_of_lt h2 (mul_lt_mul_of_pos_left h1 hM)
    nlinarith [mul_le_mul_of_nonneg_left hηM4 hη.le]
  · have hle : |p| ≤ |p| / |z| := le_div_self (abs_nonneg p) hz0 hz1
    refine ⟨?_, by
      nlinarith [mul_le_mul_of_nonneg_left hle hu.le, div_nonneg (abs_nonneg p) hz0.le]⟩
    by_cases hq1 : 1 ≤ |q|
    · calc |p| / |z| ≤ |p| / |z| * |q| := le_mul_of_one_le_right (by positivity) hq1
        _ = |p| * |q| / |z| := by ring
        _ ≤ M := hrange
    · have hp1 : |p| ≤ 1 := hpq.trans (not_le.mp hq1).le
      calc |p| / |z| ≤ 1 / |z| := div_le_div_of_nonneg_right hp1 hz0.le
        _ ≤ u / η := by
          rw [div_le_div_iff₀ hz0 hη]
          linarith
        _ ≤ M := by
          rw [div_le_iff₀ hη]
          linarith

/-- A value `y` within `3 * u * |X|` of a normal `X` whose rounding `r` has the mixed error of one
rounding is within `(5 * u + 3 * u ^ 2) * |X|` of `X`. -/
private theorem abs_sub_le_of_rounding {u η X y r : ℝ} (hu : 0 ≤ u) (hy : |y - X| ≤ 3 * u * |X|)
    (hX : η ≤ u * |X|) (hr : |r - y| ≤ u * |y| + η) :
    |r - X| ≤ (5 * u + 3 * u ^ 2) * |X| + 0 := by
  have hyX : |y| ≤ (1 + 3 * u) * |X| := by
    have := abs_sub_abs_le_abs_sub y X
    linarith
  have := abs_sub_le r y X
  have := mul_le_mul_of_nonneg_left hyX hu
  nlinarith

/-- A quotient `p / c` of finite values whose exact value `T` is at most `M` and at least
`η / (2 * u)` in magnitude is finite and within `3 * u * |T|` of `T`. -/
private theorem isFinite_and_abs_sub_div {p c : Value} (hformat : format.isIEEE = true)
    (hp : isFinite p = true) (hc : isFinite c = true) (hc0 : toReal c ≠ 0)
    (hT : |toReal p / toReal c| ≤ Model.toReal (Model.posMaxFinite format))
    (hTη : Model.underflowErrorAt format ≤
      2 * Model.unitRoundoffAt format * |toReal p / toReal c|) :
    isFinite (p / c) = true ∧
      |toReal (p / c) - toReal p / toReal c| ≤
        3 * Model.unitRoundoffAt format * |toReal p / toReal c| := by
  have hcz : ExecFloat.Binary.isZero c = false := by
    cases h : ExecFloat.Binary.isZero c
    · rfl
    · exact absurd ((ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero hc).mp h) hc0
  have ht : isFinite (p / c) = true :=
    ExecFloat.Binary.isFinite_div_of_mixedError hp hc hcz (.refl _) (by simpa using hT) hformat
  have et := (ExecFloat.Binary.div_rounding hc ht hformat).bound
  exact ⟨ht, by linarith⟩

/-- `Numeric.mulDiv` at finite inputs `a`, `b` and `c`, from its factors `x` and `y`: their product
where its checked steps raise no flag (`flags = 0`), and otherwise the recovery of `exact`, which at
the rationals of the inputs is the rational `q` with real value `E`. The result is finite and
within relative error `5 * u + 3 * u ^ 2` of a normal `E` at most the largest finite value in
magnitude where the exact product of the factors is within `3 * u * |E|` of `E` and is finite
without flags. A flagged result is the rounding of `E`, within `u * |E|` of it. -/
private theorem isFinite_and_mixedError_mulDiv_of_factors {a b c x y : Value} {flags : Nat}
    {exact : {d : Nat} → (Fin 3 → Numeric.Exact d) → Numeric.Exact d} {q : ℚ} {E : ℝ}
    (hformat : format.isIEEE = true)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hfinite : flags = 0 → isFinite (x * y) = true)
    (h3 : |toReal x * toReal y - E| ≤ 3 * Model.unitRoundoffAt format * |E|)
    (hq : exact (fun i => (⟨.scalar ((ExecFloat.Binary.toRat? (![a, b, c] i)).getD 0), true⟩ :
      Numeric.Exact 0)) = ⟨.scalar q, true⟩) (hqE : (q : ℝ) = E)
    (hE : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |E|)
    (hrange : |E| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (if flags == 0 then x * y else
        @Numeric.QuotientArithmetic.recover Value Numeric.QuotientArithmetic.configured 3 flags
          ![a, b, c] exact (x * y)) = true ∧
      MixedError (toReal (if flags == 0 then x * y else
          @Numeric.QuotientArithmetic.recover Value Numeric.QuotientArithmetic.configured 3 flags
            ![a, b, c] exact (x * y))) E
        (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) 0 := by
  have hu := Model.unitRoundoffAt_pos format
  have hK : 0 ≤ 5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2 := by
    positivity
  by_cases h0 : flags = 0
  · rw [ite_eq_left (beq_iff_eq.mpr h0)]
    have hfin := hfinite h0
    exact ⟨hfin, hK, le_rfl,
      abs_sub_le_of_rounding hu.le h3 hE (ExecFloat.Binary.mul_rounding hfin hformat).bound⟩
  have hE0 : E ≠ 0 := by
    rintro rfl
    rw [abs_zero, mul_zero] at hE
    exact absurd hE (not_le.mpr (Model.underflowErrorAt_pos format))
  rw [ite_eq_right (by simpa using h0),
    configured_recover h0 (by intro i; fin_cases i <;> assumption) hq,
    ite_eq_right (fun h => hE0 (by rw [← hqE, h.1, Rat.cast_zero]))]
  rw [← hqE] at hE hrange ⊢
  obtain ⟨hDf, hD⟩ : isFinite (ExecFloat.Binary.ofModel (Model.ofRat format q) : Value) = true ∧
      toReal (ExecFloat.Binary.ofModel (Model.ofRat format q) : Value) = Model.roundAt format q :=
    configured_decode_rounding (format := format) (plan := plan) (code := code) q hformat hrange
      (configured_decode _)
  refine ⟨hDf, hK, le_rfl, ?_⟩
  have hround := (Model.mixedError_roundAt_of_minNormalAt_le format
    (minNormalAt_le_of_underflowErrorAt_le hE)).bound
  rw [hD]
  nlinarith [abs_nonneg (q : ℝ), sq_nonneg (Model.unitRoundoffAt format)]

/-- A finite configured value and its `MathFunctions.abs` are finite with the real value `|x|`. -/
theorem isFinite_and_toReal_abs {x : Value} (hformat : format.isIEEE = true)
    (hx : isFinite x = true) :
    isFinite (MathFunctions.abs x) = true ∧ toReal (MathFunctions.abs x) = |toReal x| := by
  refine ⟨ExecFloat.Binary.isFinite_abs hx, ?_⟩
  have decoded : ExecFloat.Binary.toModel (MathFunctions.abs x) =
      Model.abs (ExecFloat.Binary.toModel x) :=
    ExecFloat.ModelCodec.decode_liftUnary Model.abs x
  unfold toReal
  rw [decoded]
  exact Model.toReal_abs_of_isFinite _
    (FloatFormat.supportsSignedZero_eq_true_of_isIEEE format hformat) hx

/-- In an IEEE format, `Algebraic.mulDiv a b c` of exact finite operands of values `x`, `y` and
`z` is finite and within relative error `5 * u + 3 * u ^ 2` of `x * y / z` when `x`, `y`, `z` and
`x * y / z` are normal, at least `η / u` in magnitude, and `|x * y / z|` is at most the largest
finite value, with `u = Model.unitRoundoffAt format` and `η = Model.underflowErrorAt format`. The
quotient it rounds first stays between `η / (2 * u)` and the largest finite value in magnitude.
Where no checked step is flagged the result is the product of the factors, and elsewhere the
rounding of `x * y / z`. -/
theorem isFinite_and_mixedError_mulDiv {a b c : Value} {x y z : ℝ}
    (hformat : format.isIEEE = true)
    (ha : MixedError (toReal a) x 0 0) (hb : MixedError (toReal b) y 0 0)
    (hc : MixedError (toReal c) z 0 0)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hx : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |x|)
    (hy : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |y|)
    (hz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |z|)
    (hxyz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |x * y / z|)
    (hrange : |x * y / z| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (Algebraic.mulDiv a b c) = true ∧
      MixedError (toReal (Algebraic.mulDiv a b c)) (x * y / z)
        (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) 0 := by
  have ha' := mixedError_zero_zero_iff.mp ha
  have hb' := mixedError_zero_zero_iff.mp hb
  have hc' := mixedError_zero_zero_iff.mp hc
  subst ha' hb' hc'
  have hu := Model.unitRoundoffAt_pos format
  have hη := Model.underflowErrorAt_pos format
  obtain ⟨hηM, hηM4⟩ := unitRoundoffAt_le_underflowErrorAt_mul hformat
  have hAM := ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite haf
  have hBM := ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hbf
  have hCM := ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hcf
  have hc0 : toReal c ≠ 0 := by
    intro h
    rw [h, abs_zero, mul_zero] at hz
    exact absurd hz (not_le.mpr hη)
  have hba : toReal a * toReal b / toReal c = toReal b * toReal a / toReal c := by ring
  have hyxz : Model.underflowErrorAt format ≤
      Model.unitRoundoffAt format * |toReal b * toReal a / toReal c| := by rwa [← hba]
  have hrangeba : |toReal b * toReal a / toReal c| ≤ Model.toReal (Model.posMaxFinite format) := by
    rwa [← hba]
  obtain ⟨hacf, hac⟩ := isFinite_and_toReal_abs hformat hcf
  obtain ⟨haaf, haa⟩ := isFinite_and_toReal_abs hformat haf
  obtain ⟨hbaf, hbb⟩ := isFinite_and_toReal_abs hformat hbf
  have h1f : isFinite (1 : Value) = true := ExecFloat.Binary.isFinite_one hformat
  have h1r : toReal (1 : Value) = 1 := ExecFloat.Binary.toReal_one hformat
  have hone := ExecFloat.Binary.lt_iff_toReal_lt h1f hacf
  rw [hac, h1r] at hone
  have hlarger := ExecFloat.Binary.lt_iff_toReal_lt hbaf haaf
  rw [haa, hbb] at hlarger
  have hcast : ∀ v : Value, (((ExecFloat.Binary.toRat? v).getD 0 : ℚ) : ℝ) = toReal v :=
    cast_toRat_eq_toReal
  have hrc0 : (ExecFloat.Binary.toRat? c).getD 0 ≠ 0 := fun h =>
    hc0 (by rw [← hcast, h, Rat.cast_zero])
  -- The factors `(a / c, b)`.
  have left (horder : 1 < |toReal c| ∧ |toReal b| ≤ |toReal a| ∨
      |toReal c| ≤ 1 ∧ |toReal a| ≤ |toReal b|)
      (hd : Numeric.mulDivDividesFirst MathFunctions.abs a b c = true) :
      isFinite (Numeric.mulDiv a b c) = true ∧
        MixedError (toReal (Numeric.mulDiv a b c)) (toReal a * toReal b / toReal c)
          (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) 0 := by
    have hq := mulDiv_quotient_bounds hu hη hηM hηM4 hx hz hxyz hrange hAM hCM horder
    have ht := isFinite_and_abs_sub_div hformat haf hcf hc0 hq.1 hq.2
    unfold Numeric.mulDiv Numeric.QuotientArithmetic.rational
    simp only [configured_supported hformat, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hd,
      flagged_mul, flagged_div, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons, Nat.zero_or, Nat.or_zero, configured_divWithFlags_fst,
      configured_mulWithFlags_fst]
    exact isFinite_and_mixedError_mulDiv_of_factors
      (q := (ExecFloat.Binary.toRat? a).getD 0 / (ExecFloat.Binary.toRat? c).getD 0 *
        (ExecFloat.Binary.toRat? b).getD 0) hformat haf hbf hcf
      (fun h => (isFinite_mul_of_flags_eq_zero (Nat.or_eq_zero_iff.mp h).2).1)
      (by simpa only [div_mul_eq_mul_div] using (abs_mul_sub_le (q := toReal b) ht.2).1)
      (congrArg₂ Numeric.Exact.mk rfl (by
        change (Numeric.CoefficientTree.primal (Numeric.Coefficients.scalar _) != 0 && true) = true
        simpa [Numeric.CoefficientTree.primal] using hrc0))
      (by rw [Rat.cast_mul, Rat.cast_div, hcast, hcast, hcast]; ring) hxyz hrange
  -- The factors `(a, b / c)`.
  have right (horder : 1 < |toReal c| ∧ |toReal a| ≤ |toReal b| ∨
      |toReal c| ≤ 1 ∧ |toReal b| ≤ |toReal a|)
      (hd : Numeric.mulDivDividesFirst MathFunctions.abs a b c = false) :
      isFinite (Numeric.mulDiv a b c) = true ∧
        MixedError (toReal (Numeric.mulDiv a b c)) (toReal a * toReal b / toReal c)
          (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) 0 := by
    have hq := mulDiv_quotient_bounds hu hη hηM hηM4 hy hz hyxz hrangeba hBM hCM horder
    have ht := isFinite_and_abs_sub_div hformat hbf hcf hc0 hq.1 hq.2
    unfold Numeric.mulDiv Numeric.QuotientArithmetic.rational
    simp only [configured_supported hformat, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hd,
      flagged_mul, flagged_div, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons, Nat.zero_or, Nat.or_zero, configured_divWithFlags_fst,
      configured_mulWithFlags_fst]
    exact isFinite_and_mixedError_mulDiv_of_factors
      (q := (ExecFloat.Binary.toRat? a).getD 0 *
        ((ExecFloat.Binary.toRat? b).getD 0 / (ExecFloat.Binary.toRat? c).getD 0)) hformat haf hbf
      hcf (fun h => (isFinite_mul_of_flags_eq_zero (Nat.or_eq_zero_iff.mp h).2).1)
      (by simpa only [← mul_div_assoc] using (abs_mul_sub_le (q := toReal a) ht.2).2)
      (congrArg₂ Numeric.Exact.mk rfl (by
        change (Numeric.CoefficientTree.primal (Numeric.Coefficients.scalar _) != 0) = true
        simpa [Numeric.CoefficientTree.primal] using hrc0))
      (by rw [Rat.cast_mul, Rat.cast_div, hcast, hcast, hcast]; ring) hxyz hrange
  change isFinite (Numeric.mulDiv a b c) = true ∧
    MixedError (toReal (Numeric.mulDiv a b c)) (toReal a * toReal b / toReal c) _ 0
  by_cases h1 : MathFunctions.abs c > 1 <;> by_cases h2 : MathFunctions.abs a > MathFunctions.abs b
  · exact left (.inl ⟨hone.mp h1, (hlarger.mp h2).le⟩)
      (by simp [Numeric.mulDivDividesFirst, h1, h2])
  · exact right (.inl ⟨hone.mp h1, not_lt.mp (mt hlarger.mpr h2)⟩)
      (by simp [Numeric.mulDivDividesFirst, h1, h2])
  · exact right (.inr ⟨not_lt.mp (mt hone.mpr h1), (hlarger.mp h2).le⟩)
      (by simp [Numeric.mulDivDividesFirst, h1, h2])
  · exact left (.inr ⟨not_lt.mp (mt hone.mpr h1), not_lt.mp (mt hlarger.mpr h2)⟩)
      (by simp [Numeric.mulDivDividesFirst, h1, h2])

/-- `Algebraic.mulDiv a b c` is within relative error `5 * u + 3 * u ^ 2` of the exact
`a * b / c` of its finite operands' values, under the hypotheses of
`isFinite_and_mixedError_mulDiv` on those values. This is the local error that `roundoff` composes
with the errors of the operands, so it reads `Algebraic.mulDiv` as one operation. -/
theorem mixedError_toReal_mulDiv {a b c : Value} (hformat : format.isIEEE = true)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hx : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal a|)
    (hy : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal b|)
    (hz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal c|)
    (hxyz : Model.underflowErrorAt format ≤
      Model.unitRoundoffAt format * |toReal a * toReal b / toReal c|)
    (hrange : |toReal a * toReal b / toReal c| ≤ Model.toReal (Model.posMaxFinite format)) :
    MixedError (toReal (Algebraic.mulDiv a b c)) (toReal a * toReal b / toReal c)
      (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) 0 :=
  (isFinite_and_mixedError_mulDiv hformat (mixedError_zero_zero_iff.mpr rfl)
    (mixedError_zero_zero_iff.mpr rfl) (mixedError_zero_zero_iff.mpr rfl) haf hbf hcf hx hy hz
    hxyz hrange).2

/-- `Algebraic.mulDiv a b c` is finite under the hypotheses of `mixedError_toReal_mulDiv`. -/
theorem isFinite_mulDiv {a b c : Value} (hformat : format.isIEEE = true)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hx : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal a|)
    (hy : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal b|)
    (hz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal c|)
    (hxyz : Model.underflowErrorAt format ≤
      Model.unitRoundoffAt format * |toReal a * toReal b / toReal c|)
    (hrange : |toReal a * toReal b / toReal c| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (Algebraic.mulDiv a b c) = true :=
  (isFinite_and_mixedError_mulDiv hformat (mixedError_zero_zero_iff.mpr rfl)
    (mixedError_zero_zero_iff.mpr rfl) (mixedError_zero_zero_iff.mpr rfl) haf hbf hcf hx hy hz
    hxyz hrange).1

/-- `mixedError_toReal_mulDiv` as an absolute bound. -/
theorem abs_toReal_mulDiv_sub_le {a b c : Value} (hformat : format.isIEEE = true)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hx : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal a|)
    (hy : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal b|)
    (hz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal c|)
    (hxyz : Model.underflowErrorAt format ≤
      Model.unitRoundoffAt format * |toReal a * toReal b / toReal c|)
    (hrange : |toReal a * toReal b / toReal c| ≤ Model.toReal (Model.posMaxFinite format)) :
    |toReal (Algebraic.mulDiv a b c) - toReal a * toReal b / toReal c| ≤
      (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) *
        |toReal a * toReal b / toReal c| := by
  have := (mixedError_toReal_mulDiv hformat haf hbf hcf hx hy hz hxyz hrange).bound
  rwa [add_zero] at this

/-- Where `|y|` lies between `|x|` and `|z|`, the quotient `x z / d` has square `x z / y` times
`r = x y z / d²`, so it is at most the larger of `|x|` and `|z|` times `|r|` and at least the
smaller times `|r|`. With both normal and in range, and `r` normal and in range with room for a
relative error `k ≤ 1`, the quotient is then normal with room for that error and in range. -/
private theorem mulDivSquare_quotient_bounds {η u k M x y z d : ℝ} (hu : 0 < u) (hη : 0 < η)
    (hk0 : 0 ≤ k) (hk1 : k ≤ 1) (hx : η ≤ u * |x|) (hz : η ≤ u * |z|) (hy0 : y ≠ 0)
    (hd0 : d ≠ 0) (hmid : |x| ≤ |y| ∧ |y| ≤ |z| ∨ |z| ≤ |y| ∧ |y| ≤ |x|)
    (hxM : |x| ≤ M) (hzM : |z| ≤ M) (hr : η ≤ u * (1 - k) ^ 2 * |x * y * z / d ^ 2|)
    (hrange : (1 + k) * |x * y * z / d ^ 2| ≤ M) :
    η ≤ u * (1 - k) * |x * z / d| ∧ |x * z / d| ≤ M := by
  have hy : 0 < |y| := abs_pos.mpr hy0
  have hR := abs_nonneg (x * y * z / d ^ 2)
  have hP : |x * z / d| ^ 2 * |y| = |x| * |z| * |x * y * z / d ^ 2| := by
    have hd : 0 < |d| := abs_pos.mpr hd0
    rw [abs_div, abs_div, abs_mul, abs_mul, abs_mul, abs_pow]
    field_simp
  obtain ⟨lo, hi, hlo, hhi, hloP, hPhi⟩ : ∃ lo hi : ℝ, η ≤ u * lo ∧ hi ≤ M ∧
      lo * |x * y * z / d ^ 2| ≤ |x * z / d| ^ 2 ∧
        |x * z / d| ^ 2 ≤ hi * |x * y * z / d ^ 2| := by
    rcases hmid with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · refine ⟨|x|, |z|, hx, hzM, le_of_mul_le_mul_right ?_ hy, le_of_mul_le_mul_right ?_ hy⟩
      · rw [hP]
        calc |x| * |x * y * z / d ^ 2| * |y| ≤ |x| * |x * y * z / d ^ 2| * |z| :=
              mul_le_mul_of_nonneg_left h2 (mul_nonneg (abs_nonneg x) hR)
          _ = _ := by ring
      · rw [hP]
        calc |x| * |z| * |x * y * z / d ^ 2| ≤ |y| * |z| * |x * y * z / d ^ 2| :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h1 (abs_nonneg z)) hR
          _ = _ := by ring
    · refine ⟨|z|, |x|, hz, hxM, le_of_mul_le_mul_right ?_ hy, le_of_mul_le_mul_right ?_ hy⟩
      · rw [hP]
        calc |z| * |x * y * z / d ^ 2| * |y| ≤ |z| * |x * y * z / d ^ 2| * |x| :=
              mul_le_mul_of_nonneg_left h2 (mul_nonneg (abs_nonneg z) hR)
          _ = _ := by ring
      · rw [hP]
        calc |x| * |z| * |x * y * z / d ^ 2| ≤ |x| * |y| * |x * y * z / d ^ 2| :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (abs_nonneg x)) hR
          _ = _ := by ring
  have hM0 : 0 ≤ M := (abs_nonneg x).trans hxM
  have hRM : |x * y * z / d ^ 2| ≤ M := by linarith [mul_nonneg hk0 hR]
  refine ⟨(mul_self_le_mul_self_iff hη.le
      (mul_nonneg (mul_nonneg hu.le (by linarith [hk1])) (abs_nonneg _))).mpr ?_,
    (mul_self_le_mul_self_iff (abs_nonneg _) hM0).mpr ?_⟩
  · calc η * η ≤ (u * lo) * (u * (1 - k) ^ 2 * |x * y * z / d ^ 2|) :=
          mul_le_mul hlo hr hη.le (by linarith)
      _ = u ^ 2 * (1 - k) ^ 2 * (lo * |x * y * z / d ^ 2|) := by ring
      _ ≤ u ^ 2 * (1 - k) ^ 2 * |x * z / d| ^ 2 :=
          mul_le_mul_of_nonneg_left hloP (by positivity)
      _ = _ := by ring
  · calc |x * z / d| * |x * z / d| = |x * z / d| ^ 2 := by ring
      _ ≤ hi * |x * y * z / d ^ 2| := hPhi
      _ ≤ M * M := mul_le_mul hhi hRM hR hM0

/-- `Algebraic.mulDiv (Algebraic.mulDiv x z d) y d` of finite normal operands with `|y|` between
`|x|` and `|z|` is finite and within relative error `2 * k + k ^ 2` of `r = x y z / d²`, for
`k = 5 * u + 3 * u ^ 2`, where `r` is normal and in range with room for the rounding of the first
quotient. The first quotient is normal and in range (`mulDivSquare_quotient_bounds`), within
relative error `k` of `x z / d`, so the exact second quotient is within relative error `k` of `r`,
and the second `mulDiv` adds `k`. -/
private theorem isFinite_and_mixedError_mulDiv_mulDiv {x y z d : Value} {r : ℝ}
    (hformat : format.isIEEE = true)
    (hprecise : 8 * Model.unitRoundoffAt format ≤ 1)
    (hxf : isFinite x = true) (hyf : isFinite y = true) (hzf : isFinite z = true)
    (hdf : isFinite d = true)
    (hx : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal x|)
    (hy : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal y|)
    (hz : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal z|)
    (hd : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal d|)
    (hmid : |toReal x| ≤ |toReal y| ∧ |toReal y| ≤ |toReal z| ∨
      |toReal z| ≤ |toReal y| ∧ |toReal y| ≤ |toReal x|)
    (hxyz : toReal x * toReal y * toReal z / toReal d ^ 2 = r)
    (hr : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format *
      (1 - (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2)) ^ 2 * |r|)
    (hrange : (1 + (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2)) *
      |r| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (Algebraic.mulDiv (Algebraic.mulDiv x z d) y d) = true ∧
      MixedError (toReal (Algebraic.mulDiv (Algebraic.mulDiv x z d) y d)) r
        (2 * (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) +
          (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) ^ 2) 0 := by
  subst hxyz
  have hu := Model.unitRoundoffAt_pos format
  have hη := Model.underflowErrorAt_pos format
  have hne {t : ℝ} (ht : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |t|) :
      t ≠ 0 := by
    rintro rfl
    rw [abs_zero, mul_zero] at ht
    exact absurd ht (not_le.mpr hη)
  obtain ⟨k, hk⟩ : ∃ k, 5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2 = k :=
    ⟨_, rfl⟩
  have hk0 : 0 ≤ k := by rw [← hk]; have := pow_pos hu 2; linarith
  have hk1 : k ≤ 1 := by
    rw [← hk]
    nlinarith [mul_nonneg hu.le (sub_nonneg.mpr hprecise)]
  rw [hk] at hr hrange ⊢
  have hq := mulDivSquare_quotient_bounds hu hη hk0 hk1 hx hz (hne hy) (hne hd) hmid
    (ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hxf)
    (ExecFloat.Binary.abs_toReal_le_posMaxFinite_of_isFinite hzf) hr hrange
  obtain ⟨hqf, hqe⟩ := isFinite_and_mixedError_mulDiv hformat (.refl (toReal x))
    (.refl (toReal z)) (.refl (toReal d)) hxf hzf hdf hx hz hd
    (hq.1.trans (by
      linarith [mul_nonneg (mul_nonneg hu.le hk0) (abs_nonneg (toReal x * toReal z / toReal d))]))
    hq.2
  rw [hk] at hqe
  generalize Algebraic.mulDiv x z d = q at hqf hqe ⊢
  have hQ := hqe.bound
  rw [add_zero] at hQ
  have hqlow : (1 - k) * |toReal x * toReal z / toReal d| ≤ |toReal q| := by
    have := abs_sub_abs_le_abs_sub (toReal x * toReal z / toReal d) (toReal q)
    rw [abs_sub_comm] at this
    linarith
  -- The exact second quotient `q y / d` is within relative error `k` of `r`.
  have hSr : |toReal q * toReal y / toReal d - toReal x * toReal y * toReal z / toReal d ^ 2| ≤
      k * |toReal x * toReal y * toReal z / toReal d ^ 2| := by
    rw [show toReal q * toReal y / toReal d - toReal x * toReal y * toReal z / toReal d ^ 2 =
        (toReal q - toReal x * toReal z / toReal d) * (toReal y / toReal d) by ring,
      show toReal x * toReal y * toReal z / toReal d ^ 2 =
        toReal x * toReal z / toReal d * (toReal y / toReal d) by ring, abs_mul, abs_mul]
    calc |toReal q - toReal x * toReal z / toReal d| * |toReal y / toReal d|
        ≤ k * |toReal x * toReal z / toReal d| * |toReal y / toReal d| :=
          mul_le_mul_of_nonneg_right hQ (abs_nonneg _)
      _ = _ := by ring
  have hSlow : (1 - k) * |toReal x * toReal y * toReal z / toReal d ^ 2| ≤
      |toReal q * toReal y / toReal d| := by
    have := abs_sub_abs_le_abs_sub (toReal x * toReal y * toReal z / toReal d ^ 2)
      (toReal q * toReal y / toReal d)
    rw [abs_sub_comm] at this
    linarith
  have hShigh : |toReal q * toReal y / toReal d| ≤
      (1 + k) * |toReal x * toReal y * toReal z / toReal d ^ 2| := by
    have := abs_sub_abs_le_abs_sub (toReal q * toReal y / toReal d)
      (toReal x * toReal y * toReal z / toReal d ^ 2)
    linarith
  have hsq : (1 - k) ^ 2 * |toReal x * toReal y * toReal z / toReal d ^ 2| ≤
      (1 - k) * |toReal x * toReal y * toReal z / toReal d ^ 2| :=
    mul_le_mul_of_nonneg_right (by nlinarith [hk0, hk1]) (abs_nonneg _)
  obtain ⟨hwf, hwe⟩ := isFinite_and_mixedError_mulDiv hformat (.refl (toReal q))
    (.refl (toReal y)) (.refl (toReal d)) hqf hyf hdf
    (hq.1.trans (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left hqlow hu.le)) hy hd
    (hr.trans (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (hsq.trans hSlow) hu.le))
    (hShigh.trans hrange)
  rw [hk] at hwe
  have hw := hwe.bound
  have hsplit := abs_sub_le (toReal (Algebraic.mulDiv q y d)) (toReal q * toReal y / toReal d)
    (toReal x * toReal y * toReal z / toReal d ^ 2)
  refine ⟨hwf, ⟨by linarith [sq_nonneg k], le_rfl, ?_⟩⟩
  linarith [mul_le_mul_of_nonneg_left hShigh hk0]

/-- In an IEEE format whose unit roundoff is at most `1 / 8`, as in every IEEE format with at
least two fraction bits, `Context.mulDivSquare a b c d` of finite operands is finite and within
relative error `2 * k + k ^ 2` of `r = a b c / d²`, for `k = 5 * u + 3 * u ^ 2` the error of one
`Algebraic.mulDiv`, when `a`, `b`, `c` and `d` are normal and `r` is normal and in range with room
for the rounding of the first quotient: `η ≤ u * (1 - k) ^ 2 * |r|` and `(1 + k) * |r|` at most the
largest finite value. The first quotient, of the largest and the smallest of `|a|`, `|b|` and `|c|`
over `d`, then stays normal and in range. It says nothing where an operand is subnormal, even
where the result is exact: for the divisor pullback `Context.mulDivSquare g x 1 y` of `Op.div`,
binary64 `g = 2`, `x = 2^-1023` and `y = 1/2` give `2^-1020` exactly, and `x / y` is normal. -/
theorem isFinite_and_mixedError_mulDivSquare {a b c d : Value}
    (hformat : format.isIEEE = true)
    (hprecise : 8 * Model.unitRoundoffAt format ≤ 1)
    (haf : isFinite a = true) (hbf : isFinite b = true) (hcf : isFinite c = true)
    (hdf : isFinite d = true)
    (ha : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal a|)
    (hb : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal b|)
    (hc : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal c|)
    (hd : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format * |toReal d|)
    (hr : Model.underflowErrorAt format ≤ Model.unitRoundoffAt format *
      (1 - (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2)) ^ 2 *
        |toReal a * toReal b * toReal c / toReal d ^ 2|)
    (hrange : (1 + (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2)) *
      |toReal a * toReal b * toReal c / toReal d ^ 2| ≤
        Model.toReal (Model.posMaxFinite format)) :
    isFinite (Context.mulDivSquare a b c d) = true ∧
      MixedError (toReal (Context.mulDivSquare a b c d))
        (toReal a * toReal b * toReal c / toReal d ^ 2)
        (2 * (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) +
          (5 * Model.unitRoundoffAt format + 3 * Model.unitRoundoffAt format ^ 2) ^ 2) 0 := by
  obtain ⟨haaf, haa⟩ := isFinite_and_toReal_abs hformat haf
  obtain ⟨hbaf, hbb⟩ := isFinite_and_toReal_abs hformat hbf
  obtain ⟨hcaf, hcc⟩ := isFinite_and_toReal_abs hformat hcf
  have hab := ExecFloat.Binary.lt_iff_toReal_lt hbaf haaf
  have hbc := ExecFloat.Binary.lt_iff_toReal_lt hcaf hbaf
  have hac := ExecFloat.Binary.lt_iff_toReal_lt hcaf haaf
  rw [haa, hbb] at hab
  rw [hbb, hcc] at hbc
  rw [haa, hcc] at hac
  unfold Context.mulDivSquare
  simp only [show ∀ x : Value, Algebraic.abs x = MathFunctions.abs x from fun _ => rfl]
  by_cases h1 : MathFunctions.abs a > MathFunctions.abs b <;>
    by_cases h2 : MathFunctions.abs b > MathFunctions.abs c <;>
    by_cases h3 : MathFunctions.abs a > MathFunctions.abs c <;>
    simp only [h1, h2, h3, ↓reduceIte] <;>
    simp only [gt_iff_lt, hab, hbc, hac, not_lt] at h1 h2 h3 <;>
    exact isFinite_and_mixedError_mulDiv_mulDiv hformat hprecise (by assumption)
      (by assumption) (by assumption) hdf (by assumption) (by assumption) (by assumption) hd
      (by first
        | exact .inl ⟨by linarith, by linarith⟩
        | exact .inr ⟨by linarith, by linarith⟩) (by ring) hr hrange

end TorchLean.Roundoff

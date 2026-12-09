/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Rational
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Real
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Value.CoreProof
public import TorchLean.Tensor.Numeric.Enclosure
public import TorchLean.Verify.RuntimeApprox.Rounding
import FloatLib.Tactic.Roundoff.Rules

/-!
# Rounding of recovered coefficients

`enclosedSlope?` encloses the sigmoid or tanh slope at a configured input and seed in a certified
rational interval and rounds both endpoints. `enclosedPowerSlope?` does the same for the slope
`e * x ^ (e - 1) * g` of a power, and `enclosedPowJVP?` for the power tangent
`x ^ y * (dy * log x + y * (dx / x))`. When the endpoints round to the same value, monotonicity of
rounding makes it the rounding of the exact value. The theorems are stated at the configured
inputs, so the error of the computation that produced them composes with this rule.

These theorems use the selected configured codec and an IEEE descriptor. They describe a
successful search (a search may also return `none`) and compare real values, which do not
distinguish signed zeros.

Quotient replay encodes every finite value exactly. Decoding always returns a value, the
coefficient rounded once, which is finite when the coefficient lies within the largest finite
magnitude, and `configured_recover` reads a recovery with range flags as that rounding of the exact
value, or as the ordinary zero where the exact value is zero. The configured instance inlines the
default `recover` with its own encoder and decoder, so no rule at the decoder applies:
`toReal_configured_recover` reads a recovery as the branches of that body (`configured_recover_eq`),
and the real casts of the primal of exact arithmetic (`cast_exact_primal_add` and the rest) read
the exact value as the real expression of the inputs, without reducing the coefficient trees. Every
checked configured operation computes its ordinary operation (`configured_addWithFlags_fst` and the
rest), and a zero range flag joined with the flag of the operation's loss condition certifies a
finite result that is not subnormal, without that loss (`isFinite_of_configuredFlags_eq_zero`).
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Numeric TorchLean.Numeric.CoefficientTree

/-- If two rationals enclosing `target` round to finite values with the same real value, that value
is the rounding of `target`. -/
theorem model_endpoint_rounding {format : FloatFormat} {lower upper : Rat} {target : ℝ}
    (hformat : format.isIEEE = true)
    (hlower : (lower : ℝ) ≤ target) (hupper : target ≤ (upper : ℝ))
    (hfiniteLower : Model.isFinite (Model.ofRat format lower) = true)
    (hfiniteUpper : Model.isFinite (Model.ofRat format upper) = true)
    (hsame : Model.toReal (Model.ofRat format lower) =
      Model.toReal (Model.ofRat format upper)) :
    Model.toReal (Model.ofRat format lower) = Model.roundAt format target := by
  have lowerRounding := Model.toReal_ofRat_eq_roundAt lower hformat hfiniteLower
  have upperRounding := Model.toReal_ofRat_eq_roundAt upper hformat hfiniteUpper
  have roundedLower := Model.roundAt_mono format hlower
  have roundedUpper := Model.roundAt_mono format hupper
  rw [← lowerRounding] at roundedLower
  rw [← upperRounding, ← hsame] at roundedUpper
  exact le_antisymm roundedLower roundedUpper

/-- The primal of an exact sum, as a real, is the sum of the primals. -/
@[roundoff_rule] theorem cast_exact_primal_add {n : Nat} (x y : Exact n) :
    (((x + y).tree.primal : Rat) : ℝ) = (x.tree.primal : ℝ) + (y.tree.primal : ℝ) := by
  rw [← Rat.cast_add]
  exact congrArg _ (CoefficientTree.primal_add _ _)

/-- The primal of an exact difference, as a real, is the difference of the primals. -/
@[roundoff_rule] theorem cast_exact_primal_sub {n : Nat} (x y : Exact n) :
    (((x - y).tree.primal : Rat) : ℝ) = (x.tree.primal : ℝ) - (y.tree.primal : ℝ) := by
  rw [← Rat.cast_sub]
  exact congrArg _ (CoefficientTree.primal_sub _ _)

/-- The primal of an exact product, as a real, is the product of the primals. -/
@[roundoff_rule] theorem cast_exact_primal_mul {n : Nat} (x y : Exact n) :
    (((x * y).tree.primal : Rat) : ℝ) = (x.tree.primal : ℝ) * (y.tree.primal : ℝ) := by
  rw [← Rat.cast_mul]
  exact congrArg _ (CoefficientTree.primal_mul _ _)

/-- The primal of an exact quotient, as a real, is the quotient of the primals. -/
@[roundoff_rule] theorem cast_exact_primal_div {n : Nat} (x y : Exact n) :
    (((x / y).tree.primal : Rat) : ℝ) = (x.tree.primal : ℝ) / (y.tree.primal : ℝ) := by
  rw [← Rat.cast_div]
  exact congrArg _ (CoefficientTree.primal_div _ _)

/-- The primal of an exact scalar, as a real, is the scalar. -/
@[roundoff_rule] theorem cast_exact_primal_scalar (q : Rat) (defined : Bool) :
    ((((⟨.scalar q, defined⟩ : Exact 0)).tree.primal : Rat) : ℝ) = (q : ℝ) := rfl

/-- A checked product is the value of `mulWithFlags` with the flags of both operands and of that
step. -/
theorem flagged_mul {α : Type} [ops : QuotientArithmetic α] (x y : Flagged α) :
    x * y = ⟨(ops.mulWithFlags x.value y.value).1,
      x.flags ||| y.flags ||| (ops.mulWithFlags x.value y.value).2⟩ := rfl

/-- A checked quotient is the value of `divWithFlags` with the flags of both operands and of that
step. -/
theorem flagged_div {α : Type} [ops : QuotientArithmetic α] (x y : Flagged α) :
    x / y = ⟨(ops.divWithFlags x.value y.value).1,
      x.flags ||| y.flags ||| (ops.divWithFlags x.value y.value).2⟩ := rfl

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The configured decoder rounds the rational value of a coefficient into the format. The result
need not be finite (`configured_decode_rounding`). -/
theorem configured_decode (coefficients : CoefficientTree 0) :
    @QuotientArithmetic.decode Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        coefficients =
      some (ExecFloat.Binary.ofModel
        (Model.ofRat format (CoefficientTree.primal coefficients)) : Value) := by
  cases coefficients with
  | scalar value => rfl

/-- If the configured encoder returns the coefficient `q`, the value decodes to the rational `q`. -/
theorem configured_encode (value : Value) (q : Rat)
    (encoded : @QuotientArithmetic.encode Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      value = some (.scalar q)) : ExecFloat.Binary.toRat? value = some q := by
  change (ExecFloat.Binary.toRat? value).map Coefficients.scalar = some (.scalar q) at encoded
  obtain ⟨actual, decoded, agrees⟩ := Option.map_eq_some_iff.mp encoded
  exact Coefficients.scalar.inj agrees ▸ decoded

/-- The rational coefficient of a configured value denotes its real value. Exceptional values
decode as zero on both sides. -/
@[simp] theorem cast_toRat_eq_toReal (value : Value) :
    (((ExecFloat.Binary.toRat? value).getD 0 : Rat) : ℝ) = ExecFloat.Binary.toReal value :=
  Model.cast_toRat_eq_toReal _

/-- Every finite configured value encodes as the rational it denotes. -/
theorem configured_encode_of_isFinite {value : Value}
    (hvalue : ExecFloat.Binary.isFinite value = true) :
    @QuotientArithmetic.encode Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) value =
      some (.scalar ((ExecFloat.Binary.toRat? value).getD 0)) := by
  obtain ⟨dyadic, decoded⟩ := Model.exists_toDyadic?_of_isFinite hvalue
  change (Model.toRat? (ExecFloat.Binary.toModel value)).map Coefficients.scalar = _
  simp [ExecFloat.Binary.toRat?, Model.toRat?, decoded]

/-- A coefficient within the largest finite magnitude decodes to a finite value, the coefficient
rounded once. -/
theorem configured_decode_rounding (value : Rat) {result : Value}
    (hformat : format.isIEEE = true)
    (hrange : |(value : ℝ)| ≤ Model.toReal (Model.posMaxFinite format))
    (decoded : @QuotientArithmetic.decode Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      (.scalar value) = some result) :
    ExecFloat.Binary.isFinite result = true ∧
      ExecFloat.Binary.toReal result = Model.roundAt format value := by
  obtain rfl := Option.some.inj decoded
  have finite := Model.isFinite_ofRat _ hformat hrange
  simp only [ExecFloat.Binary.isFinite, ExecFloat.Binary.toReal, ExecFloat.Binary.toModel_ofModel]
  exact ⟨finite, Model.toReal_ofRat_eq_roundAt _ hformat finite⟩

/-- The configured `recover`, the default body at the configured encoder and decoder: with nonzero
flags at finite inputs where `exact` at the rationals of the inputs is defined, `ordinary` where
that exact value and `ordinary` are both zero and the exact value rounded once otherwise, and
`ordinary` in every other case. -/
theorem configured_recover_eq {n : Nat} (flags : Nat) (inputs : Fin n → Value)
    (exact : {d : Nat} → (Fin n → Exact d) → Exact d) (ordinary : Value) :
    @QuotientArithmetic.recover Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        n flags inputs exact ordinary =
      if flags == 0 then ordinary
      else if (List.finRange n).all (fun i => ExecFloat.Binary.isFinite (inputs i)) then
        if (exact fun i =>
            (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ : Exact 0)).defined
        then
          if (ExecFloat.Binary.toRat? ordinary).any (· == 0) &&
              (exact fun i => (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ :
                Exact 0)).tree.primal == 0 then ordinary
          else ExecFloat.Binary.ofModel (Model.ofRat format (exact fun i =>
            (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ :
              Exact 0)).tree.primal)
        else ordinary
      else ordinary := by
  show (if flags == 0 then ordinary else if h : _ then _ else ordinary) = _
  beta_reduce
  by_cases hflags : flags == 0
  · simp only [hflags, ite_true]
  simp only [hflags, Bool.false_eq_true, ite_false]
  have hsome : ∀ i, ((ExecFloat.Binary.toRat? (inputs i)).map Coefficients.scalar).isSome =
      ExecFloat.Binary.isFinite (inputs i) := fun i => by
    rw [Option.isSome_map]
    exact Model.Algebraic.toRat?_isSome_eq_isFinite _
  by_cases hinputs : (List.finRange n).all (fun i => ExecFloat.Binary.isFinite (inputs i)) = true
  · have hfinite : ∀ i, ExecFloat.Binary.isFinite (inputs i) = true := by
      simpa [List.all_eq_true] using hinputs
    have hget : ∀ i (h : ((ExecFloat.Binary.toRat? (inputs i)).map Coefficients.scalar).isSome),
        ((ExecFloat.Binary.toRat? (inputs i)).map Coefficients.scalar).get h =
          .scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0) := fun i h =>
      Option.some.inj ((Option.some_get h).trans (configured_encode_of_isFinite (format := format)
        (plan := plan) (code := code) (hfinite i)))
    rw [dite_eq_left_of_eq_true (eq_true fun i => (hsome i).trans (hfinite i)),
      ite_eq_left hinputs]
    simp only [hget]
    generalize (exact fun i =>
      (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ : Exact 0)) = value
    obtain ⟨⟨q⟩, defined⟩ := value
    cases defined
    · rfl
    · cases ExecFloat.Binary.toRat? ordinary <;> simp [CoefficientTree.primal, Bool.and_comm]
  · have hnot : ¬ ∀ i, ((ExecFloat.Binary.toRat? (inputs i)).map Coefficients.scalar).isSome =
        true := fun h => hinputs (by simpa [List.all_eq_true, hsome] using h)
    rw [dite_eq_right_of_eq_false (eq_false hnot), ite_eq_right hinputs]

/-- The real value of a configured `recover` is that of `configured_recover_eq`'s branches. The
instance inlines the default body with its own encoder and decoder, so the analysis reads a
recovery through this exact observation, and the primal of the exact value through the casts of
its arithmetic (`cast_exact_primal_add` and the rest), without reducing the coefficient trees. -/
@[roundoff_rule] theorem toReal_configured_recover {n : Nat} (flags : Nat)
    (inputs : Fin n → Value) (exact : {d : Nat} → (Fin n → Exact d) → Exact d) (ordinary : Value) :
    ExecFloat.Binary.toReal
        (@QuotientArithmetic.recover Value QuotientArithmetic.configured n flags inputs exact
          ordinary) =
      ExecFloat.Binary.toReal (if flags == 0 then ordinary
      else if (List.finRange n).all (fun i => ExecFloat.Binary.isFinite (inputs i)) then
        if (exact fun i =>
            (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ : Exact 0)).defined
        then
          if (ExecFloat.Binary.toRat? ordinary).any (· == 0) &&
              (exact fun i => (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ :
                Exact 0)).tree.primal == 0 then ordinary
          else ExecFloat.Binary.ofModel (Model.ofRat format (exact fun i =>
            (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ :
              Exact 0)).tree.primal)
        else ordinary
      else ordinary) := by
  rw [configured_recover_eq]

/-- The configured `recover` with nonzero flags at finite inputs, where `exact` at the rationals of
the inputs is the rational `q` with nonzero divisors: `ordinary` where `q` is zero and `ordinary`
is a zero, and `q` rounded once otherwise. -/
theorem configured_recover {n : Nat} {flags : Nat} {inputs : Fin n → Value}
    {exact : {d : Nat} → (Fin n → Exact d) → Exact d} {ordinary : Value} {q : Rat}
    (hflags : flags ≠ 0) (hinputs : ∀ i, ExecFloat.Binary.isFinite (inputs i) = true)
    (hq : exact (fun i =>
      (⟨.scalar ((ExecFloat.Binary.toRat? (inputs i)).getD 0), true⟩ : Exact 0)) =
        ⟨.scalar q, true⟩) :
    @QuotientArithmetic.recover Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        n flags inputs exact ordinary =
      if q = 0 ∧ ExecFloat.Binary.toRat? ordinary = some 0 then ordinary
      else ExecFloat.Binary.ofModel (Model.ofRat format q) := by
  rw [configured_recover_eq, ite_eq_right (by simpa using hflags),
    ite_eq_left (by simpa [List.all_eq_true] using hinputs), hq]
  cases ExecFloat.Binary.toRat? ordinary <;> simp [CoefficientTree.primal, and_comm]

/-- Configured IEEE values support quotient replay. -/
theorem configured_supported (hformat : format.isIEEE = true) :
    (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)).supported =
      true := by
  change (format.encoding == .ieee) = true
  simp [FloatFormat.encoding_eq_ieee_of_isIEEE format hformat]

/-- A zero range flag joined with the flag of a loss condition certifies a finite value that is
not subnormal, and that the loss did not occur. A product loses a result that is zero while no
factor is, a quotient one that is zero while the dividend is not; a sum and a difference have no
loss condition, `loss = false`. -/
theorem isFinite_of_configuredFlags_eq_zero {value : Value}
    {loss : Bool} (hflags : QuotientArithmetic.configuredFlags value ||| loss.toNat = 0) :
    ExecFloat.Binary.isFinite value = true ∧
      ExecFloat.Binary.isSubnormal value = false ∧ loss = false := by
  obtain ⟨range, lost⟩ := Nat.or_eq_zero_iff.mp hflags
  unfold QuotientArithmetic.configuredFlags at range
  cases loss <;> simp_all

section Checked

variable [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]

section Add

variable [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

/-- A checked configured sum computes the ordinary sum. -/
theorem configured_addWithFlags_fst (x y : Value) :
    (@QuotientArithmetic.addWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).1 =
      x + y :=
  ExecFloat.Binary.toModel_inj.mp <|
    (ExecFloat.Binary.toModel_ofModel _).trans (ExecFloat.Binary.toModel_hAdd x y).symm

/-- A checked configured sum without range flags is finite and not subnormal. -/
theorem isFinite_add_of_flags_eq_zero {x y : Value}
    (hflags : (@QuotientArithmetic.addWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).2 = 0) :
    ExecFloat.Binary.isFinite (x + y) = true ∧ ExecFloat.Binary.isSubnormal (x + y) = false := by
  rw [← configured_addWithFlags_fst]
  exact (isFinite_of_configuredFlags_eq_zero (loss := false)
    (by rwa [Bool.toNat_false, Nat.or_zero])).imp_right And.left

end Add

section Sub

variable [cap : ExecFloat.Sub (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.sub]

/-- A checked configured difference computes the ordinary difference. -/
theorem configured_subWithFlags_fst (x y : Value) :
    (@QuotientArithmetic.subWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).1 =
      x - y :=
  ExecFloat.Binary.toModel_inj.mp <|
    (ExecFloat.Binary.toModel_ofModel _).trans (ExecFloat.Binary.toModel_hSub x y).symm

/-- A checked configured difference without range flags is finite and not subnormal. -/
theorem isFinite_sub_of_flags_eq_zero {x y : Value}
    (hflags : (@QuotientArithmetic.subWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).2 = 0) :
    ExecFloat.Binary.isFinite (x - y) = true ∧ ExecFloat.Binary.isSubnormal (x - y) = false := by
  rw [← configured_subWithFlags_fst]
  exact (isFinite_of_configuredFlags_eq_zero (loss := false)
    (by rwa [Bool.toNat_false, Nat.or_zero])).imp_right And.left

end Sub

section Mul

variable [cap : ExecFloat.Mul (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.mul]

/-- A checked configured product computes the ordinary product. -/
theorem configured_mulWithFlags_fst (x y : Value) :
    (@QuotientArithmetic.mulWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).1 =
      x * y :=
  ExecFloat.Binary.toModel_inj.mp <|
    (ExecFloat.Binary.toModel_ofModel _).trans (ExecFloat.Binary.toModel_hMul x y).symm

/-- A checked configured product without range flags is finite and not subnormal, and if it is
zero then so is a factor. -/
theorem isFinite_mul_of_flags_eq_zero {x y : Value}
    (hflags : (@QuotientArithmetic.mulWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).2 = 0) :
    ExecFloat.Binary.isFinite (x * y) = true ∧ ExecFloat.Binary.isSubnormal (x * y) = false ∧
      (ExecFloat.Binary.isZero (x * y) = true →
        ExecFloat.Binary.isZero x = true ∨ ExecFloat.Binary.isZero y = true) := by
  have ⟨finite, subnormal, kept⟩ : ExecFloat.Binary.isFinite (x * y) = true ∧
      ExecFloat.Binary.isSubnormal (x * y) = false ∧ (ExecFloat.Binary.isZero (x * y) &&
        !ExecFloat.Binary.isZero x && !ExecFloat.Binary.isZero y) = false := by
    rw [← configured_mulWithFlags_fst]
    exact isFinite_of_configuredFlags_eq_zero hflags
  refine ⟨finite, subnormal, fun zero => ?_⟩
  cases hx : ExecFloat.Binary.isZero x <;> simp_all

end Mul

section Div

variable [cap : ExecFloat.Div (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.div]

/-- A checked configured quotient computes the ordinary quotient. -/
theorem configured_divWithFlags_fst (x y : Value) :
    (@QuotientArithmetic.divWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).1 =
      x / y :=
  ExecFloat.Binary.toModel_inj.mp <|
    (ExecFloat.Binary.toModel_ofModel _).trans (ExecFloat.Binary.toModel_hDiv x y).symm

/-- A checked configured quotient without range flags is finite and not subnormal, and if it is
zero then so is the dividend. -/
theorem isFinite_div_of_flags_eq_zero {x y : Value}
    (hflags : (@QuotientArithmetic.divWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x y).2 = 0) :
    ExecFloat.Binary.isFinite (x / y) = true ∧ ExecFloat.Binary.isSubnormal (x / y) = false ∧
      (ExecFloat.Binary.isZero (x / y) = true → ExecFloat.Binary.isZero x = true) := by
  have ⟨finite, subnormal, kept⟩ : ExecFloat.Binary.isFinite (x / y) = true ∧
      ExecFloat.Binary.isSubnormal (x / y) = false ∧
        (ExecFloat.Binary.isZero (x / y) && !ExecFloat.Binary.isZero x) = false := by
    rw [← configured_divWithFlags_fst]
    exact isFinite_of_configuredFlags_eq_zero hflags
  exact ⟨finite, subnormal, fun zero => by simpa [zero] using kept⟩

end Div

end Checked

/-- If the roundings of two rationals enclosing `target` both decode to the rational `shared`, the
rounding of the lower one is the rounding of `target`, for any storage plan and code. -/
theorem configured_endpoint_rounding {lower upper shared : Rat} {target : ℝ}
    (hformat : format.isIEEE = true)
    (hlower : (lower : ℝ) ≤ target) (hupper : target ≤ (upper : ℝ))
    (lowerEncoding : ExecFloat.Binary.toRat?
      (ExecFloat.Binary.ofModel (Model.ofRat format lower) : Value) = some shared)
    (upperEncoding : ExecFloat.Binary.toRat?
      (ExecFloat.Binary.ofModel (Model.ofRat format upper) : Value) = some shared) :
    ExecFloat.Binary.toReal
      (ExecFloat.Binary.ofModel (Model.ofRat format lower) : Value) =
      Model.roundAt format target := by
  have lowerDecode : Model.toRat? (Model.ofRat format lower) = some shared := by
    simpa only [ExecFloat.Binary.toRat?, ExecFloat.Binary.toModel_ofModel] using lowerEncoding
  have upperDecode : Model.toRat? (Model.ofRat format upper) = some shared := by
    simpa only [ExecFloat.Binary.toRat?, ExecFloat.Binary.toModel_ofModel] using upperEncoding
  have finiteLower := Model.Algebraic.isFinite_of_toRat?_eq_some lowerDecode
  have finiteUpper := Model.Algebraic.isFinite_of_toRat?_eq_some upperDecode
  have realLower := Model.Algebraic.toReal_of_toRat?_eq_some lowerDecode
  have realUpper := Model.Algebraic.toReal_of_toRat?_eq_some upperDecode
  have same := realLower.trans realUpper.symm
  simpa only [ExecFloat.Binary.toReal, ExecFloat.Binary.toModel_ofModel] using
    model_endpoint_rounding hformat hlower hupper finiteLower finiteUpper same

/-- A successful `enclosedSlope?` returns the rounding of `idealSlope` at the rationals that the
input and the seed encode, with seed `1` when there is none. -/
theorem enclosedSlope_rounding (input : Value) (seed : Option Value) (isTanh : Bool)
    {result : Value} (hformat : format.isIEEE = true)
    (accepted : @enclosedSlope? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      input seed isTanh = some result) :
    ExecFloat.Binary.toReal result = Model.roundAt format
      (idealSlope (.scalar ((ExecFloat.Binary.toRat? input).getD 0))
        (.scalar (match seed with
          | none => 1
          | some upstream => (ExecFloat.Binary.toRat? upstream).getD 0)) isTanh).primal := by
  let ops : QuotientArithmetic Value := QuotientArithmetic.configured
  have recovered := @enclosedSlope?_eq_some Value ops input seed isTanh result accepted
  obtain ⟨encodedInput, encodedSeed, bounds, inputEncoded, seedEncoded, contained,
    lowerDecoded, upper, shared, upperDecoded, resultEncoded, upperEncoded⟩ := recovered
  cases encodedInput with | scalar inputQ =>
    cases encodedSeed with | scalar seedQ =>
      cases bounds with | scalar interval =>
        cases shared with | scalar sharedQ =>
          have inputDecoded := configured_encode input inputQ inputEncoded
          have inputValue : inputQ = (ExecFloat.Binary.toRat? input).getD 0 := by
            simp only [inputDecoded, Option.getD_some]
          have seedValue : seedQ = (match seed with
              | none => 1
              | some upstream => (ExecFloat.Binary.toRat? upstream).getD 0) := by
            cases seed with
            | none =>
                change some (Coefficients.scalar (1 : Rat)) =
                  some (Coefficients.scalar seedQ) at seedEncoded
                change seedQ = (1 : Rat)
                exact (Coefficients.scalar.inj (Option.some.inj seedEncoded)).symm
            | some upstream =>
                have decoded := configured_encode upstream seedQ seedEncoded
                change seedQ = (ExecFloat.Binary.toRat? upstream).getD 0
                simp only [decoded, Option.getD_some]
          let target : ℝ := (idealSlope (.scalar inputQ) (.scalar seedQ) isTanh).primal
          have targetContained : interval.ContainsReal some target := by
            cases meaning : idealSlope (.scalar inputQ) (.scalar seedQ) isTanh with
            | scalar reference =>
                simpa only [target, meaning, Related, CoefficientTree.primal] using contained
          obtain ⟨lowerBound, upperBound⟩ :=
            (Interval.containsReal_some_iff interval target).mp targetContained
          change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.lo) : Value) =
            some result at lowerDecoded
          change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.hi) : Value) =
            some upper at upperDecoded
          have resultDecoded := configured_encode result sharedQ resultEncoded
          have upperResultDecoded := configured_encode upper sharedQ upperEncoded
          have packedLower := Option.some.inj lowerDecoded
          have packedUpper := Option.some.inj upperDecoded
          have rounded := configured_endpoint_rounding
            hformat lowerBound upperBound
            ((congrArg ExecFloat.Binary.toRat? packedLower).trans resultDecoded)
            ((congrArg ExecFloat.Binary.toRat? packedUpper).trans upperResultDecoded)
          have actualRounding : ExecFloat.Binary.toReal result = Model.roundAt format target :=
            (congrArg ExecFloat.Binary.toReal packedLower).symm.trans rounded
          cases seed <;> simpa only [target, inputValue, seedValue] using actualRounding

/-- A successful `enclosedPowerSlope?` returns the rounding of the power slope
`e * (x ^ (e - 1) * g)` at the values of the configured base `x`, exponent `e` and seed `g`. -/
theorem enclosedPowerSlope_rounding (base exponent seed : Value) {result : Value}
    (hformat : format.isIEEE = true)
    (accepted : @enclosedPowerSlope? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent seed = some result) :
    ExecFloat.Binary.toReal result = Model.roundAt format (ExecFloat.Binary.toReal exponent *
      (ExecFloat.Binary.toReal base ^ (ExecFloat.Binary.toReal exponent - 1) *
        ExecFloat.Binary.toReal seed)) := by
  let ops : QuotientArithmetic Value := QuotientArithmetic.configured
  have recovered := @enclosedPowerSlope?_eq_some Value ops base exponent seed result accepted
  obtain ⟨encodedBase, encodedExponent, encodedSeed, bounds, baseEncoded, exponentEncoded,
    seedEncoded, branch, lowerDecoded, upper, shared, upperDecoded, resultEncoded,
    upperEncoded⟩ := recovered
  obtain ⟨_, contained⟩ := branch.resolve_right fun ⟨varying, _⟩ =>
    varying (by cases encodedExponent with | scalar value => rfl)
  cases encodedBase with | scalar baseQ =>
    cases encodedExponent with | scalar exponentQ =>
      cases encodedSeed with | scalar seedQ =>
        cases bounds with | scalar interval =>
          cases shared with | scalar sharedQ =>
            let target : ℝ := (exponentQ : ℝ) * ((baseQ : ℝ) ^ ((exponentQ : ℝ) - 1) * (seedQ : ℝ))
            have targetContained : interval.ContainsReal some target := by
              have meaning := idealPowerSlope_scalar baseQ seedQ exponentQ
              change Related _ _ (idealPowerSlope _ _ exponentQ) at contained
              cases ideal : idealPowerSlope (.scalar baseQ) (.scalar seedQ) exponentQ with
              | scalar reference =>
                  rw [ideal] at contained meaning
                  simpa only [target, ← meaning, Related, CoefficientTree.primal] using
                    contained
            obtain ⟨lowerBound, upperBound⟩ :=
              (Interval.containsReal_some_iff interval target).mp targetContained
            change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.lo) : Value) =
              some result at lowerDecoded
            change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.hi) : Value) =
              some upper at upperDecoded
            have packedLower := Option.some.inj lowerDecoded
            have packedUpper := Option.some.inj upperDecoded
            have rounded := configured_endpoint_rounding hformat lowerBound upperBound
              ((congrArg ExecFloat.Binary.toRat? packedLower).trans
                (configured_encode result sharedQ resultEncoded))
              ((congrArg ExecFloat.Binary.toRat? packedUpper).trans
                (configured_encode upper sharedQ upperEncoded))
            have value (v : Value) (q : Rat) (encoded : @QuotientArithmetic.encode Value ops v =
                some (.scalar q)) : (q : ℝ) = ExecFloat.Binary.toReal v := by
              rw [← cast_toRat_eq_toReal, configured_encode v q encoded]
              rfl
            rw [← value base baseQ baseEncoded, ← value exponent exponentQ exponentEncoded,
              ← value seed seedQ seedEncoded]
            exact (congrArg ExecFloat.Binary.toReal packedLower).symm.trans rounded

/-- A successful `enclosedPowJVP?` returns the rounding of the power tangent
`x ^ y * (dy * log x + y * (dx / x))` at the values of the configured base `x`, exponent `y` and
directions `dx` and `dy`. -/
theorem enclosedPowerTangent_rounding
    (base exponent baseDirection exponentDirection : Value) {result : Value}
    (hformat : format.isIEEE = true)
    (accepted : @enclosedPowJVP? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent baseDirection exponentDirection = some result) :
    ExecFloat.Binary.toReal result = Model.roundAt format
      (ExecFloat.Binary.toReal base ^ ExecFloat.Binary.toReal exponent *
        (ExecFloat.Binary.toReal exponentDirection * Real.log (ExecFloat.Binary.toReal base) +
          ExecFloat.Binary.toReal exponent *
            (ExecFloat.Binary.toReal baseDirection / ExecFloat.Binary.toReal base))) := by
  let ops : QuotientArithmetic Value := QuotientArithmetic.configured
  have recovered := @enclosedPowJVP?_eq_some Value ops base exponent baseDirection
    exponentDirection result accepted
  obtain ⟨encodedBase, encodedExponent, encodedBaseDirection, encodedExponentDirection, bounds,
    baseEncoded, exponentEncoded, baseDirectionEncoded, exponentDirectionEncoded, positive,
    contained, lowerDecoded, upper, shared, upperDecoded, resultEncoded, upperEncoded⟩ := recovered
  cases encodedBase with | scalar baseQ =>
    cases encodedExponent with | scalar exponentQ =>
      cases encodedBaseDirection with | scalar baseDirectionQ =>
        cases encodedExponentDirection with | scalar exponentDirectionQ =>
          cases bounds with | scalar interval =>
            cases shared with | scalar sharedQ =>
              let target : ℝ := (baseQ : ℝ) ^ (exponentQ : ℝ) *
                ((exponentDirectionQ : ℝ) * Real.log baseQ +
                  (exponentQ : ℝ) * ((baseDirectionQ : ℝ) / baseQ))
              have targetContained : interval.ContainsReal some target := by
                have meaning := idealPowJVP_scalar baseQ exponentQ baseDirectionQ
                  exponentDirectionQ positive
                cases ideal : idealPowJVP (.scalar baseQ) (.scalar exponentQ)
                    (.scalar baseDirectionQ) (.scalar exponentDirectionQ) with
                | scalar reference =>
                    rw [ideal] at contained meaning
                    simpa only [target, ← meaning, Related, CoefficientTree.primal] using
                      contained
              obtain ⟨lowerBound, upperBound⟩ :=
                (Interval.containsReal_some_iff interval target).mp targetContained
              change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.lo) : Value) =
                some result at lowerDecoded
              change some (ExecFloat.Binary.ofModel (Model.ofRat format interval.hi) : Value) =
                some upper at upperDecoded
              have packedLower := Option.some.inj lowerDecoded
              have packedUpper := Option.some.inj upperDecoded
              have rounded := configured_endpoint_rounding hformat lowerBound upperBound
                ((congrArg ExecFloat.Binary.toRat? packedLower).trans
                  (configured_encode result sharedQ resultEncoded))
                ((congrArg ExecFloat.Binary.toRat? packedUpper).trans
                  (configured_encode upper sharedQ upperEncoded))
              have value (v : Value) (q : Rat) (encoded : @QuotientArithmetic.encode Value ops v =
                  some (.scalar q)) : (q : ℝ) = ExecFloat.Binary.toReal v := by
                rw [← cast_toRat_eq_toReal, configured_encode v q encoded]
                rfl
              rw [← value base baseQ baseEncoded, ← value exponent exponentQ exponentEncoded,
                ← value baseDirection baseDirectionQ baseDirectionEncoded,
                ← value exponentDirection exponentDirectionQ exponentDirectionEncoded]
              exact (congrArg ExecFloat.Binary.toReal packedLower).symm.trans rounded

/-- A recovered power slope is within `Model.halfUlpAt` of the slope `e * x ^ (e - 1) * g` at the
values of the configured base `x`, exponent `e` and seed `g`. -/
theorem abs_enclosedPowerSlope_sub_le (base exponent seed : Value)
    (hformat : format.isIEEE = true)
    (found : (@enclosedPowerSlope? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent seed).isSome) :
    |ExecFloat.Binary.toReal ((@enclosedPowerSlope? Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        base exponent seed).get found) -
      ExecFloat.Binary.toReal exponent *
        ExecFloat.Binary.toReal base ^ (ExecFloat.Binary.toReal exponent - 1) *
        ExecFloat.Binary.toReal seed| ≤
      Model.halfUlpAt format (ExecFloat.Binary.toReal exponent *
        ExecFloat.Binary.toReal base ^ (ExecFloat.Binary.toReal exponent - 1) *
        ExecFloat.Binary.toReal seed) := by
  rw [enclosedPowerSlope_rounding base exponent seed hformat
    (Option.eq_some_of_isSome found), ← mul_assoc]
  exact Model.abs_roundAt_sub_le _ _

/-- The mixed form of `abs_enclosedPowerSlope_sub_le`: one rounding. -/
theorem mixedError_enclosedPowerSlope (base exponent seed : Value)
    (hformat : format.isIEEE = true)
    (found : (@enclosedPowerSlope? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent seed).isSome) :
    MixedError (ExecFloat.Binary.toReal ((@enclosedPowerSlope? Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        base exponent seed).get found))
      (ExecFloat.Binary.toReal exponent *
        ExecFloat.Binary.toReal base ^ (ExecFloat.Binary.toReal exponent - 1) *
        ExecFloat.Binary.toReal seed)
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) := by
  refine ExecFloat.Binary.mixedError_toReal_of_eq_roundAt ?_
  rw [enclosedPowerSlope_rounding base exponent seed hformat
    (Option.eq_some_of_isSome found), ← mul_assoc]

/-- A recovered power tangent is within `Model.halfUlpAt` of the tangent
`x ^ y * (dy * log x + y * (dx / x))` at the values of the configured base `x`, exponent `y` and
directions `dx` and `dy`. -/
theorem abs_enclosedPowJVP_sub_le (base exponent baseDirection exponentDirection : Value)
    (hformat : format.isIEEE = true)
    (found : (@enclosedPowJVP? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent baseDirection exponentDirection).isSome) :
    |ExecFloat.Binary.toReal ((@enclosedPowJVP? Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        base exponent baseDirection exponentDirection).get found) -
      ExecFloat.Binary.toReal base ^ ExecFloat.Binary.toReal exponent *
        (ExecFloat.Binary.toReal exponentDirection * Real.log (ExecFloat.Binary.toReal base) +
          ExecFloat.Binary.toReal exponent *
            (ExecFloat.Binary.toReal baseDirection / ExecFloat.Binary.toReal base))| ≤
      Model.halfUlpAt format (ExecFloat.Binary.toReal base ^ ExecFloat.Binary.toReal exponent *
        (ExecFloat.Binary.toReal exponentDirection * Real.log (ExecFloat.Binary.toReal base) +
          ExecFloat.Binary.toReal exponent *
            (ExecFloat.Binary.toReal baseDirection / ExecFloat.Binary.toReal base))) := by
  rw [enclosedPowerTangent_rounding base exponent baseDirection exponentDirection hformat
    (Option.eq_some_of_isSome found)]
  exact Model.abs_roundAt_sub_le _ _

/-- The mixed form of `abs_enclosedPowJVP_sub_le`: one rounding. -/
theorem mixedError_enclosedPowJVP (base exponent baseDirection exponentDirection : Value)
    (hformat : format.isIEEE = true)
    (found : (@enclosedPowJVP? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      base exponent baseDirection exponentDirection).isSome) :
    MixedError (ExecFloat.Binary.toReal ((@enclosedPowJVP? Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        base exponent baseDirection exponentDirection).get found))
      (ExecFloat.Binary.toReal base ^ ExecFloat.Binary.toReal exponent *
        (ExecFloat.Binary.toReal exponentDirection * Real.log (ExecFloat.Binary.toReal base) +
          ExecFloat.Binary.toReal exponent *
            (ExecFloat.Binary.toReal baseDirection / ExecFloat.Binary.toReal base)))
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  ExecFloat.Binary.mixedError_toReal_of_eq_roundAt <|
    enclosedPowerTangent_rounding base exponent baseDirection exponentDirection hformat
      (Option.eq_some_of_isSome found)

/-- The tail `exp (-|x|)`, or `exp (-2 * |x|)` for tanh, of the slope that `enclosedSlope?`
rounds. These macros inline the reference of `enclosedSlope_get_error`: roundoff only reads a rule
whose conclusion is a `≤` itself, not one under `let`. -/
local macro "slopeTail " input:term:max isTanh:term:max : term =>
  `(Real.exp (-(if $isTanh then (2 : ℝ) else 1) * |ExecFloat.Binary.toReal $input|))

/-- The seed (`1` without one) times the tail. The match does not generalize the hypotheses that
mention the seed, so that the statement and its proof elaborate it alike. -/
local macro "slopeNumerator " input:term:max seed:term:max isTanh:term:max : term =>
  `((match (generalizing := false) $seed:term with
    | none => 1
    | some upstream => ExecFloat.Binary.toReal upstream) * slopeTail $input $isTanh)

/-- The exact slope, in the arithmetic `enclosedSlope?` rounds. -/
local macro "slopeReference " input:term:max seed:term:max isTanh:term:max : term =>
  `((if $isTanh then
      (slopeNumerator $input $seed $isTanh + slopeNumerator $input $seed $isTanh) +
        (slopeNumerator $input $seed $isTanh + slopeNumerator $input $seed $isTanh)
    else slopeNumerator $input $seed $isTanh) /
    ((1 + slopeTail $input $isTanh) * (1 + slopeTail $input $isTanh)))

/-- A successful `enclosedSlope?` is within `Model.halfUlpAt` of the exact slope at the real input
`x` and seed `g` (`1` without a seed): `g * e / (1 + e) ^ 2` with `e = exp (-|x|)`, or for tanh
`4 * g * e / (1 + e) ^ 2` with `e = exp (-2 * |x|)`. -/
theorem enclosedSlope_get_error (input : Value) (seed : Option Value) (isTanh : Bool)
    (hformat : format.isIEEE = true)
    (found : (@enclosedSlope? Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
      input seed isTanh).isSome) :
    |ExecFloat.Binary.toReal
        ((@enclosedSlope? Value
          (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
          input seed isTanh).get found) - slopeReference input seed isTanh| ≤
      Model.halfUlpAt format (slopeReference input seed isTanh) := by
  have accepted := Option.eq_some_of_isSome found
  have rounded := enclosedSlope_rounding input seed isTanh hformat accepted
  rw [idealSlope_scalar] at rounded
  have observed : ExecFloat.Binary.toReal
      ((@enclosedSlope? Value
        (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
        input seed isTanh).get found) =
        Model.roundAt format (slopeReference input seed isTanh) := by
    cases seed <;>
      simpa only [ExecFloat.Binary.toRat?, Model.cast_toRat_eq_toReal, ExecFloat.Binary.toReal,
        Rat.cast_one] using rounded
  rw [observed]
  exact Model.abs_roundAt_sub_le _ _

end Configured

end TorchLean.Roundoff

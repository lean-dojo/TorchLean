/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Products
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Native recovered slopes for `roundoff`

`Numeric.sigmoidTanhSlope`, the slope of the sigmoid and of tanh in their derivatives, recovers the
slope with `enclosedSlope?` when the checked arithmetic loses range: the decoded lower endpoint of
a certified enclosure of the exact slope at the rationals of the input and the seed, when it encodes
as the decoded upper endpoint does. Over every IEEE host format that result is finite and is the
exact slope rounded once (`hostFloat_enclosedSlope`, as `hostFloat_enclosedLog` is for the
logarithm), so a slope that native `Float32` arithmetic recovers imports as a finite value within
half a unit in the last place of the slope at the imports of its input and seed
(`isFinite_enclosedSlope_ofFloat32`, `abs_enclosedSlope_ofFloat32_sub_le`, the native forms of the
configured `enclosedSlope_get_error`). The module also registers `native_decode_float32`, which
reads the slope that the checked path rebuilds from the half exponential over rational coefficients
as the host's conversion of its rational. As `roundoff_rule`s they read the native backward routes
of `Op.sigmoid`, `Op.tanh`, `Op.silu` and the tanh `Op.gelu` up to the host contracts of
`Float32.exp`; under those contracts the analysis of these routes exceeds the default heartbeat
budget.

`Numeric.powBackwardBase`, the pullback of a power at a constant exponent, recovers its slope with
`enclosedPowerSlope?` in the same way. Over every IEEE host format that result is finite and is
the slope `e * (x ^ (e - 1) * g)` at the rationals of the base, exponent and seed rounded once
(`hostFloat_enclosedPowerSlope`), so a native `Float32` one imports within half a unit in the last
place of the slope at the imports (`abs_enclosedPowerSlope_ofFloat32_sub_le`, the native form of
the configured `abs_enclosedPowerSlope_sub_le`). Its tangent and its pullback to the exponent
recover the tangent `x ^ y * (dy * log x + y * (dx / x))` with `enclosedPowJVP?`, which is finite
and rounded once in the same way (`hostFloat_enclosedPowJVP`,
`abs_enclosedPowJVP_ofFloat32_sub_le`).

The coverage modules of these operators, `TorchLean/Verify/Coverage/Elementwise/Sigmoid.lean`,
`TorchLean/Verify/Coverage/Elementwise/Activation.lean` and
`TorchLean/Verify/Coverage/Elementwise/Arithmetic.lean`, are the ones that import this module.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open ExecFloat.Binary (toReal isFinite ofFloat32)
open Numeric (HostFloat NativeFormat QuotientArithmetic Coefficients enclosedSlope? idealSlope
  enclosedPowerSlope? enclosedPowJVP?)

/-- A slope that the checked native arithmetic of a host format recovers is finite and is the
slope at the rationals of its input and seed (`1` without one) rounded once in that format, when
the host's conversion of a rational has the model's real value and finiteness. -/
theorem hostFloat_enclosedSlope {α : Type} [NativeFormat α] [HostFloat α] [BEq α] [LT α]
    [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α]
    (hformat : (HostFloat.format α).isIEEE = true)
    (hofRat : ∀ q : ℚ, Model.isFinite (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.isFinite (Model.ofRat (HostFloat.format α) q) ∧
      Model.toReal (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.toReal (Model.ofRat (HostFloat.format α) q))
    (x : α) (seed : Option α) (isTanh : Bool) {result : α}
    (accepted : enclosedSlope? (ops := QuotientArithmetic.native) x seed isTanh = some result) :
    Model.isFinite (HostFloat.toModel result) = true ∧ Model.toReal (HostFloat.toModel result) =
      Model.roundAt (HostFloat.format α)
        (idealSlope (.scalar ((Model.toRat? (HostFloat.toModel x)).getD 0))
          (.scalar (match (generalizing := false) seed with
            | none => 1
            | some upstream => (Model.toRat? (HostFloat.toModel upstream)).getD 0))
          isTanh).primal := by
  obtain ⟨input, upstream, bounds, inputEncoded, seedEncoded, contained, lowerDecoded, upper,
    shared, upperDecoded, resultEncoded, upperEncoded⟩ :=
    Numeric.enclosedSlope?_eq_some (ops := QuotientArithmetic.native) x seed isTanh accepted
  cases input with | scalar inputQ => ?_
  cases upstream with | scalar seedQ => ?_
  cases bounds with | scalar I => ?_
  cases shared with | scalar s => ?_
  have encoded (v : α) {q : ℚ}
      (h : (Model.toRat? (HostFloat.toModel v)).map Coefficients.scalar = some (.scalar q)) :
      q = (Model.toRat? (HostFloat.toModel v)).getD 0 := by
    obtain ⟨r, hr, hrs⟩ := Option.map_eq_some_iff.mp h
    cases Coefficients.scalar.inj hrs
    simp [hr]
  have inputValue := encoded x inputEncoded
  have seedValue : seedQ = (match (generalizing := false) seed with
      | none => 1
      | some upstream => (Model.toRat? (HostFloat.toModel upstream)).getD 0) := by
    cases seed with
    | none =>
      change some (Coefficients.scalar (1 : Rat)) = some (Coefficients.scalar seedQ) at seedEncoded
      exact (Coefficients.scalar.inj (Option.some.inj seedEncoded)).symm
    | some v => exact encoded v seedEncoded
  have hbounds : (I.lo : ℝ) ≤ (idealSlope (.scalar inputQ) (.scalar seedQ) isTanh).primal ∧
      (idealSlope (.scalar inputQ) (.scalar seedQ) isTanh).primal ≤ (I.hi : ℝ) := by
    cases meaning : idealSlope (.scalar inputQ) (.scalar seedQ) isTanh with
    | scalar reference =>
      rw [meaning] at contained
      exact (FloatLib.Numerics.Interval.containsReal_some_iff I _).mp contained
  change some (HostFloat.ofRat I.lo) = some result at lowerDecoded
  change some (HostFloat.ofRat I.hi) = some upper at upperDecoded
  cases Option.some.inj lowerDecoded
  cases Option.some.inj upperDecoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.lo : α))).map
    Coefficients.scalar = some (.scalar s) at resultEncoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.hi : α))).map
    Coefficients.scalar = some (.scalar s) at upperEncoded
  obtain ⟨lo, hlo, hlos⟩ := Option.map_eq_some_iff.mp resultEncoded
  obtain ⟨hi, hhi, hhis⟩ := Option.map_eq_some_iff.mp upperEncoded
  cases Coefficients.scalar.inj hlos
  cases Coefficients.scalar.inj hhis
  obtain ⟨sameFiniteLo, sameRealLo⟩ := hofRat I.lo
  obtain ⟨sameFiniteHi, sameRealHi⟩ := hofRat I.hi
  have finiteLo := sameFiniteLo ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hlo
  have finiteHi := sameFiniteHi ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hhi
  have realLo := sameRealLo ▸ Model.Algebraic.toReal_of_toRat?_eq_some hlo
  have realHi := sameRealHi ▸ Model.Algebraic.toReal_of_toRat?_eq_some hhi
  rw [inputValue, seedValue] at hbounds
  refine ⟨sameFiniteLo.trans finiteLo, sameRealLo.trans ?_⟩
  exact model_endpoint_rounding hformat hbounds.1 hbounds.2 finiteLo finiteHi
    (realLo.trans realHi.symm)

/-- A power slope that the checked native arithmetic of a host format recovers is finite and is the
slope `e * (x ^ (e - 1) * g)` at the rationals of its base `x`, exponent `e` and seed `g` rounded
once in that format, when the host's conversion of a rational has the model's real value and
finiteness. -/
theorem hostFloat_enclosedPowerSlope {α : Type} [NativeFormat α] [HostFloat α] [BEq α] [LT α]
    [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α]
    (hformat : (HostFloat.format α).isIEEE = true)
    (hofRat : ∀ q : ℚ, Model.isFinite (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.isFinite (Model.ofRat (HostFloat.format α) q) ∧
      Model.toReal (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.toReal (Model.ofRat (HostFloat.format α) q))
    (base exponent seed : α) {result : α}
    (accepted : enclosedPowerSlope? (ops := QuotientArithmetic.native) base exponent seed =
      some result) :
    Model.isFinite (HostFloat.toModel result) = true ∧ Model.toReal (HostFloat.toModel result) =
      Model.roundAt (HostFloat.format α)
        (((Model.toRat? (HostFloat.toModel exponent)).getD 0 : ℝ) *
          (((Model.toRat? (HostFloat.toModel base)).getD 0 : ℝ) ^
              (((Model.toRat? (HostFloat.toModel exponent)).getD 0 : ℝ) - 1) *
            ((Model.toRat? (HostFloat.toModel seed)).getD 0 : ℝ))) := by
  obtain ⟨input, power, upstream, bounds, inputEncoded, powerEncoded, seedEncoded, branch,
    lowerDecoded, upper, shared, upperDecoded, resultEncoded, upperEncoded⟩ :=
    Numeric.enclosedPowerSlope?_eq_some (ops := QuotientArithmetic.native) base exponent seed
      accepted
  -- At depth zero every coefficient tree is a scalar, so the exponent is constant.
  obtain ⟨_, contained⟩ := branch.resolve_right fun ⟨varying, _⟩ =>
    varying (by cases power with | scalar value => rfl)
  cases input with | scalar baseQ => ?_
  cases power with | scalar exponentQ => ?_
  cases upstream with | scalar seedQ => ?_
  cases bounds with | scalar I => ?_
  cases shared with | scalar s => ?_
  have encoded (v : α) {q : ℚ}
      (h : (Model.toRat? (HostFloat.toModel v)).map Coefficients.scalar = some (.scalar q)) :
      q = (Model.toRat? (HostFloat.toModel v)).getD 0 := by
    obtain ⟨r, hr, hrs⟩ := Option.map_eq_some_iff.mp h
    cases Coefficients.scalar.inj hrs
    simp [hr]
  have hbounds : (I.lo : ℝ) ≤ (exponentQ : ℝ) * ((baseQ : ℝ) ^ ((exponentQ : ℝ) - 1) * seedQ) ∧
      (exponentQ : ℝ) * ((baseQ : ℝ) ^ ((exponentQ : ℝ) - 1) * seedQ) ≤ (I.hi : ℝ) := by
    have meaning := Numeric.idealPowerSlope_scalar baseQ seedQ exponentQ
    change Numeric.CoefficientTree.Related _ _ (Numeric.idealPowerSlope _ _ exponentQ) at contained
    cases ideal : Numeric.idealPowerSlope (.scalar baseQ) (.scalar seedQ) exponentQ with
    | scalar reference =>
      rw [ideal] at contained meaning
      have bounded := (FloatLib.Numerics.Interval.containsReal_some_iff I reference).mp contained
      simpa only [← meaning, Numeric.CoefficientTree.primal] using bounded
  change some (HostFloat.ofRat I.lo) = some result at lowerDecoded
  change some (HostFloat.ofRat I.hi) = some upper at upperDecoded
  cases Option.some.inj lowerDecoded
  cases Option.some.inj upperDecoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.lo : α))).map
    Coefficients.scalar = some (.scalar s) at resultEncoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.hi : α))).map
    Coefficients.scalar = some (.scalar s) at upperEncoded
  obtain ⟨lo, hlo, hlos⟩ := Option.map_eq_some_iff.mp resultEncoded
  obtain ⟨hi, hhi, hhis⟩ := Option.map_eq_some_iff.mp upperEncoded
  cases Coefficients.scalar.inj hlos
  cases Coefficients.scalar.inj hhis
  obtain ⟨sameFiniteLo, sameRealLo⟩ := hofRat I.lo
  obtain ⟨sameFiniteHi, sameRealHi⟩ := hofRat I.hi
  have finiteLo := sameFiniteLo ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hlo
  have finiteHi := sameFiniteHi ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hhi
  have realLo := sameRealLo ▸ Model.Algebraic.toReal_of_toRat?_eq_some hlo
  have realHi := sameRealHi ▸ Model.Algebraic.toReal_of_toRat?_eq_some hhi
  rw [encoded base inputEncoded, encoded exponent powerEncoded, encoded seed seedEncoded] at hbounds
  refine ⟨sameFiniteLo.trans finiteLo, sameRealLo.trans ?_⟩
  exact model_endpoint_rounding hformat hbounds.1 hbounds.2 finiteLo finiteHi
    (realLo.trans realHi.symm)

/-- A power tangent that the checked native arithmetic of a host format recovers is finite and is
the tangent `x ^ y * (dy * log x + y * (dx / x))` at the rationals of its base `x`, exponent `y` and
directions `dx` and `dy` rounded once in that format, when the host's conversion of a rational has
the model's real value and finiteness. -/
theorem hostFloat_enclosedPowJVP {α : Type} [NativeFormat α] [HostFloat α] [BEq α] [LT α]
    [DecidableLT α] [Add α] [Sub α] [Mul α] [Div α] [NatCast α] [Neg α]
    (hformat : (HostFloat.format α).isIEEE = true)
    (hofRat : ∀ q : ℚ, Model.isFinite (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.isFinite (Model.ofRat (HostFloat.format α) q) ∧
      Model.toReal (HostFloat.toModel (HostFloat.ofRat q : α)) =
        Model.toReal (Model.ofRat (HostFloat.format α) q))
    (base exponent baseDirection exponentDirection : α) {result : α}
    (accepted : enclosedPowJVP? (ops := QuotientArithmetic.native) base exponent baseDirection
      exponentDirection = some result) :
    Model.isFinite (HostFloat.toModel result) = true ∧ Model.toReal (HostFloat.toModel result) =
      Model.roundAt (HostFloat.format α)
        (((Model.toRat? (HostFloat.toModel base)).getD 0 : ℝ) ^
            ((Model.toRat? (HostFloat.toModel exponent)).getD 0 : ℝ) *
          (((Model.toRat? (HostFloat.toModel exponentDirection)).getD 0 : ℝ) *
              Real.log ((Model.toRat? (HostFloat.toModel base)).getD 0 : ℝ) +
            ((Model.toRat? (HostFloat.toModel exponent)).getD 0 : ℝ) *
              (((Model.toRat? (HostFloat.toModel baseDirection)).getD 0 : ℝ) /
                ((Model.toRat? (HostFloat.toModel base)).getD 0 : ℝ)))) := by
  obtain ⟨input, power, inputDirection, powerDirection, bounds, inputEncoded, powerEncoded,
    inputDirectionEncoded, powerDirectionEncoded, positive, contained, lowerDecoded, upper,
    shared, upperDecoded, resultEncoded, upperEncoded⟩ :=
    Numeric.enclosedPowJVP?_eq_some (ops := QuotientArithmetic.native) base exponent
      baseDirection exponentDirection accepted
  cases input with | scalar baseQ => ?_
  cases power with | scalar exponentQ => ?_
  cases inputDirection with | scalar baseDirectionQ => ?_
  cases powerDirection with | scalar exponentDirectionQ => ?_
  cases bounds with | scalar I => ?_
  cases shared with | scalar s => ?_
  have encoded (v : α) {q : ℚ}
      (h : (Model.toRat? (HostFloat.toModel v)).map Coefficients.scalar = some (.scalar q)) :
      q = (Model.toRat? (HostFloat.toModel v)).getD 0 := by
    obtain ⟨r, hr, hrs⟩ := Option.map_eq_some_iff.mp h
    cases Coefficients.scalar.inj hrs
    simp [hr]
  have hbounds : (I.lo : ℝ) ≤ (baseQ : ℝ) ^ (exponentQ : ℝ) * ((exponentDirectionQ : ℝ) *
        Real.log baseQ + (exponentQ : ℝ) * ((baseDirectionQ : ℝ) / baseQ)) ∧
      (baseQ : ℝ) ^ (exponentQ : ℝ) * ((exponentDirectionQ : ℝ) * Real.log baseQ +
        (exponentQ : ℝ) * ((baseDirectionQ : ℝ) / baseQ)) ≤ (I.hi : ℝ) := by
    have meaning := Numeric.idealPowJVP_scalar baseQ exponentQ baseDirectionQ exponentDirectionQ
      positive
    change Numeric.CoefficientTree.Related _ _ (Numeric.idealPowJVP _ _ _ _) at contained
    cases ideal : Numeric.idealPowJVP (.scalar baseQ) (.scalar exponentQ) (.scalar baseDirectionQ)
        (.scalar exponentDirectionQ) with
    | scalar reference =>
      rw [ideal] at contained meaning
      have bounded := (FloatLib.Numerics.Interval.containsReal_some_iff I reference).mp contained
      simpa only [← meaning, Numeric.CoefficientTree.primal] using bounded
  change some (HostFloat.ofRat I.lo) = some result at lowerDecoded
  change some (HostFloat.ofRat I.hi) = some upper at upperDecoded
  cases Option.some.inj lowerDecoded
  cases Option.some.inj upperDecoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.lo : α))).map
    Coefficients.scalar = some (.scalar s) at resultEncoded
  change (Model.toRat? (HostFloat.toModel (HostFloat.ofRat I.hi : α))).map
    Coefficients.scalar = some (.scalar s) at upperEncoded
  obtain ⟨lo, hlo, hlos⟩ := Option.map_eq_some_iff.mp resultEncoded
  obtain ⟨hi, hhi, hhis⟩ := Option.map_eq_some_iff.mp upperEncoded
  cases Coefficients.scalar.inj hlos
  cases Coefficients.scalar.inj hhis
  obtain ⟨sameFiniteLo, sameRealLo⟩ := hofRat I.lo
  obtain ⟨sameFiniteHi, sameRealHi⟩ := hofRat I.hi
  have finiteLo := sameFiniteLo ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hlo
  have finiteHi := sameFiniteHi ▸ Model.Algebraic.isFinite_of_toRat?_eq_some hhi
  have realLo := sameRealLo ▸ Model.Algebraic.toReal_of_toRat?_eq_some hlo
  have realHi := sameRealHi ▸ Model.Algebraic.toReal_of_toRat?_eq_some hhi
  rw [encoded base inputEncoded, encoded exponent powerEncoded,
    encoded baseDirection inputDirectionEncoded,
    encoded exponentDirection powerDirectionEncoded] at hbounds
  refine ⟨sameFiniteLo.trans finiteLo, sameRealLo.trans ?_⟩
  exact model_endpoint_rounding hformat hbounds.1 hbounds.2 finiteLo finiteHi
    (realLo.trans realHi.symm)

/-- The host's conversion of a rational to `Float32` has the finiteness and real value of the
binary32 model's. -/
theorem float32_hostOfRat (q : ℚ) :
    Model.isFinite (HostFloat.toModel (HostFloat.ofRat q : Float32)) =
        Model.isFinite (Model.ofRat (HostFloat.format Float32) q) ∧
      Model.toReal (HostFloat.toModel (HostFloat.ofRat q : Float32)) =
        Model.toReal (Model.ofRat (HostFloat.format Float32) q) := by
  have h := ofFloat32_hostOfRat q
  unfold isFinite toReal at h
  rw [ExecFloat.Binary.toModel_ofRat] at h
  exact h

/-- A slope that native `Float32` arithmetic recovers imports as a finite binary32 value, the
slope at the imports of its input and seed rounded once. -/
theorem ofFloat32_enclosedSlope (x : Float32) (seed : Option Float32) (isTanh : Bool)
    {result : Float32} (accepted : enclosedSlope? x seed isTanh = some result) :
    isFinite (ofFloat32 result : Binary32) = true ∧ toReal (ofFloat32 result : Binary32) =
      Model.roundAt FloatFormat.binary32
        (idealSlope (.scalar ((Model.toRat? (HostFloat.toModel x)).getD 0))
          (.scalar (match (generalizing := false) seed with
            | none => 1
            | some upstream => (Model.toRat? (HostFloat.toModel upstream)).getD 0))
          isTanh).primal := by
  obtain ⟨finite, rounded⟩ :=
    hostFloat_enclosedSlope (by decide) float32_hostOfRat x seed isTanh accepted
  refine ⟨finite, ?_⟩
  -- The two statements elaborate their own matchers on the seed, which agree at each constructor.
  cases seed <;> exact rounded

/-- The tail `exp (-|x|)`, or `exp (-2 * |x|)` for tanh, of the slope that `enclosedSlope?`
rounds at a native input. -/
local macro "slopeTail " input:term:max isTanh:term:max : term =>
  `(Real.exp (-(if $isTanh then (2 : ℝ) else 1) * |toReal (ofFloat32 $input : Binary32)|))

/-- The seed (`1` without one) times the tail. -/
local macro "slopeNumerator " input:term:max seed:term:max isTanh:term:max : term =>
  `((match (generalizing := false) $seed:term with
    | none => 1
    | some upstream => toReal (ofFloat32 upstream : Binary32)) * slopeTail $input $isTanh)

/-- The exact slope at the imports, in the arithmetic `enclosedSlope?` rounds. -/
local macro "slopeReference " input:term:max seed:term:max isTanh:term:max : term =>
  `((if $isTanh then
      (slopeNumerator $input $seed $isTanh + slopeNumerator $input $seed $isTanh) +
        (slopeNumerator $input $seed $isTanh + slopeNumerator $input $seed $isTanh)
    else slopeNumerator $input $seed $isTanh) /
    ((1 + slopeTail $input $isTanh) * (1 + slopeTail $input $isTanh)))

/-- A slope that native `Float32` arithmetic recovers imports within half a unit in the last place
of the exact slope at the import `x` of its input and `g` of its seed (`1` without one):
`g * e / (1 + e) ^ 2` with `e = exp (-|x|)`, or for tanh `4 * g * e / (1 + e) ^ 2` with
`e = exp (-2 * |x|)`. -/
@[roundoff_rule] theorem abs_enclosedSlope_ofFloat32_sub_le (input : Float32)
    (seed : Option Float32) (isTanh : Bool) (found : (enclosedSlope? input seed isTanh).isSome) :
    |toReal (ofFloat32 ((enclosedSlope? input seed isTanh).get found) : Binary32) -
        slopeReference input seed isTanh| ≤
      Model.halfUlpAt FloatFormat.binary32 (slopeReference input seed isTanh) := by
  have rounded := (ofFloat32_enclosedSlope input seed isTanh (Option.eq_some_of_isSome found)).2
  rw [Numeric.idealSlope_scalar] at rounded
  have observed : toReal (ofFloat32 ((enclosedSlope? input seed isTanh).get found) : Binary32) =
      Model.roundAt FloatFormat.binary32 (slopeReference input seed isTanh) := by
    cases seed <;>
      simpa only [cast_toRat_hostToModel_float32, Rat.cast_one] using rounded
  rw [observed]
  exact Model.abs_roundAt_sub_le _ _

/-- A slope that native `Float32` arithmetic recovers imports as a finite value. -/
@[roundoff_rule] theorem isFinite_enclosedSlope_ofFloat32 (input : Float32)
    (seed : Option Float32) (isTanh : Bool) (found : (enclosedSlope? input seed isTanh).isSome) :
    isFinite (ofFloat32 ((enclosedSlope? input seed isTanh).get found) : Binary32) = true :=
  (ofFloat32_enclosedSlope input seed isTanh (Option.eq_some_of_isSome found)).1

-- The slope that the checked path rebuilds over rational coefficients from the half exponential
-- decodes as the host's conversion of its rational.
attribute [roundoff_rule] native_decode_float32

/-- A power slope that native `Float32` arithmetic recovers imports as a finite binary32 value, the
slope `e * (x ^ (e - 1) * g)` at the imports of its base `x`, exponent `e` and seed `g` rounded
once. -/
theorem ofFloat32_enclosedPowerSlope (base exponent seed : Float32) {result : Float32}
    (accepted : enclosedPowerSlope? base exponent seed = some result) :
    isFinite (ofFloat32 result : Binary32) = true ∧ toReal (ofFloat32 result : Binary32) =
      Model.roundAt FloatFormat.binary32 (toReal (ofFloat32 exponent : Binary32) *
        (toReal (ofFloat32 base : Binary32) ^ (toReal (ofFloat32 exponent : Binary32) - 1) *
          toReal (ofFloat32 seed : Binary32))) := by
  obtain ⟨finite, rounded⟩ :=
    hostFloat_enclosedPowerSlope (by decide) float32_hostOfRat base exponent seed accepted
  simp only [cast_toRat_hostToModel_float32] at rounded
  exact ⟨finite, rounded⟩

/-- A power slope that native `Float32` arithmetic recovers imports within half a unit in the last
place of the slope `e * x ^ (e - 1) * g` at the imports of its base `x`, exponent `e` and seed `g`,
the native form of the configured `abs_enclosedPowerSlope_sub_le`. -/
@[roundoff_rule] theorem abs_enclosedPowerSlope_ofFloat32_sub_le (base exponent seed : Float32)
    (found : (enclosedPowerSlope? base exponent seed).isSome) :
    |toReal (ofFloat32 ((enclosedPowerSlope? base exponent seed).get found) : Binary32) -
        toReal (ofFloat32 exponent : Binary32) * toReal (ofFloat32 base : Binary32) ^
          (toReal (ofFloat32 exponent : Binary32) - 1) * toReal (ofFloat32 seed : Binary32)| ≤
      Model.halfUlpAt FloatFormat.binary32 (toReal (ofFloat32 exponent : Binary32) *
        toReal (ofFloat32 base : Binary32) ^ (toReal (ofFloat32 exponent : Binary32) - 1) *
        toReal (ofFloat32 seed : Binary32)) := by
  rw [(ofFloat32_enclosedPowerSlope base exponent seed (Option.eq_some_of_isSome found)).2,
    ← mul_assoc]
  exact Model.abs_roundAt_sub_le _ _

/-- A power slope that native `Float32` arithmetic recovers imports as a finite value. -/
@[roundoff_rule] theorem isFinite_enclosedPowerSlope_ofFloat32 (base exponent seed : Float32)
    (found : (enclosedPowerSlope? base exponent seed).isSome) :
    isFinite (ofFloat32 ((enclosedPowerSlope? base exponent seed).get found) : Binary32) = true :=
  (ofFloat32_enclosedPowerSlope base exponent seed (Option.eq_some_of_isSome found)).1

/-- The tangent `x ^ y * (dy * log x + y * (dx / x))` at the imports of a native base `x`,
exponent `y` and directions `dx` and `dy`. -/
local macro "powTangentReference " base:term:max exponent:term:max baseDirection:term:max
    exponentDirection:term:max : term =>
  `(toReal (ofFloat32 $base : Binary32) ^ toReal (ofFloat32 $exponent : Binary32) *
    (toReal (ofFloat32 $exponentDirection : Binary32) *
        Real.log (toReal (ofFloat32 $base : Binary32)) +
      toReal (ofFloat32 $exponent : Binary32) *
        (toReal (ofFloat32 $baseDirection : Binary32) / toReal (ofFloat32 $base : Binary32))))

/-- A power tangent that native `Float32` arithmetic recovers imports as a finite binary32 value,
the tangent `x ^ y * (dy * log x + y * (dx / x))` at the imports of its base `x`, exponent `y` and
directions `dx` and `dy` rounded once. -/
theorem ofFloat32_enclosedPowJVP (base exponent baseDirection exponentDirection : Float32)
    {result : Float32}
    (accepted : enclosedPowJVP? base exponent baseDirection exponentDirection = some result) :
    isFinite (ofFloat32 result : Binary32) = true ∧ toReal (ofFloat32 result : Binary32) =
      Model.roundAt FloatFormat.binary32
        (powTangentReference base exponent baseDirection exponentDirection) := by
  obtain ⟨finite, rounded⟩ := hostFloat_enclosedPowJVP (by decide) float32_hostOfRat base
    exponent baseDirection exponentDirection accepted
  simp only [cast_toRat_hostToModel_float32] at rounded
  exact ⟨finite, rounded⟩

/-- A power tangent that native `Float32` arithmetic recovers imports within half a unit in the
last place of the tangent `x ^ y * (dy * log x + y * (dx / x))` at the imports of its base `x`,
exponent `y` and directions `dx` and `dy`, the native form of the configured
`abs_enclosedPowJVP_sub_le`. -/
@[roundoff_rule] theorem abs_enclosedPowJVP_ofFloat32_sub_le
    (base exponent baseDirection exponentDirection : Float32)
    (found : (enclosedPowJVP? base exponent baseDirection exponentDirection).isSome) :
    |toReal (ofFloat32 ((enclosedPowJVP? base exponent baseDirection exponentDirection).get
          found) : Binary32) -
        powTangentReference base exponent baseDirection exponentDirection| ≤
      Model.halfUlpAt FloatFormat.binary32
        (powTangentReference base exponent baseDirection exponentDirection) := by
  rw [(ofFloat32_enclosedPowJVP base exponent baseDirection exponentDirection
    (Option.eq_some_of_isSome found)).2]
  exact Model.abs_roundAt_sub_le _ _

/-- A power tangent that native `Float32` arithmetic recovers imports as a finite value. -/
@[roundoff_rule] theorem isFinite_enclosedPowJVP_ofFloat32
    (base exponent baseDirection exponentDirection : Float32)
    (found : (enclosedPowJVP? base exponent baseDirection exponentDirection).isSome) :
    isFinite (ofFloat32 ((enclosedPowJVP? base exponent baseDirection exponentDirection).get
      found) : Binary32) = true :=
  (ofFloat32_enclosedPowJVP base exponent baseDirection exponentDirection
    (Option.eq_some_of_isSome found)).1

end TorchLean.Roundoff

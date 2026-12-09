/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Complex.Roundoff
public import TorchLean.NN.Op.ComplexRound
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Complex functions for `roundoff`

In an IEEE format, each part of FloatLib's correctly rounded complex functions at a finite argument
`z` is the part of the exact result rounded once to nearest even, and that exact result is the
principal expression `ComplexFn.eval f` off the branch cut (`ConfiguredBinary.complexApply_eq_round`
and `ConfiguredBinary.complexExact_value`). The analysis bounds a scalar operation through bounds on
its operands, so each part is read as a scalar operation of the two parts of the argument
(`complexRe f re im`, `complexIm f re im`; `complex_part_rules` states this for each function
`ExecComplex.exp` to `ExecComplex.atanh`). The rules bound these operations at the complex number
of a configured pair (`ConfiguredBinary.toExecComplex`) whose scalars are exact finite values `a`
and `b`, where `⟨a, b⟩` satisfies `ComplexFn.Regular` and lies off the cut (`ComplexFn.OffCut`):
there a finite part is within half an ulp of the part of `f.eval ⟨a, b⟩` and has the mixed error of
one rounding. A part that overflows is infinite, so each rule takes the
finiteness of its part, which the analysis keeps as a condition.

The parts of the complex number of a configured pair are the pair's scalars
(`toReal_toExecComplex_re`). With FloatLib's rules of the complex arithmetic
(`FloatLib.Floats.Formats.BinaryInterchange.Complex.Roundoff`), the analysis then bounds the parts
of `ComplexFunctions.apply f` of a pair and of the closed forms of the derivatives
(`ConfiguredBinary.complexDeriv`) whose functions are applied to the argument, such as `1 / (1 + z)`
or `1 + tan z * tan z`. The error of a function applied to a rounded value depends on how the
function varies near that value. The derivatives of `asin`, `acos`, `asinh` and `acosh` apply the
reciprocal square root to computed values such as `1 - z * z`, and its rules take parts with errors
`e₁` and `e₂` whose sum is less than the modulus of `w = ⟨a, b⟩`: there FloatLib's exact reciprocal
square root moves by at most `(e₁ + e₂) / (√‖w‖ √(‖w‖ - (e₁ + e₂)) √((‖w‖ + a) / 2))`
(`norm_rsqrtExact_sub_le`), and each finite part rounds the moved value once.

The power `ExecComplex.pow z w` is read the same way, as `complexPowRe` and `complexPowIm` of the
parts of its base and exponent. FloatLib proves that its parts round the exact power once where
`ExecComplex.powCertified` accepts the result (`ExecComplex.pow_eq`), so its rules take that
certificate as a premise, at a base other than zero and off the cut of the logarithm, where
FloatLib's exact power is Mathlib's `z ^ w` (`powExact_value`). Both derivatives of the power
are read from the configured `ComplexFunctions.powDeriv`: in its exponent, `z ^ w log z`, and in
its base, `w z ^ (w - 1)`, which applies the power to the computed exponent `w - 1`. Off zero the
power moves by at most `‖z ^ w‖ (exp (‖w' - w‖ ‖log z‖) - 1)` when its exponent moves from `w` to
`w'` (`norm_cpow_sub_cpow_le`), so the rules of the power at exponent parts with errors `e₁` and
`e₂` add that variation at `‖w' - w‖ ≤ e₁ + e₂` to one rounding.
-/

public section

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics

namespace ComplexFn

/-- The points that FloatLib's proof of rounding once leaves out, as `ComplexRegular` states them
at the complex number of an argument: `0` for `expm1`, `log` and `rsqrt`, `0` and `-1` for
`log1p`, `±1` for `atanh` and `±i` for `atan`. -/
abbrev Regular (f : ComplexFn) (w : ℂ) : Prop :=
  match f with
  | .expm1 | .log | .rsqrt => w ≠ 0
  | .log1p => w ≠ 0 ∧ 1 + w ≠ 0
  | .atanh => w ≠ 1 ∧ w ≠ -1
  | .atan => w ≠ Complex.I ∧ w ≠ -Complex.I
  | _ => True

/-- `w` is off the branch cut of `f`, where `ComplexPrincipal` holds whatever the sign bits of the
argument: off `(-∞, 0]` for `sqrt`, `rsqrt` and `log`, off `(-∞, -1]` for `log1p`, off
`{x : 1 < |x|}` for `atanh`, `asin` and `acos`, off `{i y : 1 < |y|}` for `atan` and `asinh`, and
off `(-∞, 1)` for `acosh`. -/
abbrev OffCut (f : ComplexFn) (w : ℂ) : Prop :=
  match f with
  | .sqrt | .rsqrt | .log => w.arg ≠ Real.pi
  | .log1p => (1 + w).arg ≠ Real.pi
  | .atanh | .asin | .acos => ¬(w.im = 0 ∧ 1 < |w.re|)
  | .atan | .asinh => ¬(w.re = 0 ∧ 1 < |w.im|)
  | .acosh => ¬(w.im = 0 ∧ w.re < 1)
  | _ => True

end ComplexFn

namespace Roundoff

variable {format : FloatFormat}

/-- The real part of FloatLib's function `f` at the complex number of parts `re` and `im`, as a
scalar operation of those parts. -/
@[expose] def complexRe (f : ComplexFn) (re im : Model format) : Model format :=
  (ConfiguredBinary.complexApply f ⟨re, im⟩).re

/-- The imaginary part of FloatLib's function `f` at the complex number of parts `re` and `im`, as
a scalar operation of those parts. -/
@[expose] def complexIm (f : ComplexFn) (re im : Model format) : Model format :=
  (ConfiguredBinary.complexApply f ⟨re, im⟩).im

/-- In an IEEE format, a finite rounding to nearest of `x` denotes the grid rounding of `x`: out of
range it would be an infinity. -/
theorem toReal_roundReal_of_isFinite (hformat : format.isIEEE = true) {x : ℝ} {zeroSign : Bool}
    (h : Model.isFinite (Model.roundReal format .nearest x zeroSign) = true) :
    Model.toReal (Model.roundReal format .nearest x zeroSign) = Model.roundAt format x := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp [Model.roundAt_zero]
  have hround := Model.roundReal_roundsTo (fmt := format) .nearest hx zeroSign
  by_cases hrange : |Model.roundAt format x .nearest| ≤ Model.toReal (Model.posMaxFinite format)
  · exact (hround.finite hrange).2
  · rw [hround.overflow (not_le.mp hrange)] at h
    simp [Model.directedOverflow, Model.IEEERoundingMode.overflowRoundsMagnitudeUp,
      Model.isFinite_nativeOverflow hformat] at h

/-- In an IEEE format, at finite parts `re` and `im` regular for `f`, each finite part of `f`
rounds the part of FloatLib's exact result once. -/
theorem complexParts_eq_roundAt_exact (hformat : format.isIEEE = true) (f : ComplexFn)
    {re im : Model format} (hreF : Model.isFinite re = true) (himF : Model.isFinite im = true)
    (hreg : ConfiguredBinary.ComplexRegular f ⟨re, im⟩) :
    (Model.isFinite (complexRe f re im) = true → Model.toReal (complexRe f re im) =
      Model.roundAt format (ConfiguredBinary.complexExact f ⟨re, im⟩).value.re) ∧
    (Model.isFinite (complexIm f re im) = true → Model.toReal (complexIm f re im) =
      Model.roundAt format (ConfiguredBinary.complexExact f ⟨re, im⟩).value.im) := by
  have hz : ExecComplex.isFinite (⟨re, im⟩ : ExecComplex format) = true := by
    simp [ExecComplex.isFinite, hreF, himF]
  unfold complexRe complexIm
  rw [ConfiguredBinary.complexApply_eq_round hformat hz hreg]
  exact ⟨toReal_roundReal_of_isFinite hformat, toReal_roundReal_of_isFinite hformat⟩

/-- In an IEEE format, at finite parts `re` and `im` of values `a` and `b`, regular and off the cut
of `f`, each finite part of `f` rounds the part of `f.eval ⟨a, b⟩` once. -/
theorem complexParts_eq_roundAt (hformat : format.isIEEE = true) (f : ComplexFn)
    {re im : Model format} {a b : ℝ} (ha : Model.toReal re = a) (hb : Model.toReal im = b)
    (hreF : Model.isFinite re = true) (himF : Model.isFinite im = true)
    (hreg : f.Regular ⟨a, b⟩) (hcut : f.OffCut ⟨a, b⟩) :
    (Model.isFinite (complexRe f re im) = true →
      Model.toReal (complexRe f re im) = Model.roundAt format (f.eval ⟨a, b⟩).re) ∧
    (Model.isFinite (complexIm f re im) = true →
      Model.toReal (complexIm f re im) = Model.roundAt format (f.eval ⟨a, b⟩).im) := by
  have hw : ExecComplex.toComplex (⟨re, im⟩ : ExecComplex format) = ⟨a, b⟩ := by
    rw [ExecComplex.toComplex, ha, hb]
  have hz : ExecComplex.isFinite (⟨re, im⟩ : ExecComplex format) = true := by
    simp [ExecComplex.isFinite, hreF, himF]
  have hreg' : ConfiguredBinary.ComplexRegular f ⟨re, im⟩ := by
    rw [← hw] at hreg
    cases f <;> exact hreg
  have hprin : ConfiguredBinary.ComplexPrincipal f ⟨re, im⟩ := by
    rw [← hw] at hcut
    cases f <;> first | trivial | exact Or.inr hcut
  rw [← hw, ← ConfiguredBinary.complexExact_value hformat hz hreg' hprin]
  exact complexParts_eq_roundAt_exact hformat f hreF himF hreg'

open Lean in
/-- `complex_part_rules f` reads the two parts of `ExecComplex.f`, FloatLib's function for the
constructor `ComplexFn.f`, as `complexRe` and `complexIm` of the parts of its argument. -/
local macro "complex_part_rules " f:ident : command => do
  let function := mkIdent (`FloatLib.Floats.Formats.BinaryInterchange.ExecComplex ++ f.getId)
  let constructor := mkIdent (`TorchLean.ComplexFn ++ f.getId)
  let named (pattern : String) := mkIdent (.mkSimple (pattern.replace "F" f.getId.toString))
  `(/-- The real part of this function is `complexRe` of the parts of its argument. -/
    @[roundoff_rule] theorem $(named "toReal_F_re") {format : FloatFormat}
        (z : ExecComplex format) :
        Model.toReal ($function z).re = Model.toReal (complexRe $constructor z.re z.im) := rfl
    /-- The imaginary part of this function is `complexIm` of the parts of its argument. -/
    @[roundoff_rule] theorem $(named "toReal_F_im") {format : FloatFormat}
        (z : ExecComplex format) :
        Model.toReal ($function z).im = Model.toReal (complexIm $constructor z.re z.im) := rfl)

complex_part_rules exp
complex_part_rules expm1
complex_part_rules log
complex_part_rules log1p
complex_part_rules sqrt
complex_part_rules rsqrt
complex_part_rules sin
complex_part_rules cos
complex_part_rules tan
complex_part_rules sinh
complex_part_rules cosh
complex_part_rules tanh
complex_part_rules asin
complex_part_rules acos
complex_part_rules atan
complex_part_rules asinh
complex_part_rules acosh
complex_part_rules atanh

/-- The real part of FloatLib's power at the complex numbers of parts `re`, `im` and `c`, `d`, as
a scalar operation of those parts. -/
@[expose] def complexPowRe (re im c d : Model format) : Model format :=
  (ExecComplex.pow ⟨re, im⟩ ⟨c, d⟩).re

/-- The imaginary part of FloatLib's power at the complex numbers of parts `re`, `im` and `c`,
`d`, as a scalar operation of those parts. -/
@[expose] def complexPowIm (re im c d : Model format) : Model format :=
  (ExecComplex.pow ⟨re, im⟩ ⟨c, d⟩).im

/-- The real part of FloatLib's power is `complexPowRe` of the parts of its base and exponent. -/
@[roundoff_rule] theorem toReal_pow_re (z w : ExecComplex format) :
    Model.toReal (ExecComplex.pow z w).re = Model.toReal (complexPowRe z.re z.im w.re w.im) :=
  rfl

/-- The imaginary part of FloatLib's power is `complexPowIm` of the parts of its base and
exponent. -/
@[roundoff_rule] theorem toReal_pow_im (z w : ExecComplex format) :
    Model.toReal (ExecComplex.pow z w).im = Model.toReal (complexPowIm z.re z.im w.re w.im) :=
  rfl

/-- Off the cut of the logarithm, FloatLib's exact power at a finite base and a finite exponent is
Mathlib's `z ^ w`, whatever the sign bit of the imaginary part of the base. -/
theorem powExact_value {z w : ExecComplex format} (hz : ExecComplex.isFinite z = true)
    (hw : ExecComplex.isFinite w = true) (hcut : (ExecComplex.toComplex z).arg ≠ Real.pi) :
    (ExecComplex.powExact z w).value = ExecComplex.toComplex z ^ ExecComplex.toComplex w := by
  unfold ExecComplex.powExact
  split
  · simp only [ExecComplex.Exact.conj]
    rw [ExecComplex.toComplex_conj z hz, ExecComplex.toComplex_conj w hw,
      Complex.conj_cpow _ _ hcut]
    simp
  · rfl

/-- In an IEEE format, at finite parts of values `a`, `b` and `c`, `d`, of a base other than zero
and off the cut, each finite part of a power that FloatLib certifies rounds the part of
`⟨a, b⟩ ^ ⟨c, d⟩` once. -/
theorem complexPowParts_eq_roundAt (hformat : format.isIEEE = true)
    {re im re' im' : Model format} {a b c d : ℝ} (ha : Model.toReal re = a)
    (hb : Model.toReal im = b) (hc : Model.toReal re' = c) (hd : Model.toReal im' = d)
    (hreF : Model.isFinite re = true) (himF : Model.isFinite im = true)
    (hreF' : Model.isFinite re' = true) (himF' : Model.isFinite im' = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified ⟨re, im⟩ ⟨re', im'⟩ = true) :
    (Model.isFinite (complexPowRe re im re' im') = true →
      Model.toReal (complexPowRe re im re' im') =
        Model.roundAt format ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re) ∧
    (Model.isFinite (complexPowIm re im re' im') = true →
      Model.toReal (complexPowIm re im re' im') =
        Model.roundAt format ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im) := by
  have hz : ExecComplex.toComplex (⟨re, im⟩ : ExecComplex format) = ⟨a, b⟩ := by
    rw [ExecComplex.toComplex, ha, hb]
  have hw : ExecComplex.toComplex (⟨re', im'⟩ : ExecComplex format) = ⟨c, d⟩ := by
    rw [ExecComplex.toComplex, hc, hd]
  have hzF : ExecComplex.isFinite (⟨re, im⟩ : ExecComplex format) = true := by
    simp [ExecComplex.isFinite, hreF, himF]
  have hwF : ExecComplex.isFinite (⟨re', im'⟩ : ExecComplex format) = true := by
    simp [ExecComplex.isFinite, hreF', himF']
  unfold complexPowRe complexPowIm
  rw [ExecComplex.pow_eq hformat hzF hwF (by rw [hz]; exact hne) (h := hcertified)]
  simp only [ExecComplex.Exact.round]
  rw [powExact_value hzF hwF (by rw [hz]; exact hcut), hz, hw]
  exact ⟨toReal_roundReal_of_isFinite hformat, toReal_roundReal_of_isFinite hformat⟩

section Parts

variable {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

open ExecFloat.Binary (toReal isFinite)
open ConfiguredBinary (toExecComplex)

/-- The real part of the complex number of a pair of scalars is the first scalar. -/
@[roundoff_rule] theorem toReal_toExecComplex_re (p : Value × Value) :
    Model.toReal (ConfiguredBinary.toExecComplex p).re = toReal p.1 := rfl

/-- The imaginary part of the complex number of a pair of scalars is the second scalar. -/
@[roundoff_rule] theorem toReal_toExecComplex_im (p : Value × Value) :
    Model.toReal (ConfiguredBinary.toExecComplex p).im = toReal p.2 := rfl

/-- The real part of the complex number of a pair is finite when the first scalar is. -/
@[roundoff_rule] theorem isFinite_toExecComplex_re (p : Value × Value)
    (h : isFinite p.1 = true) : Model.isFinite (ConfiguredBinary.toExecComplex p).re = true := h

/-- The imaginary part of the complex number of a pair is finite when the second scalar is. -/
@[roundoff_rule] theorem isFinite_toExecComplex_im (p : Value × Value)
    (h : isFinite p.2 = true) : Model.isFinite (ConfiguredBinary.toExecComplex p).im = true := h

/-- A finite real part of `f` at the complex number of a pair of exact finite scalars of values
`a` and `b`, regular and off the cut, is within half an ulp of the real part of `f.eval ⟨a, b⟩`. -/
@[roundoff_rule] theorem abs_toReal_complexRe_sub_le (hformat : format.isIEEE = true)
    (f : ComplexFn) {p : Value × Value} {a b : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hreg : f.Regular ⟨a, b⟩) (hcut : f.OffCut ⟨a, b⟩)
    (hfinite : Model.isFinite (complexRe f (ConfiguredBinary.toExecComplex p).re
      (ConfiguredBinary.toExecComplex p).im) = true) :
    |Model.toReal (complexRe f (ConfiguredBinary.toExecComplex p).re
        (ConfiguredBinary.toExecComplex p).im) - (f.eval ⟨a, b⟩).re| ≤
      Model.halfUlpAt format (f.eval ⟨a, b⟩).re := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  rw [(complexParts_eq_roundAt hformat f (re := (ConfiguredBinary.toExecComplex p).re)
    (im := (ConfiguredBinary.toExecComplex p).im) ha hb hreF himF hreg hcut).1 hfinite]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite imaginary part of `f` at the complex number of a pair of exact finite scalars of
values `a` and `b`, regular and off the cut, is within half an ulp of the imaginary part of
`f.eval ⟨a, b⟩`. -/
@[roundoff_rule] theorem abs_toReal_complexIm_sub_le (hformat : format.isIEEE = true)
    (f : ComplexFn) {p : Value × Value} {a b : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hreg : f.Regular ⟨a, b⟩) (hcut : f.OffCut ⟨a, b⟩)
    (hfinite : Model.isFinite (complexIm f (ConfiguredBinary.toExecComplex p).re
      (ConfiguredBinary.toExecComplex p).im) = true) :
    |Model.toReal (complexIm f (ConfiguredBinary.toExecComplex p).re
        (ConfiguredBinary.toExecComplex p).im) - (f.eval ⟨a, b⟩).im| ≤
      Model.halfUlpAt format (f.eval ⟨a, b⟩).im := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  rw [(complexParts_eq_roundAt hformat f (re := (ConfiguredBinary.toExecComplex p).re)
    (im := (ConfiguredBinary.toExecComplex p).im) ha hb hreF himF hreg hcut).2 hfinite]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite real part of `f` at the complex number of a pair of exact finite scalars of values
`a` and `b`, regular and off the cut, has the mixed error of one rounding of the real part of
`f.eval ⟨a, b⟩`. -/
@[roundoff_rule] theorem mixedError_toReal_complexRe (hformat : format.isIEEE = true)
    (f : ComplexFn) {p : Value × Value} {a b : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hreg : f.Regular ⟨a, b⟩) (hcut : f.OffCut ⟨a, b⟩)
    (hfinite : Model.isFinite (complexRe f (ConfiguredBinary.toExecComplex p).re
      (ConfiguredBinary.toExecComplex p).im) = true) :
    MixedError (Model.toReal (complexRe f (ConfiguredBinary.toExecComplex p).re
        (ConfiguredBinary.toExecComplex p).im)) (f.eval ⟨a, b⟩).re
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  Model.mixedError_toReal_of_eq_roundAt <| (complexParts_eq_roundAt hformat f
    (mixedError_zero_zero_iff.mp hre) (mixedError_zero_zero_iff.mp him) hreF himF hreg
    hcut).1 hfinite

/-- A finite imaginary part of `f` at the complex number of a pair of exact finite scalars of
values `a` and `b`, regular and off the cut, has the mixed error of one rounding of the imaginary
part of `f.eval ⟨a, b⟩`. -/
@[roundoff_rule] theorem mixedError_toReal_complexIm (hformat : format.isIEEE = true)
    (f : ComplexFn) {p : Value × Value} {a b : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hreg : f.Regular ⟨a, b⟩) (hcut : f.OffCut ⟨a, b⟩)
    (hfinite : Model.isFinite (complexIm f (ConfiguredBinary.toExecComplex p).re
      (ConfiguredBinary.toExecComplex p).im) = true) :
    MixedError (Model.toReal (complexIm f (ConfiguredBinary.toExecComplex p).re
        (ConfiguredBinary.toExecComplex p).im)) (f.eval ⟨a, b⟩).im
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  Model.mixedError_toReal_of_eq_roundAt <| (complexParts_eq_roundAt hformat f
    (mixedError_zero_zero_iff.mp hre) (mixedError_zero_zero_iff.mp him) hreF himF hreg
    hcut).2 hfinite

/-- The real part of the derivative of the power in its exponent is that of FloatLib's closed form
`z ^ w log z` at the complex numbers of the pairs. -/
@[roundoff_rule] theorem toReal_powDeriv_exponent_re (z w : Value × Value) :
    toReal (ComplexFunctions.powDeriv z w).2.1 = toReal ((ExecFloat.Binary.ofModel
      (ExecComplex.pow (toExecComplex z) (toExecComplex w) *
        ExecComplex.log (toExecComplex z)).re : Value)) := rfl

/-- The imaginary part of the derivative of the power in its exponent is that of FloatLib's closed
form `z ^ w log z` at the complex numbers of the pairs. -/
@[roundoff_rule] theorem toReal_powDeriv_exponent_im (z w : Value × Value) :
    toReal (ComplexFunctions.powDeriv z w).2.2 = toReal ((ExecFloat.Binary.ofModel
      (ExecComplex.pow (toExecComplex z) (toExecComplex w) *
        ExecComplex.log (toExecComplex z)).im : Value)) := rfl

/-- A finite real part of the power at the complex numbers of two pairs of exact finite scalars of
values `a`, `b` and `c`, `d`, of a base other than zero and off the cut, that FloatLib certifies,
is within half an ulp of the real part of `⟨a, b⟩ ^ ⟨c, d⟩`. -/
@[roundoff_rule] theorem abs_toReal_complexPowRe_sub_le (hformat : format.isIEEE = true)
    {p q : Value × Value} {a b c d : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hre' : |toReal q.1 - c| ≤ 0) (hreF' : isFinite q.1 = true)
    (him' : |toReal q.2 - d| ≤ 0) (himF' : isFinite q.2 = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) (toExecComplex q) = true)
    (hfinite : Model.isFinite (complexPowRe (toExecComplex p).re (toExecComplex p).im
      (toExecComplex q).re (toExecComplex q).im) = true) :
    |Model.toReal (complexPowRe (toExecComplex p).re (toExecComplex p).im (toExecComplex q).re
        (toExecComplex q).im) - ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re| ≤
      Model.halfUlpAt format ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  have hc : toReal q.1 = c := by simpa [sub_eq_zero] using hre'
  have hd : toReal q.2 = d := by simpa [sub_eq_zero] using him'
  rw [(complexPowParts_eq_roundAt hformat (re := (toExecComplex p).re)
    (im := (toExecComplex p).im) (re' := (toExecComplex q).re) (im' := (toExecComplex q).im)
    ha hb hc hd hreF himF hreF' himF' hne hcut hcertified).1 hfinite]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite imaginary part of the power at the complex numbers of two pairs of exact finite
scalars of values `a`, `b` and `c`, `d`, of a base other than zero and off the cut, that FloatLib
certifies, is within half an ulp of the imaginary part of `⟨a, b⟩ ^ ⟨c, d⟩`. -/
@[roundoff_rule] theorem abs_toReal_complexPowIm_sub_le (hformat : format.isIEEE = true)
    {p q : Value × Value} {a b c d : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hre' : |toReal q.1 - c| ≤ 0) (hreF' : isFinite q.1 = true)
    (him' : |toReal q.2 - d| ≤ 0) (himF' : isFinite q.2 = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) (toExecComplex q) = true)
    (hfinite : Model.isFinite (complexPowIm (toExecComplex p).re (toExecComplex p).im
      (toExecComplex q).re (toExecComplex q).im) = true) :
    |Model.toReal (complexPowIm (toExecComplex p).re (toExecComplex p).im (toExecComplex q).re
        (toExecComplex q).im) - ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im| ≤
      Model.halfUlpAt format ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  have hc : toReal q.1 = c := by simpa [sub_eq_zero] using hre'
  have hd : toReal q.2 = d := by simpa [sub_eq_zero] using him'
  rw [(complexPowParts_eq_roundAt hformat (re := (toExecComplex p).re)
    (im := (toExecComplex p).im) (re' := (toExecComplex q).re) (im' := (toExecComplex q).im)
    ha hb hc hd hreF himF hreF' himF' hne hcut hcertified).2 hfinite]
  exact Model.abs_roundAt_sub_le _ _

/-- A finite real part of the power at the complex numbers of two pairs of exact finite scalars of
values `a`, `b` and `c`, `d`, of a base other than zero and off the cut, that FloatLib certifies,
has the mixed error of one rounding of the real part of `⟨a, b⟩ ^ ⟨c, d⟩`. -/
@[roundoff_rule] theorem mixedError_toReal_complexPowRe (hformat : format.isIEEE = true)
    {p q : Value × Value} {a b c d : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hre' : MixedError (toReal q.1) c 0 0) (hreF' : isFinite q.1 = true)
    (him' : MixedError (toReal q.2) d 0 0) (himF' : isFinite q.2 = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) (toExecComplex q) = true)
    (hfinite : Model.isFinite (complexPowRe (toExecComplex p).re (toExecComplex p).im
      (toExecComplex q).re (toExecComplex q).im) = true) :
    MixedError (Model.toReal (complexPowRe (toExecComplex p).re (toExecComplex p).im
        (toExecComplex q).re (toExecComplex q).im)) ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  Model.mixedError_toReal_of_eq_roundAt <| (complexPowParts_eq_roundAt hformat
    (mixedError_zero_zero_iff.mp hre) (mixedError_zero_zero_iff.mp him)
    (mixedError_zero_zero_iff.mp hre') (mixedError_zero_zero_iff.mp him') hreF himF hreF' himF'
    hne hcut hcertified).1 hfinite

/-- A finite imaginary part of the power at the complex numbers of two pairs of exact finite
scalars of values `a`, `b` and `c`, `d`, of a base other than zero and off the cut, that FloatLib
certifies, has the mixed error of one rounding of the imaginary part of `⟨a, b⟩ ^ ⟨c, d⟩`. -/
@[roundoff_rule] theorem mixedError_toReal_complexPowIm (hformat : format.isIEEE = true)
    {p q : Value × Value} {a b c d : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hre' : MixedError (toReal q.1) c 0 0) (hreF' : isFinite q.1 = true)
    (him' : MixedError (toReal q.2) d 0 0) (himF' : isFinite q.2 = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) (toExecComplex q) = true)
    (hfinite : Model.isFinite (complexPowIm (toExecComplex p).re (toExecComplex p).im
      (toExecComplex q).re (toExecComplex q).im) = true) :
    MixedError (Model.toReal (complexPowIm (toExecComplex p).re (toExecComplex p).im
        (toExecComplex q).re (toExecComplex q).im)) ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im
      (Model.unitRoundoffAt format) (Model.underflowErrorAt format) :=
  Model.mixedError_toReal_of_eq_roundAt <| (complexPowParts_eq_roundAt hformat
    (mixedError_zero_zero_iff.mp hre) (mixedError_zero_zero_iff.mp him)
    (mixedError_zero_zero_iff.mp hre') (mixedError_zero_zero_iff.mp him') hreF himF hreF' himF'
    hne hcut hcertified).2 hfinite

end Parts

section Rsqrt

/-- Off `(-∞, 0]` a reciprocal square root `t'` of `w'` with a nonnegative real part is within
`‖w' - w‖ / (√‖w‖ √‖w'‖ √((‖w‖ + re w) / 2))` of the principal one of `w`. -/
theorem norm_sub_inv_cpow_inv_two_le {w w' t' : ℂ} (hw : 0 < ‖w‖ + w.re)
    (ht' : t' ^ 2 * w' = 1) (hre : 0 ≤ t'.re) :
    ‖t' - (w ^ (2⁻¹ : ℂ))⁻¹‖ ≤
      ‖w' - w‖ / (√‖w‖ * √‖w'‖ * √((‖w‖ + w.re) / 2)) := by
  set s := w ^ (2⁻¹ : ℂ) with hs
  have hsq : s ^ 2 = w := Complex.cpow_ofNat_inv_pow w 2
  have hsre : s.re = √((‖w‖ + w.re) / 2) := Complex.cpow_inv_two_re w
  have hsre_pos : 0 < s.re := by rw [hsre]; exact Real.sqrt_pos.mpr (by linarith)
  have hs0 : s ≠ 0 := fun h => by simp [h] at hsre_pos
  have ht0 : t' ≠ 0 := fun h => by simp [h] at ht'
  set s' := t'⁻¹ with hs'
  have hsq' : s' ^ 2 = w' := by
    rw [hs', inv_pow, ← mul_one (t' ^ 2)⁻¹, ← ht', ← mul_assoc, inv_mul_cancel₀ (pow_ne_zero 2 ht0),
      one_mul]
  have hsre' : 0 ≤ s'.re := by
    rw [hs', Complex.inv_re]; exact div_nonneg hre (Complex.normSq_nonneg _)
  have hsum : 0 < (s + s').re := by rw [Complex.add_re]; linarith
  have hsum0 : s + s' ≠ 0 := fun h => by simp [h] at hsum
  have hs'0 : s' ≠ 0 := inv_ne_zero ht0
  have hdiff : t' - s⁻¹ = (w - w') / (s * s' * (s + s')) := by
    rw [← hsq, ← hsq', show t' = s'⁻¹ by rw [hs', inv_inv]]
    field_simp
    ring
  have hnorm : ‖s‖ = √‖w‖ := by
    rw [← hsq, norm_pow, Real.sqrt_sq (norm_nonneg _)]
  have hnorm' : ‖s'‖ = √‖w'‖ := by
    rw [← hsq', norm_pow, Real.sqrt_sq (norm_nonneg _)]
  have hlow : √((‖w‖ + w.re) / 2) ≤ ‖s + s'‖ := by
    rw [← hsre]
    exact (by rw [Complex.add_re]; linarith : s.re ≤ (s + s').re).trans (Complex.re_le_norm _)
  rw [hdiff, norm_div, norm_mul, norm_mul, hnorm, hnorm', norm_sub_rev w w']
  gcongr
  · exact mul_pos (mul_pos (Real.sqrt_pos.mpr (norm_pos_iff.mpr
      (by rw [← hsq]; exact pow_ne_zero 2 hs0))) (by rw [← hnorm']; exact norm_pos_iff.mpr hs'0))
      (by rw [← hsre]; exact hsre_pos)

/-- Off `(-∞, 0]`, the modulus of a complex number exceeds the negative of its real part. -/
theorem norm_add_re_pos {w : ℂ} (hreg : ComplexFn.Regular .rsqrt w)
    (hcut : ComplexFn.OffCut .rsqrt w) : 0 < ‖w‖ + w.re := by
  rcases (Complex.mem_slitPlane_iff_arg.mpr ⟨hcut, hreg⟩ : w ∈ Complex.slitPlane) with h | h
  · linarith [norm_nonneg w]
  · linarith [neg_abs_le w.re, Complex.abs_re_lt_norm.mpr h]

/-- FloatLib's exact reciprocal square root has a nonnegative real part at every argument. -/
theorem rsqrtExact_re_nonneg (z : ExecComplex format) :
    0 ≤ (ExecComplex.rsqrtExact z).value.re := by
  unfold ExecComplex.rsqrtExact ExecComplex.Exact.ofUpperHalf
  split <;> simp only [ExecComplex.Exact.conj, Complex.conj_re] <;> rw [Complex.inv_re] <;>
    exact div_nonneg (by rw [Complex.cpow_inv_two_re]; exact Real.sqrt_nonneg _)
      (Complex.normSq_nonneg _)

/-- In an IEEE format, at finite parts `re` and `im` within `e₁` and `e₂` of `a` and `b`, closer
together than `⟨a, b⟩` is to zero, FloatLib's exact reciprocal square root of `⟨re, im⟩` is within
`(e₁ + e₂) / (√‖w‖ √(‖w‖ - (e₁ + e₂)) √((‖w‖ + a) / 2))` of that of `w = ⟨a, b⟩` off its cut. -/
theorem norm_rsqrtExact_sub_le (hformat : format.isIEEE = true) {re im : Model format}
    {a b e₁ e₂ : ℝ} (hreF : Model.isFinite re = true) (himF : Model.isFinite im = true)
    (hre : |Model.toReal re - a| ≤ e₁) (him : |Model.toReal im - b| ≤ e₂)
    (hreg : ComplexFn.Regular .rsqrt ⟨a, b⟩) (hcut : ComplexFn.OffCut .rsqrt ⟨a, b⟩)
    (hsmall : e₁ + e₂ < ‖(⟨a, b⟩ : ℂ)‖) :
    ExecComplex.toComplex (⟨re, im⟩ : ExecComplex format) ≠ 0 ∧
    ‖(ExecComplex.rsqrtExact (⟨re, im⟩ : ExecComplex format)).value -
        ComplexFn.eval .rsqrt ⟨a, b⟩‖ ≤
      (e₁ + e₂) / (√‖(⟨a, b⟩ : ℂ)‖ * √(‖(⟨a, b⟩ : ℂ)‖ - (e₁ + e₂)) *
        √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)) := by
  set w : ℂ := ⟨a, b⟩
  set w' := ExecComplex.toComplex (⟨re, im⟩ : ExecComplex format)
  have hdist : ‖w' - w‖ ≤ e₁ + e₂ :=
    (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add hre him)
  have hw' : ‖w‖ - (e₁ + e₂) ≤ ‖w'‖ := by
    linarith [norm_sub_norm_le w w', norm_sub_rev w w']
  have hne : w' ≠ 0 := fun h => by rw [h, norm_zero] at hw'; linarith
  have hz : ExecComplex.isFinite (⟨re, im⟩ : ExecComplex format) = true := by
    simp [ExecComplex.isFinite, hreF, himF]
  have hpos := norm_add_re_pos hreg hcut
  have he : 0 ≤ e₁ + e₂ := (norm_nonneg _).trans hdist
  refine ⟨hne, (norm_sub_inv_cpow_inv_two_le hpos
    (ExecComplex.rsqrtExact_value_sq hformat hz hne) (rsqrtExact_re_nonneg _)).trans ?_⟩
  have hw0 : 0 < ‖w‖ := by linarith
  have hlow : 0 < √(‖w‖ - (e₁ + e₂)) := Real.sqrt_pos.mpr (by linarith)
  gcongr

/-- A rounding of `y` within `Δ` of `x` has the mixed error `(u, η + (1 + u) Δ)` against `x`. -/
theorem abs_roundAt_sub_le_of_abs_sub_le {x y Δ : ℝ} (h : |y - x| ≤ Δ) :
    |Model.roundAt format y - x| ≤ Model.unitRoundoffAt format * |x| +
      (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) * Δ) := by
  have hround := (Model.mixedError_roundAt format y).bound
  have hu := (Model.unitRoundoffAt_pos format).le
  have hy : |y| ≤ |x| + Δ := by
    calc |y| = |x + (y - x)| := by ring_nf
      _ ≤ |x| + |y - x| := abs_add_le _ _
      _ ≤ |x| + Δ := by gcongr
  calc |Model.roundAt format y - x| = |(Model.roundAt format y - y) + (y - x)| := by ring_nf
    _ ≤ |Model.roundAt format y - y| + |y - x| := abs_add_le _ _
    _ ≤ (Model.unitRoundoffAt format * |y| + Model.underflowErrorAt format) + Δ := by gcongr
    _ ≤ (Model.unitRoundoffAt format * (|x| + Δ) + Model.underflowErrorAt format) + Δ := by gcongr
    _ = _ := by ring

/-- A finite real part of FloatLib's reciprocal square root at finite parts `re` and `im` within
`e₁` and `e₂` of `a` and `b`, closer together than `w = ⟨a, b⟩` is to zero, with `w` regular and
off the cut, has the error of one rounding of the real part of `rsqrt w` plus `(1 + u)` times the
variation `(e₁ + e₂) / (√‖w‖ √(‖w‖ - (e₁ + e₂)) √((‖w‖ + a) / 2))` of `rsqrt` there. -/
@[roundoff_rule] theorem abs_toReal_complexRe_rsqrt_sub_le (hformat : format.isIEEE = true)
    {re im : Model format} {a b e₁ e₂ : ℝ}
    (hre : |Model.toReal re - a| ≤ e₁) (hreF : Model.isFinite re = true)
    (him : |Model.toReal im - b| ≤ e₂) (himF : Model.isFinite im = true)
    (hreg : ComplexFn.Regular .rsqrt ⟨a, b⟩) (hcut : ComplexFn.OffCut .rsqrt ⟨a, b⟩)
    (hsmall : e₁ + e₂ < ‖(⟨a, b⟩ : ℂ)‖)
    (hfinite : Model.isFinite (complexRe .rsqrt re im) = true) :
    |Model.toReal (complexRe .rsqrt re im) - (ComplexFn.eval .rsqrt ⟨a, b⟩).re| ≤
      Model.unitRoundoffAt format * |(ComplexFn.eval .rsqrt ⟨a, b⟩).re| +
        (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
          ((e₁ + e₂) / (√‖(⟨a, b⟩ : ℂ)‖ * √(‖(⟨a, b⟩ : ℂ)‖ - (e₁ + e₂)) *
            √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)))) := by
  obtain ⟨hne, hnorm⟩ := norm_rsqrtExact_sub_le hformat hreF himF hre him hreg hcut hsmall
  rw [(complexParts_eq_roundAt_exact hformat .rsqrt hreF himF hne).1 hfinite]
  refine abs_roundAt_sub_le_of_abs_sub_le (le_trans ?_ hnorm)
  rw [← Complex.sub_re]
  exact Complex.abs_re_le_norm _

/-- A finite imaginary part of FloatLib's reciprocal square root at finite parts `re` and `im`
within `e₁` and `e₂` of `a` and `b`, closer together than `w = ⟨a, b⟩` is to zero, with `w`
regular and off the cut, has the error of one rounding of the imaginary part of `rsqrt w` plus
`(1 + u)` times the variation of `rsqrt` there, as `abs_toReal_complexRe_rsqrt_sub_le`. -/
@[roundoff_rule] theorem abs_toReal_complexIm_rsqrt_sub_le (hformat : format.isIEEE = true)
    {re im : Model format} {a b e₁ e₂ : ℝ}
    (hre : |Model.toReal re - a| ≤ e₁) (hreF : Model.isFinite re = true)
    (him : |Model.toReal im - b| ≤ e₂) (himF : Model.isFinite im = true)
    (hreg : ComplexFn.Regular .rsqrt ⟨a, b⟩) (hcut : ComplexFn.OffCut .rsqrt ⟨a, b⟩)
    (hsmall : e₁ + e₂ < ‖(⟨a, b⟩ : ℂ)‖)
    (hfinite : Model.isFinite (complexIm .rsqrt re im) = true) :
    |Model.toReal (complexIm .rsqrt re im) - (ComplexFn.eval .rsqrt ⟨a, b⟩).im| ≤
      Model.unitRoundoffAt format * |(ComplexFn.eval .rsqrt ⟨a, b⟩).im| +
        (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
          ((e₁ + e₂) / (√‖(⟨a, b⟩ : ℂ)‖ * √(‖(⟨a, b⟩ : ℂ)‖ - (e₁ + e₂)) *
            √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)))) := by
  obtain ⟨hne, hnorm⟩ := norm_rsqrtExact_sub_le hformat hreF himF hre him hreg hcut hsmall
  rw [(complexParts_eq_roundAt_exact hformat .rsqrt hreF himF hne).2 hfinite]
  refine abs_roundAt_sub_le_of_abs_sub_le (le_trans ?_ hnorm)
  rw [← Complex.sub_im]
  exact Complex.abs_im_le_norm _

/-- The variation term of the reciprocal square root rules is nonnegative. -/
theorem rsqrtVariation_nonneg {a b e : ℝ} (he : 0 ≤ e) :
    0 ≤ e / (√‖(⟨a, b⟩ : ℂ)‖ * √(‖(⟨a, b⟩ : ℂ)‖ - e) * √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)) := by
  positivity

/-- `abs_toReal_complexRe_rsqrt_sub_le` for parts with mixed errors `(r₁, a₁)` and `(r₂, a₂)`,
whose absolute errors are `r₁ |a| + a₁` and `r₂ |b| + a₂`. -/
@[roundoff_rule] theorem mixedError_toReal_complexRe_rsqrt (hformat : format.isIEEE = true)
    {re im : Model format} {a b r₁ a₁ r₂ a₂ : ℝ}
    (hre : MixedError (Model.toReal re) a r₁ a₁) (hreF : Model.isFinite re = true)
    (him : MixedError (Model.toReal im) b r₂ a₂) (himF : Model.isFinite im = true)
    (hreg : ComplexFn.Regular .rsqrt ⟨a, b⟩) (hcut : ComplexFn.OffCut .rsqrt ⟨a, b⟩)
    (hsmall : r₁ * |a| + a₁ + (r₂ * |b| + a₂) < ‖(⟨a, b⟩ : ℂ)‖)
    (hfinite : Model.isFinite (complexRe .rsqrt re im) = true) :
    MixedError (Model.toReal (complexRe .rsqrt re im)) (ComplexFn.eval .rsqrt ⟨a, b⟩).re
      (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
        ((r₁ * |a| + a₁ + (r₂ * |b| + a₂)) / (√‖(⟨a, b⟩ : ℂ)‖ *
          √(‖(⟨a, b⟩ : ℂ)‖ - (r₁ * |a| + a₁ + (r₂ * |b| + a₂))) *
          √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)))) := by
  have he : 0 ≤ r₁ * |a| + a₁ + (r₂ * |b| + a₂) := by
    have := hre.r_nonneg; have := hre.a_nonneg; have := him.r_nonneg; have := him.a_nonneg
    positivity
  refine ⟨(Model.unitRoundoffAt_pos format).le, ?_, abs_toReal_complexRe_rsqrt_sub_le hformat
    hre.bound hreF him.bound himF hreg hcut hsmall hfinite⟩
  have := (Model.underflowErrorAt_pos format).le
  have := (Model.unitRoundoffAt_pos format).le
  have := rsqrtVariation_nonneg (a := a) (b := b) he
  positivity

/-- `abs_toReal_complexIm_rsqrt_sub_le` for parts with mixed errors `(r₁, a₁)` and `(r₂, a₂)`,
whose absolute errors are `r₁ |a| + a₁` and `r₂ |b| + a₂`. -/
@[roundoff_rule] theorem mixedError_toReal_complexIm_rsqrt (hformat : format.isIEEE = true)
    {re im : Model format} {a b r₁ a₁ r₂ a₂ : ℝ}
    (hre : MixedError (Model.toReal re) a r₁ a₁) (hreF : Model.isFinite re = true)
    (him : MixedError (Model.toReal im) b r₂ a₂) (himF : Model.isFinite im = true)
    (hreg : ComplexFn.Regular .rsqrt ⟨a, b⟩) (hcut : ComplexFn.OffCut .rsqrt ⟨a, b⟩)
    (hsmall : r₁ * |a| + a₁ + (r₂ * |b| + a₂) < ‖(⟨a, b⟩ : ℂ)‖)
    (hfinite : Model.isFinite (complexIm .rsqrt re im) = true) :
    MixedError (Model.toReal (complexIm .rsqrt re im)) (ComplexFn.eval .rsqrt ⟨a, b⟩).im
      (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
        ((r₁ * |a| + a₁ + (r₂ * |b| + a₂)) / (√‖(⟨a, b⟩ : ℂ)‖ *
          √(‖(⟨a, b⟩ : ℂ)‖ - (r₁ * |a| + a₁ + (r₂ * |b| + a₂))) *
          √((‖(⟨a, b⟩ : ℂ)‖ + a) / 2)))) := by
  have he : 0 ≤ r₁ * |a| + a₁ + (r₂ * |b| + a₂) := by
    have := hre.r_nonneg; have := hre.a_nonneg; have := him.r_nonneg; have := him.a_nonneg
    positivity
  refine ⟨(Model.unitRoundoffAt_pos format).le, ?_, abs_toReal_complexIm_rsqrt_sub_le hformat
    hre.bound hreF him.bound himF hreg hcut hsmall hfinite⟩
  have := (Model.underflowErrorAt_pos format).le
  have := (Model.unitRoundoffAt_pos format).le
  have := rsqrtVariation_nonneg (a := a) (b := b) he
  positivity

end Rsqrt

/-- Off zero, a power moves by at most `‖z ^ w‖ (exp (‖w' - w‖ ‖log z‖) - 1)` when its exponent
moves from `w` to `w'`. -/
theorem norm_cpow_sub_cpow_le {z : ℂ} (hz : z ≠ 0) (w w' : ℂ) :
    ‖z ^ w' - z ^ w‖ ≤ ‖z ^ w‖ * (Real.exp (‖w' - w‖ * ‖Complex.log z‖) - 1) := by
  have h : z ^ w' - z ^ w = z ^ w * (Complex.exp (Complex.log z * (w' - w)) - 1) := by
    rw [Complex.cpow_def_of_ne_zero hz, Complex.cpow_def_of_ne_zero hz, mul_sub, mul_one,
      ← Complex.exp_add, show Complex.log z * w + Complex.log z * (w' - w) =
        Complex.log z * w' by ring]
  rw [h, norm_mul]
  gcongr
  calc ‖Complex.exp (Complex.log z * (w' - w)) - 1‖
      ≤ Real.exp ‖Complex.log z * (w' - w)‖ - 1 := by
        simpa using Complex.norm_exp_sub_sum_le_exp_norm_sub_sum (Complex.log z * (w' - w)) 1
    _ = Real.exp (‖w' - w‖ * ‖Complex.log z‖) - 1 := by rw [norm_mul, mul_comm]

/-- The variation term of the power rules is nonnegative. -/
theorem powVariation_nonneg {z w : ℂ} {e : ℝ} (he : 0 ≤ e) :
    0 ≤ ‖z ^ w‖ * (Real.exp (e * ‖Complex.log z‖) - 1) :=
  mul_nonneg (norm_nonneg _) (sub_nonneg.mpr (Real.one_le_exp (mul_nonneg he (norm_nonneg _))))

section PowExponent

variable {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

open ExecFloat.Binary (toReal isFinite)
open ConfiguredBinary (toExecComplex)

/-- In an IEEE format, a finite real part of the power at a pair of exact finite scalars of values
`a`, `b` and finite parts `re'`, `im'` within `e₁` and `e₂` of `c` and `d`, of a base `z = ⟨a, b⟩`
other than zero and off the cut, that FloatLib certifies, has the error of one rounding of the real
part of `z ^ w` at `w = ⟨c, d⟩` plus `(1 + u)` times the variation
`‖z ^ w‖ (exp ((e₁ + e₂) ‖log z‖) - 1)` of the power there. -/
@[roundoff_rule] theorem abs_toReal_complexPowRe_exponent_sub_le (hformat : format.isIEEE = true)
    {p : Value × Value} {re' im' : Model format} {a b c d e₁ e₂ : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hre' : |Model.toReal re' - c| ≤ e₁) (hreF' : Model.isFinite re' = true)
    (him' : |Model.toReal im' - d| ≤ e₂) (himF' : Model.isFinite im' = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) ⟨re', im'⟩ = true)
    (hfinite : Model.isFinite (complexPowRe (toExecComplex p).re (toExecComplex p).im re' im') =
      true) :
    |Model.toReal (complexPowRe (toExecComplex p).re (toExecComplex p).im re' im') -
        ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re| ≤
      Model.unitRoundoffAt format * |((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re| +
        (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
          (‖(⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)‖ *
            (Real.exp ((e₁ + e₂) * ‖Complex.log ⟨a, b⟩‖) - 1))) := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  rw [(complexPowParts_eq_roundAt hformat (re := (toExecComplex p).re)
    (im := (toExecComplex p).im) ha hb rfl rfl hreF himF hreF' himF' hne hcut hcertified).1 hfinite]
  refine abs_roundAt_sub_le_of_abs_sub_le ?_
  rw [← Complex.sub_re]
  refine (Complex.abs_re_le_norm _).trans ((norm_cpow_sub_cpow_le hne _ _).trans ?_)
  gcongr
  exact (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add hre' him')

/-- In an IEEE format, a finite imaginary part of the power at a pair of exact finite scalars of
values `a`, `b` and finite parts within `e₁` and `e₂` of `c` and `d`, of a base other than zero and
off the cut, that FloatLib certifies, has the error of one rounding of the imaginary part of
`⟨a, b⟩ ^ ⟨c, d⟩` plus `(1 + u)` times the variation of the power there, as
`abs_toReal_complexPowRe_exponent_sub_le`. -/
@[roundoff_rule] theorem abs_toReal_complexPowIm_exponent_sub_le (hformat : format.isIEEE = true)
    {p : Value × Value} {re' im' : Model format} {a b c d e₁ e₂ : ℝ}
    (hre : |toReal p.1 - a| ≤ 0) (hreF : isFinite p.1 = true)
    (him : |toReal p.2 - b| ≤ 0) (himF : isFinite p.2 = true)
    (hre' : |Model.toReal re' - c| ≤ e₁) (hreF' : Model.isFinite re' = true)
    (him' : |Model.toReal im' - d| ≤ e₂) (himF' : Model.isFinite im' = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) ⟨re', im'⟩ = true)
    (hfinite : Model.isFinite (complexPowIm (toExecComplex p).re (toExecComplex p).im re' im') =
      true) :
    |Model.toReal (complexPowIm (toExecComplex p).re (toExecComplex p).im re' im') -
        ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im| ≤
      Model.unitRoundoffAt format * |((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im| +
        (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
          (‖(⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)‖ *
            (Real.exp ((e₁ + e₂) * ‖Complex.log ⟨a, b⟩‖) - 1))) := by
  have ha : toReal p.1 = a := by simpa [sub_eq_zero] using hre
  have hb : toReal p.2 = b := by simpa [sub_eq_zero] using him
  rw [(complexPowParts_eq_roundAt hformat (re := (toExecComplex p).re)
    (im := (toExecComplex p).im) ha hb rfl rfl hreF himF hreF' himF' hne hcut hcertified).2 hfinite]
  refine abs_roundAt_sub_le_of_abs_sub_le ?_
  rw [← Complex.sub_im]
  refine (Complex.abs_im_le_norm _).trans ((norm_cpow_sub_cpow_le hne _ _).trans ?_)
  gcongr
  exact (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add hre' him')

/-- `abs_toReal_complexPowRe_exponent_sub_le` for exponent parts with mixed errors `(r₁, a₁)` and
`(r₂, a₂)`, whose absolute errors are `r₁ |c| + a₁` and `r₂ |d| + a₂`. -/
@[roundoff_rule] theorem mixedError_toReal_complexPowRe_exponent (hformat : format.isIEEE = true)
    {p : Value × Value} {re' im' : Model format} {a b c d r₁ a₁ r₂ a₂ : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hre' : MixedError (Model.toReal re') c r₁ a₁) (hreF' : Model.isFinite re' = true)
    (him' : MixedError (Model.toReal im') d r₂ a₂) (himF' : Model.isFinite im' = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) ⟨re', im'⟩ = true)
    (hfinite : Model.isFinite (complexPowRe (toExecComplex p).re (toExecComplex p).im re' im') =
      true) :
    MixedError (Model.toReal (complexPowRe (toExecComplex p).re (toExecComplex p).im re' im'))
      ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).re (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
        (‖(⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)‖ *
          (Real.exp ((r₁ * |c| + a₁ + (r₂ * |d| + a₂)) * ‖Complex.log ⟨a, b⟩‖) - 1))) := by
  have he : 0 ≤ r₁ * |c| + a₁ + (r₂ * |d| + a₂) := by
    have := hre'.r_nonneg; have := hre'.a_nonneg; have := him'.r_nonneg; have := him'.a_nonneg
    positivity
  refine ⟨(Model.unitRoundoffAt_pos format).le, ?_, abs_toReal_complexPowRe_exponent_sub_le
    hformat (by simpa using hre.bound) hreF (by simpa using him.bound) himF hre'.bound hreF'
    him'.bound himF' hne hcut hcertified hfinite⟩
  have := (Model.underflowErrorAt_pos format).le
  have := (Model.unitRoundoffAt_pos format).le
  have := powVariation_nonneg (z := ⟨a, b⟩) (w := ⟨c, d⟩) he
  positivity

/-- `abs_toReal_complexPowIm_exponent_sub_le` for exponent parts with mixed errors `(r₁, a₁)` and
`(r₂, a₂)`, whose absolute errors are `r₁ |c| + a₁` and `r₂ |d| + a₂`. -/
@[roundoff_rule] theorem mixedError_toReal_complexPowIm_exponent (hformat : format.isIEEE = true)
    {p : Value × Value} {re' im' : Model format} {a b c d r₁ a₁ r₂ a₂ : ℝ}
    (hre : MixedError (toReal p.1) a 0 0) (hreF : isFinite p.1 = true)
    (him : MixedError (toReal p.2) b 0 0) (himF : isFinite p.2 = true)
    (hre' : MixedError (Model.toReal re') c r₁ a₁) (hreF' : Model.isFinite re' = true)
    (him' : MixedError (Model.toReal im') d r₂ a₂) (himF' : Model.isFinite im' = true)
    (hne : (⟨a, b⟩ : ℂ) ≠ 0) (hcut : (⟨a, b⟩ : ℂ).arg ≠ Real.pi)
    (hcertified : ExecComplex.powCertified (toExecComplex p) ⟨re', im'⟩ = true)
    (hfinite : Model.isFinite (complexPowIm (toExecComplex p).re (toExecComplex p).im re' im') =
      true) :
    MixedError (Model.toReal (complexPowIm (toExecComplex p).re (toExecComplex p).im re' im'))
      ((⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)).im (Model.unitRoundoffAt format)
      (Model.underflowErrorAt format + (1 + Model.unitRoundoffAt format) *
        (‖(⟨a, b⟩ : ℂ) ^ (⟨c, d⟩ : ℂ)‖ *
          (Real.exp ((r₁ * |c| + a₁ + (r₂ * |d| + a₂)) * ‖Complex.log ⟨a, b⟩‖) - 1))) := by
  have he : 0 ≤ r₁ * |c| + a₁ + (r₂ * |d| + a₂) := by
    have := hre'.r_nonneg; have := hre'.a_nonneg; have := him'.r_nonneg; have := him'.a_nonneg
    positivity
  refine ⟨(Model.unitRoundoffAt_pos format).le, ?_, abs_toReal_complexPowIm_exponent_sub_le
    hformat (by simpa using hre.bound) hreF (by simpa using him.bound) himF hre'.bound hreF'
    him'.bound himF' hne hcut hcertified hfinite⟩
  have := (Model.underflowErrorAt_pos format).le
  have := (Model.unitRoundoffAt_pos format).le
  have := powVariation_nonneg (z := ⟨a, b⟩) (w := ⟨c, d⟩) he
  positivity

/-- The real part of the derivative of the power in its base is that of FloatLib's closed form
`w z ^ (w - 1)` (`ConfiguredBinary.complexPowDeriv`) at the complex numbers of the pairs. -/
@[roundoff_rule] theorem toReal_powDeriv_base_re (z w : Value × Value) :
    toReal (ComplexFunctions.powDeriv z w).1.1 = toReal ((ExecFloat.Binary.ofModel
      (toExecComplex w * ExecComplex.pow (toExecComplex z)
        (toExecComplex w - ⟨Model.ofRat format 1, Model.ofRat format 0⟩)).re : Value)) := rfl

/-- The imaginary part of the derivative of the power in its base is that of FloatLib's closed
form `w z ^ (w - 1)` at the complex numbers of the pairs. -/
@[roundoff_rule] theorem toReal_powDeriv_base_im (z w : Value × Value) :
    toReal (ComplexFunctions.powDeriv z w).1.2 = toReal ((ExecFloat.Binary.ofModel
      (toExecComplex w * ExecComplex.pow (toExecComplex z)
        (toExecComplex w - ⟨Model.ofRat format 1, Model.ofRat format 0⟩)).im : Value)) := rfl

end PowExponent

end Roundoff
end TorchLean

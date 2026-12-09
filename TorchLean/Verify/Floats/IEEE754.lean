/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Floats.Rounded
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.IEEE754.Native
public import FloatLib.Kernels.Execution.Proof

/-!
# Finite configured arithmetic for reduction proofs

FloatLib supplies the arithmetic kernels and their real rounding semantics, including the
finite-result rounding equalities for addition, subtraction and multiplication. This module adds
the configured-value facts that the reduction and expression proofs use beyond those, for any IEEE
format and model codec. Division and square root refine one rounding under result finiteness
alone, with exceptional inputs discharged internally. In particular, division of a finite value
by infinity produces signed zero (`model_div_eq_zero_of_isInfinite_right`), which agrees with
FloatLib's total observation `Model.toReal`, which reads NaN and the infinities as `0`; the division
rounding `toReal_div_eq_round` is stated on that observation for this reason. No global
relative-error assumption is made at subnormal values.

We also decode the zero literal, finite minimum and maximum, and rounded dyadics, and state when
an addition absorbs its second operand. In binary32, `1 + 2^-149` returns `1`
(`one_add_min_subnormal`, over the reals `roundAt_one_add_min_subnormal`), and `1 / +0` raises
divide-by-zero and not invalid (`one_div_zero_status`). The half-ULP error of a finite arithmetic
result follows from its rounding equality, such as FloatLib's
`ExecFloat.Binary.toReal_sub_eq_roundAt`, and `Model.abs_roundAt_sub_le`.

`toRounded x hx` reads a finite configured value `x` as a point of `Rounded format`, the rounded
reals of the same grid; a NaN or an infinity has no rounded real. With a finite result it commutes
with addition, subtraction, multiplication, division by a finite value, fused multiply-add and
square root (`toRounded_add` and the rest), whose operands are then finite
(`isFinite_of_isFinite_fma`, `isFinite_of_isFinite_sqrt` and FloatLib's lemmas for the others). It
commutes with the maximum of finite operands (`toRounded_max`), as a finite maximum can have an
infinite operand: `max (-∞) 1 = 1`. A configured evaluation with finite intermediates therefore
reads, step by step, as the same evaluation in `Rounded format`, where error theorems such as those
of `RuntimeApprox.NF` apply. `UniversalApproximation.toReal_hingeFun` composes the steps for the
hinge network.

`min` and `max` run FloatLib's `minimum` and `maximum`, the operations that IEEE 754-2019 recommends
in 9.6. They return a quiet NaN for a NaN operand and put `-0` below `+0`. Both zeros decode to the
real `0`, so `toReal_minimum_eq_min` and `toReal_maximum_eq_max` hold at signed zeros as well.

Theorems that need an IEEE descriptor take `hformat : format.isIEEE = true` as their last
argument, with FloatLib's `ieee_format` tactic as its default, which decides it for a concrete
IEEE format such as binary32.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite ofModel toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Floats.Formats.Flocq (NF)


namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Model division with exceptional operands -/

private theorem model_div_eq_roundAt (x y : Model format)
    (hfin : Model.isFinite (Model.div x y) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    Model.toReal (Model.div x y) = Model.roundAt format (Model.toReal x / Model.toReal y) := by
  cases hx : Model.toDyadic? x <;> cases hy : Model.toDyadic? y
  case some.some =>
    exact Model.toReal_div_eq_roundAt x y hformat
      (Model.isFinite_eq_true_of_toDyadic?_some hy) hfin
  all_goals
    have hdiv : Model.div x y = Model.Spec.divSpecial x y := by
      simp only [Model.Proof.div_eq_spec, Model.Spec.div, hx, hy]
    rw [hdiv] at hfin ⊢
    cases hchoose : Model.chooseNaN2 x y with
    | some n =>
        have hn := Model.isFinite_eq_false_of_isNaN (Model.isNaN_of_chooseNaN2_eq_some hchoose)
        simp [Model.Spec.divSpecial, hchoose, hn] at hfin
    | none =>
        have hxInf : Model.isInfinite x = false := by
          cases hi : Model.isInfinite x with
          | false => rfl
          | true =>
              simp only [Model.Spec.divSpecial, hchoose, hi, ↓reduceIte] at hfin
              split at hfin
              · simp only [Model.isFinite_invalidResult hformat, Bool.false_eq_true] at hfin
              · simp only [Model.isFinite_nativeOverflow hformat, Bool.false_eq_true] at hfin
        cases hyInf : Model.isInfinite y with
        | false =>
            simp only [Model.Spec.divSpecial, hchoose, hxInf, hyInf,
              Model.isFinite_invalidResult hformat, Bool.false_eq_true, ↓reduceIte] at hfin
        | true =>
            have hyDecode : Model.toDyadic? y = none := by
              cases hd : Model.toDyadic? y with
              | none => rfl
              | some d =>
                  have := Model.isInfinite_eq_false_of_toDyadic?_some hd
                  simp [hyInf] at this
            have hyReal : Model.toReal y = 0 := by
              simp only [Model.toReal_eq, hyDecode]
            simp only [Model.Spec.divSpecial, hchoose, hxInf, hyInf, Bool.false_eq_true,
              ↓reduceIte]
            rw [Model.toReal_zero, hyReal, div_zero, Model.roundAt_zero]

/-- A finite value divided by an infinity is the zero whose sign is the exclusive or of the operand
signs. -/
theorem model_div_eq_zero_of_isInfinite_right {x y : Model format} (hx : Model.isFinite x = true)
    (hy : Model.isInfinite y = true) :
    Model.div x y = Model.zero format (Model.signBit x != Model.signBit y) := by
  obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite hx
  have hchoose : Model.chooseNaN2 x y = none := (Model.chooseNaN2_eq_none_iff x y).2
    ⟨Model.isNaN_eq_false_of_isFinite_eq_true x hx, Model.isNaN_eq_false_of_isInfinite_eq_true y hy⟩
  simp only [Model.Proof.div_eq_spec, Model.Spec.div, hdx,
    Model.toDyadic?_eq_none_of_isInfinite_eq_true hy, Model.Spec.divSpecial, hchoose,
    Model.isInfinite_eq_false_of_isFinite_eq_true x hx, hy, Bool.false_eq_true, ↓reduceIte]

/-! ## Literals, minimum and maximum -/

/-- The configured zero literal decodes to positive model zero. -/
@[simp] theorem toModel_zero : toModel (0 : Value) = Model.zero format false := by
  change toModel (ofModel (Model.ofRat format 0) : Value) = _
  rw [ExecFloat.Binary.toModel_ofModel]
  simp [Model.ofRat, Model.Internal.Directed.roundRat,
    Model.Internal.Directed.roundRatScaled]

/-- IEEE minimum agrees with real minimum on finite operands, including signed zeros. -/
theorem toReal_minimum_eq_min {x y : Value}
    (hx : isFinite x = true) (hy : isFinite y = true) :
    (toModel (min x y)).toReal = min (toModel x).toReal (toModel y).toReal := by
  rw [ExecFloat.Binary.toModel_min]
  exact Model.toReal_minimum_eq_min_of_isFinite (toModel x) (toModel y) hx hy

/-- IEEE maximum agrees with real maximum on finite operands, including signed zeros. -/
theorem toReal_maximum_eq_max {x y : Value}
    (hx : isFinite x = true) (hy : isFinite y = true) :
    (toModel (max x y)).toReal = max (toModel x).toReal (toModel y).toReal := by
  rw [ExecFloat.Binary.toModel_max]
  exact Model.toReal_maximum_eq_max_of_isFinite (toModel x) (toModel y) hx hy

/-- If the encoded rounding of a dyadic `d` is finite, its real value is the nearest-even rounding
of `d` in the format. -/
theorem toReal_roundDyadic_eq_round {d : FloatLib.Numerics.Dyadic}
    (hfin : isFinite (ofModel (Model.roundDyadic format d) : Value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    (toModel (ofModel (Model.roundDyadic format d) : Value)).toReal =
      Model.roundAt format d.toReal := by
  have hdecode : toModel (ofModel (Model.roundDyadic format d) : Value) =
      Model.roundDyadic format d := ExecFloat.Binary.toModel_ofModel _
  change Model.isFinite (toModel (ofModel (Model.roundDyadic format d) : Value)) = true at hfin
  rw [hdecode] at hfin ⊢
  exact Model.toReal_roundDyadic_eq_roundAt format hformat d hfin

/-! ## Configured values as rounded reals -/

/-- The rounded real of a finite configured value. A NaN or an infinity has none; the theorems that
read one as a real use FloatLib's total observation `Model.toReal` and say so. -/
noncomputable def toRounded (x : Value) (_finite : isFinite x = true) : Rounded format :=
  ⟨(toModel x).toReal⟩

@[simp] theorem toRounded_val (x : Value) (hx : isFinite x = true) :
    (toRounded x hx).val = (toModel x).toReal := rfl

@[simp] theorem toRounded_zero : toRounded (0 : Value) ExecFloat.Binary.isFinite_zero = 0 :=
  congrArg NF.mk (ExecFloat.Binary.toReal_zero.trans (Model.roundAt_zero format).symm)

/-- On finite operands IEEE maximum is the maximum of the rounded reals. -/
theorem toRounded_max {x y : Value} (hx : isFinite x = true) (hy : isFinite y = true) :
    toRounded (max x y) (ExecFloat.Binary.isFinite_max hx hy) =
      max (toRounded x hx) (toRounded y hy) := by
  rw [show toRounded (max x y) (ExecFloat.Binary.isFinite_max hx hy) =
    ⟨max (toModel x).toReal (toModel y).toReal⟩ from
    congrArg NF.mk (toReal_maximum_eq_max hx hy)]
  rcases le_total (toModel x).toReal (toModel y).toReal with h | h
  · rw [max_eq_right h, max_eq_right (show toRounded x hx ≤ toRounded y hy from h)]; rfl
  · rw [max_eq_left h, max_eq_left (show toRounded y hy ≤ toRounded x hx from h)]; rfl

/-! ## Rounded arithmetic

These theorems hold for any capability whose specification is FloatLib's configured operation, as
FloatLib's own rounding theorems do. Instance search proves that for every capability the library
declares.
-/

section Rounding

variable [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]

/-- A finite executable quotient is one rounding of the exact real quotient, including a finite
value over an infinity, whose signed-zero result agrees with the totalized real quotient. -/
theorem toReal_div_eq_round {x y : Value}
    [cap : ExecFloat.Div (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.div]
    (hfin : isFinite (ExecFloat.div x y) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    (toModel (ExecFloat.div x y)).toReal =
      Model.roundAt format ((toModel x).toReal / (toModel y).toReal) := by
  have hdecode : toModel (ExecFloat.div x y) = Model.div (toModel x) (toModel y) :=
    ExecFloat.Binary.toModel_div x y .nearest
  have hmodel : Model.isFinite (Model.div (toModel x) (toModel y)) = true :=
    (congrArg Model.isFinite hdecode).symm.trans hfin
  rw [hdecode]
  exact model_div_eq_roundAt (toModel x) (toModel y) hmodel hformat

/-- For an IEEE descriptor, a finite square root has a finite operand: the square root of a NaN is a
NaN and that of an infinity an infinity or the invalid-operation NaN. -/
theorem isFinite_of_isFinite_sqrt {x : Value}
    [cap : ExecFloat.Sqrt (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.sqrt]
    (hfin : isFinite ((ExecFloat.Binary.sqrt (mode := .nearest)) x) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    isFinite x = true := by
  have hmodel : Model.isFinite (Model.sqrt (toModel x)) = true :=
    (congrArg Model.isFinite (ExecFloat.Binary.toModel_sqrt x .nearest)).symm.trans hfin
  rw [Model.Proof.sqrt_eq_spec] at hmodel
  cases hchoose : Model.chooseNaN1 (toModel x) with
  | some n =>
      have hn := Model.isFinite_eq_false_of_isNaN (Model.isNaN_of_chooseNaN1_eq_some hchoose)
      simp only [Model.Spec.sqrt, hchoose] at hmodel
      have hnfinite : Model.isFinite (fmt := format) n = true := hmodel
      have hcontra : false = true := hn.symm.trans hnfinite
      cases hcontra
  | none =>
      have hxInf : Model.isInfinite (toModel x) = false := by
        cases hi : Model.isInfinite (toModel x) with
        | false => rfl
        | true =>
            simp only [Model.Spec.sqrt, hchoose, hi, ↓reduceIte] at hmodel
            split at hmodel
            · have hbad : Model.isFinite (Model.invalidResult format) = true := hmodel
              exact hbad.symm.trans (Model.isFinite_invalidResult hformat)
            · have hbad : Model.isFinite (Model.nativeOverflow format false) = true := hmodel
              exact hbad.symm.trans (Model.isFinite_nativeOverflow hformat false)
      exact Model.isFinite_eq_true_of_isNaN_eq_false_of_isInfinite_eq_false
        (toModel x) ((Model.chooseNaN1_eq_none_iff (toModel x)).mp hchoose) hxInf

/-- A finite executable square root is one rounding of the exact real square root. Finiteness of
the result excludes negative nonzero operands. -/
theorem toReal_sqrt_eq_round {x : Value}
    [cap : ExecFloat.Sqrt (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.sqrt]
    (hfin : isFinite ((ExecFloat.Binary.sqrt (mode := .nearest)) x) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    (toModel ((ExecFloat.Binary.sqrt (mode := .nearest)) x)).toReal =
      Model.roundAt format (Real.sqrt ((toModel x).toReal)) := by
  have hxfinite : Model.isFinite (toModel x) = true := isFinite_of_isFinite_sqrt hfin hformat
  have hmodel : Model.isFinite (Model.sqrt (toModel x)) = true :=
    (congrArg Model.isFinite (ExecFloat.Binary.toModel_sqrt x .nearest)).symm.trans hfin
  rw [Model.Proof.sqrt_eq_spec] at hmodel
  have hchoose : Model.chooseNaN1 (toModel x) = none :=
    (Model.chooseNaN1_eq_none_iff _).2 (Model.isNaN_eq_false_of_isFinite_eq_true _ hxfinite)
  have hxInf := Model.isInfinite_eq_false_of_isFinite_eq_true _ hxfinite
  have hdomain : Model.isZero (toModel x) = true ∨ Model.signBit (toModel x) = false := by
    by_cases hzero : Model.isZero (toModel x) = true
    · exact Or.inl hzero
    · right
      cases hsign : Model.signBit (toModel x) with
      | false => rfl
      | true =>
          simp only [Model.Spec.sqrt, hchoose, hxInf, hzero, hsign, ↓reduceIte,
            Bool.false_eq_true] at hmodel
          have hbad : Model.isFinite (Model.invalidResult format) = true := hmodel
          exact hbad.symm.trans (Model.isFinite_invalidResult hformat)
  rw [ExecFloat.Binary.toModel_sqrt x .nearest]
  exact Model.toReal_sqrt_eq_roundAt (fmt := format) (toModel x) hformat hxfinite hdomain

/-- Whether adding the second value leaves the first encoded value unchanged, including its zero
sign. `roundAt_add_eq_left_of_isAddAbsorbed` turns this into a statement about real rounding when
the sum is finite. -/
def isAddAbsorbed [ExecFloat.Add (Configured.Family format code plan)] (a b : Value) : Bool :=
  decide (ExecFloat.add a b = a)

/-- An observed absorption agrees with the rounded-real addition. Only finiteness of the sum is
required: a finite executable sum forces finite operands. -/
theorem roundAt_add_eq_left_of_isAddAbsorbed {a b : Value}
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add]
    (hfin : isFinite (ExecFloat.add a b) = true) (habs : isAddAbsorbed a b = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    Model.roundAt format ((toModel a).toReal + (toModel b).toReal) = (toModel a).toReal := by
  have h : (toModel (ExecFloat.add a b)).toReal =
      Model.roundAt format ((toModel a).toReal + (toModel b).toReal) :=
    ExecFloat.Binary.toReal_add_eq_roundAt hfin hformat
  have heq : ExecFloat.add a b = a := of_decide_eq_true habs
  rw [heq] at h
  exact h.symm

/-- For an IEEE descriptor, a finite fused multiply-add has finite operands. -/
theorem isFinite_of_isFinite_fma {x y z : Value}
    [cap : ExecFloat.Fma (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.fma]
    (hfin : isFinite ((ExecFloat.Binary.fma (mode := .nearest)) x y z) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    isFinite x = true ∧ isFinite y = true ∧ isFinite z = true :=
  Model.isFinite_of_isFinite_fma hformat
    ((congrArg Model.isFinite (ExecFloat.Binary.toModel_fma x y z .nearest)).symm.trans hfin)

/-! ### Finite results are rounded-real operations

A finite result has finite operands, which these theorems read with FloatLib's
`ExecFloat.Binary.isFinite_of_isFinite_add` and its companions. A quotient is the exception: a
finite dividend over an infinity is a finite signed zero (`model_div_eq_zero_of_isInfinite_right`),
so `toRounded_div` takes a finite divisor.
-/

theorem toRounded_add {x y : Value}
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add]
    (hfin : isFinite (x + y) = true) (hformat : format.isIEEE = true := by ieee_format) :
    toRounded (x + y) hfin =
      toRounded x (ExecFloat.Binary.isFinite_of_isFinite_add hfin hformat).1 +
        toRounded y (ExecFloat.Binary.isFinite_of_isFinite_add hfin hformat).2 :=
  congrArg NF.mk (ExecFloat.Binary.toReal_add_eq_roundAt hfin hformat)

theorem toRounded_sub {x y : Value}
    [cap : ExecFloat.Sub (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.sub]
    (hfin : isFinite (x - y) = true) (hformat : format.isIEEE = true := by ieee_format) :
    toRounded (x - y) hfin =
      toRounded x (ExecFloat.Binary.isFinite_of_isFinite_sub hfin hformat).1 -
        toRounded y (ExecFloat.Binary.isFinite_of_isFinite_sub hfin hformat).2 :=
  congrArg NF.mk (ExecFloat.Binary.toReal_sub_eq_roundAt hfin hformat)

theorem toRounded_mul {x y : Value}
    [cap : ExecFloat.Mul (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.mul]
    (hfin : isFinite (x * y) = true) (hformat : format.isIEEE = true := by ieee_format) :
    toRounded (x * y) hfin =
      toRounded x (ExecFloat.Binary.isFinite_of_isFinite_mul hfin hformat).1 *
        toRounded y (ExecFloat.Binary.isFinite_of_isFinite_mul hfin hformat).2 :=
  congrArg NF.mk (ExecFloat.Binary.toReal_mul_eq_roundAt hfin hformat)

theorem toRounded_div {x y : Value}
    [cap : ExecFloat.Div (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.div]
    (hfin : isFinite (ExecFloat.div x y) = true) (hy : isFinite y = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    toRounded (ExecFloat.div x y) hfin =
      toRounded x (ExecFloat.Binary.isFinite_left_of_isFinite_div hfin hformat) /
        toRounded y hy :=
  congrArg NF.mk (toReal_div_eq_round hfin hformat)

/-- `Rounded format` has no fused multiply-add, so the right side rounds `x * y + z` once. -/
theorem toRounded_fma {x y z : Value}
    [cap : ExecFloat.Fma (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.fma]
    (hfin : isFinite ((ExecFloat.Binary.fma (mode := .nearest)) x y z) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    toRounded ((ExecFloat.Binary.fma (mode := .nearest)) x y z) hfin =
      NF.ofReal ((toRounded x (isFinite_of_isFinite_fma hfin hformat).1).val *
        (toRounded y (isFinite_of_isFinite_fma hfin hformat).2.1).val +
          (toRounded z (isFinite_of_isFinite_fma hfin hformat).2.2).val) :=
  congrArg NF.mk (ExecFloat.Binary.toReal_fma_eq_roundAt hfin hformat)

theorem toRounded_sqrt {x : Value}
    [cap : ExecFloat.Sqrt (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.sqrt]
    (hfin : isFinite ((ExecFloat.Binary.sqrt (mode := .nearest)) x) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    toRounded ((ExecFloat.Binary.sqrt (mode := .nearest)) x) hfin =
      FloatLib.Numerics.MathFunctions.sqrt (toRounded x (isFinite_of_isFinite_sqrt hfin hformat)) :=
  congrArg NF.mk (toReal_sqrt_eq_round hfin hformat)

end Rounding

/-! ## Binary32 absorption and division status

These are decided by evaluating FloatLib's configured binary32 operations in the kernel.
-/

section Binary32

open FloatLib.Floats (Binary32)
open FloatLib.Floats.ExecFloat.Binary (ofBits32)

/-- Adding the smallest positive subnormal `2^-149` (bits `1`) to binary32 `1` returns `1`. -/
theorem one_add_min_subnormal : ExecFloat.add (1 : Binary32) (ofBits32 1) = 1 := by
  decide

/-- `1 + 2^-149` rounds to `1` in binary32, read from `one_add_min_subnormal` through
`roundAt_add_eq_left_of_isAddAbsorbed`. -/
theorem roundAt_one_add_min_subnormal :
    Model.roundAt FloatFormat.binary32
      ((toModel (1 : Binary32)).toReal + (toModel (ofBits32 1)).toReal) =
        (toModel (1 : Binary32)).toReal := by
  have hfin : isFinite (ExecFloat.add (1 : Binary32) (ofBits32 1)) = true := by decide
  have h := roundAt_add_eq_left_of_isAddAbsorbed hfin (decide_eq_true one_add_min_subnormal)
  exact h

/-- With status tracking, binary32 `1 / +0` raises divide-by-zero and leaves invalid clear. -/
theorem one_div_zero_status :
    (ExecFloat.Binary.div (1 : Binary32) (ExecFloat.Binary.zero false)
      (status := true)).status.divideByZero = true ∧
      (ExecFloat.Binary.div (1 : Binary32) (ExecFloat.Binary.zero false)
        (status := true)).status.invalid = false := by
  decide

end Binary32

end TorchLean.IEEE754

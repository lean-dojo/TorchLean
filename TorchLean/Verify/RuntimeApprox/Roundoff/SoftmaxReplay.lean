/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError
public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Products
import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# Softmax replay

Softmax normalization and its pullback replay their arithmetic over exact rationals when the
ordinary floating-point candidate loses range. The theorems here concern the configured scalar
codec, whose coefficients have depth zero, in every IEEE format and for any tensor storage, and the
normalization at native `Float32`, whose finite values import as binary32 values and encode as
their rationals. Both normalizations are instances of `normalizedWeight`. The theorems do not cover
the native `Float` instance of `QuotientArithmetic`, the native pullback or the nested coefficient
trees of `Dual`.

Normalization keeps the ordinary quotients when the left-to-right denominator is finite, nonzero
and normal and no nonzero weight was absorbed into it. Otherwise each weight is the exact
normalized weight rounded once, even when the discarded denominator overflowed: nonnegative
weights with a positive exact total keep every coefficient in `[0, 1]`, so each decoded weight is
finite. For every length, both paths give finite weights in `[0, 1]`. When the ordinary path's
`n - 1` roundings stay below a factor of two, both paths also have a mixed error against the exact
weights. Rounded weights need not sum to one, and `abs_sum_normalizeWeights_sub_one_le` bounds
their mass defect under the same condition.

For the pullback, the replay does exact rational arithmetic on the computed weights, centered at
the anchor's upstream value, and rounds each coordinate once. Before that rounding, the distance
from the exact softmax VJP comes from the weight errors alone, and
`softmaxVecBackward_coefficient_eq` shows where the mass defect enters. When no ordinary coordinate
is flagged, the pullback keeps its ordinary result, whose coordinates the check itself proves finite
and whose error the ordinary analysis bounds.

Inputs are decoded as stored: errors made before normalization, such as those of the exponentials
that produce the weights, enter through the stated weight errors.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open TorchLean.Tensor TorchLean.Numeric

/-- If each `w i` approximates `p i` with relative error `r` and absolute error `a`, and the `p i`
are nonnegative and sum to one, then `|∑ i, w i - 1|` is at most `r + n * a`. -/
theorem abs_sum_sub_one_le {n : ℕ} {w p : Fin n → ℝ} {r a : ℝ}
    (herror : ∀ i, MixedError (w i) (p i) r a) (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    |∑ i, w i - 1| ≤ r + n * a := by
  calc |∑ i, w i - 1| = |∑ i, (w i - p i)| := by rw [Finset.sum_sub_distrib, hsum]
    _ ≤ ∑ i, |w i - p i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, (r * p i + a) := Finset.sum_le_sum fun i _ => by
      simpa only [abs_of_nonneg (hp i)] using (herror i).bound
    _ = r + n * a := by simp [Finset.sum_add_distrib, ← Finset.mul_sum, hsum]

/-- If every weight has magnitude at most one, the centered contraction
`w i * (h i - ∑ j, h j * w j)` is at most `|h i| + ∑ j, |h j|` in magnitude. -/
theorem abs_mul_sub_sum_le {n : ℕ} (w h : Fin n → ℝ) (hw : ∀ j, |w j| ≤ 1) (i : Fin n) :
    |w i * (h i - ∑ j, h j * w j)| ≤ |h i| + ∑ j, |h j| := by
  rw [abs_mul]
  refine (mul_le_of_le_one_left (abs_nonneg _) (hw i)).trans ((abs_sub _ _).trans
    (add_le_add le_rfl ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_))))
  rw [abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (hw j)

/-- Centering at the anchor `a` changes coordinate `i` of the VJP in the computed weights `w` by
`w i * a` times their mass defect `1 - ∑ j, w j`. -/
theorem softmaxVecBackward_coefficient_eq {n : ℕ} (w g : Fin n → ℝ) (a : ℝ) (i : Fin n) :
    w i * ((g i - a) - ∑ j, (g j - a) * w j) =
      w i * (g i - ∑ j, g j * w j) - w i * a * (1 - ∑ j, w j) := by
  simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- If the exact weights `p` sum to one and `|w j - p j| ≤ e j`, the centered coefficient in the
computed weights `w` differs from the exact softmax VJP by terms in the weight errors `e` alone,
with no hypothesis that `w` sums to one. -/
theorem abs_softmaxVecBackward_coefficient_sub_le {n : ℕ} (w p e g : Fin n → ℝ) (a : ℝ)
    (hp : ∑ j, p j = 1) (he : ∀ j, |w j - p j| ≤ e j) (i : Fin n) :
    |w i * ((g i - a) - ∑ j, (g j - a) * w j) - p i * (g i - ∑ j, p j * g j)| ≤
      e i * (|g i - a| + ∑ j, |g j - a| * |w j|) + |p i| * ∑ j, e j * |g j - a| := by
  have center : ∑ j, p j * g j = ∑ j, p j * (g j - a) + a := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul, sub_add_cancel]
  have difference : ∑ j, (g j - a) * (p j - w j) =
      ∑ j, p j * (g j - a) - ∑ j, (g j - a) * w j := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have split : w i * ((g i - a) - ∑ j, (g j - a) * w j) - p i * (g i - ∑ j, p j * g j) =
      (w i - p i) * ((g i - a) - ∑ j, (g j - a) * w j) +
        p i * ∑ j, (g j - a) * (p j - w j) := by
    rw [center, difference]
    ring
  rw [split]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]
    refine mul_le_mul (he i) ((abs_sub _ _).trans ?_) (abs_nonneg _) ((abs_nonneg _).trans (he i))
    gcongr
    exact (Finset.abs_sum_le_sum_abs _ _).trans_eq (by simp only [abs_mul])
  · rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum fun j _ => ?_)) (abs_nonneg _)
    rw [abs_mul, abs_sub_comm (p j), mul_comm]
    exact mul_le_mul_of_nonneg_right (he j) (abs_nonneg _)

/-! ## Folds at any carrier -/

/-- Flagging absorbed weights leaves the denominator of the weight normalizer equal to the
ordinary left-to-right sum. -/
private theorem normalizeWeights_denominator {α : Type} [Storage α] [Context α] {n : Nat}
    (values : Tensor α [n]) :
    (Tensor.foldl (fun (state : α × Bool) value =>
      (state.1 + value, state.2 || (value != 0 && state.1 + value == state.1)))
      ((0 : α), false) values).1 = Tensor.sum values := by
  refine (Tensor.map_foldl values _ _ id Prod.fst (· + ·) fun _ _ => ?_).trans ?_
  · rfl
  · rw [Tensor.map_id, Tensor.sum_eq_foldl]

/-- The sum of a vector is the left-to-right sum of its entries from zero. -/
private theorem sum_eq_fin_foldl_getScalar {α : Type} [Storage α] [Add α] [Zero α] {n : Nat}
    (values : Tensor α [n]) :
    Tensor.sum values = Fin.foldl n (fun acc j => acc + values.getScalar j) 0 := by
  rw [Tensor.sum_eq_foldl, foldl_eq_fin_foldl]

/-- Adding the coefficients of terms that encode as the scalars of their rationals `rat` gives the
exact rational sum. -/
private theorem foldl_encode_add {α : Type} [Storage α] {n : Nat}
    (encode : α → Option (CoefficientTree 0)) (rat : α → ℚ) (values : Tensor α [n])
    (hencode : ∀ i, encode (values.getScalar i) = some (.scalar (rat (values.getScalar i))))
    (start : ℚ) :
    Tensor.foldl (fun accumulated value => do
        let total ← accumulated
        let term ← encode value
        pure (CoefficientTree.add total term)) (some (.scalar start)) values =
      some (.scalar (start + ∑ i, rat (values.getScalar i))) := by
  rw [foldl_eq_fin_foldl, Fin.foldl_eq_foldl_finRange, Fin.sum_univ_def]
  induction List.finRange n generalizing start with
  | nil => simp
  | cons i indices ih =>
      simp only [List.foldl_cons, List.map_cons, List.sum_cons, hencode i]
      exact (ih _).trans (by rw [add_assoc])

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Zero tests and range flags -/

/-- A range check `x + 0` that raises no flag certifies that `x` is finite. -/
theorem isFinite_of_addWithFlags_zero {x : Value}
    (hformat : format.isIEEE = true)
    (hflags : (@QuotientArithmetic.addWithFlags Value
      (QuotientArithmetic.configured (format := format) (plan := plan) (code := code)) x 0).2 = 0) :
    ExecFloat.Binary.isFinite x = true := by
  have sum : Model.isFinite (ExecFloat.Binary.toModel (x + 0)) = true :=
    (isFinite_add_of_flags_eq_zero hflags).1
  rw [ExecFloat.Binary.toModel_hAdd x 0] at sum
  exact (Model.isFinite_of_isFinite_add hformat sum).1

/-- A replayed coordinate keeps an ordinary zero for a zero coefficient and otherwise decodes the
coefficient. Within the largest finite magnitude, both give the coefficient rounded once. -/
private theorem configured_replay_rounding (value : ℚ) (original : Value)
    (hformat : format.isIEEE = true)
    (hrange : |(value : ℝ)| ≤ Model.toReal (Model.posMaxFinite format)) :
    let ops := QuotientArithmetic.configured (format := format) (plan := plan) (code := code)
    let candidate := (ops.decode (.scalar value)).getD original
    let replayed := if (value == 0 && original == 0) = true then ops.copyPrimal original candidate
      else candidate
    ExecFloat.Binary.isFinite replayed = true ∧
      ExecFloat.Binary.toReal replayed = Model.roundAt format value := by
  intro ops candidate replayed
  by_cases chosen : (value == 0 && original == 0) = true
  · simp only [Bool.and_eq_true, beq_iff_eq] at chosen
    obtain ⟨rfl, zero⟩ := chosen
    simp only [replayed, beq_self_eq_true, zero, Bool.and_self, ↓reduceIte, Rat.cast_zero,
      Model.roundAt_zero]
    exact ExecFloat.Binary.beq_zero_iff.1 zero
  · simp only [replayed, chosen, Bool.false_eq_true, ↓reduceIte, candidate, ops,
      configured_decode, Option.getD_some]
    exact configured_decode_rounding (plan := plan) (code := code) _ hformat hrange
      (configured_decode _)

/-- The rational coefficient of the configured zero literal is zero. -/
private theorem toRat_zero_getD : (ExecFloat.Binary.toRat? (0 : Value)).getD 0 = 0 := by
  exact_mod_cast (Model.cast_toRat_eq_toReal _).trans
    (ExecFloat.Binary.toReal_zero (plan := plan) (code := code))

/-! ## Weight normalization -/

/-- Finite nonnegative weights `w` with a positive exact total, normalized to `y` either as the
ordinary quotient by their finite nonzero left-to-right sum or as the exact weight rounded once,
give a finite `y` in `[0, 1]`. When the `n - 1` roundings of the sum stay below a factor of two,
`y` also has a mixed error against the exact weight. -/
private theorem normalizedWeight {n : Nat} (w : Fin n → Value) (y : Value)
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (w i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (w i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (w i)) (i : Fin n)
    (hcases : (y = w i / Fin.foldl n (fun acc j => acc + w j) 0 ∧
        ExecFloat.Binary.isFinite (Fin.foldl n (fun acc j => acc + w j) 0) = true ∧
        ExecFloat.Binary.isZero (Fin.foldl n (fun acc j => acc + w j) 0) = false) ∨
      (ExecFloat.Binary.isFinite y = true ∧
        ExecFloat.Binary.toReal y =
          Model.roundAt format (ExecFloat.Binary.toReal (w i) /
            ∑ j, ExecFloat.Binary.toReal (w j)))) :
    ExecFloat.Binary.isFinite y = true ∧ ExecFloat.Binary.toReal y ∈ Set.Icc 0 1 ∧
      ((1 + Model.unitRoundoffAt format) ^ (n - 1) < 2 →
        MixedError (ExecFloat.Binary.toReal y)
          (ExecFloat.Binary.toReal (w i) / ∑ j, ExecFloat.Binary.toReal (w j))
          ((1 + Model.unitRoundoffAt format) *
              (((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
                (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1))) +
            Model.unitRoundoffAt format)
          (Model.underflowErrorAt format)) := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have weight : ExecFloat.Binary.toReal (w i) / ∑ j, ExecFloat.Binary.toReal (w j) ∈
      Set.Icc 0 1 :=
    ⟨div_nonneg (hnonneg i) htotal.le,
      (div_le_one htotal).2 (Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i))⟩
  rcases hcases with ⟨rfl, finiteSum, nonzeroSum⟩ | ⟨finite, rounded⟩
  · have dominates : ExecFloat.Binary.toReal (w i) ≤
        ExecFloat.Binary.toReal (Fin.foldl n (fun acc j => acc + w j) 0) := by
      rw [Fin.foldl_eq_foldl_finRange] at finiteSum ⊢
      exact (ExecFloat.Binary.le_toReal_foldl_add finiteSum (fun j _ => hnonneg j)
        ExecFloat.Binary.toReal_zero.ge).2 i (List.mem_finRange i)
    have positive : 0 < ExecFloat.Binary.toReal (Fin.foldl n (fun acc j => acc + w j) 0) := by
      refine ((hnonneg i).trans dominates).lt_of_ne fun zero => ?_
      exact Bool.false_ne_true
        (nonzeroSum.symm.trans ((Model.isZero_eq_true_iff_toReal_eq_zero _ finiteSum).2 zero.symm))
    have quotient : ExecFloat.Binary.toReal (w i) /
        ExecFloat.Binary.toReal (Fin.foldl n (fun acc j => acc + w j) 0) ∈ Set.Icc 0 1 :=
      ⟨div_nonneg (hnonneg i) positive.le, (div_le_one positive).2 dominates⟩
    have finite : ExecFloat.Binary.isFinite
        (w i / Fin.foldl n (fun acc j => acc + w j) 0) = true := by
      have divided := Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hformat (hfinite i)
        finiteSum nonzeroSum ((abs_of_nonneg quotient.1).le.trans
          (quotient.2.trans (Model.one_le_toReal_posMaxFinite format)))
      rwa [← ExecFloat.Binary.toModel_hDiv] at divided
    refine ⟨finite, ExecFloat.Binary.toReal_div_eq_roundAt finiteSum finite ▸
      Model.roundAt_mem_Icc_zero_one format quotient, fun hlength => ?_⟩
    have denominator := ExecFloat.Binary.mixedError_toReal_fin_foldl_add_of_toReal_eq_zero
      (hformat := hformat) (by exact ExecFloat.Binary.toReal_zero)
      (fun _ => ExecFloat.Binary.isFinite_of_mem_finRange_scanl_add finiteSum) hfinite
      (fun j => MixedError.refl _) le_rfl hnonneg
    simp only [add_zero, mul_one, Finset.sum_const_zero, mul_zero] at denominator
    exact (ExecFloat.Binary.mixedError_toReal_div finiteSum finite
      (MixedError.refl _) denominator (by linarith)).mono (le_of_eq (by ring_nf)) (by simp)
  · refine ⟨finite, rounded ▸ Model.roundAt_mem_Icc_zero_one format weight, fun hlength => ?_⟩
    refine (ExecFloat.Binary.mixedError_toReal_of_eq_roundAt rounded).mono ?_ le_rfl
    have spread : 0 ≤ ((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
        (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1)) :=
      div_nonneg (sub_nonneg.2 (one_le_pow₀ (by linarith))) (by linarith)
    nlinarith

variable [Storage (ExecFloat (Configured.Family format code plan))]

/-- For finite nonnegative values with a positive exact total, each weight is either the ordinary
quotient by a finite nonzero denominator or the exact normalized weight rounded once. A
denominator that overflowed or absorbed a nonzero weight leads to the second case. -/
theorem normalizeWeights_getScalar {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i)) (i : Fin n) :
    ((Softmax.normalizeWeights values).getScalar i =
          values.getScalar i / Tensor.sum values ∧
        ExecFloat.Binary.isFinite (Tensor.sum values) = true ∧
        ExecFloat.Binary.isZero (Tensor.sum values) = false) ∨
      (ExecFloat.Binary.isFinite ((Softmax.normalizeWeights values).getScalar i) =
          true ∧
        ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) =
          Model.roundAt format (ExecFloat.Binary.toReal (values.getScalar i) /
            ∑ j, ExecFloat.Binary.toReal (values.getScalar j))) := by
  have total : ((∑ j, (ExecFloat.Binary.toRat? (values.getScalar j)).getD 0 : ℚ) : ℝ) =
      ∑ j, ExecFloat.Binary.toReal (values.getScalar j) := by
    simp only [Rat.cast_sum, cast_toRat_eq_toReal]
  unfold Softmax.normalizeWeights
  simp only [normalizeWeights_denominator, configured_supported hformat, Bool.not_true,
    Bool.false_eq_true, ↓reduceIte]
  split_ifs with keep
  · left
    simp only [Bool.and_eq_true, beq_iff_eq, bne, Bool.not_eq_true'] at keep
    obtain ⟨⟨-, flags⟩, nonzero⟩ := keep
    have finite := isFinite_of_addWithFlags_zero hformat flags
    refine ⟨by simp [div_def], finite, ?_⟩
    cases zero : ExecFloat.Binary.isZero (Tensor.sum values)
    · rfl
    · rw [ExecFloat.Binary.beq_zero_iff.2
        ⟨finite, (Model.isZero_eq_true_iff_toReal_eq_zero _ finite).1 zero⟩] at nonzero
      cases nonzero
  · right
    rw [configured_encode_of_isFinite ExecFloat.Binary.isFinite_zero, toRat_zero_getD,
      Option.bind_eq_bind, Option.bind_some]
    erw [foldl_encode_add _ (fun x => (ExecFloat.Binary.toRat? x).getD 0) values
      (fun i => configured_encode_of_isFinite (hfinite i))]
    rw [Option.bind_some, zero_add]
    have nonzero : (∑ j, (ExecFloat.Binary.toRat? (values.getScalar j)).getD 0) ≠ 0 := by
      intro h
      rw [h, Rat.cast_zero] at total
      linarith
    simp only [CoefficientTree.primal, beq_iff_eq, nonzero, ↓reduceIte, Option.pure_def,
      Option.getD_some, getScalar_ofFn, configured_encode_of_isFinite (hfinite i),
      CoefficientTree.div]
    have weight : ((((ExecFloat.Binary.toRat? (values.getScalar i)).getD 0 /
        ∑ j, (ExecFloat.Binary.toRat? (values.getScalar j)).getD 0 : ℚ)) : ℝ) =
        ExecFloat.Binary.toReal (values.getScalar i) /
          ∑ j, ExecFloat.Binary.toReal (values.getScalar j) := by
      rw [Rat.cast_div, cast_toRat_eq_toReal, total]
    have range : |(((ExecFloat.Binary.toRat? (values.getScalar i)).getD 0 /
        ∑ j, (ExecFloat.Binary.toRat? (values.getScalar j)).getD 0 : ℚ) : ℝ)| ≤
        Model.toReal (Model.posMaxFinite format) := by
      rw [weight, abs_of_nonneg (div_nonneg (hnonneg i) htotal.le)]
      exact ((div_le_one htotal).2 (Finset.single_le_sum (fun j _ => hnonneg j)
        (Finset.mem_univ i))).trans (Model.one_le_toReal_posMaxFinite format)
    exact (configured_replay_rounding _ _ hformat range).imp_right fun rounded =>
      rounded.trans (congrArg (Model.roundAt format) weight)

/-- The weights of `normalizeWeights` are `normalizedWeight` at the stored values. -/
private theorem normalizeWeights_weight {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i)) (i : Fin n) :
    ExecFloat.Binary.isFinite ((Softmax.normalizeWeights values).getScalar i) = true ∧
      ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) ∈ Set.Icc 0 1 ∧
      ((1 + Model.unitRoundoffAt format) ^ (n - 1) < 2 →
        MixedError (ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i))
          (ExecFloat.Binary.toReal (values.getScalar i) /
            ∑ j, ExecFloat.Binary.toReal (values.getScalar j))
          ((1 + Model.unitRoundoffAt format) *
              (((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
                (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1))) +
            Model.unitRoundoffAt format)
          (Model.underflowErrorAt format)) :=
  normalizedWeight values.getScalar _ hformat hfinite hnonneg htotal i (by
    simpa only [sum_eq_fin_foldl_getScalar] using
      normalizeWeights_getScalar values hformat hfinite hnonneg htotal i)

/-- Normalized finite nonnegative weights with a positive exact total are finite and lie in
`[0, 1]`, for every length and on both branches. -/
theorem normalizeWeights_mem_Icc {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i)) (i : Fin n) :
    ExecFloat.Binary.isFinite ((Softmax.normalizeWeights values).getScalar i) = true ∧
      ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) ∈
        Set.Icc 0 1 :=
  (normalizeWeights_weight values hformat hfinite hnonneg htotal i).imp_right And.left

/-- The finiteness of `normalizeWeights_mem_Icc`, in the form `roundoff` uses for
the finiteness of a weight. -/
@[roundoff_rule]
theorem isFinite_normalizeWeights {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i)) (i : Fin n) :
    ExecFloat.Binary.isFinite ((Softmax.normalizeWeights values).getScalar i) = true :=
  (normalizeWeights_mem_Icc values hformat hfinite hnonneg htotal i).1

/-- The weights of `normalizeWeights_mem_Icc` are nonnegative, in the form
`roundoff` uses for the sign of a weight. -/
@[roundoff_rule]
theorem normalizeWeights_nonneg {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i)) (i : Fin n) :
    0 ≤ ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) :=
  (normalizeWeights_mem_Icc values hformat hfinite hnonneg htotal i).2.1

/-- Normalized finite nonnegative weights with a positive exact total approximate the exact
normalized weights with a mixed error when the `n - 1` roundings of a left-to-right sum stay below
a factor of two. The replay rounds once, and the bound also covers the ordinary quotients by that
sum. -/
@[roundoff_rule]
theorem normalizeWeights_mixedError {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i))
    (hlength : (1 + Model.unitRoundoffAt format) ^ (n - 1) < 2) (i : Fin n) :
    MixedError
      (ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i))
      (ExecFloat.Binary.toReal (values.getScalar i) /
        ∑ j, ExecFloat.Binary.toReal (values.getScalar j))
      ((1 + Model.unitRoundoffAt format) *
          (((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
            (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1))) +
        Model.unitRoundoffAt format)
      (Model.underflowErrorAt format) :=
  (normalizeWeights_weight values hformat hfinite hnonneg htotal i).2.2 hlength

/-- Absolute form of `normalizeWeights_mixedError`, with the total written as a tensor sum, which
the absolute analysis of `roundoff` reads as a fold of the stored weights. -/
@[roundoff_rule]
theorem abs_normalizeWeights_sub_le {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < Tensor.sum (Tensor.map ExecFloat.Binary.toReal values))
    (hlength : (1 + Model.unitRoundoffAt format) ^ (n - 1) < 2) (i : Fin n) :
    |ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) -
        ExecFloat.Binary.toReal (values.getScalar i) /
          Tensor.sum (Tensor.map ExecFloat.Binary.toReal values)| ≤
      ((1 + Model.unitRoundoffAt format) *
            (((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
              (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1))) +
          Model.unitRoundoffAt format) *
        |ExecFloat.Binary.toReal (values.getScalar i) /
          Tensor.sum (Tensor.map ExecFloat.Binary.toReal values)| +
        Model.underflowErrorAt format := by
  simp only [Tensor.sum_vector, getScalar_map] at htotal ⊢
  exact (normalizeWeights_mixedError values hformat hfinite hnonneg htotal hlength i).bound

/-- Under the conditions of `normalizeWeights_mixedError`, the mass defect of the normalized
weights is at most their relative error plus `n` underflow errors. -/
theorem abs_sum_normalizeWeights_sub_one_le {n : Nat} (values : Tensor Value [n])
    (hformat : format.isIEEE = true)
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (values.getScalar i) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (values.getScalar i))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (values.getScalar i))
    (hlength : (1 + Model.unitRoundoffAt format) ^ (n - 1) < 2) :
    |∑ i, ExecFloat.Binary.toReal ((Softmax.normalizeWeights values).getScalar i) - 1| ≤
      (1 + Model.unitRoundoffAt format) *
          (((1 + Model.unitRoundoffAt format) ^ (n - 1) - 1) /
            (2 - (1 + Model.unitRoundoffAt format) ^ (n - 1))) +
        Model.unitRoundoffAt format + n * Model.underflowErrorAt format :=
  abs_sum_sub_one_le
    (fun i => normalizeWeights_mixedError values hformat hfinite hnonneg htotal hlength i)
    (fun i => div_nonneg (hnonneg i) htotal.le)
    (by rw [← Finset.sum_div, div_self htotal.ne'])

/-! ## Softmax pullback -/

/-- The replay forms the centered contraction exactly in the stored weights and the upstream
coefficients. -/
theorem Softmax.vecBackwardCoefficients?_eq {n : Nat} (weights : Tensor Value [n])
    (upstream : Fin n → ℚ) (origin : ℚ)
    (hweights : ∀ i, ExecFloat.Binary.isFinite (weights.getScalar i) = true) :
    Softmax.vecBackwardCoefficients? weights
        (fun i => some (.scalar (upstream i))) (some (.scalar origin)) =
      some fun i => some (.scalar ((ExecFloat.Binary.toRat? (weights.getScalar i)).getD 0 *
        ((upstream i - origin) - ∑ j, (upstream j - origin) *
          (ExecFloat.Binary.toRat? (weights.getScalar j)).getD 0))) := by
  have total (indices : List (Fin n)) (start : ℚ) :
      indices.foldl (fun accumulated i => do
        let total ← accumulated
        let weight ← @QuotientArithmetic.encode Value
          (QuotientArithmetic.configured (format := format) (plan := plan) (code := code))
          (weights.getScalar i)
        let gradient ← some (Coefficients.scalar (upstream i))
        pure (CoefficientTree.add total (CoefficientTree.mul
          (CoefficientTree.sub gradient (.scalar origin)) weight))) (some (.scalar start)) =
        some (.scalar (start + (indices.map fun j => (upstream j - origin) *
          (ExecFloat.Binary.toRat? (weights.getScalar j)).getD 0).sum)) := by
    induction indices generalizing start with
    | nil => simp
    | cons i indices ih =>
        simp only [List.foldl_cons, List.map_cons, List.sum_cons,
          configured_encode_of_isFinite (hweights i)]
        exact (ih _).trans (by rw [add_assoc])
  unfold Softmax.vecBackwardCoefficients?
  dsimp only
  rw [Option.bind_eq_bind, Option.bind_some,
    configured_encode_of_isFinite ExecFloat.Binary.isFinite_zero, toRat_zero_getD, Option.bind_some]
  refine (congrArg (Option.bind · _) (total _ 0)).trans ?_
  rw [zero_add, Option.bind_some, Option.pure_def]
  congr 1
  funext i
  simp [configured_encode_of_isFinite (hweights i), CoefficientTree.mul,
    CoefficientTree.sub, Fin.sum_univ_def]

/-- A replayed pullback coordinate within the largest finite magnitude is its exact coefficient
rounded once. -/
theorem replayVecBackward_getScalar {n : Nat} (weights ordinary : Tensor Value [n])
    (flags : Nat) (upstream : Fin n → ℚ) (origin : ℚ) (hformat : format.isIEEE = true)
    (hweights : ∀ i, ExecFloat.Binary.isFinite (weights.getScalar i) = true) (i : Fin n)
    (hrange : |((((ExecFloat.Binary.toRat? (weights.getScalar i)).getD 0 *
        ((upstream i - origin) - ∑ j, (upstream j - origin) *
          (ExecFloat.Binary.toRat? (weights.getScalar j)).getD 0) : ℚ)) : ℝ)| ≤
        Model.toReal (Model.posMaxFinite format)) :
    let replayed := ((Softmax.replayVecBackward? weights ordinary flags
      (fun i => some (.scalar (upstream i))) (some (.scalar origin))).getD ordinary).getScalar i
    ExecFloat.Binary.isFinite replayed = true ∧
      ExecFloat.Binary.toReal replayed =
        Model.roundAt format ((((ExecFloat.Binary.toRat? (weights.getScalar i)).getD 0 *
          ((upstream i - origin) - ∑ j, (upstream j - origin) *
            (ExecFloat.Binary.toRat? (weights.getScalar j)).getD 0) : ℚ)) : ℝ) := by
  unfold Softmax.replayVecBackward?
  dsimp only
  rw [Softmax.vecBackwardCoefficients?_eq weights upstream origin hweights, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, Option.getD_some, getScalar_ofFn]
  exact configured_replay_rounding _ _ hformat hrange

/-- The pullback's replay from the encoded upstream values, with its coefficient read in reals. -/
private theorem replayVecBackward_ofFn_getScalar {n : Nat}
    (weights ordinary : Tensor Value [n]) (flags : Nat) (gradient : Fin n → Value) (anchor : Value)
    (hformat : format.isIEEE = true)
    (hweights : ∀ j, ExecFloat.Binary.isFinite (weights.getScalar j) = true)
    (hgradient : ∀ j, ExecFloat.Binary.isFinite (gradient j) = true)
    (hanchor : ExecFloat.Binary.isFinite anchor = true) (i : Fin n)
    (hrange : |ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
          ∑ j, (ExecFloat.Binary.toReal (gradient j) - ExecFloat.Binary.toReal anchor) *
            ExecFloat.Binary.toReal (weights.getScalar j))| ≤
        Model.toReal (Model.posMaxFinite format)) :
    let replayed := ((Softmax.replayVecBackward? weights ordinary flags
      (fun j => QuotientArithmetic.encode (gradient j))
      (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i
    ExecFloat.Binary.isFinite replayed = true ∧
      ExecFloat.Binary.toReal replayed =
        Model.roundAt format (ExecFloat.Binary.toReal (weights.getScalar i) *
          ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
            ∑ j, (ExecFloat.Binary.toReal (gradient j) - ExecFloat.Binary.toReal anchor) *
              ExecFloat.Binary.toReal (weights.getScalar j))) := by
  simp only [configured_encode_of_isFinite (hgradient _), configured_encode_of_isFinite hanchor]
  have coefficient : ((((ExecFloat.Binary.toRat? (weights.getScalar i)).getD 0 *
      (((ExecFloat.Binary.toRat? (gradient i)).getD 0 -
          (ExecFloat.Binary.toRat? anchor).getD 0) -
        ∑ j, ((ExecFloat.Binary.toRat? (gradient j)).getD 0 -
          (ExecFloat.Binary.toRat? anchor).getD 0) *
          (ExecFloat.Binary.toRat? (weights.getScalar j)).getD 0) : ℚ)) : ℝ) =
      ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
          ∑ j, (ExecFloat.Binary.toReal (gradient j) - ExecFloat.Binary.toReal anchor) *
            ExecFloat.Binary.toReal (weights.getScalar j)) := by
    simp only [Rat.cast_mul, Rat.cast_sub, Rat.cast_sum, cast_toRat_eq_toReal]
  exact (replayVecBackward_getScalar weights _ _ _ _ hformat hweights i
    (coefficient ▸ hrange)).imp_right fun rounded =>
      rounded.trans (congrArg (Model.roundAt format) coefficient)

/-- Absolute form of the pullback replay, with the contraction written as a tensor sum, which the
absolute analysis of `roundoff` reads as a fold of the stored weights and upstream values. -/
@[roundoff_rule]
theorem abs_replayVecBackward_sub_le {n : Nat}
    (weights ordinary gradient : Tensor Value [n]) (flags : Nat) (anchor : Value)
    (hformat : format.isIEEE = true)
    (hweights : ∀ j, ExecFloat.Binary.isFinite (weights.getScalar j) = true)
    (hgradient : ∀ j, ExecFloat.Binary.isFinite (gradient.getScalar j) = true)
    (hanchor : ExecFloat.Binary.isFinite anchor = true) (i : Fin n)
    (hrange : |ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight) gradient weights))| ≤
        Model.toReal (Model.posMaxFinite format)) :
    |ExecFloat.Binary.toReal (((Softmax.replayVecBackward? weights ordinary flags
        (fun j => QuotientArithmetic.encode (gradient.getScalar j))
        (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) -
      ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight) gradient weights))| ≤
      Model.halfUlpAt format (ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight)
              gradient weights))) := by
  simp only [Tensor.sum_vector, getScalar_zipWith] at hrange ⊢
  rw [(replayVecBackward_ofFn_getScalar weights ordinary flags gradient.getScalar anchor hformat
    hweights hgradient hanchor i hrange).2]
  exact Model.abs_roundAt_sub_le _ _

/-- Pullback replay for upstream values given coordinate by coordinate, such as the reads of one
row of a larger tensor. For a stored vector, the absolute analysis tries
`abs_replayVecBackward_sub_le` first. -/
@[roundoff_rule]
theorem abs_replayVecBackward_ofFn_sub_le {n : Nat}
    (weights ordinary : Tensor Value [n]) (flags : Nat) (gradient : Fin n → Value) (anchor : Value)
    (hformat : format.isIEEE = true)
    (hweights : ∀ j, ExecFloat.Binary.isFinite (weights.getScalar j) = true)
    (hgradient : ∀ j, ExecFloat.Binary.isFinite (gradient j) = true)
    (hanchor : ExecFloat.Binary.isFinite anchor = true) (i : Fin n)
    (hrange : |ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight)
              (Tensor.ofFn gradient) weights))| ≤
        Model.toReal (Model.posMaxFinite format)) :
    |ExecFloat.Binary.toReal (((Softmax.replayVecBackward? weights ordinary flags
        (fun j => QuotientArithmetic.encode (gradient j))
        (QuotientArithmetic.encode anchor)).getD ordinary).getScalar i) -
      ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight)
              (Tensor.ofFn gradient) weights))| ≤
      Model.halfUlpAt format (ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient i) - ExecFloat.Binary.toReal anchor) -
          Tensor.sum (zipWith (fun upstream weight => (ExecFloat.Binary.toReal upstream -
            ExecFloat.Binary.toReal anchor) * ExecFloat.Binary.toReal weight)
              (Tensor.ofFn gradient) weights))) := by
  simp only [Tensor.sum_vector, getScalar_zipWith, getScalar_ofFn] at hrange ⊢
  rw [(replayVecBackward_ofFn_getScalar weights ordinary flags gradient anchor hformat hweights
    hgradient hanchor i hrange).2]
  exact Model.abs_roundAt_sub_le _ _

/-- Either the pullback keeps its ordinary result, and then every coordinate is finite, or a
coordinate whose exact replay coefficient lies within the largest finite magnitude is that
coefficient rounded once. The replay applies even when an ordinary intermediate overflowed. -/
theorem softmaxVecBackward_getScalar {n : Nat}
    (weights gradient : Tensor Value [n]) (anchor : Value)
    (hformat : format.isIEEE = true)
    (hweights : ∀ j, ExecFloat.Binary.isFinite (weights.getScalar j) = true)
    (hgradient : ∀ j, ExecFloat.Binary.isFinite (gradient.getScalar j) = true)
    (hanchor : ExecFloat.Binary.isFinite anchor = true) (i : Fin n)
    (hrange : |ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
          ∑ j, (ExecFloat.Binary.toReal (gradient.getScalar j) - ExecFloat.Binary.toReal anchor) *
            ExecFloat.Binary.toReal (weights.getScalar j))| ≤
        Model.toReal (Model.posMaxFinite format)) :
    (Softmax.vecBackward weights gradient anchor =
        (weights * ((gradient - Tensor.full _ anchor) -
          Tensor.full _ (Tensor.sum ((gradient - Tensor.full _ anchor) * weights))))
              ∧
      ∀ j, ExecFloat.Binary.isFinite
        ((Softmax.vecBackward weights gradient anchor).getScalar j) = true) ∨
    (ExecFloat.Binary.isFinite
        ((Softmax.vecBackward weights gradient anchor).getScalar i) = true ∧
      ExecFloat.Binary.toReal
          ((Softmax.vecBackward weights gradient anchor).getScalar i) =
        Model.roundAt format (ExecFloat.Binary.toReal (weights.getScalar i) *
          ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
            ∑ j, (ExecFloat.Binary.toReal (gradient.getScalar j) - ExecFloat.Binary.toReal anchor) *
              ExecFloat.Binary.toReal (weights.getScalar j)))) := by
  unfold Softmax.vecBackward
  simp only [configured_supported hformat, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  split_ifs with keep
  · left
    refine ⟨rfl, fun j => ?_⟩
    simp only [Bool.not_eq_true', List.any_eq_false, bne_iff_ne, ne_eq, Decidable.not_not] at keep
    exact isFinite_of_addWithFlags_zero hformat
      (keep j (List.mem_finRange j))
  · exact .inr (replayVecBackward_ofFn_getScalar weights _ _ gradient.getScalar anchor hformat
      hweights hgradient hanchor i hrange)

/-- A replayed pullback coordinate approximates the exact softmax VJP `p i * (g i - ∑ j, p j * g j)`
with the rounding error of one operation and the propagated weight errors `e`. A kept ordinary
pullback is finite, and the ordinary analysis bounds its error. -/
theorem Softmax.vecBackward_mixedError {n : Nat}
    (weights gradient : Tensor Value [n]) (anchor : Value)
    (p e : Fin n → ℝ) (hformat : format.isIEEE = true)
    (hweights : ∀ j, ExecFloat.Binary.isFinite (weights.getScalar j) = true)
    (hgradient : ∀ j, ExecFloat.Binary.isFinite (gradient.getScalar j) = true)
    (hanchor : ExecFloat.Binary.isFinite anchor = true) (hp : ∑ j, p j = 1)
    (he : ∀ j, |ExecFloat.Binary.toReal (weights.getScalar j) - p j| ≤ e j) (i : Fin n)
    (hrange : |ExecFloat.Binary.toReal (weights.getScalar i) *
        ((ExecFloat.Binary.toReal (gradient.getScalar i) - ExecFloat.Binary.toReal anchor) -
          ∑ j, (ExecFloat.Binary.toReal (gradient.getScalar j) - ExecFloat.Binary.toReal anchor) *
            ExecFloat.Binary.toReal (weights.getScalar j))| ≤
        Model.toReal (Model.posMaxFinite format)) :
    (Softmax.vecBackward weights gradient anchor =
        (weights * ((gradient - Tensor.full _ anchor) -
          Tensor.full _ (Tensor.sum ((gradient - Tensor.full _ anchor) * weights))))
              ∧
      ∀ j, ExecFloat.Binary.isFinite
        ((Softmax.vecBackward weights gradient anchor).getScalar j) = true) ∨
    (ExecFloat.Binary.isFinite
        ((Softmax.vecBackward weights gradient anchor).getScalar i) = true ∧
      MixedError
        (ExecFloat.Binary.toReal
          ((Softmax.vecBackward weights gradient anchor).getScalar i))
        (p i * (ExecFloat.Binary.toReal (gradient.getScalar i) -
          ∑ j, p j * ExecFloat.Binary.toReal (gradient.getScalar j)))
        (Model.unitRoundoffAt format)
        ((1 + Model.unitRoundoffAt format) *
            (e i * (|ExecFloat.Binary.toReal (gradient.getScalar i) -
                  ExecFloat.Binary.toReal anchor| +
                ∑ j, |ExecFloat.Binary.toReal (gradient.getScalar j) -
                  ExecFloat.Binary.toReal anchor| *
                  |ExecFloat.Binary.toReal (weights.getScalar j)|) +
              |p i| * ∑ j, e j *
                |ExecFloat.Binary.toReal (gradient.getScalar j) - ExecFloat.Binary.toReal anchor|) +
          Model.underflowErrorAt format)) := by
  rcases softmaxVecBackward_getScalar weights gradient anchor hformat hweights hgradient hanchor i
    hrange with kept | ⟨finite, rounded⟩
  · exact .inl kept
  · refine .inr ⟨finite, ?_⟩
    exact (ExecFloat.Binary.mixedError_toReal_of_eq_roundAt rounded).trans_of_abs_sub_le
      (abs_softmaxVecBackward_coefficient_sub_le _ p e
        (fun j => ExecFloat.Binary.toReal (gradient.getScalar j)) (ExecFloat.Binary.toReal anchor)
        hp he i)

end Configured

section Native

open ExecFloat.Binary (ofFloat32)
open Float.Model (UnpackedFloat)

/-! ## Weight normalization at native `Float32` -/

/-- A finite native `Float32` sum has finite operands. -/
private theorem isFinite_of_isFinite_add_float32 {x y : Float32} (h : (x + y).isFinite = true) :
    x.isFinite = true ∧ y.isFinite = true := by
  change (Float32.Model.pack (UnpackedFloat.add _ x.toModel.unpack
    y.toModel.unpack)).unpack.isFinite = true at h
  change x.toModel.unpack.isFinite = true ∧ y.toModel.unpack.isFinite = true
  generalize x.toModel.unpack = u at h ⊢
  generalize y.toModel.unpack = v at h ⊢
  cases u <;> cases v <;> simp only [UnpackedFloat.add] at h <;> (try split_ifs at h) <;>
    simp_all [UnpackedFloat.isFinite, Float32.Model.unpack, Float32.Model.pack]

/-- A native range check of `z` that raises no flag certifies that `z` is finite. -/
private theorem isFinite_of_addSubFlags_eq_zero_float32 {z : Float32}
    (h : NativeFormat.addSubFlags NativeFormat.zeroFlag z = 0) : z.isFinite = true := by
  unfold NativeFormat.addSubFlags at h
  split_ifs at h with range
  · have hlt : z < NativeFormat.minNormal := by
      by_contra hn; simp [hn] at range
    have hgt : NativeFormat.negMinNormal < z := by
      by_contra hn; simp [hn] at range
    have hm : (NativeFormat.minNormal : Float32).toModel.unpack.isFinite = true := by decide
    have hn : (NativeFormat.negMinNormal : Float32).toModel.unpack.isFinite = true := by decide
    change (z.toModel.unpack.compare (NativeFormat.minNormal : Float32).toModel.unpack ==
      some .lt) = true at hlt
    change ((NativeFormat.negMinNormal : Float32).toModel.unpack.compare z.toModel.unpack ==
      some .lt) = true at hgt
    change z.toModel.unpack.isFinite = true
    generalize (NativeFormat.minNormal : Float32).toModel.unpack = m at hm hlt
    generalize (NativeFormat.negMinNormal : Float32).toModel.unpack = n at hn hgt
    generalize z.toModel.unpack = u at hlt hgt ⊢
    cases u with
    | infinity sign =>
        cases sign <;> cases m <;> cases n <;>
          simp_all [UnpackedFloat.isFinite, UnpackedFloat.compare]
    | notANumber => simp [UnpackedFloat.compare] at hlt
    | _ => rfl
  · unfold NativeFormat.nonfiniteFlag at h
    have hbeq : ((z - z) == (z - z)) = true := by
      cases hb : (z - z == z - z)
      · simp [hb] at h
      · rfl
    change (Float32.Model.pack (UnpackedFloat.sub _ z.toModel.unpack z.toModel.unpack)).unpack.beq
      (Float32.Model.pack (UnpackedFloat.sub _ z.toModel.unpack
        z.toModel.unpack)).unpack = true at hbeq
    change z.toModel.unpack.isFinite = true
    generalize z.toModel.unpack = u at hbeq ⊢
    cases u with
    | infinity sign =>
        cases sign <;> simp_all [UnpackedFloat.sub, Float32.Model.unpack, Float32.Model.pack,
          UnpackedFloat.beq, UnpackedFloat.compare]
    | notANumber =>
        simp_all [UnpackedFloat.sub, Float32.Model.unpack, Float32.Model.pack,
          UnpackedFloat.beq, UnpackedFloat.compare]
    | _ => rfl

/-- A native range check `x + 0` that raises no flag certifies that the import of `x` is finite. -/
private theorem isFinite_ofFloat32_of_addWithFlags_zero {x : Float32}
    (hflags : (QuotientArithmetic.addWithFlags x 0).2 = 0) :
    ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true := by
  rw [ExecFloat.Binary.isFinite_ofFloat32]
  exact (isFinite_of_isFinite_add_float32 (isFinite_of_addSubFlags_eq_zero_float32 hflags)).1

/-- A native value equal to zero has a finite import. -/
private theorem isFinite_ofFloat32_of_beq_zero {x : Float32} (h : (x == 0) = true) :
    ExecFloat.Binary.isFinite (ofFloat32 x : Binary32) = true := by
  rw [ExecFloat.Binary.isFinite_ofFloat32]
  change x.toModel.unpack.beq (0 : Float32).toModel.unpack = true at h
  change x.toModel.unpack.isFinite = true
  have hz : (0 : Float32).toModel.unpack.isFinite = true := by decide
  generalize (0 : Float32).toModel.unpack = z at h hz
  generalize x.toModel.unpack = u at h ⊢
  cases u with
  | infinity sign =>
      cases sign <;> cases z <;>
        simp_all [UnpackedFloat.beq, UnpackedFloat.compare, UnpackedFloat.isFinite]
  | notANumber => simp [UnpackedFloat.beq, UnpackedFloat.compare] at h
  | _ => rfl

/-- A finite native left-to-right sum of finite terms has a finite start and imports as the
left-to-right sum of the imports. -/
private theorem ofFloat32_foldl_add {ι : Type} (l : List ι) (term : ι → Float32) (seed : Float32)
    (hterm : ∀ i ∈ l, (term i).isFinite = true)
    (hsum : (l.foldl (fun acc i => acc + term i) seed).isFinite = true) :
    seed.isFinite = true ∧ (ofFloat32 (l.foldl (fun acc i => acc + term i) seed) : Binary32) =
      l.foldl (fun acc i => acc + ofFloat32 (term i)) (ofFloat32 seed : Binary32) := by
  induction l generalizing seed with
  | nil => exact ⟨hsum, rfl⟩
  | cons i l ih =>
      simp only [List.foldl_cons] at hsum ⊢
      obtain ⟨hstep, equal⟩ := ih _ (fun j hj => hterm j (List.mem_cons_of_mem _ hj)) hsum
      have hseed := (isFinite_of_isFinite_add_float32 hstep).1
      refine ⟨hseed, equal.trans ?_⟩
      rw [ExecFloat.Binary.ofFloat32_add_of_isFinite _ _ hseed (hterm i List.mem_cons_self)]

/-- A natively replayed weight within the largest finite binary32 magnitude is finite and is its
coefficient rounded once to binary32. -/
private theorem native_replay_rounding (value : ℚ) (original : Float32)
    (hrange : |(value : ℝ)| ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary32)) :
    let replayed : Float32 := if (value == 0 && original == 0) = true then
      QuotientArithmetic.copyPrimal original (HostFloat.ofRat value : Float32)
      else HostFloat.ofRat value
    ExecFloat.Binary.isFinite (ofFloat32 replayed : Binary32) = true ∧
      ExecFloat.Binary.toReal (ofFloat32 replayed : Binary32) =
        Model.roundAt FloatFormat.binary32 value := by
  intro replayed
  have finite : ExecFloat.Binary.isFinite (ofFloat32 replayed : Binary32) = true := by
    by_cases zero : (value == 0 && original == 0) = true
    · simp only [replayed, zero, ↓reduceIte]
      exact isFinite_ofFloat32_of_beq_zero (Bool.and_eq_true_iff.mp zero).2
    · simp only [replayed, zero, Bool.false_eq_true, ↓reduceIte]
      refine (ofFloat32_hostOfRat value).1.trans ?_
      unfold ExecFloat.Binary.isFinite
      rw [ExecFloat.Binary.toModel_ofRat]
      exact Model.isFinite_ofRat _ (by decide) hrange
  exact ⟨finite, toReal_replaySelect_float32 value original finite⟩

/-- For native values of finite nonnegative import with a positive exact total, each weight is
either the ordinary quotient by a finite nonzero denominator or the exact normalized weight of the
imports rounded once to binary32. -/
theorem ofFloat32_normalizeWeights_getScalar {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (i : Fin n) :
    ((Softmax.normalizeWeights values).getScalar i = values.getScalar i / Tensor.sum values ∧
        ExecFloat.Binary.isFinite (ofFloat32 (Tensor.sum values) : Binary32) = true ∧
        (Tensor.sum values != 0) = true) ∨
      (ExecFloat.Binary.isFinite
          (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) = true ∧
        ExecFloat.Binary.toReal
            (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) =
          Model.roundAt FloatFormat.binary32
            (ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32) /
              ∑ j, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar j) : Binary32))) := by
  have total : ((∑ j, (Model.toRat? (HostFloat.toModel (values.getScalar j))).getD 0 : ℚ) : ℝ) =
      ∑ j, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar j) : Binary32) := by
    simp only [Rat.cast_sum, cast_toRat_hostToModel_float32]
  have zeroRat : (Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0 = 0 := by
    have h : (((Model.toRat? (HostFloat.toModel (0 : Float32))).getD 0 : ℚ) : ℝ) = 0 := by
      rw [cast_toRat_hostToModel_float32, ofFloat32_zero, ExecFloat.Binary.toReal_zero]
    exact_mod_cast h
  have zeroFinite : ExecFloat.Binary.isFinite (ofFloat32 (0 : Float32) : Binary32) = true := by
    rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero
  unfold Softmax.normalizeWeights
  simp only [normalizeWeights_denominator]
  split_ifs with unsupported keep
  · cases unsupported
  · left
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at keep
    obtain ⟨⟨-, flags⟩, nonzero⟩ := keep
    exact ⟨by simp [div_def], isFinite_ofFloat32_of_addWithFlags_zero flags, nonzero⟩
  · right
    have sum := foldl_encode_add (QuotientArithmetic.encode (α := Float32))
      (fun x => (Model.toRat? (HostFloat.toModel x)).getD 0) values
      (fun i => native_encode_of_isFinite_float32 (hfinite i)) 0
    rw [native_encode_of_isFinite_float32 zeroFinite, zeroRat]
    simp only [Option.bind_eq_bind, Option.bind_some] at sum ⊢
    erw [sum]
    rw [Option.bind_some, zero_add]
    have nonzero : (∑ j, (Model.toRat? (HostFloat.toModel (values.getScalar j))).getD 0) ≠ 0 := by
      intro h
      rw [h, Rat.cast_zero] at total
      linarith
    simp only [CoefficientTree.primal, beq_iff_eq, nonzero, ↓reduceIte, Option.pure_def,
      Option.getD_some, getScalar_ofFn, native_encode_of_isFinite_float32 (hfinite i),
      CoefficientTree.div, native_decode_float32]
    have weight : ((((Model.toRat? (HostFloat.toModel (values.getScalar i))).getD 0 /
        ∑ j, (Model.toRat? (HostFloat.toModel (values.getScalar j))).getD 0 : ℚ)) : ℝ) =
        ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32) /
          ∑ j, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar j) : Binary32) := by
      rw [Rat.cast_div, cast_toRat_hostToModel_float32, total]
    have range : |(((Model.toRat? (HostFloat.toModel (values.getScalar i))).getD 0 /
        ∑ j, (Model.toRat? (HostFloat.toModel (values.getScalar j))).getD 0 : ℚ) : ℝ)| ≤
        Model.toReal (Model.posMaxFinite FloatFormat.binary32) := by
      rw [weight, abs_of_nonneg (div_nonneg (hnonneg i) htotal.le)]
      exact ((div_le_one htotal).2 (Finset.single_le_sum (fun j _ => hnonneg j)
        (Finset.mem_univ i))).trans (Model.one_le_toReal_posMaxFinite _)
    have := native_replay_rounding _ ((values / Tensor.full [n] (Tensor.sum values)).getScalar i)
      range
    exact ⟨this.1, this.2.trans (congrArg (Model.roundAt FloatFormat.binary32) weight)⟩

/-- The weights of `normalizeWeights` at native `Float32` import as `normalizedWeight` at the
imports of the values: finite, in `[0, 1]` and, when the `n - 1` roundings of the sum stay below a
factor of two, with a mixed error against the exact weights of the imports. -/
theorem ofFloat32_normalizeWeights_weight {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (i : Fin n) :
    ExecFloat.Binary.isFinite
        (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) = true ∧
      ExecFloat.Binary.toReal
          (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) ∈ Set.Icc 0 1 ∧
      ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) < 2 →
        MixedError (ExecFloat.Binary.toReal
            (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32))
          (ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32) /
            ∑ j, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar j) : Binary32))
          ((1 + Model.unitRoundoffAt FloatFormat.binary32) *
              (((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) - 1) /
                (2 - (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1))) +
            Model.unitRoundoffAt FloatFormat.binary32)
          (Model.underflowErrorAt FloatFormat.binary32)) := by
  have native : ∀ j, (values.getScalar j).isFinite = true := fun j =>
    (ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans (hfinite j)
  refine normalizedWeight (fun j => (ofFloat32 (values.getScalar j) : Binary32)) _ (by decide)
    hfinite hnonneg htotal i ?_
  rcases ofFloat32_normalizeWeights_getScalar values hfinite hnonneg htotal i with
    ⟨equal, finiteSum, nonzero⟩ | rounded
  · left
    have nativeSum := (ExecFloat.Binary.isFinite_ofFloat32 _).symm.trans finiteSum
    have sumEq : (ofFloat32 (Tensor.sum values) : Binary32) =
        Fin.foldl n (fun acc j => acc + (ofFloat32 (values.getScalar j) : Binary32)) 0 := by
      rw [sum_eq_fin_foldl_getScalar, Fin.foldl_eq_foldl_finRange] at nativeSum ⊢
      rw [(ofFloat32_foldl_add (List.finRange n) values.getScalar 0 (fun j _ => native j)
        nativeSum).2, ofFloat32_zero, Fin.foldl_eq_foldl_finRange]
    have zeroFinite : ExecFloat.Binary.isFinite (ofFloat32 (0 : Float32) : Binary32) = true := by
      rw [ofFloat32_zero]; exact ExecFloat.Binary.isFinite_zero
    have nonzeroReal : ExecFloat.Binary.toReal (ofFloat32 (Tensor.sum values) : Binary32) ≠ 0 := by
      intro zero
      have equalZero := beq_eq_decide_toReal_eq_ofFloat32 finiteSum zeroFinite
      rw [ofFloat32_zero, ExecFloat.Binary.toReal_zero, zero] at equalZero
      simp [bne, equalZero] at nonzero
    refine ⟨?_, ?_, ?_⟩
    · rw [equal, ExecFloat.Binary.ofFloat32_div_of_isFinite _ _ (native i) nativeSum, sumEq]
      rfl
    · rwa [sumEq] at finiteSum
    · have zeroIff := ExecFloat.Binary.isZero_eq_true_iff_toReal_eq_zero finiteSum
      rw [sumEq] at zeroIff nonzeroReal
      exact Bool.eq_false_iff.mpr fun h => nonzeroReal (zeroIff.1 h)
  · exact Or.inr rounded

/-- The finiteness of `ofFloat32_normalizeWeights_weight`, in the form `roundoff` uses for the
finiteness of a weight. -/
@[roundoff_rule]
theorem isFinite_ofFloat32_normalizeWeights {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (i : Fin n) :
    ExecFloat.Binary.isFinite
      (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) = true :=
  (ofFloat32_normalizeWeights_weight values hfinite hnonneg htotal i).1

/-- The weights of `ofFloat32_normalizeWeights_weight` are nonnegative, in the form `roundoff`
uses for the sign of a weight. -/
@[roundoff_rule]
theorem ofFloat32_normalizeWeights_nonneg {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (i : Fin n) :
    0 ≤ ExecFloat.Binary.toReal
      (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) :=
  (ofFloat32_normalizeWeights_weight values hfinite hnonneg htotal i).2.1.1

/-- Absolute form of the mixed error of `ofFloat32_normalizeWeights_weight`, with the total written
as a tensor sum, which the absolute analysis of `roundoff` reads as a fold of the stored weights. -/
@[roundoff_rule]
theorem abs_ofFloat32_normalizeWeights_sub_le {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < Tensor.sum
      (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32)) values))
    (hlength : (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) < 2) (i : Fin n) :
    |ExecFloat.Binary.toReal
          (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) -
        ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32) /
          Tensor.sum (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32))
            values)| ≤
      ((1 + Model.unitRoundoffAt FloatFormat.binary32) *
            (((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) - 1) /
              (2 - (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1))) +
          Model.unitRoundoffAt FloatFormat.binary32) *
        |ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32) /
          Tensor.sum (Tensor.map (fun v => ExecFloat.Binary.toReal (ofFloat32 v : Binary32))
            values)| +
        Model.underflowErrorAt FloatFormat.binary32 := by
  simp only [Tensor.sum_vector, getScalar_map] at htotal ⊢
  exact ((ofFloat32_normalizeWeights_weight values hfinite hnonneg htotal i).2.2 hlength).bound

/-- Under the conditions of `ofFloat32_normalizeWeights_weight`, the mass defect of the imported
normalized weights is at most their relative error plus `n` underflow errors. -/
theorem abs_sum_ofFloat32_normalizeWeights_sub_one_le {_ : Storage Float32} {n : Nat}
    (values : Tensor Float32 [n])
    (hfinite : ∀ i, ExecFloat.Binary.isFinite (ofFloat32 (values.getScalar i) : Binary32) = true)
    (hnonneg : ∀ i, 0 ≤ ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (htotal : 0 < ∑ i, ExecFloat.Binary.toReal (ofFloat32 (values.getScalar i) : Binary32))
    (hlength : (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) < 2) :
    |∑ i, ExecFloat.Binary.toReal
          (ofFloat32 ((Softmax.normalizeWeights values).getScalar i) : Binary32) - 1| ≤
      (1 + Model.unitRoundoffAt FloatFormat.binary32) *
          (((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1) - 1) /
            (2 - (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ (n - 1))) +
        Model.unitRoundoffAt FloatFormat.binary32 +
          n * Model.underflowErrorAt FloatFormat.binary32 :=
  abs_sum_sub_one_le
    (fun i => (ofFloat32_normalizeWeights_weight values hfinite hnonneg htotal i).2.2 hlength)
    (fun i => div_nonneg (hnonneg i) htotal.le)
    (by rw [← Finset.sum_div, div_self htotal.ne'])

end Native

end TorchLean.Roundoff

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Layers.Dropout
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Loss
public import TorchLean.Tensor.Layers.Softmax
public import TorchLean.Tensor.ConfiguredBinary
public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Einops.Elab.Transform
public meta import TorchLean.Tensor.Tactic.Einops.Report
public import FloatLib.Numerics.Enclosure.Elementary.Runtime
public import TorchLean.Tensor.Context.Real
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Real
public import FloatLib.Numerics.MixedError.Basic
public import TorchLean.Verify.RuntimeApprox.Constants
public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.NF.CROWN
public import TorchLean.Verify.NumericalCertificate
public import TorchLean.Verify.Floats.IEEE754.Expressions
public import TorchLean.Verify.RuntimeApprox.NF.Attention
public import TorchLean.Verify.RuntimeApprox.NF.Convolution
public import TorchLean.Verify.RuntimeApprox.NF.EndToEnd
public import TorchLean.Verify.RuntimeApprox.NF.Normalization
public import TorchLean.Verify.RuntimeApprox.NF.Optimizers
public import TorchLean.Verify.RuntimeApprox.NF.ReductionOps
public import TorchLean.Verify.Floats.IEEE754.Reductions
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Autograd -- shake: keep
public import TorchLean.Verify.RuntimeApprox.TransformerBlock
public import TorchLean.Verify.RuntimeApprox.Roundoff.SoftmaxShift
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.NN.Models.GradientBoostedTrees
public import FloatLib.Tactic.Numerics.Attribute
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Tactic.Init
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Movement
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Tensor

/-!
# Distillation loss and gradient at equal and nearby logits

`TorchLean.Tensor.distillLossBackward` centers the difference of student and teacher logits under
the teacher weights, takes its log-normalizer with `expm1` and `log1p`, and subtracts the sum of the
weighted differences. At equal logits each of these steps returns a zero: a finite value minus
itself is zero, a finite value times zero is zero, a sum of zeros is zero, and the correctly rounded
`expm1` and `log1p` return a zero unchanged.

`roundoff` proves the whole gradient zero at equal logits, for every IEEE format, every shape,
every axis and both reductions, when the logits and the softmax weights are finite
(`distillLossBackward_self`). The rounded weights need not sum to one.

The loss is not zero at equal logits. `TorchLean.Tensor.distillLoss` is the cross-entropy against
the teacher distribution, which at equal logits is the entropy of that distribution. At two student
logits of equal value and two teacher logits of equal value, it is `log 2` rounded once, in every
IEEE format whose least normal exponent is at most `-2` and at both reductions
(`distillLoss_pair_uniform`): `1453635 / 2 ^ 21` in binary32 and `177 / 2 ^ 8` in bfloat16
(`distillLoss_zeros_binary32`, `distillLoss_zeros_bfloat16`).

At nearby logits `roundoff mixed theorem` infers, for every IEEE format and every length, the errors
of the centering sum, of the log-normalizer and of the near case of the weighted difference. The
weights enter as stored values and need not sum to one, so the argument of the log-normalizer can be
negative. Its conditions keep one plus that argument positive.
-/

public section

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-! ## Equal logits -/

/-- A value that decodes to zero, divided by a positive count, is that value: it decodes to zero.
The pullback at `.mean` divides each entry by the slice count. -/
theorem toRat?_divNat_eq_zero {x : Value} {n : ℕ} (hn : (0 : ℝ) < n)
    (hx : ExecFloat.Binary.toRat? x = some 0) :
    ExecFloat.Binary.toRat? (Algebraic.divNat x n) = some 0 := by
  rw [divNat_eq_of_toRat? (Nat.cast_pos.mp hn).ne' hx]
  simpa using hx

/-- For identical student and teacher logits `x`, every coordinate of `Tensor.distillLossBackward`
decodes to zero, for every IEEE format, every shape, every axis and both reductions, when the
logits and the softmax weights are finite. -/
theorem distillLossBackward_self [Storage Value] {s : Shape} (dim : Fin s.rank)
    (x : Tensor Value s) (reduction : Loss.Reduction) (hformat : format.isIEEE = true)
    (hfinite : ∀ c, ExecFloat.Binary.isFinite (x c) = true)
    (hweights : ∀ c, ExecFloat.Binary.isFinite ((Tensor.softmax x dim) c) = true)
    (c : Shape.Coord s) :
    ExecFloat.Binary.toRat? (Tensor.distillLossBackward dim x x reduction c) = some 0 := by
  unfold Tensor.distillLossBackward
  cases reduction
  · simp only [Tensor.map_apply]
    refine toRat?_divNat_eq_zero (by exact_mod_cast Tensor.axisMeanDenominator_pos s dim) ?_
    roundoff
  · dsimp only
    roundoff

/-! ## Loss at two equal logits -/

section UniformPair

open ExecFloat.Binary (isFinite toReal isZero_eq_true_iff_toReal_eq_zero isFinite_zero toReal_zero
  isFinite_add_of_isZero_left toReal_add_of_isZero_left isFinite_add_of_isZero_right
  toReal_add_of_isZero_right isFinite_sub_of_isZero_left toReal_sub_of_isZero_left
  isFinite_sub_of_mixedError isFinite_mul_of_mixedError isFinite_add_of_mixedError
  isFinite_div_of_mixedError toReal_add_eq_roundAt toReal_sub_eq_roundAt toReal_mul_eq_roundAt
  toReal_div_eq_roundAt abs_toReal_le_posMaxFinite_of_isFinite)

/-- `1 / 2` and `2` round to themselves in a format whose least normal exponent is at most `-2`. -/
private theorem roundAt_half_two (hrange : format.minNormalExponent ≤ -2) :
    Model.roundAt format (1 / 2) = 1 / 2 ∧ Model.roundAt format 2 = 2 := by
  have hsub : format.minSubnormalExponent ≤ -1 := by
    have : (0 : ℤ) ≤ Int.ofNat format.fracWidth := Int.natCast_nonneg _
    unfold FloatFormat.minSubnormalExponent
    omega
  have h := fun e (he : -1 ≤ e) => Model.roundAt_of_genericFormat format
    (Model.genericFormat_bpow format (e := e) (by omega))
  exact ⟨by simpa [Formats.Flocq.bpow_binaryRadix] using h (-1) le_rfl,
    by simpa [Formats.Flocq.bpow_binaryRadix] using h 1 (by norm_num)⟩

/-- Adding a finite value of real value zero on the left is exact. -/
private theorem add_of_toReal_eq_zero_left (hformat : format.isIEEE = true) {l r : Value}
    (hl : isFinite l = true) (hl0 : toReal l = 0) (hr : isFinite r = true) :
    isFinite (l + r) = true ∧ toReal (l + r) = toReal r := by
  have hz := (isZero_eq_true_iff_toReal_eq_zero hl).mpr hl0
  exact ⟨isFinite_add_of_isZero_left hz hr, toReal_add_of_isZero_left hz hr⟩

/-- Adding a finite value of real value zero on the right is exact. -/
private theorem add_of_toReal_eq_zero_right (hformat : format.isIEEE = true) {l r : Value}
    (hl : isFinite l = true) (hr : isFinite r = true) (hr0 : toReal r = 0) :
    isFinite (l + r) = true ∧ toReal (l + r) = toReal l := by
  have hz := (isZero_eq_true_iff_toReal_eq_zero hr).mpr hr0
  exact ⟨isFinite_add_of_isZero_right hl hz, toReal_add_of_isZero_right hl hz⟩

/-- For finite `x` and `m` of equal real value, `x - m` is finite and decodes to zero, and its
correctly rounded exponential decodes to one. -/
private theorem sub_exp_of_toReal_eq (hformat : format.isIEEE = true) {x m : Value}
    (hx : isFinite x = true) (hm : isFinite m = true) (heq : toReal x = toReal m) :
    isFinite (x - m) = true ∧ toReal (x - m) = 0 ∧
      isFinite (MathFunctions.exp (x - m)) = true ∧ toReal (MathFunctions.exp (x - m)) = 1 := by
  have hmax : |toReal x - toReal m| ≤ Model.toReal (Model.posMaxFinite format) := by
    rw [heq, sub_self, abs_zero]
    exact zero_le_one.trans (Model.one_le_toReal_posMaxFinite format)
  have hf := isFinite_sub_of_mixedError hx hm (.refl _) (by simpa using hmax)
  rw [ConfiguredBinary.exp_of_isIEEE hformat]
  exact ⟨hf, by rw [toReal_sub_eq_roundAt hf, heq, sub_self, Model.roundAt_zero],
    Softmax.Online.toReal_exp_sub_eq_one hformat hx hm hmax heq⟩

/-- The sum of a pair is its first entry added to zero, then its second. -/
private theorem sum_pair [Storage Value] (v : Tensor Value [2]) :
    Tensor.sum v = (0 + v.getScalar 0) + v.getScalar 1 := by
  rw [Tensor.sum_eq_foldl, TorchLean.Tensor.foldl_eq_fin_foldl]
  rfl

/-- At a finite pair of equal real value, both softmax weights are one half. -/
private theorem softmax_pair_eq_half [Storage Value] (hformat : format.isIEEE = true)
    (hrange : format.minNormalExponent ≤ -2) (t : Tensor Value [2])
    (hfinite : ∀ i, isFinite (t.getScalar i) = true)
    (heq : toReal (t.getScalar 0) = toReal (t.getScalar 1)) (i : Fin 2) :
    isFinite ((Softmax.vec t).getScalar i) = true ∧
      toReal ((Softmax.vec t).getScalar i) = 1 / 2 := by
  have hreal : ∀ j k : Fin 2, toReal (t.getScalar j) = toReal (t.getScalar k) := by
    intro j k
    fin_cases j <;> fin_cases k <;> simp [heq]
  obtain ⟨hhalf, htwo⟩ := roundAt_half_two hrange
  unfold Softmax.vec
  rw [Softmax.pivot?_none t (by norm_num)]
  suffices ∀ p, isFinite ((Softmax.normalizeWeights (Softmax.shiftedExp t none p)).getScalar i) =
      true ∧ toReal ((Softmax.normalizeWeights (Softmax.shiftedExp t none p)).getScalar i) =
        1 / 2 from this _
  intro p
  have hvalues : ∀ j, (Softmax.shiftedExp t none p).getScalar j =
      MathFunctions.exp (t.getScalar j - t.getScalar p) := by
    intro j
    simp [Softmax.shiftedExp, Softmax.allowed]
  have hvf : ∀ j, isFinite ((Softmax.shiftedExp t none p).getScalar j) = true := fun j => by
    rw [hvalues]
    exact (sub_exp_of_toReal_eq hformat (hfinite j) (hfinite p) (hreal j p)).2.2.1
  have hv1 : ∀ j, toReal ((Softmax.shiftedExp t none p).getScalar j) = 1 := fun j => by
    rw [hvalues]
    exact (sub_exp_of_toReal_eq hformat (hfinite j) (hfinite p) (hreal j p)).2.2.2
  have htotal : ∑ j, toReal ((Softmax.shiftedExp t none p).getScalar j) = 2 := by
    simp only [hv1, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    norm_num
  rcases normalizeWeights_getScalar _ hformat hvf (fun j => by rw [hv1]; norm_num)
    (by rw [htotal]; norm_num) i with ⟨hw, hsf, hsz⟩ | ⟨hf, hw⟩
  · have hsum : toReal (Tensor.sum (Softmax.shiftedExp t none p)) = 2 := by
      rw [sum_pair] at hsf ⊢
      have h0 := (add_of_toReal_eq_zero_left hformat isFinite_zero toReal_zero (hvf 0)).2
      rw [toReal_add_eq_roundAt hsf, h0, hv1, hv1, one_add_one_eq_two, htwo]
    have hdf := isFinite_div_of_mixedError (hvf i) hsf hsz (.refl _) (by
      rw [hv1, hsum]
      norm_num
      exact (by norm_num : (1 / 2 : ℝ) ≤ 1).trans (Model.one_le_toReal_posMaxFinite format))
    rw [hw]
    exact ⟨hdf, by rw [toReal_div_eq_roundAt hsf hdf, hv1, hsum, hhalf]⟩
  · exact ⟨hf, by rw [hw, hv1, htotal, hhalf]⟩

/-- At a finite pair of equal real value, both log-softmax entries are `log 2` rounded once and
negated. -/
private theorem logSoftmax_pair_eq [Storage Value] (hformat : format.isIEEE = true)
    (t : Tensor Value [2]) (hfinite : ∀ i, isFinite (t.getScalar i) = true)
    (heq : toReal (t.getScalar 0) = toReal (t.getScalar 1)) (i : Fin 2) :
    isFinite ((LogSoftmax.vec t).getScalar i) = true ∧
      toReal ((LogSoftmax.vec t).getScalar i) = -Model.roundAt format (Real.log 2) := by
  have hreal : ∀ j k : Fin 2, toReal (t.getScalar j) = toReal (t.getScalar k) := by
    intro j k
    fin_cases j <;> fin_cases k <;> simp [heq]
  have hsub := fun j k => sub_exp_of_toReal_eq hformat (hfinite j) (hfinite k) (hreal j k)
  unfold LogSoftmax.vec
  dsimp only
  generalize Softmax.pivot t _ = p
  simp only [TorchLean.Tensor.getScalar_sub, Tensor.getScalar_full]
  have hinf : Algebraic.isInf (t.getScalar p) = false :=
    Model.isInfinite_eq_false_of_isFinite_eq_true _ (hfinite p)
  simp only [hinf, Bool.false_eq_true, ↓reduceIte]
  set S := Tensor.sum (Tensor.ofFn fun i : Fin 2 =>
    if i = p then (0 : Value) else MathFunctions.exp (t.getScalar i - t.getScalar p)) with hS
  have htail : isFinite S = true ∧ toReal S = 1 := by
    rw [hS, sum_pair]
    simp only [Tensor.getScalar_ofFn]
    fin_cases p
    · simp only [Fin.zero_eta, Fin.isValue, ↓reduceIte, Fin.one_eq_zero_iff, OfNat.ofNat_ne_one]
      obtain ⟨h0f, h0⟩ := add_of_toReal_eq_zero_left hformat isFinite_zero toReal_zero
        (isFinite_zero (format := format) (plan := plan) (code := code))
      obtain ⟨hf, hv⟩ := add_of_toReal_eq_zero_left hformat h0f (h0.trans toReal_zero)
        (hsub 1 0).2.2.1
      exact ⟨hf, hv.trans (hsub 1 0).2.2.2⟩
    · simp only [Fin.mk_one, Fin.isValue, ↓reduceIte, Fin.zero_eq_one_iff, OfNat.ofNat_ne_one]
      obtain ⟨h0f, h0⟩ := add_of_toReal_eq_zero_left hformat isFinite_zero toReal_zero
        (hsub 0 1).2.2.1
      obtain ⟨hf, hv⟩ := add_of_toReal_eq_zero_right hformat h0f isFinite_zero toReal_zero
      exact ⟨hf, hv.trans (h0.trans (hsub 0 1).2.2.2)⟩
  rw [ConfiguredBinary.log1p_of_isIEEE hformat]
  have hlog : |Real.log (1 + toReal S)| <
      Model.Transcendentals.Certified.overflowThreshold format := by
    rw [htail.2, one_add_one_eq_two, abs_of_pos (Real.log_pos one_lt_two)]
    exact (Real.log_two_lt_d9.trans (by norm_num)).trans
      (Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat)
  have hgt : (-1 : ℝ) < toReal S := by
    rw [htail.2]
    norm_num
  have hlf : isFinite (ExecFloat.Binary.CorrectlyRounded.logp1 S) = true :=
    ExecFloat.Binary.CorrectlyRounded.isFinite_logp1 htail.1 hgt hlog
  have hz := (isZero_eq_true_iff_toReal_eq_zero (hsub i p).1).mpr (hsub i p).2.1
  refine ⟨isFinite_sub_of_isZero_left hz hlf, ?_⟩
  rw [toReal_sub_of_isZero_left hz hlf,
    ExecFloat.Binary.CorrectlyRounded.toReal_logp1_eq_roundAt htail.1 hgt hlog, htail.2,
    one_add_one_eq_two]

/-- At two finite student logits of equal real value and two finite teacher logits of equal real
value, the distillation loss is finite and is `log 2` rounded once, at both reductions, in every
IEEE format whose least normal exponent is at most `-2`. The teacher weights are one half and the
student log-probabilities are `log 2` rounded and negated. The products are finite, so the loss
takes them and not its fallback; they, their sum, the negation and, at `.mean`, the division by one
are exact. `log 2` is the entropy of the uniform teacher distribution, so the loss is not zero
although the student matches the teacher. -/
theorem distillLoss_pair_uniform [Storage Value] (hformat : format.isIEEE = true)
    (hrange : format.minNormalExponent ≤ -2) (dim : Fin (Shape.rank [2]))
    (student teacher : Tensor Value [2])
    (hstudent : ∀ i, isFinite (student.getScalar i) = true)
    (hteacher : ∀ i, isFinite (teacher.getScalar i) = true)
    (hs : toReal (student.getScalar 0) = toReal (student.getScalar 1))
    (ht : toReal (teacher.getScalar 0) = toReal (teacher.getScalar 1))
    (reduction : Loss.Reduction) :
    isFinite (Tensor.distillLoss dim student teacher reduction) = true ∧
      toReal (Tensor.distillLoss dim student teacher reduction) =
        Model.roundAt format (Real.log 2) := by
  obtain rfl : dim = ⟨0, Nat.one_pos⟩ := Fin.ext (by have := dim.isLt; simp at this; omega)
  have hw := softmax_pair_eq_half hformat hrange teacher hteacher ht
  have hl := logSoftmax_pair_eq hformat student hstudent hs
  set L := Model.roundAt format (Real.log 2) with hL
  have hLhalf : 1 / 2 ≤ L := by
    have := Model.roundAt_mono format
      ((by norm_num : (1 / 2 : ℝ) ≤ 0.6931471803).trans Real.log_two_gt_d9.le)
    rwa [(roundAt_half_two hrange).1] at this
  have hLmax : L ≤ Model.toReal (Model.posMaxFinite format) := by
    have := abs_toReal_le_posMaxFinite_of_isFinite (hl 0).1
    rw [(hl 0).2, abs_neg] at this
    exact (le_abs_self L).trans this
  have hterm : ∀ i, isFinite (Loss.weightedLog ((Softmax.vec teacher).getScalar i)
        ((LogSoftmax.vec student).getScalar i)) = true ∧
      toReal (Loss.weightedLog ((Softmax.vec teacher).getScalar i)
        ((LogSoftmax.vec student).getScalar i)) = -(L / 2) := by
    intro i
    obtain ⟨hwf, hwv⟩ := hw i
    obtain ⟨hlf, hlv⟩ := hl i
    have hz : Algebraic.isZero ((Softmax.vec teacher).getScalar i) = false :=
      Bool.eq_false_iff.mpr fun h => by
        rw [(ExecFloat.Binary.beq_zero_iff
          (value := (Softmax.vec teacher).getScalar i)).mp h |>.2] at hwv
        norm_num at hwv
    have hdrop : Loss.weightedLog ((Softmax.vec teacher).getScalar i)
        ((LogSoftmax.vec student).getScalar i) =
        if Algebraic.isZero ((Softmax.vec teacher).getScalar i) then 0 else
          (Softmax.vec teacher).getScalar i * (LogSoftmax.vec student).getScalar i := rfl
    rw [hdrop, hz]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hmf := isFinite_mul_of_mixedError hwf hlf (.refl _) (by
      simp only [add_zero, one_mul]
      rw [hwv, hlv, abs_mul, abs_neg, abs_of_pos (by linarith : 0 < L)]
      norm_num
      linarith)
    have hnormal : Model.minNormalAt format ≤
        |toReal ((LogSoftmax.vec student).getScalar i) * Formats.Flocq.bpow binaryRadix (-1)| := by
      rw [hlv, Formats.Flocq.bpow_binaryRadix, Model.minNormalAt, Formats.Flocq.bpow_binaryRadix,
        abs_mul, abs_neg, abs_of_pos (by linarith : 0 < L), abs_of_pos (by norm_num)]
      calc (2 : ℝ) ^ format.minNormalExponent ≤ 2 ^ (-2 : ℤ) :=
            zpow_le_zpow_right₀ (by norm_num) hrange
        _ ≤ L * 2 ^ (-1 : ℤ) := by norm_num; linarith
    have hexact : Model.roundAt format (-L * 2 ^ (-1 : ℤ)) = -L * 2 ^ (-1 : ℤ) := by
      have h := Model.roundAt_of_genericFormat format (Model.genericFormat_mul_bpow format
        (Model.toReal_genericFormat_of_isFinite _ hlf) (-1) (Or.inr (Or.inr hnormal)))
      rwa [Formats.Flocq.bpow_binaryRadix, show Model.toReal (ExecFloat.Binary.toModel
        ((LogSoftmax.vec student).getScalar i)) = -L from hlv] at h
    refine ⟨hmf, ?_⟩
    rw [toReal_mul_eq_roundAt hmf, hwv, hlv,
      show (1 / 2 : ℝ) * -L = -L * 2 ^ (-1 : ℤ) by rw [zpow_neg_one]; ring, hexact, zpow_neg_one]
    ring
  have hsum : isFinite (Tensor.sum (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher)
        (LogSoftmax.vec student))) = true ∧
      toReal (Tensor.sum (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher)
        (LogSoftmax.vec student))) = -L := by
    rw [sum_pair]
    simp only [Tensor.getScalar_zipWith]
    obtain ⟨h0f, h0⟩ := add_of_toReal_eq_zero_left hformat isFinite_zero toReal_zero (hterm 0).1
    have hf := isFinite_add_of_mixedError h0f (hterm 1).1 (.refl _) (by
      simp only [add_zero, one_mul]
      rw [h0, (hterm 0).2, (hterm 1).2, show -(L / 2) + -(L / 2) = -L by ring, abs_neg,
        abs_of_pos (by linarith : 0 < L)]
      exact hLmax)
    have hround : Model.roundAt format (toReal ((LogSoftmax.vec student).getScalar 0)) =
        toReal ((LogSoftmax.vec student).getScalar 0) := Model.roundAt_toReal_eq _ (hl 0).1
    rw [(hl 0).2] at hround
    refine ⟨hf, ?_⟩
    rw [toReal_add_eq_roundAt hf, h0, (hterm 0).2, (hterm 1).2,
      show -(L / 2) + -(L / 2) = -L by ring, hround]
  have hneg : isFinite (-Tensor.sum (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher)
        (LogSoftmax.vec student))) = true ∧
      toReal (-Tensor.sum (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher)
        (LogSoftmax.vec student))) = L := by
    refine ⟨by rw [ExecFloat.Binary.isFinite_neg]; exact hsum.1, ?_⟩
    unfold toReal
    rw [ExecFloat.Binary.toModel_neg, Model.toReal_neg _ hsum.1]
    exact neg_eq_iff_eq_neg.mpr hsum.2
  have hp : Tensor.softmax teacher ⟨0, Nat.one_pos⟩ = Softmax.vec teacher := rfl
  have hq : Tensor.logSoftmax student ⟨0, Nat.one_pos⟩ = LogSoftmax.vec student := rfl
  have hfinite : ∀ c, Context.isFinite (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher)
      (LogSoftmax.vec student) c) = true := fun ⟨i, ()⟩ => by
    have h := (hterm i).1
    rw [← Tensor.getScalar_zipWith Loss.weightedLog] at h
    exact context_isFinite_of_isFinite h
  unfold Tensor.distillLoss
  dsimp only
  rw [hp, hq, Tensor.orFinite_eq_self _ _ hfinite]
  cases reduction
  · have hone : Tensor.axisMeanDenominator [2] ⟨0, Nat.one_pos⟩ = 1 := rfl
    have hroundL : Model.roundAt format L = L := by
      have h : Model.roundAt format (toReal (-Tensor.sum (Tensor.zipWith Loss.weightedLog
          (Softmax.vec teacher) (LogSoftmax.vec student)))) = toReal (-Tensor.sum
          (Tensor.zipWith Loss.weightedLog (Softmax.vec teacher) (LogSoftmax.vec student))) :=
        Model.roundAt_toReal_eq _ hneg.1
      rwa [hneg.2] at h
    unfold Tensor.meanOverAxisSlices
    rw [hone]
    refine ⟨isFinite_divNat hformat (by norm_num) hneg.1, ?_⟩
    rw [toReal_divNat hformat (by norm_num) hneg.1, hneg.2, Nat.cast_one, div_one, hroundL]
  · exact hneg

/-- In an IEEE format, `log 2` rounded once is the decoded `log1p` of a finite value of real value
one. -/
private theorem roundAt_log_two (hformat : format.isIEEE = true) {x : Value}
    (hx : isFinite x = true) (hone : toReal x = 1) :
    Model.roundAt format (Real.log 2) = toReal (Context.log1p x) := by
  have hgt : (-1 : ℝ) < toReal x := by
    rw [hone]
    norm_num
  have hlog : |Real.log (1 + toReal x)| <
      Model.Transcendentals.Certified.overflowThreshold format := by
    rw [hone, one_add_one_eq_two, abs_of_pos (Real.log_pos one_lt_two)]
    exact (Real.log_two_lt_d9.trans (by norm_num)).trans
      (Model.Transcendentals.CorrectlyRounded.one_lt_overflowThreshold hformat)
  rw [ConfiguredBinary.log1p_of_isIEEE hformat,
    ExecFloat.Binary.CorrectlyRounded.toReal_logp1_eq_roundAt hx hgt hlog, hone,
    one_add_one_eq_two]

/-- At two zero logits the loss decodes to the decoded `log1p` of one, at both reductions, in every
IEEE format whose least normal exponent is at most `-2`. -/
private theorem toRat?_distillLoss_zeros [Storage Value] (hformat : format.isIEEE = true)
    (hrange : format.minNormalExponent ≤ -2) {one : Value} (hfinite : isFinite one = true)
    (hone : ExecFloat.Binary.toRat? one = some 1) {q : ℚ}
    (hlog : ExecFloat.Binary.toRat? (Context.log1p one) = some q) (reduction : Loss.Reduction) :
    ExecFloat.Binary.toRat? (Tensor.distillLoss ⟨0, Shape.AxisInBounds.proof⟩
      (Tensor.ofFn fun _ => 0 : Tensor Value [2]) (Tensor.ofFn fun _ => 0) reduction) =
      some q := by
  obtain ⟨hf, hv⟩ := distillLoss_pair_uniform hformat hrange _
    (Tensor.ofFn fun _ => 0 : Tensor Value [2]) (Tensor.ofFn fun _ => 0)
    (fun _ => by simp [isFinite_zero]) (fun _ => by simp [isFinite_zero]) (by simp) (by simp)
    reduction
  refine ExecFloat.Binary.toRat?_eq_some_of_toReal_eq hf ?_
  rw [hv, roundAt_log_two hformat hfinite
    (by simp [ExecFloat.Binary.toReal_of_toRat?_eq_some hone]),
    ExecFloat.Binary.toReal_of_toRat?_eq_some hlog]

end UniformPair

/-- At two zero logits the binary32 loss decodes to `1453635 / 2 ^ 21`, about `0.6931472`, at both
reductions: `log 2` rounded once (`distillLoss_pair_uniform`). -/
theorem distillLoss_zeros_binary32 (reduction : Loss.Reduction) :
    ExecFloat.Binary.toRat? (Tensor.distillLoss ⟨0, Shape.AxisInBounds.proof⟩
      (Tensor.ofFn fun _ => 0 : Tensor Binary32 [2]) (Tensor.ofFn fun _ => 0) reduction) =
      some (1453635 / 2 ^ 21) :=
  toRat?_distillLoss_zeros (one := 1) rfl (by decide) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) reduction

/-- At two zero logits the bfloat16 loss decodes to `177 / 2 ^ 8`, about `0.6914`, at both
reductions: `log 2` rounded once (`distillLoss_pair_uniform`). -/
theorem distillLoss_zeros_bfloat16 (reduction : Loss.Reduction) :
    ExecFloat.Binary.toRat? (Tensor.distillLoss ⟨0, Shape.AxisInBounds.proof⟩
      (Tensor.ofFn fun _ => 0 : Tensor BFloat16 [2]) (Tensor.ofFn fun _ => 0) reduction) =
      some (177 / 2 ^ 8) :=
  toRat?_distillLoss_zeros (one := 1) rfl (by decide) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) reduction

/-! ## Nearby logits -/

/-- The centering sum `∑ j, p j * (s j - t j)` of `Tensor.distillLossBackward` on a vector, with
stored weights `p`. Its terms can have either sign, so each addition carries the error
accumulated so far as an absolute error. -/
roundoff mixed theorem centering_sum_mixedError :=
  fun [Storage Value] {n : Nat} (p s t : Tensor Value [n + 1]) (_hformat : format.isIEEE = true)
    (_hp : ∀ i, ExecFloat.Binary.isFinite (p.getScalar i) = true)
    (_hs : ∀ i, ExecFloat.Binary.isFinite (s.getScalar i) = true)
    (_ht : ∀ i, ExecFloat.Binary.isFinite (t.getScalar i) = true) =>
    ExecFloat.Binary.toReal (Tensor.sum (p * (s - t)))

/-- The log-normalizer `log (1 + ∑ j, p j * (exp (d j) - 1))` of the centered differences `d`,
with stored weights `p`. The weights need not sum to one, so the argument of `log1p` can be
negative. The analysis applies the logarithm's rule with a margin on the exact side: the error of
the sum is divided by the lower end `1 + x₀ - (r * |x₀| + a)` of the enclosure of one plus the
computed sum, where `x₀` is the exact sum and `(r, a)` its error. The conditions keep that margin
positive and assume that the computed sum is finite. -/
roundoff mixed theorem log_normalizer_mixedError :=
  fun [Storage Value] {n : Nat} (p d : Tensor Value [n + 1]) (_hformat : format.isIEEE = true)
    (_hp : ∀ i, ExecFloat.Binary.isFinite (p.getScalar i) = true)
    (_hd : ∀ i, ExecFloat.Binary.isFinite (d.getScalar i) = true) =>
    ExecFloat.Binary.toReal (Context.log1p
      (Tensor.sum (p * Tensor.map Context.expm1 d)))

/-- The near case of the weighted difference: `w * (exp r - 1)` when the computed log-ratio `r` is
below one in magnitude, and zero otherwise. Its conditions concern the near case only. -/
roundoff mixed theorem near_weighted_difference_mixedError :=
  fun (w r : Value) (_hformat : format.isIEEE = true)
    (_hw : ExecFloat.Binary.isFinite w = true) (_hr : ExecFloat.Binary.isFinite r = true) =>
    ExecFloat.Binary.toReal
      (if MathFunctions.abs r < 1 then w * Context.expm1 r else 0)

end TorchLean.Roundoff

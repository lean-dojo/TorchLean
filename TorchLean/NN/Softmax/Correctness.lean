/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax
public import TorchLean.NN.Softmax.Log
public import TorchLean.Tensor.Layers.Loss.Axis

/-!
# Softmax and log-softmax: spec definitions versus analytic presentation

`TorchLean.NN.Softmax.FDeriv` and `TorchLean.NN.Softmax.Log` prove Fréchet-derivative facts about
`Vec.softmax` and `Vec.logSoftmax`, the tensor operations (the numerically stable max-shifted
kernels) on a vector in Euclidean coordinates, with their tangents and pullbacks.

Over `ℝ`, the results below state that correspondence at a tensor argument:

- `Softmax.vectorToVec_vec` and `LogSoftmax.vectorToVec_vec` give the spec kernels after
  vectorization as the Euclidean operations.
- `Tensor.hasFDerivAt_logSoftmax` transfers differentiability to `Tensor.logSoftmax` along
  axis `0`, and `Tensor.vectorToVec_softmaxBackward`, `Tensor.vectorToVec_logSoftmaxJVP` and
  `Tensor.vectorToVec_logSoftmaxBackward` give the tensor backward and tangent maps as
  `softmaxJVP`, `Vec.logSoftmaxJVP` and `Vec.logSoftmaxBackward`. `TorchLean.NN.Op.Softmax` uses
  them fiberwise for the rules of `Op.softmax` and `Op.logSoftmax` at every axis
  (`Op.softmax_backward_eq_adjoint`, `Op.logSoftmax_backward_eq_adjoint`).
- `LogSoftmax.twoLevelVec_real` and `Tensor.logSoftmax_real` identify the log-softmax with the
  two-level normalizer, which cross-entropy of logits uses, with the one-level log-softmax.
  `LogSoftmax.log_two_level` is the identity behind the two-level normalizer.
- `Loss.CrossEntropy.hasFDerivAt_logits` and `Loss.CrossEntropy.hasFDerivAt_target` prove
  the logits and target-weight derivatives of the weighted loss. Targets need not sum to one.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open Tensor
open Tensor (dotProduct)

open scoped BigOperators

noncomputable section

open Vec

/-! ## Softmax -/

/-- The spec softmax kernel after vectorization is `Vec.softmax`. -/
theorem Softmax.vectorToVec_vec {n : Nat} (t : Tensor ℝ [n]) :
    vectorToVec (vec (α := ℝ) (n := n) t) =
      Vec.softmax (n := n) (vectorToVec t) := by
  rw [Vec.softmax, vectorOfVec_vectorToVec, Tensor.softmax_zero_vec]

/-- The spec softmax VJP is `softmaxJVP` (the softmax Jacobian is symmetric). -/
theorem Tensor.vectorToVec_softmaxBackward {n : Nat} (x dY : Tensor ℝ [n]) :
    vectorToVec (Tensor.softmaxBackward (α := ℝ) (s := [n]) x dY ⟨0, Nat.one_pos⟩) =
      softmaxJVP (n := n) (vectorToVec x) (vectorToVec dY) := by
  rw [softmaxJVP, vectorOfVec_vectorToVec, vectorOfVec_vectorToVec]

/-! ## Log-softmax -/

/-- The spec log-softmax kernel after vectorization is `Vec.logSoftmax`. -/
theorem LogSoftmax.vectorToVec_vec {n : Nat} (t : Tensor ℝ [n]) :
    vectorToVec (vec (α := ℝ) (n := n) t) =
      Vec.logSoftmax (n := n) (vectorToVec t) := by
  rw [Vec.logSoftmax, vectorOfVec_vectorToVec, Tensor.logSoftmax_zero_vec]

/-- The vectorized forward map of `Tensor.logSoftmax` along axis `0` on vectors is
`Vec.logSoftmax`. -/
theorem Tensor.vectorToVec_logSoftmax_vectorOfVec {n : Nat} :
    (fun xV : Vec n =>
      vectorToVec (Tensor.logSoftmax (α := ℝ) (s := [n]) (vectorOfVec xV) ⟨0, Nat.one_pos⟩)) =
      Vec.logSoftmax (n := n) :=
  rfl

/-- Axis-`0` spec log-softmax on vectors is Fréchet-differentiable with derivative
`logSoftmaxDerivCLM`. -/
theorem Tensor.hasFDerivAt_logSoftmax {n : Nat} (xV : Vec n) :
    HasFDerivAt
      (fun xV : Vec n =>
        vectorToVec (Tensor.logSoftmax (α := ℝ) (s := [n]) (vectorOfVec xV) ⟨0, Nat.one_pos⟩))
      (logSoftmaxDerivCLM (n := n) xV) xV := by
  rw [vectorToVec_logSoftmax_vectorOfVec]
  exact Vec.hasFDerivAt_logSoftmax xV

/-- The typed graph's compensated log-softmax JVP after vectorization is `Vec.logSoftmaxJVP`. -/
theorem Tensor.vectorToVec_logSoftmaxJVP {n : Nat} (x dx : Tensor ℝ [n]) :
    vectorToVec (Tensor.logSoftmaxJVP (Tensor.logSoftmax x ⟨0, Nat.one_pos⟩) dx ⟨0, Nat.one_pos⟩) =
      Vec.logSoftmaxJVP (vectorToVec x) (vectorToVec dx) := by
  rw [Vec.logSoftmaxJVP, vectorOfVec_vectorToVec, vectorOfVec_vectorToVec]

/-- The spec log-softmax VJP, evaluated on the recomputed forward output, after vectorization is
`Vec.logSoftmaxBackward`. -/
theorem Tensor.vectorToVec_logSoftmaxBackward {n : Nat} (x dY : Tensor ℝ [n]) :
    vectorToVec (Tensor.logSoftmaxBackward (Tensor.logSoftmax x ⟨0, Nat.one_pos⟩) dY
        ⟨0, Nat.one_pos⟩) =
      Vec.logSoftmaxBackward (n := n) (vectorToVec x) (vectorToVec dY) := by
  rw [Vec.logSoftmaxBackward, vectorOfVec_vectorToVec, vectorOfVec_vectorToVec]

/-! ## The two-level log-softmax -/

/-- The two-level normalizer over the reals: for `q ≠ p`, `log (1 + exp (x q - x p + log (1 + I)))`
with `I = ∑_{j ∉ {p, q}} exp (x j - x q)` is `log (∑ j, exp (x j)) - x p`. -/
theorem LogSoftmax.log_two_level {n : Nat} (x : Fin n → ℝ) {p q : Fin n} (hq : q ≠ p) :
    Real.log (1 + Real.exp (x q - x p + Real.log
        (1 + ∑ j, if j = p ∨ j = q then 0 else Real.exp (x j - x q)))) =
      Real.log (∑ j, Real.exp (x j)) - x p := by
  have hI : 0 ≤ ∑ j, (if j = p ∨ j = q then 0 else Real.exp (x j - x q)) :=
    Finset.sum_nonneg fun j _ => by split_ifs <;> positivity
  have hsplit : ∑ j, (if j = p then 0 else Real.exp (x j - x q)) =
      1 + ∑ j, (if j = p ∨ j = q then 0 else Real.exp (x j - x q)) := by
    have hpt (j : Fin n) : (if j = p then 0 else Real.exp (x j - x q)) =
        (if j = q then 1 else 0) + (if j = p ∨ j = q then 0 else Real.exp (x j - x q)) := by
      by_cases hjp : j = p
      · simp [hjp, hq.symm]
      · by_cases hjq : j = q
        · subst hjq
          simp [hjp]
        · simp [hjp, hjq]
    rw [Finset.sum_congr rfl fun j _ => hpt j, Finset.sum_add_distrib]
    simp
  have hscale : Real.exp (x q - x p) * ∑ j, (if j = p then 0 else Real.exp (x j - x q)) =
      ∑ j, if j = p then 0 else Real.exp (x j - x p) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs
    · rw [mul_zero]
    · rw [← Real.exp_add]
      congr 1
      ring
  have htail : 1 + ∑ j, (if j = p then 0 else Real.exp (x j - x p)) =
      ∑ j, Real.exp (x j - x p) := by
    have hpt (j : Fin n) : Real.exp (x j - x p) =
        (if j = p then 1 else 0) + (if j = p then 0 else Real.exp (x j - x p)) := by
      by_cases hjp : j = p
      · subst hjp
        simp
      · simp [hjp]
    rw [Finset.sum_congr rfl fun j _ => hpt j, Finset.sum_add_distrib]
    simp
  have hweight : ∑ j, Real.exp (x j - x p) = (∑ j, Real.exp (x j)) * Real.exp (-x p) := by
    simp_rw [sub_eq_add_neg, Real.exp_add]
    rw [Finset.sum_mul]
  have hS : 0 < ∑ j, Real.exp (x j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨p, Finset.mem_univ p⟩
  rw [Real.exp_add, Real.exp_log (by linarith), ← hsplit, hscale, htail, hweight,
    Real.log_mul hS.ne' (Real.exp_ne_zero _), Real.log_exp, sub_eq_add_neg]

/-- Over the reals, `twoLevelVec` is the stable log-softmax `LogSoftmax.vec`, in both its
one-level and its two-level branch. -/
theorem LogSoftmax.twoLevelVec_real {n : Nat} (t : Tensor ℝ [n]) :
    twoLevelVec t = LogSoftmax.vec t := by
  match n with
  | 0 => rfl
  | n + 1 =>
      apply Tensor.ext_vector
      intro i
      simp only [twoLevelVec]
      split
      · rename_i htwo
        rw [LogSoftmax.getScalar_vec_eq_sub_log]
        have h := log_two_level (fun j => t.getScalar j) (runnerUp_ne_of_isTwoLevelCandidate htwo)
        simp only [Tensor.sub_def, Tensor.getScalar_zipWith, Tensor.getScalar_full,
          LogSoftmax.log1pSum, Context.rescale_eq_self _ _ (Context.isFinite_real _),
          Context.log1p_eq_log_one_add, MathFunctions.exp, Context.exp, Tensor.sum_vector,
          Tensor.getScalar_ofFn]
        rw [h]
        ring
      · rfl

/-- Over the reals, log-softmax along `dim` is the same at every normalizer. -/
theorem Tensor.logSoftmax_real {s : Shape} (x : Tensor ℝ s) (dim : Fin s.rank)
    (normalizer : LogSoftmax.Normalizer) : Tensor.logSoftmax x dim normalizer =
      Tensor.logSoftmax x dim := by
  apply Tensor.ext
  intro c
  cases normalizer <;>
    simp only [Tensor.logSoftmax_apply, LogSoftmax.Normalizer.vec_oneLevel,
      LogSoftmax.Normalizer.vec_twoLevel, LogSoftmax.twoLevelVec_real]

/-! ## Weighted logits cross-entropy -/

/-- Over the reals, the weighted terms of one class vector are the target times the vector
log-softmax of the logits, with either normalizer. -/
theorem Loss.CrossEntropy.vectorTerms_real {n : Nat} (x t : Tensor ℝ [n])
    (normalizer : LogSoftmax.Normalizer) :
    Loss.CrossEntropy.vectorTerms x t normalizer = t * LogSoftmax.vec x := by
  cases n with
  | zero =>
      apply Tensor.ext_vector
      intro i
      exact i.elim0
  | succ n =>
      apply Tensor.ext_vector
      intro i
      cases normalizer <;>
        simp only [Loss.CrossEntropy.vectorTerms, LogSoftmax.Normalizer.vec_oneLevel,
          LogSoftmax.Normalizer.vec_twoLevel, LogSoftmax.twoLevelVec_real, getScalar_ofFn,
          sub_self, beq_self_eq_true, ite_true, mul_def, getScalar_zipWith]

/-- Over `ℝ`, the overflow-aware weighted loss equals the cross-entropy formula, the negated dot
product of `target` with the log-softmax of `x`. Rounded evaluations of the two schedules can
differ. -/
theorem Loss.CrossEntropy.logits_eq_dot {n : Nat} (x target : Tensor ℝ [n]) :
    Tensor.crossEntropy .logits x target ⟨0, Shape.AxisInBounds.proof⟩ =
      -(innerSL ℝ (vectorToVec target)) (vectorToVec (Tensor.logSoftmax x ⟨0, Nat.one_pos⟩)) := by
  change -Tensor.sum (Loss.CrossEntropy.vectorTerms x target) / ((1 : Nat) : ℝ) = _
  rw [vectorTerms_real, Nat.cast_one, div_one, Tensor.logSoftmax_zero_vec]
  simp only [Tensor.sum_vector, mul_def, getScalar_zipWith, innerSL_apply_apply, inner_eq_sum_mul,
    vectorToVec_ofLp]

private theorem Loss.CrossEntropy.vectorToVec_backward {n : Nat} (x : Vec n)
    (target : Tensor ℝ [n]) :
    vectorToVec (Tensor.crossEntropyBackwardInput .logits (vectorOfVec x) target ⟨0, Nat.one_pos⟩) =
      Vec.logSoftmaxBackward x (-vectorToVec target) := by
  have same := vectorToVec_logSoftmaxBackward (vectorOfVec x)
    (Tensor.map (fun value => -value) target)
  simp only [Tensor.crossEntropyBackwardInput, Tensor.logSoftmax_real _ _ .twoLevel,
    show axisMeanDenominator [n] ⟨0, Shape.AxisInBounds.proof⟩ = 1 from rfl, Context.divNat_real,
    Nat.cast_one, div_one]
  have hid (t : Tensor ℝ [n]) : Tensor.map (fun value => value) t = t := by
    apply Tensor.ext_vector
    intro i
    simp [Tensor.getScalar_map]
  rw [hid]
  have hneg : vectorToVec (Tensor.map (fun value => -value) target) = -vectorToVec target := by
    ext i
    simp [vectorToVec_ofLp]
  simpa only [vectorToVec_vectorOfVec, hneg] using same

/-- The shared logits pullback `Tensor.crossEntropyBackwardInput` gives the Fréchet derivative of
the weighted loss for any target weights, including unnormalized and zero ones, with no
probability-normalization hypothesis. -/
theorem Loss.CrossEntropy.hasFDerivAt_logits {n : Nat} (x : Vec n)
    (target : Tensor ℝ [n]) :
    HasFDerivAt (fun logits : Vec n =>
        Tensor.crossEntropy .logits (vectorOfVec logits) target ⟨0, Shape.AxisInBounds.proof⟩)
      (innerSL ℝ (vectorToVec (Tensor.crossEntropyBackwardInput .logits (vectorOfVec x) target ⟨0,
          Nat.one_pos⟩))) x := by
  have h := ((innerSL ℝ (vectorToVec target)).hasFDerivAt.comp x
    (Tensor.hasFDerivAt_logSoftmax x)).neg
  have hderiv : -((innerSL ℝ (vectorToVec target)).comp (logSoftmaxDerivCLM x)) =
      innerSL ℝ (vectorToVec (Tensor.crossEntropyBackwardInput .logits (vectorOfVec x) target ⟨0,
          Nat.one_pos⟩)) := by
    rw [vectorToVec_backward]
    ext dx
    simp only [IsNegApply.neg_apply, ContinuousLinearMap.comp_apply]
    rw [← logSoftmaxJVP_eq_deriv]
    have adjoint := inner_logSoftmaxJVP_logSoftmaxBackward x dx (-vectorToVec target)
    simp only [inner_eq_sum_mul, PiLp.neg_apply, mul_neg, Finset.sum_neg_distrib] at adjoint
    simpa only [innerSL_apply_apply, inner_eq_sum_mul, mul_comm] using adjoint
  convert h.congr_fderiv hderiv using 1
  funext logits
  exact logits_eq_dot (vectorOfVec logits) target

/-- The loss is differentiable in the target weights at every point, zero weights included, with
gradient `Tensor.crossEntropyBackwardTarget`, the negated log-softmax of the logits. A zero-weight
shortcut in the forward pass must therefore not zero that derivative. -/
theorem Loss.CrossEntropy.hasFDerivAt_target {n : Nat} (logits : Tensor ℝ [n])
    (target : Vec n) :
    HasFDerivAt (fun weights : Vec n =>
        Tensor.crossEntropy .logits logits (vectorOfVec weights) ⟨0, Shape.AxisInBounds.proof⟩)
      (innerSL ℝ (vectorToVec (Tensor.crossEntropyBackwardTarget .logits logits ⟨0, Nat.one_pos⟩)))
      target := by
  have hgradient : vectorToVec (Tensor.crossEntropyBackwardTarget .logits logits ⟨0, Nat.one_pos⟩) =
      -vectorToVec (Tensor.logSoftmax logits ⟨0, Shape.AxisInBounds.proof⟩) := by
    change vectorToVec (Tensor.map (fun value => -value / ((1 : Nat) : ℝ))
      (Loss.CrossEntropy.vectorTerms logits (Tensor.full [n] 1))) = _
    rw [vectorTerms_real, Tensor.logSoftmax_zero_vec]
    ext i
    simp [vectorToVec_ofLp, mul_def]
  have hderiv :
      innerSL ℝ (vectorToVec (Tensor.crossEntropyBackwardTarget .logits logits ⟨0, Nat.one_pos⟩)) =
        -(innerSL ℝ (vectorToVec (Tensor.logSoftmax logits ⟨0, Shape.AxisInBounds.proof⟩))) := by
    rw [hgradient, map_neg]
  rw [hderiv]
  have h := (innerSL ℝ (vectorToVec (Tensor.logSoftmax logits ⟨0, Nat.one_pos⟩))).hasFDerivAt.neg
    (x := target)
  convert h using 1
  funext weights
  rw [logits_eq_dot, vectorToVec_vectorOfVec]
  change
    -(innerSL ℝ weights (vectorToVec (Tensor.logSoftmax logits ⟨0, Shape.AxisInBounds.proof⟩))) =
      -(innerSL ℝ (vectorToVec (Tensor.logSoftmax logits ⟨0, Shape.AxisInBounds.proof⟩))) weights
  simp only [innerSL_apply_apply, inner_eq_sum_mul, mul_comm]

end
end TorchLean

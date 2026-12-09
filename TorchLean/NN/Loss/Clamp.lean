/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Context.Real
import TorchLean.NN.Gradients.Activation

/-!
# Clamped probability losses over the reals

Cross-entropy of probabilities and binary cross-entropy clamp a probability `p` into
`[epsilon, 1 - epsilon]`, test the upper clamp as `1 - p > epsilon` and take the logarithm there
as `log1p (-epsilon)`, so neither the test nor the logarithm sees a rounded `1 - epsilon` in a
floating-point format. Over the reals that is the logarithm of the clamped probability, and both
losses are the textbook formulas at it:

- `Loss.CrossEntropy.logClamped_real`: the logarithm that the cross-entropy weights is that of the
  clamped probability.
- `crossEntropy_probabilities_eq`: minus the target-weighted sum of the logarithms of the clamped
  probabilities, divided by the number of fibers along `dim` at `.mean`.
- `Loss.BinaryCrossEntropy.term_eq`: `-(y log q + (1 - y) log (1 - q))` at the clamped probability
  `q`.

Both hold for every `epsilon`. Over the reals a zero weight times a logarithm is already zero, so
the zero-weight terms that `Loss.weightedLog` drops change nothing there
(`Loss.weightedLog_real`).
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open Tensor

/-- Over the reals, `log1p (-x)` is `log (1 - x)`. -/
private theorem Context.log1p_neg (x : ℝ) : Context.log1p (-x) = Real.log (1 - x) := by
  rw [Context.log1p_eq_log_one_add, ← sub_eq_add_neg]

/-- Over the reals, `Loss.weightedLog` is the product. -/
@[simp] theorem Loss.weightedLog_real (weight value : ℝ) :
    Loss.weightedLog weight value = weight * value := by
  change (if Algebraic.isZero weight then 0 else weight * value) = _
  split_ifs with h
  · rw [beq_iff_eq.mp h, zero_mul]
  · rfl

/-- Over the reals, entrywise `Loss.weightedLog` is the entrywise product. -/
@[simp] theorem Tensor.zipWith_weightedLog_real {s : Shape} (weight value : Tensor ℝ s) :
    Tensor.zipWith Loss.weightedLog weight value = weight * value :=
  Tensor.ext fun c => by
    simp only [Tensor.zipWith_apply, Loss.weightedLog_real, Tensor.mul_apply]

/-- Over the reals, `Loss.CrossEntropy.logClamped epsilon v` is the logarithm of `v` clamped into
`[epsilon, 1 - epsilon]`. -/
theorem Loss.CrossEntropy.logClamped_real (epsilon v : ℝ) :
    Loss.CrossEntropy.logClamped epsilon v =
      Real.log (let v := if v > epsilon then v else epsilon
        if v < 1 - epsilon then v else 1 - epsilon) := by
  simp only [Loss.CrossEntropy.logClamped]
  split_ifs <;> first
    | (exfalso; linarith)
    | simp [Context.log1p_neg, MathFunctions.log, Context.log]

/-- Over the reals, the cross-entropy of probabilities is minus the target-weighted sum of the
logarithms of the probabilities clamped into `[epsilon, 1 - epsilon]`, divided by the number of
fibers along `dim` at `.mean`. -/
theorem Tensor.crossEntropy_probabilities_eq {s : Shape} (x target : Tensor ℝ s) (dim : Fin s.rank)
    (epsilon : ℝ) (reduction : Loss.Reduction) :
    Tensor.crossEntropy (.probabilities epsilon) x target dim reduction =
      let clamp := fun v : ℝ =>
        let v := if v > epsilon then v else epsilon
        if v < 1 - epsilon then v else 1 - epsilon
      let total := Tensor.sum (target * Tensor.log (Tensor.map clamp x))
      match reduction with
      | .mean => meanOverAxisSlices (s := s) dim (-total)
      | .sum => -total := by
  have hlog : Tensor.map (Loss.CrossEntropy.logClamped epsilon) x =
      Tensor.log (Tensor.map (fun v : ℝ =>
        let v := if v > epsilon then v else epsilon
        if v < 1 - epsilon then v else 1 - epsilon) x) :=
    Tensor.ext fun c => by
      simp only [Tensor.log, Tensor.map_apply, Loss.CrossEntropy.logClamped_real]
      rfl
  cases reduction <;> simp only [Tensor.crossEntropy, Tensor.zipWith_weightedLog_real, hlog]

/-- Over the reals, binary cross-entropy is `-(y log q + (1 - y) log (1 - q))` at the probability
`q` clamped into `[epsilon, 1 - epsilon]`. -/
theorem Loss.BinaryCrossEntropy.term_eq (predicted target epsilon : ℝ) :
    let p := if predicted > epsilon then predicted else epsilon
    let q := if p < 1 - epsilon then p else 1 - epsilon
    Loss.BinaryCrossEntropy.term predicted target epsilon =
      -(target * Real.log q + (1 - target) * Real.log (1 - q)) := by
  intro p q
  simp only [Loss.BinaryCrossEntropy.term, Loss.weightedLog_real, p, q]
  split_ifs <;> first
    | (exfalso; linarith)
    | simp [Context.log1p_neg, MathFunctions.log, Context.log]

end TorchLean

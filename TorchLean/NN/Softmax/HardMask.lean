/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax.Correctness
public import TorchLean.Tensor.Layers.Attention

/-!
# The derivative of Boolean-masked softmax

The mask is fixed while the scores vary. A row with at least one allowed key normalizes the
exponentials of its allowed scores, and a row with every key blocked is the constant zero function.
The smooth weights `HardMask.weights`, their derivative `diag(w) - w wᵀ` and its
self-adjointness are in `TorchLean.NN.Softmax.FDeriv`, where unmasked softmax is their all-allowed
case. This module ties the stable implementation and its backward helper to them.

The implementation `Softmax.vec scores (some mask)` subtracts the score of the pivot, the first
maximal allowed key, before exponentiating. Over the reals that common factor cancels
(`Softmax.getScalar_vec`), and the proofs differentiate the resulting quotient. Ties for the
maximum therefore need no hypothesis: the pivot belongs to the stable evaluation, and the function
being differentiated is smooth even where the pivot changes.
-/

@[expose] public section

namespace TorchLean.Softmax
noncomputable section
open HardMask
open TorchLean.Tensor
open scoped BigOperators
open TorchLean.Vec (inner_eq_sum_mul)

/-- With a Boolean mask the stable softmax is the ordinary exponential quotient on the allowed
keys. -/
theorem getScalar_vec_mask {n : Nat}
    (scores : Tensor ℝ [n]) (mask : Tensor Bool [n]) (i : Fin n) :
    (Softmax.vec scores (some mask)).getScalar i =
      numerator mask (vectorToVec scores) i / denominator mask (vectorToVec scores) := by
  rw [getScalar_vec]
  simp only [numerator, denominator, allowed_some, vectorToVec_ofLp]
  -- `allowed_some` is `rfl`, so `simp` leaves the `Decidable` instances on `allowed`.
  rfl

/-- As Euclidean vectors, the masked stable spec and the smooth real formula `weights` are
equal. -/
theorem vectorToVec_vec_mask {n : Nat} (scores : Tensor ℝ [n])
    (mask : Tensor Bool [n]) :
    vectorToVec (Softmax.vec scores (some mask)) =
      weights mask (vectorToVec scores) := by
  ext i
  rw [vectorToVec_ofLp]
  exact Softmax.getScalar_vec_mask scores mask i

/-- Read as a map on Euclidean vectors, the masked stable implementation `Softmax.vec · (some mask)`
has derivative `weightsDerivCLM mask x` at every `x`. -/
theorem hasFDerivAt_vec_mask {n : Nat} (mask : Tensor Bool [n])
    (x : Vec n) :
    HasFDerivAt
      (fun y => vectorToVec (Softmax.vec (vectorOfVec y) (some mask)))
      (weightsDerivCLM mask x) x := by
  simpa only [Softmax.vectorToVec_vec_mask, vectorToVec_vectorOfVec] using
      hasFDerivAt_weights mask x

end
end TorchLean.Softmax

namespace TorchLean.Softmax.HardMask
open TorchLean.Tensor
open scoped BigOperators
noncomputable section
open Vec (inner_eq_sum_mul)

/-- For either value of `center`, the backward helper `Softmax.backwardFromWeights` on the
masked softmax weights applies `weightsDerivCLM mask x` to the upstream gradient. -/
theorem backward_eq_weightsDerivCLM {n : Nat} (scores gradient : Tensor ℝ [n])
    (mask : Tensor Bool [n]) (center : Bool := false) :
    vectorToVec (Softmax.backwardFromWeights
      (Softmax.vec scores (some mask)) gradient (center := center)) =
        weightsDerivCLM mask (vectorToVec scores) (vectorToVec gradient) := by
  have hw (i : Fin n) :
      (Softmax.vec scores (some mask)).getScalar i = weights mask (vectorToVec scores) i :=
    Softmax.getScalar_vec_mask scores mask i
  have hzero : gradient - Tensor.full _ (0 : ℝ) = gradient := by
    apply Tensor.ext_vector
    intro i
    simp [sub_def]
  rw [Softmax.backwardFromWeights_shift _ gradient 0 (Softmax.sum_vec_or_zero scores (some mask))
    center, hzero]
  ext i
  simp only [vectorToVec_ofLp, Softmax.getScalar_backwardFromWeights, hw, weightsDerivCLM_apply]

/-- The backward helper that attention calls is the adjoint of the Fréchet derivative of the stable
forward spec, applied to the upstream gradient.

An algebraic JVP/VJP pairing would only relate two formulas to each other. Here
`Softmax.hasFDerivAt_vec_mask` supplies the analytic derivative, so the helper is tied to the
forward function itself. -/
theorem backward_eq_fderiv {n : Nat} (scores gradient : Tensor ℝ [n])
    (mask : Tensor Bool [n]) (center : Bool := false) :
    vectorToVec (Softmax.backwardFromWeights
      (Softmax.vec scores (some mask)) gradient (center := center)) =
      (fderiv ℝ
        (fun x : Vec n => vectorToVec (Softmax.vec (vectorOfVec x) (some mask)))
        (vectorToVec scores)).adjoint (vectorToVec gradient) := by
  rw [(Softmax.hasFDerivAt_vec_mask mask (vectorToVec scores)).fderiv,
    backward_eq_weightsDerivCLM (center := center)]
  apply ext_inner_left ℝ
  intro dx
  rw [ContinuousLinearMap.adjoint_inner_right]
  exact (inner_weightsDerivCLM mask (vectorToVec scores) dx (vectorToVec gradient)).symm

end

end TorchLean.Softmax.HardMask

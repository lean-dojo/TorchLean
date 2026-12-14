/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax.HardMask
public import TorchLean.NN.FDeriv.Reindex
import TorchLean.NN.Attention.HardMask

/-!
# Rectangular attention with a Boolean mask

Query and key lengths are independent. The mask is fixed, and each row may have its own allowed
keys, including none at all. All statements concern the JVP and backward specifications as
defined, with their zero-row conventions.

The masked softmax pullback of a score matrix is symmetric under the Frobenius pairing
(`Softmax.dot_backwardFromWeights_comm`), from the analytic derivative of the row normalization in
`Softmax.HardMask`. Attention after its score product, the softmax, multiplier and value operation
of `TorchLean.Attention.weightedValues`, has a joint pairing theorem for arbitrary batch prefixes
(`Attention.dot_weightedValuesJVP`). Its multiplier may vary alongside the scores and values, while
the Boolean mask stays fixed. `TorchLean.NN.Attention.Adjoint` composes it with the score product
into the pairing of the whole attention JVP and backward
(`Tensor.dot_scaledDotProductAttentionJVP`), and `TorchLean.NN.Op.Attention` proves the joint
derivatives.
-/

@[expose] public section

namespace TorchLean

open Tensor
open scoped BigOperators
open Tensor (dotProduct)

noncomputable section

/-- The weighted-centering helper acts independently on each query row. -/
theorem Softmax.unstack_backwardFromWeights {nQ nK : Nat}
    (weights gradient : Tensor ℝ [nQ, nK]) (i : Fin nQ) (center : Bool := false) :
    (backwardFromWeights weights gradient (center := center)).unstack i =
      backwardFromWeights (weights.unstack i) (gradient.unstack i)
        (center := center) := by
  cases nQ with
  | zero => exact Fin.elim0 i
  | succ nQ =>
      cases nK <;> exact Tensor.unstack_stackLeading _ i

/-- With masked-softmax weights, the row helper `Softmax.backwardFromWeights` is symmetric
under the Frobenius pairing for rectangular score matrices.

A row need not contain an allowed key. Since the row derivative theorem covers the all-false case,
summing its inner-product identity over the query rows gives the matrix statement. -/
theorem Softmax.dot_backwardFromWeights_comm {nQ nK : Nat}
    (scores dx gradient : Tensor ℝ [nQ, nK])
    (mask : Tensor Bool [nQ, nK]) (center : Bool := false) :
    Tensor.dotProduct (backwardFromWeights
      (innermost scores (some mask)) dx (center := center)) gradient =
        Tensor.dotProduct dx (backwardFromWeights
          (innermost scores (some mask)) gradient (center := center)) := by
  rw [Tensor.dot_eq_inner, Tensor.dot_eq_inner,
    Tensor.inner_eq_sum_unstack, Tensor.inner_eq_sum_unstack]
  apply Finset.sum_congr rfl
  intro i _
  simp only [unstack_backwardFromWeights (center := center),
    unstack_innermost_matrix, Option.map_some]
  rw [← Tensor.dot_eq_inner, ← Tensor.dot_eq_inner,
    dot_eq_inner_vectorToVec, dot_eq_inner_vectorToVec,
    HardMask.backward_eq_weightsDerivCLM (center := center),
    HardMask.backward_eq_weightsDerivCLM (center := center)]
  exact HardMask.inner_weightsDerivCLM
    (mask.unstack i) (vectorToVec (scores.unstack i))
    (vectorToVec (dx.unstack i)) (vectorToVec (gradient.unstack i))

/-- `Attention.weightedValuesJVP` and `Attention.weightedValuesBackward` are adjoint over
any batch prefix, with tangents for the scores, the values and the multiplier.

An absent mask allows every key, and a present one stays fixed. No row needs an allowed key,
because `Softmax.HardMask` includes the zero-row derivative. Over a batch prefix the pairing is a
sum of independent Frobenius pairings.
-/
theorem Attention.dot_weightedValuesJVP {batch : Shape} {rows keys width : Nat}
    (scores deltaScores multiplier deltaMultiplier : Tensor ℝ (batch ++ [rows, keys]))
    (value deltaValue : Tensor ℝ (batch ++ [keys, width]))
    (gradient : Tensor ℝ (batch ++ [rows, width]))
    (mask : Option (Tensor Bool [rows, keys])) :
    let weights := Attention.weights (batch := batch) scores mask
    let backward := weightedValuesBackward (batch := batch) weights value multiplier
      gradient
    Tensor.dotProduct (weightedValuesJVP (batch := batch) weights value multiplier
        deltaScores deltaValue deltaMultiplier)
        gradient =
      Tensor.dotProduct deltaScores backward.1 +
        (Tensor.dotProduct deltaValue backward.2.1 +
          Tensor.dotProduct deltaMultiplier backward.2.2) := by
  rw [weights_eq_weightsFast,
    weightedValuesBackward_eq_weightedValuesBackwardFast,
    weightedValuesJVP_eq_weightedValuesJVPFast]
  induction batch with
  | scalar =>
    change Tensor ℝ [rows, keys] at scores deltaScores multiplier deltaMultiplier
    change Tensor ℝ [keys, width] at value deltaValue
    change Tensor ℝ [rows, width] at gradient
    let fixedMask := mask.getD (Tensor.full [rows, keys] true)
    let weights := Softmax.innermost scores (some fixedMask)
    let upstream := Tensor.matmul gradient (Tensor.permute value
        (Shape.adjacentSwap [keys, width] 0) (Shape.swapAdjacentAtDepth [keys, width] 0))
    simp only [weightsFast, Softmax.innermost_getD_allTrueMask scores mask,
      weightedValuesBackwardFast, weightedValuesBackwardSlice,
      weightedValuesJVPFast, weightedValuesJVPSlice,
      Numeric.QuotientArithmetic.supported_real, Bool.not_false, Bool.false_eq_true, ↓reduceIte,
      scaledProductsSlice_one Numeric.QuotientArithmetic.supported_real,
      scaledProductsSlice_two Numeric.QuotientArithmetic.supported_real,
      Tensor.scale_one]
    change Tensor.dotProduct ((Tensor.matmul ((Softmax.backwardFromWeights weights deltaScores
        (center := true) *
            multiplier) +
          (weights * deltaMultiplier)) value) +
        Tensor.matmul (weights * multiplier) deltaValue) gradient =
      Tensor.dotProduct deltaScores (Softmax.backwardFromWeights weights
          (upstream * multiplier) (center := true)) +
        (Tensor.dotProduct deltaValue (Tensor.matmul (Tensor.permute (weights * multiplier)
            (Shape.adjacentSwap [rows, keys] 0) (Shape.swapAdjacentAtDepth [rows, keys] 0))
          gradient) + Tensor.dotProduct deltaMultiplier (weights * upstream))
    -- `ac_rfl` matches atoms syntactically, so the rewrite must keep the real instances.
    have hmul : ∀ {shape : Shape} (x y z : Tensor ℝ shape),
        Tensor.dotProduct (x * y) z = Tensor.dotProduct x (y * z) :=
      fun x y z => Tensor.dot_elemwise_adjoint x y z
    rw [Tensor.dot_add_left, Tensor.dot_matmul_right_adjoint,
      Tensor.dot_matmul_left_adjoint,
      Tensor.dot_add_left, hmul, mul_comm multiplier upstream,
      Softmax.dot_backwardFromWeights_comm scores deltaScores (upstream * multiplier) fixedMask
        (center := true),
      mul_comm weights deltaMultiplier, hmul]
    ac_rfl
  | dim n batch ih =>
    simp only [weightsFast, weightedValuesBackwardFast,
      weightedValuesJVPFast, Tensor.readArray_ofFn]
    simp only [List.cons_append, Tensor.dot_eq_inner, Tensor.inner_eq_sum_unstack,
      Tensor.unstack_stackLeading]
    simp_rw [← Tensor.dot_eq_inner]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => ih (scores.unstack i) (deltaScores.unstack i)
      (multiplier.unstack i) (deltaMultiplier.unstack i) (value.unstack i)
      (deltaValue.unstack i) (gradient.unstack i)

end

end TorchLean

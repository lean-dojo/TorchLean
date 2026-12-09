/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax
public import TorchLean.Tensor.Layers.Attention

/-!
# Hard masking with an all-true mask

`TorchLean.Tensor.scaledDotProductAttention`, its backward pass and its forward-mode derivative
normalize the scores with `TorchLean.Softmax.innermost` and the optional Boolean mask. The softmax
reads the mask only through `Softmax.allowed`, so a mask that allows every position gives the
unmasked weights on every carrier, and the three agree with and without it.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

section

variable {α : Type} [Storage α] [Context α]

/-- Two masks that allow the same keys give the same stable softmax row. -/
theorem Softmax.vec_congr_allowed {n : Nat} (scores : Tensor α [n])
    {mask mask' : Option (Tensor Bool [n])} (h : ∀ j, allowed mask j = allowed mask' j) :
    vec scores mask = vec scores mask' := by
  have hfun : allowed mask = allowed mask' := funext h
  unfold vec pivot? shiftedExp
  rw [hfun]

/-- Masked softmax with every entry allowed is the unmasked stable kernel. -/
theorem Softmax.vec_allTrue {n : Nat} (scores : Tensor α [n]) :
    vec scores (some (Tensor.full _ true)) = vec scores :=
  vec_congr_allowed scores fun j => by simp [allowed, Tensor.getScalar_full]

/-- Row-wise softmax under the all-true mask `Tensor.full [nQ, nK] true` is the unmasked row-wise
softmax. -/
theorem Softmax.innermost_allTrueMask {nQ nK : Nat} (scores : Tensor α [nQ, nK]) :
    innermost scores (some (Tensor.full [nQ, nK] true)) = innermost scores := by
  apply Tensor.ext_get2
  intro i j
  rw [Tensor.get2_eq_getScalar_unstack, Tensor.get2_eq_getScalar_unstack,
    unstack_innermost_matrix, unstack_innermost_matrix]
  simp only [Option.map_some, Option.map_none, Tensor.unstack_full]
  rw [vec_allTrue]

/-- An absent mask reads as the all-true mask. -/
theorem Softmax.innermost_getD_allTrueMask {nQ nK : Nat} (scores : Tensor α [nQ, nK])
    (mask : Option (Tensor Bool [nQ, nK])) :
    innermost scores mask = innermost scores (some (mask.getD (Tensor.full [nQ, nK] true))) := by
  cases mask with
  | none => exact (innermost_allTrueMask scores).symm
  | some mask => rfl

/-- The all-true mask leaves the row weights of score matrices over any batch axes unchanged. -/
theorem Attention.weights_allTrueMask {batch : Shape} {rows keys : Nat}
    (scores : Tensor α (batch ++ [rows, keys])) :
    weights scores (some (Tensor.full [rows, keys] true)) = weights scores none :=
  Tensor.ext fun c => by simp only [weights_apply, Softmax.innermost_allTrueMask]

/-- Supplying the all-true mask to scaled dot-product attention is the same as supplying no mask,
over any batch axes, with or without a multiplier, in either schedule. -/
theorem Tensor.scaledDotProductAttention_allTrueMask {batch : Shape} {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (weights : Option (Tensor α (batch ++ [rows, keys]))) (schedule : Softmax.Schedule) :
    Tensor.scaledDotProductAttention query key value scale (some (Tensor.full [rows, keys] true))
        weights schedule =
      Tensor.scaledDotProductAttention query key value scale none weights schedule := by
  cases schedule with
  | twoPass =>
    dsimp only [Tensor.scaledDotProductAttention]
    rw [Attention.weights_allTrueMask]
  | online blocks =>
    dsimp only [Tensor.scaledDotProductAttention]
    refine Tensor.ext fun c => ?_
    rw [Attention.online_apply, Attention.online_apply]
    simp only [Option.elim_some, Option.elim_none, Option.map_some, Option.map_none,
      Tensor.full_apply, Tensor.unstack_full, Softmax.vec_allTrue]

/-- The all-true mask leaves the attention backward pass unchanged, over any batch axes, with or
without a multiplier. -/
theorem Tensor.scaledDotProductAttentionBackward_allTrueMask {batch : Shape}
    {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (gradient : Tensor α (batch ++ [rows, width])) :
    scaledDotProductAttentionBackward query key value scale
        (some (Tensor.full [rows, keys] true)) weights gradient =
      scaledDotProductAttentionBackward query key value scale none weights gradient := by
  simp only [scaledDotProductAttentionBackward, Attention.weights_allTrueMask]

/-- The all-true mask leaves the attention forward-mode derivative unchanged, over any batch axes,
with or without a multiplier. -/
theorem Tensor.scaledDotProductAttentionJVP_allTrueMask {batch : Shape}
    {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (dQuery : Tensor α (batch ++ [rows, depth])) (dKey : Tensor α (batch ++ [keys, depth]))
    (dValue : Tensor α (batch ++ [keys, width]))
    (dWeights : Option (Tensor α (batch ++ [rows, keys]))) :
    scaledDotProductAttentionJVP query key value scale (some (Tensor.full [rows, keys] true))
        weights dQuery dKey dValue dWeights =
      scaledDotProductAttentionJVP query key value scale none weights dQuery dKey dValue
        dWeights := by
  simp only [scaledDotProductAttentionJVP, Attention.weights_allTrueMask]

end

end TorchLean

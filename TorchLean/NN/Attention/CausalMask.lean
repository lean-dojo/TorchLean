/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax

/-!
# Causal attention mask laws

Under `causalMask nQ nK diagonal` query `i` may attend to key `j` when `j ≤ i + diagonal`, and the
future mask, its complement, holds when `i + diagonal < j`. The theorems here prove these readings,
the blocking laws that follow from them and their consequence for attention: `Softmax.innermost`
with the mask gives a blocked entry a zero softmax numerator and so zero weight.

Real numbers have no negative infinity, and the zero numerator is what a `-∞` logit would
contribute through `exp`. The laws are about the specification and do not cover native attention
implementations.

References:
- Vaswani et al., “Attention Is All You Need”, 2017.
- PyTorch `scaled_dot_product_attention`, whose mask interface is the runtime analogue of this spec.
  https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-!
## Pointwise access

The causal mask is lower triangular, a Boolean tensor built entry by entry, so its access lemma
is definitional. As a `[simp]` lemma it lets larger attention proofs read a mask entry without
unfolding the tensor constructors. The future mask, strictly upper triangular, is the negation of
each entry.
-/

/-- Reading `causalMask nQ nK diagonal` at row `i`, column `j` returns exactly
`j ≤ i + diagonal`. -/
@[simp] theorem Attention.get2_causalMask {nQ nK diagonal : Nat} (i : Fin nQ) (j : Fin nK) :
    Tensor.get2 (causalMask nQ nK diagonal) i j = decide (j.val ≤ i.val + diagonal) := by
  simp [causalMask, Tensor.get2]

/-- The future mask, the complement of the causal mask, holds at row `i`, column `j` exactly when
`i + diagonal < j`. -/
theorem Attention.not_get2_causalMask {nQ nK diagonal : Nat} (i : Fin nQ) (j : Fin nK) :
    (!Tensor.get2 (causalMask nQ nK diagonal) i j) = decide (i.val + diagonal < j.val) := by
  rw [get2_causalMask, ← decide_not]
  exact decide_eq_decide.mpr Nat.not_le

/-!
## Causal blocking and past visibility

The causal mask blocks every key past the diagonal and allows every other one.
-/

/-- A causal mask rejects every key position past the diagonal. -/
theorem Attention.get2_causalMask_eq_false_of_lt {nQ nK diagonal : Nat} (i : Fin nQ)
    (j : Fin nK) (hij : i.val + diagonal < j.val) :
    Tensor.get2 (causalMask nQ nK diagonal) i j = false := by
  simp [Nat.not_le_of_gt hij]

/-- A causal mask admits every key position up to the diagonal. -/
theorem Attention.get2_causalMask_eq_true_of_le {nQ nK diagonal : Nat} (i : Fin nQ)
    (j : Fin nK) (hji : j.val ≤ i.val + diagonal) :
    Tensor.get2 (causalMask nQ nK diagonal) i j = true := by
  simp [hji]

/-!
## Exact hard-mask attention weights

The masked softmax gives a blocked entry a zero numerator by definition, so over `ℝ` its weight
is zero. A causal non-interference argument for a model takes these zero weights as its
attention-level step.
-/

/-- Any blocked coordinate of a masked softmax vector has exactly zero weight. -/
theorem Softmax.vec_blocked_eq_zero {n : Nat} (scores : Tensor ℝ [n]) (mask : Tensor Bool [n])
    (j : Fin n) (hblocked : Tensor.getScalar mask j = false) :
    Tensor.getScalar (vec scores (some mask)) j = 0 := by
  rw [getScalar_vec]
  simp [hblocked]

/-- Any blocked coordinate of a row-wise masked softmax matrix has exactly zero weight. -/
theorem Softmax.innermost_blocked_eq_zero {nQ nK : Nat} (scores : Tensor ℝ [nQ, nK])
    (mask : Tensor Bool [nQ, nK]) (i : Fin nQ) (j : Fin nK)
    (hblocked : Tensor.get2 mask i j = false) :
    Tensor.get2 (innermost scores (some mask)) i j = 0 := by
  rw [Tensor.get2_eq_getScalar_unstack, unstack_innermost_matrix]
  exact vec_blocked_eq_zero _ _ j (by rwa [← Tensor.get2_eq_getScalar_unstack])

/-- Under the causal mask, row-wise softmax over `ℝ` gives query `i` zero weight on every key
`j` with `i + diagonal < j`. -/
theorem Softmax.innermost_causalMask_eq_zero {nQ nK diagonal : Nat} (scores : Tensor ℝ [nQ, nK])
    (i : Fin nQ) (j : Fin nK) (hij : i.val + diagonal < j.val) :
    Tensor.get2 (innermost scores (some (Attention.causalMask nQ nK diagonal))) i j = 0 :=
  innermost_blocked_eq_zero scores _ i j (Attention.get2_causalMask_eq_false_of_lt i j hij)

end TorchLean

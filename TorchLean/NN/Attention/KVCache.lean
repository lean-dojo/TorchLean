/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Attention.CausalMask
public import TorchLean.Tensor.Reduce.Sum

/-!
# Cached decoding of causal attention equals recomputation

Autoregressive decoding with a key-value cache (`nn.Layer.MultiheadAttention.step`) attends from the
new positions over the keys and values of every position so far, under the rows
`causalMask new (past + new) past` of the causal mask, instead of recomputing the attention of the
whole sequence. Two facts about scaled dot-product attention (`Tensor.scaledDotProductAttention`,
the two-pass schedule, one matrix of the batch: one head) make the two agree, and this file proves
both:

- `scaledDotProductAttention_step`, at every scalar type and exactly: the rows of the new queries
  over the keys and values of all `past + new` positions, under those mask rows, are the rows
  `past, ..., past + new - 1` of the causal attention of the whole sequence. It follows from
  `get2_scaledDotProductAttention_congr`: an output row reads only its own query row and mask row,
  besides the keys and values.
- `scaledDotProductAttention_causal_prefix`, over `ℝ`: the first `past` rows of the causal
  attention of `past + new` positions are the causal attention of the first `past` positions alone,
  so later positions change neither the earlier outputs nor, through them, the keys and values a
  stacked layer computes from those outputs, which the cache keeps.

So for every head, every length, scale and width, decoding one or more positions at a time with
the cache gives the attention of recomputing the whole prefix. In floating point the step is the
same computation as the full pass's row (same products, same reduction order), and the prefix
fact holds up to the blocked keys' zero terms; the CUDA test `TorchLeanTest.Models.Decode` measures
both for whole stacks.

Scope: the attention core of one head (scores, masked softmax, value product). That the projection
of the queries, keys and values, the head split and merge, the normalizations and the feed-forward
networks act on each position alone, which carries these facts from the core to a layer and a
stack, is not proved here; `TorchLeanTest.Models.Decode` checks the layer and stack programs of
`TorchLean.Transformer` against the full forward pass on CUDA.
-/

@[expose] public section

namespace TorchLean.Attention

open TorchLean.Tensor

/-- Entry `(i, c)` of unbatched two-pass attention reads only row `i` of the queries and of the
mask, besides the keys and values: two query matrices and masks that agree on rows `i` and `i'`
give the same entries there, at every scalar type. -/
theorem get2_scaledDotProductAttention_congr {α : Type} [Storage α] [Context α]
    {rows rows' keys depth width : Nat}
    (query : Tensor α [rows, depth]) (query' : Tensor α [rows', depth])
    (key : Tensor α [keys, depth]) (value : Tensor α [keys, width]) (scale : α)
    (mask : Tensor Bool [rows, keys]) (mask' : Tensor Bool [rows', keys])
    {i : Fin rows} {i' : Fin rows'}
    (hq : ∀ d, get2 query i d = get2 query' i' d)
    (hm : ∀ j, get2 mask i j = get2 mask' i' j) (c : Fin width) :
    get2 (scaledDotProductAttention (batch := []) query key value scale (some mask)) i c =
      get2 (scaledDotProductAttention (batch := []) query' key value scale (some mask')) i' c := by
  rw [scaledDotProductAttention_unbatched, scaledDotProductAttention_unbatched, get2_matmul,
    get2_matmul]
  have hS : Tensor.unstack (Attention.scaledProductsSlice (fun _ : Fin 1 => query)
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale) i =
      Tensor.unstack (Attention.scaledProductsSlice (fun _ : Fin 1 => query')
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale)
        i' := by
    refine Tensor.ext fun ⟨k, u⟩ => ?_
    cases u
    rw [Tensor.unstack_apply, Tensor.unstack_apply]
    exact Attention.scaledProductsSlice_congr _ _ (fun _ d => hq d) (fun _ _ => rfl)
  have hM : Tensor.unstack mask i = Tensor.unstack mask' i' := by
    refine Tensor.ext fun ⟨k, u⟩ => ?_
    cases u
    rw [Tensor.unstack_apply, Tensor.unstack_apply]
    exact hm k
  have hW : ∀ k, get2 (Softmax.innermost (Attention.scaledProductsSlice (fun _ : Fin 1 => query)
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale)
        (some mask)) i k =
      get2 (Softmax.innermost (Attention.scaledProductsSlice (fun _ : Fin 1 => query')
        (fun _ => Tensor.permute key (Shape.adjacentSwap [keys, depth] 0) [depth, keys]) scale)
        (some mask')) i' k := by
    intro k
    rw [get2_eq_getScalar_unstack, get2_eq_getScalar_unstack, Softmax.unstack_innermost_matrix,
      Softmax.unstack_innermost_matrix, Option.map_some, Option.map_some, hS, hM]
  simp only [hW]

/-- The cached decoding step of one head, at every scalar type: the `new` query rows attending
over the keys and values of all `past + new` positions under the causal mask rows
`causalMask new (past + new) past` give exactly rows `past + j` of the causal attention of the
whole sequence, when they are its query rows `past + j`. -/
theorem scaledDotProductAttention_step {α : Type} [Storage α] [Context α]
    {past new depth width : Nat}
    (query : Tensor α [past + new, depth]) (queryNew : Tensor α [new, depth])
    (key : Tensor α [past + new, depth]) (value : Tensor α [past + new, width]) (scale : α)
    (hq : ∀ j d, get2 queryNew j d = get2 query (Fin.natAdd past j) d)
    (j : Fin new) (c : Fin width) :
    get2 (scaledDotProductAttention (batch := []) queryNew key value scale
        (some (causalMask new (past + new) past))) j c =
      get2 (scaledDotProductAttention (batch := []) query key value scale
        (some (causalMask (past + new)))) (Fin.natAdd past j) c := by
  refine get2_scaledDotProductAttention_congr _ _ _ _ _ _ _ (hq j) (fun k => ?_) c
  simp only [Attention.get2_causalMask, Fin.val_natAdd, Nat.add_zero, Nat.add_comm]

/-- Over `ℝ`, an entry of a row-wise masked softmax is the allowed exponential of its score over
the sum of the allowed exponentials of its row, `0` when blocked. -/
theorem get2_innermost_real {m n : Nat} (scores : Tensor ℝ [m, n]) (mask : Tensor Bool [m, n])
    (i : Fin m) (j : Fin n) :
    get2 (Softmax.innermost scores (some mask)) i j =
      (if get2 mask i j then Real.exp (get2 scores i j) else 0) /
        ∑ k, (if get2 mask i k then Real.exp (get2 scores i k) else 0) := by
  rw [get2_eq_getScalar_unstack, Softmax.unstack_innermost_matrix, Option.map_some,
    Softmax.getScalar_vec]
  simp only [Softmax.allowed_some, get2_eq_getScalar_unstack]
  rfl

/-- Causal prefix stability over `ℝ`: the first `past` rows of the causal attention of
`past + new` positions are the causal attention of the first `past` positions alone, when the
queries, keys and values of those positions agree. -/
theorem scaledDotProductAttention_causal_prefix {past new depth width : Nat}
    (query key : Tensor ℝ [past + new, depth]) (value : Tensor ℝ [past + new, width])
    (queryPast keyPast : Tensor ℝ [past, depth]) (valuePast : Tensor ℝ [past, width])
    (scale : ℝ)
    (hq : ∀ i d, get2 queryPast i d = get2 query (Fin.castAdd new i) d)
    (hk : ∀ i d, get2 keyPast i d = get2 key (Fin.castAdd new i) d)
    (hv : ∀ i c, get2 valuePast i c = get2 value (Fin.castAdd new i) c)
    (i : Fin past) (c : Fin width) :
    get2 (scaledDotProductAttention (batch := []) query key value scale
        (some (causalMask (past + new)))) (Fin.castAdd new i) c =
      get2 (scaledDotProductAttention (batch := []) queryPast keyPast valuePast scale
        (some (causalMask past))) i c := by
  rw [scaledDotProductAttention_unbatched, scaledDotProductAttention_unbatched,
    get2_matmul_eq_sum, get2_matmul_eq_sum, Fin.sum_univ_add]
  set S := Attention.scaledProductsSlice (fun _ : Fin 1 => query)
    (fun _ => Tensor.permute key (Shape.adjacentSwap [past + new, depth] 0) [depth, past + new])
    scale
  set S' := Attention.scaledProductsSlice (fun _ : Fin 1 => queryPast)
    (fun _ => Tensor.permute keyPast (Shape.adjacentSwap [past, depth] 0) [depth, past]) scale
  -- The scores of the first `past` keys agree.
  have hS : ∀ j : Fin past, get2 S (Fin.castAdd new i) (Fin.castAdd new j) = get2 S' i j := by
    intro j
    exact Attention.scaledProductsSlice_congr _ _ (fun _ d => (hq i d).symm) (fun _ d => by
      rw [get2_permute_adjacentSwap, get2_permute_adjacentSwap, hk])
  -- Every later key is blocked for the row.
  have hblocked : ∀ k : Fin new,
      get2 (causalMask (past + new)) (Fin.castAdd new i) (Fin.natAdd past k) = false := by
    intro k
    apply Attention.get2_causalMask_eq_false_of_lt
    simp only [Fin.val_castAdd, Fin.val_natAdd, Nat.add_zero]
    omega
  have hmask : ∀ j : Fin past,
      get2 (causalMask (past + new)) (Fin.castAdd new i) (Fin.castAdd new j) =
        get2 (causalMask past) i j := by
    intro j
    simp only [Attention.get2_causalMask, Fin.val_castAdd]
  have hden : (∑ k, (if get2 (causalMask (past + new)) (Fin.castAdd new i) k then
        Real.exp (get2 S (Fin.castAdd new i) k) else 0)) =
      ∑ k, (if get2 (causalMask past) i k then Real.exp (get2 S' i k) else 0) := by
    rw [Fin.sum_univ_add]
    simp only [hblocked, hmask, hS, Bool.false_eq_true, ↓reduceIte, Finset.sum_const_zero,
      add_zero]
  have hW : ∀ j : Fin past,
      get2 (Softmax.innermost S (some (causalMask (past + new)))) (Fin.castAdd new i)
          (Fin.castAdd new j) =
        get2 (Softmax.innermost S' (some (causalMask past))) i j := by
    intro j
    rw [get2_innermost_real, get2_innermost_real, hden, hmask, hS]
  have hzero : ∀ k : Fin new,
      get2 (Softmax.innermost S (some (causalMask (past + new)))) (Fin.castAdd new i)
          (Fin.natAdd past k) = 0 := by
    intro k
    rw [get2_innermost_real, hblocked]
    simp
  simp only [hW, hzero, zero_mul, Finset.sum_const_zero, add_zero, hv]

end TorchLean.Attention

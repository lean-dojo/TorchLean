/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Attention
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Op.Table.Attention
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Op.Table.Movement
public import TorchLean.NN.Ops.Pure

/-!
# Composed and fused multi-head attention agree over the reals

`nn.Layer.MultiheadAttention.forward` records multi-head attention as a graph of `linear`,
`reshape`, `permute`, `scaledMatmul` and `attentionFromScores` nodes, with `softmax` or
`maskedSoftmax`, `rand`, `dropout` and `matmul` nodes, and `detach` and `select` nodes where the
mask has a row that allows no key, in place of `attentionFromScores` under probability dropout at
a nonzero rate in training (`nn.functional.attentionFromScores`); it is the only form with
projection biases, probability dropout and cross-attention. `Op.multiheadAttention` is one fused
self-attention node whose rule forward runs `TorchLean.MultiheadAttention.forward` on every batch
row. For self-attention (one input as both the queries and the keys) without biases and dropout,
`nn.Layer.MultiheadAttention.forward_eq_multiheadAttention` proves the two return the same tensor
under the pure interpreter over `ℝ`.

The proof is definitional except at one step: the composed path multiplies the softmax
probabilities by an explicit tensor of ones before the value product (`Attention.weightedValues`
with `some (full _ 1)`), while the fused node's `Tensor.scaledDotProductAttention` has no
multiplier. Both paths compute the scores with the same `Attention.scaledProductsSlice` and the
same reduction orders, so they agree for every scalar whose product with one is the identity. The
theorem is stated over `ℝ`, where that holds by `mul_one`; IEEE `w * 1 = w` holds as well, but
`Context` does not state it, so the `Float` agreement is not proved here.

Over any batch prefix and at every scalar, each matrix of the batch of attention (each head of a
multi-head call) is computed from its own operands alone.
`Tensor.batchSlice_scaledDotProductAttention`,
`Tensor.batchSlice_scaledDotProductAttentionBackward` and
`Tensor.batchSlice_scaledDotProductAttentionJVP` show that a batch slice of the value, of each
cotangent and of the tangent is that of the attention without batch axes at the slices of the
operands, in both schedules and with or without a multiplier.
`Op.scaledDotProductAttention_forward_batchSlice` and
`Op.scaledDotProductAttention_backward_batchSlice` state the same of the node's rule. So for every
split of the heads into parts, the results of the parts are the matrices of the whole call.
-/

public section

namespace TorchLean.Tensor

variable {α : Type} [Storage α]

/-- Reshaping the trailing axes commutes with slicing the outer axis: slice `i` of `x` reshaped to
`m :: t` is slice `i` of `x` reshaped to `t`. -/
theorem unstack_reshape {m : Nat} {s t : Shape} (x : Tensor α (m :: s))
    (h : (Shape.dim m s).size = (Shape.dim m t).size) (h' : s.size = t.size) (i : Fin m) :
    Tensor.unstack (Tensor.reshape x (m :: t) h) i = Tensor.reshape (Tensor.unstack x i) t h' := by
  refine Tensor.ext fun c => ?_
  rw [unstack_apply, reshape_apply, reshape_apply, unstack_apply]
  congr 1
  apply Shape.Coord.linearize_injective
  rw [Shape.Coord.linearize_unlinearize, Shape.Coord.linearize_cons, Shape.Coord.linearize_cons,
    Shape.Coord.linearize_unlinearize]
  apply Fin.ext
  simp only [finProdFinEquiv, h', Equiv.coe_fn_mk, Fin.val_cast]
  rfl

/-- Slice `i` of `Linear.batchForward` over the leading axes `[b, n]` is `Linear.batchForward` over
`[n]` of slice `i` of the input. -/
private theorem unstack_linearBatchForward [Context α] {b n inDim outDim : Nat}
    (layer : Linear α inDim outDim) (x : Tensor α [b, n, inDim]) (i : Fin b) :
    Tensor.unstack (Linear.batchForward [b, n] layer x) i =
      Linear.batchForward [n] layer (Tensor.unstack x i : Tensor α [n, inDim]) := by
  simp only [Linear.batchForward, mapLeading_dim, unstack_stackLeading]

private theorem unstack_project [Context α] {b n mw h hw : Nat}
    (x : Tensor α [b, n, mw]) (w : Tensor α [h * hw, mw])
    (hsz : Shape.size [b, n, h * hw] = Shape.size [b, n, h, hw])
    (hp : Shape.swapAdjacentAtDepth [b, n, h, hw] 1 =
      Shape.permute [b, n, h, hw] (Shape.adjacentSwap [b, n, h, hw] 1)) (i : Fin b) :
    Tensor.unstack (Tensor.permute (Tensor.reshape (Linear.batchForward [b, n]
        { weight := w, bias := Tensor.zeros [h * hw] } x) [b, n, h, hw] hsz)
        (Shape.adjacentSwap [b, n, h, hw] 1) (Shape.swapAdjacentAtDepth [b, n, h, hw] 1) hp) i =
      MultiheadAttention.splitHeads (MultiheadAttention.project w (Tensor.unstack x i)) h hw
        rfl := by
  have key : Tensor.unstack (Tensor.reshape (Linear.batchForward [b, n]
      { weight := w, bias := Tensor.zeros [h * hw] } x) [b, n, h, hw] hsz) i =
        Tensor.reshape (MultiheadAttention.project w (Tensor.unstack x i)) [n, h, hw]
          (by simp [Shape.size]) := by
    rw [unstack_reshape _ _ (by simp [Shape.size]), unstack_linearBatchForward]
    rfl
  refine Tensor.ext fun c => ?_
  obtain ⟨a, d, e, ⟨⟩⟩ := c
  have := congrArg (fun t => Tensor.get t (d, a, e, ())) key
  simp only [unstack_apply] at this
  rw [unstack_apply, permute_adjacentSwap_apply]
  simp only [MultiheadAttention.splitHeads]
  rw [permute_adjacentSwap_apply]
  exact this


private theorem batchSlice_pair {b h : Nat} {s : Shape} (x : Tensor α ([b, h] ++ s)) (i : Fin b)
    (j : Fin h) :
    x.batchSlice (i, j, ()) = Tensor.unstack (Tensor.unstack x i) j := by
  rw [batchSlice_mk, batchSlice_mk, batchSlice_unit]

/-- A batch slice of `Attention.weightedValues` is the product of the weights' slice, times the
multiplier's slice when there is one, with the values' slice. -/
theorem Attention.batchSlice_weightedValues [Context α] {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys]))) (p : batch.Coord) :
    (Attention.weightedValues weights value multiplier).batchSlice p =
      Tensor.matmul (multiplier.elim (weights.batchSlice p) fun multiplier =>
        weights.batchSlice p * multiplier.batchSlice p) (value.batchSlice p) :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.weightedValues_apply]
    simp only [Equiv.apply_symm_apply]

/-- A batch slice of `Attention.scaledMatmul` with unbroadcast operands is
`Attention.scaledProductsSlice` of the operands' slices. -/
theorem Attention.batchSlice_scaledMatmul [Context α] {batch : Shape} {m n p : Nat}
    (left : Tensor α (batch ++ [m, n])) (right : Tensor α (batch ++ [n, p])) (scale : α)
    (c : batch.Coord) :
    (Attention.scaledMatmul (Shape.CanBroadcastTo.refl batch) (Shape.CanBroadcastTo.refl batch)
        left right scale).batchSlice c =
      Attention.scaledProductsSlice (fun _ : Fin 1 => left.batchSlice c)
        (fun _ => right.batchSlice c) scale :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.scaledMatmul]
    simp only [broadcast_self]
    rw [Attention.scaledProducts_apply]
    simp only [Equiv.apply_symm_apply]


private theorem unstack_unstack_permute_swap2 {b h n w : Nat} (x : Tensor α [b, h, n, w])
    (hp : Shape.swapAdjacentAtDepth [b, h, n, w] 2 =
      Shape.permute [b, h, n, w] (Shape.adjacentSwap [b, h, n, w] 2)) (i : Fin b) (j : Fin h) :
    Tensor.unstack (Tensor.unstack (Tensor.permute x (Shape.adjacentSwap [b, h, n, w] 2)
        (Shape.swapAdjacentAtDepth [b, h, n, w] 2) hp) i) j =
      Tensor.permute (Tensor.unstack (Tensor.unstack x i) j) (Shape.adjacentSwap [n, w] 0) [w, n]
        (by tensor_shape) := by
  refine Tensor.ext fun c => ?_
  obtain ⟨a, d, ⟨⟩⟩ := c
  rw [unstack_apply, unstack_apply, permute_adjacentSwap_apply, permute_adjacentSwap_apply,
    unstack_apply, unstack_apply]
  rfl

private theorem attention_head {b h n w : Nat} (q k v : Tensor ℝ [b, h, n, w]) (scale : ℝ)
    (mask : Option (Tensor Bool [n, n]))
    (hp : Shape.swapAdjacentAtDepth [b, h, n, w] 2 =
      Shape.permute [b, h, n, w] (Shape.adjacentSwap [b, h, n, w] 2)) (i : Fin b) (j : Fin h) :
    Tensor.unstack (Tensor.unstack (Attention.weightedValues (batch := [b, h])
        (Attention.weights (Attention.scaledMatmul (batch := [b, h])
          (Shape.CanBroadcastTo.refl _) (Shape.CanBroadcastTo.refl _) q
          (Tensor.permute k (Shape.adjacentSwap [b, h, n, w] 2)
            (Shape.swapAdjacentAtDepth [b, h, n, w] 2) hp) scale) mask) v
        (some (Tensor.full ([b, h] ++ [n, n]) 1))) i) j =
      Tensor.scaledDotProductAttention (batch := []) (Tensor.unstack (Tensor.unstack q i) j)
        (Tensor.unstack (Tensor.unstack k i) j) (Tensor.unstack (Tensor.unstack v i) j) scale
        mask := by
  have hOnes : ∀ t : Tensor ℝ [n, n],
      t * Tensor.batchSlice (batch := [b, h]) (s := [n, n]) (Tensor.full ([b, h] ++ [n, n]) (1 : ℝ))
        (i, j, ()) = t :=
    fun t => Tensor.ext fun c => by
      rw [Tensor.mul_apply, batchSlice_apply]
      erw [full_apply]
      exact mul_one _
  rw [← batchSlice_pair, Attention.batchSlice_weightedValues]
  simp only [Option.elim_some, hOnes]
  rw [Attention.batchSlice_weights, Attention.batchSlice_scaledMatmul, batchSlice_pair,
    batchSlice_pair, batchSlice_pair, unstack_unstack_permute_swap2,
    scaledDotProductAttention_unbatched]

private theorem unstack_permute_swap1 {b h n w : Nat} (x : Tensor α [b, h, n, w])
    (hp : Shape.swapAdjacentAtDepth [b, h, n, w] 1 =
      Shape.permute [b, h, n, w] (Shape.adjacentSwap [b, h, n, w] 1)) (i : Fin b) :
    Tensor.unstack (Tensor.permute x (Shape.adjacentSwap [b, h, n, w] 1)
        (Shape.swapAdjacentAtDepth [b, h, n, w] 1) hp) i =
      Tensor.permute (Tensor.unstack x i) (Shape.adjacentSwap [h, n, w] 0) [n, h, w]
        (by tensor_shape) := by
  refine Tensor.ext fun c => ?_
  obtain ⟨a, d, e, ⟨⟩⟩ := c
  rw [unstack_apply, permute_adjacentSwap_apply, permute_adjacentSwap_apply, unstack_apply]
  rfl

private theorem unstack_combine [Context α] {b h n w p : Nat}
    (A : Tensor α [b, h, n, w]) (wo : Tensor α [p, h * w])
    (hp : Shape.swapAdjacentAtDepth [b, h, n, w] 1 =
      Shape.permute [b, h, n, w] (Shape.adjacentSwap [b, h, n, w] 1))
    (hsz : Shape.size (Shape.swapAdjacentAtDepth [b, h, n, w] 1) = Shape.size [b, n, h * w])
    (i : Fin b) :
    Tensor.unstack (Linear.batchForward [b, n] { weight := wo, bias := Tensor.zeros [p] }
        (Tensor.reshape (Tensor.permute A (Shape.adjacentSwap [b, h, n, w] 1)
          (Shape.swapAdjacentAtDepth [b, h, n, w] 1) hp) [b, n, h * w] hsz)) i =
      MultiheadAttention.project wo (MultiheadAttention.combineHeads (Tensor.unstack A i)) := by
  rw [unstack_linearBatchForward, unstack_reshape _ _ (by simp [Shape.size]),
    unstack_permute_swap1]
  rfl

/-! ## Each batch matrix of attention on its own

Operation by operation, a batch slice of the result is the operation without batch axes at the
slices of its operands. -/

/-- A leading slice of an adjacent swap below the leading axis is the swap of the slice. -/
private theorem unstack_permute_adjacentSwap_below {k : Nat} {s out : Shape}
    (x : Tensor α (.dim k s)) (depth : Nat)
    (hout : Shape.dim k out =
      Shape.permute (.dim k s) (Shape.adjacentSwap (.dim k s) (depth + 1)))
    (i : Fin k) :
    (permute x (Shape.adjacentSwap (.dim k s) (depth + 1)) (.dim k out) hout).unstack i =
      permute (x.unstack i) (s.adjacentSwap depth) out
        ((List.cons.inj (hout.trans (Shape.permute_adjacentSwap _ _))).2.trans
          (Shape.permute_adjacentSwap s depth).symm) := by
  obtain rfl : out = s.swapAdjacentAtDepth depth :=
    (List.cons.inj (hout.trans (Shape.permute_adjacentSwap _ _))).2
  rw [permute_adjacentSwap_succ, Tensor.unstack_stackLeading]

/-- A batch slice of the transpose of the two trailing axes is the transpose of the slice. -/
private theorem batchSlice_permute_transpose {batch : Shape} {m n : Nat}
    (x : Tensor α (batch ++ [m, n])) (c : batch.Coord) :
    (Tensor.permute x (Shape.adjacentSwap (batch ++ [m, n]) batch.rank)
        (batch ++ [n, m])).batchSlice c =
      Tensor.permute (x.batchSlice c) (Shape.adjacentSwap [m, n] 0) [n, m] := by
  induction batch with
  | scalar =>
    rw [batchSlice_unit, batchSlice_unit]
    rfl
  | dim k batch ih =>
    obtain ⟨i, c⟩ := c
    rw [batchSlice_mk, batchSlice_mk, ← ih (x.unstack i) c]
    exact congrArg (·.batchSlice c) (unstack_permute_adjacentSwap_below x batch.rank _ i)

/-- A full tensor's batch slice is full. -/
private theorem batchSlice_full {batch s : Shape} (value : α) (c : batch.Coord) :
    (Tensor.full (batch ++ s) value).batchSlice c = Tensor.full s value :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, full_apply, full_apply]

private theorem batchSlice_scaledProducts [Context α] {batch : Shape} {m n p groups : Nat}
    (left : Fin groups → Tensor α (batch ++ [m, n]))
    (right : Fin groups → Tensor α (batch ++ [n, p])) (scale : α) (scaleFirst : Bool)
    (c : batch.Coord) :
    (Attention.scaledProducts left right scale scaleFirst).batchSlice c =
      Attention.scaledProducts (batch := []) (fun group => (left group).batchSlice c)
        (fun group => (right group).batchSlice c) scale scaleFirst :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.scaledProducts_apply, Attention.scaledProducts_apply]
    simp only [Equiv.apply_symm_apply, batchSlice_unit]
    rfl

private theorem batchSlice_weights [Context α] {batch : Shape} {rows keys : Nat}
    (scores : Tensor α (batch ++ [rows, keys])) (mask : Option (Tensor Bool [rows, keys]))
    (c : batch.Coord) :
    (Attention.weights scores mask).batchSlice c =
      Attention.weights (batch := []) (scores.batchSlice c) mask :=
  Tensor.ext fun q => by
    rw [Attention.batchSlice_weights, Attention.weights_apply]
    simp only [batchSlice_unit]
    rfl

private theorem batchSlice_weightedValues [Context α] {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys]))) (c : batch.Coord) :
    (Attention.weightedValues weights value multiplier).batchSlice c =
      Attention.weightedValues (batch := []) (weights.batchSlice c) (value.batchSlice c)
        (multiplier.map (·.batchSlice c)) :=
  Tensor.ext fun q => by
    rw [Attention.batchSlice_weightedValues, Attention.weightedValues_apply]
    cases multiplier <;> simp only [Option.map_none, Option.map_some, Option.elim_none,
      Option.elim_some, batchSlice_unit] <;> rfl

private theorem batchSlice_online [Context α] {batch : Shape} {rows keys width : Nat}
    (blocks : Softmax.BlockPartition) (scores : Tensor α (batch ++ [rows, keys]))
    (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Option (Tensor α (batch ++ [rows, keys])))
    (mask : Option (Tensor Bool [rows, keys])) (c : batch.Coord) :
    (Attention.online blocks scores value multiplier mask).batchSlice c =
      Attention.online (batch := []) blocks (scores.batchSlice c) (value.batchSlice c)
        (multiplier.map (·.batchSlice c)) mask :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.online_apply, Attention.online_apply]
    cases multiplier <;> simp only [Equiv.apply_symm_apply, Option.map_none, Option.map_some,
      Option.elim_none, Option.elim_some, batchSlice_unit] <;> rfl

/-- A batch slice of `scaledDotProductAttention` is the attention of the slices of its query, key,
value and multiplier, in both schedules. -/
theorem batchSlice_scaledDotProductAttention [Context α] {batch : Shape}
    {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor α (batch ++ [rows, keys]))) (schedule : Softmax.Schedule)
    (c : batch.Coord) :
    (scaledDotProductAttention query key value scale mask weights schedule).batchSlice c =
      scaledDotProductAttention (batch := []) (query.batchSlice c) (key.batchSlice c)
        (value.batchSlice c) scale mask (weights.map (·.batchSlice c)) schedule := by
  cases schedule with
  | twoPass =>
    simp only [scaledDotProductAttention, Attention.scaledMatmul, broadcast_self]
    rw [batchSlice_weightedValues, batchSlice_weights, batchSlice_scaledProducts,
      batchSlice_permute_transpose]
    rfl
  | online blocks =>
    simp only [scaledDotProductAttention, Attention.scaledMatmul, broadcast_self]
    rw [batchSlice_online, batchSlice_scaledProducts, batchSlice_permute_transpose]
    rfl

private theorem batchSlice_weightedValuesBackward_fst [Context α] {batch : Shape}
    {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys])) (gradient : Tensor α (batch ++ [rows, width]))
    (c : batch.Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).1.batchSlice c =
      (Attention.weightedValuesBackward (batch := []) (weights.batchSlice c) (value.batchSlice c)
        (multiplier.batchSlice c) (gradient.batchSlice c)).1 :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.weightedValuesBackward_fst_apply,
      Attention.weightedValuesBackward_fst_apply]
    simp only [Equiv.apply_symm_apply, batchSlice_unit]
    rfl

private theorem batchSlice_weightedValuesBackward_snd_fst [Context α] {batch : Shape}
    {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys])) (gradient : Tensor α (batch ++ [rows, width]))
    (c : batch.Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).2.1.batchSlice c =
      (Attention.weightedValuesBackward (batch := []) (weights.batchSlice c) (value.batchSlice c)
        (multiplier.batchSlice c) (gradient.batchSlice c)).2.1 :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.weightedValuesBackward_snd_fst_apply,
      Attention.weightedValuesBackward_snd_fst_apply]
    simp only [Equiv.apply_symm_apply, batchSlice_unit]
    rfl

private theorem batchSlice_weightedValuesBackward_snd_snd [Context α] {batch : Shape}
    {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier : Tensor α (batch ++ [rows, keys])) (gradient : Tensor α (batch ++ [rows, width]))
    (c : batch.Coord) :
    (Attention.weightedValuesBackward weights value multiplier gradient).2.2.batchSlice c =
      (Attention.weightedValuesBackward (batch := []) (weights.batchSlice c) (value.batchSlice c)
        (multiplier.batchSlice c) (gradient.batchSlice c)).2.2 :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.weightedValuesBackward_snd_snd_apply,
      Attention.weightedValuesBackward_snd_snd_apply]
    simp only [Equiv.apply_symm_apply, batchSlice_unit]
    rfl

private theorem batchSlice_scaledMatmulBackward_fst [Context α] {batch : Shape} {m n p : Nat}
    (left : Tensor α (batch ++ [m, n])) (right : Tensor α (batch ++ [n, p]))
    (gradient : Tensor α (batch ++ [m, p])) (scale : α) (c : batch.Coord) :
    (Attention.scaledMatmulBackward (Shape.CanBroadcastTo.refl batch)
        (Shape.CanBroadcastTo.refl batch) left right gradient scale).1.batchSlice c =
      (Attention.scaledMatmulBackward (batch := []) (Shape.CanBroadcastTo.refl [])
        (Shape.CanBroadcastTo.refl []) (left.batchSlice c) (right.batchSlice c)
        (gradient.batchSlice c) scale).1 := by
  simp only [Attention.scaledMatmulBackward, broadcast_self, broadcastBackward_self]
  rw [batchSlice_scaledProducts, batchSlice_permute_transpose]
  rfl

private theorem batchSlice_scaledMatmulBackward_snd [Context α] {batch : Shape} {m n p : Nat}
    (left : Tensor α (batch ++ [m, n])) (right : Tensor α (batch ++ [n, p]))
    (gradient : Tensor α (batch ++ [m, p])) (scale : α) (c : batch.Coord) :
    (Attention.scaledMatmulBackward (Shape.CanBroadcastTo.refl batch)
        (Shape.CanBroadcastTo.refl batch) left right gradient scale).2.batchSlice c =
      (Attention.scaledMatmulBackward (batch := []) (Shape.CanBroadcastTo.refl [])
        (Shape.CanBroadcastTo.refl []) (left.batchSlice c) (right.batchSlice c)
        (gradient.batchSlice c) scale).2 := by
  simp only [Attention.scaledMatmulBackward, broadcast_self, broadcastBackward_self]
  rw [batchSlice_scaledProducts, batchSlice_permute_transpose]
  rfl

/-- A batch slice of each cotangent of `scaledDotProductAttentionBackward` is that cotangent of the
attention of the slices of its query, key, value, multiplier and upstream gradient. -/
theorem batchSlice_scaledDotProductAttentionBackward [Context α] {batch : Shape}
    {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (gradient : Tensor α (batch ++ [rows, width])) (c : batch.Coord) :
    let whole := scaledDotProductAttentionBackward query key value scale mask weights gradient
    (whole.1.batchSlice c, whole.2.1.batchSlice c, whole.2.2.1.batchSlice c,
        whole.2.2.2.batchSlice c) =
      scaledDotProductAttentionBackward (batch := []) (query.batchSlice c) (key.batchSlice c)
        (value.batchSlice c) scale mask (weights.map (·.batchSlice c))
        (gradient.batchSlice c) := by
  cases weights <;>
    simp only [scaledDotProductAttentionBackward, Attention.scaledMatmul, broadcast_self,
      Option.getD_none, Option.getD_some, Option.map_none, Option.map_some, Option.elim_none,
      Option.elim_some, batchSlice_full, batchSlice_permute_transpose, batchSlice_scaledProducts,
      batchSlice_weights, batchSlice_weightedValuesBackward_fst,
      batchSlice_weightedValuesBackward_snd_fst, batchSlice_weightedValuesBackward_snd_snd,
      batchSlice_scaledMatmulBackward_fst, batchSlice_scaledMatmulBackward_snd] <;>
    rfl

private theorem batchSlice_weightedValuesJVP [Context α] {batch : Shape} {rows keys width : Nat}
    (weights : Tensor α (batch ++ [rows, keys])) (value : Tensor α (batch ++ [keys, width]))
    (multiplier deltaScores : Tensor α (batch ++ [rows, keys]))
    (deltaValue : Tensor α (batch ++ [keys, width]))
    (deltaMultiplier : Tensor α (batch ++ [rows, keys])) (c : batch.Coord) :
    (Attention.weightedValuesJVP weights value multiplier deltaScores deltaValue
        deltaMultiplier).batchSlice c =
      Attention.weightedValuesJVP (batch := []) (weights.batchSlice c) (value.batchSlice c)
        (multiplier.batchSlice c) (deltaScores.batchSlice c) (deltaValue.batchSlice c)
        (deltaMultiplier.batchSlice c) :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, Attention.weightedValuesJVP_apply, Attention.weightedValuesJVP_apply]
    simp only [Equiv.apply_symm_apply, batchSlice_unit]
    rfl

private theorem batchSlice_scaledMatmulJVP [Context α] {batch : Shape} {m n p : Nat}
    (left deltaLeft : Tensor α (batch ++ [m, n])) (right deltaRight : Tensor α (batch ++ [n, p]))
    (scale : α) (c : batch.Coord) :
    (Attention.scaledMatmulJVP (Shape.CanBroadcastTo.refl batch)
        (Shape.CanBroadcastTo.refl batch) left deltaLeft right deltaRight scale).batchSlice c =
      Attention.scaledMatmulJVP (batch := []) (Shape.CanBroadcastTo.refl [])
        (Shape.CanBroadcastTo.refl []) (left.batchSlice c) (deltaLeft.batchSlice c)
        (right.batchSlice c) (deltaRight.batchSlice c) scale := by
  simp only [Attention.scaledMatmulJVP, broadcast_self]
  rw [batchSlice_scaledProducts]
  congr 1 <;> funext group <;> split <;> rfl

/-- A batch slice of `scaledDotProductAttentionJVP` is the tangent of the attention of the slices
of its query, key, value and multiplier along the slices of their tangents. -/
theorem batchSlice_scaledDotProductAttentionJVP [Context α] {batch : Shape}
    {rows keys depth width : Nat}
    (query : Tensor α (batch ++ [rows, depth])) (key : Tensor α (batch ++ [keys, depth]))
    (value : Tensor α (batch ++ [keys, width])) (scale : α)
    (mask : Option (Tensor Bool [rows, keys]))
    (weights : Option (Tensor α (batch ++ [rows, keys])))
    (dQuery : Tensor α (batch ++ [rows, depth])) (dKey : Tensor α (batch ++ [keys, depth]))
    (dValue : Tensor α (batch ++ [keys, width]))
    (dWeights : Option (Tensor α (batch ++ [rows, keys]))) (c : batch.Coord) :
    (scaledDotProductAttentionJVP query key value scale mask weights dQuery dKey dValue
        dWeights).batchSlice c =
      scaledDotProductAttentionJVP (batch := []) (query.batchSlice c) (key.batchSlice c)
        (value.batchSlice c) scale mask (weights.map (·.batchSlice c)) (dQuery.batchSlice c)
        (dKey.batchSlice c) (dValue.batchSlice c) (dWeights.map (·.batchSlice c)) := by
  cases weights <;> cases dWeights <;>
    simp only [scaledDotProductAttentionJVP, Attention.scaledMatmul, broadcast_self,
      Option.getD_none, Option.getD_some, Option.map_none, Option.map_some, Option.elim_none,
      Option.elim_some, batchSlice_full, batchSlice_permute_transpose, batchSlice_scaledProducts,
      batchSlice_weights, batchSlice_weightedValuesJVP, batchSlice_scaledMatmulJVP] <;>
    rfl

end TorchLean.Tensor

namespace TorchLean.Op

variable {α : Type} [Storage α] [Context α] [Op.Capabilities α]

/-- Each batch matrix of the value of `Op.scaledDotProductAttention` is the node's value without
batch axes at that matrix's query, key and value. -/
theorem scaledDotProductAttention_forward_batchSlice {batch : Shape}
    {rows keys depth width : Nat} (mask : Option (Tensor Bool [rows, keys]))
    (schedule : Softmax.Schedule) (query : Tensor α (batch ++ [rows, depth]))
    (key : Tensor α (batch ++ [keys, depth])) (value : Tensor α (batch ++ [keys, width]))
    (scale : Tensor α []) (c : batch.Coord) :
    ((((Op.scaledDotProductAttention (batch := batch) (depth := depth) (width := width) mask
        schedule).rule? (α := α)).get rfl).forward
          (query, key, value, scale, ())).1.batchSlice c =
      ((((Op.scaledDotProductAttention (batch := []) (depth := depth) (width := width) mask
        schedule).rule? (α := α)).get rfl).forward
          (query.batchSlice c, key.batchSlice c, value.batchSlice c, scale, ())).1 := by
  dsimp only [Op.rule?_scaledDotProductAttention, Option.get]
  exact Tensor.batchSlice_scaledDotProductAttention query key value scale.item mask none
    schedule c

/-- Each batch matrix of the query, key and value cotangents of `Op.scaledDotProductAttention` is
that cotangent of the node without batch axes at that matrix's query, key, value and upstream
gradient. -/
theorem scaledDotProductAttention_backward_batchSlice {batch : Shape}
    {rows keys depth width : Nat} (mask : Option (Tensor Bool [rows, keys]))
    (schedule : Softmax.Schedule) (query : Tensor α (batch ++ [rows, depth]))
    (key : Tensor α (batch ++ [keys, depth])) (value : Tensor α (batch ++ [keys, width]))
    (scale : Tensor α []) (gradient : Tensor α (batch ++ [rows, width])) (c : batch.Coord) :
    let rule := ((Op.scaledDotProductAttention (batch := batch) (depth := depth)
      (width := width) mask schedule).rule? (α := α)).get rfl
    let part := ((Op.scaledDotProductAttention (batch := []) (depth := depth) (width := width)
      mask schedule).rule? (α := α)).get rfl
    let whole := rule.backward (query, key, value, scale, ()) (gradient, ())
    let sliced := part.backward
      (query.batchSlice c, key.batchSlice c, value.batchSlice c, scale, ())
      (gradient.batchSlice c, ())
    whole.1.batchSlice c = sliced.1 ∧ whole.2.1.batchSlice c = sliced.2.1 ∧
      whole.2.2.1.batchSlice c = sliced.2.2.1 := by
  dsimp only [Op.rule?_scaledDotProductAttention, Option.get]
  have h := Tensor.batchSlice_scaledDotProductAttentionBackward query key value scale.item mask
    none gradient c
  exact ⟨congrArg Prod.fst h, congrArg (·.2.1) h, congrArg (·.2.2.1) h⟩

end TorchLean.Op

namespace TorchLean.nn.Layer.MultiheadAttention

open TorchLean.Tensor

/-- `Op.rule?_scaledMatmul_matrix` proved by `rfl`, so that `dsimp` rewrites the rule where the
proof argument of `Ops.ruleOutputs` depends on it. -/
private theorem rule?_scaledMatmul_matrix {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    {batchA batchB batch : Shape} {m n p : Nat} (hl : false = true → m = 1)
    (hr : false = true → p = 1) (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (order : ReduceOrder) :
    (Op.scaledMatmul (m := m) (n := n) (p := p) false false hl hr broadcastA
        broadcastB order).rule? (α := α) = some
      { forward := fun xs =>
          (TorchLean.Attention.scaledMatmul broadcastA broadcastB xs.1 xs.2.1 xs.2.2.1.item order,
            ())
        backward := fun xs g =>
          let gradients := TorchLean.Attention.scaledMatmulBackward broadcastA broadcastB xs.1
            xs.2.1 g.1 xs.2.2.1.item
          (gradients.1, gradients.2, (), ())
        jvp? := some fun xs dxs =>
          (TorchLean.Attention.scaledMatmulJVP broadcastA broadcastB xs.1 dxs.1 xs.2.1 dxs.2.1
            xs.2.2.1.item, ()) } :=
  rfl

/-- As self-attention without projection biases and dropout, the composed
`MultiheadAttention.forward` returns, under the pure interpreter over `ℝ`, the forward of
`Op.multiheadAttention`'s rule: one `TorchLean.MultiheadAttention.forward` per batch row. -/
theorem forward_eq_multiheadAttention {batch n modelWidth heads headWidth : Nat} (h1 : n ≠ 0)
    (wq wk wv : Tensor ℝ [heads * headWidth, modelWidth])
    (wo : Tensor ℝ [modelWidth, heads * headWidth]) (x : Tensor ℝ [batch, n, modelWidth])
    (mask : Option (Tensor Bool [n, n])) (seed : Nat) (training : Bool) :
    (nn.Layer.MultiheadAttention.forward (m := Id) (α := ℝ) wq wk wv wo none none none none none
        x x mask seed training : Tensor ℝ [batch, n, modelWidth]) =
      ((((Op.multiheadAttention (batch := [batch]) (numHeads := heads) (dModel := modelWidth)
        (headDim := headWidth) h1 mask).rule? (α := ℝ)).get rfl).forward
          (wq, wk, wv, wo, x, ())).1 := by
  dsimp only [nn.Layer.MultiheadAttention.forward, nn.functional.attentionFromScores,
    nn.functional.linear, Ops.apply, Ops.applyAll, Ops.const, Ops.dataConst, Ops.pureApplyAll,
    Ops.ruleOutputs, Port.Values.outs, Op.rule?_linear, rule?_scaledMatmul_matrix,
    Op.rule?_reshape, Op.rule?_permute, Op.rule?_attentionFromScores, Op.rule?_multiheadAttention,
    bind, pure, Functor.map, Port.Args.values, List.TProd.map, Port.Slot.map, Id.run, mapLeading,
    Option.get, Option.filter]
  refine (stackLeading_unstack _).symm.trans ?_
  congr 1
  funext i
  rw [unstack_combine]
  dsimp only [TorchLean.MultiheadAttention.forward]
  congr 2
  refine (stackLeading_unstack _).symm.trans ?_
  congr 1
  funext j
  rw [attention_head, unstack_project, unstack_project, unstack_project]
  rw [show ∀ t : Tensor ℝ .scalar, Tensor.detach t = t from fun _ => rfl, item_scalar]

end TorchLean.nn.Layer.MultiheadAttention

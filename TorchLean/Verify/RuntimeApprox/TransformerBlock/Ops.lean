/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.Layer.Attention.Correctness
public import TorchLean.NN.Softmax
public import TorchLean.NN.Norm.MatrixEntries
public import TorchLean.Tensor.NF
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Reduce.Sum
public import TorchLean.Tensor.Op.Table.Rule
public import TorchLean.Verify.Floats.Rounded
public import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.Real
public import TorchLean.Verify.RuntimeApprox.TransformerBlock
public import TorchLean.Verify.RuntimeApprox.TransformerBlock.Nearest

/-!
# Transformer block operations as op-table forwards

At the reals, `layerNorm`, `softmax`, `attention`, `heads` and `block` of
`TorchLean.Verify.RuntimeApprox.TransformerBlock` are op-table forwards, read entry by entry. They
are `Op.layerNorm`, `Op.softmax` on the last axis, `Op.scaledDotProductAttention`, and for `block`
their composition with `Op.linear`, `Op.reshape`, `Op.permute` and `Op.add`, the heads batched in
one `Op.scaledDotProductAttention`. The attention statements hold for both schedules and an optional
mask: row `t` attends over `allowedKeys mask t`, every key without a mask and the keys the mask
allows in row `t` with one.

At `Rounded format`, nearest-even rounding onto the grid of `format` with no upper exponent bound,
so that nothing overflows, `nearest_block_eq_forward` reads the same block with the two-pass
schedule as `Arithmetic.block` evaluated in `Arithmetic.nearest format id act`: each executed
operation is one rounding of the schedule and each executed fold one of its sums, in the same
order: the left folds of the affine maps, attention and the statistics of layer normalization. It
needs an allowed key in every row, an epsilon on the grid, since the executed scale takes the
rounded `|ε|`, and an activation op that rounds `act` once. The bound of
`TorchLean.Verify.RuntimeApprox.TransformerBlock.Nearest` therefore holds for the executed block on
that carrier. The online schedule is not covered: it rescales its running sums as it goes. Nor are
the IEEE and native carriers, where `Attention.scaledProductsSlice` and
`Softmax.normalizeWeights` may compute a dot product exactly and round it once.

Both statements share these parts, stated over any carrier: the residual add, the affine map as a
left fold with the bias added last, the split of the heads and their merge, and on a carrier
without quotient arithmetic the two-pass attention of a head as the product of the row softmax
`Softmax.innermost` of its scores, under the optional mask, with its values.
-/

@[expose] public section

open TorchLean.Shape (rank size)

namespace TorchLean.Roundoff.TransformerBlock

open Tensor

/-- The forward of `Op.layerNorm` on a matrix with a positive row width is `layerNorm` of each
row, with the weight, bias and epsilon of the op. -/
theorem get2_layerNorm_forward {n d : ℕ} (hd : d > 0) (hlead : n = Shape.size [n])
    (hnormalized : d = Shape.size [d]) (hx : [n, d] = [n, d]) (x : Tensor ℝ [n, d])
    (γ β : Tensor ℝ [d]) (ε : Tensor ℝ []) (t : Fin n) (j : Fin d) :
    get2 (((Op.layerNorm hlead hnormalized hx).rule? (α := ℝ) |>.get rfl).forward
        (x, γ, β, ε, ())).1 t j =
      layerNorm (fun i => Tensor.getScalar γ i) (fun i => Tensor.getScalar β i) ε.item
        (fun i => get2 x t i) j := by
  change get2 (Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] γ β ε.item) t j = _
  rw [Normalization.get2_layerNorm hd]
  simp only [layerNorm]
  ring

/-- The forward of `Op.softmax` on the last axis of a matrix is `softmax` over all keys of each
row. -/
theorem get2_softmax_forward {n d : ℕ} (x : Tensor ℝ [n, d]) (t : Fin n) (j : Fin d) :
    get2 (((Op.softmax (s := [n, d]) ⟨1, Nat.one_lt_two⟩).rule? (α := ℝ) |>.get rfl).forward
        (x, ())).1 t j =
      softmax Finset.univ (fun i => get2 x t i) j := by
  change get2 (Tensor.alongAxis ⟨1, Nat.one_lt_two⟩
    (fun x => Softmax.innermost x) x) t j = _
  rw [Tensor.alongAxis_of_last _ _ x rfl, get2_eq_getScalar_unstack]
  rw [Softmax.unstack_innermost_matrix, Option.map_none, Softmax.getScalar_vec_eq_exp_div]
  simp only [get2_eq_getScalar_unstack]
  rfl

/-- The keys row `t` attends over: every key without a mask, the keys the mask allows in row `t`
with one. -/
def allowedKeys {n m : ℕ} (mask : Option (Tensor Bool [n, m])) (t : Fin n) : Finset (Fin m) :=
  Finset.univ.filter fun j => mask.elim true (fun mask => get2 mask t j) = true

@[simp] theorem allowedKeys_none {n m : ℕ} :
    allowedKeys (none : Option (Tensor Bool [n, m])) = fun _ => Finset.univ := by
  funext t
  simp [allowedKeys]

@[simp] theorem allowedKeys_some {n m : ℕ} (mask : Tensor Bool [n, m]) :
    allowedKeys (some mask) = fun t => Finset.univ.filter fun j => get2 mask t j = true :=
  rfl

private theorem scaledMatmul_apply {n m d : ℕ} (A : Tensor ℝ [n, d]) (B : Tensor ℝ [d, m])
    (s : ℝ) (t : Fin n) (j : Fin m) :
    (Attention.scaledMatmul (batch := []) (Shape.CanBroadcastTo.refl [])
      (Shape.CanBroadcastTo.refl []) (m := n) (n := d) (p := m) A B s) (t, j, ()) =
      (∑ i, get2 A t i * get2 B i j) * s := by
  rw [Attention.scaledMatmul, Attention.scaledProducts_apply]
  simp only [Tensor.broadcast_self, batchSlice_unit]
  rw [Attention.scaledProductsSlice_one Numeric.QuotientArithmetic.supported_real]
  simp only [Bool.false_eq_true, ↓reduceIte, Tensor.scale]
  erw [Tensor.map_apply]
  change (Tensor.matmul A B) (t, j, ()) * s = _
  rw [← get2_eq_apply, get2_matmul_eq_sum]

private theorem get2_permute_swap {m d : ℕ} (k : Tensor ℝ [m, d])
    (hout : [d, m] = Shape.permute [m, d]
      (Shape.adjacentSwap ([m, d]) (Shape.rank [])))
    (i : Fin d) (j : Fin m) :
    get2 (Tensor.permute k (Shape.adjacentSwap [m, d] (Shape.rank []))
        [d, m] hout) i j = get2 k j i := by
  rw [get2_eq_apply, get2_eq_apply]
  exact Tensor.permute_adjacentSwap_zero_apply k hout (i, j, ())

private theorem attentionValues_apply_unit {n m w : ℕ} (scores : Tensor ℝ [n, m])
    (v : Tensor ℝ [m, w]) (mask : Option (Tensor Bool [n, m])) (t : Fin n) (c : Fin w)
    (S : Fin m → ℝ) (hS : ∀ j, scores (t, j, ()) = S j) :
    Attention.weightedValues (batch := [])
        (Attention.weights (batch := []) scores mask) v none (t, c, ()) =
      (∑ j, if mask.elim true (fun mask => get2 mask t j) then
          Real.exp (S j) * get2 v j c else 0) /
        ∑ j, if mask.elim true (fun mask => get2 mask t j) then Real.exp (S j) else 0 := by
  have h := Softmax.Online.attentionValues_apply_real
    (batch := []) scores v none mask () t c
  simp only [batchSlice_unit, Option.elim_none, hS] at h
  simp only [get2_eq_apply]
  exact h

private theorem scaledDotProductAttention_twoPass_apply {n m d w : ℕ} (q : Tensor ℝ [n, d])
    (k : Tensor ℝ [m, d]) (v : Tensor ℝ [m, w]) (s : ℝ) (mask : Option (Tensor Bool [n, m]))
    (t : Fin n) (c : Fin w) :
    get2 (Tensor.scaledDotProductAttention (batch := []) q k v s mask none) t c =
      attention s (allowedKeys mask t) (fun i => get2 q t i) (fun j i => get2 k j i)
        (fun j c => get2 v j c) c := by
  rw [get2_eq_apply]
  dsimp only [Tensor.scaledDotProductAttention]
  rw [attentionValues_apply_unit _ v mask t c (fun j => (∑ i, get2 q t i * get2 k j i) * s) ?hS]
  · simp only [attention, softmax, allowedKeys, Finset.sum_filter, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> simp only [mul_comm s, div_mul_eq_mul_div, zero_div]
  · intro j
    refine (scaledMatmul_apply q _ s t j).trans ?_
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    exact get2_permute_swap k _ i j

private theorem scaledDotProductAttention_apply {n m d w : ℕ} (q : Tensor ℝ [n, d])
    (k : Tensor ℝ [m, d])
    (v : Tensor ℝ [m, w]) (s : ℝ) (mask : Option (Tensor Bool [n, m]))
    (schedule : Softmax.Schedule) (t : Fin n) (c : Fin w) :
    get2 (Tensor.scaledDotProductAttention (batch := []) q k v s mask none schedule) t c =
      attention s (allowedKeys mask t) (fun i => get2 q t i) (fun j i => get2 k j i)
        (fun j c => get2 v j c) c := by
  cases schedule with
  | twoPass => exact scaledDotProductAttention_twoPass_apply q k v s mask t c
  | online blocks =>
    rw [Tensor.scaledDotProductAttention_online_eq (batch := [])]
    exact scaledDotProductAttention_twoPass_apply q k v s mask t c

/-- The forward of `Op.scaledDotProductAttention` with an optional mask, for every schedule, is
`attention` over the keys `allowedKeys mask t` of each row `t` with the frozen scale, at each row
and column. A row without an allowed key gives zero on both sides. -/
theorem get2_scaledDotProductAttention_forward {n m d w : ℕ} (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, m]))
    (schedule : Softmax.Schedule) (q : Tensor ℝ [n, d]) (k : Tensor ℝ [m, d])
    (v : Tensor ℝ [m, w]) (τ : Tensor ℝ []) (t : Fin n) (c : Fin w) :
    get2
        (((Op.scaledDotProductAttention (batch := []) (rows := n) (keys := m)
        (depth := d) (width := w)
        masking schedule).rule? (α := ℝ) |>.get rfl).forward (q, k, v, τ, ms)).1 t c =
      attention τ.item (allowedKeys (Op.maskOf masking ms) t) (fun i => get2 q t i)
        (fun j i => get2 k j i)
        (fun j c => get2 v j c) c :=
  scaledDotProductAttention_apply q k v τ.item (Op.maskOf masking ms) schedule t c

/-- Head `z` of `heads`, token `t` attending over `allowedKeys mask t`, is the forward of
`Op.scaledDotProductAttention` with that optional mask on the slices `q z`, `k z` and `v z` of head
`z`, for every schedule. -/
theorem heads_eq_scaledDotProductAttention_forward {n h e : ℕ} (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, n]))
    (schedule : Softmax.Schedule) (q k v : Fin h → Tensor ℝ [n, e]) (τ : Tensor ℝ [])
    (t : Fin n) (z : Fin h) (c : Fin e) :
    heads τ.item (allowedKeys (Op.maskOf masking ms)) (fun t p => get2 (q p.1) t p.2)
        (fun j p => get2 (k p.1) j p.2)
        (fun j p => get2 (v p.1) j p.2) t (z, c) =
      get2
          (((Op.scaledDotProductAttention (batch := []) (rows := n) (keys := n)
          (depth := e) (width := e)
        masking schedule).rule? (α := ℝ) |>.get rfl).forward (q z, k z, v z, τ, ms)).1 t c :=
  (get2_scaledDotProductAttention_forward masking ms schedule (q z) (k z) (v z) τ t c).symm

section Generic

variable {α : Type} [Storage α]

private theorem batchSlice_heads {h : ℕ} {s : Shape} (x : Tensor α (h :: s))
    (b : Shape.Coord [h]) :
    Tensor.batchSlice (batch := [h]) (s := s) x b = x.unstack b.1 :=
  (Tensor.batchSlice_mk (batch := []) (s := s) x b.1 b.2).trans (batchSlice_unit _ _)

private theorem batchSlice_heads_apply {h : ℕ} {s : Shape} (x : Tensor α (h :: s))
    (b : Shape.Coord [h]) (q : s.Coord) :
    Tensor.batchSlice (batch := [h]) (s := s) x b q = x (b.1, q) := by
  rw [batchSlice_heads]
  exact Tensor.unstack_apply x b.1 q

private theorem permute_swap_heads_apply {h m d : ℕ} (k : Tensor α [h, m, d])
    (hout : [h, d, m] = Shape.permute [h, m, d]
      (Shape.adjacentSwap ([h, m, d]) (Shape.rank [h])))
    (z : Fin h) (i : Fin d) (j : Fin m) :
    Tensor.permute k (Shape.adjacentSwap [h, m, d] (Shape.rank [h]))
        [h, d, m] hout (z, i, j, ()) = k (z, j, i, ()) := by
  rw [Tensor.permute_adjacentSwap_apply]
  rfl

variable [Context α]

/-- On a carrier without quotient arithmetic, an entry of the scaled products of head `z` is the
left fold of the products along the shared axis, times the scale. -/
private theorem scaledMatmul_apply_heads {h n m d : ℕ}
    (hα : Numeric.QuotientArithmetic.supported (α := α) = false) (A : Tensor α [h, n, d])
    (B : Tensor α [h, d, m]) (s : α) (z : Fin h) (t : Fin n) (j : Fin m) :
    (Attention.scaledMatmul (batch := [h]) (Shape.CanBroadcastTo.refl [h])
      (Shape.CanBroadcastTo.refl [h]) (m := n) (n := d) (p := m) A B s) (z, t, j, ()) =
      (List.finRange d).foldl (fun acc i => acc + A (z, t, i, ()) * B (z, i, j, ())) 0 * s := by
  rw [Attention.scaledMatmul, Attention.scaledProducts_apply]
  simp only [Tensor.broadcast_self, batchSlice_heads]
  rw [Attention.scaledProductsSlice_one hα]
  simp only [Bool.false_eq_true, ↓reduceIte, Tensor.scale]
  erw [Tensor.map_apply]
  change (Tensor.matmul (A.unstack z) (B.unstack z)) (t, j, ()) * s = _
  rw [← get2_eq_apply, get2_matmul]
  simp only [get2_eq_apply, Tensor.unstack_apply]

/-- On a carrier without quotient arithmetic, head `z` of the two-pass attention is the product of
the row softmax of a score matrix under the mask with the values of the head, score `(t, j)` the
left fold of the products of query `t` and key `j`, times the scale. -/
private theorem exists_scaledDotProductAttention_heads_apply {h n m d w : ℕ}
    (hα : Numeric.QuotientArithmetic.supported (α := α) = false) (q : Tensor α [h, n, d])
    (k : Tensor α [h, m, d]) (v : Tensor α [h, m, w]) (s : α)
    (mask : Option (Tensor Bool [n, m])) (z : Fin h) :
    ∃ S : Tensor α [n, m],
      (∀ t j, get2 S t j =
        (List.finRange d).foldl (fun acc i => acc + q (z, t, i, ()) * k (z, j, i, ())) 0 * s) ∧
      ∀ t c, Tensor.scaledDotProductAttention (batch := [h]) q k v s mask none .twoPass
          (z, t, c, ()) =
        get2 (Tensor.matmul (Softmax.innermost S mask) (v.unstack z)) t c := by
  dsimp only [Tensor.scaledDotProductAttention]
  refine ⟨?S, ?hS, fun t c => ?hO⟩
  case hO =>
    rw [← batchSlice_heads_apply _ (z, ()), Tensor.Attention.batchSlice_weightedValues]
    simp only [Option.elim_none]
    rw [Attention.batchSlice_weights, get2_eq_apply]
    rfl
  case hS =>
    intro t j
    rw [get2_eq_apply, batchSlice_heads_apply, scaledMatmul_apply_heads hα]
    refine congrArg (· * s) (congrArg (fun f => List.foldl f 0 (List.finRange d))
      (funext fun acc => funext fun i => ?_))
    exact congrArg (acc + _ * ·) (permute_swap_heads_apply k _ z i j)

private theorem get2_add_forward {n d : ℕ} (x y : Tensor α [n, d]) (t : Fin n) (i : Fin d) :
    get2 (((Op.add (s := [n, d])).rule? (α := α) |>.get rfl).forward (x, y, ())).1 t i =
      get2 x t i + get2 y t i := by
  change get2 (x + y) t i = _
  rw [get2_eq_apply, get2_eq_apply, get2_eq_apply]
  exact Tensor.add_apply x y (t, i, ())

/-- An entry of the forward of `Op.linear` is the left fold of the products of a weight row with
the input row, plus the bias. -/
private theorem get2_linear_forward {n d m : ℕ} (W : Tensor α [m, d]) (b : Tensor α [m])
    (x : Tensor α [n, d]) (t : Fin n) (c : Fin m) :
    get2 (((Op.linear (lead := [n]) (inDim := d) (outDim := m)).rule? (α := α) |>.get rfl).forward
        (W, b, x, ())).1 t c =
      (List.finRange d).foldl (fun s k => s + get2 W c k * get2 x t k) 0 + getScalar b c := by
  rw [Tensor.get2_eq_getScalar_unstack]
  change Tensor.getScalar (Tensor.unstack
    (Tensor.mapLeading [n] (Linear.forward { weight := W, bias := b }) x) t) c = _
  rw [Tensor.unstack_mapLeading, Linear.forward, Tensor.getScalar_add]
  exact congrArg (· + _) ((getScalar_contract_matvec W _ c).trans
    (by simp only [get2_eq_getScalar_unstack]))

private theorem linearize_heads {n h e : ℕ} (t : Fin n) (z : Fin h) (c : Fin e) :
    (Shape.Coord.linearize (s := [n, h, e]) (t, z, c, ())).val =
      (Shape.Coord.linearize (s := [n, h * e]) (t, finProdFinEquiv (z, c), ())).val := by
  erw [Shape.Coord.linearize_cons_val, Shape.Coord.linearize_cons_val,
    Shape.Coord.linearize_cons_val, Shape.Coord.linearize_cons_val,
    Shape.Coord.linearize_cons_val]
  simp only [finProdFinEquiv_apply_val, Shape.size_cons,
    Shape.size_nil]
  ring

private theorem split_forward_apply {n h e : ℕ} (y : Tensor α [n, h * e])
    (hsplit : Shape.size [n, h * e] = Shape.size [n, h, e])
    (hto : [h, n, e] = Shape.permute [n, h, e] (Shape.adjacentSwap [n, h, e] 0))
    (z : Fin h) (t : Fin n) (c : Fin e) :
    (((Op.permute (Shape.adjacentSwap [n, h, e] 0) [h, n, e] hto).rule? (α := α)
        |>.get rfl).forward ((((Op.reshape hsplit).rule? (α := α) |>.get rfl).forward
          (y, ())).1, ())).1 (z, t, c, ()) =
      get2 y t (finProdFinEquiv (z, c)) := by
  change Tensor.permute (Tensor.reshape y [n, h, e] hsplit) (Shape.adjacentSwap [n, h, e] 0)
    [h, n, e] hto (z, t, c, ()) = _
  refine (Tensor.permute_adjacentSwap_zero_apply (Tensor.reshape y [n, h, e] hsplit) hto
    (z, t, c, ())).trans ?_
  rw [get2_eq_apply]
  exact Tensor.reshape_apply_of_val _ hsplit _ _ (linearize_heads t z c)

private theorem get2_merge_forward {n h e : ℕ} (o : Tensor α [h, n, e])
    (hfrom : [n, h, e] = Shape.permute [h, n, e] (Shape.adjacentSwap [h, n, e] 0))
    (hmerge : Shape.size [n, h, e] = Shape.size [n, h * e]) (t : Fin n) (zc : Fin h × Fin e) :
    get2 (((Op.reshape hmerge).rule? (α := α) |>.get rfl).forward
        ((((Op.permute (Shape.adjacentSwap [h, n, e] 0) [n, h, e] hfrom).rule?
          (α := α) |>.get rfl).forward (o, ())).1, ())).1 t (finProdFinEquiv zc) =
      o (zc.1, t, zc.2, ()) := by
  change get2 (Tensor.reshape (Tensor.permute o (Shape.adjacentSwap [h, n, e] 0)
    [n, h, e] hfrom) [n, h * e] hmerge) t (finProdFinEquiv zc) = _
  rw [get2_eq_apply]
  refine (Tensor.reshape_apply_of_val _ hmerge _ (t, zc.1, zc.2, ())
    (linearize_heads t zc.1 zc.2).symm).trans ?_
  exact Tensor.permute_adjacentSwap_zero_apply (m := h) (n := n) (t := [e]) o hfrom
    (t, zc.1, zc.2, ())

end Generic

private theorem attentionValues_apply_heads {h n m w : ℕ} (scores : Tensor ℝ [h, n, m])
    (v : Tensor ℝ [h, m, w]) (mask : Option (Tensor Bool [n, m])) (z : Fin h) (t : Fin n)
    (c : Fin w) (S : Fin m → ℝ) (hS : ∀ j, scores (z, t, j, ()) = S j) :
    Attention.weightedValues (batch := [h])
        (Attention.weights (batch := [h]) scores mask) v none (z, t, c, ()) =
      (∑ j, if mask.elim true (fun mask => get2 mask t j) then
          Real.exp (S j) * v (z, j, c, ()) else 0) /
        ∑ j, if mask.elim true (fun mask => get2 mask t j) then Real.exp (S j) else 0 := by
  have h := Softmax.Online.attentionValues_apply_real
    (batch := [h]) scores v none mask (z, ()) t c
  simp only [batchSlice_heads_apply, Option.elim_none, hS] at h
  simp only [get2_eq_apply]
  exact h

private theorem scaledDotProductAttention_twoPass_apply_heads {h n m d w : ℕ}
    (q : Tensor ℝ [h, n, d]) (k : Tensor ℝ [h, m, d])
    (v : Tensor ℝ [h, m, w]) (s : ℝ)
    (mask : Option (Tensor Bool [n, m])) (z : Fin h) (t : Fin n) (c : Fin w) :
    (Tensor.scaledDotProductAttention (batch := [h]) q k v s mask none) (z, t, c, ()) =
      attention s (allowedKeys mask t) (fun i => q (z, t, i, ())) (fun j i => k (z, j, i, ()))
        (fun j c => v (z, j, c, ())) c := by
  dsimp only [Tensor.scaledDotProductAttention]
  rw [attentionValues_apply_heads _ v mask z t c
    (fun j => (∑ i, q (z, t, i, ()) * k (z, j, i, ())) * s) ?hS]
  · simp only [attention, softmax, allowedKeys, Finset.sum_filter, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> simp only [mul_comm s, div_mul_eq_mul_div, zero_div]
  · intro j
    refine (scaledMatmul_apply_heads Numeric.QuotientArithmetic.supported_real q _ s z t j).trans ?_
    rw [TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    exact permute_swap_heads_apply k _ z i j

private theorem scaledDotProductAttention_apply_heads {h n m d w : ℕ} (q : Tensor ℝ [h, n, d])
    (k : Tensor ℝ [h, m, d]) (v : Tensor ℝ [h, m, w]) (s : ℝ)
    (mask : Option (Tensor Bool [n, m])) (schedule : Softmax.Schedule) (z : Fin h) (t : Fin n)
    (c : Fin w) :
    Tensor.scaledDotProductAttention (batch := [h]) q k v s mask none schedule (z, t, c, ()) =
      attention s (allowedKeys mask t) (fun i => q (z, t, i, ())) (fun j i => k (z, j, i, ()))
        (fun j c => v (z, j, c, ())) c := by
  cases schedule with
  | twoPass => exact scaledDotProductAttention_twoPass_apply_heads q k v s mask z t c
  | online blocks =>
    rw [Tensor.scaledDotProductAttention_online_eq (batch := [h])]
    exact scaledDotProductAttention_twoPass_apply_heads q k v s mask z t c

private theorem scaledDotProductAttention_forward_apply_heads {h n m d w : ℕ}
    (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, m])) (schedule : Softmax.Schedule)
    (q : Tensor ℝ [h, n, d])
    (k : Tensor ℝ [h, m, d]) (v : Tensor ℝ [h, m, w]) (τ : Tensor ℝ []) (z : Fin h) (t : Fin n)
    (c : Fin w) :
    (((Op.scaledDotProductAttention (batch := [h]) (rows := n) (keys := m) (depth := d) (width := w)
        masking schedule).rule? (α := ℝ) |>.get rfl).forward (q, k, v, τ, ms)).1 (z, t, c, ()) =
      attention τ.item (allowedKeys (Op.maskOf masking ms) t) (fun i => q (z, t, i, ()))
        (fun j i => k (z, j, i, ()))
        (fun j c => v (z, j, c, ())) c :=
  scaledDotProductAttention_apply_heads q k v τ.item (Op.maskOf masking ms) schedule z t c

private theorem get2_linear_forward_eq_sum {n d m : ℕ} (W : Tensor ℝ [m, d]) (b : Tensor ℝ [m])
    (x : Tensor ℝ [n, d]) (t : Fin n) (c : Fin m) :
    get2 (((Op.linear (lead := [n]) (inDim := d) (outDim := m)).rule? (α := ℝ) |>.get rfl).forward
        (W, b, x, ())).1 t c =
      Tensor.getScalar b c + ∑ j, get2 x t j * get2 W c j := by
  refine (get2_linear_forward W b x t c).trans ?_
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add, add_comm]
  exact congrArg (_ + ·) (Finset.sum_congr rfl fun k _ => mul_comm _ _)

/-- With a positive width `d` and an op `σ` acting entrywise as `act`, `block` at token `t`, entry
`i` is a composition of op forwards. It runs `Op.layerNorm`, `Op.linear`, `Op.reshape` and
`Op.permute` to the head axis, `Op.scaledDotProductAttention` with an optional mask for every
schedule (token `t` attends over `allowedKeys mask t`), the way back, and `Op.add` for the
residuals. A row without an allowed key gives zero attention on both sides. The parameters are read
from the tensors, head `z` and column `c` at index `finProdFinEquiv (z, c)`. -/
theorem block_eq_forward {n d h e f : ℕ} (hd : d > 0) (hlead : n = Shape.size [n])
    (hnormalized : d = Shape.size [d]) (hx : [n, d] = [n, d])
    (hsplit : Shape.size [n, h * e] = Shape.size [n, h, e])
    (hto : [h, n, e] = Shape.permute [n, h, e] (Shape.adjacentSwap [n, h, e] 0))
    (hfrom : [n, h, e] = Shape.permute [h, n, e]
      (Shape.adjacentSwap [h, n, e] 0))
    (hmerge : Shape.size [n, h, e] = Shape.size [n, h * e])
    (act : ℝ → ℝ) (σ : Op [.value [n, f]] [.value [n, f]]) (hσ : (σ.rule? (α := ℝ)).isSome)
    (hact : ∀ y t c, get2 ((σ.rule?.get hσ).forward (y, ())).1 t c = act (get2 y t c))
    (masking : Op.Masking)
    (ms : Port.Values ℝ (Op.maskPorts masking [n, n])) (schedule : Softmax.Schedule)
    (x : Tensor ℝ [n, d])
    (γ1 β1 γ2 β2 bo b2 : Tensor ℝ [d])
    (ε τ : Tensor ℝ []) (Wq Wk Wv : Tensor ℝ [h * e, d]) (bq bk bv : Tensor ℝ [h * e])
    (Wo : Tensor ℝ [d, h * e]) (W1 : Tensor ℝ [f, d]) (b1 : Tensor ℝ [f])
    (W2 : Tensor ℝ [d, f]) (t : Fin n) (i : Fin d) :
    let norm : Tensor ℝ [n, d] → Tensor ℝ [d] → Tensor ℝ [d] → Tensor ℝ [n, d] := fun y γ β =>
      (((Op.layerNorm hlead hnormalized hx).rule? (α := ℝ) |>.get rfl).forward
        (y, γ, β, ε, ())).1
    let split : Tensor ℝ [h * e, d] → Tensor ℝ [h * e] → Tensor ℝ [h, n, e] :=
      fun W b =>
        (((Op.permute (Shape.adjacentSwap [n, h, e] 0) [h, n, e] hto).rule?
          (α := ℝ) |>.get rfl).forward ((((Op.reshape hsplit).rule? (α := ℝ) |>.get rfl).forward
            ((((Op.linear (lead := [n]) (inDim := d) (outDim := h * e)).rule? (α := ℝ)
              |>.get rfl).forward (W, b, norm x γ1 β1, ())).1, ())).1, ())).1
    let o : Tensor ℝ [h, n, e] :=
      (((Op.scaledDotProductAttention (batch := [h]) (rows := n) (keys := n)
          (depth := e) (width := e)
        masking schedule).rule? (α := ℝ) |>.get rfl).forward
          (split Wq bq, split Wk bk, split Wv bv, τ, ms)).1
    let m : Tensor ℝ [n, h * e] :=
      (((Op.reshape hmerge).rule? (α := ℝ) |>.get rfl).forward
        ((((Op.permute (Shape.adjacentSwap [h, n, e] 0) [n, h, e] hfrom).rule?
          (α := ℝ) |>.get rfl).forward (o, ())).1, ())).1
    let s : Tensor ℝ [n, d] := (((Op.add (s := [n, d])).rule? (α := ℝ) |>.get rfl).forward
      (x, (((Op.linear (lead := [n]) (inDim := h * e) (outDim := d)).rule? (α := ℝ)
        |>.get rfl).forward (Wo, bo, m, ())).1, ())).1
    let g : Tensor ℝ [n, f] := ((σ.rule?.get hσ).forward
      ((((Op.linear (lead := [n]) (inDim := d) (outDim := f)).rule? (α := ℝ) |>.get rfl).forward
        (W1, b1, norm s γ2 β2, ())).1, ())).1
    block act
        { γ1 := Tensor.getScalar γ1, β1 := Tensor.getScalar β1
          wq := fun j p => get2 Wq (finProdFinEquiv p) j
          bq := fun p => Tensor.getScalar bq (finProdFinEquiv p)
          wk := fun j p => get2 Wk (finProdFinEquiv p) j
          bk := fun p => Tensor.getScalar bk (finProdFinEquiv p)
          wv := fun j p => get2 Wv (finProdFinEquiv p) j
          bv := fun p => Tensor.getScalar bv (finProdFinEquiv p)
          wo := fun p j => get2 Wo j (finProdFinEquiv p), bo := Tensor.getScalar bo
          γ2 := Tensor.getScalar γ2, β2 := Tensor.getScalar β2
          w1 := fun j c => get2 W1 c j, b1 := Tensor.getScalar b1
          w2 := fun c j => get2 W2 j c, b2 := Tensor.getScalar b2 }
        ε.item τ.item (allowedKeys (Op.maskOf masking ms)) (fun t j => get2 x t j) t i =
      get2 (((Op.add (s := [n, d])).rule? (α := ℝ) |>.get rfl).forward
        (s, (((Op.linear (lead := [n]) (inDim := f) (outDim := d)).rule? (α := ℝ)
          |>.get rfl).forward (W2, b2, g, ())).1, ())).1 t i := by
  intro norm split o m s g
  have hA : ∀ (y : Tensor ℝ [n, d]) (γ β : Tensor ℝ [d]) t j, get2 (norm y γ β) t j =
      layerNorm (Tensor.getScalar γ) (Tensor.getScalar β) ε.item (fun i => get2 y t i) j :=
    fun y γ β t j => get2_layerNorm_forward hd hlead hnormalized hx y γ β ε t j
  have hQ : ∀ (W : Tensor ℝ [h * e, d]) (b : Tensor ℝ [h * e]) (z : Fin h) (t : Fin n)
      (c : Fin e), split W b (z, t, c, ()) = Tensor.getScalar b (finProdFinEquiv (z, c)) +
        ∑ j, get2 (norm x γ1 β1) t j * get2 W (finProdFinEquiv (z, c)) j :=
    fun W b z t c =>
      (split_forward_apply _ hsplit hto z t c).trans (get2_linear_forward_eq_sum W b _ t _)
  have ho : ∀ z t c, o (z, t, c, ()) = attention τ.item (allowedKeys (Op.maskOf masking ms) t)
      (fun i => split Wq bq (z, t, i, ())) (fun j i => split Wk bk (z, j, i, ()))
      (fun j c => split Wv bv (z, j, c, ())) c :=
    fun z t c => scaledDotProductAttention_forward_apply_heads masking ms schedule _ _ _ τ z t c
  have hS : ∀ t i, get2 s t i = get2 x t i + (Tensor.getScalar bo i +
      ∑ zc : Fin h × Fin e, o (zc.1, t, zc.2, ()) * get2 Wo i (finProdFinEquiv zc)) :=
    fun t i => (get2_add_forward x _ t i).trans (congrArg (get2 x t i + ·)
      ((get2_linear_forward_eq_sum Wo bo m t i).trans (congrArg (Tensor.getScalar bo i + ·)
        ((Equiv.sum_comp finProdFinEquiv _).symm.trans (Finset.sum_congr rfl fun zc _ =>
          congrArg (· * _) (get2_merge_forward o hfrom hmerge t zc))))))
  have hG : ∀ t c, get2 g t c =
      act (Tensor.getScalar b1 c + ∑ j, get2 (norm s γ2 β2) t j * get2 W1 c j) :=
    fun t c => (hact _ t c).trans (congrArg act (get2_linear_forward_eq_sum W1 b1 _ t c))
  refine Eq.trans ?_ ((get2_add_forward s _ t i).trans
    (congrArg (get2 s t i + ·) (get2_linear_forward_eq_sum W2 b2 g t i))).symm
  simp only [block, heads, hS, hG, hA, ho, hQ]

section Rounded

open FloatLib.Numerics FloatLib.Floats.Formats.Flocq
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

variable {format : FloatFormat}

private theorem val_divNat (a : Rounded format) (n : ℕ) :
    (Algebraic.divNat a n).val = Model.roundAt format (a.val / n) := rfl

private theorem detach_eq (a : Rounded format) : Context.detach a = a := rfl

private theorem val_foldl_add {ι : Type*} (l : List ι) (f : ι → Rounded format)
    (a : Rounded format) :
    (l.foldl (fun s k => s + f k) a).val =
      (l.map fun k => (f k).val).foldl (fun s t => Model.roundAt format (s + t)) a.val := by
  rw [List.foldl_map]
  exact (List.foldl_hom (fun x : Rounded format => x.val) fun _ _ => rfl).symm

private theorem val_fold_add (order : ReduceOrder) (n : ℕ) (value : Fin n → Rounded format)
    (a : Rounded format) :
    (order.fold n (· + ·) a value).val =
      order.fold n (fun s t => Model.roundAt format (s + t)) a.val fun i => (value i).val := by
  simp only [ReduceOrder.fold]
  induction order.tree n with
  | leaf x => cases x <;> rfl
  | node l r hl hr =>
    simp only [ReductionTree.eval]
    rw [← hl, ← hr]
    rfl

/-- A fold over the entries of `(List.finRange n).map f`, read by position, is the fold of `f`. -/
private theorem fold_map_finRange {β : Type*} (order : ReduceOrder) (n : ℕ) (step : β → β → β)
    (start : β) (f : Fin n → β) :
    order.fold ((List.finRange n).map f).length step start
        (fun i => ((List.finRange n).map f)[i]) =
      order.fold n step start f := by
  have key : ∀ (m : ℕ) (h : m = n) (v : Fin m → β), (∀ i, v i = f (Fin.cast h i)) →
      order.fold m step start v = order.fold n step start f := by
    rintro m rfl v hv
    exact congrArg _ (funext hv)
  exact key _ (by simp) _ fun i => by simp; rfl

private theorem val_foldl_maximum {ι : Type*} (l : List ι) (f : ι → Rounded format)
    (a : Rounded format) :
    (l.foldl (fun s k => Context.maximum s (f k)) a).val =
      l.foldl (fun s k => max s (f k).val) a.val :=
  (List.foldl_hom (fun x : Rounded format => x.val) fun x k =>
    (val_maximum_rounded x (f k)).symm).symm

/-- At `Rounded format` with a representable `ε`, an entry of `normalizedEntry` reads as
`Arithmetic.layerNorm` at nearest rounding. -/
private theorem val_normalizedEntry {d : ℕ} (hd : d > 0) (act : ℝ → ℝ)
    (x γ β : Fin d → Rounded format) (ε : Rounded format)
    (hε : GenericRepresentable binaryRadix (Model.fexpOf format) ε.val) (j : Fin d) :
    (normalizedEntry d x (x j) (γ j) (β j) ε).val =
      (Arithmetic.nearest format id act).layerNorm (fun i => (γ i).val) (fun i => (β i).val)
        ε.val (fun i => (x i).val) j := by
  have hε' : Model.roundAt format |ε.val| = |ε.val| :=
    Model.roundAt_of_genericFormat format ((genericRepresentable_abs_iff _).2 hε)
  have hfold : ∀ c : Fin d → ℝ,
      (List.finRange d).foldl (fun a k => max a |Model.roundAt format (c k)|) 0 =
        (List.finRange (d - 1)).foldl
          (fun s (k : Fin (d - 1)) => max s |Model.roundAt format (c ⟨k + 1,
            Nat.add_lt_of_lt_sub k.2⟩)|) |Model.roundAt format (c ⟨0, hd⟩)| := fun c => by
    rw [TorchLean.List.foldl_finRange_of_pos hd, max_eq_right (abs_nonneg _)]
  have habs : ∀ a : Rounded format, (Algebraic.abs a).val = Model.roundAt format |a.val| :=
    Rounded.val_abs
  simp only [normalizedEntry, Arithmetic.layerNorm, Arithmetic.nearest, finEnumToList_fin,
    Fintype.card_fin, Nat.pos_iff_ne_zero.1 hd, ite_false, dite_eq_left hd, Nat.sub_zero, id,
    Rounded.val_add, Rounded.val_sub, Rounded.val_mul, Rounded.val_div, Rounded.val_sqrt,
    habs, val_divNat, val_fold_add, fold_map_finRange, val_foldl_maximum, val_maximum_rounded,
    Rounded.val_max, Rounded.val_zero, Rounded.roundAt_abs_roundAt, hε', detach_eq, ite_true,
    max_eq_left (abs_nonneg ε.val), hfold, Context.orFinite_eq_self _ (NF.isFinite_eq_true _)]

private theorem foldl_roundAt_add_filter {ι : Type*} (l : List ι) (p : ι → Prop)
    [DecidablePred p] (f : ι → ℝ) (hf : ∀ i, ¬p i → f i = 0) {a : ℝ}
    (ha : Model.roundAt format a = a) :
    (l.map f).foldl (fun s t => Model.roundAt format (s + t)) a =
      ((l.filter p).map f).foldl (fun s t => Model.roundAt format (s + t)) a := by
  induction l generalizing a with
  | nil => rfl
  | cons i l ih =>
    by_cases hi : p i
    · rw [List.filter_cons_of_pos (by simpa using hi), List.map_cons, List.map_cons,
        List.foldl_cons, List.foldl_cons]
      exact ih (Rounded.roundAt_roundAt _)
    · rw [List.filter_cons_of_neg (by simpa using hi), List.map_cons, List.foldl_cons, hf i hi,
        add_zero, ha]
      exact ih ha

private theorem val_sum_vector {m : ℕ} (u : Tensor (Rounded format) [m]) :
    (Tensor.sum u).val = ((List.finRange m).map fun j => (getScalar u j).val).foldl
      (fun s t => Model.roundAt format (s + t)) 0 := by
  conv_lhs => rw [Tensor.sum_eq_foldl, ← ofFn_getScalar u, Tensor.foldl_ofFn]
  rw [val_foldl_add, Rounded.val_zero]

private theorem exists_innermost_row {n m : ℕ} (S : Tensor (Rounded format) [n, m])
    (mask : Option (Tensor Bool [n, m])) (t : Fin n) (hs : (allowedKeys mask t).Nonempty) :
    ∃ u : Tensor (Rounded format) [m],
      unstack (Softmax.innermost S mask) t = Softmax.normalizeWeights u ∧
      ∀ j, (getScalar u j).val = if j ∈ allowedKeys mask t then
        Model.roundAt format (Real.exp (Model.roundAt format ((get2 S t j).val -
          (allowedKeys mask t).sup' hs fun j => (get2 S t j).val))) else 0 := by
  have hallowed (j : Fin m) :
      Softmax.allowed (mask.map (unstack · t)) j = true ↔ j ∈ allowedKeys mask t := by
    rw [allowedKeys, Finset.mem_filter]
    cases mask <;> simp [get2_eq_getScalar_unstack]
  obtain ⟨p, hp⟩ : ∃ p, Softmax.pivot? (unstack S t) (mask.map (unstack · t)) = some p := by
    cases h : Softmax.pivot? (unstack S t) (mask.map (unstack · t)) with
    | none =>
        obtain ⟨j, hj⟩ := hs
        have hblocked := (Softmax.pivot?_eq_none _ _).mp h j
        rw [(hallowed j).mpr hj] at hblocked
        cases hblocked
    | some p => exact ⟨p, rfl⟩
  obtain ⟨hpAllowed, hpMax⟩ :=
    Softmax.pivot?_spec (fun x : Rounded format => x.val) (fun _ _ => Iff.rfl) _ _ hp
  have hsup : ((allowedKeys mask t).sup' hs fun j => (get2 S t j).val) = (get2 S t p).val :=
    le_antisymm (Finset.sup'_le _ _ fun j hj => by
        simpa only [get2_eq_getScalar_unstack] using hpMax j ((hallowed j).mpr hj))
      (Finset.le_sup' (fun j => (get2 S t j).val) ((hallowed p).mp hpAllowed))
  refine ⟨Softmax.shiftedExp (unstack S t) (mask.map (unstack · t)) p, ?_, fun j => ?_⟩
  · rw [Softmax.unstack_innermost_matrix, Softmax.vec, hp]
  · rw [hsup, Softmax.shiftedExp, getScalar_ofFn]
    by_cases h : j ∈ allowedKeys mask t
    · rw [ite_eq_left ((hallowed j).mpr h), ite_eq_left h, Rounded.val_exp, Rounded.val_sub]
      simp only [get2_eq_getScalar_unstack]
    · rw [ite_eq_right (mt (hallowed j).mp h), ite_eq_right h]
      exact Rounded.val_zero _

private theorem val_get2_matmul_innermost {ι : Type} [FinEnum ι] {n m w : ℕ} (act : ℝ → ℝ)
    (S : Tensor (Rounded format) [n, m]) (V : Tensor (Rounded format) [m, w])
    (mask : Option (Tensor Bool [n, m])) (t : Fin n) (hs : (allowedKeys mask t).Nonempty)
    (τ : ℝ) (q : ι → ℝ) (k : Fin m → ι → ℝ)
    (hS : ∀ j, (get2 S t j).val = (Arithmetic.nearest format id act).round
      ((Arithmetic.nearest format id act).sum ((FinEnum.toList ι).map fun i =>
        (Arithmetic.nearest format id act).roundMul (q i * k j i)) * τ)) (c : Fin w) :
    (get2 (Tensor.matmul (Softmax.innermost S mask) V) t c).val =
      (Arithmetic.nearest format id act).attention τ hs
        ((List.finRange m).filter (· ∈ allowedKeys mask t)) q k
        (fun j c => (get2 V j c).val) c := by
  obtain ⟨u, hu, huv⟩ := exists_innermost_row S mask t hs
  have hrow : ∀ j, get2 (Softmax.innermost S mask) t j = getScalar u j / Tensor.sum u :=
    fun j => by
      rw [get2_eq_getScalar_unstack, hu]
      change getScalar (u / Tensor.full _ (Tensor.sum u)) j = _
      rw [Tensor.div_def, getScalar_zipWith, getScalar_full]
  have h0 : ∀ j, j ∉ allowedKeys mask t → (getScalar u j).val = 0 := fun j hj => by
    rw [huv, ite_eq_right hj]
  have hmem : ∀ j ∈ (List.finRange m).filter (· ∈ allowedKeys mask t), (getScalar u j).val =
      Model.roundAt format (Real.exp (Model.roundAt format ((get2 S t j).val -
        (allowedKeys mask t).sup' hs fun j => (get2 S t j).val))) := fun j hj => by
    rw [huv, ite_eq_left (by simpa using hj)]
  simp only [Arithmetic.nearest] at hS
  rw [get2_matmul]
  simp only [hrow]
  rw [val_foldl_add, Rounded.val_zero]
  simp only [Rounded.val_mul, Rounded.val_div, val_sum_vector]
  rw [foldl_roundAt_add_filter (List.finRange m) (· ∈ allowedKeys mask t)
      (fun j => (getScalar u j).val) h0 (Model.roundAt_zero format),
    foldl_roundAt_add_filter (List.finRange m) (· ∈ allowedKeys mask t) _ (fun j hj => by
      rw [h0 j hj, zero_div, Model.roundAt_zero, zero_mul, Model.roundAt_zero])
      (Model.roundAt_zero format),
    List.map_congr_left hmem]
  simp only [Arithmetic.attention, Arithmetic.nearest, id, ← hS]
  refine congrArg (List.foldl _ 0) (List.map_congr_left fun j hj => ?_)
  rw [hmem j hj]

private theorem val_get2_linear_forward {ι : Type} [FinEnum ι] {n d m : ℕ} (act : ℝ → ℝ)
    (e : ι → Fin d) (he : (FinEnum.toList ι).map e = List.finRange d)
    (W : Tensor (Rounded format) [m, d]) (b : Tensor (Rounded format) [m])
    (x : Tensor (Rounded format) [n, d]) (t : Fin n) (y : ι → ℝ)
    (hy : ∀ i, (get2 x t (e i)).val = y i) (c : Fin m) :
    (get2 (((Op.linear (lead := [n]) (inDim := d) (outDim := m)).rule? (α := Rounded format)
        |>.get rfl).forward (W, b, x, ())).1 t c).val =
      (Arithmetic.nearest format id act).linear (fun i c => (get2 W c (e i)).val)
        (fun c => (getScalar b c).val) y c := by
  refine (congrArg NF.val (get2_linear_forward W b x t c)).trans ?_
  rw [Rounded.val_add, val_foldl_add, Rounded.val_zero, ← he, List.map_map]
  simp only [Arithmetic.linear, Arithmetic.nearest, id, Function.comp_def, Rounded.val_mul, hy,
    mul_comm]

/-- At `Rounded format`, nearest-even rounding onto the grid of `format` with no exponent bound,
the real readings of the op-table block of `block_eq_forward` with the two-pass schedule are the
block evaluated in `Arithmetic.nearest format id act`, row `t` taking its allowed keys in
increasing order, when every row has an allowed key, the epsilon of the layer normalizations is
representable, and the op `σ` rounds `act`. -/
theorem nearest_block_eq_forward {n d h e f : ℕ} (hd : d > 0) (hlead : n = Shape.size [n])
    (hnormalized : d = Shape.size [d]) (hx : [n, d] = [n, d])
    (hsplit : Shape.size [n, h * e] = Shape.size [n, h, e])
    (hto : [h, n, e] = Shape.permute [n, h, e] (Shape.adjacentSwap [n, h, e] 0))
    (hfrom : [n, h, e] = Shape.permute [h, n, e]
      (Shape.adjacentSwap [h, n, e] 0))
    (hmerge : Shape.size [n, h, e] = Shape.size [n, h * e])
    (act : ℝ → ℝ) (σ : Op [.value [n, f]] [.value [n, f]])
    (hσ : (σ.rule? (α := Rounded format)).isSome)
    (hact : ∀ y t c, (get2 ((σ.rule?.get hσ).forward (y, ())).1 t c).val =
      Model.roundAt format (act (get2 y t c).val))
    (masking : Op.Masking)
    (ms : Port.Values (Rounded format) (Op.maskPorts masking [n, n]))
    (hkeys : ∀ t, (allowedKeys (Op.maskOf masking ms) t).Nonempty)
    (x : Tensor (Rounded format) [n, d]) (γ1 β1 γ2 β2 bo b2 : Tensor (Rounded format) [d])
    (ε τ : Tensor (Rounded format) [])
    (hε : GenericRepresentable binaryRadix (Model.fexpOf format) ε.item.val)
    (Wq Wk Wv : Tensor (Rounded format) [h * e, d]) (bq bk bv : Tensor (Rounded format) [h * e])
    (Wo : Tensor (Rounded format) [d, h * e]) (W1 : Tensor (Rounded format) [f, d])
    (b1 : Tensor (Rounded format) [f]) (W2 : Tensor (Rounded format) [d, f]) (t : Fin n)
    (i : Fin d) :
    let norm : Tensor (Rounded format) [n, d] → Tensor (Rounded format) [d] →
        Tensor (Rounded format) [d] → Tensor (Rounded format) [n, d] := fun y γ β =>
      (((Op.layerNorm hlead hnormalized hx).rule? (α := Rounded format) |>.get rfl).forward
        (y, γ, β, ε, ())).1
    let split : Tensor (Rounded format) [h * e, d] → Tensor (Rounded format) [h * e] →
        Tensor (Rounded format) [h, n, e] := fun W b =>
      (((Op.permute (Shape.adjacentSwap [n, h, e] 0) [h, n, e] hto).rule?
        (α := Rounded format) |>.get rfl).forward ((((Op.reshape hsplit).rule?
          (α := Rounded format) |>.get rfl).forward
          ((((Op.linear (lead := [n]) (inDim := d) (outDim := h * e)).rule?
            (α := Rounded format) |>.get rfl).forward (W, b, norm x γ1 β1, ())).1, ())).1,
          ())).1
    let o : Tensor (Rounded format) [h, n, e] :=
      (((Op.scaledDotProductAttention (batch := [h]) (rows := n) (keys := n)
          (depth := e) (width := e) masking .twoPass).rule? (α := Rounded format)
          |>.get rfl).forward
          (split Wq bq, split Wk bk, split Wv bv, τ, ms)).1
    let m : Tensor (Rounded format) [n, h * e] :=
      (((Op.reshape hmerge).rule? (α := Rounded format) |>.get rfl).forward
        ((((Op.permute (Shape.adjacentSwap [h, n, e] 0) [n, h, e] hfrom).rule?
          (α := Rounded format) |>.get rfl).forward (o, ())).1, ())).1
    let s : Tensor (Rounded format) [n, d] :=
      (((Op.add (s := [n, d])).rule? (α := Rounded format) |>.get rfl).forward
        (x, (((Op.linear (lead := [n]) (inDim := h * e) (outDim := d)).rule?
          (α := Rounded format) |>.get rfl).forward (Wo, bo, m, ())).1, ())).1
    let g : Tensor (Rounded format) [n, f] := ((σ.rule?.get hσ).forward
      ((((Op.linear (lead := [n]) (inDim := d) (outDim := f)).rule? (α := Rounded format)
        |>.get rfl).forward (W1, b1, norm s γ2 β2, ())).1, ())).1
    (Arithmetic.nearest format id act).block
        { γ1 := fun j => (getScalar γ1 j).val, β1 := fun j => (getScalar β1 j).val
          wq := fun j p => (get2 Wq (finProdFinEquiv p) j).val
          bq := fun p => (getScalar bq (finProdFinEquiv p)).val
          wk := fun j p => (get2 Wk (finProdFinEquiv p) j).val
          bk := fun p => (getScalar bk (finProdFinEquiv p)).val
          wv := fun j p => (get2 Wv (finProdFinEquiv p) j).val
          bv := fun p => (getScalar bv (finProdFinEquiv p)).val
          wo := fun p j => (get2 Wo j (finProdFinEquiv p)).val
          bo := fun j => (getScalar bo j).val
          γ2 := fun j => (getScalar γ2 j).val, β2 := fun j => (getScalar β2 j).val
          w1 := fun j c => (get2 W1 c j).val, b1 := fun c => (getScalar b1 c).val
          w2 := fun c j => (get2 W2 j c).val, b2 := fun j => (getScalar b2 j).val }
        ε.item.val τ.item.val hkeys
        (fun t => (List.finRange n).filter (· ∈ allowedKeys (Op.maskOf masking ms) t))
        (fun t j => (get2 x t j).val) t i =
      (get2 (((Op.add (s := [n, d])).rule? (α := Rounded format) |>.get rfl).forward
        (s, (((Op.linear (lead := [n]) (inDim := f) (outDim := d)).rule? (α := Rounded format)
          |>.get rfl).forward (W2, b2, g, ())).1, ())).1 t i).val := by
  intro norm split o m s g
  let A := Arithmetic.nearest format id act
  have hid : ∀ k, (FinEnum.toList (Fin k)).map id = List.finRange k := fun k => by
    rw [finEnumToList_fin, List.map_id]
  have hA : ∀ (y : Tensor (Rounded format) [n, d]) (γ β : Tensor (Rounded format) [d]) t j,
      (get2 (norm y γ β) t j).val = A.layerNorm (fun i => (getScalar γ i).val)
        (fun i => (getScalar β i).val) ε.item.val (fun i => (get2 y t i).val) j :=
    fun y γ β t j => by
      change (get2 (Tensor.layerNorm y [⟨1, Nat.one_lt_two⟩] γ β ε.item) t j).val = _
      rw [get2_layerNorm_eq_normalizedEntry]
      exact val_normalizedEntry hd act (get2 y t) (getScalar γ) (getScalar β) ε.item hε j
  have hQ : ∀ (W : Tensor (Rounded format) [h * e, d]) (b : Tensor (Rounded format) [h * e])
      (z : Fin h) (t : Fin n) (c : Fin e), (split W b (z, t, c, ())).val =
        A.linear (fun j p => (get2 W (finProdFinEquiv p) j).val)
          (fun p => (getScalar b (finProdFinEquiv p)).val)
          (A.layerNorm (fun i => (getScalar γ1 i).val) (fun i => (getScalar β1 i).val)
            ε.item.val (fun i => (get2 x t i).val)) (z, c) := fun W b z t c => by
    refine (congrArg NF.val (split_forward_apply _ hsplit hto z t c)).trans ?_
    exact val_get2_linear_forward act id (hid d) W b _ t _ (fun j => hA x γ1 β1 t j) _
  have ho : ∀ z t c, (o (z, t, c, ())).val = A.attention τ.item.val (hkeys t)
      ((List.finRange n).filter (· ∈ allowedKeys (Op.maskOf masking ms) t))
      (fun i => (split Wq bq (z, t, i, ())).val) (fun j i => (split Wk bk (z, j, i, ())).val)
      (fun j c => (split Wv bv (z, j, c, ())).val) c := fun z t c => by
    obtain ⟨S, hS, hO⟩ := exists_scaledDotProductAttention_heads_apply rfl (split Wq bq)
      (split Wk bk) (split Wv bv) τ.item (Op.maskOf masking ms) z
    change (Tensor.scaledDotProductAttention (batch := [h]) (split Wq bq) (split Wk bk)
      (split Wv bv) τ.item (Op.maskOf masking ms) none .twoPass (z, t, c, ())).val = _
    rw [hO, val_get2_matmul_innermost act S _ (Op.maskOf masking ms) t (hkeys t) τ.item.val _ _
      (fun j => by
      rw [hS, Rounded.val_mul, val_foldl_add, Rounded.val_zero, finEnumToList_fin]
      simp only [Rounded.val_mul]
      rfl)]
    simp only [get2_eq_apply, Tensor.unstack_apply]
    rfl
  have hS : ∀ t i, (get2 s t i).val = A.store (A.round ((get2 x t i).val +
      A.linear (fun p j => (get2 Wo j (finProdFinEquiv p)).val) (fun j => (getScalar bo j).val)
        (fun p => (o (p.1, t, p.2, ())).val) i)) := fun t i => by
    refine (congrArg NF.val (get2_add_forward x _ t i)).trans ?_
    rw [Rounded.val_add,
      val_get2_linear_forward act finProdFinEquiv (map_finProdFinEquiv_finEnumToList h e) Wo bo m
        t _ (fun zc => congrArg NF.val (get2_merge_forward o hfrom hmerge t zc)) i]
    rfl
  have hG : ∀ t c, (get2 g t c).val = A.act (A.linear (fun j c => (get2 W1 c j).val)
      (fun c => (getScalar b1 c).val) (fun j => (get2 (norm s γ2 β2) t j).val) c) :=
    fun t c => (hact _ t c).trans (congrArg (Model.roundAt format ∘ act)
      (val_get2_linear_forward act id (hid d) W1 b1 _ t _ (fun _ => rfl) c))
  refine Eq.trans ?_ (congrArg NF.val (get2_add_forward s _ t i)).symm
  rw [Rounded.val_add, val_get2_linear_forward act id (hid f) W2 b2 g t _ (fun _ => rfl) i]
  simp only [Arithmetic.block, hS, hG, hA, ho, hQ, A]
  rfl

end Rounded

end TorchLean.Roundoff.TransformerBlock

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Reduce.Order

/-!
# Scaled matrix products in a reduction order

`Attention.scaledMatmul broadcastA broadcastB a b scale order` is `scale * (a * b)` with both batch
prefixes broadcast, its sums in the order `order`. In another order than the left fold it is
`Attention.scaledMatmul.products`, `Attention.scaledMatmul.slice` at every coordinate of the shared
batch prefix. On a supported carrier an entry of the slice folds the checked products
`(value, flags)` of its row and column with `order.fold` from `(0, 0)` and `Attention.checkedAdd`.
That step adds the values and joins the flags of both operands with those of the addition, and
with one more when a nonzero right operand is absorbed: in the left fold the right operand is the
incoming product. When a flag of the fold or of the scaling is set, the entry is replayed exactly
and rounded once by `Attention.replayProducts?`, as in the left fold, since the replay does not
depend on the order. On an unsupported carrier it is `Tensor.scale (Tensor.matmul a b order) scale`.

- `scaledMatmul.slice_leftFold`, `scaledMatmul.products_leftFold`: in the left fold they are
  `scaledProductsSlice` and `scaledProducts` on one group, at every scalar, so
  `scaledMatmul_eq_products` gives `scaledMatmul` in every order, the left fold included, through
  `scaledMatmul.products`.
- `scaledMatmul.products_ofTree_tree`, `scaledMatmul_ofTree_tree`: in any order they are the same
  operation in the order `ofTree` of the order's tree over the inner dimension, so a bound proved
  at every `ofTree` order holds at every order.
- `scaledMatmul_eq_leftFold_real`: over `ℝ`, in an order that covers the inner dimension,
  `scaledMatmul` is the left fold.
-/

@[expose] public section

namespace TorchLean.Attention

open Tensor

variable {α : Type} [Storage α] [Context α]

/-- In the left fold, `scaledMatmul.slice` is the one-group `scaledProductsSlice`. -/
theorem scaledMatmul.slice_leftFold {m n p : Nat} (a : Tensor α [m, n]) (b : Tensor α [n, p])
    (scale : α) :
    scaledMatmul.slice .leftFold a b scale =
      scaledProductsSlice (fun _ : Fin 1 => a) (fun _ => b) scale := by
  unfold scaledMatmul.slice scaledProductsSlice
  by_cases hs : (inferInstance : Numeric.QuotientArithmetic α).supported
  · simp only [hs, Bool.not_true, Bool.false_eq_true, ite_false, ReduceOrder.fold_leftFold,
      checkedAdd, Nat.or_zero, List.finRange_zero, List.foldl_nil]
  · simp only [hs, Bool.not_false, ite_true, Bool.false_eq_true, ite_false, List.finRange_zero,
      List.foldl_nil]

/-- In the left fold, `scaledMatmul.products` is the one-group `scaledProducts`. -/
theorem scaledMatmul.products_leftFold {batch : Shape} {m n p : Nat}
    (a : Tensor α (batch ++ [m, n])) (b : Tensor α (batch ++ [n, p])) (scale : α) :
    scaledMatmul.products .leftFold a b scale =
      scaledProducts (fun _ : Fin 1 => a) (fun _ => b) scale := by
  rw [scaledProducts_eq_scaledProductsFast]
  induction batch with
  | scalar => rw [scaledProductsFast_scalar]; exact scaledMatmul.slice_leftFold a b scale
  | dim k rest ih => simp only [scaledMatmul.products, scaledProductsFast_dim, ih]

/-- In every order, `scaledMatmul` is `scaledMatmul.products` on the operands broadcast to the
shared batch prefix. -/
theorem scaledMatmul_eq_products {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left : Tensor α (batchA ++ [m, n])) (right : Tensor α (batchB ++ [n, p])) (scale : α)
    (order : ReduceOrder) :
    scaledMatmul broadcastA broadcastB left right scale order =
      scaledMatmul.products order
        (Tensor.broadcast left _ (Shape.CanBroadcastTo.concat_right [m, n] broadcastA).dims
          (Shape.CanBroadcastTo.concat_right [m, n] broadcastA).broadcastDims)
        (Tensor.broadcast right _ (Shape.CanBroadcastTo.concat_right [n, p] broadcastB).dims
          (Shape.CanBroadcastTo.concat_right [n, p] broadcastB).broadcastDims) scale := by
  cases order
  · exact (scaledMatmul.products_leftFold _ _ _).symm
  all_goals rfl

/-- `scaledMatmul.products` in any order is `scaledMatmul.products` in the order `ofTree` of the
order's tree over the inner dimension (`ReduceOrder.fold_ofTree_tree`). -/
theorem scaledMatmul.products_ofTree_tree {batch : Shape} {m n p : Nat}
    (a : Tensor α (batch ++ [m, n])) (b : Tensor α (batch ++ [n, p])) (scale : α)
    (order : ReduceOrder) :
    scaledMatmul.products (.ofTree ((order.tree n).map (Option.map Fin.val))) a b scale =
      scaledMatmul.products order a b scale := by
  induction batch with
  | scalar =>
      have hm : Tensor.matmul a b (.ofTree ((order.tree n).map (Option.map Fin.val))) =
          Tensor.matmul a b order :=
        matmulCommonBatch_ofTree_tree (batch := .scalar) a b order
      simp only [scaledMatmul.products, scaledMatmul.slice, hm, ReduceOrder.fold_ofTree_tree]
  | dim k rest ih => simp only [scaledMatmul.products, ih]

/-- `scaledMatmul` in any order is `scaledMatmul` in the order `ofTree` of the order's tree over
the inner dimension (`scaledMatmul.products_ofTree_tree`). -/
theorem scaledMatmul_ofTree_tree {batchA batchB batch : Shape} {m n p : Nat}
    (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left : Tensor α (batchA ++ [m, n])) (right : Tensor α (batchB ++ [n, p])) (scale : α)
    (order : ReduceOrder) :
    scaledMatmul broadcastA broadcastB left right scale
        (.ofTree ((order.tree n).map (Option.map Fin.val))) =
      scaledMatmul broadcastA broadcastB left right scale order := by
  rw [scaledMatmul_eq_products _ _ _ _ _ (.ofTree _), scaledMatmul_eq_products _ _ _ _ _ order,
    scaledMatmul.products_ofTree_tree]

private theorem scaledMatmul.products_real {order : ReduceOrder} {batch : Shape} {m n p : Nat}
    (a : Tensor ℝ (batch ++ [m, n])) (b : Tensor ℝ (batch ++ [n, p])) (scale : ℝ)
    (hcov : order.Covers n) :
    scaledMatmul.products order a b scale = scaledMatmul.products .leftFold a b scale := by
  induction batch with
  | scalar =>
      have hm : Tensor.matmul a b order = Tensor.matmul a b :=
        contract_eq_leftFold a b _ _ _ _ _ (hcov.mono (Nat.le_of_eq (Shape.size_vector n)))
      simp only [scaledMatmul.products, scaledMatmul.slice,
        Numeric.QuotientArithmetic.supported_real, Bool.not_false, ite_true, hm]
  | dim k rest ih => simp only [scaledMatmul.products, ih]

/-- Over `ℝ`, `scaledMatmul` in an order that covers the inner dimension is the left fold. -/
theorem scaledMatmul_eq_leftFold_real {order : ReduceOrder} {batchA batchB batch : Shape}
    {m n p : Nat} (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch)
    (left : Tensor ℝ (batchA ++ [m, n])) (right : Tensor ℝ (batchB ++ [n, p])) (scale : ℝ)
    (hcov : order.Covers n) :
    scaledMatmul broadcastA broadcastB left right scale order =
      scaledMatmul broadcastA broadcastB left right scale := by
  rw [scaledMatmul_eq_products _ _ _ _ _ order, scaledMatmul_eq_products _ _ _ _ _ .leftFold]
  exact scaledMatmul.products_real _ _ scale hcov

end TorchLean.Attention

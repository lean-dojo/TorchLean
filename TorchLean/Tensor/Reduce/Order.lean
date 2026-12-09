/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.Window

/-!
# Reductions in every order

The ordered operations take a `ReduceOrder` as their last argument, the left fold by default. In
the left fold each runs its own loop over the entries in index order; in another order it folds
them with the order's tree, `ReduceOrder.fold` (`TorchLean/Tensor/Reduce/ReduceOrder.lean`). This
module states that tree form at every order and when the order does not change the result.

- `reduce_eq_fold`, `contract_eq_fold`, `windowSum_eq_fold`, `cumsum_eq_scan`, `cumprod_eq_scan`,
  `cummax_eq_scanPick` and `cummin_eq_scanPick` give each operation at every order, the left fold
  included, as its tree form, and `reduce_sum_apply_eq_fold` and its companions read one entry of a
  reduction, a contraction or a pool that way.
- At the count each operation reduces, an order is read only through its tree there, so the
  operation in any order is the operation in the order `ofTree` of that tree: `reduce_ofTree_tree`,
  `mean_ofTree_tree`, `contract_ofTree_tree`, `matmulCommonBatch_ofTree_tree`,
  `batchMatmul_ofTree_tree`, `cumsum_apply_ofTree_tree` and `pool_ofTree_tree` (sum, maximum
  and minimum pools). A bound proved at every `ofTree` order for one of these operations, as the
  roundoff rows are, holds at every order through them. `cumprod`, `cummax`, `cummin`, the
  adaptive pools and `einsum` have no such theorem.
- Under an associative and commutative step, an order that covers the count each operation reduces
  gives the left fold: `reduce_eq_leftFold`, `mean_eq_leftFold`, `contract_eq_leftFold`,
  `matmulCommonBatch_eq_leftFold`, `batchMatmul_eq_leftFold`, `pool_eq_leftFold`,
  `cumsum_eq_leftFold` and `cumprod_eq_leftFold`, through `ReduceOrder.fold_eq_leftFold` and
  `ReduceOrder.scan_eq_leftFold`. A maximum or minimum pool selects an entry, the same in every
  order.
- `ReduceOrder.pick` is associative when its test compares the images of the entries in a linear
  order, so `ReduceOrder.scanPick_eq_leftFold` holds then, and `cummax_eq_leftFold` and
  `cummin_eq_leftFold` hold at every scalar whose tests of `cummax` and `cummin` are such
  comparisons.
- `reduce_sum_eq_leftFold_real` and its companions instantiate them over `ℝ` for sums, products,
  maxima, minima, means, pools and scans, `cummax_eq_leftFold_real` and
  `cummin_eq_leftFold_real` for running maxima and minima with their indices, and
  `cummaxBackward_eq_leftFold_real` and `cumminBackward_eq_leftFold_real` for their pullbacks.
  `TorchLean/Tensor/ConfiguredBinary/Order.lean` instantiates the last two at every configured
  binary format, NaN included.

`Einops.Lowering.einsum` (`TorchLean/Tensor/Einops/Lowering/Einsum/Order.lean`) and
`Attention.scaledMatmul` (`TorchLean/Tensor/Layers/Attention/Order.lean`) have the same statements.
The floating-point error of an ordered sum is bounded by the depth of its order in
`TorchLean/Verify/Floats/IEEE754/Order.lean`.
-/

@[expose] public section

namespace TorchLean.Tensor

section

variable {α : Type} [Storage α] {s t : Shape}

/-! ## Reductions -/

/-- In every order, an entry of `reduce` folds its fiber with `order.fold`, from the seed of `op`,
or, when `op` has none, `Option.merge` of the step from `none` over the entries, which is `some`
value since the fiber is nonempty. -/
theorem reduce_eq_fold (op : ReduceOp) [ReduceOp.Scalar op α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (order : ReduceOrder) :
    reduce op x dims keepdim h order =
      Tensor.ofCoordFn fun o =>
        let value := fun i : Fin (Shape.size (s.selectAxes dims)) =>
          x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i))
        match hs : ReduceOp.Scalar.seed (op := op) (α := α) with
        | some seed => order.fold _ (ReduceOp.Scalar.step (op := op)) seed value
        | none =>
            (order.fold _ (Option.merge (ReduceOp.Scalar.step (op := op))) none
              fun i => some (value i)).getD
              (value ⟨0, Shape.size_selectAxes_pos (h (by simp [hs]))⟩) := by
  cases order
  · dsimp only [reduce]
    refine congrArg (Tensor.ofCoordFn (α := α)) (funext fun o => ?_)
    split
    next seed₁ h₁ =>
      split
      next seed₂ h₂ =>
        cases h₁.symm.trans h₂
        exact (ReduceOrder.fold_leftFold _ _ _ _).symm
      next h₂ => cases h₁.symm.trans h₂
    next h₁ =>
      split
      next seed₂ h₂ => cases h₁.symm.trans h₂
      next h₂ =>
        rw [ReduceOrder.fold_leftFold_merge (Shape.size_selectAxes_pos (h (by simp [h₁]))),
          Option.getD_some]
  all_goals rfl

/-- In every order, an entry of a sum is the order's fold, from zero, of the entries the output
coordinate reduces. -/
theorem reduce_sum_apply_eq_fold [Add α] [Zero α] (order : ReduceOrder) (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := .sum) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) :
    reduce .sum x dims keepdim h order o =
      order.fold _ (· + ·) 0 fun i =>
        x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) := by
  rw [reduce_eq_fold _ _ _ _ _ order]
  exact Tensor.get_ofCoordFn _ o

/-- In every order, an entry of a product is the order's fold, from one, of the entries the output
coordinate reduces. -/
theorem reduce_prod_apply_eq_fold [Mul α] [One α] (order : ReduceOrder) (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := .prod) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) :
    reduce .prod x dims keepdim h order o =
      order.fold _ (· * ·) 1 fun i =>
        x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)) := by
  rw [reduce_eq_fold _ _ _ _ _ order]
  exact Tensor.get_ofCoordFn _ o

/-- In every order, an entry of a maximum is the order's fold of `Option.merge Context.maximum`,
from `none`, of the entries the output coordinate reduces. -/
theorem reduce_max_apply_eq_fold [Context α] (order : ReduceOrder) (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := .max) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) :
    reduce .max x dims keepdim h order o =
      (order.fold _ (Option.merge Context.maximum) none
        fun i => some (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)))).getD
        (x (s.reduceSource dims keepdim o
          (Shape.Coord.unlinearize ⟨0, Shape.size_selectAxes_pos (h rfl)⟩))) := by
  rw [reduce_eq_fold _ _ _ _ _ order]
  exact Tensor.get_ofCoordFn _ o

/-- In every order, an entry of a minimum is the order's fold of `Option.merge Context.minimum`,
from `none`, of the entries the output coordinate reduces. -/
theorem reduce_min_apply_eq_fold [Context α] (order : ReduceOrder) (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := .min) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (o : (s.reduce dims keepdim).Coord) :
    reduce .min x dims keepdim h order o =
      (order.fold _ (Option.merge Context.minimum) none
        fun i => some (x (s.reduceSource dims keepdim o (Shape.Coord.unlinearize i)))).getD
        (x (s.reduceSource dims keepdim o
          (Shape.Coord.unlinearize ⟨0, Shape.size_selectAxes_pos (h rfl)⟩))) := by
  rw [reduce_eq_fold _ _ _ _ _ order]
  exact Tensor.get_ofCoordFn _ o

/-- Under an associative and commutative step, `reduce` in an order that covers the fiber is the
left fold. -/
theorem reduce_eq_leftFold {order : ReduceOrder} (op : ReduceOp) [ReduceOp.Scalar op α]
    (hassoc : ∀ x y z : α, ReduceOp.Scalar.step (op := op) (ReduceOp.Scalar.step (op := op) x y) z =
      ReduceOp.Scalar.step (op := op) x (ReduceOp.Scalar.step (op := op) y z))
    (hcomm : ∀ x y : α, ReduceOp.Scalar.step (op := op) x y = ReduceOp.Scalar.step (op := op) y x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce op x dims keepdim h order = reduce op x dims keepdim h := by
  have : Std.Associative (ReduceOp.Scalar.step (op := op) (α := α)) := ⟨hassoc⟩
  have : Std.Commutative (ReduceOp.Scalar.step (op := op) (α := α)) := ⟨hcomm⟩
  rw [reduce_eq_fold _ _ _ _ _ order, reduce_eq_fold _ _ _ _ _ .leftFold]
  simp only [ReduceOrder.fold_eq_leftFold hcov hassoc hcomm,
    ReduceOrder.fold_eq_leftFold hcov (Std.Associative.assoc (op := Option.merge _))
      (Std.Commutative.comm (op := Option.merge _))]

/-- Under associative and commutative addition, `mean` in an order that covers the fiber is the
left fold. -/
theorem mean_eq_leftFold [Context α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    mean x dims keepdim order = mean x dims keepdim := by
  simp only [mean, reduce_eq_leftFold .sum hassoc hcomm x dims keepdim _ hcov]

/-- `reduce` in any order is `reduce` in the order `ofTree` of the order's tree over the fiber
(`ReduceOrder.fold_ofTree_tree`): a theorem proved at every `ofTree` order holds at every order. -/
theorem reduce_ofTree_tree (op : ReduceOp) [ReduceOp.Scalar op α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : (ReduceOp.Scalar.seed (op := op) (α := α)).isNone → ∀ d ∈ dims, 0 < s.extent d)
    (order : ReduceOrder) :
    reduce op x dims keepdim h
        (.ofTree ((order.tree (Shape.size (s.selectAxes dims))).map (Option.map Fin.val))) =
      reduce op x dims keepdim h order := by
  simp only [reduce_eq_fold, ReduceOrder.fold_ofTree_tree]

/-- `mean` in any order is `mean` in the order `ofTree` of the order's tree over the fiber
(`reduce_ofTree_tree`). -/
theorem mean_ofTree_tree [Context α] (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (order : ReduceOrder) :
    mean x dims keepdim
        (.ofTree ((order.tree (Shape.size (s.selectAxes dims))).map (Option.map Fin.val))) =
      mean x dims keepdim order := by
  simp only [mean, reduce_ofTree_tree]

/-! ## Contractions -/

/-- In every order, an entry of `contract` adds the products of its contracted entries with
`order.fold`, from zero. -/
theorem contract_eq_fold [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims)
    (order : ReduceOrder) :
    contract x y dims batchDims out h hout order =
      Tensor.ofCoordFn fun o =>
        order.fold _ (· + ·) 0 fun i =>
          x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
              (Shape.Coord.unlinearize i)) *
            y (h.contractRight (Shape.Coord.reindexEq hout o) (Shape.Coord.unlinearize i)) := by
  cases order
  · simp only [contract, ReduceOrder.fold_leftFold]
  all_goals rfl

/-- In every order, an entry of `contract` is the order's fold, from zero, of the products of the
entries it pairs. -/
theorem contract_apply_eq_fold [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims)
    (order : ReduceOrder) (o : out.Coord) :
    contract x y dims batchDims out h hout order o =
      order.fold _ (· + ·) 0 fun i =>
        x (s.contractLeft t dims batchDims (Shape.Coord.reindexEq hout o)
            (Shape.Coord.unlinearize i)) *
          y (h.contractRight (Shape.Coord.reindexEq hout o) (Shape.Coord.unlinearize i)) := by
  rw [contract_eq_fold _ _ _ _ _ _ _ order]
  exact Tensor.get_ofCoordFn _ o

/-- Under associative and commutative addition, `contract` in an order that covers the contracted
coordinates is the left fold. -/
theorem contract_eq_leftFold [AddCommSemigroup α] [Mul α] [Zero α] {order : ReduceOrder}
    (x : Tensor α s) (y : Tensor α t) (dims batchDims : List (Fin s.rank × Fin t.rank))
    (out : Shape) (h : Shape.ContractValid s t dims batchDims)
    (hout : out = s.contract t dims batchDims)
    (hcov : order.Covers (Shape.size ((dims.map Prod.fst).map s.extent))) :
    contract x y dims batchDims out h hout order = contract x y dims batchDims out h hout := by
  rw [contract_eq_fold _ _ _ _ _ _ _ order, contract_eq_fold _ _ _ _ _ _ _ .leftFold]
  simp only [ReduceOrder.fold_eq_leftFold (β := α) hcov add_assoc add_comm]

/-- `contract` in any order is `contract` in the order `ofTree` of the order's tree over the
contracted coordinates (`ReduceOrder.fold_ofTree_tree`). -/
theorem contract_ofTree_tree [Add α] [Mul α] [Zero α] (x : Tensor α s) (y : Tensor α t)
    (dims batchDims : List (Fin s.rank × Fin t.rank)) (out : Shape)
    (h : Shape.ContractValid s t dims batchDims) (hout : out = s.contract t dims batchDims)
    (order : ReduceOrder) :
    contract x y dims batchDims out h hout
        (.ofTree ((order.tree (Shape.size ((dims.map Prod.fst).map s.extent))).map
          (Option.map Fin.val))) =
      contract x y dims batchDims out h hout order := by
  rw [contract_eq_fold _ _ _ _ _ _ _ (.ofTree _), contract_eq_fold _ _ _ _ _ _ _ order]
  simp only [ReduceOrder.fold_ofTree_tree]

/-- Under associative and commutative addition, `matmulCommonBatch` in an order that covers the
inner dimension is the left fold. -/
theorem matmulCommonBatch_eq_leftFold [AddCommSemigroup α] [Mul α] [Zero α]
    {order : ReduceOrder} {batch : Shape} {m n p : Nat} (A : Tensor α (batch ++ [m, n]))
    (B : Tensor α (batch ++ [n, p])) (hcov : order.Covers n) :
    matmulCommonBatch A B order = matmulCommonBatch A B := by
  induction batch with
  | scalar =>
      refine contract_eq_leftFold A B _ _ _ _ _ (hcov.mono ?_)
      exact Nat.le_of_eq (Shape.size_vector n)
  | dim k rest ih => simp only [matmulCommonBatch, ih]

/-- `matmulCommonBatch` in any order is `matmulCommonBatch` in the order `ofTree` of the order's
tree over the inner dimension (`ReduceOrder.fold_ofTree_tree`). -/
theorem matmulCommonBatch_ofTree_tree [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (A : Tensor α (batch ++ [m, n])) (B : Tensor α (batch ++ [n, p])) (order : ReduceOrder) :
    matmulCommonBatch A B (.ofTree ((order.tree n).map (Option.map Fin.val))) =
      matmulCommonBatch A B order := by
  induction batch with
  | scalar =>
      have key : ∀ k, k = n → ∀ (step : α → α → α) (start : α) (value : Fin k → α),
          (ReduceOrder.ofTree ((order.tree n).map (Option.map Fin.val))).fold k step start value =
            order.fold k step start value := by
        rintro k rfl step start value
        exact ReduceOrder.fold_ofTree_tree order k step start value
      refine (contract_eq_fold A B _ _ _ _ _ _).trans
        (Eq.trans ?_ (contract_eq_fold A B _ _ _ _ _ _).symm)
      congr 1
      funext o
      exact key _ (Shape.size_vector n) _ _ _
  | dim k rest ih => simp only [matmulCommonBatch, ih]

/-- Under associative and commutative addition, `batchMatmul` in an order that covers the inner
dimension is the left fold. -/
theorem batchMatmul_eq_leftFold [AddCommSemigroup α] [Mul α] [Zero α] {order : ReduceOrder}
    {batchA batchB batch : Shape} {m n p : Nat} (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (A : Tensor α (batchA ++ [m, n]))
    (B : Tensor α (batchB ++ [n, p])) (hcov : order.Covers n) :
    batchMatmul broadcastA broadcastB A B order = batchMatmul broadcastA broadcastB A B :=
  matmulCommonBatch_eq_leftFold _ _ hcov

/-- `batchMatmul` in any order is `batchMatmul` in the order `ofTree` of the order's tree over the
inner dimension (`matmulCommonBatch_ofTree_tree`). -/
theorem batchMatmul_ofTree_tree [Add α] [Mul α] [Zero α] {batchA batchB batch : Shape}
    {m n p : Nat} (broadcastA : Shape.CanBroadcastTo batchA batch)
    (broadcastB : Shape.CanBroadcastTo batchB batch) (A : Tensor α (batchA ++ [m, n]))
    (B : Tensor α (batchB ++ [n, p])) (order : ReduceOrder) :
    batchMatmul broadcastA broadcastB A B (.ofTree ((order.tree n).map (Option.map Fin.val))) =
      batchMatmul broadcastA broadcastB A B order :=
  matmulCommonBatch_ofTree_tree _ _ order

/-! ## Scans and running selections -/

/-- Under an associative and commutative step, a scan in an order that covers the length of the
axis is the left-fold scan. -/
theorem ReduceOrder.scan_eq_leftFold {order : ReduceOrder} {step : α → α → α}
    (hassoc : ∀ x y z, step (step x y) z = step x (step y z)) (hcomm : ∀ x y, step x y = step y x)
    (init : α) (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    order.scan step init x dim = ReduceOrder.leftFold.scan step init x dim := by
  simp only [ReduceOrder.scan,
    fun c : s.Coord => ReduceOrder.fold_eq_leftFold (hcov.mono (Shape.Coord.get c dim).isLt)
      hassoc hcomm (n := (Shape.Coord.get c dim).val + 1)]

/-- In every order, `cumsum` is the scan of `+` from zero in that order. -/
theorem cumsum_eq_scan [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder) : cumsum x dim order = order.scan (· + ·) 0 x dim := by
  cases order
  · simp only [cumsum, ReduceOrder.scan, ReduceOrder.fold_leftFold, Tensor.foldl_ofFn]
  all_goals rfl

/-- An entry of `cumsum` in any order is the entry in the order `ofTree` of the order's tree over
its prefix (`ReduceOrder.fold_ofTree_tree`). -/
theorem cumsum_apply_ofTree_tree [Add α] [Zero α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder) (c : s.Coord) :
    cumsum x dim
        (.ofTree ((order.tree ((Shape.Coord.get c dim).val + 1)).map (Option.map Fin.val))) c =
      cumsum x dim order c := by
  rw [cumsum_eq_scan, cumsum_eq_scan, ReduceOrder.scan, ReduceOrder.scan, Tensor.get_ofCoordFn,
    Tensor.get_ofCoordFn, ReduceOrder.fold_ofTree_tree]

/-- In every order, `cumprod` is the scan of `*` from one in that order. -/
theorem cumprod_eq_scan [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder) : cumprod x dim order = order.scan (· * ·) 1 x dim := by
  cases order
  · simp only [cumprod, ReduceOrder.scan, ReduceOrder.fold_leftFold, Tensor.foldl_ofFn]
  all_goals rfl

/-- In every order, an entry of `cumprod` is the order's fold, from one, of its prefix. -/
theorem cumprod_apply_eq_fold [Mul α] [One α] (x : Tensor α s) (dim : Fin s.rank)
    (order : ReduceOrder) (c : s.Coord) :
    cumprod x dim order c =
      order.fold _ (· * ·) 1 fun i : Fin ((Shape.Coord.get c dim).val + 1) =>
        x (Shape.Coord.update c dim (Fin.castLE (Shape.Coord.get c dim).isLt i)) := by
  rw [cumprod_eq_scan x dim order]
  exact Tensor.get_ofCoordFn _ c

/-- Under associative and commutative addition, `cumsum` in an order that covers the length of
the axis is the left fold. -/
theorem cumsum_eq_leftFold [Add α] [Zero α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    cumsum x dim order = cumsum x dim := by
  rw [cumsum_eq_scan x dim order, ReduceOrder.scan_eq_leftFold hassoc hcomm _ x dim hcov,
    ← cumsum_eq_scan x dim .leftFold]

/-- Under associative and commutative multiplication, `cumprod` in an order that covers the
length of the axis is the left fold. -/
theorem cumprod_eq_leftFold [Mul α] [One α] {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x * y * z = x * (y * z)) (hcomm : ∀ x y : α, x * y = y * x)
    (x : Tensor α s) (dim : Fin s.rank) (hcov : order.Covers (s.extent dim)) :
    cumprod x dim order = cumprod x dim := by
  rw [cumprod_eq_scan x dim order, ReduceOrder.scan_eq_leftFold hassoc hcomm _ x dim hcov,
    ← cumprod_eq_scan x dim .leftFold]

/-- When `ReduceOrder.pick` is associative on every fiber, a running selection in an order that
covers the length of the axis is the left-fold selection. -/
theorem ReduceOrder.scanPick_eq_leftFold {order : ReduceOrder} {move : α → α → Bool}
    {dim : Fin s.rank}
    (hassoc : ∀ (value : Fin (s.extent dim) → α) a b c, ReduceOrder.pick move value
      (ReduceOrder.pick move value a b) c =
        ReduceOrder.pick move value a (ReduceOrder.pick move value b c))
    (x : Tensor α s) (hcov : order.Covers (s.extent dim)) :
    order.scanPick move x dim = ReduceOrder.leftFold.scanPick move x dim := by
  simp only [ReduceOrder.scanPick, fun (c : s.Coord) (value : Fin (s.extent dim) → α) =>
    ReduceOrder.fold_eq_leftFold (step := ReduceOrder.pick move value)
      (hcov.mono (Shape.Coord.get c dim).isLt) (hassoc value) (ReduceOrder.pick_comm move value)
      (n := (Shape.Coord.get c dim).val + 1)]

section Extrema

variable [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)]

/-- In every order, `cummax` is the running selection of its test in that order. -/
theorem cummax_eq_scanPick (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder) :
    cummax x dim order =
      order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (best > a))) x dim := by
  cases order
  · simp only [cummax, ReduceOrder.scanPick, ReduceOrder.fold_leftFold_pick]
  all_goals rfl

/-- In every order, `cummin` is the running selection of its test in that order. -/
theorem cummin_eq_scanPick (x : Tensor α s) (dim : Fin s.rank) (order : ReduceOrder) :
    cummin x dim order =
      order.scanPick (fun best a => !(a == a) || ((best == best) && !decide (a > best))) x dim := by
  cases order
  · simp only [cummin, ReduceOrder.scanPick, ReduceOrder.fold_leftFold_pick]
  all_goals rfl

/-- When the test of `cummax` moves from `p` to `q` exactly when `f p ≤ f q`, for a map `f` into a
linear order, running maxima in an order that covers the length of the axis are the left fold's,
indices included. -/
theorem cummax_eq_leftFold {γ : Type*} [LinearOrder γ] (f : α → γ)
    (hf : ∀ p q, (!(q == q) || ((p == p) && !decide (p > q))) = decide (f p ≤ f q))
    {order : ReduceOrder} (x : Tensor α s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) :
    cummax x dim order = cummax x dim := by
  rw [cummax_eq_scanPick x dim order, cummax_eq_scanPick x dim .leftFold,
    ReduceOrder.scanPick_eq_leftFold (fun v a b c => ReduceOrder.pick_assoc f hf v a b c) x hcov]

/-- When the test of `cummin` moves from `p` to `q` exactly when `f p ≤ f q`, for a map `f` into a
linear order, running minima in an order that covers the length of the axis are the left fold's,
indices included. -/
theorem cummin_eq_leftFold {γ : Type*} [LinearOrder γ] (f : α → γ)
    (hf : ∀ p q, (!(q == q) || ((p == p) && !decide (q > p))) = decide (f p ≤ f q))
    {order : ReduceOrder} (x : Tensor α s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) :
    cummin x dim order = cummin x dim := by
  rw [cummin_eq_scanPick x dim order, cummin_eq_scanPick x dim .leftFold,
    ReduceOrder.scanPick_eq_leftFold (fun v a b c => ReduceOrder.pick_assoc f hf v a b c) x hcov]

end Extrema

/-! ## Pools -/

section Pool

variable [Context α] {window : Shape.Window s.rank}
  {ceilMode : Bool}

omit [Storage α] in
/-- In every order, `windowSum` is the order's fold of the window from zero. -/
theorem windowSum_eq_fold {n : Nat} (read : Fin n → α) (order : ReduceOrder) :
    windowSum read order = order.fold n (· + ·) 0 read := by
  cases order
  · simp only [windowSum, ReduceOrder.fold_leftFold]
  all_goals rfl

/-- In every order, `poolSum` is the order's fold of the window from zero. -/
theorem poolSum_eq_fold (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (order : ReduceOrder) :
    poolSum x o order =
      order.fold _ (· + ·) 0 fun i => poolInput x o (Shape.Coord.unlinearize i) :=
  windowSum_eq_fold _ order

/-- In every order, an entry of a sum pool is the order's fold of its window from zero. -/
theorem pool_sum_apply_eq_fold (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (order : ReduceOrder) (o : (s.pool window ceilMode).Coord) :
    pool .sum x window ceilMode order o =
      order.fold _ (· + ·) 0 fun i => poolInput x o (Shape.Coord.unlinearize i) := by
  rw [← poolSum_eq_fold]
  exact Tensor.get_ofCoordFn _ o

/-- In every order, an entry of an average pool divides the order's fold of its window once by
the count of its cells. -/
theorem pool_avg_apply_eq_fold (countIncludePad : Bool) (x : Tensor α s)
    (window : Shape.Window s.rank) (ceilMode : Bool) (order : ReduceOrder)
    (o : (s.pool window ceilMode).Coord) :
    pool (.avg countIncludePad) x window ceilMode order o =
      Algebraic.divNat (order.fold _ (· + ·) 0 fun i => poolInput x o (Shape.Coord.unlinearize i))
        (poolCount countIncludePad o) := by
  rw [← poolSum_eq_fold]
  exact Tensor.get_ofCoordFn _ o

/-- Under associative and commutative addition, `pool` in an order that covers the window is the
left fold. -/
theorem pool_eq_leftFold {order : ReduceOrder}
    (hassoc : ∀ x y z : α, x + y + z = x + (y + z)) (hcomm : ∀ x y : α, x + y = y + x)
    (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank) (ceilMode : Bool)
    (hcov : order.Covers (Shape.size (s.poolWindow window))) :
    pool op x window ceilMode order = pool op x window ceilMode := by
  cases op <;>
    simp only [pool, poolSum_eq_fold, ReduceOrder.fold_eq_leftFold hcov hassoc hcomm]

/-- `pool` in any order is `pool` in the order `ofTree` of the order's tree over the window
(`ReduceOrder.fold_ofTree_tree`). -/
theorem pool_ofTree_tree (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (order : ReduceOrder) :
    pool op x window ceilMode
        (.ofTree ((order.tree (Shape.size (s.poolWindow window))).map (Option.map Fin.val))) =
      pool op x window ceilMode order := by
  cases op <;> simp only [pool, poolSum_eq_fold, ReduceOrder.fold_ofTree_tree]

/-- In every order, an entry of an adaptive sum pool is the order's fold of its bin from zero. -/
theorem adaptivePool_sum_apply_eq_fold (x : Tensor α s) {outputSize : Fin s.rank → Nat}
    (order : ReduceOrder) (o : (s.adaptivePool outputSize).Coord) :
    adaptivePool .sum x outputSize order o =
      order.fold _ (· + ·) 0 fun i => adaptivePoolInput x o (Shape.Coord.unlinearize i) := by
  rw [← windowSum_eq_fold]
  exact Tensor.get_ofCoordFn _ o

/-- In every order, an entry of an adaptive average pool divides the order's fold of its bin once
by its number of cells. -/
theorem adaptivePool_avg_apply_eq_fold (countIncludePad : Bool) (x : Tensor α s)
    {outputSize : Fin s.rank → Nat} (order : ReduceOrder)
    (o : (s.adaptivePool outputSize).Coord) :
    adaptivePool (.avg countIncludePad) x outputSize order o =
      Algebraic.divNat
        (order.fold _ (· + ·) 0 fun i => adaptivePoolInput x o (Shape.Coord.unlinearize i))
        (Shape.size (adaptivePoolBin o)) := by
  rw [← windowSum_eq_fold]
  exact Tensor.get_ofCoordFn _ o

end Pool

end

/-! ## Over the reals -/

section Real

variable {s : Shape} {order : ReduceOrder}

/-- Over `ℝ`, a sum in an order that covers the fiber is the left fold. -/
theorem reduce_sum_eq_leftFold_real (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .sum x dims keepdim (order := order) = reduce .sum x dims keepdim :=
  reduce_eq_leftFold (α := ℝ) .sum (fun a b c => add_assoc a b c) (fun a b => add_comm a b)
    x dims keepdim _ hcov

/-- Over `ℝ`, a product in an order that covers the fiber is the left fold. -/
theorem reduce_prod_eq_leftFold_real (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .prod x dims keepdim (order := order) = reduce .prod x dims keepdim :=
  reduce_eq_leftFold (α := ℝ) .prod (fun a b c => mul_assoc a b c) (fun a b => mul_comm a b)
    x dims keepdim _ hcov

/-- Over `ℝ`, a maximum in an order that covers the fiber is the left fold. -/
theorem reduce_max_eq_leftFold_real (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : ∀ d ∈ dims, 0 < s.extent d) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .max x dims keepdim (fun _ => h) order = reduce .max x dims keepdim (fun _ => h) :=
  reduce_eq_leftFold (α := ℝ) .max
    (fun a b c => by
      change Context.maximum (Context.maximum a b) c = Context.maximum a (Context.maximum b c)
      simp only [Context.maximum_real, max_assoc])
    (fun a b => by
      change Context.maximum a b = Context.maximum b a
      simp only [Context.maximum_real, max_comm])
    x dims keepdim _ hcov

/-- Over `ℝ`, a minimum in an order that covers the fiber is the left fold. -/
theorem reduce_min_eq_leftFold_real (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (h : ∀ d ∈ dims, 0 < s.extent d) (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    reduce .min x dims keepdim (fun _ => h) order = reduce .min x dims keepdim (fun _ => h) :=
  reduce_eq_leftFold (α := ℝ) .min
    (fun a b c => by
      change Context.minimum (Context.minimum a b) c = Context.minimum a (Context.minimum b c)
      simp only [Context.minimum_real, min_assoc])
    (fun a b => by
      change Context.minimum a b = Context.minimum b a
      simp only [Context.minimum_real, min_comm])
    x dims keepdim _ hcov

/-- Over `ℝ`, a mean in an order that covers the fiber is the left fold. -/
theorem mean_eq_leftFold_real (x : Tensor ℝ s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (hcov : order.Covers (Shape.size (s.selectAxes dims))) :
    mean x dims keepdim order = mean x dims keepdim :=
  mean_eq_leftFold (fun a b c => add_assoc a b c) (fun a b => add_comm a b) x dims keepdim hcov

/-- Over `ℝ`, a pool in an order that covers the window is the left fold. -/
theorem pool_eq_leftFold_real (op : PoolOp) (x : Tensor ℝ s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (hcov : order.Covers (Shape.size (s.poolWindow window))) :
    pool op x window ceilMode order = pool op x window ceilMode :=
  pool_eq_leftFold (fun a b c => add_assoc a b c) (fun a b => add_comm a b) op x window ceilMode
    hcov

/-- Over `ℝ`, a cumulative sum in an order that covers the length of the axis is the left fold. -/
theorem cumsum_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) : cumsum x dim order = cumsum x dim :=
  cumsum_eq_leftFold add_assoc add_comm x dim hcov

/-- Over `ℝ`, a cumulative product in an order that covers the length of the axis is the left
fold. -/
theorem cumprod_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) : cumprod x dim order = cumprod x dim :=
  cumprod_eq_leftFold mul_assoc mul_comm x dim hcov

/-- Over `ℝ`, running maxima in an order that covers the length of the axis are the left fold's,
indices included. -/
theorem cummax_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) : cummax x dim order = cummax x dim :=
  cummax_eq_leftFold id (fun _ _ => Bool.eq_iff_iff.2 (by simp [not_lt])) x dim hcov

/-- Over `ℝ`, running minima in an order that covers the length of the axis are the left fold's,
indices included. -/
theorem cummin_eq_leftFold_real (x : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) : cummin x dim order = cummin x dim :=
  cummin_eq_leftFold OrderDual.toDual (fun _ _ => Bool.eq_iff_iff.2 (by simp [not_lt])) x dim
    hcov

/-- Over `ℝ`, the pullback of running maxima in an order that covers the length of the axis is the
left fold's. -/
theorem cummaxBackward_eq_leftFold_real (x g : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) :
    cummaxBackward x g dim order = cummaxBackward x g dim := by
  simp only [cummaxBackward, cummax_eq_leftFold_real x dim hcov]

/-- Over `ℝ`, the pullback of running minima in an order that covers the length of the axis is the
left fold's. -/
theorem cumminBackward_eq_leftFold_real (x g : Tensor ℝ s) (dim : Fin s.rank)
    (hcov : order.Covers (s.extent dim)) :
    cumminBackward x g dim order = cumminBackward x g dim := by
  simp only [cumminBackward, cummin_eq_leftFold_real x dim hcov]

end Real

end TorchLean.Tensor

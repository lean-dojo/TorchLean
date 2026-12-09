/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.List
public import TorchLean.Verify.Floats.IEEE754.Order
public import TorchLean.Verify.RuntimeApprox.Roundoff
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Convolution
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Ordering
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Reduction
public import TorchLean.Verify.Floats.Rounded
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff
public import FloatLib.Numerics.Reduction.Error
public import FloatLib.Numerics.MixedError.Basic
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

import TorchLean.Tensor.Reduce.TreeError

/-!
# Reductions in an order for `roundoff`

An operator in an order other than the left fold (`Tensor.ReduceOrder`) computes each output entry
as `order.fold n step start value`, the order's tree over the entries. The program rewrites of
`orderedReads` read an entry of an operator in its order as that fold:
`Tensor.reduce_sum_apply_eq_fold` and its companions for products, maxima and minima,
`Tensor.contract_apply_eq_fold`, `Tensor.matmul_apply_eq_fold` for two matrices,
`Tensor.cumprod_apply_eq_fold`, `Tensor.pool_sum_apply_eq_fold`, `Tensor.pool_avg_apply_eq_fold`,
their adaptive companions `Tensor.adaptivePool_sum_apply_eq_fold` and
`Tensor.adaptivePool_avg_apply_eq_fold`, and `matmulCommonBatch_apply_eq_fold` at every batch,
through `matmul_apply_eq_fold` and the fold lemmas `ReduceOrder.fold_cast`,
`ReduceOrder.fold_size_singleton` and `ReduceOrder.fold_unlinearize_congr`. A cumulative sum reads
its scan through its definition. A value of a running maximum or minimum in an order is the input
at the index the order selects (`Tensor.cummax_fst_apply`, `Tensor.cummin_fst_apply`, at every
order), so it carries the input's error there and adds none.

These reads hold in every order, the left fold included, so they are program rewrites one priority
below the default rather than registered rules: a registered equality on a coordinate rewrites the
program at the default priority, and at equal priority the rewrite with a variable order would come
first. This module imports the modules that register the left-fold reads of the same operators
(`Tensor.reduce_sum_apply` and its companions, `Tensor.contract_apply`, `Tensor.matmul_apply`,
`Tensor.matmulCommonBatch_apply`, `Tensor.cumprod_apply`, `Tensor.pool_sum_apply`,
`Tensor.pool_avg_apply`, `Tensor.adaptivePool_sum_apply`, `Tensor.adaptivePool_avg_apply`), so that
wherever these reads apply, an entry in the left fold is read as the operator's own loop and an
entry in another order, which those do not match, as its fold.
An entry of a sum is read by the laws of its sum before any program rewrite, and a sum whose laws
do not apply is unfolded, so `orderedReads` also gives the sums of `Tensor.reduce` a law for each
order but the left fold, `Tensor.reduce_sum_apply_eq_fold` at that constructor of `ReduceOrder`:
`Tensor.reduce_sum_pairwise_apply` at `pairwise`, `Tensor.reduce_sum_split_apply` at `split` and
so on. The command `reduce_sum_order_laws` states them from the constructors and
`reduce_sum_order_laws%` lists them for the sum, so an order added to `ReduceOrder` has its law.
Without them, an entry of a sum over the last axis of a matrix in `pairwise`, read at a coordinate
pair, as in the statistics of `Tensor.rmsNorm` and `Tensor.layerNorm`, unfolds to a tree that no
rule reads.

A map that commutes with the step on the values a fold combines commutes with the fold:
`ReduceOrder.map_fold_of_forall` when a property of the entries that the step keeps gives the
commutation, `ReduceOrder.map_fold_of_operands` when a property of the result of the mapped step
passes to its operands. With an associative and commutative mapped step, the image of a fold in an
order that covers its entries is the image of the left fold (`ReduceOrder.map_fold_eq_leftFold`).

The rules bound a sum in every format of the configured binary family on an IEEE descriptor, with
the depth `d` of the order's tree at `n` entries in place of the `n` steps of the left fold: a
finite fold is within `((1 + u) ^ d - 1) · (|start| + ∑ |value i|)` of the exact left fold of the
entries' values from the start's value, stated absolutely and as a mixed error.

- `abs_pairwise_sum_sub_le`, `mixedError_pairwise_sum`: `pairwise`, at depth `⌈log₂ (n + 1)⌉`
  (`TorchLean.IEEE754.abs_fold_pairwise_sub_le`).
- `abs_ordered_sum_sub_le`, `mixedError_ordered_sum`: every order under the premise that it
  covers the `n` entries, `order.isCover n = true` (`ReduceOrder.covers_of_isCover`), at the depth
  of its tree (`TorchLean.IEEE754.abs_fold_add_sub_le`).

The rules are tried in this order, so `pairwise` keeps its logarithmic depth. Every rule of this
module states coverage as `order.isCover n = true`, which `rfl` proves at `pairwise` and `blocked w`
at every count and width, so the roundoff discharger closes it there; at a given tree it is decided
when the tree and the count are known, and is otherwise a premise of the bound. The left fold never
reaches the rules: its entries are read as the operators' own loops.

A sum of rounded reals (`Rounded`) in an order is the order's fold of the values with each addition
rounded to the format, and a rounding moves a real `t` by at most `u · |t| + η`, the underflow term
`η` included, since `Rounded` keeps no representability invariant. `abs_fold_round_add_sub_sum_le`
bounds such a fold of reals in every order that covers its `n` entries by
`((1 + u) ^ d - 1) · (|start| + ∑ |value i|) + n · (1 + u) ^ d · η`, from FloatLib's
`ReductionTree.abs_eval_sub_exact_le_mixedBudget` and `mixedBudget_le_depth`, and
`abs_rounded_ordered_sum_sub_le` states it for rounded reals at every format, with its `pairwise`
case `abs_rounded_pairwise_sum_sub_le` tried first, at depth `⌈log₂ (n + 1)⌉`.

A maximum or minimum has no start value: in an order it folds `Option.merge` of the step from `none`
over the entries (`Tensor.reduce_max_apply_eq_fold`). The IEEE maximum and minimum of finite values
decode to the real `max` and `min`, which are associative and commutative, so on finite entries a
maximum or minimum in an order that covers them has the real value of the loop from the first entry
through the others, the left fold of `Tensor.reduce` (`ReduceOrder.map_fold_merge_eq_leftFold`;
`toReal_ordered_maximum`, `toReal_ordered_minimum`). The stored values can differ, in the sign of a
zero. The rules rewrite such a fold to that loop, whose analysis applies. A rounded real is never a
NaN, so the maximum and minimum of rounded reals in an order have the value of that loop at every
entry (`val_rounded_ordered_maximum`, `val_rounded_ordered_minimum`), and the largest magnitude
`Tensor.maxAbs` of rounded reals is the left fold of the real `max` of their absolute values
(`val_maxAbs_rounded`, an instance of `obs_maxAbs`). The tie test of an entry against a maximum or
minimum fold of rounded reals, which the backward and jvp of `reduce` and the backward of `scatter`
take, is `<` tests of the entry against the folded entries in their linear order, since an entry
below none of them equals one that is not below it (`isExtremumTie_foldl_maximum_nf` and its minimum
and scatter forms, from `ExtremumOrder.isExtremumTie_foldl_maximum` of `Rules.Reduction`), program
rewrites of `roundedTieReads`. An equality test would reach the index analysis as one of the reals.

The import of a native binary32 sum in an order is the binary32 sum of the imports in that order
when that sum is finite (`toReal_ofFloat32_fold_add`), since a finite configured sum has finite
operands; the sum rules then bound it.

A product in an order that covers its `n` entries rounds `n` times, as the left fold does, so its
relative error is the left fold's `(1 + u) ^ n - 1` in every order; only the absolute error from
underflow depends on the tree. `productBudget` gives the budget of one rounded product from those
of its operands, and `mixedError_ordered_prod` folds it over the order's tree: a finite product is
the left fold of the values with relative error `(1 + u) ^ n - 1` (`productBudget_relative`,
`ReduceOrder.nodeCount_tree`) and the absolute error of that fold, with `abs_ordered_prod_sub_le`
as an absolute bound. It is `mixedError_fold_mul`, which folds the budget over the tree of every
carrier whose products have the mixed error of one rounding wherever a property of the result, here
finiteness, holds; rounded reals have it everywhere, and `abs_rounded_ordered_prod_sub_le` is their
bound. The import of a native binary32 product in an order is the binary32 product of the imports
(`toReal_ofFloat32_fold_mul`).
-/

public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Tensor

namespace ReduceOrder

/-- A fold over `a` entries is the fold over `b = a` entries of the entries cast back. -/
theorem fold_cast {β : Type*} (order : ReduceOrder) {a b : Nat} (h : a = b) (step : β → β → β)
    (start : β) (value : Fin a → β) :
    order.fold a step start value = order.fold b step start fun i => value (Fin.cast h.symm i) := by
  subst h
  rfl

/-- A fold over the indices of a vector is the fold over its coordinates. -/
theorem fold_size_singleton {β : Type*} (order : ReduceOrder) (n : Nat) (step : β → β → β)
    (start : β) (value : Fin n → β) :
    order.fold n step start value =
      order.fold (Shape.size [n]) step start
        fun i => value (Shape.Coord.unlinearize i : Shape.Coord [n]).1 := by
  have size : n = Shape.size [n] := by simp [Shape.size]
  rw [fold_cast order size]
  congr 1
  funext i
  congr 1
  apply Fin.ext
  simp [Shape.Coord.unlinearize_eq_unlinearizeFast, Shape.Coord.unlinearizeFast]
  rfl

/-- Folds over the coordinates of equal shapes agree when the entries agree at coordinates with
equal indices. -/
theorem fold_unlinearize_congr {β : Type*} (order : ReduceOrder) {t u : Shape} (h : t = u)
    (step : β → β → β) (start : β) (f : t.Coord → β) (g : u.Coord → β)
    (hfg : ∀ (c : t.Coord) (c' : u.Coord),
      (∀ k, Shape.Coord.index c k = Shape.Coord.index c' k) → f c = g c') :
    order.fold (Shape.size t) step start (fun i => f (Shape.Coord.unlinearize i)) =
      order.fold (Shape.size u) step start (fun i => g (Shape.Coord.unlinearize i)) := by
  subst h
  rw [funext fun c => hfg c c fun _ => rfl]

/-- A map `f` that takes `step` to `step'` on values where `p` holds, a property that `step` keeps,
takes a fold of such values to the fold of their images, and `p` holds of the fold. -/
theorem map_fold_of_forall {β γ : Type*} {p : β → Prop} (order : ReduceOrder) (n : Nat)
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ} (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y)) (start : β)
    (value : Fin n → β) (hstart : p start) (hvalue : ∀ i, p (value i)) :
    p (order.fold n step start value) ∧
      f (order.fold n step start value) = order.fold n step' (f start) fun i => f (value i) := by
  have key : ∀ t : ReductionTree (Option (Fin n)),
      p (t.eval step (·.elim start value)) ∧ f (t.eval step (·.elim start value)) =
        t.eval step' (·.elim (f start) fun i => f (value i)) := by
    intro t
    induction t with
    | leaf o =>
      cases o with
      | none => exact ⟨hstart, rfl⟩
      | some i => exact ⟨hvalue i, rfl⟩
    | node a b ha hb =>
      refine ⟨hp _ _ ha.1 hb.1, ?_⟩
      simp only [ReductionTree.eval]
      rw [hstep _ _ ha.1 hb.1, ha.2, hb.2]
  exact key _

/-- A map `f` that takes `step` to `step'` on values whose images satisfy `p`, where `p` of a result
of `step'` gives `p` of both operands, takes a fold to the fold of the images when `p` holds of
that fold. -/
theorem map_fold_of_operands {β γ : Type*} {p : γ → Prop} (order : ReduceOrder) (n : Nat)
    (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hstep : ∀ x y, p (f x) → p (f y) → f (step x y) = step' (f x) (f y))
    (hoperands : ∀ x y, p (step' x y) → p x ∧ p y) (start : β) (value : Fin n → β)
    (h : p (order.fold n step' (f start) fun i => f (value i))) :
    f (order.fold n step start value) = order.fold n step' (f start) fun i => f (value i) := by
  have key : ∀ t : ReductionTree (Option (Fin n)),
      p (t.eval step' (·.elim (f start) fun i => f (value i))) →
        f (t.eval step (·.elim start value)) =
          t.eval step' (·.elim (f start) fun i => f (value i)) := by
    intro t
    induction t with
    | leaf o => intro _; cases o <;> rfl
    | node a b ha hb =>
      intro h
      simp only [ReductionTree.eval] at h ⊢
      obtain ⟨hpa, hpb⟩ := hoperands _ _ h
      rw [hstep _ _ (by rw [ha hpa]; exact hpa) (by rw [hb hpb]; exact hpb), ha hpa, hb hpb]
  exact key _ h

/-- Under the premises of `map_fold_of_forall`, with `step'` associative and commutative, the image
of a fold in an order that covers its entries is the image of the left fold. -/
theorem map_fold_eq_leftFold {β γ : Type*} {p : β → Prop} {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y))
    (hassoc : ∀ x y z, step' (step' x y) z = step' x (step' y z))
    (hcomm : ∀ x y, step' x y = step' y x) (start : β) (value : Fin n → β) (hstart : p start)
    (hvalue : ∀ i, p (value i)) :
    f (order.fold n step start value) =
      f ((List.finRange n).foldl (fun acc i => step acc (value i)) start) := by
  rw [← fold_leftFold, (map_fold_of_forall order n f hp hstep start value hstart hvalue).2,
    (map_fold_of_forall leftFold n f hp hstep start value hstart hvalue).2]
  exact fold_eq_leftFold hcov hassoc hcomm _ _

/-- Under the premises of `map_fold_eq_leftFold`, the image of the fold of `Option.merge step`
from `none` over `n > 0` entries, in an order that covers them, is the image of the loop from entry
`0` through the others in index order. -/
theorem map_fold_merge_eq_leftFold {β γ : Type*} {p : β → Prop} {order : ReduceOrder} {n : Nat}
    (hcov : order.Covers n) (f : β → γ) {step : β → β → β} {step' : γ → γ → γ}
    (hp : ∀ x y, p x → p y → p (step x y))
    (hstep : ∀ x y, p x → p y → f (step x y) = step' (f x) (f y))
    (hassoc : ∀ x y z, step' (step' x y) z = step' x (step' y z))
    (hcomm : ∀ x y, step' x y = step' y x) (hn : 0 < n) (value : Fin n → β)
    (hvalue : ∀ i, p (value i)) :
    f ((order.fold n (Option.merge step) none fun i => some (value i)).getD (value ⟨0, hn⟩)) =
      f ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) => step acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) := by
  have : Std.Associative step' := ⟨hassoc⟩
  have : Std.Commutative step' := ⟨hcomm⟩
  have h := map_fold_eq_leftFold (p := fun o => ∀ v ∈ o, p v) hcov (Option.map f)
    (step := Option.merge step) (step' := Option.merge step')
    (fun x y hx hy => by
      cases x with
      | none => simpa using hy
      | some a =>
        cases y with
        | none => simpa using hx
        | some b => simpa using hp a b (hx a rfl) (hy b rfl))
    (fun x y hx hy => by
      cases x <;> cases y
      · rfl
      · rfl
      · rfl
      · exact congrArg some (hstep _ _ (hx _ rfl) (hy _ rfl)))
    (Std.Associative.assoc (op := Option.merge step'))
    (Std.Commutative.comm (op := Option.merge step')) none (fun i => some (value i)) (by simp)
    (fun i v hv => by
      rw [Option.mem_def, Option.some_inj] at hv
      exact hv ▸ hvalue i)
  rw [← fold_leftFold, fold_leftFold_merge hn, Option.map_some] at h
  obtain ⟨a, ha, hfa⟩ := Option.map_eq_some_iff.1 h
  rw [ha, Option.getD_some, hfa]

/-- The tree of an order that covers `n` entries has `n` nodes, one per entry after the start. -/
theorem nodeCount_tree {order : ReduceOrder} {n : Nat} (hcov : order.Covers n) :
    (order.tree n).nodeCount = n := by
  have h := List.Perm.length_eq hcov
  rw [ReductionTree.length_leaves] at h
  simpa using h

end ReduceOrder

variable {α : Type} [Storage α] {s : Shape}

/-- In every order, an entry of a matrix product is the order's fold, from zero, of
`A i k * B k j`. -/
theorem matmul_apply_eq_fold [Add α] [Mul α] [Zero α] {m n p : Nat} (order : ReduceOrder)
    (A : Tensor α [m, n]) (B : Tensor α [n, p]) (c : Shape.Coord [m, p]) :
    (matmul A B order) c =
      order.fold n (· + ·) 0 fun k => A (c.1, k, PUnit.unit) * B (k, c.2.1, PUnit.unit) := by
  rw [matmul_eq_contract, contract_eq_fold, Tensor.get_ofCoordFn]
  generalize hc' : Shape.Coord.reindexEq _ c = c'
  have hc : ∀ k, Shape.Coord.index c' k = Shape.Coord.index c k := fun k => by
    rw [← hc']
    exact Shape.Coord.index_reindexEq _ c k
  refine ((ReduceOrder.fold_size_singleton order n _ 0 _).trans
    (ReduceOrder.fold_unlinearize_congr order rfl _ 0
      (fun (r : Shape.Coord [n]) => A (c.1, r.1, PUnit.unit) * B (r.1, c.2.1, PUnit.unit))
      (fun r => A (Shape.contractLeft [m, n] [n, p] _ _ c' r) *
        B ((Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r)) ?_)).symm
  intro r r' hrr
  have hA : ((c.1, r.1, PUnit.unit) : Shape.Coord [m, n]) =
      Shape.contractLeft [m, n] [n, p] _ _ c' r' := by
    refine Shape.Coord.ext_index (s := [m, n]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact (hc 0).symm
    | 1, _ => exact hrr 0
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  have hB : ((r.1, c.2.1, PUnit.unit) : Shape.Coord [n, p]) =
      (Shape.ContractValid.matmul (m := m) (n := n) (p := p)).contractRight c' r' := by
    refine Shape.Coord.ext_index (s := [n, p]) ?_
    intro k hk
    match k, hk with
    | 0, _ => exact hrr 0
    | 1, _ => exact (hc 1).symm
    | k + 2, hk =>
      exact absurd hk (by
        simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
        omega)
  show A _ * B _ = A _ * B _
  rw [hA, hB]

/-- In every order, an entry of a batched matrix product, at batch coordinate `b` and matrix
coordinate `(i, j)`, is the order's fold, from zero, of `left b i k * right b k j`. -/
theorem matmulCommonBatch_apply_eq_fold [Add α] [Mul α] [Zero α] {batch : Shape} {m n p : Nat}
    (order : ReduceOrder) (left : Tensor α (batch ++ [m, n])) (right : Tensor α (batch ++ [n, p]))
    (coordinate : (batch ++ [m, p]).Coord) :
    (matmulCommonBatch left right order) coordinate =
      let split := Shape.Coord.appendEquiv batch [m, p] coordinate
      order.fold n (· + ·) 0 fun k =>
        left ((Shape.Coord.appendEquiv batch [m, n]).symm (split.1, split.2.1, k, PUnit.unit)) *
          right ((Shape.Coord.appendEquiv batch [n, p]).symm
            (split.1, k, split.2.2.1, PUnit.unit)) := by
  induction batch with
  | scalar =>
      change (matmul (s := [m, n]) (t := [n, p]) left right order) coordinate = _
      rw [matmul_apply_eq_fold]
      rfl
  | dim count batch ih =>
      change (Tensor.stackLeading fun outer =>
        matmulCommonBatch (Tensor.unstack left outer)
          (Tensor.unstack right outer) order) coordinate = _
      rw [Tensor.stackLeading_apply, ih]
      simp only [Tensor.unstack_apply]
      rfl

end TorchLean.Tensor

meta section

namespace TorchLean.Roundoff

open Lean Meta

/-- The constructors of `Tensor.ReduceOrder` other than `leftFold`, the orders whose sums of
`Tensor.reduce` `orderedReads` reads by a law. -/
private def foldOrders : MetaM (List Name) :=
  return (← getConstInfoInduct ``Tensor.ReduceOrder).ctors.filter
    (· != ``Tensor.ReduceOrder.leftFold)

/-- The law that reads a sum of `Tensor.reduce` in the order of the constructor `order`:
`Tensor.reduce_sum_pairwise_apply` for `pairwise`. -/
private def foldOrderLaw (order : Name) : Name :=
  (``Tensor.reduce_sum_apply_eq_fold).getPrefix ++
    .mkSimple s!"reduce_sum_{order.getString!}_apply"

/-- State and prove `foldOrderLaw order`, `Tensor.reduce_sum_apply_eq_fold` at the constructor
`order` of `Tensor.ReduceOrder`, whose fields it takes in the place of the order, declared at the
syntax being elaborated. -/
private def addFoldOrderLaw (order : Name) : MetaM Unit := do
  let info ← getConstInfo ``Tensor.reduce_sum_apply_eq_fold
  let law := foldOrderLaw order
  let (statement, proof, fields) ← forallTelescope info.type fun xs _ => do
    let some i ← xs.findIdxM? fun x => return (← inferType x).isConstOf ``Tensor.ReduceOrder
      | throwError "`Tensor.reduce_sum_apply_eq_fold` takes no order"
    forallTelescope (← getConstInfoCtor order).type fun fields _ => do
      let proof := mkAppN (.const info.name (info.levelParams.map mkLevelParam))
        (xs.set! i (mkAppN (.const order []) fields))
      let binders := xs.extract 0 i ++ fields ++ xs.extract (i + 1)
      return (← mkForallFVars binders (← inferType proof), ← mkLambdaFVars binders proof,
        ← fields.mapM fun field => field.fvarId!.getUserName)
  addDecl <| .thmDecl ⟨⟨law, info.levelParams, statement⟩, proof, [law]⟩
  let applied := " ".intercalate (order.getString! :: fields.toList.map toString)
  addDocStringCore law s!"`reduce_sum_apply_eq_fold` in `{applied}`."
  Elab.addDeclarationRangesFromSyntax law (← getRef)

end TorchLean.Roundoff

end

open Lean Elab Command in
/-- `reduce_sum_order_laws` states the law `foldOrderLaw` of each order but the left fold. -/
local elab "reduce_sum_order_laws" : command => liftTermElabM do
  for order in ← TorchLean.Roundoff.foldOrders do TorchLean.Roundoff.addFoldOrderLaw order

open Lean Elab Term in
/-- `reduce_sum_order_laws%` is the laws that `reduce_sum_order_laws` states, in the order of the
constructors, each read from its left side to its right. -/
local elab "reduce_sum_order_laws%" : term =>
  return toExpr ((← TorchLean.Roundoff.foldOrders).toArray.map fun order =>
    (TorchLean.Roundoff.foldOrderLaw order, false))

reduce_sum_order_laws

namespace TorchLean.Roundoff

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange FloatLib.Numerics
open ExecFloat.Binary (toReal isFinite ofFloat32)
open Tensor (ReduceOrder)

set_option hygiene false in
/-- The tie test of `a` against an entry of `scatter (.reduce extremum includeSelf)` over the
rounded reals `g i` with `p i` of the list `l` and the base `b`, as `Tensor.scatter_apply` gives
the entry, read through the tests `beatsBase` and `beatsEntry` that `b` and `g i` beat `a` and the
tests `tiesBase` and `tiesEntry` that `a` beats them: `a` ties where none of them beats it and it
does not beat one of them. -/
local macro "scatter_tie% " extremum:term:max l:term:max beatsBase:term:max
    beatsEntry:term:max tiesBase:term:max tiesEntry:term:max : term =>
  `(isExtremumTie a (if (ScatterOp.reduce $extremum includeSelf).includesSelf = true then
        ($l).foldl (fun acc i =>
          if p i then ScatterOp.Scalar.combine (op := .reduce $extremum includeSelf) acc (g i)
          else acc) b
      else
        ($l).foldl (fun acc i =>
          if p i ∧ ($l).find? (fun j => decide (p j)) ≠ some i then
            ScatterOp.Scalar.combine (op := .reduce $extremum includeSelf) acc (g i) else acc)
          (($l).foldl (fun acc i =>
            if ($l).find? (fun j => decide (p j)) = some i then
              ScatterOp.Scalar.start (op := .reduce $extremum includeSelf) (g i) else acc) b)) =
      if (includeSelf || !(($l).any fun i => decide (p i))) then
        ((!decide $beatsBase && ($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          (!decide $tiesBase || ($l).any fun i => decide (p i) && !decide $tiesEntry))
      else
        ((($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          ($l).any fun i => decide (p i) && !decide $tiesEntry))

/-- A mixed budget of absolute allowance `η` is at most the relative budget of the depth and
`η` once per addition, grown by the depth. This is `TorchLean.ReductionTree.mixedBudget_le_depth`
(`Tensor/Reduce/TreeError.lean`), under the name the roundoff rules use. -/
theorem mixedBudget_le_depth {α : Type*} (value : α → ℝ) {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (t : ReductionTree α) :
    t.mixedBudget value u η ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs value + t.nodeCount * (1 + u) ^ t.depth * η :=
  TorchLean.ReductionTree.mixedBudget_le_depth value hu hη t

/-- A sum in an order that covers its `n` terms, with each addition rounded by `fl` of mixed error
`u * |t| + η`, is within `((1 + u) ^ d - 1) * (|start| + ∑ |value i|) + n * (1 + u) ^ d * η` of
the exact sum, `d` the depth of the order's tree. -/
theorem abs_fold_round_add_sub_sum_le {fl : ℝ → ℝ} {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfl : ∀ t, |fl t - t| ≤ u * |t| + η) {order : ReduceOrder} {n : ℕ}
    (hcov : order.Covers n) (start : ℝ) (value : Fin n → ℝ) :
    |order.fold n (fun s t => fl (s + t)) start value - (start + ∑ i, value i)| ≤
      ((1 + u) ^ (order.tree n).depth - 1) * (|start| + ∑ i, |value i|) +
        n * (1 + u) ^ (order.tree n).depth * η := by
  have hsum : ∀ g : ℝ → ℝ, ((order.tree n).eval (· + ·) fun o => g (o.elim start value)) =
      g start + ∑ i, g (value i) := by
    intro g
    rw [ReductionTree.eval_add_eq_sum, (List.Perm.map _ hcov).sum_eq, Fin.sum_univ_def]
    simp [Function.comp_def]
  have hlocal := (order.tree n).abs_eval_sub_exact_le_mixedBudget (fun s t => fl (s + t))
    (·.elim start value) id u η hu (ReductionTree.AllNodes.of_forall _ _ _ fun x y => by
      have := mul_le_mul_of_nonneg_left (abs_add_le x y) hu
      simp only [id]
      linarith [hfl (x + y)])
  have hbudget := mixedBudget_le_depth (fun o => o.elim start value) hu hη (order.tree n)
  rw [ReductionTree.sumAbs, hsum fun v => |v|, ReduceOrder.nodeCount_tree hcov] at hbudget
  rw [show (order.tree n).eval (· + ·) (id ∘ (·.elim start value)) = start + ∑ i, value i from
    hsum id] at hlocal
  exact hlocal.trans hbudget

section Sums

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
  [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A finite sum in an order that covers its `n` entries is within `((1 + u) ^ d - 1)` times the
absolute sum of the left fold of the values, `d` the depth of the order's tree. -/
theorem abs_ordered_sum_sub_le {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (order.fold n (· + ·) start value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
  exact IEEE754.abs_fold_add_sub_le (ReduceOrder.covers_of_isCover hcov) start value hresult
    hformat

/-- A finite pairwise sum of `n` entries is within `((1 + u) ^ ⌈log₂ (n + 1)⌉ - 1)` times the
absolute sum of the left fold of the values. -/
theorem abs_pairwise_sum_sub_le (n : Nat) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (ReduceOrder.pairwise.fold n (· + ·) start value) -
        (List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 (n + 1) - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|) := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum]
  exact IEEE754.abs_fold_pairwise_sub_le n start value hresult hformat

/-- `abs_ordered_sum_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_ordered_sum {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (order.fold n (· + ·) start value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)) 0
      (((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_ordered_sum_sub_le hcov start value hresult hformat)

/-- `abs_pairwise_sum_sub_le` as a mixed error with no input perturbation. -/
theorem mixedError_pairwise_sum (n : Nat) (start : Value) (value : Fin n → Value)
    (hresult : isFinite (ReduceOrder.pairwise.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (ReduceOrder.pairwise.fold n (· + ·) start value))
      ((List.finRange n).foldl (fun total i => total + toReal (value i)) (toReal start)) 0
      (((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 (n + 1) - 1) *
        (|toReal start| + ∑ i, |toReal (value i)|)) :=
  MixedError.of_abs_sub_le (abs_pairwise_sum_sub_le n start value hresult hformat)

attribute [roundoff_rule] abs_pairwise_sum_sub_le abs_ordered_sum_sub_le mixedError_pairwise_sum
  mixedError_ordered_sum

end Sums

/-- The budget of a rounded product from those of its operands `x` and `y`, each the absolute
value of an exact operand, a relative error and an absolute error: the mixed error of the exact
product (`MixedError.mul`) after one rounding of relative error `u` and absolute error `η`
(`MixedError.trans`). -/
def productBudget (u η : ℝ) (x y : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (x.1 * y.1, (1 + u) * (x.2.1 + y.2.1 + x.2.1 * y.2.1) + u,
    (1 + u) * ((1 + y.2.1) * x.2.2 * y.1 + (1 + x.2.1) * y.2.2 * x.1 + x.2.2 * y.2.2) + η)

/-- Over a tree whose leaves have no relative error, the relative error of `productBudget` is
`(1 + u) ^ k - 1`, `k` the tree's nodes. -/
theorem productBudget_relative (u η : ℝ) {ι : Type} (t : ReductionTree ι)
    (leaf : ι → ℝ × ℝ × ℝ) (hleaf : ∀ i, (leaf i).2.1 = 0) :
    (t.eval (productBudget u η) leaf).2.1 = (1 + u) ^ t.nodeCount - 1 := by
  induction t with
  | leaf i => simp [ReductionTree.eval, ReductionTree.nodeCount, hleaf]
  | node a b ha hb =>
    simp only [ReductionTree.eval, ReductionTree.nodeCount, productBudget, ha, hb]
    ring

/-- Over a tree whose steps each keep a property `ok` of their result for their operands and have
the mixed error of one rounding, `u` and `η`, at the real product of their operands' observations,
a tree whose value has `ok` has the mixed error that `productBudget` accumulates over it from leaves
with no error, at the real product over its leaves, whose magnitude is the budget's first part. -/
theorem mixedError_eval_mul {β ι : Type*} [Mul β] (obs : β → ℝ) (ok : β → Prop) {u η : ℝ}
    (hstep : ∀ x y : β, ok (x * y) → ok x ∧ ok y ∧ MixedError (obs (x * y)) (obs x * obs y) u η)
    (t : ReductionTree ι) (leaf : ι → β) (h : ok (t.eval (· * ·) leaf)) :
    (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).1 =
        |t.eval (· * ·) fun i => obs (leaf i)| ∧
      MixedError (obs (t.eval (· * ·) leaf)) (t.eval (· * ·) fun i => obs (leaf i))
        (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).2.1
        (t.eval (productBudget u η) fun i => (|obs (leaf i)|, 0, 0)).2.2 := by
  induction t with
  | leaf i => exact ⟨rfl, .refl _⟩
  | node a b ha hb =>
    simp only [ReductionTree.eval] at h ⊢
    obtain ⟨hfa, hfb, hround⟩ := hstep _ _ h
    obtain ⟨hma, hea⟩ := ha hfa
    obtain ⟨hmb, heb⟩ := hb hfb
    refine ⟨by rw [productBudget, hma, hmb, abs_mul], ?_⟩
    have step := hround.trans (hea.mul heb)
    rw [← hma, ← hmb] at step
    exact step

/-- `mixedError_eval_mul` over the tree of an order that covers its `n` entries: the observation
of a product with `ok` is the left fold of the observed values with the left fold's relative error
`(1 + u) ^ n - 1` and the absolute error that `productBudget` accumulates over the order's tree. -/
theorem mixedError_fold_mul {β : Type*} [Mul β] (obs : β → ℝ) (ok : β → Prop) {u η : ℝ}
    (hstep : ∀ x y : β, ok (x * y) → ok x ∧ ok y ∧ MixedError (obs (x * y)) (obs x * obs y) u η)
    {order : ReduceOrder} {n : Nat} (hcov : order.Covers n) (start : β) (value : Fin n → β)
    (h : ok (order.fold n (· * ·) start value)) :
    MixedError (obs (order.fold n (· * ·) start value))
      ((List.finRange n).foldl (fun product i => product * obs (value i)) (obs start))
      ((1 + u) ^ n - 1)
      (order.fold n (productBudget u η) (|obs start|, 0, 0)
        fun i => (|obs (value i)|, 0, 0)).2.2 := by
  have hleaf : (fun o : Option (Fin n) => (|obs (o.elim start value)|, (0 : ℝ), (0 : ℝ))) =
      (·.elim (|obs start|, 0, 0) fun i => (|obs (value i)|, 0, 0)) :=
    funext fun o => by cases o <;> rfl
  have hrel := productBudget_relative u η (order.tree n)
    (·.elim (|obs start|, 0, 0) fun i => (|obs (value i)|, 0, 0)) fun o => by cases o <;> rfl
  rw [ReduceOrder.nodeCount_tree hcov] at hrel
  have herr := (mixedError_eval_mul obs ok hstep (order.tree n) (·.elim start value) h).2
  have hobs : (fun o : Option (Fin n) => obs (o.elim start value)) =
      (·.elim (obs start) fun i => obs (value i)) :=
    funext fun o => by cases o <;> rfl
  rw [hleaf, hobs, hrel] at herr
  have hfold := ReduceOrder.fold_eq_leftFold hcov (step := fun x y : ℝ => x * y) mul_assoc
    mul_comm (obs start) fun i => obs (value i)
  rw [ReduceOrder.fold_leftFold] at hfold
  rw [← hfold]
  exact herr

section Products

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]
  [cap : ExecFloat.Mul (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.mul]

local notation "Value" => ExecFloat (Configured.Family format code plan)

local notation "Budget" =>
  productBudget (Model.unitRoundoffAt format) (Model.underflowErrorAt format)

/-- A finite product in an order that covers its `n` entries is the left fold of the values with
the left fold's relative error `(1 + u) ^ n - 1` and the absolute error that `productBudget`
accumulates over the order's tree. -/
theorem mixedError_ordered_prod {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· * ·) start value) = true)
    (hformat : format.isIEEE = true) :
    MixedError (toReal (order.fold n (· * ·) start value))
      ((List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start))
      ((1 + Model.unitRoundoffAt format) ^ n - 1)
      (order.fold n Budget (|toReal start|, 0, 0) fun i => (|toReal (value i)|, 0, 0)).2.2 :=
  mixedError_fold_mul toReal (fun v => isFinite v = true)
    (fun _ _ h => ⟨(ExecFloat.Binary.isFinite_of_isFinite_mul h hformat).1,
      (ExecFloat.Binary.isFinite_of_isFinite_mul h hformat).2,
      ExecFloat.Binary.mul_rounding h hformat⟩) (ReduceOrder.covers_of_isCover hcov) start value
    hresult

/-- `mixedError_ordered_prod` as an absolute error. -/
theorem abs_ordered_prod_sub_le {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (start : Value) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· * ·) start value) = true)
    (hformat : format.isIEEE = true) :
    |toReal (order.fold n (· * ·) start value) -
        (List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start)| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) *
          |(List.finRange n).foldl (fun product i => product * toReal (value i)) (toReal start)| +
        (order.fold n Budget (|toReal start|, 0, 0) fun i => (|toReal (value i)|, 0, 0)).2.2 :=
  (mixedError_ordered_prod hcov start value hresult hformat).bound

attribute [roundoff_rule] abs_ordered_prod_sub_le mixedError_ordered_prod

end Products

section Extrema

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" =>
  ExecFloat.Binary format.expWidth format.fracWidth format.encoding format.exponentBias
    format.expWidth_ge_two format.fracWidth_pos format.exponentBias_pos
    format.exponentBias_le_maxFinite plan code

/-- On finite entries the IEEE maximum of `n > 0` entries in an order that covers them, folded
from no start value, has the real value of the loop from the first entry through the others. -/
theorem toReal_ordered_maximum {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (hn : 0 < n) (value : Fin n → Value) (hvalue : ∀ i, isFinite (value i) = true) :
    toReal ((order.fold n (Option.merge Context.maximum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)) =
      toReal ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.maximum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun v : Value => isFinite v = true)
    (step := Context.maximum) (step' := max) (ReduceOrder.covers_of_isCover hcov) toReal
    (fun _ _ => isFinite_maximum) (fun _ _ => toReal_maximum) max_assoc max_comm hn value hvalue

/-- On finite entries the IEEE minimum of `n > 0` entries in an order that covers them, folded
from no start value, has the real value of the loop from the first entry through the others. -/
theorem toReal_ordered_minimum {order : ReduceOrder} {n : Nat} (hcov : order.isCover n = true)
    (hn : 0 < n) (value : Fin n → Value) (hvalue : ∀ i, isFinite (value i) = true) :
    toReal ((order.fold n (Option.merge Context.minimum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)) =
      toReal ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.minimum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun v : Value => isFinite v = true)
    (step := Context.minimum) (step' := min) (ReduceOrder.covers_of_isCover hcov) toReal
    (fun _ _ => isFinite_minimum) (fun _ _ => toReal_minimum) min_assoc min_comm hn value hvalue

attribute [roundoff_rule] toReal_ordered_maximum toReal_ordered_minimum

end Extrema

/-- The import of a native binary32 sum in an order is the binary32 sum of the imports in that
order, when that sum is finite. -/
@[roundoff_rule]
theorem toReal_ofFloat32_fold_add (order : ReduceOrder) (n : Nat) (start : Float32)
    (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· + ·) (ofFloat32 start : Binary32)
      fun i => ofFloat32 (value i)) = true) :
    toReal (ofFloat32 (order.fold n (· + ·) start value) : Binary32) =
      toReal (order.fold n (· + ·) (ofFloat32 start : Binary32) fun i => ofFloat32 (value i)) :=
  congrArg toReal (ReduceOrder.map_fold_of_operands order n (p := fun v => isFinite v = true)
    (fun x : Float32 => (ofFloat32 x : Binary32))
    (fun x y hx hy => ExecFloat.Binary.ofFloat32_add_of_isFinite x y
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
      ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy))
    (fun _ _ h => ExecFloat.Binary.isFinite_of_isFinite_add h) start value hresult)

/-- The import of a native binary32 product in an order is the binary32 product of the imports
in that order, when that product is finite. -/
@[roundoff_rule]
theorem toReal_ofFloat32_fold_mul (order : ReduceOrder) (n : Nat) (start : Float32)
    (value : Fin n → Float32)
    (hresult : isFinite (order.fold n (· * ·) (ofFloat32 start : Binary32)
      fun i => ofFloat32 (value i)) = true) :
    toReal (ofFloat32 (order.fold n (· * ·) start value) : Binary32) =
      toReal (order.fold n (· * ·) (ofFloat32 start : Binary32) fun i => ofFloat32 (value i)) :=
  congrArg toReal (ReduceOrder.map_fold_of_operands order n (p := fun v => isFinite v = true)
    (fun x : Float32 => (ofFloat32 x : Binary32))
    (fun x y hx hy => ExecFloat.Binary.ofFloat32_mul_of_isFinite x y
      ((ExecFloat.Binary.isFinite_ofFloat32 x).symm.trans hx)
      ((ExecFloat.Binary.isFinite_ofFloat32 y).symm.trans hy))
    (fun _ _ h => ExecFloat.Binary.isFinite_of_isFinite_mul h) start value hresult)

section RoundedReals

open FloatLib.Floats.Formats.Flocq (NF)

variable {format : FloatFormat}

local notation "Budget" =>
  productBudget (Model.unitRoundoffAt format) (Model.underflowErrorAt format)

/-- A sum of rounded reals in an order that covers its `n` entries is within
`((1 + u) ^ d - 1) · (|start| + ∑ |value i|) + n · (1 + u) ^ d · η` of the left fold of the
values, `d` the depth of the order's tree: its value is the order's fold of the values with each
addition rounded to the format (`abs_fold_round_add_sub_sum_le`). -/
theorem abs_rounded_ordered_sum_sub_le {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (start : Rounded format) (value : Fin n → Rounded format) :
    |(order.fold n (· + ·) start value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
          (|start.val| + ∑ i, |(value i).val|) +
        n * (1 + Model.unitRoundoffAt format) ^ (order.tree n).depth *
          Model.underflowErrorAt format := by
  rw [TorchLean.List.finRange_foldl_add_eq_add_sum,
    (ReduceOrder.map_fold_of_forall (p := fun _ => True) order n NF.val (step := (· + ·))
      (step' := fun s t => Model.roundAt format (s + t)) (fun _ _ _ _ => trivial)
      (fun x y _ _ => Rounded.val_add x y) start value trivial fun _ => trivial).2]
  exact abs_fold_round_add_sub_sum_le (Model.unitRoundoffAt_pos format).le
    (Model.underflowErrorAt_pos format).le (Model.abs_roundAt_sub_le_unitRoundoffAt format)
    (ReduceOrder.covers_of_isCover hcov) _ _

/-- `abs_rounded_ordered_sum_sub_le` in `pairwise`, at depth `⌈log₂ (n + 1)⌉`. -/
theorem abs_rounded_pairwise_sum_sub_le (n : Nat) (start : Rounded format)
    (value : Fin n → Rounded format) :
    |(ReduceOrder.pairwise.fold n (· + ·) start value).val -
        (List.finRange n).foldl (fun total i => total + (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ Nat.clog 2 (n + 1) - 1) *
          (|start.val| + ∑ i, |(value i).val|) +
        n * (1 + Model.unitRoundoffAt format) ^ Nat.clog 2 (n + 1) *
          Model.underflowErrorAt format := by
  have hd := pow_le_pow_right₀ (le_add_of_nonneg_right (Model.unitRoundoffAt_pos format).le)
    (ReduceOrder.depth_pairwise_le n)
  refine (abs_rounded_ordered_sum_sub_le (order := .pairwise) rfl start value).trans
    (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hd 1) (by positivity)) ?_)
  rw [mul_right_comm, mul_right_comm _ (_ ^ Nat.clog 2 (n + 1))]
  exact mul_le_mul_of_nonneg_left hd
    (mul_nonneg (Nat.cast_nonneg _) (Model.underflowErrorAt_pos format).le)

/-- A product of rounded reals in an order that covers its `n` entries is within the left fold's
relative error `(1 + u) ^ n - 1` of the left fold of the values, plus the absolute error that
`productBudget` accumulates over the order's tree (`mixedError_fold_mul`): each product rounds the
real product of its operands' values once. -/
theorem abs_rounded_ordered_prod_sub_le {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (start : Rounded format) (value : Fin n → Rounded format) :
    |(order.fold n (· * ·) start value).val -
        (List.finRange n).foldl (fun product i => product * (value i).val) start.val| ≤
      ((1 + Model.unitRoundoffAt format) ^ n - 1) *
          |(List.finRange n).foldl (fun product i => product * (value i).val) start.val| +
        (order.fold n Budget (|start.val|, 0, 0) fun i => (|(value i).val|, 0, 0)).2.2 :=
  (mixedError_fold_mul NF.val (fun _ => True) (fun x y _ => ⟨trivial, trivial,
    Model.mixedError_roundAt format (x.val * y.val)⟩) (ReduceOrder.covers_of_isCover hcov) start
    value trivial).bound

attribute [roundoff_rule] abs_rounded_pairwise_sum_sub_le abs_rounded_ordered_sum_sub_le
  abs_rounded_ordered_prod_sub_le

/-- The IEEE maximum of `n > 0` rounded reals in an order that covers them, folded from no start
value, has the value of the loop from the first entry through the others. -/
theorem val_rounded_ordered_maximum {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (hn : 0 < n) (value : Fin n → Rounded format) :
    ((order.fold n (Option.merge Context.maximum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)).val =
      ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.maximum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)).val :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun _ : Rounded format => True)
    (step := Context.maximum) (step' := max)
    (ReduceOrder.covers_of_isCover hcov) NF.val (fun _ _ _ _ => trivial)
    (fun x y _ _ => val_maximum_rounded x y) max_assoc max_comm hn value fun _ => trivial

/-- The IEEE minimum of `n > 0` rounded reals in an order that covers them, folded from no start
value, has the value of the loop from the first entry through the others. -/
theorem val_rounded_ordered_minimum {order : ReduceOrder} {n : Nat}
    (hcov : order.isCover n = true) (hn : 0 < n) (value : Fin n → Rounded format) :
    ((order.fold n (Option.merge Context.minimum) none fun i => some (value i)).getD
        (value ⟨0, hn⟩)).val =
      ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) =>
          Context.minimum acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)).val :=
  ReduceOrder.map_fold_merge_eq_leftFold (p := fun _ : Rounded format => True)
    (step := Context.minimum) (step' := min)
    (ReduceOrder.covers_of_isCover hcov) NF.val (fun _ _ _ _ => trivial)
    (fun x y _ _ => val_minimum_rounded x y) min_assoc min_comm hn value fun _ => trivial

attribute [roundoff_rule] val_rounded_ordered_maximum val_rounded_ordered_minimum

/-- `Tensor.maxAbs` of rounded reals, which are never NaN, has the value of the left fold of the
real `max` over the values of the entries' absolute values, from `0` (`obs_maxAbs`). -/
theorem val_maxAbs_rounded [Storage (Rounded format)] {shape : Shape}
    (input : Tensor (Rounded format) shape) :
    (Tensor.maxAbs input).val =
      input.foldl (fun (largest : ℝ) value => max largest (MathFunctions.abs value).val) 0 := by
  rw [obs_maxAbs NF.val (fun value => (MathFunctions.abs value).val) (fun _ => True) input trivial
    (fun _ _ => beq_self_eq_true _) (fun _ _ => ⟨trivial, rfl⟩)
    (fun a b _ _ => ⟨trivial, Rounded.val_max a b⟩) (fun _ => trivial), Rounded.val_zero]

attribute [roundoff_rule] val_maxAbs_rounded

end RoundedReals

section RoundedTies

open FloatLib.Floats.Formats.Flocq (NF ValidExp)
open Tensor (isExtremumTie ScatterOp)

variable {β : FloatLib.Numerics.Radix} {fexp : ℤ → ℤ} {rnd : ℝ → ℤ} [ValidExp fexp]

/-- `<` of rounded reals by their linear order (`Flocq.NF.instLinearOrder`), whose comparisons the
index analysis reads; `a < b` at a `Context` scalar elaborates through `Algebraic.toLT`. -/
local notation:50 a:51 " <ₙ " b:51 => @LT.lt _ Preorder.toLT a b

/-- A rounded real is never a NaN, and its order is its own linear order. -/
theorem extremumOrder_nf : ExtremumOrder fun x : NF β fexp rnd => x where
  lt_iff _ _ := Iff.rfl
  beq_eq _ _ := rfl
  beq_of_isNaN h := by simp [Algebraic.isNaN] at h
  not_lt_of_isNaN h := by simp [Algebraic.isNaN] at h
  isNaN_quietNaN _ := rfl
  extremaTie _ _ _ := rfl

/-- The tie test of `a` against the left fold of `Context.maximum` over the rounded reals `g i`,
from `b`: whether `a` is below none of them and one of them is not below `a`. A program rewrite of
the `reduce .max` backward and jvp sites. -/
theorem isExtremumTie_foldl_maximum_nf {ι : Type} (a b : NF β fexp rnd) (g : ι → NF β fexp rnd)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.maximum acc (g i)) b) =
      ((!decide (a <ₙ b) && l.all fun i => !decide (a <ₙ g i)) &&
        (!decide (b <ₙ a) || l.any fun i => !decide (g i <ₙ a))) := by
  rw [extremumOrder_nf.isExtremumTie_foldl_maximum]
  split_ifs with hc
  · exact absurd hc (by simp)
  · show ((!decide (a <ₙ b) && l.all fun i => !decide (a <ₙ g i)) &&
      (decide (a = b) || l.any fun i => decide (a = g i))) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true]
    exact and_congr_right fun h => or_congr (eq_comm.trans (not_lt.1 h.1).not_lt_iff_eq.symm)
      (exists_congr fun i => and_congr_right fun hi =>
        eq_comm.trans (not_lt.1 (h.2 i hi)).not_lt_iff_eq.symm)

/-- The tie test of `a` against the left fold of `Context.minimum` over the rounded reals `g i`,
from `b`: whether none of them is below `a` and `a` is not below one. A program rewrite of the
`reduce .min` backward and jvp sites. -/
theorem isExtremumTie_foldl_minimum_nf {ι : Type} (a b : NF β fexp rnd) (g : ι → NF β fexp rnd)
    (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.minimum acc (g i)) b) =
      ((!decide (b <ₙ a) && l.all fun i => !decide (g i <ₙ a)) &&
        (!decide (a <ₙ b) || l.any fun i => !decide (a <ₙ g i))) := by
  rw [extremumOrder_nf.isExtremumTie_foldl_minimum]
  split_ifs with hc
  · exact absurd hc (by simp)
  · show ((!decide (b <ₙ a) && l.all fun i => !decide (g i <ₙ a)) &&
      (decide (a = b) || l.any fun i => decide (a = g i))) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true]
    exact and_congr_right fun h => or_congr (not_lt.1 h.1).not_lt_iff_eq.symm
      (exists_congr fun i => and_congr_right fun hi => (not_lt.1 (h.2 i hi)).not_lt_iff_eq.symm)

/-- The tie test of `a` against an entry of `scatter (.reduce .max includeSelf)` over the rounded
reals `g i` with `p i`: as in `isExtremumTie_foldl_maximum_nf` over them and the base `b`, or
over them alone where the entry leaves out the base. A program rewrite of the
`scatter (.reduce .max)` backward sites. -/
theorem isExtremumTie_scatterMax_nf {n : Nat} {includeSelf : Bool}
    (a b : NF β fexp rnd) (p : Fin n → Prop) [DecidablePred p] (g : Fin n → NF β fexp rnd) :
    scatter_tie% .max (List.finRange n) (a <ₙ b) (a <ₙ g i) (b <ₙ a) (g i <ₙ a) := by
  rw [extremumOrder_nf.isExtremumTie_scatterMax (fun _ => rfl) a b p g _ (List.nodup_finRange n)]
  split_ifs with hs hc hc
  · exact absurd hc (by simp)
  · show ((!decide (a <ₙ b) && (List.finRange n).all fun i =>
        !decide (p i) || !decide (a <ₙ g i)) &&
      (decide (a = b) || (List.finRange n).any fun i => decide (p i) && decide (a = g i))) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true]
    exact and_congr_right fun h => or_congr (eq_comm.trans (not_lt.1 h.1).not_lt_iff_eq.symm)
      (exists_congr fun i => and_congr_right fun hi => and_congr_right fun hp =>
        eq_comm.trans (not_lt.1 ((h.2 i hi).resolve_left (not_not.2 hp))).not_lt_iff_eq.symm)
  · exact absurd hc (by simp)
  · show (((List.finRange n).all fun i => !decide (p i) || !decide (a <ₙ g i)) &&
      (List.finRange n).any fun i => decide (p i) && decide (a = g i)) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true, Bool.or_eq_true]
    exact and_congr_right fun h => exists_congr fun i => and_congr_right fun hi =>
      and_congr_right fun hp =>
        eq_comm.trans (not_lt.1 ((h i hi).resolve_left (not_not.2 hp))).not_lt_iff_eq.symm

/-- The tie test of `a` against an entry of `scatter (.reduce .min includeSelf)` over the rounded
reals `g i` with `p i`: as in `isExtremumTie_foldl_minimum_nf` over them and the base `b`, or
over them alone where the entry leaves out the base. A program rewrite of the
`scatter (.reduce .min)` backward sites. -/
theorem isExtremumTie_scatterMin_nf {n : Nat} {includeSelf : Bool}
    (a b : NF β fexp rnd) (p : Fin n → Prop) [DecidablePred p] (g : Fin n → NF β fexp rnd) :
    scatter_tie% .min (List.finRange n) (b <ₙ a) (g i <ₙ a) (a <ₙ b) (a <ₙ g i) := by
  rw [extremumOrder_nf.isExtremumTie_scatterMin (fun _ => rfl) a b p g _ (List.nodup_finRange n)]
  split_ifs with hs hc hc
  · exact absurd hc (by simp)
  · show ((!decide (b <ₙ a) && (List.finRange n).all fun i =>
        !decide (p i) || !decide (g i <ₙ a)) &&
      (decide (a = b) || (List.finRange n).any fun i => decide (p i) && decide (a = g i))) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true]
    exact and_congr_right fun h => or_congr (not_lt.1 h.1).not_lt_iff_eq.symm
      (exists_congr fun i => and_congr_right fun hi => and_congr_right fun hp =>
        (not_lt.1 ((h.2 i hi).resolve_left (not_not.2 hp))).not_lt_iff_eq.symm)
  · exact absurd hc (by simp)
  · show (((List.finRange n).all fun i => !decide (p i) || !decide (g i <ₙ a)) &&
      (List.finRange n).any fun i => decide (p i) && decide (a = g i)) = _
    rw [Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      decide_eq_true_eq, List.all_eq_true, List.any_eq_true, Bool.or_eq_true]
    exact and_congr_right fun h => exists_congr fun i => and_congr_right fun hi =>
      and_congr_right fun hp =>
        (not_lt.1 ((h i hi).resolve_left (not_not.2 hp))).not_lt_iff_eq.symm

end RoundedTies

end TorchLean.Roundoff

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The reads of an entry of an operator in an order as the order's fold, program rewrites one
priority below the default, so that the registered left-fold reads of the same operators, program
rewrites at the default priority, come first at the left fold. -/
def orderedReads : Extension where
  programRewrites := #[(``Tensor.reduce_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_prod_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_max_apply_eq_fold, eval_prio default - 1),
    (``Tensor.reduce_min_apply_eq_fold, eval_prio default - 1),
    (``Tensor.contract_apply_eq_fold, eval_prio default - 1),
    (``Tensor.matmul_apply_eq_fold, eval_prio default - 1),
    (``Tensor.matmulCommonBatch_apply_eq_fold, eval_prio default - 1),
    (``Tensor.cumprod_apply_eq_fold, eval_prio default - 1),
    (``Tensor.pool_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.pool_avg_apply_eq_fold, eval_prio default - 1),
    (``Tensor.adaptivePool_sum_apply_eq_fold, eval_prio default - 1),
    (``Tensor.adaptivePool_avg_apply_eq_fold, eval_prio default - 1)]
  sums := #[
    { head := ``Tensor.reduce, entries := true, laws := reduce_sum_order_laws% }]

attribute [roundoff_extension] orderedReads

/-- The tie tests of the maximum and minimum folds of `reduce` and `scatter` over rounded reals as
order tests of the folded entries, program rewrites at the default priority. -/
def roundedTieReads : Extension where
  programRewrites := #[(``isExtremumTie_foldl_maximum_nf, eval_prio default),
    (``isExtremumTie_foldl_minimum_nf, eval_prio default),
    (``isExtremumTie_scatterMax_nf, eval_prio default),
    (``isExtremumTie_scatterMin_nf, eval_prio default)]

attribute [roundoff_extension] roundedTieReads

end TorchLean.Roundoff

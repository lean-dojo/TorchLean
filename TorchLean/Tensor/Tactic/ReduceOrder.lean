/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public meta import TorchLean.Tensor.Reduce.ReduceOrder
public meta import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public meta import Lean.Elab.Command
public meta import Lean.Elab.Tactic.Basic
public meta import Lean.Elab.Tactic.ElabTerm

/-!
# Inspecting and proving reduction orders

A `Tensor.ReduceOrder` names the order in which an ordered tensor operation adds its entries, and
the rounding error bound of the sum depends on the depth of that order's tree. Every order reads
each entry once; an order covers a count of entries when its tree also reads the start value once.
The command `#reduce_order` shows what an order does over a count of entries, and the tactic
`reduce_order` proves that an order covers a count and bounds the depth of its tree.

## Example

The order of a kernel that sums up to 4096 entries with 32 threads (see "Verifying a kernel"
below):

```lean
import TorchLean.Tensor.Tactic.ReduceOrder

open TorchLean.Tensor.ReduceOrder

#reduce_order (split 4096 (stride 32 leftFold halving) leftFold) 4096

example : (split 4096 (stride 32 leftFold halving) leftFold).Covers 4096 ∧
    ((split 4096 (stride 32 leftFold halving) leftFold).tree 4096).depth ≤ 133 := by
  reduce_order

example (n : Nat) : (split 256 pairwise leftFold).Covers n := by
  reduce_order
```

## `#reduce_order`

`#reduce_order order n` reports what `order` does over `n` entries: its tree when it has at most
33 leaves, the start value and 32 entries; the depth of the tree and the closed-form bound
`depthBound`; whether the order covers the entries; and the factor `(1 + u)^d - 1` at the depth
`d`, for the unit roundoff `u = 2^-p` of the binary16, bfloat16, binary32 and binary64 formats of
FloatLib's catalog (`p` the precision, the fraction width plus one). The factor is rounded up to
three digits, so the printed value is an upper bound. With the configured addition of FloatLib's
binary family at these formats, a finite sum in the order from a start value that reads as zero is
within `((1 + u)^d - 1) · Σ |xᵢ|` of `Σ xᵢ` (`TorchLean.IEEE754.abs_fold_add_sub_sum_le`); the
bound needs that start value.

The report builds the order's tree only to display it. The depth and the number of start leaves
are folds over the order (`depth_tree_eq_fold`, `count_none_tree_eq_fold`), which compiled code
evaluates without building a tree, except for the trees given to `ofTree`: each is pruned to the
count, and where it is the inner order of `split` or `stride` its start-free schedule is built as
well. `depthBound` builds the tree of an `ofTree` order to take its depth: the given tree pruned to
the count or, where that tree does not have each entry once, the fallback tree, the start value
combined with the left fold from the start value, which has the start value twice.

## `reduce_order`

The tactic `reduce_order` proves, for any composition of orders:

- `order.Covers n` and `order.isCover n = true`: at every count when `isCover` reduces to `true`
  without the count, as at every composition of the built-in orders, and by kernel evaluation of
  `isCover` at a given count otherwise;
- `(order.tree n).depth ≤ k` at a given count: from `depth_tree_le` when `depthBound` is at most
  `k`, and by kernel evaluation of the tree otherwise; at a symbolic count, from `depth_tree_le`
  and the closed form of `depthBound`, when `omega` proves the bound from it;
- `order.depthBound n ≤ k` at a given count, by kernel evaluation;
- conjunctions of these.

Both the command and the tactic read the order through its constructors after reduction, so an
order given by a definition works as well. Where a coverage goal or a goal
`(order.tree n).depth ≤ k` is false at a given count, the error says why: for coverage, how many
times the tree has the start value as a leaf; for the depth, the depth of the tree. A false
`order.depthBound n ≤ k` fails in `decide`.

## Verifying a kernel

A kernel that sums up to 4096 entries with 32 threads, each thread a strided loop over the
entries, pairs the results of the threads that hold an entry (`min 32 m` of them over `m` entries)
as `halving` does, result `i` with result `i + h` for `h` the largest power of two below their
count and then the first `h` by the same rule, and adds their sum to the start value. Its order is
`split 4096 (stride 32 leftFold halving) leftFold`: the inner order is read without a start value,
so the halving runs over the thread results alone, and the outer left fold adds the one block
result to the start value. (`stride 32 leftFold halving` would halve over 33 positions, the start
value and the 32 thread results.) A kernel whose threads with no entry add a zero to the halving
runs another tree, whose sum can differ in the sign of a zero.

With coverage, the theorems of `Tensor.ReduceOrder` and the roundoff bounds of the ordered
operations apply to the kernel's order, and the depth bound gives the error bound.
-/

public meta section

namespace TorchLean.Tactic.ReduceOrder

open Lean Meta Elab Tactic Command
open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

/-! ## Reading an order from an expression -/

/-- The value of a closed natural-number expression, by `evalNat` or by reduction to a literal;
`none` when the expression has a free variable or a metavariable, or does not reduce to a
literal. -/
def natValue? (e : Expr) : MetaM (Option Nat) := do
  let e ← instantiateMVars e
  if e.hasFVar || e.hasMVar then return none
  if let some v ← evalNat e then return some v
  match ← whnf e with
  | .lit (.natVal v) => return some v
  | _ => return none

/-- The tree over `Option ℕ` that a closed expression denotes, read through the constructors of
`ReductionTree` and `Option` after reduction. -/
partial def treeValue? (e : Expr) : MetaM (Option (ReductionTree (Option Nat))) := do
  match (← whnf e).getAppFnArgs with
  | (``ReductionTree.leaf, #[_, x]) =>
    match (← whnf x).getAppFnArgs with
    | (``Option.none, #[_]) => return some (.leaf none)
    | (``Option.some, #[_, i]) => return (← natValue? i).map fun i => .leaf (some i)
    | _ => return none
  | (``ReductionTree.node, #[_, a, b]) =>
    let some a ← treeValue? a | return none
    let some b ← treeValue? b | return none
    return some (.node a b)
  | _ => return none

/-- The order that a closed expression denotes, read through the constructors of `ReduceOrder`
after reduction; `none` when a part of it is not closed. -/
partial def orderValue? (e : Expr) : MetaM (Option ReduceOrder) := do
  match (← whnf e).getAppFnArgs with
  | (``ReduceOrder.leftFold, #[]) => return some .leftFold
  | (``ReduceOrder.pairwise, #[]) => return some .pairwise
  | (``ReduceOrder.halving, #[]) => return some .halving
  | (``ReduceOrder.blocked, #[w]) => return (← natValue? w).map .blocked
  | (``ReduceOrder.ofTree, #[t]) => return (← treeValue? t).map .ofTree
  | (``ReduceOrder.split, #[w, inner, outer]) =>
    let some w ← natValue? w | return none
    let some inner ← orderValue? inner | return none
    let some outer ← orderValue? outer | return none
    return some (.split w inner outer)
  | (``ReduceOrder.stride, #[l, inner, outer]) =>
    let some l ← natValue? l | return none
    let some inner ← orderValue? inner | return none
    let some outer ← orderValue? outer | return none
    return some (.stride l inner outer)
  | (``ReduceOrder.reverse, #[order]) => return (← orderValue? order).map .reverse
  | _ => return none

/-! ## The report -/

/-- A natural number in subscript digits. -/
def subscript (i : Nat) : String :=
  (toString i).map fun c => Char.ofNat (c.toNat - '0'.toNat + '₀'.toNat)

/-- A tree over the start value and `n` entries as text: `s` the start value, `xᵢ` entry `i`,
`(a ∘ b)` a step. -/
def render {n : Nat} : ReductionTree (Option (Fin n)) → String
  | .leaf none => "s"
  | .leaf (some i) => "x" ++ subscript i.val
  | .node a b => s!"({render a} ∘ {render b})"

/-- `(base / 2^k)^e`, with `k` fraction bits, rounded up at every product, so at least the exact
power. -/
partial def powUp (k base e : Nat) : Nat :=
  if e = 0 then 2 ^ k
  else
    let half := powUp k base (e / 2)
    let square := (half * half + 2 ^ k - 1) / 2 ^ k
    if e % 2 = 1 then (square * base + 2 ^ k - 1) / 2 ^ k else square

/-- `(1 + 2^-p)^d - 1` with `p + 64` fraction bits, at least the exact value: the factor of the
error bound at depth `d` and unit roundoff `2^-p`. -/
def factorUp (p d : Nat) : Nat :=
  powUp (p + 64) (2 ^ (p + 64) + 2 ^ 64) d - 2 ^ (p + 64)

/-- The scale `t` that brings `num / 2^k`, multiplied by `10^t` and rounded up, to three digits,
searched from the estimate `t` by steps of one. -/
partial def scaleUp (num k : Nat) (t : Int) : Nat × Int :=
  let q :=
    if 0 ≤ t then (num * 10 ^ t.toNat + 2 ^ k - 1) / 2 ^ k
    else (num + 2 ^ k * 10 ^ (-t).toNat - 1) / (2 ^ k * 10 ^ (-t).toNat)
  if 1000 ≤ q then scaleUp num k (t - 1)
  else if q < 100 then scaleUp num k (t + 1)
  else (q, t)

/-- `num / 2^k` rounded up to three significant digits, as `d.dde±x`. -/
def scientificUp (num k : Nat) : String :=
  if num = 0 then "0" else
  let binary : Int := (Nat.log2 num : Int) - k
  let (q, t) := scaleUp num k (2 - binary * 30103 / 100000)
  s!"{q / 100}.{q / 10 % 10}{q % 10}e{2 - t}"

/-- The formats of the report: name and precision (fraction width plus one) from FloatLib's
catalog. -/
def formats : List (String × Nat) :=
  open FloatLib.Floats.Formats.BinaryInterchange in
  [("binary16", FloatFormat.binary16.fracWidth + 1),
    ("bfloat16", FloatFormat.bfloat16.fracWidth + 1),
    ("binary32", FloatFormat.binary32.fracWidth + 1),
    ("binary64", FloatFormat.binary64.fracWidth + 1)]

/-- Trees with at most one leaf more than this many, the start value and 32 entries, are shown. -/
def shownEntries : Nat := 32

/-- The depth of the order's tree over `n` entries, by its fold (`depth_tree_eq_fold`). -/
def depth (order : ReduceOrder) (n : Nat) : Nat :=
  order.fold n (fun a b => max a b + 1) 0 fun _ => 0

/-- The count of start leaves of the order's tree over `n` entries, by its fold
(`count_none_tree_eq_fold`). -/
def starts (order : ReduceOrder) (n : Nat) : Nat :=
  order.fold n (· + ·) 1 fun _ => 0

/-- The report of `#reduce_order` on `order` over `n` entries, `text` the order as written. The
tree has the `n` entries and the start leaves as leaves (`filterMap_leaves_tree_perm`). -/
def report (text : MessageData) (order : ReduceOrder) (n : Nat) : MessageData := Id.run do
  let depth := depth order n
  let starts := starts order n
  let mut lines : Array MessageData := #[m!"{text} over {n} entries"]
  lines := lines.push <| if n + starts ≤ shownEntries + 1 then m!"tree: {render (order.tree n)}"
    else m!"tree: {n + starts} leaves, shown up to {shownEntries + 1}"
  lines := lines.push m!"depth: {depth}, depthBound: {order.depthBound n}"
  lines := lines.push <| if starts = 1 then m!"covers: yes"
    else m!"covers: no, the start value is a leaf {starts} times"
  lines := lines.push m!"(1 + u)^{depth} - 1, rounded up:"
  for (name, p) in formats do
    lines := lines.push m!"  {name} (u = 2^-{p}): {scientificUp (factorUp p depth) (p + 64)}"
  return MessageData.joinSep lines.toList "\n"

end TorchLean.Tactic.ReduceOrder

namespace TorchLean.Elab.ReduceOrder

open Lean Elab Command
open TorchLean.Tensor (ReduceOrder)
open TorchLean.Tactic.ReduceOrder (natValue? orderValue? report)

/-- `#reduce_order order n` reports the tree of the reduction order `order` over `n` entries when
it has at most 33 leaves, its depth and `depthBound`, whether the order covers the entries, and the
factor `(1 + u)^d - 1` of the error bound at the depth `d` for binary16, bfloat16, binary32 and
binary64. It computes the depth and the coverage by folds of the order, which build no tree
except the given trees of its `ofTree` orders, pruned to their counts, and the start-free
schedules of those orders at the lengths of their blocks and lanes (a chain over the positions at a
length where the given tree does not have each position once); `depthBound` at `ofTree t` builds
the order's tree.
Both arguments must reduce to values; `.split 32 .leftFold .pairwise` needs no `open`. -/
syntax (name := reduceOrderStx) "#reduce_order " term:max ppSpace term:max : command

@[command_elab reduceOrderStx, inherit_doc reduceOrderStx]
def elabReduceOrder : CommandElab
  | `(#reduce_order $order $count) => liftTermElabM do
    let orderExpr ← Term.elabTermEnsuringType order (mkConst ``ReduceOrder)
    let countExpr ← Term.elabTermEnsuringType count (mkConst ``Nat)
    Term.synthesizeSyntheticMVarsNoPostponing
    let some value ← orderValue? orderExpr
      | throwError "#reduce_order: {orderExpr} does not reduce to an order of constructors and \
          numerals"
    let some n ← natValue? countExpr
      | throwError "#reduce_order: {countExpr} does not reduce to a numeral"
    logInfo (report m!"{order}" value n)
  | _ => throwUnsupportedSyntax

end TorchLean.Elab.ReduceOrder

namespace TorchLean.Tactic.ReduceOrder

open Lean Meta Elab Tactic
open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

/-! ## The tactic -/

/-- Prove `order.Covers n` (`asTest` false) or `order.isCover n = true` (`asTest` true). -/
def proveCover (order count : Expr) (asTest : Bool) : TacticM Unit := do
  match ← orderValue? order, ← natValue? count with
  | some value, some n =>
    unless value.isCover n do
      throwError "reduce_order: {order} does not cover {n} entries: its tree has the start value \
        as a leaf {starts value n} times"
    if asTest then evalTactic (← `(tactic| decide +kernel))
    else
      evalTactic (← `(tactic|
        exact TorchLean.Tensor.ReduceOrder.covers_of_isCover (by decide +kernel)))
  | _, _ =>
    try
      if asTest then evalTactic (← `(tactic| rfl))
      else evalTactic (← `(tactic| exact TorchLean.Tensor.ReduceOrder.covers_of_isCover rfl))
    catch _ =>
      throwError "reduce_order: the coverage of {order} over {count} entries depends on the \
        count; give the count, or the order without a tree"

/-- Prove `(order.tree n).depth ≤ bound`. -/
def proveDepth (order count bound : Expr) : TacticM Unit := do
  match ← orderValue? order, ← natValue? count, ← natValue? bound with
  | some value, some n, some k =>
    if value.depthBound n ≤ k then
      evalTactic (← `(tactic|
        exact (TorchLean.Tensor.ReduceOrder.depth_tree_le _ _).trans (by decide +kernel)))
    else
      unless depth value n ≤ k do
        throwError "reduce_order: the tree of {order} over {n} entries has depth {depth value n}, \
          above {k}"
      evalTactic (← `(tactic| decide +kernel))
  | _, _, _ =>
    evalTactic (← `(tactic| refine (TorchLean.Tensor.ReduceOrder.depth_tree_le _ _).trans ?_))
    evalTactic (← `(tactic| simp only [TorchLean.Tensor.ReduceOrder.depthBound,
      TorchLean.Tensor.ReduceOrder.scheduleDepth, TorchLean.ReductionSchedule.blockCount,
      TorchLean.ReductionSchedule.laneCount, Nat.max_def, Nat.reduceLeDiff, ↓reduceIte]))
    let goals ← getGoals
    unless goals.isEmpty do
      try evalTactic (← `(tactic| omega))
      catch _ =>
        throwError "reduce_order: depthBound gives the goal{indentExpr (← getMainTarget)}\n\
          which omega does not prove"

/-- `reduce_order` proves that a reduction order covers a count (`order.Covers n`,
`order.isCover n = true`) and bounds the depth of its tree (`(order.tree n).depth ≤ k`,
`order.depthBound n ≤ k`), and conjunctions of these. It reads the order through its constructors,
proves coverage by `isCover` and the depth by `depth_tree_le` and `depthBound`, evaluating them in
the kernel at a given count, and reports the start leaves or the depth where a goal is false. -/
syntax (name := reduceOrderStx) "reduce_order" : tactic

/-- Prove the main goal, splitting conjunctions. -/
partial def proveGoal : TacticM Unit := withMainContext do
  let target ← whnfR (← instantiateMVars (← getMainTarget))
  match target.getAppFnArgs with
  | (``And, #[_, _]) =>
    evalTactic (← `(tactic| constructor))
    for goal in ← getGoals do
      setGoals [goal]
      proveGoal
  | (``ReduceOrder.Covers, #[order, count]) => proveCover order count false
  | (``Eq, #[_, lhs, rhs]) =>
    match lhs.getAppFnArgs, (← whnfR rhs).isConstOf ``Bool.true with
    | (``ReduceOrder.isCover, #[order, count]), true => proveCover order count true
    | _, _ => throwError "reduce_order: expected `order.isCover n = true`"
  | (``LE.le, #[_, _, lhs, rhs]) =>
    match lhs.getAppFnArgs with
    | (``ReductionTree.depth, #[_, tree]) =>
      match tree.getAppFnArgs with
      | (``ReduceOrder.tree, #[order, count]) => proveDepth order count rhs
      | _ => throwError "reduce_order: expected the depth of `order.tree n`"
    | (``ReduceOrder.depthBound, #[order, count]) =>
      unless (← orderValue? order).isSome && (← natValue? count).isSome do
        throwError "reduce_order: {order} or {count} is not a value"
      evalTactic (← `(tactic| decide +kernel))
    | _ =>
      throwError "reduce_order: expected `(order.tree n).depth ≤ k` or `order.depthBound n ≤ k`"
  | _ =>
    throwError "reduce_order: expected `order.Covers n`, `order.isCover n = true`, \
      `(order.tree n).depth ≤ k`, `order.depthBound n ≤ k` or a conjunction of them"

@[tactic reduceOrderStx, inherit_doc reduceOrderStx]
def evalReduceOrder : Tactic := fun _ => focus proveGoal

end TorchLean.Tactic.ReduceOrder

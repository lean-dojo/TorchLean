/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public meta import TorchLean.Tensor.Reduce.ReduceOrder
public meta import TorchLean.Tensor.Tactic.ReduceOrder

/-!
# Reduction orders

Compiled code runs `Tensor.ReduceOrder.fold` through `foldImpl`, which prepares the schedules of
an inner order once for each length of the blocks or lanes. With a step that writes its operands
in brackets, the folds of `ofTree` orders inside `split`, `stride` and `reverse`, over counts
whose blocks and lanes have two lengths, are the bracketings of their trees written out by hand,
and at every count up to 40 the fold of each of six composed orders is the evaluation of its tree.
`#reduce_order` and `reduce_order` give the depth of `split 1000000 leftFold leftFold` over 65537
entries, a left chain of depth 65537, and the start leaves of a tree with the start value at two
leaves, by folds of the orders.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.ReduceOrder
open TorchLean.Tensor.ReduceOrder
open FloatLib.Numerics (ReductionTree)

/-- The tree that adds entry `1` and then entry `0`. -/
def swap : ReductionTree (Option Nat) := .node (.leaf (some 1)) (.leaf (some 0))

/-- A tree over entries `0` and `1` with the start value at two leaves. -/
def twoStarts : ReductionTree (Option Nat) :=
  .node (.node (.leaf none) (.leaf (some 1))) (.node (.leaf (some 0)) (.leaf none))

/-- The fold of `order` over `n` entries with a step that brackets its operands, `s` the start
value and `xᵢ` entry `i`. -/
def bracket (order : TorchLean.Tensor.ReduceOrder) (n : Nat) : String :=
  order.fold n (fun a b => s!"({a} ∘ {b})") "s" fun i => s!"x{i.val}"

/-- The tree of `order` over `n` entries evaluated with the step and the leaves of `bracket`. -/
def bracketTree (order : TorchLean.Tensor.ReduceOrder) (n : Nat) : String :=
  (order.tree n).eval (fun a b => s!"({a} ∘ {b})") (·.elim "s" fun i => s!"x{i.val}")

-- Blocks `x0, x1`, `x2, x3` and `x4`, each read by `swap`.
#guard bracket (split 2 (ofTree swap) leftFold) 5 == "(((s ∘ (x1 ∘ x0)) ∘ (x3 ∘ x2)) ∘ x4)"
-- Lanes `x0, x2, x4` and `x1, x3`: over 3 positions `swap` misses one, so the first lane is a
-- left chain.
#guard bracket (stride 2 (ofTree swap) leftFold) 5 == "((s ∘ ((x0 ∘ x2) ∘ x4)) ∘ (x3 ∘ x1))"
#guard bracket (reverse (split 2 (ofTree swap) leftFold)) 5 ==
  "(((s ∘ (x3 ∘ x4)) ∘ (x1 ∘ x2)) ∘ x0)"
#guard bracket (ofTree twoStarts) 2 == "((s ∘ x1) ∘ (x0 ∘ s))"
-- Blocks of 4, 4 and 3 entries, lanes of 2, 2 and 1, and `halving` over the start value and the
-- three blocks.
#guard bracket (split 4 (stride 2 (ofTree swap) pairwise) halving) 11 ==
  "((s ∘ ((x6 ∘ x4) ∘ (x7 ∘ x5))) ∘ (((x2 ∘ x0) ∘ (x3 ∘ x1)) ∘ ((x10 ∘ x8) ∘ x9)))"

#guard (List.range 41).all fun n =>
  [split 3 (ofTree swap) leftFold, stride 4 (ofTree swap) pairwise,
    split 5 (stride 2 leftFold (ofTree swap)) halving, reverse (split 3 (ofTree swap) leftFold),
    ofTree twoStarts, split 4 (reverse (ofTree swap)) (stride 3 halving (ofTree twoStarts))].all
    fun order => bracket order n == bracketTree order n

/--
info: (split 1000000 leftFold leftFold) over 65537 entries
tree: 65538 leaves, shown up to 33
depth: 65537, depthBound: 1000000
covers: yes
(1 + u)^65537 - 1, rounded up:
  binary16 (u = 2^-11): 7.84e13
  bfloat16 (u = 2^-8): 9.22e110
  binary32 (u = 2^-24): 3.92e-3
  binary64 (u = 2^-53): 7.28e-12
-/
#guard_msgs in
#reduce_order (split 1000000 leftFold leftFold) 65537

/--
info: (ofTree twoStarts) over 2 entries
tree: ((s ∘ x₁) ∘ (x₀ ∘ s))
depth: 2, depthBound: 2
covers: no, the start value is a leaf 2 times
(1 + u)^2 - 1, rounded up:
  binary16 (u = 2^-11): 9.77e-4
  bfloat16 (u = 2^-8): 7.83e-3
  binary32 (u = 2^-24): 1.20e-7
  binary64 (u = 2^-53): 2.23e-16
-/
#guard_msgs in
#reduce_order (ofTree twoStarts) 2

/--
error: reduce_order: the tree of split 1000000 leftFold leftFold over 65537 entries has depth
65537, above 65536
-/
#guard_msgs (whitespace := lax) in
example : ((split 1000000 leftFold leftFold).tree 65537).depth ≤ 65536 := by
  reduce_order

/--
error: reduce_order: ofTree twoStarts does not cover 2 entries: its tree has the start value as a
leaf 2 times
-/
#guard_msgs (whitespace := lax) in
example : (ofTree twoStarts).Covers 2 := by
  reduce_order

end TorchLeanTest.Tensor.ReduceOrder

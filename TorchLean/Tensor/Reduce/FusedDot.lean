/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Blocked
public import FloatLib.Numerics.Reduction.Error
public import TorchLean.Tensor.Reduce.Schedule
public import TorchLean.Tensor.Reduce.TreeError

import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Error bounds for dot products with fused multiply-add

A dot product computed with fused multiply-add forms each product inside the step that adds it,
`fma x y z = x · y + z` with one rounding. This module bounds the rounding error of such a dot
product computed in any order in which no step combines two products still to be formed, and
applies the bound to FloatLib's blocked dot product.

## Example

```lean
import TorchLean.Tensor.Reduce.FusedDot

open TorchLean.FusedDot

-- The dot product of `a = (1, 2, 3, 4, 5)` and `b = (1, 1, 1, 1, 1)` in blocks of 2: a chain of
-- fused multiply-adds from 0 in each block, then the three block sums from left to right.
def a (k : Nat) : Int := k + 1
def b (_ : Nat) : Int := 1

#eval kernelTree 0 a b 2 5 none
#eval (kernelTree 0 a b 2 5 none).eval (step (fun x y z => x * y + z) (· + ·) 0) id
-- The depth `d` and the count of nodes `n` of the bound below: (4, 7).
#eval ((kernelTree 0 a b 2 5 none).depth, (kernelTree 0 a b 2 5 none).nodeCount)
```

## The bound

The order of the computation is a `ReductionTree` whose leaves are its operands (`Operand`): a
value, or a pair whose product is still to be formed. The step `step fma add zero` adds two
values, takes the fused multiply-add of a pair onto a value, and combines two pairs by two fused
multiply-adds from `zero`.

`abs_eval_sub_le` bounds the error of any such tree over any type of values read as reals by `r`.
When the fused multiply-add has the local error `u · (|x · y| + |z|) + η` and the addition the
local error `u · (|x| + |y|) + η` wherever their result satisfies a predicate `ok` (for floating
point, that it is finite), and no node of the tree combines two pairs, the result is within

  `((1 + u)^d - 1) · S + n · (1 + u)^d · η`

of the exact sum, `d` the depth of the tree, `n` its count of nodes and `S` the sum over its
leaves of `|x|` for a value `x` and `|x · y|` for a pair. Only the result needs to satisfy `ok`:
the premises on the operations carry it down to every step.

FloatLib's `BlockedDot.kernelEntry`, the dot product over `K` terms in blocks of width `w`, a chain
of fused multiply-adds from `zero` in each block and the block partials added from left to right,
is such a tree (`kernelTree`, `eval_kernelTree`). Its depth is at most `⌈K / w⌉ + w` and it has at
most `K + ⌈K / w⌉` nodes, so `abs_kernelEntry_sub_le` bounds it, for `w > 0`, against the exact
`s + Σ aₖ bₖ`, `s` the optional start value, or `0` without one.

The facts about trees this uses hold for any tree, step and type of values. They are in
`TorchLean.ReductionTree`. In `TorchLean/Tensor/Reduce/TreeError.lean`: a property of results that
a step has only when both operands have it holds at every node of a tree whose result has it
(`allNodes_of_eval`), the nodes of a left chain (`allNodes_leftChain`), and the bound by the depth
of FloatLib's `mixedBudget`, the local errors of a tree carried through its steps
(`mixedBudget_le_depth`). In `TorchLean/Tensor/Reduce/Schedule.lean`: the nodes of a substitution
(`allNodes_bind`, `nodeCount_bind`).

## Verifying a kernel

A kernel that computes a dot product with fused multiply-add in some order of its own is verified
in three steps:

1. Write its order as a tree over `Operand β`, with the pairs `.inr (a k, b k)` at the leaves and
   `.inl zero`, or `.inl start`, where an accumulator starts. Substitution
   (`TorchLean.ReductionTree.bind`) and the schedules of `TorchLean.ReductionSchedule` build it
   from the kernel's loops; `kernelTree` is an example.
2. Prove that the kernel computes the value of the tree under `step fma add zero` by unfolding its
   loops, as `eval_kernelTree` does for `kernelEntry`, and that no node combines two pairs, as
   `allNodes_kernelTree` does.
3. Apply `abs_eval_sub_le`, reading the exact sum with `ReductionTree.eval_add_eq_sum` or as
   `eval_add_kernelTree` does, and bound the depth and the count of nodes.

`TorchLean.IEEE754.abs_kernelEntry_sub_le` is the bound of `kernelEntry` for IEEE 754 fused
multiply-add and addition at every format.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
- P. Blanchard, N. J. Higham, T. Mary, *A class of fast and accurate summation algorithms*,
  SIAM J. Sci. Comput. 42(3), A1541–A1557, 2020, DOI 10.1137/19M1257780: blocked summation.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open FloatLib.Numerics.BlockedDot (blockCount blockDot blockPartial kernelEntry kernelEntry_eq_sum)

namespace TorchLean.FusedDot

variable {α β : Type*}

/-! ## Trees of fused multiply-adds -/

/-- An operand of a dot product computed with fused multiply-add: a value of the carrier (`inl`),
or a pair whose product is still to be formed (`inr`). -/
abbrev Operand (β : Type*) := β ⊕ (β × β)

/-- The step of a dot product computed with `fma x y z = x · y + z`, its addition `add` and its
zero: two values are added, a pair and a value give the fused multiply-add of the pair onto the
value, and two pairs give the second pair's fused multiply-add onto the first pair's from `zero`.
The result is a value. -/
def step (fma : β → β → β → β) (add : β → β → β) (zero : β) : Operand β → Operand β → Operand β
  | .inl x, .inl y => .inl (add x y)
  | .inl acc, .inr (x, y) => .inl (fma x y acc)
  | .inr (x, y), .inl acc => .inl (fma x y acc)
  | .inr (x, y), .inr (x', y') => .inl (fma x' y' (fma x y zero))

/-- The result of a step is a value. -/
@[simp] theorem isLeft_step (fma : β → β → β → β) (add : β → β → β) (zero : β)
    (x y : Operand β) : (step fma add zero x y).isLeft = true := by
  rcases x with _ | ⟨_, _⟩ <;> rcases y with _ | ⟨_, _⟩ <;> rfl

/-- The real reading of an operand under the reading `r` of the carrier: a pair reads as the
product of the readings of its entries. -/
noncomputable def toReal (r : β → ℝ) : Operand β → ℝ
  | .inl x => r x
  | .inr (x, y) => r x * r y

/-- Every entry of the operand satisfies `ok`. -/
def AllEntries (ok : β → Prop) : Operand β → Prop
  | .inl x => ok x
  | .inr (x, y) => ok x ∧ ok y

/-- The error of a dot product computed with fused multiply-add in the order of a tree.

The operations have the local errors `u · (|x · y| + |z|) + η` and `u · (|x| + |y|) + η` wherever
their result satisfies `ok`, which then holds at their operands (for floating point, `ok` is
finiteness, which a finite result forces on its operands). When no node of the tree combines two
pairs and the result satisfies `ok`, the result is within
`((1 + u)^d - 1) · Σ |xᵢ| + n · (1 + u)^d · η` of the exact sum of the leaves, `xᵢ` the readings
of the leaves, `d` the depth of the tree and `n` its count of nodes. -/
theorem abs_eval_sub_le (t : ReductionTree α) (fma : β → β → β → β) (add : β → β → β)
    (zero : β) (value : α → Operand β) (r : β → ℝ) (ok : β → Prop) {u η : ℝ} (hu : 0 ≤ u)
    (hη : 0 ≤ η)
    (hfma : ∀ x y z, ok (fma x y z) → ok x ∧ ok y ∧ ok z ∧
      |r (fma x y z) - (r x * r y + r z)| ≤ u * (|r x * r y| + |r z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ u * (|r x| + |r y|) + η)
    (hshape : t.AllNodes (step fma add zero) value fun x y => x.isLeft ∨ y.isLeft)
    (hfinite : AllEntries ok (t.eval (step fma add zero) value)) :
    |toReal r (t.eval (step fma add zero) value) - t.eval (· + ·) (toReal r ∘ value)| ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs (toReal r ∘ value) +
        t.nodeCount * (1 + u) ^ t.depth * η := by
  have hstep : ∀ x y, AllEntries ok (step fma add zero x y) →
      AllEntries ok x ∧ AllEntries ok y := by
    rintro (x | ⟨x₁, x₂⟩) (y | ⟨y₁, y₂⟩) h
    · exact ⟨(hadd x y h).1, (hadd x y h).2.1⟩
    · obtain ⟨h₁, h₂, h₃, -⟩ := hfma y₁ y₂ x h
      exact ⟨h₃, h₁, h₂⟩
    · obtain ⟨h₁, h₂, h₃, -⟩ := hfma x₁ x₂ y h
      exact ⟨⟨h₁, h₂⟩, h₃⟩
    · obtain ⟨h₁, h₂, h₃, -⟩ := hfma y₁ y₂ _ h
      obtain ⟨h₄, h₅, -⟩ := hfma x₁ x₂ zero h₃
      exact ⟨⟨h₄, h₅⟩, h₁, h₂⟩
  have hlocal : t.AllNodes (step fma add zero) value fun x y =>
      |toReal r (step fma add zero x y) - (toReal r x + toReal r y)| ≤
        u * (|toReal r x| + |toReal r y|) + η := by
    refine TorchLean.ReductionTree.allNodes_imp₂ ?_ hshape
      (TorchLean.ReductionTree.allNodes_of_eval hstep hfinite)
    rintro (x | ⟨x₁, x₂⟩) (y | ⟨y₁, y₂⟩) hxy h
    · exact (hadd x y h).2.2
    · have hbound := (hfma y₁ y₂ x h).2.2.2
      simp only [step, toReal]
      rw [add_comm (r x), add_comm |r x|]
      exact hbound
    · exact (hfma x₁ x₂ y h).2.2.2
    · simp at hxy
  exact (t.abs_eval_sub_exact_le_mixedBudget _ value (toReal r) u η hu hlocal).trans
    (TorchLean.ReductionTree.mixedBudget_le_depth _ hu hη t)

/-! ## The blocked dot product -/

/-- The tree of a chain of fused multiply-adds from `zero` over the terms `[lo, hi)`. -/
def dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) : ReductionTree (Operand β) :=
  .leftChain (.inl zero) ((List.range' lo (hi - lo)).map fun k => .inr (a k, b k))

/-- The tree of block `u` of width `w` over `K` terms: the terms `[u w, min ((u + 1) w, K))`. -/
def blockTree (zero : β) (a b : ℕ → β) (w K u : ℕ) : ReductionTree (Operand β) :=
  dotTree zero a b (u * w) (min ((u + 1) * w) K)

/-- The tree of `BlockedDot.kernelEntry`: the block trees substituted into the chain over the
blocks, which starts from the first block, or from `start` when there is one. -/
def kernelTree (zero : β) (a b : ℕ → β) (w K : ℕ) : Option β → ReductionTree (Operand β)
  | none => TorchLean.ReductionTree.bind (ReductionSchedule.chain (blockCount w K))
      fun u => blockTree zero a b w K u
  | some start => TorchLean.ReductionTree.bind
      (.leftChain none ((List.range' 0 (blockCount w K)).map some))
      fun i => i.elim (.leaf (.inl start)) fun u => blockTree zero a b w K u

/-- The chain of fused multiply-adds is `BlockedDot.blockDot`. -/
theorem eval_dotTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (lo hi : ℕ) :
    (dotTree zero a b lo hi).eval (step fma add zero) id = .inl (blockDot fma zero a b lo hi) := by
  rw [dotTree, ReductionTree.eval_leftChain, List.foldl_map, blockDot]
  exact List.foldl_hom Sum.inl fun _ _ => rfl

/-- The tree of `kernelEntry` computes `kernelEntry`. -/
theorem eval_kernelTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).eval (step fma add zero) id =
      .inl (kernelEntry fma add zero a b w K start) := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).eval (step fma add zero) id =
      .inl (blockPartial fma zero a b w K u) := eval_dotTree fma add zero a b _ _
  cases start with
  | none =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionSchedule.chain,
      ReductionTree.eval_leftChain, hblock, kernelEntry]
    exact List.foldl_hom Sum.inl fun _ _ => rfl
  | some start =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionTree.eval_leftChain,
      List.foldl_map, Option.elim_none, Option.elim_some, hblock, ReductionTree.eval, id_eq,
      kernelEntry]
    exact List.foldl_hom Sum.inl fun _ _ => rfl

/-- Under an addition, a chain of fused multiply-adds whose zero reads as `0` and whose pairs read
as products is the chain of exact multiply-adds of the readings. -/
theorem eval_add_dotTree {R : Type*} [AddCommMonoid R] [Mul R] (zero : β) (a b : ℕ → β)
    (lo hi : ℕ) (g : Operand β → R) (p q : ℕ → R) (hzero : g (.inl zero) = 0)
    (hpair : ∀ k, g (.inr (a k, b k)) = p k * q k) :
    (dotTree zero a b lo hi).eval (· + ·) g = blockDot (fun x y z => x * y + z) 0 p q lo hi := by
  rw [dotTree, ReductionTree.eval_leftChain, List.foldl_map, blockDot, hzero]
  exact List.foldl_ext _ _ _ fun acc k _ => by rw [hpair, add_comm]

/-- Under an addition, the tree of `kernelEntry`, its zero reading as `0` and its pairs as
products, is `kernelEntry` of the exact multiply-add over the readings. -/
theorem eval_add_kernelTree {R : Type*} [AddCommMonoid R] [Mul R] (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) (g : Operand β → R) (p q : ℕ → R) (hzero : g (.inl zero) = 0)
    (hpair : ∀ k, g (.inr (a k, b k)) = p k * q k) :
    (kernelTree zero a b w K start).eval (· + ·) g =
      kernelEntry (fun x y z => x * y + z) (· + ·) 0 p q w K (start.map fun s => g (.inl s)) := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).eval (· + ·) g =
      blockPartial (fun x y z => x * y + z) 0 p q w K u :=
    eval_add_dotTree zero a b _ _ g p q hzero hpair
  cases start with
  | none =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionSchedule.chain,
      ReductionTree.eval_leftChain, hblock, Option.map_none, kernelEntry]
  | some start =>
    simp only [kernelTree, TorchLean.ReductionTree.eval_bind, ReductionTree.eval_leftChain,
      List.foldl_map, Option.elim_none, Option.elim_some, hblock, ReductionTree.eval,
      Option.map_some, kernelEntry]

/-- A chain over `[lo, hi)` is `hi - lo` steps deep. -/
theorem depth_dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) :
    (dotTree zero a b lo hi).depth = hi - lo := by
  rw [dotTree, ReductionTree.depth_leftChain, List.length_map, List.length_range']

/-- A chain over `[lo, hi)` has `hi - lo` nodes. -/
theorem nodeCount_dotTree (zero : β) (a b : ℕ → β) (lo hi : ℕ) :
    (dotTree zero a b lo hi).nodeCount = hi - lo := by
  rw [dotTree, ReductionTree.nodeCount_leftChain, List.length_map, List.length_range']

/-- The tree of `kernelEntry` is at most `⌈K / w⌉ + w` steps deep. -/
theorem depth_kernelTree_le (zero : β) (a b : ℕ → β) (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).depth ≤ blockCount w K + w := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).depth ≤ w := by
    rw [blockTree, depth_dotTree, Nat.add_mul, Nat.one_mul]
    have := Nat.min_le_left (u * w + w) K
    omega
  cases start with
  | none =>
    refine (TorchLean.ReductionTree.depth_bind_le _ _ (d := w) fun u _ => hblock u).trans ?_
    rw [ReductionSchedule.depth_chain]
    omega
  | some start =>
    refine (TorchLean.ReductionTree.depth_bind_le _ _ (d := w) ?_).trans ?_
    · rintro (_ | u) _
      · simp [ReductionTree.depth]
      · exact hblock u
    · rw [ReductionTree.depth_leftChain, List.length_map, List.length_range']

private theorem sum_blockLength (w K n : ℕ) :
    ((List.range n).map fun u => min ((u + 1) * w) K - u * w).sum = min (n * w) K := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, Nat.add_mul,
      Nat.one_mul]
    omega

/-- The tree of `kernelEntry` has at most `K + ⌈K / w⌉` nodes: one for each term and one for each
block partial added. -/
theorem nodeCount_kernelTree_le (zero : β) (a b : ℕ → β) (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).nodeCount ≤ K + blockCount w K := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).nodeCount = min ((u + 1) * w) K - u * w :=
    nodeCount_dotTree zero a b _ _
  cases start with
  | none =>
    have hleaves : (ReductionSchedule.chain (blockCount w K)).leaves =
        List.range (blockCount w K - 1 + 1) := by
      simp only [ReductionSchedule.chain, ReductionTree.leaves_leftChain]
      rw [List.range_eq_range', List.range'_succ, Nat.zero_add]
    have hcount : (ReductionSchedule.chain (blockCount w K)).nodeCount = blockCount w K - 1 := by
      simp only [ReductionSchedule.chain, ReductionTree.nodeCount_leftChain, List.length_range']
    rw [kernelTree, TorchLean.ReductionTree.nodeCount_bind, hleaves, hcount]
    simp only [hblock]
    rw [sum_blockLength]
    have := Nat.min_le_right ((blockCount w K - 1 + 1) * w) K
    omega
  | some start =>
    rw [kernelTree, TorchLean.ReductionTree.nodeCount_bind, ReductionTree.nodeCount_leftChain,
      ReductionTree.leaves_leftChain]
    simp only [List.map_cons, List.map_map, List.sum_cons, List.length_map, List.length_range,
      Function.comp_def, Option.elim_none, Option.elim_some, ReductionTree.nodeCount, hblock,
      ← List.range_eq_range', sum_blockLength]
    have := Nat.min_le_right (blockCount w K * w) K
    omega

/-- No node of the tree of `kernelEntry` combines two pairs: the left operand of every node is a
value. -/
theorem allNodes_kernelTree (fma : β → β → β → β) (add : β → β → β) (zero : β) (a b : ℕ → β)
    (w K : ℕ) (start : Option β) :
    (kernelTree zero a b w K start).AllNodes (step fma add zero) id fun x _ => x.isLeft := by
  have hblock (u : ℕ) : (blockTree zero a b w K u).AllNodes (step fma add zero) id
      fun x _ => x.isLeft :=
    TorchLean.ReductionTree.allNodes_leftChain _ _ rfl fun _ _ => isLeft_step _ _ _ _ _
  cases start with
  | none =>
    rw [kernelTree, TorchLean.ReductionTree.allNodes_bind]
    refine ⟨TorchLean.ReductionTree.allNodes_leftChain _ _ ?_ fun _ _ => isLeft_step _ _ _ _ _,
      fun u _ => hblock u⟩
    simp only [blockTree, eval_dotTree, Sum.isLeft_inl]
  | some start =>
    rw [kernelTree, TorchLean.ReductionTree.allNodes_bind]
    refine ⟨TorchLean.ReductionTree.allNodes_leftChain _ _ rfl fun _ _ => isLeft_step _ _ _ _ _,
      ?_⟩
    rintro (_ | u) _
    · trivial
    · exact hblock u

/-- The error of `BlockedDot.kernelEntry` against the exact dot product, for a fused multiply-add
and an addition with the local errors `u · (|x · y| + |z|) + η` and `u · (|x| + |y|) + η` wherever
their result satisfies `ok`, which then holds at their operands, and a zero that reads as `0`.
When the entry satisfies `ok`, it is within
`((1 + u)^(⌈K / w⌉ + w) - 1) · (|s| + Σ |aₖ| |bₖ|) + (K + ⌈K / w⌉) · (1 + u)^(⌈K / w⌉ + w) · η`
of `s + Σ aₖ bₖ`, `s` the reading of the start value, or `0` without one. -/
theorem abs_kernelEntry_sub_le (fma : β → β → β → β) (add : β → β → β) (zero : β)
    (a b : ℕ → β) {w : ℕ} (hw : 0 < w) (K : ℕ) (start : Option β) (r : β → ℝ) (ok : β → Prop)
    {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (hfma : ∀ x y z, ok (fma x y z) → ok x ∧ ok y ∧ ok z ∧
      |r (fma x y z) - (r x * r y + r z)| ≤ u * (|r x * r y| + |r z|) + η)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ u * (|r x| + |r y|) + η)
    (hzero : r zero = 0) (hfinite : ok (kernelEntry fma add zero a b w K start)) :
    |r (kernelEntry fma add zero a b w K start) -
        ((start.map r).getD 0 + ∑ k ∈ Finset.range K, r (a k) * r (b k))| ≤
      ((1 + u) ^ (blockCount w K + w) - 1) *
          ((start.map fun s => |r s|).getD 0 + ∑ k ∈ Finset.range K, |r (a k)| * |r (b k)|) +
        (K + blockCount w K) * (1 + u) ^ (blockCount w K + w) * η := by
  have heval := eval_kernelTree fma add zero a b w K start
  have hmain := abs_eval_sub_le (kernelTree zero a b w K start) fma add zero id r ok hu hη hfma
    hadd (TorchLean.ReductionTree.allNodes_imp₂ (fun _ _ h _ => .inl h)
      (allNodes_kernelTree fma add zero a b w K start)
      (allNodes_kernelTree fma add zero a b w K start)) (by rw [heval]; exact hfinite)
  rw [heval] at hmain
  have hexact : (kernelTree zero a b w K start).eval (· + ·) (toReal r ∘ id) =
      (start.map r).getD 0 + ∑ k ∈ Finset.range K, r (a k) * r (b k) :=
    (eval_add_kernelTree zero a b w K start _ (fun k => r (a k)) (fun k => r (b k)) hzero
      fun _ => rfl).trans (kernelEntry_eq_sum _ _ w K hw _)
  have habs : (kernelTree zero a b w K start).sumAbs (toReal r ∘ id) =
      (start.map fun s => |r s|).getD 0 + ∑ k ∈ Finset.range K, |r (a k)| * |r (b k)| :=
    (eval_add_kernelTree zero a b w K start _ (fun k => |r (a k)|) (fun k => |r (b k)|)
      (by simp [toReal, hzero]) fun k => abs_mul (r (a k)) (r (b k))).trans
      (kernelEntry_eq_sum _ _ w K hw _)
  have hS := (kernelTree zero a b w K start).sumAbs_nonneg (toReal r ∘ id)
  have hpow : (1 + u) ^ (kernelTree zero a b w K start).depth ≤
      (1 + u) ^ (blockCount w K + w) :=
    pow_le_pow_right₀ (le_add_of_nonneg_right hu) (depth_kernelTree_le zero a b w K start)
  have hN : ((kernelTree zero a b w K start).nodeCount : ℝ) ≤ K + blockCount w K := by
    exact_mod_cast nodeCount_kernelTree_le zero a b w K start
  rw [← hexact, ← habs]
  exact hmain.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hpow 1) hS)
    (mul_le_mul_of_nonneg_right (mul_le_mul hN hpow (by positivity) (by positivity)) hη))

end TorchLean.FusedDot

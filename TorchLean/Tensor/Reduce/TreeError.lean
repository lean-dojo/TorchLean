/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Error

import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# The rounding error of a reduction tree by its depth

Facts about FloatLib's `ReductionTree` that hold for any tree, any step and any carrier read by a
real function `r`. They build on FloatLib's per-node bound
(`ReductionTree.abs_eval_sub_exact_le_mixedBudget`):

- `allNodes_of_eval`: a property of results that a step's result has only when both operands have
  it holds at both operands of every node of a tree whose result has it, and
  `forall_leaves_of_eval` at every leaf. For floating point the property is finiteness: a finite
  result has finite operands at every step.
- `allNodes_imp₂` combines two properties at every node, and `allNodes_leftChain` gives one at
  the nodes of a left chain.
- `mixedBudget_le_depth`: FloatLib's mixed error budget of a tree is at most
  `((1 + u)^d - 1) · Σ |xᵢ| + n · (1 + u)^d · η`, `d` the depth of the tree and `n` its count of
  nodes.
- `abs_eval_sub_le`: a sum over any tree, with an addition whose local error is
  `v · (|x| + |y|) + ε` wherever its result satisfies a predicate `ok`, is within
  `((1 + v)^d - 1) · Σ |xᵢ| + n · (1 + v)^d · ε` of the exact sum when the result satisfies `ok`.

## Verifying a kernel

To bound a sum that a kernel computes in an order of its own:

1. Write the order as a `ReductionTree`, for instance through the schedules of
   `TorchLean.ReductionSchedule`, and prove that the kernel computes the value of the tree under
   its addition.
2. Prove the local error of the addition wherever its result satisfies `ok`, with the operands
   satisfying `ok` there too; for IEEE 754 formats, with `ok` finiteness, both are in FloatLib.
3. Apply `abs_eval_sub_le`, reading the exact sum with `ReductionTree.eval_add_eq_sum`, and bound
   the depth of the tree.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.ReductionTree

variable {α β : Type*}

/-- A property of results that a step's result has only when both operands have it holds at both
operands of every node of a tree whose result has it. -/
theorem allNodes_of_eval {combine : β → β → β} {value : α → β} {P : β → Prop}
    (h : ∀ x y, P (combine x y) → P x ∧ P y) {t : ReductionTree α}
    (ht : P (t.eval combine value)) :
    t.AllNodes combine value fun x y => P (combine x y) := by
  induction t with
  | leaf _ => trivial
  | node a b ha hb =>
    simp only [ReductionTree.eval] at ht
    exact ⟨ha (h _ _ ht).1, hb (h _ _ ht).2, ht⟩

/-- Two properties at every node give every property that they imply together. -/
theorem allNodes_imp₂ {combine : β → β → β} {value : α → β} {p q s : β → β → Prop}
    (h : ∀ x y, p x y → q x y → s x y) {t : ReductionTree α}
    (hp : t.AllNodes combine value p) (hq : t.AllNodes combine value q) :
    t.AllNodes combine value s := by
  induction t with
  | leaf _ => trivial
  | node a b ha hb => exact ⟨ha hp.1 hq.1, hb hp.2.1 hq.2.1, h _ _ hp.2.2 hq.2.2⟩

/-- When the start value and the result of every step have a property, the left operand of every
node of a left chain has it. -/
theorem allNodes_leftChain {combine : β → β → β} {value : α → β} {Q : β → Prop}
    (init : α) (inputs : List α) (hinit : Q (value init)) (hcombine : ∀ x y, Q (combine x y)) :
    (ReductionTree.leftChain init inputs).AllNodes combine value fun x _ => Q x := by
  have h : ∀ tree : ReductionTree α, tree.AllNodes combine value (fun x _ => Q x) →
      Q (tree.eval combine value) →
      (inputs.foldl (fun tree input => .node tree (.leaf input)) tree).AllNodes combine value
        fun x _ => Q x := by
    induction inputs with
    | nil => intro tree htree _; exact htree
    | cons input rest ih =>
      intro tree htree hq
      rw [List.foldl_cons]
      exact ih _ ⟨htree, trivial, hq⟩ (hcombine _ _)
  exact h (.leaf init) trivial hinit

/-- The mixed error budget of a tree is at most `((1 + u)^d - 1) · Σ |xᵢ| + n · (1 + u)^d · η`, `d`
the depth of the tree and `n` its count of nodes: each local error passes through at most `d`
steps, each of which scales it by at most `1 + u`. -/
theorem mixedBudget_le_depth (value : α → ℝ) {u η : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η)
    (t : ReductionTree α) :
    t.mixedBudget value u η ≤
      ((1 + u) ^ t.depth - 1) * t.sumAbs value + t.nodeCount * (1 + u) ^ t.depth * η := by
  induction t with
  | leaf x => simp [ReductionTree.mixedBudget, ReductionTree.depth, ReductionTree.nodeCount]
  | node a b ha hb =>
    obtain ⟨g, hg⟩ : ∃ g, g = (1 + u) ^ max a.depth b.depth := ⟨_, rfl⟩
    have hbase : 1 ≤ 1 + u := le_add_of_nonneg_right hu
    have hga : (1 + u) ^ a.depth ≤ g := hg ▸ pow_le_pow_right₀ hbase (le_max_left _ _)
    have hgb : (1 + u) ^ b.depth ≤ g := hg ▸ pow_le_pow_right₀ hbase (le_max_right _ _)
    have hg1 : 1 ≤ g * (1 + u) := hg ▸ one_le_mul_of_one_le_of_one_le (one_le_pow₀ hbase) hbase
    have hA := a.sumAbs_nonneg value
    have hB := b.sumAbs_nonneg value
    have ha' : a.mixedBudget value u η ≤ (g - 1) * a.sumAbs value + a.nodeCount * g * η :=
      ha.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hga 1) hA)
        (by gcongr))
    have hb' : b.mixedBudget value u η ≤ (g - 1) * b.sumAbs value + b.nodeCount * g * η :=
      hb.trans (add_le_add (mul_le_mul_of_nonneg_right (sub_le_sub_right hgb 1) hB)
        (by gcongr))
    have h1 := mul_le_mul_of_nonneg_left (add_le_add ha' hb') (by linarith : 0 ≤ 1 + u)
    have h2 := mul_le_mul_of_nonneg_left
      (add_le_add (a.abs_eval_add_le_sumAbs value) (b.abs_eval_add_le_sumAbs value)) hu
    have h3 := mul_le_mul_of_nonneg_right hg1 hη
    change (1 + u) * (a.mixedBudget value u η + b.mixedBudget value u η) +
      u * (|a.eval (· + ·) value| + |b.eval (· + ·) value|) + η ≤
      ((1 + u) ^ (max a.depth b.depth + 1) - 1) * (a.sumAbs value + b.sumAbs value) +
        ((a.nodeCount + b.nodeCount + 1 : ℕ) : ℝ) * (1 + u) ^ (max a.depth b.depth + 1) * η
    rw [pow_succ, ← hg]
    push_cast
    nlinarith

/-- A property of results that a step has only when both its operands have it holds at every leaf
of a tree whose result has it. -/
theorem forall_leaves_of_eval {combine : β → β → β} {value : α → β} {P : β → Prop}
    (h : ∀ x y, P (combine x y) → P x ∧ P y) {t : ReductionTree α}
    (ht : P (t.eval combine value)) : ∀ a ∈ t.leaves, P (value a) := by
  induction t with
  | leaf _ => simpa [ReductionTree.leaves, ReductionTree.eval] using ht
  | node a b ha hb =>
    simp only [ReductionTree.eval] at ht
    intro x hx
    simp only [ReductionTree.leaves, List.mem_append] at hx
    exact hx.elim (ha (h _ _ ht).1 x) (hb (h _ _ ht).2 x)

/-- A sum over any tree, with an addition whose local error is `v · (|x| + |y|) + ε` wherever its
result satisfies `ok`, is within `((1 + v)^d - 1) · Σ |xᵢ| + m (1 + v)^d · ε` of the exact sum when
the result satisfies `ok`, `d` the depth of the tree and `m` its count of additions. -/
theorem abs_eval_sub_le (t : ReductionTree α) (add : β → β → β) (value : α → β) (r : β → ℝ)
    (ok : β → Prop) {v ε : ℝ} (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hadd : ∀ x y, ok (add x y) → ok x ∧ ok y ∧
      |r (add x y) - (r x + r y)| ≤ v * (|r x| + |r y|) + ε)
    (hfinite : ok (t.eval add value)) :
    |r (t.eval add value) - t.eval (· + ·) (r ∘ value)| ≤
      ((1 + v) ^ t.depth - 1) * t.sumAbs (r ∘ value) + t.nodeCount * (1 + v) ^ t.depth * ε := by
  have hlocal : t.AllNodes add value fun x y =>
      |r (add x y) - (r x + r y)| ≤ v * (|r x| + |r y|) + ε :=
    have hok := allNodes_of_eval (fun x y h => ⟨(hadd x y h).1, (hadd x y h).2.1⟩) hfinite
    allNodes_imp₂ (fun x y h _ => (hadd x y h).2.2) hok hok
  exact (t.abs_eval_sub_exact_le_mixedBudget add value r v ε hv hlocal).trans
    (mixedBudget_le_depth _ hv hε t)

end TorchLean.ReductionTree

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Tree
public import Mathlib.Data.List.Nodup
public import Mathlib.Data.List.Perm.Subperm
public import Mathlib.Data.Nat.Log
public import Mathlib.Data.Nat.ModEq

/-!
# Reduction schedules

A kernel that sums many entries picks an order for its additions, and the rounding error of the
sum depends on that order. A `ReductionSchedule` writes the order down: for every count `m` of
entries, a FloatLib `ReductionTree ℕ` meant to be over the positions `0, …, m - 1`. Any such
function is a schedule, also one whose tree misses or repeats a position; `CoversAt m` states that
its tree over `m` entries has each position as a leaf once. This module gives the common schedules
and the ways to compose them, and proves what an error bound needs of them: the counts they cover,
and how deep their trees are.

## Example

```lean
import TorchLean.Tensor.Reduce.Schedule

open TorchLean (ReductionSchedule)

-- The tree of 5 entries in 2 lanes, each lane a loop, the lane sums paired by `halving`:
-- lane 0 holds the entries 0, 2 and 4, lane 1 the entries 1 and 3.
#eval ReductionSchedule.stride 2 .chain .halving 5

-- Its depth over 100 entries in 32 lanes: 8.
#eval (ReductionSchedule.stride 32 .chain .halving 100).depth

-- The schedule reads each of 100 entries once.
example : (ReductionSchedule.stride 32 .chain .halving).CoversAt 100 := by decide +kernel
```

## Schedules

The trees are over positions. `ReductionTree.map` relabels them to any index type, such as the
entries of a tensor or `Fin m`, and `ReductionTree.eval` runs them with any step over any type of
values. A schedule is only the shape of the computation: the same term describes an exact sum, a
rounded sum, or a kernel that a proof shows equal to one of them.

The schedules and combinators, in namespace `TorchLean.ReductionSchedule`:

- `chain`: one entry at a time from the first, `((x₀ ∘ x₁) ∘ x₂) ∘ ⋯`, the tree of a loop.
- `pairwise`: the balanced tree, the first `⌊m / 2⌋` entries on the left.
- `halving`: entry `i` combined with entry `i + half m`, `half m` the largest power of two below
  `m`, and the results by the same rule: the tree of a loop over a power-of-two count of partial
  results that combines the first half with the second at each step, with the entries from `m` on
  left out. It is lanes of at most two entries (`halving_eq_stride`).
- `split w inner outer`: blocks of `w` consecutive entries, each block by `inner` over its own
  entries, then the block results by `outer`.
- `stride l inner outer`: `l` lanes, lane `j` holding the entries `j, j + l, j + 2l, …`, each
  lane by `inner`, then the lane results by `outer`.
- `rotate k s` is the order of a loop that starts at entry `k % m` and wraps around past the last
  entry: position `i` of `s` reads entry `(i + k) % m`. `reverse s` reads the entries in reverse
  order, as a loop with a negative increment.

A width or lane count `0` is read as `1`, so every term is a schedule at every count.
`TorchLean.ReductionTree.bind` puts a tree at each leaf of a tree. The combinators are such
substitutions, and `leaves_bind`, `eval_bind` and `depth_bind_le` are the facts they are proved
from.

## What is proved

A schedule `CoversAt` `m` entries when its tree over them has each position as a leaf once
(decidable), and `Covers` when it covers every positive count. `chain`, `pairwise` and `halving`
cover every positive count; `split` and `stride` cover `m` entries when `inner` covers every
positive count and `outer` covers the count of blocks or lanes (`covers_split`, `covers_stride`); a
rotation or a reversal covers what its schedule covers. The depth, which bounds the rounding error,
composes: `depth_chain` is `m - 1`, `depth_pairwise_le` and `depth_halving_le` are `⌈log₂ m⌉`, and
`depth_split_le` and `depth_stride_le` bound a composition by the depth of `outer` at the count of
blocks or lanes plus a bound on the depth of `inner` at every count up to the width or the longest
lane length: a block or lane can be shorter than that, and `inner` can be deeper there.

Each schedule also has an evaluation that builds no tree (`eval_chain`, `eval_bisect`,
`eval_halving`, `eval_split`, `eval_stride`): a loop for the chain, a recursion for the balanced
tree and the halving, and the inner evaluation inside the outer one for blocks and lanes.

Two trees equal up to the order of the children of their nodes (`ReductionTree.SwapEquiv`, an
equivalence decided by `ReductionTree.swapEq`) give the same result under every commutative step
(`SwapEquiv.eval_eq`). IEEE 754 addition is commutative except in the NaN that two NaN operands
produce, which takes its sign and payload from one of them. So where values have a single NaN, its
sign included, a kernel that combines its partial results with the operands in the other order
computes the same bits as the schedule.

## Verifying a kernel

A kernel that sums `m > 0` entries in 32 lanes, lane `j` adding the entries `j, j + 32, …` in a
loop from its first entry, and then combines the sums of the `min 32 m` lanes that hold an entry
(`laneCount 32 m`) as `halving` does, has the schedule `stride 32 chain halving`. That pairing,
while `n ≥ 2` sums are left, adds sum `i + half n` to sum `i` where there is one, `half n` the
largest power of two below `n`, and goes on with the first `half n` sums: 32 lane sums are paired
16 apart, then 8, 4, 2 and 1, and 6 are paired 4 apart, lanes 0 and 1 with lanes 4 and 5 while
lanes 2 and 3 wait, then 2 and 1 apart. A kernel whose lanes start from a zero, or whose empty lanes
add a zero to the pairing, runs another tree, with those zeros as leaves. To verify it:

1. Prove that the kernel computes `(stride 32 chain halving m).eval add x` from its loops, by
   unfolding them; `eval_stride`, `eval_chain` and `eval_halving` state that evaluation as the
   loops a kernel runs.
2. `covers_stride covers_chain (covers_halving _ h)` states that it reads each entry once, so in
   exact arithmetic it is the sum (`ReductionTree.eval_add_eq_sum`).
3. `depth_stride_le` with `depth_chain` and `depth_halving_le` bounds its depth by
   `⌈log₂ 32⌉ + ⌈m / 32⌉ - 1`, and FloatLib's `ReductionTree.abs_eval_sub_exact_le_depth` turns a
   depth `d` into the error bound `((1 + u) ^ d - 1) · Σ |xᵢ|` for any values read as reals with
   a relative error `u` per step.

`TorchLean.Tensor.ReduceOrder` names these schedules as finite data, so that the ordered tensor
operations take them as an argument.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
- P. Blanchard, N. J. Higham, T. Mary, *A class of fast and accurate summation algorithms*,
  SIAM J. Sci. Comput. 42(3), A1541–A1557, 2020, DOI 10.1137/19M1257780: blocked summation.
- E. Hallman, I. C. F. Ipsen, *Deterministic and probabilistic error bounds for floating point
  summation algorithms*, arXiv:2107.01604, 2021: bounds by the depth of the tree.
- P. Xie, Y. Gao, Y. Wang, J. Xue, *Revealing floating-point accumulation orders in
  software/hardware implementations*, arXiv:2411.00442, 2024: recovering a kernel's tree.
- ValidSDP, `libvalidsdp/fsum.v`: bounds on the rounding error of summation in any order.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.List

/-- A list without repeats whose members are the positions below `m` is a permutation of them. -/
theorem perm_range_of_nodup {l : List ℕ} {m : ℕ} (hl : l.Nodup) (hmem : ∀ x, x ∈ l ↔ x < m) :
    l.Perm (List.range m) :=
  (List.perm_ext_iff_of_nodup hl List.nodup_range).2 fun x => by simp [hmem]

/-- Concatenating lists `f k` over the positions `k < b`, in any order, gives the positions below
`m` once each when no `f k` repeats a position, `owner` sends the members of `f k` back to `k`, so
that no two of them share one, and together they hold the positions below `m`. -/
theorem perm_range_flatMap (owner : ℕ → ℕ) {l : List ℕ} {b m : ℕ} {f : ℕ → List ℕ}
    (hl : l.Perm (List.range b)) (hnodup : ∀ k < b, (f k).Nodup)
    (howner : ∀ k < b, ∀ x ∈ f k, owner x = k) (hmem : ∀ x, x < m ↔ ∃ k < b, x ∈ f k) :
    (l.flatMap f).Perm (List.range m) := by
  have hlt : ∀ {k}, k ∈ l ↔ k < b := fun {k} => by simpa using hl.mem_iff (a := k)
  refine perm_range_of_nodup ?_ fun x => ?_
  · refine List.nodup_flatMap.2 ⟨fun k hk => hnodup k (hlt.1 hk), ?_⟩
    refine (hl.nodup_iff.2 List.nodup_range).pairwise_of_forall_ne fun a ha c hc hac => ?_
    exact List.disjoint_left.2 fun x hxa hxc =>
      hac ((howner a (hlt.1 ha) x hxa).symm.trans (howner c (hlt.1 hc) x hxc))
  · rw [List.mem_flatMap, hmem]
    exact ⟨fun ⟨k, hk, hx⟩ => ⟨k, hlt.1 hk, hx⟩, fun ⟨k, hk, hx⟩ => ⟨k, hlt.2 hk, hx⟩⟩

end TorchLean.List

namespace TorchLean.ReductionTree

variable {α β γ : Type*}

/-! ## Substitution -/

/-- The tree `t` with each leaf `a` replaced by the tree `f a`. -/
def bind : ReductionTree α → (α → ReductionTree β) → ReductionTree β
  | .leaf a, f => f a
  | .node l r, f => .node (bind l f) (bind r f)

@[simp] theorem bind_leaf (a : α) (f : α → ReductionTree β) : bind (.leaf a) f = f a := rfl

@[simp] theorem bind_node (l r : ReductionTree α) (f : α → ReductionTree β) :
    bind (.node l r) f = .node (bind l f) (bind r f) := rfl

/-- The leaves of a substitution are the leaves of the substituted trees, in order. -/
theorem leaves_bind (t : ReductionTree α) (f : α → ReductionTree β) :
    (bind t f).leaves = t.leaves.flatMap fun a => (f a).leaves := by
  induction t with
  | leaf a => simp [ReductionTree.leaves]
  | node l r hl hr => simp [ReductionTree.leaves, hl, hr]

/-- Evaluating a substitution evaluates the substituted trees first. -/
theorem eval_bind (t : ReductionTree α) (f : α → ReductionTree β) (combine : γ → γ → γ)
    (value : β → γ) :
    (bind t f).eval combine value = t.eval combine fun a => (f a).eval combine value := by
  induction t with
  | leaf a => rfl
  | node l r hl hr => simp [ReductionTree.eval, hl, hr]

/-- Relabelling a substitution relabels the substituted trees. -/
theorem map_bind (t : ReductionTree α) (f : α → ReductionTree β) (g : β → γ) :
    (bind t f).map g = bind t fun a => (f a).map g := by
  induction t with
  | leaf a => rfl
  | node l r hl hr => simp [ReductionTree.map, hl, hr]

/-- Substituting into a relabelled tree substitutes at the old labels. -/
theorem bind_map (t : ReductionTree α) (g : α → β) (f : β → ReductionTree γ) :
    bind (t.map g) f = bind t (f ∘ g) := by
  induction t with
  | leaf a => rfl
  | node l r hl hr => simp [ReductionTree.map, hl, hr]

/-- Relabelling is substituting leaves. -/
theorem map_eq_bind (t : ReductionTree α) (g : α → β) : t.map g = bind t (.leaf ∘ g) := by
  induction t with
  | leaf a => rfl
  | node l r hl hr => simp [ReductionTree.map, hl, hr]

/-- Substitutions that agree at the leaves of the tree agree. -/
theorem bind_congr {t : ReductionTree α} {f g : α → ReductionTree β}
    (h : ∀ a ∈ t.leaves, f a = g a) : bind t f = bind t g := by
  induction t with
  | leaf a => exact h a (by simp [ReductionTree.leaves])
  | node l r hl hr =>
    simp only [ReductionTree.leaves, List.mem_append] at h
    rw [bind_node, bind_node, hl fun a ha => h a (.inl ha), hr fun a ha => h a (.inr ha)]

/-- A substitution is at most as deep as the tree plus the deepest substituted tree. -/
theorem depth_bind_le (t : ReductionTree α) (f : α → ReductionTree β) {d : ℕ}
    (h : ∀ a ∈ t.leaves, (f a).depth ≤ d) : (bind t f).depth ≤ t.depth + d := by
  induction t with
  | leaf a => simpa [ReductionTree.depth] using h a (by simp [ReductionTree.leaves])
  | node l r hl hr =>
    have hl := hl fun a ha => h a (by simp [ReductionTree.leaves, ha])
    have hr := hr fun a ha => h a (by simp [ReductionTree.leaves, ha])
    simp only [bind_node, ReductionTree.depth]
    omega

/-- A property holds at every node of a substitution when it holds at every node of the tree, its
leaves read as the values of the substituted trees, and at every node of each substituted tree. -/
theorem allNodes_bind (t : ReductionTree α) (f : α → ReductionTree β) {combine : γ → γ → γ}
    {value : β → γ} {p : γ → γ → Prop} :
    (bind t f).AllNodes combine value p ↔
      t.AllNodes combine (fun a => (f a).eval combine value) p ∧
        ∀ a ∈ t.leaves, (f a).AllNodes combine value p := by
  induction t with
  | leaf a => simp [ReductionTree.AllNodes, ReductionTree.leaves]
  | node l r hl hr =>
    simp only [bind_node, ReductionTree.AllNodes, eval_bind, hl, hr, ReductionTree.leaves,
      List.mem_append]
    constructor
    · rintro ⟨⟨hl₁, hl₂⟩, ⟨hr₁, hr₂⟩, hp⟩
      exact ⟨⟨hl₁, hr₁, hp⟩, fun a ha => ha.elim (hl₂ a) (hr₂ a)⟩
    · rintro ⟨⟨hl₁, hr₁, hp⟩, h⟩
      exact ⟨⟨hl₁, fun a ha => h a (.inl ha)⟩, ⟨hr₁, fun a ha => h a (.inr ha)⟩, hp⟩

/-- A substitution has the nodes of the tree and those of each substituted tree. -/
theorem nodeCount_bind (t : ReductionTree α) (f : α → ReductionTree β) :
    (bind t f).nodeCount = t.nodeCount + (t.leaves.map fun a => (f a).nodeCount).sum := by
  induction t with
  | leaf a => simp [ReductionTree.nodeCount, ReductionTree.leaves]
  | node l r hl hr =>
    simp only [bind_node, ReductionTree.nodeCount, hl, hr, ReductionTree.leaves, List.map_append,
      List.sum_append]
    omega

/-! ## Trees over positions -/

/-- Relabelling a tree over the positions below `m` by a map that sends them, without collisions,
to positions below `m` gives a tree over the positions below `m`. -/
theorem perm_range_map {t : ReductionTree ℕ} {m : ℕ} (ht : t.leaves.Perm (List.range m))
    (g : ℕ → ℕ) (hlt : ∀ i < m, g i < m) (hinj : ∀ i < m, ∀ j < m, g i = g j → i = j) :
    (t.map g).leaves.Perm (List.range m) := by
  rw [ReductionTree.leaves_map]
  refine (ht.map g).trans ?_
  have hnodup : ((List.range m).map g).Nodup :=
    List.nodup_range.map_on fun i hi j hj h => hinj i (by simpa using hi) j (by simpa using hj) h
  refine (List.subperm_of_subset hnodup fun x hx => ?_).perm_of_length_le (by simp)
  obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hx
  simpa using hlt i (by simpa using hi)

/-- Relabelling a tree over the positions below `c` by a map: its leaves are the images of the
positions below `c`. -/
theorem mem_leaves_map_iff {t : ReductionTree ℕ} {c : ℕ} (ht : t.leaves.Perm (List.range c))
    (g : ℕ → α) (x : α) : x ∈ (t.map g).leaves ↔ ∃ j < c, g j = x := by
  simp only [ReductionTree.leaves_map, List.mem_map, ht.mem_iff, List.mem_range]

/-- A substitution into a tree over the positions below `b` covers `m` positions when the trees
substituted at the positions `k < b` repeat no leaf, together have the positions below `m` as
leaves, and have leaves that `owner` sends back to `k`, so no two of them share a leaf. -/
theorem perm_range_bind (owner : ℕ → ℕ) {t : ReductionTree ℕ} {b m : ℕ}
    {f : ℕ → ReductionTree ℕ} (ht : t.leaves.Perm (List.range b))
    (hnodup : ∀ k < b, (f k).leaves.Nodup) (howner : ∀ k < b, ∀ x ∈ (f k).leaves, owner x = k)
    (hmem : ∀ x, x < m ↔ ∃ k < b, x ∈ (f k).leaves) :
    (bind t f).leaves.Perm (List.range m) := by
  rw [leaves_bind]
  exact TorchLean.List.perm_range_flatMap owner ht hnodup howner hmem

/-! ## Trees equal up to the order of children -/

/-- Two trees equal up to swapping the children of some of their nodes. -/
inductive SwapEquiv : ReductionTree α → ReductionTree α → Prop
  /-- A leaf is equivalent to itself. -/
  | leaf (a : α) : SwapEquiv (.leaf a) (.leaf a)
  /-- Nodes with equivalent children, in the same order. -/
  | node {l r l' r' : ReductionTree α} :
      SwapEquiv l l' → SwapEquiv r r' → SwapEquiv (.node l r) (.node l' r')
  /-- Nodes with equivalent children, swapped. -/
  | swap {l r l' r' : ReductionTree α} :
      SwapEquiv l r' → SwapEquiv r l' → SwapEquiv (.node l r) (.node l' r')

/-- The decision of `SwapEquiv`: equal leaves, or nodes whose children are equivalent in the same
order or swapped. -/
def swapEq [DecidableEq α] : ReductionTree α → ReductionTree α → Bool
  | .leaf a, .leaf b => decide (a = b)
  | .node l r, .node l' r' => (swapEq l l' && swapEq r r') || (swapEq l r' && swapEq r l')
  | _, _ => false

theorem swapEq_iff [DecidableEq α] {a b : ReductionTree α} : swapEq a b = true ↔ SwapEquiv a b := by
  induction a generalizing b with
  | leaf x =>
    cases b with
    | leaf y =>
      simp only [swapEq, decide_eq_true_eq]
      exact ⟨fun h => h ▸ .leaf x, fun h => by cases h; rfl⟩
    | node l r => exact ⟨fun h => by simp [swapEq] at h, fun h => by cases h⟩
  | node l r hl hr =>
    cases b with
    | leaf y => exact ⟨fun h => by simp [swapEq] at h, fun h => by cases h⟩
    | node l' r' =>
      simp only [swapEq, Bool.or_eq_true, Bool.and_eq_true, hl, hr]
      exact ⟨fun h => h.elim (fun h => .node h.1 h.2) fun h => .swap h.1 h.2,
        fun h => by cases h with
          | node h₁ h₂ => exact .inl ⟨h₁, h₂⟩
          | swap h₁ h₂ => exact .inr ⟨h₁, h₂⟩⟩

instance [DecidableEq α] (a b : ReductionTree α) : Decidable (SwapEquiv a b) :=
  decidable_of_iff _ swapEq_iff

theorem SwapEquiv.refl : ∀ t : ReductionTree α, SwapEquiv t t
  | .leaf a => .leaf a
  | .node l r => .node (refl l) (refl r)

theorem SwapEquiv.symm {a b : ReductionTree α} (h : SwapEquiv a b) : SwapEquiv b a := by
  induction h with
  | leaf a => exact .leaf a
  | node _ _ hl hr => exact .node hl hr
  | swap _ _ hl hr => exact .swap hr hl

theorem SwapEquiv.trans {a b c : ReductionTree α} (h₁ : SwapEquiv a b) (h₂ : SwapEquiv b c) :
    SwapEquiv a c := by
  induction h₁ generalizing c with
  | leaf a => exact h₂
  | node _ _ hl hr =>
    cases h₂ with
    | node h₃ h₄ => exact .node (hl h₃) (hr h₄)
    | swap h₃ h₄ => exact .swap (hl h₃) (hr h₄)
  | swap _ _ hl hr =>
    cases h₂ with
    | node h₃ h₄ => exact .swap (hl h₄) (hr h₃)
    | swap h₃ h₄ => exact .node (hl h₄) (hr h₃)

/-- Equality up to the order of children is an equivalence. -/
theorem SwapEquiv.equivalence : Equivalence (SwapEquiv (α := α)) :=
  ⟨SwapEquiv.refl, SwapEquiv.symm, SwapEquiv.trans⟩

/-- **Trees equal up to the order of children give the same result under a commutative step**,
whatever the step and the values. IEEE 754 addition and multiplication commute except in the
payload of the NaN from two NaN operands, so on a carrier without NaN payloads such trees give the
same bits. -/
theorem SwapEquiv.eval_eq {a b : ReductionTree α} (h : SwapEquiv a b) {combine : β → β → β}
    (hcomm : ∀ x y, combine x y = combine y x) (value : α → β) :
    a.eval combine value = b.eval combine value := by
  induction h with
  | leaf a => rfl
  | node _ _ hl hr => simp only [ReductionTree.eval, hl, hr]
  | swap _ _ hl hr => simp only [ReductionTree.eval, hl, hr, hcomm]

/-- Trees equal up to the order of children have the same leaves, up to order. -/
theorem SwapEquiv.perm {a b : ReductionTree α} (h : SwapEquiv a b) : a.leaves.Perm b.leaves := by
  induction h with
  | leaf a => rfl
  | node _ _ hl hr => exact hl.append hr
  | swap _ _ hl hr => exact (hl.append hr).trans List.perm_append_comm

/-- Trees equal up to the order of children have the same depth. -/
theorem SwapEquiv.depth_eq {a b : ReductionTree α} (h : SwapEquiv a b) : a.depth = b.depth := by
  induction h with
  | leaf a => rfl
  | node _ _ hl hr => simp only [ReductionTree.depth, hl, hr]
  | swap _ _ hl hr => simp only [ReductionTree.depth, hl, hr, max_comm]

end TorchLean.ReductionTree

namespace TorchLean

/-- A reduction schedule: for every count `m`, a tree over the positions `0, …, m - 1`. -/
abbrev ReductionSchedule : Type := ℕ → ReductionTree ℕ

namespace ReductionSchedule

variable {β : Type*}

/-! ## Coverage -/

/-- The schedule's tree over `m` entries has each position `0, …, m - 1` as a leaf once. -/
def CoversAt (s : ReductionSchedule) (m : ℕ) : Prop := (s m).leaves.Perm (List.range m)

instance (s : ReductionSchedule) (m : ℕ) : Decidable (s.CoversAt m) :=
  inferInstanceAs (Decidable (List.Perm _ _))

/-- The schedule covers every positive count. No tree has no leaf, so none covers `0` entries. -/
def Covers (s : ReductionSchedule) : Prop := ∀ m, 0 < m → s.CoversAt m

/-! ## The chain -/

/-- The chain from position `0`: a loop that combines its accumulator with one more entry at each
step, `((x₀ ∘ x₁) ∘ x₂) ∘ ⋯`. -/
def chain : ReductionSchedule := fun m => .leftChain 0 (List.range' 1 (m - 1))

theorem covers_chain : Covers chain := fun m hm => by
  obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
  simp [CoversAt, chain, ReductionTree.leaves_leftChain, List.range_eq_range', List.range'_succ]

/-- The chain over `m` entries has depth `m - 1`. -/
theorem depth_chain (m : ℕ) : (chain m).depth = m - 1 := by
  simp [chain, ReductionTree.depth_leftChain]

/-- The loop of the chain: `acc` combined with the entries `i, i + 1, …`, `k` of them. -/
def chainLoop (combine : β → β → β) (value : ℕ → β) (acc : β) (i : ℕ) : ℕ → β
  | 0 => acc
  | k + 1 => chainLoop combine value (combine acc (value i)) (i + 1) k

theorem foldl_range'_eq_chainLoop (combine : β → β → β) (value : ℕ → β) :
    ∀ (k i : ℕ) (acc : β),
      (List.range' i k).foldl (fun a j => combine a (value j)) acc = chainLoop combine value acc i k
  | 0, _, _ => rfl
  | k + 1, i, acc => by
    rw [List.range'_succ, List.foldl_cons, foldl_range'_eq_chainLoop]
    rfl

/-- The chain evaluates by its loop from entry `0`. -/
theorem eval_chain (m : ℕ) (combine : β → β → β) (value : ℕ → β) :
    (chain m).eval combine value = chainLoop combine value (value 0) 1 (m - 1) := by
  rw [chain, ReductionTree.eval_leftChain, foldl_range'_eq_chainLoop]

/-! ## The balanced tree -/

/-- The balanced tree over the positions `lo, …, lo + len`: for `len > 0`, the first
`(len + 1) / 2` on the left, the others on the right. -/
def bisect (lo : ℕ) : ℕ → ReductionTree ℕ
  | 0 => .leaf lo
  | len + 1 => .node (bisect lo (len / 2)) (bisect (lo + len / 2 + 1) (len - len / 2))
termination_by len => len
decreasing_by all_goals omega

theorem leaves_bisect : ∀ lo len, (bisect lo len).leaves = List.range' lo (len + 1)
  | lo, 0 => by simp [bisect, ReductionTree.leaves]
  | lo, len + 1 => by
    rw [bisect, ReductionTree.leaves, leaves_bisect lo (len / 2),
      leaves_bisect (lo + len / 2 + 1) (len - len / 2),
      show lo + len / 2 + 1 = lo + (len / 2 + 1) by omega, List.range'_append_1]
    congr 1
    omega
termination_by _ len => len
decreasing_by all_goals omega

/-- A balanced tree over at most `2 ^ k` leaves has depth at most `k`. -/
theorem depth_bisect_le : ∀ lo len k, len + 1 ≤ 2 ^ k → (bisect lo len).depth ≤ k
  | lo, 0, k, _ => by simp [bisect, ReductionTree.depth]
  | lo, len + 1, k, h => by
    obtain ⟨k, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by cases k <;> simp_all⟩
    rw [pow_succ] at h
    have hl := depth_bisect_le lo (len / 2) k (by omega)
    have hr := depth_bisect_le (lo + len / 2 + 1) (len - len / 2) k (by omega)
    rw [bisect, ReductionTree.depth]
    omega
termination_by _ len => len
decreasing_by all_goals omega

/-- The evaluation of `bisect lo len` by the same recursion, without the tree. -/
def bisectEval (combine : β → β → β) (value : ℕ → β) (lo : ℕ) : ℕ → β
  | 0 => value lo
  | len + 1 =>
    combine (bisectEval combine value lo (len / 2))
      (bisectEval combine value (lo + len / 2 + 1) (len - len / 2))
termination_by len => len
decreasing_by all_goals omega

theorem eval_bisect (combine : β → β → β) (value : ℕ → β) :
    ∀ lo len, (bisect lo len).eval combine value = bisectEval combine value lo len
  | lo, 0 => by rw [bisect, bisectEval]; rfl
  | lo, len + 1 => by
    rw [bisect, bisectEval, ReductionTree.eval, eval_bisect combine value lo (len / 2),
      eval_bisect combine value (lo + len / 2 + 1) (len - len / 2)]
termination_by _ len => len
decreasing_by all_goals omega

/-- The balanced tree: the first `⌊m / 2⌋` entries on the left, the others on the right, each half
by the same rule. -/
def pairwise : ReductionSchedule := fun m => bisect 0 (m - 1)

theorem covers_pairwise : Covers pairwise := fun m hm => by
  rw [CoversAt, pairwise, leaves_bisect, List.range_eq_range', Nat.sub_add_cancel hm]

/-- The balanced tree over `m` entries has depth at most `⌈log₂ m⌉`. -/
theorem depth_pairwise_le (m : ℕ) : (pairwise m).depth ≤ Nat.clog 2 m := by
  refine depth_bisect_le 0 (m - 1) _ ?_
  have h := Nat.le_pow_clog Nat.one_lt_two m
  have h1 := Nat.one_le_two_pow (n := Nat.clog 2 m)
  omega

/-! ## Entries paired a power of two apart -/

/-- The largest power of two below `m` when `m ≥ 2`: `2 ^ (⌈log₂ m⌉ - 1)`. -/
def half (m : ℕ) : ℕ := 2 ^ (Nat.clog 2 m - 1)

theorem half_lt {m : ℕ} (hm : 2 ≤ m) : half m < m :=
  Nat.pow_pred_clog_lt_self 2 (by omega : 1 < m)

theorem le_two_mul_half {m : ℕ} (hm : 2 ≤ m) : m ≤ 2 * half m := by
  have h := Nat.le_pow_clog Nat.one_lt_two m
  have hc : 0 < Nat.clog 2 m := Nat.clog_pos Nat.one_lt_two (by omega)
  have h2 : 2 * half m = 2 ^ Nat.clog 2 m := by
    rw [half, ← Nat.pow_succ', Nat.succ_eq_add_one, Nat.sub_add_cancel hc]
  omega

theorem clog_half {m : ℕ} : Nat.clog 2 (half m) = Nat.clog 2 m - 1 :=
  Nat.clog_pow 2 _ Nat.one_lt_two

/-- Over `m ≥ 2` entries, entry `i` is combined with entry `i + half m` where there is one,
`half m` the largest power of two below `m`, and the `half m` results by the same rule: the tree
of a loop over a power-of-two count of partial results that combines the first half with the
second at each step, with the entries from `m` on left out. -/
def halving (m : ℕ) : ReductionTree ℕ :=
  if h : m ≤ 1 then .leaf 0 else
    have : half m < m := half_lt (by omega)
    ReductionTree.bind (halving (half m)) fun i =>
      if i + half m < m then .node (.leaf i) (.leaf (i + half m)) else .leaf i
termination_by m

theorem covers_halving : Covers halving := by
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro hm
  show (halving m).leaves.Perm _
  rw [halving]
  split_ifs with h1
  · obtain rfl : m = 1 := by omega
    rfl
  · have hh := half_lt (m := m) (by omega)
    have h2 := le_two_mul_half (m := m) (by omega)
    have hpos : 0 < half m := by omega
    refine ReductionTree.perm_range_bind (· % half m) (ih _ hh hpos) (fun k hk => ?_)
      (fun k hk x hx => ?_) fun x => ?_
    · split_ifs <;> simp [ReductionTree.leaves]
      omega
    · split_ifs at hx <;> simp [ReductionTree.leaves] at hx <;> rcases hx with rfl | rfl <;>
        simp [Nat.mod_eq_of_lt hk]
    · constructor
      · intro hx
        by_cases hxh : x < half m
        · refine ⟨x, hxh, ?_⟩
          split_ifs <;> simp [ReductionTree.leaves]
        · refine ⟨x - half m, by omega, ?_⟩
          have hc : x - half m + half m < m := by omega
          simp only [hc, ↓reduceIte, ReductionTree.leaves]
          exact List.mem_append_right _ (List.mem_singleton.2 (by omega))
      · rintro ⟨k, hk, hx⟩
        split_ifs at hx <;> simp [ReductionTree.leaves] at hx <;> omega

/-- The tree of `halving` over `m` entries has depth at most `⌈log₂ m⌉`. -/
theorem depth_halving_le (m : ℕ) : (halving m).depth ≤ Nat.clog 2 m := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  rw [halving]
  split_ifs with h1
  · simp [ReductionTree.depth]
  · have hh := half_lt (m := m) (by omega)
    have hc : 0 < Nat.clog 2 m := Nat.clog_pos Nat.one_lt_two (by omega)
    refine (ReductionTree.depth_bind_le _ _ (d := 1) fun i _ => ?_).trans ?_
    · split_ifs <;> simp [ReductionTree.depth]
    · have := ih _ hh
      rw [clog_half] at this
      omega

/-- The evaluation of `halving m` by its recursion, without the tree: entry `i` combined with
entry `i + half m` where there is one, then the `half m` results by the same rule. -/
def halvingEval (combine : β → β → β) (value : ℕ → β) (m : ℕ) : β :=
  if h : m ≤ 1 then value 0 else
    let k := half m
    have : k < m := half_lt (by omega)
    halvingEval combine
      (fun i => if i + k < m then combine (value i) (value (i + k)) else value i) k
termination_by m

theorem eval_halving (combine : β → β → β) (m : ℕ) (value : ℕ → β) :
    (halving m).eval combine value = halvingEval combine value m := by
  induction m using Nat.strong_induction_on generalizing value with
  | _ m ih =>
  rw [halving, halvingEval]
  split_ifs with h1
  · rfl
  · rw [ReductionTree.eval_bind, ← ih _ (half_lt (by omega))]
    congr 1
    funext i
    split_ifs <;> rfl

/-! ## Blocks of consecutive entries -/

/-- The count of blocks of `max w 1` consecutive entries that cover `m` entries: `⌈m / max w 1⌉`.
-/
def blockCount (w m : ℕ) : ℕ := (m + max w 1 - 1) / max w 1

/-- The count of entries of block `k`: `max w 1`, and fewer in the last block. -/
def blockLength (w m k : ℕ) : ℕ := min (max w 1) (m - k * max w 1)

/-- Block `k` of `m` entries in blocks of `max w 1`: the tree of `inner` over its
`blockLength w m k` entries, relabelled to the positions from `k * max w 1` on. -/
def block (w : ℕ) (inner : ReductionSchedule) (m k : ℕ) : ReductionTree ℕ :=
  (inner (blockLength w m k)).map (k * max w 1 + ·)

/-- Blocks of consecutive entries, then across the blocks: block `k` holds the `blockLength w m k`
entries from `k * max w 1` on, each block is combined by `inner` over its own entries, and the
block results by `outer` over the blocks. A width `0` is the width `1`. -/
def split (w : ℕ) (inner outer : ReductionSchedule) : ReductionSchedule := fun m =>
  ReductionTree.bind (outer (blockCount w m)) (block w inner m)

/-- Block `k` of `m` entries exists exactly when it starts below `m`. -/
theorem lt_blockCount_iff {w m k : ℕ} : k < blockCount w m ↔ k * max w 1 < m := by
  have hw : 0 < max w 1 := by omega
  rw [blockCount, Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le hw, Nat.add_mul, Nat.one_mul]
  omega

/-- The blocks of `m` entries, concatenated in the order of any list of the block indices, are
the positions below `m` once each when `inner` covers every positive count. -/
theorem perm_range_blocks {w : ℕ} {inner : ReductionSchedule} (hinner : Covers inner) {m : ℕ}
    {l : List ℕ} (hl : l.Perm (List.range (blockCount w m))) :
    (l.flatMap fun k => (block w inner m k).leaves).Perm (List.range m) := by
  have hw : 0 < max w 1 := by omega
  have hlen : ∀ k < blockCount w m, 0 < blockLength w m k := fun k hk => by
    have := lt_blockCount_iff.1 hk
    simp only [blockLength]
    omega
  refine TorchLean.List.perm_range_flatMap (· / max w 1) hl (fun k hk => ?_) (fun k hk x hx => ?_)
    fun x => ?_
  · rw [block, ReductionTree.leaves_map]
    exact ((hinner _ (hlen k hk)).nodup_iff.2 List.nodup_range).map fun a b h => by omega
  · obtain ⟨j, hj, rfl⟩ := (ReductionTree.mem_leaves_map_iff (hinner _ (hlen k hk)) _ x).1 hx
    have hj' : j < max w 1 := lt_of_lt_of_le hj (min_le_left _ _)
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hw, Nat.div_eq_of_lt hj', Nat.zero_add]
  · constructor
    · intro hx
      have hdiv := Nat.div_add_mod' x (max w 1)
      have hmod := Nat.mod_lt x hw
      have hk : x / max w 1 < blockCount w m := lt_blockCount_iff.2 (by omega)
      refine ⟨x / max w 1, hk, (ReductionTree.mem_leaves_map_iff (hinner _ (hlen _ hk)) _ x).2
        ⟨x % max w 1, ?_, by omega⟩⟩
      simp only [blockLength]
      omega
    · rintro ⟨k, hk, hx⟩
      obtain ⟨j, hj, rfl⟩ := (ReductionTree.mem_leaves_map_iff (hinner _ (hlen k hk)) _ x).1 hx
      simp only [blockLength] at hj
      omega

/-- Blocks cover `m` entries when the inner schedule covers every positive count and the outer
schedule covers the count of blocks. -/
theorem covers_split {w : ℕ} {inner outer : ReductionSchedule} (hinner : Covers inner) {m : ℕ}
    (houter : outer.CoversAt (blockCount w m)) : (split w inner outer).CoversAt m := by
  rw [CoversAt, split, ReductionTree.leaves_bind]
  exact perm_range_blocks hinner houter

/-- Blocks reach at most the depth of the outer schedule over the blocks plus a depth that the
inner schedule keeps to over at most `max w 1` entries. -/
theorem depth_split_le (w : ℕ) (inner outer : ReductionSchedule) (m : ℕ) {d : ℕ}
    (hinner : ∀ c ≤ max w 1, (inner c).depth ≤ d) :
    (split w inner outer m).depth ≤ (outer (blockCount w m)).depth + d :=
  ReductionTree.depth_bind_le _ _ fun k _ => by
    rw [block, ReductionTree.depth_map]
    exact hinner _ (min_le_left _ _)

/-- Blocks evaluate by evaluating each block with `inner`, then the block results with `outer`. -/
theorem eval_split (w : ℕ) (inner outer : ReductionSchedule) (m : ℕ) (combine : β → β → β)
    (value : ℕ → β) :
    (split w inner outer m).eval combine value =
      (outer (blockCount w m)).eval combine fun k =>
        (inner (blockLength w m k)).eval combine fun j => value (k * max w 1 + j) := by
  simp only [split, block, ReductionTree.eval_bind, ReductionTree.eval_map, Function.comp_def]

/-! ## Lanes of strided entries -/

/-- The count of lanes that `m` entries fill in `max l 1` lanes: `min (max l 1) m`, so that no lane
is empty. -/
def laneCount (l m : ℕ) : ℕ := min (max l 1) m

/-- The count of entries of lane `j`: those of `j, j + max l 1, j + 2 * max l 1, …` below `m`. -/
def laneLength (l m j : ℕ) : ℕ := (m - j + max l 1 - 1) / max l 1

/-- Lane `j` of `m` entries in `max l 1` lanes: the tree of `inner` over its `laneLength l m j`
entries, relabelled to the positions `j, j + max l 1, …`. -/
def lane (l : ℕ) (inner : ReductionSchedule) (m j : ℕ) : ReductionTree ℕ :=
  (inner (laneLength l m j)).map (j + max l 1 * ·)

/-- Lanes of strided entries, then across the lanes: lane `j` holds the entries
`j, j + max l 1, …` below `m`, each lane is combined by `inner` over its own entries, and the lane
results by `outer` over the lanes. A lane count `0` is the lane count `1`. -/
def stride (l : ℕ) (inner outer : ReductionSchedule) : ReductionSchedule := fun m =>
  ReductionTree.bind (outer (laneCount l m)) (lane l inner m)

/-- Entry `i` of lane `j` exists exactly when `j + i * max l 1` is below `m`. -/
theorem lt_laneLength_iff {l m j i : ℕ} : i < laneLength l m j ↔ j + max l 1 * i < m := by
  have hw : 0 < max l 1 := by omega
  rw [laneLength, Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le hw, Nat.add_mul, Nat.one_mul,
    Nat.mul_comm]
  omega

/-- The lanes of `m` entries, concatenated in the order of any list of the lane indices, are the
positions below `m` once each when `inner` covers every positive count. -/
theorem perm_range_lanes {l : ℕ} {inner : ReductionSchedule} (hinner : Covers inner) {m : ℕ}
    {js : List ℕ} (hjs : js.Perm (List.range (laneCount l m))) :
    (js.flatMap fun j => (lane l inner m j).leaves).Perm (List.range m) := by
  have hw : 0 < max l 1 := by omega
  have hlen : ∀ j < laneCount l m, 0 < laneLength l m j := fun j hj => by
    rw [Nat.pos_iff_ne_zero, Ne, ← Nat.le_zero, ← Nat.not_lt, not_not, lt_laneLength_iff]
    simp only [laneCount] at hj
    omega
  refine TorchLean.List.perm_range_flatMap (· % max l 1) hjs (fun j hj => ?_)
    (fun j hj x hx => ?_) fun x => ?_
  · rw [lane, ReductionTree.leaves_map]
    refine ((hinner _ (hlen j hj)).nodup_iff.2 List.nodup_range).map fun a b h => ?_
    exact Nat.eq_of_mul_eq_mul_left hw (by simpa using h)
  · obtain ⟨i, -, rfl⟩ := (ReductionTree.mem_leaves_map_iff (hinner _ (hlen j hj)) _ x).1 hx
    have hj' : j < max l 1 := lt_of_lt_of_le hj (min_le_left _ _)
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj']
  · constructor
    · intro hx
      have hdiv := Nat.mod_add_div x (max l 1)
      have hmod := Nat.mod_lt x hw
      have hj : x % max l 1 < laneCount l m := by
        have := Nat.mod_le x (max l 1)
        simp only [laneCount]
        omega
      exact ⟨x % max l 1, hj, (ReductionTree.mem_leaves_map_iff (hinner _ (hlen _ hj)) _ x).2
        ⟨x / max l 1, lt_laneLength_iff.2 (by omega), hdiv⟩⟩
    · rintro ⟨j, hj, hx⟩
      obtain ⟨i, hi, rfl⟩ := (ReductionTree.mem_leaves_map_iff (hinner _ (hlen j hj)) _ x).1 hx
      exact lt_laneLength_iff.1 hi

/-- Lanes cover `m` entries when the inner schedule covers every positive count and the outer
schedule covers the count of lanes. -/
theorem covers_stride {l : ℕ} {inner outer : ReductionSchedule} (hinner : Covers inner) {m : ℕ}
    (houter : outer.CoversAt (laneCount l m)) : (stride l inner outer).CoversAt m := by
  rw [CoversAt, stride, ReductionTree.leaves_bind]
  exact perm_range_lanes hinner houter

/-- Lanes reach at most the depth of the outer schedule over the lanes plus a depth that the
inner schedule keeps to over at most `⌈m / max l 1⌉` entries. -/
theorem depth_stride_le (l : ℕ) (inner outer : ReductionSchedule) (m : ℕ) {d : ℕ}
    (hinner : ∀ c ≤ (m + max l 1 - 1) / max l 1, (inner c).depth ≤ d) :
    (stride l inner outer m).depth ≤ (outer (laneCount l m)).depth + d :=
  ReductionTree.depth_bind_le _ _ fun j _ => by
    rw [lane, ReductionTree.depth_map]
    exact hinner _ (Nat.div_le_div_right (by omega))

/-- Lanes evaluate by evaluating each lane with `inner`, then the lane results with `outer`. -/
theorem eval_stride (l : ℕ) (inner outer : ReductionSchedule) (m : ℕ) (combine : β → β → β)
    (value : ℕ → β) :
    (stride l inner outer m).eval combine value =
      (outer (laneCount l m)).eval combine fun j =>
        (inner (laneLength l m j)).eval combine fun i => value (j + max l 1 * i) := by
  simp only [stride, lane, ReductionTree.eval_bind, ReductionTree.eval_map, Function.comp_def]

/-- `halving` is lanes: over `m ≥ 2` entries, the `half m` lanes of at most two entries each by the
chain, and the lane results by `halving`. -/
theorem halving_eq_stride {m : ℕ} (hm : 2 ≤ m) :
    halving m = stride (half m) chain halving m := by
  have hh := half_lt hm
  have h2 := le_two_mul_half hm
  have hmax : max (half m) 1 = half m := by omega
  have hc : laneCount (half m) m = half m := by simp only [laneCount]; omega
  rw [halving, dite_eq_right_iff.2 (fun h => absurd h (by omega)), stride, hc]
  refine ReductionTree.bind_congr fun j hj => ?_
  have hj : j < half m := by simpa using (covers_halving _ (by omega)).mem_iff.1 hj
  have hlen : laneLength (half m) m j = if j + half m < m then 2 else 1 := by
    unfold laneLength
    rw [hmax]
    split_ifs with hjm
    · exact Nat.div_eq_of_lt_le (by omega) (by omega)
    · exact Nat.div_eq_of_lt_le (by omega) (by omega)
  rw [lane, hlen, hmax]
  split_ifs <;> simp [chain, ReductionTree.leftChain, ReductionTree.map]

/-! ## Rotations and reversals -/

/-- The order of a loop over `m` entries that starts at entry `k % m` and wraps around past the
last one: position `i` of `s` reads entry `(i + k) % m`. -/
def rotate (k : ℕ) (s : ReductionSchedule) : ReductionSchedule := fun m =>
  (s m).map fun i => (i + k) % m

/-- The entries in reverse order: position `i` of `s` reads entry `m - 1 - i`. -/
def reverse (s : ReductionSchedule) : ReductionSchedule := fun m => (s m).map fun i => m - 1 - i

theorem covers_rotate {k : ℕ} {s : ReductionSchedule} {m : ℕ} (h : s.CoversAt m) :
    (rotate k s).CoversAt m := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · exact absurd (h.length_eq) (by simp [ReductionTree.length_leaves])
  refine ReductionTree.perm_range_map h _ (fun i _ => Nat.mod_lt _ hm) fun i hi j hj hij => ?_
  have := Nat.ModEq.add_right_cancel' k hij
  rwa [Nat.ModEq, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] at this

theorem covers_reverse {s : ReductionSchedule} {m : ℕ} (h : s.CoversAt m) :
    (reverse s).CoversAt m :=
  ReductionTree.perm_range_map h _ (fun i hi => by omega) fun i hi j hj hij => by omega

/-- A rotation evaluates the schedule at the rotated entries. -/
theorem eval_rotate (k : ℕ) (s : ReductionSchedule) (m : ℕ) (combine : β → β → β)
    (value : ℕ → β) :
    (rotate k s m).eval combine value = (s m).eval combine fun i => value ((i + k) % m) :=
  ReductionTree.eval_map _ _ _ _

/-- A reversal evaluates the schedule at the entries read from the last. -/
theorem eval_reverse (s : ReductionSchedule) (m : ℕ) (combine : β → β → β) (value : ℕ → β) :
    (reverse s m).eval combine value = (s m).eval combine fun i => value (m - 1 - i) :=
  ReductionTree.eval_map _ _ _ _

@[simp] theorem depth_rotate (k : ℕ) (s : ReductionSchedule) (m : ℕ) :
    (rotate k s m).depth = (s m).depth :=
  ReductionTree.depth_map _ _

@[simp] theorem depth_reverse (s : ReductionSchedule) (m : ℕ) :
    (reverse s m).depth = (s m).depth :=
  ReductionTree.depth_map _ _

end ReductionSchedule

end TorchLean

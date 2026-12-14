/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder

/-!
# Revealing the tree of a reduction

A kernel that sums `n` entries in floating point adds them along some binary tree, and the rounding
error bound of the sum grows with the depth of that tree: `((1 + u) ^ d - 1) Σ |xᵢ|` at depth `d`
(Higham 1993). When the source of a kernel does not say which tree it uses, its outputs on chosen
inputs can. This module rebuilds the tree from those outputs, over any index type and in any monad.

## Example

```lean
import TorchLean.Verify.Reveal.Basic

open TorchLean.Reveal
open FloatLib.Numerics (ReductionTree)

/-- A tree over four entries that adds `0` and `1`, then `2` and `3`, then the two sums. -/
def t : ReductionTree Nat := .node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3))

/-- The labels of `t`: the number of entries of the smallest subtree that holds `i` and `k`. -/
def labels : Labels Id Nat := fun i ks => pure (ks.map fun k => (meetLeaves i k t).length)

-- `reveal` rebuilds `t` from the labels alone.
#eval (reveal labels [0, 1, 2, 3]).run
```

A kernel gives the labels through its outputs (`TorchLean.Reveal.Probe`).

## The method

Put a large value `M` at an entry `i`, `-M` at an entry `j`, and units at the others. A unit added
to `M` or to `-M` is absorbed, `M` and `-M` cancel exactly where they meet, and the units added
after that are counted. So the output counts the units outside the smallest subtree that holds `i`
and `j`, the meet of `i` and `j`, and gives the number of entries of the meet. The meets determine
the tree. This is the method of FPRev (Xie, Gao, Wang and Xue), and this module is its
reconstruction step.

- `meetLeaves i j t`: the leaves of the meet of `i` and `j` in `t`.
- `canon t`: `t` with the two children of every node ordered by their smallest leaves. Meets do
  not see the order of two children, so a tree is revealed up to this. `canon t` has the leaves,
  meets and depth of `t`, and evaluates as `t` under a commutative step.
- `Labels m ι`: the answers of the probes, the meet sizes of an entry with a list of others,
  computed in a monad `m` (`IO` for a kernel, `Id` for a fold in Lean).
- `reveal labels es`: the tree over the entries `es`, given in increasing order, and the nodes of
  more than two children found (`WideNode`). It asks for `n - 1` labels on the left chain, about
  `(n log₂ n) / 2` on a balanced tree and about `n² / 2` on the right chain.
- `reveal_eq_canon`: labels that are the meet sizes of a binary tree `t` make `reveal` return
  `canon t` and no node of more than two children.

A node of more than two children is a set of entries every two of which meet in the whole node.
A step that adds more than two terms and aligns them to the largest one gives such a node: the
units of every child are lost beside `M`, and `reveal` records the node with its number of
children. A kernel that loses the units in another way gives the same labels, such as a binary16
sum that flushes its least subnormal to zero, so a node of more than two children says that the
results fit such a step, not that the kernel takes one. A step that adds more than two terms
exactly and rounds once counts units across the node instead; then the labels fit no tree, and
`reveal` fails with the node it was building.

## Revealing the tree of your own kernel

`TorchLean.Reveal.Probe` builds the probe inputs from four values, turns a function that runs the
kernel on a list of input vectors into `Labels`, and proves that a fold of any `ReduceOrder` from a
start value of zero units is revealed as `canon` of its tree without the leaves of the start value:
the probes see neither where the start value enters nor the order of two children.
`TorchLean.Reveal.Binary` gives the probe values of a binary format of FloatLib and proves the laws
that the proof needs.

For a kernel that runs, `TorchLean.Reveal.Run` wraps it as a `Kernel`: a function in Lean, a call
through the FFI, or a program in any language that answers probes over its standard input and
output. `TorchLean.Reveal.Record` keeps what was revealed with what was run, and turns the tree
into a `ReduceOrder` whose coverage the error bounds take. `#reveal_order k at 1-64, 100`
(`TorchLean.Reveal.Command`) prints the records of a kernel in a file, and
`#reveal_order k at 1-64 matches o` fails unless each tree is that of the order `o`.

## Trust

The reconstruction is proved correct on labels that are the meets of a tree. A kernel is an
executable outside Lean: its labels are measured, and a revealed tree describes the kernel on the
probed inputs on one build and device. It is evidence about the order the kernel uses, not a
proof that it uses that order on other inputs.

## References

- N. J. Higham, The accuracy of floating point summation, SIAM J. Sci. Comput. 14(4), 783-799,
  1993. https://doi.org/10.1137/0914050
- P. Xie, Y. Gao, Y. Wang and J. Xue, Revealing floating-point accumulation orders in
  software/hardware implementations, arXiv:2411.00442. https://arxiv.org/abs/2411.00442
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal

/-! ## Trees, meets and the canonical form -/

section Trees

variable {ι : Type*}

/-- The smallest leaf of a tree. -/
def minLeaf [Min ι] : ReductionTree ι → ι
  | .leaf x => x
  | .node a b => min (minLeaf a) (minLeaf b)

/-- The tree with the two children of every node ordered by their smallest leaves. Ordering the
children changes no subtree's leaves, so `canon t` has the leaves of `t` (`leaves_canon_perm`), its
meets (`meetLeaves_canon_perm`) and its depth (`depth_canon`), and evaluates as `t` under a
commutative step (`eval_canon`). -/
def canon [LinearOrder ι] : ReductionTree ι → ReductionTree ι
  | .leaf x => .leaf x
  | .node a b =>
    if minLeaf a ≤ minLeaf b then .node (canon a) (canon b) else .node (canon b) (canon a)

/-- The leaves of the meet of the leaves `i` and `j`: of the smallest subtree that holds both. It is
the whole tree when one of them is not a leaf. -/
def meetLeaves [DecidableEq ι] (i j : ι) : ReductionTree ι → List ι
  | .leaf x => [x]
  | .node a b =>
    if i ∈ a.leaves ∧ j ∈ a.leaves then meetLeaves i j a
    else if i ∈ b.leaves ∧ j ∈ b.leaves then meetLeaves i j b
    else a.leaves ++ b.leaves

theorem minLeaf_mem [LinearOrder ι] (t : ReductionTree ι) : minLeaf t ∈ t.leaves := by
  induction t with
  | leaf x => simp [minLeaf, ReductionTree.leaves]
  | node a b ha hb =>
    simp only [minLeaf, ReductionTree.leaves, List.mem_append]
    rcases min_choice (minLeaf a) (minLeaf b) with h | h <;> rw [h]
    · exact .inl ha
    · exact .inr hb

theorem minLeaf_le [LinearOrder ι] {t : ReductionTree ι} {x : ι} (hx : x ∈ t.leaves) :
    minLeaf t ≤ x := by
  induction t with
  | leaf y => simp_all [minLeaf, ReductionTree.leaves]
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.mem_append] at hx
    rcases hx with hx | hx
    · exact min_le_of_left_le (ha hx)
    · exact min_le_of_right_le (hb hx)

theorem leaves_canon_perm [LinearOrder ι] (t : ReductionTree ι) :
    (canon t).leaves.Perm t.leaves := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    simp only [canon]
    split
    · exact ha.append hb
    · exact (hb.append ha).trans List.perm_append_comm

theorem depth_canon [LinearOrder ι] (t : ReductionTree ι) : (canon t).depth = t.depth := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    simp only [canon]
    split <;> simp [ReductionTree.depth, ha, hb, max_comm]

theorem eval_canon [LinearOrder ι] {β : Type*} {step : β → β → β}
    (hcomm : ∀ x y, step x y = step y x) (value : ι → β) (t : ReductionTree ι) :
    (canon t).eval step value = t.eval step value := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    simp only [canon]
    split <;> simp [ReductionTree.eval, ha, hb, hcomm]

/-- The meet of two leaves is part of the tree, in order. -/
theorem meetLeaves_sublist [DecidableEq ι] (i j : ι) (t : ReductionTree ι) :
    (meetLeaves i j t).Sublist t.leaves := by
  induction t with
  | leaf x => exact List.Sublist.refl _
  | node a b ha hb =>
    simp only [meetLeaves, ReductionTree.leaves]
    split
    · exact ha.trans (List.sublist_append_left _ _)
    · split
      · exact hb.trans (List.sublist_append_right _ _)
      · exact List.Sublist.refl _

/-- Where `i` or `j` is not a leaf, their meet is the whole tree. -/
theorem meetLeaves_of_not_mem [DecidableEq ι] {i j : ι} {t : ReductionTree ι}
    (h : ¬(i ∈ t.leaves ∧ j ∈ t.leaves)) : meetLeaves i j t = t.leaves := by
  cases t with
  | leaf x => rfl
  | node a b =>
    simp only [ReductionTree.leaves, List.mem_append] at h
    simp only [meetLeaves, ReductionTree.leaves]
    rw [ite_eq_right fun h' => h ⟨.inl h'.1, .inl h'.2⟩,
      ite_eq_right fun h' => h ⟨.inr h'.1, .inr h'.2⟩]

/-- The meet of two leaves holds both. -/
theorem mem_meetLeaves [DecidableEq ι] {i j : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves)
    (hj : j ∈ t.leaves) : i ∈ meetLeaves i j t ∧ j ∈ meetLeaves i j t := by
  induction t with
  | leaf x => exact ⟨hi, hj⟩
  | node a b ha hb =>
    simp only [meetLeaves]
    split
    · rename_i h
      exact ha h.1 h.2
    · split
      · rename_i h
        exact hb h.1 h.2
      · exact ⟨hi, hj⟩

/-- The meet of two leaves holds the first. -/
theorem left_mem_meetLeaves [DecidableEq ι] {i j : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves)
    (hj : j ∈ t.leaves) : i ∈ meetLeaves i j t :=
  (mem_meetLeaves hi hj).1

/-- The meet of two leaves holds the second. -/
theorem right_mem_meetLeaves [DecidableEq ι] {i j : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves)
    (hj : j ∈ t.leaves) : j ∈ meetLeaves i j t :=
  (mem_meetLeaves hi hj).2

/-- Pruning the start value from a tree over `Option ι` keeps the entries of each meet. -/
theorem meetLeaves_prune [DecidableEq ι] (i j : ι) {t : ReductionTree (Option ι)}
    {t' : ReductionTree ι} (h : ReduceOrder.prune id t = some t') :
    meetLeaves i j t' = (meetLeaves (some i) (some j) t).filterMap id := by
  have mem : ∀ {s : ReductionTree (Option ι)} {s' : ReductionTree ι},
      ReduceOrder.prune id s = some s' → ∀ x, x ∈ s'.leaves ↔ some x ∈ s.leaves := by
    intro s s' hs x
    have := ReduceOrder.leaves_prune id s
    rw [hs, Option.map_some, Option.getD_some] at this
    rw [this]
    simp
  have none_mem : ∀ {s : ReductionTree (Option ι)}, ReduceOrder.prune id s = none →
      s.leaves.filterMap id = [] := by
    intro s hs
    have := ReduceOrder.leaves_prune id s
    rwa [hs, Option.map_none, Option.getD_none, eq_comm] at this
  induction t generalizing t' with
  | leaf x =>
    cases x with
    | none => simp [ReduceOrder.prune] at h
    | some y =>
      simp only [ReduceOrder.prune, id, Option.map_some, Option.some.injEq] at h
      subst h
      rfl
  | node a b ha hb =>
    simp only [meetLeaves]
    simp only [ReduceOrder.prune] at h
    cases hpa : ReduceOrder.prune id a with
    | none =>
      cases hpb : ReduceOrder.prune id b with
      | none => simp [hpa, hpb] at h
      | some b' =>
        simp only [hpa, hpb, Option.some.injEq] at h
        subst h
        have ha0 := none_mem hpa
        have hna : ∀ x, some x ∉ a.leaves := fun x hx => by
          have := (List.mem_filterMap (f := id) (l := a.leaves) (b := x)).2 ⟨_, hx, rfl⟩
          rw [ha0] at this
          exact List.not_mem_nil this
        rw [ite_eq_right fun h' => hna i h'.1]
        by_cases hb' : some i ∈ b.leaves ∧ some j ∈ b.leaves
        · rw [ite_eq_left hb', hb hpb]
        · rw [ite_eq_right hb', meetLeaves_of_not_mem fun h' =>
            hb' ⟨(mem hpb i).1 h'.1, (mem hpb j).1 h'.2⟩, List.filterMap_append, ha0,
            List.nil_append]
          have := ReduceOrder.leaves_prune id b
          rw [hpb, Option.map_some, Option.getD_some] at this
          exact this
    | some a' =>
      cases hpb : ReduceOrder.prune id b with
      | none =>
        simp only [hpa, hpb, Option.some.injEq] at h
        subst h
        have hb0 := none_mem hpb
        have hnb : ∀ x, some x ∉ b.leaves := fun x hx => by
          have := (List.mem_filterMap (f := id) (l := b.leaves) (b := x)).2 ⟨_, hx, rfl⟩
          rw [hb0] at this
          exact List.not_mem_nil this
        by_cases ha' : some i ∈ a.leaves ∧ some j ∈ a.leaves
        · rw [ite_eq_left ha', ha hpa]
        · rw [ite_eq_right ha', ite_eq_right fun h' => hnb i h'.1, meetLeaves_of_not_mem fun h' =>
            ha' ⟨(mem hpa i).1 h'.1, (mem hpa j).1 h'.2⟩, List.filterMap_append, hb0,
            List.append_nil]
          have := ReduceOrder.leaves_prune id a
          rw [hpa, Option.map_some, Option.getD_some] at this
          exact this
      | some b' =>
        simp only [hpa, hpb, Option.some.injEq] at h
        subst h
        simp only [meetLeaves, mem hpa, mem hpb]
        split
        · exact ha hpa
        · split
          · exact hb hpb
          · have la := ReduceOrder.leaves_prune id a
            have lb := ReduceOrder.leaves_prune id b
            rw [hpa, Option.map_some, Option.getD_some] at la
            rw [hpb, Option.map_some, Option.getD_some] at lb
            simp only [la, lb, List.filterMap_append]

/-- The meets of `canon t` hold the leaves of the meets of `t`. -/
theorem meetLeaves_canon_perm [LinearOrder ι] (i j : ι) {t : ReductionTree ι}
    (hnd : t.leaves.Nodup) : (meetLeaves i j (canon t)).Perm (meetLeaves i j t) := by
  induction t with
  | leaf x => rfl
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.nodup_append] at hnd
    obtain ⟨hna, hnb, hab⟩ := hnd
    have ma : ∀ x, x ∈ (canon a).leaves ↔ x ∈ a.leaves := fun x => (leaves_canon_perm a).mem_iff
    have mb : ∀ x, x ∈ (canon b).leaves ↔ x ∈ b.leaves := fun x => (leaves_canon_perm b).mem_iff
    simp only [canon]
    split
    · simp only [meetLeaves, ma, mb]
      split
      · exact ha hna
      · split
        · exact hb hnb
        · exact (leaves_canon_perm a).append (leaves_canon_perm b)
    · simp only [meetLeaves, ma, mb]
      by_cases hia : i ∈ a.leaves ∧ j ∈ a.leaves
      · have hib : ¬(i ∈ b.leaves ∧ j ∈ b.leaves) := fun h => hab i hia.1 i h.1 rfl
        rw [ite_eq_right hib, ite_eq_left hia, ite_eq_left hia]
        exact ha hna
      · rw [ite_eq_right hia]
        split
        · exact hb hnb
        · exact ((leaves_canon_perm b).append (leaves_canon_perm a)).trans List.perm_append_comm

end Trees

/-! ## The reconstruction -/

section Reconstruction

variable {ι : Type} {m : Type → Type} [Monad m]

/-- A node with more than two children, found by the reconstruction: entries every two of which
meet in the whole node, as in an addition of more than two terms at once. -/
structure WideNode (ι : Type) where
  /-- The smallest entry under the node. -/
  first : ι
  /-- The number of entries under the node. -/
  size : Nat
  /-- The number of children of the node. -/
  arity : Nat
  deriving Repr, DecidableEq

/-- The answers of the probes: `labels i ks` gives, for each `k` of `ks` in order, the number of
entries of the smallest subtree that holds `i` and `k`. -/
abbrev Labels (m : Type → Type) (ι : Type) := ι → List ι → ExceptT String m (List Nat)

/-- The entries `ks`, all meeting a fixed entry at one node of `s` entries, split into the subtrees
of that node: each part is its smallest entry with the label against it of each other entry of its
subtree. An entry of another subtree of the node has the label `s`, one of the same subtree a
smaller label. -/
def parts (labels : Labels m ι) (s : Nat) :
    (ks : List ι) → ExceptT String m (List {p : ι × List (ι × Nat) // p.2.length < ks.length})
  | [] => pure []
  | b :: ks => do
    let ls ← labels b ks
    if ls.length ≠ ks.length then
      throw s!"the probes gave {ls.length} labels for {ks.length} entries"
    let ps := ks.zip ls
    if ps.any (s < ·.2) then
      throw s!"two entries under a node of {s} entries meet in a larger subtree"
    let rest ← parts labels s ((ps.filter (·.2 = s)).map (·.1))
    return ⟨(b, ps.filter (·.2 < s)),
        Nat.lt_succ_of_le ((List.length_filter_le _ _).trans (by simp [ps]))⟩ ::
      rest.map fun p => ⟨p.1, Nat.lt_succ_of_lt (p.2.trans_le (by
        simp only [List.length_map]
        exact (List.length_filter_le _ _).trans (by simp [ps])))⟩
termination_by ks => ks.length
decreasing_by
  simp only [List.length_map, List.length_cons]
  exact Nat.lt_succ_of_le ((List.length_filter_le _ _).trans (by simp))

/-- The reconstruction under the entry `i`. `acc` is the subtree built so far that holds `i`, and
`ls` lists the entries still to place with their labels against `i`. The entries of the smallest
label `s` are the other subtrees of the node of `s` entries above `acc`: each is built from its
smallest entry and joined to `acc`, and a node of more than two children is recorded. -/
def build (labels : Labels m ι) (i : ι) (acc : ReductionTree ι) (ls : List (ι × Nat)) :
    ExceptT String m (ReductionTree ι × List (WideNode ι)) :=
  match _h : (ls.map (·.2)).min? with
  | none => pure (acc, [])
  | some s => do
    let group := (ls.filter (·.2 = s)).map (·.1)
    if acc.leaves.length + group.length ≠ s then
      throw s!"a node of {s} entries holds {acc.leaves.length + group.length} entries"
    let subs ← (← parts labels s group).mapM fun p => build labels p.1.1 (.leaf p.1.1) p.1.2
    let wide := if 2 ≤ subs.length then [⟨i, s, subs.length + 1⟩] else []
    let (t, ws) ← build labels i (subs.foldl (fun a t => .node a t.1) acc) (ls.filter (·.2 ≠ s))
    return (t, wide ++ subs.flatMap (·.2) ++ ws)
termination_by ls.length
decreasing_by
  · exact p.2.trans_le
      ((List.length_map _).trans_le ((List.length_filter_le _ _).trans_eq List.length_attach))
  · simp only [List.length_unattach]
    refine (List.length_filter_lt_length_iff_exists.2 ?_).trans_eq List.length_attach
    obtain ⟨x, hx, hxs⟩ := List.mem_map.1 (List.min?_mem ‹(ls.map (·.2)).min? = some s›)
    exact ⟨⟨x, hx⟩, List.mem_attach _ _, by simp [hxs]⟩

/-- The tree over the entries `es`, given in increasing order, and the nodes of more than two
children found; `none` when there are no entries. -/
def reveal (labels : Labels m ι) :
    List ι → ExceptT String m (Option (ReductionTree ι × List (WideNode ι)))
  | [] => pure none
  | i :: es => do
    let ls ← labels i es
    if ls.length ≠ es.length then
      throw s!"the probes gave {ls.length} labels for {es.length} entries"
    some <$> build labels i (.leaf i) (es.zip ls)

end Reconstruction

/-! ## What the reconstruction returns on the meets of a tree -/

section Correctness

variable {ι : Type}

/-- The subtrees beside the path from the root down to the leaf `i`, the one nearest the leaf
first. -/
private def siblings [DecidableEq ι] (i : ι) : ReductionTree ι → List (ReductionTree ι)
  | .leaf _ => []
  | .node a b => if i ∈ a.leaves then siblings i a ++ [b] else siblings i b ++ [a]

/-- `g` labels the trees `ws` from `a` on: an entry of a tree is labelled by `a` plus the number
of entries of that tree and of the trees before it. -/
private def Labelled (g : ι → Nat) : Nat → List (ReductionTree ι) → Prop
  | _, [] => True
  | a, w :: ws => (∀ k ∈ w.leaves, g k = a + w.leaves.length) ∧ Labelled g (a + w.leaves.length) ws

private theorem labelled_append {g : ι → Nat} :
    ∀ {a : Nat} {xs ys : List (ReductionTree ι)},
      Labelled g a (xs ++ ys) ↔
        Labelled g a xs ∧ Labelled g (a + (xs.map (·.leaves.length)).sum) ys
  | a, [], ys => by simp [Labelled]
  | a, w :: xs, ys => by
    simp only [List.cons_append, Labelled, labelled_append, List.map_cons, List.sum_cons,
      Nat.add_assoc, and_assoc]

private theorem labelled_congr {g g' : ι → Nat} :
    ∀ {a : Nat} {ws : List (ReductionTree ι)}, (∀ w ∈ ws, ∀ k ∈ w.leaves, g k = g' k) →
      Labelled g a ws → Labelled g' a ws
  | _, [], _, _ => trivial
  | _, w :: _, h, ⟨hw, hws⟩ =>
    ⟨fun k hk => (h w List.mem_cons_self k hk).symm.trans (hw k hk),
      labelled_congr (fun w' hw' => h w' (List.mem_cons_of_mem _ hw')) hws⟩

private theorem lt_of_labelled {g : ι → Nat} :
    ∀ {a : Nat} {ws : List (ReductionTree ι)}, Labelled g a ws →
      ∀ w ∈ ws, ∀ k ∈ w.leaves, a < g k
  | _, [], _ => by simp
  | a, w :: ws, ⟨hw, hws⟩ => by
    intro w' hw' k hk
    rcases List.mem_cons.1 hw' with rfl | hw'
    · rw [hw k hk]
      exact Nat.lt_add_of_pos_right (w'.length_leaves ▸ Nat.succ_pos _)
    · exact (Nat.le_add_right a _).trans_lt (lt_of_labelled hws w' hw' k hk)

variable [DecidableEq ι]

private theorem perm_siblings {i : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves) :
    t.leaves.Perm (i :: (siblings i t).flatMap ReductionTree.leaves) := by
  induction t with
  | leaf x =>
    simp only [ReductionTree.leaves, List.mem_singleton] at hi
    subst hi
    simp [siblings, ReductionTree.leaves]
  | node a b ha hb =>
    simp only [siblings]
    split
    · rename_i hia
      simp only [ReductionTree.leaves, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
        List.append_nil, ← List.cons_append]
      exact (ha hia).append (List.Perm.refl _)
    · rename_i hia
      have hib : i ∈ b.leaves := by
        simp only [ReductionTree.leaves, List.mem_append] at hi
        exact hi.resolve_left hia
      simp only [ReductionTree.leaves, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
        List.append_nil, ← List.cons_append]
      exact List.perm_append_comm.trans ((hb hib).append (List.Perm.refl _))

private theorem length_leaves_siblings {i : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves) :
    t.leaves.length = 1 + ((siblings i t).map (·.leaves.length)).sum := by
  rw [(perm_siblings hi).length_eq, List.length_cons, List.length_flatMap, Nat.add_comm]

private theorem subset_of_mem_siblings {i : ι} {t w : ReductionTree ι}
    (hw : w ∈ siblings i t) {x : ι} (hx : x ∈ w.leaves) : x ∈ t.leaves := by
  induction t with
  | leaf y => simp [siblings] at hw
  | node a b ha hb =>
    simp only [siblings] at hw
    simp only [ReductionTree.leaves, List.mem_append]
    split at hw
    · rcases List.mem_append.1 hw with hw | hw
      · exact .inl (ha hw)
      · simp only [List.mem_singleton] at hw
        exact .inr (hw ▸ hx)
    · rcases List.mem_append.1 hw with hw | hw
      · exact .inr (hb hw)
      · simp only [List.mem_singleton] at hw
        exact .inl (hw ▸ hx)

private theorem length_meetLeaves_le (i j : ι) (t : ReductionTree ι) :
    (meetLeaves i j t).length ≤ t.leaves.length := by
  induction t with
  | leaf x => simp [meetLeaves, ReductionTree.leaves]
  | node a b ha hb =>
    simp only [meetLeaves, ReductionTree.leaves, List.length_append]
    split
    · exact Nat.le_trans ha (Nat.le_add_right _ _)
    · split
      · exact Nat.le_trans hb (Nat.le_add_left _ _)
      · simp

/-- The meet of two leaves of a subtree beside the path is their meet in that subtree. -/
private theorem meetLeaves_of_mem_siblings {i : ι} {t w : ReductionTree ι} (hnd : t.leaves.Nodup)
    (hw : w ∈ siblings i t) {b k : ι} (hb : b ∈ w.leaves) (hk : k ∈ w.leaves) :
    meetLeaves b k t = meetLeaves b k w := by
  induction t with
  | leaf y => simp [siblings] at hw
  | node l r hl hr =>
    simp only [ReductionTree.leaves, List.nodup_append] at hnd
    obtain ⟨hnl, hnr, hlr⟩ := hnd
    simp only [siblings] at hw
    simp only [meetLeaves]
    split at hw
    · rcases List.mem_append.1 hw with hw | hw
      · rw [ite_eq_left ⟨subset_of_mem_siblings hw hb, subset_of_mem_siblings hw hk⟩]
        exact hl hnl hw
      · simp only [List.mem_singleton] at hw
        subst hw
        rw [ite_eq_right fun h => hlr b h.1 b hb rfl, ite_eq_left ⟨hb, hk⟩]
    · rcases List.mem_append.1 hw with hw | hw
      · have hbr := subset_of_mem_siblings hw hb
        rw [ite_eq_right fun h => hlr b h.1 b hbr rfl,
          ite_eq_left ⟨hbr, subset_of_mem_siblings hw hk⟩]
        exact hr hnr hw
      · simp only [List.mem_singleton] at hw
        subst hw
        rw [ite_eq_left ⟨hb, hk⟩]

/-- Against the leaf `i`, a leaf of the `u`-th subtree beside the path meets in a subtree of one
plus the leaves of the first `u + 1` of them. -/
private theorem labelled_siblings {i : ι} {t : ReductionTree ι} (hnd : t.leaves.Nodup)
    (hi : i ∈ t.leaves) : Labelled (fun k => (meetLeaves i k t).length) 1 (siblings i t) := by
  induction t with
  | leaf x => simp [siblings, Labelled]
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.nodup_append] at hnd
    obtain ⟨hna, hnb, hab⟩ := hnd
    simp only [siblings]
    split
    · rename_i hia
      refine labelled_append.2 ⟨labelled_congr (fun w hw k hk => ?_) (ha hna hia), ?_, trivial⟩
      · simp only [meetLeaves, ite_eq_left (And.intro hia (subset_of_mem_siblings hw hk))]
      · intro k hk
        simp only [meetLeaves]
        rw [ite_eq_right fun h => hab k h.2 k hk rfl, ite_eq_right fun h => hab i hia i h.1 rfl,
          List.length_append, length_leaves_siblings hia]
    · rename_i hia
      have hib : i ∈ b.leaves := by
        simp only [ReductionTree.leaves, List.mem_append] at hi
        exact hi.resolve_left hia
      refine labelled_append.2 ⟨labelled_congr (fun w hw k hk => ?_) (hb hnb hib), ?_, trivial⟩
      · simp only [meetLeaves, ite_eq_right (fun h : i ∈ a.leaves ∧ _ => hia h.1),
          ite_eq_left (And.intro hib (subset_of_mem_siblings hw hk))]
      · intro k hk
        simp only [meetLeaves]
        rw [ite_eq_right fun h => hia h.1, ite_eq_right fun h => hab k hk k h.2 rfl,
          List.length_append,
          length_leaves_siblings hib, Nat.add_comm a.leaves.length]

/-- When `i` is the smallest leaf, `canon t` is the chain from `i` through the canonical subtrees
beside its path, nearest first. -/
private theorem canon_eq_foldl [LinearOrder ι] {i : ι} {t : ReductionTree ι} (hi : i ∈ t.leaves)
    (hmin : ∀ x ∈ t.leaves, i ≤ x) :
    canon t = (siblings i t).foldl (fun a w => .node a (canon w)) (.leaf i) := by
  induction t with
  | leaf x =>
    simp only [ReductionTree.leaves, List.mem_singleton] at hi
    subst hi
    rfl
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.mem_append] at hmin
    by_cases hia : i ∈ a.leaves
    · have hma : minLeaf a = i :=
        le_antisymm (minLeaf_le hia) (hmin _ (.inl (minLeaf_mem a)))
      simp only [canon, siblings, ite_eq_left hia,
        ite_eq_left (show minLeaf a ≤ minLeaf b from hma ▸ hmin _ (.inr (minLeaf_mem b))),
        List.foldl_append, ← ha hia fun x hx => hmin x (.inl hx)]
      rfl
    · have hib : i ∈ b.leaves := by
        simp only [ReductionTree.leaves, List.mem_append] at hi
        exact hi.resolve_left hia
      have hmb : minLeaf b = i :=
        le_antisymm (minLeaf_le hib) (hmin _ (.inr (minLeaf_mem b)))
      have hlt : minLeaf b < minLeaf a :=
        hmb ▸ lt_of_le_of_ne (hmin _ (.inl (minLeaf_mem a)))
          fun h => hia (h ▸ minLeaf_mem a)
      simp only [canon, siblings, ite_eq_right hia, ite_eq_right (not_le.2 hlt),
        List.foldl_append, ← hb hib fun x hx => hmin x (.inr hx)]
      rfl

private theorem le_sum_of_mem {x : Nat} : ∀ {l : List Nat}, x ∈ l → x ≤ l.sum
  | _ :: _, .head _ => Nat.le_add_right _ _
  | _ :: _, .tail _ h => (le_sum_of_mem h).trans (Nat.le_add_left _ _)

private theorem zip_map_self {α β : Type} (f : α → β) :
    ∀ l : List α, l.zip (l.map f) = l.map fun x => (x, f x)
  | [] => rfl
  | x :: l => by simp [zip_map_self f l]

variable [LinearOrder ι] {m : Type → Type} [Monad m] [LawfulMonad m]

/-- The labels of a pure answer `f`. -/
private def pureLabels (f : ι → ι → Nat) : Labels m ι := fun b ks => pure (ks.map (f b))

omit [DecidableEq ι] [LinearOrder ι] [LawfulMonad m] in
private theorem parts_nil_of_eq {labels : Labels m ι} {s : Nat} {ks : List ι} (hks : ks = []) :
    parts labels s ks = pure [] := by
  subst hks
  rw [parts]

omit [DecidableEq ι] [LinearOrder ι] in
private theorem parts_one (f : ι → ι → Nat) {s : Nat} {b : ι} {gs ks : List ι}
    (hks : ks = b :: gs) (h : ∀ k ∈ gs, f b k < s) :
    parts (pureLabels (m := m) f) s ks =
      pure [⟨(b, gs.map fun k => (k, f b k)), by simp [hks]⟩] := by
  subst hks
  rw [parts]
  have hps : gs.zip (gs.map (f b)) = gs.map fun k => (k, f b k) := zip_map_self _ gs
  have hany : ((gs.map fun k => (k, f b k)).any fun p => decide (s < p.2)) = false := by
    simp only [List.any_eq_false, List.mem_map, decide_eq_true_eq, not_lt]
    rintro _ ⟨k, hk, rfl⟩
    exact (h k hk).le
  have hfilt : (gs.map fun k => (k, f b k)).filter (fun p => decide (p.2 = s)) = [] := by
    simp only [List.filter_eq_nil_iff, List.mem_map, decide_eq_true_eq]
    rintro _ ⟨k, hk, rfl⟩
    exact (h k hk).ne
  have hkeep : (gs.map fun k => (k, f b k)).filter (fun p => decide (p.2 < s)) =
      gs.map fun k => (k, f b k) := by
    simp only [List.filter_eq_self, List.mem_map, decide_eq_true_eq]
    rintro _ ⟨k, hk, rfl⟩
    exact h k hk
  simp only [pureLabels, pure_bind, hps, List.length_map, ne_eq, not_true_eq_false, ite_false,
    hany, Bool.false_eq_true]
  rw [parts_nil_of_eq (by rw [hps, hfilt, List.map_nil])]
  simp only [pure_bind, List.map_nil, hkeep]

omit [DecidableEq ι] in
/-- The reconstruction places the trees `ws` labelled from the subtree `acc`: their entries in
increasing order `L`, labelled against `i`, join `acc` one after the other, each in its canonical
form. -/
private theorem build_foldl (f : ι → ι → Nat) (i : ι) :
    ∀ (ws : List (ReductionTree ι)) (acc : ReductionTree ι) (L : List ι),
      L.Pairwise (· < ·) → L.Perm (ws.flatMap ReductionTree.leaves) →
      Labelled (f i) acc.leaves.length ws →
      (∀ w ∈ ws, ∀ b ∈ w.leaves, ∀ k ∈ w.leaves, b ≠ k → f b k ≤ w.leaves.length) →
      (∀ w ∈ ws, ∀ (b : ι) (L' : List ι), (b :: L').Pairwise (· < ·) → (b :: L').Perm w.leaves →
        build (pureLabels (m := m) f) b (.leaf b) (L'.map fun k => (k, f b k)) =
          pure (canon w, [])) →
      build (pureLabels (m := m) f) i acc (L.map fun k => (k, f i k)) =
        pure (ws.foldl (fun a w => .node a (canon w)) acc, [])
  | [], acc, L, _, hperm, _, _, _ => by
    have hL : L = [] := List.Perm.eq_nil (by simpa using hperm)
    subst hL
    rw [build]
    rfl
  | w :: ws, acc, L, hsort, hperm, ⟨hw, hws⟩, hsize, hsub => by
    have hnd : (w.leaves ++ ws.flatMap ReductionTree.leaves).Nodup := by
      simpa using hperm.nodup_iff.1 (hsort.imp (fun h => ne_of_lt h))
    obtain ⟨hnw, -, hdisj⟩ := List.nodup_append.1 hnd
    set s := acc.leaves.length + w.leaves.length with hs
    have hmemL : ∀ k, k ∈ L ↔ k ∈ w.leaves ∨ ∃ w' ∈ ws, k ∈ w'.leaves := fun k => by
      simp [hperm.mem_iff]
    -- Labels of later trees are larger than `s`.
    have hlater : ∀ k, (∃ w' ∈ ws, k ∈ w'.leaves) → s < f i k := fun k ⟨w', hw', hk⟩ =>
      lt_of_labelled hws w' hw' k hk
    have hlab : ∀ k ∈ L, f i k = s ↔ k ∈ w.leaves := fun k hk => by
      refine ⟨fun h => ((hmemL k).1 hk).resolve_right fun h' => (hlater k h').ne' h,
        fun h => hw k h⟩
    obtain ⟨k₀, hk₀⟩ : ∃ k, k ∈ w.leaves := ⟨minLeaf w, minLeaf_mem w⟩
    have hmin : ((L.map fun k => (k, f i k)).map (·.2)).min? = some s := by
      rw [List.map_map, List.min?_eq_some_iff]
      refine ⟨List.mem_map.2 ⟨k₀, (hmemL k₀).2 (.inl hk₀), hw k₀ hk₀⟩, ?_⟩
      simp only [List.mem_map, Function.comp_apply]
      rintro _ ⟨k, hk, rfl⟩
      rcases (hmemL k).1 hk with h | h
      · exact (hw k h).ge
      · exact (hlater k h).le
    -- The group of the smallest label is the leaves of `w`, in increasing order.
    set G := L.filter fun k => f i k = s with hG
    have hgroup : ((L.map fun k => (k, f i k)).filter (·.2 = s)).map (·.1) = G := by
      simp [List.filter_map, Function.comp_def, hG]
    have hGsort : G.Pairwise (· < ·) := hsort.filter _
    have hGperm : G.Perm w.leaves := by
      refine (List.perm_ext_iff_of_nodup (hGsort.imp fun h => ne_of_lt h) hnw).2 fun k => ?_
      simp only [hG, List.mem_filter, decide_eq_true_eq]
      exact ⟨fun ⟨hk, h⟩ => (hlab k hk).1 h, fun h => ⟨(hmemL k).2 (.inl h), hw k h⟩⟩
    obtain ⟨b, gs, hbg⟩ : ∃ b gs, G = b :: gs := by
      cases hc : G with
      | nil => exact absurd (hGperm.mem_iff.2 hk₀) (by simp [hc])
      | cons b gs => exact ⟨b, gs, rfl⟩
    rw [hbg] at hGsort hGperm
    have hbw : b ∈ w.leaves := hGperm.mem_iff.1 List.mem_cons_self
    have hacc : 0 < acc.leaves.length := acc.length_leaves ▸ Nat.succ_pos _
    have hpart : ∀ k ∈ gs, f b k < s := fun k hk =>
      (hsize w List.mem_cons_self b hbw k (hGperm.mem_iff.1 (List.mem_cons_of_mem _ hk))
        (ne_of_lt (List.rel_of_pairwise_cons hGsort hk))).trans_lt (by omega)
    -- The entries left are the leaves of the later trees.
    set L' := L.filter fun k => f i k ≠ s with hL'
    have hrest : (L.map fun k => (k, f i k)).filter (·.2 ≠ s) = L'.map fun k => (k, f i k) := by
      simp [List.filter_map, Function.comp_def, hL']
    have hL'perm : L'.Perm (ws.flatMap ReductionTree.leaves) := by
      refine (List.perm_ext_iff_of_nodup ((hsort.filter _).imp fun h => ne_of_lt h)
        (List.nodup_append.1 hnd).2.1).2 fun k => ?_
      simp only [List.mem_filter, decide_eq_true_eq, List.mem_flatMap]
      constructor
      · rintro ⟨hk, h⟩
        exact ((hmemL k).1 hk).resolve_left fun h' => h (hw k h')
      · intro h
        exact ⟨(hmemL k).2 (.inr h), (hlater k h).ne'⟩
    have hsubw := hsub w List.mem_cons_self b gs hGsort hGperm
    have hrec := build_foldl f i ws (.node acc (canon w)) L' (hsort.filter _) hL'perm
      (by
        simp only [ReductionTree.leaves, List.length_append,
          (leaves_canon_perm w).length_eq]
        exact hws)
      (fun w' hw' => hsize w' (List.mem_cons_of_mem _ hw'))
      (fun w' hw' => hsub w' (List.mem_cons_of_mem _ hw'))
    rw [build]
    split
    · rename_i h
      rw [hmin] at h
      exact absurd h (by simp)
    · rename_i s' h
      rw [hmin] at h
      cases h
      have hlen : acc.leaves.length + G.length = s := by
        rw [hbg, hGperm.length_eq]
      simp only [hgroup, hlen, ne_eq, not_true_eq_false, ite_false]
      rw [parts_one f (hgroup.trans hbg) hpart]
      simp only [pure_bind, List.mapM_cons, List.mapM_nil, hsubw, List.length_cons,
        List.length_nil, List.foldl_cons, List.foldl_nil, hrest, hrec]
      simp

/-- From the smallest leaf `b` of a tree `t` without repeated leaves, labelled by the sizes of the
meets in `t`, the reconstruction returns `canon t` and no wide node. -/
private theorem build_canon (f : ι → ι → Nat) :
    ∀ (n : Nat) (t : ReductionTree ι), t.leaves.length = n → t.leaves.Nodup →
      (∀ b ∈ t.leaves, ∀ k ∈ t.leaves, b ≠ k → f b k = (meetLeaves b k t).length) →
      ∀ (b : ι) (L : List ι), (b :: L).Pairwise (· < ·) → (b :: L).Perm t.leaves →
        build (pureLabels (m := m) f) b (.leaf b) (L.map fun k => (k, f b k)) =
          pure (canon t, []) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro t hn hnd hf b L hsort hperm
  have hb : b ∈ t.leaves := hperm.subset List.mem_cons_self
  have hmin : ∀ x ∈ t.leaves, b ≤ x := by
    intro x hx
    rcases List.mem_cons.1 (hperm.symm.subset hx) with rfl | hx
    · exact le_rfl
    · exact ((List.pairwise_cons.1 hsort).1 x hx).le
  have hsib := perm_siblings hb
  have hnd' := hsib.nodup_iff.1 hnd
  have hbw : ∀ w ∈ siblings b t, b ∉ w.leaves := fun w hw hbw =>
    (List.nodup_cons.1 hnd').1 (List.mem_flatMap.2 ⟨w, hw, hbw⟩)
  have hndw : ∀ w ∈ siblings b t, w.leaves.Nodup := fun w hw =>
    (List.nodup_flatMap.1 (List.nodup_cons.1 hnd').2).1 w hw
  rw [canon_eq_foldl hb hmin]
  refine build_foldl f b (siblings b t) (.leaf b) L (List.pairwise_cons.1 hsort).2
    (List.Perm.cons_inv (hperm.trans hsib)) ?_ ?_ ?_
  · refine labelled_congr (fun w hw k hk => ?_) (labelled_siblings hnd hb)
    exact (hf b hb k (subset_of_mem_siblings hw hk) fun h => hbw w hw (h ▸ hk)).symm
  · intro w hw b' hb' k hk hne
    rw [hf b' (subset_of_mem_siblings hw hb') k (subset_of_mem_siblings hw hk) hne,
      meetLeaves_of_mem_siblings hnd hw hb' hk]
    exact length_meetLeaves_le _ _ _
  · intro w hw b' L' hsort' hperm'
    refine ih w.leaves.length ?_ w rfl (hndw w hw) (fun x hx y hy hxy => ?_) b' L' hsort' hperm'
    · have := le_sum_of_mem (List.mem_map_of_mem (f := (·.leaves.length)) hw)
      rw [← hn, length_leaves_siblings hb]
      omega
    · rw [hf x (subset_of_mem_siblings hw hx) y (subset_of_mem_siblings hw hy) hxy,
        meetLeaves_of_mem_siblings hnd hw hx hy]

/-- **Reconstruction.** Labels that give, for any two distinct entries, the number of entries of
their meet in a binary tree `t` without repeated leaves make `reveal` return `canon t` and no wide
node. `canon t` has the leaves, the meets and the depth of `t` (`leaves_canon_perm`,
`meetLeaves_canon_perm`, `depth_canon`), and it evaluates as `t` under a commutative step
(`eval_canon`). -/
theorem reveal_eq_canon (f : ι → ι → Nat) {t : ReductionTree ι} (hnd : t.leaves.Nodup)
    (hf : ∀ i ∈ t.leaves, ∀ j ∈ t.leaves, i ≠ j → f i j = (meetLeaves i j t).length)
    {es : List ι} (hes : es.Pairwise (· < ·)) (hperm : es.Perm t.leaves) :
    reveal (m := m) (fun i ks => pure (ks.map (f i))) es = pure (some (canon t, [])) := by
  match es, hes, hperm with
  | [], _, hperm =>
    have h := t.length_leaves
    rw [hperm.symm.eq_nil] at h
    exact absurd h (by simp)
  | i :: es, hes, hperm =>
    rw [reveal]
    simp only [pure_bind, List.length_map, ne_eq, not_true_eq_false, ite_false, zip_map_self]
    rw [show (fun i ks => pure (ks.map (f i)) : Labels m ι) = pureLabels f from rfl,
      build_canon f _ t rfl hnd hf i es hes hperm]
    simp

end Correctness

end TorchLean.Reveal

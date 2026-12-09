/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Basic

/-!
# Probing a kernel for the meets of its tree

`TorchLean.Reveal.Basic` rebuilds the tree of a sum from labels, the sizes of the smallest
subtrees that hold two entries. This module computes the labels of a kernel from its results on
probe inputs, and proves that the probes reveal the tree of any fold that reads each entry once,
from a start value of zero units, with a step that obeys a few laws and runs of at least one entry:
the tree without the leaves of the start value, up to the order of the children of its nodes.

## Example

```lean
import TorchLean.Verify.Reveal.Native

open TorchLean.Reveal
open TorchLean.Tensor (ReduceOrder)

/-- A kernel: the pairwise sum of `n` values of `Float`. It runs on a list of probe inputs and
gives one result per input. -/
def oracle (n : Nat) (xs : List (Fin n → Float)) : Id (List Float) :=
  xs.map (ReduceOrder.pairwise.fold n (· + ·) 0)

-- The probes reveal its tree over 6 entries.
#eval (reveal ((float .binary64).labels (oracle 6)) (List.finRange 6)).run
```

`float .binary64` is the probe of binary64 values (`TorchLean.Reveal.Native`).

## The probes

A probe of the entries `i` and `j` holds `big` at `i`, `negBig` at `j`, units at some other
entries and zeros elsewhere. The result of a fold on it counts the units that are added outside
the meet of `i` and `j`, the smallest subtree that holds both: inside it they are absorbed by `big`
or `negBig`, which then cancel exactly. In a format of few digits the count of `n` units may not
be exact, and `big` may not absorb them all; so the entries are split into runs of `chunk`, each
probe puts units at one run, and the label is `n` minus the units counted over the runs.

- `Probe α`: the four values, the read-out of a result as a number of units, and the run length.
- `Probe.labels p oracle`: the `Labels` of a kernel. `oracle` runs the kernel on a list of input
  vectors and returns one result per vector, so a kernel on a device can run each batch of probes
  at once.
- `Probe.Laws p step`: what the proof needs of the values and of the step: units add exactly up to
  `chunk`, `big` and `negBig` absorb up to `chunk` units and cancel to zero units, and `read`
  reads a count.
- `reveal_eval`: on a fold of any tree over the entries and a start value of zero units,
  `reveal` returns the canonical form of the tree without the leaves of the start value, and no
  node of more than two children.
- `reveal_fold`: the same for `ReduceOrder.fold` in every order, at the order's tree
  `order.tree n`. For `ReduceOrder.ofTree t` whose leaves below `n` name each entry once, that tree
  is `t` with its leaves from `n` on removed, so the fold is revealed as that tree without the
  leaves of the start value, up to the order of children. For any other `t` the order's tree is
  the start value beside a left fold of the entries, and the probes reveal that left fold. The
  start value adds zero units to every probe, so no probe detects where it enters, or that it enters
  more than once: the revealed tree may be shallower than the order's.
- `Probe.check`: whether every probe counts, run by run, the units outside the meet of its two
  entries in a revealed tree, a node of more than two children counting as one meet.
  `TorchLean.Reveal.Kernel.reveal` rejects a record when one does not. On a binary tree that is
  the count of a fold in the tree whose step obeys the laws; a record with a wider node is checked
  against that node, not against the binary tree it writes for it.

## Revealing the tree of your own kernel

Write the kernel as a function from a list of input vectors to its results, in `IO` when it runs
outside Lean. Choose probe values in its format: `TorchLean.Reveal.Binary` gives them for the
binary formats, with the laws proved in FloatLib's model. With the function and the probe as a
`TorchLean.Reveal.Kernel`, `Kernel.reveal` returns the record of the tree over `n` entries, and
rejects one unless every probe counts the units outside the meet of its two entries in the
revealed tree (`Probe.check`): use it for a kernel outside Lean, whose results nothing proves to be
those of a fold. Without that check, `reveal (p.labels oracle) (List.finRange n)` returns the tree;
`reveal_fold` proves it right for a fold whose step satisfies the laws. A kernel that takes several
arrays, such as a dot product, is probed through one of them with the others fixed: the probe
vector as `x` and ones as `y`. A kernel with several results is probed at one of them.

## Trust

`reveal_eval` holds for the step of a fold in Lean that satisfies the laws. A native kernel is
outside Lean: the tree revealed from it describes its results on the probe inputs, on one build and
device. That a kernel adds in the same tree on other inputs is an assumption about it.

## References

- P. Xie, Y. Gao, Y. Wang and J. Xue, Revealing floating-point accumulation orders in
  software/hardware implementations, arXiv:2411.00442. https://arxiv.org/abs/2411.00442
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal

/-- The probe values of a carrier `α`. -/
structure Probe (α : Type) where
  /-- The value of the entries that hold nothing. -/
  zero : α
  /-- One unit. -/
  unit : α
  /-- The large value, which absorbs units. -/
  big : α
  /-- The negation of `big`, which cancels it exactly. -/
  negBig : α
  /-- The number of units of a result, or `none` when it is no whole number of units. -/
  read : α → Option Nat
  /-- The largest number of entries that hold units in one probe. -/
  chunk : Nat

namespace Probe

variable {α : Type} (p : Probe α)

/-- The number of runs of `p.chunk` consecutive entries among `n`: the probes per pair. -/
def chunks (n : Nat) : Nat := (n + p.chunk - 1) / p.chunk

/-- The probe of the entries `i` and `j` at run `c`: `big` at `i`, `negBig` at `j`, units at the
other entries of run `c`, and `zero` elsewhere. -/
def input {n : Nat} (i j : Fin n) (c : Nat) (k : Fin n) : α :=
  if k = i then p.big else if k = j then p.negBig else if k.val / p.chunk = c then p.unit
  else p.zero

/-- The probes of `labels i ks`: for each `k` of `ks` other than `i`, one probe per run. -/
def probes {n : Nat} (i : Fin n) (ks : List (Fin n)) : List (Fin n → α) :=
  ks.flatMap fun k => if k = i then [] else (List.range (p.chunks n)).map (p.input i k)

/-- The total number of units of a list of results. -/
def count : List α → Option Nat
  | [] => some 0
  | x :: xs => do
    let a ← p.read x
    let b ← count xs
    pure (a + b)

/-- The labels of the entries `ks` against `i` from the results of `probes i ks`, in order: `1`
at `i` itself, and otherwise `n` minus the units counted over the probes of the pair. -/
def decode {n : Nat} (i : Fin n) : List (Fin n) → List α → Option (List Nat)
  | [], _ => some []
  | k :: ks, outs =>
    if k = i then (1 :: ·) <$> decode i ks outs
    else do
      let units ← p.count (outs.take (p.chunks n))
      let rest ← decode i ks (outs.drop (p.chunks n))
      pure ((n - units) :: rest)

/-- The labels of a kernel. `oracle` runs the kernel on each input vector of a list and returns
its results in order. -/
def labels {m : Type → Type} [Monad m] {n : Nat} (oracle : List (Fin n → α) → m (List α)) :
    Labels m (Fin n) := fun i ks => do
  if p.chunk = 0 then throw "the probe has runs of no entries (chunk 0)"
  let xs := p.probes i ks
  let outs ← ExceptT.lift (oracle xs)
  if outs.length ≠ xs.length then
    throw s!"the kernel gave {outs.length} results for {xs.length} probes"
  match p.decode i ks outs with
  | some ls => pure ls
  | none => throw "a probe result is no whole number of units"

/-- What the proof of `reveal_eval` needs of the probe values and of the step of a fold.
`Count k x` says that `x` is exactly `k` units, `IsBig x` and `IsNegBig x` that `x` acts as `big`
or as `negBig`. -/
structure Laws (step : α → α → α) where
  /-- `Count k x`: `x` is `k` units. -/
  Count : Nat → α → Prop
  /-- `x` absorbs units and cancels `negBig`. -/
  IsBig : α → Prop
  /-- `x` absorbs units and cancels `big`. -/
  IsNegBig : α → Prop
  zero : Count 0 p.zero
  unit : Count 1 p.unit
  big : IsBig p.big
  negBig : IsNegBig p.negBig
  /-- Counts add exactly up to `chunk` units. -/
  count_step {a b : Nat} {x y : α} : Count a x → Count b y → a + b ≤ p.chunk →
    Count (a + b) (step x y)
  big_step {k : Nat} {x y : α} : IsBig x → Count k y → k ≤ p.chunk → IsBig (step x y)
  step_big {k : Nat} {x y : α} : Count k x → IsBig y → k ≤ p.chunk → IsBig (step x y)
  negBig_step {k : Nat} {x y : α} : IsNegBig x → Count k y → k ≤ p.chunk → IsNegBig (step x y)
  step_negBig {k : Nat} {x y : α} : Count k x → IsNegBig y → k ≤ p.chunk → IsNegBig (step x y)
  big_negBig {x y : α} : IsBig x → IsNegBig y → Count 0 (step x y)
  negBig_big {x y : α} : IsNegBig x → IsBig y → Count 0 (step x y)
  read {k : Nat} {x : α} : Count k x → p.read x = some k

end Probe

/-! ## The probe results of a fold -/

section Proof

variable {α : Type} {p : Probe α} {step : α → α → α} {n : Nat}

/-- An entry of run `c` other than `i` and `j`: one that holds a unit. -/
private def isInRun (ch : Nat) (i j : Fin n) (c : Nat) (y : Option (Fin n)) : Bool :=
  y.any fun k => decide (k ≠ i ∧ k ≠ j ∧ k.val / ch = c)

/-- The fold of a subtree `s` of a probe of `i` and `j` at run `c`: the units outside the meet
where `s` holds both, `big` or `negBig` where it holds one of them, and its units otherwise. -/
private def State (L : p.Laws step) (i j : Fin n) (c : Nat) (s : ReductionTree (Option (Fin n)))
    (x : α) : Prop :=
  if some i ∈ s.leaves then
    if some j ∈ s.leaves then
      L.Count (s.leaves.countP fun y =>
        isInRun p.chunk i j c y && decide (y ∉ meetLeaves (some i) (some j) s)) x
    else L.IsBig x
  else if some j ∈ s.leaves then L.IsNegBig x
  else L.Count (s.leaves.countP (isInRun p.chunk i j c)) x

private theorem not_mem_both {a b : ReductionTree (Option (Fin n))}
    (hnd : ((a.node b).leaves.filterMap id).Nodup) {k : Fin n} (ha : some k ∈ a.leaves)
    (hb : some k ∈ b.leaves) : False := by
  rw [ReductionTree.leaves, List.filterMap_append, List.nodup_append] at hnd
  exact hnd.2.2 k (List.mem_filterMap.2 ⟨_, ha, rfl⟩) k (List.mem_filterMap.2 ⟨_, hb, rfl⟩) rfl

private theorem state_eval (L : p.Laws step) {start : α} (hstart : L.Count 0 start) {i j : Fin n}
    (hij : i ≠ j) (c : Nat) :
    ∀ s : ReductionTree (Option (Fin n)), (s.leaves.filterMap id).Nodup →
      s.leaves.countP (isInRun p.chunk i j c) ≤ p.chunk →
      State L i j c s (s.eval step (·.elim start (p.input i j c)))
  | .leaf none, _, _ => by
    simpa [State, ReductionTree.leaves, ReductionTree.eval, isInRun] using hstart
  | .leaf (some k), _, _ => by
    by_cases hki : k = i
    · subst hki
      simpa [State, ReductionTree.leaves, ReductionTree.eval, Probe.input, Ne.symm hij] using L.big
    by_cases hkj : k = j
    · subst hkj
      simpa [State, ReductionTree.leaves, ReductionTree.eval, Probe.input, hki, Ne.symm hki]
        using L.negBig
    by_cases hc : k.val / p.chunk = c
    · simpa [State, ReductionTree.leaves, ReductionTree.eval, Probe.input, isInRun, hki, hkj,
        Ne.symm hki, Ne.symm hkj, hc] using L.unit
    · simpa [State, ReductionTree.leaves, ReductionTree.eval, Probe.input, isInRun, hki, hkj,
        Ne.symm hki, Ne.symm hkj, hc] using L.zero
  | .node a b, hnd, hcap => by
    have hnd' := hnd
    rw [ReductionTree.leaves, List.filterMap_append, List.nodup_append] at hnd'
    rw [ReductionTree.leaves, List.countP_append] at hcap
    have ha := state_eval L hstart hij c a hnd'.1 (by omega)
    have hb := state_eval L hstart hij c b hnd'.2.1 (by omega)
    have hcapa := List.countP_mono_left (l := a.leaves) (p := fun y =>
      isInRun p.chunk i j c y && decide (y ∉ meetLeaves (some i) (some j) a))
      (q := isInRun p.chunk i j c) fun _ _ h => by simp_all
    have hcapb := List.countP_mono_left (l := b.leaves) (p := fun y =>
      isInRun p.chunk i j c y && decide (y ∉ meetLeaves (some i) (some j) b))
      (q := isInRun p.chunk i j c) fun _ _ h => by simp_all
    simp only [ReductionTree.eval]
    generalize a.eval step (·.elim start (p.input i j c)) = va at ha
    generalize b.eval step (·.elim start (p.input i j c)) = vb at hb
    -- A count of a subtree that does not hold `i` and `j` together is the same outside a meet of
    -- the other subtree.
    have outside : ∀ {u w : ReductionTree (Option (Fin n))},
        (∀ k : Fin n, some k ∈ u.leaves → some k ∈ w.leaves → False) →
        (w.leaves.countP fun y => isInRun p.chunk i j c y &&
          decide (y ∉ meetLeaves (some i) (some j) u)) =
          w.leaves.countP (isInRun p.chunk i j c) := by
      intro u w hdis
      refine List.countP_congr fun y hy => ?_
      cases y with
      | none => simp [isInRun]
      | some k =>
        simp only [Bool.and_eq_true, decide_eq_true_eq, and_iff_left_iff_imp]
        exact fun _ hk => hdis k ((meetLeaves_sublist _ _ u).subset hk) hy
    have dis : ∀ k : Fin n, some k ∈ a.leaves → some k ∈ b.leaves → False :=
      fun k ha hb => not_mem_both hnd ha hb
    by_cases hia : some i ∈ a.leaves <;> by_cases hib : some i ∈ b.leaves
    · exact (dis i hia hib).elim
    · by_cases hja : some j ∈ a.leaves
      · have hjb : some j ∉ b.leaves := fun h => dis j hja h
        simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
        simp only [State, ReductionTree.leaves, List.mem_append, hia, hja, true_or, ite_true,
          meetLeaves, and_self]
        rw [List.countP_append, outside dis]
        exact L.count_step ha hb (by omega)
      · by_cases hjb : some j ∈ b.leaves
        · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
          simp only [State, ReductionTree.leaves, List.mem_append, hia, hjb, true_or, or_true,
            ite_true, meetLeaves, hja, hib, and_false, false_and, ite_false]
          rw [List.countP_eq_zero.2 fun y hy h => by
            simp only [Bool.and_eq_true, decide_eq_true_eq] at h
            exact h.2 (List.mem_append.1 hy)]
          exact L.big_negBig ha hb
        · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
          simp only [State, ReductionTree.leaves, List.mem_append, hia, hib, hja, hjb, true_or,
            or_self, ite_true, ite_false]
          exact L.big_step ha hb (by omega)
    · by_cases hjb : some j ∈ b.leaves
      · have hja : some j ∉ a.leaves := fun h => dis j h hjb
        simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
        simp only [State, ReductionTree.leaves, List.mem_append, hib, hjb, or_true, ite_true,
          meetLeaves, hia, false_and, ite_false, and_self]
        rw [List.countP_append, outside fun k hb ha => dis k ha hb]
        exact L.count_step ha hb (by omega)
      · by_cases hja : some j ∈ a.leaves
        · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
          simp only [State, ReductionTree.leaves, List.mem_append, hib, hja, true_or, or_true,
            ite_true, meetLeaves, hia, hjb, and_false, false_and, ite_false]
          rw [List.countP_eq_zero.2 fun y hy h => by
            simp only [Bool.and_eq_true, decide_eq_true_eq] at h
            exact h.2 (List.mem_append.1 hy)]
          exact L.negBig_big ha hb
        · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
          simp only [State, ReductionTree.leaves, List.mem_append, hia, hib, hja, hjb, or_true,
            or_self, ite_true, ite_false]
          exact L.step_big ha hb (by omega)
    · by_cases hja : some j ∈ a.leaves <;> by_cases hjb : some j ∈ b.leaves
      · exact (dis j hja hjb).elim
      · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
        simp only [State, ReductionTree.leaves, List.mem_append, hia, hib, hja, hjb, true_or,
          or_self, ite_true, ite_false]
        exact L.negBig_step ha hb (by omega)
      · simp only [State, hia, hib, hja, hjb, ite_true, ite_false] at ha hb
        simp only [State, ReductionTree.leaves, List.mem_append, hia, hib, hja, hjb, or_true,
          or_self, ite_true, ite_false]
        exact L.step_negBig ha hb (by omega)
      · simp only [State, hia, hib, hja, hjb, ite_false] at ha hb
        simp only [State, ReductionTree.leaves, List.mem_append, hia, hib, hja, hjb, or_self,
          ite_false]
        rw [List.countP_append]
        exact L.count_step ha hb (by omega)

/-- At most `ch` entries of a list without repeats lie in one run of `ch`. -/
private theorem countP_isInRun_le {ch : Nat} (hch : 0 < ch) {i j : Fin n} {c : Nat}
    {l : List (Option (Fin n))} (hnd : (l.filterMap id).Nodup) :
    l.countP (isInRun ch i j c) ≤ ch := by
  have hl : l.countP (isInRun ch i j c) ≤
      (((l.filterMap id).map Fin.val).filter fun x => x / ch = c).length := by
    rw [List.filter_map, List.length_map, ← List.countP_eq_length_filter, List.countP_filterMap]
    refine List.countP_mono_left fun y _ => ?_
    cases y <;> simp_all [isInRun]
  refine hl.trans ?_
  have hsub : (((l.filterMap id).map Fin.val).filter fun x => x / ch = c).Subperm
      (List.range' (c * ch) ch) := by
    refine List.subperm_of_subset ((hnd.map Fin.val_injective).filter _) fun x hx => ?_
    have hx : x / ch = c := by simpa using (List.mem_filter.1 hx).2
    rw [List.mem_range'_1]
    have h1 := Nat.div_mul_le_self x ch
    have h2 := Nat.lt_div_mul_add (a := x) hch
    rw [hx] at h1 h2
    omega
  simpa using hsub.length_le

private theorem sum_map_add {β : Type} (l : List β) (f g : β → Nat) :
    (l.map fun x => f x + g x).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_range_ite (q r : Nat) :
    ((List.range r).map fun c => if q = c then 1 else 0).sum = if q < r then 1 else 0 := by
  induction r with
  | zero => simp
  | succ r ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    by_cases hq : q = r
    · simp [hq]
    · by_cases hqr : q < r
      · simp [hq, hqr, show q < r + 1 by omega]
      · simp [hq, hqr, show ¬q < r + 1 by omega]

/-- Summed over the runs, the counts of the units of each run count the entries other than `i` and
`j`. -/
private theorem sum_countP_isInRun {ch r : Nat} {i j : Fin n} (hr : ∀ k : Fin n, k.val / ch < r)
    (P : Option (Fin n) → Bool) (l : List (Option (Fin n))) :
    ((List.range r).map fun c => l.countP fun y => isInRun ch i j c y && P y).sum =
      l.countP fun y => y.any (fun k => decide (k ≠ i ∧ k ≠ j)) && P y := by
  induction l with
  | nil => simp
  | cons y l ih =>
    simp only [List.countP_cons]
    rw [sum_map_add, ih]
    congr 1
    cases y with
    | none => simp [isInRun]
    | some k =>
      by_cases hki : k = i
      · subst hki
        simp [isInRun]
      by_cases hkj : k = j
      · subst hkj
        simp [isInRun]
      by_cases hP : P (some k)
      · have := sum_range_ite (k.val / ch) r
        simp only [hr k, ite_true] at this
        simpa [isInRun, hki, hkj, hP] using this
      · simp [isInRun, hP]

/-- The entries outside a meet and the entries of the meet are all the entries. -/
private theorem countP_outside_add {i j : Option (Fin n)} :
    ∀ t : ReductionTree (Option (Fin n)), (t.leaves.filterMap id).Nodup →
      (t.leaves.countP fun y => y.isSome && decide (y ∉ meetLeaves i j t)) +
        (meetLeaves i j t).countP Option.isSome = t.leaves.countP Option.isSome
  | .leaf x, _ => by cases x <;> simp [meetLeaves, ReductionTree.leaves]
  | .node a b, hnd => by
    have hnd' := hnd
    rw [ReductionTree.leaves, List.filterMap_append, List.nodup_append] at hnd'
    have dis : ∀ y ∈ b.leaves, y.isSome → y ∉ a.leaves := fun y hyb hs hya => by
      obtain ⟨k, rfl⟩ := Option.isSome_iff_exists.1 hs
      exact not_mem_both hnd hya hyb
    have dis' : ∀ y ∈ a.leaves, y.isSome → y ∉ b.leaves := fun y hya hs hyb => by
      obtain ⟨k, rfl⟩ := Option.isSome_iff_exists.1 hs
      exact not_mem_both hnd hya hyb
    simp only [meetLeaves, ReductionTree.leaves]
    split
    · have ih := countP_outside_add (i := i) (j := j) a hnd'.1
      rw [List.countP_append, List.countP_append, List.countP_congr (l := b.leaves)
        (q := Option.isSome) fun y hy => by
          simp only [Bool.and_eq_true, decide_eq_true_eq, and_iff_left_iff_imp]
          exact fun hs hm => dis y hy hs ((meetLeaves_sublist _ _ a).subset hm)]
      omega
    · split
      · have ih := countP_outside_add (i := i) (j := j) b hnd'.2.1
        rw [List.countP_append, List.countP_append, List.countP_congr (l := a.leaves)
          (q := Option.isSome) fun y hy => by
            simp only [Bool.and_eq_true, decide_eq_true_eq, and_iff_left_iff_imp]
            exact fun hs hm => dis' y hy hs ((meetLeaves_sublist _ _ b).subset hm)]
        omega
      · rw [List.countP_eq_zero.2 fun y hy => by simp [hy]]
        simp

private theorem count_map {β : Type} (G : β → α) (h : β → Nat) :
    ∀ xs : List β, (∀ x ∈ xs, p.read (G x) = some (h x)) →
      p.count (xs.map G) = some (xs.map h).sum
  | [], _ => rfl
  | x :: xs, hG => by
    simp only [List.map_cons, Probe.count, hG x (by simp), List.sum_cons,
      count_map G h xs fun y hy => hG y (by simp [hy]), Option.bind_eq_bind, Option.bind_some,
      Option.pure_def]

private theorem decode_probes (i : Fin n) (F : (Fin n → α) → α) (h : Fin n → Nat → Nat)
    (hG : ∀ k, k ≠ i → ∀ c < p.chunks n, p.read (F (p.input i k c)) = some (h k c)) :
    ∀ ks : List (Fin n), p.decode i ks ((p.probes i ks).map F) =
      some (ks.map fun k => if k = i then 1 else n - ((List.range (p.chunks n)).map (h k)).sum)
  | [] => rfl
  | k :: ks => by
    have ih := decode_probes i F h hG ks
    by_cases hk : k = i
    · simp only [Probe.probes, List.flatMap_cons, hk, ite_true, List.nil_append,
        Probe.decode] at ih ⊢
      simp [ih]
    · have hlen : (((List.range (p.chunks n)).map (p.input i k)).map F).length = p.chunks n := by
        simp
      have hcount := count_map (p := p) (fun c => F (p.input i k c)) (h k) (List.range (p.chunks n))
        fun c hc => hG k hk c (List.mem_range.1 hc)
      simp only [Probe.probes, List.flatMap_cons, hk, ite_false, List.map_append] at ih ⊢
      rw [Probe.decode, ite_eq_right hk, List.take_left' hlen, List.drop_left' hlen, List.map_map,
        Function.comp_def, hcount, ih]
      simp [hk]

variable {m : Type → Type} [Monad m] [LawfulMonad m]

private theorem labels_pure (hchunk : 0 < p.chunk) (F : (Fin n → α) → α)
    (f : Fin n → Fin n → Nat)
    (hf : ∀ i ks, p.decode i ks ((p.probes i ks).map F) = some (ks.map (f i))) :
    p.labels (m := m) (fun xs => pure (xs.map F)) = fun i ks => pure (ks.map (f i)) := by
  funext i ks
  simp [Probe.labels, ExceptT.lift_pure, hf, Nat.pos_iff_ne_zero.1 hchunk]

/-- **Probing a fold.** On a fold of any tree whose entries are those of `Fin n`, from a start value
of zero units, the probes reveal the canonical form of the tree without the start leaves, and no
node of more than two children. -/
theorem reveal_eval (L : p.Laws step) (hchunk : 0 < p.chunk) {start : α}
    (hstart : L.Count 0 start) (t : ReductionTree (Option (Fin n)))
    (ht : (t.leaves.filterMap id).Perm (List.finRange n)) :
    reveal (p.labels (m := m) fun xs => pure (xs.map fun x => t.eval step (·.elim start x)))
        (List.finRange n) =
      pure ((ReduceOrder.prune id t).map fun t' => (canon t', [])) := by
  have hnd : (t.leaves.filterMap id).Nodup := ht.nodup_iff.2 (List.nodup_finRange n)
  have hr : ∀ k : Fin n, k.val / p.chunk < p.chunks n := fun k => by
    have := Nat.lt_div_mul_add (a := n + p.chunk - 1) hchunk
    exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; unfold Probe.chunks; omega)
  -- The label of `k` against `i`: `n` minus the units outside their meet over all runs.
  let h : Fin n → Fin n → Nat → Nat := fun i k c =>
    t.leaves.countP fun y => isInRun p.chunk i k c y && decide (y ∉ meetLeaves (some i) (some k) t)
  have hmem : ∀ k : Fin n, some k ∈ t.leaves := fun k =>
    List.mem_filterMap.1 (ht.mem_iff.2 (List.mem_finRange k)) |>.elim fun y hy => hy.2 ▸ hy.1
  rw [labels_pure (p := p) hchunk (fun x : Fin n → α => t.eval step fun y => y.elim start x)
      (fun i k => if k = i then 1 else n - ((List.range (p.chunks n)).map (h i k)).sum) fun i ks =>
    decode_probes (p := p) i (fun x : Fin n → α => t.eval step fun y => y.elim start x) (h i)
      (fun k hk c _ => by
        have hs := state_eval L hstart (Ne.symm hk) c t hnd (countP_isInRun_le hchunk hnd)
        simp only [State, hmem, ite_true] at hs
        exact L.read hs) ks]
  have hlabel : ∀ i k : Fin n, i ≠ k →
      n - ((List.range (p.chunks n)).map (h i k)).sum =
        ((meetLeaves (some i) (some k) t).filterMap id).length := by
    intro i k hik
    simp only [h]
    rw [sum_countP_isInRun hr, List.countP_congr (q := fun y =>
      y.isSome && decide (y ∉ meetLeaves (some i) (some k) t)) fun y _ => by
        cases y with
        | none => simp
        | some x =>
          simp only [Option.any_some, Option.isSome_some, Bool.true_and, Bool.and_eq_true,
            decide_eq_true_eq]
          constructor
          · exact fun h => h.2
          · intro hx
            refine ⟨⟨fun hxi => hx ?_, fun hxk => hx ?_⟩, hx⟩
            · subst hxi
              exact left_mem_meetLeaves (hmem _) (hmem k)
            · subst hxk
              exact right_mem_meetLeaves (hmem i) (hmem _)]
    have hsum := countP_outside_add (i := some i) (j := some k) t hnd
    have e : ∀ l : List (Option (Fin n)), (l.filterMap id).length = l.countP Option.isSome :=
      fun _ => List.length_filterMap_eq_countP
    rw [← e, ← e, ht.length_eq, List.length_finRange] at hsum
    omega
  cases hp : ReduceOrder.prune id t with
  | none =>
    have hl := ReduceOrder.leaves_prune id t
    rw [hp, Option.map_none, Option.getD_none] at hl
    rw [show List.finRange n = [] from (ht.symm.trans (hl ▸ List.Perm.refl _)).eq_nil]
    rfl
  | some t' =>
    have hl := ReduceOrder.leaves_prune id t
    rw [hp, Option.map_some, Option.getD_some] at hl
    rw [Option.map_some]
    refine reveal_eq_canon _ (hl ▸ hnd) (fun i hi k hk hik => ?_)
      (List.pairwise_lt_finRange n) (hl ▸ ht.symm)
    rw [ite_eq_right (Ne.symm hik), hlabel i k hik, meetLeaves_prune i k hp]

/-- **Probing a fold in an order.** On `ReduceOrder.fold` in any order over `n` entries, from a
start value of zero units, the probes reveal the canonical form of the order's tree without the
start leaves, and no node of more than two children. For `ReduceOrder.ofTree t` with `t` over the
entries, that is `canon t`. -/
theorem reveal_fold (L : p.Laws step) (hchunk : 0 < p.chunk) {start : α}
    (hstart : L.Count 0 start) (order : ReduceOrder) (n : Nat) :
    reveal (p.labels (m := m) fun xs => pure (xs.map (order.fold n step start)))
        (List.finRange n) =
      pure ((ReduceOrder.prune id (order.tree n)).map fun t => (canon t, [])) :=
  reveal_eval L hchunk hstart (order.tree n) (order.filterMap_leaves_tree_perm n)

end Proof

end TorchLean.Reveal

end

/-! ## Checking the results of the probes against a tree

The functions are public and their bodies are not exposed, so that their helpers stay private. -/

public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.Reveal

/-- A node of a tree, numbered after its children. -/
private structure Node where
  /-- The number of leaves under the node. -/
  size : Nat
  /-- The position of its first leaf among the leaves of the tree. -/
  lo : Nat
  /-- The position after its last leaf. -/
  hi : Nat
  /-- The numbers of its two children, `none` at a leaf. -/
  children : Option (Nat × Nat)
  /-- The number of its leaves in each run. -/
  runs : Array Nat

private instance : Inhabited Node :=
  ⟨{ size := 0, lo := 0, hi := 0, children := none, runs := #[] }⟩

/-- The nodes of a tree so far, the node of each entry, and the number of leaves so far. -/
private structure Index where
  nodes : Array Node
  leafOf : Array (Option Nat)
  leaves : Nat

/-- Appends the nodes of a tree over `Fin n` to `s`, children first, in runs of `chunk` entries of
which there are `runs`. -/
private def Probe.check.index {n : Nat} (chunk runs : Nat) : ReductionTree (Fin n) → Index → Index
  | .leaf e, ⟨nodes, leafOf, leaves⟩ =>
    let id := nodes.size
    ⟨nodes.push { size := 1, lo := leaves, hi := leaves + 1, children := none
                  runs := (Array.replicate runs 0).modify (e.val / chunk) (· + 1) },
      leafOf.set! e.val (some id), leaves + 1⟩
  | .node a b, s =>
    let s := index chunk runs a s
    let ia := s.nodes.size - 1
    let s := index chunk runs b s
    let ib := s.nodes.size - 1
    match s with
    | ⟨nodes, leafOf, leaves⟩ =>
      let na := nodes[ia]!
      let nb := nodes[ib]!
      ⟨nodes.push { size := na.size + nb.size, lo := na.lo, hi := nb.hi, children := some (ia, ib)
                    runs := Array.zipWith (· + ·) na.runs nb.runs }, leafOf, leaves⟩

/-- The first index from `a` to `b` at which `q` holds, given that it holds at `b` and at every
index after one where it holds. -/
private def Probe.check.firstTrue (q : Nat → Bool) (a b : Nat) : Nat :=
  if a < b then
    if q ((a + b) / 2) then firstTrue q a ((a + b) / 2) else firstTrue q ((a + b) / 2 + 1) b
  else b
termination_by b - a

/-- Whether the results of the probes are those that the meets of the tree `t` predict, where the
nodes `wide` have more than two children, as `reveal` returns them. `seen` lists each call of
`Probe.labels`: the entry `i`, the entries `ks` and the results of `p.probes i ks`. The probe of `i`
and `k` at run `c` must count the units of run `c` outside the node of `t` that is the meet of `i`
and `k`, where the binary nodes that `reveal` writes for a wide node are one node. On a tree without
wide nodes these are the counts of a fold in `t` whose step obeys the laws; at a wide node they are
not the counts of a fold in the binary nodes written for it. Every run's count is checked, not only
their sum, which is what `labels` reads. That the check accepts the results of a fold in `t` is not
proved: `reveal_fold` is about `reveal` alone, so a fault here would reject a record, not give a
wrong one. -/
def Probe.check {α : Type} (p : Probe α) {n : Nat} (t : ReductionTree (Fin n))
    (wide : List (WideNode (Fin n))) (seen : Array (Fin n × List (Fin n) × List α)) :
    Except String Unit := do
  if p.chunk = 0 then throw "the probe has runs of no entries (chunk 0)"
  let runs := p.chunks n
  let ⟨nodes, leafOf, _⟩ := check.index p.chunk runs t ⟨#[], Array.replicate n none, 0⟩
  let some root := nodes.back? | throw "the tree has no nodes"
  unless root.size = n do throw s!"the tree has {root.size} leaves for {n} entries"
  let leafOf ← (List.finRange n).toArray.mapM fun e =>
    match leafOf[e.val]! with
    | some v => pure v
    | none => throw s!"the entry {e} is no leaf of the tree"
  let mut parent := Array.replicate nodes.size (nodes.size - 1)
  for v in [0:nodes.size] do
    if let some (a, b) := nodes[v]!.children then
      parent := (parent.set! a v).set! b v
  -- The binary nodes inside each wide node: those of its left chain below its top.
  let mut inner := Array.replicate nodes.size false
  for w in wide do
    if w.arity < 3 then throw s!"a wide node at {w.first} has {w.arity} children"
    let mut v := leafOf[w.first.val]!
    while nodes[v]!.size < w.size ∧ v + 1 < nodes.size do
      v := parent[v]!
    unless nodes[v]!.size = w.size do
      throw s!"no node of {w.size} entries holds the entry {w.first}"
    for _ in [0:w.arity - 2] do
      let some (a, _) := nodes[v]!.children
        | throw s!"the node of {w.size} entries at {w.first} has fewer than {w.arity} children"
      v := a
      inner := inner.set! v true
  -- The node that each binary node stands for: the wide node it is inside, or itself.
  let mut top := Array.range nodes.size
  for r in [0:nodes.size] do
    let v := nodes.size - 1 - r
    if inner[v]! then top := top.set! v top[parent[v]!]!
  for (i, ks, outs) in seen do
    let mut path : Array Nat := #[leafOf[i.val]!]
    while path.back! + 1 < nodes.size do
      path := path.push parent[path.back!]!
    let mut outs := outs
    for k in ks do
      if k = i then continue
      let pos := nodes[leafOf[k.val]!]!.lo
      let q := check.firstTrue (fun q => nodes[path[q]!]!.lo ≤ pos ∧ pos < nodes[path[q]!]!.hi) 0
        (path.size - 1)
      let meet := nodes[top[path[q]!]!]!
      for c in [0:runs] do
        let some x := outs.head? | throw s!"the probes of {i} gave too few results"
        outs := outs.tail
        let some got := p.read x | throw "a probe result is no whole number of units"
        let want := root.runs[c]! - meet.runs[c]!
        unless got = want do
          throw s!"the probe of the entries {i} and {k} at run {c} counts {got} units, and a fold \
            in the revealed tree counts {want}"
    unless outs.isEmpty do throw s!"the probes of {i} gave too many results"

end TorchLean.Reveal

end

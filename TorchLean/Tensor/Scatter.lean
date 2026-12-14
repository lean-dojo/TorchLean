/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement

/-!
# Scattering

`scatter reduce base dims indices updates` writes the entries of `updates` into `base` at the
positions in `indices`, the transpose of `gather`. Each entry of `indices` holds one index for each
axis in `dims`, or is `none` to drop its updates, as in JAX's drop mode. Each output entry is one
left fold over the coordinates of `indices` in row-major order, seeded by the entry of `base`
unless the rule leaves the base out (below):
`.replace` keeps the last matching update, and `.reduce op` steps as the reduction `op`, so
`.reduce .sum` adds every matching update, `.reduce .prod` multiplies, and `.reduce .max` and
`.reduce .min` take `Context.maximum` and `Context.minimum` (IEEE 754-2019 maximum and minimum in
a binary format, `Float` and `Float32` included: a NaN propagates and `-0` is below `+0`, whatever
the order of the participants). Of several NaN participants the result is the first in the fold's
order, quieted, as `Context.maximum` returns its first NaN operand: in the configured format with
exponent width 5 and fraction width 2, the updates of words `0x7F` and `0x7E` give `0x7F` without
the base, and the base `0x7E` with the update `0x7F` gives `0x7E`.

`scatter` is the transpose of `gather`, written by hand. Its fold starts from the base entry, as
`include_self=True` does in `torch.Tensor.scatter_reduce_` (PyTorch 2.8 docs). The rule
`.reduce op false` is `include_self=False`: an entry that an update lands on starts from the first
update landing there, added to zero for `.sum` and multiplied into one for `.prod` as PyTorch's fill
gives and quieted for `.max` and `.min`, so one signaling NaN update gives its quiet NaN (`0x7D`
gives `0x7F` in the format above), and the fold combines each later update once. So each update
takes part once, as each entry does in `reduce`, also where the step is not idempotent, as the
average of the tangents of dual numbers at a tie is not. An entry that no update lands on keeps its
base entry (`scatter_apply_of_not_includesSelf`). `scatter_sum_excludeSelf` and
`scatter_prod_excludeSelf` state the rule without the base as the rule with it into the base whose
written entries are reset to zero or to one. `scatter_max_excludeSelf` and `scatter_min_excludeSelf`
state it, where the maximum or minimum is commutative, associative and idempotent and `quietNaN` is
the identity, as over the reals, as the rule with the base into the replacing scatter of the
updates.
The `torch.Tensor.scatter_` page lets repeated indices pick a value "arbitrarily" and send the
gradient "to all locations in the source that correspond to the same index". The last-writer rule
settles both: `[1, 2, 3]` scattered into one entry gives `3`, and an upstream `8` there sends
`[0, 0, 8]` back, where torch 2.8.0 sends `[8, 8, 8]`. At a tie of `-0` and `0` torch's `amax`
and `amin` keep whichever they meet first.
Torch 2.8.0 gives the gradients that the guards of `TorchLeanTest/OpTable.lean` hold, in binary64
and binary32.

* `ScatterOp` and `ScatterOp.Scalar` are the combining rules and their scalar steps: replacement,
  or a reduction `.reduce op` stepping by `ReduceOp.Scalar.step`. The fold starts from the base
  entry, or, where the rule leaves the base out, from `ScatterOp.Scalar.start` of the first update.
* `scatter_apply` reads an output entry as its fold.
* `scatterBackwardUpdates` routes the upstream gradient to the updates: each update reads it at
  the entry it lands on, and under `.replace` only an update that no later one overwrites receives
  it. At total index tuples it is the gather of the upstream gradient
  (`scatterBackwardUpdates_eq_gather`).
* `scatterProdBackward` and `scatterExtremumBackward` are the pullbacks of a product and of a
  maximum or minimum, to the base and to the updates. Without the base, a base entry that an update
  lands on takes part in no tie and receives zero (`isScatterBaseParticipant`). PyTorch 2.8 counts
  it among the tied participants all the same and then zeroes its share, so at a tie of the updates
  with that base entry the updates receive less than the whole upstream gradient there; here they
  share all of it.

The pullbacks take the index tensor of the forward, `none` entries included: a dropped update
takes part in no product, tie or overwrite, so the base gradient is that of the scatter without
it, and it receives zero (`scatterBackwardUpdates_of_none`, `scatterProdBackward_snd_of_none`,
`scatterExtremumBackward_snd_of_none`). That zero is exact in IEEE arithmetic: a dropped update's
product gradient is not formed, so an infinite participant gives no NaN.
-/

@[expose] public section

namespace TorchLean.Shape.Coord

/-- Splitting a coordinate reindexed along `t ++ e = t ++ e'` gives the same leading part. -/
theorem appendEquiv_reindexEq_fst {t e e' : Shape} (h : t ++ e = t ++ e') (c : (t ++ e).Coord) :
    (appendEquiv t e' (reindexEq h c)).1 = (appendEquiv t e c).1 := by
  refine ext_index fun k hk => ?_
  rw [index_appendEquiv_fst _ _ _ k (by rwa [← Shape.rank_eq_length]), index_reindexEq,
    index_appendEquiv_fst _ _ _ k (by rwa [← Shape.rank_eq_length])]

end TorchLean.Shape.Coord

namespace TorchLean.Tensor

/-- How `scatter` combines an update with the current entry. -/
inductive ScatterOp
  /-- The update replaces the entry. -/
  | replace
  /-- One step of the reduction `op` from the entry and the update: `.sum` adds, `.prod`
  multiplies, and `.max` and `.min` take `Context.maximum acc update` and `Context.minimum acc
  update`, IEEE maximum and minimum in a binary format, the meaning of PyTorch's `scatter_reduce`
  "amax" and "amin", JAX's `scatter_max` and `scatter_min` and the IR's `max_elem` and
  `min_elem`. With `includeSelf`, the default, an output entry starts from the base entry, as
  `include_self=True` does in PyTorch's `scatter_reduce`; without it, an entry that some update
  lands on starts from the first update landing there, added to zero for `.sum`, multiplied into
  one for `.prod` and quieted for `.max` and `.min` (`ScatterOp.Scalar.start`), and combines each
  later one once, so the base entry takes no part. -/
  | reduce (op : ReduceOp) (includeSelf : Bool := true)
  deriving DecidableEq, Repr

/-- Whether the base entry takes part in a scatter by the rule: always for a replacement, and for a
reduction when it includes the base (`includeSelf`). -/
def ScatterOp.includesSelf : ScatterOp → Bool
  | .replace => true
  | .reduce _ includeSelf => includeSelf

/-- The scalar step of a scatter rule, which `scatter` applies once for each matching update, and
the entry after the first update when the rule leaves out the base. -/
class ScatterOp.Scalar (op : ScatterOp) (α : Type) where
  /-- Combine the current entry with an update. -/
  combine : α → α → α
  /-- The output entry after the first update landing there, when the rule leaves out the base
  entry: `combine` of the seed and the update for a sum or a product, the update quieted
  (`Algebraic.quietNaN`) for a maximum or a minimum, as their `combine` quiets the NaN it returns,
  and the update for a replacement. -/
  start : α → α

/-- Replacing keeps the update. -/
instance ScatterOp.scalarReplace {α : Type} : ScatterOp.Scalar .replace α :=
  ⟨fun _ update => update, fun update => update⟩

/-- A sum adds the update, and an entry without its base starts from the first update added to
zero. -/
instance ScatterOp.scalarSum {α : Type} [Add α] [Zero α] {includeSelf : Bool} :
    ScatterOp.Scalar (.reduce .sum includeSelf) α :=
  ⟨ReduceOp.Scalar.step (op := .sum), fun update => 0 + update⟩

/-- A product multiplies by the update, and an entry without its base starts from one times the
first update. -/
instance ScatterOp.scalarProd {α : Type} [Mul α] [One α] {includeSelf : Bool} :
    ScatterOp.Scalar (.reduce .prod includeSelf) α :=
  ⟨ReduceOp.Scalar.step (op := .prod), fun update => 1 * update⟩

/-- A maximum takes `Context.maximum` of the entry and the update, and an entry without its base
starts from the first update landing there, quieted (`Algebraic.quietNaN`) as `Context.maximum`
quiets the NaN it returns. -/
instance ScatterOp.scalarMax {α : Type} [Algebraic α] {includeSelf : Bool} :
    ScatterOp.Scalar (.reduce .max includeSelf) α :=
  ⟨ReduceOp.Scalar.step (op := .max), Algebraic.quietNaN⟩

/-- A minimum takes `Context.minimum` of the entry and the update, and an entry without its base
starts from the first update landing there, quieted (`Algebraic.quietNaN`) as `Context.minimum`
quiets the NaN it returns. -/
instance ScatterOp.scalarMin {α : Type} [Algebraic α] {includeSelf : Bool} :
    ScatterOp.Scalar (.reduce .min includeSelf) α :=
  ⟨ReduceOp.Scalar.step (op := .min), Algebraic.quietNaN⟩

variable {α : Type} [Storage α] {s : Shape}

/-- Scatter `updates` into `base` at the positions in `indices` along the axes `dims`. The output
entry at `c` folds, over the coordinates `u` of `indices` in row-major order, the update at `u` and
the other axes of `c` whenever `indices u` is the index of `c` along `dims`: from `base c` when the
rule includes the base, and otherwise the later such updates from the start of the first one
(`ScatterOp.Scalar.start`), so that each update takes part once. An entry that no update lands on
is `base c`. -/
def scatter (reduce : ScatterOp) [ScatterOp.Scalar reduce α] (base : Tensor α s)
    (dims : List (Fin s.rank)) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    if reduce.includesSelf then
      (List.finRange (Shape.size t)).foldl
        (fun acc i =>
          if indices (Shape.Coord.unlinearize i) =
              some fun k => Shape.Coord.get c (dims.get k) then
            ScatterOp.Scalar.combine (op := reduce) acc
              (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                (Shape.Coord.unlinearize i,
                  (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                    fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
          else acc)
        (base c)
    else
      let first := (List.finRange (Shape.size t)).find? fun j =>
        decide (indices (Shape.Coord.unlinearize j) = some fun k => Shape.Coord.get c (dims.get k))
      (List.finRange (Shape.size t)).foldl
        (fun acc i =>
          if indices (Shape.Coord.unlinearize i) =
                (some fun k => Shape.Coord.get c (dims.get k)) ∧ first ≠ some i then
            ScatterOp.Scalar.combine (op := reduce) acc
              (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                (Shape.Coord.unlinearize i,
                  (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                    fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
          else acc)
        ((List.finRange (Shape.size t)).foldl
          (fun acc i =>
            if first = some i then
              ScatterOp.Scalar.start (op := reduce)
                (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                  (Shape.Coord.unlinearize i,
                    (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                      fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
            else acc)
          (base c))

/-- An entry of `scatter` folds the matching updates into the entry of `base`, in row-major order
of the index tensor, or, by a rule that leaves out the base, those after the first into the start
of the first. -/
@[simp] theorem scatter_apply (reduce : ScatterOp) [ScatterOp.Scalar reduce α]
    (base : Tensor α s) (dims : List (Fin s.rank)) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (c : s.Coord) :
    scatter reduce base dims indices updates c =
      if reduce.includesSelf then
        (List.finRange (Shape.size t)).foldl
          (fun acc i =>
            if indices (Shape.Coord.unlinearize i) =
                some fun k => Shape.Coord.get c (dims.get k) then
              ScatterOp.Scalar.combine (op := reduce) acc
                (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                  (Shape.Coord.unlinearize i,
                    (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                      fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
            else acc)
          (base c)
      else
        (List.finRange (Shape.size t)).foldl
          (fun acc i =>
            if indices (Shape.Coord.unlinearize i) =
                  (some fun k => Shape.Coord.get c (dims.get k)) ∧
                ((List.finRange (Shape.size t)).find? fun j =>
                  decide (indices (Shape.Coord.unlinearize j) =
                    some fun k => Shape.Coord.get c (dims.get k))) ≠ some i then
              ScatterOp.Scalar.combine (op := reduce) acc
                (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                  (Shape.Coord.unlinearize i,
                    (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                      fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
            else acc)
          ((List.finRange (Shape.size t)).foldl
            (fun acc i =>
              if ((List.finRange (Shape.size t)).find? fun j =>
                  decide (indices (Shape.Coord.unlinearize j) =
                    some fun k => Shape.Coord.get c (dims.get k))) = some i then
                ScatterOp.Scalar.start (op := reduce)
                  (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                    (Shape.Coord.unlinearize i,
                      (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                        fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
              else acc)
            (base c)) :=
  Tensor.get_ofCoordFn _ c

/-- A replacement includes the base. -/
@[simp] theorem ScatterOp.includesSelf_replace : ScatterOp.replace.includesSelf = true :=
  rfl

/-- A reduction includes the base exactly when its `includeSelf` says so. -/
@[simp] theorem ScatterOp.includesSelf_reduce (op : ReduceOp) (includeSelf : Bool) :
    (ScatterOp.reduce op includeSelf).includesSelf = includeSelf :=
  rfl

/-- An entry of `scatter` by a rule that includes the base folds the matching updates into the
entry of `base`. -/
theorem scatter_apply_of_includesSelf (reduce : ScatterOp) [ScatterOp.Scalar reduce α]
    (hreduce : reduce.includesSelf = true) (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (c : s.Coord) :
    scatter reduce base dims indices updates c =
      (List.finRange (Shape.size t)).foldl
        (fun acc i =>
          if indices (Shape.Coord.unlinearize i) =
              some fun k => Shape.Coord.get c (dims.get k) then
            ScatterOp.Scalar.combine (op := reduce) acc
              (updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
                (Shape.Coord.unlinearize i,
                  (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
                    fun k => Shape.Coord.get c ((s.otherAxes dims).get k))))
          else acc)
        (base c) := by
  rw [scatter_apply, ite_eq_left hreduce]

section FirstUpdate

variable {ι β : Type} {l : List ι} (p : ι → Prop) [DecidablePred p]

/-- A left fold that applies `f` at the entries satisfying `p` is the fold of `f` over them. -/
private theorem foldl_ite_eq_filter (f : β → ι → β) (b : β) :
    l.foldl (fun acc i => if p i then f acc i else acc) b =
      (l.filter fun i => decide (p i)).foldl f b := by
  rw [List.foldl_filter]
  simp only [decide_eq_true_eq]

/-- Over a list without repeats, folding `f` at the entries satisfying `p` but the first, from
`start` at the first, folds `f` over the entries satisfying `p` after the first from `start` at the
first, and gives `b` where no entry satisfies `p`. -/
private theorem foldl_after_first [DecidableEq ι] (hl : l.Nodup) (f : β → ι → β)
    (start : ι → β) (b : β) :
    l.foldl (fun acc i =>
        if p i ∧ l.find? (fun j => decide (p j)) ≠ some i then f acc i else acc)
      (l.foldl (fun acc i =>
        if l.find? (fun j => decide (p j)) = some i then start i else acc) b) =
      match l.filter fun i => decide (p i) with
      | [] => b
      | x :: rest => rest.foldl f (start x) := by
  rw [foldl_ite_eq_filter, foldl_ite_eq_filter (fun i => l.find? (fun j => decide (p j)) = some i)]
  cases h : l.find? fun j => decide (p j) with
  | none =>
    have hp : ∀ i ∈ l, ¬ p i := fun i hi => by simpa using List.find?_eq_none.mp h i hi
    have hf : l.filter (fun i => decide (p i)) = [] :=
      List.filter_eq_nil_iff.mpr fun i hi => by simp [hp i hi]
    have hg : l.filter (fun i => decide (p i ∧ none ≠ some i)) = [] :=
      List.filter_eq_nil_iff.mpr fun i hi => by simp [hp i hi]
    have hs : l.filter (fun i => decide ((none : Option ι) = some i)) = [] :=
      List.filter_eq_nil_iff.mpr fun i _ => by simp
    rw [hf, hg, hs]
    rfl
  | some x =>
    obtain ⟨hx, A, B, rfl, hA⟩ := List.find?_eq_some_iff_append.mp h
    have hA : ∀ i ∈ A, ¬ p i := fun i hi => by simpa using hA i hi
    have hxA : x ∉ A := fun hm => hA x hm (by simpa using hx)
    have hxB : x ∉ B := (List.nodup_cons.mp (List.nodup_append.mp hl).2.1).1
    have hpx : p x := by simpa using hx
    have hf : (A ++ x :: B).filter (fun i => decide (p i)) =
        x :: B.filter fun i => decide (p i) := by
      rw [List.filter_append, List.filter_cons,
        List.filter_eq_nil_iff.mpr fun i hi => by simp [hA i hi]]
      simp [hpx]
    have hg : (A ++ x :: B).filter (fun i => decide (p i ∧ some x ≠ some i)) =
        B.filter fun i => decide (p i) := by
      rw [List.filter_append, List.filter_cons,
        List.filter_eq_nil_iff.mpr fun i hi => by simp [hA i hi]]
      simp only [ne_eq, not_true_eq_false, and_false, decide_false, Bool.false_eq_true, ↓reduceIte,
        List.nil_append]
      exact List.filter_congr fun i hi => by
        simp [show x ≠ i from fun he => hxB (he ▸ hi)]
    have hs : (A ++ x :: B).filter (fun i => decide (some x = some i)) = [x] := by
      rw [List.filter_append, List.filter_cons,
        List.filter_eq_nil_iff.mpr fun i hi => by simp [show x ≠ i from fun he => hxA (he ▸ hi)],
        List.filter_eq_nil_iff.mpr fun i hi => by simp [show x ≠ i from fun he => hxB (he ▸ hi)]]
      simp
    rw [hf, hg, hs]
    rfl

/-- Folding `f` at the entries satisfying `p` into the base reset to `z` at those entries folds
`f` over them from `f z` at the first, and gives `b` where no entry satisfies `p`. -/
private theorem foldl_after_reset (f : β → ι → β) (z b : β) :
    l.foldl (fun acc i => if p i then f acc i else acc)
      (l.foldl (fun acc i => if p i then z else acc) b) =
      match l.filter fun i => decide (p i) with
      | [] => b
      | x :: rest => rest.foldl f (f z x) := by
  rw [foldl_ite_eq_filter, foldl_ite_eq_filter p (fun _ _ => z)]
  cases l.filter fun i => decide (p i) with
  | nil => rfl
  | cons x rest =>
    have hz : ∀ L : List ι, L.foldl (fun _ _ => z) z = z := fun L => by
      induction L with
      | nil => rfl
      | cons _ _ ih => exact ih
    simp only [List.foldl_cons, hz]

/-- Where `m` is commutative, associative and idempotent, folding `m` with `g` at the entries
satisfying `p` into the base replaced by `g` at those entries folds it over them from `g` at the
first, and gives `b` where no entry satisfies `p`. -/
private theorem foldl_after_last (m : β → β → β) (hcomm : ∀ a b, m a b = m b a)
    (hassoc : ∀ a b c, m (m a b) c = m a (m b c)) (hself : ∀ a, m a a = a) (g : ι → β) (b : β) :
    l.foldl (fun acc i => if p i then m acc (g i) else acc)
      (l.foldl (fun acc i => if p i then g i else acc) b) =
      match l.filter fun i => decide (p i) with
      | [] => b
      | x :: rest => rest.foldl (fun acc i => m acc (g i)) (g x) := by
  rw [foldl_ite_eq_filter, foldl_ite_eq_filter p (fun _ i => g i)]
  -- Folding `m` from `m z a` is `m` of the fold from `z` and `a`.
  have hout : ∀ (L : List ι) (z a : β),
      L.foldl (fun acc i => m acc (g i)) (m z a) = m (L.foldl (fun acc i => m acc (g i)) z) a := by
    intro L
    induction L with
    | nil => intro z a; rfl
    | cons i L ih =>
      intro z a
      rw [List.foldl_cons, List.foldl_cons, ← ih, hassoc, hcomm a, ← hassoc]
  -- Meeting an entry of `L` again leaves the fold over `L` unchanged.
  have hagain : ∀ (L : List ι) (a : β) (y : ι), y ∈ L →
      m (L.foldl (fun acc i => m acc (g i)) a) (g y) = L.foldl (fun acc i => m acc (g i)) a := by
    intro L
    induction L with
    | nil => intro a y hy; cases hy
    | cons i L ih =>
      intro a y hy
      rw [List.foldl_cons]
      rcases List.mem_cons.mp hy with rfl | hy
      · rw [← hout, hassoc, hself]
      · exact ih _ y hy
  -- The replacing fold ends at `g` of an entry of the list.
  have hlast : ∀ (rest : List ι) (x : ι) (b : β),
      ∃ y ∈ x :: rest, (x :: rest).foldl (fun _ i => g i) b = g y := by
    intro rest
    induction rest with
    | nil => intro x b; exact ⟨x, List.mem_singleton_self x, rfl⟩
    | cons r rest ih =>
      intro x b
      obtain ⟨y, hy, he⟩ := ih r (g x)
      exact ⟨y, List.mem_cons_of_mem x hy, by rw [List.foldl_cons]; exact he⟩
  cases l.filter fun i => decide (p i) with
  | nil => rfl
  | cons x rest =>
    obtain ⟨y, hy, he⟩ := hlast rest x b
    rw [he, List.foldl_cons, hcomm, hout]
    rcases List.mem_cons.mp hy with rfl | hy
    · rw [← hout, hself]
    · exact hagain rest _ y hy

end FirstUpdate

/-- An entry of `scatter` by a rule that leaves out the base is the entry of `base` where no update
lands, and otherwise the later matching updates folded, in row-major order of the index tensor,
into the start of the first (`ScatterOp.Scalar.start`). -/
theorem scatter_apply_of_not_includesSelf (reduce : ScatterOp) [ScatterOp.Scalar reduce α]
    (hreduce : reduce.includesSelf = false) (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (c : s.Coord) :
    scatter reduce base dims indices updates c =
      let update (i : Fin (Shape.size t)) :=
        updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
          (Shape.Coord.unlinearize i,
            (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
              fun k => Shape.Coord.get c ((s.otherAxes dims).get k)))
      match (List.finRange (Shape.size t)).filter fun i =>
          decide (indices (Shape.Coord.unlinearize i) =
            some fun k => Shape.Coord.get c (dims.get k)) with
      | [] => base c
      | first :: rest =>
        rest.foldl (fun acc i => ScatterOp.Scalar.combine (op := reduce) acc (update i))
          (ScatterOp.Scalar.start (op := reduce) (update first)) := by
  rw [scatter_apply]
  simp only [hreduce, Bool.false_eq_true, ↓reduceIte]
  rw [foldl_after_first _ (List.nodup_finRange _)]
  generalize List.filter _ _ = l
  cases l <;> rfl

/-! ### The compiled scatter

`scatter` folds every index position at every output entry, `O(|base| × |indices|)` steps.
`scatterFast` groups the index positions by the tuple they hold once (`scatterBuckets`), so each
output entry folds only the updates that land on it, in the same order. Its cost is
`O(|indices| + |base| + |updates|)` steps, and compiled code runs it (`scatter_eq_scatterFast`),
for every rule, scalar and index tensor. -/

/-- The key of an index tuple: the row-major position of its coordinate. Distinct tuples have
distinct keys (`tupleKey_injective`). -/
def tupleKey {dims : List (Fin s.rank)} (a : Einops.AxisTuple s.extent dims) : Nat :=
  (Shape.Coord.linearize ((Einops.AxisTuple.coordEquiv s.extent dims).symm a)).val

/-- Distinct tuples have distinct keys. -/
theorem tupleKey_injective {dims : List (Fin s.rank)} :
    Function.Injective (tupleKey (s := s) (dims := dims)) := fun _ _ h =>
  (Einops.AxisTuple.coordEquiv s.extent dims).symm.injective
    (Shape.Coord.linearize_injective (Fin.ext h))

/-- The positions of `indices` grouped by the key of the tuple they hold, each group in ascending
order; a position holding `none` is in no group. -/
def scatterBuckets {dims : List (Fin s.rank)} {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t) :
    Std.HashMap Nat (List (Fin (Shape.size t))) :=
  (List.finRange (Shape.size t)).foldr (fun i buckets =>
    match indices (Shape.Coord.unlinearize i) with
    | some a => buckets.insert (tupleKey a) (i :: buckets.getD (tupleKey a) [])
    | none => buckets) ∅

/-- The group of a tuple's key holds the positions of `indices` that hold the tuple, in ascending
order. -/
theorem scatterBuckets_getD {dims : List (Fin s.rank)} {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (a : Einops.AxisTuple s.extent dims) :
    (scatterBuckets indices).getD (tupleKey a) [] =
      (List.finRange (Shape.size t)).filter fun i =>
        decide (indices (Shape.Coord.unlinearize i) = some a) := by
  unfold scatterBuckets
  generalize List.finRange (Shape.size t) = l
  induction l with
  | nil => simp
  | cons i l ih =>
    rw [List.foldr_cons, List.filter_cons]
    cases h : indices (Shape.Coord.unlinearize i) with
    | none => simpa using ih
    | some b =>
      simp only
      rw [Std.HashMap.getD_insert]
      by_cases hb : b = a
      · subst hb
        simp [ih]
      · have hk : (tupleKey b == tupleKey a) = false := by
          simpa using fun he => hb (tupleKey_injective he)
        simp [hk, ih, hb]

/-- `scatter` with the updates that land on an entry read from `scatterBuckets`. -/
def scatterFast (reduce : ScatterOp) [ScatterOp.Scalar reduce α] (base : Tensor α s)
    (dims : List (Fin s.rank)) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) : Tensor α s :=
  let buckets := scatterBuckets indices
  Tensor.ofCoordFn fun c =>
    let update (i : Fin (Shape.size t)) :=
      updates ((Shape.Coord.appendEquiv t (s.eraseAxes dims)).symm
        (Shape.Coord.unlinearize i,
          (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
            fun k => Shape.Coord.get c ((s.otherAxes dims).get k)))
    let landing := buckets.getD (tupleKey (s := s) (dims := dims)
      fun k => Shape.Coord.get c (dims.get k)) []
    if reduce.includesSelf then
      landing.foldl (fun acc i => ScatterOp.Scalar.combine (op := reduce) acc (update i)) (base c)
    else
      match landing with
      | [] => base c
      | first :: rest =>
        rest.foldl (fun acc i => ScatterOp.Scalar.combine (op := reduce) acc (update i))
          (ScatterOp.Scalar.start (op := reduce) (update first))

/-- Compiled code runs `scatterFast` in place of `scatter`. -/
@[csimp] theorem scatter_eq_scatterFast : @scatter = @scatterFast := by
  funext α _ s reduce _ base dims t indices updates
  refine Tensor.ext fun c => ?_
  unfold scatterFast
  rw [Tensor.get_ofCoordFn]
  simp only [scatterBuckets_getD]
  cases hreduce : reduce.includesSelf
  · rw [scatter_apply_of_not_includesSelf _ hreduce]
    rfl
  · rw [scatter_apply_of_includesSelf _ hreduce, foldl_ite_eq_filter]
    rfl

/-- A sum scatter that leaves out the base is the sum scatter with the base into the base reset to
zero where an update lands, as PyTorch computes `include_self=False`. -/
theorem scatter_sum_excludeSelf [Add α] [Zero α] (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) :
    scatter (.reduce .sum false) base dims indices updates =
      scatter (.reduce .sum) (scatter .replace base dims indices (full _ 0)) dims indices
        updates :=
  Tensor.ext fun c => by
    rw [scatter_apply, scatter_apply_of_includesSelf _ rfl, scatter_apply_of_includesSelf _ rfl]
    simp only [ScatterOp.includesSelf_reduce, Bool.false_eq_true, ↓reduceIte, full_apply]
    exact (foldl_after_first _ (List.nodup_finRange _) _ _ _).trans
      (foldl_after_reset _ _ _ _).symm

/-- A product scatter that leaves out the base is the product scatter with the base into the base
reset to one where an update lands. -/
theorem scatter_prod_excludeSelf [Mul α] [One α] (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) :
    scatter (.reduce .prod false) base dims indices updates =
      scatter (.reduce .prod) (scatter .replace base dims indices (full _ 1)) dims indices
        updates :=
  Tensor.ext fun c => by
    rw [scatter_apply, scatter_apply_of_includesSelf _ rfl, scatter_apply_of_includesSelf _ rfl]
    simp only [ScatterOp.includesSelf_reduce, Bool.false_eq_true, ↓reduceIte, full_apply]
    exact (foldl_after_first _ (List.nodup_finRange _) _ _ _).trans
      (foldl_after_reset _ _ _ _).symm

/-- Where `Context.maximum` is commutative, associative and idempotent and `quietNaN` is the
identity, as over the reals, a scatter maximum that leaves out the base is the scatter maximum with
the base into the replacing scatter of the updates. -/
theorem scatter_max_excludeSelf [Algebraic α]
    (hcomm : ∀ a b : α, Context.maximum a b = Context.maximum b a)
    (hassoc : ∀ a b c : α,
      Context.maximum (Context.maximum a b) c = Context.maximum a (Context.maximum b c))
    (hself : ∀ a : α, Context.maximum a a = a) (hquiet : ∀ a : α, Algebraic.quietNaN a = a)
    (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) :
    scatter (.reduce .max false) base dims indices updates =
      scatter (.reduce .max) (scatter .replace base dims indices updates) dims indices updates :=
  Tensor.ext fun c => by
    have hstart : ∀ a : α, ScatterOp.Scalar.start (op := .reduce .max false) a = a := hquiet
    rw [scatter_apply_of_not_includesSelf _ rfl, scatter_apply_of_includesSelf _ rfl,
      scatter_apply_of_includesSelf _ rfl]
    simp only [hstart]
    refine Eq.trans ?_ (foldl_after_last (fun i => indices (Shape.Coord.unlinearize i) =
      some fun k => Shape.Coord.get c (dims.get k)) Context.maximum hcomm hassoc hself _ _).symm
    generalize List.filter _ _ = l
    cases l <;> rfl

/-- Where `Context.minimum` is commutative, associative and idempotent and `quietNaN` is the
identity, as over the reals, a scatter minimum that leaves out the base is the scatter minimum with
the base into the replacing scatter of the updates. -/
theorem scatter_min_excludeSelf [Algebraic α]
    (hcomm : ∀ a b : α, Context.minimum a b = Context.minimum b a)
    (hassoc : ∀ a b c : α,
      Context.minimum (Context.minimum a b) c = Context.minimum a (Context.minimum b c))
    (hself : ∀ a : α, Context.minimum a a = a) (hquiet : ∀ a : α, Algebraic.quietNaN a = a)
    (base : Tensor α s) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) :
    scatter (.reduce .min false) base dims indices updates =
      scatter (.reduce .min) (scatter .replace base dims indices updates) dims indices updates :=
  Tensor.ext fun c => by
    have hstart : ∀ a : α, ScatterOp.Scalar.start (op := .reduce .min false) a = a := hquiet
    rw [scatter_apply_of_not_includesSelf _ rfl, scatter_apply_of_includesSelf _ rfl,
      scatter_apply_of_includesSelf _ rfl]
    simp only [hstart]
    refine Eq.trans ?_ (foldl_after_last (fun i => indices (Shape.Coord.unlinearize i) =
      some fun k => Shape.Coord.get c (dims.get k)) Context.minimum hcomm hassoc hself _ _).symm
    generalize List.filter _ _ = l
    cases l <;> rfl

/-- The upstream gradient `g` routed to the updates of `scatter rule base dims indices updates`:
each update reads `g` at the entry it lands on, and a dropped update, of index `none`, reads
zero. A replacement routes `g` only to an update that no later update in row-major order of the
index tensor overwrites, the others zero. It is the pullback to the updates of a sum and of a
replacement, and the read of `g` at the landing entries that the product and extremum pullbacks
scale. -/
def scatterBackwardUpdates [Zero α] (rule : ScatterOp) (dims : List (Fin s.rank))
    (h : dims.Nodup) {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (g : Tensor α s) : Tensor α (t ++ s.eraseAxes dims) :=
  let read : Tensor α (t ++ s.eraseAxes dims) := Tensor.ofCoordFn fun u =>
    let parts := Shape.Coord.appendEquiv t
      (s.eraseAxes (dims ++ ([] : List (Fin s.rank × Fin t.rank)).map Prod.fst))
      (Shape.Coord.reindexEq (by simp) u)
    match indices parts.1 with
    | some tuple =>
        g ((⟨by simpa using h, by simp, by simp⟩ : Shape.GatherValid s t dims []).source tuple
          parts.1 parts.2)
    | none => 0
  match rule with
  | .reduce _ _ => read
  | .replace => Tensor.ofCoordFn fun u =>
      let i := (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1
      if (List.finRange (Shape.size t)).all fun j =>
          decide (j ≤ Shape.Coord.linearize i) ||
            !decide (indices (Shape.Coord.unlinearize j) = indices i) then read u
      else 0

/-- At total index tuples, the update pullback of a reduction is the gather of the upstream
gradient at the tuples. -/
theorem scatterBackwardUpdates_eq_gather [Zero α] (op : ReduceOp) (dims : List (Fin s.rank))
    (h : dims.Nodup) {t : Shape} {P : Tensor (Option (Einops.AxisTuple s.extent dims)) t}
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) (hP : ∀ j, P j = some (indices j))
    (g : Tensor α s) :
    scatterBackwardUpdates (.reduce op) dims h P g =
      gather g dims [] indices (t ++ s.eraseAxes dims) ⟨by simpa using h, by simp, by simp⟩
        (by simp) :=
  Tensor.ext fun u => by simp only [scatterBackwardUpdates, Tensor.get_ofCoordFn, hP, gather_apply]

/-- A dropped update, of index `none`, receives zero from `scatterBackwardUpdates`. -/
theorem scatterBackwardUpdates_of_none [Zero α] (rule : ScatterOp) (dims : List (Fin s.rank))
    (h : dims.Nodup) {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (g : Tensor α s) (u : (t ++ s.eraseAxes dims).Coord)
    (hu : indices (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1 = none) :
    scatterBackwardUpdates rule dims h indices g u = 0 := by
  cases rule <;> simp only [scatterBackwardUpdates, Tensor.get_ofCoordFn,
    Shape.Coord.appendEquiv_reindexEq_fst, hu, ite_self]

/-- Whether an entry ties an extremum: equal by the scalar's `==`, or both NaN. -/
def isExtremumTie [Context α] (entry extremum : α) : Bool :=
  entry == extremum || (Algebraic.isNaN entry && Algebraic.isNaN extremum)

/-- The pullback of `scatter (.reduce .prod) base dims indices updates` at `g`, to the base and to
the updates. A base entry receives `g` times the updates landing there, in row-major order of the
index tensor (`scatter (.reduce .prod) g`). An update receives `g` where it lands multiplied in
turn by the other participants there: the base entry, then the other updates landing there in
row-major order. The update's own occurrence is skipped, so a zero needs no division, and the
product of the other participants, which can leave the range where the result does not, is never
formed alone. A step of the fold can still overflow where the result is finite: in binary64, from
`g` at `2^1000` the participants `2^100` and `2^-200` give the step `2^1100`, so the fold gives
infinity where the derivative is `2^900`. A dropped update receives zero, with no product formed.
-/
def scatterProdBackward [Mul α] [Zero α] [One α] (base : Tensor α s) (dims : List (Fin s.rank))
    (h : dims.Nodup) {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s) :
    Tensor α s × Tensor α (t ++ s.eraseAxes dims) :=
  let split := Shape.Coord.appendEquiv t (s.eraseAxes dims)
  (scatter (.reduce .prod) g dims indices updates,
    Tensor.ofCoordFn fun u =>
      let i := (split u).1
      if (indices i).isSome then
        (List.finRange (Shape.size t)).foldl
          (fun acc j =>
            if j ≠ Shape.Coord.linearize i ∧
                indices (Shape.Coord.unlinearize j) = indices i then
              acc * updates (split.symm (Shape.Coord.unlinearize j, (split u).2))
            else acc)
          (scatterBackwardUpdates (.reduce .sum) dims h indices g u *
            scatterBackwardUpdates (.reduce .sum) dims h indices base u)
      else 0)

/-- A dropped update, of index `none`, receives zero from the product pullback. -/
theorem scatterProdBackward_snd_of_none [Mul α] [Zero α] [One α] (base : Tensor α s)
    (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s)
    (u : (t ++ s.eraseAxes dims).Coord)
    (hu : indices (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1 = none) :
    (scatterProdBackward base dims h indices updates g).2 u = 0 := by
  simp only [scatterProdBackward, Tensor.get_ofCoordFn, hu, Option.isSome_none,
    Bool.false_eq_true, ↓reduceIte]

/-- Whether the base entry at `c` takes part in a scatter that includes the base when
`includeSelf`: always then, and otherwise only when no update lands on `c`. -/
def isScatterBaseParticipant (includeSelf : Bool) (dims : List (Fin s.rank)) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t) (c : s.Coord) : Bool :=
  includeSelf || !(List.finRange (Shape.size t)).any fun j =>
    decide (indices (Shape.Coord.unlinearize j) = some fun k => Shape.Coord.get c (dims.get k))

/-- The pullback at `g` of a scatter maximum or minimum of `base dims indices updates` whose
output is `y` (`scatter (.reduce .max includeSelf)` or `.reduce .min includeSelf`), to the base
and to the updates. The participants of an output entry, its base entry when it takes part
(`isScatterBaseParticipant`: with `includeSelf`, or where no update lands) and the updates landing
there, that tie it (`isExtremumTie`: equal by `==`, or both NaN) share `g` evenly: `g` divided once
by their count, taken in `Nat` (`Algebraic.divNat`). The others receive zero. The caller passes
the forward output of the same base, indices and updates as `y`. Where some participant ties each
output entry (both rules on IEEE formats: the result is a participant, or a NaN, which a NaN
participant ties), the count is at least one. An unrelated `y` can make it zero. It is a total
pullback convention, an even split at ties, not a derivative there. -/
def scatterExtremumBackward [Context α] (includeSelf : Bool) (y base : Tensor α s)
    (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s) :
    Tensor α s × Tensor α (t ++ s.eraseAxes dims) :=
  let split := Shape.Coord.appendEquiv t (s.eraseAxes dims)
  let share : Tensor α s := Tensor.ofCoordFn fun c =>
    let rest := (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
      fun k => Shape.Coord.get c ((s.otherAxes dims).get k)
    let ties := (List.finRange (Shape.size t)).countP fun j =>
      decide (indices (Shape.Coord.unlinearize j) =
          some fun k => Shape.Coord.get c (dims.get k)) &&
        isExtremumTie (updates (split.symm (Shape.Coord.unlinearize j, rest))) (y c)
    Algebraic.divNat (g c)
      (if isScatterBaseParticipant includeSelf dims indices c && isExtremumTie (base c) (y c) then
        ties + 1 else ties)
  let landed := scatterBackwardUpdates (.reduce .sum) dims h indices y
  let shared := scatterBackwardUpdates (.reduce .sum) dims h indices share
  (Tensor.ofCoordFn fun c =>
      if isScatterBaseParticipant includeSelf dims indices c && isExtremumTie (base c) (y c) then
        share c else 0,
    Tensor.ofCoordFn fun u => if isExtremumTie (updates u) (landed u) then shared u else 0)

/-- A dropped update, of index `none`, receives zero from the extremum pullback. -/
theorem scatterExtremumBackward_snd_of_none [Context α] (includeSelf : Bool) (y base : Tensor α s)
    (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s)
    (u : (t ++ s.eraseAxes dims).Coord)
    (hu : indices (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1 = none) :
    (scatterExtremumBackward includeSelf y base dims h indices updates g).2 u = 0 := by
  simp only [scatterExtremumBackward, Tensor.get_ofCoordFn,
    scatterBackwardUpdates_of_none _ dims h indices _ u hu, ite_self]

/-! ### The compiled pullbacks

The pullbacks of a replacement, a product and an extremum scan every index position at every
entry: an update's overwrite check, its product of the other participants, a base entry's
participation and its count of ties. Their fast forms read the positions that land on the entry
from `scatterBuckets`, in the same order, so the cost is that of the positions that land there; a
replacement's check reads only the last of them (`scatterLasts`), so it costs a lookup however many
updates collide. Compiled code runs them (`scatterBackwardUpdates_eq_fast`,
`scatterProdBackward_eq_fast`, `scatterExtremumBackward_eq_fast`). -/

/-- `isScatterBaseParticipant` reads the bucket of the entry's tuple. -/
theorem isScatterBaseParticipant_eq_buckets (includeSelf : Bool) (dims : List (Fin s.rank))
    {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t) (c : s.Coord) :
    isScatterBaseParticipant includeSelf dims indices c =
      (includeSelf || ((scatterBuckets indices).getD (tupleKey (s := s) (dims := dims)
        fun k => Shape.Coord.get c (dims.get k)) []).isEmpty) := by
  rw [scatterBuckets_getD, isScatterBaseParticipant]
  congr 1
  rw [Bool.eq_iff_iff]
  simp [List.isEmpty_iff, List.filter_eq_nil_iff]

/-- The last position of each group of `scatterBuckets`, by key: the largest position in it, so
the position that a replacement keeps. -/
def scatterLasts {dims : List (Fin s.rank)} {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t) : Std.HashMap Nat Nat :=
  (scatterBuckets indices).map fun _ group => group.foldl (fun last j => max last j.val) 0

/-- A list of positions lies at or below `p` exactly when the largest of them, folded from `0`,
does. -/
theorem foldl_max_le_iff {n : Nat} (l : List (Fin n)) (p : Fin n) :
    decide (l.foldl (fun last j => max last j.val) 0 ≤ p.val) = l.all fun j => decide (j ≤ p) := by
  have key : ∀ (l : List (Fin n)) (start : Nat),
      l.foldl (fun last j => max last j.val) start ≤ p.val ↔ start ≤ p.val ∧ ∀ j ∈ l, j ≤ p := by
    intro l
    induction l with
    | nil => intro start; simp
    | cons j l ih =>
      intro start
      rw [List.foldl_cons, ih, Nat.max_le]
      simp only [List.mem_cons, forall_eq_or_imp, Fin.le_def, and_assoc]
  rw [Bool.eq_iff_iff, decide_eq_true_iff, List.all_eq_true, key]
  simp

/-- A position lies at or past the last position of a tuple's group exactly when every position of
the group lies at or below it. -/
theorem scatterLasts_getD_le {dims : List (Fin s.rank)} {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (a : Einops.AxisTuple s.extent dims) (p : Fin (Shape.size t)) :
    decide ((scatterLasts indices).getD (tupleKey a) 0 ≤ p.val) =
      ((scatterBuckets indices).getD (tupleKey a) []).all fun j => decide (j ≤ p) := by
  rw [← foldl_max_le_iff, scatterLasts, Std.HashMap.getD_map,
    Std.HashMap.getD_eq_getD_getElem? (m := scatterBuckets indices)]
  cases (scatterBuckets indices)[tupleKey a]? <;> rfl

/-- `scatterBackwardUpdates` with a replacement's overwrite check read from `scatterLasts`: an
update receives the upstream gradient when it is the last position of its bucket, so no later
position overwrites it. The last positions are found once, so the check costs a lookup whatever the
number of updates that collide. -/
def scatterBackwardUpdatesFast [Zero α] (rule : ScatterOp) (dims : List (Fin s.rank))
    (h : dims.Nodup) {t : Shape} (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (g : Tensor α s) : Tensor α (t ++ s.eraseAxes dims) :=
  match rule with
  | .reduce op includeSelf => scatterBackwardUpdates (.reduce op includeSelf) dims h indices g
  | .replace =>
    let read := scatterBackwardUpdates (.reduce .sum) dims h indices g
    let lasts := scatterLasts indices
    Tensor.ofCoordFn fun u =>
      let i := (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1
      match indices i with
      | none => 0
      | some a =>
          if decide (lasts.getD (tupleKey a) 0 ≤ (Shape.Coord.linearize i).val) then read u
          else 0

/-- Compiled code runs `scatterBackwardUpdatesFast` in place of `scatterBackwardUpdates`. -/
@[csimp] theorem scatterBackwardUpdates_eq_fast :
    @scatterBackwardUpdates = @scatterBackwardUpdatesFast := by
  funext α _ s _ rule dims h t indices g
  cases rule with
  | reduce op includeSelf => rfl
  | replace =>
    refine Tensor.ext fun u => ?_
    unfold scatterBackwardUpdatesFast
    rw [Tensor.get_ofCoordFn]
    cases hi : indices (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1 with
    | none =>
      dsimp only
      rw [hi]
      exact scatterBackwardUpdates_of_none .replace dims h indices g u hi
    | some a =>
      simp only [scatterLasts_getD_le, scatterBuckets_getD, List.all_filter]
      unfold scatterBackwardUpdates
      rw [Tensor.get_ofCoordFn]
      simp only [hi, Bool.or_comm]

/-- `scatterProdBackward` with each update's product of the other participants read from
`scatterBuckets`. -/
def scatterProdBackwardFast [Mul α] [Zero α] [One α] (base : Tensor α s)
    (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s) :
    Tensor α s × Tensor α (t ++ s.eraseAxes dims) :=
  let split := Shape.Coord.appendEquiv t (s.eraseAxes dims)
  let buckets := scatterBuckets indices
  (scatter (.reduce .prod) g dims indices updates,
    Tensor.ofCoordFn fun u =>
      let i := (split u).1
      match indices i with
      | none => 0
      | some a =>
        (buckets.getD (tupleKey a) []).foldl
          (fun acc j =>
            if j ≠ Shape.Coord.linearize i then
              acc * updates (split.symm (Shape.Coord.unlinearize j, (split u).2))
            else acc)
          (scatterBackwardUpdates (.reduce .sum) dims h indices g u *
            scatterBackwardUpdates (.reduce .sum) dims h indices base u))

/-- Compiled code runs `scatterProdBackwardFast` in place of `scatterProdBackward`. -/
@[csimp] theorem scatterProdBackward_eq_fast :
    @scatterProdBackward = @scatterProdBackwardFast := by
  funext α _ s _ _ _ base dims h t indices updates g
  refine Prod.ext rfl (Tensor.ext fun u => ?_)
  unfold scatterProdBackward scatterProdBackwardFast
  simp only [Tensor.get_ofCoordFn]
  cases hi : indices (Shape.Coord.appendEquiv t (s.eraseAxes dims) u).1 with
  | none => simp
  | some a =>
    simp only [Option.isSome_some, ↓reduceIte, scatterBuckets_getD]
    rw [foldl_ite_eq_filter, foldl_ite_eq_filter, List.filter_filter]
    congr 1

/-- `scatterExtremumBackward` with every scan over the index positions read from
`scatterBuckets`. -/
def scatterExtremumBackwardFast [Context α] (includeSelf : Bool) (y base : Tensor α s)
    (dims : List (Fin s.rank)) (h : dims.Nodup) {t : Shape}
    (indices : Tensor (Option (Einops.AxisTuple s.extent dims)) t)
    (updates : Tensor α (t ++ s.eraseAxes dims)) (g : Tensor α s) :
    Tensor α s × Tensor α (t ++ s.eraseAxes dims) :=
  let split := Shape.Coord.appendEquiv t (s.eraseAxes dims)
  let buckets := scatterBuckets indices
  let landing (c : s.Coord) := buckets.getD (tupleKey (s := s) (dims := dims)
    fun k => Shape.Coord.get c (dims.get k)) []
  let participant (c : s.Coord) := includeSelf || (landing c).isEmpty
  let share : Tensor α s := Tensor.ofCoordFn fun c =>
    let rest := (Einops.AxisTuple.coordEquiv s.extent (s.otherAxes dims)).symm
      fun k => Shape.Coord.get c ((s.otherAxes dims).get k)
    let ties := (landing c).countP fun j =>
        isExtremumTie (updates (split.symm (Shape.Coord.unlinearize j, rest))) (y c)
    Algebraic.divNat (g c)
      (if participant c && isExtremumTie (base c) (y c) then ties + 1 else ties)
  let landed := scatterBackwardUpdates (.reduce .sum) dims h indices y
  let shared := scatterBackwardUpdates (.reduce .sum) dims h indices share
  (Tensor.ofCoordFn fun c =>
      if participant c && isExtremumTie (base c) (y c) then share c else 0,
    Tensor.ofCoordFn fun u => if isExtremumTie (updates u) (landed u) then shared u else 0)

/-- Compiled code runs `scatterExtremumBackwardFast` in place of `scatterExtremumBackward`. -/
@[csimp] theorem scatterExtremumBackward_eq_fast :
    @scatterExtremumBackward = @scatterExtremumBackwardFast := by
  funext α _ s _ includeSelf y base dims h t indices updates g
  unfold scatterExtremumBackward scatterExtremumBackwardFast
  simp only [isScatterBaseParticipant_eq_buckets, scatterBuckets_getD, List.countP_filter,
    Bool.and_comm]

end TorchLean.Tensor

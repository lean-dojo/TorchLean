/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Reduce.Backward
public import TorchLean.Tensor.Scatter
public import TorchLean.Tensor.ConfiguredBinary
public import FloatLib.Floats.Formats.BinaryInterchange.Operations.Compare.EReal
public meta import TorchLean.Verify.RuntimeApprox.Roundoff.Rules
public import FloatLib.Tactic.Roundoff.Extension

/-!
# Reductions and scatters over any axes for `roundoff`

The read lemmas of `reduce` for sums, products, maxima and minima, and of `scatter`, are `roundoff`
rules. Each reads an output entry as one left fold, so the analysis bounds these operators at any
axes as the folds they are. A reduction in another order than the left fold, the default, is read
by `TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder`. A maximum or minimum steps with
`Context.maximum` or `Context.minimum`, which
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise` reads on finite values as the real `max`
or `min`. The read of `contract` is registered with the tensors themselves, in
`TorchLean.Verify.RuntimeApprox.Roundoff`.

The backward and jvp of a maximum or minimum, and the backward of a scatter by maximum or minimum,
test each entry for a tie with the extremum (`Tensor.isExtremumTie`).
`ExtremumOrder.isExtremumTie_foldl_maximum` and its minimum and scatter forms read that test against
a fold as `==` and `<` tests of the entry against the folded entries, at every scalar whose `<` and
`==` are, off NaNs, the order and the equality of a view in a linear order (`ExtremumOrder`), which
the index analysis reads as order tests of the entries. Their instances at the configured binary
formats are the program rewrites `tieReads`; those of native `Float32` and of rounded reals are in
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native` and
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ReduceOrder`.
-/

public section

attribute [roundoff_rule]
  TorchLean.Tensor.reduce_sum_apply
  TorchLean.Tensor.reduce_prod_apply
  TorchLean.Tensor.reduce_max_apply
  TorchLean.Tensor.reduce_min_apply
  TorchLean.Tensor.scatter_apply

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange

namespace TorchLean.Roundoff

open TorchLean.Tensor (isExtremumTie ScatterOp)

set_option hygiene false in
/-- The tie test of `a` against an entry of `scatter (.reduce extremum includeSelf)` over the
entries `g i` with `p i` of the list `l` and the base `b`, as `Tensor.scatter_apply` gives the
entry, read through `==` and the tests `beatsBase` and `beatsEntry` that `b` and `g i` beat `a`.
Each scalar's instance is stated at that scalar, so that its comparisons are the scalar's own,
which the analysis reads: at `Float32`, `a < b` is that of `instLTFloat32`, while the generic
theorem at `Float32` compares through `Algebraic.toLT` of its `Context` argument, which the
analysis does not match. -/
local macro "scatter_tie% " extremum:term:max l:term:max beatsBase:term:max
    beatsEntry:term:max : term =>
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
        (if (!(b == b) || ($l).any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((!decide $beatsBase && ($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          (a == b || ($l).any fun i => decide (p i) && (a == g i))))
      else
        (if (($l).any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((($l).all fun i => !decide (p i) || !decide $beatsEntry) &&
          ($l).any fun i => decide (p i) && (a == g i))))

/-- In a linear order, when `a` is not below `max b c`, `a` equals `max b c` exactly when it equals
`b` or `c`. -/
theorem eq_max_iff_of_not_lt {α : Type} [LinearOrder α] {a b c : α} (h : ¬ a < max b c) :
    a = max b c ↔ a = b ∨ a = c := by
  constructor
  · rintro rfl
    exact max_choice b c
  · rintro (rfl | rfl)
    · exact le_antisymm (le_max_left _ _) (not_lt.1 h)
    · exact le_antisymm (le_max_right _ _) (not_lt.1 h)

/-- In a linear order, when `min b c` is not below `a`, `a` equals `min b c` exactly when it equals
`b` or `c`. -/
theorem eq_min_iff_of_not_lt {α : Type} [LinearOrder α] {a b c : α} (h : ¬ min b c < a) :
    a = min b c ↔ a = b ∨ a = c := by
  constructor
  · rintro rfl
    exact min_choice b c
  · rintro (rfl | rfl)
    · exact le_antisymm (not_lt.1 h) (min_le_left _ _)
    · exact le_antisymm (not_lt.1 h) (min_le_right _ _)

/-- The laws under which the tie test of an extremum fold reads as order tests of the folded
entries (`ExtremumOrder.isExtremumTie_foldl_maximum`): of values that are not NaNs, `<` and `==` are
the order and the equality of their images under `view` in a linear order, a NaN operand makes
both false, `quietNaN` keeps NaNs, and the tie rule of an extremum returns the value chosen. -/
structure ExtremumOrder {α β : Type} [Context α] [LinearOrder β] (view : α → β) : Prop where
  /-- Of values that are not NaNs, `<` is the order of their views. -/
  lt_iff {v w : α} : Algebraic.isNaN v = false → Algebraic.isNaN w = false →
    (v < w ↔ view v < view w)
  /-- Of values that are not NaNs, `==` is the equality of their views. -/
  beq_eq {v w : α} : Algebraic.isNaN v = false → Algebraic.isNaN w = false →
    (v == w) = decide (view v = view w)
  /-- A NaN operand makes `==` false. -/
  beq_of_isNaN {v w : α} : Algebraic.isNaN v = true ∨ Algebraic.isNaN w = true → (v == w) = false
  /-- A NaN operand makes `<` false. -/
  not_lt_of_isNaN {v w : α} : Algebraic.isNaN v = true ∨ Algebraic.isNaN w = true → ¬ v < w
  /-- A quiet NaN is a NaN exactly when its operand is one. -/
  isNaN_quietNaN (v : α) : Algebraic.isNaN (Algebraic.quietNaN v) = Algebraic.isNaN v
  /-- The tie rule of an extremum returns the value chosen. -/
  extremaTie (x y r : α) : Algebraic.extremaTie x y r = r

namespace ExtremumOrder

variable {α β : Type} [Context α] [LinearOrder β] {view : α → β} (h : ExtremumOrder view)
include h

/-- A value equals itself under `==` exactly when it is not a NaN. -/
theorem beq_self (v : α) : (v == v) = !Algebraic.isNaN v := by
  cases hv : Algebraic.isNaN v
  · rw [h.beq_eq hv hv]; simp
  · simp [h.beq_of_isNaN (Or.inl hv)]

/-- Values equal under `==` are not NaNs. -/
theorem isNaN_eq_false_of_beq {a x : α} (hax : (a == x) = true) :
    Algebraic.isNaN a = false ∧ Algebraic.isNaN x = false := by
  constructor
  · cases h' : Algebraic.isNaN a
    · rfl
    · simp [h.beq_of_isNaN (Or.inl h')] at hax
  · cases h' : Algebraic.isNaN x
    · rfl
    · simp [h.beq_of_isNaN (Or.inr h')] at hax

/-- The IEEE maximum is a NaN exactly when an operand is one. -/
theorem isNaN_maximum (x y : α) :
    Algebraic.isNaN (Context.maximum x y) = (Algebraic.isNaN x || Algebraic.isNaN y) := by
  unfold Context.maximum
  simp only [h.extremaTie]
  cases h1 : Algebraic.isNaN x <;> cases h2 : Algebraic.isNaN y <;>
    simp only [h.isNaN_quietNaN, h1, h2, Bool.false_eq_true, ↓reduceIte, Bool.or_self,
      Bool.or_true, Bool.true_or]
  split_ifs <;> assumption

/-- The IEEE minimum is a NaN exactly when an operand is one. -/
theorem isNaN_minimum (x y : α) :
    Algebraic.isNaN (Context.minimum x y) = (Algebraic.isNaN x || Algebraic.isNaN y) := by
  unfold Context.minimum
  simp only [h.extremaTie]
  cases h1 : Algebraic.isNaN x <;> cases h2 : Algebraic.isNaN y <;>
    simp only [h.isNaN_quietNaN, h1, h2, Bool.false_eq_true, ↓reduceIte, Bool.or_self,
      Bool.or_true, Bool.true_or]
  split_ifs <;> assumption

/-- The IEEE maximum of values that are not NaNs has the larger view. -/
theorem view_maximum {x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false) :
    view (Context.maximum x y) = max (view x) (view y) := by
  have hlt := h.lt_iff hx hy
  have hgt := h.lt_iff hy hx
  unfold Context.maximum
  simp only [h.extremaTie, hx, hy, Bool.false_eq_true, ↓reduceIte]
  split_ifs with h1 h2
  · exact (max_eq_right (hlt.1 h1).le).symm
  · exact (max_eq_left (hgt.1 h2).le).symm
  all_goals
    have he : view x = view y := le_antisymm (not_lt.1 (mt hgt.2 h2)) (not_lt.1 (mt hlt.2 h1))
    simp [he]

/-- The IEEE minimum of values that are not NaNs has the smaller view. -/
theorem view_minimum {x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false) :
    view (Context.minimum x y) = min (view x) (view y) := by
  have hlt := h.lt_iff hx hy
  have hgt := h.lt_iff hy hx
  unfold Context.minimum
  simp only [h.extremaTie, hx, hy, Bool.false_eq_true, ↓reduceIte]
  split_ifs with h1 h2
  · exact (min_eq_right (hgt.1 h1).le).symm
  · exact (min_eq_left (hlt.1 h2).le).symm
  all_goals
    have he : view x = view y := le_antisymm (not_lt.1 (mt hgt.2 h1)) (not_lt.1 (mt hlt.2 h2))
    simp [he]

variable [DecidableLT α]

/-- At operands that are not NaNs, `a` is below their IEEE maximum exactly when it is below one
of them. -/
theorem lt_maximum {a x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false) :
    decide (a < Context.maximum x y) = (decide (a < x) || decide (a < y)) := by
  cases ha : Algebraic.isNaN a
  · have hm : Algebraic.isNaN (Context.maximum x y) = false := by simp [h.isNaN_maximum, hx, hy]
    rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    rw [h.lt_iff ha hm, h.lt_iff ha hx, h.lt_iff ha hy, h.view_maximum hx hy, lt_max_iff]
  · simp [h.not_lt_of_isNaN (Or.inl ha)]

/-- At operands that are not NaNs, their IEEE minimum is below `a` exactly when one of them is. -/
theorem minimum_lt {a x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false) :
    decide (Context.minimum x y < a) = (decide (x < a) || decide (y < a)) := by
  cases ha : Algebraic.isNaN a
  · have hm : Algebraic.isNaN (Context.minimum x y) = false := by simp [h.isNaN_minimum, hx, hy]
    rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    rw [h.lt_iff hm ha, h.lt_iff hx ha, h.lt_iff hy ha, h.view_minimum hx hy, min_lt_iff]
  · simp [h.not_lt_of_isNaN (Or.inr ha)]

/-- At operands that are not NaNs, when `a` is not below their IEEE maximum, `a` equals it under
`==` exactly when `a` equals one of them. -/
theorem beq_maximum {a x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false)
    (hn : decide (a < Context.maximum x y) = false) :
    (a == Context.maximum x y) = (a == x || a == y) := by
  cases ha : Algebraic.isNaN a
  · have hm : Algebraic.isNaN (Context.maximum x y) = false := by simp [h.isNaN_maximum, hx, hy]
    rw [h.beq_eq ha hm, h.beq_eq ha hx, h.beq_eq ha hy]
    rw [decide_eq_false_iff_not, h.lt_iff ha hm, h.view_maximum hx hy] at hn
    rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    rw [h.view_maximum hx hy]
    exact eq_max_iff_of_not_lt hn
  · simp [h.beq_of_isNaN (Or.inl ha)]

/-- At operands that are not NaNs, when their IEEE minimum is not below `a`, `a` equals it under
`==` exactly when `a` equals one of them. -/
theorem beq_minimum {a x y : α} (hx : Algebraic.isNaN x = false) (hy : Algebraic.isNaN y = false)
    (hn : decide (Context.minimum x y < a) = false) :
    (a == Context.minimum x y) = (a == x || a == y) := by
  cases ha : Algebraic.isNaN a
  · have hm : Algebraic.isNaN (Context.minimum x y) = false := by simp [h.isNaN_minimum, hx, hy]
    rw [h.beq_eq ha hm, h.beq_eq ha hx, h.beq_eq ha hy]
    rw [decide_eq_false_iff_not, h.lt_iff hm ha, h.view_minimum hx hy] at hn
    rw [Bool.eq_iff_iff]
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    rw [h.view_minimum hx hy]
    exact eq_min_iff_of_not_lt hn
  · simp [h.beq_of_isNaN (Or.inl ha)]

/-- A value is not below a value it equals under `==`. -/
theorem not_lt_of_beq {a x : α} (hax : (a == x) = true) : decide (a < x) = false := by
  obtain ⟨ha, hx⟩ := h.isNaN_eq_false_of_beq hax
  rw [h.beq_eq ha hx, decide_eq_true_iff] at hax
  simp [h.lt_iff ha hx, hax]

/-- A value is not above a value it equals under `==`. -/
theorem not_gt_of_beq {a x : α} (hax : (a == x) = true) : decide (x < a) = false := by
  obtain ⟨ha, hx⟩ := h.isNaN_eq_false_of_beq hax
  rw [h.beq_eq ha hx, decide_eq_true_iff] at hax
  simp [h.lt_iff hx ha, hax]

omit [DecidableLT α] in
/-- The tie test of `a` against a fold of `step` over the entries `g i` with `p i`, from `b`, as
tests of `a` against `b` and those entries: when one of them is a NaN, whether `a` is one;
otherwise whether no entry beats `a` and `a` equals one of them. -/
theorem isExtremumTie_foldl {ι : Type} (step : α → α → α) (beats : α → α → Bool)
    (hnan : ∀ x y : α, Algebraic.isNaN (step x y) = (Algebraic.isNaN x || Algebraic.isNaN y))
    (hbeats : ∀ a x y : α, Algebraic.isNaN x = false → Algebraic.isNaN y = false →
      beats a (step x y) = (beats a x || beats a y))
    (htie : ∀ a x y : α, Algebraic.isNaN x = false → Algebraic.isNaN y = false →
      beats a (step x y) = false → (a == step x y) = (a == x || a == y))
    (hrefl : ∀ a x : α, (a == x) = true → beats a x = false)
    (f : α → ι → α) (p : ι → Prop) [DecidablePred p] (g : ι → α)
    (hf : ∀ acc i, f acc i = if p i then step acc (g i) else acc) (a b : α) (l : List ι) :
    isExtremumTie a (l.foldl f b) =
      if (!(b == b) || l.any fun i => decide (p i) && !(g i == g i)) then !(a == a)
      else ((!beats a b && l.all fun i => !decide (p i) || !beats a (g i)) &&
        (a == b || l.any fun i => decide (p i) && (a == g i))) := by
  induction l generalizing b with
  | nil =>
    simp only [List.foldl_nil, List.any_nil, List.all_nil, Bool.or_false, Bool.and_true]
    change (a == b || (Algebraic.isNaN a && Algebraic.isNaN b)) = _
    rw [h.beq_self b, h.beq_self a]
    cases hb : Algebraic.isNaN b
    · cases hab : (a == b)
      · simp
      · simp [hrefl a b hab]
    · simp [h.beq_of_isNaN (Or.inr hb)]
  | cons i l ih =>
    rw [List.foldl_cons, ih, hf]
    by_cases hp : p i
    · simp only [hp, ↓reduceIte, decide_true, Bool.true_and, Bool.not_true, Bool.false_or,
        List.any_cons, List.all_cons]
      rw [h.beq_self (step b (g i)), hnan, h.beq_self b, h.beq_self (g i)]
      cases hb : Algebraic.isNaN b <;> cases hg : Algebraic.isNaN (g i) <;>
        simp only [Bool.not_false, Bool.not_true, Bool.or_true, Bool.true_or, Bool.false_or,
          Bool.or_false, ↓reduceIte]
      rw [hbeats a b (g i) hb hg]
      cases h1 : beats a b
      · cases h2 : beats a (g i)
        · rw [htie a b (g i) hb hg (by simp [hbeats a b (g i) hb hg, h1, h2])]
          simp [Bool.or_assoc]
        · simp
      · simp
    · simp [hp]

/-- The tie test of `a` against the left fold of `Context.maximum` over the entries `g i`, from `b`:
when one of them is a NaN, whether `a` is one; otherwise whether `a` is below none of them and
equals one. -/
theorem isExtremumTie_foldl_maximum {ι : Type} (a b : α) (g : ι → α) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.maximum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (a < b) && l.all fun i => !decide (a < g i)) &&
        (a == b || l.any fun i => a == g i)) := by
  have := h.isExtremumTie_foldl Context.maximum (fun a x => decide (a < x)) h.isNaN_maximum
    (fun _ _ _ => h.lt_maximum) (fun _ _ _ => h.beq_maximum) (fun _ _ => h.not_lt_of_beq)
    (fun acc i => Context.maximum acc (g i)) (fun _ => True) g (fun _ _ => rfl) a b l
  simpa only [decide_true, Bool.true_and, Bool.not_true, Bool.false_or] using this

/-- The tie test of `a` against the left fold of `Context.minimum` over the entries `g i`, from `b`:
when one of them is a NaN, whether `a` is one; otherwise whether none of them is below `a` and
`a` equals one. -/
theorem isExtremumTie_foldl_minimum {ι : Type} (a b : α) (g : ι → α) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.minimum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (b < a) && l.all fun i => !decide (g i < a)) &&
        (a == b || l.any fun i => a == g i)) := by
  have := h.isExtremumTie_foldl Context.minimum (fun a x => decide (x < a)) h.isNaN_minimum
    (fun _ _ _ => h.minimum_lt) (fun _ _ _ => h.beq_minimum) (fun _ _ => h.not_gt_of_beq)
    (fun acc i => Context.minimum acc (g i)) (fun _ => True) g (fun _ _ => rfl) a b l
  simpa only [decide_true, Bool.true_and, Bool.not_true, Bool.false_or] using this

omit [DecidableLT α] in
/-- The tie test of `a` against an entry of a scatter by `.reduce op s` whose combine is `step`,
over the entries `g i` with `p i` of a list without repeats (`Tensor.scatter_apply`). With the
base, or where no entry has `p i`, the entry folds them from `b`, read as in
`isExtremumTie_foldl`. Otherwise it folds them from the first, quieted (`ScatterOp.Scalar.start`),
and the read leaves out `b`. -/
private theorem isExtremumTie_scatter {ι : Type} [DecidableEq ι] (op : Tensor.ReduceOp) (s : Bool)
    [ScatterOp.Scalar (.reduce op s) α] (step : α → α → α) (beats : α → α → Bool)
    (hnan : ∀ x y : α, Algebraic.isNaN (step x y) = (Algebraic.isNaN x || Algebraic.isNaN y))
    (hbeats : ∀ a x y : α, Algebraic.isNaN x = false → Algebraic.isNaN y = false →
      beats a (step x y) = (beats a x || beats a y))
    (htie : ∀ a x y : α, Algebraic.isNaN x = false → Algebraic.isNaN y = false →
      beats a (step x y) = false → (a == step x y) = (a == x || a == y))
    (hrefl : ∀ a x : α, (a == x) = true → beats a x = false)
    (hcombine : ∀ x y : α, ScatterOp.Scalar.combine (op := .reduce op s) x y = step x y)
    (hstart : ∀ x : α, ScatterOp.Scalar.start (op := .reduce op s) x = Algebraic.quietNaN x)
    (hquiet : ∀ {v : α}, Algebraic.isNaN v = false → Algebraic.quietNaN v = v)
    (a b : α) (p : ι → Prop) [DecidablePred p] (g : ι → α) (l : List ι) (hl : l.Nodup) :
    isExtremumTie a (if (ScatterOp.reduce op s).includesSelf = true then
        l.foldl (fun acc i =>
          if p i then ScatterOp.Scalar.combine (op := .reduce op s) acc (g i) else acc) b
      else
        l.foldl (fun acc i =>
          if p i ∧ l.find? (fun j => decide (p j)) ≠ some i then
            ScatterOp.Scalar.combine (op := .reduce op s) acc (g i) else acc)
          (l.foldl (fun acc i =>
            if l.find? (fun j => decide (p j)) = some i then
              ScatterOp.Scalar.start (op := .reduce op s) (g i) else acc) b)) =
      if (s || !(l.any fun i => decide (p i))) then
        (if (!(b == b) || l.any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((!beats a b && l.all fun i => !decide (p i) || !beats a (g i)) &&
          (a == b || l.any fun i => decide (p i) && (a == g i))))
      else
        (if (l.any fun i => decide (p i) && !(g i == g i)) then !(a == a)
        else ((l.all fun i => !decide (p i) || !beats a (g i)) &&
          l.any fun i => decide (p i) && (a == g i))) := by
  have fold := h.isExtremumTie_foldl step beats hnan hbeats htie hrefl
    (fun acc i => if p i then ScatterOp.Scalar.combine (op := .reduce op s) acc (g i) else acc)
    p g (fun acc i => by simp only [hcombine]) a
  rw [ScatterOp.includesSelf_reduce]
  cases s
  · cases hfind : l.find? fun j => decide (p j) with
    | none =>
      have hp : ∀ i ∈ l, ¬ p i := fun i hi => by simpa using List.find?_eq_none.mp hfind i hi
      have hany : (l.any fun i => decide (p i)) = false := by simpa using hp
      have hfix : ∀ (q : ι → Prop) [DecidablePred q] (f : α → ι → α),
          (∀ i ∈ l, ¬ q i) → l.foldl (fun acc i => if q i then f acc i else acc) b = b :=
        fun q _ f hq => (List.foldl_ext _ (fun acc _ => acc) b fun acc i hi => by
          simp [hq i hi]).trans (List.foldl_fixed l)
      simp only [Bool.false_eq_true, ↓reduceIte, hany, Bool.not_false, Bool.false_or]
      rw [hfix _ _ fun i _ => by simp, hfix _ _ fun i hi => by simp [hp i hi], ← fold,
        hfix _ _ hp]
    | some x =>
      obtain ⟨hx, A, B, rfl, hA⟩ := List.find?_eq_some_iff_append.mp hfind
      have hA : ∀ i ∈ A, ¬ p i := fun i hi => by simpa using hA i hi
      have hxA : x ∉ A := fun hm => hA x hm (by simpa using hx)
      have hxB : x ∉ B := (List.nodup_cons.mp (List.nodup_append.mp hl).2.1).1
      have hpx : p x := by simpa using hx
      have hfix : ∀ (L : List ι) (f : α → ι → α) (c : α), (∀ acc, ∀ i ∈ L, f acc i = acc) →
          L.foldl f c = c :=
        fun L f c hf => (List.foldl_ext _ (fun acc _ => acc) c hf).trans (List.foldl_fixed L)
      have hany : ((A ++ x :: B).any fun i => decide (p i)) = true := by simp [hpx]
      have hAany : ∀ q : ι → Bool, (A.any fun i => decide (p i) && q i) = false := fun q =>
        List.any_eq_false.mpr fun i hi => by simp [hA i hi]
      have hAall : ∀ q : ι → Bool, (A.all fun i => !decide (p i) || q i) = true := fun q =>
        List.all_eq_true.mpr fun i hi => by simp [hA i hi]
      simp only [Bool.false_eq_true, ↓reduceIte, hany, Bool.not_true, Bool.or_false,
        List.foldl_append, List.foldl_cons]
      let F := fun (q : ι → Prop) [DecidablePred q] (acc : α) (i : ι) =>
        if q i then ScatterOp.Scalar.combine (op := .reduce op false) acc (g i) else acc
      have hinner : B.foldl (fun acc i => if some x = some i then
            ScatterOp.Scalar.start (op := .reduce op false) (g i) else acc)
          (ScatterOp.Scalar.start (op := .reduce op false) (g x)) =
          ScatterOp.Scalar.start (op := .reduce op false) (g x) :=
        hfix B _ _ fun acc i hi => by simp [show x ≠ i from fun he => hxB (he ▸ hi)]
      have houterA : ∀ c, A.foldl (F fun i => p i ∧ some x ≠ some i) c = c := fun c =>
        hfix A _ _ fun acc i hi => by simp [F, hA i hi]
      have houterB : ∀ c, B.foldl (F fun i => p i ∧ some x ≠ some i) c = B.foldl (F p) c :=
        fun c => List.foldl_ext _ _ _ fun acc i hi => by
          simp [F, show x ≠ i from fun he => hxB (he ▸ hi)]
      simp only [hinner, ne_self_iff_false, and_false, ↓reduceIte]
      rw [houterA, houterB, fold, hstart]
      simp only [List.any_append, List.all_append, List.any_cons, List.all_cons, hAany, hAall,
        hpx, decide_true, Bool.true_and, Bool.not_true, Bool.false_or]
      rw [h.beq_self (Algebraic.quietNaN (g x)), h.isNaN_quietNaN, h.beq_self (g x)]
      cases hg : Algebraic.isNaN (g x)
      · rw [hquiet hg]
      · simp
  · simp only [↓reduceIte, Bool.true_or]
    exact fold b l

/-- The tie test of `a` against the scatter fold of `.reduce .max` over the entries `g i` with
`p i`, from `b`, as in `isExtremumTie_foldl_maximum` over the entries with `p i`. -/
theorem isExtremumTie_foldl_scatterMax {ι : Type} (a b : α) (p : ι → Prop) [DecidablePred p]
    (g : ι → α) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i =>
        if p i then ScatterOp.Scalar.combine (op := .reduce .max) acc (g i) else acc) b) =
      if (!(b == b) || l.any fun i => decide (p i) && !(g i == g i)) then !(a == a)
      else ((!decide (a < b) && l.all fun i => !decide (p i) || !decide (a < g i)) &&
        (a == b || l.any fun i => decide (p i) && (a == g i))) :=
  h.isExtremumTie_foldl Context.maximum (fun a x => decide (a < x)) h.isNaN_maximum
    (fun _ _ _ => h.lt_maximum) (fun _ _ _ => h.beq_maximum) (fun _ _ => h.not_lt_of_beq)
    (fun acc i => if p i then ScatterOp.Scalar.combine (op := .reduce .max) acc (g i) else acc)
    p g (fun _ _ => rfl) a b l

/-- The tie test of `a` against the scatter fold of `.reduce .min` over the entries `g i` with
`p i`, from `b`, as in `isExtremumTie_foldl_minimum` over the entries with `p i`. -/
theorem isExtremumTie_foldl_scatterMin {ι : Type} (a b : α) (p : ι → Prop) [DecidablePred p]
    (g : ι → α) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i =>
        if p i then ScatterOp.Scalar.combine (op := .reduce .min) acc (g i) else acc) b) =
      if (!(b == b) || l.any fun i => decide (p i) && !(g i == g i)) then !(a == a)
      else ((!decide (b < a) && l.all fun i => !decide (p i) || !decide (g i < a)) &&
        (a == b || l.any fun i => decide (p i) && (a == g i))) :=
  h.isExtremumTie_foldl Context.minimum (fun a x => decide (x < a)) h.isNaN_minimum
    (fun _ _ _ => h.minimum_lt) (fun _ _ _ => h.beq_minimum) (fun _ _ => h.not_gt_of_beq)
    (fun acc i => if p i then ScatterOp.Scalar.combine (op := .reduce .min) acc (g i) else acc)
    p g (fun _ _ => rfl) a b l

/-- The tie test of `a` against an entry of `scatter (.reduce .max includeSelf)` over the entries
`g i` with `p i` of a list without repeats, where `quietNaN` keeps the values that are not NaNs.
With the base, or where no entry has `p i`, the entry folds them from `b`, and the read is that of
`isExtremumTie_foldl_scatterMax`; otherwise it folds them alone, and the read leaves out `b`. With
`includeSelf` false, the update `1` scattered onto the base `5` gives `1`, which the update ties
and the base does not. -/
theorem isExtremumTie_scatterMax {ι : Type} [DecidableEq ι] {includeSelf : Bool}
    (hquiet : ∀ {v : α}, Algebraic.isNaN v = false → Algebraic.quietNaN v = v)
    (a b : α) (p : ι → Prop) [DecidablePred p] (g : ι → α) (l : List ι) (hl : l.Nodup) :
    scatter_tie% .max l (a < b) (a < g i) :=
  h.isExtremumTie_scatter .max includeSelf Context.maximum (fun a x => decide (a < x))
    h.isNaN_maximum (fun _ _ _ => h.lt_maximum) (fun _ _ _ => h.beq_maximum)
    (fun _ _ => h.not_lt_of_beq) (fun _ _ => rfl) (fun _ => rfl) hquiet a b p g l hl

/-- The tie test of `a` against an entry of `scatter (.reduce .min includeSelf)`, as in
`isExtremumTie_scatterMax` with `isExtremumTie_foldl_scatterMin`. -/
theorem isExtremumTie_scatterMin {ι : Type} [DecidableEq ι] {includeSelf : Bool}
    (hquiet : ∀ {v : α}, Algebraic.isNaN v = false → Algebraic.quietNaN v = v)
    (a b : α) (p : ι → Prop) [DecidablePred p] (g : ι → α) (l : List ι) (hl : l.Nodup) :
    scatter_tie% .min l (b < a) (g i < a) :=
  h.isExtremumTie_scatter .min includeSelf Context.minimum (fun a x => decide (x < a))
    h.isNaN_minimum (fun _ _ _ => h.minimum_lt) (fun _ _ _ => h.beq_minimum)
    (fun _ _ => h.not_gt_of_beq) (fun _ _ => rfl) (fun _ => rfl) hquiet a b p g l hl

end ExtremumOrder

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

open ExecFloat.Binary (isNaN toModel)

/-- A configured value that is not a NaN has an extended real, `Model.toEReal`. -/
theorem toEReal?_eq_toEReal {v : Value} (h : isNaN v = false) :
    Model.toEReal? (toModel v) = some (Model.toEReal (toModel v)) := by
  obtain ⟨e, he⟩ := Model.exists_toEReal?_of_isNaN_eq_false (toModel v) h
  rw [he, Model.toEReal_of_toEReal? he]

/-- The configured values order and compare as their extended reals, `Model.toEReal`. -/
theorem extremumOrder : ExtremumOrder fun v : Value => Model.toEReal (toModel v) where
  lt_iff hv hw := by
    rw [ExecFloat.Binary.lt_iff_compare_eq_lt]
    exact Model.compare_eq_some_lt_iff_toEReal_lt (toEReal?_eq_toEReal hv)
      (toEReal?_eq_toEReal hw)
  beq_eq {v w} hv hw := by
    rw [Bool.eq_iff_iff, decide_eq_true_iff]
    change ExecFloat.compareEqual v w = true ↔ _
    rw [ExecFloat.compareEqual, ExecFloat.Binary.compare_eq_compare_toModel, beq_iff_eq]
    exact Model.compare_eq_some_eq_iff_toEReal_eq (toEReal?_eq_toEReal hv)
      (toEReal?_eq_toEReal hw)
  beq_of_isNaN {v w} h := by
    change ExecFloat.compareEqual v w = false
    simp [ExecFloat.compareEqual, ExecFloat.Binary.compare_eq_none_of_isNaN h]
  not_lt_of_isNaN h := ExecFloat.Binary.not_lt_of_isNaN h
  isNaN_quietNaN z := by
    change Model.isNaN (toModel (ExecFloat.Binary.ofModel (Model.quietNaN (toModel z)) : Value)) = _
    rw [ExecFloat.Binary.toModel_ofModel, Model.isNaN_quietNaN]
    rfl
  extremaTie _ _ _ := rfl

/-- The configured instance of `ExtremumOrder.isExtremumTie_foldl_maximum`, a program rewrite of the
`reduce .max` backward and jvp sites. -/
theorem isExtremumTie_foldl_maximum {ι : Type} (a b : Value) (g : ι → Value) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.maximum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (a < b) && l.all fun i => !decide (a < g i)) &&
        (a == b || l.any fun i => a == g i)) :=
  (extremumOrder (format := format) (plan := plan) (code := code)).isExtremumTie_foldl_maximum
    a b g l

/-- The configured instance of `ExtremumOrder.isExtremumTie_foldl_minimum`, a program rewrite of the
`reduce .min` backward and jvp sites. -/
theorem isExtremumTie_foldl_minimum {ι : Type} (a b : Value) (g : ι → Value) (l : List ι) :
    isExtremumTie a (l.foldl (fun acc i => Context.minimum acc (g i)) b) =
      if (!(b == b) || l.any fun i => !(g i == g i)) then !(a == a)
      else ((!decide (b < a) && l.all fun i => !decide (g i < a)) &&
        (a == b || l.any fun i => a == g i)) :=
  (extremumOrder (format := format) (plan := plan) (code := code)).isExtremumTie_foldl_minimum
    a b g l

/-- Quieting returns a configured value that is not a NaN unchanged. -/
private theorem quietNaN_eq_self {z : Value} (hz : Algebraic.isNaN z = false) :
    Algebraic.quietNaN z = z := by
  change ExecFloat.Binary.ofModel (Model.quietNaN (toModel z)) = z
  rw [Model.quietNaN_eq_self_of_isNaN_eq_false _ hz, ExecFloat.Binary.ofModel_toModel]

/-- The configured instance of `ExtremumOrder.isExtremumTie_scatterMax`, a program rewrite of
the `scatter (.reduce .max includeSelf)` backward sites. -/
theorem isExtremumTie_scatterMax {n : Nat} {includeSelf : Bool} (a b : Value)
    (p : Fin n → Prop) [DecidablePred p] (g : Fin n → Value) :
    scatter_tie% .max (List.finRange n) (a < b) (a < g i) :=
  (extremumOrder (format := format) (plan := plan) (code := code)).isExtremumTie_scatterMax
    quietNaN_eq_self a b p g _ (List.nodup_finRange n)

/-- The configured instance of `ExtremumOrder.isExtremumTie_scatterMin`, a program rewrite of
the `scatter (.reduce .min includeSelf)` backward sites. -/
theorem isExtremumTie_scatterMin {n : Nat} {includeSelf : Bool} (a b : Value)
    (p : Fin n → Prop) [DecidablePred p] (g : Fin n → Value) :
    scatter_tie% .min (List.finRange n) (b < a) (g i < a) :=
  (extremumOrder (format := format) (plan := plan) (code := code)).isExtremumTie_scatterMin
    quietNaN_eq_self a b p g _ (List.nodup_finRange n)

end Configured

end TorchLean.Roundoff

end

public meta section

namespace TorchLean.Roundoff

open FloatLib.Floats.Formats.BinaryInterchange.Roundoff

/-- The tie tests of the maximum and minimum folds of `reduce` and `scatter` at the configured
formats as `==` and `<` tests of the folded entries, program rewrites at the default priority. -/
def tieReads : Extension where
  programRewrites := #[(``isExtremumTie_foldl_maximum, eval_prio default),
    (``isExtremumTie_foldl_minimum, eval_prio default),
    (``isExtremumTie_scatterMax, eval_prio default),
    (``isExtremumTie_scatterMin, eval_prio default)]

attribute [roundoff_extension] tieReads

end TorchLean.Roundoff

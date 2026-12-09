/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Thread
public import Std.Data.HashMap

/-!
# Profiler Analysis

What the profiler computes from recorded events, for keys of any type: interval unions, device
self time, rows grouped by key with their statistics, self-time shares and summaries. The
theorems make no assumption about the measurements themselves.

- `union xs` is the length of the union of the intervals `xs`. `union_le`: it is at most the
  length of any interval that contains them all. `union_eq_sum`: it is the sum of their lengths
  when they are pairwise disjoint. `union_perm`: it does not depend on their order.
- `deviceSelf` is the device time of a span outside the device intervals of its children, each
  clipped to the span's own. `childDevices` collects those intervals for every span in one pass,
  and `childDevices_perm` says that it collects exactly the children's intervals, up to order.
  `deviceSelf_add_union`: device self time plus the length of the union of the children's clipped
  intervals is the span's device time, so the natural-number subtraction in device self time
  never truncates.
- A `Sample` is the contribution of one event: its key, host self and total time, device self and
  total time, heartbeats, counters and FLOPs. Its counters are self readings, like its self time:
  `selfCounters` subtracts from each additive reading of the event the readings of its stored
  children (collected by `childCounters`). Its total counters are the event's own readings, which
  include the work of the spans nested inside it.
- `rows g l` groups the samples `l` by `g` applied to their keys, in key order, for any `g` into a
  type with a lawful order. `rows_perm`: the rows do not depend on the order of `l`, so merging
  captures amounts to appending their samples. `mem_rows_key` and `rows_keys_nodup`: there is
  exactly one row per group. `rows_totals`: a row's totals are the sum of its samples' totals.
  `sum_rows`: every additive column of the rows sums to the same column of the samples, for any
  additive map from `Totals` into a commutative monoid (such as `Nat` or `Int`). `rows_flops`: when
  every sample of a row costs `n` FLOPs, the row costs its number of calls times `n`.
  `Row.valid_of_mem_rows`: every row has at least one call, satisfies
  `min ≤ median ≤ p95 ≤ max` (nearest-rank `percentile`s of its host times), and has a mean equal
  to the floor of its total time divided by its calls.
- `Totals` is a commutative monoid, with counters combined by `Counter.combine` (a sum for
  additive counters, a maximum for the peaks and the device error). `Totals.columns` and
  `Row.statistics` name the columns of totals and rows, and `Totals.ofColumns_columns` and
  `Row.ofStatistics_statistics` state that the totals and the row can be rebuilt from those
  values; the summary decoder of `TorchLean.Profiler.Export` relies on this.
- `shares xs` gives each element of `xs` its share of their sum in basis points. `length_shares`
  and `sum_shares`: there is one share per element, and the shares sum to exactly 10000 when the
  sum is positive. `shares_floor`: each share is the floor of the exact share or one more.
- `summarize g l` is the rows in display order (largest self time first, then by key), their
  shares and the totals of all samples. `summarize_perm`: the summary does not depend on the order
  of `l`. `Summary.check` tests the laws that a single summary must satisfy (the row laws, one
  row per group, column sums equal to the totals, and the shares), for summaries read back from
  disk; `check_summarize` proves that every summary computed here passes it.
- `Key.group dims` keeps only a key's tags for the dimensions `dims`: grouping by dimensions.
- `causality` reports device intervals that stop before they start, start more than a slack
  before their span's host start, or lie outside their parent's device interval.
  `Thread.issues` reports clamped readings, unmatched finishes, dropped spans and spans still
  open. These are runtime checks on measurements, not theorems.

Durations, device intervals and counters are measurements. This module proves how they are
aggregated, not that they are accurate.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

section Algebra

variable {α β : Type} [Add β] [Zero β]

/-- A function that maps 0 to 0 and sums to sums maps a sum to the sum of its images. -/
theorem map_sum {γ : Type} [Add γ] [Zero γ] (c : γ → β) (h0 : c 0 = 0)
    (hc : ∀ a b, c (a + b) = c a + c b) (l : List γ) : c l.sum = (l.map c).sum := by
  induction l with
  | nil => exact h0
  | cons a l ih => simp [hc, ih]

variable [Std.Associative (α := β) (· + ·)] [Std.Commutative (α := β) (· + ·)]

/-- A sum does not depend on the order of its terms. -/
theorem sum_perm {l l' : List β} (h : l.Perm l') : l.sum = l'.sum := by
  simp only [List.sum_eq_foldr]
  refine h.foldr_eq' (fun x _ y _ z => ?_) 0
  rw [← Std.Associative.assoc (op := (· + ·)), Std.Commutative.comm (op := (· + ·)) y x,
    Std.Associative.assoc (op := (· + ·))]

variable [Std.LawfulIdentity (· + ·) (0 : β)]

omit [Std.Associative (α := β) (· + ·)] [Std.Commutative (α := β) (· + ·)] in
/-- A sum of zeros is zero. -/
theorem sum_zeros {γ : Type} (l : List γ) : (l.map fun _ => (0 : β)).sum = 0 := by
  induction l with
  | nil => rfl
  | cons _ l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    exact Std.LawfulLeftIdentity.left_id (op := fun a b : β => a + b) 0

omit [Std.LawfulIdentity (· + ·) (0 : β)] in
/-- Adding `v` to the term of the one key `x` adds `v` to the sum, when the keys have no
duplicates. -/
theorem sum_single {ρ : Type} [BEq ρ] [LawfulBEq ρ] (x : ρ) (v : β) (S : ρ → β) {ks : List ρ}
    (hk : ks.Nodup) (hx : x ∈ ks) :
    (ks.map fun k => if x == k then v + S k else S k).sum = v + (ks.map S).sum := by
  induction ks with
  | nil => simp at hx
  | cons k ks ih =>
    have ⟨hk0, hks⟩ := List.nodup_cons.1 hk
    simp only [List.map_cons, List.sum_cons]
    by_cases e : x = k
    · subst e
      rw [List.map_congr_left (g := S) fun k' hk' => by
        have : (x == k') = false := by simp only [beq_eq_false_iff_ne]; exact fun h => hk0 (h ▸ hk')
        simp [this]]
      simp only [beq_self_eq_true, ↓reduceIte]
      exact Std.Associative.assoc (op := (· + ·)) _ _ _
    · have hx' : x ∈ ks := by simpa [e] using hx
      have : (x == k) = false := by simpa using e
      rw [this, ih hks hx']
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [← Std.Associative.assoc (op := (· + ·)), Std.Commutative.comm (op := (· + ·)) (S k) v,
        Std.Associative.assoc (op := (· + ·))]

/-- Summing over each key the terms with that key gives the sum of all terms, when every term's
key is in `ks` and `ks` has no duplicates. -/
theorem sum_filter_keys {ρ : Type} [BEq ρ] [LawfulBEq ρ] (f : α → ρ) (w : α → β) {ks : List ρ}
    (hk : ks.Nodup) {m : List α} (hm : ∀ a ∈ m, f a ∈ ks) :
    (ks.map fun k => ((m.filter (f · == k)).map w).sum).sum = (m.map w).sum := by
  induction m with
  | nil => exact sum_zeros ks
  | cons a m ih =>
    rw [List.map_congr_left (g := fun k => if f a == k then w a + ((m.filter (f · == k)).map w).sum
      else ((m.filter (f · == k)).map w).sum) fun k _ => by rw [List.filter_cons]; split <;> rfl,
      sum_single _ _ _ hk (hm a List.mem_cons_self),
      ih fun b hb => hm b (List.mem_cons_of_mem a hb)]
    rfl

end Algebra

/-! ## Interval unions -/

namespace Interval

/-- The order intervals are swept in: by start, then by stop. -/
def le (i j : Interval) : Bool := i.start < j.start || (i.start == j.start && i.stop ≤ j.stop)

/-- The intervals of `xs` that are not empty, in the order `le`. -/
def ordered (xs : List Interval) : List Interval :=
  (xs.filter fun i => i.start < i.stop).mergeSort le

/-- The union length of the block `[lo, hi)` and of the intervals `l`, plus `acc`, when the
intervals come in order of their starts. -/
def sweep (acc lo hi : Nat) : List Interval → Nat
  | [] => acc + (hi - lo)
  | i :: rest =>
    if i.start ≤ hi then sweep acc lo (max hi i.stop) rest
    else sweep (acc + (hi - lo)) i.start i.stop rest

/-- `le` is transitive. -/
theorem le_trans (i j k : Interval) : i.le j → j.le k → i.le k := by
  simp only [le, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq]; omega

/-- `le` is total. -/
theorem le_total (i j : Interval) : i.le j || j.le i := by
  simp only [le, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq]; omega

/-- `ordered` sorts by `le`. -/
theorem pairwise_ordered (xs : List Interval) : (ordered xs).Pairwise fun i j => i.le j :=
  List.pairwise_mergeSort le_trans le_total _

/-- `ordered` keeps exactly the nonempty intervals. -/
theorem ordered_perm (xs : List Interval) :
    (ordered xs).Perm (xs.filter fun i => i.start < i.stop) :=
  List.mergeSort_perm _ _

/-- An interval of `ordered xs` is a nonempty interval of `xs`. -/
theorem mem_ordered {xs : List Interval} {i : Interval} (h : i ∈ ordered xs) :
    i ∈ xs ∧ i.start < i.stop := by
  simpa using (ordered_perm xs).subset h

/-- Two orderings of permuted lists are equal, since `le` is antisymmetric. -/
theorem ordered_eq_of_perm {xs ys : List Interval} (h : xs.Perm ys) : ordered xs = ordered ys :=
  List.Perm.eq_of_pairwise
    (fun i j _ _ h₁ h₂ => by
      obtain ⟨a, b⟩ := i; obtain ⟨c, d⟩ := j
      simp only [le, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h₁ h₂
      simp only [Interval.mk.injEq]; omega)
    (pairwise_ordered xs) (pairwise_ordered ys)
    ((ordered_perm xs).trans ((h.filter _).trans (ordered_perm ys).symm))

/-- A sweep of intervals that stop by `b` adds at most the time up to `b`. -/
theorem sweep_le {b : Nat} (acc lo hi : Nat) (l : List Interval)
    (hl : ∀ i ∈ l, i.start ≤ i.stop ∧ i.stop ≤ b) (h₁ : lo ≤ hi) (h₂ : hi ≤ b) :
    sweep acc lo hi l + lo ≤ acc + b := by
  induction l generalizing acc lo hi with
  | nil => simp only [sweep]; omega
  | cons i rest ih =>
    have hi' := hl i List.mem_cons_self
    have hr : ∀ j ∈ rest, j.start ≤ j.stop ∧ j.stop ≤ b := fun j hj =>
      hl j (List.mem_cons_of_mem i hj)
    simp only [sweep]
    split
    · exact ih _ _ _ hr (Nat.le_trans h₁ (Nat.le_max_left _ _)) (Nat.max_le.2 ⟨h₂, hi'.2⟩)
    · have := ih (acc + (hi - lo)) _ _ hr hi'.1 hi'.2; omega

/-- A sweep of intervals that come one after another adds their lengths. -/
theorem sweep_eq (acc lo hi : Nat) (l : List Interval) (hl : ∀ i ∈ l, i.start < i.stop)
    (hp : l.Pairwise fun i j => i.stop ≤ j.start) (h₁ : lo ≤ hi) (h₂ : ∀ i ∈ l, hi ≤ i.start) :
    sweep acc lo hi l = acc + (hi - lo) + (l.map length).sum := by
  induction l generalizing acc lo hi with
  | nil => simp [sweep]
  | cons i rest ih =>
    have hi' := hl i List.mem_cons_self
    have hs := h₂ i List.mem_cons_self
    have ⟨hpi, hpr⟩ := List.pairwise_cons.1 hp
    have hr : ∀ j ∈ rest, j.start < j.stop := fun j hj => hl j (List.mem_cons_of_mem i hj)
    simp only [sweep, List.map_cons, List.sum_cons, length]
    split
    · have hm : max hi i.stop = i.stop := Nat.max_eq_right (by omega)
      rw [hm, ih _ _ _ hr hpr (by omega) hpi]; omega
    · rw [ih _ _ _ hr hpr (by omega) hpi]; omega

end Interval

/-- The length of the union of the intervals `xs`. Empty and reversed intervals add nothing. -/
def union (xs : List Interval) : Nat :=
  match Interval.ordered xs with
  | [] => 0
  | i :: rest => Interval.sweep 0 i.start i.stop rest

/-- The union of intervals inside `[a, b]` is at most `b - a` long. -/
theorem union_le {xs : List Interval} {a b : Nat} (h : ∀ i ∈ xs, a ≤ i.start ∧ i.stop ≤ b) :
    union xs ≤ b - a := by
  unfold union
  split
  · exact Nat.zero_le _
  · rename_i i rest heq
    have hm : ∀ j ∈ i :: rest, a ≤ j.start ∧ j.stop ≤ b ∧ j.start < j.stop := fun j hj => by
      have := Interval.mem_ordered (heq ▸ hj); have := h j this.1; omega
    have hi := hm i List.mem_cons_self
    have := Interval.sweep_le (b := b) 0 i.start i.stop rest
      (fun j hj => by have := hm j (List.mem_cons_of_mem i hj); omega) (by omega) hi.2.1
    omega

/-- The union does not depend on the order of the intervals. -/
theorem union_perm {xs ys : List Interval} (h : xs.Perm ys) : union xs = union ys := by
  unfold union; rw [Interval.ordered_eq_of_perm h]

/-- The union of pairwise disjoint intervals is the sum of their lengths. -/
theorem union_eq_sum {xs : List Interval} (h : xs.Pairwise Interval.Disjoint) :
    union xs = (xs.map Interval.length).sum := by
  have hfilter : ((xs.filter fun i => i.start < i.stop).map Interval.length).sum =
      (xs.map Interval.length).sum := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.filter_cons, List.map_cons, List.sum_cons]
      split
      · simp only [List.map_cons, List.sum_cons, ih (List.pairwise_cons.1 h).2]
      · rename_i hx
        simp only [decide_eq_true_eq] at hx
        rw [ih (List.pairwise_cons.1 h).2]; simp only [Interval.length]; omega
  have hd : (Interval.ordered xs).Pairwise Interval.Disjoint :=
    ((h.sublist List.filter_sublist).perm (Interval.ordered_perm xs).symm
      fun {i j} (hij : i.Disjoint j) => hij.symm)
  have hp : (Interval.ordered xs).Pairwise fun i j => i.stop ≤ j.start :=
    ((Interval.pairwise_ordered xs).and hd).imp_of_mem fun {i j} hi hj ⟨hle, hdis⟩ => by
      have := (Interval.mem_ordered hi).2; have := (Interval.mem_ordered hj).2
      simp only [Interval.le, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true,
        beq_iff_eq] at hle
      simp only [Interval.Disjoint] at hdis; omega
  rw [← hfilter, ← List.Perm.sum_nat ((Interval.ordered_perm xs).map _)]
  unfold union
  split
  · rename_i heq; simp [heq]
  · rename_i i rest heq
    rw [heq] at hp
    have hl : ∀ j ∈ i :: rest, j.start < j.stop := fun j hj =>
      (Interval.mem_ordered (heq ▸ hj)).2
    have ⟨hpi, hpr⟩ := List.pairwise_cons.1 hp
    rw [Interval.sweep_eq _ _ _ _ (fun j hj => hl j (List.mem_cons_of_mem i hj)) hpr
      (Nat.le_of_lt (hl i List.mem_cons_self)) hpi, heq]
    simp [Interval.length]

/-! ## Device self time -/

namespace Interval

/-- The time of `d` outside the intervals `inner`, each clipped to `d`. -/
def outside (d : Interval) (inner : List Interval) : Nat :=
  d.length - union (inner.map (·.clip d))

/-- The time of `d` outside `inner` and the union of `inner` clipped to `d` add up to the length
of `d`. -/
theorem outside_add_union (d : Interval) (inner : List Interval) :
    d.outside inner + union (inner.map (·.clip d)) = d.length := by
  have : union (inner.map (·.clip d)) ≤ max d.start d.stop - d.start :=
    union_le fun i hi => by
      obtain ⟨j, -, rfl⟩ := List.mem_map.1 hi
      simp only [clip]; omega
  simp only [outside, length] at *; omega

end Interval

variable {κ : Type}

/-- The device intervals of the children of every span, keyed by thread and parent index. -/
def childDevices (es : List (Event κ)) : Std.HashMap (UInt64 × Nat) (List Interval) :=
  es.foldl (fun m c => match c.parent, c.device with
    | some p, some d => m.insert (c.thread, p) (d :: m.getD (c.thread, p) [])
    | _, _ => m) {}

/-- The device time of `e` outside the device intervals of its children in `inner`, or 0 when
`e` has no device interval. -/
def deviceSelf (inner : Std.HashMap (UInt64 × Nat) (List Interval)) (e : Event κ) : Nat :=
  match e.device with
  | none => 0
  | some d => d.outside (inner.getD (e.thread, e.index) [])

/-- The fold of `childDevices` adds, for each span, the device intervals of its children. -/
theorem getD_childDevices (es : List (Event κ)) (m : Std.HashMap (UInt64 × Nat) (List Interval))
    (t : UInt64) (i : Nat) :
    (es.foldl (fun m c => match c.parent, c.device with
      | some p, some d => m.insert (c.thread, p) (d :: m.getD (c.thread, p) [])
      | _, _ => m) m).getD (t, i) [] =
      (((under es i).filter fun c => decide (c.thread = t)).filterMap (·.device)).reverse ++
        m.getD (t, i) [] := by
  induction es generalizing m with
  | nil => rfl
  | cons c es ih =>
    rw [List.foldl_cons, ih]
    simp only [under, List.filter_cons]
    rcases hp : c.parent with _ | p <;> rcases hd : c.device with _ | d
    · simp
    · simp
    · by_cases hpi : p = i <;> by_cases ht : c.thread = t <;> simp [hd, hpi, ht]
    · by_cases hpi : p = i <;> by_cases ht : c.thread = t <;>
        simp [hd, hpi, ht, Std.HashMap.getD_insert]

/-- The device intervals that `childDevices` keeps for a span are those of its children. -/
theorem childDevices_perm (es : List (Event κ)) (e : Event κ) :
    ((childDevices es).getD (e.thread, e.index) []).Perm
      ((children es e).filterMap (·.device)) := by
  rw [childDevices, getD_childDevices]
  simp [children]

/-- A span's device self time and the union of its children's device intervals, clipped to its
own, add up to its device time. -/
theorem deviceSelf_add_union {es : List (Event κ)} {e : Event κ} {d : Interval}
    (hd : e.device = some d) :
    deviceSelf (childDevices es) e +
      union (((children es e).filterMap (·.device)).map (·.clip d)) = d.length := by
  rw [← union_perm ((childDevices_perm es e).map _)]
  simp only [deviceSelf, hd]
  exact Interval.outside_add_union _ _

/-! ## Totals and samples -/

/-- Combining readings of a counter does not depend on their order. -/
theorem Counter.combine_comm (c : Counter) (a b : Int) : c.combine a b = c.combine b a := by
  simp only [Counter.combine]; split
  · exact Int.add_comm a b
  · exact Int.max_comm a b

/-- Combining readings of a counter does not depend on their grouping. -/
theorem Counter.combine_assoc (c : Counter) (a b d : Int) :
    c.combine (c.combine a b) d = c.combine a (c.combine b d) := by
  simp only [Counter.combine]; split
  · exact Int.add_assoc a b d
  · exact Int.max_assoc a b d

instance (c : Counter) : Std.Commutative c.combine := ⟨c.combine_comm⟩
instance (c : Counter) : Std.Associative c.combine := ⟨c.combine_assoc⟩

/-- The columns a row adds up over its events. Counters are combined by `Counter.combine`; an
absent counter was not measured. -/
@[ext] structure Totals where
  /-- The number of events. -/
  calls : Nat := 0
  /-- Host time outside children, in nanoseconds. -/
  selfNs : Nat := 0
  /-- Host time, in nanoseconds. -/
  totalNs : Nat := 0
  /-- The number of events with a device interval. -/
  deviceCalls : Nat := 0
  /-- Device time outside children, in nanoseconds. -/
  deviceSelfNs : Nat := 0
  /-- Device time, in nanoseconds. -/
  deviceTotalNs : Nat := 0
  /-- Heartbeats. -/
  beats : Nat := 0
  /-- Heartbeats outside children. -/
  selfBeats : Nat := 0
  /-- The combined self reading of each counter (`selfCounters`: an event's reading less those of
  its stored children), `none` where no event measured it. -/
  counters : Counter → Option Int := fun _ => none
  /-- The combined reading of each counter over whole events, their children's work included, so
  that nested events count a unit of work once per level. -/
  totalCounters : Counter → Option Int := fun _ => none
  deriving Inhabited

namespace Totals

/-- Column by column: sums, and counters combined. -/
def add (a b : Totals) : Totals where
  calls := a.calls + b.calls
  selfNs := a.selfNs + b.selfNs
  totalNs := a.totalNs + b.totalNs
  deviceCalls := a.deviceCalls + b.deviceCalls
  deviceSelfNs := a.deviceSelfNs + b.deviceSelfNs
  deviceTotalNs := a.deviceTotalNs + b.deviceTotalNs
  beats := a.beats + b.beats
  selfBeats := a.selfBeats + b.selfBeats
  counters c := (a.counters c).merge c.combine (b.counters c)
  totalCounters c := (a.totalCounters c).merge c.combine (b.totalCounters c)

instance : Add Totals := ⟨add⟩
instance : Zero Totals := ⟨{}⟩

instance : Std.Associative (α := Totals) (· + ·) where
  assoc a b c := by
    show add (add a b) c = add a (add b c)
    apply Totals.ext <;> simp only [add] <;> try omega
    all_goals funext k; exact Std.Associative.assoc (op := Option.merge k.combine) _ _ _

instance : Std.Commutative (α := Totals) (· + ·) where
  comm a b := by
    show add a b = add b a
    apply Totals.ext <;> simp only [add] <;> try omega
    all_goals funext k; exact Std.Commutative.comm (op := Option.merge k.combine) _ _

instance : Std.LawfulIdentity (α := Totals) (· + ·) 0 where
  left_id a := by
    show add {} a = a
    apply Totals.ext <;> simp only [add] <;> try omega
    · funext k; cases a.counters k <;> rfl
    · funext k; cases a.totalCounters k <;> rfl
  right_id a := by
    show add a {} = a
    apply Totals.ext <;> simp only [add] <;> try omega
    · funext k; cases a.counters k <;> rfl
    · funext k; cases a.totalCounters k <;> rfl

/-- The columns of `Totals` that add up, by name. -/
def columns : List (String × (Totals → Nat)) :=
  [ ("calls", calls), ("self_ns", selfNs), ("total_ns", totalNs), ("device_calls", deviceCalls),
    ("device_self_ns", deviceSelfNs), ("device_total_ns", deviceTotalNs), ("beats", beats),
    ("self_beats", selfBeats) ]

/-- The totals with the values `ns` of `columns`, in its order, the self counters `counters` and
the counters of whole events `totalCounters`; the inverse of `columns` (`ofColumns_columns`). -/
def ofColumns (ns : List Nat) (counters totalCounters : Counter → Option Int) : Option Totals :=
  match ns with
  | [calls, selfNs, totalNs, deviceCalls, deviceSelfNs, deviceTotalNs, beats, selfBeats] =>
    some ⟨calls, selfNs, totalNs, deviceCalls, deviceSelfNs, deviceTotalNs, beats, selfBeats,
      counters, totalCounters⟩
  | _ => none

/-- The values of `columns` and the counters give the totals back. -/
theorem ofColumns_columns (t : Totals) :
    ofColumns (columns.map (·.2 t)) t.counters t.totalCounters = some t :=
  rfl

/-- The two counter columns of totals, by what `Summary.problem` calls them: the self readings
(`counters`) and the readings over whole events (`totalCounters`). -/
def counterColumns : List (String × (Totals → Counter → Option Int)) :=
  [("counter", counters), ("total counter", totalCounters)]

/-- The reading of counter `c` in the counter column `col`, 0 where it was not measured. -/
def reading (col : Totals → Counter → Option Int) (c : Counter) (t : Totals) : Int :=
  (col t c).getD 0

/-- Combining two optional readings of an additive counter adds them, an absent one counting 0. -/
theorem getD_merge {c : Counter} (h : c.additive = true) (a b : Option Int) :
    (a.merge c.combine b).getD 0 = a.getD 0 + b.getD 0 := by
  cases a <;> cases b <;> simp [Option.merge, Counter.combine, h]

/-- Every column of `columns` maps sums to sums, and is 0 in the empty totals. -/
theorem columns_add {name : String} {f : Totals → Nat} (h : (name, f) ∈ columns) :
    f 0 = 0 ∧ ∀ a b : Totals, f (a + b) = f a + f b := by
  simp only [columns, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at h
  rcases h with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
    ⟨-, rfl⟩ <;> exact ⟨rfl, fun _ _ => rfl⟩

/-- The reading of an additive counter in either counter column maps sums to sums, and reads 0
in the empty totals. -/
theorem reading_add {name : String} {col : Totals → Counter → Option Int}
    (hcol : (name, col) ∈ counterColumns) {c : Counter} (h : c.additive = true) :
    reading col c 0 = 0 ∧
      ∀ a b : Totals, reading col c (a + b) = reading col c a + reading col c b := by
  simp only [counterColumns, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hcol
  rcases hcol with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact ⟨rfl, fun a b => getD_merge h _ _⟩

end Totals

/-- What one event contributes to a row: its key, host self and total time, device self and
total time, heartbeats, counters and FLOPs. -/
structure Sample (κ : Type) where
  /-- The event's key. -/
  key : κ
  /-- Host time outside children. -/
  selfNs : Nat
  /-- Host time. -/
  totalNs : Nat
  /-- Device time outside children and device time, when the event has a device interval. -/
  device : Option (Nat × Nat) := none
  /-- Heartbeats. -/
  beats : Nat := 0
  /-- Heartbeats outside children. -/
  selfBeats : Nat := 0
  /-- Counter readings outside its children (`selfCounters`). -/
  counters : Counters := []
  /-- Counter readings over the whole event. -/
  totalCounters : Counters := []
  /-- FLOPs, `none` when they are not counted. -/
  flops : Option Nat := none
  deriving Repr

namespace Sample

/-- The sample as one call of a row. -/
def totals (s : Sample κ) : Totals where
  calls := 1
  selfNs := s.selfNs
  totalNs := s.totalNs
  deviceCalls := if s.device.isSome then 1 else 0
  deviceSelfNs := (s.device.map (·.1)).getD 0
  deviceTotalNs := (s.device.map (·.2)).getD 0
  beats := s.beats
  selfBeats := s.selfBeats
  counters c := s.counters.lookup c
  totalCounters c := s.totalCounters.lookup c

end Sample

/-- The counter readings of the children of every span, keyed by thread and parent index. -/
def childCounters (es : List (Event κ)) : Std.HashMap (UInt64 × Nat) Counters :=
  es.foldl (fun m c => match c.parent with
    | some p => m.insert (c.thread, p) (c.counters ++ m.getD (c.thread, p) [])
    | none => m) {}

/-- The readings `own` of an event outside those of its children, `inner`: each additive
counter less the sum of the children's readings of it, the others as read. A reading taken over
a span, such as the native work of a phase, includes the work of the spans inside it, so this is
the event's own share, as `Event.self` is of host time. A counter the event does not measure has
no self reading, whatever its children measure. -/
def selfCounters (own inner : Counters) : Counters :=
  own.map fun (c, v) =>
    if c.additive then (c, v - ((inner.filter (·.1 == c)).map (·.2)).sum) else (c, v)

/-- The sample of event `e`, with the device intervals `inner` and the counter readings
`innerCounters` of the children of every span. -/
def Sample.ofEvent (inner : Std.HashMap (UInt64 × Nat) (List Interval))
    (innerCounters : Std.HashMap (UInt64 × Nat) Counters) (e : Event κ) : Sample κ where
  key := e.key
  selfNs := e.self
  totalNs := e.host.length
  device := e.device.map fun d => (deviceSelf inner e, d.length)
  beats := e.beats
  selfBeats := e.selfBeats
  counters := selfCounters e.counters (innerCounters.getD (e.thread, e.index) [])
  totalCounters := e.counters
  flops := e.flops

/-- The samples of the events `es`. -/
def samples (es : List (Event κ)) : List (Sample κ) :=
  es.map (Sample.ofEvent (childDevices es) (childCounters es))

/-! ## Rows -/

section Runs

variable {α ρ : Type} [BEq ρ] [LawfulBEq ρ]

/-- Put `a` in front of the runs `acc`: into the first run when it has `a`'s key, else into a new
run. -/
def addRun (f : α → ρ) (a : α) : List (ρ × List α) → List (ρ × List α)
  | (k, xs) :: rest => if f a == k then (k, a :: xs) :: rest else (f a, [a]) :: (k, xs) :: rest
  | [] => [(f a, [a])]

/-- The maximal runs of consecutive elements of `l` with the same key `f`. -/
def runs (f : α → ρ) (l : List α) : List (ρ × List α) := l.foldr (addRun f) []

variable [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ]


omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] in
/-- The first run of a nonempty list has the key of its first element. -/
theorem fst_head_runs (f : α → ρ) (a : α) (l : List α) :
    ∃ xs rest, runs f (a :: l) = (f a, xs) :: rest := by
  show ∃ xs rest, addRun f a (runs f l) = _
  rcases hr : runs f l with _ | ⟨⟨k, ys⟩, rest⟩
  · exact ⟨[a], [], rfl⟩
  · by_cases e : f a = k
    · subst e; exact ⟨a :: ys, rest, by simp [addRun]⟩
    · exact ⟨[a], (k, ys) :: rest, by simp [addRun, e]⟩

omit [BEq ρ] [LawfulBEq ρ] [Std.TransOrd ρ] in
/-- In a lawful order, `x` is before `y` when it is not after it and not equal to it. -/
theorem compare_eq_lt {x y : ρ} (h : (compare x y).isLE) (hne : x ≠ y) : compare x y = .lt := by
  cases hc : compare x y
  · rfl
  · exact absurd (Std.LawfulEqOrd.eq_of_compare hc) hne
  · simp [hc] at h

/-- On a list sorted by key, the run keys are strictly increasing, each run is the elements with
its key, and the run keys are the keys of the list. -/
theorem runs_spec (f : α → ρ) {l : List α}
    (hl : l.Pairwise fun a b => (compare (f a) (f b)).isLE) :
    ((runs f l).map Prod.fst).Pairwise (fun j k => compare j k = .lt) ∧
      (∀ p ∈ runs f l, p.2 = l.filter (f · == p.1)) ∧
      (∀ k, k ∈ (runs f l).map Prod.fst ↔ ∃ a ∈ l, f a = k) := by
  induction l with
  | nil => simp [runs]
  | cons a l ih =>
    have ⟨ha, hl⟩ := List.pairwise_cons.1 hl
    have ⟨h₁, h₂, h₃⟩ := ih hl
    show ((addRun f a (runs f l)).map Prod.fst).Pairwise _ ∧
      (∀ p ∈ addRun f a (runs f l), _) ∧ ∀ k, k ∈ (addRun f a (runs f l)).map Prod.fst ↔ _
    rcases hr : runs f l with _ | ⟨⟨k, xs⟩, rest⟩
    · have : l = [] := by
        cases l with
        | nil => rfl
        | cons b l =>
          have := (h₃ (f b)).2 ⟨b, List.mem_cons_self, rfl⟩
          simp [hr] at this
      subst this
      refine ⟨by simp [addRun], by simp [addRun], fun k => ?_⟩
      constructor
      · intro hk; simp [addRun] at hk; exact ⟨a, List.mem_singleton_self a, hk.symm⟩
      · rintro ⟨b, hb, rfl⟩; simp at hb; subst hb; simp [addRun]
    · rw [hr] at h₁ h₂ h₃
      obtain ⟨b, l', rfl, hb⟩ : ∃ b l', l = b :: l' ∧ f b = k := by
        cases l with
        | nil => simp [runs] at hr
        | cons b l' =>
          obtain ⟨_, _, h⟩ := fst_head_runs f b l'
          rw [hr] at h
          exact ⟨b, l', rfl, (List.cons.inj h).1 |> congrArg Prod.fst |>.symm⟩
      have hk : ∀ p ∈ rest, p.1 ≠ k := fun p hp e => by
        have := (List.pairwise_cons.1 h₁).1 p.1 (List.mem_map.2 ⟨p, hp, rfl⟩)
        rw [e, Std.ReflOrd.compare_self] at this; cases this
      by_cases e : f a = k
      · subst e
        simp only [addRun, beq_self_eq_true, ↓reduceIte, List.map_cons]
        simp only [List.map_cons] at h₁ h₃
        refine ⟨h₁, ?_, fun k' => ?_⟩
        · intro p hp
          rcases List.mem_cons.1 hp with rfl | hp
          · have := h₂ _ List.mem_cons_self
            simp only at this
            show a :: xs = (a :: b :: l').filter (f · == f a)
            rw [List.filter_cons_of_pos (by simp), ← this]
          · have hne : (f a == p.1) = false := by
              simpa [beq_eq_false_iff_ne] using (hk p hp).symm
            rw [List.filter_cons, hne]
            exact h₂ p (List.mem_cons_of_mem _ hp)
        · rw [h₃ k']
          constructor
          · rintro ⟨c, hc, rfl⟩; exact ⟨c, List.mem_cons_of_mem _ hc, rfl⟩
          · rintro ⟨c, hc, rfl⟩
            rcases List.mem_cons.1 hc with rfl | hc
            · exact ⟨b, List.mem_cons_self, hb⟩
            · exact ⟨c, hc, rfl⟩
      · have hle : ∀ c ∈ b :: l', (compare (f b) (f c)).isLE := by
          intro c hc
          rcases List.mem_cons.1 hc with rfl | hc
          · simp [Std.ReflOrd.compare_self]
          · exact (List.pairwise_cons.1 hl).1 c hc
        have hno : ∀ c ∈ b :: l', f c ≠ f a := fun c hc hca => by
          have h1 := ha b List.mem_cons_self
          rw [← hca] at h1
          have := Std.LawfulEqOrd.eq_of_compare
            (Std.OrientedCmp.isLE_antisymm (cmp := compare) h1 (hle c hc))
          exact e (hca.symm.trans (this.trans hb))
        have hlt : ∀ k' ∈ (k :: rest.map Prod.fst), compare (f a) k' = .lt := by
          intro k' hk'
          have := (h₃ k').1 (by simpa using hk')
          obtain ⟨c, hc, rfl⟩ := this
          exact compare_eq_lt (ha c hc) (hno c hc).symm
        have hne : (f a == k) = false := by simpa [beq_eq_false_iff_ne] using e
        simp only [addRun, hne, Bool.false_eq_true, ↓reduceIte, List.map_cons]
        simp only [List.map_cons] at h₁ h₃
        refine ⟨List.pairwise_cons.2 ⟨hlt, h₁⟩, ?_, fun k' => ?_⟩
        · intro p hp
          rcases List.mem_cons.1 hp with rfl | hp
          · show [a] = (a :: b :: l').filter (f · == f a)
            rw [List.filter_cons_of_pos (by simp),
              List.filter_eq_nil_iff.2 fun c hc => by simpa using hno c hc]
          · have hm : p.1 ∈ k :: rest.map Prod.fst := by
              rcases List.mem_cons.1 hp with rfl | hp
              · exact List.mem_cons_self
              · exact List.mem_cons_of_mem _ (List.mem_map.2 ⟨p, hp, rfl⟩)
            have hne' : (f a == p.1) = false := by
              simp only [beq_eq_false_iff_ne]; intro h
              have := hlt p.1 hm; rw [← h, Std.ReflOrd.compare_self] at this; cases this
            rw [List.filter_cons, hne']
            exact h₂ p hp
        · rw [List.mem_cons, h₃ k']
          constructor
          · rintro (rfl | ⟨c, hc, rfl⟩)
            · exact ⟨a, List.mem_cons_self, rfl⟩
            · exact ⟨c, List.mem_cons_of_mem _ hc, rfl⟩
          · rintro ⟨c, hc, rfl⟩
            rcases List.mem_cons.1 hc with rfl | hc
            · exact Or.inl rfl
            · exact Or.inr ⟨c, hc, rfl⟩

end Runs

section Rows

variable {ρ : Type} [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ]

/-- One row of a summary: the samples of one group, added up. -/
structure Row (ρ : Type) where
  /-- The group. -/
  key : ρ
  /-- The totals of its samples. -/
  totals : Totals
  /-- Their FLOPs, `none` when one of them is not counted. -/
  flops : Option Nat
  /-- The shortest host time. -/
  min : Nat
  /-- The nearest-rank median host time. -/
  median : Nat
  /-- The nearest-rank 95th percentile host time. -/
  p95 : Nat
  /-- The longest host time. -/
  max : Nat
  /-- The mean host time, rounded down. -/
  mean : Nat

namespace Sample

/-- The totals of the samples `ss`. -/
def sum (ss : List (Sample κ)) : Totals := (ss.map totals).sum

/-- The host times of the samples `ss`, shortest first. -/
def durations (ss : List (Sample κ)) : List Nat :=
  (ss.map (·.totalNs)).mergeSort fun a b => decide (a ≤ b)

/-- The FLOPs of the samples `ss`, `none` when one of them is not counted. -/
def flopsOf (ss : List (Sample κ)) : Option Nat :=
  ss.foldr (fun s acc => s.flops.bind fun f => acc.map (f + ·)) (some 0)

/-- A sum of samples has one call per sample. -/
theorem calls_sum (ss : List (Sample κ)) : (sum ss).calls = ss.length := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    show 1 + (sum ss).calls = _
    rw [ih, List.length_cons]; omega

/-- The durations are sorted. -/
theorem pairwise_durations (ss : List (Sample κ)) : (durations ss).Pairwise (· ≤ ·) := by
  have := List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
    (fun a b c hab hbc => by simp at *; omega) (fun a b => by simp; omega) (ss.map (·.totalNs))
  exact this.imp fun h => by simpa using h

/-- There is one duration per sample. -/
theorem length_durations (ss : List (Sample κ)) : (durations ss).length = ss.length := by
  simp [durations, (List.mergeSort_perm _ _).length_eq]

/-- The durations do not depend on the order of the samples. -/
theorem durations_perm {ss ss' : List (Sample κ)} (h : ss.Perm ss') :
    durations ss = durations ss' :=
  List.Perm.eq_of_pairwise (fun _ _ _ _ h₁ h₂ => Nat.le_antisymm h₁ h₂) (pairwise_durations ss)
    (pairwise_durations ss')
    ((List.mergeSort_perm _ _).trans ((h.map _).trans (List.mergeSort_perm _ _).symm))

/-- The FLOPs do not depend on the order of the samples. -/
theorem flopsOf_perm {ss ss' : List (Sample κ)} (h : ss.Perm ss') : flopsOf ss = flopsOf ss' :=
  h.foldr_eq' (fun x _ y _ z => by
    cases x.flops <;> cases y.flops <;> cases z <;> simp <;> omega) _

/-- Samples of `n` FLOPs each cost their number times `n`. -/
theorem flopsOf_eq {ss : List (Sample κ)} {n : Nat} (h : ∀ s ∈ ss, s.flops = some n) :
    flopsOf ss = some (ss.length * n) := by
  induction ss with
  | nil => simp [flopsOf]
  | cons s ss ih =>
    have ih := ih fun t ht => h t (List.mem_cons_of_mem s ht)
    simp only [flopsOf, List.foldr_cons] at ih ⊢
    rw [ih, h s List.mem_cons_self]
    simp only [Option.bind, Option.map, List.length_cons, Nat.succ_mul]
    exact congrArg some (Nat.add_comm _ _)

end Sample

/-- The nearest-rank percentile `num / den` of the sorted list `ds`: the element at rank
`⌈num * n / den⌉`, counting from 1, or the first one at rank 0. -/
def percentile (ds : List Nat) (num den : Nat) : Nat :=
  ds.getD ((num * ds.length + den - 1) / den - 1) 0

/-- In a sorted list, a later element is at least an earlier one. -/
theorem getD_le_getD {ds : List Nat} (hs : ds.Pairwise (· ≤ ·)) {i j : Nat} (hij : i ≤ j)
    (hj : j < ds.length) : ds.getD i 0 ≤ ds.getD j 0 := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (Nat.lt_of_le_of_lt hij hj),
    List.getElem?_eq_getElem hj, Option.getD_some]
  rcases Nat.lt_or_eq_of_le hij with h | rfl
  · exact List.pairwise_iff_getElem.1 hs i j _ hj h
  · exact Nat.le_refl _

/-- The row of the samples `ss` in the group `k`. -/
def Row.of (k : ρ) (ss : List (Sample κ)) : Row ρ :=
  let ds := Sample.durations ss
  { key := k, totals := Sample.sum ss, flops := Sample.flopsOf ss, min := percentile ds 0 1
    median := percentile ds 1 2, p95 := percentile ds 95 100, max := percentile ds 1 1
    mean := (Sample.sum ss).totalNs / (Sample.sum ss).calls }

omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- The statistics of a row by name, in the order of its fields. -/
def Row.statistics : List (String × (Row ρ → Nat)) :=
  [("min_ns", Row.min), ("median_ns", Row.median), ("p95_ns", Row.p95), ("max_ns", Row.max),
    ("mean_ns", Row.mean)]

omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- The row of group `k` with totals `totals`, FLOPs `flops` and the values `ns` of
`Row.statistics`, in its order; the inverse of `Row.statistics` (`ofStatistics_statistics`). -/
def Row.ofStatistics (k : ρ) (totals : Totals) (flops : Option Nat) (ns : List Nat) :
    Option (Row ρ) :=
  match ns with
  | [min, median, p95, max, mean] => some { key := k, totals, flops, min, median, p95, max, mean }
  | _ => none

omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- The group, totals, FLOPs and statistics of a row give the row back. -/
theorem Row.ofStatistics_statistics (r : Row ρ) :
    Row.ofStatistics r.key r.totals r.flops (Row.statistics.map (·.2 r)) = some r :=
  rfl

/-- The row laws: a row has a call, its percentiles are in order and its mean is the floor of
its total time over its calls. -/
def Row.valid (r : Row ρ) : Bool :=
  0 < r.totals.calls && r.min ≤ r.median && r.median ≤ r.p95 && r.p95 ≤ r.max &&
    r.mean * r.totals.calls ≤ r.totals.totalNs &&
    r.totals.totalNs < (r.mean + 1) * r.totals.calls

omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- A row does not depend on the order of its samples. -/
theorem Row.of_perm (k : ρ) {ss ss' : List (Sample κ)} (h : ss.Perm ss') :
    Row.of k ss = Row.of k ss' := by
  have ht : Sample.sum ss = Sample.sum ss' := sum_perm (h.map _)
  simp only [Row.of, ht, Sample.durations_perm h, Sample.flopsOf_perm h]

omit [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- The row of a nonempty list of samples meets the row laws. -/
theorem Row.valid_of (k : ρ) {ss : List (Sample κ)} (h : ss ≠ []) : (Row.of k ss).valid := by
  have hn : 0 < ss.length := List.length_pos_iff.2 h
  have hs := Sample.pairwise_durations ss
  have hl := Sample.length_durations ss
  simp only [Row.valid, Row.of, percentile, Sample.calls_sum, hl, Bool.and_eq_true,
    decide_eq_true_eq]
  refine ⟨⟨⟨⟨⟨hn, ?_⟩, ?_⟩, ?_⟩, Nat.div_mul_le_self _ _⟩, ?_⟩
  · exact getD_le_getD hs (by omega) (by omega)
  · exact getD_le_getD hs (by omega) (by omega)
  · exact getD_le_getD hs (by omega) (by omega)
  · rw [Nat.mul_comm]; exact Nat.lt_mul_div_succ _ hn

/-- The samples `l` sorted by `g` of their keys. -/
def sortBy (g : κ → ρ) (l : List (Sample κ)) : List (Sample κ) :=
  l.mergeSort fun a b => (compare (g a.key) (g b.key)).isLE

/-- The rows of the samples `l` grouped by `g` of their keys, one per group, in the order of the
groups. -/
def rows (g : κ → ρ) (l : List (Sample κ)) : List (Row ρ) :=
  (runs (g ·.key) (sortBy g l)).map fun p => Row.of p.1 p.2

/-- The groups of the samples `l`, in order. -/
def groups (g : κ → ρ) (l : List (Sample κ)) : List ρ :=
  (runs (g ·.key) (sortBy g l)).map Prod.fst

variable {g : κ → ρ} {l : List (Sample κ)}

omit [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ] in
/-- `sortBy` sorts by group. -/
theorem pairwise_sortBy (g : κ → ρ) (l : List (Sample κ)) :
    (sortBy g l).Pairwise fun a b => (compare (g a.key) (g b.key)).isLE := by
  refine (List.pairwise_mergeSort (le := fun a b : Sample κ => (compare (g a.key) (g b.key)).isLE)
    (fun _ _ _ => Std.TransOrd.isLE_trans) (fun a b => ?_) l).imp id
  cases hc : compare (g a.key) (g b.key)
  · simp
  · simp
  · simp [Std.OrientedCmp.lt_of_gt (cmp := compare) hc]

/-- The groups are strictly increasing, and they are the groups of the samples. -/
theorem groups_spec (g : κ → ρ) (l : List (Sample κ)) :
    (groups g l).Pairwise (fun j k => compare j k = .lt) ∧
      ∀ k, k ∈ groups g l ↔ ∃ s ∈ l, g s.key = k := by
  obtain ⟨h₁, -, h₃⟩ := runs_spec (fun s : Sample κ => g s.key) (pairwise_sortBy g l)
  refine ⟨h₁, fun k => (h₃ k).trans ?_⟩
  simp [sortBy, (List.mergeSort_perm _ _).mem_iff]

/-- No group appears twice. -/
theorem nodup_groups (g : κ → ρ) (l : List (Sample κ)) : (groups g l).Nodup :=
  (groups_spec g l).1.imp fun {j k} h e => by
    rw [e, Std.ReflOrd.compare_self] at h; cases h

/-- The groups do not depend on the order of the samples. -/
theorem groups_perm (g : κ → ρ) {l l' : List (Sample κ)} (h : l.Perm l') :
    groups g l = groups g l' :=
  List.Perm.eq_of_pairwise (le := fun j k => compare j k = .lt)
    (fun j k _ _ h₁ h₂ => by
      rw [Std.OrientedCmp.eq_swap (cmp := compare), h₂] at h₁; cases h₁)
    (groups_spec g l).1 (groups_spec g l').1
    ((List.perm_ext_iff_of_nodup (nodup_groups g l) (nodup_groups g l')).2 fun k => by
      rw [(groups_spec g l).2, (groups_spec g l').2]; simp [h.mem_iff])

/-- The rows are the rows of each group's samples, in the order of the groups. -/
theorem rows_eq (g : κ → ρ) (l : List (Sample κ)) :
    rows g l = (groups g l).map fun k => Row.of k (l.filter (fun s => g s.key == k)) := by
  obtain ⟨-, h₂, -⟩ := runs_spec (fun s : Sample κ => g s.key) (pairwise_sortBy g l)
  simp only [rows, groups, List.map_map]
  refine List.map_congr_left fun p hp => ?_
  simp only [Function.comp, h₂ p hp]
  exact Row.of_perm _ ((List.mergeSort_perm _ _).filter _)

/-- A row is the row of one group's samples. -/
theorem mem_rows {r : Row ρ} :
    r ∈ rows g l ↔ ∃ k ∈ groups g l, r = Row.of k (l.filter (fun s => g s.key == k)) := by
  rw [rows_eq]; simp [eq_comm]

/-- The rows do not depend on the order of the samples. -/
theorem rows_perm (g : κ → ρ) {l l' : List (Sample κ)} (h : l.Perm l') :
    rows g l = rows g l' := by
  rw [rows_eq, rows_eq, groups_perm g h]
  exact List.map_congr_left fun k _ => Row.of_perm k (h.filter _)

/-- The keys of the rows are the groups. -/
theorem map_key_rows (g : κ → ρ) (l : List (Sample κ)) : (rows g l).map Row.key = groups g l := by
  rw [rows_eq, List.map_map]; exact List.map_id' _ ▸ rfl

/-- There is a row for a group exactly when a sample is in it. -/
theorem mem_rows_key {k : ρ} : (∃ r ∈ rows g l, r.key = k) ↔ ∃ s ∈ l, g s.key = k := by
  rw [← (groups_spec g l).2, ← map_key_rows]; simp

/-- No two rows have the same group. -/
theorem rows_keys_nodup (g : κ → ρ) (l : List (Sample κ)) : ((rows g l).map Row.key).Nodup := by
  rw [map_key_rows]; exact nodup_groups g l

/-- A row's totals are the sum of the totals of the samples in its group. -/
theorem rows_totals {r : Row ρ} (hr : r ∈ rows g l) :
    r.totals = ((l.filter (fun s => g s.key == r.key)).map Sample.totals).sum := by
  obtain ⟨k, -, rfl⟩ := mem_rows.1 hr; rfl

/-- Every additive column of the rows sums to the same column of the samples. -/
theorem sum_rows {β : Type} [Add β] [Zero β] [Std.Associative (α := β) (· + ·)]
    [Std.Commutative (α := β) (· + ·)] [Std.LawfulIdentity (· + ·) (0 : β)] (g : κ → ρ)
    (l : List (Sample κ)) (c : Totals → β) (h0 : c 0 = 0) (hc : ∀ a b, c (a + b) = c a + c b) :
    ((rows g l).map (c ·.totals)).sum = (l.map (c ·.totals)).sum := by
  rw [rows_eq, List.map_map]
  have := sum_filter_keys (g ·.key) (c ·.totals) (nodup_groups g l)
    (m := l) fun s hs => ((groups_spec g l).2 _).2 ⟨s, hs, rfl⟩
  rw [← this]
  congr 1
  refine List.map_congr_left fun k _ => ?_
  simp only [Function.comp, Row.of, Sample.sum]
  rw [map_sum c h0 hc, List.map_map]; rfl

/-- When every sample of a row costs `n` FLOPs, the row costs its calls times `n`. -/
theorem rows_flops {r : Row ρ} {n : Nat} (hr : r ∈ rows g l)
    (hc : ∀ s ∈ l, g s.key = r.key → s.flops = some n) : r.flops = some (r.totals.calls * n) := by
  obtain ⟨k, -, rfl⟩ := mem_rows.1 hr
  simp only [Row.of, Sample.calls_sum]
  exact Sample.flopsOf_eq fun s hs => by
    have ⟨hs, he⟩ := List.mem_filter.1 hs
    exact hc s hs (by simpa [Row.of] using he)

/-- Every row meets the row laws. -/
theorem Row.valid_of_mem_rows {r : Row ρ} (hr : r ∈ rows g l) : r.valid := by
  obtain ⟨k, hk, rfl⟩ := mem_rows.1 hr
  obtain ⟨s, hs, rfl⟩ := ((groups_spec g l).2 k).1 hk
  exact Row.valid_of _ (List.ne_nil_of_mem (List.mem_filter.2 ⟨hs, by simp⟩))

end Rows

/-! ## Shares -/

/-- Each of `xs` as its share of their sum in basis points, rounded so that the shares of every
prefix sum to the rounded share of the prefix; all are 0 when the sum is 0. -/
def shares (xs : List Nat) : List Nat := go xs.sum 0 xs
where
  /-- The shares of `l` when the values before it sum to `p` and all of them to `s`. -/
  go (s p : Nat) : List Nat → List Nat
    | [] => []
    | x :: rest => (10000 * (p + x) / s - 10000 * p / s) :: go s (p + x) rest

/-- `shares.go` gives one share per value. -/
theorem length_shares_go (s : Nat) : ∀ (p : Nat) (l : List Nat), (shares.go s p l).length = l.length
  | _, [] => rfl
  | p, _ :: rest => by simp [shares.go, length_shares_go s _ rest]

/-- There is one share per value. -/
theorem length_shares (xs : List Nat) : (shares xs).length = xs.length := length_shares_go _ _ _

/-- The shares of `shares.go` telescope. -/
theorem sum_shares_go (s : Nat) : ∀ (p : Nat) (l : List Nat),
    (shares.go s p l).sum = 10000 * (p + l.sum) / s - 10000 * p / s
  | p, [] => by simp [shares.go]
  | p, x :: rest => by
    simp only [shares.go, List.sum_cons, sum_shares_go s (p + x) rest]
    have h₁ : 10000 * p / s ≤ 10000 * (p + x) / s :=
      Nat.div_le_div_right (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))
    have h₂ : 10000 * (p + x) / s ≤ 10000 * (p + x + rest.sum) / s :=
      Nat.div_le_div_right (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))
    rw [← Nat.add_assoc]; omega

/-- The shares sum to exactly 10000 basis points when the values have a positive sum. -/
theorem sum_shares {xs : List Nat} (h : 0 < xs.sum) : (shares xs).sum = 10000 := by
  simp [shares, sum_shares_go, Nat.mul_div_cancel _ h]

/-- Each share of `shares.go` is the floor of the exact share, or one more. -/
theorem shares_go_floor (s : Nat) : ∀ (p : Nat) (l : List Nat), ∀ q ∈ l.zip (shares.go s p l),
    10000 * q.1 / s ≤ q.2 ∧ q.2 ≤ 10000 * q.1 / s + 1
  | _, [] => by simp [shares.go]
  | p, x :: rest => by
    intro q hq
    simp only [shares.go, List.zip_cons_cons, List.mem_cons] at hq
    rcases hq with rfl | hq
    · rcases Nat.eq_zero_or_pos s with rfl | hs
      · simp
      · simp only [Nat.mul_add, Nat.add_div hs]
        generalize 10000 * p / s = A; generalize 10000 * x / s = B
        split <;> omega
    · exact shares_go_floor s (p + x) rest q hq

/-- Each share is the floor of the exact share, or one more. -/
theorem shares_floor (xs : List Nat) : ∀ q ∈ xs.zip (shares xs),
    10000 * q.1 / xs.sum ≤ q.2 ∧ q.2 ≤ 10000 * q.1 / xs.sum + 1 :=
  shares_go_floor _ _ _

/-! ## Summaries -/

section Summaries

variable {ρ : Type} [Ord ρ] [Std.TransOrd ρ] [Std.LawfulEqOrd ρ] [BEq ρ] [LawfulBEq ρ]

/-- The rows of a capture in display order, their shares of self time and the totals of all
samples. -/
structure Summary (ρ : Type) where
  /-- The rows, largest self time first, then by group. -/
  rows : List (Row ρ)
  /-- Each row's share of the self time, in basis points. -/
  shares : List Nat
  /-- The totals of every sample. -/
  totals : Totals

/-- The display order of rows: larger self time first, then by group. -/
def Row.before (a b : Row ρ) : Bool :=
  b.totals.selfNs < a.totals.selfNs ||
    (a.totals.selfNs == b.totals.selfNs && (compare a.key b.key).isLE)

/-- The summary of the samples `l` grouped by `g` of their keys. -/
def summarize (g : κ → ρ) (l : List (Sample κ)) : Summary ρ :=
  let rs := (rows g l).mergeSort Row.before
  { rows := rs, shares := shares (rs.map (·.totals.selfNs)), totals := Sample.sum l }

/-- The first law a summary breaks, if any: the row laws; one row per group; every column of
`Totals.columns` and every additive counter of the rows sums to the totals; the shares are those
of the rows' self times. -/
def Summary.problem (s : Summary ρ) : Option String :=
  if let some i := s.rows.findIdx? (!·.valid) then
    some s!"$.rows[{i}]: calls, percentiles or mean break the row laws"
  else if !(s.rows.map Row.key).Pairwise (· != ·) then
    some "$.rows: two rows have the same group"
  else if let some (name, _) := Totals.columns.find? fun (_, c) =>
      (s.rows.map (c ·.totals)).sum != c s.totals then
    some s!"$.rows: the rows' {name} do not sum to the total"
  else if let some (what, c) := Totals.counterColumns.findSome? fun (what, col) =>
      (Counter.all.find? fun c => c.additive &&
        (s.rows.map (Totals.reading col c ·.totals)).sum != Totals.reading col c s.totals).map
        (what, ·) then
    some s!"$.rows: the rows' {what} {repr c} does not sum to the total"
  else if s.shares != Profiler.shares (s.rows.map (·.totals.selfNs)) then
    some "$.shares: not the shares of the rows' self times"
  else none

/-- `ok` when the summary meets every law of `Summary.problem`, else the first it breaks. -/
def Summary.check (s : Summary ρ) : Except String Unit :=
  match s.problem with
  | none => .ok ()
  | some message => .error message

/-- Every summary meets the laws its check tests. -/
theorem check_summarize (g : κ → ρ) (l : List (Sample κ)) : (summarize g l).check = .ok () := by
  have hp := List.mergeSort_perm (rows g l) Row.before
  have hsum : ∀ c : Totals → Nat, c 0 = 0 → (∀ a b, c (a + b) = c a + c b) →
      (((rows g l).mergeSort Row.before).map (c ·.totals)).sum = c (Sample.sum l) := by
    intro c h0 hc
    rw [List.Perm.sum_nat (hp.map _), sum_rows g l c h0 hc, Sample.sum, map_sum c h0 hc,
      List.map_map]; rfl
  have hint : ∀ p ∈ Totals.counterColumns, ∀ c : Counter, c.additive = true →
      (((rows g l).mergeSort Row.before).map (Totals.reading p.2 c ·.totals)).sum =
        Totals.reading p.2 c (Sample.sum l) := by
    intro p hcol c hc
    obtain ⟨h0, hadd⟩ := Totals.reading_add hcol hc
    rw [sum_perm (hp.map _), sum_rows g l _ h0 hadd, Sample.sum, map_sum _ h0 hadd,
      List.map_map]; rfl
  have hnodup : (((rows g l).mergeSort Row.before).map Row.key).Nodup :=
    (hp.map _).nodup_iff.2 (rows_keys_nodup g l)
  simp only [Summary.check, Summary.problem, summarize]
  rw [List.findIdx?_eq_none_iff.2 fun r hr => by
    simpa using Row.valid_of_mem_rows (hp.subset hr)]
  have hpw : ((rows g l).mergeSort Row.before |>.map Row.key).Pairwise (· != ·) :=
    hnodup.imp fun h => by simpa using h
  simp only [hpw, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [List.find?_eq_none.2 fun ⟨name, c⟩ hc => by
    simp [hsum c (Totals.columns_add hc).1 (Totals.columns_add hc).2]]
  rw [List.findSome?_eq_none_iff.2 fun p hcol => Option.map_eq_none_iff.2 <|
    List.find?_eq_none.2 fun c _ => by
      cases hc : c.additive
      · simp
      · simp [hint p hcol c hc]]
  simp

/-- The summary does not depend on the order of the samples. -/
theorem summarize_perm (g : κ → ρ) {l l' : List (Sample κ)} (h : l.Perm l') :
    summarize g l = summarize g l' := by
  simp only [summarize, rows_perm g h, Sample.sum, sum_perm (h.map Sample.totals)]

end Summaries

/-- `k` with only its tags for the dimensions `dims`: the group of its row when rows are grouped
by `dims`. -/
def Key.group (dims : List Dim) (k : Key) : Key := { k with tags := k.tags.project dims }

/-! ## Issues -/

/-- Something about a capture that its numbers alone do not show. -/
inductive Issue
  /-- `readings` host or heartbeat readings of a thread were behind the last and were clamped. -/
  | clamped (thread : UInt64) (readings : Nat)
  /-- `finishes` finishes on a thread found no open span. -/
  | unmatched (thread : UInt64) (finishes : Nat)
  /-- `spans` spans of a thread were past its event limit and not stored; their self time
  `selfNs` is in their parents' child time. -/
  | dropped (thread : UInt64) (spans selfNs : Nat)
  /-- The device interval of span `index` stops before it starts. -/
  | reversed (thread : UInt64) (index : Nat)
  /-- The device interval of span `index` starts before its host start, by more than the error of
  the clock alignment. -/
  | early (thread : UInt64) (index : Nat)
  /-- The device interval of span `index` is not inside its parent's. -/
  | escapes (thread : UInt64) (index : Nat)
  /-- `spans` spans of a thread were still open when its capture ended; they have no event. -/
  | unfinished (thread : UInt64) (spans : Nat)
  /-- A meter of span `index` failed with `message`; the span and its action's result stand. -/
  | meter (thread : UInt64) (index : Nat) (message : String)
  /-- `marks` device marks or native calls of a thread's spans were dropped or gave no time (a
  full pool, a failure of the runtime, or no reading), so those spans lack device time. Marks
  that are not taken inside a replay region or while a stream captures are not counted. -/
  | untimed (thread : UInt64) (marks : Nat)
  /-- `readings` device readings of a thread's marks were timed from their anchor alone, without
  the closing reference that corrects the drift of the device clock, so their error leaves that
  drift out. -/
  | uncorrected (thread : UInt64) (readings : Nat)
  deriving DecidableEq, Repr

/-- The clamped readings, unmatched finishes, dropped spans and open spans of the thread `t`. -/
def Thread.issues (t : Thread κ) : List Issue :=
  (if t.clamps = 0 then [] else [.clamped t.id t.clamps]) ++
    (if t.unmatched = 0 then [] else [.unmatched t.id t.unmatched]) ++
    (if t.next ≤ t.limit then [] else [.dropped t.id (t.next - t.limit) t.droppedSelf]) ++
    (if t.stack.isEmpty then [] else [.unfinished t.id t.stack.length])

/-- The device intervals of `es` that stop before they start, start more than `slack`
nanoseconds before their span's host start, or lie outside their parent's device interval. -/
def causality (slack : Nat) (es : List (Event κ)) : List Issue :=
  let devices : Std.HashMap (UInt64 × Nat) Interval := es.foldl (fun m e =>
    match e.device with
    | some d => m.insert (e.thread, e.index) d
    | none => m) {}
  es.flatMap fun e => match e.device with
    | none => []
    | some d =>
      (if d.stop < d.start then [.reversed e.thread e.index] else []) ++
        (if d.start + slack < e.host.start then [.early e.thread e.index] else []) ++
        match e.parent.bind fun p => devices[(e.thread, p)]? with
        | some q =>
          if d.start < q.start || q.stop < d.stop then [.escapes e.thread e.index] else []
        | none => []

end Profiler
end TorchLean

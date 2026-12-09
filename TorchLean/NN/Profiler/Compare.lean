/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Analysis

/-!
# Profiler Comparisons

Row-by-row comparison of two summaries, for regression checks: a baseline and a candidate are
compared on one `Metric`, and a candidate's increase counts as a regression only when it exceeds
a `Threshold`. Smaller values are better.

- `Metric.table` is the single table of columns a row can be compared on, by name: every column
  of `Totals.columns`, every statistic of `Row.statistics`, FLOPs, and every counter of
  `Counter.all`, both as a self reading and over whole events. `Metric.parse` accepts exactly the
  names in this table.
- `exceeds t c b` holds when `c` is above `b` by more than both limits of `t`: the absolute one,
  and the relative one in basis points of `|b|`. With a zero baseline the absolute limit alone
  decides. `classify` says whether `c` improves on `b`, stays within the threshold, or regresses.
  The laws: `exceeds_eq_false_of_le` and `lt_of_exceeds` (only an increase can exceed a
  threshold), `exceeds_mono` (a value that exceeds a threshold exceeds every smaller one),
  `classify_eq_improvement_iff` (an improvement exactly when `c` is smaller),
  `lt_of_classify_eq_regression` and `classify_ne_regression_of_le` (a regression is an increase),
  and `classify_self` (equal values are within every threshold).
- `Comparison.of` pairs the rows of the two summaries by group. `pair_perm`: every row of each
  summary is either paired or left over, exactly once. `key_eq_of_mem_pair`: paired rows have the
  same group. A pair in which one row lacks the metric (FLOPs that were not counted, a counter
  that was not measured) is listed as unmeasured and never compared as if it were 0. `of_self`: a
  summary compared with itself has no regression and no row left over, under every metric and
  threshold.
- `Options.parse` reads the arguments of `profile compare`; `TorchLean.Profiler.Export` reads the
  summary files and runs the comparison.

These theorems hold for every pair of summaries and every grouping type with a lawful order.
Whether a measured change is noise is a statistical question about the measurements, which no
theorem here addresses.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- How much a candidate may exceed its baseline before it is a regression: an absolute amount
in the metric's unit, and a relative amount in basis points (100 is one percent). A regression
exceeds both. -/
structure Threshold where
  /-- The allowed increase, in the metric's unit. -/
  absolute : Nat := 0
  /-- The allowed increase relative to the baseline, in basis points. -/
  relativeBps : Nat := 0
  deriving DecidableEq, Inhabited, Repr

/-- One threshold allows at most what another allows, in both limits. -/
instance : LE Threshold := ⟨fun t t' => t.absolute ≤ t'.absolute ∧ t.relativeBps ≤ t'.relativeBps⟩

/-- Whether the candidate `c` is above the baseline `b` by more than both limits of `t`. The
relative limit compares the increase with `|b|`; a zero baseline has no relative change, so the
absolute limit decides. -/
def exceeds (t : Threshold) (c b : Int) : Bool :=
  let up := (c - b).toNat
  decide (b < c) && decide (t.absolute < up) &&
    (b == 0 || decide (b.natAbs * t.relativeBps < up * 10000))

/-- How a candidate compares with its baseline. -/
inductive Status
  /-- Smaller than the baseline. -/
  | improvement
  /-- Not smaller, and not above it by more than the threshold. -/
  | within
  /-- Above it by more than the threshold. -/
  | regression
  deriving DecidableEq, Inhabited, Repr

/-- The status's name in comparison output. -/
def Status.name : Status → String
  | .improvement => "improvement"
  | .within => "within"
  | .regression => "regression"

/-- The status of the candidate `c` against the baseline `b` under `t`. -/
def classify (t : Threshold) (c b : Int) : Status :=
  if c < b then .improvement else if exceeds t c b then .regression else .within

section Laws

variable {t t' : Threshold} {c b : Int}

/-- A candidate at or below its baseline exceeds no threshold. -/
theorem exceeds_eq_false_of_le (h : c ≤ b) : exceeds t c b = false := by
  simp [exceeds, Int.not_lt.2 h]

/-- A candidate that exceeds a threshold is above its baseline. -/
theorem lt_of_exceeds (h : exceeds t c b = true) : b < c := by
  simp only [exceeds, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1

/-- A candidate that exceeds a threshold exceeds every smaller one. -/
theorem exceeds_mono (ht : t ≤ t') (h : exceeds t' c b = true) : exceeds t c b = true := by
  obtain ⟨ha, hr⟩ := ht
  simp only [exceeds, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at h ⊢
  exact ⟨⟨h.1.1, by omega⟩,
    h.2.imp id fun h' => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hr) h'⟩

/-- A candidate is an improvement exactly when it is below its baseline. -/
theorem classify_eq_improvement_iff : classify t c b = .improvement ↔ c < b := by
  unfold classify
  by_cases h : c < b
  · simp [h]
  · simp only [h, ↓reduceIte, iff_false]
    split <;> simp

/-- A regression is above its baseline. -/
theorem lt_of_classify_eq_regression (h : classify t c b = .regression) : b < c := by
  unfold classify at h
  split at h
  · cases h
  · split at h
    · exact lt_of_exceeds (by assumption)
    · cases h

/-- A candidate at or below its baseline is no regression. -/
theorem classify_ne_regression_of_le (h : c ≤ b) : classify t c b ≠ .regression :=
  fun hr => Int.not_lt.2 h (lt_of_classify_eq_regression hr)

/-- A candidate equal to its baseline is within every threshold. -/
theorem classify_self : classify t c c = .within := by
  simp [classify, exceeds_eq_false_of_le (Int.le_refl c)]

end Laws

/-- The name of the field of a counter's reading over whole events (`Totals.totalCounters`):
`total_` and its name. -/
def Counter.totalName (c : Counter) : String := "total_" ++ c.name

/-- A column of a summary's rows to compare, by its name in summaries and on the command
line. -/
structure Metric where
  /-- The column's name, one of the names of `Metric.table`. -/
  name : String
  deriving DecidableEq, Hashable, Inhabited, Repr

namespace Metric

variable {ρ : Type}

/-- Every column a row can be compared on, with its value in a row: the columns of
`Totals.columns`, the row statistics, FLOPs, and every counter as a self reading (its name) and
over whole events (`Counter.totalName`). FLOPs and counters have no value in a row that did not
count or measure them. -/
def table : List (String × (Row ρ → Option Int)) :=
  Totals.columns.map (fun e => (e.1, fun (r : Row ρ) => some (e.2 r.totals : Int))) ++
  Row.statistics.map (fun e => (e.1, fun (r : Row ρ) => some (e.2 r : Int))) ++
  [("flops", fun (r : Row ρ) => r.flops.map Int.ofNat)] ++
  Counter.all.map (fun c => (c.name, fun (r : Row ρ) => r.totals.counters c)) ++
  Counter.all.map fun c => (c.totalName, fun (r : Row ρ) => r.totals.totalCounters c)

/-- Every metric, in the order of `table`. -/
def all : List Metric := (table (ρ := Unit)).map fun e => ⟨e.1⟩

/-- The metric's value in the row `r`, if the row has one. -/
def value (m : Metric) (r : Row ρ) : Option Int := ((table (ρ := ρ)).lookup m.name).bind (· r)

/-- The metric named `s`. -/
def parse (s : String) : Except String Metric :=
  if all.contains ⟨s⟩ then .ok ⟨s⟩
  else .error s!"unknown metric `{s}`; expected one of {", ".intercalate (all.map (·.name))}"

/-- Host time outside children. -/
def selfNs : Metric := ⟨"self_ns"⟩

/-- Mean host time. -/
def meanNs : Metric := ⟨"mean_ns"⟩

/-- `selfNs` is a column of `table`, so it has a value in every row. -/
theorem selfNs_mem_all : selfNs ∈ all := by decide

/-- `meanNs` is a column of `table`, so it has a value in every row. -/
theorem meanNs_mem_all : meanNs ∈ all := by decide

end Metric

section Pairing

variable {ρ : Type} [Ord ρ]

/-- The rows of two lists, each sorted by group, paired by group, with the rows of the first and
of the second that have no partner. -/
def pair : List (Row ρ) → List (Row ρ) → List (Row ρ × Row ρ) × List (Row ρ) × List (Row ρ)
  | [], bs => ([], [], bs)
  | a :: as, [] => ([], a :: as, [])
  | a :: as, b :: bs =>
    match compare a.key b.key with
    | .lt => let r := pair as (b :: bs); (r.1, a :: r.2.1, r.2.2)
    | .gt => let r := pair (a :: as) bs; (r.1, r.2.1, b :: r.2.2)
    | .eq => let r := pair as bs; ((a, b) :: r.1, r.2.1, r.2.2)

/-- Every row of each list is paired or left over, exactly once. -/
theorem pair_perm (as bs : List (Row ρ)) :
    ((pair as bs).1.map Prod.fst ++ (pair as bs).2.1).Perm as ∧
      ((pair as bs).1.map Prod.snd ++ (pair as bs).2.2).Perm bs := by
  fun_induction pair as bs with
  | case1 => simp
  | case2 => simp
  | case3 a as b bs _ r ih =>
    exact ⟨List.perm_middle.trans (ih.1.cons a), ih.2⟩
  | case4 a as b bs _ r ih =>
    exact ⟨ih.1, List.perm_middle.trans (ih.2.cons b)⟩
  | case5 a as b bs _ r ih =>
    exact ⟨ih.1.cons a, ih.2.cons b⟩

/-- Paired rows have the same group. -/
theorem key_eq_of_mem_pair [Std.LawfulEqOrd ρ] {as bs : List (Row ρ)} {p : Row ρ × Row ρ}
    (h : p ∈ (pair as bs).1) : p.1.key = p.2.key := by
  fun_induction pair as bs with
  | case1 => simp at h
  | case2 => simp at h
  | case3 a as b bs _ r ih => exact ih h
  | case4 a as b bs _ r ih => exact ih h
  | case5 a as b bs he r ih =>
    simp only [List.mem_cons] at h
    rcases h with rfl | h
    · exact Std.LawfulEqOrd.eq_of_compare he
    · exact ih h

/-- A list paired with itself pairs every row with itself. -/
theorem pair_self [Std.ReflOrd ρ] (l : List (Row ρ)) :
    pair l l = (l.map fun r => (r, r), [], []) := by
  induction l with
  | nil => simp [pair]
  | cons a l ih => simp [pair, Std.ReflCmp.compare_self, ih]

end Pairing

/-- A group in both summaries, with the metric's value in each. -/
structure Change (ρ : Type) where
  /-- The group. -/
  key : ρ
  /-- The baseline's value. -/
  base : Int
  /-- The candidate's value. -/
  cand : Int
  /-- How the candidate compares with the baseline. -/
  status : Status
  deriving Repr

/-- The candidate's change relative to the baseline, in basis points rounded toward zero, or
`none` when the baseline is zero. -/
def Change.bps {ρ : Type} (c : Change ρ) : Option Int :=
  if c.base = 0 then none else some (((c.cand - c.base) * 10000).tdiv c.base.natAbs)

/-- The comparison of two summaries under one metric and one threshold. -/
structure Comparison (ρ : Type) where
  /-- The metric compared. -/
  metric : Metric
  /-- The threshold of a regression. -/
  threshold : Threshold
  /-- The groups in both summaries where both rows have the metric, in group order. -/
  changes : List (Change ρ)
  /-- The groups in both summaries where a row lacks the metric. -/
  unmeasured : List ρ
  /-- The rows of the baseline whose group the candidate lacks. -/
  missing : List (Row ρ)
  /-- The rows of the candidate whose group the baseline lacks. -/
  added : List (Row ρ)

namespace Comparison

variable {ρ : Type} [Ord ρ]

/-- Rows sorted by group. -/
def byKey (rs : List (Row ρ)) : List (Row ρ) := rs.mergeSort fun a b => (compare a.key b.key).isLE

/-- The change of one pair of rows, or `none` when a row lacks the metric. -/
def change (m : Metric) (t : Threshold) (p : Row ρ × Row ρ) : Option (Change ρ) :=
  match m.value p.1, m.value p.2 with
  | some b, some c => some { key := p.1.key, base := b, cand := c, status := classify t c b }
  | _, _ => none

/-- The comparison of the candidate `cand` with the baseline `base` under `m` and `t`. -/
def of (m : Metric) (t : Threshold) (base cand : Summary ρ) : Comparison ρ :=
  let (both, missing, added) := pair (byKey base.rows) (byKey cand.rows)
  { metric := m, threshold := t, changes := both.filterMap (change m t)
    unmeasured := (both.filter fun p => (change m t p).isNone).map (·.1.key)
    missing, added }

/-- The changes that are regressions. -/
def regressions (c : Comparison ρ) : List (Change ρ) := c.changes.filter (·.status == .regression)

/-- Whether the comparison fails: a regression, or with `failOnNew` a row the baseline lacks, or
with `failOnMissing` a row the candidate lacks. -/
def fails (c : Comparison ρ) (failOnNew failOnMissing : Bool) : Bool :=
  !c.regressions.isEmpty || (failOnNew && !c.added.isEmpty) ||
    (failOnMissing && !c.missing.isEmpty)

/-- A summary compared with itself has no regression and no row left over, under every metric and
threshold. -/
theorem of_self [Std.ReflOrd ρ] (m : Metric) (t : Threshold) (s : Summary ρ) :
    (of m t s s).regressions = [] ∧ (of m t s s).missing = [] ∧ (of m t s s).added = [] := by
  refine ⟨?_, by simp [of, pair_self], by simp [of, pair_self]⟩
  simp only [of, pair_self, regressions, List.filter_eq_nil_iff, List.mem_filterMap,
    List.mem_map]
  rintro c ⟨_, ⟨r, -, rfl⟩, hc⟩
  cases hv : m.value r <;> simp [change, hv] at hc
  subst hc
  simp [classify_self]

end Comparison

/-- What `profile compare` reads from its arguments. -/
structure Options where
  /-- The baseline's summary file. -/
  base : System.FilePath
  /-- The candidate's summary file. -/
  cand : System.FilePath
  /-- The metric compared. -/
  metric : Metric := .meanNs
  /-- The threshold of a regression. -/
  threshold : Threshold := {}
  /-- Where to write the comparison as JSON. -/
  json : Option System.FilePath := none
  /-- Fail when the candidate has a group the baseline lacks. -/
  failOnNew : Bool := false
  /-- Fail when the baseline has a group the candidate lacks. -/
  failOnMissing : Bool := false
  /-- Compare summaries that report dropped spans or other issues. -/
  allowIncomplete : Bool := false
  /-- Compare summaries of different builds. -/
  allowMixed : Bool := false
  deriving Repr

namespace Options

/-- The usage of `profile compare`. -/
def usage : String :=
  "usage: profile compare BASELINE CANDIDATE [options]\n\n" ++
  "Compares two profiler summaries row by row; smaller values are better.\n\n" ++
  "  --metric NAME        the column compared (default mean_ns)\n" ++
  "  --absolute N         the allowed increase in the metric's unit (default 0)\n" ++
  "  --relative-bps N     the allowed increase in basis points of the baseline (default 0)\n" ++
  "  --json PATH          write the comparison as JSON\n" ++
  "  --fail-on-new        fail when the candidate has a row the baseline lacks\n" ++
  "  --fail-on-missing    fail when the baseline has a row the candidate lacks\n" ++
  "  --allow-incomplete   compare summaries that report dropped spans or other issues\n" ++
  "  --allow-mixed        compare summaries of different Lean versions or platforms\n\n" ++
  "A row regresses when its increase exceeds both limits; with a zero baseline the absolute\n" ++
  "limit decides. Exit codes: 0 pass, 1 the comparison fails, 2 bad arguments or input."

/-- The number given to `flag`. -/
def number (flag v : String) : Except String Nat :=
  match v.toNat? with
  | some n => .ok n
  | none => .error s!"`{flag}` needs a natural number, not `{v}`"

/-- The options in `args`, and the paths among them, the last first. -/
def scan (o : Options) (paths : List String) : List String → Except String (Options × List String)
  | [] => .ok (o, paths)
  | "--metric" :: v :: rest => do scan { o with metric := ← Metric.parse v } paths rest
  | "--absolute" :: v :: rest => do
    scan { o with threshold.absolute := ← number "--absolute" v } paths rest
  | "--relative-bps" :: v :: rest => do
    scan { o with threshold.relativeBps := ← number "--relative-bps" v } paths rest
  | "--json" :: v :: rest => scan { o with json := some v } paths rest
  | "--fail-on-new" :: rest => scan { o with failOnNew := true } paths rest
  | "--fail-on-missing" :: rest => scan { o with failOnMissing := true } paths rest
  | "--allow-incomplete" :: rest => scan { o with allowIncomplete := true } paths rest
  | "--allow-mixed" :: rest => scan { o with allowMixed := true } paths rest
  | a :: rest =>
    if ["--metric", "--absolute", "--relative-bps", "--json"].contains a then
      .error s!"`{a}` needs a value"
    else if a.startsWith "-" then .error s!"unknown option `{a}`"
    else scan o (a :: paths) rest

/-- The options of `profile compare` from its arguments. -/
def parse (args : List String) : Except String Options := do
  match ← scan { base := "", cand := "" } [] args with
  | (o, [c, b]) => .ok { o with base := b, cand := c }
  | (_, paths) =>
    .error s!"expected two summary files, a baseline and a candidate, not {paths.length}"

end Options

end Profiler
end TorchLean

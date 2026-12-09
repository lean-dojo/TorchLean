/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Profiler Schedules

This module decides which training steps the profiler records and what it does with the open
capture between two steps. The schedule is torch.profiler's
`schedule(skip_first, wait, warmup, active, repeat)`, and the commands between steps follow its
transition table.

A `Schedule` skips `skipFirst` steps once and then runs cycles. Each cycle has `wait` skipped
steps, `warmup` steps whose spans are recorded and then discarded, and `active` recorded steps;
the capture is saved after the last active step. `repeatCount` cycles run, or cycles continue
indefinitely when it is 0. `actionAt n` is the `Action` of step `n`, counting from 0. The
theorems about schedules:

- `cycleLength_pos`: a cycle has at least one step. `actionAt_of_lt_skipFirst`: the first
  `skipFirst` steps are skipped. `actionAt_of_repeats_finished`: every step after the last cycle
  is skipped. `actionAt_add_cycleLength`: with no repeat count, the actions are periodic with the
  cycle length. `Action.records_of_saves`: a step that saves is recorded.
- `actionAt_cycle`: step `i` of cycle `k` has the action `phase i`. `countP_saves` and
  `countP_records`: every cycle that runs saves once and records `active` steps.

`transition a b` is the list of commands the profiler runs between a step with action `a` and a
step with action `b`, and `Action.exit a` the commands it runs when it stops during a step with
action `a`. `Driver` models the capture under these commands for an arbitrary action sequence
`f : Nat → Action`, not only for schedules. It tracks which steps the open capture holds and
which captures were saved, and it counts commands issued in the wrong state (a `begin` while a
capture is open, any other command while none is). `Driver.run f n` is the driver after `n`
steps. The theorems:

- `Driver.run_eq` gives the driver in closed form: no command is issued in the wrong state; a
  capture is open exactly while `f` instruments the step, and it holds the `held f n` steps
  before step `n`; and after each step `k` whose action saves, a capture holding steps
  `k - held f k` to `k` is saved. `Driver.length_saved_run` counts the saved captures (torch's
  `on_trace_ready` calls), and `Driver.finish_run` says that stopping leaves no capture open and
  saves the open capture when the current step is recorded.
- `held_eq`: under a schedule, `held` counts the recorded steps of the current cycle so far.
  Hence `saved_run`: every saved capture holds exactly the `active` steps that end at the step
  that saves it, and none of the warmup steps.

Everything here is pure. `Profiler.run` executes the same `transition` and `Action.exit` on real
captures, so these theorems are about the command table it uses; that the runtime carries out
each command correctly is tested, not proved.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- What the profiler does during one step. -/
inductive Action
  /-- Run the step without recording it. -/
  | skip
  /-- Record the step and drop what it recorded: the first steps of a run pay for caches, kernel
  compilation and allocations that later steps reuse. -/
  | warmup
  /-- Record the step and keep the capture open. -/
  | record
  /-- Record the step, then save the capture. -/
  | recordAndSave
  deriving DecidableEq, Inhabited, Repr

namespace Action

/-- Whether the step's spans stay in the saved capture. -/
def records : Action → Bool
  | record | recordAndSave => true
  | skip | warmup => false

/-- Whether the capture is saved after the step. -/
def saves : Action → Bool
  | recordAndSave => true
  | skip | warmup | record => false

/-- Whether spans are recorded during the step at all, kept or not. -/
def instruments : Action → Bool
  | skip => false
  | warmup | record | recordAndSave => true

/-- A step that saves is recorded. -/
theorem records_of_saves {a : Action} (h : a.saves = true) : a.records = true := by
  cases a <;> simp_all [saves, records]

/-- A recorded step is instrumented. -/
theorem instruments_of_records {a : Action} (h : a.records = true) : a.instruments = true := by
  cases a <;> simp_all [records, instruments]

/-- Whether the capture open during a step with action `a` stays open, with what it holds, into a
step with action `b`: from warmup to warmup, and from a recorded step that does not save to a
recorded step. -/
def keeps : Action → Action → Bool
  | warmup, warmup | record, record | record, recordAndSave => true
  | _, _ => false

/-- Into a recorded step, the capture stays open exactly after a recorded step that does not
save. -/
theorem keeps_of_records {a b : Action} (h : b.records = true) :
    a.keeps b = decide (a = .record) := by
  cases a <;> cases b <;> simp_all [keeps, records]

end Action

/-- A recording schedule: `skipFirst` skipped steps once, then cycles of `wait` skipped steps,
`warmup` warmup steps and `active` recorded steps, `repeatCount` times, or forever when it is 0.
torch.profiler's `schedule(skip_first, wait, warmup, active, repeat)` with `skip_first_wait=0`. -/
structure Schedule where
  /-- Steps skipped once, before the first cycle. -/
  skipFirst : Nat := 0
  /-- Skipped steps at the start of each cycle. -/
  wait : Nat := 0
  /-- Warmup steps in each cycle, after the skipped ones. -/
  warmup : Nat := 1
  /-- Recorded steps at the end of each cycle. -/
  active : Nat
  /-- The number of cycles, or 0 for no limit. -/
  repeatCount : Nat := 0
  /-- A cycle records a step. -/
  active_pos : 0 < active := by decide
  deriving Repr

namespace Schedule

variable (s : Schedule)

/-- The steps of one cycle. -/
def cycleLength : Nat := s.wait + s.warmup + s.active

/-- The action of step `p` of a cycle. -/
def phase (p : Nat) : Action :=
  if p < s.wait then .skip
  else if p < s.wait + s.warmup then .warmup
  else if p + 1 = s.cycleLength then .recordAndSave
  else .record

/-- The action of step `n`, counting from 0. -/
def actionAt (n : Nat) : Action :=
  if n < s.skipFirst then .skip
  else if 0 < s.repeatCount ∧ s.repeatCount ≤ (n - s.skipFirst) / s.cycleLength then .skip
  else s.phase ((n - s.skipFirst) % s.cycleLength)

variable {s}

/-- A cycle has a step. -/
theorem cycleLength_pos (s : Schedule) : 0 < s.cycleLength := by
  have := s.active_pos
  unfold cycleLength
  omega

/-- The first `skipFirst` steps are skipped. -/
theorem actionAt_of_lt_skipFirst {n : Nat} (h : n < s.skipFirst) : s.actionAt n = .skip := by
  simp [actionAt, h]

/-- With a repeat count, every step after the last cycle is skipped. -/
theorem actionAt_of_repeats_finished {n : Nat} (h : 0 < s.repeatCount)
    (hn : s.skipFirst + s.repeatCount * s.cycleLength ≤ n) : s.actionAt n = .skip := by
  have hl := s.cycleLength_pos
  have h1 : ¬n < s.skipFirst := by omega
  have h2 : s.repeatCount ≤ (n - s.skipFirst) / s.cycleLength :=
    (Nat.le_div_iff_mul_le hl).2 (by omega)
  simp [actionAt, h1, h, h2]

/-- With no repeat count, the actions after the first skipped steps repeat every cycle. -/
theorem actionAt_add_cycleLength {n : Nat} (h : s.repeatCount = 0) (hn : s.skipFirst ≤ n) :
    s.actionAt (n + s.cycleLength) = s.actionAt n := by
  have h1 : ¬n + s.cycleLength < s.skipFirst := by omega
  have h2 : ¬n < s.skipFirst := by omega
  have h3 : n + s.cycleLength - s.skipFirst = n - s.skipFirst + s.cycleLength := by omega
  simp [actionAt, h, h1, h2, h3]

/-- Step `i` of cycle `k` has the action `phase i`, for every cycle that runs. -/
theorem actionAt_cycle {k i : Nat} (hk : s.repeatCount = 0 ∨ k < s.repeatCount)
    (hi : i < s.cycleLength) :
    s.actionAt (s.skipFirst + k * s.cycleLength + i) = s.phase i := by
  have hl := s.cycleLength_pos
  have hd := (Nat.div_mod_unique (a := k * s.cycleLength + i) (d := k) (c := i) hl).2
    ⟨by rw [Nat.mul_comm, Nat.add_comm], hi⟩
  have h1 : ¬s.skipFirst + k * s.cycleLength + i < s.skipFirst := by omega
  have h2 : s.skipFirst + k * s.cycleLength + i - s.skipFirst = k * s.cycleLength + i := by omega
  have h3 : ¬(0 < s.repeatCount ∧ s.repeatCount ≤ k) := by omega
  simp only [actionAt, h1, h2, hd.1, hd.2, h3, ↓reduceIte]

/-- Step `p` of a cycle saves exactly when it is the last. -/
theorem phase_saves {p : Nat} : (s.phase p).saves = decide (p + 1 = s.cycleLength) := by
  have := s.active_pos
  unfold phase cycleLength
  by_cases h1 : p < s.wait
  · simp [h1, Action.saves]; omega
  by_cases h2 : p < s.wait + s.warmup
  · simp [h1, h2, Action.saves]; omega
  by_cases h3 : p + 1 = s.wait + s.warmup + s.active <;> simp [h1, h2, h3, Action.saves]

/-- Step `p` of a cycle is recorded exactly when it comes after the cycle's warmup steps. -/
theorem phase_records {p : Nat} :
    (s.phase p).records = decide (s.wait + s.warmup ≤ p) := by
  unfold phase cycleLength
  by_cases h1 : p < s.wait
  · simp [h1, Action.records]; omega
  by_cases h2 : p < s.wait + s.warmup
  · simp [h1, h2, Action.records]
  by_cases h3 : p + 1 = s.wait + s.warmup + s.active <;>
    simp [h1, h2, h3, Action.records] <;> omega

/-- Of the first `n` numbers, `n - c` are at least `c`. -/
theorem countP_range_le (c n : Nat) :
    (List.range n).countP (fun i => decide (c ≤ i)) = n - c := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.countP_append, ih]
    by_cases h : c ≤ n <;> simp [h] <;> omega

/-- Every cycle that runs saves once. -/
theorem countP_saves {k : Nat} (hk : s.repeatCount = 0 ∨ k < s.repeatCount) :
    (List.range s.cycleLength).countP
      (fun i => (s.actionAt (s.skipFirst + k * s.cycleLength + i)).saves) = 1 := by
  rw [List.countP_congr fun i hi => by
    rw [actionAt_cycle hk (List.mem_range.1 hi), phase_saves]]
  obtain ⟨m, hm⟩ : ∃ m, s.cycleLength = m + 1 :=
    ⟨_, (Nat.succ_pred_eq_of_pos s.cycleLength_pos).symm⟩
  rw [hm, List.range_succ, List.countP_append,
    List.countP_eq_zero.2 fun i hi => by simp at hi ⊢; omega]
  simp

/-- Every cycle that runs records `active` steps. -/
theorem countP_records {k : Nat} (hk : s.repeatCount = 0 ∨ k < s.repeatCount) :
    (List.range s.cycleLength).countP
      (fun i => (s.actionAt (s.skipFirst + k * s.cycleLength + i)).records) = s.active := by
  rw [List.countP_congr fun i hi => by
    rw [actionAt_cycle hk (List.mem_range.1 hi), phase_records],
    countP_range_le]
  unfold cycleLength
  omega

/-- A step that spans are recorded in is a step of a cycle that runs, with the action of its
place in the cycle. -/
theorem actionAt_of_instruments {n : Nat} (h : (s.actionAt n).instruments = true) :
    s.skipFirst ≤ n ∧ ¬(0 < s.repeatCount ∧ s.repeatCount ≤ (n - s.skipFirst) / s.cycleLength) ∧
      s.actionAt n = s.phase ((n - s.skipFirst) % s.cycleLength) := by
  unfold actionAt at *
  split at h
  · simp [Action.instruments] at h
  · split at h
    · simp [Action.instruments] at h
    · rename_i h1 h2
      refine ⟨by omega, h2, ?_⟩
      simp only [h1, h2, ↓reduceIte]

/-- The action of a step past the first skipped ones, from its cycle `q` and its place `r`. -/
theorem actionAt_eq {n q r : Nat} (hs : s.skipFirst ≤ n)
    (hq : (n - s.skipFirst) / s.cycleLength = q) (hr : (n - s.skipFirst) % s.cycleLength = r) :
    s.actionAt n = if 0 < s.repeatCount ∧ s.repeatCount ≤ q then .skip else s.phase r := by
  have : ¬n < s.skipFirst := by omega
  simp only [actionAt, this, hq, hr, ↓reduceIte]

/-- A place before the recorded steps, or the last, is not a recorded step that does not
save. -/
theorem phase_ne_record {r : Nat} (h : r < s.wait + s.warmup ∨ r + 1 = s.cycleLength) :
    s.phase r ≠ .record := by
  unfold phase
  by_cases h1 : r < s.wait
  · simp [h1]
  by_cases h2 : r < s.wait + s.warmup
  · simp [h1, h2]
  have h3 : r + 1 = s.cycleLength := by omega
  simp [h1, h2, h3]

/-- A recorded place before the last is a recorded step that does not save. -/
theorem phase_eq_record {r : Nat} (h1 : s.wait + s.warmup ≤ r) (h2 : r + 1 < s.cycleLength) :
    s.phase r = .record := by
  have h3 : ¬r < s.wait := by omega
  have h4 : ¬r < s.wait + s.warmup := by omega
  have h5 : r + 1 ≠ s.cycleLength := by omega
  simp [phase, h3, h4, h5]

end Schedule

/-- What the profiler does to its capture between two steps. -/
inductive Command
  /-- Open a capture. -/
  | begin
  /-- Drop what the open capture holds and keep it open. -/
  | discard
  /-- Close the capture and hand it on: written out and passed to `onCapture`. -/
  | save
  /-- Close the capture and drop it. -/
  | stop
  deriving DecidableEq, Inhabited, Repr

/-- The commands between a step with action `a` and the next, with action `b`. This is
torch.profiler's transition table, with `prepare_trace` as `begin`, `start_trace` after a
warmup as `discard`, `stop_trace` followed by `on_trace_ready` as `save` and `stop_trace` alone
as `stop`. It differs where torch's schedules never go: after a recorded step that does not save,
torch stops before a warmup step and does not prepare it; this table begins a new capture. -/
def transition : Action → Action → List Command
  | .skip, b => if b.instruments then [.begin] else []
  | .warmup, .skip => [.stop]
  | .warmup, .warmup => []
  | .warmup, .record | .warmup, .recordAndSave => [.discard]
  | .record, .skip => [.stop]
  | .record, .warmup => [.stop, .begin]
  | .record, .record | .record, .recordAndSave => []
  | .recordAndSave, b => .save :: if b.instruments then [.begin] else []

/-- The commands when the profiler stops during a step with action `a`: a capture with recorded
steps is saved, as torch does on exit, and a warmup capture is dropped. -/
def Action.exit : Action → List Command
  | .skip => []
  | .warmup => [.stop]
  | .record | .recordAndSave => [.save]

/-- How many steps before step `n` the capture open during step `n` holds, under the actions
`f`: the steps since the capture began or was last emptied. -/
def held (f : Nat → Action) : Nat → Nat
  | 0 => 0
  | n + 1 => if (f n).keeps (f (n + 1)) then held f n + 1 else 0

/-- The capture holds steps that ran. -/
theorem held_le (f : Nat → Action) (n : Nat) : held f n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => unfold held; split <;> omega

/-- A model of the profiler's capture under the commands of `transition`. -/
structure Driver where
  /-- The step that runs next. -/
  step : Nat := 0
  /-- The steps the open capture holds, or `none` when no capture is open. -/
  capture : Option (List Nat) := none
  /-- The steps each saved capture holds, oldest first. -/
  saved : List (List Nat) := []
  /-- The commands that found the capture in the wrong state. -/
  faults : Nat := 0
  deriving DecidableEq, Inhabited, Repr

namespace Driver

/-- Run one command: `begin` needs no capture open, the others need one. -/
def exec (d : Driver) : Command → Driver
  | .begin => if d.capture.isNone then { d with capture := some [] }
    else { d with faults := d.faults + 1 }
  | .discard => if d.capture.isSome then { d with capture := some [] }
    else { d with faults := d.faults + 1 }
  | .save => match d.capture with
    | some l => { d with capture := none, saved := d.saved ++ [l] }
    | none => { d with faults := d.faults + 1 }
  | .stop => if d.capture.isSome then { d with capture := none }
    else { d with faults := d.faults + 1 }

variable (f : Nat → Action)

/-- The driver before step 0. -/
def start : Driver := (transition .skip (f 0)).foldl exec {}

/-- The driver after its next step ran: the step joins the open capture, then the commands
between it and the following step run. -/
def advance (d : Driver) : Driver :=
  (transition (f d.step) (f (d.step + 1))).foldl exec
    { d with step := d.step + 1, capture := d.capture.map (· ++ [d.step]) }

/-- The driver after `n` steps. -/
def run : Nat → Driver
  | 0 => start f
  | n + 1 => advance f (run n)

/-- The driver when the profiler stops before its next step. -/
def finish (d : Driver) : Driver := (f d.step).exit.foldl exec d

/-- The steps of the capture open during step `n`. -/
abbrev holding (n : Nat) : List Nat := List.range' (n - held f n) (held f n)

/-- The driver after `n` steps: no command failed, a capture is open exactly when step `n` is
instrumented and holds the `held f n` steps before it, and each step `k` whose action saves
saved the steps from `k - held f k` to `k`. -/
theorem run_eq (n : Nat) : run f n =
    { step := n
      capture := if (f n).instruments then some (holding f n) else none
      saved := ((List.range n).filter (f · |>.saves)).map fun k => holding f k ++ [k]
      faults := 0 } := by
  induction n with
  | zero =>
    simp only [run, start, held, holding]
    cases h : f 0 <;> simp [transition, exec, Action.instruments]
  | succ n ih =>
    have hle := held_le f n
    have hc : List.range' (n - held f n) (held f n) ++ [n] =
        List.range' (n - held f n) (held f n + 1) := by
      rw [List.range'_1_concat, show n - held f n + held f n = n by omega]
    simp only [run, ih, advance, holding, held, List.range_succ, List.filter_append,
      List.map_append]
    cases hn : f n <;> cases hm : f (n + 1) <;>
      simp [transition, exec, Action.keeps, Action.instruments, Action.saves, hc, hn]

/-- The number of saved captures, torch's `on_trace_ready` calls: one for each step that saves. -/
theorem length_saved_run (n : Nat) :
    (run f n).saved.length = (List.range n).countP fun k => (f k).saves := by
  rw [run_eq, List.length_map, List.countP_eq_length_filter]

/-- When the profiler stops before step `n`, no capture stays open, no command fails, and an
open capture with recorded steps is saved. -/
theorem finish_run (n : Nat) : finish f (run f n) =
    { run f n with
      capture := none
      saved := (run f n).saved ++ if (f n).records then [holding f n] else [] } := by
  rw [run_eq]
  cases hn : f n <;> simp [finish, exec, Action.exit, Action.instruments, Action.records, hn]

end Driver

namespace Schedule

variable {s : Schedule}

/-- Under a schedule, the capture open during a recorded step holds the recorded steps of its
cycle before it. -/
theorem held_eq {n : Nat} (h : (s.actionAt n).records = true) :
    held s.actionAt n = (n - s.skipFirst) % s.cycleLength - (s.wait + s.warmup) := by
  have hl := s.cycleLength_pos
  induction n with
  | zero =>
    obtain ⟨h0, -, -⟩ := actionAt_of_instruments (Action.instruments_of_records h)
    have : s.skipFirst = 0 := by omega
    simp [held, this]
  | succ n ih =>
    obtain ⟨-, hr, he⟩ := actionAt_of_instruments (Action.instruments_of_records h)
    have hp := phase_records (s := s) (p := (n + 1 - s.skipFirst) % s.cycleLength)
    rw [← he, h, eq_comm, decide_eq_true_iff] at hp
    rw [held, Action.keeps_of_records h]
    by_cases hs : n < s.skipFirst
    · have : n + 1 - s.skipFirst = 0 := by omega
      simp [actionAt_of_lt_skipFirst hs, this]
    have hs' : s.skipFirst ≤ n := by omega
    -- Step `n` is place `r` of cycle `q`, and step `n + 1` follows it.
    obtain ⟨q, r, hrl, hq, hrr⟩ : ∃ q r, r < s.cycleLength ∧
        (n - s.skipFirst) / s.cycleLength = q ∧ (n - s.skipFirst) % s.cycleLength = r :=
      ⟨_, _, Nat.mod_lt _ hl, rfl, rfl⟩
    have ho : n + 1 - s.skipFirst = r + 1 + s.cycleLength * q := by
      have := Nat.mod_add_div (n - s.skipFirst) s.cycleLength
      rw [hq, hrr] at this
      omega
    by_cases hlast : r + 1 < s.cycleLength
    · obtain ⟨hq', hr'⟩ := (Nat.div_mod_unique hl).2 ⟨ho.symm, hlast⟩
      rw [hr'] at hp ⊢
      rw [hq'] at hr
      by_cases hw : s.wait + s.warmup ≤ r
      · have hrec : s.actionAt n = .record := by
          rw [actionAt_eq hs' hq hrr]
          simp only [hr, ↓reduceIte]
          exact phase_eq_record hw hlast
        have := ih (by rw [hrec]; rfl)
        rw [hrr] at this
        simp only [hrec, this, decide_true, ↓reduceIte]
        omega
      · have : s.actionAt n ≠ .record := by
          rw [actionAt_eq hs' hq hrr]
          split
          · simp
          · exact phase_ne_record (.inl (by omega))
        simp only [this, decide_false, Bool.false_eq_true, ↓reduceIte]
        omega
    · have hmod : (n + 1 - s.skipFirst) % s.cycleLength = 0 := by
        rw [ho, show r + 1 = s.cycleLength by omega]
        simp
      rw [hmod]
      have : s.actionAt n ≠ .record := by
        rw [actionAt_eq hs' hq hrr]
        split
        · simp
        · exact phase_ne_record (.inr (by omega))
      simp [this]

/-- Under a schedule, the captures saved in the first `n` steps: after each step `k` that saves,
the `active` steps that end at `k`, which are the recorded steps of its cycle. -/
theorem saved_run (s : Schedule) (n : Nat) :
    (Driver.run s.actionAt n).saved = ((List.range n).filter (s.actionAt · |>.saves)).map
      fun k => List.range' (k + 1 - s.active) s.active := by
  rw [Driver.run_eq]
  refine List.map_congr_left fun k hk => ?_
  have hs := (List.mem_filter.1 hk).2
  have hr := Action.records_of_saves hs
  obtain ⟨-, -, he⟩ := actionAt_of_instruments (Action.instruments_of_records hr)
  have hp := phase_saves (s := s) (p := (k - s.skipFirst) % s.cycleLength)
  rw [← he, hs, eq_comm, decide_eq_true_iff] at hp
  have hh := held_eq hr
  have hle := held_le s.actionAt k
  have ha := s.active_pos
  simp only [Driver.holding]
  rw [hh] at hle ⊢
  generalize (k - s.skipFirst) % s.cycleLength = p at hp hle ⊢
  unfold cycleLength at hp
  generalize hx : p - (s.wait + s.warmup) = x at hle ⊢
  have : List.range' (k - x) x ++ [k] = List.range' (k - x) (x + 1) := by
    rw [List.range'_1_concat, show k - x + x = k by omega]
  rw [this]
  congr 1 <;> omega

end Schedule

end Profiler
end TorchLean

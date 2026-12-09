/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Profiler.Train
public import TorchLeanTest.Profiler.Trainer

/-!
# Profiler checks on CUDA

Checks of the profiler's device time (`Profiler.DeviceTiming`) on the quickstart MLP trained on
CUDA in batch steps of the 25 samples of `profile_train`, under `Profiler.run`.

- Under every timing (host clocks, marks per phase, per operator and per native call, and a
  synchronization), the parameters after three steps have the bits of an unprofiled run, the
  capture has no issue, and no mark is left outstanding (`NativeCounter.liveMarks`).
- Under marks, every step and phase span has a device interval and every operator and backward
  span has one exactly when the granularity asks for it: under `.op` all of them, under `.native`
  those that timed native calls, which some operator span did. The device interval of every span
  lies inside that of every enclosing span with one, no device interval starts before its span's
  host start by more than the capture's largest reading error (`deviceErrorNs`, which the capture
  reports), and the native device time of a span (`nativeNs`) is at most its device interval.
  The step spans count native calls and launches, and uploads in the first step. Under host
  clocks and under a synchronization no span has a device interval.
- Replays (`replay := true`): with marks per operator, the parameters, the graph launches and the
  replay misses of four steps equal those of an unprofiled run; the first step is labelled
  `recording` and the last `replayed`; the spans inside the replay region (`replay=inside`) have
  no device interval and each region span has one.
- The CPU and CUDA trainings of two steps record the same operator and backward spans, the same
  number of times, with the same port shapes.
- A long capture (`checkLong`): 200 steps under marks per operator with `flushAt` 64 have no
  issue, a device interval on every step and phase, the early resolutions in `profiler` spans
  named `flush`, one `anchor` span, no mark left outstanding, and late steps that take at most
  150% of the time of early ones.
- A long capture per native call (`checkNative`): enough steps that more native calls are timed
  than LibTorch's `2 ^ 16` native-call records hold, under the default `flushAt`, have no issue
  (so no call was dropped), the early takes in `profiler` spans named `calls`, one `anchor` span,
  and no mark left outstanding.

These cover this model and these runs on the device that runs them. On AMD they run through
`gpu_checks CUDA.Profiler.run` on a ROCm build.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Profiler

open TorchLean TorchLean.Profiler TorchLeanExamples
open TorchLeanTest.Harness (expect)
open TorchLeanTest.Profiler.Trainer (byIndex ancestors)

/-- The quickstart MLP with Adam, on CUDA (replayed as CUDA graphs when `replay` holds) or on the
CPU. -/
def trainer (cuda : Bool := true) (replay : Bool := false) : TorchLean.Trainer [2] [1] :=
  if cuda then
    Trainer.create Quickstart.MLP.model
      { objective := .mse, optimizer := optim.adam { lr := 0.03 }, backend := .maintained .cuda
        seed := 3, deterministic := true, replay }
  else
    Trainer.create Quickstart.MLP.model
      { objective := .mse, optimizer := optim.adam { lr := 0.03 }, seed := 3 }

/-- Train `steps` batch steps of the 25 samples of `profile_train` on a new session of `t`, under
`Profiler.run config` when `config?` is given: the parameter bits after them, the graph launches
and replay misses of the process over them, and the saved reports. -/
def train (t : TorchLean.Trainer [2] [1]) (steps : Nat) (config? : Option Config) :
    IO (Array UInt64 × Nat × Nat × Array Report) := do
  let session ← t.open
  let launches ← LibTorch.Replay.launches
  let misses ← LibTorch.Replay.misses
  let body : IO Unit := do
    for _ in [0:steps] do
      session.step TorchLeanExamples.Profiler.Train.samples (batch := true)
      TorchLean.Profiler.step
  let reports ← match config? with
    | some config => pure (← TorchLean.Profiler.run config body).2
    | none => do body; pure #[]
  return ((← session.state).bits, (← LibTorch.Replay.launches) - launches,
    (← LibTorch.Replay.misses) - misses, reports)

/-- The one report of `reports`. -/
def single (reports : Array Report) : IO Report := do
  let [r] := reports.toList | throw <| IO.userError s!"expected one capture, got {reports.size}"
  pure r

/-- The sum of counter `c` over the events `es`. -/
def total (c : Counter) (es : List (Event Key)) : Int :=
  (es.map fun e => (e.counters.lookup c).getD 0).sum

/-- The failures of the device time of the report `r` of a CUDA training without replays,
recorded under `timing`. -/
def deviceFailures (r : Report) (timing : DeviceTiming) : List String := Id.run do
  let m := byIndex r
  let es := r.events.toList
  let mut bad := []
  unless r.issues.isEmpty do bad := s!"issues {r.issues.map (·.message)}" :: bad
  let steps := es.filter (·.key.kind == .step)
  let phases := es.filter fun e => e.key.kind == .step || e.key.kind == .phase
  let work := es.filter fun e => e.key.kind == .op || e.key.kind == .backward
  if steps.isEmpty || work.isEmpty then bad := "no step or operator span" :: bad
  if timing.phases then
    unless phases.all (·.device.isSome) do bad := "a step or phase without device time" :: bad
    unless ((r.process.lookup .deviceErrorNs).any (0 < ·)) do bad := "no reading error" :: bad
  else
    unless es.all (·.device.isNone) do bad := "device time without marks" :: bad
  if timing.ops then
    unless work.all (·.device.isSome) do bad := "an operator without device time" :: bad
  else if timing.native then
    unless work.all fun e => e.device.isSome == (e.counters.lookup .nativeCalls).isSome do
      bad := "an operator's device time without its native calls" :: bad
    unless total .nativeCalls work > 0 do bad := "no native call timed" :: bad
  else
    unless work.all (·.device.isNone) do bad := "operator device time without marks" :: bad
  for e in es do
    let some d := e.device | continue
    for a in ancestors m e do
      let some outer := a.device | continue
      unless outer.start ≤ d.start && d.stop ≤ outer.stop do
        bad := s!"span {e.index} ({e.key.name}) leaves span {a.index} ({a.key.name})" :: bad
    if let some n := e.counters.lookup .nativeNs then
      unless n ≤ d.length do bad := s!"native time of span {e.index} beyond its interval" :: bad
  -- The step spans' counts of native work, from `Profiler.nativeMeter`.
  unless total .nativeCalls steps > 0 && total .launches steps > 0 &&
      total .uploadBytes steps > 0 do
    bad := s!"step counters {repr (steps.map (·.counters))}" :: bad
  return bad

/-- With marks per operator, a replayed training keeps its bits, its graph launches and its
replay misses; its steps are labelled `recording` then `replayed`, the spans inside its regions
have no device interval and its regions have one. -/
def checkReplay : IO Unit := do
  let (bits, launches, misses, _) ← train (trainer (replay := true)) 4 none
  let live ← LibTorch.nativeCounter .liveMarks
  let (bits', launches', misses', reports) ←
    train (trainer (replay := true)) 4 (some { device := .events .op })
  expect "replayed parameters with and without profiling" (bits == bits')
  expect s!"graph launches {launches} and {launches'}, misses {misses} and {misses'}"
    (launches == launches' && misses == misses' && 0 < launches)
  expect "marks left after a replayed run" ((← LibTorch.nativeCounter .liveMarks) == live)
  let r ← single reports
  let es := r.events.toList
  let states := (es.filter (·.key.kind == .step)).map (·.key.tags.lookup .replay)
  expect s!"replay states {states}"
    (states.head? == some (some "recording") && states.getLast? == some (some "replayed"))
  let inside := es.filter (·.key.tags.lookup .replay == some "inside")
  let regions := es.filter (·.key.kind == .region)
  expect s!"{inside.length} spans inside {regions.length} regions"
    (!inside.isEmpty && inside.all (·.device.isNone) && !regions.isEmpty &&
      regions.all (·.device.isSome))
  expect s!"replayed run issues {r.issues.map (·.message)}" r.issues.isEmpty

/-- The CPU and CUDA trainings of two steps record the same operator and backward spans, as many
times each, with the same port shapes. -/
def checkKeys : IO Unit := do
  let keys (r : Report) : List String :=
    ((r.events.toList.filter fun e => e.key.kind == .op || e.key.kind == .backward).map fun e =>
      s!"{e.key.kind.name} {e.key.name} {(e.key.tags.lookup .shapes).getD ""}").mergeSort
  let cpu ← single (← train (trainer (cuda := false)) 2 (some {})).2.2.2
  let gpu ← single (← train trainer 2 (some {})).2.2.2
  expect s!"CPU and CUDA spans: {(keys cpu).length} and {(keys gpu).length}"
    (keys cpu == keys gpu && !(keys cpu).isEmpty)

/-- A long capture with early resolutions: 200 steps under marks per operator with `flushAt` 64,
so that the thread resolves its marks many times while the device clock drifts for seconds. It
has no issue (no `early` or `escapes` interval, no untimed or uncorrected mark), every step and
phase span has a device interval, the early resolutions are `profiler` spans named `flush`, the
anchor one `profiler` span named `anchor`, and no mark is left outstanding. The last fifty steps'
mean host time is at most 150% of that of steps 10 to 59, a bound that recording in time linear in
the marks meets and a recorder that copied its marks at every mark would exceed. -/
def checkLong : IO Unit := do
  let live ← LibTorch.nativeCounter .liveMarks
  let (_, _, _, reports) ← train trainer 200 (some { device := .events .op, flushAt := 64 })
  let r ← single reports
  let es := r.events.toList
  let named (name : String) := es.filter fun e => e.key.kind == .profiler && e.key.name == name
  let steps := es.filter (·.key.kind == .step)
  let stages := es.filter fun e => e.key.kind == .step || e.key.kind == .phase
  expect s!"long capture issues {r.issues.map (·.message)}" r.issues.isEmpty
  expect s!"long capture: {steps.length} steps, {(named "flush").length} flushes, \
      {(named "anchor").length} anchors"
    (steps.length == 200 && (named "flush").length > 10 && (named "anchor").length == 1 &&
      stages.all (·.device.isSome))
  expect "marks left after a long capture" ((← LibTorch.nativeCounter .liveMarks) == live)
  let mean (l : List (Event Key)) : Nat := (l.map (·.host.length)).sum / max 1 l.length
  let ordered := steps.mergeSort fun a b => a.index ≤ b.index
  let early := mean ((ordered.drop 10).take 50)
  let late := mean (ordered.drop 150)
  expect s!"late steps {late * 100 / max 1 early}% of early ones, at most 150%"
    (late * 100 ≤ 150 * early)
  IO.println s!"  profiler long CUDA capture: {(named "flush").length} early resolutions, \
    late steps {late * 100 / max 1 early}% of early ones"

/-- A long capture per native call: two steps measure the native calls timed per step, and a run
of enough steps to time more than `2 ^ 16`, LibTorch's records of native calls, under the default
`flushAt` has no issue (no dropped or untimed call), takes its calls early in `profiler` spans
named `calls`, has one `anchor` span, and leaves no mark outstanding. -/
def checkNative : IO Unit := do
  let live ← LibTorch.nativeCounter .liveMarks
  let timed (r : Report) : Nat := (total .nativeCalls (r.events.toList.filter fun e =>
    e.key.kind == .op || e.key.kind == .backward)).toNat
  let probe ← single (← train trainer 2 (some { device := .events .native })).2.2.2
  let steps := 2 * 65536 / max 1 (timed probe) + 1
  let r ← single (← train trainer steps (some { device := .events .native })).2.2.2
  let named (name : String) := r.events.toList.filter fun e =>
    e.key.kind == .profiler && e.key.name == name
  expect s!"native capture issues {r.issues.map (·.message)}" r.issues.isEmpty
  expect s!"native capture: {steps} steps, {timed r} calls timed, {(named "calls").length} takes, \
      {(named "anchor").length} anchors"
    (timed r > 65536 && (named "calls").length > 0 && (named "anchor").length == 1)
  expect "marks left after a native capture" ((← LibTorch.nativeCounter .liveMarks) == live)
  IO.println s!"  profiler native CUDA capture: {timed r} native calls in {steps} steps, \
    {(named "calls").length} early takes"

/-- Every check of this module. -/
def run : IO Unit := do
  let (reference, _, _, _) ← train trainer 3 none
  for timing in [DeviceTiming.host, .events .phase, .events .op, .events .native, .sync] do
    let live ← LibTorch.nativeCounter .liveMarks
    let (bits, _, _, reports) ← train trainer 3 (some { device := timing })
    expect s!"{repr timing}: parameters with and without profiling" (bits == reference)
    let r ← single reports
    let bad := deviceFailures r timing
    expect s!"{repr timing}: {bad}" bad.isEmpty
    expect s!"{repr timing}: marks left" ((← LibTorch.nativeCounter .liveMarks) == live)
  checkReplay
  checkKeys
  checkLong
  checkNative
  IO.println "profiler on CUDA: device time under every timing, replays, CPU and CUDA keys"

end TorchLeanTest.CUDA.Profiler

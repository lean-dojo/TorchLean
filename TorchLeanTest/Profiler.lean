/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Run
public import TorchLean.NN.Profiler.LibTorch
public meta import TorchLean.NN.Profiler.Run
public import TorchLean.NN.Profiler.Compare
public meta import TorchLean.NN.Profiler.Compare
public import TorchLean.NN.Profiler.Schedule
public meta import TorchLean.NN.Profiler.Schedule
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Process

/-!
# Profiler checks

Checks of `TorchLean.Profiler.Event`, `Thread`, `Analysis`, `Schedule`, `Compare`, `Capture`,
`Export` and `Run` on compiled code.

At build time, `#guard`s check intervals, tags, counters and the order of keys, and four small
recordings: a nested pair, a finish with no open span and a clock that runs backward, a limit of
one stored span under which the time of the other two is dropped, and a span whose link to
another thread and whose caller's fields reach its event.

`run` generates recordings from a seeded linear congruential generator: random begins and
finishes, finishes with no open span, host and heartbeat readings that sometimes run backward,
and limits from zero to above the number of spans. Beside each recording it computes, without the
recorder, how many readings were behind the last one, how many finishes found no open span and
the host time of the root spans. On the recorder's result it then checks what `Thread.wellNested`,
`Thread.childTime_eq`, `Thread.childTime_le`, `Thread.childBeats_le`, `Thread.sum_self`,
`Thread.parent_mem` and `Thread.index_lt_limit` prove, that the counts and the root time equal the
independent ones, that `Thread.issues` reports them and the spans past the limit, and that the
stored events are exactly the spans with an index below the limit.
The theorems hold for every recording; these checks test that the compiled code is the code the
theorems are about.

For the analysis, `#guard`s check unions, device time outside children, shares, percentiles,
grouping keys and the issues of the small recordings, and `runAnalysis` checks:

- `union` against a count of covered points on generated lists of small intervals, and against
  the sum of lengths on generated disjoint lists;
- on generated forests (the recordings above, with keys from a pool of six, device intervals that
  sometimes leave their parent's, counters and FLOPs), grouped three ways: that each row's totals
  are those of the samples of its group computed by filtering, one row per group, the FLOPs law,
  the row laws, shares that sum to 10000, `Summary.check`, the device self time of every span
  against a union of its children's device intervals computed from `children`, and that the
  summary of the samples reversed, and of two captures appended in either order, is the same;
- `causality` on a forest with one device interval of each kind of fault.

These cover the generated inputs; the theorems of `Analysis` cover all of them.

For schedules, `#guard`s compare `Schedule.actionAt` with the actions torch 2.13.0+cu130's
`torch.profiler.schedule` returns for eight schedules (among them `skip_first=1, wait=1,
warmup=1, active=2, repeat=2`) at steps 0 to 23. `runSchedules` runs the driver on every schedule
with each parameter in a small range and on random action sequences, stopping after each number
of steps up to 30, and checks the captures it saves against an emulation of torch.profiler's
transition table (`torchCalls`, which also keeps the steps between `start_trace` and
`stop_trace`): the same captures with the same steps, no failed command, and under a schedule
the closed form of `Schedule.saved_run` and only recorded steps in each capture.

For comparisons, `#guard`s check the metric table and its names, classification at the
threshold's edges, a zero and a negative baseline, unmeasured FLOPs, rows matched by the whole
key, the failure policy and the parsing of `profile compare`'s arguments; `runCompare` checks that
each generated summary compared with itself passes under every metric with zero tolerance.

For captures, `runLogs` checks that the runtime's log read back is the recorder on the generated
recordings (`Log.toThread_foldl`), and `#guard`s check the forward spans of nodes, flows, the
link of an attached root span and the index of a meter failure on the pure recorder state. Then,
on the runtime:

- `runCosts`: with no capture in progress, 100000 `scope`, `stage`, `backward` and `op` spans
  each add no heartbeats to their actions, so their keys, tags and closures are not built;
  a span around a pure computation in `IO.lazyPure` holds at least the heartbeats of the
  computation alone, so the compiler did not move the work out of it; and 200000 spans in one
  capture take at most 2.5 times the heartbeats of 100000 (a capture that allocated quadratically
  would take about 4 times as many, as building a fresh list of each length up to `n` does, which
  the check also measures). Heartbeats count Lean's small allocations on the thread, so the check
  does not depend on the load of the machine. The heartbeats and nanoseconds per span are printed;
  the nanoseconds are not checked.
- `runScopes`: nesting, tags inherited from `within` with the span's own winning, a meter's
  counters, meter failures reported without changing the result, an action's error kept over a
  meter failure, forward-to-backward flows across two recordings that reuse a node id, the
  conservation of self time, and the process counters.
- `runHooks`: an operator span's key (its tag, the given tags and its ports' shapes), node and
  cost (FLOPs, transcendentals, and the bytes of its ports only at a known scalar width, and the
  FLOPs of its row), no operator span without `Settings.ops` and no shapes without
  `Settings.shapes`; the capture's meter around the stages of device sessions only, around a
  stage's own meter; and
  `annotate` reaching the innermost open span of its kind, later tags winning, the settled key,
  and `Report.of` reporting settled keys; `measure` giving the length of its span's event, and
  readings around its action outside a capture and past the event limit.
- `runThreads`: `attach` records a task under its parent on another thread and `current` there
  is the parent, a task that is not attached records nothing, two captures on two threads at once
  stay apart, eight tasks attached to one span at once give eight threads whose root spans all
  link to it, and a capture inside a capture records into the outer one; `threadId` is
  `IO.getTID` on two threads; `Capture.stop` on another thread throws and leaves the capture to
  stop on its own; a span open while one capture stops and the next starts on its thread is
  unfinished in the first and stays out of the second; a capture started after a second stop of
  an ended one records.
- `runStub`, on a device of our own (`stubDevice`, passed to the capture, not installed), which
  notes when a device with no mark outstanding is marked (where LibTorch synchronizes a stream to
  take an anchor): each device is anchored once, in a `profiler` span named `anchor`, also after
  the thread switches devices, and every such mark lies inside an `anchor` span; a thread holding
  `flushAt` marks resolves them in a `profiler` span named `flush`; every mark is resolved once,
  none stays outstanding and every stage gets its device interval; marks dropped on an attached
  thread are counted on it, and a device whose anchor is dropped takes no mark; stamps without
  drift correction are an issue; native calls are taken in `profiler` spans named `calls` once
  they hold `flushAt` marks, counted by calls and not by spans, so that no more than that many
  wait; and twice the marked stages take at most 2.5 times the heartbeats.
- `runAlone`: the executable `profiler_alone`, which imports only the profiler's modules and links
  none of TorchLean's other native code, records a capture on two threads.
- `runSelf`: self and total counters of a step around a phase, the totals they sum to, a forward
  span forgotten by `forget`, and one row per module of `inModule` under the default grouping.

These cover the runs above; `Log.invariant_foldl` covers what any run records.

For export, `runExport` checks a trace with a nested pair, a name that needs escaping, a link from
another thread, a device interval and counter readings: it has no `null`, reads back as itself, has
times in exact microseconds from the earliest reading, one `s`/`f` pair per link, a device track and
one `C` event per reading. Summaries with every field and issue, and summaries of generated forests,
read back from their text as the same file; 31 damaged summaries are rejected with an error that
gives their JSON path; the trace records its process name; and the table sorts by its metric, labels
rows by kind, name and tags, shows FLOPs that are not counted as `?` and marks rows whose device
total tracks their host total. `runRoute` runs `profile compare` in process on files written into a
fresh directory and checks the exit code and output of 22 command lines: a pass, regressions and the
thresholds that allow them, new and missing rows under both policies, summaries with issues, of
another build, of other capture settings, with another number of steps and of another grouping,
unreadable files, bad arguments and help. `runRuns` runs `Profiler.run` on every schedule of
`runSchedules`, stopped after 0, 3, 7 and 12 steps, and checks that the saved captures hold exactly
the steps the driver model saves, each with its steps' spans and no issue; and it checks one capture
without a schedule, the files written and read back, summaries written apart from the traces or
alone, a failed write, the action's error kept over the captures and over an error in `onCapture`,
counter readings and a run inside a run.
-/

@[expose] public section

namespace TorchLeanTest.Profiler
open TorchLean.Profiler
open TorchLeanTest.Harness (expect)

#guard Interval.length ⟨5, 3⟩ == 0
#guard Interval.clip ⟨0, 10⟩ ⟨4, 6⟩ == ⟨4, 6⟩
#guard Interval.clip ⟨0, 3⟩ ⟨4, 6⟩ == ⟨4, 4⟩
#guard Interval.clip ⟨8, 9⟩ ⟨4, 6⟩ == ⟨6, 6⟩
#guard Interval.clip ⟨5, 9⟩ ⟨4, 6⟩ == ⟨5, 6⟩
#guard Tags.merge [(.device, "cuda"), (.shapes, "[2]")] [(.device, "cpu"), (.dtype, "f32")] ==
  [(.device, "cuda"), (.dtype, "f32"), (.shapes, "[2]")]
#guard Tags.project [.dtype] [(.device, "cpu"), (.dtype, "f32")] == [(.dtype, "f32")]
#guard Counter.combine .launches 2 3 == 5 && Counter.combine .peakRssKb 2 3 == 3
#guard (Dim.all.zip Dim.all.tail).all fun (a, b) => compare a b == .lt
#guard (Counter.all.filter (!·.additive)) == [.peakAllocatedBytes, .peakRssKb, .deviceErrorNs]
#guard compare ({ kind := .op, name := "relu" } : Key)
  { kind := .op, name := "relu", tags := [(.device, "cpu")] } == .lt
#guard compare ({ kind := .step, name := "z" } : Key) { kind := .op, name := "a" } == .lt

/-- The recorder after `ops`, on thread 7 with the limit `limit`. -/
def record (limit : Nat) (ops : List (Thread.Call Nat)) : Thread Nat :=
  ops.foldl Thread.apply (Thread.empty 7 limit)

/-- A begin with key `key` at the host reading `now` and the heartbeat reading `beats`. -/
def opens (key now beats : Nat) : Thread.Call Nat := .begin key now beats none

/-- A finish at the host reading `now` and the heartbeat reading `beats`. -/
def closes (now beats : Nat) : Thread.Call Nat := .finish now beats {}

/-- A span from 20 to 25 inside one from 10 to 40. -/
def nested : Thread Nat := record 10 [opens 0 10 1, opens 1 20 2, closes 25 5, closes 40 9]

#guard nested.events.map (fun e => (e.index, e.parent, e.host, e.childTime, e.self)) ==
  #[(1, some 0, ⟨20, 25⟩, 0, 5), (0, none, ⟨10, 40⟩, 5, 25)]
#guard nested.events.map (fun e => (e.beats, e.childBeats, e.selfBeats)) == #[(3, 0, 3), (8, 3, 5)]
#guard nested.rootTime == 30 && nested.clamps == 0 && nested.unmatched == 0

/-- A finish with no open span, then a span whose finish reading is behind its start. -/
def unbalanced : Thread Nat := record 10 [closes 5 0, opens 0 50 4, closes 30 2]

#guard unbalanced.unmatched == 1 && unbalanced.clamps == 2
#guard unbalanced.events.map (fun e => (e.host, e.beats)) == #[(⟨50, 50⟩, 0)]

/-- Three nested spans with a limit of one: only the outermost is stored. -/
def limited : Thread Nat :=
  record 1 [opens 0 0 0, opens 1 10 0, opens 2 12 0, closes 15 0, closes 20 0, closes 30 0]

#guard limited.events.map (fun e => (e.index, e.childTime, e.droppedTime, e.self)) ==
  #[(0, 10, 10, 20)]
#guard limited.droppedSelf == 10 && limited.rootTime == 30

/-- A span under a span of another thread, finished with a step, a node and a counter. -/
def tailed : Thread Nat :=
  record 10 [.begin 0 1 1 (some (3, 4)),
    .finish 2 2 { step := some 5, node := some 6, counters := [(.launches, 2)] }]

#guard tailed.events.map (fun e => (e.link, e.thread, e.step, e.node, e.counters)) ==
  #[(some (3, 4), 7, some 5, some 6, [(.launches, 2)])]

/-- One step of the linear congruential generator of Knuth's MMIX. -/
def lcg (x : UInt64) : UInt64 := x * 6364136223846793005 + 1442695040888963407

/-- A generated recording and what is computed about it without the recorder. -/
structure Case where
  /-- The limit of stored spans. -/
  limit : Nat
  /-- The calls, keyed by the order of the begins. -/
  ops : Array (Thread.Call Nat) := #[]
  /-- The readings behind the last one. -/
  clamps : Nat := 0
  /-- The finishes with no open span. -/
  unmatched : Nat := 0
  /-- The number of begins. -/
  begins : Nat := 0
  /-- The host time of the root spans, from the clamped readings. -/
  rootTime : Nat := 0

/-- The state of the generator: the seed, the last clamped readings, the open spans and the clamped
start of the open root span. -/
structure Draw where
  /-- The generator's state. -/
  seed : UInt64
  /-- The last clamped host reading. -/
  clock : Nat := 0
  /-- The last clamped heartbeat reading. -/
  beats : Nat := 0
  /-- The open spans. -/
  depth : Nat := 0
  /-- The clamped start of the open root span. -/
  rootStart : Nat := 0

/-- The next random number below `n`, which is positive. -/
def Draw.below (d : Draw) (n : Nat) : Nat × Draw :=
  let seed := lcg d.seed
  ((seed >>> 33).toNat % n, { d with seed })

/-- A host reading and a heartbeat reading: mostly ahead of the last ones, one time in eight
behind. -/
def Draw.readings (d : Draw) : (Nat × Nat) × Draw :=
  let (a, d) := d.below 8
  let (step, d) := d.below 1000
  let (b, d) := d.below 8
  let (beatStep, d) := d.below 50
  let now := if a == 0 then d.clock - step % 100 else d.clock + step
  let beats := if b == 0 then d.beats - beatStep % 10 else d.beats + beatStep
  ((now, beats), d)

/-- `d` and `c` after the recorder takes the readings `now` and `beats`: the clamped readings and
how many of the two were behind. -/
def Draw.take (d : Draw) (c : Case) (now beats : Nat) : Draw × Case :=
  let behind := (if now < d.clock then 1 else 0) + (if beats < d.beats then 1 else 0)
  ({ d with clock := max d.clock now, beats := max d.beats beats },
    { c with clamps := c.clamps + behind })

/-- Append one call to `c`: a begin, or a finish (with no open span one time in ten when
`depth` is 0, which takes no reading); `close` forces a finish. -/
def Case.step (c : Case) (d : Draw) (close : Bool) : Case × Draw := Id.run do
  let (kind, d) := d.below 10
  let ((now, beats), d) := d.readings
  if !close && (kind < 5 || (d.depth == 0 && kind < 9)) then
    let (d, c) := d.take c now beats
    let rootStart := if d.depth == 0 then d.clock else d.rootStart
    return ({ c with ops := c.ops.push (opens c.begins now beats), begins := c.begins + 1 },
      { d with depth := d.depth + 1, rootStart })
  if d.depth == 0 then
    return ({ c with ops := c.ops.push (closes now beats), unmatched := c.unmatched + 1 }, d)
  let (d, c) := d.take c now beats
  let rootTime := if d.depth == 1 then c.rootTime + (d.clock - d.rootStart) else c.rootTime
  return ({ c with ops := c.ops.push (closes now beats), rootTime },
    { d with depth := d.depth - 1 })

/-- A recording of `n` random calls followed by the finishes that close every open span, from the
seed `seed`, with the limit `limit`. -/
def Case.generate (seed : UInt64) (n limit : Nat) : Case := Id.run do
  let mut c : Case := { limit }
  let mut d : Draw := { seed }
  for _ in [0:n] do
    (c, d) := c.step d false
  while d.depth > 0 do
    (c, d) := c.step d true
  return c

/-- The failures of the facts the theorems prove, and of the independent counts, on the recorder's
result `t` for `c`. -/
def Case.failures (c : Case) (t : Thread Nat) : List String := Id.run do
  let es := t.events.toList
  let mut bad : List String := []
  let fail (cond : Bool) (label : String) (bad : List String) := if cond then bad else label :: bad
  bad := fail t.stack.isEmpty "a span is still open" bad
  bad := fail (t.clamps == c.clamps) s!"clamps {t.clamps}, expected {c.clamps}" bad
  bad := fail (t.unmatched == c.unmatched) s!"unmatched {t.unmatched}, expected {c.unmatched}" bad
  bad := fail (t.rootTime == c.rootTime) s!"root time {t.rootTime}, expected {c.rootTime}" bad
  bad := fail (t.next == c.begins) "the next index is not the number of begins" bad
  let stored := (es.map Event.index).mergeSort
  bad := fail (stored == List.range (min c.limit c.begins))
    "the stored indices are not those below the limit" bad
  bad := fail ((es.map Event.self).sum + t.droppedSelf == t.rootTime) "sum_self fails" bad
  let dropped : List Issue :=
    if c.begins ≤ c.limit then [] else [.dropped 7 (c.begins - c.limit) t.droppedSelf]
  bad := fail (t.issues == (if c.clamps == 0 then [] else [.clamped 7 c.clamps]) ++
    (if c.unmatched == 0 then [] else [.unmatched 7 c.unmatched]) ++ dropped)
    "the issues are not the clamps, unmatched finishes and dropped spans" bad
  for e in es do
    bad := fail (e.thread == 7 && e.key == e.index && e.index < c.limit) "thread, key or index" bad
    bad := fail (e.host.start ≤ e.host.stop) "an event stops before it starts" bad
    bad := fail (e.childTime ≤ e.host.length && e.childBeats ≤ e.beats) "children exceed" bad
    let kids := (children es e).map (·.host.length)
    bad := fail (e.childTime == kids.sum + e.droppedTime) "childTime_eq fails" bad
    if let some p := e.parent then
      bad := fail (es.any fun q => q.index == p && q.index < e.index &&
        q.host.start ≤ e.host.start && e.host.stop ≤ q.host.stop) "a parent is missing" bad
    for b in es do
      if e.parent == b.parent && e.index != b.index then
        bad := fail (e.host.stop ≤ b.host.start || b.host.stop ≤ e.host.start)
          "two siblings overlap" bad
  return bad

/-- Check the recorder on `cases` generated recordings of up to 400 random calls, and print how
many calls, stored events, clamped readings and unmatched finishes they had. -/
def runGenerated (cases : Nat := 300) : IO Unit := do
  let mut calls := 0
  let mut events := 0
  let mut clamps := 0
  let mut unmatched := 0
  for i in [0:cases] do
    let seed := lcg (UInt64.ofNat (i + 1))
    let n := (seed >>> 40).toNat % 400
    let limit := match i % 4 with
      | 0 => 0 | 1 => 1 | 2 => (seed >>> 20).toNat % 64 | _ => n + 1
    let c := Case.generate seed n limit
    let t := record limit c.ops.toList
    calls := calls + c.ops.size
    events := events + t.events.size
    clamps := clamps + t.clamps
    unmatched := unmatched + t.unmatched
    let bad := c.failures t
    expect s!"profiler recording {i} (seed {seed}, limit {limit}): {bad}" bad.isEmpty
  IO.println <| s!"  profiler recorder: {cases} generated recordings, {calls} calls, " ++
    s!"{events} stored events, {clamps} clamped readings, {unmatched} unmatched finishes"

/-! ## Analysis -/

#guard union [] == 0
#guard union [⟨0, 10⟩, ⟨5, 15⟩] == 15
#guard union [⟨0, 5⟩, ⟨5, 10⟩] == 10
#guard union [⟨10, 20⟩, ⟨0, 5⟩, ⟨3, 1⟩] == 15
#guard union [⟨0, 10⟩, ⟨2, 3⟩, ⟨2, 3⟩] == 10
#guard Interval.outside ⟨0, 10⟩ [⟨2, 4⟩, ⟨3, 6⟩, ⟨8, 20⟩] == 4
#guard Interval.outside ⟨5, 3⟩ [⟨0, 9⟩] == 0
#guard shares [1, 1, 1] == [3333, 3333, 3334]
#guard shares [2, 1, 0] == [6666, 3334, 0]
#guard shares [0, 0] == [0, 0]
#guard percentile [1, 2, 3, 4] 0 1 == 1 && percentile [1, 2, 3, 4] 1 2 == 2 &&
  percentile [1, 2, 3, 4] 1 1 == 4
#guard percentile (List.range' 1 20) 95 100 == 19
#guard Key.group [.device] { kind := .op, name := "mm", tags := [(.device, "cpu"), (.dtype, "f")] }
  == { kind := .op, name := "mm", tags := [(.device, "cpu")] }
#guard nested.issues == [] && unbalanced.issues == [.clamped 7 2, .unmatched 7 1]
#guard limited.issues == [.dropped 7 2 10]

/-- The points below `bound` that an interval of `xs` covers. -/
def covered (bound : Nat) (xs : List Interval) : Nat :=
  ((List.range bound).filter fun t => xs.any fun i => i.start ≤ t && t < i.stop).length

/-- Up to 12 random intervals below 64, some of them empty or reversed. -/
def Draw.intervals (d : Draw) : List Interval × Draw := Id.run do
  let (n, d) := d.below 13
  let mut d := d
  let mut xs := []
  for _ in [0:n] do
    let (a, d') := d.below 64
    let (b, d') := d'.below 64
    xs := ⟨a, b⟩ :: xs
    d := d'
  return (xs, d)

/-- Up to 12 random disjoint intervals below 400, in random order. -/
def Draw.disjoint (d : Draw) : List Interval × Draw := Id.run do
  let (n, d) := d.below 13
  let mut d := d
  let mut xs := []
  let mut edge := 0
  for _ in [0:n] do
    let (gap, d') := d.below 10
    let (len, d') := d'.below 20
    let (front, d') := d'.below 2
    let i : Interval := ⟨edge + gap, edge + gap + len⟩
    xs := if front == 0 then i :: xs else xs ++ [i]
    edge := edge + gap + len
    d := d'
  return (xs, d)

/-- The keys of the generated forests. -/
def keyPool : Array Key :=
  #[{ kind := .op, name := "linear", tags := [(.device, "cpu"), (.dtype, "float")] },
    { kind := .op, name := "linear", tags := [(.device, "cuda"), (.dtype, "float")] },
    { kind := .op, name := "relu", tags := [(.device, "cpu"), (.shapes, "[4]")] },
    { kind := .phase, name := "forward", tags := [(.device, "cpu")] },
    { kind := .step, name := "step" },
    { kind := .user, name := "load", tags := [(.capsule, "x")] }]

/-- FLOPs: 7 for an operator, not counted otherwise. -/
def poolFlops (k : Key) : Option Nat := if k.kind == .op then some 7 else none

/-- The events of a generated recording with keys from `keyPool`, three device intervals in four
that start up to 50 ns after their host start and stop up to 25 ns before or after their host
stop, and counters on every third event. -/
def forest (seed : UInt64) (n : Nat) : List (Event Key) := Id.run do
  let c := Case.generate seed n (n + 1)
  let t := record (n + 1) c.ops.toList
  let mut d : Draw := { seed := lcg seed }
  let mut es := []
  for e in t.events do
    let (which, d') := d.below 4
    let (a, d') := d'.below 50
    let (b, d') := d'.below 50
    d := d'
    let device : Option Interval :=
      if which == 0 then none else some ⟨e.host.start + a, e.host.stop + b - 25⟩
    let counters : Counters :=
      if e.index % 3 == 0 then [(.launches, e.index % 5), (.peakRssKb, e.index)] else []
    let key := keyPool[e.key % 6]!
    es := { toTail := { e.toTail with device, counters, flops := poolFlops key }, key
            index := e.index, parent := e.parent, link := e.link, thread := e.thread
            host := e.host, childTime := e.childTime, droppedTime := e.droppedTime
            beats := e.beats, childBeats := e.childBeats } :: es
  return es.reverse

/-- What a summary shows, for comparing two summaries. -/
def fingerprint (s : Summary Key) :
    List (Key × List Nat × List (Option Int) × Option Nat) × List Nat :=
  (s.rows.map fun r =>
    let t := r.totals
    (r.key, [t.calls, t.selfNs, t.totalNs, t.deviceCalls, t.deviceSelfNs, t.deviceTotalNs,
      t.beats, t.selfBeats, r.min, r.median, r.p95, r.max, r.mean],
      Counter.all.map t.counters, r.flops), s.shares)

/-- The failures of the analysis facts on the samples `l` grouped by `g`, with `other` as a second
capture to merge with. -/
def groupFailures (g : Key → Key) (l other : List (Sample Key)) : List String := Id.run do
  let mut bad := []
  let fail (cond : Bool) (label : String) (bad : List String) := if cond then bad else label :: bad
  let rs := rows g l
  bad := fail (rs.length == (l.map (g ·.key)).eraseDups.length) "not one row per group" bad
  for r in rs do
    let mine := l.filter (g ·.key == r.key)
    bad := fail (r.totals.calls == mine.length &&
      r.totals.selfNs == (mine.map (·.selfNs)).sum &&
      r.totals.totalNs == (mine.map (·.totalNs)).sum &&
      r.totals.deviceSelfNs == (mine.map fun s => (s.device.map (·.1)).getD 0).sum &&
      r.totals.counters .launches ==
        (if mine.any (·.counters.lookup .launches |>.isSome) then
          some (mine.map fun s => (s.counters.lookup .launches).getD 0).sum else none) &&
      r.totals.counters .peakRssKb ==
        (mine.filterMap (·.counters.lookup .peakRssKb)).max?)
      s!"the totals of row {repr r.key} are not those of its samples" bad
    bad := fail (r.flops == if r.key.kind == .op then some (r.totals.calls * 7) else none)
      "the FLOPs law fails" bad
    bad := fail r.valid "a row breaks the row laws" bad
  let s := summarize g l
  bad := fail ((s.rows.map (·.totals.selfNs)).sum == 0 || s.shares.sum == 10000)
    "the shares do not sum to 10000" bad
  bad := fail (match s.check with | .ok () => true | .error _ => false) "Summary.check fails" bad
  bad := fail (fingerprint (summarize g l.reverse) == fingerprint s)
    "the summary depends on the order of the samples" bad
  bad := fail (fingerprint (summarize g (l ++ other)) == fingerprint (summarize g (other ++ l)))
    "merging two captures depends on their order" bad
  return bad

/-- The failures of the device self time of the events `es` against unions computed from
`children`. -/
def deviceFailures (es : List (Event Key)) : List String := Id.run do
  let inner := childDevices es
  let mut bad := []
  for e in es do
    if let some d := e.device then
      let kids := ((children es e).filterMap (·.device)).map (·.clip d)
      unless deviceSelf inner e + union kids == d.length do
        bad := s!"device self time of span {e.index}" :: bad
  return bad

/-- Check `union` on `cases` generated lists, and the analysis on `cases` generated forests. -/
def runAnalysis (cases : Nat := 100) : IO Unit := do
  let mut d : Draw := { seed := 2026 }
  for i in [0:4 * cases] do
    let (xs, d') := d.intervals
    let (ys, d') := d'.disjoint
    d := d'
    expect s!"union of generated intervals {i}: {repr xs}" (union xs == covered 70 xs)
    expect s!"union of generated disjoint intervals {i}: {repr ys}"
      (union ys == (ys.map Interval.length).sum && union ys == covered 410 ys)
  let mut events := 0
  let mut rowCount := 0
  let mut previous : List (Sample Key) := []
  for i in [0:cases] do
    let seed := lcg (UInt64.ofNat (i + 7))
    let es := forest seed ((seed >>> 40).toNat % 300)
    let l := samples es
    events := events + es.length
    let groupings : List (Key → Key) := [id, Key.group [], Key.group [.device]]
    for g in groupings do
      rowCount := rowCount + (rows g l).length
      let bad := groupFailures g l previous
      expect s!"profiler analysis of forest {i} (seed {seed}): {bad}" bad.isEmpty
    let bad := deviceFailures es
    expect s!"profiler device self time of forest {i} (seed {seed}): {bad}" bad.isEmpty
    previous := l
  -- One device interval of each fault: reversed, early, and outside its parent's.
  let t := record 10 [opens 0 100 0, opens 1 110 0, closes 120 0, opens 2 130 0, closes 140 0,
    opens 3 150 0, closes 160 0, closes 200 0]
  let place (e : Event Nat) : Option Interval := match e.index with
    | 0 => some ⟨100, 200⟩ | 1 => some ⟨115, 105⟩ | 2 => some ⟨90, 140⟩ | _ => some ⟨150, 210⟩
  let es := t.events.toList.map fun e => { e with device := place e }
  let found := causality 5 es
  expect s!"causality: {repr found}"
    (found == [.reversed 7 1, .early 7 2, .escapes 7 2, .escapes 7 3])
  IO.println <| s!"  profiler analysis: {4 * cases} interval lists, {cases} forests, " ++
    s!"{events} events, {rowCount} rows over three groupings"

/-! ## Schedules -/

/-- An action as the initial of torch's `ProfilerAction`: N, W, R, or S for `RECORD_AND_SAVE`. -/
def letter : Action → Char
  | .skip => 'N' | .warmup => 'W' | .record => 'R' | .recordAndSave => 'S'

/-- The actions of steps 0 to 23 of a schedule, as letters. -/
def actions (s : Schedule) : String := String.ofList ((List.range 24).map (letter <| s.actionAt ·))

-- torch 2.13.0+cu130: `schedule(skip_first=, wait=, warmup=, active=, repeat=)` at steps 0 to 23.
#guard actions { skipFirst := 1, wait := 1, warmup := 1, active := 2, repeatCount := 2 } ==
  "NNWRSNWRSNNNNNNNNNNNNNNN"
#guard actions { warmup := 0, active := 1 } == "SSSSSSSSSSSSSSSSSSSSSSSS"
#guard actions { warmup := 0, active := 3 } == "RRSRRSRRSRRSRRSRRSRRSRRS"
#guard actions { skipFirst := 2, wait := 1, warmup := 2, active := 3, repeatCount := 2 } ==
  "NNNWWRRSNWWRRSNNNNNNNNNN"
#guard actions { wait := 2, warmup := 0, active := 2, repeatCount := 1 } ==
  "NNRSNNNNNNNNNNNNNNNNNNNN"
#guard actions { skipFirst := 3, warmup := 1, active := 1, repeatCount := 3 } ==
  "NNNWSWSWSNNNNNNNNNNNNNNN"
#guard actions { wait := 1, warmup := 1, active := 1 } == "NWSNWSNWSNWSNWSNWSNWSNWS"
#guard actions { skipFirst := 1, warmup := 2, active := 2 } == "NWWRSWWRSWWRSWWRSWWRSWWR"

/-- torch.profiler's calls between a step with action `a` and the next (`none`: the profiler
exits), from the action map of `torch/profiler/profiler.py` in 2.13, warnings left out:
`p` prepare_trace, `s` start_trace, `t` stop_trace, `r` the trace-ready callback. -/
def torchCalls : Action → Option Action → List Char
  | .skip, some .skip | .skip, none | .warmup, some .warmup | .record, some .record
  | .record, some .recordAndSave => []
  | .skip, some .warmup => ['p']
  | .skip, some _ => ['p', 's']
  | .warmup, some .skip | .warmup, none => ['s', 't']
  | .warmup, some _ => ['s']
  | .record, some _ => ['t']
  | .record, none | .recordAndSave, none | .recordAndSave, some .skip => ['t', 'r']
  | .recordAndSave, some .warmup => ['t', 'r', 'p']
  | .recordAndSave, some _ => ['t', 'r', 'p', 's']

/-- torch's trace: whether it is started, the steps since `start_trace`, the traces handed to the
callback. -/
structure Torch where
  /-- Between `start_trace` and `stop_trace`. -/
  started : Bool := false
  /-- The steps since `start_trace`. -/
  trace : List Nat := []
  /-- The traces handed to the callback, oldest first. -/
  ready : List (List Nat) := []

/-- Run torch's calls. -/
def Torch.calls (t : Torch) (cs : List Char) : Torch :=
  cs.foldl (init := t) fun t c => match c with
    | 's' => { t with started := true, trace := [] }
    | 't' => { t with started := false }
    | 'r' => { t with ready := t.ready ++ [t.trace] }
    | _ => t

/-- torch.profiler under the actions `f` for `n` steps, then its exit. -/
def torchRun (f : Nat → Action) (n : Nat) : Torch := Id.run do
  let mut t := Torch.calls {} (torchCalls .skip (some (f 0)))
  for k in [0:n] do
    if t.started then t := { t with trace := t.trace ++ [k] }
    t := t.calls (torchCalls (f k) (some (f (k + 1))))
  t.calls (torchCalls (f n) none)

/-- Every schedule with each parameter in a small range. -/
def schedules : List Schedule := Id.run do
  let mut out := []
  for skipFirst in [0:3] do
    for wait in [0:3] do
      for warmup in [0:3] do
        for active in [1:4] do
          for repeatCount in [0:3] do
            if h : 0 < active then
              out := { skipFirst, wait, warmup, active, repeatCount, active_pos := h } :: out
  return out.reverse

/-- What is wrong with the driver under the actions `f` stopped after `n` steps, against torch's
emulation, and under a schedule `s?` against `saved_run`. -/
def driverFailures (f : Nat → Action) (n : Nat) (s? : Option Schedule) : List String := Id.run do
  let mut bad := []
  let d := Driver.run f n
  let e := Driver.finish f d
  let t := torchRun f n
  if e.saved != t.ready then bad := s!"saved {e.saved}, torch {t.ready}" :: bad
  if e.faults != 0 || e.capture.isSome then bad := s!"faults {e.faults}" :: bad
  if d.saved.length != (List.range n).countP (fun k => (f k).saves) then
    bad := "number of saved captures" :: bad
  if let some s := s? then
    let closed := ((List.range n).filter (s.actionAt · |>.saves)).map
      fun k => List.range' (k + 1 - s.active) s.active
    if d.saved != closed then bad := s!"saved {d.saved}, closed form {closed}" :: bad
    if !(e.saved.all fun c => c.all fun j => (s.actionAt j).records) then
      bad := "a saved capture holds a step that is not recorded" :: bad
  return bad

/-- Runs the driver on every schedule of `schedules` and on random action sequences. -/
def runSchedules (sequences : Nat := 200) : IO Unit := do
  let mut runs := 0
  let mut saved := 0
  for s in schedules do
    for n in [0:31] do
      let bad := driverFailures s.actionAt n (some s)
      expect s!"profiler schedule {repr s} stopped after {n} steps: {bad}" bad.isEmpty
      runs := runs + 1
      saved := saved + (Driver.finish s.actionAt (Driver.run s.actionAt n)).saved.length
  let all : Array Action := #[.skip, .warmup, .record, .recordAndSave]
  for i in [0:sequences] do
    let mut seed := lcg (UInt64.ofNat (i + 101))
    let mut acts : Array Action := #[]
    for _ in [0:32] do
      seed := lcg seed
      acts := acts.push all[(seed >>> 33).toNat % 4]!
    let f (k : Nat) : Action := acts[k]?.getD .skip
    for n in [0:31] do
      let bad := driverFailures f n none
      expect s!"profiler driver on actions {acts.toList.map letter} after {n} steps: {bad}"
        bad.isEmpty
      runs := runs + 1
  IO.println <| s!"  profiler schedules: {schedules.length} schedules and {sequences} action " ++
    s!"sequences, {runs} runs, {saved} captures saved under schedules"

/-! ## Comparisons -/

/-- A sample of an operator `name` with host time `ns`. -/
def opSample (name : String) (ns : Nat) (flops : Option Nat := some 1) (counters : Counters := [])
    (tags : Tags := []) : Sample Key :=
  { key := { kind := .op, name, tags }, selfNs := ns, totalNs := ns, flops, counters }

/-- The summary of one sample of each operator with its host time. -/
def summaryOf (l : List (String × Nat)) : Summary Key :=
  summarize id (l.map fun (n, v) => opSample n v)

#guard Metric.all.length == Totals.columns.length + 6 + 2 * Counter.all.length
#guard (Metric.all.map (·.name)).eraseDups.length == Metric.all.length
#guard Metric.all.contains .selfNs && Metric.all.contains .meanNs
#guard Metric.all.all fun m => (Metric.parse m.name).toOption == some m
#guard (Metric.parse "selfNs").toOption.isNone

/-- LeanProfiler's comparison case: an increase over both limits, one at the limit, a decrease,
and a row on each side alone. -/
def mixed : Comparison Key :=
  Comparison.of .meanNs { absolute := 10, relativeBps := 1000 }
    (summaryOf [("regressed", 100), ("boundary", 100), ("faster", 100), ("removed", 50)])
    (summaryOf [("regressed", 111), ("boundary", 110), ("faster", 80), ("added", 70)])

#guard mixed.changes.map (fun c => (c.key.name, c.base, c.cand, c.status, c.bps)) ==
  [("boundary", 100, 110, .within, some 1000), ("faster", 100, 80, .improvement, some (-2000)),
    ("regressed", 100, 111, .regression, some 1100)]
#guard mixed.missing.map (·.key.name) == ["removed"] && mixed.added.map (·.key.name) == ["added"]
#guard mixed.regressions.length == 1 && mixed.fails false false
#guard mixed.unmeasured.isEmpty

-- Only the absolute limit decides a zero baseline; a negative baseline is compared with |b|.
#guard ((Comparison.of .meanNs { absolute := 5, relativeBps := 9000 } (summaryOf [("z", 0)])
  (summaryOf [("z", 6)])).changes.map fun c => (c.status, c.bps)) == [(.regression, none)]
#guard classify { relativeBps := 1000 } (-50) (-100) == .regression
#guard classify { relativeBps := 6000 } (-50) (-100) == .within
#guard classify {} 3 3 == .within && classify { absolute := 100 } 2 3 == .improvement
#guard exceeds { absolute := 2, relativeBps := 0 } 2 0 == false &&
  exceeds { absolute := 2, relativeBps := 0 } 3 0

-- FLOPs that one side does not count are unmeasured, not 0; so is a counter one side lacks.
#guard (Comparison.of ⟨"flops"⟩ {} (summarize id [opSample "mm" 5 (flops := none)])
  (summarize id [opSample "mm" 5])).unmeasured.map (·.name) == ["mm"]
#guard (Comparison.of ⟨"allocated_bytes"⟩ {}
  (summarize id [opSample "mm" 5 (counters := [(.allocatedBytes, -100)])])
  (summarize id [opSample "mm" 5 (counters := [(.allocatedBytes, -50)])])).regressions.length == 1
#guard (Comparison.of ⟨"allocated_bytes"⟩ {} (summarize id [opSample "mm" 5])
  (summarize id [opSample "mm" 5])).unmeasured.length == 1

-- Rows are matched by the whole key: the same name with other tags is another row.
def tagged : Comparison Key :=
  Comparison.of .meanNs {} (summarize id [opSample "mm" 5 (tags := [(.device, "cpu")])])
    (summarize id [opSample "mm" 5 (tags := [(.device, "cuda")])])

#guard tagged.changes.isEmpty && tagged.missing.length == 1 && tagged.added.length == 1 &&
  !tagged.fails false false && tagged.fails true false && tagged.fails false true

/-- Whether `profile compare`'s arguments parse, and into what. -/
def parsed (args : List String) : Option (String × String × String × Nat × Nat × Option String ×
    Bool × Bool × Bool) :=
  match Options.parse args with
  | .ok o => some (o.base.toString, o.cand.toString, o.metric.name, o.threshold.absolute,
      o.threshold.relativeBps, o.json.map (·.toString), o.failOnNew, o.failOnMissing,
      o.allowIncomplete)
  | .error _ => none

#guard parsed ["a.json", "b.json"] ==
  some ("a.json", "b.json", "mean_ns", 0, 0, none, false, false, false)
#guard parsed ["--metric", "self_ns", "a", "--relative-bps", "500", "b", "--absolute", "3",
    "--json", "c.json", "--fail-on-new", "--fail-on-missing", "--allow-incomplete"] ==
  some ("a", "b", "self_ns", 3, 500, some "c.json", true, true, true)
#guard [["a"], ["a", "b", "c"], ["a", "b", "--metric"], ["--metric", "bogus", "a", "b"],
    ["--absolute", "x", "a", "b"], ["--frob", "a", "b"]].all (parsed · |>.isNone)

/-- Each generated summary compared with itself passes under every metric with zero tolerance:
`Comparison.of_self` on the compiled code. -/
def runCompare (cases : Nat := 40) : IO Unit := do
  for i in [0:cases] do
    let seed := lcg (UInt64.ofNat (i + 7))
    let s := summarize (Key.group [.device]) (samples (forest seed 200))
    for m in Metric.all do
      let c := Comparison.of m {} s s
      expect s!"profiler comparison of summary {i} with itself under {m.name}"
        (!c.fails true true && c.changes.length + c.unmeasured.length == s.rows.length &&
          c.changes.all (·.status == .within))
  IO.println <| s!"  profiler comparisons: {cases} summaries, each with itself under " ++
    s!"{Metric.all.length} metrics"

/-! ## Capture -/

/-- The log of the runtime agrees with the recorder on the generated recordings:
`Log.toThread_foldl` on the compiled code. -/
def runLogs (cases : Nat := 300) : IO Unit := do
  for i in [0:cases] do
    let seed := lcg (UInt64.ofNat (i + 1))
    let n := (seed >>> 40).toNat % 400
    let limit := (seed >>> 20).toNat % (n + 2)
    let c := Case.generate seed n limit
    let t := record limit c.ops.toList
    let l := (c.ops.toList.foldl Log.apply (Log.empty 7 limit)).toThread
    expect s!"profiler log of recording {i} (seed {seed}) is not its recorder"
      (l.events == t.events && l.stack.isEmpty == t.stack.isEmpty &&
        [l.next, l.clock, l.beatClock, l.rootTime, l.droppedSelf, l.clamps, l.unmatched] ==
          [t.next, t.clock, t.beatClock, t.rootTime, t.droppedSelf, t.clamps, t.unmatched])

/-- A user key named `name` with the tags `tags`. -/
def key (name : String) (tags : Tags := []) : Key := { kind := .user, name, tags }

-- A forward span stored for node 4, then one for node 4 that is not stored: the node has no
-- forward span, so a later backward span does not link to the stale one.
#guard
  let r : Recorder := { log := .empty 7 2 }
  let r := (r.begin (key "a") 0 0 none).finish 1 1 { node := some 4 } true []
  let r₁ := r
  let r := (r.begin (key "b") 2 2 none).finish 3 3 {} true []
  let r := (r.begin (key "c") 4 4 none).finish 5 5 { node := some 4 } true []
  r₁.forward.get? 4 == some 0 && r.forward.get? 4 == none

-- A backward span links to its node's forward span; a root span links to the attached span;
-- meter failures are reported with the span's index.
#guard
  let r : Recorder := { log := .empty 7 9, link := some (3, 1) }
  let r := (r.begin (key "mm") 0 0 none).finish 1 1 { node := some 2 } true []
  let r := (r.begin (key "mm") 2 2 (some 2)).finish 3 3 { node := some 2 } false ["stop: x"]
  r.log.toThread.events.map (·.link) == #[some (3, 1), some (7, 0)] &&
    r.issues == [.meter 7 1 "stop: x"] && r.forward.get? 2 == some 0

/-- The events of every thread of a capture. -/
def eventsOf (c : Captured) : List (Event Key) := c.threads.toList.flatMap (·.events.toList)

/-- The events of `c` named `name`. -/
def named (c : Captured) (name : String) : List (Event Key) :=
  (eventsOf c).filter (·.key.name == name)

/-- Run `action` in a capture of `limit` spans per thread and return its result and what was
recorded; throw when the action fails or the capture is not its own. -/
def captured {α : Type} (action : IO α) (limit : Nat := 1000) : IO (α × Captured) := do
  let (r, c?) ← capture limit action
  let some c := c? | throw (IO.userError "the capture is part of another one")
  match r with
  | .ok a => pure (a, c)
  | .error e => throw e

/-- The self times of the events of each thread of `c` and its dropped self time add up to its
root time, and no span is open: `Thread.sum_self` on the runtime's recording. -/
def conserved (c : Captured) : Bool :=
  c.threads.all fun t =>
    t.stack.isEmpty && (t.events.toList.map Event.self).sum + t.droppedSelf == t.rootTime

/-- A meter that counts its `stop`s in `stops`, reads one counter, and fails where asked. -/
def countingMeter (stops : IO.Ref Nat) (failStart failStop failRead : Bool := false) :
    Meter where
  start := do
    if failStart then throw (IO.userError "no start")
    let n := 5
    pure { stop := do
             stops.modify (· + 1)
             if failStop then throw (IO.userError "no stop")
           read := do if failRead then throw (IO.userError "no read") else pure [(.launches, n)] }

/-- Nesting, inherited tags, meters, flows and process counters in one capture. -/
def runScopes : IO Unit := do
  let stops ← IO.mkRef 0
  let (r, c) ← captured do
    scope (key "outer") do
      within [(.device, "cpu"), (.dtype, "f32")] do
        scope (key "inner" [(.dtype, "f64")]) (pure ())
      scope (key "after") (pure ())
      let a ← scope (key "probed") (pure 1) (countingMeter stops)
      let b ← scope (key "failing") (pure 2)
        (countingMeter stops (failStop := true) (failRead := true))
      let d ← scope (key "unstarted") (pure 3) (countingMeter stops (failStart := true))
      let thrown : IO Nat :=
        scope (key "thrown") (throw (IO.userError "boom")) (countingMeter stops (failStop := true))
      let e ← try thrown catch err => pure (toString err).length
      let _ ← scope (key "mm") (pure 3) (node := some)
      backward 3 "mm" (pure ())
      let _ ← scope (key "mm") (pure 3) (node := some)
      backward 3 "mm" (pure ())
      backward 9 "orphan" (pure ())
      pure [a, b, d, e]
  expect s!"scope results {r}" (r == [1, 2, 3, 4])
  expect "one thread" (c.threads.size == 1)
  let tid ← IO.getTID
  let one (name : String) : IO (Event Key) := do
    let [e] := named c name | throw (IO.userError s!"not one span {name}")
    pure e
  let outer ← one "outer"
  let inner ← one "inner"
  expect "inherited tags" (inner.key.tags == [(.device, "cpu"), (.dtype, "f64")] &&
    (← one "after").key.tags == [])
  expect "nesting" (inner.parent == some outer.index && outer.parent == none &&
    (eventsOf c).all (·.thread == tid))
  let probed ← one "probed"
  let failing ← one "failing"
  let unstarted ← one "unstarted"
  let thrown ← one "thrown"
  expect "meter counters" (probed.counters == [(.launches, 5)] && failing.counters == [] &&
    (← stops.get) == 3)
  expect s!"meter issues {repr c.issues}" (c.issues ==
    [.meter tid failing.index "stop: no stop", .meter tid failing.index "read: no read",
     .meter tid unstarted.index "start: no start", .meter tid thrown.index "stop: no stop"])
  let mms := named c "mm"
  let [f₁, b₁, f₂, b₂] := mms.mergeSort (·.index ≤ ·.index) | throw (IO.userError "mm spans")
  expect "flows" (f₁.key.kind == .user && b₁.key.kind == .backward && b₁.node == some 3 &&
    b₁.link == some (tid, f₁.index) && b₂.link == some (tid, f₂.index) &&
    (← one "orphan").link == none)
  expect "conserved" (conserved c)
  expect s!"process counters {repr c.counters}"
    (c.counters.map (·.1) == [.userCpuMs, .systemCpuMs, .peakRssKb])

/-- The automatic spans: `op` under each setting, `phase` with and without the device work of
the capture's settings, and `annotate`, with what `Event.settle` and `Report.of` make of its
tags. -/
def runHooks : IO Unit := do
  let tags (_ : Unit) : Tags := [(.device, "cpu"), (.dtype, "float32")]
  let ports : List TorchLean.Port := [.value [2, 3], .frozen [3]]
  let outs : List TorchLean.Port := [.value [2]]
  let work (_ : Unit) : TorchLean.Op.Work :=
    { flops := some 12, transcendentals := 2 }
  expect "op outside a capture" ((← op "mm" ports outs tags work (pure 4) some) == 4)
  let ((), c) ← captured do
    discard <| op "mm" ports outs tags work (pure 7) some (scalarBytes := 4)
    discard <| op "mm" ports outs tags work (pure 8) some
  let [e, e'] := eventsOf c | throw (IO.userError "not two operator spans")
  let expected : Key :=
    ⟨.op, "mm", [(.device, "cpu"), (.dtype, "float32"), (.shapes, "[[2, 3], [3]] -> [[2]]")]⟩
  expect s!"operator key {repr e.key}" (e.key == expected && e.node == some 7)
  -- The cost: FLOPs, transcendentals, and the bytes of the ports at a known scalar width only.
  expect s!"operator cost {repr e.counters}" (e.flops == some 12 &&
    e.counters == [(.transcendentals, 2), (.inputBytes, 36), (.outputBytes, 8)] &&
    e'.flops == some 12 && e'.counters == [(.transcendentals, 2)])
  expect "operator row FLOPs" ((Report.of c 0 [] Dim.all).summary.rows.map (·.flops) == [some 24])
  let inSettings (settings : Settings) (action : IO Unit) : IO Captured := do
    let (r, c?) ← capture 100 action settings
    let some c := c? | throw (IO.userError "the capture is part of another one")
    IO.ofExcept r
    pure c
  let c ← inSettings { ops := false } (discard <| op "mm" ports outs tags work (pure 7) some)
  expect "no operator span without ops" (eventsOf c).isEmpty
  let c ← inSettings { shapes := false } (discard <| op "mm" ports outs tags work (pure 7) some)
  expect "no shapes without shapes" ((eventsOf c).map (·.key.tags) == [tags ()])
  -- The capture's meter runs around the stages of device sessions only, around a meter of their
  -- own.
  let starts ← IO.mkRef 0
  let device : Meter := { start := do
    starts.modify (· + 1)
    pure { read := pure [(.allocatedBytes, 64)] } }
  let stops ← IO.mkRef 0
  let c ← inSettings { meter := device } do
    stage .phase "update" true (pure ())
    stage .phase "update" false (pure ())
    stage .region "replay" true (pure ()) (meter := countingMeter stops)
  expect s!"device work {repr ((eventsOf c).map (·.counters))}"
    ((eventsOf c).map (·.counters) == [[(.allocatedBytes, 64)], [],
      [(.allocatedBytes, 64), (.launches, 5)]] && (← starts.get) == 2 && (← stops.get) == 1 &&
      (eventsOf c).map (·.key.kind) == [.phase, .phase, .region])
  -- `annotate` reaches the innermost open span of its kind when it finishes.
  let ((), c) ← captured do
    annotate .step [(.replay, "nowhere")]
    scope { kind := .step, name := "step", tags := [(.replay, "eager"), (.device, "cpu")] }
      (step := some 3) do
        stage .phase "gradient" false do
          annotate .step [(.replay, "recording")]
          annotate .step [(.replay, "replayed")]
          annotate .phase [(.capsule, "x")]
  let step ← match (eventsOf c).filter (·.key.kind == .step) with
    | [s] => pure s
    | _ => throw (IO.userError "not one step span")
  let settled := step.settle
  expect "annotated step" (step.tags == [(.replay, "replayed")] && step.step == some 3 &&
    settled.key.tags == [(.device, "cpu"), (.replay, "replayed")] && settled.tags == [])
  expect "annotated phase" ((eventsOf c).any fun e => e.key.name == "gradient" &&
    e.settle.key.tags == [(.capsule, "x")])
  let report := Report.of c 0 [] Dim.all
  expect "reported under settled keys"
    (report.events.all (·.tags.isEmpty) && report.summary.rows.any fun row =>
      row.key.kind == .step && row.key.tags.lookup .replay == some "replayed")
  -- `measure` gives its result and a length outside a capture, its event's length inside one,
  -- and readings around the action for a span past the limit.
  let (x, _) ← measure (key "m") (pure 5)
  expect "measure outside a capture" (x == 5)
  let ((m, n, past), c) ← captured (limit := 2) do
    let (_, m) ← measure (key "m") (IO.lazyPure fun _ => (List.range 1000).foldl (· + ·) 0)
    let (past, n) ← measure (key "n") do
      let (_, past) ← measure (key "past") (pure ())
      pure past
    pure (m, n, past)
  let length (name : String) : Option Nat :=
    ((eventsOf c).find? (·.key.name == name)).map (·.host.length)
  expect "measure is the event's length"
    (length "m" == some m && length "n" == some n && length "past" == none && past ≤ n)

/-- Threads: `attach` records a task under its parent, an unattached task records nothing, two
captures on two threads stay apart, eight tasks attach at once, a nested capture records into
the outer one, the thread id is cached right, a capture stops only on its own thread, and a span
across two captures of one thread changes neither. -/
def runThreads : IO Unit := do
  let (tid, c) ← captured do
    scope (key "parent") do
      let some p ← current | throw (IO.userError "no current span")
      let attached ← IO.asTask (prio := .dedicated) <| attach p do
        let here ← current
        scope (key "child") (pure ())
        pure (← IO.getTID, here)
      let stray ← IO.asTask (prio := .dedicated) (scope (key "stray") (pure ()))
      let (tid, here) ← IO.ofExcept (← IO.wait attached)
      let _ ← IO.wait stray
      expect "current inside attach" (here == some p)
      pure tid
  let parent := (named c "parent").head?.map fun e => (e.thread, e.index)
  expect "attached thread" (c.threads.size == 2 && named c "stray" == [] &&
    (named c "child").map (fun e => (e.thread, e.link)) == [(tid, parent)])
  expect "conserved" (conserved c)
  -- Two captures at once, each on its own thread.
  let started ← IO.mkRef 0
  let worker (name : String) (n : Nat) : IO (Option Captured) := do
    started.modify (· + 1)
    while (← started.get) < 2 do IO.sleep 1
    let (_, c?) ← capture 10000 do
      for _ in [0:n] do scope (key name) (pure ())
    pure c?
  let a ← IO.asTask (prio := .dedicated) (worker "a" 3000)
  let b ← IO.asTask (prio := .dedicated) (worker "b" 2000)
  let (some ca, some cb) := (← IO.ofExcept (← IO.wait a), ← IO.ofExcept (← IO.wait b))
    | throw (IO.userError "a concurrent capture recorded nothing")
  expect "concurrent captures stay apart" ((eventsOf ca).length == 3000 &&
    (eventsOf ca).all (·.key.name == "a") && (eventsOf cb).length == 2000 &&
    (eventsOf cb).all (·.key.name == "b") && ca.threads.size == 1 && cb.threads.size == 1)
  -- Eight tasks attach to one span at once.
  let ((), c) ← captured (limit := 100000) do
    scope (key "fan") do
      let some p ← current | throw (IO.userError "no current span")
      -- All eight run at once, so their threads are distinct.
      let ready ← IO.mkRef 0
      let tasks ← (List.range 8).mapM fun _ => IO.asTask (prio := .dedicated) <| attach p do
        ready.modify (· + 1)
        while (← ready.get) < 8 do IO.sleep 1
        for _ in [0:1000] do scope (key "task") (pure ())
      for t in tasks do discard <| IO.ofExcept (← IO.wait t)
  let fan := (named c "fan").head?.map fun e => (e.thread, e.index)
  expect s!"eight attached tasks ({c.threads.size} threads)" (c.threads.size == 9 &&
    (named c "task").length == 8000 && (named c "task").all (·.link == fan) &&
    c.issues == [] && conserved c)
  -- A capture inside a capture records into the outer one.
  let (inner, c) ← captured do
    let (r, c?) ← capture 10 (scope (key "nested") (pure 7))
    pure (r.toOption, c?.isSome)
  expect "nested capture" (inner == (some 7, false) && (named c "nested").length == 1)
  -- The cached thread id is `IO.getTID`, on this thread and on another.
  let other ← IO.asTask (prio := .dedicated) do return (← threadId, ← IO.getTID)
  let (a, b) ← IO.ofExcept (← IO.wait other)
  expect "thread id" ((← threadId) == (← IO.getTID) && a == b && a != (← threadId))
  -- A capture stops on the thread that started it: elsewhere it throws and stays in progress.
  let some w ← Capture.start 100 | throw (IO.userError "no capture started")
  scope (key "before") (pure ())
  let away ← IO.asTask (prio := .dedicated) (w.stop.toBaseIO)
  let refused := match ← IO.wait away with
    | .ok (.error _) => true
    | _ => false
  scope (key "after") (pure ())
  let c ← w.stop
  expect "stop on another thread" (refused &&
    (eventsOf c).map (·.key.name) == ["before", "after"])
  -- A span open while one capture stops and the next starts on its thread is unfinished in the
  -- first and stays out of the second.
  let some first ← Capture.start 100 | throw (IO.userError "no first capture")
  let (second, c₁) ← scope (key "across") do
    scope (key "one") (pure ())
    let c₁ ← first.stop
    let some second ← Capture.start 100 | throw (IO.userError "no second capture")
    scope (key "two") (pure ())
    pure (second, c₁)
  scope (key "three") (pure ())
  let c₂ ← second.stop
  expect "a span across captures" ((eventsOf c₁).map (·.key.name) == ["one"] &&
    c₁.issues.length == 1 && (eventsOf c₂).map (·.key.name) == ["two", "three"] &&
    c₂.issues == [])
  -- A second stop of an ended capture leaves the count of captures in progress as it is, so a
  -- capture started after it records (a count taken down twice would wrap or hide it).
  let some ended ← Capture.start 100 | throw (IO.userError "no capture to stop twice")
  let _ ← ended.stop
  let _ ← ended.stop
  let some later ← Capture.start 100 | throw (IO.userError "no capture after a second stop")
  scope (key "later") (pure ())
  let c₃ ← later.stop
  expect "a capture after a second stop of an ended one"
    ((eventsOf c₃).map (·.key.name) == ["later"])

/-- Heartbeats of `action`, run `n` times. -/
def beatsOf (n : Nat) (action : IO Unit) : IO Nat := do
  let h ← IO.getNumHeartbeats
  for _ in [0:n] do action
  return (← IO.getNumHeartbeats) - h

/-- A pure computation that allocates about `n` objects. -/
@[noinline] def heavy (n : Nat) : Nat := ((List.range n).map (· * 3)).foldl (· + ·) 0

/-- The heartbeats of one capture of `n` spans (`IO.getNumHeartbeats`: Lean's count of small
allocations on this thread, which does not depend on the load of the machine), its nanoseconds,
and whether it kept them all and conserved its time. -/
def spanCost (n : Nat) : IO (Nat × Nat × Bool) := do
  let h ← IO.getNumHeartbeats
  let t ← IO.monoNanosNow
  let ((), c) ← captured (limit := n + 1) do
    for _ in [0:n] do scope (key "s") (pure ())
  let took := (← IO.monoNanosNow) - t
  let beats := (← IO.getNumHeartbeats) - h
  return (beats, took, (eventsOf c).length == n && conserved c)

/-- The heartbeats of building, for each `i < n`, a fresh list of `i` entries, one cell at a time:
the quadratic control of the linear-cost checks, where twice `n` takes about four times the
heartbeats. (Appending at the end of one list would not do: the compiler reuses the cells of a list
it holds alone, so that allocates once per entry.) -/
def quadraticBeats (n : Nat) : IO Nat := do
  let h ← IO.getNumHeartbeats
  let mut total := 0
  for i in [0:n] do
    let mut l : List Nat := []
    for j in [0:i] do l := j :: l
    total := total + l.length
  let beats := (← IO.getNumHeartbeats) - h
  return if total == n * (n - 1) / 2 then beats else 0

/-- The costs: the disabled path adds no heartbeats, a span holds the work of its action, and
the heartbeats of a capture grow linearly with its spans. -/
def runCosts : IO Unit := do
  -- With no capture in progress, a scope adds no heartbeats to its action. Another check of the
  -- suite may be recording, so wait until none is.
  let counter ← IO.mkRef 0
  let act : IO Unit := counter.modify (· + 1)
  let k := key "idle"
  let ports : List TorchLean.Port := [.value [2]]
  let hooks : List (String × IO Unit) :=
    [("scope", scope k act), ("stage", stage .phase "p" true act),
      ("backward", backward 3 "mm" act (device := true)),
      ("op", op "mm" ports ports (fun _ => [(.device, "cpu")]) (fun _ => default) act
        (fun _ => none) (device := true))]
  for (name, hook) in hooks do
    let mut extra := none
    for _ in [0:200] do
      if !(← anyActive) then
        let plain ← beatsOf 100000 act
        let spanned ← beatsOf 100000 hook
        if !(← anyActive) then
          extra := some ((spanned : Int) - plain)
          break
      IO.sleep 50
    expect s!"heartbeats of 100000 disabled {name} spans over their actions: {extra}"
      (extra == some 0)
  -- A span around a pure computation holds its heartbeats: the work was not moved out. Lean
  -- evaluates `pure (heavy n)` before the span begins, so the work goes in `IO.lazyPure`.
  let n := 20000 + (← counter.get) % 2
  let h ← IO.getNumHeartbeats
  let alone ← IO.lazyPure fun _ => heavy n
  let aloneBeats := (← IO.getNumHeartbeats) - h
  let (inSpan, c) ← captured (scope (key "heavy") (IO.lazyPure fun _ => heavy n))
  let beats := ((named c "heavy").map (·.beats)).sum
  expect s!"a span of {beats} heartbeats around work of {aloneBeats}"
    (inSpan == alone && aloneBeats ≥ n && beats ≥ aloneBeats)
  -- Linear cost: twice the spans take at most 2.5 times the heartbeats, which quadratic
  -- allocation exceeds (about 4, `quadraticBeats`).
  let (b₁, t₁, ok₁) ← spanCost 100000
  let (b₂, t₂, ok₂) ← spanCost 200000
  expect s!"200000 spans took {b₂} heartbeats, 100000 took {b₁}"
    (ok₁ && ok₂ && b₁ > 0 && 2 * b₂ ≤ 5 * b₁)
  let (q₁, q₂) := (← quadraticBeats 2000, ← quadraticBeats 4000)
  expect s!"the quadratic control: lists up to 4000 took {q₂} heartbeats, up to 2000 took {q₁}"
    (q₁ > 0 && 2 * q₂ > 5 * q₁)
  IO.println <| s!"  profiler capture: {b₁ / 100000} heartbeats and {t₁ / 100000} ns per " ++
    s!"span over 100000 spans, {b₂ / 200000} and {t₂ / 200000} over 200000"

/-! ## Export -/

/-- Whether `j` holds a `null` anywhere. -/
partial def hasNull : Lean.Json → Bool
  | .null => true
  | .arr xs => xs.any hasNull
  | .obj o => o.foldl (fun b _ v => b || hasNull v) false
  | _ => false

/-- The trace events of `j` whose phase is `ph`. -/
def phase (j : Lean.Json) (ph : String) : List Lean.Json :=
  match j.getObjValD "traceEvents" with
  | .arr xs => xs.toList.filter (·.getObjValD "ph" == .str ph)
  | _ => []

/-- An event on thread `thread` with host interval `host` and the given fields. -/
def event (name : String) (thread : UInt64) (index : Nat) (host : Interval)
    (parent : Option Nat := none) (link : Option (UInt64 × Nat) := none)
    (device : Option Interval := none) (tags : Tags := []) (kind : Kind := .user)
    (childTime : Nat := 0) (counters : Counters := []) : Event Key :=
  { key := { kind, name, tags }, index, parent, link, thread, host, childTime, droppedTime := 0,
    beats := 3, childBeats := 0, device, counters }

/-- A report with a name that needs escaping, a nested pair, a link from another thread, a device
interval and counter readings. -/
def traced : Report :=
  let es := #[event "outer \"quoted\"\n\\ é" 5 0 ⟨1000, 2501⟩ (childTime := 100),
    event "inner" 5 1 ⟨2000, 2100⟩ (parent := some 0),
    event "linear" 6 0 ⟨1500, 1700⟩ (link := some (5, 0)) (kind := .op)
      (device := some ⟨1550, 1900⟩) (tags := [(.device, "cuda:0")])
      (counters := [(.outputBytes, 64)])]
  let reading : CounterEvent :=
    { thread := 5, time := 1200, counters := [(.allocatedBytes, 10), (.reservedBytes, 20)] }
  let c : Captured := { threads := #[], issues := [], counters := [], counterEvents := #[reading] }
  { Report.of c 0 [3] [.device] (processName := "trainer") with
    events := es, threads := #[5, 6]
    summary := summarize (Key.group [.device]) (samples es.toList) }

/-- The `X` event named `name` on thread `tid` in `j`. -/
def spanNamed (j : Lean.Json) (name : String) (tid : Nat) : Option Lean.Json :=
  (phase j "X").find? fun e =>
    e.getObjValD "name" == .str name && e.getObjValD "tid" == Codec.nat tid

/-- A profile with every kind of field: two rows with tags, FLOPs and counters, one issue of each
kind, process counters. -/
def sampleProfile : Profile :=
  let l := [opSample "linear" 300 (some 10) [(.allocatedBytes, 5)] [(.device, "cpu")],
    opSample "linear" 100 (some 10) [(.allocatedBytes, -2)] [(.device, "cpu")],
    { key := { kind := .phase, name := "forward" }, selfNs := 50, totalNs := 450,
      device := some (40, 60), beats := 9, selfBeats := 4 }]
  { cycle := 2, steps := [4, 5], groupBy := [.device, .dtype], build := .current
    capture := [("devices", "CUDA 13.0, device 0 capability 8.0"), ("timing", "events-phase")]
    process := [(.userCpuMs, 3), (.systemCpuMs, 1), (.peakRssKb, 900)]
    issues := [.clamped 1 2, .unmatched 1 1, .dropped 2 3 40, .reversed 1 0, .early 1 1,
      .escapes 1 2, .unfinished 2 1, .meter 1 3 "stop: \"x\"", .untimed 2 4, .uncorrected 1 6]
    summary := summarize id l }

/-- `j` with the field `k` of its object set to `v`. -/
def setField (j : Lean.Json) (k : String) (v : Lean.Json) : Lean.Json := j.setObjVal! k v

/-- `j` without the field `k`. -/
def dropField : Lean.Json → String → Lean.Json
  | .obj o, k => .obj (o.erase k)
  | j, _ => j

/-- Element `i` of the array `j`, or `null`. -/
def nth (j : Lean.Json) (i : Nat) : Lean.Json := (j.getArrVal? i).toOption.getD .null

/-- `j` with `f` applied to element `i` of its array field `k`. -/
def editAt (j : Lean.Json) (k : String) (i : Nat) (f : Lean.Json → Lean.Json) : Lean.Json :=
  match j.getObjValD k with
  | .arr xs => j.setObjVal! k (.arr (xs.modify i f))
  | _ => j

/-- Damaged summaries and the start of the error each must give. -/
def rejections : List (String × Lean.Json × String) :=
  let j := sampleProfile.toJson
  let row (f : Lean.Json → Lean.Json) := editAt j "rows" 0 f
  let num (m : Int) (e : Nat) : Lean.Json := .num ⟨m, e⟩
  [ ("not an object", .arr #[], "$: expected an object"),
    ("LeanProfiler", Lean.Json.mkObj [("schema_version", Codec.nat 1)], "$: a LeanProfiler"),
    ("schema", setField j "schema" (.str "other"), "$.schema: expected"),
    ("unknown field", setField j "extra" (Codec.nat 1), "$.extra: unknown field"),
    ("missing cycle", dropField j "cycle", "$.cycle: missing field"),
    ("negative cycle", setField j "cycle" (Codec.int (-1)), "$.cycle: expected a natural"),
    ("fractional cycle", setField j "cycle" (num 15 1), "$.cycle: expected an integer"),
    ("string cycle", setField j "cycle" (.str "1"), "$.cycle: expected an integer"),
    ("steps", setField j "steps" (Codec.nat 1), "$.steps: expected an array"),
    ("negative step", editAt j "steps" 1 fun _ => Codec.int (-4), "$.steps[1]: expected a"),
    ("dimension", editAt j "group_by" 0 fun _ => .str "colour", "$.group_by[0]: unknown dim"),
    ("build", setField j "build" (Lean.Json.mkObj [("lean", .str "4")]),
      "$.build.target: missing field"),
    ("build field", setField j "build" ((j.getObjValD "build").setObjVal! "os" (.str "x")),
      "$.build.os: unknown field"),
    ("counter", setField j "process" (Lean.Json.mkObj [("cpu", Codec.nat 1)]),
      "$.process.cpu: unknown field"),
    ("capture", setField j "capture" (Codec.nat 1), "$.capture: expected an object"),
    ("capture value", setField j "capture" (Lean.Json.mkObj [("timing", Codec.nat 1)]),
      "$.capture.timing: expected a string"),
    ("total counter", setField j "totals"
      ((j.getObjValD "totals").setObjVal! "total_launches" (num 5 1)),
      "$.totals.total_launches: expected an integer"),
    ("issue", editAt j "issues" 0 fun i => i.setObjVal! "issue" (.str "odd"),
      "$.issues[0].issue: unknown issue"),
    ("issue field", editAt j "issues" 0 fun i => dropField i "readings",
      "$.issues[0].readings: missing field"),
    ("issue extra", editAt j "issues" 7 fun i => i.setObjVal! "spans" (Codec.nat 1),
      "$.issues[7].spans: unknown field"),
    ("totals", setField j "totals" (dropField (j.getObjValD "totals") "calls"),
      "$.totals.calls: missing field"),
    ("row field", row fun r => r.setObjVal! "zzz" (Codec.nat 0), "$.rows[0].zzz: unknown"),
    ("row kind", row fun r => r.setObjVal! "kind" (.str "layer"), "$.rows[0].kind: unknown kind"),
    ("row tag", row fun r => r.setObjVal! "tags" (Lean.Json.mkObj [("colour", .str "x")]),
      "$.rows[0].tags.colour: unknown field"),
    ("row tag value", row fun r => r.setObjVal! "tags" (Lean.Json.mkObj [("device", Codec.nat 1)]),
      "$.rows[0].tags.device: expected a string"),
    ("row flops", row fun r => r.setObjVal! "flops" (Codec.int (-1)), "$.rows[0].flops: expected"),
    ("row counter", row fun r => r.setObjVal! "launches" (num 5 1), "$.rows[0].launches: expected"),
    ("total calls", setField j "totals" ((j.getObjValD "totals").setObjVal! "calls" (Codec.nat 7)),
      "$.rows: the rows' calls do not sum"),
    ("row mean", row fun r => r.setObjVal! "mean_ns" (Codec.nat 1), "$.rows[0]: calls, percent"),
    ("share", row fun r => r.setObjVal! "self_share_bps" (Codec.nat 1), "$.shares: not the shares"),
    ("same group", editAt j "rows" 1 fun _ => nth (j.getObjValD "rows") 0,
      "$.rows: two rows have the same group") ]

/-- Traces, summary files and tables. -/
def runExport (cases : Nat := 100) : IO Unit := do
  let j := traced.trace
  let parsed ← IO.ofExcept (Lean.Json.parse j.compress)
  expect "trace has no null" (!hasNull j)
  expect "trace parses back to itself" (parsed == j)
  -- Microseconds exactly, from the earliest reading (1000 ns).
  let outer := spanNamed parsed "outer \"quoted\"\n\\ é" 5
  expect s!"exact microseconds: {outer.map (·.compress)}" (outer.map (·.getObjValD "ts") ==
    some (.num ⟨0, 0⟩) && outer.map (·.getObjValD "dur") == some (.num ⟨1501, 3⟩) &&
    (spanNamed parsed "inner" 5).map (·.getObjValD "ts") == some (.num ⟨1, 0⟩) &&
    (spanNamed parsed "inner" 5).map (·.getObjValD "dur") == some (.num ⟨1, 1⟩))
  expect "exact microseconds in the text" ((j.compress.splitOn "\"dur\":1.501").length == 2)
  -- One flow pair per link, the device span on its own track, one C event per counter reading.
  let ids (ph : String) := (phase j ph).map (·.getObjValD "id")
  expect "flows" (ids "s" == [Codec.nat 0] && ids "f" == [Codec.nat 0] &&
    (phase j "s").map (·.getObjValD "tid") == [Codec.nat 5])
  expect "device track" ((spanNamed j "linear" deviceTrack).map (·.getObjValD "dur") ==
    some (.num ⟨35, 2⟩) && (phase j "M").any fun m =>
      m.getObjValD "tid" == Codec.nat deviceTrack &&
        (m.getObjValD "args").getObjValD "name" == .str "device cuda:0")
  expect "counter events" ((phase j "C").map (·.getObjValD "name") ==
    [.str "allocated_bytes", .str "reserved_bytes"])
  -- Summary files: decoding what was written, from its text, gives the same file back.
  let roundTrip (p : Profile) : Except String Bool := do
    let q ← Lean.Json.parse p.toJson.compress >>= Profile.ofJson
    pure (q.toJson == p.toJson && fingerprint q.summary == fingerprint p.summary &&
      q.issues == p.issues && q.process == p.process && q.steps == p.steps)
  expect "sample summary round trip" ((roundTrip sampleProfile).toOption == some true)
  for i in [0:cases] do
    let seed := lcg (UInt64.ofNat (i + 11))
    let es := forest seed 150
    let p : Profile := { sampleProfile with
      summary := summarize (Key.group [.device, .shapes]) (samples es) }
    expect s!"summary {i} round trip: {roundTrip p}" ((roundTrip p).toOption == some true)
  for (label, damaged, message) in rejections do
    match Profile.ofJson damaged with
    | .ok _ => expect s!"summary decoder accepted {label}" false
    | .error e => expect s!"summary decoder on {label}: {e}" (e.startsWith message)
  -- The table: sorted by the metric, FLOPs that are not counted are `?`, rows whose device time
  -- tracks their host time marked.
  let t := traced.table (sortBy := .meanNs)
  let lines := t.splitOn "\n"
  expect s!"table:\n{t}" (lines.length == 5 && (lines[2]!.startsWith "user outer") &&
    (lines[3]!.startsWith "op linear [device=cuda:0]") && lines[3]!.endsWith " ?")
  expect "process name" ((phase j "M").any fun m => m.getObjValD "name" == .str "process_name" &&
    (m.getObjValD "args").getObjValD "name" == .str "trainer")
  let mm : Sample Key :=
    { key := { kind := .op, name := "mm" }, selfNs := 1000, totalNs := 1000
      device := some (950, 950) }
  let bound := summarize id [mm]
  expect "tracks-host" (bound.rows.all Row.tracksHost &&
    ((({ traced with summary := bound } : Report).table).splitOn "tracks-host").length == 2)
  -- Totals, not self times: a phase whose device self time holds its operators' device time.
  let phaseRow : Sample Key :=
    { key := { kind := .phase, name := "forward" }, selfNs := 100, totalNs := 1000
      device := some (990, 1000) }
  let farRow : Sample Key :=
    { key := { kind := .phase, name := "update" }, selfNs := 1000, totalNs := 1000
      device := some (50, 50) }
  let rows := (summarize id [phaseRow, farRow]).rows
  expect "tracks-host on totals" (rows.map (·.key.name) == ["update", "forward"] &&
    rows.map Row.tracksHost == [false, true])
  IO.println <| s!"  profiler export: 1 trace, {cases + 1} summaries read back, " ++
    s!"{rejections.length} damaged summaries refused"

/-! ## Comparing files -/

/-- The profile of `summaryOf l`, with `f` applied. -/
def fileOf (l : List (String × Nat)) (f : Profile → Profile := id) : Profile :=
  f { sampleProfile with issues := [], summary := summaryOf l }

/-- The exit code of `route args` and what it printed. -/
def routed (args : List String) : IO (Option UInt32 × String) := do
  let (out, code) ← IO.FS.withIsolatedStreams (route args)
  pure (code, out)

/-- `profile compare`'s exit codes on files written into a fresh directory. -/
def runRoute : IO Unit := do
  let dir ← IO.FS.createTempDir
  let write (name : String) (p : Profile) : IO String := do
    IO.FS.writeFile (dir / name) p.toJson.compress
    pure (dir / name).toString
  try
    let base ← write "base.json" (fileOf [("a", 100), ("b", 200)])
    let cand ← write "cand.json" (fileOf [("a", 100), ("b", 300)])
    let extra ← write "extra.json" (fileOf [("a", 100), ("b", 200), ("c", 5)])
    let open_ ← write "open.json" (fileOf [("a", 100), ("b", 200)] fun p =>
      { p with issues := [.dropped 1 4 10] })
    let mixed ← write "mixed.json" (fileOf [("a", 100), ("b", 200)] fun p =>
      { p with build := { p.build with lean := "4.0.0" } })
    let regrouped ← write "regrouped.json" (fileOf [("a", 100), ("b", 200)] fun p =>
      { p with groupBy := [.device] })
    let recaptured ← write "recaptured.json" (fileOf [("a", 100), ("b", 200)] fun p =>
      { p with capture := [("timing", "sync")] })
    let longer ← write "longer.json" (fileOf [("a", 100), ("b", 200)] fun p =>
      { p with steps := [4, 5, 6] })
    IO.FS.writeFile (dir / "broken.json") "{\"schema\": "
    let broken := (dir / "broken.json").toString
    let json := (dir / "comparison.json").toString
    let cases : List (List String × UInt32 × String) :=
      [ (["compare", base, base], 0, "compared 2 rows on mean_ns: 0 regressions"),
        (["compare", base, cand], 1, "regression: op b: 200 -> 300 (5000 bps)"),
        (["compare", base, cand, "--relative-bps", "6000"], 0, "0 regressions"),
        (["compare", base, cand, "--absolute", "100"], 0, "0 regressions"),
        (["compare", base, cand, "--metric", "self_ns", "--json", json], 1, "comparison written"),
        (["compare", base, extra], 0, "new rows: 1 (reported only)"),
        (["compare", base, extra, "--fail-on-new"], 1, "new rows: 1 (fails the comparison)"),
        (["compare", extra, base, "--fail-on-missing"], 1, "missing rows: 1 (fails"),
        (["compare", base, open_], 2, "profile compare: the candidate has 1 issues"),
        (["compare", base, open_, "--allow-incomplete"], 0, "0 regressions"),
        (["compare", base, mixed], 2, "profile compare: the baseline ran on Lean"),
        (["compare", base, mixed, "--allow-mixed"], 0, "0 regressions"),
        (["compare", base, recaptured], 2, "profile compare: the baseline was recorded under"),
        (["compare", base, recaptured, "--allow-mixed"], 0, "0 regressions"),
        (["compare", base, longer], 2, "profile compare: the baseline holds 2 steps"),
        (["compare", base, regrouped, "--allow-mixed"], 2, "profile compare: the baseline is"),
        (["compare", base, broken], 2, "profile compare: "),
        (["compare", base, (dir / "absent.json").toString], 2, "profile compare: "),
        (["compare", base], 2, "profile compare: "),
        (["compare", base, cand, "--metric", "speed"], 2, "profile compare: unknown metric"),
        (["compare", "--help"], 0, "usage: profile compare"),
        (["--", "compare", base, base], 0, "0 regressions") ]
    for (args, code, text) in cases do
      let (got, out) ← routed args
      expect s!"profile {args.drop 3}: exit {got}, printed:\n{out}"
        (got == some code && (out.splitOn text).length ≥ 2)
    let written ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile json))
    expect "comparison JSON" (written.getObjValD "fails" == .bool true &&
      written.getObjValD "metric" == .str "self_ns" && !hasNull written)
    expect "not a profiler command" ((← routed ["train"]).1 == none)
  finally
    IO.FS.removeDirAll dir
  IO.println "  profiler compare: 23 command lines, their exit codes and output"

/-! ## Runs -/

/-- Run `steps` steps under `config`, each a span named after its step inside one span around the
loop, and return the reports and what `onCapture` saw. -/
def stepped (config : Config) (steps : Nat) : IO (Array Report × Array Nat) := do
  let seen ← IO.mkRef #[]
  let config := { config with onCapture := fun r => seen.modify (·.push r.cycle) }
  let ((), reports) ← run config do
    scope (key "loop") do
      for k in [0:steps] do
        scope (key s!"step {k}") (pure ())
        step
  pure (reports, ← seen.get)

/-- The steps of the spans of a report, from their names. -/
def stepsOf (r : Report) : List Nat :=
  (r.events.toList.filterMap fun e => (e.key.name.dropPrefix? "step ").map
    (·.toString.toNat!)).mergeSort

/-- Runs under schedules, outputs, errors and nesting. -/
def runRuns : IO Unit := do
  -- Every small schedule, stopped after several numbers of steps: the captures hold the steps
  -- the driver model saves, each recorded step's span and nothing else, and no issue.
  let mut runsDone := 0
  for s in schedules do
    for n in [0, 3, 7, 12] do
      let (reports, seen) ← stepped { schedule := some s } n
      let model := (Driver.finish s.actionAt (Driver.run s.actionAt n)).saved
      expect s!"run of {repr s} for {n} steps: {reports.map (·.steps)} against {model}"
        (reports.toList.map (·.steps) == model && reports.all (fun r => stepsOf r == r.steps &&
          r.issues == []) && seen == (List.range reports.size).toArray)
      runsDone := runsDone + 1
  -- Without a schedule the whole action is one capture, the loop span included.
  let (reports, _) ← stepped {} 4
  expect "one capture" (match reports.toList with
    | [r] => r.steps == [0, 1, 2, 3] && r.events.size == 5 && r.issues == []
    | _ => false)
  -- Files.
  let dir ← IO.FS.createTempDir
  try
    let config : Config :=
      { schedule := some { active := 2, repeatCount := 2 }, output? := some (dir / "out") }
    let (reports, _) ← stepped config 9
    for r in reports do
      let p ← Profile.read (dir / "out" / s!"summary-{r.cycle}.json")
      let text ← IO.FS.readFile (dir / "out" / s!"trace-{r.cycle}.json")
      let t ← IO.ofExcept (Lean.Json.parse text)
      expect s!"files of capture {r.cycle}" (p.toJson == r.toProfile.toJson &&
        (phase t "X").length == r.events.size)
    expect "two captures written" (reports.size == 2)
    -- Summaries apart from the traces, or alone.
    let (reports, _) ← stepped { output? := some (dir / "traces"), summary? := some (dir / "s") } 1
    let (_, _) ← stepped { summary? := some (dir / "only") } 1
    expect "summaries apart" (reports.size == 1 &&
      (← (dir / "traces" / "trace-0.json").pathExists) &&
      !(← (dir / "traces" / "summary-0.json").pathExists) &&
      (← (dir / "s" / "summary-0.json").pathExists) &&
      (← (dir / "only" / "summary-0.json").pathExists) &&
      !(← (dir / "only" / "trace-0.json").pathExists))
    -- A failed write is printed, and the run goes on.
    IO.FS.writeFile (dir / "file") ""
    let (out, (_, seen)) ← IO.FS.withIsolatedStreams <|
      stepped { output? := some (dir / "file" / "x") } 2
    expect s!"failed write: {out}" (seen == #[0] && (out.splitOn "profiler: writing").length == 2)
  finally
    IO.FS.removeDirAll dir
  -- The action's error wins, after its captures are handed on; an error in `onCapture` is
  -- printed and changes nothing.
  let seen ← IO.mkRef 0
  let failing : IO Unit := do
    for k in [0:5] do
      scope (key s!"step {k}") (pure ())
      step
    throw (IO.userError "the action failed")
  let (out, failed) ← IO.FS.withIsolatedStreams <| TorchLeanTest.Harness.failure <|
    run { schedule := some { warmup := 0, active := 2 }
          onCapture := fun _ => do seen.modify (· + 1); throw (IO.userError "callback") } failing
  expect s!"error precedence: {failed}, {out}" (failed == some "the action failed" &&
    (← seen.get) == 3 && (out.splitOn "onCapture of capture").length == 4)
  -- Counter readings go into the report; a run inside a run returns nothing of its own; `step`
  -- outside a run does nothing.
  step
  let ((_, inner), reports) ← run {} do
    count [(.allocatedBytes, 7)]
    let r ← run {} (scope (key "nested") (pure 3))
    step
    pure r
  expect "nested run" (inner.size == 0 && match reports.toList with
    | [r] => r.events.toList.map (·.key.name) == ["nested"] &&
      r.counterEvents.toList.map (·.counters) == [[(.allocatedBytes, 7)]]
    | _ => false)
  IO.println s!"  profiler runs: {runsDone} scheduled runs against the driver model"

#guard ((Config.ofDir? (some "p")).bind (·.output?)) == some "p"
#guard (Config.ofDir? (some "")).isNone && (Config.ofDir? none).isNone
#guard takeFlag ["a", "--profile", "b"] == (some "profile", ["a", "b"])
#guard takeFlag ["--profile=x", "b", "--profile=y"] == (some "y", ["b"])
#guard takeFlag ["--profiler", "b"] == (none, ["--profiler", "b"])

/-! ## Device time -/

#guard scopeId 0 3 10 == 0 && scopeId 7 10 10 == 0 && scopeId 7 3 10 == ((7 : UInt64) <<< 32 ||| 3)
#guard DeviceTiming.phases (.events .op) && !DeviceTiming.phases .sync &&
  !DeviceTiming.phases .host && DeviceTiming.ops (.events .op) &&
  !DeviceTiming.ops (.events .native) && DeviceTiming.native (.events .native) &&
  !DeviceTiming.native .events

/-- A device stamp at `time` with error `error` on device 0. -/
def readingAt (time error : Nat) (corrected : Bool := true) : Stamp :=
  { device := 0, time, error, corrected }

/-- Device times of a capture computed from given readings and native calls, and the report built
from them.

`deviceTimes` assigns:
- a span whose two marks were read, the interval between them;
- a span with an unread mark, no interval;
- a span with native calls, their hull, their number and the length of their union;
- a span with both marks and calls, the interval of its marks with the calls' counters.
It also counts the unread mark and the call without a stop reading, and keeps the largest error of
the readings it used.

`Report.of` attaches each interval and its counters to its event, drops the marks, labels the
device track with the device that was read, and reports a device start before its span's host
start only when the gap exceeds the slack (by default the largest error). -/
def runDevice : IO Unit := do
  let es := #[{ event "step" 5 0 ⟨1000, 9000⟩ (kind := .step) with marks := some (1, 2) },
    { event "forward" 5 1 ⟨1100, 2000⟩ (parent := some 0) (kind := .phase) with
      marks := some (3, 4) },
    event "linear" 5 2 ⟨2100, 3000⟩ (parent := some 0) (kind := .op),
    { event "relu" 5 3 ⟨3100, 4000⟩ (parent := some 0) (kind := .op) with marks := some (5, 6) }]
  let times : Std.TreeMap UInt64 Stamp :=
    (([(1, 990, 12), (2, 9500, 15), (3, 1150, 12), (5, 3200, 9), (6, 4100, 9)] :
      List (UInt64 × Nat × Nat)).foldl (fun m (id, t, e) =>
        m.insert id (readingAt t e (corrected := id != 6))) {})
  let call (index : Nat) (a b : Option (Nat × Nat)) : NativeCall :=
    { scope := ((9 : UInt64) <<< 32) ||| index.toUInt64, start := a.map fun (t, e) => readingAt t e
      stop := b.map fun (t, e) => readingAt t e }
  let calls := #[call 2 (some (2200, 7)) (some (2400, 7)),
    call 2 (some (2600, 7)) (some (2700, 30)), call 2 (some (2800, 7)) none,
    call 3 (some (3300, 7)) (some (3400, 7))]
  let found := deviceTimes es times calls
  let (timed, untimed, error) := (found.timed, found.untimed, found.error)
  let span (start stop : Nat) (counters : Counters := []) : Timed :=
    { interval := ⟨start, stop⟩, device := 0, counters }
  expect s!"device times {repr (timed.toList.mergeSort fun a b => a.1 ≤ b.1)}"
    (timed[0]? == some (span 990 9500) && timed[1]? == none &&
      timed[2]? == some (span 2200 2700 [(.nativeCalls, 2), (.nativeNs, 300)]) &&
      timed[3]? == some (span 3200 4100 [(.nativeCalls, 1), (.nativeNs, 100)]) && timed.size == 3)
  expect s!"untimed {untimed}, error {error}" (untimed == 2 && error == 30 &&
    found.uncorrected == 1)
  let thread : Thread Key := { (Thread.empty 5 10 : Thread Key) with events := es }
  let c : Captured :=
    { threads := #[thread], issues := [], counters := [], counterEvents := #[]
      devices := timed.fold (fun m i t => m.insert (5, i) t) {}, error }
  let r := Report.of c 0 [] Dim.all
  let device (name : String) := (r.events.find? (·.key.name == name)).bind (·.device)
  expect s!"report devices {repr (r.events.map (·.device))}"
    (device "step" == some ⟨990, 9500⟩ && device "forward" == none &&
      device "linear" == some ⟨2200, 2700⟩ && r.events.all (·.marks.isNone) &&
      ((r.events.find? (·.key.name == "relu")).map (·.counters)) ==
        some [(.nativeCalls, 1), (.nativeNs, 100)] && r.issues.isEmpty)
  let j := r.trace
  let names := (phase j "M").filterMap fun m =>
    match (m.getObjValD "args").getObjValD "name" with
    | .str n => if n.startsWith "device" then some n else none
    | _ => none
  expect s!"device tracks {names}" (names == ["device 0"])
  -- The step's device start is 10 ns before its host start: within an error of 30, not of 5.
  expect "early by more than the slack" ((Report.of c 0 [] Dim.all (slack := 5)).issues ==
    [.early 5 0])
  -- On the CPU no span takes a mark, whatever the timing.
  for timing in [DeviceTiming.events .phase, .events .op, .events .native, .sync] do
    let (r, c?) ← capture 100 (settings := { timing }) do
      TorchLean.Profiler.stage .phase "update" false (pure ())
      discard <| op "mm" [] [] (fun _ => []) (fun _ => default) (pure 1) some
      backward 0 "mm" (pure ())
    let some c := c? | throw (IO.userError "the capture is part of another one")
    IO.ofExcept r
    expect s!"no device time on the CPU under {repr timing}"
      (c.devices.isEmpty && c.issues.isEmpty && c.error == 0 &&
        (eventsOf c).all (·.marks.isNone) && (eventsOf c).length == 3)
  IO.println "profiler device time: readings, native calls and reports"

/-! ## A device of our own -/

/-- The state of `stubDevice`. -/
structure Stub where
  /-- The number of the next mark, from 1. -/
  next : Nat := 1
  /-- The device the next mark goes to. -/
  device : Nat := 0
  /-- The ids of the marks taken and not resolved. -/
  live : Std.TreeSet Nat := {}
  /-- The number of marks of `live` on each device. -/
  liveOn : Std.TreeMap Nat Nat := {}
  /-- The calls of `resolve`. -/
  resolutions : Nat := 0
  /-- The marks dropped. -/
  dropped : Nat := 0
  /-- The calls of `calls`. -/
  taken : Nat := 0
  /-- The host clock readings at which a device with no mark outstanding was marked, where
  LibTorch synchronizes a stream to take an anchor. -/
  anchors : List Nat := []
  /-- The native calls run (`Device.callsRun`). -/
  calls : Nat := 0
  /-- The native calls run since the calls were last taken, and the most there ever were. -/
  pending : Nat := 0
  /-- The largest `pending`. -/
  peak : Nat := 0

/-- A device on the CPU for the checks of the runtime's device code: its `k`-th mark, on device
`d` (`Stub.device`), has the id `256 k + d` and is stamped `1000 k` with error 5 (`corrected` as
given); it drops every mark when `drop` holds, and its native calls, which `runCall` counts, take
no device time. -/
def stubDevice (state : IO.Ref Stub) (drop : Bool := false) (corrected : Bool := true) :
    Device where
  mark := do
    let now ← IO.monoNanosNow
    state.modifyGet fun s =>
      if drop then (0, { s with next := s.next + 1, dropped := s.dropped + 1 })
      else
        let id := 256 * s.next + s.device
        let held := s.liveOn.getD s.device 0
        (id.toUInt64, { s with next := s.next + 1, live := s.live.insert id
                               liveOn := s.liveOn.insert s.device (held + 1)
                               anchors := if held == 0 then now :: s.anchors else s.anchors })
  deviceOf id := (id.toNat % 256).toUInt32
  current := return (← state.get).device.toUInt32
  resolve ids := state.modifyGet fun s =>
    (ids.map fun id => if s.live.contains id.toNat then
        some { device := (id.toNat % 256).toUInt32, time := 1000 * (id.toNat / 256), error := 5,
               corrected }
      else none,
     { s with live := ids.foldl (fun l id => l.erase id.toNat) s.live
              liveOn := ids.foldl (fun m id => if s.live.contains id.toNat then
                  m.modify (id.toNat % 256) (· - 1) else m) s.liveOn
              resolutions := s.resolutions + 1 })
  calls _ := do state.modify fun s => { s with taken := s.taken + 1, pending := 0 }; pure #[]
  dropped := return (← state.get).dropped
  callsRun := return (← state.get).calls

/-- Run `n` native calls on `stubDevice`. -/
def runCalls (state : IO.Ref Stub) (n : Nat) : IO Unit :=
  state.modify fun s =>
    { s with calls := s.calls + n, pending := s.pending + n, peak := max s.peak (s.pending + n) }

/-- Run `action` in a capture of the device `d` under `settings`, and return what it recorded. -/
def onDevice (d : Device) (settings : Settings) (action : IO Unit) (limit : Nat := 100000) :
    IO Captured := do
  let (r, c?) ← capture limit action settings (device? := some d)
  let some c := c? | throw (IO.userError "the capture is part of another one")
  IO.ofExcept r
  pure c

/-- The `profiler` events named `name` of `c`. -/
def profilerSpans (c : Captured) (name : String) : List (Event Key) :=
  (eventsOf c).filter fun e => e.key.kind == .profiler && e.key.name == name

/-- Whether every reading of `anchors` lies inside a `profiler` span named `anchor` of `c`: no
stream synchronization for an anchor happened inside another span. -/
def anchoredApart (c : Captured) (anchors : List Nat) : Bool :=
  anchors.all fun t => (profilerSpans c "anchor").any fun e => e.host.start ≤ t && t ≤ e.host.stop

/-- The runtime's device code on `stubDevice`, as the module docstring lists it. -/
def runStub : IO Unit := do
  let st ← IO.mkRef ({} : Stub)
  let c ← onDevice (stubDevice st) { timing := .events, flushAt := 8 } do
    for _ in [0:20] do stage .phase "p" true (pure ())
  let s ← st.get
  expect s!"stub marks: {s.next - 1} taken, {s.live.size} live, {s.resolutions} resolutions, \
      {(profilerSpans c "anchor").length} anchors, {(profilerSpans c "flush").length} flushes"
    (s.next == 42 && s.live.isEmpty && (profilerSpans c "anchor").length == 1 &&
      s.anchors.length == 1 && anchoredApart c s.anchors &&
      (profilerSpans c "flush").length == 5 && s.resolutions == 6 && c.devices.size == 20 &&
      c.issues.isEmpty && conserved c)
  -- A device switch: each device is anchored once, in its own span, before its first mark.
  let st ← IO.mkRef ({} : Stub)
  let c ← onDevice (stubDevice st) { timing := .events, flushAt := 1000 } do
    for i in [0:6] do
      st.modify fun s => { s with device := i % 2 }
      stage .phase "p" true (pure ())
  let s ← st.get
  expect s!"two devices: {(profilerSpans c "anchor").length} anchors, {s.anchors.length} idle marks"
    (c.devices.size == 6 && s.live.isEmpty && c.issues.isEmpty &&
      (profilerSpans c "anchor").length == 2 && s.anchors.length == 2 && anchoredApart c s.anchors)
  -- Dropped marks on an attached thread are counted on that thread; with the anchor's mark
  -- dropped, each of the stage's two marks tries the anchor again and takes no mark.
  let st ← IO.mkRef ({} : Stub)
  let c ← onDevice (stubDevice st (drop := true)) { timing := .events } do
    scope (key "parent") do
      let some p ← current | throw (IO.userError "no current span")
      let task ← IO.asTask (prio := .dedicated) <| attach p do
        stage .phase "q" true (pure ())
        IO.getTID
      discard <| IO.ofExcept (← IO.wait task)
  expect s!"dropped on an attached thread: {repr c.issues}" ((c.issues.any fun
    | .untimed _ 2 => true
    | _ => false) && (← st.get).dropped == 2 && (profilerSpans c "anchor").length == 2)
  -- Stamps without drift correction are an issue.
  let st ← IO.mkRef ({} : Stub)
  let c ← onDevice (stubDevice st (corrected := false)) { timing := .events } do
    stage .phase "p" true (pure ())
  expect s!"uncorrected stamps: {repr c.issues}" (c.issues.any fun
    | .uncorrected _ 2 => true
    | _ => false)
  -- Native calls are taken once they hold `flushAt` marks: spans of 0, 1 and 2 calls in turn,
  -- 12 calls in all, are taken after 3, 6, 9 and 12 calls, and the anchor comes first.
  let st ← IO.mkRef ({} : Stub)
  let c ← onDevice (stubDevice st) { timing := .events .native, flushAt := 4 } do
    for i in [0:12] do backward i "b" (runCalls st (i % 3)) (device := true)
  let s ← st.get
  expect s!"native calls taken early: {(profilerSpans c "calls").length} early, {s.taken} in all, \
      at most {s.peak} waiting"
    ((profilerSpans c "calls").length == 4 && s.taken == 5 && s.peak ≤ 3 &&
      (profilerSpans c "anchor").length == 1 && anchoredApart c s.anchors)
  -- Linear cost: twice the stages take at most 2.5 times the heartbeats (`spanCost`).
  let costOf (n : Nat) : IO (Nat × Nat) := do
    let st ← IO.mkRef ({} : Stub)
    let h ← IO.getNumHeartbeats
    let start ← IO.monoNanosNow
    discard <| onDevice (stubDevice st) { timing := .events } (limit := 4 * n) do
      for _ in [0:n] do stage .phase "p" true (pure ())
    let took := (← IO.monoNanosNow) - start
    pure ((← IO.getNumHeartbeats) - h, took)
  let (small, t₁) ← costOf 25000
  let (large, t₂) ← costOf 50000
  expect s!"stages with marks in linear cost: {small} heartbeats for 25000, {large} for 50000"
    (small > 0 && 2 * large ≤ 5 * small)
  IO.println s!"profiler marks: {small / 25000} heartbeats and {t₁ / 25000} ns per marked stage \
    over 25000, {large / 50000} and {t₂ / 50000} over 50000"

/-- The program `profiler_alone` (`TorchLeanTest.Profiler.Alone`) runs and reports its capture: the
profiler works in a program that links none of TorchLean's native code but its own. -/
def runAlone : IO Unit := do
  let exe ← Harness.Process.executable "profiler_alone" "TORCHLEAN_PROFILER_ALONE"
  let out ← Harness.Process.runChecked "profiler_alone" exe #[]
  expect s!"profiler_alone printed {out.stdout}"
    ((out.stdout.splitOn "profiler alone: 2 threads").length > 1)
  IO.println out.stdout.trimAsciiEnd.toString

/-- Counters are reported outside the children as time is (`selfCounters`), and over whole events
as totals; a node's forward spans are forgotten (`forget`); `inModule` gives a row per module. -/
def runSelf : IO Unit := do
  let parent := event "step" 5 0 ⟨0, 100⟩ (kind := .step)
    (counters := [(.launches, 10), (.peakAllocatedBytes, 7)])
  let child := event "forward" 5 1 ⟨10, 50⟩ (parent := some 0) (kind := .phase)
    (counters := [(.launches, 4), (.peakAllocatedBytes, 9)])
  let ss := samples [parent, child]
  let s := summarize id ss
  expect s!"self counters {repr (ss.map (·.counters))}"
    (ss.map (·.counters) == [[(.launches, 6), (.peakAllocatedBytes, 7)],
      [(.launches, 4), (.peakAllocatedBytes, 9)]] &&
      ss.map (·.totalCounters) == [parent.counters, child.counters] &&
      s.totals.counters .launches == some 10 && s.totals.totalCounters .launches == some 14 &&
      s.check matches .ok ())
  let ((), c) ← captured do
    let _ ← scope (key "mm") (pure 3) (node := some)
    forget
    backward 3 "mm" (pure ())
  expect "forgotten forward spans" ((named c "mm").all (·.link == none))
  let ((), reports) ← run {} do
    inModule "encoder" (scope (key "block") (pure ()))
    inModule "decoder" do
      inModule "head" (scope (key "block") (pure ()))
      scope (key "block") (pure ())
  let rows := (reports.toList.flatMap (·.summary.rows)).map (·.key.tags.lookup .module)
  expect s!"rows per module {rows}" (rows.length == 3 &&
    (rows.filterMap id).mergeSort (fun a b => decide (a ≤ b)) == ["decoder", "encoder", "head"])
  IO.println "profiler self counters, forgotten nodes and rows per module"

#guard (Key.label { kind := .backward, name := "mm", tags := [(.device, "cpu")] }) ==
  "backward mm [device=cpu]"

-- The environment's settings.
#guard (Config.ofEnv fun _ => none) matches .ok none
#guard ((Config.ofEnv fun
    | "TORCHLEAN_PROFILE_SUMMARY" => some "s" | "TORCHLEAN_PROFILE_MAX_EVENTS" => some " 12 "
    | "TORCHLEAN_PROFILE_PROCESS_NAME" => some "trainer" | _ => none).toOption.join.map
      fun c => (c.output?.map (·.toString), c.summary?.map (·.toString), c.limit,
        c.processName)) == some (none, some "s", 12, "trainer")
#guard ((Config.ofEnv fun
    | "TORCHLEAN_PROFILE" => some "p" | "TORCHLEAN_PROFILE_MAX_EVENTS" => some "many"
    | _ => none) matches .error _)
#guard (Config.ofEnv fun | "TORCHLEAN_PROFILE" => some "  " | _ => none) matches .ok none

/-- The checks of the profiler's recorder, analysis, schedules, comparisons, captures, exports
and runs. -/
def run : IO Unit := do
  runGenerated
  runAnalysis
  runSchedules
  runCompare
  runLogs
  runCosts
  runScopes
  runHooks
  runThreads
  runExport
  runRoute
  runRuns
  runDevice
  runStub
  runAlone
  runSelf

end TorchLeanTest.Profiler

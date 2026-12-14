/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Analysis
public import Std.Data.TreeMap
public import Std.Data.TreeSet
import Std.Async.Process

/-!
# Profiler Capture

The runtime of TorchLean's profiler: which threads record, where their spans go, and the calls
that create spans. It runs in any Lean program. Its only native code is a thread's cached id and
its thread-local cell (`csrc/cpu/profiler_thread.c`, built as the lakefile's
`torchlean_profiler_thread`, which every executable importing a module of `TorchLean.NN` links).
Device timing goes through a `Device`, a structure of hooks installed by the library that runs
the device work (`Device.install`). TorchLean's LibTorch layer, `TorchLean.Profiler.libTorch`,
installs its hooks when it is imported; without any hooks, spans on a device session measure host
time only. The test program `profiler_alone` imports only the profiler's modules and runs a
capture on two threads.

## The log of a thread

`Log κ` is the recorder of one thread as the runtime stores it: the pure `Thread κ` of
`TorchLean.Profiler.Thread`, with each finished event moved into a list after every call. The
reason is Lean's memory model. Lean updates an array in place only when it holds the only
reference to it, and a value stored in a reference that two threads can reach is marked as shared
and never counts as uniquely referenced. The event array of a `Thread` kept in such a reference
would therefore be copied at every finish, and a capture would take time quadratic in its number
of spans. Prepending to a list takes constant time whether or not it is shared.
`Log.toThread_apply` states that the log after any call, converted back with `Log.toThread`, is the
thread after the same call, so the theorems of `Thread` hold for what the runtime records
(`Log.toThread_foldl` and `Log.invariant_foldl`, from `Thread.apply_prepend`: a call never reads
the finished events, it only appends to them). These hold for every key type and every sequence of
calls.

## Captures

`Capture.start limit` starts a capture on the calling thread, and `Capture.stop`, called on the
same thread, ends it; `capture limit action` runs `action` between the two. A capture records the
spans of the threads registered with it: the thread that started it, and every thread running
inside `attach`. Other threads record nothing, so captures started on two different threads are
independent. A `capture` on a thread that already records adds its spans to the outer capture and
returns no capture of its own. `Capture.stop` returns each thread's recorder (as a `Thread`, via
`Log.toThread`, so `Thread.Invariant` holds for each), the issues of `Thread.issues` together with
the meter failures and the device-timing issues, the device time of each event that has one, and
the process's user and system CPU time and peak resident set size from `getrusage`. The action's
error is returned rather than thrown, so the caller decides what to do with the capture of a
failed action.

- `scope key action` records `action` as a span with key `key`, whose tags are merged with those
  of the enclosing `within` calls (`Tags.merge`; the span's own tags take precedence). A `Meter`
  can run around the span: its `start` before the start reading, its `stop` before the stop
  reading (inside the span, so it can act as a fence), and its `read` after the stop reading (its
  counters go into the event). A meter failure becomes an `Issue.meter` and never replaces the
  action's result or error. `node` names the tape node the action produced. `measure key action`
  records the same span and also returns the host nanoseconds it took (the length of its event
  when the event is stored), for programs that print their own timings.
- `backward id name action` records the backward pass of tape node `id`. Its event links to the
  last stored span of the same thread that produced node `id` since the thread last called
  `forget`; this link is the forward-to-backward flow in the trace. A recording that reuses node
  ids replaces the earlier links, and `forget` (called when a session resets its tape) removes them
  all, so flows never cross recordings. The CUDA backward sweep (`LibTorch.Tape.backwardSparse`)
  and the CPU session's dense sweep (`Session.backwardDenseAll`) run each node's pullback inside
  such a span, and `Settings.backward` turns these spans off.
- `within tags action` adds the tags `tags` to the spans of `action`, and `inModule name action`
  adds the tag `module` (`Dim.module`), so that rows can be grouped by part of a program.
- `stage kind name device action` is an automatic span of TorchLean's training code: a step, a
  phase of a step or a replay region. On a device session the capture's `Settings.meter` runs
  around it (under `Profiler.run`, the allocator deltas and native-work counts).
  `Settings.ops` and `Settings.backward` turn off the operator spans (`Profiler.op`, in the
  LibTorch layer) and the backward spans.
  `annotate kind tags` attaches tags to the innermost open span of kind `kind`, for facts known
  only after part of the span has run; its event carries them in `Event.Tail.tags`, and
  `Event.settle` merges them into its key. `recording wants` says whether the calling thread
  records into a capture whose settings satisfy `wants`.
- `count counters` puts counter readings on the calling thread's counter track at the current
  time (a `CounterEvent`), for readings that belong to an instant rather than to a span.
- `current` is the innermost open span of the calling thread, or the span it is attached under.
  `attach parent action` records the spans of `action`, on whichever thread runs it, into the
  capture of `parent`, with `parent` as the link of its root spans.

## Device time

On a device session, spans measure device time as `Settings.timing` says (`DeviceTiming`).
Under `events`, a span takes a device mark (`Device.mark`) after its start reading and another
before its stop reading, so in stream order its marks enclose those of its children. Step, phase
and region spans always take marks (`Granularity.phase`); operator and backward spans take them
too under `Granularity.op`. Under `Granularity.native`, operator and backward spans instead set a
native scope (`Device.setScope`), so that the device's library times each native call they run.
The span's device interval is then the hull of its native calls, with their number in
`nativeCalls` and the length of the union of their intervals in `nativeNs`.

Marks are timed relative to an anchor, which the device's library takes when a device is marked
while none of its marks is outstanding; taking it waits for the device. To keep that wait out of
every other span's self time, a recorder anchors each device before it first marks it or times
native calls on it (`Slot.anchor`). Whenever the device that the thread's next mark goes to
(`Device.current`) has no mark held by the recorder, the recorder takes a mark inside a span of
its own (kind `profiler`, named `anchor`) and holds it unresolved until the capture stops, which
keeps the anchor alive. If that mark could not be taken, the device is tried again at the next
mark, and spans that would mark it take no mark until then. Marks stay outstanding until the
capture stops, and `Capture.stop` resolves them all. A thread that holds `Settings.flushAt` marks
resolves them early, and a thread whose native calls hold `flushAt` marks collects those calls
early. Both wait for the device, and both run in a `profiler` span (`flush`, `calls`), so the
time they take is never counted in another span's self time. Each resolution also gives the device
a new anchor for the marks taken after it (LibTorch's closing reference, `LibTorch.Timing.resolve`).
Elapsed times are therefore measured from the latest resolution, and the part of a reading's error
that grows with elapsed time grows with the time since that resolution, not with the length of
the capture. Under `sync`, the device is synchronized before the stop reading of step, phase and
region spans, whose host time is then the completion latency. A mark taken after its capture
stopped is resolved immediately, so every mark is resolved exactly once. A mark the device dropped
is counted immediately on the thread that took it, attached threads included. Device readings are
measurements; `TorchLean.Profiler.Analysis` proves how they are aggregated, not that they are
accurate.

## Cost

When no capture is in progress in the process, `scope`, `backward`, `stage`, `within`, `count`,
`annotate`, `forget` and `attach` read one reference and run their action. During a capture, each
call looks up the calling thread in the registry by its id, which is cached in thread-local
storage (`threadId`). The registry is an immutable map that only `Capture.start`, `Capture.stop`
and `attach` replace, and the call updates the thread's own recorder in constant time. The thread
that started a capture keeps its recorder in its own cell (`Local`), which no other thread can
reach, so Lean updates it in place; an attached thread's recorder lives in a reference that the
stopping thread reads, and is copied at each update. A span whose meter is idle (`Meter.none`)
runs no meter code at all. Readings come from `IO.monoNanosNow` and `IO.getNumHeartbeats`. That
they are a monotonic clock and the heartbeats of one thread is a property of the runtime, and the
recorder relies on neither: it clamps and counts readings that run backward. A span's heartbeats
include the profiler's own allocations made while the span is open: recording its start, its
device marks and the finishes of its children.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-! ## The log of a thread -/

section Log

variable {κ : Type}

/-- A call on the recorder commutes with putting finished events in front of its own: it never
reads them, it only appends one. -/
theorem Thread.apply_prepend (t : Thread κ) (es : Array (Event κ)) (o : Thread.Call κ) :
    ({ t with events := es ++ t.events } : Thread κ).apply o =
      { t.apply o with events := es ++ (t.apply o).events } := by
  cases o with
  | begin key now beats link => rfl
  | finish now beats tail =>
    simp only [Thread.apply, Thread.finish]
    split
    · rfl
    · split <;> simp only [Array.append_push]

/-- The recorder of one thread as the runtime keeps it: `done` holds the finished events, the
last one first, and `thread` the rest of the recorder. -/
structure Log (κ : Type) where
  /-- The finished events moved out of `thread`, the last one first. -/
  done : List (Event κ) := []
  /-- The open spans and the counts. -/
  thread : Thread κ

namespace Log

/-- The log of thread `id` with nothing recorded, storing spans with an index below `limit`. -/
def empty (id : UInt64) (limit : Nat) : Log κ := { thread := .empty id limit }

/-- The recorder the log stands for: its events are those of `done`, oldest first, then those
still in `thread`. -/
def toThread (l : Log κ) : Thread κ :=
  { l.thread with events := l.done.reverse.toArray ++ l.thread.events }

/-- Run one call on the log, then move the event it finished, if any, into `done`. -/
def apply (l : Log κ) (o : Thread.Call κ) : Log κ :=
  let t := l.thread.apply o
  { done := t.events.foldl (fun d e => e :: d) l.done, thread := { t with events := #[] } }

/-- Moving the events `es` onto `d` one by one and reading the list back oldest first gives `d`
oldest first, then `es`. -/
theorem reverse_foldl_cons (es : Array (Event κ)) (d : List (Event κ)) :
    (es.foldl (fun d e => e :: d) d).reverse.toArray = d.reverse.toArray ++ es := by
  rw [← Array.foldl_toList]
  have : ∀ (xs : List (Event κ)) (d : List (Event κ)),
      xs.foldl (fun d e => e :: d) d = xs.reverse ++ d := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih => intro d; simp [ih]
  rw [this]
  simp

/-- The empty log stands for the empty thread. -/
theorem toThread_empty (id : UInt64) (limit : Nat) :
    (empty id limit : Log κ).toThread = Thread.empty id limit := by
  simp [toThread, empty, Thread.empty]

/-- The log after a call stands for the thread after the same call. -/
theorem toThread_apply (l : Log κ) (o : Thread.Call κ) :
    (l.apply o).toThread = l.toThread.apply o := by
  simp only [toThread, apply, Thread.apply_prepend, reverse_foldl_cons, Array.append_empty]

/-- The log after any sequence of calls stands for the thread after the same calls. -/
theorem toThread_foldl (l : Log κ) (ops : List (Thread.Call κ)) :
    (ops.foldl apply l).toThread = ops.foldl Thread.apply l.toThread := by
  induction ops generalizing l with
  | nil => rfl
  | cons o ops ih => simp [List.foldl, ih, toThread_apply]

/-- What the runtime records keeps `Thread.Invariant`, whatever the calls, so `Thread.wellNested`,
`Thread.childTime_eq`, `Thread.sum_self` and the other consequences hold for it. -/
theorem invariant_foldl (id : UInt64) (limit : Nat) (ops : List (Thread.Call κ)) :
    (ops.foldl apply (empty id limit)).toThread.Invariant := by
  rw [toThread_foldl, toThread_empty]
  exact Thread.invariant_foldl (Thread.invariant_empty id limit) ops

end Log

end Log

/-! ## Meters and devices -/

/-- The parts of a meter that run after it has started before a span: `stop`, run before the
span's stop reading and so inside the span (a fence for asynchronous work, such as waiting for a
device), and `read`, run after the stop reading, whose counters go into the event. -/
structure Meter.Started where
  /-- Runs before the stop reading. -/
  stop : IO Unit := pure ()
  /-- Runs after the stop reading; its counters go into the event. -/
  read : IO Counters := pure []

/-- Work done around a span: `start` runs before its start reading and returns the parts that run
at its end.
Neither `start` nor `read` is part of the span's time or heartbeats. A failure of any part is
reported as an `Issue.meter`. A span skips an `idle` meter, which does nothing. -/
structure Meter where
  /-- Runs before the start reading. -/
  start : IO Meter.Started
  /-- Whether the meter does nothing (`Meter.none`), so that a span need not run it. -/
  idle : Bool := false

namespace Meter

/-- The meter that does nothing. -/
def none : Meter := { start := pure {}, idle := true }

instance : Inhabited Meter := ⟨none⟩

/-- `outer` around `inner` as one meter: `inner` starts after `outer` and stops and reads before
it, so `inner`'s counts leave out `outer`'s own work; the counters are `outer`'s, then `inner`'s.
Around an idle meter it is the other one. -/
def around (outer inner : Meter) : Meter :=
  if outer.idle then inner else if inner.idle then outer else
  { start := do
      let o ← outer.start
      let i ← inner.start
      pure { stop := do i.stop; o.stop
             read := do let counts ← i.read; return (← o.read) ++ counts } }

/-- The meter that runs `stop` before a span's stop reading: a fence. -/
def fence (stop : IO Unit) : Meter := { start := pure { stop } }

/-- The failure of the part `part` of a meter, labelled, if it failed. -/
def failure {β : Type} (part : String) : Except IO.Error β → List String
  | .error e => [s!"{part}: {e}"]
  | .ok _ => []

/-- The failures of a meter's three parts, each labelled. -/
def errors {σ : Type} (start : Except IO.Error σ) (stop : Except IO.Error Unit)
    (read : Except IO.Error Counters) : List String :=
  failure "start" start ++ failure "stop" stop ++ failure "read" read

end Meter

/-- When a device reached a mark, on the host clock of `IO.monoNanosNow`, as the device's library
reads it: the device, the time, and `error`, the library's bound on the distance from `time` to
the true time. `corrected` says that the reading corrects the drift of the device
clock against the host clock; when it does not, `error` leaves that drift out, and the capture
reports the reading (`Issue.uncorrected`). -/
structure Stamp where
  /-- The device that reached the mark. -/
  device : UInt32
  /-- When it reached the mark, in nanoseconds of `IO.monoNanosNow`. -/
  time : Nat
  /-- The bound, in nanoseconds, on the distance from `time` to the true time. -/
  error : Nat
  /-- Whether the drift of the device clock is corrected, and so inside `error`. -/
  corrected : Bool := true
  deriving DecidableEq, Repr

/-- One native call that ran while a native scope was set on its thread (`Device.setScope`): the
scope, and the stamps at its start and its end, `none` where the device returned no time. -/
structure NativeCall where
  /-- The scope set on the thread while the call ran. -/
  scope : UInt64
  /-- The stamp at its start. -/
  start : Option Stamp
  /-- The stamp at its end. -/
  stop : Option Stamp
  deriving DecidableEq, Repr

/-- The hooks through which a capture times a device and reads its counters, supplied by the
library that runs the device work. Each field's default does nothing, so `{}` is the device of a
program that runs no device work, under which device spans measure host time only. TorchLean's
LibTorch layer installs its own (`TorchLean.Profiler.libTorch`); another library installs its
hooks with `Device.install`. -/
structure Device where
  /-- Record a mark on the calling thread's current device, after the work queued there so far, and
  return its id; `0` when none is taken (no device, or where marks are not allowed, such as while a
  stream captures) or when it was dropped, which `dropped` then counts. -/
  mark : IO UInt64 := pure 0
  /-- The device of the mark with id `id`. -/
  deviceOf : UInt64 → UInt32 := fun _ => 0
  /-- The device the calling thread's next mark goes to, as `deviceOf` names it. -/
  current : IO UInt32 := pure 0
  /-- Wait for the marks `ids`, return each one's stamp in order, and free them; `none` for an id
  that is not an outstanding mark or for which the device returned no time. -/
  resolve : Array UInt64 → IO (Array (Option Stamp)) := fun ids => pure (ids.map fun _ => none)
  /-- Set the calling thread's native scope, `0` for none, and return the one it replaces. While a
  scope is set, the library records each native call the thread runs (`NativeCall`). -/
  setScope : UInt64 → IO UInt64 := fun _ => pure 0
  /-- Take the native calls recorded under the scopes whose upper 32 bits are `owner`, resolving
  their marks. -/
  calls : UInt32 → IO (Array NativeCall) := fun _ => pure #[]
  /-- The calling thread's count of marks and native calls that could not be recorded. -/
  dropped : IO Nat := pure 0
  /-- A count of the calling thread's native calls that never decreases and grows by at least one
  for each call recorded under its scopes, by which a capture takes the calls early. -/
  callsRun : IO Nat := pure 0
  /-- Wait for the work queued on the calling thread's current device (`DeviceTiming.sync`). -/
  synchronize : IO Unit := pure ()
  /-- The meter of the device's memory around stage spans (`Config.memory`). -/
  memory : Meter := .none
  /-- The meter of the device's counts of native work around stage spans (`Config.counters`). -/
  counters : Meter := .none
  /-- A description of the devices with the indices `used`, written into summaries so that
  `profile compare` rejects a comparison of runs on different devices; `""` for none. -/
  describe : List Nat → IO String := fun _ => pure ""

instance : Inhabited Device := ⟨{}⟩

/-- The device hooks in use, `{}` until a library installs its own. -/
initialize Device.installed : IO.Ref Device ← IO.mkRef {}

/-- Install `d` as the device of the captures that start from now on. -/
def Device.install (d : Device) : IO Unit := Device.installed.set d

/-! ## Recorders -/

/-- What one thread records into a capture. -/
structure Recorder where
  /-- The id of the capture it records into. -/
  capture : Nat := 0
  /-- Its spans and events. -/
  log : Log Key
  /-- The tags its spans inherit, from `within`. -/
  tags : Tags := []
  /-- The span of another thread that its root spans run under, from `attach`. -/
  link : Option (UInt64 × Nat) := none
  /-- For each tape node, the index of the last stored span that produced it since `forget`. -/
  forward : Std.TreeMap Nat Nat := {}
  /-- The meter failures, the last one first. -/
  issues : List Issue := []
  /-- The counter readings of `count`, with their host clock readings, the last one first. -/
  counterEvents : List (Nat × Counters) := []
  /-- For each open span given tags by `annotate`, those tags, added when it finishes. -/
  late : Std.TreeMap Nat Tags := {}
  /-- The device marks its spans took that are not resolved yet. A tree, not an array: an
  attached thread's recorder lives in a reference that other threads reach, so its values are
  never uniquely referenced, and a push onto an array here would copy the whole array, where an
  insertion into a tree copies one path. -/
  marks : Std.TreeSet UInt64 := {}
  /-- For each device it anchored, the mark it took for the anchor (`Slot.anchor`), which is
  resolved only when the capture stops, so that the device keeps an anchor. -/
  holds : Std.TreeMap UInt32 UInt64 := {}
  /-- The stamps of the marks resolved before the capture stopped (`Settings.flushAt`). -/
  stamps : Std.TreeMap UInt64 Stamp := {}
  /-- The native calls taken before the capture stopped, the last batch first. -/
  calls : List (Array NativeCall) := []
  /-- The device's count of native calls run on its thread (`Device.callsRun`) when they were
  last taken. -/
  callsBase : Nat := 0
  /-- The owner of its native scopes (`Device.calls`), 0 when it times no native call. -/
  owner : UInt32 := 0
  /-- The device's count of dropped marks on its thread when it last counted them. -/
  droppedBase : Nat := 0
  /-- The marks and native calls of its spans that were dropped or failed. -/
  dropped : Nat := 0
  /-- Whether its capture has stopped: a mark taken afterwards is resolved at once. -/
  closed : Bool := false

namespace Recorder

/-- The index of the innermost open span. -/
def top (r : Recorder) : Option Nat := r.log.thread.stack.head?.map Span.index

/-- `r` after a span with key `key` begins at the readings `now` and `beats`. The key takes the
inherited tags of the dimensions it does not tag itself. The span links to the forward span of
node `flow` when there is one, and otherwise, when it is a root span, to the attached span. -/
def begin (r : Recorder) (key : Key) (now beats : Nat) (flow : Option Nat) : Recorder :=
  let key := if r.tags.isEmpty then key else { key with tags := key.tags.merge r.tags }
  let link := (flow.bind r.forward.get?).map (r.log.thread.id, ·) <|>
    if r.log.thread.stack.isEmpty then r.link else none
  { r with log := r.log.apply (.begin key now beats link) }

/-- `r` after its innermost span finishes at the readings `now` and `beats` with the caller's
fields `tail`, where `errors` are its meter's failures. The tags `annotate` gave the span join
those of `tail`, which win. When `forward` holds and `tail` names a node, the span becomes that
node's forward span if it is stored, and the node has none if not. -/
def finish (r : Recorder) (now beats : Nat) (tail : Event.Tail) (forward : Bool)
    (errors : List String) : Recorder :=
  match r.top with
  | none => { r with log := r.log.apply (.finish now beats tail) }
  | some i =>
    let tail := match r.late.get? i with
      | some tags => { tail with tags := tail.tags.merge tags }
      | none => tail
    { r with
      log := r.log.apply (.finish now beats tail)
      late := r.late.erase i
      forward := match forward, tail.node with
        | true, some n => if i < r.log.thread.limit then r.forward.insert n i else r.forward.erase n
        | _, _ => r.forward
      issues := errors.foldl (fun is m => .meter r.log.thread.id i m :: is) r.issues }

/-- `r` with the tags `tags` given to its innermost open span of kind `kind`, if it has one, to
be added when the span finishes; later tags win. -/
def annotate (r : Recorder) (kind : Kind) (tags : Tags) : Recorder :=
  match r.log.thread.stack.find? (·.key.kind == kind) with
  | none => r
  | some s => { r with late := r.late.insert s.index (tags.merge ((r.late.get? s.index).getD [])) }

end Recorder

/-! ## The registry -/

/-- Which spans of a device session take device marks under `DeviceTiming.events`. -/
inductive Granularity
  /-- Step, phase and region spans. -/
  | phase
  /-- Step, phase and region spans, and operator and backward spans. -/
  | op
  /-- Step, phase and region spans, and each native call of operator and backward spans. -/
  | native
  deriving DecidableEq, Repr

/-- How the spans of a device session measure device time. -/
inductive DeviceTiming
  /-- Host clocks only: on a device session they measure the host's launch time. -/
  | host
  /-- Timed marks on the device around the spans that `per` names, resolved when the capture
  stops. -/
  | events (per : Granularity := .phase)
  /-- A synchronization of the device before the stop reading of step, phase and region spans,
  whose host time is then completion latency. It serializes the host and the device. -/
  | sync
  deriving DecidableEq, Repr

namespace DeviceTiming

/-- Whether step, phase and region spans take marks. -/
def phases : DeviceTiming → Bool
  | .events _ => true
  | _ => false

/-- Whether operator and backward spans take marks. -/
def ops : DeviceTiming → Bool
  | .events .op => true
  | _ => false

/-- Whether operator and backward spans time their native calls. -/
def native : DeviceTiming → Bool
  | .events .native => true
  | _ => false

/-- The timing's name in summaries: `host`, `events-phase`, `events-op`, `events-native` or
`sync`. -/
def name : DeviceTiming → String
  | .host => "host"
  | .events .phase => "events-phase"
  | .events .op => "events-op"
  | .events .native => "events-native"
  | .sync => "sync"

end DeviceTiming

/-- What the automatic spans of TorchLean record into a capture (`stage`, `backward` and the
operator spans). -/
structure Settings where
  /-- One span per operator. -/
  ops : Bool := true
  /-- One span per node of a backward sweep (`backward`). -/
  backward : Bool := true
  /-- The shapes of an operator's ports in its key (`Dim.shapes`), as `record_shapes` does. -/
  shapes : Bool := true
  /-- The meter around the stage spans of a device session: the allocator deltas and native
  counts of `Profiler.run`'s `memory` and `counters`. -/
  meter : Meter := .none
  /-- How the spans of a device session measure device time. -/
  timing : DeviceTiming := .host
  /-- The marks of its spans a thread holds before it resolves them early, in a `profiler` span
  named `flush`, and the marks of its native calls (two per call, counted by `Device.callsRun`)
  before it takes them early, in one named `calls`. A thread then holds at most `flushAt` marks
  of each kind beyond those of one span; the default is a quarter of LibTorch's `2 ^ 16` marks
  per device and `2 ^ 16` native-call records. -/
  flushAt : Nat := 16384

/-- A capture in progress: its id, the thread that started it, the event limit of each of its
threads, what its automatic spans record, the device it times, the recorders of the threads that
recorded into it, and the process's resource usage when it started. -/
structure Capture where
  /-- The id, unique in the process. -/
  id : Nat
  /-- The thread that started it. -/
  owner : UInt64
  /-- Each thread stores spans with an index below `limit`. -/
  limit : Nat
  /-- What its automatic spans record. -/
  settings : Settings := {}
  /-- The device hooks installed when it started (`Device.installed`). -/
  device : Device := {}
  /-- The recorder of each thread attached to it (`attach`), by thread id; that of the thread
  that started it is in that thread's cell (`Local`). -/
  threads : IO.Ref (Std.HashMap UInt64 (IO.Ref Recorder))
  /-- User and system CPU milliseconds and peak resident kilobytes at the start, from `usage`. -/
  before : Option (Nat × Nat × Nat)

/-- Where a registered thread records. -/
structure Slot where
  /-- The capture. -/
  capture : Capture
  /-- The thread's recorder in it: a reference that the thread stopping the capture reads, for a
  thread attached to it, or `none` for the recorder in the cell of the thread that started it
  (`Local`). -/
  recorder : Option (IO.Ref Recorder) := none

/-- Whether a capture is in progress in the process: a counter of the captures in progress in an
atomic word of `csrc/cpu/profiler_thread.c`, which every recorded operator and backward span reads.
A plain read of a word, where a shared `IO.Ref` makes each reader take the value out with an
atomic exchange and spin while another thread holds it, so threads that record on several devices
at once would wait for one another at every operator. -/
@[extern "torchlean_profiler_active"]
opaque anyActive : BaseIO Bool

/-- Count one more capture in progress (`up`), or one less. Only `Capture.start`, after it registers
a capture, and `Capture.stop`, after it removes one from the registry, call it, so the word counts
the captures the registry holds. -/
@[extern "torchlean_profiler_count"]
opaque countActive (up : Bool) : BaseIO Unit

/-- The threads that record, by thread id, and where. Only `Capture.start`, `Capture.stop` and
`attach` replace it. -/
initialize registry : IO.Ref (Std.HashMap UInt64 Slot) ← IO.mkRef {}

/-- The id of the next capture. -/
initialize nextCapture : IO.Ref Nat ← IO.mkRef 0

/-- The number of recorders that were given a native-scope owner. -/
initialize nextOwner : IO.Ref Nat ← IO.mkRef 0

/-- The result of `action`, or `fallback` when it fails: how the runtime reads a device's hooks,
whose failures never replace a span's result. -/
def attempt {α : Type} (fallback : α) (action : IO α) : BaseIO α :=
  action.catchExceptions fun _ => pure fallback

/-- A new recorder of thread `tid` in the capture `c`. Its baselines are the device's counts, on
the calling thread, of dropped marks (when the capture's timing takes marks) and of native calls
(when it times native calls). It is given an owner of native scopes only when its first span runs
in one (`spanIn`), so a thread that times no native call, a CPU thread for example, never takes
one. -/
def Recorder.fresh (tid : UInt64) (c : Capture) : IO Recorder := do
  let droppedBase ← if c.settings.timing.phases then c.device.dropped else pure 0
  let callsBase ← if c.settings.timing.native then c.device.callsRun else pure 0
  pure { capture := c.id, log := .empty tid c.limit, droppedBase, callsBase }

/-- `r` updated with `now`, the device's count of dropped marks on its thread: the increase over
`droppedBase` is added to `dropped`, and `droppedBase` advances to `now`. -/
def Recorder.addDropped (r : Recorder) (now : Nat) : Recorder :=
  { r with dropped := r.dropped + (now - r.droppedBase), droppedBase := max now r.droppedBase }

/-- The calling thread's id, the value of `IO.getTID`, read once per thread and kept in its
thread-local storage (`csrc/cpu/profiler_thread.c`), since `IO.getTID` is a system call on
Linux. -/
@[extern "torchlean_thread_id"]
opaque threadId : BaseIO UInt64

/-- The recorder of the calling thread's cell, which it holds while it runs a capture that it
started: taken out, so that the cell is empty until `Local.put`. A value only one thread reaches is
never marked as shared, so Lean updates a recorder there in place, where a recorder in a reference
that other threads reach would be copied at every update. -/
@[extern "torchlean_thread_cell_take"]
opaque Local.take : BaseIO (Option Recorder)

/-- Put `r` into the calling thread's cell, releasing what it held. -/
@[extern "torchlean_thread_cell_put"]
opaque Local.put (r : Option Recorder) : BaseIO Unit

/-- The recorder seen once a capture has stopped: it records no span, and a mark taken through it
is resolved at once. -/
def Recorder.closedOne : Recorder := { log := .empty 0 0, closed := true }

/-- Apply `f` to the recorder of `slot` and return the first component of its result. The
recorder is the reference of an attached thread, or the calling thread's cell when that holds the
recorder of `slot`'s capture. Once the
capture has stopped, the cell no longer holds it, and `f` sees `Recorder.closedOne` with its change
dropped, as it would see the closed recorder of an attached thread. -/
@[inline] def Slot.modifyGet {β : Type} (slot : Slot) (f : Recorder → β × Recorder) : IO β := do
  match slot.recorder with
  | some ref => ref.modifyGet f
  | none =>
    match ← Local.take with
    | some r =>
      if r.capture == slot.capture.id then
        let (b, r) := f r
        Local.put (some r)
        return b
      else
        Local.put (some r)
        return (f Recorder.closedOne).1
    | none => return (f Recorder.closedOne).1

/-- Apply `f` to the recorder of `slot` (`Slot.modifyGet`). -/
@[inline] def Slot.modify (slot : Slot) (f : Recorder → Recorder) : IO Unit :=
  slot.modifyGet fun r => ((), f r)

/-- The recorder of `slot` (`Slot.modifyGet`). -/
def Slot.get (slot : Slot) : IO Recorder :=
  slot.modifyGet fun r => (r, r)

/-- Add to the dropped count of `slot`'s recorder the marks the device dropped on the calling
thread since the recorder's `droppedBase`. Called on the thread of `slot`; does nothing unless the
capture's timing takes marks. -/
def Slot.countDropped (slot : Slot) : IO Unit := do
  unless slot.capture.settings.timing.phases do return
  let now ← attempt 0 slot.capture.device.dropped
  slot.modify (·.addDropped now)

/-- Where the calling thread records, if it does. -/
def registered : IO (Option Slot) := do
  return (← registry.get)[← threadId]?

/-- Resolve the marks `ids` on the device `d` and return each one's stamp, `none` for all of them
when the device fails. -/
def readMarks (d : Device) (ids : Array UInt64) : BaseIO (Array (Option Stamp)) :=
  attempt (ids.map fun _ => none) (d.resolve ids)

/-- The stamps `stamps` of the marks `ids` added to `known`. -/
def addStamps (known : Std.TreeMap UInt64 Stamp) (ids : Array UInt64)
    (stamps : Array (Option Stamp)) : Std.TreeMap UInt64 Stamp :=
  (ids.zip stamps).foldl (fun t (id, r) => match r with | some r => t.insert id r | none => t)
    known

/-! ## Spans -/

/-- The native scope of span `index` of a recorder whose owner is `owner`: the owner in the upper
32 bits and the index in the lower, or 0 (no scope) without an owner or for an index that does not
fit or will not be stored. -/
def scopeId (owner : UInt32) (index limit : Nat) : UInt64 :=
  if owner == 0 || limit ≤ index || UInt32.size ≤ index then 0
  else (owner.toUInt64 <<< 32) ||| index.toUInt64

mutual

/-- Run `action` as a span with key `key` on the calling thread, which records into `slot`: the
span of every recording call. `flow` is the node whose forward span it links to, and `tail` the
caller's fields of the event, from the action's result when it has one; the meter's counters
come after those of `tail`. It is a forward span when `flow` is `none`. With `marks` it takes a
device mark after its start reading and one before its stop reading (`Slot.mark`), and with
`native` it runs `action` in its native scope (`scopeId`), so that the device times each native
call, after anchoring the device (`Slot.anchor`), taking the calls early once they hold
`Settings.flushAt` marks. -/
partial def spanIn {α : Type} (slot : Slot) (key : Key) (action : IO α) (meter : Meter)
    (flow : Option Nat) (tail : Option α → Event.Tail) (marks native : Bool := false) :
    IO α := do
  let started ← if meter.idle then pure none else some <$> meter.start.toBaseIO
  let beats ← IO.getNumHeartbeats
  let now ← IO.monoNanosNow
  let (index, owner) ← slot.modifyGet fun r =>
    ((r.log.thread.next, r.owner), r.begin key now beats flow)
  let first ← if marks then slot.mark else pure 0
  let device := slot.capture.device
  let owner ← if !native || owner != 0 then pure owner else do
    let fresh ← nextOwner.modifyGet fun n => ((n % (UInt32.size - 1) + 1).toUInt32, n + 1)
    slot.modifyGet fun r =>
      if r.owner != 0 then (r.owner, r) else (fresh, { r with owner := fresh })
  let scope := if native then scopeId owner index slot.capture.limit else 0
  if scope != 0 then discard slot.anchor
  let result ← (if scope == 0 then action else do
    let previous ← device.setScope scope
    tryFinally action (discard <| device.setScope previous)).toBaseIO
  if scope != 0 then
    let run ← attempt 0 device.callsRun
    let (closed, take) ← slot.modifyGet fun r =>
      if slot.capture.settings.flushAt ≤ 2 * (run - r.callsBase) then
        ((r.closed, true), { r with callsBase := run })
      else ((r.closed, false), r)
    -- Calls of a scope that ends after its capture stopped are taken and resolved here.
    if closed then discard <| (device.calls owner).toBaseIO
    else if take then
      slot.wait "calls" do
        let calls ← attempt #[] (device.calls owner)
        slot.modify fun r => { r with calls := calls :: r.calls }
  let last ← if marks then slot.mark else pure 0
  let stopped ← match started with
    | some (.ok s) => s.stop.toBaseIO
    | _ => pure (.ok ())
  let now ← IO.monoNanosNow
  let beats ← IO.getNumHeartbeats
  let read ← match started with
    | some (.ok s) => s.read.toBaseIO
    | _ => pure (.ok [])
  let tail := tail result.toOption
  let counters := match read with | .ok c => c | .error _ => []
  let tail := { tail with
    counters := tail.counters ++ counters
    marks := if first != 0 && last != 0 then some (first, last) else tail.marks }
  let errors := match started with
    | some started => Meter.errors started stopped read
    | none => []
  slot.modify (·.finish now beats tail flow.isNone errors)
  match result with
  | .ok a => pure a
  | .error e => throw e

/-- Run `action`, the profiler's own work that waits for a device, as a span of kind `profiler`
named `name` on the calling thread, which records into `slot`, so that its time is its own row
and never another span's self time. -/
partial def Slot.wait (slot : Slot) (name : String) (action : IO Unit) : IO Unit :=
  spanIn slot { kind := .profiler, name } action .none none (fun _ => {})

/-- Anchor, for the recorder of `slot`, the device that the calling thread's next mark goes to
(`Device.current`), and say whether it is anchored: when the recorder holds no mark of that
device, take one in a `profiler` span named `anchor`, so that the anchor the device's library may
take then, which waits for the device, is in no other span's self time, and hold it until the
capture stops (`Recorder.holds`). A device on which no mark could be taken stays unanchored and is
tried again by the next call. The recorder of a stopped capture needs no anchor. -/
partial def Slot.anchor (slot : Slot) : IO Bool := do
  let device := slot.capture.device
  let target ← attempt 0 device.current
  let ready (r : Recorder) : Bool := r.closed || r.holds.contains target
  if ← slot.modifyGet fun r => (ready r, r) then return true
  slot.wait "anchor" do
    let m ← attempt 0 device.mark
    if m != 0 then slot.modify fun r => { r with holds := r.holds.insert target m }
  slot.modifyGet fun r => (ready r, r)

/-- Take a device mark for a span of the calling thread, which records into `slot`, and keep it
for the capture to resolve. Returns its id, or 0 when no mark was taken: where the device takes
none, on a device that could not be anchored (`Slot.anchor`), or when the device dropped it, which
is counted at once. A mark taken once the capture has stopped is resolved at once, and the result
is 0. When the thread holds `Settings.flushAt` marks, they are resolved now, in a `profiler` span
named `flush`. -/
partial def Slot.mark (slot : Slot) : IO UInt64 := do
  let device := slot.capture.device
  let m ← if ← slot.anchor then attempt 0 device.mark else pure 0
  if m == 0 then
    slot.countDropped
    return 0
  let flushAt := slot.capture.settings.flushAt
  let (kept, flush) ← slot.modifyGet fun r =>
    if r.closed then ((false, #[]), r)
    else
      let marks := r.marks.insert m
      if marks.size ≥ flushAt then ((true, marks.toArray), { r with marks := {} })
      else ((true, #[]), { r with marks })
  if !kept then
    discard <| readMarks device #[m]
    return 0
  unless flush.isEmpty do
    slot.wait "flush" do
      let stamps ← readMarks device flush
      slot.modify fun r => { r with stamps := addStamps r.stamps flush stamps }
  return m

end

/-- `spanIn` on the calling thread's slot, if it records; otherwise `action`. With `device` the
span takes device marks when the capture's `Settings.timing` takes them for steps and phases. -/
def span {α : Type} (key : Key) (action : IO α) (meter : Meter) (flow : Option Nat)
    (tail : Option α → Event.Tail) (device : Bool := false) : IO α := do
  let some slot ← registered | action
  spanIn slot key action meter flow tail (marks := device && slot.capture.settings.timing.phases)

/-- Run `action` as a span with key `key`, with the meter `meter` around it. `node` names the
tape node its result produced, which makes it the forward span of that node, and `step` the
training step it belongs to. `device` says that `action` runs on a device session, whose device
time the span then measures as a phase does. When no capture is in progress this reads one
reference and runs `action`. Lean evaluates arguments first, so in `scope key (pure (f x))` the work
of `f x` is done before the span begins; pure work belongs in
`scope key (IO.lazyPure fun _ => f x)`. -/
@[inline] def scope {α : Type} (key : Key) (action : IO α) (meter : Meter := .none)
    (node : α → Option Nat := fun _ => none) (step : Option Nat := none) (device : Bool := false) :
    IO α := do
  if !(← anyActive) then action
  else span key action meter none (fun r => { node := r.bind node, step }) device

/-- Run `action` as a span with key `key`, as `scope` does, and return its result with the host
nanoseconds it took: the length of the span's stored event, from the clock readings the profile
shows, when the calling thread records it, and otherwise the difference of two clock readings
around `action`. For programs that print their own timings, such as `tree_bench`, so that a
profile of them holds the numbers they print. -/
def measure {α : Type} (key : Key) (action : IO α) : IO (α × Nat) := do
  let start ← IO.monoNanosNow
  let some slot ← (if !(← anyActive) then pure none else registered) | do
    let a ← action
    return (a, (← IO.monoNanosNow) - start)
  let index ← slot.modifyGet fun r => (r.log.thread.next, r)
  let a ← spanIn slot key action .none none (fun _ => {})
  let stop ← IO.monoNanosNow
  let last ← slot.modifyGet fun r => (r.log.done.head?, r)
  return match last with
    | some e => (a, if e.index == index then e.host.length else stop - start)
    | none => (a, stop - start)

/-- Whether the calling thread records into a capture now whose settings satisfy `wants`, so that
`recording (·.backward)` says whether its backward spans are recorded. -/
def recording (wants : Settings → Bool := fun _ => true) : IO Bool := do
  if !(← anyActive) then return false
  return match ← registered with
    | some slot => wants slot.capture.settings
    | none => false

/-- Run `action` as an automatic span of kind `kind` named `name`: a training step (`.step`), a
phase of a step (`.phase`) or a replay region (`.region`), in `step` when it is given. On a device
session (`device`) the capture's `Settings.meter` runs around it and `meter` inside that, and it
measures device time as `Settings.timing` says: marks under `events`, a synchronization of the
device (`Device.synchronize`) before its stop reading under `sync`. Off a device session only
`meter` runs. When no capture is in progress this reads one reference and runs `action`. -/
def stage {α : Type} (kind : Kind) (name : String) (device : Bool) (action : IO α)
    (step : Option Nat := none) (meter : Meter := .none) : IO α := do
  if !(← anyActive) then return ← action
  let some slot ← registered | action
  let settings := slot.capture.settings
  let meter := if device && settings.timing == .sync then
      (Meter.fence slot.capture.device.synchronize).around meter
    else meter
  let meter := if device then settings.meter.around meter else meter
  spanIn slot { kind, name } action meter none (fun _ => { step })
    (marks := device && settings.timing.phases)

/-- Give the innermost open span of kind `kind` on the calling thread the tags `tags`, which its
event gets when it finishes and which win over its key's (`Event.settle`): facts known only once
part of the span ran, such as whether a training step replayed. Does nothing when the thread does
not record or has no such span. -/
def annotate (kind : Kind) (tags : Tags) : IO Unit := do
  if !(← anyActive) then return
  let some slot ← registered | return
  slot.modify (·.annotate kind tags)

/-- Run `action` as the backward span of tape node `id`, whose rule is `name`, linked to the
node's forward span: the span of each node of a backward sweep (`LibTorch.Tape.backwardSparse` on
CUDA and `Tape.backwardDenseAllAround` on the CPU, through `Tape.Sweep.around`). It records only
while the calling thread records into a capture with `Settings.backward`; otherwise this reads one
reference (two while another thread records) and runs `action`. On a device session (`device`) it
measures device time as an operator span does: marks under `Granularity.op`, its native calls
under `Granularity.native`. -/
@[inline] def backward {α : Type} (id : Nat) (name : String) (action : IO α)
    (device : Bool := false) : IO α := do
  if !(← anyActive) then return ← action
  let some slot ← registered | action
  let settings := slot.capture.settings
  if !settings.backward then return ← action
  spanIn slot { kind := .backward, name } action .none (some id) (fun _ => { node := some id })
    (marks := device && settings.timing.ops) (native := device && settings.timing.native)

/-- The backward span of tape node `id`, whose rule is `name`, around a pullback given as a thunk
in `ExceptT ε IO` (`Tape.Sweep.around`): the thunk is applied inside the span (`IO.lazyPure`), so
the work of a pure pullback lifted into `IO`, which is done when it is applied, is part of the
span whatever the compiler does with the arguments. The CPU session's dense sweep runs each node
in it (`Session.backwardDenseAll`). -/
def backwardOf {ε β : Type} (id : Nat) (name : String) (pull : Unit → ExceptT ε IO β) :
    ExceptT ε IO β :=
  ExceptT.mk (backward id name do (← IO.lazyPure pull).run)

/-- Forget the forward spans of the calling thread's tape nodes, so that no later backward span
links to them: for a recording that starts its node ids again, which `Session.resetTape` does.
Does nothing when the thread does not record. -/
def forget : IO Unit := do
  if !(← anyActive) then return
  let some slot ← registered | return
  slot.modify fun r => { r with forward := {} }

/-- Run `action` with `tags` added to the tags its spans inherit; tags `action` sets itself
win. -/
def within {α : Type} (tags : Tags) (action : IO α) : IO α := do
  if !(← anyActive) then return ← action
  let some slot ← registered | action
  let old ← slot.modifyGet fun r => (r.tags, { r with tags := tags.merge r.tags })
  tryFinally action (slot.modify fun r => { r with tags := old })

/-- Run `action` with its spans tagged as running in the part `name` of the program, such as a
layer of a model (`Dim.module`); rows grouped by `.module` then have one row per part. An inner
`inModule` wins. -/
def inModule {α : Type} (name : String) (action : IO α) : IO α :=
  within [(.module, name)] action

/-- The innermost open span of the calling thread, as its thread and index, or the span it is
attached under when none is open; `none` when it does not record. -/
def current : IO (Option (UInt64 × Nat)) := do
  if !(← anyActive) then return none
  let some slot ← registered | return none
  let r ← slot.get
  return match r.top with
    | some i => some (r.log.thread.id, i)
    | none => r.link

/-- Put the counter readings `counters` on the calling thread's counter track at the current
host clock reading, when it records: allocator samples and other readings that belong to a moment
rather than to a span. -/
def count (counters : Counters) : IO Unit := do
  if !(← anyActive) then return
  let some slot ← registered | return
  let now ← IO.monoNanosNow
  slot.modify fun r => { r with counterEvents := (now, counters) :: r.counterEvents }

/-- Run `action` with the calling thread recording into the capture of the span `parent`, and
`parent` as the link of its root spans: for a task that works for that span, on any thread. A
thread that already records into that capture keeps its recorder; one that records into
another capture, or a `parent` whose thread does not record, leaves `action` unrecorded here. -/
def attach {α : Type} (parent : UInt64 × Nat) (action : IO α) : IO α := do
  if !(← anyActive) then return ← action
  let reg ← registry.get
  let some owner := reg[parent.1]? | action
  let tid ← threadId
  let setLink (slot : Slot) (link : Option (UInt64 × Nat)) :=
    slot.modifyGet fun r => (r.link, { r with link })
  match reg[tid]? with
  | some slot =>
    if slot.capture.id != owner.capture.id then return ← action
    let old ← setLink slot (some parent)
    tryFinally action (discard <| setLink slot old)
  | none =>
    let c := owner.capture
    let fresh ← IO.mkRef (← Recorder.fresh tid c)
    let recorder ← c.threads.modifyGet fun m => match m[tid]? with
      | some r => (r, m)
      | none => (fresh, m.insert tid fresh)
    let slot : Slot := { capture := c, recorder := some recorder }
    discard <| setLink slot (some parent)
    if c.settings.timing.phases then
      let base ← c.device.dropped
      recorder.modify fun r => { r with droppedBase := base }
    registry.modify (·.insert tid slot)
    tryFinally action do
      registry.modify fun m =>
        if (m[tid]?.map (·.capture.id)) == some c.id then m.erase tid else m
      discard <| setLink slot none
      slot.countDropped

end Profiler
end TorchLean

end

/-! ## Running a capture -/

public section

namespace TorchLean
namespace Profiler

/-- Counter readings that one thread put on its counter track at one host clock reading
(`count`): a counter event of the trace. -/
structure CounterEvent where
  /-- The thread. -/
  thread : UInt64
  /-- The host clock reading, in nanoseconds. -/
  time : Nat
  /-- The readings. -/
  counters : Counters
  deriving DecidableEq, Repr

/-- The device time of one event: its interval on the host clock, the device it ran on, and the
counters of its native calls. -/
structure Timed where
  /-- When the device reached the span's first and last marks, or its native calls' hull. -/
  interval : Interval
  /-- The index of the device. -/
  device : Nat
  /-- `nativeCalls` and `nativeNs` of its native calls, when it timed them. -/
  counters : Counters := []
  deriving DecidableEq, Repr

/-- What `deviceTimes` finds for the events of one thread. -/
structure DeviceTimes where
  /-- The device time of each event that has one, by index. -/
  timed : Std.HashMap Nat Timed := {}
  /-- The marks and native calls that gave no time. -/
  untimed : Nat := 0
  /-- The stamps used that do not correct the device clock's drift (`Stamp.corrected`). -/
  uncorrected : Nat := 0
  /-- The largest error of the stamps used. -/
  error : Nat := 0

/-- The device times of the stored events `events` of one thread, from the stamps `stamps` of
their marks and the native calls `calls` of the thread's scopes. An event with both marks read
gets the interval between their stamps, an event without marks but with timed native calls the
hull of their intervals, and an event with timed native calls their number (`nativeCalls`) and
the length of the union of their intervals (`nativeNs`). -/
def deviceTimes (events : Array (Event Key)) (stamps : Std.TreeMap UInt64 Stamp)
    (calls : Array NativeCall) : DeviceTimes := Id.run do
  let mut byIndex : Std.HashMap Nat (List (Interval × Nat)) := {}
  let mut out : DeviceTimes := {}
  let use (out : DeviceTimes) (a b : Stamp) : DeviceTimes :=
    { out with error := max out.error (max a.error b.error)
               uncorrected := out.uncorrected + (if a.corrected then 0 else 1) +
                 (if b.corrected then 0 else 1) }
  for call in calls do
    match call.start, call.stop with
    | some a, some b =>
      let i := (call.scope &&& 0xffffffff).toNat
      byIndex := byIndex.insert i ((⟨a.time, b.time⟩, a.device.toNat) :: byIndex.getD i [])
      out := use out a b
    | _, _ => out := { out with untimed := out.untimed + 1 }
  for e in events do
    let marked ← match e.marks with
      | none => pure none
      | some (a, b) => match stamps.get? a, stamps.get? b with
        | some ra, some rb =>
          out := use out ra rb
          pure (some ((⟨ra.time, rb.time⟩ : Interval), ra.device.toNat))
        | ra, rb =>
          out := { out with untimed := out.untimed + (if ra.isNone then 1 else 0) +
            (if rb.isNone then 1 else 0) }
          pure none
    let own := byIndex.getD e.index []
    let counters : Counters := if own.isEmpty then [] else
      [(.nativeCalls, own.length), (.nativeNs, union (own.map (·.1)))]
    let hull : Option (Interval × Nat) := match own with
      | [] => none
      | (i, d) :: rest =>
        some (rest.foldl (fun (h : Interval) (j, _) => ⟨min h.start j.start, max h.stop j.stop⟩) i,
          d)
    if let some (interval, device) := marked.orElse fun _ => hull then
      out := { out with timed := out.timed.insert e.index { interval, device, counters } }
  return out

/-- What a capture recorded. -/
structure Captured where
  /-- Each thread's recorder, the thread that ran the capture first, then by thread id. -/
  threads : Array (Thread Key)
  /-- For each thread in that order, `Thread.issues` and then its meter failures in order. -/
  issues : List Issue
  /-- The counter events of `count`, thread by thread in that order, each in time order. -/
  counterEvents : Array CounterEvent
  /-- The process's user and system CPU milliseconds over the capture and its peak resident set
  in kilobytes at the end, from `getrusage` (none when it failed), and the largest error of its
  device readings (`deviceErrorNs`) when it has one. -/
  counters : Counters
  /-- The device time of each event that has one, by thread and index (`deviceTimes`). -/
  devices : Std.HashMap (UInt64 × Nat) Timed := {}
  /-- The largest error of the device readings, in nanoseconds. -/
  error : Nat := 0
  /-- What the capture recorded under: its settings' choices and the devices
  (`Device.describe`). -/
  info : List (String × String) := []

/-- The process's user and system CPU milliseconds and peak resident set in kilobytes. -/
def usage : BaseIO (Option (Nat × Nat × Nat)) :=
  attempt none do
    let u ← Std.IO.Process.getResourceUsage
    return some (u.cpuUserTime.val.toNat, u.cpuSystemTime.val.toNat, u.peakResidentSetSizeKb.toNat)

/-- The counters of the process between the readings `before` and `after` of `usage`. -/
def usageCounters : Option (Nat × Nat × Nat) → Option (Nat × Nat × Nat) → Counters
  | some (u, s, _), some (u', s', rss) =>
    [(.userCpuMs, (u' : Int) - u), (.systemCpuMs, (s' : Int) - s), (.peakRssKb, rss)]
  | _, _ => []

/-- The choices of the settings `s` that change what a capture measures, by name, as summaries
record them: the device timing, operator and backward spans, shapes and `flushAt`. -/
def Settings.info (s : Settings) : List (String × String) :=
  [("timing", s.timing.name), ("ops", toString s.ops), ("backward", toString s.backward),
    ("shapes", toString s.shapes), ("flush_at", toString s.flushAt)]

/-- Start a capture on the calling thread, storing spans with an index below `limit` on each of
its threads, timing the device `device?`, by default the installed one (`Device.installed`): from
now on the thread records into it, and so does every thread attached to one of its spans. `none`
when the calling thread already records. The thread's recorder is kept in its cell (`Local`),
replacing what an earlier capture left there, so `Capture.stop` runs on this thread. -/
def Capture.start (limit : Nat) (settings : Settings := {}) (device? : Option Device := none) :
    IO (Option Capture) := do
  let tid ← threadId
  if (← registry.get).contains tid then return none
  let id ← nextCapture.modifyGet fun n => (n, n + 1)
  let threads ← IO.mkRef {}
  let device ← match device? with
    | some d => pure d
    | none => Device.installed.get
  let c : Capture :=
    { id, owner := tid, limit, settings, device, threads, before := ← usage }
  Local.put (some (← Recorder.fresh tid c))
  registry.modify (·.insert tid { capture := c })
  countActive true
  return some c

/-- Stop the capture `c`: no thread records into it any more, and what it recorded is returned.
Every device mark its threads hold is resolved, waiting for each device to reach it, and every
native call of their scopes is taken (`deviceTimes`); marks and calls that were dropped or gave no
time are an `Issue.untimed`, and stamps that leave the device clock's drift out an
`Issue.uncorrected`. A span that is still open stays out of it (`Issue.unfinished`), and when it
finishes it changes nothing that was returned and resolves the marks it takes. It runs on the
thread that started `c`, which holds its recorder (`Capture.start`), and throws on any other,
leaving the capture in progress. -/
def Capture.stop (c : Capture) : IO Captured := do
  if (← threadId) != c.owner then
    throw <| IO.userError "profiler: a capture stops on the thread that started it"
  -- One less capture in progress only when this stop removed it: a second stop of `c`, or a stop
  -- of a capture that another stop already ended, leaves the count of the others as it is.
  let removed ← registry.modifyGet fun slots =>
    let kept := slots.filter fun _ s => s.capture.id != c.id
    (decide (kept.size < slots.size), kept)
  if removed then countActive false
  let after ← usage
  let own ← match ← Local.take with
    | some r => if r.capture == c.id then pure r else do
      Local.put (some r)
      Recorder.fresh c.owner c
    | none => Recorder.fresh c.owner c
  let own ← if c.settings.timing.phases then own.addDropped <$> c.device.dropped else pure own
  let attached ← (← c.threads.get).toArray.mapM fun (tid, ref) =>
    return (tid, ← ref.modifyGet fun r => (r, { r with closed := true, marks := {}, holds := {} }))
  let mut recorded := #[]
  let mut issues := []
  let mut counterEvents := #[]
  let mut devices := {}
  let mut error := 0
  for (tid, r) in #[(c.owner, own)] ++ attached.qsort (·.1 < ·.1) do
    let ids := r.marks.toArray ++ r.holds.valuesArray
    let stamps ← if ids.isEmpty then pure r.stamps else
      addStamps r.stamps ids <$> readMarks c.device ids
    let calls ← if r.owner == 0 then pure #[] else attempt #[] (c.device.calls r.owner)
    let calls := r.calls.foldl (fun all batch => batch ++ all) calls
    let t := r.log.toThread
    let found := deviceTimes t.events stamps calls
    devices := found.timed.fold (fun m i d => m.insert (tid, i) d) devices
    error := max error found.error
    recorded := recorded.push t
    let lost := r.dropped + found.untimed
    issues := issues ++ t.issues ++ r.issues.reverse ++
      (if lost = 0 then [] else [.untimed tid lost]) ++
      (if found.uncorrected = 0 then [] else [.uncorrected tid found.uncorrected])
    counterEvents := r.counterEvents.reverse.foldl (fun a (time, counters) =>
      a.push { thread := tid, time, counters }) counterEvents
  let counters := usageCounters c.before after ++
    if devices.isEmpty then [] else [(.deviceErrorNs, (error : Int))]
  let used := (devices.fold (fun l _ (t : Timed) => t.device :: l) []).eraseDups.mergeSort
  let described ← attempt "" (c.device.describe used)
  return { threads := recorded, issues, counterEvents, counters, devices, error
           info := c.settings.info ++ [("devices", described)] }

/-- Run `action` and record the spans of the calling thread and of the threads attached to it,
storing spans with an index below `limit` on each thread and timing the device `device?` (by
default the installed one). Returns the action's result or error and what was recorded, or
`none` when the calling thread already records (its spans then go into the outer capture). -/
def capture {α : Type} (limit : Nat) (action : IO α) (settings : Settings := {})
    (device? : Option Device := none) : IO (Except IO.Error α × Option Captured) := do
  let some c ← Capture.start limit settings device? | return (← action.toBaseIO, none)
  let result ← action.toBaseIO
  return (result, some (← c.stop))

end Profiler
end TorchLean

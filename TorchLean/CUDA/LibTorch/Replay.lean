/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Replaying native calls as CUDA graphs

A `Replay` runs a region of native calls, such as the samples of a training step and their sum, as
CUDA graphs (`csrc/libtorch/replay.h`). A region is the sequence of native calls that Lean code
makes between `Replay.begin` and `Replay.finish`. When the same code runs a region again and again,
the replay records the calls once, captures them as graphs, and in later regions launches the
graphs instead of issuing the calls one by one.

## Recording and capture

The first region runs as usual while the replay logs each call: the export, its scalar arguments
bit for bit, for each buffer argument whether it is an earlier call's result or an outside buffer
(one the region did not create), and the structure of the rest. The replay then captures the log
into segments of a sixteenth of the log or 64 calls, whichever is more, one graph per segment. The
graphs read every outside buffer, such as a parameter, from a copy that the replay owns, and every
uploaded host array from a pinned host buffer that the replay owns.

Each call runs on one device: that of its buffers or, when it has none, the device selected when
the call is made, which the replay logs. A segment also ends where that device changes, and its
graph runs on the device's current stream.

## Replay segments

Later regions run the same Lean code. A call that agrees with the log launches nothing and returns
handles whose values the graphs compute. Each segment's graph is launched as soon as all its calls
have been matched, after the outside buffers supplied so far are copied in, so the device runs one
segment while the host matches the calls of the next. `Replay.finish` launches the last segment.

## Synchronization

Each graph launch and each copy into the replay's buffers is enqueued on torch's current stream of
its device, so stream order places it after the work already queued there. After the last launch
the replay records an event on each device it uses, which marks the end of the region.

## Host-side operations

A call that reads device data on the host, such as a download, or that copies a buffer between
devices (`Buffer.toDevice`) cannot be part of a graph. Such a call, an island, ends a segment: a
later region launches the segment before the island, runs the island as usual, and goes on with
the next segment.

A guard, such as whether a product lost range, is a host value computed from device data. It is
read on the host when the region records. A replay returns the recorded value, checks on the
device that the flag still has it, and reads once, at the end, whether every check held. When one
did not, `Replay.finish` reports it and the caller runs the region again as usual, so every host
effect of the region's Lean code happens again: a region must contain only effects that may be
repeated.

## Divergence

A call that disagrees with the log (in the device selected when it is made as well), or anything
else that reaches the region (an export or a host read that the replay does not recognize, a
change of setting), ends the replay of the region. The replay computes the current segment's calls
so far eagerly from the log, with this region's inputs and the earlier segments' results, gives
those values to the handles it has returned, and the region goes on as usual. A setting changed
while a region runs, on any thread, also makes the region go on as usual. A replay that fails twice
in a row stops.

## Buffer ownership

The replay owns the buffers its graphs write and its copies of the outside buffers, and the handles
it returns refer to them. It keeps its graphs, those copies and the device memory of its values
until the last reference to it is dropped; `Replay.Stats.deviceBytes` reports how much.

## Configuration

With the environment variable `TORCHLEAN_REPLAY=0`, read once when the native library starts, no
region opens, so every region's calls run one by one. With `TORCHLEAN_REPLAY_LOG` set, the outcome
of each region is printed on standard error.

## Trust

A replay computes the values of the calls themselves provided each captured kernel computes, on
inputs with the same bits, dtypes, sizes and storage, what it computes when launched alone. The
CUDA tests compare the two on this build. Nothing here is proved, and the replay is part of the
trusted native boundary.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- Opaque handle to a native replay (`csrc/libtorch/replay.cpp`, `replay_capture.cpp`,
`replay_launch.cpp`). -/
opaque ReplayPointed : NonemptyType.{0}

/-- A replay of a region of native calls. -/
def Replay : Type := ReplayPointed.val

instance : Nonempty Replay := ReplayPointed.property

/-- A replay that has recorded nothing. -/
@[never_extract, extern "torchlean_replay_new"]
opaque Replay.new : IO Replay

/-- Opens a region on the calling thread. The first region records and later ones replay. No
region opens when the replay has stopped or cannot run this time (another device or setting, or a
buffer of the last replay still held), and the calls then run as usual. It is an error to call it
while a region is open on the thread. -/
@[never_extract, extern "torchlean_replay_begin"]
opaque Replay.begin (replay : @& Replay) : IO Unit

/-- Closes the region: captures what it recorded, or launches the graphs of what it replayed.
Returns whether the region's results are valid: `false` when a guard came out differently than
recorded, so that the Lean code took a branch the calls would not have taken, and the caller must
run the region again as usual. -/
@[never_extract, extern "torchlean_replay_finish"]
opaque Replay.finish (replay : @& Replay) : IO Bool

/-- Closes the region of a step that failed: the values of the handles already returned are
computed, and the replay records again next time. Returns whether the failure is genuine: `false`
when a guard came out differently than recorded, as for `Replay.finish`. -/
@[never_extract, extern "torchlean_replay_cancel"]
opaque Replay.cancel (replay : @& Replay) : IO Bool

/-- Turns checking of the first replay of every capture on or off from now on. Once the graphs of
that region have run, the log's calls run again one by one on the same inputs, and every value the
graphs kept must have the same bytes (values whose memory the graphs reuse are not compared). A
mismatch gives the region's handles the values just computed, stops the replay, and makes
`Replay.finish` return `false`. A check that cannot run drops the region's handles and makes
`Replay.finish` throw. The environment variable `TORCHLEAN_REPLAY_CHECK=1` turns checking on from
the start. -/
@[never_extract, extern "torchlean_replay_set_check"]
opaque Replay.setCheck (on : Bool) : IO Unit

@[never_extract, extern "torchlean_replay_stats"]
private opaque statsRaw (replay : @& Replay) : IO (Array Nat × String)

@[never_extract, extern "torchlean_replay_launches"]
private opaque launchesRaw : IO UInt64

/-- The graph launches of every replay in the process so far. -/
@[no_expose] def Replay.launches : IO Nat :=
  return (← launchesRaw).toNat

@[never_extract, extern "torchlean_replay_misses"]
private opaque missesRaw : IO UInt64

/-- The replayed regions of every replay in the process so far whose guards did not come out as
recorded. -/
@[no_expose] def Replay.misses : IO Nat :=
  return (← missesRaw).toNat

/-- What a replay has done. -/
structure Replay.Stats where
  /-- Whether it holds a graph. -/
  ready : Bool
  /-- Whether it stopped. -/
  stopped : Bool
  /-- Regions that recorded. -/
  records : Nat
  /-- Recorded regions it captured. -/
  captures : Nat
  /-- Regions that launched its graph. -/
  replays : Nat
  /-- Replayed regions that went on eagerly. -/
  divergences : Nat
  /-- The calls of its log. -/
  calls : Nat
  /-- The buffers those calls make. -/
  values : Nat
  /-- The outside buffers they read. -/
  outside : Nat
  /-- The host arrays they upload. -/
  uploads : Nat
  /-- Replayed regions whose guards did not come out as recorded. -/
  misses : Nat
  /-- First replays of a capture checked against the calls run one by one (`Replay.setCheck`). -/
  checked : Nat
  /-- The device memory it holds, in bytes, 0 while it holds no graph: the segments the CUDA caching
  allocator keeps for the memory pool of its graphs and those of its streams, one for each device
  its graphs run on, that hold the results of its islands or the workspaces cuBLAS keeps for the
  streams (not those of an earlier capture's pool whose values are still held), and its copies of
  the outside buffers and its guards' flags. The segments are read from the allocator's snapshot,
  only on the release of torch the library was built against; on another the storages of the values
  its graphs keep and of its islands' results count in their place, which the segments can exceed,
  and the workspaces are not counted. The driver's memory for its graphs is not counted. -/
  deviceBytes : Nat
  /-- The pinned host memory it holds, in bytes, counted as `deviceBytes` is: the staging of its
  uploads and of the host vectors its calls stage. -/
  hostBytes : Nat
  /-- Why it last did not replay, or empty. -/
  reason : String
  deriving Repr

/-- The replay's counts. -/
@[no_expose] def Replay.stats (replay : Replay) : IO Replay.Stats := do
  let (counts, reason) ← statsRaw replay
  let count (i : Nat) := counts.getD i 0
  pure { ready := count 0 == 1, stopped := count 0 == 2, records := count 1, captures := count 2
         replays := count 3, divergences := count 4, calls := count 5, values := count 6
         outside := count 7, uploads := count 8, misses := count 9, checked := count 10
         deviceBytes := count 11, hostBytes := count 12, reason }

end LibTorch
end TorchLean

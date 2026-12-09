import VersoManual
-- Everything the live blocks evaluate: the profiler's runs, recorder, analysis, schedules and
-- comparisons, the static cost of the operators, and the sweep decorator of the tape.
import TorchLean.NN.Profiler.Run
import TorchLean.Tensor.Op.Work
import TorchLean.NN.Tape
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The profiler lives in `TorchLean.Profiler`, the operators and their costs in `TorchLean`.
open TorchLean

/-! Guide page: profiling TorchLean programs, what the profiler records and what it proves. -/

#doc (Manual) "Profiling" =>
%%%
tag := "profiling"
file := "Profiling-TorchLean-Programs"
%%%

TorchLean's profiler attributes the time of a TorchLean program to its parts: the operators,
their backward rules, the optimizer update and the code around them. On a GPU the host only queues
work, so the duration of a host call and the time the device spends on the work it queued are
separate quantities, and the profiler measures both.

Every training step, every phase of a step, every operator and every node of a backward sweep
becomes a span, keyed by the operator's wire tag and the shapes of its ports, the same on the CPU
and on CUDA. On a CUDA session the spans also carry device time from timed events on torch's
stream, the counts of native work, and allocator deltas. Each operator span carries its static
cost in FLOPs and bytes. A capture is written as a trace that Perfetto opens and as a summary that
`profile compare` checks against a baseline. The profiler is `TorchLean.Profiler`, in
{srcDir "TorchLean/NN/Profiler"}[`TorchLean/NN/Profiler`]. It's unrelated to the kernel-selection
profiles of `TorchLean.Backend`.

The durations are measurements. The way the profiler aggregates them is proved: spans nest, self
times add up to the time recorded, rows conserve every additive column, shares of the self time
sum to exactly 100%, and a schedule saves exactly the steps it says. The last section separates
what is proved, what is measured and what is trusted.

# A First Profile

We start with the global `--profile` flag of the example runner. It runs any example under the
profiler and writes `DIR/trace-N.json` and `DIR/summary-N.json` for each capture:

```terminal
scripts/lake.sh exe torchlean --profile=profile/mlp quickstart_mlp --steps 20
```

Setting `TORCHLEAN_PROFILE=DIR` does the same. `TORCHLEAN_PROFILE_SUMMARY=DIR` sends the summaries
to a directory of their own, or writes only summaries when `TORCHLEAN_PROFILE` is unset,
`TORCHLEAN_PROFILE_MAX_EVENTS` sets how many spans each thread stores, and
`TORCHLEAN_PROFILE_PROCESS_NAME` names the process in the traces. The `profile_train` example
({src "TorchLeanExamples/Profiler/Train.lean"}[`TorchLeanExamples/Profiler/Train.lean`]) trains
the quickstart MLP in a loop of its own, under a schedule that skips one step, warms up for one
and records three:

```terminal
scripts/lake.sh exe torchlean profile_train --steps 5 --out profile/mlp
```

It prints one table per saved capture, the 12 rows of largest self time. Each row is named by
its kind, name and tags together (`Key.label`), such as `op linear`. Here is a run on the CPU with
seven of the table's columns. The three operator rows also carry the tags `device=cpu,
dtype=float32, backend=checked_cpu`, which we dropped from their names to fit the page:

```terminal +output
profile 0, steps 2-4: 1134 spans in 1 thread, 13 rows, self time 9.29 ms
row               calls       self   share      total  heartbeats  FLOPs
op linear           150    1.67 ms  17.99%    1.67 ms       43125   3600
phase forward        75    1.59 ms  17.15%    4.64 ms       90375
backward linear     150    1.46 ms  15.77%    1.46 ms       40050
step step             3    1.42 ms  15.33%    9.27 ms      201234
op mseLoss           75  925.60 µs   9.97%  925.60 µs        8475    225
phase backward       75  800.18 µs   8.61%    2.81 ms       70275
op relu              75  453.57 µs   4.88%  453.57 µs        7275    600
phase finish         75  260.22 µs   2.80%  260.22 µs         750
backward mseLoss     75  246.28 µs   2.65%  246.28 µs        3750
backward relu        75  221.66 µs   2.39%  221.66 µs        5625
phase update          3  125.42 µs   1.35%  125.42 µs        4083
backward leaf       300   83.95 µs   0.90%   83.95 µs        2700
```

Steps 2, 3 and 4 were recorded, each a batch of 25 samples. Every sample has one `forward`, one
`backward` and one `finish` phase, so those rows have 75 calls, and the optimizer runs once per
step in `update`. The two linear layers give 150 `linear` operator spans and 150 backward spans.
The `leaf` rows are the backward nodes of the four parameter tensors, which have no operator of
their own. The thirteenth row, not shown, is the example's own `user iteration` span around each
step, with 18.71 µs of self time. A row's *self* time is its total time minus the time of the
spans directly inside it. The `forward` phase spends 4.64 ms in total, of which 1.59 ms are
outside its operator spans: the work of building the tape around the operators. The shares are of
the self time, so the shares of all 13 rows add up to 100% and their self times to the 9.29 ms of
the title. The table's other columns are the mean, the 95th percentile and the maximum of a span's
duration, device self and total time, the bytes the operators write, the `replay` tag of the row,
and a flag for device time that follows host time (see Device Time below).

The FLOPs column is the static cost of the operators. A sample's first linear layer maps 2 inputs
to 8 hidden units (32 FLOPs) and its second maps 8 to 1 (16 FLOPs), so 150 calls cost 3600. The
heartbeats are Lean's count of small allocations on the thread. They don't depend on the clock,
and a second run of the same build gives the same numbers, which makes them good for regression
checks.

# Spans And Keys

Every span has a key: a kind, a name and tags.

- `step`: one training step, from `Stepper.create`, so every loop that steps a session gets one,
  including `trainer.train`, `trainStream`, `trainAlternating` and hand-written loops.
- `phase`: a part of a step. The eager trainer records `forward`, `backward`, `update` and
  `finish`, the CUDA batch step `upload`, `gradient`, `backward`, `update` and `readLoss`, and the
  training loops `bind`, `eval`, `checkpoint` and `log`.
- `region`: a replay region of the CUDA batch step, named `replay`.
- `op`: one operator, named by its wire tag, from the eager operator interpreter. Every operator
  of the table goes through it, `detach`, random operators and user overrides included.
- `backward`: one node of a backward sweep, named by the node's rule, on the CPU and on CUDA.
- `user`: a span of our own, made with `Profiler.scope`.
- `profiler`: the profiler's own waits for the device, `anchor`, `flush` and `calls` (see Device
  Time below), so their time never hides in another span's self time.

Tags are a list of `(Dim, String)` pairs, at most one per dimension: `device`, `dtype`,
`backend`, `arithmetic`, `precision`, `shapes`, `replay`, `capsule` and `module`. Operator spans
get the session's device, dtype and backend, and the shapes of their ports.
`Profiler.inModule name action` tags the spans of `action` with the module `name`, such as a layer
of a model, and since the default grouping includes `module`, each module gets its own rows. The
first linear layer of the MLP has the shapes tag `[[8, 2], [8], [2]] -> [[8]]`: the weight, the bias
and the input, then the output. `Config.groupBy` chooses the dimensions rows are grouped by. The
default is device, dtype, backend and module, and adding `.shapes` gives one row per operator and
shape, as `record_shapes` and `group_by_input_shape` do in PyTorch.

A backward span links to the forward span of the same tape node. The trace draws that link as a
flow arrow from the operator to its backward rule.

Our own code gets spans with `Profiler.scope`, and `Profiler.within` gives every span inside it
some tags. A hand-written loop calls `Profiler.step` once per iteration, as `prof.step()` is
called in PyTorch, and `trainer.train` calls it itself:

```lean (name := profLoop)
-- Profile a loop of our own under a schedule.
def profiledLoop (steps : Nat) (work : Nat → IO Unit) :
    IO (Array Profiler.Report) := do
  let config : Profiler.Config :=
    { schedule := some
        { wait := 1, warmup := 1, active := 3 }
      output? := some "profile/loop" }
  let ((), reports) ← Profiler.run config do
    for i in [0:steps] do
      Profiler.scope { kind := .user, name := "iteration" }
        (work i)
      Profiler.step
  return reports
```

Lean evaluates the arguments of a function before its body, so in `scope key (pure (f x))` the
value `f x` is computed before the span begins. Pure work belongs in
`scope key (IO.lazyPure fun _ => f x)`.

When no capture is in progress, `scope`, `op`, `backward` and the phase spans read one reference
and run their action. No key, tag or shape string is built. A capture records only the threads
registered with it: the thread that called `Profiler.run`, and any thread inside
`Profiler.attach`, which records a task's spans under a span of another thread
(`Profiler.current` names that span). Two runs on two threads are two independent captures, and a
run inside a run records into the outer one and returns no report.

# The Recorder

Each thread records into a pure recorder, `Profiler.Thread`, that the runtime updates in place.
`begin` opens a span at a clock reading and `finish` closes the innermost one. The recorder
doesn't trust the clock: a reading behind the last one is clamped to it and counted. A finish with
no open span is counted and changes nothing. A thread stores at most `limit` spans, and the time
of the spans past the limit still goes into their parents, so the self time of every stored span
stays exact.

The example below records three spans with a limit of two. The span `b` is the third and isn't
stored, the finish of `outer` reads a clock behind the last reading, and the last finish has no
span to close:

```lean (name := profThread)
-- Record three spans with a limit of two, one clock reading
-- that runs backward, and one finish too many.
#eval do
  let t : Profiler.Thread String := .empty 1 2
  let t := t.begin "outer" 100 0
  let t := (t.begin "a" 110 0).finish 140 0
  let t := (t.begin "b" 150 0).finish 170 0
  let t := t.finish 160 0
  let t := t.finish 210 0
  for (e : Profiler.Event String) in t.events do
    let i := e.host
    IO.println
      s!"{e.key}: [{i.start}, {i.stop}] self {e.self}"
  IO.println
    s!"dropped self {t.droppedSelf}, root time {t.rootTime}"
  for i in t.issues do
    IO.println i.message
```

```leanOutput profThread
a: [110, 140] self 30
outer: [100, 170] self 20
dropped self 20, root time 70
thread 1: 1 clock or heartbeat readings ran backward and were clamped
thread 1: 1 finishes found no open span
thread 1: 1 spans past the event limit were not stored (20 ns)
```

The stored self times, 30 and 20, plus the 20 of the dropped span, add up to the 70 of the root.
That holds for every recorder and every sequence of calls, with no assumption on the clock and
none on balanced calls:

- {name}`Profiler.Thread.wellNested`: the events of a recorder nest. A child's interval lies in
  its parent's, siblings are disjoint, and indices are unique.
- {name}`Profiler.Thread.childTime_eq` and {name}`Profiler.Thread.childTime_le`: a span's child
  time is the sum of its stored children's lengths plus the dropped time, and never more than its
  own length, so self time is never negative and never clamped.
- {name}`Profiler.Thread.sum_self`: with no span open, the self times plus the dropped self time
  equal the time of the root spans.

The runtime keeps each thread's finished events in a list rather than an array, so that a finish
costs constant time whoever holds the reference. {name}`Profiler.Log.toThread_foldl` says that this
log, read back, is the recorder after the same calls, so the theorems above hold for what the
runtime records.

# Rows And Summaries

A summary groups the events into rows by their key projected to `Config.groupBy`, and each row
holds the totals of its spans (calls, self, total, device self and total, heartbeats, counters),
the nearest-rank minimum, median, 95th percentile and maximum of their durations, and their mean.
These hold for every list of events and any key type:

- {name}`Profiler.sum_rows`: every additive column of the rows sums to the same column of the
  events. Calls, self time, device time, heartbeats and every additive counter are instances.
- {name}`Profiler.rows_perm`: the rows don't depend on the order of the events, so merging two
  captures gives the same rows in either order.
- {name}`Profiler.rows_flops`: when every span of a row costs the same, the row costs its calls
  times that.
- {name}`Profiler.Row.valid_of_mem_rows`: every row has a call, its minimum, median, 95th
  percentile and maximum are in order, and its mean is the floor of total time over calls.

The share column is in basis points, rounded so that the shares of every prefix of the rows sum to
the rounded share of that prefix. {name}`Profiler.sum_shares` proves that the shares sum to
exactly 10000 whenever any time was recorded, and {name}`Profiler.shares_floor` that each is its
exact share rounded down or up by one:

```lean (name := profShares)
#eval Profiler.shares [1, 1, 1]
```

```leanOutput profShares
[3333, 3333, 3334]
```

{name}`Profiler.check_summarize` says that every summary we compute passes `Summary.check`, which
tests these laws. The summary reader runs the same check on every file it reads, so a summary read
back from disk meets the facts the theorems give for the summaries we write.

# Schedules

A `Profiler.Schedule` is torch's `schedule(skip_first, wait, warmup, active, repeat)`. After
`skipFirst` skipped steps, each cycle skips `wait` steps, records and discards `warmup` steps, and
records `active` steps, saving the capture after the last. With `repeatCount` cycles, or forever
when it is 0. Warmup steps run instrumented and their spans are dropped: the first steps of a run
pay for caches, kernel compilation and allocations that later steps reuse. Here are the first ten
steps of `schedule(skip_first=1, wait=1, warmup=1, active=2, repeat=2)`:

```lean (name := profSchedule)
def profSchedule : Profiler.Schedule :=
  { skipFirst := 1, wait := 1, warmup := 1, active := 2,
    repeatCount := 2 }

#eval (List.range 10).map fun n =>
  match profSchedule.actionAt n with
  | .skip => "skip" | .warmup => "warmup"
  | .record => "record" | .recordAndSave => "save"
```

```leanOutput profSchedule
["skip", "skip", "warmup", "record", "save", "skip", "warmup", "record", "save", "skip"]
```

This is the table torch 2.13 gives for the same schedule. {name}`Profiler.Schedule.saved_run`
proves that after any number of steps the captures saved are exactly the `active` recorded steps
of each finished cycle, and {name}`Profiler.Schedule.countP_records` that each cycle records
`active` steps. `Profiler.run` moves between captures with the commands of
{name}`Profiler.transition`, the table these theorems are about. A run that ends while a step
is recorded saves what it has. Without a schedule the whole action is one capture.

A capture saved between two steps leaves out the spans that are open around the steps, such as
the `iteration` span of `profiledLoop` above when a cycle ends inside it.

# Device Time

On a CUDA session the host only queues work, so a host span around an operator measures the time
to launch it. `Config.device`, a `Profiler.DeviceTiming`, says how spans measure the device:

- `.events .phase`, the default: step, phase and region spans take a timed mark on torch's current
  stream after their start reading and another before their stop reading. A mark itself waits
  for nothing; the waits the profiler does need are its own spans, as the next paragraphs say.
- `.events .op`: operator and backward spans take marks too. Each mark is a driver call on the
  host, which slows down the launch of small operators.
- `.events .native`: operator and backward spans time each of their native calls instead. The
  bridge marks every export at its first buffer read and at its end, and the span's device
  interval is the hull of its calls, with their number in `native_calls` and the union of their
  intervals in `native_ns`.
- `.sync`: the device is synchronized before the stop reading of step, phase and region spans, so
  their host time is completion latency. This serializes the host and the device.
- `.host`: host clocks only.

A mark's time is the host clock reading of a reference event, the anchor, plus the runtime's elapsed
time from it. The bridge takes the anchor for a device when it is marked with none of its marks
outstanding, between two readings of the host clock with the stream synchronized, which waits for
the device. Each thread of a capture takes it once per device, in a span of kind `profiler` named
`anchor`, before it first marks the device or times native calls on it (the device it will mark is
the one selected for the thread), and keeps that mark outstanding until the capture stops, so the
device keeps an anchor and the wait for one is in no other span's self time. A native call on a
device that has no anchor is not timed and is reported.

The two clocks don't run at quite the same rate: on our A100 the device clock drifts from the host's
by about 5 parts per million, which put device intervals 15 µs before their spans three seconds into
a capture. So when the marks are resolved the bridge records a closing reference the same way, and
scales each elapsed time by the host time over the device time between the two references. The
closing reference then becomes the device's anchor for the marks taken after it, so elapsed times
run from the latest resolution and not from the start of the capture, and a mark that the device
reached before it is timed on the line to it, so every reading lies on one line through consecutive
references and nested intervals stay nested across a resolution. The larger gap of the two
references, plus, for each of the two elapsed times, the rounding of the runtime's binary32
milliseconds and the timer's documented resolution (0.5 µs on CUDA, 1 µs on HIP), is the error of
the reading. A reading without a closing reference leaves the drift out of its error and is reported
as an issue. The summary records the largest error of a capture as `device_error_ns`: 14,491 ns in
the run below, and 190,091 ns in a run of the same command while another process was using the same
GPU.

All marks are resolved when the capture stops, waiting for each device's last mark, or earlier once
a thread holds `Config.flushAt` of them, 16,384 by default. An early resolution waits for the device
too, so it runs in a `profiler` span named `flush`, and under `.events .native` a thread takes its
native calls early the same way, in spans named `calls`. It counts the exports it has run since its
last take, recorded or not, at two marks each, and takes its calls once that count reaches
`Config.flushAt`, so they never hold more than `flushAt` marks plus those of one span. A device
interval that starts before its span by more than that error, or leaves its parent's, is reported as
an issue.

We ran `profile_train --steps 5 --device cuda` on one A100 and show seven of the columns, with the
operator tags dropped (`device=cuda, dtype=float32, backend=libtorch_cuda`). The last column is
the table's `tracks-host` flag:

```terminal +output
profile 0, steps 2-4: 1069 spans in 1 thread, 16 rows, self time 113.92 ms
row               calls       self      total  device self  device total
phase gradient        3   25.93 ms  110.38 ms     26.92 ms     110.36 ms  tracks-host
op mseLoss           75   21.09 ms   21.09 ms            -             -
backward mseLoss     75   14.65 ms   14.65 ms            -             -
op linear           150   11.91 ms   11.91 ms            -             -
backward linear     150    9.26 ms    9.26 ms            -             -
phase forward        75    8.61 ms   47.08 ms     46.46 ms      46.46 ms  tracks-host
phase backward       75    7.16 ms   37.36 ms     36.97 ms      36.97 ms  tracks-host
backward relu        75    5.60 ms    5.60 ms            -             -
op relu              75    5.46 ms    5.46 ms            -             -
phase update          3    3.15 ms    3.15 ms      3.13 ms       3.13 ms  tracks-host
backward leaf       300  674.82 µs  674.82 µs            -             -
step step             3  229.95 µs  113.85 ms    262.15 µs     113.81 ms  tracks-host
```

The four rows not shown are the example's `user iteration` span, the `finish` and `upload`
phases, and the `profiler anchor` span, 25.93 µs, in which the thread anchored the device before
its first mark. The device total of a step, 113.81 ms, is within a fraction of a percent of its
host total of 113.85 ms. For a model this small the device spends most of a step waiting for the
host to queue the next kernel, and a device interval between two marks then holds those gaps as
well as the kernels. A row is flagged `tracks-host` when its device total time is within 10% of
its host total time, as every phase and step row with device time is here, so that nobody reads
it as kernel time. The flag compares totals because a phase's device self time keeps
the device time of operators that have no device interval of their own, while its host self time
leaves them out, and it says nothing about which side waited: a span that downloads a result
waits for the device and gets the flag too. Under `.events .native` an operator's device time is
the union of its own native calls, which leaves out the gaps between calls. A native call is
timed from the first buffer its export reads, so host work of the export after its last kernel
also counts when the stream is idle.

We get no device time on the operator rows here, because `.events .phase` marks only step, phase
and region spans. Replays need care too. No mark is taken inside a CUDA graph replay region or
while a stream captures, the `region` span takes its marks outside the region, and the spans
inside it are tagged `replay=inside`. Each step span is tagged `replay=eager`, `recording`,
`replayed` or `diverged`. Per-operator device time inside replays needs `TORCHLEAN_REPLAY=0`.

The same code path runs on NVIDIA and AMD GPUs, through the CUDA driver or the HIP runtime in
{src "csrc/libtorch/gpu.h"}[`csrc/libtorch/gpu.h`]. We have measured it on NVIDIA GPUs so far.
Without LibTorch the device columns show `-` and the host spans work unchanged.

The capture core, `TorchLean.NN.Profiler.Run` and the modules it imports, needs none of
TorchLean's tensor or LibTorch code. Its only native code is a thread's cached id and a
thread-local cell, in {src "csrc/cpu/profiler_thread.c"}[`csrc/cpu/profiler_thread.c`]. The device
a capture times is a {name}`Profiler.Device`, a structure of hooks for marks, their resolution,
the current device, native calls and the meters, which the library that runs the device work
installs with {name}`Profiler.Device.install`. TorchLean's LibTorch layer installs its bridge's
hooks, `Profiler.libTorch`, when it is imported, and without any installed device every span
measures host time only. The test program `profiler_alone` imports only the profiler's modules,
links no other TorchLean native code, and records a capture on two threads.

# Counters

The step, phase and region spans of a CUDA session carry two groups of counters. `Config.memory`
gives the allocator's allocated and reserved byte deltas over the span and its peak allocated
bytes at the end. That peak is the process's since it started, not the span's, because resetting
it would reset every device. `Config.counters` gives the calling thread's counts of native work:
kernels compiled, compile time, cache hits, launches of generated kernels, exports run
(`native_calls`) and bytes copied between host and device through the bridge. The
`Trainer.Memory` samples go to a counter track of the trace, and each capture records the
process's user and system CPU time and peak resident set.

A span's readings include those of the spans inside it, so a row's counter columns are self
readings, as its self time is: the span's reading less those of the stored spans directly inside
it. A native call inside a `forward` phase counts once, in `forward`, and the sums over rows count
every call once. The readings of whole spans are the `total_` columns: the `total_native_calls`
of the `step` row is the per-step figure. Peaks are not added up and keep their reading.

# Static Cost

`Op.work` gives every operator a static cost: FLOPs, evaluations of transcendental functions, and
the elements its input and output ports read and write. It is one match over all the
constructors of `Op` with no wildcard arm, and the repository lint refuses a wildcard, so a new
operator can't be added without its cost. Contractions (`linear`, `matmul`, convolutions,
attention) count two FLOPs per multiply-add, as `torch.utils.flop_counter` does, and the tests
check them against torch's formulas at generated shapes. Other operators count the operations of
their formula per entry, and transcendentals are counted apart, as XLA's cost analysis does:

```lean (name := profLinear)
-- The first linear layer of the MLP.
#eval
  (Op.linear (lead := []) (inDim := 2) (outDim := 8)).work
```

```leanOutput profLinear
{ flops := some 32, transcendentals := 0 }
```

Each of the 8 outputs takes 2 multiply-adds, 4 FLOPs, and the bias addition isn't counted, as in
torch's counter.
A softmax over the rows of a 4 by 10 matrix costs one exponential per entry, and its FLOPs are the
two reductions of each row (the maximum and the sum) and two operations per entry:

```lean (name := profSoftmax)
#eval
  (Op.softmax (s := [4, 10]) ⟨1, by decide⟩).work
```

```leanOutput profSoftmax
{ flops := some 152, transcendentals := 40 }
```

The FLOPs of `custom` operators are `none`, shown as `?` in the table, never 0:
{name}`Op.isSome_flops` proves that every other operator has them and {name}`Op.flops_custom`
that `custom` has none. Operator spans carry the FLOPs, the transcendentals, and the bytes of
their input and output ports at the session's scalar width. The cost is a model of the operator,
not a measurement of the kernel that runs it, and no theorem ties the two. Backward spans carry no
FLOPs.

# Traces, Summaries And Comparisons

`trace-N.json` is in the Trace Event format that Perfetto and `chrome://tracing` open. It has one
slice per span with its tags, counters, self time and FLOPs as arguments, the forward-to-backward
links as flow arrows, a track per device with the device intervals, and counter tracks. The CUDA
run above has 1,068 host slices, 165 device slices and 300 flows. Times are written in
microseconds, exact to the nanosecond.

`summary-N.json` holds the rows, the totals, the recorded steps, the grouping, the Lean version
and platform, what the capture recorded under (the device timing, operator, backward and shape
spans, `flushAt`, the meters, and the devices it timed with their compute capability), the
process counters and the issues, under the schema
`torchlean-profiler-summary-1`. The reader is strict: every field is required, unknown fields are
refused, every error names its JSON path, and the summary must pass `Summary.check`.

`profile compare` compares two summaries row by row on one metric. A row regresses when its
increase exceeds both an absolute limit and a relative one in basis points, and with a zero
baseline the absolute limit decides. Exit code 0 means the comparison passed, 1 that it failed,
and 2 bad arguments or input:

```terminal
scripts/lake.sh exe torchlean profile compare \
  base/summary-0.json profile/mlp/summary-0.json --metric beats
```

Two CPU runs of `profile_train --steps 5` agree exactly on calls and heartbeats, and the
comparison passes with zero tolerance. On `self_ns` the same pair fails with zero tolerance, as
two timings will:

```terminal +output
compared 13 rows on beats: 0 regressions, 0 improvements, 13 within the threshold
a regression is above its baseline by more than 0 and by more than 0 basis points

compared 13 rows on self_ns: 2 regressions, 11 improvements, 0 within the threshold
a regression is above its baseline by more than 0 and by more than 0 basis points
regression: linear: 1441544 -> 1456093 (100 bps)
regression: relu: 219256 -> 219503 (11 bps)
```

So we gate on calls, heartbeats and FLOPs exactly, and on times with `--relative-bps` and
`--absolute` set from the run-to-run spread of our own machine. The laws of the classification
are proved, for instance {name}`Profiler.classify_ne_regression_of_le`: a candidate at or below
its baseline is never a regression. `profile compare` refuses to compare summaries with different
groupings; summaries from different Lean versions or platforms, recorded under different settings
or devices, or holding different numbers of steps, unless given `--allow-mixed`; and summaries
that report issues unless given `--allow-incomplete`. Rows are named by kind, name and tags, so an
operator and the backward rule of the same name read apart. New and missing rows are reported,
and fail the comparison with `--fail-on-new` and `--fail-on-missing`. Heartbeats also depend on
how the runtime was built (TorchLean's pinned allocator or the shared Lean runtime), which a
summary can't tell apart, so heartbeat baselines belong to one build.

# Overhead

We measured one workload, the batch step of the quickstart MLP on its 25 samples with Adam, on
one machine: an AWS machine with A100 GPUs that other work shared, 20 to 30% busy when each run
started. `profile_overhead`
({src "TorchLeanExamples/Profiler/Overhead.lean"}[`TorchLeanExamples/Profiler/Overhead.lean`])
runs blocks of 200 steps, each without the profiler or under one configuration. For PyTorch 2.13's
profiler, `scripts/bench/profiler_torch.py` runs the same model and step, by default one forward
and backward pass per sample as TorchLean's batch step does, and with `--form batched` one pass
over the batch. Each of six repetitions ran as its own process of each tool, TorchLean's and
torch's alternating, so that a change of load reaches both; the CPU runs and the CUDA runs went
side by side on separate groups of 8 cores, at the lowest priority.
`scripts/bench/profiler_compare.py` pairs every block with the unprofiled block of its own
repetition. For each block it computes the time the profiler adds to a step, in microseconds and in
percent of that unprofiled block's step, the cost per recorded event, and the cost per event end to
end: the extra loop time, stopping the capture and building its rows, and writing the trace. The
tables give the median of each over the blocks of a configuration, six blocks, one per repetition,
or 30 in the pooled CPU column below, and the range over the same blocks. A percentage is the median
of the blocks' own percentages, so it is not the ratio of the median time added to the median
unprofiled step. With the defaults, that ratio is 800.9 µs over 2,156.4 µs, 37.1%, on the CPU, where
the median per-block percentage is 38.8%, and 3,824.8 µs over 34,987.7 µs, 10.9%, on CUDA, where it
is 11.1%.

On the CPU, `host`, `phase`, `op`, `native` and `sync` run the same code, since only device
sessions take marks or synchronize, so we pool their 30 blocks into one column. Their medians
still lie between 2.86 and 3.11 ms, so differences of 10% between configurations are within the
noise of this machine. Blocks run later in a process are also slower: the slowest pooled block,
108% over its unprofiled block, was the last one of its process.

| on the CPU | TorchLean | torch, per sample | torch, batched |
|---|---|---|---|
| unprofiled step | 2,156 µs | 7,726 µs | 710 µs |
| events per recorded step, defaults | 377 | 3,612 | 219 |
| the defaults | +801 µs, 38.8% | +4,460 µs, 57.0% | +280 µs, 39.2% |
| range over the blocks | +666 to +2,338 µs (30) | +4,336 to +4,644 µs (6) | +265 to +301 µs (6) |
| the defaults, per event | 2,124 ns | 1,235 ns | 1,277 ns |
| shapes recorded | as the defaults | +6,619 µs, 84.3% | +419 µs, 60.2% |
| everything each records | as the defaults | +8,159 µs, 105.2% | +463 µs, 66.2% |
| a schedule (wait 1, warmup 1, active 3) | +844 µs, 39.1% | +6,534 µs, 83.6% | +517 µs, 72.7% |
| end to end per event, defaults | 21.6 µs | 68.1 µs | 70.9 µs |
| writing the trace, per event | 14.4 µs | 1.8 µs | 1.7 µs |

Our defaults record the shapes of each operator's ports, which torch records only under
`record_shapes`. One TorchLean event costs about 1.7 times one of torch's. torch records ten times
as many events on the per-sample step, one per ATen call, so there it adds 4.5 ms to a step and
we add 0.8 ms. On the batched step, which torch runs as one pass of 219 events, it adds 0.28 ms to
a 0.71 ms step. End to end, an event costs us 21.6 µs and torch 68 to 71 µs, most of it in
stopping the profiler and `key_averages()`, which builds torch's table. Writing the trace alone
takes us 14.4 µs per event and 268 bytes, against 1.8 µs and 297 bytes for `export_chrome_trace`.
Under a schedule, the step that saves a capture takes 5.7 ms for us, 1.06 s for torch per sample
and 39 ms batched, because torch processes its events inside `prof.step()`. Steps and phases
alone, 77 events, add 189 µs (8.8%).

| on CUDA | TorchLean | torch, per sample |
|---|---|---|
| unprofiled step | 34,988 µs | 17,767 µs |
| events per recorded step, defaults | 355 | 3,817 |
| host spans, with shapes (`host`, `cpu-shapes`) | +2,328 µs, 6.6% | +8,845 µs, 47.5% |
| the defaults (`phase`, `cuda`) | +3,825 µs, 11.1% | +7,275 µs, 40.9% |
| range over the 6 blocks | +3,342 to +4,351 µs | +6,611 to +10,404 µs |
| the defaults, per event | 10,774 ns | 1,906 ns |
| everything each records (`op`, `cuda-full`) | +5,690 µs, 16.2% | +11,075 µs, 62.3% |
| a schedule (wait 1, warmup 1, active 3) | +3,604 µs, 10.5% | +12,086 µs, 66.2% |
| end to end per event, defaults | 40.5 µs | 96.0 µs |
| writing the trace, per event | 22.8 µs | 3.6 µs |

On CUDA one of our events costs 5.7 times one of torch's, and five times what it costs us on the
CPU. Host spans alone cost 6.6 µs per event; we have traced the rest of the gap to the CPU only as
far as the driver's locks in kernel launches and the host's waits in readbacks. Our unprofiled step
is twice as slow as torch's and records a tenth of its events, so the percentages favor us more than
the cost per event does. Marks around steps and phases add 1.5 ms to host spans, and marks around
every operator 3.4 ms. Replayed steps take 4,471 µs unprofiled; the defaults add 1,760 µs (39.0%,
35.2 to 44.8% over the six blocks, 4.9 µs per event), since the spans still run while the graph
replays, and a synchronization in every step and phase adds 112%. No block on either device
reported an issue.

These numbers cover this one step on this one machine, nothing more. `profile_overhead` takes any
step action, so measuring another model only needs its own step, and
{src "scripts/bench/README.md"}[`scripts/bench/README.md`] shows how to interleave the two tools.

# Other Profilers

The profiler sees TorchLean's own calls. It doesn't see the kernels inside one ATen call, hardware
counters, occupancy or Python stacks. For those, NVIDIA Nsight Systems and Nsight Compute remain
the tools, and the
{src "csrc/libtorch/README.md"}[native README] shows how to run them on a TorchLean executable.

# What Is Proved And What Is Measured

- Proved, for every capture, every list of events and any key type: the recorder's nesting and
  conservation theorems, the conservation, order independence and statistics of the rows, the
  shares, the summary check, the schedules, and the laws of the comparison. For every sweep and
  tape, in a state model of the profiler, {name}`Tape.Sweep.run_around`: a wrapper around the
  pullbacks that changes only its own state leaves every sweep's result unchanged. The tests check
  that profiled and unprofiled trainings end with bit-equal parameters.
- A static model: `Op.work`, with every constructor covered.
- Measured: host and device durations, the anchors' error, heartbeats, allocator figures, process
  usage, native counters and the profiler's own overhead, the last for one workload above.
- Trusted, with entries in
  {src "docs/TRUST_BOUNDARIES.md"}[`docs/TRUST_BOUNDARIES.md`]: the monotonic host clock, the
  runtime's elapsed times and the stream order of marks, a constant rate of the device clock
  against the host clock between two references, the device hooks' report of the current device
  and of the native calls run, the thread id and thread-local cell of `profiler_thread.c`, that
  the compiler keeps a pullback's work inside the thunk a backward span applies, the allocator
  counters, the semantics of heartbeats, and the native counters.

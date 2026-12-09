/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Export
public import TorchLean.NN.Profiler.Schedule

/-!
# Profiler Runs

`run config action` profiles `action` and is the entry point of TorchLean's profiler; `step`
marks the end of a training step. They play the roles of `torch.profiler.profile` and its
`step()`.

- `Config` says which steps are recorded (a `Schedule`, or every step), how rows are grouped, how
  many spans each thread stores, whether operators and backward nodes get spans, whether operator
  keys carry shapes, how spans on device sessions measure device time (`device`, a `DeviceTiming`:
  timed marks at a given granularity, a synchronization, or host clocks only), when a thread
  resolves its marks early (`flushAt`), whether step, phase and region spans on device sessions
  carry the installed device's memory and native-work meters (`Device.memory`,
  `Device.counters`), where the traces and summaries are written, the process name in the traces,
  and a callback for each saved capture.
- `run` drives the capture with the commands of `Profiler.transition` between steps and
  `Action.exit` at the end. This is the command table about which `Driver.run_eq` and
  `Schedule.saved_run` are proved: each saved capture holds the recorded steps of its cycle,
  warmup steps are recorded and discarded, and a run that ends during recorded steps saves what it
  has. Every saved capture becomes a `Report`, which is written as `DIR/trace-N.json` when
  `output?` is `some DIR` and as `S/summary-N.json` into `summary?` (by default the same
  directory), passed to `onCapture`, and returned. Without a schedule the whole action is one
  capture, saved at the end. A run that ends during a step that would be recorded saves what ran
  since the last `step` call, possibly nothing, as torch does on exit.
- A capture saved between two steps leaves out the spans that are open across the step boundary,
  such as a user span around the whole training loop, and does not report them as unfinished.
- When no run is in progress in the process, `step` costs one reference read; on a thread without
  a run it does nothing.
- A `run` on a thread that already records (inside another run or inside an `attach`) runs the
  action with its spans going where they already go, and returns no report.
- When the action fails, its captures are still saved and handed to `onCapture`, and then the
  error is rethrown. An error while writing a file or in `onCapture` is printed and never replaces
  the action's result or error.
- `Config.fromEnv` reads the environment: `TORCHLEAN_PROFILE=DIR` for the traces and summaries,
  `TORCHLEAN_PROFILE_SUMMARY=DIR` for the summaries alone or in a separate directory,
  `TORCHLEAN_PROFILE_MAX_EVENTS` for the number of spans each thread stores, and
  `TORCHLEAN_PROFILE_PROCESS_NAME` for the process name. `Config.ofEnv` performs the same reading
  for any lookup function and returns an error when `TORCHLEAN_PROFILE_MAX_EVENTS` is not a natural
  number. `takeFlag` reads the command-line flag `--profile[=DIR]`.

The theorems are about the command table, not about how the runtime carries out each command on
real captures. The checks of `TorchLeanTest.Profiler` run this code under every small schedule and
compare the steps each saved capture holds with those of the model `Driver`.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- What a profiler run records and where it goes. -/
structure Config where
  /-- Which steps are recorded; `none` records the whole action as one capture. -/
  schedule : Option Schedule := none
  /-- The dimensions of the tags rows are grouped by; other tags are dropped from row keys. A
  span tagged by `inModule` gets a row per module. -/
  groupBy : List Dim := [.device, .dtype, .backend, .module]
  /-- The spans each thread stores per capture; the time of the others stays in their parents. -/
  limit : Nat := 200000
  /-- One span per operator. -/
  ops : Bool := true
  /-- One span per node of a backward sweep. -/
  backward : Bool := true
  /-- The shapes of an operator's ports in its key, as `record_shapes` does. -/
  shapes : Bool := true
  /-- How the spans of device sessions measure device time: by default timed marks around step,
  phase and region spans, resolved when each capture is saved. -/
  device : DeviceTiming := .events
  /-- The marks of its spans, or of its native calls, a thread holds before it resolves them
  early (`Settings.flushAt`). -/
  flushAt : Nat := 16384
  /-- The installed device's memory meter (`Device.memory`; for LibTorch the allocator's allocated
  and reserved deltas and its peak) on the phase, region and step spans of device sessions. -/
  memory : Bool := true
  /-- The installed device's meter of native work (`Device.counters`) on the phase, region and
  step spans of device sessions. -/
  counters : Bool := true
  /-- The directory of `trace-N.json` for capture `N`, and of its summary unless `summary?` names
  another. -/
  output? : Option System.FilePath := none
  /-- The directory of `summary-N.json` for capture `N`; `none` writes it into `output?`. -/
  summary? : Option System.FilePath := none
  /-- The name of the process in the traces. -/
  processName : String := "TorchLean"
  /-- Called with each saved capture, in order. -/
  onCapture : Report → IO Unit := fun _ => pure ()

/-- What the automatic spans of a capture on the device `d` record under the configuration: the
memory meter around the native-work meter when both are on. -/
def Config.settings (c : Config) (d : Device) : Settings :=
  { ops := c.ops, backward := c.backward, shapes := c.shapes, timing := c.device
    flushAt := c.flushAt
    meter := (if c.memory then d.memory else .none).around
      (if c.counters then d.counters else .none) }

/-- What a summary records of the configuration beyond its capture's settings
(`Settings.info`): the meters. -/
def Config.info (c : Config) : List (String × String) :=
  [("memory", toString c.memory), ("counters", toString c.counters)]

/-- The action of step `n` under the configuration: the schedule's, or `record` for every step
without one. -/
def Config.action (c : Config) (n : Nat) : Action :=
  match c.schedule with
  | some s => s.actionAt n
  | none => .record

/-- The configuration that writes its files into the directory `dir`, when `dir` is a
nonempty path: the configuration that `TORCHLEAN_PROFILE` and `--profile` select. -/
def Config.ofDir? : Option String → Option Config
  | some dir => if dir.isEmpty then none else some { output? := some dir }
  | none => none

/-- The configuration of the environment `env`: `none` when neither `TORCHLEAN_PROFILE` nor
`TORCHLEAN_PROFILE_SUMMARY` names a directory; otherwise the traces and summaries go into
`TORCHLEAN_PROFILE`, the summaries into `TORCHLEAN_PROFILE_SUMMARY` when it is set, each thread
stores `TORCHLEAN_PROFILE_MAX_EVENTS` spans when it is set, and the traces name the process
`TORCHLEAN_PROFILE_PROCESS_NAME` when it is set. Empty values count as unset; a limit that is not
a natural number is an error. -/
def Config.ofEnv (env : String → Option String) : Except String (Option Config) := do
  let get (name : String) : Option String := (env name).bind fun v =>
    let v := v.trimAscii.toString
    if v.isEmpty then none else some v
  let output? : Option System.FilePath := get "TORCHLEAN_PROFILE"
  let summary? : Option System.FilePath := get "TORCHLEAN_PROFILE_SUMMARY"
  if output?.isNone && summary?.isNone then return none
  let limit ← match get "TORCHLEAN_PROFILE_MAX_EVENTS" with
    | none => pure ({} : Config).limit
    | some v => match v.toNat? with
      | some n => pure n
      | none => throw s!"TORCHLEAN_PROFILE_MAX_EVENTS: expected a natural number, found `{v}`"
  let processName := (get "TORCHLEAN_PROFILE_PROCESS_NAME").getD ({} : Config).processName
  return some { output?, summary?, limit, processName }

/-- The configuration of the process's environment (`Config.ofEnv`), read when called. -/
def Config.fromEnv : IO (Option Config) := do
  let names := ["TORCHLEAN_PROFILE", "TORCHLEAN_PROFILE_SUMMARY", "TORCHLEAN_PROFILE_MAX_EVENTS",
    "TORCHLEAN_PROFILE_PROCESS_NAME"]
  let values ← names.mapM fun n => return (n, ← IO.getEnv n)
  match Config.ofEnv fun n => (values.lookup n).join with
  | .ok c => pure c
  | .error message => throw <| IO.userError s!"profiler: {message}"

/-- The directory of the flag `--profile` (the directory `profile`) or `--profile=DIR` among
`args`, the last one winning, and the other arguments. -/
def takeFlag (args : List String) : Option String × List String :=
  args.foldr (fun a (dir, rest) =>
    if a == "--profile" then (dir.orElse fun _ => some "profile", rest)
    else if a.startsWith "--profile=" then
      (dir.orElse fun _ => some (a.drop "--profile=".length).toString, rest)
    else (dir, a :: rest)) (none, [])

/-- Write the report's trace into the directory `trace?` and its summary into `summary?`, each
when it is given. -/
def Report.write (r : Report) (trace? summary? : Option System.FilePath) : IO Unit := do
  if let some dir := trace? then
    IO.FS.createDirAll dir
    IO.FS.writeFile (dir / s!"trace-{r.cycle}.json") (r.trace.compress ++ "\n")
  if let some dir := summary? then
    IO.FS.createDirAll dir
    IO.FS.writeFile (dir / s!"summary-{r.cycle}.json") (r.toProfile.toJson.pretty ++ "\n")

/-- A run in progress on one thread. -/
structure Running where
  /-- Its configuration. -/
  config : Config
  /-- The step that runs now, counting from 0. -/
  step : Nat := 0
  /-- The capture open now, if any. -/
  window : Option Capture := none
  /-- The steps the open capture holds. -/
  held : Array Nat := #[]
  /-- The saved captures, oldest first. -/
  reports : Array Report := #[]

/-- The number of runs in progress in the process. -/
initialize running : IO.Ref Nat ← IO.mkRef 0

/-- The runs in progress, by the thread that runs them. -/
initialize runners : IO.Ref (Std.HashMap UInt64 (IO.Ref Running)) ← IO.mkRef {}

/-- Start a capture under `c` on the calling thread, timing the installed device. -/
def Config.start (c : Config) : IO (Option Capture) := do
  Capture.start c.limit (c.settings (← Device.installed.get))

namespace Running

/-- `r` after saving `c`, the capture it had open: the report is written, handed to `onCapture`
and kept. An error of either is printed. `atStep` says that it is saved between two steps. -/
def save (r : Running) (c : Captured) (atStep : Bool) : IO Running := do
  let report := Report.of c r.reports.size r.held.toList r.config.groupBy (atStep := atStep)
    (capture := r.config.info) (processName := r.config.processName)
  let complain (what : String) (e : IO.Error) : IO Unit :=
    IO.eprintln s!"profiler: {what} of capture {report.cycle} failed: {e}"
  let summary? := r.config.summary?.orElse fun _ => r.config.output?
  if let .error e ← (report.write r.config.output? summary?).toBaseIO then
    complain s!"writing its files" e
  if let .error e ← (r.config.onCapture report).toBaseIO then complain "onCapture" e
  pure { r with window := none, held := #[], reports := r.reports.push report }

/-- `r` after the command `c`. A command that finds no capture where it needs one does nothing;
under the commands of `transition` that never happens (`Driver.run_eq`). -/
def exec (atStep : Bool) (r : Running) : Command → IO Running
  | .begin => do
    if r.window.isSome then return r
    pure { r with window := ← r.config.start, held := #[] }
  | .discard => do
    let some w := r.window | return r
    discard w.stop
    pure { r with window := ← r.config.start, held := #[] }
  | .save => do
    let some w := r.window | return r
    r.save (← w.stop) atStep
  | .stop => do
    let some w := r.window | return r
    discard w.stop
    pure { r with window := none, held := #[] }

end Running

/-- End the step that runs now on the calling thread's run: the step joins the open capture, and
the commands between its action and the next step's run. Does nothing outside a run. -/
def step : IO Unit := do
  if (← running.get) == 0 then return
  let some ref := (← runners.get)[← threadId]? | return
  let r ← ref.get
  let k := r.step
  let r := { r with step := k + 1, held := if r.window.isSome then r.held.push k else r.held }
  ref.set (← (transition (r.config.action k) (r.config.action (k + 1))).foldlM
    (Running.exec true) r)

/-- Profile `action` under `config`: returns its result and the saved captures, oldest first.
On a thread that already records, `action` runs with its spans going where they already go and
no capture is returned. When `action` fails, its captures are saved and handed on, and then its
error is thrown. -/
def run {α : Type} (config : Config) (action : IO α) : IO (α × Array Report) := do
  let tid ← threadId
  if (← runners.get).contains tid || (← registry.get).contains tid then
    return (← action, #[])
  let ref ← IO.mkRef ({ config } : Running)
  runners.modify (·.insert tid ref)
  running.modify (· + 1)
  let finish : IO (Array Report) := do
    let r ← ref.get
    let r ← (config.action r.step).exit.foldlM (Running.exec false) r
    if let some w := r.window then discard w.stop
    return r.reports
  let result ← tryFinally (do
      ref.set (← (transition .skip (config.action 0)).foldlM (Running.exec false) (← ref.get))
      let result ← action.toBaseIO
      return (result, ← finish))
    (do runners.modify (·.erase tid); running.modify (· - 1))
  match result with
  | (.ok a, reports) => pure (a, reports)
  | (.error e, _) => throw e

end Profiler
end TorchLean

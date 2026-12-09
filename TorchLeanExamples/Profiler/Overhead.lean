/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Profiler.Train

/-!
# Profiler Overhead

`profile_overhead` measures what the profiler costs a training step. It runs the same step, one
batch step of the quickstart MLP on the 25 samples of `profile_train`, in blocks of `--steps`
steps, each block under one mode: without the profiler, or under `Profiler.run` with one
configuration (`modes`): host clocks only, device marks around steps and phases (the defaults),
around every operator and backward node too, every native call timed, a synchronization in every
step and phase, no operator spans, no backward spans, steps and phases only, and the defaults under
a schedule. Each repetition runs every mode once, starting one mode later than the repetition
before, so that a drift of the machine spreads over all of them; unprofiled warmup steps run first
and before every block. `--first-rep N` numbers the repetitions from `N`. Repetitions can then run
as separate processes, alternating with those of `scripts/bench/profiler_torch.py`, and still
rotate the modes as a single run would; `scripts/bench/profiler_compare.py` merges them.

For every block it keeps the time of each step (the step and `Profiler.step`, from two clock
readings around them that are not the profiler's), the time of the loop, the time of the whole
`Profiler.run` (starting and saving the captures included), the events and the recorded steps of
its captures and their issues, and with `--export` the time and the bytes of writing each
capture's trace and summary into a fresh temporary directory, which is removed afterwards. It
prints the median and 95th percentile step time of every mode and its median overhead over the
unprofiled blocks, and with `--out FILE` writes all of it as JSON, the format that
`scripts/bench/profiler_torch.py` writes for torch's profiler and that
`scripts/bench/profiler_compare.py` reads.

The numbers are measurements of this step on the machine that runs it. `measure` takes any step,
so another model only needs its own step action.

Run:

- `scripts/lake.sh exe torchlean profile_overhead --out overhead-cpu.json`
- `scripts/lake.sh exe torchlean profile_overhead --device cuda --reps 7 --out overhead-cuda.json`
-/

@[expose] public section

namespace TorchLeanExamples.Profiler.Overhead
open TorchLean Lean

/-- Command name used in diagnostics and by the top-level example runner. -/
def exeName : String := "profile_overhead"

/-- How a block of steps runs: unprofiled when `config?` is `none`, otherwise under
`Profiler.run` with that configuration. -/
structure Mode where
  /-- The name on the command line, in the table and in the JSON. -/
  name : String
  /-- The configuration, `none` for no profiler. -/
  config? : Option Profiler.Config
  /-- What it records. -/
  about : String
  /-- The mode that runs the same code on the CPU, if this one differs from it only in its
  device timing: CPU sessions take no marks and never synchronize. -/
  sameOnCPU : Option String := none

/-- The mode `name` with the default configuration but the device timing `t`, the same on the CPU
as `host`. -/
def Mode.timed (name : String) (t : Profiler.DeviceTiming) (about : String) : Mode :=
  { name, config? := some { device := t }, about, sameOnCPU := some "host" }

/-- The modes, unprofiled first. On the CPU the device modes record what `host` records, since
only device sessions take marks or synchronize (`Mode.sameOnCPU`). -/
def modes : List Mode :=
  [ { name := "none", config? := none, about := "no profiler" }
  , { name := "host", config? := some { device := .host }, about := "host clocks only" }
  , .timed "phase" .events "the defaults: device marks around steps and phases"
  , .timed "op" (.events .op) "device marks around every operator and backward node too"
  , .timed "native" (.events .native) "every native call of an operator or backward node timed"
  , .timed "sync" .sync "a device synchronization at the end of every step and phase"
  , { name := "no-ops", config? := some { ops := false }
      about := "the defaults, no operator spans" }
  , { name := "no-backward", config? := some { backward := false }
      about := "the defaults, no backward spans" }
  , { name := "spans"
      config? := some
        { ops := false, backward := false, memory := false, counters := false, device := .host }
      about := "steps and phases only, host clocks, no meters" }
  , { name := "scheduled"
      config? := some { schedule := some { wait := 1, warmup := 1, active := 3 } }
      about := "the defaults under the schedule wait 1, warmup 1, active 3" } ]

/-- The name of a schedule's action, as the JSON gives it per step. -/
def actionName : Profiler.Action → String
  | .skip => "skip"
  | .warmup => "warmup"
  | .record => "record"
  | .recordAndSave => "save"

/-- What one block of steps measured. -/
structure Block where
  /-- The mode it ran under. -/
  mode : String
  /-- The repetition, from 0. -/
  rep : Nat
  /-- The nanoseconds of each step, `Profiler.step` included. -/
  steps : Array Nat
  /-- The nanoseconds of the loop of steps. -/
  loop : Nat
  /-- The nanoseconds of the whole block: the loop, and under a profiler starting and saving its
  captures. -/
  total : Nat
  /-- The stored events of its captures. -/
  events : Nat
  /-- The steps its captures hold. -/
  recorded : Nat
  /-- The captures saved. -/
  captures : Nat
  /-- The issues of its captures. -/
  issues : Nat
  /-- The nanoseconds of writing every capture's trace and summary, and their bytes. -/
  written? : Option (Nat × Nat) := none

/-- The size in bytes of the file `path`. -/
def fileBytes (path : System.FilePath) : IO Nat :=
  return (← path.metadata).byteSize.toNat

/-- The nanoseconds of writing `reports` into a fresh temporary directory and the bytes written;
the directory is removed afterwards. -/
def exportReports (reports : Array Profiler.Report) : IO (Nat × Nat) := do
  let dir ← IO.FS.createTempDir
  try
    let start ← IO.monoNanosNow
    for r in reports do
      r.write (some dir) (some dir)
    let took := (← IO.monoNanosNow) - start
    let mut bytes := 0
    for r in reports do
      bytes := bytes + (← fileBytes (dir / s!"trace-{r.cycle}.json")) +
        (← fileBytes (dir / s!"summary-{r.cycle}.json"))
    return (took, bytes)
  finally
    IO.FS.removeDirAll dir

/-- Run `step` `n` times in `mode`, repetition `rep`, and measure the block; with `files` also
write its captures. -/
def block (step : IO Unit) (mode : Mode) (rep n : Nat) (files : Bool) : IO Block := do
  let times ← IO.mkRef (Array.mkEmpty n)
  let loop : IO Nat := do
    let start ← IO.monoNanosNow
    for _ in [0:n] do
      let before ← IO.monoNanosNow
      step
      Profiler.step
      let after ← IO.monoNanosNow
      times.modify (·.push (after - before))
    return (← IO.monoNanosNow) - start
  let start ← IO.monoNanosNow
  let (loopNs, reports) ← match mode.config? with
    | none => do pure ((← loop), (#[] : Array Profiler.Report))
    | some config => Profiler.run config loop
  let total := (← IO.monoNanosNow) - start
  let written? ← if files && !reports.isEmpty then some <$> exportReports reports else pure none
  return { mode := mode.name, rep, steps := ← times.get, loop := loopNs, total
           events := reports.foldl (· + ·.events.size) (0 : Nat)
           recorded := reports.foldl (· + ·.steps.length) (0 : Nat)
           captures := reports.size
           issues := reports.foldl (· + ·.issues.length) (0 : Nat)
           written? }

/-- The settings of a measurement. -/
structure Options where
  /-- Steps per block. -/
  steps : Nat := 200
  /-- Repetitions of every mode. -/
  reps : Nat := 5
  /-- Unprofiled steps before the first block. -/
  warmup : Nat := 20
  /-- Unprofiled steps before every block. -/
  settle : Nat := 5
  /-- Whether to write the captures and time it (`--export`). -/
  files : Bool := false
  /-- The number of the first repetition, which also sets the first block's mode. -/
  firstRep : Nat := 0

/-- Run `step` in every mode of `ms`, `o.reps` times as repetitions `o.firstRep` onwards, the modes
of repetition `r` starting at the `r`-th, after `o.warmup` unprofiled steps, with `o.settle` more
before every block. -/
def measure (step : IO Unit) (ms : List Mode) (o : Options) : IO (Array Block) := do
  for _ in [0:o.warmup] do step
  let mut blocks := #[]
  for rep in [o.firstRep:o.firstRep + o.reps] do
    for mode in ms.rotateLeft (rep % max ms.length 1) do
      for _ in [0:o.settle] do step
      blocks := blocks.push (← block step mode rep o.steps o.files)
  return blocks

/-- The `p`-th percentile of `xs` by nearest rank, 0 for none. -/
def percentile (xs : Array Nat) (p : Nat) : Nat :=
  let s := xs.qsort (· < ·)
  s[(p * s.size + 99) / 100 - 1]?.getD (s.back?.getD 0)

/-- The median over the blocks of mode `name` of the percentile `p` of their step times. -/
def stepPercentile (blocks : Array Block) (name : String) (p : Nat) : Nat :=
  percentile ((blocks.filter (·.mode == name)).map (percentile ·.steps p)) 50

/-- Nanoseconds as microseconds with two decimals. -/
def micros (ns : Nat) : String :=
  let c := (ns + 5) / 10
  let frac := toString (c % 100)
  s!"{c / 100}.{if frac.length < 2 then "0" ++ frac else frac}"

/-- `x - b` in basis points of `b`, signed. -/
def overheadBps (x b : Nat) : Int :=
  if b = 0 then 0 else ((x : Int) - b) * 10000 / b

/-- One line per mode: median and 95th percentile step time, median overhead over `none`, events
per recorded step and issues. -/
def table (blocks : Array Block) (ms : List Mode) : String := Id.run do
  let base := stepPercentile blocks "none" 50
  let right (w : Nat) (x : String) : String := "".pushn ' ' (w - x.length) ++ x
  let row (cells : List String) : String :=
    match cells with
    | name :: rest => name.pushn ' ' (12 - name.length) ++ String.join (rest.map (right 12))
    | [] => ""
  let mut lines := #[row ["mode", "median µs", "p95 µs", "overhead", "events/step", "issues"]]
  for m in ms do
    let bs := blocks.filter (·.mode == m.name)
    let events := bs.foldl (· + ·.events) (0 : Nat)
    let recorded := bs.foldl (· + ·.recorded) (0 : Nat)
    let bps := overheadBps (stepPercentile blocks m.name 50) base
    let sign := if bps < 0 then "-" else ""
    lines := lines.push <| row
      [ m.name, micros (stepPercentile blocks m.name 50), micros (stepPercentile blocks m.name 95)
      , s!"{sign}{bps.natAbs / 100}.{bps.natAbs % 100 / 10}%"
      , if recorded = 0 then "-" else toString (events / recorded)
      , toString (bs.foldl (· + ·.issues) (0 : Nat)) ]
  return "\n".intercalate lines.toList

/-- A block as JSON; `actions` names the schedule's action of every step under its mode. -/
def Block.toJson (b : Block) (actions : List String) : Json :=
  let nat (n : Nat) : Json := n
  Json.mkObj <|
    [ ("mode", Json.str b.mode), ("rep", nat b.rep), ("step_ns", Json.arr (b.steps.map nat))
    , ("loop_ns", nat b.loop), ("total_ns", nat b.total), ("events", nat b.events)
    , ("recorded_steps", nat b.recorded), ("captures", nat b.captures)
    , ("issues", nat b.issues) ] ++
    (if actions.isEmpty then [] else [("actions", Json.arr (actions.toArray.map Json.str))]) ++
    match b.written? with
    | some (ns, bytes) => [("export_ns", nat ns), ("export_bytes", nat bytes)]
    | none => []

/-- The whole measurement as JSON: what ran (the device, and whether steps replay as CUDA graphs),
the settings, the modes (on the CPU with the mode each runs the same code as) and every block. -/
def toJson (device : String) (replay : Bool) (o : Options) (ms : List Mode)
    (blocks : Array Block) : Json :=
  let actions (m : Mode) : List String := match m.config? with
    | some { schedule := some s, .. } => (List.range o.steps).map (actionName <| s.actionAt ·)
    | _ => []
  let nat (n : Nat) : Json := n
  Json.mkObj
    [ ("tool", Json.str "torchlean"), ("lean", Json.str Lean.versionString)
    , ("target", Json.str System.Platform.target), ("device", Json.str device)
    , ("replay", Json.bool replay)
    , ("workload", Json.str "quickstart MLP 2-8-1, Adam, batch step of 25 samples")
    , ("steps", nat o.steps), ("reps", nat o.reps), ("warmup", nat o.warmup)
    , ("settle", nat o.settle), ("first_rep", nat o.firstRep)
    , ("modes", Json.arr (ms.toArray.map fun m =>
        Json.mkObj <| [("name", Json.str m.name), ("about", Json.str m.about)] ++
          match m.sameOnCPU with
          | some same => if device == "cpu" then [("same_as", Json.str same)] else []
          | none => []))
    , ("blocks", Json.arr (blocks.map fun b =>
        b.toJson ((ms.find? (·.name == b.mode)).map actions |>.getD []))) ]

/-- Command-line help. -/
def usage : String :=
  String.intercalate "\n" <|
    [ "Measure the profiler's overhead on a training step of the quickstart MLP"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean profile_overhead [--steps N] [--reps N] [--warmup N]"
    , "    [--settle N] [--first-rep N] [--modes a,b,...] [--export] [--replay] [--out FILE]"
    , "    [--arithmetic native|ieee] [--device cpu|cuda]"
    , ""
    , "Modes:" ] ++ modes.map fun m => s!"  {m.name.pushn ' ' (12 - m.name.length)} {m.about}"

/-- The modes named in a `--modes` value, in the order of `modes`, `none` always included. -/
def selectModes (names : List String) : Except String (List Mode) := do
  for n in names do
    unless modes.any (·.name == n) do throw s!"{exeName}: no mode {n}"
  return modes.filter fun m => m.name == "none" || names.contains m.name

/-- Entry point: parse the flags, measure the quickstart MLP's batch step in every selected mode,
print the table and write the JSON. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (steps, args) ← CLI.orThrow exeName <| CLI.takePositiveNatFlag args exeName "steps" 200
  let (reps, args) ← CLI.orThrow exeName <| CLI.takePositiveNatFlag args exeName "reps" 5
  let (warmup, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "warmup" 20
  let (settle, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "settle" 5
  let (firstRep, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "first-rep" 0
  let (names, args) ← CLI.orThrow exeName <| CLI.takeFlagValue? args "modes"
  let (files, args) ← CLI.orThrow exeName <| CLI.takeBoolFlag args "export"
  let (replay, args) ← CLI.orThrow exeName <| CLI.takeBoolFlag args "replay"
  let (out, args) ← CLI.orThrow exeName <| CLI.takeFlagValue? args "out"
  let ms ← match names with
    | some v => CLI.orThrow exeName (selectModes (v.splitOn ","))
    | none => pure modes
  let runtime ← Trainer.RunConfig.parseCommandLine exeName args
  let trainer := Trainer.create Quickstart.MLP.model
    { runtime with
      objective := .mse, optimizer := optim.adam { lr := 0.03 }, seed := 3, replay }
  let device := if trainer.runtime.toConfig.isCUDA then "cuda" else "cpu"
  let session ← trainer.open
  let o : Options := { steps, reps, warmup, settle, files, firstRep }
  let blocks ← measure (session.step Train.samples (batch := true)) ms o
  IO.println (table blocks ms)
  if let some path := out then
    IO.FS.writeFile path ((toJson device replay o ms blocks).compress ++ "\n")
    IO.println s!"{blocks.size} blocks written to {path}"

end TorchLeanExamples.Profiler.Overhead

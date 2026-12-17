/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Data.Dataset
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.StepLog
public import TorchLean.NN.LibTorch.BatchStep
public import TorchLean.NN.CLI.Parser
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.CUDA.LibTorch.Replay

/-!
# Timing one training step

`runWorkload` opens a trainer on the CUDA device, writes its initial state with `--save-init`,
binds a dataset of one sample (the whole minibatch; every model of the step benchmarks owns its
batch axis), and times `Samples.step` on it, the call `trainer.train` makes for every update:
forward, loss, backward and the optimizer update. The minibatch is the same at every step, so after
the first step the bound samples are not rebuilt; the twins in other frameworks keep their
minibatch on the device too.

The protocol (`Protocol`), the same in every framework of a comparison:

* `--loss-steps N` steps that read the loss back (the first one timed alone as `firstStepNs`), for
  the comparison of the first losses;
* `--warmup-steps N` untimed steps after them, or fewer once `--warmup-seconds` have passed (at
  least three);
* timed steps, each alone, from `IO.monoNanosNow` before the call to `IO.monoNanosNow` after
  `LibTorch.synchronize` returns, the loss not read: they stop at `--max-steps`, or once there are
  `--min-steps` and `--min-seconds` have passed, or once `--max-seconds` have passed (at least five
  steps);
* one more step that reads the loss back (`lossLast`).

With `--replay` the trainer's configuration turns CUDA-graph replay on (`Session.Config.replay`,
set by the caller from `Protocol.replay`), and the session runs the trainer's standard step through
`stashStep`, which keeps a handle on the trainer's replays so that their counts can be read after
the timed steps; `--replay-check` checks every replay's first launch against its calls.

The record is one JSON object, written to `--out` (standard output without it), with every number
as `Trainer.jsonFloat` writes it (a display that reads back as the same binary64 bits) and
the losses' bits as naturals.
-/

@[expose] public section

open TorchLean

namespace TorchLeanExamples.Bench.Step

/-- The timing protocol of the module docstring. -/
structure Protocol where
  /-- Steps that read the loss back before the warm-up. -/
  lossSteps : Nat := 1
  /-- Untimed steps after the loss steps. -/
  warmupSteps : Nat := 20
  /-- The warm-up stops after this many seconds (with at least three steps). -/
  warmupSeconds : Float := 10
  /-- Timed steps: at least this many unless `maxSeconds` passes first. -/
  minSteps : Nat := 100
  /-- Timed steps: at most this many. -/
  maxSteps : Nat := 1000
  /-- The timed steps stop after `minSteps` once this many seconds have passed. -/
  minSeconds : Float := 5
  /-- The timed steps stop after this many seconds (with at least five steps). -/
  maxSeconds : Float := 30
  /-- CUDA-graph replay of the trainer's step. -/
  replay : Bool := false
  /-- Check every replay's first launch against its calls. -/
  replayCheck : Bool := false
  /-- Where to write the trainer's initial state. -/
  saveInit? : Option System.FilePath := none
  /-- Where to write the record; standard output without it. -/
  out? : Option System.FilePath := none
deriving Repr

namespace Protocol

/-- Parse the protocol flags over `base`, whose fields are the defaults, and return the other
arguments. `--replay` and `--replay-check` can only switch an option on. `--loss-steps 0` is an
error (the first step's loss is part of the record), and so is `--replay-check` without
`--replay`. -/
def parse (exeName : String) (base : Protocol) (args : List String) :
    Except String (Protocol × List String) := do
  let (lossSteps, args) ← CLI.takeNatFlag args "loss-steps" (default := base.lossSteps)
  let (warmupSteps, args) ← CLI.takeNatFlag args "warmup-steps" (default := base.warmupSteps)
  let (warmupSeconds, args) ← CLI.takeNonnegativeFloatFlag args exeName "warmup-seconds"
    (default := base.warmupSeconds)
  let (minSteps, args) ← CLI.takeNatFlag args "min-steps" (default := base.minSteps)
  let (maxSteps, args) ← CLI.takeNatFlag args "max-steps" (default := base.maxSteps)
  let (minSeconds, args) ← CLI.takeNonnegativeFloatFlag args exeName "min-seconds"
    (default := base.minSeconds)
  let (maxSeconds, args) ← CLI.takeNonnegativeFloatFlag args exeName "max-seconds"
    (default := base.maxSeconds)
  let (replay, args) ← CLI.takeBoolFlag args "replay"
  let (replayCheck, args) ← CLI.takeBoolFlag args "replay-check"
  let (saveInit?, args) ← CLI.takePathFlag? args "save-init"
  let (out?, args) ← CLI.takePathFlag? args "out"
  if lossSteps == 0 then
    throw s!"{exeName}: --loss-steps must be > 0"
  let (replay, replayCheck) := (base.replay || replay, base.replayCheck || replayCheck)
  if replayCheck && !replay then
    throw s!"{exeName}: --replay-check checks the replays of --replay; give both"
  pure ({ lossSteps, warmupSteps, warmupSeconds, minSteps, maxSteps, minSeconds, maxSeconds
          replay, replayCheck
          saveInit? := saveInit?.orElse fun _ => base.saveInit?
          out? := out?.orElse fun _ => base.out? }, args)

end Protocol

/-! ## JSON -/

/-- One member `"key":value` of a JSON object, the value already encoded. -/
def field (key value : String) : String :=
  Trainer.jsonString key ++ ":" ++ value

/-- A JSON array of natural numbers. -/
def jsonNats (xs : List Nat) : String :=
  "[" ++ ",".intercalate (xs.map toString) ++ "]"

/-- A JSON array of shapes. -/
def jsonShapes (shapes : List Shape) : String :=
  "[" ++ ",".intercalate (shapes.map jsonNats) ++ "]"

/-- A JSON array of numbers, each as `Trainer.jsonFloat` writes it. -/
def jsonFloats (xs : Array Float) : String :=
  "[" ++ ",".intercalate (xs.toList.map Trainer.jsonFloat) ++ "]"

/-! ## Replays -/

/-- The trainer's standard CUDA batch step (`ScalarTrainer.step`, which `BatchStep.standard` runs),
which also keeps the trainer's replays in `stash` so that their counts can be read later. -/
def stashStep (stash : IO.Ref (Option ScalarTrainer.Replays)) : ScalarTrainer.BatchStep :=
  .stateless fun context batch streamBase wantLoss => do
    stash.set context.replays?
    ScalarTrainer.step context batch streamBase wantLoss

/-- One replay's counts as JSON, with its key (batch size, whether the loss is read). -/
def statsJson (entry : (Nat × Bool) × LibTorch.Replay.Stats) : String :=
  let ((size, readLoss), s) := entry
  "{" ++ ",".intercalate [
    field "batchSize" (toString size), field "readLoss" (toString readLoss),
    field "ready" (toString s.ready), field "stopped" (toString s.stopped),
    field "records" (toString s.records), field "captures" (toString s.captures),
    field "replays" (toString s.replays), field "divergences" (toString s.divergences),
    field "calls" (toString s.calls), field "values" (toString s.values),
    field "outside" (toString s.outside), field "uploads" (toString s.uploads),
    field "misses" (toString s.misses), field "checked" (toString s.checked),
    field "deviceBytes" (toString s.deviceBytes), field "hostBytes" (toString s.hostBytes),
    field "reason" (Trainer.jsonString s.reason)] ++ "}"

/-- The counts of the trainer's replays kept in `stash`, none without replays. -/
def replayStats (stash : IO.Ref (Option ScalarTrainer.Replays)) : IO String := do
  let entries ← match ← stash.get with
    | some replays => replays.stats
    | none => pure #[]
  pure ("[" ++ ",".intercalate (entries.toList.map statsJson) ++ "]")

/-! ## The timed run -/

/-- Seconds between two `IO.monoNanosNow` readings. -/
def seconds (start stop : Nat) : Float :=
  (stop - start).toFloat / 1e9

/--
Time training steps of `trainer` on the one-sample dataset `data` under `protocol`, and write one
JSON record (see the module docstring). `name` names the workload in the printed summary, and
`fields` are its JSON members (its name and shape parameters), already encoded. The caller sets the
trainer's `replay` from `protocol.replay`.
-/
def runWorkload {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (protocol : Protocol) (name : String) (fields : List String)
    (trainer : TorchLean.Trainer σ τ target indices)
    (data : Data.Dataset σ target.shape target.classes indices) : IO Unit := do
  let precisionBefore ← LibTorch.getMatmulPrecision
  if protocol.replayCheck then
    LibTorch.Replay.setCheck true
  let stash ← IO.mkRef (none : Option ScalarTrainer.Replays)
  let openStart ← IO.monoNanosNow
  let session ← trainer.open (step := if protocol.replay then stashStep stash else .standard)
  if let some path := protocol.saveInit? then session.save path
  let bound ← session.bind data
  let openStop ← IO.monoNanosNow
  let some batch := (if h : 0 < bound.size then some #[(⟨0, h⟩ : Fin bound.size)] else none)
    | throw <| IO.userError s!"{name}: the bound dataset is empty"
  let launches0 ← LibTorch.Replay.launches
  let misses0 ← LibTorch.Replay.misses
  let mut losses : Array Float := #[]
  let firstStart ← IO.monoNanosNow
  let mut firstStop := firstStart
  for i in [0:max 1 protocol.lossSteps] do
    let loss : Float ← bound.step batch (loss := true)
    LibTorch.synchronize
    if i == 0 then firstStop ← IO.monoNanosNow
    losses := losses.push loss
  -- Warm-up.
  let warmupStart ← IO.monoNanosNow
  let mut warmup := 0
  repeat
    if warmup ≥ protocol.warmupSteps then break
    if warmup ≥ 3 && seconds warmupStart (← IO.monoNanosNow) ≥ protocol.warmupSeconds then break
    bound.step batch
    warmup := warmup + 1
  LibTorch.synchronize
  let launchesWarmup ← LibTorch.Replay.launches
  -- Timed steps.
  let mut stepNs : Array Nat := #[]
  let timedStart ← IO.monoNanosNow
  repeat
    let count := stepNs.size
    let elapsed := seconds timedStart (← IO.monoNanosNow)
    if count ≥ protocol.maxSteps then break
    if count ≥ protocol.minSteps && elapsed ≥ protocol.minSeconds then break
    if count ≥ 5 && elapsed ≥ protocol.maxSeconds then break
    let t0 ← IO.monoNanosNow
    bound.step batch
    LibTorch.synchronize
    let t1 ← IO.monoNanosNow
    stepNs := stepNs.push (t1 - t0)
  let launchesTimed ← LibTorch.Replay.launches
  let lossLast : Float ← bound.step batch (loss := true)
  let missesEnd ← LibTorch.Replay.misses
  let statsEnd ← replayStats stash
  let completed ← session.steps
  let precisionAfter ← LibTorch.getMatmulPrecision
  let deterministic ← LibTorch.getDeterministic
  let shapes := Trainer.Model.stateShapes trainer.model
  let tensors ← IO.mkRef (0 : Nat)
  let values ← IO.mkRef (0 : Nat)
  session.forStateValues fun v => do
    tensors.modify (· + 1)
    values.modify (· + v.size)
  let framework := if protocol.replay then "TorchLean replay" else "TorchLean eager"
  let lossFirst := losses.getD 0 default
  let record := "{" ++ ",".intercalate ([
    field "framework" (Trainer.jsonString framework)] ++ fields ++ [
    field "inputShape" (jsonNats σ), field "outputShape" (jsonNats τ),
    field "paramCount" (toString (shapes.map Shape.size).sum),
    field "paramShapes" (jsonShapes shapes),
    field "stateTensors" (toString (← tensors.get)),
    field "stateValues" (toString (← values.get)),
    field "openNs" (toString (openStop - openStart)),
    field "firstStepNs" (toString (firstStop - firstStart)),
    field "firstStopMonoNs" (toString firstStop),
    field "warmupSteps" (toString warmup), field "completedSteps" (toString completed),
    field "losses" (jsonFloats losses),
    field "lossBits" (jsonNats (losses.toList.map fun x => x.toBits.toNat)),
    Trainer.jsonNumber "lossFirst" lossFirst, Trainer.jsonNumber "lossLast" lossLast,
    field "lossFirstBits" (toString lossFirst.toBits.toNat),
    field "lossLastBits" (toString lossLast.toBits.toNat),
    field "replay" (toString protocol.replay), field "replayCheck" (toString protocol.replayCheck),
    field "graphLaunches" ("{" ++ field "warmup" (toString (launchesWarmup - launches0)) ++ "," ++
      field "timed" (toString (launchesTimed - launchesWarmup)) ++ "}"),
    field "replayMisses" (toString (missesEnd - misses0)), field "replayStats" statsEnd,
    field "matmulPrecisionBefore" (Trainer.jsonString (reprStr precisionBefore)),
    field "matmulPrecisionAfter" (Trainer.jsonString (reprStr precisionAfter)),
    field "deterministic" (toString deterministic),
    field "torch" (Trainer.jsonString (← LibTorch.version)),
    field "platform" (Trainer.jsonString (← LibTorch.platform)),
    field "stepNs" (jsonNats stepNs.toList)]) ++ "}"
  match protocol.out? with
  | some path => IO.FS.writeFile path (record ++ "\n")
  | none => IO.println record
  IO.println s!"{framework} {name}: {stepNs.size} timed steps after {warmup} warm-up, losses \
    {losses} -> {lossLast}, {← values.get} state values, output {τ}"

end TorchLeanExamples.Bench.Step

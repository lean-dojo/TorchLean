/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Steps

/-!
# Batch steps written outside the trainer

`Trainer.open` takes the step that runs each CUDA batch (`ScalarTrainer.BatchStep`).
Two steps written here from the public parts of `TorchLean.NN.LibTorch.BatchStep` must train
`Steps.mlp` to the parameter and loss bits of the trainer's own step, with Adam on the device
and with AdaGrad on the host:

* `rebuilt`: the trainer's step again, sample by sample on the trainer's session
  (`sampleGradient`, `Mean.push`, `StepContext.update`);
* `second`: the samples at odd positions are recorded on a second session whose parameters are
  copies of the trainer's (`Buffer.toDevice`, `LibTorch.withDevice`), their gradients are copied
  back, and the means are merged in sample order. The second session, its parameters and a count
  of the steps are the step's state (`BatchStep.State`), made once when the trainer opens. With
  two devices of one compute capability visible the second session is on the other device, else
  on the trainer's. The fresh optimizer history `Trainer.open` starts must run its `reset` once.
  On two devices, sixteen steps with nothing read between them must also end with the loss,
  parameter and optimizer-state bits of the trainer's step, and so must each of them read after
  every step, with each copy of the parameters and each sample's result there checked against the
  trainer's (`run.checkSteps`).

A step's settings are part of what a run checkpoint compares, and a step whose `checkpoint` fails
has no run checkpoints (`checkCheckpoints`). A step whose `reset` fails does not open. A step that
records on its own session draws from that session's random counter outside `sampleGradient`, and
the trainer puts the counter back when the step fails or a save around it is put back
(`run.checkDrawingRecord`).

The runs use the reproducible matrix product, so two devices compute the same bits. These are
runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.BatchStep
open TorchLean

open TorchLean.LibTorch TorchLean.ScalarTrainer

variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
  [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape}

/-- The mean gradient of a batch from per-sample gradients merged in sample order, where
`sample k` gives the gradient of sample `k` in buffers on the device of the trainer's
parameters. -/
def meanOf (count : ℕ) (sample : ℕ → IO BatchMean) : IO BatchMean := do
  let mut mean : BatchMean := { gradients := {}, loss := none }
  for k in [0:count] do
    let next ← sample k
    mean ← if k = 0 then pure next else LibTorch.force (mean.push k next)
  pure mean

/-- A step around `gradient`, which computes the mean gradient of the batch: the trainer's check,
its parameters uploaded, its update applied once, its loss read and its recording ended. -/
def stepWith (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (gradient : IO BatchMean) : IO (Option (Tensor α [])) :=
  tryFinally
    (do
      context.check
      context.session.options.selectKernel
      uploadParameters context.parameters
      let mean ← gradient
      context.update mean.gradients
      match mean.loss with
      | none => pure none
      | some total => some <$> context.readLoss total)
    context.finish

/-- The trainer's own step, written again from its parts. -/
def rebuiltRun (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) :=
  stepWith context <| meanOf batch.size fun k => do
    let some (inputs, data) := batch[k]? | throw <| IO.userError "no such sample"
    sampleGradient context.session (context.record context.session context.parameters) inputs
      data (Random.streamOf streamBase k) wantLoss

@[inherit_doc rebuiltRun]
def rebuilt : BatchStep := .stateless rebuiltRun

/-- Parameters of the shapes of `parameters` with no value yet. -/
def emptyLike : {shapes : List Shape} → ParamList α shapes → IO (ParamList α shapes)
  | [], .nil => pure .nil
  | _ :: _, .cons parameter rest => do
    let empty ← Param.createDeferred (α := α) none parameter.name parameter.requiresGrad
    pure (.cons empty (← emptyLike rest))

/-- What `second` keeps between steps: a session, parameters of the trainer's shapes for it, and
the number of steps run. -/
structure SecondDeviceState (α : Type) [TorchLean.Storage α] (paramShapes : List Shape) where
  /-- The session of the samples at odd positions. -/
  session : Session α
  /-- The parameters that session records, copies of the trainer's. -/
  parameters : ParamList α paramShapes
  /-- The steps run so far. -/
  steps : IO.Ref ℕ

/-- A step whose samples at odd positions are computed on `device` with the session and the
parameters of `state`: the trainer's parameter values are copied there, each such sample is
recorded on that session, and its gradient and loss are copied back before the means are merged in
sample order. `seen` gets the number of steps the state has counted. -/
def secondRun (device : UInt32) (seen : IO.Ref ℕ) (state : SecondDeviceState α paramShapes)
    (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) := do
  let home ← currentDevice
  stepWith context do
    ParamList.copyTo device context.parameters state.parameters
    let mean ← meanOf batch.size fun k => do
      let some (inputs, data) := batch[k]? | throw <| IO.userError "no such sample"
      let stream := Random.streamOf streamBase k
      if k % 2 == 0 then
        sampleGradient context.session (context.record context.session context.parameters)
          inputs data stream wantLoss
      else
        let there ← withDevice device <|
          sampleGradient state.session (context.record state.session state.parameters) inputs
            data stream wantLoss
        LibTorch.force { gradients := there.gradients.map fun _ g =>
                           { g with buffer := g.buffer.toDevice home }
                         loss := there.loss.map (·.toDevice home) }
    state.steps.modify (· + 1)
    seen.set (← state.steps.get)
    pure mean

/-- The state of `second`: a session on `device` with the trainer's options and parameters
without values yet. `inits` counts the calls. -/
def secondInit (device : UInt32) (inits : IO.Ref ℕ) (session : Session α)
    (parameters : ParamList α paramShapes) : IO (SecondDeviceState α paramShapes) := do
  inits.modify (· + 1)
  pure { session := ← withDevice device (Session.create (α := α) session.options)
         parameters := ← emptyLike parameters
         steps := ← IO.mkRef 0 }

/-- The step of `secondRun`. Its state holds no optimizer history, since the parameters of its
session are copies of the trainer's, so a checkpoint holds nothing of it and a reset drops
nothing; `resets` counts the resets. -/
def second (device : UInt32) (inits seen resets : IO.Ref ℕ) : BatchStep where
  State := fun α δ [TorchLean.Storage α] [TorchLean.Storage δ] paramShapes _ _ =>
    SecondDeviceState α paramShapes
  init := secondInit device inits
  run := secondRun device seen
  checkpoint := fun _ => pure ()
  reset := fun _ => resets.modify (· + 1)

/-- A step that records sample 0 on the session of `state` outside `sampleGradient`, so that the
forward's dropout draws from that session's random counter, and then fails when `fail` is set and
otherwise runs the trainer's step. `counter` gets the reader of that counter. -/
def run.checkDrawingRecord.drawing.step (counter : IO.Ref (IO ℕ)) (fail : IO.Ref Bool)
    (state : SecondDeviceState α paramShapes)
    (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) := do
  counter.set state.session.rngCounter.get
  uploadParameters context.parameters
  ParamList.copyTo (← currentDevice) context.parameters state.parameters
  let some (inputs, data) := batch[0]? | throw <| IO.userError "no such sample"
  let before ← state.session.rngCounter.get
  tryFinally (discard <| context.record state.session state.parameters inputs data)
    state.session.resetTape
  unless (← state.session.rngCounter.get) > before do
    throw <| IO.userError "the recording drew nothing from its session's counter"
  if ← fail.get then throw <| IO.userError "the step fails after its recording"
  rebuiltRun context batch streamBase wantLoss

/-- The batch step that runs `drawing.step`, with the state of `second` on `device`. -/
def run.checkDrawingRecord.drawing (device : UInt32) (inits : IO.Ref ℕ) (counter : IO.Ref (IO ℕ))
    (fail : IO.Ref Bool) : BatchStep where
  State := fun α δ [TorchLean.Storage α] [TorchLean.Storage δ] paramShapes _ _ =>
    SecondDeviceState α paramShapes
  init := secondInit device inits
  run := drawing.step counter fail
  checkpoint := fun _ => pure ()
  reset := fun _ => pure ()

/-- A step whose recording on a session of its own draws from that session's random counter puts
the counter back when it fails, and when a save around it puts the trainer back
(`Trainer.Stepper.save`). -/
def run.checkDrawingRecord : IO Unit := do
  let counter ← IO.mkRef (pure 0 : IO ℕ)
  let fail ← IO.mkRef true
  let trainer := Trainer.create Steps.dropped
    { backend := .maintained .cuda, seed := 3, precision := .binary64
      optimizer := optim.adam { lr := 0.01 } }
  let runner ← Trainer.Runner.instantiate trainer.model trainer.objective trainer.runtime.toConfig
    (α := Float) (step := checkDrawingRecord.drawing (← currentDevice) (← IO.mkRef 0) counter fail)
  let stepper ← runner.stepper trainer.runtime.optimizer
  match ← (stepper.step (batch := true) (Steps.batch 0)).toBaseIO with
  | .ok _ => throw <| IO.userError "a step that fails after its recording returned"
  | .error e =>
    unless (e.toString.splitOn "fails after its recording").length > 1 do
      throw <| IO.userError s!"a step that fails after its recording: {e}"
  unless (← (← counter.get)) == 0 do
    throw <| IO.userError "a failed step left the random counter of its own session advanced"
  fail.set false
  let back ← stepper.save
  stepper.step (batch := true) (Steps.batch 0)
  back
  unless (← (← counter.get)) == 0 do
    throw <| IO.userError "a step put back by a save around it left the random counter of its own \
      session advanced"

/-- Binary64 samples (`Trainer.Runner.Batch.binary64`) train a binary32 runner on CUDA to the
words of the same samples cast to binary32 first (`TensorTransfer.float32OfFloat`): every loss and
the parameters after three steps, with the inputs uploaded from their binary64 values
(`Session.inputBinary64`), and under bfloat16 mixed precision, where they are converted to binary32
first. The inputs and targets are `Steps.batch` scaled by `1 + 2^-8 + 2^-30` and the targets moved
by `0.1`, so that neither binary32 nor bfloat16 holds them and rounding once to bfloat16 differs
from rounding through binary32 (`1 + 2^-8 + 2^-30` itself: `1` through binary32, `1 + 2^-7`
directly). -/
def run.checkBinary64Batch : IO Unit := do
  let scale : Float := 1 + Float.scaleB 1 (-8) + Float.scaleB 1 (-30)
  for mixed in [none, some Precision.bfloat16] do
    -- The reproducible matrix product supports binary32 and binary64 only.
    let trainer := Trainer.create Steps.mlp
      { backend := .maintained .cuda, seed := 3, deterministic := true
        reproducibleMatmul := mixed.isNone, mixed, optimizer := optim.adam { lr := 0.01 } }
    let readings (binary64 : Bool) : IO (Array UInt32 × Array UInt64) := do
      let runner ← Trainer.Runner.instantiate trainer.model trainer.objective
        trainer.runtime.toConfig (α := Float32)
      let stepper ← runner.stepper trainer.runtime.optimizer
      let mut losses := #[]
      for b in [0:3] do
        let samples := (Steps.batch b).map fun sample =>
          { input := sample.input.map (· * scale), target := sample.target.map (· * scale + 0.1) }
        let loss ← stepper.stepBatch (loss := true) <| if binary64 then .binary64 samples
          else .samples <| samples.map fun sample =>
            { input := TensorTransfer.float32OfFloat sample.input
              target := TensorTransfer.float32OfFloat sample.target }
        losses := losses.push loss.toBits
      let state ← runner.state
      pure (losses, TensorPack.bits (state.map TensorTransfer.floatOfFloat32))
    unless (← readings true) == (← readings false) do
      throw <| IO.userError s!"binary64 samples train a binary32 runner (mixed {repr mixed}) to \
        other words than the same samples cast first"

/-- Train two steps of `Steps.mlp` with `step`; the parameter bits and the last loss. -/
def train (optimizer : optim.Config) (step : BatchStep) : IO (Array UInt64 × UInt64) := do
  let trainer := Trainer.create Steps.mlp
    { backend := .maintained .cuda, seed := 3, deterministic := true, reproducibleMatmul := true
      optimizer }
  let session ← trainer.open (step := step)
  let mut loss : Float := 0
  for b in [0, 1] do
    loss ← session.step (batch := true) (loss := true) (Steps.batch b)
  pure ((← session.state).bits, loss.toBits)

/-- Train `count` steps of `Steps.mlp` with `step`, one batch each: after the last step, and after
every step when `every` is set, the loss bits, the parameter bits and the bits of the optimizer
state (`Trainer.Session.forOptimizerValues`), where the update's gradients show. Nothing else is
read between the steps. -/
private def trainReadings (optimizer : optim.Config) (step : BatchStep) (count : ℕ)
    (every : Bool) : IO (Array (UInt64 × Array UInt64 × Array UInt64)) := do
  let trainer := Trainer.create Steps.mlp
    { backend := .maintained .cuda, seed := 3, deterministic := true, reproducibleMatmul := true
      optimizer }
  let session ← trainer.open (step := step)
  let mut readings := #[]
  for b in [0:count] do
    if every || b + 1 == count then
      let loss ← session.step (batch := true) (loss := true) (Steps.batch b)
      let optimizerBits ← IO.mkRef #[]
      session.forOptimizerValues fun values =>
        optimizerBits.modify (· ++ values.data.map Float.toBits)
      readings := readings.push (loss.toBits, (← session.state).bits, ← optimizerBits.get)
    else
      session.step (batch := true) (Steps.batch b)
  pure readings

/-- Whether two results of one sample have the same gradient keys and the same gradient and loss
bytes. -/
private def run.checkSteps.sameBytes (a b : BatchMean) : IO Bool := do
  unless a.gradients.size == b.gradients.size do return false
  for (id, gradient) in a.gradients.toList do
    let some other := b.gradients.get? id | return false
    unless (← gradient.buffer.toBytesIO) == (← other.buffer.toBytesIO) do return false
  match a.loss, b.loss with
  | none, none => pure true
  | some x, some y => pure ((← x.toBytesIO) == (← y.toBytesIO))
  | _, _ => pure false

/-- `secondRun`, checked as it goes: the parameters copied to `device` must have the trainer's
entries, and each sample at an odd position is also computed on the trainer's session, where its
gradients and loss must have the bytes of the ones copied back. `found` gets the first update at
which either differs. -/
private def run.checkSteps.comparedRun (device : UInt32) (found : IO.Ref (Option String))
    (state : SecondDeviceState α paramShapes)
    (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) := do
  let home ← currentDevice
  let update ← state.steps.modifyGet fun n => (n + 1, n + 1)
  let note (what : String) : IO Unit := do
    if (← found.get).isNone then found.set (some s!"at update {update}, {what}")
  let entries (parameters : ParamList α paramShapes) : IO (Array UInt64) := do
    let out ← IO.mkRef #[]
    ParamList.forFlatValues parameters fun values => out.modify (· ++ values.data.map Float.toBits)
    out.get
  stepWith context do
    ParamList.copyTo device context.parameters state.parameters
    unless (← entries state.parameters) == (← entries context.parameters) do
      note "the parameters copied to the second session differ from the trainer's"
    meanOf batch.size fun k => do
      let some (inputs, data) := batch[k]? | throw <| IO.userError "no such sample"
      let stream := Random.streamOf streamBase k
      let here ← sampleGradient context.session
        (context.record context.session context.parameters) inputs data stream wantLoss
      if k % 2 == 0 then return here
      let there ← withDevice device <|
        sampleGradient state.session (context.record state.session state.parameters) inputs
          data stream wantLoss
      let back ← LibTorch.force
        { gradients := there.gradients.map fun _ g => { g with buffer := g.buffer.toDevice home }
          loss := there.loss.map (·.toDevice home) }
      unless (← sameBytes here back) do
        note s!"the gradients or loss of sample {k} computed on the second session differ from \
          the trainer's"
      pure back

/-- The batch step of `comparedRun`, with the state of `second` on `device`. -/
private def run.checkSteps.compared (device : UInt32) (inits : IO.Ref ℕ)
    (found : IO.Ref (Option String)) : BatchStep where
  State := fun α δ [TorchLean.Storage α] [TorchLean.Storage δ] paramShapes _ _ =>
    SecondDeviceState α paramShapes
  init := secondInit device inits
  run := comparedRun device found
  checkpoint := fun _ => pure ()
  reset := fun _ => pure ()

/-- Sixteen steps under `second device`, with nothing read between them, end with the bits of the
same steps under the trainer's step, and its state is made once, counts every step and is reset
once. Each step copies the parameters to `device` right after the update before it, and the
gradients back. The same steps under `compared`, read after every step, give the trainer's bits
after each, with every copy of the parameters and every sample's result there equal to the
trainer's. When any of these differ, the first update that differs from the trainer's is reported
with which of its loss, parameter and optimizer-state bits differ. -/
private def run.checkSteps (name : String) (optimizer : optim.Config) (device : UInt32) :
    IO Unit := do
  let count := 16
  let inits ← IO.mkRef 0
  let seen ← IO.mkRef 0
  let resets ← IO.mkRef 0
  let got ← trainReadings optimizer (second device inits seen resets) count false
  unless (← inits.get) == 1 && (← seen.get) == count && (← resets.get) == 1 do
    throw <| IO.userError s!"{name}: over {count} steps the state of the step with a second \
      session was made {← inits.get} times, counted {← seen.get} steps and was reset \
      {← resets.get} times"
  let unread := got == (← trainReadings optimizer .standard count false)
  let expected ← trainReadings optimizer .standard count true
  let found ← IO.mkRef none
  let checked ← trainReadings optimizer (checkSteps.compared device (← IO.mkRef 0) found) count true
  if unread && checked == expected && (← found.get).isNone then return
  let first := match (expected.toList.zip checked.toList).zipIdx.find? fun (pair, _) =>
      pair.1 != pair.2 with
    | none => "no update differs"
    | some (((loss, parameters, state), (loss', parameters', state')), k) =>
      s!"update {k + 1} is the first that differs; its loss bits differ: {loss != loss'}, its \
        parameter bits: {parameters != parameters'}, its optimizer-state bits: {state != state'}"
  let inside := (← found.get).getD "every copy of the parameters and every sample's result there \
    had the trainer's bytes"
  throw <| IO.userError s!"{name}: over {count} steps the step with a second session differs \
    from the trainer's. With nothing read between the steps the last bits differ: {!unread}. Read \
    after every step, {first}; {inside}"

/-- A run saved under a step with settings `a` is rejected under a step with settings `b` and
continues under `a` to the bits of a run that never stopped. A step whose `checkpoint` fails makes
`saveRun` fail with its message and leaves no generation in the run directory, and makes the
readback of the optimizer state fail with it too. A step whose `reset` fails makes
`Trainer.open` fail with its message. -/
def checkCheckpoints : IO Unit := do
  IO.FS.withTempDir fun directory => do
    let «open» (step : BatchStep) := (Trainer.create Steps.mlp
      { backend := .maintained .cuda, seed := 3, deterministic := true, reproducibleMatmul := true
        optimizer := optim.adam { lr := 0.01 } }).open (step := step)
    let named (settings : String) : BatchStep := .stateless rebuiltRun settings
    let whole ← «open» (named "a")
    for b in [0, 1, 2] do
      whole.step (batch := true) (Steps.batch b)
    let reference := (← whole.state).bits
    let saved ← «open» (named "a")
    for b in [0, 1] do
      saved.step (batch := true) (Steps.batch b)
    saved.saveRun (directory / "run")
    match ← ((← «open» (named "b")).loadRun (directory / "run")).toBaseIO with
    | .ok _ => throw <| IO.userError "a run saved under other step settings loaded"
    | .error e =>
      unless (e.toString.splitOn "other settings").length > 1 do
        throw <| IO.userError s!"a run saved under other step settings: {e}"
    let continued ← «open» (named "a")
    continued.loadRun (directory / "run")
    continued.step (batch := true) (Steps.batch 2)
    unless (← continued.state).bits == reference do
      throw <| IO.userError "a run continued under the same step settings differs from one that \
        never stopped"
    let message := "this step keeps state a run checkpoint does not hold"
    let refusing : BatchStep :=
      { BatchStep.stateless rebuiltRun with
        checkpoint := fun _ => throw <| IO.userError message }
    let session ← «open» refusing
    session.step (batch := true) (Steps.batch 0)
    match ← (session.saveRun (directory / "refused")).toBaseIO with
    | .ok _ => throw <| IO.userError "a step whose checkpoint fails saved a run"
    | .error e =>
      unless (e.toString.splitOn message).length > 1 do
        throw <| IO.userError s!"a step whose checkpoint fails: {e}"
    if ← (directory / "refused").pathExists then
      unless (← (directory / "refused").readDir).isEmpty do
        throw <| IO.userError "a refused save left a generation in the run directory"
    match ← (session.forOptimizerValues fun _ => pure ()).toBaseIO with
    | .ok _ => throw <| IO.userError "a step whose checkpoint fails read back its optimizer state"
    | .error e =>
      unless (e.toString.splitOn message).length > 1 do
        throw <| IO.userError s!"a step whose checkpoint fails, readback: {e}"
    let message := "this step cannot drop its optimizer history"
    let unresettable : BatchStep :=
      { BatchStep.stateless rebuiltRun with reset := fun _ => throw <| IO.userError message }
    match ← («open» unresettable).toBaseIO with
    | .ok _ => throw <| IO.userError "a step whose reset fails opened"
    | .error e =>
      unless (e.toString.splitOn message).length > 1 do
        throw <| IO.userError s!"a step whose reset fails: {e}"

/-- Run every check of this file. -/
@[no_expose] def run : IO Unit := do
  IO.println "=== CUDA batch steps written from the trainer's parts ==="
  let optimizers := [("Adam", optim.adam { lr := 0.01 }), ("AdaGrad", optim.adagrad { lr := 0.01 })]
  -- Two devices of one compute capability give one computation the same bits.
  let first ← currentDevice
  let other : UInt32 := if first == 0 then 1 else 0
  let two := (← deviceCount) ≥ 2 && (← getDeviceCapability first) == (← getDeviceCapability other)
  let device := if two then other else first
  for (name, optimizer) in optimizers do
    let reference ← train optimizer .standard
    unless (← train optimizer rebuilt) == reference do
      throw <| IO.userError s!"{name}: the step rebuilt from its parts differs from the trainer's"
    let inits ← IO.mkRef 0
    let seen ← IO.mkRef 0
    let resets ← IO.mkRef 0
    unless (← train optimizer (second device inits seen resets)) == reference do
      throw <| IO.userError s!"{name}: the step with a second session differs from the trainer's"
    unless (← inits.get) == 1 && (← seen.get) == 2 && (← resets.get) == 1 do
      throw <| IO.userError s!"{name}: the state of the step with a second session was made \
        {← inits.get} times, counted {← seen.get} steps and was reset {← resets.get} times, \
        not once, 2 and once"
    if two then run.checkSteps name optimizer device
  let placement := if two then "a second device, also over 16 steps read only at the end and read \
    after each, with each copy and each sample there checked" else "the same device"
  IO.println s!"  a step rebuilt from the trainer's parts and a step whose odd samples run on a \
    second session kept in its state, on {placement}: the trainer's parameter and loss bits, with \
    Adam's device step and AdaGrad's entrywise rule"
  checkCheckpoints
  IO.println "  a step's settings in run checkpoints, a step whose checkpoint or reset fails: ok"
  run.checkDrawingRecord
  IO.println "  the random counter of a step's own session, after the step fails or is put back: ok"
  run.checkBinary64Batch
  IO.println "  binary64 samples give the losses and parameters of the samples cast to binary32 \
    first, also under mixed precision: ok"

end TorchLeanTest.CUDA.BatchStep

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Memory
public import TorchLean.NN.Trainer.StepLog
public import TorchLean.NN.Data.Loader
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.Profiler.Run

/-!
# Prediction and Training

Prediction, dataset training, checkpoint restoration, stream training and alternating training on
`TorchLean.Trainer`: `Trainer.predict`, `Trainer.train`, `Trainer.load`, `Trainer.trainStream` and
`Trainer.trainAlternating`.

Each of them opens a `Session`. Training and restoration return a snapshot of its final state, and
prediction leaves the session's parameters unchanged. A program that needs a different training
loop opens the session itself with `trainer.open`. Two loops run on an open session:
`Session.Samples.runSteps` cycles batches of a dataset bound to it (`Session.bind`), or takes them
from a batch-order file, and hands the logged losses to an observer, and `Session.fullBatch` takes
full-batch steps and returns the mean loss before and after them.

Every loop here ends each iteration with `Profiler.step`, as a PyTorch loop calls `prof.step()`, so
a `Profiler.run` around any of them records the steps its schedule selects. Their work outside the
steps runs in profiler phases: `bind` (materializing the dataset), `eval` (mean losses, probes and
evaluation callbacks), `checkpoint` and `log`.

`Trainer.train` and `Trainer.trainStream` honour the replay options of `TrainOptions`: the state
before the first update (`saveInitial?`), the minibatches of a batch-order file (`batchOrder?`) and
a per-update log (`stepLog?`, a `Trainer.StepLog`).
-/

@[expose] public section

namespace TorchLean

namespace Trainer

/-- Take the next cyclic group from a finite stream, evaluating only the requested samples. -/
def nextCyclicBatch {α : Type} (context : String)
    (samples : TorchLean.Data.SampleStream α)
    (cursorRef : IO.Ref Nat) (batchSize : Nat) : IO (Array α) := do
  if hEmpty : samples.size = 0 then
    throw <| IO.userError s!"{context}: empty sample stream"
  else
    have hSize : 0 < samples.size := Nat.pos_of_ne_zero hEmpty
    let mut cursor ← cursorRef.get
    let mut batch : Array α := #[]
    for _ in [0:batchSize] do
      let i := cursor % samples.size
      batch := batch.push (samples.get ⟨i, Nat.mod_lt _ hSize⟩)
      cursor := cursor + 1
    cursorRef.set cursor
    pure batch

/-- Print the predictions of every probe under a title. -/
def Session.printProbes {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer) (probes : Array (Probe σ indices)) (title : String) :
    IO Unit := do
  unless probes.isEmpty do
    IO.println title
    for probe in probes do
      let prediction ← session.predict probe.input
      let expected :=
        match probe.expected with
        | some value => s!"  target={value}"
        | none => ""
      let inputText := if probe.inputText.isEmpty then "" else s!" {probe.inputText}"
      IO.println s!"  {probe.name}:{inputText}{expected}  prediction={Tensor.pretty prediction}"

/-- Restore the optional checkpoint named by the training options. -/
def Session.loadCheckpoint {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer) (path? : Option System.FilePath) : IO Unit := do
  match path? with
  | none => pure ()
  | some path => session.load path

/-- Write the optional checkpoint named by the training options. -/
def Session.saveCheckpoint {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer) (path? : Option System.FilePath) : IO Unit := do
  match path? with
  | none => pure ()
  | some path =>
      session.save path
      IO.println s!"  wrote checkpoint: {path}"

/--
Run the requested number of optimizer updates on the samples of a dataset bound to a session
(`Session.bind`).

Batches of `samplesPerStep` samples cycle through them from the first, so
`samplesPerStep := samples.size` steps on all of them every time. With `options.batchOrder?` the
batch of update `i` is the `i`-th group of the file instead (`Data.readBatchOrder`, an index
outside the samples is an error) and the run takes `min options.steps groups` updates. A step whose
loss is logged reads it back and passes it to `observe` with the number of completed steps, which
by default prints `step k: loss=…`; every other step updates without a host readback, unless
`around?` is given: then every update reads its loss back and runs as `around step update`, `step`
counting from zero (a `Trainer.StepLog.update` times and logs it). CUDA allocator state is sampled
at the configured cadence. The result is the number of updates taken, `0` without samples.
-/
def Session.Samples.runSteps {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices} {β : Type}
    [ToString β] (samples : Session.Samples trainer β) (options : TrainOptions)
    (observe : Nat → β → IO Unit := fun step loss => IO.println s!"step {step}: loss={loss}")
    (around? : Option (Nat → IO β → IO β) := none) :
    IO Nat := do
  let runtime := trainer.runtime.toConfig
  let order? ← options.batchOrder?.mapM (Data.readBatchOrder · options.samplesPerStep)
  let steps := order?.elim options.steps (min options.steps ·.size)
  let watchEvery := Memory.cadence runtime steps options.cudaMemorySampleEvery
  let mut memorySample? ← Memory.sample runtime watchEvery steps 0 none
  unless samples.size == 0 do
    let cursorRef ← IO.mkRef 0
    let indices : Data.SampleStream (Fin samples.size) := ⟨samples.size, id⟩
    for stepIndex in [0:steps] do
      let batch ← match order? with
        | some order => order[stepIndex]!.mapM fun i =>
            if h : i < samples.size then pure (⟨i, h⟩ : Fin samples.size) else
              throw <| IO.userError <|
                s!"Trainer.train: batch-order index {i} is outside the {samples.size} samples"
        | none => nextCyclicBatch "Trainer.train" indices cursorRef options.samplesPerStep
      let completedSteps := stepIndex + 1
      let reportDue := Trainer.isReportStep options.logEvery completedSteps
      match around? with
      | some around =>
          let loss ← around stepIndex (samples.step batch (loss := true))
          if reportDue then observe completedSteps loss
      | none =>
          if reportDue then
            observe completedSteps (← samples.step batch (loss := true))
          else
            samples.step batch
      memorySample? ←
        Memory.sample runtime watchEvery steps completedSteps memorySample?
      Profiler.step
  pure (if samples.size == 0 then 0 else steps)

/--
Take `steps` optimizer steps on `samples`, each on all of them (`Samples.runSteps` of `samples`
bound to the session, with `samplesPerStep := samples.size`), and return the evaluation-mode mean
loss over `samples` before the first and after the last. The session keeps the trained parameters,
so it predicts with them afterwards.

With `trainingLoss` the two losses are the training-mode ones of the first and the last step, which
batch-normalized models need: after a few steps their running statistics, which evaluation reads,
still lag the batch statistics. Steps measure those, so with `trainingLoss` zero steps are an error;
without it, zero steps measure the initial loss twice. Steps on no samples are an error. The samples
are those of the trainer's target and input (`autograd.Model.Target.Sample`): a tensor of the
output's shape for the default value target, class indices for `.labels`, a scalar no loss reads for
`.none`; the inputs are indices such as token ids for an index input (`indices := some n`).
-/
def Session.fullBatch {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer) (samples : Array (target.Sample Float σ indices)) (steps : Nat)
    (trainingLoss : Bool := false) : IO (Float × Float) := do
  if 0 < steps && samples.isEmpty then
    throw <| IO.userError "Session.fullBatch: no samples to take the steps on"
  if trainingLoss && steps = 0 then
    throw <| IO.userError <|
      "Session.fullBatch: the training-mode losses are those of the first and the last step; " ++
        "zero steps have none"
  let bound ← session.bind (.float (pure (Data.SampleStream.fromArray samples)))
  let options : TrainOptions := { steps, samplesPerStep := samples.size }
  if trainingLoss then
    let first ← IO.mkRef (none : Option Float)
    let last ← IO.mkRef (0 : Float)
    discard <| bound.runSteps { options with logEvery := 1 } fun _ loss => do
      if (← first.get).isNone then first.set (some loss)
      last.set loss
    return ((← first.get).getD 0, ← last.get)
  let before ← bound.meanLoss
  discard <| bound.runSteps options
  pure (before, ← bound.meanLoss)

/-- A trainer's settings as experiment config entries, each key prefixed with `name`. -/
def configEntries {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices) (name : String := "") :
    Array Trainer.ConfigEntry :=
  let entry (key value : String) : Trainer.ConfigEntry := { key := name ++ key, value }
  let run := trainer.runtime
  -- Settings the bits depend on are recorded when they differ from their defaults.
  let extra (keep : Bool) (key value : String) := if keep then #[entry key value] else #[]
  #[entry "optimizer" (toString run.optimizer),
    entry "arithmetic" (toString run.arithmetic),
    entry "precision" (toString run.precision),
    entry "device" run.device.cliName,
    entry "seed" (toString run.seed)] ++
    extra run.mixed.isSome "mixed" ((run.mixed.map toString).getD "") ++
    extra (run.lossScale != 1) "lossScale" (toString run.lossScale) ++
    extra run.deterministic "deterministic" "true" ++
    extra run.reproducibleMatmul "reproducibleMatmul" "true" ++
    extra run.reproducibleConv "reproducibleConv" "true"

/--
Write the training log when `options` enables one: an experiment record of the trainers' settings
and the training options, the checkpoint files, the caller's notes, and the loss history.
-/
def writeExperimentLog (config : Array Trainer.ConfigEntry) (options : TrainOptions)
    (history : Trainer.MetricHistory) : IO Unit := do
  if options.logDestination.isEnabled then
    let entry (key value : String) : Trainer.ConfigEntry := { key, value }
    let schedule := match options.scheduler with
      | some scheduler => #[entry "scheduler" (reprStr scheduler)]
      | none => #[]
    let checkpoint (name : String) : Option System.FilePath → Array Trainer.Artifact
      | some path => #[{ name, path, kind := "model" }]
      | none => #[]
    let experiment : Trainer.ExperimentLog :=
      { run :=
          { name := options.logTitle
            config := config ++ #[entry "steps" (toString options.steps),
              entry "samplesPerStep" (toString options.samplesPerStep)] ++ schedule }
        history
        artifacts := checkpoint "initial_checkpoint" options.loadCheckpoint? ++
          checkpoint "checkpoint" options.saveCheckpoint?
        notes := options.logNotes }
    Trainer.writeLog options.logDestination (experiment.toTrainLog options.logTitle)

/--
Predict one input, or with `batch := true` a leading axis of `batchSize` inputs, using the
trainer's model as initialized and its runtime settings.

The trainer keeps the untrained model, so predictions with the trained parameters come from the
result's `trained.predict`. Each call opens a fresh session, which instantiates the model and binds
the optimizer (and on CUDA uploads the parameters). For many inputs, open one session with
`trainer.open` and call `session.predict` in the loop.

Example:
```lean
-- The prediction of the freshly initialized parameters, a baseline to print before training.
def baseline (trainer : TorchLean.Trainer [2] [1]) : IO (Tensor Float [1]) :=
  trainer.predict ([0.25, -0.75] : Tensor Float [2])
```
-/
def predict {σ τ inputShape : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (input : Tensor (Sample.Entry Float indices) inputShape)
    (batch : Bool := false) (batchSize : Nat := 1)
    [BatchInput
      (Tensor (Sample.Entry Float indices) σ)
      (Tensor (Sample.Entry Float indices) (Shape.dim batchSize σ)) batch
      (Tensor (Sample.Entry Float indices) inputShape)] :
    IO (Tensor Float (match batch with | false => τ | true => Shape.dim batchSize τ)) := do
  let session ← trainer.open
  session.predict input (batch := batch) (batchSize := batchSize)

/--
Train the model with the loss and runtime settings stored in `trainer`.

The signature uses `Tensor Float`, but the run executes in the format `precision` selects, binary32
by default: `native` arithmetic instantiates the model over `Float32`, `Float`, `Half` or
`BFloat16`, and `ieee` over the `ExecFloat.Binary` of the same format (with `mixed`, CUDA runs
the passes in the narrower format and `precision` is the master's). The dataset is materialized in
that scalar (`Session.bind`): a `Float` dataset is rounded as its samples are used, and a generic
one (`Data.generate`) is built in it. Results are read back to `Float`.

The result stores the trained parameters together with prediction, reporting and state access
methods. `trained.verify center (radius := r)` (`TorchLean.Verify.Trainer`)
bounds the verifier graph lowered from the trained parameters. Add `(property := .topLabel label)`
when the verification goal is a class label. `trained.save path` writes the parameters, which
`trainer.load path data` restores.

A positive step count requires a nonempty materialized dataset. The run is `trainer.open`, a loop of
`step` and `finish`, and the reported losses are the evaluation-mode mean losses over `data` before
and after the loop. Set `reportLoss := false` to skip those two full passes over the dataset.

Example:
```lean
-- `trained` owns the parameters the run produced, while `trainer` keeps the untrained model.
def run (trainer : TorchLean.Trainer [2] [1])
    (data : Data.Dataset [2] [1]) : IO Unit := do
  let trained ← trainer.train data { steps := 200, logEvery := 25 }
  trained.printSummary
  let prediction ← trained.predict ([0.25, -0.75] : Tensor Float [2])
  IO.println s!"trained(heldout) = {reprStr prediction}"
```
-/
def train {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (data : Data.Dataset σ target.shape target.classes indices) (trainOptions : TrainOptions)
    (probes : Array (Probe σ indices) := #[]) : IO (TrainedModel σ τ Float indices) := do
  IO.ofExcept trainOptions.validate
  let session ← trainer.open (scheduler := trainOptions.scheduler)
  let runtime := trainer.runtime.toConfig
  let phase {β : Type} (name : String) (action : IO β) : IO β :=
    Profiler.stage .phase name runtime.isCUDA action
  let samples ← phase "bind" (session.bind data)
  if trainOptions.steps > 0 && samples.size == 0 then
    throw <| IO.userError
      "Trainer.train: no training samples; check the dataset and batch size (including drop_last)"
  phase "checkpoint" (Session.loadCheckpoint session trainOptions.loadCheckpoint?)
  phase "checkpoint" (Session.saveCheckpoint session trainOptions.saveInitial?)
  IO.println s!"dataset size = {samples.size}"
  let measure (label : String) : IO Float := phase "eval" do
    if trainOptions.reportLoss then
      let loss ← samples.meanLoss
      IO.println s!"mean_loss({label} training) = {loss}"
      pure loss
    else
      pure (0.0 / 0.0)
  let before ← measure "before"
  phase "eval" (Session.printProbes session probes "predictions before training")
  let stepLog? ← trainOptions.stepLog?.mapM (StepLog.open ·)
  let taken ← samples.runSteps trainOptions (around? := stepLog?.map fun log step update =>
    log.update step update)
  let after ← measure "after"
  if let some log := stepLog? then
    log.finish "Trainer.train" taken [("loss_before", before), ("loss_after", after)]
  phase "eval" (Session.printProbes session probes "predictions after training")
  phase "checkpoint" (Session.saveCheckpoint session trainOptions.saveCheckpoint?)
  let result ← session.finish { before, after }
  phase "log" <| writeExperimentLog (configEntries trainer) trainOptions
    ((Trainer.MetricHistory.single "loss").push 0 #[before] |>.push taken #[after])
  pure result

/--
Restore a checkpoint written by `TrainedModel.save` or `Checkpoint.State.save` and return it as a
trained result for this trainer's model, objective and runtime settings.

The stored `Float` state is cast into the run's scalar (`arithmetic`, `precision`). The cast is
exact when the checkpoint came from `TrainedModel.save` of a run in the same format or in a format
that embeds in it; otherwise each value is rounded. `data` is
evaluated once so that the report describes the restored parameters: `steps` is `0` and both losses
equal their mean loss on `data`. To continue training from the checkpoint, pass
`loadCheckpoint? := some path` in `TrainOptions`, and the optimizer and schedule start fresh at
step zero.

Example:
```lean
-- A restored result predicts, verifies and saves like the result of `trainer.train`.
def restore (trainer : TorchLean.Trainer [2] [1])
    (data : Data.Dataset [2] [1]) : IO (Trainer.TrainedModel [2] [1]) :=
  trainer.load "checkpoints/mlp.state" data
```
-/
def load {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (path : System.FilePath)
    (data : Data.Dataset σ target.shape target.classes indices) :
    IO (TrainedModel σ τ Float indices) := do
  let session ← trainer.open
  session.load path
  let loss ← session.eval data
  session.finish { before := loss, after := loss }

/--
Train a supervised model from a `Float` sample stream.

Generated-data examples use this when there is no fixed `Dataset` to hand to `trainer.train`.
`options` replaces the trainer's `Session.Config` fields except the seed, and the trainer keeps its
optimizer and arithmetic. The evaluation curve is measured on `evalSample` every `curveEvery`
updates (about 50 points over the run when it is `0`), and `onEval` receives the completed step
count, a label and a prediction function at every curve point. Update `i` trains on the samples
`sampleAt (i * samplesPerStep + k)`, or with `batchOrder?` on `sampleAt` of the indices of the
file's `i`-th group, and the run then takes `min steps groups` updates.

Example:
```lean
-- No fixed dataset here: a sample is generated per step, and the loss curve is measured on one
-- held-out sample every `curveEvery` updates.
def sampleAt (step : Nat) : Sample.Supervised Float [1] [1] :=
  let x := step.toFloat * 0.01
  { input := [x], target := [2.0 * x] }

def run (trainer : TorchLean.Trainer [1] [1]) (runtime : Session.Config) :
    IO (Trainer.StreamResult [1] [1]) :=
  trainer.trainStream runtime sampleAt
    { input := [0.5], target := [1.0] }
    { steps := 500, logEvery := 100 }
    (curveEvery := 50)
```
-/
def trainStream {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (options : Session.Config)
    (sampleAt : Nat → target.Sample Float σ indices)
    (evalSample : target.Sample Float σ indices)
    (trainOptions : TrainOptions)
    (curveEvery : Nat := 0)
    (onEval : Nat → String →
      (Tensor (Sample.Entry Float indices) σ → IO (Tensor Float τ)) → IO Unit :=
      fun _ _ _ => pure ()) :
    IO (StreamResult σ τ Float indices) := do
  IO.ofExcept trainOptions.validate
  let configured : TorchLean.Trainer σ τ target indices :=
    { trainer with
      runtime :=
        { trainer.runtime with toConfig := { options with seed := trainer.runtime.seed } } }
  let session ← configured.open (scheduler := trainOptions.scheduler)
  let runtime := configured.runtime.toConfig
  let phase {β : Type} (name : String) (action : IO β) : IO β :=
    Profiler.stage .phase name runtime.isCUDA action
  phase "checkpoint" (Session.loadCheckpoint session trainOptions.loadCheckpoint?)
  phase "checkpoint" (Session.saveCheckpoint session trainOptions.saveInitial?)
  let order? ← trainOptions.batchOrder?.mapM (Data.readBatchOrder · trainOptions.samplesPerStep)
  let stepLog? ← trainOptions.stepLog?.mapM (StepLog.open ·)
  let lossBefore ← phase "eval" (session.loss evalSample)
  let mut curve := (Trainer.MetricHistory.single "loss").push 0 #[lossBefore]
  phase "eval" (onEval 0 "before training" session.predict)
  let mut currentLoss := lossBefore
  let steps := order?.elim trainOptions.steps (min trainOptions.steps ·.size)
  let every : Nat := if curveEvery = 0 then Nat.max 1 (steps / 50) else curveEvery
  let watchEvery := Memory.cadence runtime steps trainOptions.cudaMemorySampleEvery
  let mut memorySample? ← Memory.sample runtime watchEvery steps 0 none
  for stepIndex in [0:steps] do
    let mut batch : Array (target.Sample Float σ indices) := #[]
    for offset in [0:trainOptions.samplesPerStep] do
      let index := match order? with
        | some order => (order[stepIndex]!)[offset]!
        | none => stepIndex * trainOptions.samplesPerStep + offset
      batch := batch.push (sampleAt index)
    let completedSteps := stepIndex + 1
    let logDue := Trainer.isReportStep trainOptions.logEvery completedSteps
    match stepLog? with
    | some log =>
        let stepLoss ← log.update stepIndex (session.step (batch := true) batch (loss := true))
        if logDue then IO.println s!"step {completedSteps}: loss={stepLoss}"
    | none =>
        if logDue then
          let stepLoss ← session.step (batch := true) batch (loss := true)
          IO.println s!"step {completedSteps}: loss={stepLoss}"
        else
          session.step (batch := true) batch
    memorySample? ← Memory.sample runtime watchEvery steps completedSteps memorySample?
    if completedSteps < steps && Trainer.isReportStep every completedSteps then
      currentLoss ← phase "eval" (session.loss evalSample)
      curve := curve.push completedSteps #[currentLoss]
      phase "eval" (onEval completedSteps s!"step {completedSteps}" session.predict)
    Profiler.step
  if steps > 0 then
    currentLoss ← phase "eval" (session.loss evalSample)
    curve := curve.push steps #[currentLoss]
  phase "eval" (onEval steps "after training" session.predict)
  if let some log := stepLog? then
    log.finish "Trainer.trainStream" steps
      [("loss_before", lossBefore), ("loss_after", currentLoss)]
  phase "checkpoint" (Session.saveCheckpoint session trainOptions.saveCheckpoint?)
  let trained ← session.finish { before := lossBefore, after := currentLoss }
  phase "log" (writeExperimentLog (configEntries configured) trainOptions curve)
  pure { trained := trained, curve := curve }

/--
Train two supervised models from coupled `Float` streams, alternating their updates.

Step `i` updates the first model on `firstSampleAt i`, then the second once per sample in
`secondSamplesAt i`. `evalTotal predictFirst predictSecond` computes the recorded curve from the
two prediction functions alone, and both trained results report that value as their before and
after losses. `samplesPerStep` must be `1`, checkpoint paths and the replay options (an initial
state, a batch order, a per-update log) are rejected, and both trainers must use the same
arithmetic.

Each model trains on its own loss, which is never differentiated through the other model, so an
adversarial generator loss cannot be expressed.
-/
def trainAlternating {σ₁ τ₁ σ₂ τ₂ : Shape}
    (first : TorchLean.Trainer σ₁ τ₁)
    (second : TorchLean.Trainer σ₂ τ₂)
    (options : Session.Config)
    (firstSampleAt : Nat → Sample.Supervised Float σ₁ τ₁)
    (secondSamplesAt : Nat → Array (Sample.Supervised Float σ₂ τ₂))
    (evalTotal :
      (Tensor Float σ₁ → IO (Tensor Float τ₁)) →
      (Tensor Float σ₂ → IO (Tensor Float τ₂)) →
      IO Float)
    (trainOptions : TrainOptions)
    (curveEvery : Nat := 1) :
    IO (AlternatingResult σ₁ τ₁ σ₂ τ₂) := do
  unless trainOptions.samplesPerStep = 1 do
    throw <| IO.userError <|
      "Trainer.trainAlternating: samplesPerStep must be 1; " ++
        "each callback already defines one model's update stream"
  match trainOptions.loadCheckpoint?, trainOptions.saveCheckpoint?, trainOptions.saveInitial? with
  | none, none, none => pure ()
  | _, _, _ =>
      throw <| IO.userError
        "Trainer.trainAlternating: one checkpoint path cannot represent two model states"
  match trainOptions.batchOrder?, trainOptions.stepLog? with
  | none, none => pure ()
  | _, _ =>
      throw <| IO.userError <|
        "Trainer.trainAlternating: a batch order and a per-update log describe one model's " ++
          "updates; each callback defines its model's own stream"
  let firstConfigured : TorchLean.Trainer σ₁ τ₁ :=
    { first with
      runtime := { first.runtime with toConfig := { options with seed := first.runtime.seed } } }
  let secondConfigured : TorchLean.Trainer σ₂ τ₂ :=
    { second with
      runtime := { second.runtime with toConfig := { options with seed := second.runtime.seed } } }
  if firstConfigured.runtime.arithmetic != secondConfigured.runtime.arithmetic ||
      firstConfigured.runtime.precision != secondConfigured.runtime.precision then
    throw <| IO.userError
      "Trainer.trainAlternating: both trainers must use the same arithmetic and precision"
  let firstSession ← firstConfigured.open (scheduler := trainOptions.scheduler)
  let secondSession ← secondConfigured.open (scheduler := trainOptions.scheduler)
  let runtime := firstConfigured.runtime.toConfig
  let phase {β : Type} (name : String) (action : IO β) : IO β :=
    Profiler.stage .phase name runtime.isCUDA action
  let evaluate := phase "eval" (evalTotal firstSession.predict secondSession.predict)
  let lossBefore ← evaluate
  let mut curve := (Trainer.MetricHistory.single "loss").push 0 #[lossBefore]
  let mut currentLoss := lossBefore
  let steps := trainOptions.steps
  let every := Nat.max 1 curveEvery
  let watchEvery := Memory.cadence runtime steps trainOptions.cudaMemorySampleEvery
  let mut memorySample? ← Memory.sample runtime watchEvery steps 0 none
  for stepIndex in [0:steps] do
    firstSession.step (firstSampleAt stepIndex)
    for sample in secondSamplesAt stepIndex do
      secondSession.step sample
    let completedSteps := stepIndex + 1
    memorySample? ← Memory.sample runtime watchEvery steps completedSteps memorySample?
    let curveDue := completedSteps < steps && Trainer.isReportStep every completedSteps
    let logDue :=
      completedSteps < steps && Trainer.isReportStep trainOptions.logEvery completedSteps
    if curveDue || logDue then
      currentLoss ← evaluate
      if curveDue then
        curve := curve.push completedSteps #[currentLoss]
      if logDue then
        IO.println s!"step {completedSteps}: loss={currentLoss}"
    Profiler.step
  if steps > 0 then
    currentLoss ← evaluate
    curve := curve.push steps #[currentLoss]
    if Trainer.isReportStep trainOptions.logEvery steps then
      IO.println s!"step {steps}: loss={currentLoss}"
  let progress : Trainer.LossProgress Float := { before := lossBefore, after := currentLoss }
  let firstResult ← firstSession.finish progress
  let secondResult ← secondSession.finish progress
  phase "log" <| writeExperimentLog (configEntries firstConfigured "first." ++
    configEntries secondConfigured "second.") trainOptions curve
  pure { first := firstResult, second := secondResult, curve := curve }

end Trainer

end TorchLean

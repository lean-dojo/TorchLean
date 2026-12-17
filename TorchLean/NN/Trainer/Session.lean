/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint
public import TorchLean.NN.Trainer.Results
public import TorchLean.NN.Trainer.Run
public import TorchLean.NN.Trainer.RunCheckpoint
public import TorchLean.NN.Data.Dataset
public import TorchLean.NN.Sequential.Execution
public import TorchLean.NN.IR.Lowering
public import TorchLean.NN.Trainer.Runner -- shake: keep

/-!
# Training Sessions

`trainer.train` owns the optimizer loop. A `Session` is the same trainer with the loop handed to
the caller:

```lean
let session ← trainer.open
for step in [0:steps] do
  let loss ← session.step (sampleAt step) (loss := true)
  if step % 100 = 0 then IO.println s!"step {step}: loss={loss}"
let after ← session.eval data
let trained ← session.finish { before, after }
```

Opening a session instantiates the model under the trainer's runtime settings and binds the
trainer's optimizer. `step` applies one update and, with `loss := true`, returns its loss.
`predict`, `loss` and `eval` run the current parameters in evaluation mode. `bind` materializes a
dataset once in the scalar the session executes in, where a generic dataset is built, and `eval`
and `Trainer.train` read datasets through it. `state`, `save` and `load` read or replace the
parameters, and `finish` snapshots the current state as a `Result`.

`trainer.open` uses `Float` at the boundary and executes in the scalar selected by
`RunConfig.arithmetic` and `RunConfig.precision`. `trainer.open (.cpu α)` keeps the scalar `α`
through inputs, state, predictions, losses, reports and checkpoints on CPU (`Session.Scalar`). Both
share one session and snapshot implementation, and `Trainer.train` itself is built from `open`, a
loop of `step` and `finish`. `saveRun` and `loadRun` write and continue a run checkpoint, and
`forStateValues` and `forOptimizerValues` read the parameters and the optimizer state as binary64
values.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats.Native (Half BFloat16)

namespace Trainer

/-- The `Trainer.Mean.value` of the losses `lossAt` of `count` samples taken in index order, zero
when there are none: the mean that a batch update reports, so the sample count is never rounded
into `α`. -/
private def meanLossOf {α : Type} [Context α] (count : Nat)
    (lossAt : Fin count → IO α) : IO α := do
  if h : 0 < count then
    let mut loss := Trainer.Mean.single count (← lossAt ⟨0, h⟩)
    for h : index in [1:count] do
      loss := loss.push count (← lossAt ⟨index, h.2.1⟩)
    return loss.value count
  else
    pure 0

/--
The samples of a dataset materialized once in the scalar that a session of `trainer` executes in,
read by index (`Session.bind`). A step builds the samples at its indices from the materialized
stream, unless it reads the indices of the step before: it then takes the samples that step built,
which the value keeps until a step reads other indices. `meanLoss` builds each sample it reads.
The kept samples equal the samples a rebuild would produce, since each sample is a function of its
index. For a `Float` dataset, whose entries are rounded into the session's scalar, this also needs
the thread's floating-point environment to stay at Lean's default, round to nearest even; native
TorchLean calls change it only while they run. Steps and losses run in the session that bound
them, and losses are read back in its boundary scalar `β`.
-/
structure Session.Samples {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (trainer : TorchLean.Trainer σ τ target indices) (β : Type) where
  private mk ::
  /-- Number of samples. -/
  size : Nat
  private updateWithLoss : Array (Fin size) → IO β
  private update : Array (Fin size) → IO Unit
  private sampleLoss : Fin size → IO β

namespace Session.Samples
variable {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices} {β : Type}

/-- One optimizer update of the session on the samples at `positions`, a batch as
`Session.step (batch := true)` takes one; `loss := true` returns its mean loss. -/
opaque step (samples : Samples trainer β) (positions : Array (Fin samples.size))
    (loss : Bool := false) : IO (match loss with | false => Unit | true => β) := by
  cases loss with
  | false => exact samples.update positions
  | true => exact samples.updateWithLoss positions

/-- The evaluation-mode mean loss of the samples under the session's current parameters, in index
order as `Session.loss (batch := true)` takes it, zero when there are none. -/
opaque meanLoss [Storage β] [Context β] (samples : Samples trainer β) : IO β :=
  meanLossOf samples.size samples.sampleLoss

/-- Package `size` samples from the session's three per-index actions: an update that returns
the loss, an update without it, and the evaluation-mode loss of one sample. Used at the trainer
implementation boundary. -/
opaque create (size : Nat) (stepWithLoss : Array (Fin size) → IO β)
    (step : Array (Fin size) → IO Unit) (loss : Fin size → IO β) : Samples trainer β :=
  ⟨size, stepWithLoss, step, loss⟩

end Session.Samples

/--
A dataset that can be materialized in each scalar a session can execute in: the boundary scalar
`β` of a typed session, and the carrier of each configured arithmetic and precision. Each field is
an action, and a session runs only the one for its own scalar (`Session.bind`).
-/
structure Session.Materializations (σ : Shape) (target : autograd.Model.Target) (β : Type)
    [Storage β] (indices : Option Nat := none) where
  private mk ::
  /-- In the boundary scalar. -/
  boundary : IO (Data.SampleStream (target.Sample β σ indices))
  /-- In native binary64. -/
  nativeBinary64 : IO (Data.SampleStream (target.Sample Float σ indices))
  /-- In native binary32. -/
  nativeBinary32 : IO (Data.SampleStream (target.Sample Float32 σ indices))
  /-- In native binary16. -/
  nativeBinary16 : IO (Data.SampleStream (target.Sample Half σ indices))
  /-- In native bfloat16. -/
  nativeBFloat16 : IO (Data.SampleStream (target.Sample BFloat16 σ indices))
  /-- In IEEE binary64. -/
  ieeeBinary64 : IO (Data.SampleStream (target.Sample
    (FloatLib.Floats.ExecFloat.Binary (exponentBits := 11) (fractionBits := 52)) σ indices))
  /-- In IEEE binary32. -/
  ieeeBinary32 : IO (Data.SampleStream (target.Sample
    (FloatLib.Floats.ExecFloat.Binary (exponentBits := 8) (fractionBits := 23)) σ indices))
  /-- In IEEE binary16. -/
  ieeeBinary16 : IO (Data.SampleStream (target.Sample
    (FloatLib.Floats.ExecFloat.Binary (exponentBits := 5) (fractionBits := 10)) σ indices))
  /-- In IEEE bfloat16. -/
  ieeeBFloat16 : IO (Data.SampleStream (target.Sample
    (FloatLib.Floats.ExecFloat.Binary (exponentBits := 8) (fractionBits := 7)) σ indices))

/--
A trainer with its model instantiated and the optimizer loop owned by the caller.

Obtain one with `trainer.open`, or `trainer.open (.cpu α)` for `α`. The session type is indexed by
the trainer it runs, so the state layout `trainer.model.stateShapes` is available to `state` and
`load`. Updates run stateful layers in training mode, while `predict`, `loss`, and `eval` use
evaluation mode.
-/
structure Session {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (trainer : TorchLean.Trainer σ τ target indices) (α : Type := Float)
    [Storage α] where
  private mk ::
  private updateWithLoss : Array (target.Sample α σ indices) → IO α
  private update : Array (target.Sample α σ indices) → IO Unit
  private updateCount : IO Nat
  private sampleLoss : target.Sample α σ indices → IO α
  private forward : Tensor (Sample.Entry α indices) σ → IO (Tensor α τ)
  private readState : IO (TensorPack α (Model.stateShapes trainer.model))
  private visitStateValues : (FloatArray → IO Unit) → IO Unit
  private writeState : TensorPack α (Model.stateShapes trainer.model) → IO Unit
  private snapshot : Trainer.LossProgress α → IO (TrainedModel σ τ α indices)
  private collectRun : IO ByteArray
  private takeRun : ByteArray → IO ℕ
  private visitOptimizerValues : (FloatArray → IO Unit) → IO Unit
  private bindData :
    Session.Materializations σ target α indices → IO (Trainer.Session.Samples trainer α)

namespace Session
variable {α : Type} [Storage α]

/-- Construct a session at the trainer implementation boundary. The readers of state and optimizer
values, the run checkpoint actions and the binding of datasets are optional; a session built
without one fails when it is asked for it. -/
opaque create {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (trainer : TorchLean.Trainer σ τ target indices)
    (stepWithLoss : Array (target.Sample α σ indices) → IO α)
    (step : Array (target.Sample α σ indices) → IO Unit)
    (steps : IO Nat)
    (loss : target.Sample α σ indices → IO α)
    (predict : Tensor (Sample.Entry α indices) σ → IO (Tensor α τ))
    (state : IO (TensorPack α (Model.stateShapes trainer.model)))
    (setState : TensorPack α (Model.stateShapes trainer.model) → IO Unit)
    (finish : Trainer.LossProgress α → IO (TrainedModel σ τ α indices))
    (forStateValues : (FloatArray → IO Unit) → IO Unit := fun _ =>
      throw <| IO.userError "TorchLean.Trainer.Session: this session lists no state values")
    (runCheckpoint : IO ByteArray :=
      throw <| IO.userError "TorchLean.Trainer.Session: this session has no run checkpoints")
    (installRun : ByteArray → IO ℕ := fun _ =>
      throw <| IO.userError "TorchLean.Trainer.Session: this session has no run checkpoints")
    (forOptimizerValues : (FloatArray → IO Unit) → IO Unit := fun _ =>
      throw <| IO.userError "TorchLean.Trainer.Session: this session lists no optimizer state")
    (bind : Materializations σ target α indices → IO (Samples trainer α) := fun _ =>
      throw <| IO.userError "TorchLean.Trainer.Session: this session binds no datasets") :
    Session trainer α :=
  ⟨stepWithLoss, step, steps, loss, predict, state, forStateValues, setState, finish,
    runCheckpoint, installRun, forOptimizerValues, bind⟩

end Session

namespace Session
variable {α : Type} [Storage α]

/-- Replace the live parameters and buffers in the session's scalar. -/
opaque setState {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (state : TensorPack α (Model.stateShapes trainer.model)) : IO Unit :=
  session.writeState state

/--
Apply one optimizer update, optionally returning the loss.

Pass one sample, or use `batch := true` with a nonempty array. A batch averages per-sample
gradients at the same parameter point and counts as one update. `loss := true` returns the mean
loss of those forward passes, and the default skips reading the loss back. A step that fails, in a
forward, in the update, after it or in reading its loss, rethrows, and the parameters, the buffers,
the optimizer state, the random counter and the number of completed steps are as they were before
it. A custom step's own state (`ScalarTrainer.BatchStep`) and the replays the trainer keeps are not
part of this.

Example:
```lean
-- 100 updates on one sample, with its evaluation-mode loss measured before and after them.
def descend (trainer : TorchLean.Trainer [2] [1]) : IO (Trainer.TrainedModel [2] [1]) := do
  let session ← trainer.open
  let sample : Sample.Supervised Float [2] [1] := { input := [1.0, 0.0], target := [1.0] }
  let before ← session.loss sample
  for _ in List.range 100 do
    session.step sample
  let after ← session.loss sample
  session.finish { before := before, after := after }
```
-/
opaque step {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices} {Input : Type}
    (session : Session trainer α) (sample : Input) (batch : Bool := false) (loss : Bool := false)
    [BatchInput (target.Sample α σ indices)
      (Array (target.Sample α σ indices)) batch Input] :
    IO (match loss with | false => Unit | true => α) := by
  have inputType := BatchInput.type_eq (single := target.Sample α σ indices)
    (many := Array (target.Sample α σ indices)) (batch := batch)
  subst Input
  let samples : Array (target.Sample α σ indices) := by
    cases batch with
    | false => exact #[sample]
    | true => exact sample
  cases loss with
  | false => exact session.update samples
  | true => exact session.updateWithLoss samples

/-- Number of optimizer updates applied so far. -/
opaque steps {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) : IO Nat :=
  session.updateCount

/-- Evaluate samples in index order and return the `Trainer.Mean.value` of their losses,
the mean that a batch update reports, so the sample count is never rounded into `α`. -/
opaque meanLoss [Context α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (samples : Data.SampleStream (target.Sample α σ indices)) : IO α :=
  meanLossOf samples.size fun index => session.sampleLoss (samples.get index)

/--
Evaluation-mode loss under the current parameters.

`batch := true` takes a lazy sample stream and returns its ordered mean, or zero when empty.
-/
opaque loss [Context α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices} {Input : Type}
    (session : Session trainer α) (sample : Input) (batch : Bool := false)
    [BatchInput (target.Sample α σ indices)
      (Data.SampleStream (target.Sample α σ indices)) batch Input] : IO α := by
  have inputType := BatchInput.type_eq (single := target.Sample α σ indices)
    (many := Data.SampleStream (target.Sample α σ indices)) (batch := batch)
  subst Input
  cases batch with
  | false => exact session.sampleLoss sample
  | true => exact meanLoss session sample

/--
Evaluation-mode prediction under the current parameters.

With `batch := true`, map over the leading axis of length `batchSize`, including an empty axis.
-/
opaque predict {σ τ inputShape : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) (input : Tensor (Sample.Entry α indices) inputShape)
    (batch : Bool := false) (batchSize : Nat := 1)
    [BatchInput
      (Tensor (Sample.Entry α indices) σ) (Tensor (Sample.Entry α indices) (Shape.dim batchSize σ))
      batch (Tensor (Sample.Entry α indices) inputShape)] :
    IO (Tensor α (match batch with | false => τ | true => Shape.dim batchSize τ)) :=
  Trainer.predictWith session.forward input (batch := batch) (batchSize := batchSize)

/-- Read the current parameters and buffers in the session's scalar. -/
opaque state {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) :
    IO (TensorPack α (Model.stateShapes trainer.model)) :=
  session.readState

/--
The current parameters and buffers as binary64 values, row-major, handed to `visit` one tensor at
a time and in order, so that only one tensor's values are held: the runtime scalar's values,
widened exactly, which are `state`'s for a `Float` session. A binary32 or binary64 parameter
updated on a GPU is read from the device without building a host tensor (and without refreshing
the host copy, so each call reads it again); other parameters are read from the host, after
synchronizing it as `state` does.
-/
opaque forStateValues {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) (visit : FloatArray → IO Unit) : IO Unit :=
  session.visitStateValues visit

/-- `forStateValues`, collected: every state tensor's binary64 values, in order. -/
def stateValues {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) : IO (Array FloatArray) := do
  let out ← IO.mkRef #[]
  session.forStateValues fun values => out.modify (·.push values)
  out.get

/--
The optimizer's state as binary64 values, row-major, handed to `visit` one tensor at a time: every
value the next update reads that the settings do not fix. For an optimizer that updates on a GPU
(Adam, AdamW, Muon and SOAP on CUDA) these are the moments, statistics and bases the device holds,
by parameter, and then one array of every parameter's step count and Adam's, AdamW's and SOAP's
two bias-correction powers (`Checkpoint.Optimizer.forValues`). For one that updates on the host
they are its state tensors by parameter, and then one array of every parameter's counts, flags and
scalars such as the same powers (`optim.Optimizer.stateValues?`); an optimizer that does not list
them fails. Rates and coefficients, which the settings and the schedule fix, are not included.
Nothing changes.

Counts are converted with `Nat.toFloat`, so they are exact up to $2^{53}$, the range in which every
integer is a binary64 value; above it two different counts can give the same value.
-/
opaque forOptimizerValues {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) (visit : FloatArray → IO Unit) : IO Unit :=
  session.visitOptimizerValues visit

/--
Snapshot the current parameters as a trained `Result`.

The report records the number of updates applied so far, the runtime arithmetic and the losses
supplied by the caller, typically from `eval` before and after the loop. Later session updates or
checkpoint loads do not change the result's parameters, predictions or verification.

Example:
```lean
-- `finish` measures nothing itself, and the report keeps the `before` and `after` passed in.
def package {trainer : TorchLean.Trainer [2] [1]}
    (session : Trainer.Session trainer) (before after : Float) :
    IO (Trainer.TrainedModel [2] [1]) :=
  session.finish { before := before, after := after }
```
-/
opaque finish {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) (loss : Trainer.LossProgress α) :
    IO (TrainedModel σ τ α indices) :=
  session.snapshot loss

/--
Materialize `data` once in the scalar the session executes in (`Data.Dataset.materialize`), for
`Samples.step` and `Samples.meanLoss` to read by index: a `Float` dataset is rounded into that
scalar entry by entry, and a generic one is built in it. `eval` and `Trainer.train` read datasets
this way, so a generator computes in the run's arithmetic: $(2^{24} + 1) - 2^{24}$ is `0` in a
binary32 run, where building it in `Float` and rounding would give `1`.
-/
opaque bind [Context α] [FromFloat α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) (data : Data.Dataset σ target.shape target.classes indices) :
    IO (Samples trainer α) :=
  session.bindData
    { boundary := data.materialize
      nativeBinary64 := data.materialize (convert := fun tensor => tensor)
      nativeBinary32 := data.materialize (convert := TensorTransfer.float32OfFloat)
      nativeBinary16 := data.materialize (convert := TensorTransfer.halfOfFloat)
      nativeBFloat16 := data.materialize (convert := TensorTransfer.bfloat16OfFloat)
      ieeeBinary64 := data.materialize
      ieeeBinary32 := data.materialize
      ieeeBinary16 := data.materialize
      ieeeBFloat16 := data.materialize }

/-- Mean loss over a dataset in evaluation mode, the dataset materialized in the scalar the session
executes in (`bind`). -/
def eval [Context α] [FromFloat α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (data : Data.Dataset σ target.shape target.classes indices) : IO α := do
  (← session.bind data).meanLoss

/-- Write the current parameters with `Checkpoint.State.save`. -/
def save [Checkpoint.Encoding α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (path : System.FilePath) : IO Unit := do
  Checkpoint.State.save (← session.state) path

/--
The bytes of a run checkpoint of the session as it is now (`RunCheckpoint.Snapshot.encode`):
what the next steps depend on, namely the parameters and buffers, the optimizer state, the
random counter dropout draws from, the number of completed steps, and the run's settings. This
holds for every optimizer, on the host and on CUDA: the state of an optimizer that updates on
the host is stored by parameter (`optim.Optimizer.stateValues?`; a custom optimizer that does not
list its values is rejected), and the state a GPU holds (Adam, AdamW, Muon, SOAP) is read from the
device. Nothing changes. It fails before the first step, and for a model that has no identity
(`nn.Sequential.identity`).
-/
opaque encodeRun {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α) : IO ByteArray :=
  session.collectRun

/-- Continue the run whose checkpoint is `bytes` (`encodeRun`): replace the parameters,
buffers, optimizer state, random counter and completed-step count, and return that count. Bytes
that are no run checkpoint, a run saved with other settings, with another objective (a custom
one by its name) or with a model of another identity (`nn.Sequential.identity`: its operations in
training and in evaluation mode), and a state that does not fit the session are rejected before
any value of the session changes. Three things are not compared, so the caller must keep them
the same: the program of a custom objective, whatever the model identity does not capture
(such as the computation of a buffer update), and the scalar's arithmetic beyond its checkpoint
format (`RunCheckpoint.settings`). -/
opaque installRun {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (bytes : ByteArray) : IO ℕ :=
  session.takeRun bytes

/--
Write a run checkpoint of the session (`encodeRun`) into the directory `path`
(`RunCheckpoint.save` on `RunCheckpoint.Store.io path`). `loadRun` continues from it in a session
of the same model, objective and settings. With the same batches afterwards, the continued run
repeats the steps the first run would have taken. This is tested, not proved: the CUDA step tests
(`TorchLeanTest.CUDA.Steps`) check that a continued run ends with the parameter and
optimizer-state bits of a run that never stopped, for each built-in optimizer.

Each save writes a new generation file `path/run-…` and then replaces the file `path/current` that
names it, so a load reads one whole generation, and removes the generations before the previous one.
A session steps, saves and loads one at a time. Saves into one directory, from this process or
another, run one after another (the lock of `RunCheckpoint.Store.io`), so sessions may share a run
directory, and a load reads the generation of the save that published last; a load during two later
saves can fail, but it never mixes generations. Before it returns, a save asks the system to sync
the files it writes, their names in the directory and the name of every directory on the path of the
run directory, which it creates where missing, and of the targets of symbolic links on it, in each
parent that it may read (`Checkpoint.writeAtomically`, `Checkpoint.createDirAll`), so they survive a
power loss where the platform and the file system sync them (`Checkpoint.syncPath`). Replacing
`current` is atomic on local filesystems. The process-wide kernel settings, deterministic algorithms
and the matrix-product kernel, are assumed to be those the settings select: a trainer opened earlier
in the process can leave deterministic algorithms on. The first save comes after the first step.
-/
def saveRun {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (path : System.FilePath) : IO Unit := do
  let bytes ← session.encodeRun
  RunCheckpoint.save (RunCheckpoint.Store.io path) (← session.steps) bytes

/-- Continue the run that `saveRun` wrote into `path` (`installRun` of the published
generation). A directory with nothing published is rejected. -/
def loadRun {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (path : System.FilePath) : IO Unit := do
  let some bytes ← RunCheckpoint.load (RunCheckpoint.Store.io path)
    | throw <| IO.userError s!"Trainer.Session.loadRun: {path} holds no published run"
  discard <| session.installRun bytes

/--
Replace the current model state from a checkpoint written by `save` or `TrainedModel.save`.

The optimizer history and the completed-step count are kept. To restart training with a fresh
optimizer and schedule, load the checkpoint into a freshly opened session.
-/
def load [Checkpoint.Encoding α] {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} {trainer : TorchLean.Trainer σ τ target indices}
    (session : Session trainer α)
    (path : System.FilePath) : IO Unit := do
  setState session (← Checkpoint.State.load (Model.stateShapes trainer.model) path)

end Session

/--
The model of `trainer` with the parameters and buffers `state`, checked by
`nn.Sequential.validate` and lowered to the verifier IR (`IR.lowerForward`) once, on first use,
each slot trainable as its role in `nn.Sequential.roles` says. The verifier IR lowers a forward of
one value input, so a model of index inputs has no lowering, and the result says so.
-/
def lowerState {σ τ : Shape} {target : autograd.Model.Target} {α : Type}
    [TorchLean.Storage α] [Context α] {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (state : TensorPack α (Model.stateShapes trainer.model)) :
    Thunk (Except String (IR.LoweredGraph α)) :=
  match indices, trainer, state with
  | none, trainer, state => Thunk.mk fun _ => do
    nn.Sequential.validate trainer.model
    IR.lowerForward (nn.Sequential.forward trainer.model (α := α)) state
      (nn.Sequential.roles trainer.model)
  | some _, _, _ => Thunk.mk fun _ =>
    .error "TorchLean→IR: the verifier IR lowers models of a value input, and this model's input \
      is an index tensor"

/--
Build a session for a runtime scalar `α` and a public scalar `β`.

The opening path supplies the conversions and optionally the lowering of the trained state for
`trained.verify`. Typed opening uses identity conversions, preserving inputs, losses, and state
without requiring bound-arithmetic instances. `bind` reads the dataset materialized in `α`
through `select`.

Given `binary64?`, `step` hands its samples to the trainer as binary64 samples
(`Runner.Batch.binary64`): a trainer with its own step records their value inputs with the values
of their conversion (`TensorTransfer.ofFloatTensor`), which for the stock instances is `castTensor`,
and on CUDA uploads them without host tensors in `α` where the scalar allows it
(`Session.inputBinary64`).

`nospecialize` keeps this setup routine from generating a copy of the runner and stepper stack
for each runtime scalar. A session performs this setup once and reuses the bound optimizer. On
CUDA, `step` runs each batch step (`ScalarTrainer.BatchStep`); its settings are part of what a
run checkpoint compares. So is `α`, by its checkpoint format, with the model's identity rendered
in it (`RunCheckpoint.settings`): a run continues only in the scalar it was saved in.
-/
@[nospecialize]
def openSession {σ τ : Shape} {target : autograd.Model.Target} {α β : Type}
    [TorchLean.Storage α] [Context α]
    [FromFloat α] [TensorTransfer α] [Checkpoint.Encoding α]
    [TorchLean.Storage β] [Checkpoint.Encoding β]
    {indices : Option Nat} (trainer : TorchLean.Trainer σ τ target indices)
    (scheduler : Option Schedule)
    (toRuntime : β → α)
    (readTensor : {shape : Shape} → Tensor α shape → IO (Tensor β shape))
    (readScalar : α → IO β)
    (initialState? : Option (TensorPack α (Model.stateShapes trainer.model)) := none)
    (scalarFormat? : Option String := none)
    (lower? :
      Option (TensorPack α (Model.stateShapes trainer.model) → LoweredModel) := none)
    -- `toRuntime` on every entry of a tensor. Callers that know both scalar types pass a version
    -- compiled for them: this routine is not specialized, so the default loop calls `toRuntime`
    -- and the storage operations through generic closures for every element.
    (castTensor : {s : Shape} → Tensor β s → Tensor α s := fun t => Tensor.map toRuntime t)
    -- The dataset materialized in `α`, from those `Session.bind` gives.
    (select : Session.Materializations σ target β indices →
      IO (Data.SampleStream (target.Sample α σ indices)))
    (step : ScalarTrainer.BatchStep := .standard)
    -- The samples given to `step` as binary64 samples (`Runner.Batch.binary64`), whose value
    -- inputs the trainer converts as it records them, instead of cast with `castTensor` first.
    (binary64? : Option (target.Sample β σ indices → target.Sample Float σ indices) := none) :
    IO (Session trainer β) := do
  let runner ← Runner.instantiate trainer.model trainer.objective
    trainer.runtime.toConfig (α := α) (initialState? := initialState?) (step := step)
    (accepts := trainer.accepts)
  let stepper ← runner.stepper trainer.runtime.optimizer scheduler
  -- A step whose loss `readScalar` fails to read is undone.
  let lossStep (samples : Runner.Batch α σ target indices) : IO β := do
    let back ← stepper.save
    let lossValue ← stepper.stepBatch samples (loss := true)
    tryCatch (readScalar lossValue) fun error => do
      back
      throw error
  let cast (sample : target.Sample β σ indices) : target.Sample α σ indices :=
    Sample.Supervised.map (Sample.Entry.mapTensor castTensor indices)
      (Sample.Entry.mapTensor castTensor target.classes) sample
  let toBatch (batch : Array (target.Sample β σ indices)) : Runner.Batch α σ target indices :=
    match binary64? with
    | some toBinary64 => .binary64 (batch.map toBinary64)
    | none => .samples (batch.map cast)
  let predict (input : Tensor (Sample.Entry β indices) σ) : IO (Tensor β τ) := do
    readTensor (← runner.forward (Sample.Entry.mapTensor castTensor indices input) (mode := .eval))
  -- A dataset materialized in `α` itself, its samples read by index. A step on the indices of the
  -- step before it takes that step's samples instead of building them again: a stream's sample is a
  -- function of its index, and a run on one batch, the whole dataset for example, repeats them.
  let bindData (data : Session.Materializations σ target β indices) :
      IO (Session.Samples trainer β) := do
    let samples ← select data
    let last ← IO.mkRef ((#[], #[]) : Array (Fin samples.size) × Array (target.Sample α σ indices))
    let read (positions : Array (Fin samples.size)) : IO (Array (target.Sample α σ indices)) := do
      let (previous, batch) ← last.get
      if previous == positions then
        pure batch
      else
        -- The batch before is dropped before the next one is built.
        last.set (#[], #[])
        let batch := positions.map samples.get
        last.set (positions, batch)
        pure batch
    pure <| Session.Samples.create samples.size
      (fun positions => do lossStep (.samples (← read positions)))
      (fun positions => do stepper.step (batch := true) (← read positions))
      (fun index => do readScalar (← runner.loss (samples.get index) (mode := .eval)))
  let readState : IO (TensorPack β (Model.stateShapes trainer.model)) := do
    Pack.mapM readTensor (← runner.state)
  let finish (loss : Trainer.LossProgress β) : IO (TrainedModel σ τ β indices) := do
    let steps ← stepper.steps
    let frozenState ← runner.state
    let frozenPublicState ← Pack.mapM readTensor frozenState
    let parameters ← ParamList.ofPack frozenState
    let evaluator ← Evaluator.create
      (β := DataElem target indices) (stateShapes := Model.stateShapes trainer.model)
      (inputShapes := valueInputs σ indices) (dataInputShapes := dataInputs σ indices)
      (Model.forward target trainer.model .eval (α := α))
      trainer.runtime.toConfig parameters
      (validateDataInputs := Model.validateInput target trainer.model)
    let frozenPredict := fun input => do
      let input := Sample.Entry.mapTensor castTensor indices input
      let output ← evaluator.run (inputValues indices input) (inputData target indices input)
      readTensor output
    pure <| TrainedModel.create
      { steps := steps, loss := loss, arithmetic := trainer.runtime.arithmetic,
        precision := trainer.runtime.precision, scalarFormat? := scalarFormat? }
      (Model.stateShapes trainer.model)
      (pure frozenPublicState)
      (fun path => Checkpoint.State.save frozenPublicState path)
      frozenPredict
      (lower?.map fun lower => lower frozenState)
  -- A run checkpoint holds the state, what the backend holds (the random counter and the
  -- optimizer's device state), the state of an optimizer that updates on the host, the step count
  -- that schedules read, and the settings that must match (`RunCheckpoint`).
  let module := Runner.objectiveModule runner
  -- A model without an identity has no settings and no run checkpoint.
  let settings (action : String) : IO String :=
    match RunCheckpoint.settings (α := α) trainer scheduler step.settings with
    | .ok settings => pure settings
    | .error e => throw <| IO.userError s!"Trainer.Session.{action}: {e}, so it has no run \
        checkpoint"
  let stateShapes := Model.stateShapes trainer.model
  -- A host optimizer's values per parameter: the counts and the scalars' words, and the tensors.
  let hostBlocks : IO (List Checkpoint.Block) := do
    match ← stepper.hostStateValues with
    | none => pure []
    | some states => states.mapM fun values => do
      let tensors ← values.tensors.mapM fun ⟨_, tensor⟩ => do
        IO.ofExcept (Checkpoint.tensorBytes (← readTensor tensor))
      let scalars ← values.scalars.mapM fun scalar => do
        pure (Checkpoint.Encoding.encode (← readScalar scalar))
      pure { words := values.counts.length :: values.counts ++ scalars, blobs := tensors }
  -- The values `hostBlocks` wrote, with the shapes the optimizer's state has now.
  let hostValues (blocks : List Checkpoint.Block) : IO (List (optim.Optimizer.StateValues α)) := do
    let refuse {γ : Type} : IO γ := throw <| IO.userError "Trainer.Session.loadRun: the run was \
      saved with another optimizer state layout"
    match ← stepper.hostStateValues with
    | none => if blocks.isEmpty then pure [] else refuse
    | some templates =>
      unless templates.length == blocks.length do refuse
      (templates.zip blocks).mapM fun (template, block) => do
        match block.words with
        | count :: words =>
          unless count == template.counts.length &&
              words.length == count + template.scalars.length &&
              block.blobs.length == template.tensors.length do refuse
          let tensors ← (template.tensors.zip block.blobs).mapM fun (⟨shape, _⟩, bytes) => do
            let tensor : Tensor β shape ← IO.ofExcept (Checkpoint.tensorOfBytes shape bytes)
            pure (⟨shape, castTensor tensor⟩ : Σ s : Shape, Tensor α s)
          let scalars ← (words.drop count).mapM fun word => do
            let scalar : β ← IO.ofExcept (Checkpoint.Encoding.decode word)
            pure (toRuntime scalar)
          pure { tensors, counts := words.take count, scalars }
        | [] => refuse
  let runCheckpoint : IO ByteArray := do
    let steps ← stepper.steps
    if steps == 0 then
      throw <| IO.userError "Trainer.Session.saveRun: nothing to continue from before the first \
        step; save after a step"
    let backend ← module.checkpointBlocks
    let snapshot : RunCheckpoint.Snapshot :=
      { steps, settings := (← settings "saveRun").toUTF8
        state := ← IO.ofExcept (RunCheckpoint.stateBlock (← readState))
        backend, host := ← hostBlocks }
    pure snapshot.encode
  let installRun (bytes : ByteArray) : IO ℕ := do
    let some snapshot := RunCheckpoint.Snapshot.decode bytes
      | throw <| IO.userError "Trainer.Session.loadRun: the bytes are no run checkpoint"
    unless snapshot.settings == (← settings "loadRun").toUTF8 do
      throw <| IO.userError "Trainer.Session.loadRun: the run was saved with other settings"
    if snapshot.steps == 0 then
      throw <| IO.userError "Trainer.Session.loadRun: the run was saved before a step"
    -- Everything is read and checked before a value of the session changes.
    let state ← IO.ofExcept (RunCheckpoint.stateOfBlock (α := β) stateShapes snapshot.state)
    let restoreHost ← stepper.restoreHostState (← hostValues snapshot.host)
    module.installRunBlocks snapshot.backend
    restoreHost
    runner.setState (state.map castTensor)
    (Stepper.counter stepper).set snapshot.steps
    pure snapshot.steps
  pure <| Session.create trainer
    (fun batch => lossStep (toBatch batch))
    (fun batch => stepper.stepBatch (toBatch batch))
    stepper.steps
    (fun sample => do
      readScalar (← runner.loss (cast sample) (mode := .eval)))
    predict
    readState
    (fun state => runner.setState (state.map castTensor))
    finish runner.forStateValues runCheckpoint installRun
    (fun visit => do
      match ← stepper.hostStateValues with
      | some states =>
          let mut last := FloatArray.emptyWithCapacity 0
          for state in states do
            for ⟨_, tensor⟩ in state.tensors do
              visit <| ← match TensorTransfer.toFloatArray? (α := α) with
                | some flatten => pure (flatten tensor)
                | none => do
                    pure ((← TensorTransfer.readFloatTensor tensor).to FloatArray)
            for count in state.counts do
              last := last.push count.toFloat
            for scalar in state.scalars do
              last := last.push (← TensorTransfer.toFloat scalar)
          visit last
      | none => Checkpoint.Optimizer.forValues module visit)
    bindData

/--
The scalar a session keeps at its boundary.

`configured` takes and returns `Float` and executes in the scalar `RunConfig.arithmetic` and
`RunConfig.precision` select, on any device. `cpu α` keeps `α` through inputs, state,
predictions, losses, reports and checkpoints (`Checkpoint.Encoding α`), on the CPU.
-/
inductive Session.Scalar : Type 1 where
  /-- `Float` at the boundary, executing in the configured scalar. -/
  | configured
  /-- `α` throughout, on the CPU. -/
  | cpu (α : Type) [Storage α] [Context α] [FromFloat α] [TensorTransfer α]
      [Checkpoint.Encoding α]

/-- The boundary scalar of a session: `Float` for `configured`, `α` for `cpu α`. Defined by
`casesOn`, so that instance search sees `Float` or `α`. -/
@[reducible] def Session.Scalar.Value (scalar : Session.Scalar) : Type :=
  scalar.casesOn Float fun α _ _ _ _ _ => α

/-- The storage of a session's boundary scalar. -/
@[reducible] instance Session.Scalar.storage (scalar : Session.Scalar) : Storage scalar.Value :=
  scalar.casesOn (motive := fun scalar => Storage scalar.Value)
    (show Storage Float from inferInstance) fun _ storage _ _ _ _ => storage

/--
Instantiate the model under the trainer's runtime settings and hand the optimizer loop to the
caller, with `Float` at the boundary or, for `scalar := .cpu α`, the scalar `α` throughout.

The trainer's optimizer is bound at once, and `scheduler`, when given, sets its learning rate by
completed step. `initialState?` supplies the parameters and buffers in the session's scalar;
without it, the model's seeded `Float` initializers are converted into that scalar.

For the configured scalar, optimizer and scheduler settings must stay valid once rounded to the
run's precision, which `open` checks before instantiating the model: Adam's default `eps` of
`1e-8`, for example, rounds to zero in binary16, and the second of its default `betas`, `0.999`,
rounds to one in bfloat16. CUDA execution requires `native` arithmetic, and supervised training
rejects `complex` arithmetic. Binary16 and bfloat16 results carry no verifier. On CUDA, `step`
runs each batch step (`ScalarTrainer.BatchStep`): the trainer's own by default, or one written
from the parts of `TorchLean.NN.LibTorch.BatchStep`.

For `.cpu α`, the scalar takes precedence over `RunConfig.arithmetic`, and a wider `α` gets no
random digits beyond `Float` precision from the initializers. Optimizer and scheduler coefficients
are configured in `Float` and converted into `α`. The session runs on the CPU runtime, rejects other
devices and custom backend profiles before instantiating state, and never narrows tensors for
native kernels. Finished results carry no lowered model, so `Result.verify` reports that
verification is unavailable.

Example:
```lean
-- One update on a single sample, returning the training-mode loss of that update.
def stepOnce (trainer : TorchLean.Trainer [2] [1]) : IO Float := do
  let session ← trainer.open
  session.step { input := [1.0, 0.0], target := [1.0] } (loss := true)
```
-/
def «open» {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (trainer : TorchLean.Trainer σ τ target indices)
    (scalar : Session.Scalar := .configured)
    (scheduler : Option Schedule := none)
    (initialState? :
      Option (TensorPack scalar.Value (Model.stateShapes trainer.model)) := none)
    (step : ScalarTrainer.BatchStep := .standard) :
    IO (Session trainer scalar.Value) :=
  match scalar with
  | .configured => do
    match trainer.runtime.precision with
    | .binary32 =>
      IO.ofExcept
        (trainer.runtime.optimizer.validateFor (α := Float32) (scalarName := "binary32"))
      if let some schedule := scheduler then
        IO.ofExcept <| schedule.validate (round := fun value => value.toFloat32.toFloat)
    | .binary64 =>
      IO.ofExcept (trainer.runtime.optimizer.validateFor (α := Float) (scalarName := "binary64"))
      if let some schedule := scheduler then
        IO.ofExcept <| schedule.validate (round := id)
    | .binary16 =>
      IO.ofExcept
        (trainer.runtime.optimizer.validateFor (α := Half) (scalarName := "binary16"))
      if let some schedule := scheduler then
        IO.ofExcept <| schedule.validate
          (round := FromFloat.roundForValidation (α := Half))
    | .bfloat16 =>
      IO.ofExcept
        (trainer.runtime.optimizer.validateFor (α := BFloat16) (scalarName := "bfloat16"))
      if let some schedule := scheduler then
        IO.ofExcept <| schedule.validate
          (round := FromFloat.roundForValidation (α := BFloat16))
    if trainer.runtime.toConfig.isCUDA && trainer.runtime.arithmetic != .native then
      throw <| IO.userError
        "TorchLean.Trainer: CUDA execution requires --arithmetic native"
    -- The loss scale is checked with the rest of the runtime settings when the session opens
    -- (`Session.Config.validateForExecution`), for either scalar.
    let cuda := trainer.runtime.toConfig.isCUDA
    -- On CUDA a native step converts the binary64 samples as it uploads them (`Runner.Batch`).
    let binary64? : Option (target.Sample Float σ indices → target.Sample Float σ indices) :=
      if cuda then some id else none
    if let some mixed := trainer.runtime.mixed then
      let mixedError (reason : String) : IO Unit :=
        throw <| IO.userError s!"TorchLean.Trainer: mixed precision {reason}"
      unless cuda do mixedError "needs CUDA"
      unless trainer.runtime.arithmetic == .native do mixedError "needs native arithmetic"
      unless mixed.isStrictlyEmbeddedIn trainer.runtime.precision do
        mixedError s!"computes in a format narrower than the master format; {mixed} is not \
          narrower than {trainer.runtime.precision}"
    -- The optimizer, SOAP's QR factorization included, runs in the master format.
    let master := trainer.runtime.precision
    if cuda && (master == .binary16 || master == .bfloat16) then
      match optim.Config.toView trainer.runtime.optimizer with
      | .soap .. =>
          throw <| IO.userError <|
            "TorchLean.Trainer: SOAP's QR factorization on CUDA supports binary32 and binary64, " ++
              s!"not {master}"
      | _ => pure ()
    match trainer.runtime.arithmetic, trainer.runtime.precision with
    | .native, .binary32 =>
        openSession (step := step) (binary64? := binary64?) (α := Float32) trainer scheduler
          (ofFloat (α := Float32)) TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map (Tensor.map (ofFloat (α := Float32))))
          (castTensor := TensorTransfer.float32OfFloat) (select := (·.nativeBinary32))
          (lower? := some fun state => .native (lowerState trainer state))
    -- Only binary32 has a lowering (`LoweredModel`): binary64 and the 16-bit formats carry none.
    | .native, .binary64 =>
        openSession (step := step) (binary64? := binary64?) (α := Float) trainer scheduler id
          (fun tensor => pure tensor)
          pure initialState? (select := (·.nativeBinary64))
    | .ieee, .binary32 =>
        openSession (step := step)
          (α := FloatLib.Floats.ExecFloat.Binary (exponentBits := 8) (fractionBits := 23))
          trainer scheduler ofFloat TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map (Tensor.map ofFloat))
          (lower? := some fun state => .ieee (lowerState trainer state))
          (select := (·.ieeeBinary32))
    | .ieee, .binary64 =>
        openSession (step := step)
          (α := FloatLib.Floats.ExecFloat.Binary (exponentBits := 11) (fractionBits := 52))
          trainer scheduler ofFloat TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map (Tensor.map ofFloat))
          (select := (·.ieeeBinary64))
    | .native, .binary16 =>
        openSession (step := step) (binary64? := binary64?) (α := Half) trainer scheduler
          (ofFloat (α := Half)) TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map TensorTransfer.halfOfFloat)
          (castTensor := TensorTransfer.halfOfFloat) (select := (·.nativeBinary16))
    | .native, .bfloat16 =>
        openSession (step := step) (binary64? := binary64?) (α := BFloat16) trainer scheduler
          (ofFloat (α := BFloat16)) TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map TensorTransfer.bfloat16OfFloat)
          (castTensor := TensorTransfer.bfloat16OfFloat) (select := (·.nativeBFloat16))
    | .ieee, .binary16 =>
        openSession (step := step)
          (α := FloatLib.Floats.ExecFloat.Binary (exponentBits := 5) (fractionBits := 10))
          trainer scheduler ofFloat TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map (Tensor.map ofFloat))
          (select := (·.ieeeBinary16))
    | .ieee, .bfloat16 =>
        openSession (step := step)
          (α := FloatLib.Floats.ExecFloat.Binary (exponentBits := 8) (fractionBits := 7))
          trainer scheduler ofFloat TensorTransfer.readFloatTensor
          TensorTransfer.toFloat
          (initialState?.map fun state => state.map (Tensor.map ofFloat))
          (select := (·.ieeeBFloat16))
    | .complex, _ =>
        throw <| IO.userError <|
          "TorchLean.Trainer: supervised training supports real arithmetic; " ++
            "complex arithmetic requires an explicit complex-valued training API"
  | @Session.Scalar.cpu α _ _ _ _ _ => do
    unless trainer.runtime.device == .cpu do
      throw <| IO.userError
        "TorchLean.Trainer.open: typed sessions require CPU; CUDA/custom devices are unsupported"
    if let .supplied _ := trainer.runtime.backend then
      throw <| IO.userError
        "TorchLean.Trainer.open: custom backend profiles are unsupported for typed sessions"
    openSession (step := step) trainer scheduler id (fun tensor => pure tensor) pure
      initialState? (scalarFormat? := some (Checkpoint.Encoding.format (α := α)))
      (select := (·.boundary))

end Trainer

end TorchLean

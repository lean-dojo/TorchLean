/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer
public import TorchLean.NN.BatchInput
public import TorchLean.NN.Trainer.Scheduler
public import TorchLean.NN.Data.SampleStream
public import TorchLean.Tensor.Operations
public import TorchLean.NN.Profiler.Capture

/-!
# Trainer Runtime Internals

Scalar-generic implementation of the trainer: an instantiated model with reusable forward and loss
evaluators (`Runner`), gradient accumulation and optimizer updates, and the stateful `Stepper` that
applies a configured optimizer and schedule.

Every step of a `Stepper`, whatever loop takes it, runs inside a profiler span of kind `step`
carrying the stepper's count of completed steps (`Profiler.stage`, which on a CUDA session
measures device time as the capture's settings select), and the host update of `Runner.step`
runs inside an `update` phase.

Everything here is indexed by the runtime scalar `α`. `Trainer.open (.cpu α)` keeps that scalar at
the session boundary, while the paths whose scalar the runtime selects (`Trainer.open`,
`Trainer.train` and `Trainer.predict`) expose `Float`.
-/

@[expose] public section

namespace TorchLean
namespace Trainer

/--
A checked model instantiated under one runtime scalar, with its objective against `target`.

A runner bundles the imperative runtime objective, whose parameters and buffers live in refs, with
reusable no-gradient forward and evaluation-loss evaluators over the same live state. Training
forwards update the buffers, and evaluation forwards leave them unchanged.
-/
structure Runner (α : Type) [TorchLean.Storage α] [Context α]
    {σ τ : Shape} {indices : Option Nat} (model : Trainer.Model σ τ indices)
    (target : autograd.Model.Target := .value τ) where
  private mk ::
  /- The target suits the input (`Trainer.Accepts`), which `sampleInputs` reads. -/
  private accepts : Accepts target indices
  private runtimeObjective :
    TorchLean.nn.ObjectiveModule α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes)
  private trainingPredictor :
    Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices) (dataInputs σ indices) τ
  private evaluationPredictor :
    Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices) (dataInputs σ indices) τ
  private evaluationLossEvaluator :
    Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes)
      Shape.scalar

namespace Runner

/-- Construct a runner from its objective and evaluators. -/
opaque create {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (accepts : Accepts target indices)
    (runtimeObjective :
      TorchLean.nn.ObjectiveModule α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes))
    (trainingPredictor :
      Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices) (dataInputs σ indices) τ)
    (evaluationPredictor :
      Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices) (dataInputs σ indices) τ)
    (evaluationLossEvaluator :
      Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes)
      Shape.scalar) :
    Runner α model target :=
  ⟨accepts, runtimeObjective, trainingPredictor, evaluationPredictor, evaluationLossEvaluator⟩

end Runner

namespace Runner

/-- The executable runtime module behind a runner. -/
opaque objectiveModule {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) :
    TorchLean.nn.ObjectiveModule α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes) :=
  match runner with
  | ⟨_, runtimeObjective, _, _, _⟩ => runtimeObjective

/-- The reusable no-gradient evaluator for training or evaluation behavior. -/
opaque predictor {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) (mode : nn.Mode) :
    Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices) (dataInputs σ indices) τ :=
  match runner, mode with
  | ⟨_, _, trainingPredictor, _, _⟩, .train => trainingPredictor
  | ⟨_, _, _, evaluationPredictor, _⟩, .eval => evaluationPredictor

/-- Reusable evaluator for the evaluation-mode loss. -/
opaque lossEvaluator {σ τ : Shape}
    {indices : Option Nat} {model : Trainer.Model σ τ indices} {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) :
    Evaluator α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes)
      Shape.scalar :=
  match runner with
  | ⟨_, _, _, _, evaluator⟩ => evaluator

/-- The objective's inputs at `sample` (`Trainer.sampleInputs`). -/
opaque inputs {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) (sample : target.Sample α σ indices) :
    TensorPack α (valueInputs σ indices ++ target.valueShapes) ×
      TensorPack (DataElem target indices) (dataInputs σ indices ++ target.dataShapes) :=
  match runner with
  | ⟨accepts, _, _, _, _⟩ => sampleInputs accepts sample

/-- Runtime configuration used by the runner's objective. -/
def runtime {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) : Session.Config :=
  (objectiveModule runner).runtime

/-- Finish runner construction once its executable objective has been instantiated. -/
def fromRuntimeObjective {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (model : Trainer.Model σ τ indices)
    (objective : autograd.Model.Loss τ target) (accepts : Accepts target indices)
    {α : Type} [TorchLean.Storage α] [Context α]
    [TensorTransfer α]
    (runtimeObjective :
      TorchLean.nn.ObjectiveModule α (DataElem target indices) (Model.stateShapes model)
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes)) :
    IO (Runner α model target) := do
  let makePredictor (mode : nn.Mode) :=
    Evaluator.create (β := DataElem target indices)
      (stateShapes := Model.stateShapes model) (inputShapes := valueInputs σ indices)
      (dataInputShapes := dataInputs σ indices)
      (program := Model.forward target model mode (α := α))
      runtimeObjective.runtime (ScalarTrainer.state runtimeObjective)
      (validateDataInputs := Model.validateInput target model)
  let trainingPredictor ← makePredictor .train
  let evaluationPredictor ← makePredictor .eval
  let evaluationLossEvaluator ←
    ObjectiveDef.evaluator
      (objectiveDef model objective accepts (mode := .eval))
      runtimeObjective.runtime (ScalarTrainer.state runtimeObjective)
  pure (Runner.create accepts runtimeObjective trainingPredictor evaluationPredictor
    evaluationLossEvaluator)

/--
Instantiate a model and objective under a runtime scalar.

A given `initialState?` is used as is in `α`, and otherwise the stored `Float` initializers are
cast with `ofFloat`. On CUDA, `step` runs each batch step (`ScalarTrainer.BatchStep`). A model given
as a plain `nn.Sequential` names `(indices := none)`, since its type does not fix the trainer's
input.
-/
def instantiate {σ τ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (model : Trainer.Model σ τ indices)
    (objective : autograd.Model.Loss τ target)
    (options : Session.Config := {})
    (α : Type := Float32)
    [TorchLean.Storage α] [Context α]
    [FromFloat α]
    [TensorTransfer α]
    (initialState? : Option (TensorPack α (Model.stateShapes model)) := none)
    (step : ScalarTrainer.BatchStep := .standard)
    [accepts : Accepts target indices] :
    IO (Runner α model target) := do
  let runtimeObjective ←
    TorchLean.nn.ObjectiveModule.instantiate (α := α)
      (objectiveDef model objective accepts)
      options (initialState? := initialState?) (step := step)
  fromRuntimeObjective model objective accepts runtimeObjective

/-- Read the complete parameter-and-buffer state. -/
def state {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) :
    IO (TensorPack α (Model.stateShapes model)) :=
  (objectiveModule runner).state

/-- The state's entries one tensor at a time (`nn.ObjectiveModule.forStateValues`). -/
def forStateValues {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α] [TensorTransfer α]
    (runner : Runner α model target) (visit : FloatArray → IO Unit) : IO Unit :=
  TorchLean.nn.ObjectiveModule.forStateValues (objectiveModule runner) visit

/-- Replace the complete parameter-and-buffer state. -/
def setState {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) (state : TensorPack α (Model.stateShapes model)) :
    IO Unit :=
  (objectiveModule runner).setState state

/-- Evaluate one input, a tensor in `α` or an index tensor (`Sample.Entry`), in the given mode
(training by default). -/
def forward {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target)
    (input : Tensor (Sample.Entry α indices) σ) (mode : nn.Mode := .train) : IO (Tensor α τ) :=
  Evaluator.run (predictor runner mode)
    (inputValues indices input) (inputData target indices input)

/--
Scalar loss of one sample in the given mode (training by default).

Training uses the objective's random stream and buffer updates. Evaluation uses a reusable
no-gradient evaluator over the live parameters without updating running buffers.
-/
def loss {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target) (sample : target.Sample α σ indices)
    (mode : nn.Mode := .train) : IO α := do
  let (arguments, data) := runner.inputs sample
  let value ← match mode with
    | .train => (objectiveModule runner).loss arguments data
    | .eval => Evaluator.run (lossEvaluator runner) arguments data
  pure value.item

end Runner

/-! ## Optimizer binding -/

/-- Bind a configured optimizer, its initialized state, and its scheduled state updater. With
`native?`, when the trainer has its own step and the optimizer a native kernel
(`optim.Optimizer.nativeAt?`), `native?` runs instead. At each step index it receives the kernel
that the optimizer's `native?` returns for the initialized state and the step's scheduled learning
rate. No host optimizer state is built then, since a native update reads none of it. -/
def Runner.withBoundOptimizer {σ τ : Shape} {indices : Option Nat}
    {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α β : Type} [TorchLean.Storage α] [Context α]
    [FromFloat α]
    (runner : Runner α model target) (config : TorchLean.optim.Config)
    (scheduler : Option TorchLean.Trainer.Schedule)
    (continuation :
      (optimizer : optim.Optimizer α (Model.stateShapes model)) →
      optimizer.State → (Nat → optimizer.State → optimizer.State) → IO β)
    (native? : Option ((Nat → optim.Native α) → IO β) := none) : IO β := do
  match scheduler with
  | some schedule => do
      IO.ofExcept <| schedule.validate
        (round := FromFloat.roundForValidation (α := α))
  | none => pure ()
  let rate (step : Nat) : Float :=
    scheduler.map (fun config => config.rate step)
      |>.getD config.lr
  nn.ObjectiveModule.withConfiguredOptimizer (α := α)
    (stateShapes := Model.stateShapes model) (Runner.runtime runner) config
    fun optimizer => do
      let module := Runner.objectiveModule runner
      if let (some native, some kernelAt) := (native?, optimizer.nativeAt?) then
        if module.step?.isSome then
          let kernel ← kernelAt
          module.resetOptimizerState
          return ← native fun step => kernel (ofFloat (rate step))
      let state ← module.initOptimizer optimizer
      continuation optimizer state fun step state =>
        optimizer.setLr (ofFloat (rate step)) state

/-! ## Sample means -/

/-- Running totals for the mean of `count` per-sample values: their sum in sample order, the sum
of the values each divided by `count`, and their IEEE minimum and maximum. -/
structure Mean (α : Type) where
  /-- The sum of the values. -/
  sum : α
  /-- The sum of the values, each divided by the count. -/
  divided : α
  /-- The smallest value. -/
  low : α
  /-- The largest value. -/
  high : α

namespace Mean

/-- Whether a mean uses the divided sum and the range: IEEE scalars without derivative
coefficients. -/
def isRangeBounded (α : Type) [Context α] : Bool :=
  TorchLean.Numeric.QuotientArithmetic.supported (α := α) &&
    decide (TorchLean.Numeric.QuotientArithmetic.depth (α := α) = 0)

variable {α : Type} [Context α]

/-- The totals of a first value. -/
def single (count : Nat) (value : α) : Mean α :=
  ⟨value, Algebraic.divNat value count, value, value⟩

/-- The totals with one more value. -/
def push (count : Nat) (totals : Mean α) (value : α) : Mean α :=
  ⟨totals.sum + value, totals.divided + Algebraic.divNat value count,
    Context.minimum totals.low value, Context.maximum totals.high value⟩

/-- The mean of `count` values from their totals: the sum divided once by `count`
(`Algebraic.divNat`). For an IEEE scalar, the divided sum replaces a non-finite sum whenever the
divided sum is finite, and a mean that is not a NaN is clamped to the range of the values. The
divided sum keeps the mean of equal large values finite, though cancellation between signs can
lose precision. -/
def value (count : Nat) (totals : Mean α) : α :=
  if isRangeBounded α then
    let mean := if !Context.isFinite totals.sum && Context.isFinite totals.divided then
      totals.divided else Algebraic.divNat totals.sum count
    if Algebraic.isNaN mean then mean
    else Context.minimum totals.high (Context.maximum totals.low mean)
  else Algebraic.divNat totals.sum count

end Mean

/-! ## Gradient accumulation and optimizer updates -/

/--
Mean parameter gradient and mean loss for a nonempty batch at one parameter point.

With `withLoss := false` the losses are not read back and the second component is `0`. The loss
and every gradient coordinate are the `Mean.value` of their per-sample values, so the batch size is
never rounded into `α`.
-/
def Runner.meanGradAndLoss {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target)
    (batch : Array (target.Sample α σ indices)) (withLoss : Bool) :
    IO (TensorPack α (Model.stateShapes model) × α) := do
  match batch[0]? with
  | none => throw <| IO.userError "Trainer.Runner.meanGradAndLoss: empty batch"
  | some firstSample =>
      let objective := Runner.objectiveModule runner
      -- Sample `k` draws its random tensors from stream `k` of the step, as on the CUDA path.
      let base ← objective.beginStep
      let sampleGradient (k : ℕ) (sample : target.Sample α σ indices) :
          IO (TensorPack α (Model.stateShapes model) × α) :=
        objective.withSampleStream base k do
          let (arguments, data) := runner.inputs sample
          if withLoss then
            let (gradient, lossValue) ← objective.grad arguments data (value := true)
            pure (gradient, TorchLean.Tensor.item lossValue)
          else
            pure (← objective.grad arguments data, 0)
      let (firstGradient, firstLoss) ← sampleGradient 0 firstSample
      let count := batch.size
      let bounded := Mean.isRangeBounded α
      let mut gradientSum := firstGradient
      let mut gradientDivided := if bounded then firstGradient.map (fun tensor =>
        Tensor.map (Algebraic.divNat · count) tensor) else firstGradient
      let mut gradientMin := firstGradient
      let mut gradientMax := firstGradient
      let mut loss := Mean.single count firstLoss
      for (sample, k) in batch.zipIdx.drop 1 do
        let (gradient, lossValue) ← sampleGradient k sample
        loss := loss.push count lossValue
        gradientSum := gradientSum.zipWith Tensor.add gradient
        if bounded then
          gradientDivided := gradientDivided.zipWith (fun total value =>
            Tensor.zipWith (fun total value => total + Algebraic.divNat value count) total value)
            gradient
          gradientMin := gradientMin.zipWith (Tensor.minimum · ·) gradient
          gradientMax := gradientMax.zipWith (Tensor.maximum · ·) gradient
      let sums := gradientSum.zipWith (Tensor.zipWith Prod.mk) gradientDivided
      let ranges := gradientMin.zipWith (Tensor.zipWith Prod.mk) gradientMax
      let meanGradient := sums.zipWith (Tensor.zipWith fun (sum, divided) (low, high) =>
        Mean.value count ⟨sum, divided, low, high⟩) ranges
      pure (meanGradient, loss.value count)

/--
Apply one optimizer update to a nonempty batch.

A trainer with its own step (CUDA) merges the per-sample gradients into their mean with the
running-mean kernel in sample order and applies the update once, with the optimizer's kernel when
it has one; the same optimizer state serves every batch size. Other trainers fall back to the mean
of the per-sample gradients. A batch of one sample takes the objective's single-sample step
(`nn.ObjectiveModule.step`), which runs the trainer's own step on that batch and otherwise updates
from the sample's gradient, the mean of one value. A step that fails, in a forward, in the update
or after it, puts the trainer back as it was before it (`ScalarTrainer.saveStep`) and rethrows;
`state` stays the optimizer state to continue from. Set `loss := true` to return
`(nextOptimizerState, meanLoss)`.
-/
def Runner.step {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runner : Runner α model target)
    (optimizer : optim.Optimizer α (Model.stateShapes model))
    (state : optimizer.State)
    (batch : Array (target.Sample α σ indices)) (loss : Bool := false) :
    IO (match loss with
      | false => optimizer.State
      | true => optimizer.State × α) := by
  -- Without `withLoss` the loss is never read back and the second component is `0`.
  let run (withLoss : Bool) : IO (optimizer.State × α) := do
    if batch.isEmpty then
      throw <| IO.userError "Trainer.Runner.step: empty batch"
    let objective := Runner.objectiveModule runner
    if hSingleton : batch.size = 1 then
      let (arguments, data) := runner.inputs (batch[0]'(by simp [hSingleton]))
      if withLoss then
        let (nextOptimizerState, lossValue) ←
          objective.step optimizer state arguments data (loss := true)
        return (nextOptimizerState, TorchLean.Tensor.item lossValue)
      else
        return (← objective.step optimizer state arguments data, 0)
    let arguments := batch.map runner.inputs
    let restore ← objective.saveStep
    if let some (nextState, lossValue) ←
        TorchLean.nn.ObjectiveModule.tryStep
          objective optimizer state arguments withLoss then
      if withLoss then
        match lossValue with
        | some lossValue => return (nextState, lossValue.item)
        | none =>
          restore
          throw <| IO.userError "Trainer.Runner.step: update omitted requested loss"
      else
        return (nextState, 0)
    tryCatch (do
        let (meanGradient, meanLoss) ← meanGradAndLoss runner batch withLoss
        let nextOptimizerState ← Profiler.stage .phase "update" objective.runtime.isCUDA <|
          TorchLean.nn.ObjectiveModule.update objective optimizer state meanGradient
        pure (nextOptimizerState, meanLoss))
      fun error => do restore; throw error
  cases loss with
  | false => exact Prod.fst <$> run false
  | true => exact run true

/-! ## Stateful steppers -/

/-- Stateful optimizer step functions and completed-step counter for one runner. -/
structure Stepper (α : Type) [TorchLean.Storage α] [Context α]
    {σ τ : Shape} {indices : Option Nat} (model : Trainer.Model σ τ indices)
    (target : autograd.Model.Target := .value τ) where
  private mk ::
  private runBatch : Array (target.Sample α σ indices) → IO α
  private runBatchSilently : Array (target.Sample α σ indices) → IO Unit
  private stepRef : IO.Ref Nat
  /- The state values of an optimizer that updates on the host (`optim.Optimizer.stateValues?`), or
  `none` when the backend holds the state (a native update). -/
  private hostState : IO (Option (List (optim.Optimizer.StateValues α)))
  /- Check the values of a host optimizer's state (`optim.Optimizer.restoreValues?`) and return the
  action that puts them into the state. -/
  private restoreHost : List (optim.Optimizer.StateValues α) → IO (IO Unit)
  /- Save what a step changes and return the action that puts it back. -/
  private saveState : IO (IO Unit)

namespace Stepper

/-- Construct a stepper from its hidden batch-step functions and counter, from the reader of its
optimizer's host state (`hostStateValues`), which by default reports that the state is not listed,
and from the action that saves what a step changes and returns the action that puts it back
(`Stepper.save`), which by default saves the counter. Each batch step runs in a profiler span of
kind `step` with the counter's value before it (`Profiler.stage`); `device` says that the steps run
on a CUDA session, whose step spans then measure device time and run the capture's meters
(allocator deltas and native counts) as its settings select. -/
opaque create {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (runBatch : Array (target.Sample α σ indices) → IO α)
    (runBatchSilently : Array (target.Sample α σ indices) → IO Unit)
    (stepRef : IO.Ref Nat)
    (hostState : IO (Option (List (optim.Optimizer.StateValues α))) :=
      throw <| IO.userError "Trainer: this stepper does not list its optimizer state")
    (restoreHost : List (optim.Optimizer.StateValues α) → IO (IO Unit) := fun _ =>
      throw <| IO.userError "Trainer: this stepper does not take its optimizer state back")
    (save : IO (IO Unit) := do
      let steps ← stepRef.get
      pure (stepRef.set steps))
    (device : Bool := false) :
    Stepper α model target :=
  let span {β : Type} (action : IO β) : IO β := do
    Profiler.stage .step "step" device action (step := some (← stepRef.get))
  ⟨(span <| runBatch ·), (span <| runBatchSilently ·), stepRef, hostState, restoreHost, save⟩

end Stepper

namespace Stepper

/-- The hidden loss-returning batch-step function. -/
opaque action {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) :
    Array (target.Sample α σ indices) → IO α :=
  match stepper with
  | ⟨runBatch, _, _, _, _, _⟩ => runBatch

/-- The hidden batch-step function that does not read the loss back. -/
opaque silentAction {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) :
    Array (target.Sample α σ indices) → IO Unit :=
  match stepper with
  | ⟨_, runBatchSilently, _, _, _, _⟩ => runBatchSilently

/-- The hidden completed-step counter. -/
opaque counter {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) : IO.Ref Nat :=
  match stepper with
  | ⟨_, _, stepRef, _, _, _⟩ => stepRef

/-- The state values of an optimizer that updates on the host, one entry per parameter
(`optim.Optimizer.stateValues?`), or `none` when the backend holds the optimizer's state; fails for
a host optimizer that does not list its values. -/
opaque hostStateValues {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) : IO (Option (List (optim.Optimizer.StateValues α))) :=
  match stepper with
  | ⟨_, _, _, hostState, _, _⟩ => hostState

/-- Check `values`, one entry per parameter as `hostStateValues` lists them, against the state of
an optimizer that updates on the host (`optim.Optimizer.restoreValues?`), and return the action that
replaces the state's values by them; nothing changes until that action runs. When the backend
holds the optimizer's state, `values` must be empty. Fails for a host optimizer that cannot take
its values back. -/
opaque restoreHostState {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) : List (optim.Optimizer.StateValues α) → IO (IO Unit) :=
  match stepper with
  | ⟨_, _, _, _, restoreHost, _⟩ => restoreHost

/-- Save what a step of the stepper changes, and return the action that puts it back: for a stepper
of `Runner.stepper`, the trainer's state (`ScalarTrainer.saveStep`), the optimizer state the
stepper holds and its counter. A caller that reads a step's result after the step returns and fails
there runs the action to undo the step. -/
opaque save {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) : IO (IO Unit) :=
  match stepper with
  | ⟨_, _, _, _, _, saveState⟩ => saveState

/--
Apply one optimizer update, optionally returning its scalar loss.

`batch := true` takes a nonempty array and averages gradients at the same parameter point. The
counter advances once for the whole batch. `loss := false` avoids reading the loss back.
-/
def step {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target} {Input : Type}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) (sample : Input) (batch : Bool := false)
    (loss : Bool := false)
    [BatchInput (target.Sample α σ indices)
      (Array (target.Sample α σ indices)) batch Input] :
    IO (match loss with | false => Unit | true => α) := by
  have inputType := BatchInput.type_eq
    (single := target.Sample α σ indices)
    (many := Array (target.Sample α σ indices)) (batch := batch)
  subst Input
  let samples : Array (target.Sample α σ indices) := by
    cases batch with
    | false => exact #[sample]
    | true => exact sample
  cases loss with
  | false =>
      change IO Unit
      exact do
        if samples.isEmpty then
          throw <| IO.userError "Stepper.step: batch must be nonempty"
        silentAction stepper samples
  | true =>
      change IO α
      exact do
        if samples.isEmpty then
          throw <| IO.userError "Stepper.step: batch must be nonempty"
        action stepper samples

/-- Read the number of completed optimizer steps. -/
def steps {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α]
    (stepper : Stepper α model target) : IO Nat :=
  (counter stepper).get

end Stepper

/--
Construct a `Stepper` for a runner, optimizer config, and optional scheduler.

Every step trains through the runner's objective, applies the schedule for the current step index,
and advances the completed-step counter once per batch. Every batch, a single sample included,
goes through `step`.
-/
def Runner.stepper {σ τ : Shape} {indices : Option Nat} {model : Trainer.Model σ τ indices}
    {target : autograd.Model.Target}
    {α : Type} [TorchLean.Storage α] [Context α] [FromFloat α]
    (runner : Runner α model target) (optimizer : TorchLean.optim.Config)
    (scheduler : Option TorchLean.Trainer.Schedule := none) :
    IO (Stepper α model target) := do
  let stepRef ← IO.mkRef 0
  -- A native optimizer on a trainer with its own step: each batch is one native update with the
  -- step's kernel, as `step` makes it through `nn.ObjectiveModule.tryStep`.
  let native (kernelAt : Nat → optim.Native α) := do
    let run (batch : Array (target.Sample α σ indices)) (readLoss : Bool) : IO α := do
      if batch.isEmpty then
        throw <| IO.userError "Trainer.Runner.step: empty batch"
      let stepIndex ← stepRef.get
      let arguments := batch.map runner.inputs
      let restore ← (Runner.objectiveModule runner).saveStep
      let some lossValue ← TorchLean.nn.ObjectiveModule.stepNative
          (Runner.objectiveModule runner) (kernelAt stepIndex) arguments readLoss
        | throw <| IO.userError "Trainer.Runner.step: the trainer has no step of its own"
      -- The counter advances only once the step has returned what was asked of it, as in `step`.
      let value ← if readLoss then
          match lossValue with
          | some lossValue => pure lossValue.item
          | none =>
            restore
            throw <| IO.userError "Trainer.Runner.step: update omitted requested loss"
        else
          pure 0
      stepRef.set (stepIndex + 1)
      pure value
    let save := do
      let trainerBack ← (Runner.objectiveModule runner).saveStep
      let steps ← stepRef.get
      pure do
        trainerBack
        stepRef.set steps
    pure
        (Stepper.create (fun batch => run batch true)
        (fun batch => discard (run batch false))
      stepRef (pure none) (fun values => do
        unless values.isEmpty do
          throw <| IO.userError "Trainer: host optimizer state for an optimizer whose state the \
            backend holds"
        pure (pure ())) save (device := (Runner.runtime runner).isCUDA))
  withBoundOptimizer runner optimizer scheduler (native? := some native)
      fun runtimeOptimizer initialState scheduleState => do
    let stateRef ← IO.mkRef initialState
    let runBatch := fun (batch : Array (target.Sample α σ indices)) => do
      let stepIndex ← stepRef.get
      let state := scheduleState stepIndex (← stateRef.get)
      let (nextOptimizerState, lossValue) ←
        step runner runtimeOptimizer state batch (loss := true)
      stateRef.set nextOptimizerState
      stepRef.set (stepIndex + 1)
      pure lossValue
    let runBatchSilently := fun (batch : Array (target.Sample α σ indices)) => do
      let stepIndex ← stepRef.get
      let state := scheduleState stepIndex (← stateRef.get)
      let nextOptimizerState ←
        step runner runtimeOptimizer state batch
      stateRef.set nextOptimizerState
      stepRef.set (stepIndex + 1)
    let hostState := do
      match runtimeOptimizer.stateValues? with
      | some values => pure (some (values (← stateRef.get)))
      | none => throw <| IO.userError "Trainer: this optimizer does not list its state values"
    let restoreHost := fun (values : List (optim.Optimizer.StateValues α)) => do
      match runtimeOptimizer.restoreValues? with
      | some restore =>
        let restored ← IO.ofExcept (restore (← stateRef.get) values)
        pure (stateRef.set restored)
      | none => throw <| IO.userError "Trainer: this optimizer does not take its state values back"
    let save := do
      let trainerBack ← (Runner.objectiveModule runner).saveStep
      let state ← stateRef.get
      let steps ← stepRef.get
      pure do
        trainerBack
        stateRef.set state
        stepRef.set steps
    pure (Stepper.create runBatch runBatchSilently stepRef hostState restoreHost save
      (device := (Runner.runtime runner).isCUDA))

end Trainer
end TorchLean

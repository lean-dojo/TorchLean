/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Module.Execution
public import TorchLean.NN.Builder.Indexed
public import TorchLean.NN.Sample
public import TorchLean.NN.Optimizer.Constructor -- shake: keep

/-!
# Executable Modules

`nn.Module` is the runtime counterpart of an `nn.Model`, such as an `nn.Sequential` model or an
`nn.IndexedModel`, whose input is a non-differentiable tensor such as a batch of token ids. It owns
one live set of parameters and buffers and a train/eval flag, as a PyTorch `nn.Module` does, while
the model definition stays an immutable value for proofs and graph lowering. A module starts in
training mode.

`nn.Module.create` allocates a module for any model and `nn.Module.run` evaluates it on its value
and data inputs; `nn.Module.instantiate` and `nn.Module.forward` are their specializations to
sequential models. A module extends `nn.ModuleState`, so its operations `mode`, `train`, `eval`,
`state` and `setState` apply to a module by field notation (`module.eval`). For hand-written
training loops over a `TorchLean.nn.ObjectiveModule`, `nn.ObjectiveModule.packStep` returns a
function that runs one update on a pack of inputs and a pack of data tensors, while
`nn.ObjectiveModule.dataLossEvaluator` and `nn.ObjectiveModule.predictor` return plain tensor
functions that run one loss evaluation or one prediction, and `nn.ObjectiveModule.indexedPredictor`
is the predictor of a model with one index tensor. `nn.Model.predictor` (and its sequential
instance `nn.Sequential.predictor`) is the one prediction function under all of them: a tape-free
forward over any live parameter list, a module's state, a part of it or an auxiliary set
(`TorchLean.NN.Module.Auxiliary`), which on CUDA reads the parameters where they are.
-/

@[expose] public section

namespace TorchLean

open TorchLean (TensorTransfer)

namespace nn

/--
The live state that `nn.Module` extends: parameter and buffer storage, the
runtime configuration, the train/eval mode and the counter of random operations.

The shape list stays in the type, so a replacement state must list the same tensor shapes in the
same order. All mutation happens in this object, and model and layer definitions stay immutable
values that can be lowered and reasoned about.
-/
structure ModuleState (α : Type) [TorchLean.Storage α] [Context α]
    (stateShapes : List Shape) where
  /-- Parameter and buffer storage. -/
  stateRef : ParamList α stateShapes
  /-- The runtime configuration. -/
  runtime : Session.Config
  /-- The train/eval mode cell. -/
  modeRef : IO.Ref nn.Mode
  /--
  The counter of random operations, which keeps random draws in order across successive forwards
  of the same module.
  -/
  rngCounter : IO.Ref Nat

end nn

namespace nn.ModuleState

/--
Allocate runtime state. `initialState?` is used as given when present. Otherwise
`ParamList.ofPlan` allocates the values of the plan `init`, converted by `cast?` or, without it, by
`ofFloat`. A fresh state starts in training mode with its random counter at zero.
-/
def instantiate {α : Type} [TorchLean.Storage α] [Context α] [FromFloat α]
    [tensorTransfer : TensorTransfer α]
    {stateShapes : List Shape} (init : Init.Plan stateShapes)
    (roles : StateRoles stateShapes) (runtime : Session.Config)
    (cast? : Option (Float → α) := none)
    (initialState? : Option (TorchLean.TensorPack α stateShapes) := none) :
    IO (nn.ModuleState α stateShapes) := do
  let stateRef ←
    match initialState? with
    | some values => ParamList.ofPack values roles
    | none => ParamList.ofPlan init roles runtime cast?
  let modeRef ← IO.mkRef nn.Mode.train
  let rngCounter ← IO.mkRef 0
  pure ⟨stateRef, runtime, modeRef, rngCounter⟩

/-- Read the mode, training or evaluation, that training-sensitive layers such as dropout
follow. -/
def mode {α : Type} [TorchLean.Storage α] [Context α] {stateShapes : List Shape}
    (state : nn.ModuleState α stateShapes) : IO nn.Mode :=
  (nn.ModuleState.modeRef state).get

/--
Switch to training mode, as PyTorch's `module.train()`: dropout is active, and batch normalization
uses batch statistics and updates its running buffers.
-/
def train {α : Type} [TorchLean.Storage α] [Context α] {stateShapes : List Shape}
    (state : nn.ModuleState α stateShapes) : IO Unit :=
  (nn.ModuleState.modeRef state).set .train

/--
Switch to evaluation mode, as PyTorch's `module.eval()`: dropout is off and batch normalization
uses its running statistics, so forwards are deterministic.
-/
def eval {α : Type} [TorchLean.Storage α] [Context α] {stateShapes : List Shape}
    (state : nn.ModuleState α stateShapes) : IO Unit :=
  (nn.ModuleState.modeRef state).set .eval

/--
Read all parameters and buffers, synchronizing device storage when necessary. The PyTorch
analogue is `module.state_dict()`.
-/
def state {α : Type} [TorchLean.Storage α] [Context α]
    [TensorTransfer α]
    {stateShapes : List Shape} (runtimeState : nn.ModuleState α stateShapes) :
    IO (TensorPack α stateShapes) := do
  let tensors ← ParamList.values (nn.ModuleState.stateRef runtimeState)
  pure tensors

/--
Replace all parameters and buffers with `values`, whose type fixes their shapes. The PyTorch
analogue is `module.load_state_dict(values)`.
-/
def setState {α : Type} [TorchLean.Storage α] [Context α] {stateShapes : List Shape}
    (runtimeState : nn.ModuleState α stateShapes)
    (values : TensorPack α stateShapes) : IO Unit :=
  ParamList.setValues (nn.ModuleState.stateRef runtimeState)
    values

end nn.ModuleState

namespace nn

/--
An `nn.Model` with live, mutable runtime state: its value inputs and outputs are in `α` and its
data inputs, such as token ids, in `β`.

The model, for instance an `nn.Sequential`, stays the immutable, shape-checked definition used by
proofs and graph lowering. An `nn.Module` is its runtime counterpart, in the role of a PyTorch
`nn.Module`: it owns one parameter set and a mutable train/eval flag. Executable code gets the
familiar module lifecycle, and the mathematical model stays free of mutation.

```lean
-- Instantiate in binary64, switch to evaluation mode, and predict once.
def predict (model : nn.Sequential [2] [1]) (input : Tensor Float [2]) :
    IO (Tensor Float [1]) := do
  let module ← nn.Module.instantiate model (α := Float)
  module.eval
  module.forward input
```
-/
structure Module (α : Type) [TorchLean.Storage α] [Context α]
    {ins dataIns : List Shape} {β : Type} [TorchLean.Storage β] {τ : Shape}
    (model : nn.Model ins dataIns β τ) extends
    TorchLean.nn.ModuleState α model.stateShapes

namespace Module

/--
Instantiate a model with mutable parameter and buffer storage, after checking it with
`StateSpec.validate`. `runtime` holds the device, seed and other run settings, and the element
type `α` defaults to native binary32. Choose another supported type with
`nn.Module.create model (α := Float)`.

`initialState?` supplies state already represented in `α` and skips the model's default
initialization, which starts from `Float` values.
-/
def create {ins dataIns : List Shape} {β : Type} [TorchLean.Storage β] {τ : Shape}
    (model : nn.Model ins dataIns β τ)
    (runtime : Session.Config := {})
    (α : Type := Float32)
    [TorchLean.Storage α] [Context α] [FromFloat α]
    [tensorTransfer : TensorTransfer α]
    (initialState? : Option (TensorPack α model.stateShapes) := none) :
    IO (Module α model) := do
  IO.ofExcept model.validate
  let state ← nn.ModuleState.instantiate model.init model.roles runtime
    (initialState? := initialState?)
  pure ⟨state⟩

/--
Evaluate the model on value inputs and data inputs without recording a backward tape, as calling a
PyTorch module under `torch.no_grad()` does. Fails when the data inputs do not pass the model's
input check. The module's mode controls training-sensitive layers unless `mode` overrides it for
this call, which leaves the stored mode unchanged.

A forward in training mode updates running buffers and advances the module's random stream.
Differentiable model programs use the model's `forward`.
-/
def run {ins dataIns : List Shape} {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β] [Context α]
    [tensorTransfer : TensorTransfer α] {τ : Shape}
    {model : nn.Model ins dataIns β τ} (module : Module α model)
    (inputs : TensorPack α ins) (dataInputs : TensorPack β dataIns)
    (mode : Option nn.Mode := none) : IO (Tensor α τ) := do
  let selectedMode ← match mode with
    | some value => pure value
    | none => module.mode
  let evaluator ← Evaluator.create
    (program := fun {m} _ _ => model.forward selectedMode (α := α) (m := m))
    module.runtime module.stateRef (validateDataInputs := model.validateInput)
    (rngCounter := some module.rngCounter)
  Evaluator.run evaluator inputs dataInputs

/-- `Module.create` at a sequential model, `Sequential.toModel`. -/
def instantiate {σ τ : Shape}
    (model : nn.Sequential σ τ)
    (runtime : Session.Config := {})
    (α : Type := Float32)
    [TorchLean.Storage α] [Context α] [FromFloat α]
    [tensorTransfer : TensorTransfer α]
    (initialState? : Option (TensorPack α (nn.Sequential.stateShapes model)) := none) :
    IO (Module α model.toModel) :=
  create model.toModel runtime α initialState?

/-- `Module.run` on one value input, for a model with no data inputs such as a sequential one. -/
def forward {σ τ : Shape} {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β] [Context α]
    [tensorTransfer : TensorTransfer α]
    {model : nn.Model [σ] [] β τ} (module : Module α model)
    (input : Tensor α σ) (mode : Option nn.Mode := none) : IO (Tensor α τ) :=
  module.run (Pack.singleton input) Pack.nil mode

end Module

end nn

namespace nn

/--
The device predictor of `model` over the live parameters `state`: a function that evaluates the
model's forward in `mode` (evaluation by default) on value inputs and data inputs, without a
backward tape, as a PyTorch module under `torch.no_grad()`. It runs one reusable eager session
(`Evaluator.create`) that reads `state` where it is: on CUDA every parameter's device value in place
(`Param.getCUDAValue`), so a call uploads only its inputs and downloads only its output, and on
the CPU the host values. `state` may be a module's own state, a part of it (`Pack.split` of a live
list shares its parameters), an alias list (`ParamList.frozen`) or an auxiliary set
(`ParamList.copy`); every later update of those parameters shows in the next call. Each call checks
the data inputs with the model's input check. Fails when `model` fails `StateSpec.validate`.

A forward in training mode updates the running buffers in `state`. Every evaluation of a model
outside its own training step (acting, next and target values, rollouts, search leaves) runs here;
the batch is the model's own leading shape, so one call evaluates a whole batch of observations.
-/
def Model.predictor {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β] [Context α] [TensorTransfer α]
    {ins dataIns : List Shape} {τ : Shape} (model : nn.Model ins dataIns β τ)
    (runtime : Session.Config) (state : ParamList α model.stateShapes)
    (mode : nn.Mode := .eval) :
    IO (TensorPack α ins → TensorPack β dataIns → IO (Tensor α τ)) := do
  IO.ofExcept model.validate
  let evaluator ← Evaluator.create
    (program := fun {m} _ _ => model.forward mode (α := α) (m := m)) runtime state
    (validateDataInputs := model.validateInput)
  pure fun inputs dataInputs => Evaluator.run evaluator inputs dataInputs

/-- `Model.predictor` of a sequential model (`Sequential.toModel`), as a function of its one input.
-/
def Sequential.predictor {α : Type} [TorchLean.Storage α] [Context α] [TensorTransfer α]
    {σ τ : Shape} (model : nn.Sequential σ τ) (runtime : Session.Config)
    (state : ParamList α (nn.Sequential.stateShapes model)) (mode : nn.Mode := .eval) :
    IO (Tensor α σ → IO (Tensor α τ)) := do
  let predict ← model.toModel.predictor runtime state mode
  pure fun input => predict (Pack.singleton input) .nil

end nn

namespace nn.ObjectiveModule

/--
Build a loss function for the data-only objective `definition` over the current parameters of
`objective`, for example a validation loss in evaluation mode while `objective` trains. The
returned function takes the two data tensors and returns the scalar loss. It reuses one eager
session, and callers never handle tensor packs.
-/
def dataLossEvaluator {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [Context α]
    [TensorTransfer α]
    {stateShapes : List Shape} {firstShape secondShape : Shape}
    (objective : nn.ObjectiveModule α β stateShapes [] [firstShape, secondShape])
    (definition :
      ObjectiveDef β stateShapes [] [firstShape, secondShape]) :
    IO (Tensor β firstShape → Tensor β secondShape → IO (Tensor α [])) := do
  let evaluator ←
    ObjectiveDef.evaluator
      definition objective.runtime (ScalarTrainer.state objective)
  pure fun first second =>
    Evaluator.run
      evaluator Pack.nil (Pack.pair first second)

/--
Build an evaluation-mode prediction function for `model` over the current parameters of
`objective`, for example to sample from a language model after training an indexed loss: the
predictor of `model` (`nn.Model.predictor`) over the objective's live state. Fails when `model`
fails `StateSpec.validate` or its state shapes differ from those of `objective`.

The predictor reads only the objective's runtime and state, so the objective may take any inputs
and data: token targets as data, as the objective of a trainer of token ids
(`Trainer.objectiveDef`) does, or a floating-point target as an ordinary input, as
`nn.Model.Objective.fromLoss` does.
-/
def predictor {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [Context α]
    [TensorTransfer α]
    {stateShapes inputShapes dataShapes ins dataIns : List Shape} {τ : Shape}
    (objective : nn.ObjectiveModule α β stateShapes inputShapes dataShapes)
    (model : nn.Model ins dataIns β τ) :
    IO (TensorPack α ins → TensorPack β dataIns → IO (Tensor α τ)) := do
  if hState : model.stateShapes = stateShapes then
    model.predictor objective.runtime ((ScalarTrainer.state objective).cast hState.symm)
  else
    IO.ofExcept model.validate
    throw <| IO.userError "predictor model does not match the trained objective state"

/-- `predictor` of a model whose one input is an index tensor, as a function of that tensor. -/
def indexedPredictor {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β]
    [Context α]
    [TensorTransfer α]
    {stateShapes inputShapes dataShapes : List Shape} {σ τ : Shape}
    (objective : nn.ObjectiveModule α β stateShapes inputShapes dataShapes)
    (model : nn.IndexedModel σ τ β) :
    IO (Tensor β σ → IO (Tensor α τ)) := do
  let predict ← objective.predictor model
  pure fun input => predict Pack.nil (Pack.singleton input)

end nn.ObjectiveModule

namespace nn.ObjectiveModule

/--
Check `config` with `optim.Config.validateFor` for `α`, and also for binary32 when `runtime`
uses CUDA, then pass the matching runtime optimizer to `continuation`. Shared by
`packStep` and the trainer's runner (`Trainer.Runner`).
-/
def withConfiguredOptimizer {α Result : Type}
    [TorchLean.Storage α] [Context α] [FromFloat α]
    {stateShapes : List Shape} (runtime : Session.Config) (config : optim.Config)
    (continuation : optim.Optimizer α stateShapes → IO Result) :
    IO Result := do
  IO.ofExcept (config.validateFor (α := α))
  if runtime.isCUDA then
    IO.ofExcept (config.validateFor (α := Float32) (scalarName := "binary32"))
  continuation
    (optim.Optimizer.ofAlgorithm ((optim.Config.toView config).map (ofFloat (α := α))))

/--
Build a one-step update function from an `optim.*` config, the same record that
`Trainer.RunConfig` takes, for an objective with any input and data packs. Custom training loops
keep their own control flow and call the returned function once per update. Each call computes the
gradient on one input pack in `α` and one data pack in `β`, which may differ from the parameter
type `α`, and applies one update of the optimizer that `config` selects, the work of
`loss.backward()` and `optimizer.step()` in PyTorch. The optimizer state stays inside the returned
function.

The settings in `config` must stay in their domains after conversion to `α`, as checked by
`optim.Config.validateFor` through the `FromFloat α` instance. On CUDA they must also
be valid in binary32, even when `α` is `Float`.

```lean
-- A data-only objective, such as a language model's, on token inputs and targets.
let trainStep ← objective.packStep (optim.adamW { lr := 3e-4 })
for batch in batches do
  trainStep Pack.nil (Pack.pair batch.input batch.target)
```
-/
def packStep {α β : Type}
    [TorchLean.Storage α] [TorchLean.Storage β] [Context α] [FromFloat α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (objective : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (config : optim.Config) :
    IO (TensorPack α inputShapes → TensorPack β dataInputShapes → IO Unit) := do
  withConfiguredOptimizer
      objective.runtime config fun optimizer => do
    let bound ← nn.ObjectiveModule.bindOptimizer objective optimizer
    pure fun arguments dataArguments =>
      bound.step arguments
        dataArguments

end nn.ObjectiveModule

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Init
public import TorchLean.NN.Program
public import TorchLean.NN.Optimizer
public import TorchLean.NN.ScalarTrainer.Construction
public import TorchLean.NN.Profiler.Capture

/-!
# Scalar Objectives

Executable scalar-objective definitions and their runtime state. An `nn.ObjectiveModule`, a
`ScalarTrainer`, evaluates its loss and gradients (`ScalarTrainer.loss`, `ScalarTrainer.grad`),
takes optimizer steps from a caller-held optimizer state, and reads or replaces its
parameter-and-buffer state. An `nn.ObjectiveModule.BoundOptimizer` keeps one optimizer state with
one module. The host update of `nn.ObjectiveModule.step` runs in a profiler `update` phase
(`Profiler.stage`).
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

/--
An immutable scalar-objective definition:
- `init` is the initialization plan of the trainable parameters and persistent buffers, seeded
  schemes or `Float` tensors (`ObjectiveDef.initState`),
- `loss` is *polymorphic in the scalar backend* (same code works for Float/configured binary32/…).

`nn.ObjectiveModule.instantiate` builds an `nn.ObjectiveModule` from it for a chosen scalar and
runtime.
-/
structure ObjectiveDef (β : Type) [Storage β] (stateShapes inputShapes : List Shape)
    (dataInputShapes : List Shape := []) where
  /-- Initial parameter-and-buffer state, one initializer per state shape, which
  `nn.ObjectiveModule.instantiate` allocates (`ParamList.ofPlan`). -/
  init : Init.Plan stateShapes
  /-- The role of each state tensor: trainable (the default), frozen or a persistent buffer. -/
  roles : StateRoles stateShapes := .all .trainable
  /-- Validate static model and objective configuration before runtime allocation. -/
  validate : Except String Unit := pure ()
  /-- Validate non-differentiable inputs before they reach the runtime program. -/
  validateDataInputs : TensorPack β dataInputShapes → Except String Unit :=
    fun _ => pure ()
  /--
  Scalar loss over differentiable tensors followed by non-differentiable data tensors.

  The second curried input pack can carry labels, bounded token IDs, or gather indices without
  converting them through the model's floating-point scalar type.
  -/
  loss :
    ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (stateShapes ++ inputShapes) Shape.scalar dataInputShapes β

/-- Initial parameter-and-buffer state as `Float` tensors, the value of the plan `init`. -/
def ObjectiveDef.initState {β : Type} [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (definition : ObjectiveDef β stateShapes inputShapes dataInputShapes) :
    TensorPack Float stateShapes :=
  definition.init.value

namespace nn

/--
Executable state for a model together with a scalar objective: the `ScalarTrainer` that owns the
trainable parameters and persistent buffers, the runtime configuration it was created with
(`ScalarTrainer.runtime`) and its backend's operations.

A PyTorch loss class holds only the loss computation, and an `nn.ObjectiveModule` also owns the
model state. `ScalarTrainer.loss` and `ScalarTrainer.grad` evaluate the objective and its
state-shaped gradients, and the operations below take optimizer updates and read or replace the
state.
-/
abbrev ObjectiveModule (α β : Type) [Storage α] [Storage β]
    (stateShapes inputShapes : List Shape) (dataInputShapes : List Shape := []) :=
  ScalarTrainer α β stateShapes inputShapes dataInputShapes

end nn

namespace nn.ObjectiveModule

/--
Create a runtime objective from a scalar program and an initial model state.

It is the low-level constructor, with the role of each state tensor in `roles`, every tensor
trainable by default. Public training code starts from an `ObjectiveDef` and calls `instantiate`.
On CUDA, `step` runs each batch step (`ScalarTrainer.BatchStep`).
-/
def create {α β : Type} [Storage α] [Storage β]
    [Context α]
    [TensorTransfer α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (runtime : Session.Config := {})
    (roles : StateRoles stateShapes := .all .trainable)
    (validateDataInputs : TensorPack β dataInputShapes → Except String Unit :=
      fun _ => pure ())
    (loss : Program α (stateShapes ++ inputShapes) Shape.scalar dataInputShapes β)
    (initState : TensorPack α stateShapes)
    (step : ScalarTrainer.BatchStep := .standard) :
    IO (nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes) :=
  let mkTr :=
    ScalarTrainer.create (α := α) (paramShapes := stateShapes) (inputShapes := inputShapes)
      (dataInputShapes := dataInputShapes)
      (options := runtime) (initRoles := roles)
      (validateDataInputs := validateDataInputs) (loss := loss) (step := step)
  CurriedRef.uncurry (Ref := (Tensor α ·)) (ss := stateShapes)
    (β := IO (ScalarTrainer α β stateShapes inputShapes dataInputShapes)) mkTr initState

/--
Start a fresh optimizer history from this module's current state.

The call also releases backend-owned moments and clears the selected update path. Use the
returned state for subsequent updates, and reinitialize to switch between generic and native
steps.
-/
def initOptimizer {α β : Type} [Storage α] [Storage β]
    [Context α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (opt : optim.Optimizer α stateShapes) :
    IO opt.State := do
  -- Generic optimizer states are initialized from host tensors. Synchronize device-backed
  -- parameters first so a CUDA module cannot seed those states from stale host mirrors.
  let _ ← m.getState
  let initialState ← opt.init (ScalarTrainer.state m)
  m.resetOptimizerState
  pure initialState

/--
Apply a generic optimizer update from an already-computed, shape-aligned state gradient.

On CUDA, native steps keep their moments on the device, apart from the `optim.Step.state` passed
here. The two paths therefore cannot share an optimizer history, and switching between them needs
a fresh `initOptimizer`.
-/
def update {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    [Context α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (module : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (optimizer : optim.Optimizer α stateShapes)
    (optimizerState : optimizer.State)
    (gradients : TensorPack α stateShapes) :
    IO optimizer.State := do
  module.useOptimizerPath .host
  -- Explicit optimizers read host tensors, including parameters initialized in CUDA buffers.
  let _ ← module.getState
  optimizer.step optimizerState (ScalarTrainer.state module) gradients

/--
The trainer's own step on a nonempty batch, when it has one (`ScalarTrainer.step?`, the CUDA
trainer): the mean gradient is formed on the device in sample order, and `opt` updates the
parameters from it once, with its device update (`optim.Optimizer.native?`) when it has one, as
every library optimizer does, and on the host otherwise. `readLoss` also returns the mean loss.
`none` when the trainer has no such step.
-/
def tryStep {α β : Type} [Storage α] [Storage β]
    [Context α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (opt : optim.Optimizer α stateShapes) (st : opt.State)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TensorPack β dataInputShapes))
    (readLoss : Bool) : IO (Option (opt.State × Option (Tensor α []))) := do
  match m.step?, opt.native? st with
  | none, _ => pure none
  | some step, some kernel => pure (some (st, ← step (.native kernel) batch readLoss))
  | some step, none =>
    let stateRef ← IO.mkRef st
    let lossValue ← step (.host fun gradients => do
        stateRef.set (← update m opt (← stateRef.get) gradients))
      batch readLoss
    pure (some (← stateRef.get, lossValue))

/--
The trainer's own step on a nonempty batch with a native optimizer kernel, without an explicit
optimizer state (`optim.Optimizer.nativeAt?`): the update that `tryStep` performs when `native?` of
its state returns `kernel`. `none` when the trainer has no such step.
-/
def stepNative {α β : Type} [Storage α] [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (kernel : optim.Native α)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TensorPack β dataInputShapes))
    (readLoss : Bool) : IO (Option (Option (Tensor α []))) := do
  match m.step? with
  | none => pure none
  | some step => pure (some (← step (.native kernel) batch readLoss))

/--
Run one optimizer step with the optimizer `opt` and its state `st`.

A trainer with its own step runs it on the one-sample batch (`tryStep`), and a native update then
returns `st` unchanged, since the moments live on the device. Otherwise the step follows a PyTorch
training step:
1. compute the state gradient (`ScalarTrainer.grad`)
2. update parameters via `opt.step` and return the new optimizer state

A step that fails, in a forward, in the update or after it, puts the parameters, the buffers, the
random counter, the update path and the optimizer state the backend holds back as they were before
it (`ScalarTrainer.saveStep`) and rethrows; `st` stays the state to continue from. Set
`loss := true` to return `(nextOptimizerState, lossValue)` from the same training tape. With that
flag, a step that reports no loss is put back as a failed one and throws. On CUDA, mixing native
steps and generic updates within one optimizer history is rejected. Call `initOptimizer` to start
a fresh history before switching paths.
-/
def step {α β : Type} [Storage α] [Storage β]
    [Context α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (opt : optim.Optimizer α stateShapes) (st : opt.State)
    (xs : TensorPack α inputShapes)
    (dataInputs : TensorPack β dataInputShapes) (loss : Bool := false) :
    IO (match loss with
      | false => opt.State
      | true => opt.State × Tensor α []) := by
  cases loss with
  | false =>
      exact do
        match ← tryStep m opt st #[(.values xs, dataInputs)] false with
        | some (st', _) => pure st'
        | none =>
          let restore ← m.saveStep
          tryCatch (do
              m.useOptimizerPath .host
              let base ← m.beginStep
              let grads ← m.withSampleStream base 0 <| ScalarTrainer.grad (α := α)
                (paramShapes := stateShapes) (inputShapes := inputShapes)
                m xs dataInputs
              -- The generic optimizer below reads host tensors. Synchronize any device-resident
              -- parameter updates before it does so.
              let _ ← m.getState
              Profiler.stage .phase "update" m.runtime.isCUDA <|
                opt.step st (ScalarTrainer.state m) grads)
            fun error => do restore; throw error
  | true =>
      exact do
        let restore ← m.saveStep
        match ← tryStep m opt st #[(.values xs, dataInputs)] true with
        | some (st', some lossValue) => pure (st', lossValue)
        | some (_, none) =>
          restore
          throw <| IO.userError "torch: the step returned no loss"
        | none =>
          tryCatch (do
              m.useOptimizerPath .host
              let base ← m.beginStep
              let (grads, lossValue) ← m.withSampleStream base 0 <|
                ScalarTrainer.grad (α := α) (paramShapes := stateShapes)
                  (inputShapes := inputShapes) m xs dataInputs (value := true)
              -- See the no-loss fallback above: generic updates operate on current host values.
              let _ ← m.getState
              let st' ← Profiler.stage .phase "update" m.runtime.isCUDA <|
                opt.step st (ScalarTrainer.state m) grads
              pure (st', lossValue))
            fun error => do restore; throw error

/-- Read the complete parameter-and-buffer state as a shape-indexed tensor pack. -/
def state {α β : Type} [Storage α] [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes) :
    IO (TensorPack α stateShapes) :=
  m.getState

/-- Replace the complete parameter-and-buffer state. -/
def setState {α β : Type} [Storage α] [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (ps : TensorPack α stateShapes) : IO Unit :=
  ParamList.setValues (α := α) (ss := stateShapes) (ScalarTrainer.state m) ps

/-- Mutable optimizer state bound to one executable module. -/
structure BoundOptimizer (α β : Type)
    [Storage α] [Storage β]
    (stateShapes inputShapes dataInputShapes : List Shape) (State : Type) where
  /-- The module whose parameters the optimizer updates. -/
  objective : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes
  /-- The current optimizer state. -/
  state : IO.Ref State
  /-- Run one optimizer step of `objective` on the inputs and data inputs and store the result in
  `state`. -/
  step :
    TensorPack α inputShapes →
    TensorPack β dataInputShapes →
    IO Unit

/-- Initialize an optimizer and bind its state and update operation to `module`. -/
def bindOptimizer {α β : Type}
    [Storage α] [Storage β] [Context α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (module : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (optimizer : optim.Optimizer α stateShapes) :
    IO (BoundOptimizer α β stateShapes inputShapes dataInputShapes optimizer.State) := do
  let initialState ← module.initOptimizer optimizer
  let state ← IO.mkRef initialState
  let step
      (inputs : TensorPack α inputShapes)
      (dataInputs : TensorPack β dataInputShapes) :
      IO Unit := do
    let currentState ← state.get
    let nextState ← module.step optimizer currentState inputs dataInputs
    state.set nextState
  pure { objective := module, state, step }

end nn.ObjectiveModule

end TorchLean

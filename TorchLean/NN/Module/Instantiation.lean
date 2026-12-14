/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Module.Objective

/-!
# Module Instantiation

`nn.ObjectiveModule.instantiate` turns a scalar-objective definition into a live
`nn.ObjectiveModule`, and `nn.ObjectiveModule.ofParams` does so over parameters the caller already
holds. The initial state is a supplied tensor pack or the definition's
initialization plan, allocated by `ParamList.ofPlan` from the plan's `Float` values, converted to
the runtime scalar by a supplied cast or by `ofFloat`. `nn.Module` allocates its state from the
same plan the same way.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

namespace nn.ObjectiveModule

/--
The module of `definition` over the live parameters `parameters`, which it uses as they are: their
values, their storage and their trainability flags (`Param.requiresGrad`), whatever the roles of
`definition` say. A list that shares parameters with another module, such as frozen aliases of that
module's parameters (`ParamList.frozen`), lets this objective read them in place as state.
`definition` must pass `definition.validate`. On CUDA, `step` runs each batch step
(`ScalarTrainer.BatchStep`). `instantiate` is this constructor after allocating the parameters.
-/
def ofParams {β : Type} [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (definition : ObjectiveDef β stateShapes inputShapes dataInputShapes)
    (runtime : Session.Config) (α : Type) [Storage α] [Context α] [TensorTransfer α]
    (parameters : ParamList α stateShapes) (step : ScalarTrainer.BatchStep := .standard) :
    IO (nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes) := do
  IO.ofExcept definition.validate
  ScalarTrainer.eager (paramShapes := stateShapes) (inputShapes := inputShapes)
    (dataInputShapes := dataInputShapes) runtime parameters
    (fun inputs => IO.ofExcept (definition.validateDataInputs inputs)) (definition.loss (α := α))
    step

/--
Instantiate an `ObjectiveDef` under the runtime scalar `α` and the configuration `runtime`, whose
default uses the standard runtime settings.

The definition must pass `definition.validate` and the validation of its plan. A supplied
`initialState?` is the initial state as given, with no `Float` intermediate. Otherwise
`ParamList.ofPlan` allocates the plan's values, converted by `cast?` or, without it, by the runtime
arithmetic's standard `Float` conversion, `ofFloat` to nearest. With that standard conversion a CUDA
run of binary32 or binary64 builds no host copy of the model's trainable weights
(`Init.Source.toParam`). Each state tensor is trainable exactly when its role in
`definition.roles` is.

Custom losses and multi-input programs use this low-level constructor, while the higher-level
`nn.Module` and `Trainer` APIs suit ordinary sequential models better. On CUDA, `step` runs each
batch step (`ScalarTrainer.BatchStep`).
-/
def instantiate {β : Type} [Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (definition : ObjectiveDef β stateShapes inputShapes dataInputShapes)
    (runtime : Session.Config := {})
    (α : Type := Float32) [Storage α] [Context α] [FromFloat α] [TensorTransfer α]
    (cast? : Option (Float → α) := none)
    (initialState? : Option (TensorPack α stateShapes) := none)
    (step : ScalarTrainer.BatchStep := .standard) :
    IO (nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes) := do
  IO.ofExcept definition.validate
  IO.ofExcept definition.init.validate
  let parameters ← match initialState? with
    | some values => ParamList.ofPack values definition.roles
    | none => ParamList.ofPlan definition.init definition.roles runtime cast?
  ofParams definition runtime α parameters step

end nn.ObjectiveModule

end TorchLean

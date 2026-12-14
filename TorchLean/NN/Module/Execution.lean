/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream modules reach the marked imports through this module. Import shaking cannot see
-- those downstream uses, so keep the marked imports.
module -- shake: keep-downstream

public import TorchLean.NN.Session.Selection -- shake: keep
public import TorchLean.Tensor.TensorPack -- shake: keep
public import TorchLean.NN.Module.Evaluator -- shake: keep
public import TorchLean.NN.Module.Instantiation -- shake: keep

@[expose] public section

namespace TorchLean

/-!
# Module Execution

`ObjectiveDef` describes a scalar objective with its model state and input shapes, and
`nn.ObjectiveModule.instantiate` turns it into a mutable `nn.ObjectiveModule` at a chosen scalar
type and `Session.Config`. The module evaluates the loss, returns state gradients, takes optimizer
steps and reads or replaces its state. The operation here, `forStateValues`, and `update`
(`TorchLean.NN.Module.Objective`) act on its trainer directly; the trainer's own fields `step?`,
`resetOptimizerState` and `beginStep` and `ScalarTrainer.withSampleStream` serve the rest. The shape
lists stay in both types, so construction and execution use the same state ordering.
Command-line selection lives in `TorchLean.NN.Module.Command`.
-/

namespace nn.ObjectiveModule

/-- Every state tensor's entries as binary64 values, row-major, handed to `visit` one tensor at a
time and in order, so that only one tensor's values are held at once: the values of `state`,
widened. A binary32 or binary64 tensor updated on a GPU is read from the device without building a
host tensor (`ParamList.forFlatValues`). -/
def forStateValues {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    [TensorTransfer α]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (module : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (visit : FloatArray → IO Unit) : IO Unit :=
  ParamList.forFlatValues (ScalarTrainer.state module) visit

end nn.ObjectiveModule

end TorchLean

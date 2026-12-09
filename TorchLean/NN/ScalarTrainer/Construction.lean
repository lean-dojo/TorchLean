/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer
public import TorchLean.NN.ScalarTrainer.Eager

/-!
# Scalar Trainer Construction

Allocate parameter state and build the eager trainer. The public contract is in
`TorchLean.NN.ScalarTrainer`.
-/

public section

namespace TorchLean

open TorchLean.Tensor

/--
Build a `ScalarTrainer` from initial parameters, passed curried in `paramShapes` order, and an
operation-generic loss definition.

`loss` is written once against the `Ops` interface over the concatenated context
`paramShapes ++ inputShapes`, followed by the data inputs. Each step executes it on the autograd
tape, on the CPU or on CUDA as `options.device` selects. `initRoles` gives the role of each
parameter, every one trainable by default; only trainable ones receive gradients and updates. On
CUDA, `step` runs each batch step (`ScalarTrainer.BatchStep`).
-/
def ScalarTrainer.create {α δ : Type} [Storage α] [Storage δ]
    [Context α] [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape}
    (options : Session.Config := {})
    (initRoles : StateRoles paramShapes := .all .trainable)
    (validateDataInputs : TensorPack δ dataInputShapes → Except String Unit :=
      fun _ => pure ())
    (loss : Program α (paramShapes ++ inputShapes) [] dataInputShapes δ)
    (step : ScalarTrainer.BatchStep := .standard) :
    CurriedTensor α paramShapes
      (IO (ScalarTrainer α δ paramShapes inputShapes dataInputShapes)) :=
    CurriedRef.curry (Ref := (Tensor α ·)) (ss := paramShapes)
      (β := IO (ScalarTrainer α δ paramShapes inputShapes dataInputShapes))
    (fun initParams => do
      let parameters ← ParamList.ofPack (α := α) initParams initRoles
      let validateDataInputsIO (inputs : TensorPack δ dataInputShapes) : IO Unit :=
        IO.ofExcept (validateDataInputs inputs)
      eager options parameters validateDataInputsIO loss step)

end TorchLean

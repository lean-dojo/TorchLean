/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.State
public import TorchLean.NN.Checkpoint.Blocks
public import TorchLean.NN.Builder.Layer

/-!
# Runtime Checkpoints

The usual workflow in TorchLean examples: train a model for a few steps, save its state, and
restore that state before inference or further training.

`Checkpoint.State.save` and `Checkpoint.State.load` store a shape-indexed `TensorPack α` in the
binary container of `TorchLean.Checkpoint`, which checks the expected layout on loading.
Trainers, sessions and runtime modules all go through this checked API. To exchange weights with
other frameworks, `Checkpoint.Safetensors` (`TorchLean.NN.Checkpoint.Safetensors`) reads and writes
safetensors files in the same word layout.

## Scalar encodings

`Checkpoint.Encoding α` fixes the format tag and the stored word of each scalar. The instances
store the exact bits of `Float`, `Float32` and configured binary formats of every supported width,
and every stored value decodes to itself (`Checkpoint.Encoding.decode_encode_scalar`); a native
NaN word that Lean would canonicalize on reading is rejected. The complex instance stores both
coordinates in their component encoding. Loading checks the
format tag as well as the state layout, so a checkpoint is never cast silently to another scalar
format.

## Trainers, sessions and modules

`trained.save path` on a result of `Trainer.train` keeps the trained state's scalar encoding, and
`Session.load` restores a checkpoint into a compatible training session. A runtime module on CPU
or CUDA saves with `Checkpoint.State.save (← module.state) path` and restores with
`module.setState (← Checkpoint.State.load shapes path)`. Both directions copy the whole state
through host memory. `Checkpoint.Optimizer` saves backend-owned optimizer state separately.
-/

@[expose] public section

namespace TorchLean
namespace Checkpoint

namespace Optimizer

/--
Save what the module's runtime backend keeps on its side (`ScalarTrainer.checkpointBlocks`) to
`path`: the optimizer state the eager CUDA trainer holds on the device, for Adam, AdamW, Muon and
SOAP alike, the random counter, so dropout continues with the next mask after a restore, and the
update path. The file is the blocks' encoding (`Checkpoint.Blocks.encode`), the format of run
checkpoints.

A CPU trainer has no backend-owned optimizer state, and the call fails instead of writing a
resume checkpoint without the optimizer's state, which the caller then holds. On CUDA the state
of an optimizer that updates on the host is the caller's too and is not in the file; a run
checkpoint (`Trainer.Session.saveRun`) holds it.
-/
def save
    {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (objective : TorchLean.nn.ObjectiveModule α β stateShapes inputShapes
      dataInputShapes)
    (path : System.FilePath) : IO Unit := do
  match objective.optimizerStateReader? with
  | some _ =>
      let bytes := Checkpoint.Blocks.encode (← objective.checkpointBlocks)
      Checkpoint.writeAtomically path fun handle => handle.write bytes
  | none =>
      throw <| IO.userError
        "Checkpoint: selected trainer does not expose backend-owned optimizer state"

/--
Restore the optimizer state, random counter and update path written by `save`. A file that does
not decode, belongs to another parameter layout or dtype, or to another Adam configuration than
the trainer's history has, and a state that fails a check of `Session.OptimizerState.install`,
are rejected, leaving the backend's state unchanged. The settings of Muon and SOAP are not in the
file and are not compared.
-/
def load
    {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (objective : TorchLean.nn.ObjectiveModule α β stateShapes inputShapes
      dataInputShapes)
    (path : System.FilePath) : IO Unit := do
  match objective.optimizerStateReader? with
  | some _ =>
      let some found := Checkpoint.Blocks.decode (← IO.FS.readBinFile path)
        | throw <| IO.userError s!"Checkpoint: {path} holds no optimizer state"
      objective.installRunBlocks found
  | none =>
      throw <| IO.userError
        "Checkpoint: selected trainer does not expose backend-owned optimizer state"

/-- Hand `visit` the backend-owned optimizer state as binary64 values, one tensor at a time
(`ScalarTrainer.OptimizerStateReader.forValues?`): by parameter, the moments, statistics and bases a
GPU holds, then one array of their step counts (exact up to $2^{53}$) and bias-correction powers.
Nothing changes. Fails, as `save` does, when the trainer exposes no backend-owned state, and when
its backend does not list it. -/
def forValues
    {α β : Type} [TorchLean.Storage α] [TorchLean.Storage β]
    {stateShapes inputShapes dataInputShapes : List Shape}
    (objective : TorchLean.nn.ObjectiveModule α β stateShapes inputShapes
      dataInputShapes)
    (visit : FloatArray → IO Unit) : IO Unit := do
  match objective.optimizerStateReader? with
  | some { forValues? := some forValues, .. } => forValues visit
  | some _ =>
      throw <| IO.userError "Checkpoint: selected trainer does not list its optimizer state"
  | none =>
      throw <| IO.userError
        "Checkpoint: selected trainer does not expose backend-owned optimizer state"

end Optimizer

namespace State

/--
Write `state` to `path` atomically, tagged with the scalar format of `α`, each scalar stored as its
`Encoding α` word (PyTorch: `torch.save(model.state_dict(), path)`).
-/
def save {α : Type} [Storage α] [Encoding α] {shapes : List Shape}
    (state : TensorPack α shapes) (path : System.FilePath) : IO Unit :=
  writeStateBits path state

/--
Read a state of layout `shapes` from `path` without touching any runtime module (PyTorch:
`torch.load(path)`). `shapes` is usually `nn.Sequential.stateShapes model`. A different scalar
format, a missing, extra or misshapen tensor, a malformed word and a truncated or overlong file are
all rejected.
-/
def load {α : Type} [Storage α] [Encoding α] (shapes : List Shape)
    (path : System.FilePath) : IO (TensorPack α shapes) := do
  try
    let state ← readStateBits (ss := shapes) path
    pure state
  catch error =>
    throw <| IO.userError s!"Checkpoint: load failed for {path}: {error}"

end State

end Checkpoint
end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.ParamList
public import TorchLean.NN.Ops
public import TorchLean.NN.Optimizer.Update
public import TorchLean.Tensor.Random
public import TorchLean.NN.Checkpoint.Blocks

/-!
# Scalar Trainer Interface

The trainer contract and optimizer options. Code that consumes a trainer needs only this module,
because backend construction lives in separate modules.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/--
The read hook for optimizer state owned by a backend-specific trainer. CUDA eager training, for
example, keeps Adam's moment buffers on the device. A trainer without hidden optimizer state
leaves this hook absent. Checkpoints of the state go through `ScalarTrainer.checkpointBlocks`.
-/
structure ScalarTrainer.OptimizerStateReader where
  /-- Hand `visit` every value of the backend-owned optimizer state that the next update reads, as
  binary64 values, row-major, one tensor at a time: by parameter slot in increasing order, each
  slot's moments, statistics, bases and entrywise state tensors in declaration order, and last
  one array of the step count and two bias-correction powers of every slot that has them (Adam's,
  AdamW's and SOAP's; Muon's and the entrywise rules' have none). A step count is exact up to
  $2^{53}$. Nothing changes. `none` for a backend that does not list its state. -/
  forValues? : Option ((FloatArray → IO Unit) → IO Unit) := none

/-- An optimizer's update on the device, with its settings for one step: what the eager CUDA
trainer runs so that the optimizer's state never leaves the device. -/
inductive optim.Native (α : Type) where
  /-- An entrywise rule at device buffers (`optim.Lanes.Rule`: SGD, momentum SGD, AdaGrad,
  RMSProp, Adadelta or any other) with its state tensors on the device, run by the step its host
  update runs. -/
  | entrywise (rule : optim.Lanes.Rule α LibTorch.Buffer)
  /-- Adam with device-resident moments; at `coupledWeightDecay = some λ` each step reads the
  gradient `g + p * λ` of the parameter `p`, torch's coupled `weight_decay`. -/
  | adam (lr beta1 beta2 eps : α) (coupledWeightDecay : Option α)
  /-- Adam with decoupled weight decay and device-resident moments. -/
  | adamW (lr weightDecay beta1 beta2 eps : α)
  /-- Muon (`optim.Muon.update` with `optim.Muon.NewtonSchulz.orthogonalizer newtonSchulz`) with
  device-resident momentum buffers. -/
  | muon (lr momentum : α) (nesterov : Bool) (newtonSchulz : optim.Muon.NewtonSchulz.Config α)
  /-- SOAP (`TorchLean.optim.SOAP.update`) with device-resident moments, statistics and bases. -/
  | soap (lr beta1 beta2 eps weightDecay shampooBeta : α) (preconditionFrequency : ℕ)

/-- How a training step updates the parameters from the summed gradient. -/
inductive ScalarTrainer.Update (α : Type) [Storage α] (paramShapes : List Shape) where
  /-- An optimizer with a device update, keeping its state on the device. -/
  | native (optimizer : optim.Native α)
  /-- An optimizer without one: the gradient goes to the host, where `apply` updates the
  parameters. -/
  | host (apply : TensorPack α paramShapes → IO Unit)
  /-- The caller's own use of the gradient on the device: `apply` gets the mean gradient of every
  trainable parameter storage as a device buffer, in parameter order (one per first slot of a
  storage, `ParamList.canonicalSlotIndices`, with the gradients of the slots that share it summed).
  The buffers live only during the call, so `apply` copies what it keeps. It may set parameters
  (`Param.setCUDAValue`) or leave them; the trainer's optimizer history and update path stay as
  they are. `nn.ObjectiveModule.lbfgs` reads its gradients this way. -/
  | device (apply : Array LibTorch.Buffer → IO Unit)

/-- The value inputs of one sample of a trainer's step (`ScalarTrainer.step?`): tensors in the
trainer's scalar, or binary64 tensors that the step records with the values of their conversion
(`TensorTransfer.ofFloatTensor`, `Session.inputBinary64`). On CUDA, binary64 inputs of a scalar
with `TensorTransfer.deferredInitial` go to the device without a host tensor in the scalar, unless
the session computes in another dtype (mixed precision), where they are converted first. -/
inductive ScalarTrainer.Inputs (α : Type) [Storage α] (inputShapes : List Shape) where
  /-- Tensors in the trainer's scalar. -/
  | values (inputs : TensorPack α inputShapes)
  /-- Binary64 tensors, converted to the trainer's scalar as they are recorded. -/
  | binary64 (inputs : TensorPack Float inputShapes)

instance {α : Type} [Storage α] {inputShapes : List Shape} :
    Coe (TensorPack α inputShapes) (ScalarTrainer.Inputs α inputShapes) :=
  ⟨.values⟩

/-- The inputs as tensors in the trainer's scalar, binary64 ones converted
(`TensorTransfer.ofFloatTensor`), for a step that reads them on the host. -/
def ScalarTrainer.Inputs.toPack {α : Type} [Storage α] [TensorTransfer α]
    {inputShapes : List Shape} : ScalarTrainer.Inputs α inputShapes → IO (TensorPack α inputShapes)
  | .values inputs => pure inputs
  | .binary64 inputs => Pack.mapM TensorTransfer.ofFloatTensor inputs

/-- Where optimizer history is maintained for a trainer's updates. -/
inductive ScalarTrainer.UpdatePath where
  /-- Updates on host tensors by an optimizer whose state is returned to the caller. -/
  | host
  /-- Backend-native updates, which may keep optimizer moments on the device. -/
  | native
  deriving BEq

/--
Bundle a scalar-loss training loop for fixed module state and an input signature.

Backend constructors supply the curried operations. `ScalarTrainer.loss` and `ScalarTrainer.grad`
run them on packed inputs, and `nn.ObjectiveModule.step` uses them for one optimizer update.
Passing `value := true` to `grad` or `loss := true` to `step` also returns the objective value.
`getState` reads the current parameters and persistent buffers. A trainer is the one owner of its
state, of the runtime configuration it was created with and of its backend's operations;
`nn.ObjectiveModule` is its name as a scalar objective.
-/
structure ScalarTrainer (α δ : Type) [Storage α] [Storage δ]
    (paramShapes inputShapes : List Shape)
    (dataInputShapes : List Shape := []) where
  /-- Mutable module state. Entries with `requiresGrad = false`, frozen parameters and buffers, take
  no optimizer update. -/
  state : ParamList α paramShapes
  /-- The runtime configuration the backend constructor built the operations below with: device,
  backend and session settings. -/
  runtime : Session.Config
  /-- Compute the scalar loss for a curried input pack. -/
  lossFn :
    CurriedTensor α inputShapes
      (CurriedTensor δ dataInputShapes (IO (Tensor α [])))
  /-- Curried backend operation returning `(loss, gradients)` from one forward tape. -/
  lossAndGradFn :
    CurriedTensor α inputShapes
      (CurriedTensor δ dataInputShapes
        (IO (Tensor α [] × TensorPack α paramShapes)))
  /-- Compute gradients aligned with `paramShapes` for a curried input pack. -/
  gradFn :
    CurriedTensor α inputShapes
      (CurriedTensor δ dataInputShapes (IO (TensorPack α paramShapes)))
  /-- Save and restore optimizer state retained inside the selected runtime backend. -/
  optimizerStateReader? : Option ScalarTrainer.OptimizerStateReader := none
  /--
  Release backend-owned optimizer buffers and clear their configuration and update path; the
  eager CUDA trainer runs its batch step's `reset` first (`ScalarTrainer.BatchStep.reset`).

  `nn.ObjectiveModule.initOptimizer` calls this to start a fresh history. Parameters keep their
  values, and trainers without hidden optimizer state keep the default no-op.
  -/
  resetOptimizerState : IO Unit := pure ()
  /--
  Select the update path before the first update, rejecting a different path until reset.

  Device moments and the host optimizer state returned to the caller are separate histories.
  CUDA callers must call `initOptimizer` before switching between them. Backends without hidden
  optimizer state leave this hook a no-op.
  -/
  useOptimizerPath : ScalarTrainer.UpdatePath → IO Unit := fun _ => pure ()
  /--
  One training step on a nonempty batch, with any update: the mean of the samples' gradients is
  formed on the device and applied once. `readLoss` requests the mean loss from the same forward
  passes; a false flag returns `none` without reading losses to the host. Batches of one and of
  many share optimizer state. A step that fails restores what `saveStep` saved before it, and
  rethrows. A sample's value inputs come in the trainer's scalar or in binary64
  (`ScalarTrainer.Inputs`). A step that was asked for the loss and returns `none` is an error: the
  eager trainer raises it inside the step, and for other trainers the callers
  (`nn.ObjectiveModule.step`, `Trainer.Runner.step`) raise it after restoring what `saveStep` saved
  before the step.
  -/
  step? : Option (ScalarTrainer.Update α paramShapes →
    Array (ScalarTrainer.Inputs α inputShapes × TensorPack δ dataInputShapes) →
    (readLoss : Bool) → IO (Option (Tensor α []))) := none
  /--
  Start a training step on the host path: advance the random counter once and return the step's
  stream base. Sample `k` of the step draws from `Random.streamOf base k` (`useStream`), as
  in `step?`, so a sample's dropout masks do not depend on the path.
  -/
  beginStep : IO ℕ := pure 0
  /-- Draw random tensors from the given sample stream, or from the counter again on `none`. -/
  useStream : Option ℕ → IO Unit := fun _ => pure ()
  /-- Read current module state, synchronizing device mirrors if needed. -/
  getState : IO (TensorPack α paramShapes)
  /--
  What the backend holds between steps besides the module state, as checkpoint blocks: the random
  counter, which update path the optimizer history belongs to, and the optimizer state on the
  device, whatever the optimizer. A run checkpoint stores them. The default fails, for a backend
  that does not list what it holds.
  -/
  checkpointBlocks : IO (List Checkpoint.Block) :=
    throw <| IO.userError "torch: this trainer's backend does not list what a run checkpoint holds"
  /-- Install blocks that `checkpointBlocks` returned. Blocks that fail a check leave the random
  counter, the update path and the optimizer state unchanged. (The step's `checkpoint` hook runs
  first, converting any history the step keeps in its own form into the trainer's.) -/
  installRunBlocks : List Checkpoint.Block → IO Unit := fun _ =>
    throw <| IO.userError "torch: this trainer's backend does not list what a run checkpoint holds"
  /--
  Save what a training step can change and return the action that puts it back: the parameters and
  buffers, the random counter that `beginStep` advances, the update path and the optimizer history
  the backend holds. No tensor is copied (`ParamList.save`): a step replaces these values and
  neither writes into nor releases those it replaces, which are freed once nothing holds them, so
  the action puts back live values, after a step that failed or one that succeeded. The action holds
  what it puts back, so the values and the history that a step replaces stay allocated until the
  action is dropped once the step returns: a step that replaces Adam's moments of two `1024 × 1024`
  binary32 layers holds 16,793,600 bytes more from its update to its end. A step that fails, in a
  forward, in its update or after it, runs the action before it rethrows, so the trainer is as it
  was before the step. The default saves the parameters and buffers.
  -/
  saveStep : IO (IO Unit) := ParamList.save state

/-- Run `body` as sample `k` of the training step whose stream base is `base`. -/
def ScalarTrainer.withSampleStream {α δ : Type} [Storage α] [Storage δ]
    {paramShapes inputShapes dataInputShapes : List Shape} {β : Type}
    (trainer : ScalarTrainer α δ paramShapes inputShapes dataInputShapes) (base k : ℕ)
    (body : IO β) : IO β := do
  trainer.useStream (some (Random.streamOf base k))
  tryFinally body (trainer.useStream none)

end TorchLean

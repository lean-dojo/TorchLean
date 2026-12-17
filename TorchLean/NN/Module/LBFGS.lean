/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Module.Objective
public import TorchLean.NN.Optimizer.LBFGS
public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.LibTorch.BatchStep

/-!
# L-BFGS on objective modules

`nn.ObjectiveModule.lbfgs` runs L-BFGS (`optim.LBFGS.step`) on the trainable parameters of any
objective module, every model and scalar, as `torch.optim.LBFGS` runs on a model's parameters:
the closure of each step evaluates the module's loss and gradient at one input pack and data pack,
and the parameters are one flat vector, the first slot of every trainable storage in parameter
order (shared slots counted once, their gradients summed, frozen parameters and buffers left out),
as torch's `_gather_flat_grad` concatenates its parameters.

On a trainer with its own CUDA step (`ScalarTrainer.step?`) and a native dtype, the flat vectors
are device buffers (`optim.LBFGS.Space.buffer`, in the layout of `Buffer.flatten`): every
evaluation is one batch step of one sample whose gradients the step hands over on the device
(`ScalarTrainer.Update.device`), and the parameters are set on the device. The step reads back the
loss of each evaluation and the scalar of each reduction, the values torch's step reads into
Python too, and nothing else. On other trainers the flat vectors are host tensors
(`optim.LBFGS.Space.tensor`) and each evaluation is `ScalarTrainer.grad`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace optim.LBFGS

/-- The scalar of a one-entry buffer, read back to the host as `α`. -/
def readScalar {α : Type} [Storage α] [TensorTransfer α] (buffer : LibTorch.Buffer) : IO α := do
  let values ← LibTorch.Buffer.toFloatArrayIO buffer
  let some value := values.data[0]?
    | throw <| IO.userError "L-BFGS: a device reduction returned no value"
  Session.scalarOfFloat value

/--
The device carrier: LibTorch buffers of one native dtype on one device, with the scalars of `α`
converted by `toFloat` and rounded to the dtype by each operation. `neg` multiplies by `-1`,
`axpy` is `Buffer.axpy`, the multiply-add that ATen's CUDA `add_` with `alpha` computes, and each
reduction is one kernel whose one value is read back: the dot product is the sum of the products
(`Buffer.reduceSum`, which with deterministic algorithms sums in the tree of
`LibTorch.reduceSumTree`, and otherwise in ATen's order, not cuBLAS's `ddot` that torch calls), the
summed magnitude the sum of the magnitudes, and the largest magnitude the row maximum of the
magnitudes, or the NaN of their sum when an entry is a NaN. The buffers of one operation must be on
one device.
-/
def Space.buffer {α : Type} [Storage α] [TensorTransfer α] (toFloat : α → Float) :
    Space α LibTorch.Buffer where
  neg x := LibTorch.Buffer.scale x (-1)
  sub := LibTorch.Buffer.sub
  scale x c := LibTorch.Buffer.scale x (toFloat c)
  axpy x y c := LibTorch.Buffer.axpy x y (toFloat c)
  dot x y := readScalar (α := α) (LibTorch.Buffer.reduceSum (LibTorch.Buffer.mul x y))
  maxAbs x :=
    let magnitudes := LibTorch.Buffer.abs x
    let largest := LibTorch.Buffer.reduceMaxByRow magnitudes 1 (LibTorch.Buffer.size magnitudes)
    let total := LibTorch.Buffer.reduceSum magnitudes
    readScalar (α := α) (LibTorch.Buffer.select (LibTorch.Buffer.isNaN total) total largest)
  sumAbs x := readScalar (α := α) (LibTorch.Buffer.reduceSum (LibTorch.Buffer.abs x))

end optim.LBFGS

namespace nn.ObjectiveModule

/-- The first slot of every trainable storage of `parameters`, in parameter order: the storages
that the flat vector of `lbfgs` lays out. -/
def trainableStorages {α : Type} [Storage α] {ss : List Shape} (parameters : ParamList α ss) :
    IO (Array (Param.Cells α)) := do
  let slots ← ParamList.canonicalSlotIndices parameters
  pure <| ((ParamList.optimizerStorage parameters).zip slots).zipIdx.filterMap
    fun ((storage?, slot?), k) => if slot? == some k then storage? else none

/-- An L-BFGS run bound to one objective module: its state, which persists from step to step, and
its step. -/
structure LBFGS (α β : Type) [Storage α] [Storage β] (inputShapes dataInputShapes : List Shape) :
    Type where
  /-- One `optim.LBFGS.step` on the objective at the input pack and the data pack: it returns the
  loss before the step and keeps the next state. -/
  step : TensorPack α inputShapes → TensorPack β dataInputShapes → IO α
  /-- The objective evaluations and the iterations of all steps so far (torch's `func_evals` and
  `n_iter`). -/
  counts : IO (ℕ × ℕ)

/--
Bind L-BFGS with the settings `config` to the trainable parameters of `m`, from an empty history
(`optim.LBFGS.State.init`); the module docstring describes the flat parameters and the two
carriers. `config` is checked for `α` (`optim.LBFGS.Config.validateFor`) and converted with
`ofFloat`.

A step that fails, in an evaluation or in the algorithm, puts the parameters, the buffers and
everything else `ScalarTrainer.saveStep` saves back as they were before it, keeps the previous
L-BFGS state and rethrows. The run's history does not reach the trainer's optimizer history:
another optimizer can run on the module before or after it, as Adam before L-BFGS in the
physics-informed networks of Raissi et al.

```lean
let run ← module.lbfgs { lineSearch? := some .torch }
for _ in [0:50] do
  let loss ← run.step inputs .nil
```
-/
def lbfgs {α β : Type} [Storage α] [Storage β] [Context α] [TensorTransfer α] [FromFloat α]
    [Op.Capability FMA α] {stateShapes inputShapes dataInputShapes : List Shape}
    (m : nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes)
    (config : optim.LBFGS.Config := {}) : IO (LBFGS α β inputShapes dataInputShapes) := do
  IO.ofExcept (config.validateFor (α := α))
  let options := config.toOptions.map (ofFloat (α := α))
  let storages ← trainableStorages (ScalarTrainer.state m)
  if storages.isEmpty then
    throw <| IO.userError "L-BFGS: the objective has no trainable parameters"
  -- One step from the state in `stateRef`, the trainer put back when it fails.
  let run {V : Type} (space : optim.LBFGS.Space α V) (stateRef : IO.Ref (optim.LBFGS.State α V))
      (objective : optim.LBFGS.Objective α V) : IO α := do
    let restore ← m.saveStep
    try
      let (loss, next) ← optim.LBFGS.step space options objective (← stateRef.get)
      stateRef.set next
      pure loss
    catch error =>
      restore
      throw error
  match m.step?, TensorTransfer.toFloatArray? (α := α) with
  | some trainerStep, some flatten =>
    let toFloat (x : α) : Float := (flatten (s := []) (Tensor.scalar x)).get! 0
    let stateRef ← IO.mkRef (optim.LBFGS.State.init : optim.LBFGS.State α LibTorch.Buffer)
    let values : IO (Array LibTorch.Buffer) :=
      storages.mapM fun storage => return (← Param.getCUDAValue storage.toParam).buffer
    -- A flat buffer in storage of its own, never a view of the parts.
    let flat (parts : Array LibTorch.Buffer) : IO LibTorch.Buffer :=
      LibTorch.force (LibTorch.Buffer.clone (LibTorch.Buffer.flatten parts))
    let objective (inputs : TensorPack α inputShapes)
        (dataInputs : TensorPack β dataInputShapes) :
        optim.LBFGS.Objective α LibTorch.Buffer :=
      { parameters := do flat (← values)
        setParameters := fun x => do
          let parts := LibTorch.Buffer.unflatten x (← values) true
          unless parts.size == storages.size do
            throw <| IO.userError "L-BFGS: the flat parameters have another layout"
          for (storage, part) in storages.zip parts do
            let value := { shape := storage.shape, buffer := part : LibTorch.SomeBuffer }
            Param.setCUDAValue storage.toParam (← IO.ofExcept (LibTorch.SomeBuffer.validate value))
        evaluate := do
          let gradientRef ← IO.mkRef (none : Option LibTorch.Buffer)
          let loss? ← trainerStep (.device fun gradients => do
              unless gradients.size == storages.size do
                throw <| IO.userError s!"L-BFGS: {gradients.size} device gradients for \
                  {storages.size} trainable storages"
              gradientRef.set (some (← flat gradients)))
            #[(inputs, dataInputs)] true
          let (some loss, some gradient) := (loss?, ← gradientRef.get)
            | throw <| IO.userError "L-BFGS: the evaluation returned no loss or no gradient"
          pure (loss.item, gradient) }
    pure
      { step := fun inputs dataInputs =>
          run (optim.LBFGS.Space.buffer (α := α) toFloat) stateRef (objective inputs dataInputs)
        counts := do
          let state ← stateRef.get
          pure (state.evaluations, state.iterations) }
  | _, _ =>
    let size := storages.foldl (fun total storage => total + storage.shape.size) 0
    let stateRef ← IO.mkRef (optim.LBFGS.State.init : optim.LBFGS.State α (Tensor α [size]))
    let flat (values : Array α) : IO (Tensor α [size]) :=
      if h : values.size = Shape.size [size] then pure (Tensor.ofArray values h)
      else throw <| IO.userError "L-BFGS: the flat parameters have another size"
    let objective (inputs : TensorPack α inputShapes)
        (dataInputs : TensorPack β dataInputShapes) :
        optim.LBFGS.Objective α (Tensor α [size]) :=
      { parameters := do
          let mut values : Array α := Array.emptyWithCapacity size
          for storage in storages do
            Param.syncToHost storage.toParam
            values := values ++ (← Param.getHostValue storage.toParam).toArray
          flat values
        setParameters := fun x => do
          let values := x.toArray
          let mut offset := 0
          for storage in storages do
            let part := values.extract offset (offset + storage.shape.size)
            if h : part.size = Shape.size storage.shape then
              Param.setHostValue storage.toParam (Tensor.ofArray part h)
            else
              throw <| IO.userError "L-BFGS: the flat parameters have another size"
            offset := offset + storage.shape.size
        evaluate := do
          let base ← m.beginStep
          let (gradients, loss) ← m.withSampleStream base 0 <|
            ScalarTrainer.grad m inputs dataInputs (value := true)
          let slots ← ParamList.canonicalSlotIndices (ScalarTrainer.state m)
          let sums ← ParamList.canonicalGradients slots gradients
          let mut values : Array α := Array.emptyWithCapacity size
          for (sum?, k) in sums.zipIdx do
            if slots[k]? == some (some k) then
              let some gradient := sum?
                | throw <| IO.userError "L-BFGS: a trainable storage has no gradient"
              values := values ++ gradient.tensor.toArray
          pure (loss.item, ← flat values) }
    pure
      { step := fun inputs dataInputs =>
          run (optim.LBFGS.Space.tensor [size]) stateRef (objective inputs dataInputs)
        counts := do
          let state ← stateRef.get
          pure (state.evaluations, state.iterations) }

end nn.ObjectiveModule

end TorchLean

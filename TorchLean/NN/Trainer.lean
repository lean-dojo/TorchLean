/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Model
public import TorchLean.NN.Sequential.Summary
public import TorchLean.NN.Models.FNO.Block -- shake: keep
public import TorchLean.NN.Models.Recurrent.Stack -- shake: keep
public import TorchLean.NN.Models.VQVAE.Autograd -- shake: keep
public import TorchLean.NN.Module -- shake: keep
public import TorchLean.NN.Trainer.Summary -- shake: keep

/-!
# Trainer

Create a trainer from a checked model, choose its loss and optimizer, then train or predict:

```lean
let trainer := Trainer.create model
  { objective := .mse
    optimizer := optim.adam { lr := 0.03 } }
let y0 ← trainer.predict x
let trained ← trainer.train data { steps := 200, samplesPerStep := 16, logEvery := 25 }
trained.printSummary
trained.save "model.state"
```

`trainer.train` and `trainer.open` accept `Tensor Float` values and execute in the scalar selected
by `arithmetic` and `precision`: binary32 by default, `Float32` for `native` or FloatLib's
`ExecFloat.Binary 8 23` for `ieee`. Results record that selection and read the values back to
`Float` exactly.

For a different scalar, `trainer.open (.cpu α)` keeps inputs, parameters, predictions, and
losses in `α` throughout a CPU session. Supply `initialState?` with typed state when initialization
must preserve digits beyond the model's stored seeded `Float` values. Both forms of
`trainer.open` return a `Trainer.Session`, for programs that drive the optimizer loop themselves.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean

namespace Trainer

universe u

/--
Runtime, device, arithmetic, and optimizer settings for a trainer or one training call.

The runtime fields (`backend`, which determines the device, `seed`, `showBackend`) are those of
`Session.Config`, which this record extends, so `{ runtime with optimizer := ... }` builds one
from a runtime configuration.

Example:
```lean
-- The defaults train on the CPU in Lean's `Float32`. `ieee` selects the bit-level reference
-- semantics, which helps decide whether a result is a rounding artifact.
def settings : Trainer.RunConfig :=
  { optimizer := optim.sgd { lr := 0.01, momentum := some 0.9 }
    arithmetic := .native
    backend := .maintained .cpu }
```
-/
structure RunConfig extends Session.Config where
  /-- Optimizer used unless a training call supplies another run configuration. -/
  optimizer : optim.Config := optim.sgd { lr := 0.01 }
  /--
  Arithmetic semantics selected by `trainer.open` and the managed training methods.

  `native` trains in Lean's `Float32` and `ieee` in FloatLib's `ExecFloat.Binary 8 23` at the
  default binary32 precision, and `Tensor Float` values are converted at the boundary. These
  methods reject `complex`, while `trainer.open (.cpu α)` runs in the scalar it is given.
  -/
  arithmetic : Arithmetic := .native
  /--
  The floating-point format of the run: `binary32` by default, `binary64`, `binary16`, or
  `bfloat16`. In `binary64`, `native` trains in Lean's `Float` on the CPU and in binary64 tensors
  on CUDA, and `ieee` in FloatLib's `ExecFloat.Binary 11 52`. In `binary16` and `bfloat16`,
  `native` trains in `Half` or `BFloat16` on the CPU and in ATen `float16` or `bfloat16` tensors
  on CUDA, and `ieee` in `ExecFloat.Binary 5 10` or `ExecFloat.Binary 8 7`. Every value,
  parameters and optimizer moments included, is stored in the format, with no wider master copy;
  `mixed` adds one. Optimizer settings must survive rounding to the format: binary16 needs an Adam
  `eps` of about `1e-4` rather than `1e-8`, and bfloat16 a second `betas` coefficient of at most
  `0.996`, since `0.999` rounds to one. The reproducible matrix product and SOAP's QR factorization
  support binary32 and binary64 only.
  -/
  precision : Precision := .binary32

/--
Model-independent options accepted by `Trainer.create`: the run settings of `RunConfig` and the
training objective.

Managed training runs in the scalar that `arithmetic` and `precision` select and exchanges `Float`
values with the caller, while `trainer.open (.cpu α)` keeps the scalar it is given in the session
and its finished result.
-/
structure Config (input output : Shape) extends RunConfig where
  /-- The target that the objective compares the model output with (`autograd.Model.Target`): a
  tensor of the output's shape by default, class indices (`.labels`), which the trainer passes
  to the loss as data and never converts to the scalar type, or `.none` for an objective of the
  output alone (`autograd.Model.Loss.custom`), which takes no target input, so nothing is
  converted or uploaded for it. -/
  target : autograd.Model.Target := .value output
  /-- Training objective attached to this trainer, a loss on the model output and `target`
  (`autograd.Model.Loss`). Against the default target it is mean squared error by default; a
  `labels` target has no default, so its configuration names its loss.

  Example:
  ```lean
  -- Regression scores a prediction against a target tensor.
  def regression : autograd.Model.Loss [1] (.value [1]) := .mse

  -- Classification needs the axis the logits live on, here the only axis of a ten-class output.
  def classification : autograd.Model.Loss [10] (.value [10]) := .crossEntropy 0

  -- Class indices of a batch of four samples, each with three classes.
  def labels : Trainer.Config [4, 2] [4, 3] :=
    { target := .labels [4] [] 3, objective := .crossEntropy 1 }
  ```
  -/
  objective : autograd.Model.Loss output target := by exact .mse

/-! ## The input of a trainer -/

/--
The model a trainer trains on inputs of shape `σ`, chosen by the trainer's `indices`, the entry
type of its input as `Sample.Entry` gives it: for `none`, a sequential model of one tensor in the
scalar; for `some n`, a model of one index tensor with entries in `Fin n` (`nn.IndexedModel`), such
as a batch of token ids. The objective takes an index input as data, so it never receives a
gradient and is never converted to the scalar, and on CUDA an embedding reads it as indices.
-/
@[reducible] def Model (σ τ : Shape) : Option Nat → Type 1
  | none => nn.Sequential σ τ
  | some n => nn.IndexedModel σ τ (Fin n)

/-- The value inputs of a trainer's model: its input for a tensor input, none for an index
input. -/
@[reducible] def valueInputs (σ : Shape) : Option Nat → List Shape
  | none => [σ]
  | some _ => []

/-- The data inputs of a trainer's model: none for a tensor input, its input for an index
input. -/
@[reducible] def dataInputs (σ : Shape) : Option Nat → List Shape
  | none => []
  | some _ => [σ]

/-- The element type of the data of a trainer's objective: the target's (`Target.Elem`) for a
tensor input, `Fin n` for an index input in `Fin n`. -/
@[reducible] def DataElem (target : autograd.Model.Target) : Option Nat → Type
  | none => target.Elem
  | some n => Fin n

/--
What an input asks of the target, found by instance search. The objective (`ObjectiveDef`) takes
all its data in one element type, so with an index input in `Fin n` the target is a tensor
(`value`, which has no data), no target (`none`, which has none either) or labels in `Fin n`, as
for next-token or masked-token prediction; a tensor input asks nothing. A classifier of index
inputs over another number of classes takes its classes as `value` weights (one-hot rows). The four
instances cover exactly these cases, so `Trainer.create` finds one for every valid pair and none for
labels over another class count.
-/
class Accepts (target : autograd.Model.Target) (indices : Option Nat) : Prop where
  /-- The condition: nothing for a tensor input, a `value` target or no target, the class count `n`
  of labels against an index input in `Fin n`. -/
  holds : match indices, target with
    | none, _ => True
    | some _, .value _ => True
    | some _, .none => True
    | some n, .labels _ _ classes => classes = n

instance Accepts.ofValue {shape : Shape} {indices : Option Nat} :
    Accepts (.value shape) indices := ⟨by cases indices <;> exact True.intro⟩

instance Accepts.ofTensorInput {target : autograd.Model.Target} : Accepts target none :=
  ⟨True.intro⟩

instance Accepts.ofNone {indices : Option Nat} : Accepts .none indices :=
  ⟨by cases indices <;> exact True.intro⟩

instance Accepts.ofLabels {leading trailing : Shape} {n : Nat} :
    Accepts (.labels leading trailing n) (some n) := ⟨rfl⟩

namespace Model

variable {σ τ : Shape}

/-- The state of a trainer's model: its parameter and buffer shapes, initializers, roles and
configuration check. -/
def spec : {indices : Option Nat} → Model σ τ indices → nn.StateSpec
  | none, model => nn.Sequential.toStateSpec model
  | some _, model => nn.Model.toStateSpec model

/-- The parameter and buffer shapes of a trainer's model, `nn.Sequential.stateShapes` for a
sequential one. -/
abbrev stateShapes {indices : Option Nat} (model : Model σ τ indices) : List Shape :=
  (spec model).stateShapes

/-- The roles of the state of a trainer's model. -/
abbrev roles {indices : Option Nat} (model : Model σ τ indices) : StateRoles model.stateShapes :=
  (spec model).roles

/-- The forward program of a trainer's model in `mode` over its state and its value inputs, with
its data inputs in `DataElem target indices`: `nn.Sequential.forward` of a sequential model, the
forward of an indexed one. -/
def forward (target : autograd.Model.Target) :
    {indices : Option Nat} → (model : Model σ τ indices) → nn.Mode →
      ∀ {α : Type}, [Storage α] → [Context α] →
        Program α ((spec model).stateShapes ++ valueInputs σ indices) τ (dataInputs σ indices)
          (DataElem target indices)
  | none, model => fun mode {α} _ _ => nn.Sequential.forward model mode (α := α)
  | some _, model => fun mode {α} _ _ => nn.Model.forward model mode (α := α)

/-- The check of the concrete data inputs of a trainer's model: none for a sequential model, the
indexed model's `validateInput`. -/
def validateInput (target : autograd.Model.Target) :
    {indices : Option Nat} → Model σ τ indices →
      TensorPack (DataElem target indices) (dataInputs σ indices) → Except String Unit
  | none, _ => fun _ => pure ()
  | some _, model => nn.Model.validateInput model

/-- A trainer's model as an `nn.Model` of its value and data inputs, the data in
`DataElem target indices`: `nn.Sequential.toModel` of a sequential model, an indexed model as it
is. -/
def toModel (target : autograd.Model.Target) {indices : Option Nat} (model : Model σ τ indices) :
    nn.Model (valueInputs σ indices) (dataInputs σ indices) (DataElem target indices) τ :=
  { spec model with
    validateInput := validateInput target model
    forward := forward target model }

end Model

/-- The loss program of `loss` with its data in `DataElem target indices`, as the objective of a
trainer of `indices` reads it: the loss itself, since a `value` target and no target have no data
and labels are in `Fin n` when `Accepts` holds. -/
def lossAt {τ : Shape} {target : autograd.Model.Target} :
    {indices : Option Nat} → Accepts target indices → autograd.Model.Loss τ target →
      ∀ {α : Type}, [Storage α] → [Context α] →
        Program α (τ :: target.valueShapes) [] target.dataShapes (DataElem target indices)
  | none, _, loss => loss.forward
  | some _, accepts, loss =>
    match target, accepts.holds, loss with
    | .value _, _, loss => loss.forward
    | .none, _, loss => loss.forward
    | .labels .., rfl, loss => loss.forward

/--
The objective of a trainer's model under `loss` (`nn.Model.Objective.fromLoss` of `Model.toModel`
and `lossAt`): its inputs are the model's value inputs followed by the target's, and its data the
model's data inputs followed by the target's labels. For a sequential model it is
`Loss.toObjectiveDef` of `nn.Sequential.toModel`.
-/
def objectiveDef {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (model : Model σ τ indices) (loss : autograd.Model.Loss τ target)
    (accepts : Accepts target indices) (mode : nn.Mode := .train) :
    ObjectiveDef (DataElem target indices) model.stateShapes
      (valueInputs σ indices ++ target.valueShapes) (dataInputs σ indices ++ target.dataShapes) :=
  nn.Model.Objective.fromLoss (Model.toModel target model) (lossAt accepts loss) mode

/-- The value inputs of a trainer's model at one input: the input itself for a tensor input, none
for an index input. -/
def inputValues {α : Type} [Storage α] {σ : Shape} :
    (indices : Option Nat) → Tensor (Sample.Entry α indices) σ →
      TensorPack α (valueInputs σ indices)
  | none, input => Pack.singleton input
  | some _, _ => Pack.nil

/-- The data inputs of a trainer's model at one input: none for a tensor input, the index tensor
for an index input. -/
def inputData {α : Type} [Storage α] {σ : Shape} (target : autograd.Model.Target) :
    (indices : Option Nat) → Tensor (Sample.Entry α indices) σ →
      TensorPack (DataElem target indices) (dataInputs σ indices)
  | none, _ => Pack.nil
  | some _, input => Pack.singleton input

/-- The data inputs of a concrete target in `DataElem target indices` (`Target.data`). -/
def targetData {α : Type} [Storage α] {target : autograd.Model.Target} :
    {indices : Option Nat} → Accepts target indices → target.Tensor α →
      TensorPack (DataElem target indices) target.dataShapes
  | none, _, tensor => target.data tensor
  | some _, accepts, tensor =>
    match target, accepts.holds, tensor with
    | .value _, _, _ => Pack.nil
    | .none, _, _ => Pack.nil
    | .labels .., rfl, tensor => Pack.singleton tensor

/-- The objective's inputs at `sample` (`objectiveDef`): the model's value inputs followed by the
target's, and the model's data inputs followed by the target's labels. -/
def sampleInputs {α : Type} [Storage α] {σ : Shape} {target : autograd.Model.Target}
    {indices : Option Nat} (accepts : Accepts target indices) (sample : target.Sample α σ indices) :
    TensorPack α (valueInputs σ indices ++ target.valueShapes) ×
      TensorPack (DataElem target indices) (dataInputs σ indices ++ target.dataShapes) :=
  ((inputValues indices sample.input).append (target.values sample.target),
    (inputData target indices sample.input).append (targetData accepts sample.target))

end Trainer

/--
A checked model together with its loss against `target`, runtime settings and initialization seed.
Its samples have inputs of shape `input` and targets of `target`'s shape
(`autograd.Model.Target.Sample`). The input is a tensor in the scalar by default, or with
`indices := some n` an index tensor in `Fin n`, such as token ids, for a model of index inputs
(`nn.IndexedModel`); the target is a tensor of the output's shape by default, or class indices.

`Trainer.create` builds one, and its dot-notation methods cover prediction, training and model
inspection.
-/
structure Trainer (input output : Shape)
    (target : autograd.Model.Target := .value output) (indices : Option Nat := none) where
  /-- Checked TorchLean model: an `nn.Sequential` for a tensor input, an `nn.IndexedModel` for an
  index input (`Trainer.Model`). -/
  model : Trainer.Model input output indices
  /-- Supervised objective used by `train`. -/
  objective : autograd.Model.Loss output target
  /-- Runtime, backend-contract, and optimizer choices carried by this trainer. When
  `Trainer.create` received a `TorchLean.nn.Builder`, its `seed` initialized the model, and changing
  the seed afterwards does not rebuild it. -/
  runtime : Trainer.RunConfig := {}
  /-- The target suits the input (`Trainer.Accepts`), found by instance search. -/
  [accepts : Trainer.Accepts target indices]

namespace Trainer

/-- Structured checked-model summary for this trainer: the layers of a sequential model, one row
for an indexed one (`nn.Model.summary`). -/
def summary {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices) : Except String nn.ModelSummary :=
  match indices, trainer with
  | none, trainer => nn.summary trainer.model
  | some _, trainer => nn.Model.summary trainer.model σ

/-- Print the checked-model summary under a caller-chosen heading. -/
def printSummary {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (label : String := "model") : IO Unit := do
  IO.println s!"{label}:"
  let details ← IO.ofExcept trainer.summary
  IO.println details

end Trainer

end TorchLean

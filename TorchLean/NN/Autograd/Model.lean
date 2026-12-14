/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Layer
public import TorchLean.NN.Sample

/-!
# Model Automatic Differentiation

Derivatives of a model with respect to its state and its input. `autograd.Model.State` is the
state of a model, and `autograd.Model.Loss τ target` is a scalar loss on the model output of shape
`τ` and a target port: a tensor in the scalar type (`Target.value`), which is differentiable as any
input, or class indices (`Target.labels`), which are data and get no gradient. `Loss.mse`,
`Loss.crossEntropy` and `Loss.custom` build losses, `Loss.detach` stops the gradient through the
model output, and `Loss.toObjectiveDef` pairs a loss with a model as the objective that the trainer
runs. A loss is also the trainer's objective (`Trainer.Config.objective`), and its `description`
stands for it in a run checkpoint's settings.

* `autograd.Model.grad` differentiates a loss with respect to the state.
* `autograd.Model.vjp` pulls an output cotangent back to the state and the input.
* `autograd.Model.jacrev` gives the Jacobian of the output with respect to the state.
* `autograd.Model.jvp` and `autograd.Model.hvp` give the directional derivative and the
  Hessian-vector product of a loss along a direction in the state.

Each takes the model's `mode`, evaluation by default (PyTorch's `model.eval()`). In `Mode.train`
the transform records the model once, so its random operators read keys fixed at recording, and
its passes read that one recording; buffer updates such as batch normalization's running
statistics are not written.

The modules under `TorchLean/NN/Autograd/` make up the public autograd API.
-/

@[expose] public section

namespace TorchLean

namespace autograd

namespace Model

/-- The complete state of `model`, parameters and persistent buffers, indexed by its statically
known tensor shapes. PyTorch analogue: `model.state_dict()`. -/
abbrev State {σ τ : Shape}
    (model : nn.Sequential σ τ) (α : Type) [TorchLean.Storage α] :=
  TensorPack α (nn.Sequential.stateShapes model)

/-- The target port of a loss: what a loss compares the model output with. -/
inductive Target where
  /-- A tensor of shape `shape` in the scalar type, a value input of the loss, which receives a
  gradient as any input. -/
  | value (shape : Shape)
  /-- Class indices in `Fin classes`, of the shape `leading ++ trailing` of the logits
  `leading ++ [classes] ++ trailing` without their class axis: a data input of the loss, which
  gets no gradient and is never converted to the scalar type. -/
  | labels (leading trailing : Shape) (classes : Nat)
  /-- No target: an objective of the model output alone, such as a likelihood, a reconstruction
  of the input or a contrastive loss over the batch (`Loss.custom`). The loss takes no value and
  no data input, so nothing is converted or uploaded for it; a sample carries a scalar that no loss
  reads. -/
  | none
  deriving Repr, DecidableEq

namespace Target

/-- The shapes of the value inputs that a target takes: its own for `value`, none for `labels` and
`none`. -/
def valueShapes : Target → List Shape
  | .value shape => [shape]
  | .labels .. => []
  | .none => []

/-- The shapes of the data inputs that a target takes: none for `value` and `none`, the labels for
`labels`. -/
def dataShapes : Target → List Shape
  | .value _ => []
  | .labels leading trailing _ => [leading ++ trailing]
  | .none => []

/-- The element type of a target's data inputs: `Fin classes` for `labels`, and `Unit`, which no
input has, for `value` and `none`. -/
def Elem : Target → Type
  | .value _ => Unit
  | .labels _ _ classes => Fin classes
  | .none => Unit

/-- The shape of a concrete target: its own for `value`, the logits' shape without the class axis
for `labels`, and a scalar that no loss reads for `none`. -/
@[reducible] def shape : Target → Shape
  | .value shape => shape
  | .labels leading trailing _ => leading ++ trailing
  | .none => Shape.scalar

/-- The number of classes of a `labels` target, and `none` for `value` and `Target.none`: the
`classes` of the `Data.Dataset` of samples against it. -/
@[reducible] def classes : Target → Option Nat
  | .value _ => Option.none
  | .labels _ _ classes => some classes
  | .none => Option.none

/-- A concrete target in the scalar `α`: a tensor in `α` for `value`, a tensor of class indices for
`labels` (`Sample.Entry`). -/
abbrev Tensor (α : Type) [TorchLean.Storage α] (target : Target) : Type :=
  TorchLean.Tensor (TorchLean.Sample.Entry α target.classes) target.shape

/-- A supervised sample against `target`: an input of shape `σ`, in `α` or, for
`indices := some n`, an index tensor in `Fin n` such as token ids (`Sample.Entry`), and a concrete
target. -/
abbrev Sample (α : Type) [TorchLean.Storage α] (σ : Shape) (target : Target)
    (indices : Option Nat := Option.none) : Type :=
  TorchLean.Sample.Supervised (TorchLean.Sample.Entry α indices) σ target.shape
    (TorchLean.Sample.Entry α target.classes)

/-- The value inputs of a concrete target. -/
def values {α : Type} [TorchLean.Storage α] :
    (target : Target) → target.Tensor α → TensorPack α target.valueShapes
  | .value _, tensor => Pack.singleton tensor
  | .labels .., _ => Pack.nil
  | .none, _ => Pack.nil

/-- The data inputs of a concrete target. -/
def data {α : Type} [TorchLean.Storage α] :
    (target : Target) → target.Tensor α → TensorPack target.Elem target.dataShapes
  | .value _, _ => Pack.nil
  | .labels .., indices => Pack.singleton indices
  | .none, _ => Pack.nil

/-- `dim` is the class axis of logits of shape `τ` against `target`: an axis of `τ` for a `value`
target of the logits' shape, and the axis after `leading` for `labels`, whose shape with the
classes at that axis is `τ`. -/
def ClassAxis (τ : Shape) (dim : Nat) : Target → Prop
  | .value shape => shape = τ ∧ dim < τ.rank
  | .labels leading trailing classes =>
    τ = leading ++ Shape.dim classes trailing ∧ dim = leading.rank
  | .none => False

end Target

/-- A scalar loss on a model output of shape `τ` and a target port `target`. Its configuration is
checked when it is built (the class axis of `crossEntropy` is a premise), so a loss with an invalid
configuration cannot be constructed. -/
structure Loss (τ : Shape) (target : Target) : Type 1 where
  /-- A description of the loss, which identifies it in a run checkpoint's settings
  (`Trainer.RunCheckpoint.settings`): a built-in loss by its constructor and attributes, a custom
  one by the name its caller gave it. -/
  description : String
  /-- The loss as a program over the differentiable operations, generic in the scalar type and the
  execution monad: the model output and the target's value inputs, then its data inputs. -/
  forward : ∀ {α : Type}, [TorchLean.Storage α] → [Context α] →
    Program α (τ :: target.valueShapes) [] target.dataShapes target.Elem

namespace Loss

/-- Mean squared error between a model output and its target. The default `.mean` reduction
averages over all entries, and `.sum` adds the squared differences.
PyTorch analogue: `torch.nn.MSELoss`. -/
def mse {τ : Shape}
    (reduction : TorchLean.Loss.Reduction := .mean) :
    Model.Loss τ (.value τ) :=
  { description := s!"mse {repr reduction}"
    forward := fun {α} _ _ => fun {m} _ _ output target =>
      TorchLean.Loss.mse
        (m := m) (α := α) (s := τ) output target
        (reduction := reduction) }

/-- Cross-entropy of logits along the class axis `dim` against `target`
(`TorchLean.Loss.crossEntropy`): class weights of the logits' shape, such as one-hot rows, for a
`value` target, or class indices for `labels`, whose log-probabilities are normalized in one level
(`TorchLean.Loss.crossEntropy` says what that loses in the far tail). The premise `classAxis`
(`Target.ClassAxis`, which `Target.none` never meets) is proved when the loss is built, from a
`Shape.AxisInBounds` instance, by `rfl`, by `simp` (a shape computed by appending, such as a batch
shape before the classes) or by `decide`, so no loss exists for an invalid axis or labels of
another shape. PyTorch analogue:
`torch.nn.CrossEntropyLoss`, which takes class probabilities or class indices. -/
def crossEntropy {τ : Shape} {target : Target}
    (dim : Nat)
    (classAxis : target.ClassAxis τ dim := by
      first
        | exact And.intro rfl TorchLean.Shape.AxisInBounds.proof
        | exact And.intro rfl rfl
        | (simp [TorchLean.autograd.Model.Target.ClassAxis]; done)
        | exact And.intro rfl (by decide))
    (reduction : TorchLean.Loss.Reduction := .mean) :
    Model.Loss τ target :=
  { description := s!"crossEntropy {dim} {repr reduction}"
    forward := fun {α} _ _ => fun {m} _ _ =>
      match τ, target, classAxis with
      | _, .value _, ⟨rfl, axisInBounds⟩ => fun logits weights =>
        letI : Shape.AxisInBounds dim _ := ⟨axisInBounds⟩
        TorchLean.Loss.crossEntropy (m := m) (α := α) dim logits (.weights weights)
          (reduction := reduction)
      | _, .labels leading _ _, ⟨rfl, _⟩ => fun logits labels =>
        TorchLean.Loss.crossEntropy (m := m) (α := α) leading.rank logits (.labels labels)
          (reduction := reduction)
      | _, .none, impossible => impossible.elim }

/-- A loss given by a checked program over the model output and `target`, under the name `name`,
its description: a run checkpoint saved under another name does not continue under this one, so
two different programs need two names. -/
def custom {τ : Shape} {target : Target} (name : String)
    (loss : ∀ {α : Type}, [TorchLean.Storage α] → [Context α] →
      Program α (τ :: target.valueShapes) [] target.dataShapes target.Elem) :
    Model.Loss τ target :=
  { description := s!"custom {name.quote}", forward := loss }

/-- Evaluate `loss` on a detached copy of the model output, so no gradient flows back into the
model. PyTorch analogue: `loss_fn(output.detach(), target)`. -/
def detach {τ : Shape} {target : Target}
    (loss : Model.Loss τ target) :
    Model.Loss τ target :=
  { description := s!"detach ({loss.description})"
    forward := fun {α} _ _ => fun {m} _ _ output =>
      CurriedRef.curry (Ref := fun s => Ops.Ref (m := m) (α := α) s) (ss := target.valueShapes)
        (β := CurriedRef (fun s => Ops.DataRef (m := m) (α := α) target.Elem s)
          target.dataShapes (m (Ops.Ref (m := m) (α := α) [])))
        fun values =>
          CurriedRef.curry (Ref := fun s => Ops.DataRef (m := m) (α := α) target.Elem s)
            (ss := target.dataShapes) fun data => do
              let detachedOutput ← Ops.apply (m := m) (α := α) (.detach (s := τ))
                  (output, ())
              CurriedRef.uncurry (Ref := fun s => Ops.DataRef (m := m) (α := α) target.Elem s)
                (ss := target.dataShapes)
                (CurriedRef.uncurry (Ref := fun s => Ops.Ref (m := m) (α := α) s)
                  (ss := target.valueShapes)
                  (loss.forward (α := α) (m := m) detachedOutput) values) data }

/--
The objective of `model` under `loss`, built from the loss: `nn.Model.Objective.fromLoss` of its
program, whose inputs are the model's value inputs followed by the target's, and whose data are the
model's data inputs followed by the target's labels, which share the element type of the model's
data (a sequential model has none). Its `validate` checks the model.

Training mode is the default, and `nn.Mode.eval` builds the graph that stateful layers use for
inference.
-/
def toObjectiveDef {ins dataIns : List Shape} {τ : Shape} {target : Target}
    (loss : Model.Loss τ target) (model : nn.Model ins dataIns target.Elem τ)
    (mode : nn.Mode := .train) :
    ObjectiveDef target.Elem model.stateShapes (ins ++ target.valueShapes)
      (dataIns ++ target.dataShapes) :=
  nn.Model.Objective.fromLoss model loss.forward mode

end Loss

/-- Lower `loss (model state input) target` to the typed scalar program used by autograd, the loss
of `Loss.toObjectiveDef`. Its arguments are the state tensors followed by the input and the
target's value inputs, and its data the target's labels. The model runs in `mode`, evaluation by
default; `.train` uses batch statistics in batch normalization. -/
def program {σ τ : Shape} {target : Target}
    (model : nn.Sequential σ τ)
    (loss : Loss τ target) (mode : nn.Mode := .eval) :
    ∀ {α : Type}, [TorchLean.Storage α] → [Context α] → Program α
        (nn.Sequential.stateShapes model ++ σ :: target.valueShapes)
        [] target.dataShapes target.Elem :=
  (loss.toObjectiveDef (model.toModel target.Elem) mode).loss

/--
Differentiate a model loss with respect to every tensor in the model state.

The result has the same shape-indexed layout as `State model α`. Set `value := true` to return
`(grad, lossValue)` from the same evaluation. Persistent buffers receive their mathematical
sensitivities too, except where an operator reads a buffer as a frozen input: BatchNorm's
running statistics in evaluation mode get zero. The model runs in `mode`, evaluation by default
(PyTorch's `model.eval()`); `.train` differentiates through batch statistics. Which state tensors
an optimizer updates is set separately, by their roles (`nn.Sequential.roles`).

PyTorch analogue: `torch.func.grad` of the loss as a function of the model state, and
`torch.func.grad_and_value` for `value := true`.
-/
def grad {σ τ : Shape} {port : Target}
    (model : nn.Sequential σ τ) (loss : Loss τ port)
    {α : Type} [TorchLean.Storage α] [Context α]
    (state : State model α)
    (input : Tensor α σ) (target : port.Tensor α)
    (value : Bool := false) (mode : nn.Mode := .eval) :
    IO (match value with
      | false => State model α
      | true => State model α × Tensor α []) := do
  IO.ofExcept (nn.Sequential.validate model)
  let result ← autograd.Program.grad (α := α)
    (paramShapes := nn.Sequential.stateShapes model) (inputShapes := σ :: port.valueShapes)
    (program model loss mode) state (.cons input (port.values target)) value (port.data target)
  pure <| match value, result with
    | false, (grad, _) => grad
    | true, ((grad, _), lossValue) => (grad, lossValue)

/--
Vector-Jacobian product of the model output with respect to the state and the input.

Pull `outputGradient` back through `model` and return `(stateGrad, inputGrad)`. Both values come
from one reverse pass. The model runs in `mode`, evaluation by default. PyTorch analogue: the
pullback that `torch.func.vjp` returns for the model as a function of its state and input, applied
to `outputGradient`.
-/
def vjp {σ τ : Shape} (model : nn.Sequential σ τ)
    {α : Type} [TorchLean.Storage α] [Context α]
    (state : State model α)
    (input : Tensor α σ) (outputGradient : Tensor α τ) (mode : nn.Mode := .eval) :
    IO (State model α × Tensor α σ) := do
  IO.ofExcept (nn.Sequential.validate model)
  let (stateGrad, inputGrads) ← autograd.Program.vjp
    (α := α)
    (paramShapes := nn.Sequential.stateShapes model)
    (inputShapes := [σ]) (τ := τ)
    (nn.Sequential.forward model mode (α := α))
    state
    (TorchLean.Pack.singleton input) outputGradient
  pure
    (stateGrad,
      TorchLean.Pack.head inputGrads)

/--
Reverse-mode Jacobian (`jacrev`) of the model output with respect to model state.

Returns one Jacobian tensor per state tensor, with the output axes followed by that state
tensor's axes. Each output entry costs one reverse pass from the one forward evaluation, so in
`Mode.train` every row reads the same random keys. The model runs in `mode`, evaluation by
default. PyTorch analogue: `torch.func.jacrev` of the model as a function of its state, which
returns one Jacobian per tensor in this layout.
-/
def jacrev {σ τ : Shape}
    (model : nn.Sequential σ τ)
    {α : Type} [TorchLean.Storage α] [Context α]
    (state : State model α)
    (input : Tensor α σ) (mode : nn.Mode := .eval) :
    IO (TensorPack α ((nn.Sequential.stateShapes model).map (τ ++ ·))) := do
  IO.ofExcept (nn.Sequential.validate model)
  let rows ← autograd.Program.jacrev
    (α := α)
    (paramShapes := nn.Sequential.stateShapes model)
    (inputShapes := [σ]) (τ := τ)
    (nn.Sequential.forward model mode (α := α))
    state
    (TorchLean.Pack.singleton input) .params
  pure rows

/--
Jacobian-vector product (JVP) of a scalar loss with respect to model state.

The result is the directional derivative of the loss along `stateDirection`, computed in one
forward-mode pass. With $x$ for `input`, and with `input` and `target` held fixed, it is

$$
\left.\frac{d}{dt}
\operatorname{loss}(\mathrm{state}+t\,\mathrm{stateDirection},x,\mathrm{target})
\right|_{t=0}.
$$

The model runs in `mode`, evaluation by default. PyTorch analogue: the tangent that
`torch.func.jvp` returns for the loss as a function of the model state.
-/
def jvp {σ τ : Shape} {port : Target}
    (model : nn.Sequential σ τ) (loss : Loss τ port)
    {α : Type} [TorchLean.Storage α] [Context α]
    (state : State model α)
    (input : Tensor α σ) (target : port.Tensor α)
    (stateDirection : State model α) (mode : nn.Mode := .eval) :
    IO (Tensor α []) := do
  IO.ofExcept (nn.Sequential.validate model)
  autograd.Program.jvp
    (α := α)
    (paramShapes := nn.Sequential.stateShapes model)
    (inputShapes := σ :: port.valueShapes)
    (program model loss mode)
    state
    (.cons input (port.values target))
    stateDirection (data := port.data target)

/--
Hessian-vector product (HVP) of a scalar loss with respect to model state.

The Hessian of the loss in the state is applied to `stateDirection`, with `input` and `target`
held fixed. The result has the same shape layout as `state`. It comes from one reverse pass over
dual numbers whose tangents are `stateDirection`. The model runs in `mode`, evaluation by default.
PyTorch analogue: `torch.autograd.functional.hvp`.
-/
def hvp {σ τ : Shape} {port : Target}
    (model : nn.Sequential σ τ) (loss : Loss τ port)
    {α : Type} [TorchLean.Storage α] [Context α]
    (state : State model α)
    (input : Tensor α σ) (target : port.Tensor α)
    (stateDirection : State model α) (mode : nn.Mode := .eval) :
    IO (State model α) := do
  IO.ofExcept (nn.Sequential.validate model)
  let (result, _) ← autograd.Program.hvp
    (α := α)
    (paramShapes := nn.Sequential.stateShapes model)
    (inputShapes := σ :: port.valueShapes)
    (program model loss mode)
    state
    (.cons input (port.values target))
    stateDirection (data := port.data target)
  pure result
end Model

end autograd

end TorchLean

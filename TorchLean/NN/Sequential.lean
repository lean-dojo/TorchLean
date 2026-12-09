/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Ops.Pure
public import TorchLean.NN.Loss
public import TorchLean.NN.Module.Objective

/-!
# TorchLean NN: Sequential Models

`TorchLean.nn.Sequential σ τ` runs `Layer`s left to right (PyTorch analogy: `torch.nn.Sequential`),
and `f >>> g` composes two models. `TorchLean.nn.Model` is the one model signature over typed input
ports, differentiable value inputs and non-differentiable data inputs such as token ids: a
sequential model is one with one value input (`Sequential.toModel`), and `nn.IndexedModel` one with
one data input. `Model.andThen` appends a sequential model to any model, and
`Model.Objective.fromLoss` pairs any model with a scalar loss program over target value and data
inputs as a `TorchLean.ObjectiveDef`, which the runtime training code executes.
-/

@[expose] public section

namespace TorchLean.nn

open TorchLean.Tensor
open Ops

/-! ## Sequential models -/

/--
`Sequential σ τ` runs `Layer`s left to right, from an input of shape `σ` to an output of shape `τ`
(PyTorch analogy: `torch.nn.Sequential`). It lives in `Type 1`, since a `Layer` stores a `Program`
quantified over the scalar type and the interpreter monad, so `IO (Sequential σ τ)` is ill-typed.
Models come from `nn.build seed builder`, or from the `model` of `nn.buildIO`, which draws a seed
in `IO`.
-/
inductive Sequential : Shape → Shape → Type 1 where
  /-- The empty sequence, which leaves a tensor unchanged. -/
  | id (s : Shape) : Sequential s s
  /-- Run one layer, then the remaining sequence. -/
  | cons {σ τ υ : Shape} : Layer σ τ → Sequential τ υ → Sequential σ υ

namespace Sequential

/-- Lift one layer into a sequential model. -/
def fromLayer {σ τ : Shape} (layer : Layer σ τ) : Sequential σ τ :=
  .cons layer (.id τ)

/--
Collect the parameter and persistent-buffer shapes owned by a sequential model, by concatenating
each layer's `stateShapes` in order.
-/
def stateShapes : {σ τ : Shape} → Sequential σ τ → List Shape
  | _, _, .id _ => []
  | _, _, .cons l rest => l.stateShapes ++ stateShapes rest

/-- The roles of the parameters and persistent buffers of a sequential model: each layer's
`roles` appended in order, over the flat state list of `stateShapes`. -/
def roles : {σ τ : Shape} → (m : Sequential σ τ) → StateRoles (stateShapes m)
  | _, _, .id _ => .nil
  | _, _, .cons l rest => l.roles.append (roles rest)

/-- Validate every layer's static value-level configuration. -/
def validate : {σ τ : Shape} → Sequential σ τ → Except String Unit
  | _, _, .id _ => pure ()
  | _, _, .cons layer rest => do
      layer.validate
      validate rest

/--
Initialization plan of a sequential model: each layer's `init` appended in order, which gives the
flat state list that `forward` and the supervised module constructors expect.
-/
def init : {σ τ : Shape} → (m : Sequential σ τ) → Init.Plan (stateShapes m)
  | _, _, .id _ => .nil
  | _, _, .cons l rest => l.init.append (init rest)

/-- Initial parameter and persistent-buffer values of a sequential model, the value of its plan
`init`. -/
def initState {σ τ : Shape} (m : Sequential σ τ) : TorchLean.TensorPack Float (stateShapes m) :=
  (init m).value

/-- The initial state of a model with a first layer is the first layer's, then the rest's. -/
theorem initState_cons {σ τ υ : Shape} (l : Layer σ τ) (rest : Sequential τ υ) :
    initState (.cons l rest) = l.initState.append (initState rest) :=
  Init.Plan.value_append l.init (init rest)

/-- Whether any layer in the sequence updates buffers in a training forward: whether any layer's
`nn.BufferEffect` is not `none`. -/
def isBufferUpdating : {σ τ : Shape} → Sequential σ τ → Bool
  | _, _, .id _ => false
  | _, _, .cons l rest => l.bufferEffect.updatesBuffers || isBufferUpdating rest

/--
`comp f g` runs `f`, then `g`. The infix `f >>> g` comes with `open scoped TorchLean.nn.Sequential`,
scoped so that it does not overload Lean's shift `>>>` elsewhere.
-/
def comp {σ τ υ : Shape} : Sequential σ τ → Sequential τ υ → Sequential σ υ
  | .id _, g => g
  | .cons l rest, g => .cons l (comp rest g)

@[inherit_doc comp] scoped infixr:80 " >>> " => comp

/--
Internal evaluator that splits the flat model state as it walks the model. It is the
reference-level forward pass behind `forward`.

After each layer's forward, `nn.BufferEffect.observe` issues the layer's buffer effect: in
`Mode.train`, a layer whose effect is `afterForward update` passes `update`, with its roles, its
state and its input, to the interpreter's `Ops.updateBuffers?` hook when the interpreter has one.
-/
def forwardState {σ τ : Shape} (model : Sequential σ τ) {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mode : Mode)
    (ps : Pack (Ref (m := m) (α := α)) (stateShapes model))
    (x : Ref (m := m) (α := α) σ) : m (Ref (m := m) (α := α) τ) :=
  match model with
  | .id _ => pure x
  | .cons l rest =>
      let (psL, psR) :=
        Pack.split (F := Ref (m := m) (α := α))
          (ss₁ := l.stateShapes) (ss₂ := stateShapes rest) ps
      do
        let y ← l.forwardRef (α := α) (m := m) mode psL x
        l.bufferEffect.observe l.roles mode psL x
        forwardState (model := rest) (α := α) (m := m) mode psR y

/--
The differentiable forward computation of a sequential model.

The result is operation-polymorphic: eager execution records an autograd tape, while typed-graph
execution records shape-indexed SSA data. `mode` selects the behavior of layers such as dropout and
batch normalization, and it does not switch gradient tracking on or off.
-/
def forward {σ τ : Shape} (model : Sequential σ τ) (mode : Mode := .eval)
    {α : Type} [TorchLean.Storage α] [Context α] :
    Program α (stateShapes model ++ [σ]) τ :=
  fun {m} _ _ =>
    CurriedRef.curry (Ref := Ref (m := m) (α := α))
      (ss := stateShapes model ++ [σ]) (β := m (Ref (m := m) (α := α) τ)) (fun args => do
        let (ps, x) := Pack.unsnoc (F := Ref (m := m) (α := α)) (ss := stateShapes model)
          (τ := σ) args
        forwardState (model := model) (α := α) (m := m) mode ps x)

/--
The checked pure call of `model` in `mode`, evaluation by default, at any scalar, with `params`
the values of all of its state (parameters and buffers): `validate model`, then `forwardState`
under the checked pure interpreter `Ops (Except String) α` (`functionalCall_of_validate`). The call
returns an error for a model that fails its checks, so `Sequential.invalid` never computes its
placeholder zeros here. It also returns an error for an operator with no rule at the scalar, such
as a `custom` node, whose program only a graph stores, and for an argument outside the domain of
an operator's rule, as the eager CPU tape does. Proofs state their results over the total meaning
`forwardState (m := Id)`. Each operation that succeeds returns the meaning's outputs
(`Ops.checkedApplyAll_eq_ok`), and a one-operator layer that passes its checks returns its rule's
output under both interpreters (`forwardState_fromLayer_op_checked`). No theorem identifies the
result of the call with the meaning of a whole model, however: the forward of a layer is a program
over any interpreter, and nothing proves that two interpreters agree on it. PyTorch analogue:
`torch.func.functional_call`.
-/
def functionalCall {σ τ : Shape} (model : Sequential σ τ) {α : Type}
    [TorchLean.Storage α] [Context α]
    (params : TorchLean.TensorPack α (stateShapes model)) (x : Tensor α σ)
    (mode : Mode := .eval) : Except String (Tensor α τ) := do
  validate model
  forwardState (m := Except String) model mode params x

  /-!
  ## Graph lowering

  `Mode.train` and `Mode.eval` choose how layers such as dropout and BatchNorm behave. For
  repeated graph execution, call `lowerToTypedGraph` once and evaluate the result with
  `nn.TypedGraphModel.forward`. The recorded graph keeps the layer mode selected during lowering.
  Eager inference on live parameters, without a backward tape, is `nn.Module.forward`.
  -/

  /--
  Lower a sequential model into a reusable `TypedGraph`.

  The model is recorded once as a typed SSA graph and can then be evaluated repeatedly.
  -/
  def lowerToTypedGraph {σ τ : Shape}
      (model : Sequential σ τ)
      (mode : Mode := .eval)
      {α : Type} [TorchLean.Storage α] [Context α] :
      IO (TypedGraph α (stateShapes model ++ [σ]) τ) :=
    match validate model with
    | .error message => throw <| IO.userError message
    | .ok () =>
        Program.lowerToTypedGraph (α := α)
          (paramShapes := stateShapes model) (inputShapes := [σ]) (τ := τ)
          (forward model (mode := mode) (α := α))

/-- The state of a sequential model: its layers' states in order, checked by `validate`. -/
def toStateSpec {σ τ : Shape} (model : Sequential σ τ) : StateSpec where
  kind := "Sequential"
  stateShapes := stateShapes model
  init := init model
  roles := roles model
  validateConfig := validate model

end Sequential

/-! ## Models over typed input ports -/

/--
A model with the value inputs `ins`, the data inputs `dataIns` with entries in `β` and one output
of shape `τ`: its state (`StateSpec`), a check of concrete data inputs and a forward program in each
mode. Value inputs are differentiable tensors in the execution scalar, as every `nn.Sequential`
input. Data inputs are non-differentiable tensors, such as token ids in `Fin vocabularySize`, which
never receive gradients and are never reinterpreted in the scalar.

An `nn.Sequential σ τ` is a model with one value input (`Sequential.toModel`) and an
`nn.IndexedModel σ τ β` one with one data input. `Model.andThen`, `Model.Objective.fromLoss` and
`nn.Module` take every model.
-/
structure Model (ins dataIns : List Shape) (β : Type) [Storage β] (τ : Shape) extends StateSpec
    where
  kind := "Model"
  /--
  Verdict on concrete data inputs, for conditions the shape type cannot express. Every runtime path
  checks the data inputs with it before running the program.
  -/
  validateInput : TensorPack β dataIns → Except String Unit := fun _ => pure ()
  /--
  The forward program in a given mode, scalar-polymorphic in its execution type: the state, then
  the value inputs, then the data inputs.
  -/
  forward :
    Mode → ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (stateShapes ++ ins) τ dataIns β

/-- A sequential model as a model with one value input, its own input, and no data inputs, which
take any element type `β`, `Unit` by default. -/
def Sequential.toModel {σ τ : Shape} (model : Sequential σ τ) (β : Type := Unit) [Storage β] :
    Model [σ] [] β τ :=
  { model.toStateSpec with
    forward := fun mode {α} _ _ => Sequential.forward model mode (α := α) }

namespace Model

/--
A model with no parameters or buffers for a configuration that failed a static check, labeled
`kind`. `StateSpec.validate` rejects it with `message` before allocation or execution, so its
program, zeros, never runs.
-/
def invalid {ins dataIns : List Shape} {β : Type} [Storage β] {τ : Shape}
    (kind message : String) : Model ins dataIns β τ where
  kind := kind
  stateShapes := []
  init := .nil
  roles := .nil
  validateConfig := .error message
  forward := fun _ {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := Ref (m := m) (α := α)) (ss := [] ++ ins)
      (β := CurriedRef (fun s => Ops.DataRef (m := m) (α := α) β s) dataIns
        (m (Ref (m := m) (α := α) τ)))
      fun _ => CurriedRef.curry (Ref := fun s => Ops.DataRef (m := m) (α := α) β s)
        (ss := dataIns) fun _ => Ops.const (m := m) (α := α) (Tensor.zeros τ)

/--
Run the sequential model `rest` on the output of `first`, a model with the inputs and the input
check of `first` and the state of `first` followed by that of `rest`.
-/
def andThen {ins dataIns : List Shape} {β : Type} [Storage β] {τ υ : Shape}
    (first : Model ins dataIns β τ) (rest : Sequential τ υ) : Model ins dataIns β υ :=
  { first.toStateSpec.append s!"{first.kind} → Sequential" rest.toStateSpec with
    validateInput := first.validateInput
    forward := fun mode {α} _ _ {m} _ _ =>
      CurriedRef.curry (Ref := Ref (m := m) (α := α))
        (ss := first.stateShapes ++ Sequential.stateShapes rest ++ ins)
        (β := CurriedRef (fun s => Ops.DataRef (m := m) (α := α) β s) dataIns
          (m (Ref (m := m) (α := α) υ)))
        fun arguments =>
          let (state, inputs) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := first.stateShapes ++ Sequential.stateShapes rest) (ss₂ := ins) arguments
          let (firstState, restState) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := first.stateShapes) (ss₂ := Sequential.stateShapes rest) state
          CurriedRef.curry (Ref := fun s => Ops.DataRef (m := m) (α := α) β s) (ss := dataIns)
            fun data => do
              let output ← CurriedRef.uncurry
                (Ref := fun s => Ops.DataRef (m := m) (α := α) β s) (ss := dataIns)
                (CurriedRef.uncurry (Ref := Ref (m := m) (α := α))
                  (ss := first.stateShapes ++ ins)
                  (first.forward mode (α := α) (m := m)) (firstState.append inputs)) data
              Sequential.forwardState (model := rest) (α := α) (m := m) mode restState output }

namespace Objective

/--
Pair a model with a scalar loss of its prediction and a target given by value inputs of the shapes
`targets` and data inputs of the shapes `dataTargets`, such as class labels.

The objective takes the model's value inputs followed by the target's as its inputs, and the
model's data inputs, checked by `validateInput`, followed by the target's as its data. Because the
packs are separate, data inputs never receive gradients and are never reinterpreted in the model's
floating-point element type; the target's data share the element type `β` of the model's. The
target shapes are independent of the output shape `τ`, so the loss may compare the prediction with
labels in another representation. Training mode is the default, so pass `mode := nn.Mode.eval` when
evaluating a mode-sensitive model.
-/
def fromLoss {ins dataIns : List Shape} {β : Type} [Storage β] {τ : Shape}
    {targets dataTargets : List Shape}
    (model : Model ins dataIns β τ)
    (loss : ∀ {α : Type}, [Storage α] → [Context α] → Program α (τ :: targets) [] dataTargets β)
    (mode : Mode := .train) :
    ObjectiveDef β model.stateShapes (ins ++ targets) (dataIns ++ dataTargets) :=
  { init := model.init
    roles := model.roles
    validate := model.validate
    validateDataInputs := fun data =>
      model.validateInput (Pack.split (ss₁ := dataIns) (ss₂ := dataTargets) data).1
    loss := fun {α} _ _ {m} _ _ =>
      CurriedRef.curry (Ref := Ref (m := m) (α := α)) (ss := model.stateShapes ++ (ins ++ targets))
        (β := CurriedRef (fun s => Ops.DataRef (m := m) (α := α) β s) (dataIns ++ dataTargets)
          (m (Ref (m := m) (α := α) [])))
        fun arguments =>
          let (state, inputsAndTargets) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := model.stateShapes) (ss₂ := ins ++ targets) arguments
          let (inputs, targetValues) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := ins) (ss₂ := targets) inputsAndTargets
          CurriedRef.curry (Ref := fun s => Ops.DataRef (m := m) (α := α) β s)
            (ss := dataIns ++ dataTargets) fun allData => do
              let (data, targetData) := Pack.split
                (F := fun s => Ops.DataRef (m := m) (α := α) β s)
                (ss₁ := dataIns) (ss₂ := dataTargets) allData
              let prediction ← CurriedRef.uncurry
                (Ref := fun s => Ops.DataRef (m := m) (α := α) β s) (ss := dataIns)
                (CurriedRef.uncurry (Ref := Ref (m := m) (α := α))
                  (ss := model.stateShapes ++ ins)
                  (model.forward mode (α := α) (m := m)) (state.append inputs)) data
              CurriedRef.uncurry (Ref := fun s => Ops.DataRef (m := m) (α := α) β s)
                (ss := dataTargets)
                (CurriedRef.uncurry (Ref := Ref (m := m) (α := α)) (ss := τ :: targets)
                  (loss (α := α) (m := m)) (.cons prediction targetValues)) targetData }

end Objective

end Model

end TorchLean.nn

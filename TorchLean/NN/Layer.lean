/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Init

/-!
# Layers

`TorchLean.nn.Layer` is the `torch.nn`-style builder layer for shape-typed models, and
`TorchLean.nn.Mode` is its execution mode. A layer packages model-state shapes and initial values
with an execution-polymorphic forward program, so model code does not list parameter and input
shapes by hand.

## Main definitions

- `TorchLean.nn.Mode` selects training or inference behavior.
- `StateSpec` is the state every layer and model owns: its label, state shapes, initialization plan,
  roles and configuration check.
- `BufferEffect` describes how a layer's training forward pass changes its buffers: not at all, by
  an update after the forward pass, or through the updates of nested layers during it.
- `Layer σ τ` packages a shape-typed layer with its state (parameters and buffers), its buffer
  effect and a polymorphic `forward` program.
- `nn.Layer.axisFirst` and `axisBack` move one axis of a reference first and back, one
  `Op.permute` each (`BatchNorm.toChannelFirst` and `ofChannelFirst` on references).

Sequential models (`TorchLean.nn.Sequential`) and their scalar objectives (`TorchLean.nn.Objective`)
are in `TorchLean.NN.Sequential`.

## PyTorch analogies

- `Layer` is like a small `nn.Module` definition whose parameters form a shape-indexed list and
  whose forward pass is a typed TorchLean program.
- `Mode` plays the role of `module.train()` and `module.eval()`: dropout and batch-normalization
  layers branch on it.
- `BufferEffect.afterForward` updates buffers, such as BatchNorm's running statistics, in a
  training forward, with the operators of the forward's interpreter.

The API covers what TorchLean's executable model constructors and training helpers need and leaves
out most of `torch.nn`.

## References

- PyTorch `torch.nn`: https://pytorch.org/docs/stable/nn.html
-/

@[expose] public section

namespace TorchLean.nn

/-!
### Mode

Layers whose training and inference behavior differ, such as dropout and batch normalization, read
the `Mode` argument that every forward pass receives.
-/

/--
Execution mode for layers that branch between training-time and inference-time behavior.

PyTorch analogy: `model.train()` / `model.eval()` (affects dropout, batchnorm, etc.).
-/
inductive Mode where
  /-- Training behavior: dropout is active and batch normalization uses batch statistics. -/
  | train
  /-- Inference behavior: dropout is off and batch normalization uses its running statistics. -/
  | eval
deriving Repr, DecidableEq

end TorchLean.nn

namespace TorchLean
namespace nn

open TorchLean.Tensor
open Ops

/-! ## Layer definitions -/

/--
The state of a layer or a model: its label, the shapes of its parameters and persistent buffers,
the initialization plan of that state, the role of each state tensor and the check of its static
configuration. `Layer` and `Model` extend it, so every model definition describes its state
the same way, and `StateSpec.append` is the state of one part followed by another's.
-/
structure StateSpec where
  /-- Label, shown in model summaries and error messages. -/
  kind : String := "Layer"
  /-- Shapes of parameters and persistent buffers, in the order expected by the forward program. -/
  stateShapes : List Shape
  /--
  Initial state: a seeded scheme or a supplied `Float` tensor for each state shape. Its tensors are
  `StateSpec.initState`, and every runtime allocates the state from them (`ParamList.ofPlan`).
  -/
  init : Init.Plan stateShapes
  /--
  The role of each state tensor: a trainable parameter (the default for every tensor), a frozen
  parameter or a buffer. Only trainable tensors receive gradients and optimizer updates.

  PyTorch analogy: `requires_grad` of a parameter, and `register_buffer`.
  -/
  roles : StateRoles stateShapes := .all .trainable
  /--
  Validate the static configuration before allocating runtime state or lowering a graph.

  The type enforces shape compatibility, and this check covers value-level configuration such as
  a dropout probability that must be finite and in `[0, 1]`.
  -/
  validateConfig : Except String Unit := pure ()

namespace StateSpec

/-- Initial state as `Float` tensors, the value of the plan `init`. -/
def initState (spec : StateSpec) : TensorPack Float spec.stateShapes :=
  spec.init.value

/--
Validate the complete static contract: the own `validateConfig`, then the initialization plan.
Every execution path runs these checks, so all of them reject a malformed custom layer or model
alike.
-/
def validate (spec : StateSpec) : Except String Unit := do
  spec.validateConfig
  spec.init.validate

/--
The state of `first` followed by that of `second`, labeled `kind`: the shapes, plans and roles
appended, and the checks of both, `first`'s first.
-/
def append (kind : String) (first second : StateSpec) : StateSpec where
  kind := kind
  stateShapes := first.stateShapes ++ second.stateShapes
  init := first.init.append second.init
  roles := first.roles.append second.roles
  validateConfig := do
    first.validate
    second.validate

end StateSpec

/--
A layer's buffer update: from the layer's state references and its input reference, the next state,
as a program of the interpreter that runs the forward, so that it computes where the forward does
(on the device of a CUDA session). `liftIO` runs an `IO` action in the interpreter's monad, for an
update that fails (`throw`) or has a host effect of its own. `read` is the host value of a
reference: an update that decides on a value of its state (a momentum, a count) reads it with
`read` rather than `Ops.observe`, which a device interpreter answers by a readback at every call,
while the eager runtime answers `read` of a state value it read from a parameter with the
parameter's host copy, which it keeps between steps.
-/
abbrev BufferEffect.Update (stateShapes : List Shape) (σ : Shape) : Type 1 :=
  ∀ {α : Type}, [Storage α] → [Context α] → {m : Type → Type} → [Monad m] → [Ops m α] →
    (liftIO : ∀ {β : Type}, IO β → m β) →
    (read : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Tensor α s)) →
    Pack (Ref (m := m) (α := α)) stateShapes → Ref (m := m) (α := α) σ →
      m (Pack (Ref (m := m) (α := α)) stateShapes)

/--
How a layer's training forward pass changes the layer's buffers in addition to computing its
output. The change is an effect of the eager runtime, outside the layer's differentiated program:

- `none`: the buffers do not change.
- `afterForward update`: after the forward pass, the program `update` maps the layer's state, read
  before any write, and the layer's input to the next state; only the entries at the layer's buffers
  (`StateRole.buffer`) are written. An evaluation forward pass runs no update.
- `inForward`: the forward runs nested layers with effects of their own, which issue their updates
  while it runs, as the branches of `nn.Layer.combineBranches` do.

`nn.Sequential.forwardState` issues an `afterForward` update through the interpreter's
`Ops.updateBuffers?` (`BufferEffect.observe`). The eager runtime implements that hook: it runs the
update with its own operators, on the session's device, on the state read at the parameters' current
values, inside a replayed step too, where its writes are settled or undone when the region closes
(`Session.endRegionWrites`), and the written values enter no gradient. The pure interpreter, the
typed graph builder and the IR recorder do not implement it: they interpret only the forward
computation, and their graphs and records contain no buffer update.
-/
inductive BufferEffect (stateShapes : List Shape) (σ : Shape) where
  /-- No buffer changes. -/
  | none
  /-- After the forward, the next state from the state and the input. -/
  | afterForward (update : BufferEffect.Update stateShapes σ)
  /-- The forward's nested layers issue their own updates. -/
  | inForward

namespace BufferEffect

/-- Whether a training forward may change buffers: every effect but `none`. -/
def updatesBuffers {ss : List Shape} {σ : Shape} : BufferEffect ss σ → Bool
  | .none => false
  | _ => true

/-- The effect with `f update` in place of an `afterForward` update, on a layer of input `τ`. -/
def mapUpdate {ss : List Shape} {σ τ : Shape} (f : Update ss σ → Update ss τ) :
    BufferEffect ss σ → BufferEffect ss τ
  | .none => .none
  | .afterForward update => .afterForward (f update)
  | .inForward => .inForward

/-- In a training forward, issue the update of an `afterForward` effect on the layer's state
references `ps`, whose roles are `roles`, and its input `x`, through the interpreter's
`Ops.updateBuffers?`, which runs the update with the interpreter's operators. Nothing in evaluation
mode, for another effect or under an interpreter without the hook. -/
def observe {ss : List Shape} {σ : Shape} (effect : BufferEffect ss σ) (roles : StateRoles ss)
    {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mode : Mode) (ps : Pack (Ref (m := m) (α := α)) ss) (x : Ref (m := m) (α := α) σ) :
    m Unit :=
  match mode, effect, Ops.updateBuffers? (m := m) (α := α) with
  | .train, .afterForward update, some issue =>
      issue roles ps x fun liftIO read => update (α := α) (m := m) liftIO read
  | _, _, _ => pure ()

/-- An evaluation forward issues no buffer update. -/
@[simp] theorem observe_eval {ss : List Shape} {σ : Shape} (effect : BufferEffect ss σ)
    (roles : StateRoles ss) {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (ps : Pack (Ref (m := m) (α := α)) ss)
    (x : Ref (m := m) (α := α) σ) :
    effect.observe roles .eval ps x = pure () :=
  rfl

end BufferEffect

/--
A shape-typed layer definition: its model state and an execution-polymorphic forward program.

`Layer σ τ` is the core building block used by `nn.Sequential`. It stores:
- its state (`StateSpec`): the shapes of parameters and persistent buffers, the initialization
  plan of that state, seeded schemes or `Float` tensors, and the role of each state tensor,
- a `forward` program that is polymorphic over the backend monad and scalar type.

PyTorch analogy: a small `nn.Module`, where:
- `stateShapes`/`init` describe parameters and persistent buffers,
- `forward` corresponds to `Module.forward`,
- `bufferEffect` corresponds to updating things like `running_mean`/`running_var` in BatchNorm.
-/
structure Layer (σ τ : Shape) extends StateSpec where
  /--
  How a training forward pass changes the layer's buffers, `none` by default. In `Mode.train`,
  `nn.Sequential.forwardState` issues an `afterForward` update through the interpreter's
  `Ops.updateBuffers?` hook, so a training-mode `nn.Module.forward` updates the module's buffers.
  -/
  bufferEffect : BufferEffect stateShapes σ := .none
  /--
  Forward pass as a typed TorchLean program.

  The program expects `(stateShapes ++ [σ])` inputs (model state, then the layer input) and
  produces an output of shape `τ`.
  -/
  forward :
    nn.Mode → ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (stateShapes ++ [σ]) τ

end nn

namespace nn
open TorchLean.Tensor
open Ops

namespace Layer

/--
Run the forward program of a `Layer` on its state references and an input reference, the module
call at the reference level.

PyTorch analogy: calling `layer(x)` where the layer's parameters are already allocated.
-/
def forwardRef {σ τ : Shape} (l : Layer σ τ) {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mode : nn.Mode)
    (ps : Pack (Ref (m := m) (α := α)) l.stateShapes)
    (x : Ref (m := m) (α := α) σ) : m (Ref (m := m) (α := α) τ) :=
  CurriedRef.uncurry (ss := l.stateShapes ++ [σ]) (Ref := Ref (m := m) (α := α))
    (l.forward mode (α := α) (m := m)) (Pack.append ps (.cons x .nil))

/-- The layer whose state has the shapes `shapes`, initialized to the tensors `init`, and whose
forward runs `body` on its state references and its input, the same in both modes, with no buffer
effect. A module written as a function on references, such as one that holds a free learned tensor
(learned latents, a layer scale) next to its input or combines several functionals, becomes a layer
this way. PyTorch analogue: an `nn.Module` with `nn.Parameter` fields and its own `forward`.

```lean
-- A learned per-feature scale `γ ⊙ x`, started at one.
def layerScale (width : Nat) : nn.Layer [width] [width] :=
  nn.Layer.ofForward "LayerScale" [[width]] (.cons (Tensor.full _ 1) .nil)
    fun ps x => nn.functional.mul ps.head x
```
-/
def ofForward {σ τ : Shape} (kind : String) (shapes : List Shape) (init : TensorPack Float shapes)
    (body : ∀ {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
      [Ops (m := m) (α := α)],
      Pack (Ref (m := m) (α := α)) shapes → Ref (m := m) (α := α) σ →
        m (Ref (m := m) (α := α) τ)) :
    Layer σ τ where
  kind := kind
  stateShapes := shapes
  init := .ofTensors init
  forward := fun _ {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := Ref (m := m) (α := α)) (ss := shapes ++ [σ])
      (β := m (Ref (m := m) (α := α) τ)) fun args =>
        let (ps, x) := Pack.unsnoc (F := Ref (m := m) (α := α)) (ss := shapes) (τ := σ) args
        body ps x

/-- `x` with its axis `dim` moved first and the other axes in their order: one `Op.permute`, the
reference form of `BatchNorm.toChannelFirst`. -/
def axisFirst {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {s : Shape}
    (x : Ref (m := m) (α := α) s) (dim : Fin s.rank) :
    m (Ref (m := m) (α := α) (s.extent dim :: s.eraseIdx dim)) :=
  Ops.apply (m := m) (α := α)
    (.permute (s := s) dim.cycleRange.symm _ (Shape.permute_cycleRange_symm s dim).symm) (x, ())

/-- The first axis of `y` moved back to axis `dim` of `s`, undoing `axisFirst`: one `Op.permute`,
the reference form of `BatchNorm.ofChannelFirst`. -/
def axisBack {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {s : Shape} (dim : Fin s.rank)
    (y : Ref (m := m) (α := α) (s.extent dim :: s.eraseIdx dim)) : m (Ref (m := m) (α := α) s) :=
  Ops.apply (m := m) (α := α)
    (.permute (s := s.extent dim :: s.eraseIdx dim)
      (s.unpermute dim.cycleRange.symm (Shape.permute_cycleRange_symm s dim).symm) s
      (s.permute_unpermute _ _).symm) (y, ())

end Layer

end nn
end TorchLean

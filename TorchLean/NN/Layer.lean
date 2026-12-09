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
- `unbiasedVariance` and `updateRunning` update batch normalization's running buffers
  from its batch statistics.

Sequential models (`TorchLean.nn.Sequential`) and their scalar objectives (`TorchLean.nn.Objective`)
are in `TorchLean.NN.Sequential`.

## PyTorch analogies

- `Layer` is like a small `nn.Module` definition whose parameters form a shape-indexed list and
  whose forward pass is a typed TorchLean program.
- `Mode` plays the role of `module.train()` and `module.eval()`: dropout and batch-normalization
  layers branch on it.
- `BufferEffect.afterForward` updates buffers, such as BatchNorm's running statistics, in a
  training forward.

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
How a layer's training forward pass changes the layer's buffers in addition to computing its
output. The change is a host-side effect of the eager runtime, outside the layer's program:

- `none`: the buffers do not change.
- `afterForward update`: after the forward pass, `update` maps the layer's state, read before any
  write, and the layer's input to the next state; only the entries at the layer's buffers
  (`StateRole.buffer`) are written. An evaluation forward pass runs no update.
- `inForward`: the forward runs nested layers with effects of their own, which issue their updates
  while it runs, as the branches of `nn.Layer.combineBranches` do.

`nn.Sequential.forwardState` issues an `afterForward` update through the interpreter's
`Ops.updateBuffers?` (`BufferEffect.observe`). The eager runtime implements that hook: an update
reads the state before writing it, none runs inside a replayed step (`Session.noteBufferUpdate`),
and the written values never enter the tape, so no gradient flows through them. The pure
interpreter, the typed graph builder and the IR recorder do not implement it: they interpret only
the forward computation, and their graphs and records contain no buffer update.
-/
inductive BufferEffect (stateShapes : List Shape) (σ : Shape) where
  /-- No buffer changes. -/
  | none
  /-- After the forward, the next state from the state and the input. -/
  | afterForward
      (update : ∀ {α : Type}, [Storage α] → [Context α] →
        TensorPack α stateShapes → Tensor α σ → IO (TensorPack α stateShapes))
  /-- The forward's nested layers issue their own updates. -/
  | inForward

namespace BufferEffect

/-- Whether a training forward may change buffers: every effect but `none`. -/
def updatesBuffers {ss : List Shape} {σ : Shape} : BufferEffect ss σ → Bool
  | .none => false
  | _ => true

/-- The effect with `f update` in place of an `afterForward` update, on a layer of input `τ`. -/
def mapUpdate {ss : List Shape} {σ τ : Shape}
    (f : (∀ {α : Type}, [Storage α] → [Context α] →
        TensorPack α ss → Tensor α σ → IO (TensorPack α ss)) →
      ∀ {α : Type}, [Storage α] → [Context α] →
        TensorPack α ss → Tensor α τ → IO (TensorPack α ss)) :
    BufferEffect ss σ → BufferEffect ss τ
  | .none => .none
  | .afterForward update => .afterForward (f update)
  | .inForward => .inForward

/-- In a training forward, issue the update of an `afterForward` effect on the layer's state
references `ps`, whose roles are `roles`, and its input `x`, through the interpreter's
`Ops.updateBuffers?`. Nothing in evaluation mode, for another effect or under an interpreter
without the hook. -/
def observe {ss : List Shape} {σ : Shape} (effect : BufferEffect ss σ) (roles : StateRoles ss)
    {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (mode : Mode) (ps : Pack (Ref (m := m) (α := α)) ss) (x : Ref (m := m) (α := α) σ) :
    m Unit :=
  match mode, effect, Ops.updateBuffers? (m := m) (α := α) with
  | .train, .afterForward update, some issue => issue roles ps x update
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

namespace BatchNorm

/--
Exponential moving average with momentum `momentum`, for running statistics of any shape:

`next = (1 - momentum) * running + momentum * batch`.

At momentum `0` it is `running` and at momentum `1` it is `batch`, with no arithmetic, so a NaN or
an infinity in the statistic of weight zero, which the formula multiplies by zero into a NaN, does
not reach the result, and a signed zero is kept.

PyTorch analogy: the update performed for `running_mean` / `running_var` in BatchNorm, which
evaluates the formula at every momentum.
-/
def updateRunning {α : Type} [Storage α] [Context α]
    {s : Shape}
    (running batch : Tensor α s) (momentum : Tensor α .scalar) : Tensor α s :=
  let mom := momentum.item
  if mom == 0 then running
  else if mom == 1 then batch
  else Tensor.scale running ((1 : α) - mom) + Tensor.scale batch mom

/--
Convert the biased variance used by BatchNorm's training forward pass into the unbiased estimate
stored in its running buffer. The factor `n / (n - 1)` is the exact ratio cast once into the
scalar. It is at most `2` and so finite, where a cast of the count `n` itself could overflow. With
fewer than two samples there is no unbiased estimate, and the biased value is returned unchanged,
with no division by zero.
-/
def unbiasedVariance {α : Type} [Storage α] [Mul α] [RatCast α]
    {s : Shape}
    (biased : Tensor α s) (sampleCount : Nat) : Tensor α s :=
  if sampleCount > 1 then
    Tensor.scale biased ((sampleCount / (sampleCount - 1 : Nat) : Rat) : α)
  else
    biased

end BatchNorm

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

end Layer

end nn
end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/


module

public import TorchLean.NN.Sequential.Literal
public import TorchLean.NN.Builder.Conv
public import TorchLean.NN.Builder.Attention -- shake: keep

/-!
# Reusable Neural-Network Blocks

Configuration records for MLP and convolution blocks (`MLP.Config`, `ConvBlock.Config`,
`ConvPoolBlock.Config`), each with a `validate` check, and three combinators over already-built
sequential models: `residual`, `addBranches` and `concatBranches`. The seeded constructors that
read the records, such as `nn.mlp` and `nn.convPoolBlock`, live in `TorchLean.NN.Builder`.
-/

@[expose] public section

namespace TorchLean
namespace nn

/--
Configuration of a multi-layer perceptron. `nn.mlp` turns it into a sequential stack in which each
hidden width contributes a linear layer, the activation and optional dropout, and a final linear
layer maps to the output width.

PyTorch analogue: a hand-written `nn.Sequential(Linear(...), ReLU(), ..., Linear(...))`.
-/
structure MLP.Config where
  /-- Hidden layer widths (each entry creates a `Linear -> Activation` stage). -/
  hiddenWidths : List Nat := []
  /-- Activation used after each hidden linear layer. -/
  activation : Activation.Kind := .relu
  /-- Optional dropout probability after each activation. -/
  dropout? : Option Float := none

namespace MLP.Config

/--
Check that the input, output and hidden widths are positive and that the dropout probability, if
set, is finite and in $[0, 1]$. `nn.mlp` runs this check before it draws any parameter seed.
-/
def validate (config : MLP.Config) (inputWidth outputWidth : Nat) : Except String Unit := do
  if inputWidth = 0 then
    throw "MLP: input width must be positive"
  if outputWidth = 0 then
    throw "MLP: output width must be positive"
  if config.hiddenWidths.any (· = 0) then
    throw "MLP: hidden widths must be positive"
  match config.dropout? with
  | none => pure ()
  | some probability =>
      unless functional.isInUnitInterval probability do
        throw s!"MLP: dropout probability must be finite and in [0, 1], got {probability}"

end MLP.Config

/-- Convolution followed by an activation and optional dropout. -/
structure ConvBlock.Config (d : Nat) where
  /-- Convolution configuration. -/
  convolution : Conv.Config d
  /-- Activation applied after convolution. -/
  activation : Activation.Kind := .relu
  /-- Optional dropout probability applied after activation. -/
  dropout? : Option Float := none

namespace ConvBlock.Config

/--
Check the convolution against `inChannels` and the spatial grid `input`, and check that the
dropout probability, if set, is finite and in $[0, 1]$.
-/
def validate {d : Nat} (config : ConvBlock.Config d)
    (inChannels : Nat) (input : Tensor Nat [d])
    (kind : String := "ConvBlock") : Except String Unit := do
  config.convolution.validate inChannels input (kind := kind)
  match config.dropout? with
  | none => pure ()
  | some probability =>
      unless functional.isInUnitInterval probability do
        throw s!"{kind}: dropout probability must be finite and in [0, 1], got {probability}"

end ConvBlock.Config

/-- Convolution blocks followed by pooling: the `leading` blocks, then `block`, then a pooling of
kind `poolKind` over `pooling`. A VGG stage is several `3 × 3` blocks before one max pooling. -/
structure ConvPoolBlock.Config (d : Nat) where
  /-- Convolution blocks applied before `block`, in order (PyTorch: the earlier modules of one
  stage's `nn.Sequential`). -/
  leading : List (ConvBlock.Config d) := []
  /-- The last convolution and activation stage before the pooling. -/
  block : ConvBlock.Config d
  /-- Pooling stage. -/
  pooling : Shape.Window d
  /-- Pooling reduction: `.max` (`nn.MaxPool2d`) or `.avg countIncludePad` (`nn.AvgPool2d` with
  `count_include_pad`). -/
  poolKind : Tensor.PoolOp := .max

namespace ConvPoolBlock.Config

/-- The spatial extents after the convolutions, before the pooling. -/
abbrev convSpatial {d : Nat} (config : ConvPoolBlock.Config d) (input : Tensor Nat [d]) :
    Tensor Nat [d] :=
  config.block.convolution.convOutputSpatial
    (config.leading.foldl (fun spatial block => block.convolution.convOutputSpatial spatial) input)

/-- The spatial extents of the block's output. -/
abbrev outputSpatial {d : Nat} (config : ConvPoolBlock.Config d) (input : Tensor Nat [d]) :
    Tensor Nat [d] :=
  config.pooling.poolOutputSpatial (config.convSpatial input)

/--
Validate each convolution stage with `ConvBlock.Config.validate` on the channels and grid it
receives, then the pooling kind and geometry on the grid the convolutions produce.
-/
def validate {d : Nat} (config : ConvPoolBlock.Config d)
    (inChannels : Nat) (input : Tensor Nat [d])
    (kind : String := "ConvPoolBlock") : Except String Unit := do
  let (channels, spatial) ← config.leading.foldlM (fun (channels, spatial) block => do
      block.validate channels spatial (kind := kind)
      pure (block.convolution.outChannels, block.convolution.convOutputSpatial spatial))
    (inChannels, input)
  config.block.validate channels spatial (kind := kind)
  match config.poolKind with
  | .max | .avg _ => pure ()
  | other =>
      throw s!"{kind}: pooling kind must be max or avg, got {repr other}"
  config.pooling.validatePool config.block.convolution.outChannels
    (config.convSpatial input) (kind := kind)

end ConvPoolBlock.Config

/-!
## Branching (skip connections)

A `Sequential` model is a linear chain, but a skip connection feeds one input to two computations.
`Layer.combineBranches` handles the shared state, and `addBranches`, `residual` and
`concatBranches` choose how the two outputs combine.
-/

/--
Run two sequential branches on the same input and combine their outputs, as one layer whose display
label is `kind`. The second branch may be the identity `Sequential.id σ`, which has no state.

Parameters and persistent buffers are stored as `state(f) ++ state(g)`. The combining operation is
polymorphic in the runtime, so eager execution and graph lowering share the same branch structure.
-/
def Layer.combineBranches {σ τ₁ τ₂ υ : Shape} (kind : String)
    (f : Sequential σ τ₁) (g : Sequential σ τ₂)
    (combine : ∀ {α : Type}, [TorchLean.Storage α] → [Context α] →
      ∀ {m : Type → Type}, [Monad m] →
        [Ops (m := m) (α := α)] →
        Ops.Ref (m := m) (α := α) τ₁ →
        Ops.Ref (m := m) (α := α) τ₂ →
        m (Ops.Ref (m := m) (α := α) υ)) : Layer σ υ :=
  let firstStateShapes := Sequential.stateShapes f
  let secondStateShapes := Sequential.stateShapes g
  { kind := kind
    bufferEffect :=
      if Sequential.isBufferUpdating f || Sequential.isBufferUpdating g then .inForward else .none
    stateShapes := firstStateShapes ++ secondStateShapes
    init := (Sequential.init f).append (Sequential.init g)
    roles := (Sequential.roles f).append (Sequential.roles g)
    validateConfig := do
      Sequential.validate f
      Sequential.validate g
    forward := fun mode {α} _ _ =>
      fun {m} _ _ =>
        CurriedRef.curry
          (Ref := fun sh => Ops.Ref (m := m) (α := α) sh)
          (ss := firstStateShapes ++ secondStateShapes ++ [σ])
          (β := m (Ops.Ref (m := m) (α := α) υ))
          (fun arguments => do
            let (state, input) :=
              TorchLean.Pack.unsnoc
                (F := fun sh => Ops.Ref (m := m) (α := α) sh)
                (ss := firstStateShapes ++ secondStateShapes) (τ := σ) arguments
            let (firstState, secondState) :=
              TorchLean.Pack.split
                (F := fun sh => Ops.Ref (m := m) (α := α) sh)
                (ss₁ := firstStateShapes) (ss₂ := secondStateShapes) state
            let firstOutput ←
              Sequential.forwardState f mode firstState input
            let secondOutput ←
              Sequential.forwardState g mode secondState input
            combine firstOutput secondOutput)
  }

/--
Sum of two models with the same input and output shapes: `addBranches f g` is the model
$x \mapsto f(x) + g(x)$, one layer labelled `kind`, and its parameter list holds the parameters of
`f` followed by those of `g`.

Example:
```lean
-- A ReLU branch plus a linear shortcut, both from `[32]` to `[8]`.
def model : nn.Builder (nn.Sequential [32] [8]) := do
  let wide ← nn.Sequential![nn.linear 32 8, nn.op .relu]
  let shortcut ← nn.linear 32 8
  pure (nn.addBranches wide shortcut)
```
-/
def addBranches {σ τ : Shape} (f g : Sequential σ τ) (kind : String := "AddBranches") :
    Sequential σ τ :=
  nn.Sequential.fromLayer <| Layer.combineBranches kind f g fun {α} _ _ {m} _ _ yF yG =>
    Ops.apply (m := m) (α := α) (.add (s := τ)) (yF, yG, ())

/--
The residual (skip) connection $x \mapsto \operatorname{inner}(x) + x$: `addBranches` of `inner`
and the identity, one layer labelled `Residual` with the state of `inner`. It is the shape that
appears in ResNet (He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016) and in
every Transformer sublayer since Vaswani et al., *Attention Is All You Need* (NeurIPS 2017).

Example:
```lean
def inner : nn.Builder (nn.Sequential [64] [64]) :=
  nn.Sequential![nn.linear 64 64, nn.op .relu]

def model : nn.Builder (nn.Sequential [64] [64]) := do
  pure (nn.residual (← inner))
```
-/
def residual {s : Shape} (inner : Sequential s s) : Sequential s s :=
  addBranches inner (.id s) (kind := "Residual")

/--
Run two branches on the same input and concatenate their outputs along the first axis after
`batchShape`, the channel axis of `batchShape ++ channels × spatial` features, by one `Op.cat` on
that axis. Callers name `batchShape`: `(batchShape := [])` for the first axis.

The outputs must agree on every other dimension, and the result type records the sum `n + m` of
their extents on that axis. Encoder-decoder models use this typed skip connection, and `mapLeading`
adds outer batch axes around it; DenseNet's blocks pass the batch axes as `batchShape`.

Example:
```lean
-- Concatenating `[4, 8]` and `[6, 8]` gives `[10, 8]`; elaboration checks the extent
-- `4 + 6 = 10` of the result type.
def model : nn.Builder (nn.Sequential [16] [10, 8]) := do
  let left ← nn.Sequential![nn.linear 16 (4 * 8),
    nn.op (.reshape (s := [4 * 8]) (t := [4, 8]) rfl)]
  let right ← nn.Sequential![nn.linear 16 (6 * 8),
    nn.op (.reshape (s := [6 * 8]) (t := [6, 8]) rfl)]
  pure (nn.concatBranches (batchShape := []) left right)
```
-/
def concatBranches {σ s : Shape} {n m : Nat} {batchShape : Shape}
    (f : Sequential σ (batchShape ++ Shape.dim n s))
    (g : Sequential σ (batchShape ++ Shape.dim m s)) :
    Sequential σ (batchShape ++ Shape.dim (n + m) s) :=
  nn.Sequential.fromLayer <|
    Layer.combineBranches "ConcatBranches" f g fun {α} _ _ {mRuntime} _ _ yF yG =>
      have set (k : Nat) :
          (batchShape ++ Shape.dim 0 s).set batchShape.length k = batchShape ++ Shape.dim k s := by
        simp [Shape.dim]
      set (n + m) ▸ Ops.apply (m := mRuntime) (α := α)
        (.cat (s := batchShape ++ Shape.dim 0 s)
          ⟨batchShape.length, by simp [Shape.dim, Shape.rank]⟩ [n, m])
        ((set n).symm ▸ yF, (set m).symm ▸ yG, ())

end nn

end TorchLean

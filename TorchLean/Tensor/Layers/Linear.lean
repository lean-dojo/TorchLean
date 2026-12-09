/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.AdjacentSwap
public import TorchLean.Tensor.Sequence
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.Contract

/-!
# Linear layer (spec layer)

A fully connected layer maps an input vector `x` to `y = W x + b`. `Linear.forward` is that map
on one sample and `Linear.backwardInput` its input gradient `Wᵀ g`. The layer on an input with any
leading shape is `batchForward`, with the gradients ∂L/∂W, ∂L/∂b and ∂L/∂x `batchBackwardWeight`,
`batchBackwardBias` and `batchBackwardInput`. At the empty leading shape these are the rules of one
sample: the forward value and the input gradient are `forward` and `backwardInput`, the weight
gradient is the outer product `g ⊗ x` and the bias gradient is `g`. At a leading shape of positive
rank the parameter gradients are sums over the leading indices, folded from zero in row-major order,
so an empty leading axis gives zero. The `linear` arm of the operator table
(`TorchLean/Tensor/Op/Table/Rule.lean`) takes its forward, backward and tangent rules from these
definitions at every leading shape.

The gradients of `W` and `b` have the shapes of `W` and `b`, so they form a `Linear` themselves,
which `Linear.Gradients` pairs with the gradient of the input (`Linear.backward`).

`Linear.map` and `Linear.mapM` convert every coefficient of a layer through one scalar function.

`SomeLinear` pairs a layer with its widths, for layers whose widths are read at run time
(checkpoints, graph payloads, bound queries). `Tensor.linear input weight bias` applies a layer
along the final axis of a tensor of any shape, with the bias optional.

On one input our `W x + b` is `torch.nn.functional.linear` (PyTorch 2.8 docs), `y = x Aᵀ + b`
with `A : (out_features, in_features)`. The sum is hand-written: output entry `i` adds
`W i k * x k` to zero in increasing `k`, and the bias comes after it
(`TorchLean.Tensor.getScalar_contract_matvec`). `Op.linear` runs `Linear.batchForward`
(`TorchLean.Op.rule?_linear_forward`).
-/

@[expose] public section


open TorchLean.Shape (size size_append)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α]
  [Add α] [Mul α] [Zero α]

/--
The parameters of a linear layer from `inDim` to `outDim` features: `weight` of shape
`[outDim, inDim]` and `bias` of shape `[outDim]`, the layout of PyTorch's `torch.nn.Linear` and
`torch.nn.functional.linear`.
-/
structure Linear (α : Type) [Storage α]
    (inDim outDim : Nat) where
  /-- Weight matrix with rows indexed by output features. -/
  weight : Tensor α [outDim, inDim]
  /-- Bias vector added to each output feature. -/
  bias : Tensor α [outDim]
deriving DecidableEq, Repr

/-- A linear layer paired with the input and output widths that index its type. -/
structure SomeLinear (α : Type) [Storage α] where
  /-- Number of input features. -/
  inDim : Nat
  /-- Number of output features. -/
  outDim : Nat
  /-- The layer, indexed by its stored widths. -/
  layer : Linear α inDim outDim

/-- The layer with `f` applied to every weight and bias entry. -/
def Linear.map {α β : Type} [Storage α] [Storage β] {inDim outDim : Nat} (f : α → β)
    (m : Linear α inDim outDim) : Linear β inDim outDim :=
  { weight := Tensor.map f m.weight, bias := Tensor.map f m.bias }

/-- The layer with the effectful `f` run on every weight entry and then every bias entry
(`Tensor.mapM`), so in `Option` it is `none` as soon as one entry is. -/
def Linear.mapM {m : Type → Type} [Monad m] {α β : Type} [Storage α] [Storage β]
    {inDim outDim : Nat} (f : α → m β) (layer : Linear α inDim outDim) :
    m (Linear β inDim outDim) := do
  pure { weight := ← Tensor.mapM f layer.weight, bias := ← Tensor.mapM f layer.bias }

/--
The affine map of one sample: `y = W x + b`, the forward value of `batchForward` at the empty
leading shape.

PyTorch analogue: `torch.nn.functional.linear`.
-/
def Linear.forward {inDim outDim : Nat}
  (m : Linear α inDim outDim)
  (input : Tensor α [inDim]) :
  Tensor α [outDim] :=
  Tensor.contract m.weight input _ _ [outDim] .matvec + m.bias

/--
Input gradient of `y = W x + b` on one sample: `∂L/∂x = Wᵀ (∂L/∂y)`, computed as the vector-matrix
product of `∂L/∂y` with `W`, so the transpose is never formed.
-/
def Linear.backwardInput {inDim outDim : Nat}
  (weight : Tensor α [outDim, inDim])
  (gradOutput : Tensor α [outDim]) :
  Tensor α [inDim] :=
  Tensor.contract gradOutput weight _ _ [inDim] .vecmat

/--
Everything a linear backward pass produces: the two parameter gradients, as a `Linear` of the
same widths, and the gradient that travels on into the layer's input.

PyTorch analogue: `layer.weight.grad` and `layer.bias.grad` for `torch.nn.Linear`, with the
gradient of the input.
-/
structure Linear.Gradients (α : Type) [Storage α] (leading : Shape) (inDim outDim : Nat) where
  /-- Gradients of the weight matrix `W` and the bias vector `b`. -/
  parameters : Linear α inDim outDim
  /-- Gradient with respect to the layer input, at every index of the leading shape. -/
  input : Tensor α (leading ++ [inDim])
deriving Repr

/--
The affine map `W x + b` applied independently at every index of the leading shape `leading`.

PyTorch analogue: `torch.nn.functional.linear` on an input with leading axes.
-/
def Linear.batchForward (leading : Shape) {inDim outDim : Nat}
  (m : Linear α inDim outDim)
  (input : Tensor α (leading ++ [inDim])) :
  Tensor α (leading ++ [outDim]) :=
  Tensor.mapLeading leading (forward m) input

/--
The weight gradient of `batchForward`. At the empty leading shape it is the outer product
`∂L/∂W = (∂L/∂y) ⊗ x` of the output cotangent and the input. At a leading shape of positive rank it
is the sum over the leading indices of those outer products, `(gradOutputᵀ) · input` with the
leading axes flattened: each entry is one left fold from zero in row-major order of the leading
indices, so an empty leading axis gives zero.
-/
def Linear.batchBackwardWeight {inDim outDim : Nat} :
    (leading : Shape) → Tensor α (leading ++ [inDim]) → Tensor α (leading ++ [outDim]) →
      Tensor α [outDim, inDim]
  | .scalar, input, gradOutput =>
    Tensor.zipWith (· * ·)
      (Tensor.broadcast (s := [outDim]) gradOutput _ _ (Shape.broadcastDims_head _ _))
      (Tensor.broadcast (s := [inDim]) input _ _ (Shape.broadcastDims_second _ _))
  | .dim n rest, input, gradOutput =>
    let inputFlat : Tensor α [Shape.size (.dim n rest), inDim] :=
      Tensor.reshape input _ (by simp [Shape.size_append, Nat.mul_assoc])
    let gradOutputFlat : Tensor α [Shape.size (.dim n rest), outDim] :=
      Tensor.reshape gradOutput _ (by simp [Shape.size_append, Nat.mul_assoc])
    Tensor.matmul (Tensor.permute gradOutputFlat
      (Shape.adjacentSwap [Shape.size (.dim n rest), outDim] 0)
        [outDim, Shape.size (.dim n rest)]) inputFlat

/--
The bias gradient of `batchForward`. At the empty leading shape it is the output cotangent itself.
At a leading shape of positive rank it is the sum of the output cotangent over the leading indices,
folded from zero in row-major order, so an empty leading axis gives zero.
-/
def Linear.batchBackwardBias {outDim : Nat} :
    (leading : Shape) → Tensor α (leading ++ [outDim]) → Tensor α [outDim]
  | .scalar, gradOutput => gradOutput
  | .dim n rest, gradOutput =>
    let gradOutputFlat : Tensor α [Shape.size (.dim n rest), outDim] :=
      Tensor.reshape gradOutput _ (by simp [Shape.size_append, Nat.mul_assoc])
    Tensor.castShape (Tensor.reduce .sum gradOutputFlat [⟨0, by simp⟩] false)
      (Shape.reduce_singleton _ _)

/--
The input gradient of `batchForward`: `Wᵀ g` at every index of the leading shape.
-/
def Linear.batchBackwardInput (leading : Shape) {inDim outDim : Nat}
  (weight : Tensor α [outDim, inDim])
  (gradOutput : Tensor α (leading ++ [outDim])) :
  Tensor α (leading ++ [inDim]) :=
  Tensor.mapLeading leading (backwardInput weight) gradOutput

/--
The backward pass of a linear layer at the leading shape `leading`: from the parameters, the input
`x` and the output gradient `∂L/∂y` it returns ∂L/∂W, ∂L/∂b and ∂L/∂x. At the empty leading shape
the bias gradient is `∂L/∂y` itself.
-/
def Linear.backward (leading : Shape) {inDim outDim : Nat}
  (layer : Linear α inDim outDim)
  (input : Tensor α (leading ++ [inDim]))
  (gradOutput : Tensor α (leading ++ [outDim])) :
  Gradients α leading inDim outDim :=
  { parameters :=
      { weight := batchBackwardWeight leading input gradOutput,
        bias := batchBackwardBias leading gradOutput },
    input := batchBackwardInput leading layer.weight gradOutput }

end TorchLean

namespace TorchLean.Tensor

/--
Apply `output = input * weightᵀ + bias` along the final axis.

Every leading axis is preserved: the `EndsWith` instance reads the leading axes off the input
shape, and the result is `Linear.batchForward` over them. The weight layout is
`[outputWidth, inputWidth]`, matching PyTorch's `linear` convention, and Lean infers `inputWidth`
from the input tensor type. Without a `bias` the bias is zero: in a binary format that gives
`input * weightᵀ` itself, whose entries, sums folded from `+0`, are never `-0`.

Example:
```lean
-- The weight maps width 3 to width 2, so a `[4, 3]` batch of rows comes back as `[4, 2]`.
def weight : Tensor Float [2, 3] := [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

def bias : Tensor Float [2] := [0.5, -0.5]

def project (rows : Tensor Float [4, 3]) : Tensor Float [4, 2] :=
  Tensor.linear rows weight (some bias)
```
-/
def linear {α : Type} [TorchLean.Storage α] [Add α] [Mul α] [Zero α]
    {shape : Shape} {inputWidth outputWidth : Nat}
    [endsWith : Shape.EndsWith inputWidth shape]
    (input : Tensor α shape)
    (weight : Tensor α [outputWidth, inputWidth])
    (bias : Option (Tensor α [outputWidth]) := none) :
    Tensor α (shape.replaceLast outputWidth) :=
  Tensor.castShape
    (Linear.batchForward endsWith.witness.leadingShape
      { weight := weight, bias := bias.getD (Tensor.zeros [outputWidth]) }
      (Tensor.castShape input endsWith.witness.leadingShape_append.symm))
    (endsWith.witness.leadingShape_append_replaceLast outputWidth)

end TorchLean.Tensor

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Activation

/-!
# MLP (spec wiring example)

A 2-layer MLP, `Linear → ReLU → Linear`, composed from the spec layers `Linear.forward` and
`Tensor.relu`, and its input `VJPOp`, composed from `VJPOp.linear` and `VJPOp.relu`.
`MLP.forwardState_sequential` (`TorchLean.NN.Models.MLP.Sequential`) proves that the same chain as
an `nn.Sequential`, `MLP.sequential`, evaluates to `MLP.forward`. Over `ℝ`, `Vec.mlp_vectorToVec`
identifies `Vec.mlp`, the map of the derivative theorems in `TorchLean.NN.FDeriv.MLP`, with
`MLP.forward`, and `MLP.vjpOp_eq_adjointOp` identifies `MLP.vjpOp` with the certified
`Tape.AdjointOp.mlp`, so `MLP.vjpOp_backward_eq_fderiv` makes its backward the adjoint of the
derivative. Parameter gradients come from the autograd tape. On the torch side, the test
`TorchLeanTest.Interop.PyTorchRoundtrip.run` compares a 2 → 3 → 1 model of this layout, built with
`nn.linear`, with PyTorch in float64 at the input `[0.5, 0.8]`.

## Implementation status

No `nn.models` builder exists for this model. In the API it is a composition of `nn.linear` and
`nn.op .relu`, or `nn.mlp inDim outDim { hiddenWidths := [hidDim] }`, whose default activation is
ReLU. `MLP.sequential` is the chain with fixed weight seeds and any activation kind; the
`Autoencoder` record and the model of the sequential tutorial
(`TorchLeanExamples/DeepDives/Sequential/MLP.lean`) are its instances.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

/-- A 2-layer MLP on one input vector: `Linear(inDim → hidDim)`, then `ReLU`, then
`Linear(hidDim → outDim)`, as PyTorch's `nn.Sequential(nn.Linear, nn.ReLU, nn.Linear)`. -/
def MLP.forward
  {α : Type} [Storage α] [Context α]
  {inDim hidDim outDim : Nat}
  (l1 : Linear α inDim hidDim)
  (l2 : Linear α hidDim outDim)
  (x : Tensor α [inDim]) :
  Tensor α [outDim] :=
  let z1 := Linear.forward (α:=α) l1 x
  let a1 := Tensor.relu z1
  Linear.forward (α:=α) l2 a1

/-- `VJPOp` for the same 2-layer MLP, `VJPOp.linear l1`, `VJPOp.relu` and `VJPOp.linear l2`
composed with `VJPOp.compose`.

A `VJPOp` pairs a forward definition with a reverse-mode definition, which suits symbolic
gradient checks. The backward pass returns the input gradient only, so the weights and biases act
as constants. `TorchLeanExamples.DeepDives.Sequential.MLP.vjpOp_backward` unfolds it to the chain
rule `W1ᵀ (ReLU'(z₁) ⊙ W2ᵀ g)`.
-/
def MLP.vjpOp
  {α : Type} [Storage α] [Context α]
  {inDim hidDim outDim : Nat}
  (l1 : Linear α inDim hidDim)
  (l2 : Linear α hidDim outDim) :
  VJPOp α ([inDim]) ([outDim]) :=
  VJPOp.compose (VJPOp.linear l1) (VJPOp.compose VJPOp.relu (VJPOp.linear l2))

end TorchLean

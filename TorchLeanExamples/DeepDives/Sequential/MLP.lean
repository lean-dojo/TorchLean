/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.MLP.Sequential
public import TorchLean.Tensor.Context.Rational

/-!
# Closed MLP Model Facts

Facts about the library's two-layer chain `MLP.sequential` with ReLU, the model of the tutorial.
Its pure forward semantics, for every activation kind, is `MLP.forwardState_sequential`.
`initState_mlp` states its initial parameters, and `vjpOp_backward` proves that the input gradient
that `vjpOp` assembles from the operator VJPs is the chain-rule expression
`W1ᵀ (ReLU'(z₁) ⊙ W2ᵀ g)`, evaluated in the arithmetic of the scalar type.
-/

@[expose] public section

namespace TorchLeanExamples.DeepDives.Sequential.MLP
open TorchLean
open TorchLean.MLP
open TorchLean.nn

/-- The initial parameters of `MLP.sequential` at ReLU are the two linear layers' initial states,
weight seeds 0 and 1, in parameter order. -/
theorem initState_mlp (inDim hidDim outDim : Nat) :
    nn.Sequential.initState (MLP.sequential inDim hidDim outDim) =
      Pack.append (ss₁ := [[hidDim, inDim], [hidDim]])
        (ss₂ := [[outDim, hidDim], [outDim]])
        (Layer.linear inDim hidDim (weightSeed := 0)).initState
        (Layer.linear hidDim outDim (weightSeed := 1)).initState := rfl

/-- At every scalar type, the backward pass that `vjpOp` assembles from the operator VJPs computes
the chain-rule expression in that type's arithmetic: `g` is multiplied by the transpose of the
second layer's weight, masked by the ReLU derivative at the pre-activation `z₁ = W1 x + b1`, and
multiplied by the transpose of the first layer's weight. -/
theorem vjpOp_backward {α : Type} [Storage α] [Context α] {inDim hidDim outDim : Nat}
    (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim)
    (x : Tensor α [inDim]) (g : Tensor α [outDim]) :
    (vjpOp l1 l2).backward x g =
      Linear.backwardInput l1.weight
        (Tensor.map Activation.reluDeriv (Linear.forward l1 x) *
          Linear.backwardInput l2.weight g) := by
  rfl

end TorchLeanExamples.DeepDives.Sequential.MLP

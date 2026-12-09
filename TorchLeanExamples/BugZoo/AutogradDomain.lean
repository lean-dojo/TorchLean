/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Operations
public import TorchLean.Tensor.Layers.Dropout
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Loss
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Layers.Softmax

/-!
# BugZoo: autograd domains before masks

PyTorch's autograd notes document the following pitfall. If a program computes $x/0$ and masks
the bad value afterward, the forward loss can look masked while the backward graph contains the
undefined division, and the documented example gives a `nan` gradient for the masked-out entry:

https://docs.pytorch.org/docs/main/notes/autograd.html#division-by-zero-in-autograd

TorchLean makes the safe-domain choice a graph-level contract, a spec node of its own: use
`Op.safeDiv` in the recorded computation, then mask or weight the resulting tensor. Downstream
proofs and importers then see the protected division in the graph.

Here `Op.safeDiv` divides by `denominator + epsilon` and does not clamp the denominator away from
zero, so a denominator equal to `-epsilon` makes that sum zero. The theorem unfolds the formula
and nothing more: finite forward values and correct gradients for arbitrary inputs or scalar
instances need domain and backend-conformance evidence.
-/

@[expose] public section

namespace TorchLeanExamples.BugZoo.AutogradDomain
open TorchLean

open TorchLean.Tensor

/--
Divide by the epsilon-shifted denominator, `Tensor.div` at `eps := some Algebraic.defaultEpsilon`,
then apply the numeric contribution mask. Meaningful values need `denominator + epsilon` to be
nonzero.
-/
def maskAfterSafeDiv {s : Shape}
    {α : Type} [Storage α] [Context α]
    (mask numerator denominator : Tensor α s) : Tensor α s :=
  mask * Tensor.div numerator denominator (some Algebraic.defaultEpsilon)

/--
Raw division followed by a numeric mask. A zero mask does not remove an undefined division.
-/
def maskAfterDiv {s : Shape}
    {α : Type} [Storage α] [Context α]
    (mask numerator denominator : Tensor α s) : Tensor α s :=
  mask * (numerator / denominator)

/--
`maskAfterSafeDiv` unfolds to the mask times `a / (b + Algebraic.defaultEpsilon)` coordinatewise, so
the shifted denominator is visible in the spec before masking.
-/
theorem maskAfterSafeDiv_eq {s : Shape}
    {α : Type} [Storage α] [Context α]
    (mask numerator denominator : Tensor α s) :
    maskAfterSafeDiv mask numerator denominator =
      mask *
        (Tensor.zipWith (fun a b => a / (b + Algebraic.defaultEpsilon))
          numerator denominator) := by
  rfl

end TorchLeanExamples.BugZoo.AutogradDomain

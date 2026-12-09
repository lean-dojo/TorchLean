/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Sequential.Composition
public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Recurrent

/-!
# A linear classifier on any feature model

`classifierHead batchShape featureShape o` flattens the axes `featureShape` after any leading shape
`batchShape` and applies one `Layer.linear` with `o` outputs at that leading shape, and
`classifier features o` is the output of an arbitrary `nn.Sequential` feature model followed by
the head at `batchShape = []`. For every scalar with `Storage` and `Context`,
`forwardState_classifierHead` proves that under the pure interpreter the head is
`TorchLean.Linear.batchForward` of its weight and bias on the flattened input, in both modes, and
`forwardState_classifier` that the classifier is `TorchLean.Linear.forward` of the head on the
flattened feature output, with the features' state followed by the head's weight and bias.
`nn.classifierHead` draws the head's seeds and checks that the sizes are positive.

`TorchLeanTest/Models/Classifier.lean` evaluates both sides of the theorem in `Float`, checks the
logits and the tape's gradients of the cross-entropy against PyTorch and trains a classifier with
the trainer; `TorchLeanTest/CUDA/Classifier.lean` repeats the training on CUDA.
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean.nn.Sequential

/-- Flatten the axes `featureShape` after `batchShape` and apply `Layer.linear` with `classCount`
outputs at the leading shape `batchShape`. PyTorch analogue:
`torch.nn.Flatten(start_dim=len(batchShape))` followed by
`torch.nn.Linear(featureShape.size, classCount)`. -/
def classifierHead (batchShape featureShape : Shape) (classCount : Nat)
    (config : nn.Linear.Config := {}) (weightSeed biasSeed : Nat := 0) :
    nn.Sequential (batchShape ++ featureShape) (batchShape ++ [classCount]) :=
  fromLayer (Layer.op (.reshape
      (Shape.size_append_eq_size_append_singleton batchShape featureShape))) >>>
    fromLayer (Layer.linear featureShape.size classCount batchShape config weightSeed biasSeed)

/-- A linear classifier with `outputSize` outputs on the flattened output of `features`. -/
def classifier {σ φ : Shape} (features : nn.Sequential σ φ) (outputSize : Nat)
    (weightSeed : Nat := 0) : nn.Sequential σ [outputSize] :=
  features >>> classifierHead [] φ outputSize (weightSeed := weightSeed)

/-- For every scalar with `Storage` and `Context`, every shape, configuration and seeds and in both
modes, the head under the pure interpreter is `Linear.batchForward` of its weight and bias on the
input flattened after `batchShape`. -/
theorem forwardState_classifierHead {α : Type} [Storage α] [Context α]
    {batchShape featureShape : Shape} {classCount : Nat} {config : nn.Linear.Config}
    {weightSeed biasSeed : Nat} (mode : nn.Mode)
    (head : Linear α featureShape.size classCount) (x : Tensor α (batchShape ++ featureShape)) :
    (classifierHead batchShape featureShape classCount config weightSeed biasSeed).forwardState
        (m := Id) mode (.cons head.weight (.cons head.bias .nil)) x =
      Linear.batchForward batchShape head (Tensor.reshape x _
        (Shape.size_append_eq_size_append_singleton batchShape featureShape)) := by
  cases mode <;> cases batchShape <;> rfl

/-- For every scalar with `Storage` and `Context`, the classifier in evaluation mode under the pure
interpreter is `Linear.forward` of the head on the flattened output of `features`, when its state
lists the features' state and then the head's weight and bias. -/
theorem forwardState_classifier {α : Type} [Storage α] [Context α]
    {σ φ : Shape} {outputSize : Nat}
    (weightSeed : Nat) (features : nn.Sequential σ φ)
    (state : TensorPack α (nn.Sequential.stateShapes features))
    (head : Linear α φ.size outputSize) (x : Tensor α σ) :
    (classifier features outputSize weightSeed).forwardState (m := Id) .eval
        ((nn.Sequential.stateShapes_comp features _).symm ▸
          state.append (ss₂ := [[outputSize, φ.size], [outputSize]])
            (.cons head.weight (.cons head.bias .nil))) x =
      Linear.forward head (Tensor.reshape (features.forwardState (m := Id) .eval state x) [_]
        (Shape.size_vector _).symm) :=
  (nn.Sequential.forwardState_comp (m := Id) features
    (classifierHead [] φ outputSize (weightSeed := weightSeed))
    .eval state (.cons head.weight (.cons head.bias .nil)) x).trans
    (forwardState_classifierHead .eval head _)

end TorchLean.nn.Sequential

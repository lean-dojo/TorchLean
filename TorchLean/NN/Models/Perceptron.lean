/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Loss

/-!
# Perceptron

Rosenblatt's perceptron is a linear threshold unit: the score `z = w · x + b` of one `nn.linear`
layer, and the prediction `sign z` for labels `y ∈ {-1, 1}`. `nn.perceptron` is that layer, and
the perceptron criterion `max(0, -y z)` (Bishop, eq. 4.54) is the hinge loss at margin zero,
`Loss.hinge z y (margin := 0)`. Its gradient comes from the autograd tape: `-y x` on a
misclassified sample and zero on a correctly classified one, so SGD with batch size one and
learning rate one on this criterion is Rosenblatt's update rule `w ← w + y x`.

A sample exactly on the boundary (`z = 0`) has zero loss and, with `relu`'s derivative zero at
zero, zero gradient, so a perceptron must not start from all-zero weights; `nn.linear`'s default
Xavier initialization does not.

References:

- F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization
  in the brain", Psychological Review 65(6), 386-408 (1958). https://doi.org/10.1037/h0042519
- C. M. Bishop, "Pattern Recognition and Machine Learning", Springer (2006), Section 4.1.7.
- scikit-learn 1.9, `sklearn.linear_model.Perceptron`, which minimizes the same criterion by SGD.
-/

@[expose] public section

namespace TorchLean

namespace nn

/-- The perceptron on `inputWidth` features over any `batchShape`: the score `w · x + b` of
`nn.linear inputWidth 1`. Train it with `Loss.hinge (margin := 0)` on labels `-1` and `1`, and
predict `sign z`. PyTorch analogue: `torch.nn.Linear(inputWidth, 1)` trained with
`torch.relu(-y * z).mean()`. -/
def perceptron (inputWidth : Nat) (batchShape : Shape := []) (config : Linear.Config := {}) :
    Builder (Sequential (batchShape ++ [inputWidth]) (batchShape ++ [1])) :=
  linear inputWidth 1 (batchShape := batchShape) (config := config)

end nn

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.LinearRegression

/-!
# Logistic regression (spec model)

A small, deterministic logistic regression baseline.

Model (binary classification):

- logits: `z = X w + b`
- probabilities: `p = σ(z)` where `σ` is the logistic sigmoid

PyTorch analogue:

- parameters correspond to `nn.Linear(p, 1)` (weights + bias),
- probabilities correspond to `torch.sigmoid(logits)`,
- training is a plain gradient-descent loop (similar to `torch.optim.SGD`), written for clarity
  and auditability over speed.

The training objective, the negative log-likelihood of Bishop's Section 4.3.2 summed over the
observations, is `torch.nn.BCEWithLogitsLoss` with `reduction="sum"` on the logits, whose default
`"mean"` divides it by `n`. It is written once, in `LogisticRegression.objective`, with registered
operators: `Loss.binaryCrossEntropyWithLogits` on the logits of `LinearRegression.predictions`. Its
gradient comes from the tape (`autograd.Program.grad`'s typed graph, or an eager session on the CPU
or CUDA), and its value from the pure interpreter `Ops Id α`. No backward pass is written by hand.

Numerical note:
`Loss.binaryCrossEntropyWithLogits` is the operator `Op.binaryCrossEntropyWithLogits`,
`y * softplus(-z) + (1 - y) * softplus(z)` with a term of zero weight dropped, so a correct infinite
logit costs `0`, not `0 · ∞ = NaN`. Its derivative in a logit is `(1 - y) σ(z) - y σ(-z)`: `-σ(-z)`
for target `1` and `σ(z)` for target `0`. Neither subtracts the label from a
probability, so the small tail `σ(-z)` of a confidently correct logit survives where
`σ(z) - 1` would round to zero, as it does in PyTorch's `BCEWithLogitsLoss`. A batch whose positive
and negative rows nearly cancel sums residuals near `±1/2`, so its gradient carries an absolute
rounding error of about `2⁻⁵³` per row, as PyTorch's does.

References:

- Bishop (2006), "Pattern Recognition and Machine Learning", Springer, Section 4.3.2 (Logistic
  regression). https://doi.org/10.1007/978-0-387-45528-0
- `torch.nn.BCEWithLogitsLoss` (PyTorch 2.8 docs).
  https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html

## Implementation status

No API builder implements this model, and no theorem is proved about it.
`TorchLeanTest/Models/LogisticRegression.lean` checks the values and the tape gradients against
PyTorch and central differences, and `fit` against scikit-learn's maximum-likelihood fit, and
`TorchLeanTest/CUDA/LogisticRegression.lean` runs the training on CUDA.
-/

@[expose] public section


namespace TorchLean

variable {α : Type} [Storage α] [Context α]

open TorchLean.Tensor

/-- The parameters of logistic regression, a weight vector `w` and a bias `b`: the affine pack
`LinearRegression α p`, whose `forward` gives the logits. The name is the type of a logistic model
so that dot notation on it reaches this namespace: `model.loss X y` is the cross-entropy
`LogisticRegression.loss`, where on a `LinearRegression α p` it is the mean squared error. -/
abbrev LogisticRegression (p : ℕ) (α : Type) [Storage α] := LinearRegression α p

namespace LogisticRegression

section Objective

open Ops

variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The negative log-likelihood `Σ_i softplus(z_i) - y_i z_i` of the logits `z = X w + b`, as
`Loss.binaryCrossEntropyWithLogits` with `reduction = .sum`. For labels `y ∈ {0,1}` it is the summed
`BCEWithLogitsLoss`; other targets in `[0,1]` give the soft-label cross-entropy. -/
def objective {batch p : Nat}
    (weight : Ref (m := m) (α := α) [p]) (bias : Ref (m := m) (α := α) .scalar)
    (input : Ref (m := m) (α := α) [batch, p]) (target : Ref (m := m) (α := α) [batch]) :
    m (Ref (m := m) (α := α) .scalar) := do
  Loss.binaryCrossEntropyWithLogits (m := m) (α := α)
    (← LinearRegression.predictions (m := m) (α := α) weight bias input) target .sum

end Objective

/-- The shapes of the inputs `[input, target]` of `objectiveProgram`. -/
abbrev inputShapes (batch p : Nat) : List Shape := [[batch, p], [batch]]

/-- `objective` as a program over the weight and the bias followed by the input and the target,
the argument order of `autograd.Program.grad`. -/
def objectiveProgram (batch p : Nat) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (LinearRegression.parameterShapes p ++ inputShapes batch p) .scalar :=
  fun {β} _ _ {m} _ _ => fun weight bias input target =>
    objective (α := β) (m := m) weight bias input target

/-- The value of `objective` at `model`, in the pure interpreter. -/
def loss {batch p : ℕ} (model : LogisticRegression p α) (X : Tensor α [batch, p])
    (y : Tensor α [batch]) : Tensor α .scalar :=
  Id.run (objective (m := Id) (α := α) model.weight (Tensor.scalar model.bias) X y)

/-- The value of `objective` and its gradient with respect to the weight and the bias,
`LinearRegression.gradient` of `objectiveProgram`. -/
def objectiveGrad {batch p : ℕ} (model : LogisticRegression p α) (X : Tensor α [batch, p])
    (y : Tensor α [batch]) : IO (Tensor α .scalar × LogisticRegression p α) :=
  LinearRegression.gradient (objectiveProgram batch p) model (.cons X (.cons y .nil))

/-- One step of gradient descent on `objective`: returns the objective at `model` and the model
after `θ ← θ - lr * ∇θ`. -/
def trainStep {batch p : ℕ} (model : LogisticRegression p α) (X : Tensor α [batch, p])
    (y : Tensor α [batch]) (lr : α) : IO (Tensor α .scalar × LogisticRegression p α) := do
  let (value, gradient) ← objectiveGrad model X y
  pure (value, LinearRegression.descend model gradient lr)

end LogisticRegression

/-- A training label outside the binary encoding expected by logistic regression. -/
inductive LogisticRegression.FitError where
  /-- The zero-based row whose label is neither `0` nor `1`. -/
  | invalidLabel (row : Nat)
  deriving Repr, BEq

/-- Fit binary logistic regression by `iterations` full-batch `trainStep`s with rate `lr` from zero
parameters, after checking the label encoding.

Each target must equal `0` or `1` under the scalar context's equality, so signed SVM labels and
soft targets give `invalidLabel` with the first offending row. Callers studying other target
conventions can call `trainStep`, which accepts any targets.

The objective is a sum over observations, so duplicating the dataset doubles the gradient.
An empty dataset has zero gradient and returns the zero initial parameters.
-/
def LogisticRegression.fit {n p : ℕ} (X : Tensor α [n, p]) (y : Tensor α [n])
    (lr : α) (iterations : Nat) :
    IO (Except LogisticRegression.FitError (LogisticRegression p α)) := do
  for i in List.finRange n do
    let label := Tensor.getScalar y i
    unless label == (0 : α) || label == (1 : α) do
      return .error (.invalidLabel i.val)
  let mut model : LogisticRegression p α := { weight := Tensor.full [p] 0, bias := 0 }
  for _ in [0:iterations] do
    model := (← LogisticRegression.trainStep model X y lr).2
  return .ok model

/-- Probability `σ(x w + b)` of label `1` for each observation `x` of `X : batchShape ++ [p]`, at
the batch shape: `batchShape := []` gives one observation's probability as a scalar tensor and
`[n]` the probabilities of `n` rows.

The logits are `LinearRegression.forward` of `X`, so an observation gets the same arithmetic and
rounding order whatever batch it belongs to. Only the feature count `p` must match the fitted
weights, and an empty batch gives an empty tensor.
-/
def LogisticRegression.predictProba {p : ℕ} {batchShape : Shape} (model : LogisticRegression p α)
  (X : Tensor α (batchShape ++ [p])) : Tensor α batchShape :=
  Tensor.sigmoid (LinearRegression.forward model X)

/-- Predict binary labels at the batch shape of `X`, using `0.5` as the default probability
threshold.

A probability strictly above the threshold gives label `1`, and every other value gives `0`,
including a probability equal to the threshold or NaN. The batch may have any shape, whatever the
size of the training batch.
-/
def LogisticRegression.predict {p : ℕ} {batchShape : Shape} (model : LogisticRegression p α)
  (X : Tensor α (batchShape ++ [p])) (threshold : α := (1 : α) / (2 : α)) :
  Tensor α batchShape :=
  let probabilities := LogisticRegression.predictProba model X
  Tensor.map (fun prob => if prob > threshold then (1 : α) else (0 : α)) probabilities

end TorchLean

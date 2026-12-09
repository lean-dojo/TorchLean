/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Loss
public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Sequence
public import TorchLean.Tensor.Reduce
public import TorchLean.NN.Ops.Pure

/-!
# Linear regression (spec model)

Linear regression with one output, a dot product plus bias:

`y = wᵀ x + b`

The corresponding PyTorch operations are:

- `torch.nn.Linear(in_features, out_features=1)` for the forward pass,
- `torch.nn.functional.mse_loss(..., reduction="mean")` for the MSE objective,
- an SGD-style parameter update step (as in `torch.optim.SGD`) for training.

Besides the model with its training step and R², there are a polynomial feature expansion and
ridge, lasso and elastic-net objectives, whose penalties leave the bias out. The closed-form
normal-equations solution is not included.

The training objective, the mean squared error plus `l1 * ||w||_1 + l2 * ||w||_2^2`, is written
once, in `LinearRegression.objective`, with registered operators. Its gradient comes from the tape
(`autograd.Program.grad`'s typed graph, or an eager session on the CPU or CUDA), and its value from
the pure interpreter `Ops Id α`, which `loss` evaluates.
No backward pass is written by hand.

In PyTorch 2.8 terms, `trainStep` is one step of `torch.optim.SGD` at its defaults (`momentum=0`,
`weight_decay=0`) on that mean MSE. On one row with prediction 3 and target 1, the bias drops by
`4 * lr`. `proximalStep` is the proximal-gradient (ISTA) step that fits the L1 penalty.

## Implementation status

No API builder implements this model as a unit: `nn.linear` builds the layer alone, without this
loss and training step. No theorem relates the model to runtime code.
`TorchLeanTest/Models/LinearRegression.lean` checks the values against NumPy and scikit-learn, the
tape gradients against central differences and PyTorch, and the training steps against
scikit-learn's fits, and `TorchLeanTest/CUDA/LinearRegression.lean` runs the training on CUDA.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- The parameters of an affine map to a scalar, `x ↦ wᵀ x + b`: a weight per input feature and a
bias. It is the one parameter pack of the single-output linear models: linear regression fits it to
the mean squared error, `LogisticRegression` to the cross-entropy of its logits and `SVM.Linear` to
the hinge loss of its scores, and each evaluates it with `forward`.

PyTorch analogy: `weight` and `bias` correspond to `nn.Linear(inDim, 1).weight` and
`nn.Linear(inDim, 1).bias`, which PyTorch stores with shapes `[1, inDim]` and `[1]`. Here they are
a vector and a scalar, with the shapes in the tensor type.
-/
structure LinearRegression (α : Type) [Storage α]
    (inDim : Nat) where
  /-- Regression coefficients, one per input feature. -/
  weight : Tensor α [inDim]
  /-- Scalar intercept term. -/
  bias : α

/-!
## The objective on the tape

`LinearRegression.objective` writes the training objective with registered operators, so one
definition runs on the typed graph that `autograd.Program.grad` differentiates, on an eager session
on the CPU or CUDA, and in the pure interpreter `Ops Id α`. The penalty coefficients are scalar
arguments of the program, not constants it closes over, because a program is generic in its scalar
type. Their gradients are the penalties themselves. An absent penalty (`none`) has no branch at
all, so a weight whose square overflows cannot turn the objective without that penalty into
`0 · ∞ = NaN`; `loss` and `objectiveGrad` leave out a penalty whose coefficient is zero.
-/

namespace LinearRegression

section Objective

open Ops

variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The product `X w` of the input matrix with the weight vector, one `.matmul`. -/
def product {batch inDim : Nat}
    (weight : Ref (m := m) (α := α) [inDim]) (input : Ref (m := m) (α := α) [batch, inDim]) :
    m (Ref (m := m) (α := α) [batch]) :=
  Ops.apply (m := m) (α := α)
    (.matmul (batchA := []) (batchB := []) (batch := []) (m := batch) (n := inDim) (p := 1)
      false true (fun h => nomatch h) (fun _ => rfl) Shape.BroadcastTo.proof
      Shape.BroadcastTo.proof) (input, weight, ())

/-- The predictions `X w + b` of a batch: `product`, plus the bias broadcast along the batch. -/
def predictions {batch inDim : Nat}
    (weight : Ref (m := m) (α := α) [inDim]) (bias : Ref (m := m) (α := α) .scalar)
    (input : Ref (m := m) (α := α) [batch, inDim]) :
    m (Ref (m := m) (α := α) [batch]) := do
  nn.functional.add (m := m) (α := α) (← product (m := m) (α := α) weight input) bias

/-- The training objective `mean((X w + b - y)^2) + l1 Σ_i |w_i| + l2 Σ_i w_i^2`, without the
term of an absent (`none`) coefficient; with both, the two penalties are added first.

Each penalty is `nn.functional.scaledSum` of its coefficient over the summands `k |w_i|` or
`(k w_i) w_i`, as in `SVM.penalty`. At the weights `±2^600` and `l2 = 2^-1000` the term is `2^201`,
where `l2 * Σ_i w_i^2` is `∞`; at two weights of the largest finite value `M` and `l1 = 1/2` it is
`M`, where `l1 * Σ_i |w_i|` is `∞`; at `w = [1/2, 1/2]` and the least subnormal `l1` it is `l1`,
where `Σ_i l1 |w_i|` is `0`; at `w = [2^-600]` and `l2 = -2^600` it is `-2^-600`, where
`l2 * w_i^2` is `-0`. The penalties' gradient entries are `l1 sign(w_i)` and `2 l2 w_i` up to
rounding, formed entry by entry without the sum. -/
def objective {batch inDim : Nat}
    (weight : Ref (m := m) (α := α) [inDim]) (bias : Ref (m := m) (α := α) .scalar)
    (input : Ref (m := m) (α := α) [batch, inDim]) (target : Ref (m := m) (α := α) [batch])
    (l1 l2 : Option (Ref (m := m) (α := α) .scalar)) :
    m (Ref (m := m) (α := α) .scalar) := do
  let mse ← Ops.apply (m := m) (α := α) (.mseLoss .mean)
    ((← predictions (m := m) (α := α) weight bias input), target, ())
  let l1Term ← l1.mapM fun l1 => do
    let magnitude ← Ops.apply (m := m) (α := α) .abs (weight, ())
    nn.functional.scaledSum (m := m) (α := α) l1 fun c => do
      TorchLean.Loss.reduce (m := m) (α := α)
        (← nn.functional.mul (m := m) (α := α) c magnitude) .sum
  let l2Term ← l2.mapM fun l2 =>
    nn.functional.scaledSum (m := m) (α := α) l2 fun c => do
      let scaled ← nn.functional.mul (m := m) (α := α) c weight
      TorchLean.Loss.reduce (m := m) (α := α)
        (← Ops.apply (m := m) (α := α) .mul (scaled, weight, ())) .sum
  match l1Term, l2Term with
  | some l1Term, some l2Term =>
      Ops.apply (m := m) (α := α) .add
        (mse, ← Ops.apply (m := m) (α := α) .add (l1Term, l2Term, ()), ())
  | some term, none | none, some term => Ops.apply (m := m) (α := α) .add (mse, term, ())
  | none, none => pure mse

end Objective

/-- The values `wᵀ x + b` for each observation `x` of `X : batchShape ++ [inDim]`, at the batch
shape, in the pure interpreter: `batchShape := []` gives one observation's value as a scalar tensor
and `[n]` the values of `n` rows. The observations are the rows of the `[batchShape.size, inDim]`
matrix of `predictions`, so an observation gets the same arithmetic and rounding order whatever
batch it belongs to, and an empty batch gives an empty tensor. -/
def forward {inDim : Nat} {batchShape : Shape} (model : LinearRegression α inDim)
    (X : Tensor α (batchShape ++ [inDim])) : Tensor α batchShape :=
  let rows := Tensor.reshape X [batchShape.size, inDim]
    (Shape.size_eq_of_append rfl (Shape.size_vector inDim).symm rfl)
  Tensor.reshape (Id.run (predictions (m := Id) (α := α) model.weight (Tensor.scalar model.bias)
    rows)) batchShape (Shape.size_vector _)

/-- Linear regression with fixed parameters as an `VJPOp` from `[inDim]` to a scalar, for
composing with other ops in spec-level AD.

The forward pass is `xᵀ w + b` written with `dot`, the form for which `#roundoff_coverage` states
conditional error bounds of the forward routes; `vjpOp_forward` proves it is `forward` at
`batchShape := []` over every `Context`. With `forward` itself as the forward pass, the coverage
finds no rule for the `.matmul` of the pure interpreter, and each forward route is unsupported. The
backward pass returns the input gradient `w i * g` only (`Tensor.scale model.weight g`), so the
weights and bias act as constants, and `TorchLeanTest/Models/LinearRegression.lean` compares it with
the tape's input gradient.
-/
def vjpOp {inDim : Nat} (model : LinearRegression α inDim) : VJPOp α ([inDim]) .scalar :=
  { forward := fun x => Tensor.scalar (dot x model.weight) + Tensor.scalar model.bias
    backward := fun _ dLdy => Tensor.scale model.weight (Tensor.item dLdy) }

/-- `vjpOp`'s forward pass is `forward` at `batchShape := []`, in every `Context`: the one row of
the `.matmul` adds `x k * w k` to zero in increasing `k`, as `dot x w` does, and the bias
broadcast to that row is `b`. -/
theorem vjpOp_forward {inDim : Nat} (model : LinearRegression α inDim) (x : Tensor α [inDim]) :
    (vjpOp model).forward x = forward (batchShape := []) model x := by
  symm
  apply Tensor.ext
  rintro ⟨⟩
  change (Tensor.reshape
      (Tensor.reshape (Tensor.batchMatmul (batchA := []) (batchB := []) (batch := [])
          (m := Shape.size []) (n := inDim) (p := 1) _ _
          (Tensor.reshape x [Shape.size [], inDim] (by simp))
          (Tensor.reshape model.weight [inDim, 1] (by simp))) [Shape.size []] (by simp) +
        Tensor.broadcast (Tensor.scalar model.bias) [Shape.size []] _ _) [] (by simp)) PUnit.unit =
    (Tensor.scalar (dot x model.weight) + Tensor.scalar model.bias) PUnit.unit
  simp only [batchMatmul, broadcast_self, matmulCommonBatch_scalar]
  refine (reshape_apply_of_val (t := []) _ _ PUnit.unit (⟨0, by decide⟩, PUnit.unit) rfl).trans ?_
  simp only [Tensor.add_apply]
  congr 1
  · refine (reshape_apply_of_val (s := [Shape.size [], 1]) (t := [Shape.size []]) _ _
      (⟨0, by decide⟩, PUnit.unit) (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit) rfl).trans ?_
    simp only [matmul_apply, dot, sum_eq_foldl, Tensor.foldl_eq_fin_foldl,
      Fin.foldl_eq_finRange_foldl, getFlat_eq_get, Tensor.mul_apply]
    rw [foldl_finRange_size_singleton, scalar_apply]
    congr 1
  · simp only [broadcast_apply]

/-- R-squared (coefficient of determination) `1 - SS_res / SS_tot` for model evaluation on a
nonempty batch (`h : batch ≠ 0`).

Core PyTorch has no single built-in for R², and the definition here is the standard one. If
`SS_tot = 0`, as for constant targets in exact arithmetic, the division by zero is kept: on IEEE
floats it gives `-∞`, or NaN when `SS_res = 0` as well. Many libraries treat that case specially.
-/
def rSquared {batch inDim : Nat}
  (model : LinearRegression α inDim)
  (input : Tensor α [batch, inDim])
  (target : Tensor α [batch]) (h : batch ≠ 0) :
  Tensor α .scalar :=
  let predictions : Tensor α [batch] := forward (batchShape := [batch]) model input
  let leadingAxis : Shape.NonemptyAxis 0 (Shape.dim batch Shape.scalar) :=
    Shape.nonemptyAxis_zero_of_ne h
  let targetMean := Tensor.map (Algebraic.divNat · batch)
    (castShape (reduce .sum target [⟨0, leadingAxis.axisInBounds.proof⟩] false)
      (Shape.reduce_singleton _ _))
  let targetMeanBroadcast := Tensor.full [batch] targetMean.item
  let ss_res := castShape
      (reduce .sum (Tensor.square (predictions - target))
      [⟨0, leadingAxis.axisInBounds.proof⟩] false) (Shape.reduce_singleton _ _)
  let ss_tot := castShape
      (reduce .sum (Tensor.square (target - targetMeanBroadcast))
      [⟨0, leadingAxis.axisInBounds.proof⟩] false) (Shape.reduce_singleton _ _)
  Tensor.scalar 1 - (ss_res / ss_tot)

/-- The shapes of the parameters `[weight, bias]` of `objectiveProgram`. -/
abbrev parameterShapes (inDim : Nat) : List Shape := [[inDim], .scalar]

/-- The shapes of the inputs `[input, target, l1, l2]` of `objectiveProgram`. -/
abbrev inputShapes (batch inDim : Nat) : List Shape := [[batch, inDim], [batch], .scalar, .scalar]

/-- `objective` as a program over the weight and the bias followed by the input, the target and the
two penalty coefficients, the argument order of `autograd.Program.grad`. A coefficient whose flag
`l1Active` or `l2Active` is false is an input without a branch, of gradient zero. -/
def objectiveProgram (batch inDim : Nat) (l1Active l2Active : Bool := true) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (parameterShapes inDim ++ inputShapes batch inDim) .scalar :=
  fun {β} _ _ {m} _ _ => fun weight bias input target l1 l2 =>
    objective (α := β) (m := m) weight bias input target (if l1Active then some l1 else none)
      (if l2Active then some l2 else none)

/-- The coefficient `l` of a penalty, absent (`none`) when it is zero. -/
def penalty? (l : α) : Option α :=
  if Algebraic.isZero l then none else some l

/-- The value of `objective` at `model` in the pure interpreter: the mean squared error plus
`l1 * ||w||_1 + l2 * ||w||_2^2`, without the penalty of a zero coefficient. Ridge regression is
`l2 = lambda`, the lasso `l1 = lambda`, and the elastic net at `alpha` and `l1_ratio` is
`l1 = alpha * l1_ratio`, `l2 = alpha * (1 - l1_ratio)`, `alpha` times a convex combination of the
two penalties when `0 ≤ l1_ratio ≤ 1`. The penalties belong to the training objective: predictions
use `forward` and take no coefficient. `trainStep` with `l2` descends the ridge objective, and
`proximalStep` with `l1` fits the lasso and the elastic net.

The scikit-learn 1.9.1 estimators scale the terms differently. `sklearn.linear_model.Ridge` sums
the squared errors, so its `alpha` on `n` rows is `l2 = alpha / n`, and `alpha = 1` on 50 rows is
`l2 = 0.02`. `Lasso` scales the squared error by `1 / (2 n)`, so `l1` is twice its `alpha`.
`ElasticNet` halves both the squared error and the L2 term: twice its objective at `(a, r)` is the
mean squared error plus `2 a r ||w||_1 + a (1 - r) ||w||_2^2`, which is `l1 = 2 a r` and
`l2 = a (1 - r)`, so its `alpha = 0.1, l1_ratio = 0.5` is `l1 = 0.1`, `l2 = 0.05`.

References: Hoerl and Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems"
(1970), Technometrics 12(1), 55-67, https://doi.org/10.1080/00401706.1970.10488634; Zou and
Hastie, "Regularization and Variable Selection via the Elastic Net" (2005), Journal of the Royal
Statistical Society, Series B 67(2), 301-320, https://doi.org/10.1111/j.1467-9868.2005.00503.x.
The lasso reference is at `lassoSoftThreshold`.
-/
def loss {batch inDim : Nat}
    (model : LinearRegression α inDim)
    (input : Tensor α [batch, inDim])
    (target : Tensor α [batch])
    (l1 l2 : α := 0) :
    Tensor α .scalar :=
  Id.run (objective (m := Id) (α := α) model.weight (Tensor.scalar model.bias) input target
    ((penalty? l1).map Tensor.scalar) ((penalty? l2).map Tensor.scalar))

/-- The value of a program over the weight and the bias followed by `inputs`, and its gradient with
respect to the weight and the bias, from one checked forward and reverse pass of the typed graph
that `autograd.Program.grad` differentiates. The gradient has the shape of the model.
`objectiveGrad`, `LogisticRegression.objectiveGrad`, `SVM.Linear.objectiveGrad` and
`SVM.KernelMachine.objectiveGrad` are this function at their programs. -/
def gradient {inDim : Nat} {inputShapes : List Shape}
    (program : ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (parameterShapes inDim ++ inputShapes) .scalar)
    (model : LinearRegression α inDim) (inputs : TensorPack α inputShapes) :
    IO (Tensor α .scalar × LinearRegression α inDim) := do
  let graph ← Program.lowerToTypedGraph (α := α) (paramShapes := parameterShapes inDim)
    (inputShapes := inputShapes) program
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked
    (.cons model.weight (.cons (Tensor.scalar model.bias) inputs)) () (Tensor.scalar 1))
  match gradients with
  | .cons weight (.cons bias _) => pure (value, { weight, bias := bias.item })

/-- The step `θ ← θ - lr * g` of the weight and the bias along `gradient`. -/
def descend {inDim : Nat} (model gradient : LinearRegression α inDim) (lr : α) :
    LinearRegression α inDim :=
  { weight := model.weight - Tensor.scale gradient.weight lr
    bias := model.bias - lr * gradient.bias }

/-- The value of `objective` and its gradient with respect to the weight and the bias, `gradient`
of `objectiveProgram`, without the penalty of a zero coefficient. -/
def objectiveGrad {batch inDim : Nat}
    (model : LinearRegression α inDim)
    (input : Tensor α [batch, inDim])
    (target : Tensor α [batch])
    (l1 l2 : α := 0) :
    IO (Tensor α .scalar × LinearRegression α inDim) :=
  gradient (objectiveProgram batch inDim (penalty? l1).isSome (penalty? l2).isSome) model
    (.cons input (.cons target (.cons (Tensor.scalar l1) (.cons (Tensor.scalar l2) .nil))))

/-- One step of gradient descent on `objective` with `l1 = 0`, the mean squared error plus
`l2 * ||w||_2^2`: returns the objective at `model` and the model after `θ ← θ - lr * ∇θ`. -/
def trainStep {batch inDim : Nat}
    (model : LinearRegression α inDim)
    (input : Tensor α [batch, inDim])
    (target : Tensor α [batch])
    (lr : α) (l2 : α := 0) :
    IO (Tensor α .scalar × LinearRegression α inDim) := do
  let (value, gradient) ← objectiveGrad model input target 0 l2
  pure (value, model.descend gradient lr)

end LinearRegression

/-- Soft-thresholding operator (often written `S_λ`), used in proximal-gradient updates for L1.

For `threshold ≥ 0`, entries in `[-threshold, threshold]` become `0` and the others move toward
zero by `threshold`. A NaN entry fails both comparisons and becomes `0` too.

Reference: Tibshirani, "Regression Shrinkage and Selection via the Lasso" (1996), Journal of the
Royal Statistical Society, Series B 58(1), 267-288.
https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
-/
def LinearRegression.lassoSoftThreshold {inDim : Nat}
  (weights : Tensor α [inDim])
  (threshold : α) :
  Tensor α [inDim] :=
  Tensor.map (fun w =>
    if w > threshold then w - threshold
    else if (-threshold) > w then w + threshold
    else 0) weights

/-- One proximal-gradient (ISTA) step on `objective`: a `trainStep` on its smooth part, the mean
squared error plus `l2 * ||w||_2^2`, then `lassoSoftThreshold` of the weight at `lr * l1`, the
proximal map of `lr * l1 * ||w||_1`. Returns the whole objective at `model` and the updated model.
In exact arithmetic, with `lr` at most the inverse Lipschitz constant of the smooth gradient, the
step does not increase the objective (Beck and Teboulle, Section 2); this file proves no such
theorem. The bias is not penalized and takes the plain gradient step.

Reference: Beck and Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse
Problems" (2009), SIAM Journal on Imaging Sciences 2(1), 183-202, Section 2 (ISTA).
https://doi.org/10.1137/080716542
-/
def LinearRegression.proximalStep {batch inDim : Nat}
    (model : LinearRegression α inDim)
    (input : Tensor α [batch, inDim])
    (target : Tensor α [batch])
    (lr l1 : α) (l2 : α := 0) :
    IO (Tensor α .scalar × LinearRegression α inDim) := do
  let (_, stepped) ← trainStep model input target lr l2
  pure (loss model input target l1 l2,
    { stepped with weight := lassoSoftThreshold stepped.weight (lr * l1) })

/-!
## Polynomial features

Polynomial regression can be expressed as linear regression on a fixed feature expansion
`φ(x) = [x, x^2, ..., x^degree]` (per input coordinate). `LinearRegression.polynomialFeatures` is
that expansion, and `LinearRegression.polynomialForward` applies `LinearRegression.forward` to the
expanded input.
-/

/-- Expand a length-`inDim` input vector into polynomial features up to `degree`.

There is no constant feature, because the model bias plays that role. Features are ordered by
degree, with all input coordinates at power one followed by all at power two, and so on. Degree
zero or an empty input gives an empty output.
-/
def LinearRegression.polynomialFeatures {inDim : Nat} (degree : Nat)
  (input : Tensor α [inDim]) :
  Tensor α [inDim * degree] :=
  -- Reuse each power vector across its coordinates, advancing it once per degree.
  -- Multiplication preserves polynomial derivatives at zero and negative inputs,
  -- including all coefficients of nested Dual scalars.
  (Sequence.mapAccum (inDim * degree) input fun i powers =>
    have hProduct : 0 < inDim * degree := lt_of_le_of_lt (Nat.zero_le i.val) i.isLt
    have hInDimNe : inDim ≠ 0 := by
      intro h
      simp [h] at hProduct
    have hInDim : 0 < inDim := Nat.pos_of_ne_zero hInDimNe
    let coordinate : Fin inDim := ⟨i.val % inDim, Nat.mod_lt _ hInDim⟩
    let powers :=
      if i.val ≠ 0 ∧ coordinate.val = 0 then powers * input else powers
    (powers, Tensor.getScalar powers coordinate)).2

/-- Forward pass for polynomial regression: expand features, then run linear regression. -/
def LinearRegression.polynomialForward {inDim degree : Nat}
  (model : LinearRegression α (inDim * degree))
  (input : Tensor α [inDim]) :
  Tensor α .scalar :=
  let expandedInput := polynomialFeatures degree input
  forward (batchShape := []) model expandedInput

end TorchLean

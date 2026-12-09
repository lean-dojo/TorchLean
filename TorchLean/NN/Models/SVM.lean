/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.LinearRegression

/-!
# Support Vector Machines (spec models)

A small linear SVM and a kernel SVM, both trained in the primal by subgradient descent. In PyTorch
terms the linear score is `score = X @ w + b` (an `nn.Linear(p, 1)` without activation), the loss
is the hinge loss `loss_i = relu(1 - y_i * score_i)` on signed labels `y ∈ {−1, +1}`, and training
is a small deterministic gradient-descent loop.

`SVM.Linear` holds the hyperplane. Its objective `½λ‖w‖² + mean_i relu(1 - y_i (w·x_i + b))` is
written once, in `SVM.Linear.objective`, with registered operators, so its subgradient comes from
the tape (`autograd.Program.grad`'s typed graph, or an eager session on the CPU or CUDA) and its
value from the pure interpreter `Ops Id α`. No backward pass is written by hand. At margin `1` the
tape differentiates `relu` at zero, where its derivative is `0`: the subgradient of minimum norm,
the rule PyTorch's autograd notes give for convex functions, and the one PyTorch's `relu` takes.
`SVM.fit` and `SVM.predict` wrap it into a small training and prediction interface.

`SVM.KernelMachine` is the kernel SVM in the primal of Chapelle (2007): by the representer theorem
the decision function is `f(x) = Σ_j a_j k(x_j, x) + b` over the training rows `x_j`, and the
objective `½λ aᵀ K a + mean_i relu(1 - y_i f(x_i))` has the Gram matrix `K_ij = k(x_i, x_j)` as an
input. It is the linear objective with the rows of `K` as features and the penalty `aᵀ K a`, the
squared norm of `f` in the kernel's feature space, in place of `‖w‖²`, and it shares the hinge and
the penalty with `SVM.Linear.objective`. The kernels in `SVM.Kernel` are scikit-learn's
`polynomial_kernel` with `gamma = 1` and `coef0 = c`, and its `rbf_kernel`.

Classic SVM literature often puts a weight `C` on the hinge term. The objective here is the
equivalent primal form with an L2 coefficient named `lambda`. Dividing scikit-learn's SVC primal
`½‖w‖² + C Σ ζ_i` by `C n` gives ours with `lambda = 1 / (C n)`, so `C = 1` on 100 rows is
`lambda = 0.01`. Neither form penalizes the bias.

References:
- Cortes and Vapnik (1995), "Support-Vector Networks", Machine Learning 20(3), 273-297.
  https://doi.org/10.1007/BF00994018
- Vapnik (1995), "The Nature of Statistical Learning Theory", Springer.
  https://doi.org/10.1007/978-1-4757-2440-0
- Chapelle (2007), "Training a Support Vector Machine in the Primal", Neural Computation 19(5),
  1155-1178. https://doi.org/10.1162/neco.2007.19.5.1155
- scikit-learn 1.9.1 user guide, Section 1.4.7.1 (SVC primal and dual), and the pairwise
  `polynomial_kernel` and `rbf_kernel` docs. https://scikit-learn.org/1.9/modules/svm.html
- PyTorch 2.8 docs, Autograd mechanics, "Gradients for non-differentiable functions".
  https://docs.pytorch.org/docs/2.8/notes/autograd.html

## Implementation status

No API builder implements these models, and no theorem is proved about them.
`TorchLeanTest/Models/SVM.lean` checks the objectives and their tape gradients against PyTorch and
central differences, the kernels and their dual-number derivatives against scikit-learn and
PyTorch, and both fits against scikit-learn's `SVC` optimum, and `TorchLeanTest/CUDA/SVM.lean`
runs both trainings on CUDA.
-/

@[expose] public section


namespace TorchLean

variable {α : Type} [Storage α] [Context α]
variable [DecidableRel ((· > ·) : α → α → Prop)]

open TorchLean.Tensor
open FloatLib.Numerics.MathFunctions (abs exp)

/-! ## Linear SVM (primal) -/

/-- Linear SVM parameters: the normal vector `w` and the bias `b` of the separating hyperplane, the
affine pack `LinearRegression α p`, whose `forward` gives the decision values `w·x + b`. The name is
the type of a linear SVM so that dot notation on it reaches `SVM.Linear`: `model.loss X y lambda` is
the hinge objective `SVM.Linear.loss`, where on a `LinearRegression α p` it is the mean squared
error with `lambda` as its lasso coefficient.

Training hyperparameters such as the regularization strength and the learning rate belong to the
optimizer, so the parameter record leaves them out.
-/
abbrev SVM.Linear (p : Nat) (α : Type) [Storage α] := LinearRegression α p

namespace SVM

section Objective

open Ops

variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The penalty `λ Σ_i (u_i / 2) v_i`: `½ λ ‖w‖²` at `u = v = w`, and `½ λ aᵀ K a` at `u = a`,
`v = K a`.

It is half of `nn.functional.scaledSum` of `λ` over the summands `(k u_i) v_i` where that is finite,
and otherwise `scaledSum` of `λ` over `(k (u_i / 2)) v_i`. A first run of the former, cut from the
tape by `Op.detach`, decides, and the factors `1` and `1/2` it gives scale `u` and the sum of the
one run on the tape, so the gradient is that of the form the value takes. Halving the sum keeps a
penalty that a halved `u_i` loses: at `λ = 1`, `u = [2^-1074]` and `v = [2]` it is `2^-1074`, where
`u_i / 2` rounds to zero. Halving `u` keeps a penalty whose double overflows: at `λ = 1` and
`w = [2^512]` it is `2^1023`. `scaledSum` gives the others: a weight near `1e200` under
`λ = 1e-300` gives the representable term `5e99`, where `w_i²` overflows; at `w = [1, 1]` and the
least subnormal `λ` the penalty is `λ`, where `Σ_i (λ (w_i / 2)) w_i` is `0`; and at `λ = 2^1023`,
`u = [8]` and `v = [1/8]` it is `2^1022`, where `λ u_i` overflows, and the cotangent `1/8` gives `v`
the gradient `2^1022`. Where the sum is halved, the pullback halves the cotangent first, which in
binary64 rounds a cotangent below `2^-1021`, twice the least normal number, whose last bit is set:
at `λ = 1`, `u = v = w = [2]` and the least subnormal cotangent `g = 2^-1074` the gradient in `w`
is `0`, rather than `λ w g = 2^-1073`. The halved cotangent also meets `λ` before either factor:
at `λ = 2^-1074`, `u = v = w = [2]` and the cotangent `1`, the product `λ / 2` rounds to `0`, so the
gradient in `w` is `0`, rather than `λ w = 2^-1073`. -/
def penalty {k : Nat} (lambda : Ref (m := m) (α := α) .scalar)
    (u v : Ref (m := m) (α := α) [k]) : m (Ref (m := m) (α := α) .scalar) := do
  let constant (value : α) := Ops.dataConst (m := m) (α := α) (Tensor.scalar value)
  let sum (u : Ref (m := m) (α := α) [k]) :=
    nn.functional.scaledSum (m := m) (α := α) lambda fun c => do
      let scaled ← nn.functional.mul (m := m) (α := α) c u
      Loss.reduce (m := m) (α := α) (← Ops.apply (m := m) (α := α) .mul (scaled, v, ())) .sum
  let probe ← Ops.apply (m := m) (α := α) (.detach (s := .scalar)) ((← sum u), ())
  let zero ← Ops.apply (m := m) (α := α) (.sub (s := .scalar)) (probe, probe, ())
  let factor (value fallback : α) := do
    Ops.apply (m := m) (α := α) (.add (s := .scalar))
      ((← Ops.const (m := m) (α := α) (Tensor.scalar value)),
        (← Ops.apply (m := m) (α := α) (.nanToNum (s := .scalar))
          (zero, .data (constant fallback), .data (constant 0), .data (constant 0), ())), ())
  let outer ← factor (1 / 2) (1 / 2)
  Ops.apply (m := m) (α := α) .mul
    (outer, ← sum (← nn.functional.mul (m := m) (α := α) (← factor 1 (-1 / 2)) u), ())

/-- The L2-regularized soft-margin objective
`½ λ ‖w‖² + mean_i relu(1 - y_i (w·x_i + b))`, with the scores of
`LinearRegression.predictions`. -/
def Linear.objective {n p : Nat}
    (weight : Ref (m := m) (α := α) [p]) (bias : Ref (m := m) (α := α) .scalar)
    (input : Ref (m := m) (α := α) [n, p]) (target : Ref (m := m) (α := α) [n])
    (lambda : Ref (m := m) (α := α) .scalar) :
    m (Ref (m := m) (α := α) .scalar) := do
  let scores ← LinearRegression.predictions (m := m) (α := α) weight bias input
  Ops.apply (m := m) (α := α) .add
    ((← penalty (m := m) (α := α) lambda weight weight),
      (← Loss.hinge (m := m) (α := α) scores target), ())

/-- The kernel SVM objective `½ λ aᵀ K a + mean_i relu(1 - y_i ((K a)_i + b))` of the
coefficients `a` and the bias `b`, with the Gram matrix `K` of the training rows as an input. -/
def KernelMachine.objective {n : Nat}
    (coefficients : Ref (m := m) (α := α) [n]) (bias : Ref (m := m) (α := α) .scalar)
    (gram : Ref (m := m) (α := α) [n, n]) (target : Ref (m := m) (α := α) [n])
    (lambda : Ref (m := m) (α := α) .scalar) :
    m (Ref (m := m) (α := α) .scalar) := do
  let product ← LinearRegression.product (m := m) (α := α) coefficients gram
  let scores ← nn.functional.add (m := m) (α := α) product bias
  Ops.apply (m := m) (α := α) .add
    ((← penalty (m := m) (α := α) lambda coefficients product),
      (← Loss.hinge (m := m) (α := α) scores target), ())

end Objective

/-- The fit error of both trainers: a training label outside the signed encoding of the hinge
objective. -/
inductive FitError where
  /-- The zero-based row whose label is neither `-1` nor `1`. -/
  | invalidLabel (row : Nat)
  deriving Repr, BEq

/-- The first row whose label is neither `-1` nor `1` under the scalar context's equality, as a
`FitError`. -/
def checkLabels {n : Nat} (y : Tensor α [n]) : Except FitError Unit := do
  for i in List.finRange n do
    let label := Tensor.getScalar y i
    unless label == (-(1 : α)) || label == (1 : α) do
      throw (.invalidLabel i.val)

namespace Linear

/-- The shapes of the inputs `[input, target, lambda]` of `objectiveProgram`. -/
abbrev inputShapes (n p : Nat) : List Shape := [[n, p], [n], .scalar]

/-- `objective` as a program over the weight and the bias followed by the input, the target and the
regularization coefficient, the argument order of `autograd.Program.grad`. -/
def objectiveProgram (n p : Nat) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (LinearRegression.parameterShapes p ++ inputShapes n p) .scalar :=
  fun {β} _ _ {m} _ _ => fun weight bias input target lambda =>
    objective (α := β) (m := m) weight bias input target lambda

/-- The value of `objective` at `model`, in the pure interpreter. -/
def loss {n p : Nat} (model : Linear p α) (X : Tensor α [n, p]) (y : Tensor α [n])
    (lambda : α) : Tensor α .scalar :=
  Id.run (objective (m := Id) (α := α) model.weight (Tensor.scalar model.bias) X y
    (Tensor.scalar lambda))

/-- The value of `objective` and its subgradient with respect to the weight and the bias,
`LinearRegression.gradient` of `objectiveProgram`. -/
def objectiveGrad {n p : Nat} (model : Linear p α) (X : Tensor α [n, p]) (y : Tensor α [n])
    (lambda : α) : IO (Tensor α .scalar × Linear p α) :=
  LinearRegression.gradient (objectiveProgram n p) model
    (.cons X (.cons y (.cons (Tensor.scalar lambda) .nil)))

/-- One subgradient step on `objective`: returns the objective at `model` and the model after
`θ ← θ - lr * ∂θ`. -/
def trainStep {n p : Nat} (model : Linear p α) (X : Tensor α [n, p]) (y : Tensor α [n])
    (lr lambda : α) : IO (Tensor α .scalar × Linear p α) := do
  let (value, gradient) ← objectiveGrad model X y lambda
  pure (value, LinearRegression.descend model gradient lr)

end Linear

end SVM

/-!
## A Small Training Wrapper (Gradient Descent)

`SVM.fit` runs deterministic subgradient descent with `SVM.Linear.trainStep` and packages the
result as an `SVM` record: the fitted `SVM.Linear` and a heuristic support-vector mark per row.
`SVM.predict` turns decision values into labels `±1`.
-/

/--
A linear SVM fitted by `SVM.fit`: the separating hyperplane and the heuristic support vectors
among its training rows. The fit is a deterministic gradient-descent baseline for the spec layer,
with no SMO-style solver.
-/
structure SVM (p n : ℕ) (α : Type) [Storage α] where
  /-- The separating hyperplane: the weights and bias of the fitted `SVM.Linear`. -/
  hyperplane : SVM.Linear p α
  /-- One entry per training row: whether `SVM.findSupportVectors` marks it a support vector.
  `SVM.supportVectorIndices` lists the marked rows. -/
  supportVectors : Tensor Bool [n]

/--
Heuristic support vectors: row `i` counts as a support vector when its margin `y_i (w·x_i + b)` is
within `1/10` of `1`.

The output has one entry per training row, `true` for a support vector. The marks are for
introspection, and the optimizer never reads them. scikit-learn's SVM guide calls the
samples within the margin boundaries the support vectors, so a row at margin `0.5` counts there
and not here, and a row at `1.05` counts here and not there.
-/
def SVM.findSupportVectors {n p : Nat}
  (X : Tensor α [n, p])
  (y : Tensor α [n])
  (model : SVM.Linear p α) :
  Tensor Bool [n] :=
  let scores : Tensor α [n] := LinearRegression.forward (batchShape := [n]) model X
  Tensor.stackLeading fun i =>
    let margin := Tensor.getScalar y i * Tensor.getScalar scores i
    Tensor.scalar (decide (abs (margin - (1 : α)) < ((1 / 10) : α)))

/-- The training rows that `model` marks as support vectors, in row order. -/
def SVM.supportVectorIndices {n p : Nat} (model : SVM p n α) : Array (Fin n) :=
  (Array.finRange n).filter (Tensor.getScalar model.supportVectors)

/-- Fit a linear SVM by `iterations` full-batch `SVM.Linear.trainStep`s with rate `lr` from zero
weights and bias, after checking that every label is `-1` or `1`.

The check uses the scalar context's equality and runs before any optimization step, even when
`iterations = 0`, so binary `0`/`1` labels cannot silently change the hinge objective.
`Linear.objective` and `Linear.trainStep` take the labels as given.
-/
def SVM.fit {n p : ℕ} (X : Tensor α [n, p]) (y : Tensor α [n])
    (lr : α) (lambda : α) (iterations : Nat) :
    IO (Except SVM.FitError (SVM p n α)) := do
  if let .error e := SVM.checkLabels y then
    return .error e
  let mut model : SVM.Linear p α := { weight := Tensor.full [p] 0, bias := 0 }
  for _ in [0:iterations] do
    model := (← SVM.Linear.trainStep model X y lr lambda).2
  return .ok { hyperplane := model, supportVectors := findSupportVectors X y model }

/-- Predict signed labels `±1` at the batch shape of `X` using the learned hyperplane.

The training size `n` indexes the stored support-vector information. Prediction only needs the
weights and bias, so the inference batch has an independent shape. Zero, negative and NaN decision
values give label `-1`, and an empty batch gives an empty label tensor.
-/
def SVM.predict {n p : ℕ} {batchShape : Shape} (model : SVM p n α)
  (X : Tensor α (batchShape ++ [p])) : Tensor α batchShape :=
  -- Ties at `0` go to `-1`, an arbitrary but fixed choice.
  Tensor.map (fun decisionValue => if decisionValue > (0 : α) then (1 : α) else (-(1 : α)))
    (LinearRegression.forward model.hyperplane X)

namespace SVM.Kernel
/-- Polynomial kernel: `k(x, y) = (x·y + c)^degree` (naive power for generic `α`). -/
def polynomial {p : ℕ} (degree : Nat) (c : α) (x y : Tensor α [p]) : α :=
  let dot := Tensor.dot x y
  -- Fix the multiplication order for a natural degree. The scalar `Pow α α` operation
  -- does not specify this schedule, including the multiplication-free degree-one case.
  let rec
    /-- `base ^ exp` as the right-nested product `base * (base * ⋯ * base)`, `1` for `exp = 0`. -/
    powRec (base : α) (exp : Nat) : α :=
      match exp with
      | 0 => (1 : α)
      | 1 => base
      | n + 1 => base * powRec base n
  powRec (dot + c) degree

/-- RBF kernel: `k(x, y) = exp(-gamma * ||x - y||^2)`.

When the squared distance is finite, evaluate the usual distance-then-exponential expression.
Finite feature differences can overflow that distance even when multiplication by a small
`gamma` gives a representable exponent. In that case, multiply each difference by `gamma`
before its second factor, then sum the weighted squares.
-/
def rbf {p : ℕ} (gamma : α) (x y : Tensor α [p]) : α :=
  let diff := x - y
  let squared := diff * diff
  let squaredDist := castShape (reduce .sum squared [⟨0, by simp⟩] false)
      (Shape.reduce_singleton _ _)
  let distScalar := item squaredDist
  if distScalar - distScalar == 0 then
    -- A finite distance takes the usual formula, with its usual rounding.
    exp (-gamma * distScalar)
  else
    let finiteDifferences := (List.finRange p).all fun i =>
      let value := Tensor.getScalar diff i
      value - value == 0
    if finiteDifferences && (gamma - gamma == 0) then
      -- Applying gamma before the square avoids an overflowing unweighted distance. With gamma
      -- zero and finite differences each weighted term is zero, while the unweighted form
      -- would compute `0 * ∞ = NaN`.
      let weightedSquares := Tensor.map (fun value => (gamma * value) * value) diff
      exp (-item
          (castShape (reduce .sum weightedSquares [⟨0, by simp⟩] false)
          (Shape.reduce_singleton _ _)))
    else
      -- The weighted form only helps when finite differences overflow on squaring. A
      -- nonfinite difference or gamma keeps the usual expression and its NaN or infinity
      -- propagation.
      exp (-gamma * distScalar)

/-- The Gram matrix `K_ij = kernel(x_i, z_j)` of the rows of `X` against the rows of `Z`, as
scikit-learn's pairwise kernels lay it out. -/
def gram {r c p : ℕ} (kernel : Tensor α [p] → Tensor α [p] → α) (X : Tensor α [r, p])
    (Z : Tensor α [c, p]) : Tensor α [r, c] :=
  Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
    Tensor.scalar (kernel (Tensor.unstack X i) (Tensor.unstack Z j))

end SVM.Kernel

/-! ## Kernel SVM (primal) -/

/-- A kernel SVM: the decision function `f(x) = Σ_j a_j k(x_j, x) + b` over the `n` training rows
`x_j` stored as `support`. Every training row carries a coefficient; the rows with `a_j ≠ 0` are
the support vectors. -/
structure SVM.KernelMachine (n p : ℕ) (α : Type) [Storage α] where
  /-- The kernel `k`. -/
  kernel : Tensor α [p] → Tensor α [p] → α
  /-- The training rows `x_j`. -/
  support : Tensor α [n, p]
  /-- The coefficients `a_j` of the kernel functions `k(x_j, ·)`. -/
  coefficients : Tensor α [n]
  /-- The bias `b`. -/
  bias : α

namespace SVM.KernelMachine

/-- The shapes of the inputs `[gram, target, lambda]` of `objectiveProgram`. -/
abbrev inputShapes (n : Nat) : List Shape := [[n, n], [n], .scalar]

/-- `objective` as a program over the coefficients and the bias followed by the Gram matrix, the
target and the regularization coefficient, the argument order of `autograd.Program.grad`. -/
def objectiveProgram (n : Nat) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (LinearRegression.parameterShapes n ++ inputShapes n) .scalar :=
  fun {β} _ _ {m} _ _ => fun coefficients bias gram target lambda =>
    objective (α := β) (m := m) coefficients bias gram target lambda

/-- The Gram matrix of the training rows, the input of `objective`. -/
def gram {n p : ℕ} (model : KernelMachine n p α) : Tensor α [n, n] :=
  Kernel.gram model.kernel model.support model.support

/-- The coefficients and the bias as the affine pack whose features are the kernel values
`k(x_j, x)` at the training rows. -/
def affine {n p : ℕ} (model : KernelMachine n p α) : LinearRegression α n :=
  { weight := model.coefficients, bias := model.bias }

/-- Decision values `f(x_i)` for the rows of `X`: `LinearRegression.forward` of `affine` on their
Gram matrix against the training rows, in the pure interpreter. -/
def decision {n batch p : ℕ} (model : KernelMachine n p α) (X : Tensor α [batch, p]) :
    Tensor α [batch] :=
  LinearRegression.forward (batchShape := [batch]) model.affine
    (Kernel.gram model.kernel X model.support)

/-- The value of `objective` at `model` on the training labels `y`, in the pure interpreter. -/
def loss {n p : ℕ} (model : KernelMachine n p α) (y : Tensor α [n]) (lambda : α) :
    Tensor α .scalar :=
  Id.run (objective (m := Id) (α := α) model.coefficients (Tensor.scalar model.bias) model.gram y
    (Tensor.scalar lambda))

/-- The value of `objective` and its subgradient with respect to the coefficients and the bias, as
the weight and the bias of an affine pack, `LinearRegression.gradient` of `objectiveProgram` at
`affine` with the Gram matrix of `model.support`. -/
def objectiveGrad {n p : ℕ} (model : KernelMachine n p α) (y : Tensor α [n]) (lambda : α) :
    IO (Tensor α .scalar × LinearRegression α n) :=
  LinearRegression.gradient (objectiveProgram n) model.affine
    (.cons model.gram (.cons y (.cons (Tensor.scalar lambda) .nil)))

/-- One subgradient step on `objective`: returns the objective at `model` and the model after
`θ ← θ - lr * ∂θ` on the coefficients and the bias. -/
def trainStep {n p : ℕ} (model : KernelMachine n p α) (y : Tensor α [n]) (lr lambda : α) :
    IO (Tensor α .scalar × KernelMachine n p α) := do
  let (value, gradient) ← objectiveGrad model y lambda
  let next := LinearRegression.descend model.affine gradient lr
  pure (value, { model with coefficients := next.weight, bias := next.bias })

/-- Fit a kernel SVM by `iterations` full-batch `trainStep`s with rate `lr` from zero coefficients
and bias on the training rows `X`, after checking that every label is `-1` or `1`, as `SVM.fit`
does. -/
def fit {n p : ℕ} (kernel : Tensor α [p] → Tensor α [p] → α) (X : Tensor α [n, p])
    (y : Tensor α [n]) (lr lambda : α) (iterations : Nat) :
    IO (Except FitError (KernelMachine n p α)) := do
  if let .error e := checkLabels y then
    return .error e
  let mut model : KernelMachine n p α :=
    { kernel, support := X, coefficients := Tensor.full [n] 0, bias := 0 }
  for _ in [0:iterations] do
    model := (← model.trainStep y lr lambda).2
  return .ok model

/-- Predict signed labels `±1` from the decision values, with `SVM.predict`'s rule: zero, negative
and NaN decision values give `-1`. -/
def predict {n batch p : ℕ} (model : KernelMachine n p α) (X : Tensor α [batch, p]) :
    Tensor α [batch] :=
  Tensor.map (fun decisionValue => if decisionValue > (0 : α) then (1 : α) else (-(1 : α)))
    (model.decision X)

end SVM.KernelMachine

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual.Nested
public import TorchLean.NN.Models.LinearRegression
public import TorchLean.Tensor.Literal
public import TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
public import TorchLeanTest.Harness.Gradient

/-!
# Linear regression, its penalties and its polynomial features

`TorchLean.LinearRegression` on eight rows over three features against NumPy, scikit-learn and
PyTorch, and its tape gradients against central differences. Every expected value comes from
`scripts/checks/classical_reference.py linear`, run with NumPy 2.5.0, scikit-learn 1.7.2 and
PyTorch 2.13.0 on `numpy.random.default_rng(0)`.

* Forward: at a fixed model the predictions, the mean squared error, the ridge, lasso and
  elastic-net losses and R² agree with NumPy and scikit-learn within `1e-12`, a few hundred ulps of
  values near one.
* Batch shapes: `forward`, the one affine map of the linear, logistic and SVM models, gives each
  row of the input equal values under `Float` equality at the batch shapes `[8]`, `[2, 4]` and
  `[]`.
* Gradients: the tape's gradient of `LinearRegression.objective` with respect to the weight, the
  bias, the input, the target and both penalty coefficients agrees with PyTorch's float64 autograd
  within `1e-12`, and with central differences at step `1e-6` within `1e-8`. No weight is zero, so
  the objective is quadratic along every entry and the difference has no truncation error; the
  rounding of two evaluations near `2` divided by `2e-6` is below `1e-9`. `vjpOp`'s input gradient
  is the tape's, and one `trainStep` is one step of `torch.optim.SGD` on `nn.Linear`.
* Minimizers: the tape gradient vanishes within `1e-12` at scikit-learn's least-squares and ridge
  fits, and scikit-learn's lasso and elastic-net fits are fixed points of `proximalStep`.
* Training: 300 steps at `lr = 0.25` from the fixed model, below `1 / 3.245`, the inverse of the
  largest Hessian eigenvalue, halve each objective and end within `1e-9` of scikit-learn's minimum,
  with the coefficients within `1e-6` of scikit-learn's: the smallest eigenvalue, `0.214`, shrinks
  the error by `1 - 0.25 * 0.214` per step, to `7e-8` of its start after 300 steps. No step raises
  the objective by more than `1e-14`, rounding, and the least-squares fit has R² above `0.99`.
* Polynomial features: the expansion of `(-1.5, 0, 0.5)` is NumPy's powers exactly; nested dual
  numbers give the first and second input derivatives of `polynomialForward` in closed form,
  within `1e-12`; and 300 steps on the features of `x, x²` recover `1 - 2 x + 3 x²` from nine
  noiseless points.
* `RidgeRegression1D`: its binary32 fit has PyTorch's bits, and over `Float` the tape gradient of
  the ridge objective at its closed-form fit vanishes.
* Zero coefficients: at a weight of `2 ^ 600`, whose square overflows, a zero input and a zero
  target, `loss` and `objectiveGrad` without coefficients are `0` with a zero gradient, the exact
  values: a penalty whose coefficient is zero is left out of the objective, so no `0 · ∞ = NaN`
  arises.
* Large weights: at a zero input and a zero target, `loss` and `objectiveGrad` are the exact
  `2^201` with the weight gradient `(2^-399, -2^-399)` at the weights `(2^600, -2^600)` and
  `l2 = 2^-1000`, and the largest finite `Float` `M` with the weight gradient `(1/2, 1/2)` at the
  weights `(M, M)` and `l1 = 1/2`, where `Σ_i w_i^2` and `Σ_i |w_i|` overflow, since each entry is
  scaled by its coefficient before the sum. The bias gradient is `0`.
-/

@[expose] public section

namespace TorchLeanTest.Models.LinearRegression

open TorchLean
open TorchLeanTest.Harness.Gradient

/-! The model, the data and the expected values that `classical_reference.py linear` prints. -/

section Reference

/-- The argument shapes of `LinearRegression.objectiveProgram` on eight rows of three features:
the weight, the bias, the input, the target and the two penalty coefficients. -/
abbrev argumentShapes : List Shape :=
  TorchLean.LinearRegression.parameterShapes 3 ++ TorchLean.LinearRegression.inputShapes 8 3

/-- Eight rows of `normal(size=(8, 3))`, rounded to two decimals. -/
def input : Tensor Float [8, 3] :=
  [[0.13, -0.13, 0.64], [0.1, -0.54, 0.36], [1.3, 0.95, -0.7], [-1.27, -0.62, 0.04],
    [-2.33, -0.22, -1.25], [-0.73, -0.54, -0.32], [0.41, 1.04, -0.13], [1.37, -0.67, 0.35]]

/-- `input @ [1.5, -2, 0] + 0.3` plus noise of scale `0.1`, rounded to two decimals. -/
def target : Tensor Float [8] := [0.85, 1.54, 0.28, -0.46, -2.8, 0.31, -1.27, 3.67]

/-- The fixed model away from every minimum. -/
def start : TorchLean.LinearRegression Float 3 :=
  { weight := [0.5, -1.0, 2.0], bias := 0.25 }

/-- `input @ start.weight + start.bias`. -/
def predictions : Tensor Float [8] :=
  [1.725, 1.56, -1.4499999999999997, 0.315, -3.1950000000000003, -0.21499999999999997,
    -0.8450000000000002, 2.3049999999999997]

/-- The mean squared error of `start`. -/
def mse : Float := 0.8543812500000001

/-- `Σ |w_i|` of `start`. -/
def l1Norm : Float := 3.5
/-- `Σ w_i²` of `start`. -/
def l2Norm : Float := 5.25

/-- The objective of `start` at `l1 = 0.2`, `l2 = 0.1`. -/
def objectiveValue : Float := 2.07938125

/-- `sklearn.metrics.r2_score` of `start`. -/
def rSquared : Float := 0.7354877284231546

/-- PyTorch's float64 gradients of the objective at `start`, `l1 = 0.2`, `l2 = 0.1`, in the order
of `LinearRegression.objectiveProgram`. -/
def torchGradient :
    TensorPack Float argumentShapes :=
  .cons [-0.5774249999999999, -0.5304, 1.0844875] <|
  .cons (Tensor.scalar (-0.47999999999999987)) <|
  .cons [[0.10937500000000001, -0.21875000000000003, 0.43750000000000006],
      [0.0025000000000000022, -0.0050000000000000044, 0.010000000000000009],
      [-0.21624999999999997, 0.43249999999999994, -0.8649999999999999],
      [0.09687499999999999, -0.19374999999999998, 0.38749999999999996],
      [-0.049375, 0.09875, -0.1975],
      [-0.06562499999999999, 0.13124999999999998, -0.26249999999999996],
      [0.053125000000000006, -0.10625000000000001, 0.21250000000000002],
      [-0.17062499999999997, 0.34124999999999994, -0.6824999999999999]] <|
  .cons [-0.21875000000000003, -0.0050000000000000044, 0.43249999999999994, -0.19374999999999998,
      0.09875, 0.13124999999999998, -0.10625000000000001, 0.34124999999999994] <|
  .cons (Tensor.scalar 3.5) <| .cons (Tensor.scalar 5.25) .nil

/-- `start` after one `torch.optim.SGD` step at `lr = 0.1` on the mean squared error of
`nn.Linear(3, 1)`. -/
def sgdStep : TorchLean.LinearRegression Float 3 :=
  { weight := [0.5877425, -0.98696, 1.95155125], bias := 0.298 }

/-- `sklearn.linear_model.LinearRegression`'s fit, and its mean squared error. -/
def olsFit : TorchLean.LinearRegression Float 3 :=
  { weight := [1.498299321042382, -2.0281606149023528, 0.041743416082841565]
    bias := 0.2762336136035228 }
/-- The mean squared error of `olsFit`. -/
def olsMSE : Float := 0.00277944559369939

/-- `Ridge(alpha=0.8)`'s fit, our `l2 = 0.8 / 8 = 0.1`, and our objective there. -/
def ridgeFit : TorchLean.LinearRegression Float 3 :=
  { weight := [1.188846764361097, -1.3804386513483407, 0.44301421213035513]
    bias := 0.3465434798019611 }
/-- Our ridge objective at `ridgeFit`. -/
def ridgeObjective : Float := 0.46272869863438576

/-- `Lasso(alpha=0.1)`'s fit, our `l1 = 0.2`, whose third coefficient is exactly zero. -/
def lassoFit : TorchLean.LinearRegression Float 3 :=
  { weight := [1.374499301686836, -1.7220618805346415, 0.0]
    bias := 0.28311051436628554 }
/-- Our lasso objective at `lassoFit`. -/
def lassoObjective : Float := 0.6689196910023721

/-- `ElasticNet(alpha=0.1, l1_ratio=0.5)`'s fit, our `l1 = 0.1`, `l2 = 0.05`. -/
def elasticNetFit : TorchLean.LinearRegression Float 3 :=
  { weight := [1.2576150528426662, -1.5052228561804541, 0.27433183012492374]
    bias := 0.3226287271642451 }
/-- Our elastic-net objective at `elasticNetFit`. -/
def elasticNetObjective : Float := 0.5804765522071104

end Reference

/-- The arguments of `LinearRegression.objectiveProgram`: `start`, the data, `l1 = 0.2` and
`l2 = 0.1`. -/
def arguments :
    TensorPack Float argumentShapes :=
  .cons start.weight <| .cons (Tensor.scalar start.bias) <| .cons input <| .cons target <|
    .cons (Tensor.scalar 0.2) <| .cons (Tensor.scalar 0.1) .nil

/-- `LinearRegression.objective` in the pure interpreter, at a pack of arguments. -/
def objectiveAt :
    TensorPack Float argumentShapes →
    Float
  | .cons w (.cons b (.cons x (.cons y (.cons l1 (.cons l2 .nil))))) =>
      (Id.run (TorchLean.LinearRegression.objective (m := Id) (α := Float) w b x y (some l1)
        (some l2))).item

/-- The values at `start` agree with NumPy and scikit-learn within `1e-12`, in the pure interpreter
and on the typed graph. -/
def checkForward : IO Unit := do
  assertTensorApprox "LinearRegression.forward" (start.forward (batchShape := [8]) input)
    predictions 1e-12
  assertTensorApprox "LinearRegression.predictions"
    (Id.run (TorchLean.LinearRegression.predictions (m := Id) (α := Float) start.weight
      (Tensor.scalar start.bias) input)) predictions 1e-12
  let close (label : String) (x y : Float) :=
    Harness.assertApprox s!"LinearRegression {label}" x y 1e-12
  close "loss" (start.loss input target).item mse
  close "objective" (start.loss input target 0.2 0.1).item objectiveValue
  close "ridge loss" (start.loss input target (l2 := 0.1)).item (mse + 0.1 * l2Norm)
  close "lasso loss" (start.loss input target (l1 := 0.2)).item (mse + 0.2 * l1Norm)
  -- sklearn's elastic net at `alpha = 0.1, l1_ratio = 0.5` is `l1 = 0.1`, `l2 = 0.05`.
  close "elastic-net loss" (start.loss input target 0.1 0.05).item
    (mse + 0.1 * l1Norm + 0.05 * l2Norm)
  close "rSquared" (start.rSquared input target (by decide)).item rSquared
  let (value, _) ← start.objectiveGrad input target 0.2 0.1
  close "objectiveGrad value" value.item objectiveValue

/-- `forward` at the batch shapes `[8]`, `[2, 4]` and `[]` gives every row of `input` equal values,
under `Float` equality, at which `-0` and `0` agree. -/
def checkForwardShapes : IO Unit := do
  let flat := (start.forward (batchShape := [8]) input).toArray
  let grid := (start.forward (batchShape := [2, 4]) (input.reshape [2, 4, 3] (by decide))).toArray
  unless grid == flat do
    throw <| IO.userError s!"LinearRegression.forward at [2, 4]: {grid}, at [8]: {flat}"
  for i in List.finRange 8 do
    let row := Tensor.unstack input i
    let single := (start.forward (batchShape := []) row).item
    unless single == flat[i.val]! do
      throw <| IO.userError s!"LinearRegression.forward of row {i}: {single} at [], {flat[i.val]!} \
        at [8]"

/-- The tape's gradient of the objective at `start` with respect to all six arguments agrees with
PyTorch within `1e-12` and with central differences at step `1e-6` within `1e-8`. -/
def checkGradients : IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 3)
    (inputShapes := TorchLean.LinearRegression.inputShapes 8 3)
    (TorchLean.LinearRegression.objectiveProgram 8 3)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  Harness.assertApprox "LinearRegression objective on the graph" value.item objectiveValue 1e-12
  assertPackApprox "LinearRegression gradient vs PyTorch" 1e-12 gradients torchGradient 0
  checkPack "LinearRegression gradient vs central differences" 1e-6 1e-8 objectiveAt arguments
    gradients 0
  let (_, modelGradient) ← start.objectiveGrad input target 0.2 0.1
  let .cons weight (.cons bias _) := torchGradient
  assertTensorApprox "objectiveGrad weight" modelGradient.weight weight 1e-12
  Harness.assertApprox "objectiveGrad bias" modelGradient.bias bias.item 1e-12

/-- `predictions` as a program of the weight, the bias and a one-row input. -/
def rowProgram :
    ∀ {β : Type}, [Storage β] → [Context β] → Program β ([[3], Shape.scalar] ++ [[1, 3]]) [1] :=
  fun {β} _ _ {m} _ _ => fun weight bias row =>
    TorchLean.LinearRegression.predictions (α := β) (m := m) weight bias row

/-- `vjpOp`'s backward pass at the first row and upstream `1.7` is the tape's input gradient of the
prediction, within `1e-15`: both are the products `1.7 * w_i`. -/
def checkVJPOp : IO Unit := do
  let row : Tensor Float [1, 3] := [[0.13, -0.13, 0.64]]
  let graph ← Program.lowerToTypedGraph (α := Float) (paramShapes := [[3], .scalar])
    (inputShapes := [[1, 3]]) rowProgram
  let (gradients, _) ← IO.ofExcept
    (graph.vjpChecked (.cons start.weight (.cons (Tensor.scalar start.bias) (.cons row .nil))) ()
      ([1.7] : Tensor Float [1]))
  let .cons _ (.cons _ (.cons rowGradient .nil)) := gradients
  assertTensorApprox "LinearRegression.vjpOp backward"
    (start.vjpOp.backward (Tensor.unstack row 0) (Tensor.scalar 1.7)) (Tensor.unstack rowGradient 0)
    1e-15

/-- One `trainStep` at `lr = 0.1` is PyTorch's SGD step within `1e-12`. On the one row of the
docstring, prediction `3` and target `1`, the bias drops by exactly `4 * lr`. -/
def checkSGDStep : IO Unit := do
  let (_, stepped) ← start.trainStep input target 0.1
  assertTensorApprox "trainStep weight vs torch.optim.SGD" stepped.weight sgdStep.weight 1e-12
  Harness.assertApprox "trainStep bias vs torch.optim.SGD" stepped.bias sgdStep.bias 1e-12
  let one : TorchLean.LinearRegression Float 1 := { weight := [2.0], bias := 1 }
  let (_, after) ← one.trainStep [[1.0]] [1.0] 0.125
  Harness.assertApprox "trainStep bias on one row" after.bias (1 - 4 * 0.125) 0

/-- The gradient vanishes within `1e-12` at scikit-learn's least-squares and ridge fits, and a
`proximalStep` at `lr = 0.25` moves scikit-learn's lasso and elastic-net fits by at most `1e-12`,
keeping the lasso's zero coefficient exactly zero. -/
def checkMinimizers : IO Unit := do
  let zero : TorchLean.LinearRegression Float 3 := { weight := [0, 0, 0], bias := 0 }
  let (_, ols) ← olsFit.objectiveGrad input target
  assertTensorApprox "least-squares gradient at sklearn's fit" ols.weight zero.weight 1e-12
  Harness.assertApprox "least-squares bias gradient at sklearn's fit" ols.bias zero.bias 1e-12
  let (_, ridge) ← ridgeFit.objectiveGrad input target 0 0.1
  assertTensorApprox "ridge gradient at sklearn's fit" ridge.weight zero.weight 1e-12
  Harness.assertApprox "ridge bias gradient at sklearn's fit" ridge.bias zero.bias 1e-12
  let (_, lasso) ← lassoFit.proximalStep input target 0.25 0.2
  assertTensorApprox "proximalStep at sklearn's lasso fit" lasso.weight lassoFit.weight 1e-12
  Harness.assertApprox "proximalStep bias at sklearn's lasso fit" lasso.bias lassoFit.bias 1e-12
  unless lasso.weight.toArray[2]! == 0 do
    throw <| IO.userError "proximalStep moved the zero lasso coefficient off zero"
  let (_, elasticNet) ← elasticNetFit.proximalStep input target 0.25 0.1 0.05
  assertTensorApprox "proximalStep at sklearn's elastic-net fit" elasticNet.weight
    elasticNetFit.weight 1e-12
  Harness.assertApprox "proximalStep bias at sklearn's elastic-net fit" elasticNet.bias
    elasticNetFit.bias 1e-12

/-- Apply `step` `steps` times from `model`, throwing if an objective it reports exceeds the one
before by more than `1e-14`. Returns the first objective and the final model. -/
def descend {inDim : Nat} (label : String)
    (step : TorchLean.LinearRegression Float inDim →
      IO (Tensor Float .scalar × TorchLean.LinearRegression Float inDim))
    (steps : Nat) (model : TorchLean.LinearRegression Float inDim) :
    IO (Float × TorchLean.LinearRegression Float inDim) := do
  let (first, next) ← step model
  let mut previous := first.item
  let mut model := next
  for _ in [1:steps] do
    let (value, next) ← step model
    if value.item > previous + 1e-14 then
      throw <| IO.userError s!"{label}: the objective rose from {previous} to {value.item}"
    previous := value.item
    model := next
  pure (first.item, model)

/-- Throw unless `final < initial / 2`, `final < floor + 1e-9`, and the parameters of `model` are
within `1e-6` of `fit`. -/
def assertTrained {inDim : Nat} (label : String) (initial final floor : Float)
    (model fit : TorchLean.LinearRegression Float inDim) : IO Unit := do
  unless final < initial / 2 do
    throw <| IO.userError s!"{label}: final objective {final} is not below half of {initial}"
  unless final < floor + 1e-9 do
    throw <| IO.userError s!"{label}: final objective {final} is not within 1e-9 of {floor}"
  assertTensorApprox s!"{label} weight" model.weight fit.weight 1e-6
  Harness.assertApprox s!"{label} bias" model.bias fit.bias 1e-6

/-- 300 steps at `lr = 0.25` from `start` fit least squares, ridge at `l2 = 0.1`, lasso at
`l1 = 0.2` and elastic net at `l1 = 0.1`, `l2 = 0.05` as scikit-learn does, the lasso with its third
coefficient exactly zero, and the least-squares fit explains more than 99% of the variance. -/
def checkTraining : IO Unit := do
  let (initial, ols) ← descend "least squares" (·.trainStep input target 0.25) 300 start
  assertTrained "least squares" initial (ols.loss input target).item olsMSE ols olsFit
  let r2 := (ols.rSquared input target (by decide)).item
  unless r2 > 0.99 do
    throw <| IO.userError s!"least squares: R² {r2} is not above 0.99"
  let (initial, ridge) ← descend "ridge" (·.trainStep input target 0.25 0.1) 300 start
  assertTrained "ridge" initial (ridge.loss input target (l2 := 0.1)).item ridgeObjective ridge
    ridgeFit
  let (initial, lasso) ← descend "lasso" (·.proximalStep input target 0.25 0.2) 300 start
  assertTrained "lasso" initial (lasso.loss input target (l1 := 0.2)).item lassoObjective lasso
    lassoFit
  unless lasso.weight.toArray[2]! == 0 do
    throw <| IO.userError "lasso: the third coefficient is not exactly zero"
  let (initial, elasticNet) ←
    descend "elastic net" (·.proximalStep input target 0.25 0.1 0.05) 300 start
  assertTrained "elastic net" initial (elasticNet.loss input target 0.1 0.05).item
    elasticNetObjective elasticNet elasticNetFit

/-- `start` lifted to nested dual numbers, with zero derivative coefficients. -/
def liftModel {inDim : Nat} (n : Nat) (model : TorchLean.LinearRegression Float inDim) :
    TorchLean.LinearRegression (Dual.Nested Float n) inDim :=
  { weight := Tensor.map (Dual.Nested.ofPrimal n) model.weight
    bias := Dual.Nested.ofPrimal n model.bias }

/-- `polynomialForward` of a model on nine features at three coordinates, at any scalar. -/
def polynomialValue {γ : Type} [Storage γ] [Context γ]
    (model : TorchLean.LinearRegression γ (3 * 3)) (x : Tensor γ [3]) : γ :=
  (TorchLean.LinearRegression.polynomialForward model x).item

/-- The features of `(-1.5, 0, 0.5)` to degree three are NumPy's powers exactly. Along each
coordinate, the first and second derivatives of `polynomialForward` on nested dual numbers are the
closed forms `Σ_k k w_k x^(k-1)` and `Σ_k k (k-1) w_k x^(k-2)` within `1e-12`, at zero too, and the
first is the central difference at step `1e-6` within `1e-8`: the forward pass is a cubic, whose
difference is off by `h² w₃`, and its rounding near `5` divided by `2e-6` is below `1e-9`. -/
def checkPolynomialFeatures : IO Unit := do
  let x : Tensor Float [3] := [-1.5, 0.0, 0.5]
  assertTensorApprox "polynomialFeatures" (TorchLean.LinearRegression.polynomialFeatures 3 x)
    [-1.5, 0.0, 0.5, 2.25, 0.0, 0.25, -3.375, 0.0, 0.125] 0
  let model : TorchLean.LinearRegression Float (3 * 3) :=
    { weight := [0.5, -1.0, 2.0, 0.25, 1.5, -0.75, 1.0, -2.0, 0.5], bias := 0.75 }
  let gradient : Array Float := #[6.5, -1.0, 1.625]
  let curvature : Array Float := #[-8.5, 3.0, 0.0]
  for i in [0:3] do
    let direction : Tensor Float [3] := Tensor.ofFlatFn fun j => if j.val = i then 1 else 0
    let first := polynomialValue (liftModel 1 model)
      (Dual.Nested.seedTensor (n := 1) (fun _ => direction) x)
    Harness.assertApprox s!"polynomialForward d/dx{i}" (Dual.Nested.tangent first)
      gradient[i]! 1e-12
    let second := polynomialValue (liftModel 2 model)
      (Dual.Nested.seedTensor (n := 2) (fun _ => direction) x)
    Harness.assertApprox s!"polynomialForward d²/dx{i}²" (Dual.Nested.tangent second)
      curvature[i]! 1e-12
    let valueAt (h : Float) := polynomialValue model (bump x i h)
    Harness.assertApprox s!"polynomialForward central difference {i}"
      ((valueAt 1e-6 - valueAt (-1e-6)) / 2e-6) gradient[i]! 1e-8

/-- From zero, 300 steps at `lr = 0.4` on the features `x, x²` of nine points of `[-1, 1]` fit the
noiseless `1 - 2 x + 3 x²`: the objective falls below half its start and below `1e-20`, and the
coefficients and the bias are within `1e-9` of `-2, 3, 1`. The Hessian's eigenvalues lie in
`[0.224, 2.391]`, so the error shrinks by `1 - 0.4 * 0.224` per step, to `6e-13` of its start. -/
def checkPolynomialFit : IO Unit := do
  let xs : Tensor Float [9, 1] :=
    [[-1.0], [-0.75], [-0.5], [-0.25], [0.0], [0.25], [0.5], [0.75], [1.0]]
  let ys : Tensor Float [9] := [6.0, 4.1875, 2.75, 1.6875, 1.0, 0.6875, 0.75, 1.1875, 2.0]
  let features : Tensor Float [9, 1 * 2] :=
    Tensor.mapLeading [9] (TorchLean.LinearRegression.polynomialFeatures 2) xs
  let zero : TorchLean.LinearRegression Float (1 * 2) :=
    { weight := [0, 0], bias := 0 }
  let (initial, fit) ← descend "polynomial" (·.trainStep features ys 0.4) 300 zero
  let final := (fit.loss features ys).item
  unless final < initial / 2 && final < 1e-20 do
    throw <| IO.userError s!"polynomial fit: objective {final} from {initial} is not below 1e-20"
  assertTensorApprox "polynomial coefficients" fit.weight [-2.0, 3.0] 1e-9
  Harness.assertApprox "polynomial bias" fit.bias 1 1e-9

/-- `RidgeRegression1D.Sample.wHat`, the binary32 fit of `(1, 2), (3, 4)` at `λ = 1`, has the bits
`1066751317` that PyTorch's float32 `(x @ y) / (x @ x + 2)` gives. Over `Float`, the weight
gradient of `objective` with `l2 = 1` and no bias at the closed form `RidgeRegression1D.fit` is
zero within `1e-14`, a few ulps of its terms near `2`: the closed form solves the normal equation
`Σ x (w x - y) + N λ w = 0`. The pairs are built with `Tensor.ofFn` and read with `getScalar`:
`replaceAt` at index `1` with `(5, 6)` keeps `(1, 2)` and reads `(5, 6)` there, `removeAt` at index
`0` leaves `(3, 4)`, and the fit of the replaced pairs is `32 / 28` rounded once, since its sums
`32` and `26 + 2` are exact. -/
def checkRidge1D : IO Unit := do
  let bits := FloatLib.Floats.ExecFloat.Binary.toBits32
    TorchLeanExamples.DeepDives.Stability.RidgeRegression1D.Sample.wHat
  unless bits == 1066751317 do
    throw <| IO.userError s!"RidgeRegression1D.Sample.wHat has bits {bits}, not 1066751317"
  let pairs : TorchLean.LearningTheory.Dataset 2 (Float × Float) :=
    Tensor.ofFn fun i => if i.val = 0 then (1, 2) else (3, 4)
  let w := TorchLeanExamples.DeepDives.Stability.RidgeRegression1D.fit (n := 1) (1 : Float) pairs
  let model : TorchLean.LinearRegression Float 1 := { weight := [w], bias := 0 }
  let (_, gradient) ← model.objectiveGrad [[1.0], [3.0]] [2.0, 4.0] 0 1
  Harness.assertApprox "ridge 1D weight gradient at the closed form" gradient.weight.toArray[0]! 0
    1e-14
  let replaced := TorchLean.LearningTheory.Dataset.replaceAt pairs 1 (5, 6)
  unless (replaced.getScalar 0, replaced.getScalar 1) == ((1, 2), (5, 6)) do
    throw <| IO.userError "replaceAt does not replace exactly the pair at index 1"
  let dropped := TorchLean.LearningTheory.Dataset.removeAt (n := 1) pairs 0
  unless dropped.getScalar 0 == (3, 4) do
    throw <| IO.userError "removeAt does not drop exactly the pair at index 0"
  let refit := TorchLeanExamples.DeepDives.Stability.RidgeRegression1D.fit (n := 1) (1 : Float)
    replaced
  unless refit.toBits == (32 / 28 : Float).toBits do
    throw <| IO.userError s!"ridge 1D fit of the replaced pairs is {refit}, not 32 / 28"

/-- A weight of `2 ^ 600`, whose square overflows to `∞` in `Float`, at the input `0` and the
target `0`: the mean squared error is `0`, and `loss` and `objectiveGrad` with both coefficients
zero are `0` with a zero gradient, not the `0 · ∞ = NaN` of a ridge branch. -/
def checkZeroPenalties : IO Unit := do
  let model : TorchLean.LinearRegression Float 1 :=
    { weight := [Float.scaleB 1 600], bias := 0 }
  let x : Tensor Float [1, 1] := [[0]]
  let y : Tensor Float [1] := [0]
  let value := (model.loss x y).item
  unless value == 0 do
    throw <| IO.userError s!"loss at the weight 2^600 without penalties: {value}, not 0"
  let (value, gradient) ← model.objectiveGrad x y
  unless value.item == 0 && gradient.weight.toArray == #[0] && gradient.bias == 0 do
    throw <| IO.userError s!"objectiveGrad at the weight 2^600 without penalties: {value.item}, \
      gradient {gradient.weight.toArray} and {gradient.bias}, not 0"

/-- At the input `0` and the target `0`, where the mean squared error is `0`: the weights
`(2^600, -2^600)` at `l2 = 2^-1000`, whose penalty is `2^201`, and the weights `(M, M)` of the
largest finite `Float` at `l1 = 1/2`, whose penalty is `M`. `loss` and `objectiveGrad` give these
values and the weight gradients `(2^-399, -2^-399)` and `(1/2, 1/2)` exactly, with a zero bias
gradient, though `Σ_i w_i^2` and `Σ_i |w_i|` overflow. -/
def checkLargeWeights : IO Unit := do
  let big : Float := Float.ofBits 0x7FEFFFFFFFFFFFFF
  let x : Tensor Float [1, 2] := [[0, 0]]
  let y : Tensor Float [1] := [0]
  let cases : List (String × Tensor Float [2] × Float × Float × Float × Array Float) :=
    [ ("the weights 2^600, -2^600 at l2 = 2^-1000", [Float.scaleB 1 600, -Float.scaleB 1 600], 0,
        Float.scaleB 1 (-1000), Float.scaleB 1 201,
        #[Float.scaleB 1 (-399), -Float.scaleB 1 (-399)])
    , ("the weights M, M at l1 = 1/2", [big, big], 0.5, 0, big, #[0.5, 0.5]) ]
  for (label, weight, l1, l2, value, weightGradient) in cases do
    let model : TorchLean.LinearRegression Float 2 := { weight, bias := 0 }
    let loss := (model.loss x y l1 l2).item
    let (graphValue, gradient) ← model.objectiveGrad x y l1 l2
    unless loss == value && graphValue.item == value &&
        gradient.weight.toArray == weightGradient && gradient.bias == 0 do
      throw <| IO.userError s!"LinearRegression at {label}: objective {loss} ({graphValue.item} on \
        the graph), gradients {gradient.weight.toArray} and {gradient.bias}, expected \
        {value}, {weightGradient} and 0"

/-- Run every check. -/
def run : IO Unit := do
  checkForward
  checkForwardShapes
  checkGradients
  checkVJPOp
  checkSGDStep
  checkMinimizers
  checkTraining
  checkPolynomialFeatures
  checkPolynomialFit
  checkRidge1D
  checkZeroPenalties
  checkLargeWeights
  IO.println "linear regression: values, tape gradients, fits and training: ok"

end TorchLeanTest.Models.LinearRegression

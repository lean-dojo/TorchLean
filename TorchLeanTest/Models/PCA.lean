/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.PCA
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient

/-!
# PCA: the leading component, the transforms and the tape gradients

`TorchLean.PCA` on ten rows over three features against scikit-learn's `PCA` and PyTorch, with
data and expected values from `scripts/checks/classical_reference.py pca`, run with NumPy 2.5.0,
scikit-learn 1.7.2 and PyTorch 2.13.0 on `numpy.random.default_rng(15)`. The rows lie along
`(2, 1, -0.5)` with noise of scale `0.3`, so the covariance has eigenvalues `7.774`, `0.117` and
`0.032`: the second is `1.5%` of the first, and thirty steps of power iteration shrink the error
of the direction below `0.015³⁰`, far below rounding.

* Fit: `fitLeadingComponent` at thirty iterations gives scikit-learn's mean within `1e-15`, its
  first component and explained variance within `1e-12`, with the sign rule (first coordinate
  positive) and the divisor `n - 1`; the data negated give the same component; on `-1, 0, 1` the
  variance is `1`, and constant rows give variance `0`.
* Forward: the transform, the inverse transform and the per-row reconstruction errors of the fit
  are scikit-learn's within `1e-12`, and so are the transform and the cumulative explained variance
  of scikit-learn's two components; three orthonormal components reconstruct every row within
  `1e-14`, and the projections and reconstructions of a `[2, 5]` grid of the rows are the `[10]`
  batch's bit for bit.
* Learning: the summed reconstruction error of the fit is `9 (λ₂ + λ₃) = 1.341` within `1e-12`,
  below half the error `71.31` of no component and below `1.5`, and it does not rise with the
  iteration count `0, 1, 2, 4, 30`: the Rayleigh quotient of power iteration on a positive
  semidefinite matrix does not fall.
* Gradients: at a fixed model of two components, the tape's gradients of `squaredError` with
  respect to the components, the mean and the input agree with PyTorch's float64 autograd within
  `1e-12` and with central differences at step `1e-6` within `1e-8` (the error is a quartic in the
  components with coefficients below `100`, so the truncation `M h² / 6` is below `1e-10`). The
  tape's VJP of `project` at an upstream `g` is PyTorch's within `1e-12`, and it is the outer
  product `g ⊗ (x - mean)`, `-componentsᵀ g` and `componentsᵀ g` within `1e-15`.
* Training: 300 steps of gradient descent at `lr = 0.02` on the mean reconstruction error of one
  component, from a seeded start, the mean fixed at the data mean, take the loss from `1.872` to
  `0.1341`, below half and below `0.14`, within `1e-12` of the optimum `0.9 (λ₂ + λ₃)` and of
  PyTorch's run, never rising by more than `1e-14`, and end within `1e-9` of minus the leading
  component.
-/

@[expose] public section

namespace TorchLeanTest.Models.PCA

open TorchLean
open TorchLeanTest.Harness.Gradient

/-! The data and the values that `classical_reference.py pca` prints. -/

section Reference

/-- Ten rows along `(2, 1, -0.5)` plus noise, offset by `(1, -0.5, 0.2)`, rounded to two
decimals. -/
def input : Tensor Float [10, 3] :=
  [[-1.64, -2.09, 0.98], [-0.81, -1.34, 1.09], [1.95, 0.39, 0.19], [-0.1, -1.48, -0.01],
    [2.11, 0.23, 0.37], [2.43, 0.33, -0.45], [-2.01, -2.63, 1.14], [2.82, 0.5, -0.17],
    [-0.09, -1.49, 0.95], [5.42, 1.74, -1.04]]

/-- scikit-learn's `mean_`. -/
def mean : Tensor Float [3] := [1.008, -0.5839999999999999, 0.30500000000000005]

/-- scikit-learn's `explained_variance_`, the covariance eigenvalues with divisor `n - 1`. -/
def explainedVariances : Tensor Float [3] :=
  [7.774310899257973, 0.11663806376056958, 0.03238992587034495]

/-- scikit-learn's `components_`, the first one with a positive first coordinate. -/
def components : Tensor Float [3, 3] :=
  [[0.8337825928352796, 0.49691937866719715, -0.24057788549632972],
    [-0.033649652610894226, 0.48068590155032087, 0.8762469771302618],
    [-0.5510665012174527, 0.7225041142829305, -0.41750870180176297]]

/-- `PCA(n_components=1).transform`. -/
def leadingTransform : Tensor Float [10, 1] :=
  [[-3.1186069628106416], [-2.080341444161558], [1.297089134104761], [-1.2932888422159547],
    [1.307683228982315], [1.821459462663315], [-3.7339354483193947], [2.1637491603035244],
    [-1.5208749801507504], [5.157066691604384]]

/-- `PCA(n_components=1).inverse_transform` of the transform. -/
def leadingInverse : Tensor Float [10, 3] :=
  [[-1.592240199486413, -2.1336962342670587, 1.0552678688071153],
    [-0.7265524832957138, -1.617761977848381, 0.8054841457467685],
    [2.0894903413723354, 0.06054872659531085, -0.007050961183188653],
    [-0.0703217241477554, -1.2266602879111708, 0.6161366949963109],
    [2.0983235132680855, 0.06581313763940622, -0.009599666127578066],
    [2.526701193523774, 0.32111850445414136, -0.13320286604482118],
    [-2.1052903795793063, -2.4394648829622954, 1.2033022947364698],
    [2.8120963851230316, 0.491208888329697, -0.21555019773028083],
    [-0.2600790843283969, -1.3397522501669965, 0.67088888682894],
    [5.30787243755036, 1.9786463761373485, -0.9356762000297353]]

/-- The squared reconstruction error of each row. -/
def leadingErrors : Tensor Float [10] :=
  [0.009855611508984423, 0.16506447570380267, 0.16682477818736044, 0.45710897059971606,
    0.17118957263838588, 0.10979042587426897, 0.04939106778384299, 0.0022145712857908513,
    0.12940429475145498, 0.08040813834462253]

/-- `9 (λ₂ + λ₃)`, the summed error of the leading component. -/
def residualVarianceTimesNine : Float := 1.3412519066782307

/-- `9 (λ₁ + λ₂ + λ₃)`, the summed error of no component. -/
def totalVarianceTimesNine : Float := 71.31004999999999

/-- `PCA(n_components=2).transform`. -/
def twoTransform : Tensor Float [10, 2] :=
  [[-3.1186069628106416, -0.043341978058208705], [-2.080341444161558, 0.3856304039218185],
    [1.297089134104761, 0.3357216929805699], [-1.2932888422159547, -0.6694285504922493],
    [1.307683228982315, 0.41115246019822266], [1.821459462663315, -0.2700693597290461],
    [-3.7339354483193947, -0.15026247708850926], [2.1637491603035244, 0.043873032612733016],
    [-1.5208749801507504, 0.16662519201118983], [5.157066691604384, -0.2099004163565219]]

/-- `numpy.cumsum` of its `explained_variance_`. -/
def twoCumulative : Tensor Float [2] := [7.774310899257973, 7.890948963018542]

/-- A fixed model of two components away from any fit, at the first row. -/
def fixed : TorchLean.PCA Float 3 2 :=
  { components := [[0.6, 0.3, -0.2], [0.1, -0.5, 0.7]], mean := [0.9, -0.4, 0.3],
    explainedVariance := [0, 0] }

/-- The upstream gradient of the projection. -/
def upstream : Tensor Float [2] := [0.7, -1.3]

/-- The squared reconstruction error of `fixed` at the first row. -/
def fixedError : Float := 2.3198033000000007

/-- The projection of the first row by `fixed`. -/
def fixedProjection : Tensor Float [2] := [-2.167, 1.067]

/-- PyTorch's float64 gradients of the error of `fixed` with respect to the components, the mean
and the input. -/
def torchGradient : TensorPack Float (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) :=
  .cons [[-10.203311800000002, -5.100726400000001, -0.9990265999999994],
      [1.6965982000000008, 0.29764680000000043, 1.3826977999999996]] <|
  .cons [1.6149560000000003, 0.728604, 1.02018] <|
  .cons [-1.6149560000000003, -0.728604, -1.02018] .nil

/-- PyTorch's float64 gradients of `⟪upstream, projection⟫`. -/
def torchProjectGradient : TensorPack Float (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) :=
  .cons [[-1.7779999999999998, -1.1829999999999998, 0.4759999999999999],
      [3.302, 2.197, -0.8839999999999999]] <|
  .cons [-0.29, -0.86, 1.05] <|
  .cons [0.29, 0.86, -1.05] .nil

/-- The seeded start of the descent, `0.5 * normal(size=(1, 3))`. -/
def descentStart : Tensor Float [1, 3] :=
  [[-0.8021377697540195, -0.8150789928614481, -0.1042093124664086]]

/-- PyTorch's mean reconstruction error at the start and after 300 steps. -/
def descentLosses : Float × Float := (1.8721887022061154, 0.1341251906678229)

/-- PyTorch's component after 300 steps. -/
def descentEnd : Tensor Float [1, 3] :=
  [[-0.8337825928352793, -0.4969193786671975, 0.2405778854963297]]

/-- The optimum `0.9 (λ₂ + λ₃)` of the mean error of one component. -/
def descentOptimum : Float := 0.13412519066782308

end Reference

/-- The rows of the data. -/
def rows : List (Tensor Float [3]) := (List.finRange 10).map (Tensor.unstack input)

/-- The leading component fitted with `iterations` steps of power iteration. -/
def fitted (iterations : Nat) (data : Tensor Float [10, 3] := input) : TorchLean.PCA Float 3 1 :=
  TorchLean.PCA.fitLeadingComponent data iterations (by decide) (by decide)

/-- The summed reconstruction error of a model over the rows. -/
def totalError {k : Nat} (model : TorchLean.PCA Float 3 k) : Float :=
  rows.foldl (fun acc row => acc + model.reconstructionError row) 0

/-- The first `k` of scikit-learn's components, with its mean. -/
def leading (k : Nat) (hk : k ≤ 3) : TorchLean.PCA Float 3 k :=
  { components := Tensor.ofFlatFn fun i => components.toArray[i.val]!, mean,
    explainedVariance := Tensor.ofFn fun i => explainedVariances.getScalar (i.castLE hk) }

/-- The fit is scikit-learn's leading component, its transforms are scikit-learn's, its
reconstruction error is `9 (λ₂ + λ₃)`, below half that of no component, and it does not rise with
the iteration count. -/
def checkFit : IO Unit := do
  let fit := fitted 30
  assertTensorApprox "PCA mean" fit.mean mean 1e-15
  assertTensorApprox "PCA leading component" (Tensor.unstack fit.components 0)
    (Tensor.unstack components 0) 1e-12
  Harness.assertApprox "PCA explained variance" (fit.explainedVariance.getScalar 0)
    (explainedVariances.getScalar 0) 1e-12
  assertTensorApprox "PCA component of the negated data" (fitted 30 (-input)).components
    fit.components 1e-12
  let batchForward := fit.forward (batchShape := [10]) input
  assertTensorApprox "PCA transform" batchForward leadingTransform 1e-12
  let grid : Tensor Float [2, 5, 3] := Tensor.reshape input [2, 5, 3]
  let gridForward := fit.forward (batchShape := [2, 5]) grid
  unless gridForward.toArray == batchForward.toArray &&
      (fit.inverse gridForward).toArray == (fit.inverse batchForward).toArray do
    throw <| IO.userError "PCA [2, 5] forward and inverse differ from the [10] batch"
  for i in List.finRange 10 do
    let row := Tensor.unstack input i
    assertTensorApprox s!"PCA inverse of row {i}"
      (fit.inverse (fit.forward (batchShape := []) row))
      (Tensor.unstack leadingInverse i) 1e-12
    Harness.assertApprox s!"PCA reconstruction error of row {i}" (fit.reconstructionError row)
      (leadingErrors.getScalar i) 1e-12
  let error := totalError fit
  Harness.assertApprox "PCA summed error vs 9 (λ₂ + λ₃)" error residualVarianceTimesNine 1e-12
  unless error < totalVarianceTimesNine / 2 && error < 1.5 do
    throw <| IO.userError s!"PCA: summed error {error} is not below half of 71.31 and 1.5"
  let mut previous := totalError (leading 0 (by decide))
  Harness.assertApprox "PCA error of no component" previous totalVarianceTimesNine 1e-12
  for iterations in [0, 1, 2, 4, 30] do
    let current := totalError (fitted iterations)
    unless current ≤ previous + 1e-12 do
      throw <| IO.userError s!"PCA: {iterations} iterations raised the error to {current}"
    previous := current
  let two := leading 2 (by decide)
  assertTensorApprox "PCA transform of two components" (two.forward (batchShape := [10]) input)
    twoTransform 1e-12
  assertTensorApprox "PCA cumulative explained variance" two.cumulativeExplainedVariance
    twoCumulative 1e-15
  let three := leading 3 (by decide)
  for row in rows do
    assertTensorApprox "PCA round trip" (three.inverse (three.forward (batchShape := []) row)) row
      1e-14
  let line : TorchLean.PCA Float 2 1 :=
    TorchLean.PCA.fitLeadingComponent ([[-1, 0], [0, 0], [1, 0]] : Tensor Float [3, 2]) 5
      (by decide) (by decide)
  unless line.explainedVariance.toArray == #[1] && line.components.toArray == #[1, 0] do
    throw <| IO.userError s!"PCA on -1, 0, 1: {line.explainedVariance.toArray}"
  let flat : TorchLean.PCA Float 2 1 :=
    TorchLean.PCA.fitLeadingComponent ([[2, 3], [2, 3], [2, 3]] : Tensor Float [3, 2]) 5
      (by decide) (by decide)
  let direction := flat.components.toArray
  unless flat.explainedVariance.toArray == #[0] &&
      (direction[0]! * direction[0]! + direction[1]! * direction[1]! - 1).abs < 1e-15 do
    throw <| IO.userError s!"PCA on constant rows: {flat.explainedVariance.toArray}, {direction}"

/-- The arguments of `squaredErrorProgram` at `fixed` and the first row. -/
def arguments : TensorPack Float (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) :=
  .cons fixed.components (.cons fixed.mean (.cons (Tensor.unstack input 0) .nil))

/-- `squaredError` in the pure interpreter, at a pack of arguments. -/
def errorAt : TensorPack Float (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) → Float
  | .cons c (.cons μ (.cons x .nil)) =>
    (Id.run (TorchLean.PCA.squaredError (m := Id) (α := Float) c μ x)).item

/-- `project` as a program over the components and the mean followed by the input. -/
def projectProgram : ∀ {β : Type}, [Storage β] → [Context β] →
    Program β (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) [2] :=
  fun {β} _ _ {m} _ _ => fun c μ x => TorchLean.PCA.project (α := β) (m := m) c μ x

/-- The tape's gradients of the reconstruction error and its VJP of the projection agree with
PyTorch, with central differences and with the closed forms. -/
def checkGradients : IO Unit := do
  let x := Tensor.unstack input 0
  assertTensorApprox "PCA.forward of the fixed model" (fixed.forward (batchShape := []) x)
    fixedProjection 1e-14
  Harness.assertApprox "PCA.reconstructionError of the fixed model" (fixed.reconstructionError x)
    fixedError 1e-12
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.PCA.parameterShapes 3 2) (inputShapes := [[3]])
    (TorchLean.PCA.squaredErrorProgram 3 2)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  Harness.assertApprox "PCA error on the graph" value.item fixedError 1e-12
  assertPackApprox "PCA error gradient vs PyTorch" 1e-12 gradients torchGradient 0
  checkPack "PCA error gradient vs central differences" 1e-6 1e-8 errorAt arguments gradients 0
  let projection ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.PCA.parameterShapes 3 2) (inputShapes := [[3]]) projectProgram
  let (vjp, projected) ← IO.ofExcept (projection.vjpChecked arguments () upstream)
  assertTensorApprox "PCA projection on the graph" projected fixedProjection 1e-14
  assertPackApprox "PCA projection VJP vs PyTorch" 1e-12 vjp torchProjectGradient 0
  let centered := x - fixed.mean
  let back : Tensor Float [3] := Tensor.ofFn fun j =>
    (List.finRange 2).foldl (fun acc k =>
      acc + upstream.getScalar k * fixed.components.toArray[k.val * 3 + j.val]!) 0
  let closed : TensorPack Float (TorchLean.PCA.parameterShapes 3 2 ++ [[3]]) :=
    .cons (Tensor.ofFlatFn fun i =>
        upstream.toArray[i.val / 3]! * centered.toArray[i.val % 3]!) <|
      .cons (-back) (.cons back .nil)
  assertPackApprox "PCA projection VJP vs the closed form" 1e-15 vjp closed 0

/-- The mean reconstruction error over the rows of one component at the data mean, and its
gradient with respect to the component from the tape, summed over the rows. -/
def descentGradient (component : Tensor Float [1, 3]) : IO (Float × Tensor Float [1, 3]) := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.PCA.parameterShapes 3 1) (inputShapes := [[3]])
    (TorchLean.PCA.squaredErrorProgram 3 1)
  let mut loss : Float := 0
  let mut gradient := Tensor.zeros (α := Float) [1, 3]
  for row in rows do
    let (gradients, value) ← IO.ofExcept
      (graph.vjpChecked (.cons component (.cons mean (.cons row .nil))) () (Tensor.scalar 1))
    let .cons dComponent _ := gradients
    loss := loss + value.item / 10
    gradient := gradient + Tensor.scale dComponent (1 / 10)
  pure (loss, gradient)

/-- `steps` steps of gradient descent at `lr = 0.02` from `descentStart`, with the loss before each
step and after the last. -/
def descend (steps : Nat) : IO (Array Float × Tensor Float [1, 3]) := do
  let mut component := descentStart
  let mut losses := #[]
  for _ in [0:steps] do
    let (loss, gradient) ← descentGradient component
    losses := losses.push loss
    component := component - Tensor.scale gradient 0.02
  losses := losses.push (← descentGradient component).1
  pure (losses, component)

/-- 300 steps of descent learn minus the leading component and reach the optimum. -/
def checkDescent : IO Unit := do
  let (losses, component) ← descend 300
  let (initial, final) := (losses[0]!, losses.back!)
  Harness.assertApprox "PCA descent: initial loss vs PyTorch" initial descentLosses.1 1e-14
  Harness.assertApprox "PCA descent: final loss vs PyTorch" final descentLosses.2 1e-12
  Harness.assertApprox "PCA descent: final loss vs the optimum" final descentOptimum 1e-12
  unless final < initial / 2 && final < 0.14 do
    throw <| IO.userError s!"PCA descent: loss {final} is not below half of {initial} and 0.14"
  for i in [0:300] do
    unless losses[i + 1]! ≤ losses[i]! + 1e-14 do
      throw <| IO.userError s!"PCA descent: step {i} raised the loss to {losses[i + 1]!}"
  assertTensorApprox "PCA descent vs PyTorch" component descentEnd 1e-9
  assertTensorApprox "PCA descent vs minus the leading component" (-component)
    ((Tensor.unstack components 0).reshape [1, 3]) 1e-9

/-- Run every check. -/
def run : IO Unit := do
  checkFit
  checkGradients
  checkDescent
  IO.println "pca: scikit-learn fit and transforms, tape gradients, descent on the error: ok"

end TorchLeanTest.Models.PCA

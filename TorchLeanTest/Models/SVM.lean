/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual.Nested
public import TorchLean.NN.Models.SVM
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient

/-!
# Support vector machines

`TorchLean.SVM.Linear`, `TorchLean.SVM.KernelMachine` and the kernels of `TorchLean.SVM.Kernel`
against PyTorch and scikit-learn, and the tape's subgradients of both objectives against central
differences. Every expected value comes from `scripts/checks/classical_reference.py svm`, run with
NumPy 2.5.0, scikit-learn 1.7.2 and PyTorch 2.13.0: the linear SVM on `numpy.random.default_rng(5)`
and the kernel machine on `numpy.random.default_rng(6)`. Both take scikit-learn's `C = 10`, which
is `lambda = 1 / (C n)`.

* Forward: at a fixed model the scores and the objective agree with PyTorch within `1e-14`, tens of
  ulps of values below `2`, the decisions and labels of one row and of a `[2, 5]` grid of the rows
  are the `[10]` batch's bit for bit, and a zero decision is labelled `-1`. At `w = 2^700` and
  `lambda = 2^-1000`, where `w²` overflows, the objective is exactly `2^399` and its weight gradient
  exactly `lambda w = 2^-300`. At scikit-learn's `SVC` fit
  the support-vector heuristic marks the rows whose margin by the one-row decision is within `1/10`
  of `1`, and those are `SVC`'s support vectors, rows 1, 2 and 9.
* Kernels: the polynomial kernel of degrees 1 to 3 agrees with scikit-learn's `polynomial_kernel`
  within `1e-15`, and degree 0 is `1`, at NaN too. The RBF kernel and the Gram matrix of twelve rows
  agree with `rbf_kernel` within `5e-15`: scikit-learn expands the squared distance as
  `‖x‖² - 2 x·z + ‖z‖²`, which loses a few ulps of squared norms below `8`. Where the squared
  distance overflows, `x = 2^514` and `z = -2^514` at `gamma = 2^-1031` give `exp(-1/2)` within
  `1e-16`, where the plain formula gives `0`, and `gamma = 0` gives exactly `1`; NaN propagates.
  Dual-number derivatives of the cubic polynomial kernel in `x`, `z` and `c`, and of the RBF kernel
  in `x`, `z` and `gamma`, agree with PyTorch within `1e-15`, tens of ulps of values below `0.33`,
  and with central differences at step `1e-6` within `1e-9`: third derivatives below `5` bound the
  truncation by `1e-12`, and rounding by `5e-11`.
* Gradients: the tape's subgradients of both objectives with respect to every argument agree with
  PyTorch's float64 autograd within `1e-12`, and with central differences at step `1e-6` within
  `1e-8`. Every margin at the fixed models is at least `0.016` from the hinge's kink, so a step of
  `1e-6` stays on one linear piece of the hinge, where the objectives are at most quadratic in each
  argument: the differences are exact up to the rounding of objectives below `1`, which, divided by
  `2e-6`, is below `1e-9`. The kernel machine's gradient with respect to its Gram matrix is the
  closed form `lambda a_i a_j / 2 - [row i inside the margin] y_i a_j / n` within `1e-12`. Its
  gradients with respect to the training rows and `gamma`, on dual numbers through the Gram
  matrix, agree with PyTorch's autograd through its own Gram matrix within `1e-12` and with
  central differences at step `1e-6` within `1e-8`.
* Training: from zero, where the objective is `1`, 300 full-batch subgradient steps of `SVM.fit` at
  `lr = 0.3` take the linear objective below `1/2` and within `1e-3` of `SVC`'s optimum `0.0365`,
  and the accuracy from `3/10` to `1`. With the RBF kernel at `gamma = 1`, 300 steps of
  `KernelMachine.fit` at `lr = 0.3` on the XOR problem take the objective within `5e-3` of `SVC`'s
  optimum `0.0257`, and with the kernel `(x·z + 1)²`, 300 steps at `lr = 0.01` take it within
  `5e-3` of `SVC`'s `0.0061`. Both reach accuracy `1` from `1/2` and label the four corners
  `(±1, ±1)` by the sign of `x₀ x₁`. No objective falls below `SVC`'s optimum by more than `1e-9`.
* Hinge: `Loss.hinge`, which both objectives take at margin `1` and the perceptron at margin `0`,
  is `Tensor.hingeLoss` at margin `1`, and at margin `0` the hinge loss of the scores shifted by
  the labels, bit for bit over eight dyadic scores through both kinks, under both reductions.
  NumPy's run of the same steps ends `5e-4`, `2.4e-3` and `3.1e-3` above the optima, and no margin
  along it comes within `1e-5` of the kink, where rounding could change a subgradient.
* Labels: both fits reject the label `0` and the soft label `0.5` before any step, reporting the
  row of the first invalid label.
-/

@[expose] public section

namespace TorchLeanTest.Models.SVM

open TorchLean
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness (expectOk)

/-! The models, the data and the expected values that `classical_reference.py svm` prints. -/

section Reference

/-- The argument shapes of `SVM.Linear.objectiveProgram` on ten rows of two features: the weight,
the bias, the input, the target and `lambda`. -/
abbrev linearShapes : List Shape :=
  TorchLean.LinearRegression.parameterShapes 2 ++ TorchLean.SVM.Linear.inputShapes 10 2

/-- Ten rows of `normal(size=(10, 2))`, rounded to two decimals. -/
def input : Tensor Float [10, 2] :=
  [[-0.8, -1.32], [-0.25, 0.42], [1.14, 0.11], [-0.55, -0.78], [0.75, 1.63], [0.27, -1.23],
    [-0.96, 1.6], [0.2, -1.73], [-0.08, -1.16], [-0.63, -0.49]]

/-- The side of each row of the line `x₀ - 2 x₁ + 0.3 = 0`, which separates them with margin
`0.65`; three of the ten are `-1`. -/
def target : Tensor Float [10] := [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0]

/-- `1 / (C n)` at `C = 10` on ten rows. -/
def lambda : Float := 1 / 100

/-- The fixed model away from the optimum. -/
def start : TorchLean.SVM.Linear 2 Float := { weight := [0.5, -1.0], bias := 0.1 }

/-- `input @ start.weight + start.bias`, from PyTorch. -/
def scores : Tensor Float [10] :=
  [1.02, -0.44499999999999995, 0.5599999999999999, 0.605, -1.1549999999999998, 1.465, -1.98,
    1.9300000000000002, 1.22, 0.275]

/-- The objective at `start`, from PyTorch. -/
def objectiveValue : Float := 0.21775000000000003

/-- PyTorch's float64 gradients of the objective at `start`, in the order of
`SVM.Linear.objectiveProgram`. -/
def linearTorchGradient : TensorPack Float linearShapes :=
  .cons [-0.015999999999999973, 0.148] <|
  .cons (Tensor.scalar (-0.2)) <|
  .cons [[-0.0, 0.0], [0.05, -0.1], [-0.05, 0.1], [-0.05, 0.1], [0.0, -0.0], [-0.0, 0.0],
    [0.0, -0.0], [-0.0, 0.0], [-0.0, 0.0], [-0.05, 0.1]] <|
  .cons [-0.0, 0.0445, -0.055999999999999994, -0.0605, 0.0, -0.0, 0.0, -0.0, -0.0,
    -0.027500000000000004] <|
  .cons (Tensor.scalar 0.625) .nil

/-- `sklearn.svm.SVC(kernel="linear", C=10, tol=1e-12)`'s fit. -/
def svcFit : TorchLean.SVM.Linear 2 Float :=
  { weight := [0.8678671827143983, -2.560208130101862], bias := 0.2922542410481633 }

/-- The objective at `svcFit`, the minimum within `SVC`'s tolerance. -/
def svcObjective : Float := 0.036539315182101954

/-- The first row of `input`, the first argument of the kernels. -/
def x : Tensor Float [2] := [-0.8, -1.32]

/-- The second row of `input`. -/
def z : Tensor Float [2] := [-0.25, 0.42]

/-- `polynomial_kernel(x, z, degree=d, gamma=1, coef0=0.5)` for `d = 1, 2, 3`, after the closed
form `1` at degree 0. -/
def polynomialValues : Array Float :=
  #[1, 0.1456, 0.02119936, 0.0030866268160000005]

/-- `rbf_kernel(x, z, gamma=0.7)`. -/
def rbfValue : Float := 0.09719169631723741

/-- PyTorch's gradients of `(x·z + c)³` at `c = 0.5`, in `x`, `z` and `c`. -/
def polynomialGradient : Tensor Float [2] × Tensor Float [2] × Float :=
  ([-0.01589952, 0.0267111936],
    [-0.050878464000000005, -0.08394946560000001], 0.06359808)

/-- PyTorch's gradients of `exp(-gamma ‖x - z‖²)` at `gamma = 0.7`, in `x`, `z` and `gamma`. -/
def rbfGradient : Tensor Float [2] × Tensor Float [2] × Float :=
  ([0.07483760616427286, 0.23675897222879047],
    [-0.07483760616427286, -0.23675897222879047], -0.3236580679060325)

/-- `exp(-1/2)`, from NumPy. -/
def rbfOverflow : Float := 0.6065306597126334

/-- The argument shapes of `SVM.KernelMachine.objectiveProgram` on twelve rows: the coefficients,
the bias, the Gram matrix, the target and `lambda`. -/
abbrev machineShapes : List Shape :=
  TorchLean.LinearRegression.parameterShapes 12 ++ TorchLean.SVM.KernelMachine.inputShapes 12

/-- Three rows around each of `(1, 1)`, `(-1, -1)`, `(1, -1)` and `(-1, 1)`, `0.3` times
`normal(size=(12, 2))` away, rounded to two decimals. -/
def points : Tensor Float [12, 2] :=
  [[1.32, 1.53], [0.23, 0.96], [1.3, 1.41], [-0.8, -0.55], [-0.91, -0.83], [-0.95, -1.32],
    [0.75, -0.89], [0.83, -0.62], [1.39, -0.46], [-1.01, 1.42], [-1.27, 0.76], [-0.98, 1.08]]

/-- The sign of `x₀ x₁`: the XOR problem, which no line separates. -/
def labels : Tensor Float [12] := [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]

/-- `1 / (C n)` at `C = 10` on twelve rows. -/
def machineLambda : Float := 1 / 120

/-- `rbf_kernel(points, points, gamma=1)`. -/
def gram : Tensor Float [12, 12] :=
  [[1.0, 0.22024824112705102, 0.9853089816945355, 0.0001476302088107177, 2.6390670511098145e-5,
     1.716196590898037e-6, 0.002067738047182889, 0.007730358806966287, 0.018968036612429934,
     0.0043351459564867235, 0.0006748635740754762, 0.004117537452589961],
    [0.22024824112705102, 1.0, 0.25991516231554684, 0.03540153847645121, 0.011067969198434797,
     0.0013729411712258752, 0.024899688142188667, 0.05747529934971252, 0.03466585785107644,
     0.17391301822769906, 0.1012664618538834, 0.22797940113688203],
    [0.9853089816945355, 0.25991516231554684, 1.0, 0.00026084087784265705, 5.008945755802822e-5,
     3.6697023600149847e-6, 0.0037257019572678675, 0.01301308355918144, 0.03004677334417314,
     0.0048141296890836065, 0.0008872355968887283, 0.004955287949363382],
    [0.0001476302088107177, 0.03540153847645121, 0.00026084087784265705, 1.0, 0.9134743339009531,
     0.5404246821966984, 0.08061262532396914, 0.0698224281936751, 0.008195254596268815,
     0.019742136871492774, 0.14413570894196306, 0.067928472664033],
    [2.6390670511098145e-5, 0.011067969198434797, 5.008945755802822e-5, 0.9134743339009531, 1.0,
     0.7852917297361558, 0.0633424220330963, 0.04634230593474737, 0.004396704482212058,
     0.006266733706661809, 0.0701092878096395, 0.02591327223562617],
    [1.716196590898037e-6, 0.0013729411712258741, 3.6697023600149847e-6, 0.5404246821966983,
     0.7852917297361558, 1.0, 0.04619424757547412, 0.025773717701912162, 0.001998816547122749,
     0.0005469243855083965, 0.01192879564226195, 0.00314827687382326],
    [0.002067738047182889, 0.024899688142188667, 0.0037257019572678675, 0.08061262532396914,
     0.0633424220330963, 0.04619424757547412, 1.0, 0.9237627540453919, 0.5518384161075767,
     0.00021741556276146578, 0.0011105498788165197, 0.001034538340085993],
    [0.007730358806966287, 0.05747529934971252, 0.01301308355918144, 0.0698224281936751,
     0.04634230593474737, 0.025773717701912162, 0.9237627540453919, 1.0, 0.7123399668480729,
     0.0005275852997498966, 0.001810051465736646, 0.002099407745462081],
    [0.018968036612429934, 0.03466585785107644, 0.03004677334417314, 0.008195254596268815,
     0.004396704482212058, 0.001998816547122749, 0.5518384161075767, 0.7123399668480729, 1.0,
     9.193764338607753e-5, 0.00019085434737834756, 0.0003393427158674807],
    [0.0043351459564867235, 0.17391301822769906, 0.0048141296890836065, 0.01974213687149278,
     0.006266733706661809, 0.0005469243855083965, 0.00021741556276146578, 0.0005275852997498966,
     9.193764338607753e-5, 1.0, 0.6045928637287126, 0.8900300969766772],
    [0.0006748635740754762, 0.1012664618538834, 0.0008872355968887283, 0.14413570894196306,
     0.0701092878096395, 0.01192879564226195, 0.0011105498788165206, 0.001810051465736646,
     0.00019085434737834756, 0.6045928637287126, 1.0, 0.8298585619513454],
    [0.004117537452589961, 0.22797940113688203, 0.004955287949363382, 0.067928472664033,
     0.02591327223562617, 0.00314827687382326, 0.001034538340085992, 0.002099407745462081,
     0.0003393427158674807, 0.8900300969766772, 0.8298585619513454, 1.0]]

/-- The fixed machine: coefficients `y / 2` and bias `0.1` on the RBF kernel at `gamma = 1`. Rows
1, 8 and 10 are inside the margin. -/
def machine : TorchLean.SVM.KernelMachine 12 2 Float :=
  { kernel := TorchLean.SVM.Kernel.rbf 1.0, support := points,
    coefficients := Tensor.scale labels 0.5, bias := 0.1 }

/-- The rows of the fixed machine inside the margin. -/
def insideMargin : List Nat := [1, 8, 10]

/-- `gram @ machine.coefficients + machine.bias`, from PyTorch. -/
def machineScores : Tensor Float [12] :=
  [1.183919639723884, 0.5539030628636338, 1.1940482659759424, 1.149636199534677, 1.3467698933808148,
    1.2187519801384643, -1.0285606254277269, -1.1101912859291092, -0.9832645371144991,
    -1.0429209051871775, -0.9542802639766387, -1.09465984970856]

/-- The objective of the fixed machine, from PyTorch. -/
def machineObjective : Float := 0.06917289989743805

/-- PyTorch's float64 gradients of the objective of the fixed machine with respect to the
coefficients, the bias, the target and `lambda`. -/
def machineTorchGradient : Tensor Float [12] × Float × Tensor Float [12] × Float :=
  ([-0.0076844480806797675, -0.06822311450072305, -0.009964693898074226, 0.01849108708460403,
    0.015676251035958187, 0.010369155752667104, 0.034599434608452655, 0.044637965864265494,
    0.07143321189873766, 0.026373307718806818, 0.06612469717465258, 0.040229376546622904],
    0.08333333333333333,
    [-0.0, -0.04615858857196948, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.08193871142620826, 0.0,
      0.07952335533138655, 0.0],
    3.2152266272402823)

/-- PyTorch's gradient of the same objective with respect to the training rows, through its Gram
matrix `exp(-gamma Σ_k (x_ik - x_jk)²)`. -/
def rowGradient : Tensor Float [12, 2] :=
  [[0.018990893066830463, 0.006514901527662251], [-0.09031378783814419, -0.026777120114021887],
    [0.022257312328383662, 0.005408049208839711], [-0.008508365565178746, 0.007489502019630669],
    [-0.002671863040089599, 0.006558822055645561], [-0.00010930702242333988, 0.0049941089615513036],
    [-0.027235883636738126, -0.014337807075334356], [-0.03337727895399357, -0.003135358970753771],
    [0.05025844076065966, 0.04282789365524272], [0.02950797726558383, 0.024228133400295757],
    [0.0006082318545936223, -0.07459181165728225], [0.04059363078051632, 0.020820686988524288]]

/-- PyTorch's gradient of the same objective with respect to `gamma`. -/
def gammaGradient : Float := -0.0175598763190858

/-- `SVC(kernel="rbf", gamma=1, C=10, tol=1e-12)`'s optimum, the objective at its dual
coefficients. -/
def rbfSvcObjective : Float := 0.02567140388788859

/-- `SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=10, tol=1e-12)`'s optimum. -/
def polynomialSvcObjective : Float := 0.006117009613143662

end Reference

/-- The arguments of `SVM.Linear.objectiveProgram`: `start` and the data. -/
def linearArguments : TensorPack Float linearShapes :=
  .cons start.weight <| .cons (Tensor.scalar start.bias) <| .cons input <| .cons target <|
    .cons (Tensor.scalar lambda) .nil

/-- `SVM.Linear.objective` in the pure interpreter, at a pack of arguments. -/
def linearObjectiveAt : TensorPack Float linearShapes → Float
  | .cons w (.cons b (.cons x (.cons y (.cons l .nil)))) =>
      (Id.run (TorchLean.SVM.Linear.objective (m := Id) (α := Float) w b x y l)).item

/-- The arguments of `SVM.KernelMachine.objectiveProgram`: the fixed machine and its data. -/
def machineArguments : TensorPack Float machineShapes :=
  .cons machine.coefficients <| .cons (Tensor.scalar machine.bias) <| .cons gram <|
    .cons labels <| .cons (Tensor.scalar machineLambda) .nil

/-- `SVM.KernelMachine.objective` in the pure interpreter, at a pack of arguments. -/
def machineObjectiveAt : TensorPack Float machineShapes → Float
  | .cons a (.cons b (.cons k (.cons y (.cons l .nil)))) =>
      (Id.run (TorchLean.SVM.KernelMachine.objective (m := Id) (α := Float) a b k y l)).item

/-- The objective of the fixed machine on the RBF Gram matrix of `rows` at `gamma`, over any
scalar. -/
def objectiveOfRows {β : Type} [Storage β] [Context β] (gamma : β) (rows : Tensor β [12, 2])
    (lift : Float → β) : β :=
  (Id.run (TorchLean.SVM.KernelMachine.objective (m := Id) (α := β)
    (Tensor.map lift machine.coefficients) (Tensor.scalar (lift machine.bias))
    (TorchLean.SVM.Kernel.gram (TorchLean.SVM.Kernel.rbf gamma) rows rows)
    (Tensor.map lift labels) (Tensor.scalar (lift machineLambda)))).item

/-- The one-hot vector of length `k` at `i`. -/
def unit (k i : Nat) : Tensor Float [k] := Tensor.ofFlatFn fun j => if j.val = i then 1 else 0

/-- The fraction of rows whose label in `predicted` equals the target. -/
def accuracy {n : Nat} (predicted y : Tensor Float [n]) : Float :=
  let hits := predicted.toArray.zip y.toArray |>.filter (fun (a, b) => a == b)
  hits.size.toFloat / n.toFloat

/-- The SVM with zero weight and bias, which labels every row `-1`, without support vectors. -/
def zeroSVM : TorchLean.SVM 2 10 Float :=
  { hyperplane := { weight := [0, 0], bias := 0 }
    supportVectors := Tensor.ofFlatFn fun _ => false }

/-- The scores and the objective at `start` agree with PyTorch within `1e-14`, the decisions and
labels of one row and of the `[2, 5]` grid of the rows are the `[10]` batch's exactly, a zero
decision is labelled `-1`, the objective survives an overflowing
`w²` exactly, and the support-vector heuristic at `SVC`'s fit marks the rows whose one-row margin
is within `1/10` of `1`, which are `SVC`'s support vectors. -/
def checkForward : IO Unit := do
  let batchScores := start.forward (batchShape := [10]) input
  assertTensorApprox "SVM.Linear decisions" batchScores scores 1e-14
  let grid : Tensor Float [2, 5, 2] := Tensor.reshape input [2, 5, 2]
  let trained : TorchLean.SVM 2 10 Float :=
    { zeroSVM with hyperplane := start }
  unless (start.forward (batchShape := [2, 5]) grid).toArray == batchScores.toArray &&
      (trained.predict (batchShape := [2, 5]) grid).toArray ==
        (trained.predict (batchShape := [10]) input).toArray do
    throw <| IO.userError "SVM [2, 5] decisions differ from the [10] batch"
  Harness.assertApprox "SVM.Linear.loss" (start.loss input target lambda).item objectiveValue 1e-14
  let (value, _) ← start.objectiveGrad input target lambda
  Harness.assertApprox "SVM.Linear objectiveGrad value" value.item objectiveValue 1e-14
  for i in [0:10] do
    let row : Tensor Float [2] := Tensor.ofFlatFn fun j => input.toArray[2 * i + j.val]!
    unless (start.forward (batchShape := []) row).item == batchScores.toArray[i]! do
      throw <| IO.userError s!"SVM.Linear one-row decision {i} differs from the batch"
  let one : Tensor Float [2] := [1.0, 2.0]
  unless (zeroSVM.predict (batchShape := []) one).item == -1 do
    throw <| IO.userError "SVM.predict: a zero decision is not labelled -1"
  let large : TorchLean.SVM.Linear 1 Float := { weight := [Float.scaleB 1 700], bias := 0 }
  let rows : Tensor Float [1, 1] := [[0.0]]
  let signs : Tensor Float [1] := [1.0]
  let (value, gradient) ← large.objectiveGrad rows signs (Float.scaleB 1 (-1000))
  unless value.item == Float.scaleB 1 399 &&
      (large.loss rows signs (Float.scaleB 1 (-1000))).item == Float.scaleB 1 399 &&
      gradient.weight.toArray == #[Float.scaleB 1 (-300)] && gradient.bias == -1 do
    throw <| IO.userError
      s!"SVM.Linear objective at w = 2^700: {value.item}, gradient {gradient.weight.toArray}"
  let support := TorchLean.SVM.findSupportVectors input target svcFit
  let margins := (Array.range 10).map fun i =>
    target.toArray[i]! *
      (svcFit.forward (batchShape := []) (Tensor.ofFlatFn fun j =>
        input.toArray[2 * i + j.val]!)).item
  let marked : TorchLean.SVM 2 10 Float := { zeroSVM with supportVectors := support }
  let rows := marked.supportVectorIndices.map Fin.val
  unless support.toArray == margins.map (fun margin => decide (Float.abs (margin - 1) < 1 / 10)) &&
      rows == #[1, 2, 9] do
    throw <| IO.userError s!"support vectors at SVC's fit: {support.toArray}, rows {rows}"

/-- The kernels agree with scikit-learn, survive an overflowing squared distance, propagate NaN,
and their dual-number derivatives agree with PyTorch and with central differences. -/
def checkKernels : IO Unit := do
  for degree in [0:4] do
    Harness.assertApprox s!"polynomial kernel of degree {degree}"
      (TorchLean.SVM.Kernel.polynomial degree 0.5 x z) polynomialValues[degree]! 1e-15
  Harness.assertApprox "rbf kernel" (TorchLean.SVM.Kernel.rbf 0.7 x z) rbfValue 5e-15
  assertTensorApprox "Gram matrix" machine.gram gram 5e-15
  let far : Tensor Float [1] := [Float.scaleB 1 514]
  let near : Tensor Float [1] := [-(Float.scaleB 1 514)]
  Harness.assertApprox "rbf kernel past an overflowing distance"
    (TorchLean.SVM.Kernel.rbf (Float.scaleB 1 (-1031)) far near) rbfOverflow 1e-16
  unless TorchLean.SVM.Kernel.rbf 0 far near == 1 do
    throw <| IO.userError "rbf kernel at gamma = 0 past an overflowing distance is not 1"
  let missing : Tensor Float [2] := [0 / 0, 1.0]
  unless (TorchLean.SVM.Kernel.rbf 0.7 missing z).isNaN &&
      (TorchLean.SVM.Kernel.polynomial 2 0.5 missing z).isNaN &&
      TorchLean.SVM.Kernel.polynomial 0 0.5 missing z == 1 do
    throw <| IO.userError "the kernels do not propagate NaN, or degree 0 is not 1 at NaN"
  let fixed (c : Float) : Dual.Nested Float 1 := Dual.Nested.ofPrimal 1 c
  let moving (c : Float) : Dual.Nested Float 1 := Dual.Nested.seed (n := 1) (fun _ => 1) c
  let lift (t : Tensor Float [2]) := Tensor.map fixed t
  let seeded (t : Tensor Float [2]) (i : Nat) :=
    Dual.Nested.seedTensor (n := 1) (fun _ => unit 2 i) t
  let slope (v : Dual.Nested Float 1) : Float := Dual.Nested.tangent v
  let (polynomialX, polynomialZ, polynomialC) := polynomialGradient
  let (rbfX, rbfZ, rbfGamma) := rbfGradient
  let cubic (c : Float) (x z : Tensor Float [2]) := TorchLean.SVM.Kernel.polynomial 3 c x z
  let radial (gamma : Float) (x z : Tensor Float [2]) := TorchLean.SVM.Kernel.rbf gamma x z
  let check (label : String) (dual expected difference : Float) : IO Unit := do
    Harness.assertApprox s!"{label} on dual numbers" dual expected 1e-15
    Harness.assertApprox s!"{label} by central differences" difference expected 1e-9
  let central (f : Float → Float) := (f 1e-6 - f (-1e-6)) / 2e-6
  for i in [0:2] do
    check s!"polynomial kernel d/dx{i}"
      (slope (TorchLean.SVM.Kernel.polynomial 3 (fixed 0.5) (seeded x i) (lift z)))
      polynomialX.toArray[i]! (central fun h => cubic 0.5 (bump x i h) z)
    check s!"polynomial kernel d/dz{i}"
      (slope (TorchLean.SVM.Kernel.polynomial 3 (fixed 0.5) (lift x) (seeded z i)))
      polynomialZ.toArray[i]! (central fun h => cubic 0.5 x (bump z i h))
    check s!"rbf kernel d/dx{i}"
      (slope (TorchLean.SVM.Kernel.rbf (fixed 0.7) (seeded x i) (lift z)))
      rbfX.toArray[i]! (central fun h => radial 0.7 (bump x i h) z)
    check s!"rbf kernel d/dz{i}"
      (slope (TorchLean.SVM.Kernel.rbf (fixed 0.7) (lift x) (seeded z i)))
      rbfZ.toArray[i]! (central fun h => radial 0.7 x (bump z i h))
  check "polynomial kernel d/dc"
    (slope (TorchLean.SVM.Kernel.polynomial 3 (moving 0.5) (lift x) (lift z)))
    polynomialC (central fun h => cubic (0.5 + h) x z)
  check "rbf kernel d/dgamma" (slope (TorchLean.SVM.Kernel.rbf (moving 0.7) (lift x) (lift z)))
    rbfGamma (central fun h => radial (0.7 + h) x z)

/-- The tape's subgradients of the linear objective at `start` with respect to all five arguments
agree with PyTorch within `1e-12` and with central differences at step `1e-6` within `1e-8`. -/
def checkLinearGradients : IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 2)
    (inputShapes := TorchLean.SVM.Linear.inputShapes 10 2)
    (TorchLean.SVM.Linear.objectiveProgram 10 2)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked linearArguments () (Tensor.scalar 1))
  Harness.assertApprox "SVM.Linear objective on the graph" value.item objectiveValue 1e-14
  assertPackApprox "SVM.Linear gradient vs PyTorch" 1e-12 gradients linearTorchGradient 0
  checkPack "SVM.Linear gradient vs central differences" 1e-6 1e-8 linearObjectiveAt
    linearArguments gradients 0
  let (_, modelGradient) ← start.objectiveGrad input target lambda
  let .cons weight (.cons bias _) := linearTorchGradient
  assertTensorApprox "SVM.Linear.objectiveGrad weight" modelGradient.weight weight 1e-12
  Harness.assertApprox "SVM.Linear.objectiveGrad bias" modelGradient.bias bias.item 1e-12

/-- The kernel machine's scores and objective agree with PyTorch within `1e-14`, and the tape's
subgradients of its objective with respect to all five arguments agree with PyTorch, or with the
closed form for the Gram matrix, within `1e-12` and with central differences at step `1e-6` within
`1e-8`. Through the Gram matrix on dual numbers, the gradients with respect to the training rows
and `gamma` agree with PyTorch within `1e-12` and with central differences within `1e-8`. -/
def checkMachineGradients : IO Unit := do
  assertTensorApprox "SVM.KernelMachine.decision" (machine.decision points) machineScores 1e-14
  Harness.assertApprox "SVM.KernelMachine.loss" (machine.loss labels machineLambda).item
    machineObjective 1e-14
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 12)
    (inputShapes := TorchLean.SVM.KernelMachine.inputShapes 12)
    (TorchLean.SVM.KernelMachine.objectiveProgram 12)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked machineArguments () (Tensor.scalar 1))
  Harness.assertApprox "SVM.KernelMachine objective on the graph" value.item machineObjective 1e-14
  let (a, b, y, l) := machineTorchGradient
  let coefficient (j : Nat) := machine.coefficients.toArray[j]!
  let gramGradient : Tensor Float [12, 12] := Tensor.ofFlatFn fun k =>
    let (i, j) := (k.val / 12, k.val % 12)
    machineLambda * coefficient i * coefficient j / 2 -
      (if insideMargin.contains i then labels.toArray[i]! * coefficient j / 12 else 0)
  let expected : TensorPack Float machineShapes :=
    .cons a <| .cons (Tensor.scalar b) <| .cons gramGradient <| .cons y <|
      .cons (Tensor.scalar l) .nil
  assertPackApprox "SVM.KernelMachine gradient vs PyTorch" 1e-12 gradients expected 0
  checkPack "SVM.KernelMachine gradient vs central differences" 1e-6 1e-8 machineObjectiveAt
    machineArguments gradients 0
  let (_, modelGradient) ← machine.objectiveGrad labels machineLambda
  assertTensorApprox "SVM.KernelMachine.objectiveGrad coefficients" modelGradient.weight a 1e-12
  Harness.assertApprox "SVM.KernelMachine.objectiveGrad bias" modelGradient.bias b 1e-12
  let central (f : Float → Float) := (f 1e-6 - f (-1e-6)) / 2e-6
  for j in [0:24] do
    let dual := objectiveOfRows (Dual.Nested.ofPrimal 1 (1.0 : Float))
      (Dual.Nested.seedTensor (n := 1) (fun _ => Tensor.ofFlatFn fun k =>
        if k.val = j then 1 else 0) points) (Dual.Nested.ofPrimal 1)
    let expected := rowGradient.toArray[j]!
    Harness.assertApprox s!"objective d/dpoints[{j}] on dual numbers"
      (Dual.Nested.tangent dual) expected 1e-12
    Harness.assertApprox s!"objective d/dpoints[{j}] by central differences"
      (central fun h => objectiveOfRows 1.0 (bump points j h) id) expected 1e-8
  let dual := objectiveOfRows (Dual.Nested.seed (n := 1) (fun _ => (1 : Float)) 1.0)
    (Tensor.map (Dual.Nested.ofPrimal 1) points) (Dual.Nested.ofPrimal 1)
  Harness.assertApprox "objective d/dgamma on dual numbers" (Dual.Nested.tangent dual)
    gammaGradient 1e-12
  Harness.assertApprox "objective d/dgamma by central differences"
    (central fun h => objectiveOfRows (1.0 + h) points id) gammaGradient 1e-8

/-- Throw unless `final` is below half of the initial objective `1`, within `slack` of the optimum
`floor`, and not below it by more than `1e-9`. -/
def assertTrained (label : String) (final floor slack : Float) : IO Unit :=
  unless final < 1 / 2 && final < floor + slack && final > floor - 1e-9 do
    throw <| IO.userError s!"{label}: objective {final} is not within {slack} above {floor}"

/-- 300 steps of `SVM.fit` at `lr = 0.3` from zero take the objective from `1` to within `1e-3` of
`SVC`'s optimum and the accuracy from `3/10` to `1`, and the support-vector heuristic finds `SVC`'s
support vectors, rows 1, 2 and 9, whose margins NumPy's run puts within `0.012` of `1`: the marks
that the fit returns are `findSupportVectors` of its `hyperplane`. A fit on no rows has no support
vectors. -/
def checkLinearFit : IO Unit := do
  let zero : TorchLean.SVM.Linear 2 Float := { weight := [0, 0], bias := 0 }
  Harness.assertApprox "SVM.Linear initial objective" (zero.loss input target lambda).item 1 0
  Harness.assertApprox "accuracy of the zero model" (accuracy (zeroSVM.predict input) target)
    (3 / 10) 0
  let model ← expectOk "SVM.fit" (← TorchLean.SVM.fit input target 0.3 lambda 300)
  assertTrained "SVM.fit" (model.hyperplane.loss input target lambda).item svcObjective 1e-3
  Harness.assertApprox "accuracy of SVM.fit" (accuracy (model.predict input) target) 1 0
  let rows := model.supportVectorIndices.map Fin.val
  unless rows == #[1, 2, 9] &&
      model.supportVectors.toArray == (Array.range 10).map (rows.contains ·) &&
      model.supportVectors.toArray ==
        (TorchLean.SVM.findSupportVectors input target model.hyperplane).toArray do
    throw <| IO.userError s!"support vectors of SVM.fit: {model.supportVectors.toArray}"
  let empty ← expectOk "SVM.fit on no rows" (← TorchLean.SVM.fit
    (Tensor.ofFlatFn fun _ => 0 : Tensor Float [0, 2]) (Tensor.ofFlatFn fun _ => 0) 0.3
    lambda 0)
  unless empty.supportVectorIndices.isEmpty do
    throw <| IO.userError "SVM.fit on no rows has support vectors"

/-- The kernel machines that the trainings fit on the XOR problem: the kernel's name, the kernel,
the step size and `SVC`'s optimum. -/
def machineTrainings :
    List (String × (Tensor Float [2] → Tensor Float [2] → Float) × Float × Float) :=
  [("rbf", TorchLean.SVM.Kernel.rbf 1.0, 0.3, rbfSvcObjective),
    ("polynomial", TorchLean.SVM.Kernel.polynomial 2 1.0, 0.01, polynomialSvcObjective)]

/-- 300 steps of `KernelMachine.fit` from zero on the XOR problem, with the RBF kernel at `lr = 0.3`
and with `(x·z + 1)²` at `lr = 0.01`, take the objective from `1` to within `5e-3` of `SVC`'s
optimum, the accuracy from `1/2` to `1`, and label the corners `(1, 1)`, `(-1, 1)`, `(-1, -1)`,
`(1, -1)` as `1, -1, 1, -1`. -/
def checkMachineFit : IO Unit := do
  let corners : Tensor Float [4, 2] := [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]
  let zero : TorchLean.SVM.KernelMachine 12 2 Float :=
    { machine with coefficients := Tensor.ofFlatFn fun _ => 0, bias := 0 }
  Harness.assertApprox "SVM.KernelMachine initial objective" (zero.loss labels machineLambda).item
    1 0
  Harness.assertApprox "accuracy of the zero machine" (accuracy (zero.predict points) labels)
    (1 / 2) 0
  for (label, kernel, lr, floor) in machineTrainings do
    let fit ← expectOk s!"{label} KernelMachine.fit"
      (← TorchLean.SVM.KernelMachine.fit kernel points labels lr machineLambda 300)
    assertTrained s!"{label} KernelMachine.fit" (fit.loss labels machineLambda).item floor 5e-3
    Harness.assertApprox s!"accuracy of the {label} machine" (accuracy (fit.predict points) labels)
      1 0
    assertTensorApprox s!"{label} machine at the corners" (fit.predict corners) [1, -1, 1, -1] 0

/-- Both fits name the row of the first label outside `{-1, 1}`, before any step. -/
def checkLabels : IO Unit := do
  let rows : Tensor Float [4, 1] := [[-2.0], [-1.0], [1.0], [2.0]]
  for (signs, row) in [(([-1, -1, 0, 1] : Tensor Float [4]), 2), ([0.5, -1, 1, 1], 0)] do
    match ← TorchLean.SVM.fit rows signs 0.1 0.01 0 with
    | .error (.invalidLabel r) =>
        unless r == row do
          throw <| IO.userError s!"SVM.fit rejected row {r}, expected row {row}"
    | .ok _ => throw <| IO.userError s!"SVM.fit accepted labels {signs.toArray}"
    let result ←
      TorchLean.SVM.KernelMachine.fit (TorchLean.SVM.Kernel.rbf 1.0) rows signs 0.1 0.01 0
    match result with
    | .error (.invalidLabel r) =>
        unless r == row do
          throw <| IO.userError s!"KernelMachine.fit rejected row {r}, expected row {row}"
    | .ok _ => throw <| IO.userError s!"KernelMachine.fit accepted labels {signs.toArray}"

/-- `Loss.hinge` in the pure interpreter against `Tensor.hingeLoss`: its mean is
`Tensor.hingeLoss z y = 25/32` at the default margin `1`, and `Tensor.hingeLoss (z + y) y = 9/32`
at margin `0`, the perceptron criterion, since `1 - (z + y) y = -z y` at a label `±1`; the sum is
eight times the mean. The scores meet the kink `z y = 1` twice and `z y = 0` once, and every
product, difference, sum and division by `8` is exact, so the comparisons are bit for bit. -/
def checkHinge : IO Unit := do
  let z : Tensor Float [8] := [2.0, 1.0, 0.5, -0.25, 0.0, -3.0, 1.5, -1.0]
  let y : Tensor Float [8] := [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
  let hinge (margin : Float) (reduction : Loss.Reduction) : Float :=
    (Id.run (Loss.hinge (m := Id) (α := Float) z y margin reduction)).item
  let svm := Tensor.hingeLoss z y
  let perceptron := Tensor.hingeLoss (z + y) y
  unless svm == 25 / 32 && perceptron == 9 / 32 && hinge 1 .mean == svm &&
      hinge 1 .sum == 8 * svm && hinge 0 .mean == perceptron && hinge 0 .sum == 8 * perceptron do
    throw <| IO.userError s!"Loss.hinge: means {hinge 1 .mean} and {hinge 0 .mean}, sums \
      {hinge 1 .sum} and {hinge 0 .sum}, against {svm} and {perceptron}"

/-- Run every check. -/
def run : IO Unit := do
  checkForward
  checkKernels
  checkLinearGradients
  checkMachineGradients
  checkLinearFit
  checkMachineFit
  checkLabels
  checkHinge
  IO.println "svm: values, kernels, tape gradients, training and the hinge loss: ok"

end TorchLeanTest.Models.SVM

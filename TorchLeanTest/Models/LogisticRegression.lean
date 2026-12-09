/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.LogisticRegression
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient

/-!
# Logistic regression

`TorchLean.LogisticRegression` on twelve rows over two features against PyTorch and scikit-learn,
and its tape gradients against central differences. Every expected value comes from
`scripts/checks/classical_reference.py logistic`, run with NumPy 2.5.0, scikit-learn 1.7.2 and
PyTorch 2.13.0 on `numpy.random.default_rng(4)`.

* Forward: at a fixed model the logits, the probabilities and the summed
  `BCEWithLogitsLoss` agree with PyTorch within `1e-12`, a few hundred ulps of values below `5`.
  `predict` labels exactly the rows with a positive logit, the predictions of one row and of a
  `[3, 4]` grid of the rows are the `[12]` batch's bit for bit, and a probability of exactly `1/2`
  is labelled `0` at the default threshold.
* Gradients: the tape's gradient of `LogisticRegression.objective` with respect to the weight, the
  bias, the input and the target agrees with PyTorch's float64 autograd within `1e-12`, and
  with central differences at step `1e-6` within `1e-8`: the third derivative of the loss is below
  `20` along every entry, so the truncation error `M h² / 6` is below `4e-12`, and the rounding of
  two evaluations near `4.6` divided by `2e-6` is below `1e-9`.
* Residuals: at logit `40` with target `1` the gradient is `-σ(-40)` within `1e-14` of its size,
  where PyTorch's `σ(z) - y` gives `0`; two rows with opposite labels at logit `1e-3` give
  `tanh(5e-4)` within `1e-15`, two ulps of the residuals near `1/2` whose sum it is.
* Endpoints: at infinite logits the loss and its derivatives are their limits, `0` and slope `0`
  for a correct infinite logit and `+∞` for a wrong one or a soft target, and NaN propagates; a
  model with correct infinite logits has loss `0` and zero gradients.
* Training: from zero, 300 full-batch steps at `lr = 0.5` reach scikit-learn's unpenalized
  maximum-likelihood fit. The loss falls from `12 log 2` below half of it and within `1e-9` of
  scikit-learn's minimum `3.864`, no step raises it by more than `1e-14`, the coefficients are
  within `1e-7` of scikit-learn's (whose own fit is within `7e-9` of Newton's method), and the
  training accuracy rises from `8/12` to scikit-learn's `10/12`. On four separable points, 100 steps
  take the loss below `0.05` and the accuracy from `1/2` to `1`.
* Labels: `fit` rejects the signed label `-1` and the soft label `0.5`, reporting the row of the
  first invalid label, and an empty dataset returns the zero model.
-/

@[expose] public section

namespace TorchLeanTest.Models.LogisticRegression

open TorchLean
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness (expectOk)

/-! The model, the data and the expected values that `classical_reference.py logistic` prints. -/

section Reference

/-- The argument shapes of `LogisticRegression.objectiveProgram` on twelve rows of two features:
the weight, the bias, the input and the target. -/
abbrev argumentShapes : List Shape :=
  TorchLean.LinearRegression.parameterShapes 2 ++ TorchLean.LogisticRegression.inputShapes 12 2

/-- Twelve rows of `normal(size=(12, 2))`, rounded to two decimals. -/
def input : Tensor Float [12, 2] :=
  [[-0.65, -0.17], [1.66, 0.66], [-1.64, -0.01], [-0.62, 0.15], [-1.61, 0.24], [0.24, 1.58],
    [0.32, 0.51], [-1.49, 2.25], [-1.92, 1.1], [-0.33, -0.88], [-0.66, -0.67], [0.38, -0.11]]

/-- Labels drawn with probability `σ(input @ [4, -3] + 0.5)`; four of the twelve are `1`. -/
def target : Tensor Float [12] := [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0]

/-- The fixed model away from the maximum-likelihood fit. -/
def start : TorchLean.LogisticRegression 2 Float := { weight := [1.0, -2.0], bias := 0.25 }

/-- `input @ start.weight + start.bias`. -/
def logits : Tensor Float [12] :=
  [-0.06, 0.5899999999999999, -1.3699999999999999, -0.6699999999999999, -1.8399999999999999, -2.67,
    -0.44999999999999996, -5.74, -3.87, 1.68, 0.93, 0.85]

/-- `torch.sigmoid(logits)`. -/
def probabilities : Tensor Float [12] :=
  [0.4850044983805899, 0.6433651456944017, 0.20261984643113046, 0.3384968407970476,
    0.13705129257545967, 0.06476696860678553, 0.389360766050778, 0.0032044666575568774,
    0.020432187314053014, 0.8429045311145473, 0.7170752854929726, 0.7005671424739729]

/-- `BCEWithLogitsLoss(reduction="sum")` at `start`. -/
def lossValue : Float := 4.6351072358742496

/-- PyTorch's float64 gradients of the loss at `start`, in the order of
`LogisticRegression.objectiveProgram`. -/
def torchGradient : TensorPack Float argumentShapes :=
  .cons [-1.3891615594963072, -0.16485668791669006] <|
  .cons (Tensor.scalar 0.5448489715892959) <|
  .cons [[0.4850044983805899, -0.9700089967611798], [-0.35663485430559827, 0.7132697086111965],
      [0.20261984643113046, -0.4052396928622609], [0.3384968407970476, -0.6769936815940952],
      [0.13705129257545967, -0.27410258515091934], [0.06476696860678553, -0.12953393721357107],
      [-0.6106392339492219, 1.2212784678984439], [0.0032044666575568774, -0.006408933315113755],
      [0.020432187314053014, -0.04086437462810603], [-0.15709546888545267, 0.31419093777090534],
      [-0.2829247145070274, 0.5658494290140548], [0.7005671424739729, -1.4011342849479458]] <|
  .cons [0.06, -0.5899999999999999, 1.3699999999999999, 0.6699999999999999, 1.8399999999999999,
      2.67, 0.44999999999999996, 5.74, 3.87, -1.68, -0.93, -0.85] .nil

/-- `-σ(-40) = -1 / (1 + exp 40)`, from NumPy. -/
def tailResidual : Float := -4.24835425529159e-18

/-- `tanh(1e-3 / 2)`, from NumPy: `2 σ(z) - 1` at `z = 1e-3`. -/
def balancedGradient : Float := 0.0004999999583333375

/-- `sklearn.linear_model.LogisticRegression(penalty=None)`'s fit. -/
def mleFit : TorchLean.LogisticRegression 2 Float :=
  { weight := [2.456048682105923, -2.667474686812553], bias := 0.13661618749278723 }

/-- The summed loss at `mleFit`. -/
def mleLoss : Float := 3.8640482407538705

/-- `12 log 2`, the loss of the zero model. -/
def initialLoss : Float := 8.317766166719343

end Reference

/-- The arguments of `LogisticRegression.objectiveProgram`: `start` and the data. -/
def arguments : TensorPack Float argumentShapes :=
  .cons start.weight <| .cons (Tensor.scalar start.bias) <| .cons input <| .cons target .nil

/-- `LogisticRegression.objective` in the pure interpreter, at a pack of arguments. -/
def objectiveAt : TensorPack Float argumentShapes → Float
  | .cons w (.cons b (.cons x (.cons y .nil))) =>
      (Id.run (TorchLean.LogisticRegression.objective (m := Id) (α := Float) w b x y)).item

/-- The fraction of rows whose predicted label equals the target. -/
def accuracy {n p : Nat} (model : TorchLean.LogisticRegression p Float) (x : Tensor Float [n, p])
    (y : Tensor Float [n]) : Float :=
  let hits := (model.predict (batchShape := [n]) x).toArray.zip y.toArray
    |>.filter (fun (a, b) => a == b)
  hits.size.toFloat / n.toFloat

/-- The values at `start` agree with PyTorch within `1e-12`, the labels are the signs of the logits,
the predictions of one row and of the `[3, 4]` grid of the rows are the `[12]` batch's exactly, and
a probability of `1/2` is labelled `0`. -/
def checkForward : IO Unit := do
  assertTensorApprox "LogisticRegression logits" (start.forward (batchShape := [12]) input) logits
    1e-12
  let batchProba := start.predictProba (batchShape := [12]) input
  let batchLabels := start.predict (batchShape := [12]) input
  assertTensorApprox "LogisticRegression.predictProba" batchProba probabilities 1e-12
  Harness.assertApprox "LogisticRegression.loss" (start.loss input target).item lossValue 1e-12
  let (value, _) ← start.objectiveGrad input target
  Harness.assertApprox "LogisticRegression objectiveGrad value" value.item lossValue 1e-12
  assertTensorApprox "LogisticRegression.predict" batchLabels
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1] 0
  let grid : Tensor Float [3, 4, 2] := Tensor.reshape input [3, 4, 2]
  unless (start.predictProba (batchShape := [3, 4]) grid).toArray == batchProba.toArray &&
      (start.predict (batchShape := [3, 4]) grid).toArray == batchLabels.toArray do
    throw <| IO.userError "LogisticRegression [3, 4] predictions differ from the [12] batch"
  for i in [0:12] do
    let row : Tensor Float [2] := Tensor.ofFlatFn fun j => input.toArray[2 * i + j.val]!
    unless (start.predictProba (batchShape := []) row).item == batchProba.toArray[i]! &&
        (start.predict (batchShape := []) row).item == batchLabels.toArray[i]! do
      throw <| IO.userError s!"LogisticRegression one-row prediction {i} differs from the batch"
  let flat : TorchLean.LogisticRegression 2 Float := { weight := [0, 0], bias := 0 }
  let one : Tensor Float [2] := [1.0, 2.0]
  unless (flat.predictProba (batchShape := []) one).item == 0.5 &&
      (flat.predict (batchShape := []) one).item == 0 &&
      (flat.predict (batchShape := []) one (threshold := 0.4)).item == 1 do
    throw <| IO.userError "LogisticRegression.predict: the tie at 1/2 is not labelled 0"

/-- The tape's gradient of the loss at `start` with respect to all four arguments agrees with
PyTorch within `1e-12` and with central differences at step `1e-6` within `1e-8`. -/
def checkGradients : IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 2)
    (inputShapes := TorchLean.LogisticRegression.inputShapes 12 2)
    (TorchLean.LogisticRegression.objectiveProgram 12 2)
  let (gradients, value) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  Harness.assertApprox "LogisticRegression loss on the graph" value.item lossValue 1e-12
  assertPackApprox "LogisticRegression gradient vs PyTorch" 1e-12 gradients torchGradient 0
  checkPack "LogisticRegression gradient vs central differences" 1e-6 1e-8 objectiveAt arguments
    gradients 0
  let (_, modelGradient) ← start.objectiveGrad input target
  let .cons weight (.cons bias _) := torchGradient
  assertTensorApprox "objectiveGrad weight" modelGradient.weight weight 1e-12
  Harness.assertApprox "objectiveGrad bias" modelGradient.bias bias.item 1e-12

/-- A confidently correct logit keeps its residual `-σ(-40)` within `1e-14` of its size, and two
rows with opposite labels at logit `1e-3` give `tanh(5e-4)` in the weight and the bias within
`1e-15`. -/
def checkResiduals : IO Unit := do
  let confident : TorchLean.LogisticRegression 1 Float := { weight := [40.0], bias := 0 }
  let (_, tail) ← confident.objectiveGrad [[1.0]] [1.0]
  Harness.assertApprox "LogisticRegression residual at logit 40" tail.weight.toArray[0]!
    tailResidual (1e-14 * Float.abs tailResidual)
  let balanced : TorchLean.LogisticRegression 1 Float := { weight := [1e-3], bias := 0 }
  let (_, cancel) ← balanced.objectiveGrad [[1.0], [1.0]] [1.0, 0.0]
  Harness.assertApprox "LogisticRegression balanced weight gradient" cancel.weight.toArray[0]!
    balancedGradient 1e-15
  Harness.assertApprox "LogisticRegression balanced bias gradient" cancel.bias
    balancedGradient 1e-15

/-- Logits at the endpoints: correct infinite logits, wrong ones, an infinite logit with the soft
target `1/2`, and a NaN logit. -/
def endpointLogits : Tensor Float [6] :=
  Tensor.ofFlatFn fun i => (#[1 / 0, -1 / 0, 1 / 0, -1 / 0, 1 / 0, 0 / 0] : Array Float)[i.val]!

/-- The targets of `endpointLogits`. -/
def endpointTargets : Tensor Float [6] := [1, 0, 0, 1, 0.5, 1]

/-- The limits of `y softplus(-x) + (1 - y) softplus(x)` at `endpointLogits` and
`endpointTargets`: `0` for a correct infinite logit, `+∞` otherwise, and the NaN. -/
def endpointLoss : Tensor Float [6] :=
  Tensor.ofFlatFn fun i => (#[0, 0, 1 / 0, 1 / 0, 1 / 0, 0 / 0] : Array Float)[i.val]!

/-- The limits of the derivative `σ(x) - y` in the logit at the endpoints, and the NaN. -/
def endpointLogitSlope : Tensor Float [6] :=
  Tensor.ofFlatFn fun i => (#[0, 0, 1, -1, 0.5, 0 / 0] : Array Float)[i.val]!

/-- The derivative `-x` in the target at the endpoints, and the NaN. -/
def endpointTargetSlope : Tensor Float [6] :=
  Tensor.ofFlatFn fun i =>
    (#[-1 / 0, 1 / 0, -1 / 0, 1 / 0, -1 / 0, 0 / 0] : Array Float)[i.val]!

/-- Throws unless every entry of `actual` is the entry of `expected`: both NaN, equal, or finite
within `tol`. -/
def assertWords {s : Shape} (label : String) (actual expected : Tensor Float s) (tol : Float := 0) :
    IO Unit := do
  for (a, e) in actual.toArray.zip expected.toArray, i in [0:actual.toArray.size] do
    unless (a.isNaN && e.isNaN) || a == e ||
        (a.isFinite && e.isFinite && Float.abs (a - e) ≤ tol) do
      throw <| IO.userError s!"{label}[{i}]: {a}, expected {e}"

/-- At infinite logits `Op.binaryCrossEntropyWithLogits` gives the limits of the loss and of its
derivatives, so a correct infinite logit costs `0` with logit slope `0`, where the weighted sum
`y softplus(-x) + (1 - y) softplus(x)` is the NaN `0 · ∞`; a NaN logit gives NaNs. A model whose
logits are `+∞` and `-∞` on rows labelled `1` and `0` has summed loss `0` and zero gradients. -/
def checkEndpoints : IO Unit := do
  assertWords "binaryCrossEntropyWithLogits at the endpoints"
    (Tensor.binaryCrossEntropyWithLogits endpointLogits endpointTargets) endpointLoss
  let (logitSlope, targetSlope) := Tensor.binaryCrossEntropyWithLogitsBackward endpointLogits
    endpointTargets (Tensor.ofFlatFn fun _ => 1)
  assertWords "binaryCrossEntropyWithLogits logit slope" logitSlope endpointLogitSlope
  assertWords "binaryCrossEntropyWithLogits target slope" targetSlope endpointTargetSlope
  let sure : TorchLean.LogisticRegression 1 Float := { weight := [1 / 0], bias := 0 }
  let (value, gradient) ← sure.objectiveGrad [[1.0], [-1.0]] [1.0, 0.0]
  unless value.item == 0 && gradient.weight.toArray == #[0] && gradient.bias == 0 do
    throw <| IO.userError s!"LogisticRegression at infinite correct logits: loss {value.item}, \
      gradient {gradient.weight.toArray} and {gradient.bias}, expected 0"

/-- `steps` `trainStep`s at `lr` from `model`, throwing if a reported loss exceeds the one before by
more than `1e-14`. Returns the final model. -/
def descend {n p : Nat} (label : String) (x : Tensor Float [n, p]) (y : Tensor Float [n])
    (lr : Float) (steps : Nat) (model : TorchLean.LogisticRegression p Float) :
    IO (TorchLean.LogisticRegression p Float) := do
  let mut previous := (model.loss x y).item
  let mut model := model
  for _ in [0:steps] do
    let (value, next) ← model.trainStep x y lr
    if value.item > previous + 1e-14 then
      throw <| IO.userError s!"{label}: the loss rose from {previous} to {value.item}"
    previous := value.item
    model := next
  pure model

/-- 300 steps of `fit` at `lr = 0.5` reach scikit-learn's fit: the loss falls from `12 log 2` below
half of it and within `1e-9` of scikit-learn's minimum, without rising, the parameters are within
`1e-7` of scikit-learn's, and the accuracy rises from `8/12` to `10/12`. The step is above
`2 / 5.74`, where `5.74` is the largest eigenvalue of `Aᵀ A / 4` for the input `A` with a column of
ones, but the loss's curvature along the path is smaller, and the loss falls at every step. On four
separable points, 100 steps take the loss below `0.05` and the accuracy from `1/2` to `1`. -/
def checkFit : IO Unit := do
  let zero : TorchLean.LogisticRegression 2 Float := { weight := [0, 0], bias := 0 }
  Harness.assertApprox "LogisticRegression initial loss" (zero.loss input target).item initialLoss
    1e-12
  let model ← expectOk "fit" (← TorchLean.LogisticRegression.fit input target 0.5 300)
  let traced ← descend "fit" input target 0.5 300 zero
  unless model.weight.toArray == traced.weight.toArray && model.bias == traced.bias do
    throw <| IO.userError "LogisticRegression.fit differs from 300 trainSteps"
  let final := (model.loss input target).item
  unless final < initialLoss / 2 && final < mleLoss + 1e-9 do
    throw <| IO.userError s!"fit: loss {final} from {initialLoss} is not within 1e-9 of {mleLoss}"
  assertTensorApprox "fit weight vs scikit-learn" model.weight mleFit.weight 1e-7
  Harness.assertApprox "fit bias vs scikit-learn" model.bias mleFit.bias 1e-7
  Harness.assertApprox "accuracy of the zero model" (accuracy zero input target) (8 / 12) 0
  Harness.assertApprox "accuracy of the fit" (accuracy model input target) (10 / 12) 0
  let points : Tensor Float [4, 1] := [[-2.0], [-1.0], [1.0], [2.0]]
  let labels : Tensor Float [4] := [0, 0, 1, 1]
  let separated ← expectOk "separable fit"
    (← TorchLean.LogisticRegression.fit points labels 0.5 100)
  let initial := ({ weight := [0], bias := 0 } : TorchLean.LogisticRegression 1 Float).loss
    points labels
  let final := (separated.loss points labels).item
  unless final < initial.item / 2 && final < 0.05 do
    throw <| IO.userError s!"separable fit: loss {final} from {initial.item} is not below 0.05"
  Harness.assertApprox "accuracy on separable points" (accuracy separated points labels) 1 0

/-- `fit` reports the row of the first label outside `{0, 1}`, and fits an empty dataset with the
zero model. -/
def checkLabels : IO Unit := do
  let x : Tensor Float [4, 1] := [[-2.0], [-1.0], [1.0], [2.0]]
  for (labels, row) in [(([0, 1, -1, 1] : Tensor Float [4]), 2), ([0.5, 0, 1, 1], 0)] do
    match ← TorchLean.LogisticRegression.fit x labels 0.5 10 with
    | .error (.invalidLabel r) =>
        unless r == row do
          throw <| IO.userError s!"fit rejected row {r}, expected row {row}"
    | .ok _ => throw <| IO.userError s!"fit accepted labels {labels.toArray}"
  let empty ← expectOk "empty fit" (← TorchLean.LogisticRegression.fit
    (Tensor.ofFlatFn fun _ => 0 : Tensor Float [0, 2]) (Tensor.ofFlatFn fun _ => 0) 0.5 10)
  unless empty.weight.toArray == #[0, 0] && empty.bias == 0 do
    throw <| IO.userError "fit on an empty dataset is not the zero model"

/-- Run every check. -/
def run : IO Unit := do
  checkForward
  checkGradients
  checkResiduals
  checkEndpoints
  checkFit
  checkLabels
  IO.println "logistic regression: values, tape gradients and training: ok"

end TorchLeanTest.Models.LogisticRegression

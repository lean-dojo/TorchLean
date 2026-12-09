/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Models.GradientBoostedTrees
public import TorchLean.NN.Models.RandomForest
public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.Gradient
public import TorchLean.NN.Ops.Pure

/-!
# Decision trees, gradient boosting and random forests

`TorchLean.DecisionTree` under its two criteria, `TorchLean.GradientBoostedTrees` and the mean and
vote of `TorchLean.RandomForest` against scikit-learn, on data and expected values
from `scripts/checks/classical_reference.py trees`, run with NumPy 2.5.0 and scikit-learn 1.7.2:
the regression data on `numpy.random.default_rng(9)` and the classification data on
`numpy.random.default_rng(14)`. The script also runs TorchLean's splitting rules in Python and
checks that they give scikit-learn's trees, that no two different partitions of a node score
within `1e-9` of each other and that every split lowers its node's impurity by more than `1e-9`,
so the comparison does not depend on a near tie.

A tree is compared in preorder, as splits `(feature, threshold)` and leaves. scikit-learn
thresholds at midpoints and sends `x ≤ t` left, TorchLean at an observed value and sends `x > t`
right, so the script reports each scikit-learn threshold as the largest value of the node's rows
at or below it, which splits those rows the same way. Thresholds then agree bit for bit and leaf
means within `1e-15`, a few ulps of values below `2`.

* Regression trees: the fits of depth 1, 2 and 3 on sixteen rows are `DecisionTreeRegressor`'s,
  their training errors agree within `1e-15`, and they fall with depth from the variance `0.714`,
  the error of the depth-0 fit, to `0.018`, below half the variance and below `0.05`. On XOR
  every first split keeps the sum of squares at `1`, so the fit is one leaf `0.5`, where
  scikit-learn's `min_impurity_decrease = 0` would split. Constant targets give a leaf, equal
  columns give a split on the first, a NaN goes left in fitting and in the forward pass, and a NaN
  is never a threshold.
* Classification trees: the depth-3 Gini fit on twenty-four rows from three classes, three labels
  of which were changed, is `DecisionTreeClassifier(criterion="gini")`'s. Its predictions are
  scikit-learn's, with training accuracy `23/24` against `9/24` for the depth-0 fit, the majority
  label, and held-out accuracy `11/12`. XOR gives one leaf labelled `0`, `majorityLabel` breaks
  ties by first occurrence, and `gini` and `giniWeighted` are the rationals `(n² - Σ c²) / n²` and
  `(n² - Σ c²) / n` of the class counts, rounded once. The Gini fit with the labels coded as
  floats `0`, `1` and `2` has the String tree's splits and the codes of its leaves.
* Gradient boosting: twelve `trainStep` steps of depth-2 trees at learning rate `0.3` from the
  target mean are `GradientBoostingRegressor`'s twelve stages. The losses agree within `1e-15`, the
  first tree is scikit-learn's, the final predictions agree within `1e-15`, and the split-count
  importances are those of scikit-learn's trees and sum to one. Each step lowers the loss by
  `(2 lr - lr²)` times the mean square of its tree's predictions, the least-squares identity for
  leaves that are residual means, within `1e-15`, and the loss falls from `0.714` to `0.0031`, below
  half the first and below `0.01`. The residuals are `-(16 / 2)` times the tape's gradient of
  `.mseLoss` with respect to the predictions, bit for bit, and the tape's gradient agrees with
  central differences at step `1e-6` within `1e-8`. Of ten one-split trees, three on feature `0`
  and seven on feature `1`, the importances are `3 / 10` and `7 / 10` rounded once, the floats
  `0.3` and `0.7`, not `3` and `7` times a rounded `1 / 10`.
* Random forests: `bootstrapIndices` and `sampleFeatures` agree with a Python copy of
  `TorchLean.Random`, whose `splitmix64 0` is Vigna's `0xe220a8397b1dcdaf`, and a bootstrap sample
  repeats rows. Five regression trees at seed `1` are scikit-learn's trees on their bootstrap
  samples, the forest's predictions are the mean of theirs within `1e-15`, and its training error
  `0.082` is below half the variance and below `0.1`. With one sampled feature per node the
  predictions agree with the Python copy, and with no features every tree is the mean of its
  sample. Five classification trees at seed `10` are scikit-learn's, their unit vote is the vote of
  scikit-learn's trees with TorchLean's tie rule, and the forest classifies `23/24` training and
  `11/12` held-out rows. Votes tie to the earliest tree's label, and an empty forest predicts `0` or
  `default`.

No tree has a device route: the trees are inductive values stored in tensors of trees.
-/

@[expose] public section

namespace TorchLeanTest.Models.Trees

open TorchLean
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness (expect)

/-- A node of a tree in preorder: a split on a feature at a threshold, or a leaf. -/
inductive Entry (β : Type) where
  | split (feature : Nat) (threshold : Float)
  | leaf (value : β)
  deriving Repr, Inhabited, BEq

/-- The nodes of a tree in preorder. -/
def preorder {β : Type} {n d : Nat} : DecisionTree.Node Float β n d → Array (Entry β)
  | .leaf value => #[.leaf value]
  | .split feature threshold left right =>
    #[.split feature.val threshold] ++ preorder left ++ preorder right

/-- Throw unless `got` has the nodes of `expected`: the same splits, bit for bit, and leaves that
`sameLeaf` accepts. -/
def assertNodes {β : Type} [Repr β] (label : String) (sameLeaf : String → β → β → IO Unit)
    (got expected : Array (Entry β)) : IO Unit := do
  expect s!"{label}: {got.size} nodes, expected {expected.size}" (got.size == expected.size)
  for i in [0:got.size] do
    match got[i]!, expected[i]! with
    | .split f t, .split f' t' =>
      expect s!"{label}: node {i} splits feature {f} at {t}, expected {f'} at {t'}"
        (f == f' && t == t')
    | .leaf v, .leaf v' => sameLeaf s!"{label}: leaf {i}" v v'
    | g, e => throw <| IO.userError s!"{label}: node {i} is {repr g}, expected {repr e}"

/-- Leaf means within `1e-15`. -/
def closeLeaf (msg : String) (x y : Float) : IO Unit := Harness.assertApprox msg x y 1e-15

/-- Equal labels. -/
def sameLabel {β : Type} [BEq β] [ToString β] (msg : String) (x y : β) : IO Unit :=
  expect s!"{msg}: {x}, expected {y}" (x == y)

/-- Throw unless the two arrays agree entry by entry within `tol`. -/
def assertValues (label : String) (got expected : Array Float) (tol : Float) : IO Unit := do
  expect s!"{label}: {got.size} values, expected {expected.size}" (got.size == expected.size)
  for i in [0:got.size] do
    Harness.assertApprox s!"{label}[{i}]" got[i]! expected[i]! tol

/-- The rows of a batch of two features. -/
def rowsOf {n : Nat} (x : Tensor Float [n, 2]) : Array (Tensor Float [2]) :=
  (Array.finRange n).map (Tensor.unstack x)

/-- The entries of a vector. -/
def valuesOf {β : Type} [Storage β] {n : Nat} (y : Tensor β [n]) : Array β :=
  (Array.finRange n).map y.getScalar

/-- A vector with the entries of `values`. -/
def vectorOf {β : Type} [Storage β] [Inhabited β] (n : Nat) (values : Array β) : Tensor β [n] :=
  Tensor.ofFn fun i => values[i.val]!

/-- The mean of `(prediction - target)²`, summed left to right. -/
def meanSquaredError (predictions targets : Array Float) : Float :=
  (predictions.zip targets).foldl (fun acc (p, y) => acc + (p - y) * (p - y)) 0 /
    predictions.size.toFloat

/-- The share of `predicted` equal to `expected`. -/
def accuracy (predicted expected : Array String) : Float :=
  ((predicted.zip expected).filter fun (p, y) => p == y).size.toFloat / expected.size.toFloat

/-! The data and the values that `classical_reference.py trees` prints. -/

section Reference

/-- Sixteen rows over two features, uniform on `[-2, 2]` and rounded to two decimals. -/
def input : Tensor Float [16, 2] :=
  [[1.48, -0.85], [0.41, 1.11], [0.86, 1.66], [1.44, 1.67], [-1.89, -0.25], [-0.06, -1.74],
    [-1.98, 1.32], [1.93, 1.14], [-0.74, 0.82], [-0.8, 0.96], [-0.88, 1.13], [1.95, 1.94],
    [1.53, 1.65], [0.83, 0.22], [1.69, -1.64], [-0.52, 0.42]]

/-- `sin (1.5 x₀) + 0.5 x₁` plus noise of standard deviation `0.1`, rounded to two decimals. -/
def target : Tensor Float [16] :=
  [0.19, 1.07, 1.64, 1.72, -0.42, -0.91, 0.5, 0.78, -0.48, -0.35, -0.42, 1.11, 1.48, 1.04, -0.32,
    -0.31]

/-- The variance of `target`, the error of predicting its mean. -/
def variance : Float := 0.7142124999999999

/-- `DecisionTreeRegressor(max_depth=1)`. -/
def regressionTree1 : Array (Entry Float) :=
  #[.split 0 (-0.06), .leaf (-0.34142857142857147), .leaf (0.9677777777777778)]

/-- The training error of `regressionTree1`. -/
def regressionMSE1 : Float := 0.29240257936507935

/-- `DecisionTreeRegressor(max_depth=2)`. -/
def regressionTree2 : Array (Entry Float) :=
  #[.split 0 (-0.06), .split 0 (-1.98), .leaf (0.5), .leaf (-0.4816666666666667),
    .split 1 (-0.85), .leaf (-0.065), .leaf (1.262857142857143)]

/-- The training error of `regressionTree2`. -/
def regressionMSE2 : Float := 0.06935476190476189

/-- `DecisionTreeRegressor(max_depth=3)`. -/
def regressionTree3 : Array (Entry Float) :=
  #[.split 0 (-0.06), .split 0 (-1.98), .leaf (0.5), .split 0 (-0.52), .leaf (-0.396),
    .leaf (-0.91), .split 1 (-0.85), .split 0 (1.48), .leaf (0.19), .leaf (-0.32),
    .split 1 (1.14), .leaf (0.9633333333333335), .leaf (1.4875)]

/-- The training error of `regressionTree3`. -/
def regressionMSE3 : Float := 0.018028854166666664

/-- The predictions of `regressionTree3` at the training rows. -/
def regressionPredictions : Array Float :=
  #[0.19, 0.9633333333333335, 1.4875, 1.4875, -0.396, -0.91, 0.5, 0.9633333333333335, -0.396,
    -0.396, -0.396, 1.4875, 1.4875, 0.9633333333333335, -0.32, -0.396]

/-- Twenty-four training rows, labelled `a` left of `x₀ = -0.6`, then `b` above `x₁ = 0.4` and
`c` below. -/
def classInput : Tensor Float [24, 2] :=
  [[1.32, -0.56], [0.81, 1.44], [0.57, 0.19], [1.05, 0.87], [-0.13, 0.29], [0.99, -1.75],
    [0.59, 0.94], [-0.4, 0.03], [-1.09, 0.6], [1.89, -0.81], [-0.15, 1.57], [0.21, -0.31],
    [0.67, -1.88], [-1.38, 1.49], [-1.37, -1.88], [1.71, 1.01], [1.91, 1.04], [1.69, -0.62],
    [1.02, -1.34], [1.3, 0.93], [-1.23, -1.26], [-1.33, 1.28], [0.66, -0.88], [0.62, 0.74]]

/-- The training labels, three of them changed to the next class. -/
def classLabels : Array String :=
  #["a", "b", "c", "b", "c", "c", "b", "a", "a", "c", "b", "c", "c", "a", "a", "b", "b", "c", "c",
    "b", "a", "b", "c", "b"]

/-- Twelve held-out rows drawn the same way. -/
def heldOutInput : Tensor Float [12, 2] :=
  [[0.76, 1.98], [1.38, -0.28], [-1.81, -1.09], [-1.7, 1.14], [1.17, -1.14], [1.79, -0.71],
    [-0.14, 0.32], [1.99, 1.59], [-1.42, 1.57], [-1.19, 1.21], [0.69, -1.39], [-1.79, 1.72]]

/-- The held-out labels, unchanged. -/
def heldOutLabels : Array String :=
  #["b", "c", "a", "a", "c", "c", "c", "b", "a", "a", "c", "a"]

/-- `DecisionTreeClassifier(criterion="gini", max_depth=3)`. -/
def classifierTree : Array (Entry String) :=
  #[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .split 0 (1.02), .leaf "c", .leaf "c",
    .split 0 (-1.38), .leaf "a", .leaf "b"]

/-- scikit-learn's predictions at the training rows, `23/24` of them right. -/
def classifierTraining : Array String :=
  #["c", "b", "c", "b", "c", "c", "b", "a", "a", "c", "b", "c", "c", "a", "a", "b", "b", "c", "c",
    "b", "a", "b", "c", "b"]

/-- scikit-learn's predictions at the held-out rows, `11/12` of them right. -/
def classifierHeldOut : Array String :=
  #["b", "c", "a", "a", "c", "c", "c", "b", "a", "b", "c", "a"]

/-- `GradientBoostingRegressor`'s `init_`, the target mean. -/
def boostInit : Float := 0.39499999999999996

/-- The first of its twelve trees of depth 2, fitted to `target - boostInit`. -/
def boostFirstTree : Array (Entry Float) :=
  #[.split 0 (-0.06), .split 0 (-1.98), .leaf (0.10500000000000004), .leaf (-0.8766666666666666),
    .split 1 (-0.85), .leaf (-0.45999999999999996), .leaf (0.8678571428571428)]

/-- Its training error before the first stage and after each of the twelve. -/
def boostLosses : Array Float :=
  #[0.7142124999999999, 0.38533505357142855, 0.2311968284591837, 0.1457356661229337,
    0.08817337326840616, 0.05639519787850057, 0.03907674127540553, 0.02217659154370038,
    0.01449461285430671, 0.010487284545906648, 0.006262199216663617, 0.004174728262954779,
    0.0031297727907167974]

/-- Its predictions at the training rows after the twelfth stage. -/
def boostPredictions : Array Float :=
  #[0.20697229009823753, 1.0251660635924649, 1.629930519313027, 1.629930519313027,
    -0.4113832121352521, -0.8405332289297183, 0.4532439569979871, 0.8307272253292812,
    -0.3683730317370044, -0.3683730317370044, -0.3689395483620044, 1.138858005329651,
    1.4354916810498428, 0.9487768655746079, -0.27495453509969064, -0.3465405385974524]

/-- The share of the split nodes of its trees that test each feature, `23/36` and `13/36`. -/
def boostImportance : Array Float := #[0.6388888888888888, 0.3611111111111111]

/-- The rows that `bootstrapIndices 1 0` draws from sixteen. -/
def forestBootstrap0 : Array Nat := #[14, 3, 11, 7, 3, 2, 2, 12, 9, 3, 9, 2, 4, 15, 5, 13]

/-- `Random.permutation (Random.keyOf 1 1) 5`. -/
def permutationOfFive : Array Nat := #[2, 1, 4, 0, 3]

/-- `DecisionTreeRegressor(max_depth=2)` on the bootstrap sample of each of five trees at seed
`1`. -/
def forestTrees : Array (Array (Entry Float)) :=
  #[#[.split 1 (0.96), .split 0 (-0.06), .leaf (-0.46799999999999997), .leaf (0.36),
      .split 0 (1.53), .leaf (1.6514285714285715), .leaf (0.9450000000000001)],
    #[.split 1 (1.13), .split 0 (-0.06), .leaf (-0.48), .leaf (0.36), .split 1 (1.32),
      .leaf (0.64), .leaf (1.355)],
    #[.split 0 (-0.52), .split 0 (-1.98), .leaf (0.5), .leaf (-0.38), .split 1 (-1.64),
      .leaf (-0.32), .leaf (1.1757142857142857)],
    #[.split 0 (-0.06), .split 0 (-0.74), .leaf (-0.4283333333333333), .leaf (-0.91),
      .split 1 (-0.85), .leaf (-0.065), .leaf (1.1716666666666666)],
    #[.split 1 (0.82), .split 0 (-0.06), .leaf (-0.8025), .leaf (0.02), .split 1 (1.32),
      .leaf (0.7833333333333333), .leaf (1.3616666666666666)]]

/-- The mean of the five trees' predictions at the training rows. -/
def forestPredictions : Array Float :=
  #[0.37014285714285716, 1.0284285714285715, 1.3430952380952381, 1.3430952380952381,
    -0.5117666666666667, -0.5961000000000001, 0.6292857142857142, 0.9431428571428571,
    -0.5117666666666667, -0.19459999999999994, 0.22928571428571431, 1.2018095238095237,
    1.3430952380952381, 0.6174761904761905, 0.071, -0.6081]

/-- The training error of `forestPredictions`. -/
def forestMSE : Float := 0.08180294316893423

/-- `sampleFeatures 1 t k 2 1` for the trees `t < 5` and the nodes `k < 7`. -/
def sampledFeatures : Array (Array (Array Nat)) :=
  #[#[#[1], #[0], #[0], #[1], #[0], #[0], #[1]], #[#[1], #[0], #[1], #[0], #[0], #[0], #[0]],
    #[#[0], #[1], #[0], #[1], #[0], #[0], #[0]], #[#[0], #[1], #[0], #[1], #[0], #[0], #[1]],
    #[#[1], #[0], #[1], #[1], #[1], #[0], #[0]]]

/-- The predictions of the forest of seed `1` with one sampled feature at each node. -/
def sampledPredictions : Array Float :=
  #[0.6204999999999999, 1.031452380952381, 1.3461190476190477, 1.3461190476190477,
    -0.5117666666666667, -0.27060000000000006, 0.6292857142857142, 0.7416666666666666,
    -0.5117666666666667, -0.19459999999999994, 0.22928571428571431, 1.0003333333333333,
    1.3461190476190477, 0.6204999999999999, 0.41600000000000004, -0.5117666666666667]

/-- The training error of `sampledPredictions`. -/
def sampledMSE : Float := 0.13021712599914964

/-- `DecisionTreeClassifier(criterion="gini", max_depth=3)` on the bootstrap sample of each of
five trees at seed `10`. -/
def voteTrees : Array (Array (Entry String)) :=
  #[#[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .split 1 (-0.81), .leaf "c", .leaf "a",
      .split 0 (-1.38), .leaf "a", .leaf "b"],
    #[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .leaf "c", .leaf "b"],
    #[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .leaf "c", .split 0 (-1.38), .leaf "a",
      .leaf "b"],
    #[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .leaf "c", .split 0 (-1.38), .leaf "a",
      .leaf "b"],
    #[.split 1 (0.6), .split 0 (-0.4), .leaf "a", .leaf "c", .split 0 (-1.38), .leaf "a",
      .leaf "b"]]

/-- The vote of the five trees at the training rows, `23/24` of them right. -/
def voteTraining : Array String :=
  #["c", "b", "c", "b", "c", "c", "b", "a", "a", "c", "b", "c", "c", "a", "a", "b", "b", "c", "c",
    "b", "a", "b", "c", "b"]

/-- The vote of the five trees at the held-out rows, `11/12` of them right. -/
def voteHeldOut : Array String :=
  #["b", "c", "a", "a", "c", "c", "c", "b", "a", "b", "c", "a"]

end Reference

/-- The training targets as an array. -/
def targetValues : Array Float := valuesOf target

/-- The training labels as a vector. -/
def classLabelVector : Tensor String [24] := vectorOf 24 classLabels

/-- The regression tree of depth `d` fitted to the training rows, in preorder, with its training
error. -/
def regressionFit (d : Nat) : Array (Entry Float) × Array Float :=
  let tree : DecisionTree Float Float 2 d := DecisionTree.fit .squaredError input target
  (preorder tree.root, (rowsOf input).map (DecisionTree.forward tree))

/-- The four XOR points. -/
def xorInput : Tensor Float [4, 2] := [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

/-- The regression trees of depth 1 to 3 are scikit-learn's, their training errors fall with depth
below half the variance, and the stop, tie and NaN rules hold on small inputs. -/
def checkRegression : IO Unit := do
  let (stump, constant) := regressionFit 0
  assertNodes "depth 0" closeLeaf stump #[.leaf (DecisionTree.meanOrZero targetValues)]
  Harness.assertApprox "depth-0 error vs the variance" (meanSquaredError constant targetValues)
    variance 1e-15
  let mut previous := variance
  for (d, expected, error) in [(1, regressionTree1, regressionMSE1),
      (2, regressionTree2, regressionMSE2), (3, regressionTree3, regressionMSE3)] do
    let (nodes, predictions) := regressionFit d
    assertNodes s!"regression tree of depth {d}" closeLeaf nodes expected
    let mse := meanSquaredError predictions targetValues
    Harness.assertApprox s!"training error at depth {d}" mse error 1e-15
    expect s!"the error {mse} at depth {d} is not below {previous}" (mse < previous)
    previous := mse
    if d == 3 then assertValues "depth-3 predictions" predictions regressionPredictions 1e-15
  expect s!"depth-3 error {previous} is not below half the variance and 0.05"
    (previous < variance / 2 && previous < 0.05)
  let xor : DecisionTree Float Float 2 3 :=
    DecisionTree.fit .squaredError xorInput [0.0, 1.0, 1.0, 0.0]
  assertNodes "XOR" closeLeaf (preorder xor.root) #[.leaf 0.5]
  let flat : DecisionTree Float Float 2 2 :=
    DecisionTree.fit .squaredError xorInput [3.0, 3.0, 3.0, 3.0]
  assertNodes "constant targets" closeLeaf (preorder flat.root) #[.leaf 3.0]
  let twins : DecisionTree Float Float 2 1 :=
    DecisionTree.fit .squaredError ([[0.0, 0.0], [1.0, 1.0]] : Tensor Float [2, 2]) [0.0, 1.0]
  assertNodes "equal columns" closeLeaf (preorder twins.root)
    #[.split 0 0.0, .leaf 0.0, .leaf 1.0]
  let nanRows : Tensor Float [4, 1] := Tensor.ofFlatFn fun j => #[0 / 0, 0, 1, 2][j.val]!
  let withNaN : DecisionTree Float Float 1 1 :=
    DecisionTree.fit .squaredError nanRows [5.0, 5.0, 9.0, 9.0]
  assertNodes "a NaN feature" closeLeaf (preorder withNaN.root)
    #[.split 0 0.0, .leaf 5.0, .leaf 9.0]
  let nan : Tensor Float [1] := Tensor.ofFlatFn fun _ => 0 / 0
  expect "a NaN input does not go left" (DecisionTree.forward withNaN nan == 5)
  let half : DecisionTree Float Float 1 1 := { root := .split 0 0.5 (.leaf 1) (.leaf 2) }
  for (x, expected) in [(0.5, 1.0), (0.75, 2.0), (-1.0, 1.0)] do
    let row : Tensor Float [1] := Tensor.ofFlatFn fun _ => x
    expect s!"x = {x} reached {DecisionTree.forward half row}, expected {expected}"
      (DecisionTree.forward half row == expected)

/-- The Gini tree of depth 3 is scikit-learn's and so are its predictions, the depth-0 fit is the
first majority label, the XOR, tie and impurity rules hold on small inputs, and the fit with the
labels coded as floats is the String tree with coded leaves. -/
def checkClassifier : IO Unit := do
  let tree : DecisionTree Float String 2 3 :=
    DecisionTree.fit .gini classInput classLabelVector
  assertNodes "classification tree" sameLabel (preorder tree.root) classifierTree
  let training := (rowsOf classInput).map (DecisionTree.forward tree)
  let held := (rowsOf heldOutInput).map (DecisionTree.forward tree)
  expect s!"training predictions {training}" (training == classifierTraining)
  expect s!"held-out predictions {held}" (held == classifierHeldOut)
  let stump : DecisionTree Float String 2 0 :=
    DecisionTree.fit .gini classInput classLabelVector
  assertNodes "depth 0" sameLabel (preorder stump.root) #[.leaf "b"]
  let baseline := accuracy (Array.replicate 24 "b") classLabels
  let trained := accuracy training classLabels
  expect s!"training accuracy {trained}, depth-0 accuracy {baseline}"
    (baseline == 9 / 24 && trained == 23 / 24 && 1 - trained < (1 - baseline) / 2)
  expect s!"held-out accuracy {accuracy held heldOutLabels}"
    (accuracy held heldOutLabels == 11 / 12)
  let xor : DecisionTree Float Nat 2 3 :=
    DecisionTree.fit .gini xorInput (vectorOf 4 #[0, 1, 1, 0])
  assertNodes "XOR" sameLabel (preorder xor.root) #[.leaf 0]
  let separable : DecisionTree Float String 2 2 :=
    DecisionTree.fit .gini xorInput (vectorOf 4 #["p", "p", "q", "q"])
  assertNodes "separable" sameLabel (preorder separable.root)
    #[.split 0 0.0, .leaf "p", .leaf "q"]
  for (labels, expected) in [(#["b", "a", "a", "b"], "b"), (#["b", "a", "a"], "a"),
      (#["c"], "c"), (#[], "")] do
    let got := DecisionTree.majorityLabel labels
    expect s!"majorityLabel {labels} = {got}, expected {expected}" (got == expected)
  for (labels, gini, weighted) in ([(#["a", "b", "c"], 2 / 3, 2), (#["a", "a", "b", "b"], 0.5, 2),
      (#["a", "a", "a", "b"], 3 / 8, 1.5), (#["a"], 0, 0), (#[], 0, 0)] :
      List (Array String × Float × Float)) do
    let g := DecisionTree.gini (α := Float) labels
    let w := DecisionTree.giniWeighted (α := Float) labels
    expect s!"gini {labels} = {g}, giniWeighted = {w}" (g == gini && w == weighted)
  let code (label : String) : Float := if label == "a" then 0 else if label == "b" then 1 else 2
  let coded : DecisionTree Float Float 2 3 :=
    DecisionTree.fit .gini classInput (vectorOf 24 (classLabels.map code))
  let codedLeaves : Array (Entry Float) := (preorder tree.root).map fun
    | .split f t => .split f t
    | .leaf label => .leaf (code label)
  assertNodes "Gini tree of the coded labels" sameLabel (preorder coded.root) codedLeaves

/-- `.mseLoss` of a prediction and a target, a program over the prediction, then the target. -/
def mseProgram : ∀ {β : Type}, [Storage β] → [Context β] → Program β ([[16]] ++ [[16]]) .scalar :=
  fun {β} _ _ {m} _ _ => fun prediction target =>
    TorchLean.Ops.apply (m := m) (α := β) (.mseLoss .mean) (prediction, target, ())

/-- `.mseLoss` in the pure interpreter, at a pack of arguments. -/
def mseAt : TensorPack Float ([[16]] ++ [[16]]) → Float
  | .cons p (.cons y .nil) => (Id.run (mseProgram (β := Float) (m := Id) p y)).item

/-- The predictions of a boosted ensemble at the training rows. -/
def boostedPredictions {k : Nat} (model : GradientBoostedTrees Float 2 k 2) : Tensor Float [16] :=
  Tensor.mapLeading [16] (GradientBoostedTrees.forward model) input

/-- The residuals of `model` are `-(16 / 2)` times the tape's gradient of `.mseLoss` with respect
to its predictions, bit for bit, and the tape's gradient agrees with central differences. -/
def checkResiduals {k : Nat} (label : String) (model : GradientBoostedTrees Float 2 k 2) :
    IO Unit := do
  let graph ← Program.lowerToTypedGraph (α := Float) (paramShapes := [[16]])
    (inputShapes := [[16]]) mseProgram
  let arguments : TensorPack Float ([[16]] ++ [[16]]) :=
    .cons (boostedPredictions model) (.cons target .nil)
  let (gradients, _) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  match gradients with
  | .cons gradient _ =>
    let residuals := valuesOf (GradientBoostedTrees.residuals model input target)
    assertValues s!"{label}: residuals vs -8 times the tape's gradient" residuals
      ((valuesOf gradient).map (-8 * ·)) 0
  checkPack s!"{label}: mseLoss gradient vs central differences" 1e-6 1e-8 mseAt arguments
    gradients 0

/-- The ensemble before any tree: no trees, shrinkage `0.3`, and the target mean as its base
prediction, scikit-learn's default `init` for squared error. -/
def start : GradientBoostedTrees Float 2 0 2 :=
  { trees := Tensor.ofFn fun i => i.elim0, lr := 0.3,
    initialPrediction := DecisionTree.meanOrZero targetValues }

/-- `steps` calls of `trainStep` from `model`, with the loss each returns before its update. -/
def boost : (steps : Nat) → {k : Nat} → GradientBoostedTrees Float 2 k 2 → Array Float →
    Array Float × (Σ n, GradientBoostedTrees Float 2 n 2)
  | 0, _, model, losses => (losses, ⟨_, model⟩)
  | s + 1, _, model, losses =>
    let (loss, next) := GradientBoostedTrees.trainStep model input target
    boost s next (losses.push loss.item)

/-- Twelve boosting steps are scikit-learn's twelve stages, each lowers the loss by the
least-squares amount, and the residuals are the tape's negative gradient. -/
def checkBoosting : IO Unit := do
  Harness.assertApprox "base prediction" start.initialPrediction boostInit 1e-15
  checkResiduals "before boosting" start
  let (losses, ⟨n, model⟩) := boost 12 start #[]
  expect s!"{n} trees" (n == 12)
  let final := (GradientBoostedTrees.trainStep model input target (some default)).1.item
  assertValues "losses" (losses.push final) boostLosses 1e-15
  let predictions := valuesOf (boostedPredictions model)
  assertValues "predictions after twelve steps" predictions boostPredictions 1e-15
  Harness.assertApprox "final loss" (meanSquaredError predictions targetValues) final 1e-15
  for i in [0:12] do
    expect s!"step {i} raised the loss" ((losses.push final)[i + 1]! < losses[i]!)
  expect s!"final loss {final} is not below half of {losses[0]!} and 0.01"
    (final < losses[0]! / 2 && final < 0.01)
  for i in [0:12] do
    let tree ← if hi : i < n then pure (model.trees.getScalar ⟨i, hi⟩)
      else throw <| IO.userError s!"no tree {i}"
    let outputs := (rowsOf input).map (DecisionTree.forward tree)
    let meanSquare := outputs.foldl (fun acc h => acc + h * h) 0 / 16
    Harness.assertApprox s!"step {i}: the decrease vs (2 lr - lr²) mean h²"
      ((losses.push final)[i + 1]!) (losses[i]! - (2 * 0.3 - 0.3 * 0.3) * meanSquare) 1e-15
    if i == 0 then assertNodes "first tree" closeLeaf (preorder tree.root) boostFirstTree
  let importance := valuesOf (GradientBoostedTrees.featureImportance model)
  assertValues "feature importance" importance boostImportance 1e-15
  Harness.assertApprox "importances sum to one" (importance.foldl (· + ·) 0) 1 1e-15
  expect "no trees give importances other than zero"
    (valuesOf (GradientBoostedTrees.featureImportance start) == #[0, 0])
  let (_, leafOnly) := GradientBoostedTrees.trainStep start input target (some { root := .leaf 1 })
  expect "a tree without splits gives importances other than zero"
    (valuesOf (GradientBoostedTrees.featureImportance leafOnly) == #[0, 0])
  checkResiduals "after twelve steps" model

/-- The regression forest of seed `1`: five trees of depth 2 on bootstrap samples, with
`maxFeatures` sampled features at each node. -/
def regressor (maxFeatures : Nat := 2) (seed : Nat := 1) : RandomForest Float Float 5 2 2 :=
  RandomForest.fit .squaredError input target (by decide) seed maxFeatures

/-- The predictions of a regression forest at the training rows. -/
def forestOutputs {k : Nat} (forest : RandomForest Float Float k 2 2) : Array Float :=
  (rowsOf input).map fun row => (RandomForest.mean forest row).item

/-- The preorders of the trees of a regression forest. -/
def forestNodes {k : Nat} (forest : RandomForest Float Float k 2 2) :
    Array (Array (Entry Float)) :=
  (valuesOf forest.trees).map (preorder ·.root)

/-- Bootstrap samples and sampled features are the Python copy's, the forest's trees are
scikit-learn's on its samples, and its mean lowers the training error below half the variance. -/
def checkRegressor : IO Unit := do
  expect "splitmix64 0 is not Vigna's first output"
    (TorchLean.Random.splitmix64 0 == 0xe220a8397b1dcdaf)
  let sample := (RandomForest.bootstrapIndices (batch := 16) 1 0 (by decide)).map (·.val)
  expect s!"bootstrap sample {sample}" (sample == forestBootstrap0)
  expect "the bootstrap sample repeats no row" (sample.toList.eraseDups.length < 16)
  let shuffled := (TorchLean.Random.permutation (TorchLean.Random.keyOf 1 1) 5).map (·.val)
  expect s!"permutation {shuffled}" (shuffled == permutationOfFive)
  for seed in [0:4] do
    for tree in [0:3] do
      for node in [0:7] do
        for count in [0, 1, 3, 5, 7] do
          let features := (RandomForest.sampleFeatures seed tree node 5 count).map (·.val)
          expect s!"sampleFeatures {seed} {tree} {node} 5 {count} = {features}"
            (features.size == min count 5 &&
              (List.range (features.size - 1)).all fun i => features[i]! < features[i + 1]!)
  let forest := regressor
  for ((nodes, expected), t) in ((forestNodes forest).zip forestTrees).zipIdx do
    assertNodes s!"forest tree {t}" closeLeaf nodes expected
  let outputs := forestOutputs forest
  assertValues "forest predictions" outputs forestPredictions 1e-15
  let error := meanSquaredError outputs targetValues
  Harness.assertApprox "forest training error" error forestMSE 1e-15
  expect s!"forest error {error} is not below half the variance and 0.1"
    (error < variance / 2 && error < 0.1)
  expect "the same seed gave another forest" (forestNodes regressor == forestNodes forest)
  expect "seed 2 gave the forest of seed 1"
    (forestNodes (regressor (seed := 2)) != forestNodes forest)
  for t in [0:5] do
    for node in [0:7] do
      let features := (RandomForest.sampleFeatures 1 t node 2 1).map (·.val)
      expect s!"sampleFeatures 1 {t} {node} 2 1 = {features}"
        (features == (sampledFeatures[t]!)[node]!)
  let sampled := forestOutputs (regressor (maxFeatures := 1))
  assertValues "one sampled feature" sampled sampledPredictions 1e-15
  Harness.assertApprox "one sampled feature: training error"
    (meanSquaredError sampled targetValues) sampledMSE 1e-15
  expect "one sampled feature: the error is not below half the variance"
    (meanSquaredError sampled targetValues < variance / 2)
  for (nodes, t) in (forestNodes (regressor (maxFeatures := 0))).zipIdx do
    let rows := RandomForest.bootstrapIndices (batch := 16) 1 t (by decide)
    assertNodes s!"no features: tree {t}" closeLeaf nodes
      #[.leaf (DecisionTree.meanOrZero (rows.map target.getScalar))]
  let leaves : RandomForest Float Float 3 2 2 :=
    { trees := vectorOf 3 (#[{ root := .leaf 1 }, { root := .leaf 2 },
        { root := .split 0 0 (.leaf 6) (.leaf 0) }] : Array (DecisionTree Float Float 2 2)) }
  for (x, expected) in [(-1.0, 3.0), (1.0, 1.0)] do
    let row : Tensor Float [2] := Tensor.ofFlatFn fun _ => x
    let mean := (RandomForest.mean leaves row).item
    expect s!"the forest of 1, 2 and a split predicts {mean} at {x}, expected {expected}"
      (mean == expected)
  let empty : RandomForest Float Float 0 2 2 := { trees := Tensor.ofFn fun i => i.elim0 }
  expect "an empty forest does not predict 0" (forestOutputs empty == Array.replicate 16 0)

/-- A classification forest of five trees with one leaf each, labelled `labels`. -/
def votes (labels : Array String) : RandomForest Float String 5 0 2 :=
  { trees := vectorOf 5 (labels.map fun label =>
      ({ root := .leaf label } : DecisionTree Float String 2 0)) }

/-- The trees of the forest of seed `10` are scikit-learn's on its samples, their unit vote
classifies `23/24` training and `11/12` held-out rows, and ties go to the earliest tree. -/
def checkVote : IO Unit := do
  let forest : RandomForest Float String 5 3 2 :=
    RandomForest.fit .gini classInput classLabelVector (by decide) 10
  for ((tree, expected), t) in ((valuesOf forest.trees).zip voteTrees).zipIdx do
    assertNodes s!"vote tree {t}" sameLabel (preorder tree.root) expected
  let training := (rowsOf classInput).map (RandomForest.vote forest)
  let held := (rowsOf heldOutInput).map (RandomForest.vote forest)
  expect s!"training votes {training}" (training == voteTraining)
  expect s!"held-out votes {held}" (held == voteHeldOut)
  expect s!"vote accuracy {accuracy training classLabels} and {accuracy held heldOutLabels}"
    (accuracy training classLabels == 23 / 24 && accuracy held heldOutLabels == 11 / 12)
  let x : Tensor Float [2] := [0.0, 0.0]
  for (labels, expected) in [(#["b", "a", "b", "a", "c"], "b"), (#["a", "b", "b", "a", "c"], "a"),
      (#["c", "a", "b", "a", "b"], "a"), (#["x", "x", "y", "y", "y"], "y")] do
    let got := RandomForest.vote (votes labels) x
    expect s!"the vote of {labels} is {got}, expected {expected}" (got == expected)
  let empty : RandomForest Float String 0 0 2 :=
    { trees := Tensor.ofFn fun i => i.elim0 }
  expect "an empty forest does not predict the empty label"
    (RandomForest.vote empty x == "")

/-- The importances of ten one-split trees, three on feature `0` and seven on feature `1`, are the
floats `0.3` and `0.7`: the exact ratios rounded once. -/
def checkImportanceRounding : IO Unit := do
  let model : GradientBoostedTrees Float 2 10 1 :=
    { trees := Tensor.ofFn fun i =>
        { root := .split (if i.val < 3 then 0 else 1) 0 (.leaf 0) (.leaf 0) }
      lr := 1, initialPrediction := 0 }
  let importance := valuesOf (GradientBoostedTrees.featureImportance model)
  expect s!"importances of three and seven of ten splits: {importance}"
    (importance == #[0.3, 0.7])

/-- Run every check. -/
def run : IO Unit := do
  checkRegression
  checkClassifier
  checkBoosting
  checkImportanceRounding
  checkRegressor
  checkVote
  IO.println "trees: CART, Gini, boosting and forests against scikit-learn, learning: ok"

end TorchLeanTest.Models.Trees

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Dual.Nested
public import TorchLean.NN.Models.KNN
public import TorchLean.Tensor.Literal
public import TorchLeanExamples.Models.Classical.KNN
public import TorchLeanTest.Harness.Gradient
public import TorchLean.Tensor.ConfiguredBinary
public meta import TorchLean.NN.Models.KNN
public meta import TorchLean.Tensor.ConfiguredBinary

/-!
# k-nearest neighbors

`TorchLean.KNN`'s classifiers and regressor against scikit-learn, its tie, NaN and overflow rules
against closed forms, and the derivatives of its predictions on dual numbers against PyTorch and
central differences. The scikit-learn and PyTorch values come from
`scripts/checks/classical_reference.py knn`, run with NumPy 2.5.0, scikit-learn 1.7.2 and PyTorch
2.13.0 on `numpy.random.default_rng(7)`.

* Guide: the four-point example of the guide's API chapter,
  `TorchLeanExamples.Models.Classical.KNN`, gives `"blue"` with two of three votes and `"orange"`,
  and the vote share `2/3` within `1e-16`, the values its `leanOutput` blocks print.
* scikit-learn: thirty training rows in three clusters and twelve held-out queries. Under the
  Euclidean distance and under a Manhattan distance passed as `metric`, `classify` with one and
  five neighbors, counting labels by hash and in order, gives `KNeighborsClassifier`'s labels, and
  its vote share is the largest `predict_proba` within `1e-15`. `predict` with four neighbors gives
  `KNeighborsRegressor`'s predictions with uniform and distance weights within `1e-13`, tens of
  ulps of values below `7`. The script uses the k-d tree, which computes each distance from the
  differences as `Tensor.dist` does, and checks that no query has a tie at the
  `k`-th neighbor or in a vote, where scikit-learn's own rules would enter: the smallest gap after
  the `k`-th neighbor is `1.3e-3`. Query 4 is training row 16, an exact match.
* Learning: with one neighbor every training row gets its own label under both distances. With
  five neighbors the held-out accuracy is `10/12` under the Euclidean distance and `8/12` under the
  Manhattan one, twice the chance level `1/3` at least. The held-out squared error of the
  regressors against the plane `x₀ + 2 x₁` that generated the targets is scikit-learn's within
  `1e-13`, below `0.2`, and below half of the mean target's error `3.011`.
* Rules: equal distances go by dataset position, NaN distances after every other, a vote tie to
  the label of the closest neighbor among the tied labels, `k = 0` and an empty dataset to `none`
  under both counters, the vote share divides by the neighbors that exist, and the counter decides
  which labels are the same. A query where the Euclidean and Manhattan distances disagree is
  classified differently by the two.
* Regression: the uniform mean, the inverse-distance weights, the exact-match rule even next to a
  subnormal distance, dataset order among more than `k` exact matches, and both rescalings. At
  distances `2^-1000` and `2^-999` the weighted mean of `2^40` and `2^42` is exactly `2^41`,
  although `2^1000 · 2^40` overflows. scikit-learn squares the differences, which underflow, and
  returns the exact-match mean `2.5 · 2^40`. When the rescaled sum overflows too, the weights are
  divided by their total first, and an overflowing uniform sum divides each target first.
* Derivatives: the derivative of the distance-weighted prediction in the query, on dual numbers,
  is PyTorch's float64 autograd within `1e-12` and the central difference at step `1e-6` within
  `1e-8` at the eleven queries without an exact match: the script finds NumPy's central
  differences within `4.9e-10` of PyTorch, and the step moves no distance across the gap after the
  fourth neighbor. The uniform prediction has derivative exactly `1/4` in each of the four nearest
  targets, `0` in the others, and `0` in the query. Inside both overflow branches a target whose
  value is zero keeps its derivative, `1/3` and `1/2`, as the comments of `KNN.lean` say.
-/

@[expose] public section

namespace TorchLeanTest.Models.KNN

open TorchLean
open TorchLeanTest.Harness.Gradient
open TorchLeanTest.Harness (expect)
open TorchLeanExamples.Models.Classical.KNN (apiPoint apiKnn)

/-! The data and the expected values that `classical_reference.py knn` prints. -/

section Reference

/-- Ten rows of `0.6 normal` around each of `(0, 0)`, `(2, 0)` and `(1, 1.7)`, rounded to two
decimals and shuffled. -/
def points : Array (Tensor Float [2]) :=
  #[[1.82, 0.77], [1.07, 1.74], [-0.81, -0.27], [0.06, -0.56], [1.24, 0.16], [0.0, 0.18],
    [-0.27, -0.59], [0.89, 2.11], [0.26, 1.75], [0.96, 2.1], [1.98, 0.53], [0.49, -0.32],
    [1.97, 0.07], [1.46, 0.98], [2.09, -0.11], [1.86, 1.29], [1.65, -0.07], [-0.16, -0.53],
    [-1.14, -0.77], [0.04, 0.8], [-0.02, 0.42], [1.41, -0.49], [0.29, 0.21], [1.52, 1.77],
    [0.89, -0.14], [1.08, -0.29], [1.04, 2.05], [-0.3, -0.37], [2.64, -0.48], [0.62, 2.9]]

/-- The cluster of each row of `points`. -/
def labels : Array Nat :=
  #[2, 2, 0, 0, 1, 0, 0, 2, 2, 2, 1, 1, 1, 2, 1, 2, 1, 0, 0, 0, 0, 1, 0, 2, 1, 1, 2, 0, 1, 2]

/-- `x₀ + 2 x₁ + 0.1 normal` at each row of `points`, rounded to two decimals. -/
def targets : Array Float :=
  #[3.32, 4.52, -1.2, -1.1, 1.53, 0.4, -1.46, 5.09, 3.65, 5.16, 3.0, -0.03, 2.18, 3.42, 1.94, 4.41,
    1.62, -1.22, -2.62, 1.51, 0.85, 0.26, 0.51, 5.03, 0.52, 0.52, 5.36, -1.12, 1.62, 6.44]

/-- Twelve held-out queries drawn like `points`, around the centers of `queryLabels`. -/
def queries : Array (Tensor Float [2]) :=
  #[[0.95, 1.72], [1.37, 0.16], [0.49, 2.28], [2.12, 0.05], [1.65, -0.07], [-0.2, 1.02],
    [1.22, 0.42], [1.51, 0.65], [1.45, 1.19], [0.47, 0.08], [1.08, 0.75], [1.87, 1.66]]

/-- The cluster each query was drawn from. -/
def queryLabels : Array Nat := #[2, 1, 2, 1, 1, 2, 2, 2, 2, 0, 1, 2]

/-- The held-out squared error of the mean training target against the plane `x₀ + 2 x₁`. -/
def meanTargetError : Float := 3.0111245555555555

/-- The outputs of scikit-learn's estimators at the queries under one distance. -/
structure Expected where
  /-- `KNeighborsClassifier(n_neighbors=1).predict`. -/
  labels1 : Array Nat
  /-- `KNeighborsClassifier(n_neighbors=5).predict`. -/
  labels5 : Array Nat
  /-- The largest entry of each row of `KNeighborsClassifier(n_neighbors=5).predict_proba`. -/
  share5 : Array Float
  /-- `KNeighborsRegressor(n_neighbors=4).predict`. -/
  uniform : Array Float
  /-- Its held-out squared error against the plane `x₀ + 2 x₁`. -/
  uniformError : Float
  /-- `KNeighborsRegressor(n_neighbors=4, weights="distance").predict`. -/
  distance : Array Float
  /-- Its held-out squared error against the plane `x₀ + 2 x₁`. -/
  distanceError : Float

/-- scikit-learn's values under the Euclidean distance, `metric="euclidean"`. -/
def euclidean : Expected where
  labels1 := #[2, 1, 2, 1, 1, 0, 1, 2, 2, 0, 2, 2]
  labels5 := #[2, 1, 2, 1, 1, 0, 1, 2, 2, 0, 1, 2]
  share5 := #[1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 0.6, 1.0, 0.6, 0.6, 1.0]
  uniform := #[5.0325, 1.0475, 4.815, 2.185, 1.8175000000000001, 1.6025, 1.7725000000000002,
    2.8175, 4.045, 0.35, 2.1975, 4.345000000000001]
  uniformError := 0.17505781249999988
  distance := #[4.862395504364419, 1.287034487321588, 4.843064228956261, 2.1211893670017554, 1.62,
    1.5301959561832292, 1.7272641720138926, 2.9587451073098894, 3.88337585270612,
    0.3709451154630435, 2.4079139408249426, 4.483129637855451]
  distanceError := 0.10652326589313772

/-- scikit-learn's values under the Manhattan distance, `metric="manhattan"`. -/
def manhattanExpected : Expected where
  labels1 := #[2, 1, 2, 1, 1, 0, 1, 2, 2, 0, 2, 2]
  labels5 := #[2, 1, 2, 1, 1, 0, 1, 1, 2, 0, 2, 2]
  share5 := #[1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.6, 1.0, 0.6, 0.6, 1.0]
  uniform := #[5.0325, 1.3975, 5.085, 2.185, 1.8175000000000001, 1.6025, 2.1175, 2.8175, 4.045,
    0.35, 3.1975, 4.32]
  uniformError := 0.15983072916666655
  distance := #[4.862952218430034, 1.4724712643678157, 5.092180331592097, 2.1184411873210323, 1.62,
    1.4881008485712377, 1.930698177272497, 2.989362103755777, 3.8809319138068274,
    0.34604549765716797, 3.1266108331520552, 4.454713914533694]
  distanceError := 0.11588099271621526

/-- PyTorch's float64 gradient in the query of the distance-weighted prediction over the four
nearest neighbors, at every query but query 4, which is an exact match. -/
def distanceGradient : Array (Float × Float) :=
  #[(-1.3409696392800758, 0.23322148077322663), (-0.6344465542830926, 0.13550483321764284),
    (0.6674000436386653, 0.22853304344884684), (-0.012255710346367861, 0.6519610246613687),
    (0.0756354392719904, 0.8121188205921235), (0.3343341666368504, 1.1388302973985165),
    (0.48728271266261475, 0.936589926724649), (0.1494598548429903, 1.4925203011129364),
    (-0.1739938819460992, 0.3455044734355121), (0.9331573685288652, 1.1358639368687828),
    (-0.38429630871678044, 0.40368357017409856)]

end Reference

/-- The Manhattan distance `|x₀ - y₀| + |x₁ - y₁|`, summed from the left as scikit-learn does. -/
def manhattan (x y : Tensor Float [2]) : Float :=
  Tensor.foldl (fun total value => total + Float.abs value) 0 (x - y)

/-- The classifier of `k` neighbors over the labelled training rows. -/
def classifier (k : Nat) : TorchLean.KNN Float Nat 2 := { k, dataset := points.zip labels }

/-- The regressor of `k` neighbors over the training targets. -/
def regressor (k : Nat) : TorchLean.KNN Float Float 2 := { k, dataset := points.zip targets }

/-- The second coordinate added twice to the first, the plane the targets were drawn around. -/
def plane (q : Tensor Float [2]) : Float := q.toArray[0]! + 2 * q.toArray[1]!

/-- The label `KNN.classify` chooses for `q` under `metric`, with labels counted by `counter`. -/
def winner {β : Type} {n : Nat} [BEq β] [Hashable β] (knn : TorchLean.KNN Float β n)
    (q : Tensor Float [n])
    (metric : Tensor Float [n] → Tensor Float [n] → Float := Tensor.dist)
    (counter : TorchLean.KNN.Counter β := .hash) : Option β :=
  (TorchLean.KNN.classify Float β n knn q (metric := metric) (counter := counter)).map (·.label)

/-- The vote share of `vote`, or `-1` when there was no vote. -/
def share {β : Type} (vote : Option (TorchLean.KNN.Vote β)) : Float :=
  (vote.map (·.share Float)).getD (-1)

/-- The four checks of the guide's API chapter on its example `apiKnn`, which the guide evaluates
only when it is built: the three nearest points to `(0.2, 0.1)` are blue, blue and orange, so blue
wins two of three votes, and those to `(2.9, 3.5)` orange, orange and blue. The ordered counter
agrees. -/
def run.checkGuide : IO Unit := do
  let near := apiPoint 0.2 0.1
  let far := apiPoint 2.9 3.5
  let vote := TorchLean.KNN.classify Float String 2 apiKnn near
  expect "guide: the vote near the blue points"
    (vote == some { label := "blue", votes := 2, neighbors := 3 })
  expect "guide: classify near the orange points" (winner apiKnn far == some "orange")
  expect "guide: the ordered counter disagrees"
    (winner apiKnn near (counter := .ordered) == some "blue" &&
      winner apiKnn far (counter := .ordered) == some "orange")
  Harness.assertApprox "guide: vote share" (share vote) (2 / 3) 1e-16

/-- The distances of the scikit-learn comparison, with their expected values. -/
def metrics : List (String × (Tensor Float [2] → Tensor Float [2] → Float) × Expected) :=
  [("euclidean", Tensor.dist, euclidean), ("manhattan", manhattan, manhattanExpected)]

/-- Under both distances, the classifiers and the regressor agree with scikit-learn at every
query, the nearest neighbor recovers every training label, the classifier of five neighbors
reaches twice the chance accuracy on the held-out queries, and the regressors' held-out errors are
scikit-learn's and below half of the mean target's. -/
def checkScikitLearn : IO Unit := do
  for (name, metric, expected) in metrics do
    let mut correct := 0
    let mut uniformError : Float := 0
    let mut distanceError : Float := 0
    for i in [0:12] do
      let q := queries[i]!
      let label1 := winner (classifier 1) q (metric := metric)
      let vote5 := TorchLean.KNN.classify Float Nat 2 (classifier 5) q (metric := metric)
      let label5 := vote5.map (·.label)
      expect s!"{name}: classify with one neighbor at query {i} gave {label1}"
        (label1 == some expected.labels1[i]!)
      expect s!"{name}: classify with five neighbors at query {i} gave {label5}"
        (label5 == some expected.labels5[i]!)
      expect s!"{name}: the ordered counter at query {i}"
        (TorchLean.KNN.classify Float Nat 2 (classifier 5) q (metric := metric)
          (counter := .ordered) == vote5)
      expect s!"{name}: five neighbors voted at query {i}" (vote5.map (·.neighbors) == some 5)
      Harness.assertApprox s!"{name}: vote share at query {i}" (share vote5) expected.share5[i]!
        1e-15
      expect s!"{name}: vote share of one neighbor at query {i}"
        (share (TorchLean.KNN.classify Float Nat 2 (classifier 1) q (metric := metric)) == 1)
      if label5 == some queryLabels[i]! then correct := correct + 1
      let uniform := TorchLean.KNN.predict Float 2 (regressor 4) q (metric := metric)
      let distance :=
        TorchLean.KNN.predict Float 2 (regressor 4) q (weights := .distance) (metric := metric)
      Harness.assertApprox s!"{name}: uniform prediction at query {i}" uniform
        expected.uniform[i]! 1e-13
      Harness.assertApprox s!"{name}: distance-weighted prediction at query {i}" distance
        expected.distance[i]! 1e-13
      uniformError := uniformError + (uniform - plane q) ^ 2
      distanceError := distanceError + (distance - plane q) ^ 2
    for i in [0:30] do
      expect s!"{name}: the nearest neighbor of training row {i} is not its own label"
        (winner (classifier 1) points[i]! (metric := metric) == some labels[i]!)
    expect s!"{name}: held-out accuracy {correct}/12 is below twice the chance level"
      (3 * correct ≥ 2 * 12)
    for (weights, error, sklearnError) in
        [("uniform", uniformError / 12, expected.uniformError),
          ("distance", distanceError / 12, expected.distanceError)] do
      Harness.assertApprox s!"{name}: held-out error of {weights} weights" error sklearnError 1e-13
      expect (s!"{name}: held-out error {error} of {weights} weights is not below 0.2 and " ++
        "half of the mean target's") (error < 0.2 && error < meanTargetError / 2)
  let hits (predicted : Array Nat) := ((predicted.zip queryLabels).filter fun (a, b) => a == b).size
  expect "the held-out accuracies are not scikit-learn's 10/12 and 8/12"
    (hits euclidean.labels5 == 10 && hits manhattanExpected.labels5 == 8)

/-- Labels in neighbor order. -/
def neighborLabels {n : Nat} (knn : TorchLean.KNN Float String n) (q : Tensor Float [n])
    (metric : Tensor Float [n] → Tensor Float [n] → Float := Tensor.dist) :
    Array String :=
  (TorchLean.KNN.nearest Float String n knn q (metric := metric)).map (·.2)

/-- The rules of `KNN.lean`'s docstrings on small datasets, where every answer is a closed form:
dataset order among equal distances, NaN distances last, vote ties to the closest tied label,
empty neighborhoods, the vote share's denominator, a custom counter and a custom metric. -/
def checkRules : IO Unit := do
  let origin : Tensor Float [2] := [0.0, 0.0]
  -- Three points at distance exactly `1`: dataset order decides the nearest, `A` before `B`.
  let ring : TorchLean.KNN Float String 2 :=
    { k := 1, dataset := #[([1.0, 0.0], "A"), ([0.0, 1.0], "B"), ([-1.0, 0.0], "B")] }
  expect "equal distances: the first in the dataset is the nearest"
    (winner ring origin == some "A" &&
      winner { ring with dataset := ring.dataset.reverse } origin == some "B")
  expect "equal distances: three neighbors in dataset order vote B"
    (neighborLabels { ring with k := 3 } origin == #["A", "B", "B"] &&
      winner { ring with k := 3 } origin == some "B" &&
      winner { ring with k := 3 } origin (counter := .ordered) == some "B")
  -- Distances 1 to 5 in a shuffled dataset: the labels in neighbor order are A, B, C, C, B, and
  -- the tie between B and C goes to B, whose closest point comes first.
  let zero : Tensor Float [1] := [0.0]
  let line : TorchLean.KNN Float String 1 :=
    { k := 5, dataset := #[([5.0], "B"), ([3.0], "C"), ([1.0], "A"), ([4.0], "C"), ([2.0], "B")] }
  expect "vote tie: neighbor order" (neighborLabels line zero == #["A", "B", "C", "C", "B"])
  expect "vote tie: the closest tied label wins"
    (winner line zero == some "B" && winner line zero (counter := .ordered) == some "B")
  let vote := TorchLean.KNN.classify Float String 1 line zero
  expect "vote tie: two of five votes" (vote == some { label := "B", votes := 2, neighbors := 5 })
  Harness.assertApprox "vote tie: share 2/5" (share vote) 0.4 1e-16
  -- A NaN distance comes after every other, and two NaN distances keep dataset order.
  let missing : Tensor Float [1] := [0 / 0]
  let nan : TorchLean.KNN Float String 1 :=
    { k := 3, dataset := #[(missing, "n1"), (missing, "n2"), ([10.0], "far")] }
  expect "NaN distances: last, in dataset order"
    (neighborLabels nan zero == #["far", "n1", "n2"] &&
      winner { nan with k := 1 } zero == some "far")
  let two : TorchLean.KNN Float String 1 := { k := 1, dataset := #[([5.0], "x"), ([1.0], "y")] }
  expect "NaN query: every distance is NaN, so dataset order decides"
    (winner two missing == some "x")
  -- No neighbors: `k = 0`, or an empty dataset.
  for (label, knn) in [("k = 0", { line with k := 0 }), ("an empty dataset",
      ({ k := 3, dataset := #[] } : TorchLean.KNN Float String 1))] do
    expect s!"{label}: no vote under either counter"
      (TorchLean.KNN.classify Float String 1 knn zero == none &&
        TorchLean.KNN.classify Float String 1 knn zero (counter := .ordered) == none &&
        (TorchLean.KNN.nearest Float String 1 knn zero).isEmpty)
  -- Five requested neighbors and two points: the share divides by two.
  let pair : TorchLean.KNN Float String 1 := { k := 5, dataset := #[([1.0], "A"), ([2.0], "A")] }
  let vote := TorchLean.KNN.classify Float String 1 pair zero
  expect "more neighbors requested than exist: share 1"
    (vote == some { label := "A", votes := 2, neighbors := 2 } && share vote == 1)
  -- The counter decides which labels are the same. The neighbors `B`, `A`, `a` carry three labels
  -- of one vote each under `==` and `compare`, so `B` wins, and a counter that ignores case counts
  -- `A` and `a` together.
  let cased : TorchLean.KNN Float String 1 :=
    { k := 3, dataset := #[([2.0], "A"), ([1.0], "B"), ([3.0], "a")] }
  let caseless : TorchLean.KNN.Counter String :=
    { votes := fun labels => labels.map fun l => (labels.filter (·.toLower == l.toLower)).size }
  expect "counter: hash and ordered counters count A and a apart"
    (winner cased zero == some "B" && winner cased zero (counter := .ordered) == some "B")
  expect "counter: a caseless counter counts A and a together"
    (TorchLean.KNN.classify Float String 1 cased zero (counter := caseless) ==
      some { label := "A", votes := 2, neighbors := 3 })
  -- `(1, 1)` is nearer than `(1.5, 0)` in the Euclidean distance, `√2 < 1.5`, and farther in the
  -- Manhattan distance, `2 > 1.5`.
  let corner : TorchLean.KNN Float String 2 :=
    { k := 1, dataset := #[([1.0, 1.0], "a"), ([1.5, 0.0], "b")] }
  expect "custom metric: the Euclidean and Manhattan nearest neighbors differ"
    (winner corner origin == some "a" &&
      winner corner origin (metric := manhattan) == some "b" &&
      winner corner origin (metric := manhattan) (counter := .ordered) == some "b" &&
      TorchLean.KNN.classify Float String 2 corner origin (metric := manhattan) ==
        some { label := "b", votes := 1, neighbors := 1 } &&
      neighborLabels { corner with k := 2 } origin (metric := manhattan) == #["b", "a"])
  let cornerTargets : TorchLean.KNN Float Float 2 :=
    { k := 1, dataset := #[([1.0, 1.0], 10.0), ([1.5, 0.0], 20.0)] }
  expect "custom metric: regression"
    (TorchLean.KNN.predict Float 2 cornerTargets origin == 10 &&
      TorchLean.KNN.predict Float 2 cornerTargets origin (metric := manhattan) == 20)
  -- `(1.6e-162, 1.6e-162)` is nearer than `(2.8e-162, 0)`, at `2.263e-162 < 2.8e-162`, although
  -- the squared distances both round to `2^-1073`, whose square root is `3.14e-162`.
  let near : Tensor Float [2] := [1.6e-162, 1.6e-162]
  let far : Tensor Float [2] := [2.8e-162, 0.0]
  let nearDistance := Tensor.dist near origin
  let farDistance := Tensor.dist far origin
  expect s!"subnormal squares: the distances are {nearDistance} and {farDistance}"
    (2.262e-162 < nearDistance && nearDistance < 2.264e-162 && farDistance == 2.8e-162 &&
      winner { k := 1, dataset := #[(far, "far"), (near, "near")] } origin == some "near")

/-- A one-feature training row at `x` with target `y`. -/
def row (x y : Float) : Tensor Float [1] × Float := (([x] : Tensor Float [1]), y)

/-- The regressor's weights and both rescalings on one-feature datasets at the query `0`, where
every answer is a closed form. -/
def checkRegression : IO Unit := do
  let zero : Tensor Float [1] := [0.0]
  let predict (k : Nat) (dataset : Array (Tensor Float [1] × Float))
      (weights : TorchLean.KNN.Weights) : Float :=
    TorchLean.KNN.predict Float 1 { k, dataset } zero (weights := weights)
  let small := #[row 1 1, row 2 4, row 3 100]
  expect "uniform mean of 1 and 4" (predict 2 small .uniform == 2.5)
  expect "weights 1 and 1/2: (1 + 4/2) / (3/2)" (predict 2 small .distance == 2)
  -- Exact matches average alone, even beside the smallest subnormal distance.
  let exact := #[row 0 1, row (Float.scaleB 1 (-1074)) 1e6, row 0 3]
  expect "exact matches average alone" (predict 3 exact .distance == 2)
  let many := #[row 0 1, row 0 2, row 0 3, row 0 100]
  expect "dataset order among more than k exact matches" (predict 3 many .distance == 2)
  -- `2^1000 · 2^40` overflows; the weights `1` and `1/2` give `(2^40 + 2^41) / 1.5 = 2^41`.
  let tiny := #[row (Float.scaleB 1 (-999)) (Float.scaleB 1 42),
    row (Float.scaleB 1 (-1000)) (Float.scaleB 1 40)]
  expect s!"rescaled weights: {predict 2 tiny .distance}, expected 2^41"
    (predict 2 tiny .distance == Float.scaleB 1 41)
  -- Weights `1, 1, 1/2` on `2^1023, 2^1022, 2^1023` sum to `2^1024`, which overflows; divided by
  -- their total `5/2` first they give `1.6 · 2^1022`.
  let huge := #[row (Float.scaleB 1 (-1000)) (Float.scaleB 1 1023),
    row (-(Float.scaleB 1 (-1000))) (Float.scaleB 1 1022),
    row (Float.scaleB 1 (-999)) (Float.scaleB 1 1023)]
  Harness.assertApprox "weights divided by their total" (predict 3 huge .distance /
    Float.scaleB 1 1022) 1.6 1e-15
  let top := #[row 1 (Float.scaleB 1 1023), row 2 (Float.scaleB 1 1023)]
  expect "an overflowing uniform sum divides each target first"
    (predict 2 top .uniform == Float.scaleB 1 1023)
  let infinite := #[row 1 (1 / 0), row 2 1]
  expect "an infinite target keeps the ordinary sum"
    (predict 2 infinite .uniform == 1 / 0)
  expect "an infinite distance has weight zero, and a zero total weight gives 0"
    (predict 1 #[row (1 / 0) 5] .distance == 0)
  for weights in [TorchLean.KNN.Weights.uniform, .distance] do
    expect "no neighbors: 0" (predict 0 small weights == 0 && predict 3 #[] weights == 0)

/-- Lift a tensor to dual numbers with zero derivative. -/
def lift {s : Shape} (t : Tensor Float s) : Tensor (Dual.Nested Float 1) s :=
  Tensor.map (Dual.Nested.ofPrimal 1) t

/-- A one-feature point on dual numbers with zero derivative. -/
def lift1 (x : Float) : Tensor (Dual.Nested Float 1) [1] := lift ([x] : Tensor Float [1])

/-- The value of a dual number. -/
def primal (v : Dual.Nested Float 1) : Float := Dual.primal (α := Float) v

/-- The unit vector along the coordinate `i` of the plane. -/
def direction (i : Nat) : Tensor Float [2] :=
  Tensor.ofFlatFn fun j => if j.val = i then 1 else 0

/-- Lift a scalar to a dual number with zero derivative. -/
def fixed (c : Float) : Dual.Nested Float 1 := Dual.Nested.ofPrimal 1 c

/-- A scalar as a dual number with derivative `1`. -/
def moving (c : Float) : Dual.Nested Float 1 := Dual.Nested.seed (n := 1) (fun _ => 1) c

/-- The derivatives of the predictions on dual numbers: in the query, against PyTorch and central
differences, and in the targets, at the uniform mean and inside both overflow branches. -/
def checkDerivatives : IO Unit := do
  let slope (v : Dual.Nested Float 1) : Float := Dual.Nested.tangent v
  let dataset (seededRow : Nat) : Array (Tensor (Dual.Nested Float 1) [2] × Dual.Nested Float 1) :=
    (points.zip targets).mapIdx fun i (p, t) =>
      (lift p, if i = seededRow then moving t else fixed t)
  -- Row 30 does not exist, so `dual k 30` seeds no target.
  let dual (k seededRow : Nat) : TorchLean.KNN (Dual.Nested Float 1) (Dual.Nested Float 1) 2 :=
    { k, dataset := dataset seededRow }
  let mut row := 0
  for i in [0:12] do
    if i = 4 then continue
    let q := queries[i]!
    let (dx, dy) := distanceGradient[row]!
    row := row + 1
    for (j, expected) in [(0, dx), (1, dy)] do
      let seeded := Dual.Nested.seedTensor (n := 1) (fun _ => direction j) q
      Harness.assertApprox s!"distance-weighted prediction d/dq{j} at query {i}"
        (slope (TorchLean.KNN.predict (Dual.Nested Float 1) 2 (dual 4 30) seeded
          (weights := .distance))) expected 1e-12
      let valueAt (h : Float) :=
        TorchLean.KNN.predict Float 2 (regressor 4) (bump q j h) (weights := .distance)
      Harness.assertApprox s!"distance-weighted prediction central difference {j} at query {i}"
        ((valueAt 1e-6 - valueAt (-1e-6)) / 2e-6) expected 1e-8
      expect s!"uniform prediction d/dq{j} at query {i} is not 0"
        (slope (TorchLean.KNN.predict (Dual.Nested Float 1) 2 (dual 4 30) seeded) == 0)
  -- The uniform mean at query 0 has derivative 1/4 in each of the four nearest targets.
  let q := queries[0]!
  let nearest := (TorchLean.KNN.nearest Float Float 2 (regressor 4) q).map (·.1.toArray)
  let mut quarters := 0
  for i in [0:30] do
    let d := slope (TorchLean.KNN.predict (Dual.Nested Float 1) 2 (dual 4 i) (lift q))
    let near := nearest.contains points[i]!.toArray
    expect s!"uniform prediction d/dy{i} = {d}" (d == if near then 1 / 4 else 0)
    if near then quarters := quarters + 1
  expect "the four nearest targets are not the ones with derivative 1/4" (quarters == 4)
  -- Inside the rescaling of the weights `1` and `1/2`, a zero target keeps its derivative
  -- `(1/2) / (3/2) = 1/3`.
  let zero := lift1 0
  let rescaled : TorchLean.KNN (Dual.Nested Float 1) (Dual.Nested Float 1) 1 :=
    { k := 2, dataset := #[(lift1 (Float.scaleB 1 (-1000)), fixed (Float.scaleB 1 40)),
      (lift1 (Float.scaleB 1 (-999)), moving 0)] }
  let value := TorchLean.KNN.predict (Dual.Nested Float 1) 1 rescaled zero (weights := .distance)
  Harness.assertApprox "rescaled weights: value / 2^40" (primal value / Float.scaleB 1 40)
    (1 / 1.5) 1e-16
  Harness.assertApprox "rescaled weights: derivative of the zero target" (slope value) (1 / 3) 1e-16
  -- An overflowing uniform sum of two targets `2^1023` divides each by two first, and the
  -- derivative in either is `1/2`.
  let top : TorchLean.KNN (Dual.Nested Float 1) (Dual.Nested Float 1) 1 :=
    { k := 2, dataset := #[(lift1 1, moving (Float.scaleB 1 1023)),
      (lift1 2, fixed (Float.scaleB 1 1023))] }
  let value := TorchLean.KNN.predict (Dual.Nested Float 1) 1 top zero
  expect "overflowing uniform sum: value 2^1023, derivative 1/2"
    (primal value == Float.scaleB 1 1023 && slope value == 1 / 2)

/-- Run every check. -/
def run : IO Unit := do
  run.checkGuide
  checkScikitLearn
  checkRules
  checkRegression
  checkDerivatives
  IO.println "knn: guide, scikit-learn parity, tie, NaN and overflow rules, derivatives: ok"

/-- The binary64 vectors `(1.6e-162, 1.6e-162)` and `(2.8e-162, 0)`, and the origin. -/
def subnormalSquares : Tensor FloatLib.Floats.Binary64 [3, 2] :=
  Tensor.ofArray (#[0x1e5708d0f84d3de7, 0x1e5708d0f84d3de7, 0x1e6427b6d943962b, 0, 0, 0].map
    FloatLib.Floats.ExecFloat.Binary.ofNatBits) (by simp [Shape.size])

-- At binary64 the squared distances of both points from the origin round to `2^-1073`, and the
-- scaled norm gives `0x1e6049adc4de16e2`, `2.2627e-162`, and `2.8e-162`, so the nearer point wins.
#guard
  let row := fun i : Fin 3 => Tensor.unstack subnormalSquares i
  (FloatLib.Floats.ExecFloat.Binary.toNatBits (Tensor.dist (row 0) (row 2)),
      FloatLib.Floats.ExecFloat.Binary.toNatBits (Tensor.dist (row 1) (row 2)),
      (TorchLean.KNN.classify FloatLib.Floats.Binary64 String 2
        { k := 1, dataset := #[(row 1, "far"), (row 0, "near")] } (row 2)).map (·.label)) ==
    (0x1e6049adc4de16e2, 0x1e6427b6d943962b, some "near")

end TorchLeanTest.Models.KNN

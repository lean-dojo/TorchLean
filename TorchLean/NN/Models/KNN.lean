/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.LinearAlgebra.Algorithms
import Std.Data.TreeMap.Basic

/-!
# k‑Nearest Neighbors (kNN) (spec model)

A small kNN baseline for classification and regression:

- a dataset is an array of `(featureTensor, label)` pairs,
- prediction is based on the `k` closest points under a chosen distance.

Neighbors are ordered by distance, a NaN distance after every other, and equal distances, or two
NaNs, by the observation's position in the dataset. `classify` resolves vote ties by the closest
observation whose label has the maximum count, and reports the winner with its vote count, or
`none` when there are no neighbors. Weighted regression,
`predict (weights := .distance)`, averages only the exact matches when any of the selected
neighbors has distance zero.

`classify` with `k = 1` is the nearest neighbor rule of Cover and Hart (Section II), coded by
hand, and a larger `k` takes the majority vote of the nearest `k` neighbors (Section III). Their
footnote 1 lets a tie for the nearest neighbor go to the most popular category among the tied
points. Ours goes by dataset position: three points at one distance, labelled `A`, `B`, `B` in
dataset order, give `A` for `k = 1`, and that modified rule gives `B`. scikit-learn's
`KNeighborsClassifier` docs warn that tied distances make the result depend on the order of the
training data, and here that order is the dataset position.

References:

- Cover and Hart (1967), "Nearest Neighbor Pattern Classification", IEEE Transactions on
  Information Theory 13(1), 21-27, doi:10.1109/TIT.1967.1053964:
  https://ieeexplore.ieee.org/document/1053964
- scikit-learn 1.9.1, the `KNeighborsClassifier` and `KNeighborsRegressor` docs, and
  `_get_weights` in `sklearn/neighbors/_base.py`.
  https://scikit-learn.org/1.9/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

PyTorch / sklearn analogies:

- The closest Python counterparts are `sklearn.neighbors.KNeighborsClassifier` and
  `sklearn.neighbors.KNeighborsRegressor`.
- PyTorch code rarely wraps kNN in an `nn.Module`; kNN is a common baseline for classical ML
  comparisons and reference checks.

## Implementation status

The module is a standalone reference specification, with no API builder and no theorems about the
model. The guide runs a small classification example, and `TorchLeanTest.Models.KNN` checks the
classifier and the regressor against scikit-learn and the tie, NaN and overflow rules above.
-/

public section


namespace TorchLean
open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-! ## Model container -/

/-- A kNN model: the neighbor count `k` and the stored dataset.

kNN is a *lazy* model with no learned weights: every query reads the whole stored `dataset`.
-/
structure KNN (α : Type) [Storage α] (β : Type) (n : Nat) where
  /-- Number of neighbors to consult. -/
  k : Nat
  /-- Training data: feature vectors paired with labels/targets. -/
  dataset : Array (Tensor α [n] × β)

/-! ## Neighbor selection -/

/-!
Neighbors are ranked by the key `(Algebraic.isNaN d, d, index)`, so a NaN distance comes after
every other distance, and equal distances, or two NaN distances, go to the earlier dataset
position. The selected neighbors depend only on the dataset and the query. That keeps evaluation
reproducible and formal reasoning about the classifier simple.
-/

/-- Select the first `k` observations under the key `(Algebraic.isNaN d, d, index)`, retaining each
computed distance.

Weighted regression uses these same distances for its weights, so each observation's distance is
evaluated once. The dataset index orders equal distances, so the selection does not depend on the
sort's stability.
-/
private def KNN.neighborDistances {β : Type} {n : Nat}
  (metric : Tensor α [n] → Tensor α [n] → α)
  (knn : KNN α β n) (input : Tensor α [n]) :
  Array ((Tensor α [n] × β) × α) :=
  if knn.dataset.isEmpty || knn.k == 0 then #[]
  else
    let withDistances := knn.dataset.mapIdx (fun idx point =>
      (point, metric input point.1, idx))
    let sorted :=
      withDistances.qsort (fun a b =>
        let da := a.2.1
        let db := b.2.1
        let ia := a.2.2
        let ib := b.2.2
        let na := Algebraic.isNaN da
        let nb := Algebraic.isNaN db
        (na = false ∧ nb = true) ∨ (na = nb ∧ (da < db ∨ (¬ (db < da) ∧ ia < ib))))
    (sorted.extract 0 (min knn.k sorted.size)).map (fun triple => (triple.1, triple.2.1))

/-- The `k` nearest neighbors of `input` under the distance `metric`, by default the Euclidean
distance `Tensor.dist`, with ties broken by dataset order.

Notes:
- The distance value is only used for *ranking* neighbors. It does not need to satisfy metric
  axioms, but it should be consistent with "smaller means closer".
- Equal distances are ordered by dataset position, and a NaN distance ranks after every other.

PyTorch/sklearn analogy: Euclidean `L2` distance is the default in many baseline kNN examples, and
the sklearn kNN estimators default to the Minkowski metric with `p = 2`, which is the same distance.
`metric` is the `metric` argument of the sklearn estimators.
-/
def KNN.nearest (α β : Type) (n : ℕ)
  [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]
  (knn : KNN α β n) (input : Tensor α [n])
  (metric : Tensor α [n] → Tensor α [n] → α := Tensor.dist) :
  Array (Tensor α [n] × β) :=
  (neighborDistances metric knn input).map (·.1)

/-! ## Classification -/

/-- How `classify` counts votes: `votes labels` gives, entry by entry, how many entries of `labels`
carry the same label.

The counter decides which labels are the same. `KNN.Counter.hash`, the default, identifies labels
by `BEq` and counts them in a hash map. `KNN.Counter.ordered` identifies them by `compare` and
counts them in a tree map, for labels with only an `Ord` instance. The two agree when `==` and
`compare · · = .eq` agree, which lawful instances guarantee and arbitrary instances need not.
-/
structure KNN.Counter (β : Type) where
  /-- The vote count of each entry's label, in the order of `labels`. -/
  votes : (labels : Array β) → Array Nat

/-- Count labels identified by `BEq` in a hash map. -/
def KNN.Counter.hash {β : Type} [BEq β] [Hashable β] : KNN.Counter β where
  votes labels :=
    let counts : Std.HashMap β Nat :=
      labels.foldl (fun counts label => counts.insert label (counts.getD label 0 + 1)) {}
    labels.map fun label => counts.getD label 0

/-- Count labels identified by `compare` in a tree map. -/
def KNN.Counter.ordered {β : Type} [Ord β] : KNN.Counter β where
  votes labels :=
    let counts : Std.TreeMap β Nat compare :=
      labels.foldl (fun counts label => counts.insert label (counts.getD label 0 + 1)) {}
    labels.map fun label => counts.getD label 0

/-- The outcome of a vote: the winning `label`, its `votes`, and the number of `neighbors` that
voted, `min k dataset.size`. -/
structure KNN.Vote (β : Type) where
  /-- The winning label. -/
  label : β
  /-- How many of the neighbors carry `label`. -/
  votes : Nat
  /-- How many neighbors voted. -/
  neighbors : Nat
deriving Repr, BEq

/-- The winner's fraction of the neighbors, `votes / neighbors`, rounded once into `α`.

The denominator is the number of neighbors that voted, so requesting more neighbors than exist
does not lower the share. It is a vote share, not a calibrated probability.
-/
def KNN.Vote.share {β : Type} (α : Type) [RatCast α] (vote : KNN.Vote β) : α :=
  (((vote.votes : ℚ) / (vote.neighbors : ℚ) : ℚ) : α)

/-- Majority vote among the neighbors that `nearest` selects under `metric`, with labels counted by
`counter` (by default `KNN.Counter.hash`, which needs `BEq β` and `Hashable β`; pass
`(counter := .ordered)` for labels with only `Ord β`).

Among labels with the same maximum count, the one whose closest observation comes first wins, so
the winner depends only on distance and dataset order, whatever order a count map keeps its keys
in. Equal-distance observations retain dataset order. The nearest observation itself need not
belong to a winning class: with ordered labels `[A, B, C, C, B]`, the winner is `B`.

The result carries the winner's vote count and the number of neighbors, and `KNN.Vote.share` is
its vote share. An empty neighborhood, from `k = 0` or an empty dataset, gives `none`; a caller
that wants a default label asks for one, as in `((classify …).map (·.label)).getD fallback`.
-/
def KNN.classify (α β : Type) (n : ℕ)
  [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]
  (knn : KNN α β n) (input : Tensor α [n])
  (metric : Tensor α [n] → Tensor α [n] → α := Tensor.dist)
  (counter : KNN.Counter β := by exact KNN.Counter.hash) : Option (KNN.Vote β) :=
  let labels := (nearest α β n knn input (metric := metric)).map (·.2)
  (labels.zip (counter.votes labels)).foldl (fun best (label, votes) =>
    match best with
    | some winner => if votes > winner.votes then some { winner with label, votes } else best
    | none => some { label, votes, neighbors := labels.size }) none

/-! ## Regression -/

/-- Average of the targets in their original order, dividing each target by the count before
summing when the ordinary sum overflows.

The ordinary sum preserves cancellation and the derivatives of zero-valued targets, so it is used
whenever it is finite. When finite targets overflow it, dividing each by the count first avoids the
overflow. Targets that are infinite or NaN keep the ordinary sum's arithmetic. An empty array gives
`0`.
-/
private def KNN.meanTargets (values : Array α) : α :=
  if values.isEmpty then 0
  else
    let total := values.foldl (· + ·) 0
    -- `x - x == 0` holds for finite IEEE values and fails for infinities and NaNs. For dual
    -- scalars `==` compares primals, and the branch taken keeps the tangent components.
    if total - total == 0 || !(values.all (fun value => value - value == 0)) then
      Algebraic.divNat total values.size
    else
      values.foldl (fun acc value => acc + Algebraic.divNat value values.size) 0

/-- How `predict` weighs the targets of the selected neighbors, the `weights` argument of
scikit-learn's `KNeighborsRegressor`. -/
inductive KNN.Weights where
  /-- Every selected neighbor counts equally. -/
  | uniform
  /-- A neighbor at distance `d` has weight `1 / d`. -/
  | distance
deriving Repr, DecidableEq

/-- kNN regression over the neighbors that `nearest` selects under `metric`.

With `weights := .uniform`, the default, the result is the mean of the neighbor targets, or `0` for
an empty neighborhood.

With `weights := .distance` the neighbor targets are averaged with inverse-distance weights
`w_i = 1 / d_i`. If any selected distance equals zero, the result is the arithmetic mean of the
targets at distance zero, and positive distances have no influence, however small they are. When
more than `k` observations match exactly, dataset order determines which `k` are averaged. If
finite positive distances and finite targets overflow the ordinary accumulation, every weight is
divided by the largest one, giving weights `d_min / d_i` between zero and one. If that weighted
sum overflows too, each weight is divided by the total before multiplying its target. No
target-dependent scale is introduced. An empty neighborhood or a zero total weight returns `0`.
These are the weights of scikit-learn's `weights="distance"`, whose `_get_weights` also gives
zero-distance points weight one and every other point weight zero. The distances `d_i` are the
values of `metric`, so a custom `metric` should be nonnegative for the weights to average the
targets.
-/
def KNN.predict (α : Type) (n : ℕ)
  [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]
  (knn : KNN α α n) (input : Tensor α [n]) (weights : KNN.Weights := .uniform)
  (metric : Tensor α [n] → Tensor α [n] → α := Tensor.dist) : α :=
  match weights with
  | .uniform =>
    let neighbors := nearest α α n knn input (metric := metric)
    meanTargets (neighbors.map (fun (_, value) => value))
  | .distance =>
    let neighbors := neighborDistances metric knn input
    let neighborsWithDist := neighbors.map (fun ((_, value), d) => (value, d))
    match neighborsWithDist[0]? with
    | none => 0
    | some (_, nearestDistance) =>
      let exactMatches := neighborsWithDist.filter (fun (_, d) => d == 0)
      if !exactMatches.isEmpty then
        meanTargets (exactMatches.map (·.1))
      else
        let (weightedSum, totalWeight) : α × α :=
          neighborsWithDist.foldl (fun (sum, total) (value, d) =>
            let weight := 1 / d
            (sum + weight * value, total + weight)) (0, 0)
        let ordinary := if totalWeight == 0 then 0 else weightedSum / totalWeight
        let finiteInputs := neighborsWithDist.all (fun (value, d) =>
          value - value == 0 && d - d == 0 && Context.isGreater d 0)
        if (weightedSum - weightedSum == 0 && totalWeight - totalWeight == 0) ||
            !finiteInputs then
          ordinary
        else
          -- The first neighbor is the nearest, so its distance is `d_min`. Targets stay unscaled,
          -- which keeps the derivative information of zero primals and cancellation.
          let weightedTargets := neighborsWithDist.map (fun (value, d) =>
            (value, nearestDistance / d))
          let (sum, total) : α × α :=
            weightedTargets.foldl (fun (sum, total) (value, weight) =>
              (sum + weight * value, total + weight)) (0, 0)
          if total == 0 then 0
          else if sum - sum == 0 then sum / total
          else
            weightedTargets.foldl (fun acc (value, weight) =>
              acc + (weight / total) * value) 0

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Sequence
public import TorchLean.Tensor.Reduce

/-!
# Decision trees (spec model)

One CART decision tree for regression and classification: `DecisionTree α β nFeatures maxDepth`
splits on numeric thresholds in `α` and holds leaves in `β`, `α` itself for a regression tree and
a label type for a classifier. `DecisionTree.fit` grows a tree greedily under a
`DecisionTree.Criterion`, the leaf estimator and split impurity: `squaredError` (the mean target,
SSE) or `gini` (the first-majority label, weighted Gini impurity). The code is plain recursion and
folds that are easy to reason about, and it is not tuned for speed.
`TorchLean/NN/Models/GradientBoostedTrees.lean` boosts regression trees and
`TorchLean/NN/Models/RandomForest.lean` bags trees of either kind.

References (classical):
- CART: Breiman, Friedman, Olshen, Stone, "Classification and Regression Trees", Wadsworth,
  Belmont, CA, 1984.
- scikit-learn 1.9.1 docs, `DecisionTreeRegressor` and `DecisionTreeClassifier`.
  https://scikit-learn.org/1.9/modules/generated/sklearn.tree.DecisionTreeClassifier.html

## Implementation status

No API builder implements this model, and no theorem is proved about it.
`TorchLeanTest.Models.Trees` checks the regression and Gini trees against scikit-learn's
`DecisionTreeRegressor` and `DecisionTreeClassifier`.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-!
## Tree representation

A decision tree is a small inductive type:

- `leaf value` stores the prediction for that leaf
- `split feature threshold left right` branches on a single feature

Trees of this type are easy to evaluate and to fit with the greedy CART-style procedure below.

The scalar interface provides a decidable `>` (`Algebraic.decidableGT`) but no decidable
`<` on every backend, so a split uses the rule

`goRight := (x_feature > threshold)`

and goes left otherwise. For a total order that sends $x_{\mathrm{feature}}\leq\mathrm{threshold}$
left. Under IEEE 754 a NaN feature value goes left as well, because `NaN > threshold` is false.
-/

/--
A decision-tree node with thresholds in `α` and leaves in `β`, whose index `depth` bounds the
number of splits on any path below it.

`leaf value` predicts `value`. `split feature threshold left right` sends an input right when
`x_feature > threshold` and left otherwise, and its children have an index one lower.
-/
inductive DecisionTree.Node (α β : Type) (nFeatures : Nat) : Nat → Type where
  | leaf {depth : Nat} (value : β) : Node α β nFeatures depth
  | split {depth : Nat} (feature : Fin nFeatures) (threshold : α)
      (left right : Node α β nFeatures depth) : Node α β nFeatures (depth + 1)
deriving Inhabited

/--
Decision-tree specification whose type records its feature count and maximum split depth:
thresholds in `α`, leaves in `β` (`α` for a regression tree, a label type for a classifier).

Each split consumes one unit of the depth index, so a value of this type cannot contain a path
with more than `maxDepth` splits. Every feature index is a `Fin nFeatures`, so feature access is
always in range.
-/
structure DecisionTree (α β : Type) (nFeatures maxDepth : Nat) where
  /-- Root node with at most `maxDepth` splits on any path. -/
  root : DecisionTree.Node α β nFeatures maxDepth
deriving Inhabited

/-- The leaf that `input` reaches, on an input vector of `nFeatures` features. The test needs only
the decidable `>` of `Context α`. -/
def DecisionTree.forward {β : Type} {maxDepth nFeatures : Nat}
  (tree : DecisionTree α β nFeatures maxDepth)
  (input : Tensor α [nFeatures]) : β :=
  let rec
    /-- The value of the leaf that `input` reaches from `node`, going right exactly when the tested
    feature exceeds the threshold. -/
    traverse {depth : Nat} (node : Node α β nFeatures depth) : β :=
      match node with
      | Node.leaf value => value
      | Node.split feature threshold left right =>
        let featureValue := Tensor.item (Tensor.unstack input feature)
        if decide (featureValue > threshold) then traverse right else traverse left
  traverse tree.root

/-!
## Classical training: greedy CART

Trees serve as baselines and reference points. The neural models have reverse-mode derivatives,
while trees get a classical fitting routine that uses no derivatives.

The fit is a small greedy CART procedure under a criterion, a leaf estimator and a split impurity:

- choose the split `(feature, threshold)` that minimizes the impurity of the left side plus that
  of the right side
- recurse until the depth runs out, every candidate split leaves one side empty, or the best split
  does not lower the parent's impurity
- give each leaf the estimate of its targets

`Criterion.squaredError` is the regression case: the impurity is the SSE (sum of squared errors
around each side's mean) and a leaf predicts the mean target. `Criterion.gini` is the
classification case: the impurity is the weighted Gini impurity and a leaf predicts the majority
label, breaking ties by first occurrence. A classification leaf predicts a label (a `String` or a
`Nat`, say), while split thresholds are numeric, so labels need not be values of `α`.

The fit is deterministic:
- thresholds are the observed feature values
- ties keep the first best split, scanning features in index order and samples in dataset order

PyTorch / sklearn analogies:

- The trees are closest in spirit to `sklearn.tree.DecisionTreeRegressor` and
  `DecisionTreeClassifier` with `criterion="gini"`, written as a small pure spec.
- scikit-learn weights each side's impurity by its share of the node's samples. Our SSE sums and
  `giniWeighted` scale that by the node size, so splits rank the same way. Its default
  `min_impurity_decrease=0.0` accepts a split that leaves the impurity unchanged, where ours makes
  a leaf. On the XOR points `(0,0) ↦ 0`, `(0,1) ↦ 1`, `(1,0) ↦ 1`, `(1,1) ↦ 0` every first split
  keeps the weighted Gini at `2`, so we fit one leaf that predicts `0`.
-/

/-- A single training example: feature vector `x` and target `y`, a scalar for regression and a
label for classification. -/
structure DecisionTree.Example (α β : Type) [Storage α] (nFeatures : Nat) where
  /-- The feature vector. -/
  x : Tensor α [nFeatures]
  /-- The target. -/
  y : β

namespace DecisionTree

/-- Mean of an array, the sum divided once by the count (`Algebraic.divNat`), or `0` for an empty
array. -/
def meanOrZero (xs : Array α) : α :=
  if xs.isEmpty then
    0
  else
    -- `Array.sum` is a right fold: this one adds left to right, starting from zero.
    Algebraic.divNat (xs.foldl (fun acc x => acc + x) 0) xs.size

/-- Sum of squared deviations from the mean (SSE). -/
def sse (ys : Array α) : α :=
  if ys.isEmpty then
    0
  else
    let μ := meanOrZero ys
    ys.foldl (fun acc y =>
      let d := y - μ
      acc + d * d) 0

/-- Most frequent label in `ys`, with ties going to the label that occurs first in `ys` and
`default` for an empty array. -/
def majorityLabel {β : Type} [DecidableEq β] [Inhabited β] (ys : Array β) : β :=
  match ys[0]? with
  | none => default
  | some first =>
    ys.toList.eraseDups.foldl (fun best lbl =>
      let cBest := ys.count best
      let cLbl := ys.count lbl
      if cLbl > cBest then lbl else best
    ) first

/-- The sum `Σ_c c²` of the squared counts `c` of the distinct labels of `ys`, the exact part
shared by `gini` and `giniWeighted`. -/
def squaredCounts {β : Type} [DecidableEq β] (ys : Array β) : Nat :=
  ys.toList.eraseDups.foldl (fun total label => total + ys.count label ^ 2) 0

/-- Gini impurity of a multiset of labels, `0` when it is empty.

`gini(ys) = 1 - Σ_c p(c)^2` where `p(c)` is the empirical class frequency.

It is the standard CART impurity. The value is computed exactly from the class counts `c` of the `n`
labels, as the rational `(n² - Σ_c c²) / n²`, and converted with the scalar's rational cast, which
rounds once in the binary floating-point formats. Subtracting rounded squared frequencies from one
would cancel when one class holds almost every label: the impurity is then about `2 / n`, while the
rounding error of the sum is about the unit roundoff.
`TorchLeanExamples.DeepDives.Floats.RoundingBugs.Cancellation.gini_real` proves the value is
`1 - Σ_c p(c)^2` over the reals, and `binary32_gini` shows that 89 labels `0` and one `1` give an
impurity within one unit of roundoff in binary32.
-/
def gini {β : Type} [DecidableEq β] (ys : Array β) : α :=
  if ys.isEmpty then
    0
  else
    let n := ys.size
    (((n ^ 2 - squaredCounts ys : ℤ) / (n ^ 2 : ℤ) : ℚ) : α)

/-- Weighted Gini impurity `|ys| * gini(ys)`, `0` when `ys` is empty. As in `gini`, it is computed
exactly from the class counts `c` of the `n` labels, as the rational `(n² - Σ_c c²) / n`, and
converted with the scalar's rational cast, so no count is cast to the scalar first. -/
def giniWeighted {β : Type} [DecidableEq β] (ys : Array β) : α :=
  if ys.isEmpty then
    0
  else
    let n := ys.size
    (((n ^ 2 - squaredCounts ys : ℤ) / (n : ℤ) : ℚ) : α)

/-- The leaf estimator and split impurity of a fit, on the targets `β` of a node's samples. -/
structure Criterion (α β : Type) where
  /-- The prediction of a leaf from its targets. -/
  leaf : Array β → β
  /-- The impurity of a side of a split, summed over the two sides. -/
  impurity : Array β → α

/-- Regression: the mean target at a leaf and the SSE as impurity. -/
def Criterion.squaredError : Criterion α α :=
  { leaf := meanOrZero, impurity := sse }

/-- Classification: the majority label at a leaf, first on ties, and the weighted Gini impurity. -/
def Criterion.gini {β : Type} [DecidableEq β] [Inhabited β] : Criterion α β :=
  { leaf := majorityLabel, impurity := giniWeighted }

/-- Partition samples into `(left, right)` for a given split, where `x` reads the features of a
sample: a sample goes right exactly when its value at `feature` is greater than `threshold`. -/
def partitionBySplit {ε : Type} {nFeatures : Nat} (x : ε → Tensor α [nFeatures])
    (feature : Fin nFeatures) (threshold : α) (xs : Array ε) : Array ε × Array ε :=
  xs.partition (fun ex => !decide ((x ex).getScalar feature > threshold))

/-- Extract the targets from an array of examples. -/
def targets {β : Type} {nFeatures : Nat} (xs : Array (Example α β nFeatures)) : Array β :=
  xs.map (fun ex => ex.y)

/--
Score a candidate split by the sum of `impurity` over its two sides, and return the score with
the `(left, right)` partition, or `none` when all samples go to one side.
-/
def splitScore {ε : Type} {nFeatures : Nat} (x : ε → Tensor α [nFeatures])
    (impurity : Array ε → α) (feature : Fin nFeatures) (threshold : α) (xs : Array ε) :
    Option (α × Array ε × Array ε) :=
  let (l, r) := partitionBySplit x feature threshold xs
  -- Disallow degenerate splits: a tree should not split when one side is empty.
  if l.isEmpty || r.isEmpty then
    none
  else
    some (impurity l + impurity r, l, r)

/--
Find the best split `(feature, threshold, left, right, score)` of `xs`, where `x` reads the
features of a sample and `impurity` scores each side. The search tries each of `features` in order
(by default every feature) with each observed value as threshold, skips degenerate splits, and
replaces the best so far only when a candidate's total score is strictly lower.
-/
def bestSplit {ε : Type} {nFeatures : Nat} (x : ε → Tensor α [nFeatures])
    (impurity : Array ε → α) (xs : Array ε)
    (features : Array (Fin nFeatures) := Array.finRange nFeatures) :
    Option (Fin nFeatures × α × Array ε × Array ε × α) :=
  features.foldl (fun best feature =>
    let thresholds : Array α := xs.map (fun ex => Tensor.getScalar (x ex) feature)
    thresholds.foldl (fun best threshold =>
      match splitScore x impurity feature threshold xs with
      | none => best
      | some (score, l, r) =>
        match best with
        | none => some (feature, threshold, l, r, score)
        | some (bestF, bestT, bestL, bestR, bestScore) =>
          if Context.isGreater bestScore score then
            some (feature, threshold, l, r, score)
          else
            some (bestF, bestT, bestL, bestR, bestScore)
    ) best
  ) none

/--
Fit a tree with at most `depth` splits on any path by greedy CART splitting under `criterion`.
Node `i` searches the features `features i` (by default every feature) and splits only when its
best split lowers the impurity of its samples, and each leaf holds `criterion.leaf` of its
targets. The root is node `0`, and node `i` has children `2 * i + 1` and `2 * i + 2`.
-/
def fitNode {β : Type} {nFeatures : Nat} (criterion : Criterion α β) (depth : Nat)
    (xs : Array (Example α β nFeatures))
    (features : Nat → Array (Fin nFeatures) := fun _ => Array.finRange nFeatures) :
    Node α β nFeatures depth :=
  subtree depth 0 xs
where
  /-- The subtree with at most `d` splits on any path at node `node`. -/
  subtree : (d : Nat) → Nat → Array (Example α β nFeatures) → Node α β nFeatures d
    | 0, _, xs => .leaf (criterion.leaf (targets xs))
    | d + 1, node, xs =>
      -- `none` means every candidate split leaves one side empty: stop at a leaf.
      match bestSplit (fun ex : Example α β nFeatures => ex.x)
          (fun s => criterion.impurity (targets s)) xs (features node) with
      | none => .leaf (criterion.leaf (targets xs))
      | some (feature, threshold, l, r, score) =>
        let parentScore := criterion.impurity (targets xs)
        -- Split only when that strictly lowers the impurity.
        if Context.isGreater parentScore score then
          .split feature threshold (subtree d (2 * node + 1) l) (subtree d (2 * node + 2) r)
        else
          .leaf (criterion.leaf (targets xs))

/--
Fit a decision tree under `criterion` from a batched dataset, one target per input row. The target
vector's length is part of the type, so fitting cannot silently discard targets or invent missing
ones.
-/
def fit {β : Type} [Storage β] {batch maxDepth nFeatures : Nat} (criterion : Criterion α β)
    (x : Tensor α [batch, nFeatures]) (y : Tensor β [batch]) :
    DecisionTree α β nFeatures maxDepth :=
  let examples : Array (Example α β nFeatures) :=
    (Array.finRange batch).map (fun i => { x := Tensor.unstack x i, y := y.getScalar i })
  { root := fitNode criterion maxDepth examples }

/--
Adds one to the `feature` entry of a length-`nFeatures` counter vector, for the split-count
feature importance. The counts are naturals, so they stay exact whatever the scalar type of the
trees.
-/
def incrFeature {nFeatures : Nat} (acc : Tensor Nat [nFeatures]) (feature : Fin nFeatures) :
    Tensor Nat [nFeatures] :=
  Tensor.ofFn fun i => acc.getScalar i + if i = feature then 1 else 0

/--
Adds to `acc`, for each feature index, the number of split nodes in the tree that test it.
-/
def Node.featureCounts {β : Type} {nFeatures depth : Nat} :
    Node α β nFeatures depth → Tensor Nat [nFeatures] → Tensor Nat [nFeatures]
  | leaf _v, acc => acc
  | split featureIdx _threshold left right, acc =>
      featureCounts right (featureCounts left (incrFeature acc featureIdx))

end DecisionTree

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Random.Permutation
public import TorchLean.NN.Models.DecisionTree

/-!
# Random Forest

A `RandomForest α β` holds the CART trees of `TorchLean/NN/Models/DecisionTree.lean` with
thresholds in `α` and leaves in `β`. `RandomForest.fit` fits them to tensors under a
`DecisionTree.Criterion`, `squaredError` for regression or `gini` for classification, and the
forest aggregates the tree predictions by an arithmetic mean (`mean`, regression) or by majority
vote (`vote`, classification).

Training draws a bootstrap sample of rows for each tree, with replacement. An explicit seed
makes those draws reproducible: tree `t` samples its rows under the key
`TorchLean.Random.keyOf seed (2 * t)`. A separate stream, under
`TorchLean.Random.keyOf seed (2 * t + 1)`, selects candidate features without replacement at each
split when `maxFeatures` is smaller than the input width. The default considers every feature.

We wrote the forest by hand from Breiman (2001). The vote is his Definition 1.1, where each tree
casts a unit vote, and the regression mean is his average over the trees. scikit-learn's
`RandomForestClassifier` averages the trees' class probabilities. Two trees that say class 0 with
leaf probability 0.6 and one that says class 1 with probability 1 give class 0 here and class 1
there, 0.4 against 0.6. Breiman's Forest-RI draws a small group of features at each node, so
with the default budget of every feature our forest is bagging. He grows unpruned trees to
maximum size. Ours stop at `maxDepth`, or earlier when no split lowers the impurity.

These are standalone reference models, with no API builder and no model-correctness theorem.
`TorchLeanTest.Models.Trees` checks the bootstrap samples and feature draws against a Python copy
of `TorchLean.Random`, the trees against scikit-learn's trees on the same samples, and the mean and
the unit vote with its tie rule.

References:

- Breiman (2001), "Random Forests", Machine Learning 45(1), 5-32, Definition 1.1 and Forest-RI.
  https://doi.org/10.1023/A:1010933404324
- scikit-learn 1.9.1 user guide, Section 1.11.2.1 (Random Forests).
  https://scikit-learn.org/1.9/modules/ensemble.html
-/

public section

namespace TorchLean

/-- A random forest of `nTrees` trees with thresholds in `α` and leaves in `β`: regression trees
(`β = α`) averaged by `mean`, or classifier trees combined by `vote`. -/
structure RandomForest (α β : Type) (nTrees maxDepth nFeatures : Nat) where
  /-- The trees in the ensemble, stored as a fixed-length tensor. -/
  trees : Tensor (DecisionTree α β nFeatures maxDepth) [nTrees]

namespace RandomForest

variable {α : Type} [Storage α] [Context α]

/-- Draw `batch` row indices with replacement for one tree.

Each draw chooses from the full original batch. A repeated index repeats both the observation and
its target during training, and undrawn rows are absent from that tree. `treeIndex` selects the
tree's stream, so growing the forest keeps the samples of the trees it already has. `hBatch` rules
out drawing from an empty dataset.
-/
def bootstrapIndices {batch : Nat} (seed treeIndex : Nat) (hBatch : batch ≠ 0) :
    Array (Fin batch) :=
  let key := Random.keyOf seed (2 * treeIndex)
  (Array.finRange batch).map fun i =>
    ⟨Random.sampleNat key i.val batch, Nat.mod_lt _ (Nat.pos_of_ne_zero hBatch)⟩

/-- Select candidate features without replacement for a single node.

A partial Fisher-Yates shuffle chooses `min maxFeatures nFeatures` distinct indices. The selected
indices are then sorted, so equally good splits keep the lower feature index whatever the draw
order. A zero budget yields no candidates and therefore a leaf.

Nodes are numbered heap-style: the root has `nodeIndex = 0`, and the children of node `i` are
`2 * i + 1` and `2 * i + 2`. Each node's draw depends only on its seed, tree and position.
-/
def sampleFeatures (seed treeIndex nodeIndex nFeatures maxFeatures : Nat) :
    Array (Fin nFeatures) :=
  let treeKey := Random.keyOf seed (2 * treeIndex + 1)
  let key := Random.keyOf treeKey.toNat nodeIndex
  (Random.permutation key nFeatures maxFeatures).qsort (fun a b => a.val < b.val)

/-- The mean of the tree predictions, as in scikit-learn's `RandomForestRegressor.predict`. An
empty forest predicts `0`. -/
def mean {nTrees maxDepth nFeatures : Nat}
  (model : RandomForest α α nTrees maxDepth nFeatures)
  (x : Tensor α [nFeatures]) : Tensor α .scalar :=
  if _h0 : nTrees = 0 then
    Tensor.scalar 0
  else
    let rec go (i : Nat) (acc : α) : α :=
      if h : i < nTrees then
        let t := model.trees.getScalar ⟨i, h⟩
        let yi := DecisionTree.forward (α := α) (maxDepth := maxDepth) (nFeatures :=
          nFeatures) t x
        go (i + 1) (acc + yi)
      else
        Algebraic.divNat acc nTrees
    Tensor.scalar (go 0 0)

/-- Predict by majority vote across trees, keeping the first tied label in tree order.

An empty forest returns `default`.
-/
def vote {β : Type} [Storage β]
  [DecidableEq β] [Inhabited β]
  {nTrees maxDepth nFeatures : Nat}
  (model : RandomForest α β nTrees maxDepth nFeatures)
  (x : Tensor α [nFeatures]) : β :=
  if _h0 : nTrees = 0 then
    default
  else
    let preds : Tensor β [nTrees] :=
      Tensor.ofFn (fun i =>
        let t := model.trees.getScalar i
        DecisionTree.forward (α := α) (β := β)
          (maxDepth := maxDepth) (nFeatures := nFeatures) t x)
    DecisionTree.majorityLabel (Array.ofFn preds.getScalar)

/--
Fit a forest with seeded row sampling and greedy CART trees under `criterion`.

Each tree receives `batch` paired row/target draws with replacement. At each node, the search
covers the observed thresholds of at most `maxFeatures` sampled features and splits only when the
impurity decreases. Ties keep the lower feature index, then the first observed threshold in
bootstrap row order, and a `gini` leaf votes for the first tied label in the node's bootstrap row
order.

The default seed is `0`, and the default feature budget is the full input width. A smaller budget
samples a fresh subset at every node, and a budget of `0` gives leaf-only trees. Repeating a call
with the same data, seed and scalar backend reproduces its forest.
-/
def fit {β : Type} [Storage β] {batch nTrees maxDepth nFeatures : Nat}
  (criterion : DecisionTree.Criterion α β)
  (x : Tensor α [batch, nFeatures])
  (y : Tensor β [batch])
  (hBatch : batch ≠ 0) (seed : Nat := 0) (maxFeatures : Nat := nFeatures) :
  RandomForest α β nTrees maxDepth nFeatures :=
  let trees : Tensor (DecisionTree α β nFeatures maxDepth) [nTrees] :=
    Tensor.ofFn fun k =>
      let examples : Array (DecisionTree.Example α β nFeatures) :=
        (bootstrapIndices seed k.val hBatch).map fun i => { x := x.unstack i, y := y.getScalar i }
      let root :=
        if nFeatures ≤ maxFeatures then
          DecisionTree.fitNode criterion maxDepth examples
        else
          DecisionTree.fitNode criterion maxDepth examples
            (sampleFeatures seed k.val · nFeatures maxFeatures)
      { root := root }
  { trees := trees }

end RandomForest

end TorchLean

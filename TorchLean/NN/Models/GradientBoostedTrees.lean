/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.DecisionTree
public import TorchLean.Tensor.ConcatSlice

/-!
# Gradient boosted trees (spec model)

A reference specification of gradient boosting with the regression trees of
`TorchLean/NN/Models/DecisionTree.lean`: an ensemble that grows by one tree per step. The code is
plain recursion and folds that are easy to reason about, and it is not tuned for speed.

References (classical):
- Gradient boosting: Friedman, "Greedy Function Approximation: A Gradient Boosting Machine",
  Annals of Statistics 29(5), 1189-1232, 2001. https://doi.org/10.1214/aos/1013203451
- XGBoost: Chen and Guestrin, "XGBoost: A Scalable Tree Boosting System", Proc. 22nd ACM SIGKDD
  (KDD 2016), 785-794, split gain Eq. (7) in arXiv:1603.02754v3.
  https://doi.org/10.1145/2939672.2939785
- LightGBM: Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", Advances
  in Neural Information Processing Systems 30, 2017, Section 2.1 and Algorithm 1 (histogram
  split finding).
- scikit-learn 1.9.1 docs, `GradientBoostingRegressor`.
  https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html

Squared-error boosting fits trees to `target - prediction`, the negative gradient of the shared
loss `Tensor.mseLoss` (`TorchLean.Tensor.mseLossBackward`) up to the factor
`2 / batch`.

`GradientBoostedTrees.trainStep` is the least-squares case of Friedman (2001): fit a regression
tree to the residuals, then add it times `lr`, the factor scikit-learn's `GradientBoostingRegressor`
calls `learning_rate` and defaults to 0.1. The trees are CART, typed in by hand like the loop. Our
base prediction is whatever the caller stores in `initialPrediction`, and storing the target mean
gives scikit-learn's default `init` for squared error. We cite XGBoost and LightGBM for
comparison: these trees use neither second-order split gains nor histogram bins.

## Implementation status

No API builder implements this model, and no theorem is proved about it.
`TorchLeanTest.Models.Trees` checks the boosting steps against scikit-learn's
`GradientBoostingRegressor`, and the residuals against the tape's gradient of `.mseLoss`.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Gradient boosted regression ensemble: `nTrees` trees in a tensor, the shrinkage factor `lr` and a
constant base prediction.
-/
structure GradientBoostedTrees (α : Type) (nFeatures nTrees maxDepth : Nat) where
  /-- The boosted regression trees, applied in order and summed. -/
  trees : Tensor (DecisionTree α α nFeatures maxDepth) [nTrees]
  /-- The shrinkage factor multiplying each tree's contribution. -/
  lr : α
  /-- The constant base prediction that the trees correct. -/
  initialPrediction : α

/-!
## Forward pass

Every forward pass takes inputs of `nFeatures` features. The depth `maxDepth` bounds the splits on
any root-to-leaf path and is independent of the feature count.
-/

/--
Forward pass for a gradient boosted ensemble on a single input.

Starting at `initialPrediction`, the trees are visited in index order with the update
`acc := acc + lr * tree_i(x)`. Shrinkage multiplies each tree's output before its addition, and
under rounding the result can differ from `initialPrediction + lr * Σᵢ tree_i(x)`.
-/
def GradientBoostedTrees.forward {nTrees maxDepth nFeatures : Nat}
  (model : GradientBoostedTrees α nFeatures nTrees maxDepth)
  (input : Tensor α [nFeatures]) :
  Tensor α .scalar :=
  let rec
    /-- Add `model.lr` times the prediction of each tree from index `i` on to `acc`, in index
    order. -/
    accumulate (i : Nat) (acc : α) : α :=
      if h : i < nTrees then
        let tree := model.trees.getScalar ⟨i, h⟩
        let treePrediction := DecisionTree.forward (α := α) (maxDepth := maxDepth)
          (nFeatures := nFeatures) tree input
        accumulate (i + 1) (acc + model.lr * treePrediction)
      else acc
  let ensemblePrediction := accumulate 0 model.initialPrediction
  Tensor.scalar ensemblePrediction

/--
Squared-error residuals `target - prediction` of the current ensemble, one per row: the targets
for the next tree.
-/
def GradientBoostedTrees.residuals {batch nTrees maxDepth nFeatures : Nat}
  (model : GradientBoostedTrees α nFeatures nTrees maxDepth)
  (input : Tensor α [batch, nFeatures])
  (target : Tensor α [batch]) :
  Tensor α [batch] :=
  let predictions : Tensor α [batch] :=
    Tensor.mapLeading [batch] (forward model) input
  target - predictions

/--
One gradient-boosting "add a tree" step: the `Tensor.mseLoss` of the current model on the batch,
paired with the model that has one more tree. That tree is `tree?` when given, for a tree fit
elsewhere, and otherwise a regression tree that `DecisionTree.fit` fits to the current residuals,
which keeps the baseline self-contained and deterministic. The current predictions are computed
once, for the loss and the residuals.
-/
def GradientBoostedTrees.trainStep {batch nTrees maxDepth nFeatures : Nat}
  (model : GradientBoostedTrees α nFeatures nTrees maxDepth)
  (input : Tensor α [batch, nFeatures])
  (target : Tensor α [batch])
  (tree? : Option (DecisionTree α α nFeatures maxDepth) := none) :
  (Tensor α .scalar × GradientBoostedTrees α nFeatures (nTrees + 1) maxDepth) :=
  let predictions : Tensor α [batch] :=
    Tensor.mapLeading [batch] (forward model) input
  let loss := Tensor.scalar (Tensor.mseLoss predictions target)
  let newTree := match tree? with
    | some tree => tree
    | none =>
        DecisionTree.fit (maxDepth := maxDepth) .squaredError input (target - predictions)
  -- Append `newTree` as the last tree.
  let newTrees := Tensor.cat (s := [0]) ⟨0, by simp⟩ ![nTrees, 1]
      (Fin.cons model.trees
          (Fin.cons (Tensor.stackLeading (fun _ => Tensor.scalar newTree)) finZeroElim))
      [nTrees + 1]
  let updatedModel := {
    model with
    trees := newTrees
  }
  (loss, updatedModel)

/-- Split-count feature importance for an ensemble: the share of all split nodes that test each
feature.

The counts are naturals and each share is their exact ratio to the total, rounded once into the
scalar type, so a count beyond the scalar type's integers (`2 ^ 24` in binary32) still counts. An
ensemble without splits gives all zeros. Gain-based importance, as in XGBoost or LightGBM, weights
each split by its loss reduction and can rank features differently.
-/
def GradientBoostedTrees.featureImportance {nTrees maxDepth nFeatures : Nat}
  (model : GradientBoostedTrees α nFeatures nTrees maxDepth) :
  Tensor α [nFeatures] :=
  let rec
    /-- Add the split counts of each tree from index `i` on to `acc`, in index order. -/
    accumulate (i : Nat) (acc : Tensor Nat [nFeatures]) : Tensor Nat [nFeatures] :=
      if h : i < nTrees then
        let tree := model.trees.getScalar ⟨i, h⟩
        accumulate (i + 1) (DecisionTree.Node.featureCounts tree.root acc)
      else acc
  let counts := accumulate 0 (Tensor.ofFn fun _ => 0)
  let total := (List.finRange nFeatures).foldl (fun total i => total + counts.getScalar i) 0
  Tensor.ofFn fun i => (((counts.getScalar i : ℚ) / total : ℚ) : α)

end TorchLean

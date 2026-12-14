/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean kmeans --device cpu
-/

module

public import TorchLean.NN.Models.KMeans
public import TorchLeanExamples.Models.Classical.Fit

/-!
# k-means

Three clusters of six points in the plane, around `(-2, 0)`, `(2, 0)` and `(0, 3)`. `fitLloyd` seeds
three centroids by k-means++ and runs Lloyd's algorithm (`KMeans.fit`); `main` trains `nn.kmeans`
with Adam on the mean distortion `Loss.kmeans`, so its gradients come from the autograd tape. Both
start from the same k-means++ seeding.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Classical.KMeans
open TorchLean

/-- The cluster centres. -/
def centers : Array (Float × Float) := #[(-2, 0), (2, 0), (0, 3)]

/-- The six offsets of each cluster's points from its centre. -/
def offsets : Array (Float × Float) :=
  #[(0.3, 0.1), (-0.2, 0.3), (0.1, -0.3), (-0.3, -0.1), (0.2, 0.2), (-0.1, -0.2)]

/-- The 18 points, cluster by cluster. -/
def points : Tensor Float [18, 2] :=
  Tensor.stackLeading fun i =>
    let (cx, cy) := centers[i.val / 6]?.getD (0, 0)
    let (dx, dy) := offsets[i.val % 6]?.getD (0, 0)
    Tensor.ofFn ![cx + dx, cy + dy]

/-- The points as training samples against no target (`Loss.kmeans` reads the distances alone):
each carries a scalar that no loss reads. -/
def samples : Array (autograd.Model.Target.Sample Float [2] .none) :=
  (Array.finRange 18).map fun i => { input := points.unstack i, target := Tensor.scalar 0 }

/-- k-means++ and ten Lloyd steps on the points, and the inertia of the result. -/
def fitLloyd (seed : UInt64 := 0) : Tensor Float [3, 2] × Float :=
  let centroids := TorchLean.KMeans.fit (by decide) (by decide) points 10 seed
  (centroids, TorchLean.KMeans.inertia (by decide) centroids points)

/-- The mean distortion as the trainer objective. -/
def objective : autograd.Model.Loss [3] .none :=
  .custom "k-means distortion" fun {_} _ _ => fun {_} _ _ => fun distances =>
    Loss.kmeans (batch := []) distances

/-- The trainer: `nn.kmeans 3 2` from the k-means++ centroids of the points. -/
def trainer (runtime : Trainer.RunConfig) : TorchLean.Trainer [2] [3] .none :=
  Trainer.create (nn.kmeans 3 2 (centroids := some (TorchLean.KMeans.plusPlus (by decide) points)))
    { runtime with target := .none, objective }

/-- Default run settings: Adam at rate `0.1`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.1 } }

/-- Print Lloyd's inertia, then train `nn.kmeans` for 100 full-batch steps. -/
def main (args : List String) : IO Unit := do
  let (centroids, inertia) := fitLloyd
  IO.println s!"kmeans: k-means++ and Lloyd: inertia {inertia}, centroids {centroids.toArray}"
  Fit.main "kmeans" runConfig 100 trainer samples args

end TorchLeanExamples.Models.Classical.KMeans

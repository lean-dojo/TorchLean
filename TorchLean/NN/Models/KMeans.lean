/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Latent
public import TorchLean.NN.Loss
public import TorchLean.Tensor.Random

/-!
# k-means

k-means clusters points `x₁, …, xₙ ∈ ℝᵈ` around `k` centroids `c₁, …, c_k` by minimizing the
distortion (scikit-learn's inertia) `J(c) = Σᵢ minⱼ ‖xᵢ - cⱼ‖²`.

The centroids are a `Codebook` (`Codebook.ofTable` of the `k × d` matrix), so a point's nearest
centroid is `Codebook.nearest`, the first one on a tie and the first NaN distance as in
`torch.argmin`, and its distances are `nn.functional.squaredDistances`, the vector-quantization
ones.

- `KMeans.plusPlus` picks the initial centroids by k-means++ (Arthur and Vassilvitskii, Section
  2.2): the first uniformly among the points, each next one with probability proportional to the
  squared distance `D(x)²` of a point to its nearest chosen centroid.
- `KMeans.lloydStep` is one step of Lloyd's algorithm: assign each point to its nearest centroid,
  once per step (`Codebook.assign`), then move each centroid to the mean of its points. A centroid
  with no points stays where it is. `KMeans.fit` runs k-means++ and then `iterations` Lloyd steps.
- `nn.kmeans` is the same model as a trainable layer: its parameter is the `k × d` centroid matrix
  and its output the `k` squared distances `‖x - cⱼ‖²` of a sample. `Loss.kmeans` takes the
  distance to the nearest centroid, the first one on a tie as in `Codebook.nearest`, and reduces
  over the samples, so the trainer's autograd gives the gradient of the distortion, `2 (cⱼ - xᵢ)`
  summed over the points assigned to `cⱼ`. Bottou and Bengio show that Lloyd's step is the Newton
  step on `J` and that SGD on it is MacQueen's online k-means.

References:

- S. P. Lloyd, "Least squares quantization in PCM", IEEE Transactions on Information Theory 28(2),
  129-137 (1982). https://doi.org/10.1109/TIT.1982.1056489
- D. Arthur and S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding", SODA 2007,
  1027-1035. https://dl.acm.org/doi/10.5555/1283383.1283494
- L. Bottou and Y. Bengio, "Convergence Properties of the K-Means Algorithms", NeurIPS 7 (1995).
- scikit-learn 1.9, `sklearn.cluster.KMeans` (`init="k-means++"`, `algorithm="lloyd"`).
-/

@[expose] public section

namespace TorchLean

open Ops
open TorchLean.Tensor

namespace KMeans

variable {α : Type} [Storage α] [Context α]

/-- The distortion `Σᵢ minⱼ ‖xᵢ - cⱼ‖²` of the points `X` (scikit-learn's `inertia_`), a NaN if
a distance is one. -/
def inertia {n k d : Nat} (hk : 0 < k) (centroids : Tensor α [k, d]) (X : Tensor α [n, d]) : α :=
  let book := Codebook.ofTable centroids
  (List.finRange n).foldl (fun total i => total + book.nearestDistance (X.unstack i) hk) 0

/-- One step of Lloyd's algorithm: each centroid moves to the mean of the points nearest to it,
and a centroid with no points stays. The nearest centroids are computed once, by
`Codebook.assign`. -/
def lloydStep {n k d : Nat} (hk : 0 < k) (X : Tensor α [n, d]) (centroids : Tensor α [k, d]) :
    Tensor α [k, d] :=
  let labels := (Codebook.ofTable centroids).assign (batch := [n]) X hk
  Tensor.stackLeading fun j =>
    let members := (List.finRange n).filter fun i => labels.getScalar i == j
    if members.isEmpty then centroids.unstack j
    else
      let total := members.foldl (fun total i => total + X.unstack i) (Tensor.full [d] 0)
      let count := members.foldl (fun count _ => count + 1) (0 : α)
      Tensor.map (fun entry => entry / count) total

/-- k-means++ seeding: the first centroid uniformly among the rows of `X`, then each next one
with probability proportional to its squared distance to the nearest centroid chosen so far
(`D²` weighting, `Codebook.nearestDistance` over the chosen rows), from the uniform draws of
`Random.uniform seed`. -/
def plusPlus {n k d : Nat} (hn : 0 < n) (X : Tensor α [n, d]) (seed : UInt64 := 0) :
    Tensor α [k, d] :=
  let draws : Tensor α [k] := Random.uniform seed
  let total (weights : Fin n → α) : α :=
    (List.finRange n).foldl (fun sum i => sum + weights i) 0
  let chosen := (List.finRange k).foldl (fun (chosen : Array (Fin n)) j =>
    let book : Codebook α chosen.size [d] := ⟨fun c => X.unstack chosen[c]⟩
    let weights : Fin n → α := fun i =>
      if h : 0 < chosen.size then book.nearestDistance (X.unstack i) h else 1
    chosen.push (Random.sampleIndex hn weights (draws.getScalar j * total weights))) #[]
  Tensor.stackLeading fun j => X.unstack (chosen[j.val]?.getD ⟨0, hn⟩)

/-- k-means: k-means++ seeding under `seed`, then `iterations` steps of Lloyd's algorithm. -/
def fit {n k d : Nat} (hn : 0 < n) (hk : 0 < k) (X : Tensor α [n, d]) (iterations : Nat)
    (seed : UInt64 := 0) : Tensor α [k, d] :=
  (List.range iterations).foldl (fun centroids _ => lloydStep hk X centroids)
    (plusPlus hn X seed)

end KMeans

namespace nn

/-- k-means as a trainable layer over any `batchShape`: its parameter is the `clusterCount ×
inputWidth` centroid matrix, from `centroids` (for example `KMeans.plusPlus` of the data) or else
from `weightInit`, and its output the squared distances of each sample to the centroids
(`functional.squaredDistances`). Train it
with `Loss.kmeans`, or set its centroids by `KMeans.fit`. PyTorch analogue: `torch.cdist(x, c) ** 2`
with a learnable `c`. -/
def kmeans (clusterCount inputWidth : Nat) (batchShape : Shape := [])
    (centroids : Option (Tensor Float [clusterCount, inputWidth]) := none)
    (weightInit : Init.Scheme := .uniform (-1) 1) :
    Builder (Sequential (batchShape ++ [inputWidth]) (batchShape ++ [clusterCount])) :=
  withInitializationSeed weightInit fun seed =>
    let shape : Shape := [clusterCount, inputWidth]
    let initial : Init.Source shape := match centroids with
      | some values => .tensor values
      | none => .scheme weightInit seed
    pure <| Sequential.fromLayer
      { kind := s!"KMeans({clusterCount}, {inputWidth})"
        stateShapes := [shape]
        init := .cons initial .nil
        validateConfig := do
          if clusterCount = 0 then throw "KMeans: cluster count must be positive"
          if inputWidth = 0 then throw "KMeans: input width must be positive"
          weightInit.validate
        forward := fun _ {α} _ _ => fun {m} _ _ => fun c x =>
          functional.mapLeading (m := m) (α := α) batchShape x
            (functional.squaredDistances (m := m) (α := α) c) }

end nn

namespace Loss

/-- The k-means distortion of the squared distances `distances : batch ++ [k]` that `nn.kmeans`
returns: the distance of each sample to its nearest centroid, reduced over the samples by
`reduction` (default the mean; `.sum` is scikit-learn's inertia). The value of a sample is the max
pooling over the last axis (`Op.pool .max`) of the distances subtracted from zero, subtracted from
zero again: the smallest distance exactly, infinite ones included, with `+0` for a zero, and a NaN
where the row has a NaN. The tangent and the cotangent are those of the distances times the
`topkMask` of one entry of their negations, summed over the last axis, which `Op.straightThrough`
passes on. That mask ranks a NaN below every number and keeps the first of tied entries, so a
sample's whole cotangent goes to its first smallest distance that is not a NaN, as
`Codebook.nearest` assigns a row without a NaN, or to its first distance where all are NaN, and
none to the others. Each form alone fails somewhere: the pooling lets a NaN win, so at `[NaN, 1]`
its pullback sends the cotangent to the NaN, and the product's value at `[0, ∞]` is `∞ · 0`, a
NaN. The masked factor is the distances with the value zero (`Op.straightThrough` of the distances
and zeros), so its tangent `d' · mask` has no `∞ · 0` either. With no centroid (`k = 0`) the
pooling's window has no entry, which `Op.check` rejects, so the checked interpreter and the tapes
fail rather than report a perfect fit; the total pure interpreter (`m := Id`) gives `0`. -/
def kmeans {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch : Shape} {k : Nat} (distances : Ref (m := m) (α := α) (batch ++ [k]))
    (reduction : Reduction := .mean) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let last : Fin (batch ++ [k]).rank := ⟨batch.rank, by simp [Shape.rank_eq_length]⟩
  let zeros ← Ops.const (m := m) (α := α) (Tensor.zeros (batch ++ [k]))
  let negated ← Ops.apply (m := m) (α := α) .sub (zeros, distances, ())
  let selected ← Ops.apply (m := m) (α := α) .mul
    ((← Ops.apply (m := m) (α := α) .straightThrough (distances, zeros, ())),
      (← Ops.apply (m := m) (α := α) (.topkMask last 1) (negated, ())), ())
  let slope ← reduce (m := m) (α := α)
    (← nn.functional.sum (m := m) (α := α) selected (some [last])) reduction
  let window : Shape.Window (batch ++ [k]).rank :=
    Shape.Window.leading (S := [k]) batch { kernel := fun _ => k }
  let largest ← Ops.apply (m := m) (α := α) (.pool .max window false) (negated, ())
  let zero ← Ops.const (m := m) (α := α) (Tensor.zeros ((batch ++ [k]).pool window false))
  Ops.apply (m := m) (α := α) .straightThrough
    (slope, ← reduce (m := m) (α := α) (← Ops.apply (m := m) (α := α) .sub (zero, largest, ()))
      reduction, ())

end Loss

end TorchLean

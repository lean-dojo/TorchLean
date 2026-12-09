/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Batteries.Data.Float.Rat
public import TorchLeanExamples.Models.Classical.KMeans
public import TorchLean.NN.Autograd.Function
public import TorchLean.Tensor.Context.Rational

/-!
# k-means in native `Float`

`run` repeats the fit of the `kmeans` example, `fitLloyd`: k-means++ seeding of three centroids of
its 18 points and ten Lloyd steps (`KMeans.fit`) in native `Float`. The same fit over `ℚ` starts
from the rational values of the same points and the same uniform draws.

* The `Float` centroids must be within `10^-12` of the rational ones relative to the largest, and
  the `Float` inertia within `10^-12` of the rational one relative to it. Roundoff moves them by a
  few units of `2^-53`, and a point assigned to another cluster moves a centroid by more than
  `0.4`.
* `Loss.kmeans` of one sample on the CPU tape at the distances `[0, ∞]` must be `0` with the
  gradient `[1, 0]`, where a product with the nearest entry's mask gives `∞ · 0`, and its gradient
  at `[NaN, 1]` must be `[0, 1]`, where the max pooling's pullback sends it to the NaN.
-/

@[expose] public section

namespace TorchLeanTest.Models.KMeans
open TorchLean
open scoped TorchLean.RationalAlgebraic

/-- The rational value of a finite `Float`, and `0` at the others. -/
def run.rational (x : Float) : ℚ := x.toRat?.getD 0

/-- The largest distance between entries of `actual` and `exact` at the same index, divided by
the largest magnitude in `exact`, or `none` if an entry of `actual` is not finite or the sizes
differ. -/
def run.relativeError (actual : Array Float) (exact : Array ℚ) : Option ℚ := do
  let values ← actual.mapM Float.toRat?
  guard (values.size == exact.size)
  let scale := exact.foldl (fun m q => max m |q|) 0
  let error := (values.zip exact).foldl (fun m (value, q) => max m |value - q|) 0
  return if scale = 0 then error else error / scale

/-- `Loss.kmeans` of one sample with two distances, summed. -/
def run.nearestLoss : autograd.TensorFunction [2] [] := fun distances =>
  Loss.kmeans (batch := []) distances .sum

/-- The `Float` fit of the example against the fit over `ℚ`, and `run.nearestLoss` at a nonfinite
distance. -/
def run : IO Unit := do
  let points : Tensor ℚ [18, 2] :=
    Tensor.map run.rational TorchLeanExamples.Models.Classical.KMeans.points
  let (centroids, inertia) := TorchLeanExamples.Models.Classical.KMeans.fitLloyd
  let exact : Tensor ℚ [3, 2] := KMeans.fit (by decide) (by decide) points 10
  let exactInertia := KMeans.inertia (by decide) exact points
  let some centroidError := run.relativeError centroids.toArray exact.toArray
    | throw <| IO.userError s!"k-means: the Float centroids {centroids.toArray} are not finite"
  let some inertiaError := run.relativeError #[inertia] #[exactInertia]
    | throw <| IO.userError s!"k-means: the Float inertia {inertia} is not finite"
  unless centroidError ≤ 1 / 10 ^ 12 && inertiaError ≤ 1 / 10 ^ 12 do
    throw <| IO.userError s!"k-means: Float centroids {centroids.toArray} and inertia {inertia}, \
      over ℚ {exact.toArray.map fun q : ℚ => (q : Float)} and {(exactInertia : Float)}"
  let pair (a b : Float) : Tensor Float [2] := Tensor.ofFn fun i => if i.val = 0 then a else b
  let (nearInfinity, value) ← autograd.grad run.nearestLoss (pair 0 (1 / 0)) (value := true)
  let nearNaN ← autograd.grad run.nearestLoss (pair (0 / 0) 1)
  unless value.item == 0 && nearInfinity.toArray == #[1, 0] && nearNaN.toArray == #[0, 1] do
    throw <| IO.userError s!"k-means loss at [0, ∞]: {value.item} with the gradient \
      {nearInfinity.toArray}, expected 0 and [1, 0]; the gradient at [NaN, 1]: {nearNaN.toArray}"
  IO.println s!"  k-means++ and Lloyd: Float within 10^-12 of ℚ, inertia {inertia}; the loss \
    at [0, ∞] and [NaN, 1]"

end TorchLeanTest.Models.KMeans

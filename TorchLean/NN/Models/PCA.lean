/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Loss
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.LinearAlgebra.Algorithms
public import TorchLean.NN.Ops.Pure

/-!
# PCA (spec model)

Principal Component Analysis is modeled as a centered linear projection: subtract a stored mean,
then multiply by a matrix whose rows are the learned components. The transform and the inverse
transform are closed-form functions of these parameters. Fitting is iterative and approximate,
and its name says so: `fitLeadingComponent` estimates one leading component by power iteration.

The maximum-variance formulation in Bishop's Section 12.1.1 is the definition we coded by hand:
the leading component is a unit eigenvector for the largest eigenvalue of the sample covariance.
scikit-learn's `PCA` gets its components from an SVD of the centered data. We run power iteration
on the covariance, which finds the top direction and nothing else. The divisor is `n - 1`, as in
scikit-learn's `explained_variance_`, so the samples `-1, 0, 1` of one coordinate give variance 1,
where dividing by `n` would give 2/3.

References:

- Pearson (1901), "On Lines and Planes of Closest Fit to Systems of Points in Space", The London,
  Edinburgh, and Dublin Philosophical Magazine and Journal of Science 2(11), 559-572.
  https://doi.org/10.1080/14786440109462720
- Hotelling (1933), "Analysis of a complex of statistical variables into principal components",
  Journal of Educational Psychology 24(6), 417-441. https://doi.org/10.1037/h0071325
- Bishop (2006), "Pattern Recognition and Machine Learning", Springer, Section 12.1.1 (Maximum
  variance formulation). https://doi.org/10.1007/978-0-387-45528-0
- scikit-learn 1.9.1, `sklearn.decomposition.PCA` (SVD solver, `explained_variance_`).
  https://scikit-learn.org/1.9/modules/generated/sklearn.decomposition.PCA.html

The projection, the inverse transform and the reconstruction error are written once, in
`PCA.project`, `PCA.reconstruct` and `PCA.squaredError`, with registered operators. Their gradients
come from the tape and their values from the pure interpreter `Ops Id α`, which `forward`,
`inverse` and `reconstructionError` evaluate. No backward pass is written by hand.

## Implementation status

No API builder implements this model, and no theorem is proved about it.
`TorchLeanTest/Models/PCA.lean` checks the fit against scikit-learn's `PCA`, the tape gradients
against PyTorch and central differences, and gradient descent on the reconstruction error, and
`TorchLeanTest/CUDA/PCA.lean` runs that descent on CUDA.
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Parameters of a PCA model: `outDim` principal directions over `inDim` input coordinates, the
mean used for centering and the variance that each direction explains.

The layout follows the usual PCA API. `PCA.forward` maps every input of a batch of any shape to
`outDim` coordinates, and `PCA.inverse` maps coordinates back to `inDim`.
-/
structure PCA (α : Type) [Storage α]
    (inDim outDim : Nat) where
  /-- Principal directions, one row for each output coordinate. -/
  components : Tensor α [outDim, inDim]
  /-- Coordinate-wise sample mean subtracted before projection. -/
  mean : Tensor α [inDim]
  /-- Covariance eigenvalue associated with each selected component. -/
  explainedVariance : Tensor α [outDim]

namespace PCA
section Programs
open Ops
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The projection `components · (x - mean)`: a `.sub`, then one `.matmul` of the component matrix
with the centered input. -/
def project {inDim outDim : Nat}
    (components : Ref (m := m) (α := α) [outDim, inDim]) (mean : Ref (m := m) (α := α) [inDim])
    (input : Ref (m := m) (α := α) [inDim]) :
    m (Ref (m := m) (α := α) [outDim]) := do
  let centered ← Ops.apply (m := m) (α := α) .sub (input, mean, ())
  Ops.apply (m := m) (α := α)
    (.matmul (batchA := []) (batchB := []) (batch := []) (m := outDim) (n := inDim) (p := 1)
      false true (fun h => nomatch h) (fun _ => rfl) Shape.BroadcastTo.proof
      Shape.BroadcastTo.proof) (components, centered, ())

/-- The inverse transform `componentsᵀ · y + mean`: one `.matmul` of the coordinates, as a row,
with the component matrix, then an `.add`. -/
def reconstruct {inDim outDim : Nat}
    (components : Ref (m := m) (α := α) [outDim, inDim]) (mean : Ref (m := m) (α := α) [inDim])
    (reduced : Ref (m := m) (α := α) [outDim]) :
    m (Ref (m := m) (α := α) [inDim]) := do
  let combination ← Ops.apply (m := m) (α := α)
    (.matmul (batchA := []) (batchB := []) (batch := []) (m := 1) (n := outDim) (p := inDim)
      true false (fun _ => rfl) (fun h => nomatch h) Shape.BroadcastTo.proof
      Shape.BroadcastTo.proof) (reduced, components, ())
  Ops.apply (m := m) (α := α) .add (combination, mean, ())

/-- The squared reconstruction error `Σ_i (x - reconstruct (project x))_i²`. -/
def squaredError {inDim outDim : Nat}
    (components : Ref (m := m) (α := α) [outDim, inDim]) (mean : Ref (m := m) (α := α) [inDim])
    (input : Ref (m := m) (α := α) [inDim]) :
    m (Ref (m := m) (α := α) .scalar) := do
  let reduced ← project (m := m) (α := α) components mean input
  let reconstructed ← reconstruct (m := m) (α := α) components mean reduced
  let residual ← Ops.apply (m := m) (α := α) .sub (input, reconstructed, ())
  TorchLean.Loss.reduce (m := m) (α := α)
    (← Ops.apply (m := m) (α := α) .mul (residual, residual, ())) .sum

end Programs

/-- The shapes of the parameters `[components, mean]` of `squaredErrorProgram`. -/
abbrev parameterShapes (inDim outDim : Nat) : List Shape := [[outDim, inDim], [inDim]]

/-- `squaredError` as a program over the components and the mean followed by the input, the
argument order of `autograd.Program.grad`. -/
def squaredErrorProgram (inDim outDim : Nat) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (parameterShapes inDim outDim ++ [[inDim]]) .scalar :=
  fun {β} _ _ {m} _ _ => fun components mean input =>
    squaredError (α := β) (m := m) components mean input

end PCA

/-- Center every input of `input : batchShape ++ [inDim]` and project it onto the components:
`y = components · (x - mean)`, `project` in the pure interpreter on each input, at the batch shape.
`batchShape := []` projects one input and `[n]` the `n` rows of a matrix. -/
def PCA.forward {inDim outDim : Nat} {batchShape : Shape}
  (m : PCA α inDim outDim)
  (input : Tensor α (batchShape ++ [inDim])) :
  Tensor α (batchShape ++ [outDim]) :=
  Tensor.mapLeading batchShape
    (fun x => Id.run (project (m := Id) (α := α) m.components m.mean x)) input

/-- Inverse transform: reconstruct `x ≈ componentsᵀ · y + mean` from every coordinate vector of
`reduced : batchShape ++ [outDim]`, `reconstruct` in the pure interpreter on each, at the batch
shape. -/
def PCA.inverse {inDim outDim : Nat} {batchShape : Shape}
  (m : PCA α inDim outDim)
  (reduced : Tensor α (batchShape ++ [outDim])) :
  Tensor α (batchShape ++ [inDim]) :=
  Tensor.mapLeading batchShape
    (fun y => Id.run (reconstruct (m := Id) (α := α) m.components m.mean y)) reduced

/-- Approximate one leading PCA component with deterministic multistart power iteration.

The fit centers the samples and uses the covariance `Xᵀ X / (n - 1)`. It runs `iterations` steps
from the normalized all-ones vector and from every coordinate vector, then keeps the result with
the largest Rayleigh quotient. The coordinate starts span the input space, so a dominant
eigenspace cannot be orthogonal to all of them, but convergence depends on the spectral gap and
the iteration count.

The covariance is divided by its largest entry magnitude before iterating, so normalizing an
iterate never squares the covariance's original magnitude, and the eigenvalue is scaled back
afterwards. Forming the covariance itself can overflow. Zero covariance keeps a unit direction
and reports zero variance. Eigenvectors are determined up to sign, so the single output component
is negated when its first coordinate is negative. With `inDim + 1` starts the iteration cost is
cubic in `inDim`.
-/
def PCA.fitLeadingComponent {nSamples inDim : Nat}
  (data : Tensor α [nSamples, inDim])
  (iterations : Nat)
  (hSamples : 1 < nSamples) (hDim : 0 < inDim) :
  PCA α inDim 1 :=
  -- The mean sums over axis 0, which `hSamples` makes nonempty.
  have inst : Shape.NonemptyAxis 0 (Shape.dim nSamples (Shape.dim inDim Shape.scalar)) := by
    apply Shape.nonemptyAxis_zero_of_ne
    intro h
    subst nSamples
    simp at hSamples
  let mean : Tensor α [inDim] := Tensor.map (Algebraic.divNat · nSamples)
    (castShape (reduce .sum data [⟨0, inst.axisInBounds.proof⟩] false)
      (Shape.reduce_singleton _ _))

  let centeredData := Tensor.stackLeading (fun i => Tensor.unstack data i - mean)

  -- Sample covariance Xᵀ X / (n - 1). The n - 1 (Bessel's correction) makes it unbiased.
  let covariance := Tensor.matmul (Tensor.permute centeredData
      (Shape.adjacentSwap [nSamples, inDim] 0) [inDim, nSamples]) centeredData
  let covarianceScaled := Tensor.scale covariance (Algebraic.divNat 1 (nSamples - 1))

  -- Rescale before taking squared norms, which otherwise lose very small or large covariance.
  let coordinates := List.finRange inDim
  let matrixScale := coordinates.foldl (fun largest i =>
    coordinates.foldl (fun largest j =>
      Max.max largest (Algebraic.abs (getScalar (Tensor.unstack covarianceScaled i) j)))
        largest) 0
  let (iterationMatrix, restoreScale) := if matrixScale > 0 then
    (Tensor.map (fun value => value / matrixScale) covarianceScaled, matrixScale)
  else (covarianceScaled, 1)
  let initial := powerIteration iterationMatrix iterations
  -- A single fixed start can miss the leading component, even when it finds a nonzero eigenvalue.
  let (scaledEigenvalue, eigenvector) := coordinates.foldl (fun best coordinate =>
    let start := Tensor.ofFn (fun i => if i == coordinate then (1 : α) else 0)
    let candidate :=
      powerIteration iterationMatrix iterations (initial := start)
    if candidate.1 > best.1 then candidate else best) initial
  let eigenvalue := scaledEigenvalue * restoreScale

  let first := item (Tensor.unstack eigenvector ⟨0, hDim⟩)
  let sign : α := if first < 0 then -1 else 1
  let oriented := Tensor.scale eigenvector sign

  {
    components := Tensor.stackLeading (fun _ => oriented),
    mean := mean,
    explainedVariance := Tensor.stackLeading (fun _ => Tensor.scalar eigenvalue)
  }

/-- Reconstruction error: `||x - inverse(forward(x))||_2^2` (sum of squared coordinates),
`squaredError` in the pure interpreter.

PyTorch analogy: `torch.sum((x - x_hat) ** 2)`.
-/
def PCA.reconstructionError {inDim outDim : Nat}
  (m : PCA α inDim outDim)
  (input : Tensor α [inDim]) :
  α :=
  (Id.run (squaredError (m := Id) (α := α) m.components m.mean input)).item

/-- Cumulative explained variance: the prefix sums of `explainedVariance` (`Tensor.cumsum`). -/
def PCA.cumulativeExplainedVariance {α : Type} [Add α] [Zero α]
    [Storage α]
    {inDim outDim : Nat} (m : PCA α inDim outDim) :
    Tensor α [outDim] :=
  Tensor.cumsum m.explainedVariance ⟨0, Nat.zero_lt_one⟩


end TorchLean

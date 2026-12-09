/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Program
public import TorchLean.NN.Layer.Recurrent
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.LinearAlgebra.Algorithms
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Layers.Softmax
public import TorchLean.NN.Ops.Pure

/-!
# Gaussian Mixture Model (GMM) (spec model)

The model has `nComponents` multivariate Gaussians over `nFeatures` features, with

- mixing weights $\pi$,
- means $\mu$, and
- covariances $\Sigma$.

`GMM.forward` computes per-component log scores for a single input:

$$
\log \pi_k + \log \mathcal{N}(x \mid \mu_k, \Sigma_k).
$$

PyTorch analogies:

- `torch.distributions.MultivariateNormal` for $\mathcal{N}(x \mid \mu, \Sigma)$,
- `torch.distributions.MixtureSameFamily` for mixture distributions,
- `torch.softmax` for turning per-component log-probabilities into responsibilities.

Every function that evaluates the model first runs `isValid` and returns `none` when
it fails. The weights must be positive with a compensated total within `Algebraic.defaultEpsilon` of
one, and each covariance must pass `GMM.isPositiveDefinite`: symmetry under backend equality and a
positive computed pivot at every step of `Factorization.eliminate`, Gaussian elimination without
pivoting. Over exact reals that is Sylvester's criterion, but on a rounded backend a pass does not
certify positive definiteness over the reals. The scores use the stored weights without
renormalizing them, so the sum of their exponentials is a probability density in $x$ only when the
weights sum to one.
The default tolerance applies on exact backends too, and callers who need a stricter gate can run
`GMM.isValidWeightVector` with tolerance zero.

The scores are written once, in `GMM.scores`, with registered operators: their gradients come
from the tape and their values from the pure interpreter `Ops Id α`, which `GMM.forward` evaluates.
No backward pass is written by hand. The quadratic form and the log-determinant come from
`Factorization.eliminate` on the tape (`GMM.entryOps`), which the domain check runs with the
scalar's own arithmetic, one scalar entry at a time: about `nFeatures³` scalar operations per
component, so these specs suit small feature counts and reference use.

References (background, not required to read the code):

- Dempster, Laird, Rubin (1977), "Maximum Likelihood from Incomplete Data via the EM Algorithm",
  Journal of the Royal Statistical Society, Series B 39(1):
  https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- Bishop (2006), "Pattern Recognition and Machine Learning", Springer, Chapter 9 (Mixture Models
  and EM), Section 9.2.2 (EM for Gaussian mixtures):
  https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/
- scikit-learn 1.9.1, `sklearn.mixture.GaussianMixture` and `_estimate_gaussian_parameters` in
  `sklearn/mixture/_gaussian_mixture.py`:
  https://scikit-learn.org/1.9/modules/generated/sklearn.mixture.GaussianMixture.html

## Implementation status

No API builder implements this model, and no theorem is proved about it.
`TorchLeanTest/Models/GMM.lean` checks the scores, responsibilities, likelihoods and one EM step
against scikit-learn's `GaussianMixture`, the tape gradients against PyTorch and central
differences, and EM on two clusters, and `TorchLeanTest/CUDA/GMM.lean` runs the scores and their
gradients on CUDA.
-/

public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-! ## Parameters -/

/-- Parameters of a Gaussian mixture model (GMM). -/
structure GMM (α : Type) [Storage α]
    (nComponents nFeatures : Nat) where
  /-- Mixing weights $\pi_k$. Model operations require every weight to be strictly positive
  and their compensated total to be within `Algebraic.defaultEpsilon` of one. -/
  weights : Tensor α [nComponents]
  /-- Component means $\mu_k$. -/
  means : Tensor α [nComponents, nFeatures]
  /-- Component covariance matrices $\Sigma_k$. Model operations require each one to pass
  `isPositiveDefinite`. -/
  covariances : Tensor α [nComponents, nFeatures, nFeatures]

/-! ## Scalar operations on the tape -/

namespace GMM
section Entries
open Ops
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The scalar operations of the `Factorization` programs as registered operators on scalar
references: `.add`, `.sub`, `.mul`, `.div .none` and `.neg`, and the constants zero and one.
`GMM.scores` runs `Factorization.eliminate` and `Factorization.backSubstitute` with them, so their
gradients come from the operators' rules. -/
def entryOps : Factorization.ScalarOps m (Ref (m := m) (α := α) .scalar) where
  zero := Ops.const (m := m) (α := α) (Tensor.scalar 0)
  one := Ops.const (m := m) (α := α) (Tensor.scalar 1)
  add x y := Ops.apply (m := m) (α := α) .add (x, y, ())
  sub x y := Ops.apply (m := m) (α := α) .sub (x, y, ())
  mul x y := Ops.apply (m := m) (α := α) .mul (x, y, ())
  div x y := Ops.apply (m := m) (α := α) (.div .none) (x, y, ())
  neg x := Ops.apply (m := m) (α := α) .neg (x, ())

end Entries
end GMM

/-- Whether a matrix is symmetric under the scalar backend's equality operation. -/
def GMM.isSymmetric {n : Nat}
    (matrix : Tensor α [n, n]) : Bool :=
  (List.finRange n).all (fun i =>
    (List.finRange n).all (fun j => get2 matrix i j == get2 matrix j i))

/--
Sylvester's criterion as a Boolean test: the matrix compares symmetric under backend equality, and
every pivot of `Factorization.eliminate` on it, with the scalar's own arithmetic, compares positive.

The pivot of step `k` of elimination without pivoting is the ratio of the leading principal minors
of orders `k + 1` and `k`, the one of order zero being one. Over exact real arithmetic a pass
therefore means that every leading minor is positive, and the matrix is positive definite. A
rounded backend computes rounded pivots, so there a pass does not certify positive definiteness
over the reals, but it makes positive every pivot whose logarithm `GMM.scores` takes, which runs
the same elimination on the tape. The pivots keep the scale of the entries where the minors, their
products, leave the range of the backend: over binary64 the determinant of `2^600 I`
overflows and that of `2^-540 I` underflows to zero, while each pivot is a diagonal entry.
-/
def GMM.isPositiveDefinite {n : Nat}
    (matrix : Tensor α [n, n]) : Bool :=
  let reduced := Id.run (Factorization.eliminate .pure n 0
    ((List.finRange n).toArray.map fun i => (List.finRange n).toArray.map (get2 matrix i)))
  isSymmetric matrix &&
    (List.range n).all fun k => Context.isGreater ((reduced.getD k #[]).getD k 0) 0

/--
Kahan (compensated) sum of the mixture weights: the rounding error of each addition is subtracted
from the next weight before that weight is added.

With many components, a plain left-to-right sum of small weights can drift far enough from one to
reject a normalized mixture. Over exact arithmetic the correction is zero and this is the ordinary
sum.
-/
private def GMM.mixtureWeightTotal {n : Nat} (weights : Tensor α [n]) : α :=
  ((List.finRange n).foldl (fun (state : α × α) i =>
    let adjusted := weights.getScalar i - state.2
    let total := state.1 + adjusted
    (total, (total - state.1) - adjusted)) (0, 0)).1

/--
Checks that every mixture weight is positive and that their compensated total is within `tolerance`
of one in absolute error. A `tolerance` outside `[0, 1)` fails the check.

In binary floating point `1 / n` is exact only when `n` is a power of two, so a test against
exactly one could reject `init` before its first forward pass. The compensated total keeps
the reduction error small, and the tolerance absorbs the rounding in the weights themselves. The
default `Algebraic.defaultEpsilon` is the backend's configured numerical safeguard and applies to
exact scalar backends as well. A zero tolerance demands a computed total of exactly one. Model
operations use the default, so callers who want that stricter gate run this check themselves.
-/
def GMM.isValidWeightVector {n : Nat} (weights : Tensor α [n])
    (tolerance : α := Algebraic.defaultEpsilon) : Bool :=
  let toleranceValid := (tolerance == 0 || Context.isGreater tolerance 0) &&
    Context.isGreater 1 tolerance
  let positive :=
    (List.finRange n).all (fun i => Context.isGreater (weights.getScalar i) 0)
  let discrepancy := Algebraic.abs (mixtureWeightTotal weights - 1)
  toleranceValid && positive &&
    (discrepancy == tolerance || Context.isGreater tolerance discrepancy)

/--
Domain check for GMM parameters: at least one component and one feature, weights that pass
`GMM.isValidWeightVector` at its default tolerance, and covariances that all pass
`isPositiveDefinite`.

Accepted weights are used as stored, without rescaling them to sum to one.
-/
def GMM.isValid {nComponents nFeatures : Nat}
    (m : GMM α nComponents nFeatures) : Bool :=
  nComponents != 0 && nFeatures != 0 &&
    isValidWeightVector m.weights &&
    (List.finRange nComponents).all (fun k =>
      isPositiveDefinite (Tensor.unstack m.covariances k))

/-!
## The scores on the tape

`GMM.scores` writes the component log scores with registered operators. There is no solve or
determinant operator: `Factorization.eliminate` reduces `Σ_k` with `v = x - μ_k` as one more
column, `Factorization.backSubstitute` solves for `u = Σ_k⁻¹ v`, the quadratic form is `vᵀ u`,
and `log det Σ_k` is the sum of the logarithms of the pivots. At a diagonal `Σ_k` the multipliers
are zero and the pivots are the diagonal entries. A determinant, its reciprocal or an adjugate can
leave the range of the backend where the score is finite: over binary64 the determinant of
`2^600 I` overflows, and so does the reciprocal of the determinant of `2^-520 I`. Elimination
gives `Σ_k⁻¹ v` and pivots whose product is `det Σ_k` for every `Σ_k` whose leading minors are
nonzero, symmetric or not, so the tape treats the entries of `Σ_k` as independent, as PyTorch's
`torch.linalg.solve` and `torch.logdet` do, and does not symmetrize the covariance gradient, which
is `(Σ⁻ᵀ v vᵀ Σ⁻ᵀ - Σ⁻ᵀ) / 2` for component `k` at a unit upstream.

The divisions of `Factorization.eliminate` and `Factorization.backSubstitute` are the registered
`.div` (`GMM.entryOps`), whose pullback of a quotient `x / y` to `y` is
`-(Context.mulDivSquare g x 1 y)`, formed without `x / y`: it divides by `y` twice, choosing the
factors of each quotient to keep it in range. PyTorch's `-(g · ((x / y) / y))` underflows or
overflows where `(x / y) / y` does, though the exact gradient is finite. Over binary64, with one
component of weight `1`, mean zero and unit upstream, at one feature, covariance `2^800` and
`v = 2^500` it forms `u / p = 2^-1100`, which underflows to zero, and leaves the covariance gradient
the log term `-2^-801` alone, where the exact one is `2^-601 - 2^-801`; at covariance `2^-800` and
`v = 2^-500` the quotient is `2^1100` and the gradient `+∞` for `-2^799`. A multiplier `b / p` of
the elimination does the same at zero centered input and the covariance `[[p, b], [b, 2 b² / p]]`
with `p = 2^-800` and `b = 2^-200`: the score is `200 log 2 - log (2π)`, and PyTorch's pullback
makes entry `(0, 0)` of the covariance gradient `-∞` for `-2^800`. At these inputs the tape's
gradients equal the correctly rounded exact gradients, which `checkScales` in
`TorchLeanTest/Models/GMM.lean` tests entry by entry.

The scores are vector-valued, and the tape's VJP at an upstream `g` sums `g_k` times the gradient
of score `k`. The gradient of the log-likelihood, the `logsumexp` of the scores, with respect to
the scores is the vector of responsibilities, so the VJP at the responsibilities is the gradient of
the log-likelihood.
-/

namespace GMM
section Programs
open Ops
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The `n` entries of a vector, each by an `.indexAt`. -/
def vectorEntries {n : Nat} (v : Ref (m := m) (α := α) [n]) :
    m (Array (Ref (m := m) (α := α) .scalar)) :=
  (List.finRange n).toArray.mapM fun i =>
    Ops.apply (m := m) (α := α) (.indexAt (s := [n]) ⟨0, Shape.AxisInBounds.proof⟩ i) (v, ())

/-- The `rows` rows of `cols` entries of a matrix, each entry by two `.indexAt`. -/
def matrixEntries {rows cols : Nat} (a : Ref (m := m) (α := α) [rows, cols]) :
    m (Array (Array (Ref (m := m) (α := α) .scalar))) :=
  (List.finRange rows).toArray.mapM fun i => do
    vectorEntries (m := m) (α := α) (← Ops.apply (m := m) (α := α)
      (.indexAt (s := [rows, cols]) ⟨0, Shape.AxisInBounds.proof⟩ i) (a, ()))

/-- The log score of one component at `input`,

$$
\log w-\frac12\left((x-\mu)^\mathsf{T}\Sigma^{-1}(x-\mu)+\log\det\Sigma+d\log(2\pi)\right),
$$

computed as `(log w - vᵀ u / 2) - (d / 2 · log 2π + (Σ_k log U_kk) / 2)` with `v = x - μ`, the
pivots `U_kk` from `Factorization.eliminate` on `Σ` with the column `v`, `u = Σ⁻¹ v` from
`Factorization.backSubstitute`, both on the tape (`entryOps`), and
each sum taken from zero, left to right. -/
def componentScore {d : Nat} (weight : Ref (m := m) (α := α) .scalar)
    (mean : Ref (m := m) (α := α) [d]) (covariance : Ref (m := m) (α := α) [d, d])
    (input : Ref (m := m) (α := α) [d]) : m (Ref (m := m) (α := α) .scalar) := do
  let centered ← vectorEntries (m := m) (α := α)
    (← Ops.apply (m := m) (α := α) .sub (input, mean, ()))
  let entries ← matrixEntries (m := m) (α := α) covariance
  let zero ← Ops.const (m := m) (α := α) (Tensor.scalar 0)
  let reduced ← Factorization.eliminate (entryOps (m := m) (α := α)) d zero
    ((entries.zip centered).map fun (row, value) => row.push value)
  let solution ← Factorization.backSubstitute (entryOps (m := m) (α := α)) d zero reduced
  let quadratic ← (List.range d).foldlM (init := zero) fun total i => do
    let term ← Ops.apply (m := m) (α := α) .mul (centered.getD i zero, solution.getD i zero, ())
    Ops.apply (m := m) (α := α) .add (total, term, ())
  let logDeterminant ← (List.range d).foldlM (init := zero) fun total k => do
    let logPivot ← Ops.apply (m := m) (α := α) .log ((reduced.getD k #[]).getD k zero, ())
    Ops.apply (m := m) (α := α) .add (total, logPivot, ())
  let half := Ops.dataConst (m := m) (α := α) (Tensor.scalar ((1 : α) / 2))
  let logWeight ← Ops.apply (m := m) (α := α) .log (weight, ())
  let halfQuadratic ← Ops.apply (m := m) (α := α) .scale (quadratic, .data half, ())
  let halfLogDeterminant ← Ops.apply (m := m) (α := α) .scale (logDeterminant, .data half, ())
  let constant ← Ops.const (m := m) (α := α)
    (Tensor.scalar ((d : α) / 2 * MathFunctions.log (2 * MathFunctions.pi)))
  let normalization ← Ops.apply (m := m) (α := α) .add (constant, halfLogDeterminant, ())
  Ops.apply (m := m) (α := α) .sub
    (← Ops.apply (m := m) (α := α) .sub (logWeight, halfQuadratic, ()), normalization, ())

/-- The log scores of the components at `input`, one `componentScore` per component on the
entries of the parameters at that component, stacked by `nn.Layer.scanRows`. -/
def scores {nComponents nFeatures : Nat} (weights : Ref (m := m) (α := α) [nComponents])
    (means : Ref (m := m) (α := α) [nComponents, nFeatures])
    (covariances : Ref (m := m) (α := α) [nComponents, nFeatures, nFeatures])
    (input : Ref (m := m) (α := α) [nFeatures]) : m (Ref (m := m) (α := α) [nComponents]) :=
  Prod.fst <$> nn.Layer.scanRows (m := m) (α := α) () fun k (state : Unit) => do
    let weight ← Ops.apply (m := m) (α := α)
      (.indexAt (s := [nComponents]) ⟨0, Shape.AxisInBounds.proof⟩ k) (weights, ())
    let mean ← Ops.apply (m := m) (α := α)
      (.indexAt (s := [nComponents, nFeatures]) ⟨0, Shape.AxisInBounds.proof⟩ k) (means, ())
    let covariance ← Ops.apply (m := m) (α := α)
      (.indexAt (s := [nComponents, nFeatures, nFeatures]) ⟨0, Shape.AxisInBounds.proof⟩ k)
      (covariances, ())
    pure (state, ← componentScore (m := m) (α := α) weight mean covariance input)

end Programs

/-- The shapes of the parameters `[weights, means, covariances]` of `scoresProgram`. -/
abbrev parameterShapes (nComponents nFeatures : Nat) : List Shape :=
  [[nComponents], [nComponents, nFeatures], [nComponents, nFeatures, nFeatures]]

/-- `scores` as a program over the weights, the means and the covariances followed by the input,
the argument order of `autograd.Program.grad`. -/
def scoresProgram (nComponents nFeatures : Nat) :
    ∀ {β : Type}, [Storage β] → [Context β] →
      Program β (parameterShapes nComponents nFeatures ++ [[nFeatures]]) [nComponents] :=
  fun {β} _ _ {m} _ _ => fun weights means covariances input =>
    scores (α := β) (m := m) weights means covariances input

end GMM

/-- Per-component log scores for a single input, `GMM.scores` in the pure interpreter.

Given $x \in \mathbb{R}^d$, each component contributes

$$
\log \pi_k-\frac12\left(
  (x-\mu_k)^\mathsf{T}\Sigma_k^{-1}(x-\mu_k)
  +\log\det\Sigma_k+d\log(2\pi)
\right).
$$

The result is `none` when the parameters fail `GMM.isValid`, which also makes positive every
pivot whose logarithm the score takes. The scores are the logits of the responsibilities, and
`responsibilities` takes their softmax to get the posterior $P(z=k\mid x)$.

PyTorch analogy: the vector that `MixtureSameFamily.log_prob` passes to its final `logsumexp`
(component log-probabilities plus log mixing weights).
-/
def GMM.forward {nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (input : Tensor α [nFeatures]) :
  Option (Tensor α [nComponents]) :=
  if isValid m then
    some (Id.run (scores (m := Id) (α := α) m.weights m.means m.covariances input))
  else
    none

/-- E-step responsibilities for a single input.

Mathematically:

$$
\gamma_k
  = P(z=k\mid x)
  = \operatorname{softmax}_k\!\left(
      \log \pi_k+\log\mathcal{N}(x\mid\mu_k,\Sigma_k)
    \right).
$$

PyTorch analogy: `torch.softmax(component_log_probs, dim=-1)` where the logits are the
per-component log-probabilities.
-/
def GMM.responsibilities {nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (input : Tensor α [nFeatures]) :
  Option (Tensor α [nComponents]) := do
  let componentLogProbs ← forward m input
  pure (Tensor.softmax (α := α) componentLogProbs ⟨0, Nat.one_pos⟩)

/-- Deterministic default parameters: uniform weights `1 / nComponents`, zero means and identity
covariances.

Every component starts the same, and an EM step keeps identical components identical, so training
from these parameters needs distinct initial means to separate clusters.
-/
def GMM.init {nComponents nFeatures : Nat} :
  GMM α nComponents nFeatures :=
  let weights : Tensor α [nComponents] := Tensor.full [nComponents] (Algebraic.divNat 1 nComponents)
  let means : Tensor α [nComponents, nFeatures] := Tensor.zeros [nComponents, nFeatures]
  let covariances : Tensor α [nComponents, nFeatures, nFeatures] :=
    Tensor.stackLeading (fun _ => Tensor.eye nFeatures)
  {
    weights := weights,
    means := means,
    covariances := covariances
  }

/--
Mixture log-likelihood $\log p(x)$, the `Tensor.logsumexp` of the `GMM.forward` scores.

Mathematically,
$$
\log p(x)=\log\!\left(
  \sum_k \exp\!\left(\log p(x\mid z_k)+\log\pi_k\right)
\right).
$$

This is the log of a normalized mixture density when the stored weights sum to one.
The default domain check allows `Algebraic.defaultEpsilon` error in that sum. Accepted weights
are used directly without renormalization. The sum is `Tensor.logsumexp` over the components. A
mixture without components fails `isValid`, so the result is `none`.
-/
def GMM.logLikelihood {nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (input : Tensor α [nFeatures]) :
  Option α := do
  let componentLogProbs ← forward m input
  pure (Tensor.item (castShape
    (Tensor.logsumexp componentLogProbs [⟨0, Nat.zero_lt_one⟩] false)
    (Shape.reduce_singleton _ _)))

/-!
## Classical training: EM for Gaussian mixtures

GMMs are usually trained with the Expectation–Maximization (EM) algorithm:

- **E-step**: compute responsibilities $r_{ik}=P(z=k\mid x_i)$ for each sample/component.
- **M-step**: update $\pi$, $\mu$, and $\Sigma$ from the weighted sufficient statistics.

`GMM.batchResponsibilities` applies `GMM.responsibilities` to every sample, and `GMM.emStep`
builds one deterministic EM update on those responsibilities.

Bishop's Section 9.2.2 has the EM updates for Gaussian mixtures, and `GMM.emStep` is our
hand-written version of them. The M-step computes the counts $N_k$, the weights $N_k/N$ and the
means, then centers the covariances on those updated means, as scikit-learn's `GaussianMixture`
does. On `Float` the jitter is `1e-6`, which is also scikit-learn's default `reg_covar`, so a
weighted variance of 4 comes out as 4.000001. scikit-learn adds ten times the machine epsilon to
every $N_k$ and so re-estimates every component, even one with no responsibility at all.

Numerical notes:
- When a component's total responsibility does not compare strictly positive, its mean, covariance
  and raw weight are kept. All raw weights then pass through the common normalization step, which
  falls back to uniform weights if their total does not compare positive. There is no near-zero
  cutoff.
- For a positive total, the covariance update adds diagonal jitter
  $\mathtt{Algebraic.defaultEpsilon}\,I$. Under rounding the updated covariance can fail
  `isPositiveDefinite` despite the jitter, and the next EM step then returns `none`.
- The means and covariances weight sample `i` by $w_{ik} = r_{ik}/N_k$, so the common factor
  $N_k$ never reaches a product. A weight is at most one, so a weighted deviation is at most the
  deviation in magnitude. A mean is $x_r + \sum_i (w_{ik} x_i - w_{ik} x_r)$, with $x_r$ the first
  sample of the largest responsibility $r_{ik}$, rather than $\sum_i w_{ik} x_i$, so that equal
  samples give their value exactly: in binary64, six samples $2^{600}$ of one component sum
  $\tfrac16 \cdot 2^{600}$ six times to $2^{600} - 2^{547}$, whose deviations from the samples make
  the covariance overflow and the step return `none`. Each component takes its own reference, since
  a sample of another component can cancel against the mean: in binary64, at the means $2^{60}$ and
  $1$, unit variances and the rows $2^{60}$ and $1$, each row has responsibility $1$ for its own
  component and $0$ for the other, and the first row as the reference of the second component gives
  $2^{60} + (1 - 2^{60})$, which rounds to $0$ instead of $1$. A term is the difference of two
  weighted values rather than $w_{ik}(x_i - x_r)$, since that deviation overflows where two samples
  differ by more than the largest finite value.
  Each covariance term multiplies the weight by the deviation of larger magnitude first and by the
  other deviation last. An off-diagonal term is then at most the larger of the two diagonal terms
  of its features. A weight times a deviation underflows only where the weight or the whole term
  lies below the least normal number, and a weight loses precision only where it lies below that
  number. In binary64 the rows `±2^511` of one feature give the variance `2^1022`. A step whose
  updated means or covariances have an infinite or NaN entry returns `none`.
-/

/--
Batched responsibilities: apply `responsibilities` to each sample.

Invalid model parameters return `none`, including for an empty dataset.
-/
def GMM.batchResponsibilities {nSamples nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (data : Tensor α [nSamples, nFeatures]) :
  Option (Tensor α [nSamples, nComponents]) :=
  if isValid m then
    Tensor.stackLeadingM fun i => responsibilities (α := α) (nComponents := nComponents)
      (nFeatures := nFeatures) m (Tensor.unstack data i)
  else
    none

/--
One EM step for a batched dataset.

An empty dataset returns a valid model unchanged, and invalid parameters give `none`, as does an
updated mean or covariance with an infinite or NaN entry.
-/
def GMM.emStep {nSamples nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (data : Tensor α [nSamples, nFeatures]) :
  Option (GMM α nComponents nFeatures) :=
  if _hN : nSamples = 0 then
    if isValid m then some m else none
  else do
    let resp ← batchResponsibilities (α := α) (nSamples := nSamples)
      (nComponents := nComponents) (nFeatures := nFeatures) m data

    -- N_k = Σ_i r_{ik}
    let Nk : Tensor α [nComponents] :=
      Tensor.ofFn (fun k =>
        (List.finRange nSamples).foldl (fun acc i =>
          acc + get2 resp i k
        ) 0)

    -- π_k = N_k / N
    let weights : Tensor α [nComponents] :=
      let wRaw : Tensor α [nComponents] :=
        Tensor.stackLeading (fun k =>
          let nk := Nk.getScalar k
          let w := m.weights.getScalar k
          if nk > 0 then Tensor.scalar (Algebraic.divNat nk nSamples) else Tensor.scalar w)
      -- Use the same compensated total as validation. A long rounded sum here would
      -- rescale every weight by an inaccurate denominator and invalidate the next EM step.
      let s := mixtureWeightTotal wRaw
      if s > 0 then Tensor.scale wRaw (1 / s)
      else Tensor.full [nComponents] (Algebraic.divNat 1 nComponents)

    -- w_{ik} = r_{ik} / N_k, at most one in magnitude
    let share (i : Fin nSamples) (k : Fin nComponents) : α := get2 resp i k / Nk.getScalar k

    -- μ_k = x_r + Σ_i (w_{ik} x_i - w_{ik} x_r), with x_r the first sample of the largest
    -- responsibility for component k, so that equal samples give their value exactly.
    let means : Tensor α [nComponents, nFeatures] :=
      Tensor.stackLeading (fun k =>
        if Nk.getScalar k > 0 then
          let nearest := Tensor.unstack data <|
            (List.finRange nSamples).foldl (fun best i =>
              if get2 resp i k > get2 resp best k then i else best) ⟨0, Nat.pos_of_ne_zero _hN⟩
          Tensor.stackLeading (fun f =>
            let reference := Tensor.getScalar nearest f
            Tensor.scalar (reference +
              (List.finRange nSamples).foldl (fun acc i =>
                acc + (share i k * Tensor.getScalar (Tensor.unstack data i) f -
                  share i k * reference)) 0))
        else
          Tensor.unstack m.means k)

    -- Σ_k = Σ_i w_{ik} (x_i-μ_k)(x_i-μ_k)ᵀ + εI. Each term multiplies the weight by the deviation
    -- of larger magnitude first.
    let covariances : Tensor α [nComponents, nFeatures, nFeatures] :=
      Tensor.stackLeading (fun k =>
        let μ := Tensor.unstack means k
        if Nk.getScalar k > 0 then
          let deviation (i : Fin nSamples) (f : Fin nFeatures) : α :=
            Tensor.getScalar (Tensor.unstack data i) f - Tensor.getScalar μ f
          let base :=
            Tensor.ofCoordFn (s := [nFeatures, nFeatures]) fun (row, column, _) =>
              -- Both entries of a symmetric pair use the same ordered product and reduction.
              -- Computing the two triangles separately can round them differently, causing the
              -- covariance-domain check to reject the next EM step.
              let (a, b) := if row.val ≤ column.val then (row, column) else (column, row)
              (List.finRange nSamples).foldl (fun acc i =>
                let da := deviation i a
                let db := deviation i b
                if MathFunctions.abs db > MathFunctions.abs da then acc + share i k * db * da
                else acc + share i k * da * db) 0
          let jitter := Tensor.scale (Tensor.eye nFeatures) Algebraic.defaultEpsilon
          base + jitter
        else
          Tensor.unstack m.covariances k)

    let finite {s : Shape} (t : Tensor α s) : Bool :=
      t.foldl (fun ok x => ok && !Algebraic.isNaN x && !Algebraic.isInf x) true
    if finite means && finite covariances then
      pure { weights := weights, means := means, covariances := covariances }
    else
      none

/--
Sum of negative `logLikelihood` scores over the dataset.

A valid model scores zero on an empty dataset, and invalid parameters give `none`.
-/
def GMM.batchNegLogLikelihood {nSamples nComponents nFeatures : Nat}
  (m : GMM α nComponents nFeatures)
  (data : Tensor α [nSamples, nFeatures]) : Option α :=
  if isValid m then
    (List.finRange nSamples).foldlM (init := 0) (fun acc i => do
      let xi := Tensor.unstack data i
      let ll ← logLikelihood (α := α) (nComponents := nComponents)
        (nFeatures := nFeatures) m xi
      pure (acc - ll))
  else
    none

/--
Runs `epochs` deterministic EM steps from `m`.

Zero epochs return a valid model unchanged, and invalid initial parameters give `none`.
-/
def GMM.emTrain {nSamples nComponents nFeatures : Nat}
  (epochs : Nat)
  (m : GMM α nComponents nFeatures)
  (data : Tensor α [nSamples, nFeatures]) :
  Option (GMM α nComponents nFeatures) :=
  if isValid m then
    (List.finRange epochs).foldlM (init := m) (fun cur _ =>
      emStep (α := α) cur data)
  else
    none

end TorchLean

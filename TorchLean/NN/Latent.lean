/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional.Distance
public import TorchLean.NN.Loss
public import TorchLean.Tensor.ArgMax

/-!
# Latent-variable generative helpers

Shared spec-layer vocabulary for latent generative models:

- continuous latent variables, as used in variational autoencoders (VAEs), and
- discrete codebook latents, as used in vector-quantized VAEs (VQ-VAEs).

The definitions are model-agnostic, so a VAE, VQ-VAE, latent diffusion model or
normalizing-flow model can use these primitives with any backbone.

Both Gaussian helpers are written by hand from Kingma and Welling (2014), once, over any
interpreter: under the pure interpreter (`m := Id`) they are the spec, and on the tape they are
differentiated for training.
`VAE.reparameterize` is the `z = μ + σ ⊙ ε` of their eq. (10), with `σ = exp(½ log σ²)` because the
encoder outputs a log-variance, as their Gaussian MLP does (Appendix C.2). `VAE.klToStandard` is
the closed form of their Appendix B with the sign flipped, computed without the cancellation of
`exp v - 1` near `v = 0`. The paper sums it over the `J` latent coordinates, and the default
reduction divides by `J`, so a 20-coordinate latent gets a twentieth of the paper's KL. Over `ℝ`,
`TorchLean.VAE.klToStandard_eq_sum` proves that the stabilized form is that closed form.

`Codebook.nearest` assigns a latent vector the code of eq. (1) of van den Oord et al. (2017) by
`Tensor.argmin` over the squared distances, the first of tied codes as in `torch.argmin`, and
`Codebook.assign` assigns every latent vector of a batch. The distances are those of
`nn.functional.squaredDistances`, which `nn.kmeans` runs, and k-means (`KMeans.lloydStep`,
`KMeans.inertia`, `KMeans.plusPlus`) assigns its points with the same codebook functions.

References:
- Diederik P. Kingma and Max Welling (2014), "Auto-Encoding Variational Bayes", ICLR 2014,
  arXiv:1312.6114, eq. (10) and Appendices B and C.2.
- Danilo Jimenez Rezende, Shakir Mohamed, and Daan Wierstra (2014), "Stochastic Backpropagation
  and Approximate Inference in Deep Generative Models", ICML 2014, arXiv:1401.4082.
- Aaron van den Oord, Oriol Vinyals, and Koray Kavukcuoglu (2017), "Neural Discrete
  Representation Learning" (VQ-VAE), NIPS 2017, arXiv:1711.00937.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/--
Diagonal-Gaussian reparameterization in any interpreter:

$$
z=\mu+\exp\!\left(\tfrac12\log\sigma^2\right)\odot\varepsilon,
$$

as `scale`, `exp`, `mul` and `add`, so on the tape the gradient reaches the mean and the
log-variance through the sample (Kingma and Welling, Section 2.4). The noise $\varepsilon$ is an
argument, so in the pure interpreter (`m := Id`) the sample is a deterministic function of the
three tensors, and runtime examples can supply fixed or random noise.
-/
def VAE.reparameterize {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {latent : Shape}
    (mu logvar eps : Ops.Ref (m := m) (α := α) latent) : m (Ops.Ref (m := m) (α := α) latent) := do
  let halfLogvar ← Ops.apply (m := m) (α := α) .scale
    (logvar, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (1 / 2 : α))), ())
  let standardDeviation ← Ops.apply (m := m) (α := α) .exp (halfLogvar, ())
  let noise ← Ops.apply (m := m) (α := α) .mul (standardDeviation, eps, ())
  Ops.apply (m := m) (α := α) .add (mu, noise, ())

/--
The KL term of a diagonal Gaussian posterior against a standard normal prior, in any interpreter.

For each latent coordinate:

$$
D_{\mathrm{KL}}\!\left(\mathcal{N}(\mu,\sigma^2)\,\middle\|\,\mathcal{N}(0,1)\right)
=\tfrac12\left(\mu^2+\exp v-1-v\right),\qquad v=\log\sigma^2,
$$

reduced over the latent shape by `reduction`: the mean by default, TorchLean's convention, or the
sum, the paper's. The value is the reduction of the terms `μ² + exp v - 1 - v`, halved, where that
is finite, and otherwise the reduction of the terms with each part halved before it is formed. The
first keeps terms below the least normal number: at `μ = [2^-537, 2^-537]`, zero log-variances and
the sum it is `2^-1074` in binary64, where each `(μ/2) μ` rounds to zero. The second overflows
only where a halved part is too large to represent: at `μ = 2^512` the mean part is
`(μ/2) μ = 2^1023` although `μ²` overflows, and at `v = 710` the variance part is about `1.12e308`
although `exp v` overflows. With `c` the clamp of `v` to `[-1, 1]`, `h = c/2`, the excesses
`v₊ = max v 1 - 1` and `v₋ = min v (-1) + 1`, `k₊ = exp 1 / 2` and `k₋ = exp (-1) / 2`, the halved
variance part is

$$
\left(\sinh h\cosh h - h\right) + \sinh^2 h + k_+\left(e^{v_+} - 1\right) +
  k_-\left(e^{v_-} - 1\right) - \tfrac{v_+ + v_-}{2},
$$

which equals `(exp v - 1 - v)/2`: the first two terms are `(exp c - 1 - c)/2`, and the others are
exact zeros for `-1 ≤ v ≤ 1`, add `(exp v - e)/2 - (v - 1)/2` above it and
`(exp v - exp (-1))/2 - (v + 1)/2` below it. No theorem bounds the rounding error; by hand analysis
it is a few units of roundoff of the result and of `v`, except that for `|v| > 2` the rounding of
`v ∓ 1` can move the argument of the exponential by half a unit of roundoff of `v`. The term
`sinh² h` keeps the quadratic part where `exp v` rounds to one: at `v = 2^-30` the variance part is
`2^-62` to 31 bits in binary64, where `exp v - 1 - v` gives `0`. `Op.expm1` would keep it too, but
the CUDA tape has no entry for it.

The tangent and the cotangent are those of the second reduction, which `Op.straightThrough` passes
on, so the choice of the value does not split them at the ties of `nn.functional.whereFinite`. The
first derivative in `v` is `(exp v - 1)/2` at every `v`: at `v = ±1`, where the clamps have their
kinks, the tie rule of `maximum` and `minimum` sends half of the cotangent to each side, and the
two sides have that derivative. Away from `v = ±1` the second derivative is `exp v / 2`. For
`-1 < v < 1` each intermediate tangent of the variance part is at most `|v'|`; elsewhere it is at
most `|v'|` plus the tangent `|(exp v - 1) v'| / 2` of the result. So at `v = 3/4` and
`v' = 7 · 2^1021` the tangent is about `8.79e307`, where `cosh v · v'` and `exp v · v' / 2`
overflow. In reverse mode each intermediate cotangent is at most the larger of `3 |g|` and
`|g| exp v / 2`, for the cotangent `g` of the term. A tangent or a gradient overflows where such an
intermediate does, which can be where it is finite: at `μ = 0`, `v = 17/16` and
`v' = g = 3 · 2^1022` both are `∞`, where `(exp v - 1) g / 2` is about `1.277e308`. Forming the
coefficient `(exp v - 1)/2` before it meets `g` avoids that: a linearization with that coefficient
detached does, but a second derivative through the term, as `autograd.hessian` takes, is then
zero. Every input takes the same operations, and a NaN passes through. The clamp bounds `±1` are
fills of one scalar (`nn.functional.full`), so a backend receives no latent-shaped constant. Over
`ℝ`, `VAE.klToStandard_eq_sum` gives the closed form.
-/
def VAE.klToStandard {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {latent : Shape}
    (mu logvar : Ops.Ref (m := m) (α := α) latent) (reduction : Loss.Reduction := .mean) :
    m (Ops.Ref (m := m) (α := α) .scalar) := do
  let scaleBy {s : Shape} (value : α) (x : Ops.Ref (m := m) (α := α) s) :=
    Ops.apply (m := m) (α := α) .scale
      (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar value)), ())
  -- One scalar each, broadcast to the latent shape: no tensor of that shape comes from the host.
  let one ← nn.functional.full (m := m) (α := α) latent 1
  let minusOne ← nn.functional.full (m := m) (α := α) latent (-1)
  let near ← Ops.apply (m := m) (α := α) .minimum
    ((← Ops.apply (m := m) (α := α) .maximum (logvar, minusOne, ())), one, ())
  let halfNear ← scaleBy (1 / 2) near
  let sinhHalf ← Ops.apply (m := m) (α := α) .sinh (halfNear, ())
  let odd ← Ops.apply (m := m) (α := α) .sub
    ((← Ops.apply (m := m) (α := α) .mul
      (sinhHalf, (← Ops.apply (m := m) (α := α) .cosh (halfNear, ())), ())), halfNear, ())
  let growthNear ← Ops.apply (m := m) (α := α) .add
    (odd, (← Ops.apply (m := m) (α := α) .mul (sinhHalf, sinhHalf, ())), ())
  let above ← Ops.apply (m := m) (α := α) .sub
    ((← Ops.apply (m := m) (α := α) .maximum (logvar, one, ())), one, ())
  let below ← Ops.apply (m := m) (α := α) .add
    ((← Ops.apply (m := m) (α := α) .minimum (logvar, minusOne, ())), one, ())
  let growthPast (rate : α) (excess : Ops.Ref (m := m) (α := α) latent) := do
    scaleBy rate (← Ops.apply (m := m) (α := α) .sub
      ((← Ops.apply (m := m) (α := α) .exp (excess, ())), one, ()))
  let growthExcess ← Ops.apply (m := m) (α := α) .add
    ((← growthPast (MathFunctions.exp 1 / 2) above),
      (← growthPast (MathFunctions.exp (-1) / 2) below), ())
  let varianceTerm ← Ops.apply (m := m) (α := α) .sub
    ((← Ops.apply (m := m) (α := α) .add (growthNear, growthExcess, ())),
      (← scaleBy (1 / 2) (← Ops.apply (m := m) (α := α) .add (above, below, ()))), ())
  let meanTerm ← Ops.apply (m := m) (α := α) .mul ((← scaleBy (1 / 2) mu), mu, ())
  let halved ← Loss.reduce (m := m) (α := α)
    (← Ops.apply (m := m) (α := α) .add (meanTerm, varianceTerm, ())) reduction
  let whole ← Loss.reduce (m := m) (α := α)
    (← Ops.apply (m := m) (α := α) .add
      ((← Ops.apply (m := m) (α := α) .mul (mu, mu, ())), (← scaleBy 2 varianceTerm), ()))
    reduction
  Ops.apply (m := m) (α := α) .straightThrough
    (halved, (← nn.functional.whereFinite (m := m) (α := α) (← scaleBy (1 / 2) whole) halved), ())

/-- A finite codebook for vector-quantized latent models. -/
structure Codebook (α : Type) (numCodes : Nat) (latent : Shape) [Storage α] where
  /-- Embedding vector for each code index. -/
  embedding : Fin numCodes → Tensor α latent

/--
The embeddings of the codes `codes`, one at each position of `batch`: entry `(p, q)` is
coordinate `q` of the embedding of `codes p`.

VQ-VAE usually chooses the codes by nearest-neighbor lookup during execution, as `assign` does.
Taking them as an argument lets proofs and verifiers reason about a fixed code assignment without
an argmin or tie-breaking policy.
-/
def Codebook.lookup {numCodes : Nat} {batch latent : Shape} (book : Codebook α numCodes latent)
    (codes : Tensor (Fin numCodes) batch) : Tensor α (batch ++ latent) :=
  Tensor.ofCoordFn fun c =>
    let (position, coordinate) := Shape.Coord.appendEquiv batch latent c
    book.embedding (codes position) coordinate

/-- The codebook whose embedding `i` is row `i` of `table`, the layout `nn.functional.embedding`
reads. -/
def Codebook.ofTable {numCodes : Nat} {latent : Shape} (table : Tensor α (numCodes :: latent)) :
    Codebook α numCodes latent :=
  ⟨Tensor.unstack table⟩

/-- The squared Euclidean distance from `z` to each embedding: entry `i` is the sum over the latent
coordinates of `(z - e_i)²`, the pure run of `nn.functional.squaredDistances` on the stacked
embeddings. -/
def Codebook.distances {numCodes : Nat} {latent : Shape} (book : Codebook α numCodes latent)
    (z : Tensor α latent) : Tensor α [numCodes] :=
  nn.functional.squaredDistances (m := Id) (Tensor.stackLeading book.embedding) z

/-- Over `ℝ`, entry `i` of `distances` is `Σⱼ (zⱼ - (e_i)ⱼ)²`. -/
theorem Codebook.getScalar_distances {numCodes d : Nat} (book : Codebook ℝ numCodes [d])
    (z : Tensor ℝ [d]) (i : Fin numCodes) :
    (book.distances z).getScalar i =
      ∑ j, (z.getScalar j - (book.embedding i).getScalar j) ^ 2 := by
  rw [distances, nn.functional.squaredDistances_real, Tensor.unstack_stackLeading]

/--
The nearest code to `z`: the first index of a smallest entry of `distances`.

This is the `argmin_j ‖z_e(x) − e_j‖₂` of eq. (1) in van den Oord et al. (2017), taken over the
squared distances, which have the same minimizers and need no square root. `Tensor.argmin` keeps
the first of tied entries, as `torch.argmin` does, and returns the first NaN distance. Over `ℝ`,
`VQVAE.isNearestCode_nearest` proves that the index is a nearest code.
-/
def Codebook.nearest {numCodes : Nat} {latent : Shape} (book : Codebook α numCodes latent)
    (z : Tensor α latent) (h : 0 < numCodes) : Fin numCodes :=
  (Tensor.argmin (book.distances z) ⟨0, Nat.one_pos⟩ false h).item

/-- The squared distance from `z` to its nearest code, a NaN if any distance is one. -/
def Codebook.nearestDistance {numCodes : Nat} {latent : Shape} (book : Codebook α numCodes latent)
    (z : Tensor α latent) (h : 0 < numCodes) : α :=
  (book.distances z).getScalar (book.nearest z h)

/-- The nearest code of each latent vector of `z`, over its leading axes `batch`: the code tensor
`nn.functional.embedding` reads back to the selected embeddings. -/
def Codebook.assign {numCodes : Nat} {batch latent : Shape} (book : Codebook α numCodes latent)
    (z : Tensor α (batch ++ latent)) (h : 0 < numCodes) : Tensor (Fin numCodes) batch :=
  Tensor.ofCoordFn fun position =>
    book.nearest (Tensor.ofCoordFn fun coordinate =>
      z ((Shape.Coord.appendEquiv batch latent).symm (position, coordinate))) h

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Latent
public import TorchLean.Tensor.Layers.Loss

/-!
# Variational autoencoder (VAE) spec

The spec VAE is a small interface that fixes no backbone. An encoder maps an observation `x` to
diagonal-Gaussian parameters `(μ, logσ²)`, a decoder maps a latent sample `z` back to observation
space, and the loss adds `β` times the diagonal-Gaussian KL term to the reconstruction MSE.

The design follows the VAE of Kingma and Welling (2014). The reparameterization noise is an
argument, which keeps the definitions deterministic like the rest of TorchLean's spec layer.

The scale of `loss` is our choice. Their estimator, eq. (10), sums the KL over the `J` latent
coordinates, and for a unit-variance Gaussian decoder its reconstruction term is `−½ ‖x − x̂‖²`
plus a constant, with `x̂` the decoder output. We average both terms over their coordinates, so
with `D` observation coordinates `loss` is `2 / D` times their negative bound, up to that
constant, when `β = 2J / D`. For `D = 784` and `J = 20` that's `β ≈ 0.051`, and `β = 1` weighs
the KL against reconstruction about 20 times more heavily than eq. (10) does.

References:
- Diederik P. Kingma and Max Welling (2014), "Auto-Encoding Variational Bayes", ICLR 2014,
  arXiv:1312.6114, eq. (10).
- Danilo Jimenez Rezende, Shakir Mohamed, and Daan Wierstra (2014), "Stochastic Backpropagation
  and Approximate Inference in Deep Generative Models", ICML 2014, arXiv:1401.4082.

## Implementation status

The objective is written once, over any interpreter: `objective` takes the encoder and the decoder
as maps of references, the noise, `β` and the reduction. `loss` runs it in the pure interpreter on
the maps of a `VAE` record, and `loss_def` gives its decomposition into `reconstructionLoss` and
`klLoss`. `TorchLean/NN/Models/VAE/Autograd.lean` puts the model on the tape:
`VAE.Autograd.Networks` holds an encoder trunk, the two posterior heads and a decoder as
sequential models, `Networks.toVAE` reads them as a `VAE` record, and `Networks.lossProgram` runs
`objective` over their states, an observation and the noise, which `lossProgram_eq` proves equal
to `loss` of `toVAE` at every scalar type. Over `ℝ`,
`TorchLean/NN/Models/VAE/Elbo.lean` proves that the KL term `klToStandard` of `klLoss` is the
coordinate sum of the closed form divided by twice the reduction's count, nonnegative and zero
exactly at zero mean and log-variance, and that `loss` equals `reconstructionLoss` when `beta` or
`klLoss` is zero and is monotone in `beta`. Its reparameterization law is about real numbers:
`mu + sigma * eps` has law `gaussianReal` with mean `mu` and variance `sigma ^ 2` when `eps` has
law `gaussianReal 0 1`. No theorem states the law of `reparameterize`.
-/

@[expose] public section

namespace TorchLean.VAE

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]
variable {obs latent : Shape}

/-- Diagonal-Gaussian encoder `q_φ(z|x)`, returning `(μ, logσ²)`. -/
structure GaussianEncoder (α : Type) (obs latent : Shape) [Storage α] where
  /-- Posterior mean. -/
  mean : Tensor α obs → Tensor α latent
  /-- Posterior log-variance. -/
  logvar : Tensor α obs → Tensor α latent

end TorchLean.VAE

namespace TorchLean
open TorchLean.VAE
variable {α : Type} [Storage α] [Context α]
variable {obs latent : Shape}

/-- A VAE is an encoder plus a decoder. -/
structure VAE (α : Type) (obs latent : Shape) [Storage α] where
  /-- Approximate posterior network. -/
  encoder : GaussianEncoder α obs latent
  /-- Decoder/generator `p_θ(x|z)` represented by its reconstruction mean: it decodes a latent
  sample into observation space. -/
  decoder : Tensor α latent → Tensor α obs

end TorchLean

namespace TorchLean.VAE
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α]
variable {obs latent : Shape}

/-- The β-VAE objective in any interpreter: the `reduction` of the squared error of `decode` at
the reparameterized sample `reparameterize mu logvar eps` against the observation `x`, plus
`klToStandard mu logvar reduction` scaled by `beta`, where `encode x` returns `(mu, logvar)`. The
encoder and the decoder are maps of references, so the spec runs them in the pure interpreter
(`loss`) and a trainer on the tape over the states of its networks
(`VAE.Autograd.Networks.lossProgram`). The noise `eps` is an argument, and on the tape the gradient
reaches the mean, the log-variance and the noise through the sample. The weight `beta` is frozen
data, which no interpreter differentiates. -/
def objective {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (encode : Ops.Ref (m := m) (α := α) obs →
      m (Ops.Ref (m := m) (α := α) latent × Ops.Ref (m := m) (α := α) latent))
    (decode : Ops.Ref (m := m) (α := α) latent → m (Ops.Ref (m := m) (α := α) obs))
    (x : Ops.Ref (m := m) (α := α) obs) (eps : Ops.Ref (m := m) (α := α) latent) (beta : α)
    (reduction : Loss.Reduction := .mean) : m (Ops.Ref (m := m) (α := α) .scalar) := do
  let (mu, logvar) ← encode x
  let reconstruction ← decode (← reparameterize mu logvar eps)
  let reconstructionLoss ← Ops.apply (m := m) (α := α) (.mseLoss reduction)
    (reconstruction, x, ())
  let kl ← klToStandard mu logvar reduction
  let weighted ← Ops.apply (m := m) (α := α) .scale
    (kl, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar beta)), ())
  Ops.apply (m := m) (α := α) .add (reconstructionLoss, weighted, ())

/-- Encode once and return `(μ, logσ²)`. -/
def encode (model : VAE α obs latent) (x : Tensor α obs) :
    Tensor α latent × Tensor α latent :=
  (model.encoder.mean x, model.encoder.logvar x)

/-- Sample the latent by reparameterization, `z = μ + exp(logσ² / 2) ⊙ eps`, with caller-supplied
noise `eps`. -/
def sampleLatent (model : VAE α obs latent) (x : Tensor α obs)
    (eps : Tensor α latent) : Tensor α latent :=
  let (mu, logvar) := encode model x
  reparameterize (m := Id) mu logvar eps

/-- Full VAE forward pass: encode, reparameterize with the noise `eps`, then decode. -/
def forward (model : VAE α obs latent) (x : Tensor α obs)
    (eps : Tensor α latent) : Tensor α obs :=
  model.decoder (sampleLatent model x eps)

/-- Reconstruction term, the squared error in observation space reduced by `reduction`. -/
def reconstructionLoss
    (model : VAE α obs latent) (x : Tensor α obs)
    (eps : Tensor α latent) (reduction : Loss.Reduction := .mean) : α :=
  Tensor.mseLoss (shape := obs) (forward model x eps) x reduction

/-- KL term `KL(q_φ(z|x) || N(0,I))`, reduced over the latent shape by `reduction`. -/
def klLoss (model : VAE α obs latent) (x : Tensor α obs)
    (reduction : Loss.Reduction := .mean) : α :=
  let (mu, logvar) := encode model x
  Tensor.item (klToStandard (m := Id) mu logvar reduction)

/-- β-VAE objective: `objective` in the pure interpreter on the encoder and the decoder of
`model`. -/
def loss
    (model : VAE α obs latent) (beta : α) (x : Tensor α obs)
    (eps : Tensor α latent) (reduction : Loss.Reduction := .mean) : α :=
  Tensor.item (objective (m := Id) (α := α) (fun x => pure (encode model x))
    (fun z => pure (model.decoder z)) x eps beta reduction)

/-- The forward pass decodes the reparameterized encoder outputs. -/
@[simp] theorem forward_eq_decoder_reparameterize
    (model : VAE α obs latent) (x : Tensor α obs) (eps : Tensor α latent) :
    forward model x eps =
      model.decoder
        (reparameterize (m := Id) (model.encoder.mean x) (model.encoder.logvar x) eps) := by
  rfl

/-- The VAE objective is reconstruction plus the KL term weighted by `beta`, at every scalar
type. The weight is frozen data of the objective, so it enters without differentiation metadata,
as `Context.detach beta`, which is `beta` over `ℝ` (`Context.detach_real`). -/
@[simp] theorem loss_def
    (model : VAE α obs latent) (beta : α) (x : Tensor α obs) (eps : Tensor α latent)
    (reduction : Loss.Reduction) :
    loss model beta x eps reduction =
      reconstructionLoss model x eps reduction +
        klLoss model x reduction * Context.detach beta := by
  show Tensor.item (Tensor.scalar (α := α) _ +
    Tensor.scale _ (Tensor.item (Tensor.detach (Tensor.scalar beta)))) = _
  simp only [Tensor.item, Tensor.add_apply, Tensor.detach_apply, Tensor.scalar, Tensor.scale,
    Tensor.map_apply, Tensor.get_ofCoordFn]
  rfl

end TorchLean.VAE

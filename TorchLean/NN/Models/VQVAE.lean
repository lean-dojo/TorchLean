/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Latent
public import TorchLean.Tensor.Layers.Loss

/-!
# Vector-quantized VAE (VQ-VAE) spec

VQ-VAE replaces a continuous latent sample with a discrete codebook lookup. An encoder produces
continuous latent vectors `z_e(x)`, one at each position of a batch shape `batch`, the code of each
position selects a codebook vector, the selected vectors make `z_q`, a decoder reconstructs from
`z_q`, and the loss combines reconstruction, codebook and commitment terms.

The nearest-neighbor assignment is an argument, a tensor of `Fin numCodes` over `batch`, which
keeps the spec total and leaves the tie-breaking policy out of the mathematical layer. Runtime code
can compute the codes by any method, as `Codebook.assign` does, and pass them in.

We wrote `loss` by hand from eq. (3) of van den Oord et al. (2017). `codebookLoss` is their
`‖sg[z_e(x)] − e‖²` and `commitmentLoss` is `‖z_e(x) − sg[e]‖²`, with `detach` as `sg` in the
training program. Both are means over the coordinates of all the latent vectors where eq. (3) has
squared norms, so with 64 latent coordinates our codebook term is 1/64 of theirs. In place of
eq. (3)'s `log p(x|z_q(x))`, `reconstructionLoss` is the mean squared error of the decoder output
against `x`. They use `β = 0.25` in every experiment (Section 3.2), and `loss` takes `beta` from
the caller. Each position of `batch` has its own code, as each of their `N` latent vectors does, a
32 × 32 field for ImageNet in Section 4.2, and the empty `batch` quantizes the whole latent with one
code.

Reference:
- Aaron van den Oord, Oriol Vinyals, and Koray Kavukcuoglu (2017), "Neural Discrete
  Representation Learning", NIPS 2017, arXiv:1711.00937, eqs. (1) to (3), Sections 3.2 and 4.2.

The loss definitions give scalar values, and training also needs a rule for which parameters
receive each gradient. `straightThroughGradients` states the latent gradient estimator:
reconstruction passes through the encoder, codebook loss updates the selected embeddings, and
commitment loss updates the encoder, with the codes held fixed during the backward pass. The
estimator is a prescribed rule, separate from the classical derivative of a nearest-neighbor lookup.

`TorchLean.NN.Models.VQVAE.Autograd` implements these boundaries with the runtime's `detach`
operation and the straight-through operator `Op.straightThrough` at the decoder input, and its
`Networks` builds the objective from two sequential models and a codebook table, with
`Networks.toVQVAE` reading them as this record. `Codebook.assign` computes the codes. Over `ℝ`,
the theorems in `VQVAE` simplify the loss when `beta = 0` or both quantization terms vanish, and
prove it monotone in `beta` when the commitment term is nonnegative. They also give a nearest code
for every encoder output in a nonempty codebook of real coordinate vectors and prove that
`Codebook.nearest` returns one.
-/

@[expose] public section

namespace TorchLean
variable {α : Type} [Storage α] [Context α]
variable {obs batch latent : Shape} {numCodes : Nat}

/-- VQ-VAE model: an encoder to one latent vector of shape `latent` at each position of `batch`, a
codebook of such vectors, and a decoder. -/
structure VQVAE (α : Type) (obs batch latent : Shape) (numCodes : Nat) [Storage α] where
  /-- Continuous encoder producing the pre-quantized latent vectors `z_e(x)`. -/
  encoder : Tensor α obs → Tensor α (batch ++ latent)
  /-- Finite codebook. -/
  codebook : Codebook α numCodes latent
  /-- Decoder mapping the quantized latent vectors back to observation space. -/
  decoder : Tensor α (batch ++ latent) → Tensor α obs

open TorchLean.VQVAE

end TorchLean

namespace TorchLean.VQVAE
open TorchLean.Tensor
open Codebook
variable {α : Type} [Storage α] [Context α]
variable {obs batch latent : Shape} {numCodes : Nat}

/-- Pre-quantized latent `z_e(x)`. -/
def encode (model : VQVAE α obs batch latent numCodes) (x : Tensor α obs) :
    Tensor α (batch ++ latent) :=
  model.encoder x

/-- Quantized latent `z_q`: at each position of `batch`, the codebook embedding of its code. -/
def quantized (model : VQVAE α obs batch latent numCodes) (codes : Tensor (Fin numCodes) batch) :
    Tensor α (batch ++ latent) :=
  model.codebook.lookup codes

/-- VQ-VAE reconstruction: decode the embeddings of the codes `codes`. The observation argument is
unused, since the codes already fix the latent. -/
def forward (model : VQVAE α obs batch latent numCodes) (_x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) : Tensor α obs :=
  model.decoder (quantized model codes)

/-- Mean squared reconstruction error between `dec(z_q)` and the observation. -/
def reconstructionLoss
    (model : VQVAE α obs batch latent numCodes) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) : α :=
  Tensor.mseLoss (shape := obs) (forward model x codes) x

/--
Mean squared distance from the selected embeddings to the encoder output.

This definition records the loss value. The training program treats the encoder output as a
fixed target for this term, so only the selected codebook embeddings receive its gradient.
-/
def codebookLoss
    (model : VQVAE α obs batch latent numCodes) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) : α :=
  Tensor.mseLoss (shape := batch ++ latent) (quantized model codes) (encode model x)

/--
Mean squared distance from the encoder output to the selected embeddings.

The training program treats the embeddings as a fixed target for this term. Its gradient therefore
updates the encoder alone, with weight `β` in the total objective.
-/
def commitmentLoss
    (model : VQVAE α obs batch latent numCodes) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) : α :=
  Tensor.mseLoss (shape := batch ++ latent) (encode model x) (quantized model codes)

/-- VQ-VAE objective: reconstruction + codebook + β commitment. -/
def loss
    (model : VQVAE α obs batch latent numCodes) (beta : α) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) : α :=
  reconstructionLoss model x codes + codebookLoss model x codes +
    beta * commitmentLoss model x codes

/-- Cotangents at the encoder output and the selected codebook embeddings for one assignment. -/
structure Gradients (α : Type) (latent : Shape) [Storage α] where
  /-- Reconstruction cotangent plus the weighted commitment contribution. -/
  encoder : Tensor α latent
  /-- Codebook-loss cotangent at the selected embeddings, entry for entry with `encoder`. Its
  pullback through the lookup, `Tensor.embeddingBackward` in the training program, adds the
  cotangents of the positions that select one embedding and gives the unselected ones zero. -/
  codebook : Tensor α latent

/--
The VQ-VAE latent gradient estimator for a fixed code assignment.

Let `g` be the reconstruction cotangent at the decoder input and `n` the number of latent
coordinates, over all positions. The straight-through rule sends `g` to the encoder and zero to
the embeddings. Adding the two auxiliary terms gives
`encoder = g + β * (2 / n) * (encoded - selected)` and
`codebook = (2 / n) * (selected - encoded)`.

`mseLossBackward` supplies the same mean reduction as the value losses, including their
empty-shape convention. These are prescribed training signals. A hard nearest-neighbor assignment
does not have this classical derivative, so the runtime builds the estimator from stop-gradient
boundaries and `Op.straightThrough`. Decoder parameters receive their usual reconstruction
gradients outside this pair.
-/
def straightThroughGradients (encoded selected reconstructionCotangent : Tensor α latent)
    (beta : α) : Gradients α latent :=
  { encoder := reconstructionCotangent +
      Tensor.scale (Tensor.mseLossBackward encoded selected) beta
    codebook := Tensor.mseLossBackward selected encoded }

omit [Context α] in
/-- Coordinate `q` of the quantized latent at position `p` is coordinate `q` of the embedding of
the code at `p`. -/
@[simp] theorem quantized_apply (model : VQVAE α obs batch latent numCodes)
    (codes : Tensor (Fin numCodes) batch) (p : batch.Coord) (q : latent.Coord) :
    quantized model codes ((Shape.Coord.appendEquiv batch latent).symm (p, q)) =
      model.codebook.embedding (codes p) q := by
  simp [quantized, Codebook.lookup]

/-- The VQ-VAE objective decomposes into the three standard terms. -/
@[simp] theorem loss_def
    (model : VQVAE α obs batch latent numCodes) (beta : α) (x : Tensor α obs)
    (codes : Tensor (Fin numCodes) batch) :
    loss model beta x codes =
      reconstructionLoss model x codes + codebookLoss model x codes +
        beta * commitmentLoss model x codes := by
  rfl

end TorchLean.VQVAE

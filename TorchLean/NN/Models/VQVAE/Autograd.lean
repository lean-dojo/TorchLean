/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional
public import TorchLean.NN.Models.VQVAE
public import TorchLean.NN.Sequential
public import TorchLean.Tensor.Random

/-!
# VQ-VAE training

The encoder produces a continuous latent, and a discrete assignment selects a codebook vector.
Their mean squared distance appears twice in the objective, and the two terms train different
parameters: codebook loss holds the encoder output fixed and trains the embedding, while commitment
loss holds the embedding fixed and trains the encoder. Reconstruction feeds the decoder a
straight-through input, so its gradient reaches the encoder and the decoder and leaves the
embedding alone.

Every operation is a registered operator applied through `Ops`, so the same code runs eagerly and
as a typed graph: `detach` holds the targets of the auxiliary terms fixed, and `Op.straightThrough`
is the decoder input. The caller supplies the code assignment and the encoder and decoder: it
computes the nearest codes and breaks ties, and no argmin is differentiated.

`Networks` is a VQ-VAE of two sequential models and a codebook table `[numCodes, d]` over a batch
of latent vectors. `Networks.lossProgram` takes the code of each latent vector as data of type
`Fin numCodes` and selects the embeddings with `nn.functional.embedding`, whose gather has a CUDA
kernel; `Networks.codes` computes the nearest codes with `Codebook.assign`, and a trainer recomputes
them before every update. `Networks.toVQVAE` reads the networks as the `VQVAE` record.

Section 3.2 of van den Oord et al. (2017) copies the gradient at the decoder input `z_q(x)` to the
encoder output `z_e(x)`, and we wrote the estimator by hand from that rule. Their stop-gradient
`sg` in eq. (3) is `detach` here. No theorem ties this program to `VQVAE.straightThroughGradients`.

Reference: Aaron van den Oord, Oriol Vinyals, and Koray Kavukcuoglu (2017), "Neural Discrete
Representation Learning", NIPS 2017, arXiv:1711.00937, eq. (3) and Section 3.2.
-/

@[expose] public section

namespace TorchLean.VQVAE.Autograd

open Ops

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
variable {latent obs : Shape}

/--
Pass the selected embeddings to the decoder with the encoder's straight-through gradient, by
`Op.straightThrough`.

The value is `selected` bit for bit at a scalar without differentiation metadata, also where the
encoder output is infinite or a NaN, and the cotangent at the result goes to the encoder output and
none of it to the embeddings. This is the surrogate of Section 3.2, not a derivative of the
selection.
-/
def straightThrough (encoded selected : Ref (m := m) (α := α) latent) :
    m (Ref (m := m) (α := α) latent) :=
  Ops.apply .straightThrough (encoded, selected, ())

/--
Mean squared codebook loss, with the encoder output held fixed.

Only `selected` receives a gradient. If it came from `nn.functional.embedding`, the gradient
reaches the selected codebook rows and is zero on every other row.
-/
def codebookLoss (encoded selected : Ref (m := m) (α := α) latent) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let fixedEncoder ← Ops.apply .detach (encoded, ())
  Ops.apply (.mseLoss .mean) (selected, fixedEncoder, ())

/--
Mean squared commitment loss, with the selected embedding held fixed.

Only `encoded` receives a gradient. `loss` applies the commitment weight, so this term is
unweighted and can be inspected on its own.
-/
def commitmentLoss (encoded selected : Ref (m := m) (α := α) latent) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let fixedCode ← Ops.apply .detach (selected, ())
  Ops.apply (.mseLoss .mean) (encoded, fixedCode, ())

/--
Decode the straight-through input built from `encoded` and `selected`.

`decode` can close over trainable decoder parameters, whose reconstruction gradients follow the
ordinary decoder operations. The estimator changes only the boundary between encoder and codebook.
-/
def forward
    (decode : Ref (m := m) (α := α) latent → m (Ref (m := m) (α := α) obs))
    (encoded selected : Ref (m := m) (α := α) latent) :
    m (Ref (m := m) (α := α) obs) := do
  decode (← straightThrough encoded selected)

/--
Mean squared reconstruction error through the straight-through decoder input.

The observation is held fixed as a target. Encoder and decoder parameters receive the
reconstruction gradient, while the selected codebook embedding receives none from this term.
-/
def reconstructionLoss
    (decode : Ref (m := m) (α := α) latent → m (Ref (m := m) (α := α) obs))
    (encoded selected : Ref (m := m) (α := α) latent)
    (observation : Ref (m := m) (α := α) obs) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let reconstruction ← forward decode encoded selected
  let target ← Ops.apply .detach (observation, ())
  Ops.apply (.mseLoss .mean) (reconstruction, target, ())

/--
Reconstruction loss plus codebook loss plus `beta` times commitment loss.

Each term is a mean over its own shape: observation coordinates for reconstruction and latent
coordinates for the two auxiliary terms. Pass the live encoder output and selected embedding,
because each term detaches what its role requires. `beta` is a fixed scalar hyperparameter,
usually nonnegative.
-/
def loss
    (decode : Ref (m := m) (α := α) latent → m (Ref (m := m) (α := α) obs))
    (encoded selected : Ref (m := m) (α := α) latent)
    (observation : Ref (m := m) (α := α) obs) (beta : α) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let reconstruction ← reconstructionLoss decode encoded selected observation
  let codebook ← codebookLoss encoded selected
  let commitment ← commitmentLoss encoded selected
  let weightedCommitment ← Ops.apply .scale
      (commitment, .data (Ops.dataConst (Tensor.scalar beta)), ())
  Ops.apply .add
      ((← Ops.apply .add (reconstruction, codebook, ())), weightedCommitment,
        ())

/-- A VQ-VAE of sequential models over a batch: `encoder` maps the observations to one latent
vector of width `d` per position of `batch`, a table of `numCodes` embeddings of width `d` is the
codebook, and `decoder` reconstructs the observations from the selected embeddings. -/
structure Networks (obs batch : Shape) (numCodes d : Nat) where
  /-- The encoder, from the observations to their latent vectors. -/
  encoder : nn.Sequential obs (batch ++ [d])
  /-- The decoder, from the selected embeddings to the reconstruction. -/
  decoder : nn.Sequential (batch ++ [d]) obs

namespace Networks

variable {obs batch : Shape} {numCodes d : Nat}

/-- The state shapes of the encoder, the codebook table `[numCodes, d]` and the decoder, in that
order. -/
def stateShapes (networks : Networks obs batch numCodes d) : List Shape :=
  nn.Sequential.stateShapes networks.encoder ++
    ([numCodes, d] :: nn.Sequential.stateShapes networks.decoder)

/-- The seeded initial states of the encoder and the decoder, and a codebook drawn uniformly from
`[-1 / numCodes, 1 / numCodes)` by `Random.uniform` at `Random.keyOf seed 0`. -/
def initState (networks : Networks obs batch numCodes d) (seed : Nat := 0) :
    TensorPack Float networks.stateShapes :=
  let draws : Tensor Float [numCodes, d] := Random.uniform (Random.keyOf seed 0)
  Pack.append (nn.Sequential.initState networks.encoder)
    (.cons (Tensor.map (fun u => (2 * u - 1) / numCodes.toFloat) draws)
      (nn.Sequential.initState networks.decoder))

/-- The encoder state, the codebook table and the decoder state of a state pack. -/
def splitState {F : Shape → Type} (networks : Networks obs batch numCodes d)
    (state : Pack F networks.stateShapes) :
    Pack F (nn.Sequential.stateShapes networks.encoder) × F [numCodes, d] ×
      Pack F (nn.Sequential.stateShapes networks.decoder) :=
  let (encoderState, rest) := Pack.split (ss₁ := nn.Sequential.stateShapes networks.encoder)
    (ss₂ := [numCodes, d] :: nn.Sequential.stateShapes networks.decoder) state
  match rest with
  | .cons table decoderState => (encoderState, table, decoderState)

/-- The latent vectors of the observations `x` at `state`, in evaluation mode. -/
def encode {α : Type} [Storage α] [Context α] (networks : Networks obs batch numCodes d)
    (state : TensorPack α networks.stateShapes) (x : Tensor α obs) : Tensor α (batch ++ [d]) :=
  nn.Sequential.forwardState (m := Id) networks.encoder .eval (networks.splitState state).1 x

/-- The nearest code of each latent vector of the observations `x` at `state`:
`Codebook.assign` of the codebook at the encoder output. -/
def codes {α : Type} [Storage α] [Context α] (networks : Networks obs batch numCodes d)
    (state : TensorPack α networks.stateShapes) (x : Tensor α obs) (h : 0 < numCodes) :
    Tensor (Fin numCodes) batch :=
  (Codebook.ofTable (networks.splitState state).2.1).assign (networks.encode state x) h

/-- The `VQVAE` record of the networks at `state`, in evaluation mode. -/
def toVQVAE {α : Type} [Storage α] [Context α] (networks : Networks obs batch numCodes d)
    (state : TensorPack α networks.stateShapes) : VQVAE α obs batch [d] numCodes :=
  let (encoderState, table, decoderState) := networks.splitState state
  { encoder := fun x => nn.Sequential.forwardState (m := Id) networks.encoder .eval encoderState x
    codebook := Codebook.ofTable table
    decoder := fun z => nn.Sequential.forwardState (m := Id) networks.decoder .eval decoderState z }

section Refs

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The VQ-VAE objective `loss` of the two models and the codebook over their state refs, the
observations `x` and the code of each latent vector: the encoder output, the embeddings
`nn.functional.embedding` selects at `codes`, and the straight-through decoder. -/
def objective (networks : Networks obs batch numCodes d) (beta : α)
    (state : Pack (Ref (m := m) (α := α)) networks.stateShapes) (x : Ref (m := m) (α := α) obs)
    (codes : Ops.DataRef (m := m) (α := α) (Fin numCodes) batch) :
    m (Ref (m := m) (α := α) Shape.scalar) := do
  let (encoderState, table, decoderState) := networks.splitState state
  let encoded ← nn.Sequential.forwardState networks.encoder .eval encoderState x
  let selected ← nn.functional.embedding codes table
  loss (fun z => nn.Sequential.forwardState networks.decoder .eval decoderState z)
    encoded selected x beta

end Refs

/-- The VQ-VAE objective `objective` at the weight `beta` over the states, the observations and,
as data, the code of each latent vector. -/
def lossProgram (networks : Networks obs batch numCodes d) (beta : ℚ) :
    ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (networks.stateShapes ++ [obs]) [] [batch] (Fin numCodes) :=
  fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := fun s => Ops.Ref (m := m) (α := α) s)
      (ss := networks.stateShapes ++ [obs])
      (β := Ops.DataRef (m := m) (α := α) (Fin numCodes) batch →
        m (Ops.Ref (m := m) (α := α) [])) fun arguments codes =>
        let (state, data) := Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
          (ss₁ := networks.stateShapes) (ss₂ := [obs]) arguments
        match data with
        | .cons x .nil => objective networks ((beta : ℚ) : α) state x codes

end Networks

end TorchLean.VQVAE.Autograd

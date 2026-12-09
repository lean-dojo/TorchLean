/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.VAE
public import TorchLean.NN.Sequential

/-!
# VAE training

`VAE.objective` is the β-VAE objective over any interpreter. Here it runs on the tape over the
states of sequential networks, so a trainer differentiates it with respect to the parameters of the
encoder and the decoder.

`Networks` holds four sequential models, a shared encoder trunk, the heads of the posterior mean
and log-variance, and the decoder: the Gaussian MLP encoder of Kingma and Welling, Appendix C.2,
with any trunk. `Networks.toVAE` reads them at their states as a `VAE` record, and
`Networks.lossProgram` runs `VAE.objective` on their forward passes over their states, an
observation and the noise. `lossProgram_eq` proves that the pure interpreter evaluates it to
`VAE.loss` of `toVAE`, at every scalar type. Every operator of the objective has a CUDA kernel.

The noise is an input of the program, as it is an argument of the spec. A trainer draws it for
every step, and the gradient with respect to it is the reparameterization's.

Reference: Diederik P. Kingma and Max Welling (2014), "Auto-Encoding Variational Bayes", ICLR 2014,
arXiv:1312.6114, Section 2.4, eq. (10) and Appendices B and C.2.
-/

@[expose] public section

namespace TorchLean.VAE.Autograd

open TorchLean.Tensor
open Ops

/-- A VAE of sequential models: a trunk `encoder` shared by the heads `meanHead` and `logvarHead`
of the posterior, and `decoder`. A trunk `nn.Sequential.id obs` gives two separate encoders. -/
structure Networks (obs hidden latent : Shape) where
  /-- The trunk shared by the two heads. -/
  encoder : nn.Sequential obs hidden
  /-- The head of the posterior mean `μ`. -/
  meanHead : nn.Sequential hidden latent
  /-- The head of the posterior log-variance `log σ²`. -/
  logvarHead : nn.Sequential hidden latent
  /-- The decoder, from a latent sample to the reconstruction. -/
  decoder : nn.Sequential latent obs

namespace Networks

variable {obs hidden latent : Shape}

/-- The state shapes of the trunk, the mean head, the log-variance head and the decoder, in that
order. -/
def stateShapes (networks : Networks obs hidden latent) : List Shape :=
  nn.Sequential.stateShapes networks.encoder ++
    (nn.Sequential.stateShapes networks.meanHead ++
      (nn.Sequential.stateShapes networks.logvarHead ++
        nn.Sequential.stateShapes networks.decoder))

/-- The `VAE` record of the four models at `state`, in evaluation mode. -/
def toVAE {α : Type} [Storage α] [Context α] (networks : Networks obs hidden latent)
    (state : TensorPack α networks.stateShapes) : VAE α obs latent :=
  let (encoderState, rest) := Pack.split (ss₁ := nn.Sequential.stateShapes networks.encoder)
    (ss₂ := nn.Sequential.stateShapes networks.meanHead ++
      (nn.Sequential.stateShapes networks.logvarHead ++
        nn.Sequential.stateShapes networks.decoder)) state
  let (meanState, rest) := Pack.split (ss₁ := nn.Sequential.stateShapes networks.meanHead)
    (ss₂ := nn.Sequential.stateShapes networks.logvarHead ++
      nn.Sequential.stateShapes networks.decoder) rest
  let (logvarState, decoderState) :=
    Pack.split (ss₁ := nn.Sequential.stateShapes networks.logvarHead)
      (ss₂ := nn.Sequential.stateShapes networks.decoder) rest
  let trunk x := nn.Sequential.forwardState (m := Id) networks.encoder .eval encoderState x
  { encoder :=
      { mean := fun x =>
          nn.Sequential.forwardState (m := Id) networks.meanHead .eval meanState (trunk x)
        logvar := fun x =>
          nn.Sequential.forwardState (m := Id) networks.logvarHead .eval logvarState (trunk x) }
    decoder := fun z => nn.Sequential.forwardState (m := Id) networks.decoder .eval decoderState z }

/-- `VAE.objective` of the four models over their states, an observation and the noise `eps`, at
the weight `beta` and the reduction `reduction`. -/
def lossProgram (networks : Networks obs hidden latent) (beta : ℚ)
    (reduction : Loss.Reduction := .mean) :
    ∀ {α : Type}, [Storage α] → [Context α] →
      Program α (networks.stateShapes ++ [obs, latent]) [] :=
  fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := fun s => Ops.Ref (m := m) (α := α) s)
      (ss := networks.stateShapes ++ [obs, latent])
      (β := m (Ops.Ref (m := m) (α := α) [])) fun arguments => do
        let (state, data) := Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
          (ss₁ := networks.stateShapes) (ss₂ := [obs, latent]) arguments
        let (encoderState, rest) := Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
          (ss₁ := nn.Sequential.stateShapes networks.encoder)
          (ss₂ := nn.Sequential.stateShapes networks.meanHead ++
            (nn.Sequential.stateShapes networks.logvarHead ++
              nn.Sequential.stateShapes networks.decoder)) state
        let (meanState, rest) := Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
          (ss₁ := nn.Sequential.stateShapes networks.meanHead)
          (ss₂ := nn.Sequential.stateShapes networks.logvarHead ++
            nn.Sequential.stateShapes networks.decoder) rest
        let (logvarState, decoderState) := Pack.split (F := fun s => Ops.Ref (m := m) (α := α) s)
          (ss₁ := nn.Sequential.stateShapes networks.logvarHead)
          (ss₂ := nn.Sequential.stateShapes networks.decoder) rest
        let (x, eps) := match data with
          | .cons x (.cons eps .nil) => (x, eps)
        VAE.objective
          (fun x => do
            let hidden ← nn.Sequential.forwardState networks.encoder .eval encoderState x
            let mu ← nn.Sequential.forwardState networks.meanHead .eval meanState hidden
            let logvar ← nn.Sequential.forwardState networks.logvarHead .eval logvarState hidden
            pure (mu, logvar))
          (fun z => nn.Sequential.forwardState networks.decoder .eval decoderState z)
          x eps ((beta : ℚ) : α) reduction

/-- The pure interpreter evaluates `lossProgram` at `state`, an observation `x` and the noise
`eps` to `VAE.loss` of `toVAE state`, at every scalar type. -/
theorem lossProgram_eq {α : Type} [Storage α] [Context α]
    (networks : Networks obs hidden latent) (beta : ℚ) (reduction : Loss.Reduction)
    (state : TensorPack α networks.stateShapes) (x : Tensor α obs) (eps : Tensor α latent) :
    Tensor.item (CurriedRef.uncurry (Ref := fun s => Tensor α s)
        (ss := networks.stateShapes ++ [obs, latent]) (β := Id (Tensor α []))
        (networks.lossProgram beta reduction (α := α) (m := Id))
        (Pack.append state (Pack.pair x eps))) =
      VAE.loss (networks.toVAE state) ((beta : ℚ) : α) x eps reduction := by
  simp only [lossProgram, CurriedRef.uncurry_curry, Pack.split_append]
  rfl

end Networks

end TorchLean.VAE.Autograd

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Linear

/-!
# Autoencoder (spec model)

A small fully connected autoencoder, two linear layers with an activation between them:

- encoder: `h = act(W_enc x + b_enc)`, `act ∘ Linear.forward encoder`
- decoder: `x̂ = W_dec h + b_dec`, `Linear.forward decoder`

PyTorch analogue: `nn.Sequential(nn.Linear(inputDim, hiddenDim), act, nn.Linear(hiddenDim,
  inputDim))`
applied to a single vector (no batch dimension).

The model is spec-level reference code, written for auditability and meant to be instantiated
over several scalar backends (`Float`, the configured binary formats, proof-level reals, ...).

The activation is an `Activation.Kind`, so a misspelled configuration cannot silently turn the
model into one with an identity activation.

## Implementation status

Its architecture as an executable `nn.Sequential` is the two-layer chain
`MLP.sequential inputDim hiddenDim inputDim m.activation`, and
`Autoencoder.forwardState_sequential` (`TorchLean/NN/Models/Autoencoder/Sequential.lean`) proves
that it evaluates at `MLP.state m.encoder m.decoder` to `m.forward`, for every scalar type and
activation kind.
`nn.Generative.autoencoder` (`TorchLean/NN/Models/Generative.lean`) builds a different
architecture, `x -> hidden -> latent -> hidden -> reconstruction`, with ReLU after the decoder's
hidden layer as well.
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Parameters for a 1-hidden-layer fully-connected autoencoder: the encoder and decoder layers,
with weights of shapes `(hiddenDim × inputDim)` and `(inputDim × hiddenDim)`. -/
structure Autoencoder (α : Type) [Storage α] (inputDim hiddenDim : Nat) where
  /-- The encoder, `Linear(inputDim → hiddenDim)`. -/
  encoder : Linear α inputDim hiddenDim
  /-- The decoder, `Linear(hiddenDim → inputDim)`. -/
  decoder : Linear α hiddenDim inputDim
  /-- Pointwise activation between the encoder and decoder. -/
  activation : Activation.Kind := .relu

/-!
## Forward
-/

/-- Encode a vector into a hidden representation:

`h = act(W_enc x + b_enc)`.

PyTorch analogy: `act(linear(x))` for a single `nn.Linear(inputDim, hiddenDim)`.
-/
def Autoencoder.encode {inputDim hiddenDim : Nat}
  (m : Autoencoder α inputDim hiddenDim)
  (input : Tensor α [inputDim]) :
  Tensor α [hiddenDim] :=
  m.activation.apply (Linear.forward m.encoder input)

/-- Decode a hidden representation back to input space:

`x̂ = W_dec h + b_dec`.

PyTorch analogy: a second `nn.Linear(hiddenDim, inputDim)` without an activation.
-/
def Autoencoder.decode {inputDim hiddenDim : Nat}
  (m : Autoencoder α inputDim hiddenDim)
  (hidden : Tensor α [hiddenDim]) :
  Tensor α [inputDim] :=
  Linear.forward m.decoder hidden

/-- Full autoencoder forward pass: `decode(encode(x))`. -/
def Autoencoder.forward {inputDim hiddenDim : Nat}
  (m : Autoencoder α inputDim hiddenDim)
  (input : Tensor α [inputDim]) :
  Tensor α [inputDim] :=
  let hidden := encode m input
  decode m hidden

/-- The mean-squared reconstruction error of one example, `Tensor.mseLoss` of the
reconstruction against the input (PyTorch's `F.mse_loss(x_hat, x)`). -/
def Autoencoder.reconstructionError {inputDim hiddenDim : Nat}
  (m : Autoencoder α inputDim hiddenDim)
  (input : Tensor α [inputDim]) :
  α :=
  Tensor.mseLoss (forward m input) input

end TorchLean

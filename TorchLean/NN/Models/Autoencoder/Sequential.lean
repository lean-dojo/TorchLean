/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Autoencoder
public import TorchLean.NN.Models.MLP.Sequential

/-!
# The autoencoder spec as a sequential model

The `Autoencoder` record's architecture is the two-layer chain
`MLP.sequential inputDim hiddenDim inputDim activation`: `nn.Layer.linear inputDim hiddenDim`
(weight seed 0), the layer of the activation kind and `nn.Layer.linear hiddenDim inputDim` (weight
seed 1). Its state is `MLP.state m.encoder m.decoder`, the record's two layers.
`forwardState_sequential` proves, at every scalar type and for every activation kind, that the
model at that state evaluates under the pure interpreter to `Autoencoder.forward`, so a trainer of
the chain trains the spec's parameters and its loss is `Autoencoder.reconstructionError` when the
target is the input.
-/

@[expose] public section

namespace TorchLean.Autoencoder

variable {α : Type} [Storage α] [Context α] {inputDim hiddenDim : Nat}

/-- At every scalar type and for every activation kind, `MLP.sequential` at the layers of `m` is
`m.forward` in evaluation mode under the pure interpreter. -/
theorem forwardState_sequential (m : Autoencoder α inputDim hiddenDim)
    (x : Tensor α [inputDim]) :
    (MLP.sequential inputDim hiddenDim inputDim m.activation).forwardState (m := Id) .eval
        (MLP.state m.encoder m.decoder) x =
      m.forward x :=
  MLP.forwardState_sequential m.activation m.encoder m.decoder x

end TorchLean.Autoencoder

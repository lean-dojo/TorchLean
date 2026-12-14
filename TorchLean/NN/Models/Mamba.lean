/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Recurrent
public import TorchLean.NN.Builder

/-!
# Mamba Models

`Mamba.Config` and `Mamba.languageModel` define a selective Mamba-1 language model over token ids
(`nn.IndexedModel`): a token embedding, the Mamba layers and a vocabulary projection.

Each recurrent layer uses causal depthwise convolution, input-dependent time steps and B/C vectors,
learned negative state rates and a gated readout, all built from the generic differentiable
operations that CPU and CUDA execution share.

We stack the layers by hand. Gu and Dao repeat the Mamba block "interleaved with standard
normalization and residual connections" (Section 3.4), and `languageModel` composes the blocks with
neither, so each layer reads the previous layer's output directly. The tokens enter through an
embedding table of the first layer's width (`nn.embedded`), as in the authors' `MambaLMHeadModel`,
so a batch of token ids is read as indices and never as one-hot rows.
`expansion := 2` is their fixed `E = 2` (Section 3.4), `stateWidth := 16` is the `N = 16` of
Section 4.5, and `kernelWidth := 4` is `d_conv = 4` in the authors' `mamba_simple.py`. The layer
starts its rates at `1, ..., stateWidth`, which puts the paper's `A` at the S4D-Real `−(n + 1)` of
Section 3.6. Its time-step bias starts at `softplus⁻¹(0.01) ≈ −4.6`, where Section 3.6 takes
`softplus⁻¹` of a draw from `Uniform([0.001, 0.1])`. No theorem covers `languageModel`.

References:
- Albert Gu and Tri Dao (2024), "Mamba: Linear-Time Sequence Modeling with Selective State
  Spaces", COLM 2024, arXiv:2312.00752, Sections 3.4, 3.6 and 4.5.
- `mamba_ssm/modules/mamba_simple.py` in github.com/state-spaces/mamba, the `Mamba` defaults.
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean


open TorchLean.Tensor

namespace nn
namespace Mamba

/-- Configuration for the trainable Mamba language model over token ids. -/
structure Config where
  /-- Number of token categories accepted and predicted at each sequence position. -/
  vocabularySize : Nat
  /-- Feature widths of the Mamba layers. The token embedding has the first one; an empty list
  builds an embedding of the vocabulary's width and the vocabulary projection. -/
  modelWidths : List Nat := []
  /-- Expanded channels per model feature in the convolution and recurrent path. -/
  expansion : Nat := 2
  /-- Diagonal recurrent states per expanded channel. -/
  stateWidth : Nat := 16
  /-- Newest-first taps in the causal depthwise convolution. -/
  kernelWidth : Nat := 4
deriving Repr

namespace Config

/-- Internal Mamba dimensions passed unchanged to the trainable layer. -/
def options (config : Config) : Mamba.Options :=
  { expansion := config.expansion
    stateWidth := config.stateWidth
    kernelWidth := config.kernelWidth }

/-- Validate model dimensions before allocating recurrent or projection parameters. -/
def validate (config : Config) (sequenceLength : Nat) : Except String Unit := do
  if !config.modelWidths.isEmpty && sequenceLength = 0 then
    throw "Mamba: sequence length must be positive"
  if config.vocabularySize = 0 then
    throw "Mamba: vocabulary size must be positive"
  for modelWidth in config.modelWidths do
    if modelWidth = 0 then
      throw "Mamba: model width must be positive"
  unless config.modelWidths.isEmpty do
    config.options.validate

/-- Token shape `batchShape × sequenceLength`, the shape of the token ids. -/
abbrev tokenShape (_config : Config) (sequenceLength : Nat)
    (batchShape : Shape := []) : Shape :=
  batchShape ++ [sequenceLength]

/-- The width of the token embedding: the first layer's width, the vocabulary size without
layers. -/
def embeddingWidth (config : Config) : Nat :=
  config.modelWidths.headD config.vocabularySize

/-- Logit output shape `batchShape × sequenceLength × vocabularySize`. -/
abbrev outputShape (config : Config) (sequenceLength : Nat)
    (batchShape : Shape := []) : Shape :=
  batchShape ++ [sequenceLength, config.vocabularySize]

end Config

/--
Trainable selective Mamba-1 language model over token ids.

The token ids, `Fin vocabularySize` entries of shape `batchShape × sequenceLength`, are looked up in
an embedding table of the first layer's width (`Config.embeddingWidth`), whose initialization is
`torch.nn.Embedding`'s standard normal. The layers map the embeddings through `modelWidths` in
order, and a final affine map produces vocabulary logits at every position. Each layer's internal
width is `expansion * modelWidth`. Every sequence starts with zero hidden state and empty
convolution history. Each batch element has its own recurrence while sharing the eleven tensors per
Mamba layer and the vocabulary projection. With no Mamba layers, the projection reads the
embeddings directly.

The time-step projection is a dense matrix, `dtProj` of `TorchLean.Mamba.Parameters`. The usual
Mamba checkpoint stores two low-rank factors, and over the reals their product gives the same
forward map here, but training a dense matrix is a different parameterization. `TorchLean.Mamba.run`
takes and returns the state and convolution history for streaming computations.

Example:
```lean
-- Two windows of eight tokens over 16 tokens, one Mamba layer of width 4.
def model : nn.Builder (nn.IndexedModel [2, 8] [2, 8, 16] (Fin 16)) :=
  nn.Mamba.languageModel { vocabularySize := 16, modelWidths := [4] } 8 (batchShape := [2])
```
-/
def languageModel (config : Config) (sequenceLength : Nat) (batchShape : Shape := []) :
    nn.Builder
      (nn.IndexedModel
        (config.tokenShape sequenceLength batchShape)
        (config.outputShape sequenceLength batchShape)
        (Fin config.vocabularySize)) :=
  match config.validate sequenceLength with
  | .error message => pure (nn.Model.invalid "Mamba.languageModel" message)
  | .ok () =>
      nn.embedded config.vocabularySize config.embeddingWidth
        (config.tokenShape sequenceLength batchShape)
        (by
          simpa only [Config.tokenShape, List.append_assoc, List.cons_append, List.nil_append] using
            Recurrent.stack batchShape sequenceLength config.vocabularySize
              (fun inputWidth modelWidth => by
                simpa only [← List.append_cons] using
                  (nn.mamba sequenceLength inputWidth modelWidth
                    (batchShape := batchShape) (options := config.options)))
              config.embeddingWidth config.modelWidths)

end Mamba
end nn

end TorchLean

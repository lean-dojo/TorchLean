/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/


module

public import TorchLean.NN.Builder.Blocks -- shake: keep

/-!
# Transformer Encoder Configurations

Configuration records for Transformer encoder blocks (`nn.TransformerEncoderLayer.Config`, with its
checks `validate` and `validateFor`) and stacks (`nn.TransformerEncoder.Config`). The seeded
constructors `nn.transformerEncoderLayer` and `nn.transformerEncoder` live in
`TorchLean.NN.Builder`.
-/

@[expose] public section

namespace TorchLean
namespace nn

/--
Configuration of one Transformer encoder block, read by `nn.transformerEncoderLayer`.

The record carries no seeds, so one configuration can serve many blocks while the builder draws
each block's seeds from its deterministic stream.
-/
structure TransformerEncoderLayer.Config where
  /-- Number of attention heads. Must be positive. -/
  headCount : Nat
  /-- Per-head embedding dimension. Must be positive. -/
  headWidth : Nat
  /-- Hidden dimension of the feed-forward network. -/
  feedForwardWidth : Nat
  /-- Activation used in the feed-forward network. -/
  activation : Activation.Kind := .geluTanh
  /--
  Dropout on the attention and feed-forward outputs before their residual additions, the two
  residual-output sites. Set `attentionDropout?` and `feedForwardDropout?` as well to use all four
  dropout sites of a Transformer block.
  -/
  dropout? : Option Float := none
  /-- Normalize before the attention and feed-forward sublayers (pre-norm), or after each residual
  addition when `false` (post-norm, the default). -/
  normalizeFirst : Bool := false
  /-- Add a trainable bias after the attention output projection. -/
  attentionOutputBias : Bool := false
  /-- Add a separate bias to each query, key, and value projection. -/
  attentionInputBias : Bool := false
  /-- Drop softmax attention probabilities before they weight the value vectors. -/
  attentionDropout? : Option Float := none
  /-- Drop activated feed-forward hidden units before the second affine map. -/
  feedForwardDropout? : Option Float := none
  /-- Attention and feed-forward weight initialization. `none` keeps each layer's default. -/
  weightInit? : Option Init.Scheme := none
  /--
  Initializer for the attention and feed-forward projections that write to residual streams.

  When omitted, `weightInit?` is used. The separate field supports depth-scaled residual
  initialization without imposing that convention on every Transformer.
  -/
  residualInit? : Option Init.Scheme := none
  /-- Key-value heads of grouped-query attention, `MultiheadAttention.Config.keyValueHeadCount?`. -/
  keyValueHeadCount? : Option Nat := none
  /-- Rotary position embedding of the queries and keys, `MultiheadAttention.Config.rope?`. -/
  rope? : Option RoPE.Config := none
  /-- Normalize with RMSNorm (Zhang and Sennrich 2019), as LLaMA does, instead of LayerNorm. -/
  rmsNorm : Bool := false
  /--
  Gate the feed-forward network (Shazeer 2020): `W₂ (activation(W₁ x) ⊙ W₃ x)` instead of
  `W₂ activation(W₁ x)`, with a third affine map `W₃`. With `activation := .silu` it is SwiGLU, the
  feed-forward network of LLaMA.
  -/
  gatedFeedForward : Bool := false
  /-- The epsilon of both normalizations of the block, added to the variance of LayerNorm or to the
  mean square of RMSNorm before the square root (`layer_norm_eps`, `rms_norm_eps`); PyTorch's
  `nn.LayerNorm` default `1e-5` (`normalizationEpsilon`). Must be positive. -/
  normEpsilon : Rat := normalizationEpsilon

/--
Configuration of a stack of Transformer encoder blocks.

`nn.build` allocates the initialization seeds, which are deliberately kept out of the configuration.
-/
structure TransformerEncoder.Config where
  /-- Number of encoder blocks. -/
  layerCount : Nat
  /-- Shared configuration for each block. -/
  layer : TransformerEncoderLayer.Config

namespace TransformerEncoderLayer.Config

/--
Check that the head count, head width and feed-forward width are positive, that every dropout
probability that is set is finite and in $[0, 1]$, and that both initializers, if set, pass
`Init.Scheme.validate`.

The check belongs to the configuration so that an empty stack rejects settings that would fail
as soon as its depth grows.
-/
def validate (config : TransformerEncoderLayer.Config)
    (kind : String := "TransformerEncoder") : Except String Unit := do
  if config.headCount = 0 then
    throw s!"{kind}: head count must be positive"
  if config.headWidth = 0 then
    throw s!"{kind}: head width must be positive"
  if config.feedForwardWidth = 0 then
    throw s!"{kind}: feed-forward width must be positive"
  unless 0 < config.normEpsilon do
    throw s!"{kind}: normalization epsilon must be positive, got {config.normEpsilon}"
  match config.dropout? with
  | none => pure ()
  | some probability =>
      unless functional.isInUnitInterval probability do
        throw s!"{kind}: dropout probability must be finite and in [0, 1], got {probability}"
  for (site, probability?) in
      [("attention", config.attentionDropout?), ("feed-forward", config.feedForwardDropout?)] do
    match probability? with
    | none => pure ()
    | some probability =>
        unless functional.isInUnitInterval probability do
          throw
            s!"{kind}: {site} dropout probability must be finite and in [0, 1], got {probability}"
  match config.weightInit? with
  | none => pure ()
  | some initialization => initialization.validate
  match config.residualInit? with
  | none => pure ()
  | some initialization => initialization.validate
  match config.keyValueHeadCount? with
  | none => pure ()
  | some keyValueHeads =>
      if keyValueHeads = 0 || config.headCount % keyValueHeads != 0 then
        throw <| s!"{kind}: key-value head count {keyValueHeads} must be positive and divide " ++
          s!"the head count {config.headCount}"

/--
The check that `nn.transformerEncoderLayer` and `nn.transformerEncoder` attach to their models for
`sequenceLength` tokens of width `modelWidth`: both are positive, then `validate`.
-/
def validateFor (config : TransformerEncoderLayer.Config) (sequenceLength modelWidth : Nat) :
    Except String Unit := do
  if sequenceLength = 0 then
    throw "TransformerEncoder: sequence length must be positive"
  if modelWidth = 0 then
    throw "TransformerEncoder: model width must be positive"
  config.validate

/-- The default normalization epsilon of a configuration, `normalizationEpsilon`, is positive: the
premise `0 < config.normEpsilon` of `KeepsSmooth.transformerEncoderLayer` and
`nn.Sequential.transformerEncoderLayer.vjp_eq_fderiv` holds at the default, and `validate` refuses
every configuration where it fails. -/
theorem normalizationEpsilon_pos : (0 : Rat) < normalizationEpsilon := by
  norm_num [normalizationEpsilon]

end TransformerEncoderLayer.Config

end nn
end TorchLean

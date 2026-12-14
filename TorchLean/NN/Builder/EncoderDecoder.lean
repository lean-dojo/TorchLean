/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# Encoder-decoder Transformers as trainable models

An encoder-decoder model reads two sequences, the source and the target, and an `nn.Sequential`
reads one tensor. As `nn.clip` does for its two towers, the two inputs travel as one tensor: the
joint stream `batchShape ++ [sourceLength + targetLength, width]`, the source rows first.

- `nn.transformerDecoderLayer` is one decoder layer over the joint stream of model width: it reads
  rows `[0, sourceLength)` as the memory and rows `[sourceLength, sourceLength + targetLength)` as
  the target, runs `Transformer.DecoderLayer.forward` of the parameters in its state on them, with
  the causal target mask and cross-attention to the memory, and returns the memory unchanged
  followed by the new target rows. So decoder layers stack by composition, and every one reads the
  same memory. `nn.transformerDecoder` stacks them.
- `nn.encoderDecoder` joins any source embedding, any encoder, any target embedding, any decoder
  over the joint stream and any head: the source rows go through the embedding and the encoder, the
  target rows through theirs, the memory and the embedded target are concatenated
  (`nn.concatBranches`), the decoder runs, and the head reads the target rows.

The decoder layer reads `nn.TransformerEncoderLayer.Config`, the record of the encoder layer, so
one configuration gives both halves, every field included: grouped-query key and value heads in
both attentions, and RoPE (`rope?`) of the target positions in the self-attention. The original
Transformer (Vaswani et al. 2017) is the default post-norm ReLU
configuration with LayerNorm, and T5 (Raffel et al. 2020) is pre-norm RMSNorm without biases, with a
gated feed-forward network in T5 v1.1, up to T5's relative position bias, which the joint-stream
layer does not add. Gradients reach the encoder through every decoder layer's cross-attention and
through the memory rows they pass on.

PyTorch analogue: `torch.nn.Transformer` with `batch_first=True` between embeddings and a head,
`tgt_mask` the causal mask: `nn.transformerDecoderLayer` is `torch.nn.TransformerDecoderLayer`.
-/

@[expose] public section

namespace TorchLean
namespace nn

/-- The rows `[start, start + length)` of the sequence axis of `batchShape ++ [sequenceLength,
width]`: `Layer.narrow` on the axis after the batch axes. -/
def Layer.sequenceRows (batchShape : Shape) {sequenceLength width : Nat} (start length : Nat)
    (h : start + length ≤ sequenceLength) :
    Layer (batchShape ++ [sequenceLength, width]) (batchShape ++ [length, width]) :=
  Layer.adaptLeadingShape batchShape
    (Layer.narrow (s := [batchShape.size, sequenceLength, width]) ⟨1, by simp⟩ start length
      (by simpa [Shape.extent] using h))

namespace Sequential.transformerDecoderLayer

/-- The state shapes of an attention of a decoder layer: those of `Layer.multiheadAttention` with
`config.keyValueHeadCount?` key and value heads, with RoPE tables of the target positions when
`rotary` (the self-attention with `config.rope?`; the cross-attention has none). -/
def attentionShapes (targetLength modelWidth : Nat) (config : TransformerEncoderLayer.Config)
    (rotary : Bool) : List Shape :=
  Layer.MultiheadAttention.stateShapes targetLength modelWidth config.headCount config.headWidth
    (config.keyValueHeadCount?.getD config.headCount) config.attentionInputBias
    config.attentionOutputBias rotary

/-- The seeds of a decoder layer, in the order the builder draws them. -/
structure Seeds where
  /-- Query, key, value and output weights of the self-attention. -/
  selfAttention : Nat × Nat × Nat × Nat := (0, 0, 0, 0)
  /-- Query, key, value and output weights of the cross-attention. -/
  crossAttention : Nat × Nat × Nat × Nat := (0, 0, 0, 0)
  /-- First, second and gate weights of the feed-forward network. -/
  feedForward : Nat × Nat × Nat := (0, 0, 0)
  /-- Dropout of the self-attention, cross-attention and feed-forward outputs, of the two
  attentions' probabilities and of the hidden feed-forward units. -/
  dropout : Nat × Nat × Nat × Nat × Nat × Nat := (0, 0, 0, 0, 0, 0)

/-- The forward pass of `Sequential.transformerDecoderLayer` on its state and the joint stream:
`Transformer.DecoderLayer.forward` of the record its state holds on the target rows, with the
source rows as the memory, the causal target mask and `memoryMask`, then the memory followed by
the new target rows. Zeros when an attention's state does not give parameters, which the layer's
check rejects. -/
def forward (config : TransformerEncoderLayer.Config)
    {batch sourceLength targetLength modelWidth : Nat}
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength])) (seeds : Seeds)
    (mode : Mode) {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (selfState : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (attentionShapes targetLength modelWidth config (config.rope?.map RoPE.Config.offset).isSome))
    (crossState : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (attentionShapes targetLength modelWidth config false))
    (feedForward : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (transformerEncoderLayer.feedForwardShapes modelWidth config.feedForwardWidth
        config.gatedFeedForward))
    (norm1 norm2 norm3 : Pack (fun shape => Ops.Ref (m := m) (α := α) shape)
      (transformerEncoderLayer.normShapes modelWidth !config.rmsNorm))
    (input : Ops.Ref (m := m) (α := α) [batch, sourceLength + targetLength, modelWidth]) :
    m (Ops.Ref (m := m) (α := α) [batch, sourceLength + targetLength, modelWidth]) := do
  let parameters (rotary : Bool) :=
    Layer.MultiheadAttention.parameters (m := m) (α := α) targetLength modelWidth
      config.headCount config.headWidth (config.keyValueHeadCount?.getD config.headCount)
      config.attentionInputBias config.attentionOutputBias rotary
  match ← parameters (config.rope?.map RoPE.Config.offset).isSome selfState,
      ← parameters false crossState with
  | some (selfAttention, rope), some (crossAttention, _) =>
      let memory : Ops.Ref (m := m) (α := α) [batch, sourceLength, modelWidth] ←
        functional.narrow (m := m) (α := α) input ⟨1, by simp⟩ 0 sourceLength
          (by simp [Shape.extent])
      let target : Ops.Ref (m := m) (α := α) [batch, targetLength, modelWidth] ←
        functional.narrow (m := m) (α := α) input ⟨1, by simp⟩ sourceLength targetLength
          (by simp [Shape.extent])
      let .cons norm1Scale norm1Rest := norm1
      let (norm1Bias, _) := Layer.takeOptional (!config.rmsNorm) [modelWidth] norm1Rest
      let .cons norm2Scale norm2Rest := norm2
      let (norm2Bias, _) := Layer.takeOptional (!config.rmsNorm) [modelWidth] norm2Rest
      let .cons norm3Scale norm3Rest := norm3
      let (norm3Bias, _) := Layer.takeOptional (!config.rmsNorm) [modelWidth] norm3Rest
      let .cons linear1Weight (.cons linear1Bias rest) := feedForward
      let (gateWeight, rest) := Layer.takeOptional config.gatedFeedForward
        [config.feedForwardWidth, modelWidth] rest
      let (gateBias, rest) := Layer.takeOptional config.gatedFeedForward
        [config.feedForwardWidth] rest
      let .cons linear2Weight (.cons linear2Bias .nil) := rest
      let layer : Transformer.DecoderLayer (Ops.Ref (m := m) (α := α)) config.headCount
          modelWidth config.headWidth config.feedForwardWidth
          (config.keyValueHeadCount?.getD config.headCount) :=
        { selfAttention, crossAttention, norm1Scale, norm1Bias, norm2Scale, norm2Bias, norm3Scale,
          norm3Bias
          feedForward :=
            { linear1Weight, linear1Bias := some linear1Bias, gateWeight, gateBias,
              linear2Weight, linear2Bias := some linear2Bias } }
      let (selfOut, crossOut, feedForwardOut, selfProbability, crossProbability,
        feedForwardHidden) := seeds.dropout
      let decoded ← layer.forward target memory (some (Attention.causalMask targetLength))
        memoryMask config.normalizeFirst config.rmsNorm
        (fun x => config.activation.forward (m := m) (α := α) x) none none
        (training := mode == .train) (dropout? := config.dropout?)
        (attentionDropout? := config.attentionDropout?)
        (feedForwardDropout? := config.feedForwardDropout?)
        (selfAttentionDropoutSeed := selfOut) (crossAttentionDropoutSeed := crossOut)
        (feedForwardDropoutSeed := feedForwardOut) (selfProbabilityDropoutSeed := selfProbability)
        (crossProbabilityDropoutSeed := crossProbability)
        (feedForwardHiddenDropoutSeed := feedForwardHidden) (rope := rope)
      functional.catAfter (m := m) (α := α) (lead := [batch]) (tail := [modelWidth]) memory decoded
  | _, _ =>
      Ops.const (m := m) (α := α) (Tensor.zeros [batch, sourceLength + targetLength, modelWidth])

end Sequential.transformerDecoderLayer

/--
Transformer decoder layer over the joint stream `batchShape ++ [sourceLength + targetLength,
modelWidth]`: one layer whose forward pass is `Transformer.DecoderLayer.forward` of the parameters
in its state on the target rows, with the source rows as the memory, the causal target mask and
`memoryMask` (`Sequential.transformerDecoderLayer.forward`), returning the memory followed by the
new target rows.

The state is the self-attention's and the cross-attention's (each that of `Layer.multiheadAttention`
with the configuration's biases and key-value heads, the self-attention's with the RoPE tables of
the target positions under `config.rope?`), the feed-forward network (the weight and bias of the
first map, with `config.gatedFeedForward` the gate's, then the second map's) and the three
normalizations (a scale, with LayerNorm a bias), the order of `torch.nn.TransformerDecoderLayer`'s
parameters. The weights start as in `Sequential.transformerEncoderLayer` and the biases at zero. Its
check is `config.validateFor targetLength modelWidth`, a positive `sourceLength`, then the
attentions' checks and the activation's.
-/
def Sequential.transformerDecoderLayer (batchShape : Shape := [])
    {sourceLength targetLength modelWidth : Nat} (config : TransformerEncoderLayer.Config)
    (seeds : transformerDecoderLayer.Seeds := {})
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none) :
    Sequential
      (batchShape ++ [sourceLength + targetLength, modelWidth])
      (batchShape ++ [sourceLength + targetLength, modelWidth]) :=
  let batch := batchShape.size
  let feedForwardWidth := config.feedForwardWidth
  let attention (weightSeeds : Nat × Nat × Nat × Nat) (dropoutSeed : Nat)
      (ropeOffset? : Option Nat) :=
    let (query, key, value, output) := weightSeeds
    Layer.multiheadAttention batch targetLength modelWidth config.headCount config.headWidth query
      key value output config.weightInit? config.residualInit? none config.attentionInputBias
      config.attentionOutputBias config.attentionDropout? dropoutSeed
      (config.keyValueHeadCount?.getD config.headCount) ropeOffset?
      ((config.rope?.map RoPE.Config.base).getD 10000)
  let (_, _, _, selfProbability, crossProbability, _) := seeds.dropout
  let selfAttention := attention seeds.selfAttention selfProbability
    (config.rope?.map RoPE.Config.offset)
  let crossAttention := attention seeds.crossAttention crossProbability none
  let selfShapes :=
    transformerDecoderLayer.attentionShapes targetLength modelWidth config
      (config.rope?.map RoPE.Config.offset).isSome
  let crossShapes := transformerDecoderLayer.attentionShapes targetLength modelWidth config false
  let normBias := !config.rmsNorm
  let normShapes := transformerEncoderLayer.normShapes modelWidth normBias
  let normInit : Init.Plan normShapes := transformerEncoderLayer.normInit modelWidth normBias
  let gated := config.gatedFeedForward
  let (firstWeightSeed, secondWeightSeed, gateWeightSeed) := seeds.feedForward
  let feedForwardShapes :=
    transformerEncoderLayer.feedForwardShapes modelWidth feedForwardWidth gated
  let feedForwardInit : Init.Plan feedForwardShapes :=
    transformerEncoderLayer.feedForwardInit config modelWidth firstWeightSeed secondWeightSeed
      gateWeightSeed
  let selfInit : Init.Plan selfShapes := selfAttention.init
  let crossInit : Init.Plan crossShapes := crossAttention.init
  let selfRoles : StateRoles selfShapes := selfAttention.roles
  let crossRoles : StateRoles crossShapes := crossAttention.roles
  let validateConfig : Except String Unit := do
    config.validateFor targetLength modelWidth
    if sourceLength = 0 then
      throw "TransformerDecoderLayer: source length must be positive"
    selfAttention.validateConfig
    crossAttention.validateConfig
    config.activation.validate
  let kind := s!"TransformerDecoderLayer(heads={config.headCount}, " ++
    s!"headWidth={config.headWidth}, feedForwardWidth={feedForwardWidth}, " ++
    s!"activation={config.activation.name}, normalizeFirst={config.normalizeFirst}, " ++
    s!"rmsNorm={config.rmsNorm}, gated={gated}, source={sourceLength}, target={targetLength})"
  let stateShapes :=
    selfShapes ++ (crossShapes ++ (feedForwardShapes ++
      (normShapes ++ (normShapes ++ normShapes))))
  let layer : Layer [batch, sourceLength + targetLength, modelWidth]
      [batch, sourceLength + targetLength, modelWidth] :=
    { kind, validateConfig, stateShapes
      init := selfInit.append (crossInit.append (feedForwardInit.append
        (normInit.append (normInit.append normInit))))
      roles := selfRoles.append (crossRoles.append (StateRoles.all .trainable))
      forward := fun mode {α} _ _ => fun {m} _ _ =>
        CurriedRef.curry
          (Ref := fun shape => Ops.Ref (m := m) (α := α) shape)
          (ss := stateShapes ++ [[batch, sourceLength + targetLength, modelWidth]])
          (β := m (Ops.Ref (m := m) (α := α) [batch, sourceLength + targetLength, modelWidth]))
          fun arguments => do
            let (state, input) := Pack.unsnoc arguments
            let (selfState, state) := Pack.split (ss₁ := selfShapes) state
            let (crossState, state) := Pack.split (ss₁ := crossShapes) state
            let (feedForward, state) := Pack.split (ss₁ := feedForwardShapes) state
            let (norm1, state) := Pack.split (ss₁ := normShapes) state
            let (norm2, norm3) := Pack.split (ss₁ := normShapes) state
            transformerDecoderLayer.forward config memoryMask seeds mode selfState crossState
              feedForward norm1 norm2 norm3 input }
  Sequential.fromLayer (Layer.adaptLeadingShape batchShape layer)

/--
Build one seeded Transformer decoder layer over the joint stream
(`Sequential.transformerDecoderLayer`): the self-attention reads the target rows under the causal
mask, the cross-attention reads the source rows (the memory) under `memoryMask`, and the source rows
pass through unchanged.

The seeds are drawn in this order: the query, key, value and output weights of the self-attention,
then of the cross-attention, the first and second weights of the feed-forward network, with
`config.gatedFeedForward` the gate's weight, then the dropout keys of the self-attention,
cross-attention and feed-forward outputs, of the two attentions' probabilities and of the hidden
feed-forward units. Biases start at zero and draw no seed.

PyTorch analogue: `torch.nn.TransformerDecoderLayer(modelWidth, headCount, feedForwardWidth,
batch_first=True, norm_first=normalizeFirst)` applied as `layer(target, memory, tgt_mask=causal)`.

Example:
```lean
-- A decoder layer for 6 source and 5 target positions of width 16: the joint stream has
-- 6 + 5 rows, and the first 6 come out unchanged.
def layer : nn.Builder (nn.Sequential [4, 6 + 5, 16] [4, 6 + 5, 16]) :=
  nn.transformerDecoderLayer
    { headCount := 2, headWidth := 8, feedForwardWidth := 32, activation := .relu }
    (sourceLength := 6) (targetLength := 5) (modelWidth := 16) (batchShape := [4])
```
-/
def transformerDecoderLayer {sourceLength targetLength modelWidth : Nat}
    (config : TransformerEncoderLayer.Config)
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sourceLength + targetLength, modelWidth])
      (batchShape ++ [sourceLength + targetLength, modelWidth])) :=
  let (projectionInitialization, outputInitialization) :=
    Layer.MultiheadAttention.initializations modelWidth (config.headCount * config.headWidth)
      config.weightInit? config.residualInit?
  let firstInitialization :=
    config.weightInit?.getD (.xavierUniform modelWidth config.feedForwardWidth)
  let secondInitialization :=
    (config.residualInit?.orElse fun _ => config.weightInit?).getD
      (.xavierUniform config.feedForwardWidth modelWidth)
  let attentionSeeds (continuation : Nat × Nat × Nat × Nat → Builder (Sequential
      (batchShape ++ [sourceLength + targetLength, modelWidth])
      (batchShape ++ [sourceLength + targetLength, modelWidth]))) :=
    withInitializationSeed projectionInitialization fun query =>
      withInitializationSeed projectionInitialization fun key =>
        withInitializationSeed projectionInitialization fun value =>
          withInitializationSeed outputInitialization fun output =>
            continuation (query, key, value, output)
  attentionSeeds fun selfAttention =>
    attentionSeeds fun crossAttention =>
      withInitializationSeed firstInitialization fun first =>
        withInitializationSeed secondInitialization fun second =>
          withInitializationSeed (if config.gatedFeedForward then firstInitialization else .zeros)
              fun gate =>
            withDropoutSeed config.dropout? fun selfOut =>
              withDropoutSeed config.dropout? fun crossOut =>
                withDropoutSeed config.dropout? fun feedForwardOut =>
                  withDropoutSeed config.attentionDropout? fun selfProbability =>
                    withDropoutSeed config.attentionDropout? fun crossProbability =>
                      withDropoutSeed config.feedForwardDropout? fun feedForwardHidden =>
                        pure <| Sequential.transformerDecoderLayer batchShape config
                          { selfAttention, crossAttention, feedForward := (first, second, gate)
                            dropout := (selfOut, crossOut, feedForwardOut, selfProbability,
                              crossProbability, feedForwardHidden) }
                          memoryMask

/--
Build a stack of `config.layerCount` Transformer decoder layers over the joint stream
(`nn.transformerDecoderLayer`), each drawing its own seeds and reading the same memory rows. Zero
layers give the identity, which still carries the layer check.
PyTorch analogue: `torch.nn.TransformerDecoder(layer, num_layers=config.layerCount)`.
-/
def transformerDecoder {sourceLength targetLength modelWidth : Nat}
    (config : TransformerEncoder.Config)
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none)
    (batchShape : Shape := []) :
    Builder (Sequential
      (batchShape ++ [sourceLength + targetLength, modelWidth])
      (batchShape ++ [sourceLength + targetLength, modelWidth])) :=
  let shape := batchShape ++ [sourceLength + targetLength, modelWidth]
  let rec
    /-- A stack of the given number of decoder layers, the identity for `0`. -/
    buildLayers : Nat → Builder (Sequential shape shape)
      | 0 => pure <| Sequential.id shape
      | remaining + 1 => do
          let current ← transformerDecoderLayer config.layer memoryMask batchShape
            (sourceLength := sourceLength) (targetLength := targetLength)
            (modelWidth := modelWidth)
          let rest ← buildLayers remaining
          pure <| compose current rest
  do
    let layers ← buildLayers config.layerCount
    pure <| Sequential.withValidation
      (config.layer.validateFor targetLength modelWidth) layers

/--
The encoder-decoder model on the joint stream `batchShape ++ [sourceLength + targetLength,
inputWidth]`, the source rows first: the source rows through `sourceEmbedding` and `encoder`, the
target rows through `targetEmbedding`, the encoded memory followed by the embedded target into
`decoder` (a stack of `nn.transformerDecoderLayer`s, or any model over the joint stream), and the
target rows of its output through `head`. The parameters are those of the source embedding, the
encoder, the target embedding, the decoder and the head, in this order.

For next-token training the target rows are the target shifted right by one position (a start
token first), and the head's rows are the logits of the target tokens.

Example:
```lean
-- Copy 6 tokens of a vocabulary of 10 (one-hot rows), with one encoder and one decoder layer.
def config : nn.TransformerEncoderLayer.Config :=
  { headCount := 2, headWidth := 8, feedForwardWidth := 32, activation := .relu }

def model : nn.Builder (nn.Sequential [4, 6 + 6, 10] [4, 6, 10]) := do
  let sourceEmbedding ← nn.linear 10 16 (batchShape := [4, 6])
  let encoder ← nn.transformerEncoder { layerCount := 1, layer := config }
    (sequenceLength := 6) (modelWidth := 16) (batchShape := [4])
  let targetEmbedding ← nn.linear 10 16 (batchShape := [4, 6])
  let decoder ← nn.transformerDecoder { layerCount := 1, layer := config }
    (sourceLength := 6) (targetLength := 6) (modelWidth := 16) (batchShape := [4])
  let head ← nn.linear 16 10 (batchShape := [4, 6])
  pure (nn.encoderDecoder [4] sourceEmbedding encoder targetEmbedding decoder head)
```
-/
def encoderDecoder (batchShape : Shape)
    {sourceLength targetLength inputWidth modelWidth outputWidth : Nat}
    (sourceEmbedding :
      Sequential (batchShape ++ [sourceLength, inputWidth])
        (batchShape ++ [sourceLength, modelWidth]))
    (encoder :
      Sequential (batchShape ++ [sourceLength, modelWidth])
        (batchShape ++ [sourceLength, modelWidth]))
    (targetEmbedding :
      Sequential (batchShape ++ [targetLength, inputWidth])
        (batchShape ++ [targetLength, modelWidth]))
    (decoder : Sequential (batchShape ++ [sourceLength + targetLength, modelWidth])
      (batchShape ++ [sourceLength + targetLength, modelWidth]))
    (head :
      Sequential (batchShape ++ [targetLength, modelWidth])
        (batchShape ++ [targetLength, outputWidth])) :
    Sequential (batchShape ++ [sourceLength + targetLength, inputWidth])
      (batchShape ++ [targetLength, outputWidth]) :=
  let source : Sequential (batchShape ++ [sourceLength + targetLength, inputWidth])
      (batchShape ++ [sourceLength, modelWidth]) :=
    compose (Sequential.fromLayer (Layer.sequenceRows batchShape 0 sourceLength (by omega)))
      (compose sourceEmbedding encoder)
  let target : Sequential (batchShape ++ [sourceLength + targetLength, inputWidth])
      (batchShape ++ [targetLength, modelWidth]) :=
    compose (Sequential.fromLayer (Layer.sequenceRows batchShape sourceLength targetLength
      (by omega))) targetEmbedding
  compose (concatBranches (batchShape := batchShape) (s := [modelWidth]) source target)
    (compose decoder
      (compose (Sequential.fromLayer (Layer.sequenceRows batchShape sourceLength targetLength
        (width := modelWidth) (by omega))) head))

end nn
end TorchLean

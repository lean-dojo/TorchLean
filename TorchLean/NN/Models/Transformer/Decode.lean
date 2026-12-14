/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Transformer
public import TorchLean.NN.Layer.Attention.Cache

/-!
# Cached decoding of Transformer stacks

Autoregressive decoding with a key-value cache for every causal stack of `TorchLean.Transformer`:
the decoder-only stack of `EncoderLayer`s under a causal mask (GPT, and LLaMA through its options,
as `nn.CausalTransformer` builds them) and the decoder of an encoder-decoder Transformer
(`DecoderLayer`, T5's decoder included).

`EncoderLayer.step` and `DecoderLayer.step` run a layer on `new` positions after `past` cached ones:
the normalizations and the feed-forward network act on the new rows only, since they act on each
position alone, and the self-attention is `MultiheadAttention.step`, which appends the new keys and
values to the layer's cache and attends with the causal mask rows of the new positions. A decoder
layer's cross-attention reads the memory's keys and values, computed once
(`MultiheadAttention.Cache.ofMemory`), through `MultiheadAttention.crossStep`. `Encoder.step` and
`Decoder.step` run the stack, each layer paired with its cache, and return the stack paired with
the grown caches, so one step's result is the next step's argument. `Encoder.emptyCaches` and
`Decoder.caches` pair the layers with empty caches (and the decoder's with the memory caches), and
the prompt is the first step (prefill).

Every option of the forward passes that a causal decoder uses is supported: post- and
pre-normalization, RMSNorm, any activation, gated feed-forward networks, projection biases,
grouped-query attention (each cache holds `keyValueHeads` heads), RoPE (tables of the new
positions), an additive position bias of the new rows (T5) and the score scale. Decoding is the
evaluation-mode network, without dropout.

PyTorch analogue: the `past_key_values` / `use_cache=True` path of Hugging Face's GPT-2, LLaMA and
T5 decoders.
-/

@[expose] public section

namespace TorchLean.Transformer

open TorchLean.Tensor Ops
open nn.Layer.MultiheadAttention (Cache)

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
variable {headCount modelWidth headWidth feedForwardWidth : Nat}

/--
`EncoderLayer.forward` under the causal mask for `new` positions after the `past` positions whose
keys and values `cache` holds, in evaluation mode, and the cache of all `past + new` positions. The
normalizations and the feed-forward network run on the new rows, and the self-attention is
`MultiheadAttention.step` with the RoPE tables `rope` of the new positions, the position bias rows
`positionBias` of the new positions and `scale`. The options are those of `EncoderLayer.forward`.
-/
def EncoderLayer.step {batch past new keyValueHeads : Nat}
    (layer : EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads)
    (cache : Cache (Ref (m := m) (α := α)) batch keyValueHeads past headWidth)
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (rope : Option (Ref (m := m) (α := α) [new, headWidth] ×
      Ref (m := m) (α := α) [new, headWidth]) := none)
    (positionBias : Option (Ref (m := m) (α := α) [headCount, new, past + new]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth] ×
      Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new) headWidth) := do
  let add (x y : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    Ops.apply (m := m) (α := α) (.add (s := [batch, new, modelWidth])) (x, y, ())
  let attention (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    nn.Layer.MultiheadAttention.step (m := m) (α := α) layer.selfAttention cache x rope
      positionBias scale
  let feedForward (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    layer.feedForward.forwardPositions activation x
  if normalizeFirst then
    let (attended, cache) ← attention (← norm rmsNorm layer.norm1Scale layer.norm1Bias input eps)
    let x ← add input attended
    let y ← add x (← feedForward (← norm rmsNorm layer.norm2Scale layer.norm2Bias x eps))
    pure (y, cache)
  else
    let (attended, cache) ← attention input
    let x ← norm rmsNorm layer.norm1Scale layer.norm1Bias (← add input attended) eps
    let y ← norm rmsNorm layer.norm2Scale layer.norm2Bias (← add x (← feedForward x)) eps
    pure (y, cache)

/--
`EncoderLayer.step` of every layer of `stack` in order, each with its own cache: the output rows
of the last layer and the stack with each layer's grown cache. Every layer receives the same
options, RoPE tables and position bias, as in `Encoder.forward`.
-/
def Encoder.step {batch past new keyValueHeads : Nat}
    (stack : List (EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth
      feedForwardWidth keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads past
        headWidth))
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (rope : Option (Ref (m := m) (α := α) [new, headWidth] ×
      Ref (m := m) (α := α) [new, headWidth]) := none)
    (positionBias : Option (Ref (m := m) (α := α) [headCount, new, past + new]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth] ×
      List (EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
        keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new)
          headWidth)) :=
  match stack with
  | [] => pure (input, [])
  | (layer, cache) :: rest => do
      let (x, cache) ← layer.step cache input normalizeFirst rmsNorm activation rope positionBias
        scale eps
      let (y, rest) ← Encoder.step rest x normalizeFirst rmsNorm activation rope positionBias
        scale eps
      pure (y, (layer, cache) :: rest)

/-- Every layer of `layers` paired with the empty cache, for `Encoder.step` from no positions. -/
def Encoder.emptyCaches {batch keyValueHeads : Nat}
    (layers : List (EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth
      feedForwardWidth keyValueHeads)) :
    m (List (EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads 0 headWidth)) :=
  layers.mapM fun layer => do
    pure (layer, ← Cache.empty (m := m) (α := α) batch keyValueHeads headWidth)

/--
`DecoderLayer.forward` under the causal target mask for `new` target positions after the `past`
positions whose self-attention keys and values `cache` holds, with the memory's cross-attention
keys and values `memory` (`Cache.ofMemory` of the layer's cross-attention), in evaluation mode,
and the grown self-attention cache. `memoryMask` holds the cross-attention mask rows of the new
positions, `positionBias` the self-attention bias rows and `rope` the RoPE tables of the new
positions. The options are those of `DecoderLayer.forward`.
-/
def DecoderLayer.step {batch past new memoryLength keyValueHeads : Nat}
    (layer : DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads)
    (cache : Cache (Ref (m := m) (α := α)) batch keyValueHeads past headWidth)
    (memory : Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth)
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (memoryMask : Option (Tensor Bool [new, memoryLength]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (positionBias : Option (Ref (m := m) (α := α) [headCount, new, past + new]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon)
    (rope : Option (Ref (m := m) (α := α) [new, headWidth] ×
      Ref (m := m) (α := α) [new, headWidth]) := none) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth] ×
      Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new) headWidth) := do
  let norm (scale : Ref (m := m) (α := α) [modelWidth])
      (bias : Option (Ref (m := m) (α := α) [modelWidth]))
      (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    norm (m := m) (α := α) rmsNorm scale bias x eps
  let add (x y : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    Ops.apply (m := m) (α := α) (.add (s := [batch, new, modelWidth])) (x, y, ())
  let selfAttention (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    nn.Layer.MultiheadAttention.step (m := m) (α := α) layer.selfAttention cache x rope
      positionBias scale
  let crossAttention (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    nn.Layer.MultiheadAttention.crossStep (m := m) (α := α) layer.crossAttention memory x
      memoryMask scale
  let feedForward (x : Ref (m := m) (α := α) [batch, new, modelWidth]) :=
    layer.feedForward.forwardPositions activation x
  if normalizeFirst then
    let (attended, cache) ← selfAttention (← norm layer.norm1Scale layer.norm1Bias input)
    let x ← add input attended
    let x ← add x (← crossAttention (← norm layer.norm2Scale layer.norm2Bias x))
    let y ← add x (← feedForward (← norm layer.norm3Scale layer.norm3Bias x))
    pure (y, cache)
  else
    let (attended, cache) ← selfAttention input
    let x ← norm layer.norm1Scale layer.norm1Bias (← add input attended)
    let x ← norm layer.norm2Scale layer.norm2Bias (← add x (← crossAttention x))
    let y ← norm layer.norm3Scale layer.norm3Bias (← add x (← feedForward x))
    pure (y, cache)

/--
`DecoderLayer.step` of every layer of `stack` in order, each with its self-attention cache and its
memory cache: the output rows of the last layer and the stack with the grown self-attention
caches. Every layer receives the same memory mask rows, options, position bias and `eps`, as in
`Decoder.forward`.
-/
def Decoder.step {batch past new memoryLength keyValueHeads : Nat}
    (stack : List (DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth
      feedForwardWidth keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads past
        headWidth × Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth))
    (input : Ref (m := m) (α := α) [batch, new, modelWidth])
    (memoryMask : Option (Tensor Bool [new, memoryLength]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (positionBias : Option (Ref (m := m) (α := α) [headCount, new, past + new]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon)
    (rope : Option (Ref (m := m) (α := α) [new, headWidth] ×
      Ref (m := m) (α := α) [new, headWidth]) := none) :
    m (Ref (m := m) (α := α) [batch, new, modelWidth] ×
      List (DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
        keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads (past + new) headWidth ×
        Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth)) :=
  match stack with
  | [] => pure (input, [])
  | (layer, cache, memory) :: rest => do
      let (x, cache) ← layer.step cache memory input memoryMask normalizeFirst rmsNorm activation
        positionBias scale eps rope
      let (y, rest) ← Decoder.step rest x memoryMask normalizeFirst rmsNorm activation
        positionBias scale eps rope
      pure (y, (layer, cache, memory) :: rest)

/-- Every layer of `layers` paired with the empty self-attention cache and the keys and values of
`memory` under its cross-attention (`Cache.ofMemory`), for `Decoder.step` from no positions. -/
def Decoder.caches {batch memoryLength keyValueHeads : Nat}
    (layers : List (DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth
      feedForwardWidth keyValueHeads))
    (memory : Ref (m := m) (α := α) [batch, memoryLength, modelWidth]) :
    m (List (DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads × Cache (Ref (m := m) (α := α)) batch keyValueHeads 0 headWidth ×
      Cache (Ref (m := m) (α := α)) batch keyValueHeads memoryLength headWidth)) :=
  layers.mapM fun layer => do
    let cache ← Cache.empty (m := m) (α := α) batch keyValueHeads headWidth
    pure (layer, cache, ← Cache.ofMemory (m := m) (α := α) layer.crossAttention memory)

end TorchLean.Transformer

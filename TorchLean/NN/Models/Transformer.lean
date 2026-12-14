/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer.Activation
public import TorchLean.NN.Layer.Attention
public import TorchLean.NN.Norm

/-!
# Transformer

An encoder layer runs two sublayers on the source stream, each inside a residual connection with
a normalization: self-attention over the source and a position-wise feed-forward network (FFN). A
decoder layer runs three on the target stream: self-attention over the target, cross-attention
from the target to the encoder output (the memory), and an FFN. `Transformer.Encoder.forward` and
`Transformer.Decoder.forward` stack layers, every decoder layer reading the same memory and masks,
and `Transformer.forward` joins an encoder stack to a decoder stack.

Each layer is written once, from registered operations over any `Ops` interpreter, on a record of
parameters `EncoderLayer T …` or `DecoderLayer T …` whose fields are `T`s of their shapes. With
`T := Ops.Ref` the eager tape differentiates and trains it on the CPU and on CUDA, and under the
pure interpreter `Ops Id α` it is the layer on tensors at every scalar type. The builder
`nn.transformerEncoderLayer` is one layer whose forward pass is `EncoderLayer.forward` of the
record in its state, so the specification, `Transformer.forward`, the trained encoder and T5
(`TorchLean.NN.Models.T5`) run the same program. An `nn.Sequential` has one input, and a decoder
also reads the memory, so the decoder is a function of its parameters and its two inputs rather
than a builder.

Sequence tensors have shape `(batch × length × modelWidth)`, and attention takes its softmax over
the last axis, the key axis. The source, the target and the memory may differ in length. In every
mask `true` allows an attention edge, so a mask is the negation of a Boolean `src_mask`,
`tgt_mask` or `memory_mask` of PyTorch. Causal masks are `TorchLean.Attention.causalMask` in
`TorchLean.Tensor.Layers.Attention`, and sinusoidal positional encodings are
`Tensor.sinusoidalPositionalEncoding` in `TorchLean.Tensor.Layers.PositionalEncoding`.

We wrote the forward passes from Vaswani et al. With the defaults each sublayer ends in
`LayerNorm(x + Sublayer(x))`, the post-norm of their Section 3.1, and the FFN is their eq. (2)
with ReLU. Those are the defaults of `torch.nn.TransformerEncoderLayer` and
`torch.nn.TransformerDecoderLayer` in PyTorch 2.8 (`norm_first=False`, `activation=relu`), and the
default normalization epsilon `eps := normalizationEpsilon = 1e-5` is their `layer_norm_eps`.
The options:

- `normalizeFirst := true` is their `norm_first=True`, `x + Sublayer(Norm(x))`;
- `rmsNorm := true` normalizes with RMSNorm (Zhang and Sennrich 2019), which subtracts no mean,
  and a record without norm biases has none;
- `activation` replaces the ReLU by any `Ops` function, and the FFN's `gateWeight` gates it
  (Shazeer 2020): `W₂ (activation(W₁ x) ⊙ W₃ x)`;
- every projection bias is optional, `none` for no bias;
- the encoder layer drops out, in training, the attention probabilities, the hidden FFN units and
  the two sublayer outputs before their residual additions, the four sites of PyTorch's layer, and
  the decoder layer the probabilities of both attentions, the hidden FFN units and its three
  sublayer outputs;
- `rope` rotates the queries and keys (RoPE), `positionBias` is added to the attention scores and
  `scale` replaces the score scale `1 / sqrt headWidth`, which T5 needs.

Where we differ from torch: the attention projections have no bias unless the record has them,
where `torch.nn.MultiheadAttention` defaults to `bias=True`, the head width is independent of the
model width, `Encoder.forward` and `Decoder.forward` apply no final normalization, and
`Transformer.forward` adds linear source and target embeddings and an output projection, which
`torch.nn.Transformer` leaves to the caller.

`nn.transformerDecoderLayer` and `nn.encoderDecoder` (`TorchLean.NN.Builder.EncoderDecoder`) make
the decoder a trainable `nn.Sequential` over a joint source-and-target stream, and
`TorchLean.NN.Models.Transformer.Decode` decodes every causal stack of these layers with a
key-value cache (`EncoderLayer.step`, `DecoderLayer.step`).

PyTorch analogy:
- `Transformer.EncoderLayer.forward` corresponds to `torch.nn.TransformerEncoderLayer`,
- `Transformer.Encoder.forward` corresponds to `torch.nn.TransformerEncoder` with `norm=None` in
  evaluation mode,
- `Transformer.DecoderLayer.forward` corresponds to `torch.nn.TransformerDecoderLayer` in
  evaluation mode,
- `Transformer.Decoder.forward` corresponds to `torch.nn.TransformerDecoder` with `norm=None`,
- `Transformer.forward` is `torch.nn.Transformer` between linear embeddings and an output
  projection, without the final LayerNorms.

References:
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez,
  Łukasz Kaiser, and Illia Polosukhin (2017), "Attention Is All You Need", NIPS 2017,
  arXiv:1706.03762, Sections 3.1 and 3.2.3, eq. (2).
- Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton (2016), "Layer Normalization",
  arXiv:1607.06450, Section 3, eq. (3).
- Biao Zhang and Rico Sennrich (2019), "Root Mean Square Layer Normalization", NeurIPS 2019,
  arXiv:1910.07467.
- Noam Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun (2016), "Deep Residual Learning for Image
  Recognition", CVPR 2016, arXiv:1512.03385, for the residual/skip-connection pattern.

PyTorch 2.8 docs:
- `torch.nn.TransformerEncoderLayer`:
  https://docs.pytorch.org/docs/2.8/generated/torch.nn.TransformerEncoderLayer.html
- `torch.nn.TransformerEncoder`:
  https://docs.pytorch.org/docs/2.8/generated/torch.nn.TransformerEncoder.html
- `torch.nn.TransformerDecoderLayer`:
  https://docs.pytorch.org/docs/2.8/generated/torch.nn.TransformerDecoderLayer.html
- `torch.nn.TransformerDecoder`:
  https://docs.pytorch.org/docs/2.8/generated/torch.nn.TransformerDecoder.html
- `torch.nn.Transformer`: https://docs.pytorch.org/docs/2.8/generated/torch.nn.Transformer.html
-/

@[expose] public section

namespace TorchLean.Transformer

open TorchLean.Tensor Ops

/--
Parameters of the position-wise feed-forward network of a Transformer layer, each a `T` of its
shape: the weight `(out × in)` and optional bias of the first affine map, of the optional gate and
of the second affine map. `gateBias` is read only with a `gateWeight`.

PyTorch analogue: the `linear1` and `linear2` submodules of `torch.nn.TransformerEncoderLayer`;
the gate is the `wi_1` of T5 v1.1 and the `w3` of LLaMA.
-/
structure FeedForward (T : Shape → Type) (modelWidth feedForwardWidth : Nat) where
  /-- Weight of the first affine map (`modelWidth -> feedForwardWidth`). -/
  linear1Weight : T [feedForwardWidth, modelWidth]
  /-- Bias of the first affine map. -/
  linear1Bias : Option (T [feedForwardWidth]) := none
  /-- Weight of the gate (`modelWidth -> feedForwardWidth`), `none` for an ungated network. -/
  gateWeight : Option (T [feedForwardWidth, modelWidth]) := none
  /-- Bias of the gate. -/
  gateBias : Option (T [feedForwardWidth]) := none
  /-- Weight of the second affine map (`feedForwardWidth -> modelWidth`). -/
  linear2Weight : T [modelWidth, feedForwardWidth]
  /-- Bias of the second affine map. -/
  linear2Bias : Option (T [modelWidth]) := none

/--
Parameters of one Transformer encoder layer, each a `T` of its shape: the self-attention over the
source, the feed-forward network, and the scale and optional bias of the normalization of each of
the two sublayers.

PyTorch analogue: the `self_attn`, `linear1`, `linear2`, `norm1` and `norm2` submodules of
`torch.nn.TransformerEncoderLayer`.
-/
structure EncoderLayer (T : Shape → Type) (headCount modelWidth headWidth feedForwardWidth : Nat)
    (keyValueHeads : Nat := headCount) where
  /-- Self-attention over the source stream, with `keyValueHeads` key and value heads. -/
  selfAttention : nn.Layer.MultiheadAttention.Parameters T modelWidth headCount headWidth
    keyValueHeads
  /-- Feed-forward network. -/
  feedForward : FeedForward T modelWidth feedForwardWidth
  /-- Scale of the normalization of the self-attention sublayer. -/
  norm1Scale : T [modelWidth]
  /-- Bias of the normalization of the self-attention sublayer. -/
  norm1Bias : Option (T [modelWidth]) := none
  /-- Scale of the normalization of the feed-forward sublayer. -/
  norm2Scale : T [modelWidth]
  /-- Bias of the normalization of the feed-forward sublayer. -/
  norm2Bias : Option (T [modelWidth]) := none

/--
Parameters of one Transformer decoder layer, each a `T` of its shape: the self-attention over the
target, the cross-attention to the memory (whose query projection reads the target stream and
whose key and value projections read the memory), the feed-forward network, and the scale and
optional bias of the normalization of each of the three sublayers.

PyTorch analogue: the `self_attn`, `multihead_attn`, `linear1`, `linear2`, `norm1`, `norm2` and
`norm3` submodules of `torch.nn.TransformerDecoderLayer`.
-/
structure DecoderLayer (T : Shape → Type) (headCount modelWidth headWidth feedForwardWidth : Nat)
    (keyValueHeads : Nat := headCount) where
  /-- Self-attention over the target stream, with `keyValueHeads` key and value heads. -/
  selfAttention : nn.Layer.MultiheadAttention.Parameters T modelWidth headCount headWidth
    keyValueHeads
  /-- Cross-attention from the target stream to the memory, with `keyValueHeads` key and value
  heads. -/
  crossAttention : nn.Layer.MultiheadAttention.Parameters T modelWidth headCount headWidth
    keyValueHeads
  /-- Feed-forward network. -/
  feedForward : FeedForward T modelWidth feedForwardWidth
  /-- Scale of the normalization of the self-attention sublayer. -/
  norm1Scale : T [modelWidth]
  /-- Bias of the normalization of the self-attention sublayer. -/
  norm1Bias : Option (T [modelWidth]) := none
  /-- Scale of the normalization of the cross-attention sublayer. -/
  norm2Scale : T [modelWidth]
  /-- Bias of the normalization of the cross-attention sublayer. -/
  norm2Bias : Option (T [modelWidth]) := none
  /-- Scale of the normalization of the feed-forward sublayer. -/
  norm3Scale : T [modelWidth]
  /-- Bias of the normalization of the feed-forward sublayer. -/
  norm3Bias : Option (T [modelWidth]) := none

/-- The shapes of the parameters of a decoder layer with every bias and without a gate: the
query, key, value and output weights of the self-attention and of the cross-attention, the weight
and bias of the two affine maps of the feed-forward network, and the scale and bias of the three
normalizations. -/
abbrev DecoderLayer.shapes (headCount modelWidth headWidth feedForwardWidth : Nat) : List Shape :=
  [[headCount * headWidth, modelWidth], [headCount * headWidth, modelWidth],
    [headCount * headWidth, modelWidth], [modelWidth, headCount * headWidth],
    [headCount * headWidth, modelWidth], [headCount * headWidth, modelWidth],
    [headCount * headWidth, modelWidth], [modelWidth, headCount * headWidth],
    [feedForwardWidth, modelWidth], [feedForwardWidth], [modelWidth, feedForwardWidth],
    [modelWidth], [modelWidth], [modelWidth], [modelWidth], [modelWidth], [modelWidth],
    [modelWidth]]

variable {headCount modelWidth headWidth feedForwardWidth : Nat}

/-- The decoder layer with the parameters `ps`, in the order of `DecoderLayer.shapes`. -/
def DecoderLayer.ofPack {T : Shape → Type}
    (ps : Pack T (DecoderLayer.shapes headCount modelWidth headWidth feedForwardWidth)) :
    DecoderLayer T headCount modelWidth headWidth feedForwardWidth :=
  match ps with
  | .cons sq (.cons sk (.cons sv (.cons so (.cons cq (.cons ck (.cons cv (.cons co
      (.cons w1 (.cons b1 (.cons w2 (.cons b2
        (.cons s1 (.cons c1 (.cons s2 (.cons c2 (.cons s3 (.cons c3 .nil))))))))))))))))) =>
      { selfAttention :=
          { queryWeight := sq, keyWeight := sk, valueWeight := sv, outputWeight := so }
        crossAttention :=
          { queryWeight := cq, keyWeight := ck, valueWeight := cv, outputWeight := co }
        feedForward :=
          { linear1Weight := w1, linear1Bias := some b1, linear2Weight := w2,
            linear2Bias := some b2 }
        norm1Scale := s1, norm1Bias := some c1, norm2Scale := s2, norm2Bias := some c2
        norm3Scale := s3, norm3Bias := some c3 }

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/--
The normalization of a Transformer sublayer over the last axis of `x`: LayerNorm with `scale` and
`bias`, zero when it is `none`, or with `rmsNorm` RMSNorm with `scale` and then `bias` when there
is one. Both add the epsilon `eps`, by default `normalizationEpsilon = 1e-5`, PyTorch's
`layer_norm_eps`.
-/
def norm {batch length : Nat} (rmsNorm : Bool)
    (scale : Ref (m := m) (α := α) [modelWidth])
    (bias : Option (Ref (m := m) (α := α) [modelWidth]))
    (x : Ref (m := m) (α := α) [batch, length, modelWidth]) (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, length, modelWidth]) := do
  if rmsNorm then
    let y : Ref (m := m) (α := α) [batch, length, modelWidth] ←
      nn.functional.rmsNorm (m := m) (α := α) (leading := [batch, length])
        (normalized := [modelWidth]) x scale eps
    match bias with
    | none => pure y
    | some bias => nn.functional.add (m := m) (α := α) y bias
  else
    let bias ← match bias with
      | none => Ops.const (m := m) (α := α) (Tensor.zeros [modelWidth])
      | some bias => pure bias
    nn.functional.layerNorm (m := m) (α := α) (leading := [batch, length]) x scale bias eps

/--
Forward pass of the feed-forward network on the rows of `x`: `W₂ h + b₂` of the hidden units
`h = activation(W₁ x + b₁)`, or with a gate `h = activation(W₁ x + b₁) ⊙ (W₃ x + b₃)`. With
`dropout? = some p` in `training` the hidden units are dropped out under `seed`
(`nn.functional.dropout`) before the second map.

Each affine map is one `Op.linear` at the leading shape `[rows]` (`nn.functional.linear`, the op
of `nn.linear`): `W x + b` on every row, with the weight in the layout `[outputWidth, inputWidth]`
and a zero bias for a map without one.
-/
def FeedForward.forward {rows : Nat}
    (feedForward : FeedForward (Ref (m := m) (α := α)) modelWidth feedForwardWidth)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s))
    (x : Ref (m := m) (α := α) [rows, modelWidth])
    (dropout? : Option Float := none) (seed : Nat := 0) (training : Bool := false) :
    m (Ref (m := m) (α := α) [rows, modelWidth]) := do
  let affine {inputWidth outputWidth : Nat}
      (weight : Ref (m := m) (α := α) [outputWidth, inputWidth])
      (bias : Option (Ref (m := m) (α := α) [outputWidth]))
      (x : Ref (m := m) (α := α) [rows, inputWidth]) :
      m (Ref (m := m) (α := α) [rows, outputWidth]) :=
    nn.functional.linear (m := m) (α := α) (leadingShape := [rows]) x weight bias
  let hidden ← activation (← affine feedForward.linear1Weight feedForward.linear1Bias x)
  let hidden ← match feedForward.gateWeight with
    | none => pure hidden
    | some gateWeight => do
        let gate ← affine gateWeight feedForward.gateBias x
        Ops.apply (m := m) (α := α) (.mul (s := [rows, feedForwardWidth])) (hidden, gate, ())
  let hidden ← match dropout? with
    | none => pure hidden
    | some p => nn.functional.dropout (m := m) (α := α) hidden p seed training
  affine feedForward.linear2Weight feedForward.linear2Bias hidden

/-- `FeedForward.forward` on every position of a `(batch × length × modelWidth)` stream, whose
positions are the rows. -/
def FeedForward.forwardPositions {batch length : Nat}
    (feedForward : FeedForward (Ref (m := m) (α := α)) modelWidth feedForwardWidth)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s))
    (x : Ref (m := m) (α := α) [batch, length, modelWidth])
    (dropout? : Option Float := none) (seed : Nat := 0) (training : Bool := false) :
    m (Ref (m := m) (α := α) [batch, length, modelWidth]) := do
  let rows ← Ops.apply (m := m) (α := α)
    (.reshape (s := [batch, length, modelWidth]) (t := [batch * length, modelWidth])
      (by simp [Nat.mul_assoc])) (x, ())
  let y ← feedForward.forward activation rows dropout? seed training
  Ops.apply (m := m) (α := α)
    (.reshape (s := [batch * length, modelWidth]) (t := [batch, length, modelWidth])
      (by simp [Nat.mul_assoc])) (y, ())

/--
Forward pass of an encoder layer on the source `source : (batch × length × modelWidth)`, of any
length.

`mask` masks self-attention, and `none` leaves it unmasked. With the default
`normalizeFirst := false` each sublayer is `Norm(x + Sublayer(x))`, and with `true` it is
`x + Sublayer(Norm(x))`; `Norm` is LayerNorm, or with `rmsNorm` RMSNorm (`Transformer.norm`).
`activation` acts between the two affine maps of the feed-forward network, ReLU by default. Under
`Ops Id α` every tensor function `f` that keeps shapes is the activation `fun x => pure (f x)`, and
the builder passes `Activation.Kind.forward` of its configuration.

In `training` the layer drops out, each under its own seed and in this order of random draws: the
attention probabilities with `attentionDropout?`, the attention output with `dropout?`, the hidden
feed-forward units with `feedForwardDropout?` and the feed-forward output with `dropout?`. Out of
training, and with `none`, there is no dropout.

`rope` holds the RoPE cosine and sine tables of the positions, `positionBias` is added to the
attention scores of every head and batch row, and `scale` replaces the score scale
`1 / sqrt headWidth` (`MultiheadAttention.selfAttention`). `eps` is the epsilon of both
normalizations.
-/
def EncoderLayer.forward {batch length keyValueHeads : Nat}
    (layer : EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads)
    (source : Ref (m := m) (α := α) [batch, length, modelWidth])
    (mask : Option (Tensor Bool [length, length]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (training : Bool := false)
    (dropout? attentionDropout? feedForwardDropout? : Option Float := none)
    (attentionDropoutSeed feedForwardDropoutSeed attentionProbabilityDropoutSeed
      feedForwardHiddenDropoutSeed : Nat := 0)
    (rope : Option (Ref (m := m) (α := α) [length, headWidth] ×
      Ref (m := m) (α := α) [length, headWidth]) := none)
    (positionBias : Option (Ref (m := m) (α := α) [headCount, length, length]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, length, modelWidth]) := do
  let add (x y : Ref (m := m) (α := α) [batch, length, modelWidth]) :=
    Ops.apply (m := m) (α := α) (.add (s := [batch, length, modelWidth])) (x, y, ())
  let outputDropout (seed : Nat) (y : Ref (m := m) (α := α) [batch, length, modelWidth]) :=
    match dropout? with
    | none => pure y
    | some p => nn.functional.dropout (m := m) (α := α) y p seed training
  let selfAttention (x : Ref (m := m) (α := α) [batch, length, modelWidth]) := do
    outputDropout attentionDropoutSeed (← nn.Layer.MultiheadAttention.selfAttention (m := m)
      (α := α) layer.selfAttention attentionDropout? x mask attentionProbabilityDropoutSeed training
      (rope := rope) (scoreBias := positionBias) (scale := scale))
  let feedForward (x : Ref (m := m) (α := α) [batch, length, modelWidth]) := do
    outputDropout feedForwardDropoutSeed (← layer.feedForward.forwardPositions activation x
      feedForwardDropout? feedForwardHiddenDropoutSeed training)
  if normalizeFirst then
    let x ← add source
      (← selfAttention (← norm rmsNorm layer.norm1Scale layer.norm1Bias source eps))
    add x (← feedForward (← norm rmsNorm layer.norm2Scale layer.norm2Bias x eps))
  else
    let x ← norm rmsNorm layer.norm1Scale layer.norm1Bias
      (← add source (← selfAttention source)) eps
    norm rmsNorm layer.norm2Scale layer.norm2Bias (← add x (← feedForward x)) eps

/--
Transformer encoder: `EncoderLayer.forward` of the `layers` in order, a left fold, in evaluation
mode. Every layer receives the same mask, options, RoPE tables, position bias and `eps`. No layers
return the source.

PyTorch analogue: `torch.nn.TransformerEncoder` with `norm=None`.
-/
def Encoder.forward {batch length keyValueHeads : Nat}
    (layers : List
      (EncoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
        keyValueHeads))
    (source : Ref (m := m) (α := α) [batch, length, modelWidth])
    (mask : Option (Tensor Bool [length, length]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (rope : Option (Ref (m := m) (α := α) [length, headWidth] ×
      Ref (m := m) (α := α) [length, headWidth]) := none)
    (positionBias : Option (Ref (m := m) (α := α) [headCount, length, length]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, length, modelWidth]) :=
  layers.foldlM (fun x layer =>
    layer.forward x mask normalizeFirst rmsNorm activation (rope := rope)
      (positionBias := positionBias) (scale := scale) (eps := eps)) source

/--
Forward pass of a decoder layer on the target `target : (batch × targetLength × modelWidth)` with
the memory `memory : (batch × memoryLength × modelWidth)`.

`targetMask` masks self-attention and `memoryMask` masks cross-attention, and `none` leaves an
attention unmasked. With `targetMask := some (causalMask targetLength)`, position `i` reads only
target positions `0, ..., i`, as autoregressive decoding needs, while cross-attention reads the
whole memory unless `memoryMask` restricts it. With the default `normalizeFirst := false` each
sublayer is `Norm(x + Sublayer(x))`, and with `true` it is `x + Sublayer(Norm(x))`; `Norm` is
LayerNorm, or with `rmsNorm` RMSNorm. `activation` acts between the two affine maps of the
feed-forward network, ReLU by default. `positionBias` is added to the self-attention scores,
`rope` holds the RoPE tables of the target positions for the self-attention's queries and keys,
`scale` replaces the score scale of both attentions, and `eps` is the epsilon of the three
normalizations. Both attentions have `keyValueHeads` key and value heads.

In `training` the layer drops out, each under its own seed, the probabilities of both attentions
with `attentionDropout?`, the three sublayer outputs before their residual additions with
`dropout?` and the hidden feed-forward units with `feedForwardDropout?`, the dropout sites of
`torch.nn.TransformerDecoderLayer` (its `dropout1`, `dropout2`, `dropout3`, the dropout inside
both attentions and the feed-forward `dropout`). Out of training, and with `none`, there is no
dropout.
-/
def DecoderLayer.forward {batch targetLength memoryLength keyValueHeads : Nat}
    (layer : DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
      keyValueHeads)
    (target : Ref (m := m) (α := α) [batch, targetLength, modelWidth])
    (memory : Ref (m := m) (α := α) [batch, memoryLength, modelWidth])
    (targetMask : Option (Tensor Bool [targetLength, targetLength]) := none)
    (memoryMask : Option (Tensor Bool [targetLength, memoryLength]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (positionBias : Option (Ref (m := m) (α := α) [headCount, targetLength, targetLength]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon) (training : Bool := false)
    (dropout? attentionDropout? feedForwardDropout? : Option Float := none)
    (selfAttentionDropoutSeed crossAttentionDropoutSeed feedForwardDropoutSeed
      selfProbabilityDropoutSeed crossProbabilityDropoutSeed feedForwardHiddenDropoutSeed : Nat :=
      0)
    (rope : Option (Ref (m := m) (α := α) [targetLength, headWidth] ×
      Ref (m := m) (α := α) [targetLength, headWidth]) := none) :
    m (Ref (m := m) (α := α) [batch, targetLength, modelWidth]) := do
  let outputDropout (seed : Nat) (y : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) :=
    match dropout? with
    | none => pure y
    | some p => nn.functional.dropout (m := m) (α := α) y p seed training
  let norm (scale : Ref (m := m) (α := α) [modelWidth])
      (bias : Option (Ref (m := m) (α := α) [modelWidth]))
      (x : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) :=
    norm (m := m) (α := α) rmsNorm scale bias x eps
  let add (x y : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) :=
    Ops.apply (m := m) (α := α) (.add (s := [batch, targetLength, modelWidth])) (x, y, ())
  let selfAttention (x : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) := do
    outputDropout selfAttentionDropoutSeed (← nn.Layer.MultiheadAttention.selfAttention (m := m)
      (α := α) layer.selfAttention attentionDropout? x targetMask selfProbabilityDropoutSeed
      training (rope := rope) (scoreBias := positionBias) (scale := scale))
  let crossAttention (x : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) := do
    let p := layer.crossAttention
    outputDropout crossAttentionDropoutSeed (← nn.Layer.MultiheadAttention.forward (m := m)
      (α := α) p.queryWeight p.keyWeight p.valueWeight p.outputWeight p.queryBias p.keyBias
      p.valueBias p.outputBias attentionDropout? x memory memoryMask crossProbabilityDropoutSeed
      training (scale := scale) (hGroups := p.groups))
  let feedForward (x : Ref (m := m) (α := α) [batch, targetLength, modelWidth]) := do
    outputDropout feedForwardDropoutSeed (← layer.feedForward.forwardPositions activation x
      feedForwardDropout? feedForwardHiddenDropoutSeed training)
  if normalizeFirst then
    let x ← add target (← selfAttention (← norm layer.norm1Scale layer.norm1Bias target))
    let x ← add x (← crossAttention (← norm layer.norm2Scale layer.norm2Bias x))
    add x (← feedForward (← norm layer.norm3Scale layer.norm3Bias x))
  else
    let x ← norm layer.norm1Scale layer.norm1Bias (← add target (← selfAttention target))
    let x ← norm layer.norm2Scale layer.norm2Bias (← add x (← crossAttention x))
    norm layer.norm3Scale layer.norm3Bias (← add x (← feedForward x))

/--
Transformer decoder: `DecoderLayer.forward` of the `layers` in order, a left fold.

Every layer reads the same memory and receives the same masks, options, position bias, RoPE
tables and `eps`. A causal target mask must reach the whole stack: unmasked self-attention in any
layer would let later target positions enter the earlier residual streams. No layers return the
target.

PyTorch analogue: `torch.nn.TransformerDecoder` with `norm=None`.
-/
def Decoder.forward {batch targetLength memoryLength keyValueHeads : Nat}
    (layers : List
      (DecoderLayer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth
        keyValueHeads))
    (target : Ref (m := m) (α := α) [batch, targetLength, modelWidth])
    (memory : Ref (m := m) (α := α) [batch, memoryLength, modelWidth])
    (targetMask : Option (Tensor Bool [targetLength, targetLength]) := none)
    (memoryMask : Option (Tensor Bool [targetLength, memoryLength]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (positionBias : Option (Ref (m := m) (α := α) [headCount, targetLength, targetLength]) := none)
    (scale : Option α := none) (eps : α := normalizationEpsilon)
    (rope : Option (Ref (m := m) (α := α) [targetLength, headWidth] ×
      Ref (m := m) (α := α) [targetLength, headWidth]) := none) :
    m (Ref (m := m) (α := α) [batch, targetLength, modelWidth]) :=
  layers.foldlM (fun x layer =>
    layer.forward x memory targetMask memoryMask normalizeFirst rmsNorm activation
      positionBias scale eps (rope := rope)) target

end TorchLean.Transformer

namespace TorchLean

open TorchLean.Tensor Ops

/--
Encoder-decoder Transformer, each parameter a `T` of its shape: the encoder and decoder layers,
the linear embeddings of the source and the target, and a linear output projection.

PyTorch analogue: `torch.nn.Transformer` with `num_encoder_layers := encoder.length` and
`num_decoder_layers := decoder.length`, without its final LayerNorms, between embeddings and an
output projection that the caller of `torch.nn.Transformer` supplies.
-/
structure Transformer (T : Shape → Type) (headCount modelWidth headWidth feedForwardWidth : Nat)
    where
  /-- Encoder layers. -/
  encoder : List (Transformer.EncoderLayer T headCount modelWidth headWidth feedForwardWidth)
  /-- Decoder layers. -/
  decoder : List (Transformer.DecoderLayer T headCount modelWidth headWidth feedForwardWidth)
  /-- Embedding of the source features, `x W`. -/
  inputEmbedding : T [modelWidth, modelWidth]
  /-- Embedding of the target features, `x W`. -/
  outputEmbedding : T [modelWidth, modelWidth]
  /-- Projection of the decoder output, `x W`. -/
  outputProjection : T [modelWidth, modelWidth]

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
variable {headCount modelWidth headWidth feedForwardWidth : Nat}

/--
Forward pass of `Transformer`: embed the source and run the encoder stack with `sourceMask`
(`Transformer.Encoder.forward`), embed the target and run the decoder stack
(`Transformer.Decoder.forward`) with cross-attention to the encoder output, then apply
`outputProjection`.

Every decoder layer receives `targetMask` and `memoryMask`, and every layer of both stacks the
same `normalizeFirst`, `rmsNorm`, `activation` and normalization epsilon `eps`. With
`sourceMask := none` source encoding is bidirectional. For next-token prediction, supply shifted
target inputs and `targetMask := some (causalMask targetLength)`, which lets each position attend
to its own input token and blocks the later ones.
-/
def Transformer.forward {batch sourceLength targetLength : Nat}
    (transformer :
      Transformer (Ref (m := m) (α := α)) headCount modelWidth headWidth feedForwardWidth)
    (source : Ref (m := m) (α := α) [batch, sourceLength, modelWidth])
    (target : Ref (m := m) (α := α) [batch, targetLength, modelWidth])
    (sourceMask : Option (Tensor Bool [sourceLength, sourceLength]) := none)
    (targetMask : Option (Tensor Bool [targetLength, targetLength]) := none)
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none)
    (normalizeFirst : Bool := false) (rmsNorm : Bool := false)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (eps : α := normalizationEpsilon) :
    m (Ref (m := m) (α := α) [batch, targetLength, modelWidth]) := do
  let project {length : Nat} (x : Ref (m := m) (α := α) [batch, length, modelWidth])
      (weight : Ref (m := m) (α := α) [modelWidth, modelWidth]) :
      m (Ref (m := m) (α := α) [batch, length, modelWidth]) :=
    Ops.apply (m := m) (α := α)
      (.matmul (batchA := [batch]) (batchB := []) (batch := [batch]) (m := length)
        (n := modelWidth) (p := modelWidth) false false (fun h => nomatch h) (fun h => nomatch h)
        Shape.BroadcastTo.proof Shape.BroadcastTo.proof) (x, weight, ())
  let memory ← Transformer.Encoder.forward transformer.encoder
    (← project source transformer.inputEmbedding) sourceMask normalizeFirst rmsNorm activation
    (eps := eps)
  let decoded ← Transformer.Decoder.forward transformer.decoder
    (← project target transformer.outputEmbedding) memory targetMask memoryMask normalizeFirst
    rmsNorm activation (eps := eps)
  project decoded transformer.outputProjection

end TorchLean

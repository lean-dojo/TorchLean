/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Transformer

/-!
# T5

T5 (Raffel et al. 2020) is an encoder-decoder Transformer on token ids. `T5.forward` runs the
encoder and decoder layers of `TorchLean.NN.Models.Transformer`, `Transformer.Encoder.forward` and
`Transformer.Decoder.forward`, with the options that make them T5's:

- pre-norm sublayers (`normalizeFirst := true`) normalized by RMSNorm without bias or centering
  (`rmsNorm := true`, records without norm biases), with epsilon `10⁻⁶`;
- attention and feed-forward maps without biases (records without them);
- attention scores without the scale `1 / sqrt headWidth` (`scale := some 1`), plus a relative
  position bias: one learned scalar per head and bucket of the key position minus the query
  position (`relativePositionBucket`), computed once per stack and added in every layer of it,
  bidirectional in the encoder and causal in the decoder, none in cross-attention;
- the feed-forward network with ReLU (T5 v1.0), or with a gate and GELU (v1.1, the layers'
  `gateWeight` and `activation`);
- one token embedding table shared by the encoder input, the decoder input and, without an
  `lmHead`, the output head, whose input is then scaled by `modelWidth^(-1/2)`;
- a final RMSNorm after each stack.

There are no absolute positional encodings: attention sees positions only through the bias.

The decoder self-attention is causal. `sourceMask` and `memoryMask` are the padding masks of the
encoder and the cross-attention, shared by the batch; `true` allows an edge.

`TorchLeanTest.Models.T5` checks the buckets against those of the Hugging Face implementation,
the forward pass against `transformers.T5ForConditionalGeneration` in binary64 with its binary32
casts of the RMSNorm statistics and the softmax removed (`scripts/checks/t5_reference.py`), the
tape gradients against central differences, and trains T5 on the CPU and on CUDA.

Where we differ from the reference implementations (Raffel et al.'s TensorFlow code and the
Hugging Face `transformers` port):

- `relativePositionBucket` is exact: the logarithmic bucket of a distance `n ≥ e` is the largest
  `k` with `(maxDistance / e)^k ≤ (n / e)^(half - e)`, decided in integers, where the reference
  rounds `log(n / e) / log(maxDistance / e) · (half - e)` in binary32 and truncates. They differ
  where that quotient is an integer that binary32 rounds below: with 17 causal buckets and
  `maxDistance = 27`, at distance 18 the quotient is exactly 6, since `(18 / 8)^9 = (27 / 8)^6`,
  and `transformers` gives bucket 13 where we give 14. Over 4 to 40 buckets, maximum distances up
  to 259 and distances up to 1200 there are five such points, none at T5's 32 buckets and 128.
- The forward pass is evaluation mode: no dropout.
- Padding masks are shared by the batch rows rather than given per row.
- Every step runs in the model's scalar. `transformers` computes the RMSNorm statistics and the
  softmax in binary32 even in a binary64 model, which at the test's parameters moves the logits by
  up to `2.5e-8`.

References:
- Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi
  Zhou, Wei Li, and Peter J. Liu (2020), "Exploring the Limits of Transfer Learning with a Unified
  Text-to-Text Transformer", JMLR 21(140), Sections 2.1 and 3.1.
- Noam Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202, for T5 v1.1.
- Hugging Face `transformers`, `models/t5/modeling_t5.py`: `T5Attention._relative_position_bucket`,
  `T5Attention.compute_bias`, `T5LayerNorm` and `T5ForConditionalGeneration.forward`.
-/

@[expose] public section

namespace TorchLean.T5

open TorchLean.Tensor Ops

/-- The logarithmic bucket of the distance `distance ≥ exact` among `logarithmic` buckets up to
`maxDistance`, before the `exact` small buckets are added: the number of `k` in
`1, ..., logarithmic - 1` with `maxDistance^k · exact^logarithmic ≤ distance^logarithmic · exact^k`,
that is `(maxDistance / exact)^k ≤ (distance / exact)^logarithmic`. For `exact < maxDistance` it is
`⌊logarithmic · log(distance / exact) / log(maxDistance / exact)⌋` capped at `logarithmic - 1`. -/
def relativePositionBucket.logarithmicBucket (exact logarithmic maxDistance distance : Nat) : Nat :=
  ((List.range (logarithmic - 1)).filter fun k =>
    maxDistance ^ (k + 1) * exact ^ logarithmic ≤ distance ^ logarithmic * exact ^ (k + 1)).length

theorem relativePositionBucket.logarithmicBucket_le (exact logarithmic maxDistance distance : Nat) :
    logarithmicBucket exact logarithmic maxDistance distance ≤ logarithmic - 1 :=
  (List.length_filter_le _ _).trans_eq (List.length_range ..)

/--
The bucket of the relative position `relativePosition`, the key position minus the query
position, among `bucketCount` buckets.

With `bidirectional` the first half of the buckets holds the positions `≤ 0` and the second half
those `> 0`, each by its distance `|relativePosition|`; without it all the buckets hold the
positions `≤ 0` by their distance, and positive ones are distance `0`. Of the `half` buckets of a
side, the first `exact = half / 2` hold the distances `0, ..., exact - 1` one each, and the rest
the larger distances in buckets logarithmic in the distance up to `maxDistance`, where the last
bucket also holds every farther distance (`logarithmicBucket`).

PyTorch analogue: `T5Attention._relative_position_bucket` of Hugging Face `transformers`, with
`num_buckets := bucketCount` and `max_distance := maxDistance`, computed exactly.
-/
def relativePositionBucket (relativePosition : Int) (bidirectional : Bool := true)
    (bucketCount : Nat := 32) (maxDistance : Nat := 128) : Nat :=
  let half := if bidirectional then bucketCount / 2 else bucketCount
  let offset := if bidirectional ∧ 0 < relativePosition then half else 0
  let distance := if bidirectional then relativePosition.natAbs else (-relativePosition).toNat
  let exact := half / 2
  offset + if distance < exact then distance else
    exact + relativePositionBucket.logarithmicBucket exact (half - exact) maxDistance distance

/-- Every bucket is below `bucketCount`. -/
theorem relativePositionBucket_lt (relativePosition : Int) (bidirectional : Bool)
    {bucketCount : Nat} (maxDistance : Nat) (hBuckets : 0 < bucketCount) :
    relativePositionBucket relativePosition bidirectional bucketCount maxDistance <
      bucketCount := by
  cases bidirectional
  · have := relativePositionBucket.logarithmicBucket_le (bucketCount / 2)
      (bucketCount - bucketCount / 2) maxDistance (-relativePosition).toNat
    simp only [relativePositionBucket, Bool.false_eq_true, ↓reduceIte, false_and]
    split <;> omega
  · have := relativePositionBucket.logarithmicBucket_le (bucketCount / 2 / 2)
      (bucketCount / 2 - bucketCount / 2 / 2) maxDistance relativePosition.natAbs
    simp only [relativePositionBucket, ↓reduceIte, true_and]
    split <;> split <;> omega

/-- The bucket of key `j` for query `i`, `relativePositionBucket (j - i)`, at every query of
`queryLength` and key of `keyLength` (`relativePositionBuckets_get2`). The bucket depends on
`j - i` alone, so the buckets are formed once per relative position, `byOffset[d]` the bucket of
`d - queryLength` for `d < queryLength + keyLength`, and entry `[i, j]` reads
`byOffset[j + queryLength - i]`.

PyTorch analogue: the `relative_position_bucket` of `T5Attention.compute_bias`. -/
def relativePositionBuckets (queryLength keyLength : Nat) (bidirectional : Bool)
    {bucketCount : Nat} (maxDistance : Nat) (hBuckets : 0 < bucketCount) :
    Tensor (Fin bucketCount) [queryLength, keyLength] :=
  let byOffset : Array (Fin bucketCount) := Array.ofFn (n := queryLength + keyLength) fun d =>
    ⟨relativePositionBucket ((d.1 : Int) - queryLength) bidirectional bucketCount maxDistance,
      relativePositionBucket_lt _ _ _ hBuckets⟩
  have hsize : byOffset.size = queryLength + keyLength := Array.size_ofFn
  Tensor.stackLeading fun i => Tensor.stackLeading fun j =>
    Tensor.scalar (byOffset[j.1 + queryLength - i.1]'(by have := i.2; have := j.2; omega))

/-- Entry `[i, j]` of `relativePositionBuckets` is the bucket of `j - i`. -/
theorem relativePositionBuckets_get2 (queryLength keyLength : Nat) (bidirectional : Bool)
    {bucketCount : Nat} (maxDistance : Nat) (hBuckets : 0 < bucketCount)
    (i : Fin queryLength) (j : Fin keyLength) :
    (Tensor.get2 (relativePositionBuckets queryLength keyLength bidirectional maxDistance
        hBuckets) i j).1 =
      relativePositionBucket ((j.1 : Int) - i.1) bidirectional bucketCount maxDistance := by
  have := i.2
  simp only [relativePositionBuckets, Tensor.get2_stackLeading, Array.getElem_ofFn]
  congr 1
  omega

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The relative position bias of every head, query and key: row `buckets[i, j]` of `table`, one
learned scalar per bucket and head, through `nn.functional.embedding`, so that the gradient of each
scalar is the sum over the query-key pairs of its bucket.

PyTorch analogue: `T5Attention.compute_bias`, without its leading axis of one. -/
def positionBias {queryLength keyLength headCount bucketCount : Nat}
    (table : Ref (m := m) (α := α) [bucketCount, headCount])
    (buckets : Tensor (Fin bucketCount) [queryLength, keyLength]) :
    m (Ref (m := m) (α := α) [headCount, queryLength, keyLength]) := do
  let values : Ref (m := m) (α := α) [queryLength, keyLength, headCount] ←
    nn.functional.embedding (m := m) (α := α) (Ops.dataConst (m := m) (α := α) buckets) table
  let values ← Ops.apply (m := m) (α := α)
    (.permute (s := [queryLength, keyLength, headCount])
      (Shape.adjacentSwap [queryLength, keyLength, headCount] 1)
      (Shape.swapAdjacentAtDepth [queryLength, keyLength, headCount] 1) (by tensor_shape))
    (values, ())
  Ops.apply (m := m) (α := α)
    (.permute (s := [queryLength, headCount, keyLength])
      (Shape.adjacentSwap [queryLength, headCount, keyLength] 0)
      (Shape.swapAdjacentAtDepth [queryLength, headCount, keyLength] 0) (by tensor_shape))
    (values, ())

end TorchLean.T5

namespace TorchLean

open TorchLean.Tensor Ops

/--
T5 parameters, each a `T` of its shape: the token embedding table, the encoder and decoder layers,
the relative position bias table of each stack, the scale of the final RMSNorm of each stack, and
an optional output head.

The layers of T5 have no biases and no norm biases; a record with them adds them. With
`lmHead := none` the head is the transposed embedding table (T5 v1.0); with `some` it is its own
`(vocabulary × modelWidth)` map (v1.1).

PyTorch analogue: `transformers.T5ForConditionalGeneration`, whose `shared`, `encoder.block`,
`decoder.block`, `block[0].layer[0].SelfAttention.relative_attention_bias` of each stack,
`final_layer_norm` of each stack and `lm_head` are these fields.
-/
structure T5 (T : Shape → Type)
    (vocabularySize headCount modelWidth headWidth feedForwardWidth bucketCount : Nat) where
  /-- Token embedding table, shared by the encoder input, the decoder input and a tied head. -/
  embedding : T [vocabularySize, modelWidth]
  /-- Encoder layers. -/
  encoder : List (Transformer.EncoderLayer T headCount modelWidth headWidth feedForwardWidth)
  /-- Relative position bias of the encoder self-attention, one scalar per bucket and head. -/
  encoderPositionBias : T [bucketCount, headCount]
  /-- Scale of the final RMSNorm of the encoder. -/
  encoderNorm : T [modelWidth]
  /-- Decoder layers. -/
  decoder : List (Transformer.DecoderLayer T headCount modelWidth headWidth feedForwardWidth)
  /-- Relative position bias of the decoder self-attention, one scalar per bucket and head. -/
  decoderPositionBias : T [bucketCount, headCount]
  /-- Scale of the final RMSNorm of the decoder. -/
  decoderNorm : T [modelWidth]
  /-- Output head `(vocabulary × modelWidth)`, `none` for the tied embedding table. -/
  lmHead : Option (T [vocabularySize, modelWidth]) := none

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
variable {vocabularySize headCount modelWidth headWidth feedForwardWidth bucketCount : Nat}

/--
Forward pass of T5 on the source tokens `source : (batch × sourceLength)` and the decoder input
tokens `target : (batch × targetLength)`: the next-token logits
`(batch × targetLength × vocabulary)` at every target position.

The encoder embeds the source, runs its layers pre-norm with RMSNorm, unscaled scores and the
bidirectional position bias of `relativePositionBuckets`, then its final RMSNorm. The decoder
embeds the target and runs its layers the same way with the causal mask and the causal position
bias, cross-attending to the encoder output under `memoryMask`, then its final RMSNorm and the
head: the hidden states times `lmHead` transposed, or with `lmHead := none` scaled by
`1 / sqrt modelWidth` and times the transposed embedding table, one `nn.functional.linear` with
that `(vocabulary × modelWidth)` weight and no bias. `activation` acts in the
feed-forward networks, ReLU by default; T5 v1.1 passes GELU with the tanh approximation. `eps` is
the epsilon of every RMSNorm, `10⁻⁶` as in T5.

For training, `target` is the target sequence shifted right behind a start token, T5's padding
token `0`.

PyTorch analogue: `transformers.T5ForConditionalGeneration.forward(input_ids,
decoder_input_ids=...)` in evaluation mode, returning `logits`.
-/
def T5.forward {batch sourceLength targetLength : Nat} (hBuckets : bucketCount > 0)
    (t5 : T5 (Ref (m := m) (α := α))
      vocabularySize headCount modelWidth headWidth feedForwardWidth bucketCount)
    (source : DataRef (m := m) (α := α) (Fin vocabularySize) [batch, sourceLength])
    (target : DataRef (m := m) (α := α) (Fin vocabularySize) [batch, targetLength])
    (sourceMask : Option (Tensor Bool [sourceLength, sourceLength]) := none)
    (memoryMask : Option (Tensor Bool [targetLength, sourceLength]) := none)
    (activation : ∀ {s : Shape}, Ref (m := m) (α := α) s → m (Ref (m := m) (α := α) s) :=
      fun {s} x => Ops.apply (m := m) (α := α) (.relu (s := s)) (x, ()))
    (maxDistance : Nat := 128) (eps : α := Rat.cast (1 / 1000000 : Rat)) :
    m (Ref (m := m) (α := α) [batch, targetLength, vocabularySize]) := do
  let finalNorm {length : Nat} (scale : Ref (m := m) (α := α) [modelWidth])
      (x : Ref (m := m) (α := α) [batch, length, modelWidth]) :=
    Transformer.norm (m := m) (α := α) true scale none x eps
  let source : Ref (m := m) (α := α) [batch, sourceLength, modelWidth] ←
    nn.functional.embedding (m := m) (α := α) source t5.embedding
  let encoderBias ← T5.positionBias (m := m) (α := α) t5.encoderPositionBias
    (T5.relativePositionBuckets sourceLength sourceLength true maxDistance hBuckets)
  let memory ← finalNorm t5.encoderNorm (← Transformer.Encoder.forward t5.encoder source
    sourceMask (normalizeFirst := true) (rmsNorm := true) (activation := activation)
    (positionBias := some encoderBias) (scale := some 1) (eps := eps))
  let target : Ref (m := m) (α := α) [batch, targetLength, modelWidth] ←
    nn.functional.embedding (m := m) (α := α) target t5.embedding
  let decoderBias ← T5.positionBias (m := m) (α := α) t5.decoderPositionBias
    (T5.relativePositionBuckets targetLength targetLength false maxDistance hBuckets)
  let hidden ← finalNorm t5.decoderNorm (← Transformer.Decoder.forward t5.decoder target
    memory (some (Attention.causalMask targetLength)) memoryMask (normalizeFirst := true)
    (rmsNorm := true) (activation := activation) (positionBias := some decoderBias)
    (scale := some 1) (eps := eps))
  let (hidden, head) ← match t5.lmHead with
    | some head => pure (hidden, head)
    | none => do
        let scaled ← Ops.apply (m := m) (α := α) (.scale (s := [batch, targetLength, modelWidth]))
          (hidden, .data (Ops.dataConst (m := m) (α := α)
            (Tensor.scalar ((1 : α) / Attention.scaleDenominator modelWidth))), ())
        pure (scaled, t5.embedding)
  nn.functional.linear (m := m) (α := α) (leadingShape := [batch, targetLength]) hidden head

end TorchLean

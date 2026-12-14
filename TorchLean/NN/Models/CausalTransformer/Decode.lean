/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.CausalTransformer
public import TorchLean.NN.Models.Transformer.Decode
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.Tensor.ShapeErasure

/-!
# Cached decoding of the causal language models

A model of `nn.CausalTransformer` (`indexed`, tied or not, or `fromEmbeddings` after a token table
read as dense coefficients) has its parameters in one flat list. `CausalTransformer.Decoder.read`
reads that list, as training leaves it (`Trainer` sessions, checkpoints, `nn.Sequential.initState`),
into the records of `TorchLean.Transformer`: the token table, the learned positions, each block as a
`Transformer.EncoderLayer` with its own RoPE tables, the final normalization and the head.
`Decoder.step` runs `new` token positions after `past` cached ones with the key-value caches of
`Transformer.EncoderLayer.step`: token lookup, the position rows `[past, past + new)`, the blocks,
each with the rows of its own RoPE tables, the final normalization and the head, the logits of the
new positions. On a session (CPU or CUDA), `Decoder.start` keeps the model's tensors and the caches
off the tape (`Session.Stored`), and `Decoder.advance` records them, runs one step, keeps the grown
caches and resets the tape, so a session holds the model and one cache per block, not every step's
concatenations. `Decoder.decode` runs a prompt and then one position at a time and returns every
position's logits, and `Decoder.generate` decodes greedily.

The computation is the model's own: the blocks are the record forms of the layers the model holds
(`Sequential.transformerEncoderLayer` runs `Transformer.EncoderLayer.forward` of the same record),
and `TorchLean.Attention.scaledDotProductAttention_step` and
`scaledDotProductAttention_causal_prefix` prove that cached attention gives the rows of the full
causal attention. The test `TorchLeanTest.Models.Decode` compares every decoded logit with the
model's `functionalCall` on the whole sequence.

PyTorch analogue: `model.generate(..., use_cache=True)` of Hugging Face's GPT-2 and LLaMA, greedy.
-/

@[expose] public section

namespace TorchLean
namespace nn.CausalTransformer

open TorchLean.Tensor Ops
open nn.Layer.MultiheadAttention (Cache)

/-- The key and value heads of `config`, the head count without grouped-query attention. -/
abbrev Config.keyValueHeads (config : Config) : Nat :=
  config.keyValueHeadCount?.getD config.headCount

/-- The parameters of a causal language model of `config` as decoding reads them, each a `T` of its
shape: the token table, the learned positions (with `config.learnedPositions`), the blocks, each
with its RoPE tables of all positions (with `config.rope?`), the final normalization (its bias with
LayerNorm) and the head (the token table again for a tied model, with no bias). -/
structure Decoder (T : Shape → Type) (config : Config) where
  /-- Token table `[vocabularySize, modelWidth]`. -/
  table : T [config.vocabularySize, config.modelWidth]
  /-- Learned positions `[sequenceLength, modelWidth]`. -/
  positions : Option (T [config.sequenceLength, config.modelWidth])
  /-- The blocks, each with its RoPE cosine and sine tables of every position. -/
  layers : List (Transformer.EncoderLayer T config.headCount config.modelWidth config.headWidth
    config.feedForwardWidth config.keyValueHeads ×
    Option (T [config.sequenceLength, config.headWidth] ×
      T [config.sequenceLength, config.headWidth]))
  /-- Scale of the final normalization. -/
  finalScale : T [config.modelWidth]
  /-- Bias of the final normalization, LayerNorm only. -/
  finalBias : Option (T [config.modelWidth])
  /-- Head weight `[vocabularySize, modelWidth]`. -/
  headWeight : T [config.vocabularySize, config.modelWidth]
  /-- Head bias. -/
  headBias : Option (T [config.vocabularySize])

namespace Decoder

/-- Read the tensors `values` of a model of `config` (`indexed`, `tied` for the tied table), each
with its shape, in the order of its state, converting each with `upload`: the table, the
positions, every block in the state order of `Sequential.transformerEncoderLayer` (pre-norm: norm,
attention, norm, feed-forward; post-norm: attention, norm, feed-forward, norm; the attention's
weights, biases and RoPE tables in the order of `Layer.multiheadAttention`), the final
normalization and the head. Fails with the first shape that differs, or when the key and value
heads do not divide the heads. -/
def readFrom {E T : Shape → Type} (config : Config) (values : List ((s : Shape) × E s))
    (upload : ∀ {s : Shape}, E s → IO (T s)) (tied : Bool := false) :
    IO (Decoder T config) := do
  let d := config.modelWidth
  let h := config.headCount
  let w := config.headWidth
  let kv := config.keyValueHeads
  let take (s : Shape) : StateT (List ((s : Shape) × E s)) IO (T s) := do
    match ← get with
    | [] => throw <| IO.userError s!"CausalTransformer.Decoder.read: the state ends before {s}"
    | ⟨shape, value⟩ :: rest =>
        if hs : shape = s then
          set rest
          upload (hs ▸ value)
        else
          throw <| IO.userError
            s!"CausalTransformer.Decoder.read: expected {s}, got {shape}"
  let optional (enabled : Bool) (s : Shape) :
      StateT (List ((s : Shape) × E s)) IO (Option (T s)) :=
    if enabled then some <$> take s else pure none
  let norm : StateT _ IO (T [d] × Option (T [d])) := do
    pure (← take [d], ← optional (!config.rmsNorm) [d])
  let ⟨groups⟩ ← (if hg : kv ∣ h then pure (PLift.up hg) else
    throw (IO.userError "CausalTransformer.Decoder.read: key-value heads must divide the heads") :
    IO (PLift (kv ∣ h)))
  let attention : StateT _ IO (nn.Layer.MultiheadAttention.Parameters T d h w kv ×
      Option (T [config.sequenceLength, w] × T [config.sequenceLength, w])) := do
    let queryWeight ← take [h * w, d]
    let keyWeight ← take [kv * w, d]
    let valueWeight ← take [kv * w, d]
    let outputWeight ← take [d, h * w]
    let queryBias ← optional config.attentionInputBias [h * w]
    let keyBias ← optional config.attentionInputBias [kv * w]
    let valueBias ← optional config.attentionInputBias [kv * w]
    let outputBias ← optional config.attentionOutputBias [d]
    let rope ← if config.rope?.isSome then
        pure (some (← take [config.sequenceLength, w], ← take [config.sequenceLength, w]))
      else pure none
    pure ({ queryWeight, keyWeight, valueWeight, outputWeight, queryBias, keyBias, valueBias,
            outputBias, groups }, rope)
  let feedForward : StateT _ IO (Transformer.FeedForward T d config.feedForwardWidth) := do
    let linear1Weight ← take [config.feedForwardWidth, d]
    let linear1Bias ← take [config.feedForwardWidth]
    let gateWeight ← optional config.gatedFeedForward [config.feedForwardWidth, d]
    let gateBias ← optional config.gatedFeedForward [config.feedForwardWidth]
    let linear2Weight ← take [d, config.feedForwardWidth]
    let linear2Bias ← take [d]
    pure { linear1Weight, linear1Bias := some linear1Bias, gateWeight, gateBias, linear2Weight,
           linear2Bias := some linear2Bias }
  let block : StateT _ IO (Transformer.EncoderLayer T h d w config.feedForwardWidth kv ×
      Option (T [config.sequenceLength, w] × T [config.sequenceLength, w])) := do
    if config.normalizeFirst then
      let (norm1Scale, norm1Bias) ← norm
      let (selfAttention, rope) ← attention
      let (norm2Scale, norm2Bias) ← norm
      let feedForward ← feedForward
      pure ({ selfAttention, feedForward, norm1Scale, norm1Bias, norm2Scale, norm2Bias }, rope)
    else
      let (selfAttention, rope) ← attention
      let (norm1Scale, norm1Bias) ← norm
      let feedForward ← feedForward
      let (norm2Scale, norm2Bias) ← norm
      pure ({ selfAttention, feedForward, norm1Scale, norm1Bias, norm2Scale, norm2Bias }, rope)
  let program : StateT _ IO (Decoder T config) := do
    let table ← take [config.vocabularySize, d]
    let positions ← optional config.learnedPositions [config.sequenceLength, d]
    let blocks ← (List.range config.layerCount).mapM fun _ => block
    let (finalScale, finalBias) ← norm
    let (headWeight, headBias) ← if tied then pure (table, none) else
      pure (← take [config.vocabularySize, d], some (← take [config.vocabularySize]))
    pure { table, positions, layers := blocks, finalScale, finalBias, headWeight, headBias }
  let (decoder, rest) ← program.run values
  unless rest.isEmpty do
    throw <| IO.userError s!"CausalTransformer.Decoder.read: {rest.length} state tensors left over"
  pure decoder

/-- `readFrom` of the tensors of the state `state` of a model of `config`, in order. -/
def read {T : Shape → Type} (config : Config) {ss : List Shape} (state : TensorPack Float ss)
    (upload : ∀ {s : Shape}, Tensor Float s → IO (T s)) (tied : Bool := false) :
    IO (Decoder T config) :=
  readFrom config ((TensorPack.erase state).toList.map fun value => ⟨value.shape, value.tensor⟩)
    upload tied

variable {α : Type} [Storage α] [Context α]
variable {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The rows `[start, start + count)` of a table. -/
def tableRows {length width : Nat} (table : Ref (m := m) (α := α) [length, width])
    (start count : Nat) (h : start + count ≤ length) :
    m (Ref (m := m) (α := α) [count, width]) :=
  functional.narrow (m := m) (α := α) table ⟨0, by simp⟩ start count
    (by simpa [Shape.extent] using h)

/-- `Transformer.EncoderLayer.step` of each block of `stack` in order, each with its cache and the
rows `[past, past + new)` of its own RoPE tables: the output rows of the last block and every
block's grown cache. -/
def blocks (config : Config) {batch past new : Nat} (h : past + new ≤ config.sequenceLength) :
    List ((Transformer.EncoderLayer (Ref (m := m) (α := α)) config.headCount config.modelWidth
        config.headWidth config.feedForwardWidth config.keyValueHeads ×
      Option (Ref (m := m) (α := α) [config.sequenceLength, config.headWidth] ×
        Ref (m := m) (α := α) [config.sequenceLength, config.headWidth])) ×
      Cache (Ref (m := m) (α := α)) batch config.keyValueHeads past config.headWidth) →
    Ref (m := m) (α := α) [batch, new, config.modelWidth] →
    m (Ref (m := m) (α := α) [batch, new, config.modelWidth] ×
      List (Cache (Ref (m := m) (α := α)) batch config.keyValueHeads (past + new)
        config.headWidth))
  | [], x => pure (x, [])
  | ((layer, tables), cache) :: rest, x => do
      let rope ← match tables with
        | none => pure none
        | some (cos, sin) => do
            pure (some (← tableRows (m := m) (α := α) cos past new h,
              ← tableRows (m := m) (α := α) sin past new h))
      let (y, cache) ← layer.step cache x config.normalizeFirst config.rmsNorm
        (fun x => config.activation.forward (m := m) (α := α) x) rope
        (eps := Rat.cast config.normEpsilon)
      let (z, rest) ← blocks config h rest y
      pure (z, cache :: rest)

/-- The logits of `new` token positions after `past` cached ones, and the grown caches, one per
block of `decoder` in order: the token rows of the table, plus the position rows
`[past, past + new)`, the blocks with their caches (`blocks`, each with the RoPE rows of the new
positions from its own tables), the final normalization and the head. A list of caches whose length
is not the number of blocks is the interpreter's error (`Ops.fail`) before anything is recorded. -/
def step (config : Config) (decoder : Decoder (Ref (m := m) (α := α)) config)
    {batch past new : Nat}
    (caches : List (Cache (Ref (m := m) (α := α)) batch config.keyValueHeads past
      config.headWidth))
    (tokens : Tensor (Fin config.vocabularySize) [batch, new])
    (h : past + new ≤ config.sequenceLength) :
    m (Ref (m := m) (α := α) [batch, new, config.vocabularySize] ×
      List (Cache (Ref (m := m) (α := α)) batch config.keyValueHeads (past + new)
        config.headWidth)) := do
  unless caches.length == decoder.layers.length do
    Ops.fail (m := m) (α := α) s!"CausalTransformer.Decoder.step: {caches.length} caches for \
      {decoder.layers.length} blocks"
  let embedded : Ref (m := m) (α := α) [batch, new, config.modelWidth] ←
    functional.embedding (m := m) (α := α) (Ops.dataConst (m := m) (α := α) tokens) decoder.table
  let x ← match decoder.positions with
    | none => pure embedded
    | some positions => do
        functional.add (m := m) (α := α) embedded
          (← tableRows (m := m) (α := α) positions past new h)
  let (y, caches) ← blocks config h (decoder.layers.zip caches) x
  let y ← Transformer.norm (m := m) (α := α) config.rmsNorm decoder.finalScale decoder.finalBias y
    (Rat.cast config.normEpsilon)
  let logits ← functional.linear (m := m) (α := α) (leadingShape := [batch, new]) y
    decoder.headWeight decoder.headBias
  pure (logits, caches)

end Decoder

/-- Cached decoding on a session: the session (no gradients), the model's tensors with their shapes
in the order of its state, and the key-value cache of each block over the `past` positions decoded,
all kept off the tape (`Session.Stored`), and whether the head is the token table. -/
structure Decoder.Run (α : Type) [Storage α] (config : Config) (batch : Nat) where
  /-- The session the steps record on. -/
  session : Session α
  /-- The model's tensors, in the order of its state, on the session's device. -/
  values : List ((s : Shape) × Session.Stored α s)
  /-- Whether the head is the token table. -/
  tied : Bool
  /-- The number of positions decoded. -/
  past : Nat
  /-- The key-value cache of each block over the `past` positions. -/
  caches : List (Cache (Session.Stored α) batch config.keyValueHeads past config.headWidth)

variable {α : Type} [Storage α] [Context α] [TensorTransfer α]

/-- A new session of `options` (no gradients) for cached decoding of the model state `state` over
`batch` rows: each tensor of the state an input of the session kept off the tape (`Session.store`),
and an empty cache for each block, with the tape reset. Fails as `Decoder.read` fails on the
state. -/
def Decoder.start (config : Config) {ss : List Shape} (state : TensorPack Float ss)
    (options : Session.Config) (batch : Nat) (tied : Bool := false) :
    IO (Decoder.Run α config batch) := do
  discard <| Decoder.read (T := fun _ => PUnit) config state (fun _ => pure ⟨⟩) tied
  let session ← Session.create (α := α) options (gradEnabled := false)
  let values ← (TensorPack.erase state).toList.mapM fun value => do
    let ref ← session.input (← TensorTransfer.ofFloatTensor (α := α) value.tensor)
    pure (⟨value.shape, ← session.store ref⟩ : (s : Shape) × Session.Stored α s)
  let mut caches := []
  for _ in [0:config.layerCount] do
    let empty ← (Cache.empty (m := SessionM α) (α := α) batch config.keyValueHeads
      config.headWidth).run session
    caches := { keys := ← session.store empty.keys, values := ← session.store empty.values } ::
      caches
  session.resetTape
  pure { session, values, tied, past := 0, caches }

/-- One step of cached decoding: the tokens `tokens` at the `new` positions after the `run.past`
decoded ones. The model's tensors and the caches are recorded as nodes that own nothing
(`Session.record`), `Decoder.step` runs, the logits of the new positions are read widened to
`Float` (row-major over `[batch, new, vocabularySize]`), the grown caches are kept off the tape
(`Session.store`) and the tape is reset, so the session keeps no node of the step and the run holds
the model and one cache per block. The tape is reset when the step fails too, so a failed step
leaves no node of it on the session. -/
def Decoder.advance (config : Config) {batch new : Nat} (run : Decoder.Run α config batch)
    (tokens : Tensor (Fin config.vocabularySize) [batch, new])
    (h : run.past + new ≤ config.sequenceLength) :
    IO (Array Float × Decoder.Run α config batch) := do
  let session := run.session
  try
    let decoder ← Decoder.readFrom (T := Ops.Ref (m := SessionM α) (α := α)) config run.values
      (fun {_} value => session.record value) run.tied
    let caches ← run.caches.mapM fun cache => do
      pure ({ keys := ← session.record cache.keys, values := ← session.record cache.values } :
        Cache (Ops.Ref (m := SessionM α) (α := α)) batch config.keyValueHeads run.past
          config.headWidth)
    let (logits, grown) ← (Decoder.step config decoder caches tokens h).run session
    let values := (← TensorTransfer.toFloatTensor (← session.getValue logits)).toArray
    let stored ← grown.mapM fun cache => do
      pure ({ keys := ← session.store cache.keys, values := ← session.store cache.values } :
        Cache (Session.Stored α) batch config.keyValueHeads (run.past + new) config.headWidth)
    pure (values, { session, values := run.values, tied := run.tied, past := run.past + new,
                    caches := stored })
  finally
    session.resetTape

/-- Decode `tokens` (`[batch, count]`, `count ≤ sequenceLength`) on a new session of `options`
(no gradients) from the model state `state`: the first `prompt` positions in one step from empty
caches, then one position a step with the caches (`Decoder.start`, `Decoder.advance`), the logits
of every position in decoding order (the prompt rows of every batch row, then one row of every
batch row per step), widened to `Float`. -/
def Decoder.decode (config : Config) {ss : List Shape} (state : TensorPack Float ss)
    (options : Session.Config) {batch count : Nat}
    (tokens : Tensor (Fin config.vocabularySize) [batch, count]) (prompt : Nat)
    (tied : Bool := false) : IO (Array Float) := do
  unless 0 < prompt ∧ prompt ≤ count ∧ count ≤ config.sequenceLength do
    throw <| IO.userError "Decoder.decode: need 0 < prompt ≤ count ≤ sequenceLength"
  let ⟨hV⟩ ← (if h : 0 < config.vocabularySize then pure (PLift.up h) else
    throw (IO.userError "Decoder.decode: empty vocabulary") :
    IO (PLift (0 < config.vocabularySize)))
  let _ : Inhabited (Fin config.vocabularySize) := ⟨⟨0, hV⟩⟩
  let column (t : Nat) : Tensor (Fin config.vocabularySize) [batch, 1] :=
    Tensor.ofFlatFn fun i => tokens.toArray[i.val * count + t]!
  let promptTokens : Tensor (Fin config.vocabularySize) [batch, prompt] :=
    Tensor.ofFlatFn fun i => tokens.toArray[(i.val / prompt) * count + i.val % prompt]!
  let mut run ← Decoder.start (α := α) config state options batch tied
  let mut out := #[]
  if hP : run.past + prompt ≤ config.sequenceLength then
    let (first, next) ← Decoder.advance config run promptTokens hP
    out := first
    run := next
  for _ in [prompt:count] do
    if ht : run.past + 1 ≤ config.sequenceLength then
      let (logits, next) ← Decoder.advance config run (column run.past) ht
      out := out ++ logits
      run := next
  pure out

/-- Greedy decoding with the key-value cache: the prompt `prompt` (`[batch, length]`) in one step,
then `count` more tokens, each the most likely token (the first on ties) of the last position's
logits, fed back (`Decoder.start`, `Decoder.advance`); the prompt followed by the generated tokens,
`[batch, length + count]`, as rows of token ids. Needs `length + count ≤ sequenceLength`. -/
def Decoder.generate (config : Config) {ss : List Shape} (state : TensorPack Float ss)
    (options : Session.Config) {batch length : Nat}
    (prompt : Tensor (Fin config.vocabularySize) [batch, length]) (count : Nat)
    (tied : Bool := false) : IO (Array (Array Nat)) := do
  unless 0 < length ∧ length + count ≤ config.sequenceLength do
    throw <| IO.userError "Decoder.generate: need 0 < length and length + count ≤ sequenceLength"
  let V := config.vocabularySize
  let ⟨hV⟩ ← (if h : 0 < V then pure (PLift.up h) else
    throw (IO.userError "Decoder.generate: empty vocabulary") : IO (PLift (0 < V)))
  let _ : Inhabited (Fin V) := ⟨⟨0, hV⟩⟩
  let argmaxRows (values : Array Float) (rows : Nat) : Array Nat :=
    (Array.range batch).map fun b =>
      let row := values.extract ((b * rows + rows - 1) * V) ((b * rows + rows) * V)
      (row.zipIdx.foldl (fun (best : Float × Nat) (x, i) =>
        if x > best.1 then (x, i) else best) (row[0]!, 0)).2
  let mut sequences : Array (Array Nat) := (Array.range batch).map fun b =>
    (Array.range length).map fun t => (prompt.toArray[b * length + t]!).val
  let mut run ← Decoder.start (α := α) config state options batch tied
  let mut next := #[]
  if hP : run.past + length ≤ config.sequenceLength then
    let (first, grown) ← Decoder.advance config run prompt hP
    next := argmaxRows first length
    run := grown
  for k in [0:count] do
    sequences := sequences.zipWith (fun s t => s.push t) next
    if k + 1 < count then
      if ht : run.past + 1 ≤ config.sequenceLength then
        let column : Tensor (Fin V) [batch, 1] :=
          Tensor.ofFlatFn fun i => ⟨next[i.val]! % V, Nat.mod_lt _ hV⟩
        let (logits, grown) ← Decoder.advance config run column ht
        next := argmaxRows logits 1
        run := grown
  pure sequences

end nn.CausalTransformer
end TorchLean

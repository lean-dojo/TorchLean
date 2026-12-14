/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Transformer.Decode
public import TorchLean.NN.Models.CausalTransformer.Decode
public import TorchLeanTest.Harness

/-!
# Cached decoding against the full forward pass

`run device` decodes four causal stacks on a session of `device` (binary64, no gradients) with
the key-value cache of `TorchLean.Transformer.Encoder.step` and `Decoder.step`, a prompt of two
positions and then one position a step up to six, and compares every decoded row with the row of
one full forward pass (`Encoder.forward` or `Decoder.forward` under the causal mask) on all six
positions:

| stack | layers | options |
| --- | --- | --- |
| GPT-style `Encoder` | 2 | pre-norm LayerNorm, tanh GELU, all attention biases |
| LLaMA-style `Encoder` | 2 | pre-norm RMSNorm, SwiGLU, RoPE, 4 heads, 2 key-value heads |
| original Transformer `Decoder` | 2 | post-norm LayerNorm, ReLU, cross-attention, 5 memory rows |
| T5-style `Decoder` | 1 | pre-norm RMSNorm, gated GELU, score scale 1, a position bias |

Each row must agree with the full forward pass to `1e-10`. The weights are distinct small values
`sin` of their index, so a cache that kept the wrong keys, dropped the new position, attended past
it, or rotated a key at the wrong position would move a row by far more than the tolerance; the
errors observed are about `1e-16`.

It then decodes two language models from their parameter lists, each built as the token table read
as dense coefficients (`Embedding.toSequential`) followed by `nn.CausalTransformer.fromEmbeddings`,
whose parameter list is that of `nn.CausalTransformer.indexed`
(`nn.CausalTransformer.Decoder.decode`, which reads the list a trained model has): a GPT-2-style
model and a LLaMA-style one (RMSNorm, SwiGLU, RoPE, grouped-query attention), and compares every
logit with the model's own `functionalCall` on the whole sequence, to `1e-10`, and generates four
tokens greedily (`Decoder.generate`), each of which must be the most likely next token of
`functionalCall` on the generated sequence. The LLaMA-style model runs again with the sine table of
its last block negated, so its blocks' RoPE tables differ, and a run of `Decoder.start` and
`Decoder.advance` must leave its session's tape empty after every step, and after a step that fails
for one cache too few or one state tensor too few. Self-attention configured
with dropout runs in evaluation as without dropout (`checkAttentionRoute`).
-/

@[expose] public section

namespace TorchLeanTest.Models.Decode
open TorchLean
open nn.Layer.MultiheadAttention (Cache)

abbrev M := SessionM Float
abbrev R (s : Shape) := Ops.Ref (m := M) (α := Float) s

/-- A tensor of shape `s` with entries `scale * sin(7 * (seed + i) + 1)`, uploaded. -/
def tensor (session : Session Float) (seed : Nat) (s : Shape) (scale : Float := 0.4) :
    IO (R s) :=
  session.input (Tensor.ofFlatFn (s := s) fun i =>
    scale * Float.sin (7.0 * (seed + i.val).toFloat + 1.0))

/-- One plus small entries, for a normalization scale. -/
def scaleOf (session : Session Float) (seed : Nat) (width : Nat) : IO (R [width]) :=
  session.input (Tensor.ofFlatFn (s := [width]) fun i =>
    1.0 + 0.1 * Float.sin ((seed + i.val).toFloat))

/-- Attention parameters with `keyValueHeads` key and value heads, with or without biases. -/
def attention (session : Session Float) (seed width heads headWidth keyValueHeads : Nat)
    (h : keyValueHeads ∣ heads) (biases : Bool) :
    IO (nn.Layer.MultiheadAttention.Parameters R width heads headWidth keyValueHeads) := do
  let bias {s : Shape} (k : Nat) : IO (Option (R s)) :=
    if biases then some <$> tensor session (seed + 100 * k) s 0.2 else pure none
  pure { queryWeight := ← tensor session seed _, keyWeight := ← tensor session (seed + 1000) _
         valueWeight := ← tensor session (seed + 2000) _
         outputWeight := ← tensor session (seed + 3000) _
         queryBias := ← bias 1, keyBias := ← bias 2, valueBias := ← bias 3,
         outputBias := ← bias 4, groups := h }

/-- A feed-forward network, gated or not. -/
def feedForward (session : Session Float) (seed width hidden : Nat) (gated : Bool) :
    IO (Transformer.FeedForward R width hidden) := do
  pure { linear1Weight := ← tensor session seed _
         linear1Bias := some (← tensor session (seed + 1) _)
         gateWeight := ← if gated then some <$> tensor session (seed + 2) _ else pure none
         gateBias := ← if gated then some <$> tensor session (seed + 3) _ else pure none
         linear2Weight := ← tensor session (seed + 4) _
         linear2Bias := some (← tensor session (seed + 5) _) }

/-- The largest absolute difference of two arrays of one size, `∞` for different sizes. -/
def maxDiff (a b : Array Float) : Float :=
  if a.size != b.size then Float.inf else
    (a.zip b).foldl (fun acc (x, y) => max acc (Float.abs (x - y))) 0

/-- The rows `[start, start + count)` of `x`. -/
def rows {batch n width : Nat} (x : R [batch, n, width]) (start count : Nat)
    (h : start + count ≤ n := by omega) : M (R [batch, count, width]) :=
  nn.functional.narrow (m := M) (α := Float) x ⟨1, by simp⟩ start count
    (by simpa [Shape.extent] using h)

/-- Require `got` within `1e-10` of `want`. -/
def expectClose (label : String) (got want : Array Float) : IO Unit := do
  let error := maxDiff got want
  unless error ≤ 1e-10 do
    throw <| IO.userError s!"{label}: cached decoding differs from the full forward by {error}"
  let shown := if error == 0 then "0 (every word equal)" else
    let e := (Float.log10 error).floor
    s!"{error / Float.pow 10 e}e{e.toInt64}"
  IO.println s!"  {label}: max |cached - full| = {shown}"

/-- The rows of `full` (`[batch, 6, width]`) in decoding order: the two prompt positions of every
batch row, then position `t` of every batch row for `t = 2, ..., 5`. -/
def decodingOrder {batch width : Nat} (full : Tensor Float [batch, 6, width]) : Array Float :=
  let a := full.toArray
  let row (b t : Nat) := a.extract ((b * 6 + t) * width) ((b * 6 + t + 1) * width)
  let prompt := (List.range batch).foldl (fun acc b => acc ++ row b 0 ++ row b 1) #[]
  (List.range 4).foldl (fun acc i =>
    (List.range batch).foldl (fun acc b => acc ++ row b (i + 2)) acc) prompt

/-- A decoder-only stack: `Encoder.step` from empty caches (two prompt positions, then one at a
time) against `Encoder.forward` under the causal mask. -/
def encoderStack (device : Backend.Device) (label : String) (llama : Bool) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device } (gradEnabled := false)
  let heads := 4
  let headWidth := 2
  let width := 6
  let keyValueHeads := if llama then 2 else 4
  if h : keyValueHeads ∣ heads then
    let layers ← (List.range 2).mapM fun i => do
      let selfAttention ← attention session (10 * i) width heads headWidth keyValueHeads h
        (!llama)
      let ff ← feedForward session (10 * i + 5) width 8 llama
      let layer : Transformer.EncoderLayer R heads width headWidth 8 keyValueHeads :=
        { selfAttention, feedForward := ff, norm1Scale := ← scaleOf session (10 * i + 7) width,
          norm2Scale := ← scaleOf session (10 * i + 8) width,
          norm1Bias := ← if llama then pure none else some <$> tensor session (10 * i + 9) _ 0.1,
          norm2Bias := ← if llama then pure none else some <$> tensor session (10 * i + 3) _ 0.1 }
      pure layer
    let x ← tensor session 500 [2, 6, width] 1.0
    let activation : ∀ {s : Shape}, R s → M (R s) := fun {s} y =>
      (if llama then Activation.Kind.silu else .geluTanh).forward (m := M) (α := Float) y
    let tables (start count : Nat) : IO (Option (R [count, headWidth] × R [count, headWidth])) :=
      if llama then do
        pure (some (← session.input (nn.Layer.RoPE.cosines count headWidth start),
          ← session.input (nn.Layer.RoPE.sines count headWidth start)))
      else pure none
    let full ← (Transformer.Encoder.forward layers x (some (Attention.causalMask 6)) true llama
      activation (rope := ← tables 0 6)).run session
    let fullValue ← session.getValue full
    let stack ← (Transformer.Encoder.emptyCaches (batch := 2) layers).run session
    let ropePrompt ← tables 0 2
    let (y, stack) ← (do
      Transformer.Encoder.step stack (← rows x 0 2) true llama activation ropePrompt).run session
    let mut decoded := (← session.getValue y).toArray
    let mut state : (past : Nat) × List (Transformer.EncoderLayer R heads width headWidth 8
        keyValueHeads × Cache R 2 keyValueHeads past headWidth) := ⟨_, stack⟩
    for t in [2:6] do
      if ht : t + 1 ≤ 6 then
        let rope ← tables t 1
        let (y, next) ← (do
          Transformer.Encoder.step state.2 (← rows x t 1 ht) true llama activation rope).run
            session
        decoded := decoded ++ (← session.getValue y).toArray
        state := ⟨_, next⟩
    expectClose s!"{label} ({device.cliName})" decoded (decodingOrder fullValue)
  else throw <| IO.userError "key-value heads must divide the heads"

/-- An encoder-decoder decoder stack: `Decoder.caches` of a five-row memory and `Decoder.step`
against `Decoder.forward` under the causal target mask; `t5` is the pre-norm RMSNorm gated stack
with score scale one and a position bias. -/
def decoderStack (device : Backend.Device) (label : String) (t5 : Bool) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device } (gradEnabled := false)
  let heads := 2
  let headWidth := 3
  let width := 6
  let layers ← (List.range (if t5 then 1 else 2)).mapM fun i => do
    let selfAttention ← attention session (20 * i) width heads headWidth heads (Nat.dvd_refl _)
      (!t5)
    let crossAttention ← attention session (20 * i + 11) width heads headWidth heads
      (Nat.dvd_refl _) (!t5)
    let ff ← feedForward session (20 * i + 5) width 8 t5
    let bias (k : Nat) : IO (Option (R [width])) :=
      if t5 then pure none else some <$> tensor session (20 * i + k) _ 0.1
    let layer : Transformer.DecoderLayer R heads width headWidth 8 :=
      { selfAttention, crossAttention, feedForward := ff
        norm1Scale := ← scaleOf session (20 * i + 1) width, norm1Bias := ← bias 2
        norm2Scale := ← scaleOf session (20 * i + 3) width, norm2Bias := ← bias 4
        norm3Scale := ← scaleOf session (20 * i + 6) width, norm3Bias := ← bias 7 }
    pure layer
  let x ← tensor session 600 [2, 6, width] 1.0
  let memory ← tensor session 700 [2, 5, width] 1.0
  let bias ← tensor session 800 [heads, 6, 6] 0.5
  let activation : ∀ {s : Shape}, R s → M (R s) := fun {s} y =>
    (if t5 then Activation.Kind.geluTanh else .relu).forward (m := M) (α := Float) y
  let scale : Option Float := if t5 then some 1 else none
  -- The bias rows `[start, start + count)` over the keys `[0, start + count)`.
  let biasRows (start count : Nat) (h : start + count ≤ 6) :
      M (Option (R [heads, count, start + count])) := do
    if t5 then
      let r ← nn.functional.narrow (m := M) (α := Float) bias ⟨1, by simp⟩ start count
        (by simpa [Shape.extent] using h)
      let c ← nn.functional.narrow (m := M) (α := Float) (s := [heads, count, 6]) r ⟨2, by simp⟩ 0
        (start + count) (by simpa [Shape.extent] using h)
      pure (some c)
    else pure none
  let full ← (do
    Transformer.Decoder.forward layers x memory (some (Attention.causalMask 6)) none t5 t5
      activation (← biasRows 0 6 (by omega)) scale).run session
  let fullValue ← session.getValue full
  let stack ← (Transformer.Decoder.caches (batch := 2) layers memory).run session
  let (y, stack) ← (do
    Transformer.Decoder.step stack (← rows x 0 2) none t5 t5 activation
      (← biasRows 0 2 (by omega)) scale).run session
  let mut decoded := (← session.getValue y).toArray
  let mut state : (past : Nat) × List (Transformer.DecoderLayer R heads width headWidth 8 ×
      Cache R 2 heads past headWidth × Cache R 2 heads 5 headWidth) := ⟨_, stack⟩
  for _ in [2:6] do
    let past := state.1
    if ht : past + 1 ≤ 6 then
      let (y, next) ← (do
        Transformer.Decoder.step state.2 (← rows x past 1 ht) none t5 t5 activation
          (← biasRows past 1 ht) scale).run session
      decoded := decoded ++ (← session.getValue y).toArray
      state := ⟨_, next⟩
  expectClose s!"{label} ({device.cliName})" decoded (decodingOrder fullValue)

/-- A GPT-2-style language model: pre-norm LayerNorm, tanh GELU, learned positions. -/
def gpt : nn.CausalTransformer.Config :=
  { sequenceLength := 6, vocabularySize := 7, headCount := 2, headWidth := 3,
    feedForwardWidth := 8, layerCount := 2, attentionInputBias := true }

/-- A LLaMA-style language model: RMSNorm, SwiGLU, RoPE, no learned positions, 4 heads sharing 2
key-value heads. -/
def llama : nn.CausalTransformer.Config :=
  { sequenceLength := 6, vocabularySize := 7, headCount := 4, headWidth := 2,
    feedForwardWidth := 8, layerCount := 2, activation := .silu, attentionOutputBias := false,
    learnedPositions := false, rope? := some {}, rmsNorm := true, gatedFeedForward := true,
    keyValueHeadCount? := some 2 }

/-- The language model of `config` over `batchShape` read on one-hot rows of the vocabulary: the
token table as dense coefficients (`Embedding.toSequential`), then
`nn.CausalTransformer.fromEmbeddings`; its parameter list is that of
`nn.CausalTransformer.indexed`, which looks the rows up by token id. -/
def denseModel (config : nn.CausalTransformer.Config) (batchShape : Shape) :
    nn.Builder (nn.Sequential (config.vocabularyShape batchShape)
      (config.vocabularyShape batchShape)) := do
  let table ← (nn.embedding config.vocabularySize config.modelWidth
    { weightInit := config.embeddingInit }).map
      (·.toSequential (batchShape ++ [config.sequenceLength]))
  let table : nn.Sequential (config.vocabularyShape batchShape)
      (config.embeddingShape batchShape) := by
    simpa [nn.CausalTransformer.Config.vocabularyShape, nn.CausalTransformer.Config.embeddingShape]
      using table
  let body ← nn.CausalTransformer.fromEmbeddings config batchShape
  pure (nn.Sequential.comp table body)

/-- `state` with the last of its `[sequenceLength, headWidth]` tensors negated: with RoPE and no
learned positions of that shape, the sine table of the last block, so the blocks' tables differ. -/
def withLastSineNegated (config : nn.CausalTransformer.Config) {ss : List Shape}
    (state : TensorPack Float ss) : TensorPack Float ss :=
  let table : Shape := [config.sequenceLength, config.headWidth]
  let tables := ((TensorPack.erase state).toList.filter (·.shape == table)).length
  (Pack.mapM (m := StateM Nat) (G := fun s => Tensor Float s) (fun {s} x => do
      if s == table then
        let k ← get
        set (k + 1)
        pure (if k + 1 == tables then Tensor.map (fun v => -v) x else x)
      else pure x) state).run' 0

/-- The checks of `languageModel` for the model `model` at the state `state`. -/
def languageModelAt (device : Backend.Device) (label : String)
    (config : nn.CausalTransformer.Config)
    (model : nn.Sequential (config.vocabularyShape [2]) (config.vocabularyShape [2]))
    (state : TensorPack Float model.stateShapes) : IO Unit := do
  if hV : 0 < config.vocabularySize then
    let _ : Inhabited (Fin config.vocabularySize) := ⟨⟨0, hV⟩⟩
    let tokens : Tensor (Fin config.vocabularySize) [2, 6] :=
      Tensor.ofFlatFn fun i => ⟨(5 * i.val + 3) % config.vocabularySize, Nat.mod_lt _ hV⟩
    let oneHot : Tensor Float (config.vocabularyShape [2]) := Tensor.ofFlatFn fun i =>
      if (5 * (i.val / config.vocabularySize) + 3) % config.vocabularySize ==
          i.val % config.vocabularySize then 1 else 0
    let full ← IO.ofExcept (model.functionalCall state oneHot)
    let decoded ← nn.CausalTransformer.Decoder.decode (α := Float) config state
      { backend := .maintained device } tokens 2
    let V := config.vocabularySize
    let a := full.toArray
    let row (b t : Nat) := a.extract ((b * 6 + t) * V) ((b * 6 + t + 1) * V)
    let prompt := (List.range 2).foldl (fun acc b => acc ++ row b 0 ++ row b 1) #[]
    let want := (List.range 4).foldl (fun acc i =>
      (List.range 2).foldl (fun acc b => acc ++ row b (i + 2)) acc) prompt
    expectClose s!"{label} ({device.cliName})" decoded want
    -- Greedy generation: every generated token is the most likely next token of the model's own
    -- full forward pass on the generated sequence.
    let prompt : Tensor (Fin config.vocabularySize) [2, 2] :=
      Tensor.ofFlatFn fun i => ⟨(5 * ((i.val / 2) * 6 + i.val % 2) + 3) % config.vocabularySize,
        Nat.mod_lt _ hV⟩
    let generated ← nn.CausalTransformer.Decoder.generate (α := Float) config state
      { backend := .maintained device } prompt 4
    let flat := generated.foldl (· ++ ·) #[]
    let oneHot : Tensor Float (config.vocabularyShape [2]) := Tensor.ofFlatFn fun i =>
      if flat[i.val / V]! == i.val % V then 1 else 0
    let logits := (← IO.ofExcept (model.functionalCall state oneHot)).toArray
    let argmax (b t : Nat) : Nat :=
      let row := logits.extract ((b * 6 + t) * V) ((b * 6 + t + 1) * V)
      (row.zipIdx.foldl (fun (best : Float × Nat) (x, j) => if x > best.1 then (x, j) else best)
        (row[0]!, 0)).2
    for b in [0:2] do
      for t in [2:6] do
        unless flat[b * 6 + t]! == argmax b (t - 1) do
          throw <| IO.userError s!"{label} ({device.cliName}): generated token {t} of row {b} is \
            {flat[b * 6 + t]!}, the full pass gives {argmax b (t - 1)}"
    IO.println s!"  {label} ({device.cliName}): greedy generation {generated}"
    let mut run ← nn.CausalTransformer.Decoder.start (α := Float) config state
      { backend := .maintained device } 2
    for t in [0:6] do
      if ht : run.past + 1 ≤ config.sequenceLength then
        let column : Tensor (Fin config.vocabularySize) [2, 1] :=
          Tensor.ofFlatFn fun i => tokens.toArray[i.val * 6 + t]!
        let (_, next) ← nn.CausalTransformer.Decoder.advance config run column ht
        run := next
        let nodes := (← run.session.tape.get).size
        unless nodes == 0 && run.past == t + 1 && run.caches.length == config.layerCount do
          throw <| IO.userError s!"{label} ({device.cliName}): after step {t} the session \
            keeps {nodes} nodes and {run.caches.length} caches of {run.past} positions"
    -- A step that fails leaves no node of it on the session: one cache short (an error of
    -- `Decoder.step`), or the state one tensor short (an error of `Decoder.readFrom`).
    let fresh ← nn.CausalTransformer.Decoder.start (α := Float) config state
      { backend := .maintained device } 2
    if ht : fresh.past + 1 ≤ config.sequenceLength then
      let column : Tensor (Fin config.vocabularySize) [2, 1] :=
        Tensor.ofFlatFn fun i => tokens.toArray[i.val * 6]!
      let shortCache ← try
          discard <| nn.CausalTransformer.Decoder.advance config
            { fresh with caches := fresh.caches.dropLast } column ht
          pure false
        catch _ => pure true
      let afterCache := (← fresh.session.tape.get).size
      let shortState ← try
          discard <| nn.CausalTransformer.Decoder.advance config
            { fresh with values := fresh.values.dropLast } column ht
          pure false
        catch _ => pure true
      let afterState := (← fresh.session.tape.get).size
      unless shortCache && afterCache == 0 && shortState && afterState == 0 do
        throw <| IO.userError s!"{label} ({device.cliName}): a step one cache short failed: \
          {shortCache}, left {afterCache} nodes; one state tensor short failed: {shortState}, \
          left {afterState} nodes"
  else throw <| IO.userError "empty vocabulary"

/-- A language model of `denseModel` from the seed 11: the logits of `Decoder.decode` (prompt of
two positions, then one a step, on `device`) against the model's `functionalCall` on the one-hot
tokens of all six positions; with RoPE, also for a state whose blocks have different tables
(`withLastSineNegated`), so a decoder that read one block's tables for all fails. A run of
`Decoder.start` and `Decoder.advance` one position a step keeps no node on its session's tape after
a step and holds one cache per block, and a step that fails (one cache short, or the state one
tensor short) is an error that leaves no node either. -/
def languageModel (device : Backend.Device) (label : String)
    (config : nn.CausalTransformer.Config) : IO Unit := do
  let model := nn.build 11 (denseModel config [2])
  languageModelAt device label config model model.initState
  if config.rope?.isSome then
    languageModelAt device s!"{label}, blocks with different RoPE tables" config model
      (withLastSineNegated config model.initState)

/-- Self-attention of a layer configured with dropout, in evaluation, takes the route of one without
dropout (`MultiheadAttention.selfAttention`): on a session of `device`, the registered
`multiheadAttention` operator, the same number of tape nodes and the same bits. -/
def checkAttentionRoute (device : Backend.Device) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let parameters ← attention session 5 4 2 2 2 (Nat.dvd_refl _) false
  let input ← tensor session 9 [2, 3, 4]
  let attend (dropout? : Option Float) : IO (Nat × Array Float) := do
    let before := (← session.tape.get).size
    let y ← (nn.Layer.MultiheadAttention.selfAttention (m := M) (α := Float) parameters dropout?
      input none 0 false).run session
    pure ((← session.tape.get).size - before, (← session.getValue y).toArray)
  let (plainNodes, plain) ← attend none
  let (droppedNodes, dropped) ← attend (some 0.5)
  unless plainNodes == droppedNodes && plain.map Float.toBits == dropped.map Float.toBits do
    throw <| IO.userError s!"self-attention with dropout in evaluation on {device.cliName}: \
      {droppedNodes} nodes against {plainNodes} without dropout, or other values"

/-- The four stacks and the two language models on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  encoderStack device "GPT-style decoder-only stack" false
  encoderStack device "LLaMA-style decoder-only stack (RoPE, GQA)" true
  decoderStack device "encoder-decoder decoder stack" false
  decoderStack device "T5-style decoder stack (position bias)" true
  languageModel device "nn.CausalTransformer GPT-style model, Decoder.decode" gpt
  languageModel device "nn.CausalTransformer LLaMA-style model, Decoder.decode" llama
  checkAttentionRoute device

end TorchLeanTest.Models.Decode

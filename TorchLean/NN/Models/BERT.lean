/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Loss

/-!
# BERT: a bidirectional Transformer encoder with masked-LM and next-sentence heads

BERT (Devlin et al., Section 3) pretrains a Transformer encoder on two tasks at once. The input is
a pair of sentences packed into one sequence, `[CLS] A [SEP] B [SEP]`. Every token gets the sum of
three embeddings, its token's, its segment's (sentence `A` or `B`) and its position's, followed by
a LayerNorm (Section 3, Figure 2). The encoder is the post-norm Transformer encoder of Vaswani et
al. with GELU and no mask, so every position attends to both sides. The masked language model
(MLM) predicts the original token at the positions replaced by `[MASK]`, and next-sentence
prediction (NSP) classifies from the final state of `[CLS]` whether `B` follows `A`.

`nn.bert config batchShape` builds the parts of an `nn.BERT` from existing builders: a token table
and a segment table (`nn.embedding`), the learned positions, LayerNorm and dropout of the summed
embeddings and the encoder (`nn.learnedPositionalEmbedding`, `nn.layerNorm`,
`nn.transformerEncoder`), the MLM head, BERT's transform (dense, GELU, LayerNorm) and an affine
decoder onto the vocabulary at every position, and the NSP head, the pooler (dense, tanh) and an
affine classifier on the final state of position `0`, as `BertPooler` reads it. Its models share
one state: `BERT.mlm` gives the MLM logits, `[sequenceLength, vocabularySize]` per sequence,
`BERT.nsp` the two NSP logits per sequence, `IsNext` first, and `BERT.objective` the pretraining
loss `Loss.bert` of both, for `nn.ObjectiveModule`.

A model reads its tokens as token ids, a data input in `Fin vocabularySize` looked up in the token
table (`BERT.Tokens.ids`), or as coefficients over the vocabulary at each position, a value input
whose rows weight the rows of the table (`BERT.Tokens.dense`), a one-hot row selecting its token.
The segments are a value input of coefficients over the segments at each position, one-hot for a
hard segment. `Loss.bert` takes the original tokens as ids, the mask of the masked positions and
the one-hot NSP labels. Gradients come from the autograd tape.

Where we differ from the paper and Hugging Face's `BertForPreTraining`: the MLM decoder has its own
weights instead of the transposed token table, the LayerNorm epsilon `normEpsilon` defaults to
`nn.layerNorm`'s `1e-5` instead of `1e-12`, and the GELU is its tanh approximation, the one of the
original TensorFlow code. `BERT.Config.base` and `BERT.Config.large` are the two sizes of Section 3.

References:

- J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional
  Transformers for Language Understanding", NAACL 2019. https://arxiv.org/abs/1810.04805
- A. Vaswani et al., "Attention Is All You Need", NIPS 2017. https://arxiv.org/abs/1706.03762
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean

open Ops

namespace nn

/-- The sizes and options of `nn.bert`. PyTorch analogue: Hugging Face's `BertConfig`. -/
structure BERT.Config where
  /-- Positions per sequence, `[CLS]` and both `[SEP]` included (`max_position_embeddings`). -/
  sequenceLength : Nat
  /-- Tokens of the vocabulary, the special tokens included (`vocab_size`). -/
  vocabularySize : Nat
  /-- Segment kinds (`type_vocab_size`). -/
  segmentCount : Nat := 2
  /-- Attention heads per layer (`num_attention_heads`). -/
  headCount : Nat
  /-- Width of each head; the model width is `headCount * headWidth` (`hidden_size`). -/
  headWidth : Nat
  /-- Hidden width of each feed-forward network (`intermediate_size`). -/
  feedForwardWidth : Nat
  /-- Encoder layers (`num_hidden_layers`). -/
  layerCount : Nat
  /-- Feed-forward and MLM-transform activation (`hidden_act`). -/
  activation : Activation.Kind := .geluTanh
  /-- The epsilon of every LayerNorm: the embeddings', each layer's two and the MLM transform's
  (`layer_norm_eps`, `1e-12` in BERT's checkpoints), by default `normalizationEpsilon` (`1e-5`).
  Must be positive. -/
  normEpsilon : Rat := normalizationEpsilon
  /-- Dropout on the embeddings and on each residual branch (`hidden_dropout_prob`). -/
  dropout? : Option Float := none
  /-- Dropout on the attention probabilities (`attention_probs_dropout_prob`). -/
  attentionDropout? : Option Float := none
  /-- Initialization of the embeddings and the encoder's weights; `none` gives the embeddings
  `.uniform (-0.02) 0.02` and the encoder its layers' defaults. -/
  parameterInit? : Option Init.Scheme := none

/-- How a model of `nn.BERT` reads its tokens. -/
inductive BERT.Tokens where
  /-- Token ids, a data input of entries in `Fin vocabularySize`, looked up in the token table
  (`functional.embedding`). -/
  | ids
  /-- Coefficients over the vocabulary at each position, a value input whose rows weight the rows
  of the token table (`Embedding.toSequential`); a one-hot row is its token. -/
  | dense

namespace BERT.Config

/-- BERT-Base of Section 3: 12 layers, width 768, 12 heads, 110M parameters, on the WordPiece
vocabulary of 30522 tokens and 512 positions, with the paper's dropout `0.1`. -/
def base : BERT.Config :=
  { sequenceLength := 512, vocabularySize := 30522, headCount := 12, headWidth := 64
    feedForwardWidth := 3072, layerCount := 12, dropout? := some 0.1
    attentionDropout? := some 0.1 }

/-- BERT-Large of Section 3: 24 layers, width 1024, 16 heads, 340M parameters. -/
def large : BERT.Config :=
  { base with headCount := 16, feedForwardWidth := 4096, layerCount := 24 }

/-- The model width `headCount * headWidth`. -/
def modelWidth (config : BERT.Config) : Nat := config.headCount * config.headWidth

/-- The encoder layer: post-norm, biased attention, `activation`, `dropout?`. -/
def layer (config : BERT.Config) : TransformerEncoderLayer.Config :=
  { headCount := config.headCount
    headWidth := config.headWidth
    feedForwardWidth := config.feedForwardWidth
    activation := config.activation
    dropout? := config.dropout?
    attentionDropout? := config.attentionDropout?
    attentionInputBias := true
    attentionOutputBias := true
    weightInit? := config.parameterInit?
    normEpsilon := config.normEpsilon }

/-- Check that the lengths and the vocabulary are positive, and the encoder layer. -/
def validate (config : BERT.Config) : Except String Unit := do
  if config.sequenceLength = 0 then
    throw "BERT: sequence length must be positive"
  if config.vocabularySize = 0 then
    throw "BERT: vocabulary size must be positive"
  if config.segmentCount = 0 then
    throw "BERT: segment count must be positive"
  config.layer.validate (kind := "BERT")

/-- The positions of `batchShape` sequences: the shape of the token ids, the MLM labels and the
mask. -/
abbrev tokenShape (config : BERT.Config) (batchShape : Shape := []) : Shape :=
  batchShape ++ [config.sequenceLength]

/-- Per position one entry per token: the dense tokens and the MLM logits. -/
abbrev vocabularyShape (config : BERT.Config) (batchShape : Shape := []) : Shape :=
  config.tokenShape batchShape ++ [config.vocabularySize]

/-- Per position one coefficient per segment: the segments. -/
abbrev segmentShape (config : BERT.Config) (batchShape : Shape := []) : Shape :=
  config.tokenShape batchShape ++ [config.segmentCount]

/-- Per position a vector of the model width: the embeddings and the hidden states. -/
abbrev hiddenShape (config : BERT.Config) (batchShape : Shape := []) : Shape :=
  config.tokenShape batchShape ++ [config.modelWidth]

/-- Per sequence the two NSP logits or labels, `IsNext` first. -/
abbrev nspShape (_config : BERT.Config) (batchShape : Shape := []) : Shape :=
  batchShape ++ [2]

/-- The value inputs of a model reading its tokens as `tokens`: the dense tokens, if so read, then
the segments. -/
def valueInputs (config : BERT.Config) (tokens : BERT.Tokens) (batchShape : Shape := []) :
    List Shape :=
  match tokens with
  | .ids => [config.segmentShape batchShape]
  | .dense => [config.vocabularyShape batchShape, config.segmentShape batchShape]

/-- The data inputs of a model reading its tokens as `tokens`: the token ids, if so read. -/
def dataInputs (config : BERT.Config) (tokens : BERT.Tokens) (batchShape : Shape := []) :
    List Shape :=
  match tokens with
  | .ids => [config.tokenShape batchShape]
  | .dense => []

end BERT.Config

/--
BERT for pretraining on `batchShape` sequences: the parts from `nn.bert`, whose models
(`BERT.mlm`, `BERT.nsp`, `BERT.objective`) share one state (`BERT.toStateSpec`), the token table,
the segment table, the encoder, the MLM head and the NSP head. PyTorch analogue: Hugging Face's
`BertForPreTraining(config)`.
-/
structure BERT (config : BERT.Config) (batchShape : Shape := []) where
  /-- The token table, one row per token (`word_embeddings`). -/
  tokenTable : Embedding config.vocabularySize config.modelWidth
  /-- The segment table, one row per segment (`token_type_embeddings`). -/
  segmentTable : Embedding config.segmentCount config.modelWidth
  /-- The learned positions, the LayerNorm and dropout of the summed embeddings, the encoder. -/
  encoder : Sequential (config.hiddenShape batchShape) (config.hiddenShape batchShape)
  /-- The MLM head at every position: the transform (dense, activation, LayerNorm), the decoder. -/
  mlmHead : Sequential (config.hiddenShape batchShape) (config.vocabularyShape batchShape)
  /-- The NSP head on the final state of position `0`: the pooler (dense, tanh), the classifier. -/
  nspHead : Sequential (batchShape ++ [config.modelWidth]) (config.nspShape batchShape)

namespace BERT

variable {config : BERT.Config} {batchShape : Shape}

/-- The state shapes of the models of `bert`: the token table, the segment table, the encoder, the
MLM head and the NSP head. -/
abbrev stateShapes (bert : BERT config batchShape) : List Shape :=
  [config.vocabularySize, config.modelWidth] :: [config.segmentCount, config.modelWidth] ::
    (Sequential.stateShapes bert.encoder ++
      (Sequential.stateShapes bert.mlmHead ++ Sequential.stateShapes bert.nspHead))

/-- The state of the models of `bert`: the states of its parts in the order of `stateShapes`, with
their initializers, roles and checks. -/
def toStateSpec (bert : BERT config batchShape) : StateSpec where
  kind := "BERT"
  stateShapes := bert.stateShapes
  init := .cons (Embedding.init bert.tokenTable) (.cons (Embedding.init bert.segmentTable)
    ((Sequential.init bert.encoder).append
      ((Sequential.init bert.mlmHead).append (Sequential.init bert.nspHead))))
  roles := .cons (Embedding.role bert.tokenTable) (.cons (Embedding.role bert.segmentTable)
    ((Sequential.roles bert.encoder).append
      ((Sequential.roles bert.mlmHead).append (Sequential.roles bert.nspHead))))
  validateConfig := do
    Embedding.validateConfig bert.tokenTable
    Embedding.validateConfig bert.segmentTable
    Sequential.validate bert.encoder
    Sequential.validate bert.mlmHead
    Sequential.validate bert.nspHead

section Forward

variable {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- The final hidden states of `bert` from `state` on the inputs of a model reading its tokens as
`tokens`: the token embeddings plus the segment embeddings, then the encoder. -/
def hidden (bert : BERT config batchShape) (mode : Mode) (tokens : BERT.Tokens)
    (state : Pack (Ref (m := m) (α := α)) bert.stateShapes)
    (inputs : Pack (Ref (m := m) (α := α)) (config.valueInputs tokens batchShape))
    (data : Pack (fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
      (config.dataInputs tokens batchShape)) :
    m (Ref (m := m) (α := α) (config.hiddenShape batchShape)) := do
  let tokenTable := state.head
  let segmentTable := state.tail.head
  let (encoderState, _) := Pack.split (F := Ref (m := m) (α := α))
    (ss₁ := Sequential.stateShapes bert.encoder) state.tail.tail
  let (embeddings, segments) ← (match tokens, inputs, data with
    | .ids, .cons segments .nil, .cons ids .nil => do
        let embeddings ← functional.embedding (m := m) (α := α) ids tokenTable
        pure (embeddings, segments)
    | .dense, .cons coefficients (.cons segments .nil), .nil => do
        let embeddings ← Sequential.forwardState
          (model := Embedding.toSequential bert.tokenTable (config.tokenShape batchShape))
          (α := α) (m := m) mode (.cons tokenTable .nil) coefficients
        pure (embeddings, segments) :
    m (Ref (m := m) (α := α) (config.hiddenShape batchShape) ×
      Ref (m := m) (α := α) (config.segmentShape batchShape)))
  let segmentEmbeddings ← Sequential.forwardState
    (model := Embedding.toSequential bert.segmentTable (config.tokenShape batchShape))
    (α := α) (m := m) mode (.cons segmentTable .nil) segments
  let embeddings ← Ops.apply (m := m) (α := α) (.add (s := config.hiddenShape batchShape))
    (embeddings, segmentEmbeddings, ())
  Sequential.forwardState (model := bert.encoder) (α := α) (m := m) mode encoderState embeddings

/-- The MLM logits of `bert` from `state` at the final hidden states `hidden`. -/
def mlmLogits (bert : BERT config batchShape) (mode : Mode)
    (state : Pack (Ref (m := m) (α := α)) bert.stateShapes)
    (hidden : Ref (m := m) (α := α) (config.hiddenShape batchShape)) :
    m (Ref (m := m) (α := α) (config.vocabularyShape batchShape)) :=
  let (mlmState, _) := Pack.split (F := Ref (m := m) (α := α))
    (ss₁ := Sequential.stateShapes bert.mlmHead)
    (Pack.split (F := Ref (m := m) (α := α)) (ss₁ := Sequential.stateShapes bert.encoder)
      state.tail.tail).2
  Sequential.forwardState (model := bert.mlmHead) (α := α) (m := m) mode mlmState hidden

/-- The NSP logits of `bert` from `state` at the final hidden states `hidden`: the NSP head on the
final state of position `0` of each sequence. -/
def nspLogits (bert : BERT config batchShape) (mode : Mode)
    (state : Pack (Ref (m := m) (α := α)) bert.stateShapes)
    (hidden : Ref (m := m) (α := α) (config.hiddenShape batchShape)) :
    m (Ref (m := m) (α := α) (config.nspShape batchShape)) := do
  let (_, nspState) := Pack.split (F := Ref (m := m) (α := α))
    (ss₁ := Sequential.stateShapes bert.mlmHead)
    (Pack.split (F := Ref (m := m) (α := α)) (ss₁ := Sequential.stateShapes bert.encoder)
      state.tail.tail).2
  let axis : Fin (config.hiddenShape batchShape).rank :=
    ⟨batchShape.length, by simp [Shape.rank_eq_length]⟩
  -- `BERT.Config.validate` rejects an empty sequence, so the zeros never run.
  let first : Ref (m := m) (α := α) (batchShape ++ [config.modelWidth]) ←
    if hLength : config.sequenceLength = 0 then
      Ops.const (m := m) (α := α) (Tensor.zeros _)
    else do
      let row ← functional.narrow (m := m) (α := α) hidden axis 0 1
        (by simpa [Shape.extent, axis] using Nat.one_le_iff_ne_zero.mpr hLength)
      Ops.apply (m := m) (α := α)
        (.reshape (s := (config.hiddenShape batchShape).set axis 1)
          (t := batchShape ++ [config.modelWidth]) (by simp [axis, Shape.size_append]))
        (row, ())
  Sequential.forwardState (model := bert.nspHead) (α := α) (m := m) mode nspState first

end Forward

/-- The model of `bert` reading its tokens as `tokens` whose output is `readout` of the final
hidden states, labeled `kind`. -/
def readoutModel (bert : BERT config batchShape) (tokens : BERT.Tokens) {τ : Shape}
    (kind : String)
    (readout : Mode → ∀ {α : Type}, [Storage α] → [Context α] →
      ∀ {m : Type → Type}, [Monad m] → [Ops (m := m) (α := α)] →
        Pack (Ref (m := m) (α := α)) bert.stateShapes →
          Ref (m := m) (α := α) (config.hiddenShape batchShape) → m (Ref (m := m) (α := α) τ)) :
    Model (config.valueInputs tokens batchShape) (config.dataInputs tokens batchShape)
      (Fin config.vocabularySize) τ :=
  { bert.toStateSpec with
    kind := kind
    forward := fun mode {α} _ _ {m} _ _ =>
      CurriedRef.curry (Ref := Ref (m := m) (α := α))
        (ss := bert.stateShapes ++ config.valueInputs tokens batchShape)
        (β := CurriedRef
          (fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
          (config.dataInputs tokens batchShape) (m (Ref (m := m) (α := α) τ)))
        fun arguments =>
          let (state, inputs) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := bert.stateShapes) (ss₂ := config.valueInputs tokens batchShape) arguments
          CurriedRef.curry
            (Ref := fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
            (ss := config.dataInputs tokens batchShape) fun data => do
              let hidden ← bert.hidden (α := α) (m := m) mode tokens state inputs data
              readout mode (α := α) (m := m) state hidden }

/-- The MLM logits of `bert` reading its tokens as `tokens`, `[sequenceLength, vocabularySize]`
per sequence. PyTorch analogue: the `prediction_logits` of `BertForPreTraining`. -/
def mlm (bert : BERT config batchShape) (tokens : BERT.Tokens := .ids) :
    Model (config.valueInputs tokens batchShape) (config.dataInputs tokens batchShape)
      (Fin config.vocabularySize) (config.vocabularyShape batchShape) :=
  bert.readoutModel tokens "BERT.mlm" fun mode {_} _ _ {_} _ _ state hidden =>
    bert.mlmLogits mode state hidden

/-- The NSP logits of `bert` reading its tokens as `tokens`, two per sequence, `IsNext` first.
PyTorch analogue: the `seq_relationship_logits` of `BertForPreTraining`. -/
def nsp (bert : BERT config batchShape) (tokens : BERT.Tokens := .ids) :
    Model (config.valueInputs tokens batchShape) (config.dataInputs tokens batchShape)
      (Fin config.vocabularySize) (config.nspShape batchShape) :=
  bert.readoutModel tokens "BERT.nsp" fun mode {_} _ _ {_} _ _ state hidden =>
    bert.nspLogits mode state hidden

end BERT

/--
BERT for pretraining over `batchShape` sequences: the token and segment tables, the learned
positions, LayerNorm and dropout of the summed embeddings, the encoder, the MLM head and the NSP
head, drawn from the builder's seeds in that order. Read it through `BERT.mlm`, `BERT.nsp` and
`BERT.objective`. PyTorch analogue: Hugging Face's `BertForPreTraining(config)`.

Example:
```lean
-- Sequences of 8 positions over 10 tokens, two layers of two heads of width 8.
def model : nn.Builder (nn.BERT { sequenceLength := 8, vocabularySize := 10, headCount := 2,
    headWidth := 8, feedForwardWidth := 32, layerCount := 2 } [32]) :=
  nn.bert _ (batchShape := [32])
```
-/
def bert (config : BERT.Config) (batchShape : Shape := []) : Builder (BERT config batchShape) :=
  match config.validate with
  | .error message =>
      pure
        { tokenTable := Embedding.invalid _ _ message
          segmentTable := Embedding.invalid _ _ message
          encoder := Sequential.invalid _ _ "BERT" message
          mlmHead := Sequential.invalid _ _ "BERT" message
          nspHead := Sequential.invalid _ _ "BERT" message }
  | .ok () => do
      let tokens := config.tokenShape batchShape
      let width := config.modelWidth
      let embeddingInit := config.parameterInit?.getD (.uniform (-0.02) 0.02)
      -- The tables live in `Type`, the parts in `Type 1`.
      let ⟨tokenTable⟩ ← (embedding config.vocabularySize width
        { weightInit := embeddingInit }).map ULift.up
      let ⟨segmentTable⟩ ← (embedding config.segmentCount width
        { weightInit := embeddingInit }).map ULift.up
      let position ← learnedPositionalEmbedding batchShape
        (sequenceLength := config.sequenceLength) (embeddingWidth := width)
        { init := embeddingInit }
      let embeddingNorm ← layerNorm tokens (normalized := [width]) (eps := config.normEpsilon)
      let embeddingDropout : Sequential (tokens ++ [width]) (tokens ++ [width]) ←
        match config.dropout? with
        | none => pure (Sequential.id _)
        | some p => dropout p
      let encoder ← transformerEncoder { layerCount := config.layerCount, layer := config.layer }
        (batchShape := batchShape) (sequenceLength := config.sequenceLength) (modelWidth := width)
      let linearInit : Linear.Config := { weightInit? := config.parameterInit? }
      let transform ← linear width width (batchShape := tokens) (config := linearInit)
      let transformActivation ← activation (s := tokens ++ [width]) config.activation
      let transformNorm ← layerNorm tokens (normalized := [width]) (eps := config.normEpsilon)
      let decoder ← linear width config.vocabularySize (batchShape := tokens)
        (config := linearInit)
      let pooler ← linear width width (batchShape := batchShape) (config := linearInit)
      let poolerActivation ← activation (s := batchShape ++ [width]) .tanh
      let classifier ← linear width 2 (batchShape := batchShape) (config := linearInit)
      let position : Sequential (tokens ++ [width]) (tokens ++ [width]) := by
        simpa [tokens] using position
      let encoder : Sequential (tokens ++ [width]) (tokens ++ [width]) := by
        simpa [tokens] using encoder
      pure
        { tokenTable, segmentTable
          encoder := position >>> embeddingNorm >>> embeddingDropout >>> encoder
          mlmHead := transform >>> transformActivation >>> transformNorm >>> decoder
          nspHead := pooler >>> poolerActivation >>> classifier }

end nn

namespace Loss

/-- BERT's pretraining loss of the MLM logits `mlm` and the NSP logits `nsp` of `BERT.mlm` and
`BERT.nsp`: the MLM cross-entropy against the original tokens `labels` at the positions of `mask`,
summed and divided by the number of masked positions, the sum of `mask`, plus the mean over the
sequences of the NSP cross-entropy against the one-hot labels `next`. `mask` holds `1` at a masked
position and `0` elsewhere. A position of mask `0` adds zero and sends no gradient to its logits
even where its term is infinite, as where its label's logit lies more than the largest finite value
below the largest logit, and a NaN term stays a NaN. With no masked position the sum is divided by
`1` in place of `0`, so the MLM term is zero, where Hugging Face's mean over no position is a NaN.
The MLM log-probabilities are those of `Op.logSoftmax`, normalized in one level, as in
`crossEntropy` with labels: a masked position whose tail exponentials all round to zero, as at
the binary64 logits `[0, -746, -746, -746, -746]` and the label `0`, adds `0` and sends no
gradient, where the exact term rounds to `2^-1074`. The NSP term, against one-hot weights, is
normalized in two levels. The CPU and CUDA tapes both run every operator of the loss. PyTorch
analogue: the `loss` of `BertForPreTraining`, whose labels `-100` are the positions of mask `0`
here. -/
def bert {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batchShape : Shape} {sequenceLength vocabularySize : Nat}
    (mlm : Ref (m := m) (α := α) (batchShape ++ [sequenceLength] ++ [vocabularySize]))
    (labels : Ops.DataRef (m := m) (α := α) (Fin vocabularySize) (batchShape ++ [sequenceLength]))
    (mask : Ref (m := m) (α := α) (batchShape ++ [sequenceLength]))
    (nsp next : Ref (m := m) (α := α) (batchShape ++ [2])) :
    m (Ref (m := m) (α := α) Shape.scalar) :=
  let tokens := batchShape ++ [sequenceLength]
  letI : Shape.AxisInBounds tokens.rank (tokens ++ [vocabularySize]) :=
    ⟨by simp [Shape.rank_eq_length]⟩
  letI : Shape.AxisInBounds batchShape.rank (batchShape ++ [2]) :=
    ⟨by simp [Shape.rank_eq_length]⟩
  do
  let logProbs ← Ops.apply (m := m) (α := α)
    (.logSoftmax (s := tokens ++ [vocabularySize]) ⟨tokens.rank, Shape.AxisInBounds.proof⟩)
    (mlm, ())
  let losses ← nll (m := m) (α := α) (leading := tokens) (trailing := [])
    (classes := vocabularySize) tokens.rank rfl logProbs ((List.append_nil tokens).symm ▸ labels)
    (reduction := none)
  let losses := Ops.Ref.cast (m := m) (α := α) (List.append_nil tokens) losses
  -- A term's value is replaced by its minimum with a bound: `+∞` where `mask` is nonzero, so the
  -- term is unchanged, and the larger of `0` and the term with NaN and infinities read as `0`
  -- where `mask` is zero, so an infinite term becomes finite and its product with the mask zero.
  -- Over `ℝ`, where `1 / 0 = 0`, the bound is the larger of `0` and the term. The term carries the
  -- gradient through `straightThrough`, so the minimum's tie rule never reaches it. No CUDA entry
  -- compares values, so the mask cannot become the condition of a selection there.
  let infinity ← nn.functional.full (m := m) (α := α) tokens (1 / 0 : α)
  let magnitude ← Ops.apply (m := m) (α := α) (.abs (s := tokens)) (mask, ())
  let scaled ← Ops.apply (m := m) (α := α) (.mul (s := tokens)) (magnitude, infinity, ())
  let zero := Ops.dataConst (m := m) (α := α) (Tensor.scalar (0 : α))
  let top := Ops.dataConst (m := m) (α := α) (Tensor.scalar (1 / 0 : α))
  let active ← Ops.apply (m := m) (α := α) (.nanToNum (s := tokens))
    (scaled, .data zero, .data top, .data top, ())
  let finite ← Ops.apply (m := m) (α := α) (.nanToNum (s := tokens))
    (losses, .data zero, .data zero, .data zero, ())
  let bound ← Ops.apply (m := m) (α := α) (.maximum (s := tokens)) (active, finite, ())
  let value ← Ops.apply (m := m) (α := α) (.minimum (s := tokens)) (losses, bound, ())
  let bounded ← Ops.apply (m := m) (α := α) (.straightThrough (s := tokens)) (losses, value, ())
  let masked ← Ops.apply (m := m) (α := α) (.mul (s := tokens)) (bounded, mask, ())
  let maskedSum ← reduce (m := m) (α := α) masked .sum
  let maskedCount ← reduce (m := m) (α := α) mask .sum
  let one ← Ops.const (m := m) (α := α) (Tensor.scalar (1 : α))
  let maskedCount ← Ops.apply (m := m) (α := α) (.maximum (s := Shape.scalar))
    (maskedCount, one, ())
  let maskedLoss ← Ops.apply (m := m) (α := α) (.div (s := Shape.scalar) .none)
    (maskedSum, maskedCount, ())
  let nextLoss ← crossEntropy (m := m) (α := α) batchShape.rank nsp (.weights next)
  Ops.apply (m := m) (α := α) (.add (s := Shape.scalar)) (maskedLoss, nextLoss, ())

end Loss

namespace nn

namespace BERT

variable {config : BERT.Config} {batchShape : Shape}

/--
BERT's pretraining objective (`Loss.bert`) over the state of `bert`, reading its tokens as `tokens`:
its inputs are those of `BERT.mlm`, then the mask of the masked positions and the one-hot NSP
labels, and its data those of `BERT.mlm`, then the original tokens. Training mode is the default.
-/
def objective (bert : BERT config batchShape) (tokens : BERT.Tokens := .ids)
    (mode : Mode := .train) :
    ObjectiveDef (Fin config.vocabularySize) bert.stateShapes
      (config.valueInputs tokens batchShape ++
        [config.tokenShape batchShape, config.nspShape batchShape])
      (config.dataInputs tokens batchShape ++ [config.tokenShape batchShape]) :=
  { init := bert.toStateSpec.init
    roles := bert.toStateSpec.roles
    validate := bert.toStateSpec.validate
    loss := fun {α} _ _ {m} _ _ =>
      CurriedRef.curry (Ref := Ref (m := m) (α := α))
        (ss := bert.stateShapes ++ (config.valueInputs tokens batchShape ++
          [config.tokenShape batchShape, config.nspShape batchShape]))
        (β := CurriedRef
          (fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
          (config.dataInputs tokens batchShape ++ [config.tokenShape batchShape])
          (m (Ref (m := m) (α := α) Shape.scalar)))
        fun arguments =>
          let (state, inputsAndTargets) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := bert.stateShapes) arguments
          let (inputs, targets) := Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := config.valueInputs tokens batchShape) inputsAndTargets
          CurriedRef.curry
            (Ref := fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
            (ss := config.dataInputs tokens batchShape ++ [config.tokenShape batchShape])
            fun dataAndLabels => do
              let (data, labels) := Pack.unsnoc
                (F := fun s => Ops.DataRef (m := m) (α := α) (Fin config.vocabularySize) s)
                (ss := config.dataInputs tokens batchShape) dataAndLabels
              let hidden ← bert.hidden (α := α) (m := m) mode tokens state inputs data
              let mlm ← bert.mlmLogits (α := α) (m := m) mode state hidden
              let nsp ← bert.nspLogits (α := α) (m := m) mode state hidden
              TorchLean.Loss.bert (m := m) (α := α) (batchShape := batchShape)
                (sequenceLength := config.sequenceLength)
                (vocabularySize := config.vocabularySize) mlm labels targets.head nsp
                targets.tail.head }

end BERT

end nn

end TorchLean

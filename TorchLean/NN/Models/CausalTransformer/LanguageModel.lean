/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.CausalTransformer

/-!
# Causal Transformer Runtime Support

`indexed` builds a complete causal Transformer over bounded token indices. Its vocabulary head is
an independent affine map by default, and with `tieWordEmbeddings := true`, the
`tie_word_embeddings` flag of a Hugging Face Transformers configuration, the token lookup and the
output projection share one matrix. `objective` pairs either model with next-token cross entropy.

The tied head computes the logits as `h Eᵀ` from the token table `E`, with no output bias: one
`nn.functional.linear` whose weight is the `(vocabulary × width)` table. That's the head of GPT-2's
released code (`src/model.py` multiplies by `wte` transposed), and the weight sharing of Press and
Wolf (2017). `objective` scores the logits at position `i` against `targets` at position `i`, so the
caller shifts the sequence by one token before passing it. With the default `.mean` the loss
averages over every position of every sequence, the value `torch.nn.CrossEntropyLoss` (PyTorch 2.8
docs) returns for its default `reduction='mean'` when no class `weight` is given.

References:
- Ofir Press and Lior Wolf (2017), "Using the Output Embedding to Improve Language Models",
  EACL 2017, arXiv:1608.05859.
-/

@[expose] public section

open TorchLean.Shape (size_append)

namespace TorchLean

open TorchLean.Tensor

namespace nn
namespace CausalTransformer

/-- State layout for a model whose token lookup and vocabulary projection share one matrix. -/
abbrev tiedStateShapes (config : Config)
    {batchShape : Shape}
    (body : nn.Sequential
      (config.embeddingShape batchShape)
      (config.embeddingShape batchShape)) :
    List Shape :=
  [config.vocabularySize, config.modelWidth] :: nn.Sequential.stateShapes body

/-- Look up tokens, run the hidden body and project with the transposed embedding table, the
weight of one `functional.linear` over the token positions. -/
def tiedForward
    {α : Type} [TorchLean.Storage α] [Context α]
    {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)]
    (mode : nn.Mode)
    (config : Config)
    {batchShape : Shape}
    (body : nn.Sequential
      (config.embeddingShape batchShape)
      (config.embeddingShape batchShape))
    (state : Pack (Ops.Ref (m := m) (α := α))
      (tiedStateShapes config body))
    (tokens : Ops.DataRef
      (m := m) (α := α) (Fin config.vocabularySize) (config.tokenShape batchShape)) :
    m (Ops.Ref
      (m := m) (α := α) (config.vocabularyShape batchShape)) := do
  let .cons tokenEmbedding bodyState := state
  let computedEmbeddings ← functional.embedding
    (m := m) (α := α) (vocabularySize := config.vocabularySize)
    (embeddingWidth := config.modelWidth) tokens tokenEmbedding
  let embeddings : Ops.Ref
      (m := m) (α := α) (config.embeddingShape batchShape) := by
    simpa [Config.tokenShape, Config.embeddingShape] using
      computedEmbeddings
  let hidden ← Sequential.forwardState
    (model := body) (α := α) (m := m) mode bodyState embeddings
  let logits ← functional.linear (m := m) (α := α) (leadingShape := config.tokenShape batchShape)
    (by simpa [Config.embeddingShape, Config.tokenShape] using hidden) tokenEmbedding
  pure (by simpa [Config.vocabularyShape, Config.tokenShape] using logits)

/-- Assemble a complete tied-weight indexed model from one table and one hidden body. -/
def tiedModel
    (config : Config)
    {batchShape : Shape}
    (table : nn.Embedding config.vocabularySize config.modelWidth)
    (body : nn.Sequential
      (config.embeddingShape batchShape)
      (config.embeddingShape batchShape)) :
    nn.IndexedModel (config.tokenShape batchShape) (config.vocabularyShape batchShape)
      (Fin config.vocabularySize) :=
  { kind := "CausalTransformer.tied"
    stateShapes := tiedStateShapes config body
    init := .cons (nn.Embedding.init table) (Sequential.init body)
    roles := .cons (nn.Embedding.role table) (Sequential.roles body)
    validateConfig := do
      config.validate
      nn.Sequential.validate body
    forward := fun mode {α} _ _ {m} _ _ =>
      CurriedRef.curry
        (Ref := Ops.Ref (m := m) (α := α))
        (ss := tiedStateShapes config body ++ [])
        (β := CurriedRef
          (fun s => Ops.DataRef
            (m := m) (α := α) (Fin config.vocabularySize) s)
          [config.tokenShape batchShape]
          (m (Ops.Ref
            (m := m) (α := α) (config.vocabularyShape batchShape))))
        (fun arguments => fun tokens =>
          let (state, _) := Pack.split (F := Ops.Ref (m := m) (α := α))
            (ss₁ := tiedStateShapes config body) (ss₂ := []) arguments
          tiedForward (m := m) (α := α) mode config body state tokens) }

/--
Build a complete indexed-token causal Transformer.

The token table, hidden Transformer and vocabulary head draw from one builder seed stream. With
the default `tieWordEmbeddings := false` the head is the independent affine map of
`fromEmbeddings`. With `true` the logits are the hidden states times the transposed token table
(`tiedModel`), so token lookup and output projection share one matrix and the head draws no seeds.
The returned model is the single value used by training, checkpointing, and prediction.
-/
def indexed (config : Config)
    (batchShape : Shape := []) (tieWordEmbeddings : Bool := false) :
    nn.Builder
      (nn.IndexedModel (config.tokenShape batchShape) (config.vocabularyShape batchShape)
        (Fin config.vocabularySize)) :=
  fun stream =>
    match config.validate with
    | .error message =>
        (nn.Model.invalid
          (if tieWordEmbeddings then "CausalTransformer.tied" else "CausalTransformer.indexed")
          message, stream)
    | .ok () =>
        let (table, afterTable) :=
          nn.embedding config.vocabularySize config.modelWidth
            { weightInit := config.embeddingInit } stream
        if tieWordEmbeddings then
          let (bodyModel, afterBody) := body config batchShape afterTable
          (tiedModel config table bodyModel, afterBody)
        else
          let lookup : nn.IndexedModel
              (config.tokenShape batchShape) (config.embeddingShape batchShape)
              (Fin config.vocabularySize) := by
            simpa [Config.tokenShape, Config.embeddingShape, List.append_assoc] using
              nn.Embedding.toIndexedModel table (config.tokenShape batchShape)
          let (rest, afterRest) := fromEmbeddings config batchShape afterTable
          (lookup.andThen rest, afterRest)

/--
Pair a complete indexed-token causal Transformer with next-token cross entropy.

Inputs and targets are bounded token tensors with `batchShape` followed by the sequence axis.
-/
def objective
    (config : Config)
    {batchShape : Shape}
    (model : nn.IndexedModel
      (config.tokenShape batchShape)
      (config.vocabularyShape batchShape)
      (Fin config.vocabularySize))
    (reduction : TorchLean.Loss.Reduction := .mean)
    (mode : nn.Mode := .train) :
    ObjectiveDef (Fin config.vocabularySize)
      model.stateShapes [] [config.tokenShape batchShape, config.tokenShape batchShape] :=
  { init := model.init
    roles := model.roles
    validate := model.validate
    validateDataInputs := fun
      | .cons tokens (.cons _targets .nil) => model.validateInput (.cons tokens .nil)
    loss := fun {α} => by
      intro _ _
      exact fun {m} _ _ =>
        CurriedRef.curry
          (Ref := Ops.Ref (m := m) (α := α))
          (ss := model.stateShapes ++ ([] : List Shape))
          (β := CurriedRef
            (fun s => Ops.DataRef
              (m := m) (α := α) (Fin config.vocabularySize) s)
            [config.tokenShape batchShape, config.tokenShape batchShape]
            (m (Ops.Ref (m := m) (α := α) [])))
          (fun arguments => fun tokens => fun targets => (do
            let withInput := CurriedRef.uncurry
              (Ref := Ops.Ref (m := m) (α := α))
              (ss := model.stateShapes ++ ([] : List Shape))
              (β := CurriedRef
                (fun s => Ops.DataRef
                  (m := m) (α := α) (Fin config.vocabularySize) s)
                [config.tokenShape batchShape]
                (m (Ops.Ref
                  (m := m) (α := α) (config.vocabularyShape batchShape))))
              (model.forward mode (α := α) (m := m)) arguments
            let logits ← withInput tokens
            let logitsIndexed : Ops.Ref (m := m) (α := α)
                ((config.tokenShape batchShape) ++ [config.vocabularySize]) := by
              simpa [Config.vocabularyShape, Config.tokenShape, List.append_assoc] using logits
            let targetsIndexed : Ops.DataRef
                (m := m) (α := α) (Fin config.vocabularySize)
                ((config.tokenShape batchShape) ++ []) := by
              simpa using targets
            TorchLean.Loss.crossEntropy (m := m) (α := α)
              (config.tokenShape batchShape).rank logitsIndexed
              (.labels (leading := config.tokenShape batchShape) (trailing := []) targetsIndexed)
              (reduction := reduction) :
              m (Ops.Ref (m := m) (α := α) []))) }

end CausalTransformer
end nn

end TorchLean

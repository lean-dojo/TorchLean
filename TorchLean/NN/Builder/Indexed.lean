/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Layer

@[expose] public section

namespace TorchLean

/-!
# Indexed Models and Embeddings

An `IndexedModel σ τ β` is an `nn.Model` with one non-differentiable input tensor with elements of
type `β`, such as token ids in `Fin vocabularySize`, and no value inputs, so its state, composition
(`Model.andThen`), objective (`Model.Objective.fromLoss`) and module (`nn.Module`) are those of
every model. The module also holds the `Embedding` tables, which specialize to indexed models on
token ids and to sequential layers on dense coefficients. Ordinary sequential builders live in
`TorchLean.NN.Builder`.
-/

namespace nn

/-- A shape-typed model whose one input is a non-differentiable tensor over `β`. -/
abbrev IndexedModel (σ τ : Shape) (β : Type) [TorchLean.Storage β] :=
  Model [] [σ] β τ

/--
The forward program of an indexed model in a mode, over its state alone: `Model.forward`, whose
value inputs are empty.
-/
def IndexedModel.program {σ τ : Shape} {β : Type} [TorchLean.Storage β]
    (model : IndexedModel σ τ β) (mode : Mode) {α : Type} [TorchLean.Storage α] [Context α] :
    Program α model.stateShapes τ [σ] β :=
  fun {m} _ _ => by
    simpa only [List.append_nil] using model.forward mode (α := α) (m := m)

/--
A reusable embedding table with `vocabularySize` rows of length `embeddingWidth`.

The table does not fix the shape of the token tensor: `table.toIndexedModel input` specializes it
to index tensors of shape `input` with entries in `Fin vocabularySize`, and
`table.toSequential batchShape` to rows of dense coefficients over the vocabulary. Instantiating
either model allocates mutable weight storage, while the definition stays immutable, so it can be
lowered and used in proofs.
-/
structure Embedding (vocabularySize embeddingWidth : Nat) where
  private mk ::
  private initValue : Init.Source [vocabularySize, embeddingWidth]
  private roleValue : StateRole
  private validateConfigValue : Except String Unit

namespace Embedding

/--
Construct an embedding table from the initializer of its weight, its role (trainable or frozen)
and its validation verdict.
-/
opaque create {vocabularySize embeddingWidth : Nat}
    (init : Init.Source [vocabularySize, embeddingWidth])
    (role : StateRole := .trainable)
    (validateConfig : Except String Unit := pure ()) :
    Embedding vocabularySize embeddingWidth :=
  ⟨init, role, validateConfig⟩

/-- The initializer of the weight matrix. -/
opaque init {vocabularySize embeddingWidth : Nat}
    (table : Embedding vocabularySize embeddingWidth) :
    Init.Source [vocabularySize, embeddingWidth] :=
  match table with
  | ⟨source, _, _⟩ => source

/-- The role of the table: trainable, or frozen for a lookup the optimizer leaves unchanged. -/
opaque role {vocabularySize embeddingWidth : Nat}
    (table : Embedding vocabularySize embeddingWidth) : StateRole :=
  match table with
  | ⟨_, role, _⟩ => role

/-- Static configuration verdict, including errors from `Embedding.invalid`. -/
opaque validateConfig {vocabularySize embeddingWidth : Nat}
    (table : Embedding vocabularySize embeddingWidth) : Except String Unit :=
  match table with
  | ⟨_, _, validation⟩ => validation

/--
A table whose validation fails with `message`. `Embedding.toIndexedModel` turns it into a
placeholder with no parameters, and `Embedding.toSequential` into a layer whose validation fails
with `message`, so `Sequential.validate` rejects it before allocation.
-/
def invalid (vocabularySize embeddingWidth : Nat) (message : String) :
    Embedding vocabularySize embeddingWidth :=
  create (.scheme .zeros) (role := .frozen)
    (validateConfig := .error message)

/-- Construction options for a freshly initialized embedding table. -/
structure Config where
  /--
  Initialization scheme for the table.

  The default agrees with `torch.nn.Embedding.reset_parameters`: independent samples from the
  standard normal distribution. Language-model constructors normally override this with their
  architecture-specific initialization, such as GPT-2's standard deviation `0.02`.
  -/
  weightInit : Init.Scheme := .normal 0.0 1.0
  /-- Freeze the table by excluding it from reverse-mode parameter gradients. -/
  freeze : Bool := false

namespace Config

/--
Check that the vocabulary size and the embedding width are positive, for configured and
exact-weight tables alike.
-/
def validateDimensions (vocabularySize embeddingWidth : Nat) : Except String Unit := do
  if vocabularySize = 0 then
    throw "Embedding: vocabulary size must be positive"
  if embeddingWidth = 0 then
    throw "Embedding: embedding width must be positive"

/-- Validate embedding dimensions and initialization. -/
def validate (config : Config) (vocabularySize embeddingWidth : Nat) : Except String Unit := do
  validateDimensions vocabularySize embeddingWidth
  config.weightInit.validate

end Config

/--
Embedding table with the given initial weights, the typed counterpart of passing `_weight` to
`torch.nn.Embedding`.

The tensor type fixes both dimensions at compile time, and CPU and CUDA module construction start
from the same values.
-/
def fromWeight {vocabularySize embeddingWidth : Nat}
    (weight : Tensor Float [vocabularySize, embeddingWidth])
    (freeze : Bool := false) : Embedding vocabularySize embeddingWidth :=
  create (.tensor weight) (role := if freeze then .frozen else .trainable)
    (validateConfig := Config.validateDimensions vocabularySize embeddingWidth)

/-- Specialize an embedding table to a concrete index-tensor shape. -/
def toIndexedModel {vocabularySize embeddingWidth : Nat}
    (table : Embedding vocabularySize embeddingWidth) (input : Shape) :
    IndexedModel input
      (input ++ [embeddingWidth]) (Fin vocabularySize) :=
  match validateConfig table with
  | .error message => Model.invalid s!"Embedding({vocabularySize}, {embeddingWidth})" message
  | .ok () =>
      { kind := s!"Embedding({vocabularySize}, {embeddingWidth})"
        stateShapes := [[vocabularySize, embeddingWidth]]
        init := .cons (init table) .nil
        roles := .cons (role table) .nil
        forward := fun _ {α} _ _ {m} _ _ weight tokenIds =>
          functional.embedding (m := m) (α := α) (vocabularySize := vocabularySize)
            (embeddingWidth := embeddingWidth) tokenIds weight }

/--
Apply an embedding table to dense coefficients over the vocabulary: each input row `x` of length
`vocabularySize` becomes `x W` for the `[vocabularySize, embeddingWidth]` table `W`, at every index
of `batchShape`. A one-hot row selects a table row and any other row weights the rows, as for
one-hot or soft token distributions.

The table `T` keeps the layout of the lookup in `toIndexedModel`, one row per token, so the layer
transposes it into the `[embeddingWidth, vocabularySize]` weight of one `nn.functional.linear` at
the leading shape `batchShape`, with no bias: each row `x` gives `x T`, which is `Tᵀ x`.

The layer has the state, initializer, freeze bit and validation of `toIndexedModel`, and its
gradients reach the table and the coefficients through the product. The product is a sum over the
vocabulary, not a lookup: in `Float` a zero coefficient times an infinite or NaN entry is NaN, so
every row of the table enters each output.
-/
def toSequential {vocabularySize embeddingWidth : Nat}
    (table : Embedding vocabularySize embeddingWidth) (batchShape : Shape := []) :
    Sequential (batchShape ++ [vocabularySize]) (batchShape ++ [embeddingWidth]) :=
  Sequential.fromLayer
    { kind := s!"OneHotEmbedding({vocabularySize}, {embeddingWidth})"
      stateShapes := [[vocabularySize, embeddingWidth]]
      init := .cons (init table) .nil
      roles := .cons (role table) .nil
      validateConfig := validateConfig table
      forward := fun _ {α} _ _ =>
        fun {m} _ _ =>
          fun w x =>
            ((do
              let weight : Ops.Ref (m := m) (α := α) [embeddingWidth, vocabularySize] ←
                Ops.apply (m := m) (α := α)
                  (.permute (s := [vocabularySize, embeddingWidth])
                    (Shape.adjacentSwap [vocabularySize, embeddingWidth] 0)
                    (Shape.swapAdjacentAtDepth [vocabularySize, embeddingWidth] 0)
                    (by tensor_shape)) (w, ())
              functional.linear (m := m) (α := α) (leadingShape := batchShape) x weight
            ) : m (Ops.Ref (m := m) (α := α) (batchShape ++ [embeddingWidth]))) }

end Embedding

end nn
end TorchLean

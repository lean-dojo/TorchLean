/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer

/-!
# Trainer Construction

`Trainer.create` builds a `TorchLean.Trainer` from a checked model or a seedable model builder, and
the `ToModel` class lets it take either.
-/

@[expose] public section

namespace TorchLean

namespace Trainer

universe u

/--
Values accepted by `Trainer.create`: a seedable model builder or an already-built checked model, of
a tensor input (`nn.Sequential`, `indices := none`) or of one index tensor in `Fin n`
(`nn.IndexedModel`, `indices := some n`).

```lean
Trainer.create modelBuilder ...
Trainer.create alreadyBuiltModel ...
```

Only the builder uses the seed, and an already-built model passes through unchanged.
-/
class ToModel (Model : Type u)
    (input output : outParam Shape) (indices : outParam (Option Nat)) where
  /-- Materialize the model, using the seed only when the value still needs initialization. -/
  build : Nat → Model → Trainer.Model input output indices

instance {σ τ : Shape} :
    ToModel (TorchLean.nn.Sequential σ τ) σ τ none where
  build _ model := model

instance {σ τ : Shape} :
    ToModel (TorchLean.nn.Builder (TorchLean.nn.Sequential σ τ)) σ τ none where
  build seed model := TorchLean.nn.build seed model

instance {σ τ : Shape} {n : Nat} :
    ToModel (TorchLean.nn.IndexedModel σ τ (Fin n)) σ τ (some n) where
  build _ model := model

instance {σ τ : Shape} {n : Nat} :
    ToModel (TorchLean.nn.Builder (TorchLean.nn.IndexedModel σ τ (Fin n))) σ τ (some n) where
  build seed model := TorchLean.nn.build seed model

/--
Build a trainer from a sequential or indexed model or from a seedable model builder, which
`config.seed` initializes. Its target is `config.target`, a tensor of the output's shape unless the
configuration names class indices. The input of an indexed model is an index tensor, such as token
ids, which the trainer's samples and datasets carry as `Fin n` entries (`indices := some n`); its
target is then a tensor or labels in the same `Fin n` (`Trainer.Accepts`, found by instance
search).

Example:
```lean
-- A trainer pairs a model with the loss, the optimizer, and the runtime it trains under.
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 8, nn.op .relu, nn.linear 8 1]

def trainer : TorchLean.Trainer [2] [1] :=
  Trainer.create model
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 7 }

-- An already-built model is accepted too; its weights are fixed, so `seed` does not set them.
def fromBuiltModel : TorchLean.Trainer [2] [1] :=
  Trainer.create (nn.build 7 model)

-- A classifier of four samples a step, trained against class indices, which are data.
def classifier : TorchLean.Trainer [4, 2] [4, 3] (.labels [4] [] 3) :=
  Trainer.create (nn.linear 2 3 (batchShape := [4]))
    { target := .labels [4] [] 3, objective := .crossEntropy 1 }

-- A language model of two windows of eight tokens over a vocabulary of 16: its input and its
-- next-token labels are token ids, an embedding reads the input as indices.
def languageModel : TorchLean.Trainer [2, 8] [2, 8, 16] (.labels [2, 8] [] 16) (some 16) :=
  Trainer.create (nn.embedded 16 4 [2, 8] (nn.linear 4 16 (batchShape := [2, 8])))
    { target := .labels [2, 8] [] 16, objective := .crossEntropy 2 }
```
-/
def create {Model : Type u} {σ τ : Shape} {indices : Option Nat}
    [ToModel Model σ τ indices] (model : Model)
    (config : Config σ τ := {}) [Accepts config.target indices] :
    TorchLean.Trainer σ τ config.target indices :=
  let builtModel := ToModel.build config.seed model
  { model := builtModel
    objective := config.objective
    runtime := config.toRunConfig }

end Trainer

end TorchLean

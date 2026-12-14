/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.Recurrent
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train
public import TorchLeanTest.Harness.Model

/-!
# Trainers of token ids on CUDA

A trainer of a model of index inputs (`nn.IndexedModel`, `Trainer σ τ target (some n)`), checked on
an architecture the language-model examples do not use: a token embedding (`nn.embedded`) in front
of a GRU and a time-distributed head, over batches of four windows of six tokens in `Fin 3`, against
the next tokens as labels.

`run` trains the model on the CPU and gives the CUDA check, which trains the same model on CUDA from
the same parameters and compares the losses before, after `cudaSteps` updates and after the last
with the host run's, within `1e-6 · max 1 |host|` in binary64.
-/

@[expose] public section

namespace TorchLeanTest.Models.Tokens

open TorchLean
open TorchLeanTest.Harness.Model

/-- Windows per batch. -/
abbrev batchSize : Nat := 4

/-- Tokens per window. -/
abbrev length : Nat := 6

/-- The vocabulary. -/
abbrev vocabulary : Nat := 3

/-- The shape of a batch of token windows, the model's input and its next-token labels. -/
abbrev tokenShape : Shape := [batchSize, length]

/-- The shape of the logits. -/
abbrev logitShape : Shape := [batchSize, length, vocabulary]

/-- The GRU over embeddings of width four, with a hidden width of six and a head to the three
logits. -/
abbrev recurrent : nn.Recurrent.Config :=
  { sequenceLength := length, inputWidth := 4, hiddenWidths := [6], outputWidth := vocabulary }

/-- The model of token ids: the lookup of a `3 × 4` table, then the GRU and its head. -/
def model : nn.Builder (nn.IndexedModel tokenShape logitShape (Fin vocabulary)) :=
  nn.embedded vocabulary 4 tokenShape (nn.Recurrent.gru recurrent (batchShape := [batchSize]))

/-- A sample of the trainer: a batch of token windows and their next tokens. -/
abbrev TokenSample : Type :=
  autograd.Model.Target.Sample Float tokenShape (.labels tokenShape [] vocabulary) (some vocabulary)

/-- Batch `k`: window `r` starts at token `(k + r) mod 3` and counts up by one modulo three, the
input its first six tokens and the target the six after them. -/
def batch (k : Nat) : TokenSample :=
  let token (r p : Nat) : Fin vocabulary := ⟨(k + r + p) % vocabulary, Nat.mod_lt _ (by decide)⟩
  { input := Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, _) => token r p
    target := Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, _) => token r (p + 1) }

/-- The three batches, every start of the cycle in every row. -/
def batches : Array TokenSample :=
  (Array.range vocabulary).map batch

/-- The trainer of token ids on `device`: binary64, Adam at rate `0.05`, cross entropy against the
next tokens as labels. -/
def trainer (device : Backend.Device) :
    TorchLean.Trainer tokenShape logitShape (.labels tokenShape [] vocabulary) (some vocabulary) :=
  Trainer.create model
    { backend := .maintained device, precision := .binary64, seed := 11
      optimizer := optim.adam { lr := 0.05 }, target := .labels tokenShape [] vocabulary
      objective := .crossEntropy 2 }

/-- The host run of 40 updates, and its check on CUDA. -/
def run : IO (List (IO Unit)) := do
  let host ← trainSession (trainer .cpu) batches 40
  pure [do
    let device ← trainSession (trainer .cuda) batches 40
    expectSameRun "a GRU of token ids on CUDA" host device 1e-6]

end TorchLeanTest.Models.Tokens

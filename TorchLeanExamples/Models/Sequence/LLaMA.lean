/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean llama
-/

module

public import TorchLean.NN.Models.CausalTransformer.LanguageModel
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# A LLaMA-style decoder on arithmetic progressions

`torchlean llama` trains a LLaMA-style decoder, `nn.CausalTransformer.indexed` with RMSNorm, RoPE,
the SwiGLU feed-forward network, causal attention and grouped-query attention (four query heads
sharing two key-value heads), on the arithmetic progressions `s, s + d, s + 2d, ...` modulo 8 with
steps `d ∈ {1, 2, 3}`, as next-token prediction. The model has no learned positions, so it finds
the previous token through the rotation of its queries and keys alone. From the second position on
the next token is `2 · current - previous`; at the first it is one of three, so the loss is at
least `log 3 / 8 ≈ 0.137`. The run trains on all 24 progressions with Adam and prints the loss
before and after and how many of the determined next tokens the model predicts. The input is the
token ids, which the embedding reads as indices; the target is one-hot rows, so the last position,
which has no next token, has the weight zero.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Sequence.LLaMA
open TorchLean

/-- Tokens, counted modulo `vocabulary`. -/
abbrev vocabulary : Nat := 8

/-- Positions per sequence. -/
abbrev length : Nat := 8

/-- The steps `1, 2, 3` from every start: 24 sequences. -/
abbrev sequences : Nat := 3 * vocabulary

/-- Two layers of four heads of width 8 over two key-value heads, LLaMA's options. -/
def config : nn.CausalTransformer.Config :=
  { sequenceLength := length, vocabularySize := vocabulary, headCount := 4, headWidth := 8
    feedForwardWidth := 64, layerCount := 2, activation := .silu, attentionOutputBias := false
    learnedPositions := false, rope? := some {}, keyValueHeadCount? := some 2, rmsNorm := true
    gatedFeedForward := true }

/-- Token `p` of sequence `r`: start `r % vocabulary`, step `1 + r / vocabulary`. -/
def token (r p : Nat) : Nat := (r % vocabulary + (1 + r / vocabulary) * p) % vocabulary

/-- The token ids of every sequence. -/
def input : Tensor (Fin vocabulary) (config.tokenShape [sequences]) :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, _) => ⟨token r p, Nat.mod_lt _ (by decide)⟩

/-- The one-hot next token at every position but the last, which has no target. -/
def target : Tensor Float (config.vocabularyShape [sequences]) :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, ⟨f, _⟩, _) =>
    if p + 1 < length && f == token r (p + 1) then 1 else 0

/-- The training batch. -/
def samples :
    Array (Sample.Supervised (Fin vocabulary) (config.tokenShape [sequences])
      (config.vocabularyShape [sequences]) Float) :=
  #[{ input, target }]

/-- The model, of token ids. -/
def model : nn.Builder (nn.IndexedModel (config.tokenShape [sequences])
    (config.vocabularyShape [sequences]) (Fin vocabulary)) :=
  nn.CausalTransformer.indexed config (batchShape := [sequences])

/-- The next-token cross-entropy averaged over the positions. -/
def objective : autograd.Model.Loss (config.vocabularyShape [sequences])
    (.value (config.vocabularyShape [sequences])) :=
  .custom "llama next-token cross-entropy" fun {_} _ _ => fun {_} _ _ => fun logits target =>
    Loss.crossEntropy (s := [sequences, length, vocabulary]) 2 logits (.weights target)

/-- Default run settings: Adam at rate `0.01`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.01 } }

/-- The trainer of `model` under `objective`. -/
def trainer (runtime : Trainer.RunConfig) :
    TorchLean.Trainer (config.tokenShape [sequences]) (config.vocabularyShape [sequences])
      (.value (config.vocabularyShape [sequences])) (some vocabulary) :=
  Trainer.create model { runtime with objective }

/-- The next tokens from the second position to the next-to-last that `logits` predicts, the
`Tensor.argmax` of each position's logits. -/
def correct (logits : Tensor Float (config.vocabularyShape [sequences])) : Nat :=
  let predicted := Tensor.argmax logits ⟨2, by decide⟩ false
  (List.finRange sequences).foldl (fun count r =>
    (List.finRange length).foldl (fun count p =>
      if 0 < p.val && p.val + 1 < length &&
          (Tensor.getScalar (predicted.unstack r) p).val == token r (p.val + 1) then count + 1
      else count) count) 0

/-- Train for 100 steps, then print the losses and the predicted next tokens. -/
def main (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "llama" args runConfig
  let session ← (trainer runtime).open
  let (before, after) ← session.fullBatch samples 100
  let predicted := correct (← session.predict input)
  IO.println s!"llama (device={runtime.device.cliName}): {sequences} progressions, 100 steps, \
    next-token loss {before} -> {after} (at least log 3 / {length}), {predicted} of \
    {sequences * (length - 2)} determined next tokens predicted"

end TorchLeanExamples.Models.Sequence.LLaMA

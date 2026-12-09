/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean bert
-/

module

public import TorchLean.NN.Models.BERT
public import TorchLeanExamples.Models.Classical.Fit

/-!
# BERT pretraining on arithmetic sentence pairs

`torchlean bert` pretrains `nn.bert` with `Loss.bert` on sentence pairs over six content tokens
counted modulo 6. Sentence `A` is three consecutive tokens `s, s+1, s+2` and sentence `B` three
consecutive tokens `t, t+1, t+2`, packed as `[CLS] A [SEP] B [SEP]` with segment `0` up to the
first `[SEP]` and `1` after it. `B` follows `A` (the `IsNext` label) when `t = s + 3`, in half of
the pairs, and starts elsewhere in the other half. One token of each sentence is replaced by
`[MASK]`; the masked LM recovers it from its neighbours and next-sentence prediction compares the
two starts. The model reads the tokens as a data input of token ids and the segments as a value
input of one-hot rows, and the objective (`nn.BERT.objective`) takes the mask, the one-hot
next-sentence labels and the original tokens. The run trains in binary32 on 256 pairs, all of them
in each Adam step, through `nn.ObjectiveModule`, and prints the loss before and after and, through
`nn.ObjectiveModule.predictor` of `nn.BERT.mlm` and `nn.BERT.nsp`, the masked-token and
next-sentence accuracies on the next 32 pairs the generator draws. The generator has few distinct
pairs: the 256 training pairs hold 36 distinct token sequences, every one of the 32 has one of
them, and 24 of the 32 also have the masked positions of a training pair with that sequence, so the
accuracies show the fit, not accuracy on unseen pairs.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Sequence.BERT
open TorchLean
open TorchLeanExamples.Models.Classical.Fit (mix)

/-- Evaluation pairs, the ones the generator draws after the training pairs. -/
abbrev pairs : Nat := 32

/-- Training pairs. -/
abbrev trainingPairs : Nat := 256

/-- Content tokens, counted modulo `content`. -/
abbrev content : Nat := 6

/-- The vocabulary: the content tokens, then `[MASK]`, `[CLS]` and `[SEP]`. -/
abbrev vocabulary : Nat := content + 3

/-- Positions of `[CLS] A [SEP] B [SEP]`. -/
abbrev length : Nat := 9

/-- The `[MASK]` token. -/
abbrev maskToken : Nat := content

/-- Two layers of two heads of width 8. -/
def config : nn.BERT.Config :=
  { sequenceLength := length, vocabularySize := vocabulary, headCount := 2, headWidth := 8
    feedForwardWidth := 32, layerCount := 2 }

/-- Whether `B` follows `A` in pair `k`. -/
def isNext (k : Nat) : Bool := k % 2 == 0

/-- Token `p` of pair `k`, before masking. -/
def token (k p : Nat) : Nat :=
  let start := mix (4 * k) % content
  let offset := if isNext k then 3 else 4 + mix (4 * k + 1) % (content - 1)
  if p == 0 then content + 1
  else if p ≤ 3 then (start + p - 1) % content
  else if p == 4 || p == 8 then content + 2
  else (start + offset + p - 5) % content

/-- Whether position `p` of pair `k` is masked: one position of `A` and one of `B`. -/
def masked (k p : Nat) : Bool :=
  p == 1 + mix (4 * k + 2) % 3 || p == 5 + mix (4 * k + 3) % 3

/-- The token ids of the `count` pairs from pair `first`: `[MASK]` at the masked positions if
`masking`, the original tokens otherwise. -/
def tokenIds (first count : Nat) (masking : Bool) :
    Tensor (Fin vocabulary) (config.tokenShape [count]) :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, _) =>
    let k := first + r
    ⟨(if masking && masked k p then maskToken else token k p) % vocabulary,
      Nat.mod_lt _ (by decide)⟩

/-- The one-hot segments of `count` pairs: segment `0` up to the first `[SEP]`, `1` after it. -/
def segments (count : Nat) : Tensor Float32 (config.segmentShape [count]) :=
  Tensor.ofCoordFn fun (_, ⟨p, _⟩, ⟨f, _⟩, _) => if (f == 0) == (p ≤ 4) then 1 else 0

/-- The mask of the `count` pairs from pair `first`: `1` at the masked positions. -/
def mask (first count : Nat) : Tensor Float32 (config.tokenShape [count]) :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨p, _⟩, _) => if masked (first + r) p then 1 else 0

/-- The one-hot next-sentence labels of the `count` pairs from pair `first`, `IsNext` first. -/
def next (first count : Nat) : Tensor Float32 (config.nspShape [count]) :=
  Tensor.ofCoordFn fun (⟨r, _⟩, ⟨f, _⟩, _) => if (f == 0) == isNext (first + r) then 1 else 0

/-- The model over batches of `count` pairs, its parameters drawn from `seed`. -/
def model (seed count : Nat) : nn.BERT config [count] :=
  nn.build seed (nn.bert config [count])

/-- `Loss.bert` of the training pairs, with their token ids as data. -/
def objective (seed : Nat) :
    ObjectiveDef (Fin vocabulary) (model seed trainingPairs).stateShapes
      (config.valueInputs .ids [trainingPairs] ++
        [config.tokenShape [trainingPairs], config.nspShape [trainingPairs]])
      (config.dataInputs .ids [trainingPairs] ++ [config.tokenShape [trainingPairs]]) :=
  (model seed trainingPairs).objective

/-- Default run settings: Adam at rate `0.005`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.005 } }

/-- The masked tokens and the next-sentence labels of the `pairs` pairs from pair `first` that the
MLM logits `tokens` and the NSP logits `labels` get right, out of `2 * pairs` and `pairs`. The class
of a logits vector is `Tensor.argmax` of it: the index of the first NaN, or else of the first
largest. -/
def accuracy (first : Nat) (tokens : Tensor Float32 (config.vocabularyShape [pairs]))
    (labels : Tensor Float32 (config.nspShape [pairs])) : Nat × Nat :=
  (List.finRange pairs).foldl (fun (right, rightLabels) r =>
    let k := first + r.val
    let right := (List.finRange length).foldl (fun right p =>
      let guess := (Tensor.argmax ((tokens.unstack r).unstack p) ⟨0, Nat.one_pos⟩ false).item
      if masked k p.val && guess.val == token k p.val then right + 1 else right) right
    let label := (Tensor.argmax (labels.unstack r) ⟨0, Nat.one_pos⟩ false).item
    let rightLabels := if (label.val == 0) == isNext k then rightLabels + 1 else rightLabels
    (right, rightLabels)) (0, 0)

/-- Train `model` from `runtime.seed` in binary32 for `steps` Adam steps under `runtime`, each on
all training pairs, and return the loss before the first step and after the last with the
masked-token and next-sentence accuracies on the `pairs` pairs after them. Fails unless `runtime`
selects native binary32 arithmetic. -/
def fit (runtime : Trainer.RunConfig) (steps : Nat) : IO (Float × Float × Nat × Nat) := do
  unless runtime.arithmetic == .native && (runtime.precision matches .binary32) &&
      runtime.mixed.isNone do
    throw <| IO.userError "bert: trains in native binary32 only"
  let module ← nn.ObjectiveModule.instantiate (objective runtime.seed) runtime.toConfig
  let step ← module.packStep runtime.optimizer
  let inputs := Pack.cons (segments trainingPairs)
    (Pack.pair (mask 0 trainingPairs) (next 0 trainingPairs))
  let data := Pack.pair (tokenIds 0 trainingPairs true) (tokenIds 0 trainingPairs false)
  let before := (Tensor.item (← module.loss inputs data)).toFloat
  for _ in [:steps] do
    step inputs data
  let after := (Tensor.item (← module.loss inputs data)).toFloat
  let evaluation := model runtime.seed pairs
  let predictTokens ← module.predictor evaluation.mlm
  let predictLabels ← module.predictor evaluation.nsp
  let ids := Pack.singleton (tokenIds trainingPairs pairs true)
  let tokens ← predictTokens (Pack.singleton (segments pairs)) ids
  let labels ← predictLabels (Pack.singleton (segments pairs)) ids
  let (rightTokens, rightLabels) := accuracy trainingPairs tokens labels
  pure (before, after, rightTokens, rightLabels)

/-- Train for 150 steps, then print the losses and the accuracies on the evaluation pairs. -/
def main (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "bert" args runConfig
  let (before, after, tokens, labels) ← fit runtime 150
  IO.println s!"bert (device={runtime.device.cliName}): {trainingPairs} pairs, 150 steps, \
    pretraining loss {before} -> {after}; next {pairs} pairs: {tokens} of {2 * pairs} masked \
    tokens, {labels} of {pairs} next-sentence labels"

end TorchLeanExamples.Models.Sequence.BERT

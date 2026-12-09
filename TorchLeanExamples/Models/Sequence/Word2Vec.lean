/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean word2vec
-/

module

public import TorchLean.NN.Models.Word2Vec
public import TorchLeanExamples.Models.Classical.Fit

/-!
# word2vec on a random walk around a ring

`torchlean word2vec` trains `nn.skipGram` with negative sampling
(`Loss.binaryCrossEntropyWithLogits`) on a corpus that is a random walk around a ring of 16 words:
each step moves one word forward with probability `3/4` and one word back otherwise. An observed
pair is a center word and a word at most two corpus positions away, so the contexts of `w` are
`w ± 1`, `w ± 2` and `w` itself (two steps can return to `w`). Each observed pair comes with three
noise pairs that share its center and draw the context uniformly. The walk's stationary
distribution is uniform, so this is also the usual unigram distribution raised to the power `3/4`.

The model takes the center words and the context words as two data inputs of word ids, and the
labels are the objective's target, a value input (`nn.Model.Objective.fromLoss`). The run trains
4-dimensional vectors in binary32 through `nn.ObjectiveModule`, with every one of the 1024 pairs in
each Adam step. It prints the loss before and after training, then scores all 256 word pairs with
`nn.ObjectiveModule.predictor` and counts the center words whose highest-scoring context is the
word itself or a ring neighbour.

The loss starts at `log 2 ≈ 0.693`, with every score zero. Consider an idealized sample: a
stationary walk, offsets drawn independently of it, and uniform noise. Then a pair whose context
is one step from the center is observed with probability `4/7`, a pair of the center with itself
with probability `1/2`, a context two steps away with `5/11`, and any other context never. Scoring
each pair by these log-odds gives an expected loss of about `0.333`. The 1024 pairs of the corpus
are not such a sample. They are fixed, so a model can fit their own frequencies below `0.333`, and
the offset of observed pair `q` is computed from `mix (2 * q + 1)`, the same value that decides
step `2 * q + 1` of the walk. Vectors of width 4 need not reach `0.333`, nor the best fit of the
fixed pairs. After 200 steps the training loss is `0.345`, and 14 of the 16 words score a ring
neighbour or themselves highest.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Sequence.Word2Vec
open TorchLean
open TorchLeanExamples.Models.Classical.Fit (mix)

/-- Words on the ring. -/
abbrev vocabulary : Nat := 16

/-- Embedding width. -/
abbrev width : Nat := 4

/-- Training pairs: 256 observed pairs and their 768 noise pairs. -/
abbrev pairs : Nat := 1024

/-- Noise pairs per observed pair. -/
abbrev noise : Nat := 3

/-- The corpus: a walk around the ring from word `0`, one step forward with probability `3/4` and
one back otherwise. -/
def corpus : Array Nat := Id.run do
  let mut words := #[0]
  for t in [0:pairs / (noise + 1) + 4] do
    words := words.push
      ((words.back?.getD 0 + if mix t % 4 != 0 then 1 else vocabulary - 1) % vocabulary)
  return words

/-- The center, the context and the label of pair `k`. Pair `k` belongs to group
`q = k / (noise + 1)`, whose center is the word at corpus position `q + 2`. The first pair of the
group is observed, with a context at most two positions away; the other `noise` pairs are noise
pairs with a uniformly drawn context. -/
def pair (k : Nat) : Nat × Nat × Bool :=
  let q := k / (noise + 1)
  let center := corpus[q + 2]?.getD 0
  if k % (noise + 1) == 0 then
    -- The context is at corpus position `q`, `q + 1`, `q + 3` or `q + 4`.
    let draw := mix (2 * q + 1) % 4
    let offset := if draw < 2 then draw else draw + 1
    (center, corpus[q + offset]?.getD 0, true)
  else (center, mix (2 * k) % vocabulary, false)

/-- The ids `word k` of `n` words. -/
def words (n : Nat) (word : Nat → Nat) : Tensor (Fin vocabulary) [n] :=
  Tensor.ofFlatFn fun k => ⟨word k.val % vocabulary, Nat.mod_lt _ (by decide)⟩

/-- The center words of the training pairs. -/
def centers : Tensor (Fin vocabulary) [pairs] := words pairs fun k => (pair k).1

/-- The context words of the training pairs. -/
def contexts : Tensor (Fin vocabulary) [pairs] := words pairs fun k => (pair k).2.1

/-- The labels: `1` for an observed pair, `0` for a noise pair. -/
def labels : Tensor Float32 [pairs] :=
  Tensor.ofFn fun k => if (pair k.val).2.2 then 1 else 0

/-- The model of `count` pairs, its tables drawn from `seed`. -/
def model (seed count : Nat) : nn.Model [] [[count], [count]] (Fin vocabulary) [count] :=
  nn.build seed (nn.skipGram vocabulary width count)

/-- `Loss.binaryCrossEntropyWithLogits` of the scores of the training pairs against their labels,
the negative-sampling loss. -/
def objective (seed : Nat) :
    ObjectiveDef (Fin vocabulary) (model seed pairs).stateShapes [[pairs]] [[pairs], [pairs]] :=
  nn.Model.Objective.fromLoss (model seed pairs)
    fun {_} _ _ => fun {_} _ _ => fun scores labels =>
        Loss.binaryCrossEntropyWithLogits scores labels

/-- Default run settings: Adam at rate `0.05`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.05 } }

/-- The center words `k / vocabulary` and the context words `k % vocabulary` of the
`vocabulary * vocabulary` pairs of words. -/
def grid : Tensor (Fin vocabulary) [vocabulary * vocabulary] ×
    Tensor (Fin vocabulary) [vocabulary * vocabulary] :=
  (words _ (· / vocabulary), words _ (· % vocabulary))

/-- The number of center words whose highest-scoring context is the word itself or one step from it
on the ring, given the `scores` of the `grid` pairs in order. The highest-scoring context is
`Tensor.argmax` of the center's row: the first NaN, or else the first largest score. -/
def nearContexts (scores : Tensor Float32 [vocabulary * vocabulary]) : Nat :=
  let table := scores.reshape [vocabulary, vocabulary]
  (List.finRange vocabulary).countP fun center =>
    let best := (Tensor.argmax (table.unstack center) ⟨0, Nat.one_pos⟩ false).item.val
    (best + vocabulary - center.val) % vocabulary ≤ 1 ||
      (center.val + vocabulary - best) % vocabulary ≤ 1

/-- Train `model` from `runtime.seed` in binary32 for `steps` Adam steps under `runtime`, each on
all training pairs, and return the loss before the first step and after the last with the scores
of the `grid` pairs. Fails unless `runtime` selects native binary32 arithmetic. -/
def fit (runtime : Trainer.RunConfig) (steps : Nat) :
    IO (Float × Float × Tensor Float32 [vocabulary * vocabulary]) := do
  unless runtime.arithmetic == .native && (runtime.precision matches .binary32) &&
      runtime.mixed.isNone do
    throw <| IO.userError "word2vec: trains in native binary32 only"
  let module ← nn.ObjectiveModule.instantiate (objective runtime.seed) runtime.toConfig
  let step ← module.packStep runtime.optimizer
  let target := Pack.singleton labels
  let data := Pack.pair centers contexts
  let before := (Tensor.item (← module.loss target data)).toFloat
  for _ in [:steps] do
    step target data
  let after := (Tensor.item (← module.loss target data)).toFloat
  let predict ← module.predictor (model runtime.seed (vocabulary * vocabulary))
  let scores ← predict Pack.nil (Pack.pair grid.1 grid.2)
  pure (before, after, scores)

/-- Train for 200 steps, then print the losses and the contexts scored highest. -/
def main (args : List String) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine "word2vec" args runConfig
  let (before, after, scores) ← fit runtime 200
  IO.println s!"word2vec (device={runtime.device.cliName}): {pairs} pairs, 200 steps, \
    negative-sampling loss {before} -> {after}, \
    {nearContexts scores} of {vocabulary} words score a ring neighbour or themselves highest"

end TorchLeanExamples.Models.Sequence.Word2Vec

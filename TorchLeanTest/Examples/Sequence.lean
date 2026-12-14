/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.Model
public import TorchLeanExamples.Models.Sequence.GPT2

/-!
# The sequence example models

The `torchlean gpt2` model learns the next byte of a periodic text, `abcdefgh` repeated, from the
example's own sample builder and objective. Every byte determines the next one, so the loss can
fall to zero and every position of every window must predict its next byte.

`checks` gives the CUDA check: the same training on CUDA, from the same initial parameters,
against its host run.
-/

@[expose] public section

namespace TorchLeanTest.Examples.Sequence

open TorchLean
open TorchLeanTest.Harness (Check)
open TorchLeanTest.Harness.Model
open TorchLeanExamples.Models.Sequence

/-- The text of the training: `abcdefgh` repeated to 60 bytes, in which each byte determines the
next. A window is 5 bytes, 4 inputs and the byte after them, so the text has 56 starts, seven
periods. -/
def corpus : String :=
  String.join (List.replicate 7 "abcdefgh") ++ "abcd"

/-- The number of corpus windows. `Text.Corpus.evenlySpacedOffsets` puts eight windows of the 56
starts 7 apart, so they start at every offset modulo the period 8 once. -/
def windows : Nat := 8

/-- The number of updates, each on all the windows. -/
def steps : Nat := 200

/-- The `gpt2` trainer of the example, Adam on the cross-entropy against the next byte ids, a
trainer of token ids. -/
def gpt2Trainer (device : Backend.Device) :
    TorchLean.Trainer GPT2.tokenShape GPT2.windowShape
      (.labels GPT2.tokenShape [] GPT2.vocabularySize) (some GPT2.vocabularySize) :=
  Trainer.create GPT2.model
    { backend := .maintained device, target := .labels GPT2.tokenShape [] GPT2.vocabularySize
      optimizer := optim.adam { lr := 0.01 }, objective := .crossEntropy 2 }

/-- The windows of the training, from the example's sample builder. -/
def gpt2Samples :
    Array (Sample.Supervised (Fin GPT2.vocabularySize) GPT2.tokenShape GPT2.tokenShape) :=
  (GPT2.samplesFromCorpus corpus windows).toArray

/-- Train `gpt2` on the periodic text. -/
def trainGPT2 (device : Backend.Device) (updates : Nat := steps) :
    IO (Learned (gpt2Trainer device)) :=
  trainSession (gpt2Trainer device) gpt2Samples updates

/--
`gpt2` learns the periodic text on the host. The initial cross-entropy is near `ln 256 ≈ 5.5`; the
threshold `0.1` is a mean probability above `0.9` for the next byte, and every position of every
window must predict it.

The CUDA check runs the same training on CUDA, from the same initial parameters, and compares its
losses with the host run's before the first update, after `cudaSteps` updates and after the last,
within `1e-3 · max 1 |host|`: both run in binary32 and differ only in the order of the CUDA
reductions.
-/
def checks : List Check :=
  [ { name := "gpt2 training"
      run := do
        let gpt2 ← trainGPT2 .cpu
        expectLearned "gpt2 on abcdefgh" gpt2 steps 0.1
        expectClassified "gpt2" gpt2.session gpt2Samples GPT2.vocabularySize
        pure [do expectSameRun "gpt2" gpt2 (← trainGPT2 .cuda) 1e-3] } ]

end TorchLeanTest.Examples.Sequence

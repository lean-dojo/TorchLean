/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

Device-agnostic example:
  scripts/lake.sh exe torchlean rnn --device cpu
  scripts/lake.sh -Kcuda=true exe torchlean lstm --device cuda

This example trains a tiny byte-level recurrent network on real text:
- load a corpus through `--tiny-shakespeare` or `--data-file`,
- build next-token samples from evenly spaced corpus windows,
- train a token embedding, `nn.rnn` (command `rnn`) or `nn.lstm` (command `lstm`) and a
  time-distributed linear head on the byte ids (`nn.embedded`).
-/

module

public import TorchLeanExamples.Models.RealData
public import TorchLean.NN.Data.CausalLM
public import TorchLean.NN.Models.Recurrent
public import TorchLeanExamples.Models.Training

/-!
# Recurrent Text Examples

Runnable `torchlean rnn` and `torchlean lstm` examples. Each reads a local text corpus, samples
short byte windows across the corpus, and trains a token embedding, a recurrent cell and a
time-distributed linear head on the byte ids. The two commands differ only in the cell: `rnn` builds
a vanilla RNN with `TorchLean.nn.Recurrent.rnn`, and `lstm` builds an LSTM with
`TorchLean.nn.Recurrent.lstm`.

## Scope

These are the plain and the gated recurrent baselines. They keep the text window short so the
examples stay focused on the recurrent cell, the time-distributed head, and the public `Trainer`
API. For generation and longer contexts, use one of:
- `torchlean chargpt` (Karpathy-style, single-file char-level GPT),
- `torchlean gpt2` (byte-level GPT-2-style model + save/reload),
- `torchlean text_gpt2` (CUDA corpus trainer).

```bash
python3 scripts/datasets/download_example_data.py --tiny-shakespeare
scripts/lake.sh -Kcuda=true exe torchlean rnn --device cuda --tiny-shakespeare --steps 1
scripts/lake.sh -Kcuda=true exe torchlean lstm --device cuda --tiny-shakespeare --steps 1
```
-/

@[expose] public section


namespace TorchLeanExamples.Models.Sequence.Recurrent
open TorchLean
open TorchLeanExamples.Models.RealData

/-- The recurrent cell that a text command trains. -/
inductive Cell where
  /-- The vanilla RNN of the `rnn` command. -/
  | rnn
  /-- The LSTM of the `lstm` command. -/
  | lstm

namespace Cell

/-- CLI subcommand name used in terminal banners and error messages. -/
def exeName : Cell → String
  | .rnn => "rnn"
  | .lstm => "lstm"

/-- Title of the command's training log. -/
def logTitle : Cell → String
  | .rnn => "RNN text training"
  | .lstm => "LSTM text training"

/-- Model description used in the command's banner and help text. -/
def description : Cell → String
  | .rnn => "vanilla RNN"
  | .lstm => "LSTM"

/-- Default JSON loss-curve path of the cell's command. -/
def defaultLogPath (cell : Cell) : System.FilePath :=
  Training.artifactPath cell.exeName

end Cell

/-- Number of byte-level timesteps in the training window. -/
def contextLength : Nat := 4
/-- Number of byte buckets, the tokens of the example dataset. -/
def vocabularySize : Nat := 8
/-- Default number of distinct corpus windows exposed to the trainer. -/
def defaultWindows : Nat := 16

/-- `vocabularySize` is positive. -/
local instance : NeZero vocabularySize := ⟨by decide⟩

/-- Compact byte vocabulary: encode byte id `b` as `b % 8`. Collisions are intentional. -/
def byteBucket (id : Nat) : Fin vocabularySize :=
  Fin.ofNat vocabularySize id
/-- Hidden state width of the recurrent cell. -/
def hiddenWidth : Nat := 4

/-- Width of the token embedding, the recurrent cell's input. -/
def embeddingWidth : Nat := 4

/-- Shape record shared by the RNN-with-head and LSTM-with-head constructors, over the
embeddings. -/
abbrev modelConfig : nn.Recurrent.Config :=
  { sequenceLength := contextLength
    inputWidth := embeddingWidth
    hiddenWidths := [hiddenWidth]
    outputWidth := vocabularySize }

/-- Input shape `[batch, 4]`: a minibatch of `batch` windows, one byte-bucket id per timestep. -/
abbrev inputShape (batch : Nat) : Shape :=
  [batch, contextLength]

/-- Output shape: one prediction row per timestep of each window. -/
abbrev outputShape (batch : Nat) :=
  modelConfig.outputShape [batch]

/-- The token embedding, then the cell and a time-distributed linear output head, over a minibatch
of `batch` windows. -/
def model : Cell → (batch : Nat) →
    nn.Builder (nn.IndexedModel (inputShape batch) (outputShape batch) (Fin vocabularySize))
  | .rnn, batch =>
    nn.embedded vocabularySize embeddingWidth (inputShape batch)
      (nn.Recurrent.rnn modelConfig [batch])
  | .lstm, batch =>
    nn.embedded vocabularySize embeddingWidth (inputShape batch)
      (nn.Recurrent.lstm modelConfig [batch])

/-- Build a finite next-token dataset from evenly spaced corpus windows. -/
def samples (corpus : String) (windows : Nat) :
    Data.SampleStream (Sample.Supervised (Fin vocabularySize) [contextLength] [contextLength]) :=
  Data.CausalLM.byteSamples contextLength vocabularySize byteBucket windows corpus

/-- Train the cell's model with the public `Trainer` surface on minibatches of `--batch-size`
consecutive windows (`Data.batch`, unshuffled, the order in which `--accumulate` visits them), one
forward and backward pass per minibatch. -/
def train (cell : Cell) (runtime : Session.Config) (data : Corpus.Options)
    (flags : CLI.Training.OptimizerOptions) : IO Unit := do
  let corpus ← Corpus.Options.read cell.exeName data
  let batch := flags.batchSize
  let trainer :=
    Trainer.create (model cell batch) <|
      { runtime with
          optimizer := optim.sgd { lr := flags.lr }
          target := .labels (inputShape batch) [] vocabularySize
          objective := .crossEntropy 2 }
  let trainData :=
    Data.batch batch (Data.fromIndexStream (samples corpus data.windows)) (shuffle := false)
  let trained ← trainer.train
    trainData
    (flags.toTrainOptions
      (logTitle := cell.logTitle)
      (logNotes := #[s!"corpus={data.corpus}", s!"windows={data.windows}", s!"batch={batch}"]))
  trained.printSummary

/-- CLI entrypoint of the cell's text command. -/
def main (cell : Cell) (args : List String) : IO UInt32 := do
  CLI.Training.Command.run
    { exeName := cell.exeName
      defaultLogPath := cell.defaultLogPath
      defaultSteps := 1
      defaultLr := 1e-2
      description := cell.description
      dataOptions := Corpus.Options.help defaultWindows
      parseData := Corpus.Options.parse cell.exeName defaultWindows
      train := train cell }
    args

end TorchLeanExamples.Models.Sequence.Recurrent

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.RealData
public import TorchLean.NN.Data.CausalLM
public import TorchLean.NN.Models.CausalTransformer.LanguageModel
public import TorchLeanExamples.Models.Training

/-!
# Causal Transformer Text Example

The `torchlean transformer` command reads a local text corpus, cuts it into evenly spaced
next-byte windows (`--windows`, 16 by default) and trains a small causal Transformer on them. Each
byte enters as its bucket `b % 4`, and the model belongs to the `nn.CausalTransformer` family of
the GPT examples. Future positions are masked, so a position cannot read the byte it is trained
to predict.

```bash
python3 scripts/datasets/download_example_data.py --tiny-shakespeare
scripts/lake.sh -Kcuda=true exe torchlean transformer --device cuda --tiny-shakespeare --steps 1
```
-/

@[expose] public section


namespace TorchLeanExamples.Models.Sequence.Transformer
open TorchLean
open TorchLeanExamples.Models.RealData

/-- CLI subcommand name used in terminal banners and error messages. -/
def exeName : String := "transformer"

/-- Default JSON loss-curve path for this command. -/
def defaultLogPath : System.FilePath := Training.artifactPath "transformer"

/-- Window length in bytes for next-byte training. -/
def contextLength : Nat := 4
/-- Number of byte buckets and the Transformer width (`attentionHeads * attentionHeadWidth`). -/
def modelWidth : Nat := 4
/-- Default `--windows`: the number of evenly spaced corpus windows in the training set. -/
def defaultWindows : Nat := 16

/-- `modelWidth` is positive. -/
local instance : NeZero modelWidth := ⟨by decide⟩

/-- Byte id `b` as bucket `b % 4`. Distinct bytes share buckets on purpose, to keep four classes. -/
def byteBucket (id : Nat) : Fin modelWidth :=
  Fin.ofNat modelWidth id
/-- Number of attention heads. -/
def attentionHeads : Nat := 2
/-- Per-head width, chosen so that `attentionHeads * attentionHeadWidth = modelWidth`. -/
def attentionHeadWidth : Nat := 2
/-- Feed-forward hidden width inside the encoder block. -/
def feedForwardWidth : Nat := 8

/-- Causal language-model configuration with one Transformer block. -/
abbrev modelConfig : nn.CausalTransformer.Config :=
  { sequenceLength := contextLength
    vocabularySize := modelWidth
    headCount := attentionHeads
    headWidth := attentionHeadWidth
    feedForwardWidth := feedForwardWidth
    layerCount := 1 }

/-- Input shape `[batch, 4]`: a minibatch of `batch` windows of byte-bucket ids. -/
abbrev inputShape (batch : Nat) : Shape :=
  modelConfig.tokenShape [batch]

/-- Output shape `[batch, 4, 4]`: next-bucket logits at each position of each window. -/
abbrev outputShape (batch : Nat) : Shape :=
  modelConfig.vocabularyShape [batch]

/-- Compact causal Transformer used by the runnable text example, over a minibatch of `batch`
windows of token ids. -/
def model (batch : Nat) :
    nn.Builder (nn.IndexedModel (inputShape batch) (outputShape batch) (Fin modelWidth)) :=
  nn.CausalTransformer.indexed modelConfig [batch]

/-- Build a finite next-token dataset from evenly spaced corpus windows. -/
def samples (corpus : String) (windows : Nat) :
    Data.SampleStream
      (Sample.Supervised (Fin modelWidth) modelConfig.tokenShape modelConfig.tokenShape) :=
  Data.CausalLM.byteSamples contextLength modelWidth byteBucket windows corpus

/-- Train the causal Transformer with SGD on cross-entropy over the bucket axis, on minibatches of
`--batch-size` consecutive windows (`Data.batch`, unshuffled, the order in which `--accumulate`
visits them). -/
def train (runtime : Session.Config) (data : Corpus.Options)
    (flags : CLI.Training.OptimizerOptions) : IO Unit := do
  let corpus ← Corpus.Options.read exeName data
  let batch := flags.batchSize
  let trainer :=
    Trainer.create (model batch) <|
      { runtime with
          optimizer := optim.sgd { lr := flags.lr }
          target := .labels (inputShape batch) [] modelWidth
          objective := .crossEntropy 2 }
  let trainData :=
    Data.batch batch (Data.fromIndexStream (samples corpus data.windows)) (shuffle := false)
  let trained ← trainer.train
    trainData
    (flags.toTrainOptions
      (logTitle := "Transformer next-byte training")
      (logNotes := #[s!"corpus={data.corpus}", s!"windows={data.windows}", s!"batch={batch}"]))
  trained.printSummary

/-- CLI entry point, defaulting to one step at learning rate `1e-4`. -/
def main (args : List String) : IO UInt32 := do
  CLI.Training.Command.run
    { exeName := exeName
      defaultLogPath := defaultLogPath
      defaultSteps := 1
      defaultLr := 1e-4
      description := "Causal Transformer next-byte model"
      dataOptions := Corpus.Options.help defaultWindows
      parseData := Corpus.Options.parse exeName defaultWindows
      train := train }
    args

end TorchLeanExamples.Models.Sequence.Transformer

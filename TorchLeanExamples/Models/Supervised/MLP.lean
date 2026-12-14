/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

Device-agnostic real-data example:
  python3 scripts/datasets/download_example_data.py --auto-mpg
  scripts/lake.sh exe torchlean mlp --device cpu
  scripts/lake.sh -Kcuda=true exe torchlean mlp --device cuda
-/

module

public import TorchLeanExamples.Models.RealData
public import TorchLeanExamples.Models.Training

/-!
# MLP Tabular Regression

The `mlp` command trains an MLP on the UCI Auto MPG regression task. The prepared CSV holds seven
numeric car features and the miles-per-gallon target, each min-max normalized to $[0,1]$, and the
task is ordinary supervised tabular regression:

`x1..x7 -> Linear -> ReLU -> Linear -> y`.

Prepare the CSV once:

```bash
python3 scripts/datasets/download_example_data.py --auto-mpg
scripts/lake.sh exe torchlean mlp --device cpu --steps 1
```

The downloader writes a header row `x1..x7,y` above the data. To try another tabular regression
CSV, pass `--csv PATH` with a header row and the same eight columns, seven features and one target.
-/

@[expose] public section


namespace TorchLeanExamples.Models.Supervised.MLP
open TorchLean
open TorchLeanExamples.Models.TrainCommand

/-- CLI subcommand name used in terminal banners and error messages. -/
def exeName : String := "mlp"

/-- Default JSON loss-curve path for this command. -/
def defaultLogPath : System.FilePath := Training.artifactPath "mlp"

/-- Rows in a minibatch of the Auto MPG loader when `--batch-size` is not given. -/
def batchSize : Nat := 5

/-- The Auto MPG predictors, `RealData.autoMPGFeatures`. -/
def inputWidth : Nat := RealData.autoMPGFeatures

/-- Hidden width of the one-hidden-layer MLP. -/
def hiddenWidth : Nat := 32

/-- Regression target width: normalized miles-per-gallon. -/
def outputWidth : Nat := 1

/-- Input shape: a minibatch of `batch` Auto MPG feature vectors. -/
abbrev inputShape (batch : Nat := batchSize) : Shape := [batch, inputWidth]

/-- Output shape: one scalar regression prediction per row. -/
abbrev outputShape (batch : Nat := batchSize) : Shape := [batch, outputWidth]

/-- One-hidden-layer ReLU MLP from the public block API, over a minibatch of `batch` rows. -/
def model (batch : Nat := batchSize) :
    nn.Builder (nn.Sequential (inputShape batch) (outputShape batch)) :=
  nn.mlp inputWidth outputWidth { hiddenWidths := [hiddenWidth] } [batch]

/-- Train the Auto MPG MLP with Adam on the mean squared error, on minibatches of `--batch-size`
rows. -/
def train (runtime : Session.Config) (flags : Options.Training Options.CSV) :
    IO Trainer.Report := do
  Data.requireFile exeName "CSV dataset" flags.data.path RealData.missingAutoMPGHint
  let batch := flags.training.batchSize
  let trainer :=
    Trainer.create (model batch) <|
      { runtime with
          optimizer := optim.adam { lr := flags.training.lr }
          objective := .mse }
  let trained ← trainer.train
    (RealData.autoMPG flags.data.path batch runtime.seed)
    (flags.training.toTrainOptions
      (logTitle := "MLP tabular training")
      (logNotes := #[s!"dataset={flags.data.path}", s!"batch={batch}"]))
  pure trained.report

/-- Auto MPG CLI entrypoint for CPU or CUDA, by default one step at learning rate `1e-3`. -/
def main (args : List String) : IO UInt32 :=
  CSV.train exeName args
    Data.RealPaths.autoMPGCSV defaultLogPath 1 1e-3
    (Training.banner exeName "Auto MPG MLP regression")
    train (fun result => result.printSummary) (defaultBatchSize := batchSize)

end TorchLeanExamples.Models.Supervised.MLP

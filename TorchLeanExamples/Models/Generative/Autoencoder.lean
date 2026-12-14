/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

Run:
  python3 scripts/datasets/download_example_data.py --cifar10
  scripts/lake.sh -Kcuda=true exe torchlean autoencoder --device cuda --steps 1 --n-total 1
-/

module

public import TorchLeanExamples.Models.RealData
public import TorchLeanExamples.Models.Training

/-!
# Autoencoder CIFAR Example

Trains a dense `16 → 8 → 4 → 8 → 16` autoencoder, with ReLU between the layers and a sigmoid at the
end, to reproduce its input. The input is the first 16 values of one flattened, channel-first
CIFAR-10 image (the left half of the first channel's top row), and the target is the same vector.

The command uses Adam and mean squared error through the public `Trainer`, then prints a training
summary and writes the selected `TrainLog` JSON. It writes no reconstructed image files.
-/

@[expose] public section


namespace TorchLeanExamples.Models.Generative.Autoencoder
open TorchLean
open TorchLeanExamples.Models.TrainCommand

/-- CLI subcommand name used in terminal banners and error messages. -/
def subcommand : String := "autoencoder"

/-- Default JSON loss-curve path for this command. -/
def defaultLogPath : System.FilePath := Training.artifactPath "autoencoder"

/--
Data, hidden and latent widths (16, 8 and 4), shared by the model and the data loader.
-/
abbrev modelConfig : nn.Generative.Config :=
  { dataWidth := 16, hiddenWidth := 8, latentWidth := 4 }

/-- Data shape of a minibatch of `batch` 16-value CIFAR image prefixes, the input and the target
(the target is the input itself). -/
abbrev dataShape (batch : Nat) : Shape := modelConfig.dataShape [batch]

/--
Trainable dense autoencoder over a minibatch of `batch` vectors: the public
`nn.Generative.autoencoder` backbone with a sigmoid on its output. The command builds it at its
`--batch-size` and chooses the dataset, optimizer, runtime options and log path.
-/
def model (batch : Nat) : nn.Builder (nn.Sequential (dataShape batch) (dataShape batch)) :=
  nn.Sequential![
    nn.Generative.autoencoder modelConfig [batch],
    nn.op .sigmoid
  ]

/-- One-minibatch dataset of `batch` 16-value CIFAR vectors, each its own target. -/
def dataset (batch : Nat) (flags : Options.Training Options.NPY) (seed : Nat) :
    Data.Dataset (dataShape batch) (dataShape batch) :=
  RealData.cifarFeatureDataset batch modelConfig subcommand
    (fun tensor ↦ { input := tensor, target := tensor })
    flags.data seed

/-- Check that the CIFAR-10 image and label files exist, then train the autoencoder at the
`--batch-size` minibatch with Adam at the `--lr` learning rate and mean squared error. -/
def train (runtime : Session.Config) (flags : Options.Training Options.NPY) :
    IO Trainer.Report := do
  RealData.cifar10.requireFiles subcommand flags.data
  let batch := flags.training.batchSize
  let trainer :=
    Trainer.create (model batch) <|
      { runtime with
          optimizer := optim.adam { lr := flags.training.lr }
          objective := .mse }
  let trained ← trainer.train
    (dataset batch flags runtime.seed)
    (flags.training.toTrainOptions
      (logTitle := "Autoencoder CIFAR reconstruction")
      (logNotes := RealData.trainingNotes "cifar10" batch flags))
  pure trained.report

/--
Entry point for CIFAR reconstruction. It loads one real CIFAR minibatch of `--batch-size` images,
builds the reconstruction
sample `x -> x`, trains for `--steps` steps at learning rate `--lr` (by default 10 and `1e-3`),
prints the training summary and writes the training log.
-/
def main (args : List String) : IO UInt32 :=
  NPY.train subcommand args
    (fun rest => Options.Training.parse subcommand rest defaultLogPath 10 1e-3
      (parseData := RealData.parseCIFAR))
    (Training.banner subcommand "CIFAR vector reconstruction")
    train (fun result => result.printSummary)

end TorchLeanExamples.Models.Generative.Autoencoder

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

/-- Number of image vectors loaded for each training sample. -/
def batchSize : Nat := 1

/-- Input shape `[batchSize, 16]`: a batch of 16-value CIFAR image prefixes. -/
abbrev inputShape := modelConfig.dataShape [batchSize]

/-- Target shape, equal to `input` because the target is the input itself. -/
abbrev outputShape := modelConfig.dataShape [batchSize]

/--
Trainable dense autoencoder: the public `nn.Generative.autoencoder` backbone with a sigmoid
on its output. The command chooses the dataset, optimizer, runtime options and log path.
-/
def model : nn.Builder (nn.Sequential inputShape outputShape) :=
  nn.Sequential![
    nn.Generative.autoencoder modelConfig [batchSize],
    nn.op .sigmoid
  ]

/-- One-sample dataset whose input and target are the same 16-value CIFAR vector. -/
def dataset (flags : Options.Training Options.NPY) (seed : Nat) :
    Data.Dataset inputShape outputShape :=
  RealData.cifarFeatureDataset batchSize modelConfig subcommand
    (fun tensor ↦ { input := tensor, target := tensor })
    flags.data seed

/-- Check that the CIFAR-10 image and label files exist, then train the autoencoder with Adam at
the `--lr` learning rate and mean squared error. -/
def train (runtime : Session.Config) (flags : Options.Training Options.NPY) :
    IO (Trainer.TrainedModel inputShape outputShape) := do
  RealData.cifar10.requireFiles subcommand flags.data
  let trainer :=
    Trainer.create model <|
      { runtime with
          optimizer := optim.adam { lr := flags.training.lr }
          objective := .mse }
  trainer.train
    (dataset flags runtime.seed)
    (flags.training.toTrainOptions
      (logTitle := "Autoencoder CIFAR reconstruction")
      (logNotes := RealData.trainingNotes "cifar10" batchSize flags))

/--
Entry point for CIFAR reconstruction. It loads one real CIFAR minibatch, builds the reconstruction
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

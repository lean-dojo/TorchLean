/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# Full-batch fitting on synthetic data

The examples that call `main` (the perceptron, k-means, LeNet-5, AlexNet, VGG-11, MobileNetV2,
EfficientNet-B0 and DenseNet-121) train on a small dataset written in Lean, so each runs in seconds
with no download. They train with `Trainer.Session.fullBatch`, full-batch optimizer steps that
return the mean loss before and after. `main` parses the run flags (`--device`, `--seed`, ...),
trains and prints the two losses. `mix` is the deterministic hash that draws the data of BERT and
Word2Vec; the word2vec check of `TorchLeanTest.Models.Learning` states a loss threshold for it.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Classical.Fit
open TorchLean

/-- A deterministic hash of `k` below `2 ^ 16`, which draws the synthetic data of the examples. -/
def mix (k : Nat) : Nat := (k * 2654435761 + 12345) % 4294967296 / 65536

/-- Parse the run flags of `name` over `base`, build the trainer with `create`, take `steps`
full-batch steps on `samples` (`Trainer.Session.fullBatch`) and print the losses, the training-mode
ones with `trainingLoss`. -/
def main {σ τ : Shape} {target : autograd.Model.Target} (name : String) (base : Trainer.RunConfig)
    (steps : Nat) (create : Trainer.RunConfig → TorchLean.Trainer σ τ target)
    (samples : Array (target.Sample Float σ)) (args : List String)
    (trainingLoss : Bool := false) : IO Unit := do
  let runtime ← Trainer.RunConfig.parseCommandLine name args base
  let session ← (create runtime).open
  let (before, after) ← session.fullBatch samples steps trainingLoss
  IO.println s!"{name} (device={runtime.device.cliName}): {samples.size} samples, {steps} steps, \
    loss {before} -> {after}"

end TorchLeanExamples.Models.Classical.Fit

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean mobilenetv2 --device cuda
  scripts/lake.sh exe torchlean efficientnetb0 --device cuda
  scripts/lake.sh exe torchlean densenet121 --device cuda
-/

module

public import TorchLean.NN.Models.DenseNet
public import TorchLean.NN.Models.MobileNet
public import TorchLeanExamples.Models.Classical.Fit

/-!
# MobileNetV2, EfficientNet-B0 and DenseNet-121

`MBConvNet.Config.mobileNetV2` and `MBConvNet.Config.efficientNetB0` (`nn.mbconvNet`) and
`DenseNet.Config.denseNet` (`nn.denseNet`) on `3 × 32 × 32` images, their channel counts divided
by 8 so each trains in seconds on CUDA. They train in batch-norm's training mode on one batch of
`--batch-size` images (default 8): each model is built at that batch, reads `[batch, 3, 32, 32]`,
and the classes are axis 1 of the logits. The task is the synthetic one of `Vision.Classic`: class
0 bright in the left half, class 1 in the right half. Each model trains with Adam on the
cross-entropy.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Vision.Efficient
open TorchLean

/-- Images in the batch when `--batch-size` is not given. -/
def defaultBatchSize : Nat := 8

/-- One batch of `count` images in `Classic.samples`' pattern, alternating classes 0 and 1. -/
def batch (count : Nat) :
    Array (Sample.Supervised Float [count, 3, 32, 32] [count, 2]) :=
  #[{ input := Tensor.ofCoordFn fun (⟨n, _⟩, ⟨c, _⟩, ⟨i, _⟩, ⟨j, _⟩, _) =>
        let bright := if (j < 16) == (n % 2 == 0) then 1.0 else 0.0
        bright + 0.1 * Float.sin (Nat.toFloat (n * 7 + c * 3 + i * 5 + j))
      target := Tensor.ofCoordFn fun (⟨n, _⟩, ⟨k, _⟩, _) => if k == n % 2 then 1 else 0 }]

/-- MobileNetV2 with channels divided by 8 and no dropout. -/
abbrev mobileNetV2 : nn.MBConvNet.Config :=
  nn.MBConvNet.Config.mobileNetV2 (spatial := [32, 32]) (classCount := 2) (widthDivisor := 8)
    (dropout := none)

/-- EfficientNet-B0 with channels divided by 8 and no dropout. -/
abbrev efficientNetB0 : nn.MBConvNet.Config :=
  nn.MBConvNet.Config.efficientNetB0 (spatial := [32, 32]) (classCount := 2) (widthDivisor := 8)
    (dropout := none)

/-- DenseNet-121 with channels divided by 8. -/
abbrev denseNet121 : nn.DenseNet.Config :=
  nn.DenseNet.Config.denseNet (spatial := [32, 32]) (classCount := 2) (widthDivisor := 8)

/-- A model of the commands at a batch of `count` images. -/
abbrev Model : Type 1 :=
  (count : Nat) → nn.Builder (nn.Sequential [count, 3, 32, 32] [count, 2])

/-- Default run settings: Adam at rate `0.01`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.01 } }

/-- Read `--batch-size` (default `defaultBatchSize`), then train `model` at that batch for 30
full-batch steps on one batch of that many images with the cross-entropy over the class axis. -/
def run (name : String) (model : Model) (args : List String) : IO Unit := do
  let (count, rest) ← CLI.orThrow name <|
    CLI.takePositiveNatFlag args name "batch-size" (default := defaultBatchSize)
  Models.Classical.Fit.main name runConfig 30
    (fun runtime => Trainer.create (model count) { runtime with objective := .crossEntropy 1 })
    (batch count) rest (trainingLoss := true)

/-- Train the narrow MobileNetV2 for 30 steps. -/
def mainMobileNetV2 (args : List String) : IO Unit :=
  run "mobilenetv2" (fun count => nn.mbconvNet mobileNetV2 [count]) args

/-- Train the narrow EfficientNet-B0 for 30 steps. -/
def mainEfficientNetB0 (args : List String) : IO Unit :=
  run "efficientnetb0" (fun count => nn.mbconvNet efficientNetB0 [count]) args

/-- Train the narrow DenseNet-121 for 30 steps. -/
def mainDenseNet121 (args : List String) : IO Unit :=
  run "densenet121" (fun count => nn.denseNet denseNet121 [count]) args

end TorchLeanExamples.Models.Vision.Efficient

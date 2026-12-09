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
`batchSize` images, so each model reads `[batchSize, 3, 32, 32]` and the classes are axis 1 of the
logits. The task is the synthetic one of `Vision.Classic`: class 0 bright in the left half, class 1
in the right half. Each model trains with Adam on the cross-entropy.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Vision.Efficient
open TorchLean

/-- Images in the batch. -/
def batchSize : Nat := 8

/-- The input of each model. -/
abbrev inputShape : Shape := [batchSize, 3, 32, 32]

/-- The logits of each model. -/
abbrev outputShape : Shape := [batchSize, 2]

/-- One batch of `count` images in `Classic.samples`' pattern, alternating classes 0 and 1. -/
def batch (count : Nat := batchSize) :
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

/-- The trainer of `model` with the cross-entropy over the class axis. -/
def trainer (model : nn.Builder (nn.Sequential inputShape outputShape))
    (runtime : Trainer.RunConfig) : TorchLean.Trainer inputShape outputShape :=
  Trainer.create model { runtime with objective := .crossEntropy 1 }

/-- The `nn.mbconvNet` trainer of `mobileNetV2`. -/
def mobileNetV2Trainer : Trainer.RunConfig → TorchLean.Trainer inputShape outputShape :=
  trainer (nn.mbconvNet mobileNetV2 [batchSize])

/-- The `nn.mbconvNet` trainer of `efficientNetB0`. -/
def efficientNetB0Trainer : Trainer.RunConfig → TorchLean.Trainer inputShape outputShape :=
  trainer (nn.mbconvNet efficientNetB0 [batchSize])

/-- The `nn.denseNet` trainer of `denseNet121`. -/
def denseNetTrainer : Trainer.RunConfig → TorchLean.Trainer inputShape outputShape :=
  trainer (nn.denseNet denseNet121 [batchSize])

/-- Default run settings: Adam at rate `0.01`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.01 } }

/-- Train the narrow MobileNetV2 for 30 steps. -/
def mainMobileNetV2 (args : List String) : IO Unit :=
  Models.Classical.Fit.main "mobilenetv2" runConfig 30 mobileNetV2Trainer (batch) args
    (trainingLoss := true)

/-- Train the narrow EfficientNet-B0 for 30 steps. -/
def mainEfficientNetB0 (args : List String) : IO Unit :=
  Models.Classical.Fit.main "efficientnetb0" runConfig 30 efficientNetB0Trainer
    (batch) args (trainingLoss := true)

/-- Train the narrow DenseNet-121 for 30 steps. -/
def mainDenseNet121 (args : List String) : IO Unit :=
  Models.Classical.Fit.main "densenet121" runConfig 30 denseNetTrainer (batch) args
    (trainingLoss := true)

end TorchLeanExamples.Models.Vision.Efficient

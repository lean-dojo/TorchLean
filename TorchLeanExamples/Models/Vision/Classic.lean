/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

  scripts/lake.sh exe torchlean lenet5 --device cpu
  scripts/lake.sh -Kcuda=true exe torchlean alexnet --device cuda
  scripts/lake.sh exe torchlean vgg11
-/

module

public import TorchLean.NN.Models.CNN
public import TorchLeanExamples.Models.Classical.Fit

/-!
# LeNet-5, AlexNet and VGG

The classic convolutional classifiers as named configurations of `nn.cnn`: `CNN.Config.leNet5` on
`32 × 32` grey images, and `CNN.Config.alexNet` (`64 × 64`) and VGG-11 (`CNN.Config.vgg`,
`32 × 32`) on colour images with their channel counts divided by 16 and hidden widths of 32. The
task is synthetic: an image of class 0 is bright in its left half, one of class 1 in its right
half, under a fixed per-sample pattern. Each model trains with Adam on the cross-entropy.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Vision.Classic
open TorchLean

/-- `count` `channels × size × size` images, alternating classes 0 and 1, with one-hot targets. -/
def samples (channels size : Nat) (count : Nat := 8) :
    Array (Sample.Supervised Float (Shape.dim channels [size, size]) [2]) :=
  (Array.range count).map fun n =>
    let label := n % 2
    let pixel (c i j : Nat) : Float :=
      let bright := if (j < size / 2) == (label == 0) then 1.0 else 0.0
      bright + 0.1 * Float.sin (Nat.toFloat (n * 7 + c * 3 + i * 5 + j))
    { input := Tensor.ofCoordFn fun (⟨c, _⟩, ⟨i, _⟩, ⟨j, _⟩, _) => pixel c i j
      target := Tensor.ofFn fun k => if k.val == label then 1 else 0 }

/-- LeNet-5 on one `32 × 32` channel, two classes. -/
abbrev leNet5 : nn.CNN.Config 2 := nn.CNN.Config.leNet5 (classCount := 2)

/-- AlexNet on three `64 × 64` channels, channels divided by 16, hidden width 32, no dropout. -/
abbrev alexNet : nn.CNN.Config 2 :=
  nn.CNN.Config.alexNet (spatial := [64, 64]) (classCount := 2) (channelDivisor := 16)
    (hiddenWidth := 32) (dropout := none)

/-- VGG-11 on three `32 × 32` channels, channels divided by 16, hidden width 32, no dropout. -/
abbrev vgg11 : nn.CNN.Config 2 :=
  nn.CNN.Config.vgg [1, 1, 2, 2, 2] (spatial := [32, 32]) (classCount := 2) (channelDivisor := 16)
    (hiddenWidth := 32) (dropout := none)

/-- The trainer of `config` with the cross-entropy on the logits. -/
def trainer (config : nn.CNN.Config 2) (runtime : Trainer.RunConfig) :
    TorchLean.Trainer (config.inputShape) (config.outputShape) :=
  Trainer.create (nn.cnn config) { runtime with objective := .crossEntropy 0 }

/-- Default run settings: Adam at rate `0.001`. -/
def runConfig : Trainer.RunConfig := { optimizer := optim.adam { lr := 0.001 } }

/-- Train LeNet-5 for 30 full-batch steps. -/
def mainLeNet5 (args : List String) : IO Unit :=
  Models.Classical.Fit.main "lenet5" runConfig 30 (trainer leNet5) (samples 1 32) args

/-- Train the small AlexNet for 30 full-batch steps. -/
def mainAlexNet (args : List String) : IO Unit :=
  Models.Classical.Fit.main "alexnet" runConfig 30 (trainer alexNet) (samples 3 64) args

/-- Train the small VGG-11 for 30 full-batch steps. -/
def mainVGG11 (args : List String) : IO Unit :=
  Models.Classical.Fit.main "vgg11" runConfig 30 (trainer vgg11) (samples 3 32) args

end TorchLeanExamples.Models.Vision.Classic

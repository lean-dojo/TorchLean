/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# Convolutional Classifier

`cnn` builds a classifier over any `batchShape` and any number of spatial axes from a
`CNN.Config`. Each stage configures its own convolution, activation, optional dropout and pooling.
The linear head reads the flattened final feature map, and with no stages it reads the flattened
input.

Inside a stage the order is the `leading` convolution blocks, then the stage's own block
(convolution, activation, the optional dropout), then max or average pooling, as `convPoolBlock`
builds it. The head is an `nn.mlp`, by default one linear layer.

The two-block network, two stages of a 3 × 3 convolution with padding 1, ReLU and 2 × 2 max pooling
with stride 2 into 32 and then 64 channels, and a head of ten classes, is this configuration:

```lean
def stage (channels : Nat) : nn.ConvPoolBlock.Config 2 :=
  { block := { convolution :=
      { outChannels := channels, kernel := ![3, 3], padLow := ![1, 1] } }
    pooling := { kernel := ![2, 2], stride := ![2, 2] } }

def twoBlock : nn.CNN.Config 2 :=
  { inChannels := 1, spatial := [28, 28], stages := [stage 32, stage 64], classCount := 10 }
```

On the 28 × 28 image each convolution keeps the size and each pool halves it, so the head reads
64 · 7 · 7 = 3136 features. Over `d` spatial axes the kernel sizes, paddings and windows are
vectors of length `d`.

`CNN.Config.leNet5`, `CNN.Config.alexNet` and `CNN.Config.vgg` (VGG-11 to VGG-19 by the
convolutions per stage) are the classic architectures as configurations of this one builder;
`nn.cnn (CNN.Config.vgg [2, 2, 3, 3, 3])` is torchvision's `vgg16()` without batch norm. References:

- Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document
  recognition", Proceedings of the IEEE 86(11), 2278-2324 (1998). https://doi.org/10.1109/5.726791
- A. Krizhevsky, I. Sutskever and G. E. Hinton, "ImageNet Classification with Deep Convolutional
  Neural Networks", NeurIPS 25 (2012).
- K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image
  Recognition", ICLR 2015. https://arxiv.org/abs/1409.1556

The test `TorchLeanTest.Interop.PyTorchRoundtrip.run` checks a model of this layout against PyTorch
in float64. Its two stages of 3 × 3 convolution with padding 1, ReLU and
2 × 2 max pooling run on an 8 × 8 single-channel input, and a linear head follows. That test model
is put together from `nn.conv` and `nn.maxPool`, so it doesn't go through `cnn`.
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean

namespace nn

/-- Configuration for a convolutional classifier over `d` spatial axes. -/
structure CNN.Config (d : Nat) where
  /-- Number of channels in each input sample. -/
  inChannels : Nat
  /-- Extent of each spatial axis. -/
  spatial : Tensor Nat [d]
  /-- Ordered convolution/activation/pooling stages. -/
  stages : List (ConvPoolBlock.Config d) := []
  /-- Number of classifier logits per sample. -/
  classCount : Nat
  /-- The classifier head on the flattened features, an `nn.mlp`: with no hidden widths (the
  default) one linear layer, otherwise the fully connected stack of LeNet, AlexNet or VGG. -/
  head : MLP.Config := {}

namespace CNN.Config

/-- Validate the complete classifier geometry before allocating convolution or head parameters. -/
def validate {d : Nat} (config : CNN.Config d) : Except String Unit := do
  let rec
    /-- Validate each stage for the channel count and spatial extents it receives, then require the
    channel count and the spatial extents after the last stage to be positive. -/
    stages (channels : Nat) (spatial : Tensor Nat [d]) :
        List (ConvPoolBlock.Config d) → Except String Unit
      | [] => do
          if channels = 0 then
            throw "CNN: input channel count must be positive"
          if spatial.prod = 0 then
            throw "CNN: input spatial dimensions must be positive"
      | stage :: remaining => do
          stage.validate channels spatial (kind := "CNN")
          stages stage.block.convolution.outChannels
            (stage.outputSpatial spatial)
            remaining
  stages config.inChannels config.spatial config.stages
  if config.classCount = 0 then
    throw "CNN: class count must be positive"

end CNN.Config

/-- Input tensor shape after prepending an arbitrary batch shape. -/
abbrev CNN.Config.inputShape {d : Nat} (config : CNN.Config d)
    (batchShape : Shape := []) : Shape :=
  batchShape ++ (Shape.dim config.inChannels (config.spatial.to Shape))

/-- Classifier output shape with the same batch shape as the input. -/
abbrev CNN.Config.outputShape {d : Nat} (config : CNN.Config d)
    (batchShape : Shape := []) : Shape :=
  batchShape ++ [config.classCount]

/-- Build the configured feature stages, flatten their output, and apply the linear head. -/
def cnn {d : Nat} (config : CNN.Config d) (batchShape : Shape := []) :
    Builder (Sequential (config.inputShape batchShape) (config.outputShape batchShape)) :=
  let rec
    /-- The `stages` on `channels` channels of spatial extents `spatial`, followed by the
    flattening and the linear head. -/
    buildStages (channels : Nat) (spatial : Tensor Nat [d])
        (stages : List (ConvPoolBlock.Config d)) :
        Builder
          (Sequential (batchShape ++ (Shape.dim channels (spatial.to Shape)))
            (config.outputShape batchShape)) :=
      match stages with
      | [] =>
          let featureShape := Shape.dim channels (spatial.to Shape)
          nn.Sequential![
            nn.op (.reshape (Shape.size_append_eq_size_append_singleton batchShape featureShape)),
            mlp featureShape.size config.classCount config.head (batchShape := batchShape)
          ]
      | stage :: remaining => do
          let current ← convPoolBlock spatial stage (batchShape := batchShape)
            (inChannels := channels)
          let rest ← buildStages stage.block.convolution.outChannels
            (stage.outputSpatial spatial)
            remaining
          pure (current >>> rest)
  match config.validate with
  | .error message =>
      pure <| nn.Sequential.invalid
        (config.inputShape batchShape) (config.outputShape batchShape) "CNN" message
  | .ok () => buildStages config.inChannels config.spatial config.stages

namespace CNN.Config

/-- A square `k × k` window of stride `stride` and padding `padding`. -/
abbrev square (k : Nat) (stride : Nat := 1) (padding : Nat := 0) : Shape.Window 2 :=
  { kernel := ![k, k], stride := ![stride, stride], padLow := ![padding, padding] }

/-- LeNet-5 (LeCun et al. 1998, Section II.B): `5 × 5` convolutions into 6 and 16 channels, each
followed by tanh and `2 × 2` average pooling, then fully connected layers of 120 and 84 units with
tanh and the `classCount` logits. On a `32 × 32` input the features are `16 × 5 × 5`; for `28 × 28`
MNIST digits pass `padding := 2`, as the usual PyTorch port does. The original's partial C3
connection table and RBF output are replaced by a full convolution and a linear layer. -/
def leNet5 (inChannels : Nat := 1) (spatial : Tensor Nat [2] := [32, 32])
    (classCount : Nat := 10) (padding : Nat := 0) : CNN.Config 2 :=
  { inChannels, spatial, classCount
    stages :=
      [ { block := { convolution := { square 5 (padding := padding) with outChannels := 6 }
                     activation := .tanh }
          pooling := square 2 2, poolKind := .avg true }
      , { block := { convolution := { square 5 with outChannels := 16 }, activation := .tanh }
          pooling := square 2 2, poolKind := .avg true } ]
    head := { hiddenWidths := [120, 84], activation := .tanh } }

/-- AlexNet (Krizhevsky, Sutskever and Hinton 2012) in torchvision's single-tower layout:
convolutions `11 × 11` stride 4 into 64, `5 × 5` into 192, then three `3 × 3` into 384, 256 and 256
channels, each with ReLU, max pooling `3 × 3` stride 2 after the first, second and fifth, then two
hidden layers of `hiddenWidth` (4096) units with ReLU and dropout `dropout`. On a `224 × 224` input
the features are `256 × 6 × 6`, where torchvision's adaptive average pooling is the identity. Every
channel count is divided by `channelDivisor`, which gives the small variants the tests train. The
dropout follows each hidden activation, where torchvision puts it before each hidden linear layer.
-/
def alexNet (inChannels : Nat := 3) (spatial : Tensor Nat [2] := [224, 224])
    (classCount : Nat := 1000) (channelDivisor : Nat := 1) (hiddenWidth : Nat := 4096)
    (dropout : Option Float := some 0.5) : CNN.Config 2 :=
  let conv (outChannels : Nat) (window : Shape.Window 2) : ConvBlock.Config 2 :=
    { convolution := { window with outChannels := outChannels / channelDivisor } }
  { inChannels, spatial, classCount
    stages :=
      [ { block := conv 64 (square 11 4 2), pooling := square 3 2 }
      , { block := conv 192 (square 5 1 2), pooling := square 3 2 }
      , { leading := [conv 384 (square 3 1 1), conv 256 (square 3 1 1)]
          block := conv 256 (square 3 1 1), pooling := square 3 2 } ]
    head := { hiddenWidths := [hiddenWidth, hiddenWidth], dropout? := dropout } }

/-- VGG (Simonyan and Zisserman 2015, Table 1): five stages of `3 × 3` convolutions with padding 1
and ReLU into 64, 128, 256, 512 and 512 channels, `blocksPerStage` convolutions each, each stage
followed by `2 × 2` max pooling, then two hidden layers of `hiddenWidth` (4096) units with ReLU and
dropout. On a `224 × 224` input the features are `512 × 7 × 7`. Channel counts are divided by
`channelDivisor`. VGG-11, VGG-13, VGG-16 and VGG-19 are configurations A, B, D and E, with
`blocksPerStage` `[1, 1, 2, 2, 2]`, `[2, 2, 2, 2, 2]`, `[2, 2, 3, 3, 3]` and `[2, 2, 4, 4, 4]`. -/
def vgg (blocksPerStage : Tensor Nat [5]) (inChannels : Nat := 3)
    (spatial : Tensor Nat [2] := [224, 224]) (classCount : Nat := 1000)
    (channelDivisor : Nat := 1) (hiddenWidth : Nat := 4096)
    (dropout : Option Float := some 0.5) : CNN.Config 2 :=
  let conv (outChannels : Nat) : ConvBlock.Config 2 :=
    { convolution := { square 3 1 1 with outChannels := outChannels / channelDivisor } }
  { inChannels, spatial, classCount
    stages := (List.finRange 5).map fun stage =>
      let width := 64 * 2 ^ min stage.val 3
      { leading := List.replicate (blocksPerStage.getScalar stage - 1) (conv width)
        block := conv width
        pooling := square 2 2 }
    head := { hiddenWidths := [hiddenWidth, hiddenWidth], dropout? := dropout } }

end CNN.Config

end nn
end TorchLean

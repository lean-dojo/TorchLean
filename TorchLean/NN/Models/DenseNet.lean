/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# DenseNet

DenseNet (Huang et al.) connects each layer of a dense block to every later one: a layer reads the
channel concatenation of the block input and all earlier layers' outputs, and adds `growthRate`
channels of its own. A layer is the bottleneck `BN → ReLU → 1 × 1 conv (bnSize · growthRate) →
BN → ReLU → 3 × 3 conv (growthRate)`, and `nn.concatBranches` appends its output to its input
along the channel axis. Between blocks a transition (`BN → ReLU → 1 × 1 conv → 2 × 2 average
pooling`) halves the channels and the spatial extents.

- `nn.denseLayer` and `nn.denseBlock` build one layer and one block.
- `nn.denseNet` is the classifier: a stride-2 `7 × 7` stem with batch norm, ReLU and `3 × 3`
  stride-2 max pooling, the blocks and transitions, a final batch norm and ReLU, global average
  pooling and a linear layer.
- `DenseNet.Config.denseNet` at its default blocks of 6, 12, 24 and 16 layers (growth 32, stem 64)
  is torchvision's `densenet121()`; the blocks of DenseNet-169 and DenseNet-201 are arguments.

Batch norm needs a nonempty `batchShape`. The convolutions keep their bias, where torchvision drops
it.

Reference: G. Huang, Z. Liu, L. van der Maaten and K. Q. Weinberger, "Densely Connected
Convolutional Networks", CVPR 2017. https://arxiv.org/abs/1608.06993
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean

namespace nn

/-- The bottleneck `BN → ReLU → 1 × 1 conv → BN → ReLU → 3 × 3 conv` of a dense layer on
`batchShape ++ channels × spatial`, its output concatenated after its input along the channel axis.
PyTorch analogue: torchvision's `_DenseLayer`. -/
def denseLayer {d channels : Nat} (spatial : Tensor Nat [d]) (growthRate : Nat)
    (bnSize : Nat := 4) (batchShape : Shape := [1]) :
    Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
      (batchShape ++ Shape.dim (channels + growthRate) (spatial.to Shape))) := do
  let same : Conv.Config d :=
    { Shape.Window.samePadding (fun _ => 1) with outChannels := growthRate }
  let conv3 ← conv spatial same (inChannels := bnSize * growthRate) (batchShape := batchShape)
    (outSpatial := spatial)
    (hOut := Shape.Window.convOutputSpatial_samePadding spatial (fun _ => 1))
  let bottleneck ← nn.Sequential![
    batchNorm spatial (channels := channels) (batchShape := batchShape),
    op .relu,
    conv spatial ((Shape.Window.unit _).convolution (bnSize * growthRate)) (inChannels := channels)
      (batchShape := batchShape) (outSpatial := spatial),
    batchNorm spatial (channels := bnSize * growthRate) (batchShape := batchShape),
    op .relu,
    pure conv3 ]
  pure <| concatBranches (Sequential.id _) bottleneck

/-- `layers` dense layers on `channels` input channels, ending with
`channels + layers * growthRate`. PyTorch analogue: torchvision's `_DenseBlock`. -/
def denseBlock {d : Nat} (spatial : Tensor Nat [d]) (growthRate : Nat) (bnSize : Nat := 4)
    (batchShape : Shape := [1]) : (channels layers : Nat) →
    Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
      (batchShape ++ Shape.dim (channels + layers * growthRate) (spatial.to Shape)))
  | channels, 0 => pure (by simpa using Sequential.id (batchShape ++ Shape.dim channels
      (spatial.to Shape)))
  | channels, layers + 1 => do
      let first ← denseLayer spatial growthRate bnSize batchShape (channels := channels)
      let rest ← denseBlock spatial growthRate bnSize batchShape (channels + growthRate) layers
      have h : channels + growthRate + layers * growthRate =
          channels + (layers + 1) * growthRate := by rw [Nat.succ_mul]; omega
      let rest : Sequential
          (batchShape ++ Shape.dim (channels + growthRate) (spatial.to Shape))
          (batchShape ++ Shape.dim (channels + (layers + 1) * growthRate) (spatial.to Shape)) := by
        rw [← h]; exact rest
      pure (first >>> rest)

/-- One dense block of a DenseNet. -/
structure DenseNet.Block where
  /-- Dense layers in the block. -/
  layers : Nat

/-- A DenseNet classifier on `inChannels × spatial` images. -/
structure DenseNet.Config where
  /-- Channels of each input image. -/
  inChannels : Nat := 3
  /-- Height and width of each input image. -/
  spatial : Tensor Nat [2] := [224, 224]
  /-- Channels of the `7 × 7` stem convolution. -/
  stemChannels : Nat := 64
  /-- Channels each dense layer adds. -/
  growthRate : Nat := 32
  /-- The bottleneck width is `bnSize * growthRate`. -/
  bnSize : Nat := 4
  /-- Layers in each dense block; a transition follows every block but the last. -/
  blocks : List DenseNet.Block := [⟨6⟩, ⟨12⟩, ⟨24⟩, ⟨16⟩]
  /-- Classifier logits. -/
  classCount : Nat := 1000

namespace DenseNet.Config

/-- The stem convolution, `7 × 7` with stride 2 and padding 3. -/
def stem (config : DenseNet.Config) : Conv.Config 2 :=
  { kernel := ![7, 7], stride := ![2, 2], padLow := ![3, 3]
    outChannels := config.stemChannels }

/-- The `3 × 3` stride-2 max pooling after the stem. -/
def stemPool : Shape.Window 2 := { kernel := ![3, 3], stride := ![2, 2], padLow := ![1, 1] }

/-- The `2 × 2` stride-2 average pooling of a transition. -/
def transitionPool : Shape.Window 2 := { kernel := ![2, 2], stride := ![2, 2] }

/-- A DenseNet with dense blocks of `blocks` layers, 64 stem channels and growth rate 32, both
divided by `widthDivisor` (at least one channel). DenseNet-121, DenseNet-169 and DenseNet-201
(Huang et al. 2017, Table 1) have blocks of 6, 12, 24 and 16, of 6, 12, 32 and 32, and of 6, 12,
48 and 32 layers. -/
def denseNet (blocks : List DenseNet.Block := [⟨6⟩, ⟨12⟩, ⟨24⟩, ⟨16⟩]) (inChannels : Nat := 3)
    (spatial : Tensor Nat [2] := [224, 224]) (classCount : Nat := 1000) (widthDivisor : Nat := 1) :
    DenseNet.Config :=
  { inChannels, spatial, classCount, blocks
    stemChannels := max 1 (64 / widthDivisor), growthRate := max 1 (32 / widthDivisor) }

end DenseNet.Config

/-- The DenseNet classifier of `config` on `batchShape ++ inChannels × spatial`. PyTorch analogue:
`torchvision.models.densenet121`. -/
def denseNet (config : DenseNet.Config) (batchShape : Shape := [1]) :
    Builder (Sequential (batchShape ++ Shape.dim config.inChannels (config.spatial.to Shape))
      (batchShape ++ [config.classCount])) := do
  let convSpatial := config.stem.convOutputSpatial config.spatial
  let stemSpatial := DenseNet.Config.stemPool.poolOutputSpatial convSpatial
  let stem ← nn.Sequential![
    conv config.spatial config.stem (inChannels := config.inChannels) (batchShape := batchShape),
    batchNorm convSpatial (channels := config.stemChannels) (batchShape := batchShape),
    op .relu,
    maxPool convSpatial DenseNet.Config.stemPool (channels := config.stemChannels)
      (batchShape := batchShape) ]
  let rec
    /-- The `blocks` on `channels × spatial`, each but the last followed by a transition,
    then the final batch norm, ReLU, pooling and classifier. -/
    blocks (channels : Nat) (spatial : Tensor Nat [2]) :
        List DenseNet.Block →
          Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
            (batchShape ++ [config.classCount]))
      | [] => nn.Sequential![
          batchNorm spatial (channels := channels) (batchShape := batchShape),
          op .relu,
          globalAvgPool spatial (channels := channels) (batchShape := batchShape),
          linear channels config.classCount (batchShape := batchShape) ]
      | [⟨layers⟩] => do
          let block ← denseBlock spatial config.growthRate config.bnSize batchShape channels layers
          pure (block >>> (← blocks _ spatial []))
      | ⟨layers⟩ :: next :: rest => do
          let block ← denseBlock spatial config.growthRate config.bnSize batchShape channels layers
          let width := channels + layers * config.growthRate
          let pooled := DenseNet.Config.transitionPool.poolOutputSpatial spatial
          let transition ← nn.Sequential![
            batchNorm spatial (channels := width) (batchShape := batchShape),
            op .relu,
            conv spatial ((Shape.Window.unit _).convolution (width / 2)) (inChannels := width)
              (batchShape := batchShape) (outSpatial := spatial),
            avgPool spatial DenseNet.Config.transitionPool (channels := width / 2)
              (batchShape := batchShape) ]
          pure (block >>> transition >>> (← blocks (width / 2) pooled (next :: rest)))
  if config.classCount = 0 || config.growthRate = 0 || config.stemChannels = 0 then
    pure <| nn.Sequential.invalid _ _ "DenseNet" "DenseNet: widths must be positive"
  else
    pure (stem >>> (← blocks config.stemChannels stemSpatial config.blocks))

end nn

end TorchLean

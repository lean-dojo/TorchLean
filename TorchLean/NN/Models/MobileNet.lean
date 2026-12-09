/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder

/-!
# MobileNetV2 and EfficientNet-B0

Both networks stack the inverted-residual block of MobileNetV2 (Sandler et al., Section 3.3), which
EfficientNet calls MBConv: a `1 × 1` convolution expanding the channels by `expandRatio`, a
depthwise `k × k` convolution (`groups` equal to its channels, as `torch.nn.Conv2d`), an optional
squeeze-and-excitation gate (Hu et al.), and a `1 × 1` projection with no activation. Each
convolution is followed by batch normalization, the first two by the activation, and the input is
added back when the stride is one and the channel count is kept.

- `nn.invertedResidual` builds one block from an `InvertedResidual.Config`.
- `nn.squeezeExcitation` gates each channel by `sigmoid (W₂ act (W₁ (avg x)))`, composed from
  global average pooling, two linear layers, `Op.broadcast` and `Op.mul`.
- `nn.mbconvNet` is the classifier: a stride-2 `3 × 3` stem, the blocks, a `1 × 1` head convolution,
  global average pooling, optional dropout and a linear layer.
- `MBConvNet.Config.mobileNetV2` (Table 2, ReLU6, no gate) and `MBConvNet.Config.efficientNetB0`
  (Table 1, SiLU, gate with a quarter of the block's input channels) are the two networks; their
  `widthDivisor` divides every channel count for small variants.

The convolutions keep their bias, where torchvision drops it before batch normalization, and the
blocks are not rounded to multiples of eight. The activations are ReLU6
(`Activation.Kind.hardtanh 0 6`) and SiLU.

References:

- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted Residuals and
  Linear Bottlenecks", CVPR 2018. https://arxiv.org/abs/1801.04381
- M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
  ICML 2019. https://arxiv.org/abs/1905.11946
- J. Hu, L. Shen and G. Sun, "Squeeze-and-Excitation Networks", CVPR 2018.
  https://arxiv.org/abs/1709.01507
-/

@[expose] public section

open scoped TorchLean.nn.Sequential

namespace TorchLean

open Ops

namespace nn

/-- Squeeze-and-excitation over `batchShape ++ channels × spatial`: global average pooling, a
linear layer to `squeezeChannels`, `activation`, a linear layer back and a sigmoid give one gate
per sample and channel, which multiplies its feature map. PyTorch analogue:
`torchvision.ops.SqueezeExcitation`. -/
def squeezeExcitation {d channels : Nat} (spatial : Tensor Nat [d]) (squeezeChannels : Nat)
    (activation : Activation.Kind := .silu) (batchShape : Shape := []) :
    Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
      (batchShape ++ Shape.dim channels (spatial.to Shape))) := do
  let shape := batchShape ++ Shape.dim channels (spatial.to Shape)
  let gate ← nn.Sequential![
    globalAvgPool spatial (channels := channels) (batchShape := batchShape),
    linear channels squeezeChannels (batchShape := batchShape),
    nn.activation activation,
    linear squeezeChannels channels (batchShape := batchShape),
    op (.sigmoid (s := batchShape ++ [channels]))
  ]
  -- The input is read as `samples × channels × positions` and the gate as
  -- `samples × channels × 1`, so the gate broadcasts along the last axis, the right-aligned
  -- broadcast that LibTorch runs.
  let n := batchShape.size
  let flat : Shape := [n, channels, (spatial.to Shape).size]
  have hInput : shape.size = flat.size := by simp [shape, flat, n, Shape.size]
  have hGate : (batchShape ++ [channels]).size = (Shape.keepAxis flat 2).size := by
    simp [n, flat, Shape.keepAxis, Shape.size]
  pure <| Sequential.fromLayer <|
    Layer.combineBranches "SqueezeExcitation" (Sequential.id shape) gate
      fun {α} _ _ {m} _ _ x g => do
        let x ← Ops.apply (m := m) (α := α) (.reshape hInput) (x, ())
        let g ← Ops.apply (m := m) (α := α) (.reshape hGate) (g, ())
        let spread ← Ops.apply (m := m) (α := α)
          (.broadcast (Shape.canBroadcastTo_keepAxis flat 2).dims
            (Shape.canBroadcastTo_keepAxis flat 2).broadcastDims) (g, ())
        let y ← Ops.apply (m := m) (α := α) (.mul (s := flat)) (x, spread, ())
        Ops.apply (m := m) (α := α) (.reshape hInput.symm) (y, ())

/-- One inverted-residual (MBConv) block. -/
structure InvertedResidual.Config where
  /-- Output channels. -/
  outChannels : Nat
  /-- The hidden width is `expandRatio` times the input channels; with `1` there is no expansion
  convolution. -/
  expandRatio : Nat := 6
  /-- Side of the depthwise kernel, odd; its padding is `kernelSize / 2`. -/
  kernelSize : Nat := 3
  /-- Stride of the depthwise convolution. -/
  stride : Nat := 1
  /-- Width of the squeeze-and-excitation bottleneck; `0` leaves the gate out. -/
  squeezeChannels : Nat := 0
  /-- The activation after the expansion, the depthwise convolution and inside the gate. -/
  activation : Activation.Kind := .hardtanh 0 6

namespace InvertedResidual.Config

/-- The depthwise convolution on `hidden` channels. -/
def depthwise (config : InvertedResidual.Config) (hidden : Nat) : Conv.Config 2 :=
  { kernel := ![config.kernelSize, config.kernelSize]
    stride := ![config.stride, config.stride]
    padLow := ![config.kernelSize / 2, config.kernelSize / 2]
    outChannels := hidden
    groups := hidden }

/-- The spatial extents of the block's output. -/
abbrev outputSpatial (config : InvertedResidual.Config) (inChannels : Nat)
    (spatial : Tensor Nat [2]) : Tensor Nat [2] :=
  (config.depthwise (config.expandRatio * inChannels)).convOutputSpatial spatial

/-- Positive widths, ratio and stride, and an odd kernel. -/
def validate (config : InvertedResidual.Config) (inChannels : Nat) : Except String Unit := do
  if inChannels = 0 || config.outChannels = 0 then
    throw "InvertedResidual: channel counts must be positive"
  if config.expandRatio = 0 then throw "InvertedResidual: expand ratio must be positive"
  if config.stride = 0 then throw "InvertedResidual: stride must be positive"
  if config.kernelSize % 2 = 0 then throw "InvertedResidual: kernel size must be odd"

end InvertedResidual.Config

/-- One inverted-residual (MBConv) block on `batchShape ++ inChannels × spatial`: the expansion
(`1 × 1` convolution, batch norm, activation) unless `expandRatio = 1`, the depthwise convolution,
batch norm and activation, the optional squeeze-and-excitation, then the `1 × 1` projection and
batch norm, with the input added when the stride is one and `outChannels = inChannels`. Batch norm
needs a nonempty `batchShape`. PyTorch analogue: torchvision's `InvertedResidual` and `MBConv`. -/
def invertedResidual {inChannels : Nat} (spatial : Tensor Nat [2])
    (config : InvertedResidual.Config) (batchShape : Shape := [1]) :
    Builder (Sequential (batchShape ++ Shape.dim inChannels (spatial.to Shape))
      (batchShape ++
        Shape.dim config.outChannels ((config.outputSpatial inChannels spatial).to Shape))) := do
  let hidden := config.expandRatio * inChannels
  let outSpatial := config.outputSpatial inChannels spatial
  match config.validate inChannels with
  | .error message => pure <| nn.Sequential.invalid _ _ "InvertedResidual" message
  | .ok () =>
  let expand : Sequential (batchShape ++ Shape.dim inChannels (spatial.to Shape))
      (batchShape ++ Shape.dim hidden (spatial.to Shape)) ←
    if h : config.expandRatio = 1 then
      have : hidden = inChannels := by simp [hidden, h]
      pure <| this ▸ Sequential.id _
    else nn.Sequential![
      conv spatial ((Shape.Window.unit _).convolution hidden) (inChannels := inChannels)
          (batchShape := batchShape) (outSpatial := spatial),
      batchNorm spatial (channels := hidden) (batchShape := batchShape),
      nn.activation config.activation ]
  let depthwise ← nn.Sequential![
    conv spatial (config.depthwise hidden) (inChannels := hidden) (batchShape := batchShape),
    batchNorm outSpatial (channels := hidden) (batchShape := batchShape),
    nn.activation config.activation ]
  let gate : Sequential (batchShape ++ Shape.dim hidden (outSpatial.to Shape))
      (batchShape ++ Shape.dim hidden (outSpatial.to Shape)) ←
    if config.squeezeChannels = 0 then pure (Sequential.id _)
    else squeezeExcitation outSpatial config.squeezeChannels config.activation batchShape
  let project ← nn.Sequential![
    conv outSpatial ((Shape.Window.unit _).convolution config.outChannels) (inChannels := hidden)
      (batchShape := batchShape) (outSpatial := outSpatial),
    batchNorm outSpatial (channels := config.outChannels) (batchShape := batchShape) ]
  let branch := expand >>> depthwise >>> gate >>> project
  -- The stride is checked apart from the shapes: a stride-2 block on a `1 × 1` image keeps them.
  if h : config.stride = 1 ∧ batchShape ++ Shape.dim config.outChannels (outSpatial.to Shape) =
      batchShape ++ Shape.dim inChannels (spatial.to Shape) then
    let sameShape : Sequential (batchShape ++ Shape.dim inChannels (spatial.to Shape))
        (batchShape ++ Shape.dim inChannels (spatial.to Shape)) := by
      simpa only [outSpatial, h.2] using branch
    pure <| by simpa only [outSpatial, h.2] using residual sameShape
  else pure branch

/-- An inverted-residual classifier on `inChannels × spatial` images. -/
structure MBConvNet.Config where
  /-- Channels of each input image. -/
  inChannels : Nat := 3
  /-- Height and width of each input image. -/
  spatial : Tensor Nat [2] := [224, 224]
  /-- Channels of the stride-2 `3 × 3` stem convolution. -/
  stemChannels : Nat
  /-- The blocks, in order. -/
  blocks : List InvertedResidual.Config
  /-- Channels of the `1 × 1` head convolution before pooling. -/
  headChannels : Nat
  /-- Dropout before the classifier. -/
  dropout? : Option Float := some 0.2
  /-- Classifier logits. -/
  classCount : Nat := 1000
  /-- The activation of the stem, the blocks and the head. -/
  activation : Activation.Kind := .hardtanh 0 6

namespace MBConvNet.Config

/-- The stem convolution. -/
def stem (config : MBConvNet.Config) : Conv.Config 2 :=
  { kernel := ![3, 3], stride := ![2, 2], padLow := ![1, 1]
    outChannels := config.stemChannels }

/-- `count` blocks of `outChannels`, the first of stride `stride` and the rest of stride one. -/
def repeated (count outChannels : Nat) (stride : Nat) (block : InvertedResidual.Config) :
    List InvertedResidual.Config :=
  (List.range count).map fun i =>
    { block with outChannels, stride := if i = 0 then stride else 1 }

/-- MobileNetV2 (Sandler et al., Table 2): stem 32, the bottleneck rows `(t, c, n, s)` =
`(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2),
(6, 320, 1, 1)` with `3 × 3` depthwise kernels and ReLU6, head 1280, dropout 0.2. Every channel
count is divided by `widthDivisor` (at least one channel). -/
def mobileNetV2 (inChannels : Nat := 3) (spatial : Tensor Nat [2] := [224, 224])
    (classCount : Nat := 1000) (widthDivisor : Nat := 1) (dropout : Option Float := some 0.2) :
    MBConvNet.Config :=
  let width (c : Nat) := max 1 (c / widthDivisor)
  let rows : List (Nat × Nat × Nat × Nat) :=
    [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2),
      (6, 320, 1, 1)]
  { inChannels, spatial, classCount, dropout? := dropout
    stemChannels := width 32, headChannels := width 1280, activation := .hardtanh 0 6
    blocks := rows.flatMap fun (t, c, n, s) =>
      repeated n (width c) s { outChannels := width c, expandRatio := t } }

/-- EfficientNet-B0 (Tan and Le, Table 1): stem 32, the MBConv stages `(t, k, c, n, s)` =
`(1, 3, 16, 1, 1), (6, 3, 24, 2, 2), (6, 5, 40, 2, 2), (6, 3, 80, 3, 2), (6, 5, 112, 3, 1),
(6, 5, 192, 4, 2), (6, 3, 320, 1, 1)` with SiLU and squeeze-and-excitation to a quarter of each
block's input channels, head 1280, dropout 0.2. Channel counts are divided by `widthDivisor`. -/
def efficientNetB0 (inChannels : Nat := 3) (spatial : Tensor Nat [2] := [224, 224])
    (classCount : Nat := 1000) (widthDivisor : Nat := 1) (dropout : Option Float := some 0.2) :
    MBConvNet.Config :=
  let width (c : Nat) := max 1 (c / widthDivisor)
  let rows : List (Nat × Nat × Nat × Nat × Nat) :=
    [(1, 3, 16, 1, 1), (6, 3, 24, 2, 2), (6, 5, 40, 2, 2), (6, 3, 80, 3, 2), (6, 5, 112, 3, 1),
      (6, 5, 192, 4, 2), (6, 3, 320, 1, 1)]
  let (_, blocks) := rows.foldl (fun (channels, blocks) (t, k, c, n, s) =>
      let stage := (List.range n).map fun i =>
        { outChannels := width c, expandRatio := t, kernelSize := k
          stride := if i = 0 then s else 1, activation := .silu
          squeezeChannels := max 1 ((if i = 0 then channels else width c) / 4) :
          InvertedResidual.Config }
      (width c, blocks ++ stage)) (width 32, [])
  { inChannels, spatial, classCount, dropout? := dropout, blocks
    stemChannels := width 32, headChannels := width 1280, activation := .silu }

end MBConvNet.Config

/-- The inverted-residual classifier of `config` on `batchShape ++ inChannels × spatial`: the stem
convolution, batch norm and activation, the blocks, the `1 × 1` head convolution, batch norm and
activation, global average pooling, the optional dropout and the linear classifier. PyTorch
analogue: `torchvision.models.mobilenet_v2` and `efficientnet_b0`. -/
def mbconvNet (config : MBConvNet.Config) (batchShape : Shape := [1]) :
    Builder (Sequential (batchShape ++ Shape.dim config.inChannels (config.spatial.to Shape))
      (batchShape ++ [config.classCount])) := do
  let stemSpatial := config.stem.convOutputSpatial config.spatial
  let stem ← nn.Sequential![
    conv config.spatial config.stem (inChannels := config.inChannels) (batchShape := batchShape),
    batchNorm stemSpatial (channels := config.stemChannels) (batchShape := batchShape),
    nn.activation config.activation ]
  let rec
    /-- The `blocks` on `channels × spatial`, then the head and the classifier. -/
    blocks (channels : Nat) (spatial : Tensor Nat [2]) :
        List InvertedResidual.Config →
          Builder (Sequential (batchShape ++ Shape.dim channels (spatial.to Shape))
            (batchShape ++ [config.classCount]))
      | [] => do
          let features ← nn.Sequential![
            conv spatial ((Shape.Window.unit _).convolution config.headChannels)
              (inChannels := channels) (batchShape := batchShape) (outSpatial := spatial),
            batchNorm spatial (channels := config.headChannels) (batchShape := batchShape),
            nn.activation config.activation,
            globalAvgPool spatial (channels := config.headChannels) (batchShape := batchShape) ]
          let classifier ← linear config.headChannels config.classCount (batchShape := batchShape)
          match config.dropout? with
          | none => pure (features >>> classifier)
          | some p => do
              let dropped ← dropout (shape := batchShape ++ [config.headChannels]) p
              pure (features >>> dropped >>> classifier)
      | block :: rest => do
          let first ← invertedResidual (inChannels := channels) spatial block batchShape
          let tail ← blocks block.outChannels (block.outputSpatial channels spatial) rest
          pure (first >>> tail)
  if config.classCount = 0 || config.headChannels = 0 then
    pure <| nn.Sequential.invalid _ _ "MBConvNet" "MBConvNet: widths must be positive"
  else
    pure (stem >>> (← blocks config.stemChannels stemSpatial config.blocks))

end nn

end TorchLean

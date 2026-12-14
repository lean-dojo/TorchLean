/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Layer -- shake: keep

/-!
# Convolution

The configuration record of convolution and transpose convolution layers of any spatial rank.
`Conv.Config` extends `Shape.Window` with an output width, an optional weight initialization
(by default Xavier uniform with PyTorch's fans of the weight, `Conv.Config.kernelInit`), a group
count and whether the layer has a bias. `nn.conv` computes its output grid with
`Shape.Window.convOutputSpatial` and `nn.convTranspose` with
`Shape.Window.transposedOutputSpatial`. `Conv.Config.validate` checks a convolution with
`validateConvolution`, the layer's check. `Shape.Window.convolution` adds a width to a window, as
`(Shape.Window.unit 2).convolution 8`, a pointwise convolution to eight channels.
-/

@[expose] public section

namespace TorchLean
namespace nn

/-- Configuration of an arbitrary-dimensional convolution or transpose convolution layer. -/
structure Conv.Config (d : Nat) extends Shape.Window d where
  /-- Number of output channels. Must be positive when the layer is validated. -/
  outChannels : Nat
  /-- Initialization scheme for the kernel weights; by default (`none`) Xavier uniform with
  PyTorch's fans of the weight (`Layer.convInit`, `Init.Scheme.xavierOf`). -/
  weightInit? : Option Init.Scheme := none
  /-- PyTorch's `groups`: the channels split into this many groups, each output group reading only
  its input group, and the weight is `(outChannels, inChannels / groups, kernel...)`, or
  `(inChannels, outChannels / groups, kernel...)` for a transpose convolution. It must divide both
  channel counts; `groups = inChannels` is the depthwise convolution. -/
  groups : Nat := 1
  /-- PyTorch's `bias`: whether the layer has a bias of shape `(outChannels)`, which starts at
  zero. Without one the model state is the weight alone. -/
  bias : Bool := true

namespace Conv.Config

/-- The weight shape of the convolution from `inChannels` channels,
`[outChannels, inChannels / groups, kernel...]`, or with `transposed` that of the transpose
convolution, `[inChannels, outChannels / groups, kernel...]`. -/
def weightShape {d : Nat} (config : Conv.Config d) (inChannels : Nat)
    (transposed : Bool := false) : Shape :=
  if transposed then
    Shape.dim inChannels (Shape.dim (config.outChannels / config.groups) (List.ofFn config.kernel))
  else
    Shape.dim config.outChannels (Shape.dim (inChannels / config.groups) (List.ofFn config.kernel))

/-- The kernel initialization of the convolution (or, with `transposed`, the transpose
convolution) from `inChannels` channels: `weightInit?`, or Xavier uniform with PyTorch's fans of
its weight shape (`Layer.convInit`). -/
def kernelInit {d : Nat} (config : Conv.Config d) (inChannels : Nat)
    (transposed : Bool := false) : Init.Scheme :=
  Layer.convInit (config.weightShape inChannels transposed) config.weightInit?

/-- Check the channel counts, the group count, the forward output grid
`config.convOutputSpatial input` and the kernel initialization with `validateConvolution`. -/
def validate {d : Nat} (config : Conv.Config d)
    (inChannels : Nat) (input : Tensor Nat [d])
    (kind : String := "Conv") : Except String Unit :=
  validateConvolution inChannels config.outChannels config.groups input config.toWindow
    (config.convOutputSpatial input) (config.kernelInit inChannels) kind

end Conv.Config

end nn
end TorchLean

namespace TorchLean.Shape.Window

/-- The convolution configuration with this window and `outChannels` output channels. -/
def convolution {d : Nat} (window : Shape.Window d) (outChannels : Nat) :
    nn.Conv.Config d :=
  { toWindow := window, outChannels }

/-- A convolution built from a window keeps that window. -/
@[simp] theorem convolution_toWindow {d : Nat} (window : Shape.Window d) (outChannels : Nat) :
    (window.convolution outChannels).toWindow = window :=
  rfl

/-- A convolution built from a window keeps the requested output width. -/
@[simp] theorem convolution_outChannels {d : Nat} (window : Shape.Window d) (outChannels : Nat) :
    (window.convolution outChannels).outChannels = outChannels :=
  rfl

end TorchLean.Shape.Window

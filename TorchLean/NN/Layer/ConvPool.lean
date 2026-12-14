/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Layer
public import TorchLean.NN.Functional
public import TorchLean.NN.Functional.Upsample

/-!
# Convolution and pooling layers

Convolution, transpose convolution, max pooling, average pooling and nearest-neighbour upsampling
layers for channels-first inputs behind any batch shape and with any number of spatial axes, and
the 2-D pixel shuffle, each with the geometry of a
`Shape.Window` over its spatial axes: kernel extents, strides, padding before and after each axis,
and dilations. The checks of the layers, which the builders run too, are `validateConvolution`,
`validateConvTranspose` and `Shape.Window.validatePool`: they reject a zero channel count, a zero
input, kernel, stride or dilation extent, and a geometry with an empty output grid.
-/

@[expose] public section

namespace TorchLean
namespace nn.Layer

open TorchLean.Tensor

/-- Reject a zero input extent and a zero kernel, stride or dilation entry of `window`, identifying
the layer in the error message. -/
def validateSpatial {d : Nat} (kind : String) (inputSize : Tensor Nat [d])
    (window : Shape.Window d) : Except String Unit := do
  if inputSize.prod = 0 then
    throw s!"{kind}: input spatial dimensions must be positive"
  if !decide (∀ axis : Fin d, window.kernel axis ≠ 0) then
    throw s!"{kind}: kernel size entries must be positive"
  if !decide (∀ axis : Fin d, window.stride axis ≠ 0) then
    throw s!"{kind}: stride entries must be positive"
  if !decide (∀ axis : Fin d, window.dilation axis ≠ 0) then
    throw s!"{kind}: dilation entries must be positive"

/-- Reject a group count that is zero or does not divide both channel counts. -/
def validateGroups (kind : String) (inChannels outChannels groups : Nat) : Except String Unit := do
  if groups = 0 then
    throw s!"{kind}: groups must be positive"
  unless inChannels % groups = 0 && outChannels % groups = 0 do
    throw s!"{kind}: groups {groups} must divide the input channels {inChannels} and the output \
      channels {outChannels}"

end nn.Layer

namespace nn

/--
Checks shared by both convolution directions: both channel counts positive, `groups` positive and
dividing both, every input extent and every kernel, stride and dilation entry of `window` positive,
the grid `output` that the caller computes nonempty, and `initialization` valid.
-/
def validateConvolution {d : Nat}
    (inChannels outChannels groups : Nat) (input : Tensor Nat [d]) (window : Shape.Window d)
    (output : Tensor Nat [d]) (initialization : Init.Scheme) (kind : String) :
    Except String Unit := do
  if inChannels = 0 then
    throw s!"{kind}: input channel count must be positive"
  if outChannels = 0 then
    throw s!"{kind}: output channel count must be positive"
  Layer.validateGroups kind inChannels outChannels groups
  Layer.validateSpatial kind input window
  if output.prod = 0 then
    throw s!"{kind}: geometry produced an empty spatial grid"
  initialization.validate

/-- Check a transpose convolution: `validateConvolution` on its output grid
`window.transposedOutputSpatial input outputPadding`, and every output padding entry below the
stride or the dilation of its axis, as PyTorch requires. -/
def validateConvTranspose {d : Nat}
    (inChannels outChannels groups : Nat) (input : Tensor Nat [d]) (window : Shape.Window d)
    (outputPadding : Fin d → Nat) (initialization : Init.Scheme) : Except String Unit := do
  validateConvolution inChannels outChannels groups input window
    (window.transposedOutputSpatial input outputPadding) initialization "ConvTranspose"
  unless decide (∀ axis : Fin d, outputPadding axis < window.stride axis ∨
      outputPadding axis < window.dilation axis) do
    throw "ConvTranspose: each output padding entry must be smaller than the stride or the \
      dilation of its axis"

end nn

/-- Check a pooling layer: a positive channel count, a nonempty input grid, positive kernel, stride
and dilation entries, and a nonempty output grid under `poolOutputSpatial` in ceil mode when
`ceilMode` holds. -/
def Shape.Window.validatePool {d : Nat} (window : Shape.Window d)
    (channels : Nat) (input : Tensor Nat [d]) (ceilMode : Bool := false)
    (kind : String := "Pooling") : Except String Unit := do
  if channels = 0 then
    throw s!"{kind}: channel count must be positive"
  nn.Layer.validateSpatial kind input window
  if (window.poolOutputSpatial input ceilMode).prod = 0 then
    throw s!"{kind}: geometry produced an empty spatial grid"

namespace nn.Layer

open TorchLean.Tensor

/-- The kernel initialization of a convolution weight of shape `weightShape`: `weightInit?`, or by
default Xavier uniform with PyTorch's fans of that shape (`Init.Scheme.xavierOf`), so the bound
shrinks with the fan in and the fan out as the linear layers' does. -/
def convInit (weightShape : Shape) (weightInit? : Option Init.Scheme) : Init.Scheme :=
  weightInit?.getD (.xavierOf weightShape)

/-- The state and forward of a convolution layer: a weight of shape `weightShape` drawn from
`weightInit` under `weightSeed` and, when `bias`, a bias of shape `[channels]` that starts at zero.
The forward is `run` on the weight, the bias (`none` without one) and the input. -/
def withOptionalBias {σ τ : Shape} (kind : String) (weightShape : Shape) (channels : Nat)
    (weightInit : Init.Scheme) (weightSeed : Nat) (bias : Bool)
    (validateConfig : Except String Unit)
    (run : ∀ {α : Type}, [Storage α] → [Context α] → ∀ {m : Type → Type}, [Monad m] →
      [Ops (m := m) (α := α)] → Ops.Ref (m := m) (α := α) weightShape →
      Option (Ops.Ref (m := m) (α := α) [channels]) → Ops.Ref (m := m) (α := α) σ →
      m (Ops.Ref (m := m) (α := α) τ)) : Layer σ τ :=
  if bias then
    { kind
      stateShapes := [weightShape, [channels]]
      init := .cons (.scheme weightInit weightSeed) (.cons (.scheme .zeros) .nil)
      validateConfig
      forward := fun _ {_} _ _ {_} _ _ weight bias input => run weight (some bias) input }
  else
    { kind
      stateShapes := [weightShape]
      init := .cons (.scheme weightInit weightSeed) .nil
      validateConfig
      forward := fun _ {_} _ _ {_} _ _ weight input => run weight none input }

/--
N-D convolution layer for a channels-first tensor `batchShape ++ (inChannels, spatial...)`, with
the geometry of `window`.

Parameters:
- weight: `(outChannels × inChannels / groups × kernel[0] × ... × kernel[d-1])`,
- bias: `(outChannels)`, when `bias` holds (`withOptionalBias`).

The weight starts from `convInit weightShape weightInit?` under `weightSeed`: `weightInit?`, or
Xavier uniform with fan in `inChannels / groups * kernel` and fan out `outChannels * kernel` for the
kernel volume `kernel`, PyTorch's fans. The bias starts at zero. The output grid
is `window.convOutputSpatial inputSize`: along axis `a` the floor-mode sliding-window length
`(input[a] + padLow[a] + padHigh[a] - dilation[a] * (kernel[a] - 1) - 1) / stride[a] + 1`.
With `groups` the channels split into that many groups, each output group reading only its own
input group; `groups = inChannels` is the depthwise convolution. The convolution reads the axes of
`batchShape` as its batch.

PyTorch analogy: `torch.nn.Conv{d}d(bias=bias)`, with `padding_mode="zeros"`; PyTorch pads both
sides of an axis alike.
-/
def conv (batchShape : Shape) {d : Nat} (inChannels outChannels : Nat) (window : Shape.Window d)
    (inputSize : Tensor Nat [d])
    (weightSeed : Nat := 0)
    (weightInit? : Option Init.Scheme := none)
    (groups : Nat := 1) (bias : Bool := true) :
    Layer
      (batchShape ++ Shape.dim inChannels (inputSize.to Shape))
      (batchShape ++ Shape.dim outChannels ((window.convOutputSpatial inputSize).to Shape)) :=
  let weightShape :=
    Shape.dim outChannels (Shape.dim (inChannels / groups) (List.ofFn window.kernel))
  withOptionalBias
    (s!"Conv(rank={d}, in={inChannels}, out={outChannels}" ++
      (if groups = 1 then "" else s!", groups={groups}") ++ (if bias then ")" else ", bias=false)"))
    weightShape outChannels (convInit weightShape weightInit?) weightSeed bias
    (validateConvolution inChannels outChannels groups inputSize window
      (window.convOutputSpatial inputSize) (convInit weightShape weightInit?) "Conv")
    fun {α} _ _ {m} _ _ weight bias input =>
      -- `validateConfig` implies the geometry is valid, so the zero output is never read.
      if valid : (Shape.ConvDims.channelsFirst (n := 1) (c := inChannels) (o := outChannels)
          (i := inChannels / groups) (spatial := inputSize.to (List Nat))
          (kernel := List.ofFn window.kernel) (by simp)).Valid
          (fun j => window.stride (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => window.dilation (Fin.cast (by simp) j)) groups 1 then
        functional.conv (m := m) (α := α) (leadingShape := batchShape)
          (inC := inChannels) (inSpatial := inputSize)
          window input weight bias groups valid
      else Ops.const (m := m) (α := α) (Tensor.zeros _)

/--
N-D transpose convolution layer for a channels-first tensor
`batchShape ++ (inChannels, spatial...)`, with the geometry of `window` and `outputPadding` more
cells after each spatial axis.

Parameters:
- weight: `(inChannels × outChannels / groups × kernel[0] × ... × kernel[d-1])`,
- bias: `(outChannels)`, when `bias` holds (`withOptionalBias`).

The weight starts from `convInit weightShape weightInit?` under `weightSeed`: `weightInit?`, or
Xavier uniform with PyTorch's fans of the weight, fan in `outChannels / groups * kernel` and fan
out `inChannels * kernel`. The bias starts at zero.
The output grid is `window.transposedOutputSpatial inputSize outputPadding`: along axis `a`,
`(input[a] - 1) * stride[a] - padLow[a] - padHigh[a] + dilation[a] * (kernel[a] - 1)
+ outputPadding[a] + 1`. With `groups` the channels split into that many groups, each output group
reading only its own input group. The check also requires each output padding entry to be smaller
than the stride or the dilation of its axis.

PyTorch analogy: `torch.nn.ConvTranspose{d}d(bias=bias)`; PyTorch pads both sides of an axis
alike.
-/
def convTranspose (batchShape : Shape) {d : Nat} (inChannels outChannels : Nat)
    (window : Shape.Window d) (inputSize : Tensor Nat [d])
    (weightSeed : Nat := 0)
    (weightInit? : Option Init.Scheme := none) (groups : Nat := 1)
    (outputPadding : Fin d → Nat := fun _ => 0) (bias : Bool := true) :
    Layer
      (batchShape ++ Shape.dim inChannels (inputSize.to Shape))
      (batchShape ++ Shape.dim outChannels
        ((window.transposedOutputSpatial inputSize outputPadding).to Shape)) :=
  let weightShape :=
    Shape.dim inChannels (Shape.dim (outChannels / groups) (List.ofFn window.kernel))
  withOptionalBias
    (s!"ConvTranspose(rank={d}, in={inChannels}, out={outChannels}" ++
      (if groups = 1 then "" else s!", groups={groups}") ++ (if bias then ")" else ", bias=false)"))
    weightShape outChannels (convInit weightShape weightInit?) weightSeed bias
    (validateConvTranspose inChannels outChannels groups inputSize window outputPadding
      (convInit weightShape weightInit?))
    fun {α} _ _ {m} _ _ weight bias input =>
      -- `validateConfig` implies that `groups` divides `outChannels`, so the zero output is never
      -- read.
      if hGroups : groups * (outChannels / groups) = outChannels then
        functional.convTranspose (m := m) (α := α) (leadingShape := batchShape)
          (inC := inChannels) (kernelOut := outChannels / groups) (inSpatial := inputSize)
          window input weight bias groups outputPadding hGroups
      else Ops.const (m := m) (α := α) (Tensor.zeros _)

/--
N-D max pooling layer for a channels-first tensor `batchShape ++ (channels, spatial...)`, with the
geometry of `window`.

The output grid is `window.poolOutputSpatial inputSize ceilMode`, in floor mode, or in ceil mode
when `ceilMode` holds, and the maximum of each window skips its padding cells.

PyTorch analogy: `torch.nn.MaxPool{d}d(kernel_size, stride, padding, dilation, ceil_mode)`.
-/
def maxPool (batchShape : Shape) {d : Nat} (channels : Nat) (window : Shape.Window d)
    (inputSize : Tensor Nat [d]) (ceilMode : Bool := false) :
    Layer
      (batchShape ++ Shape.dim channels (inputSize.to Shape))
      (batchShape ++ Shape.dim channels ((window.poolOutputSpatial inputSize ceilMode).to Shape)) :=
  { kind := s!"MaxPool(rank={d})"
    stateShapes := []
    init := .nil
    validateConfig := window.validatePool channels inputSize ceilMode "MaxPool"
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun input =>
          functional.pool (m := m) (α := α) (leadingShape := batchShape)
            (channels := channels) (inSpatial := inputSize) .max window input ceilMode
  }

/--
N-D average pooling layer for a channels-first tensor `batchShape ++ (channels, spatial...)`, with
the geometry of `window`.

The output grid is `window.poolOutputSpatial inputSize ceilMode`, and each average counts the
padding cells of its window when `countIncludePad` holds, as PyTorch's default
`count_include_pad=True` does, and only its input cells otherwise.

PyTorch analogy: `torch.nn.AvgPool{d}d(kernel_size, stride, padding, ceil_mode,
count_include_pad)`, which has no dilation.
-/
def avgPool (batchShape : Shape) {d : Nat} (channels : Nat) (window : Shape.Window d)
    (inputSize : Tensor Nat [d]) (ceilMode : Bool := false) (countIncludePad : Bool := true) :
    Layer
      (batchShape ++ Shape.dim channels (inputSize.to Shape))
      (batchShape ++ Shape.dim channels ((window.poolOutputSpatial inputSize ceilMode).to Shape)) :=
  { kind := s!"AvgPool(rank={d})"
    stateShapes := []
    init := .nil
    validateConfig := window.validatePool channels inputSize ceilMode "AvgPool"
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun input =>
          functional.pool (m := m) (α := α) (leadingShape := batchShape)
            (channels := channels) (inSpatial := inputSize) (.avg countIncludePad) window input
            ceilMode
  }

/--
Nearest-neighbour upsampling layer for a channels-first tensor
`batchShape ++ (channels, spatial...)`, `axes` holding each spatial extent with its integer factor
(`functional.upsampleNearest`). It has no state; the check rejects a zero factor.

PyTorch analogy: `torch.nn.Upsample(scale_factor=factors, mode="nearest")` with integer factors.
-/
def upsampleNearest (batchShape : Shape) (channels : Nat) (axes : List (Nat × Nat)) :
    Layer (batchShape ++ channels :: functional.Upsample.input axes)
      (batchShape ++ channels :: functional.Upsample.output axes) :=
  { kind := s!"UpsampleNearest(factors={axes.map Prod.snd})"
    stateShapes := []
    init := .nil
    validateConfig := do
      if axes.any (·.2 == 0) then throw "UpsampleNearest: factors must be positive"
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun input =>
          functional.upsampleNearest (m := m) (α := α) (leading := batchShape)
            (channels := channels) axes input
  }

/--
Pixel shuffle layer with factor `r` for `batchShape ++ [channels * (r * r), height, width]`
(`functional.pixelShuffle`). It has no state; the check rejects `r = 0`.

PyTorch analogy: `torch.nn.PixelShuffle(r)`.
-/
def pixelShuffle (batchShape : Shape) (channels height width r : Nat) :
    Layer (batchShape ++ [channels * (r * r), height, width])
      (batchShape ++ [channels, height * r, width * r]) :=
  { kind := s!"PixelShuffle({r})"
    stateShapes := []
    init := .nil
    validateConfig := do
      if r = 0 then throw "PixelShuffle: the factor must be positive"
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun input =>
          functional.pixelShuffle (m := m) (α := α) (leading := batchShape) r input
  }

end nn.Layer
end TorchLean

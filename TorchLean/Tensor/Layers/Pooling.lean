/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Layers.Conv

@[expose] public section


namespace TorchLean
open TorchLean.Tensor

/-!
# Spatial Pooling

The general pooling operators are `TorchLean.Tensor.pool`, `poolBackward`, `smoothMaxPool` and
`adaptivePool` (`TorchLean.Tensor.Window`), over any axes of any shape. This module gives the
output grid of a pooling layer with a `Shape.Window` over its spatial axes:
`Shape.Window.poolOutputSpatial` applies `Shape.poolExtent` to every axis, in floor or ceil mode,
which `Shape.pool_spatial` relates to the shape of the pool.

Every axis of the pooled tensor is spatial. The extents are the formula of `torch.nn.MaxPool2d`
(PyTorch 2.8 docs), `⌊(H_in + 2 padding - dilation (kernel - 1) - 1) / stride + 1⌋` in floor mode,
with the padding before and after each axis apart. The bound of half the kernel on the padding is
the one the `torch.nn.AvgPool2d` page asks for.
-/

/-!
### Output shapes
-/

namespace Shape.Window

/-- Output grid of a pooling layer with this window: `Shape.poolExtent` along each axis, in ceil
mode when `ceilMode` holds. An empty input axis or kernel, a zero stride or padding beyond half
the kernel gives an empty output axis, and so does a window longer than the padded axis in floor
mode. Ceil mode keeps such a window when it runs past the padded axis by less than the stride: a
kernel of `3` moved by `2` over an axis of `2` without padding gives one window. -/
def poolOutputSpatial {d : Nat} (window : Shape.Window d) (input : Tensor Nat [d])
    (ceilMode : Bool := false) : Tensor Nat [d] :=
  Tensor.ofFn fun a =>
    Shape.poolExtent (input.getScalar a) (window.kernel a) (window.stride a) (window.padLow a)
      (window.padHigh a) (window.dilation a) ceilMode

/-- Each output extent of a pooling layer is `Shape.poolExtent` of its axis. -/
theorem poolOutputSpatial_apply {d : Nat} (window : Shape.Window d) (input : Tensor Nat [d])
    (ceilMode : Bool) (axis : Shape.Coord [d]) :
    window.poolOutputSpatial input ceilMode axis =
      Shape.poolExtent (input.getScalar axis.1) (window.kernel axis.1) (window.stride axis.1)
        (window.padLow axis.1) (window.padHigh axis.1) (window.dilation axis.1) ceilMode :=
  Tensor.ofFn_apply _ axis

end Shape.Window

end TorchLean

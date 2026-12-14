/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

CUDA FFI: float32 and float64 transposed convolution and pooling through LibTorch.

Build:
  scripts/lake.sh -Kcuda=true build

Notes:
- APIs operate on `LibTorch.Buffer` (opaque float32 or float64 device buffer).
- In the default build, without LibTorch, every call stops the program with a message that says
  how to rebuild with `-K cuda=true`.
- Layout conventions are channels-first and row-major within each tensor:
  - transposed-convolution input:  (samples, inC, spatial...)
  - transposed-convolution kernel: (inC, outC / groups, kernelSpatial...)
  - bias:   (outC)
  - transposed-convolution output: (samples, outC, outSpatial...)
  - pooling input: (inC, spatial...)
  - pooling output: (inC, outSpatial...)
- The "ND" entry points (`torchlean_cuda_convtranspose_fwd`, etc.) take per-axis
  shape/stride/padding as `Array Nat`, with one to three spatial dimensions, matching LibTorch.
-/

module

public import TorchLean.CUDA.LibTorch.Trusted

/-!
# CUDA Conv/Pool FFI

Foreign-function declarations for TorchLean's transposed convolution and pooling over float32 or
float64 buffers, forward and backward, implemented in `csrc/libtorch/conv_pool.cpp`. Inputs and
outputs are channels-first row-major tensors in `LibTorch.Buffer` values (a transposed convolution
takes a batch of samples in one call; pooling takes one sample, its channels), and every result
has the dtype of its input. Spatial extents, kernel extents, strides and padding cross the FFI
boundary as `Array Nat` values of one common length from one to three, with positive kernel extents
and strides. The grouped convolution over a batch is `Buffer.conv` with `Buffer.convBackward`.

A pooling call takes the whole `Shape.Window` of its spatial axes: kernel extents, strides,
`padding` before and `padHigh` after each axis, and dilations, with the `mode` word, bit 0 for ceil
mode and, for an average, bit 1 for a divisor that counts padding cells (PyTorch's
`count_include_pad`). Each output axis has the extent `Shape.poolExtent` gives it: the floor- or
ceil-mode window count, or zero for an empty input axis or for padding above half the kernel.
Windows with both sides of every axis padded alike go to ATen's pools (an average only with unit
dilation); every other window runs one step per kernel offset in row-major order on strided views,
so a window sum adds its cells in `Tensor.poolSum`'s order and a maximum selects its cell as
`Tensor.poolSelect` does.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/--
Transposed convolution forward of a batch of `samples` channels-first inputs, as one native call,
PyTorch's `conv_transpose` with `groups` feature groups, padding before (`padLow`) and after
(`padHigh`) each spatial axis, output padding and dilation.

Shapes/parameters, each array of the same length `1 ≤ d ≤ 3`: `inSpatial` (input spatial dims),
`kernelSpatial` (kernel window, positive), `stride` (positive), `padLow`, `padHigh`,
`outputPadding`, `dilation` (positive). `groups` is positive and divides `inC` and `outC`.

Layout conventions:
- input:  `(samples, inC, spatial...)`
- kernel: `(inC, outC / groups, kernelSpatial...)`
- bias:   `(outC)`
- output: `(samples, outC, outSpatial...)`, where `outSpatial[i]` is
  `Shape.convTransposeOutDim`: `(inSpatial[i] - 1) * stride[i]
  + dilation[i] * (kernelSpatial[i] - 1) + 1 + outputPadding[i] - padLow[i] - padHigh[i]` in
  `Nat`, and `0` when `inSpatial[i] = 0`.
-/
@[never_extract, extern "torchlean_cuda_convtranspose_fwd"]
opaque Buffer.convTranspose
    (input kernel bias : @& Buffer)
    (inSpatial kernelSpatial stride padLow padHigh outputPadding dilation : @& Array Nat)
    (samples inC outC groups : UInt32) : Buffer

/--
Transposed convolution backward of a batch, as one native call: the gradients
`(dKernel, dBias, dInput)` for the output gradient `gradOutput`, with the arrays and layouts of
`convTranspose`. The kernel and bias gradients are summed over the samples by the native reduction.
Only the gradients whose bit is set in `need` (bit 0 for `dKernel`, 1 for `dBias`, 2 for `dInput`,
`LibTorch.Tape.mask`) are computed; another is an empty buffer.
-/
@[never_extract, extern "torchlean_cuda_convtranspose_bwd"]
opaque Buffer.convTransposeBackward
    (input kernel gradOutput : @& Buffer)
    (inSpatial kernelSpatial stride padLow padHigh outputPadding dilation : @& Array Nat)
    (samples inC outC groups : UInt32) (need : UInt32 := 7) : Buffer × Buffer × Buffer

/-- Max-pooling forward, pooling each of the `inC` channels separately. -/
@[never_extract, extern "torchlean_cuda_maxpool_fwd"]
opaque Buffer.maxPool
    (input : @& Buffer)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

/-- Max-pooling backward, returning `dInput`. -/
@[never_extract, extern "torchlean_cuda_maxpool_bwd"]
opaque Buffer.maxPoolBackward
    (input gradOutput : @& Buffer)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

/-- Average-pooling forward, pooling each of the `inC` channels separately. Each window sum is
divided once by its count of cells (`Tensor.poolCount`): those in the padded input when bit 1 of
`mode` is set, those in the input otherwise. -/
@[never_extract, extern "torchlean_cuda_avgpool_fwd"]
opaque Buffer.avgPool
    (input : @& Buffer)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

/-- Average-pooling backward, returning `dInput`. The gradient depends only on `gradOutput` and the
geometry. -/
@[never_extract, extern "torchlean_cuda_avgpool_bwd"]
opaque Buffer.avgPoolBackward
    (gradOutput : @& Buffer)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

/--
Smooth max-pooling forward, pooling each of the `inC` channels separately.

The native implementation requires finite nonzero `beta` and uses a maximum input pivot for
positive `beta` or a minimum input pivot for negative `beta`, matching the two-dimensional path,
and shifts by zero at an infinite pivot, as `TorchLean.Tensor.smoothMaxPoolShift` does.
-/
@[never_extract, extern "torchlean_cuda_smooth_maxpool_fwd"]
opaque Buffer.smoothMaxPool
    (input : @& Buffer) (beta : Float)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

/--
Smooth max-pooling backward, returning `dInput`.

It shares the forward operation's finite nonzero-`beta` contract and sign-aware max/min input
pivot, which it keeps at an infinite pivot, so the weights of that window are NaN.
-/
@[never_extract, extern "torchlean_cuda_smooth_maxpool_bwd"]
opaque Buffer.smoothMaxPoolBackward
    (input gradOutput : @& Buffer) (beta : Float)
    (inSpatial kernel stride padding padHigh dilation : @& Array Nat) (mode : UInt32)
    (inC : UInt32) : Buffer

end LibTorch
end TorchLean

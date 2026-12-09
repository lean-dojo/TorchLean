/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.Tensor.Window

/-!
# A convolution as matrix products of its windows

A grouped convolution of a batch `(N, C, spatial...)` with a packed kernel
`(O, C / groups, kernel...)` reads, for each output position, the input entries under the kernel:
its window. `Buffer.convWindows` copies the windows of every position into a buffer
`(groups, N, positions, cells)`, where `cells = C / groups * kernel cells` is the length of a
kernel row; no arithmetic runs. The convolution is then, for each group, the matrix product of
its windows and its kernel rows transposed, plus the bias, and the three cotangents are:

* the kernel's: the output cotangent, by output feature, times the windows;
* the windows': the output cotangent, by position, times the kernel rows, a sum over the
  group's output features;
* the input's: each window entry's cotangent added to the input entry it copies
  (`Buffer.convWindowsBackward`), the kernel offsets one after another in row-major order onto
  zeros.

`ConvWindows` holds the sizes, and `ConvWindows.forward` and `ConvWindows.inputCotangent` compute a
convolution and its input cotangent from the windows for any implementation of the two products,
given per group. With TorchLean's reproducible product (`Buffer.bmm true`;
`ConvWindows.kernelProduct`, `ConvWindows.cotangentProduct`, `ConvWindows.kernelCotangent`) every
sum over input features, kernel cells, output features, batch elements and positions is a sum of
that kernel (`FloatLib.Numerics.BlockedDot.kernelEntry`), whose finite and infinite entries have
bits that do not depend on the shape of the call (the sign and payload of a NaN entry are not
fixed), and a caller that computes a product in pieces gets the same bits: by output feature, or
continuing a partial sum over the output features with a start value from a multiple of 32 features
on (`FloatLib.Numerics.BlockedDot.kernelEntry_continue`; a cut elsewhere changes the blocks and the
bits). An entry of a group's product in `ConvWindows.forward` is then the entry of
`TorchLean.Tensor.conv` in the schedule `.reproducible FMA.fma`
(`TorchLean.Tensor.conv_reproducible_apply`), which over a commutative semiring is the convolution
in the left fold (`TorchLean.Tensor.conv_reproducible_eq`); that the device computes it is tested,
not proved. `Op.conv`'s CUDA entry records this convolution when `LibTorch.setReproducibleConv`
selects it, and cuDNN's otherwise.

The bias gradient is the output cotangent summed over the batch and the positions by ATen
(`Buffer.broadcastToBackward`), as in cuDNN's route; it is no sum over channels.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- The windows of a grouped convolution's input, with the dimensions and geometry of `Buffer.conv`:
a buffer `(groups, N, positions, C / groups, kernel...)` whose row for a group, a batch element and
an output position holds the group's input features under the kernel there, in the kernel's
row-major order, and zeros at the padding. Every entry is a copy; no arithmetic runs. Without output
positions, batch elements or input features the buffer is empty; the number of output features does
not enter. The windows and the padded input must each have fewer than `2 ^ 32` entries. -/
@[never_extract, extern "torchlean_cuda_buffer_conv_windows"]
opaque Buffer.convWindows (input : @& Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : @& Array Nat)
    (groups : UInt32) : IO Buffer

/-- The input cotangent of `Buffer.convWindows` from the cotangent of the windows: each window
entry's cotangent is added to the input entry it copies, the kernel offsets one after another in
row-major order onto zeros, so an input entry adds its terms in the order of the kernel offsets
that reach it. Cotangents of padding entries are dropped. With an empty cotangent the result is
zeros. A size the native boundary rejects stops the process, as for every pure primitive. -/
@[never_extract, extern "torchlean_cuda_buffer_conv_windows_bwd"]
opaque Buffer.convWindowsBackward (cotangent : @& Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : @& Array Nat)
    (groups : UInt32) : Buffer

/-- The sizes of a grouped convolution read as matrix products: for each of `groups` groups,
`rows = batch * positions` windows of `cells` entries each, and `features` kernel rows of
`cells`. -/
structure ConvWindows where
  /-- Batch elements. -/
  batch : Nat
  /-- Feature groups. -/
  groups : Nat
  /-- Output features of one group. -/
  features : Nat
  /-- Output positions of one batch element. -/
  positions : Nat
  /-- Entries of a window, which is the length of a kernel row: the input features of a group
  times the cells of the kernel. -/
  cells : Nat

namespace ConvWindows

/-- The sizes for a kernel `(O, C / groups, kernel...)` and an output `(N, O, positions...)`. -/
def ofShapes (kernelShape outputShape : Array Nat) (groups : Nat) : ConvWindows :=
  { batch := outputShape[0]?.getD 0
    groups
    features := kernelShape[0]?.getD 0 / groups
    positions := (outputShape.extract 2 outputShape.size).foldl (· * ·) 1
    cells := (kernelShape.extract 1 kernelShape.size).foldl (· * ·) 1 }

/-- Windows of one group. -/
def rows (w : ConvWindows) : Nat := w.batch * w.positions

/-- The shape `(N, O, positions)` of the output, with the positions as one axis. -/
def outputShape (w : ConvWindows) : Array Nat := #[w.batch, w.groups * w.features, w.positions]

end ConvWindows

end LibTorch
end TorchLean

end

/-! The products are computed group by group, on parts of the windows, the kernel and the
cotangents that `part` cuts and `join` puts back in group order. Both keep that order only for a
positive group count that divides the size of every buffer they cut, as the sizes `ofShapes` reads
from a convolution's shapes do, so they are private to the computations below. -/

public section

namespace TorchLean
namespace LibTorch
namespace ConvWindows

/-- Part `group` of a buffer that holds `groups` parts of one size; the buffer itself with one
group. -/
private def part (w : ConvWindows) (x : Buffer) (group : Nat) : Buffer :=
  if w.groups = 1 then x
  else
    let size := x.size.toNat / w.groups
    Buffer.slice x x.size (group * size).toUInt32 size.toUInt32

/-- Neighbours concatenated in pairs, `rounds` times. -/
private def joinPairs : Nat → Array Buffer → Array Buffer
  | 0, parts => parts
  | rounds + 1, parts =>
    if parts.size ≤ 1 then parts
    else joinPairs rounds <| (Array.range ((parts.size + 1) / 2)).filterMap fun i =>
      match parts[2 * i]?, parts[2 * i + 1]? with
      | some a, some b => some (Buffer.concat a b a.size b.size)
      | first, _ => first

/-- The parts of the groups, one after another, as one buffer: neighbours are concatenated in
pairs, so every entry is copied about `log₂ groups` times. -/
private def join (w : ConvWindows) (parts : Nat → Buffer) : Buffer :=
  ((joinPairs w.groups ((Array.range w.groups).map parts))[0]?).getD (parts 0)

/-- The convolution from its windows: `product group P` is the product, `rows` rows of `features`,
of the windows `P` of a group (`rows` rows of `cells`) and that group's kernel rows transposed. The
products are laid out as `(N, O, positions)` and the bias is added to every entry of its feature. -/
def forward (w : ConvWindows) (product : Nat → Buffer → Buffer) (windows bias : Buffer) : Buffer :=
  let grouped := w.join fun group => product group (w.part windows group)
  let byBatch :=
    if w.groups = 1 then grouped
    else Buffer.swapAdjacentAtDepth grouped #[w.groups, w.batch, w.positions, w.features] 0
  let laidOut :=
    Buffer.swapAdjacentAtDepth byBatch #[w.batch, w.groups, w.positions, w.features] 2
  Buffer.add laidOut (Buffer.broadcastTo bias #[w.groups * w.features] w.outputShape #[0, 1, 0])

/-- The output cotangent `(N, O, positions)` by output feature: `(O, N, positions)`, the rows of
the left factor of the kernel's cotangent. -/
def byFeature (w : ConvWindows) (gradient : Buffer) : Buffer :=
  Buffer.swapAdjacentAtDepth gradient w.outputShape 0

/-- The output cotangent `(N, O, positions)` by window: `(groups, N, positions, features)`, the
left factor of the windows' cotangent. -/
def byWindow (w : ConvWindows) (gradient : Buffer) : Buffer :=
  let byBatch :=
    Buffer.swapAdjacentAtDepth gradient #[w.batch, w.groups, w.features, w.positions] 2
  if w.groups = 1 then byBatch
  else Buffer.swapAdjacentAtDepth byBatch #[w.batch, w.groups, w.positions, w.features] 0

/-- The bias gradient: the output cotangent summed over the batch and the positions. -/
def biasCotangent (w : ConvWindows) (gradient : Buffer) : Buffer :=
  Buffer.broadcastToBackward gradient #[w.groups * w.features] w.outputShape #[0, 1, 0]

/-- The input cotangent from the output cotangent: `product group G` is the product, `rows` rows
of `cells`, of the group's part `G` of the output cotangent by window (`rows` rows of
`features`) and that group's kernel rows, a sum over the group's output features; the windows'
cotangents are then added to the input entries (`Buffer.convWindowsBackward`). -/
def inputCotangent (w : ConvWindows) (product : Nat → Buffer → Buffer) (gradient : Buffer)
    (inputShape kernelShape stride padLow padHigh dilation : Array Nat)
    (groups : UInt32) : Buffer :=
  let byWindow := w.byWindow gradient
  Buffer.convWindowsBackward (w.join fun group => product group (w.part byWindow group))
    inputShape kernelShape stride padLow padHigh dilation groups

/-- The product of a group's windows and its rows of the kernel `(O, cells)` transposed, by the
reproducible product (`Buffer.bmm true`): the first argument of `forward` for a kernel on the
device of the windows. -/
def kernelProduct (w : ConvWindows) (kernel : Buffer) (group : Nat) (windows : Buffer) : Buffer :=
  Buffer.bmm true windows (w.part kernel group) 1 w.rows.toUInt32 w.cells.toUInt32
    w.features.toUInt32 (transposeB := 1)

/-- The product of a group's part of the output cotangent by window and its rows of the kernel,
by `Buffer.bmm true`: the first argument of `inputCotangent` for a kernel on the device of the
cotangent. -/
def cotangentProduct (w : ConvWindows) (kernel : Buffer) (group : Nat)
    (gradient : Buffer) : Buffer :=
  Buffer.bmm true gradient (w.part kernel group) 1 w.rows.toUInt32 w.features.toUInt32
    w.cells.toUInt32

/-- The kernel's cotangent `(O, cells)`: for each group, the product of its rows of the output
cotangent by feature (`byFeature`, `features` rows of `rows`) and its windows, by
`Buffer.bmm true`. -/
def kernelCotangent (w : ConvWindows) (byFeature windows : Buffer) : Buffer :=
  w.join fun group =>
    Buffer.bmm true (w.part byFeature group) (w.part windows group) 1 w.features.toUInt32
      w.rows.toUInt32 w.cells.toUInt32

end ConvWindows

end LibTorch
end TorchLean

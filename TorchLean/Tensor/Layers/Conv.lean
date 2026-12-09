/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.Window
public import TorchLean.Tensor.Rep.Traversal

/-!
# Convolution index reads and geometry

The convolution operators are `TorchLean.Tensor.conv`, `convTranspose` and their gradients
`convBackwardInput`, `convBackwardWeight`, `convTransposeBackwardInput` and
`convTransposeBackwardWeight` (`TorchLean.Tensor.Window`), on any layout and any number of spatial
axes. They are what `Op.conv` computes and differentiates. This module gives the runtime index reads
that the CROWN convolution bounds fold over: `foldlIndices`, a fold over the coordinates of an index
box in row-major order, and `dilatedInputIndex?`, the input index that an output index reads at a
kernel offset. `TorchLean.Tensor.Layers.Conv.Window` proves that an entry of the left fold of
`TorchLean.Tensor.convWith` plus the bias in PyTorch's layout (`Conv.forwardWith`) is their fold
over the input channels of a group and the kernel cells, at any geometry
(`Conv.forwardWith_apply`). At a valid geometry that is `Op.conv`'s forward value (`Conv.forward`,
`Conv.forward_apply`).

A convolution, transpose convolution or pooling layer takes its kernel, stride, padding before and
after each axis and dilation as a `Shape.Window` over its spatial axes. Its output grids are
`Shape.Window.convOutputSpatial` and `Shape.Window.transposedOutputSpatial` here and
`Shape.Window.poolOutputSpatial` in `TorchLean.Tensor.Layers.Pooling`.

For each axis `a : Fin d`:

`out[a] = (in[a] + padBefore[a] + padAfter[a] - (dilation[a]*(kernel[a]-1) + 1)) / stride[a] + 1`

(`Shape.windowCount`), and `0` when the stride is zero, the kernel is empty or the
padded input is shorter than the dilated kernel extent. A dilation of `0` gives kernel extent `1`.

`dilatedInputIndex?` reads the cross-correlation of `torch.nn.Conv2d` (PyTorch 2.8 docs), with no
kernel flip: at kernel offset `k` output `o` reads input `o * stride + k * dilation - padBefore`. We
did this by hand from that page, on `d` axes. With `p` on both sides, the extent above is the page's
`⌊(H + 2p - dilation (k - 1) - 1) / stride + 1⌋`. `Shape.Window.transposedOutputSpatial` is the
size from `torch.nn.ConvTranspose2d`, `(H - 1) * stride - 2p + dilation (k - 1) + output_padding +
1` with `p` on both sides, cut at `0` by `Nat` subtraction. `Conv.forward` takes a valid geometry
(`Conv.Valid`), the one torch accepts: positive kernel extents, strides and dilations, and `groups`
dividing `outC` and `inC`.

Implementation notes:

- `foldlIndices` visits the kernel coordinates in row-major order (outer axes first), the order in
  which the CROWN bounds accumulate their directed sums.
- Padding reads go through `getAtOrZero`, and the index map `dilatedInputIndex?` returns `none` in
  the leading (left/top/front) padding, where the input index would be negative and `Nat` cannot
  represent it.
-/

@[expose] public section

namespace TorchLean
open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-! ## Index helpers -/

namespace Conv

/-- Fold over every coordinate of the rectangular index box `dims`, in row-major order.

The kernel rank of a convolution is a variable, so the convolution sum is a fold over a list of
extents. -/
def foldlIndices {β : Type} (dims : List Nat) (init : β) (f : β → List Nat → β) : β :=
  match dims with
  | [] => f init []
  | n :: ns =>
      (List.finRange n).foldl
        (fun acc i => foldlIndices ns acc (fun acc is => f acc (i.val :: is))) init

/-- `foldlIndices` folds over the coordinates of the index box in row-major order, each passed as
its list of indices. -/
theorem foldlIndices_eq_foldl {β : Type} :
    (dims : List Nat) → (init : β) → (f : β → List Nat → β) →
      foldlIndices dims init f =
        (Tensor.coordinates dims).foldl
          (fun acc coordinate => f acc (Shape.Coord.toList dims coordinate)) init
  | [], init, f => by
      rw [Tensor.foldl_coordinates_nil, foldlIndices]
      rfl
  | n :: dims, init, f => by
      rw [foldlIndices, Tensor.foldl_coordinates_cons]
      congr 1
      funext acc index
      rw [foldlIndices_eq_foldl dims]
      rfl

/--
The input index (into the unpadded input) that output index `outIdx` reads at kernel offset `kIdx`
with per-axis `stride`, `dilation` and leading padding `paddingBefore`: `o * s + k * d - p` on each
axis, for output coordinate `o`, kernel coordinate `k`, stride `s`, dilation `d` and padding `p`.
The result is `none` when some axis falls in the leading (left/top/front) padding.

Trailing (right/bottom/back) padding is left to `getAtOrZero`, which reads zero out of bounds.
-/
def dilatedInputIndex?
    (outIdx kIdx stride dilation paddingBefore : List Nat) : Option (List Nat) :=
  match outIdx, kIdx, stride, dilation, paddingBefore with
  | [], [], [], [], [] => some []
  | o :: os, k :: ks, s :: ss, d :: ds, p :: ps =>
      let q := o * s + k * d
      if _h : q < p then
        none
      else
        match dilatedInputIndex? os ks ss ds ps with
        | none => none
        | some rest => some ((q - p) :: rest)
  | _, _, _, _, _ => none

end Conv

/-! ## Window geometry -/

namespace Shape.Window

/-- Output grid of a convolution with this window on the spatial extents `input`:
`Shape.windowCount` along each axis. An axis with an empty kernel, a zero stride or a padded input
shorter than the dilated kernel has extent `0`. -/
def convOutputSpatial {d : Nat} (window : Shape.Window d) (input : Tensor Nat [d]) :
    Tensor Nat [d] :=
  Tensor.ofFn fun a =>
    Shape.windowCount (input.getScalar a) (window.kernel a) (window.stride a) (window.dilation a)
      (window.padLow a) (window.padHigh a)

/-- Each output extent of a convolution is `Shape.windowCount` of its axis. -/
theorem convOutputSpatial_apply {d : Nat} (window : Shape.Window d) (input : Tensor Nat [d])
    (axis : Shape.Coord [d]) :
    window.convOutputSpatial input axis =
      Shape.windowCount (input.getScalar axis.1) (window.kernel axis.1) (window.stride axis.1)
        (window.dilation axis.1) (window.padLow axis.1) (window.padHigh axis.1) :=
  Tensor.ofFn_apply _ axis

/-- Output grid of a transpose convolution with this window and `outputPadding` more cells after
each axis: `Shape.convTransposeOutDim` along each axis. -/
def transposedOutputSpatial {d : Nat} (window : Shape.Window d) (input : Tensor Nat [d])
    (outputPadding : Fin d → Nat := fun _ => 0) : Tensor Nat [d] :=
  Tensor.ofFn fun a =>
    Shape.convTransposeOutDim (input.getScalar a) (window.kernel a) (window.stride a)
      (window.padLow a) (window.padHigh a) (outputPadding a) (window.dilation a)

/-- Each output extent of a transpose convolution is `Shape.convTransposeOutDim` of its axis. -/
theorem transposedOutputSpatial_apply {d : Nat} (window : Shape.Window d)
    (input : Tensor Nat [d]) (outputPadding : Fin d → Nat) (axis : Shape.Coord [d]) :
    window.transposedOutputSpatial input outputPadding axis =
      Shape.convTransposeOutDim (input.getScalar axis.1) (window.kernel axis.1)
        (window.stride axis.1) (window.padLow axis.1) (window.padHigh axis.1)
        (outputPadding axis.1) (window.dilation axis.1) :=
  Tensor.ofFn_apply _ axis

/-- The unit-stride window whose kernel extent is `2 * r + 1` and whose padding is `r` on an axis of
radius `r`. -/
def samePadding {d : Nat} (radius : Fin d → Nat) : Shape.Window d :=
  { kernel := fun a => 2 * radius a + 1, padLow := radius }

/-- A same-padding convolution preserves every input extent, including an empty one. -/
theorem convOutputSpatial_samePadding {d : Nat} (input : Tensor Nat [d]) (radius : Fin d → Nat) :
    (samePadding radius).convOutputSpatial input = input := by
  apply Tensor.ext_vector
  intro i
  simp only [convOutputSpatial, samePadding, Tensor.getScalar_ofFn]
  by_cases hInput : input.getScalar i = 0
  · simp [Shape.windowCount, Shape.dilatedKernelExtent, hInput]
    omega
  · simp [Shape.windowCount, Shape.dilatedKernelExtent]
    grind

/-- A convolution with a unit kernel, unit stride and no padding preserves every input extent. -/
theorem convOutputSpatial_unit {d : Nat} (spatial : Tensor Nat [d]) :
    (unit d).convOutputSpatial spatial = spatial := by
  apply Tensor.ext_vector
  intro i
  simp only [convOutputSpatial, unit, Tensor.getScalar_ofFn]
  by_cases hSpatial : spatial.getScalar i = 0
  · simp [Shape.windowCount, Shape.dilatedKernelExtent, hSpatial]
  · have hPos : 1 ≤ spatial.getScalar i := Nat.one_le_iff_ne_zero.mpr hSpatial
    simp [Shape.windowCount, Shape.dilatedKernelExtent, Nat.not_lt.mpr hPos,
      Nat.sub_add_cancel hPos]

end Shape.Window

/-- The output spatial extents of a convolution given its kernel extents, strides, dilations and
padding before and after each axis as the vectors that `Conv.forward` and the CROWN convolution
bounds take: `Shape.Window.convOutputSpatial` at the window of their entries. Those vectors stay
vectors because the bounds read them back as index lists (`dilatedInputIndex?`). -/
def Conv.outSpatialDilated {d : Nat}
    (inSpatial kernel stride dilation paddingBefore paddingAfter : Tensor Nat [d]) :
    Tensor Nat [d] :=
  Shape.Window.convOutputSpatial
    { kernel := kernel.getScalar, stride := stride.getScalar, padLow := paddingBefore.getScalar,
      padHigh := paddingAfter.getScalar, dilation := dilation.getScalar } inSpatial

/-- Each output extent of a dilated convolution is the dilated sliding-window extent of its axis. -/
theorem Conv.outSpatialDilated_apply {d : Nat}
    (inSpatial kernel stride dilation paddingBefore paddingAfter : Tensor Nat [d])
    (axis : Shape.Coord [d]) :
    outSpatialDilated inSpatial kernel stride dilation paddingBefore paddingAfter axis =
      Shape.windowCount (inSpatial.getScalar axis.1) (kernel.getScalar axis.1)
        (stride.getScalar axis.1) (dilation.getScalar axis.1) (paddingBefore.getScalar axis.1)
        (paddingAfter.getScalar axis.1) :=
  Shape.Window.convOutputSpatial_apply _ inSpatial axis

end TorchLean

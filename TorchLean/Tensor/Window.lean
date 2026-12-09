/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce.Backward
public import FloatLib.Numerics.Reduction.Blocked

/-!
# Convolution and pooling on any axes

`conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid` is XLA's
`ConvGeneralDilated` at any number `r` of spatial axes. The dimension numbers `dims` say which
axes of the input hold the batch, the features and the window, and which axes of the kernel hold
its output and input features and the window. `valid` proves the geometry is one XLA and torch
accept (`Shape.ConvDims.Valid`), which `Shape.ConvDims.check` decides with a message. The output
keeps the layout of the input. Each output entry is one left fold from zero over the kernel's input
features and then its window in row-major order, and each step adds `xv * w _`, where `xv` is the
input entry under the window cell or zero at a padding or input-dilation hole. That is the default
of a last argument `schedule` (`ConvSchedule`); in the schedule `.reproducible fma` an entry is
instead TorchLean's reproducible matrix product of the window and the kernel row with the
multiply-add `fma` (`FloatLib.Numerics.BlockedDot.kernelEntry`), which the CUDA backend computes for
`Session.Config.reproducibleConv`, and over a commutative semiring the two are the same
(`conv_reproducible_eq`). `conv` is `convWith` with the entry of its schedule
(`ConvSchedule.entry`); `convWith` takes any geometry, valid or not, and any reduction of the window
and the kernel row of an output entry, so its results hold without `valid`.

`convTranspose` is PyTorch's transposed convolution with the same dimension numbers, and
`pool op x window ceilMode` is PyTorch's pooling (`ReduceWindow` for sums, maxima and minima, and
the average with or without the padding in the count). `window : Shape.Window s.rank` gives every
axis its kernel, stride, low and high padding and dilation; an axis with the unit window is kept,
so no axis plays the role of a channel. A last argument `order` (`ReduceOrder`, the left fold by
default) is the order in which a sum or an average adds its window (`poolSum`).
`smoothMaxPool` is a log-sum-exp over each window of `pool`, and `adaptivePool` is PyTorch's
adaptive pooling into `outputSize a` bins along each axis `a`, with the same `order`. Both pools
add a window with `windowSum` and select the extremum of a window with `poolSelect`. Both
convolutions have input and kernel gradients, those of `conv` at every geometry of its forward,
and `pool` and `smoothMaxPool` have directional derivatives and input gradients.

We wrote `conv` by hand from the `ConvGeneralDilated` section of XLA's operation semantics
(`https://openxla.org/xla/operation_semantics`), and `convTranspose` and `pool` from the PyTorch
2.8 pages of `torch.nn.ConvTranspose1d`, `torch.nn.MaxPool1d` and `torch.nn.AvgPool1d`. The
adaptive bins are ATen's `start_index` and `end_index` (`aten/src/ATen/native/AdaptivePooling.h`
at v2.8.0). A maximum pool selects the last NaN of a window, or its first extremum when it holds
no NaN, as torch 2.8.0 does, with two differences. We put `-0` below `0`, and torch keeps whichever
comes first: on `[-0, 0]` its `max_pool1d` and `adaptive_max_pool1d` give `-0` at index `0`, and
we give `0` at index `1`. A window of padding only gives `0`, where torch's `max_pool1d` gives
`-inf` (`[5, 7]` with kernel 2, stride 1, padding 1 and dilation 3).
Over two axes torch's adaptive average divides a bin's sum by each bin
extent in turn, where `adaptivePool` divides once by the cell count. A binary32 `6 × 6` input of
zeros with a `5` at a corner, pooled to `2 × 2`, gives `(5 / 3) / 3 = 0.55555552` in torch and
`5 / 9 = 0.5555556` here.

* `Shape.ConvDims` holds the dimension numbers and `ConvDims.channelsFirst` PyTorch's layout.
* `Shape.conv`, `Shape.convTranspose` and `Shape.pool` are the output shapes.
* `conv_apply`, `convTranspose_apply` and the `pool_*_apply` lemmas read an output entry as its
  fold, `conv_reproducible_apply` reads one in the reproducible schedule, and `convWith_apply`
  reads one of `convWith` at any geometry.
* `poolIndices_rel` and `pool_rel` carry a relation between the entries of two tensors that every
  choice of `pool.isWinner` keeps to the entries maximum and minimum pools select.
* `poolFast` and `poolBackwardFast` compute `pool` and `poolBackward` in one pass (`@[csimp]`).
* `convFast`, `convBackwardInputFast` and `convBackwardWeightFast` compute `conv` and its
  gradients with their shapes, axis tables and window indices built once (`@[csimp]`).
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (rank rank_eq_length size_eq_prod)

namespace TorchLean.Shape

/-! ## Coordinates read at positions -/

/-- The index of a coordinate of `List.ofFn g` along axis `k` is below `g k`. -/
theorem Coord.index_lt_ofFn {n : Nat} (g : Fin n → Nat) (c : Coord (List.ofFn g)) (k : Fin n) :
    Coord.index c k.val < g k := by
  have hk : k.val < Shape.rank (List.ofFn g) := by simp [Shape.rank_eq_length]
  simpa [extent] using Coord.index_lt c hk

/-- The coordinate of `s` whose index along the axis `e p` is `f p`. -/
def Coord.ofPositions {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) : s.Coord :=
  Coord.ofFun fun a => Fin.cast (by rw [Equiv.apply_symm_apply]) (f (e.symm a))

/-- The index of `Coord.ofPositions e f` along the axis `e p` is `f p`. -/
@[simp] theorem Coord.index_ofPositions {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) (p : Fin n) :
    Coord.index (Coord.ofPositions e f) (e p).val = (f p).val := by
  have key : ∀ q, q = p → (f q).val = (f p).val := by
    rintro _ rfl
    rfl
  rw [Coord.ofPositions, Coord.index_ofFun]
  simpa using key _ (e.symm_apply_apply p)

/-- The coordinate of `s` whose index along the axis `e p` is `index p`, or `none` when an index
is out of range. -/
def Coord.ofIndices? {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank) (index : Fin n → Nat) :
    Option s.Coord :=
  if h : ∀ p, index p < s.extent (e p) then some (Coord.ofPositions e fun p => ⟨index p, h p⟩)
  else none

/-! ## Dimension numbers -/

/-- Dimension numbers of a convolution of an input of shape `s` with a kernel of shape `t` over
`r` spatial axes, in XLA's convention. Position `0` is the batch axis of the input and the output
feature axis of the kernel, position `1` the feature axis of the input and the input feature axis
of the kernel, and position `i + 2` spatial axis `i` of both. -/
structure ConvDims (s t : Shape) (r : Nat) where
  /-- The axis of the input at each position. -/
  input : Fin (r + 2) ≃ Fin s.rank
  /-- The axis of the kernel at each position. -/
  kernel : Fin (r + 2) ≃ Fin t.rank

/-- PyTorch's layout: the input is `(N, C, spatial...)` and the kernel `(O, I, kernel...)`. -/
def ConvDims.channelsFirst {n c o i : Nat} {spatial kernel : List Nat}
    (h : kernel.length = spatial.length) :
    ConvDims (n :: c :: spatial) (o :: i :: kernel) spatial.length where
  input := finCongr (by simp [Shape.rank_eq_length])
  kernel := finCongr (by simp [Shape.rank_eq_length, h])

/-- The extent of the output of `conv` at a position of its dimension numbers: the input batch
divided into `batchGroups`, the kernel's output features, and the window count along each spatial
axis of the input dilated by `inputDilation`. -/
def convExtent (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  | ⟨1, _⟩ => t.extent (dims.kernel ⟨0, by omega⟩)
  | ⟨i + 2, h⟩ =>
      windowCount
        (dilatedKernelExtent (s.extent (dims.input ⟨i + 2, h⟩)) (inputDilation ⟨i, by omega⟩))
        (t.extent (dims.kernel ⟨i + 2, h⟩)) (stride ⟨i, by omega⟩) (dilation ⟨i, by omega⟩)
        (padLow ⟨i, by omega⟩) (padHigh ⟨i, by omega⟩)

/-- The output shape of `conv`, in the layout of the input. -/
def conv (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) : Shape :=
  List.ofFn fun a =>
    convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups (dims.input.symm a)

/-- The window a convolution folds over: the kernel's input features, then its spatial axes. -/
def convWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r) : Shape :=
  List.ofFn fun p : Fin (r + 1) => t.extent (dims.kernel p.succ)

/-- The index of an output coordinate of `conv` at a position of the dimension numbers is below
the output extent there. -/
theorem index_conv_lt {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (p : Fin (r + 2)) :
    Coord.index o (dims.input p).val <
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups p := by
  have := Coord.index_lt_ofFn _ o (dims.input p)
  rwa [Equiv.symm_apply_apply] at this

/-- The output feature of an output coordinate of `conv`, an index of the kernel's output
feature axis. -/
def ConvDims.outFeature {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    Fin (t.extent (dims.kernel ⟨0, by omega⟩)) :=
  ⟨Coord.index o (dims.input ⟨1, by omega⟩).val, index_conv_lt dims o ⟨1, by omega⟩⟩

/-- The kernel coordinate read at the output feature `f` and the window coordinate `k`. -/
def ConvDims.kernelCoord {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) (k : (t.convWindow dims).Coord) : t.Coord :=
  Coord.ofPositions dims.kernel fun
    | ⟨0, _⟩ => f
    | ⟨q + 1, h⟩ => ⟨Coord.index k q, Coord.index_lt_ofFn _ k ⟨q, by omega⟩⟩

/-- The index along the input axis at position `p` that `conv` reads at the output coordinate
`o` and the window coordinate `k`, before the input-dilation division: the batch group of the
output feature and the batch index, the feature group and the window feature, or the window
position `o * stride + k * dilation` less the low padding. -/
def ConvDims.inputOffset {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ =>
      Coord.index o (dims.input ⟨1, by omega⟩).val /
          (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) *
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) +
      Coord.index o (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ =>
      Coord.index o (dims.input ⟨1, by omega⟩).val /
          (t.extent (dims.kernel ⟨0, by omega⟩) / groups) *
        t.extent (dims.kernel ⟨1, by omega⟩) + Coord.index k 0
  | ⟨i + 2, h⟩ =>
      Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
        Coord.index k (i + 1) * dilation ⟨i, by omega⟩ - padLow ⟨i, by omega⟩

/-- Whether the window cell at position `p` lies on an input entry: past the low padding and on
the input-dilation grid along a spatial axis, always along the batch and feature axes. -/
def ConvDims.isInputAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨i + 2, h⟩ =>
      decide (padLow ⟨i, by omega⟩ ≤
          Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
            Coord.index k (i + 1) * dilation ⟨i, by omega⟩) &&
        decide ((Coord.index o (dims.input ⟨i + 2, h⟩).val * stride ⟨i, by omega⟩ +
            Coord.index k (i + 1) * dilation ⟨i, by omega⟩ - padLow ⟨i, by omega⟩) %
              inputDilation ⟨i, by omega⟩ = 0)

/-- The index along the input axis at position `p` that `conv` reads: the offset, divided by the
input dilation along a spatial axis. -/
def ConvDims.inputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, h⟩ => dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨0, h⟩
  | ⟨1, h⟩ => dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
      ⟨1, h⟩
  | ⟨i + 2, h⟩ =>
      dims.inputOffset stride padLow padHigh inputDilation dilation groups batchGroups o k
        ⟨i + 2, h⟩ / inputDilation ⟨i, by omega⟩

/-- The dimension numbers with the kernel's two feature axes exchanged. A transposed convolution
in PyTorch's layout `(I, O / groups, kernel...)` takes `(ConvDims.channelsFirst h).swapKernel`. -/
def ConvDims.swapKernel {s t : Shape} {r : Nat} (dims : ConvDims s t r) : ConvDims s t r where
  input := dims.input
  kernel := (Equiv.swap ⟨0, by omega⟩ ⟨1, by omega⟩).trans dims.kernel

/-- The extent of a transposed convolution along one spatial axis: `(n - 1) * stride +
dilation * (kernel - 1) + 1 + outputPadding - padLow - padHigh`, and `0` for an empty input or
kernel or a zero stride. -/
def convTransposeOutDim (n kernel stride padLow padHigh outputPadding dilation : Nat) : Nat :=
  if n = 0 || kernel = 0 || stride = 0 then 0
  else (n - 1) * stride + dilation * (kernel - 1) + 1 + outputPadding - padLow - padHigh

/-- The extent of the output of `convTranspose` at a position of its dimension numbers: the batch,
`groups` times the kernel's output features, and `convTransposeOutDim` along each spatial axis. -/
def convTransposeExtent (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => s.extent (dims.input ⟨0, by omega⟩)
  | ⟨1, _⟩ => groups * t.extent (dims.kernel ⟨0, by omega⟩)
  | ⟨i + 2, h⟩ =>
      convTransposeOutDim (s.extent (dims.input ⟨i + 2, h⟩)) (t.extent (dims.kernel ⟨i + 2, h⟩))
        (stride ⟨i, by omega⟩) (padLow ⟨i, by omega⟩) (padHigh ⟨i, by omega⟩)
        (outputPadding ⟨i, by omega⟩) (dilation ⟨i, by omega⟩)

/-- The output shape of `convTranspose`, in the layout of the input. -/
def convTranspose (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) : Shape :=
  List.ofFn fun a =>
    convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups
      (dims.input.symm a)

/-- The window a transposed convolution folds over: the kernel's input features of one group, then
its spatial axes. -/
def convTransposeWindow (s t : Shape) {r : Nat} (dims : ConvDims s t r) (groups : Nat) : Shape :=
  t.extent (dims.kernel ⟨1, by omega⟩) / groups ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The index of an output coordinate of `convTranspose` at a position of the dimension numbers is
below the output extent there. -/
theorem index_convTranspose_lt {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh outputPadding dilation : Fin r → Nat} {groups : Nat}
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (p : Fin (r + 2)) :
    Coord.index o (dims.input p).val <
      convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups p := by
  have := Coord.index_lt_ofFn _ o (dims.input p)
  rwa [Equiv.symm_apply_apply] at this

/-! ## Folded batch axes -/

/-- The shape `s` with its axis `a` replaced in place by the axes of `lead`: a convolution's batch
axis standing for the leading axes `lead`, folded row-major. -/
def expandAxis (s : Shape) (a : Fin s.rank) (lead : Shape) : Shape :=
  s.take a ++ lead ++ s.drop (a + 1)

/-- Replacing an axis by axes with as many entries keeps the number of entries. -/
theorem size_expandAxis {s : Shape} {a : Fin s.rank} {lead : Shape}
    (h : s.extent a = lead.size) : (s.expandAxis a lead).size = s.size := by
  have ha : a.val < s.length := a.isLt.trans_eq s.rank_eq_length
  conv_rhs => rw [← List.take_append_drop a.val s, List.drop_eq_getElem_cons ha]
  simp only [expandAxis, Shape.size_eq_prod, List.prod_append, List.prod_cons]
  rw [← Shape.size_eq_prod lead, ← h, Nat.mul_assoc]
  rfl

/-- A shape given as `s` with an axis replaced by axes with as many entries has as many entries
as `s`. -/
theorem size_eq_of_expandAxis {s x lead : Shape} {a : Fin s.rank} (h : s.extent a = lead.size)
    (hx : x = s.expandAxis a lead) : x.size = s.size := by
  rw [hx]
  exact size_expandAxis h

/-- Replacing an axis by itself gives the shape back. -/
@[simp] theorem expandAxis_extent (s : Shape) (a : Fin s.rank) :
    s.expandAxis a [s.extent a] = s := by
  have ha : a.val < s.length := a.isLt.trans_eq s.rank_eq_length
  conv_rhs => rw [← List.take_append_drop a.val s, List.drop_eq_getElem_cons ha]
  simp [expandAxis, extent]

/-! ## Gradient windows -/

/-- `conv` keeps the rank of its input. -/
@[simp] theorem rank_conv (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).rank = s.rank := by
  simp [conv, Shape.rank_eq_length]

/-- The axes of the output of `conv` at each position: those of the input. -/
def ConvDims.output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    Fin (r + 2) ≃
      Fin (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).rank :=
  dims.input.trans (finCongr (rank_conv s t dims stride padLow padHigh inputDilation dilation
    batchGroups).symm)

/-- The extent of the output of `conv` at a position is `convExtent` there. -/
@[simp] theorem extent_conv_output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (p : Fin (r + 2)) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).extent
        (dims.output stride padLow padHigh inputDilation dilation batchGroups p) =
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups p := by
  simp only [ConvDims.output, conv, extent, List.getElem_ofFn]
  exact congrArg (convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups)
    (dims.input.symm_apply_apply p)

/-- Without batch groups, the batch axis of the output of `conv` has the extent of the input's. -/
theorem extent_conv_batch {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation 1).extent
        (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩) =
      s.extent (dims.input ⟨0, by omega⟩) := by
  rw [extent_conv_output, convExtent, Nat.div_one]

/-- Without batch groups, replacing the batch axis of the output shape of `conv` by one axis of the
input's batch extent gives that shape back. -/
theorem conv_eq_expandAxis_batch {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) :
    s.conv t dims stride padLow padHigh inputDilation dilation 1 =
      (s.conv t dims stride padLow padHigh inputDilation dilation 1).expandAxis
        (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩)
        [s.extent (dims.input ⟨0, by omega⟩)] := by
  rw [← extent_conv_batch dims stride padLow padHigh inputDilation dilation, expandAxis_extent]

/-- Replacing the batch axis of a convolution's output (without batch groups) by axes with as many
entries as the input's batch axis keeps its number of entries. -/
theorem size_conv_expandAxis {s t : Shape} {r : Nat} {dims : ConvDims s t r}
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {lead y : Shape}
    (hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size)
    (hy : y = (s.conv t dims stride padLow padHigh inputDilation dilation 1).expandAxis
      (dims.output stride padLow padHigh inputDilation dilation 1 ⟨0, by omega⟩) lead) :
    (s.conv t dims stride padLow padHigh inputDilation dilation 1).size = y.size :=
  (size_eq_of_expandAxis ((extent_conv_batch dims stride padLow padHigh inputDilation
    dilation).trans hlead) hy).symm

/-- `convTranspose` keeps the rank of its input. -/
@[simp] theorem rank_convTranspose (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).rank = s.rank := by
  simp [convTranspose, Shape.rank_eq_length]

/-- The axes of the output of `convTranspose` at each position: those of the input. -/
def ConvDims.transposeOutput {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    Fin (r + 2) ≃
      Fin (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).rank :=
  dims.input.trans (finCongr (rank_convTranspose s t dims stride padLow padHigh outputPadding
    dilation groups).symm)

/-- The extent of the output of `convTranspose` at a position is `convTransposeExtent` there. -/
@[simp] theorem extent_convTranspose_output {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (p : Fin (r + 2)) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).extent
        (dims.transposeOutput stride padLow padHigh outputPadding dilation groups p) =
      convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups p := by
  simp only [ConvDims.transposeOutput, convTranspose, extent, List.getElem_ofFn]
  exact congrArg (convTransposeExtent s t dims stride padLow padHigh outputPadding dilation groups)
    (dims.input.symm_apply_apply p)

/-- The window of the input gradient of `conv`: the output features of one group, then the
kernel's spatial axes. -/
def convBackwardInputWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) : Shape :=
  t.extent (dims.kernel ⟨0, by omega⟩) / groups ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The window of the weight gradient of `conv`: the output's batch, then its spatial axes. -/
def convBackwardWeightWindow (s t : Shape) {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) : Shape :=
  convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups ⟨0, by omega⟩ ::
    List.ofFn fun i : Fin r =>
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups i.succ.succ

/-- The window of the input gradient of `convTranspose`: the kernel's output features, then its
spatial axes. -/
def convTransposeBackwardInputWindow (t : Shape) {s : Shape} {r : Nat} (dims : ConvDims s t r) :
    Shape :=
  t.extent (dims.kernel ⟨0, by omega⟩) ::
    List.ofFn fun i : Fin r => t.extent (dims.kernel i.succ.succ)

/-- The window of the weight gradient of `convTranspose`: the batch, then the input's spatial
axes. -/
def convTransposeBackwardWeightWindow (s : Shape) {t : Shape} {r : Nat} (dims : ConvDims s t r) :
    Shape :=
  s.extent (dims.input ⟨0, by omega⟩) ::
    List.ofFn fun i : Fin r => s.extent (dims.input i.succ.succ)

/-- Whether the window cell `k` of the input gradient of `conv` lands the input coordinate `c` on
an output position: the output feature `k` reads is in the batch group of the batch index of `c`,
and along every spatial axis `c * inputDilation + padLow - k * dilation`, the position of `c` on
the dilated grid seen from `k`, is a natural number divisible by the nonzero stride, where a zero
input dilation lands only the index zero. -/
def ConvDims.isBackwardInputAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) : Bool :=
  decide ((Coord.index c (dims.input ⟨1, by omega⟩).val / t.extent (dims.kernel ⟨1, by omega⟩) *
          (t.extent (dims.kernel ⟨0, by omega⟩) / groups) + k.1.val) /
        (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) =
      Coord.index c (dims.input ⟨0, by omega⟩).val /
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) ∧
    ∀ j : Fin r, stride j ≠ 0 ∧
      (inputDilation j ≠ 0 ∨ Coord.index c (dims.input j.succ.succ).val = 0) ∧
      Coord.index k (j + 1) * dilation j ≤
        Coord.index c (dims.input j.succ.succ).val * inputDilation j + padLow j ∧
      (Coord.index c (dims.input j.succ.succ).val * inputDilation j + padLow j -
        Coord.index k (j + 1) * dilation j) % stride j = 0)

/-- The cotangent indices that the window cell `k` of the input gradient of `conv` reads for the
input coordinate `c`, by position of `dims.output`: the batch index of `c` within its batch group,
the output feature, and along each spatial axis the output position whose window reaches `c`. -/
def ConvDims.backwardInputOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨0, by omega⟩).val %
      (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        k.1.val
  | ⟨j + 2, h⟩ => (Coord.index c (dims.input ⟨j + 2, h⟩).val * inputDilation ⟨j, by omega⟩ +
      padLow ⟨j, by omega⟩ - Coord.index k (j + 1) * dilation ⟨j, by omega⟩) / stride ⟨j, by omega⟩

/-- The kernel indices that the window cell `k` of the input gradient of `conv` reads for the
input coordinate `c`, by position of `dims.kernel`. -/
def ConvDims.backwardInputKernelIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (c : s.Coord) (k : (t.convBackwardInputWindow dims groups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨1, by omega⟩) * (t.extent (dims.kernel ⟨0, by omega⟩) / groups) +
        k.1.val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val % t.extent (dims.kernel ⟨1, by omega⟩)
  | ⟨j + 2, _⟩ => Coord.index k (j + 1)

/-- Whether the spatial position `o * stride + k * dilation - padLow` that the kernel coordinate
`w` of the weight gradient of `conv` reads at the output position `o` lies on an input entry: past
the low padding and on the input-dilation grid along every spatial axis. -/
def ConvDims.backwardWeightAligned {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) : Bool :=
  decide (∀ j : Fin r,
    padLow j ≤ Coord.index o (j + 1) * stride j + Coord.index w (dims.kernel j.succ.succ).val *
      dilation j ∧
    (Coord.index o (j + 1) * stride j + Coord.index w (dims.kernel j.succ.succ).val * dilation j -
      padLow j) % inputDilation j = 0)

/-- The input indices that the kernel coordinate `w` of the weight gradient of `conv` reads at the
output position `o`, by position of `dims.input`: the batch of the batch group of the output
feature, the input feature of its group, and the spatial positions divided by the input dilation. -/
def ConvDims.backwardWeightInputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val /
      (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) *
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) + o.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val /
      (t.extent (dims.kernel ⟨0, by omega⟩) / groups) * t.extent (dims.kernel ⟨1, by omega⟩) +
        Coord.index w (dims.kernel ⟨1, by omega⟩).val
  | ⟨j + 2, h⟩ => (Coord.index o (j + 1) * stride ⟨j, by omega⟩ +
      Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩) /
        inputDilation ⟨j, by omega⟩

/-- The cotangent indices that the kernel coordinate `w` of the weight gradient of `conv` reads at
the output position `o`, by position of `dims.output`. -/
def ConvDims.backwardWeightOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => o.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨0, by omega⟩).val
  | ⟨j + 2, _⟩ => Coord.index o (j + 1)

/-- Whether no spatial index `c * stride + k * dilation` that the window cell `k` of the input
gradient of `convTranspose` reads for the input coordinate `c` lies in the low padding. -/
def ConvDims.isTransposeBackwardInputAbovePadLow {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (c : s.Coord)
    (k : (t.convTransposeBackwardInputWindow dims).Coord) : Bool :=
  decide (∀ j : Fin r, padLow j ≤ Coord.index c (dims.input j.succ.succ).val * stride j +
    Coord.index k (j + 1) * dilation j)

/-- The kernel indices that the window cell `k` of the input gradient of `convTranspose` reads for
the input coordinate `c`, by position of `dims.kernel`. -/
def ConvDims.transposeBackwardInputKernelIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (c : s.Coord) (k : (t.convTransposeBackwardInputWindow dims).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => k.1.val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      (s.extent (dims.input ⟨1, by omega⟩) / groups) * (t.extent (dims.kernel ⟨1, by omega⟩) /
        groups) + Coord.index c (dims.input ⟨1, by omega⟩).val %
          (s.extent (dims.input ⟨1, by omega⟩) / groups)
  | ⟨j + 2, _⟩ => Coord.index k (j + 1)

/-- The cotangent indices that the window cell `k` of the input gradient of `convTranspose` reads
for the input coordinate `c`, by position of `dims.transposeOutput`. -/
def ConvDims.transposeBackwardInputOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (groups : Nat) (c : s.Coord)
    (k : (t.convTransposeBackwardInputWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Coord.index c (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ => Coord.index c (dims.input ⟨1, by omega⟩).val /
      (s.extent (dims.input ⟨1, by omega⟩) / groups) * t.extent (dims.kernel ⟨0, by omega⟩) +
        k.1.val
  | ⟨j + 2, h⟩ => Coord.index c (dims.input ⟨j + 2, h⟩).val * stride ⟨j, by omega⟩ +
      Coord.index k (j + 1) * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩

/-- Whether no spatial index `c * stride + k * dilation` that the kernel coordinate `w` of the
weight gradient of `convTranspose` reads at the input position `c` lies in the low padding. -/
def ConvDims.isTransposeBackwardWeightAbovePadLow {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (w : t.Coord)
    (c : (s.convTransposeBackwardWeightWindow dims).Coord) : Bool :=
  decide (∀ j : Fin r, padLow j ≤ Coord.index c (j + 1) * stride j +
    Coord.index w (dims.kernel j.succ.succ).val * dilation j)

/-- The input indices that the kernel coordinate `w` of the weight gradient of `convTranspose`
reads at the input position `c`, by position of `dims.input`. -/
def ConvDims.transposeBackwardWeightInputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (groups : Nat) (w : t.Coord) (c : (s.convTransposeBackwardWeightWindow dims).Coord) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => c.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨1, by omega⟩).val /
      (t.extent (dims.kernel ⟨1, by omega⟩) / groups) * (s.extent (dims.input ⟨1, by omega⟩) /
        groups) + Coord.index w (dims.kernel ⟨1, by omega⟩).val %
          (t.extent (dims.kernel ⟨1, by omega⟩) / groups)
  | ⟨j + 2, _⟩ => Coord.index c (j + 1)

/-- The cotangent indices that the kernel coordinate `w` of the weight gradient of `convTranspose`
reads at the input position `c`, by position of `dims.transposeOutput`. -/
def ConvDims.transposeBackwardWeightOutputIndex {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow dilation : Fin r → Nat) (groups : Nat) (w : t.Coord)
    (c : (s.convTransposeBackwardWeightWindow dims).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => c.1.val
  | ⟨1, _⟩ => Coord.index w (dims.kernel ⟨1, by omega⟩).val /
      (t.extent (dims.kernel ⟨1, by omega⟩) / groups) * t.extent (dims.kernel ⟨0, by omega⟩) +
        Coord.index w (dims.kernel ⟨0, by omega⟩).val
  | ⟨j + 2, h⟩ => Coord.index c (j + 1) * stride ⟨j, by omega⟩ +
      Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ - padLow ⟨j, by omega⟩

/-! ## Bias and its gradient -/

/-- A bias of one entry per output feature broadcasts along the feature axis of the output of
`conv`. -/
theorem ConvDims.broadcastDims_conv {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    BroadcastDims [t.extent (dims.kernel ⟨0, by omega⟩)]
      (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)
      (fun _ => dims.output stride padLow padHigh inputDilation dilation batchGroups
        ⟨1, by omega⟩) where
  strictMono i j hij := by
    have hi := i.isLt
    have hj := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at hi hj
    exact absurd hij (by rw [Fin.lt_def]; omega)
  extent_eq i := Or.inr (by
    rw [extent_conv_output]
    match i with
    | ⟨0, _⟩ => rfl)

/-- A bias of one entry per output feature broadcasts along the feature axis of the output of
`convTranspose`. -/
theorem ConvDims.broadcastDims_convTranspose {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    BroadcastDims [groups * t.extent (dims.kernel ⟨0, by omega⟩)]
      (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)
      (fun _ => dims.transposeOutput stride padLow padHigh outputPadding dilation groups
        ⟨1, by omega⟩) where
  strictMono i j hij := by
    have hi := i.isLt
    have hj := j.isLt
    simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at hi hj
    exact absurd hij (by rw [Fin.lt_def]; omega)
  extent_eq i := Or.inr (by
    rw [extent_convTranspose_output]
    match i with
    | ⟨0, _⟩ => rfl)

/-- Summing over every axis but `d` leaves the extent of `d`. -/
theorem reduce_otherAxes_singleton (s : Shape) (d : Fin s.rank) :
    s.reduce (s.otherAxes [d]) false = [s.extent d] := by
  have hother : s.otherAxes (s.otherAxes [d]) = s.sortedAxes [d] :=
    List.filter_congr fun a _ => by simp
  rw [reduce, Bool.cond_false, eraseAxes, hother, sortedAxes_singleton]
  rfl

/-- Summing the output of `conv` over every axis but its feature axis leaves one entry per output
feature, the shape of the bias. -/
theorem reduce_conv_otherAxes {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).reduce
        ((s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).otherAxes
          [dims.output stride padLow padHigh inputDilation dilation batchGroups ⟨1, by omega⟩])
        false =
      [t.extent (dims.kernel ⟨0, by omega⟩)] := by
  rw [reduce_otherAxes_singleton, extent_conv_output]
  rfl

/-- Summing the output of `convTranspose` over every axis but its feature axis leaves one entry per
output feature, the shape of the bias. -/
theorem reduce_convTranspose_otherAxes {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
    (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).reduce
        ((s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).otherAxes
          [dims.transposeOutput stride padLow padHigh outputPadding dilation groups ⟨1, by omega⟩])
        false =
      [groups * t.extent (dims.kernel ⟨0, by omega⟩)] := by
  rw [reduce_otherAxes_singleton, extent_convTranspose_output]
  rfl

/-! ## Pooling windows -/

/-- The number of pooling windows along one axis of extent `n`: PyTorch's floor or ceil formula
for a window of `kernel` cells spaced by `dilation`, moved by `stride`, over the axis padded by
`padLow` and `padHigh`. In ceil mode the count is rounded up and a last window that starts in the
high padding is dropped, as in PyTorch. An empty axis or kernel, a zero stride, or padding beyond
half the kernel gives no window. We compared the count with torch 2.8.0's `max_pool1d` and
`avg_pool1d` at extents `1` to `8`, kernels `1` to `4`, strides `1` to `3`, equal padding `0` to
`2`, both modes and (for the maximum) dilations `1` to `3`. The counts agree at the 832 and 352
cases torch accepts, and at each of the others torch raises and this gives `0`. -/
def poolExtent (n kernel stride padLow padHigh dilation : Nat) (ceilMode : Bool) : Nat :=
  if n = 0 || kernel = 0 || stride = 0 || padLow > kernel / 2 || padHigh > kernel / 2 then 0
  else if ceilMode then
    if n + padLow + padHigh + (stride - 1) < dilatedKernelExtent kernel dilation then 0
    else
      let count :=
        (n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation) / stride + 1
      if (count - 1) * stride ≥ n + padLow then count - 1 else count
  else windowCount n kernel stride dilation padLow padHigh

/-- A sliding window along each axis of a shape of rank `r`: along axis `a`, windows of
`kernel a` cells spaced by `dilation a`, moved by `stride a` over the axis padded by `padLow a` and
`padHigh a`. Every axis has its own entry, so no axis is listed twice and none lacks a value. An
axis that a pool leaves alone has the unit window (`Window.unit`), one cell moved by one without
padding, which keeps it (`poolExtent_one`). The stride and the dilation are one and the padding
zero unless given, and the padding after an axis is the padding before it unless given, as PyTorch's
`padding` pads both sides alike: the window of a convolution, transpose convolution or pooling
layer is `{ kernel := ![3, 3], padLow := ![1, 1] }`. -/
structure Window (r : Nat) where
  /-- The number of cells of a window along each axis. -/
  kernel : Fin r → Nat
  /-- The step between consecutive windows along each axis. -/
  stride : Fin r → Nat := fun _ => 1
  /-- The padding before each axis. -/
  padLow : Fin r → Nat := fun _ => 0
  /-- The padding after each axis. -/
  padHigh : Fin r → Nat := padLow
  /-- The spacing of the cells of a window along each axis. -/
  dilation : Fin r → Nat := fun _ => 1

namespace Window

/-- The window of one cell moved by one, without padding, along every axis. -/
def unit (r : Nat) : Window r :=
  { kernel := fun _ => 1 }

/-- Whether axis `a` has the unit window. -/
def isUnitAt {r : Nat} (window : Window r) (a : Fin r) : Bool :=
  window.kernel a == 1 && window.stride a == 1 && window.padLow a == 0 &&
    window.padHigh a == 0 && window.dilation a == 1

/-- The trailing axes a pool with this window moves along: those after the longest run of outermost
axes with the unit window, or the last axis when every axis has the unit window, whose one-cell
window keeps each entry. A backend that pools trailing axes folds the axes before these into its
channel axis. -/
def pooledAxes {r : Nat} (window : Window r) : List (Fin r) :=
  (List.finRange r).drop (min ((List.finRange r).takeWhile window.isUnitAt).length (r - 1))

/-- `window` behind a new outermost axis of extent `n`, with the unit window. -/
def cons {n : Nat} {s : Shape} (window : Window s.rank) : Window (Shape.rank (n :: s)) :=
  ⟨Fin.cons 1 window.kernel, Fin.cons 1 window.stride, Fin.cons 0 window.padLow,
    Fin.cons 0 window.padHigh, Fin.cons 1 window.dilation⟩

/-- `window` behind the axes of a leading shape `L`, each with the unit window. -/
def leading {S : Shape} : (L : Shape) → Window S.rank → Window (L ++ S).rank
  | .scalar, window => window
  | .dim _ L, window => (leading L window).cons

/-- `window` over `r` axes, `r` being `d`, as the window of a layer over the `d` spatial axes of a
shape whose rank is `r`. -/
def cast {d r : Nat} (window : Window d) (h : r = d) : Window r :=
  ⟨fun a => window.kernel (Fin.cast h a), fun a => window.stride (Fin.cast h a),
    fun a => window.padLow (Fin.cast h a), fun a => window.padHigh (Fin.cast h a),
    fun a => window.dilation (Fin.cast h a)⟩

end Window

/-- The window of a convolution or a transposed convolution with the dimension numbers `dims`, along
its spatial axes: along axis `i`, the kernel's extent at position `i + 2`, with the stride, the
padding before and after and the dilation of that axis. `ConvDims.check` checks it for a
convolution, and `Op.check` for a transposed convolution, as `Op.checkWindow` checks a pooling's. -/
def ConvDims.window {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh dilation : Fin r → Nat) : Window r :=
  ⟨fun i => t.extent (dims.kernel ⟨i.val + 2, by omega⟩), stride, padLow, padHigh, dilation⟩

end TorchLean.Shape

namespace TorchLean.Op

/-- The window of a pooling or of a convolution's spatial axes (`Shape.ConvDims.window`): every
kernel extent, stride and dilation positive. -/
def checkWindow {r : Nat} (label : String) (window : Shape.Window r) :
    Except String Unit := do
  if (List.finRange r).any (window.kernel · = 0) then
    throw s!"autograd: {label} requires kernel_size > 0 on every axis"
  if (List.finRange r).any (window.stride · = 0) then
    throw s!"autograd: {label} requires stride > 0 on every axis"
  if (List.finRange r).any (window.dilation · = 0) then
    throw s!"autograd: {label} requires dilation > 0 on every axis"

end TorchLean.Op

namespace TorchLean.Shape

/-- A convolution geometry that `conv` and its gradients accept, PyTorch's and XLA's conditions:
positive kernel extents, strides, input dilations and dilations along every spatial axis, positive
`groups` dividing the kernel's output features `O` with an input of `groups` times the kernel's
input features, and positive `batchGroups` dividing `O` and the input's batch. Every extent may be
zero otherwise. `ConvDims.check` decides it with a message for the first condition that fails
(`ConvDims.check_eq_ok`). -/
structure ConvDims.Valid {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) : Prop where
  /-- Every spatial kernel extent is positive. -/
  kernel_pos : ∀ j : Fin r, 0 < t.extent (dims.kernel ⟨j.val + 2, by omega⟩)
  /-- Every stride is positive. -/
  stride_pos : ∀ j, 0 < stride j
  /-- Every dilation is positive. -/
  dilation_pos : ∀ j, 0 < dilation j
  /-- Every input dilation is positive. -/
  inputDilation_pos : ∀ j, 0 < inputDilation j
  /-- There is at least one feature group. -/
  groups_pos : 0 < groups
  /-- The feature groups divide the kernel's output features. -/
  groups_dvd : groups ∣ t.extent (dims.kernel ⟨0, by omega⟩)
  /-- The input has `groups` times the kernel's input features. -/
  features : groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩)
  /-- There is at least one batch group. -/
  batchGroups_pos : 0 < batchGroups
  /-- The batch groups divide the kernel's output features. -/
  batchGroups_dvd : batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩)
  /-- The batch groups divide the input's batch. -/
  batchGroups_dvd_batch : batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩)

instance {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    Decidable (dims.Valid stride inputDilation dilation groups batchGroups) :=
  decidable_of_iff ((∀ j : Fin r, 0 < t.extent (dims.kernel ⟨j.val + 2, by omega⟩)) ∧
      (∀ j, 0 < stride j) ∧ (∀ j, 0 < dilation j) ∧ (∀ j, 0 < inputDilation j) ∧ 0 < groups ∧
      groups ∣ t.extent (dims.kernel ⟨0, by omega⟩) ∧
      groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩) ∧
      0 < batchGroups ∧ batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩) ∧
      batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩))
    ⟨fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
        h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2⟩,
      fun v => ⟨v.kernel_pos, v.stride_pos, v.dilation_pos, v.inputDilation_pos, v.groups_pos,
        v.groups_dvd, v.features, v.batchGroups_pos, v.batchGroups_dvd, v.batchGroups_dvd_batch⟩⟩

/-- The check of a convolution geometry, `ConvDims.Valid` with a message for the first condition
that fails: the window of the spatial axes (`Op.checkWindow`), the input dilation, then the feature
groups and the batch groups. `label` names the operator. -/
def ConvDims.check {s t : Shape} {r : Nat} (label : String) (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    Except String Unit := do
  Op.checkWindow label (dims.window stride (fun _ => 0) (fun _ => 0) dilation)
  unless ∀ j, 0 < inputDilation j do
    throw s!"autograd: {label} requires input dilation > 0 on every axis"
  unless 0 < groups do throw s!"{label}: groups must be positive"
  unless groups ∣ t.extent (dims.kernel ⟨0, by omega⟩) do
    throw s!"{label}: groups must divide the kernel's output features"
  unless groups * t.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩) do
    throw s!"{label}: the input's features must be groups times the kernel's input features"
  unless 0 < batchGroups do throw s!"{label}: batch groups must be positive"
  unless batchGroups ∣ t.extent (dims.kernel ⟨0, by omega⟩) do
    throw s!"{label}: batch groups must divide the kernel's output features"
  unless batchGroups ∣ s.extent (dims.input ⟨0, by omega⟩) do
    throw s!"{label}: batch groups must divide the input's batch"

private theorem bind_eq_ok {x : Except String Unit} {f : Unit → Except String Unit} :
    x >>= f = .ok () ↔ x = .ok () ∧ f () = .ok () := by
  rcases x with _ | ⟨⟩
  · exact ⟨nofun, fun h => nomatch h.1⟩
  · exact (and_iff_right rfl).symm

private theorem throw_bind {m : String} {f : Unit → Except String Unit} :
    (throw m : Except String Unit) >>= f = throw m :=
  rfl

private theorem ite_throw_eq_ok {c : Prop} [Decidable c] {m : String} {e : Except String Unit} :
    (if c then throw m else e) = .ok () ↔ ¬c ∧ e = .ok () := by
  by_cases h : c
  · simp only [h, ite_true, not_true, false_and, iff_false]; nofun
  · simp only [h, ite_false, not_false_eq_true, true_and]

private theorem ite_eq_ok_throw {c : Prop} [Decidable c] {m : String} {e : Except String Unit} :
    (if c then e else throw m) = .ok () ↔ c ∧ e = .ok () := by
  by_cases h : c
  · simp only [h, ite_true, true_and]
  · simp only [h, ite_false, false_and, iff_false]; nofun

/-- `ConvDims.check` passes exactly on a valid geometry. -/
theorem ConvDims.check_eq_ok {s t : Shape} {r : Nat} (label : String) (dims : ConvDims s t r)
    (stride inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) :
    dims.check label stride inputDilation dilation groups batchGroups = .ok () ↔
      dims.Valid stride inputDilation dilation groups batchGroups := by
  have hp : (pure () : Except String Unit) = .ok () ↔ True := iff_of_true rfl trivial
  simp only [check, Op.checkWindow, window, throw_bind, bind_eq_ok, ite_throw_eq_ok,
    ite_eq_ok_throw, List.any_eq_true, List.mem_finRange, true_and, not_exists, hp, and_true]
  have pos {n : Nat} (h : ¬decide (n = 0) = true) : 0 < n :=
    Nat.pos_of_ne_zero fun h0 => h (decide_eq_true h0)
  have ne {n : Nat} (h : 0 < n) : ¬decide (n = 0) = true := fun h0 => h.ne' (of_decide_eq_true h0)
  exact ⟨fun ⟨⟨a, b, c⟩, d, e, f, g, h, i, j⟩ =>
      ⟨fun x => pos (a x), fun x => pos (b x), fun x => pos (c x), d, e, f, g, h, i, j⟩,
    fun v => ⟨⟨fun x => ne (v.kernel_pos x), fun x => ne (v.stride_pos x),
      fun x => ne (v.dilation_pos x)⟩, v.inputDilation_pos, v.groups_pos, v.groups_dvd,
      v.features, v.batchGroups_pos, v.batchGroups_dvd, v.batchGroups_dvd_batch⟩⟩

/-- The output shape of `pool`: `poolExtent` along each axis, with the window of that axis. -/
def pool (s : Shape) (window : Window s.rank) (ceilMode : Bool) : Shape :=
  List.ofFn fun a =>
    poolExtent (s.extent a) (window.kernel a) (window.stride a) (window.padLow a)
      (window.padHigh a) (window.dilation a) ceilMode

/-- The cells of a window of `pool`: its kernel extent along each axis. -/
def poolWindow (s : Shape) (window : Window s.rank) : Shape :=
  List.ofFn window.kernel

/-- The position along axis `a` of the padded input of the window cell `k` of the output
coordinate `o`: `o * stride + k * dilation`. -/
def poolPosition {s : Shape} (window : Window s.rank) (ceilMode : Bool)
    (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) (a : Fin s.rank) : Nat :=
  Coord.index o a.val * window.stride a + Coord.index k a.val * window.dilation a

/-- An output position of `poolExtent` comes from a nonempty kernel, and its window starts inside
the padded input. -/
theorem kernel_ne_zero_and_mul_stride_lt_of_lt_poolExtent
    {n kernel stride padLow padHigh dilation out : Nat} {ceilMode : Bool}
    (h : out < poolExtent n kernel stride padLow padHigh dilation ceilMode) :
    kernel ≠ 0 ∧ out * stride < n + padLow + padHigh := by
  have valid : ¬(n = 0 || kernel = 0 || stride = 0 || padLow > kernel / 2 ||
      padHigh > kernel / 2) = true → kernel ≠ 0 ∧ stride ≠ 0 ∧
        1 ≤ dilatedKernelExtent kernel dilation := by
    intro hA
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hA
    refine ⟨hA.1.1.1.2, hA.1.1.2, ?_⟩
    unfold dilatedKernelExtent
    simp only [hA.1.1.1.2, ite_false]
    omega
  unfold poolExtent at h
  split_ifs at h with hA hC hB
  · omega
  · omega
  · obtain ⟨hk, hs, heff⟩ := valid hA
    refine ⟨hk, ?_⟩
    generalize hq : (n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation) /
      stride = q at h
    have h1 : q * stride ≤
        n + padLow + padHigh + (stride - 1) - dilatedKernelExtent kernel dilation :=
      hq ▸ Nat.div_mul_le_self _ _
    dsimp only at h
    simp only [Nat.add_sub_cancel] at h
    split_ifs at h with hD
    · have h2 := Nat.mul_le_mul_right stride (show out + 1 ≤ q by omega)
      rw [Nat.add_mul, one_mul] at h2
      omega
    · have h2 := Nat.mul_le_mul_right stride (show out ≤ q by omega)
      omega
  · obtain ⟨hk, hs, heff⟩ := valid hA
    refine ⟨hk, ?_⟩
    unfold windowCount at h
    dsimp only at h
    split_ifs at h with hB
    · omega
    · have h1 := Nat.div_mul_le_self
        (n + padLow + padHigh - dilatedKernelExtent kernel dilation) stride
      have h2 := Nat.mul_le_mul_right stride (show out ≤
        (n + padLow + padHigh - dilatedKernelExtent kernel dilation) / stride by omega)
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hB
      omega

end TorchLean.Shape

namespace TorchLean.Tensor

variable {α : Type} [Storage α] {s t : Shape}

/-! ## Convolution -/

/-- The input coordinate under the window cell `k` of the output coordinate `o` of `conv`, or
`none` at a padding or input-dilation hole. -/
def convSource {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : Option s.Coord :=
  if h : ∀ p, dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k p =
        true ∧
      dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p <
        s.extent (dims.input p) then
    some (Shape.Coord.ofPositions dims.input fun p =>
      ⟨dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p,
        (h p).2⟩)
  else none

/-- The input entry under the window cell `k` of the output coordinate `o`: the entry at
`convSource`, or zero at a padding or input-dilation hole. -/
def convInput [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) : α :=
  match convSource dims stride padLow padHigh inputDilation dilation groups batchGroups o k with
  | none => 0
  | some c => x c

/-- How an entry of `conv` adds the products of the input entries under its window and the kernel
entries of its output feature, over the cells in row-major order of the kernel's input features
and window. -/
inductive ConvSchedule (α : Type) where
  /-- One product after another, from zero. -/
  | leftFold
  /-- TorchLean's reproducible matrix product with the multiply-add `fma`
  (`FloatLib.Numerics.BlockedDot.kernelEntry`): each block of 32 cells a chain of `fma` from zero,
  and the block sums added left to right from the first. -/
  | reproducible (fma : α → α → α → α)

omit [Storage α] in
/-- The entry that the schedule computes from a window row `a` and a kernel row `b` of `n` cells:
in the left fold the products `a i * b i` added to zero one after another, and in
`.reproducible fma` `kernelEntry fma` on the rows extended by zero past `n`, in blocks of 32 cells.
-/
def ConvSchedule.entry [Add α] [Mul α] [Zero α] :
    ConvSchedule α → (n : Nat) → (Fin n → α) → (Fin n → α) → α
  | .leftFold, n, a, b => (List.finRange n).foldl (fun acc i => acc + a i * b i) 0
  | .reproducible fma, n, a, b =>
      FloatLib.Numerics.BlockedDot.kernelEntry fma (· + ·) 0
        (fun j => if h : j < n then a ⟨j, h⟩ else 0) (fun j => if h : j < n then b ⟨j, h⟩ else 0)
        32 n none

/-- The window of the output coordinate `o` as a row: the input entry under window cell `i`, in
row-major order of the kernel's input features and cells, zero at a padding or input-dilation hole
and past the window. -/
def convInputRow [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    Nat → α :=
  fun i =>
    if h : i < Shape.size (t.convWindow dims) then
      convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
        (Shape.Coord.unlinearize ⟨i, h⟩)
    else 0

/-- The kernel row of the output feature `f`: the kernel entry at window cell `i`, zero past the
window. -/
def convKernelRow [Zero α] (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) : Nat → α :=
  fun i =>
    if h : i < Shape.size (t.convWindow dims) then
      w (dims.kernelCoord f (Shape.Coord.unlinearize ⟨i, h⟩))
    else 0

/-- The convolution of `x` with `w` at any geometry, valid or not, whose entry at the output
coordinate `o` is `entry n a b` for the `n` cells of the window, in row-major order of the kernel's
input features and window: `a i` is the input entry under cell `i` (`convInput`, zero at a padding
or input-dilation hole) and `b i` the kernel entry of the output feature of `o` at cell `i`. `conv`
is `convWith` with the entry of its schedule (`ConvSchedule.entry`) at a valid geometry. Any other
reduction of the two rows is an `entry` too, such as `kernelEntry fma add zero` on the rows
extended by zero, with a block combiner `add` and a seed `zero` of its own. -/
def convWith [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  Tensor.ofCoordFn fun o => entry (Shape.size (t.convWindow dims))
    (fun i => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
      (Shape.Coord.unlinearize i))
    (fun i => w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i)))

/-- An entry of `convWith` is `entry` on the window row and the kernel row of its output
coordinate, at any geometry. -/
@[simp] theorem convWith_apply [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups entry o =
      entry (Shape.size (t.convWindow dims))
        (fun i => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups
          o (Shape.Coord.unlinearize i))
        (fun i => w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i))) :=
  Tensor.get_ofCoordFn _ o

/-- Convolve `x` with the kernel `w` (XLA's `ConvGeneralDilated`): the output entry at `o` adds,
over the kernel's input features and then its window in row-major order, the input entry under
each window cell times the kernel entry, from zero one after another in the left fold, the
default schedule. In the schedule `.reproducible fma` it is `kernelEntry fma` on the window and
the kernel row (`convInputRow`, `convKernelRow`) in blocks of 32 cells. A padding or
input-dilation hole contributes zero times the kernel entry. The output feature `f` reads the
input features of its group `f / (O / groups)` and the batch of its batch group
`f / (O / batchGroups)`. The geometry is valid (`Shape.ConvDims.Valid`): positive kernel extents,
strides, input dilations and dilations, positive `groups` dividing `O` with an input of `groups`
times the kernel's input features, and positive `batchGroups` dividing `O` and the batch. `conv` is
`convWith` with the entry of the schedule (`ConvSchedule.entry`), whose results hold at any
geometry. -/
-- The definition reads no validity proof; the proof makes `conv` apply only at a geometry torch
-- and XLA accept.
@[nolint unusedArguments]
def conv [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (inputDilation dilation : Fin r → Nat := fun _ => 1) (groups batchGroups : Nat := 1)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (schedule : ConvSchedule α := .leftFold) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups schedule.entry

/-- In the left fold, an entry of `conv` adds the products of the input entries under the window
and the kernel entries to zero, in row-major order of the kernel's input features and window. -/
@[simp] theorem conv_apply [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid) o =
      (List.finRange (Shape.size (t.convWindow dims))).foldl
        (fun acc i =>
          acc + convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
              (Shape.Coord.unlinearize i) *
            w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i)))
        0 :=
  convWith_apply ..

/-- In the reproducible schedule, an entry of `conv` is `kernelEntry` on its window and its kernel
row, in blocks of 32 cells. -/
theorem conv_reproducible_apply [Add α] [Mul α] [Zero α] (fma : α → α → α → α) (x : Tensor α s)
    (w : Tensor α t) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
        (.reproducible fma) o =
      FloatLib.Numerics.BlockedDot.kernelEntry fma (· + ·) 0
        (convInputRow x dims stride padLow padHigh inputDilation dilation groups batchGroups o)
        (convKernelRow w dims (dims.outFeature o)) 32 (Shape.size (t.convWindow dims)) none :=
  convWith_apply ..

omit [Storage α] in
/-- Over a commutative semiring, the entry of the schedule `.reproducible` with the multiply-add
`fun a b c => a * b + c` is that of the left fold, at every number of cells and every pair of rows.
-/
theorem ConvSchedule.entry_reproducible_eq [CommSemiring α] :
    (ConvSchedule.reproducible fun a b c => a * b + c : ConvSchedule α).entry =
      ConvSchedule.leftFold.entry := by
  funext n a b
  dsimp only [ConvSchedule.entry]
  rw [FloatLib.Numerics.BlockedDot.kernelEntry_eq_sum _ _ 32 _ (by omega), Option.getD_none,
    zero_add, TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add,
    ← Fin.sum_univ_eq_sum_range (fun j =>
      (if h : j < n then a ⟨j, h⟩ else 0) * (if h : j < n then b ⟨j, h⟩ else 0))]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [i.isLt, ↓reduceDIte, Fin.eta]

/-- **The reproducible schedule is the left fold over a commutative semiring.** With the
multiply-add `fun a b c => a * b + c`, `conv` in the schedule `.reproducible` is `conv`
(`ConvSchedule.entry_reproducible_eq`, which `convWith` carries to every geometry). -/
theorem conv_reproducible_eq [CommSemiring α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
        (.reproducible fun a b c => a * b + c) =
      conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid := by
  simp only [conv, ConvSchedule.entry_reproducible_eq]

/-! ## Transposed convolution -/

/-- The kernel input feature that `convTranspose` reads for the output feature `f < groups * O`
and the window feature `j < I / groups`: `j` within the group `f / O`, below `I`. -/
theorem convTranspose_kernelIn_lt {groups O I f j : Nat} (hf : f < groups * O)
    (hj : j < I / groups) : f / O * (I / groups) + j < I := by
  have hO := Nat.pos_of_lt_mul_left hf
  have hg : f / O < groups := (Nat.div_lt_iff_lt_mul hO).mpr hf
  have hle : (f / O + 1) * (I / groups) ≤ groups * (I / groups) := Nat.mul_le_mul_right _ hg
  have hdiv : groups * (I / groups) ≤ I := Nat.mul_div_le I groups
  rw [Nat.succ_mul] at hle
  omega

/-- The kernel coordinate that `convTranspose` reads at the output coordinate `o` and the window
coordinate `k`: the output feature within its group, the input feature of the group, and the
window cell. -/
def convTransposeKernel {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    {stride padLow padHigh outputPadding dilation : Fin r → Nat} {groups : Nat}
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : t.Coord :=
  have hf : Shape.Coord.index o (dims.input ⟨1, by omega⟩).val <
      groups * t.extent (dims.kernel ⟨0, by omega⟩) := Shape.index_convTranspose_lt dims o _
  Shape.Coord.ofPositions dims.kernel fun
    | ⟨0, _⟩ => ⟨Shape.Coord.index o (dims.input ⟨1, by omega⟩).val %
        t.extent (dims.kernel ⟨0, by omega⟩),
        Nat.mod_lt _ (Nat.pos_of_lt_mul_left hf)⟩
    | ⟨1, _⟩ => ⟨Shape.Coord.index o (dims.input ⟨1, by omega⟩).val /
          t.extent (dims.kernel ⟨0, by omega⟩) * (t.extent (dims.kernel ⟨1, by omega⟩) / groups) +
        k.1.val, convTranspose_kernelIn_lt hf k.1.isLt⟩
    | ⟨q + 2, _⟩ => ⟨Shape.Coord.index k (q + 1),
        Shape.Coord.index_lt_ofFn (fun i : Fin r => t.extent (dims.kernel i.succ.succ)) k.2
          ⟨q, by omega⟩⟩

/-- The index along the input axis at position `p` that `convTranspose` reads, before the stride
division along a spatial axis: the batch, the input feature `g * (C / groups) + j` of the group
`g` of the output feature, or `o + padLow - k * dilation`. -/
def convTransposeOffset {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => Shape.Coord.index o (dims.input ⟨0, by omega⟩).val
  | ⟨1, _⟩ => Shape.Coord.index o (dims.input ⟨1, by omega⟩).val /
      t.extent (dims.kernel ⟨0, by omega⟩) * (s.extent (dims.input ⟨1, by omega⟩) / groups) +
        k.1.val
  | ⟨i + 2, h⟩ => Shape.Coord.index o (dims.input ⟨i + 2, h⟩).val + padLow ⟨i, by omega⟩ -
      Shape.Coord.index k (i + 1) * dilation ⟨i, by omega⟩

/-- Whether the window cell at position `p` of a transposed convolution lands on an input entry:
always along the batch and feature axes, and along a spatial axis when `k * dilation ≤ o + padLow`
and the stride divides the difference. -/
def isConvTransposeAligned {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨i + 2, h⟩ =>
      decide (Shape.Coord.index k (i + 1) * dilation ⟨i, by omega⟩ ≤
          Shape.Coord.index o (dims.input ⟨i + 2, h⟩).val + padLow ⟨i, by omega⟩) &&
        decide (convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
          ⟨i + 2, h⟩ % stride ⟨i, by omega⟩ = 0)

/-- The index along the input axis at position `p` that `convTranspose` reads. -/
def convTransposeIndex {s t : Shape} {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Fin (r + 2) → Nat
  | ⟨0, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨0, h⟩
  | ⟨1, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨1, h⟩
  | ⟨i + 2, h⟩ => convTransposeOffset dims stride padLow padHigh outputPadding dilation groups o k
      ⟨i + 2, h⟩ / stride ⟨i, by omega⟩

/-- The input coordinate that lands on the output coordinate `o` of a transposed convolution
through the window cell `k`, or `none` where no input entry lands. -/
def convTransposeSource {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : Option s.Coord :=
  if h : ∀ p, isConvTransposeAligned dims stride padLow padHigh outputPadding
      dilation groups o k p =
        true ∧
      convTransposeIndex dims stride padLow padHigh outputPadding dilation groups o k p <
        s.extent (dims.input p) then
    some (Shape.Coord.ofPositions dims.input fun p =>
      ⟨convTransposeIndex dims stride padLow padHigh outputPadding dilation groups o k p, (h p).2⟩)
  else none

/-- The input entry that the window cell `k` of the output coordinate `o` of a transposed
convolution reads: the entry at `convTransposeSource`, or zero where no input entry lands. -/
def convTransposeInput [Zero α] (x : Tensor α s) {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) : α :=
  match convTransposeSource dims stride padLow padHigh outputPadding dilation groups o k with
  | none => 0
  | some c => x c

/-- The transposed convolution of `x` with the kernel `w`, PyTorch's `conv_transpose` with
asymmetric padding: the output entry at `o` adds, from zero, over the input features of the
group of its output feature and then the kernel window in row-major order, the input entry that
lands on `o` through each window cell times the kernel entry. Where no input entry lands, the term
is zero times the kernel entry. The kernel's output feature axis holds `O / groups` features.
`Op.check` accepts an `Op.convTranspose` only at positive `groups` dividing the input's feature
extent, which must also be the kernel's input-feature extent. -/
def convTranspose [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (outputPadding : Fin r → Nat := fun _ => 0) (dilation : Fin r → Nat := fun _ => 1)
    (groups : Nat := 1) :
    Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups) :=
  Tensor.ofCoordFn fun o =>
    (List.finRange (Shape.size (s.convTransposeWindow t dims groups))).foldl
      (fun acc i =>
        acc + convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
            (Shape.Coord.unlinearize i) *
          w (convTransposeKernel dims o (Shape.Coord.unlinearize i)))
      0

/-- An entry of `convTranspose` adds the products of the input entries landing on it and the
kernel entries to zero, in row-major order of the group's input features and the window. -/
@[simp] theorem convTranspose_apply [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t)
    {r : Nat} (dims : Shape.ConvDims s t r)
    (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord) :
    convTranspose x w dims stride padLow padHigh outputPadding dilation groups o =
      (List.finRange (Shape.size (s.convTransposeWindow t dims groups))).foldl
        (fun acc i =>
          acc + convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o
              (Shape.Coord.unlinearize i) *
            w (convTransposeKernel dims o (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ o

/-! ## Convolution gradients -/

/-- The entry of `x` whose index along the axis `e p` is `index p` for every position `p`: the
entry at `Shape.Coord.ofIndices? e index`, or zero when an index is out of range. -/
def getPositionsOrZero [Zero α] (x : Tensor α s) {n : Nat} (e : Fin n ≃ Fin s.rank)
    (index : Fin n → Nat) :
    α :=
  match Shape.Coord.ofIndices? e index with
  | none => 0
  | some c => x c

/-- The gradient of `conv` with respect to its input, for the cotangent `dy`, at every geometry of
the forward. The entry at `c` folds from zero over the output features of the group of its feature
and then the kernel window in row-major order. Where the window cell `k` lands `c` on an output
position (`Shape.ConvDims.isBackwardInputAligned`), it adds the entry of `dy` there, or zero past
the output, times the kernel entry. Elsewhere it adds zero. -/
-- The definition reads no validity proof; the proof makes it apply only at a geometry `conv`
-- accepts.
@[nolint unusedArguments]
def convBackwardInput [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (t.convBackwardInputWindow dims groups))).foldl
      (fun acc i =>
        if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
            (Shape.Coord.unlinearize i) then
          acc + getPositionsOrZero dy
              (dims.output stride padLow padHigh inputDilation dilation batchGroups)
              (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups
                c (Shape.Coord.unlinearize i)) *
            getPositionsOrZero w dims.kernel
              (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i))
        else acc + 0)
      0

/-- The gradient of `conv` with respect to its kernel, for the cotangent `dy`, at every geometry of
the forward. The entry at the kernel coordinate `(f, j, k)` adds to zero, over the output's batch
and then its spatial positions `o` in row-major order, the input entry under the window cell `k`
of `o` (zero at a padding or input-dilation hole) times the entry of `dy` at `o` and the output
feature `f`. -/
-- The definition reads no validity proof; the proof makes it apply only at a geometry `conv`
-- accepts.
@[nolint unusedArguments]
def convBackwardWeight [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α t :=
  Tensor.ofCoordFn fun w =>
    (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
        inputDilation dilation batchGroups))).foldl
      (fun acc i =>
        acc +
          (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups w
              (Shape.Coord.unlinearize i) then
            getPositionsOrZero x dims.input
              (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
                batchGroups w (Shape.Coord.unlinearize i))
          else 0) *
            getPositionsOrZero dy
              (dims.output stride padLow padHigh inputDilation dilation batchGroups)
              (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
                batchGroups w (Shape.Coord.unlinearize i)))
      0

/-- The gradient of `convTranspose` with respect to its input, for the cotangent `dy`. The entry
at `c` folds from zero over the kernel's output features and then its window in row-major order.
Where the window cell `k` of `c` is not in the low padding it adds the kernel entry times the entry
of `dy` at `c * stride + k * dilation - padLow` (zero past the output). Elsewhere it skips. -/
def convTransposeBackwardInput [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)) :
    Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (t.convTransposeBackwardInputWindow dims))).foldl
      (fun acc i =>
        let k : (t.convTransposeBackwardInputWindow dims).Coord := Shape.Coord.unlinearize i
        let feature := Shape.Coord.index c (dims.input ⟨1, by omega⟩).val
        let size := s.extent (dims.input ⟨1, by omega⟩) / groups
        if ∀ j : Fin r, padLow j ≤ Shape.Coord.index c (dims.input j.succ.succ).val * stride j +
            Shape.Coord.index k (j + 1) * dilation j then
          acc + getPositionsOrZero w dims.kernel
              (fun
                | ⟨0, _⟩ => k.1.val
                | ⟨1, _⟩ => feature / size * (t.extent (dims.kernel ⟨1, by omega⟩) / groups) +
                    feature % size
                | ⟨j + 2, _⟩ => Shape.Coord.index k (j + 1)) *
            getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
              (fun
                | ⟨0, _⟩ => Shape.Coord.index c (dims.input ⟨0, by omega⟩).val
                | ⟨1, _⟩ => feature / size * t.extent (dims.kernel ⟨0, by omega⟩) + k.1.val
                | ⟨j + 2, h⟩ => Shape.Coord.index c (dims.input ⟨j + 2, h⟩).val *
                    stride ⟨j, by omega⟩ + Shape.Coord.index k (j + 1) * dilation ⟨j, by omega⟩ -
                      padLow ⟨j, by omega⟩)
        else acc)
      0

/-- The gradient of `convTranspose` with respect to its kernel, for the cotangent `dy`. The entry at
the kernel coordinate `(f, j, k)` folds from zero over the batch and then the input positions `c`
in row-major order. Where the window cell `k` of `c` is not in the low padding it adds the input
entry at `c` times the entry of `dy` at `c * stride + k * dilation - padLow` (zero past the output).
Elsewhere it skips. -/
def convTransposeBackwardWeight [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups)) :
    Tensor α t :=
  Tensor.ofCoordFn fun w =>
    (List.finRange (Shape.size (s.convTransposeBackwardWeightWindow dims))).foldl
      (fun acc i =>
        let c : (s.convTransposeBackwardWeightWindow dims).Coord := Shape.Coord.unlinearize i
        let inner := Shape.Coord.index w (dims.kernel ⟨1, by omega⟩).val
        let size := t.extent (dims.kernel ⟨1, by omega⟩) / groups
        if ∀ j : Fin r, padLow j ≤ Shape.Coord.index c (j + 1) * stride j +
            Shape.Coord.index w (dims.kernel j.succ.succ).val * dilation j then
          acc + getPositionsOrZero x dims.input
              (fun
                | ⟨0, _⟩ => c.1.val
                | ⟨1, _⟩ => inner / size * (s.extent (dims.input ⟨1, by omega⟩) / groups) +
                    inner % size
                | ⟨j + 2, _⟩ => Shape.Coord.index c (j + 1)) *
            getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
              (fun
                | ⟨0, _⟩ => c.1.val
                | ⟨1, _⟩ => inner / size * t.extent (dims.kernel ⟨0, by omega⟩) +
                    Shape.Coord.index w (dims.kernel ⟨0, by omega⟩).val
                | ⟨j + 2, h⟩ => Shape.Coord.index c (j + 1) * stride ⟨j, by omega⟩ +
                    Shape.Coord.index w (dims.kernel ⟨j + 2, h⟩).val * dilation ⟨j, by omega⟩ -
                      padLow ⟨j, by omega⟩)
        else acc)
      0

/-! ## Pooling -/

/-- The reduction of `pool`. `.avg countIncludePad` divides the sum by the number of window cells
in the padded input, or with `countIncludePad := false` in the input itself. -/
inductive PoolOp
  /-- Sum, padding adding zero. -/
  | sum
  /-- Maximum, skipping padding. -/
  | max
  /-- Minimum, skipping padding. -/
  | min
  /-- Average, PyTorch's `count_include_pad`. -/
  | avg (countIncludePad : Bool)
  deriving DecidableEq, Repr

section Pool

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- The input coordinate under the window cell `k` of the output coordinate `o`, or `none` in the
padding. -/
def poolSource (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) :
    Option s.Coord :=
  if h : ∀ a, window.padLow a ≤ Shape.poolPosition window ceilMode o k a ∧
      Shape.poolPosition window ceilMode o k a - window.padLow a < s.extent a then
    some (Shape.Coord.ofFun fun a =>
      ⟨Shape.poolPosition window ceilMode o k a - window.padLow a, (h a).2⟩)
  else none

/-- The input entry under the window cell `k` of the output coordinate `o`, or zero in the
padding. -/
def poolInput (x : Tensor α s) (o : (s.pool window ceilMode).Coord)
    (k : (s.poolWindow window).Coord) : α :=
  match poolSource o k with
  | none => 0
  | some c => x c

/-- The sum of the entries `read i` of the `n` cells of a window from zero, in the order `order`:
in cell order in the left fold, the default, and with `order.fold` in another order. Fixed and
adaptive pools add their windows with it. -/
def windowSum {n : Nat} (read : Fin n → α) (order : ReduceOrder := .leftFold) : α :=
  match order with
  | .leftFold => (List.finRange n).foldl (fun acc i => acc + read i) 0
  | order => order.fold _ (· + ·) 0 read

/-- The sum over the window of the output coordinate `o` from zero, with padding adding zero, in
the order `order`, over the cells in row-major order in the left fold, the default. -/
def poolSum (x : Tensor α s) (o : (s.pool window ceilMode).Coord)
    (order : ReduceOrder := .leftFold) : α :=
  windowSum (fun i => poolInput x o (Shape.Coord.unlinearize i)) order

/-- The number of cells of the window of `o` that an average divides by: those in the padded input
when `countIncludePad`, those in the input otherwise. -/
def poolCount (countIncludePad : Bool) (o : (s.pool window ceilMode).Coord) : Nat :=
  (List.finRange (Shape.size (s.poolWindow window))).countP fun i =>
    if countIncludePad then
      decide (∀ a, Shape.poolPosition window ceilMode o (Shape.Coord.unlinearize i) a <
          s.extent a + window.padLow a + window.padHigh a)
    else (poolSource o (Shape.Coord.unlinearize i)).isSome

/-- The first cell of every window of a pool lies in the padded input, so `poolCount true` is
positive. -/
theorem poolCount_true_pos (o : (s.pool window ceilMode).Coord) : 0 < poolCount true o := by
  have hout : ∀ a : Fin s.rank, window.kernel a ≠ 0 ∧ Shape.Coord.index o a.val * window.stride a <
      s.extent a + window.padLow a + window.padHigh a :=
    fun a => Shape.kernel_ne_zero_and_mul_stride_lt_of_lt_poolExtent
      (Shape.Coord.index_lt_ofFn _ o a)
  have hpos : ∀ a, 0 < (s.poolWindow window).extent a := by
    intro a
    have ha : a.val < s.rank := by simpa [Shape.poolWindow, Shape.rank_eq_length] using a.isLt
    simpa [Shape.poolWindow, Shape.extent, Nat.pos_iff_ne_zero] using (hout ⟨a.val, ha⟩).1
  let first : (s.poolWindow window).Coord := Shape.Coord.ofFun fun a => ⟨0, hpos a⟩
  unfold poolCount
  simp only [ite_true]
  rw [List.countP_pos_iff]
  refine ⟨Shape.Coord.linearize first, List.mem_finRange _, ?_⟩
  rw [Shape.Coord.unlinearize_linearize, decide_eq_true_eq]
  intro a
  have hidx : Shape.Coord.index first a.val = 0 := by
    simp [first, Shape.Coord.index_ofFun]
  rw [Shape.poolPosition, hidx, zero_mul, add_zero]
  exact (hout a).2

/-- Whether `v` replaces `b` as the selected entry: when it is larger for a maximum or smaller for
a minimum, and always when it is a NaN (an entry not equal to itself). As in the IEEE 754-2019
`maximum` and `minimum`, `-0` is below `0`, with the signs read through `Algebraic.copysign 1`. -/
def pool.isWinner (largest : Bool) (v b : α) : Bool :=
  if largest then Context.isGreater v b || (!(Context.isGreater b v) &&
    (!(v == v) || (b == b && Context.isGreater (Algebraic.copysign 1 v) (Algebraic.copysign 1 b))))
  else Context.isGreater b v || (!(Context.isGreater v b) &&
    (!(v == v) || (b == b && Context.isGreater (Algebraic.copysign 1 b) (Algebraic.copysign 1 v))))

/-- The input coordinate a maximum (`largest`) or minimum selects in a window of `n` cells, where
`source i` is the input coordinate under cell `i`, or `none` in the padding: the first extremum
in cell order, skipping padding, with `-0` below `0` (`pool.isWinner`), where a NaN wins over
numbers and a later NaN replaces it. A window that holds no input entry selects nothing. Fixed and
adaptive pools select with it. -/
def poolSelect (largest : Bool) (x : Tensor α s) {n : Nat} (source : Fin n → Option s.Coord) :
    Option s.Coord :=
  (List.finRange n).foldl
    (fun best i =>
      match source i, best with
      | none, _ => best
      | some c, none => some c
      | some c, some b => if pool.isWinner largest (x c) (x b) then some c else best)
    none

/-- The input coordinate a maximum (`largest`) or minimum pool selects in each window by
`poolSelect`, in row-major window order. -/
def poolIndices (largest : Bool) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor (Option s.Coord) (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o => poolSelect largest x fun i => poolSource o (Shape.Coord.unlinearize i)

/-- Pool `x` with `window`, along each axis windows of `kernel` cells spaced by `dilation`, moved by
`stride` over the input padded by `padLow` and `padHigh`, in PyTorch's floor or ceil mode. An axis
with the unit window is kept (`Shape.Window.unit`). A sum
adds the window to zero with `poolSum` in the order `order`, in row-major order in the left fold,
the default, with padding adding zero, and an average divides that sum once by the count
`poolCount` (`Algebraic.divNat`). A maximum or minimum reads the entry `poolIndices` selects, or
gives zero for a window of padding only, in every order. -/
def pool (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) (order : ReduceOrder := .leftFold) :
    Tensor α (s.pool window ceilMode) :=
  match op with
  | .sum => Tensor.ofCoordFn fun o => poolSum x o order
  | .avg countIncludePad => Tensor.ofCoordFn fun o =>
      Algebraic.divNat (poolSum x o order) (poolCount countIncludePad o)
  | .max => Tensor.ofCoordFn fun o =>
      match poolIndices true x window ceilMode o with
      | none => 0
      | some c => x c
  | .min => Tensor.ofCoordFn fun o =>
      match poolIndices false x window ceilMode o with
      | none => 0
      | some c => x c

variable (x : Tensor α s) (window ceilMode)

/-- In the left fold, an entry of a sum pool adds its window to zero in row-major order. -/
@[simp] theorem pool_sum_apply
    (o : (s.pool window ceilMode).Coord) : (pool .sum x window ceilMode) o =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + poolInput x o (Shape.Coord.unlinearize i)) 0 :=
  Tensor.get_ofCoordFn _ o

/-- In the left fold, an entry of an average pool divides the sum of its window once by the count
of its cells. -/
@[simp] theorem pool_avg_apply (countIncludePad : Bool)
    (o : (s.pool window ceilMode).Coord) : (pool (.avg countIncludePad) x window ceilMode) o =
      Algebraic.divNat ((List.finRange (Shape.size (s.poolWindow window))).foldl
          (fun acc i => acc + poolInput x o (Shape.Coord.unlinearize i)) 0)
        (poolCount countIncludePad o) :=
  Tensor.get_ofCoordFn _ o

/-- An entry of a maximum pool reads the input at the coordinate `poolIndices` selects, in every
order. -/
@[simp] theorem pool_max_apply
    (o : (s.pool window ceilMode).Coord) (order : ReduceOrder := .leftFold) :
    pool .max x window ceilMode order o =
      match poolIndices true x window ceilMode o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- An entry of a minimum pool reads the input at the coordinate `poolIndices` selects, in every
order. -/
@[simp] theorem pool_min_apply
    (o : (s.pool window ceilMode).Coord) (order : ReduceOrder := .leftFold) :
    pool .min x window ceilMode order o =
      match poolIndices false x window ceilMode o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- The directional derivative of `pool op` at `x` along `dx`. Sums and averages are linear, so it
pools `dx`, and a maximum or minimum pool reads `dx` at the coordinate `poolIndices` selects in
`x`, which at a tie is the derivative of the selected branch and not of the pool. -/
def poolJVP (op : PoolOp) (x dx : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  match op with
  | .sum => pool .sum dx window ceilMode
  | .avg countIncludePad => pool (.avg countIncludePad) dx window ceilMode
  | .max => Tensor.ofCoordFn fun o =>
      match poolIndices true x window ceilMode o with
      | none => 0
      | some c => dx c
  | .min => Tensor.ofCoordFn fun o =>
      match poolIndices false x window ceilMode o with
      | none => 0
      | some c => dx c

/-- The gradient of `pool op` with respect to its input, for the cotangent `dy`. A maximum or
minimum pool adds each output entry of `dy` into the coordinate it selected, in row-major order
of the output. A sum or average adds each entry of `dy`, divided by the count for an average, into
every input coordinate of its window, in row-major order of the output and then the window. -/
def poolBackward (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  match op with
  | .max => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices true x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0
  | .min => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices false x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0
  | .sum => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then acc + dy (Shape.Coord.unlinearize i)
              else acc)
            acc)
        0
  | .avg countIncludePad => Tensor.ofCoordFn fun c =>
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then
                acc + Algebraic.divNat (dy (Shape.Coord.unlinearize i))
                  (poolCount countIncludePad (Shape.Coord.unlinearize i))
              else acc)
            acc)
        0

end Pool

/-- The coordinates that a maximum (`largest`) or minimum pool selects in two tensors read related
entries, for a relation between the tensors' entries at each coordinate that every choice of
`pool.isWinner` keeps. -/
theorem poolIndices_rel {β γ : Type} [Storage β] [Context β]
    [Storage γ] [Context γ]
    {R : β → γ → Prop} {largest : Bool} {x : Tensor β s} {y : Tensor γ s}
    {window : Shape.Window s.rank} {ceilMode : Bool} (hxy : ∀ c, R (x c) (y c))
    (hwins : ∀ a b c d, R a c → R b d →
      R (if pool.isWinner largest a b then a else b) (if pool.isWinner largest c d then c else d))
    (o : (s.pool window ceilMode).Coord) :
    Option.Rel (fun c d => R (x c) (y d))
      (poolIndices largest x window ceilMode o) (poolIndices largest y window ceilMode o) := by
  unfold poolIndices poolSelect
  rw [Tensor.get_ofCoordFn, Tensor.get_ofCoordFn]
  beta_reduce
  refine List.foldl_rel (r := Option.Rel fun c d => R (x c) (y d)) .none fun i _ p q hpq => ?_
  cases poolSource o (Shape.Coord.unlinearize i) with
  | none => exact hpq
  | some c =>
    cases hpq with
    | none => exact .some (hxy c)
    | @some b d hbd =>
      have h := hwins _ _ _ _ (hxy c) hbd
      dsimp only
      split_ifs at h ⊢ <;> exact .some h

/-- Maximum or minimum pools of two tensors are related entrywise, for a relation between the
tensors' entries at each coordinate that relates the zeros and that every choice of `pool.isWinner`
keeps. -/
theorem pool_rel {β γ : Type} [Storage β] [Context β]
    [Storage γ] [Context γ]
    {R : β → γ → Prop} {op : PoolOp} (hop : op = .max ∨ op = .min)
    {x : Tensor β s} {y : Tensor γ s} {window : Shape.Window s.rank} {ceilMode : Bool} (h0 : R 0 0)
    (hxy : ∀ c, R (x c) (y c))
    (hwins : ∀ largest a b c d, R a c → R b d →
      R (if pool.isWinner largest a b then a else b) (if pool.isWinner largest c d then c else d))
    (o : (s.pool window ceilMode).Coord) :
    R ((pool op x window ceilMode) o) ((pool op y window ceilMode) o) := by
  rcases hop with rfl | rfl
  · rw [pool_max_apply, pool_max_apply]
    have h := poolIndices_rel hxy (hwins true) o
    generalize poolIndices true x window ceilMode o = p at h ⊢
    generalize poolIndices true y window ceilMode o = q at h ⊢
    cases h <;> assumption
  · rw [pool_min_apply, pool_min_apply]
    have h := poolIndices_rel hxy (hwins false) o
    generalize poolIndices false x window ceilMode o = p at h ⊢
    generalize poolIndices false y window ceilMode o = q at h ⊢
    cases h <;> assumption

/-! ## Smooth maximum pooling -/

section SmoothMaxPool

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- The pivot of a smooth maximum pool at the output coordinate `o`: the maximum of the window for
`beta > 0` and its minimum otherwise, folded from the first window cell over every cell, with
padding read as zero. -/
def smoothMaxPoolPivot (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : α :=
  (List.finRange (Shape.size (s.poolWindow window))).foldl
    (fun pivot i =>
      if beta > 0 then Max.max pivot (poolInput x o (Shape.Coord.unlinearize i))
      else Min.min pivot (poolInput x o (Shape.Coord.unlinearize i)))
    (if h : 0 < Shape.size (s.poolWindow window) then poolInput x o (Shape.Coord.unlinearize ⟨0, h⟩)
    else 0)

/-- The shift of a smooth maximum pool at `o`: its pivot, or zero when the pivot is infinite,
where `∞ - ∞` would be NaN. -/
def smoothMaxPoolShift (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : α :=
  if Algebraic.isInf (smoothMaxPoolPivot beta x o) then 0 else smoothMaxPoolPivot beta x o

/-- The sum over the window of `o` of `exp (beta * (v - shift))`, from zero in row-major order. -/
def smoothMaxPoolSum (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (shift : α) : α :=
  (List.finRange (Shape.size (s.poolWindow window))).foldl
    (fun acc i => acc + MathFunctions.exp (beta *
      (poolInput x o (Shape.Coord.unlinearize i) - shift)))
    0

/-- Smooth maximum pooling, the log-sum-exp `beta⁻¹ log Σ exp (beta * v)` over each window of
`pool`, evaluated as `shift + log (Σ exp (beta * (v - shift))) / beta` with the shift of
`smoothMaxPoolShift`, the pivot of `smoothMaxPoolPivot` or zero when that is infinite. Padding is
read as zero. -/
def smoothMaxPool (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o =>
    let shift := smoothMaxPoolShift beta x o
    -- Dividing by `beta` rounds once, and at a subnormal `beta` the reciprocal `1 / beta`
    -- overflows, so a window whose sum is `1` would give `log 1 * (1 / beta) = 0 * ∞`, NaN.
    shift + MathFunctions.log (smoothMaxPoolSum beta x o shift) / beta

/-- The directional derivative of `smoothMaxPool` at `x` along `dx`: the sum over each window of
the softmax weight `exp (beta * (v - pivot)) / Σ` of each cell times the cell of `dx`. At an
infinite pivot, where no derivative exists, the weights are NaN. -/
def smoothMaxPoolJVP (beta : α) (x dx : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) : Tensor α (s.pool window ceilMode) :=
  Tensor.ofCoordFn fun o =>
    let pivot := smoothMaxPoolPivot beta x o
    let sum := smoothMaxPoolSum beta x o pivot
    (List.finRange (Shape.size (s.poolWindow window))).foldl
      (fun acc i => acc + (MathFunctions.exp (beta *
          (poolInput x o (Shape.Coord.unlinearize i) - pivot)) / sum) *
        poolInput dx o (Shape.Coord.unlinearize i))
      0

/-- The gradient of `smoothMaxPool` for the cotangent `dy`: each output entry of `dy`, times the
softmax weight of each cell of its window, is added into the input coordinate of that cell, in
row-major order of the output and then the window. At an infinite pivot, where no
derivative exists, the weights are NaN. -/
def smoothMaxPoolBackward (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  Tensor.ofCoordFn fun c =>
    (List.finRange (Shape.size (s.pool window ceilMode))).foldl
      (fun acc i =>
        let o := Shape.Coord.unlinearize i
        let pivot := smoothMaxPoolPivot beta x o
        let sum := smoothMaxPoolSum beta x o pivot
        (List.finRange (Shape.size (s.poolWindow window))).foldl
          (fun acc j =>
            if poolSource o (Shape.Coord.unlinearize j) = some c then
              acc + dy o * (MathFunctions.exp (beta *
                (poolInput x o (Shape.Coord.unlinearize j) - pivot)) / sum)
            else acc)
          acc)
      0

/-- An entry of a smooth maximum pool is its shift plus the logarithm of its sum of shifted
exponentials divided by `beta`. -/
@[simp] theorem smoothMaxPool_apply (beta : α) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (o : (s.pool window ceilMode).Coord) :
    smoothMaxPool beta x window ceilMode o =
      let shift := smoothMaxPoolShift beta x o
      shift + MathFunctions.log (smoothMaxPoolSum beta x o shift) / beta :=
  Tensor.get_ofCoordFn _ o

end SmoothMaxPool

/-! ## Adaptive pooling -/

/-- The start of bin `i` of `out` bins over an axis of extent `n`: `⌊i * n / out⌋`. -/
def adaptivePoolStart (n out i : Nat) : Nat :=
  i * n / out

/-- The end of bin `i` of `out` bins over an axis of extent `n`: `⌈(i + 1) * n / out⌉`. -/
def adaptivePoolEnd (n out i : Nat) : Nat :=
  ((i + 1) * n + out - 1) / out

/-- Every adaptive-pooling bin is nonempty when the input and output extents are positive.

Both hypotheses are needed: an empty input axis gives `start = end = 0`, and `out = 0` makes both
quotients zero under Lean's total division. -/
theorem adaptivePoolStart_lt_adaptivePoolEnd (n out i : Nat) (hn : n ≠ 0) (hout : out ≠ 0) :
    adaptivePoolStart n out i < adaptivePoolEnd n out i := by
  unfold adaptivePoolStart adaptivePoolEnd
  have hle : i * n / out * out ≤ i * n := Nat.div_mul_le_self _ _
  rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero hout), Nat.add_mul,
    Nat.one_mul, Nat.succ_mul]
  generalize i * n = m at *
  generalize m / out * out = q at *
  have hpos : 1 ≤ n := Nat.pos_of_ne_zero hn
  have hstep : m + out + 1 ≤ m + n + out := by
    rw [Nat.add_right_comm m n out]
    exact Nat.add_le_add_left hpos _
  exact le_trans (Nat.add_le_add_right hle out) (Nat.le_sub_of_add_le hstep)

end TorchLean.Tensor

namespace TorchLean.Shape
variable {α : Type} [Storage α] {s t : Shape}

/-- The output shape of `adaptivePool`: `outputSize a` bins along each axis `a`. An axis whose
output size is its extent is kept, one cell per bin. -/
def adaptivePool (s : Shape) (outputSize : Fin s.rank → Nat) : Shape :=
  List.ofFn outputSize

end TorchLean.Shape

namespace TorchLean.Tensor
variable {α : Type} [Storage α] {s t : Shape}

/-- The bin of the output coordinate `o` of an adaptive pool: its width along each axis. -/
def adaptivePoolBin {s : Shape} {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) : Shape :=
  List.ofFn fun a : Fin s.rank =>
    adaptivePoolEnd (s.extent a) (outputSize a) (Shape.Coord.index o a.val) -
      adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val)

/-- The input coordinate at the cell `k` of the bin of `o`, if it lies in the input. -/
def adaptivePoolSource {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) (k : (adaptivePoolBin o).Coord) : Option s.Coord :=
  if h : ∀ a, adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val) +
      Shape.Coord.index k a.val < s.extent a then
    some (Shape.Coord.ofFun fun a =>
      ⟨adaptivePoolStart (s.extent a) (outputSize a) (Shape.Coord.index o a.val) +
        Shape.Coord.index k a.val, h a⟩)
  else none

/-- The input entry at the cell `k` of the bin of `o`, or zero outside the input. -/
def adaptivePoolInput [Zero α] (x : Tensor α s) {outputSize : Fin s.rank → Nat}
    (o : (s.adaptivePool outputSize).Coord) (k : (adaptivePoolBin o).Coord) : α :=
  match adaptivePoolSource o k with
  | none => 0
  | some c => x c

/-- The input coordinate an adaptive maximum (`largest`) or minimum pool selects in each bin by
`poolSelect`, in row-major bin order. -/
def adaptivePoolIndices [Context α] (largest : Bool) (x : Tensor α s)
    (outputSize : Fin s.rank → Nat) : Tensor (Option s.Coord) (s.adaptivePool outputSize) :=
  Tensor.ofCoordFn fun o =>
    poolSelect largest x fun i => adaptivePoolSource o (Shape.Coord.unlinearize i)

/-- PyTorch's adaptive pooling: `outputSize a` bins along each axis `a`, bin `i` of an axis of
extent `n` covering `⌊i * n / out⌋` to `⌈(i + 1) * n / out⌉`. A sum or average adds the bin from
zero with `windowSum` in the order `order`, in row-major order in the left fold, the default (an
average divides once by the number of its cells). A maximum or minimum reads the entry
`adaptivePoolIndices` selects, and is zero on an empty bin. Torch 2.8.0 also averages
`[0, 1, 2, 3, 4]` into `[0.5, 2, 3.5]`. No test runs this definition against torch, since the
importer lowers `adaptive_avg_pool` to slices, sums and divisions of its own. -/
def adaptivePool [Context α] (op : PoolOp) (x : Tensor α s) (outputSize : Fin s.rank → Nat)
    (order : ReduceOrder := .leftFold) : Tensor α (s.adaptivePool outputSize) :=
  Tensor.ofCoordFn fun o =>
    let read := fun i => adaptivePoolInput x o (Shape.Coord.unlinearize i)
    match op with
    | .sum => windowSum read order
    | .avg _ => Algebraic.divNat (windowSum read order) (Shape.size (adaptivePoolBin o))
    | .max =>
        match adaptivePoolIndices true x outputSize o with
        | none => 0
        | some c => x c
    | .min =>
        match adaptivePoolIndices false x outputSize o with
        | none => 0
        | some c => x c

/-! ## Reading the operators -/

section Reads

variable {r : Nat}

/-- `convInput` reads the input at `convSource`, and is zero at a hole. -/
theorem convInput_eq_convSource [Zero α] (x : Tensor α s) (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o k =
      match convSource dims stride padLow padHigh inputDilation dilation groups batchGroups o k with
      | none => 0
      | some c => x c :=
  rfl

/-- `convTransposeInput` reads the input at `convTransposeSource`, and is zero where no input
entry lands. -/
theorem convTransposeInput_eq_convTransposeSource [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (o : (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups).Coord)
    (k : (s.convTransposeWindow t dims groups).Coord) :
    convTransposeInput x dims stride padLow padHigh outputPadding dilation groups o k =
      match convTransposeSource dims stride padLow padHigh outputPadding dilation groups o k with
      | none => 0
      | some c => x c :=
  rfl

/-- `getPositionsOrZero` reads `x` at `Shape.Coord.ofIndices? e index`, and is zero at `none`. -/
theorem getPositionsOrZero_eq_ofIndices? [Zero α] (x : Tensor α s) {n : Nat}
    (e : Fin n ≃ Fin s.rank)
    (index : Fin n → Nat) :
    getPositionsOrZero x e index =
      match Shape.Coord.ofIndices? e index with
      | none => 0
      | some c => x c :=
  rfl

/-- An entry of the input gradient of `conv` is its fold over the group's output features and the
window. -/
theorem convBackwardInput_apply [Add α] [Mul α] [Zero α] (w : Tensor α t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (c : s.Coord) :
    convBackwardInput w dims stride padLow padHigh inputDilation dilation groups batchGroups valid
      dy c =
      (List.finRange (Shape.size (t.convBackwardInputWindow dims groups))).foldl
        (fun acc i =>
          if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero dy
                (dims.output stride padLow padHigh inputDilation dilation batchGroups)
                (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups
                  batchGroups c (Shape.Coord.unlinearize i)) *
              getPositionsOrZero w dims.kernel
                (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i))
          else acc + 0)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the weight gradient of `conv` is its fold over the output's batch and spatial
positions. -/
theorem convBackwardWeight_apply [Add α] [Mul α] [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (w : t.Coord) :
    convBackwardWeight x dims stride padLow padHigh inputDilation dilation groups batchGroups valid
      dy w =
      (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
          inputDilation dilation batchGroups))).foldl
        (fun acc i =>
          acc +
            (if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups
                w (Shape.Coord.unlinearize i) then
              getPositionsOrZero x dims.input
                (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
                  batchGroups w (Shape.Coord.unlinearize i))
            else 0) *
              getPositionsOrZero dy
                (dims.output stride padLow padHigh inputDilation dilation batchGroups)
                (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation
                  batchGroups w (Shape.Coord.unlinearize i)))
        0 :=
  Tensor.get_ofCoordFn _ w

/-- An entry of the input gradient of `convTranspose` is its fold over the kernel's output features
and window. -/
theorem convTransposeBackwardInput_apply [Add α] [Mul α] [Zero α] (w : Tensor α t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups))
    (c : s.Coord) :
    convTransposeBackwardInput w dims stride padLow padHigh outputPadding dilation groups dy c =
      (List.finRange (Shape.size (t.convTransposeBackwardInputWindow dims))).foldl
        (fun acc i =>
          if dims.isTransposeBackwardInputAbovePadLow stride padLow dilation c
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero w dims.kernel
                (dims.transposeBackwardInputKernelIndex groups c (Shape.Coord.unlinearize i)) *
              getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
                (dims.transposeBackwardInputOutputIndex stride padLow dilation groups c
                  (Shape.Coord.unlinearize i))
          else acc)
        0 := by
  rw [convTransposeBackwardInput, Tensor.get_ofCoordFn]
  congr 1
  funext acc i
  simp only [Shape.ConvDims.isTransposeBackwardInputAbovePadLow, decide_eq_true_eq]
  split_ifs <;> congr 2

/-- An entry of the weight gradient of `convTranspose` is its fold over the batch and input
positions. -/
theorem convTransposeBackwardWeight_apply [Add α] [Mul α] [Zero α] (x : Tensor α s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh outputPadding dilation : Fin r → Nat)
    (groups : Nat)
    (dy : Tensor α (s.convTranspose t dims stride padLow padHigh outputPadding dilation groups))
    (w : t.Coord) :
    convTransposeBackwardWeight x dims stride padLow padHigh outputPadding dilation groups dy w =
      (List.finRange (Shape.size (s.convTransposeBackwardWeightWindow dims))).foldl
        (fun acc i =>
          if dims.isTransposeBackwardWeightAbovePadLow stride padLow dilation w
              (Shape.Coord.unlinearize i) then
            acc + getPositionsOrZero x dims.input
                (dims.transposeBackwardWeightInputIndex groups w (Shape.Coord.unlinearize i)) *
              getPositionsOrZero dy
                (dims.transposeOutput stride padLow padHigh outputPadding dilation groups)
                (dims.transposeBackwardWeightOutputIndex stride padLow dilation groups w
                  (Shape.Coord.unlinearize i))
          else acc)
        0 := by
  rw [convTransposeBackwardWeight, Tensor.get_ofCoordFn]
  congr 1
  funext acc i
  simp only [Shape.ConvDims.isTransposeBackwardWeightAbovePadLow, decide_eq_true_eq]
  split_ifs <;> congr 2

variable [Context α] {window : Shape.Window s.rank} {ceilMode : Bool}

/-- `poolInput` is the input entry at `poolSource`, or zero in the padding. -/
theorem poolInput_def (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (k : (s.poolWindow window).Coord) :
    poolInput x o k =
      match poolSource o k with
      | none => 0
      | some c => x c :=
  rfl

/-- An entry of the gradient of a maximum pool adds the cotangent entries whose window selected
it. -/
theorem poolBackward_max_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .max x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices true x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of a minimum pool adds the cotangent entries whose window selected
it. -/
theorem poolBackward_min_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .min x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          if poolIndices false x window ceilMode
              (Shape.Coord.unlinearize i) = some c then acc + dy (Shape.Coord.unlinearize i)
          else acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of a sum pool adds the cotangent entry of every window containing
it, once for each of its cells there. -/
theorem poolBackward_sum_apply (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward .sum x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then acc + dy (Shape.Coord.unlinearize i)
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- An entry of the gradient of an average pool adds the cotangent entry of every window containing
it divided by the window's count. -/
theorem poolBackward_avg_apply (countIncludePad : Bool) (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    poolBackward (.avg countIncludePad) x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j) =
                  some c then
                acc + Algebraic.divNat (dy (Shape.Coord.unlinearize i))
                  (poolCount countIncludePad (Shape.Coord.unlinearize i))
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

/-- The pivot of a smooth maximum pool is its fold over the window. -/
theorem smoothMaxPoolPivot_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolPivot beta x o =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun pivot i =>
          if beta > 0 then Max.max pivot (poolInput x o (Shape.Coord.unlinearize i))
          else Min.min pivot (poolInput x o (Shape.Coord.unlinearize i)))
        (if h : 0 < Shape.size (s.poolWindow window) then
          poolInput x o (Shape.Coord.unlinearize ⟨0, h⟩)
        else 0) :=
  rfl

/-- The shift of a smooth maximum pool is its pivot, or zero when the pivot is infinite. -/
theorem smoothMaxPoolShift_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolShift beta x o =
      if Algebraic.isInf (smoothMaxPoolPivot beta x o) then 0 else smoothMaxPoolPivot beta x o :=
  rfl

/-- The sum of shifted exponentials of a smooth maximum pool is its fold over the window. -/
theorem smoothMaxPoolSum_def (beta : α) (x : Tensor α s)
    (o : (s.pool window ceilMode).Coord) (shift : α) : smoothMaxPoolSum beta x o shift =
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + MathFunctions.exp (beta *
          (poolInput x o (Shape.Coord.unlinearize i) - shift)))
        0 :=
  rfl

/-- An entry of the directional derivative of a smooth maximum pool is its weighted fold over the
window. -/
theorem smoothMaxPoolJVP_apply (beta : α) (x dx : Tensor α s)
    (o : (s.pool window ceilMode).Coord) : smoothMaxPoolJVP beta x dx window ceilMode o =
      let pivot := smoothMaxPoolPivot beta x o
      let sum := smoothMaxPoolSum beta x o pivot
      (List.finRange (Shape.size (s.poolWindow window))).foldl
        (fun acc i => acc + (MathFunctions.exp (beta *
            (poolInput x o (Shape.Coord.unlinearize i) - pivot)) / sum) *
          poolInput dx o (Shape.Coord.unlinearize i))
        0 :=
  Tensor.get_ofCoordFn _ o

/-- An entry of the gradient of a smooth maximum pool is its fold over the windows containing it. -/
theorem smoothMaxPoolBackward_apply (beta : α) (x : Tensor α s)
    (dy : Tensor α (s.pool window ceilMode)) (c : s.Coord) :
    smoothMaxPoolBackward beta x window ceilMode dy c =
      (List.finRange (Shape.size (s.pool window ceilMode))).foldl
        (fun acc i =>
          let o := Shape.Coord.unlinearize i
          let pivot := smoothMaxPoolPivot beta x o
          let sum := smoothMaxPoolSum beta x o pivot
          (List.finRange (Shape.size (s.poolWindow window))).foldl
            (fun acc j =>
              if poolSource o (Shape.Coord.unlinearize j) = some c then
                acc + dy o * (MathFunctions.exp (beta *
                  (poolInput x o (Shape.Coord.unlinearize j) - pivot)) / sum)
              else acc)
            acc)
        0 :=
  Tensor.get_ofCoordFn _ c

end Reads

/-! ## Pooling in one pass

`pool` and `poolBackward` state each entry by itself. Run as written, a maximum or minimum pool
builds the whole `poolIndices` tensor again for each entry, and the gradient searches every output
for each input coordinate. The `@[csimp]` theorems below run them as `poolFast` and
`poolBackwardFast`, which build `poolIndices` once and add each entry of the cotangent into its
window in one pass over the output. -/

section PoolFast

variable [Context α]

/-- `pool`, building the `poolIndices` tensor of a maximum or minimum pool once for all entries. -/
def poolFast (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool := false) (order : ReduceOrder := .leftFold) :
    Tensor α (s.pool window ceilMode) :=
  match op with
  | .sum => Tensor.ofCoordFn fun o => poolSum x o order
  | .avg countIncludePad => Tensor.ofCoordFn fun o =>
      Algebraic.divNat (poolSum x o order) (poolCount countIncludePad o)
  | .max =>
      let selected := poolIndices true x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => x c
  | .min =>
      let selected := poolIndices false x window ceilMode
      Tensor.ofCoordFn fun o =>
        match selected o with
        | none => 0
        | some c => x c

/-- `pool` runs as `poolFast`. -/
@[csimp] theorem pool_eq_poolFast : @pool = @poolFast := by
  funext α _ s _ op x window ceilMode order
  cases op <;> rfl

/-- Add `value` into the row-major entry of `target` in `acc`, if there is a target. -/
def poolBackwardFast.addInto (acc : Array α) (target : Option s.Coord) (value : α) : Array α :=
  match target with
  | none => acc
  | some c => acc.modify (Shape.Coord.linearize c) (· + value)

omit [Storage α] in
/-- `poolBackwardFast.addInto` adds `value` to the entry of `c` exactly when the target is `c`. -/
private theorem poolBackwardFast.getElem?_addInto (acc : Array α)
    (target : Option s.Coord) (value : α)
    (c : s.Coord) :
    (poolBackwardFast.addInto acc target value)[(Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        if target = some c then a + value else a := by
  cases target with
  | none => simp [poolBackwardFast.addInto]
  | some t =>
    by_cases h : t = c
    · subst h
      simp [poolBackwardFast.addInto, Array.getElem?_modify]
    · have hne : (Shape.Coord.linearize t : Nat) ≠ Shape.Coord.linearize c :=
        fun e => h (Shape.Coord.linearize_injective (Fin.ext e))
      simp [poolBackwardFast.addInto, Array.getElem?_modify, hne, h]

/-- An entry of a left fold whose every step acts on that entry by `cell` is the fold of `cell`. -/
private theorem getElem?_foldl_of_step {β γ : Type} (k : Nat) (step : Array γ → β → Array γ)
    (cell : γ → β → γ) (hstep : ∀ acc b, (step acc b)[k]? = acc[k]?.map fun a => cell a b)
    (l : List β) (acc : Array γ) :
    (l.foldl step acc)[k]? = acc[k]?.map fun a => l.foldl cell a := by
  induction l generalizing acc with
  | nil => simp
  | cons b l ih => simp [ih, hstep, Option.map_map, Function.comp_def]

omit [Storage α] in
/-- An entry of a fold of `poolBackwardFast.addInto` adds, in order, the values whose target is its
coordinate. -/
private theorem poolBackwardFast.getElem?_foldl_addInto {β : Type}
    (target : β → Option s.Coord) (value : β → α)
    (c : s.Coord) (l : List β) (acc : Array α) :
    (l.foldl (fun acc b => poolBackwardFast.addInto acc (target b) (value b)) acc)[
        (Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        l.foldl (fun a b => if target b = some c then a + value b else a) a :=
  getElem?_foldl_of_step _ _ _
      (fun acc b => poolBackwardFast.getElem?_addInto acc (target b) (value b) c) l acc

omit [Storage α] in
/-- An entry of a nested fold of `poolBackwardFast.addInto` adds, in order, the values whose
target is its coordinate. -/
private theorem poolBackwardFast.getElem?_foldl_foldl_addInto {β δ : Type}
    (target : β → δ → Option s.Coord)
    (value : β → α) (c : s.Coord) (l : List β) (m : List δ) (acc : Array α) :
    (l.foldl (fun acc b =>
    m.foldl (fun acc d => poolBackwardFast.addInto acc (target b d) (value b)) acc) acc)[
        (Shape.Coord.linearize c : Nat)]? =
      acc[(Shape.Coord.linearize c : Nat)]?.map fun a =>
        l.foldl (fun a b => m.foldl (fun a d => if target b d = some c then a + value b else a) a)
          a :=
  getElem?_foldl_of_step _ _ _
    (fun acc b => poolBackwardFast.getElem?_foldl_addInto (target b) (fun _ => value b) c m acc) l
        acc

/-- `poolBackward` in one pass over the output. Each entry of `dy` is added into the coordinate its
window selected for a maximum or minimum pool, and into every input coordinate of its window for a
sum or average pool, in the order of `poolBackward`. -/
def poolBackwardFast (op : PoolOp) (x : Tensor α s) (window : Shape.Window s.rank)
    (ceilMode : Bool) (dy : Tensor α (s.pool window ceilMode)) : Tensor α s :=
  let outputs := List.finRange (Shape.size (s.pool window ceilMode))
  let cells := List.finRange (Shape.size (s.poolWindow window))
  let zeros : Array α := Array.replicate (Shape.size s) 0
  let sums := match op with
    | .max =>
        let selected := poolIndices true x window ceilMode
        outputs.foldl (fun acc i =>
          poolBackwardFast.addInto acc (selected (Shape.Coord.unlinearize i))
              (dy (Shape.Coord.unlinearize i)))
          zeros
    | .min =>
        let selected := poolIndices false x window ceilMode
        outputs.foldl (fun acc i =>
          poolBackwardFast.addInto acc (selected (Shape.Coord.unlinearize i))
              (dy (Shape.Coord.unlinearize i)))
          zeros
    | .sum =>
        outputs.foldl (fun acc i =>
          cells.foldl (fun acc j =>
            poolBackwardFast.addInto acc
                (poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j))
              (dy (Shape.Coord.unlinearize i))) acc) zeros
    | .avg countIncludePad =>
        outputs.foldl (fun acc i =>
          let share := Algebraic.divNat (dy (Shape.Coord.unlinearize i))
            (poolCount countIncludePad (Shape.Coord.unlinearize i))
          cells.foldl (fun acc j =>
            poolBackwardFast.addInto acc
                (poolSource (Shape.Coord.unlinearize i) (Shape.Coord.unlinearize j))
              share) acc) zeros
  Tensor.ofFlatFn fun k => sums.getD k 0

/-- `poolBackward` runs as `poolBackwardFast`. -/
@[csimp] theorem poolBackward_eq_poolBackwardFast : @poolBackward = @poolBackwardFast := by
  funext α _ s _ op x window ceilMode dy
  apply Tensor.ext
  intro c
  have hzero : (Array.replicate (Shape.size s) (0 : α))[(Shape.Coord.linearize c : Nat)]? =
      some 0 := by
    simp
  cases op with
  | max =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_addInto, hzero, Option.map_some, Option.getD_some,
          poolBackward_max_apply]
  | min =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_addInto, hzero, Option.map_some, Option.getD_some,
          poolBackward_min_apply]
  | sum =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_foldl_addInto, hzero, Option.map_some, Option.getD_some,
      poolBackward_sum_apply]
  | avg countIncludePad =>
    simp only [poolBackwardFast, Tensor.get_ofFlatFn, Array.getD_eq_getD_getElem?,
      poolBackwardFast.getElem?_foldl_foldl_addInto, hzero, Option.map_some, Option.getD_some,
      poolBackward_avg_apply]

end PoolFast

/-! ## Convolution and its gradients in one pass

`conv`, `convBackwardInput` and `convBackwardWeight` read each entry through coordinates of shapes
computed from the dimension numbers. Run as written, each step computes the output and window
shapes again and builds the coordinates of the entries it reads. The `@[csimp]` theorems below run
them as `convFast`, `convBackwardInputFast` and `convBackwardWeightFast`, which compute the shapes,
the axis tables and the indices of every window cell once and read each entry at its row-major
offset. Each output entry is the same fold as in the operator it computes, step for step. -/

section ConvFast

variable {r : Nat}

/-- Whether the window cell at position `p` lies on an input entry, as
`Shape.ConvDims.isInputAligned`, read from the indices `oi` of an output entry and `ki` of a window
cell by position. -/
def isConvAlignedAt (stride padLow inputDilation dilation : Fin r → Nat) (oi : Fin (r + 2) → Nat)
    (ki : Fin (r + 1) → Nat) : Fin (r + 2) → Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true
  | ⟨i + 2, h⟩ =>
      decide (padLow ⟨i, by omega⟩ ≤
          oi ⟨i + 2, h⟩ * stride ⟨i, by omega⟩ + ki ⟨i + 1, by omega⟩ * dilation ⟨i, by omega⟩) &&
        decide ((oi ⟨i + 2, h⟩ * stride ⟨i, by omega⟩ +
              ki ⟨i + 1, by omega⟩ * dilation ⟨i, by omega⟩ - padLow ⟨i, by omega⟩) %
            inputDilation ⟨i, by omega⟩ = 0)

/-- The index along the input axis at position `p` that `conv` reads, as
`Shape.ConvDims.inputIndex`, read from the indices `oi` of an output entry and `ki` of a window cell
by position. -/
def convIndexAt (dims : Shape.ConvDims s t r) (stride padLow inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (oi : Fin (r + 2) → Nat) (ki : Fin (r + 1) → Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ =>
      oi ⟨1, by omega⟩ / (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups) *
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups) + oi ⟨0, by omega⟩
  | ⟨1, _⟩ =>
      oi ⟨1, by omega⟩ / (t.extent (dims.kernel ⟨0, by omega⟩) / groups) *
        t.extent (dims.kernel ⟨1, by omega⟩) + ki ⟨0, by omega⟩
  | ⟨i + 2, h⟩ =>
      (oi ⟨i + 2, h⟩ * stride ⟨i, by omega⟩ + ki ⟨i + 1, by omega⟩ * dilation ⟨i, by omega⟩ -
        padLow ⟨i, by omega⟩) / inputDilation ⟨i, by omega⟩

/-- `conv` with, in the left fold, the output and window shapes, the axis tables and the indices of
every window cell computed once, each step reading the input and the kernel at their row-major
offsets. -/
-- The definition reads no validity proof; it takes one to have the signature of `conv`
-- (`conv_eq_convFast`).
@[nolint unusedArguments]
def convFast [Add α] [Mul α] [Zero α] (x : Tensor α s) (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh : Fin r → Nat)
    (inputDilation dilation : Fin r → Nat := fun _ => 1) (groups batchGroups : Nat := 1)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (schedule : ConvSchedule α := .leftFold) :
    Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups) :=
  match schedule with
  | .reproducible fma =>
      convWith x w dims stride padLow padHigh inputDilation dilation groups batchGroups
        (ConvSchedule.reproducible fma).entry
  | .leftFold =>
    let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
    let window := t.convWindow dims
    let cells : Array (Array Nat) := Array.ofFn fun i : Fin (Shape.size window) =>
      Array.ofFn fun q : Fin (r + 1) => Shape.Coord.index (Shape.Coord.unlinearize i) q.val
    let kernelOffsets : Array Nat := Array.ofFn fun i : Fin (Shape.size window) =>
      (List.ofFn fun q : Fin (r + 1) =>
        (cells.getD i #[]).getD q 0 * t.stride (dims.kernel q.succ)).sum
    let extents : Array Nat := Array.ofFn fun p : Fin (r + 2) => s.extent (dims.input p)
    let strides : Array Nat := Array.ofFn fun p : Fin (r + 2) => s.stride (dims.input p)
    let strideV := Array.ofFn stride
    let padLowV := Array.ofFn padLow
    let inputDilationV := Array.ofFn inputDilation
    let dilationV := Array.ofFn dilation
    let strideAt : Fin r → Nat := fun j => strideV.getD j 0
    let padLowAt : Fin r → Nat := fun j => padLowV.getD j 0
    let inputDilationAt : Fin r → Nat := fun j => inputDilationV.getD j 0
    let dilationAt : Fin r → Nat := fun j => dilationV.getD j 0
    let extentAt : Fin (r + 2) → Nat := fun p => extents.getD p 0
    let strideOf : Fin (r + 2) → Nat := fun p => strides.getD p 0
    let featureStride := t.stride (dims.kernel ⟨0, by omega⟩)
    Tensor.ofCoordFn (s := out) fun o =>
      let ov : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
        Shape.Coord.index o (dims.input p).val
      let oi : Fin (r + 2) → Nat := fun p => ov.getD p 0
      let feature := Shape.Coord.index o (dims.input ⟨1, by omega⟩).val
      (List.finRange (Shape.size window)).foldl
        (fun acc (i : Fin (Shape.size window)) =>
          let kv := cells.getD i #[]
          let ki : Fin (r + 1) → Nat := fun q => kv.getD q 0
          let aligned := isConvAlignedAt strideAt padLowAt inputDilationAt dilationAt oi ki
          let index := convIndexAt dims strideAt padLowAt inputDilationAt dilationAt groups
            batchGroups oi ki
          let xv := if ∀ p, aligned p = true ∧ index p < extentAt p then
              let n := (List.ofFn fun p => index p * strideOf p).sum
              if h : n < Shape.size s then x.getFlat ⟨n, h⟩ else 0
            else 0
          let n := feature * featureStride + kernelOffsets.getD i 0
          acc + xv * (if h : n < Shape.size t then w.getFlat ⟨n, h⟩ else 0))
        0

/-- The row-major index of `Shape.Coord.ofPositions e f` adds each index times the stride of its
axis. -/
private theorem linearize_ofPositions_val {n : Nat} (e : Fin n ≃ Fin s.rank)
    (f : (p : Fin n) → Fin (s.extent (e p))) :
    (Shape.Coord.linearize (Shape.Coord.ofPositions e f)).val =
      (List.ofFn fun p => (f p).val * s.stride (e p)).sum := by
  rw [Shape.Coord.linearize_val_eq_sum, List.sum_ofFn, ← Equiv.sum_comp e]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Shape.Coord.val_get, Shape.Coord.index_ofPositions]

/-- `convInput` reads the input at the row-major offset of the indices `convIndexAt`. -/
private theorem convInput_eq_getFlat [Zero α] (x : Tensor α s) (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o k =
      if ∀ p, isConvAlignedAt stride padLow inputDilation dilation
            (fun p => Shape.Coord.index o (dims.input p).val) (fun q => Shape.Coord.index k q.val)
            p = true ∧
          convIndexAt dims stride padLow inputDilation dilation groups batchGroups
            (fun p => Shape.Coord.index o (dims.input p).val) (fun q => Shape.Coord.index k q.val)
            p < s.extent (dims.input p) then
        if h : (List.ofFn fun p => convIndexAt dims stride padLow inputDilation dilation groups
            batchGroups (fun p => Shape.Coord.index o (dims.input p).val)
            (fun q => Shape.Coord.index k q.val) p * s.stride (dims.input p)).sum <
              Shape.size s then
          x.getFlat ⟨_, h⟩
        else 0
      else 0 := by
  have hA : ∀ p, isConvAlignedAt stride padLow inputDilation dilation
      (fun p => Shape.Coord.index o (dims.input p).val) (fun q => Shape.Coord.index k q.val) p =
        dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k p := by
    rintro ⟨_ | _ | j, hp⟩ <;> rfl
  have hI : ∀ p, convIndexAt dims stride padLow inputDilation dilation groups batchGroups
      (fun p => Shape.Coord.index o (dims.input p).val) (fun q => Shape.Coord.index k q.val) p =
        dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p := by
    rintro ⟨_ | _ | j, hp⟩ <;> rfl
  simp only [hA, hI]
  unfold convInput convSource
  split_ifs with hc hn
  · change Tensor.getFlat x (Shape.Coord.linearize _) = _
    exact congrArg x.getFlat (Fin.ext (linearize_ofPositions_val dims.input _))
  · exact absurd ((linearize_ofPositions_val dims.input
      (fun p => ⟨_, (hc p).2⟩)) ▸ (Shape.Coord.linearize _).isLt) hn
  · rfl

/-- The kernel entry at `kernelCoord f k` is the entry at its row-major offset. -/
private theorem get_kernelCoord [Zero α] (w : Tensor α t) (dims : Shape.ConvDims s t r)
    (f : Fin (t.extent (dims.kernel ⟨0, by omega⟩))) (k : (t.convWindow dims).Coord) :
    w (dims.kernelCoord f k) =
      if h : f.val * t.stride (dims.kernel ⟨0, by omega⟩) +
          (List.ofFn fun q : Fin (r + 1) =>
            Shape.Coord.index k q.val * t.stride (dims.kernel q.succ)).sum < Shape.size t then
        w.getFlat ⟨_, h⟩
      else 0 := by
  have hval : (Shape.Coord.linearize (dims.kernelCoord f k)).val =
      f.val * t.stride (dims.kernel ⟨0, by omega⟩) +
        (List.ofFn fun q : Fin (r + 1) =>
          Shape.Coord.index k q.val * t.stride (dims.kernel q.succ)).sum := by
    rw [Shape.ConvDims.kernelCoord, linearize_ofPositions_val, List.ofFn_succ, List.sum_cons]
    rfl
  split_ifs with h
  · change Tensor.getFlat w (Shape.Coord.linearize _) = _
    exact congrArg w.getFlat (Fin.ext hval)
  · exact absurd (hval ▸ (Shape.Coord.linearize _).isLt) h

/-- `conv` runs as `convFast`. -/
@[csimp] theorem conv_eq_convFast : @conv = @convFast := by
  funext α _ s t _ _ _ x w r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid schedule
  cases schedule with
  | reproducible fma => rfl
  | leftFold =>
    apply Tensor.ext
    intro o
    rw [conv_apply]
    simp only [convFast, Tensor.get_ofCoordFn, Array.getD_eq_getD_getElem?, Array.getElem?_ofFn,
      Fin.is_lt, ↓reduceDIte, Option.getD_some, Fin.eta]
    congr 1
    funext acc i
    rw [convInput_eq_getFlat, get_kernelCoord]
    rfl

/-- The entry of `x` at the row-major offset of `index` for the strides `strides` of the axes by
position, or zero when an index is not below its extent in `extents`. -/
def getFlatOrZero [Zero α] (x : Tensor α s) {n : Nat} (extents strides : Fin n → Nat)
    (index : Fin n → Nat) : α :=
  if ∀ p, index p < extents p then
    if h : (List.ofFn fun p => index p * strides p).sum < Shape.size s then x.getFlat ⟨_, h⟩
    else 0
  else 0

/-- `getPositionsOrZero x e` is `getFlatOrZero` at the extents and strides of the axes `e p`. -/
theorem getPositionsOrZero_eq_getFlatOrZero [Zero α] (x : Tensor α s) {n : Nat}
    (e : Fin n ≃ Fin s.rank)
    (index : Fin n → Nat) :
    getPositionsOrZero x e index =
      getFlatOrZero x (fun p => s.extent (e p)) (fun p => s.stride (e p)) index := by
  unfold getPositionsOrZero Shape.Coord.ofIndices? getFlatOrZero
  split_ifs with hc hn
  · change Tensor.getFlat x (Shape.Coord.linearize _) = _
    exact congrArg x.getFlat (Fin.ext (linearize_ofPositions_val e _))
  · exact absurd ((linearize_ofPositions_val e (fun p => ⟨_, hc p⟩)) ▸
      (Shape.Coord.linearize _).isLt) hn
  · rfl

/-- `Shape.ConvDims.isBackwardInputAligned`, read from the indices `ci` of an input entry and `ki`
of a window cell by position, for `inner` input features of the kernel, `outPerGroup` output
features in a group, `outPerBatchGroup` output features in a batch group and `batchPerGroup` batch
entries in one. -/
def isConvBackwardInputAlignedAt (stride padLow inputDilation dilation : Fin r → Nat)
    (inner outPerGroup outPerBatchGroup batchPerGroup : Nat) (ci : Fin (r + 2) → Nat)
    (ki : Fin (r + 1) → Nat) : Bool :=
  decide ((ci ⟨1, by omega⟩ / inner * outPerGroup + ki ⟨0, by omega⟩) / outPerBatchGroup =
      ci ⟨0, by omega⟩ / batchPerGroup ∧
    ∀ j : Fin r, stride j ≠ 0 ∧ (inputDilation j ≠ 0 ∨ ci j.succ.succ = 0) ∧
      ki j.succ * dilation j ≤ ci j.succ.succ * inputDilation j + padLow j ∧
      (ci j.succ.succ * inputDilation j + padLow j - ki j.succ * dilation j) % stride j = 0)

/-- `Shape.ConvDims.backwardInputOutputIndex`, read from the indices `ci` of an input entry and `ki`
of a window cell by position, for `inner` input features of the kernel, `outPerGroup` output
features in a group and `batchPerGroup` batch entries in a batch group. -/
def convBackwardInputOutputIndexAt (stride padLow inputDilation dilation : Fin r → Nat)
    (inner outPerGroup batchPerGroup : Nat) (ci : Fin (r + 2) → Nat) (ki : Fin (r + 1) → Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => ci ⟨0, by omega⟩ % batchPerGroup
  | ⟨1, _⟩ => ci ⟨1, by omega⟩ / inner * outPerGroup + ki ⟨0, by omega⟩
  | ⟨j + 2, h⟩ =>
      (ci ⟨j + 2, h⟩ * inputDilation ⟨j, by omega⟩ + padLow ⟨j, by omega⟩ -
        ki ⟨j + 1, by omega⟩ * dilation ⟨j, by omega⟩) / stride ⟨j, by omega⟩

/-- `Shape.ConvDims.backwardInputKernelIndex`, read from the indices `ci` of an input entry and `ki`
of a window cell by position, for `inner` input features of the kernel and `outPerGroup` output
features in a group. -/
def convBackwardInputKernelIndexAt (inner outPerGroup : Nat) (ci : Fin (r + 2) → Nat)
    (ki : Fin (r + 1) → Nat) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => ci ⟨1, by omega⟩ / inner * outPerGroup + ki ⟨0, by omega⟩
  | ⟨1, _⟩ => ci ⟨1, by omega⟩ % inner
  | ⟨j + 2, _⟩ => ki ⟨j + 1, by omega⟩

/-- `convBackwardInput` with the cotangent and window shapes, the axis tables and the indices of
every window cell computed once, each step reading the cotangent and the kernel at their row-major
offsets. -/
-- The definition reads no validity proof; it takes one to have the signature of
-- `convBackwardInput` (`convBackwardInput_eq_convBackwardInputFast`).
@[nolint unusedArguments]
def convBackwardInputFast [Add α] [Mul α] [Zero α] (w : Tensor α t) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α s :=
  let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
  let window := t.convBackwardInputWindow dims groups
  let cells : Array (Array Nat) := Array.ofFn fun i : Fin (Shape.size window) =>
    Array.ofFn fun q : Fin (r + 1) => Shape.Coord.index (Shape.Coord.unlinearize i) q.val
  let outExtents : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
    out.extent (dims.output stride padLow padHigh inputDilation dilation batchGroups p)
  let outStrides : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
    out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups p)
  let kernelExtents : Array Nat := Array.ofFn fun p : Fin (r + 2) => t.extent (dims.kernel p)
  let kernelStrides : Array Nat := Array.ofFn fun p : Fin (r + 2) => t.stride (dims.kernel p)
  let strideV := Array.ofFn stride
  let padLowV := Array.ofFn padLow
  let inputDilationV := Array.ofFn inputDilation
  let dilationV := Array.ofFn dilation
  let strideAt : Fin r → Nat := fun j => strideV.getD j 0
  let padLowAt : Fin r → Nat := fun j => padLowV.getD j 0
  let inputDilationAt : Fin r → Nat := fun j => inputDilationV.getD j 0
  let dilationAt : Fin r → Nat := fun j => dilationV.getD j 0
  let outExtentAt : Fin (r + 2) → Nat := fun p => outExtents.getD p 0
  let outStrideAt : Fin (r + 2) → Nat := fun p => outStrides.getD p 0
  let kernelExtentAt : Fin (r + 2) → Nat := fun p => kernelExtents.getD p 0
  let kernelStrideAt : Fin (r + 2) → Nat := fun p => kernelStrides.getD p 0
  let inner := t.extent (dims.kernel ⟨1, by omega⟩)
  let outPerGroup := t.extent (dims.kernel ⟨0, by omega⟩) / groups
  let outPerBatchGroup := t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups
  let batchPerGroup := s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  Tensor.ofCoordFn fun c =>
    let cv : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
      Shape.Coord.index c (dims.input p).val
    let ci : Fin (r + 2) → Nat := fun p => cv.getD p 0
    (List.finRange (Shape.size window)).foldl
      (fun acc (i : Fin (Shape.size window)) =>
        let kv := cells.getD i #[]
        let ki : Fin (r + 1) → Nat := fun q => kv.getD q 0
        if isConvBackwardInputAlignedAt strideAt padLowAt inputDilationAt dilationAt inner
            outPerGroup outPerBatchGroup batchPerGroup ci ki then
          acc + getFlatOrZero dy outExtentAt outStrideAt
              (convBackwardInputOutputIndexAt strideAt padLowAt inputDilationAt dilationAt inner
                outPerGroup batchPerGroup ci ki) *
            getFlatOrZero w kernelExtentAt kernelStrideAt
              (convBackwardInputKernelIndexAt inner outPerGroup ci ki)
        else acc + 0)
      0

/-- `isConvBackwardInputAlignedAt` at the indices of `c` and `k` is `isBackwardInputAligned`. -/
private theorem convBackwardInputAlignedAt_eq (dims : Shape.ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) :
    isConvBackwardInputAlignedAt stride padLow inputDilation dilation
        (t.extent (dims.kernel ⟨1, by omega⟩)) (t.extent (dims.kernel ⟨0, by omega⟩) / groups)
        (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups)
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
        (fun p => Shape.Coord.index c (dims.input p).val) (fun q => Shape.Coord.index k q.val) =
      dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c k :=
  rfl

/-- `convBackwardInputOutputIndexAt` at the indices of `c` and `k` is
`backwardInputOutputIndex`. -/
private theorem convBackwardInputOutputIndexAt_eq (dims : Shape.ConvDims s t r)
    (stride padLow inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat) (c : s.Coord)
    (k : (t.convBackwardInputWindow dims groups).Coord) :
    convBackwardInputOutputIndexAt stride padLow inputDilation dilation
        (t.extent (dims.kernel ⟨1, by omega⟩)) (t.extent (dims.kernel ⟨0, by omega⟩) / groups)
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
        (fun p => Shape.Coord.index c (dims.input p).val) (fun q => Shape.Coord.index k q.val) =
      dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups c
        k := by
  funext p
  rcases p with ⟨_ | _ | j, hp⟩ <;> rfl

/-- `convBackwardInputKernelIndexAt` at the indices of `c` and `k` is
`backwardInputKernelIndex`. -/
private theorem convBackwardInputKernelIndexAt_eq (dims : Shape.ConvDims s t r) (groups : Nat)
    (c : s.Coord) (k : (t.convBackwardInputWindow dims groups).Coord) :
    convBackwardInputKernelIndexAt (t.extent (dims.kernel ⟨1, by omega⟩))
        (t.extent (dims.kernel ⟨0, by omega⟩) / groups)
        (fun p => Shape.Coord.index c (dims.input p).val) (fun q => Shape.Coord.index k q.val) =
      dims.backwardInputKernelIndex groups c k := by
  funext p
  rcases p with ⟨_ | _ | j, hp⟩ <;> rfl

/-- `convBackwardInput` runs as `convBackwardInputFast`. -/
@[csimp] theorem convBackwardInput_eq_convBackwardInputFast :
    @convBackwardInput = @convBackwardInputFast := by
  funext α _ s t _ _ _ w r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid dy
  apply Tensor.ext
  intro c
  rw [convBackwardInput_apply]
  simp only [convBackwardInputFast, Tensor.get_ofCoordFn, Array.getD_eq_getD_getElem?,
      Array.getElem?_ofFn,
    Fin.is_lt, ↓reduceDIte, Option.getD_some, Fin.eta]
  congr 1
  funext acc i
  rw [getPositionsOrZero_eq_getFlatOrZero, getPositionsOrZero_eq_getFlatOrZero, ←
      convBackwardInputAlignedAt_eq,
    ← convBackwardInputOutputIndexAt_eq, ← convBackwardInputKernelIndexAt_eq]

/-- `Shape.ConvDims.backwardWeightAligned`, read from the indices `wi` of a kernel entry and `oi`
of a window cell by position. -/
def convBackwardWeightAlignedAt (stride padLow inputDilation dilation : Fin r → Nat)
    (wi : Fin (r + 2) → Nat) (oi : Fin (r + 1) → Nat) : Bool :=
  decide (∀ j : Fin r, padLow j ≤ oi j.succ * stride j + wi j.succ.succ * dilation j ∧
    (oi j.succ * stride j + wi j.succ.succ * dilation j - padLow j) % inputDilation j = 0)

/-- `Shape.ConvDims.backwardWeightInputIndex`, read from the indices `wi` of a kernel entry and `oi`
of a window cell by position, for `outPerGroup` output features in a group, `inner` input features
of the kernel, `outPerBatchGroup` output features in a batch group and `batchPerGroup` batch
entries in one. -/
def convBackwardWeightInputIndexAt (stride padLow inputDilation dilation : Fin r → Nat)
    (outPerGroup inner outPerBatchGroup batchPerGroup : Nat) (wi : Fin (r + 2) → Nat)
    (oi : Fin (r + 1) → Nat) : Fin (r + 2) → Nat
  | ⟨0, _⟩ => wi ⟨0, by omega⟩ / outPerBatchGroup * batchPerGroup + oi ⟨0, by omega⟩
  | ⟨1, _⟩ => wi ⟨0, by omega⟩ / outPerGroup * inner + wi ⟨1, by omega⟩
  | ⟨j + 2, h⟩ =>
      (oi ⟨j + 1, by omega⟩ * stride ⟨j, by omega⟩ + wi ⟨j + 2, h⟩ * dilation ⟨j, by omega⟩ -
        padLow ⟨j, by omega⟩) / inputDilation ⟨j, by omega⟩

/-- `Shape.ConvDims.backwardWeightOutputIndex`, read from the indices `wi` of a kernel entry and
`oi` of a window cell by position. -/
def convBackwardWeightOutputIndexAt (wi : Fin (r + 2) → Nat) (oi : Fin (r + 1) → Nat) :
    Fin (r + 2) → Nat
  | ⟨0, _⟩ => oi ⟨0, by omega⟩
  | ⟨1, _⟩ => wi ⟨0, by omega⟩
  | ⟨j + 2, _⟩ => oi ⟨j + 1, by omega⟩

/-- `convBackwardWeight` with the cotangent and window shapes, the axis tables and the indices of
every window cell computed once, each step reading the input and the cotangent at their row-major
offsets. -/
-- The definition reads no validity proof; it takes one to have the signature of
-- `convBackwardWeight` (`convBackwardWeight_eq_convBackwardWeightFast`).
@[nolint unusedArguments]
def convBackwardWeightFast [Add α] [Mul α] [Zero α] (x : Tensor α s) {r : Nat}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (_valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (dy : Tensor α (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)) :
    Tensor α t :=
  let out := s.conv t dims stride padLow padHigh inputDilation dilation batchGroups
  let window :=
    s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation batchGroups
  let cells : Array (Array Nat) := Array.ofFn fun i : Fin (Shape.size window) =>
    Array.ofFn fun q : Fin (r + 1) => Shape.Coord.index (Shape.Coord.unlinearize i) q.val
  let outExtents : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
    out.extent (dims.output stride padLow padHigh inputDilation dilation batchGroups p)
  let outStrides : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
    out.stride (dims.output stride padLow padHigh inputDilation dilation batchGroups p)
  let inputExtents : Array Nat := Array.ofFn fun p : Fin (r + 2) => s.extent (dims.input p)
  let inputStrides : Array Nat := Array.ofFn fun p : Fin (r + 2) => s.stride (dims.input p)
  let strideV := Array.ofFn stride
  let padLowV := Array.ofFn padLow
  let inputDilationV := Array.ofFn inputDilation
  let dilationV := Array.ofFn dilation
  let strideAt : Fin r → Nat := fun j => strideV.getD j 0
  let padLowAt : Fin r → Nat := fun j => padLowV.getD j 0
  let inputDilationAt : Fin r → Nat := fun j => inputDilationV.getD j 0
  let dilationAt : Fin r → Nat := fun j => dilationV.getD j 0
  let outExtentAt : Fin (r + 2) → Nat := fun p => outExtents.getD p 0
  let outStrideAt : Fin (r + 2) → Nat := fun p => outStrides.getD p 0
  let inputExtentAt : Fin (r + 2) → Nat := fun p => inputExtents.getD p 0
  let inputStrideAt : Fin (r + 2) → Nat := fun p => inputStrides.getD p 0
  let outPerGroup := t.extent (dims.kernel ⟨0, by omega⟩) / groups
  let inner := t.extent (dims.kernel ⟨1, by omega⟩)
  let outPerBatchGroup := t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups
  let batchPerGroup := s.extent (dims.input ⟨0, by omega⟩) / batchGroups
  Tensor.ofCoordFn fun w =>
    let wv : Array Nat := Array.ofFn fun p : Fin (r + 2) =>
      Shape.Coord.index w (dims.kernel p).val
    let wi : Fin (r + 2) → Nat := fun p => wv.getD p 0
    (List.finRange (Shape.size window)).foldl
      (fun acc (i : Fin (Shape.size window)) =>
        let ov := cells.getD i #[]
        let oi : Fin (r + 1) → Nat := fun q => ov.getD q 0
        acc +
          (if convBackwardWeightAlignedAt strideAt padLowAt inputDilationAt dilationAt wi oi then
            getFlatOrZero x inputExtentAt inputStrideAt
              (convBackwardWeightInputIndexAt strideAt padLowAt inputDilationAt dilationAt
                outPerGroup inner outPerBatchGroup batchPerGroup wi oi)
          else 0) *
            getFlatOrZero dy outExtentAt outStrideAt (convBackwardWeightOutputIndexAt wi oi))
      0

/-- `convBackwardWeightAlignedAt` at the indices of `w` and `o` is `backwardWeightAligned`. -/
private theorem convBackwardWeightAlignedAt_eq (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    convBackwardWeightAlignedAt stride padLow inputDilation dilation
        (fun p => Shape.Coord.index w (dims.kernel p).val) (fun q => Shape.Coord.index o q.val) =
      dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups w o :=
  rfl

/-- `convBackwardWeightInputIndexAt` at the indices of `w` and `o` is
`backwardWeightInputIndex`. -/
private theorem convBackwardWeightInputIndexAt_eq (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    convBackwardWeightInputIndexAt stride padLow inputDilation dilation
        (t.extent (dims.kernel ⟨0, by omega⟩) / groups) (t.extent (dims.kernel ⟨1, by omega⟩))
        (t.extent (dims.kernel ⟨0, by omega⟩) / batchGroups)
        (s.extent (dims.input ⟨0, by omega⟩) / batchGroups)
        (fun p => Shape.Coord.index w (dims.kernel p).val) (fun q => Shape.Coord.index o q.val) =
      dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups batchGroups
        w o := by
  funext p
  rcases p with ⟨_ | _ | j, hp⟩ <;> rfl

/-- `convBackwardWeightOutputIndexAt` at the indices of `w` and `o` is
`backwardWeightOutputIndex`. -/
private theorem convBackwardWeightOutputIndexAt_eq (dims : Shape.ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) (w : t.Coord)
    (o : (s.convBackwardWeightWindow t dims stride padLow padHigh inputDilation dilation
      batchGroups).Coord) :
    convBackwardWeightOutputIndexAt (fun p => Shape.Coord.index w (dims.kernel p).val)
        (fun q => Shape.Coord.index o q.val) =
      dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation batchGroups w
        o := by
  funext p
  rcases p with ⟨_ | _ | j, hp⟩ <;> rfl

/-- `convBackwardWeight` runs as `convBackwardWeightFast`. -/
@[csimp] theorem convBackwardWeight_eq_convBackwardWeightFast :
    @convBackwardWeight = @convBackwardWeightFast := by
  funext α _ s t _ _ _ x r dims stride padLow padHigh inputDilation dilation groups batchGroups
    valid dy
  apply Tensor.ext
  intro w
  rw [convBackwardWeight_apply]
  simp only [convBackwardWeightFast, Tensor.get_ofCoordFn, Array.getD_eq_getD_getElem?,
      Array.getElem?_ofFn,
    Fin.is_lt, ↓reduceDIte, Option.getD_some, Fin.eta]
  congr 1
  funext acc i
  rw [getPositionsOrZero_eq_getFlatOrZero, getPositionsOrZero_eq_getFlatOrZero, ←
      convBackwardWeightAlignedAt_eq,
    ← convBackwardWeightInputIndexAt_eq, ← convBackwardWeightOutputIndexAt_eq]

end ConvFast

/-! ## Reading adaptive pools -/

section AdaptiveReads

variable {outputSize : Fin s.rank → Nat}

/-- `adaptivePoolInput` is the input entry at `adaptivePoolSource`, or zero outside the input. -/
theorem adaptivePoolInput_def [Zero α] (x : Tensor α s) (o : (s.adaptivePool outputSize).Coord)
    (k : (adaptivePoolBin o).Coord) :
    adaptivePoolInput x o k =
      match adaptivePoolSource o k with
      | none => 0
      | some c => x c :=
  rfl

variable [Context α] (x : Tensor α s) (o : (s.adaptivePool outputSize).Coord)

/-- In the left fold, an entry of an adaptive sum pool adds its bin to zero in row-major order. -/
theorem adaptivePool_sum_apply :
    (adaptivePool .sum x outputSize) o =
      (List.finRange (Shape.size (adaptivePoolBin o))).foldl
        (fun acc i => acc + adaptivePoolInput x o (Shape.Coord.unlinearize i)) 0 :=
  Tensor.get_ofCoordFn _ o

/-- In the left fold, an entry of an adaptive average pool divides the sum of its bin once by its
number of cells. -/
theorem adaptivePool_avg_apply (countIncludePad : Bool) :
    (adaptivePool (.avg countIncludePad) x outputSize) o =
      Algebraic.divNat ((List.finRange (Shape.size (adaptivePoolBin o))).foldl
          (fun acc i => acc + adaptivePoolInput x o (Shape.Coord.unlinearize i)) 0)
        (Shape.size (adaptivePoolBin o)) :=
  Tensor.get_ofCoordFn _ o

/-- An entry of an adaptive maximum pool reads the input at the coordinate `adaptivePoolIndices`
selects, in every order. -/
theorem adaptivePool_max_apply (order : ReduceOrder := .leftFold) :
    adaptivePool .max x outputSize order o =
      match adaptivePoolIndices true x outputSize o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

/-- An entry of an adaptive minimum pool reads the input at the coordinate `adaptivePoolIndices`
selects, in every order. -/
theorem adaptivePool_min_apply (order : ReduceOrder := .leftFold) :
    adaptivePool .min x outputSize order o =
      match adaptivePoolIndices false x outputSize o with
      | none => 0
      | some c => x c :=
  Tensor.get_ofCoordFn _ o

end AdaptiveReads

end TorchLean.Tensor

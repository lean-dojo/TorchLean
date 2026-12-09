/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Conv.Enclosure
public import TorchLean.Verify.CROWN.FlatBox.Matmul
public import TorchLean.Tensor.Layers.Conv.Window

/-!
# The interval convolution on flat boxes

`FlatBox.conv?` reads a flat box at the input shape `(N, inC, inSpatial...)` of a convolution in
PyTorch's layout and runs `IBP.conv` on it, with the kernel in PyTorch's layout
`(outC, inC / groups, k...)`. At `d = 2` this is the `weight` shape of `torch.nn.Conv2d` (PyTorch
2.8 docs), `(out_channels, in_channels/groups, kernel_size[0], kernel_size[1])`.

At a lawful scalar and any geometry, valid or not, `CROWN.IBP.conv_sound_forwardWith` states that
the box of `IBP.conv` encloses the real convolution `Conv.forwardWith` with left-fold entries
(`ConvSchedule.leftFold.entry`), with the kernel and bias read through `toReal`, and
`FlatBox.conv?_encloses_forwardWith` gives the same enclosure for `FlatBox.conv?`. At a valid
geometry (`Conv.Valid`) that convolution is `Conv.forward`, the forward value of `Op.conv`, and
`CROWN.IBP.conv_sound` and `FlatBox.conv?_encloses` state the enclosure for it. Each is stated over
the one batch axis `N`, and the derivative over any leading shape
(`Conv.fderiv_mapLeading_forwardWith_input`).
-/

public section

namespace TorchLean

open Conv Tensor

variable {α : Type} [Storage α] [Context α] [CROWN.BoundOps α]

namespace CROWN

/-- Interval box of a grouped convolution in PyTorch's layout with kernel `K` and bias `b` over a
batch axis of `N`: the flat box is read at shape `(N, inC, inSpatial...)`, `IBP.conv` runs on it,
and its box is flattened. Returns `none` unless the box has the input's size. -/
@[expose] def FlatBox.conv? {d inC outC : Nat}
    (kernel stride padLow padHigh dilation inSpatial : Tensor Nat [d]) (groups N : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (b : Tensor α [outC])
    (X : FlatBox α) : Option (FlatBox α) :=
  if h : X.dim = Shape.size (N :: inC :: inSpatial.toArray.toList) then
    let yBox := IBP.conv (inSpatial := inSpatial) (stride := stride) (padding := padLow) groups K b
      dilation padHigh
      { lo := Tensor.unflattenVector X.dim X.box.lo h, hi :=
                                                         Tensor.unflattenVector X.dim X.box.hi h }
    some ⟨_, Tensor.reshape yBox.lo [_] (Shape.size_vector _).symm,
           Tensor.reshape yBox.hi [_] (Shape.size_vector _).symm⟩
  else none

/-- `FlatBox.conv?` depends on its geometry only through the entries of each vector. -/
theorem FlatBox.conv?_congr {d d' inC outC : Nat} (hd : d = d')
    {kernel stride padLow padHigh dilation inSpatial : Tensor Nat [d]}
    {kernel' stride' padLow' padHigh' dilation' inSpatial' : Tensor Nat [d']}
    (hk : kernel.toArray.toList = kernel'.toArray.toList)
    (hs : stride.toArray.toList = stride'.toArray.toList)
    (hl : padLow.toArray.toList = padLow'.toArray.toList)
    (hh : padHigh.toArray.toList = padHigh'.toArray.toList)
    (hdil : dilation.toArray.toList = dilation'.toArray.toList)
    (hsp : inSpatial.toArray.toList = inSpatial'.toArray.toList) (groups N : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (b : Tensor α [outC])
    (X : FlatBox α) :
    FlatBox.conv? kernel stride padLow padHigh dilation inSpatial groups N K b X =
      FlatBox.conv? kernel' stride' padLow' padHigh' dilation' inSpatial' groups N
        (Tensor.castShape K (by rw [hk]) :
          Tensor α (outC :: inC / groups :: kernel'.toArray.toList)) b X := by
  subst hd
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hk)
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hs)
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hl)
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hh)
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hdil)
  obtain rfl := Tensor.toArray_injective (Array.toList_inj.mp hsp)
  rfl

namespace Directed

open CROWN.Interval (mul_encloses)
open LawfulBoundOps (toReal_minimum toReal_maximum)

noncomputable section

open Tensor (unflattenVector)

variable [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Read each endpoint of a shaped box as a real number through `toReal`. -/
@[expose] def realBox {s : Shape} (box : Box α s) : Box ℝ s :=
  ⟨Tensor.map value box.lo, Tensor.map value box.hi⟩

/-- Reading endpoints as reals commutes with `getAtOrZero`, including at out-of-range indices,
which read zero. -/
theorem getAtOrZero_map_toReal {s : Shape} (tensor : Tensor α s) (indices : List Nat) :
    getAtOrZero (Tensor.map value tensor) indices = value (getAtOrZero tensor indices) := by
  induction s generalizing indices with
  | scalar =>
    cases indices <;> simp [LawfulBoundOps.toReal_zero]
  | dim n rest ih =>
    cases indices with
    | nil => simp [LawfulBoundOps.toReal_zero]
    | cons i indices =>
      by_cases hi : i < n
      · simpa only [getAtOrZero_stackLeading_cons, hi, ↓reduceDIte, Tensor.unstack_map] using
          ih (tensor.unstack ⟨i, hi⟩) indices
      · simp [hi, LawfulBoundOps.toReal_zero]

/-- Interpretation commutes with reading a coordinate. -/
theorem map_value_apply {dims : List Nat}
    (tensor : Tensor α dims) (index : Shape.Coord dims) :
    (Tensor.map value tensor) index = value (tensor index) :=
  Tensor.map_apply value tensor index

private theorem weight_mul_encloses {lo hi weight : α} {x : ℝ}
    (hl : value lo ≤ x) (hu : x ≤ value hi) :
    value (Context.minimum (BoundOps.mulDown weight lo) (BoundOps.mulDown weight hi)) ≤
        x * value weight ∧
      x * value weight ≤
        value (Context.maximum (BoundOps.mulUp weight lo) (BoundOps.mulUp weight hi)) := by
  have h := mul_encloses (al := weight) (au := weight)
    ⟨le_rfl, le_rfl⟩ ⟨hl, hu⟩
  simp only [LawfulBoundOps.Contains, Interval.mul, toReal_minimum, toReal_maximum, min_self,
    max_self] at h
  rw [toReal_minimum, toReal_maximum, mul_comm x]
  exact h

end
end Directed

section
noncomputable section
open TorchLean.CROWN.Directed
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open Tensor (unflattenVector)
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- At any geometry, valid or not, if the real reading of `box` contains `input`, then the real
reading of the `IBP.conv` box contains `Conv.forwardWith` of `input` with left-fold entries
(`ConvSchedule.leftFold.entry`), with the kernel and bias read through `toReal`. The enclosure is
stated at the shape `(N, inC, inSpatial...)` with one batch axis `N`, not over a leading shape of
several axes or none, while the derivative of the convolution in its input is stated over any
leading shape in front of that axis (`Conv.fderiv_mapLeading_forwardWith_input`). -/
theorem IBP.conv_sound_forwardWith
    {N d inC outC : Nat} {kernel stride padding inSpatial : Tensor Nat [d]}
    (dilation paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (b : Tensor α [outC])
    (box : Box α (N :: inC :: inSpatial.toArray.toList))
    (input : Tensor ℝ (N :: inC :: inSpatial.toArray.toList))
    (hx : Box.Contains (realBox box) input) :
    Box.Contains (realBox (IBP.conv groups K b dilation paddingAfter box))
      (Conv.forwardWith (stride := stride) padding paddingAfter h groups
        ConvSchedule.leftFold.entry (Tensor.map value K) (Tensor.map value b) input) := by
  apply Box.contains_iff_apply.mpr
  rintro ⟨n, outChannel, outIndex⟩
  rw [Conv.forwardWith_apply]
  have hn : Box.Contains (realBox ⟨box.lo.unstack n, box.hi.unstack n⟩) (input.unstack n) := by
    simpa only [realBox, Tensor.unstack_map] using hx n
  simp only [realBox, map_value_apply, IBP.conv, Tensor.stackLeading_apply,
    Tensor.get_ofCoordFn, Bool.false_eq_true, ↓reduceIte, getAtOrZero_map_toReal]
  constructor
  · apply (LawfulBoundOps.addDown_le _ _).trans
    apply add_le_add_left
    apply List.foldl_rel (r := fun a b => value a ≤ b)
      (by simp [LawfulBoundOps.toReal_zero])
    intro localChannel _ lo exactValue hacc
    apply foldlIndices_rel (fun a b => value a ≤ b) _ _ hacc
    intro lo exactValue kernelIndex hacc
    cases hindex : dilatedInputIndex? (Shape.Coord.toList
        (outSpatialDilated inSpatial kernel stride dilation padding paddingAfter).toArray.toList
        outIndex) kernelIndex stride.toArray.toList dilation.toArray.toList
            padding.toArray.toList with
    | none => simpa [hindex] using hacc
    | some inputIndex =>
      have hc := Box.Contains.getAtOrZero hn
        (((outChannel.val / (outC / groups)) * (inC / groups) + localChannel.val) :: inputIndex)
      simp only [realBox, getAtOrZero_map_toReal] at hc
      simpa only [hindex, getAtOrZero_map_toReal] using
        (LawfulBoundOps.addDown_le _ _).trans
          (add_le_add hacc (weight_mul_encloses
            (weight := getAtOrZero K (outChannel.val :: localChannel.val :: kernelIndex))
              hc.1 hc.2).1)
  · apply le_trans _ (LawfulBoundOps.le_addUp _ _)
    apply add_le_add_left
    apply List.foldl_rel (r := fun a b => a ≤ value b)
      (by simp [LawfulBoundOps.toReal_zero])
    intro localChannel _ exactValue hi hacc
    apply foldlIndices_rel (fun a b => a ≤ value b) _ _ hacc
    intro exactValue hi kernelIndex hacc
    cases hindex : dilatedInputIndex? (Shape.Coord.toList
        (outSpatialDilated inSpatial kernel stride dilation padding paddingAfter).toArray.toList
        outIndex) kernelIndex stride.toArray.toList dilation.toArray.toList
            padding.toArray.toList with
    | none => simpa [hindex] using hacc
    | some inputIndex =>
      have hc := Box.Contains.getAtOrZero hn
        (((outChannel.val / (outC / groups)) * (inC / groups) + localChannel.val) :: inputIndex)
      simp only [realBox, getAtOrZero_map_toReal] at hc
      simpa only [hindex, getAtOrZero_map_toReal] using
        (add_le_add hacc (weight_mul_encloses
          (weight := getAtOrZero K (outChannel.val :: localChannel.val :: kernelIndex))
            hc.1 hc.2).2).trans
          (LawfulBoundOps.le_addUp _ _)

/-- At a valid geometry (`Conv.Valid`), if the real reading of `box` contains `input`, then the
real reading of the `IBP.conv` box contains `Conv.forward` of `input`, the forward value of
`Op.conv` in PyTorch's layout, with the kernel and bias read through `toReal`
(`IBP.conv_sound_forwardWith`). -/
theorem IBP.conv_sound
    {N d inC outC : Nat} {kernel stride padding inSpatial : Tensor Nat [d]}
    (dilation paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (valid : Conv.Valid N inC outC groups kernel stride dilation inSpatial)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (b : Tensor α [outC])
    (box : Box α (N :: inC :: inSpatial.toArray.toList))
    (input : Tensor ℝ (N :: inC :: inSpatial.toArray.toList))
    (hx : Box.Contains (realBox box) input) :
    Box.Contains (realBox (IBP.conv groups K b dilation paddingAfter box))
      (Conv.forward padding paddingAfter h groups valid (Tensor.map value K) (Tensor.map value b)
        input) :=
  IBP.conv_sound_forwardWith dilation paddingAfter h groups K b box input hx

end
end

namespace Directed
open CROWN.Interval (mul_encloses)
open LawfulBoundOps (toReal_minimum toReal_maximum)
noncomputable section
open Tensor (unflattenVector)
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- Interpreting endpoints commutes with flattening a shaped box. -/
theorem realBox_flatten {s : Shape} (box : Box α s) :
    realBox (Box.flatten box) = Box.flatten (realBox box) := by
  simp only [realBox, Box.flatten, Tensor.map_reshape]

/-- A shaped enclosure gives the corresponding row enclosure after flattening. -/
theorem rowEncloses_flatten {s : Shape} {box : Box α s} {input : Tensor ℝ s}
    (h : Box.Contains (realBox box) input) :
    RowEncloses
      ⟨s.size, Tensor.reshape box.lo [_] (Shape.size_vector _).symm,
          Tensor.reshape box.hi [_] (Shape.size_vector _).symm⟩ s.size
      (fun i => getAtOrZero (Tensor.reshape input [_] (Shape.size_vector _).symm) [i]) := by
  have hf := Box.contains_flatten_iff.mpr h
  rw [← realBox_flatten] at hf
  rw [rowEncloses_iff]
  intro i
  simpa only [realBox, Box.flatten, Box.Contains, Tensor.unstack_map, Tensor.getScalar,
    Tensor.item_map, Tensor.map_apply, Tensor.item, Tensor.unstack_apply,
    Tensor.getAtOrZero_eq_getScalar] using hf i

/-- If a flat box of width `s.size` encloses `f`, then the real reading of the box read back at
shape `s` contains `f` reshaped to `s`. -/
theorem realBox_contains_unflattenVector {s : Shape} {box : FlatBox α} {n : Nat}
    {f : Nat → ℝ} (hdim : box.dim = s.size)
    (hn : n = s.size) (h : RowEncloses box n f) :
    Box.Contains
      (realBox
        ⟨unflattenVector box.dim box.box.lo hdim, unflattenVector box.dim box.box.hi hdim⟩)
      (Tensor.reshape (pointVector s.size f) s (Shape.size_vector _)) := by
  rcases box with ⟨d, lo, hi⟩
  change d = s.size at hdim
  subst d n
  apply Box.contains_flatten_iff.mp
  rw [← realBox_flatten]
  simp only [Box.flatten, unflattenVector, castShape_self, reshape_reshape_self]
  intro i
  simp only [realBox, Box.Contains, Tensor.unstack_map, Tensor.map_apply, Tensor.item,
    Tensor.unstack_apply]
  change value (lo.getScalar i) ≤ (pointVector s.size f).getScalar i ∧
    (pointVector s.size f).getScalar i ≤ value (hi.getScalar i)
  simpa only [pointVector, Tensor.getAtOrZero_eq_getScalar, Tensor.getScalar_ofFn] using h.2 i

end
end Directed

namespace FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open CROWN.Interval (mul_encloses)
open TorchLean.CROWN.LawfulBoundOps (toReal_minimum toReal_maximum)
open Tensor (unflattenVector)
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- At a lawful scalar and any geometry, valid or not, if `FlatBox.conv?` returns `B` on a box `X`
that encloses the flattening of `x`, then `B` encloses the flattening of `Conv.forwardWith` of `x`
with left-fold entries, with the kernel `K` and the bias `b` read through `toReal`. -/
theorem conv?_encloses_forwardWith {N d inC outC : Nat}
    {kernel stride padLow padHigh dilation inSpatial : Tensor Nat [d]}
    (hlen : kernel.toArray.toList.length = inSpatial.toArray.toList.length) {groups : Nat}
    {K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)} {b : Tensor α [outC]}
    {X B : FlatBox α}
    (hB : FlatBox.conv? kernel stride padLow padHigh dilation inSpatial groups N K b X = some B)
    (x : Tensor ℝ (N :: inC :: inSpatial.toArray.toList))
    (hX : RowEncloses X (Shape.size (N :: inC :: inSpatial.toArray.toList))
      fun i => getAtOrZero (Tensor.reshape x [_] (Shape.size_vector _).symm) [i]) :
    RowEncloses B (Shape.size (N :: outC ::
        (outSpatialDilated inSpatial kernel stride dilation padLow padHigh).toArray.toList))
      fun i => getAtOrZero (Tensor.reshape (Conv.forwardWith (stride := stride)
        (dilation := dilation) padLow padHigh hlen groups ConvSchedule.leftFold.entry
        (Tensor.map value K) (Tensor.map value b) x) [_] (Shape.size_vector _).symm) [i] := by
  unfold FlatBox.conv? at hB
  obtain ⟨h, hB⟩ := Option.dite_none_right_eq_some.mp hB
  obtain rfl := Option.some.inj hB
  have hx := realBox_contains_unflattenVector h rfl hX
  rw [pointVector_getAtOrZero, reshape_reshape_self] at hx
  exact rowEncloses_flatten (IBP.conv_sound_forwardWith dilation padHigh hlen groups K b _ x hx)

/-- At a lawful scalar and a valid geometry (`Conv.Valid`), if `FlatBox.conv?` returns `B` on a
box `X` that encloses the flattening of `x`, then `B` encloses the flattening of `Conv.forward` of
`x`, the forward value of `Op.conv` in PyTorch's layout, with the kernel `K` and the bias `b` read
through `toReal` (`FlatBox.conv?_encloses_forwardWith`). -/
theorem conv?_encloses {N d inC outC : Nat}
    {kernel stride padLow padHigh dilation inSpatial : Tensor Nat [d]}
    (hlen : kernel.toArray.toList.length = inSpatial.toArray.toList.length) {groups : Nat}
    (valid : Conv.Valid N inC outC groups kernel stride dilation inSpatial)
    {K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)} {b : Tensor α [outC]}
    {X B : FlatBox α}
    (hB : FlatBox.conv? kernel stride padLow padHigh dilation inSpatial groups N K b X = some B)
    (x : Tensor ℝ (N :: inC :: inSpatial.toArray.toList))
    (hX : RowEncloses X (Shape.size (N :: inC :: inSpatial.toArray.toList))
      fun i => getAtOrZero (Tensor.reshape x [_] (Shape.size_vector _).symm) [i]) :
    RowEncloses B (Shape.size (N :: outC ::
        (outSpatialDilated inSpatial kernel stride dilation padLow padHigh).toArray.toList))
      fun i => getAtOrZero (Tensor.reshape (Conv.forward padLow padHigh hlen groups valid
        (Tensor.map value K) (Tensor.map value b) x) [_] (Shape.size_vector _).symm) [i] :=
  conv?_encloses_forwardWith hlen hB x hX

end
end FlatBox

end CROWN

end TorchLean

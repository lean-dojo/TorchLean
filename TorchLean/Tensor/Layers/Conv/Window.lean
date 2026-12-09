/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window.PoolLeading
public import TorchLean.Tensor.Layers.Conv
public import TorchLean.Tensor.Layers.Pooling

/-!
# Channels-first convolution and spatial pooling as general window operators

`Conv.forwardWith` is the convolution in PyTorch's layout at any geometry, valid or not:
`TorchLean.Tensor.convWith` with `groups` feature groups, kernel `(outC, inC / groups, k...)` and an
entry of the window and kernel rows, plus the bias broadcast along the output channels.
`Conv.forward`, the value `Op.conv` computes, is the same with `TorchLean.Tensor.conv` at a valid
geometry (`Conv.Valid`), which is `Conv.forwardWith` with the entry of the left fold
(`Conv.forward_eq_forwardWith`). `Conv.forwardWith_apply` expresses an entry of the left fold at
batch index `n`, at any geometry, as a fold over the input channels of the output channel's group
and the kernel coordinates in row-major order, of slice `n` of the input read at the dilated index
through runtime index lists (`dilatedInputIndex?`, zero at a padding hole) times the kernel entry,
plus the bias. `Conv.forward_apply` is its case at a valid geometry. The CROWN convolution bounds
read their entries through it. `TorchLean.Tensor.convWith` reads only slice `n` of the input at an
output coordinate with batch index `n` (`TorchLean.Tensor.convWith_channelsFirst_unstack`), and with
a batch axis of one its left fold reads the same window cells in the same order as the fold, with
the same zero times the kernel entry at a padding hole, through typed coordinates.
`Shape.conv_channelsFirst` is the shape equation of the channels-first convolution for a batch axis
of any extent with a layer's window, `Shape.conv_channelsFirst_dilated` its case at the window of
the geometry vectors of `Conv.forward`, and `Shape.convTranspose_channelsFirst` the one of the
transposed convolution with a layer's window.

`TorchLean.Tensor.pool (.avg true)` over a spatial tensor with the window of a pooling layer (a
`Shape.Window` over the spatial axes, cast to the rank of the spatial shape by `Shape.Window.cast`)
in floor mode divides by the number of kernel cells, since every window cell lies in the padded
input (`poolCount_true_spatial`). `pool_spatial` gives the output shape of such a pool, in either
mode, as `Shape.Window.poolOutputSpatial`, and `pool_channelsFirst` gives it for the spatial axes of
a channels-first tensor, the channel axis kept by the unit window.
-/

@[expose] public section

open TorchLean.Conv TorchLean.Tensor TorchLean.Shape
open TorchLean.Shape (rank rank_cons rank_eq_length)

namespace TorchLean.Shape

/-- A dilated extent with unit dilation is the extent. -/
theorem dilatedKernelExtent_one (n : Nat) : Shape.dilatedKernelExtent n 1 = n := by
  unfold Shape.dilatedKernelExtent
  split_ifs with h
  · omega
  · omega

end TorchLean.Shape

namespace TorchLean

/-- Entry `i` of the row-major list of a vector is its scalar at `i`. -/
theorem Tensor.getElem_toArray_toList {α : Type} [Storage α] {d : Nat}
    (t : Tensor α [d]) (i : Fin d) :
    t.toArray.toList[i.val]'(by simp [Tensor.toArray_size, Shape.size]) =
      t.getScalar i := by
  rw [Array.getElem_toList]
  have hj : i.val < Shape.size [d] := by simp [Shape.size]
  rw [Tensor.toArray_getFlat t ⟨i.val, hj⟩, Tensor.getFlat_eq_get, getScalar_eq_apply]
  congr 1
  apply Prod.ext
  · apply Fin.ext
    simp [Coord.unlinearize_eq_unlinearizeFast, Coord.unlinearizeFast]
  · rfl

/-- Entry `a` of the row-major array of a vector is its scalar at `a`. -/
theorem Tensor.getElem_toArray {α : Type} [Storage α] {d : Nat} (t : Tensor α [d]) (a : Nat)
    (h : a < t.toArray.size) :
    t.toArray[a] =
      t.getScalar ⟨a, by simpa [Tensor.toArray_size, Shape.size] using h⟩ := by
  rw [← Array.getElem_toList]
  exact getElem_toArray_toList t ⟨a, _⟩

/-- The row-major list of a vector has its length. -/
theorem Tensor.length_toArray_toList {α : Type} [Storage α] {d : Nat} (t : Tensor α [d]) :
    t.toArray.toList.length = d := by
  simp [Tensor.toArray_size, Shape.size]

/-- Pooling a spatial tensor with the window of a pooling layer has the spatial output shape of
`Shape.Window.poolOutputSpatial`. -/
theorem Shape.pool_spatial {d : Nat} (window : Shape.Window d)
    (inSpatial : Tensor Nat [d]) (ceilMode : Bool) (h : Shape.rank inSpatial.toArray.toList = d) :
    Shape.pool inSpatial.toArray.toList (window.cast h) ceilMode =
      (window.poolOutputSpatial inSpatial ceilMode).toArray.toList := by
  apply List.ext_getElem
  · simp [Shape.pool, Shape.rank_eq_length]
  · intro a h₁ h₂
    have ha : a < d := by simpa using h₂
    simp only [Shape.pool, List.getElem_ofFn, Shape.extent, Shape.Window.cast]
    rw [Tensor.getElem_toArray_toList (window.poolOutputSpatial inSpatial ceilMode) ⟨a, ha⟩]
    simp [Shape.Window.poolOutputSpatial, Tensor.getElem_toArray]

/-- Convolving an input with a batch axis of `n` in PyTorch's layout with the window of a
convolution layer, with any kernel input-feature extent, gives the batch axis, the output channels
and the spatial shape of `Shape.Window.convOutputSpatial`. -/
theorem Shape.conv_channelsFirst {n d inC outC I : Nat} (window : Shape.Window d)
    (inSpatial : Tensor Nat [d]) :
    Shape.conv (n :: inC :: inSpatial.toArray.toList) (outC :: I :: List.ofFn window.kernel)
        (Shape.ConvDims.channelsFirst (by simp))
        (fun j => window.stride (Fin.cast (by simp) j))
        (fun j => window.padLow (Fin.cast (by simp) j))
        (fun j => window.padHigh (Fin.cast (by simp) j)) (fun _ => 1)
        (fun j => window.dilation (Fin.cast (by simp) j)) 1 =
      n :: outC :: (window.convOutputSpatial inSpatial).toArray.toList := by
  apply List.ext_getElem
  · simp [Shape.conv, Shape.rank_eq_length]
  · intro j h₁ h₂
    simp only [Shape.conv, List.getElem_ofFn, Shape.ConvDims.channelsFirst, finCongr_symm,
      finCongr_apply_mk]
    match j with
    | 0 =>
        simp only [Shape.convExtent, Shape.extent, Nat.div_one]
        rfl
    | 1 =>
        simp only [Shape.convExtent, Shape.extent]
        rfl
    | j + 2 =>
        have hj : j < d := by simp at h₂; omega
        simp only [Shape.convExtent, Shape.extent, List.getElem_cons_succ, Fin.cast_mk,
          Shape.dilatedKernelExtent_one]
        rw [Tensor.getElem_toArray_toList (window.convOutputSpatial inSpatial) ⟨j, hj⟩]
        simp only [Shape.Window.convOutputSpatial, Tensor.getScalar_ofFn]
        congr 1
        · exact Tensor.getElem_toArray_toList inSpatial ⟨j, hj⟩
        · exact List.getElem_ofFn (by simpa using hj)

/-- Convolving an input with a batch axis of `n` in PyTorch's layout, with any kernel input-feature
extent, gives the batch axis, the output channels and the spatial shape of
`outSpatialDilated`. It is `Shape.conv_channelsFirst` at the window of the vectors, whose kernel
list `kernel.toArray.toList` is `List.ofFn kernel.getScalar`. -/
theorem Shape.conv_channelsFirst_dilated {n d inC outC I : Nat}
    (inSpatial kernel stride dilation paddingBefore paddingAfter : Tensor Nat [d]) :
    Shape.conv (n :: inC :: inSpatial.toArray.toList) (outC :: I :: kernel.toArray.toList)
        (Shape.ConvDims.channelsFirst (by simp))
        (fun j => stride.getScalar (Fin.cast (by simp) j))
        (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
        (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
        (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1 =
      n :: outC :: (outSpatialDilated inSpatial kernel stride dilation paddingBefore
        paddingAfter).toArray.toList := by
  -- The dimension numbers' proof reads the length of the kernel list, so the list is generalized
  -- before it is rewritten to `List.ofFn kernel.getScalar`.
  suffices ∀ (K : List Nat) (h : K.length = inSpatial.toArray.toList.length),
      K = List.ofFn kernel.getScalar →
      Shape.conv (n :: inC :: inSpatial.toArray.toList) (outC :: I :: K)
          (Shape.ConvDims.channelsFirst h)
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1 =
        n :: outC :: (outSpatialDilated inSpatial kernel stride dilation paddingBefore
          paddingAfter).toArray.toList from
    this _ _ (List.ext_getElem (by simp) fun j _ h =>
      (Tensor.getElem_toArray_toList kernel ⟨j, by simpa using h⟩).trans (List.getElem_ofFn h).symm)
  rintro K h rfl
  exact conv_channelsFirst
    { kernel := kernel.getScalar, stride := stride.getScalar, padLow := paddingBefore.getScalar,
      padHigh := paddingAfter.getScalar, dilation := dilation.getScalar } inSpatial

/-- A transposed convolution in PyTorch's layout `(inC, kernelOut, kernel...)`, with the kernel's
two feature axes exchanged and the geometry of a layer's window, keeps the batch axis `n` of its
input. Its other axes are `groups * kernelOut` output channels and the spatial shape of
`Shape.Window.transposedOutputSpatial`. -/
theorem Shape.convTranspose_channelsFirst {n d inC kernelOut : Nat} (groups : Nat)
    (window : Shape.Window d) (inSpatial : Tensor Nat [d]) (outputPadding : Fin d → Nat) :
    Shape.convTranspose (n :: inC :: inSpatial.toArray.toList)
    (inC :: kernelOut :: List.ofFn window.kernel)
        (Shape.ConvDims.channelsFirst (by simp)).swapKernel
        (fun j => window.stride (Fin.cast (by simp) j))
        (fun j => window.padLow (Fin.cast (by simp) j))
        (fun j => window.padHigh (Fin.cast (by simp) j))
        (fun j => outputPadding (Fin.cast (by simp) j))
        (fun j => window.dilation (Fin.cast (by simp) j)) groups =
      n :: groups * kernelOut ::
        (window.transposedOutputSpatial inSpatial outputPadding).toArray.toList := by
  apply List.ext_getElem
  · simp [Shape.convTranspose, Shape.rank_eq_length]
  · intro j h₁ h₂
    simp only [Shape.convTranspose, List.getElem_ofFn, Shape.ConvDims.swapKernel,
      Shape.ConvDims.channelsFirst, finCongr_symm, finCongr_apply_mk]
    match j with
    | 0 =>
        simp only [Shape.convTransposeExtent, Shape.extent]
        rfl
    | 1 =>
        simp only [Shape.convTransposeExtent, Shape.extent]
        rfl
    | j + 2 =>
        have hj : j < d := by simp at h₂; omega
        simp only [Shape.convTransposeExtent, Shape.extent, List.getElem_cons_succ, Fin.cast_mk]
        rw [Tensor.getElem_toArray_toList (window.transposedOutputSpatial inSpatial outputPadding)
          ⟨j, hj⟩]
        simp only [Shape.Window.transposedOutputSpatial, Tensor.getScalar_ofFn]
        congr 1
        · exact Tensor.getElem_toArray_toList inSpatial ⟨j, hj⟩
        · rw [Equiv.trans_apply, Equiv.swap_apply_of_ne_of_ne
            (Fin.ne_of_val_ne (show j + 2 ≠ 0 by omega))
            (Fin.ne_of_val_ne (show j + 2 ≠ 1 by omega))]
          exact List.getElem_ofFn (by simpa using hj)

namespace Conv

/-- The window positions `out * stride + window` of `dilatedInputIndex?`, axis by axis. -/
private def windowPositions (o w s : List Nat) : List Nat :=
  List.zipWith (· + ·) (List.zipWith (· * ·) o s) w

/-- `dilatedInputIndex?` finds an input index list exactly when no window position
`out * stride + kernel * dilation` lies in the low padding, and the list is then the positions
less the padding. -/
private theorem dilatedInputIndex?_eq {o k s dil p : List Nat} (hk : k.length = o.length)
    (hd : dil.length = o.length) (hs : s.length = o.length) (hp : p.length = o.length) :
    dilatedInputIndex? o k s dil p =
      if (List.zipWith (fun a b => decide (a ≤ b)) p
          (windowPositions o (List.zipWith (· * ·) k dil) s)).all id then
        some (List.zipWith (· - ·) (windowPositions o (List.zipWith (· * ·) k dil) s) p)
      else none := by
  induction o generalizing k s dil p with
  | nil =>
      cases k <;> cases dil <;> cases s <;> cases p <;>
        simp_all [dilatedInputIndex?, windowPositions]
  | cons oo os ih =>
      cases k with
      | nil => simp at hk
      | cons kk ks =>
          cases dil with
          | nil => simp at hd
          | cons dd ds =>
              cases s with
              | nil => simp at hs
              | cons ss sss =>
                  cases p with
                  | nil => simp at hp
                  | cons pp ps =>
                      simp only [List.length_cons, Nat.add_right_cancel_iff] at hk hd hs hp
                      simp only [dilatedInputIndex?, windowPositions, List.zipWith_cons_cons,
                        List.all_cons]
                      rw [ih hk hd hs hp]
                      simp only [windowPositions]
                      by_cases hq : oo * ss + kk * dd < pp
                      · simp [hq, Nat.not_le.mpr hq]
                      · simp only [hq, dite_false, Nat.not_lt.mp hq, decide_true, id,
                          Bool.true_and]
                        by_cases hall : (List.zipWith (fun a b => decide (a ≤ b)) ps
                            (List.zipWith (· + ·) (List.zipWith (· * ·) os sss)
                              (List.zipWith (· * ·) ks ds))).all id = true
                        · simp [hall]
                        · simp [hall]

/-- A valid geometry of a convolution in PyTorch's layout over a batch axis of `n` with kernel
`(outC, inC / groups, k...)`: `Shape.ConvDims.Valid` at `Shape.ConvDims.channelsFirst`, unit input
dilation and one batch group. So every kernel extent, stride and dilation is positive, and
`groups` is positive and divides both `outC` and `inC`. -/
abbrev Valid (n : Nat) {d : Nat} (inC outC groups : Nat) (kernel stride dilation inSpatial :
    Tensor Nat [d]) : Prop :=
  (Shape.ConvDims.channelsFirst (n := n) (c := inC) (o := outC) (i := inC / groups)
      (spatial := inSpatial.toArray.toList) (kernel := kernel.toArray.toList) (by simp)).Valid
    (fun j => stride.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
    (fun j => dilation.getScalar (Fin.cast (by simp) j)) groups 1

end Conv

/-- With one batch group, a valid channels-first geometry is valid at every batch extent. -/
theorem Shape.ConvDims.Valid.channelsFirst {n m c o i : Nat} {sp ks : List Nat}
    {h : ks.length = sp.length} {stride inputDilation dilation : Fin sp.length → Nat}
    {groups : Nat}
    (valid : (ConvDims.channelsFirst (n := n) (c := c) (o := o) (i := i) h).Valid stride
      inputDilation dilation groups 1) :
    (ConvDims.channelsFirst (n := m) (c := c) (o := o) (i := i) h).Valid stride inputDilation
      dilation groups 1 where
  kernel_pos := valid.kernel_pos
  stride_pos := valid.stride_pos
  dilation_pos := valid.dilation_pos
  inputDilation_pos := valid.inputDilation_pos
  groups_pos := valid.groups_pos
  groups_dvd := valid.groups_dvd
  features := valid.features
  batchGroups_pos := valid.batchGroups_pos
  batchGroups_dvd := valid.batchGroups_dvd
  batchGroups_dvd_batch := Nat.one_dvd _

section Instances

variable {α : Type} [Storage α] [Context α]

/-- Two folds over the coordinates of equal shapes keep a relation that their steps keep at
coordinates with the same indices. -/
private theorem Shape.foldl_finRange_rel {β γ : Type} {t u : Shape} (h : t = u) (R : β → γ → Prop)
    (f : β → Fin (Shape.size t) → β)
    (g : γ → Fin (Shape.size u) → γ) (b : β) (b' : γ) (hb : R b b')
    (hfg : ∀ a a' (i : Fin (Shape.size t))
      (i' : Fin (Shape.size u)),
      (∀ j, Shape.Coord.index (Coord.unlinearize i) j =
        Shape.Coord.index (Coord.unlinearize i') j) →
      R a a' → R (f a i) (g a' i')) :
    R ((List.finRange (Shape.size t)).foldl f b)
      ((List.finRange (Shape.size u)).foldl g b') := by
  subst h
  exact List.foldl_rel hb fun i _ a a' hR => hfg a a' i i (fun _ => rfl) hR

/-- A window cell of a floor-mode pooling lies in the padded input. -/
private theorem Shape.position_lt_of_poolExtent
    {n kernel stride padLow padHigh dilation out cell : Nat}
    (hout : out < Shape.poolExtent n kernel stride padLow padHigh dilation false)
    (hcell : cell < kernel) :
    out * stride + cell * dilation < n + padLow + padHigh := by
  have hext : Shape.poolExtent n kernel stride padLow padHigh dilation false =
      if (n = 0 || kernel = 0 || stride = 0 || padLow > kernel / 2 || padHigh > kernel / 2) then 0
      else Shape.windowCount n kernel stride dilation padLow padHigh := rfl
  rw [hext] at hout
  split_ifs at hout with h₁
  · omega
  · simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at h₁
    have hk : kernel ≠ 0 := h₁.1.1.1.2
    simp only [Shape.windowCount, Shape.dilatedKernelExtent, hk, ite_false] at hout
    split at hout
    · omega
    · rename_i h₃
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at h₃
      have hdiv := Nat.div_mul_le_self
        (n + padLow + padHigh - (dilation * (kernel - 1) + 1)) stride
      have hle : out * stride ≤
          (n + padLow + padHigh - (dilation * (kernel - 1) + 1)) / stride * stride :=
        Nat.mul_le_mul_right _ (by omega)
      have hcd : cell * dilation ≤ dilation * (kernel - 1) := by
        rw [Nat.mul_comm]
        exact Nat.mul_le_mul_left _ (by omega)
      omega


/-- Every window cell of a floor-mode pool with the window of a pooling layer lies in the padded
input, so `poolCount true` counts the whole window. -/
theorem Tensor.poolCount_true_spatial {d : Nat} {window : Shape.Window d}
    {inSpatial : Tensor Nat [d]}
    {h : Shape.rank inSpatial.toArray.toList = d}
    (c : (Shape.pool inSpatial.toArray.toList (window.cast h) false).Coord) :
    Tensor.poolCount true c = Shape.size
      (Shape.poolWindow inSpatial.toArray.toList (window.cast h)) := by
  unfold Tensor.poolCount
  simp only [ite_true]
  rw [(List.countP_eq_length).mpr, List.length_finRange]
  intro i _
  rw [decide_eq_true_eq]
  intro a
  exact position_lt_of_poolExtent (Shape.Coord.index_lt_ofFn _ c a)
    (Shape.Coord.index_lt_ofFn _ (Coord.unlinearize i :
      Shape.Coord (Shape.poolWindow inSpatial.toArray.toList (window.cast h))) a)

/-! ## Convolution -/

/-- A runtime index list outside the shape reads zero. -/
private theorem Tensor.getAtOrZero_eq_zero_of_not_lt {shape : Shape} (x : Tensor α shape)
    (l : List Nat) (j : Nat) (hj : j < l.length) (hjs : j < shape.length)
    (hout : shape[j] ≤ l[j]) : getAtOrZero x l = 0 := by
  induction shape generalizing l j with
  | scalar => simp at hjs
  | dim n rest ih =>
      cases l with
      | nil => simp at hj
      | cons i is =>
          rw [getAtOrZero_stackLeading_cons]
          split_ifs with hi
          · cases j with
            | zero => simp at hout; omega
            | succ j =>
                exact ih _ is j (by simpa using hj) (by simpa using hjs) (by simpa using hout)
          · rfl

/-- A runtime index list that lists a coordinate reads the entry at it. -/
private theorem Tensor.getAtOrZero_eq_of_toList {shape : Shape} (x : Tensor α shape)
    (C : shape.Coord) {l : List Nat} (h : Shape.Coord.toList shape C = l) :
    getAtOrZero x l = x C := by
  subst h
  exact getAtOrZero_coord_toList x C rfl

/-- A channels-first convolution has the input channels, then the kernel, as its window. -/
private theorem Shape.convWindow_channelsFirst {n c o i : Nat} {spatial kernel : List Nat}
    (h : kernel.length = spatial.length) :
    Shape.convWindow (o :: i :: kernel) (Shape.ConvDims.channelsFirst (n := n) (c := c) h) =
      i :: kernel := by
  apply List.ext_getElem
  · simp [Shape.convWindow, h]
  · intro j h₁ h₂
    simp only [Shape.convWindow, List.getElem_ofFn, Shape.ConvDims.channelsFirst, finCongr_apply,
      Shape.extent]
    rfl

namespace Shape.BroadcastDims

/-- A shape `s` broadcasts to `n :: s`, its axis `i` going to axis `i + 1`. -/
theorem succ (n : Nat) (s : Shape) :
    Shape.BroadcastDims s (n :: s) Fin.succ where
  strictMono := Fin.strictMono_succ
  extent_eq _ := Or.inr rfl

end Shape.BroadcastDims
/-- A fold over the coordinates of a shape is the fold over its flat indices. -/
private theorem Shape.foldl_coordinates_eq_finRange {β : Type} (s : Shape) (f : β → s.Coord → β)
    (b : β) :
    (Tensor.coordinates s).foldl f b =
      (List.finRange (Shape.size s)).foldl
        (fun acc i => f acc (Coord.unlinearize i)) b := by
  rw [Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_finRange_foldl]
  simp [Tensor.coordinates, Tensor.ofCoordFn]

/-- In a grouped convolution whose groups divide the output channels, the input channel that
output channel `oc` reads at channel `j` of its group is an input channel. -/
theorem Conv.packedChannel_lt {groups inC outC oc j : Nat} (h : groups ∣ outC) (hoc : oc < outC)
    (hj : j < inC / groups) : oc / (outC / groups) * (inC / groups) + j < inC := by
  obtain ⟨m, rfl⟩ := h
  rcases Nat.eq_zero_or_pos groups with hg | hg
  · subst hg
    simp at hj
  have hm : 0 < m := Nat.pos_of_ne_zero fun hm => by simp [hm] at hoc
  rw [Nat.mul_div_cancel_left m hg]
  have h1 : oc / m < groups := (Nat.div_lt_iff_lt_mul hm).2 hoc
  have h2 : (oc / m + 1) * (inC / groups) ≤ groups * (inC / groups) :=
    Nat.mul_le_mul_right _ h1
  have h3 : groups * (inC / groups) ≤ inC := by
    rw [Nat.mul_comm]
    exact Nat.div_mul_le_self inC groups
  rw [Nat.succ_mul] at h2
  omega

/-- With a batch axis of one, at any geometry, the entry of the left fold of
`TorchLean.Tensor.convWith` with `groups` feature groups and kernel `(outC, inC / groups, k...)` at
output channel `oc` folds from `0` over the input channels of the group of `oc` and then the kernel
coordinates in row-major order, adding the input entry at the dilated index (zero at a padding hole
or an input channel past the last) times the kernel entry. The fold reads the window through
runtime index lists, `convWith` through typed coordinates, in the same order. -/
private theorem Conv.foldConv_eq_conv {d inC outC : Nat}
    {kernel stride dilation paddingBefore paddingAfter inSpatial : Tensor Nat [d]} (groups : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList))
    (input : Tensor α (inC :: inSpatial.toArray.toList)) (oc : Fin outC)
    (rest : Shape.Coord (outSpatialDilated inSpatial kernel stride dilation
      paddingBefore paddingAfter).toArray.toList)
    (c' : (Shape.conv (1 :: inC :: inSpatial.toArray.toList) (outC :: inC / groups ::
      kernel.toArray.toList) (Shape.ConvDims.channelsFirst (by simp))
      (fun j => stride.getScalar (Fin.cast (by simp) j))
      (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
      (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
      (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1).Coord)
    (hc : ∀ j, Shape.Coord.index c' (j + 1) = Shape.Coord.index (s := outC ::
      (outSpatialDilated inSpatial kernel stride dilation paddingBefore
        paddingAfter).toArray.toList) (oc, rest) j) :
    (List.finRange (inC / groups)).foldl (fun acc lc =>
        Conv.foldlIndices kernel.toArray.toList acc fun acc kIdx =>
          acc + (match Conv.dilatedInputIndex? (Shape.Coord.toList _ rest) kIdx
              stride.toArray.toList dilation.toArray.toList paddingBefore.toArray.toList with
            | none => 0
            | some inIdx =>
                getAtOrZero input ((oc.val / (outC / groups) * (inC / groups) + lc.val) :: inIdx)) *
            getAtOrZero K (oc.val :: lc.val :: kIdx)) 0 =
      (Tensor.convWith
        (Tensor.broadcast input (1 :: inC :: inSpatial.toArray.toList) Fin.succ
          (Shape.BroadcastDims.succ 1 _))
        K (Shape.ConvDims.channelsFirst (by simp))
        (fun j => stride.getScalar (Fin.cast (by simp) j))
        (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
        (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
        (fun j => dilation.getScalar (Fin.cast (by simp) j)) groups 1
        ConvSchedule.leftFold.entry) c' := by
  rw [Tensor.convWith_apply]
  dsimp only [ConvSchedule.entry]
  generalize ho : Shape.Coord.toList (outSpatialDilated inSpatial kernel stride dilation
    paddingBefore paddingAfter).toArray.toList rest = outIdx
  generalize hch : oc.val / (outC / groups) * (inC / groups) = base
  have hflat : ∀ (F : α → Shape.Coord (inC / groups :: kernel.toArray.toList) → α),
      (List.finRange (inC / groups)).foldl (fun acc lc =>
          (Tensor.coordinates kernel.toArray.toList).foldl
            (fun acc k => F acc (lc, k)) acc) 0 =
        (List.finRange (Shape.size
          (inC / groups :: kernel.toArray.toList))).foldl
          (fun acc i => F acc (Coord.unlinearize i)) 0 := by
    intro F
    rw [← foldl_coordinates_eq_finRange, Tensor.foldl_coordinates_cons]
  simp only [foldlIndices_eq_foldl]
  refine Eq.trans (hflat (fun acc ck => acc +
    (match dilatedInputIndex? outIdx (Shape.Coord.toList kernel.toArray.toList ck.2)
        stride.toArray.toList dilation.toArray.toList paddingBefore.toArray.toList with
      | none => 0
      | some inputIndex => getAtOrZero input ((base + ck.1.val) :: inputIndex)) *
      getAtOrZero K (oc.val :: ck.1.val :: Shape.Coord.toList kernel.toArray.toList ck.2))) ?_
  refine foldl_finRange_rel (convWindow_channelsFirst _).symm Eq _ _ 0 0 rfl ?_
  intro acc acc' i i' hidx hacc
  subst hacc
  generalize hk : (Coord.unlinearize i :
    Shape.Coord (inC / groups :: kernel.toArray.toList)) = k at hidx ⊢
  generalize hkw : Coord.unlinearize i' = kw at hidx ⊢
  congr 2
  · have hoLen : outIdx.length = d := by
      rw [← ho, Shape.Coord.length_toList]
      simp
    have hkLen : (Shape.Coord.toList kernel.toArray.toList k.2).length = d := by
      rw [Shape.Coord.length_toList]
      simp
    have hdLen : dilation.toArray.toList.length = d := by simp
    have hwLen : (List.zipWith (· * ·) (Shape.Coord.toList kernel.toArray.toList k.2)
        dilation.toArray.toList).length = d := by simp [hkLen, hdLen]
    have hsLen : stride.toArray.toList.length = d := by simp
    have hpLen : paddingBefore.toArray.toList.length = d := by simp
    have hoAt : ∀ j (hj : j < d), outIdx[j]'(by omega) = Shape.Coord.index c' (j + 2) := by
      intro j hj
      subst ho
      rw [Shape.Coord.getElem_toList]
      exact (hc (j + 1)).symm
    have hc1 : Shape.Coord.index c' 1 = oc.val := by
      have := hc 0
      simpa using this
    have hspLen : inSpatial.toArray.toList.length = d := by simp
    -- The list entries of the window positions and the low padding at axis `j`.
    have hq : ∀ j (hj : j < d), (windowPositions outIdx (List.zipWith (· * ·)
        (Shape.Coord.toList kernel.toArray.toList k.2) dilation.toArray.toList)
        stride.toArray.toList)[j]'(by simp [windowPositions, hoLen, hwLen, hsLen]; omega) =
          Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
            Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ := by
      intro j hj
      simp only [windowPositions, List.getElem_zipWith]
      rw [hoAt j hj, Shape.Coord.getElem_toList, ← Shape.Coord.index_succ, hidx (j + 1),
        Tensor.getElem_toArray_toList stride ⟨j, hj⟩,
        Tensor.getElem_toArray_toList dilation ⟨j, hj⟩]
    have hpad : ∀ j (hj : j < d), paddingBefore.toArray.toList[j]'(by omega) =
        paddingBefore.getScalar ⟨j, hj⟩ :=
      fun j hj => Tensor.getElem_toArray_toList paddingBefore ⟨j, hj⟩
    have hsp : ∀ j (hj : j < d), inSpatial.toArray.toList[j]'(by omega) =
        inSpatial.getScalar ⟨j, hj⟩ := fun j hj =>
      Tensor.getElem_toArray_toList inSpatial ⟨j, hj⟩
    unfold Tensor.convInput Tensor.convSource
    rw [dilatedInputIndex?_eq (by rw [hkLen, hoLen]) (by rw [hdLen, hoLen]) (by rw [hsLen, hoLen])
      (by rw [hpLen, hoLen])]
    have hlenL : (windowPositions outIdx (List.zipWith (· * ·)
        (Shape.Coord.toList kernel.toArray.toList k.2) dilation.toArray.toList)
        stride.toArray.toList).length = d := by
      simp [windowPositions, hoLen, hwLen, hsLen]
    have hlow : (List.zipWith (fun a b => decide (a ≤ b)) paddingBefore.toArray.toList
        (windowPositions outIdx (List.zipWith (· * ·)
          (Shape.Coord.toList kernel.toArray.toList k.2) dilation.toArray.toList)
          stride.toArray.toList)).all id = true ↔
        ∀ j (hj : j < d), paddingBefore.getScalar ⟨j, hj⟩ ≤
          Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
            Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ := by
      rw [List.all_eq_true]
      constructor
      · intro h j hj
        have hj' : j < (List.zipWith (fun a b => decide (a ≤ b)) paddingBefore.toArray.toList
            (windowPositions outIdx (List.zipWith (· * ·)
              (Shape.Coord.toList kernel.toArray.toList k.2) dilation.toArray.toList)
              stride.toArray.toList)).length := by simp [hlenL, hpLen, hj]
        have := h _ (List.getElem_mem hj')
        simpa [List.getElem_zipWith, hq j hj, hpad j hj] using this
      · intro h x hx
        obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hx
        have hj' : j < d := by simpa [hlenL, hpLen] using hj
        simpa [List.getElem_zipWith, hq j hj', hpad j hj'] using h j hj'
    have hc0 : Shape.Coord.index c' 0 = 0 := by
      have := Shape.index_conv_lt (Shape.ConvDims.channelsFirst (n := 1) (c := inC) (o := outC)
        (i := inC / groups) (spatial := inSpatial.toArray.toList) (kernel := kernel.toArray.toList)
        (by simp)) c' ⟨0, by omega⟩
      simp only [Shape.convExtent, Shape.ConvDims.channelsFirst, finCongr_apply_mk, Shape.extent,
        List.getElem_cons_zero, Nat.div_one] at this
      exact Nat.lt_one_iff.mp this
    have hoc : oc.val / (outC / 1) = 0 := by
      rw [Nat.div_one]
      exact Nat.div_eq_of_lt oc.isLt
    have hk0 : Shape.Coord.index kw 0 = k.1.val := by rw [← hidx 0, Shape.Coord.index_zero]
    -- The condition of `convInput` along each position.
    have hcond : ∀ p : Fin (inSpatial.toArray.toList.length + 2),
        (Shape.ConvDims.channelsFirst (n := 1) (c := inC) (o := outC) (i := inC / groups)
          (spatial := inSpatial.toArray.toList) (kernel := kernel.toArray.toList)
              (by simp)).isInputAligned
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1 c' kw p = true ∧
        (Shape.ConvDims.channelsFirst (n := 1) (c := inC) (o := outC) (i := inC / groups)
          (spatial := inSpatial.toArray.toList) (kernel := kernel.toArray.toList)
              (by simp)).inputIndex
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) groups 1 c' kw p <
          Shape.extent (1 :: inC :: inSpatial.toArray.toList)
            ((Shape.ConvDims.channelsFirst (n := 1) (c := inC) (o := outC) (i := inC / groups)
              (spatial := inSpatial.toArray.toList)
                  (kernel := kernel.toArray.toList) (by simp)).input
                p) ↔
        match p with
        | ⟨0, _⟩ => True
        | ⟨1, _⟩ => base + k.1.val < inC
        | ⟨j + 2, h⟩ =>
            paddingBefore.getScalar ⟨j, by simp at h; omega⟩ ≤
                Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, by simp at h; omega⟩ +
                  Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, by simp at h; omega⟩ ∧
              Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, by simp at h; omega⟩ +
                  Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, by simp at h; omega⟩ -
                  paddingBefore.getScalar ⟨j, by simp at h; omega⟩ <
                inSpatial.getScalar ⟨j, by simp at h; omega⟩ := by
      intro p
      match p with
      | ⟨0, _⟩ =>
          simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
            Shape.ConvDims.inputOffset, Shape.ConvDims.channelsFirst, finCongr_apply_mk,
            Shape.extent, List.getElem_cons_zero, iff_true]
          show True ∧ Shape.Coord.index c' 1 / (outC / 1) * (1 / 1) + Shape.Coord.index c' 0 < 1
          rw [hc1, hoc, hc0]
          exact ⟨trivial, Nat.zero_lt_one⟩
      | ⟨1, _⟩ =>
          simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
            Shape.ConvDims.inputOffset, Shape.ConvDims.channelsFirst, finCongr_apply_mk,
            Shape.extent, List.getElem_cons_zero, List.getElem_cons_succ, true_and]
          show Shape.Coord.index c' 1 / (outC / groups) * (inC / groups) +
            Shape.Coord.index kw 0 < inC ↔ _
          rw [hc1, hch, hk0]
      | ⟨j + 2, h⟩ =>
          simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
            Shape.ConvDims.inputOffset, Shape.ConvDims.channelsFirst, finCongr_apply_mk,
            Fin.cast_mk, Bool.and_eq_true, decide_eq_true_eq, Nat.mod_one, Nat.div_one,
            and_true, Shape.extent, List.getElem_cons_succ]
          have hj : j < d := by simp at h; omega
          show decide (paddingBefore.getScalar ⟨j, hj⟩ ≤ Shape.Coord.index c' (j + 2) *
                stride.getScalar ⟨j, hj⟩ + Shape.Coord.index kw (j + 1) *
                  dilation.getScalar ⟨j, hj⟩) = true ∧
              Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
                  Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ -
                  paddingBefore.getScalar ⟨j, hj⟩ <
                inSpatial.toArray.toList[j]'(by omega) ↔ _
          rw [decide_eq_true_eq, hsp j hj]
          exact Iff.rfl
    have hLlen : (List.zipWith (· - ·) (windowPositions outIdx (List.zipWith (· * ·)
        (Shape.Coord.toList kernel.toArray.toList k.2) dilation.toArray.toList)
            stride.toArray.toList)
          paddingBefore.toArray.toList).length = d := by simp [hlenL, hpLen]
    have hLat : ∀ j (hj : j < d), (List.zipWith (· - ·) (windowPositions outIdx
        (List.zipWith (· * ·) (Shape.Coord.toList kernel.toArray.toList k.2)
            dilation.toArray.toList)
          stride.toArray.toList) paddingBefore.toArray.toList)[j]'(by omega) =
        Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
          Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ -
          paddingBefore.getScalar ⟨j, hj⟩ := by
      intro j hj
      rw [List.getElem_zipWith, hq j hj, hpad j hj]
    by_cases hP : ∀ j (hj : j < d), paddingBefore.getScalar ⟨j, hj⟩ ≤
        Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
          Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩
    · rw [ite_eq_left (hlow.mpr hP)]
      dsimp only
      by_cases hQ : ∀ j (hj : j < d), Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
          Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ -
            paddingBefore.getScalar ⟨j, hj⟩ < inSpatial.getScalar ⟨j, hj⟩
      · by_cases hCh : base + k.1.val < inC
        · have hC := fun p => (hcond p).mpr (by
            match p with
            | ⟨0, _⟩ => trivial
            | ⟨1, _⟩ => exact hCh
            | ⟨j + 2, h⟩ => exact ⟨hP j _, hQ j _⟩)
          rw [dite_eq_left hC]
          simp only [Tensor.broadcast, Tensor.broadcastSource, Tensor.pull_apply]
          refine getAtOrZero_eq_of_toList input _ ?_
          apply List.ext_getElem
          · simp [Shape.Coord.length_toList, hLlen]
          · intro j h₁ h₂
            have hjr : j < Shape.rank (inC :: inSpatial.toArray.toList) := by
              simp [Shape.Coord.length_toList, Shape.rank_eq_length] at h₁ ⊢
              omega
            rw [Shape.Coord.getElem_toList, Shape.Coord.index_ofFun, dite_eq_left hjr]
            split_ifs with hi
            · simp only [Shape.extent] at hi
              rcases j with _ | j
              · simp only [List.getElem_cons_zero] at hi ⊢
                omega
              · simp only [List.getElem_cons_succ] at hi ⊢
                have hj : j < d := by simp [Shape.rank_eq_length] at hjr; omega
                rw [hLat j hj]
                have := hQ j hj
                rw [← hsp j hj] at this
                omega
            · rw [Fin.val_cast]
              erw [Shape.Coord.val_get]
              rw [Shape.Coord.ofPositions, Shape.Coord.index_ofFun,
                dite_eq_left (by simp [Shape.rank_eq_length] at hjr ⊢; omega)]
              simp only [Fin.val_succ, Shape.ConvDims.channelsFirst, finCongr_symm,
                finCongr_apply_mk]
              rcases j with _ | j
              · simp only [List.getElem_cons_zero]
                show Shape.Coord.index c' 1 / (outC / groups) * (inC / groups) +
                  Shape.Coord.index kw 0 = base + k.1.val
                rw [hc1, hch, hk0]
              · have hj : j < d := by simp [Shape.rank_eq_length] at hjr; omega
                simp only [List.getElem_cons_succ]
                rw [hLat j hj]
                show (Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
                    Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ -
                    paddingBefore.getScalar ⟨j, hj⟩) / 1 = _
                rw [Nat.div_one]
        · rw [dite_eq_right]
          swap
          · intro h
            exact hCh ((hcond ⟨1, by omega⟩).mp (h ⟨1, by omega⟩))
          refine getAtOrZero_eq_zero_of_not_lt input _ 0 (by simp) (by simp) ?_
          simp only [List.getElem_cons_zero]
          omega
      · rw [dite_eq_right]
        swap
        · intro h
          exact hQ fun j hj => ((hcond ⟨j + 2, by omega⟩).mp (h ⟨j + 2, by omega⟩)).2
        obtain ⟨j, hj, hjq⟩ : ∃ j, ∃ hj : j < d,
            ¬ (Shape.Coord.index c' (j + 2) * stride.getScalar ⟨j, hj⟩ +
              Shape.Coord.index kw (j + 1) * dilation.getScalar ⟨j, hj⟩ -
                paddingBefore.getScalar ⟨j, hj⟩ < inSpatial.getScalar ⟨j, hj⟩) := by
          simpa only [not_forall] using hQ
        refine getAtOrZero_eq_zero_of_not_lt input _ (j + 1) (by simp [hLlen]; omega)
          (by simp; omega) ?_
        simp only [List.getElem_cons_succ, hLat j hj, hsp j hj]
        omega
    · rw [ite_eq_right (mt hlow.mp hP)]
      rw [dite_eq_right]
      intro h
      exact hP fun j hj => ((hcond ⟨j + 2, by omega⟩).mp (h ⟨j + 2, by omega⟩)).1
  · refine Eq.trans ?_ (congrArg K
      (?_ : ((oc, k) : Shape.Coord (outC :: inC / groups :: kernel.toArray.toList)) = _))
    · exact getAtOrZero_eq_of_toList K _ rfl
    · refine Shape.Coord.ext_index (s := outC :: inC / groups :: kernel.toArray.toList)
        fun j hj => ?_
      simp only [Shape.ConvDims.kernelCoord, Shape.Coord.ofPositions, Shape.Coord.index_ofFun,
        dite_eq_left hj, Shape.ConvDims.channelsFirst, finCongr_symm]
      rcases j with _ | q
      · simp only [Shape.ConvDims.outFeature, finCongr_apply, Fin.val_cast]
        have := hc 0
        simp only [Shape.Coord.index_zero] at this
        exact this.symm
      · exact hidx q

namespace Tensor

/-- At an output coordinate with batch index `b`, a channels-first convolution at any geometry
with input dilation one and one batch group reads slice `b` of the input alone. Its entry there is
the entry of the convolution of that slice with a batch axis of one, at the coordinate with the
same other indices, for every `entry` of the window and kernel rows. -/
theorem convWith_channelsFirst_unstack {N C O I : Nat} {sp ks : List Nat}
    (h : ks.length = sp.length) (x : Tensor α (N :: C :: sp)) (w : Tensor α (O :: I :: ks))
    (stride padLow padHigh dilation : Fin sp.length → Nat) (groups : Nat)
    (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α) (b : Fin N)
    (o : (Shape.conv (N :: C :: sp) (O :: I :: ks) (Shape.ConvDims.channelsFirst h) stride padLow
      padHigh (fun _ => 1) dilation 1).Coord)
    (o' : (Shape.conv (1 :: C :: sp) (O :: I :: ks) (Shape.ConvDims.channelsFirst h) stride padLow
      padHigh (fun _ => 1) dilation 1).Coord)
    (hb : Shape.Coord.index o 0 = b.val) (hb' : Shape.Coord.index o' 0 = 0)
    (ho : ∀ j, Shape.Coord.index o (j + 1) = Shape.Coord.index o' (j + 1)) :
    (Tensor.convWith x w (Shape.ConvDims.channelsFirst h) stride padLow padHigh (fun _ => 1)
        dilation groups 1 entry) o =
      (Tensor.convWith
        (Tensor.broadcast (Tensor.unstack x b) (1 :: C :: sp) Fin.succ
          (Shape.BroadcastDims.succ 1 _)) w
        (Shape.ConvDims.channelsFirst h) stride padLow padHigh (fun _ => 1) dilation groups 1
        entry) o' := by
  rw [Tensor.convWith_apply, Tensor.convWith_apply]
  have hf : (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).outFeature o =
      (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).outFeature o' :=
    Fin.ext (ho 0)
  rw [hf]
  congr 1
  funext i
  have hKK : ∀ m, Shape.Coord.index
      (Coord.unlinearize (s := Shape.convWindow (O :: I :: ks)
        (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h)) i) m =
        Shape.Coord.index
          (Coord.unlinearize (s := Shape.convWindow (O :: I :: ks)
            (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h)) i) m :=
    fun _ => rfl
  generalize Coord.unlinearize (s := Shape.convWindow (O :: I :: ks)
    (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h)) i = K at hKK ⊢
  generalize Coord.unlinearize (s := Shape.convWindow (O :: I :: ks)
    (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h)) i = K' at hKK ⊢
  have hoc : Shape.Coord.index o 1 / (O / 1) = 0 := by
    have := Shape.index_conv_lt
      (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h) o ⟨1, by omega⟩
    simp only [Shape.convExtent, Shape.ConvDims.channelsFirst, finCongr_apply_mk, Shape.extent,
      List.getElem_cons_zero] at this
    rw [Nat.div_one]
    exact Nat.div_eq_of_lt this
  have hoc' : Shape.Coord.index o' 1 / (O / 1) = 0 := by rw [← ho 0]; exact hoc
  unfold Tensor.convInput Tensor.convSource
  have hin : ∀ (n : Nat) (p : Fin (sp.length + 2)),
      (Shape.ConvDims.channelsFirst (n := n) (c := C) (o := O) (i := I) h).input p =
        Fin.cast (by simp [Shape.rank_eq_length]) p := fun _ _ => rfl
  have hker : ∀ (n : Nat) (p : Fin (sp.length + 2)),
      (Shape.ConvDims.channelsFirst (n := n) (c := C) (o := O) (i := I) h).kernel p =
        Fin.cast (by simp [Shape.rank_eq_length, h]) p := fun _ _ => rfl
  have hcond : ∀ p : Fin (sp.length + 2),
      ((Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).isInputAligned stride
          padLow padHigh (fun _ => 1) dilation 1 o K p = true ∧
        (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).inputIndex stride
            padLow padHigh (fun _ => 1) dilation groups 1 o K p <
          Shape.extent (N :: C :: sp)
            ((Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).input p)) ↔
      ((Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).isInputAligned stride
          padLow padHigh (fun _ => 1) dilation 1 o' K' p = true ∧
        (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).inputIndex stride
            padLow padHigh (fun _ => 1) dilation groups 1 o' K' p <
          Shape.extent (1 :: C :: sp)
            ((Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).input p)) := by
    intro p
    match p with
    | ⟨0, _⟩ =>
        simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
          Shape.ConvDims.inputOffset, hin, hker, Fin.cast_mk, Shape.extent,
          List.getElem_cons_zero, true_and]
        rw [hoc, hoc', hb, hb']
        simp [b.isLt]
    | ⟨1, _⟩ =>
        simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
          Shape.ConvDims.inputOffset, hin, hker, Fin.cast_mk, Shape.extent,
          List.getElem_cons_zero, List.getElem_cons_succ, true_and]
        rw [ho 0, hKK 0]
    | ⟨j + 2, _⟩ =>
        simp only [Shape.ConvDims.isInputAligned, Shape.ConvDims.inputIndex,
          Shape.ConvDims.inputOffset, hin, Fin.cast_mk, Shape.extent, List.getElem_cons_succ]
        rw [ho (j + 1), hKK (j + 1)]
  have hidx0 : (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).inputIndex
      stride padLow padHigh (fun _ => 1) dilation groups 1 o K ⟨0, by omega⟩ = b.val := by
    simp only [Shape.ConvDims.inputIndex, Shape.ConvDims.inputOffset, hin, hker, Fin.cast_mk,
      Shape.extent, List.getElem_cons_zero]
    rw [hoc, hb]
    simp
  have hidx : ∀ p : Fin (sp.length + 2), p.val ≠ 0 →
      (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).inputIndex
          stride padLow padHigh (fun _ => 1) dilation groups 1 o K p =
        (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).inputIndex
          stride padLow padHigh (fun _ => 1) dilation groups 1 o' K' p := by
    intro p hp
    match p with
    | ⟨0, _⟩ => exact absurd rfl hp
    | ⟨1, _⟩ =>
        simp only [Shape.ConvDims.inputIndex, Shape.ConvDims.inputOffset, hin, hker, Fin.cast_mk,
          Shape.extent]
        rw [ho 0, hKK 0]
    | ⟨j + 2, _⟩ =>
        simp only [Shape.ConvDims.inputIndex, Shape.ConvDims.inputOffset, hin, Fin.cast_mk]
        rw [ho (j + 1), hKK (j + 1)]
  by_cases hy : ∀ p,
      (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).isInputAligned
          stride padLow padHigh (fun _ => 1) dilation 1 o' K' p = true ∧
        (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).inputIndex stride
            padLow padHigh (fun _ => 1) dilation groups 1 o' K' p <
          Shape.extent (1 :: C :: sp)
            ((Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).input p)
  · have hx := fun p => (hcond p).2 (hy p)
    rw [dite_eq_left hx, dite_eq_left hy]
    dsimp only
    refine Eq.trans ?_ (Tensor.broadcast_apply (Tensor.unstack x b)
      (1 :: C :: sp) Fin.succ (Shape.BroadcastDims.succ 1 _) _).symm
    refine Eq.trans ?_ (Tensor.unstack_apply x b _).symm
    congr 1
    apply Shape.Coord.ext_index
    intro m hm
    have hm' : m < sp.length + 2 := by
      simp only [Shape.rank_eq_length, List.length_cons] at hm
      omega
    have hpos := Shape.Coord.index_ofPositions
      (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).input
      (fun p => ⟨(Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).inputIndex
        stride padLow padHigh (fun _ => 1) dilation groups 1 o K p, (hx p).2⟩) ⟨m, hm'⟩
    simp only [hin, Fin.cast_mk] at hpos
    rw [hpos]
    cases m with
    | zero => exact hidx0
    | succ m =>
        have hm1 : m < Shape.rank (C :: sp) := by
          simp only [Shape.rank_eq_length, List.length_cons] at hm ⊢
          omega
        rw [Shape.Coord.index_cons_succ, Shape.Coord.index_ofFun, dite_eq_left hm1]
        rw [hidx ⟨m + 1, hm'⟩ (by simp)]
        have hpos' := Shape.Coord.index_ofPositions
          (Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I) h).input
          (fun p => ⟨(Shape.ConvDims.channelsFirst (n := 1) (c := C) (o := O) (i := I)
            h).inputIndex stride padLow padHigh (fun _ => 1) dilation groups 1 o' K' p,
              (hy p).2⟩) ⟨m + 1, hm'⟩
        simp only [hin, Fin.cast_mk] at hpos'
        split_ifs with hext
        · have := (hy ⟨m + 1, hm'⟩).2
          simp only [hin, Fin.cast_mk, Shape.extent, List.getElem_cons_succ] at this hext
          simp only
          omega
        · rw [Fin.val_cast]
          exact hpos'.symm.trans (Shape.Coord.val_get (s := 1 :: C :: sp) _
            ⟨m + 1, by simp only [Shape.rank_eq_length, List.length_cons]; omega⟩).symm
  · have hx : ¬ ∀ p, _ := fun hx => hy fun p => (hcond p).1 (hx p)
    rw [dite_eq_right hx, dite_eq_right hy]

/-- `convWith_channelsFirst_unstack` for `TorchLean.Tensor.conv` at a valid geometry. -/
theorem conv_channelsFirst_unstack {N C O I : Nat} {sp ks : List Nat}
    (h : ks.length = sp.length) (x : Tensor α (N :: C :: sp)) (w : Tensor α (O :: I :: ks))
    (stride padLow padHigh dilation : Fin sp.length → Nat) (groups : Nat)
    (valid : (Shape.ConvDims.channelsFirst (n := N) (c := C) (o := O) (i := I) h).Valid stride
      (fun _ => 1) dilation groups 1) (b : Fin N)
    (o : (Shape.conv (N :: C :: sp) (O :: I :: ks) (Shape.ConvDims.channelsFirst h) stride padLow
      padHigh (fun _ => 1) dilation 1).Coord)
    (o' : (Shape.conv (1 :: C :: sp) (O :: I :: ks) (Shape.ConvDims.channelsFirst h) stride padLow
      padHigh (fun _ => 1) dilation 1).Coord)
    (hb : Shape.Coord.index o 0 = b.val) (hb' : Shape.Coord.index o' 0 = 0)
    (ho : ∀ j, Shape.Coord.index o (j + 1) = Shape.Coord.index o' (j + 1)) :
    (Tensor.conv x w (Shape.ConvDims.channelsFirst h) stride padLow padHigh (fun _ => 1)
        dilation groups 1 valid) o =
      (Tensor.conv
        (Tensor.broadcast (Tensor.unstack x b) (1 :: C :: sp) Fin.succ
          (Shape.BroadcastDims.succ 1 _)) w
        (Shape.ConvDims.channelsFirst h) stride padLow padHigh (fun _ => 1) dilation groups 1
        valid.channelsFirst) o' :=
  convWith_channelsFirst_unstack h x w stride padLow padHigh dilation groups _ b o o' hb hb' ho

end Tensor
/-- The convolution in PyTorch's layout over a batch axis of `N` at any geometry, valid or not,
with padding `paddingBefore` and `paddingAfter` and the entry `entry` of the window and kernel
rows: `TorchLean.Tensor.convWith` with `groups` feature groups and kernel
`(outC, inC / groups, k...)` plus the bias broadcast along the output channels, cast to the batch
axis, the output channels and `outSpatialDilated`. -/
def Conv.forwardWith {N d inC outC : Nat} {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (entry : (n : Nat) → (Fin n → α) → (Fin n → α) → α)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor α [outC])
    (x : Tensor α (N :: inC :: inSpatial.toArray.toList)) :
    Tensor α (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation paddingBefore
      paddingAfter).toArray.toList) :=
  Tensor.castShape
    (Tensor.convWith x K (Shape.ConvDims.channelsFirst h)
        (fun j => stride.getScalar (Fin.cast (by simp) j))
        (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
        (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
        (fun j => dilation.getScalar (Fin.cast (by simp) j)) groups 1 entry +
      Tensor.broadcast bias
        (Shape.conv (N :: inC :: inSpatial.toArray.toList)
          (outC :: inC / groups :: kernel.toArray.toList) (Shape.ConvDims.channelsFirst h)
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1)
        (fun _ => (Shape.ConvDims.channelsFirst (n := N) (c := inC) (o := outC)
          (i := inC / groups) h).output
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1 ⟨1, by omega⟩)
        ((Shape.ConvDims.channelsFirst (n := N) (c := inC) (o := outC) (i := inC / groups)
          h).broadcastDims_conv
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1))
    (conv_channelsFirst_dilated inSpatial kernel stride dilation paddingBefore paddingAfter)

/-- The forward value of `Op.conv` in PyTorch's layout over a batch axis of `N`, at a valid
geometry (`Conv.Valid`) with padding `paddingBefore` and `paddingAfter`:
`TorchLean.Tensor.conv` with `groups` feature groups and kernel `(outC, inC / groups, k...)` plus
the bias broadcast along the output channels, cast to the batch axis, the output channels and
`outSpatialDilated`. It is `Conv.forwardWith` with the entry of the left fold
(`Conv.forward_eq_forwardWith`). -/
def Conv.forward {N d inC outC : Nat} {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (valid : Valid N inC outC groups kernel stride dilation inSpatial)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor α [outC])
    (x : Tensor α (N :: inC :: inSpatial.toArray.toList)) :
    Tensor α (N :: outC :: (outSpatialDilated inSpatial kernel stride dilation paddingBefore
      paddingAfter).toArray.toList) :=
  Tensor.castShape
    (Tensor.conv x K (Shape.ConvDims.channelsFirst h)
        (fun j => stride.getScalar (Fin.cast (by simp) j))
        (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
        (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
        (fun j => dilation.getScalar (Fin.cast (by simp) j)) groups 1 valid +
      Tensor.broadcast bias
        (Shape.conv (N :: inC :: inSpatial.toArray.toList)
          (outC :: inC / groups :: kernel.toArray.toList) (Shape.ConvDims.channelsFirst h)
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1)
        (fun _ => (Shape.ConvDims.channelsFirst (n := N) (c := inC) (o := outC)
          (i := inC / groups) h).output
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1 ⟨1, by omega⟩)
        ((Shape.ConvDims.channelsFirst (n := N) (c := inC) (o := outC) (i := inC / groups)
          h).broadcastDims_conv
          (fun j => stride.getScalar (Fin.cast (by simp) j))
          (fun j => paddingBefore.getScalar (Fin.cast (by simp) j))
          (fun j => paddingAfter.getScalar (Fin.cast (by simp) j)) (fun _ => 1)
          (fun j => dilation.getScalar (Fin.cast (by simp) j)) 1))
    (conv_channelsFirst_dilated inSpatial kernel stride dilation paddingBefore paddingAfter)

/-- At a valid geometry, `Conv.forward` is `Conv.forwardWith` with the entry of the left fold. -/
theorem Conv.forward_eq_forwardWith {N d inC outC : Nat}
    {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (valid : Valid N inC outC groups kernel stride dilation inSpatial)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor α [outC])
    (x : Tensor α (N :: inC :: inSpatial.toArray.toList)) :
    Conv.forward paddingBefore paddingAfter h groups valid K bias x =
      Conv.forwardWith paddingBefore paddingAfter h groups ConvSchedule.leftFold.entry K bias x :=
  rfl

/-- In the left fold, at any geometry, an entry of `Conv.forwardWith` at batch index `n` and output
channel `oc` folds from `0` over the input channels of the group of `oc` and then the kernel
coordinates in row-major order, adding the entry of slice `n` of the input at the dilated index
(zero at a padding hole or an input channel past the last) times the kernel entry, and then adds
the bias of `oc`. -/
theorem Conv.forwardWith_apply {N d inC outC : Nat}
    {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor α [outC])
    (x : Tensor α (N :: inC :: inSpatial.toArray.toList)) (n : Fin N) (oc : Fin outC)
    (c : Shape.Coord (outSpatialDilated inSpatial kernel stride dilation paddingBefore
      paddingAfter).toArray.toList) :
    Conv.forwardWith paddingBefore paddingAfter h groups ConvSchedule.leftFold.entry K bias x
        (n, oc, c) =
      (List.finRange (inC / groups)).foldl (fun acc lc =>
        Conv.foldlIndices kernel.toArray.toList acc fun acc kIdx =>
          acc + (match Conv.dilatedInputIndex? (Shape.Coord.toList _ c) kIdx
              stride.toArray.toList dilation.toArray.toList paddingBefore.toArray.toList with
            | none => 0
            | some inIdx => getAtOrZero (x.unstack n)
                ((oc.val / (outC / groups) * (inC / groups) + lc.val) :: inIdx)) *
            getAtOrZero K (oc.val :: lc.val :: kIdx)) 0 + getAtOrZero bias [oc.val] := by
  rw [Conv.forwardWith, Tensor.castShape_apply, Tensor.add_apply]
  have e := (conv_channelsFirst_dilated (n := N) (inC := inC) (outC := outC) (I := inC / groups)
    inSpatial kernel stride dilation paddingBefore paddingAfter).symm
  congr 1
  · have e1 := (conv_channelsFirst_dilated (n := 1) (inC := inC) (outC := outC)
      (I := inC / groups) inSpatial kernel stride dilation paddingBefore paddingAfter).symm
    refine Eq.trans ?_ (foldConv_eq_conv groups K (Tensor.unstack x n) oc c
      (cast (congrArg Shape.Coord e1) (⟨0, Nat.one_pos⟩, oc, c))
      (fun j => Shape.Coord.index_cast e1 (⟨0, Nat.one_pos⟩, oc, c) (j + 1))).symm
    exact Tensor.convWith_channelsFirst_unstack h x K _ _ _ _ groups _ n _ _
      (Shape.Coord.index_cast e (n, oc, c) 0)
      (Shape.Coord.index_cast e1 (⟨0, Nat.one_pos⟩, oc, c) 0)
      (fun j => (Shape.Coord.index_cast e (n, oc, c) (j + 1)).trans
        (Shape.Coord.index_cast e1 (⟨0, Nat.one_pos⟩, oc, c) (j + 1)).symm)
  · have hbias : getAtOrZero bias [oc.val] = bias (oc, PUnit.unit) := by
      rw [getAtOrZero_cons_val, getAtOrZero_scalar_nil]
      exact Tensor.unstack_apply bias oc PUnit.unit
    rw [hbias]
    symm
    erw [Tensor.broadcast_apply]
    congr 1
    refine Shape.Coord.ext_index (s := [outC]) fun k hk => ?_
    have hk0 : k = 0 := by
      simp only [Shape.rank_eq_length, List.length_cons, List.length_nil] at hk
      omega
    subst hk0
    rw [Shape.Coord.index_ofFun, dite_eq_left hk]
    split_ifs with hone
    · simp only [Shape.extent, List.getElem_cons_zero] at hone
      have := oc.isLt
      show oc.val = 0
      omega
    · rw [Fin.val_cast, Shape.Coord.val_get]
      exact (Shape.Coord.index_cast e (n, oc, c) 1).symm

/-- An entry of `Conv.forward` at batch index `n` and output channel `oc` folds from `0` over the
input channels of the group of `oc` and then the kernel coordinates in row-major order, adding the
entry of slice `n` of the input at the dilated index (zero at a padding hole) times the kernel
entry, and then adds the bias of `oc` (`Conv.forwardWith_apply`). -/
theorem Conv.forward_apply {N d inC outC : Nat}
    {kernel stride dilation inSpatial : Tensor Nat [d]}
    (paddingBefore paddingAfter : Tensor Nat [d])
    (h : kernel.toArray.toList.length = inSpatial.toArray.toList.length) (groups : Nat)
    (valid : Valid N inC outC groups kernel stride dilation inSpatial)
    (K : Tensor α (outC :: inC / groups :: kernel.toArray.toList)) (bias : Tensor α [outC])
    (x : Tensor α (N :: inC :: inSpatial.toArray.toList)) (n : Fin N) (oc : Fin outC)
    (c : Shape.Coord (outSpatialDilated inSpatial kernel stride dilation paddingBefore
      paddingAfter).toArray.toList) :
    Conv.forward paddingBefore paddingAfter h groups valid K bias x (n, oc, c) =
      (List.finRange (inC / groups)).foldl (fun acc lc =>
        Conv.foldlIndices kernel.toArray.toList acc fun acc kIdx =>
          acc + (match Conv.dilatedInputIndex? (Shape.Coord.toList _ c) kIdx
              stride.toArray.toList dilation.toArray.toList paddingBefore.toArray.toList with
            | none => 0
            | some inIdx => getAtOrZero (x.unstack n)
                ((oc.val / (outC / groups) * (inC / groups) + lc.val) :: inIdx)) *
            getAtOrZero K (oc.val :: lc.val :: kIdx)) 0 + getAtOrZero bias [oc.val] := by
  rw [Conv.forward_eq_forwardWith]
  exact Conv.forwardWith_apply paddingBefore paddingAfter h groups K bias x n oc c

end Instances

/-- Pooling the spatial axes of a channels-first tensor with the window of a pooling layer keeps
the channel axis and has the spatial output shape of `Shape.Window.poolOutputSpatial`. -/
theorem Shape.pool_channelsFirst {d : Nat} (C : Nat) (window : Shape.Window d)
    (inSpatial : Tensor Nat [d]) (ceilMode : Bool) (h : Shape.rank inSpatial.toArray.toList = d) :
    Shape.pool (C :: inSpatial.toArray.toList) (window.cast h).cons ceilMode =
      C :: (window.poolOutputSpatial inSpatial ceilMode).toArray.toList := by
  rw [Shape.pool_cons, pool_spatial]

/-- Pooling a channels-first tensor with any prefix `L` behind the unit window along the prefix and
the channel axis keeps them and has the spatial output shape of `Shape.Window.poolOutputSpatial`.
-/
theorem Shape.pool_leading_channelsFirst {d : Nat} (L : Shape) (C : Nat)
    (window : Shape.Window d) (inSpatial : Tensor Nat [d]) (ceilMode : Bool)
    (h : Shape.rank inSpatial.toArray.toList = d) :
    Shape.pool (L ++ C :: inSpatial.toArray.toList)
        (Shape.Window.leading L (window.cast h).cons) ceilMode =
      L ++ C :: (window.poolOutputSpatial inSpatial ceilMode).toArray.toList :=
  (Shape.pool_concat L (window.cast h).cons ceilMode).trans
    (congrArg (L ++ ·) (pool_channelsFirst C window inSpatial ceilMode h))

end TorchLean

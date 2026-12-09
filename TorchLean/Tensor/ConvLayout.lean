/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Window

/-!
# Convolutions in any layout as convolutions in PyTorch's layout

An entry of `conv` depends only on the entries of the input and the kernel read at the positions
of the dimension numbers (`conv_apply_eq_of_positions`). So a convolution in any layout, with its
input and kernel permuted into position order (`Shape.atPositions`, `Shape.positionPerm`), is the
convolution in PyTorch's layout (`ConvDims.atPositions`), and its output permuted the same way
(`conv_atPositions`, and `convBias_atPositions` with the bias the operator `Op.conv` adds).
-/

@[expose] public section

namespace TorchLean.Shape

/-- A bijection between `Fin n` and the axes of `s` gives `s` rank `n`. -/
theorem rank_eq_of_equiv {s : Shape} {n : Nat} (e : Fin n ≃ Fin s.rank) : s.rank = n := by
  simpa using (Fintype.card_congr e).symm

/-- Permuting the axes keeps the size. -/
theorem size_permute (s : Shape) (σ : Equiv.Perm (Fin s.rank)) : (s.permute σ).size = s.size := by
  rw [size_eq_prod, size_eq_prod, permute, List.prod_ofFn,
    Equiv.prod_comp σ fun i => s.extent i]
  exact Fin.prod_univ_getElem s

/-- The extents of `s` read at the positions of `e`: positions `0` and `1`, then the spatial
positions in order. -/
def atPositions (s : Shape) {r : Nat} (e : Fin (r + 2) ≃ Fin s.rank) : Shape :=
  s.extent (e ⟨0, by omega⟩) :: s.extent (e ⟨1, by omega⟩) ::
    List.ofFn fun i : Fin r => s.extent (e ⟨i + 2, by omega⟩)

/-- `s.atPositions e` has one axis per position. -/
@[simp] theorem rank_atPositions (s : Shape) {r : Nat} (e : Fin (r + 2) ≃ Fin s.rank) :
    (s.atPositions e).rank = r + 2 := by
  simp [atPositions, rank_eq_length]

/-- Axis `p` of `s.atPositions e` has the extent of axis `e p` of `s`. -/
theorem extent_atPositions (s : Shape) {r : Nat} (e : Fin (r + 2) ≃ Fin s.rank) (p : Fin (r + 2)) :
    (s.atPositions e).extent (p.cast (s.rank_atPositions e).symm) = s.extent (e p) := by
  match p with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨i + 2, h⟩ =>
      show (List.ofFn fun j : Fin r => s.extent (e ⟨j + 2, by omega⟩))[i]'(by simp; omega) = _
      rw [List.getElem_ofFn]

/-- The permutation of the axes of `s` that reads them in the order of the positions of `e`. -/
def positionPerm {s : Shape} {r : Nat} (e : Fin (r + 2) ≃ Fin s.rank) : Equiv.Perm (Fin s.rank) :=
  (finCongr (rank_eq_of_equiv e)).trans e

/-- Reading `s` at the positions of `e` permutes its axes by `positionPerm e`. -/
theorem atPositions_eq_permute (s : Shape) {r : Nat} (e : Fin (r + 2) ≃ Fin s.rank) :
    s.atPositions e = s.permute (positionPerm e) := by
  apply List.ext_getElem
  · simp [permute, rank_eq_of_equiv e, ← rank_eq_length]
  · intro k h₁ h₂
    have hk : k < r + 2 := by simpa [← rank_eq_length] using h₁
    have h := extent_atPositions s e ⟨k, hk⟩
    simp only [extent, Fin.val_cast] at h
    simp only [permute, List.getElem_ofFn]
    rw [h]
    rfl

/-- The dimension numbers of a convolution whose input and kernel are read at the positions of
`dims`: PyTorch's layout, position `p` at axis `p` of both. -/
def ConvDims.atPositions {s t : Shape} {r : Nat} (dims : ConvDims s t r) :
    ConvDims (s.atPositions dims.input) (t.atPositions dims.kernel) r where
  input := finCongr (s.rank_atPositions _).symm
  kernel := finCongr (t.rank_atPositions _).symm

/-- Two convolutions whose inputs and kernels have the same extents at each position have the same
output extent at each position. -/
theorem convExtent_eq_of_positions {s t s' t' : Shape} {r : Nat} {dims : ConvDims s t r}
    {dims' : ConvDims s' t' r} (hs : ∀ p, s'.extent (dims'.input p) = s.extent (dims.input p))
    (ht : ∀ p, t'.extent (dims'.kernel p) = t.extent (dims.kernel p))
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat)
    (p : Fin (r + 2)) :
    convExtent s' t' dims' stride padLow padHigh inputDilation dilation batchGroups p =
      convExtent s t dims stride padLow padHigh inputDilation dilation batchGroups p := by
  match p with
  | ⟨0, _⟩ => simp only [convExtent, hs]
  | ⟨1, _⟩ => simp only [convExtent, ht]
  | ⟨i + 2, _⟩ => simp only [convExtent, hs, ht]

/-- Two convolutions whose inputs and kernels have the same extents at each position have the same
valid geometries. -/
theorem ConvDims.Valid.of_positions {s t s' t' : Shape} {r : Nat} {dims : ConvDims s t r}
    {dims' : ConvDims s' t' r} (hs : ∀ p, s'.extent (dims'.input p) = s.extent (dims.input p))
    (ht : ∀ p, t'.extent (dims'.kernel p) = t.extent (dims.kernel p))
    {stride inputDilation dilation : Fin r → Nat} {groups batchGroups : Nat}
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    dims'.Valid stride inputDilation dilation groups batchGroups where
  kernel_pos j := by rw [ht]; exact valid.kernel_pos j
  stride_pos := valid.stride_pos
  dilation_pos := valid.dilation_pos
  inputDilation_pos := valid.inputDilation_pos
  groups_pos := valid.groups_pos
  groups_dvd := by rw [ht]; exact valid.groups_dvd
  features := by rw [ht, hs]; exact valid.features
  batchGroups_pos := valid.batchGroups_pos
  batchGroups_dvd := by rw [ht]; exact valid.batchGroups_dvd
  batchGroups_dvd_batch := by rw [hs]; exact valid.batchGroups_dvd_batch

/-- A valid geometry is valid at the positions of its dimension numbers. -/
theorem ConvDims.Valid.atPositions {s t : Shape} {r : Nat} {dims : ConvDims s t r}
    {stride inputDilation dilation : Fin r → Nat} {groups batchGroups : Nat}
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    dims.atPositions.Valid stride inputDilation dilation groups batchGroups :=
  valid.of_positions (extent_atPositions s dims.input) (extent_atPositions t dims.kernel)

/-- The output of the convolution at the positions of `dims` is the output of `conv` at `dims`
read at its positions. -/
theorem conv_atPositions {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (batchGroups : Nat) :
    (s.atPositions dims.input).conv (t.atPositions dims.kernel) dims.atPositions stride padLow
        padHigh inputDilation dilation batchGroups =
      (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).permute
        (positionPerm (dims.output stride padLow padHigh inputDilation dilation batchGroups)) := by
  apply List.ext_getElem
  · rw [← rank_eq_length, ← rank_eq_length, rank_permute, rank_conv, rank_conv,
      rank_atPositions, rank_eq_of_equiv dims.input]
  · intro k h₁ h₂
    have hk : k < r + 2 := by
      rw [← rank_eq_length, rank_conv, rank_atPositions] at h₁
      exact h₁
    have hL := extent_conv_output dims.atPositions stride padLow padHigh inputDilation dilation
      batchGroups ⟨k, hk⟩
    have hR := extent_conv_output dims stride padLow padHigh inputDilation dilation batchGroups
      ⟨k, hk⟩
    have hE := convExtent_eq_of_positions (dims' := dims.atPositions)
      (fun p => extent_atPositions s dims.input p) (fun p => extent_atPositions t dims.kernel p)
      stride padLow padHigh inputDilation dilation batchGroups ⟨k, hk⟩
    simp only [extent] at hL
    simp only [permute, List.getElem_ofFn]
    exact hL.trans (hE.trans hR.symm)

end TorchLean.Shape

namespace TorchLean.Tensor

open Shape (Coord ConvDims)

variable {α : Type} [Storage α]

/-- An entry of `permute x σ` is the entry of `x` at any coordinate whose index along `σ i` is the
index of the output coordinate along `i`. -/
theorem permute_apply_of_index {s out : Shape} (x : Tensor α s) (σ : Equiv.Perm (Fin s.rank))
    (hout : out = s.permute σ) {c : out.Coord} {c' : s.Coord}
    (h : ∀ i : Fin s.rank, Coord.index c' (σ i).val = Coord.index c i.val) :
    permute x σ out hout c = x c' := by
  rw [permute_apply]
  congr 1
  apply Coord.ext_index
  intro k hk
  rw [Coord.index_ofFun, dite_eq_left hk]
  simp only [Fin.val_cast, Coord.val_get, Coord.index_reindexEq]
  have := h (σ.symm ⟨k, hk⟩)
  rw [Equiv.apply_symm_apply] at this
  exact this.symm

/-- Adding a function of the window cells over two equal windows in row-major order gives the same
sum when the two functions agree at cells with the same indices. -/
theorem foldl_window_congr {β : Type} [Add β] {W W' : Shape} (h : W = W') (F : W.Coord → β)
    (F' : W'.Coord → β)
    (hF : ∀ (k : W.Coord) (k' : W'.Coord), (∀ q, Coord.index k q = Coord.index k' q) →
      F k = F' k') (a : β) :
    (List.finRange W.size).foldl (fun acc i => acc + F (Coord.unlinearize i)) a =
      (List.finRange W'.size).foldl (fun acc i => acc + F' (Coord.unlinearize i)) a := by
  subst h
  have : F = F' := funext fun k => hF k k fun _ => rfl
  subst this
  rfl

/-- Two convolutions whose inputs and kernels have the same extents at each position of their
dimension numbers have the same window. -/
theorem convWindow_eq_of_positions {s t s' t' : Shape} {r : Nat} {dims : ConvDims s t r}
    {dims' : ConvDims s' t' r} (ht : ∀ p, t'.extent (dims'.kernel p) = t.extent (dims.kernel p)) :
    t'.convWindow dims' = t.convWindow dims := by
  simp only [Shape.convWindow, ht]

/-- An entry of `conv` depends only on the positions of the dimension numbers: two convolutions
whose inputs and kernels have the same extents at each position, and agree at coordinates with the
same indices at each position, agree at output coordinates with the same indices at each
position. -/
theorem conv_apply_eq_of_positions [Add α] [Mul α] [Zero α] {s t s' t' : Shape} {r : Nat}
    {dims : ConvDims s t r} {dims' : ConvDims s' t' r}
    (hs : ∀ p, s'.extent (dims'.input p) = s.extent (dims.input p))
    (ht : ∀ p, t'.extent (dims'.kernel p) = t.extent (dims.kernel p))
    {x : Tensor α s} {x' : Tensor α s'} {w : Tensor α t} {w' : Tensor α t'}
    (hx : ∀ (c : s.Coord) (c' : s'.Coord),
      (∀ p, Coord.index c' (dims'.input p).val = Coord.index c (dims.input p).val) → x' c' = x c)
    (hw : ∀ (c : t.Coord) (c' : t'.Coord),
      (∀ p, Coord.index c' (dims'.kernel p).val = Coord.index c (dims.kernel p).val) →
        w' c' = w c)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (o' : (s'.conv t' dims' stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (ho : ∀ p, Coord.index o' (dims'.input p).val = Coord.index o (dims.input p).val) :
    (conv x' w' dims' stride padLow padHigh inputDilation dilation groups batchGroups
        (valid.of_positions hs ht)) o' =
      (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid) o := by
  rw [conv_apply, conv_apply]
  refine foldl_window_congr (convWindow_eq_of_positions ht)
    (fun k => convInput x' dims' stride padLow padHigh inputDilation dilation groups batchGroups
      o' k * w' (dims'.kernelCoord (dims'.outFeature o') k))
    (fun k => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups
      o k * w (dims.kernelCoord (dims.outFeature o) k)) (fun k' k hk => ?_) 0
  have hA : ∀ p,
      dims'.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o' k' p =
        dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k p := by
    intro p
    match p with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
    | ⟨i + 2, _⟩ => simp only [ConvDims.isInputAligned, ho, hk]
  have hI : ∀ p,
      dims'.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o' k' p =
        dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p := by
    intro p
    match p with
    | ⟨0, _⟩ => simp only [ConvDims.inputIndex, ConvDims.inputOffset, ho, hs, ht]
    | ⟨1, _⟩ => simp only [ConvDims.inputIndex, ConvDims.inputOffset, ho, hk, ht]
    | ⟨i + 2, _⟩ => simp only [ConvDims.inputIndex, ConvDims.inputOffset, ho, hk]
  have hin : convInput x' dims' stride padLow padHigh inputDilation dilation groups batchGroups
      o' k' = convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups
      o k := by
    unfold convInput convSource
    by_cases hc : ∀ p,
        dims.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o k p = true ∧
          dims.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o k p <
            s.extent (dims.input p)
    · have hc' : ∀ p,
          dims'.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o' k' p =
              true ∧
            dims'.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o' k'
              p < s'.extent (dims'.input p) := fun p => by
        rw [hA, hI, hs]
        exact hc p
      simp only [dite_eq_left hc', dite_eq_left hc]
      exact hx _ _ fun p => by rw [Coord.index_ofPositions, Coord.index_ofPositions]; exact hI p
    · have hc' : ¬ ∀ p,
          dims'.isInputAligned stride padLow padHigh inputDilation dilation batchGroups o' k' p =
              true ∧
            dims'.inputIndex stride padLow padHigh inputDilation dilation groups batchGroups o' k'
              p < s'.extent (dims'.input p) := fun h => hc fun p => by
        have := h p
        rwa [hA, hI, hs] at this
      simp only [dite_eq_right hc', dite_eq_right hc]
  have hker : w' (dims'.kernelCoord (dims'.outFeature o') k') =
      w (dims.kernelCoord (dims.outFeature o) k) := by
    refine hw _ _ fun p => ?_
    rw [ConvDims.kernelCoord, ConvDims.kernelCoord, Coord.index_ofPositions,
      Coord.index_ofPositions]
    match p with
    | ⟨0, _⟩ => exact ho _
    | ⟨q + 1, _⟩ => exact hk q
  simp only [hin, hker]

/-- The output coordinate of `conv` at `dims` whose index at each position is that of a coordinate
`o` of the convolution at the positions of `dims` at the same position. -/
def convCoordOfPositions {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    {stride padLow padHigh inputDilation dilation : Fin r → Nat} {batchGroups : Nat}
    (o : ((s.atPositions dims.input).conv (t.atPositions dims.kernel) dims.atPositions stride padLow
      padHigh inputDilation dilation batchGroups).Coord) :
    (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord :=
  Coord.ofPositions (dims.output stride padLow padHigh inputDilation dilation batchGroups)
    fun p => ⟨Coord.index o p.val, by
      have h := Shape.index_conv_lt dims.atPositions o p
      rw [Shape.convExtent_eq_of_positions (fun p => Shape.extent_atPositions s dims.input p)
        (fun p => Shape.extent_atPositions t dims.kernel p)] at h
      rw [Shape.extent_conv_output]
      exact h⟩

/-- The convolution at the positions of `dims` of the input and the kernel permuted into position
order is the convolution at `dims` with its output permuted into position order. -/
theorem conv_atPositions [Add α] [Mul α] [Zero α] {s t : Shape} {r : Nat} (dims : ConvDims s t r)
    (x : Tensor α s) (w : Tensor α t)
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    conv (permute x (Shape.positionPerm dims.input) _ (s.atPositions_eq_permute _))
        (permute w (Shape.positionPerm dims.kernel) _ (t.atPositions_eq_permute _))
        dims.atPositions stride padLow padHigh inputDilation dilation groups batchGroups
        valid.atPositions =
      permute (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid)
        (Shape.positionPerm (dims.output stride padLow padHigh inputDilation dilation batchGroups))
        _ (Shape.conv_atPositions dims stride padLow padHigh inputDilation dilation
          batchGroups) := by
  refine Tensor.ext fun o => ?_
  rw [permute_apply_of_index (c' := convCoordOfPositions dims o) _ _ _ fun i => ?_]
  · refine conv_apply_eq_of_positions (fun p => Shape.extent_atPositions s dims.input p)
      (fun p => Shape.extent_atPositions t dims.kernel p) (fun c c' hc => ?_) (fun c c' hc => ?_)
      _ _ _ _ _ _ _ valid _ _ fun p => ?_
    · refine permute_apply_of_index _ _ _ fun i => ?_
      exact (hc ⟨i.val, by simpa [Shape.rank_eq_of_equiv dims.input] using i.isLt⟩).symm
    · refine permute_apply_of_index _ _ _ fun i => ?_
      exact (hc ⟨i.val, by simpa [Shape.rank_eq_of_equiv dims.kernel] using i.isLt⟩).symm
    · show _ = Coord.index (Coord.ofPositions _ _)
        (dims.output stride padLow padHigh inputDilation dilation batchGroups p).val
      rw [Coord.index_ofPositions]
      rfl
  · exact Coord.index_ofPositions _ _ _

/-- `conv_atPositions` with the bias `b` broadcast along the output features, the forward value
of the operator `Op.conv`. -/
theorem convBias_atPositions [Add α] [Mul α] [Zero α] {s t : Shape} {r : Nat}
    (dims : ConvDims s t r) (x : Tensor α s) (w : Tensor α t)
    (b : Tensor α [t.extent (dims.kernel ⟨0, by omega⟩)])
    (stride padLow padHigh inputDilation dilation : Fin r → Nat) (groups batchGroups : Nat)
    (valid : dims.Valid stride inputDilation dilation groups batchGroups) :
    conv (permute x (Shape.positionPerm dims.input) _ (s.atPositions_eq_permute _))
        (permute w (Shape.positionPerm dims.kernel) _ (t.atPositions_eq_permute _))
        dims.atPositions stride padLow padHigh inputDilation dilation groups batchGroups
        valid.atPositions +
      broadcast b ((s.atPositions dims.input).conv (t.atPositions dims.kernel) dims.atPositions
          stride padLow padHigh inputDilation dilation batchGroups)
        (fun _ => dims.atPositions.output stride padLow padHigh inputDilation dilation batchGroups
          ⟨1, by omega⟩)
        (dims.atPositions.broadcastDims_conv stride padLow padHigh inputDilation dilation
          batchGroups) =
      permute (conv x w dims stride padLow padHigh inputDilation dilation groups batchGroups valid +
          broadcast b (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)
            (fun _ => dims.output stride padLow padHigh inputDilation dilation batchGroups
              ⟨1, by omega⟩)
            (dims.broadcastDims_conv stride padLow padHigh inputDilation dilation batchGroups))
        (Shape.positionPerm (dims.output stride padLow padHigh inputDilation dilation batchGroups))
        _ (Shape.conv_atPositions dims stride padLow padHigh inputDilation dilation
          batchGroups) := by
  rw [conv_atPositions]
  refine Tensor.ext fun o => ?_
  have hi : ∀ i, Coord.index (convCoordOfPositions dims o)
      (Shape.positionPerm (dims.output stride padLow padHigh inputDilation dilation batchGroups)
        i).val = Coord.index o i.val := fun i => Coord.index_ofPositions _ _ _
  simp only [add_apply, permute_apply_of_index _ _ _ hi, broadcast_apply]
  refine congrArg (_ + ·) ?_
  erw [broadcast_apply]
  refine congrArg b (Coord.ext_index fun k hk => ?_)
  simp only [Coord.index_ofFun]
  split_ifs
  · rfl
  · simp only [Fin.val_cast, Coord.val_get]
    rw [convCoordOfPositions, Coord.index_ofPositions]
    rfl

end TorchLean.Tensor

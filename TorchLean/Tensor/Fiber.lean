/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.LastAxis
public import TorchLean.Tensor.AdjacentSwap
public import TorchLean.Tensor.Sequence
public import Mathlib.GroupTheory.Perm.Fin

@[expose] public section

universe u v w x

open TorchLean.Shape
open Coord (linearize unlinearize)
open TorchLean.Shape (rank rank_cons)
open TorchLean.Shape (size)
open TorchLean.Shape (rank_eq_length)

/-!
# Fibers along an axis and slices at a batch coordinate

The fiber of a tensor along an axis through a coordinate holds the entries whose coordinates
differ from it only at that axis. `Tensor.alongAxisEach` moves an axis last in every tensor of a
family, whose element types depend on the member, with one `Tensor.permute` by the cycle
`Fin.cycleIcc dim (rank - 1)` (`TorchLean.Shape.permute_cycleIcc` gives the moved shape), applies a
map acting on last-axis rows and moves the axis back, as softmax along a dimension does;
`Tensor.alongAxis` and `Tensor.alongAxis₂` are its cases for one and two tensors. At each
coordinate it equals that map applied to the fibers through the coordinate
(`Tensor.alongAxisEach_apply`, with the cases `Tensor.alongAxis_apply` and
`Tensor.alongAxis₂_apply` for one and two tensors). The proof compares coordinates
through their indices.

The slice of a tensor of shape `batch ++ s` at a coordinate of `batch` is a tensor of shape
`s`. A map defined by recursion on a batch prefix that acts on the outer slices separately, as the
batched attention products do, equals at each coordinate the map without batch applied to the
slices at that coordinate's batch index (`Tensor.batchwise_apply`). `Tensor.mapEach_apply` is an
instance, with the cases `Tensor.mapLeading_apply` and `Tensor.zipEach_apply` for one and two
tensors, and
`Tensor.mapLeading_eq_reshape` flattens a leading shape into one batch axis.
-/

namespace TorchLean.Shape

/-- The cycle `Fin.cycleIcc dim (s.rank - 1)` permutes the axes of `s` into the other axes in
order followed by `dim`. -/
theorem permute_cycleIcc (s : Shape) (dim : Fin s.rank) :
    s.permute (Fin.cycleIcc dim ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩) =
      s.eraseIdx dim ++ [s.extent dim] := by
  have : NeZero s.rank := NeZero.of_pos (Nat.zero_lt_of_lt dim.isLt)
  have hd := dim.isLt
  have hl : s.rank = s.length := Shape.rank_eq_length s
  have he : Shape.rank (s.eraseIdx dim) = s.rank - 1 := rank_eraseIdx dim.isLt
  have hrank : (s.eraseIdx dim).length = s.length - 1 := by
    rw [← Shape.rank_eq_length, ← Shape.rank_eq_length, rank_eraseIdx dim.isLt]
  have hera (i j : Nat) (hi : i < s.length - 1) (hj : j = if i < dim.val then i else i + 1)
      (hjs : j < s.rank) : (s.eraseIdx dim)[i]? = some (s.extent ⟨j, hjs⟩) := by
    subst hj
    rw [List.getElem?_eq_getElem (by omega)]
    exact congrArg some (extent_eraseIdx ⟨i, by omega⟩)
  apply List.ext_getElem?
  intro k
  rw [permute, List.getElem?_ofFn, List.getElem?_append, hrank]
  rcases Nat.lt_or_ge k s.rank with hk | hk
  · rw [dite_eq_left hk]
    rcases Nat.lt_or_ge k dim.val with hkd | hkd
    · rw [ite_eq_left (by omega : k < s.length - 1),
        Fin.cycleIcc_of_lt (show (⟨k, hk⟩ : Fin s.rank) < dim from Fin.lt_def.mpr hkd),
        hera k k (by omega) (ite_eq_left hkd).symm hk]
    · rcases Nat.lt_or_ge k (s.rank - 1) with hkl | hkl
      · have hsucc : (⟨k, hk⟩ + 1 : Fin s.rank) = ⟨k + 1, by omega⟩ := by
          apply Fin.ext
          rw [Fin.val_add, Fin.val_one', Nat.add_mod_mod,
            Nat.mod_eq_of_lt (show k + 1 < s.rank by omega)]
        rw [ite_eq_left (by omega : k < s.length - 1),
          Fin.cycleIcc_of_ge_of_lt (show dim ≤ (⟨k, hk⟩ : Fin s.rank) from Fin.le_def.mpr hkd)
            (show (⟨k, hk⟩ : Fin s.rank) < ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ from
              Fin.lt_def.mpr hkl),
          hsucc, hera k (k + 1) (by omega) (ite_eq_right (by omega : ¬k < dim.val)).symm (by omega)]
      · have hlast : (⟨k, hk⟩ : Fin s.rank) = ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ :=
          Fin.ext (show k = s.rank - 1 by omega)
        rw [ite_eq_right (by omega : ¬k < s.length - 1), hlast,
          Fin.cycleIcc_of_last (show dim ≤ ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ from
            Fin.le_def.mpr (show dim.val ≤ s.rank - 1 by omega)),
          show k - (s.length - 1) = 0 by omega, List.getElem?_cons_zero]
  · rw [dite_eq_right (by omega : ¬k < s.rank), ite_eq_right (by omega : ¬k < s.length - 1)]
    exact (List.getElem?_eq_none (by simp only [List.length_singleton]; omega)).symm

namespace Coord

/-- Moving along a row replaces the index along the last axis and keeps the others. -/
theorem index_updateLast : {s : Shape} → (c : s.Coord) → (j : Fin s.rowWidth) → (k : Nat) →
    index (updateLast c j) k = if k + 1 = s.rank then j.val else index c k
  | .scalar, _, _, _ => by simp
  | .dim _ .scalar, _, _, 0 => by simp [updateLast]
  | .dim _ .scalar, _, _, _ + 1 => by simp [updateLast, index_succ]
  | .dim _ (.dim _ _), _, _, 0 => by simp [updateLast]
  | .dim _ (.dim n s), c, j, k + 1 => by
      show index (updateLast (s := .dim n s) c.2 j) k = _
      rw [index_updateLast c.2 j k]
      simp [index_succ]

/-- The last index of a coordinate is its index along the last axis. -/
theorem val_getLast {s : Shape} (c : s.Coord) :
    (getLast c).val = index c (s.rank - 1) := by
  cases s with
  | scalar => rfl
  | dim n s =>
      have h := index_updateLast c (getLast c) (Shape.rank (Shape.dim n s) - 1)
      rw [updateLast_getLast, ite_eq_left (by simp only [Shape.rank_cons]; omega)] at h
      exact h.symm

/-- Moving along a row replaces the last index. -/
theorem toList_updateLast {s : Shape} (hs : s ≠ .scalar) (c : s.Coord) (j : Fin s.rowWidth) :
    Coord.toList s (updateLast c j) = (Coord.toList s c).dropLast ++ [j.val] := by
  induction s with
  | scalar => exact absurd rfl hs
  | dim n s ih =>
      cases s with
      | scalar => rfl
      | dim m s =>
          change c.1.val :: Coord.toList _ (updateLast c.2 j) = _
          rw [ih (List.cons_ne_nil _ _) c.2 j]
          rfl

/-- Reinserting an index along `axis` inserts it into the indices of the other axes. -/
theorem toList_axisEquiv_symm (axis : Nat) {s : Shape} [AxisInBounds axis s]
    (j : Fin (s.axisSize axis)) (c : Shape.Coord (s.eraseIdx axis)) :
    Coord.toList s ((axisEquiv axis (shape := s)).symm (j, c)) =
      (Coord.toList _ c).insertIdx axis j.val := by
  induction s generalizing axis with
  | scalar => exact absurd (inferInstance : AxisInBounds axis .scalar).proof (Nat.not_lt_zero axis)
  | dim n s ih =>
      cases axis with
      | zero => rfl
      | succ axis =>
          have : AxisInBounds axis s :=
            ⟨Nat.lt_of_succ_lt_succ (inferInstance : AxisInBounds (axis + 1) (.dim n s)).proof⟩
          exact congrArg (c.1.val :: ·) (ih axis j c.2)

/-- The coordinates of the other axes keep every index but the one at `axis`. -/
theorem toList_axisEquiv_snd (axis : Nat) {s : Shape} [AxisInBounds axis s]
    (c : s.Coord) :
    Coord.toList _ (axisEquiv axis (shape := s) c).2 =
      (Coord.toList s c).eraseIdx axis := by
  conv_rhs => rw [← (axisEquiv axis (shape := s)).symm_apply_apply c]
  rw [toList_axisEquiv_symm, List.eraseIdx_insertIdx_self]

/-- The index `Coord.axisEquiv` separates is the index at `axis`. -/
theorem val_axisEquiv_fst_eq_getElem (axis : Nat) {s : Shape} [AxisInBounds axis s] (c : s.Coord)
    (h : axis < (Coord.toList s c).length) :
    (axisEquiv axis (shape := s) c).1.val = (Coord.toList s c)[axis] := by
  have e := toList_axisEquiv_symm axis
    (axisEquiv axis (shape := s) c).1
    (axisEquiv axis (shape := s) c).2
  rw [Prod.mk.eta, Equiv.symm_apply_apply] at e
  exact ((List.getElem_of_eq e h).trans (List.getElem_insertIdx_self _)).symm

end Coord

end TorchLean.Shape

namespace TorchLean.Tensor

variable {α : Type u} [Storage α]

/-- The fiber of `tensor` along `dim` through `c`: its entries at the coordinates that differ
from `c` only at `dim`, in index order. -/
def fiber {s : Shape} (tensor : Tensor α s) (dim : Fin s.rank)
    (c : s.Coord) : Tensor α [s.axisSize dim] :=
  ofFn fun j => tensor ((Coord.axisEquiv dim (shape := s)).symm
    (j, (Coord.axisEquiv dim (shape := s) c).2))

/-- Reading a fiber reads the tensor with the index at `dim` replaced. -/
theorem fiber_apply {s : Shape} (tensor : Tensor α s) (dim : Fin s.rank)
    (c : s.Coord) (j : Shape.Coord [s.axisSize dim]) :
    tensor.fiber dim c j = tensor ((Coord.axisEquiv dim (shape := s)).symm
      (j.1, (Coord.axisEquiv dim (shape := s) c).2)) :=
  ofFn_apply _ j

/-- A shape-polymorphic map of a family of vectors reads equal entries from families that agree
after a cast of their length. -/
private theorem getScalar_cast {ι : Type} {γ : ι → Type v} [∀ i, Storage (γ i)]
    (map : ∀ {s : Shape}, ((i : ι) → Tensor (γ i) s) → Tensor α s)
    {m n : Nat} (h : m = n) {xs : (i : ι) → Tensor (γ i) [m]} {xs' : (i : ι) → Tensor (γ i) [n]}
    (hxs : ∀ i j, (xs i).getScalar j = (xs' i).getScalar (Fin.cast h j)) (j : Fin m) :
    (map xs).getScalar j = (map xs').getScalar (Fin.cast h j) := by
  subst h
  have hx : xs = xs' := funext fun i => Tensor.ext fun c => by
    simpa only [getScalar_eq_apply, Fin.cast_eq_self] using hxs i c.1
  rw [hx, Fin.cast_eq_self]

/-- `kernel` of a family of tensors, whose element types depend on the member, applied along
`dim`: one `permute` by `Fin.cycleIcc dim (s.rank - 1)` moves `dim` last in every member, `kernel`
acts on the last-axis rows and a second `permute` moves the axis back. -/
def alongAxisEach {ι : Type} {γ : ι → Type v} [storage : ∀ i, Storage (γ i)] {s : Shape}
    (dim : Fin s.rank)
    (kernel : ∀ {t : Shape}, ((i : ι) → Tensor (γ i) t) → Tensor α t)
    (xs : (i : ι) → Tensor (γ i) s) : Tensor α s :=
  if dim.val + 1 = s.rank then kernel xs else
    let σ := Fin.cycleIcc dim ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩
    permute (kernel fun i => permute (xs i) σ (s.permute σ) rfl) (s.unpermute σ rfl) s
      (s.permute_unpermute σ rfl).symm

/-- `kernel` applied along `dim`, the `alongAxisEach` of one tensor. -/
def alongAxis {s : Shape} (dim : Fin s.rank) (kernel : ∀ {t : Shape}, Tensor α t → Tensor α t)
    (x : Tensor α s) : Tensor α s :=
  alongAxisEach (ι := Unit) (γ := fun _ => α) dim (fun xs => kernel (xs ())) fun _ => x

/-- The storages of the element types `cond b α β` of the members of a pair of tensors. -/
@[instance_reducible] def condStorage (β : Type u) [Storage β] : (b : Bool) → Storage (cond b α β)
  | true => ‹Storage α›
  | false => ‹Storage β›

/-- `kernel` of two tensors applied along `dim`, the `alongAxisEach` of a pair. -/
def alongAxis₂ {β : Type u} [Storage β] {s : Shape} (dim : Fin s.rank)
    (kernel : ∀ {t : Shape}, Tensor α t → Tensor β t → Tensor α t) (x : Tensor α s)
    (y : Tensor β s) : Tensor α s :=
  alongAxisEach (ι := Bool) (γ := fun b => cond b α β) (storage := condStorage β) dim
    (fun xs => kernel (xs true) (xs false)) fun b => match b with | true => x | false => y

/-- Along the last axis, `alongAxisEach` applies the kernel to the family itself. -/
theorem alongAxisEach_of_last {ι : Type} {γ : ι → Type v} [storage : ∀ i, Storage (γ i)]
    {s : Shape}
    (dim : Fin s.rank) (kernel : ∀ {t : Shape}, ((i : ι) → Tensor (γ i) t) → Tensor α t)
    (xs : (i : ι) → Tensor (γ i) s) (h : dim.val + 1 = s.rank) :
    alongAxisEach dim kernel xs = kernel xs :=
  ite_eq_left h

/-- Along the last axis, `alongAxis` applies the kernel to the tensor itself. -/
theorem alongAxis_of_last {s : Shape} (dim : Fin s.rank)
    (kernel : ∀ {t : Shape}, Tensor α t → Tensor α t) (x : Tensor α s)
    (h : dim.val + 1 = s.rank) : alongAxis dim kernel x = kernel x :=
  alongAxisEach_of_last (γ := fun _ => α) dim (fun xs => kernel (xs ())) _ h

/-- Along the last axis, `alongAxis₂` applies the kernel to the two tensors themselves. -/
theorem alongAxis₂_of_last {β : Type u} [Storage β] {s : Shape} (dim : Fin s.rank)
    (kernel : ∀ {t : Shape}, Tensor α t → Tensor β t → Tensor α t) (x : Tensor α s)
    (y : Tensor β s) (h : dim.val + 1 = s.rank) : alongAxis₂ dim kernel x y = kernel x y :=
  alongAxisEach_of_last (γ := fun b => cond b α β) (storage := condStorage β) dim
    (fun xs => kernel (xs true) (xs false)) _ h

/-- A coordinate with index `j` along `dim` and the indices of `c` along the other axes is
rebuilt by `Coord.axisEquiv` from `j` and the other indices of `c`. -/
private theorem eq_axisCoordinateEquiv_symm {s : Shape} (dim : Fin s.rank) {p c : s.Coord}
    {j : Fin (s.axisSize dim)} (hdim : Shape.Coord.index p dim = j.val)
    (hother : ∀ k < s.rank, k ≠ dim.val → Shape.Coord.index p k = Shape.Coord.index c k) :
    p = (Coord.axisEquiv dim (shape := s)).symm
      (j, (Coord.axisEquiv dim (shape := s) c).2) := by
  rw [Equiv.eq_symm_apply]
  refine Prod.ext (Fin.ext ?_) (Shape.Coord.ext_index fun k hk => ?_)
  · rw [Shape.Coord.val_axisEquiv_fst_eq_getElem dim p
      (by rw [Shape.Coord.length_toList, ← Shape.rank_eq_length]; exact dim.isLt),
      Shape.Coord.getElem_toList, hdim]
  · have hd := dim.isLt
    have hk' : k < s.rank - 1 := Shape.rank_eraseIdx dim.isLt ▸ hk
    rw [Coord.index_axisEquiv_snd, Coord.index_axisEquiv_snd]
    split_ifs with h
    · exact hother k (by omega) (by omega)
    · exact hother (k + 1) (by omega) (by omega)

/-- Suppose `pull` sends the row through `q` to the fiber through `c` along `dim`. Then a map of a
family acting on last-axis rows, read at `q` of the family whose entries are those of `xs` at
`pull`, is its value on the fibers through `c`. -/
private theorem rowwise_fiber {ι : Type} {γ : ι → Type v} [∀ i, Storage (γ i)]
    (map : ∀ {s : Shape}, ((i : ι) → Tensor (γ i) s) → Tensor α s)
    (outer : ∀ {m n : Nat} {s : Shape} (xs : (i : ι) → Tensor (γ i) (.dim (m + 1) (.dim n s))),
      map xs = Tensor.stackLeading fun j => map fun i => (xs i).unstack j)
    {s t : Shape} (dim : Fin s.rank) (hne : t ≠ .scalar) (hw : t.rowWidth = s.axisSize dim)
    {xs : (i : ι) → Tensor (γ i) s} {xs' : (i : ι) → Tensor (γ i) t}
    (pull : t.Coord → s.Coord) (hxs : ∀ i p, xs' i p = xs i (pull p)) (q : t.Coord) (c : s.Coord)
    (hdim : ∀ j, Shape.Coord.index (pull (Shape.Coord.updateLast q j)) dim = j.val)
    (hother : ∀ j, ∀ k < s.rank, k ≠ dim.val →
      Shape.Coord.index (pull (Shape.Coord.updateLast q j)) k = Shape.Coord.index c k)
    (hlast : (Shape.Coord.getLast q).val = Shape.Coord.index c dim) :
    map xs' q = (map fun i => (xs i).fiber dim c).getScalar
      (Coord.axisEquiv dim (shape := s) c).1 := by
  have hc : Fin.cast hw (Shape.Coord.getLast q) =
      (Coord.axisEquiv dim (shape := s) c).1 :=
    Fin.ext (by
      rw [Fin.val_cast, hlast, Shape.Coord.val_axisEquiv_fst_eq_getElem dim c
        (by rw [Shape.Coord.length_toList, ← Shape.rank_eq_length]; exact dim.isLt),
        Shape.Coord.getElem_toList])
  have hrow (i : Fin t.rowWidth) : pull (Shape.Coord.updateLast q i) =
      (Coord.axisEquiv dim (shape := s)).symm
        (Fin.cast hw i, (Coord.axisEquiv dim (shape := s) c).2) :=
    eq_axisCoordinateEquiv_symm dim (hdim i) (hother i)
  rw [rowwise_apply_of_ne map outer hne, ← hc]
  refine getScalar_cast map hw (fun i j => ?_) _
  rw [getScalar_eq_apply, getScalar_eq_apply, row_apply, hxs, hrow, fiber_apply]

/-- A shape-polymorphic map of a family acting on last-axis rows (`rowwise_apply_of_ne`), applied
along `dim` by `alongAxisEach`, is read at `c` as its value on the fibers through `c`. -/
theorem alongAxisEach_apply {ι : Type} {γ : ι → Type v} [storage : ∀ i, Storage (γ i)]
    (map : ∀ {s : Shape}, ((i : ι) → Tensor (γ i) s) → Tensor α s)
    (outer : ∀ {m n : Nat} {s : Shape} (xs : (i : ι) → Tensor (γ i) (.dim (m + 1) (.dim n s))),
      map xs = Tensor.stackLeading fun j => map fun i => (xs i).unstack j)
    {s : Shape} (dim : Fin s.rank) (xs : (i : ι) → Tensor (γ i) s) (c : s.Coord) :
    alongAxisEach dim map xs c =
      (map fun i => (xs i).fiber dim c).getScalar (Coord.axisEquiv dim (shape := s) c).1 := by
  have : NeZero s.rank := NeZero.of_pos (Nat.zero_lt_of_lt dim.isLt)
  have hd := dim.isLt
  have hle : dim ≤ ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ :=
    Fin.le_iff_val_le_val.mpr (by simp only; omega)
  have hshape := s.permute_cycleIcc dim
  by_cases hlast : dim.val + 1 = s.rank
  · have hs : s = s.eraseIdx dim ++ [s.extent dim] := by
      rw [← hshape, show (⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ : Fin s.rank) = dim from
        Fin.ext (by simp only; omega), Fin.cycleIcc_eq]
      exact (Shape.permute_refl s).symm
    rw [alongAxisEach, ite_eq_left hlast]
    refine rowwise_fiber map outer dim (t := s) (fun h => ?_)
      ((congrArg Shape.rowWidth hs).trans
        (by rw [Shape.rowWidth_append_singleton, Shape.axisSize_eq_extent]))
      id (fun _ _ => rfl) c c (fun j => ?_) (fun j k hk hkd => ?_) ?_
    · subst h
      exact dim.elim0
    · rw [id, Shape.Coord.index_updateLast, ite_eq_left hlast]
    · rw [id, Shape.Coord.index_updateLast, ite_eq_right (by omega)]
    · rw [Shape.Coord.val_getLast]
      exact congrArg (Shape.Coord.index c) (by omega)
  · simp only [alongAxisEach, ite_eq_right hlast]
    rw [permute_apply]
    set σ := Fin.cycleIcc dim ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ with hσdef
    have hσ : σ.symm dim = ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ :=
      (Equiv.symm_apply_eq _).mpr (Fin.cycleIcc_of_last hle).symm
    have hne : s.permute σ ≠ .scalar := by
      rw [hshape]
      exact List.concat_ne_nil _ _
    have hw : (s.permute σ).rowWidth = s.axisSize dim := by
      rw [hshape, Shape.rowWidth_append_singleton, Shape.axisSize_eq_extent]
    refine rowwise_fiber map outer dim hne hw _ (fun i p => permute_apply (xs i) σ _ rfl p) _ c
      (fun j => ?_) (fun j k hk hkd => ?_) ?_
    · simp only [Shape.Coord.index_ofFun, dite_eq_left dim.isLt, Fin.val_cast, Shape.Coord.val_get,
        Shape.Coord.index_reindexEq, Shape.Coord.index_updateLast, Fin.eta, hσ,
        Shape.rank_permute]
      rw [ite_eq_left (by omega)]
    · have hk' : σ.symm ⟨k, hk⟩ ≠ ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ := by
        rw [← hσ]
        exact fun h => hkd (congrArg Fin.val (σ.symm.injective h))
      have hk'' : (σ.symm ⟨k, hk⟩).val + 1 ≠ s.rank := fun h => hk' (Fin.ext (by simp only; omega))
      simp only [Shape.Coord.index_ofFun, dite_eq_left hk, Fin.val_cast, Shape.Coord.val_get,
        Shape.Coord.index_reindexEq, Shape.Coord.index_updateLast, Shape.rank_permute,
        ite_eq_right hk'']
      rw [dite_eq_left (σ.symm ⟨k, hk⟩).isLt]
      exact congrArg (fun x : Fin s.rank => Shape.Coord.index c x.val) (σ.apply_symm_apply ⟨k, hk⟩)
    · rw [Shape.Coord.val_getLast, Shape.Coord.index_ofFun,
        dite_eq_left (by simp only [Shape.rank_permute]; omega)]
      simp only [Fin.val_cast, Shape.Coord.val_get, Shape.Coord.index_reindexEq]
      have hk : (⟨(s.permute σ).rank - 1, by simp only [Shape.rank_permute]; omega⟩ : Fin s.rank) =
          ⟨s.rank - 1, Nat.sub_one_lt_of_lt dim.isLt⟩ := Fin.ext (by simp only [Shape.rank_permute])
      exact congrArg (fun x : Fin s.rank => Shape.Coord.index c x.val)
        ((congrArg σ hk).trans (Fin.cycleIcc_of_last hle))

/-- A shape-polymorphic map of two tensors acting on last-axis rows, applied along `dim` by
`alongAxis₂`, is read at `c` as its value on the fibers through `c`. -/
theorem alongAxis₂_apply {β : Type u} [Storage β]
    (map : ∀ {s : Shape}, Tensor α s → Tensor β s → Tensor α s)
    (outer : ∀ {m n : Nat} {s : Shape} (first : Tensor α (.dim (m + 1) (.dim n s)))
      (second : Tensor β (.dim (m + 1) (.dim n s))),
      map first second = Tensor.stackLeading fun i => map (first.unstack i) (second.unstack i))
    {s : Shape} (dim : Fin s.rank) (first : Tensor α s) (second : Tensor β s)
    (c : s.Coord) :
    alongAxis₂ dim map first second c =
      (map (first.fiber dim c) (second.fiber dim c)).getScalar
        (Coord.axisEquiv dim (shape := s) c).1 :=
  alongAxisEach_apply (γ := fun b => cond b α β) (storage := condStorage β)
    (fun xs => map (xs true) (xs false)) (fun xs => outer (xs true) (xs false)) dim
    (fun b => match b with | true => first | false => second) c

/-- A shape-polymorphic map acting on last-axis rows, applied along `dim` by `alongAxis`, is read
at `c` as its value on the fiber through `c`. -/
theorem alongAxis_apply (kernel : ∀ {s : Shape}, Tensor α s → Tensor α s)
    (outer : ∀ {m n : Nat} {s : Shape} (x : Tensor α (.dim (m + 1) (.dim n s))),
      kernel x = Tensor.stackLeading fun i => kernel (x.unstack i))
    {s : Shape} (dim : Fin s.rank) (x : Tensor α s) (c : s.Coord) :
    alongAxis dim kernel x c =
      (kernel (x.fiber dim c)).getScalar (Coord.axisEquiv dim (shape := s) c).1 :=
  alongAxisEach_apply (γ := fun _ => α) (fun xs => kernel (xs ())) (fun xs => outer (xs ())) dim
    (fun _ => x) c

/-- The slice of `tensor` at the batch coordinate `b`. -/
def batchSlice {batch s : Shape} (tensor : Tensor α (batch ++ s)) (b : batch.Coord) :
    Tensor α s :=
  Tensor.ofCoordFn fun q => tensor ((Coord.appendEquiv batch s).symm (b, q))

/-- Reading a batch slice reads the tensor at the batch coordinate followed by the coordinate. -/
theorem batchSlice_apply {batch s : Shape} (tensor : Tensor α (batch ++ s)) (b : batch.Coord)
    (q : s.Coord) :
    tensor.batchSlice b q = tensor ((Coord.appendEquiv batch s).symm (b, q)) :=
  Tensor.get_ofCoordFn _ q

/-- Without batch axes the slice is the tensor. -/
theorem batchSlice_unit {s : Shape} (tensor : Tensor α s) (b : Shape.Coord []) :
    tensor.batchSlice b = tensor :=
  Tensor.ext fun q => Tensor.get_ofCoordFn _ q

/-- The slice at `(i, b)` is the slice at `b` of the outer slice `i`. -/
theorem batchSlice_mk {n : Nat} {batch s : Shape}
    (tensor : Tensor α ((Shape.dim n batch) ++ s)) (i : Fin n) (b : batch.Coord) :
    tensor.batchSlice (i, b) = (tensor.unstack i).batchSlice b :=
  Tensor.ext fun q => by
    rw [batchSlice_apply, batchSlice_apply, Tensor.unstack_apply]
    rfl

/-- A map of tensors with a shared batch prefix that acts separately on the slices of the
outermost batch axis equals, at each coordinate, the map without batch applied to the slices at
that coordinate's batch index. -/
theorem batchwise_apply {ι : Type} {β : Type v} [Storage β] {shapes : ι → Shape} {t : Shape}
    (map : ∀ {batch : Shape}, ((i : ι) → Tensor α (batch ++ (shapes i))) →
      Tensor β (batch ++ t))
    (outer : ∀ {n : Nat} {batch : Shape}
      (inputs : (i : ι) → Tensor α ((Shape.dim n batch) ++ (shapes i))),
      map inputs = Tensor.stackLeading fun j => map fun i => (inputs i).unstack j)
    {batch : Shape} (inputs : (i : ι) → Tensor α (batch ++ (shapes i)))
    (c : (batch ++ t).Coord) :
    map inputs c =
      let split := Coord.appendEquiv batch t
        c
      map (batch := .scalar) (fun i => (inputs i).batchSlice split.1) split.2 := by
  induction batch with
  | scalar =>
      have h : (fun i => (inputs i).batchSlice PUnit.unit) = inputs :=
        funext fun i => Tensor.ext fun q => Tensor.get_ofCoordFn _ q
      exact congrArg (fun inputs => map (batch := .scalar) inputs c) h.symm
  | dim n batch ih =>
      rw [outer, Tensor.stackLeading_apply, ih]
      exact congrArg (fun inputs => map (batch := .scalar) inputs _)
        (funext fun i => (batchSlice_mk (inputs i) c.1 _).symm)

/-- Reading `mapEach` reads the map on the slices of the family at the leading part of the
coordinate. -/
theorem mapEach_apply {ι : Type} {β : Type v} [Storage β] (leading : Shape) {shapes : ι → Shape}
    {outShape : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) (c : (leading ++ outShape).Coord) :
    mapEach leading f xs c =
      let split := Coord.appendEquiv leading outShape
        c
      f (fun i => (xs i).batchSlice split.1) split.2 :=
  batchwise_apply (fun {batch} inputs => mapEach batch f inputs) (fun _ => rfl) xs c

/-- Reading `mapLeading` reads the map on the slice at the leading part of the coordinate. -/
theorem mapLeading_apply {β : Type v} [Storage β] (leading : Shape) {inShape outShape : Shape}
    (f : Tensor α inShape → Tensor β outShape) (x : Tensor α (leading ++ inShape))
    (c : (leading ++ outShape).Coord) :
    mapLeading leading f x c =
      let split := Coord.appendEquiv leading outShape
        c
      f (x.batchSlice split.1) split.2 :=
  mapEach_apply (ι := Unit) (shapes := fun _ => inShape) leading (fun xs => f (xs ()))
    (fun _ => x) c

/-- Reading `zipEach` reads the map on the slices of both operands at the leading part of the
coordinate. -/
theorem zipEach_apply {β : Type v} [Storage β] (leading : Shape) {leftShape rightShape : Shape}
    (outShape : Shape) (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (leading ++ leftShape)) (right : Tensor α (leading ++ rightShape))
    (c : (leading ++ outShape).Coord) :
    zipEach leading outShape f left right c =
      let split := Coord.appendEquiv leading outShape
        c
      f (left.batchSlice split.1) (right.batchSlice split.1) split.2 :=
  mapEach_apply (ι := Bool) (shapes := fun b => cond b leftShape rightShape) leading
    (fun xs => f (xs true) (xs false)) (fun b => match b with | true => left | false => right) c

/-- Mapping over the leading shape `L` is mapping over one batch axis of `L.size` slices, between
the row-major views of the inputs and of the result, for any map `f` and any family. -/
theorem mapEach_eq_reshape {ι : Type} {β : Type v} [Storage β] (L : Shape) {shapes : ι → Shape}
    {t : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β t)
    (xs : (i : ι) → Tensor α (L ++ shapes i))
    (h₁ : ∀ i, (L ++ shapes i).size = Shape.size (L.size :: shapes i))
    (h₂ : Shape.size (L.size :: t) = (L ++ t).size) :
    mapEach L f xs = reshape (mapEach [L.size] f fun i => reshape (xs i) _ (h₁ i)) _ h₂ := by
  apply Tensor.ext
  intro c
  obtain ⟨⟨b, d⟩, hc⟩ := (Coord.appendEquiv L t).symm.surjective
    c
  have hc' : c = ((Coord.appendEquiv L t).symm (b, d)) := by rw [hc]
  subst hc'
  let b₀ : Shape.Coord [L.size] := Coord.unlinearize ⟨(Coord.linearize b).val,
    by
      rw [Shape.size_vector]
      exact (Coord.linearize b).isLt⟩
  have hb₀ : (Coord.linearize b₀).val = (Coord.linearize b).val := by
    show (Coord.linearize (Coord.unlinearize _)).val = _
    rw [Coord.linearize_unlinearize]
  have hout : Coord.unlinearize (Fin.cast h₂.symm (Coord.linearize
      ((Coord.appendEquiv L t).symm (b, d)))) =
      ((Coord.appendEquiv [L.size] t).symm (b₀, d)) := by
    apply Coord.linearize_injective
    apply Fin.ext
    simp only [Coord.linearize_unlinearize, Fin.val_cast]
    rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_appendEquiv_symm_val, hb₀]
  rw [reshape_apply, hout, mapEach_apply, mapEach_apply]
  simp only [Equiv.apply_symm_apply]
  have hslice : (fun i => (xs i).batchSlice b) =
      fun i => (reshape (xs i) ([L.size] ++ shapes i) (h₁ i)).batchSlice b₀ := by
    funext i
    apply Tensor.ext
    intro q
    rw [batchSlice_apply, batchSlice_apply, reshape_apply]
    congr 1
    apply Coord.linearize_injective
    apply Fin.ext
    simp only [Coord.linearize_unlinearize, Fin.val_cast]
    rw [Coord.linearize_appendEquiv_symm_val, Coord.linearize_appendEquiv_symm_val, hb₀]
  rw [hslice]

/-- Mapping over the leading shape `L` is mapping over one batch axis of `L.size` slices, between
the row-major views of the input and of the result, for any map `f`. -/
theorem mapLeading_eq_reshape {β : Type v} [Storage β] (L : Shape) {s t : Shape}
    (f : Tensor α s → Tensor β t)
    (x : Tensor α (L ++ s)) (h₁ : (L ++ s).size = Shape.size (L.size :: s))
    (h₂ : Shape.size (L.size :: t) = (L ++ t).size) :
    mapLeading L f x = reshape (mapLeading [L.size] f (reshape x _ h₁)) _ h₂ :=
  mapEach_eq_reshape (ι := Unit) (shapes := fun _ => s) L (fun xs => f (xs ())) (fun _ => x)
    (fun _ => h₁) h₂

/-- `mapEach` computed over one batch axis of `L.size` slices of the row-major views
(`mapEach_eq_reshape`): every block is one contiguous copy out of its input, where the recursion
of `mapEach` over a leading shape of rank two or more copies the whole outer slice again for every
inner index. -/
def mapEachFast {ι : Type} {α : Type u} [Storage α] {β : Type v} [Storage β] (leading : Shape)
    {shapes : ι → Shape}
    {outShape : Shape} (f : ((i : ι) → Tensor α (shapes i)) → Tensor β outShape)
    (xs : (i : ι) → Tensor α (leading ++ shapes i)) : Tensor β (leading ++ outShape) :=
  match leading with
  | .scalar => f xs
  | .dim n rest => reshape (Tensor.stackLeading fun j : Fin (Shape.size (.dim n rest)) =>
      f fun i => Tensor.unstack (reshape (xs i) (Shape.size (.dim n rest) :: shapes i)
        (Shape.size_append _ _)) j) _
      (Shape.size_append _ _).symm

/-- Compiled code runs `mapEachFast` in place of `mapEach`. -/
@[csimp] theorem mapEach_eq_mapEachFast : @mapEach = @mapEachFast := by
  funext ι α _ β _ leading shapes outShape f xs
  cases leading with
  | scalar => rfl
  | dim n rest =>
      exact mapEach_eq_reshape (.dim n rest) f xs (fun _ => Shape.size_append _ _)
        (Shape.size_append _ _).symm

/-- `mapLeading` on `mapEachFast`. `mapLeading` and `zipEach` are compiled in `Tensor.Sequence`,
before `mapEach_eq_mapEachFast` exists, so their own compiled code calls `mapEach`; their `csimp`
theorems below send every caller compiled after this module to these forms instead. -/
def mapLeadingFast {α : Type u} [Storage α] {β : Type v} [Storage β] (leading : Shape)
    {inShape outShape : Shape} (f : Tensor α inShape → Tensor β outShape)
    (x : Tensor α (leading ++ inShape)) : Tensor β (leading ++ outShape) :=
  mapEachFast (ι := Unit) leading (fun xs => f (xs ())) fun _ => x

/-- Compiled code runs `mapLeadingFast` in place of `mapLeading`. -/
@[csimp] theorem mapLeading_eq_mapLeadingFast : @mapLeading = @mapLeadingFast := by
  funext α _ β _ leading inShape outShape f x
  unfold mapLeading mapLeadingFast
  rw [mapEach_eq_mapEachFast]

/-- `zipEach` on `mapEachFast` (see `mapLeadingFast`). -/
def zipEachFast {α : Type u} [Storage α] {β : Type v} [Storage β] (leading : Shape)
    {leftShape rightShape : Shape} (outShape : Shape)
    (f : Tensor α leftShape → Tensor α rightShape → Tensor β outShape)
    (left : Tensor α (leading ++ leftShape)) (right : Tensor α (leading ++ rightShape)) :
    Tensor β (leading ++ outShape) :=
  mapEachFast (ι := Bool) (shapes := fun b => cond b leftShape rightShape) leading
    (fun xs => f (xs true) (xs false)) fun b => match b with | true => left | false => right

/-- Compiled code runs `zipEachFast` in place of `zipEach`. -/
@[csimp] theorem zipEach_eq_zipEachFast : @zipEach = @zipEachFast := by
  funext α _ β _ leading leftShape rightShape outShape f left right
  unfold zipEach zipEachFast
  rw [mapEach_eq_mapEachFast]
  rfl

end TorchLean.Tensor

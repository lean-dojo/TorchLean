/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Reduce.Backward

/-!
# The kept and listed axes of a reduction

A reduction of `s` over `dims` keeps the axes of `s.eraseAxes dims` and reduces over those of
`s.selectAxes dims`. This module places both among the axes of `s` and relates coordinates and
broadcasts across them, for every shape and list of axes.

* `Shape.keptAxis` and `Shape.listedAxis` place the axes of the reduced and the selected shape
  among the axes of `s`, `Tensor.keptCoord` and `Tensor.listedCoord` read a coordinate of `s` on
  them, and `Shape.broadcastDims_eraseAxes` and `Shape.broadcastDims_selectAxes` broadcast those
  shapes back to `s`, reading at those coordinates (`Tensor.broadcast_keptAxis_apply`,
  `Tensor.broadcast_listedAxis_apply`).
* A reduction reads each input coordinate once: at the output coordinate it broadcasts from along
  `Shape.reduceAxes` and at its listed coordinate (`Tensor.broadcastSource_reduceSource`,
  `Tensor.reduceSource_broadcastSource_listedCoord`). An entry of a sum is therefore the sum of its
  fiber (`Tensor.reduce_sum_apply_eq_sum`, `Tensor.reduce_sum_apply_eq_sum_ite`), with or without
  `keepdim`; over every axis but `dim` it sums the entries with that index along `dim`
  (`Tensor.reduce_sum_otherAxes_apply`).
* `Shape.axesFrom s axis` lists the axes from `axis` on, PyTorch's `normalized_shape = s[axis:]`;
  the row-major index of a coordinate splits into its index along them and the index of the prefix
  it lies over (`Tensor.linearize_val_split`).
* Rows of a reshaped tensor read the entries of the source (`Normalization.reduceSource_row`,
  `Tensor.sum_reshape_row`), and a channel vector broadcast along an axis, or repeated along the
  rows of a `[channels, positions]` matrix and reshaped, reads its entry at the index along that
  axis (`Tensor.broadcast_axis_apply`, `Tensor.reshape_broadcast_eq_broadcast`).
-/

@[expose] public section

open TorchLean.Shape.Coord (linearize unlinearize unlinearize_linearize)
open TorchLean.Shape (rank rank_eq_length size size_cons)
open TorchLean.Shape (size_eq_prod size_nil)
open TorchLean.Shape.Coord (index_appendEquiv_snd)

namespace TorchLean.Shape

/-- The axis of `s` that is axis `i` of `s.eraseAxes dims`. -/
def keptAxis (s : Shape) (dims : List (Fin s.rank)) (i : Fin (s.eraseAxes dims).rank) :
    Fin s.rank :=
  (s.otherAxes dims)[i.val]'(by simpa [eraseAxes, Shape.rank_eq_length] using i.isLt)

/-- The axis of `s` that is axis `i` of `s.selectAxes dims`. -/
def listedAxis (s : Shape) (dims : List (Fin s.rank)) (i : Fin (s.selectAxes dims).rank) :
    Fin s.rank :=
  (s.sortedAxes dims)[i.val]'(by simpa [selectAxes, Shape.rank_eq_length] using i.isLt)

/-- Axis `i` of `s.eraseAxes dims` has the extent of the axis of `s` it keeps. -/
theorem extent_keptAxis (s : Shape) (dims : List (Fin s.rank))
    (i : Fin (s.eraseAxes dims).rank) :
    (s.eraseAxes dims).extent i = s.extent (s.keptAxis dims i) := by
  simp [extent, eraseAxes, keptAxis]

/-- Axis `i` of `s.selectAxes dims` has the extent of the axis of `s` it lists. -/
theorem extent_listedAxis (s : Shape) (dims : List (Fin s.rank))
    (i : Fin (s.selectAxes dims).rank) :
    (s.selectAxes dims).extent i = s.extent (s.listedAxis dims i) := by
  simp [extent, selectAxes, listedAxis]

/-- A reduction leaves a shape that broadcasts back along the axes it keeps. -/
theorem broadcastDims_eraseAxes (s : Shape) (dims : List (Fin s.rank)) :
    BroadcastDims (s.eraseAxes dims) s (s.keptAxis dims) where
  strictMono _ _ hij :=
    List.pairwise_iff_getElem.mp (s.pairwise_otherAxes dims) _ _ _ _ hij
  extent_eq i := Or.inr (s.extent_keptAxis dims i)

/-- Selecting the axes `dims` of `s` gives a shape that broadcasts back to `s` along them. -/
theorem broadcastDims_selectAxes (s : Shape) (dims : List (Fin s.rank)) :
    BroadcastDims (s.selectAxes dims) s (s.listedAxis dims) where
  strictMono _ _ hij :=
    List.pairwise_iff_getElem.mp (s.pairwise_sortedAxes dims) _ _ _ _ hij
  extent_eq i := Or.inr (s.extent_listedAxis dims i)

/-- Complementing `[d]` twice among the axes of `s` gives `[d]`. -/
theorem otherAxes_otherAxes_singleton (s : Shape) (d : Fin s.rank) :
    s.otherAxes (s.otherAxes [d]) = [d] := by
  have h : s.otherAxes (s.otherAxes [d]) = s.sortedAxes [d] := by
    unfold otherAxes sortedAxes
    apply List.filter_congr
    intro x _
    simp
  rw [h, sortedAxes_singleton]

/-- Reducing over every axis but `d` leaves the extent of `d`. -/
theorem eraseAxes_otherAxes_singleton (s : Shape) (d : Fin s.rank) :
    s.eraseAxes (s.otherAxes [d]) = [s.extent d] := by
  rw [eraseAxes, otherAxes_otherAxes_singleton]
  rfl

/-- Every axis of `n :: s` but the first lists the extents of `s`. -/
theorem selectAxes_otherAxes_zero (n : Nat) (s : Shape) :
    Shape.selectAxes (n :: s) (Shape.otherAxes (n :: s) [⟨0, Nat.succ_pos _⟩]) = s := by
  rw [selectAxes, sortedAxes_otherAxes]
  apply List.ext_getElem
  · rw [List.length_map, length_otherAxes_singleton, Shape.rank_eq_length]
    rfl
  · intro k h₁ h₂
    rw [List.getElem_map]
    have hk : k < (Shape.otherAxes (n :: s) [⟨0, Nat.succ_pos _⟩]).length := by
      simpa only [List.length_map] using h₁
    have := val_getElem_otherAxes_singleton (n :: s) ⟨0, Nat.succ_pos _⟩ hk
    simp only [Nat.not_lt_zero, ite_false] at this
    simp only [extent, this]
    rfl

/-- The axis after the leading axes of `leading ++ [width]` has extent `width`. -/
theorem extent_append_singleton_rank (leading : Shape) (width : Nat) :
    Shape.extent (leading ++ [width]) ⟨leading.rank, by simp⟩ = width := by
  induction leading with
  | scalar => rfl
  | dim n rest ih => exact ih

/-- The entries of `s` split at axis `d`: the axes before it, the axis, and the axes after it. -/
theorem size_eq_take_extent_drop (s : Shape) (d : Fin s.rank) :
    s.size = Shape.size (s.take d.val) * (s.extent d * Shape.size (s.drop (d.val + 1))) := by
  have hd : d.val < s.length := d.isLt.trans_eq s.rank_eq_length
  simp only [Shape.size, extent]
  rw [← List.prod_cons, ← List.drop_eq_getElem_cons hd, List.prod_take_mul_prod_drop]

end TorchLean.Shape

namespace TorchLean

open Shape (Coord)

variable {α : Type} [Storage α] [Context α] {s : Shape}

/-! ## Rows of a reshaped tensor -/

/-- The index of a vector coordinate has the value of its flat index. -/
theorem Shape.Coord.val_unlinearize_vector {m : Nat} (k : Fin (Shape.size [m])) :
    (Coord.unlinearize (s := [m]) k).1.val = k.val := by
  have h := congrArg Fin.val (Coord.linearize_unlinearize (s := [m]) k)
  rw [← Prod.mk.eta (p := Coord.unlinearize (s := [m]) k),
    Coord.linearize_cons_val] at h
  have h0 := (Coord.linearize (Coord.unlinearize (s := [m]) k).2).isLt
  simp only [Shape.size_nil, Nat.lt_one_iff] at h0
  simp only [h0, Shape.size_nil, Nat.one_mul, Nat.zero_add] at h
  exact h

/-- Unlinearizing in equal shapes gives coordinates with the same indices. -/
theorem Shape.Coord.index_unlinearize_congr {t u : Shape} (h : t = u) (k : Fin (Shape.size t))
    (j : Nat) :
    Shape.Coord.index (Coord.unlinearize k) j =
      Shape.Coord.index (Coord.unlinearize (s := u)
        (Fin.cast (congrArg Shape.size h) k)) j := by
  subst h
  rfl

/-- The reduction over the last axis of `[m, n]` at an output coordinate of row `i` reads the entry
`(i, j)` at flat index `j`. -/
theorem Normalization.reduceSource_row {m n : Nat}
    (o : (Shape.reduce [m, n] [⟨1, Nat.one_lt_two⟩] false).Coord)
    {i : Fin m} (ho : Shape.Coord.index o 0 = i.val) (j : Fin n)
    (hj : j.val < Shape.size (Shape.selectAxes [m, n] [⟨1, Nat.one_lt_two⟩])) :
    Shape.reduceSource [m, n] [⟨1, Nat.one_lt_two⟩] false o
        (Shape.Coord.unlinearize ⟨j.val, hj⟩) = ((i, j, ()) : Shape.Coord [m, n]) := by
  apply Shape.Coord.ext_index
  intro k hk
  rw [Shape.index_reduceSource, dite_eq_left hk]
  match k, hk with
  | 0, hk =>
    have hne : (⟨0, hk⟩ : Fin (Shape.rank [m, n])) ≠ ⟨1, Nat.one_lt_two⟩ :=
      Fin.ne_of_val_ne Nat.zero_ne_one
    have hlt : (⟨0, hk⟩ : Fin (Shape.rank [m, n])) < ⟨1, Nat.one_lt_two⟩ := Nat.zero_lt_one
    rw [ite_eq_right (mt List.mem_singleton.mp hne), Shape.keptIndex, Bool.cond_false,
      Shape.idxOf_otherAxes_singleton _ hne, ite_eq_left hlt, ho]
    rfl
  | 1, hk =>
    rw [ite_eq_left (List.mem_singleton_self _), Shape.sortedAxes_singleton, List.idxOf_cons_self,
      Shape.Coord.index_unlinearize_congr (Shape.selectAxes_singleton [m, n] _)]
    exact Shape.Coord.val_unlinearize_vector _
  | k + 2, hk => exact absurd hk (by show ¬ (k + 2 < 2); omega)

/-- The sum of a function of the entries of row `c` of `x` reshaped to `[n, size sp]` is the
row-major sum over every axis of `x` but the first, at index `c` of the first. -/
theorem Tensor.sum_reshape_row {n : Nat} {sp : Shape} (x : Tensor α (n :: sp))
    (h : Shape.size (n :: sp) = Shape.size [n, Shape.size sp]) (c : Fin n)
    (o : (Shape.reduce (n :: sp) (Shape.otherAxes (n :: sp) [⟨0, Nat.succ_pos _⟩]) false).Coord)
    (ho : Shape.Coord.index o 0 = c.val) (f : α → α) :
    Tensor.sum (ofFn fun i : Fin (Shape.size sp) => f (Tensor.reshape x _ h (c, (i, ())))) =
      (List.finRange (Shape.size
          (Shape.selectAxes (n :: sp) (Shape.otherAxes (n :: sp) [⟨0, Nat.succ_pos _⟩])))).foldl
        (fun acc k => acc + f (x (Shape.reduceSource (n :: sp) _ false o
          (Coord.unlinearize k)))) 0 := by
  have hsel := Shape.selectAxes_otherAxes_zero n sp
  have hsize : Shape.size [Shape.size sp] = Shape.size
      (Shape.selectAxes (n :: sp) (Shape.otherAxes (n :: sp) [⟨0, Nat.succ_pos _⟩])) := by
    rw [hsel, Shape.size_cons, Shape.size_nil, Nat.mul_one]
  rw [Tensor.sum_eq_foldl, Tensor.foldl_eq_fin_foldl,
      Fin.foldl_eq_finRange_foldl]
  simp only [Tensor.getFlat_eq_get, ofFn, Tensor.get_ofCoordFn,
    reshape_apply]
  refine List.foldl_finRange_cast hsize _ _ (fun a k => ?_) 0
  have hk : k.val < Shape.size sp := by
    have hlt := k.isLt
    have e : Shape.size [Shape.size sp] = Shape.size sp := by
      rw [Shape.size_cons, Shape.size_nil, Nat.mul_one]
    omega
  have hleft : Coord.unlinearize (Fin.cast h.symm (Coord.linearize
      ((c, (Coord.unlinearize k).1, ()) : Shape.Coord [n, Shape.size sp]))) =
      ((c, Coord.unlinearize ⟨k.val, hk⟩) : Shape.Coord (n :: sp)) := by
    rw [← @Coord.unlinearize_linearize (n :: sp) (c, Coord.unlinearize ⟨k.val, hk⟩)]
    congr 1
    apply Fin.ext
    have h0 := (Coord.linearize (s := []) ()).isLt
    simp only [Shape.size_nil, Nat.lt_one_iff] at h0
    have h1 := Coord.linearize_cons_val (s := [Shape.size sp]) c
      ((Coord.unlinearize k).1, ())
    have h2 := Coord.linearize_cons_val (s := []) (Coord.unlinearize k).1 ()
    have h3 := Coord.linearize_cons_val (s := sp) c
      (Coord.unlinearize ⟨k.val, hk⟩)
    have h4 := Coord.val_unlinearize_vector k
    have e1 : Shape.size [Shape.size sp] = Shape.size sp := by
      rw [Shape.size_cons, Shape.size_nil, Nat.mul_one]
    have e2 : Shape.size [] = 1 := rfl
    have hX : Shape.size [Shape.size sp] * c.val = Shape.size sp * c.val := by
      rw [e1]
    have hY : Shape.size [] * (Coord.unlinearize k).1.val =
        (Coord.unlinearize k).1.val := by
      rw [e2, Nat.one_mul]
    simp only [Fin.val_cast]
    rw [Coord.linearize_unlinearize] at h3
    erw [h1, h2, h3]
    rw [h0, hY, hX, h4, Nat.zero_add]
  have hright : Shape.reduceSource (n :: sp) (Shape.otherAxes (n :: sp) [⟨0, Nat.succ_pos _⟩])
      false o (Coord.unlinearize (Fin.cast hsize k)) =
      ((c, Coord.unlinearize ⟨k.val, hk⟩) : Shape.Coord (n :: sp)) := by
    apply Shape.Coord.ext_index
    intro j hj
    rw [Shape.index_reduceSource, dite_eq_left hj]
    cases j with
    | zero =>
        rw [ite_eq_right (by simp only [Shape.mem_otherAxes, List.mem_singleton, not_not]),
          Shape.keptIndex, Bool.cond_false,
          Shape.otherAxes_otherAxes_singleton, List.idxOf_cons_self, ho,
          Shape.Coord.index_zero]
    | succ j =>
        have hne : (⟨j + 1, hj⟩ : Fin (Shape.rank (n :: sp))) ≠ ⟨0, Nat.succ_pos _⟩ := by
          simp [Fin.ext_iff]
        rw [ite_eq_left (Shape.mem_otherAxes.mpr (by simpa only [List.mem_singleton] using hne)),
          Shape.sortedAxes_otherAxes,
          Shape.idxOf_otherAxes_singleton _ hne, Shape.Coord.index_cons_succ,
          Coord.index_unlinearize_congr hsel]
        simp only [Nat.add_sub_cancel]
        rfl
  rw [hleft, hright]

end TorchLean

namespace TorchLean.Shape

/-- The axes of `s` from `axis` on, in increasing order: the normalized axes of PyTorch's
`layer_norm` with `normalized_shape = s[axis:]`. -/
def axesFrom (s : Shape) (axis : Nat) : List (Fin s.rank) :=
  (List.finRange s.rank).filter (axis ≤ ·.val)

/-- An axis is among the axes from `axis` on exactly when it is at least `axis`. -/
@[simp] theorem mem_axesFrom {s : Shape} {axis : Nat} {d : Fin s.rank} :
    d ∈ s.axesFrom axis ↔ axis ≤ d.val := by
  simp [axesFrom]

/-- The naturals below `r` that are at least `axis` are `axis, ..., r - 1`. -/
private theorem filter_range_le {axis r : Nat} (h : axis ≤ r) :
    (List.range r).filter (fun k => decide (axis ≤ k)) = List.range' axis (r - axis) := by
  have hsplit : List.range r = List.range' 0 axis ++ List.range' axis (r - axis) := by
    have happ := List.range'_append_1 (s := 0) (m := axis) (n := r - axis)
    rw [Nat.zero_add, Nat.add_sub_cancel' h] at happ
    rw [List.range_eq_range', happ]
  rw [hsplit, List.filter_append, List.filter_eq_nil_iff.mpr, List.filter_eq_self.mpr,
    List.nil_append]
  · intro k hk
    simp only [List.mem_range'_1] at hk
    simpa using hk.1
  · intro k hk
    simp only [List.mem_range'_1] at hk
    simp only [decide_eq_true_eq]
    omega

/-- The naturals below `r` that are below `axis` are the naturals below `axis`. -/
private theorem filter_range_lt {axis r : Nat} (h : axis ≤ r) :
    (List.range r).filter (fun k => !decide (axis ≤ k)) = List.range axis := by
  have hsplit : List.range r = List.range' 0 axis ++ List.range' axis (r - axis) := by
    have happ := List.range'_append_1 (s := 0) (m := axis) (n := r - axis)
    rw [Nat.zero_add, Nat.add_sub_cancel' h] at happ
    rw [List.range_eq_range', happ]
  rw [hsplit, List.filter_append, List.filter_eq_self.mpr, List.filter_eq_nil_iff.mpr,
    List.append_nil, List.range_eq_range']
  · intro k hk
    simp only [List.mem_range'_1] at hk
    simp only [Bool.not_eq_true', decide_eq_false_iff_not, Nat.not_le]
    omega
  · intro k hk
    simp only [List.mem_range'_1] at hk
    simp only [Bool.not_eq_eq_eq_not, Bool.not_true, decide_eq_false_iff_not, Nat.not_le]
    omega

/-- The axes from `axis` on are `axis, axis + 1, ...`. -/
theorem map_val_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    (s.axesFrom axis).map Fin.val = List.range' axis (s.rank - axis) := by
  show List.map Fin.val (List.filter ((fun k => decide (axis ≤ k)) ∘ Fin.val) _) = _
  rw [← List.filter_map, List.map_coe_finRange_eq_range, filter_range_le h]

/-- The axes other than those from `axis` on are `0, 1, ..., axis - 1`, in order. -/
theorem map_val_otherAxes_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    (s.otherAxes (s.axesFrom axis)).map Fin.val = List.range axis := by
  have hp : (fun d : Fin s.rank => decide (d ∉ s.axesFrom axis)) =
      (fun k => !decide (axis ≤ k)) ∘ Fin.val := by
    funext d
    simp only [mem_axesFrom, Function.comp_apply, decide_not]
  rw [otherAxes, hp, ← List.filter_map, List.map_coe_finRange_eq_range, filter_range_lt h]


/-- There are `s.rank - axis` axes from `axis` on. -/
theorem length_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    (s.axesFrom axis).length = s.rank - axis := by
  rw [← List.length_map (f := Fin.val), map_val_axesFrom h, List.length_range']

/-- Position `k` of the axes from `axis` on is axis `axis + k`. -/
theorem val_getElem_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) {k : Nat}
    (hk : k < (s.axesFrom axis).length) : ((s.axesFrom axis)[k]).val = axis + k := by
  have hk' : k < s.rank - axis := length_axesFrom h ▸ hk
  have e := congrArg (fun l : List Nat => l[k]?) (map_val_axesFrom h)
  simpa [List.getElem?_eq_getElem hk, hk'] using e

/-- Position `k` of the axes before `axis` is axis `k`. -/
theorem val_getElem_otherAxes_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) {k : Nat}
    (hk : k < (s.otherAxes (s.axesFrom axis)).length) :
    ((s.otherAxes (s.axesFrom axis))[k]).val = k := by
  have hk' : k < axis := by
    simpa [← List.length_map (f := Fin.val), map_val_otherAxes_axesFrom h] using hk
  have e := congrArg (fun l : List Nat => l[k]?) (map_val_otherAxes_axesFrom h)
  simpa [List.getElem?_eq_getElem hk, hk'] using e

/-- Sorting leaves the axes from `axis` on unchanged. -/
@[simp] theorem sortedAxes_axesFrom (s : Shape) (axis : Nat) :
    s.sortedAxes (s.axesFrom axis) = s.axesFrom axis := by
  unfold sortedAxes axesFrom
  apply List.filter_congr
  intro d _
  simp

/-- The axes from `axis` on select the suffix `s.drop axis`. -/
theorem selectAxes_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    s.selectAxes (s.axesFrom axis) = s.drop axis := by
  apply List.ext_getElem
  · rw [selectAxes, sortedAxes_axesFrom, List.length_map, length_axesFrom h, List.length_drop,
      Shape.rank_eq_length]
  · intro k h₁ h₂
    have hk : k < (s.axesFrom axis).length := by simpa [selectAxes] using h₁
    simp only [selectAxes, sortedAxes_axesFrom, List.getElem_map, List.getElem_drop, extent,
      val_getElem_axesFrom h hk]

/-- Erasing the axes from `axis` on leaves the prefix `s.take axis`. -/
theorem eraseAxes_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    s.eraseAxes (s.axesFrom axis) = s.take axis := by
  apply List.ext_getElem
  · rw [eraseAxes, List.length_map, ← List.length_map (f := Fin.val),
      map_val_otherAxes_axesFrom h, List.length_range, List.length_take, ← Shape.rank_eq_length]
    omega
  · intro k h₁ h₂
    have hk : k < (s.otherAxes (s.axesFrom axis)).length := by simpa [eraseAxes] using h₁
    simp only [eraseAxes, List.getElem_map, List.getElem_take, extent,
      val_getElem_otherAxes_axesFrom h hk]

/-- A shape has as many entries as its matrix view `[(s.take axis).prod, (s.drop axis).prod]`. -/
theorem size_eq_size_take_drop (s : Shape) (axis : Nat) :
    s.size = Shape.size [(s.take axis).prod, (s.drop axis).prod] := by
  rw [Shape.size_eq_prod, Shape.size_eq_prod]
  simp only [List.prod_cons, List.prod_nil, Nat.mul_one]
  rw [← List.prod_append, List.take_append_drop]

/-- The axes from `axis` on select as many entries as one row of that matrix view. -/
theorem size_selectAxes_axesFrom {s : Shape} {axis : Nat} (h : axis ≤ s.rank) :
    (s.selectAxes (s.axesFrom axis)).size = Shape.size [(s.drop axis).prod] := by
  rw [selectAxes_axesFrom h, Shape.size_eq_prod, Shape.size_eq_prod]
  simp

/-- The axes `lead.length, ..., lead.length + normalized.length - 1` of `lead ++ normalized` are
its axes from `lead.length` on. -/
theorem eq_axesFrom_trailing {lead normalized : Shape} {ds : List (Fin (lead ++ normalized).rank)}
    (hds : ds.map Fin.val = List.range' lead.length normalized.length) :
    ds = (lead ++ normalized).axesFrom lead.length := by
  apply List.map_injective_iff.mpr Fin.val_injective
  rw [hds, map_val_axesFrom (by simp [Shape.rank_eq_length])]
  simp [Shape.rank_eq_length]

/-- The trailing axes of a shape `lead ++ normalized` select `normalized`. -/
theorem selectAxes_trailing {s lead normalized : Shape} (hs : s = lead ++ normalized)
    {ds : List (Fin s.rank)} (hds : ds.map Fin.val = List.range' lead.length normalized.length) :
    s.selectAxes ds = normalized := by
  subst hs
  rw [eq_axesFrom_trailing hds, selectAxes_axesFrom (by simp [Shape.rank_eq_length])]
  simp

end TorchLean.Shape

namespace TorchLean.Tensor

open Shape.Coord (index_appendEquiv_fst)

variable {α : Type} [Storage α] {s : Shape}

/-- The coordinate of the reduced shape that `c` lies over, with the indices of `c` along the kept
axes. It is the coordinate that broadcasting back along `Shape.reduceAxes` reads at `c`, and it is
defined by its indices because `broadcastSource` reads zero on every axis of extent one: on a matrix
of shape `[m, n]`, `keptCoord [1] (i, j, ())` is `(i, ())` by definition, where the read of
`broadcastSource` is a case on `m = 1`. -/
def keptCoord (dims : List (Fin s.rank)) (c : s.Coord) : (s.reduce dims false).Coord :=
  Shape.Coord.ofFun (s := s.eraseAxes dims) fun i => Fin.cast (s.extent_keptAxis dims i).symm
    (Shape.Coord.get c (s.keptAxis dims i))

/-- The coordinate of the selected shape that `c` lies over, with the indices of `c` along the
listed axes. -/
def listedCoord (dims : List (Fin s.rank)) (c : s.Coord) : (s.selectAxes dims).Coord :=
  Shape.Coord.ofFun fun i => Fin.cast (s.extent_listedAxis dims i).symm
    (Shape.Coord.get c (s.listedAxis dims i))

/-- The indices of `keptCoord dims c` are those of `c` along the axes it keeps. -/
private theorem index_keptCoord (dims : List (Fin s.rank)) (c : s.Coord) (k : Nat) :
    Shape.Coord.index (keptCoord dims c) k =
      if h : k < (s.eraseAxes dims).rank then
        Shape.Coord.index c (s.keptAxis dims ⟨k, h⟩).val
      else 0 := by
  show Shape.Coord.index (s := s.eraseAxes dims) (Shape.Coord.ofFun _) k = _
  rw [Shape.Coord.index_ofFun]
  split_ifs
  · simp [Shape.Coord.val_get]
  · rfl

/-- The coordinate that `c` lies over is the one that broadcasting back along `Shape.reduceAxes`
reads at `c`. -/
private theorem keptCoord_eq_broadcastSource (dims : List (Fin s.rank)) (c : s.Coord) :
    keptCoord dims c =
      broadcastSource (s.reduceAxes dims false) (s.reduce_broadcastDims dims false) c := by
  refine Shape.Coord.ext_index fun k hk => ?_
  have hk' : k < (s.eraseAxes dims).rank := hk
  rw [index_keptCoord, dite_eq_left hk',
    index_broadcastSource (s := s.reduce dims false) _ _ _ hk]
  split_ifs with hone
  · have hlt := Shape.Coord.index_lt c (s.keptAxis dims ⟨k, hk'⟩).isLt
    change (s.eraseAxes dims).extent ⟨k, hk'⟩ = 1 at hone
    rw [s.extent_keptAxis] at hone
    simp only [Fin.eta, hone] at hlt
    omega
  · rfl

/-- The indices of `listedCoord dims c` are those of `c` along the listed axes. -/
theorem index_listedCoord (dims : List (Fin s.rank)) (c : s.Coord) (k : Nat) :
    Shape.Coord.index (listedCoord dims c) k =
      if h : k < (s.selectAxes dims).rank then
        Shape.Coord.index c (s.listedAxis dims ⟨k, h⟩).val
      else 0 := by
  rw [listedCoord, Shape.Coord.index_ofFun]
  split_ifs
  · simp [Shape.Coord.val_get]
  · rfl

section

variable {dims : List (Fin s.rank)} {keepdim : Bool}

/-- A coordinate read by a reduction lies over the reduced coordinate it is read at. -/
theorem listedCoord_reduceSource (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    listedCoord dims (s.reduceSource dims keepdim o r) = r := by
  apply Shape.Coord.ext_index
  intro k hk
  have hlen : k < (s.sortedAxes dims).length := by
    simpa [Shape.selectAxes, Shape.rank_eq_length] using hk
  have hmem : (s.sortedAxes dims)[k] ∈ dims :=
    Shape.mem_sortedAxes.mp (List.getElem_mem hlen)
  have hnd : (s.sortedAxes dims).Nodup := (List.nodup_finRange s.rank).filter _
  rw [index_listedCoord, dite_eq_left hk, Shape.index_reduceSource, dite_eq_left (Fin.isLt _)]
  simp only [Shape.listedAxis, Fin.eta, hmem, ↓reduceIte, hnd.idxOf_getElem k hlen]

/-- An output axis of a reduction placed at a listed axis has extent one. -/
private theorem extent_reduce_of_mem (j : Fin (s.reduce dims keepdim).rank)
    (hj : s.reduceAxes dims keepdim j ∈ dims) : (s.reduce dims keepdim).extent j = 1 := by
  cases keepdim with
  | false => exact absurd hj (Shape.mem_otherAxes.mp (List.getElem_mem _))
  | true =>
    simp only [Shape.extent, Shape.reduce, Bool.cond_true, Shape.keepAxes, List.getElem_ofFn]
    exact ite_eq_left hj

/-- The position of the axis an output axis of a reduction is placed at is that output axis. -/
private theorem keptIndex_reduceAxes (j : Fin (s.reduce dims keepdim).rank) :
    s.keptIndex dims keepdim (s.reduceAxes dims keepdim j) = j.val := by
  cases keepdim with
  | false => exact (s.nodup_otherAxes dims).idxOf_getElem _ _
  | true => rfl

/-- The position of an unlisted axis is an output axis of the reduction. -/
private theorem keptIndex_lt {a : Fin s.rank} (ha : a ∉ dims) :
    s.keptIndex dims keepdim a < (s.reduce dims keepdim).rank := by
  cases keepdim with
  | false =>
    have h := List.idxOf_lt_length_iff.mpr (Shape.mem_otherAxes.mpr ha)
    simpa [Shape.reduce, Shape.eraseAxes, Shape.rank_eq_length, Shape.keptIndex] using h
  | true => simpa [Shape.reduce, Shape.keepAxes, Shape.rank_eq_length, Shape.keptIndex] using a.isLt

/-- The output axis at the position of an unlisted axis is placed at that axis. -/
private theorem reduceAxes_keptIndex {a : Fin s.rank} (ha : a ∉ dims) :
    s.reduceAxes dims keepdim ⟨s.keptIndex dims keepdim a, keptIndex_lt ha⟩ = a := by
  cases keepdim with
  | false => exact List.getElem_idxOf _
  | true => rfl

/-- The output axis at the position of an unlisted axis has the extent of that axis. -/
private theorem extent_reduce_keptIndex {a : Fin s.rank} (ha : a ∉ dims) :
    (s.reduce dims keepdim).extent ⟨s.keptIndex dims keepdim a, keptIndex_lt ha⟩ =
      s.extent a := by
  cases keepdim with
  | false =>
    exact (s.extent_keptAxis dims _).trans (congrArg s.extent (List.getElem_idxOf _))
  | true =>
    show (s.keepAxes dims).extent ⟨a.val, _⟩ = s.extent a
    simp only [Shape.extent, Shape.keepAxes, List.getElem_ofFn]
    simp [ha]

/-- A coordinate read by a reduction broadcasts from the output coordinate it is read for. -/
theorem broadcastSource_reduceSource (o : (s.reduce dims keepdim).Coord)
    (r : (s.selectAxes dims).Coord) :
    broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim)
      (s.reduceSource dims keepdim o r) = o := by
  apply Shape.Coord.ext_index
  intro k hk
  rw [index_broadcastSource _ _ _ hk]
  split_ifs with h1
  · have h2 := Shape.Coord.index_lt o hk
    omega
  · have hnot : s.reduceAxes dims keepdim ⟨k, hk⟩ ∉ dims := fun hm =>
      h1 (extent_reduce_of_mem _ hm)
    rw [Shape.index_reduceSource, dite_eq_left (Fin.isLt _)]
    simp only [Fin.eta, hnot, ↓reduceIte, keptIndex_reduceAxes]

/-- A coordinate is read by a reduction at the coordinate it broadcasts from and the reduced
coordinate it lies over. -/
theorem reduceSource_broadcastSource_listedCoord (c : s.Coord) :
    s.reduceSource dims keepdim
      (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c)
      (listedCoord dims c) = c := by
  apply Shape.Coord.ext_index
  intro k hk
  rw [Shape.index_reduceSource, dite_eq_left hk]
  split_ifs with hd
  · have hmem : (⟨k, hk⟩ : Fin s.rank) ∈ s.sortedAxes dims := Shape.mem_sortedAxes.mpr hd
    have hlt : (s.sortedAxes dims).idxOf ⟨k, hk⟩ < (s.selectAxes dims).rank := by
      simpa [Shape.selectAxes, Shape.rank_eq_length] using List.idxOf_lt_length_iff.mpr hmem
    rw [index_listedCoord, dite_eq_left hlt]
    simp only [Shape.listedAxis, List.getElem_idxOf]
  · rw [index_broadcastSource _ _ _ (keptIndex_lt hd), reduceAxes_keptIndex hd,
      extent_reduce_keptIndex hd]
    split_ifs with h1
    · have h2 := Shape.Coord.index_lt c hk
      omega
    · rfl

/-- Over a commutative additive monoid, an entry of a sum over `dims` is the finite sum of the
entries of its fiber. -/
theorem reduce_sum_apply_eq_sum {s : Shape} {α : Type} [Storage α] [AddCommMonoid α]
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (o : (s.reduce dims keepdim).Coord) :
    (reduce .sum x dims keepdim) o = ∑ r, x (s.reduceSource dims keepdim o r) := by
  have hfold : ∀ {n : Nat} (f : Fin n → α),
      (List.finRange n).foldl (fun acc i => acc + f i) 0 = ∑ i, f i := fun f => by
    rw [Fin.sum_univ_def, List.sum_eq_foldl, List.foldl_map]
  rw [reduce_sum_apply, hfold]
  exact (Shape.Coord.equivFin _).symm.sum_comp (fun r => x (s.reduceSource dims keepdim o r))

/-- A coordinate read by a reduction lies over the output coordinate it is read for. -/
theorem keptCoord_reduceSource (dims : List (Fin s.rank))
    (o : (s.reduce dims false).Coord) (r : (s.selectAxes dims).Coord) :
    keptCoord dims (s.reduceSource dims false o r) = o := by
  rw [keptCoord_eq_broadcastSource]
  exact broadcastSource_reduceSource o r

/-- A coordinate is read by a reduction at the output and reduced coordinates it lies over. -/
theorem reduceSource_keptCoord_listedCoord (dims : List (Fin s.rank)) (c : s.Coord) :
    s.reduceSource dims false (keptCoord dims c) (listedCoord dims c) = c := by
  rw [keptCoord_eq_broadcastSource]
  exact reduceSource_broadcastSource_listedCoord c

/-- Over a commutative additive monoid, an entry of a sum over `dims` is the sum of the input
entries that `broadcast` along `Shape.reduceAxes` reads from it, the others counted as zero. -/
theorem reduce_sum_apply_eq_sum_ite {s : Shape} {α : Type} [Storage α] [AddCommMonoid α]
    (x : Tensor α s) (dims : List (Fin s.rank)) (keepdim : Bool)
    (o : (s.reduce dims keepdim).Coord) :
    (reduce .sum x dims keepdim) o =
      ∑ c : s.Coord, if broadcastSource (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim) c = o then x c else 0 := by
  rw [reduce_sum_apply_eq_sum, ← Finset.sum_filter,
    Finset.sum_subtype (p := fun c => broadcastSource (s.reduceAxes dims keepdim)
      (s.reduce_broadcastDims dims keepdim) c = o) _ (fun c => by simp)]
  refine Fintype.sum_equiv
    { toFun := fun r => ⟨s.reduceSource dims keepdim o r, broadcastSource_reduceSource o r⟩
      invFun := fun c => listedCoord dims c.1
      left_inv := fun r => listedCoord_reduceSource o r
      right_inv := fun c => Subtype.ext ?_ } _ _ fun r => rfl
  have h3 := reduceSource_broadcastSource_listedCoord (dims := dims) (keepdim := keepdim) c.1
  rw [c.2] at h3
  exact h3

end

/-- Every axis but `dim` leaves the single axis `dim`. -/
private theorem keptAxis_otherAxes_singleton (dim : Fin s.rank)
    (i : Fin (s.eraseAxes (s.otherAxes [dim])).rank) :
    s.keptAxis (s.otherAxes [dim]) i = dim := by
  rw [Shape.keptAxis, List.getElem_of_eq (Shape.otherAxes_otherAxes_singleton s dim)]
  simp

/-- In a sum over every axis but `dim`, a coordinate lies over an output coordinate exactly when
their indices along `dim` agree. -/
private theorem keptCoord_otherAxes_eq_iff {dim : Fin s.rank}
    (h : s.reduce (s.otherAxes [dim]) false = [s.extent dim]) {c : s.Coord}
    {o : Shape.Coord [s.extent dim]} :
    keptCoord (s.otherAxes [dim]) c = cast (congrArg Shape.Coord h.symm) o ↔
      Shape.Coord.get c dim = o.1 := by
  have hrank : (s.eraseAxes (s.otherAxes [dim])).rank = 1 := by
    rw [Shape.eraseAxes_otherAxes_singleton]
    rfl
  have h0 : 0 < (s.eraseAxes (s.otherAxes [dim])).rank := by omega
  have hidx : Shape.Coord.index (keptCoord (s.otherAxes [dim]) c) 0 =
      (Shape.Coord.get c dim).val := by
    rw [index_keptCoord, dite_eq_left h0, keptAxis_otherAxes_singleton, Shape.Coord.val_get]
  constructor
  · intro e
    apply Fin.ext
    have e := congrArg (fun z => Shape.Coord.index z 0) e
    simp only [hidx, Shape.Coord.index_cast h.symm] at e
    exact e
  · intro e
    apply Shape.Coord.ext_index
    intro k hk
    have hk0 : k = 0 := by
      change k < (s.eraseAxes (s.otherAxes [dim])).rank at hk
      omega
    subst hk0
    rw [hidx, Shape.Coord.index_cast h.symm, e]
    rfl

/-- An entry of the sum over every axis but `dim` is the sum of the entries whose index along
`dim` is that entry's index. -/
theorem reduce_sum_otherAxes_apply [AddCommMonoid α] (dim : Fin s.rank)
    (w : Tensor α s) (o : Shape.Coord [s.extent dim]) :
    castShape (Tensor.reduce .sum w (s.otherAxes [dim]) false)
        (Shape.eraseAxes_otherAxes_singleton s dim) o =
      ∑ c, if Shape.Coord.get c dim = o.1 then w c else 0 := by
  have h : s.reduce (s.otherAxes [dim]) false = [s.extent dim] :=
    Shape.eraseAxes_otherAxes_singleton s dim
  show castShape (Tensor.reduce .sum w (s.otherAxes [dim]) false) h o = _
  rw [castShape_apply, reduce_sum_apply_eq_sum_ite]
  refine Finset.sum_congr rfl fun c _ => if_congr ?_ rfl rfl
  rw [← keptCoord_eq_broadcastSource]
  exact keptCoord_otherAxes_eq_iff h

/-- Broadcasting a reduced tensor back reads it at the coordinate `keptCoord dims c` that `c` lies
over. -/
theorem broadcast_keptAxis_apply (dims : List (Fin s.rank))
    (y : Tensor α (s.reduce dims false)) (c : s.Coord) :
    broadcast (s := s.eraseAxes dims) y s (s.keptAxis dims) (s.broadcastDims_eraseAxes dims) c =
      y (keptCoord dims c) :=
  broadcast_apply_of_extent_eq (s := s.eraseAxes dims) y _ _ (s.extent_keptAxis dims) c

/-- Broadcasting a tensor on the listed axes reads it at the listed coordinate. -/
theorem broadcast_listedAxis_apply (dims : List (Fin s.rank))
    (y : Tensor α (s.selectAxes dims)) (c : s.Coord) :
    broadcast y s (s.listedAxis dims) (s.broadcastDims_selectAxes dims) c =
      y (listedCoord dims c) :=
  broadcast_apply_of_extent_eq y _ _ (s.extent_listedAxis dims) c


/-- Coordinates of equal shapes with the same indices have the same row-major index. -/
private theorem linearize_val_congr {t u : Shape} (h : t = u) {c : t.Coord} {c' : u.Coord}
    (hc : ∀ k, Shape.Coord.index c k = Shape.Coord.index c' k) :
    (Shape.Coord.linearize c).val = (Shape.Coord.linearize c').val := by
  subst h
  rw [Shape.Coord.ext_index fun k _ => hc k]

/-- Listed axis `i` of the axes from `axis` on is axis `axis + i`. -/
private theorem val_listedAxis_axesFrom {axis : Nat} (h : axis ≤ s.rank)
    (i : Fin (s.selectAxes (s.axesFrom axis)).rank) :
    (s.listedAxis (s.axesFrom axis) i).val = axis + i.val := by
  have hi : i.val < (s.axesFrom axis).length := by
    have := i.isLt
    simpa [Shape.selectAxes, Shape.rank_eq_length] using this
  rw [Shape.listedAxis, List.getElem_of_eq (Shape.sortedAxes_axesFrom s axis)]
  exact Shape.val_getElem_axesFrom h hi

/-- Kept axis `i` of the axes from `axis` on is axis `i`. -/
private theorem val_keptAxis_axesFrom {axis : Nat} (h : axis ≤ s.rank)
    (i : Fin (s.eraseAxes (s.axesFrom axis)).rank) :
    (s.keptAxis (s.axesFrom axis) i).val = i.val := by
  have hi : i.val < (s.otherAxes (s.axesFrom axis)).length := by
    have := i.isLt
    simpa [Shape.eraseAxes, Shape.rank_eq_length] using this
  exact Shape.val_getElem_otherAxes_axesFrom h hi

/-- The row-major index of `c` splits into the index of its normalized suffix and that of the
prefix it lies over. -/
theorem linearize_val_split {axis : Nat} (h : axis ≤ s.rank) (c : s.Coord) :
    (Shape.Coord.linearize c).val =
      (Shape.Coord.linearize (listedCoord (s.axesFrom axis) c)).val +
        Shape.size (s.selectAxes (s.axesFrom axis)) *
          (Shape.Coord.linearize (keptCoord (s.axesFrom axis) c)).val := by
  have hs : s.take axis ++ s.drop axis = s := List.take_append_drop axis s
  have hrank : s.rank = s.length := Shape.rank_eq_length s
  have htake : (s.take axis).length = axis := by
    rw [List.length_take]
    omega
  set c' := Shape.Coord.reindexEq hs.symm c with hc'
  have h1 : (Shape.Coord.linearize c).val = (Shape.Coord.linearize c').val :=
    linearize_val_congr hs.symm fun k => (Shape.Coord.index_reindexEq _ _ _).symm
  have h2 : c' = (Shape.Coord.appendEquiv (s.take axis) (s.drop axis)).symm
      (Shape.Coord.appendEquiv (s.take axis) (s.drop axis) c') :=
    (Equiv.symm_apply_apply _ _).symm
  have hq : (Shape.Coord.linearize (listedCoord (s.axesFrom axis) c)).val =
      (Shape.Coord.linearize
        (Shape.Coord.appendEquiv (s.take axis) (s.drop axis) c').2).val := by
    refine linearize_val_congr (Shape.selectAxes_axesFrom h) fun k => ?_
    rw [index_listedCoord, index_appendEquiv_snd, hc', Shape.Coord.index_reindexEq,
      htake]
    split_ifs with hk
    · rw [val_listedAxis_axesFrom h, Nat.add_comm]
    · have hr : (s.selectAxes (s.axesFrom axis)).rank = s.rank - axis := by
        rw [Shape.selectAxes_axesFrom h, Shape.rank_eq_length, List.length_drop, hrank]
      rw [Shape.Coord.index_of_rank_le]
      omega
  have hp : (Shape.Coord.linearize (keptCoord (s.axesFrom axis) c)).val =
      (Shape.Coord.linearize
        (Shape.Coord.appendEquiv (s.take axis) (s.drop axis) c').1).val := by
    refine linearize_val_congr (t := s.reduce (s.axesFrom axis) false)
      (Shape.eraseAxes_axesFrom h) fun k => ?_
    rw [index_keptCoord]
    split_ifs with hk
    · rw [val_keptAxis_axesFrom h]
      have hk' : k < (s.take axis).length := by
        have hr : (s.eraseAxes (s.axesFrom axis)).rank = (s.take axis).length := by
          rw [Shape.eraseAxes_axesFrom h, Shape.rank_eq_length]
        omega
      rw [index_appendEquiv_fst _ _ _ _ hk', hc', Shape.Coord.index_reindexEq]
    · have hr : (s.eraseAxes (s.axesFrom axis)).rank = (s.take axis).length := by
        rw [Shape.eraseAxes_axesFrom h, Shape.rank_eq_length]
      rw [Shape.Coord.index_of_rank_le]
      rw [Shape.rank_eq_length]
      omega
  rw [h1, h2, Shape.Coord.linearize_appendEquiv_symm_val, hq, hp,
    Shape.selectAxes_axesFrom h]

/-- Reshaping a cast tensor is reshaping the tensor. -/
theorem reshape_castShape {source target t : Shape} (g : Tensor α source) (h : source = target)
    (hs : target.size = t.size) : reshape (castShape g h) t hs = reshape g t (h ▸ hs) := by
  cases h
  rfl

end TorchLean.Tensor

namespace TorchLean.Shape

/-- A nonscalar shape has a first axis. -/
theorem zero_lt_rank_dim (n : Nat) (s : Shape) : 0 < (Shape.dim n s).rank := by
  simp [Shape.rank_eq_length]

/-- After a leading shape, the next axis has the extent placed there. -/
theorem extent_concat_dim (leading spatial : Shape) (n : Nat) :
    (leading ++ (.dim n spatial)).extent ⟨leading.rank, rank_lt_rank_append leading spatial n⟩ =
      n := by
  simp only [extent, Shape.rank_eq_length]
  rw [List.getElem_append_right (Nat.le_refl _)]
  simp

/-- A vector along the axis after a leading shape has the length placed there. -/
theorem singleton_eq_extent_concat_dim (leading spatial : Shape) (n : Nat) :
    [n] = [(leading ++ (.dim n spatial)).extent
      ⟨leading.rank, rank_lt_rank_append leading spatial n⟩] :=
  congrArg ([·]) (extent_concat_dim leading spatial n).symm

end TorchLean.Shape

namespace TorchLean.Tensor

variable {α : Type} [Storage α]

/-- Reading a vector cast along an equality of lengths reads it at the cast index. -/
theorem getScalar_castShape {m n : Nat} (t : Tensor α [m]) (h : [m] = [n]) (k : Fin n) :
    getScalar (castShape t h) k =
      t.getScalar (Fin.cast (List.head_eq_of_cons_eq h).symm k) := by
  have hmn : m = n := List.head_eq_of_cons_eq h
  subst hmn
  rw [castShape_self]
  rfl

variable {s : Shape}

/-- A vector along axis `d` broadcast to `s` reads its entry at the index along `d`. -/
theorem broadcast_axis_apply (d : Fin s.rank) (t : Tensor α [s.extent d]) (c : s.Coord) :
    broadcast t s (fun _ => d) (s.broadcastDims_axis d) c = t.getScalar (Shape.Coord.get c d) := by
  rw [broadcast_apply, getScalar_eq_apply]
  congr 1
  apply Shape.Coord.ext_val
  intro i
  match i with
  | ⟨0, _⟩ =>
      rw [Shape.Coord.get_ofFun]
      split_ifs with hi
      · have := (Shape.Coord.get c d).isLt
        change 0 = (Shape.Coord.get c d).val
        change s.extent d = 1 at hi
        omega
      · rfl

/-- A channel vector repeated along the rows of a `[channels, positions]` matrix and reshaped to
`channels :: sSpatial` is its broadcast along the first axis. -/
theorem reshape_broadcast_eq_broadcast {channels : Nat} (sSpatial : Shape)
    (x : Tensor α [channels])
    (h : Shape.size [channels, sSpatial.size] = Shape.size (channels :: sSpatial)) :
    reshape (broadcast x [channels, sSpatial.size] _
        (Shape.eraseIdx_broadcastDims [channels, sSpatial.size] 1)) (channels :: sSpatial) h =
      broadcast x (channels :: sSpatial) _ (Shape.broadcastDims_head channels sSpatial) := by
  apply Tensor.ext
  intro o
  rw [reshape_apply]
  erw [broadcast_apply_of_extent_eq _ _ _ (fun i => by
      match i with
      | ⟨0, _⟩ => rfl
      | ⟨k + 1, hk⟩ => exact absurd hk (by simp [Shape.rank_eq_length])),
    broadcast_apply_of_extent_eq _ _ _ (fun i => by
      match i with
      | ⟨0, _⟩ => rfl
      | ⟨k + 1, hk⟩ => exact absurd hk (by simp [Shape.rank_eq_length]))]
  congr 1
  refine Shape.Coord.ext_index (s := [channels]) ?_
  intro k hk
  rw [Shape.Coord.index_ofFun, Shape.Coord.index_ofFun, dite_eq_left hk, dite_eq_left hk]
  match k, hk with
  | 0, hk =>
    obtain ⟨i, j⟩ := o
    have hj := (Shape.Coord.linearize (s := sSpatial) j).isLt
    change ((Shape.Coord.unlinearize (s := [channels, sSpatial.size])
      ⟨(Shape.Coord.linearize (s := channels :: sSpatial) (i, j)).val, _⟩).1).val = i.val
    rw [Shape.Coord.unlinearize_eq_unlinearizeFast]
    change (Shape.Coord.linearize (s := channels :: sSpatial) (i, j)).val /
      Shape.size [sSpatial.size] = i.val
    have h1 : Shape.size [sSpatial.size] = Shape.size sSpatial := by
      simp [Shape.size]
    rw [Shape.Coord.linearize_cons_val (s := sSpatial) i j, h1]
    rw [Nat.add_mul_div_left _ _ (show 0 < Shape.size sSpatial by omega),
      Nat.div_eq_of_lt hj, Nat.zero_add]
  | k + 1, hk =>
    exact absurd hk (by
      simp only [Shape.rank_eq_length, List.length_cons, List.length_nil]
      omega)

end TorchLean.Tensor

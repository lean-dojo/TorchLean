/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Stride
public import TorchLean.Tensor.Rep.Segment

/-!
# Flat positions of a gather as an outer sum

`Tensor.gather_apply` reads the operand at `h.source p ct cr`: `ct` is the coordinate of the index
tensor, `p` the index tuple there and `cr` the coordinate of the operand's remaining axes. The
row-major position of that coordinate is `gatherBase p ct + gatherRest cr`
(`Shape.GatherValid.linearize_source_eq`): the first term depends only on the index entry, the
second only on the remaining axes. At output entry `k` of `t ++ r` the two coordinates are those at
`k / size r` and `k % size r` (`Shape.Coord.appendEquiv_unlinearize`), so the positions of all
`size t * size r` output entries are the outer sum of the `size t` numbers `gatherBases` and the
`size r` numbers `gatherRests` (`Shape.GatherValid.linearize_source_outer`). The CUDA entries of
`Op.gather` and `Op.scatter` pass these two vectors to the device (`LibTorch.Buffer.gatherOuter`),
which forms the positions, instead of one position per output entry computed on the host. A
broadcast over leading axes reads its source at the flat index modulo the trailing size
(`Shape.ofCoordFn_appendEquiv_snd`), with no coordinates built; `Tensor.broadcastLeading` is that
broadcast.

The statements hold for every operand shape, index tensor shape, list of indexed axes and list of
batch pairs that `Shape.GatherValid` admits.
-/

@[expose] public section

namespace TorchLean.Shape

variable {s t : Shape}

/-- The index along axis `a` of the operand coordinate that a gather reads, as far as the index
entry determines it: the index tuple's along an indexed axis, the index coordinate's along the
paired axis for a batch axis, and `0` along a remaining axis (`GatherValid.source`). -/
def gatherIndexPart (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord) (a : Fin s.rank) : Nat :=
  if ha : a ∈ dims then (p ⟨dims.idxOf a, List.idxOf_lt_length_iff.mpr ha⟩).val
  else
    match batchDims.find? (fun q => q.1 = a) with
    | some q => (Coord.get ct q.2).val
    | none => 0

/-- The index along axis `a` of the operand coordinate that a gather reads, as far as the remaining
axes' coordinate `cr` determines it: `cr`'s index along a remaining axis and `0` along an indexed
or batch axis (`GatherValid.source`). -/
def gatherRestPart (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) (a : Fin s.rank) : Nat :=
  if ha : a ∈ dims then 0
  else
    match hb : batchDims.find? (fun q => q.1 = a) with
    | some _ => 0
    | none =>
        have hRest : a ∈ s.otherAxes (dims ++ batchDims.map Prod.fst) := by
          simp only [mem_otherAxes, List.mem_append, List.mem_map, not_or, not_exists, not_and]
          exact ⟨ha, fun p hp hpa => by
            simpa [hpa] using List.find?_eq_none.mp hb p hp⟩
        ((Einops.AxisTuple.coordEquiv s.extent (s.otherAxes (dims ++ batchDims.map Prod.fst)))
          cr ⟨(s.otherAxes _).idxOf a, List.idxOf_lt_length_iff.mpr hRest⟩).val

/-- Along every axis, the index of the coordinate a gather reads is the sum of the part its index
entry determines and the part its remaining axes determine; one of the two is `0`. -/
theorem GatherValid.val_get_source {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord)
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) (a : Fin s.rank) :
    (Coord.get (h.source p ct cr) a).val =
      gatherIndexPart dims batchDims p ct a + gatherRestPart dims batchDims cr a := by
  unfold GatherValid.source gatherIndexPart gatherRestPart
  rw [Coord.get_ofFun]
  by_cases ha : a ∈ dims
  · simp only [ha, dite_true, Fin.val_cast, Nat.add_zero]
  · simp only [ha, dite_false]
    split
    · rename_i q hq
      split
      · rename_i q' hq'
        split
        · simp only [Fin.val_cast, Nat.add_zero]
          rw [hq] at hq'
          cases hq'
          rfl
        · rename_i hnone
          rw [hq] at hnone
          cases hnone
      · rename_i hnone
        rw [hq] at hnone
        cases hnone
    · rename_i hq
      split
      · rename_i q' hq'
        rw [hq] at hq'
        cases hq'
      · split
        · rename_i q'' hq''
          rw [hq] at hq''
          cases hq''
        · simp only [Fin.val_cast, Nat.zero_add]

/-- The row-major position, in the operand, of the part of a gathered coordinate that the index
entry `(p, ct)` determines. -/
def gatherBase (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord) : Nat :=
  ∑ a, gatherIndexPart dims batchDims p ct a * s.stride a

/-- The row-major position, in the operand, of the part of a gathered coordinate that the
remaining axes' coordinate `cr` determines. -/
def gatherRest (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) : Nat :=
  ∑ a, gatherRestPart dims batchDims cr a * s.stride a

/-- The position a gather reads is the position its index entry determines plus the position its
remaining axes determine. -/
theorem GatherValid.linearize_source_eq {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (p : Einops.AxisTuple s.extent dims) (ct : t.Coord)
    (cr : (s.eraseAxes (dims ++ batchDims.map Prod.fst)).Coord) :
    (Coord.linearize (h.source p ct cr)).val =
      gatherBase dims batchDims p ct + gatherRest dims batchDims cr := by
  rw [Coord.linearize_val_eq_sum, gatherBase, gatherRest, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun a _ => by rw [h.val_get_source, Nat.add_mul]

/-- An index below `size (t ++ r)` divided by `size r` is below `size t`. -/
theorem div_size_lt {t r : Shape} {k : Nat} (hk : k < Shape.size (t ++ r)) :
    k / Shape.size r < Shape.size t := by
  rw [Shape.size_append] at hk
  exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hk)

/-- An index below `size (t ++ r)` modulo `size r` is below `size r`. -/
theorem mod_size_lt {t r : Shape} {k : Nat} (hk : k < Shape.size (t ++ r)) :
    k % Shape.size r < Shape.size r := by
  rw [Shape.size_append] at hk
  exact Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by simp [h0] at hk)

/-- At flat index `k` of `t ++ r`, the coordinates of `t` and of `r` are those at `k / size r` and
`k % size r`. -/
theorem Coord.appendEquiv_unlinearize (t r : Shape) (k : Fin (Shape.size (t ++ r))) :
    Coord.appendEquiv t r (Coord.unlinearize k) =
      (Coord.unlinearize ⟨k / Shape.size r, div_size_lt k.isLt⟩,
        Coord.unlinearize ⟨k % Shape.size r, mod_size_lt k.isLt⟩) := by
  generalize hparts : Coord.appendEquiv t r (Coord.unlinearize k) = parts
  obtain ⟨ct, cr⟩ := parts
  have hk : k.val = (Coord.linearize cr).val + Shape.size r * (Coord.linearize ct).val := by
    rw [← Coord.linearize_appendEquiv_symm_val, ← hparts, Equiv.symm_apply_apply,
      Coord.linearize_unlinearize]
  have hcr := (Coord.linearize cr).isLt
  have hr : 0 < Shape.size r := Nat.lt_of_le_of_lt (Nat.zero_le _) hcr
  have hdiv : k.val / Shape.size r = (Coord.linearize ct).val := by
    rw [hk, Nat.add_mul_div_left _ _ hr, Nat.div_eq_of_lt hcr, Nat.zero_add]
  have hmod : k.val % Shape.size r = (Coord.linearize cr).val := by
    rw [hk, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hcr]
  refine Prod.ext ?_ ?_
  · show ct = _
    conv_lhs => rw [← Coord.unlinearize_linearize ct]
    exact congrArg Coord.unlinearize (Fin.ext hdiv.symm)
  · show cr = _
    conv_lhs => rw [← Coord.unlinearize_linearize cr]
    exact congrArg Coord.unlinearize (Fin.ext hmod.symm)

/-- At flat index `k` of `t ++ r`, the coordinate of `r` linearizes to `k % size r`. -/
theorem Coord.linearize_appendEquiv_snd (t r : Shape) (c : Coord (t ++ r)) :
    (Coord.linearize (Coord.appendEquiv t r c).2).val =
      (Coord.linearize c).val % Shape.size r := by
  have h := Coord.appendEquiv_unlinearize t r (Coord.linearize c)
  rw [Coord.unlinearize_linearize] at h
  rw [h, Coord.linearize_unlinearize]

/-- A tensor of `t ++ r` that reads `x` at its trailing coordinate, the broadcast of `x` over the
leading axes `t`, reads `x` at the flat index modulo `size r`: entry `k` is entry `k % size r` of
`x`, with no coordinates built. -/
theorem ofCoordFn_appendEquiv_snd {β : Type} [Storage β] (t r : Shape) (x : Tensor β r) :
    Tensor.ofCoordFn (fun c => x (Coord.appendEquiv t r c).2) =
      Tensor.ofFlatFn fun k : Fin (Shape.size (t ++ r)) =>
        x.getFlat ⟨k.val % Shape.size r, mod_size_lt k.isLt⟩ := by
  refine Tensor.ext fun c => ?_
  rw [Tensor.get_ofCoordFn, Tensor.get_ofFlatFn]
  change x.getFlat (Coord.linearize (Coord.appendEquiv t r c).2) = _
  congr 1
  exact Fin.ext (Coord.linearize_appendEquiv_snd t r c)

/-- The positions that the index entries of `indices` determine, in row-major order of the index
tensor: entry `i` is `gatherBase` at the index tuple and coordinate there. -/
def gatherBases (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
    (indices : Tensor (Einops.AxisTuple s.extent dims) t) : Array Nat :=
  Array.ofFn fun i : Fin (Shape.size t) =>
    let ct := Coord.unlinearize i
    gatherBase dims batchDims (indices ct) ct

/-- `compute ()`: the positions that an index operation derives from the host index data `owner` by
the derivation `key` names, such as `gatherBases`. Compiled code keeps the arrays it has computed
in a bounded table of the process (`torchlean_positions_memo`, `csrc/cpu/torchlean_tensor.c`) and
returns the kept array, without running `compute`, for an owner that is the object it computed one
for under the same key, or an owner array of small naturals with the same entries as such an
object, and only when `compute` is the same closure as the kept one's, compared as runtime values
(the same code and equal captured values). So the result is `compute ()` for every argument,
whatever the key; positions derived from index data that do not change, such as a graph's edge
lists, are computed once, and the device cache of constants finds the same array at every call
(`LibTorch.Buffer.gatherOuter`). The table holds a reference to each owner, closure and array it
keeps, so none of them changes or is freed while it is kept. -/
@[extern "torchlean_positions_memo"]
def Positions.memo {β : Type*} (_owner : @& β) (_key : @& String) (compute : Unit → Array Nat) :
    Array Nat :=
  compute ()

/-- The positions that the remaining axes determine, in row-major order of the remaining axes:
entry `j` is `gatherRest` at the coordinate there. -/
def gatherRests (s : Shape) (dims : List (Fin s.rank))
    (batchDims : List (Fin s.rank × Fin t.rank)) : Array Nat :=
  Array.ofFn fun j : Fin (Shape.size (s.eraseAxes (dims ++ batchDims.map Prod.fst))) =>
    gatherRest dims batchDims (Coord.unlinearize j)

/-- The positions of a gather are an outer sum: the coordinate that output entry `k` of
`t ++ r` reads (`Tensor.gather_apply`), linearized, is entry `k / size r` of `gatherBases` plus
entry `k % size r` of `gatherRests`, for every gather that `GatherValid` admits. -/
theorem GatherValid.linearize_source_outer {dims : List (Fin s.rank)}
    {batchDims : List (Fin s.rank × Fin t.rank)} (h : GatherValid s t dims batchDims)
    (indices : Tensor (Einops.AxisTuple s.extent dims) t)
    (k : Fin (Shape.size (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst)))) :
    let parts := Coord.appendEquiv t (s.eraseAxes (dims ++ batchDims.map Prod.fst))
      (Coord.unlinearize k)
    (Coord.linearize (h.source (indices parts.1) parts.1 parts.2)).val =
      (gatherBases dims batchDims indices).getD (k / Shape.size
          (s.eraseAxes (dims ++ batchDims.map Prod.fst))) 0 +
        (gatherRests s dims batchDims).getD
          (k % Shape.size (s.eraseAxes (dims ++ batchDims.map Prod.fst))) 0 := by
  intro parts
  rw [h.linearize_source_eq]
  have hparts : parts = _ := Coord.appendEquiv_unlinearize t
    (s.eraseAxes (dims ++ batchDims.map Prod.fst)) k
  rw [hparts]
  simp [gatherBases, gatherRests, Array.getD_eq_getD_getElem?, div_size_lt k.isLt,
    mod_size_lt k.isLt]

end TorchLean.Shape

namespace TorchLean.Tensor

/-- `x` repeated over every index of the leading shape `t`, the broadcast of `x` to `t ++ r`: entry
`k` is entry `k % size r` of `x`, so it reads `x` at the trailing coordinates of each coordinate
(`broadcastLeading_eq_ofCoordFn`), with no coordinates built. -/
def broadcastLeading {β : Type} [Storage β] (t : Shape) {r : Shape} (x : Tensor β r) :
    Tensor β (t ++ r) :=
  Tensor.ofFlatFn fun k => x.getFlat ⟨k.val % Shape.size r, Shape.mod_size_lt k.isLt⟩

/-- `broadcastLeading t x` reads `x` at the trailing coordinates of every coordinate of `t ++ r`. -/
theorem broadcastLeading_eq_ofCoordFn {β : Type} [Storage β] (t : Shape) {r : Shape}
    (x : Tensor β r) :
    broadcastLeading t x = Tensor.ofCoordFn (fun c => x (Shape.Coord.appendEquiv t r c).2) :=
  (Shape.ofCoordFn_appendEquiv_snd t r x).symm

end TorchLean.Tensor

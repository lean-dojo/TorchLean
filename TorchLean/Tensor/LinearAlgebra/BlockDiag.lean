/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Algebra
public import TorchLean.Tensor.Fiber
public import TorchLean.Tensor.ShapeChange.Flatten

/-!
# Affine maps over leading axes

A map applied to every slice of a tensor over leading axes, as `Tensor.mapLeading` applies it, is
affine when the map is. `Tensor.mapLeading_apply_eq_sum_add` expresses the coefficients of the whole
map through those of the map on one slice, for any coefficients and bias over a semiring: between
two coordinates whose leading parts agree they are the coefficients between the trailing parts, and
elsewhere they are zero, and the bias of a coordinate is that of its trailing part.

On flattened tensors the coefficients of a map form a matrix. `Tensor.blockDiag`, as
`torch.block_diag`, places one matrix on the diagonal for every coordinate of the leading axes,
and `Tensor.tile`, as `torch.tile`, repeats a vector once for every such coordinate. If a matrix
applied to the flattened input plus a vector is the flattened map on one slice, the block-diagonal
matrix with that matrix in every block, applied to the flattened input, plus the tiled vector is
the flattened `Tensor.mapLeading` of the map
(`Tensor.contract_blockDiag_add_tile_eq_reshape_mapLeading`). Without leading axes both are the
matrix and the vector themselves (`Tensor.blockDiag_scalar`, `Tensor.tile_scalar`). These are exact
identities over the semiring and assert nothing about a rounded floating-point evaluation.
-/

@[expose] public section

universe u

namespace TorchLean.Tensor

open TorchLean.Shape (Coord)
open scoped BigOperators

/-- The block-diagonal matrix with the matrix `blocks l` on the diagonal for every coordinate `l`
of the leading axes, as `torch.block_diag` of the blocks in row-major order. It has a row per
coordinate of `leading ++ outShape` and a column per coordinate of `leading ++ inShape`, flattened
row-major: the entry between `(l, r)` and `(l', r')` is the entry of `blocks l` between the
flattened `r` and `r'` when `l = l'`, and zero otherwise. -/
def blockDiag {α : Type u} [Storage α] [Zero α] (leading : Shape) {inShape outShape : Shape}
    (blocks : leading.Coord → Tensor α [outShape.size, inShape.size]) :
    Tensor α [(leading ++ outShape).size, (leading ++ inShape).size] :=
  Tensor.ofCoordFn fun entry =>
    let out := Coord.appendEquiv leading outShape (Coord.unlinearize entry.1)
    let input := Coord.appendEquiv leading inShape (Coord.unlinearize entry.2.1)
    if out.1 = input.1 then get2 (blocks out.1) (Coord.linearize out.2) (Coord.linearize input.2)
    else 0

/-- The vector `b` repeated once for every coordinate of the leading axes, as `torch.tile` of `b`
by the number of those coordinates: the entry at the flattened coordinate `(l, r)` of
`leading ++ shape` is the entry of `b` at the flattened `r`. -/
def tile {α : Type u} [Storage α] (leading : Shape) {shape : Shape} (b : Tensor α [shape.size]) :
    Tensor α [(leading ++ shape).size] :=
  Tensor.ofCoordFn fun entry =>
    getScalar b (Coord.linearize (Coord.appendEquiv leading shape (Coord.unlinearize entry.1)).2)

/-- An entry of a block-diagonal matrix between two flattened coordinates is the entry of the
block of their leading part between their trailing parts when the leading parts agree, and zero
otherwise. -/
theorem get2_blockDiag {α : Type u} [Storage α] [Zero α] (leading : Shape)
    {inShape outShape : Shape} (blocks : leading.Coord → Tensor α [outShape.size, inShape.size])
    (out : (leading ++ outShape).Coord) (input : (leading ++ inShape).Coord) :
    get2 (blockDiag leading blocks) (Coord.linearize out) (Coord.linearize input) =
      if (Coord.appendEquiv leading outShape out).1 = (Coord.appendEquiv leading inShape input).1
      then
        get2 (blocks (Coord.appendEquiv leading outShape out).1)
          (Coord.linearize (Coord.appendEquiv leading outShape out).2)
          (Coord.linearize (Coord.appendEquiv leading inShape input).2)
      else 0 := by
  simp only [blockDiag, get2_eq_apply, get_ofCoordFn, Coord.unlinearize_linearize]

/-- An entry of a tiled vector at a flattened coordinate is the entry of the vector at its
trailing part. -/
theorem getScalar_tile {α : Type u} [Storage α] (leading : Shape) {shape : Shape}
    (b : Tensor α [shape.size]) (c : (leading ++ shape).Coord) :
    getScalar (tile leading b) (Coord.linearize c) =
      getScalar b (Coord.linearize (Coord.appendEquiv leading shape c).2) := by
  simp only [tile, getScalar_eq_apply, get_ofCoordFn, Coord.unlinearize_linearize]

/-- Without leading axes the block-diagonal matrix is its one block. -/
theorem blockDiag_scalar {α : Type u} [Storage α] [Zero α] {inShape outShape : Shape}
    (blocks : Shape.scalar.Coord → Tensor α [outShape.size, inShape.size]) :
    blockDiag .scalar blocks = blocks PUnit.unit := by
  apply Tensor.ext
  rintro ⟨row, column, ⟨⟩⟩
  obtain ⟨out, rfl⟩ : ∃ c : outShape.Coord, Coord.linearize c = row :=
    ⟨Coord.unlinearize row, Coord.linearize_unlinearize row⟩
  obtain ⟨input, rfl⟩ : ∃ c : inShape.Coord, Coord.linearize c = column :=
    ⟨Coord.unlinearize column, Coord.linearize_unlinearize column⟩
  exact (get2_blockDiag .scalar blocks out input).trans (ite_eq_left rfl)

/-- Without leading axes the tiled vector is the vector. -/
theorem tile_scalar {α : Type u} [Storage α] {shape : Shape} (b : Tensor α [shape.size]) :
    tile .scalar b = b := by
  apply Tensor.ext_vector
  intro index
  obtain ⟨c, rfl⟩ : ∃ c : shape.Coord, Coord.linearize c = index :=
    ⟨Coord.unlinearize index, Coord.linearize_unlinearize index⟩
  exact getScalar_tile .scalar b c

/-- A matrix applied to a flattened tensor is read at a row as the sum over the coordinates of
the tensor of the entry of the matrix at their flattened position times the entry of the tensor. -/
theorem getScalar_contract_matvec_reshape_eq_sum {α : Type} [Storage α] [CommSemiring α]
    {s : Shape} {m : Nat} (matrix : Tensor α [m, s.size]) (input : Tensor α s) (row : Fin m) :
    getScalar (Tensor.contract matrix (Tensor.reshape input [_] (Shape.size_vector _).symm) _ _
        [m] .matvec) row =
      ∑ c : s.Coord, get2 matrix row (Coord.linearize c) * input c := by
  rw [getScalar_contract_matvec_eq_sum, ← (Coord.equivFin s).sum_comp]
  simp only [Coord.equivFin_apply, getScalar_reshape_linearize]

/-- A map applied to every slice over the leading axes is affine when the map is. If entry `c`
of `f x` is the sum of `coefficient c c' * x c'` over the coordinates `c'` plus `bias c`, then
entry `c` of `mapLeading leading f x` is the sum over the coordinates `c'` of `x` of the
coefficient between the trailing parts of `c` and `c'` when their leading parts agree, and zero
otherwise, times `x c'`, plus the bias of the trailing part of `c`. -/
theorem mapLeading_apply_eq_sum_add {α : Type u} [Storage α] [NonUnitalNonAssocSemiring α]
    (leading : Shape) {inShape outShape : Shape} (f : Tensor α inShape → Tensor α outShape)
    (coefficient : outShape.Coord → inShape.Coord → α) (bias : outShape.Coord → α)
    (hf : ∀ x c, f x c = (∑ c' : inShape.Coord, coefficient c c' * x c') + bias c)
    (x : Tensor α (leading ++ inShape)) (c : (leading ++ outShape).Coord) :
    mapLeading leading f x c =
      (∑ c' : (leading ++ inShape).Coord,
        (if (Coord.appendEquiv leading outShape c).1 = (Coord.appendEquiv leading inShape c').1
          then
            coefficient (Coord.appendEquiv leading outShape c).2
              (Coord.appendEquiv leading inShape c').2
          else 0) * x c') +
        bias (Coord.appendEquiv leading outShape c).2 := by
  simp only [mapLeading_apply, hf]
  congr 1
  rw [← (Coord.appendEquiv leading inShape).symm.sum_comp, Fintype.sum_prod_type,
    Finset.sum_eq_single (Coord.appendEquiv leading outShape c).1]
  · simp [batchSlice_apply]
  · intro other _ hOther
    apply Finset.sum_eq_zero
    intro r _
    simp [Ne.symm hOther]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Over any leading axes, if a matrix applied to the flattened input plus a vector is the
flattened map `f` on one slice, then the block-diagonal matrix with that matrix in every block,
applied to the flattened input, plus the tiled vector is the flattened `mapLeading` of `f`. -/
theorem contract_blockDiag_add_tile_eq_reshape_mapLeading {α : Type} [Storage α] [CommSemiring α]
    (leading : Shape) {inShape outShape : Shape} (f : Tensor α inShape → Tensor α outShape)
    (A : Tensor α [outShape.size, inShape.size]) (b : Tensor α [outShape.size])
    (hf : ∀ x, Tensor.contract A (Tensor.reshape x [_] (Shape.size_vector _).symm) _ _
        [outShape.size] .matvec + b = Tensor.reshape (f x) [_] (Shape.size_vector _).symm)
    (x : Tensor α (leading ++ inShape)) :
    Tensor.contract (blockDiag leading fun _ => A)
        (Tensor.reshape x [_] (Shape.size_vector _).symm) _ _ [(leading ++ outShape).size]
          .matvec + tile leading b =
      Tensor.reshape (mapLeading leading f x) [_] (Shape.size_vector _).symm := by
  have hAffine : ∀ (y : Tensor α inShape) (out : outShape.Coord), f y out =
      (∑ input : inShape.Coord, get2 A (Coord.linearize out) (Coord.linearize input) * y input) +
        getScalar b (Coord.linearize out) := by
    intro y out
    have hEntry := congrArg (fun v => getScalar v (Coord.linearize out)) (hf y)
    simp only [getScalar_add, getScalar_reshape_linearize,
      getScalar_contract_matvec_reshape_eq_sum] at hEntry
    exact hEntry.symm
  apply Tensor.ext_vector
  intro row
  obtain ⟨c, rfl⟩ : ∃ c : (leading ++ outShape).Coord, Coord.linearize c = row :=
    ⟨Coord.unlinearize row, Coord.linearize_unlinearize row⟩
  simp only [getScalar_add, getScalar_reshape_linearize]
  rw [mapLeading_apply_eq_sum_add leading f _ _ hAffine x c,
    getScalar_contract_matvec_reshape_eq_sum, getScalar_tile]
  simp only [get2_blockDiag, ite_mul, zero_mul]

end TorchLean.Tensor

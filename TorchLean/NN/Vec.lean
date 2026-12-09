/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.OfFn
public import TorchLean.Tensor.ShapeChange

/-!
# Vectorization

The analytic autograd proofs share the `Vec` alias (`EuclideanSpace ℝ (Fin n)`) defined here and
one conversion between real tensors and Euclidean vectors: `Tensor.toVec` flattens a tensor of any
shape, coordinate `i` being its entry at the row-major index `i`, and `Tensor.ofVec` inverts it.
The tensor pairing is the Euclidean inner product of the flattenings (`Tensor.dot_eq_inner_toVec`).
A length-`n` tensor is an element of `Vec n` through `Tensor.vectorToVec`, the flattening
transported along `Shape.size_vector`, so the rank-one view is not a second conversion. The row
and column of a flat index built by `finProdFinEquiv` close the file.

## PyTorch correspondence / citations
These conversions play the same role as treating a tensor with `n` entries as an element of
$\mathbb R^n$ when using standard analysis results (mean value theorem, operator norms, etc.).
https://pytorch.org/docs/stable/linalg.html
-/

@[expose] public section


namespace TorchLean

open TorchLean.Tensor

open scoped BigOperators

noncomputable section

/-- Euclidean vectors over `ℝ`. -/
abbrev Vec (n : Nat) := EuclideanSpace ℝ (Fin n)

/--
The Euclidean inner product on `Vec n` is $\langle x,y\rangle=\sum_i x_i y_i$.
-/
theorem Vec.inner_eq_sum_mul {n : Nat} (x y : Vec n) :
    inner ℝ x y = ∑ i : Fin n, x i * y i := by
  classical
  simpa [Vec, dotProduct, mul_comm] using
    (EuclideanSpace.inner_eq_star_dotProduct (x := x) (y := y))

/--
Flatten a real tensor into a Euclidean vector: coordinate `i` is the entry stored at the row-major
index `i`, the analysis-friendly view of a tensor with `Shape.size s` entries.
-/
def Tensor.toVec {s : Shape} (t : Tensor ℝ s) : Vec (Shape.size s) :=
  (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin (Shape.size s))).symm t.getFlat

/-- Coordinate `i` of the flattening is the entry at the row-major index `i`. -/
@[simp] theorem Tensor.toVec_ofLp {s : Shape} (t : Tensor ℝ s) (i : Fin (Shape.size s)) :
    (toVec t).ofLp i = t.getFlat i :=
  rfl

/-- The entries of the vectorization of a tensor are its entries in row-major order. -/
theorem Tensor.toVec_apply {s : Shape} (t : Tensor ℝ s) (i : Fin (Shape.size s)) :
    toVec t i = t ((Shape.Coord.equivFin s).symm i) :=
  congrArg t.getFlat ((Shape.Coord.equivFin s).apply_symm_apply i).symm

/-- The sole coordinate obtained by vectorizing a scalar tensor is the scalar itself. -/
theorem Tensor.toVec_scalar (x : ℝ) (i : Fin (Shape.size Shape.scalar)) :
    toVec (t := (Tensor.scalar x : Tensor ℝ .scalar)) i = x := by
  rw [toVec_apply]
  rfl

/-- Inverse of `toVec`: the tensor of shape `s` whose row-major entries are the coordinates. -/
def Tensor.ofVec {s : Shape} (v : Vec (Shape.size s)) : Tensor ℝ s :=
  Tensor.ofFlatFn v.ofLp

/-- The row-major entry `i` of the tensor built from a vector is coordinate `i`. -/
@[simp] theorem Tensor.getFlat_ofVec {s : Shape} (v : Vec (Shape.size s))
    (i : Fin (Shape.size s)) :
    (ofVec v).getFlat i = v.ofLp i :=
  getFlat_ofFlatFn v.ofLp i

/-- Vectorizing a tensor built from a vector gives the vector back. -/
@[simp] theorem Tensor.toVec_ofVec {s : Shape} (v : Vec (Shape.size s)) :
    toVec (t := ofVec (s := s) v) = v := by
  ext i
  exact getFlat_ofVec v i

/-- `ofVec` undoes `toVec`, so the two maps are mutually inverse.

With both round trips as `simp` lemmas, the calculus can work in `EuclideanSpace` and state
its conclusions about tensors. -/
@[simp] theorem Tensor.ofVec_toVec {s : Shape} (t : Tensor ℝ s) :
    ofVec (s := s) (toVec (t := t)) = t :=
  ofFlatFn_getFlat t

/--
The pairing `dot` of two real tensors is the Euclidean inner product of their vectorizations.
This carries the tape adjointness laws, stated with `dot`, to statements about `inner`.
-/
theorem Tensor.dot_eq_inner_toVec {s : Shape} (a b : Tensor ℝ s) :
    Tensor.dotProduct a b = inner ℝ (toVec (t := a)) (toVec (t := b)) := by
  rw [Vec.inner_eq_sum_mul]
  simp only [toVec_apply]
  exact ((Shape.Coord.equivFin s).symm.sum_comp fun c => a c * b c).symm

/--
The rank-one view of a length-`n` tensor as an element of `Vec n`: the flattening `toVec`
transported along `Shape.size_vector`.
-/
def Tensor.vectorToVec {n : Nat} (t : Tensor ℝ [n]) : Vec n :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (finCongr (Shape.size_vector n)) (toVec t)

/-- Coordinate evaluation of the Euclidean view of a rank-one tensor. -/
@[simp] theorem Tensor.vectorToVec_ofLp {n : Nat} (t : Tensor ℝ [n]) (i : Fin n) :
    (vectorToVec t).ofLp i = Tensor.getScalar t i := by
  rw [getScalar_eq_apply]
  change t.getFlat (Fin.cast (Shape.size_vector n).symm i) =
    t.getFlat (Shape.Coord.linearize (s := [n]) (i, PUnit.unit))
  exact congrArg t.getFlat (Fin.ext (Shape.Coord.val_linearize_vector i).symm)

/--
Convert a Euclidean vector `Vec n` back into a rank-one tensor (`Tensor ℝ [n]`), inverting
`vectorToVec`: `ofVec` after transporting back along `Shape.size_vector`.
-/
def Tensor.vectorOfVec {n : Nat} (v : Vec n) : Tensor ℝ [n] :=
  ofVec ((LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (finCongr (Shape.size_vector n))).symm v)

/-- `vectorToVec` is a left inverse of `vectorOfVec`. -/
@[simp] theorem Tensor.vectorToVec_vectorOfVec {n : Nat} (v : Vec n) :
    vectorToVec (vectorOfVec v) = v := by
  rw [vectorToVec, vectorOfVec, toVec_ofVec, LinearIsometryEquiv.apply_symm_apply]

/-- Coordinate evaluation commutes with conversion from a Euclidean vector. -/
@[simp] theorem Tensor.getScalar_vectorOfVec {n : Nat} (v : Vec n) (i : Fin n) :
    Tensor.getScalar (vectorOfVec v) i = v.ofLp i := by
  rw [← vectorToVec_ofLp, vectorToVec_vectorOfVec]

/-- `vectorOfVec` is a left inverse of `vectorToVec`. -/
@[simp] theorem Tensor.vectorOfVec_vectorToVec {n : Nat} (t : Tensor ℝ [n]) :
    vectorOfVec (vectorToVec t) = t := by
  rw [vectorToVec, vectorOfVec, LinearIsometryEquiv.symm_apply_apply, ofVec_toVec]

/-- For vectors, the pairing `dot` is the Euclidean inner product of the `vectorToVec` images. -/
theorem Tensor.dot_eq_inner_vectorToVec {n : Nat} (a b : Tensor ℝ [n]) :
    Tensor.dotProduct a b = inner ℝ (vectorToVec a) (vectorToVec b) := by
  rw [dot_eq_inner_toVec, vectorToVec, vectorToVec, LinearIsometryEquiv.inner_map_map]

/-- Row recovered from a flat index built by `finProdFinEquiv`. -/
@[simp]
theorem Fin.divNat_finProdFinEquiv {m n : Nat} (p : Fin m × Fin n) :
    (finProdFinEquiv (m := m) (n := n) p).divNat = p.1 := by
  have h := congrArg Prod.fst
    ((finProdFinEquiv : Fin m × Fin n ≃ Fin (m * n)).left_inv p)
  -- `finProdFinEquiv.symm` is `(divNat, modNat)`.
  simpa [finProdFinEquiv] using h

/-- Column recovered from a flat index built by `finProdFinEquiv`. -/
@[simp]
theorem Fin.modNat_finProdFinEquiv {m n : Nat} (p : Fin m × Fin n) :
    (finProdFinEquiv (m := m) (n := n) p).modNat = p.2 := by
  have h := congrArg Prod.snd
    ((finProdFinEquiv : Fin m × Fin n ≃ Fin (m * n)).left_inv p)
  simpa [finProdFinEquiv] using h

end
end TorchLean

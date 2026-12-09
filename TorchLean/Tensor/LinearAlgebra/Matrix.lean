/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.LinearAlgebra.Matrix.Trace
public import TorchLean.Tensor.Reduce.Sum
public import TorchLean.Tensor.Contract

/-!
# Matrix tensors as Mathlib matrices

`Tensor.matrixEquiv α m n` reads an `m × n` tensor over any scalar type as a Mathlib matrix, entry
by entry. Under it `Tensor.matmul` is the matrix product over any semiring (`matrixEquiv_matmul`),
swapping the two axes with `Shape.adjacentSwap [m, n] 0` is the transpose
(`matrixEquiv_permute_adjacentSwap`), `Tensor.eye` is `1` (`matrixEquiv_eye`), the matrix-vector
contraction is `Matrix.mulVec` (`getScalar_contract_matvec_eq_mulVec`), `+`, `-`, `•` and
`Tensor.scale` are the module operations, and a matrix built by `Tensor.ofCoordFn` is `Matrix.of`
of its entries. An identity between matrix programs then follows from Mathlib's matrix ring:
apply the equivalence's injectivity and rewrite both sides with these lemmas.

So proved, the transpose is an involution over any scalar type (`transpose_transpose`), the
identity is a right unit over any semiring (`matmul_eye`), and over a commutative semiring
matrix-vector products associate (`contract_matvec_assoc`), the transpose reverses products
(`transpose_matmul`), and under the Frobenius pairing `Tensor.dotProduct`, which is
$\operatorname{tr}(A^\mathsf{T}B)$ (`dot_self_eq_trace` for `B = A`), multiplying by a matrix on
either side is adjoint to multiplying by its transpose on that side (`dot_matmul_right_adjoint`,
`dot_matmul_left_adjoint`). Each result assumes only the laws its proof uses, so `ℝ` is one
instance; they are exact identities and say nothing of a rounded floating-point evaluation.
-/

@[expose] public section

namespace TorchLean.Tensor

open Shape (Coord)

universe u

/--
The canonical equivalence between a rank-two coordinate tensor and a mathlib
matrix with the same row and column index types.
-/
def matrixEquiv (α : Type u) [Storage α] (rows columns : Nat) :
    Tensor α [rows, columns] ≃ Matrix (Fin rows) (Fin columns) α where
  toFun tensor row column :=
    tensor (row, column, PUnit.unit)
  invFun matrix :=
    Tensor.ofCoordFn fun coordinate =>
      matrix coordinate.1 coordinate.2.1
  left_inv tensor := by
    refine Tensor.ext fun coordinate => ?_
    rcases coordinate with ⟨row, column, scalarCoordinate⟩
    cases scalarCoordinate
    exact Tensor.get_ofCoordFn
      (fun coordinate : Coord [rows, columns] =>
        tensor (coordinate.1, coordinate.2.1, PUnit.unit))
      (row, column, PUnit.unit)
  right_inv matrix := by
    ext row column
    exact Tensor.get_ofCoordFn
      (fun coordinate : Coord [rows, columns] =>
        matrix coordinate.1 coordinate.2.1)
      (row, column, PUnit.unit)

variable {α : Type u} [Storage α] {rows columns : Nat}

/-- The matrix view reads the same row and column entry as the tensor view. -/
@[simp] theorem matrixEquiv_apply (tensor : Tensor α [rows, columns])
    (row : Fin rows) (column : Fin columns) :
    matrixEquiv α rows columns tensor row column =
      tensor (row, column, PUnit.unit) :=
  rfl

/-- The inverse matrix view rebuilds the corresponding rank-two tensor entry. -/
@[simp] theorem matrixEquiv_symm_apply
    (matrix : Matrix (Fin rows) (Fin columns) α)
    (coordinate : Coord [rows, columns]) :
    (matrixEquiv α rows columns).symm matrix coordinate =
      matrix coordinate.1 coordinate.2.1 :=
  Tensor.get_ofCoordFn _ _

end TorchLean.Tensor

namespace TorchLean.Tensor

open scoped BigOperators Matrix

/-! ## Mathlib matrix view

`matrixEquiv_matmul`, `matrixEquiv_permute_adjacentSwap`, `getScalar_contract_matvec_eq_mulVec` and
`matrixEquiv_eye` carry the matrix product, transpose, matrix-vector product and identity
across `Tensor.matrixEquiv`. `contract_matvec_assoc`, `transpose_transpose`,
`transpose_matmul`, `get2_eye` and `matmul_eye` are proved from the Mathlib matrix
identities through these rules.
-/

/-- `Tensor.matmul` is the Mathlib matrix product under `Tensor.matrixEquiv`, over any semiring. -/
theorem matrixEquiv_matmul {R : Type} [Storage R] [Semiring R] {m n p : Nat} (A : Tensor R [m, n])
    (B : Tensor R [n, p]) :
    Tensor.matrixEquiv R m p (Tensor.matmul A B) =
      Tensor.matrixEquiv R m n A * Tensor.matrixEquiv R n p B := by
  ext i j
  simpa [Matrix.mul_apply, get2_eq_apply] using get2_matmul_eq_sum A B i j

/-- The matrix transpose `permute A (Shape.adjacentSwap [m, n] 0) [n, m]` is the Mathlib
transpose under `Tensor.matrixEquiv`. -/
theorem matrixEquiv_permute_adjacentSwap {α : Type} [Storage α] {m n : Nat}
    (A : Tensor α [m, n]) :
    Tensor.matrixEquiv α n m (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) =
      Matrix.transpose (Tensor.matrixEquiv α m n A) := by
  ext i j
  simp only [Tensor.matrixEquiv_apply, Matrix.transpose_apply]
  exact permute_adjacentSwap_zero_apply A _ (i, j, PUnit.unit)

/-- `Tensor.contract` with `.matvec` is `Matrix.mulVec` of the matrix view, read through
`getScalar`. -/
theorem getScalar_contract_matvec_eq_mulVec {R : Type} [Storage R] [CommSemiring R] {m n : Nat}
    (A : Tensor R [m, n]) (x : Tensor R [n]) :
    getScalar (Tensor.contract A x _ _ [m] .matvec) =
      Matrix.mulVec (Tensor.matrixEquiv R m n A) (getScalar x) := by
  funext i
  simp [getScalar_contract_matvec_eq_sum, Matrix.mulVec, dotProduct,
    get2_eq_apply]

/-- `Tensor.eye n` is the Mathlib identity matrix under `Tensor.matrixEquiv`. -/
theorem matrixEquiv_eye {α : Type} [Storage α] [Zero α] [One α] (n : Nat) :
    Tensor.matrixEquiv α n n (Tensor.eye (α := α) n) = 1 := by
  ext i j
  simp [Tensor.eye, Matrix.one_apply, Fin.ext_iff]

/-! ## Matrix and vector algebra -/

/-- Associativity of matrix-vector multiplication: `A (B x) = (A B) x`. -/
theorem contract_matvec_assoc {R : Type} [Storage R] [CommSemiring R] {m n p : Nat}
  (A : Tensor R [m, n])
  (B : Tensor R [n, p])
  (x : Tensor R [p]) :
  Tensor.contract A (Tensor.contract B x _ _ [n] .matvec) _ _ [m] .matvec =
  Tensor.contract (Tensor.matmul A B) x _ _ [m] .matvec := by
  apply Tensor.ext_vector
  intro i
  simp only [getScalar_contract_matvec_eq_mulVec, matrixEquiv_matmul, Matrix.mulVec_mulVec]

/-- Coordinate rule for the matrix transpose `permute A (Shape.adjacentSwap [m, n] 0) [n, m]`:
`(Aᵀ)[i,j] = A[j,i]`. -/
theorem get2_permute_adjacentSwap {α : Type} [Storage α] {m n : Nat}
  (A : Tensor α [m, n]) (i : Fin n) (j : Fin m) :
  get2 (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) i j = get2 A j i := by
  rw [permute_adjacentSwap_zero]
  simp [get2]

/-- Matrix extensionality: matrices are equal when all their entries are equal. -/
theorem ext_get2 {α : Type} [Storage α] {m n : Nat} {A B : Tensor α [m, n]} :
  (∀ i : Fin m, ∀ j : Fin n, get2 A i j = get2 B i j) → A = B := by
  intro h
  apply Tensor.ext
  rintro ⟨i, j, ⟨⟩⟩
  exact h i j

/-- Matrix transpose is an involution. -/
theorem transpose_transpose {α : Type} [Storage α] {m n : Nat}
    (A : Tensor α [m, n]) :
    Tensor.permute (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
      (Shape.adjacentSwap [n, m] 0) [m, n] = A := by
  apply (Tensor.matrixEquiv α m n).injective
  rw [matrixEquiv_permute_adjacentSwap, matrixEquiv_permute_adjacentSwap,
    Matrix.transpose_transpose]

/-- Transpose of a product: `(A ⬝ B)ᵀ = Bᵀ ⬝ Aᵀ`. -/
theorem transpose_matmul {R : Type} [Storage R] [CommSemiring R] {m n p : Nat}
  (A : Tensor R [m, n])
  (B : Tensor R [n, p]) :
  Tensor.permute (Tensor.matmul A B) (Shape.adjacentSwap [m, p] 0) [p, m] =
  Tensor.matmul (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
    (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) := by
  apply (Tensor.matrixEquiv R p m).injective
  simp only [matrixEquiv_permute_adjacentSwap, matrixEquiv_matmul, Matrix.transpose_mul]

/-! ## Frobenius dot and matmul adjointness -/

/-- The `dot` of two matrices is the Frobenius inner product `∑ i, ∑ j, A i j * B i j`. -/
theorem dot_mat_eq_sum {R : Type} [Storage R] [CommSemiring R] {m n : Nat}
  (A B : Tensor R [m, n]) :
  Tensor.dotProduct A B = ∑ i : Fin m, ∑ j : Fin n, (get2 A i j) * (get2 B i j) := by
  rw [dot_eq_sum_unstack]
  apply Finset.sum_congr rfl
  intro i _
  rw [dot_vector_eq_sum]
  simp only [get2_eq_getScalar_unstack]

/-- Right adjointness of matrix multiplication under the Frobenius `dot`:
`⟪A ⬝ B, C⟫ = ⟪A, C ⬝ Bᵀ⟫`. -/
theorem dot_matmul_right_adjoint
  {R : Type} [Storage R] [CommSemiring R] {m n p : Nat}
  (A : Tensor R [m, n])
  (B : Tensor R [n, p])
  (C : Tensor R [m, p]) :
  Tensor.dotProduct (Tensor.matmul A B) C =
    Tensor.dotProduct A
      (Tensor.matmul C (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])) := by
  classical
  -- Interchange the two inner indices of the finite triple sum.
  -- LHS: ∑ i ∑ j (∑ k Aik*Bkj) * Cij
  -- RHS: ∑ i ∑ k Aik * (∑ j Cij*Bkj)
  rw [dot_mat_eq_sum (A := Tensor.matmul A B) (B := C)]
  rw [dot_mat_eq_sum (A := A)
    (B := Tensor.matmul C (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n]))]
  simp [get2_matmul_eq_sum, get2_permute_adjacentSwap, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl ?_
  intro i _
  simpa [mul_assoc, mul_left_comm, mul_comm] using
    (Finset.sum_comm (s := (Finset.univ : Finset (Fin p))) (t := (Finset.univ : Finset (Fin n)))
      (f := fun j k => get2 A i k * (get2 C i j * get2 B k j)))

/-- Transpose invariance of the Frobenius dot-product: `⟪Aᵀ, Bᵀ⟫ = ⟪A, B⟫`. -/
theorem dot_transpose {R : Type} [Storage R] [CommSemiring R] {m n : Nat}
  (A B : Tensor R [m, n]) :
  Tensor.dotProduct (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
    (Tensor.permute B (Shape.adjacentSwap [m, n] 0) [n, m]) = Tensor.dotProduct A B := by
  classical
  calc
    Tensor.dotProduct (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
        (Tensor.permute B (Shape.adjacentSwap [m, n] 0) [n, m]) =
        ∑ i : Fin n, ∑ j : Fin m,
          get2 (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) i j *
            get2 (Tensor.permute B (Shape.adjacentSwap [m, n] 0) [n, m]) i j :=
      dot_mat_eq_sum _ _
    _ = ∑ i : Fin n, ∑ j : Fin m, get2 A j i * get2 B j i := by
      simp [get2_permute_adjacentSwap]
    _ = ∑ j : Fin m, ∑ i : Fin n, get2 A j i * get2 B j i := Finset.sum_comm
    _ = Tensor.dotProduct A B := (dot_mat_eq_sum A B).symm

/-- Left adjointness of matrix multiplication under the Frobenius `dot`:
`⟪A ⬝ B, C⟫ = ⟪B, Aᵀ ⬝ C⟫`. -/
theorem dot_matmul_left_adjoint
  {R : Type} [Storage R] [CommSemiring R] {m n p : Nat}
  (A : Tensor R [m, n])
  (B : Tensor R [n, p])
  (C : Tensor R [m, p]) :
  Tensor.dotProduct (Tensor.matmul A B) C =
    Tensor.dotProduct B
      (Tensor.matmul (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) C) := by
  classical
  -- Transpose, apply the right-adjoint lemma, and transpose back:
  -- ⟪A·B, C⟫ = ⟪(A·B)ᵀ, Cᵀ⟫ = ⟪Bᵀ·Aᵀ, Cᵀ⟫ = ⟪Bᵀ, Cᵀ·A⟫ = ⟪B, (Cᵀ·A)ᵀ⟫ = ⟪B, Aᵀ·C⟫.
  have htrans :=
    (dot_transpose (m := m) (n := p) (A := Tensor.matmul A B) (B := C)).symm
  have hmulT :
      Tensor.permute (Tensor.matmul A B) (Shape.adjacentSwap [m, p] 0) [p, m] =
        Tensor.matmul (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
          (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) :=
    transpose_matmul (A := A) (B := B)
  have hadj :
      Tensor.dotProduct (Tensor.matmul (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
          (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]))
          (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m])
        =
      Tensor.dotProduct (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
        (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m])
          (Tensor.permute (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
            (Shape.adjacentSwap [n, m] 0) [m, n]))
          := by
    simpa using
      (dot_matmul_right_adjoint (A := Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
        (B := Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
        (C := Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]))
  have hAinv : Tensor.permute (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m])
      (Shape.adjacentSwap [n, m] 0) [m, n] = A :=
    transpose_transpose (A := A)
  have hCinv : Tensor.permute (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m])
      (Shape.adjacentSwap [p, m] 0) [m, p] = C :=
    transpose_transpose (A := C)
  -- `dot (Bᵀ) D = dot B (Dᵀ)` for matching shapes.
  have hdot_swap :
      Tensor.dotProduct (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
          (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) A)
        =
      Tensor.dotProduct B (Tensor.permute
          (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) A)
          (Shape.adjacentSwap [p, n] 0) [n, p]) := by
    have := dot_transpose (m := n) (n := p)
      (A := B) (B := Tensor.permute
        (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) A)
        (Shape.adjacentSwap [p, n] 0) [n, p])
    simpa [transpose_transpose, hCinv] using this
  calc
    Tensor.dotProduct (Tensor.matmul A B) C
        = Tensor.dotProduct
            (Tensor.permute (Tensor.matmul A B) (Shape.adjacentSwap [m, p] 0) [p, m])
            (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) := htrans
    _ = Tensor.dotProduct (Tensor.matmul (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
          (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]))
        (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) := by
          simp [hmulT]
    _ = Tensor.dotProduct (Tensor.permute B (Shape.adjacentSwap [n, p] 0) [p, n])
          (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) A) := by
          simpa [hAinv] using hadj
    _ = Tensor.dotProduct B (Tensor.permute
          (Tensor.matmul (Tensor.permute C (Shape.adjacentSwap [m, p] 0) [p, m]) A)
          (Shape.adjacentSwap [p, n] 0) [n, p]) := hdot_swap
    _ = Tensor.dotProduct B
        (Tensor.matmul (Tensor.permute A (Shape.adjacentSwap [m, n] 0) [n, m]) C) := by
          simp [transpose_matmul, hCinv]

/-! ## Entry rules for matrix-shaped tensor operations -/

section MatrixEntries

variable {α : Type} [Storage α]

/-- Entries of the identity matrix, in the `get2` form the certificate proofs consume. -/
theorem get2_eye [Zero α] [One α] {n : Nat} (i j : Fin n) :
    get2 (Tensor.eye (α := α) n) i j = if i = j then 1 else 0 := by
  rw [get2_eq_apply, ← Tensor.matrixEquiv_apply, matrixEquiv_eye, Matrix.one_apply]

/-- Entry rule for matrix-shaped tensor addition. -/
theorem get2_add [Add α] {m n : Nat} (A B : Tensor α [m, n]) (i : Fin m) (j : Fin n) :
    get2 (A + B) i j = get2 A i j + get2 B i j := by
  simp [add_def]

/-- Entry rule for matrix-shaped tensor scaling. -/
theorem get2_scale [Mul α] {m n : Nat} (A : Tensor α [m, n]) (c : α) (i : Fin m) (j : Fin n) :
    get2 (Tensor.scale A c) i j = get2 A i j * c := by
  simp [Tensor.scale]

/-- Entry rule for matrix-shaped tensor subtraction. -/
theorem get2_sub [Sub α] {m n : Nat} (A B : Tensor α [m, n]) (i : Fin m) (j : Fin n) :
    get2 (A - B) i j = get2 A i j - get2 B i j := by
  simp [sub_def]

end MatrixEntries

/-! ## Units -/

/-- Right multiplication by the identity matrix leaves a matrix over a semiring unchanged. -/
theorem matmul_eye {R : Type} [Storage R] [Semiring R] {m n : Nat} (A : Tensor R [m, n]) :
    Tensor.matmul A (Tensor.eye (α := R) n) = A := by
  apply (Tensor.matrixEquiv R m n).injective
  rw [matrixEquiv_matmul, matrixEquiv_eye, Matrix.mul_one]

/-- Scaling a matrix by `1` returns the matrix. -/
theorem scale_one {α : Type} [Storage α] [MulOneClass α] {m n : Nat} (Q : Tensor α [m, n]) :
    Tensor.scale Q 1 = Q := by
  apply ext_get2
  intro i j
  rw [get2_scale, mul_one]

variable {m n : Nat}

/-- Tensor addition is matrix addition. -/
@[simp] theorem matrixEquiv_add {R : Type} [Storage R] [Add R] (A B : Tensor R [m, n]) :
    matrixEquiv R m n (A + B) = matrixEquiv R m n A + matrixEquiv R m n B := by
  ext i j
  have h := get2_add A B i j
  rw [get2_eq_apply, get2_eq_apply, get2_eq_apply] at h
  simpa only [Matrix.add_apply, Tensor.matrixEquiv_apply] using h

/-- Tensor subtraction is matrix subtraction. -/
@[simp] theorem matrixEquiv_sub {R : Type} [Storage R] [Sub R] (A B : Tensor R [m, n]) :
    matrixEquiv R m n (A - B) = matrixEquiv R m n A - matrixEquiv R m n B := by
  ext i j
  have h := get2_sub A B i j
  rw [get2_eq_apply, get2_eq_apply, get2_eq_apply] at h
  simpa only [Matrix.sub_apply, Tensor.matrixEquiv_apply] using h

/-- A scalar multiple of a tensor is the scalar multiple of its matrix, for any action of the
scalars on the entries. -/
@[simp] theorem matrixEquiv_smul {R S : Type*} [Storage R] [SMul S R] (a : S)
    (A : Tensor R [m, n]) :
    matrixEquiv R m n (a • A) = a • matrixEquiv R m n A := by
  ext i j
  simp only [Tensor.matrixEquiv_apply, Tensor.smul_apply, Matrix.smul_apply]

/-- `Tensor.scale A c` is `c • A` over a commutative semiring, so its matrix is
`c • matrixEquiv A` (`matrixEquiv_smul`). -/
@[simp] theorem matrixEquiv_scale {R : Type} [Storage R] [CommSemiring R] (A : Tensor R [m, n])
    (c : R) :
    matrixEquiv R m n (Tensor.scale A c) = c • matrixEquiv R m n A := by
  rw [← matrixEquiv_smul]
  exact congrArg _ (Tensor.ext fun i => by simp [Tensor.scale, mul_comm])

/-- A matrix built from a function of its coordinates is `Matrix.of` that function. -/
theorem matrixEquiv_ofCoordFn {α : Type} [Storage α] (values : Shape.Coord [m, n] → α) :
    matrixEquiv α m n (Tensor.ofCoordFn values) =
      Matrix.of fun i j => values (i, j, PUnit.unit) := by
  ext i j
  rw [Tensor.matrixEquiv_apply, Matrix.of_apply, Tensor.get_ofCoordFn]

/-- The squared Frobenius norm `Tensor.dotProduct A A` is $\operatorname{tr}(A^\mathsf{T}A)$. -/
theorem dot_self_eq_trace {R : Type} [Storage R] [CommSemiring R] (A : Tensor R [m, n]) :
    Tensor.dotProduct A A = Matrix.trace ((matrixEquiv R m n A)ᵀ * matrixEquiv R m n A) := by
  rw [dot_mat_eq_sum, Finset.sum_comm]
  simp [Matrix.trace, Matrix.mul_apply, get2_eq_apply]

end TorchLean.Tensor

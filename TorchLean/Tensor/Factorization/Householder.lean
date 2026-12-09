/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Householder
public import TorchLean.Tensor.Factorization.Correctness
public import TorchLean.Tensor.Factorization.Decomposition
public import TorchLean.Tensor.LinearAlgebra.Matrix
public import Mathlib.Algebra.BigOperators.Field

/-!
# Householder QR is orthogonal

Over `ℝ`, `householderQ A` is an orthogonal matrix for every square `A`
(`householderQ_orthogonal`): the scaled norm is the Euclidean norm (`Factorization.normFn_eq_sqrt`),
so each step reflects by $I-2uu^\mathsf{T}$ with a unit `u`, which is orthogonal; a column that is
skipped applies the identity, and the sign correction multiplies columns by $\pm1$. No rank
condition is needed, unlike Gram-Schmidt's positive pivots.
-/

@[expose] public section

open TorchLean
open FloatLib.Numerics (MathFunctions)
-- Before `namespace TorchLean`, where `Matrix` would name `TorchLean.Matrix`.
open scoped Matrix

namespace TorchLean.Tensor

open TorchLean.Tensor (matrixEquiv)

variable {n : ℕ}

/-- A reflection keeps a matrix with orthonormal columns orthonormal:
$Q-\tfrac{2}{v^\mathsf{T}v}(Qv)v^\mathsf{T}=Q(I-\tfrac{2}{v^\mathsf{T}v}vv^\mathsf{T})$, and the
second factor is the reflector of `Factorization.conjTranspose_reflector_mul_self`. -/
theorem reflect_orthogonal {Q : Matrix (Fin n) (Fin n) ℝ} (hQ : Qᵀ * Q = 1) (v : Fin n → ℝ)
    (hv : v ⬝ᵥ v ≠ 0) :
    (Q - (2 / (v ⬝ᵥ v)) • Matrix.vecMulVec (Q *ᵥ v) v)ᵀ *
      (Q - (2 / (v ⬝ᵥ v)) • Matrix.vecMulVec (Q *ᵥ v) v) = 1 := by
  set c := 2 / (v ⬝ᵥ v)
  have hH : Q - c • Matrix.vecMulVec (Q *ᵥ v) v = Q * Factorization.reflector v c := by
    rw [Factorization.reflector, star_trivial, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul,
      Matrix.mul_vecMulVec]
  have hR : (Factorization.reflector v c)ᵀ * Factorization.reflector v c = 1 := by
    have h := Factorization.conjTranspose_reflector_mul_self (v := v) (τ := c) (by
      simp only [star_trivial, c]
      field_simp
      ring)
    rwa [Matrix.conjTranspose_eq_transpose_of_trivial] at h
  rw [hH, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ, hQ, Matrix.one_mul, hR]

/-- One Householder step keeps the `Q` part orthogonal. -/
theorem householderStep_orthogonal (k : Fin n) (QR : Tensor ℝ [n, n] × Tensor ℝ [n, n])
    (h : (matrixEquiv ℝ n n QR.1)ᵀ * matrixEquiv ℝ n n QR.1 = 1) :
    (matrixEquiv ℝ n n (householderStep k QR).1)ᵀ * matrixEquiv ℝ n n (householderStep k QR).1 =
      1 := by
  unfold householderStep
  dsimp only
  split
  · rename_i hpos
    set x : Fin n → ℝ := fun i => if k ≤ i then get2 QR.2 i k else 0
    set v : Fin n → ℝ := fun i =>
      if i = k then x i / Factorization.normFn x +
          Context.signNonzero (x k / Factorization.normFn x) else x i / Factorization.normFn x
    set u : Tensor ℝ [n] := Tensor.ofFn fun i => v i / Factorization.normFn v
    set w : Fin n → ℝ := fun i => u.getScalar i
    have hnorm : 0 < Factorization.normFn x := by simpa [Context.isGreater] using hpos
    have hvk : v k ≠ 0 := by
      simp only [v, ite_true]
      unfold Context.signNonzero
      by_cases hx : (0 : ℝ) > x k / Factorization.normFn x
      · have : Context.isGreater (0 : ℝ) (x k / Factorization.normFn x) = true := by
          simpa [Context.isGreater] using hx
        rw [this]
        simp only [ite_true]
        linarith
      · have : Context.isGreater (0 : ℝ) (x k / Factorization.normFn x) = false := by
          simpa [Context.isGreater] using hx
        rw [this]
        simp only [Bool.false_eq_true, ite_false]
        have := not_lt.mp hx
        linarith
    have hvv : 0 < v ⬝ᵥ v := by
      have hle : v k * v k ≤ v ⬝ᵥ v := by
        simpa [dotProduct] using
          Finset.single_le_sum (f := fun i => v i * v i) (fun i _ => mul_self_nonneg (v i))
            (Finset.mem_univ k)
      have : 0 < v k * v k := mul_self_pos.mpr hvk
      linarith
    have hlength : Factorization.normFn v = Real.sqrt (v ⬝ᵥ v) := Factorization.normFn_eq_sqrt v
    have hww : w ⬝ᵥ w = 1 := by
      have hw : w = fun i => v i / Real.sqrt (v ⬝ᵥ v) := by
        funext i
        simp [w, u, hlength]
      rw [hw]
      simp only [dotProduct, div_mul_div_comm, ← Finset.sum_div]
      rw [Real.mul_self_sqrt (show (0 : ℝ) ≤ ∑ i, v i * v i from hvv.le)]
      exact div_self (show (∑ i, v i * v i) ≠ 0 from hvv.ne')
    have hQ : matrixEquiv ℝ n n (Tensor.ofCoordFn fun (i, j, _) => get2 QR.1 i j -
        2 * ((Tensor.contract QR.1 u _ _ [n] .matvec).getScalar i * u.getScalar j)) =
        matrixEquiv ℝ n n QR.1 -
          (2 / (w ⬝ᵥ w)) • Matrix.vecMulVec (matrixEquiv ℝ n n QR.1 *ᵥ w) w := by
      rw [matrixEquiv_ofCoordFn, hww, div_one]
      ext i j
      simp [getScalar_contract_matvec_eq_mulVec, w, Matrix.vecMulVec_apply, get2_eq_apply]
    rw [hQ]
    exact reflect_orthogonal h w (by rw [hww]; exact one_ne_zero)
  · exact h

/-- **Householder QR is orthogonal**: for every real square matrix `A`, `householderQ A` has
orthonormal columns. -/
theorem householderQ_orthogonal (A : Tensor ℝ [n, n]) :
    (matrixEquiv ℝ n n (householderQ A))ᵀ * matrixEquiv ℝ n n (householderQ A) = 1 := by
  set QR := (List.finRange n).foldl (fun QR k => householderStep k QR)
    (Tensor.eye (α := ℝ) n, A)
  have hfold : ∀ (ks : List (Fin n)) (QR₀ : Tensor ℝ [n, n] × Tensor ℝ [n, n]),
      (matrixEquiv ℝ n n QR₀.1)ᵀ * matrixEquiv ℝ n n QR₀.1 = 1 →
      (matrixEquiv ℝ n n (ks.foldl (fun QR k => householderStep k QR) QR₀).1)ᵀ *
        matrixEquiv ℝ n n (ks.foldl (fun QR k => householderStep k QR) QR₀).1 = 1 := by
    intro ks
    induction ks with
    | nil => exact fun _ h => h
    | cons k ks ih => exact fun QR₀ h => ih _ (householderStep_orthogonal k QR₀ h)
  have hQR : (matrixEquiv ℝ n n QR.1)ᵀ * matrixEquiv ℝ n n QR.1 = 1 :=
    hfold _ _ (by simp [matrixEquiv_eye])
  set s : Fin n → ℝ := fun j => Context.signNonzero (get2 QR.2 j j)
  have hs : ∀ j, s j * s j = 1 := fun j => by
    simp only [s, Context.signNonzero]
    split <;> norm_num
  have hD : matrixEquiv ℝ n n (householderQ A) = matrixEquiv ℝ n n QR.1 * Matrix.diagonal s := by
    unfold householderQ
    rw [matrixEquiv_ofCoordFn]
    ext i j
    simp [Matrix.mul_diagonal, s, QR, get2_eq_apply]
  rw [hD, Matrix.transpose_mul, Matrix.diagonal_transpose, Matrix.mul_assoc,
    ← Matrix.mul_assoc (matrixEquiv ℝ n n QR.1)ᵀ, hQR, Matrix.one_mul,
    Matrix.diagonal_mul_diagonal]
  rw [← Matrix.diagonal_one]
  congr 1
  funext j
  exact hs j

end TorchLean.Tensor

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Factorization.Orthonormal

/-!
# Exact solves through the Cholesky factor

Over `ℝ` we prove that the solves in `TorchLean.Tensor.Factorization` return
exact solutions: forward and back substitution solve triangular systems with nonzero diagonal, and
`solveRidge K γ b` solves `(K + γ I) x = b` when `K` is symmetric and the Cholesky pivots of
`K + γ I` are positive. These theorems give no floating-point error bound, and the code tests
neither the diagonal nor the pivots at run time.

## Main results

* `mulVec_triSolveFn`: `T x = b` for a lower- or (`upper := true`) upper-triangular matrix with
  nonzero diagonal.
* `mulVec_choleskySolve`: `x = choleskySolve L b` satisfies `L (Lᵀ x) = b`.
* `mulVec_solveRidge`: `x = solveRidge K γ b` satisfies `(K + γ I) x = b`, from
  `isCholesky_of_pos` and `mulVec_choleskySolve`.
* `sum_mul_add_mul_solveRidge_eq_getScalar`: the same equation, entry by entry, for
  `Tensor.solveRidge`.

## Method

Substitution is one left fold over `List.finRange n` that sets one unknown per step, in the order
`triSolveIndex upper`. After `m` steps the unvisited unknowns are `0` and the equations of the `m`
rows already visited hold (`List.foldl_finRange_rel`). Setting the next unknown adds one term to
every row sum: triangularity makes it `0` in the rows already visited, and the division by the
diagonal entry makes the next row's equation hold.
-/

@[expose] public section

-- Before `namespace TorchLean`, where `Matrix` would name `TorchLean.Matrix`.
open Matrix

namespace TorchLean.Factorization

open scoped BigOperators

variable {n : Nat}

/-- `triSolveIndex upper` is its own inverse. -/
private theorem triSolveIndex_triSolveIndex (upper : Bool) (k : Fin n) :
    triSolveIndex upper (triSolveIndex upper k) = k := by
  cases upper <;> simp [triSolveIndex]

/-- Setting coordinate `r` of `x` to `v` changes `∑ k, c k * x k` by `c r * (v - x r)`. -/
private theorem sum_mul_update (c x : Fin n → ℝ) (r : Fin n) (v : ℝ) :
    ∑ k, c k * Function.update x r v k = ∑ k, c k * x k + c r * (v - x r) := by
  have h : ∀ k, c k * Function.update x r v k
      = c k * x k + if k = r then c r * (v - x r) else 0 := by
    intro k
    by_cases hk : k = r
    · subst hk
      rw [Function.update_self, ite_eq_left rfl]
      ring
    · rw [Function.update_of_ne hk, ite_eq_right hk, add_zero]
  simp only [h, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- Over `ℝ`, triangular substitution solves `T x = b` when `T` has a nonzero diagonal and is
lower-triangular (`T i j = 0` for `i < j`) or, with `upper := true`, upper-triangular (`T i j = 0`
for `j < i`): `Matrix.of T *ᵥ triSolveFn T b upper = b`. -/
theorem mulVec_triSolveFn (T : Fin n → Fin n → ℝ) (upper : Bool)
    (hT : ∀ i j, (if upper then j < i else i < j) → T i j = 0)
    (hdiag : ∀ i, T i i ≠ 0) (b : Fin n → ℝ) :
    Matrix.of T *ᵥ Factorization.triSolveFn T b upper = b := by
  -- Unknown `k` is solved at step `r k`; triangularity says that row `i` reads no unknown solved
  -- after its own.
  let r := triSolveIndex (n := n) upper
  have hrr : ∀ k, r (r k) = k := triSolveIndex_triSolveIndex upper
  have hTr : ∀ i k, r i < r k → T i k = 0 := by
    intro i k h
    apply hT
    cases upper <;> simpa [r, triSolveIndex, Fin.rev_lt_rev] using h
  have key := List.foldl_finRange_rel (τ := Unit)
    (fun m acc _ => (∀ k : Fin n, m ≤ (r k).val → acc k = 0) ∧
      ∀ i : Fin n, (r i).val < m → ∑ k, T i k * acc k = b i)
    (f := fun acc j => Function.update acc (r j) ((b (r j) - Factorization.dotFn (T (r j)) acc) /
      T (r j) (r j)))
    (g := fun _ _ => ()) (a := fun _ => 0) (b := ())
    ⟨fun _ _ => rfl, fun i hi => absurd hi (Nat.not_lt_zero _)⟩ ?_
  · funext i
    exact key.2 i (r i).isLt
  · rintro j acc - ⟨hz, heq⟩
    refine ⟨fun k hk => ?_, fun i hi => ?_⟩
    · rw [Function.update_of_ne (fun h => by subst h; rw [hrr] at hk; omega)]
      exact hz k (by omega)
    · rw [sum_mul_update]
      by_cases hij : (r i).val < j.val
      · rw [heq i hij, hTr i (r j) (by rw [hrr]; exact Fin.lt_def.mpr hij), zero_mul, add_zero]
      · obtain rfl : i = r j := by
          rw [← Fin.ext (show (r i).val = j.val by omega), hrr]
        rw [hz _ (by simp only [hrr, le_refl]), sub_zero, dotFn_eq_sum,
          mul_div_cancel₀ _ (hdiag _)]
        ring

/-- Over `ℝ`, `x = choleskySolve L b` solves `L (Lᵀ x) = b` when `L` is lower-triangular
(`L i j = 0` for `i < j`) with nonzero diagonal. -/
theorem mulVec_choleskySolve (L : Fin n → Fin n → ℝ) (hL : ∀ i j, i < j → L i j = 0)
    (hdiag : ∀ i, L i i ≠ 0) (b : Fin n → ℝ) :
    (Matrix.of L * (Matrix.of L)ᵀ) *ᵥ Factorization.choleskySolve L b = b := by
  rw [← Matrix.mulVec_mulVec, show (Matrix.of L)ᵀ = Matrix.of (fun i k => L k i) from rfl]
  unfold Factorization.choleskySolve
  rw [mulVec_triSolveFn (fun i k => L k i) true (fun i j hji => hL j i hji) hdiag,
    mulVec_triSolveFn L false hL hdiag]

/-- Over `ℝ`, `x = solveRidge K γ b` solves `(K + γ I) x = b` when `K` is symmetric and every
Cholesky pivot `choleskyFn (addScaledIdFn K γ) j j` is positive. -/
theorem mulVec_solveRidge (K : Fin n → Fin n → ℝ) (γ : ℝ) (hsymm : ∀ i j, K i j = K j i)
    (hpos : ∀ j : Fin n, 0 < Factorization.choleskyFn (Factorization.addScaledIdFn K γ) j j)
    (b : Fin n → ℝ) :
    (Matrix.of K + γ • 1) *ᵥ Factorization.solveRidge K γ b = b := by
  have hA : Matrix.of K + γ • (1 : Matrix (Fin n) (Fin n) ℝ)
      = Matrix.of (Factorization.addScaledIdFn K γ) := by
    ext i j
    rw [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, Matrix.of_apply, Matrix.of_apply,
      smul_eq_mul, mul_ite, mul_one, mul_zero]
    rfl
  have hsymmA : ∀ i j, Factorization.addScaledIdFn K γ i j =
      Factorization.addScaledIdFn K γ j i := by
    intro i j
    by_cases h : i = j
    · rw [h]
    · simp only [Factorization.addScaledIdFn, hsymm i j, ite_eq_right h, ite_eq_right (Ne.symm h)]
  obtain ⟨hlow, -, hmul⟩ := isCholesky_of_pos _ hsymmA hpos
  rw [hA, hmul]
  exact mulVec_choleskySolve _ hlow (fun j => (hpos j).ne') b

end TorchLean.Factorization

namespace TorchLean.Tensor
open TorchLean.Factorization
open scoped BigOperators
variable {n : Nat}

/-- For a symmetric tensor `K` over `ℝ` whose Cholesky pivots
`choleskyFn (addScaledIdFn (get2 K) γ) j j` are all positive, `x = K.solveRidge γ b` solves
`(K + γ I) x = b`: `Σ_j K[i,j] · x[j] + γ · x[i] = b[i]` for every `i`. -/
theorem sum_mul_add_mul_solveRidge_eq_getScalar (K : Tensor ℝ [n, n]) (γ : ℝ)
    (hsymm : ∀ i j, Tensor.get2 K i j = Tensor.get2 K j i)
    (hpos : ∀ j : Fin n, 0 <
      Factorization.choleskyFn (Factorization.addScaledIdFn (Tensor.get2 K) γ) j j)
    (b : Tensor ℝ [n]) (i : Fin n) :
    ∑ j, Tensor.get2 K i j * (K.solveRidge γ b).getScalar j + γ * (K.solveRidge γ b).getScalar i
      = b.getScalar i := by
  have hx : ∀ k, (K.solveRidge γ b).getScalar k
      = Factorization.solveRidge (Tensor.get2 K) γ (fun k => b.getScalar k) k :=
    fun k => Tensor.getScalar_ofFn _ k
  have h :=
    congrFun (mulVec_solveRidge (Tensor.get2 K) γ hsymm hpos (fun k => b.getScalar k)) i
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec] at h
  simp only [hx]
  exact h

end TorchLean.Tensor

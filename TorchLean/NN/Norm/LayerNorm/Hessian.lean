/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Norm.LayerNorm.Bounds
import FloatLib.Numerics.ErrorBound.Algebra

/-!
# Mixed LayerNorm derivatives

The theorems here differentiate the row differential `normalizedDerivCLM` itself, letting both the
input and the left direction vary. The variation of the left direction is the upstream mixed
derivative, which enters the chain rule as the argument `C` of `normalizedMixed`. Bounds on the
centered input and on the centered directions then enclose the result. They bound the inverse
standard deviation by `1 / sqrt ε`, which needs only positive `ε`. The affine scale `gamma` is a
fixed real, so `|gamma|` multiplies the final radius.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean.RowNorm

open scoped BigOperators
open FloatLib.Numerics.Backward (abs_add_le_add abs_mul_le_mul)

noncomputable section

variable {m n : Nat}

/-- Variance differential written entirely in centered coordinates. -/
def varianceFirst (X A : Vec (Shape.size [m, n])) (i : Fin m) : ℝ :=
  2 * (∑ k, centered X i k * centered A i k) / n

/-- Mixed variance differential, including the upstream mixed direction `C`. -/
def varianceMixed (X A B C : Vec (Shape.size [m, n])) (i : Fin m) : ℝ :=
  2 * (∑ k, (centered A i k * centered B i k + centered X i k * centered C i k)) / n

/-- Inverse-standard-deviation differential in centered coordinates. -/
def invStdFirst (X A : Vec (Shape.size [m, n])) (ε : ℝ) (i : Fin m) : ℝ :=
  -(1 / 2 : ℝ) * invStd X ε i ^ 3 * varianceFirst X A i

/-- Mixed inverse-standard-deviation differential. -/
def inverseMixed (X A B C : Vec (Shape.size [m, n])) (ε : ℝ) (i : Fin m) : ℝ :=
  (3 / 4 : ℝ) * invStd X ε i ^ 5 * varianceFirst X A i * varianceFirst X B i -
    (1 / 2 : ℝ) * invStd X ε i ^ 3 * varianceMixed X A B C i

/-- Mixed second derivative of a normalized entry: the Hessian in the directions `A` and `B` plus
the first differential applied to the upstream mixed direction `C`. -/
def normalizedMixed (X A B C : Vec (Shape.size [m, n])) (ε : ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  centered C i j * invStd X ε i +
    centered A i j * invStdFirst X B ε i +
    centered B i j * invStdFirst X A ε i +
    centered X i j * inverseMixed X A B C ε i

/-- The variance differential, written in centered coordinates. -/
theorem varDerivCLM_apply_centered (X A : Vec (Shape.size [m, n])) (i : Fin m) :
    varDerivCLM X i A = varianceFirst X A i := by
  simp only [varDerivCLM, smul_apply, sum_apply, add_apply, centeredDerivCLM_apply, smul_eq_mul,
    ← two_mul, ← Finset.mul_sum, varianceFirst, centered]
  ring

/-- For positive `ε`, the inverse-standard-deviation differential `invStdDerivCLM` is
`invStdFirst`, its form in centered coordinates. -/
theorem invStdDerivCLM_apply_centered {ε : ℝ} (hε : 0 < ε)
    (X A : Vec (Shape.size [m, n])) (i : Fin m) :
    invStdDerivCLM X ε i A = invStdFirst X A ε i := by
  have hs := (Real.sqrt_pos.mpr (rowVar_add_pos hε X i)).ne'
  simp only [invStdDerivCLM, stdDerivCLM, smul_apply, smul_eq_mul, varDerivCLM_apply_centered,
    invStdFirst, invStd]
  field_simp [hs]

/-- For positive `ε`, the Fréchet differential `normalizedDerivCLM` of a normalized entry is the
product-rule formula in centered coordinates. -/
theorem normalizedDerivCLM_apply_centered {ε : ℝ} (hε : 0 < ε)
    (X A : Vec (Shape.size [m, n])) (i : Fin m) (j : Fin n) :
    normalizedDerivCLM X ε i j A =
      centered A i j * invStd X ε i + centered X i j * invStdFirst X A ε i := by
  simp only [normalizedDerivCLM, add_apply, smul_apply, smul_eq_mul,
      invStdDerivCLM_apply_centered hε,
    centeredDerivCLM_apply, centered]
  ring

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private theorem exists_normalizedDerivCLM_comp_derivative {ε : ℝ} (hε : 0 < ε)
    (X A : E → Vec (Shape.size [m, n])) (p : E)
    (DX DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hX : HasFDerivAt X DX p) (hA : HasFDerivAt A DA p) (i : Fin m) (j : Fin n) :
    ∃ D : E →L[ℝ] ℝ,
      HasFDerivAt (fun q => normalizedDerivCLM (X q) ε i j (A q)) D p ∧
        ∀ v, D v = normalizedMixed (X p) (A p) (DX v) (DA v) ε i j := by
  have hz (k : Fin n) := (hasFDerivAt_centered (X p) i k).comp p hX
  have ha (k : Fin n) := (hasFDerivAt_centered (A p) i k).comp p hA
  have hr := (hasFDerivAt_invStd (X p) i (rowVar_add_pos hε _ i)).comp p hX
  have hq := ((HasFDerivAt.sum (u := Finset.univ)
    (fun k _ => (hz k).mul (ha k))).const_mul 2).mul_const ((n : ℝ)⁻¹)
  simp only [← div_eq_mul_inv] at hq
  have hrl := (((hr.pow 3).mul hq).const_mul (-(1 / 2 : ℝ)))
  have hout := ((ha j).mul hr).add ((hz j).mul hrl)
  have heq :
      (fun q => centered (A q) i j * invStd (X q) ε i +
        centered (X q) i j *
          (-(1 / 2 : ℝ) * (invStd (X q) ε i ^ 3 *
            (2 * (∑ k, centered (X q) i k * centered (A q) i k) / n)))) =
        fun q => normalizedDerivCLM (X q) ε i j (A q) := by
    funext q
    rw [normalizedDerivCLM_apply_centered hε]
    simp only [invStdFirst, varianceFirst]
    ring
  simp only [Function.comp_def, Pi.mul_apply, Finset.sum_apply] at hout
  have hout' := hout.congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun q => (congrFun heq q).symm)
  refine ⟨_, hout', fun v => ?_⟩
  simp only [add_apply, smul_apply, sum_apply, ContinuousLinearMap.comp_apply,
    smul_eq_mul, nsmul_eq_mul, centeredDerivCLM_apply, invStdDerivCLM_apply_centered hε]
  have hsum :
      (∑ k, (centered (X p) i k * centered (DA v) i k +
        centered (A p) i k * centered (DX v) i k)) =
      ∑ k, (centered (A p) i k * centered (DX v) i k +
        centered (X p) i k * centered (DA v) i k) := by
    apply Finset.sum_congr rfl
    intro k _
    ring
  simp only [normalizedMixed, invStdFirst, inverseMixed, varianceFirst, varianceMixed]
  simp only [centered] at hsum ⊢
  rw [hsum]
  ring

/-- Differentiating `q ↦ normalizedDerivCLM (X q) ε i j (A q)`, with both the point and the
direction moving, gives `normalizedMixed` with second direction `DX v` and upstream mixed direction
`DA v`. -/
theorem fderiv_normalizedDerivCLM_comp {ε : ℝ} (hε : 0 < ε)
    (X A : E → Vec (Shape.size [m, n])) (p : E)
    (DX DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hX : HasFDerivAt X DX p) (hA : HasFDerivAt A DA p)
    (i : Fin m) (j : Fin n) (v : E) :
    fderiv ℝ (fun q => normalizedDerivCLM (X q) ε i j (A q)) p v =
      normalizedMixed (X p) (A p) (DX v) (DA v) ε i j := by
  obtain ⟨D, hD, hformula⟩ := exists_normalizedDerivCLM_comp_derivative hε X A p DX DA hX hA i j
  rw [hD.fderiv]
  exact hformula v

/-- The Hessian of a normalized row entry is the mixed formula with zero upstream term. -/
theorem fderiv_fderiv_normalized {ε : ℝ} (hε : 0 < ε)
    (X A B : Vec (Shape.size [m, n])) (i : Fin m) (j : Fin n) :
    fderiv ℝ (fun Y => fderiv ℝ (fun Z => normalized Z ε i j) Y A) X B =
      normalizedMixed X A B 0 ε i j := by
  have hfun : (fun Y => fderiv ℝ (fun Z => normalized Z ε i j) Y A) =
      fun Y => normalizedDerivCLM Y ε i j A := by
    funext Y
    rw [(hasFDerivAt_normalized Y i j (rowVar_add_pos hε Y i)).fderiv]
  rw [hfun]
  exact fderiv_normalizedDerivCLM_comp hε id (fun _ => A) X (ContinuousLinearMap.id ℝ _)
    0 (hasFDerivAt_id X) (hasFDerivAt_const A X) i j B

/-- For a composed row with fixed scale `gamma` and shift `beta`, the mixed derivative of
`gamma * nrm + beta` in the directions `left` and `right` is `gamma` times `normalizedMixed`. -/
theorem fderiv_fderiv_affine_normalized_comp {ε : ℝ} (hε : 0 < ε)
    (X : E → Vec (Shape.size [m, n])) (p left right : E)
    (hX : ∀ q, DifferentiableAt ℝ X q)
    (DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hA : HasFDerivAt (fun q => fderiv ℝ X q left) DA p)
    (i : Fin m) (j : Fin n) (gamma beta : ℝ) :
    fderiv ℝ
        (fun q => fderiv ℝ (fun y => gamma * normalized (X y) ε i j + beta) q left) p right =
      gamma *
        normalizedMixed (X p) (fderiv ℝ X p left) (fderiv ℝ X p right) (DA right) ε i j := by
  obtain ⟨D, hD, hformula⟩ :=
    exists_normalizedDerivCLM_comp_derivative hε X (fun q => fderiv ℝ X q left) p
      (fderiv ℝ X p) DA (hX p).hasFDerivAt hA i j
  have hfun :
      (fun q => fderiv ℝ (fun y => gamma * normalized (X y) ε i j + beta) q left) =
        fun q => gamma * normalizedDerivCLM (X q) ε i j (fderiv ℝ X q left) := by
    funext q
    have hcomp : HasFDerivAt (fun y => gamma * normalized (X y) ε i j + beta)
        (gamma • (normalizedDerivCLM (X q) ε i j).comp (fderiv ℝ X q)) q :=
      (((hasFDerivAt_normalized (X q) i j (rowVar_add_pos hε _ i)).comp q
        (hX q).hasFDerivAt).const_mul gamma).add_const beta
    exact congrArg (fun D : E →L[ℝ] ℝ => D left) hcomp.fderiv
  rw [hfun, (hD.const_mul gamma).fderiv]
  change gamma * D right = _
  rw [hformula]

/-- Mixed chain rule for a composed row with left direction `u` and right direction `v`: the case
`gamma = 1`, `beta = 0` of `fderiv_fderiv_affine_normalized_comp`. -/
theorem fderiv_fderiv_normalized_comp {ε : ℝ} (hε : 0 < ε)
    (X : E → Vec (Shape.size [m, n])) (p u v : E)
    (hX : ∀ q, DifferentiableAt ℝ X q)
    (DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hA : HasFDerivAt (fun q => fderiv ℝ X q u) DA p) (i : Fin m) (j : Fin n) :
    fderiv ℝ (fun q => fderiv ℝ (fun y => normalized (X y) ε i j) q u) p v =
      normalizedMixed (X p) (fderiv ℝ X p u) (fderiv ℝ X p v) (DA v) ε i j := by
  simpa only [one_mul, add_zero] using fderiv_fderiv_affine_normalized_comp hε X p
      u v hX DA hA i j 1 0

/-- Bound on `qL = 2 mean(z*a)`, the variance differential `varianceFirst`, from the centered
magnitudes `u` of the input and `a` of the direction. -/
def varianceFirstRadius (u a : Fin n → ℝ) : ℝ :=
  2 * (∑ k, u k * a k) / n

/-- Bound on `qLR = 2 mean(a*b + z*c)`, the mixed variance differential `varianceMixed`, from
centered magnitudes. -/
def varianceMixedRadius (u a b c : Fin n → ℝ) : ℝ :=
  2 * (∑ k, (a k * b k + u k * c k)) / n

/-- Radius for the inverse-standard-deviation differential, with `1 / sqrt ε` in place of the
inverse standard deviation. -/
def invStdFirstRadius (ε : ℝ) (u a : Fin n → ℝ) : ℝ :=
  (1 / 2 : ℝ) * (Real.sqrt ε)⁻¹ ^ 3 * varianceFirstRadius u a

/-- Radius for the mixed inverse-standard-deviation differential. -/
def inverseMixedRadius (ε : ℝ) (u a b c : Fin n → ℝ) : ℝ :=
  (3 / 4 : ℝ) * (Real.sqrt ε)⁻¹ ^ 5 *
      varianceFirstRadius u a * varianceFirstRadius u b +
    (1 / 2 : ℝ) * (Real.sqrt ε)⁻¹ ^ 3 * varianceMixedRadius u a b c

/-- Radius for the first differential of a normalized entry, from bounds on the centered input
and direction. -/
def normalizedFirstRadius (ε : ℝ) (u a : Fin n → ℝ) (j : Fin n) : ℝ :=
  a j * (Real.sqrt ε)⁻¹ + u j * invStdFirstRadius ε u a

/-- Mixed row radius for centered input, two first directions, and one mixed direction. -/
def centeredMixedRadius (ε : ℝ) (u a b c : Fin n → ℝ) (j : Fin n) : ℝ :=
  c j * (Real.sqrt ε)⁻¹ + a j * invStdFirstRadius ε u b +
    b j * invStdFirstRadius ε u a + u j * inverseMixedRadius ε u a b c

/-- Centered bounds on the input and one direction enclose the variance differential. -/
theorem abs_varianceFirst_le (X A : Vec (Shape.size [m, n])) (i : Fin m)
    (u a : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) :
    |varianceFirst X A i| ≤ varianceFirstRadius u a := by
  have h := abs_sum_div_le _ _ (fun k => abs_mul_le_mul (hu k) (ha k))
  simpa only [varianceFirst, varianceFirstRadius, mul_div_assoc, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < 2)] using
    mul_le_mul_of_nonneg_left h (by norm_num : (0 : ℝ) ≤ 2)

/-- Centered bounds enclose the mixed variance differential. -/
theorem abs_varianceMixed_le (X A B C : Vec (Shape.size [m, n])) (i : Fin m)
    (u a b c : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) (hb : ∀ k, |centered B i k| ≤ b k)
    (hc : ∀ k, |centered C i k| ≤ c k) :
    |varianceMixed X A B C i| ≤ varianceMixedRadius u a b c := by
  have h := abs_sum_div_le _ _ fun k =>
    abs_add_le_add (abs_mul_le_mul (ha k) (hb k)) (abs_mul_le_mul (hu k) (hc k))
  simpa only [varianceMixed, varianceMixedRadius, mul_div_assoc, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < 2)] using
    mul_le_mul_of_nonneg_left h (by norm_num : (0 : ℝ) ≤ 2)

/-- Centered bounds enclose the inverse-standard-deviation differential, using only `ε` for the
standard deviation. -/
theorem abs_invStdFirst_le {ε : ℝ} (hε : 0 < ε)
    (X A : Vec (Shape.size [m, n])) (i : Fin m)
    (u a : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) :
    |invStdFirst X A ε i| ≤ invStdFirstRadius ε u a := by
  have hr : |invStd X ε i ^ 3| ≤ (Real.sqrt ε)⁻¹ ^ 3 := by
    rw [abs_pow, abs_of_nonneg (invStd_nonneg X ε i)]
    exact pow_le_pow_left₀ (invStd_nonneg X ε i) (invStd_le_inv_sqrt hε X i) 3
  exact abs_mul_le_mul
    (abs_mul_le_mul (by norm_num : |-(1 / 2 : ℝ)| ≤ (1 / 2 : ℝ)) hr)
    (abs_varianceFirst_le X A i u a hu ha)

/-- Centered bounds enclose the mixed inverse-standard-deviation differential. -/
theorem abs_inverseMixed_le {ε : ℝ} (hε : 0 < ε)
    (X A B C : Vec (Shape.size [m, n])) (i : Fin m)
    (u a b c : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) (hb : ∀ k, |centered B i k| ≤ b k)
    (hc : ∀ k, |centered C i k| ≤ c k) :
    |inverseMixed X A B C ε i| ≤ inverseMixedRadius ε u a b c := by
  have hr (power : Nat) : |invStd X ε i ^ power| ≤ (Real.sqrt ε)⁻¹ ^ power := by
    rw [abs_pow, abs_of_nonneg (invStd_nonneg X ε i)]
    exact pow_le_pow_left₀ (invStd_nonneg X ε i) (invStd_le_inv_sqrt hε X i) power
  have hfirst := abs_mul_le_mul
    (abs_mul_le_mul
      (abs_mul_le_mul (by norm_num : |(3 / 4 : ℝ)| ≤ (3 / 4 : ℝ)) (hr 5))
      (abs_varianceFirst_le X A i u a hu ha))
    (abs_varianceFirst_le X B i u b hu hb)
  have hsecond := abs_mul_le_mul
    (abs_mul_le_mul (by norm_num : |(1 / 2 : ℝ)| ≤ (1 / 2 : ℝ)) (hr 3))
    (abs_varianceMixed_le X A B C i u a b c hu ha hb hc)
  rw [inverseMixed, inverseMixedRadius]
  exact (abs_sub _ _).trans (add_le_add hfirst hsecond)

/-- For positive `ε`, bounds on the centered input and the centered direction bound the first
differential `normalizedDerivCLM` by `normalizedFirstRadius`. -/
theorem abs_normalizedDerivCLM_le_centered {ε : ℝ} (hε : 0 < ε)
    (X A : Vec (Shape.size [m, n])) (i : Fin m) (j : Fin n)
    (u a : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) :
    |normalizedDerivCLM X ε i j A| ≤ normalizedFirstRadius ε u a j := by
  rw [normalizedDerivCLM_apply_centered hε]
  exact abs_add_le_add
    (abs_mul_le_mul (ha j) (by
      rw [abs_of_nonneg (invStd_nonneg X ε i)]
      exact invStd_le_inv_sqrt hε X i))
    (abs_mul_le_mul (hu j) (abs_invStdFirst_le hε X A i u a hu ha))

/-- Centered magnitudes enclose all four terms of the analytic mixed chain formula. -/
theorem abs_normalizedMixed_le {ε : ℝ} (hε : 0 < ε)
    (X A B C : Vec (Shape.size [m, n])) (i : Fin m) (j : Fin n)
    (u a b c : Fin n → ℝ) (hu : ∀ k, |centered X i k| ≤ u k)
    (ha : ∀ k, |centered A i k| ≤ a k) (hb : ∀ k, |centered B i k| ≤ b k)
    (hc : ∀ k, |centered C i k| ≤ c k) :
    |normalizedMixed X A B C ε i j| ≤ centeredMixedRadius ε u a b c j := by
  exact abs_add_le_add
    (abs_add_le_add
      (abs_add_le_add
        (abs_mul_le_mul (hc j) (by
          rw [abs_of_nonneg (invStd_nonneg X ε i)]
          exact invStd_le_inv_sqrt hε X i))
        (abs_mul_le_mul (ha j) (abs_invStdFirst_le hε X B i u b hu hb)))
      (abs_mul_le_mul (hb j) (abs_invStdFirst_le hε X A i u a hu ha)))
    (abs_mul_le_mul (hu j) (abs_inverseMixed_le hε X A B C i u a b c hu ha hb hc))

/-- The mixed derivative of `gamma * nrm + beta` on a composed row lies in `[-r, r]` for
`r = |gamma| * centeredMixedRadius ε u a b c j`. -/
theorem fderiv_fderiv_affine_normalized_comp_mem_Icc {ε : ℝ} (hε : 0 < ε)
    (X : E → Vec (Shape.size [m, n])) (p left right : E)
    (hX : ∀ q, DifferentiableAt ℝ X q)
    (DA : E →L[ℝ] Vec (Shape.size [m, n]))
    (hA : HasFDerivAt (fun q => fderiv ℝ X q left) DA p)
    (i : Fin m) (j : Fin n) (gamma beta : ℝ) (u a b c : Fin n → ℝ)
    (hu : ∀ k, |centered (X p) i k| ≤ u k)
    (ha : ∀ k, |centered (fderiv ℝ X p left) i k| ≤ a k)
    (hb : ∀ k, |centered (fderiv ℝ X p right) i k| ≤ b k)
    (hc : ∀ k, |centered (DA right) i k| ≤ c k) :
    fderiv ℝ
        (fun q => fderiv ℝ (fun y => gamma * normalized (X y) ε i j + beta) q left) p right ∈
      Set.Icc (-(|gamma| * centeredMixedRadius ε u a b c j))
        (|gamma| * centeredMixedRadius ε u a b c j) := by
  rw [fderiv_fderiv_affine_normalized_comp hε X p left right hX DA hA]
  exact abs_le.mp (abs_mul_le_mul (le_refl |gamma|)
    (abs_normalizedMixed_le hε _ _ _ _ i j u a b c hu ha hb hc))

end

end TorchLean.RowNorm

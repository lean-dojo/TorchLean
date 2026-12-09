/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.Elementwise
public import TorchLean.NN.Softmax

/-!
# Softmax

Fréchet-derivative facts for axis softmax on Euclidean vectors. These statements over
$\mathbb R$ justify the attention-style row softmax nodes (`Vec n → Vec n`) in the tape and DAG
autograd proofs.

`Vec.softmax` and `Vec.softmaxJVP` are the tensor operations in Euclidean coordinates: the
max-shifted `Tensor.softmax` and its pullback `Tensor.softmaxBackward` (which the tangent rule of
`Op.softmax` also runs, the Jacobian being symmetric) along the one axis of a vector, transported by
`Tensor.vectorToVec`. `Vec.softmax_apply` and `Vec.softmaxJVP_apply` give their entries,
`exp xᵢ / sumExp x` and `yᵢ * (dxᵢ - ⟪y, dx⟫)` at `y = softmax x`.

The derivative is proved once, for softmax under a fixed Boolean mask
(`HardMask.weights`: the exponentials of the allowed scores over their sum, the zero row
when every key is blocked). Its Jacobian `diag(w) - w wᵀ` (`HardMask.weightsDerivCLM`) is
self-adjoint (`inner_weightsDerivCLM`). Unmasked softmax is the case where every key is allowed
(`Vec.softmax_eq_weights`), so `Vec.softmaxDerivCLM`, `Vec.hasFDerivAt_softmax` and
`Vec.inner_softmaxJVP_comm` are instances of the masked statements.

## References
- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey* (JMLR 2018).
- The Matrix Cookbook (softmax Jacobian identities / vector calculus conventions).
- PyTorch docs, followed for naming and behavior (no theorem depends on them):
  https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html
-/

@[expose] public section


namespace TorchLean

open scoped BigOperators

noncomputable section

/--
`sumExp x = ∑ᵢ exp(xᵢ)`, the normalizing denominator of softmax.
-/
def Vec.sumExp {n : Nat} (x : Vec n) : ℝ :=
  ∑ i : Fin n, Real.exp (x i)

/-- `sumExp x` is strictly positive when the index type is nonempty. -/
theorem Vec.sumExp_pos {n : Nat} (x : Vec (Nat.succ n)) : 0 < sumExp (n := Nat.succ n) x := by
  simpa [sumExp] using Finset.sum_pos (fun i _ => Real.exp_pos (x i)) Finset.univ_nonempty

/-- `sumExp x ≠ 0` for `n = succ _`, a corollary of `Vec.sumExp_pos`. -/
theorem Vec.sumExp_ne_zero {n : Nat} (x : Vec (Nat.succ n)) : sumExp (n := Nat.succ n) x ≠ 0 :=
  ne_of_gt (sumExp_pos (n := n) x)

/-- The coordinate exponential `x ↦ exp (x j)` has derivative `dx ↦ exp (x j) * dx j`. -/
theorem Vec.hasFDerivAt_exp_apply {n : Nat} (x : Vec n) (j : Fin n) :
    HasFDerivAt (fun x : Vec n => Real.exp (x j))
      (Real.exp (x j) • EuclideanSpace.proj (𝕜 := ℝ) j) x := by
  simpa only [EuclideanSpace.coe_proj] using
    ((EuclideanSpace.proj (𝕜 := ℝ) j).hasFDerivAt (x := x)).exp

/-- `sumExp` has derivative `dx ↦ ∑ j, exp (x j) * dx j`. -/
theorem Vec.hasFDerivAt_sumExp {n : Nat} (x : Vec n) :
    HasFDerivAt (sumExp (n := n))
      (∑ j : Fin n, Real.exp (x j) • EuclideanSpace.proj (𝕜 := ℝ) j) x := by
  change HasFDerivAt (fun y : Vec n => ∑ j : Fin n, Real.exp (y j))
    (∑ j : Fin n, Real.exp (x j) • EuclideanSpace.proj (𝕜 := ℝ) j) x
  exact HasFDerivAt.fun_sum (u := (Finset.univ : Finset (Fin n)))
    (fun j _ => hasFDerivAt_exp_apply x j)

/-- Softmax on Euclidean vectors: `Tensor.softmax` along the axis of the vector `x`. Its entries
are `exp xᵢ / sumExp x` (`Vec.softmax_apply`). -/
def Vec.softmax {n : Nat} (x : Vec n) : Vec n :=
  Tensor.vectorToVec (Tensor.softmax (Tensor.vectorOfVec x) ⟨0, Nat.one_pos⟩)

/-- Entry `i` of `Vec.softmax x` is `exp xᵢ / sumExp x`: the max shift of the kernel cancels over
`ℝ` (`Softmax.getScalar_vec_eq_exp_div`). -/
theorem Vec.softmax_apply {n : Nat} (x : Vec n) (i : Fin n) :
    softmax x i = Real.exp (x i) / sumExp x := by
  simp only [softmax, Tensor.vectorToVec_ofLp, Tensor.softmax_zero_vec,
    Softmax.getScalar_vec_eq_exp_div, Tensor.getScalar_vectorOfVec, sumExp]

/-! ### Softmax under a fixed Boolean mask -/

namespace Softmax.HardMask

open Vec (inner_eq_sum_mul)

/-- Numerator of coordinate `i`: `exp (x i)` for an allowed key and `0` for a blocked one. -/
def numerator {n : Nat} (mask : Tensor Bool [n]) (x : Vec n) (i : Fin n) : ℝ :=
  if mask.getScalar i then Real.exp (x i) else 0

/-- Sum of all numerators, positive if and only if the mask allows at least one key. -/
def denominator {n : Nat} (mask : Tensor Bool [n]) (x : Vec n) : ℝ :=
  ∑ i, numerator mask x i

/-- Real masked-softmax weights `numerator / denominator`. A fully blocked row computes `0 / 0`,
which is `0` in Lean, so it gives the zero row. -/
def weights {n : Nat} (mask : Tensor Bool [n]) (x : Vec n) : Vec n :=
  WithLp.toLp 2 fun i => numerator mask x i / denominator mask x

/-- Row Jacobian `diag(w) - w wᵀ` with `w = weights mask x`, zero on a fully blocked row. -/
def weightsDerivCLM {n : Nat} (mask : Tensor Bool [n]) (x : Vec n) :
    Vec n →L[ℝ] Vec n :=
  (EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap.comp
    (ContinuousLinearMap.pi fun i =>
      weights mask x i • (EuclideanSpace.proj (𝕜 := ℝ) i - innerSL ℝ (weights mask x)))

/-- Coordinate `i` of the derivative is `wᵢ * (dxᵢ - ∑ⱼ wⱼ * dxⱼ)`, the weighted centering that
the spec JVP and VJP perform. -/
@[simp] theorem weightsDerivCLM_apply {n : Nat} (mask : Tensor Bool [n]) (x dx : Vec n)
    (i : Fin n) :
    weightsDerivCLM mask x dx i =
      weights mask x i * (dx i - ∑ j, weights mask x j * dx j) := by
  simp [weightsDerivCLM, smul_eq_mul, inner_eq_sum_mul]

/-- If the mask allows at least one key, the denominator is strictly positive. -/
theorem denominator_pos {n : Nat} (mask : Tensor Bool [n]) (x : Vec n)
    (h : ∃ i, mask.getScalar i = true) : 0 < denominator mask x := by
  obtain ⟨i, hi⟩ := h
  apply Finset.sum_pos'
  · intro j _
    cases hj : mask.getScalar j <;> simp [numerator, hj, (Real.exp_pos _).le]
  · exact ⟨i, Finset.mem_univ i, by simpa [numerator, hi] using Real.exp_pos (x i)⟩

/-- If the mask allows at least one key, the weights sum to one. -/
theorem sum_weights {n : Nat} (mask : Tensor Bool [n]) (x : Vec n)
    (h : ∃ i, mask.getScalar i = true) : (∑ i, weights mask x i) = 1 := by
  change (∑ i, numerator mask x i / denominator mask x) = 1
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (denominator_pos mask x h))

/-- If the mask blocks every key, the weights are the zero row. -/
theorem weights_eq_zero {n : Nat} (mask : Tensor Bool [n]) (x : Vec n)
    (h : ¬∃ i, mask.getScalar i = true) : weights mask x = 0 := by
  have hall (i : Fin n) : mask.getScalar i = false := by
    cases hi : mask.getScalar i
    · rfl
    · exact (h ⟨i, hi⟩).elim
  ext i
  simp [weights, numerator, hall]

/-- Numerator `i` has derivative `numerator mask x i • EuclideanSpace.proj i` because the mask is
fixed. -/
private theorem hasFDerivAt_numerator {n : Nat} (mask : Tensor Bool [n]) (x : Vec n)
    (i : Fin n) :
    HasFDerivAt (fun y => numerator mask y i)
      (numerator mask x i • EuclideanSpace.proj (𝕜 := ℝ) i) x := by
  cases hi : mask.getScalar i
  · simpa [numerator, hi] using (hasFDerivAt_const (𝕜 := ℝ) (0 : ℝ) x)
  · simpa [numerator, hi] using Vec.hasFDerivAt_exp_apply x i

/-- For a fixed Boolean mask, `weights mask` has Fréchet derivative `weightsDerivCLM mask x` at
every score vector `x`.

A fully blocked row is the constant zero function and is handled before the quotient rule, so the
proof never divides by a zero denominator or differentiates at a masked `-∞`. -/
theorem hasFDerivAt_weights {n : Nat} (mask : Tensor Bool [n]) (x : Vec n) :
    HasFDerivAt (weights mask) (weightsDerivCLM mask x) x := by
  classical
  by_cases hallowed : ∃ i, mask.getScalar i = true
  · have hdenom : denominator mask x ≠ 0 := ne_of_gt (denominator_pos mask x hallowed)
    let sumDerivative : Vec n →L[ℝ] ℝ :=
      ∑ j, numerator mask x j • EuclideanSpace.proj (𝕜 := ℝ) j
    have hsum : HasFDerivAt (denominator mask) sumDerivative x := by
      change HasFDerivAt (fun y : Vec n => ∑ j, numerator mask y j)
        (∑ j, numerator mask x j • EuclideanSpace.proj (𝕜 := ℝ) j) x
      exact HasFDerivAt.fun_sum (u := (Finset.univ : Finset (Fin n)))
        (fun j _ => hasFDerivAt_numerator mask x j)
    have hinv := (hasFDerivAt_inv (𝕜 := ℝ) hdenom).comp x hsum
    have hcoord (i : Fin n) :
        HasFDerivAt (fun y => weights mask y i)
          (weights mask x i • (EuclideanSpace.proj (𝕜 := ℝ) i - innerSL ℝ (weights mask x)))
          x := by
      have hmul := (hasFDerivAt_numerator mask x i).mul hinv
      have hmap :
          numerator mask x i •
              ((ContinuousLinearMap.smulRight (1 : ℝ →L[ℝ] ℝ)
                (-(denominator mask x ^ 2)⁻¹)).comp sumDerivative) +
            (denominator mask x)⁻¹ • (numerator mask x i • EuclideanSpace.proj (𝕜 := ℝ) i) =
          weights mask x i • (EuclideanSpace.proj (𝕜 := ℝ) i - innerSL ℝ (weights mask x)) := by
        ext dx
        simp only [IsAddApply.add_apply, IsSMulApply.smul_apply,
          ContinuousLinearMap.comp_apply, ContinuousLinearMap.smulRight_apply,
          one_apply_eq_self, IsSubApply.sub_apply, EuclideanSpace.coe_proj, innerSL_apply_apply,
          inner_eq_sum_mul, smul_eq_mul, weights, PiLp.toLp_apply, sumDerivative,
          sum_apply, div_mul_eq_mul_div]
        rw [← Finset.sum_div]
        field_simp [hdenom]; ring
      have hfun :
          (fun y => weights mask y i) =
            (fun y => numerator mask y i) * ((fun y => y⁻¹) ∘ denominator mask) := by
        funext y
        simp only [weights, PiLp.toLp_apply, div_eq_mul_inv,
          Pi.mul_apply, Function.comp_apply]
      exact (hmul.congr_of_eventuallyEq hfun.eventuallyEq).congr_fderiv hmap
    have hpi := (hasFDerivAt_pi (𝕜 := ℝ)
      (φ := fun i y => weights mask y i)
      (φ' := fun i =>
        weights mask x i • (EuclideanSpace.proj (𝕜 := ℝ) i - innerSL ℝ (weights mask x)))
      (x := x)).2 hcoord
    have hfun :
        weights mask = (EuclideanSpace.equiv (Fin n) ℝ).symm ∘ (fun y i => weights mask y i) := by
      funext y
      ext i
      rfl
    have hcomp :=
      (EuclideanSpace.equiv (Fin n) ℝ).symm.toContinuousLinearMap.hasFDerivAt.comp x hpi
    exact hcomp.congr_of_eventuallyEq hfun.eventuallyEq
  · have hw : weights mask = fun _ => (0 : Vec n) :=
      funext fun y => weights_eq_zero mask y hallowed
    have hd : weightsDerivCLM mask x = 0 := by
      ext dx i
      simp [weightsDerivCLM_apply, hw]
    rw [hw, hd]
    exact hasFDerivAt_const (0 : Vec n) x

/-- The row derivative is self-adjoint, including rows whose weights are all zero. -/
theorem inner_weightsDerivCLM {n : Nat} (mask : Tensor Bool [n]) (x dx gradient : Vec n) :
    inner ℝ (weightsDerivCLM mask x dx) gradient =
      inner ℝ dx (weightsDerivCLM mask x gradient) := by
  rw [inner_eq_sum_mul, inner_eq_sum_mul]
  simp_rw [weightsDerivCLM_apply]
  let w := weights mask x
  -- Both sides expand to `∑ wᵢ dxᵢ gᵢ - (∑ wⱼ dxⱼ) (∑ wᵢ gᵢ)`.
  have hleft :
      (∑ i, w i * (dx i - ∑ j, w j * dx j) * gradient i) =
        (∑ i, w i * dx i * gradient i) -
          (∑ j, w j * dx j) * ∑ i, w i * gradient i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hright :
      (∑ i, dx i * (w i * (gradient i - ∑ j, w j * gradient j))) =
        (∑ i, w i * dx i * gradient i) -
          (∑ j, w j * gradient j) * ∑ i, w i * dx i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hleft, hright]
  ring

end Softmax.HardMask

/-! ### Unmasked softmax, the case where every key is allowed -/

/-- Softmax is the masked softmax whose mask allows every key. -/
theorem Vec.softmax_eq_weights {n : Nat} (x : Vec n) :
    softmax x = Softmax.HardMask.weights (Tensor.full [n] true) x := by
  ext i
  simp [softmax_apply, Softmax.HardMask.weights, Softmax.HardMask.denominator,
    Softmax.HardMask.numerator, sumExp]

/-- The entries of the softmax of a nonempty vector sum to one. -/
theorem Vec.sum_softmax {n : Nat} (x : Vec (Nat.succ n)) :
    (∑ i, softmax x i) = 1 := by
  rw [softmax_eq_weights]
  exact Softmax.HardMask.sum_weights _ x ⟨0, by simp⟩

/-- The Fréchet derivative of `softmax` at `x`: the Jacobian `diag(y) - y yᵀ` at `y = softmax x`,
the masked Jacobian whose mask allows every key. -/
def Vec.softmaxDerivCLM {n : Nat} (x : Vec n) : Vec n →L[ℝ] Vec n :=
  Softmax.HardMask.weightsDerivCLM (Tensor.full [n] true) x

/-- Coordinate `i` of the softmax derivative along `dx` is `yᵢ * (dxᵢ - ⟪y, dx⟫)` at
`y = softmax x`. -/
theorem Vec.softmaxDerivCLM_apply {n : Nat} (x dx : Vec n) (i : Fin n) :
    softmaxDerivCLM x dx i = softmax x i * (dx i - inner ℝ (softmax x) dx) := by
  simp only [softmaxDerivCLM, Softmax.HardMask.weightsDerivCLM_apply, ← softmax_eq_weights,
    inner_eq_sum_mul]

/-- The softmax tangent at `x` along `dx`: `Tensor.softmaxBackward` along the axis of the vector,
which centers `dx` at a maximal logit before the product. Its entries are the closed form
`Vec.softmaxJVP_apply`. -/
def Vec.softmaxJVP {n : Nat} (x dx : Vec n) : Vec n :=
  Tensor.vectorToVec
    (Tensor.softmaxBackward (Tensor.vectorOfVec x) (Tensor.vectorOfVec dx) ⟨0, Nat.one_pos⟩)

/-- If `y = softmax x` and `s = ⟪y, dx⟫`, then `(softmaxJVP x dx)ᵢ = yᵢ * (dxᵢ - s)`. -/
theorem Vec.softmaxJVP_apply {n : Nat} (x dx : Vec n) (i : Fin n) :
    softmaxJVP x dx i = softmax x i * (dx i - inner ℝ (softmax x) dx) := by
  cases n with
  | zero => exact i.elim0
  | succ n =>
      have hy (j : Fin (Nat.succ n)) :
          Tensor.getScalar (Softmax.vec (Tensor.vectorOfVec x)) j = softmax x j := by
        simp only [softmax, Tensor.vectorToVec_ofLp, Tensor.softmax_zero_vec]
      simp only [softmaxJVP, Tensor.vectorToVec_ofLp, Tensor.softmaxBackward_zero_vec,
        Softmax.getScalar_innermostBackward, hy, Tensor.getScalar_vectorOfVec, inner_eq_sum_mul]

/-- The closed-form JVP `softmaxJVP` agrees with the CLM derivative `softmaxDerivCLM`. -/
theorem Vec.softmaxJVP_eq_deriv {n : Nat} (x dx : Vec n) :
    softmaxJVP (n := n) x dx = (softmaxDerivCLM (n := n) x) dx := by
  ext i
  rw [softmaxJVP_apply, softmaxDerivCLM_apply]

/--
The softmax Jacobian, applied through `softmaxJVP`, is self-adjoint for the Euclidean inner
product, so the VJP can reuse the JVP formula.
-/
theorem Vec.inner_softmaxJVP_comm {n : Nat} (x dx δ : Vec n) :
    inner ℝ (softmaxJVP (n := n) x dx) δ = inner ℝ dx (softmaxJVP (n := n) x δ) := by
  rw [softmaxJVP_eq_deriv, softmaxJVP_eq_deriv]
  exact Softmax.HardMask.inner_weightsDerivCLM _ x dx δ

/-- Softmax is Fréchet-differentiable everywhere, with derivative `softmaxDerivCLM`. -/
theorem Vec.hasFDerivAt_softmax {n : Nat} (x : Vec n) :
    HasFDerivAt (softmax (n := n)) (softmaxDerivCLM (n := n) x) x := by
  rw [show softmax (n := n) = Softmax.HardMask.weights (Tensor.full [n] true) from
    funext softmax_eq_weights]
  exact Softmax.HardMask.hasFDerivAt_weights _ x

end
end TorchLean

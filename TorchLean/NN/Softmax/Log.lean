/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax.FDeriv

/-!
# LogSoftmax

Fréchet derivatives of log-softmax on Euclidean vectors. These statements over $\mathbb R$ justify
the `logSoftmax` nodes (`Vec n → Vec n`) in the tape and DAG autograd proofs: the JVP is the
derivative, and the VJP is its adjoint.

`Vec.logSoftmax`, `Vec.logSoftmaxJVP` and `Vec.logSoftmaxBackward` are the tensor operations
`Tensor.logSoftmax`, `Tensor.logSoftmaxJVP` and `Tensor.logSoftmaxBackward` (the last two at the
output `y`, as the rule of `Op.logSoftmax` runs them) along the one axis of a vector, in Euclidean
coordinates. `Vec.logSoftmax_apply`, `Vec.logSoftmaxJVP_apply` and `Vec.logSoftmaxBackward_apply`
give their entries in closed form.

## References
- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey* (JMLR 2018).
- PyTorch docs, followed for naming and behavior (no theorem depends on them):
  https://pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html
-/

@[expose] public section


namespace TorchLean

open scoped BigOperators

noncomputable section

open FloatLib.Numerics (MathFunctions)

/-- Log-softmax on Euclidean vectors: `Tensor.logSoftmax` along the axis of the vector `x`. Its
entries are `xᵢ - log (sumExp x)` (`Vec.logSoftmax_apply`). -/
def Vec.logSoftmax {n : Nat} (x : Vec n) : Vec n :=
  Tensor.vectorToVec (Tensor.logSoftmax (Tensor.vectorOfVec x) ⟨0, Nat.one_pos⟩)

/-- Entry `i` of `Vec.logSoftmax x` is `xᵢ - log (sumExp x)`. -/
theorem Vec.logSoftmax_apply {n : Nat} (x : Vec n) (i : Fin n) :
    logSoftmax x i = x i - Real.log (sumExp x) := by
  cases n with
  | zero => exact i.elim0
  | succ n =>
      simp only [logSoftmax, Tensor.vectorToVec_ofLp, Tensor.logSoftmax_zero_vec,
        LogSoftmax.getScalar_vec_eq_sub_log, Tensor.getScalar_vectorOfVec, sumExp]

/-- Exponentiating the spec log-softmax output recovers the softmax coordinates. -/
theorem LogSoftmax.getScalar_exp_vec {n : Nat} (x : Tensor ℝ [Nat.succ n])
    (i : Fin (Nat.succ n)) :
    Tensor.getScalar (Tensor.exp (vec x)) i =
      Vec.softmax (n := Nat.succ n) (Tensor.vectorToVec x) i := by
  have hsumPos : 0 < ∑ j, Real.exp (Tensor.getScalar x j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  rw [Tensor.exp, Tensor.getScalar_map, LogSoftmax.getScalar_vec_eq_sub_log,
    MathFunctions.exp_real, Real.exp_sub, Real.exp_log hsumPos]
  simp [Vec.softmax_apply, Vec.sumExp]

/--
Coordinate `i` of the log-softmax derivative at `x` (for `n = succ _`): the linear functional
`dx ↦ dxᵢ - ⟪y, dx⟫`, where `y = softmax x`.
-/
def Vec.logSoftmaxDerivCoord {n : Nat} (x : Vec (Nat.succ n)) (i : Fin (Nat.succ n)) :
    Vec (Nat.succ n) →L[ℝ] ℝ :=
  let y := softmax (n := Nat.succ n) x
  EuclideanSpace.proj (𝕜 := ℝ) i - innerSL ℝ y

/-- Fréchet derivative of `logSoftmax` at `x` as a continuous linear map: the coordinates
`Vec.logSoftmaxDerivCoord x i` for `n = succ _`, and the identity when `n = 0`. -/
def Vec.logSoftmaxDerivCLM : {n : Nat} → Vec n → Vec n →L[ℝ] Vec n
  | 0, _x => (1 : (Vec 0) →L[ℝ] (Vec 0))
  | Nat.succ n, x =>
      (EuclideanSpace.equiv (Fin (Nat.succ n)) ℝ).symm.toContinuousLinearMap.comp <|
        ContinuousLinearMap.pi (fun i : Fin (Nat.succ n) => logSoftmaxDerivCoord (n := n) x i)

/-- The log-softmax tangent at `x` along `dx`: `Tensor.logSoftmaxJVP` at the output
`logSoftmax x` along the axis of the vector. Its entries are `Vec.logSoftmaxJVP_apply`. -/
def Vec.logSoftmaxJVP {n : Nat} (x dx : Vec n) : Vec n :=
  Tensor.vectorToVec (Tensor.logSoftmaxJVP
    (Tensor.logSoftmax (Tensor.vectorOfVec x) ⟨0, Nat.one_pos⟩) (Tensor.vectorOfVec dx)
    ⟨0, Nat.one_pos⟩)

/-- If `y = softmax x` and `s = ⟪y, dx⟫`, then `(logSoftmaxJVP x dx)ᵢ = dxᵢ - s`. -/
theorem Vec.logSoftmaxJVP_apply {n : Nat} (x dx : Vec n) (i : Fin n) :
    logSoftmaxJVP x dx i = dx i - inner ℝ (softmax x) dx := by
  cases n with
  | zero => exact i.elim0
  | succ n =>
      change (Tensor.vectorToVec (LogSoftmax.innermostJVP
        (LogSoftmax.vec (Tensor.vectorOfVec x)) (Tensor.vectorOfVec dx))).ofLp i = _
      rw [LogSoftmax.innermostJVP_eq]
      simp only [Tensor.vectorToVec_ofLp, Tensor.sub_def, Tensor.getScalar_zipWith,
        Tensor.getScalar_full]
      simp only [Tensor.dot, Tensor.sum_vector, Tensor.getScalar_mul,
        LogSoftmax.getScalar_exp_vec]
      simp [inner_eq_sum_mul]

/-- The log-softmax pullback at `x` of `δ`: `Tensor.logSoftmaxBackward` at the output
`logSoftmax x` along the axis of the vector. Its entries are `Vec.logSoftmaxBackward_apply`. -/
def Vec.logSoftmaxBackward {n : Nat} (x δ : Vec n) : Vec n :=
  Tensor.vectorToVec (Tensor.logSoftmaxBackward
    (Tensor.logSoftmax (Tensor.vectorOfVec x) ⟨0, Nat.one_pos⟩) (Tensor.vectorOfVec δ)
    ⟨0, Nat.one_pos⟩)

/-- If `y = softmax x` and `t = ∑ᵢ δᵢ`, then `(logSoftmaxBackward x δ)ᵢ = δᵢ - yᵢ * t`. -/
theorem Vec.logSoftmaxBackward_apply {n : Nat} (x δ : Vec n) (i : Fin n) :
    logSoftmaxBackward x δ i = δ i - softmax x i * ∑ j, δ j := by
  cases n with
  | zero => exact i.elim0
  | succ n =>
      have hsum : Tensor.sum (Tensor.vectorOfVec δ) = ∑ j, δ j := by
        rw [Tensor.sum_vector]
        simp only [Tensor.getScalar_vectorOfVec]
      rw [logSoftmaxBackward, Tensor.logSoftmaxBackward_zero_vec, Tensor.logSoftmax_zero_vec]
      change (Tensor.vectorToVec (LogSoftmax.vecBackward
        (LogSoftmax.vec (Tensor.vectorOfVec x)) (Tensor.vectorOfVec δ))).ofLp i = _
      rw [LogSoftmax.vecBackward_eq, Tensor.vectorToVec_ofLp,
        show (Tensor.vectorOfVec δ - _) = Tensor.zipWith (· - ·) (Tensor.vectorOfVec δ) _ by rfl,
        Tensor.getScalar_zipWith, Tensor.getScalar_mul, LogSoftmax.getScalar_exp_vec, hsum]
      simp

/-- The closed-form JVP `logSoftmaxJVP` agrees with the CLM derivative `logSoftmaxDerivCLM`. -/
theorem Vec.logSoftmaxJVP_eq_deriv {n : Nat} (x dx : Vec n) :
    logSoftmaxJVP (n := n) x dx = (logSoftmaxDerivCLM (n := n) x) dx := by
  classical
  cases n with
  | zero =>
      ext i
      exact i.elim0
  | succ n =>
      ext i
      have hR :
          ((logSoftmaxDerivCLM (n := Nat.succ n) x) dx) i =
            (logSoftmaxDerivCoord (n := n) x i) dx := by
        simp [logSoftmaxDerivCLM, logSoftmaxDerivCoord]
      rw [hR]
      simp [logSoftmaxJVP_apply, logSoftmaxDerivCoord, inner_eq_sum_mul, sub_eq_add_neg, mul_comm]

/--
The log-softmax JVP and VJP are adjoint for the Euclidean inner product. With
`Vec.logSoftmaxJVP_eq_deriv`, this identity justifies `logSoftmaxBackward` as the backward rule.
-/
theorem Vec.inner_logSoftmaxJVP_logSoftmaxBackward {n : Nat} (x dx δ : Vec n) :
    inner ℝ (logSoftmaxJVP (n := n) x dx) δ = inner ℝ dx (Vec.logSoftmaxBackward (n := n) x δ) := by
  classical
  cases n with
  | zero =>
      simp [inner_eq_sum_mul]
  | succ n =>
      let y : Vec (Nat.succ n) := softmax (n := Nat.succ n) x
      have hjvp (i : Fin (Nat.succ n)) :
          logSoftmaxJVP (n := Nat.succ n) x dx i = dx i - ∑ j, y j * dx j := by
        simp [logSoftmaxJVP_apply, y, inner_eq_sum_mul]
      have hvjp (i : Fin (Nat.succ n)) :
          Vec.logSoftmaxBackward (n := Nat.succ n) x δ i = δ i - y i * ∑ j, δ j := by
        simp [logSoftmaxBackward_apply, y]
      rw [inner_eq_sum_mul, inner_eq_sum_mul]
      simp only [hjvp, hvjp]
      -- Both sides equal `∑ᵢ dxᵢ δᵢ - (∑ⱼ yⱼ dxⱼ) (∑ⱼ δⱼ)`.
      have hleft :
          (∑ i, (dx i - ∑ j, y j * dx j) * δ i) =
            (∑ i, dx i * δ i) - (∑ j, y j * dx j) * ∑ i, δ i := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      have hright :
          (∑ i, dx i * (δ i - y i * ∑ j, δ j)) =
            (∑ i, dx i * δ i) - (∑ j, δ j) * ∑ i, y i * dx i := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [hleft, hright]
      ring

/-- Log-softmax is Fréchet-differentiable everywhere, with derivative `logSoftmaxDerivCLM`. -/
theorem Vec.hasFDerivAt_logSoftmax {n : Nat} (x : Vec n) :
    HasFDerivAt (logSoftmax (n := n)) (logSoftmaxDerivCLM (n := n) x) x := by
  classical
  cases n with
  | zero =>
      have hD : logSoftmaxDerivCLM (n := 0) x = (1 : (Vec 0) →L[ℝ] (Vec 0)) := rfl
      have hid : logSoftmax (n := 0) = fun x => x := funext fun y => by
        ext i
        exact i.elim0
      rw [hD, hid]
      exact ((1 : (Vec 0) →L[ℝ] (Vec 0)).hasFDerivAt (x := x))
  | succ n =>
      -- Derivative of `sumExp`, a finite sum of the coordinate exponentials `x ↦ exp (x j)`.
      let sumDeriv : Vec (Nat.succ n) →L[ℝ] ℝ :=
        ∑ j : Fin (Nat.succ n), Real.exp (x j) • EuclideanSpace.proj (𝕜 := ℝ) j
      have hsumF : HasFDerivAt (sumExp (n := Nat.succ n)) sumDeriv x :=
        hasFDerivAt_sumExp x

      -- `log (Vec.sumExp x)` has derivative `dx ↦ ⟪Vec.softmax x, dx⟫`.
      let y : Vec (Nat.succ n) := softmax (n := Nat.succ n) x
      let logDeriv : Vec (Nat.succ n) →L[ℝ] ℝ := innerSL ℝ y
      have hlog :
          HasFDerivAt (fun x : Vec (Nat.succ n) => Real.log (sumExp (n := Nat.succ n) x)) logDeriv x
            := by
        -- `(∑ⱼ exp(xⱼ) dxⱼ) / sumExp x = ∑ⱼ softmax(x)ⱼ dxⱼ`.
        have hlin : (sumExp (n := Nat.succ n) x)⁻¹ • sumDeriv = logDeriv := by
          ext dx
          simp [logDeriv, y, sumDeriv, inner_eq_sum_mul, softmax_apply, sumExp, div_eq_mul_inv,
            Finset.mul_sum, mul_assoc, mul_left_comm, mul_comm]
        exact (hsumF.log (sumExp_ne_zero (n := n) x)).congr_fderiv hlin

      -- Assemble coordinatewise via `hasFDerivAt_pi`, then transport through
      -- `EuclideanSpace.equiv`.
      have hcoord :
          ∀ i : Fin (Nat.succ n),
            HasFDerivAt (fun x : Vec (Nat.succ n) => (logSoftmax (n := Nat.succ n) x).ofLp i)
              (logSoftmaxDerivCoord (n := n) x i) x := by
        intro i
        have hid :
            HasFDerivAt (fun x : Vec (Nat.succ n) => x i) (EuclideanSpace.proj (𝕜 := ℝ) i) x :=
          (EuclideanSpace.proj (𝕜 := ℝ) i).hasFDerivAt
        have hsub := hid.sub hlog
        have hfun :
            ((fun x : Vec (Nat.succ n) => x.ofLp i) -
              fun x : Vec (Nat.succ n) => Real.log (sumExp (n := Nat.succ n) x))
              =
            (fun x : Vec (Nat.succ n) => (logSoftmax (n := Nat.succ n) x).ofLp i) := by
          funext x'
          simp [logSoftmax_apply]
        -- After the rewrite, `hsub` matches the goal up to unfolding `Vec.logSoftmaxDerivCoord`.
        rw [hfun] at hsub
        simpa [logSoftmaxDerivCoord, logDeriv, y] using hsub

      have hFun :
          HasFDerivAt (fun x : Vec (Nat.succ n) => fun i : Fin (Nat.succ n) =>
            (logSoftmax (n := Nat.succ n) x).ofLp i)
            (ContinuousLinearMap.pi (fun i : Fin (Nat.succ n) => logSoftmaxDerivCoord (n := n) x i))
              x := by
        refine (hasFDerivAt_pi (𝕜 := ℝ)
          (φ := fun i : Fin (Nat.succ n) => fun x : Vec (Nat.succ n) =>
            (logSoftmax (n := Nat.succ n) x).ofLp i)
          (φ' := fun i : Fin (Nat.succ n) => logSoftmaxDerivCoord (n := n) x i)
          (x := x)).2 ?_
        intro i
        simpa using hcoord i
      have he' :
          HasFDerivAt
            (fun g : Fin (Nat.succ n) → ℝ => (EuclideanSpace.equiv (Fin (Nat.succ n)) ℝ).symm g)
            ((EuclideanSpace.equiv (Fin (Nat.succ n)) ℝ).symm.toContinuousLinearMap)
            (fun i : Fin (Nat.succ n) => (logSoftmax (n := Nat.succ n) x).ofLp i) :=
        (ContinuousLinearMap.hasFDerivAt
          ((EuclideanSpace.equiv (Fin (Nat.succ n)) ℝ).symm.toContinuousLinearMap))
      have hcomp := he'.comp x hFun
      have hls : logSoftmax (n := Nat.succ n) = fun x : Vec (Nat.succ n) =>
          WithLp.toLp 2 fun i : Fin (Nat.succ n) => x.ofLp i - Real.log (sumExp x) := by
        funext x'
        ext i
        simp [logSoftmax_apply]
      rw [hls]
      change HasFDerivAt
        (fun x : Vec (Nat.succ n) => WithLp.toLp 2 fun i : Fin (Nat.succ n) =>
          x.ofLp i - Real.log (sumExp (n := Nat.succ n) x))
        ((EuclideanSpace.equiv (Fin (Nat.succ n)) ℝ).symm.toContinuousLinearMap.comp
          (ContinuousLinearMap.pi (fun i : Fin (Nat.succ n) => logSoftmaxDerivCoord (n := n) x i)))
        x
      simpa [logSoftmax_apply, logSoftmaxDerivCLM, Function.comp_def,
        ContinuousLinearMap.comp_apply]
        using hcomp

end
end TorchLean

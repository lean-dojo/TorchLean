/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Muon.QR
public import TorchLean.Tensor.LinearAlgebra.Matrix

/-!
# Muon's orthogonalization over the reals

Facts about the orthogonalization Muon runs (`optim.Muon.newtonSchulz`,
`optim.Muon.NewtonSchulz.orthogonalizer`), over `ℝ`, where nothing is rounded.

* `newtonSchulz_eq_iterate_columnStep`: the two forms of a Newton-Schulz step are the same matrix
  (`rowStep_eq_columnStep`, over every commutative semiring), so the form the runtime picks by
  shape changes only the rounding.
* `dot_normalize_le_one`: after normalizing, the Frobenius norm, and with it every singular
  value, is at most one, the range the quintic is designed for.
* `newtonSchulz_of_hasExactColumnGram`: on a matrix with orthonormal columns Muon's Newton-Schulz
  iteration returns a multiple of it, by the factor `NewtonSchulz.gain`, and the trainer's
  orthogonalizer that multiple times the shape scale (`orthogonalizer_apply_of_hasExactColumnGram`);
  so the residual-checked backend of `TorchLean.NN.Optimizer.Muon.NewtonSchulz` succeeds there
  when the square of that factor is within `eps` of one (`NewtonSchulz.residualChecked_success`).
  For `m < n` no real matrix has `n` orthonormal columns, and these say nothing.
* `newtonSchulz_rotate`: the orthogonalization commutes with orthogonal changes of basis,
  $\mathrm{NS}(UXV)=U\,\mathrm{NS}(X)\,V$ when $U$ has orthonormal columns and $V$ is orthogonal.
* `update_rotate`: so does a whole Muon step. Rotating a matrix layer's gradient, momentum buffer
  and parameters by orthogonal `U` and `V` rotates the updated parameters and buffer the same way,
  and by induction (`run_rotate`) every step of a run whose gradients are all rotated. Muon's update
  depends on the layer's linear map and not on the orthonormal bases of its input and output
  spaces, which an entrywise rule such as Adam's does not. That the gradients of a rotated model
  are the rotated gradients is a fact about the model, not stated here.
-/

@[expose] public section

-- Before `namespace TorchLean`, where `Matrix` would name `TorchLean.Matrix`.
open scoped Matrix

namespace TorchLean
namespace optim.Muon

open TorchLean.Tensor
open TorchLean.Tensor (matrixEquiv)
open TorchLean.optim.Optimizer (updateMomentumBuffer)

variable {k m n : ℕ}

/-- `U X V` for tensors. -/
noncomputable abbrev rotate (U : Tensor ℝ [k, m]) (V : Tensor ℝ [n, n]) (X : Tensor ℝ [m, n]) :
    Tensor ℝ [k, n] :=
  Tensor.matmul (Tensor.matmul U X) V

/-! ## One step, two forms -/

/-- Over the reals `newtonSchulz` iterates the column form whatever the shape
(`rowStep_eq_columnStep`). -/
theorem newtonSchulz_eq_iterate_columnStep (config : NewtonSchulz.Config ℝ) (X : Tensor ℝ [m, n]) :
    newtonSchulz config X =
      (columnStep config.toCoeffs)^[config.steps] (normalize config.eps X) := by
  have h : rowStep (m := m) (n := n) config.toCoeffs =
      columnStep config.toCoeffs :=
    funext (rowStep_eq_columnStep _)
  unfold newtonSchulz NewtonSchulz.iter
  split_ifs <;> simp only [h]

/-! ## Normalization -/

/-- Scaling a matrix scales its squared Frobenius norm by the square. -/
theorem dot_scale_scale (X : Tensor ℝ [m, n]) (c : ℝ) :
    dot (Tensor.scale X c) (Tensor.scale X c) = c * c * dot X X := by
  rw [dot_eq_repDotProduct, dot_eq_repDotProduct]
  rw [dot_self_eq_trace, dot_self_eq_trace, matrixEquiv_scale, Matrix.transpose_smul,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_smul, Matrix.trace_smul, smul_smul, smul_eq_mul]

/-- After `normalize` with a nonnegative guard the squared Frobenius norm is at most one, so every
singular value is at most one. -/
theorem dot_normalize_le_one {eps : ℝ} (heps : 0 ≤ eps) (X : Tensor ℝ [m, n]) :
    dot (normalize eps X) (normalize eps X) ≤ 1 := by
  have hd : 0 ≤ dot X X := by
    rw [dot_eq_repDotProduct]
    rw [dot_self_eq_trace]
    simpa [Matrix.trace, Matrix.mul_apply, get2_eq_apply] using
      Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun i _ => mul_self_nonneg (get2 X i j)
  unfold normalize
  rw [dot_scale_scale]
  change 1 / (Real.sqrt (dot X X) + eps) * (1 / (Real.sqrt (dot X X) + eps)) *
    dot X X ≤ 1
  set d := dot X X
  have hs : 0 ≤ Real.sqrt d := Real.sqrt_nonneg d
  rcases (add_nonneg hs heps).eq_or_lt with h0 | hpos
  · rw [← h0]
    simp
  · have hd' : d = Real.sqrt d * Real.sqrt d := (Real.mul_self_sqrt hd).symm
    rw [div_mul_div_comm, one_mul, div_mul_eq_mul_div, one_mul, div_le_one (mul_pos hpos hpos)]
    nlinarith

/-! ## Matrices with orthonormal columns -/

/-- The factor by which `newtonSchulz config` scales a matrix with `n` orthonormal columns
(`newtonSchulz_of_hasExactColumnGram`): `normalize` divides the matrix by $\sqrt n+\varepsilon$, and
each Newton-Schulz step applies its polynomial (`NewtonSchulz.Coeffs.poly`) to the factor. -/
noncomputable def NewtonSchulz.gain (config : NewtonSchulz.Config ℝ) (n : ℕ) : ℝ :=
  config.toCoeffs.poly^[config.steps] (1 / (Real.sqrt n + config.eps))

/-- A matrix with `n` orthonormal columns has squared Frobenius norm `n`. -/
theorem dot_self_of_hasExactColumnGram {Q : Tensor ℝ [m, n]} (hQ : HasExactColumnGram Q) :
    dot Q Q = n := by
  rw [dot_eq_repDotProduct, dot_self_eq_trace, transpose_mul_self_of_hasExactColumnGram hQ,
    Matrix.trace_one, Fintype.card_fin]

/-- **On a matrix with orthonormal columns, Muon's Newton-Schulz iteration is a scaling** by
`NewtonSchulz.gain`, for every configuration and every `m ≥ n`; for `m < n` no real matrix has
`n` orthonormal columns. -/
theorem newtonSchulz_of_hasExactColumnGram (config : NewtonSchulz.Config ℝ)
    {Q : Tensor ℝ [m, n]} (hQ : HasExactColumnGram Q) :
    newtonSchulz config Q = Tensor.scale Q (NewtonSchulz.gain config n) := by
  have hiter : ∀ (steps : ℕ) (s : ℝ), (columnStep config.toCoeffs)^[steps] (Tensor.scale Q s) =
      Tensor.scale Q (config.toCoeffs.poly^[steps] s) := by
    intro steps
    induction steps with
    | zero => intro s; rfl
    | succ steps ih =>
      intro s
      rw [Function.iterate_succ_apply, Function.iterate_succ_apply, columnStep_scale _ hQ, ih]
  rw [newtonSchulz_eq_iterate_columnStep]
  unfold normalize
  rw [dot_self_of_hasExactColumnGram hQ]
  change (columnStep config.toCoeffs)^[config.steps]
    (Tensor.scale Q (1 / (Real.sqrt n + config.eps))) = _
  rw [hiter]
  rfl

open FloatLib.Numerics (MathFunctions) in
/-- On a matrix with orthonormal columns the trainer's orthogonalizer is a scaling by
`NewtonSchulz.gain` times the shape scale $\sqrt{\max(1,m/n)}$. -/
theorem orthogonalizer_apply_of_hasExactColumnGram (config : NewtonSchulz.Config ℝ)
    {Q : Tensor ℝ [m, n]} (hQ : HasExactColumnGram Q) :
    (NewtonSchulz.orthogonalizer config [m, n]).apply Q =
      Tensor.scale Q
        (NewtonSchulz.gain config n * MathFunctions.sqrt (max 1 ((m : ℝ) / (n : ℝ)))) := by
  change Tensor.scale (newtonSchulz config Q) _ = _
  rw [newtonSchulz_of_hasExactColumnGram config hQ]
  apply (matrixEquiv ℝ m n).injective
  simp only [matrixEquiv_scale, smul_smul]
  rw [mul_comm]

open FloatLib.Numerics (MathFunctions) in
/-- Over ℝ, the residual-checked Newton-Schulz backend succeeds on a matrix with orthonormal
columns when the square of the iteration's factor on it (`NewtonSchulz.gain`) is within `eps` of
one. -/
theorem NewtonSchulz.residualChecked_success (config : NewtonSchulz.Config ℝ) {eps : ℝ}
    (buffer : Tensor ℝ [m, n]) (hgram : HasExactColumnGram buffer)
    (herr : Algebraic.abs (gain config n * gain config n - 1) ≤ eps) (heps : 0 ≤ eps) :
    (residualChecked config eps).Success buffer := by
  show HasApproxColumnGram eps (newtonSchulz config buffer)
  rw [newtonSchulz_of_hasExactColumnGram config hgram]
  exact HasExactColumnGram.hasApproxColumnGram_scale buffer _ eps hgram herr heps

/-! ## Orthogonal changes of basis -/

/-- The Gram matrix of `U X V` is `Vᵀ (Xᵀ X) V` when `U` has orthonormal columns. -/
theorem gram_rotate {u : Matrix (Fin k) (Fin m) ℝ} (hu : uᵀ * u = 1) (x : Matrix (Fin m) (Fin n) ℝ)
    (v : Matrix (Fin n) (Fin n) ℝ) : (u * x * v)ᵀ * (u * x * v) = vᵀ * (xᵀ * x) * v := by
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc uᵀ u, hu, Matrix.one_mul]

/-- A Newton-Schulz step commutes with `X ↦ U X V` when `U` has orthonormal columns and `V` is
orthogonal. -/
theorem columnStep_rotate (coeffs : NewtonSchulz.Coeffs ℝ) {U : Tensor ℝ [k, m]}
    {V : Tensor ℝ [n, n]} (hU : HasExactColumnGram U) (hV : HasExactColumnGram V)
    (X : Tensor ℝ [m, n]) :
    columnStep coeffs (rotate U V X) = rotate U V (columnStep coeffs X) := by
  have hu := transpose_mul_self_of_hasExactColumnGram hU
  have hv : matrixEquiv ℝ n n V * (matrixEquiv ℝ n n V)ᵀ = 1 :=
    mul_eq_one_comm.mp (transpose_mul_self_of_hasExactColumnGram hV)
  have hvv : ∀ w : Matrix (Fin n) (Fin n) ℝ,
      matrixEquiv ℝ n n V * ((matrixEquiv ℝ n n V)ᵀ * w) = w := fun w => by
    rw [← Matrix.mul_assoc, hv, Matrix.one_mul]
  apply (matrixEquiv ℝ k n).injective
  simp only [rotate, columnStep, matrixEquiv_add, matrixEquiv_scale, matrixEquiv_matmul,
    matrixEquiv_permute_adjacentSwap]
  rw [gram_rotate hu]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc,
    hvv]

/-- The Frobenius norm of `U X V` is that of `X` when `U` has orthonormal columns and `V` is
orthogonal. -/
theorem dot_rotate_rotate {U : Tensor ℝ [k, m]} {V : Tensor ℝ [n, n]} (hU : HasExactColumnGram U)
    (hV : HasExactColumnGram V) (X : Tensor ℝ [m, n]) :
    dot (rotate U V X) (rotate U V X) = dot X X := by
  have hv : matrixEquiv ℝ n n V * (matrixEquiv ℝ n n V)ᵀ = 1 :=
    mul_eq_one_comm.mp (transpose_mul_self_of_hasExactColumnGram hV)
  rw [dot_eq_repDotProduct, dot_eq_repDotProduct]
  rw [dot_self_eq_trace, dot_self_eq_trace]
  simp only [rotate, matrixEquiv_matmul]
  rw [gram_rotate (transpose_mul_self_of_hasExactColumnGram hU), Matrix.trace_mul_comm,
    ← Matrix.mul_assoc, hv, Matrix.one_mul]

/-- Normalization commutes with orthogonal changes of basis. -/
theorem normalize_rotate (eps : ℝ) {U : Tensor ℝ [k, m]} {V : Tensor ℝ [n, n]}
    (hU : HasExactColumnGram U) (hV : HasExactColumnGram V) (X : Tensor ℝ [m, n]) :
    normalize eps (rotate U V X) = rotate U V (normalize eps X) := by
  unfold normalize
  rw [dot_rotate_rotate hU hV X]
  apply (matrixEquiv ℝ k n).injective
  simp only [rotate, matrixEquiv_scale, matrixEquiv_matmul, Matrix.mul_smul, Matrix.smul_mul]

/-- **Muon's orthogonalization is orthogonally equivariant**:
$\mathrm{NS}(UXV)=U\,\mathrm{NS}(X)\,V$ when `U` has orthonormal columns and `V` is orthogonal. -/
theorem newtonSchulz_rotate (config : NewtonSchulz.Config ℝ) {U : Tensor ℝ [k, m]}
    {V : Tensor ℝ [n, n]} (hU : HasExactColumnGram U) (hV : HasExactColumnGram V)
    (X : Tensor ℝ [m, n]) :
    newtonSchulz config (rotate U V X) = rotate U V (newtonSchulz config X) := by
  rw [newtonSchulz_eq_iterate_columnStep, newtonSchulz_eq_iterate_columnStep,
    normalize_rotate config.eps hU hV]
  have hsemi : Function.Semiconj (rotate U V) (columnStep config.toCoeffs)
      (columnStep config.toCoeffs) :=
    fun Y => (columnStep_rotate _ hU hV Y).symm
  exact (hsemi.iterate_right config.steps (normalize config.eps X)).symm

/-! ## Muon steps and runs -/

section Steps

variable {U : Tensor ℝ [m, m]} {V : Tensor ℝ [n, n]}

/-- `X ↦ U X V` is linear. -/
theorem rotate_updateMomentumBuffer (b g : Tensor ℝ [m, n]) (μ : ℝ) :
    rotate U V (updateMomentumBuffer b μ g) =
    updateMomentumBuffer (rotate U V b) μ (rotate U V g) := by
  apply (matrixEquiv ℝ m n).injective
  simp only [rotate, updateMomentumBuffer, matrixEquiv_add, matrixEquiv_scale, matrixEquiv_matmul,
    Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul]

/-- `X ↦ U X V` is linear. -/
theorem rotate_sub_scale (p d : Tensor ℝ [m, n]) (c : ℝ) :
    rotate U V (p - Tensor.scale d c) = rotate U V p - Tensor.scale (rotate U V d) c := by
  apply (matrixEquiv ℝ m n).injective
  simp only [rotate, matrixEquiv_sub, matrixEquiv_scale, matrixEquiv_matmul, Matrix.sub_mul,
    Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul]

/-- Muon's direction for an `m × n` matrix commutes with orthogonal changes of basis. -/
theorem orthogonalizer_rotate (config : NewtonSchulz.Config ℝ) (hU : HasExactColumnGram U)
    (hV : HasExactColumnGram V) (X : Tensor ℝ [m, n]) :
    (NewtonSchulz.orthogonalizer config [m, n]).apply (rotate U V X) =
      rotate U V ((NewtonSchulz.orthogonalizer config [m, n]).apply X) := by
  change Tensor.scale (newtonSchulz config (rotate U V X)) _ =
    rotate U V (Tensor.scale (newtonSchulz config X) _)
  rw [newtonSchulz_rotate config hU hV]
  apply (matrixEquiv ℝ m n).injective
  simp only [rotate, matrixEquiv_scale, matrixEquiv_matmul, Matrix.mul_smul, Matrix.smul_mul]

/-- The state seen in the rotated bases: the momentum buffer rotated. -/
noncomputable def State.rotate (U : Tensor ℝ [m, m]) (V : Tensor ℝ [n, n])
    (state : State ℝ [m, n]) : State ℝ [m, n] :=
  { state with momentumBuffer := optim.Muon.rotate U V state.momentumBuffer }

/-- **A Muon step is orthogonally equivariant.** With Newton-Schulz as the orthogonalizer,
rotating the state, parameters and gradient of an `m × n` layer by orthogonal `U` and `V` rotates
the next state and parameters. -/
theorem update_rotate (config : NewtonSchulz.Config ℝ) (hU : HasExactColumnGram U)
    (hV : HasExactColumnGram V) (state : State ℝ [m, n])
    (horth : state.orthogonalizer = NewtonSchulz.orthogonalizer config [m, n])
    (P G : Tensor ℝ [m, n]) :
    update (state.rotate U V) (rotate U V P) (rotate U V G) =
      { state := (update state P G).state.rotate U V
        parameters := rotate U V (update state P G).parameters } := by
  have hlook (B : Tensor ℝ [m, n]) :
      lookahead { state with momentumBuffer := rotate U V state.momentumBuffer } (rotate U V B)
        (rotate U V G) = rotate U V (lookahead state B G) := by
    unfold lookahead
    split <;> simp only [rotate_updateMomentumBuffer]
  have hbackend : state.backend.orthogonalizer = NewtonSchulz.orthogonalizer config [m, n] := horth
  simp only [update, State.rotate, State.orthogonalizer]
  rw [← rotate_updateMomentumBuffer, hlook, hbackend, orthogonalizer_rotate config hU hV,
    rotate_sub_scale]

/-- `steps` Muon updates with gradients `gradients t`. -/
noncomputable def run (gradients : ℕ → Tensor ℝ [m, n]) :
    ℕ → optim.Step ℝ [m, n] (State ℝ [m, n]) → optim.Step ℝ [m, n] (State ℝ [m, n])
  | 0, x => x
  | steps + 1, x =>
    let y := run gradients steps x
    update y.state y.parameters (gradients steps)

/-- **A Muon run is orthogonally equivariant**: from the rotated start, with every gradient
rotated, every later state and parameter is the rotated one. -/
theorem run_rotate (config : NewtonSchulz.Config ℝ) (hU : HasExactColumnGram U)
    (hV : HasExactColumnGram V) (gradients : ℕ → Tensor ℝ [m, n])
    (x : optim.Step ℝ [m, n] (State ℝ [m, n]))
    (horth : x.state.orthogonalizer = NewtonSchulz.orthogonalizer config [m, n]) (steps : ℕ) :
    run (fun t => rotate U V (gradients t)) steps
        { state := x.state.rotate U V, parameters := rotate U V x.parameters } =
      { state := (run gradients steps x).state.rotate U V
        parameters := rotate U V (run gradients steps x).parameters } := by
  induction steps with
  | zero => rfl
  | succ steps ih =>
    have horth' : (run gradients steps x).state.orthogonalizer =
        NewtonSchulz.orthogonalizer config [m, n] := by
      clear ih
      induction steps with
      | zero => exact horth
      | succ steps ih' => simpa [run, update, State.orthogonalizer] using ih'
    simp only [run]
    rw [ih]
    exact update_rotate config hU hV _ horth' _ _

end Steps

end optim.Muon
end TorchLean

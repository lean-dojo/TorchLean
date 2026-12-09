/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.Op.Table.Linear
public import TorchLean.Tensor.Op.Cert

/-!
# Derivatives of the real Fourier transforms

We prove that the stored pullbacks of `Op.rfft` and `Op.irfft` are the adjoints of their
derivatives. Both transforms are linear, so each is its own derivative, and the content is the
inner product identity between a transform and its stored pullback.

Each transform fits its input along `dim` with `Tensor.resizeAlong`, then contracts a fiber of
length `n` with a matrix of shape `[n, (n / 2 + 1) * 2]` or its transpose
(`RealFFT.toSpectrum` and `RealFFT.fromSpectrum`). The pullback is the transposed contraction, then
the fit back. Fitting back is the transpose of fitting for any two splittings of the coordinates
(`Tensor.inner_resizeAlong`). For the contractions we pair an entry of the packed spectrum and a
time index with the time-domain entry and the packed frequency index that the contraction
multiplies, as an equivalence `rfftIndexEquiv`, and read both sides of the inner product identity
as one sum over this equivalence, for every matrix (`Tensor.inner_toSpectrum`).
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace TorchLean

namespace Tensor

variable {s : Shape}

/-- The pairing of an entry of the packed spectrum and a time index with the time-domain entry
and the packed frequency index `2 k + j` that the real Fourier matrices multiply, for the
frequency `k` and the part `j` of the spectrum entry. -/
def rfftIndexEquiv (dim : Fin s.rank) (n : Nat) :
    Shape.Coord (s.set dim (n / 2 + 1) ++ [2]) × Fin n ≃
      Shape.Coord (s.set dim n) × Fin ((n / 2 + 1) * 2) where
  toFun q :=
    let parts := Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2] q.1
    let split := Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1) parts.1
    ((Shape.Coord.setEquiv dim.val (shape := s) n).symm (q.2, split.2),
      ⟨2 * split.1.val + parts.2.1.val, by omega⟩)
  invFun q :=
    let split := Shape.Coord.setEquiv dim.val (shape := s) n q.1
    ((Shape.Coord.appendEquiv (s.set dim (n / 2 + 1)) [2]).symm
        ((Shape.Coord.setEquiv dim.val (shape := s) (n / 2 + 1)).symm
          (⟨q.2.val / 2, by have := q.2.isLt; omega⟩, split.2), (⟨q.2.val % 2, by omega⟩, ())),
      split.1)
  left_inv := by
    rintro ⟨c, t⟩
    simp only [Equiv.apply_symm_apply, Prod.mk.injEq, and_true]
    rw [Equiv.symm_apply_eq]
    refine Prod.ext ?_ (Prod.ext (Fin.ext ?_) rfl)
    · rw [Equiv.symm_apply_eq]
      refine Prod.ext (Fin.ext ?_) rfl
      dsimp only
      omega
    · dsimp only
      omega
  right_inv := by
    rintro ⟨c, p⟩
    simp only [Equiv.apply_symm_apply, Prod.mk.eta, Equiv.symm_apply_apply, Prod.mk.injEq,
      true_and, Fin.ext_iff]
    omega

/-! ## Resizing an axis -/

/-- Zero-filled reads at the indices below `m` of a fiber of length `n`, paired with the fiber,
are the reads below `n` of a fiber of length `m`, paired with it: both are the sum below
`min m n`. -/
private theorem sum_fit {m n : Nat} (f : Fin m → ℝ) (g : Fin n → ℝ) :
    ∑ i : Fin n, (if h : i.val < m then f ⟨i.val, h⟩ else 0) * g i =
      ∑ j : Fin m, f j * (if h : j.val < n then g ⟨j.val, h⟩ else 0) := by
  let F : ℕ → ℝ := fun i =>
    if h : i < m then if h' : i < n then f ⟨i, h⟩ * g ⟨i, h'⟩ else 0 else 0
  have hF {N : Nat} (hN : min m n ≤ N) :
      ∑ i ∈ Finset.range N, F i = ∑ i ∈ Finset.range (min m n), F i := by
    refine (Finset.sum_subset (Finset.range_subset_range.2 hN) fun i _ hi => ?_).symm
    have hmn : ¬ (i < m ∧ i < n) := by simp only [Finset.mem_range] at hi; omega
    simp only [F]
    split_ifs with h1 h2
    · exact absurd ⟨h1, h2⟩ hmn
    · rfl
    · rfl
  have hl : ∑ i : Fin n, (if h : i.val < m then f ⟨i.val, h⟩ else 0) * g i =
      ∑ i ∈ Finset.range n, F i := by
    rw [Finset.sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [F, i.isLt, ↓reduceDIte]
    split_ifs
    · rfl
    · exact zero_mul _
  have hr : ∑ j : Fin m, f j * (if h : j.val < n then g ⟨j.val, h⟩ else 0) =
      ∑ j ∈ Finset.range m, F j := by
    rw [Finset.sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [F, j.isLt, ↓reduceDIte]
    split_ifs
    · rfl
    · exact mul_zero _
  rw [hl, hr, hF (Nat.min_le_right m n), hF (Nat.min_le_left m n)]

/-- Fitting back, `resizeAlong target source`, is the transpose of fitting, `resizeAlong source
target`, for the inner product of tensors. -/
theorem inner_resizeAlong {t : Shape} {m n : Nat} {R : Type} [Fintype R]
    (source : s.Coord ≃ Fin m × R) (target : t.Coord ≃ Fin n × R) (x : Tensor ℝ s)
    (g : Tensor ℝ t) :
    ⟪resizeAlong source target x, g⟫ = ⟪x, resizeAlong target source g⟫ := by
  simp only [inner_eq_sum, resizeAlong_apply]
  rw [Fintype.sum_equiv target _ (fun q =>
      (if h : q.1.val < m then x (source.symm (⟨q.1.val, h⟩, q.2)) else 0) * g (target.symm q))
      fun c => by rw [Equiv.symm_apply_apply],
    Fintype.sum_equiv source _ (fun q =>
      x (source.symm q) * (if h : q.1.val < n then g (target.symm (⟨q.1.val, h⟩, q.2)) else 0))
      fun c => by rw [Equiv.symm_apply_apply],
    Fintype.sum_prod_type_right, Fintype.sum_prod_type_right]
  exact Finset.sum_congr rfl fun r _ =>
    sum_fit (fun j => x (source.symm (j, r))) (fun i => g (target.symm (i, r)))

/-- `resizeAlong source target`, as a continuous linear map. -/
noncomputable def resizeAlongCLM {t : Shape} {m n : Nat} {R : Type} (source : s.Coord ≃ Fin m × R)
    (target : t.Coord ≃ Fin n × R) : Tensor ℝ s →L[ℝ] Tensor ℝ t :=
  LinearMap.toContinuousLinearMap
    { toFun := resizeAlong source target
      map_add' := fun x y => Tensor.ext fun c => by
        simp only [resizeAlong_apply, Tensor.add_apply]
        split_ifs <;> simp
      map_smul' := fun a x => Tensor.ext fun c => by
        simp only [resizeAlong_apply, Tensor.smul_apply, RingHom.id_apply, smul_eq_mul]
        split_ifs <;> simp }

/-- `resizeAlongCLM source target` applied to `x` is `resizeAlong source target x`. -/
@[simp] theorem resizeAlongCLM_apply {t : Shape} {m n : Nat} {R : Type}
    (source : s.Coord ≃ Fin m × R) (target : t.Coord ≃ Fin n × R) (x : Tensor ℝ s) :
    resizeAlongCLM source target x = resizeAlong source target x :=
  rfl

/-! ## The spectral contractions -/

variable (dim : Fin s.rank) (n : Nat)

/-- An entry of `RealFFT.toSpectrum dim n entry x` is the sum over the time index `t` of the
paired time-domain entry of `x` times `entry` at `t` and the paired packed frequency. -/
theorem toSpectrum_apply_eq_sum (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ)
    (x : Tensor ℝ (s.set dim n)) (c : Shape.Coord (s.set dim (n / 2 + 1) ++ [2])) :
    RealFFT.toSpectrum dim n entry x c =
      ∑ t : Fin n, x (rfftIndexEquiv dim n (c, t)).1 * entry t (rfftIndexEquiv dim n (c, t)).2 := by
  simp only [RealFFT.toSpectrum, Tensor.get_ofCoordFn,
    TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
  rfl

/-- An entry of `RealFFT.fromSpectrum dim n entry g` is the sum over the packed frequency `p` of
the paired spectrum entry of `g` times `entry` at `p` and the paired time index. -/
theorem fromSpectrum_apply_eq_sum (entry : Fin ((n / 2 + 1) * 2) → Fin n → ℝ)
    (g : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) (c : Shape.Coord (s.set dim n)) :
    RealFFT.fromSpectrum dim n entry g c = ∑ p : Fin ((n / 2 + 1) * 2),
      g ((rfftIndexEquiv dim n).symm (c, p)).1 *
        entry p ((rfftIndexEquiv dim n).symm (c, p)).2 := by
  simp only [RealFFT.fromSpectrum, Tensor.get_ofCoordFn,
      TorchLean.List.finRange_foldl_add_eq_add_sum, zero_add]
  rfl

/-- The contraction into the packed spectrum with `entry`, as a continuous linear map. -/
noncomputable def toSpectrumCLM (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ) :
    Tensor ℝ (s.set dim n) →L[ℝ] Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) :=
  LinearMap.toContinuousLinearMap
    { toFun := RealFFT.toSpectrum dim n entry
      map_add' := fun x y => Tensor.ext fun c => by
        simp only [toSpectrum_apply_eq_sum, Tensor.add_apply, add_mul, Finset.sum_add_distrib]
      map_smul' := fun a x => Tensor.ext fun c => by
        simp only [toSpectrum_apply_eq_sum, Tensor.smul_apply, RingHom.id_apply, smul_eq_mul,
          Finset.mul_sum, mul_assoc] }

/-- The contraction out of the packed spectrum with `entry`, as a continuous linear map. -/
noncomputable def fromSpectrumCLM (entry : Fin ((n / 2 + 1) * 2) → Fin n → ℝ) :
    Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) →L[ℝ] Tensor ℝ (s.set dim n) :=
  LinearMap.toContinuousLinearMap
    { toFun := RealFFT.fromSpectrum dim n entry
      map_add' := fun x y => Tensor.ext fun c => by
        simp only [fromSpectrum_apply_eq_sum, Tensor.add_apply, add_mul, Finset.sum_add_distrib]
      map_smul' := fun a x => Tensor.ext fun c => by
        simp only [fromSpectrum_apply_eq_sum, Tensor.smul_apply, RingHom.id_apply, smul_eq_mul,
          Finset.mul_sum, mul_assoc] }

/-- The contraction out of the packed spectrum with the transposed matrix is the transpose of the
contraction into it, for the inner product of tensors. -/
theorem inner_toSpectrum (entry : Fin n → Fin ((n / 2 + 1) * 2) → ℝ) (u : Tensor ℝ (s.set dim n))
    (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    ⟪RealFFT.toSpectrum dim n entry u, δ⟫ =
      ⟪u, RealFFT.fromSpectrum dim n (fun p t => entry t p) δ⟫ := by
  simp only [inner_eq_sum, toSpectrum_apply_eq_sum, fromSpectrum_apply_eq_sum, Finset.sum_mul,
    Finset.mul_sum]
  rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  refine Fintype.sum_equiv (rfftIndexEquiv dim n) _ _ fun q => ?_
  simp only [Prod.mk.eta, Equiv.symm_apply_apply]
  ring

/-! ## The transforms -/

/-- The real Fourier transform along `dim` of length `n`, as a continuous linear map. -/
noncomputable def rfftCLM : Tensor ℝ s →L[ℝ] Tensor ℝ (s.set dim (n / 2 + 1) ++ [2]) :=
  (toSpectrumCLM dim n fun t p => RealFFT.forwardMatrix n (t, p, ())).comp
    (resizeAlongCLM (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n))

/-- `rfftCLM dim n` applied to `x` is `rfft x dim n`. -/
@[simp] theorem rfftCLM_apply (x : Tensor ℝ s) : rfftCLM dim n x = rfft x dim n :=
  rfl

/-- The inverse real Fourier transform along `dim` with output length `n`, as a continuous linear
map. -/
noncomputable def irfftCLM : Tensor ℝ (s ++ [2]) →L[ℝ] Tensor ℝ (s.set dim n) :=
  (fromSpectrumCLM dim n fun p t => RealFFT.inverseMatrix n (p, t, ())).comp
    (resizeAlongCLM (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)))

/-- `irfftCLM dim n` applied to `x` is `irfft x dim n`. -/
@[simp] theorem irfftCLM_apply (x : Tensor ℝ (s ++ [2])) : irfftCLM dim n x = irfft x dim n :=
  rfl

/-- `rfftBackward dim n` is the transpose of `rfft · dim n` for the inner product of tensors. -/
theorem inner_rfft (u : Tensor ℝ s) (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    ⟪rfft u dim n, δ⟫ = ⟪u, rfftBackward dim n δ⟫ :=
  (inner_toSpectrum dim n (fun t p => RealFFT.forwardMatrix n (t, p, ()))
      (resizeAlong (Shape.Coord.axisEquiv dim.val) (Shape.Coord.setEquiv dim.val (shape := s) n)
        u) δ).trans
    (inner_resizeAlong _ _ u _)

/-- `irfftBackward dim n` is the transpose of `irfft · dim n` for the inner product of tensors. -/
theorem inner_irfft (u : Tensor ℝ (s ++ [2])) (δ : Tensor ℝ (s.set dim n)) :
    ⟪irfft u dim n, δ⟫ = ⟪u, irfftBackward dim n δ⟫ := by
  let fit := resizeAlong (RealFFT.spectrumEquiv dim) (RealFFT.setSpectrumEquiv dim (n / 2 + 1)) u
  have h := inner_toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ fit
  calc ⟪irfft u dim n, δ⟫ = ⟪δ, irfft u dim n⟫ := real_inner_comm _ _
    _ = ⟪RealFFT.toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ, fit⟫ :=
      h.symm
    _ = ⟪fit, RealFFT.toSpectrum dim n (fun t p => RealFFT.inverseMatrix n (p, t, ())) δ⟫ :=
      real_inner_comm _ _
    _ = ⟪u, irfftBackward dim n δ⟫ := inner_resizeAlong _ _ u _

end Tensor

namespace HasPullbackAt

open Tensor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {s : Shape} {x : E}

/-- The real Fourier transform along `dim` of length `n` after `f`, pulled back by
`rfftBackward`. -/
@[fun_prop]
theorem rfft (dim : Fin s.rank) (n : Nat) {f : E → Tensor ℝ s} {Df : E →L[ℝ] Tensor ℝ s}
    {bf : Tensor ℝ s → E} (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.rfft (f y) dim n) ((rfftCLM dim n).comp Df)
      (fun δ => bf (Tensor.rfftBackward dim n δ)) x := by
  simpa only [rfftCLM_apply] using
    clm (rfftCLM dim n) (Tensor.rfftBackward dim n) (inner_rfft dim n) hf

/-- The inverse real Fourier transform along `dim` with output length `n` after `f`, pulled back
by `irfftBackward`. -/
@[fun_prop]
theorem irfft (dim : Fin s.rank) (n : Nat) {f : E → Tensor ℝ (s ++ [2])}
    {Df : E →L[ℝ] Tensor ℝ (s ++ [2])} {bf : Tensor ℝ (s ++ [2]) → E}
    (hf : HasPullbackAt f Df bf x) :
    HasPullbackAt (fun y => Tensor.irfft (f y) dim n) ((irfftCLM dim n).comp Df)
      (fun δ => bf (Tensor.irfftBackward dim n δ)) x := by
  simpa only [irfftCLM_apply] using
    clm (irfftCLM dim n) (Tensor.irfftBackward dim n) (inner_irfft dim n) hf

end HasPullbackAt

namespace Op

open Tensor

/-- The forward of `Op.rfft` is differentiable at every input, and its backward is the adjoint of
its derivative. -/
@[op_cert TorchLean.Op.rfft derivative]
theorem rfft_backward_eq_adjoint {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n)
    (x : Tensor ℝ s) (δ : Tensor ℝ (s.set dim (n / 2 + 1) ++ [2])) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x ∧
      (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun x' =>
          (((Op.rfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x).adjoint δ := by
  op_deriv

/-- The forward of `Op.irfft` is differentiable at every input, and its backward is the adjoint of
its derivative. -/
@[op_cert TorchLean.Op.irfft derivative]
theorem irfft_backward_eq_adjoint {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n)
    (x : Tensor ℝ (s ++ [2])) (δ : Tensor ℝ (s.set dim n)) :
    DifferentiableAt ℝ (fun x' =>
        (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x ∧
      (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun x' =>
          (((Op.irfft dim n hn).rule? (α := ℝ) |>.get rfl).forward (x', ())).1) x).adjoint δ := by
  op_deriv

end Op

end TorchLean

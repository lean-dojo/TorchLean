/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic

/-!
# Derivative certificates of the pointwise operators on a domain

Away from zero: `log`, `log2`, `log10`, `reciprocal`, `sqrt` at both policies, `rsqrt`, `abs`,
`relu`, `leakyReLU` and `elu`. On other domains: `log1p` away from `-1`, `acosh` above one, `atanh`
on `(-1, 1)`, `asin` and `acos` away from `-1` and `1`, `tan` where the cosine is nonzero, `safeInv`
where `x + ε` is nonzero, `clamp` away from both bounds, `safeLogSoftplus` where `softplus x + ε` is
nonzero, `smoothAbs` where `x * x + ε` is nonzero and `softplus` at its linear tail away from
`x * beta = threshold`, at every `x` where `beta = 0`; and `softplus` at its smooth tail at every
input. Each has its slope map as derivative on its domain, and its pullback is the adjoint of the
derivative (`pointwise_backward_eq_adjoint`), registered with `op_cert` at every shape.
`TorchLean.NN.Op.Pointwise.Basic` states the exact domains, the kinks, poles and edges that these
certificates exclude, and where a `convention` certificate states the stored backward at them.
-/

@[expose] public section

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

/-- Away from zero, `log` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.log derivative]
theorem log_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.log (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (x c)⁻¹) x ∧
      (((Op.log (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.log (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.log) (fun c => (x c)⁻¹) x δ _
    (fun y c => by
      show (Tensor.log y) c = _; simp only [Tensor.log, Tensor.map_apply]; rfl)
    (fun c => Real.hasDerivAt_log (hx c))
    (fun c => by
      show (δ / x) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply]; rw [div_eq_inv_mul])

/-- Away from zero, `log2` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.log2 derivative]
theorem log2_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.log2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (x c * Real.log 2)⁻¹) x ∧
      (((Op.log2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.log2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.logb 2) (fun c => (x c * Real.log 2)⁻¹) x δ _
    (fun y c => by show (Tensor.log2 y) c = _; exact Tensor.log2_apply y c)
    (fun c => ((Real.hasDerivAt_log (hx c)).div_const (Real.log 2)).congr_deriv (by ring))
    (fun c => by
      show (Tensor.log2Backward x δ) c = _
      simp only [Tensor.log2Backward, Tensor.zipWith_apply]
      show δ c / (x c * Real.log (1 + 1)) = _
      rw [one_add_one_eq_two, div_eq_inv_mul])

/-- Away from zero, `log10` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.log10 derivative]
theorem log10_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.log10 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (x c * Real.log 10)⁻¹) x ∧
      (((Op.log10 (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.log10 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.logb 10) (fun c => (x c * Real.log 10)⁻¹)
    x δ _
    (fun y c => by show (Tensor.log10 y) c = _; exact Tensor.log10_apply y c)
    (fun c => ((Real.hasDerivAt_log (hx c)).div_const (Real.log 10)).congr_deriv (by ring))
    (fun c => by
      show (Tensor.log10Backward x δ) c = _
      simp only [Tensor.log10Backward, Tensor.zipWith_apply]
      show δ c / (x c * Real.log ((10 : ℕ) : ℝ)) = _
      rw [Nat.cast_ofNat, div_eq_inv_mul])

/-- Away from `-1`, `log1p` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.log1p derivative]
theorem log1p_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ -1) :
    HasFDerivAt (fun y => (((Op.log1p (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (1 + x c)⁻¹) x ∧
      (((Op.log1p (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.log1p (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Real.log (1 + z)) (fun c => (1 + x c)⁻¹) x δ _
    (fun y c => by
      show (Tensor.log1p y) c = _
      rw [Tensor.log1p_apply]
      exact Context.log1p_eq_log_one_add (y c))
    (fun c => (((hasDerivAt_id' (x c)).const_add 1).log
      (fun h => hx c (by linarith))).congr_deriv (one_div _))
    (fun c => by
      show (Tensor.log1pBackward x δ) c = _
      simp only [Tensor.log1pBackward, Tensor.zipWith_apply]
      show δ c / (1 + x c) = _
      rw [div_eq_inv_mul])

/-- Away from zero, `reciprocal` has its slope map as derivative, and its pullback is the adjoint of
the derivative. -/
@[op_cert TorchLean.Op.reciprocal derivative]
theorem reciprocal_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.reciprocal (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -((x c) ^ 2)⁻¹) x ∧
      (((Op.reciprocal (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.reciprocal (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => (·⁻¹)) (fun c => -((x c) ^ 2)⁻¹) x δ _
    (fun y c => by
      show (Tensor.reciprocal y) c = _
      simp only [Tensor.reciprocal, Tensor.map_apply]
      exact one_div _)
    (fun c => hasDerivAt_inv (hx c))
    (fun c => by
      show ((Tensor.neg δ / x) / x) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply, Tensor.neg,
        Tensor.map_apply]
      field_simp)

/-- Where no entry is zero, `Op.rsqrt` has the slope map of `-(1 / 2) (√x)⁻¹ ^ 3` as derivative,
zero below zero where the real forward `(√x)⁻¹` vanishes since Mathlib sets `√x = 0` for `x ≤ 0`
and `0⁻¹ = 0`, and its stored backward is the adjoint of the derivative. This is the exact set,
since at zero the forward is not continuous. -/
@[op_cert TorchLean.Op.rsqrt derivative]
theorem rsqrt_backward_eq_adjoint_of_ne_zero (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -(1 / 2) * (√(x c))⁻¹ ^ 3) x ∧
      (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ := by
  refine pointwise_backward_eq_adjoint _ (fun _ z => (√z)⁻¹) (fun c => -(1 / 2) * (√(x c))⁻¹ ^ 3)
    x δ _ (fun y c => ?_) (fun c => ?_) (fun c => ?_)
  · show (Tensor.rsqrt y) c = _
    rw [Tensor.rsqrt_apply]
    exact one_div _
  · rcases (hx c).lt_or_gt with h | h
    · rw [Real.sqrt_eq_zero_of_nonpos h.le, inv_zero]
      refine ((hasDerivAt_const (x c) (0 : ℝ)).congr_deriv (by norm_num)).congr_of_eventuallyEq ?_
      filter_upwards [eventually_lt_nhds h] with z hz
      rw [Real.sqrt_eq_zero_of_nonpos hz.le, inv_zero]
    · have h' : HasDerivAt (fun z => (√z)⁻¹) (-(1 / (2 * √(x c))) / √(x c) ^ 2) (x c) :=
        (Real.hasDerivAt_sqrt h.ne').inv (Real.sqrt_pos.mpr h).ne'
      exact h'.congr_deriv (by ring)
  · exact Tensor.rsqrtBackward_real x δ c

/-- For positive entries, `rsqrt` has its slope map as derivative, and its pullback is the adjoint
of the derivative. -/
@[op_cert TorchLean.Op.rsqrt derivative]
theorem rsqrt_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, 0 < x c) :
    HasFDerivAt (fun y => (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -(1 / 2) * (√(x c))⁻¹ ^ 3) x ∧
      (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.rsqrt (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  rsqrt_backward_eq_adjoint_of_ne_zero x δ fun c => (hx c).ne'

/-- Away from zero, `sqrt .unclamped` has its slope map as derivative (the slope is zero below
zero, where the real root vanishes), and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sqrt derivative]
theorem sqrt_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.sqrt (s := s) .unclamped).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 1 / (2 * √(x c))) x ∧
      (((Op.sqrt (s := s) .unclamped).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.sqrt (s := s) .unclamped).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => √z) (fun c => 1 / (2 * √(x c))) x δ _
    (fun y c => by
      show (Tensor.sqrt y) c = _
      exact Tensor.sqrt_apply y c)
    (fun c => by exact Real.hasDerivAt_sqrt (hx c))
    (fun c => by
      show (Tensor.zipWith _ x δ) c = _
      rw [Tensor.zipWith_apply]
      show δ c / (((2 : ℕ) : ℝ) * |√(x c)|) = 1 / (2 * √(x c)) * δ c
      rw [abs_of_nonneg (Real.sqrt_nonneg _), Nat.cast_ofNat]
      ring)

/-- At either policy, where no entry is zero, `Op.sqrt` has the slope map of `1 / (2 √x)` as
derivative, zero below zero where both real forwards vanish since Mathlib sets `√x = 0` for
`x ≤ 0`, and its stored backward is the adjoint of the derivative. This is the exact set, since at
zero the root has no derivative. -/
@[op_cert TorchLean.Op.sqrt derivative]
theorem sqrt_policy_backward_eq_adjoint (policy : Tensor.SqrtPolicy) (x δ : Tensor ℝ s)
    (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.sqrt (s := s) policy).rule? (α := ℝ) |>.get
          (by cases policy <;> rfl)).forward (y, ())).1)
        (Tensor.slopeCLM fun c => 1 / (2 * √(x c))) x ∧
      (((Op.sqrt (s := s) policy).rule? (α := ℝ) |>.get (by cases policy <;> rfl)).backward
          (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.sqrt (s := s) policy).rule? (α := ℝ) |>.get
          (by cases policy <;> rfl)).forward (y, ())).1) x).adjoint δ := by
  cases policy
  · exact sqrt_backward_eq_adjoint x δ hx
  have hmax : (fun z : ℝ => √(Max.max z 0)) = Real.sqrt := funext fun z => by
    rcases le_total z 0 with h | h
    · rw [max_eq_right h, Real.sqrt_zero, Real.sqrt_eq_zero_of_nonpos h]
    · rw [max_eq_left h]
  refine pointwise_backward_eq_adjoint _ (fun _ z => √(Max.max z 0)) (fun c => 1 / (2 * √(x c)))
    x δ _ (fun y c => ?_) (fun c => ?_) (fun c => ?_)
  · show (Tensor.sqrt y .clampNegative) c = _
    exact Tensor.sqrt_clampNegative_apply y c
  · show HasDerivAt (fun z : ℝ => √(Max.max z 0)) _ _
    rw [hmax]
    exact Real.hasDerivAt_sqrt (hx c)
  · show (Tensor.zipWith _ x δ) c = _
    rw [Tensor.zipWith_apply]
    show (if x c > 0 then _ else _) = _
    split_ifs with h
    · show δ c / (((2 : ℕ) : ℝ) * √(x c)) = _
      rw [Nat.cast_ofNat]
      ring
    · rw [Real.sqrt_eq_zero_of_nonpos (not_lt.mp h), mul_zero, div_zero, zero_mul]

/-- For positive entries, `sqrt .clampNegative` has its slope map as derivative, and its pullback
is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sqrt derivative]
theorem sqrt_clampNegative_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, 0 < x c) :
    HasFDerivAt (fun y => (((Op.sqrt (s := s) .clampNegative).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 1 / (2 * √(x c))) x ∧
      (((Op.sqrt (s := s) .clampNegative).rule? (α := ℝ) |>.get rfl).backward (x, ())
          (δ, ())).1 =
        (fderiv ℝ (fun y =>
          (((Op.sqrt (s := s) .clampNegative).rule? (α := ℝ) |>.get rfl).forward (y, ())).1)
            x).adjoint δ :=
  sqrt_policy_backward_eq_adjoint .clampNegative x δ fun c => (hx c).ne'

/-- Above one, `acosh` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.acosh derivative]
theorem acosh_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, 1 < x c) :
    HasFDerivAt (fun y => (((Op.acosh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (√(x c ^ 2 - 1))⁻¹) x ∧
      (((Op.acosh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.acosh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.arcosh) (fun c => (√(x c ^ 2 - 1))⁻¹) x δ _
    (fun y c => by
      show (Tensor.acosh y) c = _
      simp only [Tensor.acosh, Tensor.map_apply]; rfl)
    (fun c => (Tensor.acoshBackward_real x δ c (hx c)).1)
    (fun c => (Tensor.acoshBackward_real x δ c (hx c)).2)

/-- On `(-1, 1)`, `atanh` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.atanh derivative]
theorem atanh_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, |x c| < 1) :
    HasFDerivAt (fun y => (((Op.atanh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (1 - x c ^ 2)⁻¹) x ∧
      (((Op.atanh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.atanh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.artanh) (fun c => (1 - x c ^ 2)⁻¹) x δ _
    (fun y c => by show (Tensor.atanh y) c = _; exact Tensor.atanh_apply y c)
    (fun c => hasDerivAt_artanh (hx c))
    (fun c => by
      show (Tensor.atanhBackward x δ) c = _
      simp only [Tensor.atanhBackward, Tensor.zipWith_apply]
      show δ c / ((1 - x c) * (1 + x c)) = _
      rw [div_eq_inv_mul, show (1 - x c) * (1 + x c) = 1 - x c ^ 2 by ring])

/-- Away from `-1` and `1`, `asin` has its slope map as derivative, and its pullback is the adjoint
of the derivative. Outside `[-1, 1]` the real `arcsin` is constant and the slope is zero. -/
@[op_cert TorchLean.Op.asin derivative]
theorem asin_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ -1 ∧ x c ≠ 1) :
    HasFDerivAt (fun y => (((Op.asin (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 1 / √(1 - x c ^ 2)) x ∧
      (((Op.asin (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.asin (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.arcsin) (fun c => 1 / √(1 - x c ^ 2)) x δ _
    (fun y c => by show (Tensor.asin y) c = _; exact Tensor.asin_apply y c)
    (fun c => Real.hasDerivAt_arcsin (hx c).1 (hx c).2)
    (fun c => by
      show (Tensor.asinBackward x δ) c = _
      simp only [Tensor.asinBackward, Tensor.zipWith_apply]
      show δ c / √((1 - x c) * (1 + x c)) = _
      rw [show (1 - x c) * (1 + x c) = 1 - x c ^ 2 by ring]
      ring)

/-- Away from `-1` and `1`, `acos` has its slope map as derivative, and its pullback is the adjoint
of the derivative. Outside `[-1, 1]` the real `arccos` is constant and the slope is zero. -/
@[op_cert TorchLean.Op.acos derivative]
theorem acos_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ -1 ∧ x c ≠ 1) :
    HasFDerivAt (fun y => (((Op.acos (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -(1 / √(1 - x c ^ 2))) x ∧
      (((Op.acos (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.acos (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.arccos) (fun c => -(1 / √(1 - x c ^ 2))) x δ _
    (fun y c => by show (Tensor.acos y) c = _; exact Tensor.acos_apply y c)
    (fun c => Real.hasDerivAt_arccos (hx c).1 (hx c).2)
    (fun c => by
      show (Tensor.acosBackward x δ) c = _
      simp only [Tensor.acosBackward, Tensor.zipWith_apply]
      show -(δ c / √((1 - x c) * (1 + x c))) = _
      rw [show (1 - x c) * (1 + x c) = 1 - x c ^ 2 by ring]
      ring)

/-- Where the cosine is nonzero, `tan` has its slope map as derivative, and its pullback is the
adjoint of the derivative. -/
@[op_cert TorchLean.Op.tan derivative]
theorem tan_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, Real.cos (x c) ≠ 0) :
    HasFDerivAt (fun y => (((Op.tan (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 1 / Real.cos (x c) ^ 2) x ∧
      (((Op.tan (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.tan (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.tan) (fun c => 1 / Real.cos (x c) ^ 2) x δ _
    (fun y c => by
      show (Tensor.tan y) c = _
      simp only [Tensor.tan, Tensor.map_apply]; rfl)
    (fun c => (Tensor.tanBackward_real x δ c (hx c)).1)
    (fun c => (Tensor.tanBackward_real x δ c (hx c)).2)

/-- Away from zero, `abs` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.abs derivative]
theorem abs_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.abs (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Real.sign (x c)) x ∧
      (((Op.abs (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.abs (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => |z|) (fun c => Real.sign (x c)) x δ _
    (fun y c => by
      show (Tensor.abs y) c = _
      simp only [Tensor.abs, Tensor.map_apply]; rfl)
    (fun c => by
      show HasDerivAt (fun z => |z|) (Real.sign (x c)) (x c)
      rcases (hx c).lt_or_gt with h | h
      · rw [Real.sign_of_neg h]; exact hasDerivAt_abs_neg h
      · rw [Real.sign_of_pos h]; exact hasDerivAt_abs_pos h)
    (fun c => by
      show (Tensor.sign x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.sign_apply, Context.sign_real])

/-- Away from zero, `relu` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.relu derivative]
theorem relu_backward_eq_adjoint (x δ : Tensor ℝ s) (hx : ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.relu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Activation.reluDeriv (x c)) x ∧
      (((Op.relu (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.relu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Activation.relu)
    (fun c => Activation.reluDeriv (x c)) x δ _
    (fun y c => by
      show (Tensor.map Activation.relu y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_relu (x c) (hx c))
    (fun c => by
      show (Tensor.map Activation.reluDeriv x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where the coefficient is one or no entry is zero, `leakyReLU` has its slope map as derivative,
and its pullback is the adjoint of the derivative. This is the exact set: at a zero entry the
one-sided slopes are the coefficient and one. -/
@[op_cert Op.leakyReLU derivative 0]
theorem leakyReLU_backward_eq_adjoint (x δ : Tensor ℝ s) (slope : Tensor ℝ [])
    (h : slope.item = 1 ∨ ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.leakyReLU (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, slope, ())).1)
        (Tensor.slopeCLM fun c => Activation.leakyReLUDeriv (x c) slope.item) x ∧
      (((Op.leakyReLU (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, slope, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.leakyReLU (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, slope, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => Activation.leakyReLU y slope.item)
    (fun c => Activation.leakyReLUDeriv (x c) slope.item) x δ _
    (fun y c => by
      show (Tensor.map (fun z => Activation.leakyReLU z slope.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => h.elim (fun h1 => by rw [h1]; exact Activation.hasDerivAt_leakyReLU_one (x c))
      fun hx => Activation.hasDerivAt_leakyReLU slope.item (hx c))
    (fun c => by
      show (Tensor.map (fun z => Activation.leakyReLUDeriv z slope.item) x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where the one-sided slopes at 0 agree or no entry is zero, `elu` has its slope map as
derivative, the scalars fixed, and its pullback is the adjoint of the derivative. This is the exact
set: at a zero entry the one-sided slopes are `alpha * scale * inputScale` and `scale`. -/
@[op_cert TorchLean.Op.elu derivative 0]
theorem elu_backward_eq_adjoint (x δ : Tensor ℝ s) (alpha scale inputScale : Tensor ℝ [])
    (h : alpha.item * scale.item * inputScale.item = scale.item ∨ ∀ c, x c ≠ 0) :
    HasFDerivAt (fun y => (((Op.elu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, alpha, scale, inputScale, ())).1)
        (Tensor.slopeCLM fun c =>
            Activation.eluDeriv (x c) alpha.item scale.item inputScale.item) x ∧
      (((Op.elu (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, alpha, scale, inputScale, ())
          (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.elu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, alpha, scale, inputScale, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _
    (fun _ y => Activation.elu y alpha.item scale.item inputScale.item)
    (fun c => Activation.eluDeriv (x c) alpha.item scale.item inputScale.item) x δ _
    (fun y c => by
      show (Tensor.map (fun z => Activation.elu z alpha.item scale.item inputScale.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_elu (x c) _ _ _ (h.symm.imp (· c) id))
    (fun c => by
      show (Tensor.map (fun z => Activation.eluDeriv z alpha.item scale.item inputScale.item) x *
        δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where no entry of `softplus x + ε` is zero, `safeLogSoftplus` has its slope map as derivative,
epsilon fixed, and its pullback is the adjoint of the derivative. This is the exact set, since at a
zero of `softplus x + ε` the logarithm is not continuous. -/
@[op_cert TorchLean.Op.safeLogSoftplus derivative 0]
theorem safeLogSoftplus_backward_eq_adjoint (x δ : Tensor ℝ s) (epsilon : Tensor ℝ [])
    (h : ∀ c, Activation.softplus (x c) + epsilon.item ≠ 0) :
    HasFDerivAt (fun y => (((Op.safeLogSoftplus (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, epsilon, ())).1)
        (Tensor.slopeCLM fun c => Activation.safeLogSoftplusDeriv (x c) epsilon.item) x ∧
      (((Op.safeLogSoftplus (s := s)).rule? (α := ℝ) |>.get rfl).backward
          (x, epsilon, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.safeLogSoftplus (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, epsilon, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => Activation.safeLogSoftplus y epsilon.item)
    (fun c => Activation.safeLogSoftplusDeriv (x c) epsilon.item) x δ _
    (fun y c => by
      show (Tensor.map (fun z => Activation.safeLogSoftplus z epsilon.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_safeLogSoftplus_of_ne_zero (x c) epsilon.item (h c))
    (fun c => by
      show (Tensor.map (fun z => Activation.safeLogSoftplusDeriv z epsilon.item) x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where no entry of `x * x + ε` is zero, `smoothAbs` has its slope map as derivative, epsilon
fixed, and its pullback is the adjoint of the derivative. This is the exact set, since at a zero
of `x * x + ε` the real forward `√(x * x + ε)` has no derivative. -/
@[op_cert TorchLean.Op.smoothAbs derivative 0]
theorem smoothAbs_backward_eq_adjoint (x δ : Tensor ℝ s) (epsilon : Tensor ℝ [])
    (h : ∀ c, x c * x c + epsilon.item ≠ 0) :
    HasFDerivAt (fun y => (((Op.smoothAbs (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, epsilon, ())).1)
        (Tensor.slopeCLM fun c => Activation.smoothAbsDeriv (x c) epsilon.item) x ∧
      (((Op.smoothAbs (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, epsilon, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.smoothAbs (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, epsilon, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => Activation.smoothAbs y epsilon.item)
    (fun c => Activation.smoothAbsDeriv (x c) epsilon.item) x δ _
    (fun y c => by
      show (Tensor.map (fun z => Activation.smoothAbs z epsilon.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_smoothAbs_of_ne_zero (x c) epsilon.item (h c))
    (fun c => by
      show (Tensor.map (fun z => Activation.smoothAbsDeriv z epsilon.item) x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- `softplus` at its smooth tail has its slope map as derivative, `beta` fixed, and its pullback is
the adjoint of the derivative, at every `beta`: at `beta = 0` the forward is the constant `0` and
the pullback is `0`. -/
@[op_cert TorchLean.Op.softplus derivative 0]
theorem softplus_backward_eq_adjoint (x δ : Tensor ℝ s) (beta : Tensor ℝ []) :
    HasFDerivAt (fun y => (((Op.softplus (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, beta, ())).1)
        (Tensor.slopeCLM fun c => Activation.softplusWithDeriv (x c) beta.item) x ∧
      (((Op.softplus (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, beta, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.softplus (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, beta, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => Activation.softplusWith y beta.item)
    (fun c => Activation.softplusWithDeriv (x c) beta.item) x δ _
    (fun y c => by
      show (Tensor.map (Activation.softplusWith · beta.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_softplusWith (x c) beta.item)
    (fun c => by
      show (Tensor.map (Activation.softplusWithDeriv · beta.item) x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where `beta = 0` or no entry has `x * beta` at the threshold, `softplus` at its linear tail has
its slope map as derivative, `beta` and the threshold fixed, and its pullback is the adjoint of the
derivative. This is the exact set: at `x * beta = threshold` with `beta ≠ 0` the forward jumps. At
`beta = 0` the forward is `x` at every entry or the constant `0`, as `0` is above the threshold or
not, and the pullback is `g` or `0`. -/
@[op_cert TorchLean.Op.softplus derivative 0]
theorem softplus_linear_backward_eq_adjoint (x δ : Tensor ℝ s) (beta threshold : Tensor ℝ [])
    (h : ∀ c, beta.item ≠ 0 → x c * beta.item ≠ threshold.item) :
    HasFDerivAt (fun y => (((Op.softplus (s := s) .linear).rule? (α := ℝ) |>.get rfl).forward
          (y, beta, threshold, ())).1)
        (Tensor.slopeCLM fun c =>
          Activation.softplusThresholdDeriv (x c) beta.item threshold.item) x ∧
      (((Op.softplus (s := s) .linear).rule? (α := ℝ) |>.get rfl).backward
          (x, beta, threshold, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.softplus (s := s) .linear).rule? (α := ℝ) |>.get rfl).forward
          (y, beta, threshold, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _
    (fun _ y => Activation.softplusThreshold y beta.item threshold.item)
    (fun c => Activation.softplusThresholdDeriv (x c) beta.item threshold.item) x δ _
    (fun y c => by
      show (Tensor.map (Activation.softplusThreshold · beta.item threshold.item) y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_softplusThreshold (x c) beta.item threshold.item (h c))
    (fun c => by
      show (Tensor.map (Activation.softplusThresholdDeriv · beta.item threshold.item) x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- Where `x + ε` is nonzero, with `ε` the default epsilon, `safeInv` has its slope map as
derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.safeInv derivative]
theorem safeInv_backward_eq_adjoint (x δ : Tensor ℝ s)
    (hx : ∀ c, x c + Algebraic.defaultEpsilon ≠ 0) :
    HasFDerivAt (fun y => (((Op.safeInv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -((x c + Algebraic.defaultEpsilon) ^ 2)⁻¹) x ∧
      (((Op.safeInv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.safeInv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => 1 / (z + Algebraic.defaultEpsilon))
    (fun c => -((x c + Algebraic.defaultEpsilon) ^ 2)⁻¹) x δ _
    (fun y c => by
      show (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon))
        (Tensor.full s (1 : ℝ)) y) c = _
      simp only [Tensor.zipWith_apply, Tensor.full_apply])
    (fun c => by
      have h : HasDerivAt (fun z => (z + Algebraic.defaultEpsilon)⁻¹)
          (-1 / (x c + Algebraic.defaultEpsilon) ^ 2) (x c) :=
        ((hasDerivAt_id' (x c)).add_const Algebraic.defaultEpsilon).inv (hx c)
      exact (h.congr_deriv (by ring)).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun z => one_div _))
    (fun c => by
      show ((Tensor.neg δ / Tensor.map (fun y : ℝ => y + Algebraic.defaultEpsilon) x) /
        Tensor.map (fun y : ℝ => y + Algebraic.defaultEpsilon) x : Tensor ℝ s) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply, Tensor.neg, Tensor.map_apply]
      field_simp)

/-- Away from both bounds, or at every input for bounds with `hi ≤ lo` where the forward is the
constant `hi`, `clamp` has its slope map as derivative, the bounds fixed, and its pullback is the
adjoint of the derivative. This is the exact set: for `lo < hi` the one-sided slopes at either
bound are zero and one. -/
@[op_cert TorchLean.Op.clamp derivative 0]
theorem clamp_backward_eq_adjoint (x δ : Tensor ℝ s) (lo hi : Tensor ℝ [])
    (h : hi.item ≤ lo.item ∨ ∀ c, x c ≠ lo.item ∧ x c ≠ hi.item) :
    HasFDerivAt (fun y => (((Op.clamp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, lo, hi, ())).1)
        (Tensor.slopeCLM fun c => if lo.item < x c ∧ x c < hi.item then 1 else 0) x ∧
      (((Op.clamp (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, lo, hi, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.clamp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, lo, hi, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Min.min hi.item (Max.max lo.item z))
    (fun c => if lo.item < x c ∧ x c < hi.item then 1 else 0) x δ _
    (fun y c => by
      show (Tensor.clampSelect y (Tensor.full s lo.item) (Tensor.full s hi.item)) c = _
      have h : Context.clamp (y c) lo.item hi.item = Min.min hi.item (Max.max lo.item (y c)) := by
        rw [Context.clamp_real, max_comm, min_comm]
      rw [Tensor.clampSelect_of_none (α := ℝ) rfl]
      simp only [Tensor.clamp_apply, Tensor.full_apply, h])
    (fun c => h.elim
      (fun hle => by
        rw [ite_eq_right fun h' => (h'.1.trans h'.2).not_ge hle]
        exact (hasDerivAt_const (x c) hi.item).congr_of_eventuallyEq
          (Filter.Eventually.of_forall fun z => min_eq_left (hle.trans (le_max_left _ z))))
      fun hx => hasDerivAt_clamp (hx c).1 (hx c).2)
    (fun c => by
      show (Tensor.clampDerivative x (Tensor.full s lo.item) (Tensor.full s hi.item) * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.clampDerivative_apply,
        Tensor.full_apply])

end TorchLean.Op

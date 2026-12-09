/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic

/-!
# Derivative certificates of the pointwise operators without a domain condition

`exp`, `exp2`, `expm1`, `sin`, `cos`, `neg`, `square`, `sinh`, `cosh`, `sigmoid`, `tanh`, `silu`,
the tanh and the exact `gelu`, `asinh`, `atan`, `erf`, `scale` and `nanToNum` have their slope maps
as derivatives at every input, with a frozen coefficient or replacement value held fixed, and their
pullbacks are the adjoints of the derivatives (`pointwise_backward_eq_adjoint`). Each is registered
with `op_cert` at every shape.
`TorchLean.NN.Op.Pointwise.Basic` lists all the certificates of the pointwise operators.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

/-- `exp` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.exp derivative]
theorem exp_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.exp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Real.exp (x c)) x ∧
      (((Op.exp (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.exp (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.exp) (fun c => Real.exp (x c)) x δ _
    (fun y c => by
      show (Tensor.exp y) c = _; simp only [Tensor.exp, Tensor.map_apply]; rfl)
    (fun c => Real.hasDerivAt_exp (x c))
    (fun c => by
      show (Tensor.zipWith Context.expMul x δ) c = _
      simp only [Tensor.zipWith_apply]; rfl)

/-- `sin` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sin derivative]
theorem sin_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.sin (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Real.cos (x c)) x ∧
      (((Op.sin (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.sin (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.sin) (fun c => Real.cos (x c)) x δ _
    (fun y c => by
      show (Tensor.sin y) c = _; simp only [Tensor.sin, Tensor.map_apply]; rfl)
    (fun c => Real.hasDerivAt_sin (x c))
    (fun c => by
      show (Tensor.cos x * δ) c = _
      simp only [Tensor.cos, Tensor.mul_def, Tensor.zipWith_apply,
        Tensor.map_apply]; rfl)

/-- `cos` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.cos derivative]
theorem cos_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.cos (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => -Real.sin (x c)) x ∧
      (((Op.cos (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.cos (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.cos) (fun c => -Real.sin (x c)) x δ _
    (fun y c => by
      show (Tensor.cos y) c = _; simp only [Tensor.cos, Tensor.map_apply]; rfl)
    (fun c => Real.hasDerivAt_cos (x c))
    (fun c => by
      show (Tensor.neg (Tensor.sin x) * δ) c = _
      simp only [Tensor.neg, Tensor.sin, Tensor.mul_def, Tensor.zipWith_apply,
        Tensor.map_apply]; rfl)

/-- `neg` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.neg derivative]
theorem neg_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.neg (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun _ => -1) x ∧
      (((Op.neg (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.neg (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Neg.neg) (fun _ => -1) x δ _
    (fun y c => by
      show (Tensor.neg y) c = _; simp only [Tensor.neg, Tensor.map_apply])
    (fun c => hasDerivAt_neg (x c))
    (fun c => by
      show (Tensor.neg δ) c = _
      simp only [Tensor.neg, Tensor.map_apply]; ring)

/-- `square` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.square derivative]
theorem square_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.square (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 2 * x c) x ∧
      (((Op.square (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.square (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => y * y) (fun c => 2 * x c) x δ _
    (fun y c => by
      show (Tensor.square y) c = _
      simp only [Tensor.square, Tensor.map_apply])
    (fun c => hasDerivAt_mul_self (x c))
    (fun c => Tensor.squareBackward_real x δ c)

/-- `sinh` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sinh derivative]
theorem sinh_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.sinh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => MathFunctions.cosh (x c)) x ∧
      (((Op.sinh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.sinh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => MathFunctions.sinh)
    (fun c => MathFunctions.cosh (x c)) x δ _
    (fun y c => by
      show (Tensor.sinh y) c = _; simp only [Tensor.sinh, Tensor.map_apply])
    (fun c => Real.hasDerivAt_sinh (x c))
    (fun c => by
      show (Tensor.map MathFunctions.cosh x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- `cosh` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.cosh derivative]
theorem cosh_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.cosh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => MathFunctions.sinh (x c)) x ∧
      (((Op.cosh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.cosh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => MathFunctions.cosh)
    (fun c => MathFunctions.sinh (x c)) x δ _
    (fun y c => by
      show (Tensor.cosh y) c = _; simp only [Tensor.cosh, Tensor.map_apply])
    (fun c => Real.hasDerivAt_cosh (x c))
    (fun c => by
      show (Tensor.map MathFunctions.sinh x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- `sigmoid` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sigmoid derivative]
theorem sigmoid_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.sigmoid (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => TorchLean.Numeric.sigmoidDeriv (x c)) x ∧
      (((Op.sigmoid (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.sigmoid (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Context.sigmoid)
    (fun c => TorchLean.Numeric.sigmoidDeriv (x c)) x δ _
    (fun y c => by
      show (Tensor.map Context.sigmoid y) c = _
      simp only [Tensor.map_apply])
    (fun c => Context.hasDerivAt_sigmoid (x c))
    (fun c => by
      show (Tensor.sigmoidBackward x δ) c = _
      simp only [Tensor.sigmoidBackward, Tensor.zipWith_apply]
      rfl)

/-- `tanh` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.tanh derivative]
theorem tanh_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.tanh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => TorchLean.Numeric.tanhDeriv (x c)) x ∧
      (((Op.tanh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.tanh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => MathFunctions.tanh)
    (fun c => TorchLean.Numeric.tanhDeriv (x c)) x δ _
    (fun y c => by
      show (Tensor.map MathFunctions.tanh y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_tanh (x c))
    (fun c => by
      show (Tensor.tanhBackward x δ) c = _
      simp only [Tensor.tanhBackward, Tensor.zipWith_apply]
      rfl)

/-- `silu` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.silu derivative]
theorem silu_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.silu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Activation.siluDeriv (x c)) x ∧
      (((Op.silu (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.silu (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Activation.silu)
    (fun c => Activation.siluDeriv (x c)) x δ _
    (fun y c => by
      show (Tensor.map Activation.silu y) c = _
      simp only [Tensor.map_apply])
    (fun c => Activation.hasDerivAt_silu (x c))
    (fun c => by
      show (Tensor.map Activation.siluDeriv x * δ) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply])

/-- The tanh approximation of `gelu` has its slope map as derivative, and its pullback is the
adjoint of the derivative. -/
@[op_cert TorchLean.Op.gelu derivative]
theorem gelu_tanh_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.gelu (s := s) .tanh).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Activation.geluTanhDeriv (x c)) x ∧
      (((Op.gelu (s := s) .tanh).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.gelu (s := s) .tanh).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Activation.geluTanh)
    (fun c => Activation.geluTanhDeriv (x c)) x δ _
    (fun y c => by
      show (Tensor.gelu y .tanh) c = _
      simp only [Tensor.gelu, Tensor.map_apply, GELUApproximation.Formula.value])
    (fun c => Activation.hasDerivAt_geluTanh (x c))
    (fun c => by
      show (Tensor.geluBackward x δ .tanh) c = _
      simp only [Tensor.geluBackward, Tensor.zipWith_apply, GELUApproximation.Formula.pullback])

/-- The exact `gelu` has its slope map as derivative, and its pullback is the adjoint of the
derivative. -/
@[op_cert TorchLean.Op.gelu derivative]
theorem gelu_none_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.gelu (s := s) .none).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c =>
          (1 + TorchLean.erf (x c / √2)) / 2 + x c *
              Real.exp (-x c ^ 2 / 2) / √(2 * Real.pi)) x ∧
      (((Op.gelu (s := s) .none).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.gelu (s := s) .none).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ := by
  have hhalf : ((1 / 2 : ℚ) : ℝ) = 1 / 2 := by norm_num
  have hroot : √(1 / 2 : ℝ) = (√2)⁻¹ := by rw [one_div, Real.sqrt_inv]
  refine pointwise_backward_eq_adjoint _
      (fun _ z => z / 2 * (1 + TorchLean.erf (z / √2)))
    (fun c => (1 + TorchLean.erf (x c / √2)) / 2 + x c *
        Real.exp (-x c ^ 2 / 2) / √(2 * Real.pi))
    x δ _ (fun y c => ?_) (fun c => hasDerivAt_geluErf (x c)) (fun c => ?_)
  · show (Tensor.gelu y) c = _
    simp only [Tensor.gelu, Tensor.map_apply, GELUApproximation.Formula.value, Context.geluErf,
      Context.isInf_real, Bool.false_eq_true, ↓reduceIte]
    show y c * ((1 / 2 : ℚ) : ℝ) * (1 + TorchLean.erf (y c * √((1 / 2 : ℚ) : ℝ))) =
      y c / 2 * (1 + TorchLean.erf (y c / √2))
    rw [hhalf, hroot, ← div_eq_mul_inv]
    ring
  · show (Tensor.geluBackward x δ) c = _
    simp only [Tensor.geluBackward, Tensor.zipWith_apply, GELUApproximation.Formula.pullback,
      Context.isInf_real, Bool.false_eq_true, ↓reduceIte]
    show δ c *
        (((1 / 2 : ℚ) : ℝ) * (1 + TorchLean.erf (x c * √((1 / 2 : ℚ) : ℝ))) +
      x c * ((1 + 1) / √Real.pi * √((1 / 2 : ℚ) : ℝ) * ((1 / 2 : ℚ) : ℝ) *
        Real.exp (x c * x c * -((1 / 2 : ℚ) : ℝ)))) = _
    have h2 : (√2 : ℝ) ≠ 0 := by positivity
    have hpi : √Real.pi ≠ 0 := (Real.sqrt_pos.mpr Real.pi_pos).ne'
    rw [hhalf, show x c * √(1 / 2 : ℝ) = x c / √2 by rw [hroot, div_eq_mul_inv], hroot,
      show x c * x c * -(1 / 2 : ℝ) = -x c ^ 2 / 2 by ring,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2) Real.pi]
    field_simp
    ring

/-- `asinh` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.asinh derivative]
theorem asinh_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.asinh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (√(1 + x c ^ 2))⁻¹) x ∧
      (((Op.asinh (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.asinh (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.arsinh) (fun c => (√(1 + x c ^ 2))⁻¹) x δ _
    (fun y c => by
      show (Tensor.asinh y) c = _
      simp only [Tensor.asinh, Tensor.map_apply]; rfl)
    (fun c => (Tensor.asinhBackward_real x δ c).1)
    (fun c => (Tensor.asinhBackward_real x δ c).2)

/-- `erf` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.erf derivative]
theorem erf_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.erf (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => 2 / √Real.pi * Real.exp (-x c ^ 2)) x ∧
      (((Op.erf (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.erf (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => TorchLean.erf)
    (fun c => 2 / √Real.pi * Real.exp (-x c ^ 2)) x δ _
    (fun y c => by
      show (Tensor.erf y) c = _
      simp only [Tensor.erf, Tensor.map_apply]; rfl)
    (fun c => (Tensor.erfBackward_real x δ c).1)
    (fun c => (Tensor.erfBackward_real x δ c).2)

/-- `exp2` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.exp2 derivative]
theorem exp2_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.exp2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (2 : ℝ) ^ x c * Real.log 2) x ∧
      (((Op.exp2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.exp2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => (2 : ℝ) ^ z)
    (fun c => (2 : ℝ) ^ x c * Real.log 2) x δ _
    (fun y c => by show (Tensor.exp2 y) c = _; exact Tensor.exp2_apply y c)
    (fun c => (Real.hasStrictDerivAt_const_rpow (by norm_num) (x c)).hasDerivAt)
    (fun c => by
      show (Tensor.exp2Backward x δ) c = _
      simp only [Tensor.exp2Backward, Tensor.zipWith_apply]
      show δ c * (2 : ℝ) ^ x c * Real.log (1 + 1) = _
      rw [one_add_one_eq_two]
      ring)

/-- `expm1` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.expm1 derivative]
theorem expm1_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.expm1 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => Real.exp (x c)) x ∧
      (((Op.expm1 (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.expm1 (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Real.exp z - 1) (fun c => Real.exp (x c)) x δ _
    (fun y c => by
      show (Tensor.expm1 y) c = _
      rw [Tensor.expm1_apply]
      exact Context.expm1_eq_exp_sub_one (y c))
    (fun c => (Real.hasDerivAt_exp (x c)).sub_const 1)
    (fun c => by
      show (Tensor.zipWith Context.expMul x δ) c = _
      simp only [Tensor.zipWith_apply]; rfl)

/-- `atan` has its slope map as derivative, and its pullback is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.atan derivative]
theorem atan_backward_eq_adjoint (x δ : Tensor ℝ s) :
    HasFDerivAt (fun y => (((Op.atan (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1)
        (Tensor.slopeCLM fun c => (1 + x c ^ 2)⁻¹) x ∧
      (((Op.atan (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.atan (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ => Real.arctan) (fun c => (1 + x c ^ 2)⁻¹) x δ _
    (fun y c => by show (Tensor.atan y) c = _; exact Tensor.atan_apply y c)
    (fun c => Real.hasDerivAt_arctan' (x c))
    (fun c => by
      show (Tensor.atanBackward x δ) c = _
      simp only [Tensor.atanBackward, Tensor.zipWith_apply]
      show (if x c * x c + 1 - (x c * x c + 1) == 0 then δ c / (x c * x c + 1)
        else δ c / x c / x c) = _
      rw [ite_eq_left (by simp)]
      ring)

/-- With its coefficient fixed, `scale` has its slope map as derivative, and its pullback is the
adjoint of the derivative. -/
@[op_cert TorchLean.Op.scale derivative 0]
theorem scale_backward_eq_adjoint (x δ : Tensor ℝ s) (coefficient : Tensor ℝ []) :
    HasFDerivAt (fun y => (((Op.scale (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, coefficient, ())).1)
        (Tensor.slopeCLM fun _ => coefficient.item) x ∧
      (((Op.scale (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, coefficient, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.scale (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, coefficient, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ y => y * coefficient.item) (fun _ => coefficient.item)
    x δ _
    (fun y c => by
      show (Tensor.scale y coefficient.item) c = _
      simp only [Tensor.scale, Tensor.map_apply])
    (fun c => hasDerivAt_mul_const coefficient.item)
    (fun c => by
      show (Tensor.scale δ coefficient.item) c = _
      simp only [Tensor.scale, Tensor.map_apply]; ring)

/-- With its replacement values fixed, `nanToNum` has its slope map as derivative, and its pullback
is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.nanToNum derivative 0]
theorem nanToNum_backward_eq_adjoint (x δ : Tensor ℝ s) (nan posinf neginf : Tensor ℝ []) :
    HasFDerivAt (fun y => (((Op.nanToNum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, nan, posinf, neginf, ())).1)
        (Tensor.slopeCLM fun _ => 1) x ∧
      (((Op.nanToNum (s := s)).rule? (α := ℝ) |>.get rfl).backward
          (x, nan, posinf, neginf, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.nanToNum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, nan, posinf, neginf, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => z) (fun _ => 1) x δ _
    (fun y c => by
      show (Tensor.nanToNum y nan.item posinf.item neginf.item) c = _
      rw [Tensor.nanToNum_apply, Context.nanToNum_real])
    (fun c => hasDerivAt_id' (x c))
    (fun c => by
      show (Tensor.nanToNumBackward x δ) c = _
      simp [Tensor.nanToNumBackward])

end TorchLean.Op

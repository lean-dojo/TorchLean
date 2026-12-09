/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Everywhere
public import TorchLean.NN.Op.Pointwise.Domain
public import TorchLean.NN.Op.Pointwise.Binary
public import TorchLean.NN.Op.Pointwise.ForwardMode
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# Derivative of `pow`

We prove that the stored backward of `Op.pow` at the default element, the entrywise power rule
`(if e c = 0 then 0 else e c * x c ^ (e c - 1)) * δ c`, is the adjoint of the Fréchet derivative
of the real forward `x ↦ x ^ e` in the base `x`, for a frozen exponent tensor `e`. Over the reals
the power is Mathlib's `Real.rpow`, and `Numeric.powBackwardBase` takes its ordinary branch, since
the real dictionary is not a supported quotient carrier
(`TorchLean.Numeric.QuotientArithmetic.supported_real`). The certificate holds on the exact set
where at every entry the base is nonzero, the exponent is zero or the exponent is at least one. We
prove it from `Real.hasDerivAt_rpow_const` and `TorchLean.Op.pointwise_backward_eq_adjoint`.

Off that set a base entry is zero and its exponent `e` lies in `(0, 1)`, where `y ↦ y ^ e` has an
infinite right derivative, or below zero, where `y ^ e` is unbounded near zero. These points are
singularities and not kinks, so no `convention` certificate records the stored value there, which
over the reals is zero since `0 ^ (e - 1) = 0` for `e ≠ 1`, and in a binary format an infinity,
or a NaN where the cotangent is zero.
At a negative base and a non-integer exponent the real model is Mathlib's
`x ^ e = exp (log x * e) * cos (e * π)`, where the float operator returns a NaN.

With a live exponent the stored pair, the power rule in the base and `δ c * (x c ^ e c * log (x c))`
in the exponent (`Numeric.powerExponentBackward_real`), is the adjoint of the joint derivative of
`(x, e) ↦ x ^ e` where every base entry is positive, or negative with an integer exponent
(`Op.pow_live_backward_eq_adjoint`, from `Real.hasStrictFDerivAt_rpow_of_pos` and
`Real.hasStrictFDerivAt_rpow_of_neg`, whose term `exp (log x * e) * sin (e * π) * π` vanishes at
an integer `e`). This is not the exact set: at a zero base and an exponent above one the forward
is differentiable, with derivative zero, and both stored pullbacks are zero there.
-/

@[expose] public section

namespace TorchLean

namespace Numeric

/-- Over the reals, the power rule `powBackwardBase Algebraic.isZero x e g` is
`(if e = 0 then 0 else e * x ^ (e - 1)) * g`. -/
theorem powBackwardBase_real (x e g : ℝ) :
    powBackwardBase Algebraic.isZero x e g = (if e = 0 then 0 else e * x ^ (e - 1)) * g := by
  have hz : Algebraic.isZero e = (e == 0) := rfl
  simp only [powBackwardBase, QuotientArithmetic.supported_real, Bool.not_false, ↓reduceIte, hz,
    beq_iff_eq]

/-- Over the reals, the pullback `powerExponentBackward Algebraic.isZero x e y g` to the exponent
is `g * (y * log x)` at every base: where the guard selects zero the base is zero, and
`Real.log 0 = 0`. -/
theorem powerExponentBackward_real (x e y g : ℝ) :
    powerExponentBackward Algebraic.isZero x e y g = g * (y * Real.log x) := by
  have hz : Algebraic.isZero x = (x == 0) := rfl
  unfold powerExponentBackward
  split
  · next h =>
    rw [Bool.and_eq_true, hz, beq_iff_eq] at h
    rw [h.1]
    simp
  · simp only [QuotientArithmetic.supported_real, Bool.not_false, ↓reduceIte]
    rfl

end Numeric

namespace Op

variable {s : Shape}

/-- Where every entry has a nonzero base, a zero exponent or an exponent of at least one, the real
forward of `Op.pow` is differentiable in the base and its stored backward is the adjoint of the
derivative. This is the exact set: for `s = [1]` and the base `0`, `y ^ e` has an infinite right
derivative at `0` for `0 < e < 1` and is unbounded near `0` for `e < 0`. -/
@[op_cert TorchLean.Op.pow derivative 0]
theorem pow_backward_eq_adjoint (x e δ : Tensor ℝ s) (h : ∀ c, x c ≠ 0 ∨ e c = 0 ∨ 1 ≤ e c) :
    DifferentiableAt ℝ (fun y => (((Op.pow (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, e, ())).1) x ∧
      (((Op.pow (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, e, ()) (δ, ())).1 =
        (fderiv ℝ (fun y => (((Op.pow (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (y, e, ())).1) x).adjoint δ := by
  have hd : ∀ c, HasDerivAt (fun y : ℝ => y ^ e c)
      (if e c = 0 then 0 else e c * x c ^ (e c - 1)) (x c) := fun c => by
    rcases eq_or_ne (e c) 0 with he | he
    · rw [ite_eq_left he, he]
      simp only [Real.rpow_zero]
      exact hasDerivAt_const (x c) 1
    · rw [ite_eq_right he]
      exact Real.hasDerivAt_rpow_const ((h c).imp_right fun h' => h'.resolve_left he)
  have hp := pointwise_backward_eq_adjoint _ (fun c y => y ^ e c)
    (fun c => if e c = 0 then 0 else e c * x c ^ (e c - 1)) x δ _
    (fun y c => Tensor.zipWith_apply _ y e c) hd
    (fun c => by
      show (Tensor.ofFlatFn fun index => Numeric.powBackwardBase Algebraic.isZero
        (Tensor.getFlat x index) (Tensor.getFlat e index)
        (Tensor.getFlat δ index)) c = _
      rw [Tensor.get_ofFlatFn]
      exact Numeric.powBackwardBase_real (x c) (e c) (δ c))
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- Where every base entry is positive, or negative with an integer exponent, the real forward of
`Op.pow` with a live exponent is differentiable in the base and the exponent, and its stored pair
of pullbacks is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.pow derivative 0 1]
theorem pow_live_backward_eq_adjoint (x e δ : Tensor ℝ s)
    (h : ∀ c, 0 < x c ∨ (x c < 0 ∧ ∃ n : ℤ, e c = n)) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.pow (s := s) .scalar .live).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (x, e)) ∧
    WithLp.toLp 2
        ((((Op.pow (s := s) .scalar .live).rule? (α := ℝ) |>.get rfl).backward (x, e, ())
          (δ, ())).1,
        (((Op.pow (s := s) .scalar .live).rule? (α := ℝ) |>.get rfl).backward (x, e, ())
          (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.pow (s := s) .scalar .live).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (x, e))).adjoint δ := by
  have hd : ∀ c, HasFDerivAt (fun q : ℝ × ℝ => q.1 ^ q.2)
      ((e c * x c ^ (e c - 1)) • ContinuousLinearMap.fst ℝ ℝ ℝ +
        (x c ^ e c * Real.log (x c)) • ContinuousLinearMap.snd ℝ ℝ ℝ) (x c, e c) := fun c => by
    rcases h c with hpos | ⟨hneg, n, hn⟩
    · exact (Real.hasStrictFDerivAt_rpow_of_pos (x c, e c) hpos).hasFDerivAt
    · have hs : Real.sin (e c * Real.pi) = 0 := by
        rw [hn]
        exact Real.sin_int_mul_pi n
      have h' := (Real.hasStrictFDerivAt_rpow_of_neg (x c, e c) hneg).hasFDerivAt
      dsimp only at h'
      simpa only [hs, mul_zero, zero_mul, sub_zero] using h'
  apply And.imp_left HasFDerivAt.differentiableAt
  refine pointwise₂_backward_eq_adjoint _ (fun _ q => q.1 ^ q.2)
    (fun c => e c * x c ^ (e c - 1)) (fun c => x c ^ e c * Real.log (x c)) x e δ _ _
    (fun p c => Tensor.zipWith_apply _ p.fst p.snd c) hd (fun c => ?_) (fun c => ?_)
  · show (Tensor.ofFlatFn fun index => Numeric.powBackwardBase Algebraic.isZero
      (Tensor.getFlat x index) (Tensor.getFlat e index) (Tensor.getFlat δ index)) c = _
    rw [Tensor.get_ofFlatFn]
    refine (Numeric.powBackwardBase_real (x c) (e c) (δ c)).trans ?_
    split_ifs with he
    · simp [he]
    · rfl
  · show (Tensor.ofFlatFn fun index => Numeric.powerExponentBackward Algebraic.isZero
      (Tensor.getFlat x index) (Tensor.getFlat e index)
      (Tensor.getFlat (Tensor.pow x e) index) (Tensor.getFlat δ index)) c = _
    rw [Tensor.get_ofFlatFn]
    refine (Numeric.powerExponentBackward_real (x c) (e c) (Tensor.pow x e c) (δ c)).trans ?_
    rw [Tensor.pow, Tensor.zipWith_apply, mul_comm]

end Op

end TorchLean

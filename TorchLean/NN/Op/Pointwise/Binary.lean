/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.Pointwise.Basic

/-!
# Derivative certificates of the binary pointwise operators

`add`, `sub` and `mul` everywhere and true `div` where every entry of the denominator is nonzero
have, on the L2 product of their two inputs, the sum of the slope maps of their partial slopes as
derivative, and their pairs of pullbacks are the adjoint (`pointwise₂_backward_eq_adjoint`). In one
input with the other fixed, true `div` in its first input for every denominator, `safeDiv` in its
first input (its divisor is a frozen port), and `maximum` and `minimum` in either input away from
ties have their slope maps as derivatives. Each is registered with `op_cert` at every shape.
-/

@[expose] public section

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

/-- `add` has the sum of the slope maps of its two inputs as derivative on their L2 product, and its
pair of pullbacks is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.add derivative]
theorem add_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) :
    HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.add (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        ((Tensor.slopeCLM fun _ => 1).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
          (Tensor.slopeCLM fun _ => 1).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
        (WithLp.toLp 2 (x, y)) ∧
      WithLp.toLp 2
          ((((Op.add (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
            (((Op.add (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
        (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.add (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
          (WithLp.toLp 2 (x, y))).adjoint δ :=
  pointwise₂_backward_eq_adjoint _ (fun _ q => q.1 + q.2) (fun _ => 1) (fun _ => 1) x y δ _ _
    (fun p c => by
      show (p.fst + p.snd) c = _
      simp only [Tensor.add_def, Tensor.zipWith_apply])
    (fun _ => (hasFDerivAt_fst.add hasFDerivAt_snd).congr_fderiv (by simp only [one_smul]))
    (fun c => (one_mul (δ c)).symm)
    (fun c => (one_mul (δ c)).symm)

/-- `sub` has the sum of the slope maps of its two inputs as derivative on their L2 product, and its
pair of pullbacks is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.sub derivative]
theorem sub_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) :
    HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.sub (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        ((Tensor.slopeCLM fun _ => 1).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
          (Tensor.slopeCLM fun _ => -1).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
        (WithLp.toLp 2 (x, y)) ∧
      WithLp.toLp 2
          ((((Op.sub (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
            (((Op.sub (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
        (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.sub (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
          (WithLp.toLp 2 (x, y))).adjoint δ :=
  pointwise₂_backward_eq_adjoint _ (fun _ q => q.1 - q.2) (fun _ => 1) (fun _ => -1) x y δ _ _
    (fun p c => by
      show (p.fst - p.snd) c = _
      simp only [Tensor.sub_def, Tensor.zipWith_apply])
    (fun _ => (hasFDerivAt_fst.sub hasFDerivAt_snd).congr_fderiv
      (ContinuousLinearMap.ext fun q => by
        simp only [IsSubApply.sub_apply, IsAddApply.add_apply, IsSMulApply.smul_apply,
          ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', smul_eq_mul]
        ring))
    (fun c => (one_mul (δ c)).symm)
    (fun c => by
      show (Tensor.neg δ) c = _
      simp only [Tensor.neg, Tensor.map_apply]
      ring)

/-- `mul` has the sum of the slope maps of its two inputs, each the other input, as derivative on
their L2 product, and its pair of pullbacks is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.mul derivative]
theorem mul_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) :
    HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.mul (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        ((Tensor.slopeCLM fun c => y c).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
          (Tensor.slopeCLM fun c => x c).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
        (WithLp.toLp 2 (x, y)) ∧
      WithLp.toLp 2
          ((((Op.mul (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
            (((Op.mul (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
        (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.mul (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
          (WithLp.toLp 2 (x, y))).adjoint δ :=
  pointwise₂_backward_eq_adjoint _ (fun _ q => q.1 * q.2) (fun c => y c) (fun c => x c) x y δ _ _
    (fun p c => by
      show (p.fst * p.snd) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply])
    (fun _ => (hasFDerivAt_fst.mul hasFDerivAt_snd).congr_fderiv (add_comm _ _))
    (fun c => by
      show (δ * y) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply]
      ring)
    (fun c => by
      show (δ * x) c = _
      simp only [Tensor.mul_def, Tensor.zipWith_apply]
      ring)

/-- Where every entry of the denominator is nonzero, true division (`div .none`) has the sum of
the slope maps of its two inputs as derivative on their L2 product, and its pair of pullbacks
is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.div derivative]
theorem div_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) (hy : ∀ c, y c ≠ 0) :
    HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        ((Tensor.slopeCLM fun c => (y c)⁻¹).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
          (Tensor.slopeCLM fun c => -(x c / y c ^ 2)).comp
            (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
        (WithLp.toLp 2 (x, y)) ∧
      WithLp.toLp 2
          ((((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
            (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
        (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
          (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
          (WithLp.toLp 2 (x, y))).adjoint δ :=
  pointwise₂_backward_eq_adjoint _ (fun _ q => q.1 / q.2) (fun c => (y c)⁻¹)
    (fun c => -(x c / y c ^ 2)) x y δ _ _
    (fun p c => by
      show (p.fst / p.snd) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply])
    (fun c => by
      have h := (hasFDerivAt_fst (𝕜 := ℝ) (p := (x c, y c))).mul
        ((hasDerivAt_inv (hy c)).comp_hasFDerivAt (x c, y c) (hasFDerivAt_snd (𝕜 := ℝ)))
      refine (h.congr_fderiv (ContinuousLinearMap.ext fun q => ?_)).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun q => div_eq_mul_inv _ _)
      simp only [IsAddApply.add_apply, IsSMulApply.smul_apply, ContinuousLinearMap.coe_fst',
        ContinuousLinearMap.coe_snd', smul_eq_mul, Function.comp_apply]
      ring)
    (fun c => by
      show (δ / y) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply]
      ring)
    (fun c => by
      show (Tensor.neg (Tensor.mulDivSquare δ x (Tensor.full s 1) y)) c = _
      simp only [Tensor.neg, Tensor.map_apply, Tensor.mulDivSquare_apply, Tensor.full_apply,
        Context.mulDivSquare_real]
      ring)

/-- With its second input fixed, true division (`div .none`) has its slope map as
derivative in the first input, and its pullback to the first input is the adjoint of the
derivative, for every real denominator, zero entries included (real division by zero is zero). The
rounded divisions are certified by `div_rounding_backward_eq_adjoint`. -/
@[op_cert TorchLean.Op.div derivative 0]
theorem div_dividend_backward_eq_adjoint (x y δ : Tensor ℝ s) :
    HasFDerivAt (fun z => (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1)
        (Tensor.slopeCLM fun c => (y c)⁻¹) x ∧
      (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
        (fderiv ℝ (fun z => (((Op.div (s := s) .none).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => z / y c) (fun c => (y c)⁻¹) x δ _
    (fun z c => by
      show (z / y) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply])
    (fun c => ((hasDerivAt_id' (x c)).div_const (y c)).congr_deriv (one_div _))
    (fun c => by
      show (δ / y) c = _
      simp only [Tensor.div_def, Tensor.zipWith_apply]
      ring)

/-- With `ε` the default epsilon, the shifted division `x / (y + ε)` has the slope map of
`(y + ε)⁻¹` as derivative in its first input, and its pullback is the adjoint of the derivative.
The divisor `y` is a frozen port and has no pullback. -/
@[op_cert TorchLean.Op.safeDiv derivative 0]
theorem safeDiv_backward_eq_adjoint (x y δ : Tensor ℝ s) :
    HasFDerivAt (fun z => (((Op.safeDiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1)
        (Tensor.slopeCLM fun c => (y c + Algebraic.defaultEpsilon)⁻¹) x ∧
      (((Op.safeDiv (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
        (fderiv ℝ (fun z => (((Op.safeDiv (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => z / (y c + Algebraic.defaultEpsilon))
    (fun c => (y c + Algebraic.defaultEpsilon)⁻¹) x δ _
    (fun z c => by
      show (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) z y) c = _
      simp only [Tensor.zipWith_apply])
    (fun c => ((hasDerivAt_id' (x c)).div_const _).congr_deriv (one_div _))
    (fun c => by
      show (Tensor.zipWith (fun x y => x / (y + Algebraic.defaultEpsilon)) δ y) c = _
      simp only [Tensor.zipWith_apply]
      ring)

/-- At each entry the pullback of `minimum` to its first input multiplies the cotangent by one where
the first input is smaller, zero where it is larger and one half at a tie. -/
theorem minimum_backward_apply (x y δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      (if x c < y c then 1 else if y c < x c then 0 else 1 / 2) * δ c := by
  have hb : (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
      Tensor.zipWith3 (fun a b seed => if b > a then seed else if a > b then (0 : ℝ)
        else (Rat.cast (1 / 2 : Rat) : ℝ) * seed) x y δ := rfl
  rw [hb]
  simp [ite_mul]

/-- At each entry the pullback of `maximum` to its first input multiplies the cotangent by one where
the first input is larger, zero where it is smaller and one half at a tie. -/
theorem maximum_backward_apply (x y δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      (if y c < x c then 1 else if x c < y c then 0 else 1 / 2) * δ c := by
  have hb : (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
      Tensor.zipWith3 (fun a b seed => if a > b then seed else if b > a then (0 : ℝ)
        else (Rat.cast (1 / 2 : Rat) : ℝ) * seed) x y δ := rfl
  rw [hb]
  simp [ite_mul]

/-- At a tie the pullback of `minimum` to its first input keeps half the cotangent. -/
theorem minimum_backward_apply_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      1 / 2 * δ c := by
  rw [minimum_backward_apply]
  simp [h]

/-- At a tie the pullback of `maximum` to its first input keeps half the cotangent. -/
theorem maximum_backward_apply_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
      1 / 2 * δ c := by
  rw [maximum_backward_apply]
  simp [h]

/-- With its second input fixed, away from ties, `minimum` has its slope map as derivative in the
first input, and its pullback to the first input is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.minimum derivative 0]
theorem minimum_left_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    HasFDerivAt (fun z => (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1)
        (Tensor.slopeCLM fun c => if x c < y c then 1 else 0) x ∧
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
        (fderiv ℝ (fun z => (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => Min.min z (y c))
    (fun c => if x c < y c then 1 else 0) x δ _
    (fun z c => by
      show (Tensor.minimum z y) c = _
      simp only [Tensor.minimum_apply, Context.minimum_real])
    (fun c => (hasDerivAt_const_min_of_ne (hxy c).symm).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun z => min_comm z (y c)))
    (fun c => by
      rw [minimum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_left h, ite_eq_left h]
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le)])

/-- With its second input fixed, away from ties, `maximum` has its slope map as derivative in the
first input, and its pullback to the first input is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.maximum derivative 0]
theorem maximum_left_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    HasFDerivAt (fun z => (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1)
        (Tensor.slopeCLM fun c => if y c < x c then 1 else 0) x ∧
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 =
        (fderiv ℝ (fun z => (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (z, y, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => Max.max z (y c))
    (fun c => if y c < x c then 1 else 0) x δ _
    (fun z c => by
      show (Tensor.maximum z y) c = _
      simp only [Tensor.maximum_apply, Context.maximum_real])
    (fun c => (hasDerivAt_const_max_of_ne (hxy c).symm).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun z => max_comm z (y c)))
    (fun c => by
      rw [maximum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le)]
      · rw [ite_eq_left h, ite_eq_left h])

/-- With its first input fixed, away from ties, `maximum` has its slope map as derivative in the
second input, and its pullback to the second input is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.maximum derivative 1]
theorem maximum_right_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    HasFDerivAt (fun z => (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (x, z, ())).1)
        (Tensor.slopeCLM fun c => if x c < y c then 1 else 0) y ∧
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1 =
        (fderiv ℝ (fun z => (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (x, z, ())).1) y).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => Max.max (x c) z)
    (fun c => if x c < y c then 1 else 0) y δ _
    (fun z c => by
      show (Tensor.maximum x z) c = _
      simp only [Tensor.maximum_apply, Context.maximum_real])
    (fun c => hasDerivAt_const_max_of_ne (hxy c))
    (fun c => by
      show (Tensor.zipWith3 _ y x δ : Tensor ℝ s) c = _
      simp only [Tensor.zipWith3_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_left h, ite_eq_left h, one_mul]
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le),
          zero_mul])

/-- With its first input fixed, away from ties, `minimum` has its slope map as derivative in the
second input, and its pullback to the second input is the adjoint of the derivative. -/
@[op_cert TorchLean.Op.minimum derivative 1]
theorem minimum_right_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    HasFDerivAt (fun z => (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (x, z, ())).1)
        (Tensor.slopeCLM fun c => if y c < x c then 1 else 0) y ∧
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1 =
        (fderiv ℝ (fun z => (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward
          (x, z, ())).1) y).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun c z => Min.min (x c) z)
    (fun c => if y c < x c then 1 else 0) y δ _
    (fun z c => by
      show (Tensor.minimum x z) c = _
      simp only [Tensor.minimum_apply, Context.minimum_real])
    (fun c => hasDerivAt_const_min_of_ne (hxy c))
    (fun c => by
      show (Tensor.zipWith3 _ y x δ : Tensor ℝ s) c = _
      simp only [Tensor.zipWith3_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_lt.mpr h.le),
          zero_mul]
      · rw [ite_eq_left h, ite_eq_left h, one_mul])

end TorchLean.Op

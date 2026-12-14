/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tactic.OpDeriv
public import TorchLean.Tensor.Op.Table.Elementwise
public import TorchLean.Tensor.Elementwise.Real
public import Mathlib.Analysis.SpecialFunctions.Complex.LogDeriv
import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# Derivatives of copysign, fmax, fmin, atan2, maximum, minimum and clamp, and conventions at kinks

We prove that the stored backward of `copysign`, `fmax`, `fmin` and `atan2` is the adjoint of the
Fréchet derivative of the real forward on the exact set where that derivative exists and the
stored backward equals its adjoint, and we record the stored backward at every input in a
`convention` certificate. Over the reals, `fmax` and `fmin` are `max` and `min`, `copysign a b`
is `|a|` with the sign of `b` (with `copysign a 0 = |a|`), and `atan2 y x` is the argument of
`x + y i`.

Each forward agrees near a point of its exact set with a smooth branch: a linear map for `fmax`,
`fmin` and `copysign`, and the imaginary part of the complex logarithm on the slit plane for
`atan2`. We prove the scalar derivatives once, lift them to tensors with
`HasPullbackAt.pointwise₂` and the `@[fun_prop]` rules `HasPullbackAt.fmax`, `fmin`, `copysign`
and `atan2`, state the stored backwards over the reals as `@[op_deriv_simps]` equations, and
close the `derivative` certificates with `op_deriv` and the `convention` certificates with
`simp only`.

For `maximum` and `minimum` we prove the joint `derivative` certificate off ties from
`TorchLean.Op.pointwise₂_backward_eq_adjoint`, and at a tie we record that the stored backward
gives each input half of the cotangent. Where both inputs are one node, the `prepared` certificates
`maximum_alias_pullback` and `minimum_alias_pullback` show that the alias rule's pullback is the
pullback of the diagonal map, the sum of the two contributions, which is the cotangent.

For `clamp` at each choice of bounds and every tie rule we prove the `derivative` certificate in
its value inputs off the points where it selects among equal operands, from
`TorchLean.Op.pointwise_backward_eq_adjoint`, `TorchLean.Op.pointwise₂_backward_eq_adjoint` and a
three-input form of them. At frozen bounds with `hi < lo` the forward is the constant `hi` and the
certificate holds at every input.

For `relu`, `abs`, `leakyReLU`, `elu` and `clamp` we state the stored backward at every input, and
for `smoothAbs` at a zero entry, in `convention` certificates whose docstrings say which one-sided
derivative, or which mean of the two, the stored value is `δ` times at each kink, a point where
both one-sided derivatives exist and differ.
`Activation.hasDerivAt_celu` proves that `elu` at CELU's scalars has no kink.
-/

@[expose] public section

open Filter Topology

namespace TorchLean

namespace Context

/-- Over the reals, `copysign x y` is `-|x|` where `y` is negative and `|x|` elsewhere. -/
theorem copysign_real (x y : ℝ) : Algebraic.copysign x y = if y < 0 then -|x| else |x| := by
  show (if 0 > y then -|x| else |x|) = _
  by_cases h : y < 0 <;> simp [h]

/-- Over the reals, `copysign x y` is `-|x|` for negative `y`. -/
theorem copysign_of_neg {y : ℝ} (x : ℝ) (hy : y < 0) : Algebraic.copysign x y = -|x| := by
  rw [copysign_real, ite_eq_left hy]

/-- Over the reals, `copysign x y` is `|x|` for nonnegative `y`. -/
theorem copysign_of_nonneg {y : ℝ} (x : ℝ) (hy : 0 ≤ y) : Algebraic.copysign x y = |x| := by
  rw [copysign_real, ite_eq_right (not_lt.mpr hy)]

/-- Over the reals, the stored tangent of `copysign x y` along `x` is `sign x` times the sign
factor of `y` (`-1` for negative `y`, `1` elsewhere) times `dx`. -/
theorem copysignJVP_real (x y dx : ℝ) :
    Context.copysignJVP x y dx = Real.sign x * (if y < 0 then -1 else 1) * dx := by
  unfold Context.copysignJVP
  rw [copysign_real, copysign_real, abs_one]
  rcases lt_trichotomy x 0 with hx | rfl | hx <;> rcases lt_or_ge y 0 with hy | hy
  · norm_num [hx, hy, hx.ne, Real.sign_of_neg hx]
  · norm_num [hx, not_lt.mpr hy, hx.ne, Real.sign_of_neg hx]
  · simp
  · simp
  · norm_num [not_lt.mpr hx.le, hy, hx.ne', Real.sign_of_pos hx]
  · norm_num [not_lt.mpr hx.le, not_lt.mpr hy, hx.ne', Real.sign_of_pos hx]

/-- Over the reals, the test `isFmaxFirst x y`, by which `fmax x y` takes its first operand,
holds exactly where `y ≤ x`. -/
theorem isFmaxFirst_real (x y : ℝ) : Context.isFmaxFirst x y = decide (y ≤ x) := by
  rcases lt_trichotomy x y with h | rfl | h
  · simp [Context.isFmaxFirst, Context.isGreater, h, not_le.mpr h]
  · simp [Context.isFmaxFirst, Context.isGreater]
    exact le_total _ _
  · simp [Context.isFmaxFirst, Context.isGreater, h, lt_asymm h, h.le]

/-- Over the reals, the test `isFminFirst x y`, by which `fmin x y` takes its first operand,
holds exactly where `x ≤ y`. -/
theorem isFminFirst_real (x y : ℝ) : Context.isFminFirst x y = decide (x ≤ y) := by
  rcases lt_trichotomy x y with h | rfl | h
  · simp [Context.isFminFirst, Context.isGreater, h, lt_asymm h, h.le]
  · simp [Context.isFminFirst, Context.isGreater]
    exact le_total _ _
  · simp [Context.isFminFirst, Context.isGreater, h, not_le.mpr h]

end Context

namespace Numeric

/-- Over the reals, the stored angle tangent is `(x dy - y dx) / (x² + y²)`, zero at the
origin. -/
theorem atan2JVP_real (x y dx dy : ℝ) :
    atan2JVP x y dx dy = (x * dy - y * dx) / (x * x + y * y) := by
  by_cases horigin : x = 0 ∧ y = 0
  · obtain ⟨rfl, rfl⟩ := horigin
    simp [atan2JVP]
  have hs : max |x| |y| ≠ 0 := by
    intro hs
    have hx : x = 0 := abs_nonpos_iff.mp (by simpa [hs] using le_max_left |x| |y|)
    have hy : y = 0 := abs_nonpos_iff.mp (by simpa [hs] using le_max_right |x| |y|)
    exact horigin ⟨hx, hy⟩
  simp only [atan2JVP, QuotientArithmetic.supported_real, Bool.not_false, ↓reduceIte]
  rw [ite_eq_right (by simp [horigin])]
  simp only [div_mul_div_comm, ← sub_div, ← add_div]
  exact div_div_div_cancel_right₀ (mul_ne_zero hs hs) _ _

/-- Over the reals, `average x y` is `(x + y) / 2`. -/
theorem average_real (x y : ℝ) : average x y = (x + y) / 2 := by
  simp only [average, QuotientArithmetic.supported_real, Bool.not_false, ↓reduceIte]
  push_cast
  ring

end Numeric

namespace Op

/-- A function on `ℝ × ℝ` that agrees near `p` with the linear map `q ↦ d₀ q.1 + d₁ q.2` has that
map as derivative at `p`. -/
theorem hasFDerivAt_of_eventuallyEq_linear {f : ℝ × ℝ → ℝ} {p : ℝ × ℝ} {d₀ d₁ : ℝ}
    (h : ∀ᶠ q in 𝓝 p, f q = d₀ * q.1 + d₁ * q.2) :
    HasFDerivAt f (d₀ • ContinuousLinearMap.fst ℝ ℝ ℝ + d₁ • ContinuousLinearMap.snd ℝ ℝ ℝ) p :=
  (d₀ • ContinuousLinearMap.fst ℝ ℝ ℝ +
    d₁ • ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt.congr_of_eventuallyEq h

/-- Away from the diagonal, `max` on `ℝ × ℝ` has the projection onto the larger coordinate as
derivative. -/
theorem hasFDerivAt_max_of_ne {a b : ℝ} (h : a ≠ b) :
    HasFDerivAt (fun q : ℝ × ℝ => Max.max q.1 q.2)
      ((if b ≤ a then 1 else 0 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ +
        (if b ≤ a then 0 else 1 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) (a, b) := by
  rcases h.lt_or_gt with h | h
  · rw [ite_eq_right (not_le.mpr h), ite_eq_right (not_le.mpr h)]
    refine hasFDerivAt_of_eventuallyEq_linear ?_
    have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.1 < q.2 :=
      continuous_fst.continuousAt.eventually_lt continuous_snd.continuousAt h
    filter_upwards [hq] with q hq
    rw [max_eq_right hq.le]
    ring
  · rw [ite_eq_left h.le, ite_eq_left h.le]
    refine hasFDerivAt_of_eventuallyEq_linear ?_
    have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.2 < q.1 :=
      continuous_snd.continuousAt.eventually_lt continuous_fst.continuousAt h
    filter_upwards [hq] with q hq
    rw [max_eq_left hq.le]
    ring

/-- Away from the diagonal, `min` on `ℝ × ℝ` has the projection onto the smaller coordinate as
derivative. -/
theorem hasFDerivAt_min_of_ne {a b : ℝ} (h : a ≠ b) :
    HasFDerivAt (fun q : ℝ × ℝ => Min.min q.1 q.2)
      ((if a ≤ b then 1 else 0 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ +
        (if a ≤ b then 0 else 1 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) (a, b) := by
  rcases h.lt_or_gt with h | h
  · rw [ite_eq_left h.le, ite_eq_left h.le]
    refine hasFDerivAt_of_eventuallyEq_linear ?_
    have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.1 < q.2 :=
      continuous_fst.continuousAt.eventually_lt continuous_snd.continuousAt h
    filter_upwards [hq] with q hq
    rw [min_eq_left hq.le]
    ring
  · rw [ite_eq_right (not_le.mpr h), ite_eq_right (not_le.mpr h)]
    refine hasFDerivAt_of_eventuallyEq_linear ?_
    have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.2 < q.1 :=
      continuous_snd.continuousAt.eventually_lt continuous_fst.continuousAt h
    filter_upwards [hq] with q hq
    rw [min_eq_right hq.le]
    ring

end Op

namespace Context
open TorchLean.Op

/-- Where both entries are nonzero, the real `copysign` on `ℝ × ℝ` has derivative
`sign a` times the sign factor of `b` in the first coordinate and zero in the second. -/
theorem hasFDerivAt_copysign {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    HasFDerivAt (fun q : ℝ × ℝ => Algebraic.copysign q.1 q.2)
      ((Real.sign a * (if b < 0 then -1 else 1)) • ContinuousLinearMap.fst ℝ ℝ ℝ +
        (0 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) (a, b) := by
  refine hasFDerivAt_of_eventuallyEq_linear ?_
  have h₁ : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), |q.1| = Real.sign a * q.1 := by
    rcases ha.lt_or_gt with ha | ha
    · have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.1 < 0 :=
        continuous_fst.continuousAt.eventually_lt continuousAt_const ha
      filter_upwards [hq] with q hq
      rw [abs_of_neg hq, Real.sign_of_neg ha, neg_one_mul]
    · have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), 0 < q.1 :=
        continuousAt_const.eventually_lt continuous_fst.continuousAt ha
      filter_upwards [hq] with q hq
      rw [abs_of_pos hq, Real.sign_of_pos ha, one_mul]
  have h₂ : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b),
      Algebraic.copysign q.1 q.2 = (if b < 0 then -1 else 1) * |q.1| := by
    rcases hb.lt_or_gt with hb | hb
    · have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), q.2 < 0 :=
        continuous_snd.continuousAt.eventually_lt continuousAt_const hb
      filter_upwards [hq] with q hq
      rw [Context.copysign_of_neg _ hq, ite_eq_left hb, neg_one_mul]
    · have hq : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), 0 < q.2 :=
        continuousAt_const.eventually_lt continuous_snd.continuousAt hb
      filter_upwards [hq] with q hq
      rw [Context.copysign_of_nonneg _ hq.le, ite_eq_right (not_lt.mpr hb.le), one_mul]
  filter_upwards [h₁, h₂] with q hq₁ hq₂
  rw [hq₂, hq₁]
  ring

/-- At a nonzero `a`, the real `copysign t b` has derivative `sign a` times the sign factor of `b`
in `t`. -/
theorem hasDerivAt_copysign_left {a : ℝ} (b : ℝ) (ha : a ≠ 0) :
    HasDerivAt (fun t => Algebraic.copysign t b) (Real.sign a * (if b < 0 then -1 else 1)) a := by
  have habs : HasDerivAt (fun t : ℝ => |t|) (Real.sign a) a := by
    rcases ha.lt_or_gt with ha | ha
    · rw [Real.sign_of_neg ha]
      exact hasDerivAt_abs_neg ha
    · rw [Real.sign_of_pos ha]
      exact hasDerivAt_abs_pos ha
  rcases lt_or_ge b 0 with hb | hb
  · rw [ite_eq_left hb]
    exact (habs.neg.congr_deriv (by ring)).congr_of_eventuallyEq
      (Eventually.of_forall fun t => Context.copysign_of_neg t hb)
  · rw [ite_eq_right (not_lt.mpr hb), mul_one]
    exact habs.congr_of_eventuallyEq
      (Eventually.of_forall fun t => Context.copysign_of_nonneg t hb)

/-- Where `a = 0` or `b ≠ 0`, the real `copysign a t` has derivative zero in `t` at `b`. -/
theorem hasDerivAt_copysign_right {a b : ℝ} (h : a = 0 ∨ b ≠ 0) :
    HasDerivAt (fun t => Algebraic.copysign a t) 0 b := by
  rcases h with rfl | hb
  · refine (hasDerivAt_const b (0 : ℝ)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp only [Context.copysign_real, abs_zero, neg_zero, ite_self]
  rcases hb.lt_or_gt with hb | hb
  · refine (hasDerivAt_const b (-|a|)).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds hb] with t ht
    exact Context.copysign_of_neg a ht
  · refine (hasDerivAt_const b |a|).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hb] with t ht
    exact Context.copysign_of_nonneg a (le_of_lt ht)

end Context

namespace InverseTrig

/-- Off the closed negative real axis, the real `atan2 y x`, the argument of `x + y i`, has
derivative `(x dy - y dx) / (x² + y²)` on `ℝ × ℝ` at `(y, x)`. -/
theorem hasFDerivAt_atan2 {y x : ℝ} (h : y ≠ 0 ∨ 0 < x) :
    HasFDerivAt (fun q : ℝ × ℝ => InverseTrig.atan2 q.1 q.2)
      ((x / (x * x + y * y)) • ContinuousLinearMap.fst ℝ ℝ ℝ +
        (-(y / (x * x + y * y))) • ContinuousLinearMap.snd ℝ ℝ ℝ) (y, x) := by
  let L : ℝ × ℝ →L[ℝ] ℂ := (Complex.equivRealProdCLM.symm : ℝ × ℝ →L[ℝ] ℂ).comp
    ((ContinuousLinearMap.snd ℝ ℝ ℝ).prod (ContinuousLinearMap.fst ℝ ℝ ℝ))
  have hL : ∀ q : ℝ × ℝ, L q = ⟨q.2, q.1⟩ := fun q => rfl
  have hz : L (y, x) ∈ Complex.slitPlane := by
    rw [hL, Complex.mem_slitPlane_iff]
    exact h.symm
  have him := Complex.imCLM.hasFDerivAt.comp (y, x)
    ((Complex.hasStrictFDerivAt_log_real hz).hasFDerivAt.comp (y, x) L.hasFDerivAt)
  refine (him.congr_fderiv (ContinuousLinearMap.ext fun q => ?_)).congr_of_eventuallyEq
    (Eventually.of_forall fun q => ?_)
  · simp only [ContinuousLinearMap.comp_apply, IsSMulApply.smul_apply, one_apply_eq_self,
      smul_eq_mul, Complex.imCLM_apply, hL, Complex.mul_im, Complex.inv_re, Complex.inv_im,
      Complex.normSq_mk, IsAddApply.add_apply, ContinuousLinearMap.coe_fst',
      ContinuousLinearMap.coe_snd']
    ring
  · simp only [Function.comp_apply, Complex.imCLM_apply, Complex.log_im, hL]
    rfl

/-- Where `y ≠ 0` or `x ≠ 0`, the real `atan2 y t` has derivative `-y / (x² + y²)` in `t` at
`x`. -/
theorem hasDerivAt_atan2_right {y x : ℝ} (h : y ≠ 0 ∨ x ≠ 0) :
    HasDerivAt (fun t => InverseTrig.atan2 y t) (-(y / (x * x + y * y))) x := by
  by_cases hs : y ≠ 0 ∨ 0 < x
  · refine ((InverseTrig.hasFDerivAt_atan2 hs).comp_hasDerivAt x
      (HasDerivAt.prodMk (hasDerivAt_const x y) (hasDerivAt_id' x))).congr_deriv ?_
    simp
  push Not at hs
  obtain ⟨rfl, hx⟩ := hs
  have hx : x < 0 := lt_of_le_of_ne hx (h.resolve_left fun h₀ => h₀ rfl)
  rw [zero_div, neg_zero]
  refine (hasDerivAt_const x Real.pi).congr_of_eventuallyEq ?_
  filter_upwards [Iio_mem_nhds hx] with t ht
  exact Complex.arg_ofReal_of_neg ht

end InverseTrig

namespace Tensor

variable {s : Shape}

/-- Over the reals, the stored pullbacks of `fmax a b` route `g` to `a` where `b ≤ a` and to `b`
elsewhere. -/
@[op_deriv_simps] theorem fmaxBackward_real (a b g : Tensor ℝ s) :
    fmaxBackward a b g = (zipWith3 (fun a b g => if b ≤ a then g else 0) a b g,
      zipWith3 (fun a b g => if b ≤ a then 0 else g) a b g) := by
  simp only [fmaxBackward, Context.isFmaxFirst_real, decide_eq_true_eq]

/-- Over the reals, the stored pullbacks of `fmin a b` route `g` to `a` where `a ≤ b` and to `b`
elsewhere. -/
@[op_deriv_simps] theorem fminBackward_real (a b g : Tensor ℝ s) :
    fminBackward a b g = (zipWith3 (fun a b g => if a ≤ b then g else 0) a b g,
      zipWith3 (fun a b g => if a ≤ b then 0 else g) a b g) := by
  simp only [fminBackward, Context.isFminFirst_real, decide_eq_true_eq]

/-- Over the reals, the stored pullback of `copysign a b` to `a` is `sign a` times the sign factor
of `b` times `g`, and the pullback to `b` is zero. -/
@[op_deriv_simps] theorem copysignBackward_real (a b g : Tensor ℝ s) :
    copysignBackward a b g =
      (zipWith3 (fun a b g => Real.sign a * (if b < 0 then -1 else 1) * g) a b g, 0) := by
  refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_)
  · simp only [copysignBackward, zipWith3_apply, Context.copysignJVP_real]
  · simp only [copysignBackward, Tensor.map_apply, Tensor.zero_apply]

/-- Over the reals, the stored pullbacks of `atan2 y x` are `g x / (x² + y²)` and
`-(g y / (x² + y²))`, zero at a coordinate where both entries are zero. -/
@[op_deriv_simps] theorem atan2Backward_real (y x g : Tensor ℝ s) :
    atan2Backward y x g = (g * x / (x * x + y * y), -(g * y / (x * x + y * y))) := by
  refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_)
  · simp only [atan2Backward, zipWith3_apply, Numeric.atan2JVP_real, Tensor.div_apply,
      Tensor.mul_apply, Tensor.add_apply]
    ring
  · simp only [atan2Backward, zipWith3_apply, Numeric.atan2JVP_real, Tensor.neg_apply,
      Tensor.div_apply, Tensor.mul_apply, Tensor.add_apply]
    ring

/-- Over the reals, the masks of `clamp x lo hi` in the input and in the two bounds sum to one at
every entry, at every tie rule and in either order of the bounds: at `x = lo = 0` and `hi = 1` the
seed goes to `x` at `.closed`, to `lo` at `.interior` and half to each at `.split`, and at
`lo = 1 > hi = 0` to `hi`. -/
theorem clampDerivative_add_lower_add_upper_real (x lo hi : Tensor ℝ s) (ties : ClampTies) :
    clampDerivative x lo hi ties + clampLowerDerivative x lo hi ties +
      clampUpperDerivative x lo hi ties = 1 :=
  Tensor.ext fun c => by
    change _ = Tensor.full s 1 c
    cases ties <;>
    simp only [clampDerivative, clampLowerDerivative, clampUpperDerivative, Tensor.add_apply,
      zipWith3_apply, Tensor.full_apply, Context.isAtLeast, Context.isAtMost, Context.isGreater,
      Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one,
      Rat.cast_ofNat] <;>
    split_ifs <;> grind

/-- Over the reals, the masks of `maximum x lo` in the input at `ties` and in the bound at
`ties.swap` sum to one at every entry: at `x = lo` the input receives the seed at `.closed`, the
bound at `.interior` and each half of it at `.split`. -/
theorem clampBelowDerivative_add_real (x lo : Tensor ℝ s) (ties : ClampTies) :
    clampBelowDerivative x lo ties + clampAboveDerivative x lo ties.swap = 1 :=
  Tensor.ext fun c => by
    change _ = Tensor.full s 1 c
    cases ties <;>
    simp only [clampBelowDerivative, clampAboveDerivative, Tensor.add_apply, zipWith_apply,
      Tensor.full_apply, Context.isAtLeast, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
      decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
    split_ifs <;> grind

/-- Over the reals, the masks of `minimum x hi` in the input at `ties` and in the bound at
`ties.swap` sum to one at every entry: at `x = hi` the input receives the seed at `.closed`, the
bound at `.interior` and each half of it at `.split`. -/
theorem clampAboveDerivative_add_real (x hi : Tensor ℝ s) (ties : ClampTies) :
    clampAboveDerivative x hi ties + clampBelowDerivative x hi ties.swap = 1 :=
  Tensor.ext fun c => by
    change _ = Tensor.full s 1 c
    cases ties <;>
    simp only [clampBelowDerivative, clampAboveDerivative, Tensor.add_apply, zipWith_apply,
      Tensor.full_apply, Context.isAtLeast, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
      decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
    split_ifs <;> grind

end Tensor

namespace HasPullbackAt

open Tensor Op
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {s : Shape} {x : E}
  {f g : E → Tensor ℝ s} {Df Dg : E →L[ℝ] Tensor ℝ s} {bf bg : Tensor ℝ s → E}

/-- Where no coordinate has `f x c = g x c`, the entrywise `fmax` of two maps has at each
coordinate the derivative of the larger map, and the stored backward of `fmax` at `(f x, g x)`
followed by the pullbacks of the maps is its pullback. -/
@[fun_prop]
theorem fmax (h : ∀ c, f x c ≠ g x c) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.fmax (f y) (g y))
      ((Tensor.slopeCLM fun c => if g x c ≤ f x c then 1 else 0).comp Df +
        (Tensor.slopeCLM fun c => if g x c ≤ f x c then 0 else 1).comp Dg)
      (fun δ => bf (fmaxBackward (f x) (g x) δ).1 + bg (fmaxBackward (f x) (g x) δ).2) x := by
  refine (pointwise₂ Tensor.fmax (fun _ q => Max.max q.1 q.2)
    (fun y z c => (fmax_apply y z c).trans (Context.fmax_real _ _))
    (fun c => hasFDerivAt_max_of_ne (h c)) hf hg).congr_deriv rfl fun δ => ?_
  have e : fmaxBackward (f x) (g x) δ =
      (Tensor.slopeCLM (fun c => if g x c ≤ f x c then 1 else 0) δ,
        Tensor.slopeCLM (fun c => if g x c ≤ f x c then 0 else 1) δ) := by
    refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_) <;>
      simp only [fmaxBackward_real, zipWith3_apply, slopeCLM_apply, ite_mul, one_mul, zero_mul]
  simp only [e]

/-- Where no coordinate has `f x c = g x c`, the entrywise `fmin` of two maps has at each
coordinate the derivative of the smaller map, and the stored backward of `fmin` at `(f x, g x)`
followed by the pullbacks of the maps is its pullback. -/
@[fun_prop]
theorem fmin (h : ∀ c, f x c ≠ g x c) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.fmin (f y) (g y))
      ((Tensor.slopeCLM fun c => if f x c ≤ g x c then 1 else 0).comp Df +
        (Tensor.slopeCLM fun c => if f x c ≤ g x c then 0 else 1).comp Dg)
      (fun δ => bf (fminBackward (f x) (g x) δ).1 + bg (fminBackward (f x) (g x) δ).2) x := by
  refine (pointwise₂ Tensor.fmin (fun _ q => Min.min q.1 q.2)
    (fun y z c => (fmin_apply y z c).trans (Context.fmin_real _ _))
    (fun c => hasFDerivAt_min_of_ne (h c)) hf hg).congr_deriv rfl fun δ => ?_
  have e : fminBackward (f x) (g x) δ =
      (Tensor.slopeCLM (fun c => if f x c ≤ g x c then 1 else 0) δ,
        Tensor.slopeCLM (fun c => if f x c ≤ g x c then 0 else 1) δ) := by
    refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_) <;>
      simp only [fminBackward_real, zipWith3_apply, slopeCLM_apply, ite_mul, one_mul, zero_mul]
  simp only [e]

/-- Where every entry of `f x` and of `g x` is nonzero, the entrywise `copysign` of two maps has
slope `sign (f x c)` times the sign factor of `g x c` in its first argument and zero in its
second, and the stored backward of `copysign` at `(f x, g x)` followed by the pullbacks of the
maps is its pullback. -/
@[fun_prop]
theorem copysign (h : ∀ c, f x c ≠ 0 ∧ g x c ≠ 0) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.copysign (f y) (g y))
      ((Tensor.slopeCLM fun c => Real.sign (f x c) * (if g x c < 0 then -1 else 1)).comp Df +
        (Tensor.slopeCLM fun _ => 0).comp Dg)
      (fun δ => bf (copysignBackward (f x) (g x) δ).1 +
        bg (copysignBackward (f x) (g x) δ).2) x := by
  refine (pointwise₂ Tensor.copysign (fun _ q => Algebraic.copysign q.1 q.2)
    (fun y z c => copysign_apply y z c) (fun c => Context.hasFDerivAt_copysign (h c).1 (h c).2) hf
    hg).congr_deriv rfl fun δ => ?_
  have e : copysignBackward (f x) (g x) δ =
      (Tensor.slopeCLM (fun c => Real.sign (f x c) * (if g x c < 0 then -1 else 1)) δ,
        Tensor.slopeCLM (fun _ => 0) δ) := by
    refine Prod.ext (Tensor.ext fun c => ?_) (Tensor.ext fun c => ?_)
    · simp only [copysignBackward_real, zipWith3_apply, slopeCLM_apply]
    · simp only [copysignBackward_real, Tensor.zero_apply, slopeCLM_apply, zero_mul]
  simp only [e]

/-- Where each coordinate has `f x c ≠ 0` or `0 < g x c`, the entrywise `atan2` of two maps has
slopes `g x c / (g x c² + f x c²)` and `-(f x c / (g x c² + f x c²))`, and pulls back through
them. -/
@[fun_prop]
theorem atan2 (h : ∀ c, f x c ≠ 0 ∨ 0 < g x c) (hf : HasPullbackAt f Df bf x)
    (hg : HasPullbackAt g Dg bg x) :
    HasPullbackAt (fun y => Tensor.atan2 (f y) (g y))
      ((Tensor.slopeCLM fun c => g x c / (g x c * g x c + f x c * f x c)).comp Df +
        (Tensor.slopeCLM fun c => -(f x c / (g x c * g x c + f x c * f x c))).comp Dg)
      (fun δ => bf (Tensor.slopeCLM (fun c => g x c / (g x c * g x c + f x c * f x c)) δ) +
        bg (Tensor.slopeCLM (fun c => -(f x c / (g x c * g x c + f x c * f x c))) δ)) x :=
  pointwise₂ Tensor.atan2 (fun _ q => InverseTrig.atan2 q.1 q.2)
    (fun y z c => atan2_apply y z c) (fun c => InverseTrig.hasFDerivAt_atan2 (h c)) hf hg

end HasPullbackAt

/-- CELU has no kink: `celu(x, alpha)` is `elu` at `scale = 1` and `inputScale = 1 / alpha`, whose
one-sided slopes at 0 are both 1 for a nonzero `alpha`, so it has derivative `eluDeriv` at every
input. -/
theorem Activation.hasDerivAt_celu (x alpha : ℝ) (h : alpha ≠ 0) :
    HasDerivAt (fun y : ℝ => Activation.elu y alpha 1 (1 / alpha))
      (Activation.eluDeriv x alpha 1 (1 / alpha)) x :=
  Activation.hasDerivAt_elu x alpha 1 (1 / alpha) (.inr (by rw [mul_one, mul_one_div_cancel h]))

namespace Op

variable {s : Shape}

/-- Where no entry of `a` equals the entry of `b`, the stored backward of `fmax` is the adjoint of
the derivative of its forward, jointly in both inputs. The set is exact, also for each input
alone, since at `a c = b c` the entry `max (a c + t) (b c) = a c + max t 0` and its analogue in
`b` have no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.fmax derivative 0 1]
theorem fmax_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c ≠ b c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1,
        (((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  op_deriv

/-- Where no entry of `a` equals the entry of `b`, the stored backward of `fmin` is the adjoint of
the derivative of its forward, jointly in both inputs. The set is exact, also for each input
alone, since at `a c = b c` the entry `min (a c + t) (b c) = a c + min t 0` and its analogue in
`b` have no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.fmin derivative 0 1]
theorem fmin_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c ≠ b c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1,
        (((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  op_deriv

/-- At every real input, the stored backward of `fmax` routes `δ c` to `a` where `b c ≤ a c` and to
`b` elsewhere, at a tie `δ c` times the right partial in `a` and the left one in `b`. The reals
have no `-0`, and a float `fmax` routes `δ c` to the operand it returns, which at `(-0, +0)` is
`b`. -/
@[op_cert TorchLean.Op.fmax convention]
theorem fmax_backward_eq (a b δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1 c =
        (if b c ≤ a c then δ c else 0) ∧
      (((Op.fmax (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1 c =
        (if b c ≤ a c then 0 else δ c) := by
  constructor <;> simp only [Op.rule?_fmax, Option.get_some, Tensor.fmaxBackward_real,
    Tensor.zipWith3_apply]

/-- At every real input, the stored backward of `fmin` routes `δ c` to `a` where `a c ≤ b c` and to
`b` elsewhere, at a tie `δ c` times the left partial in `a` and the right one in `b`. The reals
have no `-0`, and a float `fmin` routes `δ c` to the operand it returns, which at `(+0, -0)` is
`b`. -/
@[op_cert TorchLean.Op.fmin convention]
theorem fmin_backward_eq (a b δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1 c =
        (if a c ≤ b c then δ c else 0) ∧
      (((Op.fmin (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1 c =
        (if a c ≤ b c then 0 else δ c) := by
  constructor <;> simp only [Op.rule?_fmin, Option.get_some, Tensor.fminBackward_real,
    Tensor.zipWith3_apply]

/-- Where every entry of `a` and of `b` is nonzero, the stored backward of `copysign` is the
adjoint of the derivative of its forward, jointly in both inputs. The set is exact since the entry
`copysign t (b c)`, which is `|t|` or `-|t|`, has no derivative at `t = 0`, and for `a c ≠ 0` the
entry `copysign (a c) t` jumps from `-|a c|` to `|a c|` at `t = 0`. -/
@[op_cert TorchLean.Op.copysign derivative 0 1]
theorem copysign_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c ≠ 0 ∧ b c ≠ 0) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (a, b)) ∧
    WithLp.toLp 2
        ((((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1,
        (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (a, b))).adjoint δ := by
  op_deriv

/-- Where every entry of `a` is nonzero, the stored backward of `copysign` is the adjoint of the
derivative of its forward in `a`. The set is exact since at `a c = 0` the entry
`copysign t (b c)` is `|t|` or `-|t|`, which has no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.copysign derivative 0]
theorem copysign_left_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c ≠ 0) :
    DifferentiableAt ℝ (fun y => (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, b, ())).1) a ∧
    (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1 =
      (fderiv ℝ (fun y => (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, b, ())).1) a).adjoint δ := by
  have hd : ∀ c, HasDerivAt (fun t => Algebraic.copysign t (b c))
      (Real.sign (a c) * (if b c < 0 then -1 else 1)) (a c) :=
    fun c => Context.hasDerivAt_copysign_left (b c) (h c)
  op_deriv [Tensor.copysign]

/-- Where every coordinate has `a c = 0` or `b c ≠ 0`, the stored backward of `copysign` is the
adjoint of the derivative of its forward in `b`. The set is exact since `copysign 0 t` is zero for
every `t`, and for `a c ≠ 0` the entry `copysign (a c) t` jumps from `-|a c|` to `|a c|` at
`t = 0`. -/
@[op_cert TorchLean.Op.copysign derivative 1]
theorem copysign_right_backward_eq_adjoint (a b δ : Tensor ℝ s) (h : ∀ c, a c = 0 ∨ b c ≠ 0) :
    DifferentiableAt ℝ (fun y => (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (a, y, ())).1) b ∧
    (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1 =
      (fderiv ℝ (fun y => (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (a, y, ())).1) b).adjoint δ := by
  have hd : ∀ c, HasDerivAt (fun t => Algebraic.copysign (a c) t) 0 (b c) :=
    fun c => Context.hasDerivAt_copysign_right (h c)
  op_deriv [Tensor.copysign]

/-- At every input, the stored backward of `copysign` is `sign (a c)` times the sign factor of
`b c` times `δ c` for `a`, and zero for `b`: at `a c = 0` these are `δ c` times the mean of the
two one-sided partials in `a` and `δ c` times the partial in `b`, and at `b c = 0 ≠ a c` they are
`δ c` times the partial in `a` and the right partial in `b`. The reals have no `-0`, and at a float
`b c = -0` the operator returns `-|a c|` and the pullback `-sign (a c) * δ c` to `a`, `δ c` times
the partial in `a` on the side `b c < 0`. -/
@[op_cert TorchLean.Op.copysign convention]
theorem copysign_backward_eq (a b δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).1 c =
        Real.sign (a c) * (if b c < 0 then -1 else 1) * δ c ∧
      (((Op.copysign (s := s)).rule? (α := ℝ) |>.get rfl).backward (a, b, ()) (δ, ())).2.1 c =
        0 := by
  constructor <;> simp only [Op.rule?_copysign, Option.get_some, Tensor.copysignBackward_real,
    Tensor.zipWith3_apply, Tensor.zero_apply]

/-- Where every point `x c + y c i` lies off the closed negative real axis, that is `y c ≠ 0` or
`0 < x c`, the stored backward of `atan2 y x` is the adjoint of the derivative of its forward,
jointly in both inputs. The set is exact, also for `y` alone, since for `x c < 0` the entry
`atan2 t (x c)` jumps from near `-π` to `π` at `t = 0`, and `atan2 t 0` is `-π / 2` for `t < 0`
and `π / 2` for `t > 0`. -/
@[op_cert TorchLean.Op.atan2 derivative 0 1]
theorem atan2_backward_eq_adjoint (y x δ : Tensor ℝ s) (h : ∀ c, y c ≠ 0 ∨ 0 < x c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (y, x)) ∧
    WithLp.toLp 2
        ((((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).1,
        (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (y, x))).adjoint δ := by
  have e : (Op.atan2 (s := s)).rule? (α := ℝ) = _ := Op.rule?_atan2 (α := ℝ) (s := s)
  op_deriv [e]

/-- Where every coordinate has `y c ≠ 0` or `x c ≠ 0`, the stored backward of `atan2 y x` is the
adjoint of the derivative of its forward in `x`. The set is exact since `atan2 0 t` is `π` for
`t < 0` and `0` for `t ≥ 0`, so only the origin is excluded. -/
@[op_cert TorchLean.Op.atan2 derivative 1]
theorem atan2_right_backward_eq_adjoint (y x δ : Tensor ℝ s) (h : ∀ c, y c ≠ 0 ∨ x c ≠ 0) :
    DifferentiableAt ℝ (fun x' => (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, x', ())).1) x ∧
    (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).2.1 =
      (fderiv ℝ (fun x' => (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).forward
        (y, x', ())).1) x).adjoint δ := by
  have e : (Op.atan2 (s := s)).rule? (α := ℝ) = _ := Op.rule?_atan2 (α := ℝ) (s := s)
  have hd : ∀ c, HasDerivAt (fun t => InverseTrig.atan2 (y c) t)
      (-(y c / (x c * x c + y c * y c))) (x c) :=
    fun c => InverseTrig.hasDerivAt_atan2_right (h c)
  op_deriv [e, Tensor.atan2]

/-- At every input, the stored backward of `atan2 y x` is `δ c * x c / (x c² + y c²)` for `y` and
`-(δ c * y c / (x c² + y c²))` for `x`, zero at the origin. On the cut `y c = 0 > x c` these are
`δ c` times the right partial in `y` and the partial in `x`, and at the origin the value for `x`
is `δ c` times its right partial while `y` has no one-sided partial. -/
@[op_cert TorchLean.Op.atan2 convention]
theorem atan2_backward_eq (y x δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).1 c =
        δ c * x c / (x c * x c + y c * y c) ∧
      (((Op.atan2 (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).2.1 c =
        -(δ c * y c / (x c * x c + y c * y c)) := by
  have e : (Op.atan2 (s := s)).rule? (α := ℝ) = _ := Op.rule?_atan2 (α := ℝ) (s := s)
  constructor <;> simp only [e, Option.get_some, Tensor.atan2Backward_real, Tensor.div_apply,
    Tensor.mul_apply, Tensor.add_apply, Tensor.neg_apply]

/-! ## `maximum` and `minimum` in both inputs, and their ties -/

/-- Where no entry of `x` equals the entry of `y`, the stored backward of `maximum` is the adjoint
of the derivative of its forward, jointly in both inputs. The set is exact, since at `x c = y c` the
entry `max (x c + t) (y c) = x c + max t 0` has no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.maximum derivative 0 1]
theorem maximum_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (x, y)) ∧
    WithLp.toLp 2
        ((((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
        (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (x, y))).adjoint δ := by
  have hp := pointwise₂_backward_eq_adjoint
    (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
    (fun _ q => Max.max q.1 q.2) (fun c => if y c ≤ x c then 1 else 0)
    (fun c => if y c ≤ x c then 0 else 1) x y δ
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1
    (fun p c => by
      show (Tensor.maximum p.fst p.snd) c = _
      simp only [Tensor.maximum_apply, Context.maximum_real])
    (fun c => hasFDerivAt_max_of_ne (hxy c))
    (fun c => by
      rw [maximum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_le.mpr h)]
      · rw [ite_eq_left h, ite_eq_left h.le])
    (fun c => by
      show (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).1 c = _
      rw [maximum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_left h, ite_eq_right (not_le.mpr h)]
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_left h.le])
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- Where no entry of `x` equals the entry of `y`, the stored backward of `minimum` is the adjoint
of the derivative of its forward, jointly in both inputs. The set is exact, since at `x c = y c` the
entry `min (x c + t) (y c) = x c + min t 0` has no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.minimum derivative 0 1]
theorem minimum_prod_backward_eq_adjoint (x y δ : Tensor ℝ s) (hxy : ∀ c, x c ≠ y c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (x, y)) ∧
    WithLp.toLp 2
        ((((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1,
        (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (x, y))).adjoint δ := by
  have hp := pointwise₂_backward_eq_adjoint
    (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward (p.fst, p.snd, ())).1)
    (fun _ q => Min.min q.1 q.2) (fun c => if x c ≤ y c then 1 else 0)
    (fun c => if x c ≤ y c then 0 else 1) x y δ
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1
    (fun p c => by
      show (Tensor.minimum p.fst p.snd) c = _
      simp only [Tensor.minimum_apply, Context.minimum_real])
    (fun c => hasFDerivAt_min_of_ne (hxy c))
    (fun c => by
      rw [minimum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_left h, ite_eq_left h.le]
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_right (not_le.mpr h)])
    (fun c => by
      show (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (y, x, ()) (δ, ())).1 c = _
      rw [minimum_backward_apply]
      rcases (hxy c).lt_or_gt with h | h
      · rw [ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_eq_left h.le]
      · rw [ite_eq_left h, ite_eq_right (not_le.mpr h)])
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- At a tie `x c = y c`, the stored backward of `maximum` gives each input half of `δ c`. This is
`δ c` times the mean of the two one-sided partials, `1` and `0`, of either input. -/
@[op_cert TorchLean.Op.maximum convention]
theorem maximum_backward_eq_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
        1 / 2 * δ c ∧
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1 c =
        1 / 2 * δ c :=
  ⟨maximum_backward_apply_of_eq x y δ c h, maximum_backward_apply_of_eq y x δ c h.symm⟩

/-- At a tie `x c = y c`, the stored backward of `minimum` gives each input half of `δ c`. This is
`δ c` times the mean of the two one-sided partials, `1` and `0`, of either input. -/
@[op_cert TorchLean.Op.minimum convention]
theorem minimum_backward_eq_of_eq (x y δ : Tensor ℝ s) (c : s.Coord) (h : x c = y c) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).1 c =
        1 / 2 * δ c ∧
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, y, ()) (δ, ())).2.1 c =
        1 / 2 * δ c :=
  ⟨minimum_backward_apply_of_eq x y δ c h, minimum_backward_apply_of_eq y x δ c h.symm⟩

/-- Where both inputs of `maximum` are one node, the recorder applies the alias rule, the pullback
of the diagonal map `x ↦ max x x`, which is the identity. With every input flagged it sends the
cotangent `δ` to the first input and nothing to the second, the sum of the two contributions of the
stored backward at the diagonal, which is `δ`. The rounded alias backward is the route
`alias backward`. -/
@[op_cert TorchLean.Op.maximum prepared]
theorem maximum_alias_pullback (x δ : Tensor ℝ s) :
    (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).forward (x, x, ())).1 = x ∧
      ((((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).alias?.get rfl).prepare (x, x, ())
          (Port.Flags.all _)).pullback (δ, ()) =
        (some ((((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
          (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1),
          none, ()) ∧
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
          (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1 =
        δ := by
  have sum : (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
      (((Op.maximum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1 = δ := by
    apply Tensor.ext
    intro c
    obtain ⟨first, second⟩ := maximum_backward_eq_of_eq x x δ c rfl
    rw [Tensor.add_apply]
    linear_combination first + second
  refine ⟨?_, ?_, sum⟩
  · apply Tensor.ext
    intro c
    show (Tensor.maximum x x) c = x c
    simp only [Tensor.maximum_apply, Context.maximum_real, max_self]
  · rw [sum]
    show (some (Tensor.map (fun gradient => Numeric.average gradient gradient) δ), none, ()) = _
    congr
    apply Tensor.ext
    intro c
    rw [Tensor.map_apply, Numeric.average_real, add_self_div_two]

/-- Where both inputs of `minimum` are one node, the recorder applies the alias rule, the pullback
of the diagonal map `x ↦ min x x`, which is the identity. With every input flagged it sends the
cotangent `δ` to the first input and nothing to the second, the sum of the two contributions of the
stored backward at the diagonal, which is `δ`. The rounded alias backward is the route
`alias backward`. -/
@[op_cert TorchLean.Op.minimum prepared]
theorem minimum_alias_pullback (x δ : Tensor ℝ s) :
    (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).forward (x, x, ())).1 = x ∧
      ((((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).alias?.get rfl).prepare (x, x, ())
          (Port.Flags.all _)).pullback (δ, ()) =
        (some ((((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
          (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1),
          none, ()) ∧
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
          (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1 =
        δ := by
  have sum : (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).1 +
      (((Op.minimum (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, x, ()) (δ, ())).2.1 = δ := by
    apply Tensor.ext
    intro c
    obtain ⟨first, second⟩ := minimum_backward_eq_of_eq x x δ c rfl
    rw [Tensor.add_apply]
    linear_combination first + second
  refine ⟨?_, ?_, sum⟩
  · apply Tensor.ext
    intro c
    show (Tensor.minimum x x) c = x c
    simp only [Tensor.minimum_apply, Context.minimum_real, min_self]
  · rw [sum]
    show (some (Tensor.map (fun gradient => Numeric.average gradient gradient) δ), none, ()) = _
    congr
    apply Tensor.ext
    intro c
    rw [Tensor.map_apply, Numeric.average_real, add_self_div_two]

/-! ## `clamp` at every tie rule, in its value inputs -/

/-- Off the boundaries where it selects another operand, `min (max q.1 q.2.1) q.2.2` on
`ℝ × ℝ × ℝ` has as derivative the projection onto the operand it selects: `q.2.2` where it lies
below `q.1` or `q.2.1`, and the larger of `q.1` and `q.2.1` where both lie below `q.2.2` and are
distinct. -/
private theorem hasFDerivAt_clamp_prod {a b e : ℝ} (h : e < a ∨ e < b ∨ a ≠ b ∧ a < e ∧ b < e) :
    HasFDerivAt (fun q : ℝ × ℝ × ℝ => Min.min (Max.max q.1 q.2.1) q.2.2)
      ((if b < a ∧ a < e then 1 else 0 : ℝ) • ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ) +
        (if a < b ∧ b < e then 1 else 0 : ℝ) •
          (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)) +
        (if e < a ∨ e < b then 1 else 0 : ℝ) •
          (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)))
      (a, b, e) := by
  rcases h with h | h | ⟨hab, ha, hb⟩
  · rw [ite_eq_right fun h' => by linarith [h'.2], ite_eq_right fun h' => by linarith [h'.1, h'.2],
      ite_eq_left (Or.inl h)]
    refine (ContinuousLinearMap.hasFDerivAt _).congr_of_eventuallyEq ?_
    filter_upwards [continuous_snd.snd.continuousAt.eventually_lt continuous_fst.continuousAt h]
      with q hq
    rw [min_eq_right (hq.le.trans (le_max_left _ _))]
    simp
  · rw [ite_eq_right fun h' => by linarith [h'.1, h'.2], ite_eq_right fun h' => by linarith [h'.2],
      ite_eq_left (Or.inr h)]
    refine (ContinuousLinearMap.hasFDerivAt _).congr_of_eventuallyEq ?_
    filter_upwards [continuous_snd.snd.continuousAt.eventually_lt continuous_snd.fst.continuousAt h]
      with q hq
    rw [min_eq_right (hq.le.trans (le_max_right _ _))]
    simp
  · have hn : ¬(e < a ∨ e < b) := not_or.mpr ⟨not_lt.mpr ha.le, not_lt.mpr hb.le⟩
    rcases hab.lt_or_gt with hab | hab
    · rw [ite_eq_right fun h' => by linarith [h'.1], ite_eq_left ⟨hab, hb⟩, ite_eq_right hn]
      refine (ContinuousLinearMap.hasFDerivAt _).congr_of_eventuallyEq ?_
      filter_upwards [continuous_fst.continuousAt.eventually_lt continuous_snd.fst.continuousAt hab,
        continuous_snd.fst.continuousAt.eventually_lt continuous_snd.snd.continuousAt hb]
        with q h₁ h₂
      rw [max_eq_right h₁.le, min_eq_left h₂.le]
      simp
    · rw [ite_eq_left ⟨hab, ha⟩, ite_eq_right fun h' => by linarith [h'.1], ite_eq_right hn]
      refine (ContinuousLinearMap.hasFDerivAt _).congr_of_eventuallyEq ?_
      filter_upwards [continuous_snd.fst.continuousAt.eventually_lt continuous_fst.continuousAt hab,
        continuous_fst.continuousAt.eventually_lt continuous_snd.snd.continuousAt ha]
        with q h₁ h₂
      rw [max_eq_left h₁.le, min_eq_left h₂.le]
      simp

/-- If `F` applies `f c` to the entries `c` of three tensors and `f c` has partial slopes `d₀ c`,
`d₁ c` and `d₂ c` at `(x c, y c, z c)`, then `F` is differentiable at `(x, (y, z))` on the nested
L2 product, and cotangents that multiply `δ` by the slopes are the adjoint of its derivative
applied to `δ`. -/
private theorem pointwise₃_backward_eq_adjoint
    (F : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) → Tensor ℝ s)
    (f : s.Coord → ℝ × ℝ × ℝ → ℝ) (d₀ d₁ d₂ : s.Coord → ℝ) (x y z δ g₀ g₁ g₂ : Tensor ℝ s)
    (hF : ∀ p c, F p c = f c (p.fst c, p.snd.fst c, p.snd.snd c))
    (hf : ∀ c, HasFDerivAt (f c) (d₀ c • ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ) +
      d₁ c • (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)) +
      d₂ c • (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)))
      (x c, y c, z c))
    (hg₀ : ∀ c, g₀ c = d₀ c * δ c) (hg₁ : ∀ c, g₁ c = d₁ c * δ c)
    (hg₂ : ∀ c, g₂ c = d₂ c * δ c) :
    DifferentiableAt ℝ F (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) ∧
      WithLp.toLp 2 (g₀, WithLp.toLp 2 (g₁, g₂)) =
        (fderiv ℝ F (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z)))).adjoint δ := by
  let D := (Tensor.slopeCLM d₀).comp
      (WithLp.fstL 2 ℝ (Tensor ℝ s) (WithLp 2 (Tensor ℝ s × Tensor ℝ s))) +
    ((Tensor.slopeCLM d₁).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
      (Tensor.slopeCLM d₂).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s))).comp
      (WithLp.sndL 2 ℝ (Tensor ℝ s) (WithLp 2 (Tensor ℝ s × Tensor ℝ s)))
  have hc : ∀ c, HasFDerivAt (fun p => F p c) ((Tensor.coordinateCLM c).comp D)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) := by
    intro c
    let L := ((Tensor.coordinateCLM c).comp
        (WithLp.fstL 2 ℝ (Tensor ℝ s) (WithLp 2 (Tensor ℝ s × Tensor ℝ s)))).prod
      ((((Tensor.coordinateCLM c).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s))).comp
          (WithLp.sndL 2 ℝ (Tensor ℝ s) (WithLp 2 (Tensor ℝ s × Tensor ℝ s)))).prod
        (((Tensor.coordinateCLM c).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s))).comp
          (WithLp.sndL 2 ℝ (Tensor ℝ s) (WithLp 2 (Tensor ℝ s × Tensor ℝ s)))))
    have hp : HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (p.fst c, p.snd.fst c, p.snd.snd c)) L (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) :=
      L.hasFDerivAt
    have h := (hf c).comp (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) hp
    simp only [Function.comp_def, ← hF] at h
    refine h.congr_fderiv (ContinuousLinearMap.ext fun p => ?_)
    simp only [ContinuousLinearMap.comp_apply, IsAddApply.add_apply, IsSMulApply.smul_apply,
      ContinuousLinearMap.prod_apply, ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd',
      smul_eq_mul, L, D, Tensor.coordinateCLM_apply, Tensor.add_apply, slopeCLM_apply,
      WithLp.fstL_apply, WithLp.sndL_apply]
    ring
  have h : HasFDerivAt F D (WithLp.toLp 2 (x, WithLp.toLp 2 (y, z))) :=
    (Tensor.hasFDerivAt_of_coordinates F _ _ hc).congr_fderiv
      (ContinuousLinearMap.ext fun p => Tensor.ext fun c => by
        simp only [Tensor.assemble_apply, ContinuousLinearMap.comp_apply,
          Tensor.coordinateCLM_apply])
  have e (d : s.Coord → ℝ) (g : Tensor ℝ s) (hg : ∀ c, g c = d c * δ c) :
      g = (Tensor.slopeCLM d).adjoint δ := by
    rw [slopeCLM_adjoint]
    exact Tensor.ext fun c => by rw [slopeCLM_apply, hg]
  refine ⟨h.differentiableAt, ?_⟩
  rw [h.fderiv, adjoint_comp_fstL_add_comp_sndL, adjoint_comp_fstL_add_comp_sndL,
    ← e d₀ g₀ hg₀, ← e d₁ g₁ hg₁, ← e d₂ g₂ hg₂]

/-- Away from both bounds, or at every input for bounds with `hi < lo` where the forward is the
constant `hi`, `clamp` at frozen bounds on both sides and every tie rule has its slope map as
derivative, the bounds fixed, and its pullback is the adjoint of the derivative. For `lo < hi`
the one-sided slopes at either bound are zero and one, so no derivative exists there. At
`x c = lo.item = hi.item` the forward is constant near `x`. The mask of `.closed` is one there, so
the set is exact for `.closed`. The mask of `.interior` is zero there, so for `.interior` the
conclusion also holds at such entries and the set is the domain common to all tie rules. -/
@[op_cert TorchLean.Op.clamp derivative 0]
theorem clamp_ties_backward_eq_adjoint (ties : Tensor.ClampTies) (x δ : Tensor ℝ s)
    (lo hi : Tensor ℝ []) (h : hi.item < lo.item ∨ ∀ c, x c ≠ lo.item ∧ x c ≠ hi.item) :
    HasFDerivAt
        (fun y => (((Op.clamp (s := s) .both .frozen ties).rule? (α := ℝ) |>.get rfl).forward
          (y, lo, hi, ())).1)
        (Tensor.slopeCLM fun c => if lo.item < x c ∧ x c < hi.item then 1 else 0) x ∧
      (((Op.clamp (s := s) .both .frozen ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, hi, ())
          (δ, ())).1 =
        (fderiv ℝ
          (fun y => (((Op.clamp (s := s) .both .frozen ties).rule? (α := ℝ) |>.get rfl).forward
            (y, lo, hi, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Min.min hi.item (Max.max lo.item z))
    (fun c => if lo.item < x c ∧ x c < hi.item then 1 else 0) x δ _
    (fun y c => by
      show (Tensor.clampSelect y (Tensor.full s lo.item) (Tensor.full s hi.item) ties) c = _
      rw [Tensor.clampSelect_of_none (α := ℝ) rfl, Tensor.clamp_apply, Tensor.full_apply,
        Tensor.full_apply, Context.clamp_real, max_comm, min_comm])
    (fun c => h.elim
      (fun hlt => by
        rw [ite_eq_right fun h' => (h'.1.trans h'.2).not_gt hlt]
        exact (hasDerivAt_const (x c) hi.item).congr_of_eventuallyEq
          (Filter.Eventually.of_forall fun z => min_eq_left (hlt.le.trans (le_max_left _ z))))
      fun hx => hasDerivAt_clamp (hx c).1 (hx c).2)
    (fun c => by
      show (Tensor.clampDerivative x (Tensor.full s lo.item) (Tensor.full s hi.item) ties * δ) c = _
      cases ties
      · simp only [Tensor.clampDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.zipWith3_apply, Tensor.full_apply]
      all_goals
        have := h.imp_right (· c)
        simp only [Tensor.clampDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.zipWith3_apply, Tensor.full_apply, Context.isAtLeast, Context.isAtMost,
          Context.isGreater, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq,
          Rat.cast_div, Rat.cast_one, Rat.cast_ofNat]
        split_ifs <;> grind)

/-- Away from the bound, `clamp` at a frozen lower bound and every tie rule has its slope map as
derivative, the bound fixed, and its pullback is the adjoint of the derivative. The set is exact,
since at `x c = lo.item` the entry `max (x c + t) lo.item = lo.item + max t 0` has no derivative at
`t = 0`. -/
@[op_cert TorchLean.Op.clamp derivative 0]
theorem clamp_below_backward_eq_adjoint (ties : Tensor.ClampTies) (x δ : Tensor ℝ s)
    (lo : Tensor ℝ []) (h : ∀ c, x c ≠ lo.item) :
    HasFDerivAt
        (fun y => (((Op.clamp (s := s) .below .frozen ties).rule? (α := ℝ) |>.get rfl).forward
          (y, lo, ())).1)
        (Tensor.slopeCLM fun c => if lo.item < x c then 1 else 0) x ∧
      (((Op.clamp (s := s) .below .frozen ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, ())
          (δ, ())).1 =
        (fderiv ℝ
          (fun y => (((Op.clamp (s := s) .below .frozen ties).rule? (α := ℝ) |>.get rfl).forward
            (y, lo, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Max.max lo.item z)
    (fun c => if lo.item < x c then 1 else 0) x δ _
    (fun y c => by
      show (Tensor.clampBelowSelect y (Tensor.full s lo.item) ties) c = _
      rw [Tensor.clampBelowSelect_of_none (α := ℝ) rfl, Tensor.maximum_apply, Tensor.full_apply,
        Context.maximum_real, max_comm])
    (fun c => hasDerivAt_const_max_of_ne (h c).symm)
    (fun c => by
      show (Tensor.clampBelowDerivative x (Tensor.full s lo.item) ties * δ) c = _
      cases ties
      · simp only [Tensor.clampBelowDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.full_apply]
      all_goals
        have := h c
        simp only [Tensor.clampBelowDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.full_apply, Context.isAtLeast, Context.isGreater, Bool.or_eq_true,
          decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat]
        split_ifs <;> grind)

/-- Away from the bound, `clamp` at a frozen upper bound and every tie rule has its slope map as
derivative, the bound fixed, and its pullback is the adjoint of the derivative. The set is exact,
since at `x c = hi.item` the entry `min (x c + t) hi.item = hi.item + min t 0` has no derivative at
`t = 0`. -/
@[op_cert TorchLean.Op.clamp derivative 0]
theorem clamp_above_backward_eq_adjoint (ties : Tensor.ClampTies) (x δ : Tensor ℝ s)
    (hi : Tensor ℝ []) (h : ∀ c, x c ≠ hi.item) :
    HasFDerivAt
        (fun y => (((Op.clamp (s := s) .above .frozen ties).rule? (α := ℝ) |>.get rfl).forward
          (y, hi, ())).1)
        (Tensor.slopeCLM fun c => if x c < hi.item then 1 else 0) x ∧
      (((Op.clamp (s := s) .above .frozen ties).rule? (α := ℝ) |>.get rfl).backward (x, hi, ())
          (δ, ())).1 =
        (fderiv ℝ
          (fun y => (((Op.clamp (s := s) .above .frozen ties).rule? (α := ℝ) |>.get rfl).forward
            (y, hi, ())).1) x).adjoint δ :=
  pointwise_backward_eq_adjoint _ (fun _ z => Min.min hi.item z)
    (fun c => if x c < hi.item then 1 else 0) x δ _
    (fun y c => by
      show (Tensor.clampAboveSelect y (Tensor.full s hi.item) ties) c = _
      rw [Tensor.clampAboveSelect_of_none (α := ℝ) rfl, Tensor.minimum_apply, Tensor.full_apply,
        Context.minimum_real, min_comm])
    (fun c => hasDerivAt_const_min_of_ne (h c).symm)
    (fun c => by
      show (Tensor.clampAboveDerivative x (Tensor.full s hi.item) ties * δ) c = _
      cases ties
      · simp only [Tensor.clampAboveDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.full_apply]
      all_goals
        have := h c
        simp only [Tensor.clampAboveDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.full_apply, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
          decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat]
        split_ifs <;> grind)

/-- Where no entry of `x` equals the entry of `lo`, the stored backward of `clamp` at a tensor
lower bound and every tie rule is the adjoint of the derivative of its forward, jointly in the
input and the bound. The set is exact, since at `x c = lo c` the entry
`max (x c + t) (lo c) = lo c + max t 0` has no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.clamp derivative 0 1]
theorem clamp_below_tensor_backward_eq_adjoint (ties : Tensor.ClampTies) (x lo δ : Tensor ℝ s)
    (h : ∀ c, x c ≠ lo c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (x, lo)) ∧
    WithLp.toLp 2
        ((((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, ())
          (δ, ())).1,
        (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, ())
          (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (x, lo))).adjoint δ := by
  have hp := pointwise₂_backward_eq_adjoint
    (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
      (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).forward
        (p.fst, p.snd, ())).1)
    (fun _ q => Max.max q.1 q.2) (fun c => if lo c ≤ x c then 1 else 0)
    (fun c => if lo c ≤ x c then 0 else 1) x lo δ
    (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, ())
      (δ, ())).1
    (((Op.clamp (s := s) .below .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, lo, ())
      (δ, ())).2.1
    (fun p c => by
      show (Tensor.clampBelowSelect p.fst p.snd ties) c = _
      rw [Tensor.clampBelowSelect_of_none (α := ℝ) rfl, Tensor.maximum_apply,
        Context.maximum_real])
    (fun c => hasFDerivAt_max_of_ne (h c))
    (fun c => by
      show (Tensor.clampBelowDerivative x lo ties * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampBelowDerivative, Tensor.mul_def, Tensor.zipWith_apply,
        Context.isAtLeast, Context.isGreater, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq,
        Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)
    (fun c => by
      show (Tensor.clampAboveDerivative x lo ties.swap * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampAboveDerivative, Tensor.mul_def,
        Tensor.zipWith_apply, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
        decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- Where no entry of `x` equals the entry of `hi`, the stored backward of `clamp` at a tensor
upper bound and every tie rule is the adjoint of the derivative of its forward, jointly in the
input and the bound. The set is exact, since at `x c = hi c` the entry
`min (x c + t) (hi c) = hi c + min t 0` has no derivative at `t = 0`. -/
@[op_cert TorchLean.Op.clamp derivative 0 1]
theorem clamp_above_tensor_backward_eq_adjoint (ties : Tensor.ClampTies) (x hi δ : Tensor ℝ s)
    (h : ∀ c, x c ≠ hi c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
      (WithLp.toLp 2 (x, hi)) ∧
    WithLp.toLp 2
        ((((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, hi, ())
          (δ, ())).1,
        (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, hi, ())
          (δ, ())).2.1) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
        (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd, ())).1)
        (WithLp.toLp 2 (x, hi))).adjoint δ := by
  have hp := pointwise₂_backward_eq_adjoint
    (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) =>
      (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).forward
        (p.fst, p.snd, ())).1)
    (fun _ q => Min.min q.1 q.2) (fun c => if x c ≤ hi c then 1 else 0)
    (fun c => if x c ≤ hi c then 0 else 1) x hi δ
    (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, hi, ())
      (δ, ())).1
    (((Op.clamp (s := s) .above .tensor ties).rule? (α := ℝ) |>.get rfl).backward (x, hi, ())
      (δ, ())).2.1
    (fun p c => by
      show (Tensor.clampAboveSelect p.fst p.snd ties) c = _
      rw [Tensor.clampAboveSelect_of_none (α := ℝ) rfl, Tensor.minimum_apply,
        Context.minimum_real])
    (fun c => hasFDerivAt_min_of_ne (h c))
    (fun c => by
      show (Tensor.clampAboveDerivative x hi ties * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampAboveDerivative, Tensor.mul_def, Tensor.zipWith_apply,
        Context.isAtMost, Context.isGreater, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq,
        Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)
    (fun c => by
      show (Tensor.clampBelowDerivative x hi ties.swap * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampBelowDerivative, Tensor.mul_def,
        Tensor.zipWith_apply, Context.isAtLeast, Context.isGreater, Bool.or_eq_true,
        decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)
  exact ⟨hp.1.differentiableAt, hp.2⟩

/-- Where at each entry `hi` lies below `x` or `lo`, or `x` and `lo` are distinct and both lie
below `hi`, the stored backward of `clamp` at tensor bounds on both sides and every tie rule is
the adjoint of the derivative of its forward, jointly in the input and the bounds. The set is
exact, since elsewhere `x c = lo c` lies below `hi c`, where the `max` has no derivative, or the
larger of `x c` and `lo c` is `hi c`, where the `min` has none. -/
@[op_cert TorchLean.Op.clamp derivative 0 1 2]
theorem clamp_tensor_backward_eq_adjoint (ties : Tensor.ClampTies) (x lo hi δ : Tensor ℝ s)
    (h : ∀ c, hi c < x c ∨ hi c < lo c ∨ x c ≠ lo c ∧ x c < hi c ∧ lo c < hi c) :
    DifferentiableAt ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.clamp (s := s) .both .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
      (WithLp.toLp 2 (x, WithLp.toLp 2 (lo, hi))) ∧
    WithLp.toLp 2
        ((((Op.clamp (s := s) .both .tensor ties).rule? (α := ℝ) |>.get rfl).backward
          (x, lo, hi, ()) (δ, ())).1,
        WithLp.toLp 2
          ((((Op.clamp (s := s) .both .tensor ties).rule? (α := ℝ) |>.get rfl).backward
            (x, lo, hi, ()) (δ, ())).2.1,
          (((Op.clamp (s := s) .both .tensor ties).rule? (α := ℝ) |>.get rfl).backward
            (x, lo, hi, ()) (δ, ())).2.2.1)) =
      (fderiv ℝ (fun p : WithLp 2 (Tensor ℝ s × WithLp 2 (Tensor ℝ s × Tensor ℝ s)) =>
        (((Op.clamp (s := s) .both .tensor ties).rule? (α := ℝ) |>.get rfl).forward
          (p.fst, p.snd.fst, p.snd.snd, ())).1)
        (WithLp.toLp 2 (x, WithLp.toLp 2 (lo, hi)))).adjoint δ :=
  pointwise₃_backward_eq_adjoint _ (fun _ q => Min.min (Max.max q.1 q.2.1) q.2.2)
    (fun c => if lo c < x c ∧ x c < hi c then 1 else 0)
    (fun c => if x c < lo c ∧ lo c < hi c then 1 else 0)
    (fun c => if hi c < x c ∨ hi c < lo c then 1 else 0) x lo hi δ _ _ _
    (fun p c => by
      show (Tensor.clampSelect p.fst p.snd.fst p.snd.snd ties) c = _
      rw [Tensor.clampSelect_of_none (α := ℝ) rfl, Tensor.clamp_apply, Context.clamp_real])
    (fun c => hasFDerivAt_clamp_prod (h c))
    (fun c => by
      show (Tensor.clampDerivative x lo hi ties * δ) c = _
      cases ties
      · simp only [Tensor.clampDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.zipWith3_apply]
      all_goals
        have := h c
        simp only [Tensor.clampDerivative, Tensor.mul_def, Tensor.zipWith_apply,
          Tensor.zipWith3_apply, Context.isAtLeast, Context.isAtMost, Context.isGreater,
          Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, Rat.cast_div,
          Rat.cast_one, Rat.cast_ofNat]
        split_ifs <;> grind)
    (fun c => by
      show (Tensor.clampLowerDerivative x lo hi ties * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampLowerDerivative, Tensor.mul_def, Tensor.zipWith_apply,
        Tensor.zipWith3_apply, Context.isAtMost, Context.isGreater, Bool.or_eq_true,
        decide_eq_true_eq, beq_iff_eq, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)
    (fun c => by
      show (Tensor.clampUpperDerivative x lo hi ties * δ) c = _
      have := h c
      cases ties <;>
      simp only [Tensor.clampUpperDerivative, Tensor.mul_def, Tensor.zipWith_apply,
        Tensor.zipWith3_apply, Context.isAtLeast, Context.isAtMost, Context.isGreater,
        Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq,
        Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] <;>
      split_ifs <;> grind)

/-! ## Conventions at kinks -/

/-- At every input, the stored backward of `relu` is `δ c` where `0 < x c` and zero elsewhere. At
the kink `x c = 0` this is `δ c` times the left derivative `0`. -/
@[op_cert TorchLean.Op.relu convention]
theorem relu_backward_eq (x δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.relu (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 c =
      if 0 < x c then δ c else 0 := by
  show (Tensor.map Activation.reluDeriv x * δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply,
    Activation.reluDeriv, gt_iff_lt, ite_mul, one_mul, zero_mul]

/-- At every input, the stored backward of `abs` is `Real.sign (x c) * δ c`. At the kink
`x c = 0` this is zero, `δ c` times the mean of the one-sided derivatives `-1` and `1`. -/
@[op_cert TorchLean.Op.abs convention]
theorem abs_backward_eq (x δ : Tensor ℝ s) (c : s.Coord) :
    (((Op.abs (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, ()) (δ, ())).1 c =
      Real.sign (x c) * δ c := by
  show (Tensor.sign x * δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.sign_apply, Context.sign_real]

/-- At every input, the stored backward of `leakyReLU` is `δ c` where `0 < x c` and
`slope.item * δ c` elsewhere. At the kink `x c = 0`, for a slope other than `1`, this is `δ c`
times the left derivative `slope.item`. -/
@[op_cert TorchLean.Op.leakyReLU convention]
theorem leakyReLU_backward_eq (x δ : Tensor ℝ s) (slope : Tensor ℝ []) (c : s.Coord) :
    (((Op.leakyReLU (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, slope, ()) (δ, ())).1 c =
      if 0 < x c then δ c else slope.item * δ c := by
  show (Tensor.map (fun z => Activation.leakyReLUDeriv z slope.item) x * δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply,
    Activation.leakyReLUDeriv, gt_iff_lt, ite_mul, one_mul]

/-- At every input, the stored backward of `elu` is `scale.item * δ c` where `0 < x c` and
`alpha.item * scale.item * inputScale.item * Real.exp (x c * inputScale.item) * δ c` elsewhere. At
the kink `x c = 0` this is `δ c` times the left slope `alpha.item * scale.item * inputScale.item`,
as `torch.ops.aten.elu_backward` takes it. -/
@[op_cert TorchLean.Op.elu convention]
theorem elu_backward_eq (x δ : Tensor ℝ s) (alpha scale inputScale : Tensor ℝ []) (c : s.Coord) :
    (((Op.elu (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, alpha, scale, inputScale, ())
        (δ, ())).1 c =
      if 0 < x c then scale.item * δ c
      else alpha.item * scale.item * inputScale.item * Real.exp (x c * inputScale.item) * δ c := by
  show (Tensor.map (fun z => Activation.eluDeriv z alpha.item scale.item inputScale.item) x *
    δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply,
    Activation.eluDeriv, MathFunctions.exp_real, gt_iff_lt, ite_mul]

/-- At every input, the stored backward of `clamp` is `δ c` strictly between the bounds and zero
elsewhere. For `lo.item < hi.item` this is `δ c` times the left derivative `0` at the kink
`x c = lo.item` and `δ c` times the right derivative `0` at the kink `x c = hi.item`. -/
@[op_cert TorchLean.Op.clamp convention]
theorem clamp_backward_eq (x δ : Tensor ℝ s) (lo hi : Tensor ℝ []) (c : s.Coord) :
    (((Op.clamp (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, lo, hi, ()) (δ, ())).1 c =
      if lo.item < x c ∧ x c < hi.item then δ c else 0 := by
  show (Tensor.clampDerivative x (Tensor.full s lo.item) (Tensor.full s hi.item) * δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.clampDerivative_apply,
    Tensor.full_apply, gt_iff_lt, ite_mul, one_mul, zero_mul]

/-- At a zero entry, the stored backward of `smoothAbs` over the reals is zero for every epsilon:
at epsilon zero, where the real `smoothAbs` is `|x|`, `δ c` times the mean of the one-sided
derivatives `-1` and `1`, and at every other epsilon `δ c` times the derivative `0`. In a binary
format it is a NaN at a nonpositive epsilon. -/
@[op_cert TorchLean.Op.smoothAbs convention]
theorem smoothAbs_backward_eq_of_eq_zero (x δ : Tensor ℝ s) (epsilon : Tensor ℝ [])
    (c : s.Coord) (hx : x c = 0) :
    (((Op.smoothAbs (s := s)).rule? (α := ℝ) |>.get rfl).backward (x, epsilon, ())
      (δ, ())).1 c = 0 := by
  show (Tensor.map (fun z => Activation.smoothAbsDeriv z epsilon.item) x * δ) c = _
  simp only [Tensor.mul_def, Tensor.zipWith_apply, Tensor.map_apply,
    Activation.smoothAbsDeriv, hx, zero_div, zero_mul]

end Op

end TorchLean

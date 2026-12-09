/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Elementwise
public import Mathlib.Analysis.SpecialFunctions.Arcosh
public import Mathlib.Analysis.SpecialFunctions.Arsinh
public import Mathlib.Analysis.SpecialFunctions.Complex.Arg
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
public import Mathlib.Basic.Real.Sign

/-!
# Real meanings of the elementwise operators

Over `ℝ` the scalar functions of `TorchLean.Tensor.Elementwise` are the mathematical
functions they round in a binary format: `floor` is `⌊x⌋`, `round` the nearest integer with ties to
even, `tan` is `Real.tan`, `log2` is `Real.logb 2`, and so on. No real number is a NaN or an
infinity, so the NaN branches of `maximum`, `clamp` and `nanToNum` disappear and `maximum` is `max`.
Both branches of ATen's `lerp` are `a + w (b - a)`, `mulDiv a b c` is `a b / c` and every branch of
`mulDivSquare a b c d` is `a b c / d²`, so that `mulDivTangent a b c u v w` is
`u b / c + a v / c - w a b / c²`, and `mulDivTangentBackwardDivisor` and `mulDivTangentJVP` are
its pullback to `c` and its tangent. The arctangent is `Real.arctan`, which is also the polar
angle of `(1, x)`, and the error function is `erf`.

The pullbacks `asinhBackward`, `acoshBackward`, `tanBackward`, `erfBackward` and `rsqrtBackward`
multiply the upstream gradient by the derivative at the input: `(√(1 + x²))⁻¹` for `arsinh`,
`(√(x² - 1))⁻¹` for `arcosh` above one, `1 / cos² x` for `tan` where `cos x ≠ 0`,
`2 / √π · exp (-x²)` for `erf`, and `-(1 / 2) (√x)⁻¹ ^ 3` for `(√x)⁻¹`, zero where `x ≤ 0`.
-/

@[expose] public section

namespace TorchLean.Rounding
variable (x y z : ℝ)

/-- Over `ℝ`, `Rounding.floor x` is `⌊x⌋`. -/
@[simp] theorem floor_real : Rounding.floor x = ⌊x⌋ := rfl

/-- Over `ℝ`, `Rounding.ceil x` is `⌈x⌉`. -/
@[simp] theorem ceil_real : Rounding.ceil x = ⌈x⌉ := rfl

/-- Over `ℝ`, `Rounding.trunc x` is Flocq's `truncRound x`. -/
@[simp] theorem trunc_real : Rounding.trunc x = FloatLib.Floats.Formats.Flocq.truncRound x := rfl

/-- Over `ℝ`, `Rounding.round x` is Flocq's `nearestEven x`. -/
@[simp] theorem round_real : Rounding.round x = FloatLib.Floats.Formats.Flocq.nearestEven x := rfl

end TorchLean.Rounding

namespace TorchLean.Context
variable (x y z : ℝ)

/-- Over `ℝ`, `Context.tan x` is `Real.tan x`. -/
@[simp] theorem tan_real : Context.tan x = Real.tan x := rfl
/-- Over `ℝ`, `Context.exp2 x` is `2 ^ x`. -/
@[simp] theorem exp2_real : Context.exp2 x = (2 : ℝ) ^ x := rfl
/-- Over `ℝ`, `Context.log2 x` is `Real.logb 2 x`. -/
@[simp] theorem log2_real : Context.log2 x = Real.logb 2 x := rfl
/-- Over `ℝ`, `Context.log10 x` is `Real.logb 10 x`. -/
@[simp] theorem log10_real : Context.log10 x = Real.logb 10 x := rfl
/-- Over `ℝ`, `Context.asinh x` is `Real.arsinh x`. -/
@[simp] theorem asinh_real : Context.asinh x = Real.arsinh x := rfl
/-- Over `ℝ`, `Context.acosh x` is `Real.arcosh x`. -/
@[simp] theorem acosh_real : Context.acosh x = Real.arcosh x := rfl
/-- Over `ℝ`, `Context.atanh x` is `Real.artanh x`. -/
@[simp] theorem atanh_real : Context.atanh x = Real.artanh x := rfl
/-- Over `ℝ`, `Context.hypot x y` is `√(x * x + y * y)`. -/
@[simp] theorem hypot_real : Context.hypot x y = √(x * x + y * y) := rfl
end TorchLean.Context

namespace TorchLean.Rounding
variable (x y z : ℝ)

/-- Over `ℝ`, `Rounding.fmod x y` is `x - y * truncRound (x / y)`, with Flocq's `truncRound`. -/
@[simp] theorem fmod_real :
    Rounding.fmod x y = x - y * FloatLib.Floats.Formats.Flocq.truncRound (x / y) := rfl

end TorchLean.Rounding

namespace TorchLean.Context
variable (x y z : ℝ)

/-- No real number is a NaN. -/
@[simp] theorem isNaN_real : Algebraic.isNaN x = false := by
  simp [Algebraic.isNaN]

/-- Over `ℝ` the tie rule of an extremum returns the chosen value. -/
@[simp] theorem extremaTie_real : Algebraic.extremaTie x y z = z := rfl

/-- No real number is an infinity. -/
@[simp] theorem isInf_real : Algebraic.isInf x = false := by
  simp [Algebraic.isInf]

/-- Every real number is finite. -/
@[simp] theorem isFinite_real : Context.isFinite x = true := by
  simp [Context.isFinite]

/-- The real `sign` is `Real.sign`. -/
theorem sign_real : Context.sign x = Real.sign x := by
  unfold Context.sign Real.sign
  rcases lt_trichotomy x 0 with h | h | h
  · simp [h, not_lt.mpr h.le]
  · simp [h, Context.detach]
    rfl
  · simp [h, not_lt.mpr h.le]

/-- The real `maximum` is `max`. -/
theorem maximum_real : Context.maximum x y = max x y :=
  maximum_eq_max isNaN_real extremaTie_real (fun _ _ => Iff.rfl) x y

/-- The real `minimum` is `min`. -/
theorem minimum_real : Context.minimum x y = min x y :=
  minimum_eq_min isNaN_real extremaTie_real (fun _ _ => Iff.rfl) x y

/-- The real `fmax` is `max`. -/
theorem fmax_real : Context.fmax x y = max x y :=
  fmax_eq_max isNaN_real (fun _ _ => Iff.rfl) x y

/-- The real `fmin` is `min`. -/
theorem fmin_real : Context.fmin x y = min x y :=
  fmin_eq_min isNaN_real (fun _ _ => Iff.rfl) x y

/-- The real `clamp` is `min (max x lo) hi`. -/
theorem clamp_real : Context.clamp x y z = min (max x y) z := by
  simp [Context.clamp, maximum_real, minimum_real]

/-- Both branches of the real `lerp` are `a + w (b - a)`. -/
theorem lerp_real : Context.lerp x y z = x + z * (y - x) := by
  unfold Context.lerp
  split_ifs <;> ring

/-- The real `mulDiv` is `a b / c`. -/
theorem mulDiv_real : Algebraic.mulDiv x y z = x * y / z := rfl

/-- Every branch of the real `mulDivSquare` is `a b c / d²`. -/
theorem mulDivSquare_real (w : ℝ) : Context.mulDivSquare x y z w = x * y * z / w ^ 2 := by
  unfold Context.mulDivSquare
  split_ifs <;> simp only [mulDiv_real] <;> ring

/-- The real `mulDivTangent` is the sum of its three terms, `u b / c + a v / c - w a b / c²` at
`(a, b, c) = (x, y, z)` and the tangents `(u, v, w)`: the reals have no checked arithmetic. -/
theorem mulDivTangent_real (u v w : ℝ) :
    Context.mulDivTangent x y z u v w = u * y / z + x * v / z - w * x * y / z ^ 2 := by
  change Algebraic.mulDiv u y z + Algebraic.mulDiv x v z - Context.mulDivSquare w x y z = _
  rw [mulDiv_real, mulDiv_real, mulDivSquare_real]

/-- The real pullback of `g` to `c` of `mulDivTangent a b c u v w` is
`g (2 w a b / c³ - (u b + a v) / c²)` at `(a, b, c) = (x, y, z)`. -/
theorem mulDivTangentBackwardDivisor_real (g u v w : ℝ) :
    Context.mulDivTangentBackwardDivisor g x y z u v w =
      g * (2 * w * x * y / z ^ 3 - (u * y + x * v) / z ^ 2) := by
  change -Algebraic.mulDiv (Context.mulDivTangent x y z u v (w + w)) g z = _
  rw [mulDiv_real, mulDivTangent_real]
  ring

/-- The real tangent of `mulDivTangent a b c u v w` along `(p, q, r, p', q', r')` at
`(a, b, c) = (x, y, z)`. -/
theorem mulDivTangentJVP_real (u v w p q r p' q' r' : ℝ) :
    Context.mulDivTangentJVP x y z u v w p q r p' q' r' =
      (p' * y + u * q + p * v + x * q') / z -
        ((u * y + x * v) * r + r' * x * y + w * (p * y + x * q)) / z ^ 2 +
        2 * w * x * y * r / z ^ 3 := by
  change Context.mulDivTangent x y z p' q' r' + Context.mulDivTangent p y z 0 v w +
    Context.mulDivTangent q x z 0 u w -
    Algebraic.mulDiv (Context.mulDivTangent x y z u v (w + w)) r z = _
  simp only [mulDivTangent_real, mulDiv_real]
  ring

/-- The real `frac` is `x - trunc x`. -/
theorem frac_real : Context.frac x = x - FloatLib.Floats.Formats.Flocq.truncRound x := rfl

end TorchLean.Context

namespace TorchLean.InverseTrig
variable (x y z : ℝ)

/-- The real arctangent is `Real.arctan`. -/
@[simp] theorem atan_real : InverseTrig.atan x = Real.arctan x := rfl

/-- The polar angle of `(1, x)` is the arctangent of `x`. -/
theorem atan2_one_real : InverseTrig.atan2 x 1 = Real.arctan x := by
  change Complex.arg ⟨1, x⟩ = _
  rw [Complex.arg_of_re_nonneg (by norm_num), Real.arctan_eq_arcsin, Complex.norm_def,
    Complex.normSq_mk]
  congr 3
  ring

end TorchLean.InverseTrig

namespace TorchLean.Context
variable (x y z : ℝ)

/-- `nanToNum` leaves every real number unchanged. -/
@[simp] theorem nanToNum_real (nan posinf neginf : ℝ) :
    Context.nanToNum x nan posinf neginf = x :=
  nanToNum_of_isFinite (isFinite_real x) nan posinf neginf

end TorchLean.Context

namespace TorchLean.Tensor

/-- The pullback of `asinh` at `x` is `arsinh' x · g`. -/
theorem asinhBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord) :
    HasDerivAt Real.arsinh (√(1 + x c ^ 2))⁻¹ (x c) ∧
      asinhBackward x g c = (√(1 + x c ^ 2))⁻¹ * g c := by
  refine ⟨Real.hasDerivAt_arsinh (x c), ?_⟩
  simp only [asinhBackward, Tensor.zipWith_apply]
  change g c / √(x c * x c + 1 * 1) = _
  rw [show x c * x c + 1 * 1 = 1 + x c ^ 2 by ring, div_eq_inv_mul]

/-- Above one, the pullback of `acosh` at `x` is `arcosh' x · g`. -/
theorem acoshBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord) (hx : 1 < x c) :
    HasDerivAt Real.arcosh (√(x c ^ 2 - 1))⁻¹ (x c) ∧
      acoshBackward x g c = (√(x c ^ 2 - 1))⁻¹ * g c := by
  refine ⟨Real.hasDerivAt_arcosh hx, ?_⟩
  simp only [acoshBackward, Tensor.zipWith_apply]
  change g c / (√(x c - 1) * √(x c - (0 - 1))) = _
  rw [← Real.sqrt_mul (by linarith), show (x c - 1) * (x c - (0 - 1)) = x c ^ 2 - 1 by ring,
    div_eq_inv_mul]

/-- Where `cos x ≠ 0`, the pullback of `tan` at `x` is `tan' x · g`. -/
theorem tanBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord)
    (hx : Real.cos (x c) ≠ 0) :
    HasDerivAt Real.tan (1 / Real.cos (x c) ^ 2) (x c) ∧
      tanBackward x g c = 1 / Real.cos (x c) ^ 2 * g c := by
  refine ⟨Real.hasDerivAt_tan hx, ?_⟩
  simp only [tanBackward, Tensor.zipWith_apply]
  change g c * (1 + Real.tan (x c) * Real.tan (x c)) = _
  rw [show 1 + Real.tan (x c) * Real.tan (x c) = 1 / Real.cos (x c) ^ 2 by
    rw [one_div, ← Real.inv_one_add_tan_sq hx, inv_inv, sq], mul_comm]

/-- The pullback of `erf` at `x` is `erf' x · g`. -/
theorem erfBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord) :
    HasDerivAt TorchLean.erf (2 / √Real.pi * Real.exp (-x c ^ 2)) (x c) ∧
      erfBackward x g c = 2 / √Real.pi * Real.exp (-x c ^ 2) * g c := by
  refine ⟨hasDerivAt_erf (x c), ?_⟩
  simp only [erfBackward, Tensor.zipWith_apply]
  change (1 + 1) / √Real.pi * Real.exp (-(x c * x c)) * g c = _
  rw [show (1 : ℝ) + 1 = 2 by norm_num, show -(x c * x c) = -x c ^ 2 by ring]

/-- The pullback of `square` at `x` is `2 x · g`. -/
theorem squareBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord) :
    squareBackward x g c = 2 * x c * g c := by
  simp only [squareBackward, Tensor.zipWith_apply, Context.mulDiv_real]
  change x c * g c / ((1 / 2 : ℚ) : ℝ) = _
  push_cast
  ring

/-- The pullback of `rsqrt` at `x` is `-(1 / 2) (√x)⁻¹ ^ 3 · g`, the derivative of `(√x)⁻¹` times
`g` away from zero. Where `x ≤ 0` both are zero, since Mathlib sets `√x = 0` there. -/
theorem rsqrtBackward_real {s : Shape} (x g : Tensor ℝ s) (c : s.Coord) :
    rsqrtBackward x g c = -(1 / 2) * (√(x c))⁻¹ ^ 3 * g c := by
  simp only [rsqrtBackward, Tensor.zipWith_apply]
  change -Algebraic.mulDiv (g c) (((1 / 2 : ℚ) : ℝ) * (1 / √(x c))) (x c) = _
  rw [Context.mulDiv_real]
  push_cast
  rcases le_or_gt (x c) 0 with h | h
  · simp [Real.sqrt_eq_zero_of_nonpos h]
  · have hx : x c = √(x c) ^ 2 := (Real.sq_sqrt h.le).symm
    have hr : √(x c) ≠ 0 := (Real.sqrt_pos.mpr h).ne'
    generalize √(x c) = r at hx hr ⊢
    rw [hx]
    field_simp

end TorchLean.Tensor

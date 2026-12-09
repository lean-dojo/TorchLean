/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Cert
public import TorchLean.NN.Gradients.Activation
public import TorchLean.NN.FDeriv.TensorCoordinates
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.Euclidean
public import Mathlib.Analysis.Calculus.Deriv.Abs
public import Mathlib.Analysis.InnerProductSpace.ProdL2
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv

/-!
# Slope maps and the derivatives of pointwise maps

A pointwise operator applies a real function at every entry, `f c` at the entry `c`. Where `f c` has
derivative `d c` at each entry `x c`, the Fréchet derivative of the forward map at `x` is the slope
map `slopeCLM d`, which multiplies each entry by its slope. The slope map is self-adjoint for the
Euclidean inner product of the tensors, so a pullback that multiplies the cotangent by the same
slopes is the adjoint of the derivative (`pointwise_backward_eq_adjoint`). Each certificate states
both facts: the slope map is the derivative at `x`, and the pullback is its adjoint. A binary
operator that applies `f c` to the entries of two tensors has as derivative, on their L2 product,
the sum of the slope maps of its two partial slopes, and its pair of pullbacks is the adjoint
(`pointwise₂_backward_eq_adjoint`). That adjoint splits by `adjoint_comp_fstL_add_comp_sndL`, which
maps the adjoint of `A ∘ fst + B ∘ snd` to the pair of the adjoints of `A` and `B`. An operator of a
family of `n` tensors, on their L2 product `PiLp 2`, has as derivative the map whose entry `c` is
the sum of the partial slopes at `c` times the entries `c` of the inputs, and the family of
pullbacks that multiply the cotangent by the slopes is its adjoint
(`pointwisePi_backward_eq_adjoint`).

The scalar derivatives that the certificates use and Mathlib does not state in this form are here
too: the inverse hyperbolic tangent on `(-1, 1)` (`hasDerivAt_artanh`), the exact GELU
(`hasDerivAt_geluErf`), `clamp` away from both bounds (`hasDerivAt_clamp`), and the maximum and
minimum with a constant away from a tie (`hasDerivAt_const_max_of_ne`, `hasDerivAt_const_min_of_ne`,
`hasDerivAt_max_const_of_ne` and `hasDerivAt_min_const_of_ne`).

The certificates are registered with `op_cert` at every shape, with a frozen coefficient, bound,
epsilon or replacement value held fixed, on these domains, at every entry:

* Everywhere: `exp`, `exp2`, `expm1`, `sin`, `cos`, `neg`, `square`, `sinh`, `cosh`, `sigmoid`,
  `tanh`, `silu`, the tanh and the exact `gelu`, `asinh`, `atan`, `erf`, `scale`, `nanToNum` and
  `softplus` at its smooth tail.
* Away from zero: `log`, `log2`, `log10`, `reciprocal`, `sqrt` at both policies, `rsqrt`, `abs`
  and `relu`, `leakyReLU` for every coefficient, everywhere at coefficient one, and `elu` for all
  scalars, everywhere where `alpha * scale * input_scale = scale`. `sqrt .clampNegative` and
  `rsqrt` also have a certificate for positive entries, a case of the one away from zero.
* On other domains: `log1p` away from `-1`, `acosh` above one, `atanh` on `(-1, 1)`, `asin` and
  `acos` away from `-1` and `1`, `tan` where the cosine is nonzero, `safeInv` where `x + ε` is
  nonzero, `clamp` away from both bounds (everywhere for `hi ≤ lo`, where it is the constant `hi`),
  `safeLogSoftplus` where `softplus x + ε` is nonzero, `smoothAbs` where `x * x + ε` is nonzero,
  and `softplus` at its linear tail away from `x * beta = threshold`, at every `x` where
  `beta = 0`.
* In both inputs together: `add`, `sub` and `mul` everywhere, and true `div` where every entry of
  the denominator is nonzero.
* In one input, the other fixed: true `div` in its first input for every denominator, zero
  entries included, `safeDiv` in its first input (its divisor is a frozen port), and `maximum` and
  `minimum` in either input away from ties.

These derivative certificates exclude the kinks, the poles and the edges of the real domains. At
some of these points a `convention` certificate states the stored backward, which claims no
derivative there: `TorchLean.NN.Op.Piecewise` at the kinks of `relu`, `abs`, `elu`, `leakyReLU`,
`clamp`, `maximum` and `minimum` and at a zero entry of `smoothAbs`, `TorchLean.NN.Op.Elementwise`
for `sqrt` and `rsqrt` at zero and below, and `TorchLean.NN.Op.Rounding` for `div` at a zero
denominator. `TorchLean.NN.Op.Rounding` also certifies `sign` and the rounding operators: the
derivative off their jumps, and the stored zero pullback as a convention. The kinks are `relu` and
`abs` at zero, `elu` at zero where `alpha * scale * input_scale ≠ scale`, `leakyReLU` at zero for a
coefficient other than one, `clamp` at a bound for `lo < hi`, and `maximum` and `minimum` at a tie.
The poles are `log`, `log2`, `log10` and `reciprocal` at zero, `log1p` at `-1`, `tan` where the
cosine vanishes, `safeInv` where `x + ε` vanishes, `safeLogSoftplus` where `softplus x + ε`
vanishes, and `div` in its second input at a zero denominator. The edges of the real domains and the
points beyond them are `sqrt` at both policies and `rsqrt` at zero, `smoothAbs` where `x * x + ε`
vanishes, `acosh` at one and below, `atanh` outside `(-1, 1)`, and `asin` and `acos` at `-1` and
`1`. Below zero both real roots, `√x` and the clamped `√(max x 0)`, and `rsqrt`, Lean's `1 / √x`,
are zero, so the slope zero is their derivative there. Beyond the other edges the stored slope need
not be the derivative of the real forward: below one the real `acosh` is `log x`, with derivative
`2` at `1/2`, where the slope is zero. `softplus`'s certificates hold at every `beta`: at `beta = 0`
the real forward of the smooth form is the constant `0` (`t / 0 = 0`) and its slope is `0`. They
exclude the threshold of its linear tail, `x * beta = threshold` at `beta ≠ 0`, where the forward
jumps from `softplus threshold / beta` to `x`.

At every input, the forward-mode rule `jvp?` of `relu`, `sigmoid`, `tanh`, `exp`, `square`,
`log`, `abs`, `reciprocal`, `sqrt` in both modes and `div` is adjoint to the pullback, registered
as an `algebraic` certificate (`relu_jvp_adjoint`, `sigmoid_jvp_adjoint`, `tanh_jvp_adjoint`,
`exp_jvp_adjoint`, `square_jvp_adjoint`, `log_jvp_adjoint`, `abs_jvp_adjoint`,
`reciprocal_jvp_adjoint`, `sqrt_jvp_adjoint`, `sqrt_clampNegative_jvp_adjoint`,
`div_jvp_adjoint`); the first five multiply the tangent and the cotangent by the same slopes
(`dot_slope_comm`). A tape node of these arms takes that rule as its JVP and needs a derivative
certificate only where it claims a derivative.

The certificates are in `TorchLean.NN.Op.Pointwise.Everywhere`,
`TorchLean.NN.Op.Pointwise.Domain` and `TorchLean.NN.Op.Pointwise.Binary`, and the forward-mode
rules in `TorchLean.NN.Op.Pointwise.ForwardMode`; each imports this module.
-/

@[expose] public section

namespace TorchLean.Tensor
variable {s : Shape}

/-- Multiplying each entry by its slope `d c`, as a continuous linear map on real tensors. -/
noncomputable def slopeCLM (d : s.Coord → ℝ) : Tensor ℝ s →L[ℝ] Tensor ℝ s :=
  Tensor.assemble fun c => d c • Tensor.coordinateCLM c

end TorchLean.Tensor

namespace TorchLean.Op
open TorchLean.Tensor
variable {s : Shape}

/-- The slope map multiplies each entry by its slope. -/
@[simp] theorem slopeCLM_apply (d : s.Coord → ℝ) (y : Tensor ℝ s) (c : s.Coord) :
    Tensor.slopeCLM d y c = d c * y c := by
  simp [Tensor.slopeCLM]

/-- The slope map is self-adjoint. -/
theorem slopeCLM_adjoint (d : s.Coord → ℝ) : (Tensor.slopeCLM d).adjoint = Tensor.slopeCLM d := by
  refine ((ContinuousLinearMap.eq_adjoint_iff (Tensor.slopeCLM d) (Tensor.slopeCLM d)).mpr ?_).symm
  intro u v
  simp only [Tensor.inner_eq_sum, slopeCLM_apply]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- A map that applies `f c` at each entry `c`, where `f c` has derivative `d c` at `x c`, has the
slope map of `d` as derivative at `x`. -/
theorem pointwise_hasFDerivAt (F : Tensor ℝ s → Tensor ℝ s) (f : s.Coord → ℝ → ℝ)
    (d : s.Coord → ℝ) (x : Tensor ℝ s) (hF : ∀ y c, F y c = f c (y c))
    (hf : ∀ c, HasDerivAt (f c) (d c) (x c)) :
    HasFDerivAt F (Tensor.slopeCLM d) x := by
  refine Tensor.hasFDerivAt_of_coordinates F _ x fun c => ?_
  have h := (hf c).comp_hasFDerivAt x (Tensor.coordinateCLM c).hasFDerivAt
  simpa only [Function.comp_def, Tensor.coordinateCLM_apply, ← hF] using h

/-- If `F` applies `f c` at each entry `c` and `f c` has derivative `d c` at `x c`, then the slope
map of `d` is the derivative of `F` at `x`, and a cotangent `g` that multiplies `δ` by the same
slopes is the adjoint of that derivative applied to `δ`. -/
theorem pointwise_backward_eq_adjoint (F : Tensor ℝ s → Tensor ℝ s) (f : s.Coord → ℝ → ℝ)
    (d : s.Coord → ℝ) (x δ g : Tensor ℝ s) (hF : ∀ y c, F y c = f c (y c))
    (hf : ∀ c, HasDerivAt (f c) (d c) (x c)) (hg : ∀ c, g c = d c * δ c) :
    HasFDerivAt F (Tensor.slopeCLM d) x ∧ g = (fderiv ℝ F x).adjoint δ := by
  have h := pointwise_hasFDerivAt F f d x hF hf
  refine ⟨h, ?_⟩
  rw [h.fderiv, slopeCLM_adjoint]
  apply Tensor.ext
  intro c
  rw [slopeCLM_apply, hg]

/-! ## Two inputs -/

/-- On an L2 product, the adjoint of `A ∘ fst + B ∘ snd` maps `δ` to the pair of the adjoints of
`A` and `B` at `δ`. -/
theorem adjoint_comp_fstL_add_comp_sndL {X Y Z : Type*} [NormedAddCommGroup X]
    [InnerProductSpace ℝ X] [CompleteSpace X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
    [CompleteSpace Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [CompleteSpace Z]
    (A : X →L[ℝ] Z) (B : Y →L[ℝ] Z) (δ : Z) :
    (A.comp (WithLp.fstL 2 ℝ X Y) + B.comp (WithLp.sndL 2 ℝ X Y)).adjoint δ =
      WithLp.toLp 2 (A.adjoint δ, B.adjoint δ) := by
  refine (ext_inner_left ℝ fun q => ?_).symm
  rw [ContinuousLinearMap.adjoint_inner_right, WithLp.prod_inner_apply, IsAddApply.add_apply,
    inner_add_left]
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.adjoint_inner_right,
    WithLp.fstL_apply, WithLp.sndL_apply]
  rfl

/-- A map that applies `f c` to the entries `c` of two tensors, where `f c` has partial slopes
`d₀ c` and `d₁ c` at `(x c, y c)`, has the sum of the two slope maps on the L2 product as
derivative at `(x, y)`. -/
theorem pointwise₂_hasFDerivAt (F : WithLp 2 (Tensor ℝ s × Tensor ℝ s) → Tensor ℝ s)
    (f : s.Coord → ℝ × ℝ → ℝ) (d₀ d₁ : s.Coord → ℝ) (x y : Tensor ℝ s)
    (hF : ∀ p c, F p c = f c (p.fst c, p.snd c))
    (hf : ∀ c, HasFDerivAt (f c)
      (d₀ c • ContinuousLinearMap.fst ℝ ℝ ℝ + d₁ c • ContinuousLinearMap.snd ℝ ℝ ℝ) (x c, y c)) :
    HasFDerivAt F ((Tensor.slopeCLM d₀).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
      (Tensor.slopeCLM d₁).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
          (WithLp.toLp 2 (x, y)) := by
  have hc : ∀ c, HasFDerivAt (fun p => F p c)
      (d₀ c • (Tensor.coordinateCLM c).comp
          (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
        d₁ c • (Tensor.coordinateCLM c).comp
          (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s))) (WithLp.toLp 2 (x, y)) := by
    intro c
    let L := ((Tensor.coordinateCLM c).comp
        (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s))).prod
      ((Tensor.coordinateCLM c).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
    have hp : HasFDerivAt (fun p : WithLp 2 (Tensor ℝ s × Tensor ℝ s) => (p.fst c, p.snd c)) L
        (WithLp.toLp 2 (x, y)) :=
      L.hasFDerivAt
    have h := (hf c).comp (WithLp.toLp 2 (x, y)) hp
    simp only [Function.comp_def, ← hF] at h
    refine h.congr_fderiv (ContinuousLinearMap.ext fun p => ?_)
    simp only [ContinuousLinearMap.comp_apply, IsAddApply.add_apply, IsSMulApply.smul_apply,
      ContinuousLinearMap.prod_apply, ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd',
      smul_eq_mul, L]
  refine (Tensor.hasFDerivAt_of_coordinates F _ _ hc).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun p => Tensor.ext fun c => ?_
  simp only [Tensor.assemble_apply, IsAddApply.add_apply, IsSMulApply.smul_apply,
    ContinuousLinearMap.comp_apply,
    Tensor.coordinateCLM_apply, smul_eq_mul, Tensor.add_apply, slopeCLM_apply]

/-- If `F` applies `f c` to the entries `c` of two tensors and `f c` has partial slopes `d₀ c` and
`d₁ c` at `(x c, y c)`, then the sum of the two slope maps on the L2 product is the derivative of
`F` at `(x, y)`, and cotangents `g₀` and `g₁` that multiply `δ` by the slopes are the adjoint of
that derivative applied to `δ`. -/
theorem pointwise₂_backward_eq_adjoint (F : WithLp 2 (Tensor ℝ s × Tensor ℝ s) → Tensor ℝ s)
    (f : s.Coord → ℝ × ℝ → ℝ) (d₀ d₁ : s.Coord → ℝ) (x y δ g₀ g₁ : Tensor ℝ s)
    (hF : ∀ p c, F p c = f c (p.fst c, p.snd c))
    (hf : ∀ c, HasFDerivAt (f c)
      (d₀ c • ContinuousLinearMap.fst ℝ ℝ ℝ + d₁ c • ContinuousLinearMap.snd ℝ ℝ ℝ) (x c, y c))
    (hg₀ : ∀ c, g₀ c = d₀ c * δ c) (hg₁ : ∀ c, g₁ c = d₁ c * δ c) :
    HasFDerivAt F ((Tensor.slopeCLM d₀).comp (WithLp.fstL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)) +
        (Tensor.slopeCLM d₁).comp (WithLp.sndL 2 ℝ (Tensor ℝ s) (Tensor ℝ s)))
            (WithLp.toLp 2 (x, y)) ∧
      WithLp.toLp 2 (g₀, g₁) = (fderiv ℝ F (WithLp.toLp 2 (x, y))).adjoint δ := by
  have h := pointwise₂_hasFDerivAt F f d₀ d₁ x y hF hf
  refine ⟨h, ?_⟩
  have h₀ : g₀ = (Tensor.slopeCLM d₀).adjoint δ := by
    rw [slopeCLM_adjoint]
    exact Tensor.ext fun c => by rw [slopeCLM_apply, hg₀]
  have h₁ : g₁ = (Tensor.slopeCLM d₁).adjoint δ := by
    rw [slopeCLM_adjoint]
    exact Tensor.ext fun c => by rw [slopeCLM_apply, hg₁]
  rw [h.fderiv, h₀, h₁, adjoint_comp_fstL_add_comp_sndL]

/-! ## A family of inputs -/

/-- If `F` applies `f c` to the entries `c` of a family `x` of `n` tensors and `f c` has partial
slopes `d i c` at `fun i => x i c`, then the map whose entry `c` is `∑ i, d i c * p i c` at `p` is
the derivative of `F` at `x` on the L2 product, and a family of cotangents `g i` that multiply `δ`
by the slopes `d i` is the adjoint of that derivative applied to `δ`. -/
theorem pointwisePi_backward_eq_adjoint {n : ℕ}
    (F : PiLp 2 (fun _ : Fin n => Tensor ℝ s) → Tensor ℝ s) (f : s.Coord → (Fin n → ℝ) → ℝ)
    (d : Fin n → s.Coord → ℝ) (x : Fin n → Tensor ℝ s) (δ : Tensor ℝ s)
    (g : Fin n → Tensor ℝ s) (hF : ∀ p c, F p c = f c fun i => p i c)
    (hf : ∀ c, HasFDerivAt (f c)
      (∑ i, d i c • (ContinuousLinearMap.proj i : (Fin n → ℝ) →L[ℝ] ℝ)) fun i => x i c)
    (hg : ∀ i c, g i c = d i c * δ c) :
    HasFDerivAt F (Tensor.assemble fun c =>
        ∑ i, d i c • (Tensor.coordinateCLM c).comp (PiLp.proj 2 (fun _ => Tensor ℝ s) i))
      (WithLp.toLp 2 x) ∧
      WithLp.toLp 2 g = (fderiv ℝ F (WithLp.toLp 2 x)).adjoint δ := by
  -- Entry `c` of `F` is `f c` after the linear map that reads the entries `c` of the inputs.
  let L := fun c => ContinuousLinearMap.pi fun i =>
    (Tensor.coordinateCLM c).comp (PiLp.proj 2 (fun _ : Fin n => Tensor ℝ s) i)
  have hc : ∀ c, HasFDerivAt (fun p => F p c)
      (∑ i, d i c • (Tensor.coordinateCLM c).comp (PiLp.proj 2 (fun _ => Tensor ℝ s) i))
      (WithLp.toLp 2 x) := fun c => by
    have hp : HasFDerivAt (fun p : PiLp 2 (fun _ : Fin n => Tensor ℝ s) => fun i => p i c) (L c)
        (WithLp.toLp 2 x) :=
      (L c).hasFDerivAt
    have h := (hf c).comp (WithLp.toLp 2 x) hp
    simp only [Function.comp_def, ← hF] at h
    refine h.congr_fderiv (ContinuousLinearMap.ext fun p => ?_)
    simp only [ContinuousLinearMap.comp_apply, FunLike.coe_sum, Finset.sum_apply,
      IsSMulApply.smul_apply, ContinuousLinearMap.proj_apply, ContinuousLinearMap.pi_apply, L]
  have h := Tensor.hasFDerivAt_of_coordinates F _ _ hc
  refine ⟨h, ?_⟩
  rw [h.fderiv]
  refine (ext_inner_left ℝ fun q => ?_).symm
  rw [ContinuousLinearMap.adjoint_inner_right, PiLp.inner_apply, Tensor.inner_eq_sum]
  simp only [Tensor.assemble_apply, FunLike.coe_sum, Finset.sum_apply,
    IsSMulApply.smul_apply, ContinuousLinearMap.comp_apply, Tensor.coordinateCLM_apply,
    PiLp.proj_apply, smul_eq_mul, Finset.sum_mul, Tensor.inner_eq_sum, hg]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun c _ => by ring

/-! ## Scalar derivatives -/

/-- On `(-1, 1)` the inverse hyperbolic tangent has derivative `(1 - x ^ 2)⁻¹`. -/
theorem hasDerivAt_artanh {x : ℝ} (hx : |x| < 1) : HasDerivAt Real.artanh (1 - x ^ 2)⁻¹ x := by
  obtain ⟨h₁, h₂⟩ := abs_lt.mp hx
  have hp : (1 : ℝ) + x ≠ 0 := by linarith
  have hm : (1 : ℝ) - x ≠ 0 := by linarith
  have h : HasDerivAt (fun y => 1 / 2 * (Real.log (1 + y) - Real.log (1 - y)))
      (1 / 2 * (1 / (1 + x) - -1 / (1 - x))) x :=
    ((((hasDerivAt_id' x).const_add 1).log hp).sub
      (((hasDerivAt_id' x).const_sub 1).log hm)).const_mul (1 / 2)
  refine (h.congr_deriv ?_).congr_of_eventuallyEq ?_
  · rw [show (1 : ℝ) - x ^ 2 = (1 + x) * (1 - x) by ring]
    field_simp
    ring
  · filter_upwards [Ioo_mem_nhds h₁ h₂] with y hy
    have hp' : (1 : ℝ) + y ≠ 0 := by linarith [hy.1]
    have hm' : (1 : ℝ) - y ≠ 0 := by linarith [hy.2]
    rw [Real.artanh_eq_half_log ⟨hy.1.le, hy.2.le⟩, Real.log_div hp' hm']

/-- The exact GELU `z / 2 * (1 + erf (z / √2))` has derivative `Φ x + x φ x`, with `Φ` the standard
normal distribution function and `φ` its density. -/
theorem hasDerivAt_geluErf (x : ℝ) :
    HasDerivAt (fun z => z / 2 * (1 + TorchLean.erf (z / √2)))
      ((1 + TorchLean.erf (x / √2)) / 2 + x * Real.exp (-x ^ 2 / 2) /
          √(2 * Real.pi)) x := by
  have he := (hasDerivAt_erf (x / √2)).comp x ((hasDerivAt_id' x).div_const √2)
  have h : HasDerivAt (fun z => z / 2 * (1 + TorchLean.erf (z / √2)))
      (1 / 2 * (1 + TorchLean.erf (x / √2)) +
        x / 2 * (2 / √Real.pi * Real.exp (-(x / √2) ^ 2) * (1 / √2))) x :=
    ((hasDerivAt_id' x).div_const 2).mul (he.const_add 1)
  refine h.congr_deriv ?_
  have h2 : (√2 : ℝ) ≠ 0 := by positivity
  have hpi : √Real.pi ≠ 0 := (Real.sqrt_pos.mpr Real.pi_pos).ne'
  have hsq : -(x / √2) ^ 2 = -x ^ 2 / 2 := by
    rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    ring
  rw [hsq, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2) Real.pi]
  field_simp

/-- Away from both bounds, `z ↦ min hi (max lo z)` has derivative one strictly between the
bounds and zero elsewhere. -/
theorem hasDerivAt_clamp {lo hi x : ℝ} (hlo : x ≠ lo) (hhi : x ≠ hi) :
    HasDerivAt (fun z => Min.min hi (Max.max lo z)) (if lo < x ∧ x < hi then 1 else 0) x := by
  by_cases h : lo < x ∧ x < hi
  · rw [ite_eq_left h]
    refine (hasDerivAt_id' x).congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds h.1 h.2] with z hz
    rw [max_eq_right (le_of_lt hz.1), min_eq_right (le_of_lt hz.2)]
  · rw [ite_eq_right h]
    rcases hlo.lt_or_gt with h₁ | h₁
    · refine (hasDerivAt_const x (Min.min hi lo)).congr_of_eventuallyEq ?_
      filter_upwards [Iio_mem_nhds h₁] with z hz
      rw [max_eq_left (le_of_lt hz)]
    · have h₂ : hi < x := lt_of_le_of_ne (not_lt.mp fun h' => h ⟨h₁, h'⟩) hhi.symm
      refine (hasDerivAt_const x hi).congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds h₂] with z hz
      exact min_eq_left (le_trans (le_of_lt hz) (le_max_right lo z))

/-- Away from ties, `z ↦ max a z` has derivative one above `a` and zero below. -/
theorem hasDerivAt_const_max_of_ne {a y : ℝ} (h : a ≠ y) :
    HasDerivAt (fun z => Max.max a z) (if a < y then 1 else 0) y := by
  rcases h.lt_or_gt with h | h
  · rw [ite_eq_left h]
    refine (hasDerivAt_id' y).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds h] with z hz
    exact max_eq_right (le_of_lt hz)
  · rw [ite_eq_right (not_lt.mpr h.le)]
    refine (hasDerivAt_const y a).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds h] with z hz
    exact max_eq_left (le_of_lt hz)

/-- Away from ties, `z ↦ min a z` has derivative one below `a` and zero above. -/
theorem hasDerivAt_const_min_of_ne {a y : ℝ} (h : a ≠ y) :
    HasDerivAt (fun z => Min.min a z) (if y < a then 1 else 0) y := by
  rcases h.lt_or_gt with h | h
  · rw [ite_eq_right (not_lt.mpr h.le)]
    refine (hasDerivAt_const y a).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds h] with z hz
    exact min_eq_left (le_of_lt hz)
  · rw [ite_eq_left h]
    refine (hasDerivAt_id' y).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds h] with z hz
    exact min_eq_right (le_of_lt hz)

/-- Away from ties, `z ↦ max z a` has derivative one above `a` and zero below. -/
theorem hasDerivAt_max_const_of_ne {a y : ℝ} (h : a ≠ y) :
    HasDerivAt (fun z => Max.max z a) (if a < y then 1 else 0) y :=
  (hasDerivAt_const_max_of_ne h).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun z => max_comm z a)

/-- Away from ties, `z ↦ min z a` has derivative one below `a` and zero above. -/
theorem hasDerivAt_min_const_of_ne {a y : ℝ} (h : a ≠ y) :
    HasDerivAt (fun z => Min.min z a) (if y < a then 1 else 0) y :=
  (hasDerivAt_const_min_of_ne h).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun z => min_comm z a)

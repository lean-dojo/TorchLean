/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.VAE
public import Mathlib.Probability.Distributions.Gaussian.Real
public import TorchLean.Tensor.Reduce.Sum
public import TorchLean.Tensor.Numeric.Real
public import TorchLean.Tensor.Context.Real

/-!
# VAE theory

This file proves facts about TorchLean's VAE spec over `ℝ`.

The clamp and the stabilized terms of the KL term `TorchLean.VAE.klToStandard` cancel at every
coordinate, so its value is the closed form $\exp v+\mu^2-1-v$ summed over the coordinates and
divided by twice the reduction's count (`klToStandard_eq_sum`). It is nonnegative, it vanishes
exactly at zero mean and zero log-variance, and the β-VAE objective is monotone in β. The scalar
reparameterization law states that $\mu+\sigma\varepsilon\sim\mathcal{N}(\mu,\sigma^2)$ when
$\varepsilon\sim\mathcal{N}(0,1)$.

The β-VAE loss decomposition `loss_def` holds at every scalar type, so it is proved with the spec
in `TorchLean.NN.Models.VAE`. Nothing here proves an evidence lower bound or identifies the
tensor loss with a probabilistic expectation.

The closed form is Appendix B of Kingma and Welling. Each summand of their
$-D_{\mathrm{KL}}=\tfrac12\sum_j(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2)$ is minus our
$\exp v+\mu^2-1-v$ at $v=\log\sigma_j^2$. `scalar_reparameterization_law` is the univariate
Gaussian example of their Section 2.4.

References:
- Diederik P. Kingma and Max Welling (2014), "Auto-Encoding Variational Bayes", ICLR 2014,
  arXiv:1312.6114, Section 2.4 and Appendix B.
- Danilo J. Rezende, Shakir Mohamed, and Daan Wierstra (2014), "Stochastic Backpropagation and
  Approximate Inference in Deep Generative Models", ICML 2014, arXiv:1401.4082.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.VAE

open BigOperators
open MeasureTheory ProbabilityTheory

variable {obs latent : Shape}

/-! ## The diagonal-Gaussian KL term -/

/-- Over `ℝ`, `Loss.reduce` in the pure interpreter is the sum of the entries divided by the
reduction's count: `Tensor.meanDenominator s` for the mean, `1` for the sum. -/
theorem item_reduce_real {s : Shape} (x : Tensor ℝ s) (reduction : Loss.Reduction) :
    Tensor.item (Loss.reduce (m := Id) (α := ℝ) x reduction) =
      Tensor.sum x / (if reduction = .mean then (Tensor.meanDenominator s : ℝ) else 1) := by
  cases reduction
  · show Tensor.item (Tensor.castShape (Tensor.mean x (List.finRange s.rank) false) _) =
      Tensor.sum x / (Tensor.meanDenominator s : ℝ)
    rw [Tensor.mean_finRange_item, Context.divNat_real]
  · show _ = Tensor.sum x / 1
    rw [div_one]
    rfl

/-- `sinh (c/2) cosh (c/2) + sinh² (c/2) = (exp c - 1)/2`. -/
private theorem klTerm_eq.growth_half (c : ℝ) :
    Real.sinh (c * (1 / 2)) * Real.cosh (c * (1 / 2)) +
      Real.sinh (c * (1 / 2)) * Real.sinh (c * (1 / 2)) = (Real.exp c - 1) / 2 := by
  have hsquare : Real.exp (c * (1 / 2)) * Real.exp (c * (1 / 2)) = Real.exp c := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hinverse : Real.exp (-(c * (1 / 2))) * Real.exp (c * (1 / 2)) = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  rw [← mul_add, Real.cosh_add_sinh, Real.sinh_eq]
  linear_combination (1 / 2 : ℝ) * hsquare - (1 / 2 : ℝ) * hinverse

/-- The coordinate term of `klToStandard` over `ℝ` is the closed form: at `c`, the clamp of `v` to
`[-1, 1]`, `klTerm_eq.growth_half` gives `(exp c - 1)/2`, and the excesses past `±1` add
`(exp v - exp c)/2 - (v - c)/2`. -/
private theorem klTerm_eq (m v : ℝ) :
    m * (1 / 2) * m + (Real.sinh (min (max v (-1)) 1 * (1 / 2)) *
          Real.cosh (min (max v (-1)) 1 * (1 / 2)) - min (max v (-1)) 1 * (1 / 2) +
        Real.sinh (min (max v (-1)) 1 * (1 / 2)) * Real.sinh (min (max v (-1)) 1 * (1 / 2)) +
        ((Real.exp (max v 1 - 1) - 1) * (Real.exp 1 / 2) +
          (Real.exp (min v (-1) + 1) - 1) * (Real.exp (-1) / 2)) -
        (max v 1 - 1 + (min v (-1) + 1)) * (1 / 2)) =
      (Real.exp v + m ^ 2 - 1 - v) / 2 := by
  have hexp (a b : ℝ) : Real.exp (v - a + b) * Real.exp (a - b) = Real.exp v := by
    rw [← Real.exp_add]
    congr 1
    ring
  rcases le_total v (-1) with hlow | hlow
  · rw [max_eq_right hlow, min_eq_left (by norm_num : (-1 : ℝ) ≤ 1),
      max_eq_right (by linarith : v ≤ 1), min_eq_left hlow, sub_self, Real.exp_zero]
    have h := hexp 0 1
    rw [sub_zero, zero_sub] at h
    linear_combination klTerm_eq.growth_half (-1) + (1 / 2 : ℝ) * h
  rcases le_total v 1 with hhigh | hhigh
  · rw [max_eq_left hlow, min_eq_left hhigh, max_eq_right hhigh,
      min_eq_right (by linarith : -1 ≤ v), sub_self, neg_add_cancel, Real.exp_zero]
    linear_combination klTerm_eq.growth_half v
  · rw [max_eq_left hlow, min_eq_right hhigh, max_eq_left hhigh,
      min_eq_right (by linarith : -1 ≤ v), neg_add_cancel, Real.exp_zero]
    have h := hexp 1 0
    rw [add_zero, sub_zero] at h
    linear_combination klTerm_eq.growth_half 1 + (1 / 2 : ℝ) * h

/-- Over `ℝ`, `nn.functional.whereFinite x y` is `x`: every real number is finite. -/
private theorem klToStandard_eq_sum.whereFinite_real {s : Shape} (x y : Tensor ℝ s) :
    nn.functional.whereFinite (m := Id) (α := ℝ) x y = x := by
  refine Tensor.ext fun c => ?_
  change Tensor.minimum (Tensor.maximum y (Tensor.nanToNum x _ _ _)) (Tensor.nanToNum x _ _ _) c =
    x c
  rw [Tensor.minimum_apply, Tensor.maximum_apply, Tensor.nanToNum_apply, Tensor.nanToNum_apply,
    Context.nanToNum_real, Context.nanToNum_real, Context.minimum_real, Context.maximum_real]
  exact min_eq_right (le_max_right _ _)

/--
Over `ℝ`, the KL term is the coordinate sum of `exp (logvar c) + mu c ^ 2 - 1 - logvar c`
divided by twice the reduction's count, `Tensor.meanDenominator latent` for the mean and `1` for
the sum: the value is the halved reduction of `μ²` plus twice the halved variance part, and the
halved terms add up to the closed form on each side of `±1`.
-/
theorem klToStandard_eq_sum (mu logvar : Tensor ℝ latent) (reduction : Loss.Reduction) :
    Tensor.item (klToStandard (m := Id) (α := ℝ) mu logvar reduction) =
      (∑ c : latent.Coord, (Real.exp (logvar c) + mu c ^ 2 - 1 - logvar c)) /
        (2 * (if reduction = .mean then (Tensor.meanDenominator latent : ℝ) else 1)) := by
  obtain ⟨one, near, up, down, hone, hnear, hup, hdown, h⟩ : ∃ one near up down : Tensor ℝ latent,
      (∀ c, one c = 1) ∧ (∀ c, near c = min (max (logvar c) (-1)) 1) ∧
      (∀ c, up c = max (logvar c) 1) ∧ (∀ c, down c = min (logvar c) (-1)) ∧
      klToStandard (m := Id) (α := ℝ) mu logvar reduction =
        let variance :=
          Tensor.sinh (Tensor.scale near (1 / 2)) * Tensor.cosh (Tensor.scale near (1 / 2)) -
              Tensor.scale near (1 / 2) +
            Tensor.sinh (Tensor.scale near (1 / 2)) * Tensor.sinh (Tensor.scale near (1 / 2)) +
            (Tensor.scale (Tensor.exp (up - one) - one) (MathFunctions.exp 1 / 2) +
              Tensor.scale (Tensor.exp (down + one) - one) (MathFunctions.exp (-1) / 2)) -
            Tensor.scale (up - one + (down + one)) (1 / 2)
        let halved := Loss.reduce (m := Id) (α := ℝ) (Tensor.scale mu (1 / 2) * mu + variance)
          reduction
        Tensor.straightThrough halved (nn.functional.whereFinite (m := Id) (α := ℝ)
          (Tensor.scale (Loss.reduce (m := Id) (α := ℝ) (mu * mu + Tensor.scale variance 2)
            reduction) (1 / 2)) halved) := by
    refine ⟨_, _, _, _, fun c => ?_, fun c => ?_, fun c => ?_, fun c => ?_, rfl⟩
    -- The bounds `±1` are scalar fills broadcast to `latent` (`nn.functional.full`).
    · show Tensor.broadcast (Tensor.full Shape.scalar 1) latent _ _ c = _
      rw [Tensor.broadcast_apply, Tensor.full_apply]
    · show Tensor.minimum (Tensor.maximum logvar
          (Tensor.broadcast (Tensor.full Shape.scalar (-1)) latent _ _))
        (Tensor.broadcast (Tensor.full Shape.scalar 1) latent _ _) c = _
      simp only [Tensor.minimum_apply, Tensor.maximum_apply, Tensor.broadcast_apply,
        Tensor.full_apply, Context.minimum_real, Context.maximum_real]
    · show Tensor.maximum logvar (Tensor.broadcast (Tensor.full Shape.scalar 1) latent _ _) c = _
      rw [Tensor.maximum_apply, Tensor.broadcast_apply, Tensor.full_apply, Context.maximum_real]
    · show Tensor.minimum logvar (Tensor.broadcast (Tensor.full Shape.scalar (-1)) latent _ _)
        c = _
      rw [Tensor.minimum_apply, Tensor.broadcast_apply, Tensor.full_apply, Context.minimum_real]
  rw [h]
  dsimp only
  rw [Tensor.straightThrough_of_none rfl, klToStandard_eq_sum.whereFinite_real, Tensor.scale,
    Tensor.item_map, item_reduce_real, Tensor.sum_eq_coord_sum,
    show ∀ a b : ℝ, a / b * (1 / 2) = a / (2 * b) from fun a b => by ring]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [Tensor.add_apply, Tensor.sub_apply, Tensor.mul_apply, Tensor.scale, Tensor.exp,
    Tensor.sinh, Tensor.cosh, Tensor.map_apply, hone, hnear, hup, hdown, MathFunctions.exp_real,
    MathFunctions.sinh_real, MathFunctions.cosh_real]
  linear_combination 2 * klTerm_eq (mu c) (logvar c)

/-- Each coordinate term `exp v + μ² - 1 - v` is nonnegative. -/
private theorem klTerm_nonneg (m v : ℝ) : 0 ≤ Real.exp v + m ^ 2 - 1 - v := by
  linarith [Real.add_one_le_exp v, sq_nonneg m]

/-- The reduction's count is positive. -/
private theorem reductionCount_pos (latent : Shape) (reduction : Loss.Reduction) :
    0 < (2 * (if reduction = .mean then (Tensor.meanDenominator latent : ℝ) else 1)) := by
  have := Tensor.meanDenominator_pos latent
  split_ifs <;> positivity

/-- Over `ℝ`, the diagonal-Gaussian KL term is nonnegative, at either reduction. -/
theorem klToStandard_nonneg (mu logvar : Tensor ℝ latent) (reduction : Loss.Reduction) :
    0 ≤ Tensor.item (klToStandard (m := Id) (α := ℝ) mu logvar reduction) := by
  rw [klToStandard_eq_sum]
  exact div_nonneg (Finset.sum_nonneg fun c _ => klTerm_nonneg _ _)
    (reductionCount_pos latent reduction).le

/--
Over `ℝ`, the diagonal-Gaussian KL term vanishes exactly at zero mean and zero log-variance, at
either reduction.
-/
theorem klToStandard_eq_zero_iff {mu logvar : Tensor ℝ latent} {reduction : Loss.Reduction} :
    Tensor.item (klToStandard (m := Id) (α := ℝ) mu logvar reduction) = 0 ↔
      mu = 0 ∧ logvar = 0 := by
  rw [klToStandard_eq_sum, div_eq_zero_iff, or_iff_left (reductionCount_pos latent reduction).ne',
    Finset.sum_eq_zero_iff_of_nonneg fun c _ => klTerm_nonneg _ _]
  constructor
  · intro h
    have hc : ∀ c, mu c = 0 ∧ logvar c = 0 := fun c => by
      have hzero := h c (Finset.mem_univ c)
      by_cases hv : logvar c = 0
      · rw [hv, Real.exp_zero] at hzero
        exact ⟨(pow_eq_zero_iff two_ne_zero).mp (by linarith), hv⟩
      · exfalso
        linarith [Real.add_one_lt_exp hv, sq_nonneg (mu c)]
    exact ⟨Tensor.ext fun c => by simp [(hc c).1],
      Tensor.ext fun c => by simp [(hc c).2]⟩
  · rintro ⟨rfl, rfl⟩ c _
    simp

/-! ## Loss identities -/

/-- At $\beta=0$, the VAE objective reduces to reconstruction loss. -/
theorem loss_zero_beta
    (model : VAE ℝ obs latent) (x : Tensor ℝ obs) (eps : Tensor ℝ latent)
    (reduction : Loss.Reduction) :
    loss model 0 x eps reduction = reconstructionLoss model x eps reduction := by
  simp [loss_def]

/-- If the KL term is zero, the VAE objective reduces to reconstruction loss for any β. -/
theorem loss_eq_of_klLoss_eq_zero
    (model : VAE ℝ obs latent) (beta : ℝ) (x : Tensor ℝ obs) (eps : Tensor ℝ latent)
    (reduction : Loss.Reduction) (hkl : klLoss model x reduction = 0) :
    loss model beta x eps reduction = reconstructionLoss model x eps reduction := by
  simp [loss_def, hkl]

/-- Over `ℝ`, the β-VAE objective is monotone in β. -/
theorem loss_mono_beta
    (model : VAE ℝ obs latent) (x : Tensor ℝ obs) (eps : Tensor ℝ latent)
    (reduction : Loss.Reduction) {beta₁ beta₂ : ℝ} (hbeta : beta₁ ≤ beta₂) :
    loss model beta₁ x eps reduction ≤ loss model beta₂ x eps reduction := by
  rw [loss_def, loss_def]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hbeta
    (klToStandard_nonneg (model.encoder.mean x) (model.encoder.logvar x) reduction))

/-! ## Reparameterization law -/

/--
If `eps` has law $\mathcal{N}(0,1)$, then `mu + sigma * eps` has law
$\mathcal{N}(\mu,\sigma^2)$.
-/
theorem scalar_reparameterization_law
    {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {eps : Ω → ℝ}
    (hε : HasLaw eps (gaussianReal 0 1) P) (mu sigma : ℝ) :
    HasLaw (fun ω => mu + sigma * eps ω)
      (gaussianReal mu (NNReal.mk (sigma ^ 2) (sq_nonneg sigma))) P := by
  simpa using gaussianReal_const_add (gaussianReal_const_mul hε sigma) mu

end TorchLean.VAE

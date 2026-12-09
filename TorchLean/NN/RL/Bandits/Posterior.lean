/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Probability.Distributions.Beta
public import Mathlib.Probability.Distributions.Gaussian.Real
public import TorchLean.NN.RL.Bandits
public import TorchLean.Tensor.Context.Real

/-!
# Thompson Sampling Posteriors

The posteriors of `ValueState.posterior` at `ℝ` are the Bayesian ones. `ValueState.update` moves the
posterior of the pulled arm by `Prior.update` and leaves the others alone
(`ValueState.posterior_update_beta`, `posterior_update_normal` and `posterior_update_of_ne`), and
from `ValueState.init` every arm's posterior is the prior (`posterior_init_beta` and
`posterior_init_normal`). So after any run from `ValueState.init`, each arm's posterior is the prior
updated by that arm's rewards in order (`posterior_foldl_init_beta` and
`posterior_foldl_init_normal`). `Prior.update` is Bayes' rule: its density is the prior density
times the likelihood of the reward, up to a positive constant (`Prior.pdf_update_beta` for Bernoulli
rewards and `Prior.pdf_update_normal` for Gaussian rewards of known precision).

References:

- Russo, Van Roy, Kazerouni, Osband and Wen, "A Tutorial on Thompson Sampling" (2018), Section 3
  for the Beta-Bernoulli update: https://doi.org/10.1561/2200000070
- Murphy, "Conjugate Bayesian analysis of the Gaussian distribution" (2007), Section 2 for the
  normal prior on the mean with known variance:
  https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Bandits

open TorchLean.Tensor
open ProbabilityTheory

variable {nActions : Nat}

/-- `ValueState.update` leaves the posterior of every other arm unchanged. -/
theorem ValueState.posterior_update_of_ne {α : Type} [Storage α] [Context α]
    (state : ValueState α nActions) {action other : Fin nActions} (h : action ≠ other)
    (reward : α) (prior : Prior α) :
    (state.update action reward).posterior prior other = state.posterior prior other := by
  simp [ValueState.posterior, ValueState.update, getScalar_eq_apply, Tensor.get_set_ne, h]

/-- From `ValueState.init`, the Beta posterior of every arm is the prior. -/
theorem ValueState.posterior_init_beta (alpha beta : ℝ) (action : Fin nActions) :
    (ValueState.init (α := ℝ)).posterior (.beta alpha beta) action = .beta alpha beta := by
  simp [ValueState.posterior, ValueState.init]

/-- From `ValueState.init`, the normal posterior of every arm is a prior of nonzero precision. -/
theorem ValueState.posterior_init_normal {precision : ℝ} (hprecision : precision ≠ 0)
    (mean noisePrecision : ℝ) (action : Fin nActions) :
    (ValueState.init (α := ℝ)).posterior (.normal mean precision noisePrecision) action =
      .normal mean precision noisePrecision := by
  simp [ValueState.posterior, ValueState.init, hprecision]

/-- The pulled arm's count and value after `ValueState.update` at `ℝ`. -/
theorem ValueState.update_self (state : ValueState ℝ nActions) (action : Fin nActions)
    (reward : ℝ) :
    getScalar (state.update action reward).counts action = getScalar state.counts action + 1 ∧
      getScalar (state.update action reward).values action =
        getScalar state.values action +
          (reward - getScalar state.values action) / (getScalar state.counts action + 1 : ℕ) := by
  simp [ValueState.update, getScalar_eq_apply]

/-- `ValueState.update` moves the Beta posterior of the pulled arm by `Prior.update`: the reward
is added to `alpha` and its complement to `beta`. -/
theorem ValueState.posterior_update_beta (state : ValueState ℝ nActions) (action : Fin nActions)
    (reward alpha beta : ℝ) :
    (state.update action reward).posterior (.beta alpha beta) action =
      (state.posterior (.beta alpha beta) action).update reward := by
  obtain ⟨hcount, hvalue⟩ := state.update_self action reward
  simp only [ValueState.posterior, Prior.update, hcount, hvalue]
  set n := getScalar state.counts action
  have hpos : (n : ℝ) + 1 ≠ 0 := by positivity
  push_cast
  congr 1 <;> field_simp <;> ring

/-- `ValueState.update` moves the normal posterior of the pulled arm by `Prior.update`, for a prior
of positive precision and a nonnegative noise precision. -/
theorem ValueState.posterior_update_normal (state : ValueState ℝ nActions)
    (action : Fin nActions) (reward mean : ℝ) {precision noisePrecision : ℝ}
    (hprecision : 0 < precision) (hnoise : 0 ≤ noisePrecision) :
    (state.update action reward).posterior (.normal mean precision noisePrecision) action =
      (state.posterior (.normal mean precision noisePrecision) action).update reward := by
  obtain ⟨hcount, hvalue⟩ := state.update_self action reward
  simp only [ValueState.posterior, Prior.update, hcount, hvalue]
  set n := getScalar state.counts action
  have hpos : (n : ℝ) + 1 ≠ 0 := by positivity
  have hposterior : precision + (n : ℝ) * noisePrecision ≠ 0 := by positivity
  have hnext : precision + ((n : ℝ) + 1) * noisePrecision ≠ 0 := by positivity
  push_cast
  congr 1
  · field_simp
    ring
  · ring

/-- After a run of pulls, an arm's posterior is its posterior before the run updated by its own
rewards in order, for a prior that `ValueState.update` moves by `Prior.update`. -/
theorem ValueState.posterior_foldl_of_posterior_update {prior : Prior ℝ} (arm : Fin nActions)
    (hupdate : ∀ (state : ValueState ℝ nActions) (reward : ℝ),
      (state.update arm reward).posterior prior arm = (state.posterior prior arm).update reward)
    (pulls : List (Fin nActions × ℝ)) (state : ValueState ℝ nActions) :
    (pulls.foldl (fun state pull => state.update pull.1 pull.2) state).posterior prior arm =
      ((pulls.filter (·.1 = arm)).map (·.2)).foldl Prior.update (state.posterior prior arm) := by
  induction pulls generalizing state with
  | nil => rfl
  | cons pull pulls ih =>
    obtain ⟨action, reward⟩ := pull
    rw [List.foldl_cons, ih]
    by_cases h : action = arm
    · subst h
      simp [hupdate]
    · simp [h, ValueState.posterior_update_of_ne _ h]

/-- From `ValueState.init`, the Beta posterior of an arm after a run is the prior updated by the
arm's rewards in order. -/
theorem ValueState.posterior_foldl_init_beta (alpha beta : ℝ) (arm : Fin nActions)
    (pulls : List (Fin nActions × ℝ)) :
    (pulls.foldl (fun state pull => state.update pull.1 pull.2)
        (ValueState.init : ValueState ℝ nActions)).posterior (.beta alpha beta) arm =
      ((pulls.filter (·.1 = arm)).map (·.2)).foldl Prior.update (.beta alpha beta) := by
  rw [ValueState.posterior_foldl_of_posterior_update arm
    (fun state reward => state.posterior_update_beta arm reward alpha beta),
    ValueState.posterior_init_beta]

/-- From `ValueState.init`, the normal posterior of an arm after a run is the prior updated by the
arm's rewards in order, for a prior of positive precision and a nonnegative noise precision. -/
theorem ValueState.posterior_foldl_init_normal (mean : ℝ) {precision noisePrecision : ℝ}
    (hprecision : 0 < precision) (hnoise : 0 ≤ noisePrecision) (arm : Fin nActions)
    (pulls : List (Fin nActions × ℝ)) :
    (pulls.foldl (fun state pull => state.update pull.1 pull.2)
        (ValueState.init : ValueState ℝ nActions)).posterior
        (.normal mean precision noisePrecision) arm =
      ((pulls.filter (·.1 = arm)).map (·.2)).foldl Prior.update
        (.normal mean precision noisePrecision) := by
  rw [ValueState.posterior_foldl_of_posterior_update arm
    (fun state reward => state.posterior_update_normal arm reward mean hprecision hnoise),
    ValueState.posterior_init_normal hprecision.ne']

/-- The density of `prior` over the arm's mean: `betaPDFReal alpha beta`, or the Gaussian density
of mean `mean` and variance `1 / precision`. -/
noncomputable def Prior.pdf : Prior ℝ → ℝ → ℝ
  | .beta a b => betaPDFReal a b
  | .normal mean precision _ => gaussianPDFReal mean (Real.toNNReal precision⁻¹)

/-- The likelihood of the reward `reward` at the arm mean `x`: `x ^ r (1 - x) ^ (1 - r)` under a
Beta prior, the Bernoulli mass of `r ∈ {0, 1}`, and under a normal prior the Gaussian density of
the reward around `x` with variance `1 / noisePrecision`. -/
noncomputable def Prior.likelihood : Prior ℝ → ℝ → ℝ → ℝ
  | .beta _ _, reward, x => x ^ reward * (1 - x) ^ (1 - reward)
  | .normal _ _ noisePrecision, reward, x =>
    gaussianPDFReal x (Real.toNNReal noisePrecision⁻¹) reward

/-- Bayes' rule for the Beta prior: for positive shapes and a reward in `[0, 1]`, the density of
`Prior.update` is the prior density times the likelihood, up to a positive constant. -/
theorem Prior.pdf_update_beta {alpha beta reward : ℝ} (halpha : 0 < alpha) (hbeta : 0 < beta)
    (hreward₀ : 0 ≤ reward) (hreward₁ : reward ≤ 1) :
    ∃ c > 0, ∀ x, ((Prior.beta alpha beta).update reward).pdf x =
      c * ((Prior.beta alpha beta).pdf x * (Prior.beta alpha beta).likelihood reward x) := by
  have halpha' : 0 < alpha + reward := by linarith
  have hbeta' : 0 < beta + (1 - reward) := by linarith
  refine ⟨ProbabilityTheory.beta alpha beta /
      ProbabilityTheory.beta (alpha + reward) (beta + (1 - reward)),
    div_pos (beta_pos halpha hbeta) (beta_pos halpha' hbeta'), fun x => ?_⟩
  simp only [Prior.update, Prior.pdf, Prior.likelihood, betaPDFReal]
  split_ifs with hx
  · obtain ⟨hx₀, hx₁⟩ := hx
    have hy : 0 < 1 - x := by linarith
    have hB := (beta_pos halpha hbeta).ne'
    have hB' := (beta_pos halpha' hbeta').ne'
    rw [show alpha + reward - 1 = alpha - 1 + reward by ring,
      show beta + (1 - reward) - 1 = beta - 1 + (1 - reward) by ring,
      Real.rpow_add hx₀, Real.rpow_add hy]
    field_simp
  · simp

/-- Bayes' rule for the normal prior: for positive precisions, the density of `Prior.update` is the
prior density times the likelihood of the reward, up to a positive constant. -/
theorem Prior.pdf_update_normal {mean precision noisePrecision : ℝ} (reward : ℝ)
    (hprecision : 0 < precision) (hnoise : 0 < noisePrecision) :
    ∃ c > 0, ∀ x, ((Prior.normal mean precision noisePrecision).update reward).pdf x =
      c * ((Prior.normal mean precision noisePrecision).pdf x *
        (Prior.normal mean precision noisePrecision).likelihood reward x) := by
  have hsum : 0 < precision + noisePrecision := by linarith
  simp only [Prior.update, Prior.pdf, Prior.likelihood, gaussianPDFReal,
    Real.coe_toNNReal _ (inv_pos.mpr hprecision).le, Real.coe_toNNReal _ (inv_pos.mpr hnoise).le,
    Real.coe_toNNReal _ (inv_pos.mpr hsum).le]
  set scale := (√(2 * Real.pi * (precision + noisePrecision)⁻¹))⁻¹
  set priorScale := (√(2 * Real.pi * precision⁻¹))⁻¹
  set noiseScale := (√(2 * Real.pi * noisePrecision⁻¹))⁻¹
  have hscale : 0 < scale := by positivity
  have hpriorScale : 0 < priorScale := by positivity
  have hnoiseScale : 0 < noiseScale := by positivity
  let gap := precision * noisePrecision * (reward - mean) ^ 2 /
    (2 * (precision + noisePrecision))
  refine ⟨scale / (priorScale * noiseScale) * Real.exp gap, by positivity, fun x => ?_⟩
  have hexponent :
      -(x - (precision * mean + noisePrecision * reward) / (precision + noisePrecision)) ^ 2 /
          (2 * (precision + noisePrecision)⁻¹) =
        gap + (-(x - mean) ^ 2 / (2 * precision⁻¹) + -(reward - x) ^ 2 / (2 * noisePrecision⁻¹))
      := by
    simp only [gap]
    field_simp
    ring
  rw [hexponent, Real.exp_add, Real.exp_add]
  field_simp

end Bandits
end RL
end TorchLean

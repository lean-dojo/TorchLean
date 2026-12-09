/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL
public import TorchLean.Tensor.Constructors.Scan
public import Mathlib.Algebra.Order.Field.Basic

/-!
# RL Core Proofs

Advantages, values and returns share the tensor shape `[n]`, so their lengths agree by type and the
returns theorem can be pointwise: it says what each reconstructed return means.

The one-step facts about `discountedBackup` over `ℝ` live here because every Bellman development
(deterministic, finite stochastic, Markov kernel) builds its state-action value from it. Each of
those files then bounds only its bootstrap term, and the discount and the terminal case are
handled once, here.

At `lam = 1` the lambda-returns of `gae` are the bootstrapped $n$-step returns of the advantage
actor-critic, $R \leftarrow r_t + \gamma R$ from the bootstrap value of the last step, Algorithm S3
of Mnih et al. (2016), "Asynchronous Methods for Deep Reinforcement Learning", arXiv:1602.01783
(`returnsFromAdvantages_gae_one`).
-/

@[expose] public section

namespace TorchLean
namespace RL

/-- Every lambda-return is its advantage plus its baseline value at the same timestep. -/
theorem getScalar_returnsFromAdvantages {α : Type} [Storage α] [Add α] {n : Nat}
    (advantages values : Tensor α [n]) (index : Fin n) :
    (RL.returnsFromAdvantages advantages values).getScalar index =
      advantages[index] + values[index] := by
  simp [RL.returnsFromAdvantages]

/-- At `lam = 1`, each lambda-return is the one-step backup of the next step's return within an
episode, and of the step's own bootstrap value `nextValues[i]` at an episode boundary or at the end
of the horizon. The hypotheses say that a terminated step ends its episode and that within an
episode the next value is the value of the next step, as a rollout records them. -/
theorem returnsFromAdvantages_gae_one {n : Nat} (gamma : ℝ)
    (rewards values nextValues : Tensor ℝ [n]) (terminated boundaries : Tensor Bool [n])
    (hterminated : ∀ i : Fin n, terminated[i] = true → boundaries[i] = true)
    (hnext : ∀ (i : Fin n) (h : i.val + 1 < n), boundaries[i] = false →
      nextValues[i] = values[(⟨i.val + 1, h⟩ : Fin n)])
    (i : Fin n) :
    (returnsFromAdvantages (gae gamma 1 rewards values nextValues terminated boundaries)
        values)[i] =
      discountedBackup rewards[i] gamma
        (if h : boundaries[i] = false ∧ i.val + 1 < n then
          (returnsFromAdvantages (gae gamma 1 rewards values nextValues terminated boundaries)
            values)[(⟨i.val + 1, h.2⟩ : Fin n)]
        else nextValues[i]) terminated[i] := by
  have hreturn : ∀ (advantages : Tensor ℝ [n]) (j : Fin n),
      (returnsFromAdvantages advantages values)[j] = advantages[j] + values[j] :=
    fun advantages j => Tensor.ofFn_apply _ (j, PUnit.unit)
  have hindex : ∀ j : Fin n, (Tensor.ofFn id : Tensor (Fin n) [n])[j] = j :=
    fun j => Tensor.ofFn_apply _ (j, PUnit.unit)
  have hgae : ∀ j : Fin n, (gae gamma 1 rewards values nextValues terminated boundaries)[j] =
      if boundaries[j] then tdResidual values[j] rewards[j] gamma nextValues[j] terminated[j]
      else tdResidual values[j] rewards[j] gamma nextValues[j] terminated[j] + gamma * 1 *
        (if h : j.val + 1 < n then
          (gae gamma 1 rewards values nextValues terminated boundaries)[(⟨j.val + 1, h⟩ : Fin n)]
        else 0) := by
    intro j
    have h := Tensor.getElem_scanr (fun (k : Fin n) (nextAdvantage : ℝ) =>
      if boundaries[k] then tdResidual values[k] rewards[k] gamma nextValues[k] terminated[k]
      else tdResidual values[k] rewards[k] gamma nextValues[k] terminated[k] +
        gamma * 1 * nextAdvantage) 0 (Tensor.ofFn id) j
    simp only [hindex] at h
    exact h
  rw [hreturn _ i, hgae i]
  cases hb : boundaries[i]
  · have hdone : terminated[i] = false := by
      cases ht : terminated[i]
      · rfl
      · simpa [hb] using hterminated i ht
    by_cases hlast : i.val + 1 < n
    · rw [dite_eq_left (show false = false ∧ i.val + 1 < n from ⟨rfl, hlast⟩),
        hreturn _ ⟨i.val + 1, hlast⟩, hnext i hlast hb, dite_eq_left hlast]
      simp only [discountedBackup, tdResidual, hdone, Bool.false_eq_true, ↓reduceIte]
      ring
    · rw [dite_eq_right (show ¬(false = false ∧ i.val + 1 < n) from fun h => hlast h.2),
        dite_eq_right hlast]
      simp only [discountedBackup, tdResidual, hdone, Bool.false_eq_true, ↓reduceIte]
      ring
  · rw [dite_eq_right (show ¬(true = false ∧ i.val + 1 < n) from fun h => Bool.noConfusion h.1)]
    simp only [tdResidual, ↓reduceIte, sub_add_cancel]

/-- A backup is monotone in its bootstrap value when the discount is nonnegative. -/
theorem discountedBackup_mono {reward gamma b₁ b₂ : ℝ} (done : Bool) (hγ : 0 ≤ gamma)
    (hb : b₁ ≤ b₂) :
    discountedBackup reward gamma b₁ done ≤ discountedBackup reward gamma b₂ done := by
  cases done
  · simpa [discountedBackup] using mul_le_mul_of_nonneg_left hb hγ
  · simp [discountedBackup]

/-- For `0 ≤ gamma`, a backup is `gamma`-Lipschitz in its bootstrap value. -/
theorem discountedBackup_abs_sub_le {reward gamma b₁ b₂ bound : ℝ} (done : Bool)
    (hγ : 0 ≤ gamma) (hb : |b₁ - b₂| ≤ bound) :
    |discountedBackup reward gamma b₁ done - discountedBackup reward gamma b₂ done| ≤
      gamma * bound := by
  cases done
  · simpa [discountedBackup, ← mul_sub, abs_mul, abs_of_nonneg hγ] using
      mul_le_mul_of_nonneg_left hb hγ
  · simpa [discountedBackup] using mul_nonneg hγ ((abs_nonneg _).trans hb)

/-- For `gamma < 1`, a nonnegative `d` with `d ≤ gamma * d` is zero. -/
theorem eq_zero_of_le_mul {gamma d : ℝ} (hγ : gamma < 1) (hd : 0 ≤ d)
    (h : d ≤ gamma * d) : d = 0 := by
  nlinarith

end RL
end TorchLean

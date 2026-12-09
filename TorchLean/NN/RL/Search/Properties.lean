/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Search
public import TorchLean.Tensor.Context.Real

/-!
# Properties of the Tree-Search Backups

Over `ℝ`, the facts behind the targets of `RL.Search`:

- `headD_returns_of_not_done`: without a termination, the return from the first step is
  `Σ_i s^i r_i` with `s = γ`, the discounted return, or `s = -γ` in a two-player zero-sum game, the
  negamax value of Browne et al., Algorithm 3. The rollouts of UCT and the outcomes `z` of
  AlphaZero's self-play are this return.
- `headD_returns_cons_done`: a terminating step returns its reward.
- `sum_visitPolicy`: the root visit distribution sums to one.
- `sum_mixPrior`: mixing Dirichlet noise into a distribution of priors gives a distribution.

We proved these by hand, by induction on the steps and with `Finset.sum` lemmas.
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Search

/-- A terminating first step returns its reward. -/
theorem headD_returns_cons_done (zeroSum : Bool) (gamma reward bootstrap : ℝ)
    (rest : List (ℝ × Bool)) :
    (returns zeroSum gamma ((reward, true) :: rest) bootstrap).headD bootstrap = reward := by
  simp [returns, backup, discountedBackup]

/-- Without a termination, the return from the first step is `Σ_i s^i r_i`, with `s = γ`, or
`s = -γ` in a zero-sum game. -/
theorem headD_returns_of_not_done (zeroSum : Bool) (gamma : ℝ) (steps : List (ℝ × Bool))
    (h : ∀ step ∈ steps, step.2 = false) :
    (returns zeroSum gamma steps 0).headD 0 =
      ∑ i : Fin steps.length, (if zeroSum then -gamma else gamma) ^ (i : ℕ) * (steps.get i).1 := by
  induction steps with
  | nil => simp [returns]
  | cons step rest ih =>
      obtain ⟨reward, done⟩ := step
      have hdone : done = false := h _ List.mem_cons_self
      have hrest := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
      subst hdone
      change _ = ∑ i : Fin (rest.length + 1), _
      rw [Fin.sum_univ_succ]
      simp only [returns, List.headD_cons, backup, discountedBackup, Bool.false_eq_true,
        ↓reduceIte, hrest, List.length_cons, Fin.val_zero, pow_zero, one_mul, Fin.val_succ,
        List.get_eq_getElem, List.getElem_cons_succ, List.getElem_cons_zero]
      rw [show ∀ c : ℝ, (∑ i : Fin rest.length, c ^ ((i : ℕ) + 1) * rest[(i : ℕ)].1) =
          c * ∑ i : Fin rest.length, c ^ (i : ℕ) * rest[(i : ℕ)].1 from fun c => by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring]
      cases zeroSum <;> simp [childValue]

/-- The root visit distribution sums to one. -/
theorem sum_visitPolicy {n : Nat} (hn : 0 < n) (visits : Tensor Nat [n]) :
    ∑ i, (visitPolicy visits : Tensor ℝ [n]).getScalar i = 1 := by
  simp only [visitPolicy, Tensor.getScalar_ofFn, Context.divNat_real]
  split_ifs with htotal
  · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  · have hsum : ((((List.finRange n).map visits.getScalar).sum : Nat) : ℝ) =
        ∑ i, ((visits.getScalar i : Nat) : ℝ) := by
      rw [← Fin.sum_univ_def, Nat.cast_sum]
    rw [← Finset.sum_div, ← hsum]
    exact div_self (Nat.cast_ne_zero.2 htotal)

/-- Mixing noise that sums to one into priors that sum to one gives priors that sum to one. -/
theorem sum_mixPrior {n : Nat} (fraction : ℝ) (prior noise : Tensor ℝ [n])
    (hprior : ∑ i, prior.getScalar i = 1) (hnoise : ∑ i, noise.getScalar i = 1) :
    ∑ i, (mixPrior fraction prior noise).getScalar i = 1 := by
  simp only [mixPrior, Tensor.getScalar_ofFn, Finset.sum_add_distrib, ← Finset.mul_sum, hprior,
    hnoise]
  ring

end Search
end RL
end TorchLean

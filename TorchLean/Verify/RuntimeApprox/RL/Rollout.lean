/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Environment
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Topology.MetricSpace.Lipschitz

/-!
# Rollouts of a Computed Environment

`Env.stateAfter` applies the environment's step once per action, and `Env.evolve` applies it to
every action. A computed environment, such as one over floating-point states, meets a step
contract with an exact environment when each of its steps, decoded, is within `ε` of the exact step
at the decoded state. This module bounds the decoded states that the computed environment reaches
along the same actions:

* `Env.dist_stateAfter_le`: when every exact step is `L`-Lipschitz in the state, the state after
  `n` actions is within `ε * ∑ k < n, L ^ k` of the exact one (`n * ε` at `L = 1`);
* `Env.exists_stateAfter_far`: the step contract alone bounds nothing. For every `ε > 0` and `M`,
  two environments over `ℝ` whose steps are within `ε` of each other at every state reach states
  at least `M` apart after two actions.

The roundoff analysis of `Env.stateAfter` and `Env.evolve` in
`TorchLean.Verify.Coverage.Training` takes the environment as an argument and treats its step as
opaque, so their routes are unsupported. By the second theorem a contract on the step would not
bound them either; a bound needs a modulus of the exact step, as in the first.
-/

@[expose] public section

namespace TorchLean
namespace RL

universe u u' v w w' z z'
variable {State : Type u} {State' : Type u'} {Action : Type v} {Observation : Type w}
  {Observation' : Type w'} {Reward : Type z} {Reward' : Type z'}

/-- If each step of `computed`, decoded, is within `ε` of the step of `exact` at the decoded state,
and each step of `exact` is `L`-Lipschitz in the state, then after `n` actions the decoded state of
`computed` is within `ε * ∑ k < n, L ^ k` of the state of `exact`. -/
theorem Env.dist_stateAfter_le [PseudoMetricSpace State]
    (computed : Env State' Action Observation' Reward')
    (exact : Env State Action Observation Reward)
    (decode : State' → State) {ε : ℝ} {L : NNReal} (hε : 0 ≤ ε)
    (step : ∀ state action,
      dist (decode (computed.step state action).state) (exact.step (decode state) action).state ≤ ε)
    (lipschitz : ∀ action, LipschitzWith L fun state => (exact.step state action).state)
    (state : State') (actions : Array Action) (n : ℕ) :
    dist (decode (computed.stateAfter state actions n))
        (exact.stateAfter (decode state) actions n) ≤
      ε * ∑ k ∈ Finset.range n, (L : ℝ) ^ k := by
  induction n with
  | zero => simp [Env.stateAfter]
  | succ n ih =>
    have bound : ε + L * (ε * ∑ k ∈ Finset.range n, (L : ℝ) ^ k) =
        ε * ∑ k ∈ Finset.range (n + 1), (L : ℝ) ^ k := by
      rw [Finset.sum_range_succ', pow_zero, mul_add, mul_one, add_comm, Finset.mul_sum,
        Finset.mul_sum, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    simp only [Env.stateAfter]
    cases actions[n]? with
    | none =>
      exact ih.trans (mul_le_mul_of_nonneg_left (Finset.sum_le_sum_of_subset_of_nonneg
        (Finset.range_mono n.le_succ) fun k _ _ => pow_nonneg L.2 k) hε)
    | some action =>
      rw [← bound]
      calc _ ≤ dist (decode (computed.step (computed.stateAfter state actions n) action).state)
              (exact.step (decode (computed.stateAfter state actions n)) action).state +
            dist (exact.step (decode (computed.stateAfter state actions n)) action).state
              (exact.step (exact.stateAfter (decode state) actions n) action).state :=
            dist_triangle _ _ _
        _ ≤ _ := add_le_add (step _ _)
            (((lipschitz action).dist_le_mul _ _).trans (mul_le_mul_of_nonneg_left ih L.2))

/-- A step contract alone bounds no rollout: for every `ε > 0` and `M` there are environments
over `ℝ` whose steps are within `ε` at every state and whose states after two actions are at least
`M` apart. The exact step is `0` at `0` and `|M|` elsewhere, and the computed step differs from it
only at `0`, where it is `ε`. -/
theorem Env.exists_stateAfter_far {ε : ℝ} (hε : 0 < ε) (M : ℝ) :
    ∃ computed exact : Env ℝ Unit Unit Unit,
      (∀ state action,
        dist (computed.step state action).state (exact.step state action).state ≤ ε) ∧
      M ≤ dist (computed.stateAfter 0 #[(), ()] 2) (exact.stateAfter 0 #[(), ()] 2) := by
  refine ⟨⟨0, fun _ => (), fun x _ => { state := if x = 0 then ε else |M|, reward := () }⟩,
    ⟨0, fun _ => (), fun x _ => { state := if x = 0 then 0 else |M|, reward := () }⟩, ?_, ?_⟩
  · intro x _
    by_cases h : x = 0 <;> simp [h, Real.dist_eq, abs_of_pos hε, hε.le]
  · simp [Env.stateAfter, hε.ne', Real.dist_eq, le_abs_self]

end RL
end TorchLean

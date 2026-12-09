/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.MDP.Bellman
public import TorchLeanExamples.Models.RL.GridWorld.Env

/-!
# GridWorld proof layer

Well-formedness facts for the Lean-native GridWorld of `TorchLeanExamples.Models.RL.GridWorld.Env`:

- coordinates stay in bounds by the type `Fin height × Fin width` of a state,
- every reward of the sparse rewards lies in `[-1, 0]`,
- the `RL.MDP` view `toMDP` is `RL.MDP.Valid` under any rewards for a discount in `[0, 1)`, so the
  Bellman theorems of `TorchLean.NN.RL.MDP.Bellman` apply to it.

Later RL proofs can cite these lemmas without unfolding the step function.

References:

- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018),
  gridworld-style examples and dynamic programming chapters:
  http://incompleteideas.net/book/the-book-2nd.html
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.GridWorld
open TorchLean

variable {width height : Nat}

/-- Every reward of the sparse GridWorld lies in `[-1, 0]`, over any ordered ring. -/
theorem step_reward_bounds {α : Type} [Ring α] [PartialOrder α] [IsOrderedRing α]
    (gw : GridWorld α width height)
    (state : GridWorld.State width height)
    (action : GridWorld.Action) :
    (-1 : α) ≤ (gw.step state action).reward ∧ (gw.step state action).reward ≤ 0 := by
  by_cases hGoal : state = gw.goal
  · simp [GridWorld.step, hGoal]
  · -- Away from the goal the reward is `0` if the step reaches the goal and `-1` otherwise.
    by_cases hNextGoal :
        GridWorld.nextState (width := width) (height := height) state action = gw.goal
    all_goals simp [GridWorld.step, hGoal, hNextGoal]

/-!
## MDP validity

The deterministic `RL.MDP` view of GridWorld has a finite state and action space, so every map
out of them is measurable, and it is valid for every discount in `[0, 1)`.
-/

/-- If the discount lies in `[0, 1)`, the `RL.MDP` view of GridWorld under any rewards is
valid. -/
theorem toMDP_valid {rewards : GridWorld.Rewards ℝ width height} (gw : GridWorld ℝ width height)
    (hγ₀ : 0 ≤ gw.discount) (hγ₁ : gw.discount < 1) : (GridWorld.toMDP gw rewards).Valid :=
  RL.MDP.valid_of_deterministic _ (measurable_of_finite _) (measurable_of_finite _)
    (measurable_of_finite _) hγ₀ hγ₁

/-- Every reward of the sparse `RL.MDP` view of GridWorld has absolute value at most `1`. -/
theorem abs_toMDP_reward_le (gw : GridWorld ℝ width height) (state : Fin (height * width))
    (action : GridWorld.Action) : |(GridWorld.toMDP gw).reward state action| ≤ 1 := by
  have h := step_reward_bounds gw (GridWorld.decode state) action
  exact abs_le.2 ⟨h.1, h.2.trans zero_le_one⟩

end TorchLeanExamples.Models.RL.GridWorld

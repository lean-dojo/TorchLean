/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.DQN
public import TorchLean.NN.Optimizer.Update
public import TorchLean.Tensor.Context.Real

/-!
# DQN Runtime Algebra Proofs

Algebraic facts about the DQN runtime helpers, chiefly the soft target-network update
`updateTarget tau online target = online * tau + target * (1 - tau)`. The helper asks only for
`One`, `Add`, `Sub` and `Mul`, with no laws, and floating-point arithmetic is not a ring, so the
identities are stated over `ℝ`.

We proved them by hand, with `simp`, `ring` and `linarith` after unfolding `updateTarget`.
Against a fixed online value, `updateTarget_sub_target` leaves `1 - tau` of the gap after each
update, so at `tau = 0.001` half of it is gone after 693 updates (0.999^693 ≈ 0.4999). For
`0 ≤ tau ≤ 1` the update is a convex combination and stays between the online and target values
(`min_le_updateTarget`, `updateTarget_le_max`), so Polyak averaging keeps every target parameter
between its old value and the online one. `polyakRule_tensor` states that the host step of
`optim.Polyak.rule`, the rule the agents run over their parameter lists, is `updateTarget` at every
entry, at every scalar type.

References:
- Mnih et al., "Human-level control through deep reinforcement learning" (2015), Nature
  518(7540):529-533, Methods, target networks: https://doi.org/10.1038/nature14236
- Polyak and Juditsky, "Acceleration of Stochastic Approximation by Averaging" (1992), SIAM
  Journal on Control and Optimization 30(4):838-855, averaging: https://doi.org/10.1137/0330046
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace DQN

/-- With `τ = 0`, a soft target update leaves the target unchanged. -/
@[simp] theorem updateTarget_zero (online target : ℝ) :
    RL.DQN.updateTarget (α := ℝ) 0 online target = target := by
  simp [RL.DQN.updateTarget]

/-- With `τ = 1`, a soft target update copies the online value. -/
@[simp] theorem updateTarget_one (online target : ℝ) :
    RL.DQN.updateTarget (α := ℝ) 1 online target = online := by
  simp [RL.DQN.updateTarget]

/-- When online and target agree, a soft update returns that common value for every `tau`. -/
@[simp] theorem updateTarget_self (tau x : ℝ) :
    RL.DQN.updateTarget (α := ℝ) tau x x = x := by
  unfold RL.DQN.updateTarget
  ring

/--
A soft update moves the target by `tau` times the online-target gap:
`updateTarget tau online target - target = tau * (online - target)`.

The identity explains target-network lag: with a small `tau`, each update closes only that
fraction of the gap.
-/
theorem updateTarget_sub_target (tau online target : ℝ) :
    RL.DQN.updateTarget (α := ℝ) tau online target - target =
      tau * (online - target) := by
  unfold RL.DQN.updateTarget
  ring

/-- For `0 ≤ tau ≤ 1` a soft update is a convex combination, so it is at least the smaller of the
online and target values. -/
theorem min_le_updateTarget {tau : ℝ} (h0 : 0 ≤ tau) (h1 : tau ≤ 1) (online target : ℝ) :
    min online target ≤ RL.DQN.updateTarget (α := ℝ) tau online target := by
  have hOnline := mul_le_mul_of_nonneg_left (min_le_left online target) h0
  have hTarget := mul_le_mul_of_nonneg_left (min_le_right online target) (sub_nonneg.2 h1)
  unfold RL.DQN.updateTarget
  linarith

/-- For `0 ≤ tau ≤ 1` a soft update is at most the larger of the online and target values. -/
theorem updateTarget_le_max {tau : ℝ} (h0 : 0 ≤ tau) (h1 : tau ≤ 1) (online target : ℝ) :
    RL.DQN.updateTarget (α := ℝ) tau online target ≤ max online target := by
  have hOnline := mul_le_mul_of_nonneg_left (le_max_left online target) h0
  have hTarget := mul_le_mul_of_nonneg_left (le_max_right online target) (sub_nonneg.2 h1)
  unfold RL.DQN.updateTarget
  linarith

/-- The host step of Polyak averaging (`optim.Polyak.rule` at `optim.Lanes.tensor`), with the
average in the parameter position and the followed value in the gradient position, is
`updateTarget tau` at every entry, at every scalar type. -/
theorem polyakRule_tensor {α : Type} [Storage α] [Context α] {s : Shape} (tau : α)
    (noState : Fin 0 → Tensor α s) (target online : Tensor α s) :
    ((optim.Polyak.rule (T := Tensor α s) tau).step (optim.Lanes.tensor s) noState target
        online).2 =
      Tensor.zipWith (RL.DQN.updateTarget tau) online target := by
  refine Tensor.ext fun i => ?_
  show Tensor.zipWith (· + ·) (Tensor.map (fun x => x * tau) online)
      (Tensor.map (fun x => x * ((1 : α) - tau)) target) i = _
  simp [RL.DQN.updateTarget]

end DQN
end RL
end TorchLean

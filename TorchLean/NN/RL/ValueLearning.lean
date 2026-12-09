/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Transition
public import TorchLean.Tensor.Layers.Activation

/-!
# Deep Value-Learning Objectives

The scalar targets and objectives behind DQN, Double DQN, DDPG, TD3 and SAC. Compute a bootstrap
target, then pass it to `loss` with the selected action. The targets go through
`TorchLean.RL.discountedBackup`, so a terminal step (`done`) gives the reward alone. A TD residual
is the target minus the selected tensor entry. Replay is `TorchLean.NN.RL.Replay`,
target-network synchronization is `RL.DQN.updateTarget`, and optimizer steps belong to the
training loops.

Each target's `done` argument is the termination flag, Gymnasium's `terminated`. A time-limit
truncation passes `false`, since the state after it has a value and the target bootstraps from it.

We wrote every target by hand from its paper. `dqnTarget` is $y_j$ of Algorithm 1 in Mnih et al.,
and with online values (`online := some q`) the target of the Double DQN section of van Hasselt,
Guez and Silver.

DDPG, TD3 and SAC share one critic target and one actor objective over `n + 1` critics, with the
entropy term as an option. `criticTarget` backs up `minimum` of the target critics at the next
action, less `temperature * logProb` under `entropy := some (temperature, logProb)`:

- with one critic and no entropy it is the DDPG target, eq. (5) of Lillicrap et al., evaluated
  with the target networks of their Algorithm 1;
- with two critics it is the clipped double-Q target of TD3, eq. (10) of Fujimoto et al., whose
  target policy smoothing, eq. (15), picks the next action the caller passes;
- with two critics and the entropy term it is the soft target of SAC, eq. (6) of the second
  Haarnoja et al. paper, with the smaller of two critics of its Section 6.

`actorObjective` is the loss of the actor, minimized: `-minimum critics`, the negated critic of
DDPG's and TD3's deterministic policy gradient, at the one critic `Q_1` that TD3's Algorithm 1
differentiates, and `temperature * logProb - minimum critics`, the SAC objective of eq. (7) at the
smaller of two critics, as in eq. (10) after reparameterization. The first Haarnoja et al. paper
folds $\alpha$ into the reward scale and fits a separate value network.

`TorchLean.NN.RL.ValueLearning.Targets` proves the equations of the three papers from these
definitions, and over `ℝ` that the clipped target is below the target of every one critic, as
TD3's underestimation argument has it, and that the entropy term moves the target by
`-γ α log π`.

Primary references:

- Mnih et al., "Human-level control through deep reinforcement learning" (2015), Nature
  518(7540):529-533, Methods, Algorithm 1: https://doi.org/10.1038/nature14236
- van Hasselt, Guez, and Silver, "Deep Reinforcement Learning with Double Q-learning" (2016),
  AAAI 2016, section "Double DQN": https://arxiv.org/abs/1509.06461
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  eq. (5) and Algorithm 1: https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018, eqs. (10) and (15) and Algorithm 1: https://arxiv.org/abs/1802.09477
- Haarnoja, Zhou, Abbeel and Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep
  Reinforcement Learning with a Stochastic Actor" (2018), ICML 2018:
  https://arxiv.org/abs/1801.01290
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905,
  eqs. (6) and (7) and Section 6: https://arxiv.org/abs/1812.05905
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace ValueLearning

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Maximum Q-value in a vector, `Softmax.maxVec` (a fold of the IEEE 754-2019 `Context.maximum`,
so a NaN entry gives NaN and `+0` is above `-0`), and `0` when `nActions = 0`. -/
def maximum {nActions : Nat} (qValues : Tensor α [nActions]) : α :=
  match nActions, qValues with
  | 0, _ => 0
  | _ + 1, qValues => (Softmax.maxVec qValues).item

/-- DQN bootstrap target `r + γ max_a Q_target(s', a)` (`maximum`), or with `online := some q` the
Double DQN target `r + γ Q_target(s', argmax_a q_a)`: the online values select the action and the
target values evaluate it. At a tie `Tensor.argmax` keeps the first index, as `torch.argmax` does,
and the first NaN online value wins the pick. With `done` or with no actions there is no next
value and the target is `reward`, bit for bit. -/
def dqnTarget {nActions : Nat} (reward gamma : α) (done : Bool)
    (nextQTarget : Tensor α [nActions]) (online : Option (Tensor α [nActions]) := none) : α :=
  if h : 0 < nActions then
    let next := match online with
      | none => maximum (α := α) nextQTarget
      | some online =>
          Tensor.getScalar nextQTarget (Tensor.argmax online ⟨0, Nat.one_pos⟩ false h).item
    RL.discountedBackup (α := α) reward gamma next done
  else reward

/-- Loss of the selected action's value against a supplied target, `error q[action] target`.

Compute the target separately with `dqnTarget` or another bootstrap rule.
`error` defaults to squared error, and Huber loss or another scalar objective can take its place.
-/
def loss {nActions : Nat} (q : Tensor α [nActions]) (action : Fin nActions)
    (target : α) (error : α → α → α := squaredError) : α :=
  error (Tensor.getScalar q action) target

/-- The smallest of `n + 1` critic values, a left fold of `Context.minimum` seeded by the first,
so a NaN critic gives NaN and `-0` orders below `+0`. It is the clipped double-Q estimate of TD3 and
SAC at two critics and the critic itself at one. -/
def minimum {n : Nat} (critics : Tensor α [n + 1]) : α :=
  (List.finRange n).foldl (fun acc i => Context.minimum acc (critics.getScalar i.succ))
    (critics.getScalar 0)

/-- The critic target of DDPG, TD3 and SAC, `r + γ (min_i Q'_i(s', a') - α log π(a'|s'))`: the
backup of `minimum nextCritics`, less `temperature * logProb` when
`entropy = some (temperature, logProb)`. -/
def criticTarget {n : Nat} (reward gamma : α) (nextCritics : Tensor α [n + 1])
    (entropy : Option (α × α) := none) (done : Bool := false) : α :=
  let clipped := minimum nextCritics
  let bootstrap := match entropy with
    | none => clipped
    | some (temperature, logProb) => clipped - temperature * logProb
  RL.discountedBackup (α := α) reward gamma bootstrap done

/-- The actor loss of DDPG, TD3 and SAC, minimized: `-minimum critics`, and
`temperature * logProb - minimum critics` when `entropy = some (temperature, logProb)`. -/
def actorObjective {n : Nat} (critics : Tensor α [n + 1])
    (entropy : Option (α × α) := none) : α :=
  match entropy with
  | none => -minimum critics
  | some (temperature, logProb) => temperature * logProb - minimum critics

end ValueLearning
end RL
end TorchLean

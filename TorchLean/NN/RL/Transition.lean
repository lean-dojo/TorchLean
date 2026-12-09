/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

-- Downstream RL modules reach `TorchLean.NN.RL` through this module, so keep its import.
module -- shake: keep-downstream

public import TorchLean.NN.RL -- shake: keep
public import TorchLean.NN.RL.Environment

/-!
# Core Reinforcement-Learning Runtime Helpers

The runtime RL layer adds two things to the mathematical core in `TorchLean.NN.RL`: a typed
transition record for tensor-valued states, over any action type, with the episode boundary of its
step, and the squared error used by
critic and TD objectives (the Huber loss is `TorchLean.Loss.Huber.term`). Bellman backups, returns
and GAE stay in the spec layer, so runtime code and proofs share one definition of each.
-/

@[expose] public section

namespace TorchLean
namespace RL

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- A typed one-step transition over a tensor-valued state. The action type is `Fin n` for `n`
discrete actions (DQN) and `Tensor α [d]` for a `d`-dimensional continuous action (DDPG, TD3 and
SAC). TD targets drop the bootstrap term where `terminated` holds; a truncated step keeps it. -/
structure Transition (α : Type) [Storage α]
    (σ : Shape) (Action : Type) extends EpisodeBoundary where
  /-- Current state `s_t`. -/
  state : Tensor α σ
  /-- Action `a_t`. -/
  action : Action
  /-- Reward `r_t`. -/
  reward : α
  /-- Next state `s_{t+1}`. -/
  nextState : Tensor α σ

/-- Squared error `d * d` with `d = prediction - target`, for critic and TD objectives. -/
def squaredError (prediction target : α) : α :=
  let d := prediction - target
  d * d

end RL
end TorchLean

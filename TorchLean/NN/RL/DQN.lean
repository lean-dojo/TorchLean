/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.BatchInput
public import TorchLean.NN.RL.ValueLearning
public import TorchLean.Tensor.TensorPack

/-!
# DQN Minibatch Helpers

`loss` is the DQN or Double-DQN loss of one transition or the mean loss of a replay minibatch, at
the bootstrap targets of `ValueLearning`. `updateTarget` is the weighted target-network update
and `polyakUpdate` applies it to every parameter of a network. The online and target Q-functions
are functions on tensors, so a caller passes any model closure.

We wrote `loss` by hand from Algorithm 1 of Mnih et al.: a transition contributes
`error (Q(s, a)) y`, and a minibatch takes the mean. Their Methods clip the error term to
$[-1, 1]$, which is the gradient of `TorchLean.Loss.Huber.term` at its default `delta = 1`, so
passing that as `error` matches the paper. `updateTarget` is the soft update
$\theta' \leftarrow \tau\theta + (1-\tau)\theta'$ from Section 3 of Lillicrap et al., who take
$\tau = 0.001$ in their Section 7. The hard copy of Mnih et al. is `tau = 1` once every $C$
updates. `DQN.updateTarget_one` and `DQN.updateTarget_sub_target` prove the copy and the gap
identity over `ℝ`, and `DQN.min_le_updateTarget` and `DQN.updateTarget_le_max` that for
`0 ≤ tau ≤ 1` the update stays between the two values.

References:
- Mnih et al., "Human-level control through deep reinforcement learning" (2015), Nature
  518(7540):529-533, Methods, Algorithm 1: https://doi.org/10.1038/nature14236
- van Hasselt, Guez, and Silver, "Deep Reinforcement Learning with Double Q-learning" (2016),
  AAAI 2016: https://arxiv.org/abs/1509.06461
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  Sections 3 and 7: https://arxiv.org/abs/1509.02971
- Polyak and Juditsky, "Acceleration of Stochastic Approximation by Averaging" (1992), SIAM
  Journal on Control and Optimization 30(4):838-855, background for moving-average
  target-network updates: https://doi.org/10.1137/0330046
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace DQN

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- `ValueLearning.loss` of the online Q-values at the DQN target of one transition, or its mean
over a replay batch (`batch := true`): `Tensor.sum` divided by `Tensor.meanDenominator`, which is
1 for an empty batch, by `Algebraic.divNat`, which does not cast the count to the scalar: in
binary16 the count of 65536 transitions casts to `∞`, and a finite sum divided by `∞` is `0`.

`double := true` takes the Double-DQN target, which selects the next action with the online network
and evaluates it with the target network. `error` is squared error unless given, such as
`TorchLean.Loss.Huber.term`. The input is cast along `BatchInput.type_eq`: a `subst` would leave
an `Eq.ndrec` in the value, at which `roundoff` stops.
-/
def loss {observationShape : Shape} {nActions : Nat}
    {Input : Type}
    (onlineQ targetQ : Tensor α observationShape → Tensor α [nActions]) (gamma : α)
    (input : Input) (batch : Bool := false)
    (double : Bool := false)
    (error : α → α → α := squaredError)
    [batchInput : BatchInput (Transition α observationShape (Fin nActions))
      (Array (Transition α observationShape (Fin nActions))) batch Input] : α :=
  let evaluate := fun tr : Transition α observationShape (Fin nActions) =>
    let target := ValueLearning.dqnTarget tr.reward gamma tr.terminated (targetQ tr.nextState)
      (online := if double then some (onlineQ tr.nextState) else none)
    ValueLearning.loss (onlineQ tr.state) tr.action target error
  match batch, batchInput with
  | false, batchInput => evaluate (cast batchInput.type_eq input)
  | true, batchInput =>
      let inputs : Array (Transition α observationShape (Fin nActions)) :=
        cast batchInput.type_eq input
      Algebraic.divNat
        (Tensor.sum (Tensor.ofFn fun index : Fin inputs.size => evaluate inputs[index]))
        (Tensor.meanDenominator [inputs.size])

/--
Weighted target-network update `tau * online + (1 - tau) * target`, for elementwise use on the
parameters of a DQN, DDPG, TD3 or SAC target network. It is evaluated in this order with `tau` as
supplied, without validation: algebraically equal rearrangements can round differently.
-/
def updateTarget {α : Type*} [One α] [Add α] [Sub α] [Mul α]
    (tau online target : α) : α :=
  tau * online + ((1 : α) - tau) * target

/-- `updateTarget` at every entry of every tensor of a parameter pack: the target network of
DQN, DDPG, TD3 and SAC after a soft update, Stable-Baselines3's `polyak_update`. -/
def polyakUpdate {α : Type} [Storage α] [One α] [Add α] [Sub α] [Mul α] {ss : List Shape}
    (tau : α) (online target : TensorPack α ss) : TensorPack α ss :=
  Pack.zipWith (fun online target => Tensor.zipWith (updateTarget tau) online target) online
    target

end DQN
end RL
end TorchLean

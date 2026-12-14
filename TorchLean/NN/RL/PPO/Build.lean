/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.PPO
public import TorchLean.NN.RL.PPO.ActorCritic
public import TorchLean.NN.Module

/-!
# PPO Actor-Critic from an Architecture

`RL.PPO.ActorCritic.build` builds an actor and a critic for batches of `batch` observations and
creates their runtime, and `RL.PPO.ActorCritic.views` lowers single-observation copies of the two
networks whose logits and values on a state of that runtime are `RL.PPO.policy` and
`RL.PPO.valueFunction`. Both take each network as a builder over the batch shape, such as
`nn.PPO.actor config` and `nn.PPO.critic config`, so one definition serves the rollout batch and
one observation. `RL.PPO.ActorCritic.predictors` evaluates the same single-observation networks
on the runtime's device over its live parameters. `nn.PPO.Config.actorStateShapes` and
`nn.PPO.Config.criticStateShapes` are the state shapes of the `nn.PPO` networks.
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace PPO

/-- Action logits and value estimates of one observation under a state of an actor-critic
runtime. -/
structure ActorCritic.Views (α : Type) [TorchLean.Storage α] (stateShapes : List Shape)
    (observationShape : Shape) (nActions : Nat) where
  /-- Action logits of one observation under the actor part of a state. -/
  policy : TensorPack α stateShapes → Tensor α observationShape → Tensor α [nActions]
  /-- Value estimate of one observation under the critic part of a state. -/
  value : TensorPack α stateShapes → Tensor α observationShape → α

/--
Build `actor [batch]` and `critic [batch]` from two fresh seeds of the global stream
(`Random.nextSeedGlobal`, the actor's first) and create their runtime with `ActorCritic.create` at
`lossConfig`, so `lossConfig := { clipEps := none }` gives A2C. `actorState` and `criticState` say
that the two networks have the state shapes `actorStateShapes` and `criticStateShapes` at every
seed and batch shape, which `rfl` shows for the networks of a concrete `nn.PPO.Config`.
-/
@[no_expose] def ActorCritic.build {observationShape : Shape} {nActions : Nat}
    {actorStateShapes criticStateShapes : List Shape} {α : Type}
    [TorchLean.Storage α] [Context α] [FromFloat α] [TensorTransfer α]
    (actor : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [nActions])))
    (critic : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [1])))
    (batch : Nat) (options : Session.Config) (lossConfig : RL.PPO.Autograd.LossConfig := {})
    (actorState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (actor batchShape)) = actorStateShapes := by
        intro _ _; rfl)
    (criticState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (critic batchShape)) = criticStateShapes := by
        intro _ _; rfl) :
    IO (ActorCritic α (actorStateShapes ++ criticStateShapes)
      (stateBatchShape batch observationShape) batch nActions) := do
  let actorSeed ← Random.nextSeedGlobal
  let criticSeed ← Random.nextSeedGlobal
  let runtime ← ActorCritic.create (α := α) options (nn.build actorSeed (actor [batch]))
    (nn.build criticSeed (critic [batch])) lossConfig
  pure (actorState actorSeed [batch] ▸ criticState criticSeed [batch] ▸ runtime)

/--
The views of `actor []` and `critic []`, lowered once into typed graphs: on a state of the runtime
of `ActorCritic.build actor critic`, `policy` and `value` are `RL.PPO.policy` and
`RL.PPO.valueFunction` of the two graphs. The graphs read their parameters from the state, so the
seed they are built at does not matter.
-/
@[no_expose] def ActorCritic.views {observationShape : Shape} {nActions : Nat}
    {actorStateShapes criticStateShapes : List Shape} {α : Type}
    [TorchLean.Storage α] [Context α]
    (actor : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [nActions])))
    (critic : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [1])))
    (actorState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (actor batchShape)) = actorStateShapes := by
        intro _ _; rfl)
    (criticState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (critic batchShape)) = criticStateShapes := by
        intro _ _; rfl) :
    IO (ActorCritic.Views α (actorStateShapes ++ criticStateShapes) observationShape nActions) :=
  do
  let actorModel := nn.build 0 (actor [])
  let criticModel := nn.build 0 (critic [])
  let actorGraph ← nn.Sequential.lowerToTypedGraph (α := α) actorModel
  let criticGraph ← nn.Sequential.lowerToTypedGraph (α := α) criticModel
  let split (state : TensorPack α (actorStateShapes ++ criticStateShapes)) :=
    (actorState 0 [] ▸ criticState 0 [] ▸ state :
      TensorPack α (nn.Sequential.stateShapes actorModel ++
        nn.Sequential.stateShapes criticModel))
  pure
    { policy := fun state => policy actorGraph actorModel criticModel (split state)
      value := fun state => valueFunction criticGraph actorModel criticModel (split state) }

/-- Action logits and value estimates of one observation, evaluated on the runtime of an
actor-critic module. -/
structure ActorCritic.Predictors (α : Type) [TorchLean.Storage α] (observationShape : Shape)
    (nActions : Nat) where
  /-- Action logits of one observation under the module's current actor. -/
  policy : Tensor α observationShape → IO (Tensor α [nActions])
  /-- Value estimate of one observation under the module's current critic. -/
  value : Tensor α observationShape → IO α

/--
The device predictors (`nn.Sequential.predictor`) of `actor []` and `critic []` over the live
parameters of `m`, a runtime of `ActorCritic.build actor critic`: the actor part and the critic part
of its state, which every optimizer step of `m` updates in place, so the predictors need not be
rebuilt. On CUDA a call uploads its observation and reads back its logits or value, and no parameter
leaves the device. They compute what `views` computes on the state of `m`, on `m`'s runtime instead
of the host.
-/
@[no_expose] def ActorCritic.predictors {observationShape : Shape} {nActions batch : Nat}
    {actorStateShapes criticStateShapes : List Shape} {α : Type}
    [TorchLean.Storage α] [Context α] [TensorTransfer α]
    (actor : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [nActions])))
    (critic : (batchShape : Shape) →
      nn.Builder (nn.Sequential (batchShape ++ observationShape) (batchShape ++ [1])))
    (m : ActorCritic α (actorStateShapes ++ criticStateShapes)
      (stateBatchShape batch observationShape) batch nActions)
    (actorState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (actor batchShape)) = actorStateShapes := by
        intro _ _; rfl)
    (criticState : ∀ seed batchShape,
      nn.Sequential.stateShapes (nn.build seed (critic batchShape)) = criticStateShapes := by
        intro _ _; rfl) :
    IO (ActorCritic.Predictors α observationShape nActions) := do
  let actorModel := nn.build 0 (actor [])
  let criticModel := nn.build 0 (critic [])
  let (actorParams, criticParams) := m.parameters.split
  let runtime := m.runtime
  let policy ← nn.Sequential.predictor actorModel runtime (actorParams.cast (actorState 0 []).symm)
  let value ← nn.Sequential.predictor criticModel runtime
    (criticParams.cast (criticState 0 []).symm)
  pure
    { policy
      value := fun observation => do
        pure (Tensor.item (Tensor.reshape (← value observation) [] (by simp))) }

end PPO
end RL

namespace nn.PPO.Config

/-- State shapes of `nn.PPO.actor config` at every seed and batch shape for a valid `config`: the
weight and the bias of each of its two linear layers. -/
abbrev actorStateShapes (config : Config) : List Shape :=
  [[config.hiddenWidth, config.observationWidth], [config.hiddenWidth],
    [config.actionCount, config.hiddenWidth], [config.actionCount]]

/-- State shapes of `nn.PPO.critic config` at every seed and batch shape for a valid `config`. -/
abbrev criticStateShapes (config : Config) : List Shape :=
  [[config.hiddenWidth, config.observationWidth], [config.hiddenWidth], [1, config.hiddenWidth],
    [1]]

end nn.PPO.Config

end TorchLean

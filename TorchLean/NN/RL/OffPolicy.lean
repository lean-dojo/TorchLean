/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.DQN
public import TorchLean.NN.RL.Environment
public import TorchLean.NN.RL.OffPolicy.Autograd
public import TorchLean.NN.RL.Replay
public import TorchLean.NN.Module
public import TorchLean.NN.Module.Evaluator
public import TorchLean.NN.Checkpoint
public import TorchLean.NN.Module.Auxiliary
public import TorchLean.NN.Random
public import TorchLean.NN.Training
public import TorchLean.Tensor.Random

/-!
# DDPG, TD3 and SAC

One off-policy actor-critic runtime, `OffPolicy.Agent`, runs DDPG, TD3 and SAC. They share the
replay buffer `RL.Replay.Buffer`, the soft target update `optim.Polyak.rule`, the critic target
`RL.ValueLearning.criticTarget` and the critic regression `OffPolicy.Autograd.criticLoss`, and
differ in four settings of `OffPolicy.Config`:

- `policy`: the deterministic actor of DDPG and TD3, or the squashed Gaussian of SAC;
- `critics`: one critic for DDPG, the twin critics of TD3 and SAC, whose targets back up the
  smaller next value;
- `policyDelay` and `targetNoise`: TD3's delayed actor and target updates and its target policy
  smoothing;
- the entropy temperature `α` of SAC, `exp` of a trained log-temperature from
  `initialTemperature`, which enters the target and the actor loss.

`Config.ddpg`, `Config.td3` and `Config.sac` are the three algorithms at the defaults of
Stable-Baselines3, with the `N(0, 0.1)` exploration noise of Fujimoto et al., Section 6.1, for
the deterministic actors.

Each `Agent.update` on a batch of transitions does what Stable-Baselines3's `train` does for one
gradient step:

1. the next action `a'` comes from the target actor (DDPG, TD3), moved by the clipped noise of
   `targetNoise` (TD3), or is sampled from the actor (SAC), and the target critics evaluate it;
2. the targets are `criticTarget r γ Q'(s', a') (entropy := some (α, log π(a'|s'))) done`, with
   the entropy term for SAC alone (`OffPolicy.Autograd.criticTargets`);
3. the critics take one optimizer step on `criticLoss` against those targets, steps 1 to 3 being
   the loss of `OffPolicy.Autograd.criticObjectiveDef`;
4. every `policyDelay` updates, the actor and the temperature take one step on the loss of
   `OffPolicy.Autograd.actorObjectiveDef` at the updated critics, and the target critics, and for a
   deterministic actor the target actor, move by Polyak averaging at `tau`.

The gradients come from the autograd tape of `nn.ObjectiveModule`, the steps from the
`optim.Config` of each objective, on the CPU or on CUDA as `Session.Config` selects. Every network
evaluation outside a step runs where the parameters are: the target networks are copies of the
online ones (`ParamList.copy`) updated by `ParamList.update` with `optim.Polyak.rule`, the critic
objective holds the discount, the live log-temperature and the target networks as frozen state and
the actor objective the critics' live parameters (`ParamList.frozen`), and `Agent.act` is the
device predictor of the actor (`nn.Sequential.predictor`) on one observation, followed by
`OffPolicy.Autograd.act` on the host. On CUDA no update or action reads a parameter back to the
host or sends one up: an update uploads its minibatch, rewards, terminal flags and noise and reads
nothing back, an action uploads its observation and reads back the actor's output.
`train` collects transitions with uniform random actions for the first `learningStarts` steps and
with `Agent.act` after them, and updates once per step from then on.

References:
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  Algorithm 1: https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018, Algorithm 1 and Section 6.1: https://arxiv.org/abs/1802.09477
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905,
  Algorithm 1: https://arxiv.org/abs/1812.05905
- Stable-Baselines3 `DDPG`, `TD3` and `SAC`:
  https://stable-baselines3.readthedocs.io/en/master/modules/td3.html
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace OffPolicy

open nn.ContinuousControl (Policy)

/-- The settings of DDPG, TD3 and SAC. The defaults are DDPG's. -/
structure Config where
  /-- The policy of the actor. -/
  policy : Policy := .deterministic
  /-- The number of critics, at least one. -/
  critics : Nat := 1
  /-- The discount factor `γ`. -/
  gamma : Float := 0.99
  /-- The soft-update rate `τ` of the target networks. -/
  tau : Float := 0.005
  /-- The number of critic updates per actor and target update. -/
  policyDelay : Nat := 1
  /-- The standard deviation `σ` and the clip `c` of the target policy smoothing noise
  `clip(σ ε, -c, c)` of a deterministic actor, or `none` for no smoothing. -/
  targetNoise : Option (Float × Float) := none
  /-- The standard deviation of the Gaussian exploration noise of a deterministic actor. -/
  explorationNoise : Float := 0.1
  /-- The initial entropy temperature `α` of a squashed-Gaussian actor. -/
  initialTemperature : Float := 1
  /-- Whether a squashed-Gaussian actor trains its temperature toward the target entropy
  `-actionWidth`. -/
  learnTemperature : Bool := true
  /-- The number of transitions per update. -/
  batchSize : Nat := 256
  /-- The capacity of the replay buffer. -/
  bufferCapacity : Nat := 1000000
  /-- The number of steps with uniform random actions before the first update. -/
  learningStarts : Nat := 100
  /-- The optimizer of the actor and the temperature. -/
  actorOptimizer : optim.Config := optim.adam { lr := 1e-3 }
  /-- The optimizer of the critics. -/
  criticOptimizer : optim.Config := optim.adam { lr := 1e-3 }

/-- DDPG: one critic, a deterministic actor, no delay and no target smoothing. -/
def Config.ddpg : Config := {}

/-- TD3: twin critics, the actor and the targets updated every second step, and the target
smoothing noise `clip(0.2 ε, -0.5, 0.5)`. -/
def Config.td3 : Config :=
  { critics := 2, policyDelay := 2, targetNoise := some (0.2, 0.5) }

/-- SAC: a squashed-Gaussian actor, twin critics, a learned temperature from `1` and the learning
rate `3e-4`. -/
def Config.sac : Config :=
  { policy := .squashedGaussian, critics := 2, actorOptimizer := optim.adam { lr := 3e-4 },
    criticOptimizer := optim.adam { lr := 3e-4 } }

/-- An environment with observations of `observationWidth` features, actions in
`[-1, 1]^actionWidth` and `Float` rewards. -/
abbrev Environment (State : Type) (observationWidth actionWidth : Nat) :=
  Env State (Tensor Float [actionWidth]) (Tensor Float [observationWidth]) Float

/-- The transitions the replay buffer stores. -/
abbrev Experience (observationWidth actionWidth : Nat) :=
  Transition Float [observationWidth] (Tensor Float [actionWidth])

/-- A DDPG, TD3 or SAC agent. The network shapes stay inside its functions. -/
structure Agent (observationWidth actionWidth : Nat) where
  /-- The action at an observation: with the exploration noise, or a sample of the policy, when
  `explore` holds, and the noise-free action `μ(s)` or `tanh(mean)` otherwise. -/
  act : Tensor Float [observationWidth] → (explore : Bool) → IO (Tensor Float [actionWidth])
  /-- One update on a batch of `batchSize` transitions. -/
  update : Array (Experience observationWidth actionWidth) → IO Unit
  /-- The current entropy temperature `α`. -/
  temperature : IO Float
  /-- Write the actor's parameters and then the critics' (`Checkpoint.State.save`), for example
  before the first update, so that another implementation can start from them. An agent not made
  by `Agent.create` throws unless it gives its own. -/
  saveState : System.FilePath → IO Unit := fun _ =>
    throw <| IO.userError "off-policy: this agent does not save its parameters"

namespace Agent

/-- `scale * ε` at every entry of `s`, for independent approximate standard-normal draws `ε` of
`key`, clipped to `[-c, c]` when `clip = some c`. -/
def gaussianNoise (key : UInt64) (s : Shape) (scale : Float) (clip : Option Float) :
    Tensor Float s :=
  Tensor.map (fun draw =>
      let scaled := scale * draw
      match clip with
      | none => scaled
      | some c => max (-c) (min c scaled))
    (Random.normal (α := Float) key (s := s))

/-- Build the actor and the critics of `models` for `config` from the global seed stream, with
targets equal to them, and bind their updates. `sameActorState` says that the actor built for one
observation has the state shapes of the actor built for a batch. -/
def create (models : nn.ContinuousControl.Config) (config : Config) (runtime : Session.Config)
    (sameActorState : ∀ seed,
      nn.Sequential.stateShapes
          (nn.build seed (nn.ContinuousControl.actor models config.policy [config.batchSize])) =
        nn.Sequential.stateShapes
          (nn.build seed (nn.ContinuousControl.actor models config.policy [1])) :=
      by intro _; rfl) :
    IO (Agent models.observationWidth models.actionWidth) := do
  if config.batchSize = 0 then
    throw <| IO.userError "off-policy: batchSize must be positive"
  if config.policyDelay = 0 then
    throw <| IO.userError "off-policy: policyDelay must be positive"
  match config.critics with
  | 0 => throw <| IO.userError "off-policy: at least one critic is needed"
  | count + 1 => do
    let batch := config.batchSize
    let observationWidth := models.observationWidth
    let actionWidth := models.actionWidth
    let deterministic := config.policy == .deterministic
    let actorSeed ← Random.nextSeedGlobal
    let criticSeed ← Random.nextSeedGlobal
    let noiseSeed ← Random.nextSeedGlobal
    let actor := nn.build actorSeed (nn.ContinuousControl.actor models config.policy [batch])
    let single := nn.build actorSeed (nn.ContinuousControl.actor models config.policy [1])
    let critics := nn.build criticSeed (nn.ContinuousControl.critics models batch count)
    let criticDef := Autograd.criticObjectiveDef config.policy actor critics config.gamma
      (Float.log config.initialTemperature)
    IO.ofExcept criticDef.validate
    IO.ofExcept criticDef.init.validate
    let criticParams ← ParamList.ofPlan (α := Float) (nn.Sequential.init critics)
      (nn.Sequential.roles critics) runtime
    -- The actor objective holds the actor, the log-temperature and the critics' live parameters,
    -- frozen, so its step reads the critics where they are.
    let own ← ParamList.ofPlan (α := Float)
      (Autograd.actorInit config.policy actor (Float.log config.initialTemperature))
      (Autograd.actorRoles config.policy actor config.learnTemperature) runtime
    let actorModule ← nn.ObjectiveModule.ofParams
      (Autograd.actorObjectiveDef config.policy actor critics
        (Float.log config.initialTemperature) config.learnTemperature) runtime Float
      (Pack.append own (ParamList.frozen criticParams))
    let actorStep ← nn.ObjectiveModule.packStep actorModule config.actorOptimizer
    let (actorParams, logTemperature) := own.split
    -- The target networks: device copies on CUDA, moved by Polyak averaging on the device. SAC's
    -- next action comes from the actor itself.
    let targetCritics ← ParamList.copy runtime criticParams
    let targetActor ← if deterministic then ParamList.copy runtime actorParams
      else pure actorParams
    -- The critic objective reads the discount, the live log-temperature and the target networks
    -- where they are, so its targets need no value read back.
    let discount ← ParamList.ofPlan (α := Float) (Autograd.discountInit config.gamma)
      (StateRoles.all .frozen) runtime
    let criticModule ← nn.ObjectiveModule.ofParams criticDef runtime Float
      (Pack.append criticParams (Pack.append (Pack.append (Pack.append discount
        (ParamList.frozen logTemperature)) (ParamList.frozen targetActor)) targetCritics))
    let criticStep ← nn.ObjectiveModule.packStep criticModule config.criticOptimizer
    let policy ← nn.Sequential.predictor single runtime
      (actorParams.cast (sameActorState actorSeed))
    let updates ← IO.mkRef 0
    let draws ← IO.mkRef 0
    let nextKey : IO UInt64 := do
      let counter ← draws.modifyGet fun counter => (counter, counter + 1)
      pure (Random.keyOf noiseSeed counter)
    let temperature : IO Float := do
      let .cons value .nil ← ParamList.values logTemperature
      pure (Float.exp value.item)
    let act := fun (observation : Tensor Float [observationWidth]) (explore : Bool) => do
      let output ← policy (observation.reshape [1, observationWidth] (by simp))
      let noise : Tensor Float [1, actionWidth] ←
        if !explore then pure (Tensor.zeros [1, actionWidth])
        else if deterministic then
          pure (gaussianNoise (← nextKey) [1, actionWidth] config.explorationNoise none)
        else pure (gaussianNoise (← nextKey) [1, actionWidth] 1 none)
      let (action, _) := Autograd.act (m := Id) (α := Float) config.policy output noise
      pure (action.reshape [actionWidth] (by simp [actionWidth]))
    let update := fun (transitions : Array (Experience observationWidth actionWidth)) => do
      if h : transitions.size = batch then
        let row : Fin batch → Experience observationWidth actionWidth :=
          fun b => transitions[b.val]'(by have := b.isLt; omega)
        let observations : Tensor Float [batch, observationWidth] :=
          Tensor.stackLeading fun b => (row b).state
        let actions : Tensor Float [batch, actionWidth] :=
          Tensor.stackLeading fun b => (row b).action
        let nextObservations : Tensor Float [batch, observationWidth] :=
          Tensor.stackLeading fun b => (row b).nextState
        let nextNoise : Tensor Float [batch, actionWidth] ←
          if deterministic then
            match config.targetNoise with
            | none => pure (Tensor.zeros [batch, actionWidth])
            | some (scale, clip) =>
                pure (gaussianNoise (← nextKey) [batch, actionWidth] scale (some clip))
          else pure (gaussianNoise (← nextKey) [batch, actionWidth] 1 none)
        let rewards : Tensor Float [batch] := Tensor.ofFn fun b => (row b).reward
        let terminal : Tensor Float [batch] := Tensor.ofFn fun b =>
          if (row b).terminated then 1 else 0
        criticStep (.cons observations (.cons actions (.cons nextObservations (.cons nextNoise
          (.cons rewards (.cons terminal .nil)))))) .nil
        let completed ← updates.modifyGet fun n => (n + 1, n + 1)
        if completed % config.policyDelay == 0 then
          let actorNoise : Tensor Float [batch, actionWidth] ←
            if deterministic then pure (Tensor.zeros [batch, actionWidth])
            else pure (gaussianNoise (← nextKey) [batch, actionWidth] 1 none)
          actorStep (.cons observations (.cons actorNoise .nil)) .nil
          ParamList.update runtime (optim.Polyak.rule config.tau) targetCritics criticParams
          if deterministic then
            ParamList.update runtime (optim.Polyak.rule config.tau) targetActor actorParams
      else
        throw <| IO.userError
          s!"off-policy: a batch of {transitions.size} transitions, expected {batch}"
    let saveState := fun (path : System.FilePath) => do
      Checkpoint.State.save (Pack.append (← ParamList.values actorParams)
        (← ParamList.values criticParams)) path
    pure { act, update, temperature, saveState }

end Agent

/-- The return of the noise-free policy of `agent` from the initial state of `env`, or from
`start` when given, over at most `maxSteps` steps or until the episode ends. -/
def evaluationReturn {State : Type} {observationWidth actionWidth : Nat}
    (agent : Agent observationWidth actionWidth)
    (env : Environment State observationWidth actionWidth) (maxSteps : Nat)
    (start : Option State := none) : IO Float := do
  let mut state := start.getD env.initialState
  let mut total : Float := 0
  for _ in [0:maxSteps] do
    let action ← agent.act (env.observe state) false
    let result := env.step state action
    total := total + result.reward
    state := result.state
    if result.isDone then
      break
  return total

/-- Run `steps` environment steps of `agent` on `env` under `config`, from the global seed stream:
uniform random actions for the first `learningStarts` steps and exploring actions of `agent` after
them, each transition stored in a replay buffer of `bufferCapacity`, and one `agent.update` on
`batchSize` uniformly sampled transitions per step once more than `learningStarts` have been
collected. An ended episode restarts from `env.initialState`, or episode `k` (counted from `0`)
from `reset k` when given, as an environment with random initial states does. The history's one
series, `return`, holds `evaluationReturn env maxEvaluationSteps` before training and every
`evaluationEvery` steps, or with `evaluationStarts` the mean return from each of its states.
`onStep step ms` follows every update with the step's index and the update's wall time in
milliseconds, from a clock reading before `agent.update` to the return of `synchronize` after it
(by default nothing, so the time can leave out device work still queued; pass
`LibTorch.synchronize` to time an update on CUDA to its end).
-/
def train {State : Type} {observationWidth actionWidth : Nat}
    (agent : Agent observationWidth actionWidth) (config : Config)
    (env : Environment State observationWidth actionWidth) (steps evaluationEvery : Nat)
    (maxEvaluationSteps : Nat) (onEvaluation : Nat → Float → IO Unit := fun _ _ => pure ())
    (reset : Option (Nat → State) := none) (evaluationStarts : List State := [])
    (onStep : Nat → Float → IO Unit := fun _ _ => pure ()) (synchronize : IO Unit := pure ()) :
    IO Trainer.MetricHistory := do
  let restart (episode : Nat) : State := match reset with
    | some draw => draw episode
    | none => env.initialState
  let evaluate : IO Float := do
    if evaluationStarts.isEmpty then evaluationReturn agent env maxEvaluationSteps
    else
      let mut total := 0.0
      for start in evaluationStarts do
        total := total + (← evaluationReturn agent env maxEvaluationSteps (some start))
      pure (total / evaluationStarts.length.toFloat)
  let seed ← Random.nextSeedGlobal
  let actionSeed := Random.streamOf seed 0
  let replaySeed := Random.streamOf seed 1
  let initial ← evaluate
  onEvaluation 0 initial
  let mut curve := (Trainer.MetricHistory.single "return" "#59a14f").push 0 #[initial]
  let mut buffer : Replay.Buffer (Experience observationWidth actionWidth) :=
    .empty config.bufferCapacity
  let mut episode := 0
  let mut state := restart episode
  let mut counter := 0
  for step in [0:steps] do
    let observation := env.observe state
    let action ←
      if step < config.learningStarts then
        pure <| Tensor.map (fun u => 2 * u - 1)
          (Random.uniform (α := Float) (Random.keyOf actionSeed step) (s := [actionWidth]))
      else agent.act observation true
    let result := env.step state action
    buffer := buffer.push
      { state := observation, action, reward := result.reward,
        nextState := env.observe result.state, toEpisodeBoundary := result.toEpisodeBoundary }
    if result.isDone then
      episode := episode + 1
      state := restart episode
    else
      state := result.state
    if step + 1 > config.learningStarts then
      let (next, batch) := buffer.sampleRandom replaySeed counter config.batchSize
      counter := next
      let t0 ← IO.monoNanosNow
      agent.update batch
      synchronize
      let t1 ← IO.monoNanosNow
      onStep step ((t1 - t0).toFloat / 1e6)
    if evaluationEvery > 0 && (step + 1) % evaluationEvery == 0 then
      let average ← evaluate
      onEvaluation (step + 1) average
      curve := curve.push (step + 1) #[average]
  return curve

end OffPolicy
end RL
end TorchLean

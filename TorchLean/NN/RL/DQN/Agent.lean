/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.DQN
public import TorchLean.NN.RL.DQN.Autograd
public import TorchLean.NN.RL.Environment
public import TorchLean.NN.RL.Eval
public import TorchLean.NN.RL.Replay
public import TorchLean.NN.Builder
public import TorchLean.NN.Module
public import TorchLean.NN.Module.Auxiliary
public import TorchLean.NN.Random
public import TorchLean.NN.Training
public import TorchLean.Tensor.Random

/-!
# DQN and Double DQN

The deep Q-network of Mnih et al. (2015) on a discrete action space, and Double DQN (van Hasselt,
Guez and Silver 2016) as the option `Config.double`. The Q-network is `nn.mlp` at the settings
`Config.network`, its outputs read as one value per action. Each `Agent.update` on a replay batch:

1. evaluates the target network (and, for Double DQN, the online network) at the next
   observations, with the device predictor `nn.Sequential.predictor` over the target and the
   online parameters;
2. forms the targets `ValueLearning.dqnTarget r γ done Q'(s')`, with the online network's values
   as `online` for Double DQN, so that the online network selects and the target network
   evaluates;
3. takes one optimizer step on `DQN.Autograd.loss`, the Huber loss of the selected Q-values at the
   targets, read by `Op.gather` (`objectiveDef`), on the autograd tape of `nn.ObjectiveModule`;
4. every `targetUpdateInterval` updates, moves the target network by Polyak averaging at `tau`
   (`ParamList.update` with `optim.Polyak.rule`; `tau = 1` copies it, the hard update of the
   paper).

The target network is a copy of the online parameters (`ParamList.copy`), on the device on CUDA,
so no update reads a parameter back or sends one up; the targets are built on the host from the
next values the predictors read back. The Q-network is any `nn.Sequential` (`Agent.ofNetwork`),
the MLP `nn.mlp` at `Config.network` by default (`Agent.create`).

`train` collects transitions with an ε-greedy policy, ε falling linearly from `initialEpsilon` to
`finalEpsilon` over `explorationSteps` steps, stores them in `RL.Replay.Buffer`, and updates every
`trainFrequency` steps once `learningStarts` transitions are stored. The defaults are those of
Stable-Baselines3's `DQN` except where noted on the field.

References:
- Mnih et al., "Human-level control through deep reinforcement learning" (2015), Nature
  518:529-533, Algorithm 1 and Methods: https://doi.org/10.1038/nature14236
- van Hasselt, Guez and Silver, "Deep Reinforcement Learning with Double Q-learning" (2016),
  AAAI 2016, eq. (4): https://arxiv.org/abs/1509.06461
- Stable-Baselines3 `DQN`: https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace DQN

/-- The settings of DQN. -/
structure Config where
  /-- The discount factor `γ`. -/
  gamma : Float := 0.99
  /-- Double DQN: the online network selects the next action and the target network values it. -/
  double : Bool := false
  /-- The `nn.mlp` settings of the Q-network: one `tanh` hidden layer of `64` units by default. -/
  network : nn.MLP.Config := { hiddenWidths := [64], activation := .tanh }
  /-- The number of transitions per update. -/
  batchSize : Nat := 32
  /-- The capacity of the replay buffer. -/
  bufferCapacity : Nat := 1000000
  /-- The number of stored transitions before the first update. -/
  learningStarts : Nat := 100
  /-- The number of environment steps per update. -/
  trainFrequency : Nat := 4
  /-- The number of updates between target-network updates. -/
  targetUpdateInterval : Nat := 10000
  /-- The soft-update rate of the target network; `1` copies the online network. -/
  tau : Float := 1
  /-- The exploration rate at the first step. -/
  initialEpsilon : Float := 1
  /-- The exploration rate after `explorationSteps` steps. -/
  finalEpsilon : Float := 0.05
  /-- The number of steps over which ε falls linearly (Stable-Baselines3 takes a fraction of the
  run, `0.1`). -/
  explorationSteps : Nat := 1000
  /-- The optimizer of the Q-network. -/
  optimizer : optim.Config := optim.adam { lr := 1e-4 }

/-- The exploration rate at `step`: linear from `initialEpsilon` to `finalEpsilon` over
`explorationSteps` steps, then constant. -/
def Config.epsilon (config : Config) (step : Nat) : Float :=
  if step ≥ config.explorationSteps then config.finalEpsilon
  else config.initialEpsilon + (config.finalEpsilon - config.initialEpsilon) *
    step.toFloat / config.explorationSteps.toFloat

/-- An environment with observations of `observationWidth` features, `n` discrete actions and
`Float` rewards. -/
abbrev Environment (State : Type) (observationWidth n : Nat) :=
  Env State (Fin n) (Tensor Float [observationWidth]) Float

/-- The transitions the replay buffer stores. -/
abbrev Experience (observationWidth n : Nat) :=
  Transition Float [observationWidth] (Fin n)

/-- The DQN objective on a batch: the state is the Q-network, the inputs the observations and the
targets, the data input the actions, and the loss `DQN.Autograd.loss`, the mean Huber loss of
`Q(s, a)` at the targets. -/
def objectiveDef {batch observationWidth n : Nat}
    (q : nn.Sequential [batch, observationWidth] [batch, n]) :
    ObjectiveDef (Fin n) (nn.Sequential.stateShapes q) [[batch, observationWidth], [batch]]
      [[batch]] :=
  { init := nn.Sequential.init q
    roles := nn.Sequential.roles q
    validate := nn.Sequential.validate q
    loss := fun {α} => by
      intro _ _; exact
        (fun {m} _ _ =>
          CurriedRef.curry (Ref := fun sh => Ops.Ref (m := m) (α := α) sh)
            (ss := nn.Sequential.stateShapes q ++ [[batch, observationWidth], [batch]])
            (β := Ops.DataRef (m := m) (α := α) (Fin n) [batch] →
              m (Ops.Ref (m := m) (α := α) Shape.scalar))
            (fun args actions => do
              let (params, inputs) :=
                Pack.split (F := fun sh => Ops.Ref (m := m) (α := α) sh)
                  (ss₁ := nn.Sequential.stateShapes q)
                  (ss₂ := [[batch, observationWidth], [batch]]) args
              let .cons observations (.cons targets .nil) := inputs
              let values ← nn.Sequential.forwardState (model := q) (α := α) (m := m) .train
                params observations
              Autograd.loss (m := m) (α := α) values actions targets)) }

/-- A DQN agent. The network shapes stay inside its functions. -/
structure Agent (observationWidth n : Nat) where
  /-- The current Q-values at one observation. -/
  values : Tensor Float [observationWidth] → IO (Tensor Float [n])
  /-- One update on a batch of `batchSize` transitions. -/
  update : Array (Experience observationWidth n) → IO Unit
  /-- The loss of `objectiveDef` on a batch of `batchSize` transitions, at the current targets. -/
  loss : Array (Experience observationWidth n) → IO Float

namespace Agent

/-- The agent of the Q-network `network`, built at the batch `config.batchSize` for the updates and
at `1` for `values` from one seed of the global stream, with a target network equal to it, and its
update bound. `sameState` says that the two builds have the same state shapes. The network is any
`nn.Sequential` from observations to one value per action: an MLP (`create`), a convolutional
network that reshapes the observation, or any other.

The target network is a copy of the online parameters (`ParamList.copy`), moved by
`ParamList.update` with `optim.Polyak.rule tau`; the next values and `values` are device
predictors (`nn.Sequential.predictor`) over the target and the online parameters. On CUDA no
update or value reads a parameter back to the host or sends one up. -/
def ofNetwork (observationWidth n : Nat) (config : Config) (runtime : Session.Config)
    (network : (batch : Nat) → nn.Builder (nn.Sequential [batch, observationWidth] [batch, n]))
    (sameState : ∀ seed,
      nn.Sequential.stateShapes (nn.build seed (network config.batchSize)) =
        nn.Sequential.stateShapes (nn.build seed (network 1))) :
    IO (Agent observationWidth n) := do
  if config.batchSize = 0 then
    throw <| IO.userError "DQN: batchSize must be positive"
  if config.targetUpdateInterval = 0 then
    throw <| IO.userError "DQN: targetUpdateInterval must be positive"
  let batch := config.batchSize
  let seed ← Random.nextSeedGlobal
  let q := nn.build seed (network batch)
  let single := nn.build seed (network 1)
  let module ← nn.ObjectiveModule.instantiate (α := Float) (objectiveDef q) runtime
  let step ← nn.ObjectiveModule.packStep module config.optimizer
  let online := ScalarTrainer.state module
  let target ← ParamList.copy runtime online
  let targetValues ← nn.Sequential.predictor q runtime target
  let onlineValues ← nn.Sequential.predictor q runtime online
  let singleValues ← nn.Sequential.predictor single runtime (online.cast (sameState seed))
  let updates ← IO.mkRef (0 : Nat)
  let inputs := fun (transitions : Array (Experience observationWidth n)) => do
    if h : transitions.size = batch then
      let row : Fin batch → Experience observationWidth n :=
        fun b => transitions[b.val]'(by have := b.isLt; omega)
      let observations : Tensor Float [batch, observationWidth] :=
        Tensor.stackLeading fun b => (row b).state
      let nextObservations : Tensor Float [batch, observationWidth] :=
        Tensor.stackLeading fun b => (row b).nextState
      let actions : Tensor (Fin n) [batch] := Tensor.ofFn fun b => (row b).action
      let nextTarget ← targetValues nextObservations
      let nextOnline ← if config.double then onlineValues nextObservations else pure nextTarget
      let targets : Tensor Float [batch] := Tensor.ofFn fun b =>
        ValueLearning.dqnTarget (row b).reward config.gamma (row b).terminated
          (Tensor.unstack nextTarget b)
          (online := if config.double then some (Tensor.unstack nextOnline b) else none)
      let pack : TensorPack Float [[batch, observationWidth], [batch]] :=
        .cons observations (.cons targets .nil)
      let data : TensorPack (Fin n) [[batch]] := .cons actions .nil
      pure (pack, data)
    else
      throw <| IO.userError s!"DQN: a batch of {transitions.size} transitions, expected {batch}"
  let values := fun (observation : Tensor Float [observationWidth]) => do
    let output ← singleValues (observation.reshape [1, observationWidth] (by simp))
    pure (output.reshape [n] (by simp))
  let update := fun (transitions : Array (Experience observationWidth n)) => do
    let (pack, data) ← inputs transitions
    step pack data
    let completed ← updates.modifyGet fun k => (k + 1, k + 1)
    if completed % config.targetUpdateInterval == 0 then
      ParamList.update runtime (optim.Polyak.rule config.tau) target online
  let loss := fun (transitions : Array (Experience observationWidth n)) => do
    let (pack, data) ← inputs transitions
    pure (← module.loss pack data).item
  pure { values, update, loss }

/-- `ofNetwork` at the MLP `nn.mlp observationWidth n config.network`. -/
def create (observationWidth n : Nat) (config : Config) (runtime : Session.Config)
    (sameState : ∀ seed,
      nn.Sequential.stateShapes
          (nn.build seed (nn.mlp observationWidth n config.network [config.batchSize])) =
        nn.Sequential.stateShapes (nn.build seed (nn.mlp observationWidth n config.network [1])) :=
      by intro _; rfl) :
    IO (Agent observationWidth n) :=
  ofNetwork observationWidth n config runtime
    (fun batch => nn.mlp observationWidth n config.network [batch]) sameState

end Agent

/-- The return of the greedy policy of `agent` from the initial state of `env`, over at most
`maxSteps` steps or until the episode ends. -/
def evaluationReturn {State : Type} {observationWidth n : Nat} [NeZero n]
    (agent : Agent observationWidth n) (env : Environment State observationWidth n)
    (maxSteps : Nat) : IO Float := do
  let mut state := env.initialState
  let mut total : Float := 0
  for _ in [0:maxSteps] do
    let result := env.step state (Eval.greedy (← agent.values (env.observe state)))
    total := total + result.reward
    state := result.state
    if result.isDone then
      break
  return total

/-- Run `steps` environment steps of `agent` on `env` under `config`, from the global seed stream.
Step `t` takes a uniform action with probability `config.epsilon t`, from the entries `0` and `1`
of `Random.keyOf actionSeed t`, and the greedy action otherwise. Every transition goes into a
replay buffer of `bufferCapacity`, and once it holds `learningStarts` transitions, every
`trainFrequency`-th step updates on `batchSize` uniformly sampled ones. An ended episode, or one of
`maxEpisodeSteps` steps, restarts from `env.initialState`. The history's one series,
`greedy return`, holds `evaluationReturn env maxEvaluationSteps` before training and every
`evaluationEvery` steps. -/
def train {State : Type} {observationWidth n : Nat} [NeZero n]
    (agent : Agent observationWidth n) (config : Config)
    (env : Environment State observationWidth n) (steps maxEpisodeSteps evaluationEvery : Nat)
    (maxEvaluationSteps : Nat) (onEvaluation : Nat → Float → IO Unit := fun _ _ => pure ()) :
    IO Trainer.MetricHistory := do
  let seed ← Random.nextSeedGlobal
  let actionSeed := Random.streamOf seed 0
  let replaySeed := Random.streamOf seed 1
  let initial ← evaluationReturn agent env maxEvaluationSteps
  onEvaluation 0 initial
  let mut curve := (Trainer.MetricHistory.single "greedy return").push 0 #[initial]
  let mut buffer : Replay.Buffer (Experience observationWidth n) := .empty config.bufferCapacity
  let mut state := env.initialState
  let mut episodeSteps := 0
  let mut counter := 0
  for step in [0:steps] do
    let observation := env.observe state
    let key := Random.keyOf actionSeed step
    let draw : Float := Random.sampleUnit (Random.sampleNat key 0) ((2 : Nat) ^ 32)
    let action : Fin n ←
      if draw < config.epsilon step then
        pure ⟨Random.sampleNat key 1 % n, Nat.mod_lt _ (Nat.pos_of_ne_zero (NeZero.ne n))⟩
      else pure (Eval.greedy (← agent.values observation))
    let result := env.step state action
    buffer := buffer.push
      { state := observation, action, reward := result.reward,
        nextState := env.observe result.state, toEpisodeBoundary := result.toEpisodeBoundary }
    episodeSteps := episodeSteps + 1
    if result.isDone || episodeSteps ≥ maxEpisodeSteps then
      state := env.initialState
      episodeSteps := 0
    else
      state := result.state
    if buffer.items.size ≥ config.learningStarts && (step + 1) % config.trainFrequency == 0 then
      let (next, batch) := buffer.sampleRandom replaySeed counter config.batchSize
      counter := next
      agent.update batch
    if evaluationEvery > 0 && (step + 1) % evaluationEvery == 0 then
      let average ← evaluationReturn agent env maxEvaluationSteps
      onEvaluation (step + 1) average
      curve := curve.push (step + 1) #[average]
  return curve

end DQN
end RL
end TorchLean

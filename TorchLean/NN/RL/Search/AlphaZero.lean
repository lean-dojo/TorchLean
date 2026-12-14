/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.PolicyGradient
public import TorchLean.NN.RL.Replay
public import TorchLean.NN.RL.Search
public import TorchLean.NN.Builder
public import TorchLean.NN.Module
public import TorchLean.NN.Random
public import TorchLean.NN.Training

/-!
# AlphaZero

The self-play learning of Silver et al. (2018) on the search of `RL.Search`. A policy-value
network maps the observation of a position to logits `p` over the moves and a value `v` of the
player to move. Its pair is two `nn.mlp`s at the settings `Config.network`, which share no
parameters. Each move of a self-play game:

1. runs `Search.run` with the PUCT rule and Dirichlet root noise (`Config.search`), the network's
   softmax priors and value evaluating the leaves (`Agent.evaluate`);
2. records the observation and the visit distribution `π = Search.visitPolicy`;
3. plays a move drawn from `π` for the first `temperatureMoves` moves, at temperature one, and
   the most visited move after them.

At the end of the game every position gets the outcome `z` from the player to move there,
`Search.returns` of the rewards, the backup of the tree. The positions go into a replay buffer
`RL.Replay.Buffer`, and the network takes optimizer steps on uniformly sampled batches of the loss
of Silver et al., `(z - v)² - π · log softmax(p)`, without the weight decay they add
(`objectiveDef`). The gradients come from the autograd tape of `nn.ObjectiveModule`, on the CPU or
on CUDA, and the steps from `optim`. The leaves are evaluated by the device predictors of the two
networks (`nn.Sequential.predictor`) over the live parameters, so on CUDA a leaf uploads its
observation and reads back its priors and value, and no parameter leaves the device; the search
itself (`Search.run`) runs in `IO` around them.

References:
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play" (2018), Science 362(6419):1140-1144, and its supplementary Methods:
  https://doi.org/10.1126/science.aar6404
- Silver et al., "Mastering the game of Go without human knowledge" (2017), Nature 550:354-359,
  Methods, "Self-play", "Optimization" and eq. (1): https://doi.org/10.1038/nature24270
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace Search
namespace AlphaZero

/-- The settings of AlphaZero. -/
structure Config where
  /-- The search of every move: PUCT with Dirichlet noise at the root by default. -/
  search : Search.Config := { simulations := 50, rule := .puct 1.5, rootNoise := some (0.3, 0.25) }
  /-- The `nn.mlp` settings of the policy and value MLPs: one `tanh` hidden layer of `32` units by
  default. -/
  network : nn.MLP.Config := { hiddenWidths := [32], activation := .tanh }
  /-- The number of positions per update. -/
  batchSize : Nat := 32
  /-- The capacity of the replay buffer of positions. -/
  bufferCapacity : Nat := 10000
  /-- The number of self-play games per iteration. -/
  gamesPerIteration : Nat := 10
  /-- The number of updates per iteration. -/
  updatesPerIteration : Nat := 20
  /-- The number of opening moves drawn from the visit distribution; the most visited move is
  played after them. -/
  temperatureMoves : Nat := 2
  /-- The largest number of moves of a self-play game. -/
  maxMoves : Nat := 100
  /-- The optimizer of the network. -/
  optimizer : optim.Config := optim.adam { lr := 1e-3 }

/-- A self-play position: the observation, the visit distribution of its search and the outcome
from the player to move. -/
structure Position (observationWidth n : Nat) where
  /-- The observation of the position. -/
  observation : Tensor Float [observationWidth]
  /-- The visit distribution of the search, the policy target. -/
  policy : Tensor Float [n]
  /-- The outcome of the game from the player to move, the value target. -/
  outcome : Float

/-- The loss of Silver et al. on a batch: the state is the policy MLP followed by the value MLP,
the inputs the observations, the visit distributions and the outcomes, and the loss
`mean (z - v)² + mean (-π · log softmax p)`. -/
def objectiveDef {batch observationWidth n : Nat}
    (policy : nn.Sequential [batch, observationWidth] [batch, n])
    (value : nn.Sequential [batch, observationWidth] [batch, 1]) :
    ObjectiveDef Unit (nn.Sequential.stateShapes policy ++ nn.Sequential.stateShapes value)
      [[batch, observationWidth], [batch, n], [batch, 1]] :=
  { init := (nn.Sequential.init policy).append (nn.Sequential.init value)
    roles := (nn.Sequential.roles policy).append (nn.Sequential.roles value)
    validate := do
      nn.Sequential.validate policy
      nn.Sequential.validate value
    loss := fun {α} => by
      intro _ _; exact
        (fun {m} _ _ =>
          CurriedRef.curry (Ref := Ops.Ref (m := m) (α := α))
            (ss := (nn.Sequential.stateShapes policy ++ nn.Sequential.stateShapes value) ++
              [[batch, observationWidth], [batch, n], [batch, 1]])
            (β := m (Ops.Ref (m := m) (α := α) Shape.scalar)) (fun args => do
              let (params, inputs) :=
                Pack.split (F := Ops.Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes policy ++ nn.Sequential.stateShapes value)
                  (ss₂ := [[batch, observationWidth], [batch, n], [batch, 1]]) args
              let (policyParams, valueParams) :=
                Pack.split (F := Ops.Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes policy)
                  (ss₂ := nn.Sequential.stateShapes value) params
              let .cons observations (.cons policies (.cons outcomes .nil)) := inputs
              let logits ← nn.Sequential.forwardState (model := policy) (α := α) (m := m) .train
                policyParams observations
              let values ← nn.Sequential.forwardState (model := value) (α := α) (m := m) .train
                valueParams observations
              let valueLoss ← Loss.mse (m := m) (α := α) (s := [batch, 1]) values outcomes
              let policyLoss ← Loss.crossEntropy (m := m) (α := α) (s := [batch, n]) 1
                logits (.weights policies)
              Ops.apply (m := m) (α := α) (.add (s := Shape.scalar))
                (valueLoss, policyLoss, ()))) }

/-- An AlphaZero agent. The network shapes stay inside its functions. -/
structure Agent (observationWidth n : Nat) where
  /-- The current network on one observation: the softmax priors and the value, evaluated where
  the parameters are (on the device on CUDA) at their current values. -/
  evaluate : Tensor Float [observationWidth] → IO (Tensor Float [n] × Float)
  /-- One optimizer step on a batch of `batchSize` positions. -/
  update : Array (Position observationWidth n) → IO Unit
  /-- The loss of `objectiveDef` on a batch of `batchSize` positions. -/
  loss : Array (Position observationWidth n) → IO Float

namespace Agent

/-- Build the policy and value MLPs for `config` from the global seed stream and bind their
updates. `samePolicyState` and `sameValueState` say that the MLPs built for one observation have
the state shapes of those built for a batch. -/
def create (observationWidth n : Nat) (config : Config) (runtime : Session.Config)
    (samePolicyState : ∀ seed,
      nn.Sequential.stateShapes
          (nn.build seed (nn.mlp observationWidth n config.network [config.batchSize])) =
        nn.Sequential.stateShapes (nn.build seed (nn.mlp observationWidth n config.network [1])) :=
      by intro _; rfl)
    (sameValueState : ∀ seed,
      nn.Sequential.stateShapes
          (nn.build seed (nn.mlp observationWidth 1 config.network [config.batchSize])) =
        nn.Sequential.stateShapes (nn.build seed (nn.mlp observationWidth 1 config.network [1])) :=
      by intro _; rfl) :
    IO (Agent observationWidth n) := do
  if config.batchSize = 0 then
    throw <| IO.userError "AlphaZero: batchSize must be positive"
  let batch := config.batchSize
  let policySeed ← Random.nextSeedGlobal
  let valueSeed ← Random.nextSeedGlobal
  let policy := nn.build policySeed (nn.mlp observationWidth n config.network [batch])
  let value := nn.build valueSeed (nn.mlp observationWidth 1 config.network [batch])
  let singlePolicy := nn.build policySeed (nn.mlp observationWidth n config.network [1])
  let singleValue := nn.build valueSeed (nn.mlp observationWidth 1 config.network [1])
  let module ← nn.ObjectiveModule.instantiate (α := Float) (objectiveDef policy value) runtime
  let step ← nn.ObjectiveModule.packStep module config.optimizer
  let inputs := fun (positions : Array (Position observationWidth n)) => do
    if h : positions.size = batch then
      let row : Fin batch → Position observationWidth n :=
        fun b => positions[b.val]'(by have := b.isLt; omega)
      let observations : Tensor Float [batch, observationWidth] :=
        Tensor.stackLeading fun b => (row b).observation
      let policies : Tensor Float [batch, n] := Tensor.stackLeading fun b => (row b).policy
      let outcomes : Tensor Float [batch, 1] :=
        Tensor.stackLeading fun b => Tensor.ofFn fun _ => (row b).outcome
      let pack : TensorPack Float [[batch, observationWidth], [batch, n], [batch, 1]] :=
        .cons observations (.cons policies (.cons outcomes .nil))
      pure pack
    else
      throw <| IO.userError s!"AlphaZero: a batch of {positions.size} positions, expected {batch}"
  let (policyParams, valueParams) := (ScalarTrainer.state module).split
  let policyValues ← nn.Sequential.predictor singlePolicy runtime
    (policyParams.cast (samePolicyState policySeed))
  let valueValues ← nn.Sequential.predictor singleValue runtime
    (valueParams.cast (sameValueState valueSeed))
  let evaluate := fun (observation : Tensor Float [observationWidth]) => do
    let x := observation.reshape [1, observationWidth] (by simp)
    let logits ← policyValues x
    let values ← valueValues x
    pure (PolicyGradient.probabilities (logits.reshape [n] (by simp)),
      (values.reshape Shape.scalar (by simp)).item)
  pure
    { evaluate
      update := fun positions => do step (← inputs positions) .nil
      loss := fun positions => do
        pure (← module.loss (← inputs positions) .nil).item }

end Agent

/-- The search evaluator of a network: its priors and value at the observation of a state, in the
monad of the network's evaluation. -/
def evaluator {m : Type → Type} {State : Type} {observationWidth n : Nat}
    (game : Game State (Tensor Float [observationWidth]) n)
    (network : Tensor Float [observationWidth] → m (Tensor Float [n] × Float)) :
    Evaluator State n m :=
  fun state _ => network (game.env.observe state)

/-- One self-play game of `network` from `game.env.initialState` with seed `seed`: the positions
with their visit distributions and outcomes. Move `k` searches with seed `Random.streamOf seed k`
and draws from the visit distribution at `Random.keyOf (Random.streamOf seed k) 0` for the first
`temperatureMoves` moves. A search that visits no move, as with no simulations, gives the uniform
distribution over the legal moves. A draw of an illegal move, which `PolicyGradient.sample` returns
when rounding leaves the cumulative weights below its uniform draw, is replaced by the most visited
legal move. The game ends at a position with no legal move, at a step that terminates or truncates,
or after `config.maxMoves` moves. The outcomes are `returns` from the network's value of the last
position, as the search backs up the evaluation of a leaf it did not reach by termination, and from
`0` after a step that terminates. -/
def selfPlay {m : Type → Type} [Monad m] {State : Type} {observationWidth n : Nat} [NeZero n]
    (game : Game State (Tensor Float [observationWidth]) n) (config : Config)
    (network : Tensor Float [observationWidth] → m (Tensor Float [n] × Float)) (seed : Nat) :
    m (Array (Position observationWidth n)) := do
  let mut state := game.env.initialState
  let mut visited : Array (Tensor Float [observationWidth] × Tensor Float [n]) := #[]
  let mut steps : Array (Float × Bool) := #[]
  for move in [0:config.maxMoves] do
    let legal := game.legal state
    if (legalActions legal).isEmpty then
      break
    let moveSeed := Random.streamOf seed move
    let result ← Search.run game config.search (evaluator game network) state moveSeed
    let policy : Tensor Float [n] :=
      if ((List.finRange n).map result.visits.getScalar).sum = 0 then
        legalPrior legal (Tensor.ofFn fun _ => 0)
      else visitPolicy result.visits
    let action :=
      if move < config.temperatureMoves then
        let drawn := (PolicyGradient.sample moveSeed 0 policy).2
        if legal drawn then some drawn else result.bestAction legal
      else result.bestAction legal
    let some action := action | break
    visited := visited.push (game.env.observe state, policy)
    let next := game.env.step state action
    steps := steps.push (next.reward, next.terminated)
    state := next.state
    if next.isDone then
      break
  let bootstrap ← if (steps.back?.map (·.2)).getD false then pure 0 else do
    let (_, value) ← network (game.env.observe state)
    pure value
  let outcomes := (returns game.zeroSum game.gamma steps.toList bootstrap).toArray
  return (visited.zip outcomes).map fun ((observation, policy), outcome) =>
    { observation, policy, outcome }

/-- Run `iterations` iterations of `agent` on `game` under `config`, from the global seed stream:
each plays `gamesPerIteration` self-play games with the current network into a replay buffer of
`bufferCapacity` positions and then, once the buffer holds `batchSize` positions, takes
`updatesPerIteration` updates on uniformly sampled batches. The history's one series, `loss`,
holds the mean loss of the updates of every iteration, before each step. An iteration without
updates, before the buffer holds a batch or at `updatesPerIteration = 0`, has no mean loss and adds
no point. -/
def train {State : Type} {observationWidth n : Nat} [NeZero n] (agent : Agent observationWidth n)
    (game : Game State (Tensor Float [observationWidth]) n) (config : Config) (iterations : Nat)
    (onIteration : Nat → Float → IO Unit := fun _ _ => pure ()) : IO Trainer.MetricHistory := do
  let seed ← Random.nextSeedGlobal
  let gameSeed := Random.streamOf seed 0
  let replaySeed := Random.streamOf seed 1
  let mut buffer : Replay.Buffer (Position observationWidth n) := .empty config.bufferCapacity
  let mut curve := Trainer.MetricHistory.single "loss"
  let mut counter := 0
  for iteration in [0:iterations] do
    for g in [0:config.gamesPerIteration] do
      let positions ← selfPlay game config agent.evaluate
        (Random.streamOf gameSeed (iteration * config.gamesPerIteration + g))
      buffer := positions.foldl Replay.Buffer.push buffer
    if buffer.items.size < config.batchSize || config.updatesPerIteration = 0 then
      continue
    let mut total : Float := 0
    for _ in [0:config.updatesPerIteration] do
      let (next, batch) := buffer.sampleRandom replaySeed counter config.batchSize
      counter := next
      total := total + (← agent.loss batch)
      agent.update batch
    let average := total / config.updatesPerIteration.toFloat
    onIteration (iteration + 1) average
    curve := curve.push (iteration + 1) #[average]
  return curve

end AlphaZero
end Search
end RL
end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.Nat.Dist
public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.PPO.Build
public import TorchLeanExamples.Models.Training
public import TorchLeanExamples.Models.RL.GridWorld.Artifacts
public import TorchLeanExamples.Models.RL.GridWorld.Properties
public import TorchLean.NN.Data.Source

/-!
# PPO on Lean-native GridWorld (Executable Example + Formal Model)

The example complements `torchlean ppo_cartpole`:

- `torchlean ppo_cartpole` uses an external Python Gymnasium environment and checks every step
  against a Lean-side trust-boundary contract (`TorchLean.RL.Boundary.Contract`).
- `torchlean ppo_gridworld` runs the same PPO update in Lean on a **Lean-native** GridWorld.

Every transition of the Lean environment also goes through the boundary checker, so downstream
training code consumes `RL.ObservedTransition` values in one format, whether they come from a
Lean-native environment or from an external sampler.

## Formal hooks

1. `gridWorld ℝ` has an induced discounted MDP (`TorchLean.RL.MDP`) and a proof that it is
   valid (`realGridWorld_valid`: $0\le\gamma<1$, measurable reward and successor), so the Bellman
   theorems of `TorchLean.NN.RL.MDP.Bellman` apply to it. That model keeps the sparse rewards of the
   specification, while the training environment below runs the same grid under shaped rewards.
2. Every transition of the checked session is a `TorchLean.RL.Boundary.CheckedTransition` of
   `contract`, whose `holds` is the Prop-level contract (`TorchLean.RL.Boundary.ContractHolds`) for
   it; transitions of external environments carry the same proof.

## CLI flags

- `--device cuda`: run the Torch backend on CUDA (requires building with `-Kcuda=true`).
- `--updates <n>`: number of PPO updates to run (default 2000).
- `--eval-every <n>`: evaluate the greedy policy every `n` updates (default 50).
- `--eval-episodes <n>`: number of evaluation episodes per checkpoint (default 20).
- `--eval-max-steps <n>`: maximum steps per evaluation episode (default 128).
- `--log <path>`, `--policy <path>`, `--path <path>`: override artifact output paths.

Run (from the repo root):

```bash
scripts/lake.sh -Kcuda=true build
scripts/lake.sh -Kcuda=true exe torchlean ppo_gridworld --device cuda \
    --updates 1 --eval-every 1 \
  --eval-episodes 1 --eval-max-steps 8
```

Artifacts:
- The executable writes widget-friendly JSON snapshots to `data/rl/` by default:
  `ppo_gridworld_trainlog.json`, `ppo_gridworld_policy.json`, `ppo_gridworld_path.json`
  (override with `--log`, `--policy`, `--path`).
- The runtime cost is set by `--updates`, `--eval-every`, `--eval-episodes` and `--eval-max-steps`.
- `TorchLeanExamples/Models/RL/PPOGridWorld/View.lean` displays the snapshots in the editor.

## Guarantees and limitations

- The environment dynamics are Lean code, so properties such as determinism, the Markov property
  in the grid state and bounded rewards can be proved in Lean.
- The PPO/GAE update is implemented as Lean definitions and a TorchLean autograd program, so it is
  a natural target for formal proofs about the update equation.
- As in most practical PPO code, the example guarantees neither convergence nor optimality. Its
  settings favor inspectability and type safety over leaderboard performance.

References (primary):
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017):
  https://arxiv.org/abs/1707.06347
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
  (2015): https://arxiv.org/abs/1506.02438
- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement
  learning" (REINFORCE, 1992): https://doi.org/10.1007/BF00992696
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., GridWorld examples):
  http://incompleteideas.net/book/the-book-2nd.html
- Puterman, *Markov Decision Processes* (finite discounted MDPs):
  https://doi.org/10.1002/9780470316887
-/

@[expose] public section

open TorchLean.RL TorchLean.Tensor

namespace TorchLeanExamples.Models.RL.PPOGridWorld
open TorchLean

/-- Name of this executable target (used in CLI error messages and banners). -/
def exeName : String := "ppo_gridworld"

/-!
## Configuration
-/

/-- Grid width (number of columns). -/
def width : Nat := 4

/-- Grid height (number of rows). -/
def height : Nat := 4

/-- Total number of discrete states (`width * height`). -/
def stateCount : Nat := height * width

/-- Number of discrete actions (up/down/left/right). -/
def actionCount : Nat := 4

/-- Width of the hidden layer in the actor and critic MLPs. -/
def hiddenWidth : Nat := 32

/-- PPO rollout horizon (also the training batch size for this example). -/
def horizon : Nat := 64

/-- Discount factor used in returns / GAE. -/
def discountFactor : Float := 0.99

/-- GAE(λ) parameter controlling the bias/variance tradeoff of advantage estimates. -/
def gaeLambda : Float := 0.95

/-- Adam learning rate used for the GridWorld actor-critic update. -/
def lr : Float := 3e-3

/-- Number of PPO optimization epochs per collected rollout batch. -/
def updateEpochs : Nat := 8

/--
Default number of PPO updates (`--updates`). The GridWorld run has no early-stop criterion, so it
performs all of them.
-/
def maxUpdates : Nat := 2000

/-- Default number of PPO updates between greedy-policy evaluations (`--eval-every`). -/
def defaultEvaluationEvery : Nat := 50

/-- Default number of evaluation episodes per checkpoint (`--eval-episodes`). -/
def defaultEvaluationEpisodes : Nat := 20

/-- `actionCount` is positive. -/
instance : NeZero actionCount := ⟨by decide⟩

/-- Shape of one GridWorld observation, a one-hot vector of length `stateCount`. -/
def observationShape : Shape := [stateCount]

/-!
## Formal GridWorld model (spec/proof layer)

We define the GridWorld over any scalar and record the proof that the MDP view of its real
instance is valid.

The sparse rewards of the specification pay `-1` for each step that does not reach the goal and
`0` on arrival, while the executable trains on `shapedRewards` below, progress rewards and a goal
reward of `1`. The theorem concerns the sparse rewards alone and establishes no equivalence with
the shaped-reward training environment.
-/

/-- Start position (top-left cell). -/
def startPos : GridWorld.State width height :=
  (⟨0, by decide⟩, ⟨0, by decide⟩)

/-- Goal position (bottom-right cell). -/
def goalPos : GridWorld.State width height :=
  (⟨height - 1, by decide⟩, ⟨width - 1, by decide⟩)

/-- The GridWorld from `startPos` to `goalPos` with discount `99/100` in the scalar `α`: `ℝ` for
the proof layer, `Float` for the training environment. -/
def gridWorld (α : Type) [RatCast α] : GridWorld α width height :=
  { start := startPos
    goal := goalPos
    discount := ((99 / 100 : ℚ) : α) }

/-- The induced discounted MDP of `gridWorld ℝ` under the sparse rewards is valid
($0\le\gamma<1$). -/
theorem realGridWorld_valid :
    RL.MDP.Valid (GridWorld.toMDP (width := width) (height := height) (gridWorld ℝ)) :=
  GridWorld.toMDP_valid (gridWorld ℝ) (by norm_num [gridWorld]) (by norm_num [gridWorld])

/-!
## Lean-native runtime environment

The Gym-style environment (`RL.Env`) is the MDP view of `gridWorld Float` under `shapedRewards`,
on the flattened finite state space `Fin stateCount`, with **one-hot** observations.

As in the Gymnasium-backed example, the policy maps one observation vector, here of length
`stateCount`, to logits over a finite action set.
-/

/-- Encode a discrete state as a one-hot observation. -/
def observationOfState (s : Fin stateCount) : Tensor Float observationShape :=
  Tensor.oneHot (α := Float) stateCount (.scalar s)

/-- Manhattan distance to the goal. -/
def goalDistance (pos : GridWorld.State width height) : Float :=
  let (x, y) := pos
  let (goalX, goalY) := goalPos
  Float.ofNat (Nat.dist x.val goalX.val) + Float.ofNat (Nat.dist y.val goalY.val)

/--
Dense progress rewards: a move onto the goal earns `1`, and any other move earns the decrease in
Manhattan distance to the goal minus `0.05`. The goal stays absorbing with reward `0`. These shaped
rewards differ from the sparse rewards of `realGridWorld_valid`, and the file proves no policy
equivalence between the two environments.
-/
def shapedRewards : GridWorld.Rewards Float width height :=
  { toGoal := 1
    move := fun pos next => goalDistance pos - goalDistance next - 0.05 }

/-- Lean-native environment packaged as a `RL.Env` for reuse with the generic RL runtime: the MDP
view of `gridWorld Float` under `shapedRewards`, observed through `observationOfState`. -/
def env :
    RL.Env
      (Fin stateCount) (Fin actionCount) (Tensor Float observationShape) Float :=
  { ((gridWorld Float).toMDP shapedRewards).toEnv with observe := observationOfState }

/-!
## Trust boundary contract

Although the environment is Lean-native, its transitions go through a contract check. That
exercises the checked-preconditions workflow and gives the session the interface of the external
Gymnasium collector. The contract requires finite observations in $[0,1]$ and finite rewards in
$[-1.05,1]$, a range that covers every shaped reward, and it allows both done flags at once.
-/

/-- The check on every transition: finite observations in `[0, 1]` and finite rewards in
`[-1.05, 1]`, with both done flags allowed at once. -/
def contract : Boundary.Contract observationShape actionCount :=
  { checkObservationFinite := true
    checkRewardFinite := true
    observationRange? := some (0, 1)
    rewardRange? := some (-1.05, 1)
    requireExclusiveDoneFlags := false }

/-!
## Model (Actor + Critic)
-/

/-- Actor and critic sizes: one-hot observations of width `stateCount`, hidden layers of width
`hiddenWidth` and `actionCount` actor logits. -/
abbrev modelConfig : nn.PPO.Config :=
  { observationWidth := stateCount
    hiddenWidth := hiddenWidth
    actionCount := actionCount }

/-- The PPO runtime of `modelConfig`'s actor and critic on rollouts of `horizon` steps. -/
abbrev Agent : Type :=
  PPO.ActorCritic Float (modelConfig.actorStateShapes ++ modelConfig.criticStateShapes)
    (PPO.stateBatchShape horizon observationShape) horizon actionCount

/-- Action logits and values of one observation under a stored state of an `Agent`, for the
policy tables of the untrained and the trained state. -/
abbrev Views : Type :=
  PPO.ActorCritic.Views Float (modelConfig.actorStateShapes ++ modelConfig.criticStateShapes)
    observationShape actionCount

/-- Lower the single-observation actor and critic of `modelConfig`. -/
def lowerViews : IO Views :=
  PPO.ActorCritic.views (nn.PPO.actor modelConfig ·) (nn.PPO.critic modelConfig ·)

/-!
## Rollout collection (Lean-native environment)
-/

/-- Collect a fixed-horizon PPO rollout from the Lean-native environment using a checked session.

The session wraps `env` and `contract` as a `RL.CheckedSession`, and `PPO.collect`
drives it with the actor and critic predictors at observation shape. With `resetOnDone`
set, an episode that ends restarts from the start state. The result pairs the rollout with the
advanced random counter.
-/
def collectRollout
    (predictLogits : Tensor Float observationShape → IO (Tensor Float [actionCount]))
    (predictValue : Tensor Float observationShape → IO Float)
    (rngSeed rngCounter : Nat)
    (resetOnDone : Bool := true) :
    IO (PPO.Rollout Float observationShape actionCount horizon × Nat) := do
  let sess : CheckedSession observationShape actionCount :=
    CheckedSession.ofEnv
      (State := Fin stateCount) (observationShape := observationShape) (nActions := actionCount)
      env contract (resetOnDone := resetOnDone)
  PPO.collect
    (α := Float) (observationShape := observationShape) (nActions := actionCount)
    (horizon := horizon)
    sess (castObservation := id) (castReward := id)
      (predictLogits := predictLogits) (predictValue := predictValue)
    (rngSeed := rngSeed) (rngCounter := rngCounter)

/-!
## Main Training Loop
-/

/-- A checked session on `env` that does not reset when the episode ends. The seed is unused
because the dynamics are deterministic. -/
def evaluationSession (_seed : Nat) : CheckedSession observationShape actionCount :=
  CheckedSession.ofEnv
    (State := Fin stateCount) (observationShape := observationShape) (nActions := actionCount)
    env contract (resetOnDone := false)

/-- The mean return over `episodes` episodes of the greedy policy of an agent's current state,
evaluated by its device predictors. -/
def greedyReturn (predictors : PPO.ActorCritic.Predictors Float observationShape actionCount)
    (seed episodes : Nat) (maxSteps : Nat) : IO Float :=
  Eval.meanReward (observationShape := observationShape) (nActions := actionCount)
    evaluationSession predictors.policy (baseSeed := seed) (episodes := episodes)
    (maxSteps := maxSteps)

/-- The options of the actor-critic runtime: the defaults are PPO's here, and `A2CGridWorld`
sets the A2C ones. -/
structure Variant where
  /-- The loss weights and the clip (`none` for the unclipped surrogate). -/
  lossConfig : PPO.Autograd.LossConfig := {}
  /-- The optimizer. -/
  optimizer : optim.Config := optim.adam { lr := lr }
  /-- The passes over each rollout. -/
  epochs : Nat := updateEpochs
  /-- The GAE `λ`. -/
  lam : Float := gaeLambda
  /-- Whether the advantages of a batch are normalized. -/
  normalizeAdvantages : Bool := true
  /-- The color of the return series in the training log. -/
  color : String := "#4e79a7"

/-- Build the runtime of `variant`'s loss from the global seed stream on `runtime`. -/
def Variant.agent (variant : Variant) (runtime : Session.Config) : IO Agent :=
  PPO.ActorCritic.build (nn.PPO.actor modelConfig ·) (nn.PPO.critic modelConfig ·) horizon runtime
    variant.lossConfig

/-- Run `updates` updates of `variant` on `agent` with `variant.optimizer`, bound to `agent` here,
evaluating the greedy policy over `episodes` episodes of at most `maxSteps` steps before training
and every `evaluationEvery` updates. The curve starts with the point of update `0`. With `verbose`
each evaluation is printed. -/
def train (agent : Agent) (variant : Variant)
    (seed updates evaluationEvery : Nat) (episodes : Nat := 1) (maxSteps : Nat := 64)
    (verbose : Bool := true) : IO Trainer.MetricHistory := do
  let predictors ← PPO.ActorCritic.predictors (nn.PPO.actor modelConfig ·)
    (nn.PPO.critic modelConfig ·) agent
  let updateBatch ← agent.bind variant.optimizer
  let initial ← greedyReturn predictors seed episodes maxSteps
  if verbose then
    IO.println s!"  eval(step=0) avg_return={initial}"
  PPO.train discountFactor variant.lam
    { updates, epochs := variant.epochs, evaluationEvery, seed,
      normalizeAdvantages := variant.normalizeAdvantages }
    (fun _update rngSeed rngCounter =>
      collectRollout predictors.policy predictors.value (rngSeed := rngSeed)
        (rngCounter := rngCounter))
    updateBatch
    (fun completed => do
      let average ← greedyReturn predictors seed episodes maxSteps
      if verbose then
        IO.println s!"  update={completed} avg_return={average}"
      pure (average, false))
    ((Trainer.MetricHistory.single "avg_return" variant.color).push 0 #[initial])

/-- Entry point for `scripts/lake.sh exe torchlean ppo_gridworld`.

The command:
- runs PPO updates against the Lean-native GridWorld environment,
- evaluates the greedy policy before training and every `--eval-every` updates, logging the mean
  return,
- writes widget-friendly JSON artifacts: the training curve, and greedy-policy and greedy-path
  snapshots from before and after training.
-/
def main (args : List String) : IO UInt32 := do
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner
        exeName
        s!"PPO on Lean-native GridWorld ({width}x{height}, horizon={horizon})"
        (details := some <| "  env: pure Lean dynamics + boundary contract check " ++
          "+ formal MDP validity proof available")
      usage? := some <| CLI.Options.usage exeName #[
        "",
        "Artifacts:",
        "  --policy PATH      greedy-policy JSON output",
        "  --path PATH        greedy-path JSON output"
      ]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let (policyPath, rest) ← CLI.orThrow exeName <|
        CLI.takePathFlag rest "policy"
          (default := Training.artifactPath "ppo_gridworld" "policy" "rl")
      let (episodePath, rest) ← CLI.orThrow exeName <|
        CLI.takePathFlag rest "path" (default := Training.artifactPath "ppo_gridworld" "path" "rl")
      let (ppo, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse
          exeName rest (Training.artifactPath "ppo_gridworld" (dir := "rl"))
          (defaultUpdates := maxUpdates)
          (defaultEvaluationEvery := defaultEvaluationEvery)
          (defaultEvaluationEpisodes := defaultEvaluationEpisodes)
          (defaultMaximumEvaluationSteps := 128)
      CLI.orThrow exeName <| CLI.checkNoArgs rest

      let agent ← ({} : Variant).agent runtime
      let views ← lowerViews

      -- Snapshot the untrained policy.
      let psAll0 ← agent.state
      let policyLogits0 : Tensor Float observationShape → Tensor Float [actionCount] :=
        views.policy psAll0

      let policyBefore : Tensor Nat [stateCount] :=
        Tensor.ofFn (fun (s : Fin stateCount) =>
          let obs := observationOfState s
          let logits := policyLogits0 obs
          (Eval.greedy
            (α := Float) (nActions := actionCount) logits).val)
      let pathBeforeStates ←
        Eval.path (observationShape := observationShape) (nActions := actionCount)
          (evaluationSession runtime.seed) (fun obs => pure (policyLogits0 obs))
          (maxSteps := ppo.maximumEvaluationSteps)
      let pathBefore : Array (Nat × Nat) :=
        pathBeforeStates.map (fun s =>
          let (x, y) :=
            GridWorld.decode (width := width) (height := height) s
          (x.val, y.val))

      -- Training curve: greedy-policy return before training, then at each evaluation checkpoint.
      let curve ← train agent {} runtime.seed ppo.updates ppo.evaluationEvery
        ppo.evaluationEpisodes ppo.maximumEvaluationSteps

      -- Snapshot the final greedy policy and a single episode path.
      let psAllF ← agent.state
      let policyLogitsF : Tensor Float observationShape → Tensor Float [actionCount] :=
        views.policy psAllF
      let policyAfter : Tensor Nat [stateCount] :=
        Tensor.ofFn (fun (s : Fin stateCount) =>
          let obs := observationOfState s
          let logits := policyLogitsF obs
          (Eval.greedy
            (α := Float) (nActions := actionCount) logits).val)
      let pathAfterStates ←
        Eval.path (observationShape := observationShape) (nActions := actionCount)
          (evaluationSession runtime.seed) (fun obs => pure (policyLogitsF obs))
          (maxSteps := ppo.maximumEvaluationSteps)
      let pathAfter : Array (Nat × Nat) :=
        pathAfterStates.map (fun s =>
          let (x, y) :=
            GridWorld.decode (width := width) (height := height) s
          (x.val, y.val))

      curve.writeLog
        ppo.logDestination
        s!"PPO GridWorld {width}x{height} (TorchLean)"
        #[
          s!"width={width}",
          s!"height={height}",
          s!"horizon={horizon}",
          s!"gamma={discountFactor}",
          s!"lambda={gaeLambda}",
          s!"lr={lr}",
          s!"updates={ppo.updates}",
          s!"eval_every={ppo.evaluationEvery}",
          s!"eval_episodes={ppo.evaluationEpisodes}",
          s!"eval_max_steps={ppo.maximumEvaluationSteps}",
          Training.deviceNote runtime
        ]

      let polDiff : GridWorld.Artifacts.Diff Nat :=
        { width := width, height := height, before := policyBefore.to (Array Nat),
          after := policyAfter.to (Array Nat)
          notes := #["greedy policy (argmax over logits)"] }
      GridWorld.Artifacts.Diff.writeJson .policy policyPath polDiff
      IO.println s!"{exeName}: wrote policy snapshot to {policyPath}"

      let pathDiff : GridWorld.Artifacts.Diff (Nat × Nat) :=
        { width := width, height := height, before := pathBefore, after := pathAfter
          notes := #["greedy episode path (states decoded to (row,col))"] }
      GridWorld.Artifacts.Diff.writeJson .path episodePath pathDiff
      IO.println s!"{exeName}: wrote path snapshot to {episodePath}"

      IO.println s!"{exeName}: done"
    )

end TorchLeanExamples.Models.RL.PPOGridWorld

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.PPO.Build
public import TorchLeanExamples.Models.Training
public import TorchLeanExamples.Models.RL.CartPole

/-!
# PPO on CartPole (Executable Example)

A small but complete PPO run:

- **Environment**: external Python Gymnasium, started as a subprocess, or with `--lean-env` the
  Lean CartPole of `TorchLeanExamples.Models.RL.CartPole`, which has Gymnasium's dynamics.
- **Trust boundary**: every step is checked against a Lean-side contract
  (`CartPole.contract`) before it becomes training data.
- **Algorithm**: PPO with GAE. The update math is Lean definitions, and the PPO loss is a TorchLean
  autograd program.

More concretely:

- The policy is a categorical distribution over discrete actions parameterized by logits:
  $\pi_\theta(a\mid s)=\operatorname{softmax}(\mathrm{logits}_\theta(s))$.
- Advantages come from Generalized Advantage Estimation (GAE(λ)).
- PPO uses the clipped surrogate objective (plus a value-loss and optional entropy bonus, depending
  on the runtime configuration).

## CLI flags

- `--device cuda`: run the Torch backend on CUDA (requires building with `-Kcuda=true`).
- `--lean-env`: train and evaluate on the Lean CartPole instead of Gymnasium; no Python needed.
- `--seed <n>`: deterministic seed for TorchLean RNG streams. Environment resets do not depend on
  it: the rollout of update `u` (counted from `0`) resets with seed `u`, and evaluation episode `k`
  after `n` completed updates resets with seed `1000 + n + k`. Gymnasium sends the later resets
  of a rollout unseeded, while the Lean CartPole restarts them from the start of seed `u`.
- `--updates <n>`: limit the number of PPO rollout/update cycles (default 1000).
- `--eval-every <n>`, `--eval-episodes <n>`, `--eval-max-steps <n>`: evaluation cadence, episode
  count and episode length (defaults 50, 5 and 500).
- `--log <path>`: write the widget log JSON to a custom path.

Run (from the repo root):

```bash
python3 -m pip install --user 'gymnasium>=1.0'
scripts/lake.sh -Kcuda=true exe torchlean ppo_cartpole --device cuda \
    --updates 1 --eval-every 1 \
  --eval-episodes 1 --eval-max-steps 8
```

Artifacts:
- The executable writes a widget-friendly training curve JSON to
  `data/rl/ppo_cartpole_trainlog.json` (override with `--log <path>`).
- `#train_log_file_view` displays it, and this directory's README has artifact examples.

## Guarantees and limitations

- The PPO/GAE math and the autograd loss program are Lean definitions, so they are suitable targets
  for formal reasoning.
- When Gymnasium is external, TorchLean cannot prove the environment satisfies Markov/measurability
  assumptions. The boundary contract of this command checks that observations and rewards are
  finite. It leaves their ranges unrestricted and permits both done flags to be true.
- `TorchLeanTest.RL.CartPole` checks the Lean CartPole against Gymnasium step by step through the
  bridge, and checks that `train` on it raises the greedy return.
- The run favors readability, typed boundaries, and widget inspection over benchmark-specific PPO
  tuning.

References (primary):
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017):
  https://arxiv.org/abs/1707.06347
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
  (2015): https://arxiv.org/abs/1506.02438
- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement
  learning" (REINFORCE, 1992): https://doi.org/10.1007/BF00992696
- Brockman et al., "OpenAI Gym" (2016): https://arxiv.org/abs/1606.01540
- Gymnasium API reference (reset/step, `terminated` vs `truncated`): https://gymnasium.farama.org/
- CartPole environment docs: https://gymnasium.farama.org/environments/classic_control/cart_pole/
-/

@[expose] public section

open TorchLean.RL

namespace TorchLeanExamples.Models.RL.PPOCartPole
open TorchLean

/-- Name of this executable target (used in CLI error messages and banners). -/
def exeName : String := "ppo_cartpole"

/-!
## Configuration

Discrete-action CartPole keeps the native Lean executable easy to run and inspect.
-/

/--
Gymnasium environment id passed to the Python subprocess (see Gymnasium docs for supported ids).
-/
def envId : String := "CartPole-v1"

/-- Relative path to the Python Gymnasium bridge script (spawned as a subprocess). -/
def gymServerScript : String := "scripts/rl/gymnasium_server.py"

/-- Observation vector dimension for CartPole (`Gymnasium` reports 4 floats). -/
def observationWidth : Nat := 4

/-- Number of discrete actions for CartPole (left/right). -/
def actionCount : Nat := 2

/-- Width of the hidden layer in the actor and critic MLPs. -/
def hiddenWidth : Nat := 32

/--
PPO rollout horizon (also the training batch size for this run). Every update restarts the
environment, so training never sees an episode past step `horizon`, while evaluation episodes run
up to `--eval-max-steps` steps (default 500).
-/
def horizon : Nat := 64

/-- Discount factor used in returns / GAE. -/
def discountFactor : Float := 0.99

/-- GAE(λ) parameter controlling the bias/variance tradeoff of advantage estimates. -/
def gaeLambda : Float := 0.95

/-- Adam learning rate used for the CartPole actor-critic update. -/
def lr : Float := 3e-4

/-- Number of PPO optimization epochs per collected rollout batch. -/
def updateEpochs : Nat := 2

/--
Default cap on PPO updates (`--updates`). Training stops early once the solved criterion is met.
-/
def maxUpdates : Nat := 1000

/-- Default number of PPO updates between greedy-policy evaluations (`--eval-every`). -/
def defaultEvaluationEvery : Nat := 50

/-- Default number of evaluation episodes per checkpoint (`--eval-episodes`). -/
def defaultEvaluationEpisodes : Nat := 5

/--
Training stops once the average greedy evaluation return reaches this value, the CartPole-v1
solved threshold.
-/
def solvedAverageReturn : Float := 475.0

/-- `actionCount` is positive. -/
instance : NeZero actionCount := ⟨by decide⟩

/-- Shape of one CartPole observation, `[observationWidth]`. -/
def observation : Shape := [observationWidth]

/-!
## Model (Actor + Critic)

The actor and critic are MLPs from the public `TorchLean.nn` surface, whose layers preserve a shape
prefix: if `x` has shape `[..., inputWidth]`, `nn.linear inputWidth outputWidth` maps it to
`[..., outputWidth]`. The same builder therefore serves one observation and a whole rollout.
-/

/-- Actor and critic sizes: observations of width `observationWidth`, hidden layers of width
`hiddenWidth` and `actionCount` actor logits. -/
abbrev modelConfig : nn.PPO.Config :=
  { observationWidth := observationWidth
    hiddenWidth := hiddenWidth
    actionCount := actionCount }

/-- The PPO runtime of `modelConfig`'s actor and critic on rollouts of `horizon` steps. -/
abbrev Agent : Type :=
  PPO.ActorCritic Float (modelConfig.actorStateShapes ++ modelConfig.criticStateShapes)
    (PPO.stateBatchShape horizon observation) horizon actionCount

/-- Action logits and values of one observation under a state of an `Agent`. -/
abbrev Views : Type :=
  PPO.ActorCritic.Views Float (modelConfig.actorStateShapes ++ modelConfig.criticStateShapes)
    observation actionCount

/-- Build the runtime from the global seed stream on `runtime`. -/
def buildAgent (runtime : Session.Config) : IO Agent :=
  PPO.ActorCritic.build (nn.PPO.actor modelConfig ·) (nn.PPO.critic modelConfig ·) horizon runtime

/-- Lower the single-observation actor and critic of `modelConfig`. -/
def lowerViews : IO Views :=
  PPO.ActorCritic.views (nn.PPO.actor modelConfig ·) (nn.PPO.critic modelConfig ·)

/-!
## Training

`train` is the loop of both environments: `sessionAt seed resetOnDone` is a checked session that
starts from seed `seed`, on Gymnasium (`CheckedSession.ofGymnasium`, through the bridge
`scripts/rl/gymnasium_server.py`) or on the Lean CartPole (`CartPole.session`).
-/

/-- The mean greedy return of `agent`'s current state over `episodes` episodes of at most
`maxSteps` steps, episode `k` on `sessionAt (1000 + completed + k) false`. -/
def greedyReturn (agent : Agent) (views : Views)
    (sessionAt : Nat → Bool → CheckedSession observation actionCount)
    (completed episodes maxSteps : Nat) : IO Float := do
  let state ← agent.state
  Eval.meanReward (fun seed => sessionAt seed false) (views.policy state)
    (baseSeed := 1000 + completed) (episodes := episodes) (maxSteps := maxSteps)

/-- Run up to `updates` PPO updates of `agent` with `optimizer`, bound to `agent` here, the
rollout of update `u` on `sessionAt u true`, evaluating the greedy policy with `greedyReturn`
before training and every `evaluationEvery` updates. Training stops at the first evaluation that
reaches `target`, by default `solvedAverageReturn`. The curve starts with the point of update `0`.
With `verbose` each evaluation is printed. -/
def train (agent : Agent)
    (sessionAt : Nat → Bool → CheckedSession observation actionCount)
    (seed updates evaluationEvery episodes maxSteps : Nat)
    (optimizer : optim.Config := optim.adam { lr := lr })
    (target : Float := solvedAverageReturn) (verbose : Bool := true) :
    IO Trainer.MetricHistory := do
  let views ← lowerViews
  let updateBatch ← agent.bind optimizer
  let initial ← greedyReturn agent views sessionAt 0 episodes maxSteps
  if verbose then
    IO.println s!"  eval(step=0) avg_return={initial}"
  PPO.train discountFactor gaeLambda
    { updates, epochs := updateEpochs, evaluationEvery, seed }
    (fun update rngSeed rngCounter => do
      let state ← agent.state
      PPO.collect (horizon := horizon) (sessionAt update true)
        (castObservation := id) (castReward := id) (views.policy state) (views.value state)
        (rngSeed := rngSeed) (rngCounter := rngCounter))
    updateBatch
    (fun completed => do
      let average ← greedyReturn agent views sessionAt completed episodes maxSteps
      let solved := average ≥ target
      if verbose then
        IO.println s!"  update={completed} avg_return={average}"
        if solved then
          IO.println s!"{exeName}: solved (avg_return ≥ {target})"
      pure (average, solved))
    ((Trainer.MetricHistory.single "avg_return").push 0 #[initial])

/-!
## Main Training Loop
-/

/-- Entry point for `scripts/lake.sh exe torchlean ppo_cartpole`.

The command:
- launches a Python Gymnasium subprocess for `CartPole-v1`, or with `--lean-env` uses the Lean
  CartPole,
- collects checked rollouts under `CartPole.contract`,
- performs PPO updates on the selected Torch backend device,
- writes a widget-friendly training curve JSON (default: `data/rl/ppo_cartpole_trainlog.json`).
-/
def main (args : List String) : IO UInt32 := do
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner exeName s!"PPO on {envId} (horizon={horizon})"
      usage? := some <| CLI.Options.usage exeName #[
        "",
        "Environment:",
        "  --lean-env         train on the Lean CartPole instead of Gymnasium"
      ]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let (leanEnv, rest) ← CLI.orThrow exeName <| CLI.takeBoolFlag rest "lean-env"
      let (ppo, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse
          exeName rest (Training.artifactPath "ppo_cartpole" (dir := "rl"))
          (defaultUpdates := maxUpdates)
          (defaultEvaluationEvery := defaultEvaluationEvery)
          (defaultEvaluationEpisodes := defaultEvaluationEpisodes)
          (defaultMaximumEvaluationSteps := 500)
      CLI.orThrow exeName <| CLI.checkNoArgs rest
      let environment :=
        if leanEnv then "Lean CartPole (TorchLeanExamples.Models.RL.CartPole)"
        else "Python Gymnasium subprocess (JSON-lines bridge)"
      IO.println s!"  env: {environment} + Lean boundary contract"
      let agent ← buildAgent runtime
      let run (sessionAt : Nat → Bool → CheckedSession observation actionCount) : IO Unit := do
        let curve ← train agent sessionAt runtime.seed ppo.updates ppo.evaluationEvery
          ppo.evaluationEpisodes ppo.maximumEvaluationSteps
        curve.writeLog
          ppo.logDestination
          s!"PPO {envId} (TorchLean)"
          #[
            s!"env_id={envId}",
            s!"env={if leanEnv then "lean" else "gymnasium"}",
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
      if leanEnv then
        run CartPole.session
      else
        let gym ← Gymnasium.Client.spawn gymServerScript envId CartPole.contract
        try
          run fun seed resetOnDone =>
            CheckedSession.ofGymnasium gym (seed? := some seed) (resetOnDone := resetOnDone)
        finally
          gym.close
      IO.println s!"{exeName}: done"
    )

end TorchLeanExamples.Models.RL.PPOCartPole

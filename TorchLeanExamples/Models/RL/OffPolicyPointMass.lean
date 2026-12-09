/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.OffPolicy
public import TorchLeanExamples.Models.Training

/-!
# DDPG, TD3 and SAC on a Point Mass

DDPG, TD3 and SAC, the three settings of the one off-policy runtime `RL.OffPolicy`, on a point
mass on `[-1, 1]` that starts at `x = 1`. The observation is the position `x`, the action
`a ∈ [-1, 1]` moves it to `clip(x + a / 4, -1, 1)`, the reward is `-x'²` at the new position, and
an episode is truncated after `horizon = 10` steps. The best return is `-0.875`: four full steps
toward `0`, with rewards `-0.5625`, `-0.25`, `-0.0625` and `0`, and then staying at `0`. The
action `0` everywhere gives `-10`.

The actor and the twin critics are `nn.ContinuousControl` MLPs with two hidden layers of `32`.
The forward pass is their composition, the gradients come from the autograd tape of
`nn.ObjectiveModule`, and the steps from `optim.adam`. Each command first takes
`learningStarts = 100` steps with uniform random actions, then one update on a batch of `32`
replayed transitions per step. To train within a few thousand steps the example takes
`γ = 0.9`, `τ = 0.05` and the learning rate `1e-3` for all three, where Stable-Baselines3 takes
`γ = 0.99`, `τ = 0.005` and, for SAC, `3e-4`; the rest is `OffPolicy.Config.ddpg`, `.td3` and
`.sac`. The command prints the return of the noise-free policy from `x = 1` before training and
every `--eval-every` steps.

## CLI flags

- `--device cuda`: run the Torch backend on CUDA (requires building with `-Kcuda=true`).
- `--updates <n>`: number of environment steps, one update each after the first `100` (default
  2000).
- `--eval-every <n>`: evaluate the noise-free policy every `n` steps (default 200).
- `--eval-episodes <n>`: accepted for the shared RL flags; one episode is the evaluation, since
  the environment and the noise-free policy are deterministic.
- `--eval-max-steps <n>`: maximum steps per evaluation episode (default 10).
- `--log <path>`: override the training-log path.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean ddpg_point_mass
scripts/lake.sh exe torchlean td3_point_mass
scripts/lake.sh exe torchlean sac_point_mass
```

References:
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016:
  https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018: https://arxiv.org/abs/1802.09477
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905:
  https://arxiv.org/abs/1812.05905
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.OffPolicyPointMass
open TorchLean TorchLean.RL

/-- The three algorithms of `RL.OffPolicy`. -/
inductive Algorithm where
  /-- Deep deterministic policy gradient, Lillicrap et al. -/
  | ddpg
  /-- Twin delayed DDPG, Fujimoto et al. -/
  | td3
  /-- Soft actor-critic, Haarnoja et al. -/
  | sac
deriving Repr, DecidableEq, Inhabited

/-- The name of the command of an algorithm. -/
def Algorithm.exeName : Algorithm → String
  | .ddpg => "ddpg_point_mass"
  | .td3 => "td3_point_mass"
  | .sac => "sac_point_mass"

/-- The name of an algorithm in its paper. -/
def Algorithm.title : Algorithm → String
  | .ddpg => "DDPG"
  | .td3 => "TD3"
  | .sac => "SAC"

/-- The number of steps of an episode. -/
def horizon : Nat := 10

/-- The displacement of the action `1`. -/
def stepSize : Float := 0.25

/-- The position of the point mass and the steps taken in the episode. -/
structure State where
  /-- The position, in `[-1, 1]`. -/
  position : Float
  /-- The steps taken since the start of the episode. -/
  time : Nat
deriving Repr, Inhabited

/-- The point mass: from `x = 1`, the action `a` moves to `clip(x + a / 4, -1, 1)` with reward
`-x'²`, and the episode is truncated after `horizon` steps. -/
def env : OffPolicy.Environment State 1 1 where
  initialState := { position := 1, time := 0 }
  observe state := Tensor.ofFn fun _ => state.position
  step state action :=
    let position := max (-1) (min 1 (state.position + stepSize * action.getScalar 0))
    { state := { position, time := state.time + 1 }, reward := -(position * position),
      truncated := decide (horizon ≤ state.time + 1) }

/-- The actor and the critics: two hidden layers of `32`. -/
def modelConfig : nn.ContinuousControl.Config :=
  { observationWidth := 1, actionWidth := 1, hiddenWidths := [32, 32] }

/-- The settings of an algorithm in this example: its preset with a batch of `32`, `γ = 0.9`,
`τ = 0.05` and Adam at `1e-3`. -/
def config (algorithm : Algorithm) : OffPolicy.Config :=
  let preset := match algorithm with
    | .ddpg => OffPolicy.Config.ddpg
    | .td3 => OffPolicy.Config.td3
    | .sac => OffPolicy.Config.sac
  { preset with
    gamma := 0.9, tau := 0.05, batchSize := 32, bufferCapacity := 100000,
    actorOptimizer := optim.adam { lr := 1e-3 }, criticOptimizer := optim.adam { lr := 1e-3 } }

/-- Default number of environment steps (`--updates`). -/
def defaultSteps : Nat := 2000

/-- Default number of steps between evaluations (`--eval-every`). -/
def defaultEvaluationEvery : Nat := 200

/-- A new agent for `algorithm` from the global seed stream. -/
def agent (algorithm : Algorithm) (runtime : Session.Config) : IO (OffPolicy.Agent 1 1) :=
  match algorithm with
  | .ddpg => OffPolicy.Agent.create modelConfig (config .ddpg) runtime
  | .td3 => OffPolicy.Agent.create modelConfig (config .td3) runtime
  | .sac => OffPolicy.Agent.create modelConfig (config .sac) runtime

/-- Build an agent for `algorithm` from the global seed stream and run `steps` environment steps
on `runtime`, evaluating the noise-free policy before training and every `evaluationEvery` steps.
With `verbose` each evaluation is printed. -/
def train (algorithm : Algorithm) (runtime : Session.Config) (steps evaluationEvery : Nat)
    (maxSteps : Nat := horizon) (verbose : Bool := true) : IO Trainer.MetricHistory := do
  let agent ← agent algorithm runtime
  OffPolicy.train agent (config algorithm) env steps evaluationEvery maxSteps
    (onEvaluation := fun step value => do
      if verbose then
        IO.println s!"  step={step} return={value} temperature={← agent.temperature}")

/-- Entry point for `scripts/lake.sh exe torchlean ddpg_point_mass`, `td3_point_mass` and
`sac_point_mass`: train `algorithm`, print the returns and write the training curve. -/
def main (algorithm : Algorithm) (args : List String) : IO UInt32 := do
  let exeName := algorithm.exeName
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner exeName
        s!"{algorithm.title} on a point mass (horizon={horizon})"
      usage? := some <| CLI.Options.usage exeName #[]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let (options, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse exeName rest (Training.artifactPath exeName (dir := "rl"))
          (defaultUpdates := defaultSteps) (defaultEvaluationEvery := defaultEvaluationEvery)
          (defaultEvaluationEpisodes := 1) (defaultMaximumEvaluationSteps := horizon)
      CLI.orThrow exeName <| CLI.checkNoArgs rest
      let curve ← train algorithm runtime options.updates options.evaluationEvery
        options.maximumEvaluationSteps
      let settings := config algorithm
      curve.writeLog options.logDestination
        s!"{algorithm.title} point mass (TorchLean)"
        #[ s!"horizon={horizon}", s!"gamma={settings.gamma}", s!"tau={settings.tau}",
           s!"critics={settings.critics}", s!"policy_delay={settings.policyDelay}",
           s!"batch={settings.batchSize}", s!"steps={options.updates}",
           s!"eval_every={options.evaluationEvery}", Training.deviceNote runtime ]
      IO.println s!"{exeName}: done")

end TorchLeanExamples.Models.RL.OffPolicyPointMass

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.DQN.Agent
public import TorchLeanExamples.Models.RL.DynamicProgramming
public import TorchLeanExamples.Models.Training

/-!
# DQN and Double DQN on GridWorld

`RL.DQN.Agent` on the 4×4 GridWorld of `DynamicProgramming`: reward `-1` per step until the far
corner, an episode cut at 20 steps, the observation the one-hot vector of the cell. The best
return from the start is `-5` (six moves, the last one free) and a policy that never reaches the
goal returns `-20`. The Q-network is `nn.mlp` with one `tanh` hidden layer of `32`; the
forward pass is its composition, the gradient of the Huber loss `DQN.Autograd.loss` comes from the
autograd tape and the steps from `optim.adam` at `1e-3`. Other settings: `γ = 0.9`, batches of
32, one update per step after 100 stored transitions, the target network copied every 50 updates,
ε falling from `1` to `0.05` over 500 steps.

- `dqn_gridworld` trains DQN, `double_dqn_gridworld` Double DQN (`Config.double`), for 1500 steps
  by default, printing every 100 steps the greedy return from the start and `actionValueError`,
  the mean distance of the Q-values to the closed form `Q*`.

## CLI flags

- `--device cuda`: run the Torch backend on CUDA (requires building with `-Kcuda=true`).
- `--updates <n>`: the environment steps (default 1500).
- `--eval-every <n>`: steps between evaluations (default 100).
- `--log <path>`: override the training-log path.
- `--eval-episodes` and `--eval-max-steps`: accepted for the shared RL flags and unused.

```bash
scripts/lake.sh exe torchlean dqn_gridworld
scripts/lake.sh exe torchlean double_dqn_gridworld
```
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.DQNGridWorld
open TorchLean TorchLean.RL
open TorchLeanExamples.Models.RL.DynamicProgramming (mdp optimalValue)

/-- The width of the observation, a one-hot vector of the 16 cells. -/
def observationWidth : Nat := 4 * 4

/-- The number of steps of an episode. -/
def horizon : Nat := 20

/-- The GridWorld with one-hot observations. -/
def env : DQN.Environment (Fin (4 * 4)) observationWidth 4 where
  initialState := (mdp Float).initialState
  observe state := Tensor.ofFn fun i => if i.val = state.val then 1 else 0
  step := (mdp Float).toEnv.step

/-- The DQN settings of this example; `double` selects Double DQN. -/
def config (double : Bool) : DQN.Config :=
  { gamma := 0.9, double, network := { hiddenWidths := [32], activation := .tanh },
    learningStarts := 100, trainFrequency := 1, targetUpdateInterval := 50,
    explorationSteps := 500, optimizer := optim.adam { lr := 1e-3 } }

/-- The optimal action value `Q*(s, a) = r + γ V*(s')` of the closed form `optimalValue`, with
`V*(s') = 0` after the goal. -/
def optimalActionValue (state : Fin (4 * 4)) (action : Fin 4) : Float :=
  (mdp Float).actionValue (optimalValue Float) state action

/-- The mean of `|Q(s, a) - Q*(s, a)|` of `agent` over the 15 cells other than the goal and the
four actions. -/
def actionValueError (agent : DQN.Agent observationWidth 4) : IO Float := do
  let values ← agent.values
  let cells := (List.finRange (4 * 4)).filter fun state => optimalValue Float state ≠ 0
  let total := cells.foldl (init := 0) fun acc state =>
    let q := values (env.observe state)
    (List.finRange 4).foldl (init := acc) fun acc action =>
      acc + Float.abs (Tensor.getScalar q action - optimalActionValue state action)
  pure (total / (4 * cells.length).toFloat)

/-- Default environment steps (`--updates`). -/
def defaultSteps : Nat := 1500

/-- Build an agent from the global seed stream and train it for `steps` steps on `runtime`,
evaluating every `evaluationEvery` steps; with `verbose` each evaluation is printed. -/
def trainAgent (double : Bool) (runtime : Session.Config) (steps evaluationEvery : Nat)
    (verbose : Bool := true) : IO (DQN.Agent observationWidth 4 × Trainer.MetricHistory) := do
  let agent ← DQN.Agent.create observationWidth 4 (config double) runtime
  let curve ← DQN.train agent (config double) env steps horizon evaluationEvery horizon
    (onEvaluation := fun step value => do
      if verbose then
        IO.println s!"  step={step} greedy return={value} Q error={← actionValueError agent}")
  pure (agent, curve)

/-- The name of the command. -/
def exeName (double : Bool) : String :=
  if double then "double_dqn_gridworld" else "dqn_gridworld"

/-- Entry point for `scripts/lake.sh exe torchlean dqn_gridworld` and `double_dqn_gridworld`. -/
def main (double : Bool) (args : List String) : IO UInt32 := do
  let exeName := exeName double
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner exeName "DQN on the 4x4 GridWorld"
      usage? := some <| CLI.Options.usage exeName #[]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let (options, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse exeName rest (Training.artifactPath exeName (dir := "rl"))
          (defaultUpdates := defaultSteps) (defaultEvaluationEvery := 100)
          (defaultEvaluationEpisodes := 1) (defaultMaximumEvaluationSteps := horizon)
      CLI.orThrow exeName <| CLI.checkNoArgs rest
      let (_, curve) ← trainAgent double runtime options.updates options.evaluationEvery
      curve.writeLog options.logDestination "DQN GridWorld (TorchLean)"
        #[ s!"double={double}", s!"steps={options.updates}", Training.deviceNote runtime ]
      IO.println s!"{exeName}: done")

end TorchLeanExamples.Models.RL.DQNGridWorld

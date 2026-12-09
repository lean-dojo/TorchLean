/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.Tabular
public import TorchLeanExamples.Models.RL.DynamicProgramming

/-!
# Tabular Q-learning, SARSA, Expected SARSA and Double Q-learning on GridWorld

The four control rules of `RL.Tabular.train` learn the 4×4 GridWorld of `DynamicProgramming`
(reward `-1` per step, goal in the far corner, `γ = 0.9`) from experience, with no model, at
`Float`: step size `0.5`, ε = 0.1, 200 episodes of at most 100 steps. The command prints the greedy
return from the start and the mean absolute TD error of each block of episodes. The optimum return
is `-4.0951`, the value of the closed form in `DynamicProgramming.optimalValue`.

```bash
scripts/lake.sh exe torchlean tabular_gridworld
```
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.TabularGridWorld
open TorchLean
open TorchLean.RL.Tabular (Rule rules)
open TorchLeanExamples.Models.RL.DynamicProgramming (mdp episodeReturn)

/-- Subcommand name. -/
def exeName : String := "tabular_gridworld"

/-- The settings of the runs. -/
def config : RL.Tabular.Config Float :=
  { stepSize := 0.5, epsilon := 0.1, episodes := 200, maxSteps := 100 }

/-- The mean of `errors` over the episodes of `[start, start + length)` that it holds, or `none`
when it holds none of them. -/
def blockMean? (errors : Array Float) (start length : Nat) : Option Float :=
  let block := errors.extract start (start + length)
  if block.isEmpty then none else some (block.foldl (· + ·) 0 / block.size.toFloat)

/-- The return from the start of the greedy policy of a run's behaviour table, over at most the
`config.maxSteps` steps of a training episode. -/
def greedyReturn (rule : Rule) (s : RL.Tabular.State Float (4 * 4) 4) : Float :=
  episodeReturn (mdp Float) (RL.Tabular.greedy (s.behavior rule)) (mdp Float).initialState
    config.maxSteps

/-- Train every rule from seed `0` and print its TD errors and greedy return. -/
def run : IO Unit := do
  IO.println s!"{exeName}: begin"
  IO.println s!"  zero table greedy return: {greedyReturn .qLearning .zero}"
  for rule in rules do
    let (s, errors) := RL.Tabular.train (mdp Float) rule config 0
    let blocks := (List.range 10).filterMap fun b => blockMean? errors (20 * b) 20
    IO.println s!"  {rule.name}: TD error per 20 episodes {blocks}"
    IO.println s!"  {rule.name}: greedy return {greedyReturn rule s}"
  IO.println s!"{exeName}: ok"

/-- Runner entrypoint used by `scripts/lake.sh exe torchlean tabular_gridworld`. -/
def main (args : List String) : IO UInt32 := do
  if CLI.isHelpRequested args then
    IO.println s!"Usage:\n  scripts/lake.sh exe torchlean {exeName}\n\nTrains Q-learning, \
      SARSA, Expected SARSA and Double Q-learning on the 4x4 GridWorld. No flags."
  else
    CLI.requireNoArgs exeName args
    run
  pure 0

end TorchLeanExamples.Models.RL.TabularGridWorld

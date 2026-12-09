/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Command
public import TorchLean.NN.RL.MDP.Bellman
public import TorchLean.Tensor.Reduce.Fold
public import TorchLeanExamples.Models.RL.GridWorld.Properties

/-!
# Value Iteration and Policy Iteration on GridWorld

`RL.MDP.valueIteration` and `RL.MDP.policyIteration` on the 4×4 GridWorld with discount
`γ = 9/10`. Every step costs `-1` until the move that enters the goal, so a state at Manhattan
distance `d ≥ 1` from the goal has optimal value `-(1 - γ ^ (d - 1)) / (1 - γ)`. The command runs on
`Float`: it prints the value table and greedy policy of value iteration, then runs policy iteration
from the policy that always moves up, which never reaches the goal, and prints the discounted
return of each policy from the start cell.

The definitions take the scalar: `Float` to run and `ℝ` for the theorems.
`valueIteration_converges` applies `RL.MDP.tendsto_valueIteration` to `mdp ℝ`.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean dynamic_programming
```

References:
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), Chapter 4, and
  Example 4.1 for the gridworld.
- Bellman, *Dynamic Programming* (1957), for value iteration.
- Howard, *Dynamic Programming and Markov Processes* (1960), for policy iteration.
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.DynamicProgramming
open TorchLean
open TorchLean.RL (MDP Policy ValueFunction)

/-- Subcommand name. -/
def exeName : String := "dynamic_programming"

/-- The 4×4 GridWorld from the top-left corner to the bottom-right one, with discount `9/10` in the
scalar `α`. -/
def gridWorld (α : Type) [RatCast α] : GridWorld α 4 4 :=
  { start := (0, 0), goal := (3, 3), discount := ((9 / 10 : ℚ) : α) }

/-- The MDP of `gridWorld α`. -/
def mdp (α : Type) [RatCast α] [Zero α] [One α] [Neg α] :
    MDP α (Fin (4 * 4)) GridWorld.Action (Fin (4 * 4)) :=
  (gridWorld α).toMDP

/-- The discount of the real GridWorld is nonnegative. -/
theorem zero_le_discount : 0 ≤ (mdp ℝ).discount := by
  norm_num [mdp, gridWorld, GridWorld.toMDP]

/-- The discount of the real GridWorld is below one. -/
theorem discount_lt_one : (mdp ℝ).discount < 1 := by
  norm_num [mdp, gridWorld, GridWorld.toMDP]

/-- Bellman optimality on the real GridWorld is a `γ`-contraction of bounded measurable value
functions: the MDP is valid and its rewards lie in `[-1, 0]`. -/
theorem bellmanMax_boundedContraction :
    MDP.BoundedContraction (mdp ℝ).discount (mdp ℝ).bellmanMax :=
  MDP.bellmanMax_boundedContraction (GridWorld.toMDP_valid _ zero_le_discount discount_lt_one)
    (GridWorld.abs_toMDP_reward_le _)

/-- Value iteration on the real GridWorld converges to the fixed point of `bellmanMax` from every
starting table. -/
theorem valueIteration_converges (values : ValueFunction ℝ (4 * 4)) :
    Filter.Tendsto (fun k => MDP.valueSupDist
        (Tensor.getScalar ((mdp ℝ).valueIteration values k))
        bellmanMax_boundedContraction.fixedPoint)
      Filter.atTop (nhds 0) :=
  MDP.tendsto_valueIteration bellmanMax_boundedContraction values

/-- The policy that always moves up. It never reaches the goal of `gridWorld`. -/
def alwaysUp : Policy (4 * 4) 4 := fun _ => GridWorld.Action.up

/-- The discounted return of `policy` from `state` over at most `steps` steps of a deterministic
`mdp`: `steps` applications of `MDP.bellmanPolicy` to the zero value function, read at `state`.
Each application reads the previous value function at one successor, so the evaluation follows the
trajectory from `state` and costs `steps` backups. -/
def episodeReturn {α S A : Type} [Zero α] [Add α] [Mul α] (mdp : MDP α S A S) (policy : S → A)
    (state : S) (steps : Nat) : α :=
  (mdp.bellmanPolicy policy)^[steps] (fun _ => 0) state

/-- The optimal value of `state` in closed form, `-(1 - γ ^ (d - 1)) / (1 - γ)` at Manhattan
distance `d ≥ 1` from the goal and `0` at the goal, computed in `ℚ` and cast once to `α`. -/
def optimalValue (α : Type) [RatCast α] (state : Fin (4 * 4)) : α :=
  let (row, col) := GridWorld.decode (width := 4) (height := 4) state
  let distance := (3 - row.val) + (3 - col.val)
  let discount := (gridWorld ℚ).discount
  ((if distance = 0 then 0 else -(1 - discount ^ (distance - 1)) / (1 - discount) : ℚ) : α)

/-- `x` rounded to three decimals, for the printed tables. -/
def round3 (x : Float) : Float :=
  Float.round (x * 1000) / 1000

/-- The value table as four rows of the grid. -/
def valueRows (values : ValueFunction Float (4 * 4)) : List String :=
  (List.finRange 4).map fun row =>
    String.intercalate "  " <| (List.finRange 4).map fun col =>
      let value := round3 (Tensor.getScalar values (GridWorld.encode (row, col)))
      let text := toString value
      String.pushn "" ' ' (10 - text.length) ++ text

/-- The policy as four rows of arrows, with `G` at the goal. -/
def policyRows (policy : Policy (4 * 4) 4) : List String :=
  (List.finRange 4).map fun row =>
    String.intercalate " " <| (List.finRange 4).map fun col =>
      if (row, col) = (gridWorld Float).goal then "G"
      else
        match (policy (GridWorld.encode (row, col))).val with
        | 0 => "↑"
        | 1 => "↓"
        | 2 => "←"
        | _ => "→"

/-- Run value iteration for 50 sweeps from zero, then policy iteration from `alwaysUp`, and print
their tables, policies and returns over 100 steps from the start cell. -/
def run : IO Unit := do
  IO.println "dynamic_programming: begin"
  let mdp := mdp Float
  let start := mdp.initialState
  let horizon := 100
  let zeros : ValueFunction Float (4 * 4) := Tensor.ofFn fun _ => 0
  let optimal : ValueFunction Float (4 * 4) := Tensor.ofFn (optimalValue Float)
  IO.println
    s!"always-up return from the start: {round3 (episodeReturn mdp alwaysUp start horizon)}"

  let values := mdp.valueIteration zeros 50
  let greedy := mdp.greedyPolicy (Tensor.getScalar values)
  IO.println "value iteration, 50 sweeps from zero:"
  for line in valueRows values ++ policyRows greedy do
    IO.println s!"  {line}"
  IO.println s!"  largest error against the closed form: {Tensor.maxAbsDiff values optimal}"
  IO.println
    s!"  greedy return from the start: {round3 (episodeReturn mdp greedy start horizon)}"

  let (policy, evaluated) := mdp.policyIteration alwaysUp zeros 50 20
  IO.println "policy iteration from always-up, 50 evaluation sweeps per round:"
  for line in policyRows policy do
    IO.println s!"  {line}"
  IO.println s!"  stable: {decide (mdp.greedyPolicy (Tensor.getScalar evaluated) = policy)}"
  IO.println s!"  return from the start: {round3 (episodeReturn mdp policy start horizon)}"
  IO.println s!"  closed form at the start: {round3 (optimalValue Float start)}"
  IO.println "dynamic_programming: ok"

/-- Command-line help for the dynamic-programming example. -/
def usage : String :=
  String.intercalate "\n"
    [ "Usage:"
    , "  scripts/lake.sh exe torchlean dynamic_programming"
    , ""
    , "Runs value iteration and policy iteration on the 4x4 GridWorld and prints the value table,"
    , "the greedy policy and the discounted returns. This command has no flags."
    ]

/-- Runner entrypoint used by `scripts/lake.sh exe torchlean dynamic_programming`. -/
def main (args : List String) : IO UInt32 := do
  if CLI.isHelpRequested args then
    IO.println usage
  else
    CLI.requireNoArgs exeName args
    run
  pure 0

end TorchLeanExamples.Models.RL.DynamicProgramming

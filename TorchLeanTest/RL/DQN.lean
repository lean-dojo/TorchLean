/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.RL.DQNGridWorld

/-!
# DQN learns the GridWorld

`run` builds the agent of `dqn_gridworld` at `DQNGridWorld.config false`, without Double DQN, and
trains it with `DQN.train` on the CPU for 1200 steps from `Random.manualSeed 0`, as `trainAgent`
does. The greedy return from the start must go from `-20`, the horizon without reaching the goal,
to the optimum `-5`, and the mean distance of the Q-values to the closed form `Q*`
(`DQNGridWorld.actionValueError`) must fall below half its initial value and below `0.3`. From
this seed it goes from about `2.98` to about `0.21`.
-/

@[expose] public section

namespace TorchLeanTest.RL.DQN
open TorchLean
open TorchLeanExamples.Models.RL

/-- 1200 steps of DQN on the CPU from `Random.manualSeed 0` reach the optimal greedy return and
take the Q-values to within `0.3` of `Q*`, under half the initial distance. -/
def run : IO Unit := do
  Random.manualSeed 0
  let config := DQNGridWorld.config false
  let agent ← TorchLean.RL.DQN.Agent.create DQNGridWorld.observationWidth 4 config {}
  let initialError ← DQNGridWorld.actionValueError agent
  let curve ← TorchLean.RL.DQN.train agent config DQNGridWorld.env 1200 DQNGridWorld.horizon 1200
    DQNGridWorld.horizon
  let error ← DQNGridWorld.actionValueError agent
  let returns := curve.values "greedy return"
  let initial := returns[0]!
  let final := returns.back!
  unless returns.size == 2 && initial < -19.9 && Float.abs (final + 5) < 1e-9 do
    throw <| IO.userError s!"DQN: greedy returns {returns}, expected -20 then -5"
  unless error < initialError / 2 && error < 0.3 do
    throw <| IO.userError s!"DQN: Q error {initialError} -> {error}, expected below half and 0.3"
  IO.println s!"  DQN: greedy return {initial} -> {final}, Q error {initialError} -> {error}"

end TorchLeanTest.RL.DQN

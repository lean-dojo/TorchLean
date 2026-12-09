/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Command
public import TorchLean.NN.Module.Command
public import TorchLean.NN.RL.Bandits
public import TorchLean.NN.RL.PolicyGradient

/-!
# ε-Greedy, UCB1, Thompson Sampling and the Gradient Bandit on Four-Armed Bandits

Three action-selection rules over one `RL.Bandits.ValueState`, and the gradient bandit over
`RL.Bandits.PreferenceState`, on two four-armed bandits, on
`Float` with fixed seeds: Bernoulli arms with success probabilities `0.2, 0.4, 0.6, 0.8`, and
Gaussian arms with means `0, 0.25, 0.5, 1` and unit noise. ε-greedy explores with probability
`0.1`, UCB1 uses the default exploration `2`, and Thompson sampling uses the uniform `Beta(1, 1)`
prior on the Bernoulli arms and an `N(0, 1)` prior with unit noise precision on the Gaussian ones.
The gradient bandit (Sutton and Barto 2.8) draws its arm from the softmax of its preferences with
`RL.PolicyGradient.sample` and steps them by `PreferenceState.update` at step size `0.1`, with the
mean-reward baseline: one SGD step on the REINFORCE loss of the pull, with the gradient from the
tape, on the CPU or, with `--device cuda`, on CUDA.
Every rule sees the same reward draws: the reward of arm `i` at step `t` is entry `i` of the
environment key of step `t`. The command prints, for each rule and 2000 steps, the mean reward,
the fraction of pulls on the best arm and the pseudo-regret, the sum over steps of the gap
between the best mean and the pulled arm's mean, in total and per step over the last 1000 steps.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean bandits
scripts/lake.sh exe torchlean bandits --device cuda
```

References:
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), Chapter 2, for the
  ten-armed testbed that these runs shrink to four arms.
- Russo, Van Roy, Kazerouni, Osband and Wen, "A Tutorial on Thompson Sampling" (2018), Section 3,
  for the Beta-Bernoulli comparison with ε-greedy.
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.Bandits
open TorchLean
open TorchLean.RL.Bandits (PreferenceState Prior ValueState)

/-- Subcommand name. -/
def exeName : String := "bandits"

/-- Steps per run. -/
def steps : Nat := 2000

/-- A four-armed bandit: each arm's mean reward and a reward draw for an arm from a key. -/
structure Arms where
  /-- The mean reward of each arm. -/
  means : Tensor Float [4]
  /-- The reward of an arm, drawn from a key. -/
  draw : UInt64 → Fin 4 → Float

/-- The vector `[a, b, c, d]`. -/
def vector4 (a b c d : Float) : Tensor Float [4] :=
  Tensor.ofFn fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b
    | ⟨2, _⟩ => c
    | _ => d

/-- Bernoulli arms: arm `i` pays `1` when the unit draw of the key at `i` is below its
probability, by `Random.keepBit`, and `0` otherwise. -/
def bernoulliArms (probabilities : Tensor Float [4]) : Arms where
  means := probabilities
  draw key arm :=
    Random.keepBit (Tensor.getScalar probabilities arm) (Random.sampleNat key arm.val) (2 ^ 32)

/-- Gaussian arms: arm `i` pays its mean plus `noise` times the normal draw of the key at `i`. -/
def gaussianArms (means : Tensor Float [4]) (noise : Float := 1) : Arms where
  means := means
  draw key arm := Tensor.getScalar means arm + noise * Random.normalScalar key arm.val

/-- The Bernoulli bandit, with success probabilities `0.2, 0.4, 0.6, 0.8`. -/
def bernoulliBandit : Arms :=
  bernoulliArms (vector4 0.2 0.4 0.6 0.8)

/-- The Gaussian bandit, with means `0, 0.25, 0.5, 1` and unit noise. -/
def gaussianBandit : Arms :=
  gaussianArms (vector4 0 0.25 0.5 1)

/-- The arm with the largest mean, the lowest index on ties. -/
def Arms.best (arms : Arms) : Fin 4 :=
  (Tensor.argmax arms.means ⟨0, Nat.one_pos⟩ false (by decide)).item

/-- An action-selection rule: the arm to pull from the current estimates and the step's key. -/
abbrev Rule := ValueState Float 4 → UInt64 → Fin 4

/-- ε-greedy: a uniform arm when the unit draw of the key at `0` is below `epsilon`, drawn from
the key at `1`, and the greedy arm otherwise. -/
def epsilonGreedy (epsilon : Float := 0.1) : Rule := fun state key =>
  let draw := Random.sampleUnit (Random.sampleNat key 0) (2 ^ 32)
  let exploreAction := Fin.ofNat 4 (Random.sampleNat key 1 4)
  (state.epsilonGreedy? epsilon draw exploreAction).getD 0

/-- UCB1 at the default exploration `2`. -/
def ucb : Rule := fun state _ =>
  state.ucb?.getD 0

/-- Thompson sampling under `prior`. -/
def thompson (prior : Prior Float) : Rule := fun state key =>
  (state.thompson? key prior).getD 0

/-- A run: the final estimates, the pulled arms in order and the total reward. -/
structure Outcome where
  /-- The estimates after the last step. -/
  state : ValueState Float 4
  /-- The arm pulled at each step. -/
  pulls : Array (Fin 4)
  /-- The sum of the rewards. -/
  totalReward : Float

/-- Run `rule` on `arms` for `steps` steps from `ValueState.init`. Step `t` selects with
`Random.keyOf agentSeed t` and draws the reward from `Random.keyOf environmentSeed t`. -/
def play (arms : Arms) (rule : Rule) (steps : Nat := steps) (agentSeed : Nat := 0)
    (environmentSeed : Nat := 1) : Outcome := Id.run do
  let mut state : ValueState Float 4 := ValueState.init
  let mut pulls : Array (Fin 4) := #[]
  let mut totalReward : Float := 0
  for t in [:steps] do
    let arm := rule state (Random.keyOf agentSeed t)
    let reward := arms.draw (Random.keyOf environmentSeed t) arm
    state := state.update arm reward
    pulls := pulls.push arm
    totalReward := totalReward + reward
  return { state, pulls, totalReward }

/-- Run the gradient bandit on `arms` for `steps` steps from `PreferenceState.init` at step size
`stepSize`, with the baseline, the updates on `runtime`. Step `t` draws its arm from the softmax
policy with `RL.PolicyGradient.sample agentSeed t` and its reward from
`Random.keyOf environmentSeed t`. The final preferences and the pulled arms. -/
def playGradient (arms : Arms) (stepSize : Float := 0.1) (steps : Nat := steps)
    (agentSeed : Nat := 0) (environmentSeed : Nat := 1) (runtime : Session.Config := {}) :
    IO (PreferenceState Float 4 × Array (Fin 4)) := do
  let mut state : PreferenceState Float 4 := PreferenceState.init
  let mut pulls : Array (Fin 4) := #[]
  for t in [:steps] do
    let arm := (RL.PolicyGradient.sample agentSeed t state.policy).2
    let reward := arms.draw (Random.keyOf environmentSeed t) arm
    state ← state.update arm reward stepSize (runtime := runtime)
    pulls := pulls.push arm
  return (state, pulls)

/-- The pseudo-regret of the pulls from step `start` on: the sum of the gaps between the best mean
and the mean of the pulled arm. -/
def Arms.regret (arms : Arms) (pulls : Array (Fin 4)) (start : Nat := 0) : Float :=
  let best := Tensor.getScalar arms.means arms.best
  (pulls.extract start pulls.size).foldl
    (fun acc arm => acc + (best - Tensor.getScalar arms.means arm)) 0

/-- The fraction of the pulls from step `start` on that pull the best arm. -/
def Arms.bestFraction (arms : Arms) (pulls : Array (Fin 4)) (start : Nat := 0) : Float :=
  let late := pulls.extract start pulls.size
  (late.filter (· = arms.best)).size.toFloat / late.size.toFloat

/-- `x` rounded to three decimals, for the printed tables. -/
def round3 (x : Float) : Float :=
  Float.round (x * 1000) / 1000

/-- The printed row of one rule on `arms`: the mean reward, the fraction of best-arm pulls, the
pseudo-regret, and the pseudo-regret per step over the last half of the run. -/
def row (arms : Arms) (name : String) (rule : Rule) : String :=
  let outcome := play arms rule
  let name := name ++ String.pushn "" ' ' (16 - name.length)
  let late := arms.regret outcome.pulls (steps / 2) / (steps / 2).toFloat
  s!"{name} mean reward {round3 (outcome.totalReward / steps.toFloat)}, " ++
    s!"best arm {round3 (arms.bestFraction outcome.pulls)}, " ++
    s!"regret {round3 (arms.regret outcome.pulls)}, last half {round3 late} per step"

/-- The printed row of the gradient bandit on `arms`, as `row`, with the updates on `runtime`. -/
def gradientRow (arms : Arms) (runtime : Session.Config) : IO String := do
  let (_, pulls) ← playGradient arms (runtime := runtime)
  let late := arms.regret pulls (steps / 2) / (steps / 2).toFloat
  pure <| s!"gradient bandit  best arm {round3 (arms.bestFraction pulls)}, " ++
    s!"regret {round3 (arms.regret pulls)}, last half {round3 late} per step"

/-- Run the four rules on both bandits and print their rows, with the gradient-bandit updates on
`runtime`. -/
def run (runtime : Session.Config) : IO Unit := do
  IO.println "bandits: begin"
  IO.println s!"Bernoulli arms 0.2 0.4 0.6 0.8, {steps} steps:"
  IO.println s!"  {row bernoulliBandit "epsilon-greedy" (epsilonGreedy)}"
  IO.println s!"  {row bernoulliBandit "UCB1" ucb}"
  IO.println s!"  {row bernoulliBandit "Thompson" (thompson (.beta 1 1))}"
  IO.println s!"  {← gradientRow bernoulliBandit runtime}"
  IO.println s!"Gaussian arms 0 0.25 0.5 1 with unit noise, {steps} steps:"
  IO.println s!"  {row gaussianBandit "epsilon-greedy" (epsilonGreedy)}"
  IO.println s!"  {row gaussianBandit "UCB1" ucb}"
  IO.println s!"  {row gaussianBandit "Thompson" (thompson (.normal 0 1 1))}"
  IO.println s!"  {← gradientRow gaussianBandit runtime}"
  IO.println "bandits: ok"

/-- Command-line help for the bandit example. -/
def usage : String :=
  String.intercalate "\n"
    [ "Usage:"
    , "  scripts/lake.sh exe torchlean bandits [--device cpu|cuda]"
    , ""
    , "Runs epsilon-greedy, UCB1, Thompson sampling and the gradient bandit on a Bernoulli and a"
    , "Gaussian four-armed bandit and prints their best-arm fractions and regrets, in binary64"
    , "(Lean's `Float`). `--device cuda` takes the gradient-bandit updates on CUDA (requires"
    , "building with `-Kcuda=true`)."
    ]

/-- Runner entrypoint used by `scripts/lake.sh exe torchlean bandits`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Command.run exeName args (config := { usage? := some usage, precision := .binary64 })
    (fun runtime rest => do
      CLI.requireNoArgs exeName rest
      run runtime)

end TorchLeanExamples.Models.RL.Bandits

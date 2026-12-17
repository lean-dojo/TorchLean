/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.OffPolicy
public import TorchLean.NN.Module.Command
public import TorchLean.NN.CLI.Command
public import TorchLean.NN.CLI.Training

/-!
# SAC and TD3 on Pendulum-v1

`bench_sac` and `bench_td3` train `RL.OffPolicy`'s SAC and TD3 at the settings of rl-baselines3-zoo
for Pendulum-v1 (`sac.yml`: learning rate `1e-3` and Stable-Baselines3's other SAC defaults,
networks of 256 and 256; `td3.yml`: networks of 400 and 300, `γ = 0.98`, a buffer of 200,000,
10,000 random steps before learning, exploration noise `N(0, 0.1)`, learning rate `1e-3`, and
Stable-Baselines3's other TD3 defaults) for 20,000 environment steps, one update per step, in
binary64.

The environment is Gymnasium's Pendulum-v1 written in Lean (`Gymnasium 1.3.0`,
`gymnasium/envs/classic_control/pendulum.py`): the torque `2 a` for the action `a ∈ [-1, 1]`,
clipped to `[-2, 2]`; the cost `θ̂² + 0.1 θ̇² + 0.001 u²` with `θ̂` the angle wrapped to `[-π, π)`;
`θ̇ ← clip(θ̇ + (3 g / (2 l) sin θ + 3 / (m l²) u) dt, -8, 8)`, `θ ← θ + θ̇ dt` at `g = 10`,
`m = l = 1`, `dt = 0.05`; the observation `(cos θ, sin θ, θ̇)` rounded to binary32; episodes
truncated after 200 steps; each episode starting from `θ` uniform in `[-π, π]` and `θ̇` uniform
in `[-1, 1]`, drawn from `--seed` and the episode's index. Evaluation episode `k` starts from the
draw of index `10⁶ + k`.

The protocol flags are those of `CLI.Training.ReplayOptions`: `--save-init` writes the
actor's and the critics' initial parameters, and `--metrics-out` the time of every update (to the
end of its device work on CUDA) and the mean return of the noise-free policy over 10 evaluation
episodes before training and every `--eval-every` steps; `result.json` holds the last.
`--save-final PATH` writes the trained actor's and critics' parameters, so that the policies of
both frameworks can be evaluated on the same starts. `--batch-order` is not accepted: the
minibatches come from the replay buffer.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Pendulum
open TorchLean TorchLean.RL

/-- The pendulum's angle, angular velocity and the steps taken in the episode. -/
structure State where
  theta : Float
  thetaDot : Float
  time : Nat
deriving Repr, Inhabited

/-- `π` in binary64. -/
def pi : Float := 3.141592653589793

/-- The angle wrapped to `[-π, π)`, as Gymnasium's `angle_normalize`: `((x + π) mod 2π) - π`, the
modulo of NumPy (the sign of the divisor). -/
def angleNormalize (x : Float) : Float :=
  let y := x + pi
  let period := 2 * pi
  let r := y - period * Float.floor (y / period)
  r - pi

/-- The observation `(cos θ, sin θ, θ̇)` in binary32, widened. -/
def observe (s : State) : Tensor Float [3] :=
  let r (x : Float) : Float := x.toFloat32.toFloat
  Tensor.ofFn fun i => match i.val with
    | 0 => r (Float.cos s.theta)
    | 1 => r (Float.sin s.theta)
    | _ => r s.thetaDot

/-- Gymnasium's Pendulum-v1 dynamics with the action scaled to the torque `2 a`. -/
def env : OffPolicy.Environment State 3 1 where
  initialState := { theta := pi, thetaDot := 0, time := 0 }
  observe := observe
  step s action :=
    let u := max (-2) (min 2 (2 * action.getScalar 0))
    let th := s.theta
    let costs := angleNormalize th * angleNormalize th + 0.1 * (s.thetaDot * s.thetaDot) +
      0.001 * (u * u)
    let newThetaDot := s.thetaDot + (3 * 10 / (2 * 1) * Float.sin th + 3.0 / (1 * 1 * 1) * u) * 0.05
    let newThetaDot := max (-8) (min 8 newThetaDot)
    let newTheta := th + newThetaDot * 0.05
    { state := { theta := newTheta, thetaDot := newThetaDot, time := s.time + 1 },
      reward := -costs, truncated := decide (200 ≤ s.time + 1) }

/-- The start of episode `k` under `seed`: `θ` uniform in `[-π, π]`, `θ̇` uniform in `[-1, 1]`. -/
def start (seed k : Nat) : State :=
  let u := Random.uniform (α := Float) (Random.keyOf (Random.streamOf seed 7) k) (s := [2])
  { theta := pi * (2 * u.getScalar 0 - 1), thetaDot := 2 * u.getScalar 1 - 1, time := 0 }

/-- The algorithm of a command. -/
inductive Algorithm where
  | sac
  | td3

/-- SAC's networks (Stable-Baselines3's 256 and 256). -/
abbrev sacModels : nn.ContinuousControl.Config :=
  { observationWidth := 3, actionWidth := 1, hiddenWidths := [256, 256] }

/-- rl-baselines3-zoo's SAC for Pendulum-v1: learning rate `1e-3`, Stable-Baselines3's other
defaults. -/
abbrev sacConfig : OffPolicy.Config :=
  { OffPolicy.Config.sac with
    actorOptimizer := optim.adam { lr := 1e-3 }, criticOptimizer := optim.adam { lr := 1e-3 } }

/-- TD3's networks (rl-baselines3-zoo's 400 and 300). -/
abbrev td3Models : nn.ContinuousControl.Config :=
  { observationWidth := 3, actionWidth := 1, hiddenWidths := [400, 300] }

/-- rl-baselines3-zoo's TD3 for Pendulum-v1. -/
abbrev td3Config : OffPolicy.Config :=
  { OffPolicy.Config.td3 with
    gamma := 0.98, bufferCapacity := 200000, learningStarts := 10000, explorationNoise := 0.1,
    actorOptimizer := optim.adam { lr := 1e-3 }, criticOptimizer := optim.adam { lr := 1e-3 } }

/-- The settings of an algorithm. -/
def Algorithm.config : Algorithm → OffPolicy.Config
  | .sac => sacConfig
  | .td3 => td3Config

/-- A new agent of an algorithm from the global seed stream. -/
def Algorithm.agent (runtime : Session.Config) : Algorithm → IO (OffPolicy.Agent 3 1)
  | .sac => OffPolicy.Agent.create sacModels sacConfig runtime
  | .td3 => OffPolicy.Agent.create td3Models td3Config runtime

/-- The command's name. -/
def Algorithm.exeName : Algorithm → String
  | .sac => "bench_sac"
  | .td3 => "bench_td3"

/-- Train under the protocol of the module docstring. -/
def run (algorithm : Algorithm) (runtime : Session.Config) (flags : CLI.Training.ReplayOptions)
    (steps evaluationEvery : Nat) (saveFinal? : Option System.FilePath := none) : IO Unit := do
  let exeName := algorithm.exeName
  let config := algorithm.config
  let agent ← algorithm.agent runtime
  if let some path := flags.saveInit? then agent.saveState path
  let metrics ← flags.openLog "bench-out" (warmup := 20)
  let starts := (List.range 10).map fun k => start runtime.seed (1000000 + k)
  let last ← IO.mkRef (0 : Float)
  let updates ← IO.mkRef (0 : Nat)
  let _ ← OffPolicy.train agent config env steps evaluationEvery 200
    (onEvaluation := fun step value => do
      last.set value
      metrics.eval step [("return", value)])
    (reset := some (start runtime.seed)) (evaluationStarts := starts)
    -- Rows count environment steps, as the evaluations do; the warm-up counts updates.
    (onStep := fun step ms => do
      let k ← updates.modifyGet fun k => (k, k + 1)
      metrics.record step ms (warm := k < metrics.warmup))
    (synchronize := if runtime.device == .cuda then LibTorch.synchronize else pure ())
  if let some path := saveFinal? then agent.saveState path
  metrics.finish exeName steps [("return", ← last.get)]
  IO.println s!"{exeName}: {steps} steps, return {← last.get}"

/-- `bench_sac` and `bench_td3`. -/
def main (algorithm : Algorithm) (args : List String) : IO UInt32 :=
  let exeName := algorithm.exeName
  TorchLean.CLI.Command.run
    (config := { banner? := some fun runtime => s!"{exeName} (device={runtime.device.cliName})"
                 printSuccess := true, precision := .binary64 })
    exeName args fun runtime rest => do
      let (flags, rest) ← TorchLean.CLI.orThrow exeName <| CLI.Training.ReplayOptions.parse rest
        (batchOrder := false)
      let (steps, rest) ← TorchLean.CLI.orThrow exeName <|
        TorchLean.CLI.takePositiveNatFlag rest exeName "total-steps" (default := 20000)
      let (evaluationEvery, rest) ← TorchLean.CLI.orThrow exeName <|
        TorchLean.CLI.takePositiveNatFlag rest exeName "eval-every" (default := 2000)
      let (saveFinal?, rest) ← TorchLean.CLI.orThrow exeName <|
        TorchLean.CLI.takePathFlag? rest "save-final"
      TorchLean.CLI.requireNoArgs exeName rest
      run algorithm runtime flags (min steps (flags.steps?.getD steps)) evaluationEvery saveFinal?

end TorchLeanExamples.Bench.Pendulum

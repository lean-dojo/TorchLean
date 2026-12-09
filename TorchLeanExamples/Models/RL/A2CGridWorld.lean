/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.RL.PPOGridWorld

/-!
# A2C on Lean-native GridWorld

The synchronous advantage actor-critic (A2C) with one worker, Algorithm S3 of Mnih et al. (2016),
on the shaped-reward GridWorld, contract and actor-critic networks of `ppo_gridworld`. A2C is the
PPO runtime with three of its options set:

- the loss is `RL.PPO.Autograd.loss` with `clipEps := none`, the surrogate `r A`, whose gradient at
  the parameters that collected the batch is the policy step `A ∇ log π`
  (`RL.PolicyGradient.hasFDerivAt_importanceRatio_mul`), plus the value loss and the entropy bonus
  `β = 0.01` of Mnih et al.;
- `PPO.train` takes one gradient step per rollout (`epochs := 1`);
- `lam = 1` and `normalizeAdvantages := false`, so the advantages are the bootstrapped `n`-step
  returns minus the values and the critic regresses on those returns
  (`RL.returnsFromAdvantages_gae_one`).

The forward pass is the composition of the `nn.PPO` actor and critic, the gradients come from the
autograd tape of `RL.PPO.ActorCritic`, and the step from `optim.rmsprop`, the optimizer of Mnih et
al. and of Stable-Baselines3's `A2C`, at its `alpha = 0.99` and `eps = 1e-5`. Each rollout has
`horizon = 64` steps, the `t_max` of one worker. The command prints the return of the greedy policy
from the start state before training and every `--eval-every` updates. The optimal return is
`5.75`: five moves that each close the distance to the goal by one, at `0.95` each, and the move
onto the goal, at `1`.

## CLI flags

- `--device cuda`: run the Torch backend on CUDA (requires building with `-Kcuda=true`).
- `--updates <n>`: number of A2C updates to run (default 200).
- `--eval-every <n>`: evaluate the greedy policy every `n` updates (default 25).
- `--eval-episodes <n>`: number of evaluation episodes per checkpoint (default 1; the environment
  and the greedy policy are deterministic).
- `--eval-max-steps <n>`: maximum steps per evaluation episode (default 64).
- `--log <path>`: override the training-log path.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean a2c_gridworld
```

References:
- Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning" (2016), ICML 2016,
  Algorithm S3 and Section 8 of the supplement: https://arxiv.org/abs/1602.01783
- Stable-Baselines3 `A2C` documentation:
  https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.A2CGridWorld
open TorchLean TorchLean.RL
open TorchLeanExamples.Models.RL.PPOGridWorld (horizon discountFactor width height)

/-- Name of this executable target. -/
def exeName : String := "a2c_gridworld"

/-- RMSprop learning rate. -/
def lr : Float := 2e-3

/-- Default number of A2C updates (`--updates`). -/
def maxUpdates : Nat := 200

/-- Default number of updates between greedy-policy evaluations (`--eval-every`). -/
def defaultEvaluationEvery : Nat := 25

/-- The A2C options of the PPO runtime: the unclipped loss at the default value and entropy
weights, RMSprop at `lr` with the `alpha` and `eps` of Stable-Baselines3's `A2C`, one epoch,
`λ = 1` and raw advantages, with its return drawn in green. -/
def variant : PPOGridWorld.Variant :=
  { lossConfig := { clipEps := none }
    optimizer := optim.rmsprop { lr := lr, alpha := 0.99, eps := 1e-5 }
    epochs := 1, lam := 1, normalizeAdvantages := false, color := "#59a14f" }

/-- Build an agent from the global seed stream and run `updates` A2C updates on `runtime`,
evaluating the greedy policy before training and every `evaluationEvery` updates. The curve starts
with the point of update `0`. With `verbose` each evaluation is printed. -/
def train (runtime : Session.Config) (updates evaluationEvery : Nat)
    (evaluationEpisodes : Nat := 1) (maxSteps : Nat := 64) (verbose : Bool := true) :
    IO Trainer.MetricHistory := do
  PPOGridWorld.train (← variant.agent runtime) variant runtime.seed updates evaluationEvery
    evaluationEpisodes maxSteps verbose

/-- Entry point for `scripts/lake.sh exe torchlean a2c_gridworld`: train A2C, print the greedy
returns and write the training curve. -/
def main (args : List String) : IO UInt32 := do
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner exeName
        s!"A2C on Lean-native GridWorld ({width}x{height}, horizon={horizon})"
      usage? := some <| CLI.Options.usage exeName #[]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let (options, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse exeName rest (Training.artifactPath "a2c_gridworld" (dir := "rl"))
          (defaultUpdates := maxUpdates) (defaultEvaluationEvery := defaultEvaluationEvery)
          (defaultEvaluationEpisodes := 1) (defaultMaximumEvaluationSteps := 64)
      CLI.orThrow exeName <| CLI.checkNoArgs rest
      let curve ← train runtime options.updates options.evaluationEvery
        options.evaluationEpisodes options.maximumEvaluationSteps
      curve.writeLog options.logDestination
        s!"A2C GridWorld {width}x{height} (TorchLean)"
        #[ s!"horizon={horizon}", s!"gamma={discountFactor}", "lambda=1", s!"lr={lr}",
           s!"updates={options.updates}", s!"eval_every={options.evaluationEvery}",
           Training.deviceNote runtime ]
      IO.println s!"{exeName}: done")

end TorchLeanExamples.Models.RL.A2CGridWorld

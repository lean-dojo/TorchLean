/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.RL.PPOCartPole
public import TorchLean.NN.Checkpoint

/-!
# PPO on CartPole-v1 under the protocol

`bench_ppo` runs `ppo_cartpole`'s training (`TorchLeanExamples.Models.RL.PPOCartPole`: actor and
critic MLPs of one tanh layer of 32, rollouts of 64 steps, GAE with `γ = 0.99` and `λ = 0.95`,
z-scored advantages, two Adam epochs at `3e-4` on the whole rollout, the clipped loss of
`PPO.Autograd.loss`, 1,000 updates by default, a greedy evaluation of five episodes every 50 updates
that stops at an average of 475) on Gymnasium's CartPole-v1 through the bridge, in binary64, with
the protocol flags of `CLI.Training.ReplayOptions`:

- `--save-init PATH` writes the actor's and then the critic's initial state;
- `--metrics-out DIR` writes the time of every update (both epochs on one rollout, from a clock
  reading before the first to the end of the second, after the device has finished) and every
  evaluation to `log.jsonl`, and the number of updates and the last evaluation's average greedy
  return to `result.json`.

The budget is `--updates N` (default 1,000); `--steps` and `--batch-order` are not accepted.

The rollout of update `u` resets with seed `u`, evaluation episode `k` after `n` updates with seed
`1000 + n + k`, and the actions are drawn by `PolicyGradient.sample` from `--seed` and a counter, so
another framework can repeat every draw.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.PPO
open TorchLean
open TorchLean.RL
open TorchLeanExamples.Models.RL.PPOCartPole

/-- The command's name. -/
def exeName : String := "bench_ppo"

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : CLI.Training.ReplayOptions) (updates : Nat) :
    IO Unit := do
  let agent ← buildAgent runtime
  if let some path := flags.saveInit? then Checkpoint.State.save (← agent.state) path
  let metrics ← flags.openLog "bench-out" (warmup := 5)
  let gym ←
    Gymnasium.Client.spawn gymServerScript envId TorchLeanExamples.Models.RL.CartPole.contract
  let sessionAt (seed : Nat) (resetOnDone : Bool) :=
    CheckedSession.ofGymnasium gym (seed? := some seed) (resetOnDone := resetOnDone)
  let lastReturn ← IO.mkRef (0 : Float)
  let completedRef ← IO.mkRef (0 : Nat)
  try
    let predictors ← predictorsOf agent
    let updateBatch ← agent.bind (optim.adam { lr := lr })
    let initial ← greedyReturn predictors sessionAt 0 defaultEvaluationEpisodes 500
    lastReturn.set initial
    metrics.eval 0 [("return", initial)]
    let epochIndex ← IO.mkRef (0 : Nat)
    let started ← IO.mkRef (0 : Nat)
    let timedUpdate := fun (batch : PPO.TrainingBatch Float observation actionCount horizon) => do
      -- The epochs of one rollout are timed together: `PPO.train` calls this once per epoch, so
      -- the clock starts before the first and stops after the last, once the device is done.
      let k ← epochIndex.modifyGet fun k => (k, k + 1)
      if k % updateEpochs == 0 then started.set (← IO.monoNanosNow)
      updateBatch batch
      if k % updateEpochs + 1 == updateEpochs then
        if runtime.device == .cuda then LibTorch.synchronize
        let update := k / updateEpochs
        metrics.record update (((← IO.monoNanosNow) - (← started.get)).toFloat / 1e6)
        completedRef.set (update + 1)
    let _ ← PPO.train discountFactor gaeLambda
      { updates, epochs := updateEpochs, evaluationEvery := defaultEvaluationEvery,
        seed := runtime.seed }
      (fun update rngSeed rngCounter =>
        PPO.collect (horizon := horizon) (sessionAt update true)
          (castObservation := id) (castReward := id) predictors.policy predictors.value
          (rngSeed := rngSeed) (rngCounter := rngCounter))
      timedUpdate
      (fun completed => do
        let average ← greedyReturn predictors sessionAt completed defaultEvaluationEpisodes 500
        lastReturn.set average
        metrics.eval completed [("return", average)]
        pure (average, average ≥ solvedAverageReturn))
  finally
    gym.close
  metrics.finish exeName (← completedRef.get) [("return", ← lastReturn.get)]
  IO.println s!"{exeName}: {← completedRef.get} updates, greedy return {← lastReturn.get}"

/-- `bench_ppo`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Command.run
    (config := { banner? := some fun runtime => s!"{exeName} (device={runtime.device.cliName})"
                 printSuccess := true, precision := .binary64 })
    exeName args fun runtime rest => do
      -- The budget is `--updates`; `--steps` is left unparsed, so it is rejected as unknown.
      let (flags, rest) ← CLI.orThrow exeName <|
        CLI.Training.ReplayOptions.parse rest (batchOrder := false) (steps := false)
      let (updates, rest) ← CLI.orThrow exeName <|
        CLI.takePositiveNatFlag rest exeName "updates" (default := maxUpdates)
      CLI.requireNoArgs exeName rest
      run runtime flags updates

end TorchLeanExamples.Bench.PPO

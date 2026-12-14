/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Harness.Exact
public import TorchLeanTest.Harness.Sequence
public import TorchLeanExamples.Models.Supervised.MLP
public import TorchLeanExamples.Models.Supervised.KAN
public import TorchLeanExamples.Models.Supervised.LSTMRegression

/-!
# The supervised example models

The models of `torchlean mlp`, `kan` and `lstm_regression`, each imported from its example:

- `mlp` (`7 → 32 → 1`, ReLU) and `kan` (one layer `7 → 1` of piecewise-linear hats) learn a plane
  in seven features with Adam.
- `lstm_regression` (an LSTM of width 8 over 24 steps and a linear head at every step) is checked
  against the same model in binary128, forward and tape gradients, and learns the next value of a
  sine with Adam.

`checks` gives the CUDA checks: the `mlp` training on CUDA against its host run, and the first
`cudaSteps` updates of the `kan` and `lstm_regression` trainings on CUDA against the same updates
on the host (`Harness.Sequence.learn`).
-/

@[expose] public section

namespace TorchLeanTest.Examples.Supervised

open TorchLean
open TorchLeanTest.Harness (Check)
open TorchLeanTest.Harness.Model
open TorchLeanTest.Harness.Sequence (checkModel learn seededPack seededTensor)
open TorchLeanTest.Harness.Exact (Wide)
open TorchLeanExamples.Models.Supervised

/-- Feature `j` of row `r` of the tabular rows: a point of `[0, 1]` from a fixed integer pattern. -/
def feature (r j : Nat) : Float :=
  ((r * 7 + j) * 37 % 29).toFloat / 28

/-- The tabular target, a plane in the first three features with values in `[0, 1]`. -/
def plane (r : Nat) : Float :=
  0.25 + 0.5 * feature r 0 - 0.25 * feature r 1 + 0.125 * feature r 2

/-- Batch `b` of the tabular task: rows `5b` to `5b + 4`, the shape of the `mlp` and `kan`
inputs. -/
def tabular (b : Nat) : Sample.Supervised Float [5, 7] [5, 1] :=
  { input := Tensor.ofFlatFn fun i => feature (5 * b + i.val / 7) (i.val % 7)
    target := Tensor.ofFlatFn fun i => plane (5 * b + i.val) }

/-- Window `w` of the sequence task: 24 values of a sine of period 12 from phase `w`, and at each
step the next value as the target. -/
def window (w : Nat) : Sample.Supervised Float [24, 1] [24, 1] :=
  let value (t : Nat) : Float := 0.5 * Float.sin (2 * 3.141592653589793 * (t + w).toFloat / 12)
  { input := Tensor.ofFlatFn fun i => value i.val
    target := Tensor.ofFlatFn fun i => value (i.val + 1) }

/-- The `mlp` trainer of the example, Adam on the mean squared error, on `device`. -/
def mlpTrainer (device : Backend.Device) :
    TorchLean.Trainer (MLP.inputShape) (MLP.outputShape) :=
  Trainer.create (MLP.model)
    { backend := .maintained device, optimizer := optim.adam { lr := 0.01 }, objective := .mse }

/-- The number of updates of the training. -/
def steps : Nat := 200

/-- Train `mlp` on the four batches of the plane, all four in every update. -/
def trainMLP (device : Backend.Device) (updates : Nat := steps) :
    IO (Learned (mlpTrainer device)) :=
  trainSession (mlpTrainer device) ((Array.range 4).map tabular) updates

/--
`lstm_regression` at seeded parameters, input and cotangent, against the same model in binary128
(`Harness.Sequence.checkModel`).

No roundoff theorem covers a whole recurrent model and the check derives no bound, so its
tolerances are empirical. The forward and the tape gradients must agree with binary128's within
`1e-14`, about 90 units of `2^-53`, and the largest error measured is `1.4e-16`. The binary128
central differences at `h = 2^-30` have a truncation error `h² |f'''| / 6`, under `1e-18` where
`|f'''| ≤ 6`, and a rounding error near `2^-113 / h ≈ 1e-25`. Their tolerance is `1e-18`, and the
largest measured is `5e-20`.
-/
def checkLSTM : IO Unit := do
  let model := nn.build 0 LSTMRegression.model
  let report ← checkModel (β := Wide) "lstm_regression" model (seededPack 1 0 model.stateShapes)
    (seededTensor [24, 1] 100) (seededTensor [24, 1] 200) (1 / 10 ^ 14) (1 / 10 ^ 14)
    (1 / 10 ^ 18) (step := 1 / 2 ^ 30)
  IO.println s!"  lstm_regression against binary128: passed ({report.describe})"

/--
Each model learns its task on the host, and every threshold is a tenth of the variance of the
targets, the mean squared error of the best constant prediction.

- `mlp` and `kan` fit the plane, whose twenty targets have variance `0.0359`: threshold `0.0035`.
  In 200 updates `mlp` reaches `3e-6` and `kan` `5e-4`.
- `lstm_regression` predicts the next value of a sine of amplitude `1/2` in four windows, variance
  `1/8`: threshold `0.0125`. It reaches `6e-4` in 200 updates.

The `mlp` CUDA check runs the same training on CUDA, from the same initial parameters, and compares
its losses with the host run's before the first update, after `cudaSteps` updates and after the
last. Both run in binary32 and differ only in the order of the CUDA reductions, which perturbs each
update by a few units in the last place, so the losses agree within `1e-3 · max 1 |host|`. The
`kan` and `lstm_regression` trainings run in binary64 (`Harness.Sequence.learn`), and their CUDA
checks compare the loss, the outputs and the parameters after `cudaSteps` updates within
`Harness.Sequence.cudaTolerance`; the largest gaps measured are `1.2e-16` and `4.8e-16`.
-/
def checks : List Check :=
  [ { name := "mlp training"
      run := do
        let mlp ← trainMLP .cpu
        expectLearned "mlp on a plane" mlp steps 0.0035
        pure [do expectSameRun "mlp" mlp (← trainMLP .cuda) 1e-3] }
  , { name := "kan training"
      run := do
        pure [← learn "kan on a plane" (nn.build 0 KAN.model) .mse ((Array.range 4).map tabular)
          0.0035] }
  , { name := "lstm_regression"
      run := do
        checkLSTM
        pure [← learn "lstm_regression on a sine" (nn.build 0 LSTMRegression.model) .mse
          ((Array.range 4).map window) 0.0125] } ]

end TorchLeanTest.Examples.Supervised

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CustomOp
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Data.Dataset

/-!
# Quickstart: Custom Operators

`custom_op` declares an elementwise operator from its formula on one scalar
(`TorchLean.NN.CustomOp`). This example declares softsign `x / (1 + |x|)` and a two-argument gate
`x * y + x` with hand-written partial derivatives, applies both to tensors, and trains a model that
uses them as layers.

Run:

- `scripts/lake.sh exe torchlean quickstart_custom_ops`
- `scripts/lake.sh -Kcuda=true exe torchlean quickstart_custom_ops --device cuda`

Flags: `--steps N`, `--seed S`, `--arithmetic`, `--device`, and `--show-backend`.
-/

@[expose] public section

namespace TorchLeanExamples.Quickstart.CustomOps
open TorchLean

/-- Command name used in diagnostics and by the top-level example runner. -/
def exeName : String := "quickstart_custom_ops"

/-- Softsign, `x / (1 + |x|)`. -/
custom_op softsign (x : α) : α := x / (1 + Algebraic.abs x)

/-- The gate `x * y + x`: the first argument scaled by one plus the second. On the tape, the
backward pass multiplies the output gradient by the declared partial derivatives. Nothing checks
them against the formula. -/
custom_op gate (x y : α) : α := x * y + x
where
  derivative x := y + 1
  derivative y := x

/-- Two linear branches combined by `gate`, then softsign and a linear read-out, `2 -> 8 -> 1`. -/
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![gate.layer (nn.linear 2 8) (nn.linear 2 8), softsign.layer, nn.linear 8 1]

/-- The regression target `x₁ x₂ + 0.5 x₁`. -/
def target (x : Tensor Float [2]) : Tensor Float [1] :=
  [x[0] * x[1] + 0.5 * x[0]]

/-- Twenty-five grid points in `[-1, 1]²` with their targets. -/
def dataset : Data.Dataset [2] [1] :=
  let axis : Tensor Float [5] := Tensor.linspace (-1.0) 1.0 5
  let inputs := Tensor.cartesianProd [5, 5] (axis, axis, ())
  Data.fromTensors inputs (Tensor.mapLeading [5 * 5] target inputs)

/-- Command-line help for the custom operator quickstart. -/
def usage : String :=
  String.intercalate "\n"
    [ "TorchLean custom operator quickstart"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean quickstart_custom_ops [--steps N] [--seed S]"
    , "    [--arithmetic native|ieee] [--device cpu|cuda]"
    , "    [--show-backend]"
    ]

/--
Entry point. It applies both operators to small `Float32` tensors on the selected device.
Softsign runs on the tape (`grad := true`), which also gives its derivative: the GPU kernel
language has no `abs`, so softsign has no CUDA kernel of its own. Then it trains the model with
Adam at learning rate `0.03` on the mean squared error for `--steps` steps (default 60), each
step on the batch of all 25 points, and prints the target and the prediction at a held-out point
before and after training.
-/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (seed, args) ← CLI.orThrow exeName <| CLI.takeSeed args
  let (steps, args) ← CLI.orThrow exeName <|
    CLI.takePositiveNatFlag args exeName "steps" 60
  let runtime ← Trainer.RunConfig.parseCommandLine exeName args

  IO.println s!"== Quickstart: custom operators (device={runtime.device.cliName}, seed={seed}, \
    steps={steps}) =="
  let x : Tensor Float32 [4] := [-2, -0.5, 0.5, 2]
  let y : Tensor Float32 [4] := [1, -1, 0.5, 0]
  let taped ← softsign.run x (device := runtime.device) (grad := true)
  IO.println s!"softsign x  = {reprStr taped.value}"
  IO.println s!"softsign' x = {reprStr (← taped.backward)}"
  IO.println s!"gate x y    = {reprStr (← gate.zipWith x y (device := runtime.device))}"

  let trainer := Trainer.create model
    { runtime with
        objective := .mse
        optimizer := optim.adam { lr := 0.03 }
        seed := seed }
  let heldout : Tensor Float [2] := [0.25, -0.75]
  IO.println s!"target(heldout)    = {reprStr (target heldout)}"
  let untrained ← trainer.predict heldout
  IO.println s!"untrained(heldout) = {reprStr untrained}"
  let trained ← trainer.train dataset { steps := steps, samplesPerStep := 25, logEvery := 20 }
  trained.printSummary
  trained.printPrediction "trained(heldout)" heldout

end TorchLeanExamples.Quickstart.CustomOps

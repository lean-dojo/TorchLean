/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session

/-!
# Training on one GPU while a second evaluates

A small regression network trains on the selected CUDA device. After every few steps its
parameters are copied to a second device with `ParamList.copyTo`, device to device, and a second
instance of the model, whose buffers are all on that device, computes the held-out loss of the
snapshot there on a thread of its own (`LibTorch.withDevice`) while training goes on.

The pieces are TorchLean's device rules: a buffer stays on the device it was made on, an operation
runs on the device of its buffers, and a thread makes new buffers on the device selected for it.

Run, with two CUDA devices visible:

- `scripts/lake.sh -Kcuda=true exe torchlean two_gpus`

With fewer than two devices the example says so and stops.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Supervised.TwoGPUs
open TorchLean

open TorchLean.LibTorch

/-- A two-layer network `2 -> 16 -> 1`. -/
def mlp : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 16, nn.op .tanh, nn.linear 16 1]

/-- Point `k < 529` of the `23 × 23` grid of `[-1, 1]²` with spacing `1 / 11`, row by row, with
the target `sin x₀ · x₁`. Its coordinates sum to an even multiple of `1 / 11` exactly when `k` is
even. -/
def point (k : ℕ) : Sample.Supervised Float [2] [1] :=
  let x (j : ℕ) : Float := (k / 23 ^ j % 23).toFloat / 11 - 1
  { input := Tensor.ofFn fun j => x j.val, target := Tensor.ofFn fun _ => Float.sin (x 0) * x 1 }

/-- Batch `b` of the training points, the 265 grid points of even index: sample `m = 16 * b + i` is
the point `2 * (37 * m % 265)`, so the batches go through all of them in a scattered order. -/
def batch (b : ℕ) : Array (Sample.Supervised Float [2] [1]) :=
  (Array.range 16).map fun i => point (2 * ((b * 16 + i) * 37 % 265))

/-- The held-out points: sixteen of the 264 grid points of odd index, which no batch holds, and
whose grid neighbours are all training points. -/
def heldout : Array (Sample.Supervised Float [2] [1]) :=
  (Array.range 16).map fun i => point (2 * (i * 37 % 264) + 1)

/-- Entry point: five rounds of twenty Adam steps on the first device, each round's starting
parameters evaluated on the second device meanwhile. -/
def main (_ : List String) : IO Unit := do
  if (← deviceCount) < 2 then
    IO.println "two_gpus: this example needs two visible CUDA devices"
    return
  let first ← currentDevice
  let second : UInt32 := if first == 0 then 1 else 0
  let network := nn.build 1 mlp
  let options : Session.Config := { backend := .maintained .cuda }
  let training ← Trainer.Runner.instantiate (indices := none) network .mse options (α := Float)
  let evaluation ← Trainer.Runner.instantiate (indices := none) network .mse options (α := Float)
  let parameters {α : Type} [TorchLean.Storage α] [Context α]
      (runner : Trainer.Runner α (indices := none) network) :=
    ScalarTrainer.state (Trainer.Runner.objectiveModule runner)
  let stepper ← training.stepper (optim.adam { lr := 0.02 })
  IO.println s!"== Training on CUDA device {first}, evaluating on CUDA device {second} =="
  for round in [0:5] do
    -- A snapshot: the evaluation model's parameters are copies on the second device.
    ParamList.copyTo second (parameters training) (parameters evaluation)
    let task ← IO.asTask (prio := .dedicated) <| withDevice second do
      let mut total := 0.0
      for sample in heldout do
        total := total + (← evaluation.loss sample (mode := .eval))
      pure (total / heldout.size.toFloat)
    -- Training goes on here while the snapshot is evaluated there.
    let mut loss := 0.0
    for b in [0:20] do
      loss ← stepper.step (batch := true) (loss := true) (batch (round * 20 + b))
    let evaluated ← IO.ofExcept (← IO.wait task)
    IO.println s!"steps {round * 20}-{round * 20 + 19}: training loss {loss}; held-out loss of \
      the parameters before them {evaluated}"
  IO.println s!"devices of the training parameters {← ParamList.devices (parameters training)}, \
    of the evaluation copies {← ParamList.devices (parameters evaluation)}"

end TorchLeanExamples.Models.Supervised.TwoGPUs

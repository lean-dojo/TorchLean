/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.Models.Classifier

/-!
# The classifier trained on CUDA

The trainer of `TorchLeanTest.Models.Classifier` on LibTorch's CUDA backend in binary64: 100
full-batch SGD steps at `lr = 0.5` from the same start give the CPU run's loss before every step
and after the last within `1e-12`, its trained state within `1e-10` and its predictions, and meet
the CPU test's thresholds. The two runs differ only in the summation order of the matrix products,
a rounding of about `1e-16` per step.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Classifier

open TorchLean
open TorchLeanTest.Models.Classifier
open TorchLeanTest.Harness.Gradient

/-- The run on CUDA matches the run on the CPU and learns the task. -/
def run : IO Unit := do
  let device ← train .cuda
  let host ← train .cpu
  for k in [0:100] do
    Harness.assertApprox s!"classifier loss before step {k}, CUDA vs CPU" device.updates[k]!
      host.updates[k]! 1e-12
  Harness.assertApprox "classifier trained loss, CUDA vs CPU" device.after host.after 1e-12
  assertPackApprox "classifier trained state, CUDA vs CPU" 1e-10 (← device.session.state)
    (← host.session.state) 0
  let (onDevice, onHost) := (← predictions device, ← predictions host)
  unless onDevice == onHost do
    throw <| IO.userError s!"classifier predictions on CUDA {onDevice}, on the CPU {onHost}"
  checkLearned " on CUDA" device
  IO.println "classifier (cuda): SGD training matches the CPU: ok"

end TorchLeanTest.CUDA.Classifier

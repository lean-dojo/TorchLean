/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Models.LinearRegression

/-!
# Linear regression on CUDA

`LinearRegression.objective` recorded on an eager session on LibTorch's CUDA backend, where `Float`
is float64. At the fixed model of `TorchLeanTest.Models.LinearRegression`, with `l1 = 0.2` and
`l2 = 0.1`, the objective and its gradients with respect to the weight, the bias, the input and the
target agree with a CPU session within `1e-12`, and the CPU session agrees with the typed graph that
`LinearRegression.objectiveGrad` runs within `1e-12`.

The least-squares and lasso trainings of that test then run with every gradient from the CUDA
session, the lasso's soft threshold applied on the host as `proximalStep` applies it: 300 steps at
`lr = 0.25` end within `1e-12` of `trainStep` and `proximalStep` on the CPU, and meet the CPU
test's thresholds. Each step contracts the error, so rounding differences between the device's sums
and the host's do not grow from step to step.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.LinearRegression
open Harness.Gradient (assertTensorApprox)

open TorchLean
open TorchLeanTest.Models.LinearRegression

/-- The objective at `model` with penalties `l1` and `l2`, and its gradients with respect to the
model, the input and the target, recorded on `session` after resetting its tape. -/
def objectiveOn (session : Session Float) (model : TorchLean.LinearRegression Float 3)
    (l1 l2 : Float) :
    IO (Float × TorchLean.LinearRegression Float 3 × Tensor Float [8, 3] × Tensor Float [8]) := do
  session.resetTape
  let weight ← session.input model.weight (requiresGrad := true)
  let bias ← session.input (Tensor.scalar model.bias) (requiresGrad := true)
  let x ← session.input input (requiresGrad := true)
  let y ← session.input target (requiresGrad := true)
  let l1 ← session.input (Tensor.scalar l1)
  let l2 ← session.input (Tensor.scalar l2)
  let value ← (TorchLean.LinearRegression.objective (m := SessionM Float) (α := Float)
    weight bias x y (some l1) (some l2)).run session
  let grads ← session.backwardDenseAll value (Tensor.scalar 1)
  let gradient : TorchLean.LinearRegression Float 3 :=
    { weight := ← Session.grad grads weight, bias := (← Session.grad grads bias).item }
  pure ((← session.getValue value).item, gradient, ← Session.grad grads x, ← Session.grad grads y)

/-- `steps` proximal-gradient steps at `lr = 0.25` from `model`, with the gradient of the mean
squared error from `session` and the soft threshold at `0.25 * l1` on the host; with `l1 = 0`, plain
gradient steps. -/
def descendOn (session : Session Float) (l1 : Float) (steps : Nat)
    (model : TorchLean.LinearRegression Float 3) : IO (TorchLean.LinearRegression Float 3) := do
  let mut model := model
  for _ in [0:steps] do
    let (_, gradient, _, _) ← objectiveOn session model 0 0
    let stepped := model.descend gradient 0.25
    model := if l1 == 0 then stepped else
      { stepped with
        weight := TorchLean.LinearRegression.lassoSoftThreshold stepped.weight (0.25 * l1) }
  pure model

/-- The objective and the gradients on CUDA match the CPU session, which matches the typed graph,
and the least-squares and lasso trainings on CUDA match the CPU's within `1e-12`. -/
def run : IO Unit := do
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  let (value, gradient, dInput, dTarget) ← objectiveOn cuda start 0.2 0.1
  let (value', gradient', dInput', dTarget') ← objectiveOn cpu start 0.2 0.1
  Harness.assertApprox "LinearRegression objective on CUDA" value value' 1e-12
  let close {s : Shape} (label : String) (x y : Tensor Float s) :=
    assertTensorApprox s!"LinearRegression {label}" x y (tol := 1e-12)
  close "weight gradient on CUDA" gradient.weight gradient'.weight
  Harness.assertApprox "LinearRegression bias gradient on CUDA" gradient.bias gradient'.bias 1e-12
  close "input gradient on CUDA" dInput dInput'
  close "target gradient on CUDA" dTarget dTarget'
  let (graphValue, graphGradient) ← start.objectiveGrad input target 0.2 0.1
  Harness.assertApprox "LinearRegression objective, CPU session vs graph" value' graphValue.item
    1e-12
  close "weight gradient, CPU session vs graph" gradient'.weight graphGradient.weight
  Harness.assertApprox "LinearRegression bias gradient, CPU session vs graph" gradient'.bias
    graphGradient.bias 1e-12
  let trainings : List (String × Float × Float × TorchLean.LinearRegression Float 3) :=
    [("least squares", 0, olsMSE, olsFit), ("lasso", 0.2, lassoObjective, lassoFit)]
  for (label, l1, floor, fit) in trainings do
    let onDevice ← descendOn cuda l1 300 start
    let (initial, onHost) ← descend label
      (if l1 == 0 then (·.trainStep input target 0.25) else (·.proximalStep input target 0.25 l1))
      300 start
    close s!"{label} weight, CUDA vs CPU training" onDevice.weight onHost.weight
    Harness.assertApprox s!"LinearRegression {label} bias, CUDA vs CPU training" onDevice.bias
      onHost.bias 1e-12
    assertTrained s!"{label} on CUDA" initial (onDevice.loss input target l1).item floor onDevice
      fit
  IO.println "linear regression (cuda): gradients and training match the CPU: ok"

end TorchLeanTest.CUDA.LinearRegression

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Models.LogisticRegression

/-!
# Logistic regression on CUDA

`LogisticRegression.objective` recorded on an eager session on LibTorch's CUDA backend, where
`Float` is float64. At the fixed model of `TorchLeanTest.Models.LogisticRegression`, the summed
loss and its gradients with respect to the weight, the bias, the input and the target agree
with a CPU session within `1e-12`, and the CPU session agrees with the typed graph that
`LogisticRegression.objectiveGrad` runs within `1e-12`.

At infinite and NaN logits, the loss and the VJP of `Op.binaryCrossEntropyWithLogits` on a CPU and
a CUDA session are the limits that the CPU test states: `0` and slope `0` for a correct infinite
logit, `+∞` for a wrong one or a soft target, and NaN for a NaN logit.

The training of that test then runs with every gradient from the CUDA session: 300 steps at
`lr = 0.5` from zero end within `1e-12` of `LogisticRegression.fit` on the CPU, and meet the CPU
test's thresholds. The steps converge to the maximum-likelihood fit, so rounding differences between
the device's exponentials and the host's do not grow from step to step.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.LogisticRegression
open Harness.Gradient (assertTensorApprox)

open TorchLean
open TorchLeanTest.Models.LogisticRegression
open TorchLeanTest.Harness (expectOk)

/-- The summed loss at `model` and its gradients with respect to the model, the input and the
target, recorded on `session` after resetting its tape. -/
def objectiveOn (session : Session Float) (model : TorchLean.LogisticRegression 2 Float) :
    IO (Float × TorchLean.LogisticRegression 2 Float × Tensor Float [12, 2] × Tensor Float [12]) :=
  do
  session.resetTape
  let weight ← session.input model.weight (requiresGrad := true)
  let bias ← session.input (Tensor.scalar model.bias) (requiresGrad := true)
  let x ← session.input input (requiresGrad := true)
  let y ← session.input target (requiresGrad := true)
  let value ← (TorchLean.LogisticRegression.objective (m := SessionM Float) (α := Float)
    weight bias x y).run session
  let grads ← session.backwardDenseAll value (Tensor.scalar 1)
  let gradient : TorchLean.LogisticRegression 2 Float :=
    { weight := ← Session.grad grads weight, bias := (← Session.grad grads bias).item }
  pure ((← session.getValue value).item, gradient, ← Session.grad grads x, ← Session.grad grads y)

/-- `steps` gradient steps at `lr = 0.5` from the zero model, with every gradient from
`session`. -/
def fitOn (session : Session Float) (steps : Nat) : IO (TorchLean.LogisticRegression 2 Float) := do
  let mut model : TorchLean.LogisticRegression 2 Float := { weight := [0, 0], bias := 0 }
  for _ in [0:steps] do
    let (_, gradient, _, _) ← objectiveOn session model
    model := model.descend gradient 0.5
  pure model

/-- `Op.binaryCrossEntropyWithLogits` at `endpointLogits` and `endpointTargets` on an eager session
on `device`, and its VJP at a unit cotangent in the logits and the targets. -/
def endpointsOn (device : Backend.Device) :
    IO (Tensor Float [6] × Tensor Float [6] × Tensor Float [6]) := do
  let sess ← Session.create (α := Float) { backend := .maintained device }
  let logits ← sess.input endpointLogits (name := some "logits") (requiresGrad := true)
  let targets ← sess.input endpointTargets (name := some "targets") (requiresGrad := true)
  let losses ← (Ops.apply (m := SessionM Float) (α := Float)
    (.binaryCrossEntropyWithLogits (s := [6])) (logits, targets, ())).run sess
  let grads ← sess.backwardDenseAll losses (Tensor.ofFlatFn fun _ => 1)
  pure (← sess.getValue losses, ← Session.grad grads logits, ← Session.grad grads targets)

/-- On the CPU and on CUDA, the loss and the VJP of `Op.binaryCrossEntropyWithLogits` at infinite
and NaN logits are the limits of `TorchLeanTest.Models.LogisticRegression.checkEndpoints`. -/
def checkEndpointSessions (devices : List Backend.Device) : IO Unit := do
  for device in devices do
    let (loss, logitSlope, targetSlope) ← endpointsOn device
    assertWords s!"binaryCrossEntropyWithLogits on {repr device}" loss endpointLoss
    assertWords s!"binaryCrossEntropyWithLogits logit VJP on {repr device}" logitSlope
      endpointLogitSlope
    assertWords s!"binaryCrossEntropyWithLogits target VJP on {repr device}" targetSlope
      endpointTargetSlope

/-- The loss and the gradients on CUDA match the CPU session, which matches the typed graph, and the
training on CUDA matches `fit` on the CPU within `1e-12`. -/
def run : IO Unit := do
  checkEndpointSessions [.cpu, .cuda]
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  let (value, gradient, dInput, dTarget) ← objectiveOn cuda start
  let (value', gradient', dInput', dTarget') ← objectiveOn cpu start
  Harness.assertApprox "LogisticRegression loss on CUDA" value value' 1e-12
  let close {s : Shape} (label : String) (x y : Tensor Float s) :=
    assertTensorApprox s!"LogisticRegression {label}" x y (tol := 1e-12)
  close "weight gradient on CUDA" gradient.weight gradient'.weight
  Harness.assertApprox "LogisticRegression bias gradient on CUDA" gradient.bias
    gradient'.bias 1e-12
  close "input gradient on CUDA" dInput dInput'
  close "target gradient on CUDA" dTarget dTarget'
  let (graphValue, graphGradient) ← start.objectiveGrad input target
  Harness.assertApprox "LogisticRegression loss, CPU session vs graph" value' graphValue.item 1e-12
  close "weight gradient, CPU session vs graph" gradient'.weight graphGradient.weight
  Harness.assertApprox "LogisticRegression bias gradient, CPU session vs graph"
    gradient'.bias graphGradient.bias 1e-12
  let onDevice ← fitOn cuda 300
  let onHost ← expectOk "fit" (← TorchLean.LogisticRegression.fit input target 0.5 300)
  close "weight, CUDA vs CPU training" onDevice.weight onHost.weight
  Harness.assertApprox "LogisticRegression bias, CUDA vs CPU training" onDevice.bias
    onHost.bias 1e-12
  let final := (onDevice.loss input target).item
  unless final < initialLoss / 2 && final < mleLoss + 1e-9 do
    throw <| IO.userError s!"fit on CUDA: loss {final} is not within 1e-9 of {mleLoss}"
  Harness.assertApprox "accuracy of the fit on CUDA" (accuracy onDevice input target) (10 / 12) 0
  IO.println "logistic regression (cuda): gradients and training match the CPU: ok"

end TorchLeanTest.CUDA.LogisticRegression

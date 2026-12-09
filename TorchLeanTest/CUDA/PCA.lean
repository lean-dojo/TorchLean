/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Models.PCA

/-!
# PCA on CUDA

`PCA.squaredError` recorded on an eager session on LibTorch's CUDA backend, where `Float` is
float64. At the fixed model of `TorchLeanTest.Models.PCA`, the error and its gradients with respect
to the components, the mean and the input agree with a CPU session within `1e-12`, and the CPU
session agrees with the typed graph within `1e-12`.

The descent of that test then runs with every gradient from the CUDA session, the ten rows' errors
summed on the tape: 300 steps at `lr = 0.02` end within `1e-12` of the descent on the typed graph
in the loss and within `1e-9` in the component, and meet the CPU test's thresholds. The steps
contract towards minus the leading component, so the rounding differences of the two summation
orders do not grow from step to step.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.PCA
open Harness.Gradient (assertTensorApprox)

open TorchLean
open TorchLeanTest.Models.PCA

/-- The error of `fixed` at the first row and its gradients with respect to the components, the
mean and the input, recorded on `session` after resetting its tape. -/
def errorOn (session : Session Float) :
    IO (Float × Tensor Float [2, 3] × Tensor Float [3] × Tensor Float [3]) := do
  session.resetTape
  let components ← session.input fixed.components (requiresGrad := true)
  let mean ← session.input fixed.mean (requiresGrad := true)
  let x ← session.input (Tensor.unstack input 0) (requiresGrad := true)
  let value ← (TorchLean.PCA.squaredError (m := SessionM Float) (α := Float)
    components mean x).run session
  let grads ← session.backwardDenseAll value (Tensor.scalar 1)
  pure ((← session.getValue value).item, ← Session.grad grads components,
    ← Session.grad grads mean, ← Session.grad grads x)

/-- The mean error of one component over the rows at the data mean, and its gradient with respect
to the component, with the rows' errors summed on `session`'s tape. -/
def descentGradientOn (session : Session Float) (component : Tensor Float [1, 3]) :
    IO (Float × Tensor Float [1, 3]) := do
  session.resetTape
  let c ← session.input component (requiresGrad := true)
  let μ ← session.input TorchLeanTest.Models.PCA.mean (requiresGrad := false)
  let mut total ← session.input (Tensor.scalar (0 : Float)) (requiresGrad := false)
  for row in rows do
    let x ← session.input row (requiresGrad := false)
    let error ← (TorchLean.PCA.squaredError (m := SessionM Float) (α := Float) c μ x).run session
    total ← (Ops.apply (m := SessionM Float) (α := Float) .add (total, error, ())).run session
  let grads ← session.backwardDenseAll total (Tensor.scalar 1)
  pure ((← session.getValue total).item / 10, Tensor.scale (← Session.grad grads c) (1 / 10))

/-- `steps` steps at `lr = 0.02` from `descentStart` with every gradient from `session`, with the
loss before each step and after the last. -/
def descendOn (session : Session Float) (steps : Nat) :
    IO (Array Float × Tensor Float [1, 3]) := do
  let mut component := descentStart
  let mut losses := #[]
  for _ in [0:steps] do
    let (loss, gradient) ← descentGradientOn session component
    losses := losses.push loss
    component := component - Tensor.scale gradient 0.02
  losses := losses.push (← descentGradientOn session component).1
  pure (losses, component)

/-- The error and the gradients on CUDA match the CPU session, which matches the typed graph, and
the descent on CUDA matches the descent on the graph. -/
def run : IO Unit := do
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  let (value, dComponents, dMean, dInput) ← errorOn cuda
  let (value', dComponents', dMean', dInput') ← errorOn cpu
  let close {s : Shape} (label : String) (x y : Tensor Float s) :=
    assertTensorApprox s!"PCA {label}" x y (tol := 1e-12)
  Harness.assertApprox "PCA error on CUDA" value value' 1e-12
  close "components gradient on CUDA" dComponents dComponents'
  close "mean gradient on CUDA" dMean dMean'
  close "input gradient on CUDA" dInput dInput'
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.PCA.parameterShapes 3 2) (inputShapes := [[3]])
    (TorchLean.PCA.squaredErrorProgram 3 2)
  let (gradients, graphValue) ← IO.ofExcept (graph.vjpChecked arguments () (Tensor.scalar 1))
  let .cons graphComponents (.cons graphMean (.cons graphInput .nil)) := gradients
  Harness.assertApprox "PCA error, CPU session vs graph" value' graphValue.item 1e-12
  close "components gradient, CPU session vs graph" dComponents' graphComponents
  close "mean gradient, CPU session vs graph" dMean' graphMean
  close "input gradient, CPU session vs graph" dInput' graphInput
  let (deviceLosses, onDevice) ← descendOn cuda 300
  let (hostLosses, onHost) ← descend 300
  let (initial, final) := (deviceLosses[0]!, deviceLosses.back!)
  Harness.assertApprox "PCA descent loss, CUDA vs graph" final hostLosses.back! 1e-12
  close "descent, CUDA vs graph" onDevice onHost
  unless final < initial / 2 && final < 0.14 && final < descentOptimum + 1e-12 do
    throw <| IO.userError s!"PCA descent on CUDA: loss {final} from {initial}"
  for i in [0:300] do
    unless deviceLosses[i + 1]! ≤ deviceLosses[i]! + 1e-14 do
      throw <| IO.userError s!"PCA descent on CUDA: step {i} raised the loss"
  assertTensorApprox "PCA descent on CUDA vs minus the leading component" (-onDevice)
    ((Tensor.unstack components 0).reshape [1, 3]) (tol := 1e-9)
  IO.println "pca (cuda): gradients and descent match the CPU: ok"

end TorchLeanTest.CUDA.PCA

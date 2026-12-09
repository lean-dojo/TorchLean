/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLeanTest.Harness.CUDA
public import TorchLeanTest.Models.SVM

/-!
# Support vector machines on CUDA

`SVM.Linear.objective` and `SVM.KernelMachine.objective` recorded on an eager session on LibTorch's
CUDA backend, where `Float` is float64. At the fixed models of `TorchLeanTest.Models.SVM`, each
objective and its subgradients with respect to all five arguments agree with a CPU session within
`1e-12`, and the CPU session agrees with the typed graph within `1e-12`.

The trainings of that test then run with every subgradient from the CUDA session: 300 steps of the
linear SVM at `lr = 0.3`, of the RBF machine at `lr = 0.3` and of the polynomial machine at
`lr = 0.01` end within `1e-12` of `SVM.fit` and `KernelMachine.fit` on the CPU, and meet the CPU
test's thresholds. The subgradient changes only where a margin crosses `1`, which NumPy's runs keep
at least `1e-5` away, and between crossings a step multiplies a difference of parameters by
`I - lr λ K`, whose eigenvalues lie in `(0, 1]`, so rounding differences do not grow.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.SVM
open Harness.Gradient (assertTensorApprox)

open TorchLean
open TorchLeanTest.Models.SVM
open TorchLeanTest.Harness (expectOk)

/-- The linear objective at `model` on the data of `TorchLeanTest.Models.SVM` and its gradients
with respect to all five arguments, recorded on `session` after resetting its tape. -/
def linearOn (session : Session Float) (model : TorchLean.SVM.Linear 2 Float) :
    IO (Float × TensorPack Float linearShapes) := do
  session.resetTape
  let weight ← session.input model.weight (requiresGrad := true)
  let bias ← session.input (Tensor.scalar model.bias) (requiresGrad := true)
  let x ← session.input input (requiresGrad := true)
  let y ← session.input target (requiresGrad := true)
  let l ← session.input (Tensor.scalar lambda) (requiresGrad := true)
  let value ← (TorchLean.SVM.Linear.objective (m := SessionM Float) (α := Float)
    weight bias x y l).run session
  let grads ← session.backwardDenseAll value (Tensor.scalar 1)
  pure ((← session.getValue value).item,
    .cons (← Session.grad grads weight) <| .cons (← Session.grad grads bias) <|
      .cons (← Session.grad grads x) <| .cons (← Session.grad grads y) <|
      .cons (← Session.grad grads l) .nil)

/-- The kernel machine's objective at `coefficients` and `bias` on the Gram matrix `k` of the
XOR data and its gradients with respect to all five arguments, recorded on `session` after
resetting its tape. -/
def machineOn (session : Session Float) (k : Tensor Float [12, 12])
    (coefficients : Tensor Float [12]) (bias : Float) :
    IO (Float × TensorPack Float machineShapes) := do
  session.resetTape
  let a ← session.input coefficients (requiresGrad := true)
  let b ← session.input (Tensor.scalar bias) (requiresGrad := true)
  let k ← session.input k (requiresGrad := true)
  let y ← session.input labels (requiresGrad := true)
  let l ← session.input (Tensor.scalar machineLambda) (requiresGrad := true)
  let value ← (TorchLean.SVM.KernelMachine.objective (m := SessionM Float) (α := Float)
    a b k y l).run session
  let grads ← session.backwardDenseAll value (Tensor.scalar 1)
  pure ((← session.getValue value).item,
    .cons (← Session.grad grads a) <| .cons (← Session.grad grads b) <|
      .cons (← Session.grad grads k) <| .cons (← Session.grad grads y) <|
      .cons (← Session.grad grads l) .nil)

/-- 300 subgradient steps of the linear SVM at `lr = 0.3` from zero, with every subgradient from
`session`. -/
def fitLinearOn (session : Session Float) : IO (TorchLean.SVM.Linear 2 Float) := do
  let mut model : TorchLean.SVM.Linear 2 Float := { weight := [0, 0], bias := 0 }
  for _ in [0:300] do
    let (_, .cons weight (.cons bias _)) ← linearOn session model
    model := { weight := model.weight - Tensor.scale weight 0.3
               bias := model.bias - 0.3 * bias.item }
  pure model

/-- 300 subgradient steps of the kernel machine on the Gram matrix of `kernel` at `lr` from zero,
with every subgradient from `session`. -/
def fitMachineOn (session : Session Float) (kernel : Tensor Float [2] → Tensor Float [2] → Float)
    (lr : Float) : IO (TorchLean.SVM.KernelMachine 12 2 Float) := do
  let k := TorchLean.SVM.Kernel.gram kernel points points
  let mut model : TorchLean.SVM.KernelMachine 12 2 Float :=
    { kernel, support := points, coefficients := Tensor.ofFlatFn fun _ => 0, bias := 0 }
  for _ in [0:300] do
    let (_, .cons a (.cons b _)) ← machineOn session k model.coefficients model.bias
    model := { model with coefficients := model.coefficients - Tensor.scale a lr
                          bias := model.bias - lr * b.item }
  pure model

/-- Both objectives and their gradients on CUDA match the CPU session, which matches the typed
graph, and the three trainings on CUDA match `SVM.fit` and `KernelMachine.fit` on the CPU within
`1e-12`. -/
def run : IO Unit := do
  let cuda ← Session.create (α := Float) { backend := .maintained .cuda }
  let cpu ← Session.create (α := Float) { backend := .maintained .cpu }
  let close {s : Shape} (label : String) (x y : Tensor Float s) :=
    assertTensorApprox s!"SVM {label}" x y (tol := 1e-12)
  let (value, gradients) ← linearOn cuda start
  let (value', gradients') ← linearOn cpu start
  Harness.assertApprox "SVM.Linear objective on CUDA" value value' 1e-12
  Harness.Gradient.assertPackApprox "SVM.Linear gradient on CUDA" 1e-12 gradients gradients' 0
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 2)
    (inputShapes := TorchLean.SVM.Linear.inputShapes 10 2)
    (TorchLean.SVM.Linear.objectiveProgram 10 2)
  let (graphGradients, graphValue) ←
    IO.ofExcept (graph.vjpChecked linearArguments () (Tensor.scalar 1))
  Harness.assertApprox "SVM.Linear objective, CPU session vs graph" value' graphValue.item 1e-12
  Harness.Gradient.assertPackApprox "SVM.Linear gradient, CPU session vs graph" 1e-12 gradients'
    graphGradients 0
  let (value, gradients) ← machineOn cuda gram machine.coefficients machine.bias
  let (value', gradients') ← machineOn cpu gram machine.coefficients machine.bias
  Harness.assertApprox "SVM.KernelMachine objective on CUDA" value value' 1e-12
  Harness.Gradient.assertPackApprox "SVM.KernelMachine gradient on CUDA" 1e-12 gradients
    gradients' 0
  let graph ← Program.lowerToTypedGraph (α := Float)
    (paramShapes := TorchLean.LinearRegression.parameterShapes 12)
    (inputShapes := TorchLean.SVM.KernelMachine.inputShapes 12)
    (TorchLean.SVM.KernelMachine.objectiveProgram 12)
  let (graphGradients, graphValue) ←
    IO.ofExcept (graph.vjpChecked machineArguments () (Tensor.scalar 1))
  Harness.assertApprox "SVM.KernelMachine objective, CPU session vs graph" value'
    graphValue.item 1e-12
  Harness.Gradient.assertPackApprox "SVM.KernelMachine gradient, CPU session vs graph" 1e-12
    gradients' graphGradients 0
  let onDevice ← fitLinearOn cuda
  let onHost ← expectOk "SVM.fit" (← TorchLean.SVM.fit input target 0.3 lambda 300)
  close "weight, CUDA vs CPU training" onDevice.weight onHost.hyperplane.weight
  Harness.assertApprox "SVM bias, CUDA vs CPU training" onDevice.bias onHost.hyperplane.bias
    1e-12
  assertTrained "SVM training on CUDA" (onDevice.loss input target lambda).item svcObjective 1e-3
  let deviceModel : TorchLean.SVM 2 10 Float :=
    { onHost with hyperplane := onDevice }
  Harness.assertApprox "accuracy of the training on CUDA" (accuracy (deviceModel.predict input)
    target) 1 0
  for (label, kernel, lr, floor) in machineTrainings do
    let onDevice ← fitMachineOn cuda kernel lr
    let onHost ← expectOk s!"{label} KernelMachine.fit"
      (← TorchLean.SVM.KernelMachine.fit kernel points labels lr machineLambda 300)
    close s!"{label} coefficients, CUDA vs CPU training" onDevice.coefficients onHost.coefficients
    Harness.assertApprox s!"SVM {label} bias, CUDA vs CPU training" onDevice.bias onHost.bias
      1e-12
    assertTrained s!"{label} machine training on CUDA" (onDevice.loss labels machineLambda).item
      floor 5e-3
    Harness.assertApprox s!"accuracy of the {label} machine on CUDA"
      (accuracy (onDevice.predict points) labels) 1 0
  IO.println "svm (cuda): gradients and training match the CPU: ok"

end TorchLeanTest.CUDA.SVM

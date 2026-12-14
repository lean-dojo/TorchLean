/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Differential
public import TorchLean.NN.Builder
public import TorchLean.NN.Module.Instantiation
public import TorchLean.NN.Optimizer
public import TorchLean.Tensor.Operations

/-!
# Training a physics-informed neural field

Solve `u''(x) = -2` on `[-1, 1]`, with `u(-1) = u(1) = 0`. The exact solution is `1 - x²`, and
training sees only the equation and the boundary conditions. A tanh MLP with one hidden layer of
width 8 represents the field. The objective is half the mean squared equation residual at five
collocation points plus half the mean squared boundary residual, one program (`objective`): the
field's second derivative at the collocation points comes from `autograd.Model.jetRef`, which
records it as operations of whatever interpreter runs the program. `nn.ObjectiveModule` runs it on
an eager session and differentiates the residual to every parameter by its ordinary reverse pass,
on the CPU, or on the GPU with `--device cuda`, and plain SGD updates the state.

The example follows the residual method of Raissi, Perdikaris, and Karniadakis, "Physics-informed
neural networks", Journal of Computational Physics 378 (2019), 686–707, at a small scale. The
residuals it prints are measured at the sample points only.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Operators.PINNPoisson
open TorchLean

open Activation.Kind
open Activation.Kind (tanh)

/--
A smooth neural field on one point. Tanh activations give it the nonzero second derivatives that
the equation residual needs.
-/
def model : nn.Sequential [1] [1] :=
  nn.build 7 (nn.mlp 1 1 { hiddenWidths := [8], activation := tanh })

/-- The same field on a batch of `n` points, with the state shapes and initial state of `model`. -/
def field (n : Nat) : nn.Sequential [n, 1] [n, 1] :=
  nn.build 7 (nn.mlp 1 1 { hiddenWidths := [8], activation := tanh } [n])

/-- The state shapes of the field. -/
abbrev stateShapes : List Shape := nn.Sequential.stateShapes model

/-- The batched field has the state shapes of `model`. -/
theorem field_stateShapes (n : Nat) : nn.Sequential.stateShapes (field n) = stateShapes := rfl

/-- The equation is imposed at five interior collocation points. -/
def collocation : Tensor ℚ [5, 1] := [[-0.8], [-0.4], [0], [0.4], [0.8]]

/-- The field is zero at the two endpoints. -/
def boundary : Tensor ℚ [2, 1] := [[-1], [1]]

/-- The inputs of the objective, the collocation and boundary points, in the scalar `α`. -/
def inputs {α : Type} [Storage α] [Context α] : TensorPack α [[5, 1], [2, 1]] :=
  .cons (collocation.map fun (q : ℚ) => (q : α)) (.cons (boundary.map fun (q : ℚ) => (q : α)) .nil)

/--
The residual objective `Σᵢ rᵢ² / 10 + Σⱼ bⱼ² / 4`, over the equation residuals `rᵢ = u''(xᵢ) + 2` at
the five collocation points and the boundary values `bⱼ = u(±1)`, as one program in any scalar
and interpreter: `u''` is the last coefficient of `autograd.Model.jetRef` along the direction one at
every point, so the interpreter that runs the program also differentiates the residual.
-/
def objective : ObjectiveDef Unit stateShapes [[5, 1], [2, 1]] where
  init := nn.Sequential.init model
  loss := fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := Ops.Ref (m := m) (α := α)) (ss := stateShapes ++ [[5, 1], [2, 1]])
      (β := m (Ops.Ref (m := m) (α := α) [])) fun args => do
    let (state, points) := Pack.split (F := Ops.Ref (m := m) (α := α)) (ss₁ := stateShapes)
      (ss₂ := [[5, 1], [2, 1]]) args
    let along ← Ops.const (m := m) (α := α) (Tensor.full [5, 1] 1)
    let jet ← autograd.Model.jetRef (field 5) (state.cast (field_stateShapes 5).symm) points.head
      [along, along]
    let edges ← nn.Sequential.forwardState (field 2) .eval (state.cast (field_stateShapes 2).symm)
      points.tail.head
    let some second := jet.back?
      | do
          Ops.fail (m := m) (α := α) "pinn: the jet has no coefficients"
          Ops.const (m := m) (α := α) (Tensor.zeros [])
    let two ← Ops.const (m := m) (α := α) (Tensor.full [5, 1] 2)
    let residual ← Ops.apply (m := m) (α := α) (.add (s := [5, 1])) (second, two, ())
    let squares ← nn.functional.square (m := m) (α := α) residual
    let equation ← nn.functional.mean (m := m) (α := α) squares
    let edgeSquares ← nn.functional.square (m := m) (α := α) edges
    let edge ← nn.functional.mean (m := m) (α := α) edgeSquares
    let total ← Ops.apply (m := m) (α := α) (.add (s := [])) (equation, edge, ())
    let half ← Ops.const (m := m) (α := α) (Tensor.full [] ((1 / 2 : ℚ) : α))
    Ops.apply (m := m) (α := α) (.mul (s := [])) (half, total, ())

/--
`steps` SGD updates at learning rate `rate` from the initial state, on `device`, in binary64.
`report` receives the number of each update and the objective before it.
-/
def fit (steps : Nat) (rate : Float := 0.01) (device : Backend.Device := .cpu)
    (report : Nat → Float → IO Unit := fun _ _ => pure ()) :
    IO (TensorPack Float stateShapes) := do
  let module ← nn.ObjectiveModule.instantiate objective { backend := .maintained device } Float
    (initialState? := some (nn.initialState model))
  let opt := optim.Optimizer.sgd (α := Float) (paramShapes := stateShapes) { lr := rate }
  let mut st ← module.initOptimizer opt
  for step in [:steps] do
    let (next, loss) ← module.step opt st inputs .nil (loss := true)
    st := next
    unless loss.item.isFinite do throw <| IO.userError "PINN objective became nonfinite"
    report (step + 1) loss.item
  module.state

/-- The objective at `state` on `device`, in binary64. -/
def objectiveAt (state : TensorPack Float stateShapes) (device : Backend.Device := .cpu) :
    IO Float := do
  let module ← nn.ObjectiveModule.instantiate objective { backend := .maintained device } Float
    (initialState? := some state)
  pure (← ScalarTrainer.loss module inputs .nil).item

/--
Fit the equation and boundary conditions with SGD at learning rate `0.01` on `device`, then print
the prediction against the exact solution `1 - x²` at seven points.
-/
def train (steps : Nat := 1500) (device : Backend.Device := .cpu) : IO Unit := do
  IO.println s!"initial residual objective: {← objectiveAt (nn.initialState model) device}"
  let state ← fit steps (device := device) (report := fun step loss =>
    if step % 50 == 0 then IO.println s!"step {step}: {loss}" else pure ())
  IO.println s!"final residual objective: {← objectiveAt state device}"
  let points : Tensor Float [7, 1] := [[-1], [-0.75], [-0.25], [0], [0.25], [0.75], [1]]
  for i in List.finRange 7 do
    let input := points[i]
    let x := input[0]
    let output ← IO.ofExcept (model.functionalCall state input)
    IO.println s!"x={x}: prediction={output[0]}, exact={1 - x*x}"

/-- The usage line. -/
def usage : String := "usage: torchlean pinn [steps] [--device cpu|cuda]"

/-- Run with the default 1500 steps, or with the step count given, on the CPU or with
`--device cuda` on the GPU. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let rec parse : List String → Nat → Backend.Device → Except String (Nat × Backend.Device)
    | [], steps, device => .ok (steps, device)
    | "--device" :: "cpu" :: rest, steps, _ => parse rest steps .cpu
    | "--device" :: "cuda" :: rest, steps, _ => parse rest steps .cuda
    | count :: rest, _, device => match count.toNat? with
      | some steps => parse rest steps device
      | none => .error usage
  match parse args 1500 .cpu with
  | .ok (steps, device) => train steps device
  | .error message => throw <| IO.userError message

end TorchLeanExamples.Models.Operators.PINNPoisson

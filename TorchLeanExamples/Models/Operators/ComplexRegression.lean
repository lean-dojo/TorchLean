/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Complex
public import TorchLean.NN.Checkpoint
public import TorchLean.NN.Sequential.Training
public import TorchLean.NN.Builder

/-!
# Learning a complex affine map from a real loss

Fit `z ↦ (2-i)*z + (1/2+3i/4)` at four points on the unit circle. The model, parameters,
predictions and checkpoint are complex, and only the squared-residual objective is real.
`autograd.Complex.grad` differentiates both coordinates of every parameter, and `nn.sgdStep`
updates them together. The gradient comes from the coordinate-forward reference algorithm, two
dual-number passes per complex parameter entry, which is cheap for a model this small. The
objective and the predictions evaluate the model with the pure interpreter
(`nn.Sequential.forwardState` under `Ops Id`), which defines what the model computes, so the
objective is an ordinary pure function that `grad` can differentiate. `fit` first checks the
layer configuration with `nn.Sequential.validate`.
-/

@[expose] public section

namespace TorchLeanExamples.Models.Operators.ComplexRegression
open TorchLean

/-- An ordinary linear builder, evaluated with complex scalar arithmetic. -/
def affine : nn.Sequential [1] [1] := nn.build 0 (nn.linear 1 1)

/-- `target% z` is the map `z ↦ (2-i)*z + (1/2+3i/4)` that the model learns. It is a macro and not
a definition: `objective`'s exposed body reads it, and an exposed body cannot read a private
definition. -/
local macro "target% " z:term:max : term =>
  `((⟨2, -1⟩ : ComplexScalar _) * $z + ⟨1 / 2, 3 / 4⟩)

/-- Half the mean squared complex residual, returned in the real component type. -/
def objective {α : Type} [Storage α] [Context α] [InverseTrig α]
    (state : TensorPack (ComplexScalar α) (nn.Sequential.stateShapes affine)) : α :=
  let inputs : Array (ComplexScalar α) := #[⟨1, 0⟩, ⟨0, 1⟩, ⟨-1, 0⟩, ⟨0, -1⟩]
  inputs.foldl (init := 0) fun loss z =>
    let prediction : Tensor (ComplexScalar α) [1] :=
      nn.Sequential.forwardState (m := Id) affine .eval state (Tensor.full [1] z)
    let residual := prediction[0] - target% z
    loss + residual.normSq / 8

/-- The prediction of `affine` at `z` with the parameters `state`. -/
def predict {α : Type} [Storage α] [Context α] [InverseTrig α]
    (state : TensorPack (ComplexScalar α) (nn.Sequential.stateShapes affine))
    (z : ComplexScalar α) : ComplexScalar α :=
  let prediction : Tensor (ComplexScalar α) [1] :=
    nn.Sequential.forwardState (m := Id) affine .eval state (Tensor.full [1] z)
  prediction[0]

/-- `steps` SGD updates of both complex components from zero at the real learning rate `rate`. -/
def fit {α : Type} [Storage α] [Context α] [InverseTrig α] (rate : α) (steps : Nat) :
    IO (TensorPack (ComplexScalar α) (nn.Sequential.stateShapes affine)) := do
  IO.ofExcept (nn.Sequential.validate affine)
  let mut state : TensorPack (ComplexScalar α) (nn.Sequential.stateShapes affine) := .fill 0
  for _ in [:steps] do
    let gradient := autograd.Complex.grad objective state
    state ← IO.ofExcept (nn.sgdStep affine (TorchLean.ComplexScalar.ofReal rate) state gradient)
  pure state

/--
Train both complex components from zero with `fit` in binary32, then print the fit and the
prediction at the held-out input `2 + 3i`.

Given a checkpoint path, the final state is saved there.
-/
def train (steps : Nat) (checkpoint : Option System.FilePath) : IO Unit := do
  let initial : TensorPack (ComplexScalar Float32) (nn.Sequential.stateShapes affine) := .fill 0
  IO.println s!"initial real objective: {objective initial}"
  let state ← fit (0.2 : Float32) steps
  IO.println s!"final real objective: {objective state}"
  let weight :=
    ((state.get ⟨0, by decide⟩).reshape [1] (by decide)).getScalar ⟨0, by decide⟩
  IO.println s!"weight: {weight}"
  IO.println s!"bias: {(state.get ⟨1, by decide⟩).getScalar ⟨0, by decide⟩}"
  let probe : ComplexScalar Float32 := ⟨2, 3⟩
  IO.println s!"held-out input {probe}: {predict state probe}"
  IO.println s!"expected: {target% probe}"
  if let some path := checkpoint then
    Checkpoint.State.save state path
    IO.println s!"saved both components: {path}"

/-- Run with `--steps N` (default 50) and an optional `--save-checkpoint PATH`. -/
def main (args : List String) : IO Unit := do
  let exeName := "complex_regression"
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println "usage: torchlean complex_regression [--steps N] [--save-checkpoint PATH]"
    return
  let (steps, args) ← CLI.orThrow exeName <| CLI.takeNatFlag args "steps" (default := 50)
  let (checkpoint, args) ← CLI.orThrow exeName <| CLI.takePathFlag? args "save-checkpoint"
  CLI.requireNoArgs exeName args
  train steps checkpoint

end TorchLeanExamples.Models.Operators.ComplexRegression

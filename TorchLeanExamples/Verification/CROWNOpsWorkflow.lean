/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.PPO.ActorCritic
public import TorchLean.NN.Sequential.Execution
public import TorchLean.Verify.CROWN.Arithmetic
public import TorchLeanExamples.Verification.BoundArithmetic
public import TorchLean.NN.Data.Source
public import TorchLean.NN.Builder
public import TorchLean.NN.Training.Reporting

/-!
# TorchLean CROWN Ops Workflow

Running CROWN end-to-end on small TorchLean graphs.

We lower each TorchLean program to a graph of registered operators with its payload
(`IR.LoweredGraph`) and run:
- IBP on the operator graph (`TorchLean.CROWN.Op.runIBP`)
- CROWN output bounds on the operator graph (`TorchLean.CROWN.Op.outputBoxCROWN?`)
- objective-dependent backward CROWN on the operator graph
  (`TorchLean.CROWN.Op.backwardObjectiveBox?`) from its IBP boxes

The two programs are compact runtime checks for `softmax` (vector) and `mse_loss` (vector →
scalar).

On the CLI's rounded backends, both CROWN queries propagate backward with directed rounding. Where
an affine bound fails they fall back to the IBP box, and every result is met with that box, so the
CROWN bounds are never looser than IBP's but need not be tighter. A run bounds one input box per
program and proves no theorem about either model.

For attention + `layer_norm`, see
  `TorchLeanExamples/Verification/TransformerIBPWorkflow.lean`.

Run:
  `scripts/lake.sh exe verify -- torchlean-crown-ops`
  `scripts/lake.sh exe verify -- torchlean-crown-ops --arithmetic ieee`
-/

@[expose] public section


namespace TorchLeanExamples.Verification.CROWNOpsWorkflow
open TorchLean

open Tensor nn

open CROWN.Graph
open CROWN

namespace LinearSoftmax

/-- TorchLean model: `Linear -> Softmax`. -/
def model : nn.Sequential [2] [3] :=
  nn.build 0 <|
    nn.Sequential![
      nn.linear 2 3,
      nn.op (.softmax (s := [3]) ⟨0, by decide⟩)
    ]

/-- Print the softmax probability bounds of `box` under `tag`, with the margin lower bound
`lo(p₀) - hi(p₁)` rounded down. Fails unless `box` has dimension 3, the softmax output size. -/
def printBounds {α : Type} [Storage α] [Context α] [ToString α]
    [BoundOps α] (tag : String) (box : FlatBox α) : IO Unit := do
  if hDim : box.dim = 3 then
    let loY : Tensor α [3] := (box.cast hDim).lo
    let hiY : Tensor α [3] := (box.cast hDim).hi
    IO.println s!"[{tag}] p lo = {pretty loY}"
    IO.println s!"[{tag}] p hi = {pretty hiY}"
    let margin := BoundOps.subDown
      (Tensor.getScalar loY ⟨0, by decide⟩) (Tensor.getScalar hiY ⟨1, by decide⟩)
    IO.println s!"[{tag}] margin(p0 - p1) = {margin}"
  else
    throw <| IO.userError s!"[{tag}] unexpected output dim {box.dim} (expected 3)"

end LinearSoftmax

namespace Softmax

/--
Run the softmax workflow under the scalar backend `α`: lower `model` with fixed weights to verifier
IR and print its IBP and CROWN bounds. The input box is the ℓ∞ ball of radius `0.05` around
`(0.2, -0.1)`, and backward CROWN also bounds the margin `p₀ - p₁`.
-/
def run {α : Type} [Storage α] [Context α] [ToString α]
    [FromFloat α] [BoundOps α] [NonlinearBoundOps α] : IO Unit := do
  IO.println "== Workflow 1: linear -> softmax (vector) =="
  let cast : Float → α := ofFloat

  let params : TensorPack α (nn.Sequential.stateShapes LinearSoftmax.model) :=
    Pack.nil
      |>.snoc
        (Tensor.map cast ([[1.0, -0.5], [0.2, 0.7], [-0.3, 0.1]] : Tensor Float [3, 2]))
      |>.snoc
        (Tensor.map cast ([0.1, -0.2, 0.0] : Tensor Float [3]))

  let lowered ← IO.ofExcept <|
    IR.lowerForward (α := α) (nn.Sequential.forward LinearSoftmax.model (α := α)) params

  IO.println s!"lowered IR nodes: {lowered.graph.nodes.size}"

  let x0 : Tensor α [2] := Tensor.map cast ([0.2, -0.1] : Tensor Float [2])
  let eps : α := ofFloat 0.05
  let xB : FlatBox α := FlatBox.linfBox (α := α) x0 (Tensor.full [2] eps)

  -- IBP
  let table := Op.IntervalTable.ibp lowered.graph lowered.payload xB
  let outB ← IO.ofExcept (BoundRun.outputBox lowered.graph table.boxes)
  LinearSoftmax.printBounds "IBP" outB

  -- CROWN output bounds.
  let outC ← IO.ofExcept (Op.outputBoxCROWN? lowered.graph lowered.payload xB)
  LinearSoftmax.printBounds "CROWN" outC

  -- Backward/dual CROWN for the margin objective: p0 - p1.
  let objV : Tensor α [3] := Tensor.map cast ([1.0, -1.0, 0.0] : Tensor Float [3])
  let obj : FlatTensor α := ⟨3, objV⟩
  let outObjective ←
    match Op.backwardObjectiveBox? table obj with
    | .ok result => pure result
    | .error msg => throw <| IO.userError s!"[CROWN-backward] {msg}"
  if outObjective.dim != 1 then
    throw <| IO.userError
      s!"[CROWN-backward] unexpected output dim {outObjective.dim} (expected 1)"
  let loM : α := getAtOrZero outObjective.box.lo [0]
  let hiM : α := getAtOrZero outObjective.box.hi [0]
  IO.println s!"[CROWN-backward] margin lo = {loM}"
  IO.println s!"[CROWN-backward] margin hi = {hiM}"

end Softmax

namespace LinearMSE

/-- TorchLean forward program computing
$\widehat{y}=\operatorname{linear}(x)$ and
$\operatorname{mse\_loss}(\widehat{y},\mathrm{target})$, returning a scalar. Its inputs are the
weight, the bias, the target and `x`, in that order. -/
def program {α : Type} [Storage α] [Context α] :
    Program α [[2, 2], [2], [2], [2]] [] :=
  fun {m} _ _ =>
    fun w b target x =>
      (do
        let yhat ← functional.linear
          (m := m) (α := α)
          (leadingShape := []) (inDim := 2) (outDim := 2) x w (some b)
        Ops.apply (m := m) (α := α) (.mseLoss (s := [2]) .mean)
          (yhat, target, ())
        : m (Ops.Ref (m := m) (α := α) []))

end LinearMSE

namespace Loss

/--
Run the MSE-loss workflow under the scalar backend `α`: lower `model` with fixed weights and target
`(0, 1)`, then print IBP, CROWN and backward CROWN bounds on the loss over the ℓ∞ ball of radius
`0.05` around `(0.3, -0.4)`.
-/
def run {α : Type} [Storage α] [Context α] [ToString α]
    [FromFloat α] [BoundOps α] [NonlinearBoundOps α] : IO Unit := do
  IO.println "== Workflow 2: linear -> mse_loss (scalar) =="
  let cast : Float → α := ofFloat

  let params : TensorPack α [[2, 2], [2], [2]] :=
    Pack.nil
      |>.snoc
        (Tensor.map cast ([[0.4, -0.3], [1.2, 0.1]] : Tensor Float [2, 2]))
      |>.snoc
        (Tensor.map cast ([0.05, -0.02] : Tensor Float [2]))
      |>.snoc
        (Tensor.map cast ([0.0, 1.0] : Tensor Float [2]))

  let lowered ← IO.ofExcept <|
    IR.lowerForward (α := α) (LinearMSE.program (α := α)) params

  IO.println s!"lowered IR nodes: {lowered.graph.nodes.size}"

  let x0 : Tensor α [2] := Tensor.map cast ([0.3, -0.4] : Tensor Float [2])
  let eps : α := ofFloat 0.05
  let xB : FlatBox α := FlatBox.linfBox (α := α) x0 (Tensor.full [2] eps)

  -- IBP
  let table := Op.IntervalTable.ibp lowered.graph lowered.payload xB
  let outB ← IO.ofExcept (BoundRun.outputBox lowered.graph table.boxes)
  if outB.dim != 1 then
    throw <| IO.userError s!"[IBP] unexpected output dim {outB.dim} (expected 1)"
  IO.println s!"[IBP] loss lo = {pretty outB.box.lo}"
  IO.println s!"[IBP] loss hi = {pretty outB.box.hi}"

  -- CROWN output bounds on the scalar loss.
  let outC ← IO.ofExcept (Op.outputBoxCROWN? lowered.graph lowered.payload xB)
  if outC.dim != 1 then
    throw <| IO.userError s!"[CROWN] unexpected output dim {outC.dim} (expected 1)"
  IO.println s!"[CROWN] loss lo = {pretty outC.box.lo}"
  IO.println s!"[CROWN] loss hi = {pretty outC.box.hi}"

  -- Backward/dual CROWN for the loss objective itself (obj = 1).
  let obj : FlatTensor α := ⟨1, Tensor.full [1] 1⟩
  let outObjective ←
    match Op.backwardObjectiveBox? table obj with
    | .ok result => pure result
    | .error msg => throw <| IO.userError s!"[CROWN-backward] {msg}"
  if outObjective.dim != 1 then
    throw <| IO.userError
      s!"[CROWN-backward] unexpected output dim {outObjective.dim} (expected 1)"
  IO.println s!"[CROWN-backward] loss lo = {pretty outObjective.box.lo}"
  IO.println s!"[CROWN-backward] loss hi = {pretty outObjective.box.hi}"

end Loss

/-- Run both CROWN examples under a chosen scalar backend `α`. -/
def run {α : Type} [Storage α] [Context α] [ToString α] [FromFloat α]
    [BoundOps α] [NonlinearBoundOps α] : IO Unit := do
  Softmax.run (α := α)
  IO.println ""
  Loss.run (α := α)

/--
CLI entry point of `scripts/lake.sh exe verify -- torchlean-crown-ops`. Its one flag,
`--arithmetic`, picks `Float32` (`native`, the default) or `ExecFloat.Binary 8 23` (`ieee`).
Missing bounds or unexpected output dimensions fail the command.
-/
def main (args : List String) : IO Unit :=
  BoundArithmetic.runWorkflow
    "TorchLean → IR → IBP + CROWN (ops: softmax/mse_loss)" args
    (@run)

end TorchLeanExamples.Verification.CROWNOpsWorkflow

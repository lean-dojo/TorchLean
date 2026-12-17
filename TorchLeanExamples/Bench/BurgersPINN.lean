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
public import TorchLean.NN.Module.LBFGS
public import TorchLean.NN.Checkpoint
public import TorchLean.Tensor.Operations
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Bytes

/-!
# The Burgers PINN of Raissi, Perdikaris and Karniadakis

`bench_pinn` trains the physics-informed network of Raissi et al. (2019, Section 3.1) for
`u_t + u u_x - (0.01/π) u_xx = 0` on `x ∈ [-1, 1]`, `t ∈ [0, 0.99]`, in binary64: eight hidden
layers of 20 tanh units on the inputs `(x, t)` scaled to `[-1, 1]`, as in their code. The loss is
the mean squared error at the `N_u = 100` initial and boundary points plus the mean squared
residual at the `N_f = 10,000` collocation points and all 456 initial and boundary points, which
their code stacks onto the collocation points before it draws the 100 (10,456 points).

`scripts/datasets/prepare_bench_data.py pinn_points` draws the points (their sampling: 100 of the
456 initial and boundary points without replacement, the collocation points by Latin hypercube) and
writes them scaled, with the solution on the 256 × 100 grid. The residual takes the derivatives in
the scaled coordinates from `autograd.Model.jetRef` and multiplies `u_t` by the scale `2 / 0.99` of
`t` (that of `x` is 1).

Training has their code's two phases, both full batch. The Adam phase takes `--steps` updates at
learning rate `--lr`. The L-BFGS phase is one `optim.LBFGS.step` with the strong Wolfe line search
(`nn.ObjectiveModule.lbfgs`, torch's `LBFGS.step` with `line_search_fn="strong_wolfe"`) and step
length 1, which iterates until a stopping rule holds: at most `--lbfgs-max-iter` iterations and
`--lbfgs-max-eval` evaluations (their SciPy L-BFGS-B's `maxiter` and `maxfun`, 50,000 each), a
history of `--lbfgs-history` pairs (their `maxcor`, 50), a largest gradient magnitude at most
`--lbfgs-tolerance-grad` (SciPy's default `pgtol`, `1e-5`), or a change of the loss or of every
parameter below `--lbfgs-tolerance-change` (their `ftol`, the binary64 machine epsilon
`2.220446049250313e-16`). `--lbfgs-max-iter 0` leaves the phase out. `--metrics-out` logs the loss
of every Adam update and the relative `L²` error on the grid every `--eval-every` updates, after
the Adam phase and after the L-BFGS phase; `result.json` holds the final error, the error after
Adam, and the L-BFGS phase's evaluations, iterations and wall time. `--save-init` writes the
initial parameters; `--batch-order` is not accepted, both phases being full batch.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.BurgersPINN
open TorchLean
open Activation.Kind (tanh)

/-- The command's name. -/
def exeName : String := "bench_pinn"

/-- Points: residual points, data points, grid points. -/
abbrev nf : Nat := 10456
abbrev nu : Nat := 100
abbrev ng : Nat := 25600

/-- The network configuration of Raissi et al.: eight hidden layers of 20 tanh units. -/
def mlpConfig : nn.MLP.Config := { hiddenWidths := List.replicate 8 20, activation := tanh }

/-- The network on a batch of `n` points. Its structure does not depend on the seed: the seed only
draws the initial state (`initialState`). -/
def field (n : Nat) : nn.Sequential [n, 2] [n, 1] :=
  nn.build 0 (nn.mlp 2 1 mlpConfig [n])

/-- The state shapes of the network. -/
def stateShapes : List Shape := nn.Sequential.stateShapes (field 1)

/-- `state` read as the state of `field n`. The shapes are equal for every `n`; the check runs once
per call instead of unfolding the builder during elaboration. -/
def castState {β : Shape → Type} (n : Nat) (state : Pack β stateShapes) :
    Option (Pack β (nn.Sequential.stateShapes (field n))) :=
  if h : nn.Sequential.stateShapes (field n) = stateShapes then some (h ▸ state) else none

/-- The loss of Raissi et al. on the residual points, the data points and their values. -/
def objective : ObjectiveDef Unit stateShapes [[nf, 2], [nu, 2], [nu, 1]] where
  init := nn.Sequential.init (field 1)
  loss := fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := Ops.Ref (m := m) (α := α))
      (ss := stateShapes ++ [[nf, 2], [nu, 2], [nu, 1]])
      (β := m (Ops.Ref (m := m) (α := α) [])) fun args => do
    let (state, points) := Pack.split (F := Ops.Ref (m := m) (α := α)) (ss₁ := stateShapes)
      (ss₂ := [[nf, 2], [nu, 2], [nu, 1]]) args
    let .cons xf (.cons xu (.cons yu .nil)) := points
    let alongX ← Ops.const (m := m) (α := α)
      (Tensor.ofFlatFn fun i => if i.val % 2 == 0 then 1 else 0 : Tensor α [nf, 2])
    let alongT ← Ops.const (m := m) (α := α)
      (Tensor.ofFlatFn fun i => if i.val % 2 == 1 then 1 else 0 : Tensor α [nf, 2])
    let (some st, some su) := (castState nf state, castState nu state)
      | do
          Ops.fail (m := m) (α := α) "bench_pinn: the field's state shapes depend on the batch"
          Ops.const (m := m) (α := α) (Tensor.zeros [])
    -- `[x, x]` gives u, u_x, u_x, u_xx; `[t]` gives u, u_t.
    let jx ← autograd.Model.jetRef (field nf) st xf [alongX, alongX]
    let jt ← autograd.Model.jetRef (field nf) st xf [alongT]
    let (some u, some ux, some uxx, some ut) := (jx[0]?, jx[1]?, jx[3]?, jt[1]?)
      | do
          Ops.fail (m := m) (α := α) "bench_pinn: a jet lacks a coefficient"
          Ops.const (m := m) (α := α) (Tensor.zeros [])
    let tScale ← Ops.const (m := m) (α := α) (Tensor.full [nf, 1] (((200 : ℚ) / 99 : ℚ) : α))
    let viscosity ← Ops.const (m := m) (α := α)
      -- `0.01 / π` rounded to binary64, written as the exact rational of that word.
      (Tensor.full [nf, 1] (((1834931564551251 : ℚ) / 576460752303423488 : ℚ) : α))
    let utScaled ← Ops.apply (m := m) (α := α) (.mul (s := [nf, 1])) (ut, tScale, ())
    let advection ← Ops.apply (m := m) (α := α) (.mul (s := [nf, 1])) (u, ux, ())
    let diffusion ← Ops.apply (m := m) (α := α) (.mul (s := [nf, 1])) (viscosity, uxx, ())
    let transport ← Ops.apply (m := m) (α := α) (.add (s := [nf, 1])) (utScaled, advection, ())
    let residual ← Ops.apply (m := m) (α := α) (.sub (s := [nf, 1])) (transport, diffusion, ())
    let residualMean ← nn.functional.mean (m := m) (α := α)
      (← nn.functional.square (m := m) (α := α) residual)
    let predicted ← nn.Sequential.forwardState (field nu) .eval su xu
    let misfit ← Ops.apply (m := m) (α := α) (.sub (s := [nu, 1])) (predicted, yu, ())
    let dataMean ← nn.functional.mean (m := m) (α := α)
      (← nn.functional.square (m := m) (α := α) misfit)
    Ops.apply (m := m) (α := α) (.add (s := [])) (dataMean, residualMean, ())

/-- The squared error on the grid, `Σ (u - u*)²`, as an objective, to read the relative error. -/
def gridError : ObjectiveDef Unit stateShapes [[ng, 2], [ng, 1]] where
  init := nn.Sequential.init (field 1)
  loss := fun {α} _ _ {m} _ _ =>
    CurriedRef.curry (Ref := Ops.Ref (m := m) (α := α))
      (ss := stateShapes ++ [[ng, 2], [ng, 1]])
      (β := m (Ops.Ref (m := m) (α := α) [])) fun args => do
    let (state, points) := Pack.split (F := Ops.Ref (m := m) (α := α)) (ss₁ := stateShapes)
      (ss₂ := [[ng, 2], [ng, 1]]) args
    let .cons x (.cons y .nil) := points
    let some sg := castState ng state
      | do
          Ops.fail (m := m) (α := α) "bench_pinn: the field's state shapes depend on the batch"
          Ops.const (m := m) (α := α) (Tensor.zeros [])
    let predicted ← nn.Sequential.forwardState (field ng) .eval sg x
    let misfit ← Ops.apply (m := m) (α := α) (.sub (s := [ng, 1])) (predicted, y, ())
    nn.functional.sum (m := m) (α := α) (← nn.functional.square (m := m) (α := α) misfit)

/-- A binary64 NPY array of `n` entries, row-major. -/
def readF64 (path : System.FilePath) (n : Nat) : IO (Array Float) := do
  let (bytes, start) ← npyData path
  unless bytes.size - start == 8 * n do
    throw <| IO.userError s!"{path}: {bytes.size - start} data bytes, expected {8 * n}"
  pure <| (Array.range n).map fun i => f64At bytes (start + 8 * i)

/-- The tensor of shape `s` holding `values`. -/
def tensorOf (s : Shape) (values : Array Float) : Tensor Float s :=
  Tensor.ofFlatFn fun i => values.getD i.val default

/-- The command's flags. -/
structure Flags where
  points : System.FilePath
  lr : Float
  evalEvery : Nat
  /-- The L-BFGS phase's settings; `maxIter = 0` leaves the phase out. -/
  lbfgs : optim.LBFGS.Config
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (points, args) ← CLI.takePathFlag args "points" (default := "pinn-points")
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 1e-3)
  let (evalEvery, args) ← CLI.takePositiveNatFlag args exeName "eval-every" (default := 100)
  let (maxIter, args) ← CLI.takeNatFlag args "lbfgs-max-iter" (default := 50000)
  let (maxEval, args) ← CLI.takeNatFlag args "lbfgs-max-eval" (default := 50000)
  let (historySize, args) ← CLI.takePositiveNatFlag args exeName "lbfgs-history" (default := 50)
  let (toleranceGrad, args) ←
    CLI.takeNonnegativeFloatFlag args exeName "lbfgs-tolerance-grad" (default := 1e-5)
  let (toleranceChange, args) ←
    CLI.takeNonnegativeFloatFlag args exeName "lbfgs-tolerance-change"
      (default := 2.220446049250313e-16)
  let lbfgs : optim.LBFGS.Config :=
    { lr := 1, maxIter, maxEval? := some maxEval, toleranceGrad, toleranceChange, historySize
      lineSearch? := some .torch }
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args (batchOrder := false)
  pure ({ points, lr, evalEvery, lbfgs, protocol }, args)

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let p := flags.points
  let xf := tensorOf [nf, 2] (← readF64 (p / "x_f.npy") (2 * nf))
  let xu := tensorOf [nu, 2] (← readF64 (p / "x_u.npy") (2 * nu))
  let yu := tensorOf [nu, 1] (← readF64 (p / "u_u.npy") nu)
  let xg := tensorOf [ng, 2] (← readF64 (p / "x_grid.npy") (2 * ng))
  let ugValues ← readF64 (p / "u_grid.npy") ng
  let ug := tensorOf [ng, 1] ugValues
  let norm := Float.sqrt (ugValues.foldl (fun acc v => acc + v * v) 0)
  let drawn := nn.build runtime.seed (nn.mlp 2 1 mlpConfig [1])
  let init ← if h : nn.Sequential.stateShapes drawn = stateShapes then
      pure (h ▸ nn.initialState drawn)
    else throw <| IO.userError s!"{exeName}: the seed changed the field's state shapes"
  let module ← nn.ObjectiveModule.instantiate objective runtime Float (initialState? := some init)
  if let some path := flags.protocol.saveInit? then
    Checkpoint.State.save (← module.state) path
  let opt := optim.Optimizer.adam (α := Float) (paramShapes := stateShapes)
    { lr := flags.lr, betas := (0.9, 0.999), eps := 1e-8 }
  let inputs : TensorPack Float [[nf, 2], [nu, 2], [nu, 1]] := .cons xf (.cons xu (.cons yu .nil))
  let gridInputs : TensorPack Float [[ng, 2], [ng, 1]] := .cons xg (.cons ug .nil)
  let relativeError : IO Float := do
    let evaluator ← nn.ObjectiveModule.instantiate gridError runtime Float
      (initialState? := some (← module.state))
    pure (Float.sqrt (← ScalarTrainer.loss evaluator gridInputs .nil).item / norm)
  let metrics ← flags.protocol.openLog "bench-out"
  let steps := flags.protocol.steps?.getD 6000
  metrics.eval 0 [("rel_l2", ← relativeError)]
  let stRef ← IO.mkRef (← module.initOptimizer opt)
  for step in [0:steps] do
    let _ ← metrics.update step do
      let (next, loss) ← module.step opt (← stRef.get) inputs .nil (loss := true)
      stRef.set next
      pure loss.item
    if (step + 1) % flags.evalEvery == 0 || step + 1 == steps then
      metrics.eval (step + 1) [("rel_l2", ← relativeError)]
  let afterAdam ← relativeError
  if flags.lbfgs.maxIter == 0 then
    metrics.finish exeName steps [("rel_l2", afterAdam)] [("phase", "\"adam\"")]
    IO.println s!"{exeName}: {steps} Adam updates, relative L2 error {afterAdam}"
    return
  let run ← module.lbfgs flags.lbfgs
  let t0 ← IO.monoNanosNow
  let lossBefore ← run.step inputs .nil
  let t1 ← IO.monoNanosNow
  let (evaluations, iterations) ← run.counts
  let seconds := (t1 - t0).toFloat / 1e9
  let lossAfter := (← ScalarTrainer.loss module inputs .nil).item
  let final ← relativeError
  metrics.eval (steps + iterations)
    [("rel_l2", final), ("lbfgs_loss_before", lossBefore), ("lbfgs_loss_after", lossAfter)]
  metrics.finish exeName steps
    [("rel_l2", final), ("rel_l2_adam", afterAdam), ("lbfgs_loss_before", lossBefore),
      ("lbfgs_loss_after", lossAfter), ("lbfgs_evaluations", evaluations.toFloat),
      ("lbfgs_iterations", iterations.toFloat), ("lbfgs_seconds", seconds)]
    [("phase", "\"adam+lbfgs\"")]
  IO.println <|
    s!"{exeName}: {steps} Adam updates (relative L2 error {afterAdam}), then L-BFGS: " ++
    s!"{iterations} iterations, {evaluations} evaluations, {seconds} s, relative L2 error {final}"

/-- `bench_pinn`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName}, binary64)") run pure
    (precision := .binary64)

end TorchLeanExamples.Bench.BurgersPINN

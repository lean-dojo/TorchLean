/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.FNO
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Image

/-!
# The Fourier neural operator on Burgers' equation

`bench_fno` trains `nn.fno` at the size of Li et al. (2021, Section 5.1, `fourier_1d.py`) on their
Burgers data at 1,024 points: width 64, 16 modes, four Fourier layers, the input field `a(x)` and
the grid coordinate `x` as two input features, the tanh GELU after each layer. It follows their
optimizer: minibatches of 20, learning rate `1e-3` halved every 100 epochs (5,000 updates), and the
relative `L²` loss summed over the minibatch (their `LpLoss(size_average=False)`). Their Adam has a
coupled weight decay of `1e-4`: `--optimizer adam` runs it (`optim.adam` with
`coupledWeightDecay`). The default, `--optimizer adamw`, is AdamW with decoupled decay `1e-4`, the
substitution of the TorchLean paper's runs, made in both frameworks before `optim` had the coupled
decay.

The data are `data/fno/burgers_{train,test}_{X,y}.npy` (binary32, `rows × 1024`). The protocol
flags are those of `CLI.Training.ReplayOptions`. The test relative `L²` error, the mean over
the 200 test fields, is logged after every epoch of `train size / batch` updates.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.FNO
open TorchLean

/-- The command's name. -/
def exeName : String := "bench_fno"

/-- Grid points. -/
abbrev grid : Nat := 1024

/-- Li et al.'s one-dimensional FNO, with the field and the grid coordinate as input features. -/
abbrev config : nn.FNO.Config 1 :=
  { spatial := [grid], modes := [16], inputFeatures := [2], width := 64, layerCount := 4,
    activation := .geluTanh }

/-- The summed relative `L²` loss of predictions against targets, `Σ_b ‖ŷ_b - y_b‖ / ‖y_b‖`. -/
def relativeL2 {batch : Nat} : autograd.Model.Loss [batch, grid] (.value [batch, grid]) :=
  .custom "relative L2 summed over the batch" fun {α} _ _ => fun {m} _ _ output target =>
    (show m (Ops.Ref (m := m) (α := α) []) from do
      let diff ← Ops.apply (m := m) (α := α) (.sub (s := [batch, grid])) (output, target, ())
      let diffSquared ← nn.functional.square (m := m) (α := α) diff
      let targetSquared ← nn.functional.square (m := m) (α := α) target
      let num ← nn.functional.sum (m := m) (α := α) diffSquared (some [⟨1, by simp⟩])
      let den ← nn.functional.sum (m := m) (α := α) targetSquared (some [⟨1, by simp⟩])
      let numRoot ← Ops.apply (m := m) (α := α) (.sqrt (s := [batch]) .unclamped) (num, ())
      let denRoot ← Ops.apply (m := m) (α := α) (.sqrt (s := [batch]) .unclamped) (den, ())
      let ratio ← Ops.apply (m := m) (α := α) (.div (s := [batch]) .none) (numRoot, denRoot, ())
      nn.functional.sum (m := m) (α := α) ratio)

/-- The command's flags. -/
structure Flags where
  dataDir : System.FilePath
  lr : Float
  weightDecay : Float
  /-- `--optimizer adamw` (the default) or `adam` (coupled decay, Li et al.'s). -/
  coupled : Bool
  batch : Nat
  halveEvery : Nat
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 1e-3)
  let (weightDecay, args) ← CLI.takeNonnegativeFloatFlag args exeName "weight-decay"
    (default := 1e-4)
  let (optimizer?, args) ← CLI.takeFlagValue? args "optimizer"
  let coupled ← match optimizer?.getD "adamw" with
    | "adamw" => pure false
    | "adam" => pure true
    | other => throw s!"{exeName}: --optimizer is adamw or adam, got {other}"
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := 20)
  let (halveEvery, args) ← CLI.takePositiveNatFlag args exeName "halve-every-epochs"
    (default := 100)
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  pure ({ dataDir, lr, weightDecay, coupled, batch, halveEvery, protocol }, args)

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let batch := flags.batch
  let load (split part : String) := npyData (flags.dataDir / "fno" / s!"burgers_{split}_{part}.npy")
  let (trainX, trainXAt) ← load "train" "X"
  let (trainY, trainYAt) ← load "train" "y"
  let (testX, testXAt) ← load "test" "X"
  let (testY, testYAt) ← load "test" "y"
  let trainRows := (trainY.size - trainYAt) / (4 * grid)
  let testRows := (testY.size - testYAt) / (4 * grid)
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
    (rows? := some trainRows)
  let steps := flags.protocol.budget order.size
  let perEpoch := trainRows / batch
  let trainer := Trainer.create (nn.fno config [batch])
    { runtime with
      optimizer :=
        if flags.coupled then
          optim.adam { lr := flags.lr, coupledWeightDecay := some flags.weightDecay }
        else optim.adamW { lr := flags.lr, weightDecay := flags.weightDecay }
      objective := relativeL2 }
  let session ← trainer.open (scheduler := some (.step flags.lr (flags.halveEvery * perEpoch) 0.5))
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  -- Input feature 0 is `a(x)`, feature 1 the coordinate `x = i / 1023`, rounded to binary32
  -- (their `np.linspace(0, 1, 1024)`).
  let inputs (x : ByteArray) (at_ : Nat) (rows : Array Nat) : Tensor Float [batch, grid, 2] :=
    Tensor.ofFlatFn fun i =>
      let r := rows.getD (i.val / (2 * grid)) default
      let p := (i.val / 2) % grid
      if i.val % 2 == 0 then f32At x (at_ + 4 * (r * grid + p))
      else (Float32.ofNat p / Float32.ofNat (grid - 1)).toFloat
  let targets (y : ByteArray) (at_ : Nat) (rows : Array Nat) : Tensor Float [batch, grid] :=
    Tensor.ofFlatFn fun i => f32At y (at_ + 4 * (rows.getD (i.val / grid) 0 * grid + i.val % grid))
  if testRows == 0 then
    throw <| IO.userError s!"{exeName}: the test set has no fields"
  -- Every test field counts once; the last minibatch is padded with field 0, not counted.
  let testError : IO Float := do
    let mut total := 0.0
    for chunk in [0:(testRows + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        if chunk * batch + k < testRows then chunk * batch + k else 0
      let out := (← session.predict (inputs testX testXAt rows)).toArray
      for k in [0:min batch (testRows - chunk * batch)] do
        let r := rows.getD k default
        let mut num := 0.0
        let mut den := 0.0
        for p in [0:grid] do
          let y := f32At testY (testYAt + 4 * (r * grid + p))
          let e := (out.getD (k * grid + p) default) - y
          num := num + e * e
          den := den + y * y
        total := total + Float.sqrt num / Float.sqrt den
    pure (total / testRows.toFloat)
  for step in [0:steps] do
    let rows := order.getD step default
    let b : Sample.Batch Float batch [grid, 2] [grid] :=
      { input := inputs trainX trainXAt rows, target := targets trainY trainYAt rows }
    let _ ← metrics.update step (session.step b (loss := true))
    if (step + 1) % perEpoch == 0 then
      metrics.eval (step + 1) [("epoch", ((step + 1) / perEpoch).toFloat), ("rel_l2", ← testError)]
  let final ← testError
  metrics.finish exeName steps [("rel_l2", final)]
  IO.println s!"{exeName}: {steps} updates, test relative L2 error {final}"

/-- `bench_fno`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.FNO

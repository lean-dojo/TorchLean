/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.NormalizingFlow
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Image

/-!
# RealNVP on two-dimensional densities

`bench_realnvp` fits `nn.realNVP 2` (four affine couplings with alternating masks, each scale and
translation network `nn.mlp` with hidden widths 32 and 32, the scale followed by `tanh`) to one of
the toy densities of `scripts/datasets/prepare_bench_data.py toy2d` (`--density two_moons`,
`eight_gaussians` or `checkerboard`: 50,000 training and 10,000 test points from FFJORD's
generators) by Adam on the mean negative log-likelihood of minibatches, at FFJORD's toy settings
(learning rate `1e-3`, minibatches of 100).

The protocol flags are those of `CLI.Training.ReplayOptions`. The test negative
log-likelihood in nats, the mean over the 10,000 test points, is logged every `--eval-every`
updates and at the end.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Flow
open TorchLean

/-- The command's name. -/
def exeName : String := "bench_realnvp"

/-- The flow on minibatches of `batch` points. -/
def flow (seed batch : Nat) : nn.NormalizingFlow [batch] [2] :=
  nn.build seed (nn.realNVP 2 {} (batchShape := [batch]))

/-- The negative log-likelihood of the flow's `logProb`, against no target. -/
def objective {batchShape : Shape} : autograd.Model.Loss batchShape .none :=
  .custom "flow negative log-likelihood" fun {_} _ _ => fun {_} _ _ => fun logProb =>
    Loss.negativeLogLikelihood logProb

/-- The command's flags. -/
structure Flags where
  dataDir : System.FilePath
  density : String
  lr : Float
  batch : Nat
  evalEvery : Nat
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (density?, args) ← CLI.takeFlagValue? args "density"
  let density := density?.getD "two_moons"
  unless density == "two_moons" || density == "eight_gaussians" || density == "checkerboard" do
    throw s!"{exeName}: --density must be two_moons, eight_gaussians or checkerboard"
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 1e-3)
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := 100)
  let (evalEvery, args) ← CLI.takePositiveNatFlag args exeName "eval-every" (default := 500)
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  pure ({ dataDir, density, lr, batch, evalEvery, protocol }, args)

/-- The points of `dir/toy2d/DENSITY_split_X.npy` (binary32, `N × 2`) and their count. -/
def loadPoints (dir : System.FilePath) (density split : String) : IO (ByteArray × Nat × Nat) := do
  let (bytes, start) ← npyData (dir / "toy2d" / s!"{density}_{split}_X.npy")
  pure (bytes, start, (bytes.size - start) / 8)

/-- Train under the protocol of the module docstring. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let batch := flags.batch
  let (train, trainAt, trainRows) ← loadPoints flags.dataDir flags.density "train"
  let (test, testAt, testRows) ← loadPoints flags.dataDir flags.density "test"
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
    (rows? := some trainRows)
  let steps := flags.protocol.budget order.size
  let model := flow runtime.seed batch
  let trainer := Trainer.create model.logProb
    { runtime with target := .none, objective, optimizer := optim.adam { lr := flags.lr } }
  let session ← trainer.open
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let points (bytes : ByteArray) (start : Nat) (rows : Array Nat) : Tensor Float [batch, 2] :=
    Tensor.ofFlatFn fun i => f32At bytes (start + 4 * (2 * rows.getD (i.val / 2) 0 + i.val % 2))
  if testRows == 0 then
    throw <| IO.userError s!"{exeName}: the test set has no points"
  -- Every test point counts once; the last minibatch is padded with point 0, not counted.
  let nll : IO Float := do
    let mut total := 0.0
    for chunk in [0:(testRows + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        if chunk * batch + k < testRows then chunk * batch + k else 0
      let logp := (← session.predict (points test testAt rows)).toArray
      for k in [0:min batch (testRows - chunk * batch)] do
        total := total - logp.getD k 0
    pure (total / testRows.toFloat)
  for step in [0:steps] do
    let x := points train trainAt (order.getD step default)
    let sample : autograd.Model.Target.Sample Float [batch, 2] .none :=
      { input := x, target := Tensor.scalar 0 }
    let _ ← metrics.update step (session.step sample (loss := true))
    if (step + 1) % flags.evalEvery == 0 then
      metrics.eval (step + 1) [("nll", ← nll)]
  let final ← nll
  metrics.finish exeName steps [("nll", final)] [("density", s!"\"{flags.density}\"")]
  IO.println s!"{exeName} ({flags.density}): {steps} updates, test NLL {final} nats"

/-- `bench_realnvp`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.Flow

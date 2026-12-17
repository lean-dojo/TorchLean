/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.CNN
public import TorchLean.NN.Data.Loader
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLeanExamples.Bench.Bytes

/-!
# Image classification benchmarks under a shared protocol

`bench_mlp` trains a 784-256-256-10 ReLU MLP and `bench_lenet5` LeNet-5 (`nn.CNN.Config.leNet5`
with `padding := 2`) on 28 × 28 grey images, MNIST or Fashion-MNIST as
`scripts/datasets/prepare_bench_data.py` writes them (`NAME_{train,test}_{X,y}.npy`, images in
`[0, 1]`, labels as class ids), with SGD (`--lr`, `--momentum`, plain SGD at momentum 0) on the
cross-entropy of minibatches of `--batch-size` images.

The replay flags of `CLI.Training.ReplayOptions` let another framework repeat the run step for
step: `--save-init PATH` writes the initial state, before the first update, with `Session.save`;
`--batch-order PATH` (required) names the sample indices of every minibatch, `--batch-size` of them
per update, so the run takes as many updates as the file holds (or `--steps N`, if smaller);
`--metrics-out DIR` writes `DIR/log.jsonl` (the loss of every update, with the bits of its binary64
value, and the test accuracy, over every test image, after every epoch of `train size / batch`
updates) and `DIR/result.json` (the final test accuracy and the median update time after 20
warm-up updates, each timed from a clock reading before it to the loss it reads back).
`--save-final PATH` writes the state after the last update with `Session.save`, and
`--deterministic` turns on `Session.Config.deterministic` (deterministic CUDA kernels).
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Classify
open TorchLean

/-- The command's flags. -/
structure Flags where
  /-- Directory holding `NAME/NAME_{train,test}_{X,y}.npy`. -/
  dataDir : System.FilePath
  /-- Dataset name: `mnist` or `fashion-mnist`. -/
  dataset : String
  /-- Rows of the training and test files. -/
  trainRows : Nat
  testRows : Nat
  /-- Learning rate of SGD. -/
  lr : Float
  /-- Momentum of SGD, `none` for plain SGD. -/
  momentum : Option Float
  /-- Images per minibatch. -/
  batch : Nat
  /-- `--save-final PATH`: where to write the state after the last update. -/
  saveFinal? : Option System.FilePath
  /-- `--deterministic`: deterministic CUDA kernels. -/
  deterministic : Bool
  /-- The replay flags. -/
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags. -/
def parse (exeName : String) (args : List String) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (dataset?, args) ← CLI.takeFlagValue? args "dataset"
  let dataset := dataset?.getD "mnist"
  unless dataset == "mnist" || dataset == "fashion-mnist" do
    throw s!"{exeName}: --dataset must be mnist or fashion-mnist, got {dataset}"
  let (trainRows, args) ← CLI.takePositiveNatFlag args exeName "train-rows" (default := 60000)
  let (testRows, args) ← CLI.takePositiveNatFlag args exeName "test-rows" (default := 10000)
  let (lr, args) ← CLI.takePositiveFloatFlag args exeName "lr" (default := 0.1)
  let (momentum, args) ← CLI.takeNonnegativeFloatFlag args exeName "momentum" (default := 0)
  -- Momentum 0 is plain SGD, which keeps no velocity.
  let momentum := if momentum == 0 then none else some momentum
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := 100)
  let (saveFinal?, args) ← CLI.takePathFlag? args "save-final"
  let (deterministic, args) ← CLI.takeBoolFlag args "deterministic"
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  if protocol.batchOrder?.isNone then throw s!"{exeName}: --batch-order PATH is required"
  pure ({ dataDir, dataset, trainRows, testRows, lr, momentum, batch, saveFinal?, deterministic,
          protocol }, args)

/-- Shape of one image. -/
abbrev imageShape : Shape := [1, 28, 28]

/-- Number of classes. -/
abbrev classes : Nat := 10

/-- A classifier built at the minibatch size `batch`. -/
abbrev Model : Type 1 :=
  (batch : Nat) → nn.Builder (nn.Sequential [batch, 1, 28, 28] [batch, classes])

/-- Train `model` on the flags' dataset under the protocol of the module docstring. -/
def run (exeName : String) (model : Model) (runtime : Session.Config) (flags : Flags) :
    IO Unit := do
  let file (split part : String) : System.FilePath :=
    flags.dataDir / flags.dataset / s!"{flags.dataset}_{split}_{part}.npy"
  let load (split : String) (rows : Nat) :=
    (Data.LabeledSource.fromFiles (file split "X") (file split "y") rows imageShape classes).load
      (α := Float)
  let train ← load "train" flags.trainRows
  let test ← load "test" flags.testRows
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) flags.batch
    (rows? := some flags.trainRows)
  let steps := flags.protocol.budget order.size
  let stepsPerEpoch := flags.trainRows / flags.batch
  let batch := flags.batch
  let trainer := Trainer.create (model batch)
    { runtime with
      optimizer := optim.sgd { lr := flags.lr, momentum := flags.momentum }
      objective := .crossEntropy 1
      deterministic := runtime.deterministic || flags.deterministic }
  let session ← trainer.open
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let collate (indices : Array Nat)
      (stream : Data.SampleStream (Sample.Supervised Float imageShape [classes])) :
      IO (Sample.Batch Float batch imageShape [classes]) := do
    let samples ← indices.mapM fun i =>
      if h : i < stream.size then pure (stream.get ⟨i, h⟩)
      else throw <| IO.userError
        s!"{exeName}: sample index {i} is outside the {stream.size} samples"
    CLI.orThrow exeName <| Data.collate batch samples
  let accuracy : IO Float := do
    let mut correct := 0
    -- The last minibatch is filled with the first test image, whose predictions are not counted,
    -- so every test image counts once.
    for chunk in [0:(test.size + batch - 1) / batch] do
      let b ← collate ((Array.range batch).map fun k =>
        if chunk * batch + k < test.size then chunk * batch + k else 0) test
      let logits := (← session.predict b.input).toArray
      let labels := b.target.toArray
      for r in [0:batch] do
        if chunk * batch + r < test.size &&
            argmaxAt logits (r * classes) classes == argmaxAt labels (r * classes) classes then
          correct := correct + 1
    pure (100 * correct.toFloat / test.size.toFloat)
  for step in [0:steps] do
    let b ← collate (order.getD step default) train
    let _ ← metrics.update step (session.step b (loss := true))
    if (step + 1) % stepsPerEpoch == 0 then
      metrics.eval (step + 1)
        [("epoch", ((step + 1) / stepsPerEpoch).toFloat), ("accuracy", ← accuracy)]
  if let some path := flags.saveFinal? then session.save path
  let final ← accuracy
  metrics.finish exeName steps [("accuracy", final)]
  IO.println s!"{exeName}: {steps} updates, test accuracy {final}%"

/-- The 784-256-256-10 ReLU MLP: a `nn.cnn` with no convolution stage. -/
abbrev mlpConfig : nn.CNN.Config 2 :=
  { inChannels := 1, spatial := [28, 28], classCount := 10, stages := []
    head := { hiddenWidths := [256, 256], activation := .relu } }

/-- LeNet-5 on 28 x 28 digits: `nn.CNN.Config.leNet5` with the usual padding of 2. -/
abbrev leNet5Config : nn.CNN.Config 2 := nn.CNN.Config.leNet5 (padding := 2) (spatial := [28, 28])

/-- Command entry point for `model`. -/
def main (exeName : String) (model : Model) (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args (parse exeName)
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})")
    (run exeName model) pure

/-- `bench_mlp`. -/
def mainMLP (args : List String) : IO UInt32 :=
  main "bench_mlp" (fun batch => nn.cnn mlpConfig [batch]) args

/-- `bench_lenet5`. -/
def mainLeNet5 (args : List String) : IO UInt32 :=
  main "bench_lenet5" (fun batch => nn.cnn leNet5Config [batch]) args

end TorchLeanExamples.Bench.Classify

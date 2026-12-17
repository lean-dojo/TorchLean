/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Bench.Classify
public import TorchLeanExamples.Bench.Image
public import TorchLeanExamples.Bench.ResNet20

/-!
# Logits against the batch size

`bench_logits --model mlp|lenet5|resnet20 --state PATH --rows N --batches 1,7,100,1000
[--reproducible] --out DIR` loads a state written by `bench_mlp`, `bench_lenet5` or `bench_resnet20`
(`--save-init` or `--save-final`) into the model built at each minibatch size of `--batches`,
computes
the logits of the first `--rows` test images (MNIST for the first two, the per-pixel-centred
CIFAR-10 images for ResNet-20) in minibatches of that size, the last one filled with zero images
whose logits are dropped, and writes them as little-endian binary32 words to `DIR/bB.f32`.
`--reproducible` computes matrix products and convolutions with the reproducible kernels
(`Session.Config.reproducibleMatmul` and `reproducibleConv`), otherwise with cuBLAS and cuDNN.
It prints, for every size, how many words differ from those of the first size.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Logits
open TorchLean

/-- The command's name. -/
def exeName : String := "bench_logits"

/-- The command's flags. -/
structure Flags where
  model : String
  dataDir : System.FilePath
  state : System.FilePath
  rows : Nat
  batches : List Nat
  reproducible : Bool
  out : System.FilePath

/-- Parse the command's flags. -/
def parse (args : List String) : Except String (Flags × List String) := do
  let (model?, args) ← CLI.takeFlagValue? args "model"
  let model := model?.getD "mlp"
  unless model == "mlp" || model == "lenet5" || model == "resnet20" do
    throw s!"{exeName}: --model must be mlp, lenet5 or resnet20, got {model}"
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := "data")
  let (state?, args) ← CLI.takePathFlag? args "state"
  let some state := state? | throw s!"{exeName}: --state PATH is required"
  let (rows, args) ← CLI.takePositiveNatFlag args exeName "rows" (default := 1000)
  let (batches?, args) ← CLI.takeFlagValue? args "batches"
  let batches ← (batches?.getD "1,7,100,1000").splitOn "," |>.mapM fun t =>
    match t.toNat? with
    | some n => if n == 0 then throw s!"{exeName}: --batches needs positive sizes" else pure n
    | none => throw s!"{exeName}: --batches needs natural numbers, got {t}"
  let (reproducible, args) ← CLI.takeBoolFlag args "reproducible"
  let (out, args) ← CLI.takePathFlag args "out" (default := "logits-out")
  pure ({ model, dataDir, state, rows, batches, reproducible, out }, args)

/-- The logits of the first `rows` images of `split` at minibatch size `batch`, as binary32
words. -/
def logitsAt (inShape : Shape)
    (model : (b : Nat) → nn.Builder (nn.Sequential (b :: inShape) [b, 10]))
    (runtime : Session.Config) (flags : Flags) (split : Image.Split) (batch : Nat) :
    IO (Array UInt32) := do
  let pixels := inShape.foldl (· * ·) 1
  let trainer := Trainer.create (model batch)
    { runtime with
      optimizer := optim.sgd { lr := 0.01 }
      objective := .crossEntropy 1
      reproducibleMatmul := flags.reproducible
      reproducibleConv := flags.reproducible }
  let session ← trainer.open
  session.load flags.state
  let mut words : Array UInt32 := #[]
  for chunk in [0:(flags.rows + batch - 1) / batch] do
    let input : Tensor Float (batch :: inShape) := Tensor.ofFlatFn fun idx =>
      let r := chunk * batch + idx.val / pixels
      if r < flags.rows then split.pixel r (idx.val % pixels) else 0
    let logits := (← session.predict input).toArray
    for k in [0:batch] do
      if chunk * batch + k < flags.rows then
        for c in [0:10] do
          words := words.push (logits.getD (k * 10 + c) default).toFloat32.toBits
  pure words

/-- Run every size of `--batches`, write the words and print the differences. -/
def runWith (inShape : Shape)
    (model : (b : Nat) → nn.Builder (nn.Sequential (b :: inShape) [b, 10]))
    (split : Image.Split) (runtime : Session.Config) (flags : Flags) : IO Unit := do
  unless flags.rows ≤ split.rows do
    throw <| IO.userError s!"{exeName}: --rows {flags.rows} is above the {split.rows} test images"
  IO.FS.createDirAll flags.out
  let mut first : Option (Nat × Array UInt32) := none
  let mut lines : Array String := #[]
  for batch in flags.batches do
    let words ← logitsAt inShape model runtime flags split batch
    let mut bytes := ByteArray.emptyWithCapacity (4 * words.size)
    for w in words do
      bytes := bytes.push w.toUInt8 |>.push (w >>> 8).toUInt8 |>.push (w >>> 16).toUInt8
        |>.push (w >>> 24).toUInt8
    IO.FS.writeBinFile (flags.out / s!"b{batch}.f32") bytes
    match first with
    | none =>
        first := some (batch, words)
        lines := lines.push s!"\{\"batch\": {batch}, \"words\": {words.size}, \"differ\": 0}"
    | some (_, ref) =>
        let differ := (Array.range words.size).foldl
          (fun n i => if words.getD i default == ref.getD i default then n else n + 1) 0
        lines := lines.push s!"\{\"batch\": {batch}, \"words\": {words.size}, \"differ\": {differ}}"
  let summary := s!"\{\"model\": \"{flags.model}\", \"reproducible\": {flags.reproducible}, " ++
    s!"\"rows\": {flags.rows}, \"reference\": {flags.batches.head!}, \"sizes\": [" ++
    String.intercalate ", " lines.toList ++ "]}"
  IO.FS.writeFile (flags.out / "summary.json") (summary ++ "\n")
  IO.println summary

/-- Load the test images of the model and run. -/
def run (runtime : Session.Config) (flags : Flags) : IO Unit := do
  match flags.model with
  | "resnet20" =>
      let (images, imagesAt) ← npyData (flags.dataDir / "cifar10" / "cifar10_test_X_centered.npy")
      let (labels, labelsAt) ← npyData (flags.dataDir / "cifar10" / "cifar10_test_y.npy")
      let split : Image.Split :=
        { images, imagesAt, labels, labelsAt, rows := (labels.size - labelsAt) / 4, pixels := 3072 }
      runWith [3, 32, 32] ResNet20.model split runtime flags
  | name =>
      let split ← Image.loadSplit flags.dataDir "mnist" "test" 784
      if name == "lenet5" then
        runWith [1, 28, 28] (fun b => nn.cnn Classify.leNet5Config [b]) split runtime flags
      else
        runWith [1, 28, 28] (fun b => nn.cnn Classify.mlpConfig [b]) split runtime flags

/-- `bench_logits`. -/
def main (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser exeName args parse
    (fun runtime => s!"{exeName} (device={runtime.device.cliName})") run pure

end TorchLeanExamples.Bench.Logits

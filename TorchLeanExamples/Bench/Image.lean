/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.CNN
public import TorchLean.NN.Models.ViT
public import TorchLean.NN.Models.Generative
public import TorchLean.NN.Trainer.Train
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.CLI.Training.Command
public import TorchLean.NN.CLI.Training.Recipe
public import TorchLeanExamples.Bench.Bytes

/-!
# Image benchmarks on CIFAR-10 and MNIST

`bench_vgg11` trains VGG-11 (configuration A of Simonyan and Zisserman, `nn.CNN.Config.vgg` with
its two hidden layers of 4,096 units and dropout 0.5, no batch normalization) and `bench_vit` a
vision transformer of 4 × 4 patches, six blocks of width 192 and three heads of 64 with a
feed-forward width of 768 (ViT-Ti's width, heads and MLP ratio) on CIFAR-10, on the cross-entropy.
`bench_autoencoder` trains `nn.Generative.autoencoder` 784-400-20-400-784 with ReLU and a sigmoid
output on MNIST on the mean squared error. `bench_cifar_mlp` (3072-1024-1024-10 with ReLU) and
`bench_cifar_cnn` (three stages of a 3 × 3 convolution with padding 1, ReLU and 2 × 2 max pooling,
into 32, 64 and 128 channels, and a linear head) train on CIFAR-10 the same way; they are the models
of the training-curve comparison.

All of them take the recipe flags of `CLI.Training.RecipeOptions` (optimizer, weight decay and
schedule, default plain SGD at a constant rate) and `--save-final PATH`, which writes the state
after the last update with `Session.save`. The CIFAR-10 commands (and `bench_resnet20`, which trains
through `runCIFAR`) also take label smoothing, `--augment` (below) and the data flags `--centered`
(the images minus the per-pixel mean of the first 45,000 training images,
`cifar10_{train,test}_X_centered.npy`, which
`scripts/datasets/prepare_bench_data.py cifar10_centered` writes), `--train-rows` (the first
training rows, at most the file's: the minibatches' indices must lie below it, and an epoch counts
it) and `--eval-every N` (the test accuracy every `N` updates in place of every epoch). On CIFAR-10,
`--loss-every N` also logs the held-out loss (`test_loss`, with its binary64 bits), before the first
update and after every `N` updates: the mean cross-entropy over the first `--test-rows` test images
(all by default), computed in binary64 on the host from the binary32 logits (`log Σ exp` minus the
label's logit). `--dropout P` sets the dropout of VGG-11's hidden layers (0.5 by default) and is
`bench_vgg11`'s only. The autoencoder takes none of these CIFAR-10 flags.

The data are the NPY files of `scripts/datasets/prepare_bench_data.py` (binary32 images,
`N × C × H × W`, values in `[0, 1]`, and binary32 class ids). `--augment PATH` reads one byte per
sample of every minibatch, in the order of `--batch-order`: bits 0-6 are `9 dy + dx`, the offset
of a 32 × 32 crop in the image zero-padded by 4 pixels on each side, and bit 7 flips the crop
horizontally. Both frameworks read the same file, so they see the same crops and flips.

The protocol flags are those of `CLI.Training.ReplayOptions`. The held-out metric (test
accuracy, or the test mean squared error for the autoencoder) is logged after every epoch of
`train size / batch` updates; the last test batch is padded with zero images that are not counted.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Image
open TorchLean

/-- A split of images of `pixels` values each, and their class ids. -/
structure Split where
  images : ByteArray
  imagesAt : Nat
  labels : ByteArray
  labelsAt : Nat
  rows : Nat
  pixels : Nat

/-- Load `dir/name/name_split_X{suffix}.npy` and `dir/name/name_split_y.npy`. -/
def loadSplit (dir : System.FilePath) (name split : String) (pixels : Nat) (suffix := "") :
    IO Split := do
  let (images, imagesAt) ← npyData (dir / name / s!"{name}_{split}_X{suffix}.npy")
  let (labels, labelsAt) ← npyData (dir / name / s!"{name}_{split}_y.npy")
  let rows := (labels.size - labelsAt) / 4
  unless images.size - imagesAt == 4 * rows * pixels do
    throw <| IO.userError s!"{name} {split}: {images.size - imagesAt} image bytes for {rows} rows"
  pure { images, imagesAt, labels, labelsAt, rows, pixels }

/-- Value `k` of image `r`. -/
@[inline] def Split.pixel (s : Split) (r k : Nat) : Float :=
  f32At s.images (s.imagesAt + 4 * (r * s.pixels + k))

/-- The class of row `r`. -/
def Split.classOf (s : Split) (r : Nat) : Nat :=
  (f32At s.labels (s.labelsAt + 4 * r)).toUInt64.toNat

/-- Value `(c, i, j)` of image `r` under the augmentation code `code` (see the module docstring)
for images of `channels × size × size`. -/
@[inline] def Split.augmented (s : Split) (size : Nat) (r code c i j : Nat) : Float :=
  let shift := code % 128
  let dy := shift / 9
  let dx := shift % 9
  let j := if code ≥ 128 then size - 1 - j else j
  -- Row `i + dy - 4` and column `j + dx - 4` of the image, zero outside it.
  if i + dy < 4 || j + dx < 4 || i + dy ≥ size + 4 || j + dx ≥ size + 4 then 0
  else s.pixel r ((c * size + (i + dy - 4)) * size + (j + dx - 4))

/-- The command's flags (see the module docstring). -/
structure Flags where
  dataDir : System.FilePath
  /-- The optimizer, schedule and label smoothing. -/
  recipe : CLI.Training.RecipeOptions
  batch : Nat
  trainRows : Option Nat := none
  augment : Option System.FilePath := none
  /-- Dropout of VGG-11's hidden layers (0.5); `0` leaves it out. -/
  dropout : Float := 0.5
  /-- Read the per-pixel-centred CIFAR-10 images. -/
  centered : Bool := false
  /-- Evaluate every this many updates, `none` for every epoch. -/
  evalEvery? : Option Nat := none
  /-- Updates between held-out loss evaluations on CIFAR-10; `0` logs none. -/
  lossEvery : Nat := 0
  /-- Test images of the held-out loss (all of them when absent). -/
  testRows? : Option Nat := none
  /-- `--save-final PATH`: where to write the state after the last update. -/
  saveFinal? : Option System.FilePath := none
  protocol : CLI.Training.ReplayOptions

/-- Parse the command's flags over `base`, whose fields are the defaults. The CIFAR-10 flags
(`--train-rows`, `--augment`, `--centered`, `--eval-every`, `--loss-every`, `--test-rows`) and the
label smoothing are read only with `cifar`, and `--dropout` only with `dropout`; a flag not read
stays among the other arguments, which the command refuses. -/
def parseOver (exeName : String) (base : Flags) (args : List String) (cifar : Bool := true)
    (dropout : Bool := false) : Except String (Flags × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir" (default := base.dataDir)
  let (recipe, args) ←
    CLI.Training.RecipeOptions.parse exeName base.recipe args (smoothing := cifar)
  let (batch, args) ← CLI.takePositiveNatFlag args exeName "batch-size" (default := base.batch)
  let (saveFinal?, args) ← CLI.takePathFlag? args "save-final"
  let (protocol, args) ← CLI.Training.ReplayOptions.parse args
  let flags : Flags := { base with dataDir, recipe, batch, protocol
                                   saveFinal? := saveFinal?.orElse fun _ => base.saveFinal? }
  let (dropoutRate, args) ← if dropout then
      CLI.takeNonnegativeFloatFlag args exeName "dropout" (default := base.dropout)
    else pure (base.dropout, args)
  let flags := { flags with dropout := dropoutRate }
  unless cifar do return (flags, args)
  let (trainRows?, args) ← CLI.takeNatFlag? args "train-rows"
  let (augment?, args) ← CLI.takePathFlag? args "augment"
  let (centeredFlag, args) ← CLI.takeBoolFlag args "centered"
  let (evalEvery?, args) ← CLI.takeNatFlag? args "eval-every"
  let (lossEvery, args) ← CLI.takeNatFlag args "loss-every" (default := base.lossEvery)
  let (testRows?, args) ← CLI.takeNatFlag? args "test-rows"
  pure ({ flags with trainRows := trainRows?.orElse fun _ => base.trainRows
                     augment := augment?.orElse fun _ => base.augment
                     centered := base.centered || centeredFlag
                     evalEvery? := evalEvery?.orElse fun _ => base.evalEvery?, lossEvery
                     testRows? := testRows?.orElse fun _ => base.testRows? }, args)

/-- Parse the command's flags, with `defaultLr` and `defaultBatch` (`parseOver`). -/
def parse (exeName : String) (defaultLr : Float) (defaultBatch : Nat) (cifar : Bool := true)
    (dropout : Bool := false) (args : List String) : Except String (Flags × List String) :=
  parseOver exeName
    { dataDir := "data", recipe := { lr := defaultLr }, batch := defaultBatch, protocol := {} } args
    cifar dropout

/-- The bytes of the augmentation file, one per sample of every minibatch. -/
def readAugment (path : System.FilePath) (expected : Nat) : IO ByteArray := do
  let bytes ← IO.FS.readBinFile path
  unless bytes.size ≥ expected do
    throw <| IO.userError s!"{path}: {bytes.size} codes for {expected} samples"
  pure bytes

/-! ## Classifiers on CIFAR-10 -/

/-- A CIFAR-10 classifier built at the minibatch size `batch`. -/
abbrev Classifier : Type 1 :=
  (batch : Nat) → nn.Builder (nn.Sequential [batch, 3, 32, 32] [batch, 10])

/-- Train `model` on CIFAR-10 under the protocol of the module docstring. -/
def runCIFAR (exeName : String) (model : Classifier) (runtime : Session.Config) (flags : Flags) :
    IO Unit := do
  let batch := flags.batch
  let pixels := 3 * 32 * 32
  let suffix := if flags.centered then "_centered" else ""
  let train ← loadSplit flags.dataDir "cifar10" "train" pixels suffix
  let test ← loadSplit flags.dataDir "cifar10" "test" pixels suffix
  let trainRows := flags.trainRows.getD train.rows
  unless batch ≤ trainRows && trainRows ≤ train.rows do
    throw <| IO.userError
      s!"{exeName}: --train-rows {trainRows} is below the batch {batch} or above the \
        {train.rows} rows"
  -- Training draws only from the first `trainRows` images.
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
    (rows? := some trainRows)
  let steps := flags.protocol.budget order.size
  let codes ← match flags.augment with
    | some path => some <$> readAugment path (steps * batch)
    | none => pure none
  let perEpoch := trainRows / batch
  let trainer := Trainer.create (model batch)
    { runtime with optimizer := flags.recipe.optimizerConfig, objective := .crossEntropy 1 }
  -- The schedule spans the recipe's updates (the order file), not a smoke run's `--steps`.
  let session ← trainer.open (scheduler := flags.recipe.schedule order.size)
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let images (s : Split) (rows : Array (Option Nat)) (code : Nat → Nat) :
      Tensor Float [batch, 3, 32, 32] :=
    Tensor.ofFlatFn fun idx =>
      let b := idx.val / pixels
      let k := idx.val % pixels
      match rows.getD b default with
      | some r =>
          let c := k / 1024
          let i := (k / 32) % 32
          let j := k % 32
          s.augmented 32 r (code b) c i j
      | none => 0
  let onehot (s : Split) (rows : Array (Option Nat)) : Tensor Float [batch, 10] :=
    Tensor.ofFlatFn fun idx =>
      match rows.getD (idx.val / 10) default with
      | some r => flags.recipe.target 10 (s.classOf r) (idx.val % 10)
      | none => 0
  -- Code 40 is the centred crop (dy = dx = 4) without a flip: the image itself.
  let accuracy : IO Float := do
    let mut correct := 0
    for chunk in [0:(test.rows + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        let r := chunk * batch + k
        if r < test.rows then some r else none
      let logits := (← session.predict (images test rows fun _ => 40)).toArray
      for k in [0:batch] do
        let r := chunk * batch + k
        if r < test.rows then
          if argmaxAt logits (k * 10) 10 == test.classOf r then correct := correct + 1
    pure (100 * correct.toFloat / test.rows.toFloat)
  let heldOut := min test.rows (flags.testRows?.getD test.rows)
  if flags.lossEvery == 0 && flags.testRows?.isSome then
    throw <| IO.userError <|
      s!"{exeName}: --test-rows sets the held-out loss's rows; give --loss-every"
  if flags.lossEvery != 0 && heldOut == 0 then
    throw <| IO.userError s!"{exeName}: the held-out loss needs at least one test row"
  let testLoss : IO Float := do
    let mut total := 0.0
    for chunk in [0:(heldOut + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        let r := chunk * batch + k
        if r < heldOut then some r else none
      let logits := (← session.predict (images test rows fun _ => 40)).toArray
      for k in [0:batch] do
        if let some r := rows.getD k default then
          let logit (c : Nat) : Float := logits.getD (k * 10 + c) 0
          let top := logit (argmaxAt logits (k * 10) 10)
          let mut sum := 0.0
          for c in [0:10] do
            sum := sum + Float.exp (logit c - top)
          total := total + (top + Float.log sum - logit (test.classOf r))
    pure (total / heldOut.toFloat)
  let logTestLoss (done : Nat) : IO Unit := do
    metrics.eval done [("test_loss", ← testLoss)] (withBits := true)
  if flags.lossEvery != 0 then logTestLoss 0
  for step in [0:steps] do
    let rows := (order.getD step default).map some
    let code : Nat → Nat := match codes with
      | some bytes => fun b => (bytes[step * batch + b]?.getD 0).toNat
      | none => fun _ => 40
    let b : Sample.Batch Float batch [3, 32, 32] [10] :=
      { input := images train rows code, target := onehot train rows }
    let _ ← metrics.update step (session.step b (loss := true))
    if flags.lossEvery != 0 && (step + 1) % flags.lossEvery == 0 then logTestLoss (step + 1)
    match flags.evalEvery? with
    | some every =>
        if (step + 1) % every == 0 then metrics.eval (step + 1) [("accuracy", ← accuracy)]
    | none =>
        if (step + 1) % perEpoch == 0 then
          metrics.eval (step + 1)
            [("epoch", ((step + 1) / perEpoch).toFloat), ("accuracy", ← accuracy)]
  if let some path := flags.saveFinal? then session.save path
  let final ← accuracy
  metrics.finish exeName steps [("accuracy", final)]
  IO.println s!"{exeName}: {steps} updates, test accuracy {final}%"

/-- VGG-11 (configuration A) on 32 × 32 images: five pooled stages leave `512 × 1 × 1` features,
then the paper's two hidden layers of 4,096 units with dropout 0.5. -/
abbrev vgg11Config (p : Float := 0.5) : nn.CNN.Config 2 :=
  nn.CNN.Config.vgg [1, 1, 2, 2, 2] (spatial := [32, 32]) (classCount := 10)
    (dropout := if p == 0 then none else some p)

/-- The vision transformer on CIFAR-10: 4 × 4 patches, six pre-norm blocks of width 192 with three
heads of 64 and a feed-forward width of 768, mean pooling. -/
abbrev vitConfig : nn.ViT.Config 2 :=
  { inChannels := 3
    spatial := [32, 32]
    patchEmbedding :=
      { outChannels := 192, kernel := ![4, 4], stride := ![4, 4], padLow := ![0, 0] }
    classCount := 10
    headCount := 3
    headWidth := 64
    feedForwardWidth := 768
    layerCount := 6 }

/-- `bench_vgg11`. -/
def mainVGG11 (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser "bench_vgg11" args (parse "bench_vgg11" 0.01 128 (dropout := true))
    (fun runtime => s!"bench_vgg11 (device={runtime.device.cliName})")
    (fun runtime flags =>
      runCIFAR "bench_vgg11" (fun batch => nn.cnn (vgg11Config flags.dropout) [batch]) runtime
        flags)
    pure

/-- `bench_vit`. -/
def mainViT (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser "bench_vit" args (parse "bench_vit" 0.01 128)
    (fun runtime => s!"bench_vit (device={runtime.device.cliName})")
    (runCIFAR "bench_vit" fun batch => nn.vit vitConfig [batch]) pure

/-- The 3072-1024-1024-10 ReLU MLP on CIFAR-10: a `nn.cnn` with no convolution stage. -/
abbrev cifarMLPConfig : nn.CNN.Config 2 :=
  { inChannels := 3, spatial := [32, 32], classCount := 10, stages := []
    head := { hiddenWidths := [1024, 1024], activation := .relu } }

/-- Three stages of a 3 × 3 convolution with padding 1, ReLU and 2 × 2 max pooling, into 32, 64 and
128 channels, and a linear head. -/
abbrev cifarCNNConfig : nn.CNN.Config 2 :=
  { inChannels := 3
    spatial := [32, 32]
    stages := [32, 64, 128].map fun c =>
      { block := { convolution := { outChannels := c, kernel := ![3, 3], padLow := ![1, 1] } }
        pooling := { kernel := ![2, 2], stride := ![2, 2] } }
    classCount := 10 }

/-- `bench_cifar_mlp`. -/
def mainCIFARMLP (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser "bench_cifar_mlp" args (parse "bench_cifar_mlp" 0.01 128)
    (fun runtime => s!"bench_cifar_mlp (device={runtime.device.cliName})")
    (runCIFAR "bench_cifar_mlp" fun batch => nn.cnn cifarMLPConfig [batch]) pure

/-- `bench_cifar_cnn`. -/
def mainCIFARCNN (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser "bench_cifar_cnn" args (parse "bench_cifar_cnn" 0.01 64)
    (fun runtime => s!"bench_cifar_cnn (device={runtime.device.cliName})")
    (runCIFAR "bench_cifar_cnn" fun batch => nn.cnn cifarCNNConfig [batch]) pure

/-! ## The MNIST autoencoder -/

/-- 784-400-20-400-784 with ReLU, the widths of PyTorch's MNIST VAE example. -/
abbrev aeConfig : nn.Generative.Config :=
  { dataWidth := 784, hiddenWidth := 400, latentWidth := 20 }

/-- The autoencoder with its sigmoid output, at the minibatch size `batch`. -/
def autoencoder (batch : Nat) : nn.Builder (nn.Sequential [batch, 784] [batch, 784]) :=
  nn.Sequential![nn.Generative.autoencoder aeConfig [batch], nn.op .sigmoid]

/-- Train the autoencoder on MNIST under the protocol of the module docstring. -/
def runAutoencoder (runtime : Session.Config) (flags : Flags) : IO Unit := do
  let exeName := "bench_autoencoder"
  let batch := flags.batch
  let train ← loadSplit flags.dataDir "mnist" "train" 784
  let test ← loadSplit flags.dataDir "mnist" "test" 784
  let order ← Data.readBatchOrder (← flags.protocol.requireOrder exeName) batch
    (rows? := some train.rows)
  let steps := flags.protocol.budget order.size
  let perEpoch := train.rows / batch
  let trainer := Trainer.create (autoencoder batch)
    { runtime with optimizer := flags.recipe.optimizerConfig, objective := .mse }
  let session ← trainer.open (scheduler := flags.recipe.schedule order.size)
  if let some path := flags.protocol.saveInit? then session.save path
  let metrics ← flags.protocol.openLog "bench-out"
  let images (s : Split) (rows : Array (Option Nat)) : Tensor Float [batch, 784] :=
    Tensor.ofFlatFn fun idx =>
      match rows.getD (idx.val / 784) default with
      | some r => s.pixel r (idx.val % 784)
      | none => 0
  let mse : IO Float := do
    let mut total := 0.0
    for chunk in [0:(test.rows + batch - 1) / batch] do
      let rows := (Array.range batch).map fun k =>
        let r := chunk * batch + k
        if r < test.rows then some r else none
      let out := (← session.predict (images test rows)).toArray
      for k in [0:batch] do
        if let some r := rows.getD k default then
          for p in [0:784] do
            let e := (out.getD (k * 784 + p) default) - test.pixel r p
            total := total + e * e
    pure (total / (test.rows * 784).toFloat)
  for step in [0:steps] do
    let x := images train ((order.getD step default).map some)
    let b : Sample.Batch Float batch [784] [784] := { input := x, target := x }
    let _ ← metrics.update step (session.step b (loss := true))
    if (step + 1) % perEpoch == 0 then
      metrics.eval (step + 1) [("epoch", ((step + 1) / perEpoch).toFloat), ("mse", ← mse)]
  if let some path := flags.saveFinal? then session.save path
  let final ← mse
  metrics.finish exeName steps [("mse", final)]
  IO.println s!"{exeName}: {steps} updates, test MSE {final}"

/-- `bench_autoencoder`. -/
def mainAutoencoder (args : List String) : IO UInt32 :=
  CLI.Training.runWithParser "bench_autoencoder" args
    (parse "bench_autoencoder" 0.01 128 (cifar := false))
    (fun runtime => s!"bench_autoencoder (device={runtime.device.cliName})") runAutoencoder pure

end TorchLeanExamples.Bench.Image

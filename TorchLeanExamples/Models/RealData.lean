/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Data.RealPaths
public import TorchLeanExamples.Models.TrainCommand
public import TorchLean.NN.Data.Dataset
public import TorchLean.NN.Data.Image
public import TorchLean.NN.Models.Generative
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Train

/-!
# Shared Real-Data Helpers for Model Examples

The model examples train on real data. The pieces they share live here: the CIFAR-10 and
ImageNet-style NPY image sets (`ImageSet`) and their one loader (`ImageSet.loader`, whose batches
`Data.Image.cropTopLeft?` crops), the flag parsers for those datasets and for household-power
forecasting windows, a local text-corpus reader, the Auto MPG table, and the "how to prepare data"
hints.

`scripts/datasets/download_example_data.py` prepares the data files, except the ImageNet-style
arrays, which come from `scripts/datasets/torchlean_data_convert.py`. A missing input stops the
command with a preparation hint, so no example trains on synthetic tensors by accident.
-/

@[expose] public section


namespace TorchLeanExamples.Models.RealData
open TorchLean

/-- Number of channels in the prepared CIFAR-10 image tensors. -/
def cifarChannels : Nat := 3

/-- Height of the prepared CIFAR-10 image tensors. -/
def cifarHeight : Nat := 32

/-- Width of the prepared CIFAR-10 image tensors. -/
def cifarWidth : Nat := 32

/-- Number of CIFAR-10 classes, hence the width of one-hot targets. -/
def cifarClasses : Nat := 10

/-- Default row budget for CIFAR-10 model example commands. -/
def defaultCIFARRows : Nat := 1

/-- Number of channels in converted ImageNet-style image tensors. -/
def imageNet64Channels : Nat := 3

/-- Height of converted ImageNet-style image tensors. -/
def imageNet64Height : Nat := 64

/-- Width of converted ImageNet-style image tensors. -/
def imageNet64Width : Nat := 64

/-- Number of ImageNet-style classes expected by the converted label path. -/
def imageNet64Classes : Nat := 1000

/-- Default row budget for ImageNet64 model example runs. -/
def defaultImageNet64Rows : Nat := 200

/-- `cifarChannels` is positive. -/
instance : NeZero cifarChannels := ⟨by decide⟩
/-- `cifarHeight` is positive. -/
instance : NeZero cifarHeight := ⟨by decide⟩
/-- `cifarWidth` is positive. -/
instance : NeZero cifarWidth := ⟨by decide⟩
/-- `cifarClasses` is positive. -/
instance : NeZero cifarClasses := ⟨by decide⟩
/-- `imageNet64Channels` is positive. -/
instance : NeZero imageNet64Channels := ⟨by decide⟩
/-- `imageNet64Height` is positive. -/
instance : NeZero imageNet64Height := ⟨by decide⟩
/-- `imageNet64Width` is positive. -/
instance : NeZero imageNet64Width := ⟨by decide⟩
/-- `imageNet64Classes` is positive. -/
instance : NeZero imageNet64Classes := ⟨by decide⟩

/-- Shape of one CIFAR-10 image after conversion to channel-first layout. -/
abbrev cifarImageShape : Shape :=
  [cifarChannels, cifarHeight, cifarWidth]

/-- One-hot CIFAR-10 target shape. -/
abbrev cifarTarget : Shape :=
  [cifarClasses]

/-- ImageNet-style converted image shape used by the higher-resolution diffusion example. -/
abbrev imageNet64Image : Shape :=
  [imageNet64Channels, imageNet64Height, imageNet64Width]

/--
One-hot target shape for ImageNet-style folders.

The diffusion example ignores labels, but reusing `Data.LabeledSource` keeps the data path identical
to the supervised examples and lets class-directory conversion catch malformed labels early.
-/
abbrev imageNet64Target : Shape :=
  [imageNet64Classes]

/--
A labeled image dataset prepared as NPY arrays: its name in messages, the shape of one image, the
number of classes, its default image and label files, the hint printed when a file is missing, and
the advice added when the arrays fail to load. How many rows to read is a command option.
-/
structure ImageSet where
  /-- Name in messages, such as `CIFAR-10`. -/
  name : String
  /-- Shape of one image, channel first. -/
  imageShape : Shape
  /-- Number of classes, the width of the one-hot targets. -/
  classes : Nat
  /-- Default image file. -/
  xPath : System.FilePath
  /-- Default label file. -/
  yPath : System.FilePath
  /-- Printed when a file is missing. -/
  missingHint : String
  /-- Added when the arrays fail to load. -/
  recoveryHint : String

/-- CIFAR-10 as `scripts/datasets/download_example_data.py --cifar10` prepares it. -/
def cifar10 : ImageSet where
  name := "CIFAR-10"
  imageShape := cifarImageShape
  classes := cifarClasses
  xPath := Data.RealPaths.cifar10TrainX
  yPath := Data.RealPaths.cifar10TrainY
  missingHint :=
    "Prepare real CIFAR-10 arrays with:\n" ++
    "  python3 scripts/datasets/download_example_data.py --cifar10\n" ++
    "Then rerun the model command."
  recoveryHint :=
    "to regenerate the prepared slice, run:\n" ++
    "  python3 scripts/datasets/download_example_data.py --cifar10"

/-- An ImageNet-style 64x64 subset as `scripts/datasets/torchlean_data_convert.py image-folder`
prepares it. The converter is the trust boundary for image decoding and resizing; the loader checks
the tensor shape and class range of what it reads. -/
def imageNet64 : ImageSet where
  name := "ImageNet64"
  imageShape := imageNet64Image
  classes := imageNet64Classes
  xPath := Data.RealPaths.imageNet64TrainX
  yPath := Data.RealPaths.imageNet64TrainY
  missingHint :=
    "Prepare an ImageNet-style 64x64 subset with:\n" ++
    "  python3 scripts/datasets/torchlean_data_convert.py image-folder \\\n" ++
    "    --input /path/to/imagenet/train \\\n" ++
    "    --x-output data/real/imagenet64/imagenet64_train_X.npy \\\n" ++
    "    --y-output data/real/imagenet64/imagenet64_train_y.npy \\\n" ++
    "    --height 64 --width 64 --labels-from-dirs --limit 2000\n" ++
    "This path expects a local ImageNet-style image-folder dataset."
  recoveryHint :=
    "to create ImageNet64 arrays, run the image-folder converter described in the error hint."

/-- Error message shown when a text-model example cannot find a corpus. -/
def missingTextHint : String :=
  Data.RealPaths.missingTinyShakespeareHint ++ "\nor pass --data-file PATH."

/-- Error message shown when the Auto MPG CSV is missing. -/
def missingAutoMPGHint : String :=
  "Prepare the Auto MPG CSV with:\n" ++
  "  python3 scripts/datasets/download_example_data.py --auto-mpg\n" ++
  "Then rerun the model command."

/-- Auto MPG has seven numeric predictors after dropping `car_name`. -/
def autoMPGFeatures : Nat := 7

/-- The prepared Auto MPG CSV at `path` as batches of `batchSize` rows of the seven predictors and
the normalized miles per gallon, its header skipped and its rows shuffled with `seed`. The trainer
picks the device and the arithmetic, native or IEEE-reference binary32, and converts the rows when
it materializes the dataset, so one dataset value serves CPU and CUDA runs. -/
def autoMPG (path : System.FilePath) (batchSize seed : Nat) :
    Data.Dataset [batchSize, autoMPGFeatures] [batchSize, 1] :=
  Data.fromCSV path batchSize autoMPGFeatures 1 (csvOptions := { skipHeader := true })
    (shuffle := true) (seed := seed)

/-- Error message shown when the household-power forecasting dataset is missing. -/
def missingHouseholdPowerHint : String :=
  "Prepare the household-power forecasting windows with:\n" ++
  "  python3 scripts/datasets/download_example_data.py --household-power " ++
  "--household-power-windows 512\n" ++
  "Then rerun the model command."

/-- Parse the shared NPY data flags with CIFAR-10's default paths and row count filled in. -/
def parseCIFAR (args : List String) :
    Except String (Options.NPY × List String) :=
  Options.NPY.parse args cifar10.xPath cifar10.yPath defaultCIFARRows

/--
Parse the shared flags for an ImageNet-style 64x64 NPY dataset, with 200 rows by default.

`scripts/datasets/torchlean_data_convert.py image-folder` produces the input. The converter handles
JPEG/PNG decoding, RGB conversion, resizing, class-directory labels and the final NCHW layout, so
Lean reads only plain `.npy` tensors.
-/
def parseImageNet64 (args : List String) :
    Except String (Options.NPY × List String) :=
  Options.NPY.parse args imageNet64.xPath imageNet64.yPath defaultImageNet64Rows

end TorchLeanExamples.Models.RealData

namespace TorchLeanExamples.Models.Options.Forecast
open TorchLean

/--
Parse the household-power forecasting flags: `--data-dir`, a positive `--windows` (default
`defaultWindows`), `--report-offset` (default `defaultReportOffset`), and `--x` and `--y`, whose
defaults sit under `--data-dir`.
-/
def parse
    (exeName : String)
    (args : List String)
    (defaultWindows : Nat := 512)
    (defaultReportOffset : Nat := 96) :
    Except String (Options.Forecast × List String) := do
  let (dataDir, args) ← CLI.takePathFlag args "data-dir"
    (default := Data.RealPaths.defaultDataDir)
  let (windows, args) ← CLI.takePositiveNatFlag args exeName "windows" (default := defaultWindows)
  let (reportOffset, args) ← CLI.takeNatFlag args "report-offset" (default := defaultReportOffset)
  let (xPath, args) ←
    CLI.takePathFlag args "x" (default := (Data.RealPaths.householdPowerX dataDir))
  let (yPath, args) ←
    CLI.takePathFlag args "y" (default := (Data.RealPaths.householdPowerY dataDir))
  pure ({ xPath := xPath
          yPath := yPath
          windows := windows
          reportOffset := reportOffset }, args)

end TorchLeanExamples.Models.Options.Forecast

namespace TorchLeanExamples.Models.RealData
open TorchLean

namespace ImageSet

/-- The first `data.nRows` rows of `data.xPath` and `data.yPath`, as labeled images of `set`. -/
def source (set : ImageSet) (data : Options.NPY) : Data.LabeledSource :=
  Data.LabeledSource.fromFiles data.xPath data.yPath data.nRows set.imageShape set.classes

/-- Fail with `set.missingHint` unless both files of `data` exist. -/
def requireFiles (set : ImageSet) (exeName : String) (data : Options.NPY) : IO Unit :=
  Data.requirePairedFiles exeName
    s!"{set.name} images" data.xPath s!"{set.name} labels" data.yPath set.missingHint

/-- Check that both files of `data` exist, load `set.source data` and wrap it in a loader of
batches of `batchSize`, shuffled from `seed`; `Data.Loader.firstBatch` and `Data.Loader.nextEpoch`
take its batches. A failed load names `--n-total` and `set.recoveryHint`. -/
def loader (set : ImageSet) (exeName : String) (batchSize seed : Nat) (data : Options.NPY) :
    IO (Data.Loader Float batchSize set.imageShape [set.classes]) := do
  set.requireFiles exeName data
  let samples ←
    try
      (set.source data).load (α := Float)
    catch error =>
      throw <| IO.userError <|
        s!"{exeName}: failed to load {set.name} arrays for --n-total {data.nRows}.\n" ++
        s!"{error}\n" ++
        "If your local .npy files contain fewer rows, pass --n-total with that row count; " ++
        set.recoveryHint
  pure (Data.Loader.fromStream samples batchSize (shuffle := true) (seed := seed))

end ImageSet

/-- TrainLog notes for NPY training: the dataset name, paths and row count, the batch size, then
`extra`. -/
def trainingNotes (dataset : String) (batchSize : Nat)
    (flags : Options.Training Options.NPY) (extra : Array String := #[]) :
    Array String :=
  Options.NPY.logNotes flags.data dataset ++
  #[s!"batch={batchSize}"]
  ++ extra

/-- Train a cropped CIFAR classifier with the examples' shared Adam and cross-entropy policy, on
minibatches of `--batch-size` images: `model batch` is built at that batch, so one forward and
backward pass covers a minibatch, and `--accumulate` minibatches are averaged into each update. -/
def trainCIFARClassifier (cropHeight cropWidth : Nat)
    (exeName logTitle : String)
    (model : (batch : Nat) → nn.Builder (nn.Sequential
      [batch, cifarChannels, cropHeight, cropWidth] [batch, cifarClasses]))
    (runtime : Session.Config) (flags : Options.Training Options.NPY)
    (extraNotes : Array String := #[]) : IO Trainer.Report := do
  let batchSize := flags.training.batchSize
  let loader ← cifar10.loader exeName batchSize runtime.seed flags.data
  let epoch ← CLI.orThrow exeName <|
    Data.Loader.nextEpoch exeName loader (requireBatch := true)
  let batches ← epoch.batches.toArray.mapM fun sample =>
    CLI.orThrow exeName <| Data.Image.cropSample? cropHeight cropWidth sample
  let trainer :=
    Trainer.create (model batchSize) <|
      { runtime with
          optimizer := optim.adam { lr := flags.training.lr }
          objective := .crossEntropy 1 }
  let trained ← trainer.train
    (Data.fromSamples batches)
    (flags.training.toTrainOptions
      (logTitle := logTitle)
      (logNotes := trainingNotes "cifar10" batchSize flags extraNotes))
  pure trained.report

/--
Load the first CIFAR minibatch of `data`, flatten each channel-first image and keep its first
`config.dataWidth` values, a plain prefix of the image buffer. A width above the 3072 values of a
full image is an error.
-/
def loadCifarFeatureBatch (batchSize : Nat) (config : nn.Generative.Config)
    (exeName : String) (data : Options.NPY) (seed : Nat) :
    IO (Tensor Float (config.dataShape [batchSize])) := do
  let loader ← cifar10.loader exeName batchSize seed data
  let batchSample ← CLI.orThrow exeName <| Data.Loader.firstBatch exeName loader
  if hData : config.dataWidth ≤ cifarImageShape.size then
    pure <| Tensor.mapLeading [batchSize]
      (fun image => (Tensor.narrow image ⟨0, by simp⟩ 0 config.dataWidth
        (by simpa [Shape.extent, cifar10] using hData) : Tensor Float [config.dataWidth]))
      (Tensor.flatten [batchSize] batchSample.input)
  else
    throw <| IO.userError
      (s!"{exeName}: requested feature width {config.dataWidth} "
        ++ s!"exceeds CIFAR image size {cifarImageShape.size}")

/--
One-sample dataset for compact vector generative models, built from a flattened CIFAR batch.

It loads one real CIFAR batch of `data`, keeps the first `config.dataWidth` values of each image
and turns them into one supervised sample with `sampleOfFeatures`. The sample is built in `Float`,
and `Data.fromSampleIO` casts it with `ofFloat` to the runtime's scalar type when the trainer
materializes the dataset, so the command runs on the ordinary runtime backends.
-/
def cifarFeatureDataset {τ : Shape}
    (batchSize : Nat)
    (config : nn.Generative.Config)
    (exeName : String)
    (sampleOfFeatures : Tensor Float (config.dataShape [batchSize]) →
      Sample.Supervised Float (config.dataShape [batchSize]) τ)
    (data : Options.NPY) (seed : Nat) :
    Data.Dataset (config.dataShape [batchSize]) τ :=
  Data.fromSampleIO do
    let x ← loadCifarFeatureBatch batchSize config exeName data seed
    pure (sampleOfFeatures x)

end TorchLeanExamples.Models.RealData

namespace TorchLeanExamples.Models.RealData.Corpus
open TorchLean

/-- Help lines for the text-corpus flags `--data-file` and `--tiny-shakespeare`. -/
def help : Array String :=
  #[ "  --data-file PATH      read a local UTF-8 text corpus"
  , "  --tiny-shakespeare    use data/real/text/tiny_shakespeare.txt"
  ]

/--
Parse the shared `--data-file` flag of the local text-model examples, which defaults to the Tiny
Shakespeare corpus.

`--tiny-shakespeare` is accepted and dropped, so it selects that default unless `--data-file` is
also given.
-/
def parse (args : List String) :
    Except String (System.FilePath × List String) := do
  let args := args.filter (fun a => a != "--tiny-shakespeare")
  CLI.takePathFlag args "data-file" (default := Data.RealPaths.tinyShakespeare)

/-- Read the selected text corpus. A missing file fails with
`TorchLeanExamples.Models.RealData.missingTextHint`, and an empty file fails with its path. -/
def read (exeName : String) (path : System.FilePath) :
    IO String := do
  unless (← path.pathExists) do
    throw <| IO.userError s!"{exeName}: missing text corpus: {path}\n{RealData.missingTextHint}"
  let text ← IO.FS.readFile path
  if text.isEmpty then
    throw <| IO.userError s!"{exeName}: empty text corpus: {path}"
  pure text

/-- Text corpus selection plus the number of causal training windows to expose. -/
structure Options where
  /-- Selected UTF-8 corpus. -/
  corpus : System.FilePath
  /-- Number of approximately evenly spaced windows in the finite training dataset. -/
  windows : Nat
deriving Repr

section

open Corpus.Options (corpus windows)

/-- Help lines for the corpus flags plus `--windows N`, whose help shows `defaultWindows`. -/
def Options.help (defaultWindows : Nat) : Array String :=
  Corpus.help ++
    #[s!"  --windows N           corpus windows available to training (default: {defaultWindows})"]

/-- Parse a text corpus and a positive `--windows` count. -/
def Options.parse (exeName : String) (defaultWindows : Nat)
    (args : List String) :
    Except String (Corpus.Options × List String) := do
  let (corpus, args) ← Corpus.parse args
  let (windows, args) ←
    CLI.takePositiveNatFlag args exeName "windows" (default := defaultWindows)
  pure ({ corpus, windows }, args)

/-- Read the selected text corpus. -/
def Options.read (exeName : String) (flags : Corpus.Options) :
    IO String :=
  Corpus.read exeName flags.corpus

end

end TorchLeanExamples.Models.RealData.Corpus

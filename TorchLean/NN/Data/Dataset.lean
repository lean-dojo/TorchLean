/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Data.Loader

/-!
# Datasets

`Data.Dataset input target classes indices` is the supervised-data type that `TorchLean.Trainer` and
custom loops consume. Its targets are tensors in the scalar type, or class indices in `Fin c` for
`classes := some c`, and its inputs tensors in the scalar type, or index tensors in `Fin n` for
`indices := some n`, such as token ids (`Sample.Entry`). A dataset holds `Float` data or a sample
builder generic in the scalar type, and the trainer materializes it in the arithmetic the run
selects: building the samples and converting them both wait until training begins, so one dataset
serves every executable arithmetic the trainer supports. Class indices and index inputs are never
converted. The materialized value is a finite `Data.SampleStream`, which produces samples by index
without storing them all.

`fromTensors`, `fromLabels`, `fromSamples` and `generate` build datasets in memory, `fromCSV`,
`fromSupervisedSource` and `fromLabeledSource` read files, `batch` transforms a dataset, and
`randomSplit` splits one realization of it.
-/

@[expose] public section

namespace TorchLean

namespace Data

/-- Supervised data with statically known input and target shapes, materialized in the arithmetic
the trainer selects (`Dataset.materialize`). Its targets are in the scalar type, or class indices
in `Fin c` for `classes := some c`, and its inputs likewise in the scalar type, or index tensors
in `Fin n` for `indices := some n`, such as token ids (`Sample.Entry`). -/
inductive Dataset (input target : Shape) (classes : Option Nat := none)
    (indices : Option Nat := none) where
  /-- Samples loaded in `Float`, which every arithmetic converts with `ofFloat` entry by entry. -/
  | float (load : IO (Data.SampleStream
      (Sample.Supervised (Sample.Entry Float indices) input target (Sample.Entry Float classes))))
  /-- Samples built in the arithmetic the trainer selects. -/
  | generic (materialize :
      {α : Type} → [TorchLean.Storage α] → [Context α] → [FromFloat α] →
        IO (Data.SampleStream
          (Sample.Supervised (Sample.Entry α indices) input target (Sample.Entry α classes))))

namespace Dataset

/-- The finite sample stream in the runtime arithmetic `α`, built once the trainer selects it: a
`Float` dataset with every entry rounded by `convert`, `ofFloat` entry by entry unless a caller
passes the same rounding compiled for its `α`, its class indices and index inputs unchanged
(`Sample.Entry.mapTensor`), and a generic dataset built in `α`. -/
def materialize {input target : Shape} {classes indices : Option Nat}
    (data : Dataset input target classes indices) {α : Type}
    [TorchLean.Storage α] [Context α] [FromFloat α]
    (convert : {s : Shape} → Tensor Float s → Tensor α s :=
      fun tensor => Tensor.map ofFloat tensor) :
    IO (Data.SampleStream
      (Sample.Supervised (Sample.Entry α indices) input target (Sample.Entry α classes))) :=
  match data with
  | .float load =>
    (·.map (Sample.Supervised.map (Sample.Entry.mapTensor convert indices)
      (Sample.Entry.mapTensor convert classes))) <$> load
  | .generic materialize => materialize (α := α)

/-- The dataset whose samples are `f` of those of `data`, applied where they are built: in `Float`,
before the conversion, for a `Float` dataset. Collating samples commutes with that conversion, so
`batch` produces the same samples either way. -/
def andThen {input target input' target' : Shape} {classes indices : Option Nat}
    (data : Dataset input target classes indices)
    (f : {α : Type} → [TorchLean.Storage α] →
      SampleStream
        (Sample.Supervised (Sample.Entry α indices) input target (Sample.Entry α classes)) →
      IO (SampleStream
        (Sample.Supervised (Sample.Entry α indices) input' target' (Sample.Entry α classes)))) :
    Dataset input' target' classes indices :=
  match data with
  | .float load => .float (load >>= f)
  | .generic materialize => .generic fun {α} _ _ _ => materialize (α := α) >>= f

end Dataset

/--
Dataset from an indexed stream of `Float` samples. Samples are built and cast when accessed, so
generated windows need not be collected into an array before training begins.
-/
def fromStream {σ τ : Shape}
    (values : SampleStream (Sample.Supervised Float σ τ)) : Data.Dataset σ τ :=
  .float (pure values)

/--
Dataset from an indexed stream of samples whose inputs are index tensors in `Fin n`, such as token
windows, and whose targets are class indices in `Fin classes`, such as next tokens: both are data
of the objective and never converted to the scalar. For index inputs against a target in the
scalar, `.float (pure values)` at the type `Data.Dataset σ τ none (some n)` builds the dataset.

Example:
```lean
-- Two windows of three tokens over four tokens, each against the window shifted by one.
def dataset : Data.Dataset [3] [3] (some 4) (some 4) :=
  Data.fromIndexStream <| Data.SampleStream.fromArray
    #[{ input := [0, 1, 2], target := [1, 2, 3] }, { input := [3, 2, 1], target := [2, 1, 0] }]
```
-/
def fromIndexStream {σ τ : Shape} {n classes : Nat}
    (values : SampleStream (Sample.Supervised (Fin n) σ τ (Fin classes))) :
    Data.Dataset σ τ (some classes) (some n) :=
  .float (pure values)

/--
Supervised dataset from batched `Float` tensors, the typed counterpart of PyTorch's
`TensorDataset(inputs, targets)`. The common leading dimension counts samples, and the remaining
input and target dimensions stay in the result type.

Most tutorials and file loaders use this: the `Float` data is cast into the arithmetic that the
command selects with `--arithmetic`.

Example:
```lean
-- Four samples of a two-feature regression problem. The leading `4` counts samples.
def inputs : Tensor Float [4, 2] :=
  [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

def targets : Tensor Float [4, 1] := [[0.0], [1.0], [1.0], [0.0]]

-- The dataset type records the shape of one sample; the sample count is not part of it.
def dataset : Data.Dataset [2] [1] := Data.fromTensors inputs targets
```
-/
def fromTensors
    {n : Nat} {σ τ : Shape}
    (inputs : Tensor Float (Shape.dim n σ))
    (targets : Tensor Float (Shape.dim n τ)) :
    Data.Dataset σ τ :=
  fromStream <| SampleStream.mk n fun sampleIndex =>
    { input := Tensor.unstack inputs sampleIndex
      target := Tensor.unstack targets sampleIndex }

/--
Classification dataset from batched `Float` inputs and class indices, the typed counterpart of
PyTorch's `TensorDataset(inputs, labels)` with integer labels. The common leading dimension counts
samples; a sample's labels have the shape `τ` of its logits without the class axis, and they stay
indices in `Fin classes` in every arithmetic, so a trainer whose target is
`autograd.Model.Target.labels` reads them as data.

Example:
```lean
-- Four samples of two features, each labelled with one of three classes.
def inputs : Tensor Float [4, 2] :=
  [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

def labels : Tensor (Fin 3) [4] := [0, 1, 1, 2]

def dataset : Data.Dataset [2] [] (some 3) := Data.fromLabels inputs labels
```
-/
def fromLabels
    {n classes : Nat} {σ τ : Shape}
    (inputs : Tensor Float (Shape.dim n σ))
    (labels : Tensor (Fin classes) (Shape.dim n τ)) :
    Data.Dataset σ τ (some classes) :=
  .float <| pure <| SampleStream.mk n fun sampleIndex =>
    { input := Tensor.unstack inputs sampleIndex
      target := Tensor.unstack labels sampleIndex }

/--
Supervised dataset from a sample builder that is generic in the scalar type `α`.

Use this when Lean code generates the samples itself. Sequence windows, synthetic PDE batches and
task-specific examples keep their own sample logic and still return a standard `Data.Dataset`.

Example:
```lean
-- The samples are computed in Lean, with nothing read from disk. `α` stays abstract, so the
-- same builder works for a `native` run and an `ieee` run.
def dataset : Data.Dataset [1] [1] :=
  Data.generate fun {_α} _ _ _ =>
    Array.ofFn (n := 8) fun (i : Fin 8) =>
      let x := i.val.toFloat
      { input := Tensor.map ofFloat ([x] : Tensor Float [1])
        target := Tensor.map ofFloat ([2.0 * x] : Tensor Float [1]) }
```
-/
def generate
    {σ τ : Shape}
    (generateSamples : {α : Type} → [TorchLean.Storage α] →
      [Context α] → [FromFloat α] →
      Array (Sample.Supervised α σ τ)) :
    Data.Dataset σ τ :=
  .generic fun {α} _ _ => pure <| TorchLean.Data.SampleStream.fromArray (generateSamples (α := α))

/--
Dataset from an in-memory array of `Float` supervised samples.

External data enters Lean as `Float`, and the conversion to the trainer's arithmetic happens
inside the dataset.

Example:
```lean
def samples : Array (Sample.Supervised Float [2] [1]) :=
  #[{ input := [0.0, 1.0], target := [1.0] },
    { input := [1.0, 1.0], target := [0.0] }]

def dataset : Data.Dataset [2] [1] := Data.fromSamples samples
```
-/
def fromSamples
    {σ τ : Shape}
    (values : Array (Sample.Supervised Float σ τ)) :
    Data.Dataset σ τ :=
  fromStream (SampleStream.fromArray values)

/--
Build a dataset from one concrete `Float` sample.

Example:
```lean
-- One sample is enough to smoke-test a model end to end.
def dataset : Data.Dataset [2] [1] :=
  Data.fromSample { input := [1.25, -2.5], target := [3.75] }
```
-/
def fromSample
    {σ τ : Shape}
    (sample : Sample.Supervised Float σ τ) :
    Data.Dataset σ τ :=
  fromStream (SampleStream.mk 1 fun _ => sample)

/--
Defer building one `Float` sample until the dataset is materialized, for a sample read from a
file or produced at run time. The trainer keeps the arithmetic and backend choice through
`Trainer.RunConfig` and `Trainer.TrainOptions`.

Example:
```lean
-- The file is read when the trainer materializes the dataset, so elaborating this definition
-- never touches the disk.
def dataset (path : System.FilePath) : Data.Dataset [2] [1] :=
  Data.fromSampleIO do
    let input : Tensor Float [2] ← Tensor.load path
    pure { input := input, target := [3.75] }
```
-/
def fromSampleIO
    {σ τ : Shape}
    (loadSample : IO (Sample.Supervised Float σ τ)) :
    Data.Dataset σ τ :=
  .float do
    let sample ← loadSample
    pure <| TorchLean.Data.SampleStream.fromArray #[sample]

/-- Shuffle when `shuffle` is set, then collate, naming `context` in batch validation errors. -/
def collateShuffled {α γ : Type} [Storage α] [Storage γ] {σ τ : Shape}
    (context : String) (batchSize : Nat) (shuffle : Bool) (seed : Nat)
    (samples : SampleStream (Sample.Supervised α σ τ γ)) :
    IO (SampleStream (Sample.Batch α batchSize σ τ γ)) :=
  let samples := if shuffle then SampleStream.shuffled seed samples else samples
  IO.ofExcept <| (collateStream batchSize samples).mapError fun message => s!"{context}: {message}"

/--
Group an unbatched supervised dataset into `batchSize`-sample batches, for examples whose model
owns the batch axis.

The result prepends `batchSize` to both sample shapes, so it goes straight to `Trainer.create` with
a batched model. Samples are shuffled by `seed` unless `shuffle := false`, and a final partial batch
is dropped.

Example:
```lean
def batched (dataset : Data.Dataset [2] [1]) :
    Data.Dataset [4, 2] [4, 1] :=
  Data.batch 4 dataset (shuffle := true) (seed := 0)
```
-/
def batch
    {σ τ : Shape} {classes indices : Option Nat} (batchSize : Nat)
    (dataset : Data.Dataset σ τ classes indices)
    (shuffle : Bool := true) (seed : Nat := 0) :
    Data.Dataset (Shape.dim batchSize σ) (Shape.dim batchSize τ) classes indices :=
  dataset.andThen fun samples => collateShuffled "Data.batch" batchSize shuffle seed samples

/-- The two parts of one realization of a dataset in the arithmetic `α`: the samples selected for
training and the rest, held out for testing or validation. -/
structure DatasetSplit (α : Type) [TorchLean.Storage α] (input target : Shape)
    (classes : Option Nat := none) (indices : Option Nat := none) where
  /-- Samples selected for training. -/
  train : Data.SampleStream
    (Sample.Supervised (Sample.Entry α indices) input target (Sample.Entry α classes))
  /-- Samples held out for testing or validation. -/
  test : Data.SampleStream
    (Sample.Supervised (Sample.Entry α indices) input target (Sample.Entry α classes))

/--
Materialize a dataset once in the arithmetic `α` and split that realization deterministically:
`trainSize` samples for training and the rest held out, the two parts of
`SampleStream.randomSplitAt seed trainSize`. The parts are streams over the one realization, so
they partition it even when the source returns different samples on each materialization, and
reading a sample evaluates the source stream at its permuted index, with no copy. A `trainSize`
above the sample count is an error.

Analogue of `torch.utils.data.random_split`. To train on the parts, split at `Float` and wrap a
part as the dataset `.float (pure split.train)`, which the trainer converts like any `Float`
dataset, class labels included.

Example:
```lean
-- The seed fixes the held-out positions of the realization, so a dataset that materializes the
-- same samples in the same order holds out the same ones on every machine.
def evaluateHeldOut (dataset : Data.Dataset [2] [] (some 3))
    (evaluate : Data.Dataset [2] [] (some 3) → IO Float) : IO Float := do
  let split ← Data.randomSplit (α := Float) 3 dataset (seed := 17)
  evaluate (.float (pure split.test))
```
-/
def randomSplit {α : Type} [TorchLean.Storage α] [Context α] [FromFloat α] {σ τ : Shape}
    {classes indices : Option Nat} (trainSize : Nat) (dataset : Data.Dataset σ τ classes indices)
    (seed : Nat := 0) :
    IO (DatasetSplit α σ τ classes indices) := do
  let samples ← dataset.materialize (α := α)
  if trainSize > samples.size then
    throw <| IO.userError
      (s!"Data.randomSplit: requested split {trainSize}, "
        ++ s!"but dataset only has {samples.size} samples")
  let split := SampleStream.randomSplitAt seed trainSize samples
  pure { train := split.selected, test := split.remaining }

/--
Load a numeric CSV table as a dataset of `batchSize`-row regression batches. Each row holds
`inputWidth` feature columns followed by `targetWidth` target columns, and the batches fit a model
with input shape `[batchSize, inputWidth]` and output shape `[batchSize, targetWidth]`. Shuffling
and the dropped partial batch follow `batch`.

Example:
```lean
-- Three columns per row: two features then one target, delivered as batches of eight.
def dataset : Data.Dataset [8, 2] [8, 1] :=
  Data.fromCSV "data/table.csv" (batchSize := 8) (inputWidth := 2) (targetWidth := 1)
```
-/
def fromCSV
    (path : System.FilePath) (batchSize inputWidth targetWidth : Nat)
    (csvOptions : CSV.Options := {}) (shuffle : Bool := true)
    (seed : Nat := 0) :
    Data.Dataset [batchSize, inputWidth] [batchSize, targetWidth] :=
  .generic fun {α} _ => do
    let source : TabularSupervisedSource := { path, inputWidth, targetWidth, csvOptions }
    let samples ← source.load (α := α)
    collateShuffled "Data.fromCSV" batchSize shuffle seed samples

/--
Supervised regression dataset from a `SupervisedSource`, the file-backed analogue of
`torch.utils.data.TensorDataset(X, Y)` for tensor targets. The source records where the batched
features and targets live, and the trainer loads them in the arithmetic it selects.

Example:
```lean
def source : Data.SupervisedSource :=
  Data.SupervisedSource.fromFiles "data/inputs.npy" "data/targets.npy"
    (sampleCount := 64) (inputShape := [16]) (targetShape := [1])

def dataset : Data.Dataset [16] [1] := Data.fromSupervisedSource source
```
-/
def fromSupervisedSource (source : SupervisedSource) :
    Data.Dataset source.inputShape source.targetShape :=
  .generic fun {α} _ => source.load (α := α)

/--
One-hot classification dataset from a `LabeledSource`, the file-backed analogue of
`torch.utils.data.TensorDataset` with integer labels. The trainer loads the features and labels
in the arithmetic it selects.

Example:
```lean
def source : Data.LabeledSource :=
  Data.LabeledSource.fromFiles "data/images.npy" "data/labels.npy"
    (sampleCount := 64) (inputShape := [3, 8, 8]) (classCount := 10)

-- Labels are one-hot encoded on load, so the target shape is `[classCount]`.
def dataset : Data.Dataset [3, 8, 8] [10] := Data.fromLabeledSource source
```
-/
def fromLabeledSource (source : LabeledSource) :
    Data.Dataset source.inputShape [source.classCount] :=
  .generic fun {α} _ => source.load (α := α)

end Data

end TorchLean

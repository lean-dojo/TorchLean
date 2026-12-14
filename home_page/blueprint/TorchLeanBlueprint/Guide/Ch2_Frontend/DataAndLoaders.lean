import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLean.NN.Text.GPT2BPE.Merge
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: datasets, loaders, batching and their shape invariants. -/

#doc (Manual) "Data and Loaders" =>
%%%
tag := "datasets-loaders"
file := "Data-and-Loaders"
%%%

A model's type fixes the shape of one input and one output, so a dataset must supply samples of
exactly those shapes. Data starts in less structured forms: rows of a CSV file, arrays in an NPY
file, text tokens, simulator output or tensors generated on demand. A loader parses the source and
checks its dimensions once. From then on every sample has a typed shape, and the training loop
relies on it at every step.

Three levels have to be kept apart: source rows, dataset items and model axes. Two feature columns
and one target column of a table become a pair of tensors of shapes `[2]` and `[1]`. A loader may
then stack five such pairs into one item of shapes `[5, 2]` and `[5, 1]`. Neither the number of
rows in the file nor the batch size changes the meaning of a feature, and that is what lets the
same training loop consume an in-memory table or a checked file.

The same dataset type covers in-memory tensors, CSV and NPY files, next-token windows over
GPT-2 byte-level BPE tokens, tensor minibatches and generated streams.

# The Dataset Type

The trainer consumes a value of type

```
-- The two shape parameters describe one input item and one
-- target item.
Data.Dataset input target
```

The shape parameters describe one training item. The scalar type is chosen later, when the dataset
is materialized:

```lean (name := dlDatasetType)
#check @Data.Dataset.materialize
```

```leanOutput dlDatasetType (whitespace := lax)
@Data.Dataset.materialize : {input target : Shape} →
  {classes indices : Option ℕ} →
    Data.Dataset input target classes indices →
      {α : Type} →
        [inst : Storage α] →
          [Context α] →
            [inst_2 : FromFloat α] →
              (optParam ({s : Shape} → Tensor Float s → Tensor α s) fun {s} tensor =>
                  Tensor.map (fun x => ofFloat x) tensor) →
                IO
                  (Data.SampleStream
                    (Sample.Supervised (Sample.Entry α indices) input target
                      (Sample.Entry α classes)))
```

A dataset is thus a function of the scalar type. It returns samples in `IO`, because opening a
file, parsing values and reporting a malformed row are effects. Since `α` is universally
quantified, one dataset value serves a native `Float32` run and a FloatLib binary32 run without
being rebuilt. Materialization chooses one arithmetic for every numeric input and target in the
run; it is not a per-column dtype schema. A `Float` dataset is rounded into `α` entry by entry,
with `ofFloat` unless the caller passes the same rounding compiled for its `α`. A generic dataset
(`Data.generate`) is built in `α` itself, so its arithmetic is the run's: a trainer session
materializes it in the scalar type it executes in (`Trainer.Session.bind`). The last argument of
`Sample.Supervised` is the entry type of the targets, here `Sample.Entry α classes`. With the
default `classes := none` it is `α`, and with `some c` it is `Fin c`: the targets are then class
indices, which materialization never converts.

The same host-`Float` source can therefore feed several arithmetic implementations through one
interface. A proof-level real tensor cannot enter this `IO` training loop, because `FromFloat α`
has no instance for `ℝ`.

The materialized stream supplies samples by index, and some constructors create them lazily.
Materialization need not allocate every tensor in advance, although a file parser may read its
whole source before returning the stream.

For tensors already in memory, the constructor's type shows how the sample shapes are inferred:

```lean (name := dlFromTensorsType)
#check @Data.fromTensors
```

```leanOutput dlFromTensorsType (whitespace := lax)
@Data.fromTensors : {n : ℕ} →
  {σ τ : Shape} →
    Tensor Float (Shape.dim n σ) →
      Tensor Float (Shape.dim n τ) → Data.Dataset σ τ
```

The common leading dimension `n` is the number of samples, and it is removed from the input and
target shapes of the dataset. From tensors of shapes `[4, 2]` and `[4, 1]`, the item shapes `[2]`
and `[1]` are inferred without being written again. Because `n` appears in both arguments, two
tensors with different sample counts are rejected at elaboration.

In the materialization signature, `Storage α` determines how a sample's scalars are represented,
`Context α` supplies the operations available to a generated sample, and `FromFloat α` converts
host-authored numeric data. None of them changes the sample shapes. When comparing arithmetic
modes, a change of scalar representation therefore cannot also change the number of features, the
target layout or the selection of rows.

# Validation Stages

Each fact about the data becomes known at a particular stage, and a failure is easiest to diagnose
when it is reported there:

:::table +header
*
  * Stage
  * What is known
  * Typical failure
*
  * source description
  * paths, format, requested dimensions, tokenizer or preprocessing choice
  * unsupported format or incomplete configuration
*
  * parsing
  * bytes or text can be decoded into values
  * missing file, malformed number, corrupt header
*
  * shape validation
  * element count and sample dimensions agree
  * short row, mismatched leading counts, invalid token id
*
  * arithmetic materialization
  * numeric values are converted to the selected runtime arithmetic, possibly with rounding
  * unsupported source dtype, or a narrowing that changes values without a diagnostic
*
  * batching
  * each emitted item has the model's input and target shape
  * final partial batch under a fixed-size policy
*
  * training
  * the runner receives typed samples
  * numerical failure, unsupported operation, or backend rejection
:::

The data examples below produce these messages for missing files, parse errors, shape errors,
unsupported dtypes and unsupported memory layouts:

```
data_csv: missing CSV dataset: TorchLeanExamples/Data/small_regression.csv
TabularSupervisedSource.load: csv row 2, col 2: unparsed suffix: oops
TabularSupervisedSource.load: csv: expected 1 values for shape [1], got 0
data_npy: npy: unsupported dtype: <i4
SupervisedSource.load: npy: prefix row loading requires C-order NPY arrays
data_npy: X.npy: expected shape (N,2), got #[25, 1]
```

A width check accepts a row with the right number of fields even when two feature columns have
been swapped. Column order is part of the data contract: the loader declares it, and the producer
of the data has to follow it.

# In-Memory Datasets

The XOR table shows the difference between a stored tensor and a training item. Its four rows are
one input tensor and one target tensor:

```lean (name := dlXor)
def dlXs : Tensor Float [4, 2] :=
  [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

def dlYs : Tensor Float [4, 1] :=
  [[0.0], [1.0], [1.0], [0.0]]

def dlXorData := Data.fromTensors dlXs dlYs

#check dlXorData
```

```leanOutput dlXor
dlXorData : Data.Dataset [2] [1]
```

`dlXorData` has no type annotation. The leading dimension of `dlXs` and `dlYs` is the sample
count, `Data.fromTensors` requires both counts to agree, and the item shapes are what remains:

```
-- fromTensors removes the shared sample-count axis from the
-- shape of each item.
whole input tensor    [4, 2]
one input sample         [2]

whole target tensor   [4, 1]
one target sample        [1]
```

Nothing has been read from the dataset yet. Reading samples means choosing a scalar type and
running the `IO` action, which the trainer does:

```lean (name := dlSample1)
-- Materialize at Float and read the sample at index 1.
#eval show IO Unit from do
  let stream ← dlXorData.materialize (α := Float)
  IO.println s!"samples = {stream.size}"
  match stream.get? 1 with
  | some sample =>
      IO.println s!"input  = {sample.input}"
      IO.println s!"target = {sample.target}"
  | none => IO.println "index 1 is out of range"
```

```leanOutput dlSample1 (whitespace := lax)
samples = 4
input  = [0.000000, 1.000000]
target = [1.000000]
```

`get? 1` returns the second XOR row, `[0, 1]`, with its target `[1]`. An index past the end takes
the `none` branch, and a returned sample has the dimensions that the dataset type states.

PyTorch's `TensorDataset` plays the same role, and indexing it returns the pair of tensors of one
sample {Informal.citep pytorch2019}[]:

```
>>> import torch
>>> from torch.utils.data import TensorDataset, DataLoader, random_split
>>> xs = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
>>> ys = torch.tensor([[0.], [1.], [1.], [0.]])
>>> ds = TensorDataset(xs, ys)
>>> print("len(ds) =", len(ds), "sample 1 =", [t.tolist() for t in ds[1]])
len(ds) = 4 sample 1 = [[0.0, 1.0], [1.0]]
```

The values agree. The difference is where the sample shape is recorded: PyTorch records it in the
tensors, and TorchLean also records it in the type, so a `Data.Dataset [2] [1]` cannot be passed
to a model that expects three features.

Sample counts that disagree are rejected when the module elaborates, before any training code runs
{Informal.citep lean4}[]:

```lean +error (name := dlMismatched)
-- Three target rows for four input rows.
def dlYsShort : Tensor Float [3, 1] :=
  [[0.0], [1.0], [1.0]]

def dlMismatched := Data.fromTensors dlXs dlYsShort
```

```leanOutput dlMismatched (whitespace := lax)
Application type mismatch: The argument
  dlYsShort
has type
  Tensor Float [3, 1]
but is expected to have type
  Tensor Float (Shape.dim 4 ?m.6)
in the application
  Data.fromTensors dlXs dlYsShort
```

The metavariable in the message is the unsolved item shape. Lean has already fixed the sample count
to `4` from the first argument, so the second tensor cannot supply three rows, whatever its item
shape. When the mismatch comes from files read at run time, the same constraint is checked when
the dataset is materialized, and the loader reports it as an `IO` error.

The constructors differ in where the samples come from:

- `Data.fromTensors inputs targets` splits two batched tensors along the sample axis.
- `Data.fromSamples values` wraps an in-memory array of concrete `Float` samples.
- `Data.fromStream samples` wraps an indexed stream of concrete `Float` samples without first
  collecting it into an array.
- `Data.fromSample sample` wraps one concrete `Float` sample, which is enough to smoke-test a
  model.
- `Data.fromSampleIO action` materializes one concrete `Float` sample from an `IO` action.
- `Data.generate builder` constructs samples directly in the arithmetic selected by the trainer.

All of them return the same type `Data.Dataset input target`; the names describe the source of
the data, not different dataset representations. Samples written out by hand:

```lean (name := dlPair)
def dlPair : Data.Dataset [2] [1] :=
  Data.fromSamples
    #[{ input := [0.0, 1.0], target := [1.0] },
      { input := [1.0, 1.0], target := [0.0] }]

#eval show IO Unit from do
  let stream ← dlPair.materialize (α := Float)
  IO.println s!"samples = {stream.size}"
```

```leanOutput dlPair
samples = 2
```

Each record keeps its input and target together under shuffling. `Data.fromSamples` suits samples
that arrive as pairs, and `Data.fromTensors` samples that arrive as two stacked tensors. For an
existing `Data.SampleStream (Sample.Supervised Float input target)`, `Data.fromStream` is the
counterpart of `Data.fromSamples`, which takes an array. Both convert the sample tensors to the
trainer's scalar type when the samples are requested.

`Data.fromSampleIO` covers a sample stored in a file. The file is read when the trainer
materializes the dataset, not when the module elaborates, so this definition reads nothing:

```
def dlOneSample (path : System.FilePath) : Data.Dataset [2] [1] :=
  Data.fromSampleIO do
    let input : Tensor Float [2] ← Tensor.load path
    pure { input := input, target := [3.75] }
```

Holding out data is an operation on datasets, and it is deterministic given its seed. The split
materializes the dataset once and returns both parts of that one realization:

```lean (name := dlSplit)
def dlSplit : IO (Data.DatasetSplit Float [2] [1]) :=
  Data.randomSplit 3 dlXorData (seed := 17)

#eval show IO Unit from do
  let split ← dlSplit
  IO.println s!"train = {split.train.size}, \
    test = {split.test.size}"
```

```leanOutput dlSplit
train = 3, test = 1
```

`torch.utils.data.random_split` plays the same role, but it takes the size of every part, not only
the first:

```
>>> tr, te = random_split(ds, [3, 1],
...     generator=torch.Generator().manual_seed(17))
>>> print("train =", len(tr), "test =", len(te))
train = 3 test = 1
```

One held-out sample is enough to check the plumbing, not to measure generalization. The two parts
partition a single realization, so they are disjoint even for a source that changes between
materializations; the split is then reproducible only if the source is. `.float (pure split.train)`
turns a part into a dataset for a trainer. Statistical evaluation on held-out data and formal
{ref "certificates"}[certificates and bounds] answer different questions.

# CSV Files

The data-generation script writes a 25-row regression table with columns `x1,x2,y`, together with
the same data as NPY arrays:

```terminal
python3 TorchLeanExamples/Data/generate_small_data.py
```

The rows form a 5 by 5 grid over $`[-1,1]^2` with targets $`y = 0.7x_1 - 0.4x_2 + 0.5x_1x_2`. A
fixed target function makes the loading paths comparable on a controlled regression problem:

```terminal
scripts/lake.sh exe torchlean data_csv --device cpu --batch 5 --steps 5 --seed 2026
```

The run prints `dataset size = 5`, which counts materialized items: the twenty-five source rows
become five items, each with input shape `[5, 2]` and target shape `[5, 1]`. This model requires
the batch axis in its input type, so the prediction probe `Tensor.full [5, 2] 0.25` repeats one
point along that axis, and the printed prediction has five identical rows.

The loss is reduced over each item, and the reported dataset mean is taken over the five items.
Every item contains five rows here, so all groups have equal weight in that mean. This depends on
the full-batch policy: for items of unequal sizes one would have to choose between averaging item
losses and weighting them by sample counts. The printed `batch_size=5` and `drop_last=true`
identify the grouping used for training.

The loader is six lines of
{src "TorchLeanExamples/Data/Loaders/CSV.lean"}[`TorchLeanExamples/Data/Loaders/CSV.lean`]:

```
let csvOptions : Data.CSV.Options := { skipHeader := true }
let data :=
  Data.fromCSV csvPath batchSize inputWidth outputWidth
    (csvOptions := csvOptions) (shuffle := true) (seed := seed)
Data.requireFile exeName "CSV dataset" csvPath missingHint
let trained ← trainer.train data { steps := steps }
```

The two width arguments give the number of input columns and target columns. The batch size comes
before them and becomes part of the resulting type:

```lean (name := dlFromCsvType)
#check @Data.fromCSV
```

```leanOutput dlFromCsvType (whitespace := lax)
@Data.fromCSV : System.FilePath →
  (batchSize inputWidth targetWidth : ℕ) →
    optParam Data.CSV.Options { } →
      optParam Bool true →
        optParam ℕ 0 →
          Data.Dataset [batchSize, inputWidth] [batchSize, targetWidth]
```

Nothing about the meaning of columns is inferred from the file. A header line is skipped only
because `skipHeader := true` requests it, and the other parsing choices are the fields of
`Data.CSV.Options`:

:::table +header
*
  * Field
  * Default
  * Meaning
*
  * `delimiter`
  * `','`
  * cell separator
*
  * `skipHeader`
  * `false`
  * drop the first line before parsing rows
*
  * `trimCells`
  * `true`
  * trim ASCII whitespace around cells and rows
*
  * `allowEmptyLines`
  * `true`
  * ignore blank lines instead of failing on them
:::

We chose two of these defaults to be permissive and one to be strict. Trimming and blank-line
tolerance absorb the harmless variation that text editors and spreadsheet exports introduce.
Header skipping is off by default: treating the first row of a headerless file as a header would
silently drop a real sample, which is much harder to notice than a parse error.

## File and Schema Errors

A missing file, an invalid numeric cell and a short row fail at different stages. A missing file
is detected before parsing:

```terminal +output
$ scripts/lake.sh exe torchlean data_csv --csv /tmp/no-such-data.csv
...
train     = Adam(lr=0.05), steps=30, batch_size=5, shuffle=true, drop_last=true
error: data_csv: missing CSV dataset: /tmp/no-such-data.csv
Generate the small regression CSV with:
  python3 TorchLeanExamples/Data/generate_small_data.py
```

The program stops at `Data.requireFile`, with a hint naming the script that produces the file.

Replacing the value `-0.5` in the second data row with the text `oops` gives a parse error:

```terminal +output
error: TabularSupervisedSource.load: csv row 2, col 2: unparsed suffix: oops
```

Deleting that value instead, so that the row has two fields where three are expected, gives a
message from a later stage:

```terminal +output
error: TabularSupervisedSource.load: csv: expected 1 values for shape [1], got 0
```

The loader splits the row at the declared input width of two. Both remaining fields are taken as
input, no field is left for the target, and shape validation reports the missing target value. The
message does not include the row index, so locating the malformed row requires inspecting the file.

NumPy rejects both files as well, and its message for the short row is more informative:

```
>>> np.loadtxt("short_row.csv", delimiter=",", skiprows=1, dtype=np.float32)
ValueError: the number of columns changed from 3 to 2 at row 2; use `usecols` to
select a subset and avoid this error
>>> np.loadtxt("does_not_exist.csv", delimiter=",")
FileNotFoundError
```

The short row contains valid numbers but no target. Changing the numeric parser would not repair
it, just as changing the expected shape would not turn `oops` into a number. Separate diagnostics
point to the part of the file that needs repair.

# NPY Files and Other Numeric Sources

NPY files record the numeric dtype and the array dimensions, so for prepared numeric tensors they
are a more precise source format than CSV. A single tensor is loaded directly, and paired training
data is described by a source record:

:::table +header
*
  * Artifact
  * Public boundary
*
  * one numeric tensor
  * `Tensor.load`
*
  * paired input and target tensors
  * `Data.SupervisedSource`
*
  * input tensors and integer labels
  * `Data.LabeledSource`
*
  * one CSV with input and target columns
  * `Data.TabularSupervisedSource`
:::

The expected result type supplies both the scalar type and the dimensions, so `Tensor.load` takes
no shape argument:

```lean (name := dlLoadType)
#check @Tensor.load
```

```leanOutput dlLoadType (whitespace := lax)
@Tensor.load : {α : Type} →
  [inst : Storage α] →
    [FromFloat α] →
      {shape : Shape} →
        System.FilePath →
          optParam Data.CSV.Options { } → IO (Tensor α shape)
```

The caller writes the shape once, in the type of the result:

```
def dlMatrix : IO (Tensor Float [2, 3]) :=
  Tensor.load "data/matrix.npy"
```

The file extension selects the parser, and the file's metadata is checked against `shape` before
the tensor is returned. Paired training data uses a source record, which holds the paths, the
sample count and the per-sample dimensions in one value:

```lean (name := dlSourceType)
#check @Data.SupervisedSource.fromFiles
```

```leanOutput dlSourceType (whitespace := lax)
@Data.SupervisedSource.fromFiles : System.FilePath →
  System.FilePath →
    ℕ →
      Shape →
        Shape → optParam Data.CSV.Options { } → Data.SupervisedSource
```

Named arguments distinguish the two paths, the sample count and the two sample shapes:

```
def dlSource : Data.SupervisedSource :=
  Data.SupervisedSource.fromFiles
    (inputPath := "data/x.npy") (targetPath := "data/y.npy")
    (sampleCount := 25) (inputShape := [2]) (targetShape := [1])

def dlNpyData : Data.Dataset [2] [1] :=
  Data.fromSupervisedSource dlSource
```

`Data.fromSupervisedSource` turns the source into a trainer dataset. Two companion constructors
cover the other forms of supervised file data: `Data.fromLabeledSource` one-hot encodes checked
integer labels, and `Data.fromCSV` splits each row at the declared input width.

## Source Dtypes and Training Arithmetic

The generator writes the same twenty-five samples as a CSV table and as a pair of NPY arrays. The
NPY example runs with the same training settings:

```terminal
scripts/lake.sh exe torchlean data_npy --device cpu --batch 5 --steps 5 --seed 2026
```

Before comparing losses and predictions, compare the source shapes and the loaded values: equal
training settings only make the runs comparable if both loaders supply the same samples in the
same order. Converting this input file to `float64` preserves its entries exactly, because they
were `float32` values to begin with and every `float32` value is representable in the wider format
{Informal.citep goldberg1991}[].

The three input files used in the rest of this section are not in the repository. Two use a dtype
or memory layout that the loader does not support, and the third is a widened copy of the input.
These commands build all three from the generated `float32` array:

```terminal
# Write the binary32 input array with other dtypes and a
# Fortran memory layout.
python3 - <<'PY'
import numpy as np
X = np.load("TorchLeanExamples/Data/small_regression_X.npy")
np.save("TorchLeanExamples/Data/X_f64.npy", X.astype(np.float64))
np.save("TorchLeanExamples/Data/X_i32.npy", X.astype(np.int32))
np.save("TorchLeanExamples/Data/X_fortran.npy", np.asfortranarray(X))
PY
```

The loader uses the `--x` path as written and does not join it to `data_dir`, so the paths are
given in full:

```terminal
scripts/lake.sh exe torchlean data_npy --device cpu --batch 5 --steps 5 --seed 2026 \
  --x TorchLeanExamples/Data/X_f64.npy
```

The loader issues no diagnostic for the narrowing from `float64` to `float32`. A `float64` source
is accepted even when the conversion changes its values, so a successful dtype check does not
establish a lossless conversion. The NPY header records the source representation, and
`scalar=Float32` records the arithmetic used for training.

The training arithmetic can also be changed independently of the file, here to FloatLib's binary32
arithmetic:

```terminal
scripts/lake.sh exe torchlean data_csv \
  --device cpu --batch 5 --steps 5 --seed 2026 --arithmetic ieee
```

This selects `ExecFloat.Binary 8 23` without changing the CSV columns, the batch shapes or the
shuffle seed. Its losses can be compared with those of the native run above, although equal decimal
output alone does not establish identical tensor bits. The {ref "floats"}[floating-point semantics]
page covers the rounding behavior behind this comparison.

## NPY Header and Shape Errors

Three structurally wrong NPY inputs and the messages they produce:

```terminal +output
$ scripts/lake.sh exe torchlean data_npy --x TorchLeanExamples/Data/small_regression_y.npy
error: data_npy: X.npy: expected shape (N,2), got #[25, 1]

$ scripts/lake.sh exe torchlean data_npy --x TorchLeanExamples/Data/X_i32.npy
error: data_npy: npy: unsupported dtype: <i4

$ scripts/lake.sh exe torchlean data_npy --x TorchLeanExamples/Data/X_fortran.npy
error: SupervisedSource.load: npy: prefix row loading requires C-order NPY arrays
```

The first message comes from the shape check, the second from the dtype check and the third from
the memory-order check. Saving the result of `numpy.asfortranarray` sets the `fortran_order` field
of the NPY header to true. TorchLean's prefix loader computes contiguous offsets of slices along the
leading axis, which requires C-order storage, so it rejects Fortran-order arrays.
`numpy.save(path, numpy.ascontiguousarray(array))` writes a C-order array (`numpy.save` keeps
Fortran order for an array that is Fortran-contiguous but not C-contiguous).

For `.pt`, `.pth`, `.npz`, image folders and specialized scientific containers, convert the data to
NPY or CSV in Python. The Lean loader then checks the dtype and shape of the resulting file. It
cannot check that the converter selected the intended fields or applied the intended
preprocessing.

# Next-Token Datasets

A language-model dataset depends on a vocabulary, a tokenization rule, a context window and a
target shift. These are semantic choices, not CSV parsing.

A next-token dataset with context length $`L` forms, from the token sequence

$$`t_0,t_1,\ldots,t_n`

the input/target windows at every starting position for which the extra target token exists:

$$`
x_i=(t_i,\ldots,t_{i+L-1}),\qquad
y_i=(t_{i+1},\ldots,t_{i+L}).
`

Inputs and targets can both have shape `[batch, L]`, so the types alone do not show whether the
shift is present. The shift defines the learning problem {Informal.citep transformer2017}[], and we
implement it in one named function rather than in each model's data preparation:

```lean (name := dlShift)
def dlWindow : Tensor Nat [5] := [10, 11, 12, 13, 14]

def dlShifted : Sample.Supervised Nat [4] [4] :=
  Data.CausalLM.tokenSample [] 4 dlWindow

#eval show IO Unit from do
  IO.println s!"input  = {dlShifted.input}"
  IO.println s!"target = {dlShifted.target}"
```

```leanOutput dlShift (whitespace := lax)
input  = [10, 11, 12, 13]
target = [11, 12, 13, 14]
```

Five tokens give four positions. The argument type requires the one extra token, and the
implementation indexes inputs with `castSucc` and targets with `succ`:

```lean (name := dlShiftType)
#check dlShifted
```

```leanOutput dlShiftType
dlShifted : Sample.Supervised ℕ [4] [4] ℕ
```

At position zero the model sees `10` and must predict `11`; at position three it sees `13` and must
predict `14`. A caller with only `L` tokens has to obtain another token or choose a padding policy
before calling this function.

PyTorch writes the same shift as two slices, and nothing in the shapes records which slice is
which:

```
>>> tokens = torch.tensor([10, 11, 12, 13, 14])
>>> print("input  =", tokens[:-1].tolist())
>>> print("target =", tokens[1:].tolist())
input  = [10, 11, 12, 13]
target = [11, 12, 13, 14]
```

## Token ID Validation

An embedding lookup requires each token id to name a row of the table.
`Data.CausalLM.tokenBatch` checks its sampled token windows against the vocabulary size and returns
`Fin`-indexed tensors, so model code has no out-of-range case to handle:

```lean (name := dlTokenBatch)
-- Two windows of length 4 from an eight-token corpus,
-- checked against vocabulary size 16.
#eval match Data.CausalLM.tokenBatch 16 2 4
    ([1, 2, 3, 4, 5, 6, 7, 8] : Tensor Nat [8]) 0 0 with
  | .ok sample => s!"input = {sample.input}"
  | .error e => e
```

```leanOutput dlTokenBatch
"input = [[4, 5, 6, 7], [4, 5, 6, 7]]"
```

Both rows select the same window. Each row's offset comes from a deterministic keyed hash of the
seed, the step and the row index, so offsets are drawn with replacement and different rows can
start at the same position, which is likely in a corpus this short. A dataset that needs distinct
windows within a batch needs a sampler that draws without replacement.

The bounds check applies to the sampled windows, including their extra target token. A successful
batch validates those identifiers; it does not scan the whole corpus to certify all future batches.
After validation, the `Fin vocabularySize` entries carry the bound that the embedding lookup needs.
Changing the vocabulary mapping is therefore more than changing a model width: the same integer can
take a different meaning while staying within the accepted range.

With a vocabulary smaller than the largest id, the same call reports an error instead of producing a
bad index:

```lean (name := dlTokenBad)
#eval match Data.CausalLM.tokenBatch 4 2 4
    ([1, 2, 3, 4, 5, 6, 7, 8] : Tensor Nat [8]) 0 0 with
  | .ok _ => "ok"
  | .error e => e
```

```leanOutput dlTokenBad
"tensor contains an index outside the valid range [0, 4)"
```

A tokenizer file or vocabulary mapping should be stored with the run, because it fixes the meaning
of every integer in the dataset, including whether this error occurs.

## GPT-2 Byte-Level BPE

`TorchLean.NN.Text.GPT2BPE` loads the standard GPT-2 tokenizer files in Lean. Together they
implement byte-pair encoding {Informal.citep sennrich2016}[] over a byte-level alphabet:

- `vocab.json` is a flat JSON object from byte-escaped token spellings to natural-number ids.
- `merges.txt` gives one adjacent symbol pair per non-comment line. File order determines rank, and
  a lower rank is applied first.

The two files form one artifact: combining a vocabulary with the merge table of another tokenizer
can change token boundaries or produce a merged piece that is missing from the vocabulary. Pass
both paths and record both files, preferably with content hashes, alongside a run. A malformed
vocabulary or a missing file produces an error, and the merge parser rejects malformed non-comment
lines with a line number. Successful parsing does not establish that these are the intended
tokenizer files.

Encoding has four stages. It applies the GPT-2 pre-tokenizer, maps each fragment's UTF-8 bytes
through GPT-2's reversible byte-to-Unicode table, repeatedly applies the best-ranked adjacent merge,
and finally looks up every piece in `vocab.json`. `GPT2BPE.encode` returns an error when a piece has
no id. `GPT2BPE.decode` performs the inverse vocabulary lookup and byte decoding, and rejects
unknown ids and invalid byte escapes. Its default display mode replaces malformed UTF-8 with
replacement characters; with `strict := true`, malformed UTF-8 is an error.

A round trip, which runs from the repository root once a matching tokenizer pair is at the paths
shown. The text contains accented characters, which is where the byte-level alphabet matters:

```
import TorchLean.NN.Text.GPT2BPE
open TorchLean.Text

def inspectBpe : IO Unit := do
  let tok ← GPT2BPE.load
    "data/real/gpt2/vocab.json"
    "data/real/gpt2/merges.txt"
  match GPT2BPE.encode tok "naïve café" with
  | .error e => throw <| IO.userError e
  | .ok ids =>
      IO.println s!"ids = {repr ids}"
      match GPT2BPE.decode tok ids (strict := true) with
      | .error e => throw <| IO.userError e
      | .ok decoded => IO.println s!"decoded = {decoded}"
```

Use `GPT2BPE.encode` and strict `GPT2BPE.decode` when validating tokenizer artifacts. An encoding
failure is not an empty text sample, so it must be handled before the identifiers enter a dataset.

Merging changes token boundaries but must not change the text. The BPE theorems in
`TorchLean/NN/Text/GPT2BPE/Merge.lean` prove this for the merge loop used in production
(`join_applyMerges`), and prove that its iteration budget suffices to exhaust all applicable merges
(`bestMerge?_applyMerges_eq_none`). `bestMerge?_spec` proves that the selected pair is adjacent and
has the lowest rank among the ranked adjacent pairs. For a successful fragment encoding,
`encodeFragment_spec` gives a list of pieces whose concatenation is exactly the fragment's
byte-escaped text, in which no adjacent pair has a merge rank, and whose ids are the vocabulary
lookups of the pieces. These are guarantees about fragment encoding; pre-tokenization and
agreement of encoding with decoding are not covered by them.

## Unicode Tables

GPT-2 pre-tokenization distinguishes Unicode letters, numbers, whitespace, contractions and other
symbols. `TorchLean.NN.Text.Unicode` contains checked-in Unicode 15.1 ranges for the general
categories `L*` and `N*` and the Unicode `White_Space` property. Tokenization therefore does not
depend on the operating system's regex engine, but the tables are still a semantic dependency:
category changes between Unicode versions can change segmentation. Record the TorchLean revision as
well as the BPE files when exact reproducibility matters.

## Training a Language Model with BPE

Prepare the example corpus, then run the CUDA trainer with both tokenizer paths:

```terminal
# Download the corpus, then train for one step on CUDA.
python3 scripts/datasets/download_example_data.py --tiny-shakespeare

scripts/lake.sh -Kcuda=true exe torchlean text_gpt2 --device cuda \
  --data-file data/real/text/tiny_shakespeare.txt \
  --bpe-vocab data/real/gpt2/vocab.json \
  --bpe-merges data/real/gpt2/merges.txt \
  --allow-small-data --max-chars 20000 --steps 1 \
  --prompt "First Citizen:" --generate 0
```

The data script prepares the corpus but does not supply the tokenizer files. The command prints
the progress of BPE loading, a first shifted token window and the loss before and after training.
Both BPE flags are required.

This runner requires CUDA, and it does not load OpenAI or Hugging Face model weights. In BPE mode it
trains a randomly initialized TorchLean transformer with batch size two, a context of four tokens
and a local projection onto at most 512 of the observed GPT-2 ids; ids outside that set map to a
local fallback id. The run exercises file parsing, tokenization, construction of shifted windows,
training and decoding. It is not GPT-2-small, and it is not evidence that the tokenization
matches the one used with a released GPT-2 checkpoint.

# Batching and Gradient Accumulation

## Tensor Minibatches

`Data.batch` stacks samples into tensor minibatches: two samples of shape `[2]` become one item of
shape `[2, 2]`. Gradient accumulation instead keeps the sample shape and averages gradients over
several samples before each update.

```lean (name := dlBatchType)
def dlXorBatches :=
  Data.batch 2 dlXorData (shuffle := true) (seed := 42)

#check dlXorBatches
```

```leanOutput dlBatchType (whitespace := lax)
dlXorBatches : Data.Dataset (Shape.dim 2 [2]) (Shape.dim 2 [1])
```

The type is displayed unevaluated. `Shape.dim 2 [2]` is definitionally `[2, 2]`, and the more
readable annotation `Data.Dataset [2, 2] [2, 1]` is accepted on the definition. Materializing shows
the effect of both the batching and the shuffle:

```lean (name := dlBatchEval)
#eval show IO Unit from do
  let stream ← dlXorBatches.materialize (α := Float)
  IO.println s!"batches = {stream.size}"
  match stream.get? 0 with
  | some batch =>
      IO.println s!"input  = {batch.input}"
      IO.println s!"target = {batch.target}"
  | none => IO.println "no batches"
```

```leanOutput dlBatchEval (whitespace := lax)
batches = 2
input  = [[0.000000, 0.000000], [1.000000, 1.000000]]
target = [[0.000000], [0.000000]]
```

With seed 42 both negative XOR examples land in the first batch, and so both positive ones in the
second. Shuffling does not stratify: under a uniform permutation, the two positive examples end up
in the same batch with probability one third. A fixed source order, seed and shuffle
implementation reproduce the grouping.

PyTorch's `DataLoader` does the same, with a seeded generator for reproducibility
{Informal.citep pytorch2019}[]:

```
>>> dl = DataLoader(ds, batch_size=2, shuffle=True,
...     generator=torch.Generator().manual_seed(42))
>>> for i, (bx, by) in enumerate(dl):
...     print(f"batch {i}: x shape {list(bx.shape)} = {bx.tolist()}")
batch 0: x shape [2, 2] = [[0.0, 0.0], [1.0, 0.0]]
batch 1: x shape [2, 2] = [[0.0, 1.0], [1.0, 1.0]]
```

The permutations differ because the two libraries use different generators, and neither order is
more correct. What must agree is the multiset of samples, and it does.

The model must accept `[2, 2]` and return `[2, 1]`; one forward and backward pass processes the
whole minibatch. In `[2, 2]` the outer axis selects an example and the inner axis a feature. Both
have size two in this batch, so the dimensions alone would not reveal an accidental exchange of
the two axes.

## Gradient Accumulation

`Trainer.TrainOptions.samplesPerStep` is the number of dataset items per optimizer update, one by
default:

```lean (name := dlSamplesPerStep)
#eval ({ steps := 5 } : Trainer.TrainOptions).samplesPerStep
```

```leanOutput dlSamplesPerStep
1
```

For a model `[2] → [1]`, dataset items are individual samples. With `samplesPerStep` greater than
one, every selected item is differentiated at the same parameters, the gradient packs are averaged,
and the optimizer is applied once. The reported loss is the mean of the item losses. This path does
not add a leading tensor axis.

For a dataset produced by `Data.batch`, each item is already a fixed-size tensor minibatch. With
`TrainOptions.samplesPerStep := 1`, each update is one vectorized pass on the device. A larger value
accumulates gradients over several minibatches: the items are differentiated one after another,
and on CUDA their gradients are merged on the device into a running mean before the single update.

# Partial Batches

A model that accepts `[5, 2]` cannot receive `[3, 2]`: these are different Lean types. The
fixed-size typed batching path therefore emits only full batches. Twenty-three samples at batch size
five show the effect; the samples are generated rather than loaded, so the whole experiment fits on
the page:

```lean (name := dlRampBatches)
-- Twenty-three samples with x = i and y = 2i.
def dlRamp : Data.Dataset [1] [1] :=
  Data.generate fun {_α} _ _ _ =>
    Array.ofFn (n := 23) fun (i : Fin 23) =>
      let x : Tensor Float [1] := [i.val.toFloat]
      let y : Tensor Float [1] := [2.0 * i.val.toFloat]
      { input := Tensor.map ofFloat x
        target := Tensor.map ofFloat y }

#eval show IO Unit from do
  let fivesData := Data.batch 5 dlRamp (shuffle := false)
  let thirtyData := Data.batch 30 dlRamp (shuffle := false)
  let fives ← fivesData.materialize (α := Float)
  let thirty ← thirtyData.materialize (α := Float)
  IO.println s!"batch 5  -> {fives.size} items"
  IO.println s!"samples used = {fives.size * 5}"
  IO.println s!"batch 30 -> {thirty.size} items"
```

```leanOutput dlRampBatches (whitespace := lax)
batch 5  -> 4 items
samples used = 20
batch 30 -> 0 items
```

Four full batches use twenty samples, and the remaining three are dropped. PyTorch's `DataLoader`
makes this policy a flag, and its default is the other choice:

```
drop_last=True: 4 batches, shapes [[5, 1], [5, 1], [5, 1], [5, 1]]
drop_last=False: 5 batches, shapes [[5, 1], [5, 1], [5, 1], [5, 1], [3, 1]]
batch_size=30, drop_last=True: 0 batches
```

The final `[3, 1]` batch of the second line is exactly what the fixed-size typed loader cannot pass
to a model expecting `[5, 1]`, so this batching path has no counterpart of `drop_last=False`.
PyTorch also agrees on batch size 30: zero batches and no error.

An empty dataset is a valid result of batching, but a training request with a positive number of
steps rejects it. A batch larger than the 25-row CSV, for example, cannot silently report a trained
model:

```terminal +output
$ scripts/lake.sh exe torchlean data_csv --batch 30 --steps 3 --seed 2026
...
error: Trainer.train: no training samples; check the dataset and batch size (including drop_last)
```

A zero-step report or a checkpoint workflow may still use an empty dataset; the zero it reports is
the convention for an empty collection, not a fitted loss. Code that drives a loader directly can
reject an empty epoch earlier, with a diagnostic that includes the batch size and row count:

```lean (name := dlEmptyEpoch)
#eval show IO Unit from do
  let samples ← dlRamp.materialize (α := Float)
  let loader := Data.Loader.fromStream samples 30
  match Data.Loader.nextEpoch "dlRamp" loader
      (requireBatch := true) with
  | .ok epoch =>
      IO.println s!"batches = {epoch.batches.size}"
  | .error message => IO.println message
```

```leanOutput dlEmptyEpoch (whitespace := lax)
dlRamp: no full minibatch available (batch=30, rows=23)
```

Keeping incomplete groups requires a different data contract, for example:

- padding to five and carrying a validity mask
- bucketing examples so that each group has a fixed length
- using a dynamically shaped wrapper at a lower runtime layer
- choosing a batch size that divides the dataset size

Each of these changes the data contract, and a mask also changes the loss. TorchLean does not
silently change the shape of the last item.

Padding shows that keeping all rows is more than a choice of container. If three real rows are
padded to five, an unmasked mean gives the two inserted rows a share of the objective, so the
validity mask has to reach the loss to exclude them or weight them as intended. Dropping the
incomplete group invents no samples, but it changes which rows contribute to that epoch. The right
policy depends on the experiment and should be reported together with the sample counts.

# Loaders and Epoch State

`Data.Dataset` defers the choice of arithmetic. Lower-level code may instead work with a lazily
indexed stream at a fixed element type:

```
-- A stream yields paired records without changing their
-- scalar type or tensor shapes.
Data.SampleStream (Sample.Supervised α input target)
```

Each item has the named tensors `sample.input` and `sample.target`. `Sample.Supervised.mapInput`
and `Sample.Supervised.mapTarget` transform one side without exposing the heterogeneous argument
pack used by the graph runtime.

`Data.Loader.fromStream samples batch` constructs epoch state whose batch size appears in its type,
and `Data.Loader.nextEpoch name loader` returns the full batches of one epoch together with the
loader state for the next:

```lean (name := dlEpoch)
#eval show IO Unit from do
  let samples ← dlRamp.materialize (α := Float)
  let loader := Data.Loader.fromStream samples 5
    (shuffle := true) (seed := 7)
  match Data.Loader.nextEpoch "dlRamp" loader with
  | .ok epoch =>
      IO.println s!"epoch batches = {epoch.batches.size}"
      IO.println s!"next seed = {epoch.nextLoader.seed}"
  | .error message => IO.println message
```

```leanOutput dlEpoch (whitespace := lax)
epoch batches = 4
next seed = 309689372594955804
```

The loader starts with seed `7` and returns a next loader with seed `309689372594955804`. Passing
`epoch.nextLoader` to the next epoch advances the shuffle state, and reusing the original loader
repeats it. The order of every epoch is a function of the initial seed (different seeds need not
give different permutations), and there is no global generator whose position depends on unrelated
code that drew a random number earlier.

To resume an interrupted epoch loop, keep `nextLoader` and the position within the current batches;
the model weights alone do not determine the next batch.

The loader API is meant for custom epoch loops. Ordinary training uses `Data.batch`, `Data.fromCSV`
or another dataset constructor and lets `trainer.train` run the loop.

# Generated Streams

Some workloads are not finite passes over a stored dataset. Physics-informed networks resample
collocation points {Informal.citep pinn2019}[], reinforcement-learning agents collect new
transitions into a replay buffer {Informal.citep dqn2015}[], and language models may draw windows
from a large file on demand. `dlRamp` above is the smallest instance: its samples exist only inside
`materialize`, and `Data.generate` receives the arithmetic instances, so the values are built
directly in the arithmetic the trainer selected.

For generation indexed by the step, `trainer.trainStream` takes a sample function
`Nat → Sample.Supervised Float σ τ`, and a `Trainer.Session` accepts whatever sample the caller
passes to `step`. The shapes are fixed in the type while the values are generated or loaded at each
step.

The loop is then responsible for the step number, the generator state, the file position, the
simulator state and checkpoint restoration. A generated stream should log enough state to
reproduce a batch: a seed alone is not enough if the generator also depends on an evolving
environment or a file cursor.

# Reproducibility

At minimum, record:

:::table +header
*
  * Choice
  * Example
*
  * model initialization
  * trainer seed
*
  * sample order
  * loader or shuffle seed
*
  * source identity
  * file path and preferably content hash
*
  * preprocessing
  * tokenizer, normalization, column split
*
  * batch policy
  * size, shuffling, dropping, padding
*
  * runtime
  * arithmetic semantics, backend, device
:::

The CSV example passes `2026` both to model initialization and to shuffling for convenience. These
are separate choices and can be configured independently in a larger experiment. To check
repeatability, run the same command twice, then change the seed:

```terminal
scripts/lake.sh exe torchlean data_csv --device cpu --batch 5 --steps 5 --seed 2026
scripts/lake.sh exe torchlean data_csv --device cpu --batch 5 --steps 5 --seed 2026
scripts/lake.sh exe torchlean data_csv --device cpu --batch 5 --steps 5 --seed 7
```

The third command changes both the initialization and the sample order, so a difference in the
final loss does not separate their effects. Record the build, the arithmetic, the device and both
seeds with the results, so that a later comparison measures the same thing.

Training can write a JSON `TrainLog`:

```
let trained ← trainer.train data
  { steps := 200
    logDestination := .jsonFile outPath
    logTitle := "small regression" }
```

Keep the log with the source identity and the configuration above. If the CSV and NPY runs diverge,
these records let us check the input values, the column split, the batching and the arithmetic
before attributing the difference to training.

# Source Files

- {src "TorchLean/NN/Data/README.md"}[`TorchLean/NN/Data/README.md`]
- {src "TorchLeanExamples/Data/README.md"}[`TorchLeanExamples/Data/README.md`]
- [`GPT2BPE.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/Text/GPT2BPE.lean)
- {src "TorchLean/NN/Text/Unicode.lean"}[`Unicode.lean`]
- {src "TorchLeanExamples/Models/Sequence/TextGPT2.lean"}[`TextGPT2.lean`]
- {src "TorchLeanExamples/Data/Loaders/NPY.lean"}[`NPY.lean`]
- {src "TorchLeanExamples/Data/Loaders/CIFARImages.lean"}[`CIFARImages.lean`]

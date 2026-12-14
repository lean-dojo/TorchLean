# `TorchLean/NN/Data`

In `Data.Dataset input target`, the shapes describe one sample. When the trainer picks a sample,
it converts its numerical values to the scalar type we're training with.

Class labels and token IDs work a little differently. In `Data.Dataset input [] (some c)`, the
labels stay in `Fin c`. In `Data.Dataset input target classes (some n)`, the inputs are tensors of
indices in `Fin n`. A trainer for an `nn.IndexedModel` passes those indices to the objective as
data.

## An example

```lean
import TorchLean.NN.Data.Dataset
import TorchLean.Tensor.Literal
open TorchLean

def inputs : Tensor Float [4, 2] := [[0, 0], [0, 1], [1, 0], [1, 1]]
def targets : Tensor Float [4, 1] := [[0], [1], [1], [0]]

-- Four samples in batches of two: the batch axis goes in front of both shapes.
def batches : Data.Dataset [2, 2] [2, 1] :=
  Data.batch 2 (Data.fromTensors inputs targets) (shuffle := false)

def main : IO Unit := do
  let stream ← batches.materialize (α := Float)
  for batch in stream.toArray do
    IO.println s!"{Tensor.pretty batch.input} -> {Tensor.pretty batch.target}"
```

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the modules. `Dataset.lean` has the constructors:

- from Lean values: `Data.fromTensors`, `Data.fromLabels`, `Data.fromSamples`, `Data.fromStream`,
  `Data.fromSample`, `Data.fromSampleIO`, `Data.fromIndexStream` (samples of index inputs against
  labels, such as token windows), and `Data.generate`, which builds the samples in the trainer's
  arithmetic;
- from files: `Data.fromCSV`, `Data.fromSupervisedSource` (an `X.npy` and a `Y.npy`) and
  `Data.fromLabeledSource` (inputs and integer labels, one-hot on access);
- transforms: `Data.batch` and `Data.randomSplit`.

The readers take `.npy` tensors and numeric CSV tables (`NPY.lean`, `CSV.lean`), and
`Tensor.load` (`Source.lean`) reads one tensor whose shape is fixed by the result type.
`CausalLM.lean` builds language-model samples of token ids from tokens or UTF-8 bytes. For a loop that collates
its own batches, `Data.Loader` (`Loader.lean`) has the batch size in its type and drops a final
partial batch.

Other formats (`.npz`, `.mat`, `.pt`, image folders) go through
`python3 scripts/datasets/torchlean_data_convert.py`, which writes `.npy` files.

## Documentation

[`TorchLeanExamples/Data`](../../../TorchLeanExamples/Data/README.md) downloads, converts and loads
example datasets. The guide's page [Data and Loaders][guide] follows the data from files to a
trainer.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Machine-Learning-and-Training/Data-and-Loaders/

# Data Examples

The data examples run both sides of TorchLean's data boundary. Python downloads or converts
ecosystem formats. Lean loads `.npy`, numeric CSV, or text, checks the declared shape, and
produces typed datasets.

`Loaders/` holds the three loader commands, `SamplePaths.lean` and `RealPaths.lean` the default
paths of the local fixtures and of the downloaded datasets, and `prepare_fno1d_burgers.py` and
`plot_fno1d_burgers.py` prepare the data of the FNO Burgers example and plot its predictions.

## An example

To see both sides of the boundary without downloading a dataset, generate the local fixtures and
run the loaders:

```bash
python3 TorchLeanExamples/Data/generate_small_data.py
scripts/lake.sh exe torchlean data_csv
scripts/lake.sh exe torchlean data_npy
scripts/lake.sh exe torchlean data_cifar10 --check-only \
  --epochs 1 --batch 4 --train-size 8 --n-total 20
```

The generator writes these git-ignored fixtures next to itself:

| Task | Files | Shape |
| --- | --- | --- |
| tabular regression | `small_regression.csv` | rows `x1,x2,y` |
| tensor regression | `small_regression_{X,y}.npy` | `(25, 2)`, `(25, 1)` |
| image classification | `small_cifar10like_{X,y}.npy` | `(200, 3, 32, 32)`, `(200,)` |

`data_csv` and `data_npy` train a small regression on them, and `data_cifar10 --check-only` checks
the paths, the tensor shapes and the split without training.

## Building and using them

The download script fills `data/real/` for the MLP, vision, sequence, and forecasting examples:

```bash
python3 scripts/datasets/download_example_data.py --auto-mpg --cifar10 --tiny-shakespeare
python3 scripts/datasets/download_example_data.py --household-power --household-power-windows 512
```

Each model command that reads these files lists its data flags in its `--help`, and a missing file
stops the command with a preparation hint.

The converter handles `.pt`, `.npz`, `.mat`, image folders, and other Python-side sources
(`python3 scripts/datasets/torchlean_data_convert.py --help`). A paired export is:

```bash
python3 scripts/datasets/torchlean_data_convert.py tensor \
  --input dataset.npz --key images --output data/real/mytask/X.npy --manifest
python3 scripts/datasets/torchlean_data_convert.py tensor \
  --input dataset.npz --key labels --output data/real/mytask/y.npy --manifest
```

With `--manifest`, the converter writes a JSON sidecar next to each array (`X.npy.json` for `X.npy`)
that records the source file, the key, the shape, and the dtype. Lean checks each array's shape
against the shape declared in the Lean code before it builds a dataset.

In Lean, `TorchLean.NN.Data.Dataset` provides every source below except text, which needs
`TorchLean.NN.Data.CausalLM`:

| Boundary | Source |
| --- | --- |
| tensors already in Lean | `Data.fromTensors`, `Data.fromSamples` |
| one tensor file | `Tensor.load` |
| `X.npy` and tensor targets | `Data.SupervisedSource` |
| `X.npy` and class labels | `Data.LabeledSource` |
| one numeric CSV | `Data.TabularSupervisedSource` |
| text | `Data.CausalLM.byteSamples`, `Data.CausalLM.tokenBatch`, then `Data.fromIndexStream` |

Class labels and token ids are numeric ids, each checked against the class count or the vocabulary
(`Fin classes`, `Fin vocab`). They stay indices: `Data.Dataset input target classes indices`
records labels (`classes := some c`) and index inputs (`indices := some n`), which the trainer
passes to the objective as data. The resulting sample shapes are part of the dataset's type.

## Documentation

[`TorchLean/NN/Data`](../../TorchLean/NN/Data/README.md) describes the data API and its source
types, and the guide's [data page][data] walks from files to typed minibatches. Public datasets
and third-party artifacts are listed in
[docs/THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

[data]: https://lean-dojo.github.io/TorchLean/blueprint/Machine-Learning-and-Training/Data-and-Loaders/

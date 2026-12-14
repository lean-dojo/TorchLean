# Supervised examples

Each example pairs inputs with targets. We load the data, choose a loss and an optimizer, then
train the model and inspect its predictions. You can change the precision and device in the
training configuration.

## An example

```bash
python3 scripts/datasets/download_example_data.py --auto-mpg
scripts/lake.sh exe torchlean mlp --device cpu --steps 50 --log data/examples/mlp_trainlog.json
```

`mlp` trains `x1..x7 -> Linear -> ReLU -> Linear -> y` on the UCI Auto MPG table, seven numeric car
features and the miles-per-gallon target, each normalized to `[0, 1]`. Training commands write a
`TrainLog` JSON by default, here to `data/examples/mlp_trainlog.json`; `--log PATH` sets its path
and `--log off` disables it. The log records the run metadata, metric names, steps and values, so
it is the record to compare runs by. Printed predictions are a quick read.

## Building and using them

| File | Command | Data |
| --- | --- | --- |
| `MLP.lean` | `mlp` | the Auto MPG CSV, or a custom CSV with the same columns (`--csv`) |
| `KAN.lean` | `kan` | the same CSV, through a Kolmogorov-Arnold network (`nn.kan`) |
| `LSTMRegression.lean` | `lstm_regression` | UCI household-power windows exported to `.npy` |
| `TwoGPUs.lean` | `two_gpus` | a `23 × 23` grid of `[-1, 1]²` with the target `sin x₀ · x₁`, on two CUDA devices |

```bash
scripts/lake.sh exe torchlean kan --device cpu --steps 10

python3 scripts/datasets/download_example_data.py --household-power --household-power-windows 512
scripts/lake.sh -Kcuda=true exe torchlean lstm_regression --device cuda --steps 200 --windows 96

# Needs two visible CUDA devices.
scripts/lake.sh -Kcuda=true exe torchlean two_gpus
```

`LSTMRegression.lean` uses an LSTM, but its task is supervised forecasting
(`past window -> target window`), so it belongs here. `two_gpus` trains on one CUDA device, copies
the parameters to a second device every few steps (`ParamList.copyTo`), and computes the held-out
loss of each snapshot there on a thread of its own (`LibTorch.withDevice`) while training goes on.

## Documentation

[`../Sequence`](../Sequence/README.md) holds the sequence models, and
[`../Operators`](../Operators/README.md) the scientific operator learning. Certificate-producing
workflows are in [`TorchLeanExamples/Verification`](../../Verification/README.md), and
[docs/CONTRIBUTING.md](../../../docs/CONTRIBUTING.md) has the contributor conventions.

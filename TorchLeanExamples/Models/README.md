# Model examples

These are complete runnable models, from a perceptron to GPT-style decoders, diffusion and
reinforcement learning. `mlp` is the quickest check of the everyday training path, and the larger
examples exercise data loading, GPU execution, sequence state, sampling and saved artifacts.

## An example

Most examples use this training lifecycle:

```lean
def run (model : nn.Sequential [2] [1]) (data : Data.Dataset [2] [1]) : IO Unit := do
  let trainer := Trainer.create model
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 7 }
  let trained ← trainer.train data { steps := 200, logEvery := 25 }
  trained.printSummary
  let prediction ← trained.predict ([0.25, -0.75] : Tensor Float [2])
  IO.println s!"prediction = {reprStr prediction}"
```

The shared command helpers parse data and runtime flags around this lifecycle. They do not define a
second training API. Diffusion and FNO use `trainer.trainStream` for indexed samples and evaluation
callbacks, the PPO examples use the `RL.PPO` runtime, and CharGPT uses the `Module` API for
mixed-dtype token inputs and floating-point parameters.

## Building and using them

| Directory | Workloads |
| --- | --- |
| `Classical/` | the perceptron and k-means on small synthetic datasets written in Lean, and the four-point k-nearest-neighbor classifier of the guide's API chapter |
| `Graph/` | a graph attention network (`nn.gat`) on Zachary's karate club, CPU |
| `Multimodal/` | CLIP (`nn.clip`, `Loss.clip`) on paired synthetic views, CPU and GPU |
| `Supervised/` | MLP, KAN and LSTM forecasting, and training on one GPU while a second evaluates |
| `Vision/` | CNN, LeNet-5, AlexNet, VGG-11, MobileNetV2, EfficientNet-B0, DenseNet-121, ResNet, and ViT |
| `Sequence/` | RNN, LSTM, Transformer, GPT-style models, Mamba, a LLaMA-style decoder, BERT pretraining (`nn.bert`) and word2vec (`nn.skipGram`) on synthetic data, CPU and GPU |
| `Generative/` | autoencoder, masked autoencoder, diffusion, and the normalizing flows RealNVP and Glow |
| `Operators/` | Fourier neural operators, complex regression, and physics-informed neural fields |
| `RL/` | PPO, A2C, DQN, DDPG, TD3, SAC, tabular and dynamic-programming GridWorld, bandits, and tree search on Nim |
| `RealData.lean` | shared data plumbing |
| `Options.lean`, `TrainCommand.lean`, `Training.lean` | shared command plumbing |
| `../Runner.lean` | the application-wide command registry |

```bash
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe torchlean --list
scripts/lake.sh exe torchlean mlp --help
```

`--help` lists the commands with descriptions, and `--list` prints only their names, for scripts.
Each model command's own `--help` explains its data and runtime options.

Many model commands read real data. The download script fills `data/real/`, and the converter
handles other formats:

```bash
python3 scripts/datasets/download_example_data.py --auto-mpg --cifar10 --tiny-shakespeare
python3 scripts/datasets/download_example_data.py --household-power --household-power-windows 512
python3 scripts/datasets/torchlean_data_convert.py --help
```

`RealData.lean` holds the CIFAR-10 and ImageNet-style image sets and their cropping loader, the
flags for them and for the household-power windows, a text-corpus reader, the Auto MPG table and
the hints for preparing missing data. `TrainCommand.lean` runs the CSV, NPY and
forecasting commands through `TorchLean.CLI.Training`, with flags from `TorchLean.Trainer.RunConfig`
and logs as `TorchLean.Trainer.TrainLog`. A few small runs:

```bash
scripts/lake.sh exe torchlean mlp --device cpu --steps 10
scripts/lake.sh exe torchlean rnn --device cpu --steps 1
scripts/lake.sh -Kcuda=true exe torchlean cnn --device cuda --n-total 1 --steps 1
scripts/lake.sh -Kcuda=true exe torchlean gpt2 --device cuda --steps 1 --generate 0
```

Pass `--log PATH` when the training curve matters. The `TrainLog` JSON is the quantitative record,
while printed predictions and generated samples are previews. A model command trains, predicts and
exports artifacts, and it proves nothing about what it generates. When an artifact enters a formal
claim, a checker or theorem under `TorchLean/Verify/` or `TorchLean/NN/` states the checked
property.

`scripts/lake.sh build TorchLeanExamples` compiles every example.

## Documentation

Each family directory with a README explains its inputs, commands and outputs. The
[data README](../Data/README.md) covers loading and converting data, and
[docs/CONTRIBUTING.md](../../docs/CONTRIBUTING.md) the API and validation conventions.

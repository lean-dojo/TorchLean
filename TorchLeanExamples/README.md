# TorchLean Examples

If you're getting started with TorchLean, I'd suggest running the three examples below and playing
around with the tensor shapes and layers. We use the same API in the larger examples for training,
importing models, studying numerical errors and verifying networks.

```bash
scripts/lake.sh exe torchlean quickstart_tensors
scripts/lake.sh exe torchlean quickstart_autograd
scripts/lake.sh exe torchlean quickstart_mlp --steps 20
```

All three use the CPU and in-memory inputs. The first command works with shaped tensors, the second
differentiates a tensor function and a model loss, and the third trains a two-layer regression
model. Their source is short enough to keep beside the infoview while you experiment. The
[quickstart guide](Quickstart/README.md) explains the model, dataset, training call, and prediction.
When you want an operator of your own, `scripts/lake.sh exe torchlean quickstart_custom_ops`
declares two with `custom_op`, runs them on tensors and trains a model that uses both as layers.

After that, follow the question you care about rather than a fixed sequence:

| Path | Purpose |
| --- | --- |
| [`Quickstart/`](Quickstart/README.md) | Tensors, autograd, training, your own operators with `custom_op`, and a first proof. |
| [`Models/`](Models/README.md) | Supervised, vision, sequence, generative, operator-learning, and RL workloads. |
| [`Data/`](Data/README.md) | CSV/NPY loading and dataset boundaries. |
| `Transcendentals.lean` | A custom differentiable scalar function and the theorem behind its gradient. |
| [`Verification/`](Verification/README.md) | Runnable property checks, proofs, and small certificate artifacts. |
| [`Interop/`](Interop/README.md) | JAX graphs and PyTorch state dictionaries crossing into TorchLean. |
| `Profiler/` | `torchlean profile_train` profiles the quickstart MLP's training loop under a schedule (`Train.lean`), and `torchlean profile_overhead` measures the profiler's cost on its batch step (`Overhead.lean`). |
| `Tree/` | Folds, hylomorphisms and unfolds over sample trees with their certificates, and the `tree_bench` benchmark. |
| `Reveal/` | `torchlean reveal_order` (`Order.lean`) reveals, from a reduction's outputs, the tree in which it adds its entries, for a fold in Lean, a CUDA runtime kernel, or an outside program that follows its protocol, such as `kernel.py` for NumPy and PyTorch. `Sum.lean` proves which tree the reveal gives for the specification of the deterministic CUDA sum, and `orders.tsv` holds recorded results. |
| [`DeepDives/`](DeepDives/README.md) | Advanced autograd, floating-point semantics, graph IR, and runtime internals. |
| `DeepDives/Muon.lean` | Proofs about one Muon step: direction, momentum buffer and updated parameters. |
| [`BugZoo/`](BugZoo/README.md) | Small checked case studies of ML failure modes. |

Some files are programs, some are proofs, and several deliberately show the boundary between the
two. A successful training run is evidence about that run. A theorem is checked when its module
builds. The verification READMEs say exactly what each certificate checker accepts and what that
acceptance does not establish.

Reusable operations and runtimes are under `TorchLean/`; this directory holds the examples and their
small fixtures.

## Building and running them

The command registries list the runnable commands:

```bash
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe torchlean --list
scripts/lake.sh exe verify -- list
```

Most commands print their options with `--help`:

```bash
scripts/lake.sh exe torchlean data_csv --help
scripts/lake.sh exe torchlean mlp --help
scripts/lake.sh -Kcuda=true exe torchlean cnn --device cuda --help
scripts/lake.sh exe torchlean pytorch_roundtrip --help
```

Commands written with `-Kcuda=true` build the NVIDIA GPU backend. On an AMD GPU, build with
`-Krocm=true` and a ROCm build of torch instead. `--device cuda` selects the GPU in either build.
The site's [GPU page](https://lean-dojo.github.io/TorchLean/cuda/) gives the build steps and what
runs on each backend.

To check every example module, including the proof-only files:

```bash
scripts/lake.sh build TorchLeanExamples
```

## Benchmarks

The `bench_*` commands (`Bench/`) are the training runs and step timings of the TorchLean paper's
evaluation. Each training command trains a published recipe with the library's public API and, with
`--metrics-out DIR`, writes `DIR/log.jsonl` (one line per update with its loss as exact binary64
words, or its time for an update without one loss: `bench_ppo`, `bench_sac`, `bench_td3`) and
`DIR/result.json`. The step timings (`bench_step`, `bench_wide`, `bench_heldout`) write one JSON
record to `--out`, and `bench_gemm` and `bench_logits` write the JSON lines their docstrings
describe. The training commands take the protocol flags `--seed N` (the initial weights),
`--save-init PATH` (the state before the first update), `--batch-order PATH` (the sample indices of
every minibatch, little-endian `uint32`; required where minibatches are drawn) and `--steps N` (a
shorter run), except where a command has no use for one: `bench_gat` and `bench_pinn` train on the
full batch and `bench_sac` and `bench_td3` draw from their replay buffer, so none of the four takes
`--batch-order`; `bench_ppo` counts `--updates N` and takes neither `--batch-order` nor `--steps`;
`bench_frozenlake` counts `--sweeps N` and takes only `--metrics-out`. A flag a command does not
take is an error. `bench_mlp` and `bench_lenet5` also take `--deterministic` (deterministic cuDNN
algorithms, needed for run-to-run identical LeNet-5 losses).
`scripts/datasets/prepare_bench_data.py --root data/bench` downloads and converts the data, and its
docstring names the two other scripts that write CIFAR-10, tiny Shakespeare and the FNO arrays.
`scripts/datasets/bench_inputs.py` writes the minibatch orders, the augmentation codes of
`--augment` and `bench_gemm`'s operands; for MNIST at batch 64 and seed 0,
`bench_inputs.py order 60000 64 20 0 order.u32`. They are the files of the paper's runs, drawn from
the seed, so a PyTorch twin that reads them sees the same minibatches.

| Command | Benchmark | Recipe (flags beyond `--data-dir data/bench --device cuda`) |
| --- | --- | --- |
| `bench_mlp` | MNIST, 784-256-256-10 MLP | `--batch-size 64 --lr 0.01 --momentum 0.9`, 20 epochs |
| `bench_lenet5` | MNIST or Fashion-MNIST, LeNet-5 | `--dataset mnist` (or `fashion-mnist`) `--batch-size 64 --lr 0.01 --momentum 0.9` |
| `bench_autoencoder` | MNIST, 784-400-20-400-784 autoencoder | `--batch-size 128 --lr 0.001 --optimizer adam` (Keras's example) |
| `bench_resnet20` | CIFAR-10, ResNet-20 (He et al. 2016) | `--batch-size 128 --lr 0.1 --momentum 0.9 --weight-decay 0.0001 --train-rows 45000 --decay-at 32000 --decay-again-at 48000 --eval-every 2000 --steps 64000` |
| `bench_vgg11` | CIFAR-10, VGG-11 | `--batch-size 128 --lr 0.1 --momentum 0.9 --weight-decay 0.0001 --milestones 32000,48000 --train-rows 45000 --centered --steps 64000` |
| `bench_vit` | CIFAR-10, ViT of 4 x 4 patches | `--batch-size 128 --lr 0.001 --optimizer adamw --weight-decay 5e-05 --cosine --warmup-steps 1950 --min-lr 1e-05 --label-smoothing 0.1 --smooth-others` (ViT-CIFAR) |
| `bench_cifar_mlp`, `bench_cifar_cnn` | CIFAR-10, an MLP and a three-stage CNN | `--loss-every N --test-rows N` for held-out loss curves |
| `bench_gpt` | tiny Shakespeare, Karpathy's character GPT | `--data-file data/bench/text/tiny_shakespeare.txt --eval-order eval_order.u32 --eval-every 500` (AdamW 3e-4, batch 64, 5,000 updates; `bench_inputs.py gpt` writes both orders) |
| `bench_charcnn` | AG News, Zhang et al.'s character CNN | `--batch-size 128 --lr 0.01 --halve-every-epochs 3` |
| `bench_gat` | Cora, Velickovic et al.'s GAT | `--lr 0.005 --weight-decay 0.0005 --patience 100` (Adam with coupled decay, on the GPU) |
| `bench_realnvp` | RealNVP on two moons, eight Gaussians, checkerboard | `--density two_moons --batch-size 100 --lr 0.001 --eval-every 500` |
| `bench_fno` | Burgers, Li et al.'s FNO | `--batch-size 20 --lr 0.001 --weight-decay 0.0001 --halve-every-epochs 100` (AdamW, the paper's runs; `--optimizer adam` for Li et al.'s coupled decay) |
| `bench_pinn` | Burgers, Raissi et al.'s PINN | `--precision binary64 --points data/bench/burgers_pinn/points-s0 --lr 1e-3 --steps 6000 --lbfgs-max-iter 50000 --lbfgs-max-eval 50000 --lbfgs-history 50 --lbfgs-tolerance-grad 1e-5 --lbfgs-tolerance-change 2.220446049250313e-16` (Adam, then `nn.ObjectiveModule.lbfgs`) |
| `bench_ppo` | CartPole-v1, PPO through the Gymnasium bridge | `--precision binary64 --updates 1000` |
| `bench_sac`, `bench_td3` | Pendulum-v1 at rl-baselines3-zoo's settings | `--precision binary64 --total-steps 20000 --eval-every N` |
| `bench_frozenlake` | FrozenLake 4 x 4, value iteration | `--table data/bench/frozenlake/frozenlake_4x4.json --discount 0.99 --sweeps 2000` (CPU) |
| `bench_logits` | a classifier's logits across minibatch sizes | `--help` |
| `bench_gemm` | the reproducible matrix product against cuBLAS | `--dir DIR --dtype f32 --mode bits --out OUT` or `--mode time --warmup 5 --reps 30`; `bench_inputs.py gemm f32 2048 0 DIR` writes the operands |
| `bench_step` | one training step of an MLP, CNN, Transformer, ViT and GRU | `--arch mlp` (and shape options, `--replay`) |
| `bench_wide` | the seven models of the cross-framework step comparison | `--model gcn` (or `mlp`, `lenet5`, `resnet20`, `gru`, `encoder`, `gpt2`), `--replay` |
| `bench_heldout` | twelve architectures written only on the public API | `--help` |

Each module's docstring gives the model, the data and the recipe's source. Every command needs
the CUDA build (`-Kcuda=true`) except `bench_frozenlake`.

## Documentation

The site's [examples pages](https://lean-dojo.github.io/TorchLean/examples/) walk through several of
these, and the [guide](https://lean-dojo.github.io/TorchLean/blueprint/) explains the library they
use.

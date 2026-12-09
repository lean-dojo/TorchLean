# TorchLean Examples

We wrote these examples to be changed, not only read. The small ones make it easy to try a tensor
operation or alter a model and see what Lean accepts. The larger ones use the same APIs for
training, imported graphs, numerical failures and verification problems where the details matter.

If TorchLean is new to you, this is the shortest useful first pass:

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

## Documentation

The site's [examples pages](https://lean-dojo.github.io/TorchLean/examples/) walk through several of
these, and the [guide](https://lean-dojo.github.io/TorchLean/blueprint/) explains the library they
use.

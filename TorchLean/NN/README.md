# `TorchLean/NN`

The XOR example below uses most of what you need to train a model in Lean. We compose layers with
`nn`, put the examples in a `Data.Dataset` and give `Trainer` a loss and an optimizer from
`optim`. The same `autograd` tape records operations on the CPU and GPU.

We also define the models, dynamical systems and RL environments we reason about here. The graph
IR lets us work with computations imported from PyTorch, JAX and StableHLO. Both parts build on
the [tensor library](../Tensor/README.md) and the [GPU library](../CUDA/README.md).

## An example

A small network learns XOR, then predicts one point and saves its parameters:

```lean
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
open TorchLean

def model :=
  nn.Sequential![
    nn.linear 2 16,
    nn.op .relu,
    nn.linear 16 1
  ]

def inputs : Tensor Float [4, 2] := [[0, 0], [0, 1], [1, 0], [1, 1]]
def targets : Tensor Float [4, 1] := [[0], [1], [1], [0]]

def trainer :=
  Trainer.create model
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 2026 }

def main : IO Unit := do
  let trained ← trainer.train (Data.fromTensors inputs targets)
    { steps := 200, samplesPerStep := 4, logEvery := 50 }
  trained.printSummary
  let prediction ← trained.predict ([0.25, 0.75] : Tensor Float [2])
  IO.println (reprStr prediction)
  trained.save "model.state"
```

`Trainer.create` takes a model of token ids (`nn.IndexedModel`, such as
`nn.CausalTransformer.indexed` or `nn.Mamba.languageModel`) the same way: its trainer's input is an
index tensor in `Fin n` (`Trainer σ τ target (some n)`), its datasets hold `Fin n` inputs
(`Data.fromIndexStream`), and its embedding reads them as indices on the CPU and on CUDA.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the layer. There is no import for the whole layer: a
file imports the modules it uses, as the example does.

The directories are topical, and a runtime module, its specification and its theorems sit side by
side. These have their own README:

- [`Models/`](Models/README.md): model specifications and architecture constructors, with their
  theorems.
- [`Data/`](Data/README.md): `Data.Dataset`, its constructors and file sources.
- [`Autograd/`](Autograd/README.md): the `autograd` transforms and their proofs.
- [`Optimizer/`](Optimizer/README.md): the `optim` updates and the proofs about them, and L-BFGS,
  whose closure-based step `Module/LBFGS.lean` runs on objective modules.
- [`Kernel/`](Kernel/README.md): custom scalar calculations on the entries of a tensor, run on the
  CPU or GPU.
- [`IR/`](IR/README.md): the graph IR, its import, evaluation and lowering.
- [`PyTorch/`](PyTorch/README.md): moving weights and graphs between PyTorch and Lean.
- [`Tactic/`](Tactic/README.md): the `autograd`, `op_deriv` and `converges` tactics.
- [`Widget/`](Widget/README.md): infoview panels.

## Documentation

The guide covers this layer in [TorchLean API][api], [Data and Loaders][data], [Graph IR][ir],
[IR and Compilers][compilers], [Autograd Proofs][proofs], [Reinforcement Learning][rl] and
[Profiling][profiling], which documents the profiler in `Profiler/`.
[`docs/TRUST_BOUNDARIES.md`](../../docs/TRUST_BOUNDARIES.md) says which results are proved and
which rest on a native runtime.

[api]: https://lean-dojo.github.io/TorchLean/blueprint/Tensor-Programming/TorchLean-API/
[data]: https://lean-dojo.github.io/TorchLean/blueprint/Machine-Learning-and-Training/Data-and-Loaders/
[ir]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/
[compilers]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/IR-and-Compilers/
[proofs]: https://lean-dojo.github.io/TorchLean/blueprint/Automatic-Differentiation/Autograd-Proofs/
[rl]: https://lean-dojo.github.io/TorchLean/blueprint/Modern-Architectures-and-Applications/Reinforcement-Learning/
[profiling]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/Profiling-TorchLean-Programs/

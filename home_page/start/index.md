---
title: Getting Started
layout: default
---

# Getting Started

Once you've [installed TorchLean]({{ '/installation/' | relative_url }}), run these commands from
the repository root. We'll build the library, train a small network and try interval bound
propagation (IBP) on a model.

```bash
scripts/lake.sh build
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 10 --arithmetic ieee
scripts/lake.sh exe verify -- torchlean-ibp
```

`quickstart_mlp` trains a 2-8-1 ReLU network with Adam on the mean squared error over a grid of 25
points. With `--arithmetic ieee` every step (forward pass, loss, reverse mode and parameter update)
runs in FloatLib's binary32. `torchlean-ibp` lowers a TorchLean model to a graph of registered
operators and propagates an input interval through that graph.

On a GPU build, put `-Kcuda=true` (NVIDIA) or `-Krocm=true -Klibtorch_home=$TORCH` (AMD) right
after `scripts/lake.sh` and replace `--device cpu` with `--device cuda`. ROCm's torch also calls
AMD GPUs `cuda` devices. The [GPU page]({{ '/cuda/' | relative_url }}) describes what runs where.

Both executables list their entry points:

```bash
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe verify --help
```

`torchlean` groups its examples into quickstarts, well-known models on small datasets, supervised
and vision models, sequence models, generative models and operator learning, reinforcement
learning, external graphs and weights, data, and deep dives. `verify` lists the checkers: the
TorchLean IBP and CROWN workflows, an IBP certificate check (`ibp-cert`), PINN certificates, ODE
enclosures, VNN-COMP-style MNIST queries, 3D projection certificates, spline certificates and
two-stage Lyapunov experiments.

## A Model in Lean

Here is the same 2-8-1 network as Lean code, trained with SGD on four points. Tensor types are
written `Tensor α [dims...]` with the element type first, so `Tensor Float [4, 2]` is a 4 × 2
tensor of `Float` values. `nn.Sequential!` is scoped syntax, so the file needs `open TorchLean`.

```lean
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
open TorchLean

/-- A two-layer regression model. The dimensions are checked when the layers are composed. -/
def model :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]

-- Four input rows, each containing two features.
def xs : Tensor Float [4, 2] :=
  [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]

-- One regression target for each input row.
def ys : Tensor Float [4, 1] :=
  [[0.2], [1.0], [1.0], [1.8]]

-- The leading `4` counts samples, and each sample has shapes `[2]` and `[1]`.
def data : Data.Dataset [2] [1] := Data.fromTensors xs ys

def trainOnce : IO Unit := do
  let trainer :=
    Trainer.create model
      { objective := .mse
        optimizer := optim.sgd { lr := 0.05 } }
  -- Inspect the initialized model before any parameter updates.
  let initialPrediction ← trainer.predict ([0.5, -0.25] : Tensor Float [2])
  IO.println s!"initial={reprStr initialPrediction}"
  -- Each step averages 16 sample gradients at one parameter point, then updates once.
  -- Training returns a result that retains the updated parameters and run report.
  let trained ← trainer.train data { steps := 200, samplesPerStep := 16, logEvery := 25 }
  trained.printSummary
```

`Trainer.create` takes the model and a configuration. `trainer.train` takes the dataset and a
`TrainOptions` record, in which `steps` is required and `samplesPerStep` is the number of sample
gradients averaged before each update. The result holds the updated parameters and the run report.
The signatures use `Float`, but the run executes in binary32 by default.

## Choosing a Precision

The element type of a tensor can be any FloatLib binary format. FloatLib names the interchange
formats `Binary32`, `Binary64` and `Binary128`, and `ExecFloat.Binary` builds any other width:

```lean
import TorchLean.NN.Sequential.Training
open TorchLean
open FloatLib.Floats

abbrev Custom :=
  ExecFloat.Binary (exponentBits := 11) (fractionBits := 80)

def ordinaryInput : Tensor Binary32 [2] := [1.5, 2.25]

def preciseInput : Tensor Binary128 [2] :=
  [1.5, Rat.cast (1 + 1 / (2 ^ 100 : Nat) : Rat)]

def customInput : Tensor Custom [2] :=
  [1.5, Rat.cast (1 + 1 / (2 ^ 70 : Nat) : Rat)]
```

The two wider inputs keep fractions that binary64 rounds away at 1. A rational cast rounds directly
into the chosen format. A configured format needs at least two exponent bits, a positive fraction
width and a valid exponent bias. Wider formats cost more memory and time.

To keep such a scalar through training:

- **Typed graphs.** For the built model `m := nn.build 2026 model`,
  `TensorPack Binary128 (nn.Sequential.stateShapes m)` holds the parameters and buffers, and
  `nn.Sequential.lowerToTypedGraph m (α := Binary128)` keeps that scalar through parameters,
  activations and derivatives on the typed CPU path. The
  [tensor chapter]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
  works through an affine model with exact output and derivative checks.
- **Typed trainer sessions.** The supervised trainer above uses `Float` datasets and reports.
  `trainer.open (.cpu Binary128)` opens a session whose samples, predictions, losses, reports and
  model-state checkpoints have that type. Typed sessions run on the CPU, reject custom backend
  profiles and have no attached verifier, so `Result.verify` returns an error. Seeded
  initialization and optimizer and scheduler settings still start from `Float` values, so supply
  typed initial state when those values need the extra precision.
- **Your own loop.** Pass the parameter gradients from `nn.TypedGraphModel.vjp` to
  `nn.sgdStep model lr state gradient`. The learning rate, state and updates then use the selected
  scalar. The
  [typed training example](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Quickstart/TypedTraining.lean)
  runs this loop for half squared error with immutable CPU state. It preserves frozen entries and
  rejects models with buffer-update hooks such as BatchNorm, so it provides neither their
  running-statistics updates nor the trainer's checkpoint interface.

On the GPU, the eager tape keeps binary32 for `Float32` and binary64 for `Float`, including saved
values, gradients and optimizer state. Computations in configured binary formats can also record
supported arithmetic on the GPU tape at full width, but that doesn't extend native optimizers or
LibTorch's operator catalogue to those formats.

## Defining an Operator

`custom_op` declares an operator from its formula on one scalar:

```lean
import TorchLean.NN.CustomOp
open TorchLean

custom_op softsign (x : α) : α := x / (1 + Algebraic.abs x)

#eval softsign.run ([-2, 0.5, 3] : Tensor Float32 [3])  -- [-0.666667, 0.333333, 0.750000]
```

The declaration gives the tensor function at every scalar, and for a formula of one or two
arguments that the tape can record, a layer for `nn.Sequential!` and the gradient on the tape. It
also gives an IR operator for graphs written by hand or loaded from saved artifacts and, with one
more import, the formula's roundoff bound. A formula that uses only `+`, `-`, `*`, `/`, negation, `fma`, comparisons and `if`
also gets a GPU kernel with a proof that the kernel computes the formula. Softsign uses `abs`, so
it has no kernel: `softsign.run` with `device := .cuda` fails unless `grad := true` records it on
the tape, and on the GPU it runs as `softsign.layer` through the tape.

`scripts/lake.sh exe torchlean quickstart_custom_ops` trains a small model with softsign and a
two-argument gate as layers. The
[custom computations example]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
covers each part, derivatives included.

## Next Steps

Guide chapters that build on this page:

1. [Tensor Programming]({{ '/blueprint/Tensor-Programming/' | relative_url }}): dependently typed
   tensors, shapes, broadcasting and the tensor API.
2. [Machine Learning and Training]({{ '/blueprint/Machine-Learning-and-Training/' | relative_url }}):
   layers, parameter packs, datasets, losses, optimizers, the trainer and run configuration.
3. [Automatic Differentiation]({{ '/blueprint/Automatic-Differentiation/' | relative_url }}):
   JVPs and VJPs, the tape and its saved tensors, and the autograd proofs.
4. [Mathematical Semantics of ML
   Operators]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/' | relative_url }}): the
   specification layer, the operator table and the semantics of each operator family.
5. [Intermediate Representations and
   Compilers]({{ '/blueprint/Intermediate-Representations-and-Compilers/' | relative_url }}): the
   graph IR, its denotation and shape checks, and lowering.
6. [PyTorch, JAX and StableHLO]({{ '/blueprint/PyTorch-JAX-and-StableHLO/' | relative_url }}):
   importing and exporting computations, and the interfaces to external tools.
7. [Floating-Point Arithmetic and Numerical
   Analysis]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/' | relative_url }}):
   real-valued specifications, executable floating-point semantics and roundoff bounds.
8. [GPU Execution and Kernel
   Generation]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/' | relative_url }}): generated
   kernels, custom computations, backend selection and the native runtime boundary.
9. [Formal Verification and
   Certificates]({{ '/blueprint/Formal-Verification-and-Certificates/' | relative_url }}): IBP,
   CROWN, certificate checking and two-stage workflows.

Common tasks:

- Train for longer: `scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 100 --arithmetic ieee`.
- Train with your own operators: `scripts/lake.sh exe torchlean quickstart_custom_ops`.
- Inspect a scientific ML run: [Scientific ML]({{ '/examples/scientific-ml/' | relative_url }}).
- Check a certificate or bound pass: [Verification Bounds]({{ '/examples/verification/' | relative_url }}).
- Check a PyTorch or JAX computation: [Checking a captured computation]({{ '/examples/verify/' | relative_url }}).
- Follow declaration and proof dependencies: [Formalization Map]({{ '/blueprint/Formalization-Map/' | relative_url }}).
- Explore module dependencies: [Import graphs]({{ '/graphs/' | relative_url }}).
- Browse all runnable examples: [Examples]({{ '/examples/' | relative_url }}).

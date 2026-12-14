<h1 align="center">
  <img src="home_page/assets/media/brand/torchlean-logo.png" alt="TorchLean logo" width="88" align="center">
  Formalizing Neural Networks in Lean
</h1>

<p align="center">
  <a href="https://lean-dojo.github.io/TorchLean/">Website</a> ·
  <a href="https://lean-dojo.github.io/TorchLean/blueprint/">Guide</a> ·
  <a href="https://lean-dojo.github.io/TorchLean/examples/">Examples</a> ·
  <a href="https://arxiv.org/abs/2602.22631">Paper</a>
</p>

TorchLean is an open-source framework for tensor programming, machine learning and scientific
computing in Lean 4. Our goal is to write a model or a numerical algorithm once,
run it on a CPU or GPU, differentiate it and prove properties about the same implementation.

TorchLean also works with models written in other frameworks: we import computations from
PyTorch and JAX into the same intermediate representation (IR) we use for models written in
Lean. We also support [StableHLO](python/README.md#stablehlo) and [ONNX](docs/ONNX.md), so you
can use TorchLean with other frameworks that export to either format, provided we support the
operations in your model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/torchlean-dark.svg">
  <img src="docs/figures/torchlean.svg" width="100%" alt="Lean models, PyTorch graphs, Jaxprs and supported StableHLO and ONNX programs share TorchLean's IR. We can check the graph, compare evaluations and prove properties in Lean.">
</picture>

With the computation in Lean, we can type-check it, run it at different precisions,
compare the results with the original framework and prove properties about the graph.
We use Mathlib for the underlying mathematics and [FloatLib](https://github.com/lean-dojo/FloatLib)
for floating-point arithmetic, interval bounds and rounding proofs.

## Installation

Install [Elan](https://github.com/leanprover/elan), then run

```bash
git clone https://github.com/lean-dojo/TorchLean.git
cd TorchLean
scripts/lake.sh exe cache get
scripts/lake.sh build
```

For platform-specific instructions and GPU support (CUDA or ROCm), see the
[installation guide](https://lean-dojo.github.io/TorchLean/installation/).

## Quickstart

```bash
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 50

# On an NVIDIA GPU, with LibTorch
export TORCHLEAN_LIBTORCH_HOME=/absolute/path/to/libtorch
scripts/lake.sh -Kcuda=true build
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp --device cuda --steps 50

# On an AMD GPU, with ROCm and a ROCm build of torch (it presents AMD GPUs as `cuda` devices)
export PYTORCH_ROCM_ARCH=gfx950  # your GPU's architecture
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
scripts/lake.sh -Krocm=true -Klibtorch_home=$TORCH exe torchlean quickstart_mlp --device cuda --steps 50
```

The first command trains a small MLP on the CPU using `Float32`. For binary128 or a custom format,
set the scalar type as in the [typed training
example](TorchLeanExamples/Quickstart/TypedTraining.lean).

Here's how we'd define and train a two-layer network in Lean. In `Tensor Float [4, 2]`,
`Float` is the type of each entry and `[4, 2]` is the shape. In this example we have four
samples with two features each.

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

-- The leading `4` counts samples; each sample has shapes `[2]` and `[1]`.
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

### Importing a Python model

From the repository root, install the Python package with `python -m pip install -e python`,
build the checker with `scripts/lake.sh build verify`, and put `@torchlean.compile` on a model
class:

```python
import torch
import torchlean

@torchlean.compile
class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(2, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)
        )

    def forward(self, inputs):
        return self.layers(inputs)

model = MLP()
batch = torch.ones(32, 2)
prediction = model(batch)
prediction.sum().backward()
print(model.torchlean.report["ok"])
```

The first time we call `model(batch)`, TorchLean captures the computation for the batch and
checks the graph's structure and types in Lean. PyTorch runs the model and computes its gradients
on the original device. Later calls with compatible inputs reuse the graph.

You can also put `@torchlean.compile` on a PyTorch or JAX function. For an existing PyTorch module,
use `model = torchlean.compile(model)` to keep its parameters and training methods. If the class
overrides `__call__`, decorate the class itself. Unsupported captures and failed checks raise an
error.

For TensorFlow, JAX or PyTorch through `torch_xla`, we can import a StableHLO module as MLIR text
or bytecode. The reader needs JAX 0.12.1 or later, regardless of which framework wrote the file.
See the [operation table](python/README.md#stablehlo) and the [ONNX importer](docs/ONNX.md).

A successful check tells us the graph is well formed. We still need a separate argument to show that
the graph represents the original Python program. To see how its outputs compare with Python on a
given input, or export it to Lean for a proof, try the [captured computation
example](https://lean-dojo.github.io/TorchLean/examples/verify/). The [Python
binding](bindings/python/README.md) lets you run the checker in the same process.

## Commands

```bash
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe verify --help
scripts/lake.sh exe verify -- torchlean-ibp
```

To build the examples, run

```bash
scripts/lake.sh build TorchLeanExamples
```

## Using TorchLean from another Lean project

Add TorchLean to your `lakefile.lean`.

```lean
require TorchLean from git "https://github.com/lean-dojo/TorchLean.git" @ "main"
```

Then run these commands from your project directory.

```bash
lake update
lake exe cache get
lake build
```

Import only the modules you need.
[`TorchLean/NN`](TorchLean/NN/README.md) holds `TorchLean.nn`, `TorchLean.Data`,
`TorchLean.Trainer` and `TorchLean.optim`. Import `TorchLean.Verify.Trainer` to call
`trained.verify center (radius := r)` after training, and `TorchLean.Verify.CROWN.Arithmetic` to
lower a model to an IR graph yourself (`IR.lowerForward`) and run the bound passes on it.

For CPU and GPU build options, see the [instructions for downstream
projects](https://lean-dojo.github.io/TorchLean/installation/#use-torchlean-from-another-lean-project).

## A short tour

### Execution

We record the forward pass on a Lean tape. On the CPU we evaluate the Lean rules for each
operation. On a GPU we call ATen through LibTorch or compile a kernel with NVRTC or hipRTC.
In both cases TorchLean uses the tape to compute gradients.

### Training on a GPU

During training we keep the tensors, parameters and optimizer state on the GPU. This works for
all the optimizers in `optim.Algorithm` and for custom entrywise updates written as
`optim.Lanes.Rule`.

We also compute the range checks for attention, scaled products and normalization on the GPU
and recompute flagged entries there. Batch normalization updates its running statistics on the
device. Gathers, scatters and embeddings compute their indices there too, with one exception
for deterministic binary16 or bfloat16 scatter-add. Most native backward passes skip gradients
we don't need, e.g. the gradient with respect to the input data. Recurrent layers process the
whole minibatch and graph layers propagate along edge lists.

For physics-informed neural networks, the loss often depends on derivatives of the model with
respect to its inputs. We can include these derivatives in the loss with `autograd.Model.jetRef`
and train on the GPU when the operators have forward rules. See
[derivatives inside a loss](docs/AUTOGRAD.md#derivatives-inside-a-loss-on-any-device) and
[GPU kernels and host operations](docs/TRUST_BOUNDARIES.md#kernels-and-host-steps-outside-aten).

### Profiling

We use `TorchLean.Profiler` to time individual steps, phases, operators and backward nodes.
On CUDA we also measure device time on PyTorch's stream. Running
`scripts/lake.sh exe torchlean --profile=DIR quickstart_mlp` gives you a Perfetto trace and a
JSON summary. You can compare two runs with `torchlean profile compare`. The
[profiling guide][profiling] explains how we aggregate the timings and what we've proved about
that calculation.

[profiling]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/Profiling-TorchLean-Programs/

### Custom tensor computations

A scalar computation is an ordinary Lean function, applied to a tensor on the device chosen at the
call site:

```lean
import TorchLean.NN.Kernel.Function
open TorchLean

def square := fun (x : Float32) => x * x

def input : Tensor Float32 [3] := Tensor.ofFn fun i => Float32.ofNat (i.val + 1)
def onCpu : IO (Tensor Float32 [3]) := square.run input (device := .cpu)
def onGpu : IO (Tensor Float32 [3]) := square.run input (device := .cuda)

#eval square.run input (device := .cpu)
-- [1.000000, 4.000000, 9.000000]
```

The CPU is the default and runs the Lean function itself. On the GPU, supported computations
compile through NVRTC or hipRTC, with native FP32/FP64 or configured binary arithmetic. A scalar
format that only the CPU supports runs on the CPU at its own precision, with a diagnostic.
Unsupported code for a GPU-capable type, or an unavailable GPU, returns an error. Functions can
capture scalar parameters supplied at run time, and `f.zipWith left right` combines two tensors of
the same shape. Whole-tensor functions use the same call, `f.run input`. Indexed programs support
bounded loops and fixed-parameter numerical recurrences, with a Lean-checked correspondence to the
recursive equations. `(grad := true)` records supported operations on the autograd tape, and the
result has `.value` and `.backward`. The call site infers shapes and storage from the input. The
tape doesn't record arbitrary indexed bodies, and for those `Program.gradient` compiles the
gradients into kernels, proved over the reals. The
[custom-operation guide](TorchLean/NN/Kernel/README.md) and the
[kernel compiler guide](docs/KERNEL.md) cover the supported operations, indexed programs, the
lowering proofs and the native execution boundary.

### Custom operators

`custom_op` declares an operator from its formula on one scalar:

```lean
import TorchLean.NN.CustomOp
open TorchLean

custom_op gate (x y : α) : α := x * y + x
```

That declaration gives the tensor function, a layer for a model, its gradient on the tape, a name in
saved graphs, a GPU kernel with a proof that it computes the formula (when the formula uses only
arithmetic, `fma`, comparisons and `if`) and, with one more import, its roundoff bound in every IEEE
format. `scripts/lake.sh exe torchlean quickstart_custom_ops` trains a small model with two of them,
and the [custom computations
example](https://lean-dojo.github.io/TorchLean/examples/custom-computations/#define-your-own-operator)
goes through each part.

### Gradients

For each operator other than `custom`, we define a forward map and a backward rule for the
scalar types that support it. For the backward rules that implement derivatives, we've proved
over the reals that they compute the adjoint of the Fréchet derivative under the stated
assumptions.

At points where the derivative doesn't exist, e.g. ReLU at zero, we specify the convention we
use. We also record when we've chosen a surrogate gradient, as in the straight-through estimator,
or when there's no rounding error to bound, as in a bit cast. To see the certificates for ReLU,
import `TorchLean.NN.Op.Pointwise.Domain` and `TorchLean.NN.Op.Piecewise` and run
`#op_certs Op.relu`.

The `op_deriv` tactic checks a handwritten backward pass against its forward definition. These are
real-arithmetic results, and rounding error needs a separate bound. The
[autograd guide](docs/AUTOGRAD.md#backward-passes) gives examples and side conditions.

### Recursion over trees

`TorchLean.CUDA.Tree` runs structurally recursive functions over inductive types on the GPU.
Derive `Sig.Inductive` for the type, then apply `Fold.of` to the Lean function. The compiler
stores the tree by levels and runs one kernel per level, with a Lean proof that the fold computes
the source function. Hylomorphisms cover recursion whose calls do not follow an input tree, and
unfolds build trees on the GPU. The [tree guide](TorchLean/CUDA/Tree/README.md) works through a
binary-tree sum and explains the supported recursion, the device API and the native execution
boundary.

### Precision and roundoff

Typed CPU tensors and models can use binary32, binary128 or a custom binary format from FloatLib
without converting through native floats. Custom GPU computations use hardware instructions where
the format allows it and integer-limb arithmetic otherwise. The LibTorch tape also records
configured arithmetic, while native model operators and optimizer checkpoints require native
dtypes. Decimal and posit formats run on the CPU. The
[typed training example](TorchLeanExamples/Quickstart/TypedTraining.lean) trains in binary128.
Import `TorchLean.NN.Sequential.Training` for typed graphs and SGD on typed model state, or
`TorchLean.NN.Trainer.Session` for typed trainer sessions.

FloatLib's `roundoff` tactic reads the Lean code of a numerical operation and proves absolute or
mixed error bounds under explicit assumptions, and TorchLean extends it to tensor entries, folds
and operators. For a function written once over any scalar, `roundoff` proves its bound for every
IEEE format at once, and `#roundoff_check` puts that bound next to the actual error at chosen
inputs. A bound theorem comes from a successful analysis, not from registration alone. The
[numerical runtime example](https://lean-dojo.github.io/TorchLean/examples/numerical-runtime/) and
the [roundoff guide](docs/ROUNDOFF.md) explain the supported bounds and the remaining gaps.

Floating-point addition isn't associative, so the order of a sum can change its result. Every
ordered operation (sums, products, dot products, contractions, matrix products, pools and scans)
takes a reduction order as its last argument, the left fold by default, as in
`Tensor.sum x (order := .pairwise)`. Orders compose: besides the left fold, pairwise and blocked
sums and explicit trees, an order can split its entries into blocks (`split`), deal them out
round-robin (`stride`), pair entries half the count apart (`halving`) or run backwards
(`reverse`). Every composition has its coverage and depth proved, so the ordered-sum error bound
applies to it. `#reduce_order` prints an order's tree, depth and error factor, and the
`reduce_order` tactic proves the coverage and a depth bound of a concrete composition:

```lean
import TorchLean.Tensor.Tactic.ReduceOrder
open TorchLean.Tensor.ReduceOrder

-- Blocks of 4, each added in two strided lanes that are then halved, the blocks left to right.
#reduce_order (split 4 (stride 2 leftFold halving) leftFold) 16
-- depth: 6, depthBound: 6
-- covers: yes
```

The IR stores the order of sums, contractions, matrix products and the other reductions. The
[reduction-order
example](https://lean-dojo.github.io/TorchLean/examples/numerical-runtime/#choosing-a-reduction-order)
shows what changes in binary32 and which bounds apply.

`TorchLean.Reveal` recovers the tree that a native sum or matrix product adds along from its outputs
on chosen inputs, following the method of FPRev, with a proof that it returns that tree, up to the
order of two children, for anything that adds along a binary tree. At 1,024 terms, one binary32
matrix-product entry from cuBLAS on an A100 is a tree of depth 36. The
[example](https://lean-dojo.github.io/TorchLean/examples/numerical-runtime/#which-order-does-a-native-sum-use)
runs it.

## Versions and coverage

TorchLean uses Lean 4.36.0, Mathlib v4.36.0 and FloatLib 4.5.0. The guide and the optional Python
binding use the same toolchain and the library's pinned dependencies.

We use LibTorch for both CUDA and ROCm. On an AMD Instinct MI355X with ROCm 7.2, 36 of the 37 GPU
checks pass. The other one finds that ROCm's cross-entropy kernel returns zero for a loss as small
as the least subnormal number, which TorchLean's semantics keep. TorchLean still uses that kernel on
AMD GPUs, and the [backend README](csrc/libtorch/README.md#building-it) says how the loss can
differ.

The Python frontend imports supported tensor computations from JAX and PyTorch, including
conditionals, scans and bounded while loops, StableHLO modules, and the static part of ONNX
models, whose initializers become trainable state ([docs/ONNX.md](docs/ONNX.md)). Safetensors
files are read and written in Lean, and name maps load PyTorch state dictionaries and Hugging Face,
Flax and MLX checkpoints ([docs/SAFETENSORS.md](docs/SAFETENSORS.md)). Supported
element types include standard binary floats, float8 formats, fixed-width integers, Booleans and
complex values as pairs of reals, and the artifact keeps element descriptors and explicit
conversions. Operation coverage differs by frontend and type. The Python package needs Python 3.12
or later.

The [IR guide](docs/IR.md) and the [PyTorch guide](docs/PYTORCH.md) give the supported operations,
precision rules, control-flow semantics and refusal cases.

## Repository layout

- [`TorchLean/Tensor`](TorchLean/Tensor/README.md): shape-indexed tensors and their operations,
  packed CPU storage, scalar formats, the operator table, reduction orders, proof automation and
  tensor proofs ([details](docs/TENSOR.md)).
- [`TorchLean/CUDA`](TorchLean/CUDA/README.md): the LibTorch boundary, the GPU compiler for custom
  computations, and folds over trees on the GPU ([details](docs/KERNEL.md)).
- [`TorchLean/NN`](TorchLean/NN/README.md): the application API, model and dynamical-system
  specifications, executable autograd, optimizers, training loops, `custom_op`, PyTorch
  import/export, Jaxpr and StableHLO graph import, RL runtime support, backend plans, the graph
  IR, the profiler, learning theory and proofs ([IR](docs/IR.md), [autograd](docs/AUTOGRAD.md),
  [PyTorch](docs/PYTORCH.md)).
- [`TorchLean/Verify`](TorchLean/Verify/README.md): CROWN and IBP, certificate checkers and CLI
  workflows, roundoff proofs, `#reveal_order`, and the floating-point bridges and contracts
  ([details](docs/VERIFY.md)).
- [`TorchLeanExamples`](TorchLeanExamples/README.md): quickstarts, runnable model examples,
  widgets, certificates and examples of importing models.
- [`TorchLeanTest`](TorchLeanTest/README.md): the tests behind `scripts/lake.sh test`, for what no
  proof covers: GPU kernels against the CPU semantics, native floats against FloatLib, file
  formats that other tools write, fixed bugs and one short run per model family.
- `csrc`: native sources, with the CPU tensor core in `csrc/cpu`, the LibTorch backend and its
  stub in [`csrc/libtorch`](csrc/libtorch/README.md), and the pinned Linux allocator in
  `csrc/runtime`.
- [`python`](python/README.md): the `torchlean` Python package, which imports PyTorch and JAX
  graphs, StableHLO modules and the static part of ONNX models into the IR and checks them.
- [`bindings/python`](bindings/python/README.md): the optional in-process Python binding of the
  checker.
- [`scripts`](scripts/README.md): the build, test and check scripts.
- `home_page`: the website, with the guide's source in `home_page/blueprint/TorchLeanBlueprint`.

## Proofs and trust boundaries

TorchLean proves properties of definitions written in Lean. It also checks certificates produced
by external tools, such as bound-propagation and scientific-computing workflows. An executable
certificate check reports that the checker accepted the certificate. A semantic guarantee also
needs the checker's soundness theorem and its hypotheses, and a Lean proof needs kernel-checked
evidence of acceptance. None of these checks certifies the program that produced the certificate.

CPU instructions, CUDA and HIP kernels, cuBLAS, LibTorch, PyTorch, Julia and other external
systems are runtime providers. [`docs/TRUST_BOUNDARIES.md`](docs/TRUST_BOUNDARIES.md) lists their
interfaces, their assumptions and the checks available for each, and separates graph checks,
real-valued proofs, numerical bounds and external execution assumptions.

The papers, books and standards that the specifications follow are in
[`docs/REFERENCES.md`](docs/REFERENCES.md), and third-party sources and licenses in
[`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md). Contribution guidelines, including
the naming convention and [the AI usage disclosure](docs/CONTRIBUTING.md#ai-usage-disclosure), are
in [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

## Citation

If TorchLean is useful in your work, please cite
[*TorchLean: Formalizing Neural Networks in Lean*](https://arxiv.org/abs/2602.22631):

```bibtex
@misc{george2026torchlean,
  title         = {TorchLean: Formalizing Neural Networks in Lean},
  author        = {George, Robert Joseph and Cruden, Jennifer and Adkisson, Will and
                   Zhong, Xiangru and Zhang, Huan and Anandkumar, Anima},
  year          = {2026},
  eprint        = {2602.22631},
  archivePrefix = {arXiv},
  primaryClass  = {cs.MS},
  url           = {https://arxiv.org/abs/2602.22631}
}
```

## License

TorchLean is released under the MIT License. See [`LICENSE`](LICENSE).

---
title: GPUs
layout: default
---

# GPUs

The same model can run on an NVIDIA GPU with CUDA or an AMD GPU with ROCm. In both cases
LibTorch evaluates supported `Float32`, `Float`, `Half` and `BFloat16` tensor
operations, while TorchLean keeps the differentiation tape, chooses the local backward operations
and manages their saved tensors. Model shapes and graph construction use the same Lean API as on
the CPU. We test the CUDA build with CUDA 13.5, 13.4, 13.0, 12.9 and 12.6 on an A100, and we ran
the GPU checks of the ROCm build with ROCm 7.2 on an [AMD Instinct MI355X](#amd-gpus).

## Execution Paths

An operation runs in one of four ways:

| Build | Device | The operation runs as |
| --- | --- | --- |
| default | CPU | Lean code and TorchLean's portable C tensor runtime |
| `-Kcuda=true` | NVIDIA GPU | an ATen operator of a CUDA build of torch, called through the LibTorch Stable ABI |
| `-Krocm=true` | AMD GPU | an ATen operator of a ROCm build of torch, through the same adapters |
| either GPU build | NVIDIA or AMD GPU | a kernel generated from the operator's scalar rule, compiled at run time by NVRTC (NVIDIA) or hipRTC (AMD) |

`-Kcuda=true` and `-Krocm=true` decide what Lake links. `--device cuda` (or `device := .cuda` in
Lean) asks the executable for the GPU, and an executable without a GPU backend rejects it instead
of running on the CPU. ROCm's torch presents AMD GPUs as `cuda` devices, so the same flag selects
an AMD GPU.

## Build and Run

Select a CUDA-enabled LibTorch SDK of torch 2.13 or later and build:

```bash
export TORCHLEAN_LIBTORCH_HOME=/opt/libtorch
scripts/lake.sh -Kcuda=true build
```

The [CUDA installation steps]({{ '/installation/#nvidia-cuda' | relative_url }}) get one from pip
(the torch package directory is the SDK), and the
[ROCm steps]({{ '/installation/#amd-rocm' | relative_url }}) do the same on an AMD GPU.

Run a small example with a built-in dataset:

```bash
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp --device cuda --steps 100
```

Run the numerical and native-boundary test suite:

```bash
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
```

Run the CUDA sanitizer suite after changing the native adapter:

```bash
scripts/checks/cuda.sh sanitize --all-tools
```

## Operator Coverage

The adapter calls ATen for elementwise arithmetic, reductions, matrix products, convolutions,
pooling, shape operations and FFTs. Attention is composed in Lean from matrix products and softmax,
with its own local VJP, and spectral layers from FFT, frequency mixing and inverse FFT. The tape
owns their saved buffers, and LibTorch supplies the numerical primitives without recording an
autograd graph. Model examples select this path with `--device cuda`.

Each registered operator with a GPU implementation has an entry in `LibTorch.OpKernel.ofOp`, through
which the GPU tape records it. For some pointwise operators we also generate the kernel ourselves
from the operator's scalar rule, at `Float32` and `Float`. `LibTorch.OpKernel.generated` covers
`reciprocal`, `leakyReLU`, `elu`, `softplus` with its linear tail, `clamp`, `sign`, `safeInv`,
`safeDiv`, `addcmul`, `addcdiv`, `lerp`, `fma` and the cast of a Boolean condition. ELU and
softplus take their exponential and logarithm from the vendor's math library. A session uses ATen's
entry where the backend [admits it](#admission-of-atens-kernels) and the generated one otherwise.

The pointwise operators with neither entry are those whose rule needs something the kernel language
lacks: a transcendental function (such as `erf`, `gelu` or `tan`), a square root (`rsqrt`,
`hypot`), rounding to an integer (`floor`, `round`, `fmod`), or a NaN test or sign bit (`fmax`,
`fmin`, `copysign`). `TorchLeanTest.CUDA.Generated` lists them with their reasons. A GPU session
refuses an operator without an entry, such as `fmax`, instead of moving its tensors to the CPU, and
the message names the tables that lack it and the kernels the backend refused. For `max`, `min` and
`clamp`, the entries compute the IEEE 754-2019 maximum and minimum as the CPU tape does (a NaN
propagates and `-0` orders below `+0`), and their gradients follow the CPU rules.

Attention materializes the full score and probability matrices, so its memory use is quadratic in
sequence length. It doesn't select a fused attention implementation.

### Lean computations and custom operators

Our own Lean calculations also run on the GPU, including arithmetic in configured binary formats
such as binary128. Supported calculations record values and gradients on the same tape without
narrowing them (the [custom computations
example]({{ '/examples/custom-computations/' | relative_url }}) shows how, and which operations can
be recorded). These formats don't extend the dtype support of LibTorch's model operators.

`custom_op` takes an operator's formula on one scalar. When the body uses only `+`, `-`, `*`, `/`,
negation, `fma`, comparisons and `if`, it generates the operator's GPU kernel with a proof that
the kernel computes the formula, along with gradient and tangent kernels. The proof is about the
kernel's Lean semantics, and `Kernel.CUDA.denotes_emit` relates it to the emitted source text.
Compilation by NVRTC or hipRTC and execution on the device are trusted foreign code that no Lean
theorem covers. NVRTC compiles these kernels with `--fmad=false`, `--ftz=false`, `--prec-div=true`
and `--prec-sqrt=true`. In the
[custom operator example]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }}),
`gate`, declared as `x * y + x`, runs as a generated kernel with `--device cuda`.

## Training on the Device

On a GPU session, a training step keeps its tensors on the device. The host prepares the next
minibatch and reads back the losses it logs.

- **Optimizers.** Every optimizer of `optim.Algorithm` updates the parameters and its own state on
  the device. SGD with and without momentum, AdaGrad, RMSProp and Adadelta are each written once,
  as an entrywise rule (`optim.Lanes.Rule`) whose host update is the same step over tensors, and
  `Session.entrywiseStepCUDA` runs a rule over the parameters in flat batches of one dtype, one
  launch per operation of the rule and batch. Any optimizer that acts entry by entry runs this way
  once it is written as a rule. Where an update `(m / (σ + ε)) lr` loses range, the device takes
  its exact value rounded once, as the host does, in binary64 too. Adam, AdamW, Muon and SOAP have
  device steps of their own, and `ParamList.update` moves target networks by Polyak averaging
  (`optim.Polyak.rule`) on the device. L-BFGS (`nn.ObjectiveModule.lbfgs`) keeps its flat
  parameters, gradients and history on the device and reads back only the loss of each evaluation
  and the scalar of each dot product and norm, as `torch.optim.LBFGS` does.
- **Range guards.** The scaled batched product, attention's values pullback and `mul_div` check
  their operands and results on the device (products outside the dtype's range, tiny or zero
  results, intermediates that are not finite), and an entry they flag is recomputed there as its
  exact value rounded once to the buffer's format. No flag is read on the host. The kernels are
  in `csrc/libtorch/exact.cpp`, and the recovered entries are tested bit for bit against the
  exact replays of the specification in binary32, binary64, binary16 and bfloat16.
- **Buffers.** Batch normalization updates its running mean and variance with the session's own
  operators, outside differentiation, so the update runs on the device and inside a replayed step.
  Where a channel's sum or squares overflow although its mean or variance does not, the two are
  computed again from the channel divided by its largest magnitude, in one kernel per update that
  decides every channel on the device and copies the channels whose statistics are finite.
- **Index data.** Gathers, scatters, embeddings and `indexAt` form their positions on the device
  from one entry per index and one per remaining axis, so labels, token ids and edge lists are
  uploaded as indices and never expanded on the host. The exception is a binary16 or bfloat16
  scatter-add with deterministic algorithms, which forms its positions on the host and doesn't
  replay. Masks and data-independent constants go through a device cache, so passing the same one
  again uploads nothing while it stays cached. Inside a replayed step each replay stages it again.
- **Gradients.** A native call that returns several gradients computes none for an input that
  needs none (the model's input, a target, a frozen weight) in the extrema, cross-entropy, layer
  normalization, the convolutions and the selective scan. Batch normalization, attention's values
  pullback and the scatter extrema compute their gradients together and drop the unneeded ones.
- **Gate activations.** Sigmoid's value and the sigmoid and tanh pullbacks are one kernel each on
  binary32 and binary64 buffers. Each runs the operations of the ATen composition it replaces
  (about forty kernels for a pullback) and writes the same words. A GRU training step at batch 32,
  32 time steps and width 128 launches 3,012 kernels where it launched 8,612.
- **Off-policy targets.** DDPG, TD3 and SAC compute their critic targets inside the critic's
  objective, from the target networks where they are, so an update on the device reads nothing
  back.

RNN, GRU and LSTM layers run each time step as one operation over the whole minibatch, graph
layers propagate along edge lists without an `[n, n]` matrix, and the trainer takes models of
token ids directly (`Trainer.create` on an `nn.IndexedModel`). A loss may contain input
derivatives of the model (`autograd.Model.jetRef`): a forward-mode interpreter runs each
operator's tangent rule with the session's operators, and the session's reverse sweep
differentiates the result. The [trust boundaries][trust-kernels] list each kernel outside ATen
with the test that checks it.

[trust-kernels]: https://github.com/lean-dojo/TorchLean/blob/main/docs/TRUST_BOUNDARIES.md#kernels-and-host-steps-outside-aten

## AMD GPUs

With `-Krocm=true` and a ROCm build of torch ([installation]({{ '/installation/#amd-rocm' | relative_url }})),
the same backend runs on AMD GPUs: ATen from the ROCm torch for the model operators, and our
generated kernels compiled with hipRTC. The `--device cuda` flags and `.cuda` device values above
work unchanged.

hipRTC compiles the generated kernels with `-ffp-contract=off`, keeps subnormals and uses correctly
rounded division and square root, matching the NVRTC options. Before anything else runs,
`scripts/amd/device_check.py` compiles a few kernels with hipRTC and compares them with the CPU. On
the MI355X (gfx950, ROCm 7.2.4) they matched bit for bit: float32 sums, products, fused
multiply-adds, division and square root with subnormals, float64 sums and division, and binary16
and bfloat16 sums, products and quotients. HIP's `__fsqrt_rn` isn't correctly rounded there, so the
kernels don't use it.

On the same GPU, 36 of the 37 GPU checks we ran passed, among them the replayed training steps,
mixed-precision steps, the tree kernels and a GPT-2-small block against its proved rounding bound.
The one that failed is the `numerics` check: at logits whose cross-entropy is the least subnormal
number, ROCm's ATen kernel returns zero, where TorchLean's semantics keep the subnormal. We don't
refuse a loss as basic as cross-entropy over a tail that small, so sessions on AMD GPUs still use
that kernel, and a cross-entropy loss there can differ from TorchLean's semantics in its subnormal
tail.
[`scripts/amd/README.md`](https://github.com/lean-dojo/TorchLean/blob/main/scripts/amd/README.md)
explains how to run the same checks on an AMD machine.

The ROCm torch wheel's `libdrm_amdgpu` prints `(null): No such file or directory` once per GPU when
an executable under the build's `bin/` can't find its table of GPU names, `amdgpu.ids`. The message
is harmless, and pointing `AMDGPU_ASIC_ID_TABLE_PATHS` at the wheel's `share/libdrm` removes it.

### Admission of ATen's kernels

A recorded run of a backend's GPU checks can refuse one of ATen's kernels, and sessions on that
backend then stop using it. `Backend.Admission.runs` holds these runs: the GPU runtime and its
release as the bridge reports them (such as `HIP 7.2` or `CUDA 13.0`), the torch release, the
device, the date, how many checks passed, and the kernels its failed checks refuse, each with the
check and its finding. An operator whose kernel is refused runs on its generated entry if it has
one, and otherwise fails to select a kernel, with the check and its finding in the message. A
backend with no run of its own takes the refusals of its runtime's runs and warns once that it has
no checked run.

Neither recorded run refuses anything. The A100 run (CUDA 13.0, torch 2.13.0) passed all 38 of its
checks, and the MI355X run records its cross-entropy failure (above) without refusing the kernel,
so sessions on NVIDIA and AMD GPUs keep ATen's entries. Of the CUDA builds we test, only CUDA 13.0
with torch 2.13.0 has a recorded run. To check a new runtime, torch release or native entry, run
the checks of `gpu_checks list` on it and record the run.

## Determinism

Floating-point addition is not associative, so the evaluation order of a reduction can change its
result. Strict deterministic algorithms are requested through the typed LibTorch controls:

```lean
import TorchLean.CUDA.LibTorch.Controls

def enableDeterminism : IO Unit :=
  TorchLean.LibTorch.setDeterministic true
```

`setDeterministic : Bool → IO Unit` checks the native setting and disables convolution
benchmarking. A later operation fails if the SDK can't meet the request.

The same policy can be selected at process startup:

```bash
TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS=1 \
  scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp --device cuda --steps 100
```

Deterministic execution doesn't establish bitwise agreement with a particular FloatLib reference
or across torch releases and devices, and apart from the sum of a whole tensor and sums along an
axis it fixes no particular order of addition.

The largest entry of each row (`Buffer.reduceMaxByRow`, which softmax subtracts) ignores NaNs and
counts `+0` above `-0`, so it's the same word whatever order the entries are compared in, with or
without deterministic algorithms.

With deterministic algorithms, the sum of a whole tensor follows the tree of
`LibTorch.reduceSumTree`, one kernel a pass, and a sum along an axis is the fold in order along it,
one kernel. A fold in order is one chain of additions, so it's slow along a long axis: one row of
2^20 binary32 entries takes 7.6 ms on an A100, where ATen's sum takes 0.04 ms.

When we want a fixed order, `TorchLean.LibTorch.setReproducibleMatmul true`, or
`reproducibleMatmul := true` in `Session.Config`, computes matrix products in binary32 and binary64
with our own kernel instead of ATen's (cuBLAS on NVIDIA GPUs). Each entry adds the sums of 32-wide
blocks of the inner dimension from left to right, each block a chain of fused multiply-adds from
zero. On any GPU whose fused multiply-add and addition follow IEEE 754, the bits of a finite or
infinite entry then depend only on its row and column, not on the shape of the call. On an A100
the [order reveal]({{ '/examples/numerical-runtime/#which-order-does-a-native-sum-use' | relative_url }})
finds exactly `blocked 32`, and that order has a proved error bound. It's slower than cuBLAS. With
`reproducibleConv := true` as well, convolutions run as matrix products of their windows through
the same kernel.

The
[GPU chapter]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/' | relative_url }})
explains the numerical contracts and what the GPU tests establish. For provider selection, VJP
ownership and assurance policies, read the
[backend planner]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Backend-Selection/' | relative_url }})
page.

---
title: Installation
layout: default
redirect_from:
  - /backends/
---

# Installation

## CPU Installation

TorchLean's build wrapper requires Bash and Python 3.12 or later. Before building, install the
compiler tools described for your platform below.

Optional [dataset preparation](https://github.com/lean-dojo/TorchLean/tree/main/scripts/datasets)
requires Python 3.12+ and NumPy (WikiText also needs PyArrow). You don't need these packages to
build the CPU library or run its offline examples.

First install [Elan](https://github.com/leanprover/elan), the Lean toolchain manager. On Linux or
macOS:

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
```

Open a new terminal so that `elan`, `lean`, and `lake` are on your `PATH`, then clone and build
TorchLean:

```bash
git clone https://github.com/lean-dojo/TorchLean.git
cd TorchLean
scripts/lake.sh exe cache get
scripts/lake.sh build
```

The cache command downloads compatible prebuilt Lean dependencies when they're available. It's safe
to omit (`scripts/lake.sh build` compiles anything that is missing).

Use `scripts/lake.sh` for commands in this checkout: it keeps CPU, CUDA and ROCm artifacts in
separate build directories and holds a checkout lock while Lake runs. If you've built with raw Lake
and `.lake/build` is a real directory, move it aside once before using the wrapper.

Run a small model to check the executable path:

```bash
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 10
```

If it prints the model's prediction before and after training, the installation works. Both
executables list their entry points:

```bash
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe verify --help
```

GPU execution goes through LibTorch, set up as described below. The Lean model code is the same on
every device.

| Platform | CPU | NVIDIA GPU | AMD GPU | Status |
| --- | --- | --- | --- | --- |
| Linux | &#10003; | &#10003; Through LibTorch | &#10003; Through a ROCm build of torch | Supported |
| macOS, Intel or Apple silicon | &#10003; | Not applicable | Not applicable | CPU supported, GPU unsupported |
| Windows with WSL2 | &#10003; Linux path | &#10003; CUDA on WSL2 | Not validated | Recommended Windows setup |
| Native Windows | Unsupported | Not validated | Not validated | Unsupported (use WSL2) |

LibTorch is the GPU backend: build with `-Kcuda=true` (or `-Krocm=true` on an AMD GPU) and run
with `--device cuda`. `--device gpu` (or `device := .cuda` in Lean) also selects the GPU through
LibTorch, and fails instead of falling back to the CPU if that GPU runtime is unavailable. A plain
build uses the portable CPU runtime and doesn't link LibTorch. On the GPU, TorchLean calls ATen
(LibTorch's tensor library) for tensor values and local gradients, with LibTorch's autograd
recording disabled, and keeps its own tape, backward traversal and optimizer state. TorchLean's
generated kernels compile at run time with NVRTC on NVIDIA GPUs and hipRTC on AMD GPUs.

## Linux

### CPU

You need Git, `curl`, Bash, Python 3.12 or later, and a C/C++ compiler. On Ubuntu or Debian:

```bash
sudo apt update
sudo apt install -y git curl bash python3 build-essential
```

Then follow the CPU installation steps above. By default the build uses the portable CPU runtime,
plus one unavailable-backend shim that supplies the GPU symbols so CPU-only machines can compile
the complete Lean project. GPU requests fail with instructions to rebuild with LibTorch.

### NVIDIA CUDA

You'll need an NVIDIA driver for CUDA 13.0, CMake 3.22 or later, and Make. On WSL2, install the
driver on Windows and the rest inside Ubuntu, following NVIDIA's [CUDA on WSL
guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Check the driver before building:

```bash
nvidia-smi
```

The pair with a recorded run of TorchLean's GPU checks is CUDA 13.0.3 with torch 2.13.0+cu130,
both from pip. The torch package directory is the LibTorch SDK. NVIDIA's CUDA 13 wheels put the
toolkit, `nvcc` included, in one directory, `nvidia/cu13`, which we copy into a toolkit root with
the `lib64` link and the unversioned library links that CMake looks for:

```bash
python3 -m venv ~/torchlean-cuda
. ~/torchlean-cuda/bin/activate
python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'cuda-toolkit[nvcc,crt,nvvm,cccl]==13.0.3.0'
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
CUDA=~/torchlean-cuda/cuda-13.0.3
cp -a "$SITE/nvidia/cu13" "$CUDA"
ln -s lib "$CUDA/lib64"
(cd "$CUDA/lib" && for f in lib*.so.*; do
  case $f in *.so.*.*) ;; *) [ -e "${f%%.so.*}.so" ] || ln -s "$f" "${f%%.so.*}.so" ;; esac
done)
```

Then, in the TorchLean checkout:

```bash
export TORCHLEAN_LIBTORCH_HOME=$SITE/torch
export CUDACXX=$CUDA/bin/nvcc PATH=$CUDA/bin:$PATH
export TORCHLEAN_LIBTORCH_CMAKE_ARGS="[\"-DCUDA_nvrtc_LIBRARY=$SITE/nvidia/cu13/lib/libnvrtc.so.13\"]"
export TORCH_CUDA_ARCH_LIST=8.0
scripts/lake.sh -Kcuda=true build
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp \
  --device cuda --steps 10 --show-backend
```

`CUDACXX` is the `nvcc` that torch's CMake package runs, and `CUDA_nvrtc_LIBRARY` is the NVRTC
library that TorchLean's generated kernels compile with, from the NVRTC wheel that torch installs.
`TORCH_CUDA_ARCH_LIST` is your GPU's compute capability (8.0 is the A100's), which the SDK's
configure probes read. Keep these exports for every later `build`, `exe` and `env` run.

We also pass the CUDA tests on an A100 with CUDA 13.5.0, 13.4.1, 12.9.1 and 12.6.3, with torch 2.13
to 2.15. The
[backend notes](https://github.com/lean-dojo/TorchLean/blob/main/csrc/libtorch/README.md#building-it)
give the torch package of each and how we put its toolkit together (the CUDA 12 wheels have no
`nvcc`). These pairs, like every pair but CUDA 13.0 with torch 2.13.0, have no recorded run, so
with them TorchLean prints once that the pair has no checked run.

The two CUDA choices happen at different times: `-Kcuda=true` tells Lake to compile the C++
adapters and link LibTorch, and `--device cuda` asks the executable to use it. A CPU-linked
executable rejects `--device cuda` instead of silently moving the run back to the CPU.

Our wrapper selects the CUDA build cache and passes `-R` to Lake automatically (so the build
description is recomputed when you switch configurations). For the CUDA regression suite, run:

```bash
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true exe nn_tests_suite
```

See the [GPU guide]({{ '/cuda/' | relative_url }}) for deterministic reductions, the GPU checks,
sanitizers, and AMD GPUs.

The SDK's CMake configuration supplies its compiler ABI flags and library dependencies. TorchLean
compiles C++ adapters, while the torch runtime supplies ATen's GPU kernels and their supported
architectures. The tensor operations use the LibTorch Stable ABI and can run with a later torch
runtime. Allocator statistics, memory-fraction controls and `emptyCache` require torch 2.13 to
2.15. You can also pass the SDK path to Lake:

```bash
scripts/lake.sh -Kcuda=true \
  -Klibtorch_home=/absolute/path/to/libtorch build
scripts/lake.sh -Kcuda=true \
  -Klibtorch_home=/absolute/path/to/libtorch test
```

Our maintained CUDA profile uses attention composed in Lean from matrix products, masking, softmax,
and a local VJP. LibTorch supplies the numerical primitives, while TorchLean's tape owns Q/K/V and
the saved probabilities. The full score matrices require quadratic memory in sequence length. The
[backend
chapter]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Backend-Selection/' | relative_url }})
explains its per-operation selection and backward boundary.

### AMD ROCm

For Linux with an AMD Instinct GPU, install ROCm and its driver, a ROCm build of torch 2.13 or
later (for example `torch==2.13.0+rocm7.2` from `https://download.pytorch.org/whl/rocm7.2`), CMake
3.25 or later, and Make. The torch wheel bundles its own HIP runtime, but the build still needs
ROCm's HIP CMake packages and headers, which it finds under `ROCM_PATH` (`/opt/rocm` by default),
and `PYTORCH_ROCM_ARCH` set to your GPU's architecture (`gfx950` on an MI355X). Point
`-Klibtorch_home` to the installed torch package directory.

```bash
export PYTORCH_ROCM_ARCH=gfx950
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
scripts/lake.sh -Krocm=true -Klibtorch_home=$TORCH build
scripts/lake.sh -Krocm=true -Klibtorch_home=$TORCH exe torchlean quickstart_mlp \
  --device cuda --steps 10 --show-backend
```

`-Krocm=true` builds the executable with LibTorch for ROCm, and TorchLean's generated kernels
compile with hipRTC. ROCm's torch presents AMD GPUs as `cuda` devices, so `--device cuda` runs the
example on the AMD GPU. See the [GPU guide]({{ '/cuda/#amd-gpus' | relative_url }}) for what we
check on AMD hardware.

On an MI355X with ROCm 7.2.4, 36 of 37 GPU checks passed. In the remaining check, ROCm's
cross-entropy kernel returned zero for a loss that TorchLean computes as the least positive
subnormal. TorchLean uses ROCm's kernel on AMD, so a training run can observe this difference.

## macOS

Install Apple's command-line developer tools and ensure Python 3.12 or later is available, then
install Elan and TorchLean:

```bash
xcode-select --install
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/lean-dojo/TorchLean.git
cd TorchLean
scripts/lake.sh exe cache get
scripts/lake.sh build
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 10
```

The CPU path works on Intel and Apple silicon. Modern macOS has no NVIDIA CUDA execution path.
TorchLean has no Metal/MPS kernels, and `--device metal` fails as an unknown device instead of
quietly running the CPU implementation.

## Windows

### Recommended: WSL2

Ubuntu under WSL2 is the supported Windows setup. In an administrator PowerShell prompt:

```powershell
wsl --install -d Ubuntu
```

After Windows restarts, open Ubuntu and follow the Linux instructions. For an NVIDIA GPU, follow
NVIDIA's [CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Install the
Windows NVIDIA driver and the CUDA toolkit inside WSL, but don't install a second Linux display
driver inside WSL.

### Native Windows

Native Windows isn't a tested release path. Install Git, the Visual Studio C++ build tools, and the
Windows SDK, then install Elan from PowerShell:

```powershell
curl -O --location https://elan.lean-lang.org/elan-init.ps1
powershell -ExecutionPolicy Bypass -f elan-init.ps1
del elan-init.ps1
```

Installing these tools alone doesn't make the native runtime work on Windows, so use WSL2 for the
supported CPU and NVIDIA GPU paths.

## Python

To bring in computations from PyTorch or JAX, or StableHLO modules (which JAX, TensorFlow and
PyTorch through torch_xla all write), install the Python package from the checkout, with Python 3.12
or later, and build the checker once:

```bash
python -m pip install -e python
scripts/lake.sh build verify
```

Install the frontend for the computations you want to capture. We run the Python checks with
PyTorch 2.13.0 and JAX 0.12.1. They skip a frontend older than that, or fail under
`TORCHLEAN_REQUIRE_INTEROP=1`, and a release candidate or development build of either version
counts as older. Importing StableHLO requires JAX even when another framework produced the module.
[Checking a captured computation]({{ '/examples/verify/' | relative_url }}) has a first example.

## Use TorchLean From Another Lean Project

Add TorchLean to the downstream project's `lakefile.lean`, using the same Lean toolchain as
TorchLean:

```lean
require TorchLean from git "https://github.com/lean-dojo/TorchLean.git" @ "main"
```

For `#eval` and editor evaluation, add the CPU tensor library to your existing package declaration:

```lean
package MyProject where
  dynlibs := #[`@TorchLean/torchlean_tensor_cpu_shared]
```

Compiled executables link this library automatically, and the `dynlibs` entry also loads it in
Lean's interpreter.

To link the GPU backend in your project, set the Lake option `cuda` (NVIDIA) or `rocm` (AMD) to
`"true"` in the `with` clause of that `require`, as `-Kcuda=true` and `-Krocm=true` do in a
TorchLean checkout, and point `TORCHLEAN_LIBTORCH_HOME` to the SDK (for ROCm, the torch package
directory, with `PYTORCH_ROCM_ARCH` set as above).

Then update and build from the downstream project's root using its own Lake configuration:

```bash
lake update
lake exe cache get
lake build
```

A model file that uses the supervised trainer starts with:

```lean
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
open TorchLean
```

TorchLean includes [FloatLib](https://github.com/lean-dojo/FloatLib) for scalar arithmetic and
numerical proofs. For example:

```lean
import FloatLib
open FloatLib.Floats

def reading : Binary128 := 1.5
def scaled : Binary128 := reading * 2.25
```

Here the type chooses 113 bits of significand precision in a 128-bit IEEE layout, and literals are
rounded from exact rationals directly into the selected format. `ExecFloat.Binary` builds any other
width, and wider software formats use the same public arithmetic interface, but selecting one
doesn't add arbitrary-precision hardware support to CUDA or cuBLAS.

The [floating-point chapter]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
covers other formats, elementary functions and numerical proofs.

For development against a neighboring checkout, use a path dependency:

```lean
require TorchLean from "../TorchLean"
```

## From A Model To A Kernel

The model API is the same on every device. Before each operation runs, the backend planner checks
its provider, device and contract evidence against the selected profile. An unavailable provider
fails rather than changing the request. `--show-backend` on a model command prints the selected
implementations.

The default `libtorch_cuda` profile uses LibTorch numerical operations and TorchLean's tape.
Operations without retained CUDA parity checks record a LibTorch trust boundary, and the strict
`checked_cuda` profile rejects them. These profile names don't assert a Lean refinement proof for
LibTorch kernels. Reduction order remains part of each operation's numerical policy: an
implementation-defined CUDA reduction can't inherit a certificate for fixed-left accumulation.

The [backend
planner]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Backend-Selection/' | relative_url }})
page covers capsules, provider preference, VJP ownership, assurance policies and backend reports,
and the [GPU
execution]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/' | relative_url }})
page covers native dispatch on NVIDIA and AMD GPUs, boundary checks, determinism and operation
coverage.

## Check An Installation

These commands cover the normal CPU installation:

```bash
scripts/lake.sh build
scripts/lake.sh lint
scripts/lake.sh exe nn_tests_suite
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe verify --help
```

For CUDA, rebuild with `scripts/lake.sh -Kcuda=true build`, then run the suite with
`TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true exe nn_tests_suite`. That environment
variable makes an unavailable CUDA runtime a failure instead of allowing CUDA tests to skip.

For a complete account of Lean axioms, executable checkers, CUDA and FFI code, external artifact
producers, and floating-point assumptions, read
[`docs/TRUST_BOUNDARIES.md`](https://github.com/lean-dojo/TorchLean/blob/main/docs/TRUST_BOUNDARIES.md).

[Getting Started]({{ '/start/' | relative_url }}) continues from here: it trains a small model and
runs interval bound propagation.

## References

- [Elan: Lean toolchain manager](https://github.com/leanprover/elan).
- [Lean reference: validating
  proofs](https://lean-lang.org/doc/reference/latest/ValidatingProofs/).
- [NVIDIA CUDA Installation Guide for
  Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
- [NVIDIA CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
- [Installing LibTorch](https://docs.pytorch.org/cppdocs/installing.html).
- George C. Necula, ["Proof-Carrying Code"](https://doi.org/10.1145/263699.263712), POPL 1997.
  Kernel capsules are contract and provenance records, not proof-carrying binaries, and none of the
  maintained capsules carries a Lean refinement theorem for its implementation.

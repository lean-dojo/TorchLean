# TorchLean LibTorch backend

We call ATen from C++ through the LibTorch Stable ABI introduced in torch 2.13. This lets us use
the same build with torch 2.13 and later releases (see [Torch versions](#torch-versions)). It
builds for CUDA with `-Kcuda=true`, or for a ROCm torch on AMD GPUs with `-Krocm=true`. Lean
checks shapes and dispatches through the extern symbols. Native memory safety, torch's behavior
and floating-point execution lie outside Lean's kernel.

## An example

From the repository root, with the LibTorch SDK selected as the
[build instructions](../../scripts/README.md#libtorch-cuda-build) describe:

```bash
scripts/lake.sh -Kcuda=true build gpu_checks
scripts/lake.sh -Kcuda=true exe gpu_checks runtime
scripts/lake.sh -Kcuda=true exe gpu_checks Numerics.run
```

```text
  CUDA 13.0, torch 2.13.0, 1 visible devices
  device 0: compute capability 8.0
  [time] runtime: 0 ms
  numerics: fused arithmetic, ordered reductions and cross-entropy underflow passed
  [time] Numerics.run: 854 ms
```

On an AMD GPU with a ROCm build of torch, the same checks run with `-Krocm=true` and
`PYTORCH_ROCM_ARCH` set to the GPU's architecture:

```bash
export PYTORCH_ROCM_ARCH=gfx950
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
scripts/lake.sh -Krocm=true -Klibtorch_home=$TORCH build gpu_checks
scripts/lake.sh -Krocm=true -Klibtorch_home=$TORCH exe gpu_checks runtime
```

There `runtime` names the HIP runtime, `HIP 7.2` with `torch==2.13.0+rocm7.2`, and ROCm's torch
still calls its devices `cuda`. In the recorded run on an AMD Instinct MI355X, which
[Building it](#building-it) describes, `Numerics.run` failed with
`numerics: cross-entropy lost the combined subnormal tail`.

`gpu_checks list` names the other device checks, which [CUDA tests](#cuda-tests) describes.

## Layout

The backend builds into one shared library, `libtorchlean_libtorch.so`, from these files:

| File | Contents |
| --- | --- |
| `buffer.cpp` | Buffer handles and their ownership counters, dtypes, uploads and downloads, constructors and copies. |
| `controls.cpp` | The device selected for the process and for each thread, the device of the running operation, the runtime settings and the memory statistics. |
| `torchlean.cpp` | The ATen adapters of the elementwise operations and the tensor operators, with their backward calls, and the host optimizer steps (`torchlean_host_axpy`, `torchlean_host_adam_step`), the code of the CUDA steps on host tensors. |
| `matmul.cpp` | The reproducible matrix product over batches, ATen's batched product, and the scaled batched product. |
| `exact.cpp`, `exact.h` | Exact recovery on the device of the entries a guarded operation flags (the scaled batched product, attention's values pullback, `mul_div`, the tangent of `mul_div` and its pullback to the divisor): each flagged entry's exact value rounded once to its format, by kernels of the runtime compiler, selected on the device, so no flag is read on the host; and batch normalization's fallback steps for rows and entries that are not finite, decided on the device the same way. |
| `losses.cpp` | Softmax cross-entropy and distillation over a class axis, with their pullbacks. |
| `conv_pool.cpp` | Grouped and transposed convolutions and the pools, with their backward calls. |
| `tree.cpp` | Tree arenas in device memory, and the launches of the row kernels of folds, expansions and unfolds, level by level. |
| `kernels.cpp` | Generated kernels: their compilation by the runtime compiler of `compiler.h` for the device's architecture, their module caches, and the one launcher of generated kernels, which goes through the GPU runtime of `gpu.h`. Also the runtime's name and release, the device count, identity (`gpu::identify`), compute capability, memory and synchronization that the bridge reports. |
| `compiler.h`, `nvrtc.cpp`, `hiprtc.cpp` | The runtime compiler of generated kernels, NVRTC for CUDA and hipRTC for ROCm, of which CMake builds the one of the bridge's runtime. Either compiles for the device's own architecture with no contraction of a product and a sum, with subnormals kept and with correctly rounded division. |
| `gpu.h` | The GPU runtime under the bridge's own device calls, those of the generated kernels and the replay: the CUDA driver API, or the HIP runtime in a ROCm build (`TORCHLEAN_ROCM`). |
| `replay.cpp` | Recording regions of native calls, and the interface replayable exports call (`TorchLean.CUDA.LibTorch.Replay`). |
| `replay_capture.cpp` | Capturing a recorded region as CUDA or HIP graphs, and the lifetimes of its values' memory. |
| `replay_launch.cpp` | Replaying a region, launching its graphs, checking the first replay, and the Lean controls of a replay. |
| `replay.h` | The replay's interface within the library, and the settings snapshot a region depends on. |
| `replay_log.h` | The log of a replay and the state of a region, shared by the three replay sources, and their calls of the GPU runtime (`gpu.h`) for streams, graphs and events. |
| `stable.h` | The call of an ATen operator by its schema, `aten<"name.overload">(...)`, through torch's dispatcher, and what else the bridge takes from the Stable ABI: scalar operands, addition, padding, views of contiguous tensors at other sizes (`reshape` without the dispatcher), host views, grad mode, and the CUDA device guard and stream. |
| `schemas.h` | The generated table of the operator schemas the bridge calls. |
| `unstable.cpp`, `unstable.h` | The one source compiled against torch's C++ API: the process-wide backend settings, the CUDA caching allocator's statistics and controls, and what a replay's capture needs from the allocator and from tensor identity, which the Stable ABI cannot express. |
| `abi.h` | The C ABI Lean calls: every export's return type, parameters and what a build without LibTorch does instead (an `IO` error, a zero reading, a panic, or a definition of its own). Every source here is compiled against its declarations, and `unavailable.c` is generated from it. |
| `operations.h` | The shared elementwise operation list that generates their LibTorch exports and, through `abi.h`, their entries in the ABI. |
| `torchlean_libtorch.h` | The buffer representation, the Lean object, size, shape and error helpers, the declarations the sources share, the handle functions for native tests, and the audit rules and macros of replayable exports, which the library exports to downstream packages. |
| `binary.h` | The header of the runtime compiler, bundled into the library, for configured binary arithmetic. |
| `CMakeLists.txt` | The CMake project `scripts/libtorch_build.py` configures against the SDK. |

A build without LibTorch links `unavailable.c` instead. It defines every function of `abi.h`, so
every symbol that a Lean `extern` names, reports `RuntimeStatus.notLinked`, reads settings as off
and memory statistics as zero, and fails every buffer operation with a message that says how to
rebuild: `IO` actions return the error, and pure operations, reached only through a buffer, panic.
The Lean tape owns differentiation, and native calls run with torch's grad mode off.
Lean loads the CPU tensor library (Lake target `torchlean_tensor_cpu_shared`) for `#eval`, and the
GPU tests run as compiled executables.

On Linux, interpreted GPU calls can load Lean's bundled exception unwinder alongside the unwinder
of the GCC-built bridge and torch. If a caught C++ exception aborts under `#eval` or `lean --run`,
select the host's `libgcc_s.so.1` with `LD_PRELOAD` for that process only, never globally. The
C++ regression harness links the host unwinder (`gcc_s`) ahead of the Lean runtime.

## Building it

`scripts/lake.sh build` is the default build: the CPU runtime, with no LibTorch SDK or CUDA
toolkit. `-Kcuda=true` builds and links the full LibTorch CUDA backend. We build it with each of
these CUDA toolkit releases and pip torch packages, with the package directory as the SDK, and the
test suite (`TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test`) and `tree_tests` pass with
each build on one NVIDIA A100-SXM4-80GB with driver 580.167.08:

| CUDA toolkit | torch |
| --- | --- |
| 13.5.0, run with torch's CUDA 13.4.1 runtime | 2.15.0+cu134 |
| 13.4.1 | 2.15.0+cu134 |
| 13.0.3 | 2.13.0+cu130 |
| 12.9.1 | 2.13.0+cu129 |
| 12.6.3 | 2.14.1+cu126 |

Other toolkits and pairs are untested. Each toolkit is NVIDIA's pip wheels of that release, with
their `bin`, `include`, `lib` and `nvvm` directories merged into one root, `lib64` a link to `lib`
and unversioned links to its shared libraries. `CUDACXX` names its `nvcc`, and
`TORCHLEAN_LIBTORCH_CMAKE_ARGS` passes its NVRTC library as `-DCUDA_nvrtc_LIBRARY`. The SDK's
CMake package runs `nvcc`, which the CUDA 12 wheels lack: `nvidia-cuda-nvcc-cu12` 12.9.86 and
12.6.85 hold only `ptxas`, NVVM and headers. The 12.6.3 runtime wheel also lacks the static
libraries that `nvcc` links. The 12.9.1 and 12.6.3 builds take these files from NVIDIA's
redistributable archives of the same release, `cuda_nvcc` and for 12.6.3 `cuda_cudart`. The 13.5.0
build compiles with that release's `nvcc`, headers and NVRTC and runs with the CUDA runtime that
torch 2.15.0+cu134 installs, 13.4.49 of CUDA 13.4.1.

Only the CUDA 13.0 build with torch 2.13.0 matches a recorded run of `Backend.Admission.runs`; the
other builds print once that theirs has no checked run. The CUDA suite compares its training
digests with the pinned ones only with torch 2.13.0 on compute capability 8.0
(`recordedDigestsOn`), and prints them uncompared with 2.14.1 and 2.15.0. Torch 2.13, the oldest
release the bridge builds against, has CUDA 12 builds: download.pytorch.org lists 2.13.0 for CUDA
12.6, 12.9, 13.0 and 13.2, 2.14.0 and 2.14.1 for 12.6, 13.0 and 13.2, and 2.15.0 for 13.2 and 13.4,
with no CUDA 12 build (December 2026). With CUDA 12 headers `gpu.h` calls
`cuStreamGetCaptureInfo_v3`, which `cuda.h` declares from CUDA 12.3 on.

On AMD GPUs, `-Krocm=true` builds the same backend against a ROCm build of torch, with the HIP
runtime and hipRTC that the wheel bundles in place of the CUDA driver and NVRTC. We ran 37 of the
checks of `gpu_checks list` with `torch==2.13.0+rocm7.2` on an AMD Instinct MI355X (gfx950,
ROCm 7.2.4), after `scripts/amd/device_check.py` had found kernels compiled by hipRTC with the
bridge's options to match the CPU bit for bit, and 36 of them passed. The one that did not is the
`numerics` check: ROCm's ATen cross-entropy returns zero for a loss that TorchLean's semantics
compute as the least subnormal number. `Backend.Admission.runs` records that run as HIP 7.2 with
torch 2.13.0 and refuses nothing for it: cross-entropy is too basic a loss to refuse over its
subnormal tail, so ATen's kernel runs it on AMD GPUs, and its result there can differ from
TorchLean's semantics in that tail. [`scripts/amd/README.md`](../../scripts/amd/README.md)
shows how we run the checks on an AMD machine, and the
[build instructions](../../scripts/README.md#libtorch-cuda-build) list what a ROCm build needs.

The [LibTorch build instructions](../../scripts/README.md#libtorch-cuda-build) cover SDK
selection, prerequisites, compiler controls, cache directories, and the build and test commands.
The backend also links the toolkit's NVRTC and CUDA driver libraries, or in a ROCm build the
wheel's hipRTC and HIP runtime. Generated custom operations compile their source with them at
runtime, so they need no handwritten kernels.

## Torch versions

The bridge builds against torch 2.13 or later and loads torch 2.13 or a later runtime without a
rebuild, apart from the allocator calls below.
Every source but `unstable.cpp` is compiled with
`TORCH_TARGET_VERSION` set to torch 2.13 and includes from torch only the headers of the LibTorch
Stable ABI. Each ATen operator call names its schema, `aten<"name.overload">(...)`: `stable.h`
checks the arguments against the schema in the generated table `schemas.h` at compile time, and
torch's dispatcher finds the operator by name when the call runs. A scalar operand is a CPU 0-dim
tensor, which ATen's elementwise operators take as they take a `Scalar` overload's wrapped number.
An operator that ATen registers with a device check rejects such a tensor beside a CUDA tensor, so a
scalar operand has its own C++ type, which `aten<Key>` accepts only for the operators of the list
`no_device_check` in `schemas.h`, generated from torch's declarations, and passing one to any other
operator, or at a parameter with an alias annotation, does not compile. A thread makes each scalar
operand once per value and dtype and reuses it for its later calls. Everything else these files
take from torch goes through its C shims.
`unstable.cpp` holds what the Stable ABI cannot express, the process-wide backend settings and the
CUDA caching allocator's statistics and controls. It is compiled against torch's C++ API. The
settings functions bind by name, and the allocator calls go through virtual functions at the slots
of the headers the library is built against. Torch 2.13, 2.14 and 2.15 have the same slots, and the
allocator calls fail with an error unless the loaded runtime is one of these releases. The check
reads only the runtime's release, so it guards the slots only for a library built against one of
these releases. The allocator's snapshot, from which a replay counts the segments of its memory
pool and those of its streams that hold its islands' results or the cuBLAS workspaces torch keeps
for the streams, and those workspaces come back in the layout of the headers, so they are read only
on the headers' release; on another a replay counts the storages of the values its graphs keep in
their place (`Replay.Stats.deviceBytes`).
[LibTorch Stable ABI](../../docs/TRUST_BOUNDARIES.md#libtorch-stable-abi) lists each schema, C shim
and unstable symbol the library uses, and the operators its C shims run, with the minimum version
and a reason.

`scripts/checks/libtorch_abi.py` checks those lists, and `scripts/lake.sh lint` runs it on the
sources, which also checks that `call` in `stable.h` is the only use of the dispatcher. After each
build, `scripts/libtorch_build.py` runs it on the library and the SDK it is built against and
records the result in `libtorch/abi_check.json`: the SDK's generated operator headers declare each
listed schema verbatim, the SDK defines every torch symbol the library imports, and the library
names exactly the table's operators, imports exactly the listed C shims and nothing else from torch
but the unstable remainder, apart from functions of the C++ standard library that `libtorch.so` also
exports, and does not link the CUDA runtime. Only for a ROCm build (`-Krocm=true`) does it run with
`--rocm`, which lets the library import the HIP runtime and hipRTC. A failed check fails the build.
With a pip package's `torchgen` beside the SDK, it also checks `no_device_check` against the
package's declarations.
`libtorch_abi.py --torch DIR` checks the operator headers of another torch package without a build,
`--torch DIR --library SO` also checks that the package defines every torch symbol a built library
imports, and `--write --torch DIR` regenerates `schemas.h` after a source adds an operator.

The library finds torch through its RUNPATH, the SDK's `lib` directory, and torch's libraries find
their own dependencies through their own search paths (see the
[build instructions](../../scripts/README.md#libtorch-cuda-build)). `LD_LIBRARY_PATH` comes before
the RUNPATH, so naming another release's `torch/lib`, and its NVIDIA libraries, there makes the
same library run with that release. The library binds every import when it loads (`-z now`), so a
runtime that lacks a function the library imports fails to load and names the function.
`TorchLean.LibTorch.version` reports the release of the loaded runtime.

We build the library with pip torch 2.13.0+cu130 (CUDA 13.0) and run that one library, without a
rebuild, on an NVIDIA A100-SXM4-80GB with the runtimes of torch 2.13.0+cu130 and 2.15.0+cu132: the
CUDA suite, `tree_tests` and the elementwise C++ harness below pass with each. The harness is built
against each release's SDK and computes its reference with that release's ATen. On the cases of one
`--sweep 1024` run, the 43289 values it compares, the library's and the reference's, have the same
bits with both runtimes, NaN payloads included. `libtorch_abi.py --torch DIR --library SO` also
passes with torch 2.14.0+cu130, whose runtime we have not run with this library. The builds of
[Building it](#building-it) each run with the torch they are built against. Pairings of a library
and a runtime other than these are untested. A later release can still change numerical results,
because the library calls the loaded runtime's kernels, so rerun the CUDA suite and the elementwise
harness with each runtime. Attention is composed in Lean from numerical primitives, with no private
ATen attention selectors or paired attention kernels: `Op.scaledDotProductAttention` runs as the
scaled scores, which read the stored key transposed, and the attention-from-scores kernel.

Three rounding contracts rest on TorchLean's generated kernels rather than on ATen. `Buffer.axpy`
rounds once because its kernel calls `fma`. The ordered sums behind column sums, scan gradients and
row scatters fold each column of a segment in order from its initial value, in one thread. The
deterministic flat sum `Buffer.reduceSum` adds in the tree of `LibTorch.reduceSumTree`, one launch a
pass. `TorchLeanTest/CUDA/Numerics.lean` runs the first two on binary32 and binary64 cases whose
results change when the product rounds first or the fold runs in another order, and
`TorchLeanTest/CUDA/ReduceTree.lean` checks the third against `reduceSumTree`.

An operator's error, like a failure to box its arguments, carries torch's message without its
backtrace: an `IO` operation returns it as an IO error, and a pure buffer operation ends the
process with Lean's internal panic, which prints it. The methods of torch's `torch::stable::Tensor`
print their own failures to standard error, but they fail only on torch's internal errors.

The optional discovery controls are the architecture list and the toolkit root:

```bash
TORCH_CUDA_ARCH_LIST=8.0 scripts/lake.sh -Kcuda=true -Kcuda_home=/usr/local/cuda build
```

TorchLean sets no architecture override. `TORCH_CUDA_ARCH_LIST` controls the SDK's configure
probes and does not rebuild the SDK's packaged GPU kernels. Pass the same SDK and toolkit settings
to every later `build`, `exe` and `env` command.

The build helper `scripts/libtorch_build.py` runs on every Lake build, cache hits included. It
fingerprints the SDK's CMake and version files, its headers and libraries (by file metadata), the
compiler, the build environment, the backend sources and the dependencies CMake discovered. It
writes the manifest to `libtorch/build.json`, the SDK settings to `libtorch/cmake/sdk.txt` and the
ABI check's record to `libtorch/abi_check.json` under the selected build directory. Lake links
`libtorch/libtorchlean_libtorch.so` by its resolved absolute path, so keep that file for execution.
A rebuild links the library in `libtorch/cmake/output` and then puts it in place by a rename.
The build environment includes `PATH` and `LD_LIBRARY_PATH`, so a Lake command that changes them,
to select another toolkit or torch runtime, rebuilds the library. To run the built library with
another runtime, run the built executables directly with `LD_LIBRARY_PATH` set.

## Generated custom operations

`TorchLean.CUDA.Kernel.Launch` generates the CUDA source of a typed kernel expression once, as a
launch plan, and hands it to this bridge with its operands as host bytes
(`torchlean_kernel_run_bytes`) or as resident buffers of the plan's format
(`torchlean_kernel_run_resident`). NVRTC compiles machine code for the current device's compute
capability, so the driver never translates PTX. It disables multiply-add contraction and
flush-to-zero and rounds division and square root correctly (`--prec-div`, `--prec-sqrt`), and in a
ROCm build hipRTC takes the matching options (`hiprtc.cpp`). The compilation inherits no fast-math
setting from the caller. These options apply only to
generated kernels, not to LibTorch's own operations.

The process keeps up to 1024 loaded modules, keyed by source and CUDA context, and up to 256
compiled programs, keyed by architecture and source, so a source compiled for an architecture
loads on every device of it without compiling again while its machine code stays cached. Each
also keeps at most 256 MiB of its sources and machine code, or its newest entry alone, and evicts
the least recently used first; a source may have up to 16 MiB. Each thread keeps up to 256 of the
kernels it has found in a front of its own, which it reads without a lock; the caches' lock is held
only to look entries up and insert them, never while the runtime compiler runs or a module loads,
and two threads that need the same machine code compile it once. A device's primary context, its
grid dimension and the error record of launches that skip the readback are made by the first
launch on it and read without a lock after that, and a kernel's block limit is read when its module
loads, so launches on different devices and threads do not wait for each other in the bridge. A
call site whose source depends on a few values only (the dtype, a fold) builds and hashes each
source once (`torchlean::kernel_text_of`). A source that Lean generated reaches the bridge as a Lean
string (`torchlean_kernel_run_resident`, `torchlean_kernel_run_bytes`, the tree kernels): each
thread finds a string by its address in a table of its own, which holds a reference to it so that
the address names the text; the string's first launch on the thread hashes it, its second copies it
for the module cache, and the later ones read none of its characters. So a source its caller keeps,
such as a `Kernel.Launch` built once, is launched in constant time whatever its length, and a string
built again for every launch is hashed at each and never copied. The table keeps up to 256 strings
and 64 MiB of copies, and the strings launched once for at most 512 KiB of their text, dropping
those first. An evicted module stays loaded while a call or a thread's front holds it, and
unloading waits for the module's context first.
Unloading fails a stream capture under way on the calling thread, whatever the module's device, and
the wait fails one on the module's device, whatever its thread. So a module evicted while a replay
captures on the evicting thread or on the module's device (a capture of more kernels than the cache
keeps evicts some, and so can another thread meanwhile) stays loaded, and the end of a capture
unloads the modules kept for which neither the ending thread nor their device has a capture under
way (`torchlean::note_capture`).
Each operation launches on LibTorch's current stream with read-only inputs and a fresh output.
Before returning, the bridge reads the device's bounds record, and an out-of-bounds read becomes an
IO error instead of a partial output. The reproducible matrix product is the exception: its kernel
reads directly, with reads proved to stay inside its inputs (`TorchLean.Kernel.Matmul.fits` and its
tiled and staged companions), so the bridge skips the error-record readback and records the inputs
on the stream instead. Lean generates that kernel when the bridge meets a call shape and variant it
has not kept, and the bridge keeps up to 1024 of them and 256 MiB of their texts, or the newest
kernel alone when its text has more, and each thread up to 256 that it found; an eviction or
concurrent misses can generate a kernel again, with the same result. A kernel's text is hashed once, when Lean generates it, and the module cache
keeps that text rather than a copy, so the launch of a kept kernel that the module cache holds for
the device's context copies and hashes none of it. That launch compares none of its characters
either, unless the cache's entry holds another string of the same text (another owner's kernel of
that text, launched since), which the launched text then replaces; a launch that the module cache
misses (the text's first launch on the context, or one after the cache has evicted its entry, also
while a `rows_kernel` or a replay keeps the evicted module loaded) copies and hashes the text with
the device's architecture, to find its machine code or compile it (`torchlean::KernelText`). The
cache is `torchlean::matmul_source`, declared in `torchlean_libtorch.h` and exported by the library
with `torchlean::run_kernel`, so another native library that launches a generated product kernel
uses the same cache, under an owner of its own (the bridge's products are under `torchlean`), and
its keys never meet the bridge's.
Compilation errors include the compiler's log. An operation with an
empty output is compiled but not launched, except the reproducible product, which returns an empty
output without compiling its kernel.

Custom tensor computations move complete scalar words through ATen as bytes and keep those words for
saved values and gradients on the same tape. Native binary32 and binary64 keep the hardware
arithmetic, and configured binary formats share the device implementation in [`binary.h`](binary.h).
It uses a native IEEE operation where the complete format and the GPU architecture allow it, and
integer-limb arithmetic for custom formats and for half and bfloat16 division. NaN handling follows
the configured payload rules. The bridge supplies the header to the runtime compiler in memory, so
execution needs no source files. The [Lean emitter](../../TorchLean/CUDA/Kernel/Emit/Binary.lean)
selects the format and emits exact literals, which keeps wide encodings, signed zeros and NaN
metadata without narrowing wide values through native floats. Device arithmetic is tested against
FloatLib, not proved by Lean, and adds no dtypes to the model runner.

The [ordinary-Lean frontend](../../TorchLean/NN/Kernel/Function.lean) recognizes a supported scalar
subset, and the [graph runner](../../TorchLean/NN/LibTorch/Graph.lean) combines custom bodies with
supported graph IR operations. The
[custom tensor example](../../home_page/examples/custom-computations/index.md) shows the public API
and its limits. Arbitrary Lean functions do not compile to CUDA. The runtime compiler, the driver,
memory and execution lie outside Lean's proofs.

## Execution and memory

LibTorch supplies PyTorch's C++ libraries, and ATen is the tensor operation layer this backend
calls. A CUDA buffer reaches C++ as a Lean external object that owns a `torch::stable::Tensor`, a
handle to a torch tensor. The bridge unwraps the tensor, calls ATen operators through torch's
dispatcher and returns the result as another owned buffer through the Lean C ABI. The backend
needs no Python interpreter, although an installed CUDA-enabled PyTorch package can supply the SDK
for building and running.

Configure the process-wide SDK settings before any concurrent runtime work, as
`TorchLean.CUDA.LibTorch.Controls` requires. Devices are not such a setting. A buffer stays on the
device it was made on. Every export runs on the device of the buffers it reads
(`torchlean::Operation`): the first buffer read makes its device current for the rest of the
export, so the tensors the export makes and the kernels it launches are there, and a buffer on
another device fails the export. An export that reads no buffer, such as an upload, runs on the
selected device: the one selected for the calling thread (`LibTorch.withDevice`), else the
process's (`LibTorch.setDevice`). Threads on different devices may run exports at once, and the
bridge's own state that they share takes no lock that one thread holds while another's call waits
for work it does not need: the generated kernels' caches (above), the device constant cache of
`Buffer.ofConstantIO` and `Buffer.ofMask`, whose table of up to 512 entries and 256 MiB each thread
reads through a front of its own without a lock, the table's lock taken only to look an entry up
and to insert one, never while an array is hashed or compared or a tensor uploaded (two threads
that miss the same values at once may each insert an entry of them), the profiler's per-device mark
pools and per-thread call records (below), and a replay region's handles, which the region's own
lock guards (the lock of all regions is taken when one opens or closes and when a handle is
released on another thread than its region's). PyTorch's CUDA build loads its linear-algebra
kernels (`geqrf` and `linalg_householder_product`, which `householder_q` calls) on the process's
first call of one of them, and two threads making that call at once fail; so the first
`householder_q` call of a process factors a `1 × 1` matrix while every other caller waits
(`load_linear_algebra` in `torchlean.cpp`), and a program needs no factorization of its own before
its threads start. A replay
region may compute on several devices: each call is logged with the device selected when it is
made, which its replay must have selected too, the graphs of each device are captured on a stream
of their own and run on that device's current stream, and a copy between devices
(`Buffer.toDevice`) is an island, which the replay runs as usual between the graphs of the two
devices. A region begun with another device selected than when it recorded runs as usual and keeps
its replay. Releasing a buffer needs exclusive use of it. The atomic counters stay correct with
concurrent independent owners, but mutating one owner from several threads is unsafe.

`Buffer.toDevice` copies a buffer to another device on a stream of the target that the bridge
keeps for the two devices (`copy_between_devices` in `kernels.cpp`). The copy waits for an event
recorded after the work queued on the source's device, and the work queued after it on either
device waits for the copy. So the source's device never waits for work queued on the target, as
it would under ATen's copy between devices, which makes the source's stream wait for everything
queued on the target first. The allocator keeps the source's memory until the copy has read it,
and the copy's until the work queued on the target before its release has run.

For a linear layer, the CUDA entry of `Op.linear` in `LibTorch.OpKernel.ofOp` sends the matrix
product and the bias addition to the buffer API, the product reading the weight in place (transposed
for the rows of a leading shape, with no copy of `Wᵀ`), and `LibTorch.Tape.apply` records the
result, its parents and its backward rule on the runtime tape. During backward, Lean traverses the
tape and calls the matching gradient operations. Each native call runs through `invoke` or `io` with
torch's grad mode off, so LibTorch records no autograd graph of its own. Metadata queries (size,
dtype, device, format), the thread's device selection, settings reads and release run no torch
operation and skip that prologue (`state`, `state_io`), so the count of native calls counts only the
exports that run torch. Some operations call ATen's backward kernels, such as
`aten::convolution_backward`. Attention's forward and local VJP are composed in
`TorchLean/NN/LibTorch/Attention.lean`. `Buffer.attention` takes
Q, K and V, an optional mask, the dimensions and the scale, and returns
`Except String (Buffer × Buffer)` for the output and the probabilities. `Buffer.attentionBackward`
takes Q, K and V, those probabilities, the output cotangent, the dimensions and the scale. The tape
keeps and releases these saved buffers like any others, with no native attention context or fused
attention selection. The full score and probability matrices take memory quadratic in the sequence
length.

Spectral layers compose FFT, frequency mixing, and inverse FFT in Lean from the backend's
numerical primitives. Model composition and saved-buffer ownership stay with TorchLean.

The grouped convolution `Buffer.conv` and its backward `Buffer.convBackward` fold the axes before
the channel axis into a batch and call ATen with PyTorch's packed grouped kernel. They support
dilation and separate zero padding before and after each axis: ATen pads a nonempty input with
symmetric padding itself, and any other padding is materialized first. Both check the geometry
and the buffer lengths before calling ATen. On invalid metadata the forward returns an IO error
and the backward aborts, as every pure primitive does. Neither records gradients. The backward
computes only the kernel, bias and input gradients its mask asks for (ATen's output mask), and the
CUDA tape asks for those of the parents that require a gradient, so a layer on the input runs no
data-gradient convolution; the other backward calls that return several gradients (extrema,
cross-entropy, layer normalization, transposed convolution, the selective scan) take the same mask.
The CUDA tape and the graph runner `IR.Graph.runBuffers` call them through `Op.conv`'s entry in
`LibTorch.OpKernel.ofOp`.

With `Session.Config.reproducibleConv` that entry computes the convolution as matrix products
instead (`TorchLean.LibTorch.ConvWindows`). `Buffer.convWindows` copies the windows of the input,
one row per output position, with `unfold` on the padded input, and `Buffer.convWindowsBackward`
adds the windows' cotangents back to the input, the kernel offsets one after another on strided
views; neither does any other arithmetic. The value and the kernel's and windows' cotangents are
the reproducible product (`Buffer.bmm true`) on the windows and the kernel, and the setting needs
`Session.Config.reproducibleMatmul`.

Resident buffers hold binary32 for `Float32`, binary64 for `Float`, and ATen `float16` and
`bfloat16` for TorchLean's `Half` and `BFloat16` through the forward pass, local VJPs, gradient
accumulation and optimizer updates. Allocation and transfer take a dtype, binary32 when a call
names none, and operation outputs inherit it. The resident graph runner (`IR.Graph.runBuffers`) and
its custom programs run at their payload's scalar. Host coefficients are rounded once to the buffer
dtype, and binary64 uploads to the 16-bit dtypes round once too, through a round-to-odd binary32
step, where ATen alone would round twice. The fused multiply-add of `Buffer.axpy`, which the Adam
step also uses, rounds once in binary32 and binary64; for binary16 and bfloat16 ATen rounds the
fused result to binary32 and then to the dtype, which can differ from one rounding in the last
place. The reproducible matrix product and the Householder QR used by SOAP reject the 16-bit
dtypes. With mixed precision (`Config.computeDType?`) the tape computes in a narrower dtype than
the parameters: `Buffer.cast` rounds each parameter leaf once to it, uploads use it, and the
gradients and loss of each sample convert back to the master dtype, exactly, before they are added.
Checkpoints keep binary64 parameters and moments at full width. Model sessions in other scalar
formats use the CPU tape, without narrowing. Configured-binary custom arithmetic can record on the
GPU tape, but native model operators and optimizer checkpoints do not take configured dtypes.

Native batch training averages the unscaled sample losses and gradients with running means. For
finite operands the update computes `mean + w * (sample - mean)` when the signs agree and
`(1 - w) * mean + w * sample` when they differ, so neither form overflows. It clamps the result
between the two operands to contain rounding overshoot. It does not sum preweighted
samples, which can overflow near the dtype's range limit. A NaN or an infinite operand propagates
through the weighted form.

Memory policy of the eager CUDA tape:

- Trainable parameters stay on the device as cached mirrors across eager CUDA steps.
- Optimizer steps can update those mirrors on the device.
- Forward scratch buffers kept only for the backward pass are listed on their tape nodes and
  released after the step.
- Gradient accumulation releases the dense-gradient buffers it overwrites.
- After each CUDA tape is retired, in training and in evaluation, `Buffer.collectGarbage` returns
  unused host allocator pages to the system, and LibTorch keeps its device cache for reuse.

Releasing buffers at these points means they seldom wait for Lean's external object finalizers.
`LibTorch.resetPeakMemoryStats` restarts the allocator's peak counters on every device, so that
the peaks of `LibTorch.MemoryStats` measure one phase of a program.
Execution is eager. With `Config.replay`, off by default, a training step after the first of its
batch size replays its native calls as CUDA graphs (`replay.cpp`, `replay_capture.cpp`,
`replay_launch.cpp`, `TorchLean.CUDA.LibTorch.Replay`); other calls run eagerly. A replay's
`Replay.Stats` count the device and pinned host memory it holds, and `Config.replayBytes?` bounds
the device memory of the replays a trainer keeps.

## Sanitizers and profilers

The [GPU regression instructions](../../scripts/README.md#gpu-regression-tools) cover the Compute
Sanitizer tools, SDK selection and the suite's subprocess instrumentation. The sanitizer runs
exercise the native boundary and the SDK on the paths the tests take, and a clean run is evidence
for those paths only.

For performance work, pair the correctness suite with NVIDIA Nsight Systems for end-to-end traces
and Nsight Compute for per-kernel profiles. They are profilers with no pass or fail result, so the
test suite does not run them. Run them on the executable under study:

```bash
scripts/lake.sh -R -K cuda=true build nn_tests_suite
scripts/lake.sh -R -K cuda=true env nsys profile -t cuda,nvtx,osrt \
  -o /tmp/torchlean-cuda .lake/build/bin/nn_tests_suite
scripts/lake.sh -R -K cuda=true env ncu --section SpeedOfLight \
  --section LaunchStats .lake/build/bin/nn_tests_suite
```

Nsight Compute can be slow on the full suite. Use a focused executable for kernel-level work.

TorchLean's own profiler (`TorchLean.Profiler`) works one level up. It records TorchLean's steps,
phases, operators and backward nodes, times them on the device with timed events on torch's
stream (`torchlean_profiler_mark` and `resolve` in `controls.cpp`), and counts the bridge's
compiles, launches, exports and copies. Each device's marks come from a pool of its own, found
without a lock, and each thread keeps the native calls it records under its own lock until the
profiler takes them, ordered by the time they ended, so threads on different devices do not wait
for each other while they are timed. It does not see the kernels inside one ATen call, which
is what the two Nsight tools are for. The
[Profiling chapter](../../home_page/blueprint/TorchLeanBlueprint/Guide/Profiling.lean) of the
guide describes both.

## CUDA tests

The CUDA regression suite is in `TorchLeanTest/CUDA`. Most of its tests compare the Lean CPU
eager tape with the CUDA eager tape on small examples; the others compare with host
specifications or the same calls run eagerly. The default CPU build runs the host checks in
`KernelGradient.lean`. On NVIDIA, `TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test` runs
the suite, and `scripts/lake.sh -Kcuda=true exe tree_tests` the tree kernel tests. On AMD, a
`-Krocm=true` build runs a subset of them through `gpu_checks` (`TorchLeanTest/GPU/Main.lean`), one
check per process: the parts of `CUDA.Suite.run`, the derivative kernels, the mixtures of experts,
the scheduler, the bound on a session's kept selections, the tree kernels and the GPT-2-small block
against its rounding bound. The CUDA trainings of the models and the CUDA steps of the example
families run only in `nn_tests_suite`.
[`scripts/amd/README.md`](../../scripts/amd/README.md) shows how we run the checks on an AMD node.

Coverage by test module:

| Test module | Main coverage |
| --- | --- |
| `TorchLeanTest/CUDA/Numerics.lean` | Fused `Buffer.axpy`, ordered sums, and cross-entropy retaining a representable combined tail when individual exponentials underflow, in binary32 and binary64; row maxima, extrema along an axis and ordered column sums, with their launch counts, in the four native dtypes. |
| `TorchLeanTest/CUDA/Softmax.lean` | `softmax` and `log_softmax`, forward and backward. |
| `TorchLeanTest/CUDA/Elementwise.lean` | Scalar elementwise ops, activations, safe logs, products, `sum`, `dropout` against its binary32 specification, and the Huber terms and slopes (`huberTerms`, `huberSlope`) against the CPU rules. |
| `TorchLeanTest/CUDA/Attention.lean` | Attention values and gradients against the CPU reference, including batches; over two heads, one replayed on the host and one not, each head's results are those of the head alone. |
| `TorchLeanTest/CUDA/SelectiveScan.lean` | Diagonal selective-scan buffer primitives used by the Mamba/SSM runtime path. |
| `TorchLeanTest/CUDA/Graph.lean` | Graph evaluation through the CUDA entries: slices, products, pooling, layer and batch normalization, grouped dilated convolution with its tape pullbacks, and `detach`. |
| `TorchLeanTest/CUDA/FFT.lean` | Packed real FFT, inverse FFT, spectral convolution, and finite-difference gradient checks. |
| `TorchLeanTest/CUDA/Stress.lean` | RNG determinism, explicit release, duplicate-parent gradient accumulation, large buffers, reductions, the division by a count (`divCount`), the mean squared error and its slope (`mseMean`, `mseSlope`), and rectangular matmul. |
| `TorchLeanTest/CUDA/Trainer.lean` | Training state, frozen parameters, optimizer history, finite batch means at FP32/FP64 range limits, failure without state mutation, and DQN Huber loss on the CUDA eager tape. |
| `TorchLeanTest/CUDA/Indexing.lean` | `gather`, `indexAt`, `embedding`, `flip` and `scatter (.reduce .sum)` against the CPU tape in `Float32`, values and gradients bit for bit, with deterministic reductions. |
| `TorchLeanTest/CUDA/ReduceTree.lean` | The deterministic flat sum `Buffer.reduceSum` against its tree specification `LibTorch.reduceSumTree`, bit for bit (a NaN result as a NaN), on fixtures: empty and one-element inputs, cancellation, block boundaries, signed zeros, overflow, subnormals and NaN; an input longer than a pass's 65535 blocks against the schedule in binary32, and one launch a pass. |
| `TorchLeanTest/CUDA/ParameterAliases.lean` | Parameter snapshots in recordings, tied AdamW parameters, rejection of a retied layout, and the AdamW checkpoint round trip. |
| `TorchLeanTest/CUDA/MoE.lean` | `nn.moe` gating and mixing on ties, signed zeros and NaNs, values and both gradients against the CPU tape. |
| `TorchLeanTest/CUDA/Scheduler.lean` | Learning-rate schedules through `optim.Optimizer.setLr` for SGD and Adam. |
| `TorchLeanTest/CUDA/SessionRefIdentity.lean` | Backward entry points refuse foreign, unowned and stale output references on a CUDA session. |
| `TorchLeanTest/CUDA/KernelGradient.lean` | The tangent and gradient kernels of four custom operations in binary32 and binary64, against their analytic derivatives on the CPU and against the CPU bits on the GPU. |
| `TorchLeanTest/CUDA/DeviceInfo.lean` | The identity of every visible device (`deviceInfo`): a plausible record whose capability is `getDeviceCapability`'s and, on CUDA, whose total memory is `MemoryStats.read`'s, two reads that agree, `currentDeviceInfo` and the rejection of the index at the device count; in every build the formatting of a fixed record, and with no visible device the rejection of every query. |
| `TorchLeanTest/CUDA/Selections.lean` | A session's kept selections on the CPU and on CUDA: `rand` selected and sampled through `applyRandom` at more fresh keys than `Session.Selection.capacity`, each after a tape reset, every capsule of its operator's wire record and the session's device and never more selections kept than the capacity. |
| `TorchLeanTest/CUDA/Batch.lean` | Batched linear, convolution, transpose convolution and pooling layers, each one fused tape node on CUDA, trained against the per-sample CPU reference to binary32 round-off; global average pooling and the ViT class token against their per-sample definitions. |
| `TorchLeanTest/CUDA/Initialization.lean` | The same initial parameter bits on CPU and CUDA through every seeded scheme, API and native format; binary32 uploads of binary64 entries word for word; saving an objective before its first step. |
| `TorchLeanTest/CUDA/Matmul.lean` | The generated reproducible matrix product, scalar, tiled and staged, word for word against its host specification, and training with it against pinned bits. |
| `TorchLeanTest/CUDA/ConvWindows.lean` | Convolutions as matrix products of their windows (`reproducibleConv`): the windows, the value and the kernel and input cotangents word for word against the host specification, cuDNN's results within rounding, the tape checks and a trained model. |
| `TorchLeanTest/CUDA/StepState.lean` | A layer whose forward reads the buffer its last training forward wrote, on CUDA with replays off and on, against the host; the parameters, buffers, optimizer state and counters of a step that fails after its update, against a run without the failure; the state Muon and SOAP leave when a step fails at its second parameter; the kernel Muon's state selects; a trainer's matrix-product kernel while another trainer runs. |
| `TorchLeanTest/CUDA/Steps.lean` | Training steps in binary64, binary16 and bfloat16 and with mixed precision; Muon's and SOAP's device kernels against their host specifications; dropout streams and BatchNorm statistics against the host; run checkpoints of every optimizer, on CUDA, with mixed precision and on the CPU, against a run that never stopped, and the bytes of checkpoint blocks; the optimizer-state readback. |
| `TorchLeanTest/CUDA/Replay.lean` | Regions replayed as CUDA graphs against the same calls run one by one, and training with replays against training without them, also with dropout, over more batch sizes than a trainer keeps replays for, and of convolutional networks. |
| `TorchLeanTest/CUDA/Devices.lean` | With two devices visible: the device selected for a thread and for the process while buffers are alive, copies between devices byte for byte in four dtypes, the order of a copy between devices with the work of both, operations, the generated product, a two-stage pipeline and training on the second device against the first, two threads on two devices at once, a reverse sweep and SOAP on a parameter of the second device, and the refusal of an operation on buffers of two devices. On every visible device: the allocator's peak after a reset. |
| `TorchLeanTest/CUDA/DeviceOptimizers.lean` | With two devices visible: three steps of every `optim.Algorithm` with the parameters in each placement over two devices, every parameter and state tensor on its parameter's device and bit for bit the steps with all parameters on the first device |
| `TorchLeanTest/CUDA/LinalgLoad.lean` | With two devices visible: SOAP's steps on four threads at once, two on each device, starting with the first QR factorization of the process when `gpu_checks LinalgLoad.run` runs it alone, against the same steps on the first device alone, bit for bit. |
| `TorchLeanTest/CUDA/BatchStep.lean` | Batch steps written from the public parts of the trainer's step, one sample by sample and one with half its samples on a second session kept in the step's state, against the trainer's own step, bit for bit; a step's settings in run checkpoints, a step that refuses checkpoints, the one reset of a step's state when the trainer opens, and a step whose reset fails. |
| `TorchLeanTest/CUDA/BufferRead.lean` | A buffer update reads a parameter's master value under bfloat16 mixed precision, whether or not the parameters are read back between steps, and an update handed to a sink reads no parameter while its forward is recorded. |
| `TorchLeanTest/CUDA/HostOptimizer.lean` | The host steps `Buffer.axpyHost` and `Buffer.adamStepHost` against `Buffer.axpy` and `Buffer.adamStep` on a device, word for word apart from NaN encodings, in binary32, binary64, bfloat16 and binary16, with the Adam step's range repairs and the errors of malformed operands. |
| `TorchLeanTest/CUDA/BufferSink.lean` | BatchNorm's buffer updates handed to a sink and run after the last sample of a step, against updates run during the forward, bit for bit. |
| `TorchLeanTest/CUDA/Operators.lean` | A session whose owner records one operator itself, by a node of its own and by another operator, against the built-in operator: values and gradients bit for bit. |
| `TorchLeanTest/CUDA/Generated.lean` | The generated entries of `LibTorch.OpKernel.generated` with LibTorch's capsule refused, against the CPU tape in binary64 and binary32 on signed zeros, subnormals, infinities and a NaN: values and gradients bit for bit (ELU, with the vendor exponential, within a relative tolerance); the refusal messages; `Backend.Admission`'s runs; and the pointwise operators without a CUDA entry. |
| `TorchLeanTest/CUDA/Providers.lean` | Parameters that read their value from a provider; a batch step that keeps every matrix parameter as two row blocks and updates the blocks with the trainer's Adam on a session of its own, against the trainer's own step, bit for bit. |
| `TorchLeanTest/CUDA/Sweep.lean` | A visitor of the reverse sweep: every node once, in decreasing order, before its pullback; the gradient bits of a sweep without one; a failing visitor stops the sweep. |
| `TorchLeanTest/CUDA/LinearRegression.lean`, `LogisticRegression.lean`, `SVM.lean`, `PCA.lean`, `GMM.lean` | The classical models of `TorchLeanTest/Models` recorded on a CUDA session in binary64: objectives and gradients against a CPU session within `1e-12`, and, for all but the Gaussian mixtures, the models' trainings with the CUDA gradients against the CPU runs. |
| `TorchLeanTest/CUDA/Classifier.lean` | The classifier of `TorchLeanTest/Models/Classifier.lean` trained on CUDA in binary64: 100 SGD steps against the CPU run's losses within `1e-12` and its trained state within `1e-10`. |
| `TorchLeanTest/CUDA/Suite.lean` | The unified entrypoint the repository suite imports. |

Elementwise arithmetic, activations and whole-buffer reductions share the operation list in
`operations.h`, which generates both the LibTorch exports and their entries in `abi.h`. The shared
call adapter converts the arguments, checks buffer lengths and dtypes, rounds scalar arguments to
the buffer dtype, turns off native autograd and boxes the result. Each operator's schema is checked
at compile time, with no operator-ID switch, and torch's dispatcher finds the operator by name when
the call runs. Operations with shape metadata or saved backward state keep adapters of their own.

To add a symbol that Lean calls outside that list, add its entry to `abi.h` with the fallback of
its kind (the definitions of this backend are then compiled against it), add a row to the table
above, and test it against the Lean CPU tape at least once. If the symbol takes
part in autograd, test the forward value and the VJP or gradient buffers. If it uses atomics, decide
whether deterministic mode needs a test of its own. It must not write into a buffer it is given:
a copy of a buffer that spans its storage, and a broadcast of it to as many entries that keeps its
axes in order, share that storage (`share` in `buffer.cpp`), so such a write would change them too.

The separate [elementwise C++ harness](tests/elementwise/README.md) links the production backend
and reads Lean binary32 cases. Its wrapper is
`scripts/checks/cuda.sh parity --libtorch-home PATH --backend-library PATH --lean-prefix PATH`.
It checks finite results and signed zeros bit for bit, reports differing NaN encodings, and
includes staged Adam and no-autograd regressions. The harness computes its oracle with ATen's C++
API, so it is rebuilt against each torch release it runs with, and links the backend library as
built. A different torch runtime needs its own harness and suite results.

The [downstream replay check](tests/downstream/README.md) builds a library of native exports as a
downstream package does, from `torchlean_libtorch.h` alone and marked replayable with its macros,
links it against the production backend, and replays regions of its calls bit for bit against the
same calls run one by one.

Convolution values and their kernel, bias and input pullbacks are compared exactly with
hand-computed sums and with the CPU rule of `Op.conv`, and `gather`, `indexAt`, `embedding`, `flip`
and `scatter (.reduce .sum)` bit for bit with the CPU tape. Pooling values and batch normalization
with running statistics are compared with hand-computed values that are exact in binary32. Pooling
gradients and transposed convolution are checked only through the batched model of
`TorchLeanTest/CUDA/Batch.lean`, trained against the CPU reference to binary32 round-off. Layer
normalization is compared only with the CUDA entry on the matrix of its axes.
Batch normalization with batch statistics, which the CUDA entry composes from row reductions, is
checked only through the running statistics that training steps leave behind, against the host
within `1e-5` in `TorchLeanTest/CUDA/Trainer.lean` and `TorchLeanTest/CUDA/Steps.lean`.

## Numerics and SDK changes

- A torch upgrade can change numerical behavior, with or without a rebuild, because the library
  calls the loaded runtime's kernels. ABI compatibility says nothing about agreement with
  TorchLean's floating-point contracts, so keep the build manifest and the loaded runtime's
  release with the test results. For example, the CUDA `relu` and `clamp_min(x, 0)` of torch 2.15,
  which the bridge does not call, return `-0` at `-0`, where those of torch 2.13 return `+0`.
- The deterministic controls request the SDK's supported deterministic algorithms. Repeatable
  results on the tested SDK and device do not imply bitwise agreement across releases, devices or
  algorithms.
- The sigmoid and SiLU values and pullbacks and the tanh and GELU pullbacks call the device `exp`,
  and the tanh and GELU values the device `tanh`. The CUDA Math API documents `expf` within 2 ulps
  and `exp` within 1 ulp, so these words can differ from those of the Lean rules, which call the
  host functions. The bitwise sigmoid and tanh pullback rows of `checkPointwiseVJPBits`
  (`TorchLeanTest/CUDA/Elementwise.lean`) sit at `x = ±0`, where the device `exp` returns
  `1` exactly, and for sigmoid in binary32 at `x = -200`, where the weighted slope rounds to zero.
- `Op.maximum` and `Op.minimum` are the IEEE 754-2019 maximum and minimum (`ieee_maximum` and
  `ieee_minimum` in `torchlean.cpp`): `aten::maximum` and `aten::minimum` propagate a NaN, and at a
  pair of zeros a sum picks the larger or the smaller one. `clamp` is `minimum (maximum x lo) hi`
  with them, so the CUDA entries of `Op.maximum`, `Op.minimum` and `Op.clamp` compute the CPU tape's
  values. The CUDA tests compare the `maximum` and `minimum` pullbacks with the CPU rules bit for
  bit at ties, infinities, signed zeros and NaN operands, and the forward values on the finite
  nonzero inputs of a composite test.
- `Buffer.fmax` and `Buffer.fmin` are `Context.fmax` and `Context.fmin` at `Float32` and `Float`,
  the IEEE 754-2019 maximumNumber and minimumNumber except where both operands are NaNs: the other
  operand where one is a NaN, the first unchanged where both are, a signaling NaN included (IEEE 754
  gives a quiet NaN there), and `ieee_maximum` or `ieee_minimum` otherwise. They do not call
  `aten::fmax` and `aten::fmin`, which on CPU tensors return the first of a pair of zeros
  (torch 2.13.0). `checkNumberExtrema` compares the words of both with the CPU functions bit for
  bit, NaN payloads included, at every pair of a quiet NaN, a signaling NaN, a negative quiet NaN
  with a payload, the infinities, `-1`, the signed zeros, the smallest subnormal, `1` and the
  largest finite value, in binary32 and binary64. The CUDA tape has no entry for `Op.fmax` and
  `Op.fmin`.
- `Buffer.pow` is `aten::pow` of two tensors, the dtype's C `pow`, and `Buffer.lt`, `le`, `gt` and
  `ge` are `aten::lt`, `le`, `gt` and `ge` cast to the operands' dtype, `1` where the comparison
  holds and `0` elsewhere, at a NaN too. `checkPowerComparisons` compares them with `^` and the
  `Context` comparisons at every pair of a NaN, the infinities, `±3`, `±2`, `±1`, `±0.5` and the
  signed zeros, in binary32 and binary64; the device `pow` is not correctly rounded, so powers
  other than zeros, infinities and `±1` may differ by a relative `1e-6` and `1e-14`.
- Matrix products are ATen's `bmm` unless `Config.reproducibleMatmul` selects the generated
  product. On the tested NVIDIA runtime `bmm` keeps the sign of an entry that is a single product.
  The pullbacks of `Op.matmul` and `Op.scaledMatmul` sum each cotangent as the pullback of a
  broadcast does, which gives such a `-0` the CPU tape's `+0`, but those of `Op.linear` do not, so
  its weight cotangent at one row holds a `-0` where the CPU tape's holds `+0`;
  `TorchLeanTest/CUDA/Graph.lean` compares these products with the CPU tape by value.
  The generated product is checked word for word against its host specification, signed zeros
  included (`TorchLeanTest/CUDA/Matmul.lean`). The per-sample trainer's running mean
  (`mean_update` in `torchlean.cpp`) computes `mean + (sample - mean) * weight` where the sign bits
  of the mean and the sample agree and the weighted terms where they differ, so such a `-0` can
  change the last bit of a mean.
- Attention uses matrix products composed in Lean and the softmax VJP over probabilities the tape
  owns. The attention tests in the compiled Lean CUDA suite compare values and gradients with the
  CPU reference and exercise saved-buffer ownership.
- Run the GPU suite after any change to native exports, ownership or numerics.

## Documentation

[`TorchLean/CUDA/LibTorch/README.md`](../../TorchLean/CUDA/LibTorch/README.md) describes the Lean
side of the bridge, [`scripts/README.md`](../../scripts/README.md#libtorch-cuda-build) the build
and its settings, [`scripts/amd/README.md`](../../scripts/amd/README.md) the checks on an AMD node,
and [`docs/TRUST_BOUNDARIES.md`](../../docs/TRUST_BOUNDARIES.md#libtorch-stable-abi) each function
the library takes from torch.

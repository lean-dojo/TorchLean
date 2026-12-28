/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

The opaque CUDA buffer type and the map of the native sources behind TorchLean's FFI.
-/

module

public import TorchLean.CUDA.LibTorch.DType

/-!
# Trusted CUDA Runtime Boundary

The opaque CUDA buffer type of the native runtime. Buffers are created only by the FFI allocation
and copy functions. The nonemptiness witness below exists so that Lean accepts extern functions
returning `Buffer`. It is not a default CUDA allocation, and no code should use it as one.

DocGen documents only Lean modules, so the map from native translation units to the Lean modules
that call them lives here, in the module that forms the trust boundary.

## Trust boundary

The CUDA backend crosses a C++/LibTorch FFI boundary, and Lean does not prove the compiled native
implementation correct. The trusted pieces include LibTorch and ATen, the dispatcher and C shims of
the LibTorch Stable ABI through which the bridge calls them, their GPU libraries, the runtime
compiler (NVRTC, or hipRTC in a ROCm build) and the CUDA or ROCm driver, compiler and runtime, GPU
hardware, and Lean's external-object ABI and finalizers. "LibTorch Stable ABI" in
`docs/TRUST_BOUNDARIES.md` lists each operator schema, C shim and other torch symbol the bridge
calls.

TorchLean keeps its own tape and selected local VJPs, while ATen computes tensor values and local
backward operations with autograd recording disabled. Proof-facing kernel specifications, float32
agreement hypotheses, and graph semantics are Lean definitions. Runtime regression and numerical
parity tests give evidence for one build on the inputs they run.

## Native source groups

- `csrc/libtorch/torchlean_libtorch.h`
  Shared boxed-buffer ABI, size checks, device guards, the no-autograd call boundary, and the
  conditions and macros of replayable exports, the bridge's and a downstream library's.
  Lean modules: `TorchLean.CUDA.LibTorch.Trusted` and `TorchLean.CUDA.LibTorch.Buffer`.

- `csrc/libtorch/buffer.cpp`
  Storage ownership and its counters, dtypes, allocation, uploads and downloads, seeded random
  values and copies.
  Lean module: `TorchLean.CUDA.LibTorch.Buffer`.

- `csrc/libtorch/controls.cpp`
  Runtime controls: the selected device, the runtime settings and the memory statistics.
  Lean modules: `TorchLean.CUDA.LibTorch.Controls` and `TorchLean.CUDA.LibTorch.Buffer`.

- `csrc/libtorch/torchlean.cpp`
  Elementwise operations, reductions, indexing, normalization, Fourier transforms and scans,
  direct calls to ATen backward operators, and the optimizer steps on host tensors.
  Lean modules: `TorchLean.CUDA.LibTorch.Buffer`, `TorchLean.CUDA.LibTorch.Kernels` and
  `TorchLean.CUDA.LibTorch.Host`.
  Lean composes attention in `TorchLean.NN.LibTorch.Attention` and the multi-head node of
  `TorchLean.LibTorch.OpKernel.ofOp` keeps Q/K/V and probability buffers on its tape, so the native
  buffer has no attention context. LibTorch owns the CUDA allocator, and TorchLean's payload
  counters track logical ownership. Native buffers carry binary32, binary64, binary16 or
  bfloat16 according to the executable scalar type.

- `csrc/libtorch/matmul.cpp`
  Matrix products: the reproducible product over batches, ATen's batched product and
  the scaled batched product.
  Lean modules: `TorchLean.CUDA.LibTorch.Buffer` and `TorchLean.CUDA.LibTorch.Kernels`.

- `csrc/libtorch/exact.cpp`
  Exact recovery on the device of the entries a guarded operation flags (the scaled batched
  product, attention's values pullback, `mul_div`, the tangent of `mul_div` and its pullback to
  the divisor): the exact value of each flagged entry, rounded once to its format, computed by a
  kernel of the runtime compiler and selected on the device; and batch normalization's fallback
  steps for rows and entries that are not finite, decided on the device the same way.
  Lean modules: `TorchLean.CUDA.LibTorch.Buffer` and `TorchLean.CUDA.LibTorch.Kernels`.

- `csrc/libtorch/losses.cpp`
  Softmax cross-entropy and distillation over a class axis, with their pullbacks.
  Lean module: `TorchLean.CUDA.LibTorch.Kernels`.

- `csrc/libtorch/mx.cpp`
  Decoding of OCP MX tensors to binary32 and conversion from it, by tables that Lean computes from
  FloatLib.
  Lean module: `TorchLean.CUDA.LibTorch.MX`.

- `csrc/libtorch/conv_pool.cpp`
  Grouped and transposed convolutions and max, average and smooth max pools through ATen, each
  with its own backward call, and the windows of a grouped convolution with the sum of their
  cotangents into the input's.
  Lean modules: `TorchLean.CUDA.LibTorch.ConvPool`, `TorchLean.CUDA.LibTorch.ConvWindows` and
  `TorchLean.CUDA.LibTorch.Kernels`.

- `csrc/libtorch/tree.cpp`
  Tree arenas in device memory: uploads and downloads of their word and scalar blocks, and the
  launches of the generated row kernels of folds, expansions and unfolds, level by level.
  Lean modules: `TorchLean.CUDA.Tree.Device`, `TorchLean.CUDA.Tree.Run` and
  `TorchLean.CUDA.Tree.Expand`.

- `csrc/libtorch/kernels.cpp`
  Generated kernels: the runtime compiler compiles each for the device's architecture, and the GPU
  runtime loads it in torch's context and launches it on torch's current stream, through the one
  launcher of generated kernels, with the module caches. Also the device count, compute capability,
  memory and synchronization of the runtime controls. The other sources call it for
  `TorchLean.CUDA.Kernel.Launch`, `TorchLean.CUDA.LibTorch.Buffer`,
  `TorchLean.CUDA.LibTorch.Controls` and the tree modules.

- `csrc/libtorch/gpu.h`, `compiler.h`, `nvrtc.cpp` and `hiprtc.cpp`
  The GPU runtime under the bridge's own device calls, the CUDA driver API or, in a bridge built
  with `-K rocm=true` against a ROCm torch, the HIP runtime, and the runtime compiler of generated
  kernels, NVRTC or hipRTC, with the same options: no contraction, subnormals kept and correctly
  rounded division. `kernels.cpp` and the replay sources call them.

- `csrc/libtorch/stable.h` and `csrc/libtorch/schemas.h`
  The bridge's calls into torch through the LibTorch Stable ABI of torch 2.13: each ATen operator
  by its schema, checked at compile time against the generated table `schemas.h` and called
  through torch's dispatcher, and the C shims for tensor handles, scalar operands, addition,
  padding, grad mode, and the CUDA device guard and stream. No Lean module calls them directly.

- `csrc/libtorch/unstable.cpp` and `csrc/libtorch/unstable.h`
  The one source compiled against torch's C++ API: the process-wide backend settings, the CUDA
  caching allocator's statistics, `emptyCache`, memory fraction, peak reset, stream records and
  capture pools, and the identity of tensors and storages, which the Stable ABI cannot express.
  `controls.cpp`, `kernels.cpp` and the replay sources call it for
  `TorchLean.CUDA.LibTorch.Controls` and `TorchLean.CUDA.LibTorch.Replay`.

- `csrc/libtorch/binary.h`
  Device addition, multiplication and division in configured binary formats, which NVRTC or hipRTC
  receives in memory as the header `torchlean_binary.cuh`.
  Lean module: `TorchLean.CUDA.Kernel.Emit.Binary`, whose generated kernels include that header.

- `csrc/libtorch/abi.h`
  The C ABI that the Lean externs of `TorchLean.CUDA` call: each export's return type, parameters
  and fallback without LibTorch. The LibTorch sources are compiled against its declarations, and
  `unavailable.c` is generated from it.

- `csrc/libtorch/operations.h`
  Common elementwise operation list that generates the LibTorch exports and their `abi.h` entries.

- `csrc/libtorch/replay.h`, `replay_log.h`, `replay.cpp`, `replay_capture.cpp`,
  `replay_launch.cpp`
  Replays: a region of native calls logged once and captured as CUDA graphs, one per segment, each
  launched as soon as its calls are replayed; each later call is checked against the log, and the
  region is computed eagerly when one differs.
  Lean module: `TorchLean.CUDA.LibTorch.Replay`.

- `csrc/libtorch/unavailable.c`
  The same symbols for builds without LibTorch, generated from `abi.h`. The runtime status is
  `.notLinked`, settings read as off and memory statistics as zero, IO constructors return an error,
  and pure buffer operations abort with a message to rebuild with `-K cuda=true`. User CUDA sessions
  are rejected before any of these calls runs.

- `csrc/libtorch/tests/elementwise/regression.cpp`
  A C++ regression executable for the production backend's elementwise C ABI, built against the
  ATen C++ API of the torch release it runs with. No Lean module calls it.

- `csrc/libtorch/tests/downstream/downstream.cpp` and `replay.cpp`
  A library of native exports marked replayable from the bridge's public header alone, as a
  downstream package marks its own, and an executable that replays them through the production
  backend. No Lean module calls them.

- `csrc/cpu/torchlean_tensor.c`
  Packed CPU kernels over `FloatArray` and `Array` storage: slice append, two-dimensional
  transpose, pointwise arithmetic, and addition of packed bytes to packed doubles. Weak boxed
  wrappers let Lean's evaluator find them in the package's dynamic library.
  Lean modules: `TorchLean.Tensor.Storage`,
  `TorchLean.Tensor.Native.Transpose` and
  `TorchLean.Tensor.Native.Pointwise`.

- `csrc/runtime/allocator.cpp` and `csrc/runtime/lean_libc_compat.h`
  Lean's small-object allocation entry points, compiled in one translation unit with mimalloc and
  linked on Linux unless `-K sharedRuntime=true`. The header keeps the allocator's option parser
  on the pre-C23 `strtol` ABI of Lean's linker sysroot. No Lean module calls them.

The GPU random stream computes the SplitMix64 draws of `TorchLean.Random.sampleNat` with ATen
integer operations. The CUDA stress tests compare its Bernoulli masks exactly with
`TorchLean.Random.keepBit` and its uniform buffers with `d / 2^32` within `1e-7`.

-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/--
Opaque handle to a contiguous, dtype-carrying CUDA buffer, the `torchlean_cuda_buffer` declared in
`csrc/libtorch/torchlean_libtorch.h`. Builds without `-K cuda=true` cannot create one.
-/
opaque BufferPointed : NonemptyType.{0}

/--
Lean type of the native CUDA buffer handles.

The `NonemptyType` wrapper is Lean's standard representation of an external resource. It gives
extern declarations a nonempty result type, and compiled code reference-counts the handles like any
Lean object.
Only the native buffer constructors create a value.
-/
def Buffer : Type := BufferPointed.val

/-- `Buffer` is nonempty, as its extern declarations need. -/
instance : Nonempty Buffer := BufferPointed.property

end LibTorch
end TorchLean

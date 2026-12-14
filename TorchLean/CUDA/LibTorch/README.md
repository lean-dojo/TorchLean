# `TorchLean/CUDA/LibTorch`

The Lean side of the LibTorch GPU backend, for CUDA on NVIDIA and ROCm on AMD: the opaque buffer
type, the foreign-function declarations of the ATen operations TorchLean calls, and the
process-wide runtime controls. TorchLean keeps its own tape and selected local VJPs, while ATen
computes tensor values and local backward operations with autograd recording disabled, so native
calls never record a LibTorch autograd graph.

## An example

```lean
import TorchLean.CUDA.LibTorch.Buffer
open TorchLean

def main : IO Unit := do
  IO.println (repr (← LibTorch.RuntimeStatus.query))
```

Built as an executable, this prints `TorchLean.LibTorch.RuntimeStatus.nativeAvailable` in a
`-Kcuda=true` or `-Krocm=true` build on a machine with a visible GPU, `nativeUnavailable` in such
a build without one, and `notLinked` in the default build.

## Building and using it

`scripts/lake.sh -Kcuda=true build` (or `-Krocm=true` against a ROCm torch) links the native
bridge in `csrc/libtorch`. The default build links `csrc/libtorch/unavailable.c`, which reports
`.notLinked`, reads settings as off and memory statistics as zero, and fails every buffer
operation.

- `DType.lean`: `LibTorch.DType`, the storage tag that names the format of a tape buffer, with no
  imports.
- `Trusted.lean`: the opaque `Buffer` type and the map from native source files to Lean modules.
- `Buffer.lean`: `RuntimeStatus.query`, `MemoryStats.read`, and dtype-preserving allocation,
  copy, random, elementwise, loss and Adam operations, the generator of the reproducible matrix
  product (`withMatmulSource`), and a buffer's device and its copy to another one (`device`,
  `toDevice`).
- `Host.lean`: `axpyHost` and `adamStepHost`, the native steps `Buffer.axpy` and `Buffer.adamStep`
  of the GPU optimizers run on host memory, for optimizers whose state stays on the host. Their
  agreement with the GPU steps is tested, not proved.
- `Flat.lean`: `Buffer.flatten` and `Buffer.unflatten`, several buffers of one dtype laid out as
  one, so that the entrywise optimizer step (`Session.entrywiseStepCUDA`) runs one launch per
  operation for all its parameters.
- `Controls.lean`: device count and compute capability (`getDeviceCapability`), the device
  selected for the process and for a thread (`setDevice`, `setThreadDevice`, `withDevice`), TF32,
  determinism, the reproducible matrix product (`setReproducibleMatmul`), SDP, cuDNN and
  memory-fraction settings and their reads, `synchronize`, `emptyCache` and `version`.
- `Kernels.lean`: ATen softmax, cross-entropy, grouped convolution, reductions, indexing,
  matmul/BMM, normalization, FFT, scans and broadcast.
- `ConvPool.lean`: float32 and float64 transposed convolution and pooling.
- `ConvWindows.lean`: a grouped convolution as matrix products of its input windows
  (`Buffer.convWindows`, `Buffer.convWindowsBackward`, `ConvWindows.forward`,
  `ConvWindows.inputCotangent`).
- `Convert.lean`: row-major conversion of Boolean tensor masks to `FloatArray`.
- `Broadcast.lean`: the `axisMap` of a broadcast for any placement of its axes
  (`Shape.BroadcastDims`).
- `Replay.lean`: regions of native calls captured and replayed as CUDA graphs (`replay.cpp`,
  `replay_capture.cpp`, `replay_launch.cpp`, `replay.h` and `replay_log.h`).

## Documentation

The GPU tape over these buffers is in `TorchLean/NN/LibTorch`. The contracts that relate native
results to FloatLib's arithmetic are in
[`TorchLean/Verify/LibTorch`](../../Verify/LibTorch/README.md), and the native sources are
described in [`csrc/libtorch`](../../../csrc/libtorch/README.md). Lean does not prove the compiled
native code correct, and [`docs/TRUST_BOUNDARIES.md`](../../../docs/TRUST_BOUNDARIES.md) lists
what is trusted.

# `TorchLean/CUDA`

The GPU layer of TorchLean, for NVIDIA GPUs through CUDA and AMD GPUs through ROCm. It holds the
`@[extern]` declarations of the LibTorch bridge, the compiler that turns supported Lean scalar
functions into CUDA kernel source, and folds that evaluate recursive functions over trees level by
level. It depends on the tensor layer, FloatLib and Mathlib. The C++ side of the bridge is in
[`csrc/libtorch`](../../csrc/libtorch/README.md).

## An example

```lean
import TorchLean.CUDA.Kernel.Elab
import TorchLean.CUDA.Kernel.Launch
open TorchLean Kernel

def square : Kernel.Program Float32 := Program.of (fun (x : Float32) => x * x)

-- The CUDA source that the runtime compiler compiles for `square`. Printing it needs no GPU.
#eval do
  let launch ← IO.ofExcept (Launch.ofScalar square.scalar 1 square.expression)
  IO.println launch.source
```

## Building and using it

`scripts/lake.sh -Kcuda=true build` links the LibTorch backend for NVIDIA GPUs, and
`scripts/lake.sh -Krocm=true -Klibtorch_home=<ROCm torch package> build` links it for AMD GPUs
against a ROCm build of torch. Lake builds the native library with `scripts/libtorch_build.py` in
both cases. Without either option the build links the stub compiled from
`csrc/libtorch/unavailable.c`, which reports the backend as not linked and rejects GPU
computation. Status and memory queries work in both builds. A file imports the module it uses,
such as `TorchLean.CUDA.Kernel.Elab` for `Program.of` and `TorchLean.CUDA.Tree.Elab` for
`Fold.of`.

- [`Kernel/`](Kernel/README.md): the certified compiler for custom computations and its runtime
  compilation (NVRTC on NVIDIA, hipRTC on AMD).
- [`LibTorch/`](LibTorch/README.md): GPU buffers, runtime controls and the FFI to LibTorch
  kernels.
- [`Tree/`](Tree/README.md): recursive functions over inductive types as folds, hylomorphisms and
  unfolds over leveled arenas, on the GPU or the host.

## Documentation

[docs/KERNEL.md](../../docs/KERNEL.md) describes the compiler and its proofs, and
[docs/TRUST_BOUNDARIES.md](../../docs/TRUST_BOUNDARIES.md) lists what the native code is trusted
for. The guide chapter [GPU Execution and Kernel Generation][guide] and the site's
[custom computations example][site] show Lean functions running on the GPU.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/
[site]: https://lean-dojo.github.io/TorchLean/examples/custom-computations/

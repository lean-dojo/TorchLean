# `TorchLean/NN/Kernel`

You can apply a scalar function to each entry of a tensor. We write the calculation once as an
ordinary Lean function and choose the device when we run it: the CPU evaluates the Lean function,
and the GPU runs CUDA generated from it. The compiler from Lean to CUDA is in
[`TorchLean/CUDA/Kernel`](../../CUDA/Kernel/README.md).

## An example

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

For the GPU, the function's source is recognized while Lean elaborates it and turned into CUDA,
which the runtime compiler (NVRTC, or hipRTC in a ROCm build) compiles at run time. A scalar type
without a GPU encoding runs on the CPU with a diagnostic and keeps its precision. GPU execution
needs a CUDA or ROCm build of LibTorch and a visible device.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the modules, and `scripts/lake.sh -Kcuda=true build`
(or `-Krocm=true` against a ROCm torch) links the GPU backend that the GPU path needs.

- `Function.lean`: `f.run` on one tensor and `f.zipWith` on two of one shape.
  `f.run input (grad := true)` records the calculation on the autograd tape, and
  `result.backward` takes its gradient. The recording comes with a kernel-checked theorem that
  the recorded program, run by the pure interpreter, computes the original function. When a
  scalar function does not record at its input's shape, `f.run` records it at shape `[]` and
  lifts that recording to every entry, and no theorem covers the lifted program. The eager tape's
  agreement with the recording is not part of the theorem.
- `Tensor.lean`: a `Program` (written with `Program.of`) whose outputs read several inputs or
  accumulate, run by `Program.run`. `Program.eval` is the pure evaluator, and
  `Program.eval_eq_reference` proves that it computes the source calculation.
- `IR.Graph.runBuffers` (`TorchLean/NN/LibTorch/Graph.lean`, with the LibTorch backend) runs an
  IR graph on resident CUDA buffers, a custom operation (`Op.custom`) by its compiled program and
  every other operator by its CUDA entry. It runs forward only.

A custom body's source correspondence is not a bound or a derivative theorem: IBP and CROWN
derive no bounds from it, and a custom gradient needs its own proved rule.

## Documentation

The site's [custom computations example][site] starts from this square, then adds parameters,
several inputs, row sums, repeated updates, recursion, binary128 arithmetic and gradients. The
guide's pages [Custom Tensor Computations][guide] and [GPU Execution][gpu] cover the same API and
the generated kernels. [`TorchLean/CUDA/Kernel`](../../CUDA/Kernel/README.md) describes the
generated CUDA and its proofs.

[site]: https://lean-dojo.github.io/TorchLean/examples/custom-computations/
[guide]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/Custom-Tensor-Computations/
[gpu]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/

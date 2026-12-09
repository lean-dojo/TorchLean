# `TorchLean/CUDA/Kernel`

The compiler for custom tensor computations. `Program.of` recognizes a supported Lean scalar
function during elaboration and returns a `Program`: the function, a typed kernel expression and a
kernel-checked proof that the two agree at every output index. The expression is lowered to CUDA
source, which NVRTC (on NVIDIA) or hipRTC (on AMD) compiles at run time. Unsupported functions
are rejected during elaboration.

## An example

The gradient of a program is another program, so a custom operation gets its derivative without a
hand-written backward pass:

```lean
import TorchLean.CUDA.Kernel.Elab
import TorchLean.CUDA.Kernel.Gradient
import TorchLean.NN.Kernel.Tensor

open TorchLean Kernel

def quotient : Kernel.Program Float32 :=
  Program.of (fun (read : Kernel.Reader Float32) (i : UInt64) => (do
    let a ← read 0 i
    let b ← read 1 i
    pure (a * b / (a * a + 1)) : Except Kernel.Error Float32))

-- The gradient in input 0 of 16 outputs, with the cotangent as input 2.
def gradientInA (a b cot : Tensor Float32 [16]) : IO (Tensor Float32 [16]) :=
  (quotient.gradient 2 0 16).run (.cons a (.cons b (.cons cot .nil))) [16]
```

When every entry of `a` is `-2`, of `b` is `2` and of `cot` is `1`, every entry of the result of
`gradientInA` is `-0.24000001` in `Float32`, and the exact derivative is
`b (1 - a²) / (a² + 1)² = -0.24`. `run` takes
`(device := .cuda)` to run the same program on the GPU.

`Expr.map_gradient_eq_adjoint_withInputs` in `Map.lean` concerns the real-arithmetic reading of a
program, with its constants read as reals by a map that keeps `0` and `1`. Suppose that near the
point the outputs are the entries of a map `F`, and that the expression is `Regular` there: no
division by zero, and no tie in a comparison unless both operands are constant. Then `F` is
differentiable at the point, and for any number of outputs the gradient kernel of each input
computes the corresponding block of the adjoint of the derivative applied to the cotangent. The
divisor `a² + 1` of `quotient` is never zero, and `adjoint_fderiv_mul_div_mul_self_add_one_apply`
computes the adjoint for `(a, b) ↦ a b / (a² + 1)`: `b (1 - a²) / (a² + 1)²` times the cotangent
in input 0 and `a / (a² + 1)` times the cotangent in input 1. These theorems concern real
arithmetic and say nothing about the rounding of a `Float32` run.

## Building and using it

`scripts/lake.sh build TorchLean.CUDA` builds the compiler, and `scripts/lake.sh -Kcuda=true build`
or `-Krocm=true` links the runtime compilation. The modules:

- `Elab.lean`: `Program.of`.
- `Program.lean` and `Expr.lean`: a program, its typed expression and the proof that they agree.
- `Target.lean`, `Emit.lean` and `Emit/`: the lowering to CUDA source and its proofs.
  `Thread.lean` and `Block.lean` describe kernels that compute several outputs per thread or
  share values across a thread block.
- `Launch.lean`: a generated kernel in a scalar format, run from host bytes or on resident buffers.
- `Scalar.lean`: the scalar encodings, and `Raw.lean`: scalars held as their bit patterns, NaN
  payloads included.
- `Tangent.lean`, `Gradient.lean` and `Map.lean`: the derivative programs and their proofs.
- `Table.lean`: unary functions computed inside a kernel by checked table searches.
- `Matmul.lean` and `Matmul/`: the reproducible matrix product as a kernel.

`f.run`, `f.zipWith` and `Program.run` are in [`TorchLean/NN/Kernel`](../../NN/Kernel/README.md),
and recursion over trees is in [`TorchLean/CUDA/Tree`](../Tree/README.md).

## Documentation

[docs/KERNEL.md](../../../docs/KERNEL.md) describes the supported precisions and source forms, the
derivatives, the tables, and what is proved about the generated kernels. The guide page
[Custom Tensor Computations][guide] and the site's [custom computations example][site] show how
to write one.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/GPU-Execution-and-Kernel-Generation/Custom-Tensor-Computations/
[site]: https://lean-dojo.github.io/TorchLean/examples/custom-computations/

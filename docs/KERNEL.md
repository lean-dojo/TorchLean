# GPU kernel generation for custom computations

We can generate GPU kernels directly from scalar functions written in Lean.
`TorchLean/CUDA/Kernel` translates supported functions to CUDA source. NVRTC compiles it on NVIDIA
GPUs and hipRTC compiles it on AMD GPUs.

We explain which functions and precisions we support, how we compute gradients and look up unary
functions, and which steps have Lean proofs.
[`TorchLean/CUDA/Kernel/README.md`](../TorchLean/CUDA/Kernel/README.md) lists its modules, and
[`TorchLean/NN/Kernel`](../TorchLean/NN/Kernel/README.md) has `f.run`, `f.zipWith` and
`Program.run`, which run a computation on tensors. File names are relative to
`TorchLean/CUDA/Kernel`.

## Custom operators

`custom_op f` ([`TorchLean/NN/CustomOp.lean`](../TorchLean/NN/CustomOp.lean)) declares an
elementwise operator `f` from its formula on one scalar, with no hand-written `Program`.
`f.kernel α` is its GPU program with the proof that it computes `f` at `α` (`Kernel.Elementwise`),
with the gradient and tangent kernels of [Derivatives](#derivatives), or the reason there is none.
The kernel language has `+`, `-`, `*`, `/`, negation, `fma`, comparisons and `if`, so a formula
with `abs`, `exp` or `sigmoid` has no kernel. At a scalar the GPU supports,
`f.run (device := .cuda)` then fails with that reason, and with `grad := true` the tape still
records the formula as the operators of its body, on the GPU too. The
[custom computations example](../home_page/examples/custom-computations/index.md) declares a few.

## Precision

### Scalar formats

The CPU accepts ordinary scalar functions over TorchLean's storage instances, FloatLib arithmetic
included. On the GPU, `Float32` and `Float` use hardware binary32 and binary64. Configured binary
`ExecFloat.Binary` types select compatible native operations automatically, and binary128 and
custom formats use integer-limb arithmetic. Complete words are uploaded and downloaded without
passing through native floats. The scalar annotation selects the precision, and tensor shapes stay
the same.

The format descriptor selects the IEEE, finite-with-NaN, unsigned-zero or fully finite
convention, which fixes the exceptional values and the overflow behavior. GPU arithmetic supports
up to 30 exponent bits and 4096 fraction bits. Wider formats, and decimal and posit formats, run on
the CPU fallback. Configured formats apply only to custom computations, and native LibTorch
arithmetic keeps its own dtypes.

### Native and software paths

The configured backend rounds to nearest even and underflows gradually. Selection of a native
instruction checks the exponent and fraction widths, the bias, the encoding, the operation and the
GPU architecture:

- Standard IEEE binary32 and binary64 use native addition, subtraction, multiplication and
  division.
- Binary16 uses native addition, subtraction and multiplication on SM 5.3 and above and on AMD
  GPUs, where CDNA's `v_add_f16` and `v_mul_f16` round once to nearest even and keep subnormals.
- Bfloat16 uses them on SM 8.0 and above and stays in software on AMD GPUs.
- NVIDIA devices below those versions use the software path.
- Binary16 and bfloat16 division stays in software, because a widened division followed by
  narrowing can round twice.

NaN payloads and invalid operations follow the configured rules whatever the device's NaN
convention. Separate multiplications and additions are never fused. The choice of path is
internal: callers select only the scalar type and the device. Choosing a native instruction says
nothing about throughput, and the device arithmetic has no Lean proof
([Trust boundaries](#trust-boundaries)).

### NVIDIA

The instruction choices follow NVIDIA's
[PTX arithmetic definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/). On SM 8.x
devices, bfloat16 addition and multiplication use the FMA identities of CUDA's bfloat16
intrinsics, `a * 1 + b` and `a * b + (-0)`, each with a single rounding. Consecutive operations of
the Lean program stay separate.

### AMD

On AMD GPUs the same source compiles with hipRTC, with `-ffp-contract=off` (no contracted
arithmetic), `-fno-gpu-flush-denormals-to-zero` (subnormals kept) and
`-fhip-fp32-correctly-rounded-divide-sqrt`. The generated kernels use no warp-level operations,
so the 64-lane wavefront of AMD's CDNA GPUs needs no other change. `scripts/amd/device_check.py`
compiles kernels shaped like the generated ones with these options and compares their results bit
for bit with the CPU on the device. It checks that a product and a sum are not fused, that
subnormals are kept, that float32 division and square root round correctly, and that `binary.h`
rounds binary16 and bfloat16 sums, products and quotients once. HIP's `__fsqrt_rn` is the bare
`v_sqrt_f32`, accurate to 1 ulp whatever the options, so the kernels do not use it.

## Supported source

### Scalar code and parameters

The GPU frontend supports scalar arithmetic, comparisons, local bindings, lazy conditionals and
the conversions between scalars and indices.
Functions may capture scalar parameters, `UInt64` loop bounds and Boolean switches supplied at run
time. Values that depend on neither the output index nor a loop variable are evaluated on the CPU
and embedded in the generated source. Changing them can force another runtime compilation (NVRTC,
or hipRTC in a ROCm build), and the cache reuses identical source. Pass values that change often as
indexed input tensors to avoid this specialization.

### Reads, folds and recurrences

`Program` also supports checked indexed reads and bounded sequential folds. Named scalar
recurrences whose last argument is a natural number can use the same loop backend if they keep
their other parameters fixed and call themselves on the predecessor. The frontend uses Lean's
generated equation theorems to prove the loop equivalent to the recurrence, read failures
included. Nested supported recurrences and helper functions are allowed. Depths can depend on the
output index as well as on host parameters, and the generated body is a loop, with no unrolling
per recursive step.

### Computed positions

A read can be at a position the kernel computes from its inputs: `Float32.toUInt64` and
`Float.toUInt64` convert a scalar to an index, and `UInt64.toFloat32` and `UInt64.toFloat` convert
an index to a scalar, with Lean's semantics. A scalar is truncated toward zero and saturated to the
`UInt64` range, with `0` at a NaN and below zero, and an index is rounded once to the nearest
scalar, ties to even. In any scalar type the same conversions are `IndexCast.toIndex` and
`IndexCast.ofIndex`, part of the arithmetic like its operations. Native code converts a scalar as
Lean's runtime does, `0 <= x ? (x < 2^64 ? __float2ull_rz(x) : 2^64 - 1) : 0`, so the truncating
intrinsic sees only values it truncates exactly. On its own `__float2ull_rz` does not give `0` at a
NaN: on an SM 8.6 device, a NaN converted to an index and back to binary32 gave `2^63`. An index
converts with `__ull2float_rn` and `__ull2double_rn`. HIP defines the four intrinsics as C casts,
which truncate on `[0, 2^64)` and round an index to nearest even, so the same text compiles with
hipRTC. A configured format converts in the template, from its exact value. The interpolation of a
coordinate into a uniform table, which reads the samples of the segment `⌊u⌋` it falls in, is then
one kernel (`TorchLeanTest/CUDA/KernelIndex.lean`).

### What is not compiled

`Program.of` does not compile general tree recursion, changing recursive state or dynamically
allocated recursive structures. For a recursive function over an inductive type, `Fold.of` in
[`TorchLean/CUDA/Tree`](../TorchLean/CUDA/Tree/README.md) builds a fold that runs level by level
on the GPU. Kernel expressions have no transcendental primitives; tables give them FloatLib's
correctly rounded functions in formats of at most 20 bits ([Tables](#tables)). Recognition has a
finite traversal budget. A recognized expression whose equivalence the frontend cannot prove is
rejected, and no axiom stands in for the proof.

### Scalar instances

GPU compilation also checks that the arithmetic in the frontend's equivalence proof is the
arithmetic of TorchLean's selected scalar encoding, so a local redefinition of `+` cannot turn
silently into CUDA addition.
The frontend rejects overridden operations and variable scalar dictionaries, which CPU functions
may use. For GPU execution `Program.of` accepts only TorchLean's own `Scalar` instances. A
`Program` built by hand around another `Scalar` dictionary is an extension trust boundary, and no
proof covers its device implementation.

## Derivatives

`Program.tangent` (`Tangent.lean`) and `Program.gradient` (`Gradient.lean`) differentiate the
typed expression of a program, so a custom operation gets its derivatives without a hand-written
backward pass. For a program `f` that reads `k` inputs, `f.tangent k` reads the inputs as
operands `0` to `k - 1` and their tangents as operands `k` to `2k - 1`, and computes the
derivative of every output in that direction. `f.gradient k j n` reads the cotangent of the `n`
outputs as operand `k` and computes the gradient in input `j`. Both are programs, so `run`
executes them on the CPU and, through the same emitter, on the GPU:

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

def gradientInA (a b cot : Tensor Float32 [16]) : IO (Tensor Float32 [16]) :=
  (quotient.gradient 2 0 16).run (.cons a (.cons b (.cons cot .nil))) [16]
```

At `a = -2`, `b = 2` and a cotangent of one, the entry of `gradientInA` is `-0.24000001`, and the
real gradient is `b (1 - a²) / (a² + 1)² = -0.24`. Read as reals, the gradient kernels of a
program compute the adjoint of the derivative of its map at every length, at every point near
which its outputs evaluate and where its expression is `Regular`, with no zero divisor and no tie
in a comparison (`Expr.map_gradient_eq_adjoint_withInputs` in `Map.lean`). The divisor `a² + 1` of
`quotient` is never zero, and the adjoint for `(a, b) ↦ a b / (a² + 1)` is `b (1 - a²) / (a² + 1)²`
in input 0 and `a / (a² + 1)` in input 1 times the cotangent
(`adjoint_fderiv_mul_div_mul_self_add_one_apply`).

### Construction and cost

The tangent follows the expression. A `let` binds the tangent next to its value, a conditional
keeps the primal predicate, a product or a quotient uses its rule in kernel arithmetic, a fused
multiply-add `x * y + z` has the tangent `x' * y + (x * y' + z')` as two fused multiply-adds, and a
fold carries a tangent accumulator. The tangent of a product copies both factors, so a chain of
`p` products, such as `x₁ x₂ ⋯ x_p` written left to right, has a tangent of `(p² + 5p) / 2`
arithmetic operations. Entry `a` of a gradient runs the tangent of every output with the tangent
of input `j` set to one at `a` and zero elsewhere. A gradient of `m` entries costs `m n` tangent
evaluations, and no tape is kept. A fold whose tangent reads its accumulator, such as a running
product or a body that binds a value of the accumulator with `let`, recomputes the accumulator at
each step, which makes its tangent quadratic in the count.

### Non-finite partial derivatives

In a binary format the zero tangents of the other entries do not make their terms vanish: a
partial derivative that is infinite or NaN times a zero tangent is NaN. So one such partial
derivative anywhere makes every entry of the gradient NaN. For `x * x` with one infinite entry
the tangent is right at every entry, and the gradient is NaN at every other entry. The same holds
for `1 / x` with one zero entry. The theorems below are about the reals, where every such term is
zero.

### Correctness over the reals

Over the reals, `Expr.hasFDerivAt_evalAt_tangent` in `Tangent/FDeriv.lean` proves that the
tangent computes the Fréchet derivative of the evaluation at a point where the evaluation
succeeds nearby and is regular: no scalar division has a zero divisor, no scalar comparison
has equal operands unless both are constants, and no scalar converted to an index is an integer.
Over the reals an index is the floor of its scalar, clamped to the `UInt64` range, so it does not
change near a scalar that is not an integer, and the scalar of an index has the tangent zero.
`Expr.gradient_eq_adjoint_withCoords` in
`Gradient/FDeriv.lean` proves that the gradient computes the adjoint of that derivative at the
cotangent, for any selection of input entries that move with the parameters; one input
(`Expr.gradient_eq_adjoint`) and every input (`_withInputs`) are two selections.
`Expr.map_gradient_eq_adjoint` and its variants in `Map.lean` prove the same of a program over
`Float32` or binary32 read as reals. A `Float32` run evaluates the same expressions with rounding,
and no theorem bounds its error.

## Tables

`Table.lean` lets a kernel compute a unary function of a scalar type of at most `Table.maxWidth`
bits by a binary search over keys, unrolled into loads and comparisons. `Table.make A f` evaluates
`f` at every word of the type and returns a table only when the table gives `f` at every word, bit
for bit (`Table.check_sound`). A `Table.Of A f` carries that proof, and `Table.Of.eval_apply`
shows that the table, with its keys and values read from two inputs of the kernel, computes `f`
inside any kernel expression. In an IEEE format a table of FloatLib's `exp`, `expm1`, `log` or
`logp1` gives the exact result rounded once to nearest at a finite argument in the domain whose
result is below the overflow threshold (`Table.Of.toReal_exp`, `Table.Of.toReal_expm1`,
`Table.Of.toReal_log`, `Table.Of.toReal_logp1`). `Table.maxWidth` is 20, so the 8-bit formats,
binary16 and bfloat16 can have tables, and binary32 and binary64 get none. Functions whose results
at the NaNs and zeros take none of the forms of `Table.Special`, such as the absolute value, get no
table either. `Table.Of.runDevice` runs the kernel of a table over an array on the GPU.

## Correctness theorems

### From source to emitted text

`Program.evalAt_eq_reference` connects recognized source to typed expression evaluation.
`Target.eval_lower` proves that structured lowering preserves it, failed reads, lazy branches and
sequential accumulation included. The allocation of named variables and the semantics of the
emitted statements are checked in `Emit/Correctness.lean`, `Emit/Statement.lean` and
`Emit/Source.lean`. The native-dialect source theorem `denotes_emit` covers the signature, the
output guard and the final write, for any scalar arithmetic and for input buffers whose reads are
bounds-checked loads. It uses only Lean's standard axioms. Configured formats reuse that renderer,
and their bundled CUDA arithmetic has no Lean proof.

### Thread programs

A thread program (`Thread.lean`) computes several outputs per thread: kernel-expression bindings,
loops whose state is a tuple of scalars, and a store (`Thread.Store`). The `identity` store writes
its one slot at the thread's index, and a `masked` store writes each slot whose mask holds at its
address.

`TorchLean.Kernel.CUDA.Thread.render` is the one renderer of direct-read kernels. It emits a thread
program with direct loads, without bounds checks, when a certificate (`Thread.Program.Fits`) shows
that no read leaves inputs of the lengths it names, and each thread returns before its body unless
the launch fits those lengths. `TorchLean.Kernel.CUDA.Thread.eval_lowerProgram` proves that its
named statements compute the program, and `TorchLean.Kernel.CUDA.Thread.denotes_source` that the
emitted text stores what `Program.run` stores, with checked reads, for every store, under that
certificate alone.

The launch builder `TorchLean.Kernel.CUDA.Thread.source` is that text for a program that also has
a certificate of a fresh output (`Thread.Program.Owns`): the threads below the launch's count store
every output index below the output's count exactly once, so the native code may allocate the
output uninitialized (`TorchLean.Kernel.CUDA.Thread.launch_owns`; `Thread.perm_range_of_owner`
builds the certificate from a one-owner-per-index argument, and `Thread.Program.owns_ofExpr` is the
certificate of an expression). The program of one expression (`Program.ofExpr`) has the identity
store, so its kernel keeps the scalar result type and writes `output[index]`;
`TorchLean.Kernel.CUDA.Thread.denotes_ofExpr` is that case, for every expression with a
certificate (`Kernel.Expr.Fits`).

The thread entry-point theorems (`Thread.denotes_source`, `denotes_ofExpr`) state their meanings as
`TorchLean.Kernel.CUDA.guarded`, and the proofs about one such kernel make their case split once,
through `TorchLean.Kernel.CUDA.guarded_fits_congr`; `denotes_emit`, the block theorems and
`Row.denotes_emit` state their own case splits.

`Matmul/Tiled.lean` writes the reproducible product this way, a tile of entries per thread, and
proves that each thread stores its entries with the bits of `kernelEntry`
(`TorchLean.Kernel.Matmul.Tiled.source_denotes`) and that its threads store every entry exactly once
(`TorchLean.Kernel.Matmul.Tiled.owns`), the certificate its source takes.

### Block programs

A block program (`Block.lean`) runs the threads of a GPU block together, as many as its `lanes`, in
rounds: every thread stages values of the inputs into shared arrays, a barrier publishes them,
every thread computes from the shared arrays, which nothing writes then, and a second barrier ends
the round. No thread returns after the guard; a thread with nothing to do masks its writes and
stores. Writes to distinct slots leave the same shared contents in any order
(`TorchLean.Kernel.Block.apply_perm`), so however the lanes of a phase interleave such writes, they
stage the same values (`TorchLean.Kernel.Block.Interleaving.apply`).

`Emit/Block.lean` lowers a block program to one kernel, whose guard requires blocks of the
program's lanes and whose source carries them to the native launch
(`TorchLean.Kernel.CUDA.Source.lanes`). It proves that the kernel's text has the block-level
semantics of its named statements (`TorchLean.Kernel.CUDA.Block.denotes_source`,
`TorchLean.Kernel.CUDA.Block.run_full`). As for a thread kernel, its text (`Block.render`) takes a
certificate of direct reads (`Block.Program.Fits`), and its launch builder (`Block.source`) also
takes a certificate of a fresh output (`Block.Program.Owns`).

`Matmul/Staged.lean` writes the reproducible product this way, a `64 × 64` tile per block of 256
lanes:

- the staging lemma (`TorchLean.Kernel.Matmul.Staged.apply_blockWrites`) gives each shared slot of
  a round's `64 × 32` terms the value of the input read at its clamped address;
- the writes of a phase go to distinct slots
  (`TorchLean.Kernel.Matmul.Staged.disjointWrites_blockWrites`);
- every store is `kernelEntry` at its output index (`TorchLean.Kernel.Matmul.Staged.runBlock_eq`,
  `TorchLean.Kernel.Matmul.Staged.source_denotes`);
- its blocks store every entry exactly once (`TorchLean.Kernel.Matmul.Staged.owns`).

### Choosing a matrix-product kernel

`Matmul/Launch.lean` picks one of the three kernels (one thread per entry, tiled, staged) by shape
(`TorchLean.Kernel.Matmul.Variant.choose`) and returns it with its thread count, its output entries
and its inputs' extents (`TorchLean.Kernel.Matmul.launch`), which the native code checks before it
launches into an uninitialized output. `TorchLean.Kernel.Matmul.exists_source_of_launch_eq_ok` says
which of the three theorems gives the meaning of its text.

## Trust boundaries

The correctness theorems are about the emitted source text and its semantics. They say nothing
about NVIDIA's or AMD's compiler, physical memory, GPU execution or LibTorch. In particular:

- That `__syncthreads()` is a barrier of the whole block that makes the shared writes before it
  visible after it is the contract of CUDA and HIP, not proved.
- The device arithmetic of configured formats is tested against FloatLib and has no Lean proof.
- A table's device run (`Table.Of.runDevice`) is trusted like the other launches.
- A `Program` built by hand around a `Scalar` dictionary other than TorchLean's own has no proof
  of its device implementation.
- Native error recording and concurrent execution are external trust boundaries.

The runtime keeps borrowed inputs alive and reads the bounds record before returning an output,
except for the reproducible matrix product, whose reads are certified and whose launch skips the
error-record readback. It caches up to 1024 loaded modules per process, and at most 256 MiB of
their sources and machine code, or the newest module alone when it has more
([`csrc/libtorch/README.md`](../csrc/libtorch/README.md)).

## Related designs

TorchLean's einsum elaborator
([`TorchLean/Tensor/Einops/Elab/Einsum.lean`](../TorchLean/Tensor/Einops/Elab/Einsum.lean)) likewise
pairs a specialized computation with a proof that it agrees with the general executor. Related
embedded and functional compiler designs include
[Accelerate](https://www.acceleratehs.org/documentation/users-guide/language.html),
[Futhark](https://futhark-lang.org/publications/pldi17.pdf) and
[Dex](https://arxiv.org/abs/2104.05372). GPU compilation uses
[NVIDIA NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) and
[AMD hipRTC](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html).

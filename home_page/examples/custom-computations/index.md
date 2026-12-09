---
title: Custom Tensor Computations
---

TorchLean runs functions written in Lean directly on tensors. An elementwise scalar function, an
indexed program over several tensors, a structurally recursive function or a fold over an
inductive type runs on the CPU by evaluating the Lean definition, and on a GPU through a kernel
generated from that definition. Scalar and tensor functions, recursive ones included, can also be
recorded on the autograd tape, and indexed programs have derived gradient programs. At the end of
the page, `custom_op` turns a scalar formula into an operator like the built-in ones: one
declaration gives a layer and its gradient, plus a GPU kernel and (with one more import) a roundoff
bound where the formula allows them.

## Elementwise functions

```lean
import TorchLean.NN.Kernel.Function
import TorchLean.Tensor.Literal
open TorchLean

def square := fun (x : Float32) => x * x

def input : Tensor Float32 [3] :=
  Tensor.ofFn fun i => Float32.ofNat (i.val + 1)

#eval square.run input
-- [1.000000, 4.000000, 9.000000]
```

`run` maps the scalar function over the tensor and returns a tensor of the same shape, which
`#eval` prints directly. The CPU is the default device.

## GPU execution

The device is an argument of type `Backend.Device`, chosen at the call site. `.cuda` is an NVIDIA
GPU in a CUDA build and an AMD GPU in a ROCm build, since ROCm's torch presents AMD GPUs as `cuda`
devices:

```lean
def onCpu : IO (Tensor Float32 [3]) :=
  square.run input (device := .cpu)

def onGpu : IO (Tensor Float32 [3]) :=
  square.run input (device := .cuda)
```

`onGpu` needs a CUDA or ROCm build with a visible GPU (the [GPU
guide]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/GPU-Execution/' | relative_url }})
explains SDK setup). A scalar type or format that only the CPU supports runs on the CPU with a
diagnostic and keeps its precision. Unsupported source for a GPU-capable type, and an unavailable
device, are IO errors.

On the CPU, `run` evaluates the original function. For the GPU, a frontend recognizes scalar
arithmetic, comparisons, local bindings and conditionals, proves that the function agrees with a
typed kernel expression, and generates CUDA source. The native bridge compiles it with NVRTC
(NVIDIA's runtime CUDA compiler), or with hipRTC in a ROCm build. Model operations such as matrix
multiplication call LibTorch's ATen primitives instead.

## Conditionals

This activation keeps the nonnegative entries and squares them:

```lean
def positiveSquare := fun (x : Float32) =>
  if x < 0 then 0 else x * x

def signedInput : Tensor Float32 [3] := [-2, 1, 3]

#eval positiveSquare.run signedInput
-- [0.000000, 1.000000, 9.000000]

def activationOnGpu : IO (Tensor Float32 [3]) :=
  positiveSquare.run signedInput (device := .cuda)
```

Only the selected branch is evaluated, on the CPU and in the generated kernel alike.

## Parameters and binary maps

A parameter such as a slope is an ordinary argument of the Lean function:

```lean
def activate (slope : Float32) (xs : Tensor Float32 [3])
    (device : TorchLean.Backend.Device := .cpu) :
    IO (Tensor Float32 [3]) :=
  (fun x => if x < 0 then slope * x else x).run xs
    (device := device)

#eval activate 0.25 signedInput
-- [-0.500000, 1.000000, 3.000000]
```

With `device := .cuda`, `slope` enters the generated kernel. Captured scalars, unsigned indices and
Boolean switches are uniform across entries: we evaluate them on the CPU and embed them in the GPU
source, so changing one can require a new compilation (repeated calls with identical source reuse
the native cache). A parameter that changes every training step can instead be read from an
input tensor in an indexed program.

`zipWith` combines two tensors entry by entry:

```lean
def blend (weight : Float32)
    (left right : Tensor Float32 [3])
    (device : TorchLean.Backend.Device := .cpu) :
    IO (Tensor Float32 [3]) :=
  (fun x y => weight * x + (1 - weight) * y).zipWith
    left right (device := device)

#eval blend 0.25 input signedInput
-- [-1.250000, 1.250000, 3.000000]
```

Both inputs have the same shape, and so does the result: there is no implicit broadcasting or
truncation. A scalar `fun x y => ...` reads corresponding entries, while an indexed `Program`
(next section) can read other positions and inputs of different shapes. On the CPU, `zipWith`
supports the same FloatLib scalar formats as `run`, and on the GPU it also supports configured
binary arithmetic.

## Indexed programs

A `Kernel.Program` computes each output entry from its index and a reader over the inputs, which
are collected in a `TensorPack` that keeps each tensor's shape:

```lean
open Kernel
open scoped Kernel

def addInputs : Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (i : UInt64) => do
    let x ← read 0 i
    let y ← read 1 i
    pure (x + y))

def inputs : TensorPack Float32 [[3], [3]] :=
  .pair input input

#eval addInputs.run inputs [3]
-- [2.000000, 4.000000, 6.000000]
```

`read 0 i` and `read 1 i` read the two inputs at the flat index `i`, in row-major order with the
last axis changing fastest, and every read is bounds-checked. The output shape `[3]` is an argument
of `run`, and `device := .cuda` runs the same program on the GPU. Bounded folds keep the sequential
accumulation order of the source.

## Reductions

Here each output entry reads a whole row of a matrix:

```lean
def matrix : Tensor Float32 [2, 3] := [[1, 2, 3], [4, 5, 6]]

def rowSum (width : UInt64) : Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (row : UInt64) =>
    iterate (fun column acc => do
      let x ← read 0 (row * width + column)
      pure (acc + x)) width.toNat 0 0)

#eval (rowSum 3).run (.singleton matrix) [2]
-- [6.000000, 15.000000]

def rowsOnGpu : IO (Tensor Float32 [2]) :=
  (rowSum 3).run (.singleton matrix) [2] (device := .cuda)
```

`width` is both the row stride and the number of steps, so the same definition serves any width.
`iterate` applies the step `width` times, starting at column zero with accumulator zero, and the
output shape `[2]` gives one sum per row. A width of zero returns the initial zero without reading
the input.

Rows are computed independently, but within a row the additions follow the source order.
Floating-point addition is not associative, so a different reduction tree can change the result.
For ordinary reductions the tensor API is the usual choice, and there we can specify the reduction
order as well: `Tensor.sum` takes a left fold, a pairwise tree, blocks, strided running sums or any
composition of them, and the ordered-sum error bound covers each one ([Choosing a reduction
order]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }})).

## Iteration

A loop can also iterate a map. This program applies the logistic update `x ↦ rate * x * (1 - x)` to
each starting value:

```lean
def evolve (rate : Float32) (steps : UInt64) :
    Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32)
      (i : UInt64) => do
    let initial ← read 0 i
    iterate (fun _ x => pure (rate * x * (1 - x)))
      steps.toNat 0 initial)

def starts : Tensor Float32 [2] := [0.5, 0.25]

#eval (evolve 2 2).run (.singleton starts) [2]
-- [0.500000, 0.468750]
```

On the GPU each output entry is computed independently, while the updates of one entry run in
sequence. The rate and the number of steps are parameters, and zero steps return the starting
value. The same update can be written as an ordinary recursive function.

## Structural recursion

Here is `x ^ n` by recursion on `n`, with the scalar type left generic:

```lean
def power {α : Type} [One α] [Mul α] (x : α) : Nat → α
  | 0 => 1
  | n + 1 => power x n * x

def powers (depth : UInt64) (input : Tensor Float32 [3])
    (device : TorchLean.Backend.Device := .cpu) : IO (Tensor Float32 [3]) :=
  (fun x => power x depth.toNat).run input (device := device)

#eval powers 3 input
-- [1.000000, 8.000000, 27.000000]
```

With `device := .cuda` the same definition runs on the GPU: the frontend reads Lean's equations for
`power` at zero and at a successor, derives an ordered loop, and checks a proof that the loop agrees
with `power`. The generated program does not grow with the depth. Output entries run independently,
and the multiplications within one entry stay sequential.

The depth can be a literal below `2^64` or an unsigned runtime value converted with `.toNat`. An
indexed program can also compute it from the output index, so different entries can have different
depths. Since `power` is not tied to FP32, the same definition accepts FloatLib binary types.

Recursive tensor reads work the same way. Here is the row sum written recursively:

```lean
def sumPrefix (read : Reader Float32) (start : UInt64) : Nat → Except Error Float32
  | 0 => pure 0
  | n + 1 => do
      let previous ← sumPrefix read start n
      let x ← read 0 (start + n.toUInt64)
      pure (previous + x)

def recursiveRows (width : UInt64) : Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (row : UInt64) =>
    sumPrefix read (row * width) width.toNat)

#eval (recursiveRows 3).run (.singleton matrix) [2]
-- [6.000000, 15.000000]
```

Depth zero makes no reads. A failed read stops the recurrence (later steps can't mask it), and the
lowering proof covers those cases too. The additions stay in left-to-right order, which matters for
floating point.

The supported recursion keeps its parameters fixed and calls itself on the predecessor of its last
natural-number argument. Its step can use supported branches, reads and nested recurrences. For
nested recurrences, pass the inner bounds as `UInt64` parameters as well, because hard-coded inner
counts can make proof elaboration exceed Lean's normal budget. This path doesn't accept tree
recursion, changing recursive parameters or dynamically allocated recursive structures, and GPU
calls report unsupported source instead of silently moving to the CPU. Recursion over a tree is
written as a fold, described next.

## Folds over inductive types

For a recursive function over an inductive type of our own, we derive `Sig.Inductive` for the type
and pass the function to `Fold.of`:

```lean
import TorchLean.CUDA.Tree.Elab
import TorchLean.CUDA.Tree.Run
open TorchLean.Tree TorchLean.Kernel

inductive BTree where
  | leaf
  | node (l : BTree) (x : Float) (r : BTree)
  deriving Sig.Inductive

def BTree.sum : BTree → Float
  | .leaf => 0
  | .node l x r => l.sum + x + r.sum

def sumFold := Fold.of BTree.sum

def BTree.arena (t : BTree) : Arena Float :=
  Arena.encode (σ := BTree.sig) (T := fun _ => BTree) (s := 0) t

def small : BTree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval sumFold.eval (Reader.ofArrays #[]) small.arena
-- Except.ok 6.000000
```

`Arena.encode` stores the tree by levels, with the children of level `r` on level `r + 1`. The fold
computes the levels from the deepest up with one row kernel, and Lean's kernel checks the
certificate that `Fold.of` builds. `Fold.eval_encode` then shows that the fold computes the Lean
function on every tree with fewer than `2^64` nodes, and `Fold.run` launches the row kernel once
per level over an arena in device memory:

```lean
theorem sumFold_eval (t : BTree)
    (h : Sig.Inductive.count (σ := BTree.sig) (T := fun _ => BTree) (s := 0) t < UInt64.size) :
    sumFold.eval (Reader.ofArrays #[]) t.arena = .ok t.sum :=
  sumFold.eval_encode _ t h

def sumOnGpu : IO (Array (Except Error Float)) := do
  let arena ← Arena.upload BTree.sig small.arena
  sumFold.run arena #[]
```

`Fold.of` accepts functions of the forms `T → α`, `T → Except Error α` and
`Reader α → T → Except Error α`, for a type of one sort whose scalars are `Float`, `Float32` or a
configured binary format. A function it can't compile is rejected with a message that names the
term. Hylomorphisms expand, level by level on the GPU, the calls of a recursion that doesn't follow
a value, such as Fibonacci or a sum by halves. Unfolds build the arena of a tree in device memory,
where folds can run over it. The proofs cover the level schedule and the CUDA text of a row kernel
for the native formats. NVRTC (or hipRTC in a ROCm build), the launches, the bytes and the agreement
of the device arithmetic with Lean's are trusted, and the
[tree guide](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/CUDA/Tree/README.md) lists
the theorems.

We measured the examples of `TorchLeanExamples/Tree` with `tree_bench` on one A100, in
nanoseconds per row at 2^22 inner nodes (8,388,609 rows), on a shared machine with a load average
of 47 to 62 on its 96 cores. Each GPU number is the second of two runs, since the first compiles
the kernels:

| | Lean function | host schedule | GPU |
| --- | ---: | ---: | ---: |
| fold: sum of a tree | 27.8 | 674.4 | 0.1 |
| fold: a term of 2^22 operations | 38.0 | 704.9 | 0.2 |
| hylomorphism: sum by halves | 36.8 | 3,924.2 | 130.2 |
| hylomorphism: Fibonacci 33 | 13.0 | 2,318.8 | 1.4 |
| hylomorphism: midpoint rule | 66.1 | 4,955.1 | 1.3 |
| unfold: balanced tree of 2^22 entries | 39.3 | 4,451.4 | 62.9 |
| unfold: binomial tree of order 23 | 91.4 | 3,565.9 | 1.4 |

The GPU column of a fold runs over an arena already in device memory, and the upload costs 880 ns
per row. The sum by halves and the balanced tree pack their input on the host at every run, which
makes them slower on the GPU than the Lean function. A sum over an arena that an unfold leaves in
device memory takes 0.1 ns per row. Kernels also compute FloatLib's correctly rounded functions by
checked tables in formats of at most 20 bits. Over 2^20 values, `Table.Of.runDevice` computes `exp`
in binary16 at 221 ns per value, with the encoding, the transfers and the decoding included, while
FloatLib's `exp` takes 103 µs per value on the host in the same run.

## Number formats

`Float32` and `Float` use native binary32 and binary64 GPU arithmetic, and configured FloatLib
binary types select compatible hardware operations automatically. For wider and custom formats, we
represent each number with integer words and do the arithmetic on the GPU, which keeps digits that
FP64 would lose. Uploads and downloads carry the complete bit patterns, not approximate
native-float values.

Here is binary128 with the same API (the parameters choose 15 exponent bits and 112 fraction bits).
`toRat?` returns each finite result as an exact rational, so inspecting it loses none of the extra
digits:

```lean
abbrev Wide := FloatLib.Floats.ExecFloat.Binary 15 112
def squareWide := fun (x : Wide) => x * x
def wideInput : Tensor Wide [2] := [3, 5]

def wideOnGpu : IO (Tensor Wide [2]) :=
  squareWide.run wideInput (device := .cuda)

#eval do
  let output ← squareWide.run wideInput
  pure (FloatLib.Floats.ExecFloat.Binary.toRat? output[0],
    FloatLib.Floats.ExecFloat.Binary.toRat? output[1])
-- (some 9, some 25)
```

Binary16 (`ExecFloat.Binary 5 10`) and bfloat16 (`ExecFloat.Binary 8 7`) use native addition,
subtraction and multiplication on compatible GPUs, and configured IEEE binary32 and binary64 also
use native division. Half and bfloat16 division stay in software, as do FP8, custom biases and
non-IEEE encodings. The choice depends on the complete format and the operation, and the API is the
same either way. NaN handling preserves the configured payload rules, and separate products and sums
stay separate (no contraction into fused operations). Older GPUs keep software arithmetic when the
needed instructions aren't available.

For configured formats, the backend supports up to 30 exponent bits and 4096 fraction bits, with
round-to-nearest-even and gradual underflow. The format descriptor also selects IEEE,
finite-with-NaN, unsigned-zero or fully finite conventions, and exceptional values and overflow
follow that choice. Native selection doesn't guarantee a particular throughput. Decimal and posit
formats use the CPU fallback. LibTorch model buffers keep their native dtype (binary32, binary64,
binary16 or bfloat16), while arbitrary configured precision goes through the custom computation
path described on this page.

## What the proofs cover

The compiler's Lean proofs cover source evaluation and structured lowering, and the emitted-source
interpretation theorem covers native FP32/FP64 under arithmetic and input-buffer contracts.
Configured-format CUDA arithmetic is checked against FloatLib in the runtime regressions, but it
isn't kernel-verified. NVRTC (or hipRTC), foreign memory and actual GPU execution remain outside
those proofs. Source equivalence alone doesn't give an interval enclosure for an arbitrary indexed
body.

For derivatives, `Program.tangent` and `Program.gradient` derive tangent and gradient programs from
the body, which run like the program itself. `Expr.gradient_eq_adjoint` proves over the reals that
the gradient program computes the adjoint of the derivative wherever the evaluation is regular: no
division it reaches has a zero divisor, and no comparison has equal operands unless both are
constants.

## Differentiation

To get a gradient, we keep the definition and turn on recording at the call site:

```lean
def trainingInput : Tensor Float32 [3] := [1, 2, 3]
#eval do
  let result ← square.run trainingInput (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- [1.000000, 4.000000, 9.000000]
-- [2.000000, 4.000000, 6.000000]
```

A function can also take the whole tensor. Here the output is a scalar, so the forward result has
shape `[]`, and `Float32` needs no storage annotation:

```lean
def energy (x : Tensor Float32 [3]) : Float32 := Tensor.sum (x * x)

#eval do
  let result ← energy.run trainingInput (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- 14.000000
-- [2.000000, 4.000000, 6.000000]
```

A generic tensor definition states what the element type must provide:

```lean
def tensorSquare {α : Type} [Storage α] [Mul α]
    {s : Shape} (x : Tensor α s) : Tensor α s := x * x

#eval tensorSquare.run trainingInput
-- [1.000000, 4.000000, 9.000000]
```

`[Storage α]` says how a tensor stores elements of type `α` (it isn't a device setting). Concrete
types already provide it, so calls infer it, and the same generic square works with binary128 on
the CPU.

Shared `let` bindings stay shared on the tape. Recorded arithmetic, tensor sums, square, ReLU,
sigmoid, tanh and rank-two matrix products use the existing local VJP rules, as do the scalar
functions `Context.sigmoid`, `tanh`, `exp`, `log`, `sin`, `cos`, `abs` and `sqrt`. Captured tensors
are constants, not extra trainable inputs. For each recording the frontend adds a kernel-checked
theorem that the recorded program, run by the pure interpreter, computes the original function,
without reassociating operations. A scalar function that doesn't record at its input's shape is
recorded at shape `[]` and lifted to every entry, and no theorem covers that lift. An operation
whose instance computes something other than the recorded operator is an error. Requesting an
unsupported recording with `grad := true` is an elaboration error, although CPU forward-only calls
can still evaluate the original function. Division, direct negation, scalar conditionals and
fixed-parameter scalar recurrences can also be recorded, so the activation from earlier can be
differentiated:

```lean
#eval do
  let result ← positiveSquare.run signedInput (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- [0.000000, 1.000000, 9.000000]
-- [0.000000, 2.000000, 6.000000]

def activationGradientOnGpu :=
  positiveSquare.run signedInput (device := .cuda) (grad := true)
```

Only the selected branch is recorded, so an unused branch can't introduce an invalid division or
gradient. On the GPU, each scalar branch decision synchronizes to Lean, while the arithmetic and
backward operations of the selected branch stay on the GPU. The returned gradient is the gradient
along the selected path. It makes no claim of differentiability at a branch boundary.

The recursive `power` can be recorded too:

```lean
#eval do
  let result ← (fun (x : Float32) => power x 3).run trainingInput (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- [1.000000, 8.000000, 27.000000]
-- [3.000000, 12.000000, 27.000000]
```

Each recursive step adds ordinary operations to the tape, and backward visits them in reverse. A
recording keeps the intermediate values and launches operations per step, whereas the forward-only
GPU call can use one compiled loop. The step count must not depend on the input being
differentiated. The recorder also accepts shape-polymorphic tensor recurrences built from the same
operations, and their values and gradients keep the tensor's shape and scalar type.

Backward consumes the tape, even when it fails. For tensor outputs the default seed is all ones
(the derivative of their sum). `result.backward seed` supplies other output gradients, and
`result.close` releases a recording without running backward. These checks don't verify foreign GPU
instructions or make rounded arithmetic a smooth real function. Analytic correctness comes from the
existing derivative laws.

On the GPU, the tape keeps the input's number format: `Float32` records in binary32, `Float` in
binary64, and configured binary types keep their complete words. A binary128 gradient works the
same way:

```lean
def wideGradientOnGpu := squareWide.run wideInput (device := .cuda) (grad := true)
```

Configured GPU recording supports addition, subtraction, multiplication, division, negation and the
reshapes, slices and concatenations used by scalar traversal, and the same tape accumulates
gradients in that format. This doesn't make the rest of LibTorch's native operator catalogue or
native optimizer checkpoints available for binary128, and an unsupported operation asks for the
CPU. Decimal, posit, integer and other CPU-only forward types likewise fall back to the CPU, with a
report, when `.cuda` is requested, but an unavailable GPU, a failed compilation or an invalid read
is an error, not a fallback. Running on the CPU doesn't give Boolean or integer computations an
analytic derivative.

For graphs with custom kernels, the resident CUDA runner (`TorchLean.IR.Graph.runBuffers`) runs each
operator through its entry in `LibTorch.OpKernel.ofOp`, on buffers of its payload's scalar type:
binary32 for `Float32`, binary64 for `Float`, or the packed words of a configured binary format.
Its input buffers and custom programs must be in that format.

## Custom operators {#define-your-own-operator}

`custom_op` takes a formula on one scalar and declares, from that one declaration, an operator like
the built-in ones: a layer for models, a GPU kernel, a gradient and an IR operator that saved graphs
can name.

```lean
import TorchLean.NN.CustomOp
open TorchLean

custom_op softsign (x : α) : α := x / (1 + Algebraic.abs x)

custom_op gate (x y : α) : α := x * y + x
where
  derivative x := y + 1
  derivative y := x

#eval softsign.run signedInput
-- [-0.666667, 0.500000, 0.750000]

#eval gate.zipWith input signedInput
-- [-1.000000, 4.000000, 12.000000]

#eval do
  let result ← softsign.run signedInput (grad := true)
  IO.println (← result.backward)
-- [0.111111, 0.250000, 0.062500]
```

The command adds `{α : Type} [Context α]` to the formula, so `softsign` is one definition at every
scalar: real numbers in proofs, `Float32` and `Float` natively, and the FloatLib formats bit for
bit. The lines after `where` give gate's derivatives in `x` and `y`. In the current namespace the
command also declares:

| Declaration | Contents |
| --- | --- |
| `softsign.apply`, `gate.apply` | The operator on the references of an `Ops` program, recorded on the tape as the operators of its body. With declared derivatives the value is still the formula's, bit for bit, and an output gradient `g` sends `gate.derivative_x x y * g` to `x` and `gate.derivative_y x y * g` to `y`. Nothing checks the derivatives against the formula. |
| `softsign.layer`, `gate.layer first second` | Layers for `nn.Sequential![...]`. The second combines the outputs of two branches. |
| `gate.derivative_x`, `gate.derivative_y` | The declared derivatives, at every scalar. One argument gives `f.derivative`, and `f.vjp`, the same rule as a `VJPOp`. |
| `gate.kernel α` | The GPU program with its proof (`Kernel.Elementwise`) and its derived gradient and tangent kernels, or the reason there is none. `Kernel.Expr.map_gradient_eq_adjoint` proves over the reals that the gradient kernel computes the adjoint of the derivative wherever the program's real reading is regular (no zero divisor, no tie in a comparison). |
| `gate.op scalar s`, `gate.register env scalar s kernel` | The IR operator `Op.custom` and the environment that runs it by the program of a certified kernel, for graphs written by hand and for saved graphs loaded by `Artifact.load` or `FlowArtifact.load` with that environment. A recorded graph holds the operators of the body. |
| `softsign.mixedError` | The `roundoff` bound in every IEEE format, registered for the analysis, in a file that imports `TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp`. |

The layers go into a model like any other:

```lean
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![gate.layer (nn.linear 2 8) (nn.linear 2 8), softsign.layer, nn.linear 8 1]
```

`scripts/lake.sh exe torchlean quickstart_custom_ops` prints softsign and its gradient from the
tape, then trains this model for 60 steps of Adam on the target `x₁ x₂ + 0.5 x₁` at 25 grid points,
each step over all of them:

```text
== Quickstart: custom operators (device=cpu, seed=0, steps=60) ==
softsign x  = [-0.666667, -0.333333, 0.333333, 0.666667]
softsign' x = [0.111111, 0.444444, 0.444444, 0.111111]
gate x y    = [-4.000000, 0.000000, 0.750000, 2.000000]
target(heldout)    = [-0.062500]
untrained(heldout) = [0.115884]
dataset size = 25
mean_loss(before training) = 0.088586
step 20: loss=0.005715
step 40: loss=0.002069
step 60: loss=0.000926
mean_loss(after training) = 0.000877
steps=60 arithmetic=native scalar=Float32 loss=0.088586 -> 0.000877
trained(heldout) = [-0.079997]
```

Built with `-Kcuda=true` and run with `--device cuda`, it prints the same numbers. There
`gate.zipWith` runs as the generated GPU kernel. The kernel language has `+`, `-`, `*`, `/`,
negation, `fma`, comparisons and `if`, but no `abs`, so softsign has no kernel. `softsign.run`
with `grad := true` records it on the GPU tape instead, and the model trains there too.

A formula of one argument can also prove its derivative, after `where`:

```lean
custom_op cube (x : α) : α := x * x * x
where
  derivative x := 3 * x * x
  hasDerivAt := fun x =>
    have h := hasDerivAt_id' x
    ((h.fun_mul h).fun_mul h).congr_deriv
      (by show _ = 3 * x * x; ring)

#eval do
  let result ← cube.run signedInput (grad := true)
  IO.println (← result.backward)
-- [12.000000, 3.000000, 27.000000]
```

That adds `cube.hasDerivAt`, the theorem
`∀ x : ℝ, HasDerivAt (cube (α := ℝ)) (cube.derivative x) x`, and `cube.adjoint`, the
`Tape.AdjointOp` at `ℝ` whose tangent is `dx ↦ cube.derivative x * dx`. The proof needs
`Mathlib.Analysis.Calculus.Deriv.Mul`. A formula with no derivative at some point, such as
`Algebraic.abs x` at `0`, has no such proof.

With `TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp` imported, the same `custom_op softsign`
declares `softsign.mixedError`. For finite `x` whose `1 + |x|` and result don't overflow, it states
that `softsign x` is finite and within relative error `(1 + u) * u / (1 - u) + u` of
`x / (1 + |x|)`, plus the format's underflow error, where `u` is its unit roundoff.

When a part doesn't support the formula, the command leaves it out and explains why in an
information message that starts with `custom_op: no`. The GPU kernel is always declared, as a value
that holds either the program or the reason there is none. Take
`custom_op swish (x : α) : α := x * Context.sigmoid x`: it records on the tape, but the kernel
language has no sigmoid, so `swish.kernel Float32` holds an error and
`swish.run x (device := .cuda)` fails with it. A body that branches on its argument, as
`if x < 0 then x / (1 - x) else x / (1 + x)` does, records on one scalar and runs entry by entry,
which the command reports. On the GPU each entry's branch synchronizes to Lean.

## Background and related work

Lean lets the computation and its mathematical specification share definitions, and we can reuse
[mathlib](https://leanprover-community.github.io/mathlib-overview.html) instead of rebuilding the
mathematics behind each model. Lean's
[tactics](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/) help
construct proofs, which its kernel checks, and FloatLib supplies executable arithmetic and
numerical theorems. A working example and the mathematical questions it raises can stay in one
language.

The design draws on functional array languages such as
[Accelerate](https://www.acceleratehs.org/), [Futhark](https://futhark-lang.org/) and
[Dex](https://arxiv.org/abs/2104.05372), and on [Bend](https://github.com/bendlang/bend). The scope
is narrower than a general GPU language: we compile the tensor computations shown here, not
arbitrary Lean programs.

Bend also has laws and checked proofs. Its [implementation
notes](https://github.com/bendlang/bend/blob/main/WONTFIX.txt) describe native F32 operations as
axioms, whereas FloatLib gives us an existing theory of rounded arithmetic to reason with. That
doesn't establish a speed advantage over Bend, and it doesn't verify our native GPU execution.

## Source and API

The guide build checks the examples on this page in the [Custom Tensor
Computations]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Custom-Tensor-Computations/' | relative_url }})
chapter, and the `quickstart_custom_ops` example trains the model of the custom-operator section.
For the API, see
[`custom_op`]({{ '/docs/TorchLean/NN/CustomOp.html' | relative_url }}),
[`Function.run`]({{ '/docs/TorchLean/NN/Kernel/Function.html#Function.run' | relative_url }}) and
[`Program.run`]({{ '/docs/TorchLean/NN/Kernel/Tensor.html#TorchLean.Kernel.Program.run' | relative_url }}).

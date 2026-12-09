import VersoManual
import TorchLean.NN.Kernel.Function
import TorchLean.NN.LibTorch.Graph
import TorchLean.NN.Sequential.Training
import TorchLean.NN.Trainer.Session
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.Tactic.Autograd
import TorchLeanBlueprint.Roles
import TorchLean.NN.Session.Random
import TorchLean.CUDA.Tree.Elab
import TorchLean.CUDA.Tree.Run
import TorchLean.NN.CustomOp
import TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp
import Mathlib.Analysis.Calculus.Deriv.Mul

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: custom tensor computations on the tape. -/

#doc (Manual) "Custom Tensor Computations" =>
%%%
tag := "custom-computations"
file := "Custom-Tensor-Computations"
%%%

```lean -show
namespace Tutorial.CustomComputations
```

The custom computation interface turns ordinary Lean functions into tensor computations that run
on the CPU or a GPU and that the tape can differentiate. It covers the cases the registered
operators don't: a modified activation, several elementwise steps fused into one kernel, or reads
from a small neighborhood of a tensor. There are five forms. A scalar function becomes an
elementwise operation, a function of a whole tensor becomes a recorded tape program, an indexed
`Kernel.Program` reads several tensors at computed positions, a recursive function over an
inductive type becomes a fold over a leveled arena, and `custom_op` declares a new operator with
its derivative, layer, GPU kernel, IR operator and roundoff bound.

For the GPU, the frontend recognizes the supported scalar arithmetic during elaboration and builds
a typed kernel expression together with a proof that the expression evaluates to the function as
written. At run time the native bridge renders CUDA or HIP source from it and compiles it with
NVRTC on NVIDIA GPUs or hipRTC on AMD GPUs, so no separate kernel source file is written by hand.
The proofs end at the emitted source: the runtime compiler and the device are outside them.

The simplest case squares the entries of `[1, 2, 3]`:

```lean (name := customSquare)
def square := fun (x : Float32) => x * x

def input : Tensor Float32 [3] :=
  Tensor.ofFn fun i => Float32.ofNat (i.val + 1)

#eval square.run input
```

```leanOutput customSquare (whitespace := lax)
[1.000000, 4.000000, 9.000000]
```

The CPU is the default device. The result is a `Tensor Float32 [3]`, like the input, so `#eval`
prints it with no list conversion or native-buffer unpacking.

# Devices

The device is an argument of `run`:

```lean
def onCpu : IO (Tensor Float32 [3]) :=
  square.run input (device := cpu)

def onGpu : IO (Tensor Float32 [3]) :=
  square.run input (device := cuda)
```

Both definitions elaborate when the guide builds, but only CPU examples are evaluated here: running
`onGpu` needs a CUDA or ROCm build of LibTorch and a visible GPU, as {ref "gpu-and-cuda"}[GPU
Execution] describes. A scalar type or format that only the CPU supports runs on the CPU with a
diagnostic, without converting its values to a narrower type. An unavailable GPU, or a function
the GPU frontend doesn't support at a GPU-capable type, is an IO error.

On the CPU, `run` applies the original Lean function to each entry. On the GPU, the frontend
accepts scalar arithmetic, comparisons, local bindings and conditionals. Ordinary model operations
such as matrix multiplication keep using LibTorch's ATen primitives on the GPU and the
corresponding Lean runtime operations on the CPU. Supported arithmetic can be recorded for
differentiation at the call site, as in the next section, but an arbitrary indexed body gets no
backward rule from source equivalence alone.

# Recording Gradients

With `grad := true`, `run` records each multiplication of `square` on the tape. Backward uses an
all-ones output seed by default, so this call differentiates the sum of the three squared entries:

```lean (name := customAutograd)
#eval do
  let result ← square.run input (grad := true)
  IO.println result.value
  IO.println (← result.backward)
```

```leanOutput customAutograd (whitespace := lax)
[1.000000, 4.000000, 9.000000]
[2.000000, 4.000000, 6.000000]
```

The recorder also accepts a function of the whole tensor. `energy` sums the three squared
entries:

```lean (name := customEnergy)
def energy (x : Tensor Float32 [3]) : Float32 :=
  Tensor.sum (x * x)

#eval do
  let result ← energy.run input (grad := true)
  IO.println result.value
  IO.println (← result.backward)
```

```leanOutput customEnergy (whitespace := lax)
14.000000
[2.000000, 4.000000, 6.000000]
```

A concrete element type supplies its storage instance automatically. A generic definition states
its requirements on the element type, and the call infers them from the input:

```lean (name := customTensorSquare)
def tensorSquare {α : Type} [Storage α] [Mul α]
    {s : Shape} (x : Tensor α s) : Tensor α s := x * x

#eval tensorSquare.run input
```

```leanOutput customTensorSquare (whitespace := lax)
[1.000000, 4.000000, 9.000000]
```

The recorder uses the existing arithmetic, tensor sums, square, ReLU, sigmoid, tanh and rank-two
matrix products, with their VJP rules (a VJP maps an output gradient to gradients of the inputs).
Division and direct negation go through the same interface. For each recording, the frontend adds a
kernel-checked theorem that the recorded program, run by the pure interpreter, computes the
function. An operation is recorded only when it computes what the recorded operator computes in the
element type's context, instance included, so an `x * y` whose `Mul` instance means something else
is an error rather than a wrong gradient. The theorem covers the pure interpreter, not the eager
tape or a GPU kernel. When a scalar function doesn't record at its input's shape, `run` records it
at shape `[]` and lifts it to every entry, and no theorem covers that lift.

There is no separate custom-gradient tape. Captured tensors are constants, and backward
differentiates with respect to the supplied input. A conditional on a scalar that depends on the
input records only the chosen branch. A scalar recurrence with fixed parameters records each step,
and its step count must not depend on differentiable inputs.

Backward consumes the recording, even when it fails. The default all-ones seed gives the
derivative of the sum of the output entries; `result.backward seed` supplies other output
gradients, and `result.close` releases a recording whose backward isn't needed. A function that
can't be recorded is an elaboration error when `grad := true` is written in the source, and an IO
error when `grad` is known only at run time. Forward-only calls on the CPU evaluate the original
function.

The element type of a recording can be a parameter too. On the GPU, the tape keeps binary32 for
`Float32`, binary64 for `Float`, and complete words for configured binary formats, binary128
included. Recording in a configured format supports addition, subtraction, multiplication,
division, negation and the structural operations of scalar traversal. Other native model operations
and native optimizer checkpoints are limited to their native dtypes, and an unsupported operation
fails with a message to use the CPU.

The real derivative can be checked separately with the `autograd` proof tactic:

```lean
example (x : ℝ) :
    HasDerivAt (fun x : ℝ => x * x) (2 * x) x := by
  autograd
```

This is a statement about the real function. It says nothing about finite-precision arithmetic
or about the GPU instructions that execute it.

# Conditionals

This activation maps negative entries to zero and squares the others:

```lean (name := customPositiveSquare)
def positiveSquare := fun (x : Float32) =>
  if x < 0 then 0 else x * x

def signedInput : Tensor Float32 [3] := [-2, 1, 3]

#eval positiveSquare.run signedInput
```

```leanOutput customPositiveSquare (whitespace := lax)
[0.000000, 1.000000, 9.000000]
```

The conditional is part of the scalar function rather than a separate tensor operation, and the
GPU frontend accepts it:

```lean
def activationOnGpu : IO (Tensor Float32 [3]) :=
  positiveSquare.run signedInput (device := cuda)
```

Only the chosen branch is evaluated, which matters when the other branch contains a division or
another operation that shouldn't run for that input.

Recording the same conditional gives the gradient of the selected branch:

```lean (name := customBranchGradient)
#eval do
  let result ← positiveSquare.run signedInput (grad := true)
  IO.println result.value
  IO.println (← result.backward)

def activationGradientOnGpu :=
  positiveSquare.run signedInput
    (device := cuda) (grad := true)
```

```leanOutput customBranchGradient (whitespace := lax)
[0.000000, 1.000000, 9.000000]
[0.000000, 2.000000, 6.000000]
```

On the GPU, each scalar branch decision copies the current value back to Lean, while the chosen
branch's arithmetic and backward operations stay on the device. Recording a branch is therefore
more expensive than the forward-only compiled conditional, especially for a large tensor. The
gradient follows the selected path, so at a branch boundary it need not be a mathematical
derivative.

# Parameters and Binary Functions

A runtime parameter, here the slope for negative entries, avoids defining a new function for every
value:

```lean (name := customParameter)
def activate (slope : Float32) (xs : Tensor Float32 [3])
    (device : Backend.Device := cpu) :
    IO (Tensor Float32 [3]) :=
  (fun x => if x < 0 then slope * x else x).run xs
    (device := device)

#eval activate 0.25 signedInput
```

```leanOutput customParameter (whitespace := lax)
[-0.500000, 1.000000, 3.000000]
```

The same call accepts `device := cuda`. Captured scalars, unsigned indices and Boolean switches
are shared by every output entry, so they are evaluated on the CPU and embedded in the GPU source.
Changing one can require a recompilation by the runtime compiler (identical source reuses the native
cache). For parameters that change often, an indexed program can read them from input tensors
instead.

For a function of two scalars, `zipWith` combines corresponding entries of two tensors:

```lean (name := customZip)
def blend (weight : Float32)
    (left right : Tensor Float32 [3])
    (device : Backend.Device := cpu) :
    IO (Tensor Float32 [3]) :=
  (fun x y => weight * x + (1 - weight) * y).zipWith
    left right (device := device)

#eval blend 0.25 input signedInput
```

```leanOutput customZip (whitespace := lax)
[-1.250000, 1.250000, 3.000000]
```

The inputs and the result share one shape, so a mismatch is a type error, with no implicit
broadcasting or truncation. On the CPU, `zipWith` accepts the same scalar formats as `run`, and on
the GPU it also accepts configured binary formats, choosing native or software arithmetic
automatically. Indexed programs, below, read other positions and tensors of different shapes.

# Precision

The scalar annotation selects the format: `Float32` is binary32 and `Float` is binary64, and the GPU
frontend supports both. A configured FloatLib binary format uses compatible native operations where
they exist. Otherwise each number is represented by integer words and the arithmetic runs in
software on the GPU, without narrowing wide values through binary64. Binary32 and binary64 use
native arithmetic. Binary16 and bfloat16 addition, subtraction and multiplication use native
instructions on compatible devices, while their division and all custom formats use software
arithmetic; the full format, bias and encoding included, determines the choice. NaN payload rules
and the separate rounding of products and sums are preserved; runtime regressions check this on the
device, and no Lean proof covers it. The software arithmetic supports up to 30 exponent bits and
4096 fraction bits, and the format descriptor selects IEEE, finite-with-NaN, unsigned-zero or fully
finite conventions. Decimal and posit formats run on the CPU only.

Binary128 has 15 exponent bits and 112 fraction bits:

```lean (name := customWide)
abbrev Wide := FloatLib.Floats.ExecFloat.Binary 15 112

def squareWide := fun (x : Wide) => x * x
def wideInput : Tensor Wide [2] := [3, 5]

def wideOnGpu : IO (Tensor Wide [2]) :=
  squareWide.run wideInput (device := cuda)

#eval do
  let output ← squareWide.run wideInput
  pure (FloatLib.Floats.ExecFloat.Binary.toRat? output[0],
    FloatLib.Floats.ExecFloat.Binary.toRat? output[1])
```

```leanOutput customWide (whitespace := lax)
(some 9, some 25)
```

The finite results are read as exact rationals rather than converted through a narrower native
float; the tensor itself stores `Wide` values. The printed output comes from a CPU run, and
`wideOnGpu` runs software binary128 arithmetic on the GPU. Binary16, bfloat16, FP8 and custom
widths use the same API, with native operations only where compatible. This precision support
applies to custom computations. The LibTorch model runner keeps native binary32, binary64, binary16
or bfloat16 buffers.

Recording works the same way and keeps the complete words for the gradients:

```lean (name := customWideGradient)
def wideGradientOnGpu :=
  squareWide.run wideInput (device := cuda) (grad := true)

#eval do
  let result ← squareWide.run wideInput (grad := true)
  let gradient ← result.backward
  pure (FloatLib.Floats.ExecFloat.Binary.toRat? gradient[0],
    FloatLib.Floats.ExecFloat.Binary.toRat? gradient[1])
```

```leanOutput customWideGradient (whitespace := lax)
(some 6, some 10)
```

# Indexed Programs

An indexed computation is a `Kernel.Program`, a function from a reader and an output index to a
scalar, and its inputs travel in a `TensorPack` that keeps each tensor's shape. This program reads
the same flat index from two tensors and adds the entries:

```lean (name := customIndexed)
open Kernel

def addInputs : Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (i : UInt64) => do
    let x ← read 0 i
    let y ← read 1 i
    pure (x + y))

def inputs : TensorPack Float32 [[3], [3]] :=
  .pair input input

#eval addInputs.run inputs [3]
```

```leanOutput customIndexed (whitespace := lax)
[2.000000, 4.000000, 6.000000]
```

In each read, the operand number selects an input tensor, and the index addresses its entries in
row-major order (the last axis varies fastest). Reads check both bounds and return an error if
either is out of range. The second argument of `run` is the output shape, here `[3]`, and
`device := cuda` runs the same program on the GPU.

# Sequential Folds

An elementwise function sees only its own entry, so a row sum needs several indexed reads. The
input has two rows and three columns:

```lean (name := customRowSum)
def matrix : Tensor Float32 [2, 3] := [[1, 2, 3], [4, 5, 6]]

def rowSum (width : UInt64) : Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (row : UInt64) =>
    iterate (fun column acc => do
      let x ← read 0 (row * width + column)
      pure (acc + x)) width.toNat 0 0)

#eval (rowSum 3).run (.singleton matrix) [2]
```

```leanOutput customRowSum (whitespace := lax)
[6.000000, 15.000000]
```

`row * width + column` locates an entry of the flattened input. `iterate` takes a step function,
the number of steps, the starting index and the initial accumulator; here it visits columns 0, 1
and 2 from a sum of zero, and the output shape `[2]` gives one result per row. The width is
both the stride and the number of steps.

```lean
def rowsOnGpu : IO (Tensor Float32 [2]) :=
  (rowSum 3).run (.singleton matrix) [2]
    (device := cuda)
```

Output rows can run independently, but the additions within a row keep the written order.
Floating-point addition isn't associative, so replacing the loop with a different reduction tree
could change the result, and this API never makes that replacement. For ordinary tensor reductions,
the tensor API is the better choice: the model runtime then uses its CPU implementation or LibTorch
on the GPU.

# Bounded Loops

A bounded loop can evolve each entry independently. This program applies the logistic update
`x ↦ rate * x * (1 - x)` with a runtime rate and step count:

```lean (name := customEvolution)
def evolve (rate : Float32) (steps : UInt64) :
    Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32)
      (i : UInt64) => do
    let initial ← read 0 i
    iterate (fun _ x => pure (rate * x * (1 - x)))
      steps.toNat 0 initial)

def starts : Tensor Float32 [2] := [0.5, 0.25]

#eval (evolve 2 2).run (.singleton starts) [2]
```

```leanOutput customEvolution (whitespace := lax)
[0.500000, 0.468750]
```

On the GPU, output entries run independently, and the updates of each entry stay sequential. With
zero steps the result is the starting value.

# Recursion on Natural Numbers

A bounded recurrence can also be written as ordinary structural recursion. `power` multiplies by
its input once per step and is generic in the scalar type:

```lean (name := customRecursivePower)
def power {α : Type} [One α] [Mul α] (x : α) : Nat → α
  | 0 => 1
  | n + 1 => power x n * x

def powers (depth : UInt64) (input : Tensor Float32 [3])
    (device : Backend.Device := cpu) :
    IO (Tensor Float32 [3]) :=
  (fun x => power x depth.toNat).run input
    (device := device)

#eval powers 3 input
```

```leanOutput customRecursivePower (whitespace := lax)
[1.000000, 8.000000, 27.000000]
```

The GPU runs the same definition:

```lean
def powersOnGpu : IO (Tensor Float32 [3]) :=
  powers 3 input (device := cuda)

def widePowersOnGpu : IO (Tensor Wide [2]) :=
  (fun (x : Wide) => power x 3).run wideInput
    (device := cuda)
```

The frontend derives a loop from Lean's generated zero and successor equations and proves that it
agrees with the recursive function, so a larger depth doesn't unroll a larger program. Each output
entry has its own sequential recurrence. The depth can be a literal below `2^64`, a captured
`UInt64.toNat`, or an unsigned expression in the output index. The scalar annotation selects the
precision, configured binary formats included.

The recurrence can be recorded on the tape:

```lean (name := customRecursiveGradient)
#eval do
  let cube := fun (x : Float32) => power x 3
  let result ← cube.run input (grad := true)
  IO.println result.value
  IO.println (← result.backward)
```

```leanOutput customRecursiveGradient (whitespace := lax)
[1.000000, 8.000000, 27.000000]
[3.000000, 12.000000, 27.000000]
```

Each step adds ordinary tape operations, and backward visits them in reverse with the same scalar
format and accumulation schedule. Recording keeps the intermediate values and launches operations
step by step; it doesn't fuse the recurrence into the forward-only GPU loop. The step count must not
depend on the input being differentiated. Shape-polymorphic tensor recurrences use the same
recorder, which keeps the input's shape and scalar type through the forward values and gradients.

The row sum can be written recursively as well:

```lean (name := customRecursiveRead)
def sumPrefix (read : Reader Float32) (start : UInt64) :
    Nat → Except Error Float32
  | 0 => pure 0
  | n + 1 => do
      let previous ← sumPrefix read start n
      let x ← read 0 (start + n.toUInt64)
      pure (previous + x)

def recursiveRows (width : UInt64) :
    Kernel.Program Float32 :=
  Program.of (fun (read : Reader Float32) (row : UInt64) =>
    sumPrefix read (row * width) width.toNat)

#eval (recursiveRows 3).run
  (.singleton matrix) [2]
```

```leanOutput customRecursiveRead (whitespace := lax)
[6.000000, 15.000000]
```

```lean
def recursiveRowsOnGpu : IO (Tensor Float32 [2]) :=
  (recursiveRows 3).run (.singleton matrix) [2]
    (device := cuda)
```

At depth zero there are no reads, and a failed read stops the recurrence as it does in the
original definition. `iterate_eq_recurrence` proves the correspondence without any algebraic law
of the scalars, since the multiplications and additions are not reassociated.

This form requires fixed parameters and recursive calls on the predecessor of the last
natural-number argument. Step bodies can contain branches, reads and nested recurrences, but this
is not general tree recursion or recursion over dynamically allocated structures; the next section
handles trees. `Program.tangent` and `Program.gradient` derive the tangent and gradient programs of
an indexed `Program`, and they run like the program itself (the scalar recorder above is a separate
route through the tape). Unsupported GPU source is rejected rather than run on the CPU. For nested
recurrences, pass the inner bounds as `UInt64` parameters too, because hard-coded inner counts can
exceed Lean's default elaboration budget for the proofs.

# Recursion over Inductive Types

For a recursive function over a user-defined inductive type, derive `Sig.Inductive` for the type
and pass the function to `Fold.of`:

```lean (name := customTreeSum)
open Tree

inductive BTree where
  | leaf
  | node (l : BTree) (x : Float) (r : BTree)
  deriving Sig.Inductive

def BTree.sum : BTree → Float
  | .leaf => 0
  | .node l x r => l.sum + x + r.sum

def sumFold := Fold.of BTree.sum

def BTree.arena (t : BTree) : Arena Float :=
  Arena.encode (σ := BTree.sig) (T := fun _ => BTree)
    (s := 0) t

def small : BTree :=
  .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval sumFold.eval (Reader.ofArrays #[]) small.arena
```

```leanOutput customTreeSum (whitespace := lax)
Except.ok 6.000000
```

`Arena.encode` stores the tree by levels, with the children of level `r` on level `r + 1`. The
fold computes the levels from the deepest up with one row kernel, and Lean's kernel checks the
certificate that `Fold.of` builds. `Fold.eval_encode` then shows that the fold computes the Lean
function on every tree with fewer than `2^64` nodes:

```lean (name := customTreeProof)
theorem sumFold_eval (t : BTree)
    (h : Sig.Inductive.count (σ := BTree.sig)
      (T := fun _ => BTree) (s := 0) t < UInt64.size) :
    sumFold.eval (Reader.ofArrays #[]) t.arena =
      .ok t.sum :=
  sumFold.eval_encode _ t h

#print axioms sumFold_eval
```

```leanOutput customTreeProof (whitespace := lax)
'Tutorial.CustomComputations.sumFold_eval' depends on axioms:
  [propext, Classical.choice, Quot.sound]
```

`Arena.upload` copies the arena to device memory, and `Fold.run` launches the row kernel once per
level:

```lean
def sumOnGpu : IO (Array (Except Error Float)) := do
  let arena ← Arena.upload BTree.sig small.arena
  sumFold.run arena #[]
```

`Fold.of` accepts functions of the forms `T → α`, `T → Except Error α` and
`Reader α → T → Except Error α`, for a single-sorted type whose scalars are `Float`, `Float32` or a
configured binary format, and it rejects a function it can't compile with a message naming the
term. Hylomorphisms expand, level by level on the GPU, the calls of a recursion that doesn't follow
a value, such as Fibonacci or a sum by halves. Unfolds build the arena of a tree in device memory,
where folds then run over it. The proofs cover the level schedule and the CUDA text of a row kernel
for the native formats; the runtime compiler and the execution on the device stay outside them.

# Custom Operators

`custom_op` declares an operator from its formula on one scalar. The formula becomes a function at
every scalar type with a `Context`, exact at `ℝ` and bit for bit in the FloatLib formats, and the
command adds its tape recording, a layer, its GPU kernel, an IR operator and, with
`TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp` imported, its roundoff bound:

```lean (name := customOpRun)
custom_op softsign (x : α) : α := x / (1 + Algebraic.abs x)

#eval softsign.run signedInput
```

```leanOutput customOpRun (whitespace := lax)
[-0.666667, 0.500000, 0.750000]
```

Derivatives after `where` give the gradient the tape sends to each argument. The value is still
the formula's, bit for bit, and nothing checks the supplied derivatives against it:

```lean (name := customOpGate)
custom_op gate (x y : α) : α := x * y + x
where
  derivative x := y + 1
  derivative y := x

#eval gate.zipWith input signedInput
```

```leanOutput customOpGate (whitespace := lax)
[-1.000000, 4.000000, 12.000000]
```

Without supplied derivatives, the gradient is the chain rule over the operators the body
records:

```lean (name := customOpGradient)
#eval do
  let result ← softsign.run signedInput (grad := true)
  IO.println (← result.backward)
```

```leanOutput customOpGradient (whitespace := lax)
[0.111111, 0.250000, 0.062500]
```

The generated layers compose with the other layers of a model:

```lean
def customOpModel :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    gate.layer (nn.linear 2 8) (nn.linear 2 8),
    softsign.layer,
    nn.linear 8 1]
```

For an operator of one argument, a proof that the supplied derivative is the real derivative
adds `cube.hasDerivAt` and `cube.adjoint`, the tape certificate whose tangent is
`dx ↦ cube.derivative x * dx`:

```lean (name := customOpCube)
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
```

```leanOutput customOpCube (whitespace := lax)
[12.000000, 3.000000, 27.000000]
```

The kernel language has `+`, `-`, `*`, `/`, negation, `fma`, comparisons and `if`. A formula
that uses `abs`, `exp` or `sigmoid` has no kernel, and its `kernel` field holds the reason:

```lean (name := customOpKernels)
custom_op swish (x : α) : α := x * Context.sigmoid x

#eval [(gate.kernel Float32).isOk,
  (swish.kernel Float32).isOk]
```

```leanOutput customOpKernels (whitespace := lax)
[true, false]
```

The roundoff bound states that, for finite inputs and no overflow, the result is finite and
within the formula's mixed error of its real value, in every IEEE format:

```lean
#check @softsign.mixedError
```

{src "TorchLean/NN/CustomOp.lean"}[`CustomOp.lean`] lists every declaration and option.

# Proofs and Trust Boundaries

A custom computation and the theorems about it share one Lean definition.
[Mathlib](https://leanprover-community.github.io/mathlib-overview.html) supplies the calculus and
linear-algebra results, Lean's
[tactics](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/) construct
proof terms that its kernel checks, and FloatLib supplies executable arithmetic with laws and error
bounds for it. This doesn't make every Lean program fast or every computation proved; it makes the
same definitions available to execution and to proof.

The proved chain has three links. `Program.eval_eq_reference` proves that tensor evaluation agrees
with the source computation, failed reads included. The lowering theorems preserve branches,
indexed reads and sequential folds. The emitted-source theorem `denotes_emit` shows that the CUDA
text denotes the Lean expression for any scalar arithmetic, given input buffers whose reads are
bounds-checked loads. Configured formats reuse that renderer, but their bundled GPU arithmetic is
checked against FloatLib only by the runtime regressions and has no Lean proof. None of these
proofs covers the runtime compiler, the GPU or foreign memory accesses.

Functional array languages such as [Accelerate](https://www.acceleratehs.org/),
[Futhark](https://futhark-lang.org/) and [Dex](https://arxiv.org/abs/2104.05372), and
[Bend](https://github.com/bendlang/bend), also compile functional programs for GPUs. Our scope is
narrower than a general GPU language: we compile these tensor computations, not arbitrary Lean
programs. Bend has laws and checked proofs too, but its [implementation
notes](https://github.com/bendlang/bend/blob/main/WONTFIX.txt) describe its F32 operations as
axioms, with bit-level definitions planned. FloatLib gives us bit-level definitions of rounded
arithmetic to reason about, although on the GPU we still have to state the contracts that connect
that arithmetic model to native execution.

The graph IR can store these programs as custom nodes beside the registered operators. A
custom node is the operator `Op.custom` with the program's name and signature. The graph's payload
holds the program, and `Op.customRule` builds the node's rule from it, with a supplied pullback that
claims no derivative. In the IR, the shape checker validates the input and output signature. The
resident forward runner `IR.Graph.runBuffers` runs each registered operator through its entry in
`LibTorch.OpKernel.ofOp` and each custom program through the runtime compiler. It works on buffers
of the payload's scalar type, stored as the autograd tape stores them, and requires the input
buffers and custom programs to be in that format. Source equivalence alone supplies neither a real
interval enclosure nor a derivative, so IBP and CROWN reject unsupported custom transfers, and
PyTorch export rejects arbitrary custom bodies.

The API and its proof boundaries are documented in
{src "TorchLean/NN/Kernel/Function.lean"}[`Function.lean`],
{src "TorchLean/NN/Kernel/Tensor.lean"}[`Tensor.lean`] and
{src "TorchLean/CUDA/Kernel/Emit/Source.lean"}[`Emit/Source.lean`].

```lean -show
end Tutorial.CustomComputations
```

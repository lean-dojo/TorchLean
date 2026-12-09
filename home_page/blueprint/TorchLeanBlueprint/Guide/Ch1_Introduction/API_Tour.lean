import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLean.NN.Sequential.Execution
import TorchLean.Verify.CROWN.Arithmetic
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: a quick tour of the TorchLean API. -/

#doc (Manual) "API Tour" =>
%%%
tag := "api_tour"
file := "API-Tour"
%%%

This page is a quick tour of the API: tensors and their operations, initialization, models,
datasets, training, lowering for verification and autograd. Each section has a small runnable
example with its output, and the later chapters treat each topic in depth. The examples need these
imports:

```
-- Application code imports the modules it uses and opens
-- their namespace for the names below.
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train

open TorchLean
```

The PyTorch comparisons were recorded with `torch 2.13.0+cu130`.

# Tensors

A TorchLean tensor type has two parameters, the element type and the shape, and Lean checks both
during elaboration. `Tensor Float [2, 3]` is a different type from `Tensor Float [3, 2]`, and both
require `Float` elements, not `Rat` elements.

A rank-zero tensor has the empty shape, one stored element, and can be written as a numeric
literal. Losses in the training runtime have this shape:

```lean (name := atScalar)
#eval (0.5 : Tensor Float [])
```

```leanOutput atScalar (whitespace := lax)
0.500000
```

Arithmetic follows the element type. The same four literals at four scalar types:

```lean (name := atScalars)
-- Same entries and shape, different scalar representations.
#eval ([0.1, 0.2, 0.3, 0.4] : Tensor Float [4])
#eval ([0.1, 0.2, 0.3, 0.4] : Tensor ℚ [4])
#eval ([1, 2, 3, 4] : Tensor Int [4])
#eval Tensor.cast
  ([0.1, 0.2, 0.3, 0.4] : Tensor Float [4]) Float32
```

```leanOutput atScalars (whitespace := lax)
[0.100000, 0.200000, 0.300000, 0.400000]
```

```leanOutput atScalars (whitespace := lax)
[(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10, (2 : Rat)/5]
```

```leanOutput atScalars (whitespace := lax)
[1, 2, 3, 4]
```

```leanOutput atScalars (whitespace := lax)
[0.100000, 0.200000, 0.300000, 0.400000]
```

`Tensor ℚ` stores $`1/10` exactly, and its printer shows the fraction. `Tensor Float` stores the
binary64 number nearest to $`0.1`, which the printer rounds back to `0.100000`. Rational arithmetic
satisfies the field laws exactly, while floating-point rounding can break them, as the
associativity example in {ref "motivation"}[Motivation] shows; {Informal.citet goldberg1991}[] is
the standard explanation. The cast to `Float32` keeps the shape and rounds the values to the
narrower format, which changes the numbers later operations see even when the printed decimals
are the same.

`Float` is Lean's binary64 host type and `Float32` its binary32 type. For other precisions,
FloatLib provides `ExecFloat.Binary e f` with `e` exponent bits and `f` stored fraction bits. Its
binary32 encoding can be inspected without a decimal printer:

```lean (name := atBits)
-- The binary32 word for 0.1, then the same value decoded
-- for decimal display.
#eval ExecFloat.Binary.toBits32
  (0.1 : ExecFloat.Binary 8 23)
#eval (ExecFloat.Binary.toFloat32
  (0.1 : ExecFloat.Binary 8 23)).toFloat
```

```leanOutput atBits (whitespace := lax)
1036831949
```

```leanOutput atBits (whitespace := lax)
0.100000
```

Python's binary32 encoding of the same literal:

```
>>> # Round the literal to binary32, then inspect its
>>> # unsigned word and hexadecimal encoding.
>>> import struct
>>> struct.unpack('<I', struct.pack('<f', 0.1))[0]
1036831949
>>> hex(1036831949)
'0x3dcccccd'
```

The sign bit is 0, the exponent `0x7b` and the fraction bits `0x4ccccd`, so the encoding matches
FloatLib's exactly. Comparing an operation would require checking its output bits too.
{ref "floats"}[Floating-point semantics] defines the reference, and
{ref "fp32-soundness"}[Float32 soundness] states what has been proved about it.

`ExecFloat.Binary 15 112` is binary128, and other widths use the same constructor, subject to its
width and bias constraints. The {ref "tensors-shapes"}[tensor page] carries a binary128 value
through a typed model's parameters, output and derivatives, and that CPU path also supports
`nn.sgdStep` in the selected type. A trainer's own settings choose native or FloatLib reference
arithmetic in binary16, bfloat16, binary32 or binary64. Any other scalar goes through
`trainer.open (.cpu α)`, which keeps `α` on the CPU through supervised samples, reports and
model-state checkpoints (supply typed initial state to keep the extra digits from the start).

`Tensor ℝ` is used in specifications and proofs. Mathlib constructs the real numbers from Cauchy
sequences, and their general arithmetic and order are noncomputable, so `Tensor ℝ` isn't an
executable backend for training.

Nested brackets give one axis per level, and the printer keeps that structure:

```lean (name := atCube)
-- Indexing the first axis selects a 2-by-2 slice.
def atCube : Tensor Float [2, 2, 2] :=
  [ [ [1, 2], [3, 4] ]
  , [ [5, 6], [7, 8] ] ]

#eval atCube
```

```leanOutput atCube (whitespace := lax)
[[[1.000000, 2.000000], [3.000000, 4.000000]], [[5.000000, 6.000000], [7.000000, 8.000000]]]
```

A literal has to fit the expected shape:

```lean +error (name := atWrongLiteral)
-- The annotation requests three entries.
example : Tensor Float [3] := [1.0, 2.0]
```

```leanOutput atWrongLiteral (whitespace := lax)
tensor literal has leading dimension 2, but the expected leading dimension is 3
```

A PyTorch tensor constructor derives its shape from the data instead, so a mismatch with an
intended dimension shows up only at a later check or at an operation that requires that dimension.

For computed data, `Tensor.from` builds a vector from an array using the array's own length, and
`reshape` reinterprets a flat buffer at another shape with the same number of entries:

```lean (name := atFrom)
-- Fill a flat payload first, then group consecutive pairs
-- into matrix rows.
#eval (Tensor.from #[1.0, 2.0, 3.0, 4.0]).reshape [2, 2]
```

```leanOutput atFrom (whitespace := lax)
[[1.000000, 2.000000], [3.000000, 4.000000]]
```

Constructing the tensor from an `Array Float` packs its elements into `FloatArray` storage, and the
reshape reuses that row-major payload. A loader checks any dimensions it reads from a file before
it constructs a shaped value.

# Arithmetic and Contractions

Elementwise operations preserve their input shape:

```lean (name := atOps)
-- These vectors and matrices are reused below.
def atU : Tensor Float [3] := [1.0, 2.0, 3.0]
def atV : Tensor Float [3] := [4.0, -5.0, 6.0]
def atM : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
def atR : Tensor Float [3, 2] :=
  [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

#eval Tensor.add atU atV
#eval Tensor.sub atU atV
#eval Tensor.mul atU atV
#eval Tensor.div atU atV
#eval Tensor.square atU
```

```leanOutput atOps (whitespace := lax)
[5.000000, -3.000000, 9.000000]
```

```leanOutput atOps (whitespace := lax)
[-3.000000, 7.000000, -3.000000]
```

```leanOutput atOps (whitespace := lax)
[4.000000, -10.000000, 18.000000]
```

```leanOutput atOps (whitespace := lax)
[0.250000, -0.400000, 0.500000]
```

```leanOutput atOps (whitespace := lax)
[1.000000, 4.000000, 9.000000]
```

Each operation pairs entries with the same index, for example $`2-(-5)=7` in the subtraction.
`Tensor.mul` is the entrywise product $`[4,-10,18]`, not a matrix or inner product; those
operations name the axes they sum over.

A dot product reduces the entrywise product to one scalar. `Tensor.foldl` accumulates entries in
row-major order:

```lean (name := atDot)
-- Multiply corresponding entries, then accumulate the three
-- products from left to right.
def atDot (a b : Tensor Float [3]) : Float :=
  (Tensor.mul a b).foldl (fun acc x => acc + x) 0.0

#eval atDot atU atV
```

```leanOutput atDot (whitespace := lax)
12.000000
```

That is $`1\cdot4+2\cdot(-5)+3\cdot6=12`. The explicit fold fixes the reduction order;
`Tensor.dot` is the specification operation, and `einsum` below gives a contraction notation. A
tensor fold doesn't record the autograd graph used by the training runtime.

`Tensor.matmul` multiplies matrices and vectors, reading the ranks off the shapes:

```lean (name := atMat)
-- Matrix product, row sums, column sums and the identity.
#eval Tensor.matmul atM atR
#eval Tensor.matmul atM (Tensor.ones [3])
#eval Tensor.matmul (Tensor.ones [2]) atM
#eval Tensor.eye (α := Float) 3
```

```leanOutput atMat (whitespace := lax)
[[4.000000, 5.000000], [10.000000, 11.000000]]
```

```leanOutput atMat (whitespace := lax)
[6.000000, 15.000000]
```

```leanOutput atMat (whitespace := lax)
[5.000000, 7.000000, 9.000000]
```

```leanOutput atMat (whitespace := lax)
[[1.000000, 0.000000, 0.000000], [0.000000, 1.000000, 0.000000], [0.000000, 0.000000, 1.000000]]
```

A vector on the right is a column, so the product with all ones sums each row; a vector on the
left is a row, so the product sums each column. `matmul` contracts the left operand's columns with
the right operand's rows and requires those dimensions to agree, so `Tensor.matmul atM atM`, with
`atM : Tensor Float [2, 3]`, is rejected.

## Einstein Summation

`einsum` names the axes: input indices absent from the output are summed, and the output indices
give the result shape. The notation is scoped syntax and needs `open scoped TorchLean.Einops`:

```lean (name := atEin)
section
open scoped TorchLean.Einops

-- The dot product, as one contraction.
#eval einsum atU, atV "i, i ->"
-- Exactly `Tensor.matmul atM atR`.
#eval einsum atM, atR
  "row inner, inner col -> row col"
-- Row sums: an index missing from the output is summed.
#eval einsum atM "row col -> row"
-- Nothing summed, just a reordering.
#eval einsum atM "row col -> col row"
-- Indices that meet nowhere: the outer product.
#eval einsum atU, atV "left, right -> left right"

end
```

```leanOutput atEin (whitespace := lax)
12.000000
```

```leanOutput atEin (whitespace := lax)
[[4.000000, 5.000000], [10.000000, 11.000000]]
```

```leanOutput atEin (whitespace := lax)
[6.000000, 15.000000]
```

```leanOutput atEin (whitespace := lax)
[[1.000000, 4.000000], [2.000000, 5.000000],
 [3.000000, 6.000000]]
```

```leanOutput atEin (whitespace := lax)
[[4.000000, -5.000000, 6.000000],
 [8.000000, -10.000000, 12.000000],
 [12.000000, -15.000000, 18.000000]]
```

An index shared by two inputs is contracted only when it is omitted from the output. TorchLean
uses words for subscripts, in the style of einops; PyTorch's patterns use single letters, with the
same contraction rule:

```
# The same index strings contract entries, multiply
# matrices, and exchange matrix axes.
print(torch.einsum("i,i->", u, v))
print(torch.einsum("ij,jk->ik", M, R))
print(torch.einsum("ij->ji", M).shape)
```

```
tensor(12.)
tensor([[ 4.,  5.],
        [10., 11.]])
torch.Size([3, 2])
```

When the contracted axes disagree, PyTorch raises
`RuntimeError: einsum(): subscript j has size 2 for operand 1 which does not broadcast
with previously seen size 3`
at the call. TorchLean checks the dimensions during elaboration:

```lean +error (name := atEinBad)
-- Reusing M makes the shared axis length three on the left
-- but two on the right.
section
open scoped TorchLean.Einops

example :=
  einsum atM, atM
    "row inner, inner col -> row col"

end
```

```leanOutput atEinBad (whitespace := lax)
einsum shape error at columns 0-31:
axis 'inner' has incompatible lengths 2 and 3; one must be singleton
row inner, inner col -> row col
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

The carets point into the string literal: the elaborator parsed the pattern, matched each subscript
against the shapes `[2, 3]` and `[2, 3]`, and found `inner` bound to 3 on the left and 2 on the
right. A valid pattern determines the result shape. The related notations `rearrange`, `expand`,
`reduce`, `pack` and `unpack` are on the {ref "tensors-shapes"}[tensor page].

## Reductions, Activations and Indexing

```lean (name := atReduce)
-- Mean, mean squared error, ReLU, entry, row, entry.
#eval Tensor.mean atU [⟨0, by decide⟩] false
#eval Tensor.mseLoss atU atV
#eval Tensor.relu ([-1.0, 0.0, 2.0] : Tensor Float [3])
#eval atU[0]
#eval atM[1]
#eval atM[((1 : Fin 2), (2 : Fin 3))]
```

```leanOutput atReduce (whitespace := lax)
2.000000
```

```leanOutput atReduce (whitespace := lax)
22.333333
```

```leanOutput atReduce (whitespace := lax)
[0.000000, 0.000000, 2.000000]
```

```leanOutput atReduce (whitespace := lax)
1.000000
```

```leanOutput atReduce (whitespace := lax)
[4.000000, 5.000000, 6.000000]
```

```leanOutput atReduce (whitespace := lax)
6.000000
```

The mean squared error is $`((-3)^2+7^2+(-3)^2)/3=67/3\approx22.333333`. Selecting row one leaves a
length-three tensor, while row one and column two reach the scalar six (indices are zero-based). A
pair of `Fin` values supplies both coordinates and their bounds, though numerals at `Fin` types can
wrap modulo the bound, as {ref "lean_ecosystem"}[Lean basics] explains.

The same operations in PyTorch:

```
# Use binary64 tensors to compare these arithmetic
# operations with Lean Float values.
import torch
u = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
v = torch.tensor([4.0, -5.0, 6.0], dtype=torch.float64)
M = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
R = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
print("dot     ", torch.dot(u, v).item())
print("u * v   ", (u * v).tolist())
print("M @ R   ", (M @ R).tolist())
print("M @ ones", (M @ torch.ones(3, dtype=torch.float64)).tolist())
print("ones @ M", (torch.ones(2, dtype=torch.float64) @ M).tolist())
print("mean u  ", u.mean().item())
print("mse     ", torch.nn.functional.mse_loss(u, v).item())
print("M[1,2]  ", M[1, 2].item())
```

```
dot      12.0
u * v    [4.0, -10.0, 18.0]
M @ R    [[4.0, 5.0], [10.0, 11.0]]
M @ ones [6.0, 15.0]
ones @ M [5.0, 7.0, 9.0]
mean u   2.0
mse      22.333333333333332
M[1,2]   6.0
```

PyTorch prints the mean squared error as `22.333333333333332`, while TorchLean rounds its display
to six decimals. The displays are consistent, but six-decimal agreement doesn't show that the
stored values are equal, and neither display is the exact rational $`67/3`.
{ref "runtime-approximation"}[Runtime approximation] distinguishes the real-valued specification,
the rounded computation and its representation.

# Flattening, Slicing, Stacking and Joining

Flattening and slicing compute their result shapes from their arguments. A batch of two `2 by 3`
blocks:

```lean (name := atPlumb)
-- Keep the two samples separate while flattening or
-- shortening their inner axes.
def atBatch : Tensor Float [2, 2, 3] :=
  [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
   [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]]

#eval Tensor.flatten [2] atBatch
#eval Tensor.narrow atBatch ⟨1, by decide⟩ 0 1
```
```leanOutput atPlumb (whitespace := lax)
[[1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000],
 [7.000000, 8.000000, 9.000000, 10.000000, 11.000000, 12.000000]]
```
```leanOutput atPlumb (whitespace := lax)
[[[1.000000, 2.000000, 3.000000]], [[7.000000, 8.000000, 9.000000]]]
```

`flatten [2]` holds the leading shape `[2]` fixed and flattens everything after it, so the result
type is `Tensor Float [2, 6]`, with the `6` computed as $`2\times3`. With
`(middle := [3, 4]) (trailing := [5])` it flattens only the two middle axes of a `[2, 3, 4, 5]`
tensor, giving `[2, 12, 5]`. `narrow` keeps `length` entries of one axis from `start`:
`narrow atBatch ⟨1, by decide⟩ 0 1` keeps the first row of each block and gives
`Tensor Float [2, 1, 3]`. Their shape contracts are compared with PyTorch's in
{ref "torchlean_vs_pytorch"}[TorchLean and PyTorch].

Stacking, concatenation and repetition build axes instead:

```lean (name := atPlumbBuild)
-- Build rows from coordinates, join existing rows, then
-- repeat a whole vector.
#eval Tensor.stackLeading fun (i : Fin 3) =>
  Tensor.ofFn fun (j : Fin 2) => (i.val * 2 + j.val).toFloat
#eval Tensor.concat ([[1.0, 2.0]] : Tensor Float [1, 2])
  ([[3.0, 4.0], [5.0, 6.0]] : Tensor Float [2, 2])
#eval Tensor.repeatLeading 2 ([1.0, 2.0] : Tensor Float [2])
```
```leanOutput atPlumbBuild (whitespace := lax)
[[0.000000, 1.000000], [2.000000, 3.000000], [4.000000, 5.000000]]
```
```leanOutput atPlumbBuild
[[1.000000, 2.000000], [3.000000, 4.000000], [5.000000, 6.000000]]
```
```leanOutput atPlumbBuild
[[1.000000, 2.000000], [1.000000, 2.000000]]
```

`Tensor.stackLeading` takes a function from an index to a tensor, and its return type fixes the
shape of every slice. `concat` joins on the leading axis and adds the counts (`1 + 2 = 3`) in the
result type; it also joins cache tensors whose token axis is leading and whose remaining shapes
agree. `repeatLeading` is explicit broadcasting, the counterpart of PyTorch's `expand`, except that
it allocates instead of producing a stride-zero view. Each of these fixes which entries belong to
each leading slice, which a reshape of a differently ordered payload can't recover.

## Slice Bounds

`narrow` requires a proof that `start + length` fits. Its default tactic handles concrete
dimensions, and here it can't prove that five rows fit in an axis of length two:

```lean +error (name := atNarrowTooMany)
-- Axis 1 has length two, so a request to retain five
-- entries cannot supply h.
def atTooMany : Tensor Float [2, 5, 3] :=
  Tensor.narrow atBatch ⟨1, by decide⟩ 0 5
```
```leanOutput atNarrowTooMany
could not synthesize default value for parameter 'h' using tactics
```
```leanOutput atNarrowTooMany
unsolved goals
⊢ False
```

The goal reduces to `False` because the requested count exceeds the dimension. PyTorch slicing
clips the same request to the two available rows. With a symbolic shape, the caller may have to
supply the bound, as in {ref "why_functional"}[functional programming] and in the CIFAR crop of
{src "TorchLeanExamples/Models/RealData.lean"}[`RealData.lean`].

## Element Access and Updates

Indexing with `Fin` values can't go out of range, because the index type rules it out. When the
coordinates come from elsewhere, such as a parsed file or a loop bound the type checker can't see,
the checked variants return an `Option`:

```lean (name := atScalarAccess)
-- Dynamic coordinates return an Option, including when an
-- update is out of bounds.
#eval atBatch.get? [1, 0, 2]
#eval atBatch.get? [1, 0, 3]
#eval (atBatch.set? [0, 0, 0] 99.0).map (fun t => t[0])
```
```leanOutput atScalarAccess
some 9.000000
```
```leanOutput atScalarAccess
none
```
```leanOutput atScalarAccess (whitespace := lax)
some [[99.000000, 2.000000, 3.000000], [4.000000, 5.000000, 6.000000]]
```

A coordinate list holds one index per axis, and the index `3` doesn't fit the last axis of length
three. `set?` checks coordinates the same way and returns a new tensor inside `some` (the example
displays its first slice), leaving `atBatch` unchanged. PyTorch's `x[0, 0, 0] = 99.0` updates the
tensor in place, so other holders see the change. For read-transform-write there is also
`modify?`, which the {ref "running-example"}[running example] uses to perturb a single weight for a
finite-difference check.

# Initialization

An initializer reads the expected type, so the caller doesn't repeat dimensions:

```lean (name := atInitZeros)
#eval (Init.tensor .zeros : Tensor Float [2, 3])
```

```leanOutput atInitZeros (whitespace := lax)
[[0.000000, 0.000000, 0.000000], [0.000000, 0.000000, 0.000000]]
```

A seeded scheme takes its fans as data and the seed as an argument, and the same arguments give
the same result:

```lean (name := atInitSeeded)
-- Fan-in three and fan-out four for a 4 × 3 weight;
-- the seed fixes the draw.
#eval (Init.tensor (.xavierUniform 3 4) (seed := 2026) :
  Tensor Float [4, 3])
```

```leanOutput atInitSeeded (whitespace := lax)
[[-0.666660, -0.407379, 0.171516],
 [0.589004, -0.860998, -0.009056],
 [0.637224, 0.240239, 0.222714],
 [-0.674830, -0.151913, -0.376110]]
```

Both schemes draw uniformly from $`[-b,b]`. `.xavierUniform fanIn fanOut` uses the Glorot bound
$`b=\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}`, and `.kaimingUniform fanIn` the He bound
$`b=\sqrt{6/n_{\mathrm{in}}}`, for a layer before a ReLU. Both work for executable scalars with a
`FromFloat` instance. `Tensor.full`, `Tensor.zeros` and `Tensor.ones` construct constant tensors.

A draw from a global generator can't change this initializer's result. Reproducing a complete
training run also requires controlling data order, runtime arithmetic and other execution choices.

# Models

A model is described by a builder, and a seed turns the builder into a model:

```lean (name := atModel)
-- Build the 2-to-8-to-1 architecture once, then inspect its
-- parameter layout.
def atSmall : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]

def atBuilt := nn.build 2026 atSmall

#eval nn.printSummary atBuilt
```

```leanOutput atModel (whitespace := lax)
Sequential: [2] -> [1], layers=3, params=33, state=33
  [0] Linear(2, 8): [2] -> [8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [8] -> [8] params=0, state=0 []
  [2] Linear(8, 1): [8] -> [1] params=9, state=9 [[1, 8], [1]]
```

The parameter count is

$$`8\cdot2+8+1\cdot8+1=33.`

The ordered payload shapes are also available as a value:

```lean (name := atShapes)
-- Checkpoint tensors must appear in this weight, bias,
-- weight, bias order.
#eval nn.Sequential.stateShapes atBuilt
```

```leanOutput atShapes (whitespace := lax)
[[8, 2], [8], [1, 8], [1]]
```

A checkpoint adapter, a lowering pass or an importer of foreign weights has to supply tensors in
exactly this order and with exactly these shapes, and since the list is a value, the check is
mechanical.

Widening the hidden layer from eight to twelve changes both weight matrices and the first bias:

$$`12\cdot2+12+1\cdot12+1=49,`

as the summary reports:

```lean (name := atWider)
-- Changing the hidden width changes both affine parameter
-- groups, but keeps [2] -> [1].
def atWider : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 12,
    nn.op .relu,
    nn.linear 12 1
  ]

#eval nn.printSummary (nn.build 2026 atWider)
```

```leanOutput atWider (whitespace := lax)
Sequential: [2] -> [1], layers=3, params=49, state=49
  [0] Linear(2, 12): [2] -> [12] params=36, state=36 [[12, 2], [12]]
  [1] relu: [12] -> [12] params=0, state=0 []
  [2] Linear(12, 1): [12] -> [1] params=13, state=13 [[1, 12], [1]]
```

Both networks have four parameter tensors with the same roles but different extents, so the
eight-unit checkpoint doesn't fit the wider model even though both are `[2] → [1]`.

PyTorch reports the same total and layout for the eight-unit model:

```
>>> # Inspect the original eight-unit network: four
>>> # parameter tensors containing 33 numbers.
>>> model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
>>> print(model)
Sequential(
  (0): Linear(in_features=2, out_features=8, bias=True)
  (1): ReLU()
  (2): Linear(in_features=8, out_features=1, bias=True)
)
>>> sum(p.numel() for p in model.parameters())
33
>>> [(n, tuple(p.shape)) for n, p in model.named_parameters()]
[('0.weight', (8, 2)), ('0.bias', (8,)),
 ('2.weight', (1, 8)), ('2.bias', (1,))]
```

`nn.printSummary` corresponds to `print(model)` together with `torchinfo.summary`. PyTorch reports
the shapes of allocated tensors, while `[2] -> [1]` is part of `atBuilt`'s type and the payload
shape list is computed from its layer definitions, so a layer sequence whose shapes don't compose
is a type error, not a run-time exception.

# Datasets

A supervised dataset pairs one input tensor with one target tensor, and the leading axis counts
examples:

```lean (name := atData)
-- Pair each input row with a length-one target. The
-- leading axis indexes samples.
def atXs : Tensor Float [4, 2] :=
  [ [0.0, 0.0]
  , [0.0, 1.0]
  , [1.0, 0.0]
  , [1.0, 1.0] ]

def atYs : Tensor Float [4, 1] :=
  [[0.2], [1.0], [1.0], [1.8]]

def atDataset : Data.Dataset [2] [1] :=
  Data.fromTensors atXs atYs

#check atDataset
```

```leanOutput atData (whitespace := lax)
atDataset : Data.Dataset [2] [1]
```

A dataset's type records the shape of *one* input and *one* target. `Data.fromTensors` checks that
both tensors share the leading dimension and strips it, so four rows become four samples of shape
`[2]` and `[1]`. Flattening the targets to `[4]` would give scalar targets where the dataset
requires shape `[1]`:

```lean +error (name := atFlatTargets)
-- Removing the target axis changes each sample from shape
-- [1] to scalar shape [].
def atFlat : Tensor Float [4] := [0.2, 1.0, 1.0, 1.8]

example : Data.Dataset [2] [1] :=
  Data.fromTensors atXs atFlat
```

```leanOutput atFlatTargets (whitespace := lax)
Application type mismatch: The argument
  atFlat
has type
  Tensor Float [4]
but is expected to have type
  Tensor Float (Shape.dim 4 [1])
in the application
  Data.fromTensors atXs atFlat
```

`Shape.dim 4 [1]` is four copies of the target shape `[1]`. Keeping that axis also avoids the
`[batch]` versus `[batch, 1]` broadcasting mismatch of the mean squared error example in the
{ref "overview"}[overview].

Loaded data uses the same interface. `Data` provides CSV, NPY, image and token-stream loaders and
batching, shuffling and checkpoint helpers (see {ref "datasets-loaders"}[data and loaders]).
Runtime dimensions are validated once, at a named boundary, before values enter a statically shaped
dataset.

# Trainers

`Trainer.create` pairs the builder with an objective, an optimizer and a seed:

```lean (name := atTrainer)
-- The seed initializes the model, and predict below
-- observes it before any optimizer step.
def atTrainer : Trainer [2] [1] :=
  Trainer.create atSmall
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 2026 }

#eval do
  let before ← atTrainer.predict ([0.25, -0.75] :
    Tensor Float [2])
  IO.println s!"prediction before training = {before}"
```

```leanOutput atTrainer (whitespace := lax)
prediction before training = [-0.047640]
```

The prediction comes from the seeded initial weights. The default profile is the checked CPU path
with native `Float32`, and a configuration may select the GPU (device `cuda`, which ROCm builds
also use) or the bit-level FloatLib reference arithmetic instead (see
{ref "run-configuration"}[run configuration]). Device and provider are runtime choices and don't
change the model's input and output shapes.

Training options belong to the call, because they describe one run:

```lean (name := atOptions)
-- Four samples contribute to each of 200 updates, and
-- logEvery zero suppresses step logs.
def atOptions : Trainer.TrainOptions :=
  { steps := 200
    samplesPerStep := 4
    logEvery := 0 }

#check atOptions
```

```leanOutput atOptions (whitespace := lax)
atOptions : Trainer.TrainOptions
```

`steps` counts optimizer updates, not epochs. With four rows and four samples per step, each update
uses the whole dataset, so the update loss and the reported mean loss cover the same examples. Each
update differentiates the four rows at the current parameters, averages their gradients and applies
Adam once, following {Informal.citet adamw2019}[] for the decoupled variant and the original Adam
update otherwise.

# Training

Training on the four rows and predicting at $`(0.25,-0.75)`, a point outside the training set:

```lean (name := atTrain)
-- Train on the four stored rows and inspect the returned
-- trainer at a separate point.
#eval do
  let point : Tensor Float [2] := [0.25, -0.75]
  let trained ← atTrainer.train atDataset atOptions
  trained.printSummary
  let after ← trained.predict point
  IO.println s!"prediction after training  = {after}"
```

```leanOutput atTrain (whitespace := lax)
dataset size = 4
mean_loss(before training) = 1.813294
mean_loss(after training) = 0.000142
steps=200 arithmetic=native scalar=Float32 loss=1.813294 -> 0.000142
prediction after training  = [0.132935]
```

`trainer.train` returns a `Trainer.TrainedModel` and leaves the `atTrainer` definition unchanged,
since Lean values are immutable, so the trained parameters live in the result. `trained.state`
reads them back as `Float` tensors, `trained.save path` writes a checkpoint, and
`Trainer.load atTrainer path atDataset` rebuilds a result from that file. The summary line records
the arithmetic that ran, native `Float32` here.

A PyTorch run with the same architecture, data and optimizer settings:

```
# This is a separate seeded training run; the two libraries
# do not share initial weights.
torch.manual_seed(2026)
model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.03)
loss_fn = nn.MSELoss()
for _ in range(200):
    opt.zero_grad()
    loss = loss_fn(model(xs), ys)
    loss.backward()
    opt.step()
```

```terminal +output
mean_loss(before) = 0.901358
mean_loss(after)  = 0.000012
prediction: [-0.3288894295692444]
```

The two libraries use different generators, so the runs start from different weights. Both fit the
four training rows, reaching training losses of $`1.4\times10^{-4}` in TorchLean and
$`1.2\times10^{-5}` in PyTorch, and they disagree at $`(0.25,-0.75)`: TorchLean predicts
$`0.1329` and PyTorch $`-0.3289`. Four labels don't define a target away from their input points.
If the intended target is the affine function $`0.2+0.8(x_1+x_2)`, which gives $`-0.2` there, both
predictions miss it despite their small training losses, and the coordinate $`-0.75` lies outside
the training input range anyway. Properties over a region are the subject of
{ref "verification"}[neural network verification]; a small training loss doesn't establish them.

# Lowering for Verification

Bounds over a region are computed on the graph IR, so a model and a chosen parameter payload are
lowered first. The example lowers `atBuilt` with its initial state, so it analyzes the model before
training; a claim about the trained model would need the trained payload:

```lean (name := atLower)
-- Lower the initial state explicitly. This payload has
-- not been replaced by trained weights.
def atLowered :
    Except String (IR.LoweredGraph Float) :=
  IR.lowerForward
    (nn.Sequential.forward atBuilt (α := Float))
    (nn.initialState atBuilt)

#eval match atLowered with
  | .ok _ => "lowered to graph IR"
  | .error message => s!"error: {message}"
```

```leanOutput atLower (whitespace := lax)
"lowered to graph IR"
```

Lowering returns an error for an unsupported operation or a malformed input. On success the
graph's first node is its input, where the verifier places the region:

```lean (name := atLowerInput)
-- A successful lowering still carries an input node whose
-- shape the verifier must read.
#eval do
  match atLowered with
  | .error message => IO.println s!"error: {message}"
  | .ok lowered =>
    let shape : Except String Shape :=
      match lowered.graph.nodes.toList.head? with
      | some (.input _ p) => .ok p.shape
      | _ => .error "no graph input"
    IO.println s!"verifier input shape = {shape}"
```

```leanOutput atLowerInput (whitespace := lax)
verifier input shape = ok: [2]
```

Interval bound propagation places a box at that node and pushes intervals to the output. The
executable workflows have their own runner:

```terminal
# List the available workflows, then run the small
# model-to-IBP example.
scripts/lake.sh exe verify -- list
scripts/lake.sh exe verify -- torchlean-ibp
```

The objects at this level are `IR.Graph`, the parameter payload, the input region and the
propagation state. The {ref "graphs-and-ir"}[graph IR] and
{ref "verification"}[neural network verification] develop them, and
{ref "certificates"}[verification certificates] explains what a produced artifact does and doesn't
certify.

Lowering needs one extra import:

```
-- Lowering is an additional interface on top of the
-- application API.
import TorchLean.Verify.CROWN.Arithmetic
```

The application imports at the top of the page come from `TorchLean.NN`, which never imports
`TorchLean.Verify`.

# Autograd

Training obtains parameter gradients by reverse-mode automatic differentiation, and the
`autograd` interface also computes derivatives directly. For a scalar square, the input and output
shapes are both `[]`:

```lean (name := atGrad)
-- Seed the scalar output cotangent with one to obtain the
-- derivative of square at three.
def atSquare : autograd.TensorFunction [] [] :=
  fun x => nn.functional.square x

#eval do
  let x : Tensor Float [] := Tensor.full [] 3.0
  let g ←
    autograd.grad (σ := []) (α := Float) atSquare x
  IO.println s!"d/dx x^2 at 3 = {g.item}"
```

```leanOutput atGrad (whitespace := lax)
d/dx x^2 at 3 = 6.000000
```

For a scalar output, `autograd.grad` seeds the output cotangent with one, so the result is
$`2x=6`; a vector output would need an explicit cotangent. The function passed to `autograd.grad`
works on runtime references through `nn.functional`, and the concrete input supplies their values
when it runs, which lets the runtime record the operations needed for the backward pass.

Jacobians, Hessians, directional derivatives and gradient stopping are shown by:

```terminal
# Inspect higher-order derivatives and a detached model loss.
scripts/lake.sh exe torchlean autograd_transforms
```

In its output the state-gradient row is zero because the loss detaches the model output from the
reverse pass. {ref "autograd-walkthrough"}[Differentiation] derives that behavior,
{ref "scientific-forward-models"}[differentiable scientific models] uses these transforms on PDE
residuals, and {ref "autograd-proofs"}[autograd proofs] states which derivative rules are theorems.

# Command-Line Help and API Reference

Command-specific help lists the runtime options of an example:

```terminal
# Inspect the MLP flags first, then the list of runnable
# examples.
scripts/lake.sh exe torchlean quickstart_mlp --help
scripts/lake.sh exe torchlean --help
```

Top-level help lists the runnable model families and the common `--device`, `--arithmetic`,
`--seed` and `--show-backend` flags.

The generated API page is the declaration index. In a Lean file, `#check` shows the elaborated type
of any name, and hovering in the editor shows its documentation and source.

The state transitions and shape contracts used here are developed in
{ref "why_functional"}[functional programming] and {ref "lean_ecosystem"}[Lean basics].
{ref "torchlean_vs_pytorch"}[TorchLean and PyTorch] compares autograd, optimizer conventions, graph
import and numerical behavior, with {Informal.citep pytorch2019}[] as the reference for the
framework itself and {Informal.citep mathlib2020}[] for the mathematical library the proof layer
builds on.

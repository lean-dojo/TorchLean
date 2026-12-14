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
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Shape (rank size)
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: a short introduction to Lean for readers of the guide. -/

#doc (Manual) "Lean Basics" =>
%%%
tag := "lean_ecosystem"
file := "Lean-Basics"
%%%

This page is a short introduction to Lean 4 {Informal.citep lean4}[] for readers who know an ML
framework such as PyTorch but haven't used Lean. In TorchLean, models are definitions, shapes are
values that appear in types, training entry points are `IO` programs, and proofs are terms checked
by Lean's kernel. One language describes a model, its execution and statements about its behavior.

Much of a TorchLean program can be read from its types. The type of a layer gives the dimensions
it accepts, and the type of a prediction method says that execution happens in `IO`. Lean prints
these types without running the model, and the examples below can be pasted into a file and checked
while reading. The last section lists references for further reading.

# Running Lean Files

Create a file named `Primer.lean` at the TorchLean repository root and run it:

```terminal
# Check the primer file in the repository environment.
cd TorchLean
scripts/lake.sh env lean Primer.lean
```

`scripts/lake.sh env` runs the command in the project's environment, including the search paths of
its Lean libraries (the checkout pins its toolchain in `lean-toolchain`). Running it from the
repository root makes the file's imports resolve against the project and its dependencies.

When every command in the file succeeds, Lean prints only the output requested with `#check`,
`#eval` and similar commands, and exits with status zero. A file that begins with the imports and
the namespace opening and ends in

```
-- Name a length-two Float tensor, then evaluate it.
def point : Tensor Float [2] := [0.25, -0.75]
#eval point
```

prints exactly one line:

```
[0.250000, -0.750000]
```

The repository's Lake package sets `warningAsError`. A direct `scripts/lake.sh env lean Primer.lean`
sets up the search paths but doesn't apply the package's compiler options, so read any warnings as
well as errors.

# Imports And Namespaces

A file starts with its imports, which bring the definitions it uses into scope:

```
-- The trainer constructor and, through its imports,
-- tensors, model builders and optimizers.
import TorchLean.NN.Trainer.Constructor

```

`TorchLean.NN.Trainer.Constructor` defines `Trainer.create`, and its imports bring in tensors,
model builders and optimizers. Proofs and backend internals need further imports, introduced where
the examples use them.

Most application-facing names live in the `TorchLean` namespace. `open TorchLean` after the imports
lets us write `Tensor`, `nn.linear` and `Trainer.create` instead of prefixing each with
`TorchLean.`.

Lower-case `nn` and `optim` are namespaces. In Python, `import torch.nn as nn` binds a module object
to a variable, and `nn.Linear` is an attribute lookup performed while the program runs
{Informal.citep pytorch2019}[]. In Lean the elaborator resolves `nn.linear` before execution, and
there is no `nn` value that could be passed to a function or reassigned.

`#check` prints the type of any name Lean knows:

```lean (name := langTensorType)
#check Tensor
```

```leanOutput langTensorType (whitespace := lax)
TorchLean.Tensor.{u} (α : Type u) (shape : Shape)
  [storage : Storage α] : Type u
```

A tensor type takes two arguments, an element type and a shape, plus an instance argument that
describes how the elements are stored. The type of a layer:

```lean (name := langLinearType)
-- The two widths determine the input and output shapes.
#check nn.linear 2 4
```

```leanOutput langLinearType (whitespace := lax)
nn.linear 2 4 : nn.Builder
  (nn.Sequential ([] ++ [2]) ([] ++ [4]))
```

Both widths, `2` and `4`, appear in the type, so a `2 → 4` linear layer and a `4 → 2` linear layer
have different types, and later operations can require the appropriate widths.

Lean prints the input shape as `[] ++ [2]` because `nn.linear` appends the feature axis to an
optional batch shape, empty by default. Type checking reduces this expression to `[2]`, so Lean
accepts `[2]` in its place:

```lean (name := langSameShape)
-- The computed shapes reduce to the literal shapes in this
-- annotation.
example : nn.Builder (nn.Sequential [2] [4]) :=
  nn.linear 2 4
```

Printed types can leave shape expressions unreduced. When two shapes look different, check whether
their expressions compute the same list.

A definition with implicit arguments, an instance argument and a default value:

```lean (name := langTrainerType)
#check Trainer.create
```

```leanOutput langTrainerType (whitespace := lax)
TorchLean.Trainer.create.{u} {Model : Type u} {σ τ : Shape} {indices : Option ℕ}
  [Trainer.ToModel Model σ τ indices] (model : Model)
  (config : Trainer.Config σ τ :=
    { objective := autograd.Model.Loss.mse })
  [Trainer.Accepts config.target indices] :
  Trainer σ τ config.target indices
```

The explicit argument is `(model : Model)` and the result is `Trainer σ τ config.target indices`.
Lean infers the arguments in curly braces, including the shapes, and finds the `ToModel` instance in
square brackets by instance search. That instance connects this model representation to the trainer.
The `.{u}` is a universe parameter, which lets `Model` live in any universe.

The configuration has a default. The source writes it as `{}`, and Lean prints
`{ objective := autograd.Model.Loss.mse }` because the default of the `objective` field is a tactic,
`by exact .mse`, which runs when `{}` is elaborated, while the other fields keep their declared
default values. So `Trainer.create model` is a complete call, with mean squared error as the
objective. The index `config.target` of the result is what
the objective compares the output with: a tensor of the output's shape by default, or class
indices when the configuration sets `target := .labels ...`. The last index, `indices`, is what the
model reads, which the `ToModel` instance fixes: `none` for a sequential model of a tensor, `some n`
for a model of token ids in `Fin n`; the last instance argument, `Trainer.Accepts`, checks that the
target suits that input.

# Definitions

`def` gives a name to a value or a function:

```lean (name := langSquare)
def square (n : Nat) : Nat :=
  n * n

#eval square 12
```

```leanOutput langSquare
144
```

In that signature, the first `Nat` is the argument type and the second the result type. Lean can
infer many result types, but writing one out at an API boundary checks the implementation against
the intended interface and reports a mismatch at the definition.

`let` introduces a local value:

```lean (name := langCentered)
def centeredSquare (x center : Int) : Int :=
  let displacement := x - center
  displacement * displacement

#eval centeredSquare 7 3
```

```leanOutput langCentered
16
```

The `let` binds `displacement` to `x - center` for the rest of the expression, so reasoning about
the result can substitute that definition.

# Tensors

A TorchLean tensor type has two arguments:

```
-- α is the element type and s the list of axis lengths.
Tensor α s
```

`α` is the element type and `s` the shape, and a `Storage α` instance supplies the representation.
The type depends on the *value* `s`, so it is a dependent type, and an operation can express
relationships between dimensions in its argument and result types.

```lean (name := langPoint)
-- #check reports the type, #eval runs the expression.
def point : Tensor Float [2] := [0.25, -0.75]

#check point
#eval point
```

```leanOutput langPoint
point : Tensor Float [2]
```

```leanOutput langPoint
[0.250000, -0.750000]
```

`#check` elaborates an expression and reports its type, while `#eval` executes it and prints the
result. The distinction also matters for effectful expressions: checking the type of a prediction
method doesn't run the model.

The bracket literal isn't a `List Float` used as a tensor. Against an expected tensor type, the
literal elaborator checks every dimension during elaboration and builds the tensor with
`Tensor.ofList` or `Tensor.stackList`, which is why its error messages talk about dimensions rather
than lists.

A shape is itself a Lean value:

```lean (name := langShapeType)
#check ([2, 3] : Shape)
```

```leanOutput langShapeType
[2, 3] : List ℕ
```

A shape is a list of natural numbers, outermost axis first. Rank and element count are computed from
that list:

```lean (name := langShapeOps)
#eval Shape.rank [2, 3]
#eval Shape.size [2, 3]
#eval Shape.size []
```

```leanOutput langShapeOps
2
```

```leanOutput langShapeOps
6
```

```leanOutput langShapeOps
1
```

`[2, 3]` has rank two and size six. The empty shape has rank zero and size one, the empty product,
so a scalar fits into the same tensor interface as a matrix. An axis of length zero describes a
different object, one with no entries. When a signature uses `[]` for a loss, it means one scalar
value, not an empty batch or a missing result.

Both TorchLean and PyTorch track shapes. In TorchLean the shape is part of the tensor type, so it is
available while the surrounding program is checked:

:::table +header
*
  * question
  * TorchLean
  * PyTorch
*
  * where the shape lives
  * in the type, `Tensor Float [2, 3]`
  * in the object, `t.shape`
*
  * when a shape is known
  * statically indexed, while dynamic dimensions need boundary checks
  * runtime metadata, also usable during graph capture
*
  * what a wrong shape produces
  * an elaboration error
  * a runtime exception, if that line runs
*
  * shape of a scalar
  * `[]`
  * `torch.Size([])`
:::

# Tensor Operations

With shapes in their types, tensor operations can require equal dimensions or compute an output
shape. Two vectors of the same shape:

```lean (name := langElementwise)
def other : Tensor Float [2] := [4.0, 8.0]

#eval point + other
#eval Tensor.mul point other
```

```leanOutput langElementwise
[4.250000, 7.250000]
```

```leanOutput langElementwise
[1.000000, -6.000000]
```

`+` works because tensors of a fixed shape form an additive structure, and `Tensor.mul` is the
elementwise product (PyTorch's `*`). Both require *equal* shapes, and neither broadcasts.

A dot product is a product followed by a sum, and both spellings are available:

```lean (name := langDot)
#eval Tensor.sum (Tensor.mul point other)
#eval Tensor.dot point other
```

```leanOutput langDot
-5.000000
```

```leanOutput langDot
-5.000000
```

In {src "TorchLean/Tensor/Reduce.lean"}[TorchLean/Tensor/Reduce.lean], `Tensor.dot a b` is defined
as `Tensor.sum (a * b)`, with an optional reduction order that defaults to the left fold in
row-major order. The expanded form shows which products are summed, and the named operation gives
proofs a definition to refer to.

Reductions collapse a tensor to a scalar:

```lean (name := langReductions)
-- Sum, mean, and mean squared distance from the zero
-- vector.
def origin : Tensor Float [2] := [0.0, 0.0]

#eval Tensor.sum point
#eval Tensor.mean point [⟨0, by decide⟩] false
#eval Tensor.mseLoss point origin
```

```leanOutput langReductions
-0.500000
```

```leanOutput langReductions
-0.250000
```

```leanOutput langReductions
0.312500
```

The sum is `0.25 - 0.75 = -0.5`, and dividing by two gives the mean `-0.25`. The mean squared error
squares the deviations first: `0.0625` and `0.5625` average to `0.3125`. Squaring before the
reduction keeps positive and negative deviations from cancelling.

`Tensor.matmul` uses one type-level dimension for the columns of the left matrix and the rows of
the right matrix, so the two arguments must agree on it:

```lean (name := langMatmul)
-- The shared extent three is summed out, leaving a
-- two-by-two result.
def left : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def rightMatrix : Tensor Float [3, 2] :=
  [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

#eval Tensor.matmul left rightMatrix
```

```leanOutput langMatmul
[[4.000000, 5.000000], [10.000000, 11.000000]]
```

Matrix times vector and vector times matrix are the same `Tensor.matmul`, with the layout
determined by the two shapes:

```lean (name := langMatvec)
-- A vector of ones gives row sums on the right and column
-- sums on the left.
def ones : Tensor Float [3] := [1.0, 1.0, 1.0]

#eval Tensor.matmul left ones
#eval Tensor.matmul ([1.0, 1.0] : Tensor Float [2]) left
```

```leanOutput langMatvec
[6.000000, 15.000000]
```

```leanOutput langMatvec
[5.000000, 7.000000, 9.000000]
```

In PyTorch, `a @ b` covers vector times vector, matrix times vector, matrix times matrix and batched
products, and selects the operation from the ranks at run time. `Tensor.matmul` covers the same
cases, but Lean finds the layout, an instance of `Shape.MatmulLayout`, from the shapes when it
elaborates the call. Shapes with no layout, such as unequal inner extents, are a type error.

ReLU preserves the shape, while `reshape` changes the axes and keeps the element count:

```lean (name := langMisc)
-- ReLU changes entries. Reshape regroups them and keeps
-- the flat order.
#eval Tensor.relu ([-1.0, 2.0] : Tensor Float [2])
#eval Tensor.reshape left (target := [3, 2])
```

```leanOutput langMisc
[0.000000, 2.000000]
```

```leanOutput langMisc
[[1.000000, 2.000000], [3.000000, 4.000000], [5.000000, 6.000000]]
```

Reshaping keeps the flat order `1, 2, 3, 4, 5, 6` and groups it into three rows of two. A transpose
would exchange row and column coordinates and rearrange that order. Both produce shape `[3, 2]`
from `[2, 3]`, so the shapes alone can't distinguish them.

`reshape` takes the target shape and a proof that the two sizes agree, `by decide` by default. A
size mismatch between literal shapes is therefore an elaboration error, and there is no `-1`
dimension to infer.

To add a vector to every row of a matrix, first repeat it along the leading axis, so that the
addition receives two tensors of the same shape:

```lean (name := langBroadcast)
-- Repeat the row explicitly before adding it to the matrix.
def rowVector : Tensor Float [3] :=
  [10.0, 20.0, 30.0]

#eval Tensor.repeatLeading 2 rowVector
#eval
  Tensor.add left (Tensor.repeatLeading 2 rowVector)
```

```leanOutput langBroadcast
[[10.000000, 20.000000, 30.000000], [10.000000, 20.000000, 30.000000]]
```

```leanOutput langBroadcast
[[11.000000, 22.000000, 33.000000], [14.000000, 25.000000, 36.000000]]
```

In PyTorch the same result is `left + row`, by broadcasting. Broadcasting also turns
`torch.ones(2, 1) * torch.ones(1, 3)` into a `2 by 3` matrix. That outer product is useful when
intended, but it hides a mistaken axis in an intended elementwise product. Repeating the row in
TorchLean states which axis is being added.

The corresponding PyTorch expressions and their results:

```
>>> # Dot product, matrix product, and the shape of a
>>> # broadcast sum.
>>> import torch
>>> a = torch.tensor([0.25, -0.75]); b = torch.tensor([4.0, 8.0])
>>> torch.dot(a, b).item()
-5.0
>>> (a * b).sum().item()
-5.0
>>> left = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
>>> right = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
>>> left @ right
tensor([[ 4.,  5.],
        [10., 11.]])
>>> (torch.ones(2, 3) + torch.ones(3)).shape
torch.Size([2, 3])
```

:::table +header
*
  * operation
  * TorchLean
  * PyTorch
*
  * elementwise sum
  * `x + y`
  * `x + y`
*
  * elementwise product
  * `Tensor.mul x y`
  * `x * y`
*
  * dot product
  * `Tensor.sum (Tensor.mul x y)`
  * `torch.dot(x, y)`
*
  * matrix product
  * `Tensor.matmul a b`
  * `a @ b`
*
  * matrix times vector
  * `Tensor.matmul a v`
  * `a @ v`
*
  * sum, mean
  * `Tensor.sum t`, `Tensor.mean t dims keepdim`
  * `t.sum()`, `t.mean(dims, keepdim)`
*
  * rectified linear unit
  * `Tensor.relu t`
  * `torch.relu(t)`
*
  * reshape
  * `Tensor.reshape t (target := [3, 2])`
  * `t.reshape(3, 2)`
*
  * broadcast a row
  * `Tensor.repeatLeading 2 r`
  * implicit in `m + r`
:::

# Indexing

A coordinate into a shape has its own type, `Shape.Coord`, computed from the shape:

```lean (name := langCoord)
-- A complete coordinate has one bounded index per axis and
-- reaches one scalar.
#check (point : Shape.Coord [2] → Float)
#eval point (0, ())
#eval left (1, (2, ()))
```

```leanOutput langCoord
point.get : Shape.Coord [2] → Float
```

```leanOutput langCoord
0.250000
```

```leanOutput langCoord
6.000000
```

A coordinate for `[2]` is a `Fin 2` paired with the unit value, and a coordinate for `[2, 3]` is a
`Fin 2` paired with a coordinate for `[3]`, which is why the second read is written `(1, (2, ()))`.
Unfolding the coordinate type gives this nested pair:

```lean (name := langCoordUnfold)
example : Shape.Coord [2] = (Fin 2 × PUnit) :=
  rfl
```

`Fin n` pairs a natural number with a proof that it is below `n`. `PUnit` ends the coordinate tuple
(a matrix coordinate has a bounded row index and a bounded column index before it). Here `rfl`
unfolds the coordinate type. A lookup carries the bounds with its indices and needs no further
check.

A numeral at a `Fin` type needs care, however:

```lean (name := langWrap)
-- A numeral in Fin 2 wraps modulo two, so this is not a
-- checked lookup of index five.
#eval point (5, ())
```

```leanOutput langWrap
-0.750000
```

A length-two vector has no entry `5`. The numeral `5` was elaborated at type `Fin 2`, and Lean's
`OfNat` instance for `Fin` reduces numerals modulo the bound, so `5` became `1` and the lookup read
the last entry. The access is in range, but it need not be the coordinate the programmer intended.

A `Fin 2` value carries a proof that its natural number is below two, but it doesn't record whether
that number came from a wrapped numeral. For coordinates supplied as natural numbers at run time,
the checked accessor reports an out-of-range coordinate as a failure:

```lean (name := langAtQuestion)
-- Natural-number coordinates either find an entry or
-- return none.
#eval Tensor.get? left [1, 2]
#eval Tensor.get? left [5, 0]
```

```leanOutput langAtQuestion
some 6.000000
```

```leanOutput langAtQuestion
none
```

The first list names a valid row and column and returns `some 6`. Row five in the second list
exceeds the two rows of the matrix, so it returns `none`. This is the interface for coordinates read
from a file or supplied by a user, where an out-of-range coordinate should fail.

PyTorch raises `IndexError: index 5 is out of bounds for dimension 0 with size 2` for the same
index. The checked Lean accessor returns an `Option Float`, `some` with a value or `none` for an
invalid coordinate, so a caller has to handle both cases to obtain a `Float`.

# Shape Errors

Each of the next three named blocks is required to fail during the guide build, and its diagnostic
is checked against the output shown.

First, a literal whose length doesn't match its shape:

```lean +error -keep (name := langBadLiteral)
-- Three entries cannot inhabit a length-two tensor.
def tooLong : Tensor Float [2] := [1.0, 2.0, 3.0]
```

```leanOutput langBadLiteral
tensor literal has leading dimension 3, but the expected leading dimension is 2
```

The tensor literal elaborator in
{src "TorchLean/Tensor/Literal.lean"}[TorchLean/Tensor/Literal.lean] checks the dimensions against
the expected tensor type and reports the mismatch.

Second, two tensors that must have the same shape and don't. This helper uses one shape variable
for both arguments, which is how a type says "the same shape":

```lean (name := langRequireSame)
-- One shape variable constrains both arguments, without
-- inspecting their values.
def requireSameShape {s : Shape}
    (_left _right : Tensor Float s) : Unit :=
  ()
```

```lean +error -keep (name := langBadSame)
-- The first argument fixes shape [2], so the length-three
-- second argument is rejected.
def mismatch := requireSameShape point rowVector
```

```leanOutput langBadSame (whitespace := lax)
Application type mismatch: The argument
  rowVector
has type
  Tensor Float [3]
but is expected to have type
  Tensor Float [2]
in the application
  requireSameShape point rowVector
```

Third, composed layers carry the same requirement. This model connects matching widths:

```lean (name := langModel)
def primerModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]

#check nn.build 2026 primerModel
```

```leanOutput langModel (whitespace := lax)
nn.build 2026 primerModel : nn.Sequential [2] [1]
```

The first linear layer maps a length-two vector to length eight, `nn.op .relu` preserves that
shape, and the second layer maps length eight to length one. Changing `8` to `7` in the final
layer:

```lean +error -keep (name := langBadWidth)
-- The second linear layer cannot consume the eight entries
-- produced before it.
def badModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 7 1
  ]
```

```leanOutput langBadWidth (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [7], but layer 1 outputs [8].
Change layer 2's input shape or insert a layer that converts [8] to [7].
```

The diagnostic names the composition boundary with incompatible shapes: layer 1 outputs `[8]` and
layer 2 expects `[7]`. Since `nn.op .relu` preserves its input shape, the width `7` of the final
layer also constrains the shape of the activation. Changing widths requires an operation whose type
connects them.

## Shape Errors In PyTorch

PyTorch checks the same mismatch when the model receives an input:

```
>>> # Construction succeeds. The first forward call exposes
>>> # the incompatible hidden widths.
>>> import torch, torch.nn as nn
>>> net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(7, 1))
>>> net
Sequential(
  (0): Linear(in_features=2, out_features=8, bias=True)
  (1): ReLU()
  (2): Linear(in_features=7, out_features=1, bias=True)
)
>>> net(torch.zeros(1, 2))
RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x8 and 7x1)
```

Construction allocates the parameters without executing the composition, so the error appears at
the first forward pass. The timing matters most when the invalid operation is in a conditional
branch:

```
>>> # Only the matrix product in the first branch needs the
>>> # incompatible extent seven.
>>> def scale(x, flag):
...     if flag:
...         return x @ torch.zeros(7, 1)
...     return x * 2.0
...
>>> scale(torch.zeros(1, 2), False).shape
torch.Size([1, 2])
>>> scale(torch.zeros(1, 2), True)
RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x2 and 7x1)
```

The first call succeeds because it takes the `flag=False` branch, and a test covering only that
branch never executes the invalid operation.

Lean elaborates both branches of an `if`. In a version written with shape-indexed tensor
operations, each branch must satisfy the shape contracts of its operations and return the required
type, so those contracts are checked even for a branch that never runs. The check doesn't establish
other properties of the branch, such as the intended values or the correctness of a native
implementation.

# Structures

A structure groups named fields, such as the learning rate and the other settings of a trainer:

```lean (name := langAffine)
-- An affine function's two coefficients, evaluated at one
-- input.
structure Affine where
  weight : Float
  bias : Float
deriving Repr

def Affine.forward (p : Affine) (x : Float) : Float :=
  p.weight * x + p.bias

#eval Affine.forward { weight := 1.5, bias := -0.5 } 2.0
```

```leanOutput langAffine
2.500000
```

`deriving Repr` asks Lean to generate the printing code, so `#eval` on an `Affine` value would show
its fields. `Affine.forward` can also be called as `p.forward x`: a function in the `Affine`
namespace can take its `Affine` argument through dot notation, and TorchLean's session and trainer
APIs use that convention throughout.

A trainer configuration uses the same record syntax:

```
-- The loss, the Adam learning rate and the initialization
-- seed.
{ objective := .mse
  optimizer := optim.adam { lr := 0.03 }
  seed := 2026 }
```

Lean recovers the type of this literal from the expected type at the call site. The same expected
type lets `.mse` name the loss: Lean looks up `mse` in `autograd.Model.Loss`, the type of the
`objective` field, just as `.cuda` names `Backend.Device.cuda` where a device is expected.

# Inductive Types

An `inductive` type lists the possible forms of a value:

```lean (name := langReduction)
inductive Reduction where
  | mean
  | sum

def reductionName : Reduction → String
  | .mean => "mean"
  | .sum => "sum"

#eval reductionName .mean
```

```leanOutput langReduction
"mean"
```

`reductionName` has one branch for each constructor. Omitting a case leaves the function undefined
for that alternative, and Lean reports it:

```lean +error -keep (name := langMissing)
-- Without the sum case the definition is incomplete, before
-- any call runs.
def partialName : Reduction → String
  | .mean => "mean"
```

```leanOutput langMissing (whitespace := lax)
Missing cases:
Reduction.sum
```

TorchLean's devices (`Backend.Device`) and its operators (`TorchLean.Op`, indexed by input and
output ports) are inductive types too. Adding a constructor makes every match that lists only the
old cases fail to elaborate. A wildcard branch stays exhaustive, so its fallback needs review when
the alternatives change.

Exhaustiveness guarantees that every case has a branch. Whether an unsupported combination returns
an error is up to the implementation of that branch, not the type checker.

# Implicit Arguments And Instances

In `requireSameShape` above, the shape `s` in curly braces is written once and used twice. Callers
can usually omit it: Lean infers it from the first tensor and requires the second to match.

Square brackets introduce instance arguments, which Lean fills by instance search rather than by
unification:

```lean (name := langClasses)
-- Ask for a way to print α. At Nat, instance search
-- supplies it.
def showTwice {α : Type} [ToString α] (x : α) : String :=
  toString x ++ ", " ++ toString x

#eval showTwice 7
```

```leanOutput langClasses
"7, 7"
```

Lean infers `Nat` from the argument seven and then finds a `ToString Nat` instance. The `Storage α`
argument in the first `#check` on this page works the same way: it supplies the operations for
storing tensor entries. TorchLean also requests arithmetic, decidable shape equality and printing
through instances.

This lets one definition serve `Float` tensors at run time and real-valued tensors in proofs. The
operations alone don't supply algebraic laws, though: a theorem that uses associativity must obtain
that law from its scalar type or from a hypothesis. Replacing reals with floats can preserve the
structure of a program while changing which theorems hold.

# Scalar Types

A declaration such as

```lean (name := langPreserve)
-- The output has the scalar type and the shape of the
-- input.
def preserveShape {α : Type} (x : Tensor α [2]) := x
```

can be instantiated with `Float`, with `Rat` or with FloatLib's binary32. Within one instantiation
the input and the output have the same `α`, so nothing in the type lets a computation start in one
element type and finish in another. {ref "tensors-shapes"}[Tensors] covers scalar types and the
`Storage` interface.

# Programs, Propositions, And Proofs

Lean uses one language for programs and for claims about programs. Types distinguish computing a
result, stating a proposition and proving it.

A definition that returns data computes:

```lean (name := langData)
def outputWidth : Nat :=
  Shape.size [1]

#eval outputWidth
```

```leanOutput langData
1
```

A definition that returns a `Prop` states a claim without proving it:

```lean (name := langProp)
def HasOneOutput : Prop :=
  outputWidth = 1
```

`HasOneOutput` names the proposition. A proof is a term of that type:

```lean (name := langTheorem)
theorem hasOneOutput : HasOneOutput := by
  rfl
```

`rfl` closes the goal because both sides reduce to the same natural number. When Lean accepts the
declaration, the kernel has checked a proof of exactly `outputWidth = 1`. `#print axioms` shows what
the proof relies on:

```lean (name := langAxioms)
#print axioms hasOneOutput
```

```leanOutput langAxioms
'hasOneOutput' does not depend on any axioms
```

`#print axioms` lists the axioms a theorem depends on, including those reached through other
declarations. A proof that uses `sorry` depends on a placeholder axiom that appears in this list,
so inspecting the list is one part of auditing a result.

Mathematical results usually depend on the standard logical foundations:

```lean (name := langAxiomsMathlib)
#print axioms Tensor.mean_finRange_item
```

```leanOutput langAxiomsMathlib (whitespace := lax)
'TorchLean.Tensor.mean_finRange_item' depends on axioms:
[propext, Classical.choice, Quot.sound]
```

Here `propext` identifies logically equivalent propositions, `Classical.choice` chooses an element
from a proof of existence, and `Quot.sound` supports quotient constructions. These are the standard
foundations used throughout Mathlib {Informal.citep mathlib2020}[], though individual theorems may
depend on fewer of them.

Auditing a result means reading its conclusion and hypotheses alongside this list and checking for
unexpected axioms or unfinished proofs. The report concerns the named theorem only, so it says
nothing about a compiler or a foreign kernel outside the theorem's statement.

The next example applies a library theorem that relates a public operation to its definition:

```lean (name := langBridge)
-- Where the sum of the squared differences is finite, the
-- mean squared error is that sum divided by the element
-- count.
example (finite : Context.isFinite (Tensor.sum
      ((point - origin) * (point - origin))) = true) :
    Tensor.mseLoss point origin =
      Tensor.sum ((point - origin) * (point - origin)) /
        (Tensor.meanDenominator [2] : Float) :=
  Tensor.mseLoss_of_isFinite point origin finite
```

`Tensor.mseLoss_of_isFinite` selects the ordinary branch of the definition: when the sum of the
squared differences is finite, it is divided once by the element count. The equality follows from
the definition, without a tolerance or a numerical evaluation, so the program and the proof use the
same definition. A sum that overflows while every difference is finite takes the other branch,
which divides one factor of each square by the count before adding. Relating either computation to
an ideal real mean, or to a native reduction with another evaluation order, requires a further
theorem. {ref "spec-layer"}[Mathematical Specification] explains which connections follow by
unfolding and which need additional proofs.

Verification keeps the same separation. An interval pass computes a candidate output box: it is a
program, and running it produces data. A predicate states that the box contains every semantic
output: it is a proposition. A soundness theorem proves the predicate under stated assumptions. So
returning a candidate box doesn't by itself establish containment; that comes from the theorem and
its hypotheses.

# Effects And IO

A pure function returns its value directly:

```lean (name := langIncrement)
def increment (n : Nat) : Nat :=
  n + 1
```

Printing is an effect, and the result type says so:

```lean (name := langPrint)
def printIncrement (n : Nat) : IO Unit := do
  IO.println s!"next = {increment n}"

#eval printIncrement 4
```

```leanOutput langPrint
next = 5
```

`IO Unit` describes an action whose return value carries no data. The text `next = 5` is printed as
an effect, but `printIncrement` doesn't return that string. A training script likewise prints losses
separately from returning the trained model that a later prediction needs.

The `do` block sequences actions, and `s!"..."` is string interpolation. Training sessions,
checkpoint access, subprocess calls and native runtime entry points live in `IO`, while shape
calculations and mathematical specifications are pure. External data needed by a pure
specification is passed as an argument, where it can also appear in the statement of a theorem.

In an executable module, an entry point such as `main : List String → IO UInt32` receives the
command-line arguments and performs the run. This is how `scripts/lake.sh exe torchlean` reaches
the examples.

# Immutability And Storage Reuse

The tensor updates on this page return new values and leave earlier values intact. That semantics
doesn't require copying the whole buffer on every update: Lean's compiler can update a uniquely
referenced object in place, as described in *Counting Immutable Beans*
{Informal.citep immutablebeans2019}[]. Allocation, index calculation and reference-counting overhead
still depend on the operation.

The two loops below update entry zero repeatedly with two ownership patterns. The first keeps no
reference to the previous value, which permits reuse when the buffer is uniquely owned. The second
keeps `original` alive across the updates and must preserve its contents:

```lean (name := langReuse)
-- Replace the current tensor, or update copies of an
-- original that every iteration reads.
def unsharedUpdates (steps : Nat) : IO Float := do
  let mut t : Tensor Float [65536] :=
    Tensor.full [65536] 0.0
  for i in [0:steps] do
    t := t.set (0, ()) (Float.ofNat i)
  pure (t (0, ()))

def sharedUpdates (steps : Nat) : IO Float := do
  let original : Tensor Float [65536] :=
    Tensor.full [65536] 0.0
  let mut last := 0.0
  for i in [0:steps] do
    let next := original.set (0, ()) (Float.ofNat i)
    last := next (0, ())
  pure last
```

Both functions return zero for zero updates and otherwise the last assigned index as a Float. The
return values hide the storage difference. Timing both with `IO.monoNanosNow` at two tensor sizes,
and reporting the device and the update count, shows whether the cost grows with the amount of data
copied (`#eval` and a compiled executable can have different costs). The loops are an experiment,
and we don't report a timing for them here.

A retained value also matters for differentiation, since the backward computation may need a value
from the forward pass. PyTorch tracks mutation constraints and rejects, for example, this update:

```
>>> # An in-place update of a view of this leaf is rejected
>>> # while gradient tracking is enabled.
>>> w = torch.zeros(4, requires_grad=True)
>>> w[0] = 1.0
RuntimeError: a view of a leaf Variable that requires grad is being used in an
in-place operation.
```

PyTorch rejects this in-place update of a view of a leaf that requires gradients, even before any
forward computation has been recorded. With TorchLean's immutable tensor interface, a reference held
by the tape keeps the old value available, and storage reuse has to respect that sharing: an update
can't overwrite a buffer while another reference still needs its contents.

# Reading Types

Long TorchLean types are easier to read from the result backwards. Take one from earlier:

```
-- A [2]-to-[4] sequential model produced by a seeded
-- builder.
nn.linear 2 4 :
  nn.Builder (nn.Sequential [2] [4])
```

It says three things:

1. the result, once built, is an `nn.Sequential`
2. that model maps a length-two vector to a length-four vector
3. producing it happens in `nn.Builder`, because initialization consumes deterministic seeds and the
   builder threads them.

Similarly, `Trainer.create model : Trainer σ τ` says that construction returns a trainer whose
model has input shape `σ` and output shape `τ`, and every later method call keeps those two
indices. They connect the dataset and the prediction methods to the interface of the model.

# Elaboration Errors

Elaboration messages can be noisy when they show generated names, metavariables and qualified
internal constants. A reliable reading order:

- find *has type*: that's the value you supplied
- find *but is expected to have type*: that's the interface it has to satisfy
- compare the two from the outside in, and stop at the first shape, element type or namespace where
  they differ
- leave everything with a `✝` or a `?m.` in it until the end, since those are generated names and
  unsolved holes, not things you wrote.

For model composition, work left to right and compare the output of each layer with the input of
the next. For tensors, compare the element type as well as the dimension list: `Tensor Float [2]`
against `Tensor Rat [2]` is an element-type mismatch, not a shape mismatch. For training, check
that the target shape of the dataset agrees with the output shape of the model and with the
objective.

When an expression is too large to read, split it. Name a subexpression with `def`, ask for its
type with `#check` (hover in the editor gives the same information), and compose the pieces one at
a time.

# Further Reading

- [Functional Programming in Lean](https://lean-lang.org/functional_programming_in_lean/)
  introduces Lean as a programming language, including `do` notation and `IO`.
- [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) introduces
  dependent type theory, propositions as types and tactics.
- The [Lean language reference](https://lean-lang.org/doc/reference/latest/) gives the precise
  syntax and semantics.
- The language paper {Informal.citet lean4}[] describes the design of Lean 4, including the
  extensible elaborator that `nn.Sequential!` and the tensor literal build on.
- [Mathematics in Lean](https://leanprover-community.github.io/mathematics_in_lean/) is the
  standard introduction to writing proofs with Mathlib {Informal.citep mathlib2020}[].
- The reference-counting paper {Informal.citet immutablebeans2019}[] is the background for the
  ownership examples above.

Sources:

- {src "TorchLean/Tensor/Operations.lean"}[TorchLean/Tensor/Operations.lean] for the elementwise
  operations and `repeatLeading`,
  {src "TorchLean/Tensor/Contract.lean"}[TorchLean/Tensor/Contract.lean] for `matmul` and
  `Shape.MatmulLayout`, and
  {src "TorchLean/Tensor/Datatype.lean"}[TorchLean/Tensor/Datatype.lean] for `get?`
- {src "TorchLean/Tensor/Reduce.lean"}[TorchLean/Tensor/Reduce.lean] for `sum`, `dot`, `mean` and
  the mean squared error
- {src "TorchLean/Tensor/Rep/Reindex.lean"}[TorchLean/Tensor/Rep/Reindex.lean] for `reshape`
- {src "TorchLean/Tensor/Shape.lean"}[TorchLean/Tensor/Shape.lean] for shapes and coordinates
- {src "TorchLean/Tensor/Literal.lean"}[TorchLean/Tensor/Literal.lean] for the tensor literal
  elaborator and its error messages
- {src "TorchLean/NN/README.md"}[TorchLean/NN/README.md] for the modules of the application
  interface.

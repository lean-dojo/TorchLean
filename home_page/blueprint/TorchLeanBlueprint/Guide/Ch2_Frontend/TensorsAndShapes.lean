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
import FloatLib
import TorchLean.Tensor.Algebra
import TorchLean.Tensor.Algebra.Real
import TorchLean.Tensor.LinearAlgebra.Norm
import TorchLean.Tensor.Factorization.Orthonormal
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Shape (size)
open FloatLib.Floats (ExecFloat)

-- Verso compares `leanOutput` blocks against the real compiler message. Two of the
-- signatures below are wider than this file's 100-column limit, so those blocks ask
-- for `whitespace := lax`, which ignores where the expected text was wrapped. The
-- rendered page still shows the message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the tensor type, its storage, shapes, indexing and tensor operations. -/

#doc (Manual) "Tensors" =>
%%%
tag := "tensors-shapes"
file := "Tensors"
%%%

A TorchLean tensor is a structure indexed by a scalar type and a shape. The definitions in
{src "TorchLean/Tensor/Shape/Coord.lean"}[`Tensor/Shape/Coord.lean`] and
{src "TorchLean/Tensor/Rep.lean"}[`Tensor/Rep.lean`] are:

```lean -show
namespace TensorDefinitionInGuide
universe u
```

```lean
/-- A tensor shape, listed from the outermost axis to the
innermost axis. -/
abbrev Shape := List Nat

/--
A tensor of shape `shape`: one row-major buffer selected by
`Storage α` whose length the shape certifies. The storage
instance decides whether scalar values are unboxed.

The proof is erased by code generation. At runtime a tensor
is therefore its selected native buffer, rather than a
coordinate closure or a second semantic representation.
-/
structure Tensor (α : Type u) (shape : Shape)
    [storage : Storage α] where
  /-- Contiguous row-major scalar storage. -/
  buffer : storage.Buffer
  /-- The storage has exactly one entry for every coordinate
  of the shape. -/
  size_eq : storage.size buffer = Shape.size shape
```

```lean -show
end TensorDefinitionInGuide
```

TorchLean represents tensors using a scalar type `α` and a shape `shape : Shape`. The `Storage`
typeclass abstracts the underlying representation, while `size_eq` establishes that the number of
stored elements agrees with the tensor's shape. Consequently, shape constraints can be expressed in
the types of tensor operations and checked during elaboration.

A batch of eight RGB images of 32 by 32 pixels, in the layout `[batch, channel, height, width]`,
has this type:

```lean (name := tensorBatchType)
-- Batch, channel, height, width.
def imageBatch : Tensor Float [8, 3, 32, 32] :=
  Tensor.zeros [8, 3, 32, 32]

#check imageBatch
```
```leanOutput tensorBatchType
imageBatch : Tensor Float [8, 3, 32, 32]
```

When one layer produces eight features and the next expects seven, the mismatch is a type error in
the model definition, reported before any data is loaded. The same typed tensors can be used in
theorem statements, for example to state which input coordinates contribute to one output of a
convolution.

The examples on this page elaborate with these imports:

```
-- The builder and execution modules also bring in the tensor
-- constructors and the shape notation.
import TorchLean.NN.Builder
import TorchLean.NN.Sequential.Execution
```

The theorem examples also need `TorchLean.Tensor.Algebra` and `TorchLean.Tensor.Reduce.Sum`, and
the binary32 and binary128 examples need `FloatLib`. We write `ExecFloat` for
`FloatLib.Floats.ExecFloat`.

# Tensor Type

`Shape.size` is the product of the dimensions, and the empty product is one, so the buffer of a
`Tensor Float [2, 3]` has six entries. Code generation erases the proof `size_eq`, so at run time a
tensor is just its buffer. The buffer type comes from the `Storage α` instance: `Float` tensors
store a packed `FloatArray` and `UInt8` tensors a `ByteArray`. Every other scalar type stores an
`Array α`, through the low-priority fallback instance or, as for `Float32`, the 16-bit formats and
the configured FloatLib formats, an instance built from it
({src "TorchLean/Tensor/Storage.lean"}[`Tensor/Storage.lean`]).

The scalar type is an ordinary parameter. Native `Float` runs a computation, `ℝ` states its
mathematical meaning in a proof, and FloatLib's `ExecFloat.Binary 8 23` executes IEEE binary32 at
the bit level. The shape argument is the same in each case:

```lean
-- Lean `Float` values.
example : Type := Tensor Float [4, 2]

-- Mathematical real numbers, for proofs.
example : Type := Tensor ℝ [4, 2]

-- Explicit binary32 bit-level execution.
example : Type := Tensor (ExecFloat.Binary 8 23) [4, 2]

-- A rank-zero `Float` tensor.
example : Type := Tensor Float []
```

Shape-polymorphic code takes the whole shape as a variable, as in `Tensor α s`. A shape is only a
list of dimensions: it carries no element type. Lean takes the element type from the first
argument of `Tensor`, or infers it from the right-hand side when the annotation is omitted.

# Shapes

Shape literals list the dimensions from the outermost axis to the innermost one:

```lean
-- `[]` has no axes and one entry. It is not `[0]`.
def rankZeroShape : Shape := []
def vectorShape : Shape := [4]
def matrixShape : Shape := [3, 2]
def rankFourShape : Shape := [8, 3, 32, 32]
```

Shapes print in the same bracket notation, so editor output, diagnostics and `repr` never show the
list constructors. Concatenation, axis lookup and size calculation all work on this list
representation.

A rank-zero tensor is written as an ordinary numeral, interpreted at its annotated scalar type:

```lean
def threshold : Tensor Float [] := 0.5
def exactCount : Tensor Rat [] := 3
```

The empty shape has exactly one coordinate (the empty choice of axis positions), which is why `[]`
is the shape of a scalar. It differs from `[0]`, a vector with no entries. A loss function returns
a `Tensor α []` however many axes its inputs have. A rank-zero tensor prints as its value, without
brackets:

```lean (name := thresholdEval)
#eval threshold
```
```leanOutput thresholdEval
0.500000
```

```lean (name := exactCountEval)
#eval exactCount
```
```leanOutput exactCountEval
3
```

What each axis means is a convention of the operation or model that consumes the tensor.
`[batch, channel, height, width]` and `[batch, height, width, channel]` are two layout
conventions over the same tensor type {Informal.citep resnet2016}[]. The same tensor type
represents token sequences {Informal.citep transformer2017}[], PDE grids
{Informal.citep fno2021}[], volumetric data, batched matrices and other scientific coordinate
systems.

# From Coordinates To Buffer Offsets

A tensor has one coordinate per axis, while its buffer is flat. In row-major order the last index
varies fastest, so in a matrix with three columns the coordinate `(1, 2)` is at offset
`3 · 1 + 2 = 5`. `Shape.Coord.linearize` maps a coordinate to a flat offset of type
`Fin (Shape.size s)`, and the proof `size_eq` turns that bound into a bound on the buffer.

Each axis is indexed by `Fin n`, which carries the bound `i < n`. The coordinate type of a shape
pairs an index for the first axis with a coordinate for the remaining axes, and ends at `PUnit`,
which has exactly one inhabitant. So a scalar tensor has one coordinate, and an axis of length zero
makes the coordinate type empty.

```lean -show
namespace TensorCoordinatesInGuide
abbrev Shape := TorchLean.Shape
```

```lean
def Shape.Coord : Shape → Type
  | [] => PUnit
  | n :: s => Fin n × Coord s
```

```lean -show
end TensorCoordinatesInGuide
```

`Tensor.get` linearizes a coordinate into a bounded flat index and reads the buffer with
`getFlat`, which uses `size_eq` to show that the index is in range. A `CoeFun` instance lets us
write `t i` for `t.get i`.

```lean -show
namespace TensorReadInGuide
open TorchLean.Shape (Coord)
universe u
abbrev Tensor := @TorchLean.Tensor
```

```lean
def get {α : Type u} [Storage α] {s : Shape}
    (x : Tensor α s) (i : Coord s) : α :=
  x.getFlat (Coord.linearize i)
```

```lean -show
end TensorReadInGuide
```

`Tensor.ofCoordFn` builds a tensor from a function on coordinates, evaluating it once per
coordinate in row-major order. Here the coordinate `(1, 2)` linearizes to offset 5, and the
function read and the flat buffer agree on its value:

```lean (name := tensorViews)
def storageGrid : Tensor Nat [2, 3] :=
  Tensor.ofCoordFn fun (row, column, _) =>
    3 * row.val + column.val + 1

-- Row one and column two, followed by the unit that ends
-- the coordinate tuple.
def storageIndex : Shape.Coord [2, 3] := (1, 2, ())

#eval (Shape.Coord.linearize storageIndex).val
#eval storageGrid storageIndex
#eval storageGrid.toArray
```

```leanOutput tensorViews
5
```
```leanOutput tensorViews
6
```
```leanOutput tensorViews
#[1, 2, 3, 4, 5, 6]
```

## Tensor Extensionality

Two tensors of the same shape are equal when they agree at every coordinate. `Tensor.ext` states
this, and `Tensor.get_ofCoordFn` says that reading a tensor built from a function returns that
function's value. Together they show that rebuilding a tensor from its reads gives the tensor back:

```lean
example {α : Type} [Storage α] {s : Shape}
    (t : Tensor α s) :
    Tensor.ofCoordFn (fun i => t i) = t := by
  apply Tensor.ext
  intro i
  exact Tensor.get_ofCoordFn _ i
```

Proofs about an operation such as `map` usually work at an arbitrary coordinate in this way. The
array view `t.toArray` is for comparing storage implementations and for APIs that expect an array,
and it can allocate for packed storage.

`Tensor.map` changes the element type and keeps the shape:

```lean (name := mapSignature)
#check Tensor.map
```
```leanOutput mapSignature (whitespace := lax)
TorchLean.Tensor.map.{u, v} {α : Type u} [Storage α] {β : Type v} [Storage β]
  {shape : Shape} (f : α → β) (tensor : Tensor α shape) :
  Tensor β shape
```

`shape` is bound once and appears in both the argument and the result, so the result shape is
fixed by the type and no run-time check is involved. The two `Storage` arguments allow the input
and output to use different physical representations: at each coordinate `map` reads an `α`,
applies `f` and stores a `β`, so a numeric conversion changes the storage while every entry keeps
its coordinate. The implementation traverses the row-major entries once.

# Tensor Literals And Shape Checking

Nested list literals are checked against the expected type, which fixes both the nesting depth and
the length of every row:

```lean
def scores : Tensor Float [2, 2] :=
  [[1.0, 2.0], [3.0, 4.0]]

def corrections : Tensor Float [2, 2] :=
  [[0.2, -0.1], [0.0, 0.3]]

def adjusted : Tensor Float [2, 2] :=
  scores + corrections
```

Both operands have shape `[2, 2]`, so `+` adds entries at equal coordinates and no axis is
broadcast. The entry at row zero, column one is `2.0 + (-0.1)`, printed below as `1.900000`.
Tensors have a shape-aware `Repr` instance, so `#eval` prints them nested by axis:

```lean (name := scoresEval)
#eval scores
```
```leanOutput scoresEval
[[1.000000, 2.000000], [3.000000, 4.000000]]
```

```lean (name := adjustedEval)
#eval adjusted
```
```leanOutput adjustedEval
[[1.200000, 1.900000], [3.000000, 4.300000]]
```

In an `IO` program, `IO.println (reprStr adjusted)` prints the same text. Conversion to another
container goes through one typed function, `Tensor.to value TargetType`, which is meant for
serialization and interoperability:

```lean (name := adjustedArray)
-- The array is in row-major order and has no shape.
#eval Tensor.to adjusted (Array Float)
```
```leanOutput adjustedArray
#[1.200000, 1.900000, 3.000000, 4.300000]
```

The flat array shows the row-major order: the last index varies fastest, giving
`1.2, 1.9, 3.0, 4.3`. `Tensor.to` also accepts `List Float` and
`Vector Float (Shape.size [2, 2])`, whose type records the element count, and the packed targets
`FloatArray` for `Float` and `ByteArray` for `UInt8`.

Rank-zero tensors are the only literals without brackets:

```lean
def loss : Tensor Float [] := 1.25
def exactLoss : Tensor Rat [] := 5
```

A literal can fail in two independent ways: it can be ragged, or it can be rectangular with the
wrong nesting. Lean rejects both during elaboration.

```lean +error (name := ragged)
-- The second row has one entry. The shape requires two.
example : Tensor Float [2, 2] :=
  [[1.0, 2.0], [3.0]]
```
```leanOutput ragged
tensor literal has leading dimension 1, but the expected leading dimension is 2
```

The elaborator checks each row against the shape and reports the dimension it was checking when it
found the second row too short.

```lean +error (name := wrongAnnotation)
-- Four entries, but nested as a two-by-two matrix.
example : Tensor Float [4] :=
  [[1.0, 2.0], [3.0, 4.0]]
```
```leanOutput wrongAnnotation
tensor literal has leading dimension 2, but the expected leading dimension is 4
```

The second literal has four entries, but its outermost dimension has length two, while `[4]` is a
single axis of length four. Equal element counts allow an explicit reshape. They don't make a
matrix and a vector interchangeable.

When the element type is ambiguous, annotate it:

```lean
def exactGrid : Tensor Rat [2, 2] :=
  ([[1, 2], [3, 4]] : Tensor Rat [2, 2])
```

One-dimensional literals use a single pair of brackets:

```lean
def ramp : Tensor Float [4] := [0.0, 1.0, 2.0, 3.0]
```

Literals are for small hand-written data. `Tensor.zeros`, `Tensor.ones` and `Tensor.full` build
constant tensors. `Tensor.from` builds a tensor from a value already in memory, reading the shape
from the value itself, so it has no failure branch. `tensor.reshape` reinterprets an existing buffer
at another shape with the same number of entries. Loaders that receive a claimed shape from a file
or a network payload do need a check, described under Validating External Data below.

# Total Indexing

Indices have type `Fin n`, so the bound is established once, when the index is constructed, and
every consumer can use it without checking it again. Indexing a tensor along its first axis gives
a tensor over the remaining axes.

```lean
def counts : Tensor Nat [2, 2] :=
  [[1, 2], [3, 4]]

def rowIndex : Fin 2 := ⟨1, by decide⟩
def columnIndex : Fin 2 := ⟨0, by decide⟩
```

```lean (name := countsIndex)
#eval counts[rowIndex][columnIndex]
```
```leanOutput countsIndex
3
```

Here `by decide` proves each bound because it is a literal. Shape-polymorphic code passes a
hypothesis from the surrounding theorem instead. The first indexing step returns the row
`[3, 4]`, a `Tensor Nat [2]`, and the second returns the scalar `3 : Nat`. A function that takes an
arbitrary `Fin 2` can index without rechecking the bound, whichever of the two positions it
receives.

Applying a tensor to a complete coordinate, `tensor coordinate`, reads the scalar directly, while
chained indexing first constructs the selected row and so can cost an intermediate slice. The
updates `tensor.set coordinate value` and `tensor.modify coordinate f` return a new tensor of the
same type. Packed `Float` and `UInt8` tensors update with a native copy-on-write (which can reuse a
uniquely owned buffer), and other element types use the array-backed implementation. The simp
lemmas `Tensor.get_set_self` and `Tensor.get_modify_self` state
`(tensor.set coordinate value) coordinate = value` and
`(tensor.modify coordinate f) coordinate = f (tensor coordinate)`, and `Tensor.get_set_ne` states
that the other coordinates are unchanged.

Coordinates given as unchecked lists go through a validation boundary: `tensor.get? [...]`,
`tensor.set? [...] value` and `tensor.modify? [...] f` return `none` when the rank or a bound is
wrong.

Total indexing is also what proofs by induction on the leading axis use: a theorem introduces an
arbitrary valid index and applies its induction hypothesis to the smaller tensor selected there.

# Elementwise Arithmetic And The Dot Product

`+`, `-`, `*` and `/` act entrywise on tensors of equal shape. `Tensor.add`, `Tensor.sub`,
`Tensor.mul` and `Tensor.div` are the named forms. In particular `*` is the Hadamard product, not a
matrix product:

```lean
def weights : Tensor Float [3] := [0.5, -1.5, 2.0]
def features : Tensor Float [3] := [4.0, 2.0, 1.0]
```

```lean (name := pairwiseProducts)
#eval weights * features
```
```leanOutput pairwiseProducts
[2.000000, -3.000000, 2.000000]
```

`Tensor.sum` reduces all entries to one scalar:

```lean (name := reducedProducts)
#eval Tensor.sum (weights * features)
```
```leanOutput reducedProducts
1.000000
```

The dot product is defined as exactly this composite, `Tensor.sum (a * b) order`
({src "TorchLean/Tensor/Reduce.lean"}[`Tensor/Reduce.lean`]):

```lean (name := dotProduct)
#eval weights.dot features
```
```leanOutput dotProduct
1.000000
```

```lean (name := dotSignature)
#check @Tensor.dot
```
```leanOutput dotSignature (whitespace := lax)
@Tensor.dot : {α : Type} → [inst : Storage α] →
  [Add α] → [Mul α] → [Zero α] →
    {s : Shape} → Tensor α s → Tensor α s →
      optParam Tensor.ReduceOrder Tensor.ReduceOrder.leftFold → α
```

The shape `s` is arbitrary, so `Tensor.dot` is the sum of entrywise products over all coordinates
and applies to matrices and higher-rank tensors as well as vectors. The result is a scalar `α`,
not a `Tensor α []`. The last argument is the reduction order: the left fold by default, and
`weights.dot features (order := .pairwise)` sums the products in a balanced tree instead.

The same three computations in PyTorch {Informal.citep pytorch2019}[]:

```
weights = torch.tensor([0.5, -1.5, 2.0])
features = torch.tensor([4.0, 2.0, 1.0])

weights * features          # tensor([ 2., -3.,  2.])
(weights * features).sum()  # tensor(1.)
torch.dot(weights, features) # tensor(1.)
```

`torch.dot` raises at run time unless both arguments are one-dimensional. `Tensor.dot` accepts
any shape and rejects operands of different shapes during elaboration. It also fixes the
reduction order: the default left fold visits the row-major coordinates from first to last.
Floating-point addition is not associative {Informal.citep goldberg1991}[], so two summation
orders define two different functions on floats, and fixing the order is what allows the
floating-point chapters to state error bounds for this particular sum.

## Dot-Product Theorems

Over a commutative semiring, the dot product is symmetric. The proof rewrites the executable
fold to the finite sum `∑ i, a i * b i` and applies symmetry there:

```lean
-- Rewrite both folds to the finite sum, then use its
-- symmetry.
example (a b : Tensor ℝ [3]) :
    a.dot b = b.dot a := by
  rw [Tensor.dot_eq_repDotProduct,
    Tensor.dot_eq_repDotProduct, Tensor.dot_comm]
```

`Tensor.dot_eq_repDotProduct`
({src "TorchLean/Tensor/Reduce/Sum.lean"}[`Tensor/Reduce/Sum.lean`]) rewrites the left fold
`Tensor.dot a b` to the coordinate sum `Tensor.dotProduct a b` over any `AddCommMonoid` with a
multiplication. `Tensor.dot_comm` is stated for that sum over a `CommSemiring` from Mathlib
{Informal.citep mathlib2020}[], so it applies to `ℝ`, `ℚ` and other commutative semirings. Rounded
floating-point arithmetic does not satisfy these hypotheses.

The two forms serve different purposes. The fold fixes the evaluation order used in floating-point
analysis, while the finite sum is what Mathlib's `Finset` lemmas and inductive proofs work with.
Their agreement is proved once, so later proofs can use either. For induction on the leading axis,
`Tensor.dot_eq_sum_unstack` splits the sum into the dot products of the slices.

{src "TorchLean/Tensor/Algebra.lean"}[`TorchLean/Tensor/Algebra.lean`] also proves
`dot_scale_left` and `dot_scale_right` for scalar multiples, `dot_add_left` and `dot_add_right`
for additivity, `dot_full_zero_left` and `dot_full_zero_right` for the zero tensor,
`dot_vector_eq_sum` for the ordinary finite sum over a vector, and `dot_contract_matvec`, the
adjoint identity used by the backward pass of a linear layer. Runtime dot and contraction kernels
are separate implementations, and their relation to this reference definition is a matter for
their contracts.

# Matrix Products

Matrix products contract an axis instead of matching one:

```lean
-- `direction` takes the difference of the first and last
-- columns.
def frame : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
def direction : Tensor Float [3] := [1.0, 0.0, -1.0]
def basis : Tensor Float [3, 2] :=
  [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
def rowWeights : Tensor Float [2] := [1.0, 1.0]
```

```lean (name := matvecEval)
#eval Tensor.matmul frame direction
```
```leanOutput matvecEval
[-2.000000, -2.000000]
```

```lean (name := matmulEval)
#eval Tensor.matmul frame basis
```
```leanOutput matmulEval
[[4.000000, 5.000000], [10.000000, 11.000000]]
```

The matrix-vector product subtracts the last entry of each row from the first: `1 - 3` and
`4 - 6`. In the matrix product, the first column of `basis` adds the first and third entries of
each row (`4` and `10`) and the second adds the second and third (`5` and `11`). The row axis of
`frame` survives with length two, and the column axis of the result has the length of the column
axis of `basis`.

```lean (name := vecmatEval)
#eval Tensor.matmul rowWeights frame
```
```leanOutput vecmatEval
[5.000000, 7.000000, 9.000000]
```

A vector on the left acts as a row, so `rowWeights` weights the two rows of `frame` and the result
is the vector of column sums `1 + 4`, `2 + 5`, `3 + 6`. A vector on the right, like `direction`,
acts as a column and weights the three columns.

`Tensor.matmul` determines its layout, a `Shape.MatmulLayout` instance, from the two operand
shapes. A `Tensor α [m, n]` and a `Tensor α [n, p]` give a `Tensor α [m, p]`, a vector on either
side drops its axis from the result, and batches of matrices are multiplied at each batch
coordinate. The optional last argument is the reduction order of each entry's sum. The inner
extent is a single variable `n`, so a mismatch is a type error rather than a run-time exception.
PyTorch's `torch.matmul` covers the same cases and selects among them from the ranks it sees at run
time.

# Whole-Tensor Reductions

`Tensor.sum` and `Tensor.mean` over all axes reduce a tensor to a scalar:

```lean (name := frameSum)
#eval Tensor.sum frame
```
```leanOutput frameSum
21.000000
```

```lean (name := frameMean)
-- Average over both axes and drop them from the result.
#eval Tensor.mean frame
  [⟨0, by decide⟩, ⟨1, by decide⟩] false
```
```leanOutput frameMean
3.500000
```

The sum is `1 + 2 + 3 + 4 + 5 + 6 = 21`, and the mean divides it by six. `Tensor.mean` takes the
axes to average as a list of `Fin 2` values, so every axis is in range by construction, and
`false` drops them from the result shape (PyTorch's `keepdim`). TorchLean's general tensor
operators name their axes the same way. On an empty tensor the mean divides by one and so returns
the zero sum (`Tensor.meanDenominator`). This is a totalized convention, not the statistical mean
of an empty sample. To get one value per row, reduce only the column axis, as `rowSums` does under
Checked Shape Patterns below.

# Broadcasting

TorchLean has no implicit broadcasting. Adding a vector to every row of `frame` with `+` is a type
error, because `+` requires two tensors of the same shape:

```lean +error (name := noBroadcast)
-- A vector and a matrix have different shapes even when
-- their trailing widths agree.
example := frame + direction
```
```leanOutput noBroadcast (whitespace := lax)
failed to synthesize instance of type class
  HAdd (Tensor Float [2, 3]) (Tensor Float [3])
    ?m.4

Hint: Type class instance resolution failures can be inspected
with the `set_option trace.Meta.synthInstance true` command.
```

The replication is written explicitly. `expand direction "column -> row column" with row := 2`
produces a `[2, 3]` tensor that `+` accepts, and the pattern states which axis is kept and which
is introduced. The shape patterns are described under Checked Shape Patterns below.

# Linear Layers And Prefix Dimensions

PyTorch's linear layer acts on the last axis and keeps all leading axes
{Informal.citep pytorch2019}[]. TorchLean states this rule in the layer's type:

```
[2]              -> [8]
[batch, 2]       -> [batch, 8]
[batch, time, 2] -> [batch, time, 8]
```

These are `nn.linear 2 8`, `nn.linear 2 8 [batch]` and `nn.linear 2 8 [batch, time]`. The prefix
defaults to `[]` and is not inferred from a surrounding model annotation. Any shape can be the
prefix, so one definition covers single examples, minibatches, sequences and higher-rank
collections.

The tensor-level `Tensor.linear` follows the same rule, acting on the last input axis and keeping
every leading axis:

```lean
def activations : Tensor Float [2, 4, 3] :=
  Tensor.zeros [2, 4, 3]
def projection : Tensor Float [5, 3] :=
  Tensor.zeros [5, 3]
def offset : Tensor Float [5] := Tensor.zeros [5]

def projected := (activations.linear projection offset).relu
```

```lean (name := projectedType)
#check projected
```
```leanOutput projectedType
projected : Tensor Float (Shape.replaceLast [2, 4, 3] 5)
```

Lean prints the shape as the unreduced expression `Shape.replaceLast [2, 4, 3] 5`, which is
definitionally equal to `[2, 4, 5]`. Each of the eight length-three vectors in `activations` is
multiplied by the same `[5, 3]` weight and receives the same bias, the leading positions are never
mixed, and ReLU acts entrywise. The values are zeros because only the shape matters here. Since
the shapes are definitionally equal, the literal annotation needs no proof:

```lean
-- `Shape.replaceLast [2, 4, 3] 5` reduces to `[2, 4, 5]`,
-- so no cast is needed.
def projectedAnnotated : Tensor Float [2, 4, 5] :=
  projected
```

The last extent of the input fixes the input width at three, the weight fixes the output width at
five, and `Tensor.linear` replaces only the last extent. A weight with the wrong input width is
rejected during elaboration, and the message names the failed obligation:

```lean +error (name := widthMismatch)
-- The weight expects input width four. The activations have
-- width three.
def wrongWeight : Tensor Float [5, 4] :=
  Tensor.zeros [5, 4]

example := activations.linear wrongWeight offset
```
```leanOutput widthMismatch (whitespace := lax)
failed to synthesize instance of type class
  Shape.EndsWith 4 [2, 4, 3]

Hint: Type class instance resolution failures can be inspected
with the `set_option trace.Meta.synthInstance true` command.
```

`Shape.EndsWith 4 [2, 4, 3]` is the unsatisfied requirement: the weight needs a last input width
of four and the activations have width three. The same check applies to whole models, where
`nn.Sequential!` reports the first pair of consecutive layers whose shapes disagree
({ref "torchlean-api"}[TorchLean API]).

# Reshaping

A reshape keeps the row-major sequence of entries and changes how it is indexed. For a reshape from
`[6]` to `[2, 3]`, the coordinate $`(i,j)` refers to the old flat position $`3i+j`. Lean checks
that both shapes have the same size.

```lean
def raw : Array Float :=
  #[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

def flat := Tensor.from raw

def grid : Tensor Float [2, 3] := flat.reshape [2, 3]
```

```lean (name := gridEval)
#eval grid
```
```leanOutput gridEval
[[1.000000, 2.000000, 3.000000], [4.000000, 5.000000, 6.000000]]
```

```lean (name := gridArray)
#eval Tensor.to grid (Array Float)
```
```leanOutput gridArray
#[1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000]
```

`Tensor.from raw` takes its length from the array and has type `Tensor Float [raw.size]`. For
`Float` it packs the boxed array into a `FloatArray`, and the reshape reuses that buffer without
copying. `Tensor.to grid (Array Float)` materializes a boxed array again, while a `FloatArray`
target returns the packed buffer. The array has no shape, so a consumer that wants the matrix
coordinates back needs the dimensions separately. CUDA tensors use a separate device
representation, connected to `Tensor` by checked upload and download.

# Checked Shape Patterns

A transpose and a reshape both take a `[2, 3]` matrix to shape `[3, 2]`, with the entries in
different positions. Named-axis patterns, in the style of einops, state where each axis goes, and
Lean checks the lengths. The syntax needs `open scoped TorchLean.Einops`.

```lean
open TorchLean.Tensor
open scoped TorchLean.Einops

def matrix : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def right : Tensor Float [3, 4] :=
  [[1.0, 0.0, 0.0, 1.0],
   [0.0, 1.0, 0.0, 1.0],
   [0.0, 0.0, 1.0, 1.0]]

def transposed :=
  rearrange matrix "row column -> column row"

def tiled :=
  expand matrix "row column -> batch row column"
    with batch := 3

def rowSums :=
  reduce matrix "row column -> row" by sum

def product :=
  einsum matrix, right
    "row contracted, contracted column -> row column"

def packed := pack rowSums, matrix "*"

def restored := unpack packed "*"

def restoredRowSums : Tensor Float [2] :=
  restored ⟨0, by decide⟩

def restoredMatrix : Tensor Float [2, 3] :=
  restored ⟨1, by decide⟩

def dimensions : List (String × Nat) :=
  parse_shape matrix "row column"
```

Each pattern macro binds the axis names to the input dimensions and computes the result type
during elaboration {Informal.citep lean4}[]. Output names select and order dimensions from the
inputs, so none of these definitions needs a result annotation, and a conflicting annotation is
rejected before execution:

```lean (name := transposedType)
#check transposed
```
```leanOutput transposedType
transposed : Tensor Float [3, 2]
```

```lean (name := productType)
#check product
```
```leanOutput productType
product : Tensor Float [2, 4]
```

The inferred types of all the definitions above:

:::table +header
*
  * Definition
  * Inferred type
  * Shape calculation
*
  * `transposed`
  * `Tensor Float [3, 2]`
  * `column row` selects the input dimensions in the order $`3,2`
*
  * `tiled`
  * `Tensor Float [3, 2, 3]`
  * the supplied `batch := 3` is inserted before `row column`
*
  * `rowSums`
  * `Tensor Float [2]`
  * reducing `column` removes its dimension and retains `row`
*
  * `product`
  * `Tensor Float [2, 4]`
  * the shared `contracted` dimension is checked as three and removed, and `row column` contributes
    $`2,4`
*
  * `packed.tensor`
  * `Tensor Float [8]`
  * the star flattens and concatenates two plus six scalar entries
*
  * `packed.shapes`
  * `List (List Nat)`
  * runtime metadata records the star portions `[2]` and `[2, 3]`
*
  * `restored 0`
  * `Tensor Float [2]`
  * `unpack` recovers the first statically indexed component
*
  * `restored 1`
  * `Tensor Float [2, 3]`
  * `unpack` recovers the second statically indexed component
*
  * `dimensions`
  * `List (String × Nat)`
  * the value is `[("row", 2), ("column", 3)]`
:::

```lean (name := transposedEval)
#eval transposed
```
```leanOutput transposedEval
[[1.000000, 4.000000], [2.000000, 5.000000], [3.000000, 6.000000]]
```

```lean (name := dimensionsEval)
#eval dimensions
```
```leanOutput dimensionsEval
[("row", 2), ("column", 3)]
```

The first row of the transpose, `[1, 4]`, is the first column of `matrix`. Reshaping the same six
entries to `[3, 2]` would instead give the rows `[1, 2]`, `[3, 4]`, `[5, 6]`, and the type
`[3, 2]` does not distinguish the two results. The pattern specifies the correspondence between
coordinates, and the type checks that its dimensions fit.

Multi-input `einsum` and `pack` promote registered element types in the same way as ordinary
arithmetic (see Mixed Element Types below). `pack` records the star shapes
that `unpack` needs: the flat payload has eight entries, and the recorded shapes `[2]` and
`[2, 3]` say where the vector ends and how to rebuild the matrix. Selecting component zero or one of
`restored` then gives a value of the corresponding type. `parse_shape` returns ordinary named
dimension data, not a tensor.

# Windows And Padding

A sequence model with a fixed context length needs fixed-length windows, including at the end of
the data where fewer tokens remain. `Tensor.window` takes the output length, the start offset and
an explicit padding value, and its result type has the requested length:

```lean
def context : Tensor Nat [4] :=
  Tensor.window ([10, 20, 30, 40, 50] : Tensor Nat [5])
    4 1 0

def padded : Tensor Nat [4] :=
  Tensor.window ([10, 20] : Tensor Nat [2]) 4 1 0
```

```lean (name := contextEval)
#eval context
```
```leanOutput contextEval
[20, 30, 40, 50]
```

```lean (name := paddedEval)
-- Only 20 remains after offset one, so three positions are
-- padding.
#eval padded
```
```leanOutput paddedEval
[20, 0, 0, 0]
```

`offset` selects the first input coordinate and `pad` fills the positions past the end of the
input. The operation is total: a window that runs off the end of a short tensor still has the
promised length, and the padding value appears in the source rather than being chosen by the
implementation. Windows work for every registered storage, including packed floats and bytes,
exact rationals, executable IEEE formats and boxed complex values.

`[20, 0, 0, 0]` is the result of a data transformation, not evidence that the source had four
entries. A sequence model still has to decide whether padded positions take part in attention or
in the loss. The fixed output shape makes the window easy to consume, and the padding policy
determines what its values mean.

# Scalar Types And Arithmetic Semantics

The tensor quickstart builds the same tensors over several scalar types:

```terminal
scripts/lake.sh exe torchlean quickstart_tensors
```

The recorded output is:

```terminal +output
== Quickstart: tensor basics ==
Rank-zero tensor: 0.500000
Float tensor:    [0.100000, 0.200000, 0.300000, 0.400000]
Rational tensor: [(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10, (2 : Rat)/5]
Integer tensor:  [1, 2, 3, 4]
Float32 cast:    [0.100000, 0.200000, 0.300000, 0.400000]
Rank-3 tensor:   [[[1.000000, 2.000000], [3.000000, 4.000000]],
                  [[5.000000, 6.000000], [7.000000, 8.000000]]]
Reshaped matrix: [[0.100000, 0.200000], [0.300000, 0.400000]]
```

The four length-four tensors have the same shape and different scalar semantics. `ℚ` holds the
exact fractions, `Float` is Lean's host binary64 type, and `Float32` uses Lean's native binary32
operations. The program is {src "TorchLeanExamples/Quickstart/Tensors.lean"}[`Tensors.lean`].
The element types used in this guide are:

:::table +header
*
  * Tensor element
  * Meaning
*
  * `Float`
  * executable host floating point
*
  * `Rat` or `ℚ`
  * executable exact rationals
*
  * `Real` or `ℝ`
  * proof-level exact reals
*
  * `ExecFloat.Binary 8 23`
  * FloatLib's configured executable binary32
*
  * `FloatLib.Floats.ExecFloat.Binary e f`
  * executable configured binary arithmetic with `e` exponent bits and `f` fraction bits
*
  * `TorchLean.Rounded format`
  * rounded-real proof model at the precision of a binary format, with no upper exponent bound or
    IEEE special values
*
  * `TorchLean.ComplexScalar (ExecFloat.Binary 8 23)`
  * executable complex scalar with binary32 real and imaginary components
:::

Shape, arithmetic semantics and device representation are three separate choices. A trainer's
`arithmetic` field selects the executable element type at which the model is instantiated: at the
default binary32 precision, `arithmetic := .native` instantiates it at Lean's native `Float32`, and
it does not reinterpret an already constructed `Tensor Float [4, 2]`. Device storage is a further
backend contract: the CUDA path stores native `Float32` model values as contiguous binary32 data.
Keeping the three apart means that a shape annotation never decides numerical behavior.

Proofs instantiate tensors over `ℝ` or `TorchLean.Rounded format` directly. Both are
noncomputable, so neither is a runtime option. The generic runtime can execute complex scalar
programs, but the supervised trainer offers only its two real modes. Complex training uses
`autograd.Complex.grad` for a real loss, and the state, predictions and checkpoints keep both
components.

FloatLib formats use the same construction API. Here the decimals are rounded directly into
binary32:

```lean
-- Each decimal is rounded into binary32 directly.
def binary32 : Tensor (ExecFloat.Binary 8 23) [3] :=
  [0.1, 0.2, 0.3]
```

```lean (name := binary32Eval)
-- Decode the bit patterns explicitly.
#eval binary32.toArray.map ExecFloat.Binary.toBits32
```
```leanOutput binary32Eval
#[1036831949, 1045220557, 1050253722]
```

The first entry, `1036831949`, is `0x3DCCCCCD`, and the real number it denotes is
$`0.100000001490116119384765625`, not $`0.1`. The {ref "floats"}[floating-point chapter] starts
its account of rounding error from this conversion.

## Choosing Precision For A Tensor And Model

The scalar type of a model can be chosen per tensor and per state. As an example we keep the term
$`2^{-100}` in $`1 + 2^{-100}` through a model and its derivatives. Converting through a native
binary64 value would lose it at the input, while binary128 has a 113-bit significand and
represents it exactly.

```lean
abbrev TensorBinary128 :=
  FloatLib.Floats.ExecFloat.Binary
    (exponentBits := 15) (fractionBits := 112)

def wideAffine : nn.Sequential [1] [1] :=
  nn.build 0 (nn.linear 1 1)
```

Set the weight and the bias to $`a=1+2^{-100}`, so the model is $`x\mapsto ax+a`. At $`x=2` the
output is $`3a` and the derivative with respect to the input is $`a`. All of these are
representable in binary128. In binary64 the parameter itself would round to 1.

The typed graph API takes a state of any scalar type. The model fixes the parameter shapes, and
`.fill a` puts `a` in every entry of the weight and the bias, without an initializer that first
produces native `Float` values.

```lean (name := wideChecks)
def wideForwardAndDerivative : IO (Bool × Bool × Bool) := do
  let exact : Rat := 1 + 1 / (2 ^ 100 : Nat)
  let a : TensorBinary128 := Rat.cast exact
  let input : Tensor TensorBinary128 [1] :=
    Tensor.full [1] 2
  let state :
      TensorPack TensorBinary128
        (nn.Sequential.stateShapes wideAffine) :=
    .fill a
  let graph ←
    nn.Sequential.lowerToTypedGraph wideAffine
      (α := TensorBinary128)
  let output := nn.TypedGraphModel.forward graph state input
  -- Zero parameter tangent, unit input tangent:
  -- differentiate with respect to x.
  let inputJvp :=
    nn.TypedGraphModel.jvp graph state (.fill 0)
      input (Tensor.full [1] 1)
  let (_, inputVjp) :=
    nn.TypedGraphModel.vjp graph state input
      (Tensor.full [1] 1)
  let decode : TensorBinary128 → Option Rat :=
    FloatLib.Floats.ExecFloat.Binary.toRat?
  pure (
    decode (Tensor.getScalar output ⟨0, by decide⟩) ==
      some (3 * exact),
    decode (Tensor.getScalar inputJvp ⟨0, by decide⟩) ==
      some exact,
    decode (Tensor.getScalar inputVjp ⟨0, by decide⟩) ==
      some exact)

#eval wideForwardAndDerivative
```

```leanOutput wideChecks
(true, true, true)
```

The three comparisons check the forward output, the input JVP and the input VJP against the
values computed above. Decoding the results as exact rationals avoids a final conversion to
`Float` that would hide the extra precision. This is a test of one model at one input. A
derivative theorem for a family of models is a separate statement.

The same state and VJP support a training step. Take target zero at $`x=2` and half squared
error, $`L(w,b)=(2w+b)^2/2`. At $`w=b=a` the prediction is $`3a`, so the parameter gradients are
$`6a` and $`3a`. With learning rate $`1/8`, one SGD step gives $`w'=a/4`, $`b'=5a/8` and the
prediction $`9a/8`, all dyadic multiples of $`a` that are representable in binary128.

To run that step, pass the prediction residual to `nn.TypedGraphModel.vjp` to get the state
gradient, then call `nn.sgdStep wideAffine lr state gradient`. It returns an
`Except String (TensorPack TensorBinary128 (nn.Sequential.stateShapes wideAffine))`: either a
model-validation error or the updated state. The learning rate is itself a `TensorBinary128`, so
the update never passes through a native `Float`. The
{src "TorchLeanExamples/Quickstart/TypedTraining.lean"}[typed training example] implements this
loop for half squared error. `nn.sgdStep` leaves frozen parameters and persistent buffers unchanged
and rejects models with buffer effects, such as BatchNorm, whose running statistics need a separate
update ({src "TorchLean/NN/Sequential/Training.lean"}[`NN/Sequential/Training.lean`]).

This workflow uses typed CPU operations, and `nn.sgdStep` needs the import
`TorchLean.NN.Sequential.Training`. A supervised loop can import `TorchLean.NN.Trainer.Session`
and call `trainer.open (.cpu TensorBinary128) (initialState? := some state)`, which keeps typed
samples, losses, predictions and exact model-state checkpoints on the CPU. The
{ref "training-from-scratch"}[training chapter] checks that session interface on an affine model.
Inputs and the initial state have to be constructed in the chosen type: widening a stored `Float`
cannot recover digits that were already discarded, and seeded initialization starts from `Float`
when no state is supplied. A wider element type also has no CUDA provider. The
{ref "floats"}[floating-point chapter] covers exact input conversion, format limits, and which
arithmetic operations have refinement or error theorems.

Small formats also affect constants. Layer normalization's default tolerance is the rational
$`10^{-5}`, rounded into the selected scalar type. With three exponent bits and two fraction bits
it rounds to zero, and a constant row then divides by zero. `nn.layerNorm` takes an explicit
rational `eps` before graph lowering, and for this format $`1/16` is a representable positive
choice (whether it suits a model is a separate numerical question). Shape checking and a valid
format establish neither that a tolerance survives conversion nor that the computation stays
finite.

# Mixed Element Types

Each tensor has a single scalar type. Pointwise arithmetic on two tensors of different scalar types
uses the registered common type, here `Float`:

```lean
def bytes : Tensor UInt8 [3] := [1, 2, 3]
def offsets : Tensor Float [3] := [0.5, 1.5, 2.5]
def shifted : Tensor Float [3] := bytes + offsets
```

```lean (name := shiftedEval)
#eval shifted
```
```leanOutput shiftedEval
[1.500000, 3.500000, 5.500000]
```

The result is a homogeneous `Float` tensor, and conversion and addition happen in the same pass
over the output buffer. The built-in promotion order is `UInt8 < Nat < Int < Rat < Float32 < Float`
({src "TorchLean/Tensor/Promotion.lean"}[`Tensor/Promotion.lean`]). A custom scalar joins by
providing `ElementCast` and `ElementPromotion` instances. When the conversion is the intended
operation and not a side effect of arithmetic, `tensor.cast TargetScalar` states it explicitly.

Proof-oriented and domain-specific scalars, such as `Real`, configured FloatLib binary formats and
`ComplexScalar α`, are valid homogeneous tensor elements, but mixed arithmetic for a new pair
requires an explicit promotion instance. TorchLean never chooses the numerical semantics of a mixed
operation implicitly.

A model program fixes one numeric `α` for its parameters, activations and outputs, and the same
definition can be instantiated at another `α`. Integer indices and boolean masks have their own
operation interfaces, so they are never treated as differentiable numeric tensors.

# Validating External Data

A tensor built from an arbitrary array has the length of that array in its type:

```lean
def asVector (xs : Array Float) : Tensor Float [xs.size] :=
  Tensor.from xs
```

No failure branch is needed, because the length is read from the value rather than promised
separately. The result type is useful even when `xs.size` is known only at run time: a dimension
in a type may depend on the value of an argument. A caller that accepts vectors of any length can
use `asVector`, while a caller that needs exactly four entries has to compare the length, as
`loadTensor4` does.

The same applies to a file or a network payload that claims a shape. The claim is checked at the
boundary:

```lean
-- Only the successful comparison provides the equality the
-- fixed shape needs.
def loadTensor4 (xs : Array Float) :
    Except String (Tensor Float [4]) :=
  if h : xs.size = 4 then
    .ok ((Tensor.from xs).reshape [4]
      (by simp [Shape.size, h]))
  else
    .error s!"expected 4 values, found {xs.size}"
```

```lean (name := loadGood)
#eval loadTensor4 #[1.5, 2.5, 3.5, 4.5]
```
```leanOutput loadGood
Except.ok [1.500000, 2.500000, 3.500000, 4.500000]
```

```lean (name := loadBad)
#eval loadTensor4 #[1.5]
```
```leanOutput loadBad
Except.error "expected 4 values, found 1"
```

The proof argument of `reshape` connects the run-time comparison to the static type.
`Tensor.from xs` has shape `[xs.size]`, so reshaping it to `[4]` requires
`Shape.size [xs.size] = Shape.size [4]`, and `simp [Shape.size, h]` proves it from the branch
hypothesis `h : xs.size = 4`. When both shapes are literals Lean discharges this obligation
automatically. Here one of them is not, so the proof is written out. After the single comparison,
`Tensor.from` and the zero-copy `reshape` finish construction, and downstream code uses the
established length through the tensor's type.

This is the general pattern for external data in TorchLean:

```
untyped external payload
  -> parser
  -> runtime validation
  -> typed Lean object
  -> theorem or model API
```

Validation proves a property of the accepted payload. It says nothing about other files, and it
does not verify the program that produced the file.

# Runtime Tensor Storage

The autograd tape records tensors whose shapes are known only as operations run, so each CPU tape
value is a `Tape.Value α`: a tensor value (`.tensor`) holds a `SomeTensor α`, which pairs a runtime
shape with a tensor of that shape, and the data of an index, Boolean or integer output (`.data`)
holds that data at its port. A typed read checks the stored shape
({src "TorchLean/Tensor/SomeTensor.lean"}[`Tensor/SomeTensor.lean`]).

Model parameters are different: the shapes of all parameter tensors are known when the model is
defined. `TensorPack α shapes` keeps that list of shapes in its type, so selecting a weight or a
bias returns a tensor of its particular type.

While a program records a computation, it works with `Ops.Ref (m := m) (α := α) shape`, the
reference type of the interpreter `m`, rather than with tensor values. In an eager session a
reference is a handle owned by that session. It carries the session's owner id and the recording
generation in which it was created, and operations reject handles from another session and handles
kept across `resetTape`, which starts a new generation
({src "TorchLean/NN/Session/Config.lean"}[`NN/Session/Config.lean`]). Reading a handle returns the
corresponding tensor. It is not a second tensor datatype.

The LibTorch CUDA path uses a separate physical representation. A `LibTorch.SomeBuffer` pairs a
runtime shape with an opaque device buffer handle
({src "TorchLean/NN/LibTorch/Tape.lean"}[`NN/LibTorch/Tape.lean`]). Upload and download functions
connect it to `Tensor`, and the download checks the format and length of the buffer. Proofs about
graph evaluation and explicit kernel contracts cover the operations for which TorchLean has
established a bridge. The native CUDA compiler, driver and hardware are named external boundaries,
not consequences of the tensor definition.

# Cost And Representation Notes

A reshape keeps the buffer, while a map visits and writes every entry. Inside a training loop the
same operations run at every step, so the difference adds up.

:::table +header
*
  * Operation
  * Proof observation
  * Native execution
*
  * read a full coordinate with `tensor coordinate`
  * read one valid coordinate
  * compute a row-major offset, then read the buffer
*
  * map
  * visit every scalar and preserve the shape
  * one pass over contiguous storage
*
  * reshape
  * prove equal element counts and reinterpret index structure
  * retain the same certified storage buffer
*
  * matrix multiplication
  * the mathematical sum declared by the spec
  * plain tensor operations use their CPU implementation, while runtime graph operations may
    dispatch to a selected CUDA kernel, cuBLAS call, or other provider
:::

Asymptotic cost does not determine whether two providers agree. Two matrix multiplications can both
take $`O(mnk)` operations, accumulate in different orders and return different Float32 bits, which
is why the graph and backend chapters keep the operation, the provider and the numerical contract
separate.

A fair timing comparison of two tensor implementations uses the same inputs, shape, scalar type and
buffer ownership, warms both up, and checks the outputs, since a different accumulation order can be
faster and give different bits. An end-to-end training measurement includes initialization,
gradients and the optimizer.

# Tensor Inspection In The Lean Infoview

Open
{src "TorchLeanExamples/DeepDives/TensorOperations.lean"}[
`TorchLeanExamples/DeepDives/TensorOperations.lean`] in VS Code with the Lean extension and place
the cursor on:

```
#tensor_view matrix
#tensor_stats_view matrix
```

The first widget renders the tensor and the second summarizes its values. On
`#tensor_view firstRow` the widget shows the shape after indexing.

# Shape Guarantees

A shape-indexed type guarantees that the output width of one layer matches the input width of the
next, and that a tensor returned by a loader has the number of entries its type states. These are
real checks: production frameworks still ship bugs in their shape and type rules
{Informal.citep nnsmith2023}[].

They don't say what the coordinates mean. A square weight matrix and its transpose have the same
type, so when the orientation matters, the property is a theorem about which source coordinate
contributes to each result. Numerical error and convergence each need their own statements as
well.

# Related Tensor Sources

- {src "TorchLean/Tensor/README.md"}[TorchLean/Tensor/README.md] for the public tensor surface and
  its focused conversion, construction, printing, and operation modules
- {src "TorchLean/Tensor/Rep.lean"}[TorchLean/Tensor/Rep.lean] for the certified contiguous
  representation
- {src "TorchLean/Tensor/ShapeChange/Flatten.lean"}[TorchLean/Tensor/ShapeChange/Flatten.lean] for
  row-major flattening
- {src "TorchLean/Tensor/Algebra/Real.lean"}[TorchLean/Tensor/Algebra/Real.lean] for algebraic laws
- {src "TorchLean/Tensor/Algebra.lean"}[TorchLean/Tensor/Algebra.lean] for the
  dot-product and matrix-product algebra used above.

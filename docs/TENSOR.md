# Tensors

In TorchLean the shape of a tensor is part of its type. See the [worked
example](../TorchLean/Tensor/README.md).

File names that do not start with `TorchLean/` are relative to `TorchLean/Tensor`. You can run the
examples in each section together in a single Lean file.

## The tensor type

The definitions, from `Shape/Coord.lean` and `Rep.lean` with their docstrings omitted:

```lean
abbrev Shape := List Nat

structure Tensor (α : Type u) (shape : Shape) [storage : Storage α] where
  buffer : storage.Buffer
  size_eq : storage.size buffer = Shape.size shape
```

TorchLean represents tensors using a scalar type `α` and a shape `s : Shape`, the list of axis
lengths from the outermost axis to the innermost. The `Storage` typeclass abstracts the underlying
representation, a row-major buffer, while `size_eq` establishes that the number of stored elements
is `Shape.size s`, the product of the axis lengths (`1` for the rank-zero shape `[]`).
Consequently, shape constraints can be expressed in the types of tensor operations and
checked during elaboration. Code generation erases the proof, so at runtime a tensor is its buffer.

`Storage α` selects the physical buffer, and with it whether the scalars are stored unboxed:

- `Float` uses `FloatArray`.
- `UInt8` uses `ByteArray`.
- Other element types, `Float32` and proof-oriented types included, use `Array α`, whose entries
  may be boxed.

Proofs see every buffer through the ordinary array `Storage.toArray`. The class carries laws that
relate each buffer operation to that array (`Storage.toArray_size`, `Storage.toArray_injective`),
and lemmas such as `Storage.get_eq_toArray_getElem` follow from them. FloatLib's `roundoff` reads a
tensor entry as a stored entry only through these laws. The laws do not show that a generated
reference agrees with a separately written specification. FloatLib's `FloatLib/Tactic/Roundoff.lean`
states what the analysis assumes about storage classes and index data.

The kernel has no arrays: it evaluates an `Array α` as its list, so a certificate over exact
scalars checked by `decide +kernel` walks lists. `Tensor.ofFlatFn` and `Tensor.ofCoordFn` cost it
one step per entry, because `Storage.ofFn` is the list of the values (compiled code fills the
buffer with `push`, `Storage.ofFn_eq_ofFnLoop`), and a read at flat index `i` costs `i` steps.

A coordinate of shape `s` is a value of `Shape.Coord s`, which is `PUnit` at rank zero and
`Fin n × Shape.Coord s'` at `n :: s'`. Every index is therefore in bounds by its type, and a
zero-length axis makes the coordinate type empty. `Coord.linearize` and `Coord.unlinearize` are
inverse bijections between `Shape.Coord s` and the row-major flat indices `Fin (Shape.size s)`.
`Tensor.get x i` reads the entry at the flat index `Coord.linearize i`, and a `CoeFun` instance
writes it `x i`. In statements and proofs a tensor is thus a total function on its coordinates, a
view that allocates no second, recursive tensor, and two tensors are equal when all their entries
agree (`Tensor.ext`).

## Construction and conversion

Ordinary nested brackets construct a tensor whenever a tensor type is expected:

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def threshold : Tensor Float [] := 0.5

def matrix : Tensor Float [2, 2] :=
  [[1.0, 2.0], [3.0, 4.0]]
```

`[]` is the rank-zero shape, and a numeric literal constructs its single entry. Positive-rank
tensors use brackets, and the elaborator rejects ragged literals and shape mismatches. The size of a
literal is not bounded by the elaborator's recursion limit: the elaborator counts the entries itself
and the kernel checks the length (16,384 entries take about 11 s with the import).

## Inspection and display

`#eval` prints a tensor through its shape-aware `Repr` instance:

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def left : Tensor Nat [2, 2] := [[1, 2], [3, 4]]
def right : Tensor Nat [2, 2] := [[10, 20], [30, 40]]

#eval left
-- [[1, 2], [3, 4]]

#eval left + right
-- [[11, 22], [33, 44]]
```

Inspecting a tensor needs no conversion: use `#eval tensor` in a Lean file or
`IO.println (reprStr tensor)` inside an `IO` program. `Tensor.to` is for serialization,
interoperability and APIs that require another container.

Use the general conversion boundary for existing in-memory values:

```lean
def vector := Tensor.from (#[1.0, 2.0, 3.0, 4.0] : Array Float)

def matrix' : Tensor Float [2, 2] :=
  vector.reshape [2, 2]

def single : Tensor Float32 [2, 2] :=
  matrix'.cast Float32

def values : Array Float :=
  Tensor.to matrix' (Array Float)

def asList : List Float :=
  Tensor.to (matrix' + matrix') (List Float)

def asVector : Vector Float (Shape.size [2, 2]) :=
  Tensor.to matrix' (Vector Float (Shape.size [2, 2]))
```

- `Tensor.from source` is total and keeps the source element type.
- `tensor.reshape target` changes only the static shape and does not copy. For concrete shapes of
  equal size Lean proves the size equality by `decide`, and symbolic shapes may need a size proof.
- `tensor.cast TargetElement` changes the element type.
- `Tensor.to tensor TargetType` converts to a requested in-memory representation.

External files and runtime metadata are checked boundaries: their loaders validate the claimed
dimensions and payload lengths before they construct an ordinary `Tensor`.

## Mixed element types

Each tensor is homogeneous, but equally shaped tensors with different element types can interact:

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def bytes : Tensor UInt8 [3] := [1, 2, 3]
def offsets : Tensor Float [3] := [0.5, 1.5, 2.5]
def shifted : Tensor Float [3] := bytes + offsets
```

`+`, `-`, `*`, `/`, and the corresponding named operations select a registered
common type and fuse both input conversions with output construction. Built-in promotion follows
`UInt8 < Nat < Int < Rat < Float32 < Float`. Custom scalar families extend the same API with
`ElementCast` and `ElementPromotion` instances.

## Indexing and immutable updates

Static indices and coordinates carry their bounds in their types:

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def matrix : Tensor Nat [2, 2] := [[1, 2], [3, 4]]

def row : Fin 2 := ⟨1, by decide⟩
def column : Fin 2 := ⟨0, by decide⟩

#eval matrix[row][column]
-- 3
```

With a complete typed coordinate, use `tensor coordinate`, `tensor.set coordinate value` and
`tensor.modify coordinate f`. Updates are immutable copy-on-write operations. `Float` and `UInt8`
tensors stay in their packed buffers, and other element types use the ordinary array fallback. The
simplifier knows that reading the updated coordinate returns the written value (`get_set_self`,
`get_modify_self`).

For a coordinate held in a runtime list, the checked `get?`, `set?` and `modify?` return `none` on
a wrong rank or an out-of-bounds index.

## Shape pattern operations

`TorchLean.Tensor.Einops.Elab.Transform`, `TorchLean.Tensor.Einops.Elab.Einsum` and
`TorchLean.Tensor.Einops.Elab.Pack` provide the checked shape-pattern operations on the ordinary
`Tensor` type. Their keywords are scoped syntax, so a file imports them and turns them on with
`open scoped TorchLean.Einops`:

```lean
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Literal
open TorchLean
open scoped TorchLean.Einops

def matrix : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def right : Tensor Float [3, 4] :=
  [[1.0, 0.0, 0.0, 1.0],
   [0.0, 1.0, 0.0, 1.0],
   [0.0, 0.0, 1.0, 1.0]]

def transposed : Tensor Float [3, 2] :=
  rearrange matrix "row column -> column row"

def tiled : Tensor Float [3, 2, 3] :=
  expand matrix "row column -> batch row column" with batch := 3

def rowSums : Tensor Float [2] :=
  reduce matrix "row column -> row" by sum

def product : Tensor Float [2, 4] :=
  einsum matrix, right
    "row contracted, contracted column -> row column"

def packed :=
  pack rowSums, matrix "*"

def restored :=
  unpack packed "*"

def restoredRowSums : Tensor Float [2] :=
  restored ⟨0, by decide⟩

def restoredMatrix : Tensor Float [2, 3] :=
  restored ⟨1, by decide⟩

def dimensions : List (String × Nat) :=
  parse_shape matrix "row column"
```

`rearrange`, `expand`, `reduce`, `einsum`, `pack`, `unpack` and `parse_shape` check their literal
patterns against the static shapes while Lean elaborates the definition. `expand` is einops'
`repeat` under another keyword, since Lean has its own `repeat`. The output names of a pattern pick
and order dimensions from the inputs, so the result type carries the output shape and a type
annotation that disagrees is rejected before the program runs. Multi-input `einsum` and `pack`
promote mixed element types the same way tensor arithmetic does. The metadata from `pack` goes
straight into `unpack`. Integer metadata is written by hand only for the optional `-1`, which infers
one dimension. `parse_shape` returns ordinary named dimensions, here `[("row", 2), ("column", 3)]`.

All seven are term elaborators, and all except `parse_shape` build tensor expressions. The `einops`
tactic proves tensor identities, and `einops?` explains a transformation in the InfoView. Their
proof and report engines live in `Tactic/Einops.lean` and `Tactic/Einops/`, and importing
`TorchLean.Tensor.Tactic.Einops.Report` brings in both tactics.

## Reductions and linear algebra

Scalar reductions and matrix factorizations stay on the ordinary tensor type:

```lean
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean
open scoped TorchLean.Einops

def matrix : Tensor Float [3, 2] :=
  [[1, 2], [3, 4], [5, 7]]

def factors := Tensor.qr matrix
def reconstructed : Tensor Float [3, 2] :=
  einsum factors.q, factors.r
    "row contracted, contracted column -> row column"

def positiveDefinite : Tensor Float [2, 2] :=
  [[4, 2], [2, 3]]

def lower := Tensor.cholesky positiveDefinite
def loss := Tensor.mseLoss reconstructed matrix
```

`Tensor.qr` computes both factors in one call and returns them as the fields `.q` and `.r`. For an
`m × n` input their shapes are the reduced `m × min m n` and `min m n × n` by default, and
`m × n` and `n × n` with `Tensor.qr matrix .sameShape`. Every mode runs the reference schedule
`TorchLean.Factorization.gramSchmidtFn`, whose reconstruction and orthonormality theorems hold for
real scalars at `.sameShape` with positive diagonal pivots. A column whose residual norm is not
positive takes no basis column, so an early dependent column does not stop a later independent
column from entering the basis. The columns of `.q` and rows of `.r` after the basis are zero, not
completed to an orthonormal set.
`Tensor.cholesky` returns the lower-triangular factor candidate, and `Tensor.solveRidge` solves a
regularized symmetric system through the same Cholesky path. The Cholesky reconstruction theorem is
about the logical computation over real scalars, for symmetric inputs with positive pivots. Over
`ℝ`, `sum_mul_add_mul_solveRidge_eq_getScalar` in `TorchLean.Tensor.Factorization.Solve` shows that
`K.solveRidge γ b` solves `(K + γ I) x = b` for symmetric `K` when the Cholesky pivots of `K + γ I`
are positive. None of these theorems promises exact reconstruction in floating point. Compiled
Cholesky and ridge solving run array implementations substituted through the `@[csimp]` theorems
`choleskyColumns_eq_choleskyColumnsFast`, `choleskySolve_eq_choleskySolveFast` and
`solveRidge_eq_solveRidgeFast`, which prove them equal to the logical definitions for every scalar
type. The executable algorithms support generic scalar backends. Large matrices call for blocked,
vectorized LAPACK or backend kernels.

`Factorization/Reconstruction.lean` proves the exact Cholesky and QR reconstructions and
`Factorization/Orthonormal.lean` the orthonormality of `Q`. The Muon orthogonalization
certificates in `TorchLean/NN/Optimizer/Muon/QR.lean` use the latter.

### Reduction order

A reduction combines a start value `s` and the entries `x₀, …, xₙ₋₁` with a binary step `∘`.
When `∘` is associative and commutative, every order that reads the start value and each entry
once gives the same result. Floating-point addition is not associative, so TorchLean makes the
order part of the operation. `Reduce/ReduceOrder.lean` defines `ReduceOrder`, which gives for
every count `n` of reduced entries a binary tree over the start value and the `n` entries, and
`ReduceOrder.fold`, which evaluates it.

`reduce` (sum, product, maximum, minimum), `sum`, `mean`, `dot`, `contract`, `matmul`,
`matmulCommonBatch`, `batchMatmul`, `poolSum` and `pool` (sum and average pools), `cumsum`,
`cumprod`, `cummax`, `cummin`, `Einops.Lowering.einsum` and `Attention.scaledMatmul` take an order
as their last argument, the left fold by default, as in `Tensor.sum x (order := .pairwise)`. In
the left fold each runs its own loop over the entries in index order. In another order:

- a reduction, a contraction or a pool adds through `ReduceOrder.fold`;
- a scan folds the prefix of `k` entries with the order's tree over `k` entries
  (`ReduceOrder.scan`);
- `cummax` and `cummin` fold the indices of each prefix with the order's tree and
  `ReduceOrder.pick`, which keeps one of two indices (`ReduceOrder.scanPick`).

Maximum and minimum pools select an entry, the same in every order. The orders, with their trees
over a few entries where the source gives one:

- `leftFold`, the default of every ordered operation and of the operator table:
  `((s ∘ x₀) ∘ x₁) ∘ x₂`.
- `pairwise`, a balanced split of depth at most `⌈log₂ (n + 1)⌉`: `(s ∘ x₀) ∘ (x₁ ∘ x₂)`.
- `blocked w`, the addition order of FloatLib's `BlockedDot.kernelEntry`: one partial per block of
  `w` entries, added left to right, so at `w = 2` it is `(s ∘ (x₀ ∘ x₁)) ∘ (x₂ ∘ x₃)`. A block
  chains its entries from its first one, where the kernel chains fused multiply-adds from zero.
  `Reduce/BlockedDot.lean` proves the two equal when the multiply-add rounds the product before
  adding it and `zero` is a left identity of the addition (`fold_blocked_eq_kernelEntry`), with no
  associativity assumed. The reproducible matrix product and convolution use a fused multiply-add
  and are stated with `kernelEntry`. `blocked w` is `split w leftFold leftFold` (`tree_blocked`).
- `ofTree t`, a given tree over `Option ℕ`, with `none` the start value and `some i` entry `i`.
  Over `n` entries it drops the leaves `some i` with `n ≤ i`. A tree whose leaves below `n` do not
  name each entry once is the start value combined with the left fold there, so every order reads
  each entry once (`filterMap_leaves_tree_perm`). Every order is, at each count, the `ofTree` of
  its own tree there (`tree_ofTree`).
- `split w inner outer`: blocks of `w` consecutive entries, each combined by `inner` without a start
  value, then the block results by `outer` from the start value, as in a loop over tiles.
- `stride l inner outer`: lane `j` holds the entries `j, j + l, …`, each lane combined by `inner`
  without a start value, then the lane results by `outer`, as in a loop with `l` accumulators.
  `stride 2 leftFold leftFold` over four entries is `(s ∘ (x₀ ∘ x₂)) ∘ (x₁ ∘ x₃)`.
- `halving`: position `i` of the start value and the entries combined with position `i + h`, `h`
  the largest power of two below their count, then the `h` results the same way, as in a loop
  over threads that halves the active threads at each step: `(s ∘ x₁) ∘ (x₀ ∘ x₂)` over three
  entries.
- `reverse order`: the entries of `order` read from the last, as in a loop with a negative
  increment: `reverse leftFold` is `((s ∘ x₂) ∘ x₁) ∘ x₀`.

The trees of these are `ReductionSchedule`s (`Reduce/Schedule.lean`), one tree per count over the
positions `0, …, m - 1`, relabelled by `ReductionTree.map` to any other type of leaves, built from
FloatLib and Mathlib alone. A width or lane count `0` means `1`.

**Coverage and depth.** An order `Covers` `n` entries when its tree over them has the start value
and each entry as leaves, once each. Coverage is decidable and passes to smaller counts
(`Covers.mono`). `leftFold`, `pairwise`, `blocked w` and `halving` cover every count, and `split`
and `stride` cover exactly when their outer order covers the count of blocks or lanes, whatever
the inner order is (`covers_split_iff`, `covers_stride_iff`). The test `isCover` reduces to `true`
by `rfl` at every count at every composition of these whose outer orders are built in
(`covers_of_isCover`), and `depthBound` bounds the depth of the tree in closed form
(`depth_tree_le`). The tactic `reduce_order` and the command `#reduce_order`
(`Tactic/ReduceOrder.lean`) use both.

**Compiled evaluation.** Compiled code evaluates `fold` through `foldImpl`, which builds no tree
except at `ofTree t`, where it prunes the given tree and checks it by sorting its leaves, once per
length of the blocks or lanes where it is the inner order of `split` or `stride`
(`fold_eq_foldImpl`, `plan`).

**Theorems.** `Reduce/Order.lean` gives each operation in every order as its tree form
(`reduce_eq_fold`, `contract_eq_fold`, `cumsum_eq_scan` and the others), and the reductions,
means, contractions, matrix products, cumulative sums and pools at any order as the operation at
the `ofTree` of the order's tree (`reduce_ofTree_tree` and its companions).

- For an associative, commutative step an order gives the left fold at every count it covers
  (`reduce_eq_leftFold`, `contract_eq_leftFold`, `mean_eq_leftFold`, `pool_eq_leftFold`,
  `cumsum_eq_leftFold`, `einsum_eq_leftFold`, each with the coverage of the count it reduces).
- Over `ℝ` this holds for sums, products, maxima and minima, so every covering order computes the
  same real value (`reduce_sum_eq_leftFold_real` and its companions), and the same running maxima
  and minima with the same indices (`cummax_eq_leftFold_real`, `cummin_eq_leftFold_real`).
- Running maxima and minima are the left fold's at every scalar whose tests compare the images of
  the entries in a linear order (`cummax_eq_leftFold`, `cummin_eq_leftFold`, through
  `ReduceOrder.pick_assoc` and `ReduceOrder.scanPick_eq_leftFold`). At a configured binary format,
  with the extended real as the image and NaN above every value, every covering order gives the
  left fold's words and indices (`ConfiguredBinary.cummax_eq_leftFold`,
  `ConfiguredBinary.cummin_eq_leftFold`).
- `TorchLean/Verify/Floats/IEEE754/Order.lean` bounds the rounding error of a finite ordered sum in
  an IEEE format by `((1 + u) ^ d - 1)` times the sum of the absolute values, with `d` the depth
  of the order's tree. It bounds no product, maximum or minimum.

**Native and imported orders.** The deterministic CUDA sum is the order `LibTorch.sumOrder n` over
its `n` inputs (`LibTorch.reduceSumTree_eq_fold`). For `n ≥ 1` that `ofTree` does not satisfy
`ReduceOrder.Covers`, because each lane starts from a start-value leaf. In an order other than the
left fold, `Attention.scaledMatmul`, the scaled matrix product of attention, is
`Attention.scaledMatmul.products`: on a supported carrier an entry folds its checked products in
the order and is replayed exactly as in the left fold when a flag is set, and over `ℝ` it is the
left fold in every order that covers the inner dimension (`scaledMatmul_eq_leftFold_real`,
`Layers/Attention/Order.lean`). The operator table's `reduce`, `mean`, `contract`, `matmul`,
`scaledMatmul`, `pool`, `cumsum`, `cumprod`, `cummax` and `cummin` take an order last, `leftFold`
by default, the graph IR and the wire records carry it, and `Op.check` rejects an order that does
not cover its count. The PyTorch, JAX, StableHLO and ONNX captures write `leftFold`.

## Runtime representations

Specifications, proofs and native CPU operations share one certified buffer representation, and
there is no second host tensor class.

- `TensorPack α shapes` is `Pack (fun s => Tensor α s) shapes`, a statically heterogeneous
  collection used for model state.
- `SomeTensor α` is internal runtime shape erasure for tapes and graph interpreters.
- Runtime value references are handles owned by an eager session or a typed graph.
- The GPU backend (LibTorch built for CUDA on NVIDIA or for ROCm on AMD) uses device buffers
  owned by a session. Upload and download are `IO` boundaries that check the shape and buffer
  length, which keeps dtypes, shapes and bounds safe. Whether a kernel computes the right numbers
  is part of the backend's contract and does not follow from the tensor type.

## Scalar backends

The same specification can be instantiated at several scalar types:

- `ℝ` for mathematical statements.
- `FloatLib.Floats.Formats.Flocq.NF` and its specialization `TorchLean.Rounded format` to the
  grid of a binary format, for noncomputable rounded-real proofs.
- `FloatLib.Floats.ExecFloat.Binary` for CPU software arithmetic at a chosen precision.
- Runtime scalar backends, where a bridge states what is assumed.

On the GPU, configured precision reaches only custom computations, for `ExecFloat.Binary` formats
with at most 30 exponent bits and 4096 fraction bits (`Kernel.ScalarFormat.isSupportedOnGPU`).
`TorchLean/CUDA/Kernel` compiles them for the format (NVRTC on NVIDIA, hipRTC on AMD), and their
recorded tape keeps the configured words: buffer addition, subtraction, multiplication, division
and negation run generated kernels in the stored format. Native LibTorch buffers hold binary32,
binary64, binary16 and bfloat16 (`LibTorch.DType`), and the reproducible matrix product exists in
binary32 and binary64 only.

## Specifications and runtime boundaries

We define the reference behavior of each operation once, as a specification, and the runtime,
graph and verification layers each state how they connect back to it. The terms mean:

- specification (spec): the pure reference definitions in this folder.
- runtime: tape and graph execution, lowering, GPU paths and training loops, in `TorchLean/NN`.
- verification: bound propagation, certificate checking and artifact replay, in `TorchLean/Verify`.

A spec definition is the reference object for everything built on it. Runtime backends, external
kernels and serialized artifacts connect to it through a lowering, a checker or a stated trust
boundary. The usual chain is:

1. define the mathematical behavior here,
2. execute or lower a runtime object elsewhere,
3. state a bridge, checker, test or theorem connecting the runtime object or artifact back to the
   spec.

These files define meanings. GPU and external kernels live outside this folder, and the native
CPU loops of `Native/` come with their own certificates. Runtime code may execute the same
operations over `Float`, FloatLib's `ExecFloat.Binary 8 23`, GPU buffers or external providers. A
theorem about such a path says which spec object it approximates or preserves, and a typed graph
node or ATen implementation documents which spec operation it implements or approximates.

Boolean attention masks have the hard-mask meaning: a blocked position contributes exactly zero to
the softmax numerator. An additive attention bias is a different operation and must not stand in
for that mask. In the same way, a real-valued layer spec, the same spec run in binary32 through
`FloatLib.Floats.ExecFloat.Binary 8 23` and a GPU `Float32` kernel are three related objects, and
none of them stands in for another.

A spec keeps its reference behavior small and readable. Runtime shortcuts, foreign-library
assumptions, tolerances and file-format details belong in the runtime, verification or
trust-boundary layer that owns them. The layer and model specs here and in `TorchLean/NN/Models`
build on the primitives of this folder and add no second tensor language. The executables in
`TorchLeanExamples` exercise the specs through the public trainer and CLI.

## Registered operators

`Op/Table.lean` defines `TorchLean.Op`, one constructor per operator of the operator table, indexed
by its input and output ports (`Op/Port.lean`), and the attribute check `Op.check`.
`Op/Table/Rule.lean` gives each operator its rule (`Op.rule?`), and one module per operator family
restates the arms as equation lemmas: `Op/Table/Elementwise.lean`, `Op/Table/Compare.lean`,
`Op/Table/Word.lean`, `Op/Table/Reduce.lean`, `Op/Table/Movement.lean`, `Op/Table/Linear.lean`,
`Op/Table/Conv.lean`, `Op/Table/Normalization.lean`, `Op/Table/Attention.lean`,
`Op/Table/Loss.lean` and `Op/Table/Random.lean`. `Op/Rule.lean` holds the executable rules
(`Op.Rule`) and `Op/Capability.lean` the optional scalar capabilities that `Op.rule?` reads.
`Op/Wire.lean` is the wire codec, whose records are version 21, and `Op.decode` accepts version 21
only. A record of an operator that takes an order ends with it. `Op/Codec.lean` proves its round
trip.
`Op/Run.lean` gives checked invocation of an operator on erased values, and `Op/Cert.lean` the
`op_cert` registration of operator certificates.

`Op/Pointwise.lean` defines the attributes `DivRounding` and `GELUApproximation` of `Op.div` and
`Op.gelu` and the schedules of flooring division and Python's remainder. The pointwise operators of
core ATen and `jax.lax` that the captures read form one family, the entries of
`TorchLean.IR.Pointwise.entries`. Over the reals,
`Op/Pointwise/Real.lean` proves with `Context.geluErf_real` that the exact GELU is
`x (1 + erf (x / √2)) / 2`, and `Activation.geluTanh_real` gives the tanh GELU's formula.
`divFloorSchedule_real` proves that PyTorch's flooring-division schedule computes `⌊a / b⌋`, and
`remainderSchedule_real` and `Context.remainder_real` that Python's remainder schedule computes
`a - b ⌊a / b⌋`.

## Layer definitions

`Layers/` holds TorchLean's layer definitions: common neural-network building blocks written as
pure functions on spec tensors and parameter records. File names in this section are relative to
`Layers/`, except those that start with `TorchLean/`. Most models in `TorchLean/NN/Models`
compose them. Layers used in reverse-mode training also carry derivative or VJP rules, so their
backward meaning is written down too.

- `Activation.lean`: scalar activation formulas under `TorchLean.Activation`, tensor activation
  wrappers, and the vector and last-axis kernels of softmax and log-softmax with their VJPs and JVP.
  Stable softmax detects a stalled sum and replays it exactly, and log-softmax shifts by its first
  strict maximum.
- `Softmax.lean`: `Tensor.softmax` with an optional Boolean mask and a `Softmax.Schedule`
  (two-pass, or FlashAttention's online pass over blocks of keys), `Tensor.logSoftmax` with a
  `LogSoftmax.Normalizer` (one-level, the one of `Op.logSoftmax` and so of cross-entropy against
  class indices, or the two-level normalizer of cross-entropy against class weights), their
  VJPs and the log-softmax JVP along any axis `dim`, and `Tensor.logsumexp` over any axes.
- `Linear.lean`: fully connected layer spec ($y=Wx+b$) and gradients, and `Tensor.linear` along
  the final axis of any shape.
- `Attention.lean`: `Tensor.scaledDotProductAttention`, scaled dot-product attention over any
  leading batch axes with a mask, a multiplier on the weights and the softmax schedule (two-pass or
  FlashAttention's online schedule), with its VJP and JVP. It also defines multihead attention,
  which runs it on every head, with hard-mask semantics (a blocked entry has a zero numerator, and a
  fully blocked row has zero weights, so in the two-pass schedule its output is zero at finite
  values and NaN at an infinite or NaN value, and in the online schedule it is zero), with VJPs.
- `Conv.lean`: the index fold `Conv.foldlIndices` and the input index `Conv.dilatedInputIndex?` that
  the CROWN convolution bounds read, and the output extents of convolution and transpose
  convolution. The operators on any layout are `Tensor.conv` and `Tensor.convTranspose` in
  `TorchLean/Tensor/Window.lean`, with their gradients; `Tensor.conv` and `Op.conv` take a proof
  that the geometry is valid (`Shape.ConvDims.Valid`). `Conv/Window.lean` defines
  `Conv.forwardWith`, the total `Tensor.convWith` in PyTorch's layout plus the broadcast bias, and
  proves that at any geometry an entry of its left fold is the fold over the input channels of its
  group and the kernel cells (`Conv.forwardWith_apply`). At a valid geometry (`Conv.Valid`) the
  left fold is `Conv.forward`, `Op.conv`'s forward value (`Conv.forward_apply`).
  A convolution, transpose convolution or pooling layer takes a `Shape.Window` over its spatial
  axes, with the output grids `Shape.Window.convOutputSpatial` and
  `Shape.Window.transposedOutputSpatial` (with an output padding) here.
- `Pooling.lean`: the output grid `Shape.Window.poolOutputSpatial` of a pooling layer, in floor or
  ceil mode.
  The pools themselves are `Tensor.pool` with its JVP and backward (`Tensor.poolJVP`,
  `Tensor.poolBackward`), `Tensor.smoothMaxPool` and `Tensor.adaptivePool` (one window sum
  `Tensor.windowSum` in a reduction order and one extremum scan `Tensor.poolSelect`) in
  `TorchLean/Tensor/Window.lean`. A pool takes a `Shape.Window`, the kernel, stride, padding before
  and after, and dilation of every axis; an axis with the unit window is not pooled. A max or min
  pool selects the first extremum in row-major window order, with `-0` below `0`, prefers a NaN to
  any number, and gives `0` for a window of padding only (torch's `max_pool1d` gives `-inf`).
  `Conv/Window.lean` proves that `Tensor.pool (.avg true)` with the window of a layer divides by
  the number of kernel cells in floor mode (`Tensor.poolCount_true_spatial`), and the
  channels-first shape equations (`Shape.pool_spatial`, `Shape.pool_channelsFirst`,
  `Shape.pool_leading_channelsFirst`). `TorchLean/Tensor/Window/PoolLeading.lean` proves that
  pooling past a leading shape with the unit window pools each slice (`Tensor.pool_concat`).
- `Normalization.lean`: `Tensor.layerNorm` and `Tensor.rmsNorm` over any axes,
  `Tensor.batchNorm` along any channel axis, with batch or running statistics, and
  `Tensor.groupNorm` over contiguous channel groups along any channel axis. `layerNorm`,
  `batchNorm` with batch statistics and `groupNorm` are one normalization of fibers,
  `Normalization.normalizedFibers`; `rmsNorm` is the first component of `Normalization.rmsFibers`
  times the gain. `Normalization/RMSNorm.lean` holds `rmsFibers`, the statistics
  `Normalization.rmsStatistics` it normalizes with, and the JVP and VJP of RMSNorm over the last
  axis of a matrix, which read these statistics and both components of `rmsFibers`,
  `Normalization/LayerNorm.lean` the JVP and VJP of LayerNorm,
  `Normalization/BatchNorm.lean` those of BatchNorm with batch statistics with the channels first
  and the moves of any channel axis there and back, and
  `Normalization/GroupNorm.lean` the entries of group normalization with channels on axis 1.
- `Embedding.lean`: `Tensor.embedding`, the gather of table rows at an index tensor of any shape,
  and `Tensor.embeddingBackward`, its scatter-add table gradient.
- `PositionalEncoding.lean`: `Tensor.sinusoidalPositionalEncoding` and `Tensor.rope` (with its
  factor tables `Tensor.ropeCos` and `Tensor.ropeSin`) over any shape, positions along one axis
  and features along another.
- `Dropout.lean`: `Dropout.masked`, the mask-driven training-mode dropout spec.
- `MoE.lean`: mixture of experts: top-`k` routing with ties to the lower index, Mixtral's gates, and
  the gated sum in increasing expert index.
- `Loss.lean`: common scalar losses and their derivatives. `Loss/Axis.lean` holds
  `Tensor.crossEntropy`, which takes its input kind (`.probabilities epsilon` or `.logits`) as an
  argument and its classes along any axis, and `Tensor.cosineLoss` over any axes.
- `RNN.lean`, `LSTM.lean`, `GRU.lean`: the Elman, LSTM and GRU cells and their sequences, forward
  only. Their gradients come from the tape through the runtime cells of
  `TorchLean/NN/Layer/Recurrent.lean`, which `TorchLean/NN/Layer/Recurrent/Correctness.lean`
  proves equal to these cells at one sequence (`lead := []`) under the pure interpreter; the
  runtime cells over a batch have no such theorem.
- `StateSpace.lean`: affine scan primitives used by S4/Mamba style state space models.
  `StateSpace/Fold.lean`: at every scalar, an entry of the states, adjoint states and tangents of
  the selective scan is a fold over the steps up to it.
- `RealFFT.lean`: packed real-DFT matrices and their inverse synthesis matrices, used by Fourier
  runtime operators and autograd. `RealFFT/Real.lean`: over the reals they are the matrices of the
  angle `2π t f / n`. `RealFFT/Complex.lean`: the complex DFT matrices `dftMatrix` and `idftMatrix`
  on the kernel of Mathlib's `ZMod.dft`, their inversion, and the entries of the packed matrices at
  `ℝ` in terms of that kernel.

## Tactics

The tactics of `Tactic/` prove facts about tensor programs: `verify` from a checker's result,
`einops` tensor identities, `tensor_shape` the output-shape equation of a general operator,
`except_cases` the success of an intermediate `Except` step, and `reduce_order` the coverage and
depth bound of a reduction order. Each example in this section is its
own Lean file.

### Verification

`verify` looks for a soundness theorem for the requested property and proves its remaining
conditions. For a CROWN query:

```lean
import TorchLean.Verify.Certificate.CROWNQuery

example {n m : Nat} (q : TorchLean.Certificate.CROWNQuery n m)
    (checked : q.check = true) : q.Safe := by
  verify
```

For a small concrete query, `verify` can also establish the check by kernel reduction. The
conclusion quantifies over all real inputs in the query's box, so it is not a finite sample test.
The same tactic consumes checked Muon backend evidence to prove an update certificate. Such a
certificate states the direction and update equations, not convergence or improved loss.

Register another checker's proved soundness theorem with `@[verify]`. `verify?` shows the rules
and checks used. The tactic runs no external solver, trusts no success flag without a soundness
theorem, and fails if an obligation is unresolved. It skips Aesop's `intros` rule, so a goal that
quantifies over its hypotheses needs `intro` first.

Import `TorchLean.Tensor.Tactic.Verify.Lowering` to use `verify` for a checked einsum plan. The
registered theorems relate the executable plan to an independent tensor denotation:

```lean
import TorchLean.Tensor.Tactic.Verify.Lowering

open TorchLean TorchLean.Einops

example {R : Type} [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einops.Einsum) (inputs : checked.InputTensors R) :
    Lowering.einsum checked inputs = Semantics.denoteEinsum checked inputs := by
  verify
```

The theorem proves that the two Lean semantics agree on every input. It does not show that an
einsum string expresses the operation its author intended, or verify native code and GPU kernels.

### Tensor identities

The `einops` and `einops?` tactics are in `Tactic/Einops.lean` and `Tactic/Einops/`. Import
`TorchLean.Tensor.Tactic.Einops.Report` for both, or `TorchLean.Tensor.Tactic.Einops` for the
proof automation without the report renderer. `einops` works on the first unsolved goal, and its
initial normalization may leave the goal unchanged or close it. `einops?` explains the tensor
transformation in the current target without closing the goal. The tensor compiler, semantics and
lowering laws are in `Einops/`.

### Output shapes

`contract`, `cat`, `gather` and `permute` take their output shape as an argument, with a proof that
it equals the shape they compute. `tensor_shape` (`Tactic/TensorShape.lean`) is the default proof:
it tries `decide +kernel` when the equation has no variables, so the kernel evaluates both shapes
(a sum of many part sizes, a permutation of many axes) without the elaborator's recursion limit,
then `rfl`, then `simp only [tensor_shape_simps]` closing the goal, then `decide`. A lemma tagged
`@[tensor_shape_simps]` rewrites a computed shape to its normal form.

### Successful validation

`TorchLean.Tensor.Tactic.Except` provides `except_cases`. Given a successful computation, it
extracts a successful intermediate step and eliminates the error branch:

```lean
import TorchLean.Tensor.Tactic.Except

example {ε α β : Type} (step : Except ε α) (next : α → Except ε β) (result : β)
    (success : (step >>= next) = .ok result) : ∃ value, step = .ok value := by
  except_cases h : step using success with value =>
    exact ⟨value, rfl⟩
```

If needed, unfold the enclosing computation in the success hypothesis first. It works with any
error type. The proofs about checked graphs and saved tape graphs use it
(`TorchLean/NN/TypedGraph.lean`, `TorchLean/NN/Tape/SavedGraph.lean`).

### Reduction orders

`TorchLean.Tensor.Tactic.ReduceOrder` provides the tactic `reduce_order` and the command
`#reduce_order`. A kernel that sums up to 4096 entries with 32 threads, each thread a strided loop
over the entries, pairs the results of the threads that hold an entry (`min 32 m` of them over `m`
entries) as `halving` does, result `i` with result `i + h` for `h` the largest power of two below
their count and then the first `h` by the same rule, and adds their sum to the start value. Its
order is `split 4096 (stride 32 leftFold halving) leftFold`: the inner order is read without a start
value, so the halving runs over the thread results alone, and the outer left fold adds the one block
result to the start value. (`stride 32 leftFold halving` would halve over 33 positions, the start
value and the 32 thread results.) A kernel whose threads with no entry add a zero to the halving
runs another tree, whose sum can differ in the sign of a zero.

```lean
import TorchLean.Tensor.Tactic.ReduceOrder

open TorchLean.Tensor.ReduceOrder

#reduce_order (split 4096 (stride 32 leftFold halving) leftFold) 4096

example : (split 4096 (stride 32 leftFold halving) leftFold).Covers 4096 ∧
    ((split 4096 (stride 32 leftFold halving) leftFold).tree 4096).depth ≤ 133 := by
  reduce_order

example (n : Nat) : (split 256 pairwise leftFold).Covers n := by
  reduce_order
```

`#reduce_order` prints the tree when it has at most 33 leaves, the start value and 32 entries, its
depth and `depthBound`, whether the order covers the count, and `(1 + u)^d - 1` rounded up at
binary16, bfloat16, binary32 and binary64. The depth and the coverage are folds of the order
(`depth_tree_eq_fold`, `count_none_tree_eq_fold`), computed at every count without the order's
tree, building only the pruned given trees of its `ofTree` orders and their schedules;
`depthBound` at `ofTree t` is the depth of that order's tree, which it builds.
`reduce_order` proves `order.Covers n`, `order.isCover n = true`, `(order.tree n).depth ≤ k`,
`order.depthBound n ≤ k` and conjunctions of them, through `isCover`, `depthBound` and
`depth_tree_le`: by kernel evaluation at a given count, and at a symbolic count when `isCover`
reduces without it or `omega` proves the depth from the closed form. Where a goal is false it
reports the start leaves or the depth of the tree.

## Directories

- `AdjacentSwap/`: the adjoint and derivative of an axis permutation.
- `Algebra/`: algebraic identities for real tensors.
- `ConfiguredBinary/`: correctly rounded elementary and inverse trigonometric functions of
  FloatLib's configured binary scalars, their complex functions and power (FloatLib's
  `ExecComplex`), their running maxima and minima in every order, and C's `frexp`.
- `Constructors/`: tensors built from arrays whose lengths are known only at run time
  (`Tensor.ofArray?`, `Tensor.ofRows?`), and the recursion that `scanr` computes.
- `Context/`: the real and the scoped rational `Context` instances.
- `Einops/`: the shape-pattern syntax, checks, elaborators, semantics, lowering and laws.
- `Elementwise/`: the meanings of the elementwise operators over `ℝ`.
- `Factorization/`: the Cholesky and QR predicates, exact reconstruction, the orthonormality of `Q`,
  and the exact triangular and ridge solves over `ℝ`. `Decomposition.lean` states the relations of
  the LAPACK-style decompositions (`IsQR`, `IsPivotedQR`, `IsGeqrf`, `IsLU`, `IsEigh`, `IsEig`,
  `IsSVD`, `IsSchur`, `IsRealSchur`, `IsHessenberg`, `IsGehrd`, `IsTridiagonal`, `IsSytrd`,
  `IsTridiagonalSolve`), with existence proofs for most, and the column order that pivoting by
  largest residual norm chooses (`IsMaxResidualPivot`). No operator of the operator table is
  specified by them, and no theorem connects a captured decomposition program with them.
- `Layers/`: forward and backward specs of common layers.
- `LinearAlgebra/`: the identity matrix, reference numerics, norms and linear algebra over `ℝ`.
- `Movement/`: the adjoint of broadcasting, and coordinate lemmas for `cat`, `permute` and
  `gather`.
- `Native/`: the certified loops, slices, transposes, pointwise kernels, output partitions,
  parallel output assembly and einsum output tiles that compiled tensor code runs.
- `Numeric/`: inverse trigonometric functions, finite enclosures, nested quotient arithmetic with
  the `NatCast` and `RatCast` instances of `Float` and `Float32`, the bit-level widening of
  configured binary values to `Float`, the exponent and mantissa of `torch.frexp` over the reals,
  and the `MathFunctions` rewrites and inequalities at `ℝ`.
- `Op/`: the registered operators with their rules, wire codec and certificates.
- `Random/`: keyed Fisher-Yates permutations and keyed gamma and beta draws.
- `Reduce/`: the largest absolute difference of two tensors, sums over one axis and the pullbacks
  of reductions, the fibers of a reduction (a sum over any axes is the adjoint of the broadcast
  back, `Fibers.lean`), sums and folds of real tensors, reductions in a chosen order, and the kept
  and listed axes of a reduction with the reads and broadcasts through them.
- `Rep/`: `full`, `map`, `zipWith`, `zipWith3`, `dim` and `unstack` with their compiled
  implementations, reindexing, segments, traversal and finite fibers of tensors, and their
  correspondence with Mathlib matrices.
- `Shape/`: row-major coordinates (`Shape.Coord`, `Coord.linearize`, `Coord.unlinearize`), their
  index lists (`Coord.toList`), the checked runtime coordinate lists `Coord.ofList?`, and the
  common broadcast shape of two operands (`Shape.broadcastShape?`).
- `ShapeChange/`: tensor coordinates, flattening and reshapes.
- `Special/`: the special functions of `torch.special` and `jax.lax` (`SpecialFn`): the gamma
  family, the regularized incomplete gamma and beta functions, which are the distribution functions
  of the gamma and beta laws, the Bessel functions of orders zero and one, and the Hurwitz zeta
  function.
- `Statistics/`: the population variance `TorchLean.var` of a finite family of reals.
- [`Tactic/`](../TorchLean/Tensor/Tactic/README.md): the `verify`, `einops`, `except_cases`,
  `tensor_shape` and `reduce_order` tactics.
- `Window/`: pooling past an unpooled leading shape, which pools each slice.

## Files

### Tensors, storage and packs

- `Datatype.lean`: the rank-zero constructor `scalar` and its `item`, the equivalences
  `coordFnEquiv`, `scalarEquiv`, `stackLeadingEquiv` and `vectorEquiv`, indexing (`get?`, `set?` and
  `modify?` at runtime coordinate lists), and the coordinate laws that proofs use.
- `Storage.lean`: physical-storage selection and the `toArray` laws.
- `Rep.lean`: the tensor type `Tensor α shape`, the native row-major buffer with its length
  proof, and `ofFlatFn`, which fills the buffer from a function of the flat index. It also defines
  `set`, `modify`, the row-major `foldl`, which does not convert the buffer, and the shape-aware
  `Repr` and `ToString` instances.
- `Literal.lean`: bracket elaboration for tensor expected types.
- `Constructors.lean`: scalar literals and bounded-index constructors such as `oneHot`.
- `Constructors/Scan.lean`: `getElem_scanr`, the right-to-left recursion that `scanr` computes.
- `Constructors/Checked.lean`: `Tensor.ofArray?`, which builds a tensor from a flat array only when
  its length is the size of the shape, `Tensor.ofRows?`, which builds a matrix from rows only when
  they are rectangular, and `Tensor.requireArray`, which reports a length mismatch as an `IO` error.
- `OfFn.lean`: total constructors that unfold definitionally: the constants `Tensor.zeros` and
  `Tensor.ones`, and `Tensor.ofFn` from an index function.
- `Conversion.lean`: total `from` and `to`, and the zero-copy `reshape`.
- `Promotion.lean`: element conversion (`ElementCast`), the tensor `cast` built on it, and the
  promotion relation (`ElementPromotion`) behind mixed-type arithmetic.
- `Operations.lean`: stacking, concatenation, mixed-dtype arithmetic, shape helpers, and the grids
  `linspace` and `cartesianProd`.
- `Pack.lean`: `TorchLean.Pack`, over any family and importing no tensor module. Runtime
  references, graph variables, error bounds and optimizer states are packs over their own families
  and share its lemmas.
- `TensorPack.lean`: `TensorPack`, the packs of tensors, and the operations that need tensors.
- `SnocGraph.lean`: `TorchLean.SnocGraph`, an SSA graph over any node family, indexed by the
  snoc list of its nodes' shapes, with its forward and reverse traversals; it imports only
  `SnocList.lean`.
- `SnocList.lean`: `TorchLean.SnocList`, a list that grows at its end, one cell per entry, with
  its coercion to `List` and the literal `[a, b]ₛ`; the recorded IR graph and the typed graph of
  `autograd` are indexed by one. It imports nothing.
- `Einops/Semantics/Pack.lean`: the coordinate semantics of `pack` and `unpack`, and `Packed`,
  their result type, whose shape indices carry the checked plan that packs them.
- `SomeTensor.lean`: `SomeTensor`, whose stored shape is checked before a typed tensor is
  recovered.
- `ShapeErasure.lean`: checked conversion between `TensorPack` and arrays of `SomeTensor`.
- `Bytes.lean`: little-endian encoding and decoding of fixed-width words and the checked
  conversion from `Nat` to `UInt32` (`toUInt32?`), with proofs that decoding inverts encoding and
  that the 8- and 4-byte readers agree with the general decoder.

### Shapes, axes and coordinates

- `Shape.lean`: the list-based `Shape` representation, natural-number axes, adjacent-axis swaps
  (`swapAdjacentAtDepth`), well-formedness, and broadcasting: the decidable proposition
  `CanBroadcastTo` with its typeclass wrapper `BroadcastTo`. Natural-number axes come with the
  evidence `AxisInBounds` and `NonemptyAxis`, the extent `axisSize`, and the
  runtime checks `axisInBounds?` and `nonemptyAxis?`.
- `Axes.lean`: axes as `Fin s.rank`, so an axis is in range by construction: extents, the index of
  a coordinate along an axis, the permuted, sliced, padded and erased shapes, the placement
  `BroadcastDims`, and signed axes in PyTorch's convention (`axis?`, `axes?`, `perm?`).
- `Stride.lean`: row-major strides (`stride`), the flat index of a coordinate as the sum of its
  indices times the strides (`Coord.linearize_val_eq_sum`), and `weightedIndex`, which computes
  such a sum from a flat index and is how compiled code computes `permute`.
- `LastAxis.lean` reads last-axis rows, and `Fiber.lean` reads an operation along an axis on the
  fibers through a coordinate.
- `ConcatSlice.lean` reads concatenations, `ShapeChange.lean` holds the `reshape` lemmas, and
  `AdjacentSwap.lean` the adjacent-axis swaps.
- `Sequence.lean`: combinators on leading shape prefixes, and sequence traversal that records its
  length in the result type.

### Scalars

- `Context.lean`: the `Context` typeclass for scalar backends, with algebraic operations,
  comparisons, casts (including `NatCast`), the elementary functions PyTorch adds (`copysign`,
  `isNaN`, `tan`, `exp2`, `log2`, `asinh`, `hypot`, ...) and the little extra structure specs
  need. It also defines the `LawfulContext` class and the capability `Rounding` (`floor`, `ceil`,
  `trunc`, `round` with ties to even, C's `fmod`) for the scalar types that have it.
  `Context/Real.lean` holds the real instances and `Context/Rational.lean` the rational instances,
  scoped in `TorchLean.RationalAlgebraic`. These compute the field operations, the comparisons,
  `abs` and integer powers exactly and give `0` for `exp`, `log`, `sqrt`, `sin`, `cos`, `sinh`,
  `cosh`, `tanh`, `pi` and non-integer powers.
- `ConfiguredBinary.lean`: the storage and `Context` instances of FloatLib's configured binary
  scalars (`FloatLib.Floats.ExecFloat.Binary`). `ConfiguredBinary/Elementary.lean` and
  `ConfiguredBinary/InverseTrigonometric.lean` give their correctly rounded elementary and inverse
  trigonometric functions, `ConfiguredBinary/Complex.lean` their `ComplexFunctions`, FloatLib's
  `ExecComplex` functions and power with each part rounded once (the power where FloatLib certifies
  it), `ConfiguredBinary/Order.lean` proves that every order that covers an axis gives their
  running maxima and minima of the left fold, bit for bit, and `NF.lean` a noncomputable `Context`
  for FloatLib's rounded-real `NF`.
- `HalfPrecision.lean`: FloatLib's native binary16 and bfloat16 carriers as tensor scalars, with
  their `Context`, `Storage` and `FromFloat` instances, which compute the binary32 meaning and round
  once to the format.
- `Rescale.lean`: `Tensor.orFinite` and `Context.rescale`, which recompute a value that is not
  finite from inputs divided by a power of two, as layer, batch and group normalization do.
- `Precision.lean`: `Precision`, the four standard formats a run computes in (binary32, binary64,
  binary16, bfloat16), each with its FloatLib descriptor, from which its size and exact embeddings
  (`formatEmbedsIn`) are read.
- `FromFloat.lean`: `FromFloat` and `ofFloat`, which convert Lean `Float`
  constants into a runtime element type in a chosen rounding mode.
- `Numeric.lean`: `Numeric.sigmoid`, the input-based slopes `sigmoidDeriv` and `tanhDeriv` with
  their pullbacks, the compensated `log1p` and `expm1`, and TorchLean's native binary32 instance of
  FloatLib's `MathFunctions`.
- `Word.lean`: integer words `BitVec w`, read as signed or unsigned integers (`toInteger`,
  `isRepresentable`), with PyTorch's integer operators (`div`, `remainder`, `pow`, `lt`, `le`,
  `maximum`, `minimum`).
- `Erf.lean`: the Gauss error function `erf` on the reals, with the facts `torch.erf` and the exact
  GELU rely on.
- `Complex.lean`: small complex-number support for FFT and FNO-style specifications.
- `ComplexFn.lean`: the 18 complex functions of `jax.lax` that `Op.complexUnary` applies
  (`ComplexFn`), their values over `ℂ`, the capability `ComplexFunctions`, which also gives the
  power that `Op.complexPow` applies, and the layout `s ++ [2]` of complex tensors as pairs of parts
  (`Tensor.pairAt`, `Tensor.ofPairs`).

### Operators

- `Arithmetic.lean`: elementwise maps and pointwise tensor operations, most of them the packed
  kernels of `Tensor.map` and `zipWith`.
- `Elementwise.lean`: the elementwise operators of core ATen and `jax.lax` that `Arithmetic.lean`
  does not define (`sign`, the integral roundings, `fmod`, `remainder`, `maximum`, `fmax`, `clamp`
  with tensor bounds, the comparisons `eq` to `ge` and `isNaN` returning Boolean tensors, `select`,
  `lerp`, `nanToNum`, `tan`, `atan2`, ...) and their scalar functions. Each operator is built over
  `map`, `zipWith` or `zipWith3` and has a read lemma.
- The general operators take their axes as `Fin s.rank`, work at every rank and come with a read
  lemma `op_apply`:
  - `Movement.lean`: data movement (`broadcast`, `permute`, `reshape`, `slice`, `narrow`, `pad`,
    `cat`, `flip`, `broadcastedIota`, `gather`).
  - `Reduce.lean`: `reduce` with `.sum`, `.prod`, `.max` and `.min`, `mean` over chosen axes and
    `meanDenominator` (the element count, or one for an empty shape), the scalar `sum`, `mseLoss`
    with `Loss.Reduction` (the mean or the sum that a reducing loss takes), folds such as `maxAbs`,
    `all`, `dot` and the scalar `prod`, and the splits of a coordinate at
    an axis (`Coord.axisEquiv`, and `Coord.setEquiv` for a replaced extent). `Reduce/Backward.lean`
    holds sums over one axis and the pullbacks of reductions, `Reduce/Fold.lean` holds
    `maxAbsDiff`, `Reduce/ReduceOrder.lean` the reduction orders, `Reduce/Order.lean` what holds
    of the reductions in every order, and `Reduce/Axes.lean` the kept and listed axes of a
    reduction (`Shape.keptAxis`, `Shape.listedAxis`, `Shape.axesFrom`) with the reads of
    coordinates and broadcasts through them.
  - `ArgMax.lean`: `argmax` and `argmin`. `Cumulative.lean`: `cumsum`, `cumprod`, `cummax` and
    `cummin`. `Sort.lean`: `sort` and `topk`.
  - `Contract.lean`: `contract`. `Scatter.lean`: `scatter`. `Statistics.lean`: the variance `var`.
  - `Window.lean`: `conv` and `convTranspose` with dimension numbers (`Shape.ConvDims`) and their
    gradients, `pool` with `.sum`, `.max`, `.min` and `.avg` over any window (`Shape.Window`) and
    its gradient, `smoothMaxPool` and `adaptivePool`.
  - `ConvLayout.lean`: a convolution in any layout is the convolution in PyTorch's layout with its
    input, kernel and output permuted into position order (`conv_atPositions`).
  - `Movement/SpecialForms.lean` reads entries of `cat`, `permute` and `gather` through their
    indices.
- `Random.lean`: the deterministic `TorchLean.Random` helpers (`splitmix64`, `counterStep`,
  `keyOf`, `nextSeed`, `sampleNat`, uniform and normal sampling, dropout keep bits) shared by the
  spec layer and the runtime. `Random/Permutation.lean` builds keyed Fisher-Yates permutations on
  `sampleNat` for data shuffles and feature sampling, and `Random/Gamma.lean` keyed gamma and beta
  draws (`gamma`, `beta`) by the rejection method of Marsaglia and Tsang, for Thompson sampling.

### Linear algebra and theorems

- `LinearAlgebra.lean`: `qr`, its shape modes `QRMode` and its result `QRFactors`.
  `LinearAlgebra/Identity.lean` holds `eye`, and `LinearAlgebra/Algorithms.lean` reference
  numerics such as determinants, inverses and power iteration (`Tensor.det`, `inv?`,
  `powerIteration`), with the cofactor and elimination programs they and `GMM.scores` share
  (`Factorization.determinant`, `inverseEntry`, `eliminate`, `backSubstitute`) written once over
  the scalar operations of a monad (`Factorization.ScalarOps`).
- `Factorization.lean`: the Cholesky and QR recurrences over any scalar backend, with
  `Tensor.cholesky`, `Tensor.solveRidge` and the triangular solves.
- `Householder.lean`: Householder QR of a square matrix (`Tensor.householderQ`), whose factor is
  orthogonal over `ℝ` for every input (`Tensor.householderQ_orthogonal`).
- `Algebra.lean`: backend-generic algebra over commutative semirings, for proofs that do not
  commit to `ℝ`, with the pairing `Tensor.dotProduct` split along the leading axis
  (`dot_eq_sum_unstack`).
- `Reduce/Sum.lean`: `Tensor.sum` as the finite sum of a tensor's coordinates over any
  commutative additive monoid, and the entries of `Tensor.matmul` over any semiring.
- `LinearAlgebra/Matrix.lean`: the Mathlib matrix view of rank-two tensors
  (`Tensor.matrixEquiv`), under which `Tensor.matmul`, the transpose, `Tensor.eye` and the
  Frobenius pairing are Mathlib's matrix operations, each over the scalars whose laws it uses.
- `LinearAlgebra/BlockDiag.lean`: a map applied to every slice over leading axes
  (`Tensor.mapLeading`) is affine when the map is, with the coefficients of one slice between
  coordinates of equal leading part (`Tensor.mapLeading_apply_eq_sum_add`); on flattened tensors
  its matrix is the block-diagonal `Tensor.blockDiag` and its bias the tiled `Tensor.tile`
  (`Tensor.contract_blockDiag_add_tile_eq_reshape_mapLeading`).
- `LinearAlgebra/Norm.lean` and `ShapeChange/Flatten.lean`: the regularized normalization of real
  tensors, and flattening.
- `Euclidean.lean`: the norm, inner product and Euclidean topology of real tensors.
- `AdjacentSwap/Adjoint.lean`: permuting the axes of both arguments of `Tensor.dotProduct` by one
  `σ` keeps their inner product, and the adjoint of `Tensor.permute` by `σ` is `Tensor.permute` by
  `s.unpermute σ h`. `Tensor.permuteCLM`, the permutation as a continuous linear map, is its
  derivative at every point.
- `Movement/BroadcastAdjoint.lean`: `Tensor.broadcast` reads its input along a coordinate map and
  `Tensor.broadcastBackward` sums over the fibers of that map, so the two are adjoint for the dot
  product over any semiring and for the inner product over `ℝ`.
- `List.lean`: fold lemmas for lists.

`Euclidean.lean` transports the inner product of `EuclideanSpace ℝ s.Coord` to `Tensor ℝ s`, so
Mathlib's facts about inner-product spaces apply to real tensors directly. The autograd,
runtime-approximation and model proofs in the NN and Verify layers build on these files. Import the
module that states the fact you use, for example the Euclidean structure:

```lean
import TorchLean.Tensor.Euclidean
```

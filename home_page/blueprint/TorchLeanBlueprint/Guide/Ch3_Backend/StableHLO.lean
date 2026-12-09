import VersoManual
import TorchLean.NN.IR.Loaded
import TorchLean.NN.IR.Order
import TorchLean.NN.IR.Pretty
import TorchLean.NN.IR.Program.Graph
import TorchLeanExamples.Interop.JAX
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open TorchLeanExamples.Interop.JAX
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: importing StableHLO modules into TorchLean's IR. -/

#doc (Manual) "StableHLO" =>
%%%
tag := "stablehlo"
file := "StableHLO"
%%%

JAX, TensorFlow and PyTorch (through `torch_xla`) can all write a computation as a StableHLO
module. TorchLean reads such a module into the same typed IR that its PyTorch and JAX captures
produce, so one importer brings programs from all three frameworks into Lean, where we can check
their types, run them with FloatLib arithmetic and state theorems about them. The examples below
were run on the CPU with JAX 0.12.1, with PyTorch 2.8.0 and `torch_xla` 2.8.0, and for the ATen
capture with PyTorch 2.13.0; every output shown is the output of those runs.

The importer covers a fragment of StableHLO: static shapes, the element types TorchLean has, and
operations that are self-contained in the module. Everything outside it is refused with a reason.
No theorem relates an imported program to the framework source it came from or to XLA's compiled
code.

# MLIR, XLA and StableHLO

MLIR is a compiler infrastructure in which an IR is a set of dialects, each a collection of
operations with declared types and a verifier {Informal.citep mlir2021}[]. XLA is the compiler that
JAX uses for `jax.jit` {Informal.citep jax2018}[], and HLO is its operation set. The
[StableHLO specification](https://openxla.org/stablehlo/spec) describes StableHLO as an operation
set for high-level operations in ML models that works as a portability layer between ML frameworks
and ML compilers. It is an MLIR dialect, and a module can be written as text, as MLIR bytecode, or
as the portable artifact that `jax.export` serializes.

For us, the interesting property is that the specification gives each operation a meaning
independently of any compiler. That meaning is close to the operator semantics TorchLean already
has (see {ref "operator-semantics"}[Operator Semantics]): elementwise arithmetic, `dot_general`
contractions, `reduce` with a body region, `gather` and `scatter`, `while` and `case`. Where the
specification leaves a choice to the implementation, as it does for the order of a reduction, the
importer has to make that choice explicitly, and a theorem about the imported program is about the
choice it made.

# Tensor Types and Operator Semantics

A StableHLO value has a tensor type such as `tensor<5x3xf32>`, a shape and an element type. The
specification allows dynamic dimensions, written `?`, as in `tensor<?x2xf64>`. TorchLean ports
carry static shapes (see {ref "graphs-and-ir"}[the graph IR]), so the importer reads only modules
whose shapes are known: a dynamic dimension, an element type without a TorchLean counterpart and a
quantized type are refused.

Each operation's result type is checked twice. The importer compares the element type and shape it
computes for each result with the type the module declares, and records the module's types in the
document's `declared_types`. On the Lean side, `TorchLean.Op` is indexed by its input and output
ports, so `Program.check` checks every shape against the operator's own type, and `IR.load` checks
that each value has the type the capture declared (`IR.checkDeclared`). An operation whose
attributes go beyond what the IR represents is refused even when its name is mapped: a
`dot_general` algorithm, a `result_accuracy` other than the default, or a `scatter` with several
inputs.

# Importing a Module

{src "python/torchlean/stablehlo.py"}[`torchlean.stablehlo`] parses a module with JAX's MLIR
bindings and reads each operation as the `jax.lax` calls whose semantics are the specification's,
regions as Python functions and `func.call` by its body. It traces the result with
`jax.make_jaxpr` and imports the trace with `torchlean.jaxpr`, so the StableHLO and Jaxpr importers
share one table from operations to IR records. The entry points are:

- `stablehlo.lower(module)`, the capture document of the function `main`;
- `stablehlo.capture(module, *arguments, outputs=...)`, the same document with the arguments of a
  run and the outputs the producer gave for them;
- `stablehlo.function(module)`, the module as a Python function of `jax.lax` calls.

`torchlean.verify` then sends the document to the Lean checker, which decodes the artifact, checks
the program and runs it on the arguments. Because the parser comes from JAX, the importer needs JAX
whichever framework wrote the module; it is tested with JAX 0.12.1.

An operation is imported or refused with its name and a reason, never dropped. JAX lowers
`jnp.linalg.cholesky` on the CPU to a LAPACK call, and the import refuses it:

```terminal +output
StableHLO import: stablehlo.custom_call @lapack_spotrf_ffi: it calls code outside the module
```

# A JAX Function

The first example is the sum of squares, lowered by `jax.jit` and imported with the output that
XLA computed for it:

```
import numpy as np
import jax, jax.numpy as jnp
import torchlean
from torchlean import stablehlo

def sum_squares(x):
    return jnp.sum(x * x)

x = np.arange(1, 5, dtype=np.float32)
module = jax.jit(sum_squares).lower(x).as_text()
y = np.asarray(jax.jit(sum_squares)(x))
document = stablehlo.capture(module, x, outputs=[y])
report = torchlean.verify(document, checks=("types", "execute", "compare"),
                          bitwise=True, export="SumSquaresHLO.lean")
print(y, report["ok"])
for check in report["checks"]:
    print(check["name"], check["status"])
```

The module that JAX writes, with its long lines wrapped (the wrapped text imports to the same
artifact):

```
module @jit_sum_squares attributes {mhlo.num_partitions = 1 : i32,
    mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4xf32>)
      -> (tensor<f32> {jax.result_info = "result"}) {
    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0]
        : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
  }
}
```

The report:

```terminal +output
30.0 True
types checked
execute executed
compare compared
```

The message of the `compare` check states its scope: "Interchange words, including NaN signs and
payloads, agree for the supplied arguments only."

We print the graph of the exported `SumSquaresHLO.program` with `IR.Node.prettyLine`, using a
small helper compiled against the export:

```
def printGraph (p : IR.Program) : IO Unit :=
  match p.graph? with
  | some (g, d) => do
      IO.println s!"one scalar type, binary32: {d == some IR.DType.float32}"
      for h : i in [:g.nodes.size] do
        IO.println (IR.Node.prettyLine i g.nodes[i])
      IO.println s!"outputs: {g.outputs.toList.map IR.Ref.pretty}"
  | none => IO.println "not a graph"

#eval printGraph SumSquaresHLO.program
```

The imported program is a graph of three nodes at one scalar type, binary32:

```terminal +output
one scalar type, binary32: true
0: input 0 out=[4]
1: mul inputs=[0, 0] out=[4]
2: reduce inputs=[1] out=[]
outputs: [2]
```

The `reduce` with the `add` body and the zero init value became one `Op.reduce` of the sum, whose
record fixes its order as `leftFold`; the init constant is gone because zero is the sum's own init
value. This is the same graph that {src "TorchLeanExamples/Interop/JAX.lean"}[`sumSquaresGraph`]
builds in Lean for the Jaxpr example:

```lean (name := shloLocalGraph)
-- The graph built in Lean, printed with the same function.
#eval show IO Unit from do
  let g ← IO.ofExcept (sumSquaresGraph [4])
  for h : i in [:g.nodes.size] do
    IO.println (IR.Node.prettyLine i g.nodes[i])
```

```leanOutput shloLocalGraph
0: input 0 out=[4]
1: mul inputs=[0, 0] out=[4]
2: reduce inputs=[1] out=[]
```

## The Lean Statement

With `export="SumSquaresHLO.lean"`, `torchlean.verify` writes a Lean module that embeds the capture
document. It defines `SumSquaresHLO.artifact` and `SumSquaresHLO.program` and proves, by
`decide +kernel`, that the artifact is the decoding of this exact document (`artifact_decoded`) and
that the program passes `Program.check .reference` (`program_checked`). A second file then proves
that the imported graph is `sumSquaresGraph [4]`, again by kernel evaluation, and transfers the
existing real-number theorem `sumSquaresGraph_permutation` to it:

```
import SumSquaresHLO
import TorchLeanExamples.Interop.JAX
open TorchLean TorchLeanExamples.Interop.JAX

/-- The graph of the imported program is the graph that `sumSquaresGraph` builds at `[4]`. -/
theorem imported_graph :
    SumSquaresHLO.program.graph?.map Prod.fst = (sumSquaresGraph [4]).toOption := by
  decide +kernel

/-- Evaluated over the reals, the imported graph gives the same value on a vector and on every
permutation of its entries. -/
theorem imported_permutation (σ : Equiv.Perm (Fin 4)) (x y : Tensor ℝ [4])
    (h : ∀ i, y[i] = x[σ i]) {g : IR.Graph} {d : Option IR.DType}
    (hg : SumSquaresHLO.program.graph? = some (g, d)) :
    g.eval {} [⟨.value [4], y⟩] = g.eval {} [⟨.value [4], x⟩] := by
  have hsome : some g = (sumSquaresGraph [4]).toOption := by simpa [hg] using imported_graph
  have hs : sumSquaresGraph [4] = .ok g := by
    cases e : sumSquaresGraph [4] with
    | error m => simp [e, Except.toOption] at hsome
    | ok g' => simp only [e, Except.toOption, Option.some.injEq] at hsome; rw [hsome]
  have hperm := sumSquaresGraph_permutation σ x y h
  rw [hs] at hperm
  exact hperm

#print axioms imported_permutation
#print axioms imported_graph
```

Compiled against the exported module, the file reports only the standard axioms:

```terminal +output
'imported_permutation' depends on axioms: [propext, Classical.choice, Quot.sound]
'imported_graph' depends on axioms: [propext, Classical.choice, Quot.sound]
```

This theorem covers one imported program, the graph of this module at shape `[4]`, and every real
input vector. It is a statement about the graph evaluated over ℝ. At binary32 the program runs as
the same graph at binary32 (`Program.run_graph?_ok`, below), where a sum of reordered entries can
round differently, so the theorem says nothing about the order-independence of the float32 result.

# A PyTorch Module through `torch_xla`

The second example starts from a PyTorch module. `torch_xla` 2.8 exports it through `torch.export`
and writes the StableHLO text; running the exported program gives the reference output:

```
import numpy as np
import torch
from torch_xla.stablehlo import exported_program_to_stablehlo

class AffineReluSum(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 3)

    def forward(self, x):
        return torch.relu(self.fc(x)).sum(dim=1)

model = AffineReluSum().eval()
with torch.no_grad():
    model.fc.weight.copy_(torch.tensor([[1., -2., 0., 1.], [2., 1., -1., 0.], [-1., 0., 2., 1.]]))
    model.fc.bias.copy_(torch.tensor([0.5, -1., 0.]))
x = torch.tensor([[1., 2., -1., 0.], [0., -1., 2., 1.], [3., 0., 1., -2.],
                  [-1., -1., -1., -1.], [2., 2., 0., 1.]])
program = exported_program_to_stablehlo(torch.export.export(model, (x,)))
with open("affine.mlir", "w") as f:
    f.write(program.get_stablehlo_text("forward"))
y = program(x).cpu().numpy()
print(y)
np.savez("affine.npz", x=x.numpy(), weight=model.fc.weight.detach().numpy(),
         bias=model.fc.bias.detach().numpy(), y=y)
```

```terminal +output
[4.  8.5 5.5 0.5 5. ]
```

`torch_xla` makes the parameters arguments of `main`, the bias first, then the weight and the
input:

```
module @IrToHlo.22 attributes {mhlo.cross_program_prefetches = [],
    mhlo.input_output_alias = [], mhlo.is_dynamic = false,
    mhlo.use_auto_spmd_partitioning = false} {
  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<5x4xf32>)
      -> tensor<5xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<5x3xf32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.transpose %arg1, dims = [1, 0] {result_layout = dense<[0, 1]>
        : tensor<2xindex>, xla_shape = "f32[4,3]{0,1}"} : (tensor<3x4xf32>) -> tensor<4x3xf32>
    %1 = stablehlo.dot_general %arg2, %0, contracting_dims = [1] x [0],
        precision = [DEFAULT, DEFAULT] : (tensor<5x4xf32>, tensor<4x3xf32>) -> tensor<5x3xf32>
    %2 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<5x3xf32>
    %3 = stablehlo.add %1, %2 : tensor<5x3xf32>
    %4 = stablehlo.maximum %3, %cst : tensor<5x3xf32>
    %5 = stablehlo.reduce(%4 init: %cst_0) applies stablehlo.add across dimensions = [1]
        : (tensor<5x3xf32>, tensor<f32>) -> tensor<5xf32>
    return %5 : tensor<5xf32>
  }
}
```

The import runs in the JAX environment and passes the arguments in that order:

```
import numpy as np
import torchlean
from torchlean import stablehlo

module = open("affine.mlir").read()
run = np.load("affine.npz")
print([(a.shape, a.dtype) for a in stablehlo.function(module).arguments])
document = stablehlo.capture(module, run["bias"], run["weight"], run["x"], outputs=[run["y"]])
report = torchlean.verify(document, checks=("types", "execute", "compare"),
                          bitwise=True, export="AffineHLO.lean")
print(report["ok"])
```

```terminal +output
[((3,), dtype('float32')), ((3, 4), dtype('float32')), ((5, 4), dtype('float32'))]
True
```

The imported graph, printed by `printGraph AffineHLO.program`, follows the module operation by
operation. The ReLU is a `maximum` against the zero constant. The `transpose` attributes
`result_layout` and `xla_shape`, which describe the result's memory layout, are ignored, as is every
attribute the importer does not read:

```terminal +output
one scalar type, binary32: true
0: input 0 out=[3]
1: input 1 out=[3, 4]
2: input 2 out=[5, 4]
3: const out=[5, 3]
4: permute inputs=[1] out=[4, 3]
5: contract inputs=[2, 4] out=[5, 3]
6: broadcast inputs=[0] out=[5, 3]
7: add inputs=[5, 6] out=[5, 3]
8: maximum inputs=[7, 3] out=[5, 3]
9: reduce inputs=[8] out=[5]
outputs: [9]
```

The same model captured directly with `torchlean.verify(model, x)` under PyTorch 2.13.0 takes the
ATen route described in {ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability]. That graph has
a single `linear` node reading the weight and bias as constants of the payload, followed by `relu`
and `reduce`, and it also matches PyTorch's output word for word on this input. The two routes give
different IR programs for one PyTorch model, and no theorem relates them to each other.

For this program, the exported module proves `program_checked`, and one more kernel evaluation
proves that it is an operator graph at the single scalar type binary32:

```
import AffineHLO
import TorchLean.NN.IR.Program.Graph
open TorchLean

/-- The imported torch_xla program is an operator graph at one scalar type, binary32. -/
theorem affine_graph_float32 :
    AffineHLO.program.graph?.map Prod.snd = some (some IR.DType.float32) := by
  decide +kernel
```

That is the hypothesis `Program.run_graph?_ok` needs to run the program as `Graph.run` of its graph
in binary32. We have no theorem relating this graph to a real-number specification of the module.

# Control Flow

StableHLO writes loops and branches as `while` and `case` operations with regions. Where the trip
count of a `while` is known at import, the import unrolls it, up to 65,536 iterations in all. Where
it depends on an argument, the import writes a flow artifact: an `IR.Flow` of typed programs with
the constructors `block`, `skip`, `seq`, `cond`, `scan` and `whileLoop`. The example below has a
loop whose trip count is an argument and a branch on the sign of a sum:

```
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
import torchlean
from torchlean import stablehlo

def grow(x, n):
    _, y = lax.while_loop(lambda s: s[0] < n,
                          lambda s: (s[0] + 1, s[1] * 2.0 - 1.0), (jnp.int32(0), x))
    return lax.cond(jnp.sum(y) > 0.0, lambda v: v * 0.5, lambda v: -v, y)

x = np.array([2., -1., 0., 3.], dtype=np.float32)
module = jax.jit(grow).lower(x, np.int32(3)).as_text()
for n in (0, 3, 5):
    y = np.asarray(jax.jit(grow)(x, np.int32(n)))
    document = stablehlo.capture(module, x, np.int32(n), outputs=[y])
    report = torchlean.verify(document, checks=("types", "execute", "compare"), bitwise=True)
    print(n, y, report["ok"])
print(document["artifact"]["fuel"])
```

The module, with long lines wrapped:

```
module @jit_grow attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<i32>)
      -> (tensor<4xf32> {jax.result_info = "result"}) {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %0:3 = stablehlo.while(%iterArg = %arg1, %iterArg_1 = %c, %iterArg_2 = %arg0)
        : tensor<i32>, tensor<i32>, tensor<4xf32>
    cond {
      %5 = stablehlo.compare LT, %iterArg_1, %iterArg, SIGNED
          : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %5 : tensor<i1>
    } do {
      %c_3 = stablehlo.constant dense<1> : tensor<i32>
      %5 = stablehlo.add %iterArg_1, %c_3 : tensor<i32>
      %cst_4 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
      %6 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<4xf32>
      %7 = stablehlo.multiply %iterArg_2, %6 : tensor<4xf32>
      %cst_5 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
      %8 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<4xf32>
      %9 = stablehlo.subtract %7, %8 : tensor<4xf32>
      stablehlo.return %iterArg, %5, %9 : tensor<i32>, tensor<i32>, tensor<4xf32>
    }
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%0#2 init: %cst) applies stablehlo.add across dimensions = [0]
        : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %2 = stablehlo.compare GT, %1, %cst_0, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %3 = stablehlo.convert %2 : (tensor<i1>) -> tensor<i32>
    %4 = "stablehlo.case"(%3) ({
      %5 = stablehlo.negate %0#2 : tensor<4xf32>
      stablehlo.return %5 : tensor<4xf32>
    }, {
      %cst_1 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
      %5 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4xf32>
      %6 = stablehlo.multiply %0#2, %5 : tensor<4xf32>
      stablehlo.return %6 : tensor<4xf32>
    }) : (tensor<i32>) -> tensor<4xf32>
    return %4 : tensor<4xf32>
  }
}
```

One module serves all three trip counts, and each run agrees with XLA word for word:

```terminal +output
0 [ 1.  -0.5  0.   1.5] True
3 [ 4.5 -7.5 -3.5  8.5] True
5 [ 16.5 -31.5 -15.5  32.5] True
65536
```

The artifact is a `seq` of an entry block, a `whileLoop` whose test block computes the `compare LT`
and whose body block computes the update, a block that computes the sum and the branch index, and a
`cond` with the two branches of the `case`. `IR.Flow.branchOf` selects the last branch at an index
out of range, as the specification's `case` does. A `whileLoop` runs at most `fuel` iterations
each time it is entered, 65,536 by default, and a run whose test still holds after that fails. With
`fuel=4` passed to `capture`, the run at `n = 4` passes, and the run at `n = 5` reports
`while: out of fuel` for `execute` and `compare`.

The export of this document proves `programs_checked`: every block's program passes
`Program.check .reference`. The checker's `types` request also checks that the blocks compose
(`IR.Flow.types`) along every path through the branches and iterations. The general theorems about
flows, such as `Flow.eval_whileLoop` (a loop whose test holds before each of the first `k`
iterations and not after them, with `k ≤ fuel`, is its body unrolled `k` times), hold for every
flow. Relating the loop of this flow to the closed form $`y_n = 2^n (x - 1) + 1` of its carried
vector over ℝ would need a proof about its blocks that we have not written.

# Precision and Floating-Point Semantics

The artifact records an element type for every node: the `scalars` list of the sum-of-squares
document gives each node the binary format with 8 exponent bits and 23 fraction bits. The checker
runs a program on `IR.Program.Machine.reference`, which computes in FloatLib's model of each
declared binary format, with native Booleans and integer words, and decodes arguments and
constants from their exact words (see {ref "floats"}[Floating-Point Semantics]). Casts are
FloatLib's `Model.cast` (`IR.Binary.cast_value`). For an IEEE operand, `reduce_precision` casts to
the format with fewer fraction bits and back, which rounds once for every finite operand whose first
cast does not overflow (`IR.ReducePrecision.toReal_reduce_ieee`).

## Reduction Order

The specification leaves the order of a reduction to the implementation: its schedule is an
implementation-defined binary tree over the entries, with the init value where and as often as the
backend chooses. The IR runs each reduction as the row-major left fold with the init value once,
and the `order` field of each `reduce` record says so. Over the reals the choice does not matter:

```lean (name := shloLeftFold)
#check @IR.Graph.eval_withLeftFold_real
```

```leanOutput shloLeftFold (whitespace := lax)
@IR.Graph.eval_withLeftFold_real : ∀ {g : IR.Graph} {payload : IR.Payload ℝ}
  {inputs outputs : List (ErasedValue ℝ)},
  g.eval payload inputs = Except.ok outputs → g.withLeftFold.eval payload inputs = Except.ok outputs
```

In floating point it does. `IEEE754.abs_fold_add_sub_le` bounds the error of an ordered sum in an
IEEE format: for an order that covers the `n` entries and the start value once each
(`Tensor.ReduceOrder.Covers`), whose tree has depth $`d`, and a computed sum $`\hat s` that is
finite,
$$`|\hat s - (s_0 + \textstyle\sum_i v_i)| \le ((1 + u)^d - 1)\,(|s_0| + \textstyle\sum_i |v_i|),`
where $`s_0` is the start value, $`v_i` are the entries and $`u` is the unit roundoff of the
format.

The bound covers sums only, in an IEEE format with correctly rounded addition, and it assumes the
computed sum is finite. Products, maxima and minima have no such bound. So a statement about the
sum a backend computed can be made at the tree that backend used, provided that tree holds the init
value once; a theorem about the imported program itself is about the left fold.

# Operator Coverage

The {src "python/README.md"}[package README] lists every operation of the specification with the
IR operators it is imported as, or the reason it is refused. In outline:

- elementwise arithmetic, comparisons, bitwise operations and conversions map to the `Op` of the
  same meaning, with the spec's Boolean `add` and `multiply` as `or` and `and`;
- shape operations (`reshape`, `transpose`, `broadcast_in_dim`, `slice`, `concatenate`, `pad`) map
  to their IR operators, and `dot_general` and `convolution` to `Op.contract` and `Op.conv` with
  their dimension numbers and precision;
- `reduce`, `reduce_window`, `select_and_scatter`, `scatter` and `sort` are imported with their
  bodies, subject to the restrictions on bodies the README lists, and `gather` as `Op.gather` of
  its index tuples;
- `while`, `case`, `if`, `map`, `composite`, `call` and `async_start` are imported by their regions;
- `batch_norm_*`, `cholesky`, `triangular_solve`, `fft` and `rng_bit_generator` are expanded into
  IR operators;
- the CHLO operations the README lists, such as `erf`, `top_k` and `next_after`, are imported
  too, and the other CHLO operations are refused by name.

# Comparison with Native Execution

{srcDir "scripts/checks/stablehlo"}[`scripts/checks/stablehlo`] holds 15 recorded modules: six
written by JAX 0.12.1 (one of them as a portable bytecode artifact), five by TensorFlow 2.22.0 and
four by PyTorch 2.8.0 with `torch_xla` 2.8.0, covering affine layers, convolutions, scatters and
gathers, sorts, loops and windowed reductions. `StableHLOImport.test_recorded_modules` in
{src "scripts/checks/test_python_boundary.py"}[`test_python_boundary.py`] imports each, runs it in
Lean and compares its outputs with those of the producer's run on XLA's CPU backend, word for word:

```terminal
python scripts/checks/test_python_boundary.py StableHLOImport -v
```

```terminal +output
test_recorded_modules (__main__.StableHLOImport.test_recorded_modules) ... ok

----------------------------------------------------------------------
Ran 1 test in 1.771s

OK
```

Most of these arguments are small integers, so that every sum is exact and the outputs are those of
every reduction order. Agreement on them tests the operator mapping, not the rounding of a
reordered sum.

A run can also find a difference between producers. For `torch.relu` written by `torch_xla` as
`stablehlo.maximum(x, 0)`, at the input `[-0.0, 0.0, -1.0, 2.0]` the module's own run under
`torch_xla` 2.8 returns the words `[0x80000000, 0, 0, 0x40000000]`: the first entry is `-0`. The
import returns `+0` there, as `Op.maximum` is IEEE 754-2019 `maximum`, which orders `-0` below
`+0`, and the `compare` request fails on that element. JAX 0.12.1's XLA computes `+0` for
`lax.max` at the same input. Eager `torch.relu` also keeps `-0`, which is why TorchLean's PyTorch
exporter writes `torch.relu(x) + 0.0` (see the docstring of `Op.relu`).

# What Is Proved About an Imported Program

For every document that loads, `IR.loadFlow_ok` states that each block's program passes
`Program.check` and its payload `Payload.check`, and that each value has the element type and shape
the capture declared:

```lean (name := shloLoadFlow)
#check @IR.loadFlow_ok
```

```leanOutput shloLoadFlow (whitespace := lax)
@IR.loadFlow_ok : ∀ {document : Lean.Json} {device : Backend.Device}
  {flow : IR.Flow (IR.Program × IR.Program.Payload IR.Program.Machine.reference)} {fuel : ℕ},
  IR.loadFlow document device = Except.ok (flow, fuel) →
    (∀ b ∈ flow.blocks, b.1.check IR.Program.Machine.reference = Except.ok () ∧
      b.2.check b.1 = Except.ok ()) ∧
      ∃ declared,
        IR.declaredTypes document = Except.ok declared ∧
          ∀ e ∈ declared, ∃ p, (List.map (fun x => x.1) flow.blocks)[e.block]? = some p ∧
            p.Declares e
```

A program whose steps are all graph nodes at one scalar type runs as `Graph.run` of its graph at
that type, with no conversion flag raised, so every theorem about `Graph` applies to it:

```lean (name := shloRunGraph)
#check @IR.Program.run_graph?_ok
```

```leanOutput shloRunGraph (whitespace := lax)
@IR.Program.run_graph?_ok : ∀ {p : IR.Program} {R : IR.Program.Machine}
  {P : IR.Program.Payload R} {args : Array (IR.Program.Value R)} {g : IR.Graph} {d : IR.DType}
  {ctx : Context (R.Carrier d)},
  p.graph? = some (g, some d) →
    R.arithmetic d = some ctx →
      p.check R = Except.ok () →
        P.check p = Except.ok () →
          args.size = p.arity →
            ∀ {args' : List (ErasedValue (R.Carrier d))},
              List.mapM (fun x => x.toErased (some d)) args.toList = Except.ok args' →
                ∀ (vs : Array (List (IR.Program.Value R)))
                  (flags : FloatLib.Floats.ExecFloat.ConversionStatus),
                  p.run R P args = Except.ok (vs, flags) ↔
                    ∃ ws,
                      g.run (P.graph d) args' = Except.ok ws ∧
                        vs = Array.map (fun x => List.map (IR.Program.Value.ofErased (some d)) x)
                          ws ∧ flags = { }
```

Proofs about an imported program use these theorems with the export of its document. The export
proves `artifact_decoded` and `program_checked` (or `programs_checked` for a flow) by kernel
evaluation; it does not prove the payload and declared-type checks of `IR.load`, which the checker
runs. On top of that, a proof such as `imported_permutation` above is a theorem about one imported
program and all inputs, in the semantics of the IR.

The `execute` and `compare` requests are checks on the supplied arguments only. Nothing on this
page proves that the import preserves the meaning of the StableHLO module, that the module
preserves the meaning of the framework program it was lowered from, or that XLA computes what the
IR computes. Each of those links is tested, by the recorded modules and by checks like the ones
above, not proved.

# Unsupported Operations and Semantic Differences

The import refuses, by name and with a reason:

- `custom_call`, unless it only annotates its one operand, because it calls code outside the
  module; JAX's CPU lowering uses such calls for LAPACK routines (`eigh`, `qr`, `lu`, `cholesky`,
  the triangular solves), so those functions are refused when lowered on the CPU;
- tokens (`after_all`, `create_token`) and the operations whose values the runtime sets or takes
  (`infeed`, `outfeed`, `send`, `recv`);
- quantized types and `uniform_quantize` and `uniform_dequantize`;
- dynamic dimensions, and the dynamic operations whose window, padding or bounds are computed at
  run time;
- a function without arguments or without results;
- the operations of the specification that no TorchLean operator computes, and the operations of
  dialects that JAX does not load.

Where the specification and `jax.lax` differ, the import follows the specification:

- `gather`, `dynamic_slice` and `dynamic_update_slice` clamp their start indices, where `jax.lax`
  counts a negative start from the end;
- `scatter` skips each update entry that falls outside the operand, where XLA skips the whole
  window of a start that lies partly outside;
- `case` runs its last branch at an index out of range;
- `compare` follows its `compare_type`, and the `power` of integers is the spec's wrapping product.

Other semantic choices are the importer's own. A reduction is a left fold, where the specification
lets the backend choose a tree. Integer overflow wraps, where the specification leaves it
implementation-defined. `rng` draws from TorchLean's generator, since the specification leaves the
generator to the implementation. The package README lists the
remaining cases, including the places where a JAX module and its Jaxpr import differently.

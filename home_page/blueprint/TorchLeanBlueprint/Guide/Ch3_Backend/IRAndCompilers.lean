import VersoManual
import TorchLean.NN.IR.Builder
import TorchLean.NN.IR.Flow
import TorchLean.NN.IR.Order
import TorchLean.NN.IR.Pretty
import TorchLean.NN.IR.Program.Graph
import TorchLean.NN.JAX
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open IR
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: typed programs, framework import and graph transformations in TorchLean's IR. -/

#doc (Manual) "IR and Compilers" =>
%%%
tag := "ir-and-compilers"
file := "IR-and-Compilers"
%%%

The previous pages built the forward IR from Lean models. This page treats the IR as a common
formal representation of ML computations that do not start in Lean. A PyTorch module, a JAX
function or a StableHLO module is captured by its own framework, translated into the records of
TorchLean's registered operators, and loaded by Lean into a typed program. From then on the
computation has a Lean semantics, and the same checker, interpreter, transformations and theorems
apply to it whichever framework produced it. Researchers don't have to rewrite a model in Lean to
analyze it.

The approach is framework-independent, but the supported fragment is finite and stated. Each
importer translates the operations it knows into registered operators and refuses everything else
with a reason. Nothing on this page claims that an arbitrary PyTorch or JAX program compiles, and
no theorem relates an imported document to the framework program it came from. What Lean proves is
a statement about the loaded program; what the frameworks contribute is evidence from executing
both sides on the same inputs.

# Representations
%%%
tag := "ir-representations"
%%%

TorchLean has several representations of a computation, and they are not interchangeable:

:::table +header
*
  * Representation
  * Built by
  * Contents
  * Meaning
*
  * `IR.Graph`
  * `IR.lowerForward`, `Graph.Builder`, `Program.graph?`
  * input, constant and operator nodes; references; outputs
  * `Graph.eval` at any scalar with a `Context`
*
  * `IR.Program`
  * the loaders `IR.load`, `IR.loadFlow`, `JAX.load`
  * graph nodes plus casts, calls, platform choices, pullbacks and assertions, each with a
    `DType`
  * `Program.run` under a runtime `Program.Machine`
*
  * `IR.Flow β`
  * `IR.loadFlow`, `JAX.load`
  * blocks `β` composed by `seq`, `cond`, `scan` and `whileLoop`
  * `Flow.eval` with a fuel bound
*
  * `TypedGraph`
  * `TorchLean.Program.lowerToTypedGraph`, `nn.Sequential.lowerToTypedGraph`
  * shape-indexed SSA nodes with forward, JVP and VJP functions
  * differentiation
*
  * tape
  * eager execution
  * runtime handles, saved values and the execution order of one run
  * reverse accumulation of that run
:::

The first three form the forward IR that importers produce and verifiers read. `IR.Graph` is the
single-scalar core, described on {ref "graphs-and-ir"}[the Graph IR page]. `IR.Program` extends it
with typed steps that framework programs need, and `IR.Flow` adds branches and loops over blocks
of programs.

`TypedGraph` and the tape belong to automatic differentiation. A `TypedGraph` stores `GraphData`,
shape-indexed SSA nodes that carry executable forward, JVP and VJP functions, and
{ref "runtime-autograd"}[Runtime and Autograd] develops it together with the tape. The forward IR
has no gradient buffers and no saved values. Where an imported program needs derivatives, such as
an ATen backward operator, it holds a `pullback` step, which computes the dense pullback of one
registered operator's rule (`Op.pullback`) and is an ordinary forward step of the program. The
derivative theorems of {ref "autograd-proofs"}[Autograd Proofs] concern `GraphData` and the tape,
and the IR's own derivative statements are the local tangent rules listed under graph
transformations below.

# Typed Programs
%%%
tag := "ir-typed-programs"
%%%

A framework program has values of several element types, conversions between them and steps that
are not tensor operators. `IR.Program` holds an array of typed steps, each a step together with
the element type (`DType`) of its scalar ports, and the program's outputs. A step is one of six
cases:

```
inductive Step where
  /-- An input, constant or operator node. -/
  | node (n : IR.Node)
  /-- Convert the output `source` with `rounding` to `port`. -/
  | cast (rounding : IEEERoundingMode) (source : Ref) (port : Port)
  /-- Call `name` on `args`, whose declared types are `signature`, returning `port`. -/
  | call (name : Lean.Name) (args : Array Ref) (signature : List PortType) (port : Port)
  /-- The position in `choices` of the last choice that names the device the program runs on, or
  else of the last default, `none`, as an `int32` scalar (`Step.platformPort`): JAX's
  `platform_index`. -/
  | platform (choices : List (Option (List Backend.Device)))
  /-- The cotangents of the inputs of the operator `o` on the outputs `inputs`, where the outputs in
  entry `k` of `cotangents` sum to the cotangent of output `k` of `o` (none, or no entry `k` at
  all, for zero): the dense pullback of `o`'s rule (`Op.pullback`), one value per input of `o` at
  its shape (`Step.pullbackPorts`), zero at an input that is not a value. -/
  | pullback (o : Operator) (inputs : Array Ref) (cotangents : Array (Array Ref))
  /-- The output `value`, at `port`, where the Boolean scalar `holds` is true, and a failure with
  `message` where it is false: PyTorch's `_assert_scalar` of a check that torch.export leaves to
  the run, such as that a size read from data is in its range. -/
  | assert (holds value : Ref) (port : Port) (message : String)
```

The element types cover the configured FloatLib binary and decimal formats, posits, signed and
unsigned integers of any width, Booleans, rationals, reals, complex numbers over a component type
and named extensions with natural-number parameters. A program's meaning depends on a runtime
`Program.Machine`, which supplies the carrier, storage, arithmetic and conversions of each element
type and the reader of interchange words. The reference runtime `Machine.reference` computes each
binary step with FloatLib at its declared format, Booleans as `Bool` and integers as `BitVec`
words, and rejects the element types it doesn't implement. `Program.check R` is the structural
check of a program under `R`: element types, references to earlier outputs at accepted ports,
operator attributes, outputs and input indices. `Program.Payload.check` checks the constants and
implementations a payload supplies against the program.

Two theorems connect typed programs to the graph theory. `Program.run_eq_foldlM` states that the
run of a checked program with a checked payload is a left fold of its steps, so a property of
intermediate values and conversion flags can be proved one step at a time.
`Program.run_graph?_ok` states that a checked program whose steps are all graph nodes at one
scalar `d` runs exactly as its graph `Graph.run` at `d`, with no conversion flag raised, and
`Program.run_graph?_none` covers programs with no scalar ports. Once `Program.graph?` recognizes
an imported program as a graph, every theorem about that graph's run at `d` holds for the program,
and the same graph can be evaluated at any other scalar, such as `ℝ`:

```lean (name := irRunGraph)
#check @IR.Program.run_graph?_ok
```
```leanOutput irRunGraph (whitespace := lax)
@Program.run_graph?_ok : ∀ {p : Program} {R : Program.Machine}
  {P : Program.Payload R} {args : Array (Program.Value R)}
  {g : Graph} {d : DType} {ctx : Context (R.Carrier d)},
  p.graph? = some (g, some d) →
    R.arithmetic d = some ctx →
      p.check R = Except.ok () →
        P.check p = Except.ok () →
          args.size = p.arity →
            ∀ {args' : List (ErasedValue (R.Carrier d))},
              List.mapM (fun x => x.toErased (some d)) args.toList =
                  Except.ok args' →
                ∀ (vs : Array (List (Program.Value R)))
                  (flags : FloatLib.Floats.ExecFloat.ConversionStatus),
                  p.run R P args = Except.ok (vs, flags) ↔
                    ∃ ws,
                      g.run (P.graph d) args' = Except.ok ws ∧
                        vs = Array.map
                            (fun x => List.map (Program.Value.ofErased (some d)) x) ws ∧
                          flags = { }
```

# Control Flow
%%%
tag := "ir-control-flow"
%%%

Branches and loops are not graph nodes. `IR.Flow β` composes straight-line blocks `β`, typed
programs with their payloads in the case of imports, on a state that is a list of values:

```
inductive Flow (β : Type) where
  /-- The block `b` on the state. -/
  | block (b : β)
  /-- The state unchanged. -/
  | skip
  /-- `first`, then `second` on its result. -/
  | seq (first second : Flow β)
  /-- Branch `i` on the rest of the state, `i` the index of its first value (`branchOf`). -/
  | cond (branches : List (Flow β))
  /-- `body` `length` times, each time on the previous state. -/
  | scan (length : Nat) (body : Flow β)
  /-- `body` while `test` on the state returns one value that holds. -/
  | whileLoop (test body : Flow β)
```

A language `Flow.Lang m β V` says how a block runs, which branch index a value holds and whether a
value holds. `Flow.graphs α` runs blocks of IR graphs by `Graph.eval`, and `Flow.programs R` runs
typed programs by `Program.eval` and merges their conversion flags. The semantics
`Flow.eval L fuel` is total: a `whileLoop` runs its body at most `fuel` times each time it is
entered and fails if its test still holds then. Imported artifacts record their fuel; the Python
importers write `1 << 16`.

The flow below doubles a scalar while it is below a limit. Starting from `1` with limit `10`, the
body runs four times. With fuel `4` the loop ends at `16`, and with fuel `3` the test still holds
after the third iteration and evaluation fails:

```lean (name := irFlowDef)
/-- The loop test: whether the first value is below the
second. -/
def belowLimit : Except String Graph :=
  let (b, x) := ({} : Graph.Builder).input 0 (.value [])
  let (b, n) := b.input 1 (.value [])
  let (b, t) := b.op (Op.lt (s := [])) [x, n]
  b.build t.toArray

/-- The loop body: double the first value and keep the
second. -/
def doubleFirst : Except String Graph :=
  let (b, x) := ({} : Graph.Builder).input 0 (.value [])
  let (b, n) := b.input 1 (.value [])
  let (b, y) := b.op (Op.add (s := [])) [x, x]
  b.build (y.toArray.push n)

/-- Evaluate the loop at `Float` on the state `[x, n]`. -/
def runDoubling (fuel : Nat) (x n : Float) : String :=
  let state : List (ErasedValue Float) :=
    [⟨.value [], Tensor.scalar x⟩,
     ⟨.value [], Tensor.scalar n⟩]
  let result := do
    let flow : Flow (Graph × Payload Float) :=
      .whileLoop (.block (← belowLimit, {}))
        (.block (← doubleFirst, {}))
    Flow.eval (Flow.graphs Float) fuel flow state
  match result with
  | .error e => s!"error: {e}"
  | .ok values => toString (values.map fun
      | ⟨⟨.value, _⟩, t⟩ => Tensor.pretty t
      | _ => "not a value")
```

```lean (name := irFlowRun)
#eval do
  IO.println (runDoubling 4 1 10)
  IO.println (runDoubling 3 1 10)
```
```leanOutput irFlowRun
[16.000000, 10.000000]
error: while: out of fuel
```

A `cond` reads its index from the first value of the state, as an index, integer or Boolean
scalar. An index that is negative or past the last branch selects the last branch, as StableHLO's
`case` does (`Flow.branchOf`):

```lean (name := irBranchOf)
#eval ([-1, 0, 1, 5] : List Int).map (Flow.branchOf 2)
```
```leanOutput irBranchOf
[1, 0, 1, 1]
```

For every language, flow, fuel and state, `Flow.eval_scan` proves that `scan n body` is `body`
unrolled `n` times, and `Flow.eval_whileLoop` that a loop whose test holds before exactly the first
`k ≤ fuel` iterations is `body` unrolled `k` times; `Flow.eval_whileLoop_ok` shows that every
successful loop is of this form. `Flow.eval_cond` relates a `cond` to evaluating every branch and
selecting one, where every branch is defined on the operands. `Flow.types` checks that the blocks of
a flow of typed programs compose along every path through its branches and loop iterations, whether
or not a run takes that path: each block receives values its arguments accept, each `cond` selects
by a value that can be an index, and each loop test returns one scalar Boolean.

`Flow.Follows` relates the runs of one flow in two languages that take the same branches and
iterations, and `Flow.Reals` instantiates it for real arithmetic: `Flow.Reals.dual_follows` for
tangents and `Flow.Reals.rounded_follows` for rounding with `|rnd z - z| ≤ err z`. These theorems
are about flows written in the real-arithmetic language `Flow.Reals.lang`. Applying them to an
imported flow needs a proof that relates its blocks to that language, and none exists in the tree.

# Importing Framework Computations
%%%
tag := "ir-import-routes"
%%%

Every importer lives in the Python package {srcDir "python/torchlean"}[`python/torchlean`]. The
PyTorch, JAX, StableHLO and ONNX importers write a capture document whose `"artifact"` is a typed
artifact of format `torchlean.ir`, together with the arguments and reference outputs as complete
binary words and the element type and shape the framework recorded for each value it typed. The ONNX
importer's document also lists the inputs that hold the graph's initializers as its `"state"`, and
`torchlean.state` writes a state document of named parameter tensors. The operator importers read
the format name, the record version, the operator codes and the pointwise forms from the op table
that Lean computes (`IR.opTable`, written by `verify ir --op-table`), so the Python side has no
second copy of the operator vocabulary. The routes:

:::table +header
*
  * Source
  * Entry point
  * Capture
*
  * PyTorch module or function
  * `torchlean.verify`, `@torchlean.compile`, `python -m torchlean.export`
  * the `torch.export` graph when every node lowers, otherwise the FX symbolic trace
    {Informal.citep fx2022}[]; `require_torch_export` refuses the fallback
*
  * ATen backward operators
  * the same capture
  * each backward call read from PyTorch's `derivatives.yaml` as a call of its forward operator
    followed by `pullback` steps
*
  * PyTorch control flow
  * the same capture
  * `torch.cond`, `while_loop` and `map` as flows; `invoke_subgraph` inlined
*
  * sizes read from data
  * the same capture
  * a size from `nonzero` or `.item()` as the index of a `cond` with one branch per value of its
    range; the conditions that torch.export leaves to the run (`_assert_scalar`) as `assert` steps
*
  * JAX function
  * `torchlean.verify(..., frontend="jax")`, `torchlean.jaxpr`
  * the jaxpr {Informal.citep jax2018}[]; `cond` and `while` as flows where the capture doesn't
    decide them, `scan` as `Flow.scan` or unrolled
*
  * StableHLO module
  * `torchlean.stablehlo`
  * MLIR text or bytecode {Informal.citep mlir2021}[], each operation read as the `jax.lax` calls
    whose semantics match the specification's, traced with `jax.make_jaxpr` and imported as a
    jaxpr
*
  * ONNX model
  * `python -m torchlean.onnx`
  * each operator read as the `jax.lax` calls of its schema, shapes folded at import, traced and
    imported as a jaxpr; the initializers as state
*
  * PyTorch `state_dict`
  * `torchlean.state`
  * named parameter tensors, read by `PyTorch.readState`
:::

On the Lean side, `IR.load` reads a document without control flow, and `IR.loadFlow` reads both
kinds; `JAX.load` additionally requires the frontend marker `jaxpr`, so it refuses a StableHLO
document, which `IR.loadFlow` reads. The loaders register no custom operation or call, so they
refuse artifacts that use one. {ref "external-tools-and-ffi"}[External Tools and FFI] walks through
the format and the loader's rejections on concrete documents, {ref "pytorch-roundtrip"}[PyTorch and
JAX Interoperability] covers the PyTorch and JAX captures and the export of a Lean module, and
{ref "stablehlo"}[the StableHLO page] covers that importer with recorded modules.

The structural guarantee is the same for every route that writes a capture document. `IR.load_ok`
and `IR.loadFlow_ok` state that each loaded program passes `Program.check .reference` and its
payload passes `Program.Payload.check`, and `IR.load_declared` that every value the framework
declared has its recorded element type and shape in the program:

```lean (name := irLoadFlowOk)
#check @IR.loadFlow_ok
```
```leanOutput irLoadFlowOk (whitespace := lax)
@loadFlow_ok : ∀ {document : Lean.Json} {device : Backend.Device}
  {flow : Flow (Program × Program.Payload Program.Machine.reference)}
  {fuel : ℕ},
  loadFlow document device = Except.ok (flow, fuel) →
    (∀ b ∈ flow.blocks, b.1.check Program.Machine.reference = Except.ok () ∧
        b.2.check b.1 = Except.ok ()) ∧
      ∃ declared,
        declaredTypes document = Except.ok declared ∧
          ∀ e ∈ declared, ∃ p,
            (List.map (fun x => x.1) flow.blocks)[e.block]? = some p ∧
              p.Declares e
```

# Operator Mappings
%%%
tag := "ir-operator-mappings"
%%%

An importer maps each framework operation to the record of one registered operator
`TorchLean.Op ins outs`, possibly with explicit casts, broadcasts and constants around it, or
refuses it. `Op.decode_encode` proves that decoding the record of any registered operator gives the
operator back, so the record a capture writes names exactly one operator with its attributes, and
{ref "operator-semantics"}[Operator Semantics] describes what each operator means. The mappings
themselves are tables in the repository:

- {src "docs/IR.md"}[`docs/IR.md`], section "How core ATen and JAX operators enter the IR", maps
  ATen and JAX operators, with the frontend lowering rules for conversions, reductions,
  normalization, complex values, runtime indexing, random draws, branches and loops, contractions,
  float8 arithmetic and accumulation precision.
- {src "python/README.md"}[`python/README.md`], section "StableHLO", lists every operation of the
  StableHLO specification with its IR operator or the reason it is refused.
- {src "docs/PYTORCH.md"}[`docs/PYTORCH.md`] describes the captured PyTorch operators and their
  wire records.

A refusal is an error with a reason, never a silent omission. The JAX importer raises
`jaxpr.Unsupported` with a reason, and refuses effects and mutation; the StableHLO importer
prefixes the operation's name; the PyTorch lowering raises
`NotImplementedError`. `torchlean.verify` then reports every requested check as unsupported, and a
check that didn't run can't be mistaken for a passing one.

Semantic correspondence is stated per operator, not per program. The registered operators follow
IEEE 754; where a framework's kernel differs, the IR keeps the IEEE result and the documentation
lists the difference. For example `relu` returns `+0` at `-0` where eager PyTorch returns `-0`,
and JAX division imports as IEEE division where XLA's CPU code multiplies by the reciprocal of a
broadcast divisor. The StableHLO importer follows the
specification where it and `jax.lax` differ, for instance in clamping the starts of `gather` and
`dynamic_slice`. These are statements about each operator's definition. The claim that an importer
writes the right operator for a framework operation is checked by the tests below, and is not a
theorem.

# Graph Transformations
%%%
tag := "ir-transformations"
%%%

The IR's transformations, and what is proved about each:

- `IR.Graph.withLeftFold` sets the order of every reduction (`reduce`, `mean`, `contract`,
  `matmul`, `scaledMatmul`, `pool` and the cumulative operators) to the left fold.
  `Op.check_withLeftFold` shows that a checked operator stays checked, and
  `IR.Graph.eval_withLeftFold_real` that over `ℝ` every successful evaluation gives the same
  outputs afterwards. At a floating-point scalar the order is part of the meaning, and the theorem
  says nothing there.
- `Graph.tangent` appends forward-mode tangent nodes written with registered operators.
  `TorchLean.NN.IR.TangentEval` proves that the nodes appended at `add`, `sub`, `neg`, `mul`,
  `log`, `sin`, `cos`, `reciprocal` and `mulDivJet`, and at `mulDivTangent` with jets and checked
  arithmetic, evaluate to the op table's JVP rules at every scalar, and that `straightThrough`
  appends no node. No theorem covers the remaining arms or relates a whole tangent graph to a
  derivative.
- `Step.mapOperands` replaces the references a step reads, and `Step.operands_mapOperands` proves
  that the new step reads the images of the old operands, in the same order.
- An imported `reduce_precision` of an IEEE operand is two conversions, and `toReal_reduce_ieee`
  proves that for every IEEE format and every positive number of fraction bits up to the format's,
  where the first conversion is finite, the pair rounds once to the narrower format. A float8
  operand takes four conversions, and `toReal_reduce_float8` proves that a finite result is one
  rounding to the reduced format at each of the six settings of `float8Settings`.
- `IR.lowerForward` is the transformation from Lean models into the IR, with
  `IR.lowerForward_eq_ok`; {ref "graphs-and-ir"}[the Graph IR page] states its scope.

The left-fold theorem has no hypothesis beyond a successful evaluation:

```lean (name := irLeftFold)
#check @IR.Graph.eval_withLeftFold_real
```
```leanOutput irLeftFold (whitespace := lax)
@Graph.eval_withLeftFold_real : ∀ {g : Graph} {payload : Payload ℝ}
  {inputs outputs : List (ErasedValue ℝ)},
  g.eval payload inputs = Except.ok outputs →
    g.withLeftFold.eval payload inputs = Except.ok outputs
```

# Execution
%%%
tag := "ir-execution"
%%%

An imported program runs in Lean under `Machine.reference`, step by step, with each binary step
rounded by FloatLib at its declared format. Two facts tie this interpreter to the interchange
words the frameworks write. `Reference.read_write` states that encoding an element decoded from a
word gives back that word, for every element type the reference reads, so the arguments and
outputs survive the round trip bit for bit. `Binary.cast_value` states that a binary conversion is
FloatLib's `Model.cast` with the step's rounding mode. A graph-shaped program also runs by
`Graph.eval` at any scalar with a `Context`, including `ℝ` for specifications and `Float` for native
binary64 execution.

Outside the interpreter, `PyTorch.emit` writes a PyTorch module from a lowered graph (see
{ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability]), and `@torchlean.compile` checks each
graph that `torch.compile` or JAX hands it and leaves the execution and its automatic
differentiation to the framework. No theorem relates either execution to the program's semantics;
the emitted modules are compared with `Graph.eval` by the tests below. For backend execution, kernel
planning chooses an admissible kernel capsule for each operator node. A capsule describes a contract
and holds no executable closure, and `IR.Graph.plan_sound` states what each planned kernel is (see
{ref "graphs-and-ir"}[the Graph IR page]).

# Differential Testing
%%%
tag := "ir-differential-testing"
%%%

The checker `TorchLean.Capture.check` runs a capture document's requests. `types` loads the
document and checks the composition of its flow, `execute` runs it under the reference runtime on
the recorded arguments, and `compare` also compares every output with the framework's recorded
output word by word. Two NaNs compare equal whatever their sign and payload unless `bitwise` is
set. For a jaxpr document without control flow whose reference XLA's CPU backend computed, a
failed comparison is rerun as XLA's compiled code computes it, and the documented XLA behaviours
that reproduce every differing entry are listed in `consistent_with`; that list is advice, and the
comparison still fails. The command line form is
`verify ir [--bitwise] <document.json> [types|execute|compare]...`.

The repository's differential tests:

:::table +header
*
  * Test
  * Compares
*
  * `StableHLOImport.test_recorded_modules` in
    {src "scripts/checks/test_python_boundary.py"}[`test_python_boundary.py`]
  * 15 StableHLO modules (6 from JAX 0.12.1, 5 from TensorFlow 2.22.0, 4 from `torch_xla` 2.8.0),
    imported live and run in Lean, against the producer's XLA CPU outputs, bitwise
*
  * `JaxCapture.test_tridiagonal_solve_reverse_mode` in the same file
  * TorchLean's pullback steps of an imported `lax.linalg.tridiagonal_solve` against JAX's
    value and vjp, to a relative `1e-6`
*
  * {src "TorchLeanTest/IR/PrimitiveImport.lean"}[`PrimitiveImport.lean`]
  * 12 recorded documents (7 JAX captures, 5 `torch.export` captures) against the framework's
    words
*
  * {src "TorchLeanTest/IR/TupleImport.lean"}[`TupleImport.lean`]
  * `lax.top_k` and `torch.topk`, `sort`, `cummax` and `frexp`, word for word
*
  * {src "TorchLeanTest/IR/MoEImport.lean"}[`MoEImport.lean`]
  * a Mixtral mixture-of-experts block captured by `torch.export`, within `8 · m / 2^24` of
    PyTorch for the largest output magnitude `m`
*
  * {src "TorchLeanTest/IR/Pointwise.lean"}[`Pointwise.lean`]
  * each pointwise operator against eager PyTorch 2.13 on CPU, with the IEEE deviations listed
*
  * {src "TorchLeanTest/Interop/IRPyTorch.lean"}[`IRPyTorch.lean`]
  * modules written by `PyTorch.emit`, run in PyTorch, against `Graph.eval`
:::

The tests that run a framework, the two Python tests and `IRPyTorch.lean`, are skipped when the
framework is missing or older than the release that
{src "scripts/checks/frontends.py"}[`frontends.py`] names (PyTorch 2.13.0 and JAX 0.12.1), and
fail instead under `TORCHLEAN_REQUIRE_INTEROP=1`. The other rows read recorded documents and need
no framework. Each test covers its recorded inputs. A passing
comparison shows that the importer and the interpreter reproduce the framework on those inputs,
and says nothing about other inputs.

# Formal Reasoning About Imported Computations
%%%
tag := "ir-imported-reasoning"
%%%

Some theorems apply to every imported program without further work: the load theorems above,
`Program.run_eq_foldlM` for induction over steps, `Program.run_graph?_ok` for transferring graph
theorems, `Graph.eval_withLeftFold_real` for reduction order in a recognized graph evaluated over
`ℝ`, and `Reference.read_write`
and `Binary.cast_value` for words and conversions. `Capture.checkErrorBound_sound` and
`Capture.checkPredictionStable_sound` turn an accepted rational error budget between two executed
documents into a statement about their actual outputs on the supplied arguments, the second with a
preserved winning coordinate.

A property of a particular computation needs a proof about its program. The JAX example in
{src "TorchLeanExamples/Interop/JAX.lean"}[`Interop/JAX.lean`] builds the graph that
`jnp.sum(x * x)` imports to and proves `sumSquaresGraph_permutation`: over `ℝ`, permuting the
entries of a vector of any length leaves the graph's output unchanged. The runner
`torchlean jaxpr` compares the graph of an imported document with this graph by `==` at run time,
and no theorem links the document to it. For work starting from Python,
`torchlean.verify(..., export="M.lean")` writes a Lean module that embeds the capture and proves,
by `decide +kernel`, that its artifact decodes and its program (each block's, for a flow) passes
`Program.check .reference`. Further
theorems about the embedded program use the operator rules and the tensor semantics, and are
separate proofs.

A model or a specification written in Lean lowers to the same graphs, so an imported computation
and a Lean definition can be compared within one semantics. For the mixture-of-experts block that
comparison is by evaluation: `MoEImport.lean` checks that the imported graph computes
`TorchLean.MoE.forward` bit for bit in `Float`, with the router and experts read from the
artifact's weights.

# Supported Fragments
%%%
tag := "ir-supported-fragments"
%%%

The IR accepts a computation when every operation has a lowering to a registered operator and the
result passes the loader's checks. Concretely:

- *Shapes* are static. A size read from data becomes a `cond` over the values of its range, so it
  needs a known range, and a capture holds at most `1 << 10` such branches.
- *Control flow* is JAX's `cond`, `scan` and `while` and torch.export's `torch.cond`, `while_loop`,
  `map` and `invoke_subgraph`. A loop runs at most its recorded fuel per entry.
- *Element types* that the reference runtime executes are the binary formats, Booleans and
  integers of any fixed width. The other element types of `DType` are validated, and
  `Program.check .reference` rejects them as scalars. The JAX importer holds a complex value of
  shape `s` as a real tensor of shape `s ++ [2]`.
- *Refused* are effects and mutation in jaxprs, tokens, infeed, outfeed, send and receive in
  StableHLO, custom calls that do more than annotate their operand, custom operations and calls
  in the loaders, and every operation without a lowering rule.

For a computation inside this fragment, Lean proves that the loaded program is well formed and
that its declared types hold, and every theorem about typed programs and graphs applies to it.
The tests show that the import reproduces the framework on recorded inputs. That the import
computes the same function as the framework program on every input is not proved; a claim about
the framework program that relies on it rests on a trust assumption about capture and lowering.

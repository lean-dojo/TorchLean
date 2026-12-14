import VersoManual
import TorchLean.NN.Widget.Docs
import TorchLean.NN.Widget.IR.ExecutionTrace
import TorchLean.NN.Widget.IR.Rewrite
import TorchLean.NN.Widget.IR.ShapeInference
import TorchLean.NN.Widget.PyTorchTranslator
import TorchLean.NN.Widget.Float32
import TorchLeanExamples.Models.RL.GridWorld.Widgets
import TorchLean.NN.Widget.RL.Boundary
import TorchLean.NN.Widget.RL.PPO
import TorchLean.NN.Widget.Autograd
import TorchLean.Verify.CROWN.Widget
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Datatype
import TorchLean.NN.IR.Eval
import TorchLean.NN.IR.Pretty
import FloatLib
import TorchLean.Verify.CROWN.Op.ExecCROWN
import TorchLean.NN.Tape.Apply
import TorchLean.NN.Tape.Backward
import TorchLean.NN.Training
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- Every example in this chapter is elaborated when the page is built, so the namespaces come out
-- here rather than being repeated inside each block. `TorchLean` carries the tensor type and its
-- literal notation, `IR` the graph and its evaluator, FloatLib the binary scalars, `CROWN` the
-- interval boxes and engines, and `Tape` the tape.
open TorchLean
open IR
open CROWN
open Tape

-- A few printed reports are wider than the code column, so their `leanOutput` blocks ask for
-- `whitespace := lax` and are wrapped in the source. The rendered page shows what Lean printed.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)


/-! Guide page: the Infoview widgets for tensors, graphs, floats, verifier state, tapes, training
logs and RL artifacts, and how to use them. -/

#doc (Manual) "Widgets" =>
%%%
tag := "widgets"
%%%

```lean -show
namespace Tutorial.Widgets
```

TorchLean's widgets are Infoview panels, built on ProofWidgets, that display Lean values while a
file is open in the editor: tensor entries, graph structure and inferred shapes, binary32 fields,
IBP and CROWN bounds, autograd tapes and gradients, training logs, and RL policies and transitions.
Each widget is a command such as `#tensor_view x`. With the file open in VS Code and the Lean
extension enabled, placing the cursor on the command shows the panel in the Infoview.

The panels are inspection tools. Rendering an object doesn't validate it, and TorchLean's runtime
and proof modules don't import the widget modules. Evaluating or proving a claim about the
underlying object remains a separate step.

The {srcDir "TorchLean/NN/Widget"}[widget modules] group the views by the objects they display,
and a file imports the modules of the views it uses. `#crown_view` and `#bounds_tightness_view`
come from `TorchLean.Verify.CROWN.Widget`. The built page can't show an Infoview, so most widget
commands below are followed by an `#eval` that prints the data the panel displays.

# Using Widgets

A widget is most useful next to the object it displays and the evaluator or checker whose
semantics a claim uses:

1. Keep the value that matters as a named Lean definition or as an artifact at an explicit path.
2. Run the evaluator or checker whose semantics the eventual claim uses.
3. Put the corresponding widget beside that value and find the first surprising node, field, or
   step.
4. Change the definition or producer, elaborate again, and let the checker close the argument
   instead of relying on the picture.

Read-only views such as `#tensor_view` format a value without changing it. Trace views execute a
specific Lean computation: `#ir_exec_trace_view` steps through `Node.eval`, while
`#tape_trace_view` runs reverse mode and recomputes local VJP contributions from the resulting
cotangents, without recording intermediate gradient-map updates. A theorem about either computation
is still a separate proof.

The available views:

:::table +header
*
  * Object
  * Views
  * What it exposes
*
  * tensor values or representation
  * `#tensor_view`, `#tensor_stats_view`, `#float32_view`
  * entries, shape, summaries, or binary32 fields
*
  * graph structure or execution
  * `#ir_view`, `#shape_infer_view`, `#ir_exec_trace_view`
  * references, ports, and intermediate values
*
  * a rewrite
  * `#graph_rewrite_view`
  * source and result graphs side by side
*
  * verifier precision
  * `#crown_view`, `#bounds_tightness_view`
  * node bounds, affine state, and interval widths
*
  * gradients
  * `#tape_grads_view`, `#tape_trace_view`
  * tape structure, local VJP contributions, and accumulated gradients
*
  * a completed run
  * `#train_log_view` or a file-backed log view
  * metrics, notes, prompts, samples, policies, or transitions
*
  * a PyTorch sketch
  * `#pytorch_translate_file`
  * an editor-assistant translation, not an importer proof
*
  * a declaration
  * `#tl_doc`, `#tl_doc_view`
  * its type and docstring
:::

The view should match the question. If a tensor contains the wrong entries, the tensor's parents in
the graph or tape show where they came from, and changing a plot's scale can't. If the entries are
plausible but a bound is wide, the verifier state is the object to inspect, not ordinary evaluation
at one input. The two computations answer different questions: one produces a value at a chosen
point, the other represents a range of possible values.

# Tensors

The definitions below are the inputs of the tensor views. `grid` encodes its three indices in the
hundreds, tens and units digits, so a permutation of its axes is visible in the entries
themselves. The floating-point vectors address a separate problem: decimal printing can hide
differences in scalar representation.

```lean
-- Encode tensor coordinates in decimal digits and keep
-- scalar precision examples separate.
def decimalTenth : Float :=
  Float.ofBits 0x3fb999999999999a

def third : Float :=
  Float.ofBits 0x3fd5555555555555

def native : Tensor Float [4] :=
  [ Float.ofNat 1
  , Float.ofNat 2
  , decimalTenth
  , third ]

def ieee : Tensor (ExecFloat.Binary 8 23) [4] :=
  [ (1 : (ExecFloat.Binary 8 23))
  , (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
      (Float.ofNat 2)
  , (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
      decimalTenth
  , (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
      third ]

def indices : Tensor Nat [5] := [0, 1, 2, 3, 4]

def grid : Tensor Nat [2, 3, 4] :=
  Tensor.ofCoordFn fun (i, j, k, _) =>
    i.val * 100 + j.val * 10 + k.val

def matrix : Tensor Int [2, 4] :=
  Tensor.ofCoordFn fun (i, j, _) =>
    Int.ofNat (i.val * 10 + j.val)
```

`Tensor.ofCoordFn` passes the coordinate to its callback, one index of type `Fin n` per axis of
length `n`. For shape `[2, 3, 4]` the pattern names the three indices that `grid` encodes, and
`matrix` names the two of its rank-two shape.

In an editor, each `#tensor_view` line renders its value beside the cursor:

```lean
-- Compare nesting, entries, and summaries without changing
-- the underlying tensors.
#tensor_view indices
#tensor_view grid
#tensor_view native
#tensor_view ieee
#tensor_view matrix

-- Numeric summaries for the small tensors above:
#tensor_stats_view native
```

The page build elaborates these commands. The printed entries of `grid` are the data its panel
shows:

```lean (name := wgGrid)
-- Print the same coordinate-coded tensor used by the
-- interactive view.
#eval IO.println s!"{grid}"
```

```leanOutput wgGrid (whitespace := lax)
[[[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]],
 [[100, 101, 102, 103], [110, 111, 112, 113],
  [120, 121, 122, 123]]]
```

Entry `112` sits at $`(1,1,2)`. A transposition can preserve both the number of entries and their
minimum and maximum, so a summary can look unchanged while a model reads the wrong axis as channels
or time. In `grid` the hundreds digit identifies the first coordinate, the tens digit the second
and the units digit the third, and moving an axis moves that digit's variation to a different
nesting level across the whole grid.

`native` and `ieee` use different scalar types, and comparing their decimal renderings doesn't
reveal every difference introduced by binary32 conversion:

```lean (name := wgPrecision)
-- Put the binary32 bits beside rounded decimal text to
-- expose hidden differences.
def compareLine (x : Float) : String :=
  let r : FloatLib.Floats.Binary32 :=
    ExecFloat.Binary.ofFloat32 x.toFloat32
  let bits := String.ofList
    (Nat.toDigits 16 (ExecFloat.Binary.toBits32 r).toNat)
  let decimal := (ExecFloat.Binary.toFloat32 r).toFloat
  s!"binary64 {x}  binary32 {decimal}  bits 0x{bits}"

#eval do
  IO.println (compareLine (Float.ofNat 1))
  IO.println (compareLine decimalTenth)
  IO.println (compareLine third)
```

```leanOutput wgPrecision (whitespace := lax)
binary64 1.000000  binary32 1.000000  bits 0x3f800000
binary64 0.100000  binary32 0.100000  bits 0x3dcccccd
binary64 0.333333  binary32 0.333333  bits 0x3eaaaaab
```

Each row uses the same decimal rendering for its binary64 and binary32 values, and the final column
shows the binary32 bits. One is exact in both formats. One tenth isn't a binary fraction, so
neither format holds it exactly, and the two formats hold different approximations of it
{Informal.citep goldberg1991}[]. This comparison converts each binary32 result to the native
decimal display. The configured tensor's own printer can show its exact dyadic value, and
`#float32_view` below exposes the encoding and exceptional-value fields.

# Graphs And The IR

The graph views separate three questions:

1. *Structure*: which nodes, references, and ports are present.
2. *Invariants*: whether every reference names an output at a port its operator's input accepts.
3. *Semantics*: when the graph is evaluated, which node fails first and what the intermediate
   values are.

The trace command calls the graph evaluator directly, so its inputs are values at ports
(`TorchLean.ErasedValue`), each carrying its port and shape. Model code keeps accepting and
returning `Tensor α shape`.

```lean
-- Keep the graph structure separate from the input and
-- constant payload it evaluates.
def graph (op : TorchLean.Op [.value [2], .value [2]]
    [.value [2]]) : IR.Graph :=
  { nodes := #[.input 0 (.value [2]), .const (.value [2]),
      .op ⟨_, _, op⟩ #[⟨0, 0⟩, ⟨1, 0⟩]]
    outputs := #[⟨2, 0⟩] }

-- The `.const` node reads an external payload rather than
-- storing its value in the graph.
def input : List (TorchLean.ErasedValue Float) :=
  [⟨.value [2], ([0.60, -0.20] : Tensor Float [2])⟩]

def payload : Payload Float :=
  { const? := fun id =>
      if id = 1 then
        some ⟨.value [2], ([0.25, 0.25] : Tensor Float [2])⟩
      else
        none }
```

`#[⟨0, 0⟩, ⟨1, 0⟩]` references output `0` of the input and of the constant node (a `Ref` is a node
id and an output position). For the constant, the graph records its port and the operator that
reads it, and the value itself lives in `payload`.

Four views attach to those definitions:

```lean
-- Inspect structure first, then compare shapes, the edited
-- graph, and execution.
#ir_view (graph (op := .add))

-- 1) Invariant check:
-- expected input ports vs the ports read.
#shape_infer_view (graph (op := .add))

-- 2) Before/after view:
-- handy for compiler/optimizer passes.
#graph_rewrite_view (graph (op := .add)),
  (graph (op := .sub))

-- 3) Evaluation trace: step through the IR semantics.
#ir_exec_trace_view (graph (op := .add)), payload, input
```

In the graph view, node `2` depends on the input and the constant. The shape view lists the
length-two ports the addition expects beside the ports its references name. The trace view calls
`Node.eval` node by node and retains the outputs computed before a failure. A `Graph.run` call
evaluates the complete graph through the same node semantics, and the following block prints every
node's output in node order:

```lean (name := wgTrace)
-- Evaluate all nodes so each displayed value can be matched
-- to its parent values.
#eval do
  let g := graph (op := .add)
  match g.run payload input with
  | .ok outs =>
    for (vs, i) in outs.zipIdx do
      match (vs : List (TorchLean.ErasedValue Float)) with
      | [⟨⟨.value, _⟩, v⟩] => IO.println s!"node {i}: {v}"
      | _ => pure ()
  | .error e => IO.println s!"evaluation failed: {e}"
```

```leanOutput wgTrace (whitespace := lax)
node 0: [0.600000, -0.200000]
node 1: [0.250000, 0.250000]
node 2: [0.850000, 0.050000]
```

Node `2` adds `[0.25, 0.25]` to `[0.60, -0.20]`, giving `[0.85, 0.05]` to the precision shown. If
that result were unexpected, the two parent rows would distinguish incorrect inputs from an
incorrect addition. Shape checking addresses the failures that prevent this evaluation from
succeeding.

The rewrite view compares addition with subtraction as a display example, not as a justified graph
rewrite: `graph (op := .sub)` changes the mathematical operation. The side-by-side view locates the
change but can't establish that the two graphs compute the same result. For an optimizer rewrite,
the correctness statement must relate the source and destination semantics under its hypotheses,
and the structural diff shows which nodes and payloads that statement has to cover.

## Shape Inference Errors

An operator graph declares no output shapes: `Node.outs` reads every node's ports off its operator,
so a node can't claim a shape its operator doesn't produce. What remains to check is a reference
whose port the operator's input doesn't accept. The next graph adds a constant of three entries to
an input of two:

```lean
-- Every node is well formed on its own, but the addition
-- at shape `[2]` reads a constant of shape `[3]`.
def crossedGraph : IR.Graph :=
  { nodes := #[.input 0 (.value [2]), .const (.value [3]),
      .op ⟨_, _, TorchLean.Op.add (s := [2])⟩
        #[⟨0, 0⟩, ⟨1, 0⟩]]
    outputs := #[⟨2, 0⟩] }
```

`Graph.check` decides what `#shape_infer_view` shows node by node. It accepts the addition graph
and stops at the first reference whose port its operator's input doesn't accept:

```lean (name := wgInfer)
-- Derived output ports, then the structural check of both
-- graphs.
#eval do
  let g := graph (op := .add)
  let ports := g.nodes.toList.map Node.outsPretty
  IO.println s!"addition graph produces {ports}"
  match g.check with
  | .ok () => IO.println "addition graph accepted"
  | .error e => IO.println s!"addition graph rejected: {e}"
  match crossedGraph.check with
  | .ok () => IO.println "crossedGraph accepted"
  | .error e =>
    IO.println s!"crossedGraph rejected: {e}"
```

```leanOutput wgInfer (whitespace := lax)
addition graph produces [[2], [2], [2]]
addition graph accepted
crossedGraph rejected: IR check: node 2: output 0 of node 1
  has port { kind := TorchLean.Port.Kind.value, shape := [3] },
  which input port { kind := TorchLean.Port.Kind.value, shape := [2] }
  does not accept
```

In `crossedGraph` the addition at shape `[2]` receives a constant of shape `[3]`, so changing the
constant's payload can't repair the graph: the reference or the constant's port has to change. For
every node, the shape viewer shows the ports its operator expects, the ports its references name,
and the ports it produces. `Node.eval_ports` proves that every output of a successful node is at
the port the node declares. Acceptance by `Graph.check` doesn't provide missing parameter payloads
or ensure that every runtime operation succeeds.

A shape error and a missing constant payload need different repairs. The former concerns the
operation's tensor interface and can be detected from graph metadata, while the latter concerns the
values supplied when the graph runs. The example stores the constant outside the graph so that both
layers stay visible. When a trace stops, the last successful node narrows the search. Nodes marked
unexecuted are consequences of that stop, not additional independent failures, so the first error
is the one to inspect.

# Floating-Point Values

A printed NaN hides its sign and payload. The bit viewer shows the sign, exponent and fraction of a
binary32 value, here a NaN and an ordinary number.

```lean
-- Use explicit bit patterns to contrast a finite value with
-- a quiet NaN.
def one32 : (ExecFloat.Binary 8 23) :=
  ExecFloat.Binary.ofBits32 (0x3f800000 : UInt32)

def qnan32 : (ExecFloat.Binary 8 23) :=
  ExecFloat.Binary.ofBits32 (0x7fc00000 : UInt32)

#float32_view one32
#float32_view (1 : (ExecFloat.Binary 8 23))
#float32_view qnan32
#float32_compare_view one32, qnan32

-- Compare a Float64 input to its Float32 rounding:
#float32_round_view decimalTenth
#float32_round_view third
```

The same sign, exponent and fraction fields that the viewer displays:

```lean (name := wgBits)
-- Print the sign, exponent, and fraction fields that drive
-- the bit viewer.
def bitLine (tag : String)
    (x : (ExecFloat.Binary 8 23)) : String :=
  let s := if ExecFloat.Binary.signBit x then 1 else 0
  s!"{tag}: sign={s} exp={Model.expField
    (ExecFloat.Binary.toModel x)}" ++
    s!" frac={Model.fracField
      (ExecFloat.Binary.toModel x)} nan={
        ExecFloat.Binary.isNaN x}"

#eval do
  IO.println (bitLine "one32 " one32)
  IO.println (bitLine "qnan32" qnan32)
```

```leanOutput wgBits (whitespace := lax)
one32 : sign=0 exp=127 frac=0 nan=false
qnan32: sign=0 exp=255 frac=4194304 nan=true
```

`one32` has sign `0`, biased exponent `127` and zero fraction, the encoding of $`1.0`. The quiet
NaN has the all-ones exponent field `255` and a nonzero fraction, so its classification is visible
even though it has no real value to print. A NaN that reaches a gradient contaminates later
arithmetic, and a loss curve can hide it (especially when later branches mask the NaN), while the
bit view exposes it.

The round views show which binary32 pattern is chosen when a binary64 `Float` is converted to
binary32:

```lean (name := wgRound)
-- Recover the exact dyadic value behind the six-decimal
-- display.
#eval do
  let r : FloatLib.Floats.Binary32 :=
    ExecFloat.Binary.ofFloat32 decimalTenth.toFloat32
  IO.println s!"rounded value = {
    (ExecFloat.Binary.toFloat32 r).toFloat}"
  let d := repr
    ((Model.toDyadic? ∘ ExecFloat.Binary.toModel) r)
  IO.println s!"exact value = {d}"
```

```leanOutput wgRound (whitespace := lax)
rounded value = 0.100000
exact value = some { negative := false, significand := 13421773, exponent := -27 }
```

The rounded float is $`13421773 \cdot 2^{-27}`. With the significand and exponent returned by
`toDyadic?`, a proof can state its exact value even though the display rounds it to `0.100000`.
Flocq's treatment of IEEE 754 in Rocq also reasons from exact representations of floating-point
values {Informal.citep flocq2011}[] {Informal.citep boldo2015}[].

The exact dyadic value also gives the conversion error: once the finite value is written as an
integer times a power of two, its distance from the intended rational can be computed without the
displayed decimal digits. This is why the bit and round views are useful beside numerical proofs:
they expose the data on which an exact statement can be based. A NaN or infinity has no such
finite-value interpretation, so classification must come before treating a bit pattern as a real
number.

# Bound Propagation

TorchLean's verification code includes executable bound propagation engines: IBP boxes and CROWN
affine forms. When debugging a verifier, the views show which nodes have bounds and whether shapes
and flattened dimensions match the intended layout.

```lean
-- The input box seeds both engines. The other boxes and the
-- affine bounds are computed from the graph.
def inputBox : FlatBox Float :=
  ⟨2,
    [-1.0, -1.0],
    [1.0, 1.0]⟩

def seeds (id : Nat) : Option (FlatBox Float) :=
  if id = 0 then some inputBox else none

def boxes : Array (Option (FlatBox Float)) :=
  Op.runIBP (graph (op := .add)) payload seeds

def affine :
    Array (Option (FlatAffineBounds Float)) :=
  Op.runCROWN (graph (op := .add)) payload
    { inputId := 0, inputDim := 2 } seeds boxes inputBox

#crown_view (graph (op := .add)), boxes, affine

-- Interval widths (`hi - lo`) are a
-- "where did bounds blow up?" diagnostic.
#bounds_tightness_view (graph (op := .add)), boxes
```

The engines run on the same `graph (op := .add)` as above, so a trace value and a bound refer to
the same node id. `boxes` and `affine` are what the operator-graph engines `Op.runIBP` and
`Op.runCROWN` compute from the input box. These values are diagnostic state, not a checked
certificate. Adding the exact constant $`0.25` shifts $`[-1,1]` to $`[-0.75,1.25]` without changing
the width:

```lean (name := wgWidths)
-- Compare componentwise widths before and after adding the
-- point interval.
def boxLine (tag : String) (b : FlatBox Float) : String :=
  let width := b.box.hi - b.box.lo
  s!"{tag}: [{b.box.lo}, {b.box.hi}] width {width}"

#eval do
  let rows : List (String × Nat) :=
    [("input ", 0), ("const ", 1), ("output", 2)]
  for (tag, i) in rows do
    match boxes[i]? with
    | some (some b) => IO.println (boxLine tag b)
    | _ => IO.println s!"{tag}: no box"
```

```leanOutput wgWidths (whitespace := lax)
input : [[-1.000000, -1.000000], [1.000000, 1.000000]]
  width [2.000000, 2.000000]
const : [[0.250000, 0.250000], [0.250000, 0.250000]]
  width [0.000000, 0.000000]
output: [[-0.750000, -0.750000], [1.250000, 1.250000]]
  width [2.000000, 2.000000]
```

Input and output have width two, and the constant has width zero. These representable endpoints
make the translation exact. Over real arithmetic, adding a point preserves interval width, while
directed floating-point arithmetic may widen endpoints through rounding. In a larger graph, the
first unexpected increase helps distinguish rounding from precision lost by a bound-propagation rule
{Informal.citep crown2018}[].

Both engines use flattened boxes of dimension two even though the graph keeps tensor shapes in its
ports. Matching the node id, port and flattened dimension keeps a plot attached to the right
operation. Missing bounds also carry information: a blank interval entry means no box was computed
for that node, whereas a zero-width box represents an exact point. Here the constant's zero width
explains why translating the input box introduces no uncertainty.

## Interval Dependency

Subtracting a value from itself exposes information that separate interval boxes can't retain:

```lean (name := wgDependency)
-- Reusing one box twice shows the dependency information
-- interval subtraction loses.
#eval do
  IO.println (boxLine "x      " inputBox)
  IO.println (boxLine "x - x  "
    ⟨_, inputBox.box.sub inputBox.box⟩)
  IO.println (boxLine "relu x "
    (FlatBox.relu inputBox))
```

```leanOutput wgDependency (whitespace := lax)
x      : [[-1.000000, -1.000000], [1.000000, 1.000000]]
  width [2.000000, 2.000000]
x - x  : [[-2.000000, -2.000000], [2.000000, 2.000000]]
  width [4.000000, 4.000000]
relu x : [[0.000000, 0.000000], [1.000000, 1.000000]]
  width [1.000000, 1.000000]
```

$`x - x` is zero for every $`x`, but interval subtraction returns a width-four box. That box
contains zero, and it also contains values obtained by choosing different points from the two
input intervals, because `Box.sub` has no record that both occurrences denote the same variable.
This dependency loss can make interval bound propagation {Informal.citep gowal2018}[] too imprecise
for a network's verification property. CROWN can retain correlations through affine forms where
its transfer rules support them {Informal.citep crown2018}[]: an affine expression for $`x - x`
cancels its coefficients before any endpoint is computed.

This distinction matters when reading `#bounds_tightness_view`. Elementwise ReLU clamps interval
endpoints and can't increase a scalar interval's width (the example above shrinks it), but a
separate affine relaxation can lose correlations even when the interval width shrinks. Unexpected
growth at another operation can come from dependency loss, arithmetic rounding or a transfer-rule
error, and that operation is the one to inspect before choosing a tighter relaxation, input
partitioning or a code fix.

# Autograd Tapes

TorchLean's eager autograd engine records a computation into a `Tape` and runs reverse mode to
accumulate gradients. The tape views show the recorded tape and the gradients produced by scalar
backpropagation, the counterpart of `loss.backward()` in PyTorch {Informal.citep pytorch2019}[].

Each step records one registered operator of `TorchLean.Op` (here `Op.mul` and `Op.add` at the
scalar shape) with `Tape.apply`, which runs the operator's rule from `Op.rule?`. A step's parents
are node ids in nested pairs ending in `()`, and the result holds the extended tape and the id of
the operator's value output.

```lean
-- Record ab + b so the shared leaf b must receive two
-- reverse contributions.
def record : Result (Tape (Tape.Value Float)) := do
  let (t0, aId) :=
    Tape.leaf (t := (Tape.empty : Tape (Tape.Value Float)))
      (value := .ofTensor (Tensor.full [] 2.0))
      (name := some "a")
  let (t1, bId) :=
    Tape.leaf (t := t0)
      (value := .ofTensor (Tensor.full [] 3.0))
      (name := some "b")
  let (t2, abId, _) ←
    Tape.apply t1 "mul" (Op.mul (s := [])) (aId, bId, ())
  let (t3, _) ←
    Tape.apply t2 "add" (Op.add (s := [])) (abId, bId, ())
  pure t3

def tape : Tape (Tape.Value Float) :=
  have succeeds : record.toOption.isSome = true := by decide
  record.toOption.get succeeds

#tape_grads_view tape, 3

-- For a step by step account of why a gradient exists
-- (or is missing), use the reverse pass trace:
#tape_trace_view tape, 3
```

The proof in `tape` checks that recording succeeded, so a failed operation can't be replaced by an
earlier tape. The tape records the scalar $`ab+b` at $`a=2` and $`b=3`, so
$`\partial/\partial a = b = 3` and $`\partial/\partial b = a+1 = 3`. Both derivatives are three at
this point by coincidence, which makes the output easy to read and is worth remembering when the
numbers change. The following block runs the same reverse pass as the widget:

```lean (name := wgGrads)
-- Report stored values and accumulated gradients from the
-- reverse pass rooted at node 3.
def tapeLine
    (grads : Std.HashMap Nat (Tape.Value Float))
    (id : Nat) (n : Node (Tape.Value Float)) :
    String :=
  let grad :=
    match grads[id]? with
    | some v => s!"{v.toSomeTensor.tensor}"
    | none => "none"
  let name := n.name.getD s!"n{id}"
  let value := n.value.toSomeTensor.tensor
  s!"{name}: value {value} grad {grad}"

#eval do
  match Tape.backward (t := tape) 3 with
  | .ok grads =>
    for id in [0:tape.nodes.size] do
      match tape.nodes[id]? with
      | some n => IO.println (tapeLine grads id n)
      | none => pure ()
  | .error e => IO.println s!"backward failed: {e}"
```

```leanOutput wgGrads (whitespace := lax)
a: value 2.000000 grad 3.000000
b: value 3.000000 grad 3.000000
mul: value 6.000000 grad 1.000000
add: value 9.000000 grad 1.000000
```

The output is nine and both leaf gradients are three, matching the derivatives above. Node `b`
feeds both the multiplication and the addition, so its gradient accumulates two contributions:
$`a=2` from the multiplication and $`1` from the addition. Dropping the addition's contribution
would give the plausible but incorrect gradient `2.0`. TorchLean's reverse traversal combines these
contributions with `Tape.Value.add` (`SomeTensor.add` of two tensors), while PyTorch mutates a
leaf's `.grad` field {Informal.citep pytorch2019}[].

`Tape.backward` returns a map from node ids to gradients, or an `Except` error if a local VJP fails,
for example because of a shape mismatch. The derivatives of $`ab+b` are a reference for reading the
reverse trace: a missing or incorrect gradient can be traced to the step where a contribution was
omitted or computed incorrectly.

The two internal gradients show the reverse traversal. As the selected scalar output, the final
addition is seeded with one. Its multiplication parent receives one, and that parent sends `b` to
`a` and `a` to `b`. The direct addition edge supplies the extra one to `b`. The final leaf numbers
alone don't show this route through the graph. In reverse node order, the trace panel shows each
local VJP applied to its final accumulated cotangent: it accounts for the contributions from
several consumers, but it doesn't show the accumulator after each individual addition. Nodes with
`requiresGrad=false` keep their VJP disabled in the view as in the engine.

## Unused Leaves And Missing Gradients

A missing gradient entry is a different failure from a wrong number. A leaf that nothing consumes
is never visited by the reverse pass:

```lean (name := wgStray)
-- Add an unused leaf while keeping the reverse pass rooted
-- at the original output.
def strayLeafTape : Tape (Tape.Value Float) :=
  let (t0, _) :=
    Tape.leaf (t := tape)
      (value := .ofTensor (Tensor.full [] 5.0))
      (name := some "c")
  t0

#eval do
  match Tape.backward (t := strayLeafTape) 3 with
  | .ok grads =>
    for id in [0:strayLeafTape.nodes.size] do
      match strayLeafTape.nodes[id]? with
      | some n => IO.println (tapeLine grads id n)
      | none => pure ()
  | .error e => IO.println s!"backward failed: {e}"
```

```leanOutput wgStray (whitespace := lax)
a: value 2.000000 grad 3.000000
b: value 3.000000 grad 3.000000
mul: value 6.000000 grad 1.000000
add: value 9.000000 grad 1.000000
c: value 5.000000 grad none
```

`c` has a stored value but no entry in the returned gradient map, because it has no path to the
chosen output. An unused parameter in a model produces the same symptom. In the gradient view the
entry is absent, and the trace view shows that reverse traversal never reaches `c`. This case
differs from reaching a node and computing a zero contribution, although a display that fills
missing entries with zero would make the two look alike.

# Training Logs

Training logs and confusion matrices are Lean values. `Trainer.TrainLog` records steps, metric
series and notes, and `Trainer.ConfusionMatrix` stores class counts. The widget layer renders them
whether they came from a Lean training loop or an external experiment.

The following literals are display fixtures: their values and notes were written by hand, and no
training run produced them:

```lean (name := wgLog)
-- These independent records exercise the dashboard without
-- claiming a training run.
def log : Trainer.TrainLog :=
  { title := "Classifier training run"
    steps := #[0, 1, 2, 3, 4]
    series := #[
      { name := "loss", color := "#c44"
        values := #[1.20, 0.84, 0.59, 0.41, 0.33] }
    , { name := "val_acc", color := "#0a7"
        values := #[0.30, 0.48, 0.61, 0.73, 0.79] }
    , { name := "lr", color := "#06c"
        values := #[0.05, 0.05, 0.01, 0.01, 0.01] }
    ]
    notes := #[
      "optimizer: SGD"
    , "scheduler: StepLR(step_size=2, gamma=0.2)"
    , "dataset: synthetic 3-class classifier"
    ] }

def labels : Array String := #["cat", "dog", "owl"]

def confusion : Trainer.ConfusionMatrix :=
  { counts := #[
      #[8, 1, 0]
    , #[2, 6, 1]
    , #[0, 1, 7]
    ] }
```

The two viewer commands take those names. They render only in the Infoview, so this page shows the
invocation:

```
-- Render the named metric log and the separately supplied
-- confusion matrix.
#train_log_view log
#confusion_view labels, confusion
```

Ordinary array operations summarize the same records without a widget:

```lean (name := wgLogSummary)
-- Summarize endpoints and diagonal counts to check what the
-- two panels would display.
#eval do
  let log := log
  IO.println s!"steps: {log.steps.size}"
  for s in log.series do
    let a := s.values[0]!
    let b := s.values.back!
    IO.println s!"{s.name}: {a} -> {b}"
  let rows := confusion.counts
  let mut total := 0
  let mut hits := 0
  for i in [0:rows.size] do
    let row := rows[i]!
    total := total + row.foldl (· + ·) 0
    hits := hits + row[i]!
  IO.println s!"correct {hits} of {total}"
```

```leanOutput wgLogSummary (whitespace := lax)
steps: 5
loss: 1.200000 -> 0.330000
val_acc: 0.300000 -> 0.790000
lr: 0.050000 -> 0.010000
correct 21 of 26
```

The confusion matrix contains 21 correct predictions among 26, giving $`21/26 \approx 0.808`,
which differs from the fixture log's final `val_acc` of `0.79` because the two literals were
constructed independently. When both artifacts describe the same evaluation in a real run, this
comparison detects inconsistent metrics or mismatched files.

Loss, accuracy and learning rate occupy separate series even though they share step coordinates. A
decreasing learning-rate curve is a configuration change, while a decreasing loss curve is an
observation about the supplied metric values, and neither explains the other. The confusion matrix
adds a different view of the same classification task: its off-diagonal entries identify which
labels are confused, information that a single accuracy number discards. Its class labels must
agree with the matrix dimensions for that reading to make sense.

Training commands write logs of the same type, for example the CSV and NPY loader training
examples, the CNN and ViT model commands, and the callback and reporting helpers exposed through
`Trainer` reports.

## Text-Model Logs

Text models write ordinary `TrainLog` artifacts, and the shared viewer keeps their multiline notes,
including prompts and generated samples:

```
-- Read the text model log written by its training or
-- generation command.
#train_log_file_view "data/examples/gpt2_trainlog.json"
```

Training or generation runs through the model's command, and the widget only reads and renders the
saved log.

# Reinforcement Learning Views

A reward curve omits the transitions and actions that produced it. The RL views display:

- the checked transition boundary of Gymnasium rollouts
  (`#rl_boundary_rollout_file_view path, contract, maxErrors`),
- GridWorld layouts, policies and paths (`#gridworld_view`, `#gridworld_policy_view` and
  `#gridworld_path_view`, with `#gridworld_policy_file_view` and `#gridworld_path_file_view` for
  the saved artifacts),
- PPO rollouts with their reward, return and advantage curves (`#ppo_rollout_view gamma, lam, r`).

The sources are:

- {src "TorchLeanExamples/Models/RL/GridWorld/Widgets.lean"}[GridWorld widget source]
- {src "TorchLean/NN/Widget/RL/PPO.lean"}[PPO widget source]
- {src "TorchLean/NN/Widget/RL/Boundary.lean"}[RL boundary widget source]

The views show the transitions received by the learner and the policy and path artifacts written
by a command. MDP validity and boundary soundness are separate statements in the proof layer,
described in {ref "reinforcement-learning"}[Reinforcement Learning].

A rollout boundary report counts checked transitions and records failures with their indices, which
locate the offending observation, action or reward in the original artifact. The report doesn't
contain the old policy probabilities or value estimates needed to reconstruct a PPO objective,
which belong to a different record. For an empty rollout there are no rejected transitions and no
accepted ones either, and the widget reports that no checks ran instead of presenting emptiness as
evidence about an episode.

# PyTorch Translator

In the editor, the PyTorch translator widget proposes a constructor sketch:

```
-- Ask the editor assistant for a constructor sketch of this
-- Python source.
#pytorch_translate_file "TorchLeanExamples/Interop/PyTorch/MLP/train_mlp.py"
```

The translator shows how a simple `torch.nn` snippet maps onto TorchLean constructors. It matches
constructor lines and doesn't follow Python control flow, and nothing proves that the sketch runs
like the original. Checked interop claims should cite the {ref "pytorch-roundtrip"}[PyTorch and JAX
Interoperability] page and the artifact bridge, not the translator. In recognized constructor
arguments the widget accepts scalar natural dimensions, and it reports symbolic sizes, tuples,
duplicate keywords and extra options as unsupported. Convolution rows provide metadata and
shape-boundary notes, not an executable CNN.

# Widget Gallery

{src "TorchLeanExamples/DeepDives/WidgetGallery.lean"}[
  TorchLeanExamples/DeepDives/WidgetGallery.lean] collects the commands on small examples. Open it
in VS Code with the Lean extension enabled, put the cursor on each widget command and open the
Infoview. The file is small enough to elaborate interactively.

Four changes to try:

1. Change one entry of a tensor and confirm that `#tensor_view` and `#tensor_stats_view` update
   from the same Lean value.
2. Give the constant node another port shape. `#shape_infer_view` should then mark the addition,
   whose input doesn't accept the changed port. Restore the shape before continuing.
3. Change `op := .add` to `op := .sub` in the rewrite view and inspect the changed operation tag
   instead of comparing raw record syntax.
4. Compare `(1 : ExecFloat.Binary 8 23)` with a quiet NaN. The bit viewer should expose the
   exponent, fraction, and classification that ordinary decimal printing hides.

The file also elaborates from a terminal:

```terminal
# Elaborate the widget examples; interactive panels are
# displayed by the editor.
scripts/lake.sh env lean TorchLeanExamples/DeepDives/WidgetGallery.lean
```

Terminal elaboration checks the commands and definitions, and the VS Code Infoview renders the
interactive panels. If a widget fails to elaborate, first distinguish a malformed Lean object from
a rendering problem: replace the widget command by `#check` on the same object, then reintroduce
the view once its type is correct.

## Other Widget Sources

These focused examples are useful when one artifact is the whole subject:

- {src "TorchLeanExamples/DeepDives/Floats/Float32Semantics.lean"}[Float32 semantics]
  pairs `#float32_view`, `#float32_compare_view`, and `#float32_round_view` with executable binary32
  values.
- {src "TorchLeanExamples/Verification/CROWNOpsWorkflow.lean"}[CROWN workflow]
  and
  {src "TorchLeanExamples/Verification/IBPWorkflow.lean"}[IBP workflow] provide real verifier states
  for `#crown_view` and `#bounds_tightness_view`.
- {src "TorchLeanExamples/DeepDives/WidgetGallery.lean"}[Widget gallery] records a tape for
  `#tape_view`, `#tape_grads_view`, and `#tape_trace_view`.

# File-Backed Views

Some values exist only while a file elaborates, and a graph or tape definition can sit immediately
above its view. Training and application commands instead write artifacts that outlive the Lean
process, and a later Lean file reads them by path:

```
-- Inspect the saved artifacts at the same paths used by
-- their producer commands.
#train_log_file_view "data/examples/cnn_trainlog.json"
#train_log_file_view "data/examples/gpt2_trainlog.json"
#rl_boundary_rollout_file_view "data/rl/gym_cartpole_rollout.json", contract, 12
#pytorch_translate_file "TorchLeanExamples/Interop/PyTorch/MLP/train_mlp.py"
```

`#train_log_file_view` reads metric and text-generation logs, and `#rl_boundary_rollout_file_view`
reads checked transition records. For the corresponding producers, see the
{src "TorchLeanExamples/Data/Loaders/CSV.lean"}[CSV loader example],
{src "TorchLeanExamples/Models/Sequence/GPT2.lean"}[GPT training command], and
{src "TorchLeanExamples/Models/RL/GymnasiumRollout.lean"}[RL rollout view]. GridWorld file views use
the same validated policy and path readers as the runtime artifact API: missing fields and invalid
actions or positions produce error panels.

A file-backed view parses and renders the artifact at the named path. The renderer reports what the
file says but not where it came from, so the producer command belongs beside the view in a comment
or experiment note. A successful visualization doesn't authenticate its producer or strengthen the
artifact's checker claim. When validity matters, run the corresponding checker first and use the
widget to inspect the same accepted file.

A file-backed view can also fail without invalidating the Lean definition that invokes it: the
training-log viewer, for example, turns a missing or malformed file into an error panel. This keeps
the viewer usable during an experiment, but it means successful elaboration alone isn't evidence
that the intended artifact was displayed, so the panel's path and status matter as much as its
curves. If a file is replaced between checking and viewing, the two operations don't necessarily
refer to the same data, and a documented result should retain the accepted artifact.

```lean -show
end Tutorial.Widgets
```

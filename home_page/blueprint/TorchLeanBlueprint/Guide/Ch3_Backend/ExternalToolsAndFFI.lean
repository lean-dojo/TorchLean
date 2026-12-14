import VersoManual
import TorchLean.NN.IR.Loaded
import TorchLean.Verify.JSON
import TorchLean.CUDA.LibTorch.Buffer
import TorchLean.NN.LibTorch.Tape
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.IR.Builder
import TorchLean.Tensor.Op.Pointwise.Real

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Lean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: interfaces to external tools and native code, and what is checked at each one. -/

#doc (Manual) "External Tools and FFI" =>
%%%
tag := "external-tools-and-ffi"
file := "External-Tools-and-FFI"
%%%

TorchLean exchanges data with code outside Lean through two kinds of interface:

- A *subprocess* exchanges files, standard output or JSON with another executable. The bytes it
  hands over become ordinary Lean values after parsing.
- An *FFI call* invokes a linked native symbol and may exchange opaque handles to native
  allocations. Native code can allocate, mutate, alias and free that storage outside Lean's type
  guarantees, so for a GPU tensor the contract covers the allocation's lifetime as well as its
  shape and contents.

For each integration we separate what Lean proves, what it checks when the program runs, what is
established only by tests, and what is trusted. A captured graph shows why the distinction matters.
Lean can parse the document, check its shapes and evaluate it, and none of these steps establishes
that the document describes the intended Python model: changing one activation name, as in
{ref "ffi-shape-vs-semantics"}[the example below], gives a second document that passes the same
checks and computes different outputs.

The JSON examples on this page build each document as a Lean string literal and print the parser's
verdict during elaboration.

# Subprocess Output

The process helper in {src "TorchLean/NN/Subprocess.lean"}[`TorchLean/NN/Subprocess.lean`] is
short:

```
-- Require a successful process and one complete JSON
-- document on stdout.
def runJson
    (ctx : String)
    (cmd : String)
    (args : Array String)
    (cwd : Option String := some ".") :
    IO Json := do
  let stdout ← run ctx cmd args cwd
  match Json.parse stdout with
  | .ok value => pure value
  | .error message =>
      throw <| IO.userError
        s!"{ctx}: JSON parse error: {message}\nstdout:\n{stdout}"
```

`run` starts the process, captures its streams and rejects a nonzero exit code, with a diagnostic
that carries the command, arguments, status and standard error. `runJson` then requires all of
standard output to be one JSON document.

Process failures and data failures are therefore reported separately. If Python exits with an
error, the caller sees that exit status and its standard error, rather than a partial result
interpreted as a certificate. If Python exits successfully but prints a progress banner before the
JSON, the single-document parse fails. A producer using this interface should write diagnostics to
standard error and reserve standard output for the artifact.

A producer might print this bound document:

```
{"format":"torchlean.bound.v1","lower":0.12,"upper":0.31}
```

A successful parse establishes only that the text is valid JSON. A checker must still:

1. require the exact `format` string
2. require finite numeric fields
3. establish $`\mathrm{lower}\leq\mathrm{upper}`
4. connect the interval to a particular graph, payload, input set, and output
5. invoke a sound acceptance theorem

This document has no graph identifier, input coordinates or output index, so even after
`0.12 ≤ 0.31` is checked it is an interval with no established connection to the requested
computation. Binding those fields to a particular query is part of acceptance, not an annotation
added after the numerical inequality succeeds.

## Finite Fields After Numeric Conversion

JSON's grammar has no bound on exponents, so `1e999` is a syntactically valid number, while a
machine `Float` has a finite range. Converting this field succeeds and overflows to infinity:

```lean (name := ffiInf)
-- Check finiteness after converting the syntactically valid
-- JSON number.
#eval show IO Unit from do
  match Json.parse "{\"upper\": 1e999}" with
  | .error e => IO.println s!"json error: {e}"
  | .ok j =>
    match j.getObjValAs? Float "upper" with
    | .error e => IO.println s!"field error: {e}"
    | .ok x =>
      IO.println s!"upper = {x}, finite = {x.isFinite}"
```
```leanOutput ffiInf
upper = inf, finite = false
```

The field no longer satisfies a schema that requires a finite upper bound. Every finite value is
below infinity, so an upper-bound test alone would accept it, although other inequalities and the
interval order can still fail. Verification parsers therefore check finiteness after conversion,
with `Json.finiteFloat` and its array and matrix forms in
{src "TorchLean/NN/Json.lean"}[`TorchLean/NN/Json.lean`], wherever the schema promises finite
values.

Checking the original spelling for a literal infinity would miss `1e999`, so the check inspects the
converted value that later arithmetic consumes. For an array, one overflowing coordinate is enough
to violate a finite-box contract.

## Duplicate JSON Keys

JSON's grammar doesn't forbid repeating a key, and parsers disagree on what such an object means:
Python's `json` module keeps the last occurrence, while Lean's parser refuses the object, at any
depth:

```lean (name := ffiDup)
-- Parse an object that repeats a key and print what the
-- checker would read.
#eval show IO Unit from do
  match Json.parse "{\"upper\": 0.1, \"upper\": 9.9}" with
  | .error e => IO.println s!"json error: {e}"
  | .ok j =>
    IO.println s!"parsed  = {j.compress}"
    match j.getObjValAs? Float "upper" with
    | .error e => IO.println s!"field error: {e}"
    | .ok x => IO.println s!"checker read upper = {x}"
```
```leanOutput ffiDup
json error: offset 22: duplicate object key "upper"
```

A checker that reads its file with `Json.parse` never chooses between `0.1` and `9.9`, while a
Python tool reading the same file uses `9.9` without a warning.

The refusal happens while reading the text. A parsed `Json` object keeps one value per key, so a
checker that receives an object built some other way can't tell that a key was repeated. The
examples on this page also print back the values they used (the region example echoes `lo` and
`hi` in its accepting message), so the checked values can be compared with the file. Echoing the
recognized fields doesn't report unknown fields that the schema ignores.

## Input Regions

Every certificate that describes an input box needs finite, ordered endpoints. `FlatBox.parse`
compares written endpoints exactly as decimals, rounds each endpoint once outward into binary64,
checks these conditions on the rounded endpoints and returns a flat box. The leaf checker of
{ref "verification"}[Neural Network Verification] reads its boxes with `FlatBox.parseEndpoints`
instead, as the exact rationals of the decimals. `FlatBox.parse` accepts endpoint notation or
center-and-radius notation and validates the result in both cases:

```lean (name := ffiRegionDef)
open TorchLean.CROWN.FlatBox in
/-- Parse a box region and report the verdict. -/
def ffiRegion (text : String) : String :=
  match TorchLean.Certificate.DecimalJson.parse text with
  | .error e => s!"json error: {e}"
  | .ok j =>
    match parse "region" j with
    | .error e => s!"rejected: {e}"
    | .ok box =>
      s!"accepted: lo={box.box.lo.toArray}, " ++
        s!"hi={box.box.hi.toArray}"
```

Two well-formed documents, one in each notation:

```lean (name := ffiRegionOk)
-- Normalize both supported region notations to explicit
-- endpoints.
#eval show IO Unit from do
  IO.println (ffiRegion
    "{\"lo\": [0.1, 0.2], \"hi\": [0.3, 0.4]}")
  IO.println (ffiRegion
    "{\"center\": [0.5, 0.8], \"eps\": 0.1}")
```
```leanOutput ffiRegionOk (whitespace := lax)
accepted: lo=#[0.100000, 0.200000], hi=#[0.300000, 0.400000]
accepted: lo=#[0.400000, 0.700000], hi=#[0.600000, 0.900000]
```

The second line is the input box of {ref "examples"}[the IBP lab], written as a center and a
radius, the usual form of a robustness query. The parser normalizes it to endpoints once, so
downstream checkers see a single notation.

The following documents violate finiteness, endpoint order, completeness and the choice of
notation, respectively:

```lean (name := ffiRegionBad)
-- Isolate nonfinite, reversed, incomplete, and conflicting
-- region descriptions.
#eval show IO Unit from do
  IO.println (ffiRegion "{\"lo\": [0.1], \"hi\": [1e999]}")
  IO.println (ffiRegion "{\"lo\": [0.5], \"hi\": [0.2]}")
  IO.println (ffiRegion "{\"lo\": [0.1, 0.2]}")
  IO.println (ffiRegion
    "{\"center\": [0.5], \"eps\": 0.1, \"lo\": [0.0],
      \"hi\": [1.0]}")
```
```leanOutput ffiRegionBad (whitespace := lax)
rejected: region.hi[0]: expected finite float
rejected: region: coordinate 0 has its lower endpoint
  above its upper endpoint
rejected: region: field `lo` requires a matching `hi` field
rejected: region: endpoint fields (`lo`, `hi`) cannot be
  combined with `center` or `eps`
```

In the last document the center and radius describe `[0.4, 0.6]` and the endpoint fields describe
`[0.0, 1.0]`. Rejecting the mixed notation avoids choosing between two different regions. In the
center form, the radius `0.1` is subtracted from and added to each coordinate independently,
giving a box around `[0.5, 0.8]`. When a declared dimension is supplied, the parser also checks the
arrays against it.

The normalization is exact on the decimals: the center form computes `0.5 - 0.1` and `0.5 + 0.1`
as rationals, and each endpoint is then rounded once outward, the lower one down and the upper one
up, so the accepted box contains the box the document states. Each endpoint goes through FloatLib's
directed rounding, for which `TorchLean.DecimalRounding.toEReal_convertDecimalText_down_le`,
`Model.toEReal_ofRat_down_le` and their upward forms prove the outward direction. All four
`ffiRegionBad` diagnostics report structural and finite-value failures before any certificate
theorem is applied.

# Captured Graph Documents

The Python package {srcDir "python/torchlean"}[`python/torchlean`] captures a supported
`nn.Module` with `torch.export` or FX {Informal.citep pytorch2019}[], and its JAX capture reads a
jaxpr. Both write a capture document whose `"artifact"` field holds a typed artifact of format
`torchlean.ir`. The format name, the record version, the operator codes and the pointwise forms
they write come from the op table that Lean computes (`TorchLean.IR.opTable`). Lean reads the
document of either capture without control flow with one loader, `TorchLean.IR.load`, whose
structural theorem is `TorchLean.IR.load_ok`. `TorchLean.IR.load_declared` states that the loaded
program gives every declared value its recorded element type and shape. `load` refuses an artifact
with a `cond` or a loop, which is a flow of programs read by `TorchLean.IR.loadFlow`, and
`TorchLean.IR.loadFlow_ok` states both properties for each of its blocks.

The loader is {src "TorchLean/NN/IR/Loaded.lean"}[`TorchLean.IR.load`], and the artifact reader it
calls is {src "TorchLean/NN/IR/Artifact.lean"}[`TorchLean.IR.Artifact.ofJson`]. The examples below
inspect the theorem and run the loader on well-formed and malformed documents. Numerical agreement
is a separate question: shape validation can't detect a missing affine bias or a changed
normalization epsilon.

## The Exchange Format

The example program has three steps. Step 0 reads the input, of shape `[1, 4]`. Step 1 applies
ReLU to each entry and keeps that shape. Step 2 sums all four entries to a scalar, of shape `[]`. A
step's id is its position in `"nodes"`, and the reference `[j, 0]` reads the first output of step
`j`. Each operator step holds the codec record of a registered operator. The record of the sum
holds the input shape, the code `0` of a sum, the summed dimensions, `keepdim` and the order of
the sum, here the left fold. The `"scalars"` array names the element type of each step, and
`"constants"` holds the words of each constant step and `null` at the other steps:

```lean (name := ffiJson)
-- Record the input, a shape-preserving activation and a
-- scalar reduction as three float64 steps.
def ffiGood : String := "{\"artifact\": {
  \"format\": \"torchlean.ir\",
  \"nodes\": [
    {\"input\": {\"index\": 0,
       \"port\": {\"value\": [1, 4]}}},
    {\"op\": {\"record\": {\"version\": 21,
       \"tag\": \"relu\",
       \"fields\": [{\"shape\": [1, 4]}]},
     \"inputs\": [[0, 0]]}},
    {\"op\": {\"record\": {\"version\": 21,
       \"tag\": \"reduce\",
       \"fields\": [{\"shape\": [1, 4]}, {\"nat\": 0},
         {\"nats\": [0, 1]}, {\"bool\": false},
         {\"order\": \"leftFold\"}]},
     \"inputs\": [[1, 0]]}}
  ],
  \"outputs\": [[2, 0]],
  \"scalars\": [\"float64\", \"float64\", \"float64\"],
  \"constants\": [null, null, null]
}}"
```

Since the document is a Lean string, `ffiParse` can run the loader on it and report the verdict:

```lean (name := ffiParseDef)
/-- Load a capture document and report the verdict. -/
def ffiParse (text : String) : String :=
  match Json.parse text with
  | .error e => s!"json error: {e}"
  | .ok j =>
    match TorchLean.IR.load j with
    | .error e => s!"rejected: {e}"
    | .ok (program, _) =>
      s!"accepted: steps={program.nodes.size}, " ++
        s!"outputs={program.outputs.map (·.node)}"
```

```lean (name := ffiParseGood)
-- Report the designated outputs as well as the accepted
-- step count.
#eval IO.println (ffiParse ffiGood)
```
```leanOutput ffiParseGood
accepted: steps=3, outputs=#[2]
```

The loader accepts the three steps with step `2` as the output. This fixture exercises the loader
without starting Python. In a full capture, the Python producer translates FX, ATen or jaxpr
operations into the records of registered operators. The loader decodes each record with
`TorchLean.Op.decode`, which reads back the record that `TorchLean.Op.encode` writes for every
registered operator, and checks each reference against the port of the operator input that reads
it.

The external capture stays separate from the checks Lean performs on its result:

```
PyTorch module or jaxpr
   ↓ external capture, treated as an untrusted producer
records of registered operators, with the op table's codes
   ↓ one JSON document of format torchlean.ir
Lean loader (TorchLean.IR.load)
   ↓ decoded records, checked references, ports and element types
typed program (TorchLean.IR.Program) and its payload
   ↓ evaluation / verifier / exporter
TorchLean analysis
```

A step can have several outputs, such as the values and the indices of a sort, and the reference
`[j, k]` reads output `k` of step `j`, so a tuple-valued operation is one step. The later Lean
checks apply to the decoded program, so their scope depends on what the loader and its checks
recognize.

The `"inputs"` of a step are the dependencies needed to evaluate it, and the `"outputs"` list
selects which recorded values form the external result, in return order. Both are validated, since
a well-formed list of steps doesn't make an out-of-range output reference usable.

`TorchLean.IR.Artifact.ofJson` checks the format name and decodes each operator record with
`Op.decode` and each element type, but it doesn't check references, ports or words against the
steps; `TorchLean.IR.Artifact.load` does that. `TorchLean.IR.Artifact.ofJson_toJson` proves that
decoding the JSON of any artifact returns it, which is a statement about Lean `Json` values, not
about text.

## The Loader's Structural Guarantee

`TorchLean.IR.load` reads a capture document into a typed program and its payload under the
reference runtime, for a program that runs on a given device (the CPU by default), and
`TorchLean.IR.load_ok` states the structural property of a successful load:

```lean (name := ffiThm)
-- Success of this loader call supplies the structural
-- premise for downstream proofs.
#check @TorchLean.IR.load_ok
```
```leanOutput ffiThm (whitespace := lax)
@TorchLean.IR.load_ok : ∀ {document : Json}
  {device : TorchLean.Backend.Device}
  {p : TorchLean.IR.Program}
  {P : TorchLean.IR.Program.Payload
    TorchLean.IR.Program.Machine.reference},
  TorchLean.IR.load document device = Except.ok (p, P) →
    p.check TorchLean.IR.Program.Machine.reference =
        Except.ok () ∧
      P.check p = Except.ok ()
```

The conclusion is the success of two executable checkers. `TorchLean.IR.Program.check` checks the
element type of each step, that each reference names an output of an earlier step at a port that
the reading input accepts, the attributes of each operator (`TorchLean.Op.check`), and the outputs
and input indices. `TorchLean.IR.Program.Payload.check` checks that the payload holds a constant of
the step's type exactly at each constant step.

If the loader returns a program, both checkers accept it, and downstream proofs can use this
without re-running the checks or assuming that the loader called them. The premise mentions only
the JSON value, the device and a successful load, so the conclusion concerns the program's
structure. It says nothing about whether Python captured the intended module or translated every
operator correctly {Informal.citep necula1997}[].

In {srcDir "TorchLean/NN/IR"}[`TorchLean/NN/IR`] the checker has two kinds of callers. Backends and
exporters use its `Except String Unit` result to obtain a readable error. Proofs state its success
(`p.check .reference = .ok ()`) as a hypothesis or conclusion, so both uses share one definition of
a well-formed program.

## Shape Checking Versus Semantic Equality
%%%
tag := "ffi-shape-vs-semantics"
%%%

Change one string in `ffiGood`, from `relu` to `sigmoid`, and evaluate both programs on the input
`[[1, -2, 3, -4]]`:

```lean (name := ffiMeaning)
-- Change only the activation to expose a semantic
-- difference that the checks cannot detect.
def ffiSigmoid : String :=
  ffiGood.replace "\"relu\"" "\"sigmoid\""

/-- The input `[[1, -2, 3, -4]]`: its element type, shape
and float64 words. -/
def ffiInput : Json :=
  Json.mkObj [("dtype", toJson "float64"),
    ("shape", toJson [1, 4]),
    ("bits", toJson (([1, -2, 3, -4] : List Float).map
      (·.toBits.toNat)))]

/-- Load a capture document, then evaluate it on
`ffiInput`. -/
def ffiDenote (text : String) : String :=
  match Json.parse text >>= TorchLean.IR.load with
  | .error e => s!"rejected: {e}"
  | .ok (program, payload) =>
    let result : Except String _ := do
      let x ← TorchLean.IR.loadValue .reference ffiInput
      let (outputs, _) ←
        program.eval .reference payload #[x]
      outputs.mapM TorchLean.IR.Program.Value.words
    match result with
    | .error e => s!"eval error: {e}"
    | .ok [(_, _, #[w])] =>
      s!"accepted, output = {Float.ofBits w.toUInt64}"
    | .ok _ => "unexpected outputs"

#eval do
  IO.println (ffiDenote ffiGood)
  IO.println (ffiDenote ffiSigmoid)
```
```leanOutput ffiMeaning (whitespace := lax)
accepted, output = 4.000000
accepted, output = 1.820822
```

In the first program, ReLU maps the input to `[[1, 0, 3, 0]]`, whose sum is `4`. In the second,
sigmoid maps the four inputs into `(0,1)` before the sum, giving `1.820822`. Both elementwise
operations keep the shape `[1, 4]`, so `TorchLean.IR.load` accepts both documents and
`TorchLean.IR.load_ok` applies to both. Its hypothesis is an equality for the actual loader call,
which ties its conclusion to the program returned from that document, but it can't choose between
the two documents, since both describe valid functions. Deciding which program represents the
intended Python module requires a statement relating the capture to the module's semantics, and the
structural theorem doesn't supply one.

## Import Rejection

Each of the following changes one field in `ffiGood`, so each rejection can be traced to the check
responsible for it:

```lean (name := ffiReject)
-- Change one schema or program condition at a time to
-- locate each rejection.
#eval show IO Unit from do
  IO.println (ffiParse
    (ffiGood.replace "torchlean.ir" "unrecognized"))
  IO.println (ffiParse
    (ffiGood.replace "\"relu\"" "\"unique\""))
  IO.println (ffiParse
    (ffiGood.replace "{\"value\": [1, 4]}"
                     "{\"value\": [1, 5]}"))
  IO.println (ffiParse
    (ffiGood.replace "\"inputs\": [[0, 0]]"
                     "\"inputs\": [[2, 0]]"))
```
```leanOutput ffiReject (whitespace := lax)
rejected: IR import: format unrecognized, not torchlean.ir
rejected: IR import: the record unique does not decode
rejected: IR check: step 1: output 0 of step 0 has port
  { kind := TorchLean.Port.Kind.value, shape := [1, 5] }, which
  input port { kind := TorchLean.Port.Kind.value, shape := [1, 4] }
  does not accept
rejected: IR check: step 1: no earlier output 0 of step 2
```

The four errors come from four stages of validation:

- The *schema* rejection comes before any step is read. An artifact in an unrecognized format is
  not read at all.
- The *operator* rejection comes from the codec, which decodes no record tagged `unique`. Adding
  `torch.unique` to the Python side without a registered Lean operator therefore fails at
  decoding, and no part of the document is loaded.
- The *port* rejection comes from `TorchLean.IR.Program.check`, which reports both the port that the
  input step writes and the port that the ReLU input accepts. It locates a mismatch without
  determining which side introduced it.
- The *forward reference* rejection keeps cycles out. A step may read only the outputs of strictly
  earlier steps, so a document whose step 1 reads step 2 is rejected.

The runtime prints each message on one line; the third diagnostic is wrapped here.

Successful captures don't test every unsupported translation. Reflect padding could become zero
padding, scaled addition could lose its scale, a dtype cast could disappear, or training-mode
BatchNorm could be read as eval-mode BatchNorm. Each substitution can yield a graph with correct
shapes and different values, and so could replacing an unsupported node with an identity or
dropping attention weights. A producer must either implement the intended semantics or reject the
case, and that behavior needs tests in addition to the Lean shape check.

## Graphs And State Dictionaries

A `state_dict` supplies named tensors but doesn't describe data flow. A graph capture supplies
operations and edges, and it may refer to parameters without carrying the full checkpoint
provenance. Importing a model from both therefore has two obligations:

:::table +header
*
  * Artifact
  * Checks
*
  * graph
  * operator records, references, ports, element types, inputs and outputs
*
  * state dictionary
  * names, dtypes, shapes and words, decoded at the element type, with no finite-value check
:::

The state dictionary side is the round trip of
{ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability]:

```terminal
# Run the MLP on its PyTorch state dictionary.
scripts/lake.sh exe torchlean pytorch_roundtrip --model mlp
```

This reads `mlp.json` under `TorchLeanExamples/Interop/PyTorch/MLP/`, a state dictionary of format
`torchlean.state`, into the model's `TensorPack Float` and prints the output of the ordinary `nn`
model on a fixed input. `--model cnn` and `--model transformer` run the other two fixtures. A graph
and a separate state dictionary have to be inspected together: a graph with a well-shaped
convolution node contains no weights, and a checkpoint of correctly shaped weights says nothing
about the order of the operations. Reconstructing the network requires matching the graph's
parameter references to the tensors in the state dictionary.

## Semantic Guarantees For Imported Graphs

For an imported model, there are three distinct claims:

1. Python produced a document and exited successfully.
2. Lean parsed the document into a well-shaped supported graph.
3. The graph's denotation equals the original PyTorch module on all admissible inputs.

The capture and the loader's checks, with `TorchLean.IR.load_ok`, establish the second claim for
the bytes received. The third needs a translation theorem for the supported producer or a stated
trust assumption about capture and lowering.

Numerical parity tests provide execution evidence for that assumption. The deterministic linear and
normalization probes in the capture experiment can expose transposes, axis errors and missing
biases, though checking mask translation would require an attention probe. Their conclusions
concern the tested cases, with no universal quantification over parameters and inputs.
Coverage-guided fuzzing {Informal.citep tensorfuzz2019}[] and generated well-typed graphs
{Informal.citep nnsmith2023}[] go beyond a fixed set of hand-written examples, and both have found
defects in production frameworks.

A mismatch between graph and payload can survive both kinds of structural check. Two checkpoints
may have the same names and dimensions but different learned values, and pairing the captured
graph with the wrong one runs a well-shaped network whose predictions are unrelated to the intended
training artifact. Numerical probes can expose that mismatch, and a semantic claim must specify
which payload its graph's evaluation uses. `ffiDenote` passes the payload the loader built from
the document, which holds no constant because the input, activation and sum read no stored
parameters.

## ONNX Import

The module `torchlean.onnx` of {srcDir "python/torchlean"}[`python/torchlean`] lowers a
static-shape ONNX fragment. It works like the StableHLO importer: each ONNX
operator becomes the `jax.lax` calls that its schema specifies, following the function body where
the schema gives one (`LayerNormalization`, `Softmax`, `Gelu`), and the Jaxpr importer lowers the
trace, so one table maps every primitive to the registered operators of the IR. Values that depend
on no graph input and no parameter are computed at import: for the given input shapes, the shape
arithmetic that exporters write (`Shape`, `ConstantOfShape`, `Range`, `Expand`, a `Reshape` to a
computed shape, `Gather` and `Slice` of shapes) folds to constants. An operator without a rule, an
operator of another domain, an unimplemented attribute and a shape that depends on the data are
refused by name with the operator's opset, never approximated.

The graph's floating initializers that its nodes read as data become inputs of the program, listed
under `"state"` with their roles (BatchNorm's running statistics are buffers, every other one is
trainable). `TorchLean.IR.Imported.ofDocument` reads the document as a graph whose inputs are the
data inputs followed by that state, and `Imported.layer` makes it an `nn.Layer` whose forward
replays the graph through the `Ops` interpreter it runs under: on an eager CPU or CUDA session every
node is recorded on the tape, so the imported model trains with `Trainer.create` and any of the
session's optimizers. An ONNX export of torchvision's ResNet-18 trained this way on CIFAR-10
batches on CUDA gives the losses of PyTorch training the same network from the same weights to
within `3e-5` over the first ten updates, and by up to `0.059` over 100, a gap we haven't traced
(`docs/ONNX.md` has the measurements).

ONNX protobuf parsing and shape inference therefore stay outside Lean, and Lean checks the smaller
artifact it receives: every record decodes, every input reads a port it accepts, and every word
lies in its type. Nothing proves that the program computes what the ONNX graph computes, and the
comparisons with onnxruntime and the exporting framework cover the inputs they ran on. A checked
artifact holds the model's weights exactly as the file stores them, which doesn't establish that
they are the intended ones.

# Native FFI And Memory Ownership

A parsed graph is ordinary Lean data, but a GPU buffer holds an opaque reference to memory that
native code can allocate, mutate, alias or free, and parsing can't establish that such an
allocation remains live. The buffers belong to the LibTorch bridge, built with `-Kcuda=true` for
NVIDIA GPUs or `-Krocm=true` for a ROCm build of torch on AMD GPUs. A ROCm torch also names its
devices `cuda`, so the `cuda` device and the `torchlean_cuda_*` symbol names below cover both.

{src "TorchLean/CUDA/LibTorch/Buffer.lean"}[`Buffer.lean`] declares the buffer operations, for
example:

```
-- These declarations expose native ownership operations
-- without exposing pointer storage.
@[never_extract, extern "torchlean_cuda_buffer_of_float_array_io"]
opaque ofFloatArrayIO (a : @& FloatArray) (dtype : DType := .float32) : IO Buffer

@[never_extract, extern "torchlean_cuda_buffer_to_float_array_io"]
opaque toFloatArrayIO (b : @& Buffer) : IO FloatArray

@[never_extract, extern "torchlean_cuda_buffer_release_io"]
opaque releaseIO (b : @& Buffer) : IO UInt32
```

The annotations control three aspects of the interface: access to the representation, reference
ownership and the compiler's treatment of calls.

Returning an opaque `Buffer` (including through `IO Buffer`) hides the native pointer from Lean
callers, so they can't manipulate it directly. Whether allocation, copying, finalization and
release are correct still depends on the C implementation, which the opaque type doesn't verify.

`@&` marks a borrowed argument {Informal.citep immutablebeans2019}[]. Lean's compiler uses
reference counting, and a borrowed parameter is one the callee may inspect during the call without
owning it: native code must not consume the borrowed reference, and retaining it beyond the call
requires taking its own reference, with the matching release later. Getting this wrong produces a
use-after-free or a leak that no type in the Lean source mentions. Native translation units also
repeat critical length and geometry checks. For these declarations, the file-to-symbol map in
`TorchLean.CUDA.LibTorch.Trusted` identifies the native implementations.

`never_extract` prevents closed-term extraction and common-subexpression elimination for calls to
the marked declaration. It doesn't turn a pure signature into an effect type or establish unique
ownership, so an explicit release is an `IO` action.

## Shape Metadata And Storage

The shape-erased tape doesn't trust a shape tag by itself. `SomeBuffer` carries a shape and a
native buffer as separate fields, so nothing structural forces them to agree, and a separate
function checks them:

```lean (name := ffiValidate)
-- Check the native allocation length against the
-- shape-erased metadata.
open TorchLean.LibTorch in
#check @SomeBuffer.validate
```
```leanOutput ffiValidate
SomeBuffer.validate : SomeBuffer → TorchLean.Result SomeBuffer
```

The function returns a `Result`, not a `Prop` or a `Bool`, so a mismatch becomes an ordinary Lean
error whose message gives the expected and the native element count. Before a buffer reaches a
shape-indexed kernel, `validate` checks that every axis and the total element count fit the
`UInt32` ABI of the native kernels and that the native buffer has exactly that many elements.
Convolution and pooling wrappers also reject zero strides and oversized dimension arrays, validate
input, kernel and output spatial products independently, and check the returned native output
length. Runtime natural-number gather indices accept the full `UInt32` range and reject larger
values before conversion.

The integer-width checks run before conversion because Lean natural numbers don't overflow at the
ABI's limit, and a conversion that silently wrapped a large dimension could turn an apparently
valid tensor into a much smaller allocation request. Checking each axis as well as the product
also prevents a zero-sized axis from concealing another unrepresentable dimension.

These checks establish agreement between the shape metadata and the storage size, and
`SomeBuffer.validate` returns the accepted buffer for downstream use. A `[2, 3]` tag requires six
native elements, but that count says nothing about their row-major layout or the allocation's
lifetime, and a buffer of the right length can still hold incorrect values. Layout and lifetime
remain part of the native contract, and numerical refinement is a separate obligation.

## Allocation Effects In IO

Native allocation also constrains how the compiler may reuse a result. Compare the pure primitive
with the checked `IO` entry point for the same host upload:

```lean (name := ffiToken)
-- Compare the pure allocation primitive with the checked
-- IO upload.
open TorchLean.LibTorch in
#check @Buffer.ofFloatArray
open TorchLean.LibTorch in
#check @Buffer.ofFloatArrayIO
```
```leanOutput ffiToken
@Buffer.ofFloatArray : FloatArray → optParam DType DType.float32 → Buffer
```
```leanOutput ffiToken
@Buffer.ofFloatArrayIO : FloatArray → optParam DType DType.float32 → IO Buffer
```

In both signatures the dtype argument selects binary32, binary64, binary16 or bfloat16 storage, and
binary16 and bfloat16 values round on the host. Nothing in the first signature expresses allocation
effects or release-sensitive identity, and for an ordinary pure function, common subexpression
elimination can reuse the result of identical calls. `ofFloatArray` is marked `@[never_extract]`,
which in the pinned Lean compiler suppresses both closed-term extraction and common subexpression
elimination for the primitive. Its pure type still doesn't express when the upload happens, how
allocation can fail, or when releasing a buffer is safe.

The effectful entry point declares the native call itself in `IO`. `ofFloatArrayIO a` describes an
action: executing it performs the upload at that point in the surrounding `IO` sequence, and
executing it again with the same host array allocates a separate buffer. The borrowed host array
remains available to the caller.

Failure is part of the call's result. LibTorch owns the device allocator's retry policy, and native
allocation failures return `IO.Error.resourceExhausted`, which the caller can handle through the
usual `IO` exception mechanism. In that case the call has returned no new buffer, and the caller
retains its host array and existing device buffers. The `IO` type makes sequencing and failure
visible, while correct allocation and ownership still depend on the native implementation.

`releaseIO` is an `IO` extern, called only at an ownership boundary where no alias will be used
again. Removing a cache entry is insufficient if a tape still retains the same buffer, so
parameter mirrors and their recorded snapshots use ordinary Lean reference counting. After an
explicit release, the native finalizer stays safe because the implementation nulls the pointer.

Both upload entry points copy the same host values into `dtype`, rounding at `.float32`. The `IO`
entry point also exposes when allocation happens and how allocation failure returns to the caller.
Neither changes the tensor's shape or intended contents, and neither establishes unique ownership
of the returned handle, since Lean references to a `Buffer` remain copyable.

After an explicit release, every alias still refers to the native object whose payload was
retired, and copying a Lean reference doesn't bring the allocation back. The index in `Tensor α s`
constrains rank and dimensions, so it can't detect use of a stale handle. An explicit release must
therefore retire all usable aliases, including those retained by a tape, while reference-counted
snapshots keep the allocation alive until their last owner is gone.

## Workspaces And Backward

Some forward kernels produce an output plus intermediates needed by their VJP. A tape node keeps
them in its `workspace` field until the tape is retired, when the session releases them with the
node's value, so tape closures don't keep workspaces alive across training steps. Every other
buffer is freed with its last reference: Lean frees an external object as soon as its reference
count reaches zero and drops a reference after its last use, so a formula's intermediates are freed
as the formula proceeds. An explicit release is an `IO` action, for buffers that are still
referenced:

```lean (name := ffiWorkspace)
-- Release a buffer's device payload at this point of the
-- IO sequence.
open TorchLean.LibTorch in
#check @Buffer.release
```
```leanOutput ffiWorkspace (whitespace := lax)
Buffer.release : Buffer → IO Unit
```

A `Buffer` value is a reference to one native wrapper, so a release invalidates every alias of the
buffer, and code releases only buffers it owns. The sparse GPU backward (`Tape.backwardSparse`)
keeps a copy of each first contribution and releases the contribution, and releases a cotangent as
soon as no retained node needs it. The caller releases the gradients it keeps with
`releaseSparseGrads` once the optimizer has consumed them.

Allocator counters report logical live and peak payload bytes, payload ownership counts, wrapper
counts, native allocated and reserved bytes, and driver free memory. Logical payload bytes can
count shared tensor storage more than once, and they need not include native temporaries. The
counters help test the cleanup protocol (for example, live bytes shouldn't grow indefinitely when a
fixed workload repeatedly releases its temporaries), but they describe the measured run and don't
prove the absence of native leaks.

They also help distinguish retained payloads from retained Lean wrappers. A wrapper may remain
alive after explicit payload release, and a device allocator may keep freed blocks in a cache, so
driver free memory alone can hide which layer retained memory. Live payload bytes, wrapper counts
and cache behavior need to be read together for the particular repeated workload.

# Host Profiling

TorchLean's profiler, `TorchLean.Profiler`, is part of the library and needs no other package.
It records the steps, phases, operators and backward nodes of a run as spans, and writes a
Perfetto-compatible trace and a JSON summary for each capture. The runner's global `--profile`
flag runs any example under it:

```terminal
# Write DIR/trace-N.json and DIR/summary-N.json for each capture.
scripts/lake.sh exe torchlean --profile=profile/mlp quickstart_mlp --steps 20
```

The summary groups repeated spans into rows, and `profile compare BASE CAND` checks a candidate
summary against a baseline: a row regresses when its increase exceeds both an absolute and a
relative limit.

A host timer doesn't measure asynchronous device work by itself. On a CUDA session the profiler
takes timed events on torch's current stream around steps and phases, so those spans carry a device
interval next to their host time. With `.sync` it waits for the device before closing a span
instead, and that number is completion latency, not per-kernel time. Kernels inside one ATen call,
hardware counters and occupancy need Nsight Systems or Nsight Compute. The
{ref "profiling"}[Profiling] page covers the profiler, its theorems and its measured overhead.

# External Oracles And Certificates

The same split between an untrusted producer and a checker applies to tools that propose numerical
bounds. For an arbitrary-precision or interval library outside Lean, such as Arb or python-flint,
the workflow would be:

```
Lean writes an exact query
        ↓
Arb / python-flint computes an enclosure
        ↓
Lean parses rational midpoint-radius data
        ↓
a checker validates the enclosure or treats it as oracle evidence
```

Keeping the midpoint and radius rational preserves the returned numbers without a binary64
conversion at ingestion, the step that overflowed in the `1e999` example. None of this verifies
the external interval algorithm. What can be concluded depends on the last step: if a proved
checker replays and accepts the result, its theorem supplies the corresponding proposition, and if
the result is only compared in a test, it remains oracle evidence.

The same distinction applies to α,β-CROWN leaf dumps, PINN residual artifacts, ODE enclosures and
geometry certificates. The external search may be a large implementation, while the checker
validates only the returned artifact. The schema determines what information crosses the
boundary, and the acceptance theorem determines what can be concluded from it. For each artifact,
a report should identify the proposition the checker established and the assumptions connecting
its inputs to the requested computation.

# Recording The Evidence

A boundary report can record its evidence field by field:

- *shape:* proved by a typed constructor
- *layout:* guarded by length and row-major checks
- *value:* compared by a regression suite
- *VJP:* delegated to a trusted external provider
- *provenance:* native symbol `torchlean_cuda_buffer_bmm_with_transpose`

A proof of shape safety gives no arithmetic conclusion, and a source-file link identifies an
implementation without validating its behavior. Recording evidence per field keeps each claim
attached to the check, test or assumption that supports it.

## Boundary Failure Tests

The `ffiInf`, `ffiRegionBad`, `ffiParseGood` and `ffiReject` blocks exercise numeric parsing,
region validation, graph acceptance and graph rejection during elaboration. A full capture that
starts Python is a separate subprocess test. To exercise a GPU training call as well, run (with
`-Krocm=true` in place of `-Kcuda=true` on AMD):

```terminal
# Exercise a separately configured GPU runtime call.
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp \
  --device cuda --steps 2 --show-backend
```

Then break one condition at a time:

1. Add an unsupported PyTorch operation and observe import rejection.
2. Change a port shape in the JSON and observe `TorchLean.IR.Program.check` reject it.
3. Request CUDA from a build without LibTorch and observe runtime availability rejection.
4. Pass a wrong-size Q buffer to the LibTorch attention test and observe the Lean composition's
   size guard reject it before matrix multiplication.

The JSON strings in the live blocks cover the first two rejection paths. The last two depend on
the build configuration and the native library: availability is checked when the GPU session is
created, and buffer dimensions are checked at the Lean and native call boundaries.

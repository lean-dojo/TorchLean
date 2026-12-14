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
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import FloatLib.Floats
import TorchLean.Verify.Floats.Rounded
import FloatLib.Floats.Formats.BinaryInterchange
import FloatLib.Floats.Formats.Flocq.Theory.Rounding.Affine
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Tensor.Op.Pointwise.Real
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: TorchLean's architecture, scope and main abstractions. -/

#doc (Manual) "Overview" =>
%%%
tag := "overview"
file := "Overview"
%%%

TorchLean is a framework for tensor programming, machine learning and scientific computing in
Lean 4. We write a model, its mathematical specification, the program that executes it and the
proofs about it against the same definitions, so a theorem about a network is stated about the
parameters and operator definitions the program uses. This page describes how the library is
organized and introduces its main abstractions. We use a small regression model to make the types
concrete; the {ref "running-example"}[running example] develops the same model as a complete
tutorial.

# Architecture

TorchLean's Lean code is in four libraries, each importing only the ones listed before it:

- `TorchLean.Tensor`: shape-indexed tensors, the operator table `TorchLean.Op` with each
  operator's specification, the layer specifications and the packed CPU kernels.
- `TorchLean.CUDA`: the GPU boundary. It holds the LibTorch bindings, built for NVIDIA GPUs with
  CUDA or for AMD GPUs with ROCm; the compiler from supported Lean scalar functions to GPU kernel
  source, compiled at run time with NVRTC on NVIDIA and hipRTC on AMD; and folds that evaluate
  recursive functions over trees level by level.
- `TorchLean.NN`: the runtime and autograd tape, the model and training interface, the IR with
  its importers and exporters, and their proofs.
- `TorchLean.Verify`: interval bound propagation, CROWN, certificate checkers and the
  floating-point error proofs.

The worked examples are in `TorchLeanExamples` and the tests in `TorchLeanTest`. Specifications
over the reals are stated against Mathlib {Informal.citep mathlib2020}[], and the executable
floating-point formats and their refinement proofs come from FloatLib.

A model has several representations in this design: a mathematical function over $`\mathbb{R}`,
an executable program at a chosen scalar type, a graph of registered operators, and a computation
on a native backend. Much of the library is about relating these representations and about stating
precisely which relations are proved, which are tested and which are assumed. Programs captured
from PyTorch and JAX enter at the graph level (see {ref "ir-and-compilers"}[IR and compilers] and
{ref "stablehlo"}[StableHLO]), so a model doesn't have to be rewritten in Lean to be analyzed.

# Models and Initialization

Models are built from layers. The example has two input features, a hidden layer of width eight
and one output:

```
-- The model builder and the trainer.
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train

open TorchLean
```

```lean
-- The hidden width 8 must agree between the two affine
-- layers.
def model :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]
```

The input and output shapes are part of the type `nn.Sequential [2] [1]`, so the output of a
layer of width seven can't be fed to a layer expecting width eight. `nn.Builder` is a seeded
builder: it describes initialization without fixing a seed or allocating parameter tensors.
`nn.build` runs it with an explicit seed:

```lean
def initialized :=
  nn.build 2026 model
```

and `Trainer.create` pairs the builder with an objective, an optimizer and a seed:

```lean
-- No training step happens here.
def trainer :=
  Trainer.create model
    { objective := .mse
      optimizer := optim.adam
        { lr := 0.03 }
      seed := 2026 }
```

The notation follows PyTorch {Informal.citep pytorch2019}[]. Lean checks the input and output
dimensions during elaboration and distinguishes the seeded builder from the initialized model. An
initialized model exposes the order and shapes of its parameter tensors, so the trainer, the
lowering pass and the verifier read that layout from the model, not from runtime metadata.

The seed is part of the trainer's configuration (there is no global mutable generator), so an
untrained prediction is reproducible for a fixed seed and numerical backend:

```lean (name := untrainedPrediction)
-- The prediction of the initialized, untrained model.
#eval trainer.predict ([0.25, -0.75] : Tensor Float [2])
```
```leanOutput untrainedPrediction
[-0.047640]
```

# Core Objects

The types of the builder, the initialized model, its parameter state, the prediction function and
the lowering result:

```lean (name := ovSix)
-- Builder, model, state, execution and lowering.
#check model
#check initialized
#check nn.initialState initialized
example : Tensor Float [2] → IO (Tensor Float [1]) :=
  trainer.predict
#check IR.lowerForward
  (nn.Sequential.forward initialized (α := Float))
  (nn.initialState initialized)
```
```leanOutput ovSix
model : nn.Builder (nn.Sequential [2] [1])
```
```leanOutput ovSix
initialized : nn.Sequential [2] [1]
```
```leanOutput ovSix (whitespace := lax)
nn.initialState initialized Float : TensorPack Float
  initialized.stateShapes
```
```leanOutput ovSix (whitespace := lax)
IR.lowerForward (fun {m} [Monad m] [Ops m Float] => initialized.forward nn.Mode.eval)
  (nn.initialState initialized Float) : Except String (IR.LoweredGraph Float)
```

A builder describes initialization, while a `nn.Sequential [2] [1]` holds concrete parameter
tensors. The two have different types, so code that expects one doesn't accept the other, and
initialization is a separate step of the interface.

The parameter payload has type `TensorPack Float initialized.stateShapes`. The list of shapes is
computed from `initialized`, and a payload with a different ordered list of state shapes has a
different type. Models with the same state shapes can still differ in their operations or
parameter values, so this type doesn't establish checkpoint identity.

`trainer.predict` returns `IO (Tensor Float [1])` because the runtime is effectful. The
specification-level forward function of the same network is a total function with no `IO`, and
the {ref "running-example"}[running example] checks that the two agree on a held-out point.

Lowering returns `Except String (IR.LoweredGraph Float)`. The error case reports an unsupported
forward program or an invalid input. The success case holds the lowered graph, whose semantics
need a correctness argument of their own.

Each of these objects has a usual PyTorch counterpart:

:::table +header
*
  * Stage of the workflow
  * TorchLean object
  * Usual PyTorch counterpart
*
  * source-level architecture
  * `nn.Builder (nn.Sequential [2] [1])`
  * the body of an `nn.Module.__init__`
*
  * initialized parameter tensors
  * `initialized`, with `nn.initialState initialized`
  * the constructed module and its `state_dict()`
*
  * mutable parameters after training
  * the live state owned by an opened `Trainer.Session`
  * the same `Parameter` objects, mutated by `optimizer.step()`
*
  * exported operation graph
  * `IR.Graph` plus an `IR.Payload α`
  * an `fx.GraphModule` or a `torch.export` program
*
  * the program that actually runs
  * the backend profile the runtime selects
  * whatever kernel ATen dispatch picks after `.to(device)`
*
  * the object a verifier analyzes
  * `IR.LoweredGraph α`
  * an ONNX or VNN-LIB file handed to an external checker
:::

PyTorch distinguishes the same objects and converts between them. TorchLean also records the
network's input and output shapes and the ordered shapes of its state in their types. That rules
out some conversion mistakes but leaves value-level questions open, such as whether a checkpoint
contains the intended weights.

# Representations of a Model

## Sequential Models

An `nn.Sequential` stores the layers, the parameter shapes and initializers, the gradient flags
and the forward program. Training runs the same layers with new parameter values at each step.

## Mathematical Specifications

The specification layer defines tensors as shape-indexed objects and gives operations such as
matrix multiplication, softmax, normalization and loss functions their mathematical meaning.
Proofs work with these definitions, not with opaque native buffers. The definitions are stated
against Mathlib's real analysis {Informal.citep mathlib2020}[], so a TorchLean theorem about a
gradient is a statement in Mathlib's analysis. Analytic gradient theorems use `fderiv`. The
algebraic JVP/VJP adjointness theorems are separate and need an analytic bridge to identify a
derivative.

## Eager Runtime

TorchLean's eager runtime owns autograd tape nodes, parameter and optimizer state, and optional
accelerator buffers. Each operation it records is a registered operator of one table,
`TorchLean.Op`, whose rule `Op.rule?` gives the operator's forward value and pullback. On the CPU
tape, `Tape.apply` records an operator through that rule. On the GPU tape (LibTorch, built for
CUDA or ROCm), `LibTorch.Tape.apply` records it through its entry in `LibTorch.OpKernel.ofOp`,
which calls LibTorch kernels that no theorem relates to the rule. A backend profile selects
implementations without changing the source model, and {ref "backend-selection"}[backend
selection] describes the profiles we maintain and what their evidence supports.

## Graph IR

A lowered graph (`IR.Graph`) is a straight-line graph of registered operators. Each node is the
graph input, a constant, or an operator with one reference per input port. Constants, weights and
similar data live in a separate payload, so the structure can be inspected without reading every
parameter.

The node count and the output ids of the lowered model:

```lean (name := ovGraphIds)
-- Keep lowering errors visible while extracting the graph
-- size and the nodes of its outputs.
def ovGraphFacts :
    Except String (Nat × Array Nat) := do
  let lowered ← IR.lowerForward
    (nn.Sequential.forward initialized (α := Float))
    (nn.initialState initialized)
  return (lowered.graph.nodes.size,
    lowered.graph.outputs.map (·.node))

#eval ovGraphFacts
```
```leanOutput ovGraphIds
Except.ok (8, #[7])
```

The graph has eight nodes and one output, node `7`, and as in every lowering its input is node
`0`. Seven is a node id, not a dimension (the output has shape `[1]`), and the node count isn't a
parameter count, since a constant node can hold a whole weight matrix. The eight nodes are the
input, a weight and a bias constant for each layer, one `linear` node per layer and the `relu`
between them. A proof can treat these operations one at a time through the equation of each node.

The graph structure doesn't fix an element type; evaluation does. `IR.Payload α` and graph
evaluation use one `α` for the input, parameters, intermediates and output. The
{ref "tensors-shapes"}[tensor page] explains how that arithmetic is selected and recorded.

Lowering records the forward program's operations as registered operators of `TorchLean.Op` in a
typed graph (`IR.record`), then builds that typed graph's graph of registered operators node for
node (`IR.OpGraph.toLoweredGraph`). On every input, the lowered graph returns the typed graph's
value at the output (`IR.lowerForward_eq_ok`). The recording is a construction, though: no theorem
relates the recorded graph to the forward program it came from. The PyTorch and JAX captures write
typed programs of the same registered operators as JSON, in the `torchlean.ir` artifact format
(`IR.Artifact`), and `IR.loadFlow` checks and loads them (`IR.load` those without control flow).

## Verification Artifacts

Verification lowering converts a supported forward program and a concrete parameter payload to an
`IR.LoweredGraph`. Interval bound propagation (IBP) carries lower and upper bounds through the
operations, while CROWN uses affine bounds to retain more information about how values depend on
the input. Both operate on the graph of registered operators with its payload, and numerical
certificates can replay bit-level ranges and backend policies over it. Other checkers consume
external artifacts such as alpha-beta-CROWN leaves {Informal.citep betacrown2021}[] or PINN
residual certificates.

## Runtime and Graph Evaluation

At radius zero the verifier's input region is the single point $`(0.25,-0.75)`, the input of the
earlier prediction, so runtime evaluation and interval propagation through the lowered graph can
be compared directly. `linfBox` rounds the endpoints outward, so the zero-radius box is that point
widened by one adjacent value on each side:

```lean (name := ovAgree)
-- Feed the same input to the runtime and to a zero-radius
-- graph-bound calculation.
#eval show IO Unit from do
  let lowered ←
    match IR.lowerForward
        (nn.Sequential.forward initialized (α := Float))
        (nn.initialState initialized) with
    | .ok c => pure c
    | .error e => throw <| IO.userError e
  let x0 : Tensor Float [2] := [0.25, -0.75]
  -- Radius zero: the point, rounded outward.
  let xB := CROWN.FlatBox.linfBox
    (α := Float) x0 (Tensor.full [2] 0.0)
  let ibp := CROWN.Op.IntervalTable.ibp
    lowered.graph lowered.payload xB
  let out ← IO.ofExcept <|
    CROWN.BoundRun.outputBox lowered.graph ibp.boxes
  let y ← trainer.predict x0
  IO.println s!"runtime  = {y}"
  IO.println s!"IBP lo   = {out.box.lo}"
  IO.println s!"IBP hi   = {out.box.hi}"
```

```leanOutput ovAgree
runtime  = [-0.047640]
IBP lo   = [-0.047640]
IBP hi   = [-0.047640]
```

The three values agree at the displayed precision, which exercises initialization, payload
transfer, lowering, interval propagation and runtime execution on one input. A disagreement would
point first to the states and inputs, then to the lowered operations and rounding choices. A
zero-radius box removes input variation but leaves the numerical choices in place. Agreement at
one point to six decimal places isn't an enclosure theorem for host `Float` execution, and it
doesn't rule out smaller differences.

The graph is a value, so its eight nodes can be printed. This is the level of detail the verifier
works with:

```lean (name := ovKinds)
-- One line per node: its operator or shape, and the nodes
-- it reads.
#eval show IO Unit from do
  let lowered ←
    match IR.lowerForward
        (nn.Sequential.forward initialized (α := Float))
        (nn.initialState initialized) with
    | .ok c => pure c
    | .error e => throw <| IO.userError e
  let nodes := lowered.graph.nodes
  for i in [0:nodes.size] do
    match nodes[i]? with
    | some (.input _ p) =>
        IO.println s!"{i}: input {repr p.shape}"
    | some (.const p) =>
        IO.println s!"{i}: const {repr p.shape}"
    | some (.op o refs) =>
        let tag := (TorchLean.Op.encode o).tag
        let parents := refs.toList.map (·.node)
        IO.println s!"{i}: {tag} {parents}"
    | none => pure ()
```

```leanOutput ovKinds (whitespace := lax)
0: input [2]
1: const [8, 2]
2: const [8]
3: linear [1, 2, 0]
4: relu [3]
5: const [1, 8]
6: const [1]
7: linear [5, 6, 4]
```

The first affine layer is node `3`. It reads the `[8, 2]` weight, the length-eight bias and the
input, in that order, and its rule is `W x + b` with the weight stored `[out, in]` as in PyTorch's
`nn.Linear`. ReLU then acts on the eight entries, and the second affine layer, node `7`, reads its
`[1, 8]` weight, its bias and the ReLU's output. The same `linear` operator serves a layer at any
leading shape, so a batched layer also lowers to one node. A soundness proof relates each of these
primitives to its equation and composes the results along the graph.

## Interval and Affine Bounds

With a positive radius, three analyses read the same nodes and the same payload: interval
propagation, the CROWN output box and the backward objective pass.

```lean (name := ovCrown)
-- Use one input box and payload for all three analyses of
-- the scalar output.
#eval show IO Unit from do
  let lowered ←
    match IR.lowerForward
        (nn.Sequential.forward initialized (α := Float))
        (nn.initialState initialized) with
    | .ok c => pure c
    | .error e => throw <| IO.userError e
  let x0 : Tensor Float [2] := [0.25, -0.75]
  let eps : Float := 1.0
  let xB := CROWN.FlatBox.linfBox
    (α := Float) x0 (Tensor.full [2] eps)
  let ibp := CROWN.Op.IntervalTable.ibp
    lowered.graph lowered.payload xB
  let ibpBox ← IO.ofExcept
    (CROWN.BoundRun.outputBox lowered.graph ibp.boxes)
  let crown ← IO.ofExcept
    (CROWN.Op.outputBoxCROWN? lowered.graph
      lowered.payload xB)
  let obj : CROWN.FlatTensor Float :=
    ⟨1, Tensor.full [1] 1.0⟩
  IO.println s!"IBP      = {ibpBox.box.lo}, {ibpBox.box.hi}"
  IO.println s!"CROWN    = {crown.box.lo}, {crown.box.hi}"
  match CROWN.Op.backwardObjectiveBox? ibp obj with
  | .ok b =>
    IO.println s!"backward = {b.box.lo}, {b.box.hi}"
  | .error m => IO.println s!"backward: {m}"
```

```leanOutput ovCrown
IBP      = [-1.099108], [0.227352]
CROWN    = [-0.958370], [0.227352]
backward = [-0.958370], [0.227352]
```

The objective `obj` has one coefficient, equal to one, so the backward pass bounds the network
output itself. In a classifier, a vector of coefficients could select a difference between two
logits instead.

The two backward passes give the same bounds here, and their lower bound is tighter than IBP's.
TorchLean's {src "TorchLean/Verify/CROWN/Op/ExecCROWN.lean"}[CROWN pass] sweeps interval
coefficients backward from the output to the input, rounding outward at every scalar. Sums,
reshapes, permutations and products with a constant operand pass their coefficients on, a ReLU
takes CROWN's chord above and its adaptive line below, and a node without such a rule bounds its
coefficient by its IBP box. On this network each ReLU therefore enters the bound through its lines
rather than as its interval, which is why the backward bounds are tighter. For a ReLU whose input
interval crosses zero, the α-CROWN relaxation belongs to the forward pass, which
`Op.outputBoxAlphaCROWN?` runs only at an ordered field whose context is exact (`LawfulContext`),
and `Float` isn't one of them.

Replacing an affine form with its enclosing interval can lose tightness, and the validity of that
interval still depends on the arithmetic and enclosure hypotheses. There's a theorem for the
real-valued ReLU relaxation, and {ref "motivation"}[the motivation page] proves its smallest
instance by hand. Products of two bounded operands (`mul`, `matmul`, `scaledMatmul`) use McCormick
planes, while softmax nodes fall back to IBP enclosures. The bounds displayed here describe
this network and input box, not every graph the pass accepts.

External verifiers can propose sharper bounds, and their artifacts need separate checks:
{ref "certificates"}[verification certificates] distinguishes recomputing an enclosure from
checking an α,β-CROWN leaf artifact's consistency {Informal.citep betacrown2021}[]. Accepting the
latter doesn't by itself prove the proposed numerical bound.

An interval also has to be compared with a property. Suppose the claim is that the output stays
below zero on this input box. The upper endpoint `0.227352` doesn't establish that claim, and it
doesn't refute it either: a bound can include values the network never attains. A counterexample
needs an actual input and its output. A proof needs an enclosure whose upper endpoint meets the
threshold, together with the soundness argument connecting that enclosure to the intended
computation. A loose bound, an execution error and a counterexample call for different follow-ups.

# Shape Checking

A TorchLean tensor has an element type $`\alpha` and a shape $`s`:

$$`\operatorname{Tensor}\;\alpha\;s`.

For example,

```lean
-- The leading extent agrees, but a vector of labels lacks
-- the final prediction axis.
def predictions : Tensor Float [32, 1] :=
  Tensor.full [32, 1] 0.0

def labels : Tensor Float [32] :=
  Tensor.full [32] 0.0
```

These are different types, and Lean reports the mismatch during elaboration:

```lean +error (name := shapeClash)
-- A singleton axis is part of the type, so it is not
-- removed implicitly.
example : Tensor Float [32] := predictions
```
```leanOutput shapeClash
Type mismatch
  predictions
has type
  Tensor Float [32, 1]
but is expected to have type
  Tensor Float [32]
```

Mean squared error accepts two tensors of the same shape:

```lean (name := ovLossOk)
#check Tensor.mseLoss predictions predictions
```
```leanOutput ovLossOk
predictions.mseLoss predictions : Float
```

and rejects the mixed pair, naming the argument:

```lean +error (name := ovLossClash)
-- The loss requires a common shape, so it cannot broadcast
-- these labels silently.
example : Float :=
  Tensor.mseLoss predictions labels
```
```leanOutput ovLossClash
Application type mismatch: The argument
  labels
has type
  Tensor Float [32]
but is expected to have type
  Tensor Float [32, 1]
in the application
  @Tensor.mseLoss Float instStorageFloat ?m.3 [32, 1] predictions labels
```

With all-zero tensors even mispaired entries give zero loss, so the values wouldn't reveal the
mismatch, while the type error does. Under broadcasting, the `[32]` labels would stretch across the
second axis and subtraction would produce the `[32, 32]` matrix of all pairwise residuals. On
nonzero data that loss can decrease while comparing every prediction with every label. TorchLean
requires an explicit reshape of the labels, a squeeze of the predictions or a different loss, and
the choice should follow the intended pairing of samples and targets.

# Limits of Shape Checking

Shape typing checks dimensions and leaves properties of the entries to other checks. A square
matrix and its transpose have the same tensor type. The axis exchange below uses the einops-style
notation of the {ref "tensors-shapes"}[tensor page]:

```lean (name := ovTranspose)
-- A nonsymmetric square matrix exposes a transpose that
-- shape checking cannot detect.
def ovW : Tensor Float [2, 2] :=
  [[0.5, 1.5], [2.5, 3.5]]

open scoped TorchLean.Einops in
/-- The same four numbers, read the other way round. -/
def ovWT : Tensor Float [2, 2] :=
  rearrange ovW "i j -> j i"

def ovIn : Tensor Float [2] := [1.0, 0.0]

#eval Tensor.matmul ovW ovIn
#eval Tensor.matmul ovWT ovIn
```
```leanOutput ovTranspose
[0.500000, 2.500000]
```
```leanOutput ovTranspose
[0.500000, 1.500000]
```

The input `[1, 0]` selects the first column of the matrix: 0.5 and 2.5 before transposition, 0.5
and 1.5 after. The square shape hides the error from the type checker, and the nonsymmetric entries
expose it in the values. The same idea gives a useful importer test: choose entries that
distinguish row and column conventions, then an input that isolates one of them. An all-zero or
symmetric matrix would let the wrong convention pass. A loader that reads this row-major buffer as
column-major introduces exactly this transpose while preserving the type `Tensor Float [2, 2]`.

`Tensor.matmul` of a matrix and a vector sums over the second axis, so entry $`i` of the result is
the dot product of row $`i` with the input:

```lean (name := ovDot)
-- Basis and all-ones inputs make the contraction direction
-- easy to identify.
#eval Tensor.dot ovIn ovIn
#eval Tensor.matmul ovW (Tensor.full [2] 1.0)
```
```leanOutput ovDot
1.000000
```
```leanOutput ovDot
[2.000000, 6.000000]
```

Against the all-ones input the result is the vector of row sums, `[0.5 + 1.5, 2.5 + 3.5]`, and the
transposed matrix gives the column sums instead.

A transposed checkpoint is caught by a statement about values, not shapes: an equation between the
saved and the loaded tensor, or an end-to-end comparison against a reference run. We run the second
kind against real PyTorch state dicts in {ref "pytorch-roundtrip"}[PyTorch and JAX
interoperability], and this transpose is the failure it guards against.

Units, label quality, normalization, finiteness and generalization need their own definitions and
hypotheses, because a tensor shape carries none of them. A tensor type also names its scalar type:
`Tensor α s` is homogeneous, with every element of type `α`. The tensor page develops that point
together with the distinction between specification scalars and executable runtime arithmetic.

# Input Normalization

An input can have the right shape and the wrong units. If the model was trained on normalized
features, passing raw measurements changes the prediction even though the call typechecks.

Suppose the two features were standardized during training with the training set's means and
standard deviations:

```lean (name := ovNormDefs)
-- Normalize each feature with its own mean and standard
-- deviation.
def ovMean : Tensor Float [2] := [10.0, 100.0]
def ovStd : Tensor Float [2] := [2.0, 50.0]

def ovNormalize (x : Tensor Float [2]) :
    Tensor Float [2] :=
  [(x[0] - ovMean[0]) / ovStd[0],
   (x[1] - ovMean[1]) / ovStd[1]]

def ovRaw : Tensor Float [2] := [11.0, 125.0]

#eval ovNormalize ovRaw
```
```leanOutput ovNormDefs
[0.500000, 0.500000]
```

Both raw features lie half a standard deviation above the mean. The model is queried once through
the normalizer and once, wrongly, in raw units:

```lean (name := ovNormBug)
#eval trainer.predict (ovNormalize ovRaw)
#eval trainer.predict ovRaw
```
```leanOutput ovNormBug
[-0.071120]
```
```leanOutput ovNormBug
[-63.560242]
```

The two predictions are about three orders of magnitude apart, yet both calls accept
`Tensor Float [2]` and return `IO (Tensor Float [1])`. A shape can't distinguish raw from
normalized coordinates, so the caller needs a separate contract saying which representation the
model expects.

For verification, the whole input region has to be transformed, not only its center. An
$`\ell^\infty` ball of radius $`\varepsilon` lets each coordinate vary by at most $`\varepsilon`,
and dividing a coordinate by its standard deviation divides its permitted variation too:

```lean (name := ovNormRadius)
-- Divide a raw perturbation radius by each feature scale
-- separately.
#eval (0.1 / ovStd[0], 0.1 / ovStd[1])
```
```leanOutput ovNormRadius
(0.050000, 0.002000)
```

Around the normalized center `[0.5, 0.5]`, these half-widths describe the rectangle
`[0.45, 0.55]` by `[0.498, 0.502]`. The second feature has a much narrower range in normalized
units because its raw scale is larger. Using 0.05 for both would enlarge the region in that feature
(possibly making a bound much looser), and using 0.002 for both would miss most of the intended
first-feature perturbations.

So a ball of radius $`0.1` in raw units becomes a box of half-widths $`0.05` and $`0.002` in
normalized units. It is still a box, because this normalizer is diagonal, but it is no longer a
*ball*: the features are scaled by different amounts, and a certificate for
$`\|x-x_0\|_\infty\leq 0.1` in one coordinate system isn't a certificate for the same inequality in
the other. Conversely, a normalized radius of $`0.1` corresponds to raw half-widths $`0.2` and
$`5`. The claim has to state its coordinate system and per-feature widths.

There are two ways to account for the transformation. Either the normalizer is part of the lowered
forward program, so `eval` includes it and the input box is quantified over raw measurements, or it
isn't, and normalization becomes a hypothesis about the box being verified. The graph and the box
are separate arguments to the checker, so each can be inspected on its own. For that reason
{ref "verification"}[neural network verification] states every property against a named graph and
a named region, and the statistics that define a normalizer come from the
{ref "datasets-loaders"}[data loaders]. {ref "motivation"}[Motivation] works out the same
transformation for MNIST pixel bounds.

# Fused Multiply-Add

Replacing `x * y + z` with a single fused multiply-add can change the answer, because the fused
operation rounds only once. For this kind of question we use FloatLib's executable semantics, which
is available with one more import:

```
-- The executable binary32 operations, including fma.
import FloatLib

open FloatLib.Floats
```

Take $`a = 1 + 2^{-12}`, which is representable in binary32, and $`b = -1`:

```lean (name := ovFmaDefs)
-- Exactly representable inputs whose product needs one more
-- significand bit than binary32 has.
def ovA : ExecFloat.Binary 8 23 :=
  1 + Rat.cast (1 / 4096 : Rat)

def ovB : ExecFloat.Binary 8 23 := -1
```

We compute $`a \cdot a + b` with separate operations and with a fused operation:

```lean (name := ovFma)
-- Compare the two rounding schedules by equality, by their
-- encodings and by their scaled difference.
#eval (ovA * ovA + ovB) ==
  ExecFloat.Binary.fma ovA ovA ovB .nearest
#eval (ExecFloat.Binary.toBits32 (ovA * ovA + ovB),
  ExecFloat.Binary.toBits32
    (ExecFloat.Binary.fma
      ovA ovA ovB .nearest))
#eval
  ((ExecFloat.Binary.toFloat32
      (ExecFloat.Binary.fma
        ovA ovA ovB .nearest)).toFloat
    - (ExecFloat.Binary.toFloat32
      (ovA * ovA + ovB)).toFloat) * 1000000000.0
```
```leanOutput ovFma
false
```
```leanOutput ovFma
(973078528, 973079552)
```
```leanOutput ovFma
59.604645
```

In exact arithmetic the product is $`a \cdot a = 1 + 2^{-11} + 2^{-24}`, which needs twenty-five
significand bits, one more than binary32 has. The separate multiply rounds it to $`1 + 2^{-11}`,
adding $`-1` is then exact, and the answer is $`2^{-11}`. The fused multiply-add keeps the full
product, rounds once at the end and returns $`2^{-11} + 2^{-24}`. The two results differ by
$`2^{-24} \approx 5.96 \times 10^{-8}`, which is $`1024` ULPs at this result's magnitude
($`\operatorname{ulp}(2^{-11})=2^{-34}`). The third `#eval` reports that difference as a multiple
of $`10^{-9}`, because `Float.toString` prints six decimals and both results print as `0.000488`.

Cancellation explains the large ULP count. The product is close to one, but subtracting one leaves
a much smaller result with much finer spacing between representable numbers, so a small rounding
error in the product spans many ULPs of the result.

A regression test with absolute tolerance $`10^{-6}` can't see this difference, and compiler
contraction settings can permit the substitution. The CompCert work on verified compilation of
floating-point computations {Informal.citep boldo2015}[] treats it as a case the semantics has to
model, not as an optimizer bug. A numerical guarantee therefore has to say whether the execution
permits fusion, and larger computations need an error analysis that accounts for their operation
schedule.

FloatLib gives `*`, `+` and `fma` separate specifications, so a theorem has to commit to a rounding
schedule. We develop that semantics in {ref "floats"}[floating-point semantics], compare the design
with the Rocq Flocq library {Informal.citep flocq2011}[], and state which backend contracts assume
that no fusion happened. Goldberg's survey {Informal.citep goldberg1991}[] explains rounding and the
effect of intermediate precision.

# Output Specifications

Suppose the trained model has parameters $`\theta`, its graph is $`g`, and the two input features
vary in a box $`B`. Let $`y^\star` be the desired output and $`\delta` the allowed error. Writing
`eval` for evaluation of the graph with those parameters, a range statement might be

$$`\forall x\in B,\qquad
  |\operatorname{eval}(g,\theta,x)_0-y^\star|\leq\delta`.

Each symbol fixes one part of the claim:

- $`g` identifies the operation graph
- $`\theta` identifies the concrete trained parameters
- $`B` identifies the quantified input convention
- `eval` identifies the scalar and operator semantics
- index $`0`, target $`y^\star`, and tolerance $`\delta` identify the output property.

Here `eval` is a function in the library, and its type lists the same ingredients:

```lean (name := ovEval)
-- All arguments that determine a graph evaluation,
-- including its scalar semantics.
#check @IR.Graph.eval
```
```leanOutput ovEval (whitespace := lax)
@IR.Graph.eval : {α : Type} →
  [inst : Storage α] →
    [Context α] →
      [Op.Capabilities α] →
        IR.Graph →
          IR.Payload α →
            List (ErasedValue α) →
              Except String (List (ErasedValue α))
```

The arguments fix the scalar type, its storage and arithmetic instances, and the optional
capabilities that some operators read (`Op.Capabilities`), then the graph, the payload and the list
of graph inputs. Evaluation returns the graph's output values as a list. The lowered model has one
output, the length-one vector of node `7`, and the formula reads its coordinate `0`.
`IR.Graph.run` returns the outputs of every node.

Each `ErasedValue α` pairs a tensor with its port, because a graph supplied as data records its
ports in its nodes, not in its type. `Except String` reports the first error that stops an
evaluation, such as a missing graph input or constant, a reference that names no output, a value at
a port that the node reading it doesn't accept, or an operator whose attribute or value-domain
check fails. Evaluation gets its operations from the `Storage`, `Context` and `Op.Capabilities`
instances, but a bound on the returned values still requires a soundness argument.

An interval pass computes lower and upper output bounds, and a Boolean check confirms that the
whole interval lies in $`[y^\star-\delta,y^\star+\delta]`. A soundness theorem then says that the
computed interval encloses `eval` for this graph. Interval propagation and its linear-relaxation
refinement come from the robustness-verification literature
{Informal.citep wongkolter2018 crown2018 autolirpa2020}[]. What TorchLean adds is a Lean proof that
the propagation step encloses the semantics it claims to.

For the interval passes above (`CROWN.Op.runIBP`), that theorem is
`TorchLean.CROWN.Op.runIBP_encloses`: every box the pass computes from an input box encloses its
node's value in a successful real run of the graph, not in a native run. Its hypotheses are lawful
endpoint operations (`LawfulNonlinearBoundOps`), an input box that encloses graph input `0`, and a
real payload holding the real values of the rounded constants. A node whose operator has no
interval rule gets no box. `ℝ` and the rounded reals `Rounded format` have lawful instances, but
host `Float` has none, so the `Float` passes above are outside the theorem.

Throughout the guide we use this vocabulary:

:::table +header
*
  * Evidence
  * What it establishes
*
  * a successful run
  * one execution produced a value
*
  * a parser or shape check
  * an artifact satisfies a structural predicate
*
  * a certificate replay
  * an artifact satisfies the checker's acceptance predicate
*
  * a soundness theorem
  * the accepted predicate implies a semantic proposition
*
  * a backend assumption
  * an external implementation is being trusted to meet a stated contract
:::

Nothing in that table is specific to machine learning. It is the proof-carrying-code discipline
{Informal.citep necula1997}[] applied to tensor programs: an untrusted producer emits an artifact,
a small checker accepts or rejects it, and a theorem relates acceptance to the property we care
about.

# Native Kernels and Backend Contracts

Numerical work can still use established native kernels, and PyTorch provides operator coverage,
compilers and pretrained models that a project may already depend on. On the GPU, TorchLean calls
LibTorch's ATen operators, on NVIDIA hardware through CUDA and on AMD hardware through ROCm, while
keeping its own model, parameter layout, tape and backward traversal.
{ref "backend-selection"}[Backend selection] explains how each operation acquires an
implementation and a contract stating the assumptions that connect it to the graph semantics.
Custom scalar computations can instead be compiled to GPU kernels from their Lean definitions, as
described in {ref "gpu-and-cuda"}[GPU execution].

# Imports

Application code imports the modules it uses, since no single import covers a whole library.
Building and training a model takes the two trainer modules:

```
-- The trainer modules also bring in tensors, the model
-- builder and the optimizers.
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
```

A file that also verifies a model adds a module of `TorchLean.Verify`, such as the bound passes
with the lowering:

```
-- Verification is in TorchLean.Verify, which the trainer
-- modules don't import.
import TorchLean.Verify.CROWN.Arithmetic
```

# References

TorchLean's frontend notation follows PyTorch {Informal.citep pytorch2019}[], and the analysis
our specification layer is stated against is Mathlib {Informal.citep mathlib2020}[]. The fused
multiply-add example is the situation modelled by {Informal.citet boldo2015}[], and
{Informal.citet goldberg1991}[] explains the arithmetic behind it. In the floating-point chapters
we compare against the Rocq library of {Informal.citet flocq2011}[]. Bound propagation and its
refinements come from {Informal.citet wongkolter2018}[], {Informal.citet crown2018}[],
{Informal.citet autolirpa2020}[], and {Informal.citet betacrown2021}[]. Our evidence vocabulary is
the proof-carrying-code discipline of {Informal.citet necula1997}[].

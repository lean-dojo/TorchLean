import VersoManual
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.Tensor.Op.Table.Elementwise
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.Tensor.Op.Pointwise.Real

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The live example builds and evaluates a graph of registered operators, so the declarations need
-- the operator IR namespace, the tensor spec layer, and the recorder whose
-- lowering theorem it names.
open TorchLean
open IR

-- A value table is printed below at Lean's own line width rather than this file's, so its
-- `leanOutput` block is wrapped by hand and compared with whitespace collapsed.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: correctness relations between semantic objects, lowering correctness among them. -/

#doc (Manual) "Proof Systems" =>
%%%
tag := "proof-systems-beyond-bounds"
file := "Proof-Systems"
%%%

A verification result about a model rests on more than a bound algorithm. Between the source model
and the computation that is bounded or executed there are several translations: a source layer
becomes graph nodes, a parameter record becomes a payload, graph nodes become executable operations,
and real arithmetic becomes rounded arithmetic. Each translation must preserve meaning, and each
correctness argument has the same form. It names two objects, states the relation that should hold
between them, and proves it. IBP and CROWN relate boxes or affine forms to graph values, autograd
relates a reverse rule to the derivative of the forward map, runtime approximation relates rounded
execution to real arithmetic, and lowering correctness relates a graph to the program it came from.
These are different proof systems with a common shape, and their results compose without any one
theorem covering the whole stack.

The relations matter because a translation error can be silent. If lowering dropped the bias of a
linear layer, the resulting graph would still be well shaped, would run without an exception, and
could receive a valid interval certificate. The certificate would then describe a different
function, and a margin proved for its outputs would say nothing about the trained classifier. Equal
tensor dimensions show that two results can be compared, not that the right function produced them.
Such bugs occur in practice. Differential testing of deep learning compilers has found silent wrong
results as well as crashes: NNSmith reported 72 new bugs across TVM, TensorRT, ONNXRuntime and
PyTorch {Informal.citep nnsmith2023}[]. A wrong-answer bug of this kind leaves downstream checks
internally consistent while changing the function they describe.

# Correctness As A Relation

Let `S` be a semantic object, `A` an executable or imported artifact, and `R S A` the proposition
that the artifact represents the semantics correctly. A lowering proof establishes `R` for the
executable graph it produces. A certificate checker parses an untrusted artifact and returns
evidence from which `R` follows. A backend contract records `R` as an assumption when the
implementation is outside the proved fragment.

For a checker

$$`\operatorname{check}:A\to\operatorname{Except}(\mathrm{Error},W),`

the soundness theorem connects successful checking to the intended relation:

$$`\operatorname{check}(a)=\operatorname{ok}(w)
\quad\Longrightarrow\quad
R(S,\operatorname{decode}(a),w).`

The direction is the point. Whether the producer is Python, CUDA, α,β-CROWN or a remote solver, none
of those programs has to be trusted because the checker accepts their output. Trust moves to the
Lean definition of `R`, the checker and its soundness theorem. Without such a theorem the artifact
is evidence or an explicit boundary, not a certificate.

`R` is where the intended meaning enters. For lowering it may be equality of evaluated value
tables, for intervals containment of every semantic value in its box, and for numerical
approximation an inequality bounding the distance between two results. These conclusions allow
different substitutions. Equality lets us replace one value by another without loss. An error bound
consumes part of a margin. Containment can prove an inequality even when the exact value is unknown.
The relation has to be chosen before the proof or checker.

Proof-carrying code {Informal.citep necula1997}[] introduced this arrangement for machine code: an
untrusted producer ships a proof with the artifact, and the host runs a small trusted checker
instead of trusting the compiler. For a tensor program the semantic object includes shapes, axis
conventions and a scalar interpretation, and the relation must preserve those choices through each
translation.

# Lowering Correctness

The verifier bounds a graph of registered operators (`IR.Graph`), so the translation it depends on
is the lowering of a TorchLean program into that graph. `IR.lowerForward` takes two steps. It runs
the program with a recording interpreter, which builds a typed graph of registered operators
(`IR.OpGraph`), and it builds that typed graph's operator graph. The second step has a theorem,
{src "TorchLean/NN/IR/OpGraph.lean"}[`IR.OpGraph.eval_toLoweredGraph`]:

> Build the operator graph of a typed graph, with its constants, and run it on any input.
> The run succeeds, and its results are the typed graph's values at the chosen outputs.

The theorem has no premise, and `IR.lowerForward_eq_ok` applies it to the recorded graph. No theorem
covers the first step: nothing proves that the recorded graph computes the source program, so a
claim about a source model still needs its own argument for that step.

The theorem is stated for a scalar type `α`. The `Storage α` and `Context α` instances supply the
tensor representation and scalar operations on both sides, and `Op.Capabilities α` supplies the
optional operations, such as `erf` and the integral roundings, that some registered operators read.
Preservation of program structure is thus stated once, without choosing reals or floats. The theorem
doesn't compare different scalar types, though. At `Float` it compares two Lean interpretations in
the same `Float` context, and a real-to-float approximation is a separate relation.

# Example: A Missing Bias

Take the graph

$$`y=\operatorname{ReLU}(Wx+b),\qquad
W=\begin{pmatrix}1&2\\3&4\end{pmatrix},\qquad
b=\begin{pmatrix}0\\-30\end{pmatrix}.`

The bias is large and negative so that it decides whether the second ReLU unit is active. Dropping
it changes which unit is active, not just a digit of the output.

The graph has five nodes, written with the graph builder (`Graph.Builder`):

```lean
-- The affine node reads its weights and bias from the
-- constant nodes one and two.
def psGraph : Except String Graph :=
  let (b, x) := ({} : Graph.Builder).input 0 (.value [2])
  let (b, w) := b.const (.value [2, 2])
  let (b, bias) := b.const (.value [2])
  let (b, h) := b.op
    (TorchLean.Op.linear (lead := []) (inDim := 2)
      (outDim := 2)) [w, bias, x]
  let (b, y) := b.op (TorchLean.Op.relu (s := [2])) h
  b.build y.toArray
```

A node's id is its position. Node `0` is the graph input, nodes `1` and `2` are constants at the
ports of the weight matrix and the bias, node `3` is the operator `linear` on the references to
nodes `1`, `2` and `0`, and node `4` is `relu` on node `3`. A port is an element sort and a shape,
so each operator's type fixes the shapes it reads and produces, and `build` returns the graph only
after `Graph.check` accepts it. Weights live outside the graph: a constant node reads its value from
a *payload* keyed by node id, so the same graph can be used at different scalar types and with
different parameters without rebuilding its structure.

```lean
-- Two payloads share the weight matrix and differ only in
-- the bias.
def psW : Tensor Float [2, 2] := [[1, 2], [3, 4]]

def psPayload (b : Tensor Float [2]) : Payload Float :=
  { const? := fun
      | 1 => some ⟨.value [2, 2], psW⟩
      | 2 => some ⟨.value [2], b⟩
      | _ => none }

def psBias : Tensor Float [2] := [0, -30]
def psNoBias : Tensor Float [2] := [0, 0]
def psX : Tensor Float [2] := [1, 1]
```

`Graph.run` evaluates the nodes in order: node `0` reads the input list, nodes `1` and `2` read `W`
and `b` from the payload, node `3` computes $`Wx+b`, and node `4` applies ReLU. `Graph.eval` runs
the graph and returns its outputs, each a value with its port (`TorchLean.ErasedValue`), and
matching the port recovers a typed tensor:

```lean
-- Evaluate the graph and read its one output as a
-- length-two vector.
def psOut (b : Tensor Float [2]) :
    Except String (Tensor Float [2]) := do
  let g ← psGraph
  match ← g.eval (psPayload b) [⟨.value [2], psX⟩] with
  | [⟨⟨.value, [2]⟩, y⟩] => pure y
  | _ => throw "expected one vector of length two"
```

With the bias and without it:

```lean (name := psRun)
-- First the intended bias, then a payload without it.
#eval psOut psBias
#eval psOut psNoBias
```

```leanOutput psRun
Except.ok [3.000000, 0.000000]
```

```leanOutput psRun
Except.ok [3.000000, 7.000000]
```

By hand, $`Wx=(1+2,\;3+4)^\top=(3,7)^\top`. Adding the bias gives $`(3,-23)^\top`, and ReLU clamps
the second coordinate to zero, so the output is $`(3,0)^\top`. Without the bias the pre-activation
is $`(3,7)^\top` and ReLU leaves it unchanged, so the second unit becomes active with value $`7`.

A faulty lowering would produce the second payload from a source that has the first. Its result
$`(3,7)` has the expected shape and finite entries, so shape and finiteness checks wouldn't detect
the change. The lowering theorem rules it out for every input: the lowered graph computes what the
recorded typed graph computes. Here we changed the payload by hand, so the example shows the effect
of a missing bias, not a bug in the lowering.

## Value Tables

The theorem for typed graphs is proved by relating whole value tables, each typed value to the
output its reference reads (`IR.OpGraph.run_builder`). This graph shows why that is stronger than
equating outputs. We ask for every node instead of the output node `4`:

```lean
-- Retain all node values so that a final ReLU cannot hide
-- an intermediate difference.
def psTable (b : Tensor Float [2]) :
    Except String (Array (List String)) := do
  let g ← psGraph
  let vals ← g.run (psPayload b) [⟨.value [2], psX⟩]
  pure (vals.map fun outs => outs.map fun
    | ⟨⟨.value, _⟩, t⟩ => Tensor.pretty t
    | _ => "not a value")
```

```lean (name := psTables)
-- Input, weights, bias, affine pre-activation, and ReLU
-- output, in node order.
#eval psTable psBias
```

```leanOutput psTables (whitespace := lax)
Except.ok #[["[1.000000, 1.000000]"],
  ["[[1.000000, 2.000000], [3.000000, 4.000000]]"],
  ["[0.000000, -30.000000]"], ["[3.000000, -23.000000]"],
  ["[3.000000, 0.000000]"]]
```

Entry `3` is the pre-activation $`Wx+b=(3,-23)^\top`, and ReLU erases its negative second
coordinate. A pre-activation of $`(3,-100)^\top` would give the same final output at this input, so
comparing outputs would miss the difference, while comparing tables retains it. Entries `1` and `2`
are the constants as the payload supplies them, so the table also records which bias the run used.

A recorded PyTorch run {Informal.citep pytorch2019}[] computes the same two outputs in eager mode,
and the output with the bias again under `torch.compile`:

```
# Compare eager and compiled evaluation with the same
# weights, bias, and input.
import torch
W = torch.tensor([[1., 2.], [3., 4.]])
b = torch.tensor([0., -30.])
x = torch.tensor([1., 1.])
def f(x, b): return torch.relu(x @ W.T + b)
compiled = torch.compile(f)
print("with bias          ", f(x, b).tolist())
print("bias dropped       ", f(x, torch.zeros_like(b)).tolist())
print("torch.compile      ", compiled(x, b).tolist())
print("eager == compiled  ", torch.equal(f(x, b), compiled(x, b)))
```

```
with bias           [3.0, 0.0]
bias dropped        [3.0, 7.0]
torch.compile       [3.0, 0.0]
eager == compiled   True
```

In that run, `torch.compile` and eager execution agree on one input. For a recorded typed graph and
its IR, the lowering theorem makes the corresponding claim for every input.

## Structural Checks

The structural check `Graph.check` accepts this graph: every operator has one reference per input
port, each naming an earlier output at a port that input accepts
(`TorchLean.Port.isCompatibleWithSource`), every operator passes its attribute check
(`TorchLean.Op.check`), and every graph output names an existing output. `build` returns a graph
only after the check accepts it (`Graph.Builder.check_build`), so checking the built graph again
gives the same answer:

```lean (name := psShapes)
-- Check every reference against the ports of the node it
-- names.
#eval psGraph >>= Graph.check
```

```leanOutput psShapes
Except.ok ()
```

`Graph.check_ok_iff` states that the check accepts exactly the well-formed graphs
(`Graph.WellFormed`). The statement about evaluation needs no check: whenever `Graph.run` succeeds,
entry `j` of its table is at the ports of node `j` (`Graph.run_ports`), so each computed value has
the shape its node declares. It assumes that the run succeeded and doesn't prove that it does.

The check refuses malformed graphs of registered operators, such as an operator with too few
references, a node reading its own or a later output, or an output naming a missing node. It
concerns the structure of a graph, not its evaluation.

# The Logarithm Outside Its Domain

A graph with one raw logarithm shows what the operator `log` computes outside the logarithm's
domain:

```lean
-- One raw logarithm after the input.
def psLogGraph : Except String Graph :=
  let (b, x) := ({} : Graph.Builder).input 0 (.value [2])
  let (b, y) := b.op (TorchLean.Op.log (s := [2])) [x]
  b.build y.toArray

def psLog (x : Tensor Float [2]) :
    Except String (Tensor Float [2]) := do
  let g ← psLogGraph
  let out ← g.eval ({} : Payload Float) [⟨.value [2], x⟩]
  match out with
  | [⟨⟨.value, [2]⟩, y⟩] => pure y
  | _ => throw "expected one vector of length two"
```

```lean (name := psLogRuns)
-- A positive input, then a negative and a zero coordinate.
#eval psLog [1, 2]
#eval psLog [-1, 2]
#eval psLog [0, 2]
```

```leanOutput psLogRuns
Except.ok [0.000000, 0.693147]
```

```leanOutput psLogRuns
Except.ok [NaN, 0.693147]
```

```leanOutput psLogRuns
Except.ok [-inf, 0.693147]
```

The operator `log` computes `Tensor.log` (`Op.rule?_log`), the scalar type's logarithm at every
input, so over `Float` it returns the IEEE values: NaN below zero and $`-\infty` at zero. PyTorch
returns the same NaN:

```
# PyTorch returns a tensor containing NaN for the negative
# coordinate.
print(torch.log(torch.tensor([-1., 2.])))
```

```
tensor([nan, 0.6931])
```

Over the reals the same graph evaluates Mathlib's totalized logarithm, with `Real.log 0 = 0` and
`Real.log (-x) = Real.log x`. So neither the real nor the IEEE value is simply the mathematical one,
and `Activation.safeLogSoftplus`, which computes `log(softplus(x) + ε)`, is a different,
domain-protected function. Raw IR evaluation can still fail on other nodes (for example on a payload
that doesn't match the node), and a caller can branch on an error where it can't on a tensor. The
lowering theorem compares `Except` values exactly, and the lowered run of a recorded graph always
succeeds.

# Unsupported Operators

The semantic language can describe more programs than a particular lowering theorem or runtime path
covers. An array of the expected shape doesn't establish correctness for an unsupported operation,
so the lowering path must either justify the operation or reject it. The axis-operator tutorial
checks each graph of registered operators and then evaluates it:

```terminal
# Check and evaluate the axis-operation examples.
./scripts/lake.sh exe torchlean ir_axis_ops
```

For concatenation on the middle axis, it prints the output shape and leading values:

```
[cat_middle_dim] output shape: [2, 8, 4]
```

When the structural check or the evaluation fails, the example reports the error.

# Runtime Evidence

The `sequential` example takes a different path. It evaluates the MLP of
{ref "sequential"}[the sequential models chapter] under the pure interpreter and then trains it on
the eager runtime. It doesn't lower to the IR or instantiate `IR.OpGraph.eval_toLoweredGraph`.

```terminal
# Run the maintained example that evaluates and trains the
# sequential MLP.
./scripts/lake.sh exe torchlean sequential --device cpu
```

For the seeded example, the recorded run prints:

```terminal +output
== Sequential tutorial ==
pure forward (nn.Sequential.functionalCall, Float) = [-0.011884]
model:
Sequential: [2] -> [1], layers=3, params=13, state=13
  [0] Linear(2, 3): [2] -> [3] params=9, state=9 [[3, 2], [3]]
  [1] ReLU: [3] -> [3] params=0, state=0 []
  [2] Linear(3, 1): [3] -> [1] params=4, state=4 [[1, 3], [1]]
dataset size = 1
mean_loss(before training) = 1.023910
mean_loss(after training) = 0.260259
steps=3 arithmetic=native scalar=Float32 loss=1.023910 -> 0.260259
```

The parameter counts identify the architecture. The first linear layer has nine parameters (six
weights and three biases), ReLU has none, and the last linear layer has four (three weights and one
bias), thirteen in total. The two loss values then describe this run with its particular parameters
and data.

The log records a completed execution and a loss decrease on one run. It is runtime evidence for
the sequential model on the eager tape, not an application of the IR theorem.
`TorchLean.MLP.forwardState_sequential` at ReLU covers the pure meaning of the same model.
Connecting the training run to a mathematical model needs results about the same model, parameters
and runtime.

# Composing Relations

A claim about one training step on a Float32 backend isn't proved by a single theorem. It is
assembled from relations:

$$`
\begin{aligned}
\text{source model}
&\equiv \text{IR denotation},\\
\text{graph VJP}
&= (D\,\text{forward})^\ast,\\
\text{rounded execution}
&\approx_\varepsilon \text{real execution},\\
\text{optimizer update}
&= \theta-\eta g.
\end{aligned}`

Each line has its own hypotheses:

:::table +header
*
  * Relation
  * Typical obligation
*
  * source to IR
  * lowering covers every source constructor used
*
  * VJP to derivative
  * local backward laws and analytic domain conditions
*
  * rounded to real
  * finite values and an explicit error budget
*
  * gradient to update
  * optimizer state and update equation match the intended algorithm
:::

A theorem about the whole workflow composes these relations, and a report about a workflow should
say which rows are proved, which were checked for one artifact, and which cross a named backend
boundary.

The optimizer row needs the same precision as the graph rows. The equation
$`\theta_{\mathrm{new}}=\theta-\eta g` describes a plain gradient step. Momentum and Adam carry
additional state, so their update relation must include that state and its recurrence. Even for
plain gradient descent, `g` must be the gradient of the stated loss at the stated parameters. A
correct subtraction can't compensate for a gradient computed with another reduction convention,
parameter order or forward function.

## Transitivity

Suppose source lowering relates a model `M` to an IR graph `G`, runtime lowering relates `G` to an
executable graph `E`, and a numerical theorem bounds `E_float` against the real denotation of `E`.
The end-to-end argument is ordinary transitivity, provided each intermediate term is the same
mathematical object:

$$`\begin{aligned}
\llbracket M\rrbracket_{\mathbb R}
&=\llbracket G\rrbracket_{\mathbb R},\\
\llbracket G\rrbracket_{\mathbb R}
&=\llbracket E\rrbracket_{\mathbb R},\\
\left\|\llbracket E\rrbracket_{\mathrm{float}}(x)
 -\llbracket E\rrbracket_{\mathbb R}(x)\right\|
&\le\varepsilon(x).
\end{aligned}`

Therefore

$$`\left\|\llbracket E\rrbracket_{\mathrm{float}}(x)
-\llbracket M\rrbracket_{\mathbb R}(x)\right\|
\le\varepsilon(x).`

For the substitution to apply, the intermediate denotations must agree on parameters, masks, axes
and scalar interpretation. A theorem about a different payload or mask convention can't supply the
middle equality, even when its input and output tensor shapes match.

The `psGraph` example is the smallest instance of the failure. If source lowering drops `b`, then
$`\llbracket M\rrbracket` and $`\llbracket G\rrbracket` are different functions and the first
equation is false, although every term in the chain has the right type. Only an equation between
denotations detects it.

An approximation claim also has a domain. If its error estimate holds only while intermediates stay
finite or inputs stay in a box, those assumptions must survive the substitutions. For a classifier,
the resulting output-error bounds are charged against the verified score margin. For a regression
model, they may be compared with a requested output tolerance. One lowering equality can support
both uses, but the numerical budget and the final property depend on the application.

# Kinds Of Evidence

A single result may rest on several kinds of evidence. A runtime example shows that a path executes
on one input, and a regression test guards selected inputs. A checker can validate every field of
one finite artifact. A refinement theorem quantifies over all inputs satisfying its hypotheses, and
a backend contract records the remaining assumption about code outside Lean.

These kinds don't substitute for one another. A CUDA parity test doesn't prove a vendor kernel. A
CROWN theorem over real arithmetic doesn't by itself prove a binary32 margin. A correct local VJP
doesn't prove a complete recurrent network until the composition theorem covers the unroll.

Autograd correctness, runtime approximation, optimizer laws, learning theory, scientific
certificates, reinforcement learning and generative models use different relations. In each case
the question to ask of a theorem is which semantic object appears on each side.

# Related Work

Executable semantics, proof-producing tools and differential testing address related parts of
this problem.

For programming languages, the K framework {Informal.citep kframework2010}[] starts from the same
idea: write one executable semantics and derive interpreters, verifiers and provers from it, instead
of maintaining several definitions that are supposed to agree. Matching logic
{Informal.citep matchinglogic2017}[] is the logic underneath that program, unifying the
model-theoretic and proof-theoretic sides so that reachability claims about a program become
derivations in a fixed proof system. In later work, K's provers emit proof objects checked by an
external kernel {Informal.citep kproofgen2021}[], which is the proof-carrying-code arrangement
again: the prover is untrusted and the checker is small.

By analogy, TorchLean's IR denotation plays the role of the K semantics. The IR has one executable
meaning, and the verifier's lowering into it is a compiler pass whose second step (from the recorded
typed graph to its operator graph) `IR.OpGraph.eval_toLoweredGraph` verifies. Deriving tools from a
shared semantics reduces duplicated definitions, but it doesn't remove the need to justify code
generation and runtime execution.

On the testing side, the related work is differential and coverage-guided fuzzing
{Informal.citep nnsmith2023}[] {Informal.citep tensorfuzz2019}[], and on the certificate side the
LiRPA family of bound producers {Informal.citep crown2018}[] {Informal.citep autolirpa2020}[]
{Informal.citep betacrown2021}[]. Neither replaces the lowering theorem. They address other rows of
the composition table.

On the runtime side, the
[PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) notes and the
[JAX automatic differentiation
guide](https://docs.jax.dev/en/latest/automatic-differentiation.html) describe what the frameworks
guarantee about reverse mode, while
[α,β-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN),
[auto LiRPA](https://github.com/Verified-Intelligence/auto%5FLiRPA) and
[VNN-COMP](https://vnn-comp.github.io/) are the sources of the bound-producing artifacts that the
certificate checkers consume.

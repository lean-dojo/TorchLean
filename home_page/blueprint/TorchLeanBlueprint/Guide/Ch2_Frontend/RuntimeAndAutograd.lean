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
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import TorchLean.NN.Backend.Graph
import TorchLean.Verify.LibTorch.TreeSum
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Tensor.Op.Pointwise.Real
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Tape
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the runtime, its tape and the gradients it accumulates. -/

#doc (Manual) "Runtime and Autograd" =>
%%%
tag := "runtime-autograd"
file := "Runtime-and-Autograd"
%%%

Reverse-mode differentiation needs a record of the forward evaluation: which operations ran, which
values each read, and the local rule that maps an output cotangent back to the inputs. TorchLean
keeps this record in two executable forms. The eager tape `Tape V` stores the values of one
execution together with a backward closure per node and is what training records. The typed graph
`TypedGraph α Γ τ` records the operation sequence once, with shapes in its type, and is run on new
values by the transforms of {ref "autograd-walkthrough"}[Differentiation]. Neither is the canonical
IR `IR.Graph`, which represents operators as inspectable data for verification and import.

This page builds a small branched computation on the tape by hand, so that every parent reference,
every saved value and every cotangent contribution is visible. It then runs the same computation
through the transform API, explains the interpreters behind the two paths, and relates them to
the IR, to the selected kernels and to the proofs.
{ref "run-configuration"}[Run Configuration] explains how a trainer's arithmetic and
device are chosen.

# Entry Points

Training and a standalone `autograd.grad` call build different runtime artifacts:

:::table +header
*
  * You call
  * What is built
  * Typical use
*
  * `Trainer`
  * one eager tape per sample in a reused session, on the CPU or CUDA
  * ordinary training
*
  * `autograd.grad` and `autograd.vjp`
  * a typed graph for each transform invocation
  * differentiating a function or a loss
*
  * `Tape`
  * a tape you own, as pure data
  * inspection and tests
:::

The `autograd.*` transforms don't read the trainer's settings. In
{src "TorchLean/NN/Autograd/Program.lean"}[`Autograd/Program.lean`], `autograd.Program.grad` is
`autograd.Program.vjp` with a unit scalar seed. That function calls `Program.lowerToTypedGraph`
and then `TypedGraph.vjpChecked`, which runs one checked forward execution and the reverse programs
it saved. A scalar output is lowered like any other tensor output, with shape `[]`. The graph
describes the computation independently of its inputs, and each invocation supplies the values.
`autograd.Program.hvp` lowers the program at dual scalars and runs the same checked reverse pass
over `Dual α` values. The trainer doesn't use these transforms: each step records an eager tape.

Comparing `autograd.grad` with an eager training step therefore compares two execution paths, and
a discrepancy can come from either path or from the state supplied to it.

# Runtime Representations

The type of each representation shows what is fixed statically and what is stored inside it:

```lean (name := rtTypes)
#check @Tape
#check @TypedGraph
#check @IR.Graph
#check @Backend.GraphKernelPlan
```

```leanOutput rtTypes (whitespace := lax)
Tape : Type → Type
```

```leanOutput rtTypes (whitespace := lax)
@TypedGraph : (α : Type) → [Storage α] →
  List Shape → Shape → optParam Type Unit → Type
```

```leanOutput rtTypes (whitespace := lax)
@IR.Graph : optParam Type IR.Node → Type
```

```leanOutput rtTypes (whitespace := lax)
Backend.GraphKernelPlan : Type
```

`Tape V` is parameterized only by the type of the values it stores. The CPU tape stores
`Tape.Value α`, a tensor (`SomeTensor α`) or the data of an index, Boolean or integer output, and
the CUDA tape stores device buffers, while the nodes, parents and reverse sweep are the same for
both. Each stored value carries its own shape, but the tape's type has no context
of node shapes, so agreement between a node and the parents named by its identifiers is checked at
runtime. *Shape Erasure and Recovery* below shows the corresponding checked cast.

`TypedGraph α Γ τ` carries an input context `Γ : List Shape` and an output shape `τ`. Its optional
last argument is the type of the non-differentiable data the graph reads, such as token ids, labels
or masks, and defaults to `Unit`. A node cannot refer to a parent at the wrong shape, because the
shape is part of the graph's type. {ref "sequential"}[Sequential Models] uses the same technique
one level higher, for layers.

`IR.Graph` has no scalar parameter. Its one parameter is the type of the graph's steps, `IR.Node`
by default, so the same graph can be interpreted over the reals, over intervals and over binary32
without being rewritten. See {ref "graphs-and-ir"}[Graph IR].

`Backend.GraphKernelPlan` has neither a scalar nor a shape index. It holds node identifiers and the
metadata of the selected capsules, and no tensors. A plan records a choice of kernels and is not
evidence that anything ran.

The four representations side by side:

:::table +header
*
  * Object
  * Purpose
  * Contains
*
  * eager tape
  * reverse-mode execution
  * values, parents, local VJPs
*
  * `TypedGraph`
  * repeated runtime execution
  * shape-indexed forward, JVP, and VJP functions
*
  * `IR.Graph`
  * inspection and verification
  * registered operators, ports, and references
*
  * `Backend.GraphKernelPlan`
  * kernel selection and audit
  * source node ids and selected capsule metadata
:::

None of these boundaries is crossed implicitly. The runtime doesn't execute from an accepted kernel
plan: the eager session selects and runs an implementation per operator. An IR semantics theorem
applies to a native tape node only together with a refinement result for its provider. CUDA graph
replay is a separate mechanism again. With the session option `replay`, off by default, the native
calls of a CUDA training step are captured and relaunched as CUDA graphs (`LibTorch.Replay`). That
replay is trusted native code, compared with one-by-one launches in the CUDA tests and not proved.

The distinction also organizes debugging. A wrong tensor value belongs to an execution artifact,
the tape or an evaluated graph context. A wrong operator belongs to the graph IR. An unexpected
provider belongs to the kernel plan or to the eager session's selection for that operator. The
last two objects don't contain the floating-point intermediate that made a loss nonfinite, so a
nonfinite loss is investigated on the execution artifacts.

The scalar parameter matters as well. One shape-indexed program can be interpreted with different
scalar operations, but a tape already holds values of its scalar type `α`. Changing the arithmetic
means evaluating the program again at the other scalar, not relabeling the stored values. Shape
agreement carries over between scalar types, and numerical agreement needs a separate argument.

# Recording a Tape

`Tape V` is a grow-only array of nodes. Each operation takes a tape and returns the extended tape
with the new node's identifier, inside `Except String`, so building a tape is a pure computation
and its errors are values. `Tape.apply` records a registered operator of `TorchLean.Op`, given the
node's name, the operator and the identifiers of its parents. The operator's rule in `Op.rule?`
supplies the forward value and the local backward rule. The CUDA tape records the same operator
through its CUDA entry (`LibTorch.Tape.apply`). For a single value output the result is
`(tape, (nodeId, ()))`, and the final `_` in the patterns below discards the trailing `Unit`.

The example records two elementwise products of the same input, followed by their sum:

$$`z = x \odot x + x \odot x, \qquad \ell = \textstyle\sum_i z_i`

Here $`\odot` is elementwise multiplication, $`z` has the shape of $`x`, and $`\ell` reduces it to a
scalar. The input is $`x=(3,-1.5)`:

```lean (name := rtTape)
-- The two products are recorded as separate nodes, so the
-- shared input appears as a parent of both.
/-- `z = x*x + x*x`, summed, built on the eager tape. -/
def rtTwice :
    Result (Nat × Tape (Tape.Value Float)) := do
  let (t, x) := Tape.leaf Tape.empty
    (Tape.Value.ofTensor ([3.0, -1.5] : Tensor Float [2]))
    (name := "x")
  let (t, a, _) ← Tape.apply t "mul" (Op.mul (s := [2]))
    (x, x, ())
  let (t, b, _) ← Tape.apply t "mul" (Op.mul (s := [2]))
    (x, x, ())
  let (t, z, _) ← Tape.apply t "add" (Op.add (s := [2]))
    (a, b, ())
  let (t, out, _) ← Tape.apply t "sum"
    (Op.reduce (s := [2]) .sum [⟨0, by decide⟩] false
      (by decide)) (z, ())
  pure (out, t)

#eval rtTwice.map fun (out, tape) => (out, tape.size)
```

```leanOutput rtTape (whitespace := lax)
Except.ok (4, 5)
```

The tape has five nodes, and the scalar output is node `4`. Each operation appends exactly one node
and returns its identifier, so identifiers are array indices and the reverse traversal is a loop
from `size - 1` down to `0`. There is no hidden state: the tape is a value passed from one call to
the next.

The recorded parents:

```lean (name := rtNodes)
-- Repeated uses of the same node appear as repeated
-- parent entries.
#eval rtTwice.map fun (_, tape) =>
  tape.nodes.map fun (node : Node _) =>
    (node.name, node.parents)
```

```leanOutput rtNodes (whitespace := lax)
Except.ok #[(some "x", #[]), (some "mul", #[0, 0]),
  (some "mul", #[0, 0]), (some "add", #[1, 2]),
  (some "sum", #[3])]
```

The leaf has no parents. Each multiplication names node `0` twice, once per factor, and the
addition names both products. This printout is the computation graph, read from the same data
structure the trainer records into.

Each node also stores its backward rule, a closure that the printout above omits:

```
-- A local rule may emit several contributions to the same
-- parent.
backward : Tape.Value α → Result (Array (Nat × Tape.Value α))
```

Given the cotangent of the node's value, the closure returns one contribution per argument
position, each tagged with its position `k` in `parents`. The sweep sends the contribution to node
`parents[k]` and fails if that node does not precede the current one. The closure captures the
values its rule needs, so the saved tensors of the forward pass live inside the backward rules and
the node values. This signature is the entire local interface of reverse mode. It doesn't mention
the rest of the graph, which is why local derivative rules can be stated and proved one operation
at a time.

`(4, 5)` pairs the output node identifier with the tape length: identifiers start at zero, so the
sum at node `4` is the fifth recorded value. Neither number is the loss. Each product is
`[9, 2.25]`, their sum is `[18, 4.5]`, and the scalar output is `22.5`.

Each `mul` keeps both parent entries `[0, 0]` because its two operands occupy different argument
positions, and a reverse rule owes one contribution per position. Deduplicating the parent list
without changing the rule would lose half of the derivative of a square.

# Reverse Accumulation

Two product branches run from `x` to `z`. Each product contributes $`2x`, and the addition passes
the output cotangent to both of its parents, so the cotangent of the leaf is

$$`\bar x = 2x + 2x = 4x.`

At `x = (3, -1.5)` this is `(12, -6)`. Seed the scalar with `1` and read node `0`:

```lean (name := rtGrad)
-- The leaf gradient becomes a typed tensor only after its
-- stored shape is checked.
/-- Seed the scalar output, then read the leaf gradient. -/
def rtLeafGrad
    (built : Result (Nat × Tape (Tape.Value Float))) :
    Result (Tensor Float [2]) := do
  let (out, tape) ← built
  let grads ← Tape.backward tape out
  match grads[0]? with
  | some g => Tape.requireGrad (α := Float) (τ := [2]) g
  | none => .error "leaf 0 received no gradient"

#eval rtLeafGrad rtTwice
```

```leanOutput rtGrad (whitespace := lax)
Except.ok [12.000000, -6.000000]
```

Each `mul` returns two contributions to node `0`, one per occurrence of `x`, so the leaf receives
four contributions in total, which must be added. Accumulation happens in one place,
`Tape.Value.add` in {src "TorchLean/NN/Tape/CPU.lean"}[`Tape/CPU.lean`], which adds two tensors with
`SomeTensor.add`, checking that their shapes agree, and refuses data, which no gradient reaches.
Reverse-mode differentiation on a DAG sums contributions over paths
{Informal.citep baydin2018}[], and this function is where the sum is taken.

This is also why TorchLean's autograd proofs have two layers. There are local derivative facts, one
per operation, and there is a soundness theorem for the traversal that composes them. Proving only
the first layer shows that each rule is correct but not that the rules are combined correctly.
{ref "autograd-proofs"}[Autograd Proofs] states and proves both layers.

## Comparison With PyTorch

PyTorch also accumulates both branch contributions within one backward pass
{Informal.citep pytorch2019}[]. Detaching the second product removes its contribution:

```
# Two live branches, then one branch detached.
import torch

x = torch.tensor([3.0, -1.5], requires_grad=True)
z = (x * x + x * x).sum()
z.backward()
print("both branches live:", x.grad.tolist())

x.grad = None
z = (x * x + (x * x).detach()).sum()
z.backward()
print("one branch detached:", x.grad.tolist())
```

On torch 2.13.0 this prints:

```
both branches live: [12.0, -6.0]
one branch detached: [6.0, -3.0]
```

The first line agrees with the tape above. The next section reproduces the second.

A backward closure returns an array of contributions, not a map with one entry per parent, so
multiplication can return two entries, at positions `0` and `1`, that both reach node `0`, and the
traversal adds the contributions of both products later. At `x = [3, -1.5]`, each product
contributes `[6, -3]`, and their sum gives `[12, -6]`, a check that doesn't rely on the
implementation's own gradient formula.

With the scalar seed `1` this is the gradient of the scalar sum itself. A different scalar seed
scales every contribution, and a seed for a tensor output selects a weighted sum of the outputs and
must have the output's shape. Runtime shape checks enforce this interface, since node identifiers
are plain natural numbers.

# Stop-Gradient Nodes

`detach` is often described as turning gradients off, which suggests a mutable switch. On the tape
it is an ordinary node. `Session.detach` in
{src "TorchLean/NN/Session/Apply.lean"}[`Session/Apply.lean`] records the registered operator
`Op.detach`, with `Tape.apply` on the CPU and with its CUDA entry on CUDA. The input port of
`Op.detach` is a detached port, so the recorded node keeps its parent, needs no gradient, and its
backward rule sends no contribution. Its value is the input with any scalar differentiation
metadata cleared (`Tensor.detach`). The function below writes the three fields of such a node out
by hand for `Float`:

```lean (name := rtStop)
/--
The stop-gradient node, built the way the eager session
builds it: the forward value is reused, the parent edge
stays, and the local rule returns no contributions.
-/
def rtDetachNode (tape : Tape (Tape.Value Float))
    (id : Nat) :
    Result (Tape (Tape.Value Float) × Nat) := do
  let value ←
    Tape.requireValue (α := Float) (t := tape) (s := [2]) id
  pure <| Tape.addNode tape
    { name := some "detach"
      value := Tape.Value.ofTensor value
      requiresGrad := false
      parents := #[id]
      backward := fun _ => .ok #[] }

/-- The same computation, second branch stopped. -/
def rtStopped :
    Result (Nat × Tape (Tape.Value Float)) := do
  let (t, x) := Tape.leaf Tape.empty
    (Tape.Value.ofTensor ([3.0, -1.5] : Tensor Float [2]))
    (name := "x")
  let (t, a, _) ← Tape.apply t "mul" (Op.mul (s := [2]))
    (x, x, ())
  let (t, b, _) ← Tape.apply t "mul" (Op.mul (s := [2]))
    (x, x, ())
  let (t, bStop) ← rtDetachNode t b
  let (t, z, _) ← Tape.apply t "add" (Op.add (s := [2]))
    (a, bStop, ())
  let (t, out, _) ← Tape.apply t "sum"
    (Op.reduce (s := [2]) .sum [⟨0, by decide⟩] false
      (by decide)) (z, ())
  pure (out, t)

#eval rtLeafGrad rtStopped
```

```leanOutput rtStop (whitespace := lax)
Except.ok [6.000000, -3.000000]
```

The result is `2x` instead of `4x`, the same as PyTorch's second line. Each of the three fields has
one effect. `backward` returns an empty array, so no contribution flows to the parent. `parents`
still names the source, so the forward edge remains visible to anything that reads the graph. And
`requiresGrad := false` makes accumulation skip this node. The forward value is reused without
recomputation or copying, so the forward result is unchanged.

The node list shows the difference:

```lean (name := rtStopNodes)
-- The stopped node stays in the forward graph.
#eval rtStopped.map fun (_, tape) =>
  tape.nodes.map fun (node : Node _) =>
    (node.name, node.parents)
```

```leanOutput rtStopNodes (whitespace := lax)
Except.ok #[(some "x", #[]), (some "mul", #[0, 0]),
  (some "mul", #[0, 0]), (some "detach", #[2]),
  (some "add", #[1, 3]), (some "sum", #[4])]
```

There are six nodes, and the parents of the addition are `1` and `3`, the live product and the
detached copy. The tape still contains the whole forward computation, and only the reverse rule
differs.

## Reachability in the Reverse Pass

Because the detach node returns no contributions, the traversal never propagates a cotangent to
node `2`, and node `2` never propagates one to the leaf. `Tape.backward` returns a map keyed by
node identifier that contains exactly the nodes that received a cotangent:

```lean (name := rtReached)
-- Presence in the gradient map is a different property
-- from a zero gradient.
#eval rtStopped.bind fun (out, tape) =>
  (Tape.backward tape out).map
    fun grads =>
      (grads.toList.map fun (id, _) => id).mergeSort
        (· ≤ ·)
```

```leanOutput rtReached (whitespace := lax)
Except.ok [0, 1, 4, 5]
```

Nodes `2` and `3`, the detached product and the detach node, are absent. Nodes `0`, `1`, `4` and
`5` form the remaining path from the leaf through the live product, the addition and the sum. The
sparse map distinguishes an absent gradient from a zero one. A missing key means no gradient was
kept for that node, which includes nodes whose `requiresGrad` is false. A key holding zeros means
the accumulated cotangent is zero, which can also result from cancellation or rounding.

Stopping the second branch leaves the forward value at `22.5`, since the same two arrays are still
added, and the reported cotangent becomes `[6, -3]` because only the first product contributes.
That is the stop-gradient rule. The derivative of the unchanged real function $`2\sum_i x_i^2` is
still $`4x`.

# The Transform API

The transform API computes the same derivative by a different route: it lowers the program to a
typed graph and differentiates that. The program is written once against the operation interface,
and the same text can be interpreted either way:

```lean (name := rtTransform)
-- The same two branches, written against the operation
-- interface.
/-- `sum (x*x + x*x)`, for the transform API. -/
def rtQuad : autograd.TensorFunction [2] [] :=
  fun x => do
    let a ← Ops.apply .mul (x, x, ())
    let b ← Ops.apply .mul (x, x, ())
    let z ← Ops.apply .add (a, b, ())
    Ops.Ref.cast
        (Shape.reduce_finRange _) <$>
      Ops.apply
        (.reduce .sum (List.finRange _) false
          (fun h => by rcases h with h | h <;> cases h))
        (z, ())

/-- The same program, second branch stopped. -/
def rtQuadStopped : autograd.TensorFunction [2] [] :=
  fun x => do
    let a ← Ops.apply .mul (x, x, ())
    let b ← Ops.apply .mul (x, x, ())
    let bStop ←
      Ops.apply .detach (b, ())
    let z ←
      Ops.apply .add (a, bStop, ())
    Ops.Ref.cast
        (Shape.reduce_finRange _) <$>
      Ops.apply
        (.reduce .sum (List.finRange _) false
          (fun h => by rcases h with h | h <;> cases h))
        (z, ())

#eval do
  let x : Tensor Float [2] := [3.0, -1.5]
  let gradient ← autograd.grad rtQuad x
  let stopped ← autograd.grad rtQuadStopped x
  IO.println s!"both branches live = {gradient}"
  IO.println s!"second detached    = {stopped}"
```

```leanOutput rtTransform (whitespace := lax)
both branches live = [12.000000, -6.000000]
second detached    = [6.000000, -3.000000]
```

The tape, the typed graph, the closed-form calculation and PyTorch agree on $`4x` and $`2x` at
this input. The tape and the typed graph run the same operator rules, so their agreement checks the
two constructions and executions but not the rules themselves, and a shared rule can produce a
shared error. The closed-form calculation is the independent reference here. For a larger program,
a small special case or a directional derivative computed by hand plays the same role.

# Eager and Graph Interpreters

The same program text is executed eagerly or recorded into a graph because it is interpreted by
two instances of one class, not because of a flag inside the runtime. `Ops` is the operation
interface through which models call registered operators (`Ops.apply`), and its eager and graph
instances are in {src "TorchLean/NN/ScalarTrainer/EagerOps.lean"}[`ScalarTrainer/EagerOps.lean`]
and {src "TorchLean/NN/ScalarTrainer/GraphOps.lean"}[`ScalarTrainer/GraphOps.lean`]. They differ
in the field `Ref`, the type of a handle to an intermediate value:

```lean (name := rtRefs)
-- The reference type of each interpreter, by reduction.
example :
    Ops.Ref (SessionM Float) Float [2] =
      TensorRef Float [2] := rfl

example {Δ : Type} {Γ : List Shape} :
    Ops.Ref
        (TypedGraph.GraphM.WithData Float Δ Γ) Float [2] =
      TypedGraph.GraphM.Var [2] := rfl
```

Both equalities hold by `rfl`. Under the eager instance a reference is a `TensorRef`, an identifier
into the session's tape, and each operation calls `Session.apply`, which takes one operator,
executes it immediately, appends its node and returns its outputs. Under the graph instance a
reference is a `GraphM.Var`, an SSA variable, and each operation records a node without computing
anything. A third instance, `IR.RecordM`, records the same program into the verification IR when a
model is lowered, appending registered operators to an operator graph (`IR.OpGraph`).

This is the tagless-final pattern {Informal.citep kiselyov2012}[]: one object language with several
interpreters, and the object language's types carried by the host language. Every layer of a
sequential model is a single forward program run by each interpreter. The shared interface keeps
the program text identical across interpreters, while the interpreters still need correspondence
results for the operations they implement.

The eager CPU tape and the typed graph both run the operator rules of `Op.rule?`, so rule-level
choices are visible in both. The eager CUDA tape runs the operators' CUDA entries instead. When two
inputs of a node are the same handle, the operator's alias rule applies, chosen by node identity
and not by equal values. For `maximum` or `minimum` of a handle with itself, each entry receives
the average of its cotangent with itself, while two different handles holding equal values receive
the rule's two halves, whose sum can differ in the last bit at a subnormal cotangent. A node emits
its contributions in its rule's `order`, and the reverse sweep adds them in that order.

Input validation follows the same split between recording and execution. A smooth max pool with
`beta = 0` is refused by the eager CPU tape before it is recorded. A typed graph records the node,
and checked execution refuses it when it validates the inputs. A convolution with leading axes is
one node on the CPU tape and in the typed graph. When the CUDA entry requires a batch shape, the
CUDA tape records reshape, convolution and reshape as one transaction, keeping all three nodes on
success and restoring the tape on failure.

The reduction order is part of an operation's numerical behavior. Fused multi-head attention emits
the input's gradient contribution first, and batched attention reduces parameter gradients in a
different order from one single-sequence node per sequence. The one-ulp difference in the
projection weights on the tested inputs is an observation, not an error bound.

An eager handle also records its owning session and recording generation. A reset can reuse the
numeric node `0`, so the number alone can't establish that an old handle belongs to the new
recording, and the runtime checks those fields before accepting a reference. This guards a property
that shapes cannot: two tensors may both have shape `[2]` while only one belongs to the current
execution.

# Typed Graph Execution

The typed graph of a model's scalar loss is an SSA graph recorded once, whose nodes carry the
forward computation and the executable rules for JVPs and VJPs. Each evaluation supplies the
current parameters and inputs. A separate typed reference selects the result, so the graph may
return an input or an earlier node without a dummy final operation, and forward and reverse
execution read and seed exactly that reference.

The indices of a typed graph enforce shape agreement between node references, but they don't
establish derivative correctness. Each node's executable payload holds three functions, `forward`,
`jvp` and `vjp`, with runtime validation and optional certified preparation. The preparation
certificate preserves the forward, validation and dense VJP programs and makes no claim about
derivatives. The proof-carrying node in {src "TorchLean/NN/Tape/Graph.lean"}[`Tape/Graph.lean`]
adds the local adjointness law relating its `jvp` and `vjp`, and the proof-carrying graph composes
those laws into a graph theorem. Execution doesn't need the adjointness certificate, and the graph
verification theorem does. {ref "autograd-proofs"}[Autograd Proofs] follows this chain of results.

At the model level, the public name specializes the context of the same graph type:

```lean (name := rtWrapper)
-- Model state precedes the input in the graph context.
example {α : Type} [Storage α]
    {stateShapes : List Shape} {σ τ : Shape} :
    nn.TypedGraphModel stateShapes σ τ α =
      TypedGraph α (stateShapes ++ [σ]) τ := rfl
```

`nn.TypedGraphModel` is an abbreviation whose context is the model state followed by one input
tensor, and it adds no runtime representation of its own.

{src "TorchLean/NN/TypedGraph/Compiled.lean"}[ `TypedGraph.compileChecked`] validates and evaluates
each node once and returns an `Execution`: the indexed primal values of the context and the saved
local VJP programs. These are the saved tensors of the typed graph. `Execution.backwardDenseFrom`
takes a seed pack for the complete context. The checked typed-graph VJP and the reverse-mode
Jacobian transforms in `Autograd/Program.lean` use this path directly. `Execution.toTape` and
`lowerToTapeChecked` keep the raw tape interface available. `TypedGraph.compileChecked_eq` proves
that `compileChecked` and tape lowering agree on failures, on the tape and on every forward value,
and compiled code runs `lowerToTapeChecked` through `compileChecked` by a `csimp` lemma. The
theorems of {src "TorchLean/NN/Tape/Lowering/Compiled.lean"}[`Lowering/Compiled.lean`] identify
every dense gradient with full graph backpropagation, under `Storage` and `Add` and without
assuming that addition is associative. They preserve the stored executable rules. Mathematical
derivative correctness and agreement with GPU kernels are separate obligations.

The saved backward pass shares uniform contribution histories while preserving each dense scalar
addition, including the complete local contribution of a node with repeated parents. This
compression uses the certified carrier equality `Storage.decEq?`, which `Float`, `Float32`,
`UInt8`, the native 16-bit formats and the configured binary formats provide. Other storage
instances use the dense backward pass. For Lean's floating-point carriers the equality
distinguishes signed zeros and identifies every NaN regardless of sign or payload. Custom nodes
without certified local preparation or compact contributions keep materializing adapters,
histories that can't be compressed can need quadratic replay, and the raw tape adapter keeps full
prefix contributions.

Construction and final disposal can take quadratic work because the graph keeps full shape-prefix
lists. Efficient repeated execution is not a linear-time guarantee for the whole graph lifecycle,
and there is no general complexity theorem.

Recording and lowering also don't perform the optimization, fusion, scheduling or native code
generation of a compiler such as `torch.compile`.

# The Graph IR

Typed graph nodes hold Lean functions, which can execute an operation but don't expose its
structure as data. `IR.Graph` represents operations such as linear layers, ReLU, reductions,
normalization and shape transforms as data. An operator node records a registered operator
`TorchLean.Op ins outs`, indexed by its input and output ports, and the references (`IR.Ref`, a
node and an output position) of the values it reads. Its output ports follow from the operator
(`IR.Node.outs`). Constants, parameters among them, are looked up by node id in a separate payload
(`IR.Payload`).

Because the operator is data, a constructor of `TorchLean.Op` with its attributes, an importer can
validate it (`TorchLean.Op.check`), a verifier can interpret it, and a code generator can reject
what it doesn't support without executing an arbitrary function. The scalar-independent
representation also admits several interpretations: {ref "graphs-and-ir"}[Graph IR] evaluates one
small graph over the reals, over intervals and over IEEE binary32 without changing the graph.

The graph IR has its own evaluator, `IR.Graph.eval`, which runs the graph forward. An operator
is invoked on the values its references name and returns its rule's forward values
(`TorchLean.Op.invoke`, `Op.rule?`), and a custom operation runs the checked program that the
payload holds for its node. The same rules carry pullbacks and, for some operators, forward-mode
rules, but the evaluator computes no gradients: the reverse sweep belongs to the tape.
`IR.Graph.tangent` appends tangent computations using a separate set of graph rewrite rules. Each
seed must name a value port with the shape of the node it seeds. No theorem connects these rewrites
to `Op.Rule.jvp?` or to a derivative, so a tangent graph is not a checked derivative. An
operator's correctness certificates are separate theorems attached by the `op_cert` attribute.

Both representations follow the homogeneous-element contract of {ref "tensors-shapes"}[Tensors]. A
typed graph is parameterized by one `α`, and an IR evaluation (`IR.Graph.eval`) receives one
payload over `α` and returns tensors over that same `α` at its value, frozen and detached ports.

# Shape Erasure and Recovery

A parameter pack holds tensors of different shapes with one element type:

```
-- Each state entry keeps its own shape; the pack also fixes
-- the order of the two layers.
[weight1 : Tensor α [8,2],
 bias1   : Tensor α [8],
 weight2 : Tensor α [1,8],
 bias2   : Tensor α [1]]
```

The pack's type keeps that dependent list. A tape can't, because `Tape V` has no shape index, and
neither can a registry that iterates over parameters by name. The registry stores `SomeTensor α`,
and so does every tensor value of the CPU tape (`Tape.Value.tensor`), a structure holding a shape
and a tensor of that shape, so one collection holds different shapes
while each entry keeps its own shape and value together.

```lean (name := rtPack)
-- Recovery needs a shape equality. The second declaration
-- proves a pack/cast roundtrip.
#check @SomeTensor.cast
#check @SomeTensor.ofTensor_cast
```

```leanOutput rtPack (whitespace := lax)
@SomeTensor.cast : {α : Type u_1} →
  [inst : Storage α] → {shape : Shape} →
  (value : SomeTensor α) →
  value.shape = shape → Tensor α shape
```

```leanOutput rtPack (whitespace := lax)
@SomeTensor.ofTensor_cast : ∀ {α : Type u_1}
  [inst : Storage α] (value : SomeTensor α)
  {shape : Shape} (h : value.shape = shape),
  SomeTensor.ofTensor (value.cast h) = value
```

`cast` takes a proof as its last explicit argument, `value.shape = shape`, so a typed tensor can be
recovered from a packed one only with evidence that the stored shape is the expected one. A runtime
comparison can supply that evidence, but `rfl` cannot prove the shape of an arbitrary packed
tensor:

```lean +error (name := rtNoProof)
-- An arbitrary packed shape cannot be identified with [2]
-- by reflexivity.
example (value : TorchLean.SomeTensor Float) :
    Tensor Float [2] :=
  value.cast rfl
```

```leanOutput rtNoProof (whitespace := lax)
Application type mismatch: The argument
  rfl
has type
  ?m.11 = ?m.11
but is expected to have type
  value.shape = [2]
in the application
  value.cast ⋯
```

The metavariable names in the message are elaborator details; the relevant part is the required
equality with `[2]`.

`ofTensor_cast` states that casting a packed tensor to its own shape and packing it again returns
the original value. The cast transports the existing tensor along the equality, without reshaping,
truncating, padding or reinterpreting the buffer, and it never produces an equality for arbitrary
packed data.

# Model Mode and Random State

A trained runner holds parameter names, bounded token inputs, the random number generator state,
optimizer memory, mutable model buffers and the train or eval flag.

Some operations depend on the mode. Dropout samples a mask during training and is deterministic
during evaluation {Informal.citep dropout2014}[]. Batch normalization may update running
statistics during training and uses the stored statistics at evaluation
{Informal.citep batchnorm2015}[], and other stochastic or stateful layers follow the same pattern.
`trained.predict` uses the retained runtime state in evaluation mode, and a `Trainer.Session`
follows the same rule in a caller-driven loop (`step` in training mode, `predict` and `loss` in
evaluation mode). The mode is not a backend: one eager CUDA runner can switch modes without
changing device or provider profile. {ref "run-configuration"}[Run Configuration] measures
the size of the difference, which is what separates a mode bug from rounding noise.

On the tape, randomness imposes a replay requirement. A stochastic forward pass and its reverse pass
must use the same random draw, or the reverse pass differentiates a function that was never
evaluated. Replay through the tape interface is deterministic, and capturing the forward mask
correctly is an obligation of the node implementation:

```lean (name := rtPure)
-- Backward has no IO effects, but its result can still
-- report a malformed tape.
#check @Tape.backward
```

```leanOutput rtPure (whitespace := lax)
@backward : {V : Type} → [GradValue V] → Tape V → ℕ →
  autoParam V backward._auto_1 → Result (Std.HashMap ℕ V)
```

There is no `IO`: in the pure Lean model, replay depends only on the tape and its stored closures,
not on an external generator. A closure could still use a wrong deterministic mask or a wrong VJP,
so purity alone doesn't show that it differentiates the recorded forward pass. Explicit capture and
the local correctness laws supply that connection, treating reverse mode as a program on immutable
data {Informal.citep pearlmutter2008}[]. The grow-only array behind the tape is efficient for the
same reason Lean's own runtime can afford immutable structures
{Informal.citep immutablebeans2019}[].

This affects checkpoints too. Inference can need persistent buffers, the mode and preprocessing as
well as the parameters. Reproducing the next training update also needs the generator state, the
optimizer state and the loader position.

The pure backward pass still returns `Result`, because the absence of `IO` doesn't make every tape
valid. The traversal rejects an invalid output id, an incompatible seed, or a parent contribution
of the wrong shape. Purity describes how the computation obtains its inputs, and validation
describes which inputs it accepts.

The eager reverse engine also distinguishes an unreached node from a reached node with a zero
cotangent: it skips the local rules of unreached nodes and fills missing entries with zeros when a
dense result is requested. This matters at singular values, where evaluating a disconnected rule
can produce an expression such as `0 * (1 / 0)`, which is NaN in floating-point arithmetic, not
zero. Relating this engine to a traversal that visits every node therefore needs a
zero-preservation condition on the rules, a mathematical obligation and not a matter of array or
hash-map storage.

# Activation Recomputation

Saving model state to a checkpoint and checkpointing activations solve different problems.
Activation checkpointing discards intermediate values during the forward pass and recomputes them
during the reverse sweep, on a schedule that trades arithmetic for memory
{Informal.citep griewank2000}[]. The tapes on this page keep all their recorded values, so they
don't demonstrate that optimization.

Recomputation must reproduce the forward values that the local reverse rules read, and for a
stochastic operation that includes replaying the same random draw. Agreement of the forward
function alone neither establishes a memory saving nor validates a recomputation schedule.

# Execution and Proof

Relating an execution to a derivative takes two kinds of correspondence. The derivative chain is
internal to Lean:

```
calculus rule for each primitive
  -> semantic local VJP
  -> well-formed graph or tape composition
  -> global reverse result
```

The refinement chain leaves Lean:

```
executable primitive
  -> declared semantic primitive
```

and it needs one link per provider used by the run.

For a supported abstract graph the first chain is proved entirely in Lean, in
{ref "autograd-proofs"}[Autograd Proofs]: local adjointness laws compose into a graph theorem, the
executed dense reverse sweep is identified with that theorem's backpropagation, and over the reals
the result is the adjoint of a Fréchet derivative from Mathlib {Informal.citep mathlib2020}[]. The
second chain may be a theorem, a sound checked guard, a numerical certificate or an explicit trusted
boundary. Native CUDA, LibTorch, the compiler, the driver and the hardware need their own refinement
evidence or stated trust assumptions.

The proof sources:

- {srcDir "TorchLean/NN/Tape"}[`TorchLean/NN/Tape`]
- {src "TorchLean/NN/Tape/Graph.lean"}[`TorchLean/NN/Tape/Graph.lean`]
- {srcDir "TorchLean/NN/Tape/Lowering"}[`Tape/Lowering`]

# Kernel Selection Records

Before an eager operator is recorded, the session's profile selects an accepted capsule for it,
and the capsule must name the provider and device of the session's tape. A reference CPU capsule
records the operator's rule with `Tape.apply`, a LibTorch CUDA capsule records its
`LibTorch.OpKernel.ofOp` entry, and a generated CUDA capsule records `LibTorch.OpKernel.generated`.
Any other capsule, or an operator without an entry, is an error. Run

```terminal
# Show the capsules selected for a short eager training
# run.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 1 --seed 2026 --show-backend
```

and each capsule name is reported the first time the session selects it. The summary line of the
ReLU entry from a recorded run, rewrapped to fit the page:

```
  relu: reference.relu provider=reference trust=checked
    vjp=torchlean-tape reduction=n/a
```

{ref "run-configuration"}[Run Configuration] reads the full report, tabulates the three
capsules a CPU run selects, and explains the evidence lines and the empty banners. The field
`vjp=torchlean-tape` names the artifact that owns the reverse rule of the operation. Here the
forward value comes from the `reference.relu` provider and the backward contribution from
TorchLean's own tape node, the same kind of node built by hand above. When a provider owns its own
backward pass, a derivative claim also depends on that provider's reverse implementation.

{ref "backend-selection"}[Backend Selection] describes the selection and assurance model, and
{ref "gpu-and-cuda"}[GPU Execution] follows an accepted CUDA operation through storage checks,
launch and backward registration.

# Tape Inspection in VS Code

In the pure API a tape is a value that tests can compare. The editor widgets display its structure
when the cursor is on

```
#tape_view ...
#tape_grads_view ...
#tape_trace_view ...
```

The first view shows the operation nodes and parent edges, the second runs a reverse pass from a
scalar output and annotates the gradients, and the third shows the traversal order and the final
accumulated cotangents. In the branched example, the views show both products contributing to the
leaf. With `detach`, the second product stays in the forward graph and contributes nothing to the
leaf's cotangent. See {ref "widgets"}[Widgets].

# Training With the Trainer

This command makes a reproducible eager training run, with a fixed seed, dataset and arithmetic:

```terminal
# Fixed seed and data, two steps.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 2 --seed 2026
```

```terminal +output
== Quickstart: simple MLP training (seed=2026, steps=2) ==
target(heldout)    = [0.200000]
untrained(heldout) = [-0.047640]
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.491944
steps=2 arithmetic=native scalar=Float32
  loss=0.629263 -> 0.491944
trained(heldout) = [0.041230]
```

Each step records a fresh tape for the current parameters and the step's sample and then runs it
backward. Over the two steps the mean loss on the dataset falls from `0.629263` to `0.491944`. The
held-out value `0.041230` is a prediction for the target `0.2`, not a loss.
{ref "run-configuration"}[Run Configuration] compares arithmetic and device choices on the
same run.

# Debugging Gradients

A gradient discrepancy can originate in the mathematical reference, the recorded program, the
state supplied to it, or the provider that executes it. These checks separate the possibilities:

1. Derive a small reference case, such as $`4x`, including the reduction and the output seed.
2. Print the arithmetic, the device and the selected capsules, to know which artifacts are
   involved.
3. Inspect the forward tape and check that the branch in question is reachable. A missing key in
   the gradient map and a zero value in it mean different things.
4. Check the shape and values of the output cotangent. A wrong seed gives a correct derivative of
   the wrong scalar.
5. Check `detach`, the train or eval mode and the stochastic state. Each changes the derivative
   path, the forward behavior or the random draw of the same model source.
6. Compare eager and typed graph CPU execution on the same explicit parameters. Disagreement
   locates a boundary, while agreement on one case doesn't rule out a shared bug.
7. Compare a native provider with the IEEE reference path on a small finite case.
8. Compare the gap with an error bound or a more precise reference. A small difference can be a
   semantic bug, and a large one can come from numerical instability.

# Exercises

The hand-built tape exposes cases that a successful scalar gradient doesn't distinguish:

1. A third `x*x` branch adds another $`2x` contribution. Its `mul` node names node `0` twice, as the
   first two do.
2. Setting the leaf's `requiresGrad := false` prevents its cotangent from being kept, so
   `rtLeafGrad` reports a missing gradient.
3. Moving `rtDetachNode` from `b` to `a` leaves the reported cotangent unchanged, because the
   products are equal, but changes the node identifiers on the remaining path.
4. A scalar output that doesn't depend on the leaf leaves node `0` absent from the gradient map.
5. A `mul` node with incompatible operand shapes makes `Tape.apply` return an error value in
   `Except String`.
6. Changing a constant only in `rtQuad` makes the typed graph represent a different function, and
   comparing its result with the unchanged tape detects the construction mismatch.

{ref "autograd-proofs"}[Autograd Proofs] states the correctness theorems for the local rules and
the reverse sweep described here. {ref "graphs-and-ir"}[Graph IR] gives the graph IR its
semantics, and {ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability] moves a named
parameter payload between PyTorch and Lean.

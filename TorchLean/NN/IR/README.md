# `TorchLean/NN/IR`

We use the same intermediate representation (IR) for models we write in Lean and computations we
import from PyTorch, JAX, StableHLO or ONNX. This lets us reuse the code for execution,
verification, visualization and export.

A graph (`IR.Graph`) is a list of nodes in evaluation
order, where a node's id is its position, and a list of outputs. A node is a graph input, a
constant of the payload, or a registered operator of `TorchLean.Op` with one reference per input
port. The structural check `Graph.check` accepts exactly the well-formed graphs
(`Graph.check_ok_iff`). Typed programs (`IR.Program`) extend graphs with element types,
conversions and calls, and flows (`IR.Flow`) add branches and loops over blocks.

## An example

`tanh (relu x)` on a vector of three entries, built as a graph and run:

```lean
import TorchLean.NN.IR.Builder
import TorchLean.NN.IR.Eval
import TorchLean.Tensor.Literal
open TorchLean

def graph : Except String IR.Graph :=
  let (b, x) := ({} : IR.Graph.Builder).input 0 (.value [3])
  let (b, r) := b.op (Op.relu (s := [3])) [x]
  let (b, y) := b.op (Op.tanh (s := [3])) r
  b.build y.toArray

def x : Tensor Float [3] := [-1.0, 0.5, 2.0]

#eval do
  let g ← graph
  match ← g.eval ({} : IR.Payload Float) [⟨.value [3], x⟩] with
  | [⟨⟨.value, [3]⟩, y⟩] => pure (Tensor.pretty y)
  | _ => throw "expected one vector"
```

`build` returns the graph only after `Graph.check` accepts it, and `Graph.eval` runs each node by
the rule of its operator.

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the IR with the rest of the NN layer. A file imports
the modules that declare the names it uses, such as `TorchLean.NN.IR.Eval` for `Graph.eval`.

- `TorchLean.IR.load` and `TorchLean.IR.loadFlow` (`TorchLean/NN/IR/Loaded.lean`) load the
  document of a PyTorch, JAX or StableHLO capture as a checked program or flow, and
  `TorchLean.JAX.load` (`TorchLean/NN/JAX.lean`) loads a Jaxpr capture. The captures themselves
  are written by the Python package in [`python/`](../../../python/README.md).
- `TorchLean.IR.lowerForward` (`TorchLean/NN/IR/Lowering.lean`) records a `TorchLean.Program` and
  returns the checked graph of registered operators it recorded, with its payload.
- `TorchLean.IR.opTable` (`TorchLean/NN/IR/Table.lean`) is the op table that the Python captures
  read.
- `TorchLean.IR.Graph.tangent` (`TorchLean/NN/IR/Tangent.lean`) appends the forward-mode tangent of
  every node, by the rules of `IR.Tangent.rule`, and `TorchLean.IR.Replay.run`
  (`TorchLean/NN/IR/Replay.lean`) runs graph nodes through any interpreter of the `Ops` interface,
  an eager session's tape included; the forward-mode interpreter `Dual.M`
  (`TorchLean/NN/Dual/Ops.lean`) runs those rules this way.

## Documentation

[`docs/IR.md`](../../../docs/IR.md) is the reference: the JSON artifact, the shape rule of each
operation, and what each operator of core ATen and of JAX means when it is imported.
[`python/README.md`](../../../python/README.md) lists how each StableHLO operation is imported or
why it is rejected. The guide's pages [Graph IR][ir], [Registered Operators][ops],
[IR and Compilers][compilers] and [StableHLO][stablehlo] cover the IR with examples.

[ir]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/
[ops]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/
[compilers]: https://lean-dojo.github.io/TorchLean/blueprint/Intermediate-Representations-and-Compilers/IR-and-Compilers/
[stablehlo]: https://lean-dojo.github.io/TorchLean/blueprint/PyTorch-JAX-and-StableHLO/StableHLO/

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Graph

/-!
# Lowered graphs

`LoweredGraph` is a graph of registered operators together with its payload, the reference of
each value of the source computation (`refs`) and the constants that read the lowered model's
state (`state`). The typed graphs of `TorchLean.NN.IR.OpGraph` build one
(`TorchLean.IR.OpGraph.toLoweredGraph`), and so does the lowering of a recorded model
(`TorchLean.IR.lowerForward`), which also lists its state reads. The graph's evaluation reads only
the graph and the payload; `state` says which constants are the model's parameters and buffers,
for an exporter (`TorchLean.PyTorch.emit`).
-/

@[expose] public section

namespace TorchLean.IR

/-- A constant node that reads slot `slot` of the lowered model's state: a trainable parameter,
which takes gradients, or a buffer. -/
structure StateRead where
  /-- The constant node. -/
  node : Nat
  /-- The slot of the model's state. -/
  slot : Nat
  /-- Whether the slot is a trainable parameter. -/
  trainable : Bool
  deriving DecidableEq, Repr

/-- A graph of registered operators with its payload, the reference of each source value and its
reads of the model's state. -/
structure LoweredGraph (α : Type) [Storage α] where
  /-- The operator graph. -/
  graph : Graph
  /-- Its constants and custom programs. -/
  payload : Payload α
  /-- The reference of source value `j`. -/
  refs : Array Ref
  /-- The constant nodes that read the model's state. A slot read several times has one entry per
  read, all of one slot being one tensor of the model. A constant listed nowhere is not model
  state. -/
  state : Array StateRead := #[]

end TorchLean.IR

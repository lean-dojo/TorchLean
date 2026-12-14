/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.Graph
public import TorchLean.NN.Ops

/-!
# Running graph nodes through an interpreter

`IR.Replay.run nodes payload values inputs` runs nodes of a graph of registered operators
(`TorchLean.IR.Graph`) through an interpreter of the `Ops` interface, from the first node that
`values` holds no outputs for to the last node, and returns `values` extended by the outputs of
every node it ran. A value (`Replay.Value`) is the interpreter's reference at a value or detached
port, its frozen argument at a frozen port and its data at an index, Boolean or integer port, so the
values given for the first nodes and the graph's inputs are the interpreter's own.

A graph input node reads entry `k` of `inputs` at its port, as an operator reads its operands
(`read`): a value where a frozen or detached port of its shape is expected, the same port
otherwise.

A constant node places the payload's constant at its port: `Ops.const` at a value or detached port,
fixed data (`Ops.dataConst`) otherwise. An operator node reads each of its references at its input
port as `Port.read` reads an erased value (the same port, or a value where a frozen or detached port
of its shape is expected) and runs `Ops.applyAll` of its operator on them. A graph input missing
from `inputs` or given at another port, a constant missing from the payload, a reference to no
earlier output, an input at another port, a custom operator and an operator that needs a capability
of the scalar (`Op.need`) that the record `caps` does not hold are errors, returned without running
later nodes. `caps` is the scalar's record where the caller knows its scalar (`IR.Imported.eval`),
and the record without capabilities by default, so a caller generic in the scalar, such as a
layer's forward pass, runs the operators that need none.

On an eager session every node is recorded on the session's tape, so the session's reverse sweep
differentiates the replayed nodes like any other. `TorchLean.Dual.M` runs the nodes of the forward
rules of `TorchLean.IR.Tangent.rule` this way. No theorem relates a replay to `IR.Graph.run`.
-/

@[expose] public section

namespace TorchLean.IR.Replay

/-- The argument of the interpreter `m` at port `p`, as `Ops.applyAll` takes it: a reference at a
value or detached port, a frozen argument (fixed data or a reference) at a frozen port, data at an
index, Boolean or integer port. -/
abbrev Slot (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] : Port → Type :=
  Port.Slot (Ops.Ref (m := m) (α := α))
    (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α))
    (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α))

/-- A value of the interpreter `m` with its port. -/
abbrev Value (m : Type → Type) (α : Type) [Storage α] [Context α] [Ops m α] : Type :=
  Σ p : Port, Slot m α p

variable {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops m α]

/-- The value `v` at port `p`: the same port, or a value where a frozen or detached port of its
shape is expected, as `Port.read` reads an erased value; `none` at any other port. -/
def read : (p : Port) → Value m α → Option (Slot m α p)
  | ⟨.frozen, s⟩, ⟨⟨.value, t⟩, x⟩ => if h : t = s then some (.ref (h ▸ x)) else none
  | ⟨.detached, s⟩, ⟨⟨.value, t⟩, x⟩ => if h : t = s then some (h ▸ x) else none
  | p, ⟨q, x⟩ => if h : q = p then some (h ▸ x) else none

/-- The arguments of the ports `ps`, one value each, read at their ports (`read`). -/
def args : (ps : List Port) → List (Value m α) →
    Option (Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ps
      (Ops.DataRef (m := m) (α := α)))
  | [], [] => some ()
  | p :: ps, v :: vs => do
      let x ← read p v
      let rest ← args ps vs
      pure (x, rest)
  | _, _ => none

/-- The arguments of the ports `ps` as values, one per port. -/
def ofArgs (ps : List Port)
    (xs : Port.Args (Ops.Ref (m := m) (α := α))
      (Port.FrozenArg (Ops.Ref (m := m) (α := α)) (Ops.DataRef (m := m) (α := α) α)) ps
      (Ops.DataRef (m := m) (α := α))) : List (Value m α) :=
  List.TProd.toList (fun p x => (⟨p, x⟩ : Value m α)) ps xs

/-- The outputs of an operator as values, one entry per output port, `none` at a frozen or
detached port, where no operator of the table has an output. -/
def ofOuts : (ps : List Port) → Port.Outs (Ops.Ref (m := m) (α := α)) ps
    (Ops.DataRef (m := m) (α := α)) → List (Option (Value m α))
  | [], () => []
  | ⟨.value, s⟩ :: ps, (x, xs) => some ⟨⟨.value, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.frozen, _⟩ :: ps, (_, xs) => none :: ofOuts ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => none :: ofOuts ps xs
  | ⟨.index bounds, s⟩ :: ps, (x, xs) => some ⟨⟨.index bounds, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.bool, s⟩ :: ps, (x, xs) => some ⟨⟨.bool, s⟩, x⟩ :: ofOuts ps xs
  | ⟨.integer signed width, s⟩ :: ps, (x, xs) =>
      some ⟨⟨.integer signed width, s⟩, x⟩ :: ofOuts ps xs

/-- A tensor carried at port `p` as a value of the interpreter: a constant reference at a value
or detached port, fixed data at the other ports. -/
def place : (p : Port) → p.Carrier α → m (Value m α)
  | ⟨.value, s⟩, t => do pure ⟨⟨.value, s⟩, ← Ops.const t⟩
  | ⟨.frozen, s⟩, t => pure ⟨⟨.frozen, s⟩, .data (Ops.dataConst t)⟩
  | ⟨.detached, s⟩, t => do pure ⟨⟨.detached, s⟩, ← Ops.const t⟩
  | ⟨.index bounds, s⟩, t => pure ⟨⟨.index bounds, s⟩, Ops.dataConst t⟩
  | ⟨.bool, s⟩, t => pure ⟨⟨.bool, s⟩, Ops.dataConst t⟩
  | ⟨.integer signed width, s⟩, t => pure ⟨⟨.integer signed width, s⟩, Ops.dataConst t⟩

/-- The capability record `caps` for `op` where it holds what `op` needs (`Op.need`), and `none`
where it does not. -/
def supported? (caps : Op.Capabilities α) {ins outs : List Port} (op : Op ins outs) :
    Option (Op.Supported α op) :=
  if h : op.need.Available caps then some ⟨caps, h⟩ else none

/-- The value of output `r` among `values`, `none` when no output is there. -/
def lookup (values : Array (List (Option (Value m α)))) (r : Ref) : Option (Value m α) :=
  (values[r.node]?.bind (·[r.out]?)).join

/-- The outputs of node `n`, the node with id `j`, after the nodes whose outputs are `values`,
with the graph inputs `inputs`. -/
def node (payload : Payload α) (values : Array (List (Option (Value m α)))) (j : Nat)
    (inputs : Array (Value m α) := #[]) (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    Node → m (Except String (List (Option (Value m α))))
  | .input k p => match inputs[k]? with
      | none => pure (.error s!"replay: graph input {k} at node {j} has no value")
      | some v => match read p v with
        | none => pure (.error s!"replay: graph input {k} at node {j} is given at another port")
        | some x => pure (.ok [some ⟨p, x⟩])
  | .const p => match payload.const? j with
      | none => pure (.error s!"replay: node {j} has no constant in the payload")
      | some v => match p.read v with
        | .error e => pure (.error s!"replay: node {j}: {e}")
        | .ok t => do pure (.ok [some (← place p t)])
  | .op ⟨ins, outs, o⟩ refs =>
      let tag (_ : Unit) := o.tag
      match refs.toList.mapM (lookup values) with
      | none => pure (.error s!"replay: node {j} ({tag ()}) reads an output that has no value")
      | some vs => match args ins vs with
        | none => pure (.error s!"replay: node {j} ({tag ()}) reads an input at another port")
        | some xs =>
          if !o.isRuleAdmissible then
            pure (.error s!"replay: node {j} ({tag ()}) has no rule to run")
          else match supported? caps o with
          | none => pure (.error s!"replay: node {j} ({tag ()}) needs a capability of the scalar")
          | some supported => do
              let ys ← Ops.applyAll (m := m) (supported := supported) o xs
              pure (.ok (ofOuts outs ys))

/-- Run `nodes` with `payload`, the graph inputs `inputs` and the capability record `caps` from node
`values.size` on, `values` holding the outputs of the nodes before it, and return the outputs of
every node, or the first error. -/
def run (nodes : Array Node) (payload : Payload α) (values : Array (List (Option (Value m α))))
    (inputs : Array (Value m α) := #[]) (caps : Op.Capabilities α := Op.Need.Supplied.empty.caps) :
    m (Except String (Array (List (Option (Value m α))))) := do
  let mut values := values
  for j in [values.size:nodes.size] do
    let some n := nodes[j]? | return .error s!"replay: no node {j}"
    match ← node payload values j inputs caps n with
    | .error e => return .error e
    | .ok outs => values := values.push outs
  return .ok values

end TorchLean.IR.Replay

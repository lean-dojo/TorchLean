/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.CPU
public import TorchLean.Tensor.Op.Args
public import TorchLean.Tensor.Op.Run

/-!
# Recording a registered operator on the CPU tape

`Tape.apply` records one operator of `TorchLean.Op` on the CPU tape `Tape (TorchLean.SomeTensor α)`
through its rule `Op.rule?`. It checks the attributes and the value domain, and prepares the rule
(or the operator's alias rule, when two value positions name one node) with the parents' runtime
flags, which say which value parents need a gradient. It stores the value output, if there is one,
as one node and returns that node's id with the other outputs as tensors. The node needs a gradient
when some value-port parent does. Its backward seeds the prepared pullback and sends a contribution
to every value parent that needs a gradient, at the parent's position, in the rule's order, so an
arm can skip the products of the others (PyTorch's `needs_input_grad`). The reverse sweeps drop a
contribution to a node without a gradient, so every sweep returns the same result as with the node
prepared with every input flagged (`TorchLean.Tape.apply_backwardDense`).
-/
@[expose] public section

namespace TorchLean

variable {α : Type} [Storage α]

namespace Tape

/-- Read a parent's tensor: a value or detached port reads its node, checking its shape. The
parents of a recorded operator (`Port.Args (fun _ => Nat) (Tensor α ·)`) are a tape node for a
value or detached port and the tensor itself for a frozen, index, Boolean or integer port. A frozen
or detached parent is read detached (`Tensor.detach`), as `Port.Args.values` and
`TypedGraph.GraphM.ResolvedArgs.read` read it, so over dual scalars it carries no tangent. -/
def Arg.read [Context α] (t : Tape (SomeTensor α)) :
    (p : Port) → Port.Slot (fun _ => Nat) (Tensor α ·) (fun _ => Nat) (fun β _ s => Tensor β s) p →
      Result (p.Carrier α)
  | ⟨.value, s⟩, id => requireValue (s := s) t id
  | ⟨.frozen, _⟩, x => pure (Tensor.detach x)
  | ⟨.detached, s⟩, id => Tensor.detach <$> requireValue (s := s) t id
  | ⟨.index _, _⟩, x => pure x
  | ⟨.bool, _⟩, x => pure x
  | ⟨.integer _ _, _⟩, x => pure x

/-- Read every parent, in port order. -/
def Args.read [Context α] (t : Tape (SomeTensor α)) (ps : List Port)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) ps) : Result (Port.Values α ps) :=
  List.TProd.mapM (Arg.read t) ps args

@[simp] theorem Args.read_nil [Context α] (t : Tape (SomeTensor α))
    (args : Port.Args (fun _ => Nat) (Tensor α ·) []) : Args.read t [] args = pure () :=
  rfl

@[simp] theorem Args.read_cons [Context α] (t : Tape (SomeTensor α)) (p : Port) (ps : List Port)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) (p :: ps)) :
    Args.read t (p :: ps) args = (do
      let x ← Arg.read t p args.1
      pure (x, ← Args.read t ps args.2)) :=
  rfl

/-- Whether a parent needs a gradient: a value parent when its node does, and the other ports, a
detached one included, never. -/
def Arg.requiresGrad (t : Tape (SomeTensor α)) :
    (p : Port) → Port.Slot (fun _ => Nat) (Tensor α ·) (fun _ => Nat) (fun β _ s => Tensor β s) p →
      Bool
  | ⟨.value, _⟩, id => (t.getNode? id).any (·.requiresGrad)
  | ⟨.frozen, _⟩, _ => false
  | ⟨.detached, _⟩, _ => false
  | ⟨.index _, _⟩, _ => false
  | ⟨.bool, _⟩, _ => false
  | ⟨.integer _ _, _⟩, _ => false

/-- The flags of the parents: whether each needs a gradient. -/
def Args.flags (t : Tape (SomeTensor α)) (ps : List Port)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) ps) : Port.Flags ps :=
  List.TProd.map (Arg.requiresGrad t) ps args

@[simp] theorem Args.flags_cons (t : Tape (SomeTensor α)) (p : Port) (ps : List Port)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) (p :: ps)) :
    Args.flags t (p :: ps) args = (Arg.requiresGrad t p args.1, Args.flags t ps args.2) :=
  rfl

/-- The contribution a prepared pullback makes to one port, as a tape contribution. -/
def gradContribution? : (p : Port) → Option Nat → p.Grad α → Option (Nat × SomeTensor α)
  | ⟨.value, _⟩, some id, some g => some (id, SomeTensor.ofTensor g)
  | ⟨.value, _⟩, _, _ => none
  | ⟨.frozen, _⟩, _, _ => none
  | ⟨.detached, _⟩, _, _ => none
  | ⟨.index _, _⟩, _, _ => none
  | ⟨.bool, _⟩, _, _ => none
  | ⟨.integer _ _, _⟩, _, _ => none

/-- The contributions of a prepared pullback, one entry per port. -/
def gradContributions : (ps : List Port) → List (Option Nat) → Port.Grads α ps →
    List (Option (Nat × SomeTensor α))
  | [], _, _ => []
  | p :: ps, id :: ids, (g, gs) => gradContribution? p id g :: gradContributions ps ids gs
  | p :: ps, [], (g, gs) => gradContribution? p none g :: gradContributions ps [] gs

/-- The number of value ports. -/
def valuePorts (ps : List Port) : Nat := ps.countP (·.kind == .value)

/-- The output at port `p` as a tape value: the tensor at a value port, `none` at the others. -/
def valueOutputAt? : (p : Port) → p.Carrier α → Option (SomeTensor α)
  | ⟨.value, _⟩, x => some (SomeTensor.ofTensor x)
  | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ | ⟨.index _, _⟩, _ | ⟨.bool, _⟩, _ | ⟨.integer _ _, _⟩, _ =>
      none

/-- The value output as a tape value, if there is one: that of the first port with one
(`valueOutputAt?`). -/
def valueOutput? (ps : List Port) (xs : Port.Values α ps) : Option (SomeTensor α) :=
  (List.TProd.toList valueOutputAt? ps xs).findSome? id

/-- The outputs of a recorded operator from its output values: `id` at the value output and the
value itself at an index, Boolean or integer output. -/
def Outs.ofValues (id : Nat) (ps : List Port) (xs : Port.Values α ps) :
    Port.Outs (fun _ => Nat) ps :=
  List.TProd.map (Port.Slot.map (fun _ => id) (fun _ => ()) (fun _ => ()) (fun x => x)) ps xs

/-- The cotangent at port `p` for an upstream gradient `g` of the value output: `g`, checked
against the shape, at a value port and `Unit` at the other ports. -/
def seedAt (g : SomeTensor α) : (p : Port) → Result (Port.Tangent α p)
  | ⟨.value, s⟩ => requireGrad (τ := s) g
  | ⟨.frozen, _⟩ | ⟨.detached, _⟩ | ⟨.index _, _⟩ | ⟨.bool, _⟩ | ⟨.integer _ _, _⟩ => pure ()

/-- The output cotangents for an upstream gradient of the value output, `seedAt` at each port. -/
def seed (g : SomeTensor α) (ps : List Port) : Result (Port.Tangents α ps) :=
  List.TProd.mapM (β := fun _ => Unit) (fun p _ => seedAt g p) ps (List.TProd.mk ps fun _ => ())

/-- The alias rule of `rule` when it is enabled and its two positions name one node. -/
def aliasOf {ins outs : List Port} (rule : Op.Rule α ins outs) (ids : List (Option Nat)) :
    Option (Op.AliasRule α ins outs rule.forward) :=
  rule.alias?.bind fun r =>
    if r.enabled && (ids[r.first.val]?).join.isSome &&
        (ids[r.first.val]?).join == (ids[r.second.val]?).join then some r else none

/-- The node prepared from `xs` with `flags` and the input position left out of the parents: the
alias rule's node and its second position when `aliasOf` finds it, the rule's node otherwise. -/
def prepared {ins outs : List Port} (rule : Op.Rule α ins outs) (ids : List (Option Nat))
    (xs : Port.Values α ins) (flags : Port.Flags ins) : Op.Prepared α ins outs × Option Nat :=
  match aliasOf rule ids with
  | some r => (r.prepare xs flags, some r.second.val)
  | none => (rule.prepare xs flags, none)

/-- The node that `prepared` returns, after the value-domain check: the alias rule's node checked by
`validate`, the rule's node by its checked entry `check`, which prepares it from the inputs that
`validate` decodes where the rule's check decodes them. -/
def checkedPrepared {ins outs : List Port} (rule : Op.Rule α ins outs) (ids : List (Option Nat))
    (xs : Port.Values α ins) (flags : Port.Flags ins) :
    Result (Op.Prepared α ins outs × Option Nat) :=
  match aliasOf rule ids with
  | some r => rule.validate xs >>= fun _ => pure (r.prepare xs flags, some r.second.val)
  | none => (rule.check xs flags).map fun p => (p, none)

/-- The checked node is the value-domain check, then the node that `prepared` returns. -/
theorem checkedPrepared_eq {ins outs : List Port} (rule : Op.Rule α ins outs)
    (ids : List (Option Nat)) (xs : Port.Values α ins) (flags : Port.Flags ins) :
    checkedPrepared rule ids xs flags =
      (rule.validate xs >>= fun _ => pure (prepared rule ids xs flags)) := by
  unfold checkedPrepared prepared
  split
  · rfl
  · rw [rule.check_eq]
    cases rule.validate xs <;> rfl

/-- The prepared node computes the rule's forward map, with or without the alias rule. -/
theorem prepared_value {ins outs : List Port} (rule : Op.Rule α ins outs)
    (ids : List (Option Nat)) (xs : Port.Values α ins) (flags : Port.Flags ins) :
    (prepared rule ids xs flags).1.value = rule.forward xs := by
  unfold prepared
  split
  · exact Op.AliasRule.prepare_value _ xs flags
  · exact rule.prepare_value xs flags

/-- The tape contributions of the input gradients `gs`, in the rule's order. -/
def emit {ins outs : List Port} (rule : Op.Rule α ins outs) (ids : List (Option Nat))
    (gs : Port.Grads α ins) : Array (Nat × SomeTensor α) :=
  (rule.order.filterMap fun i => ((gradContributions ins ids gs)[i.val]?).join).toArray

/-- The parents of a recorded node: the nodes of the value and detached parents, in port order,
but the one at the left-out position `skip`. -/
def recordedParents (ins : List Port) (ids : List (Option Nat)) (skip : Option Nat) : Array Nat :=
  ((List.finRange ins.length).filterMap fun i =>
    if skip = some i.val then none else (ids[i.val]?).join).toArray

/-- The node of the prepared node `p` with value `y`: it needs a gradient when some input is
flagged, its parents are the value and detached parents but the left-out position, and its backward
checks the upstream gradient and emits the prepared pullback, each contribution at its parent's
position. -/
def recordedNode {ins outs : List Port} (name : String) (rule : Op.Rule α ins outs)
    (ids : List (Option Nat)) (flags : Port.Flags ins) (p : Op.Prepared α ins outs × Option Nat)
    (y : SomeTensor α) : Node (SomeTensor α) where
  name := some name
  value := y
  requiresGrad := (List.finRange ins.length).any fun i => Port.Flags.isSet ins flags i
  parents := recordedParents ins ids p.2
  backward g := do
    let gs ← seed g outs
    pure (positionsIn (recordedParents ins ids p.2) (emit rule ids (p.1.pullback gs)))

/-- Append the node of the prepared node `p` when it has a value output, and return the outputs
with the appended node's id for the value output. -/
def record {ins outs : List Port} (t : Tape (SomeTensor α)) (name : String)
    (rule : Op.Rule α ins outs) (ids : List (Option Nat)) (flags : Port.Flags ins)
    (p : Op.Prepared α ins outs × Option Nat) :
    Result (Tape (SomeTensor α) × Port.Outs (fun _ => Nat) outs) :=
  if valuePorts outs > 1 then throw s!"op: {name} has several value outputs" else
  match valueOutput? outs p.1.value with
  | none => pure (t, Outs.ofValues t.size outs p.1.value)
  | some y =>
    -- The id is the one `addNode` returns, so `t` is not held across the push; where nothing
    -- else holds the tape, the push then extends its nodes array instead of copying it.
    let added := t.addNode (recordedNode name rule ids flags p y)
    pure (added.1, Outs.ofValues added.2 outs p.1.value)

variable [Context α] [Op.Capabilities α]

/-- Record a registered operator on the CPU tape. The first failure is reported, in this order:
the operator-level stages of every checked runner (`Op.checkedRule`), the attributes (`Op.check`)
and whether the scalar has a rule for the operator, then the reads of the parents in port order,
the value domain (`validate`, `checkedPrepared`), and whether the operator has more than one value
output, which the tape cannot store (`record`). The node is prepared with the parents' runtime
flags (`Args.flags`) and needs a gradient when some value-port parent does. -/
def apply {ins outs : List Port} (t : Tape (SomeTensor α)) (name : String) (op : Op ins outs)
    (args : Port.Args (fun _ => Nat) (Tensor α ·) ins) :
    Result (Tape (SomeTensor α) × Port.Outs (fun _ => Nat) outs) := do
  let rule ← op.checkedRule s!"op: {name} has no rule for this scalar"
  let xs ← Args.read t ins args
  let ids := Port.Args.refs id ins args
  let flags := Args.flags t ins args
  record t name rule ids flags (← checkedPrepared rule ids xs flags)

/-- `apply` is the value-domain check, then the record of the node that `prepared` returns. -/
theorem apply_eq_validate {ins outs : List Port} (t : Tape (SomeTensor α)) (name : String)
    (op : Op ins outs) (args : Port.Args (fun _ => Nat) (Tensor α ·) ins) :
    apply t name op args = (do
      let rule ← op.checkedRule s!"op: {name} has no rule for this scalar"
      let xs ← Args.read t ins args
      rule.validate xs
      record t name rule (Port.Args.refs id ins args) (Args.flags t ins args)
        (prepared rule (Port.Args.refs id ins args) xs (Args.flags t ins args))) := by
  simp only [apply, checkedPrepared_eq, bind_assoc, pure_bind]

end Tape

end TorchLean

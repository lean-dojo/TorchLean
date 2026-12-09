/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.Apply
public import TorchLean.NN.TypedGraph.GraphM
public import TorchLean.Tensor.Op.Args
public import TorchLean.Tensor.Op.Need

/-!
# Recording a registered operator in the typed graph

`GraphM.apply op inputVars` records the registered operator `op` (`TorchLean.Op`) on `inputVars` as
one typed graph node through its rule `Op.rule?`, run with the capability record `supported.caps` of
the call site's `Op.Supported` instance. It runs the operator-level stages of every checked runner
(`Op.checkedRule`), the attributes (`Op.check`) and whether the scalar has a rule for `op`, and
checks that the rule has a forward-mode rule (`jvp?`) and that no value output follows the first.
Then it resolves the variables of the value, detached and frozen-reference arguments in port
order (`mkIdx`). The first failure is reported and no node is recorded. Frozen data, index,
Boolean and integer arguments are data of the environment `Δ`.

The node (`opNode`) evaluates the rule's forward map on the inputs that `ResolvedArgs.read` reads,
which detaches the frozen and detached ones (`Tensor.detach`, so over dual scalars they carry no
tangent at any order), keeps its value output and drops the index, Boolean or integer outputs after
it. Its JVP is the rule's `jvp?`, with `Unit` tangents at the detached, frozen, index, Boolean and
integer ports. Its VJP pulls the cotangent back through the rule's node prepared with every input
flagged, or through the alias rule's node when the rule has an enabled alias rule whose two
positions name one variable. It then adds one `Contributions.single` per value input that receives a
contribution, in the rule's `order`, left to right from the first (`Contributions.zero` when there
is none). Its `validate` is the rule's value-domain check, which checked execution runs and
recording skips. Its prepared node reads the input values and keeps the prepared rule in a `Thunk`
that only the value and the pullback force. Checked execution therefore runs `validate` on the
captured inputs before the rule computes anything, and the value and the pullback share one prepared
rule. `apply_run` states the recording, and `opNode_forward`, `opNode_jvp`, `opNode_vjp` and
`opNode_vjp_alias` the node's programs.

`GraphM.applyAll op inputVars` is the outputs of an operator whose only output is a value, the value
output of `apply`, and rejects an operator with an index, Boolean or integer output: that output
depends on the graph's values, which the data of the environment cannot hold.

`GraphM.applyRandom op seed inputVars` draws the next key of the builder's stream under `seed` and
records the random operator `op` (`Op.Random`) at that key.
-/

@[expose] public section

namespace TorchLean
namespace TypedGraph
namespace GraphM

open Tape
open TorchLean (Idx)
open TensorPack (getIdx)

/-- The arguments of an operator in the typed graph: a variable for a value or detached port, data
of the environment for an index, Boolean or integer port, and either for a frozen port. -/
abbrev Args (α Δ : Type) [Storage α] (ps : List Port) : Type :=
  Port.Args Var (Port.FrozenArg Var (Δ → Tensor α ·)) ps (fun β _ s => Δ → Tensor β s)

/-- The arguments of an operator resolved against the context `shapes`: the index of each variable
and the data of the environment. -/
abbrev ResolvedArgs (α Δ : Type) [Storage α] (shapes : List Shape) (ps : List Port) : Type :=
  Port.Args (Idx shapes) (Port.FrozenArg (Idx shapes) (Δ → Tensor α ·)) ps
    (fun β _ s => Δ → Tensor β s)

variable {α Δ : Type} [Storage α]

/-- Resolve the variables of `inputVars` against the context `Γ ++ ss`, in port order: a value,
detached or frozen-reference argument becomes the index of its variable, and data stays. -/
def resolve {Γ : List Shape} (ss : List Shape) (ps : List Port) (args : Args α Δ ps) :
    Result (ResolvedArgs α Δ (Γ ++ ss) ps) :=
  List.TProd.mapM (Port.Slot.mapM (fun x => Var.toIdx ss x)
    (fun | .data x => pure (.data x) | .ref x => do pure (.ref (← Var.toIdx ss x)))
    (fun x => Var.toIdx ss x) (fun x => pure x)) ps args

/-- `resolve` resolves the first argument, then the rest. -/
theorem resolve_cons {Γ : List Shape} (ss : List Shape) (p : Port) (ps : List Port)
    (x : Port.Slot Var (Port.FrozenArg Var (Δ → Tensor α ·)) Var (fun β _ s => Δ → Tensor β s) p)
    (args : Args α Δ ps) :
    resolve (Γ := Γ) ss (p :: ps) (x, args) = (do
      let x ← Port.Slot.mapM (fun x => Var.toIdx ss x)
        (fun | .data x => pure (.data x) | .ref x => do pure (.ref (← Var.toIdx ss x)))
        (fun x => Var.toIdx ss x) (fun x => pure x) p x
      pure (x, ← resolve ss ps args)) :=
  rfl

namespace ResolvedArgs

variable {Frozen : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}

/-- The input values: a value port reads its index of `lookup`, a detached or frozen-reference port
its index detached (`Tensor.detach`), a frozen-data port its data at `d` detached, and the other
ports their data at `d`. So a frozen or detached input is a constant at every order: over dual
scalars it carries no tangent, as the registered forward-mode and reverse rules give it none. -/
def read [Context α] {shapes : List Shape} (lookup : TensorLookup α shapes) (d : Δ)
    (ps : List Port) (xs : ResolvedArgs α Δ shapes ps) : Port.Values α ps :=
  List.TProd.map (Port.Slot.map lookup.read
    (fun | .data x => Tensor.detach (x d) | .ref i => Tensor.detach (lookup.read i))
    (fun i => Tensor.detach (lookup.read i)) (fun x => x d)) ps xs

/-- The input tangents: a value port reads its index of `lookup`, the other ports have `Unit`. -/
def tangents {shapes : List Shape} (lookup : TensorLookup α shapes) (ps : List Port)
    (xs : Port.Args (Idx shapes) Frozen ps Data) : Port.Tangents α ps :=
  List.TProd.map (Port.Slot.map lookup.read (fun _ => ()) (fun _ => ()) (fun _ => ())) ps xs

/-- The context position of each value or detached port, `none` at the other ports, as the tape's
parent ids. -/
def ids {shapes : List Shape} (ps : List Port) (xs : Port.Args (Idx shapes) Frozen ps Data) :
    List (Option Nat) :=
  Port.Args.refs (fun i => i.pos.val) ps xs

/-- The contribution of the gradient `g` at one port: the gradient at the index of a value port
that receives one, `none` at the other ports. -/
def contribution? [Zero α] {shapes : List Shape} :
    (p : Port) → Port.Slot (Idx shapes) Frozen (Idx shapes) Data p → Port.Grad α p →
      Option (Contributions α shapes)
  | ⟨.value, _⟩, i, g => Option.map (Contributions.single i) g
  | ⟨.frozen, _⟩, _, _ => none
  | ⟨.detached, _⟩, _, _ => none
  | ⟨.index _, _⟩, _, _ => none
  | ⟨.bool, _⟩, _, _ => none
  | ⟨.integer _ _, _⟩, _, _ => none

/-- The contribution of each port (`contribution?`), one entry per port. -/
def contributions [Zero α] {shapes : List Shape} (ps : List Port)
    (xs : Port.Args (Idx shapes) Frozen ps Data) (gs : Port.Grads α ps) :
    List (Option (Contributions α shapes)) :=
  List.TProd.toList (fun _ c => c) ps
    (List.TProd.zipWith (δ := fun _ => Option (Contributions α shapes)) contribution? ps xs gs)

/-- The contributions of the input gradients `gs`, in the order `order`, added left to right from
the first, or `Contributions.zero` when no input receives one. -/
def emit [Add α] [Zero α] {shapes : List Shape} {ins : List Port}
    (order : List (Fin ins.length)) (xs : Port.Args (Idx shapes) Frozen ins Data)
    (gs : Port.Grads α ins) : Contributions α shapes :=
  match order.filterMap fun i => ((contributions ins xs gs)[i.val]?).join with
  | [] => Contributions.zero
  | c :: cs => cs.foldl Contributions.add c

end ResolvedArgs

/-- `Unit`, the tangent of a port without a tensor tangent, or `none` at a value port. -/
def unitTangent? : (p : Port) → Option (Port.Tangent α p)
  | ⟨.value, _⟩ => none
  | ⟨.frozen, _⟩ | ⟨.detached, _⟩ | ⟨.index _, _⟩ | ⟨.bool, _⟩ | ⟨.integer _ _, _⟩ => some ()

/-- `Unit` tangents at every port of a list without a value port (`unitTangent?` at each port), or
`none` when the list has one. -/
def unitTangents? (ps : List Port) : Option (Port.Tangents α ps) :=
  List.TProd.mapM (β := fun _ => Unit) (fun p _ => unitTangent? p) ps
    (List.TProd.mk ps fun _ => ())

variable [Context α]

/-- The node of the rule `rule` of an operator with the forward-mode rule `jvp`, on the resolved
arguments `xs`, with `units` the cotangents of the outputs after the value output. -/
def opNode {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (rule : Op.Rule α ins (.value s :: rest))
    (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (units : Port.Tangents α rest) (xs : ResolvedArgs α Δ shapes ins) : NodeData α Δ shapes s :=
  let ids := ResolvedArgs.ids ins xs
  { forward := fun ctx d => (rule.forward (ResolvedArgs.read (.ofPack ctx) d ins xs)).1
    jvp := fun ctx dctx d =>
      (jvp (ResolvedArgs.read (.ofPack ctx) d ins xs)
          (ResolvedArgs.tangents (.ofPack dctx) ins xs)).1
    vjp := fun ctx d g =>
      (ResolvedArgs.emit rule.order xs
        ((Tape.prepared rule ids (ResolvedArgs.read (.ofPack ctx) d ins xs)
            (Port.Flags.all ins)).1.pullback
          (g, units))).dense ()
    validate := fun ctx d => rule.validate (ResolvedArgs.read (.ofPack ctx) d ins xs)
    prepare? := some ⟨fun lookup d =>
        let values := ResolvedArgs.read lookup d ins xs
        let node : Thunk (Op.Prepared α ins (.value s :: rest)) :=
          Thunk.mk fun _ => (Tape.prepared rule ids values (Port.Flags.all ins)).1
        { value := fun _ => node.get.value.1
          vjp := fun g => (ResolvedArgs.emit rule.order xs (node.get.pullback (g, units))).dense ()
          validate := fun _ => rule.validate values
          compact? := some ⟨fun g => ResolvedArgs.emit rule.order xs (node.get.pullback (g, units)),
            fun _ => rfl⟩ },
      fun ctx d => by simp only [Thunk.get, Tape.prepared_value]⟩ }

/-- Record the registered operator `op` on `args` as one node and return its value output. The
first failure is reported, in this order: the attributes (`Op.check`), whether the scalar has a
rule for `op` at the capability record `supported.caps`, whether the rule has a forward-mode rule,
whether a value output follows the first, and the variables, in port order. -/
def apply {Γ : List Shape} {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [supported : Op.Supported α op] (args : Args α Δ ins) : WithData α Δ Γ (Var s) := do
  let rule ← liftM (@Op.checkedRule α _ _ supported.caps _ _ op
    s!"typed GraphM: {(Op.encode ⟨ins, _, op⟩).tag} has no rule for this scalar")
  let some jvp := rule.jvp? |
    throw s!"typed GraphM: {(Op.encode ⟨ins, _, op⟩).tag} has no forward-mode rule"
  let some units := unitTangents? (α := α) rest |
    throw s!"typed GraphM: {(Op.encode ⟨ins, _, op⟩).tag} has several value outputs"
  push fun ss => (resolve (Γ := Γ) ss ins args).map (opNode rule jvp units)

/-- Record the registered operator `op` on `args` and return its outputs, for an operator whose
only output is a value: the value output of `apply`. An operator with an index, Boolean or integer
output is rejected, because that output depends on the graph's values while the data of a typed
graph are functions of the environment `Δ`. -/
def applyAll {Γ : List Shape} {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op] (args : Args α Δ ins) :
    WithData α Δ Γ (Port.Outs Var outs (fun β _ s => Δ → Tensor β s)) :=
  match outs, op, supported with
  | [⟨.value, _⟩], op, supported => (fun v => (v, ())) <$> apply (supported := supported) op args
  | _, op, _ => throw s!"typed GraphM: {(Op.encode ⟨ins, _, op⟩).tag} has an output other than \
      its value, which a typed graph does not return"

/-- Record the random operator `op` at the next key of the builder's stream under `seed`. -/
def applyRandom {Γ : List Shape} {ins : List Port} {s : Shape} (op : Op.Random ins [.value s])
    (seed : Nat) (args : Args α Δ ins) : WithData α Δ Γ (Var s) := do
  let key ← nextRandomKey seed
  apply (op.at key) args

/-- If the attributes pass `Op.check`, the scalar has a rule with a forward-mode rule, no value
output follows the first and the variables resolve, then `apply` pushes `opNode` on the state and
returns the variable at its position. -/
theorem apply_run {Γ : List Shape} {ins rest : List Port} {s : Shape}
    (op : Op ins (.value s :: rest)) [supported : Op.Supported α op] (args : Args α Δ ins)
    (st : StateWith α Δ Γ) {rule : Op.Rule α ins (.value s :: rest)}
    {jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest)}
    {units : Port.Tangents α rest} {xs : ResolvedArgs α Δ (Γ ++ st.nodeShapes) ins}
    (hcheck : op.check = .ok ())
    (hspec : @Op.rule? α _ _ supported.caps _ _ op = some rule)
    (hjvp : rule.jvp? = some jvp)
    (hunits : unitTangents? (α := α) rest = some units)
    (hargs : resolve (Γ := Γ) st.nodeShapes ins args = .ok xs) :
    (apply (Γ := Γ) op args).run st =
      .ok (⟨Γ.length + st.nodeShapes.length⟩,
        { nodeShapes := st.nodeShapes ++ [s]
          data := .snoc st.data (opNode rule jvp units xs)
          randomCounter := st.randomCounter }) := by
  obtain ⟨ss, g, counter⟩ := st
  simp only [apply, Op.checkedRule, hcheck, hspec, hjvp, hunits, push, liftM, monadLift,
    MonadLift.monadLift,
    StateT.run, bind, StateT.bind, MonadState.get, getThe, MonadStateOf.get, StateT.get, modify,
    modifyGet, MonadStateOf.modifyGet, StateT.modifyGet, pure, StateT.pure, StateT.lift,
    Except.bind, Except.pure]
  simp only [hargs, Except.map]

/-- If the attributes pass `Op.check`, the scalar has a rule with a forward-mode rule and no value
output follows the first, `apply` is the push of `opNode` on the resolved arguments. -/
theorem apply_eq_push {Γ : List Shape} {ins rest : List Port} {s : Shape}
    (op : Op ins (.value s :: rest)) [supported : Op.Supported α op] (args : Args α Δ ins)
    {rule : Op.Rule α ins (.value s :: rest)}
    {jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest)}
    {units : Port.Tangents α rest} (hcheck : op.check = .ok ())
    (hspec : @Op.rule? α _ _ supported.caps _ _ op = some rule) (hjvp : rule.jvp? = some jvp)
    (hunits : unitTangents? (α := α) rest = some units) :
    apply (Γ := Γ) op args =
      push fun ss => (resolve (Γ := Γ) ss ins args).map (opNode rule jvp units) := by
  funext st
  simp only [apply, Op.checkedRule, hcheck, hspec, hjvp, hunits, liftM, monadLift,
    MonadLift.monadLift, bind, StateT.bind, StateT.lift, Except.bind, pure, Except.pure]

/-- The forward map of `opNode`: the value output of the rule's forward map on the input values. -/
theorem opNode_forward {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (rule : Op.Rule α ins (.value s :: rest))
    (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (units : Port.Tangents α rest) (xs : ResolvedArgs α Δ shapes ins)
    (ctx : TensorPack α shapes) (d : Δ) :
    (opNode rule jvp units xs).forward ctx d =
      (rule.forward (ResolvedArgs.read (.ofPack ctx) d ins xs)).1 :=
  rfl

/-- The JVP of `opNode`: the value output of the forward-mode rule on the input values and the
input tangents. -/
theorem opNode_jvp {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (rule : Op.Rule α ins (.value s :: rest))
    (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (units : Port.Tangents α rest) (xs : ResolvedArgs α Δ shapes ins)
    (ctx dctx : TensorPack α shapes)
    (d : Δ) :
    (opNode rule jvp units xs).jvp ctx dctx d =
      (jvp (ResolvedArgs.read (.ofPack ctx) d ins xs)
          (ResolvedArgs.tangents (.ofPack dctx) ins xs)).1 :=
  rfl

/-- The VJP of `opNode` where no alias rule applies: the rule's dense pullback of the cotangent
`(g, units)`, one contribution per value input, in the rule's order. -/
theorem opNode_vjp {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (rule : Op.Rule α ins (.value s :: rest))
    (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (units : Port.Tangents α rest) (xs : ResolvedArgs α Δ shapes ins)
    (halias : Tape.aliasOf rule (ResolvedArgs.ids ins xs) = none) (ctx : TensorPack α shapes)
    (d : Δ) (g : Tensor α s) :
    (opNode rule jvp units xs).vjp ctx d g =
      (ResolvedArgs.emit rule.order xs (Port.Tangents.select ins (Port.Flags.all ins)
        (rule.backward (ResolvedArgs.read (.ofPack ctx) d ins xs) (g, units)))).dense () := by
  simp only [opNode, Tape.prepared, halias]
  rw [rule.prepare_eq _ _ (g, units)]

/-- The VJP of `opNode` where the alias rule `r` applies: the pullback of the alias rule's node
prepared with every input flagged, in the rule's order. -/
theorem opNode_vjp_alias {shapes : List Shape} {ins rest : List Port} {s : Shape}
    (rule : Op.Rule α ins (.value s :: rest))
    (jvp : Port.Values α ins → Port.Tangents α ins → Port.Tangents α (.value s :: rest))
    (units : Port.Tangents α rest) (xs : ResolvedArgs α Δ shapes ins)
    {r : Op.AliasRule α ins (.value s :: rest) rule.forward}
    (halias : Tape.aliasOf rule (ResolvedArgs.ids ins xs) = some r) (ctx : TensorPack α shapes)
    (d : Δ) (g : Tensor α s) :
    (opNode rule jvp units xs).vjp ctx d g =
      (ResolvedArgs.emit rule.order xs
        ((r.prepare (ResolvedArgs.read (.ofPack ctx) d ins xs) (Port.Flags.all ins)).pullback
          (g, units))).dense () := by
  simp only [opNode, Tape.prepared, halias]

end GraphM
end TypedGraph
end TorchLean

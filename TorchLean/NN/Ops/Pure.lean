/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Ops
public import TorchLean.Tensor.Op.Run
public import TorchLean.Tensor.Op.Table
public import TorchLean.Tensor.Random

/-!
# The pure interpreter

`Ops Id α` reads every reference as a tensor and runs a registered operator by its rule `Op.rule?`,
returning every output of the rule. It is a total denotation of a model whose parameters and buffer
values are passed in. It differs from the checked interpreters (the eager tape, the typed graph, the
verifier recorder) in three ways. It runs neither the attribute check `Op.check` nor the
value-domain check of the rule, and it updates no buffers. Where no rule is available (a `custom`
node, an integer true division or a Boolean scatter other than a replacement), it returns zeros
(`Ops.noRuleOutputs`), an arbitrary totalization: such an operator has no index output, so zeros
exist at every output (`Ops.noIndex_of_rule?_eq_none`).

`applyRandom` uses one fixed key on every call, the first key of the stream under its seed, as
`Id` keeps no stream. Every random call under one seed therefore gets the same key, the one a fresh
eager session uses for its first random operation.

`Ops (Except String) α` is the checked pure interpreter, under which `nn.Sequential.functionalCall`
runs. It takes the same references and keys, and runs an operator in the stages of every
checked runner (`Ops.checkedApplyAll`): the attributes, the rule, then the rule's value-domain
check. Where the total denotation returns zeros or reads an argument outside the rule's domain, it
fails, as the eager CPU tape does, and where an operation succeeds it returns the denotation's
outputs (`Ops.checkedApplyAll_eq_ok`).
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- Zeros at the ports `ps`, `false` at a Boolean port, for ports none of which is an index port
(an index below a zero bound has no default). -/
def Ops.noRuleOutputs : (ps : List Port) → (∀ p ∈ ps, ∀ bounds, p.kind ≠ .index bounds) →
    Port.Values α ps
  | [], _ => ()
  | ⟨.value, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.frozen, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.detached, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.index bounds, _⟩ :: _, h => absurd rfl (h _ (.head _) bounds)
  | ⟨.bool, s⟩ :: ps, h => (Tensor.full s false, noRuleOutputs ps fun p hp => h p (.tail _ hp))
  | ⟨.integer _ _, s⟩ :: ps, h => (Tensor.full s 0, noRuleOutputs ps fun p hp => h p (.tail _ hp))

/-- An operator with no rule under the capability record of `supported` has no index output: it is
a `custom` node, an integer true division or a Boolean scatter (`Op.isRuleAdmissible`,
`Op.isSome_rule?_iff`). -/
theorem Ops.noIndex_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op] (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds := by
  have hr : op.isRuleAdmissible = false := by
    cases hr : op.isRuleAdmissible
    · rfl
    · have := (Op.isSome_rule?_iff supported.caps op).2 ⟨hr, supported.available⟩
      rw [h] at this
      cases this
  clear h
  cases op <;> first
    | (cases hr; done)
    | (intro p hp bounds hk
       simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
       subst hp
       revert hk
       (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›) <;> intro hk <;> cases hk)

/-- The outputs of `rule` on `xs`, or zeros (`Ops.noRuleOutputs`) when there is no rule, where
`noIndex` gives the operator no index output. The type of `noIndex` depends on `rule`, so `simp`
cannot rewrite the rule inside it: `Ops.ruleOutputs_of_eq_some` and `Ops.ruleOutputs_of_eq_none`
state the two cases, and `dsimp` rewrites the rule by a theorem proved by `rfl`. -/
def Ops.ruleOutputs {ins outs : List Port} : (rule : Option (Op.Rule α ins outs)) →
    (rule = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds) → Port.Values α ins →
    Port.Values α outs
  | some rule, _, xs => rule.forward xs
  | none, noIndex, _ => Ops.noRuleOutputs outs (noIndex rfl)

/-- At a rule, `Ops.ruleOutputs` is its forward map. -/
theorem Ops.ruleOutputs_of_eq_some {ins outs : List Port} {r : Option (Op.Rule α ins outs)}
    {rule : Op.Rule α ins outs} (h : r = some rule)
    (noIndex : r = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds)
    (xs : Port.Values α ins) : Ops.ruleOutputs r noIndex xs = rule.forward xs := by
  subst h
  rfl

/-- Without a rule, `Ops.ruleOutputs` is zeros. -/
theorem Ops.ruleOutputs_of_eq_none {ins outs : List Port} {r : Option (Op.Rule α ins outs)}
    (h : r = none) (noIndex : r = none → ∀ p ∈ outs, ∀ bounds, p.kind ≠ .index bounds)
    (xs : Port.Values α ins) :
    Ops.ruleOutputs r noIndex xs = Ops.noRuleOutputs outs (noIndex h) := by
  subst h
  rfl

/-- The outputs of the rule of `op` at the capability record of `supported` on `args`, or zeros
(`Ops.noRuleOutputs`) when no rule is available. The zeros are an arbitrary totalization,
unrelated to what a custom node computes.

It is compiled once, over any scalar and capability record. Specializing it at a call site with a
concrete op and scalar compiles the whole rule table `Op.rule?` there (8 to 90 s per call site in
the compiler's specialize pass), so pure evaluations at `Float` or binary128 call this generic
version instead. -/
@[noinline, nospecialize]
def Ops.pureApplyAll {ins outs : List Port} (op : Op ins outs) [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins) :
    Port.Values α outs :=
  Ops.ruleOutputs (@Op.rule? α _ _ supported.caps _ _ op) (Ops.noIndex_of_rule?_eq_none op)
    (args.values ins)

/-- Where `op` has the rule `rule` under the capability record of `supported`, the pure outputs are
the rule's forward map on the argument values. -/
theorem Ops.pureApplyAll_of_rule?_eq_some {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    {rule : Op.Rule α ins outs} (h : @Op.rule? α _ _ supported.caps _ _ op = some rule) :
    Ops.pureApplyAll op args = rule.forward (args.values ins) :=
  Ops.ruleOutputs_of_eq_some h _ _

/-- Where `op` has no rule under the capability record of `supported`, the pure outputs are
zeros. -/
theorem Ops.pureApplyAll_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    Ops.pureApplyAll op args = Ops.noRuleOutputs outs (Ops.noIndex_of_rule?_eq_none op h) :=
  Ops.ruleOutputs_of_eq_none h _ _

/-- The outputs of the registered operator `op` on `args` under the checked pure interpreter, in the
stages of every checked runner (`Op.checkedRule`): the attributes (`Op.check`) and the rule at the
capability record of `supported`, then the rule's value-domain check (`validate`) and its forward
map. It is compiled once, as `Ops.pureApplyAll` is. -/
@[noinline, nospecialize]
def Ops.checkedApplyAll {ins outs : List Port} (op : Op ins outs) [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins) :
    Except String (Port.Values α outs) := do
  let rule ← @Op.checkedRule α _ _ supported.caps _ _ op
    s!"pure call: {op.tag} has no rule for this scalar"
  rule.validate (args.values ins)
  pure (rule.forward (args.values ins))

/-- A checked call that succeeds returns the outputs of the total denotation. -/
theorem Ops.checkedApplyAll_eq_ok {ins outs : List Port} {op : Op ins outs}
    [supported : Op.Supported α op]
    {args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins}
    {ys : Port.Values α outs} (h : Ops.checkedApplyAll op args = .ok ys) :
    ys = Ops.pureApplyAll op args := by
  unfold Ops.checkedApplyAll at h
  cases hc : op.check with
  | error e =>
    rw [@Op.checkedRule_of_check_eq_error α _ _ supported.caps _ _ _ _ _ hc] at h
    cases h
  | ok u =>
    cases hr : @Op.rule? α _ _ supported.caps _ _ op with
    | none =>
      rw [@Op.checkedRule_of_rule?_eq_none α _ _ supported.caps _ _ _ _ hc hr] at h
      cases h
    | some rule =>
      rw [@Op.checkedRule_of_rule?_eq_some α _ _ supported.caps _ _ _ _ _ hc hr] at h
      rw [Ops.pureApplyAll_of_rule?_eq_some op args hr]
      cases hv : rule.validate (args.values ins) with
      | error e => simp [hv, bind, Except.bind] at h
      | ok v => simpa [hv, bind, Except.bind, pure, Except.pure] using h.symm

/-- Where the attributes pass and `op` has no rule under the capability record of `supported`, the
checked call fails, whatever its arguments: a `custom` node, whose program only a graph stores, is
rejected here. -/
theorem Ops.checkedApplyAll_of_rule?_eq_none {ins outs : List Port} (op : Op ins outs)
    [supported : Op.Supported α op]
    (args : Port.Args (Tensor α ·) (Port.FrozenArg (Tensor α ·) (Tensor α ·)) ins)
    (hc : op.check = .ok ()) (h : @Op.rule? α _ _ supported.caps _ _ op = none) :
    Ops.checkedApplyAll op args =
      .error s!"pure call: {(Op.encode ⟨ins, outs, op⟩).tag} has no rule for this scalar" := by
  unfold Ops.checkedApplyAll
  rw [@Op.checkedRule_of_rule?_eq_none α _ _ supported.caps _ _ _ _ hc h, Op.encode_tag]
  rfl

/-- Output values as the outputs of the pure interpreter, `Unit` at a frozen or detached port. -/
def Port.Values.outs (ps : List Port) (xs : Port.Values α ps) : Port.Outs (Tensor α ·) ps :=
  List.TProd.map (Port.Slot.map (fun x => x) (fun _ => ()) (fun _ => ()) (fun x => x)) ps xs

/-- The pure interpreter: references are tensors, `applyAll` is `Ops.pureApplyAll` (zeros where no
rule is available) with `Unit` at a frozen or detached output, and `applyRandom` uses the first key
under its seed on every call. -/
instance : Ops Id α where
  Ref := fun s => Tensor α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  const := fun t => pure t
  observe := fun x => pure (Tensor.item x)
  applyAll := fun {_ outs} op [_supported : Op.Supported α op] args =>
    pure (Port.Values.outs outs (Ops.pureApplyAll op args))
  applyRandom := fun {_ _} op seed args =>
    pure (Ops.pureApplyAll (op.at (Random.keyOf seed 0)) args).1
  fail := fun _ => pure ()

/-- The checked pure interpreter: the references and keys of `Ops Id α`, with `applyAll` and
`applyRandom` through `Ops.checkedApplyAll`, which fails at an operator with no rule or an argument
outside the rule's domain. -/
instance : Ops (Except String) α where
  Ref := fun s => Tensor α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  const := fun t => pure t
  observe := fun x => pure (Tensor.item x)
  applyAll := fun {_ outs} op [_supported : Op.Supported α op] args =>
    Port.Values.outs outs <$> Ops.checkedApplyAll op args
  applyRandom := fun {_ _} op seed args =>
    (·.1) <$> Ops.checkedApplyAll (op.at (Random.keyOf seed 0)) args
  fail := fun message => throw message

end TorchLean

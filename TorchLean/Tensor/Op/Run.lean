/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Rule

/-!
# Checked invocation of registered operators on erased values

An erased value is a port with a tensor it carries, `ErasedValue α`. `Op.invoke` runs one registered
operator on erased inputs, checked in stages, and reports the first failure. Every checked runner of
the operator table starts with the operator-level stages of `Op.checkedRule`: the attribute check
(`Op.check`) and then the scalar's rule (`Op.rule?`). Only then does it read an input, so an
operator with bad attributes or without a rule fails alike on every input. The runners are
`Op.invoke`, `Op.pullback`, `Tape.apply`, `TypedGraph.GraphM.apply`, the checked pure interpreter's
`Ops.checkedApplyAll` and the program machine's `IR.Program.runOp`, each reporting a missing rule
with its own message. `Op.invoke` then reads each input against its port (`Port.read`: element kind
and shape, or a value where a frozen or detached input is expected), and then come the value-domain
check (`validate`) and the prepared node, whose values are the outputs, an index output among them.
`Op.invoke_of_check_eq_error`, `Op.invoke_of_rule?_eq_none` and `Op.invoke_of_inputs_eq_error` state
the first three failures, `Op.invoke_eq_ok` splits a successful invocation into the stages, and
`Op.invoke_congr` gives the same successful outputs on two inputs whose reads at the input ports
succeed with the same values. A graph of registered operators is an `IR.Graph`, run by
`IR.Graph.run`.

`Op.pullback` runs the dense pullback of one operator's rule on erased inputs and cotangents,
checked in the stages of an invocation with the cotangents read before the value-domain check: the
reverse-mode step of a typed program (`IR.Program.Step.pullback`), by which an imported backward
operator (PyTorch's `convolution_backward`) is the pullback of its forward operator.
-/

@[expose] public section

namespace TorchLean

variable {α : Type} [Storage α]

/-- A port with a tensor it carries. -/
abbrev ErasedValue (α : Type) [Storage α] := Σ p : Port, p.Carrier α

/-- A value at a port of the scalar shape is the scalar tensor of its item. -/
theorem Op.value_eq_scalar {t : Shape} (y : Tensor α t) (h : t = .scalar) :
    (⟨.value t, y⟩ : ErasedValue α) = ⟨.value .scalar,
      Tensor.scalar (Tensor.item (Tensor.castShape y h))⟩ := by
  subst h
  simp

/-- The tensor of an erased value as the tensor of port `p`: the same port, or a value where `p` is
frozen or detached at the same shape. -/
def Port.read : (p : Port) → ErasedValue α → Except String (p.Carrier α)
  | ⟨.frozen, s⟩, ⟨⟨.value, t⟩, x⟩ =>
      if h : t = s then pure (h ▸ x) else throw s!"op: an input of shape {t} where {s} is expected"
  | ⟨.detached, s⟩, ⟨⟨.value, t⟩, x⟩ =>
      if h : t = s then pure (h ▸ x) else throw s!"op: an input of shape {t} where {s} is expected"
  | p, ⟨q, x⟩ =>
      if h : q = p then pure
          (h ▸ x) else throw s!"op: an input of port {repr q} where {repr p} is expected"

namespace Port.Values

/-- The values of `ports` from erased values, one each, checked against their ports. -/
def ofErased : (ports : List Port) → List (ErasedValue α) → Except String (Port.Values α ports)
  | [], [] => pure ()
  | p :: ports, v :: vs => do
      let x ← p.read v
      pure (x, ← ofErased ports vs)
  | _, _ => throw "op: wrong number of inputs"

/-- The erased values of `ports`. -/
def toErased : (ports : List Port) → Port.Values α ports → List (ErasedValue α)
  | [], _ => []
  | p :: ports, (x, xs) => ⟨p, x⟩ :: toErased ports xs

end Port.Values

/-- The cotangent of port `p` from erased values: at a value port their sum, the first one plus
each later one in order, each read at the port, and zero where there are none; at a frozen,
detached, index, Boolean or integer port, whose cotangent is `Unit`, the values are not read. -/
def Port.cotangent [Context α] : (p : Port) → List (ErasedValue α) → Except String (p.Tangent α)
  | ⟨.value, s⟩, vs => do
      match ← vs.mapM (Port.read ⟨.value, s⟩) with
      | [] => pure (Tensor.full s 0)
      | g :: gs => pure (gs.foldl (· + ·) g)
  | ⟨.frozen, _⟩, _ => pure ()
  | ⟨.detached, _⟩, _ => pure ()
  | ⟨.index _, _⟩, _ => pure ()
  | ⟨.bool, _⟩, _ => pure ()
  | ⟨.integer _ _, _⟩, _ => pure ()

/-- A cotangent of port `p` as an erased value at the value port of `p`'s shape: the tensor at a
value port, and zero at a frozen, detached, index, Boolean or integer port, which receives none. -/
def Port.cotangentValue [Context α] : (p : Port) → p.Tangent α → ErasedValue α
  | ⟨.value, s⟩, g => ⟨.value s, g⟩
  | ⟨.frozen, s⟩, _ | ⟨.detached, s⟩, _ | ⟨.index _, s⟩, _ | ⟨.bool, s⟩, _
  | ⟨.integer _ _, s⟩, _ => ⟨.value s, Tensor.full s 0⟩

namespace Port.Tangents

/-- The cotangents of `ports` from one list of erased values per port (`Port.cotangent`), where
the lists of the last ports may be left out: their cotangents are zero. -/
def ofErased [Context α] :
    (ports : List Port) → List (List (ErasedValue α)) → Except String (Port.Tangents α ports)
  | [], [] => pure ()
  | p :: ports, [] => do pure (← p.cotangent [], ← ofErased ports [])
  | p :: ports, vs :: rest => do pure (← p.cotangent vs, ← ofErased ports rest)
  | [], _ :: _ => throw "op: more cotangents than outputs"

/-- The erased values of the cotangents of `ports` (`Port.cotangentValue`). -/
def toErased [Context α] : (ports : List Port) → Port.Tangents α ports → List (ErasedValue α)
  | [], _ => []
  | p :: ports, (g, gs) => p.cotangentValue g :: toErased ports gs

end Port.Tangents

variable [Context α] [Op.Capabilities α]

/-- The operator-level stages of every checked runner, which come before any input is read: the
attribute check (`Op.check`), then the scalar's rule (`Op.rule?`), failing with `missing` where
the scalar has none. -/
def Op.checkedRule {ins outs : List Port} (op : Op ins outs) (missing : String) :
    Except String (Op.Rule α ins outs) := do
  op.check
  let some rule := op.rule? (α := α) | throw missing
  pure rule

/-- `Op.checkedRule` fails with the attribute check's error. -/
theorem Op.checkedRule_of_check_eq_error {ins outs : List Port} {op : Op ins outs} {e : String}
    {missing : String} (hc : op.check = .error e) :
    op.checkedRule (α := α) missing = .error e := by
  unfold Op.checkedRule
  rw [hc]
  rfl

/-- `Op.checkedRule` fails with `missing` where the attributes pass and the scalar has no rule. -/
theorem Op.checkedRule_of_rule?_eq_none {ins outs : List Port} {op : Op ins outs}
    {missing : String} (hc : op.check = .ok ()) (hs : op.rule? (α := α) = none) :
    op.checkedRule (α := α) missing = .error missing := by
  unfold Op.checkedRule
  rw [hc, hs]
  rfl

/-- `Op.checkedRule` returns the rule where the attributes pass and the scalar has one. -/
theorem Op.checkedRule_of_rule?_eq_some {ins outs : List Port} {op : Op ins outs}
    {rule : Op.Rule α ins outs} {missing : String} (hc : op.check = .ok ())
    (hs : op.rule? (α := α) = some rule) : op.checkedRule missing = .ok rule := by
  unfold Op.checkedRule
  rw [hc, hs]
  rfl

/-- The error of `Op.invoke` and `Op.pullback` where the scalar has no rule for the operator. -/
def Op.noRule : String :=
  "op: no rule (the scalar lacks a capability the operator reads, a custom node runs the \
    checked program its graph stores, and a bitcast whose scalar words do not have its width, an \
    integer true division and a Boolean scatter other than a replacement have none)"

/-- One registered operator on erased inputs, checked in stages: the operator-level stages of
`Op.checkedRule`, its attributes (`Op.check`) and the scalar's rule (`Op.rule?`), then the computed
inputs, each input against its port, the rule's value-domain check (`validate`) and the prepared
node, whose values are the outputs. An attribute error and a missing rule take precedence over an
error in `inputs`, which arrives already computed. -/
def Op.invoke {ins outs : List Port} (op : Op ins outs)
    (inputs : Except String (List (ErasedValue α))) : Except String (List (ErasedValue α)) := do
  let rule ← op.checkedRule Op.noRule
  let xs ← Port.Values.ofErased ins (← inputs)
  let prepared ← rule.check xs (Port.Flags.all ins)
  pure (Port.Values.toErased outs prepared.value)

/-- An invocation fails with the attribute check's error, whatever its inputs. -/
theorem Op.invoke_of_check_eq_error {ins outs : List Port} {op : Op ins outs} {e : String}
    (hc : op.check = .error e) (inputs : Except String (List (ErasedValue α))) :
    op.invoke inputs = .error e := by
  unfold Op.invoke
  rw [Op.checkedRule_of_check_eq_error hc]
  rfl

/-- An invocation of an operator whose attributes pass fails with `Op.noRule` where the
scalar has no rule, whatever its inputs. -/
theorem Op.invoke_of_rule?_eq_none {ins outs : List Port} {op : Op ins outs}
    (hc : op.check = .ok ()) (hs : op.rule? (α := α) = none)
    (inputs : Except String (List (ErasedValue α))) :
    op.invoke inputs = .error Op.noRule := by
  unfold Op.invoke
  rw [Op.checkedRule_of_rule?_eq_none hc hs]
  rfl

/-- An invocation whose attributes pass and whose scalar has a rule fails with the error of its
inputs. -/
theorem Op.invoke_of_inputs_eq_error {ins outs : List Port} {op : Op ins outs}
    {rule : Op.Rule α ins outs} {e : String} (hc : op.check = .ok ())
    (hs : op.rule? (α := α) = some rule) : op.invoke (α := α) (.error e) = .error e := by
  unfold Op.invoke
  rw [Op.checkedRule_of_rule?_eq_some hc hs]
  rfl

/-- The cotangents of the inputs of one registered operator, from its erased inputs and a list of
erased values per output, empty where the lists run out: at a value output their sum is its
cotangent, zero for an empty list, and a list past the last output is an error. The stages run in
this order, and the first that fails gives the error: the attribute check and the scalar's rule
(`Op.checkedRule`), the inputs read at their ports, the cotangents of the value outputs read at
their ports (`Port.Tangents.ofErased`), the rule's value-domain check (`validate`), then the dense
pullback of the rule (`backward`), one value per input at its shape, zero at a frozen, detached,
index, Boolean or integer input. The list of a frozen, detached, index, Boolean or integer output
is not read (`Port.cotangent`), so a value of the wrong shape there is no error. -/
def Op.pullback {ins outs : List Port} (op : Op ins outs) (inputs : List (ErasedValue α))
    (cotangents : List (List (ErasedValue α))) : Except String (List (ErasedValue α)) := do
  let rule ← op.checkedRule Op.noRule
  let xs ← Port.Values.ofErased ins inputs
  let gs ← Port.Tangents.ofErased outs cotangents
  rule.validate xs
  pure (Port.Tangents.toErased ins (rule.backward xs gs))

/-- A successful invocation passed the attribute check, found a rule, read its inputs at its ports
and had them accepted by the rule's value-domain check, and returns that rule's forward values. -/
theorem Op.invoke_eq_ok {ins outs : List Port} {op : Op ins outs}
    {inputs : Except String (List (ErasedValue α))} {outputs : List (ErasedValue α)}
    (h : op.invoke inputs = .ok outputs) :
    ∃ values xs rule, op.check = .ok () ∧ inputs = .ok values ∧
      Port.Values.ofErased ins values = .ok xs ∧ op.rule? = some rule ∧ rule.validate xs = .ok () ∧
      outputs = Port.Values.toErased outs (rule.forward xs) := by
  cases hc : op.check with
  | error e => rw [Op.invoke_of_check_eq_error hc] at h; cases h
  | ok u =>
    cases u
    cases hs : op.rule? (α := α) with
    | none => rw [Op.invoke_of_rule?_eq_none hc hs] at h; cases h
    | some rule =>
      unfold Op.invoke at h
      rw [Op.checkedRule_of_rule?_eq_some hc hs] at h
      cases hi : inputs with
      | error e => simp [hi, bind, Except.bind] at h
      | ok values =>
        cases hx : Port.Values.ofErased ins values with
        | error e => simp [hi, hx, bind, Except.bind] at h
        | ok xs =>
          cases hv : rule.validate xs with
          | error e => simp [hi, hx, hv, Op.Rule.check_eq, bind, Except.bind] at h
          | ok v =>
            simp only [hi, hx, hv, Op.Rule.check_eq, bind, Except.bind, pure,
              Except.pure, Except.ok.injEq] at h
            cases v
            exact ⟨values, xs, rule, rfl, rfl, hx, rfl, hv, by rw [← h, rule.prepare_value]⟩

/-- When reading two inputs at the operator's input ports succeeds with the same values, an
invocation succeeds with given outputs on one input exactly when it does on the other. -/
theorem Op.invoke_congr {ins outs : List Port} (op : Op ins outs)
    {inputs₁ inputs₂ : Except String (List (ErasedValue α))}
    (h : ∀ xs, (inputs₁ >>= Port.Values.ofErased ins) = .ok xs ↔
      (inputs₂ >>= Port.Values.ofErased ins) = .ok xs)
    {outputs : List (ErasedValue α)} :
    op.invoke inputs₁ = .ok outputs ↔ op.invoke inputs₂ = .ok outputs := by
  have half : ∀ {i₁ i₂ : Except String (List (ErasedValue α))},
      (∀ xs, (i₁ >>= Port.Values.ofErased ins) = .ok xs →
          (i₂ >>= Port.Values.ofErased ins) = .ok xs) →
      op.invoke i₁ = .ok outputs → op.invoke i₂ = .ok outputs := by
    intro i₁ i₂ h₁₂ hi
    obtain ⟨values, xs, rule, hc, rfl, hx, hs, hv, rfl⟩ := Op.invoke_eq_ok hi
    have h₂ := h₁₂ xs (by simp [bind, Except.bind, hx])
    cases i₂ with
    | error e => simp [bind, Except.bind] at h₂
    | ok values₂ =>
      simp only [bind, Except.bind] at h₂
      simp only [Op.invoke, Op.checkedRule_of_rule?_eq_some hc hs, h₂, hv, Op.Rule.check_eq, bind,
        Except.bind, pure, Except.pure, rule.prepare_value]
  exact ⟨half fun xs => (h xs).1, half fun xs => (h xs).2⟩

end TorchLean

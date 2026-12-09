/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Port

/-!
# The executable rule of a registered operator

`Op.Rule α ins outs` is what the CPU eager tape (`Tape.apply`), the typed-graph recorder (`GraphM`)
and `Op.invoke`, which the operator-IR evaluator uses, run for one operator: the forward map from
the values of the input ports to the values of the output ports, the dense pullback that returns a
gradient for every value input, and a prepared node that a recorder builds once per node from the
inputs and the runtime flags saying which inputs need a gradient. A CUDA session records
`LibTorch.OpKernel.ofOp op` instead, related to the rule only by its `KernelContract`, which tests
check and no proof covers. A custom IR node runs the checked program its graph stores.

The eager CPU recorder `Tape.apply` prepares the node through `Tape.checkedPrepared` (`validate`
and then the alias rule's `prepare` when it is enabled and two input positions are the same node,
`check` otherwise), and never runs `forward`: the prepared node holds the output values and a
pullback that share the intermediate values saved while computing them (the weights of
`attentionFromScores`, the output of `logSoftmax`), so they are computed once. `check`, which by
its law `check_eq` is `validate` and then `prepare`, is also the entry of the evaluator `Op.invoke`
and of the storage forward; `decodeIndex`'s builds the node from the index tuples its check
decodes, so they are decoded once. `forward` and `backward` are the denotation. The pullback
returns only the contributions of active inputs. `prepare_value` and `prepare_eq` state that the
prepared values are the forward values and that the pullback returns the dense pullback's gradient
at each active value input and nothing at the others (the compact refinement of the dense
pullback). A frozen, detached, index, Boolean or integer input never receives a contribution.

`order` is the order in which a recorder emits the contributions of a node, a permutation of the
input positions. It is the port order for every operator except the fused multi-head attention,
which sends its input's gradient first. The reverse sweep adds contributions in the order it
receives them, which matters when two inputs are the same node.

`validate` is the value-domain check a recorder runs before recording. The attributes' types (and
the wire decoder) check what a type can say, `Op.check` checks the rest (a pooling window) before
any input is read, and a recorder checks parent ports when it reads them. `alias?` is the rule for
two inputs that are the same node, by node identity, when its scalar supports it. The recorder then
uses its prepared node, whose value is the forward value and whose pullback is the operator's
policy for one parent at two positions. Prepared with some flags, that node sends what the node
prepared with every input flagged sends, to the inputs whose flag is set (its `prepare_eq`).
`jvp?` is the forward-mode rule where one is registered. An operator without one has no forward
mode, and no zero default stands in for it.

Two flags say what a rule is meant to be, for the coverage check of `scripts/checks/Library.lean`,
which reads them from the rules of the table. `surrogate` holds where the backward is a rule the
operator chooses and not the derivative of its forward, as the straight-through estimator's: the
check asks no derivative certificate of its gradients. `numerical` is `false` for a rule that
reinterprets bit representations, as every arm of `bitcast` does, the identity included where both
sides are the same type: such a rule concerns the encoding and not the numbers encoded, so no
rounding-error bound describes it, and the check requires no analyzed route at the configured
scalar for it. An operator that rounds nothing, such as `neg`, keeps `numerical`, and its routes
are analyzed like those of any other.

Separate theorems state the correctness of a rule: the algebraic, analytic and convention
certificates, which the `op_cert` attribute attaches to the operator.

In PyTorch's terms (Extending PyTorch, PyTorch 2.8 docs), a prepared node is a
`torch.autograd.Function` after its forward: the values its pullback shares are what
`ctx.save_for_backward` keeps, the flags play the part of `ctx.needs_input_grad`, and a value input
whose flag is unset gets `none`, as `backward` may return `None` for an input that needs no
gradient.
-/

@[expose] public section

namespace TorchLean

/-- One node prepared from its inputs: the output values and the pullback, which share the values
saved while computing them (softmax weights, a log-softmax output). The pullback returns the
contributions of the active inputs, in port order, for an output cotangent. -/
structure Op.Prepared (α : Type) [Storage α] (ins outs : List Port) where
  /-- The output values. -/
  value : Port.Values α outs
  /-- The contributions for an output cotangent. -/
  pullback : Port.Tangents α outs → Port.Grads α ins

/-- The rule for two inputs of one node that are the same parent node, for an operator whose
forward map is `forward`. The recorder applies it when the parents at `first` and `second` are one
node, by node identity (equal values in two nodes do not qualify), and `enabled` holds for the
scalar. Otherwise it keeps the two separate contributions of the rule's pullback. No field ties its
pullback to the rule's backward: at a rounded scalar its one contribution is not the rounded sum of
the two that the backward sends. A `prepared` certificate states it over `ℝ` instead, the pullback
of the diagonal map (`Op.maximum_alias_pullback`), and `scripts/checks/Library.lean` fails on an
alias rule without one. -/
structure Op.AliasRule (α : Type) [Storage α] (ins outs : List Port)
    (forward : Port.Values α ins → Port.Values α outs) where
  /-- The position, in the input list, that receives the whole contribution. -/
  first : Fin ins.length
  /-- The position that refers to the same node and receives nothing. -/
  second : Fin ins.length
  /-- The two positions are distinct. -/
  distinct : first ≠ second
  /-- The two positions are the same port, so one node can feed both. -/
  same : ins.get first = ins.get second
  /-- Whether the rule applies to this scalar. -/
  enabled : Bool
  /-- The node when both positions refer to the same node, from the inputs and their flags: one
  contribution, at `first`. -/
  prepare : Port.Values α ins → Port.Flags ins → Op.Prepared α ins outs
  /-- The node's values are the forward values. -/
  prepare_value : ∀ xs flags, (prepare xs flags).value = forward xs := by intros; rfl
  /-- The node prepared with `flags` sends the contributions of the node prepared with every input
  flagged to the inputs whose flag is set, and nothing to the others. -/
  prepare_eq : ∀ xs flags g,
    (prepare xs flags).pullback g =
        Port.Grads.mask ins flags ((prepare xs (Port.Flags.all ins)).pullback g)

/-- The executable rule of a registered operator. -/
structure Op.Rule (α : Type) [Storage α] (ins outs : List Port) where
  /-- The forward map from the input values to the output values. -/
  forward : Port.Values α ins → Port.Values α outs
  /-- The dense pullback: a gradient for every value input. -/
  backward : Port.Values α ins → Port.Tangents α outs → Port.Tangents α ins
  /-- The node a recorder builds from the inputs and the flags of the inputs that need a
  gradient. -/
  prepare : Port.Values α ins → Port.Flags ins → Op.Prepared α ins outs :=
    fun xs flags => ⟨forward xs, fun g => Port.Tangents.select ins flags (backward xs g)⟩
  /-- The prepared node's values are the forward values. -/
  prepare_value : ∀ xs flags, (prepare xs flags).value = forward xs := by
    intros; rfl
  /-- The prepared pullback returns the dense gradient at each active value input and nothing at
  the others. -/
  prepare_eq : ∀ xs flags g,
      (prepare xs flags).pullback g = Port.Tangents.select ins flags (backward xs g) := by
    intros; rfl
  /-- The value-domain check run before recording. -/
  validate : Port.Values α ins → Except String Unit := fun _ => .ok ()
  /-- The checked entry of `Op.invoke`, the storage forward and the tape: the value-domain check,
  then the prepared node. A rule whose check decodes its inputs prepares the node from the decoded
  values (`decodeIndex`), so the inputs are decoded once. -/
  check : Port.Values α ins → Port.Flags ins → Except String (Op.Prepared α ins outs) :=
    fun xs flags => validate xs >>= fun _ => pure (prepare xs flags)
  /-- The checked entry fails where the value-domain check fails and returns the prepared node
  where it succeeds. -/
  check_eq : ∀ xs flags, check xs flags = (validate xs >>= fun _ => pure (prepare xs flags)) := by
    intros; rfl
  /-- The order in which a recorder emits the contributions of the node. -/
  order : List (Fin ins.length) := List.finRange ins.length
  /-- The order lists every input position once. -/
  order_perm : order.Perm (List.finRange ins.length) := by exact List.Perm.refl _
  /-- The rule for two inputs that are the same node. -/
  alias? : Option (Op.AliasRule α ins outs forward) := none
  /-- The forward-mode rule, where one is registered. -/
  jvp? : Option (Port.Values α ins → Port.Tangents α ins → Port.Tangents α outs) := none
  /-- Whether the backward is a rule the operator chooses and not the derivative of its
  forward. -/
  surrogate : Bool := false
  /-- Whether the forward computes on the numbers its inputs encode, so that its routes have a
  numerical analysis, exact operators included. It is `false` for a rule that reinterprets bit
  representations, the identity from a type to itself included, which no rounding-error bound
  describes. -/
  numerical : Bool := true

namespace Op.Rule

variable {α : Type} [Storage α] {ins outs : List Port}

/-- The checked entry fails exactly where the value-domain check fails. -/
theorem check_isOk (rule : Op.Rule α ins outs) (xs : Port.Values α ins) (flags : Port.Flags ins) :
    (rule.check xs flags).isOk = (rule.validate xs).isOk := by
  rw [rule.check_eq]
  cases rule.validate xs <;> rfl

/-- Where the value-domain check succeeds, the checked entry returns the prepared node. -/
theorem check_ok (rule : Op.Rule α ins outs) (xs : Port.Values α ins) (flags : Port.Flags ins)
    (h : rule.validate xs = .ok ()) : rule.check xs flags = .ok (rule.prepare xs flags) := by
  rw [rule.check_eq, h]
  rfl

/-- Where the value-domain check fails, the checked entry fails with its error. -/
theorem check_error (rule : Op.Rule α ins outs) (xs : Port.Values α ins) (flags : Port.Flags ins)
    {e : String} (h : rule.validate xs = .error e) : rule.check xs flags = .error e := by
  rw [rule.check_eq, h]
  rfl

/-- Two rules with the default recorder fields and the same pullback are equal when their forward
maps and their forward-mode rules are. -/
theorem ext_forward {forward forward' : Port.Values α ins → Port.Values α outs}
    {backward : Port.Values α ins → Port.Tangents α outs → Port.Tangents α ins}
    {jvp jvp' : Option (Port.Values α ins → Port.Tangents α ins → Port.Tangents α outs)}
    (hforward : forward = forward') (hjvp : jvp = jvp') :
    ({ forward, backward, jvp? := jvp } : Op.Rule α ins outs) =
      { forward := forward', backward, jvp? := jvp' } := by
  subst hforward hjvp
  rfl

end Op.Rule

end TorchLean

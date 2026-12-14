/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.Apply.Correctness
public import TorchLean.Verify.RuntimeApprox.Graph.Route

/-!
# The eager tape within a bound

The eager runtime records each operator on its CPU tape with `Tape.apply` and each input, parameter
or constant as a leaf with `Tape.leaf` (`Session.recordApply`, `Session.input`). The session runs
them in `IO`, so the theorems here are about these two pure recorders.

`RuntimeApprox.TapeApprox toSpec tS tA eps` says that the tape `tA` at a runtime scalar `α` has the
size of the tape `tS` at `ℝ` and, at every node, a value of the same shape within `eps i` of the
value of `tS` there. The empty tapes approximate each other (`TapeApprox.empty`), and a leaf within
its bound keeps the relation (`TapeApprox.leaf`). An operator recorded on both tapes keeps it with
the bound of a forward route of its value maps at the new node (`TapeApprox.apply`) when its parents
read the same nodes, frozen data within given bounds and the same index, Boolean and integer data,
host data or nodes that hold the same data on both tapes (`SameParents`). The bound of each input is
the bound of the node it reads (`parentBounds`). The data nodes an operator appends after its value
node hold no tensor, so the relation, which bounds the tensors read at each node, holds there. So a
program run eagerly at `ℝ` and at `α` records tapes whose values are within the bounds composed from
the forward routes of its operators, node by node in recording order, with the same routes that
certify the typed graph (`Certifies.applyForward`). The caller supplies these routes: TorchLean
constructs none for an operator.

The first section reads the tape: a node appended by `addNode` (`Tape.getValue?_addNode`), a
typed read (`Tape.requireValue_eq_ok_iff`) and the rule and parents of a successful `apply`
(`Tape.exists_rule_read_of_apply_eq_ok`). The parents of a port list read port by port
(`List.TProd.mapM_cons_eq_ok`, `List.TProd.Forall₃.mapM_ok`).
-/

@[expose] public section

namespace TorchLean

noncomputable section

variable {α : Type} [Storage α]

namespace Tape

/-! ### Reading the eager tape -/

/-- Appending a node adds its value at the old size and keeps every other value. -/
theorem getValue?_addNode {V : Type} (t : Tape V) (n : Node V) (i : Nat) :
    (t.addNode n).1.getValue? i = if i = t.size then some n.value else t.getValue? i := by
  simp only [addNode, getValue?, getNode?, size, Array.getElem?_push]
  by_cases h : i = t.nodes.size <;> simp [h]

/-- `requireValue` reads a tensor at a shape exactly when the node holds it. -/
theorem requireValue_eq_ok_iff {t : Tape (Value α)} {i : Nat} {s : Shape}
    {x : Tensor α s} : requireValue t i = .ok x ↔ t.getValue? i = some (.ofTensor x) := by
  unfold requireValue
  cases t.getValue? i with
  | none => simp
  | some v =>
    cases v with
    | data p y => simp
    | tensor v =>
      obtain ⟨s', v⟩ := v
      by_cases h : s' = s
      · subst h
        simp [SomeTensor.cast]
      · simp [h]

/-- A successful `apply` found a rule for the operator and read its parents. -/
theorem exists_rule_read_of_apply_eq_ok [Context α] [Op.Capabilities α] {ins outs : List Port}
    {t t' : Tape (Value α)} {name : String} {op : Op ins outs}
    {args : Tape.Args (Tensor α ·) ins} {o : Tape.Outs outs}
    (h : apply t name op args = .ok (t', o)) :
    ∃ rule xs, op.rule? (α := α) = some rule ∧ Args.read t ins args = .ok xs := by
  cases hc : op.check with
  | error e => rw [apply_of_check_eq_error hc] at h; cases h
  | ok u =>
    cases hspec : op.rule? (α := α) with
    | none => rw [apply_of_rule?_eq_none hc hspec] at h; cases h
    | some rule =>
      cases hxs : Args.read t ins args with
      | error e => rw [apply_of_read_eq_error hc hspec hxs] at h; cases h
      | ok xs => exact ⟨rule, xs, rfl, rfl⟩

end Tape

open Tape

namespace RuntimeApprox

variable {toSpec : α → ℝ}

/-- The tape `tA` at `α` approximates the tape `tS` at `ℝ` within `eps`: the two have the same size
and the same value shape at every node, and the tensor read at a node of `tA` is within the bound of
that node of the one read there of `tS`. -/
structure TapeApprox (toSpec : α → ℝ) (tS : Tape (Value ℝ)) (tA : Tape (Value α))
    (eps : Nat → ℝ) : Prop where
  /-- The tapes have the same size. -/
  size_eq : tS.size = tA.size
  /-- The values at each node have the same shape. -/
  shape_eq : ∀ i, (tS.getValue? i).map (·.shape) = (tA.getValue? i).map (·.shape)
  /-- The values at each node are within the node's bound. -/
  approx : ∀ (i : Nat) {s : Shape} {x : Tensor ℝ s} {y : Tensor α s},
    requireValue tS i = .ok x → requireValue tA i = .ok y →
      ApproxTensor (α := α) (toSpec := toSpec) x y (eps i)

/-- The empty tapes approximate each other. -/
theorem TapeApprox.empty (eps : Nat → ℝ) : TapeApprox toSpec Tape.empty Tape.empty eps where
  size_eq := rfl
  shape_eq _ := by simp [Tape.empty, getValue?, getNode?]
  approx _ _ _ _ h := by simp [requireValue_eq_ok_iff, Tape.empty, getValue?, getNode?] at h

/-- Appending to both tapes a node whose values are within `e` of each other keeps the relation,
with `e` at the new node. -/
theorem TapeApprox.addNode {tS : Tape (Value ℝ)} {tA : Tape (Value α)} {eps : Nat → ℝ}
    (h : TapeApprox toSpec tS tA eps) {nS : Node (Value ℝ)} {nA : Node (Value α)}
    {s : Shape} {x : Tensor ℝ s} {y : Tensor α s} {e : ℝ} (hx : nS.value = .ofTensor x)
    (hy : nA.value = .ofTensor y) (hxy : ApproxTensor (α := α) (toSpec := toSpec) x y e) :
    TapeApprox toSpec (tS.addNode nS).1 (tA.addNode nA).1 (Function.update eps tS.size e) where
  size_eq := by simp [h.size_eq]
  shape_eq i := by
    rw [getValue?_addNode, getValue?_addNode, ← h.size_eq]
    split
    · simp [hx, hy, Value.shape]
    · exact h.shape_eq i
  approx i s' x' y' hx' hy' := by
    rw [requireValue_eq_ok_iff, getValue?_addNode] at hx' hy'
    rw [← h.size_eq] at hy'
    by_cases hi : i = tS.size
    · rw [ite_eq_left hi] at hx' hy'
      subst hi
      simp only [hx, hy, Option.some.injEq, Value.ofTensor, Value.tensor.injEq, SomeTensor.ofTensor,
        SomeTensorOf.mk.injEq] at hx' hy'
      obtain ⟨rfl, hx'⟩ := hx'
      obtain ⟨-, hy'⟩ := hy'
      cases hx'
      cases hy'
      rwa [Function.update_self]
    · rw [ite_eq_right hi] at hx' hy'
      rw [Function.update_of_ne hi]
      exact h.approx i (requireValue_eq_ok_iff.2 hx') (requireValue_eq_ok_iff.2 hy')

/-- A leaf within its bound, appended to both tapes, keeps the relation. -/
theorem TapeApprox.leaf {tS : Tape (Value ℝ)} {tA : Tape (Value α)} {eps : Nat → ℝ}
    (h : TapeApprox toSpec tS tA eps) {s : Shape} {x : Tensor ℝ s} {y : Tensor α s} {e : ℝ}
    (hxy : ApproxTensor (α := α) (toSpec := toSpec) x y e) (nameS nameA : Option String)
    (gradS gradA : Bool) :
    TapeApprox toSpec (tS.leaf (.ofTensor x) nameS gradS).1 (tA.leaf (.ofTensor y) nameA gradA).1
      (Function.update eps tS.size e) :=
  h.addNode rfl rfl hxy

/-- Index, Boolean or integer data of port `p` at `ℝ` and at `α` that agree: equal host data, or one
node of both tapes holding equal data (`requireData`). -/
def SameData (tS : Tape (Value ℝ)) (tA : Tape (Value α)) (p : Port) {β : Type} [Storage β]
    {s : Shape} (hS : p.Carrier ℝ = Tensor β s) (hA : p.Carrier α = Tensor β s) :
    Port.FrozenArg (fun _ => Nat) (Tensor β ·) s → Port.FrozenArg (fun _ => Nat) (Tensor β ·) s →
      Prop
  | .data x, .data y => x = y
  | .ref i, .ref j => i = j ∧ ∀ x y, requireData tS p i = .ok x → requireData tA p j = .ok y →
      cast hS x = cast hA y
  | _, _ => False

/-- One parent of an operator on the tape `tS` at `ℝ` and its counterpart on `tA` at `α`
correspond: they name the same node at a value or detached port, at a frozen port the same node or
host tensors within the bound `e`, and at an index, Boolean or integer port the same data
(`SameData`). -/
def SameParent (toSpec : α → ℝ) (tS : Tape (Value ℝ)) (tA : Tape (Value α)) :
    (p : Port) → Arg ℝ p → Arg α p → ℝ → Prop
  | ⟨.value, _⟩, i, j, _ | ⟨.detached, _⟩, i, j, _ => i = j
  | ⟨.frozen, _⟩, .data x, .data y, e => ApproxTensor (α := α) (toSpec := toSpec) x y e
  | ⟨.frozen, _⟩, .ref i, .ref j, _ => i = j
  | ⟨.frozen, _⟩, _, _, _ => False
  | ⟨.index b, s⟩, x, y, _ => SameData tS tA ⟨.index b, s⟩ rfl rfl x y
  | ⟨.bool, s⟩, x, y, _ => SameData tS tA ⟨.bool, s⟩ rfl rfl x y
  | ⟨.integer signed width, s⟩, x, y, _ => SameData tS tA ⟨.integer signed width, s⟩ rfl rfl x y

/-- The parents `aS` of an operator on the tape `tS` at `ℝ` and `aA` on `tA` at `α` correspond port
by port (`SameParent`), with the bounds `eData` at the frozen host tensors. -/
def SameParents (toSpec : α → ℝ) (tS : Tape (Value ℝ)) (tA : Tape (Value α)) (ps : List Port) :
    Tape.Args (Tensor ℝ ·) ps → Tape.Args (Tensor α ·) ps → PortBounds ps → Prop :=
  List.TProd.Forall₃ (SameParent toSpec tS tA) ps

/-- The bound of one input of an operator on the tape: `eps` at the node a value, detached or
frozen port reads, the given bound `e` at a frozen port's host tensor, and `0` at an index, Boolean
or integer port. -/
def parentBound (eps : Nat → ℝ) : (p : Port) → Arg ℝ p → ℝ → ℝ
  | ⟨.value, _⟩, i, _ => eps i
  | ⟨.frozen, _⟩, .data _, e => e
  | ⟨.frozen, _⟩, .ref i, _ => eps i
  | ⟨.detached, _⟩, i, _ => eps i
  | ⟨.index _, _⟩, _, _ => 0
  | ⟨.bool, _⟩, _, _ => 0
  | ⟨.integer _ _, _⟩, _, _ => 0

/-- The bound of each input of an operator on the tape (`parentBound`), at the bounds `eData` of
its frozen data. -/
def parentBounds (eps : Nat → ℝ) (ps : List Port) (args : Tape.Args (Tensor ℝ ·) ps)
    (eData : PortBounds ps) : PortBounds ps :=
  List.TProd.zipWith (parentBound eps) ps args eData

/-- If the parents satisfy `SameParents` and the tapes satisfy `TapeApprox` at `eps`, the port
values read from the two tapes satisfy `ValuesApprox` at the bounds `parentBounds`. The hypothesis
`hdetach` asks that `Context.detach` preserve `toSpec` at the runtime scalar, as it does when the
scalar carries no differentiation metadata (`Algebraic.detach?` is `none`), so that detaching a
frozen or detached parent (`Tensor.detach`) preserves its approximation. -/
theorem SameParents.read [Context α] (hdetach : ∀ a : α, toSpec (Context.detach a) = toSpec a)
    {tS : Tape (Value ℝ)} {tA : Tape (Value α)} {eps : Nat → ℝ}
    (h : TapeApprox toSpec tS tA eps) (ps : List Port)
    (aS : Tape.Args (Tensor ℝ ·) ps) (aA : Tape.Args (Tensor α ·) ps)
    (eData : PortBounds ps) (hsame : SameParents toSpec tS tA ps aS aA eData)
    (vS : Port.Values ℝ ps) (vA : Port.Values α ps) (hS : Args.read tS ps aS = .ok vS)
    (hA : Args.read tA ps aA = .ok vA) :
    ValuesApprox toSpec ps vS vA (parentBounds eps ps aS eData) := by
  have hkeep : ∀ {s : Shape} (x : Tensor α s),
      Tensor.map toSpec (Tensor.detach x) = Tensor.map toSpec x := fun x => Tensor.ext fun c => by
    rw [Tensor.map_apply, Tensor.map_apply, ← hdetach (x c)]
    unfold Tensor.detach Context.detach
    rcases (Algebraic.detach? (α := α)) with _ | clear
    · rfl
    · simp only [Tensor.map_apply]
  have hreal : ∀ {s : Shape} (x : Tensor ℝ s), Tensor.detach x = x := fun _ => rfl
  have hnode : ∀ {s : Shape} (i : Nat) {a : Tensor ℝ s} {b : Tensor α s},
      Tensor.detach <$> requireValue (s := s) tS i = .ok a →
      Tensor.detach <$> requireValue (s := s) tA i = .ok b →
      ApproxTensor (α := α) (toSpec := toSpec) a b (eps i) := fun {s} i a b hx hy => by
    cases hrS : requireValue (s := s) tS i with
    | error => rw [hrS] at hx; cases hx
    | ok a' =>
      cases hrA : requireValue (s := s) tA i with
      | error => rw [hrA] at hy; cases hy
      | ok b' =>
        rw [hrS] at hx
        rw [hrA] at hy
        cases hx
        cases hy
        show ApproxTensor (α := α) (toSpec := toSpec) (Tensor.detach a') (Tensor.detach b') _
        rw [hreal, ApproxTensor, hkeep]
        exact h.approx i hrS hrA
  refine List.TProd.Forall₃.mapM_ok (fun p x y e x' y' hxy hx hy => ?_) ps aS aA eData hsame vS vA
    hS hA
  match p, x, y, x', y', hxy, hx, hy with
  | ⟨.value, _⟩, i, j, _, _, hij, hx, hy =>
      obtain rfl : i = j := hij
      exact h.approx i hx hy
  | ⟨.detached, _⟩, i, j, _, _, hij, hx, hy =>
      obtain rfl : i = j := hij
      exact hnode i hx hy
  | ⟨.frozen, _⟩, .ref i, .ref j, _, _, hij, hx, hy =>
      obtain rfl : i = j := hij
      exact hnode i hx hy
  | ⟨.frozen, _⟩, .data _, .data _, _, _, hxy, hx, hy =>
      cases hx
      cases hy
      show ApproxTensor (α := α) (toSpec := toSpec) (Tensor.detach _) (Tensor.detach _) _
      rw [hreal, ApproxTensor, hkeep]
      exact hxy
  | ⟨.index _, _⟩, .data _, .data _, _, _, hxy, hx, hy
  | ⟨.bool, _⟩, .data _, .data _, _, _, hxy, hx, hy
  | ⟨.integer _ _, _⟩, .data _, .data _, _, _, hxy, hx, hy =>
      cases hx
      cases hy
      exact hxy
  | ⟨.index _, _⟩, .ref _, .ref _, _, _, hxy, hx, hy
  | ⟨.bool, _⟩, .ref _, .ref _, _, _, hxy, hx, hy
  | ⟨.integer _ _, _⟩, .ref _, .ref _, _, _, hxy, hx, hy =>
      obtain ⟨rfl, hd⟩ := hxy
      exact hd _ _ hx hy
  | ⟨.index _, _⟩, .data _, .ref _, _, _, hxy, _, _
  | ⟨.index _, _⟩, .ref _, .data _, _, _, hxy, _, _
  | ⟨.bool, _⟩, .data _, .ref _, _, _, hxy, _, _ | ⟨.bool, _⟩, .ref _, .data _, _, _, hxy, _, _
  | ⟨.integer _ _, _⟩, .data _, .ref _, _, _, hxy, _, _
  | ⟨.integer _ _, _⟩, .ref _, .data _, _, _, hxy, _, _ => exact hxy.elim
  | ⟨.frozen, _⟩, .data _, .ref _, _, _, hxy, _, _
  | ⟨.frozen, _⟩, .ref _, .data _, _, _, hxy, _, _ => exact hxy.elim

/-- Appending a data node to both tapes keeps the relation, whatever its parents: a data node
holds no tensor, so the relation's bound holds there for every bound. -/
theorem TapeApprox.addData {tS : Tape (Value ℝ)} {tA : Tape (Value α)} {eps : Nat → ℝ}
    (h : TapeApprox toSpec tS tA eps) (nameS nameA : String) (psS psA : Array Nat) (pS pA : Port)
    (xS : pS.Carrier ℝ) (xA : pA.Carrier α) (hshape : pS.shape = pA.shape) :
    TapeApprox toSpec (tS.addNode (Tape.Node.data (.data pS xS) (some nameS) psS)).1
      (tA.addNode (Tape.Node.data (.data pA xA) (some nameA) psA)).1 eps where
  size_eq := by simp [h.size_eq]
  shape_eq i := by
    rw [getValue?_addNode, getValue?_addNode, ← h.size_eq]
    split
    · simpa [Tape.Node.data, Value.shape] using hshape
    · exact h.shape_eq i
  approx i s x y hx hy := by
    rw [requireValue_eq_ok_iff, getValue?_addNode] at hx hy
    rw [← h.size_eq] at hy
    by_cases hi : i = tS.size
    · rw [ite_eq_left hi] at hx
      simp [Tape.Node.data] at hx
    · rw [ite_eq_right hi] at hx hy
      exact h.approx i (requireValue_eq_ok_iff.2 hx) (requireValue_eq_ok_iff.2 hy)

/-- Appending the same number of data nodes, of the same shapes, to both tapes keeps the
relation, whatever their parents (`addData`). -/
theorem TapeApprox.pushData {tS : Tape (Value ℝ)} {tA : Tape (Value α)} {eps : Nat → ℝ}
    (h : TapeApprox toSpec tS tA eps) (nameS nameA : String) (psS psA : Array Nat)
    {dS : List (Value ℝ)} {dA : List (Value α)} (hlen : dS.length = dA.length)
    (hshape : dS.map Value.shape = dA.map Value.shape)
    (hdata : (∀ v ∈ dS, ∃ p x, v = Value.data p x) ∧ ∀ v ∈ dA, ∃ p x, v = Value.data p x) :
    TapeApprox toSpec (tS.pushData nameS psS dS) (tA.pushData nameA psA dA) eps := by
  induction dS generalizing tS tA dA with
  | nil =>
    cases dA with
    | nil => exact h
    | cons => simp at hlen
  | cons vS dS ih =>
    cases dA with
    | nil => simp at hlen
    | cons vA dA =>
      rw [Tape.pushData_cons, Tape.pushData_cons]
      simp only [List.map_cons, List.cons.injEq] at hshape
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      obtain ⟨hdS, hdA⟩ := hdata
      obtain ⟨pS, xS, rfl⟩ := hdS vS List.mem_cons_self
      obtain ⟨pA, xA, rfl⟩ := hdA vA List.mem_cons_self
      exact ih (h.addData nameS nameA psS psA pS pA xS xA (by simpa [Value.shape] using hshape.1))
        hlen hshape.2 ⟨fun v hv => hdS v (List.mem_cons_of_mem _ hv),
          fun v hv => hdA v (List.mem_cons_of_mem _ hv)⟩

variable [Context α] [Op.Capabilities α]

/-- An operator recorded with `Tape.apply` on two tapes that approximate each other, on parents that
satisfy `SameParents`, keeps the relation, with the bound of a forward route of its value maps at
the new node, at the bounds of the inputs (`parentBounds`) and the runtime inputs `vA`, where the
route's premise holds. `Context.detach` preserves `toSpec` at the runtime scalar (`hdetach`, by
`rfl` at the rounded reals and the configured formats), so detaching the frozen and detached
parents preserves their approximation. Both value outputs are the new node. -/
theorem TapeApprox.apply {tS tS' : Tape (Value ℝ)} {tA tA' : Tape (Value α)}
    {eps : Nat → ℝ} (h : TapeApprox toSpec tS tA eps) {ins rest : List Port} {s : Shape}
    {op : Op ins (.value s :: rest)} {nameS nameA : String}
    {aS : Tape.Args (Tensor ℝ ·) ins}
    {aA : Tape.Args (Tensor α ·) ins} {eData : PortBounds ins}
    (hsame : SameParents toSpec tS tA ins aS aA eData) {oS : Tape.Outs (.value s :: rest)}
    {oA : Tape.Outs (.value s :: rest)}
    (hS : Tape.apply tS nameS op aS = .ok (tS', oS))
    (hA : Tape.apply tA nameA op aA = .ok (tA', oA)) {ruleS : Op.Rule ℝ ins (.value s :: rest)}
    {ruleA : Op.Rule α ins (.value s :: rest)} (hrS : op.rule? (α := ℝ) = some ruleS)
    (hrA : op.rule? (α := α) = some ruleA)
    (route : ForwardRoute toSpec (fun v => (ruleS.forward v).1) (fun v => (ruleA.forward v).1))
    {vA : Port.Values α ins} (hvA : Args.read tA ins aA = .ok vA)
    (hp : route.premise (parentBounds eps ins aS eData) vA)
    (hdetach : ∀ a : α, toSpec (Context.detach a) = toSpec a := by intro _; rfl) :
    oS.1 = tS.size ∧ oA.1 = tS.size ∧
      TapeApprox toSpec tS' tA'
        (Function.update eps tS.size (route.bound (parentBounds eps ins aS eData) vA)) := by
  obtain ⟨ruleS', vS, hrS', hvS⟩ := exists_rule_read_of_apply_eq_ok hS
  rw [hrS, Option.some.injEq] at hrS'
  subst hrS'
  obtain ⟨-, hoS, htS⟩ := record_eq_ok (apply_eq_record hS hrS hvS)
  obtain ⟨-, hoA, htA⟩ := record_eq_ok (apply_eq_record hA hrA hvA)
  rw [prepared_value] at htS htA
  subst hoS hoA htS htA
  refine ⟨rfl, h.size_eq ▸ rfl, ?_⟩
  have hshape := (dataOutputs_map_shape _ (ruleS.forward vS)).trans
    (dataOutputs_map_shape _ (ruleA.forward vA)).symm
  exact (h.addNode rfl rfl (route.sound vS vA _ hp
      (SameParents.read hdetach h ins aS aA eData hsame vS vA hvS hvA))).pushData nameS nameA
    _ _ (by simpa using congrArg List.length hshape) hshape
    ⟨exists_eq_data_of_mem_dataOutputs _ _, exists_eq_data_of_mem_dataOutputs _ _⟩

end RuntimeApprox

end

end TorchLean

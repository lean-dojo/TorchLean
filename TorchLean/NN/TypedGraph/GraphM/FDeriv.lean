/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.Pullback
public import TorchLean.NN.Tape.RealNode.Arm
public import TorchLean.NN.TypedGraph.GraphM.Apply
public import TorchLean.NN.TypedGraph.WithData.Checked

/-!
# Derivatives of recorded nodes

A typed graph that `GraphM` records has two kinds of node: `GraphM.constNode` for a constant and
`GraphM.opNode` for a registered operator. This file proves, once for every operator, that the node
of an operator whose rule carries a derivative certificate at the values it reads has its pullback
there (`GraphM.opNode_hasPullbackAt`): its forward map has a derivative whose adjoint is its VJP
(`Tape.NodeData.HasPullbackAt`). The chain rule for the reverse pass
(`Tape.GraphData.HasPullbackAt.evalVec`) composes the node pullbacks: where every node has its
pullback at the context it is evaluated in, the reverse pass of the graph is the adjoint of the
derivative of its evaluation (`Tape.GraphData.HasPullbackAt.backpropVec_eq_fderiv`), and that of a
lowered graph the adjoint of the derivative of its output
(`TypedGraph.vjp_eq_fderiv_of_hasPullbackAt`).

The certificate `Op.Rule.HasPullbackAt rule units xs` states, at the input values `xs`, that the
rule's forward map as a function of its value inputs (`Op.Rule.valueMap`), flattened over the shapes
`Port.valueShapes` of the value ports, has a derivative with the rule's dense pullback as its
adjoint (`TorchLean.HasPullbackAt`). It is the only fact about the operator the theorems use, and
`Op.Rule.HasPullbackAt.of_cert` derives it from the operator's `derivative` certificate;
`of_cert_nested` does so for one or more value inputs followed by inputs of other kinds, with the
certificate stated on the nested L2 product of the value inputs (`Tensor.NestedL2`), read from a
flattened context by `CtxVec.nestedL2CLM`; a rule with no value input, such as that of `rand`,
goes through `of_cert`. The derivative statement needs every input
that the node reads from the context to be differentiated (`Port.Args.ReadsOnlyValues`): a detached
input or a frozen reference is read without a tangent, so the node's pullback is not the adjoint of
the derivative of its forward map in the context.

`ResolvedArgs.dotList_emit` carries the pairing through the contributions a node emits: added in
the rule's order, which lists every input once (`Op.Rule.order_perm`), they pair with a context
tangent as the rule's pullback pairs with the input tangents.

The program theorem is stated once for every builder. A graph is smooth (`Tape.GraphData.Smooth`)
when each node has its pullback everywhere, and an operator is smooth (`Op.Smooth`) when its rule
has no alias rule and has the certificate at every input. A builder keeps smoothness
(`TypedGraph.GraphM.KeepsSmooth`) when it ends in a smooth graph wherever it starts in one; `pure`,
failures, `bind`, state updates that keep the graph smooth, constants and operators whose rule has
the certificate at the values they read keep it (`KeepsSmooth.apply`). The reverse pass of every
graph lowered from such a builder is the adjoint of the derivative of its output
(`TypedGraph.vjp_eq_fderiv_of_keepsSmooth`), and the reverse pass of its whole trace, at a seed over
the inputs and every recorded node, the adjoint of the derivative of the trace's evaluation
(`TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth`), so a model's theorem is the proof that its
builder keeps smoothness. The trace's evaluation after transitions that are differentiable at the
traces they read is differentiable (`TypedGraph.differentiableAt_unroll_of_keepsSmooth`). The
per-operator smoothness proofs are in `TorchLean.NN.TypedGraph.GraphM.Smooth`.
-/

@[expose] public section

namespace TorchLean

open TensorPack (getIdx)

noncomputable section

/-- The shapes of the value ports of a list of ports, in order. -/
def Port.valueShapes : List Port → List Shape
  | [] => []
  | ⟨.value, s⟩ :: ps => s :: valueShapes ps
  | ⟨.frozen, _⟩ :: ps => valueShapes ps
  | ⟨.detached, _⟩ :: ps => valueShapes ps
  | ⟨.index _, _⟩ :: ps => valueShapes ps
  | ⟨.bool, _⟩ :: ps => valueShapes ps
  | ⟨.integer _ _, _⟩ :: ps => valueShapes ps

namespace Port.Tangents

variable {α : Type} [Storage α]

/-- The tangents at the value ports, as a pack over `Port.valueShapes`. -/
def toPack : (ps : List Port) → Port.Tangents α ps → TensorPack α (Port.valueShapes ps)
  | [], () => .nil
  | ⟨.value, _⟩ :: ps, (a, as) => .cons a (toPack ps as)
  | ⟨.frozen, _⟩ :: ps, (_, as) => toPack ps as
  | ⟨.detached, _⟩ :: ps, (_, as) => toPack ps as
  | ⟨.index _, _⟩ :: ps, (_, as) => toPack ps as
  | ⟨.bool, _⟩ :: ps, (_, as) => toPack ps as
  | ⟨.integer _ _, _⟩ :: ps, (_, as) => toPack ps as

/-- The pairing of two tangents is the context pairing of their packs. -/
theorem dot_eq_dotList_toPack : (ps : List Port) → (a b : Port.Tangents ℝ ps) →
    dot ps a b = TensorPack.dotList (toPack ps a) (toPack ps b)
  | [], (), () => rfl
  | ⟨.value, _⟩ :: ps, (a, as), (b, bs) =>
      congrArg (Tensor.dotProduct a b + ·) (dot_eq_dotList_toPack ps as bs)
  | ⟨.frozen, _⟩ :: ps, (_, as), (_, bs) =>
      (zero_add (dot ps as bs)).trans (dot_eq_dotList_toPack ps as bs)
  | ⟨.detached, _⟩ :: ps, (_, as), (_, bs) =>
      (zero_add (dot ps as bs)).trans (dot_eq_dotList_toPack ps as bs)
  | ⟨.index _, _⟩ :: ps, (_, as), (_, bs) =>
      (zero_add (dot ps as bs)).trans (dot_eq_dotList_toPack ps as bs)
  | ⟨.bool, _⟩ :: ps, (_, as), (_, bs) =>
      (zero_add (dot ps as bs)).trans (dot_eq_dotList_toPack ps as bs)
  | ⟨.integer _ _, _⟩ :: ps, (_, as), (_, bs) =>
      (zero_add (dot ps as bs)).trans (dot_eq_dotList_toPack ps as bs)

/-- The tangents with the entries of `v` at the value ports. -/
def ofPack : (ps : List Port) → TensorPack α (Port.valueShapes ps) → Port.Tangents α ps
  | [], _ => ()
  | ⟨.value, _⟩ :: ps, v => (v.head, ofPack ps v.tail)
  | ⟨.frozen, _⟩ :: ps, v => ((), ofPack ps v)
  | ⟨.detached, _⟩ :: ps, v => ((), ofPack ps v)
  | ⟨.index _, _⟩ :: ps, v => ((), ofPack ps v)
  | ⟨.bool, _⟩ :: ps, v => ((), ofPack ps v)
  | ⟨.integer _ _, _⟩ :: ps, v => ((), ofPack ps v)

/-- `toPack` reads back the pack that `ofPack` places. -/
@[simp] theorem toPack_ofPack : (ps : List Port) → (v : TensorPack α (Port.valueShapes ps)) →
    toPack ps (ofPack ps v) = v
  | [], .nil => rfl
  | ⟨.value, _⟩ :: ps, .cons v vs => by
      show Pack.cons v (toPack ps (ofPack ps vs)) = Pack.cons v vs
      rw [toPack_ofPack ps vs]
  | ⟨.frozen, _⟩ :: ps, v => toPack_ofPack ps v
  | ⟨.detached, _⟩ :: ps, v => toPack_ofPack ps v
  | ⟨.index _, _⟩ :: ps, v => toPack_ofPack ps v
  | ⟨.bool, _⟩ :: ps, v => toPack_ofPack ps v
  | ⟨.integer _ _, _⟩ :: ps, v => toPack_ofPack ps v

/-- A tangent is determined by its entries at the value ports. -/
@[simp] theorem ofPack_toPack : (ps : List Port) → (a : Port.Tangents α ps) →
    ofPack ps (toPack ps a) = a
  | [], () => rfl
  | ⟨.value, _⟩ :: ps, (a, as) => congrArg (Prod.mk a) (ofPack_toPack ps as)
  | ⟨.frozen, _⟩ :: ps, ((), as) => congrArg (Prod.mk ()) (ofPack_toPack ps as)
  | ⟨.detached, _⟩ :: ps, ((), as) => congrArg (Prod.mk ()) (ofPack_toPack ps as)
  | ⟨.index _, _⟩ :: ps, ((), as) => congrArg (Prod.mk ()) (ofPack_toPack ps as)
  | ⟨.bool, _⟩ :: ps, ((), as) => congrArg (Prod.mk ()) (ofPack_toPack ps as)
  | ⟨.integer _ _, _⟩ :: ps, ((), as) => congrArg (Prod.mk ()) (ofPack_toPack ps as)

end Port.Tangents

namespace Port.Values

variable {α : Type} [Storage α]

/-- The values at the value ports, as a pack over `Port.valueShapes`. -/
def valuePack : (ps : List Port) → Port.Values α ps → TensorPack α (Port.valueShapes ps)
  | [], () => .nil
  | ⟨.value, _⟩ :: ps, (x, xs) => .cons x (valuePack ps xs)
  | ⟨.frozen, _⟩ :: ps, (_, xs) => valuePack ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => valuePack ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => valuePack ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => valuePack ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => valuePack ps xs

/-- The values `xs` with the entries of `v` at the value ports. -/
def withValues : (ps : List Port) → Port.Values α ps → TensorPack α (Port.valueShapes ps) →
    Port.Values α ps
  | [], (), _ => ()
  | ⟨.value, _⟩ :: ps, (_, xs), v => (v.head, withValues ps xs v.tail)
  | ⟨.frozen, _⟩ :: ps, (x, xs), v => (x, withValues ps xs v)
  | ⟨.detached, _⟩ :: ps, (x, xs), v => (x, withValues ps xs v)
  | ⟨.index _, _⟩ :: ps, (x, xs), v => (x, withValues ps xs v)
  | ⟨.bool, _⟩ :: ps, (x, xs), v => (x, withValues ps xs v)
  | ⟨.integer _ _, _⟩ :: ps, (x, xs), v => (x, withValues ps xs v)

end Port.Values

namespace List.TProd

universe u

variable {ι : Type*} {β γ : ι → Type u}

/-- `P` holds at the component of `xs` at every index of `l`. -/
def Forall (P : ∀ i, β i → Prop) : (l : List ι) → List.TProd β l → Prop
  | [], _ => True
  | i :: l, xs => P i xs.1 ∧ Forall P l xs.2

/-- Components where `P` holds that `f` reads in `Except` are read into components where `Q` holds,
when each such component is. -/
theorem Forall.mapM_ok {ε : Type*} {P : ∀ i, β i → Prop} {Q : ∀ i, γ i → Prop}
    {f : ∀ i, β i → Except ε (γ i)} (hPQ : ∀ i x y, f i x = .ok y → P i x → Q i y) :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) →
      List.TProd.mapM f l xs = .ok ys → Forall P l xs → Forall Q l ys
  | [], _, _, _, _ => trivial
  | i :: l, xs, (y, ys), h, ⟨hi, hl⟩ => by
      rw [List.TProd.mapM_cons] at h
      cases hx : f i xs.1 <;> cases hr : List.TProd.mapM f l xs.2 <;>
        simp [hx, hr, bind, Except.bind, pure, Except.pure] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨hPQ i _ _ hx hi, Forall.mapM_ok hPQ l xs.2 _ hr hl⟩

end List.TProd

namespace Port.Args

/-- The input at port `p` is read from a context with its tangent: it is not a detached input and
not a frozen reference. -/
def ReadsOnlyValue {Ref D : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type} :
    (p : Port) → Port.Slot Ref (Port.FrozenArg Ref D) Ref Data p → Prop
  | ⟨.frozen, _⟩, .ref _ | ⟨.detached, _⟩, _ => False
  | ⟨.value, _⟩, _ | ⟨.frozen, _⟩, .data _ | ⟨.index _, _⟩, _ | ⟨.bool, _⟩, _
  | ⟨.integer _ _, _⟩, _ => True

/-- Every input that the arguments read from a context is a value port: there is no detached port
and no frozen reference (`ReadsOnlyValue` at each port). -/
def ReadsOnlyValues {Ref D : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}
    (ps : List Port) (xs : Port.Args Ref (Port.FrozenArg Ref D) ps Data) : Prop :=
  List.TProd.Forall ReadsOnlyValue ps xs

end Port.Args

/-- The value output of the rule's forward map as a function of the value inputs, flattened over
`Port.valueShapes`, with the other inputs those of `xs`. -/
def Op.Rule.valueMap {ins rest : List Port} {s : Shape} (rule : Op.Rule ℝ ins (.value s :: rest))
    (xs : Port.Values ℝ ins) : CtxVec (Port.valueShapes ins) → Tensor ℝ s :=
  fun v => (rule.forward (Port.Values.withValues ins xs (TensorPack.ofVec v))).1

/-- The derivative certificate of a rule at the input values `xs`: its value map
(`Op.Rule.valueMap`) has at the flattened value inputs a derivative whose adjoint is the rule's
dense pullback of `(δ, units)`. -/
def Op.Rule.HasPullbackAt {ins rest : List Port} {s : Shape}
    (rule : Op.Rule ℝ ins (.value s :: rest)) (units : Port.Tangents ℝ rest)
    (xs : Port.Values ℝ ins) : Prop :=
  ∃ D : CtxVec (Port.valueShapes ins) →L[ℝ] Tensor ℝ s,
    TorchLean.HasPullbackAt (rule.valueMap xs) D
      (fun δ => TensorPack.toVec (Port.Tangents.toPack ins (rule.backward xs (δ, units))))
      (TensorPack.toVec (Port.Values.valuePack ins xs))

/-- A rule carries its derivative certificate at `xs` when its value map reads its value inputs
through a continuous linear map `read` into a space where the forward map `F` is differentiable
with the adjoint of its derivative `B` (the statement of an operator's `derivative` certificate),
and the rule's pullback pairs with the input tangents as `B` pairs with their image under `read`.
-/
theorem Op.Rule.HasPullbackAt.of_cert {ins rest : List Port} {s : Shape}
    {rule : Op.Rule ℝ ins (.value s :: rest)} {units : Port.Tangents ℝ rest}
    {xs : Port.Values ℝ ins} {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [CompleteSpace V] (read : CtxVec (Port.valueShapes ins) →L[ℝ] V) {F : V → Tensor ℝ s}
    {B : Tensor ℝ s → V} {x : V}
    (hx : read (TensorPack.toVec (Port.Values.valuePack ins xs)) = x)
    (cert : ∀ δ, DifferentiableAt ℝ F x ∧ B δ = (fderiv ℝ F x).adjoint δ)
    (hforward : ∀ v, rule.valueMap xs v = F (read v))
    (hpullback : ∀ dxs δ,
      inner ℝ (read (TensorPack.toVec (Port.Tangents.toPack ins dxs))) (B δ) =
        Port.Tangents.dot ins dxs (rule.backward xs (δ, units))) :
    rule.HasPullbackAt units xs := by
  subst hx
  refine ⟨fderiv ℝ F _ ∘L read,
    ⟨((cert 0).1.hasFDerivAt.comp _ read.hasFDerivAt).congr_of_eventuallyEq
      (Filter.Eventually.of_forall hforward), fun u δ => ?_⟩⟩
  obtain ⟨dxs, rfl⟩ : ∃ dxs, TensorPack.toVec (Port.Tangents.toPack ins dxs) = u :=
    ⟨Port.Tangents.ofPack ins (TensorPack.ofVec u), by
      rw [Port.Tangents.toPack_ofPack, TensorPack.toVec_ofVec]⟩
  rw [ContinuousLinearMap.comp_apply, ← ContinuousLinearMap.adjoint_inner_right (fderiv ℝ F _),
    ← (cert δ).2, hpullback, Port.Tangents.dot_eq_dotList_toPack,
    TensorPack.dotList_eq_inner_toVec]

/-- The value ports of shapes `s :: Γ` followed by the inputs `qs`. -/
@[reducible] def Port.leadingValues (s : Shape) : List Shape → List Port → List Port
  | [], qs => Port.value s :: qs
  | t :: Γ, qs => Port.value s :: Port.leadingValues t Γ qs

/-- Inputs that are not value ports take no entries of a pack of value inputs. -/
theorem Port.Values.withValues_of_valueShapes_eq_nil : (qs : List Port) →
    Port.valueShapes qs = [] → (cs : Port.Values ℝ qs) →
    (P : TensorPack ℝ (Port.valueShapes qs)) → Port.Values.withValues qs cs P = cs
  | [], _, (), _ => rfl
  | ⟨k, _⟩ :: qs, hq, (c, cs), P => by
      cases k <;> (try cases ‹Port.Role›) <;> first
        | exact absurd hq (List.cons_ne_nil _ _)
        | exact congrArg (Prod.mk c) (withValues_of_valueShapes_eq_nil qs hq cs P)

/-- Tangents of inputs that are not value ports pair to `0`. -/
theorem Port.Tangents.dot_of_valueShapes_eq_nil : (qs : List Port) →
    Port.valueShapes qs = [] → (a b : Port.Tangents ℝ qs) → Port.Tangents.dot qs a b = 0
  | [], _, _, _ => rfl
  | ⟨k, _⟩ :: qs, hq, a, b => by
      cases k <;> (try cases ‹Port.Role›) <;> first
        | exact absurd hq (List.cons_ne_nil _ _)
        | exact (Port.Tangents.dot_cons_of_kind_ne_value (by intro h; cases h) a b).trans
            (dot_of_valueShapes_eq_nil qs hq a.2 b.2)

/-- The nested L2 product `s × (t₁ × (… × tₙ))` of tensors of the shapes `s :: Γ`, the tensor
itself for one shape. Its inner product is the sum of those of the components. -/
@[reducible] def Tensor.NestedL2 : Shape → List Shape → Type
  | s, [] => Tensor ℝ s
  | s, t :: Γ => WithLp 2 (Tensor ℝ s × Tensor.NestedL2 t Γ)

/-- The L2 norm of the nested product. -/
instance Tensor.NestedL2.instNormedAddCommGroup :
    (s : Shape) → (Γ : List Shape) → NormedAddCommGroup (Tensor.NestedL2 s Γ)
  | s, [] => inferInstanceAs (NormedAddCommGroup (Tensor ℝ s))
  | s, t :: Γ =>
      letI := Tensor.NestedL2.instNormedAddCommGroup t Γ
      inferInstanceAs (NormedAddCommGroup (WithLp 2 (Tensor ℝ s × Tensor.NestedL2 t Γ)))

/-- The inner product of the nested product, the sum of those of the components. -/
instance Tensor.NestedL2.instInnerProductSpace :
    (s : Shape) → (Γ : List Shape) → InnerProductSpace ℝ (Tensor.NestedL2 s Γ)
  | s, [] => inferInstanceAs (InnerProductSpace ℝ (Tensor ℝ s))
  | s, t :: Γ =>
      letI := Tensor.NestedL2.instNormedAddCommGroup t Γ
      letI := Tensor.NestedL2.instInnerProductSpace t Γ
      inferInstanceAs (InnerProductSpace ℝ (WithLp 2 (Tensor ℝ s × Tensor.NestedL2 t Γ)))

/-- The nested product is complete. -/
instance Tensor.NestedL2.instCompleteSpace :
    (s : Shape) → (Γ : List Shape) → CompleteSpace (Tensor.NestedL2 s Γ)
  | s, [] => inferInstanceAs (CompleteSpace (Tensor ℝ s))
  | s, t :: Γ =>
      letI := Tensor.NestedL2.instNormedAddCommGroup t Γ
      haveI := Tensor.NestedL2.instCompleteSpace t Γ
      inferInstanceAs (CompleteSpace (WithLp 2 (Tensor ℝ s × Tensor.NestedL2 t Γ)))

namespace Tensor.NestedL2

variable {qs : List Port}

/-- The leading value inputs of `xs`, on their nested L2 product. -/
@[reducible] def ofValues : (s : Shape) → (Γ : List Shape) →
    Port.Values ℝ (Port.leadingValues s Γ qs) → Tensor.NestedL2 s Γ
  | _, [], xs => xs.1
  | _, t :: Γ, xs => WithLp.toLp 2 (xs.1, ofValues t Γ xs.2)

/-- The tangents at the leading value inputs, on their nested L2 product. -/
@[reducible] def ofTangents : (s : Shape) → (Γ : List Shape) →
    Port.Tangents ℝ (Port.leadingValues s Γ qs) → Tensor.NestedL2 s Γ
  | _, [], dxs => dxs.1
  | _, t :: Γ, dxs => WithLp.toLp 2 (dxs.1, ofTangents t Γ dxs.2)

/-- The inputs of `xs` after the leading value inputs. -/
@[reducible] def rest : (s : Shape) → (Γ : List Shape) →
    Port.Values ℝ (Port.leadingValues s Γ qs) → Port.Values ℝ qs
  | _, [], xs => xs.2
  | _, t :: Γ, xs => rest t Γ xs.2

/-- The leading value inputs `p` followed by the inputs `cs`. -/
@[reducible] def values : (s : Shape) → (Γ : List Shape) → Tensor.NestedL2 s Γ →
    Port.Values ℝ qs → Port.Values ℝ (Port.leadingValues s Γ qs)
  | _, [], p, cs => (p, cs)
  | _, t :: Γ, p, cs => (p.fst, values t Γ p.snd cs)

/-- The first tensors of a pack of the value inputs, on their nested L2 product. -/
@[reducible] def ofPack : (s : Shape) → (Γ : List Shape) →
    TensorPack ℝ (Port.valueShapes (Port.leadingValues s Γ qs)) → Tensor.NestedL2 s Γ
  | _, [], P => P.head
  | _, t :: Γ, P => WithLp.toLp 2 (P.head, ofPack t Γ P.tail)

/-- The nested product read from the pack of the value inputs is that of the values. -/
theorem ofPack_valuePack : (s : Shape) → (Γ : List Shape) →
    (xs : Port.Values ℝ (Port.leadingValues s Γ qs)) →
    ofPack s Γ (Port.Values.valuePack _ xs) = ofValues s Γ xs
  | _, [], _ => rfl
  | _, t :: Γ, xs => congrArg (fun p => WithLp.toLp 2 (xs.1, p)) (ofPack_valuePack t Γ xs.2)

/-- The nested product read from the pack of the value tangents is that of the tangents. -/
theorem ofPack_toPack : (s : Shape) → (Γ : List Shape) →
    (dxs : Port.Tangents ℝ (Port.leadingValues s Γ qs)) →
    ofPack s Γ (Port.Tangents.toPack _ dxs) = ofTangents s Γ dxs
  | _, [], _ => rfl
  | _, t :: Γ, dxs => congrArg (fun p => WithLp.toLp 2 (dxs.1, p)) (ofPack_toPack t Γ dxs.2)

/-- Replacing the value inputs of `xs` by a pack puts its first tensors before the rest of `xs`,
when no input of `qs` is a value port. -/
theorem withValues_eq (hq : Port.valueShapes qs = []) : (s : Shape) → (Γ : List Shape) →
    (xs : Port.Values ℝ (Port.leadingValues s Γ qs)) →
    (P : TensorPack ℝ (Port.valueShapes (Port.leadingValues s Γ qs))) →
    Port.Values.withValues _ xs P = values s Γ (ofPack s Γ P) (rest s Γ xs)
  | _, [], xs, P => congrArg (Prod.mk P.head)
      (Port.Values.withValues_of_valueShapes_eq_nil qs hq xs.2 P.tail)
  | _, t :: Γ, xs, P => congrArg (Prod.mk P.head) (withValues_eq hq t Γ xs.2 P.tail)

/-- The inner product of the nested tangents is their pairing, when no input of `qs` is a value
port. -/
theorem inner_ofTangents (hq : Port.valueShapes qs = []) : (s : Shape) → (Γ : List Shape) →
    (a b : Port.Tangents ℝ (Port.leadingValues s Γ qs)) →
    inner ℝ (ofTangents s Γ a) (ofTangents s Γ b) = Port.Tangents.dot _ a b
  | _, [], a, b => by
      rw [Port.Tangents.dot_cons_value, Port.Tangents.dot_of_valueShapes_eq_nil qs hq, add_zero,
        Tensor.dot_eq_inner]
  | _, t :: Γ, a, b => by
      rw [Port.Tangents.dot_cons_value, ← inner_ofTangents hq t Γ a.2 b.2, Tensor.dot_eq_inner]
      exact WithLp.prod_inner_apply _ _

end Tensor.NestedL2

/-- The first tensor of a flattened context. -/
def CtxVec.headCLM (s : Shape) (Δ : List Shape) : CtxVec (s :: Δ) →L[ℝ] Tensor ℝ s :=
  CtxVec.getTensorCLM ⟨⟨0, Nat.zero_lt_succ _⟩, rfl⟩

/-- `CtxVec.headCLM` on a flattened pack reads its first tensor. -/
theorem CtxVec.headCLM_toVec {s : Shape} {Δ : List Shape} (P : TensorPack ℝ (s :: Δ)) :
    CtxVec.headCLM s Δ (TensorPack.toVec P) = P.head := by
  rw [CtxVec.headCLM, CtxVec.getTensorCLM_apply, TensorPack.ofVec_toVec]
  cases P
  rfl

/-- A flattened context without its first tensor. -/
def CtxVec.tailCLM (s : Shape) (Δ : List Shape) : CtxVec (s :: Δ) →L[ℝ] CtxVec Δ :=
  ContinuousLinearMap.snd ℝ _ _ ∘L (EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).toContinuousLinearMap

/-- `CtxVec.tailCLM` on a flattened pack reads the flattened pack of its other tensors. -/
theorem CtxVec.tailCLM_toVec {s : Shape} {Δ : List Shape} (P : TensorPack ℝ (s :: Δ)) :
    CtxVec.tailCLM s Δ (TensorPack.toVec P) = TensorPack.toVec P.tail := by
  cases P with
  | cons x xs =>
    exact congrArg Prod.snd ((EuclideanSpace.finAddEquivProd (𝕜 := ℝ)).apply_symm_apply
      (Tensor.toVec x, TensorPack.toVec xs))

/-- The leading value inputs of a flattened context, on their nested L2 product. -/
def CtxVec.nestedL2CLM (qs : List Port) : (s : Shape) → (Γ : List Shape) →
    CtxVec (Port.valueShapes (Port.leadingValues s Γ qs)) →L[ℝ] Tensor.NestedL2 s Γ
  | s, [] => CtxVec.headCLM s (Port.valueShapes qs)
  | s, t :: Γ =>
      (WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap ∘L
        ((CtxVec.headCLM s (Port.valueShapes (Port.leadingValues t Γ qs))).prod
          (CtxVec.nestedL2CLM qs t Γ ∘L CtxVec.tailCLM s _))

/-- `CtxVec.nestedL2CLM` at one value input reads the first tensor. -/
theorem CtxVec.nestedL2CLM_nil_apply (qs : List Port) (s : Shape)
    (v : CtxVec (Port.valueShapes (Port.leadingValues s [] qs))) :
    CtxVec.nestedL2CLM qs s [] v = CtxVec.headCLM s (Port.valueShapes qs) v := by
  rw [CtxVec.nestedL2CLM]
  rfl

/-- `CtxVec.nestedL2CLM` at more than one value input pairs the first tensor with the nested
product of the others. -/
theorem CtxVec.nestedL2CLM_cons_apply (qs : List Port) (s t : Shape) (Γ : List Shape)
    (v : CtxVec (Port.valueShapes (Port.leadingValues s (t :: Γ) qs))) :
    CtxVec.nestedL2CLM qs s (t :: Γ) v =
      WithLp.toLp 2 (CtxVec.headCLM s (Port.valueShapes (Port.leadingValues t Γ qs)) v,
        CtxVec.nestedL2CLM qs t Γ (CtxVec.tailCLM s _ v)) := by
  rw [CtxVec.nestedL2CLM]
  rfl

/-- `CtxVec.nestedL2CLM` on a flattened pack reads its first tensors. -/
theorem CtxVec.nestedL2CLM_toVec (qs : List Port) : (s : Shape) → (Γ : List Shape) →
    (P : TensorPack ℝ (Port.valueShapes (Port.leadingValues s Γ qs))) →
    CtxVec.nestedL2CLM qs s Γ (TensorPack.toVec P) = Tensor.NestedL2.ofPack s Γ P
  | s, [], P => (CtxVec.nestedL2CLM_nil_apply qs s _).trans (CtxVec.headCLM_toVec (Δ := _) P)
  | s, t :: Γ, P => (CtxVec.nestedL2CLM_cons_apply qs s t Γ _).trans <|
      congrArg (WithLp.toLp 2) <| Prod.ext (CtxVec.headCLM_toVec (Δ := _) P) <|
        (congrArg (CtxVec.nestedL2CLM qs t Γ) (CtxVec.tailCLM_toVec (Δ := _) P)).trans
          (CtxVec.nestedL2CLM_toVec qs t Γ _)

/-- `Op.Rule.HasPullbackAt.of_cert` for a rule of value inputs of shapes `s₀ :: Γ` followed by
inputs `qs` that are not value ports (frozen, detached, index tuples, Booleans or integers),
differentiated jointly in the value inputs on their nested L2 product (`Tensor.NestedL2`), the
statement of an operator's `derivative` certificate, with the other inputs fixed. `Γ` is given at
the call, as `[]` for one value input or `[_, _]` for three. -/
theorem Op.Rule.HasPullbackAt.of_cert_nested {s₀ : Shape} (Γ : List Shape) {qs rest : List Port}
    {s : Shape} {rule : Op.Rule ℝ (Port.leadingValues s₀ Γ qs) (.value s :: rest)}
    {units : Port.Tangents ℝ rest} {xs : Port.Values ℝ (Port.leadingValues s₀ Γ qs)}
    (cert : ∀ δ, DifferentiableAt ℝ
        (fun p : Tensor.NestedL2 s₀ Γ =>
          (rule.forward (Tensor.NestedL2.values s₀ Γ p (Tensor.NestedL2.rest s₀ Γ xs))).1)
        (Tensor.NestedL2.ofValues s₀ Γ xs) ∧
      Tensor.NestedL2.ofTangents s₀ Γ (rule.backward xs (δ, units)) =
        (fderiv ℝ (fun p : Tensor.NestedL2 s₀ Γ =>
          (rule.forward (Tensor.NestedL2.values s₀ Γ p (Tensor.NestedL2.rest s₀ Γ xs))).1)
          (Tensor.NestedL2.ofValues s₀ Γ xs)).adjoint δ)
    (hq : Port.valueShapes qs = [] := by rfl) :
    rule.HasPullbackAt units xs :=
  of_cert (CtxVec.nestedL2CLM qs s₀ Γ)
    ((CtxVec.nestedL2CLM_toVec qs s₀ Γ _).trans (Tensor.NestedL2.ofPack_valuePack s₀ Γ xs)) cert
    (fun v => by
      show (rule.forward (Port.Values.withValues _ xs (TensorPack.ofVec v))).1 = _
      rw [Tensor.NestedL2.withValues_eq hq, ← CtxVec.nestedL2CLM_toVec, TensorPack.toVec_ofVec])
    (fun dxs δ => by
      rw [CtxVec.nestedL2CLM_toVec, Tensor.NestedL2.ofPack_toPack,
        Tensor.NestedL2.inner_ofTangents hq])

/-! ### Pullbacks of graphs -/

/-- The inner product against a cast context is the inner product against the context cast back. -/
theorem CtxVec.inner_cast {Γ₁ Γ₂ : List Shape} (h : Γ₁ = Γ₂) (u : CtxVec Γ₁) (w : CtxVec Γ₂) :
    inner ℝ (CtxVec.cast h u) w = inner ℝ u (CtxVec.cast h.symm w) := by
  subst h
  rfl

/-- `snoc (unsnoc w) = w`. -/
theorem CtxVec.snoc_unsnoc {Γ : List Shape} {τ : Shape} (w : CtxVec (Γ ++ [τ])) :
    CtxVec.snoc (CtxVec.unsnoc w).1 (CtxVec.unsnoc w).2 = w := by
  rw [CtxVec.snoc, CtxVec.unsnoc, Prod.mk.eta, ContinuousLinearEquiv.symm_apply_apply,
    ← finCongr_symm (Tape.contextSize_snoc Γ τ), ← LinearIsometryEquiv.piLpCongrLeft_symm,
    LinearIsometryEquiv.symm_apply_apply]

/-- The inner product against an appended context is the sum of the inner products against its
prefix and its last block. -/
theorem CtxVec.inner_snoc {Γ : List Shape} {τ : Shape} (a : CtxVec Γ) (b : Vec (Shape.size τ))
    (w : CtxVec (Γ ++ [τ])) :
    inner ℝ (CtxVec.snoc a b) w =
      inner ℝ a (CtxVec.unsnoc w).1 + inner ℝ b (CtxVec.unsnoc w).2 := by
  conv_lhs => rw [← CtxVec.snoc_unsnoc w]
  rw [CtxVec.snoc, CtxVec.snoc, LinearIsometryEquiv.inner_map_map, Vec.inner_append]

namespace Tape

/-- At the environment `d`, the node's vectorized forward map has at `xV` a derivative whose
adjoint is its vectorized VJP there. -/
def NodeData.HasPullbackAt {Δ : Type} {Γ : List Shape} {τ : Shape} (node : NodeData ℝ Δ Γ τ)
    (d : Δ) (xV : CtxVec Γ) : Prop :=
  ∃ D, TorchLean.HasPullbackAt (node.forwardVec d) D (node.vjpVec d xV) xV

/-- At the environment `d`, every node of the graph has its pullback (`NodeData.HasPullbackAt`) at
the context it reads when the graph is evaluated from `xV`. -/
def GraphData.HasPullbackAt {Δ : Type} {Γ : List Shape} {ss : SnocList Shape}
    (g : GraphData ℝ Δ Γ ss) (d : Δ)
    (xV : CtxVec Γ) : Prop :=
  g.All fun previous node => node.HasPullbackAt d (GraphData.evalVec previous d xV)

namespace GraphData

variable {Δ : Type} {Γ : List Shape}

/-- The chain rule for the reverse pass: where every node has its pullback, the evaluation of the
graph has at `xV` a derivative whose adjoint is the reverse pass. -/
theorem HasPullbackAt.evalVec {ss : SnocList Shape} {g : GraphData ℝ Δ Γ ss} {d : Δ} {xV : CtxVec Γ}
    (h : g.HasPullbackAt d xV) :
    ∃ D, TorchLean.HasPullbackAt (g.evalVec d) D (g.backpropVec d xV) xV := by
  induction g with
  | nil =>
      let D : CtxVec Γ →L[ℝ] CtxVec (Γ ++ []) :=
        (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (finCongr (congrArg Tape.contextSize
          (List.append_nil Γ).symm))).toContinuousLinearEquiv.toContinuousLinearMap
      refine ⟨D, ⟨?_, fun u δ => ?_⟩⟩
      · change HasFDerivAt D D xV
        exact D.hasFDerivAt
      · change inner ℝ (CtxVec.cast (List.append_nil Γ).symm u) δ = _
        exact CtxVec.inner_cast _ u δ
  | @snoc ss τ g node ih =>
      obtain ⟨Dg, hDg⟩ := ih h.1
      obtain ⟨Dn, hDn⟩ := h.2
      let Dcast : CtxVec ((Γ ++ ss) ++ [τ]) →L[ℝ] CtxVec (Γ ++ (ss.snoc τ)) :=
        (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (finCongr (congrArg Tape.contextSize
          (SnocList.append_toList_snoc Γ ss τ)))).toContinuousLinearEquiv.toContinuousLinearMap
      refine ⟨Dcast ∘L CtxVec.snocCLM (Γ := Γ ++ ss) (τ := τ) ∘L Dg.prod (Dn ∘L Dg), ⟨?_,
        fun u δ => ?_⟩⟩
      · change HasFDerivAt (Dcast ∘ CtxVec.snocCLM (Γ := Γ ++ ss) (τ := τ) ∘
          fun x => (g.evalVec d x, node.forwardVec d (g.evalVec d x))) _ xV
        exact Dcast.hasFDerivAt.comp xV (CtxVec.snocCLM.hasFDerivAt.comp xV
          (hDg.hasFDerivAt.prodMk (hDn.hasFDerivAt.comp xV hDg.hasFDerivAt)))
      · show inner ℝ (CtxVec.cast (SnocList.append_toList_snoc Γ ss τ)
            (CtxVec.snoc (Dg u) (Dn (Dg u)))) δ =
          inner ℝ u (g.backpropVec d xV
            ((CtxVec.unsnoc (CtxVec.cast (SnocList.append_toList_snoc Γ ss τ).symm δ)).1 +
              node.vjpVec d (g.evalVec d xV)
                (CtxVec.unsnoc (CtxVec.cast (SnocList.append_toList_snoc Γ ss τ).symm δ)).2))
        rw [CtxVec.inner_cast, CtxVec.inner_snoc, hDn.inner_eq, ← inner_add_right, hDg.inner_eq]

/-- Where every node has its pullback, the reverse pass of the graph at `xV` is the adjoint of the
derivative of its evaluation. -/
theorem HasPullbackAt.backpropVec_eq_fderiv {ss : SnocList Shape} {g : GraphData ℝ Δ Γ ss} {d : Δ}
    {xV : CtxVec Γ} (h : g.HasPullbackAt d xV) (seedV : CtxVec (Γ ++ ss)) :
    g.backpropVec d xV seedV = (fderiv ℝ (g.evalVec d) xV).adjoint seedV := by
  obtain ⟨D, hD⟩ := h.evalVec
  rw [hD.hasFDerivAt.fderiv]
  exact hD.eq_adjoint seedV

end GraphData

end Tape

namespace TypedGraph.GraphM

open Tape

variable {Δ : Type} {shapes : List Shape}

namespace ResolvedArgs

/-- The values that the arguments read at the value ports are the tangents they read there. -/
theorem valuePack_read {α : Type} [Storage α] [Context α] (lookup : TensorLookup α shapes)
    (d : Δ) : (ps : List Port) → (xs : ResolvedArgs α Δ shapes ps) →
    Port.Values.valuePack ps (read lookup d ps xs) =
      Port.Tangents.toPack ps (tangents lookup ps xs)
  | [], () => rfl
  | ⟨.value, _⟩ :: ps, (_, xs) => congrArg (Pack.cons _) (valuePack_read lookup d ps xs)
  | ⟨.frozen, _⟩ :: ps, (.data _, xs) => valuePack_read lookup d ps xs
  | ⟨.frozen, _⟩ :: ps, (.ref _, xs) => valuePack_read lookup d ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => valuePack_read lookup d ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => valuePack_read lookup d ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => valuePack_read lookup d ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => valuePack_read lookup d ps xs

/-- Where the arguments read only value ports from the context, the values read from `lookup` are
those read from any `lookup'` with the value ports replaced by the tangents read from `lookup`. -/
theorem read_eq_withValues {α : Type} [Storage α] [Context α]
    (lookup lookup' : TensorLookup α shapes) (d : Δ) :
    (ps : List Port) → (xs : ResolvedArgs α Δ shapes ps) → Port.Args.ReadsOnlyValues ps xs →
    read lookup d ps xs =
      Port.Values.withValues ps (read lookup' d ps xs)
        (Port.Tangents.toPack ps (tangents lookup ps xs))
  | [], (), _ => rfl
  | ⟨.value, _⟩ :: ps, (_, xs), h =>
      congrArg (Prod.mk _) (read_eq_withValues lookup lookup' d ps xs h.2)
  | ⟨.frozen, _⟩ :: ps, (.data _, xs), h =>
      congrArg (Prod.mk _) (read_eq_withValues lookup lookup' d ps xs h.2)
  | ⟨.frozen, _⟩ :: _, (.ref _, _), h => False.elim h.1
  | ⟨.detached, _⟩ :: _, (_, _), h => False.elim h.1
  | ⟨.index _, _⟩ :: ps, (_, xs), h =>
      congrArg (Prod.mk _) (read_eq_withValues lookup lookup' d ps xs h.2)
  | ⟨.bool, _⟩ :: ps, (_, xs), h =>
      congrArg (Prod.mk _) (read_eq_withValues lookup lookup' d ps xs h.2)
  | ⟨.integer _ _, _⟩ :: ps, (_, xs), h =>
      congrArg (Prod.mk _) (read_eq_withValues lookup lookup' d ps xs h.2)

/-- The value ports of the arguments read from a flattened context, as a continuous linear map to
the flattened value inputs. -/
def gatherCLM : (ps : List Port) → ResolvedArgs ℝ Δ shapes ps →
    CtxVec shapes →L[ℝ] CtxVec (Port.valueShapes ps)
  | [], () => 0
  | ⟨.value, s⟩ :: ps, (i, xs) =>
      (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) (n := Shape.size s)
          (m := Tape.contextSize (Port.valueShapes ps))).symm.toContinuousLinearMap ∘L
        (CtxVec.getCLM i).prod (gatherCLM ps xs)
  | ⟨.frozen, _⟩ :: ps, (_, xs) => gatherCLM ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => gatherCLM ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => gatherCLM ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => gatherCLM ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => gatherCLM ps xs

/-- `gatherCLM` flattens the tangents that the arguments read from the unflattened context. -/
theorem gatherCLM_apply (yV : CtxVec shapes) : (ps : List Port) →
    (xs : ResolvedArgs ℝ Δ shapes ps) →
    gatherCLM ps xs yV =
      TensorPack.toVec (Port.Tangents.toPack ps (tangents (.ofPack (TensorPack.ofVec yV)) ps xs))
  | [], () => by
      ext i
      exact i.elim0
  | ⟨.value, s⟩ :: ps, (i, xs) => by
      show (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) (n := Shape.size s)
          (m := Tape.contextSize (Port.valueShapes ps))).symm
          (CtxVec.getCLM i yV, gatherCLM ps xs yV) =
        (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) (n := Shape.size s)
          (m := Tape.contextSize (Port.valueShapes ps))).symm
          (Tensor.toVec (getIdx (TensorPack.ofVec yV) i),
            TensorPack.toVec (Port.Tangents.toPack ps
              (tangents (.ofPack (TensorPack.ofVec yV)) ps xs)))
      rw [gatherCLM_apply yV ps xs, ← CtxVec.getTensorCLM_apply, CtxVec.toVec_getTensorCLM,
        CtxVec.getCLM_apply]
  | ⟨.frozen, _⟩ :: ps, (_, xs) => gatherCLM_apply yV ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => gatherCLM_apply yV ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => gatherCLM_apply yV ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => gatherCLM_apply yV ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => gatherCLM_apply yV ps xs

end ResolvedArgs

/-- The node of an operator whose rule carries a derivative certificate at the values it reads
from the flattened context `xV` has its pullback there, where it reads only value ports from the
context and no alias rule applies: the derivative is the certificate's, read through
`ResolvedArgs.gatherCLM`. -/
theorem opNode_hasPullbackAt {ins rest : List Port} {s : Shape}
    (rule : Op.Rule ℝ ins (.value s :: rest))
    (jvp : Port.Values ℝ ins → Port.Tangents ℝ ins → Port.Tangents ℝ (.value s :: rest))
    (units : Port.Tangents ℝ rest) (xs : ResolvedArgs ℝ Δ shapes ins)
    (halias : Tape.aliasOf rule (ResolvedArgs.ids ins xs) = none)
    (hreads : Port.Args.ReadsOnlyValues ins xs) (d : Δ) (xV : CtxVec shapes)
    (hcert : rule.HasPullbackAt units
      (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins xs)) :
    (opNode rule jvp units xs).HasPullbackAt d xV := by
  obtain ⟨D, hD⟩ := hcert
  have hx : ResolvedArgs.gatherCLM ins xs xV = TensorPack.toVec (Port.Values.valuePack ins
      (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins xs)) := by
    rw [ResolvedArgs.gatherCLM_apply, ← ResolvedArgs.valuePack_read]
  have hF : (opNode rule jvp units xs).forwardVec d = Tensor.toVec ∘
      rule.valueMap (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins xs) ∘
        ResolvedArgs.gatherCLM ins xs := by
    funext yV
    show Tensor.toVec (rule.forward
        (ResolvedArgs.read (.ofPack (TensorPack.ofVec yV)) d ins xs)).1 =
      Tensor.toVec (rule.forward (Port.Values.withValues ins
        (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins xs)
        (TensorPack.ofVec (ResolvedArgs.gatherCLM ins xs yV)))).1
    rw [ResolvedArgs.gatherCLM_apply, TensorPack.ofVec_toVec,
      ← ResolvedArgs.read_eq_withValues _ _ d ins xs hreads]
  refine ⟨(Tensor.toVecₗᵢ s).toContinuousLinearEquiv.toContinuousLinearMap ∘L D ∘L
    ResolvedArgs.gatherCLM ins xs, ⟨?_, fun u δ => ?_⟩⟩
  · rw [hF]
    have h := hD.hasFDerivAt
    rw [← hx] at h
    exact (Tensor.toVecₗᵢ s).toContinuousLinearEquiv.hasFDerivAt.comp xV
      (h.comp xV (ResolvedArgs.gatherCLM ins xs).hasFDerivAt)
  · obtain ⟨t, rfl⟩ : ∃ t, Tensor.toVec t = δ := ⟨Tensor.ofVec δ, Tensor.toVec_ofVec δ⟩
    show inner ℝ (Tensor.toVecₗᵢ s (D (ResolvedArgs.gatherCLM ins xs u))) (Tensor.toVecₗᵢ s t) =
      inner ℝ u (TensorPack.toVec ((opNode rule jvp units xs).vjp (TensorPack.ofVec xV) d
        (Tensor.ofVec (Tensor.toVec t))))
    rw [LinearIsometryEquiv.inner_map_map, Tensor.ofVec_toVec, hD.inner_eq,
      opNode_vjp rule jvp units xs halias]
    conv_rhs => rw [← TensorPack.toVec_ofVec u, ← TensorPack.dotList_eq_inner_toVec,
      ResolvedArgs.dotList_emit _ rule.order_perm, Port.Tangents.dot_eq_dotList_toPack,
      TensorPack.dotList_eq_inner_toVec]
    rw [ResolvedArgs.gatherCLM_apply]

/-- The node of a constant tensor has the pullback zero everywhere. -/
theorem constNode_hasPullbackAt {s : Shape} (t : Tensor ℝ s) (d : Δ) (xV : CtxVec shapes) :
    (constNode (Δ := Δ) (shapes := shapes) t).HasPullbackAt d xV :=
  ⟨0, ⟨by
      show HasFDerivAt (fun _ => Tensor.toVec t) _ _
      exact hasFDerivAt_const _ _,
    fun u δ => by
      show inner ℝ ((0 : CtxVec shapes →L[ℝ] Vec (Shape.size s)) u) δ =
        inner ℝ u (TensorPack.toVec ((Contributions.zero (α := ℝ) (shapes
          := shapes)).lookup.toPackAlong
          (TensorPack.ofVec xV)))
      rw [TensorLookup.toPackAlong_eq]
      change _ = inner ℝ u (TensorPack.toVec
        ((Contributions.zero (α := ℝ) (shapes := shapes)).dense ()))
      rw [Contributions.dense_zero, zero_apply, inner_zero_left, ← TensorPack.toVec_ofVec u,
        ← TensorPack.dotList_eq_inner_toVec, TensorPack.dotList_zero_right]⟩⟩

end TypedGraph.GraphM

/-! ### Smooth graphs and the builders that keep them smooth -/

namespace Tape.GraphData

variable {Δ : Type} {Γ : List Shape}

/-- Every node of the graph has its pullback (`NodeData.HasPullbackAt`) at every environment and
context. -/
def Smooth {ss : SnocList Shape} (g : GraphData ℝ Δ Γ ss) : Prop :=
  g.All fun _ node => ∀ d xV, node.HasPullbackAt d xV

/-- A smooth graph has its pullback at every environment and input. -/
theorem Smooth.hasPullbackAt {ss : SnocList Shape} {g : GraphData ℝ Δ Γ ss} (h : g.Smooth) (d : Δ)
    (xV : CtxVec Γ) : g.HasPullbackAt d xV :=
  SnocGraph.All.imp (fun _ _ hnode => hnode d _) h

/-- The reverse pass of a smooth graph is, at every environment and input, the adjoint of the
derivative of its evaluation. -/
theorem Smooth.backpropVec_eq_fderiv {ss : SnocList Shape} {g : GraphData ℝ Δ Γ ss} (h : g.Smooth)
    (d : Δ) (xV : CtxVec Γ) (seedV : CtxVec (Γ ++ ss)) :
    g.backpropVec d xV seedV = (fderiv ℝ (g.evalVec d) xV).adjoint seedV :=
  (h.hasPullbackAt d xV).backpropVec_eq_fderiv seedV

end Tape.GraphData

/-- An operator is smooth over `ℝ` when its rule at every capability record has no alias rule and
carries its derivative certificate at every input values. -/
def Op.Smooth {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest)) : Prop :=
  ∀ (caps : Op.Capabilities ℝ) rule, @Op.rule? ℝ _ _ caps _ _ op = some rule →
    rule.alias? = none ∧ ∀ units xs, rule.HasPullbackAt units xs

namespace TypedGraph.GraphM

variable {Δ : Type} {Γ : List Shape}

/-- Resolving the variables of the arguments keeps the kind of each, so the resolved arguments read
only value ports where the arguments do: resolving a frozen argument keeps its data. -/
theorem readsOnlyValues_resolve {ss : SnocList Shape} (shapes : ContextShapes Γ ss)
    (ps : List Port) (args : Args ℝ Δ ps) (xs : ResolvedArgs ℝ Δ (Γ ++ ss) ps)
    (h : resolve shapes ps args = .ok xs) :
    Port.Args.ReadsOnlyValues ps args → Port.Args.ReadsOnlyValues ps xs :=
  List.TProd.Forall.mapM_ok (fun ⟨k, _⟩ x _ hx hp => by
    cases k with
    | scalar r =>
        cases r with
        | frozen =>
            cases x with
            | data _ => cases hx; trivial
            | ref _ => exact (hp : False).elim
        | detached => exact (hp : False).elim
        | value => trivial
    | _ => trivial) ps args xs h

/-- A builder keeps smoothness when, run on a state whose graph is smooth, it ends, if it succeeds,
in a state whose graph is smooth. -/
def KeepsSmooth {β : Type} (m : WithData ℝ Δ Γ β) : Prop :=
  ∀ st b st', st.data.Smooth → m.run st = .ok (b, st') → st'.data.Smooth

namespace KeepsSmooth

/-- `pure` records nothing. -/
theorem pure {β : Type} (b : β) : KeepsSmooth (Pure.pure b : WithData ℝ Δ Γ β) := by
  intro st c st' h hrun
  cases hrun
  exact h

/-- A failure records nothing. -/
theorem throw {β : Type} (e : String) : KeepsSmooth (MonadExcept.throw e : WithData ℝ Δ Γ β) := by
  intro st c st' _ hrun
  cases hrun

/-- A sequence of builders that keep smoothness keeps it. -/
theorem bind {β γ : Type} {m : WithData ℝ Δ Γ β} {f : β → WithData ℝ Δ Γ γ}
    (hm : KeepsSmooth m) (hf : ∀ b, KeepsSmooth (f b)) : KeepsSmooth (m >>= f) := by
  intro st c st'' h hrun
  rw [StateT.run_bind] at hrun
  cases hm' : m.run st with
  | error e =>
      rw [hm'] at hrun
      cases hrun
  | ok p =>
      rw [hm'] at hrun
      exact hf p.1 _ _ _ (hm st p.1 p.2 h hm') hrun

/-- Mapping the result of a builder records nothing more. -/
theorem map {β γ : Type} {m : WithData ℝ Δ Γ β} (f : β → γ) (hm : KeepsSmooth m) :
    KeepsSmooth (f <$> m) := by
  rw [← bind_pure_comp]
  exact hm.bind fun b => pure (f b)

/-- A state update that keeps the graph smooth keeps smoothness. -/
theorem modify {f : StateWith ℝ Δ Γ → StateWith ℝ Δ Γ}
    (hf : ∀ st, st.data.Smooth → (f st).data.Smooth) :
    KeepsSmooth (MonadState.modifyGet fun st => ((), f st) : WithData ℝ Δ Γ Unit) := by
  intro st c st' h hrun
  cases hrun
  exact hf st h

/-- Recording a constant keeps smoothness: the node's pullback is zero. -/
theorem const {s : Shape} (t : Tensor ℝ s) : KeepsSmooth (GraphM.const (Δ := Δ) (Γ := Γ) t) := by
  intro st v st' h hrun
  rw [GraphM.const, push_run] at hrun
  cases hrun
  exact ⟨h, fun d xV => constNode_hasPullbackAt t d xV⟩

/-- Recording an operator keeps smoothness where its arguments read only value ports and its rule
has no alias rule and carries its derivative certificate at the values it reads. -/
theorem apply {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [supported : Op.Supported ℝ op] (args : Args ℝ Δ ins)
    (hreads : Port.Args.ReadsOnlyValues ins args)
    (hop : ∀ rule, @Op.rule? ℝ _ _ supported.caps _ _ op = some rule → rule.alias? = none ∧
      ∀ units (ss : SnocList Shape) (xs : ResolvedArgs ℝ Δ (Γ ++ ss) ins),
        resolve (.ofContext Γ ss) ins args = .ok xs →
        ∀ ctx d, rule.HasPullbackAt units (ResolvedArgs.read (.ofPack ctx) d ins xs)) :
    KeepsSmooth (GraphM.apply (Γ := Γ) op args) := by
  intro st v st' h hrun
  cases hcheck : op.check with
  | error e =>
      simp only [GraphM.apply, Op.checkedRule, hcheck, liftM, monadLift, MonadLift.monadLift,
        StateT.run] at hrun
      cases hrun
  | ok u =>
  cases hspec : @Op.rule? ℝ _ _ supported.caps _ _ op with
  | none =>
      simp only [GraphM.apply, Op.checkedRule, hcheck, hspec, liftM, monadLift,
        MonadLift.monadLift, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some rule =>
  obtain ⟨halias, hcert⟩ := hop rule hspec
  have hrule : ∀ missing, @Op.checkedRule ℝ _ _ supported.caps _ _ op missing = .ok rule :=
    fun _ => by unfold Op.checkedRule; rw [hcheck, hspec]; rfl
  cases hjvp : rule.jvp? with
  | none =>
      simp only [GraphM.apply, hrule, hjvp, liftM, monadLift, MonadLift.monadLift, StateT.run,
        Bind.bind, StateT.bind, StateT.lift, Except.bind, Pure.pure, Except.pure,
        MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some jvp =>
  cases hunits : unitTangents? (α := ℝ) rest with
  | none =>
      simp only [GraphM.apply, hrule, hjvp, hunits, liftM, monadLift, MonadLift.monadLift,
        StateT.run, Bind.bind, StateT.bind, StateT.lift, Except.bind, Pure.pure, Except.pure,
        MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some units =>
  cases hargs : resolve st.shapes ins args with
  | error e =>
      simp only [apply_eq_push op args hcheck hspec hjvp hunits, push_run, hargs, Except.map,
        reduceCtorEq] at hrun
  | ok xs =>
  rw [apply_run op args st hcheck hspec hjvp hunits hargs] at hrun
  cases hrun
  have hc := hcert units st.nodeShapes xs (Subsingleton.elim st.shapes (.ofContext _ _) ▸ hargs)
  have hal : Tape.aliasOf rule (ResolvedArgs.ids ins xs) = none := by
    simp only [Tape.aliasOf, halias, Option.bind_none]
  exact ⟨h, fun d xV => opNode_hasPullbackAt rule jvp units xs hal
    (readsOnlyValues_resolve st.shapes ins args xs hargs hreads) d xV (hc _ d)⟩

/-- Recording a smooth operator (`Op.Smooth`) on arguments that read only value ports keeps
smoothness. -/
theorem apply_smooth {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [Op.Supported ℝ op] (args : Args ℝ Δ ins) (hreads : Port.Args.ReadsOnlyValues ins args)
    (hop : op.Smooth) : KeepsSmooth (GraphM.apply (Γ := Γ) op args) :=
  apply op args hreads fun rule hrule =>
    ⟨(hop _ rule hrule).1, fun units _ _ _ _ _ => (hop _ rule hrule).2 units _⟩

end KeepsSmooth

/-- A builder that keeps smoothness records a smooth graph from the empty state. -/
theorem KeepsSmooth.run_smooth {β : Type} {m : WithData ℝ Δ Γ β} (hm : KeepsSmooth m)
    {b : β} {st : StateWith ℝ Δ Γ} (hrun : GraphM.run m = .ok (b, st)) : st.data.Smooth :=
  hm empty b st trivial hrun

end TypedGraph.GraphM

/-- The reverse pass of a graph whose nodes have their pullbacks at the inputs is the adjoint of
the derivative of its output there. -/
theorem TypedGraph.vjp_eq_fderiv_of_hasPullbackAt {Δ : Type} {Γ : List Shape}
    {τ : Shape} (graph : TypedGraph ℝ Γ τ Δ) (inputs : TensorPack ℝ Γ) (data : Δ)
    (seed : Tensor ℝ τ) (h : graph.nodes.HasPullbackAt data (TensorPack.toVec inputs)) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) := by
  obtain ⟨D, hD⟩ := h.evalVec
  have hforward : HasFDerivAt (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
      ((CtxVec.getCLM graph.output).comp D) (TensorPack.toVec inputs) :=
    ((CtxVec.getCLM graph.output).hasFDerivAt.comp _ hD.hasFDerivAt).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun x => by
        show _ = CtxVec.getCLM graph.output (graph.nodes.evalVec data x)
        rw [CtxVec.getCLM_apply, ← TensorPack.toVec_ofVec x, Tape.GraphData.evalVec_flattenCtx,
          CtxVec.get_toVec]
        simp only [TensorPack.ofVec_toVec, TypedGraph.forward])
  have seed_eq : (CtxVec.getCLM graph.output).adjoint (Tensor.toVec seed) =
      TensorPack.toVec (TensorPack.single graph.output seed) := by
    apply ext_inner_left ℝ
    intro x
    rw [ContinuousLinearMap.adjoint_inner_right, CtxVec.getCLM_apply, ← TensorPack.toVec_ofVec x,
      CtxVec.get_toVec, ← TensorPack.dotList_eq_inner_toVec, TensorPack.dotList_single,
      Tensor.dot_eq_inner_toVec]
  rw [hforward.fderiv, ContinuousLinearMap.adjoint_comp, ContinuousLinearMap.comp_apply, seed_eq,
    ← hD.eq_adjoint, TypedGraph.vjp_eq_backpropCtx graph inputs data seed (by rfl),
    ← Tape.GraphData.backpropVec_flattenCtx]

open TypedGraph.GraphM in
/-- Every graph lowered from a builder that keeps smoothness is smooth. -/
private theorem TypedGraph.GraphM.KeepsSmooth.lower_smooth {Δ : Type} {Γ : List Shape} {τ : Shape}
    {build : TypedGraph.GraphM.WithData ℝ Δ Γ (TypedGraph.GraphM.Var τ)}
    (hbuild : KeepsSmooth build) {graph : TypedGraph ℝ Γ τ Δ}
    (hlower : TypedGraph.lower build = .ok graph) : graph.nodes.Smooth := by
  unfold TypedGraph.lower at hlower
  cases hrun : GraphM.run build with
  | error e =>
      rw [hrun] at hlower
      cases hlower
  | ok p =>
      obtain ⟨outVar, st⟩ := p
      rw [hrun] at hlower
      cases hidx : Var.toIdx st.shapes outVar with
      | error e =>
          simp only [hidx, Bind.bind, Except.bind, reduceCtorEq] at hlower
      | ok output =>
          simp only [hidx, Bind.bind, Except.bind, Pure.pure, Except.pure, Except.ok.injEq]
            at hlower
          subst hlower
          exact hbuild.run_smooth hrun

open TypedGraph.GraphM in
/-- The reverse pass of the whole trace of every graph lowered from a builder that keeps
smoothness is the adjoint of the derivative of the trace's evaluation: for every program, at every
input, environment and seed over the inputs and every recorded node. -/
theorem TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth {Δ : Type} {Γ : List Shape} {τ : Shape}
    {build : TypedGraph.GraphM.WithData ℝ Δ Γ (TypedGraph.GraphM.Var τ)}
    (hbuild : KeepsSmooth build) {graph : TypedGraph ℝ Γ τ Δ}
    (hlower : TypedGraph.lower build = .ok graph) (data : Δ) (xV : CtxVec Γ)
    (seedV : CtxVec (Γ ++ graph.nodeShapes)) :
    graph.nodes.backpropVec data xV seedV =
      (fderiv ℝ (graph.nodes.evalVec data) xV).adjoint seedV :=
  (hbuild.lower_smooth hlower).backpropVec_eq_fderiv data xV seedV

open TypedGraph.GraphM in
/-- The reverse pass of every graph lowered from a builder that keeps smoothness is the adjoint of
the derivative of its output: for every program, at every input, environment and seed. -/
theorem TypedGraph.vjp_eq_fderiv_of_keepsSmooth {Δ : Type} {Γ : List Shape} {τ : Shape}
    {build : TypedGraph.GraphM.WithData ℝ Δ Γ (TypedGraph.GraphM.Var τ)}
    (hbuild : KeepsSmooth build) {graph : TypedGraph ℝ Γ τ Δ}
    (hlower : TypedGraph.lower build = .ok graph) (inputs : TensorPack ℝ Γ) (data : Δ)
    (seed : Tensor ℝ τ) :
    TensorPack.toVec (graph.vjp inputs data seed) =
      (fderiv ℝ (fun x => Tensor.toVec (graph.forward (TensorPack.ofVec x) data))
        (TensorPack.toVec inputs)).adjoint (Tensor.toVec seed) :=
  TypedGraph.vjp_eq_fderiv_of_hasPullbackAt graph inputs data seed
    ((hbuild.lower_smooth hlower).hasPullbackAt data _)

/-- An unrolled cell: `cell` maps an input to a trace and each transition of `steps` maps a trace
to the next input. Where `cell` is differentiable and each transition is differentiable at the
trace it reads, the last trace is differentiable in the first input. A transition need not be
differentiable elsewhere, as the absolute value of a coordinate that is nonzero in that trace. -/
theorem differentiableAt_unroll {C T : Type*} [NormedAddCommGroup C] [NormedSpace ℝ C]
    [NormedAddCommGroup T] [NormedSpace ℝ T] {cell : C → T} (hcell : Differentiable ℝ cell) :
    ∀ (steps : List (T → C)) (x : C), (∀ k (hk : k < steps.length), DifferentiableAt ℝ steps[k]
      (cell ((steps.take k).foldl (fun c step => step (cell c)) x))) →
      DifferentiableAt ℝ (fun x => cell (steps.foldl (fun c step => step (cell c)) x)) x
  | [], x, _ => hcell x
  | step :: rest, x, hsteps => by
      have hrest := differentiableAt_unroll hcell rest (step (cell x)) fun k hk =>
        hsteps (k + 1) (Nat.succ_lt_succ hk)
      have hcomp := hrest.comp x ((hsteps 0 (Nat.succ_pos _)).comp x (hcell x))
      exact hcomp

open TypedGraph.GraphM in
/-- `differentiableAt_unroll` at the evaluation of a graph lowered from a builder that keeps
smoothness, such as the step of the Elman cell (`KeepsSmooth.rnnCell`): the trace holds the graph's
inputs and every node output, and each transition maps it to the inputs of the next step. -/
theorem TypedGraph.differentiableAt_unroll_of_keepsSmooth {Δ : Type} {Γ : List Shape} {τ : Shape}
    {build : TypedGraph.GraphM.WithData ℝ Δ Γ (TypedGraph.GraphM.Var τ)}
    (hbuild : KeepsSmooth build) {graph : TypedGraph ℝ Γ τ Δ}
    (hlower : TypedGraph.lower build = .ok graph) (data : Δ)
    (steps : List (CtxVec (Γ ++ graph.nodeShapes) → CtxVec Γ)) (x : CtxVec Γ)
    (hsteps : ∀ k (hk : k < steps.length), DifferentiableAt ℝ steps[k]
      (graph.nodes.evalVec data
        ((steps.take k).foldl (fun c step => step (graph.nodes.evalVec data c)) x))) :
    DifferentiableAt ℝ (fun x => graph.nodes.evalVec data
      (steps.foldl (fun c step => step (graph.nodes.evalVec data c)) x)) x :=
  have hsmooth := hbuild.lower_smooth hlower
  differentiableAt_unroll (fun xV =>
    (hsmooth.hasPullbackAt data xV).evalVec.choose_spec.hasFDerivAt.differentiableAt) steps x hsteps

end

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.FDeriv.TensorVectorization
public import TorchLean.NN.Tape.AdjointOp
public import TorchLean.NN.Tape.Graph
public import TorchLean.NN.TypedGraph.GraphM.Apply
public import TorchLean.Tensor.Euclidean
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Tape nodes from operator arms

We build the tape node of an operator arm with one value output once, for every arm.
`Tape.LawfulNode.ofArm` takes the arm's arguments as the typed graph resolves them: a context entry
for a value or detached port or a frozen reference, data of the environment for frozen data and for
an index, Boolean or integer port. It reads the inputs and their tangents as the typed graph does
(`TypedGraph.GraphM.ResolvedArgs.read` and `tangents`; over `ℝ` the detaching of frozen and
detached inputs is the identity, `Tensor.detach_real`), runs the arm's `forward` and `backward`,
emits the pullback's contributions into the context (`ResolvedArgs.emit`), and takes as JVP any map
that a proof `adj` shows adjoint to the arm's pullback. `ResolvedArgs.dotList_emit` states that the
emission is adjoint to reading the tangents. The pairing of input tangents `Port.Tangents.dot` sums
the pairing of one port `Port.dot` over the inputs, and the contributions pair with a context
tangent through `ResolvedArgs.dotList_contribution?`, the statement at one input.
`Op.Rule.adjoint_of_cert` produces `adj` from a derivative certificate of the arm (`op_cert`), with
the certificate's derivative as the JVP. An `algebraic` certificate of the arm, the adjointness of
its own forward-mode rule `jvp?` (`Op.log_jvp_adjoint` and the others), is `adj` for that rule.

`Tape.NodeData.FDerivCorrect.ofArm` and `Tape.NodeData.FDerivCorrectAt.ofArm` turn a derivative
certificate of the arm into the Fréchet derivative of its node, everywhere or at one point, for any
value ports and any space of the certificate: a continuous linear map reads the varying inputs from
the context as a point of that space. `Tape.NodeData.forwardVec_of_map` and
`Tape.NodeData.forwardVec_of_zipWith` give the vectorized forward map of any node that acts
entrywise on one or two context entries.
-/

@[expose] public section

namespace TorchLean

open Tensor (dotProduct)

noncomputable section

open TensorPack (getIdx)

/-- Over `ℝ` detaching a tensor is the identity, since `Algebraic.detach?` is `none` there, so
`TypedGraph.GraphM.ResolvedArgs.read` preserves the values of frozen and detached inputs over
`ℝ`. -/
@[simp] theorem Tensor.detach_real {s : Shape} (x : Tensor ℝ s) : Tensor.detach x = x :=
  rfl

/-- The pairing of two tangents of one port: `dotProduct` at a value port, `0` at the others. -/
def Port.dot : (p : Port) → p.Tangent ℝ → p.Tangent ℝ → ℝ
  | ⟨.value, _⟩, a, b => Tensor.dotProduct a b
  | ⟨.frozen, _⟩, _, _ | ⟨.detached, _⟩, _, _ | ⟨.index _, _⟩, _, _ | ⟨.bool, _⟩, _, _
  | ⟨.integer _ _, _⟩, _, _ => 0

/-- A port that is not a value port pairs to `0`. -/
theorem Port.dot_of_kind_ne_value {p : Port} (h : p.kind ≠ .value) (a b : p.Tangent ℝ) :
    p.dot a b = 0 := by
  obtain ⟨k, s⟩ := p
  cases k <;> (try cases ‹Port.Role›) <;> first | exact absurd rfl h | rfl

namespace Port.Tangents

/-- The pairing of two tangents of an arm's inputs: the sum of the pairings at each port
(`Port.dot`), so of `dotProduct` over its value ports. -/
def dot (ins : List Port) (a b : Port.Tangents ℝ ins) : ℝ :=
  (List.TProd.toList (fun _ r => r) ins
    (List.TProd.zipWith (δ := fun _ => ℝ) (fun p => p.dot) ins a b)).sum

/-- The pairing of no inputs is `0`. -/
@[simp] theorem dot_nil (a b : Port.Tangents ℝ []) : dot [] a b = 0 :=
  rfl

/-- The pairing at a value port, for tangents that are not written as pairs. -/
@[simp] theorem dot_cons_value {s : Shape} {ps : List Port}
    (a b : Port.Tangents ℝ (.value s :: ps)) :
    dot (.value s :: ps) a b = Tensor.dotProduct a.1 b.1 + dot ps a.2 b.2 :=
  rfl

/-- A port that is not a value port adds nothing to the pairing. -/
@[simp] theorem dot_cons_of_kind_ne_value {p : Port} {ps : List Port} (h : p.kind ≠ .value)
    (a b : Port.Tangents ℝ (p :: ps)) : dot (p :: ps) a b = dot ps a.2 b.2 :=
  (congrArg (· + dot ps a.2 b.2) (p.dot_of_kind_ne_value h a.1 b.1)).trans (zero_add _)

end Port.Tangents

namespace TypedGraph.GraphM.ResolvedArgs

open Tape (Contributions)

variable {shapes : List Shape} {Frozen : Shape → Type}
  {Data : (β : Type) → [Storage β] → Shape → Type}

/-- The pairing of a context with contributions added left to right from the first is the sum of
its pairings with each. -/
theorem dotList_foldl_add (dctx : TensorPack ℝ shapes) :
    (cs : List (Contributions ℝ shapes)) → (c : Contributions ℝ shapes) →
    TensorPack.dotList dctx ((cs.foldl Contributions.add c).dense ()) =
      TensorPack.dotList dctx (c.dense ()) +
        (cs.map fun c => TensorPack.dotList dctx (c.dense ())).sum
  | [], _ => (add_zero _).symm
  | c' :: cs, c => by
      rw [List.foldl_cons, dotList_foldl_add dctx cs (Contributions.add c c'), List.map_cons,
        List.sum_cons, ← add_assoc]
      rw [Contributions.dense_add]
      exact congrArg (· + _) (TensorPack.dotList_add_right dctx (c.dense ()) (c'.dense ()))

/-- The pairing of a context with the emitted contributions is the sum of its pairings with the
contribution of each input in the order `order`. -/
theorem dotList_emit_eq_sum {ins : List Port} (order : List (Fin ins.length))
    (xs : Port.Args (Idx shapes) Frozen ins Data) (gs : Port.Grads ℝ ins)
    (dctx : TensorPack ℝ shapes) :
    TensorPack.dotList dctx ((emit order xs gs).dense ()) =
      ((order.filterMap fun i => ((contributions ins xs gs)[i.val]?).join).map
        fun c => TensorPack.dotList dctx (c.dense ())).sum := by
  unfold emit
  generalize order.filterMap (fun i => ((contributions ins xs gs)[i.val]?).join) = L
  cases L with
  | nil =>
      rw [Contributions.dense_zero]
      exact TensorPack.dotList_zero_right dctx
  | cons c cs =>
      rw [List.map_cons, List.sum_cons]
      exact dotList_foldl_add dctx cs c

/-- The sum over the kept entries of a `filterMap` is the sum over all entries, with `0` at those
it drops. -/
theorem sum_map_filterMap {ι C : Type} (F : ι → Option C) (h : C → ℝ) : (l : List ι) →
    ((l.filterMap F).map h).sum = (l.map fun i => (F i).elim 0 h).sum
  | [] => rfl
  | i :: l => by
      have ih := sum_map_filterMap F h l
      rcases hF : F i with _ | c <;> simp [hF, ih]

/-- The sum of `f` over the entries of `l` read by position is the sum of `f` over the entries. -/
theorem sum_finRange_getElem? {β : Type} (f : Option β → ℝ) (l : List β) {n : Nat}
    (hn : l.length = n) :
    ((List.finRange n).map fun i => f l[i.val]?).sum = (l.map fun b => f (some b)).sum := by
  subst hn
  induction l with
  | nil => rfl
  | cons b l ih =>
      show ((List.finRange (l.length + 1)).map fun i => f (b :: l)[i.val]?).sum =
        f (some b) + (l.map fun b => f (some b)).sum
      rw [List.finRange_succ, List.map_cons, List.map_map, List.sum_cons, ← ih]
      congr 1

/-- The contribution of the dense pullback `g` at one input pairs with a context tangent as `g`
pairs with the tangent the argument reads from it. -/
theorem dotList_contribution? (dctx : TensorPack ℝ shapes) : (p : Port) →
    (x : Port.Slot (Idx shapes) Frozen (Idx shapes) Data p) → (g : p.Tangent ℝ) →
    (contribution? p x (p.select true g)).elim 0 (fun c => TensorPack.dotList dctx (c.dense ())) =
      p.dot (Port.Slot.map (Tape.TensorLookup.ofPack dctx).read (fun _ => ()) (fun _ => ())
        (fun _ => ()) p x) g
  | ⟨.value, _⟩, i, g => by
      show TensorPack.dotList dctx ((Contributions.single i g).dense ()) = _
      rw [Contributions.dense_single]
      exact TensorPack.dotList_single dctx i g
  | ⟨.frozen, _⟩, _, _ | ⟨.detached, _⟩, _, _ | ⟨.index _, _⟩, _, _ | ⟨.bool, _⟩, _, _
  | ⟨.integer _ _, _⟩, _, _ => rfl

/-- The contributions of the dense pullback `gs` at every input pair with a context tangent as
`gs` pairs with the tangents the arguments read from it: `dotList_contribution?` at each input. -/
theorem sum_contributions (dctx : TensorPack ℝ shapes) : (ps : List Port) →
    (xs : Port.Args (Idx shapes) Frozen ps Data) → (gs : Port.Tangents ℝ ps) →
    ((contributions ps xs (Port.Tangents.select ps (Port.Flags.all ps) gs)).map
        fun o => o.elim 0 fun c => TensorPack.dotList dctx (c.dense ())).sum =
      Port.Tangents.dot ps (tangents (.ofPack dctx) ps xs) gs
  | [], (), () => rfl
  | p :: ps, (x, xs), (g, gs) =>
      congrArg₂ (· + ·) (dotList_contribution? dctx p x g) (sum_contributions dctx ps xs gs)

/-- Emitting the contributions of the dense pullback `gs` at every input, in an order that lists
every input once, is adjoint to reading the input tangents: they pair with a context tangent as
`gs` pairs with the tangents the arguments read from it. -/
theorem dotList_emit {ins : List Port} (order : List (Fin ins.length))
    (horder : order.Perm (List.finRange ins.length)) (xs : Port.Args (Idx shapes) Frozen ins Data)
    (gs : Port.Tangents ℝ ins) (dctx : TensorPack ℝ shapes) :
    TensorPack.dotList dctx
        ((emit order xs (Port.Tangents.select ins (Port.Flags.all ins) gs)).dense ()) =
      Port.Tangents.dot ins (tangents (.ofPack dctx) ins xs) gs := by
  rw [dotList_emit_eq_sum, sum_map_filterMap, (horder.map _).sum_eq,
    sum_finRange_getElem? (fun o => o.join.elim 0 fun c => TensorPack.dotList dctx (c.dense ()))
      (contributions ins xs (Port.Tangents.select ins (Port.Flags.all ins) gs))
      (List.TProd.length_toList _ ins _)]
  exact sum_contributions dctx ins xs gs

end TypedGraph.GraphM.ResolvedArgs

open TypedGraph.GraphM

namespace Tape.LawfulNode

/-- The tape node of an operator arm with one value output, on the resolved arguments `args`: its
forward map is the arm's `forward` of the inputs they read, its VJP the arm's `backward` emitted at
the value ports in port order, and `adj` gives its JVP. -/
def ofArm {Δ : Type} {Γ : List Shape} {ins : List Port} {τ : Shape}
    (op : Op ins [.value τ]) (h : (op.rule? (α := ℝ)).isSome = true)
    (args : ResolvedArgs ℝ Δ Γ ins)
    {jvp : Port.Values ℝ ins → Port.Tangents ℝ ins → Tensor ℝ τ}
    (adj : ∀ xs dxs (δ : Tensor ℝ τ), Tensor.dotProduct (jvp xs dxs) δ =
      Port.Tangents.dot ins dxs (((op.rule? (α := ℝ)).get h).backward xs (δ, ()))) :
    Tape.LawfulNode (α := ℝ) Δ Γ τ where
  forward ctx d := (((op.rule? (α := ℝ)).get h).forward
    (ResolvedArgs.read (.ofPack ctx) d ins args)).1
  jvp ctx dctx d := jvp (ResolvedArgs.read (.ofPack ctx) d ins args)
    (ResolvedArgs.tangents (.ofPack dctx) ins args)
  vjp ctx d δ := (ResolvedArgs.emit (List.finRange ins.length) args
    (Port.Tangents.select ins (Port.Flags.all ins) (((op.rule? (α := ℝ)).get h).backward
      (ResolvedArgs.read (.ofPack ctx) d ins args) (δ, ())))).dense ()
  jvp_vjp_adjoint := by
    intro ctx dctx _ δ
    show Tensor.dotProduct _ δ = _
    rw [ResolvedArgs.dotList_emit _ (List.Perm.refl _)]
    exact adj _ _ δ

/-- The vectorized forward map of an arm's node is the arm's forward map on the inputs read from
the context. -/
@[simp] theorem forwardVec_ofArm {Δ : Type} {Γ : List Shape} {ins : List Port} {τ : Shape}
    {op : Op ins [.value τ]} {h : (op.rule? (α := ℝ)).isSome = true}
    {args : ResolvedArgs ℝ Δ Γ ins}
    {jvp : Port.Values ℝ ins → Port.Tangents ℝ ins → Tensor ℝ τ}
    {adj : ∀ xs dxs (δ : Tensor ℝ τ), Tensor.dotProduct (jvp xs dxs) δ =
      Port.Tangents.dot ins dxs (((op.rule? (α := ℝ)).get h).backward xs (δ, ()))}
    (d : Δ) (xV : CtxVec Γ) :
    (ofArm (Δ := Δ) op h args adj).forwardVec d xV =
      Tensor.toVec (((op.rule? (α := ℝ)).get h).forward
        (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins args)).1 :=
  rfl

end Tape.LawfulNode

namespace Tape.NodeData

/-- A node whose forward map applies `f` to every entry of the context entry `idx`: its vectorized
forward map applies `f` to every coordinate of the block of `idx`. -/
theorem forwardVec_of_map {Δ : Type} {Γ : List Shape} {s : Shape}
    {node : Tape.NodeData ℝ Δ Γ s} (idx : Idx Γ s) (f : ℝ → ℝ)
    (hF : ∀ ctx d, node.forward ctx d = Tensor.map f (getIdx ctx idx) := by intros; rfl)
    (d : Δ) (xV : CtxVec Γ) :
    node.forwardVec d xV = WithLp.toLp 2 fun i => f (CtxVec.get idx xV i) := by
  apply PiLp.ext
  intro i
  dsimp only
  rw [← CtxVec.toVec_getTensorCLM, CtxVec.getTensorCLM_apply]
  show Tensor.toVec (node.forward (TensorPack.ofVec xV) d) i = _
  rw [hF, Tensor.toVec_apply, Tensor.toVec_apply]
  exact Tensor.map_apply f _ _

/-- A node whose forward map combines the context entries `a` and `b` entrywise by `f`: its
vectorized forward map combines the coordinates of their blocks by `f`. -/
theorem forwardVec_of_zipWith {Δ : Type} {Γ : List Shape} {s : Shape}
    {node : Tape.NodeData ℝ Δ Γ s} (a b : Idx Γ s) (f : ℝ → ℝ → ℝ)
    (hF : ∀ ctx d, node.forward ctx d = Tensor.zipWith f (getIdx ctx a) (getIdx ctx b) := by
      intros; rfl)
    (d : Δ) (xV : CtxVec Γ) :
    node.forwardVec d xV = WithLp.toLp 2 fun i => f (CtxVec.get a xV i) (CtxVec.get b xV i) := by
  apply PiLp.ext
  intro i
  dsimp only
  rw [← CtxVec.toVec_getTensorCLM a, ← CtxVec.toVec_getTensorCLM b,
    CtxVec.getTensorCLM_apply, CtxVec.getTensorCLM_apply]
  show Tensor.toVec (node.forward (TensorPack.ofVec xV) d) i = _
  rw [hF, Tensor.toVec_apply, Tensor.toVec_apply, Tensor.toVec_apply]
  exact Tensor.zipWith_apply f _ _ _

/-- A node whose forward map applies `F` to the context entry `idx`: its vectorized forward map
applies `F` to the block of `idx` read as a tensor. -/
theorem forwardVec_of_entry {Δ : Type} {Γ : List Shape} {s τ : Shape}
    {node : Tape.NodeData ℝ Δ Γ τ} (idx : Idx Γ s) (F : Tensor ℝ s → Tensor ℝ τ)
    (hF : ∀ ctx d, node.forward ctx d = F (getIdx ctx idx) := by intros; rfl)
    (d : Δ) (xV : CtxVec Γ) :
    node.forwardVec d xV = Tensor.toVec (F (Tensor.ofVec (CtxVec.get idx xV))) := by
  show Tensor.toVec (node.forward (TensorPack.ofVec xV) d) = _
  rw [hF, CtxVec.getIdx_unflattenCtx]

end Tape.NodeData

namespace Op.Rule

/-- A derivative certificate of an arm at every input gives the adjointness of the arm, with the
certificate's derivative as JVP. The certificate is on any space `V` of the inputs it varies, one
tensor or the L2 product of several as `op_cert` states it, and `pack` places the tangents of those
inputs in `V`; `hpullback` says that they pair with the certificate's pullback `B` as with the
arm's. -/
theorem adjoint_of_cert {ins : List Port} {τ : Shape} {rule : Op.Rule ℝ ins [.value τ]}
    {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
    (pack : Port.Tangents ℝ ins → V) {F : Port.Values ℝ ins → V → Tensor ℝ τ}
    {D : Port.Values ℝ ins → V →L[ℝ] Tensor ℝ τ} {x : Port.Values ℝ ins → V}
    {B : Port.Values ℝ ins → Tensor ℝ τ → V}
    (cert : ∀ xs δ, HasFDerivAt (F xs) (D xs) (x xs) ∧
      B xs δ = (fderiv ℝ (F xs) (x xs)).adjoint δ)
    (hpullback : ∀ xs dxs δ, Port.Tangents.dot ins dxs (rule.backward xs (δ, ())) =
      inner ℝ (pack dxs) (B xs δ) := by
        intros
        simp (disch := decide) only [Port.Tangents.dot_cons_value,
          Port.Tangents.dot_cons_of_kind_ne_value, Port.Tangents.dot_nil]
        simp [Tensor.dot_eq_inner] <;> rfl) :
    ∀ xs dxs δ, Tensor.dotProduct (D xs (pack dxs)) δ =
      Port.Tangents.dot ins dxs (rule.backward xs (δ, ())) := by
  intro xs dxs δ
  obtain ⟨hD, hB⟩ := cert xs δ
  rw [hpullback, hB, hD.fderiv, Tensor.dot_eq_inner, ContinuousLinearMap.adjoint_inner_right]

end Op.Rule

/-! ### Derivatives of `ofArm` nodes -/

/-- A node whose vectorized forward map is `Tensor.toVec ∘ F ∘ L` has the derivative
`Tensor.toVec ∘ D ∘ L` at `xV` when `F` has derivative `D` at `L xV` with adjoint `B`, and the
node's JVP pairs with every cotangent `δ` as `L` pairs with `B δ`. -/
def Tape.NodeData.FDerivCorrectAt.ofAdjoint {Δ : Type} {Γ : List Shape} {τ : Shape}
    {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
    {node : NodeData ℝ Δ Γ τ} {d : Δ} {xV : CtxVec Γ}
    (L : CtxVec Γ →L[ℝ] V) {F : V → Tensor ℝ τ} {D : V →L[ℝ] Tensor ℝ τ}
    {B : Tensor ℝ τ → V}
    (hforward : ∀ yV, node.forwardVec d yV = Tensor.toVec (F (L yV)))
    (hjvp : ∀ dxV δ, inner ℝ (node.jvpVec d xV dxV) (Tensor.toVec δ) = inner ℝ (L dxV) (B δ))
    (cert : ∀ δ, HasFDerivAt F D (L xV) ∧ B δ = (fderiv ℝ F (L xV)).adjoint δ) :
    Tape.NodeData.FDerivCorrectAt node d xV where
  deriv := (Tensor.toVecₗᵢ τ).toContinuousLinearEquiv.toContinuousLinearMap ∘L D ∘L L
  hasFDerivAt := by
    rw [show node.forwardVec d = fun yV => Tensor.toVec (F (L yV)) from funext hforward]
    exact (Tensor.toVecₗᵢ τ).toContinuousLinearEquiv.hasFDerivAt.comp xV
      ((cert 0).1.comp xV L.hasFDerivAt)
  jvp_eq dxV := by
    apply ext_inner_right ℝ
    intro w
    obtain ⟨δ, rfl⟩ := (Tensor.toVecₗᵢ τ).surjective w
    obtain ⟨hD, hB⟩ := cert δ
    rw [Tensor.toVecₗᵢ_apply, hjvp, hB, hD.fderiv, ContinuousLinearMap.adjoint_inner_right]
    exact ((Tensor.toVecₗᵢ τ).inner_map_map (D (L dxV)) δ).symm

/-- The derivative certificate of an arm at the inputs read from `xV` gives the derivative of its
node at `xV`. `read` reads the inputs that the certificate varies from a context, as a point of its
space `V`, and the certificate is at the point `x` read from `xV`. `hforward` says that its map `F`
is the arm's forward map of what `read` reads, and `hpullback` that `read` pairs with its pullback
`B` as the node's tangents pair with the arm's pullback. -/
def Tape.NodeData.FDerivCorrectAt.ofArm {Δ : Type} {Γ : List Shape} {ins : List Port} {τ : Shape}
    {op : Op ins [.value τ]} {h : (op.rule? (α := ℝ)).isSome = true}
    {args : ResolvedArgs ℝ Δ Γ ins}
    {jvp : Port.Values ℝ ins → Port.Tangents ℝ ins → Tensor ℝ τ}
    {adj : ∀ xs dxs (δ : Tensor ℝ τ), Tensor.dotProduct (jvp xs dxs) δ =
      Port.Tangents.dot ins dxs (((op.rule? (α := ℝ)).get h).backward xs (δ, ()))}
    {d : Δ} {xV : CtxVec Γ} {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [CompleteSpace V] (read : CtxVec Γ →L[ℝ] V) {F : V → Tensor ℝ τ} {D : V →L[ℝ] Tensor ℝ τ}
    {x : V} {B : Tensor ℝ τ → V}
    (cert : ∀ δ, HasFDerivAt F D x ∧ B δ = (fderiv ℝ F x).adjoint δ)
    (hx : read xV = x := by rfl)
    (hforward : ∀ yV, (((op.rule? (α := ℝ)).get h).forward
      (ResolvedArgs.read (.ofPack (TensorPack.ofVec yV)) d ins args)).1 = F (read yV) := by
        intro; simp [TypedGraph.GraphM.ResolvedArgs.read, List.TProd.map, Port.Slot.map,
          Tape.TensorLookup.ofPack])
    (hpullback : ∀ dxV δ,
      Port.Tangents.dot ins (ResolvedArgs.tangents (.ofPack (TensorPack.ofVec dxV)) ins args)
        (((op.rule? (α := ℝ)).get h).backward
          (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins args) (δ, ())) =
      inner ℝ (read dxV) (B δ) := by
        intros
        simp (disch := decide) only [Port.Tangents.dot_cons_value,
          Port.Tangents.dot_cons_of_kind_ne_value, Port.Tangents.dot_nil]
        simp [TypedGraph.GraphM.ResolvedArgs.read, TypedGraph.GraphM.ResolvedArgs.tangents,
          List.TProd.map, Port.Slot.map, Tape.TensorLookup.ofPack, Tensor.dot_eq_inner]) :
    Tape.NodeData.FDerivCorrectAt (LawfulNode.ofArm (Δ := Δ) op h args adj).toNodeData d xV :=
  Tape.NodeData.FDerivCorrectAt.ofAdjoint (D := D) (B := B) read
    (fun yV => congrArg Tensor.toVec (hforward yV))
    (fun dxV δ => by
      show inner ℝ (Tensor.toVec (jvp (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins args)
        (ResolvedArgs.tangents (.ofPack (TensorPack.ofVec dxV)) ins args)))
          (Tensor.toVec δ) = _
      rw [← Tensor.dot_eq_inner_toVec, adj, hpullback])
    (by rw [hx]; exact cert)

/-- A derivative certificate of an arm at every point of its space `V` gives the derivative of its
node everywhere, `read`, `hforward` and `hpullback` as in `FDerivCorrectAt.ofArm`. -/
def Tape.NodeData.FDerivCorrect.ofArm {Δ : Type} {Γ : List Shape} {ins : List Port} {τ : Shape}
    {op : Op ins [.value τ]} {h : (op.rule? (α := ℝ)).isSome = true}
    {args : ResolvedArgs ℝ Δ Γ ins}
    {jvp : Port.Values ℝ ins → Port.Tangents ℝ ins → Tensor ℝ τ}
    {adj : ∀ xs dxs (δ : Tensor ℝ τ), Tensor.dotProduct (jvp xs dxs) δ =
      Port.Tangents.dot ins dxs (((op.rule? (α := ℝ)).get h).backward xs (δ, ()))}
    {d : Δ} {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]
    (read : CtxVec Γ →L[ℝ] V) {F : V → Tensor ℝ τ} {D : V → V →L[ℝ] Tensor ℝ τ}
    {B : V → Tensor ℝ τ → V}
    (cert : ∀ v δ, HasFDerivAt F (D v) v ∧ B v δ = (fderiv ℝ F v).adjoint δ)
    (hforward : ∀ yV, (((op.rule? (α := ℝ)).get h).forward
      (ResolvedArgs.read (.ofPack (TensorPack.ofVec yV)) d ins args)).1 = F (read yV) := by
        intro; simp [TypedGraph.GraphM.ResolvedArgs.read, List.TProd.map, Port.Slot.map,
          Tape.TensorLookup.ofPack])
    (hpullback : ∀ xV dxV δ,
      Port.Tangents.dot ins (ResolvedArgs.tangents (.ofPack (TensorPack.ofVec dxV)) ins args)
        (((op.rule? (α := ℝ)).get h).backward
          (ResolvedArgs.read (.ofPack (TensorPack.ofVec xV)) d ins args) (δ, ())) =
      inner ℝ (read dxV) (B (read xV) δ) := by
        intros
        simp (disch := decide) only [Port.Tangents.dot_cons_value,
          Port.Tangents.dot_cons_of_kind_ne_value, Port.Tangents.dot_nil]
        simp [TypedGraph.GraphM.ResolvedArgs.read, TypedGraph.GraphM.ResolvedArgs.tangents,
          List.TProd.map, Port.Slot.map, Tape.TensorLookup.ofPack, Tensor.dot_eq_inner]) :
    Tape.NodeData.FDerivCorrect (LawfulNode.ofArm (Δ := Δ) op h args adj).toNodeData d :=
  let hAt xV : Tape.NodeData.FDerivCorrectAt _ d xV :=
    Tape.NodeData.FDerivCorrectAt.ofArm read (cert (read xV)) rfl hforward (hpullback xV)
  ⟨fun xV => (hAt xV).deriv, fun xV => (hAt xV).hasFDerivAt, fun xV => (hAt xV).jvp_eq⟩

end

end TorchLean

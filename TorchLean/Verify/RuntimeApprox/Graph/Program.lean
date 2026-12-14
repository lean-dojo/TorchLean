/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Autograd
public import TorchLean.NN.TypedGraph.GraphM.Apply
public import TorchLean.NN.TypedGraph.WithData.Checked

/-!
# Bound recorded programs by certificate programs

A program recorded through `TypedGraph.GraphM` once at `ℝ` (the spec) and once at a runtime scalar
`α` gives two executable graphs. A certificate program (`RuntimeApprox.CertM`) records, alongside,
an approximation graph: one `FwdNode`, `RevNode` or `TanNode` per recorded node, holding the nodes
that the two recordings append and the local theorem of their operation as its bound.
`RuntimeApprox.Certifies runs mR mA mC` says that the three programs, run on states whose graphs run
as each other (`StatesRun`, through `RuntimeApprox.GraphRuns`), return the same variable on states
that do too, whenever the spec program succeeds. The rules `pure`, `bind`, `map`, `push`, `const`,
`apply`, `nextRandomKey` and `applyRandom` build the relation over a program as
`TypedGraph.GraphM.KeepsSmooth` builds smoothness, and `Certifies.lower` lowers the three programs
together (`LowersTo`). The three states carry one random counter, so a random operator draws the
same key in all three programs.

The bounds of a lowered certificate (`Certificate.forwardBound`, `Certificate.tangentBound` and
`RuntimeApprox.backpropBounds` of its graph) are expressions of the certificate graph and the
runtime inputs, read by `LowersTo.forward_approx`, `LowersTo.backpropCtx_approx`,
`LowersTo.vjp_approx` and `LowersTo.jvp_approx` on the forward pass, the reverse pass and the JVP of
the lowered graphs. The bounds of operators come from their routes (`RuntimeApprox.ForwardRoute`,
`TangentRoute` and `ReverseRoute`, recorded by `Certifies.applyForward`, `applyTangent` and
`applyReverse` in `Graph/Route.lean`), which the caller supplies: TorchLean constructs none for an
operator.

Relations of port tuples hold port by port: `List.TProd.Forall₂` and `Forall₃` relate two and three
tuples by a relation at one port, with the traversal lemmas their users read (`Forall₂.mapM_ok`,
`Forall₃.map_zipWith`, `Forall₃.map_map`, `Forall₃.toList_eq`, `Forall₃.mapM_ok`). Arguments at
`ℝ` and `α` name the same variables (`SameVars`) where each port does (`SameVar`), so they resolve
at `α` wherever they resolve at `ℝ` (`SameVars.resolve`).
-/

@[expose] public section

namespace TorchLean

namespace List.TProd

universe u

section Forall₂

variable {ι : Type*} {β γ : ι → Type*}

/-- `R` relates the components of `xs` and `ys` at every index of `l`. -/
def Forall₂ (R : ∀ i, β i → γ i → Prop) :
    (l : List ι) → List.TProd β l → List.TProd γ l → Prop
  | [], _, _ => True
  | i :: l, xs, ys => R i xs.1 ys.1 ∧ Forall₂ R l xs.2 ys.2

end Forall₂

section Forall₃

variable {ι : Type*} {β γ δ β' γ' δ' : ι → Type*}

/-- `R` relates the components of `xs`, `ys` and `zs` at every index of `l`. -/
def Forall₃ (R : ∀ i, β i → γ i → δ i → Prop) :
    (l : List ι) → List.TProd β l → List.TProd γ l → List.TProd δ l → Prop
  | [], _, _, _ => True
  | i :: l, xs, ys, zs => R i xs.1 ys.1 zs.1 ∧ Forall₃ R l xs.2 ys.2 zs.2

/-- Components related by `R` have images related by `S` when each related triple does: the first
two tuples mapped by `f` and `g`, the third zipped with the first by `h`. -/
theorem Forall₃.map_zipWith {R : ∀ i, β i → γ i → δ i → Prop}
    {S : ∀ i, β' i → γ' i → δ' i → Prop} {f : ∀ i, β i → β' i} {g : ∀ i, γ i → γ' i}
    {h : ∀ i, β i → δ i → δ' i} (hS : ∀ i x y z, R i x y z → S i (f i x) (g i y) (h i x z)) :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) → (zs : List.TProd δ l) →
      Forall₃ R l xs ys zs →
        Forall₃ S l (List.TProd.map f l xs) (List.TProd.map g l ys) (List.TProd.zipWith h l xs zs)
  | [], _, _, _, _ => trivial
  | i :: l, xs, ys, zs, ⟨hi, hl⟩ => ⟨hS i _ _ _ hi, Forall₃.map_zipWith hS l xs.2 ys.2 zs.2 hl⟩

/-- `Forall₃.map_zipWith` with the third tuple of the images mapped from the first by `h`. -/
theorem Forall₃.map_map {R : ∀ i, β i → γ i → δ i → Prop} {S : ∀ i, β' i → γ' i → δ' i → Prop}
    {f : ∀ i, β i → β' i} {g : ∀ i, γ i → γ' i} {h : ∀ i, β i → δ' i}
    (hS : ∀ i x y z, R i x y z → S i (f i x) (g i y) (h i x)) :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) → (zs : List.TProd δ l) →
      Forall₃ R l xs ys zs →
        Forall₃ S l (List.TProd.map f l xs) (List.TProd.map g l ys) (List.TProd.map h l xs)
  | [], _, _, _, _ => trivial
  | i :: l, xs, ys, zs, ⟨hi, hl⟩ => ⟨hS i _ _ _ hi, Forall₃.map_map hS l xs.2 ys.2 zs.2 hl⟩

/-- Related tuples list the same entries under `f` and `g` when each related triple does. -/
theorem Forall₃.toList_eq {κ : Type*} {R : ∀ i, β i → γ i → δ i → Prop} {f : ∀ i, β i → κ}
    {g : ∀ i, γ i → κ} (hfg : ∀ i x y z, R i x y z → f i x = g i y) :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) → (zs : List.TProd δ l) →
      Forall₃ R l xs ys zs → List.TProd.toList f l xs = List.TProd.toList g l ys
  | [], _, _, _, _ => rfl
  | i :: l, xs, ys, zs, ⟨hi, hl⟩ =>
      congrArg₂ List.cons (hfg i _ _ _ hi) (Forall₃.toList_eq hfg l xs.2 ys.2 zs.2 hl)

end Forall₃

section MapM

variable {ι : Type*} {ε : Type u} {β γ β' γ' : ι → Type u} {δ δ' : ι → Type*}

/-- `mapM` in `Except` succeeds on `i :: l` exactly when it succeeds at the first component and on
the rest. -/
theorem mapM_cons_eq_ok {f : ∀ i, β i → Except ε (γ i)} {i : ι} {l : List ι}
    {xs : List.TProd β (i :: l)} {x : γ i} {xs' : List.TProd γ l} :
    List.TProd.mapM f (i :: l) xs = .ok (x, xs') ↔
      f i xs.1 = .ok x ∧ List.TProd.mapM f l xs.2 = .ok xs' := by
  rw [List.TProd.mapM_cons]
  cases f i xs.1 <;> cases List.TProd.mapM f l xs.2 <;> simp [bind, Except.bind, pure, Except.pure]

/-- Components related by `R` that `f` reads in `Except` are read by `g` too, when each related
pair is. -/
theorem Forall₂.mapM_ok {R : ∀ i, β i → γ i → Prop} {f : ∀ i, β i → Except ε (β' i)}
    {g : ∀ i, γ i → Except ε (γ' i)}
    (hS : ∀ i x y x', R i x y → f i x = .ok x' → ∃ y', g i y = .ok y') :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) → Forall₂ R l xs ys →
      (xs' : List.TProd β' l) → List.TProd.mapM f l xs = .ok xs' →
        ∃ ys', List.TProd.mapM g l ys = .ok ys'
  | [], _, _, _, _, _ => ⟨PUnit.unit, rfl⟩
  | i :: l, xs, ys, ⟨hi, hl⟩, (_, xs'), hx => by
      obtain ⟨hx, hxs⟩ := mapM_cons_eq_ok.1 hx
      obtain ⟨y', hy⟩ := hS i _ _ _ hi hx
      obtain ⟨ys', hys⟩ := Forall₂.mapM_ok hS l xs.2 ys.2 hl xs' hxs
      exact ⟨(y', ys'), mapM_cons_eq_ok.2 ⟨hy, hys⟩⟩

/-- If `f` and `g` map every triple related by `R`, when both succeed in `Except`, to results
related by `S` (with the third component combined with the first by `h`), then `mapM f` and
`mapM g` do the same componentwise on tuples related by `Forall₃ R`. -/
theorem Forall₃.mapM_ok {R : ∀ i, β i → γ i → δ i → Prop} {S : ∀ i, β' i → γ' i → δ' i → Prop}
    {f : ∀ i, β i → Except ε (β' i)} {g : ∀ i, γ i → Except ε (γ' i)}
    {h : ∀ i, β i → δ i → δ' i}
    (hS : ∀ i x y z x' y', R i x y z → f i x = .ok x' → g i y = .ok y' → S i x' y' (h i x z)) :
    (l : List ι) → (xs : List.TProd β l) → (ys : List.TProd γ l) → (zs : List.TProd δ l) →
      Forall₃ R l xs ys zs → (xs' : List.TProd β' l) → (ys' : List.TProd γ' l) →
      List.TProd.mapM f l xs = .ok xs' → List.TProd.mapM g l ys = .ok ys' →
        Forall₃ S l xs' ys' (List.TProd.zipWith h l xs zs)
  | [], _, _, _, _, _, _, _, _ => trivial
  | i :: l, xs, ys, zs, ⟨hi, hl⟩, (_, xs'), (_, ys'), hx, hy => by
      obtain ⟨hx, hxs⟩ := mapM_cons_eq_ok.1 hx
      obtain ⟨hy, hys⟩ := mapM_cons_eq_ok.1 hy
      exact ⟨hS i _ _ _ _ _ hi hx hy, Forall₃.mapM_ok hS l xs.2 ys.2 zs.2 hl xs' ys' hxs hys⟩

end MapM

end List.TProd

noncomputable section

open Tape TypedGraph TypedGraph.GraphM

namespace RuntimeApprox

/-- The state of a certificate program: the approximation graph recorded so far and the counter of
the random keys drawn. -/
structure CertState (Node : List Shape → Shape → Type) (Γ : List Shape) where
  /-- Shapes of the recorded values. -/
  nodeShapes : SnocList Shape
  /-- The approximation graph recorded so far. -/
  graph : SnocGraph Node Γ nodeShapes
  /-- The number of random keys drawn, as `TypedGraph.StateWith.randomCounter`. -/
  randomCounter : Nat

/-- Certificate programs: `StateT` over the approximation graph, failing as `GraphM` does. -/
abbrev CertM (Node : List Shape → Shape → Type) (Γ : List Shape) : Type → Type :=
  StateT (CertState Node Γ) Result

namespace CertM

variable {Node : List Shape → Shape → Type} {Γ : List Shape}

/-- The certificate state with no node. -/
def empty : CertState Node Γ :=
  ⟨.nil, .nil, 0⟩

/-- Append the node `node ss` to the graph of the state and return the variable at its position,
as `TypedGraph.GraphM.push` does. -/
def push {s : Shape} (node : (ss : SnocList Shape) → Result (Node (Γ ++ ss) s)) :
    CertM Node Γ (Var s) := fun st =>
  (node st.nodeShapes).map fun n =>
    (⟨Γ.length + st.nodeShapes.length⟩, ⟨st.nodeShapes.snoc s, .snoc st.graph n, st.randomCounter⟩)

/-- Draw `Random.keyOf seed` at the state's random counter and advance the counter by one, as
`TypedGraph.GraphM.nextRandomKey` does. -/
def nextRandomKey (seed : Nat) : CertM Node Γ UInt64 := fun st =>
  .ok (Random.keyOf seed st.randomCounter, { st with randomCounter := st.randomCounter + 1 })

end CertM

variable {α : Type} [Storage α] {ΔR ΔA : Type} {Γ : List Shape}
  {Node : List Shape → Shape → Type}

/-- Three builder states whose graphs have the same shapes, run as each other (`GraphRuns`), and
whose random counters agree. -/
inductive StatesRun
    (runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop) :
    StateWith ℝ ΔR Γ → StateWith α ΔA Γ → CertState Node Γ → Prop
  /-- The states of graphs that run as each other. -/
  | mk {ss : SnocList Shape} {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData α ΔA Γ ss}
      {G : SnocGraph Node Γ ss} (counter : Nat) (shapes : ContextShapes Γ ss) :
        GraphRuns runs gR gA G →
        StatesRun runs ⟨ss, gR, counter, shapes⟩ ⟨ss, gA, counter, shapes⟩ ⟨ss, G, counter⟩

/-- The empty states run as each other. -/
theorem StatesRun.empty
    {runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop} :
    StatesRun runs (GraphM.empty (α := ℝ) (Δ := ΔR) (Γ := Γ)) GraphM.empty CertM.empty :=
  .mk _ _ .nil

/-- `Certifies runs mR mA mC`: run on states that run as each other, wherever the spec program
`mR` succeeds, the runtime program `mA` and the certificate program `mC` succeed with the same
result, on states that run as each other. -/
def Certifies
    (runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop) {β : Type}
    (mR : WithData ℝ ΔR Γ β) (mA : WithData α ΔA Γ β) (mC : CertM Node Γ β) : Prop :=
  ∀ sR sA sC b sR', StatesRun runs sR sA sC → mR.run sR = .ok (b, sR') →
    ∃ sA' sC', mA.run sA = .ok (b, sA') ∧ StateT.run mC sC = .ok (b, sC') ∧
      StatesRun runs sR' sA' sC'

namespace Certifies

variable {runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
  NodeData α ΔA Δ τ → Prop}

/-- `pure` records nothing. -/
theorem pure {β : Type} (b : β) :
    Certifies runs (Pure.pure b : WithData ℝ ΔR Γ β) (Pure.pure b) (Pure.pure b) := by
  intro sR sA sC c sR' h hrun
  cases hrun
  exact ⟨sA, sC, rfl, rfl, h⟩

/-- A spec program that fails certifies anything. -/
theorem throw {β : Type} (e : String) (mA : WithData α ΔA Γ β) (mC : CertM Node Γ β) :
    Certifies runs (MonadExcept.throw e : WithData ℝ ΔR Γ β) mA mC := by
  intro sR sA sC c sR' _ hrun
  cases hrun

/-- A sequence of certified programs is certified. -/
theorem bind {β γ : Type} {mR : WithData ℝ ΔR Γ β} {mA : WithData α ΔA Γ β}
    {mC : CertM Node Γ β} {fR : β → WithData ℝ ΔR Γ γ} {fA : β → WithData α ΔA Γ γ}
    {fC : β → CertM Node Γ γ} (hm : Certifies runs mR mA mC)
    (hf : ∀ b, Certifies runs (fR b) (fA b) (fC b)) :
    Certifies runs (mR >>= fR) (mA >>= fA) (mC >>= fC) := by
  intro sR sA sC c sR'' h hrun
  rw [StateT.run_bind] at hrun
  cases hm' : mR.run sR with
  | error e =>
      rw [hm'] at hrun
      cases hrun
  | ok p =>
      rw [hm'] at hrun
      obtain ⟨sA', sC', hA, hC, h'⟩ := hm sR sA sC p.1 p.2 h hm'
      obtain ⟨sA'', sC'', hA', hC', h''⟩ := hf p.1 _ _ _ _ _ h' hrun
      refine ⟨sA'', sC'', ?_, ?_, h''⟩
      · rw [StateT.run_bind, hA]
        exact hA'
      · rw [StateT.run_bind, hC]
        exact hC'

/-- Mapping the results of certified programs by one function is certified. -/
theorem map {β γ : Type} {mR : WithData ℝ ΔR Γ β} {mA : WithData α ΔA Γ β}
    {mC : CertM Node Γ β} (f : β → γ) (hm : Certifies runs mR mA mC) :
    Certifies runs (f <$> mR) (f <$> mA) (f <$> mC) := by
  rw [← bind_pure_comp, ← bind_pure_comp, ← bind_pure_comp]
  exact hm.bind fun b => pure (f b)

/-- Appending nodes that run as each other is certified: wherever the spec node is built, the
runtime and the certificate nodes are, and the certificate node runs as the other two. -/
theorem push {s : Shape}
    {nodeR : (ss : SnocList Shape) → ContextShapes Γ ss → Result (NodeData ℝ ΔR (Γ ++ ss) s)}
    {nodeA : (ss : SnocList Shape) → ContextShapes Γ ss → Result (NodeData α ΔA (Γ ++ ss) s)}
    {nodeC : (ss : SnocList Shape) → Result (Node (Γ ++ ss) s)}
    (h : ∀ ss shapes nR, nodeR ss shapes = .ok nR →
      ∃ nA nC, nodeA ss shapes = .ok nA ∧ nodeC ss = .ok nC ∧ runs nC nR nA) :
    Certifies runs (GraphM.push nodeR) (GraphM.push nodeA) (CertM.push nodeC) := by
  intro sR sA sC v sR' hstates hrun
  cases hstates with
  | mk counter shapes hg =>
  rw [push_run] at hrun
  cases hR : nodeR _ _ with
  | error e =>
      rw [hR] at hrun
      cases hrun
  | ok nR =>
  rw [hR] at hrun
  cases hrun
  obtain ⟨nA, nC, hA, hC, hnode⟩ := h _ _ nR hR
  refine ⟨_, _, ?_, ?_, .mk counter _ (.snoc hg hnode)⟩
  · rw [push_run, hA]
    rfl
  · show (nodeC _).map _ = _
    rw [hC]
    rfl

/-- Drawing a random key at both scalars is certified by drawing it in the certificate: the three
counters agree, so the keys do. -/
theorem nextRandomKey (seed : Nat) :
    Certifies runs (GraphM.nextRandomKey (α := ℝ) (Δ := ΔR) (Γ := Γ) seed)
      (GraphM.nextRandomKey seed) (CertM.nextRandomKey seed) := by
  intro sR sA sC k sR' hstates hrun
  cases hstates with
  | mk counter shapes hg =>
  cases hrun
  exact ⟨_, _, rfl, rfl, .mk (counter + 1) shapes hg⟩

/-- Recording constants whose nodes run as a certificate node is certified. -/
theorem const [Zero α] {s : Shape} (tR : Tensor ℝ s) (tA : Tensor α s)
    (node : (ss : SnocList Shape) → Node (Γ ++ ss) s)
    (h : ∀ ss, runs (node ss) (constNode (Δ := ΔR) tR) (constNode (Δ := ΔA) tA)) :
    Certifies runs (GraphM.const (Δ := ΔR) (Γ := Γ) tR) (GraphM.const (Δ := ΔA) tA)
      (CertM.push fun ss => .ok (node ss)) :=
  push fun ss _ _ hR => ⟨_, _, rfl, rfl, by cases hR; exact h ss⟩

end Certifies

/-! ## Recording an operator at both scalars -/

/-- One argument at `ℝ` and its counterpart at `α` name the same variable at a value, detached or
frozen-reference port, and are both data at a frozen data port. -/
def SameVar : (p : Port) →
    Port.Slot Var (Port.FrozenArg Var (ΔR → Tensor ℝ ·)) Var (fun β _ s => ΔR → Tensor β s) p →
    Port.Slot Var (Port.FrozenArg Var (ΔA → Tensor α ·)) Var (fun β _ s => ΔA → Tensor β s) p → Prop
  | ⟨.value, _⟩, x, y | ⟨.detached, _⟩, x, y | ⟨.frozen, _⟩, .ref x, .ref y => x = y
  | ⟨.frozen, _⟩, .data _, .data _ => True
  | ⟨.frozen, _⟩, .data _, .ref _ | ⟨.frozen, _⟩, .ref _, .data _ => False
  | ⟨.index _, _⟩, _, _ | ⟨.bool, _⟩, _, _ | ⟨.integer _ _, _⟩, _, _ => True

/-- The arguments `argsR` at `ℝ` and `argsA` at `α` name the same variables, port by port
(`SameVar`). -/
def SameVars (ps : List Port) : Args ℝ ΔR ps → Args α ΔA ps → Prop :=
  List.TProd.Forall₂ SameVar ps

/-- Where arguments name the same variables, they resolve at `α` wherever they resolve at `ℝ`:
`Var.toIdx` reads only the shapes. -/
theorem SameVars.resolve {ss : SnocList Shape} (shapes : ContextShapes Γ ss) (ps : List Port)
    (argsR : Args ℝ ΔR ps) (argsA : Args α ΔA ps) (h : SameVars ps argsR argsA)
    (xsR : ResolvedArgs ℝ ΔR (Γ ++ ss) ps) (hR : GraphM.resolve shapes ps argsR = .ok xsR) :
    ∃ xsA, GraphM.resolve shapes ps argsA = .ok xsA := by
  refine List.TProd.Forall₂.mapM_ok (fun p x y x' hxy hx => ?_) ps argsR argsA h xsR hR
  match p, x, y, hxy with
  | ⟨.value, _⟩, i, j, hij | ⟨.detached, _⟩, i, j, hij =>
      obtain rfl : i = j := hij
      exact ⟨x', hx⟩
  | ⟨.frozen, _⟩, .ref i, .ref j, hij =>
      obtain rfl : i = j := hij
      cases hi : Var.toIdx shapes i <;>
        simp only [Port.Slot.mapM, Pure.pure, Except.pure, hi, Bind.bind, Except.bind,
          reduceCtorEq] at hx
      exact ⟨_, by
        simp only [Port.Slot.mapM, Pure.pure, Except.pure, hi, Bind.bind, Except.bind]
        rfl⟩
  | ⟨.frozen, _⟩, .data _, .data y, _ => exact ⟨.data y, rfl⟩
  | ⟨.frozen, _⟩, .data _, .ref _, h | ⟨.frozen, _⟩, .ref _, .data _, h => exact False.elim h
  | ⟨.index _, _⟩, _, y, _ | ⟨.bool, _⟩, _, y, _ | ⟨.integer _ _, _⟩, _, y, _ => exact ⟨y, rfl⟩

/-- `unitTangents?` reads only the port kinds, so it succeeds at `α` wherever it does at `ℝ`. -/
theorem unitTangents?_isSome {β : Type} [Storage β] :
    (ps : List Port) → (unitTangents? (α := ℝ) ps).isSome →
      (unitTangents? (α := β) ps).isSome
  | [], _ => rfl
  | ⟨k, s⟩ :: ps, h => by
      have ih := unitTangents?_isSome (β := β) ps
      change (do let x ← unitTangent? (α := ℝ) ⟨k, s⟩; pure (x, ← unitTangents? ps)).isSome at h
      change (do let x ← unitTangent? (α := β) ⟨k, s⟩; pure (x, ← unitTangents? ps)).isSome
      cases hR : unitTangents? (α := ℝ) ps with
      | none =>
          cases k with
          | scalar r => cases r <;> simp_all [unitTangent?]
          | _ => simp_all [unitTangent?]
      | some _ =>
          obtain ⟨_, hB⟩ := Option.isSome_iff_exists.mp (ih (by rw [hR]; rfl))
          rw [hB]
          cases k with
          | scalar r => cases r <;> simp_all [unitTangent?]
          | _ => simp_all [unitTangent?]

section

variable [Context α]

namespace Certifies

variable {runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
  NodeData α ΔA Δ τ → Prop}

/-- Recording one operator at both scalars, on arguments that name the same variables, is
certified by the push of `node` on the resolved arguments, where the scalar `α` has a rule and a
forward-mode rule wherever `ℝ` does and `node` runs as the operator's nodes at both scalars. -/
theorem apply {ins rest : List Port} {s : Shape} (op : Op ins (.value s :: rest))
    [supR : Op.Supported ℝ op] [supA : Op.Supported α op] (argsR : Args ℝ ΔR ins)
    (argsA : Args α ΔA ins)
    (node : (ss : SnocList Shape) → ResolvedArgs ℝ ΔR (Γ ++ ss) ins →
      ResolvedArgs α ΔA (Γ ++ ss) ins → Node (Γ ++ ss) s)
    (hsame : SameVars ins argsR argsA)
    (hop : ∀ ruleR jvpR, @Op.rule? ℝ _ _ supR.caps _ _ op = some ruleR →
      ruleR.jvp? = some jvpR → ∃ ruleA jvpA, @Op.rule? α _ _ supA.caps _ _ op = some ruleA ∧
        ruleA.jvp? = some jvpA ∧ ∀ unitsR unitsA (ss : SnocList Shape) xsR xsA,
          GraphM.resolve (.ofContext Γ ss) ins argsR = .ok xsR →
          GraphM.resolve (.ofContext Γ ss) ins argsA = .ok xsA →
            runs (node ss xsR xsA) (opNode ruleR jvpR unitsR xsR)
              (opNode ruleA jvpA unitsA xsA)) :
    Certifies runs (GraphM.apply (Γ := Γ) op argsR) (GraphM.apply (Γ := Γ) op argsA)
      (CertM.push fun ss => do
        let xsR ← GraphM.resolve (.ofContext Γ ss) ins argsR
        let xsA ← GraphM.resolve (.ofContext Γ ss) ins argsA
        Pure.pure (node ss xsR xsA)) := by
  intro sR sA sC v sR' hstates hrun
  cases hcheck : op.check with
  | error e =>
      simp only [GraphM.apply, Op.checkedRule, hcheck, liftM, monadLift, MonadLift.monadLift,
        StateT.run] at hrun
      cases hrun
  | ok u =>
  cases hspec : @Op.rule? ℝ _ _ supR.caps _ _ op with
  | none =>
      simp only [GraphM.apply, Op.checkedRule, hcheck, hspec, liftM, monadLift,
        MonadLift.monadLift, StateT.run, MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some ruleR =>
  have hrule : ∀ missing, @Op.checkedRule ℝ _ _ supR.caps _ _ op missing = .ok ruleR :=
    fun _ => by unfold Op.checkedRule; rw [hcheck, hspec]; rfl
  cases hjvp : ruleR.jvp? with
  | none =>
      simp only [GraphM.apply, hrule, hjvp, liftM, monadLift, MonadLift.monadLift, StateT.run,
        Bind.bind, StateT.bind, StateT.lift, Except.bind, Pure.pure, Except.pure,
        MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some jvpR =>
  cases hunits : unitTangents? (α := ℝ) rest with
  | none =>
      simp only [GraphM.apply, hrule, hjvp, hunits, liftM, monadLift, MonadLift.monadLift,
        StateT.run, Bind.bind, StateT.bind, StateT.lift, Except.bind, Pure.pure, Except.pure,
        MonadExcept.throw, throwThe, MonadExceptOf.throw] at hrun
      cases hrun
  | some unitsR =>
  obtain ⟨ruleA, jvpA, hspecA, hjvpA, hnode⟩ := hop ruleR jvpR hspec hjvp
  obtain ⟨unitsA, hunitsA⟩ := Option.isSome_iff_exists.mp
    (unitTangents?_isSome (β := α) rest (by rw [hunits]; rfl))
  cases u
  rw [apply_eq_push op argsR hcheck hspec hjvp hunits] at hrun
  rw [apply_eq_push op argsA hcheck hspecA hjvpA hunitsA]
  refine push (fun ss shapes xR hR => ?_) sR sA sC v sR' hstates hrun
  obtain rfl : shapes = .ofContext Γ ss := Subsingleton.elim _ _
  cases hxsR : GraphM.resolve (.ofContext Γ ss) ins argsR with
  | error e =>
      rw [hxsR] at hR
      cases hR
  | ok xsR =>
  rw [hxsR] at hR
  cases hR
  obtain ⟨xsA, hxsA⟩ := SameVars.resolve _ ins argsR argsA hsame xsR hxsR
  refine ⟨_, _, by rw [hxsA]; rfl, by rw [hxsA]; rfl, hnode unitsR unitsA ss xsR xsA hxsR hxsA⟩

/-- Recording a random operator at both scalars is certified by drawing the key in the certificate
and running the certificate program of the operator at that key, where the operator with each key
is certified at every instance (`Certifies.apply` and the routes give one). -/
theorem applyRandom {ins : List Port} {s : Shape} (op : Op.Random ins [.value s]) (seed : Nat)
    (argsR : Args ℝ ΔR ins) (argsA : Args α ΔA ins) {mC : UInt64 → CertM Node Γ (Var s)}
    (h : ∀ key, Certifies runs (GraphM.apply (Γ := Γ) (op.at key) argsR)
      (GraphM.apply (Γ := Γ) (op.at key) argsA) (mC key)) :
    Certifies runs (GraphM.applyRandom (Γ := Γ) op seed argsR)
      (GraphM.applyRandom (Γ := Γ) op seed argsA)
      (CertM.nextRandomKey seed >>= mC) :=
  (nextRandomKey seed).bind h

end Certifies

end

/-! ## Lowering -/

/-- A lowered certificate: the approximation graph of a certificate program and the position of
its output, as `TypedGraph.lower` lowers a builder. -/
structure Certificate (Node : List Shape → Shape → Type) (Γ : List Shape) (τ : Shape) where
  /-- Shapes of the recorded values. -/
  nodeShapes : SnocList Shape
  /-- The approximation graph. -/
  graph : SnocGraph Node Γ nodeShapes
  /-- The position of the output. -/
  output : Idx (Γ ++ nodeShapes) τ

/-- Lower a certificate program: run it and resolve its output variable. -/
def Certificate.lower {τ : Shape} (build : CertM Node Γ (Var τ)) :
    Result (Certificate Node Γ τ) := do
  let (outVar, st) ← StateT.run build CertM.empty
  let output ← Var.toIdx (.ofContext Γ st.nodeShapes) outVar
  Pure.pure ⟨st.nodeShapes, st.graph, output⟩

/-- Lowered graphs at `ℝ` and `α` and a lowered certificate with the same shapes and output, whose
graphs run as each other. -/
inductive LowersTo
    (runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop) {τ : Shape} :
    TypedGraph ℝ Γ τ ΔR → TypedGraph α Γ τ ΔA → Certificate Node Γ τ → Prop
  /-- Graphs that run as each other, with one output. -/
  | mk {ss : SnocList Shape} {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData α ΔA Γ ss}
      {G : SnocGraph Node Γ ss} (output : Idx (Γ ++ ss) τ) : GraphRuns runs gR gA G →
        LowersTo runs ⟨ss, gR, output⟩ ⟨ss, gA, output⟩ ⟨ss, G, output⟩

/-- Lowering certified programs: wherever the spec builder lowers, the runtime builder and the
certificate program do, to graphs that run as each other. -/
theorem Certifies.lower
    {runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop} {τ : Shape}
    {buildR : WithData ℝ ΔR Γ (Var τ)} {buildA : WithData α ΔA Γ (Var τ)}
    {buildC : CertM Node Γ (Var τ)} (h : Certifies runs buildR buildA buildC)
    {graphR : TypedGraph ℝ Γ τ ΔR}
    (hlower : TypedGraph.lower buildR = .ok graphR) :
    ∃ graphA cert, TypedGraph.lower buildA = .ok graphA ∧
      Certificate.lower buildC = .ok cert ∧ LowersTo runs graphR graphA cert := by
  unfold TypedGraph.lower at hlower
  cases hrun : GraphM.run buildR with
  | error e =>
      rw [hrun] at hlower
      cases hlower
  | ok p =>
  obtain ⟨outVar, st⟩ := p
  rw [hrun] at hlower
  obtain ⟨sA', sC', hA, hC, hstates⟩ := h _ _ _ outVar st StatesRun.empty hrun
  cases hstates with
  | @mk ss gR gA G counter shapes hg =>
  obtain rfl : shapes = .ofContext Γ ss := Subsingleton.elim _ _
  cases hidx : Var.toIdx (.ofContext Γ ss) outVar with
  | error e =>
      simp only [hidx, Bind.bind, Except.bind, reduceCtorEq] at hlower
  | ok output =>
  simp only [hidx, Bind.bind, Except.bind, Pure.pure, Except.pure, Except.ok.injEq] at hlower
  subst hlower
  refine ⟨_, _, ?_, ?_, .mk output hg⟩
  · simp only [TypedGraph.lower, GraphM.run, hA, hidx, Bind.bind, Except.bind, Pure.pure,
      Except.pure]
  · simp only [Certificate.lower, hC, hidx, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-! ## Bounds of lowered certificates -/

variable {toSpec : α → ℝ} {dR : ΔR} {dA : ΔA}

/-- The certificate node of a constant whose runtime value `tA` is within `eps` of its spec value
`tR`: the constant nodes of `TypedGraph.GraphM.const` with that bound. -/
def FwdNode.const [Zero α] {Δ : List Shape} {s : Shape} (tR : Tensor ℝ s) (tA : Tensor α s)
    (eps : ℝ) (h : ApproxTensor (α := α) (toSpec := toSpec) tR tA eps) :
    FwdNode (α := α) toSpec dR dA Δ s where
  real := constNode tR
  runtime := constNode tA
  bound _ _ := eps
  sound _ _ _ _ _ := h

/-- The executable nodes of the constant certificate node are those of `TypedGraph.GraphM.const`. -/
theorem FwdNode.Runs.const [Zero α] {Δ : List Shape} {s : Shape}
    (tR : Tensor ℝ s) (tA : Tensor α s) (eps : ℝ)
    (h : ApproxTensor (α := α) (toSpec := toSpec) tR tA eps) :
    FwdNode.Runs dR dA (FwdNode.const (Δ := Δ) tR tA eps h) (constNode tR) (constNode tA) :=
  ⟨rfl, rfl⟩

/-- The forward bound of a lowered certificate: the bound `RuntimeApprox.evalBounds` composes at its
output. -/
def Certificate.forwardBound {τ : Shape}
    (cert : Certificate (FwdNode (α := α) toSpec dR dA) Γ τ)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) : ℝ :=
  (evalBounds cert.graph epsIn xR).getIdx cert.output

/-- The bound of the JVP of a lowered certificate at its output. -/
def Certificate.tangentBound {τ : Shape}
    (cert : Certificate (TanNode (α := α) toSpec dR dA) Γ τ)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) (epsTan : ErrorBounds Γ)
    (dxR : TensorPack α Γ) : ℝ :=
  (tangentBounds cert.graph epsIn xR epsTan dxR).getIdx cert.output

/-- The forward pass of lowered graphs that run as a certificate is within the certificate's
forward bound, where the inputs are within `epsIn` and the premises of the nodes hold. -/
theorem LowersTo.forward_approx {τ : Shape} {graphR : TypedGraph ℝ Γ τ ΔR}
    {graphA : TypedGraph α Γ τ ΔA} {cert : Certificate (FwdNode (α := α) toSpec dR dA) Γ τ}
    (h : LowersTo (FwdNode.Runs dR dA) graphR graphA cert) (xS : TensorPack ℝ Γ)
    (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ) (hIn : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hpremises : evalPremises cert.graph epsIn xR) :
    ApproxTensor (α := α) (toSpec := toSpec) (graphR.forward xS dR) (graphA.forward xR dA)
      (cert.forwardBound epsIn xR) := by
  cases h with
  | mk output hg =>
      exact (hg.eval_approx xS xR epsIn hIn hpremises).getIdx output

/-- The JVP of lowered graphs that run as a certificate is within the certificate's tangent bound,
where the inputs are within `epsIn`, their tangents within `epsTan` and the premises hold. -/
theorem LowersTo.jvp_approx {τ : Shape} {graphR : TypedGraph ℝ Γ τ ΔR}
    {graphA : TypedGraph α Γ τ ΔA} {cert : Certificate (TanNode (α := α) toSpec dR dA) Γ τ}
    (h : LowersTo (TanNode.Runs dR dA) graphR graphA cert) (xS : TensorPack ℝ Γ)
    (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ) (dxS : TensorPack ℝ Γ) (dxR : TensorPack α Γ)
    (epsTan : ErrorBounds Γ) (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hdx : ApproxCtx (α := α) toSpec dxS dxR epsTan)
    (hforward : evalPremises (cert.graph.map TanNode.toFwdNode) epsIn xR)
    (htangent : tangentPremises cert.graph epsIn xR epsTan dxR) :
    ApproxTensor (α := α) (toSpec := toSpec) (graphR.jvp xS dxS dR) (graphA.jvp xR dxR dA)
      (cert.tangentBound epsIn xR epsTan dxR) := by
  cases h with
  | mk output hg =>
      exact (hg.jvpCtx_approx xS xR epsIn dxS dxR epsTan hx hdx hforward htangent).getIdx output

/-- The dense reverse pass of lowered graphs that run as a certificate, seeded at their output, is
within the bounds `RuntimeApprox.backpropBounds` composes over the certificate graph, where the
inputs are within `epsIn`, the seeds within `epsSeed` and the premises hold. -/
theorem LowersTo.backpropCtx_approx [Add α] [Zero α] {τ : Shape}
    {graphR : TypedGraph ℝ Γ τ ΔR} {graphA : TypedGraph α Γ τ ΔA}
    {cert : Certificate (RevNode (α := α) toSpec dR dA) Γ τ}
    (h : LowersTo (RevNode.Runs dR dA) graphR graphA cert)
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (addSound : ∀ {Δ : List Shape} (xS yS : TensorPack ℝ Δ)
      (xR yR : TensorPack α Δ) (epsx epsy : ErrorBounds Δ),
      ApproxCtx (α := α) toSpec xS xR epsx →
      ApproxCtx (α := α) toSpec yS yR epsy →
        ApproxCtx (α := α) toSpec (TensorPack.add (α := ℝ) xS yS)
          (TensorPack.add (α := α) xR yR) (addBound epsx epsy xR yR))
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ) (seedS : Tensor ℝ τ)
    (seedR : Tensor α τ) (epsSeed : ErrorBounds (Γ ++ cert.nodeShapes))
    (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hseed : ApproxCtx (α := α) toSpec (TensorPack.single (α := ℝ) cert.output seedS)
      (TensorPack.single (α := α) cert.output seedR) epsSeed)
    (hforward : evalPremises (cert.graph.map RevNode.toFwdNode) epsIn xR)
    (hreverse : backpropPremises epsIn xR addBound cert.graph epsSeed
      (TensorPack.single (α := α) cert.output seedR)) :
    ApproxCtx (α := α) toSpec
      (graphR.nodes.backpropCtx xS dR (TensorPack.single graphR.output seedS))
      (graphA.nodes.backpropCtx xR dA (TensorPack.single graphA.output seedR))
      (backpropBounds cert.graph epsIn xR epsSeed (TensorPack.single cert.output seedR)
        addBound) := by
  cases h with
  | mk output hg =>
      exact hg.backpropCtx_approx addBound addSound xS xR epsIn _ _ epsSeed hx hseed hforward
        hreverse

/-- `LowersTo.backpropCtx_approx` on the single-output reverse pass `TypedGraph.vjp`, at a
runtime scalar without storage equality, where it is the dense pass. -/
theorem LowersTo.vjp_approx [Add α] [Zero α] {τ : Shape}
    {graphR : TypedGraph ℝ Γ τ ΔR} {graphA : TypedGraph α Γ τ ΔA}
    {cert : Certificate (RevNode (α := α) toSpec dR dA) Γ τ}
    (h : LowersTo (RevNode.Runs dR dA) graphR graphA cert)
    (hequality : Storage.decEq? (α := α) = none)
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (addSound : ∀ {Δ : List Shape} (xS yS : TensorPack ℝ Δ)
      (xR yR : TensorPack α Δ) (epsx epsy : ErrorBounds Δ),
      ApproxCtx (α := α) toSpec xS xR epsx →
      ApproxCtx (α := α) toSpec yS yR epsy →
        ApproxCtx (α := α) toSpec (TensorPack.add (α := ℝ) xS yS)
          (TensorPack.add (α := α) xR yR) (addBound epsx epsy xR yR))
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ) (seedS : Tensor ℝ τ)
    (seedR : Tensor α τ) (epsSeed : ErrorBounds (Γ ++ cert.nodeShapes))
    (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hseed : ApproxCtx (α := α) toSpec (TensorPack.single (α := ℝ) cert.output seedS)
      (TensorPack.single (α := α) cert.output seedR) epsSeed)
    (hforward : evalPremises (cert.graph.map RevNode.toFwdNode) epsIn xR)
    (hreverse : backpropPremises epsIn xR addBound cert.graph epsSeed
      (TensorPack.single (α := α) cert.output seedR)) :
    ApproxCtx (α := α) toSpec (graphR.vjp xS dR seedS) (graphA.vjp xR dA seedR)
      (backpropBounds cert.graph epsIn xR epsSeed (TensorPack.single cert.output seedR)
        addBound) := by
  rw [TypedGraph.vjp_eq_backpropCtx graphR xS dR seedS rfl,
    TypedGraph.vjp_eq_backpropCtx graphA xR dA seedR hequality]
  exact h.backpropCtx_approx addBound addSound xS xR epsIn seedS seedR epsSeed hx hseed hforward
    hreverse

end RuntimeApprox

end

end TorchLean

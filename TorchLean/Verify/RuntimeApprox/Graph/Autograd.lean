/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Backward
public import TorchLean.Verify.RuntimeApprox.Graph.Tangent

/-!
# Bound executable `TorchLean.Tape.GraphData` by approximation graphs

The executable form of a recorded program is a `TorchLean.Tape.GraphData`: the `SnocGraph` of
`NodeData` with forward, JVP and VJP closures and an environment `Δ`. A program recorded once at
`ℝ` and once at a runtime scalar `α` gives two such graphs. An approximation graph `G` (a
`SnocGraph` of `FwdNode`s, `RevNode`s or `TanNode`s) holds executable nodes at both scalars with
the bounds between them, and `RuntimeApprox.GraphRuns runs gR gA G` says that its nodes are, one by
one, those of `gR` and `gA` (`FwdNode.Runs`, `RevNode.Runs`, `TanNode.Runs`), so that `gR` and `gA`
are the executable graphs of `G` (`GraphRuns.eq`).

Then `GraphRuns.eval_approx`, `GraphRuns.backpropCtx_approx` and `GraphRuns.jvpCtx_approx` are
`RuntimeApprox.eval_approx`, `RuntimeApprox.backprop_approx` and `RuntimeApprox.tangent_approx`
read on `gR` at the environment `dR` and `gA` at `dA`. The bounds are those of `G`: each node's
bound is the local theorem of its operation, and the graph composes them.

A certificate of one kind serves one pass, so a graph whose nodes have forward bounds but not all
reverse ones still has its forward bound.
-/

@[expose] public section

namespace TorchLean

noncomputable section

open Tape

namespace RuntimeApprox

variable {α : Type} [Storage α] {toSpec : α → ℝ} {ΔR ΔA : Type}

/-- The executable nodes of the node `node` are `nR` (spec) and `nA` (runtime). -/
structure FwdNode.Runs (dR : ΔR) (dA : ΔA) {Γ : List Shape} {τ : Shape}
    (node : FwdNode (α := α) toSpec dR dA Γ τ) (nR : NodeData ℝ ΔR Γ τ)
    (nA : NodeData α ΔA Γ τ) : Prop where
  /-- The spec node is `nR`. -/
  real : node.real = nR
  /-- The runtime node is `nA`. -/
  runtime : node.runtime = nA

/-- The executable nodes of the reverse node `node` are `nR` and `nA`. -/
abbrev RevNode.Runs (dR : ΔR) (dA : ΔA) {Γ : List Shape} {τ : Shape}
    (node : RevNode (α := α) toSpec dR dA Γ τ) (nR : NodeData ℝ ΔR Γ τ)
    (nA : NodeData α ΔA Γ τ) : Prop :=
  FwdNode.Runs dR dA node.toFwdNode nR nA

/-- The executable nodes of the tangent node `node` are `nR` and `nA`. -/
abbrev TanNode.Runs (dR : ΔR) (dA : ΔA) {Γ : List Shape} {τ : Shape}
    (node : TanNode (α := α) toSpec dR dA Γ τ) (nR : NodeData ℝ ΔR Γ τ)
    (nA : NodeData α ΔA Γ τ) : Prop :=
  FwdNode.Runs dR dA node.toFwdNode nR nA

/-- `GraphRuns runs gR gA G`: the executable graphs `gR` and `gA` and the approximation graph `G`
have the same nodes in the same order, and the executable nodes of each node of `G` are the matching
nodes of `gR` and `gA` (`runs`, one of `FwdNode.Runs`, `RevNode.Runs` and `TanNode.Runs`). -/
inductive GraphRuns {Node : List Shape → Shape → Type}
    (runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop) {Γ : List Shape} :
    {ss : SnocList Shape} → GraphData ℝ ΔR Γ ss → GraphData α ΔA Γ ss → SnocGraph Node Γ ss → Prop
  /-- The graphs with no node. -/
  | nil : GraphRuns runs .nil .nil .nil
  /-- Appending a node to each graph, where the executable nodes of the approximation node are the
  appended ones. -/
  | snoc {ss : SnocList Shape} {τ : Shape} {gR : GraphData ℝ ΔR Γ ss} {gA : GraphData α ΔA Γ ss}
      {G : SnocGraph Node Γ ss} {nR : NodeData ℝ ΔR (Γ ++ ss) τ}
      {nA : NodeData α ΔA (Γ ++ ss) τ} {node : Node (Γ ++ ss) τ} :
      GraphRuns runs gR gA G → runs node nR nA →
        GraphRuns runs (.snoc gR nR) (.snoc gA nA) (.snoc G node)

namespace GraphRuns

variable {dR : ΔR} {dA : ΔA} {Γ : List Shape} {ss : SnocList Shape} {gR : GraphData ℝ ΔR Γ ss}
  {gA : GraphData α ΔA Γ ss}

/-- A relation between nodes that implies another carries over to the graphs, along a map of the
approximation nodes. -/
theorem map {Node Node' : List Shape → Shape → Type}
    {runs : {Δ : List Shape} → {τ : Shape} → Node Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop}
    {runs' : {Δ : List Shape} → {τ : Shape} → Node' Δ τ → NodeData ℝ ΔR Δ τ →
      NodeData α ΔA Δ τ → Prop}
    (f : {Δ : List Shape} → {τ : Shape} → Node Δ τ → Node' Δ τ)
    (hf : ∀ {Δ : List Shape} {τ : Shape} (node : Node Δ τ) nR nA, runs node nR nA →
      runs' (f node) nR nA)
    {G : SnocGraph Node Γ ss} (h : GraphRuns runs gR gA G) :
    GraphRuns runs' gR gA (G.map f) := by
  induction h with
  | nil => exact .nil
  | snoc _ hnode ih => exact .snoc ih (hf _ _ _ hnode)

/-- The executable graphs are those of the approximation graph. -/
theorem eq {G : SnocGraph (FwdNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (FwdNode.Runs dR dA) gR gA G) :
    gR = G.map FwdNode.real ∧ gA = G.map FwdNode.runtime := by
  induction h with
  | nil => exact ⟨rfl, rfl⟩
  | snoc _ hnode ih =>
      obtain ⟨rfl, rfl⟩ := ih
      obtain ⟨rfl, rfl⟩ := hnode
      exact ⟨rfl, rfl⟩

/-- Forward bound of executable graphs: `RuntimeApprox.eval_approx` of the approximation graph,
read on `gR` and `gA`. -/
theorem eval_approx {G : SnocGraph (FwdNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (FwdNode.Runs dR dA) gR gA G) (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ)
    (epsIn : ErrorBounds Γ) (hIn : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hpremises : evalPremises G epsIn xR) :
    ApproxCtx (α := α) toSpec (gR.eval xS dR) (gA.eval xR dA) (evalBounds G epsIn xR) := by
  obtain ⟨rfl, rfl⟩ := h.eq
  exact RuntimeApprox.eval_approx G xS xR epsIn hIn hpremises

/-- The forward graph of a reverse graph runs as the same executable graphs. -/
theorem toFwd {G : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (RevNode.Runs dR dA) gR gA G) :
    GraphRuns (FwdNode.Runs dR dA) gR gA (G.map RevNode.toFwdNode) :=
  h.map RevNode.toFwdNode fun _ _ _ hnode => hnode

/-- Reverse bound of executable graphs: `RuntimeApprox.backprop_approx` of the approximation graph,
read on `gR` and `gA`. -/
theorem backpropCtx_approx [Add α] {G : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (RevNode.Runs dR dA) gR gA G)
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (addSound : ∀ {Δ : List Shape} (xS yS : TensorPack ℝ Δ)
      (xR yR : TensorPack α Δ) (epsx epsy : ErrorBounds Δ),
      ApproxCtx (α := α) toSpec xS xR epsx →
      ApproxCtx (α := α) toSpec yS yR epsy →
        ApproxCtx (α := α) toSpec (TensorPack.add (α := ℝ) xS yS)
          (TensorPack.add (α := α) xR yR) (addBound epsx epsy xR yR))
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ)
    (seedS : TensorPack ℝ (Γ ++ ss)) (seedR : TensorPack α (Γ ++ ss))
    (epsSeed : ErrorBounds (Γ ++ ss))
    (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hseed : ApproxCtx (α := α) toSpec seedS seedR epsSeed)
    (hforward : evalPremises (G.map RevNode.toFwdNode) epsIn xR)
    (hreverse : backpropPremises epsIn xR addBound G epsSeed seedR) :
    ApproxCtx (α := α) toSpec (gR.backpropCtx xS dR seedS) (gA.backpropCtx xR dA seedR)
      (backpropBounds G epsIn xR epsSeed seedR addBound) := by
  obtain ⟨rfl, rfl⟩ := h.toFwd.eq
  exact backprop_approx G addBound addSound xS xR epsIn seedS seedR epsSeed hx hseed hforward
    hreverse

/-- The forward graph of a tangent graph runs as the same executable graphs. -/
theorem tanToFwd {G : SnocGraph (TanNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (TanNode.Runs dR dA) gR gA G) :
    GraphRuns (FwdNode.Runs dR dA) gR gA (G.map TanNode.toFwdNode) :=
  h.map TanNode.toFwdNode fun _ _ _ hnode => hnode

/-- Tangent bound of executable graphs: `RuntimeApprox.tangent_approx` of the approximation graph,
read on `gR` and `gA`. -/
theorem jvpCtx_approx {G : SnocGraph (TanNode (α := α) toSpec dR dA) Γ ss}
    (h : GraphRuns (TanNode.Runs dR dA) gR gA G) (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ)
    (epsIn : ErrorBounds Γ) (dxS : TensorPack ℝ Γ) (dxR : TensorPack α Γ)
    (epsTan : ErrorBounds Γ) (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hdx : ApproxCtx (α := α) toSpec dxS dxR epsTan)
    (hforward : evalPremises (G.map TanNode.toFwdNode) epsIn xR)
    (htangent : tangentPremises G epsIn xR epsTan dxR) :
    ApproxCtx (α := α) toSpec (gR.jvpCtx xS dxS dR) (gA.jvpCtx xR dxR dA)
      (tangentBounds G epsIn xR epsTan dxR) := by
  obtain ⟨rfl, rfl⟩ := h.tanToFwd.eq
  exact tangent_approx G xS xR epsIn dxS dxR epsTan hx hdx hforward htangent

end GraphRuns

end RuntimeApprox

end

end TorchLean

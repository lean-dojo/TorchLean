/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Forward

/-!
# Tangent graph approximation

Error bounds for forward-mode evaluation (the JVP) of runtime graphs against their spec, the
tangent counterpart of `TorchLean/Verify/RuntimeApprox/Graph/Forward.lean` and `Backward.lean`. A
tangent graph is a `SnocGraph` of `TanNode`s. Each node is a `FwdNode`, the executable nodes at
`ℝ` and at the runtime scalar with the bound of their forward maps, with the bound `jvpBound` of
their JVP maps, the premise `jvpPremise` under which it holds and its soundness lemma `jvp_sound`.

The JVP of a graph (`Tape.GraphData.jvpCtx` of its executable graphs) runs with its forward pass:
each node maps the tangents of the values before it, at the context the forward pass computes, to
the tangent of its value. `RuntimeApprox.tangent_approx` composes the local bounds over the whole
graph by induction, as `eval_approx` does for the forward pass, with the forward bounds of
`eval_approx` at each node's context.
-/

@[expose] public section

namespace TorchLean

noncomputable section

variable {α : Type} [Storage α]

/-- A `FwdNode` extended with an error bound for the JVP of its runtime node against that of its
spec node.

`jvp_sound` relates the two JVP maps of the executable nodes to each other. That either is a
derivative needs a separate node contract. -/
structure RuntimeApprox.TanNode (toSpec : α → ℝ) {ΔR ΔA : Type} (dR : ΔR) (dA : ΔA)
    (Γ : List Shape) (τ : Shape) extends RuntimeApprox.FwdNode (α := α) toSpec dR dA Γ τ where
  /-- The bound on the output tangent, computed from the context bounds, the runtime context, the
  bounds of the context tangent and the runtime context tangent. -/
  jvpBound : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → RuntimeApprox.ErrorBounds Γ →
      TensorPack α Γ → ℝ
  /-- The condition under which `jvpBound` holds, `True` for a bound that holds everywhere. -/
  jvpPremise : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → RuntimeApprox.ErrorBounds Γ →
      TensorPack α Γ → Prop := fun _ _ _ _ => True
  /-- Soundness of `jvpBound`: if the context and the context tangent are approximated and the
  premise holds, the runtime JVP approximates the spec JVP within `jvpBound`. -/
  jvp_sound : ∀ (ctxS : TensorPack ℝ Γ) (ctxR : TensorPack α Γ)
      (epsCtx : RuntimeApprox.ErrorBounds Γ) (dctxS : TensorPack ℝ Γ) (dctxR : TensorPack α Γ)
      (epsTan : RuntimeApprox.ErrorBounds Γ),
      jvpPremise epsCtx ctxR epsTan dctxR →
      RuntimeApprox.ApproxCtx (α := α) toSpec ctxS ctxR epsCtx →
      RuntimeApprox.ApproxCtx (α := α) toSpec dctxS dctxR epsTan →
        ApproxTensor (α := α) (toSpec := toSpec) (real.jvp ctxS dctxS dR)
          (runtime.jvp ctxR dctxR dA) (jvpBound epsCtx ctxR epsTan dctxR)

/-
A tangent graph is a `SnocGraph` of `TanNode`s. Its forward graph `g.map TanNode.toFwdNode` gives
its executable graphs, whose evaluations `RuntimeApprox.eval_approx` bounds. The bounds below
follow `Tape.GraphData.jvpCtx` of the runtime graph.
-/

namespace RuntimeApprox

open Tape

variable {toSpec : α → ℝ} {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA}

/-- Error bounds for the JVP (`Tape.GraphData.jvpCtx`) of the runtime graph against that of the
spec graph, from the bounds `epsIn` of the inputs and `epsTan` of their tangents, propagated in the
same order. -/
def tangentBounds {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (TanNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) (epsTan : ErrorBounds Γ)
    (dxR : TensorPack α Γ) : ErrorBounds (Γ ++ ss) :=
  g.eval (fun h => Pack.cast h)
    (fun previous node eps =>
      Pack.snoc eps (node.jvpBound (evalBounds (previous.map TanNode.toFwdNode) epsIn xR)
        (GraphData.eval ((previous.map TanNode.toFwdNode).map FwdNode.runtime) xR dA) eps
        (GraphData.jvpCtx ((previous.map TanNode.toFwdNode).map FwdNode.runtime) xR dxR dA)))
    epsTan

/-- The premises of the JVP bounds of the nodes of a tangent graph, each at the bounds and runtime
values that reach its node. -/
def tangentPremises {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (TanNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) (epsTan : ErrorBounds Γ) (dxR : TensorPack α Γ) :
    Prop :=
  g.All fun previous node =>
    node.jvpPremise (evalBounds (previous.map TanNode.toFwdNode) epsIn xR)
      (GraphData.eval ((previous.map TanNode.toFwdNode).map FwdNode.runtime) xR dA)
      (tangentBounds previous epsIn xR epsTan dxR)
      (GraphData.jvpCtx ((previous.map TanNode.toFwdNode).map FwdNode.runtime) xR dxR dA)

/--
End-to-end forward-mode approximation: if the runtime inputs `xR` approximate the spec inputs `xS`
with bounds `epsIn`, the runtime input tangents `dxR` approximate `dxS` with bounds `epsTan`, and
the premises of the forward and JVP bounds hold, then the JVP (`Tape.GraphData.jvpCtx`) of the
runtime graph at `dA` approximates that of the spec graph at `dR` with the bounds
`tangentBounds g epsIn xR epsTan dxR`.
-/
theorem tangent_approx {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (TanNode (α
    := α) toSpec dR dA) Γ ss)
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ)
    (dxS : TensorPack ℝ Γ) (dxR : TensorPack α Γ) (epsTan : ErrorBounds Γ)
    (hx : ApproxCtx (α := α) toSpec xS xR epsIn)
    (hdx : ApproxCtx (α := α) toSpec dxS dxR epsTan)
    (hforward : evalPremises (g.map TanNode.toFwdNode) epsIn xR)
    (htangent : tangentPremises g epsIn xR epsTan dxR) :
    ApproxCtx (α := α) toSpec
      (GraphData.jvpCtx ((g.map TanNode.toFwdNode).map FwdNode.real) xS dxS dR)
      (GraphData.jvpCtx ((g.map TanNode.toFwdNode).map FwdNode.runtime) xR dxR dA)
      (tangentBounds g epsIn xR epsTan dxR) := by
  induction g with
  | nil => exact ApproxCtx.cast (List.append_nil Γ).symm hdx
  | snoc g node ih =>
      have ih' := ih hforward.1 htangent.1
      exact ApproxCtx.cast (SnocList.append_toList_snoc _ _ _)
        (ApproxCtx.snoc ih' (node.jvp_sound _ _ _ _ _ _ htangent.2
          (eval_approx (g.map TanNode.toFwdNode) xS xR epsIn hx hforward.1) ih'))

end RuntimeApprox

end

end TorchLean

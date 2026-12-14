/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Forward

/-!
# Backward graph approximation

Error bounds for reverse-mode evaluation of runtime graphs against their spec, the backward
counterpart of `TorchLean/Verify/RuntimeApprox/Graph/Forward.lean`. A reverse graph is a
`SnocGraph` of `RevNode`s in topological order. Each node is a `FwdNode`, the executable nodes at
`ℝ` and at the runtime scalar with the bound of their forward maps, with the bound transformer
`vjpBound` of their VJP maps and its soundness lemma `vjp_sound`.

The forward pass of a reverse graph `g` is that of `g.map RevNode.toFwdNode`, which
`RuntimeApprox.eval_approx` bounds. The reverse passes are `Tape.GraphData.backpropCtx` of the
executable graphs, and `RuntimeApprox.backprop_approx` composes the local VJP bounds and the
accumulation bounds over the whole graph by induction, as `eval_approx` does for the forward pass,
reading each node's context from the saved forward context instead of evaluating the prefix
again. Accumulation adds context cotangents, so the theorem
takes the bound of that addition and its soundness as parameters (`addBound`, `addSound`).
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

noncomputable section

variable {α : Type} [Storage α]

-- Reverse-mode graph nodes carrying forward and VJP approximation data.

/-- A `FwdNode` extended with an error bound for the VJP of its runtime node against that of its
spec node.

`vjp_sound` relates the two VJP maps of the executable nodes to each other. Derivative correctness
of either map needs a separate node contract. -/
structure RuntimeApprox.RevNode (toSpec : α → ℝ) {ΔR ΔA : Type} (dR : ΔR) (dA : ΔA)
    (Γ : List Shape) (τ : Shape) extends RuntimeApprox.FwdNode (α := α) toSpec dR dA Γ τ where
  /-- Bounds on the context cotangent, computed from the context bounds, the output-cotangent bound
  and the runtime context and cotangent. -/
  vjpBound : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → ℝ → Tensor α τ →
      RuntimeApprox.ErrorBounds Γ
  /-- The condition on the same arguments under which `vjpBound` holds, `True` for a bound that
  holds everywhere. -/
  vjpPremise : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → ℝ → Tensor α τ → Prop :=
    fun _ _ _ _ => True
  /-- Soundness of `vjpBound`: if its premise holds and the context and the output cotangent are
  approximated, the runtime VJP approximates the spec VJP within `vjpBound`. -/
  vjp_sound : ∀ (ctxS : TensorPack ℝ Γ) (ctxR : TensorPack α Γ)
      (epsCtx : RuntimeApprox.ErrorBounds Γ) (δS : Tensor ℝ τ) (δR : Tensor α τ) (epsδ : ℝ),
      vjpPremise epsCtx ctxR epsδ δR →
      RuntimeApprox.ApproxCtx (α := α) toSpec ctxS ctxR epsCtx →
      ApproxTensor (α := α) (toSpec := toSpec) δS δR epsδ →
        RuntimeApprox.ApproxCtx (α := α) toSpec (real.vjp ctxS dR δS) (runtime.vjp ctxR dA δR)
          (vjpBound epsCtx ctxR epsδ δR)

/-
A reverse graph is a `SnocGraph` of `RevNode`s. Its forward graph `g.map RevNode.toFwdNode` forgets
the VJP bounds, so `RuntimeApprox.eval_approx` bounds its evaluations, and its executable graphs
are those of the forward graph. The bounds below follow `Tape.GraphData.backpropCtxSaved` of the
runtime graph over a saved forward trace: a node reads its own context by dropping its value from
the saved one, so no prefix of the graph is evaluated again.
-/

namespace RuntimeApprox

open Tape

variable {toSpec : α → ℝ} {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA}

/--
Error bounds for the reverse pass of the runtime graph against that of the spec graph, over saved
forward contexts, propagated in the same order from a saved forward trace (the runtime context and
its bounds, as `evalTrace` returns them) and the seed bounds with the runtime seeds. The parameter
`addBound` gives the bounds of a context-wise sum from the bounds of the two addends. It also reads
the runtime addends, which a rounding model needs to bound the rounding of the sum, so the state
carries the runtime seeds.
-/
def backpropBoundsSaved [Add α] {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss)
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (trace : TensorPack α (Γ ++ ss) × ErrorBounds (Γ ++ ss))
    (seeds : ErrorBounds (Γ ++ ss) × TensorPack α (Γ ++ ss)) : ErrorBounds Γ :=
  (g.backprop
    (S := fun Δ => (TensorPack α Δ × ErrorBounds Δ) × (ErrorBounds Δ × TensorPack α Δ))
    (fun h p => ((Pack.cast h p.1.1, Pack.cast h p.1.2), (Pack.cast h p.2.1, Pack.cast h p.2.2)))
    (fun _ node p =>
      let ctxR := (Pack.unsnoc p.1.1).1
      let contrib := node.runtime.vjp ctxR dA (Pack.unsnoc p.2.2).2
      ((ctxR, (Pack.unsnoc p.1.2).1),
        (addBound (Pack.unsnoc p.2.1).1
            (node.vjpBound (Pack.unsnoc p.1.2).1 ctxR (Pack.unsnoc p.2.1).2
              (Pack.unsnoc p.2.2).2)
            (Pack.unsnoc p.2.2).1 contrib,
          TensorPack.add (Pack.unsnoc p.2.2).1 contrib)))
    (trace, seeds)).2.1

/-- Error bounds for the reverse pass of the runtime graph against that of the spec graph:
`backpropBoundsSaved` over the forward trace `evalTrace`, one forward pass for the runtime context
and its bounds. -/
def backpropBounds [Add α] {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ)
    (epsSeed : ErrorBounds (Γ ++ ss)) (seedR : TensorPack α (Γ ++ ss))
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ) :
    ErrorBounds Γ :=
  backpropBoundsSaved g addBound (evalTrace (g.map RevNode.toFwdNode) epsIn xR) (epsSeed, seedR)

/-- The VJP premises of all nodes in the reverse pass of `backpropBoundsSaved`: each node's
premise holds at its context bounds and runtime context, read from the saved forward trace, and at
its seed bound and runtime seed, as accumulated by the reverse pass. -/
def backpropPremisesSaved [Add α] {Γ : List Shape}
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ) :
    {ss : SnocList Shape} → SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss →
      TensorPack α (Γ ++ ss) × ErrorBounds (Γ ++ ss) →
      ErrorBounds (Γ ++ ss) × TensorPack α (Γ ++ ss) → Prop
  | _, .nil, _, _ => True
  | _, .snoc (ss := ss) (τ := τ) g node, trace, seeds =>
      let ctxR := (Pack.unsnoc (Pack.cast (SnocList.append_toList_snoc Γ ss τ).symm trace.1)).1
      let epsCtx := (Pack.unsnoc (Pack.cast (SnocList.append_toList_snoc Γ ss τ).symm trace.2)).1
      let eps := Pack.unsnoc (Pack.cast (SnocList.append_toList_snoc Γ ss τ).symm seeds.1)
      let seed := Pack.unsnoc (Pack.cast (SnocList.append_toList_snoc Γ ss τ).symm seeds.2)
      let contrib := node.runtime.vjp ctxR dA seed.2
      node.vjpPremise epsCtx ctxR eps.2 seed.2 ∧
        backpropPremisesSaved addBound g (ctxR, epsCtx)
          (addBound eps.1 (node.vjpBound epsCtx ctxR eps.2 seed.2) seed.1 contrib,
            TensorPack.add seed.1 contrib)

/-- The VJP premise of every node in the reverse pass of `backpropBounds`: `backpropPremisesSaved`
over the forward trace `evalTrace`. -/
def backpropPremises [Add α] {Γ : List Shape} {ss : SnocList Shape} (epsIn : ErrorBounds Γ)
    (xR : TensorPack α Γ)
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (g : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss) (epsSeed : ErrorBounds (Γ ++ ss))
    (seedR : TensorPack α (Γ ++ ss)) : Prop :=
  backpropPremisesSaved addBound g (evalTrace (g.map RevNode.toFwdNode) epsIn xR) (epsSeed, seedR)

/-- The reverse passes over saved contexts that approximate each other with their bounds:
`backprop_approx` for any saved forward contexts, which only need to satisfy `ApproxCtx`, under the
VJP premises along the pass. -/
theorem approxCtx_backpropSaved [Add α] {Γ : List Shape}
    (addBound : {Δ : List Shape} → ErrorBounds Δ → ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → ErrorBounds Δ)
    (addSound : ∀ {Δ : List Shape} (xS yS : TensorPack ℝ Δ)
      (xR yR : TensorPack α Δ) (epsx epsy : ErrorBounds Δ),
      ApproxCtx (α := α) toSpec xS xR epsx →
      ApproxCtx (α := α) toSpec yS yR epsy →
        ApproxCtx (α := α) toSpec (TensorPack.add (α := ℝ) xS yS)
          (TensorPack.add (α := α) xR yR) (addBound epsx epsy xR yR)) :
    ∀ {ss : SnocList Shape} (g : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss)
      (ctxS seedS : TensorPack ℝ (Γ ++ ss)) (ctxR seedR : TensorPack α (Γ ++ ss))
      (epsCtx epsSeed : ErrorBounds (Γ ++ ss)),
      ApproxCtx (α := α) toSpec ctxS ctxR epsCtx →
      ApproxCtx (α := α) toSpec seedS seedR epsSeed →
      backpropPremisesSaved addBound g (ctxR, epsCtx) (epsSeed, seedR) →
        ApproxCtx (α := α) toSpec
          (GraphData.backpropCtxSaved ((g.map RevNode.toFwdNode).map FwdNode.real) dR ctxS seedS)
          (GraphData.backpropCtxSaved ((g.map RevNode.toFwdNode).map FwdNode.runtime) dA ctxR
            seedR)
          (backpropBoundsSaved g addBound (ctxR, epsCtx) (epsSeed, seedR))
  | _, .nil, _, _, _, _, _, _, _, hseed, _ => ApproxCtx.cast (List.append_nil Γ) hseed
  | _, .snoc g node, _, _, _, _, _, _, hctx, hseed, hpremises => by
      have hc := ApproxCtx.unsnoc (ApproxCtx.cast (SnocList.append_toList_snoc _ _ _).symm hctx)
      have hs := ApproxCtx.unsnoc (ApproxCtx.cast (SnocList.append_toList_snoc _ _ _).symm hseed)
      exact approxCtx_backpropSaved addBound addSound g _ _ _ _ _ _ hc.1
        (addSound _ _ _ _ _ _ hs.1 (node.vjp_sound _ _ _ _ _ _ hpremises.1 hc.1 hs.2))
        hpremises.2

/--
End-to-end reverse-mode approximation: if the runtime inputs `xR` approximate the spec inputs `xS`
with bounds `epsIn`, the runtime seeds `seedR` approximate the spec seeds `seedS` with bounds
`epsSeed`, and the premises of the forward pass (`evalPremises`) and of the reverse pass
(`backpropPremises`) hold, then the reverse pass (`Tape.GraphData.backpropCtx`) of the runtime
graph at `dA` from `seedR` approximates that of the spec graph at `dR` from `seedS` with the bounds
`backpropBounds g epsIn xR epsSeed seedR addBound`.

Beyond the local VJP bounds, the proof needs one rule for accumulation: `addBound` bounds a
context-wise sum and `addSound` proves that bound. For exact reals `addSound` is elementary, and
for rounding models it carries the rounding-error analysis of the addition.
-/
theorem backprop_approx [Add α] {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (RevNode (α := α) toSpec dR dA) Γ ss)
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
    (hforward : evalPremises (g.map RevNode.toFwdNode) epsIn xR)
    (hreverse : backpropPremises epsIn xR addBound g epsSeed seedR) :
    ApproxCtx (α := α) toSpec
      (GraphData.backpropCtx ((g.map RevNode.toFwdNode).map FwdNode.real) xS dR seedS)
      (GraphData.backpropCtx ((g.map RevNode.toFwdNode).map FwdNode.runtime) xR dA seedR)
      (backpropBounds g epsIn xR epsSeed seedR addBound) := by
  rw [← GraphData.backpropCtxSaved_eval, ← GraphData.backpropCtxSaved_eval,
    ← evalTrace_fst (g.map RevNode.toFwdNode) epsIn xR]
  exact approxCtx_backpropSaved addBound addSound g _ _ _ _ _ _
    (approxCtx_evalTrace (g.map RevNode.toFwdNode) xS xR epsIn hx hforward) hseed hreverse

end RuntimeApprox

end

end TorchLean

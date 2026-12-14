/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox
public import TorchLean.Tensor.SnocGraph
public import TorchLean.NN.TypedGraph.Data
-- `Idx` and `getIdx`: one definition of a typed context index, shared with the tape proofs.
public import TorchLean.NN.Tape.Graph -- shake: keep

/-!
# Forward graph approximation

`RuntimeApprox.eval_approx` composes, over a forward graph (a `SnocGraph` of `FwdNode`s), the local
bounds that `RuntimeApprox.FwdNode.sound` supplies. A node is a certificate on executable nodes: it
holds the `Tape.NodeData` at `ℝ` and at the runtime scalar and bounds the forward map of the second
against that of the first, so the graphs it bounds are the executable graphs `g.map FwdNode.real`
and `g.map FwdNode.runtime` themselves. Each node receives a heterogeneous context of tensors and
an aligned `ErrorBounds` of scalar error bounds. The shape list indexes the context by the shapes
of its entries, and the tensors hold the data.

The framework does not depend on the backend and admits noncomputable rounding models such as
FloatLib's `NF`, so a propagated bound need not be an executable numerical calculation.
Instantiating the node contracts with native arithmetic takes a separate correspondence proof for
each operation.
-/

@[expose] public section

namespace TorchLean

open Robustness

noncomputable section

-- ---------------------------------------------------------------------------
-- Error vectors aligned with contexts
-- ---------------------------------------------------------------------------

/-- Scalar error bounds aligned with a context shape list. -/
abbrev RuntimeApprox.ErrorBounds : List Shape → Type := Pack fun _ : Shape => ℝ

-- Context approximation predicates for forward runtime graphs.

variable {α : Type} [Storage α]

/-- Entrywise approximation of contexts: at each position the runtime tensor approximates the spec
tensor (`ApproxTensor`) with the bound at that position of the `ErrorBounds`. -/
def RuntimeApprox.ApproxCtx (toSpec : α → ℝ) : {ss : List Shape} →
    TensorPack ℝ ss → TensorPack α ss → RuntimeApprox.ErrorBounds ss → Prop
  | [], .nil, .nil, .nil => True
  | _ :: ss, .cons x xs, .cons y ys, .cons e es =>
      ApproxTensor (α := α) (toSpec := toSpec) x y e ∧
          RuntimeApprox.ApproxCtx (ss := ss) toSpec xs ys es

/--
Scoped notation for `ApproxCtx`.

```lean
open scoped TorchLean.ApproxTensor
-- `ΓS` is an approximate view of `ΓR` with per-entry bounds `eps`:
ΓS ≈ᶜ[toSpec] ΓR : eps
```

The notation is scoped to avoid polluting unrelated code.
-/
scoped[TorchLean.ApproxTensor] notation:50 ΓS " ≈ᶜ[" toSpec "] " ΓR " : " eps =>
  RuntimeApprox.ApproxCtx (toSpec := toSpec) ΓS ΓR eps

/--
Transport a context approximation across an equality of shape lists. Reassociating the `Γ ++ ss`
indices needs it, since casts are unavoidable in this `List Shape`-indexed encoding.
-/
theorem RuntimeApprox.ApproxCtx.cast {toSpec : α → ℝ} {ss₁ ss₂ : List Shape} (h : ss₁ = ss₂)
    {xS : TensorPack ℝ ss₁} {xR : TensorPack α ss₁} {eps : RuntimeApprox.ErrorBounds ss₁} :
    RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps →
      RuntimeApprox.ApproxCtx (α := α) toSpec
        (Pack.cast (ss₁ := ss₁) (ss₂ := ss₂) h xS)
        (Pack.cast (ss₁ := ss₁) (ss₂ := ss₂) h xR)
        (Pack.cast (ss₁ := ss₁) (ss₂ := ss₂) h eps) := by
  cases h
  simp

/--
If a context is approximated with bounds `eps` and a tensor with bound `e`, then the context
extended by that tensor is approximated with `eps` extended by `e`. The induction step of
`eval_approx` uses it to add each node's output.
-/
theorem RuntimeApprox.ApproxCtx.snoc {toSpec : α → ℝ} {ss : List Shape} {τ : Shape}
    {xS : TensorPack ℝ ss} {xR : TensorPack α ss} {eps : RuntimeApprox.ErrorBounds ss}
    (hx : RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps)
    {yS : Tensor ℝ τ} {yR : Tensor α τ} {e : ℝ}
    (hy : ApproxTensor (α := α) (toSpec := toSpec) yS yR e) :
    RuntimeApprox.ApproxCtx (α := α) toSpec
      (Pack.snoc (ss := ss) xS yS)
      (Pack.snoc (ss := ss) xR yR)
      (Pack.snoc (ss := ss) (τ := τ) eps e) := by
  induction ss with
  | nil =>
      cases xS
      cases xR
      cases eps
      simpa [Pack.snoc, RuntimeApprox.ApproxCtx] using And.intro hy True.intro
  | cons s ss ih =>
      cases xS with
      | cons xSh xSt =>
          cases xR with
          | cons xRh xRt =>
              cases eps with
              | cons eh et =>
                  have hx' : RuntimeApprox.ApproxCtx (α := α) toSpec xSt xRt et := hx.2
                  have ih' := ih hx'
                  exact And.intro hx.1 ih'

/-- If `ApproxCtx` holds with bounds `eps`, the `i`th runtime entry approximates the `i`th spec
entry with bound `Pack.get eps i`. -/
theorem RuntimeApprox.ApproxCtx.get {toSpec : α → ℝ} {Γ : List Shape}
    {xS : TensorPack ℝ Γ} {xR : TensorPack α Γ} {eps : RuntimeApprox.ErrorBounds Γ}
    (h : RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps) (i : Fin Γ.length) :
    ApproxTensor (α := α) (toSpec := toSpec)
      (Pack.get xS i)
      (Pack.get xR i)
      (Pack.get eps i) := by
  induction Γ with
  | nil => exact i.elim0
  | cons s0 Γ ih =>
      cases xS with
      | cons xSh xSt =>
          cases xR with
          | cons xRh xRt =>
              cases eps with
              | cons eh et =>
                  cases i with
                  | mk iVal hiVal =>
                      cases iVal with
                      | zero =>
                          change ApproxTensor toSpec xSh xRh eh
                          exact h.1
                      | succ j =>
                          have := ih (xS := xSt) (xR := xRt) (eps := et) h.2
                            ⟨j, Nat.lt_of_succ_lt_succ hiVal⟩
                          simpa [Pack.get] using this

/--
Split a context approximation for `ss ++ [τ]` into:
- a previous context approximation for `ss`, and
- a single-tensor approximation for the last entry of shape `τ`.
-/
theorem RuntimeApprox.ApproxCtx.unsnoc {toSpec : α → ℝ} {ss : List Shape} {τ : Shape}
    {xS : TensorPack ℝ (ss ++ [τ])} {xR : TensorPack α (ss ++ [τ])}
    {eps : RuntimeApprox.ErrorBounds (ss ++ [τ])} :
    RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps →
      RuntimeApprox.ApproxCtx (α := α) toSpec
          (Pack.unsnoc (ss := ss) (τ := τ) xS).1
          (Pack.unsnoc (ss := ss) (τ := τ) xR).1
          (Pack.unsnoc (ss := ss) (τ := τ) eps).1
        ∧
      ApproxTensor (α := α) (toSpec := toSpec)
          (Pack.unsnoc (ss := ss) (τ := τ) xS).2
          (Pack.unsnoc (ss := ss) (τ := τ) xR).2
          (Pack.unsnoc (ss := ss) (τ := τ) eps).2 := by
  intro h
  induction ss with
  | nil =>
      cases xS with
      | cons tS xsS =>
          cases xsS with
          | nil =>
              cases xR with
              | cons tR xsR =>
                  cases xsR with
                  | nil =>
                      cases eps with
                      | cons e es =>
                          cases es with
                          | nil =>
                              refine And.intro ?_ ?_
                              · simp [Pack.unsnoc, RuntimeApprox.ApproxCtx]
                              · simpa [Pack.unsnoc, RuntimeApprox.ApproxCtx]
                                  using h.1
  | cons s ss ih =>
      cases xS with
      | cons xSh xSt =>
          cases xR with
          | cons xRh xRt =>
              cases eps with
              | cons eh et =>
                  have hx : ApproxTensor (α := α) (toSpec := toSpec) xSh xRh eh := h.1
                  have ht : RuntimeApprox.ApproxCtx (α := α) toSpec xSt xRt et := h.2
                  have ih' := ih (xS := xSt) (xR := xRt) (eps := et) ht
                  refine And.intro ?_ ?_
                  · simpa [Pack.unsnoc, RuntimeApprox.ApproxCtx]
                      using And.intro hx ih'.1
                  · simpa [Pack.unsnoc] using ih'.2

-- ---------------------------------------------------------------------------
-- Typed indexing into contexts (for building graphs)
-- ---------------------------------------------------------------------------

/-- The error bound at a typed index `Idx Γ s`. -/
def RuntimeApprox.ErrorBounds.getIdx {Γ : List Shape} {s : Shape} (es : RuntimeApprox.ErrorBounds Γ)
    (idx : Idx Γ s) : ℝ :=
  Pack.get es idx.pos

/-- Read an indexed tensor approximation with its aligned scalar error bound. -/
theorem RuntimeApprox.ApproxCtx.getIdx {toSpec : α → ℝ} {Γ : List Shape} {s : Shape}
    {xS : TensorPack ℝ Γ} {xR : TensorPack α Γ} {eps : RuntimeApprox.ErrorBounds Γ}
    (h : RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps) (idx : Idx Γ s) :
    ApproxTensor (α := α) (toSpec := toSpec)
      (TensorPack.getIdx (α := ℝ) xS idx)
      (TensorPack.getIdx (α := α) xR idx)
      (RuntimeApprox.ErrorBounds.getIdx (Γ := Γ) (s := s) eps idx) := by
  cases idx with
  | mk i hshape =>
      have h' := get (α := α) (toSpec := toSpec) (xS := xS) (xR := xR) (eps := eps) h i
      cases hshape
      simpa [Idx, TensorPack.getIdx, RuntimeApprox.ErrorBounds.getIdx] using h'

-- ---------------------------------------------------------------------------
-- Context-wise addition, as reverse-mode accumulation charges it
-- ---------------------------------------------------------------------------

/-- The bound of the context-wise sum of two contexts: at each slot the bound `addBound` of the sum
of two tensors, at the slot's bounds and runtime tensors. Reverse-mode accumulation charges it each
time a node's contribution is added to the running seed (`RuntimeApprox.Accumulation`). -/
def RuntimeApprox.ctxAddBoundOf (addBound : {s : Shape} → ℝ → ℝ → Tensor α s → Tensor α s → ℝ) :
    {Δ : List Shape} → RuntimeApprox.ErrorBounds Δ → RuntimeApprox.ErrorBounds Δ →
      TensorPack α Δ → TensorPack α Δ → RuntimeApprox.ErrorBounds Δ
  | [], .nil, .nil, .nil, .nil => .nil
  | _ :: _, .cons ex exs, .cons ey eys, .cons x xs, .cons y ys =>
      .cons (addBound ex ey x y) (ctxAddBoundOf addBound exs eys xs ys)

/-- The context-wise sum of two context approximations is within `ctxAddBoundOf addBound`, slot by
slot from the theorem `add_sound` of the tensor bound `addBound`, at every runtime scalar. -/
theorem RuntimeApprox.ApproxCtx.add_of [Add α] {toSpec : α → ℝ}
    {addBound : {s : Shape} → ℝ → ℝ → Tensor α s → Tensor α s → ℝ}
    (add_sound : ∀ {s : Shape} {xS yS : Tensor ℝ s} {xR yR : Tensor α s} {ex ey : ℝ},
      ApproxTensor (toSpec := toSpec) xS xR ex → ApproxTensor (toSpec := toSpec) yS yR ey →
        ApproxTensor (toSpec := toSpec) (xS + yS) (xR + yR) (addBound ex ey xR yR))
    {Δ : List Shape} (xS yS : TensorPack ℝ Δ) (xR yR : TensorPack α Δ)
    (epsx epsy : RuntimeApprox.ErrorBounds Δ) :
    RuntimeApprox.ApproxCtx toSpec xS xR epsx → RuntimeApprox.ApproxCtx toSpec yS yR epsy →
      RuntimeApprox.ApproxCtx toSpec (TensorPack.add (α := ℝ) xS yS)
        (TensorPack.add (α := α) xR yR) (RuntimeApprox.ctxAddBoundOf addBound epsx epsy xR yR) := by
  intro hx hy
  induction Δ with
  | nil => cases xS; cases yS; cases xR; cases yR; cases epsx; cases epsy; trivial
  | cons s ss ih =>
      cases xS; cases yS; cases xR; cases yR; cases epsx; cases epsy
      exact ⟨add_sound hx.1 hy.1, ih _ _ _ _ _ _ hx.2 hy.2⟩

-- ---------------------------------------------------------------------------
-- A forward-only tape/SSA graph with local approximation lemmas
-- ---------------------------------------------------------------------------

/--
A certified node of a forward SSA graph: the executable node `real` at `ℝ` (the specification) and
`runtime` at the runtime scalar `α`, a scalar error bound for the output of `runtime` at the
environment `dA` against that of `real` at `dR`, and the local theorem `sound` behind that bound. If
the input context is approximated with bounds `eps` (`ApproxCtx`) and the premise of the bound
holds, the output is approximated with error at most `bound eps xR` (`ApproxTensor`). The bound and
the premise read the runtime context, so they can depend on the data: a rounding model with overflow
or a branch on computed values bounds a node only where its values are finite or its branches agree.
-/
structure RuntimeApprox.FwdNode (toSpec : α → ℝ) {ΔR ΔA : Type} (dR : ΔR) (dA : ΔA)
    (Γ : List Shape) (τ : Shape) where
  /-- The executable node at `ℝ`, the specification. -/
  real : Tape.NodeData ℝ ΔR Γ τ
  /-- The executable node at the runtime scalar. -/
  runtime : Tape.NodeData α ΔA Γ τ
  /-- Error bound computed from the current context bounds and runtime values. -/
  bound : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → ℝ
  /-- The condition on the context bounds and the runtime context under which `bound` holds,
  `True` for a bound that holds everywhere. -/
  premise : RuntimeApprox.ErrorBounds Γ → TensorPack α Γ → Prop := fun _ _ => True
  /-- Local approximation theorem for this node. -/
  sound : ∀ (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ)
      (eps : RuntimeApprox.ErrorBounds Γ), premise eps xR →
      RuntimeApprox.ApproxCtx (α := α) toSpec xS xR eps →
        ApproxTensor (α := α) (toSpec := toSpec) (real.forward xS dR) (runtime.forward xR dA)
          (bound eps xR)

/-
A forward graph is a `SnocGraph` of `FwdNode`s, `SnocGraph (RuntimeApprox.FwdNode toSpec dR dA) Γ
ss`. Its executable graphs are `g.map FwdNode.real` at `ℝ` and `g.map FwdNode.runtime` at `α`, whose
evaluations (`Tape.GraphData.eval`) at `dR` and `dA` return contexts of shape list `Γ ++ ss`; the
bounds below follow the runtime evaluation.
-/

namespace RuntimeApprox

open Tape

variable {toSpec : α → ℝ} {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA}

/--
The runtime context and its error bounds, in one pass from the first node to the last. Each node
computes its output and its output bound from the context and the bounds built so far, so no
prefix of the graph is evaluated again. The first component is the evaluation of the runtime graph
(`evalTrace_fst`); a reverse pass reads both components back (`backpropBounds`).
-/
def evalTrace {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (FwdNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) :
    TensorPack α (Γ ++ ss) × ErrorBounds (Γ ++ ss) :=
  g.eval (S := fun Δ => TensorPack α Δ × ErrorBounds Δ)
    (fun h p => (Pack.cast h p.1, Pack.cast h p.2))
    (fun _ node p =>
      (Pack.snoc p.1 (node.runtime.forward p.1 dA), Pack.snoc p.2 (node.bound p.2 p.1)))
    (xR, epsIn)

/-- The runtime context of `evalTrace` is the evaluation of the runtime graph at `dA`. -/
theorem evalTrace_fst {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (FwdNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) :
    (evalTrace g epsIn xR).1 = GraphData.eval (g.map FwdNode.runtime) xR dA := by
  induction g with
  | nil => rfl
  | snoc g node ih =>
      change Pack.cast (SnocList.append_toList_snoc _ _ _) (Pack.snoc (evalTrace g epsIn xR).1
          (node.runtime.forward (evalTrace g epsIn xR).1 dA)) =
        Pack.cast (SnocList.append_toList_snoc _ _ _)
          (Pack.snoc (GraphData.eval (g.map FwdNode.runtime) xR dA)
            (node.runtime.forward (GraphData.eval (g.map FwdNode.runtime) xR dA) dA))
      rw [ih]

/--
Propagate an input error list `epsIn` through the whole graph, producing bounds for `Γ ++ ss`:
the bounds of `evalTrace`. Each node computes its output bound from the current bounds and the
runtime context, and `evalBounds` composes these local transformers along the graph.
-/
def evalBounds {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (FwdNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) : ErrorBounds (Γ ++ ss) :=
  (evalTrace g epsIn xR).2

/-- The premises of all nodes of a forward graph: each node's premise holds at its input bounds,
as computed by `evalBounds` on the preceding graph, and at the context the runtime graph computes
there. -/
def evalPremises {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (FwdNode (α
    := α) toSpec dR dA) Γ ss)
    (epsIn : ErrorBounds Γ) (xR : TensorPack α Γ) : Prop :=
  g.All fun previous node =>
    node.premise (evalBounds previous epsIn xR)
      (GraphData.eval (previous.map FwdNode.runtime) xR dA)

/-- `eval_approx` on the two components of `evalTrace`. -/
theorem approxCtx_evalTrace {Γ : List Shape} {ss : SnocList Shape}
    (g : SnocGraph (FwdNode (α := α) toSpec dR dA) Γ ss)
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ)
    (hIn : ApproxCtx (α := α) toSpec xS xR epsIn) (hpremises : evalPremises g epsIn xR) :
    ApproxCtx (α := α) toSpec (GraphData.eval (g.map FwdNode.real) xS dR) (evalTrace g epsIn xR).1
      (evalTrace g epsIn xR).2 := by
  induction g with
  | nil => exact ApproxCtx.cast (List.append_nil Γ).symm hIn
  | snoc g node ih =>
      have hpremise : node.premise (evalTrace g epsIn xR).2 (evalTrace g epsIn xR).1 := by
        rw [evalTrace_fst]
        exact hpremises.2
      exact ApproxCtx.cast (SnocList.append_toList_snoc _ _ _)
        (ApproxCtx.snoc (ih hpremises.1) (node.sound _ _ _ hpremise (ih hpremises.1)))

/--
End-to-end forward approximation for a forward graph: if every input tensor in `xR` is within its
bound in `epsIn` of the matching spec tensor in `xS` and the premise of every node holds
(`evalPremises`), then the context that the runtime graph computes at `dA` is within the bounds
`evalBounds g epsIn xR` of the context that the spec graph computes at `dR`.

The proof is `approxCtx_evalTrace`, an induction over the graph. Each step applies the node's
local theorem `RuntimeApprox.FwdNode.sound` and extends the context approximation with
`RuntimeApprox.ApproxCtx.snoc`.
-/
theorem eval_approx {Γ : List Shape} {ss : SnocList Shape} (g : SnocGraph (FwdNode (α
    := α) toSpec dR dA) Γ ss)
    (xS : TensorPack ℝ Γ) (xR : TensorPack α Γ) (epsIn : ErrorBounds Γ)
    (hIn : ApproxCtx (α := α) toSpec xS xR epsIn) (hpremises : evalPremises g epsIn xR) :
    ApproxCtx (α := α) toSpec (GraphData.eval (g.map FwdNode.real) xS dR)
      (GraphData.eval (g.map FwdNode.runtime) xR dA) (evalBounds g epsIn xR) := by
  rw [← evalTrace_fst g epsIn xR]
  exact approxCtx_evalTrace g xS xR epsIn hIn hpremises

end RuntimeApprox

end

end TorchLean

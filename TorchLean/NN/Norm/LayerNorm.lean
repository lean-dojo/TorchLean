/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Norm.LayerNorm.Eval
public import TorchLean.NN.Norm.RowNorm
public import TorchLean.NN.Norm.LayerNorm.Adjoint

/-!
# LayerNorm

Pointwise analytic correctness of the LayerNorm graph over `ℝ`, the proof-tape counterpart of the
spec `Tensor.layerNorm`. A `seqLen × embedDim` tensor is normalized across the last axis, the
row-wise normalizer is broadcast back over each token, and the affine parameters `gamma`/`beta` are
broadcast over the sequence dimension. The runtime API and the typed graph path both route through
that spec definition, and the theorems here prove that the reverse pass of the corresponding proof
graph is the adjoint of its Fréchet derivative.

The proof graph uses the square root and the reciprocal, so the main theorem is pointwise
(`GraphData.FDerivCorrectAt`): away from a zero root argument and a zero denominator, backprop is
the adjoint of the Fréchet derivative. The `OfDomain` and `_of_domain`
variants take the two domain assumptions at the execution point, positive `var + ε` and nonzero
`std`. The main statements take only `0 < ε`, since the row variance is a mean of squares and
therefore nonnegative (`varEps_pos_of_eps_pos` and `std_ne_zero_of_eps_pos` in
`TorchLean.NN.Norm.LayerNorm.Eval`).

The last section connects the graph to the spec. Before squaring, `Tensor.layerNorm` divides each
centered row by `Tensor.normalizationScale`, so that no unscaled square is summed, and it takes
the root of the scaled `var + ε`. Over the reals the scale cancels, so for a
nonempty last axis `outputCLM_evalVec_graph` shows that the output block of the graph
evaluation is `Tensor.toVec (Tensor.layerNorm X gamma beta)` for the packed inputs.
`LayerNorm.differentiableAt_forwardVec` and `LayerNorm.backprop_eq_fderiv_forwardVec` then
state differentiability and the adjoint rule for the spec function itself, as instances of
`Tape.GraphData.hasFDerivAt_output` and `Tape.Graph.backpropVec_single_eq_fderiv`. The
adjointness of `TorchLean.LayerNorm.jvp` and `TorchLean.LayerNorm.backward` is proved in
`TorchLean.NN.Norm.LayerNorm.Adjoint`. The companion `TorchLean.NN.Norm.LayerNorm.FDeriv`
module identifies that JVP with the Fréchet derivative and proves that the primitive backward rule
returns the same cotangents as this graph.

## PyTorch correspondence / citations
- Conceptually corresponds to `torch.nn.LayerNorm`: normalize along
  the last dimension, then apply affine parameters `(gamma,beta)`.
  https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
-/

@[expose] public section

open TorchLean.Shape (size size_cons)

namespace TorchLean

open scoped BigOperators

noncomputable section

namespace LayerNorm

open TorchLean.Tape.LawfulNode CtxVec

-- ---------------------------------------------------------------------------
-- Pointwise `Tape.GraphData.FDerivCorrectAt` for LayerNorm
-- ---------------------------------------------------------------------------

/--
Pointwise proof that `graph` satisfies `Tape.GraphData.FDerivCorrectAt` at `xV`, under the two
domain conditions there.

`hVarEpsPos` (every entry of `var + ε` is positive) makes the square root differentiable at the
execution point, and `hStdNe0` (every entry of `std` is nonzero) does the same for the
reciprocal. `graphFDerivAt` discharges both from `0 < ε`.
-/
def graphFDerivAtOfDomain
    {m n : Nat} (ε : ℝ) (xV : CtxVec (contextShapes m n))
    (hVarEpsPos :
      ∀ i : Fin (Shape.size [m]),
        0 < CtxVec.get (Γ := contextShapes m n ++ varianceSavedShapes m n) (s := [m])
          (idxVarEps (m := m) (n := n))
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (varianceSavedShapes m n))
            (graphVarEps (m := m) (n := n) ε).toData () xV) i)
    (hStdNe0 :
      ∀ i : Fin (Shape.size [m]),
        CtxVec.get (Γ := contextShapes m n ++ stdSavedShapes m n) (s := [m])
            (idxStd (m := m) (n := n))
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (stdSavedShapes m n))
            (graphStd (m := m) (n := n) ε).toData () xV) i ≠ 0) :
    Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
      (graph (m := m) (n := n) ε).toData () xV := by
  classical
  -- The nodes up to the epsilon-shifted variance (`varianceSavedShapes`).
  have hEmpty : Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := .nil)
      (.nil) () xV := PUnit.unit
  have hMean :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := [[m]]ₛ)
        (graphMean (m := m) (n := n)).toData () xV := by
    refine ⟨hEmpty, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm (CtxVec.getTensorCLM (idxX (m := m) (n := n) (ss := [])))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.mean_backward_eq_adjoint (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false .leftFold
            (Tensor.ReduceOrder.covers_leftFold _) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := .nil) (.nil) () xV)
  have hMeanBroadcast :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := [[m], [m, n]]ₛ)
        (graphMeanBroadcast (m := m) (n := n)).toData () xV := by
    refine ⟨hMean, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm (CtxVec.getTensorCLM (idxMean (m := m) (n := n)))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 1) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := [[m]]ₛ)
          (graphMean (m := m) (n := n)).toData () xV)
  have hCentered :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := [[m], [m, n], [m, n]]ₛ)
        (graphCentered (m := m) (n := n)).toData () xV := by
    refine ⟨hMeanBroadcast, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
          ((CtxVec.getTensorCLM (idxX (m := m) (n := n) (ss := [[m], [m, n]]ₛ))).prod
            (CtxVec.getTensorCLM (idxMeanBroadcast (m := m) (n := n)))))
        (cert := fun p δ => Op.sub_prod_backward_eq_adjoint p.fst p.snd δ)).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := [[m], [m, n]]ₛ)
          (graphMeanBroadcast (m := m) (n := n)).toData () xV)
  have hCenteredSq :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := [[m], [m, n], [m, n], [m, n]]ₛ)
        (graphCenteredSq (m := m) (n := n)).toData () xV := by
    refine ⟨hCentered, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
          ((CtxVec.getTensorCLM (idxCentered (m := m) (n := n))).prod
            (CtxVec.getTensorCLM (idxCentered (m := m) (n := n)))))
        (cert := fun p δ => Op.mul_prod_backward_eq_adjoint p.fst p.snd δ)).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := [[m], [m, n], [m, n]]ₛ)
          (graphCentered (m := m) (n := n)).toData () xV)
  have hVar :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := [[m], [m, n], [m, n], [m, n], [m]]ₛ)
        (graphVar (m := m) (n := n)).toData () xV := by
    refine ⟨hCenteredSq, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm (CtxVec.getTensorCLM (idxCenteredSq (m := m) (n := n)))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.mean_backward_eq_adjoint (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false .leftFold
            (Tensor.ReduceOrder.covers_leftFold _) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n)
          (ss := [[m], [m, n], [m, n], [m, n]]ₛ)
          (graphCenteredSq (m := m) (n := n)).toData () xV)
  have hVarEps :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := (varianceSavedShapes m n))
        (graphVarEps (m := m) (n := n) ε).toData () xV := by
    refine ⟨hVar, ?_⟩
    have hderiv : Tape.NodeData.FDerivCorrect (nodeVarEps (m := m) (n := n) ε).toNodeData () :=
      elemwiseFDeriv
        (Γ := contextShapes m n ++ [[m], [m, n], [m, n], [m, n], [m]]ₛ)
        (s := [m]) (idx := idxVar (m := m) (n := n))
        (f := fun z => z + ε) (f' := fun _ => 1) (hf := fun z => (hasDerivAt_id z).add_const ε)
    exact
      Tape.NodeData.FDerivCorrect.at hderiv
        (Tape.GraphData.evalVec (Γ := contextShapes m n)
          (ss := [[m], [m, n], [m, n], [m, n], [m]]ₛ)
          (graphVar (m := m) (n := n)).toData () xV)

  -- The `std` node (`stdSavedShapes`).
  have hStd :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := (stdSavedShapes m n))
        (graphStd (m := m) (n := n) ε).toData () xV := by
    refine ⟨hVarEps, ?_⟩
    have hStdAt :
        Tape.NodeData.FDerivCorrectAt (nodeStd (m := m) (n := n)).toNodeData ()
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (varianceSavedShapes m n))
            (graphVarEps (m := m) (n := n) ε).toData () xV) :=
      Tape.NodeData.FDerivCorrectAt.ofArm (Γ := contextShapes m n ++ varianceSavedShapes m n)
        (CtxVec.getTensorCLM (idxVarEps (m := m) (n := n)))
        (xV := Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (varianceSavedShapes m n))
          (graphVarEps (m := m) (n := n) ε).toData () xV)
        (cert := fun δ => Op.sqrt_backward_eq_adjoint _ δ
          ((CtxVec.forall_getTensorCLM_iff (P := (· ≠ 0))).2 fun i => (hVarEpsPos i).ne'))
    simpa [graphStd, nodeStd] using hStdAt

  -- The `inv_std` node.
  have hInvStd :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := ((stdSavedShapes m n).append
        [[m]]))
        (graphInvStd (m := m) (n := n) ε).toData () xV := by
    refine ⟨hStd, ?_⟩
    have hInvAt :
        Tape.NodeData.FDerivCorrectAt (nodeInvStd (m := m) (n := n)).toNodeData ()
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (stdSavedShapes m n))
            (graphStd (m := m) (n := n) ε).toData () xV) :=
      Tape.NodeData.FDerivCorrectAt.ofArm (Γ := contextShapes m n ++ stdSavedShapes m n)
        (CtxVec.getTensorCLM (idxStd (m := m) (n := n)))
        (xV := Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (stdSavedShapes m n))
          (graphStd (m := m) (n := n) ε).toData () xV)
        (cert := fun δ => Op.reciprocal_backward_eq_adjoint _ δ
          ((CtxVec.forall_getTensorCLM_iff (P := (· ≠ 0))).2 hStdNe0))
    simpa [graphInvStd, nodeInvStd] using hInvAt

  -- The `inv_std_b` node.
  have hInvStdBroadcast :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
          (ss := ((stdSavedShapes m n).append [[m], [m, n]]))
        (graphInvStdBroadcast (m := m) (n := n) ε).toData () xV := by
    refine ⟨hInvStd, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm (CtxVec.getTensorCLM (idxInvStd (m := m) (n := n)))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 1) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := ((stdSavedShapes m n).append [[m]]))
          (graphInvStd (m := m) (n := n) ε).toData () xV)

  -- The `normalized` node.
  have hNormalized :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n]]))
        (graphNormalized (m := m) (n := n) ε).toData () xV := by
    refine ⟨hInvStdBroadcast, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
          ((CtxVec.getTensorCLM (idxCenteredForNorm (m := m) (n := n))).prod
            (CtxVec.getTensorCLM (idxInvStdBroadcast (m := m) (n := n)))))
        (cert := fun p δ => Op.mul_prod_backward_eq_adjoint p.fst p.snd δ)).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := ((stdSavedShapes m n).append [[m],
          [m, n]]))
          (graphInvStdBroadcast (m := m) (n := n) ε).toData () xV)

  -- The `gamma_b` node.
  have hGammaBroadcast :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
        (graphGammaBroadcast (m := m) (n := n) ε).toData () xV := by
    refine ⟨hNormalized, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        (CtxVec.getTensorCLM
          (idxGamma (m := m) (n := n) (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n]])))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 0) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n)
          (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n]]))
          (graphNormalized (m := m) (n := n) ε).toData () xV)

  -- The `scaled` node.
  have hScaled :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]]))
        (graphScaled (m := m) (n := n) ε).toData () xV := by
    refine ⟨hGammaBroadcast, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
          ((CtxVec.getTensorCLM (idxNormForScale (m := m) (n := n))).prod
            (CtxVec.getTensorCLM (idxGammaBroadcast (m := m) (n := n)))))
        (cert := fun p δ => Op.mul_prod_backward_eq_adjoint p.fst p.snd δ)).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n)
          (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
          (graphGammaBroadcast (m := m) (n := n) ε).toData () xV)

  -- The `beta_b` node.
  have hBetaBroadcast :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n)
        (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n], [m, n]]))
        (graphBetaBroadcast (m := m) (n := n) ε).toData () xV := by
    refine ⟨hScaled, ?_⟩
    exact
      (Tape.NodeData.FDerivCorrect.ofArm
        (CtxVec.getTensorCLM
          (idxBeta (m := m) (n := n)
            (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]])))
        (cert := fun v δ => And.imp_left DifferentiableAt.hasFDerivAt
          (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 0) v δ))).at
        (Tape.GraphData.evalVec (Γ := contextShapes m n)
          (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]]))
          (graphScaled (m := m) (n := n) ε).toData () xV)

  -- The output node `y`.
  refine ⟨hBetaBroadcast, ?_⟩
  exact
    (Tape.NodeData.FDerivCorrect.ofArm
      ((WithLp.prodContinuousLinearEquiv 2 ℝ _ _).symm.toContinuousLinearMap.comp
        ((CtxVec.getTensorCLM (idxScaledForOutput (m := m) (n := n))).prod
          (CtxVec.getTensorCLM (idxBetaBroadcast (m := m) (n := n)))))
      (cert := fun p δ => Op.add_prod_backward_eq_adjoint p.fst p.snd δ)).at
      (Tape.GraphData.evalVec (Γ := contextShapes m n)
        (ss := ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n], [m, n]]))
        (graphBetaBroadcast (m := m) (n := n) ε).toData () xV)

/-- Pointwise proof that `graph` satisfies `Tape.GraphData.FDerivCorrectAt` whenever `0 < ε`. -/
def graphFDerivAt
    {m n : Nat} (ε : ℝ) (xV : CtxVec (contextShapes m n)) (hε : 0 < ε) :
    Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
      (graph (m := m) (n := n) ε).toData () xV :=
  graphFDerivAtOfDomain (m := m) (n := n) ε xV
    (varEps_pos_of_eps_pos hε xV) (std_ne_zero_of_eps_pos hε xV)

/--
Pointwise end-to-end result under the two domain conditions at `xV`: backprop of `graph`
equals `(fderiv eval)†`.

`hVarEpsPos` and `hStdNe0` are the conditions under which the square root and the reciprocal are
differentiable at the execution point.
-/
theorem backprop_eq_fderiv_of_domain
    {m n : Nat} (ε : ℝ)
    (xV : CtxVec (contextShapes m n))
    (seedV : CtxVec (contextShapes m n ++ LayerNorm.savedShapes m n))
    (hVarEpsPos :
      ∀ i : Fin (Shape.size [m]),
        0 < CtxVec.get (Γ := contextShapes m n ++ varianceSavedShapes m n) (s := [m])
          (idxVarEps (m := m) (n := n))
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (varianceSavedShapes m n))
            (graphVarEps (m := m) (n := n) ε).toData () xV) i)
    (hStdNe0 :
      ∀ i : Fin (Shape.size [m]),
        CtxVec.get (Γ := contextShapes m n ++ stdSavedShapes m n) (s := [m])
            (idxStd (m := m) (n := n))
          (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (stdSavedShapes m n))
            (graphStd (m := m) (n := n) ε).toData () xV) i ≠ 0) :
    Tape.GraphData.backpropVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
      (graph (m := m) (n := n) ε).toData () xV seedV
      =
    (fderiv ℝ
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
          (graph (m := m) (n := n) ε).toData ())
        xV).adjoint seedV := by
  classical
  have hg :
      Tape.GraphData.FDerivCorrectAt (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
        (graph (m := m) (n := n) ε).toData () xV :=
    graphFDerivAtOfDomain (m := m) (n := n) ε xV hVarEpsPos hStdNe0
  exact
    Tape.Graph.backpropVec_eq_fderiv (Γ := contextShapes m n) (ss := LayerNorm.savedShapes m n)
      (g := graph (m := m) (n := n) ε) () xV seedV hg

/-- Pointwise end-to-end result: backprop equals `(fderiv eval)†` for `graph` whenever
`0 < ε`. -/
theorem backprop_eq_fderiv
    {m n : Nat} (ε : ℝ)
    (xV : CtxVec (contextShapes m n))
    (seedV : CtxVec (contextShapes m n ++ LayerNorm.savedShapes m n)) (hε : 0 < ε) :
    Tape.GraphData.backpropVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
      (graph (m := m) (n := n) ε).toData () xV seedV
      =
    (fderiv ℝ
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
          (graph (m := m) (n := n) ε).toData ())
        xV).adjoint seedV :=
  Tape.Graph.backpropVec_eq_fderiv (Γ := contextShapes m n) (ss := LayerNorm.savedShapes m n)
    (g := graph (m := m) (n := n) ε) () xV seedV
    (graphFDerivAt (m := m) (n := n) ε xV hε)

/-- Project the final LayerNorm output from the full canonical graph context. -/
def outputCLM {m n : Nat} :
    CtxVec (contextShapes m n ++ savedShapes m n) →L[ℝ] Vec (Shape.size [m, n]) :=
  CtxVec.getCLM (Γ := contextShapes m n ++ savedShapes m n) (s := [m, n]) (idxY (m := m) (n := n))

-- ---------------------------------------------------------------------------
-- Bridge to `Tensor.layerNorm`
-- ---------------------------------------------------------------------------

/-! ## The graph computes `Tensor.layerNorm`

The packed context `[X, gamma, beta]` determines three spec tensors. For `0 < n`, evaluating the
LayerNorm graph on it and reading the output block gives
`Tensor.toVec (Tensor.layerNorm X gamma beta)`. For `0 < ε` the spec function is therefore
differentiable, with the graph's backprop as the adjoint of its derivative. -/

/-- The input matrix of a packed LayerNorm context, as a spec tensor. -/
def inputX {m n : Nat} (xV : CtxVec (contextShapes m n)) : Tensor ℝ [m, n] :=
  Tensor.ofVec (s := [m, n]) (valX xV)

/-- The scale vector of a packed LayerNorm context, as a spec tensor. -/
def inputGamma {m n : Nat} (xV : CtxVec (contextShapes m n)) : Tensor ℝ [n] :=
  Tensor.ofVec (s := [n])
    (CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxGamma (m := m) (n := n) (ss := [])) xV)

/-- The shift vector of a packed LayerNorm context, as a spec tensor. -/
def inputBeta {m n : Nat} (xV : CtxVec (contextShapes m n)) : Tensor ℝ [n] :=
  Tensor.ofVec (s := [n])
    (CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxBeta (m := m) (n := n) (ss := [])) xV)

/-- Layer normalization over the last axis as a map on the packed context vector
`[X, gamma, beta]`. -/
def forwardVec {m n : Nat} (ε : ℝ) (xV : CtxVec (contextShapes m n)) :
    Vec (Shape.size [m, n]) :=
  Tensor.toVec (Tensor.layerNorm (inputX xV) [⟨1, Nat.one_lt_two⟩] (inputGamma xV) (inputBeta xV) ε)

/-- Pack three spec tensors into a LayerNorm context vector. -/
def pack {m n : Nat} (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    CtxVec (contextShapes m n) :=
  TensorPack.toVec (Γ := contextShapes m n) (.cons X (.cons gamma (.cons beta .nil)))

section EntryLemmas

open TorchLean.Tape.LawfulNode.Matmul

variable {m n : Nat}

/-- Entries of the input block. -/
theorem valX_idxMN (xV : CtxVec (contextShapes m n)) (i : Fin m) (j : Fin n) :
    valX xV (idxMN (m := m) (n := n) i j) = Tensor.get2 (inputX xV) i j := by
  rw [inputX, ← Tape.LawfulNode.Matmul.toVec_idxMN, Tensor.toVec_ofVec]

/-- Entries of the scale block. -/
theorem valGamma_apply (xV : CtxVec (contextShapes m n)) (j : Fin n) :
    valGamma xV j = Tensor.getScalar (inputGamma xV) j := by
  simp only [valGamma, getVec, LinearIsometryEquiv.piLpCongrLeft_apply, Equiv.piCongrLeft'_apply,
    finCongr_symm_apply]
  rw [show CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxGamma (m := m) (n := n) (ss := []))
      xV = Tensor.toVec (inputGamma xV)
    from (Tensor.toVec_ofVec _).symm, Tensor.toVec_vector]
  rfl

/-- Entries of the shift block. -/
theorem valBeta_apply (xV : CtxVec (contextShapes m n)) (j : Fin n) :
    valBeta xV j = Tensor.getScalar (inputBeta xV) j := by
  simp only [valBeta, getVec, LinearIsometryEquiv.piLpCongrLeft_apply, Equiv.piCongrLeft'_apply,
    finCongr_symm_apply]
  rw [show CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxBeta (m := m) (n := n) (ss := []))
      xV = Tensor.toVec (inputBeta xV)
    from (Tensor.toVec_ofVec _).symm, Tensor.toVec_vector]
  rfl

/-- The mean block holds the spec row means. -/
theorem valMean_apply (xV : CtxVec (contextShapes m n)) (i : Fin m) :
    valMean xV (Fin.cast (Shape.size_vector m).symm i) = 𝔼 j, Tensor.get2 (inputX xV) i j := by
  exact (Tensor.toVec_vector (Tensor.mean (inputX xV) [⟨1, Nat.one_lt_two⟩] false) _).trans
    (Normalization.getScalar_mean _ _)

/-- The broadcast mean block. -/
theorem valMeanBroadcast_idxMN (xV : CtxVec (contextShapes m n)) (i : Fin m) (j : Fin n) :
    valMeanBroadcast xV (idxMN (m := m) (n := n) i j) = 𝔼 k, Tensor.get2 (inputX xV) i k := by
  rw [valMeanBroadcast, toVec_idxMN, Normalization.get2_rowBroadcast, Tensor.getScalar_eq_toVec,
    Tensor.toVec_ofVec, valMean_apply]

/-- The centered block. -/
theorem valCentered_idxMN (xV : CtxVec (contextShapes m n)) (i : Fin m) (j : Fin n) :
    valCentered xV (idxMN (m := m) (n := n) i j) =
      Tensor.get2 (inputX xV) i j - 𝔼 k, Tensor.get2 (inputX xV) i k := by
  simp only [valCentered, PiLp.sub_apply, valX_idxMN, valMeanBroadcast_idxMN]

/-- The variance block holds the spec row variances. -/
theorem valVar_apply (xV : CtxVec (contextShapes m n)) (i : Fin m) :
    valVar xV (Fin.cast (Shape.size_vector m).symm i) =
      TorchLean.var (Tensor.get2 (inputX xV) i) := by
  have h : valVar xV (Fin.cast (Shape.size_vector m).symm i) =
      𝔼 j, Tensor.get2 (Tensor.ofVec (s := [m, n]) (valCenteredSq xV)) i j :=
    (Tensor.toVec_vector (Tensor.mean (Tensor.ofVec (s := [m, n]) (valCenteredSq xV))
      [⟨1, Nat.one_lt_two⟩] false) _).trans (Normalization.getScalar_mean _ _)
  rw [h, TorchLean.var]
  refine Finset.expect_congr rfl fun j _ => ?_
  rw [← toVec_idxMN (Tensor.ofVec (s := [m, n]) (valCenteredSq xV)), Tensor.toVec_ofVec]
  simp only [valCenteredSq, PiLp.toLp_apply, valCentered_idxMN]

/-- The broadcast inverse standard deviation block. -/
theorem valInvStdBroadcast_idxMN (xV : CtxVec (contextShapes m n)) (ε : ℝ) (i : Fin m) (j : Fin n) :
    valInvStdBroadcast xV ε (idxMN (m := m) (n := n) i j) =
      (Real.sqrt (TorchLean.var (Tensor.get2 (inputX xV) i) + ε))⁻¹ := by
  rw [valInvStdBroadcast, toVec_idxMN, Normalization.get2_rowBroadcast, Tensor.getScalar_eq_toVec,
    Tensor.toVec_ofVec]
  simp only [valInvStd, valStd, valVarEps, PiLp.toLp_apply, valVar_apply]

/-- The broadcast scale block. -/
theorem valGammaBroadcast_idxMN (xV : CtxVec (contextShapes m n)) (i : Fin m) (j : Fin n) :
    valGammaBroadcast xV (idxMN (m := m) (n := n) i j) = Tensor.getScalar (inputGamma xV) j := by
  rw [valGammaBroadcast, toVec_idxMN]
  exact Normalization.get2_broadcast_col Normalization.canBroadcastTo_col _ i j

/-- The broadcast shift block. -/
theorem valBetaBroadcast_idxMN (xV : CtxVec (contextShapes m n)) (i : Fin m) (j : Fin n) :
    valBetaBroadcast xV (idxMN (m := m) (n := n) i j) = Tensor.getScalar (inputBeta xV) j := by
  rw [valBetaBroadcast, toVec_idxMN]
  exact Normalization.get2_broadcast_col Normalization.canBroadcastTo_col _ i j

/-- The output block, entrywise. -/
theorem valY_idxMN (xV : CtxVec (contextShapes m n)) (ε : ℝ) (i : Fin m) (j : Fin n) :
    valY xV ε (idxMN (m := m) (n := n) i j) =
      (Tensor.get2 (inputX xV) i j - 𝔼 k, Tensor.get2 (inputX xV) i k) *
          (Real.sqrt (TorchLean.var (Tensor.get2 (inputX xV) i) + ε))⁻¹ *
            Tensor.getScalar (inputGamma xV) j +
        Tensor.getScalar (inputBeta xV) j := by
  simp only [valY, PiLp.add_apply, valScaled, valNormalized, PiLp.toLp_apply,
    valGammaBroadcast_idxMN, valBetaBroadcast_idxMN, valCentered_idxMN, valInvStdBroadcast_idxMN]

end EntryLemmas

/-- For `0 < n`, the spec LayerNorm of the packed inputs is `valY`, the closed form of the graph
output. -/
theorem forwardVec_eq_valY {m n : Nat} (hn : 0 < n) (ε : ℝ)
    (xV : CtxVec (contextShapes m n)) :
    forwardVec ε xV = valY xV ε := by
  apply Normalization.vec_ext_idxMN
  intro i j
  rw [forwardVec, Tape.LawfulNode.Matmul.toVec_idxMN]
  erw [Normalization.get2_layerNorm hn]
  rw [valY_idxMN, div_eq_mul_inv]
  rfl

/-- Forward bridge: for `0 < n`, the output block of the LayerNorm graph is `Tensor.layerNorm` of
the packed inputs. -/
theorem outputCLM_evalVec_graph {m n : Nat} (hn : 0 < n) (ε : ℝ)
    (xV : CtxVec (contextShapes m n)) :
    outputCLM (m := m) (n := n)
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
          (graph (m := m) (n := n) ε).toData () xV) =
      forwardVec ε xV := by
  rw [forwardVec_eq_valY hn, outputCLM, CtxVec.getCLM_apply, get_idxY]

/-- For `0 < n` and `0 < ε`, `Tensor.layerNorm` is differentiable in `[X, gamma, beta]`:
`Tape.GraphData.hasFDerivAt_output` with the output block read by `outputCLM_evalVec_graph`. -/
theorem differentiableAt_forwardVec {m n : Nat} (hn : 0 < n) {ε : ℝ}
    (hε : 0 < ε) (xV : CtxVec (contextShapes m n)) :
    DifferentiableAt ℝ (forwardVec ε) xV :=
  (Tape.GraphData.hasFDerivAt_output _ () xV (graphFDerivAt ε xV hε) outputCLM
    fun yV => (outputCLM_evalVec_graph hn ε yV).symm).differentiableAt

/-- Reverse-mode bridge: for `0 < n` and `0 < ε`, backprop of the LayerNorm graph seeded with `δ`
on the output block is the adjoint of the derivative of `Tensor.layerNorm` in `[X, gamma, beta]`,
applied to `δ`: `Tape.Graph.backpropVec_single_eq_fderiv` with the output block read by
`outputCLM_evalVec_graph`. -/
theorem backprop_eq_fderiv_forwardVec {m n : Nat} (hn : 0 < n)
    {ε : ℝ} (hε : 0 < ε) (xV : CtxVec (contextShapes m n)) (δ : Vec (Shape.size [m, n])) :
    Tape.GraphData.backpropVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
        (graph (m := m) (n := n) ε).toData () xV
        (CtxVec.single (Γ := contextShapes m n ++ LayerNorm.savedShapes m n) (s := [m, n])
          (idxY (m := m) (n := n)) δ) =
      (fderiv ℝ (forwardVec ε) xV).adjoint δ :=
  Tape.Graph.backpropVec_single_eq_fderiv (graph ε) () xV (graphFDerivAt ε xV hε) idxY
    (fun yV => (outputCLM_evalVec_graph hn ε yV).symm.trans (CtxVec.getCLM_apply _ _)) δ

/-! ### Packed tensors -/

section Pack

variable {m n : Nat}

/-- The input block of a packed context. -/
theorem valX_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    valX (pack X gamma beta) = Tensor.toVec X := by
  apply PiLp.ext
  intro j
  simp only [valX, CtxVec.get, pack, idxX]
  rw [CtxVec.getBlock_toVec_zero]
  rfl

/-- The scale block of a packed context. -/
theorem get_idxGamma_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxGamma (m := m) (n := n) (ss := []))
      (pack X gamma beta) =
      Tensor.toVec gamma := by
  apply PiLp.ext
  intro j
  simp only [CtxVec.get, pack, idxGamma]
  rw [CtxVec.getBlock_toVec_succ, CtxVec.getBlock_toVec_zero]
  rfl

/-- The shift block of a packed context. -/
theorem get_idxBeta_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    CtxVec.get (Γ := contextShapes m n) (s := [n]) (idxBeta (m := m) (n := n) (ss := []))
      (pack X gamma beta) =
      Tensor.toVec beta := by
  apply PiLp.ext
  intro j
  simp only [CtxVec.get, pack, idxBeta]
  rw [CtxVec.getBlock_toVec_succ, CtxVec.getBlock_toVec_succ,
    CtxVec.getBlock_toVec_zero]
  rfl

/-- Packing and unpacking round-trip on the input matrix. -/
theorem inputX_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    inputX (pack X gamma beta) = X := by
  rw [inputX, valX_pack, Tensor.ofVec_toVec]

/-- Packing and unpacking round-trip on the scale vector. -/
theorem inputGamma_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    inputGamma (pack X gamma beta) = gamma := by
  rw [inputGamma, get_idxGamma_pack, Tensor.ofVec_toVec]

/-- Packing and unpacking round-trip on the shift vector. -/
theorem inputBeta_pack (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    inputBeta (pack X gamma beta) = beta := by
  rw [inputBeta, get_idxBeta_pack, Tensor.ofVec_toVec]

/-- Forward bridge in tensor form: for `0 < n`, evaluating the LayerNorm graph on packed spec
tensors and reading the output block gives `Tensor.layerNorm`. -/
theorem outputCLM_evalVec_graph_pack (hn : 0 < n) (ε : ℝ)
    (X : Tensor ℝ [m, n]) (gamma beta : Tensor ℝ [n]) :
    outputCLM (m := m) (n := n)
        (Tape.GraphData.evalVec (Γ := contextShapes m n) (ss := (LayerNorm.savedShapes m n))
          (graph (m := m) (n := n) ε).toData () (pack X gamma beta)) =
      Tensor.toVec (Tensor.layerNorm X [⟨1, Nat.one_lt_two⟩] gamma beta ε) := by
  rw [outputCLM_evalVec_graph hn ε, forwardVec, inputX_pack]
  erw [inputGamma_pack, inputBeta_pack]

end Pack

end LayerNorm

end

end TorchLean

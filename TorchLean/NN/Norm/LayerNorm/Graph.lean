/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.RealNode.Arm
public import TorchLean.NN.Tape.RealNode.Elementwise
public import TorchLean.NN.Op.Layout
public import TorchLean.NN.Op.Pointwise.Everywhere
public import TorchLean.NN.Op.Pointwise.Domain
public import TorchLean.NN.Op.Pointwise.Binary
public import TorchLean.NN.Op.Pointwise.ForwardMode
public import TorchLean.NN.Op.Reduce

/-!
# LayerNorm graph

The SSA graph used by the LayerNorm proofs: a `seqLen × embedDim` input is normalized across its
last axis, the row statistics are broadcast back over each token, and the affine parameters
`gamma`/`beta` are broadcast over the sequence axis. The graph is written as a `snoc` chain whose
prefixes are all named definitions, so the calculus proofs in
`TorchLean.NN.Norm.LayerNorm` and the evaluation lemmas in
`TorchLean.NN.Norm.LayerNorm.Eval` can refer to each prefix.

The epsilon shift is the shape-generic tape node `elemwise`. The row means (`Op.mean` over the last
axis), the broadcasts of the row statistics (`Op.broadcast` along the last axis) and of `gamma` and
`beta` (along the first axis), the subtraction, the products, the output sum, the square root and
the reciprocal are operator arms, made into nodes by `Tape.LawfulNode.ofArm` with their
certificates.
-/

@[expose] public section

namespace TorchLean

open scoped BigOperators

noncomputable section

namespace LayerNorm

open TorchLean.Tape.LawfulNode

/-- Input context shapes: `[X, gamma, beta]` for layer norm over the last axis. -/
abbrev contextShapes (m n : Nat) : List Shape := [[m, n], [n], [n]]

/-- LayerNorm intermediates through the epsilon-shifted variance. -/
abbrev varianceSavedShapes (m n : Nat) : SnocList Shape :=
  [ [m]    -- mean
  , [m, n] -- mean_b
  , [m, n] -- centered
  , [m, n] -- centered_sq
  , [m]    -- var
  , [m]    -- var_eps
  ]ₛ

/-- Prefix intermediates up to `std` (adds one more vector). -/
abbrev stdSavedShapes (m n : Nat) : SnocList Shape := (varianceSavedShapes m n).snoc [m] -- std

/-- Full list of intermediates of `graph`. -/
abbrev savedShapes (m n : Nat) : SnocList Shape :=
  (stdSavedShapes m n).append
    [ [m]    -- inv_std
    , [m, n] -- inv_std_b
    , [m, n] -- normalized
    , [m, n] -- gamma_b
    , [m, n] -- scaled
    , [m, n] -- beta_b
    , [m, n] -- y
    ]

/-- Index of the input matrix `X` in the base LayerNorm context `contextShapes m n ++ ss`. -/
def idxX {m n : Nat} {ss : List Shape} : Idx (contextShapes m n ++ ss) [m, n] :=
  ⟨⟨0, by simp [contextShapes]⟩, by simp [contextShapes]⟩

/-- Index of the scale vector `gamma` in the base LayerNorm context `contextShapes m n ++ ss`. -/
def idxGamma {m n : Nat} {ss : List Shape} : Idx (contextShapes m n ++ ss) [n] :=
  ⟨⟨1, by simp [contextShapes]⟩, by simp [contextShapes]⟩

/-- Index of the shift vector `beta` in the base LayerNorm context `contextShapes m n ++ ss`. -/
def idxBeta {m n : Nat} {ss : List Shape} : Idx (contextShapes m n ++ ss) [n] :=
  ⟨⟨2, by simp [contextShapes]⟩, by simp [contextShapes]⟩

-- ---------------------------------------------------------------------------
-- LayerNorm graph: a `snoc` chain of named prefixes, with no `let` to block unfolding
-- ---------------------------------------------------------------------------

-- Prefix nodes (mean/variance + epsilon)

/-- Mean over the last axis: `mean : ℝ^{m×n} → ℝ^{m}`, the `Op.mean` arm. -/
def nodeMean {m n : Nat} : Tape.LawfulNode (α := ℝ) Unit (contextShapes m n) [m] :=
  Tape.LawfulNode.ofArm (Op.mean (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false) rfl
    (idxX (m := m) (n := n) (ss := []), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.mean_backward_eq_adjoint (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false .leftFold
          (Tensor.ReduceOrder.covers_leftFold _) xs.1 δ))

/-- Graph prefix producing `[mean]`. -/
def graphMean {m n : Nat} : Tape.Graph (α := ℝ) Unit (contextShapes m n) [[m]]ₛ :=
  .snoc (.nil) (nodeMean (m := m) (n := n))

/-- Index of `mean` in the extended context `contextShapes ++ [mean]`. -/
def idxMean {m n : Nat} : Idx (contextShapes m n ++ [[m]]ₛ) [m] :=
  Idx.last (Γ := contextShapes m n) (ss := []) (τ := [m])

/-- Broadcast `mean` back to `m×n` along the last axis, the `Op.broadcast` arm. -/
def nodeMeanBroadcast {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ [[m]]ₛ) [m, n] :=
  Tape.LawfulNode.ofArm (Op.broadcast (s := [m]) _ (Shape.eraseIdx_broadcastDims [m, n] 1)) rfl
    (idxMean (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 1) xs.1 δ))

/-- Graph prefix producing `[mean, mean_b]`. -/
def graphMeanBroadcast {m n : Nat} :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) [[m], [m, n]]ₛ :=
  .snoc (graphMean (m := m) (n := n)) (nodeMeanBroadcast (m := m) (n := n))

/-- Index of `mean_b` in `contextShapes ++ [mean, mean_b]`. -/
def idxMeanBroadcast {m n : Nat} : Idx (contextShapes m n ++ [[m], [m, n]]ₛ) [m, n] :=
  Idx.last (Γ := contextShapes m n) (ss := [[m]]ₛ) (τ := [m, n])

/-- Center: `centered := X - mean_b`. -/
def nodeCentered {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ [[m], [m, n]]ₛ) [m, n] :=
  Tape.LawfulNode.ofArm (Op.sub (s := [m, n])) rfl (Γ := contextShapes m n ++ [[m], [m, n]]ₛ)
    (idxX (m := m) (n := n) (ss := [[m], [m, n]]ₛ), idxMeanBroadcast (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => Op.sub_prod_backward_eq_adjoint xs.1 xs.2.1 δ)

/-- Graph prefix producing `[mean, mean_b, centered]`. -/
def graphCentered {m n : Nat} :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) [[m], [m, n], [m, n]]ₛ :=
  .snoc (graphMeanBroadcast (m := m) (n := n)) (nodeCentered (m := m) (n := n))

/-- Index of `centered` in `contextShapes ++ [mean, mean_b, centered]`. -/
def idxCentered {m n : Nat} :
    Idx (contextShapes m n ++ [[m], [m, n], [m, n]]ₛ) [m, n] :=
  Idx.last (Γ := contextShapes m n) (ss := [[m], [m, n]]ₛ) (τ := [m, n])

/-- Square `centered`: `centered_sq := centered ⊙ centered`. -/
def nodeCenteredSq {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ [[m], [m, n], [m, n]]ₛ)
      [m, n] :=
  Tape.LawfulNode.ofArm (Op.mul (s := [m, n])) rfl (Γ := contextShapes m n ++ [[m], [m, n],
    [m, n]]ₛ)
    (idxCentered (m := m) (n := n), idxCentered (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => Op.mul_prod_backward_eq_adjoint xs.1 xs.2.1 δ)

/-- Graph prefix producing `[mean, mean_b, centered, centered_sq]`. -/
def graphCenteredSq {m n : Nat} :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) [[m], [m, n], [m, n], [m, n]]ₛ :=
  .snoc (graphCentered (m := m) (n := n)) (nodeCenteredSq (m := m) (n := n))

/-- Index of `centered_sq` in the extended context. -/
def idxCenteredSq {m n : Nat} :
    Idx (contextShapes m n ++ [[m], [m, n], [m, n], [m, n]]ₛ) [m, n] :=
  Idx.last (Γ := contextShapes m n) (ss := [[m], [m, n], [m, n]]ₛ) (τ := [m, n])

/-- Variance per row: `var := mean(centered_sq)` producing a length-`m` vector, the `Op.mean`
arm. -/
def nodeVar {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ [[m], [m, n], [m, n], [m, n]]ₛ)
      [m] :=
  Tape.LawfulNode.ofArm (Op.mean (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false) rfl
    (idxCenteredSq (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.mean_backward_eq_adjoint (s := [m, n]) [⟨1, Nat.one_lt_two⟩] false .leftFold
          (Tensor.ReduceOrder.covers_leftFold _) xs.1 δ))

/-- Graph prefix producing `[mean, mean_b, centered, centered_sq, var]`. -/
def graphVar {m n : Nat} :
    Tape.Graph (α := ℝ) Unit (contextShapes m n)
      [[m], [m, n], [m, n], [m, n], [m]]ₛ :=
  .snoc (graphCenteredSq (m := m) (n := n)) (nodeVar (m := m) (n := n))

/-- Index of `var` in the extended context. -/
def idxVar {m n : Nat} :
    Idx (contextShapes m n ++ [[m], [m, n], [m, n], [m, n], [m]]ₛ)
      [m] :=
  Idx.last (Γ := contextShapes m n) (ss := [[m], [m, n], [m, n], [m, n]]ₛ)
    (τ := [m])

/-- Add epsilon: `var_eps := var + ε`. -/
def nodeVarEps {m n : Nat} (ε : ℝ) :
    Tape.LawfulNode (α := ℝ) Unit
      (contextShapes m n ++ [[m], [m, n], [m, n], [m, n], [m]]ₛ)
      [m] :=
  elemwise (Γ := contextShapes m n ++ [[m], [m, n], [m, n], [m, n], [m]]ₛ)
    (s := [m]) (idxVar (m := m) (n := n)) (fun z => z + ε) (fun _ => 1)

/-- Graph prefix through the epsilon-shifted variance (`varianceSavedShapes`). -/
def graphVarEps {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) (varianceSavedShapes m n) :=
  .snoc (graphVar (m := m) (n := n)) (nodeVarEps (m := m) (n := n) ε)

/-- Index of `var_eps` in `contextShapes ++ varianceSavedShapes`. -/
def idxVarEps {m n : Nat} : Idx (contextShapes m n ++ varianceSavedShapes m n) [m] :=
  Idx.last (Γ := contextShapes m n)
    (ss := [[m], [m, n], [m, n], [m, n], [m]]ₛ)
    (τ := [m])

/--
Standard deviation: `std := sqrt var_eps`, the square root arm.

The development becomes pointwise at this node, because its certificate
`Op.sqrt_backward_eq_adjoint` needs every entry of `var_eps` to be nonzero at the evaluation point.
-/
def nodeStd {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ varianceSavedShapes m n) [m] :=
  Tape.LawfulNode.ofArm (Op.sqrt (s := [m]) .unclamped) rfl
    (Γ := contextShapes m n ++ varianceSavedShapes m n) (idxVarEps (m := m) (n := n), ())
    (fun xs dxs δ => (Op.sqrt_jvp_adjoint xs.1 dxs.1 δ).trans (add_zero _).symm)

/-- Graph prefix computing `stdSavedShapes` (adds `std`). -/
def graphStd {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) (stdSavedShapes m n) :=
  .snoc (graphVarEps (m := m) (n := n) ε) (nodeStd (m := m) (n := n))

-- Remaining nodes (normalize, scale, shift)

/-- Index of `std` in `contextShapes ++ stdSavedShapes`. -/
def idxStd {m n : Nat} : Idx (contextShapes m n ++ stdSavedShapes m n) [m] :=
  Idx.last (Γ := contextShapes m n) (ss := varianceSavedShapes m n) (τ := [m])

/-- Inverse standard deviation: `inv_std := 1/std`, the reciprocal arm. -/
def nodeInvStd {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ stdSavedShapes m n) [m] :=
  Tape.LawfulNode.ofArm (Op.reciprocal (s := [m])) rfl
      (Γ := contextShapes m n ++ stdSavedShapes m n)
    (idxStd (m := m) (n := n), ())
    (fun xs dxs δ => (Op.reciprocal_jvp_adjoint xs.1 dxs.1 δ).trans (add_zero _).symm)

/-- Graph prefix adding `invStd`. -/
def graphInvStd {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) (((stdSavedShapes m n).append [[m]])) :=
  .snoc (graphStd (m := m) (n := n) ε) (nodeInvStd (m := m) (n := n))

/-- Index of `invStd` in the extended context. -/
def idxInvStd {m n : Nat} : Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m]])) [m] :=
  Idx.last (Γ := contextShapes m n) (ss := stdSavedShapes m n) (τ := [m])

/-- Broadcast `invStd` back to `m×n` along the last axis, the `Op.broadcast` arm. -/
def nodeInvStdBroadcast {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ ((stdSavedShapes m n).append [[m]])) [m, n]
      :=
  Tape.LawfulNode.ofArm (Op.broadcast (s := [m]) _ (Shape.eraseIdx_broadcastDims [m, n] 1)) rfl
    (idxInvStd (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 1) xs.1 δ))

/-- Graph prefix adding `inv_std_b`. -/
def graphInvStdBroadcast {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) (((stdSavedShapes m n).append [[m], [m, n]])) :=
  .snoc (graphInvStd (m := m) (n := n) ε) (nodeInvStdBroadcast (m := m) (n := n))

/-- Index of `centered` in the stage-`graphInvStdBroadcast` context. -/
def idxCenteredForNorm {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n]])) [m, n] :=
  Idx.weaken (Γ := contextShapes m n ++ [[m], [m, n], [m, n]]ₛ)
    (idxCentered (m := m) (n := n))
    (rest := [[m, n], [m], [m], [m], [m], [m, n]]ₛ)

/-- Index of `inv_std_b` in the stage-`graphInvStdBroadcast` context. -/
def idxInvStdBroadcast {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n]])) [m, n] :=
  Idx.last (Γ := contextShapes m n) (ss := (stdSavedShapes m n).append [[m]]) (τ := [m, n])

/-- Node computing `normalized := centered ⊙ inv_std_b`. -/
def nodeNormalized {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n]]))
      [m, n] :=
  Tape.LawfulNode.ofArm (Op.mul (s := [m, n])) rfl
      (Γ := contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n]]))
    (idxCenteredForNorm (m := m) (n := n), idxInvStdBroadcast (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => Op.mul_prod_backward_eq_adjoint xs.1 xs.2.1 δ)

/-- Graph prefix producing `normalized := centered ⊙ inv_std_b`. -/
def graphNormalized {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n)
      (((stdSavedShapes m n).append [[m], [m, n], [m, n]])) :=
  .snoc (graphInvStdBroadcast (m := m) (n := n) ε) (nodeNormalized (m := m) (n := n))

/-- Broadcast `gamma` to `m×n` along the first axis, the `Op.broadcast` arm. -/
def nodeGammaBroadcast {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit
        (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n]]))
      [m, n] :=
  Tape.LawfulNode.ofArm (Op.broadcast (s := [n]) _ (Shape.eraseIdx_broadcastDims [m, n] 0)) rfl
    (idxGamma (m := m) (n := n) (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n]]), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 0) xs.1 δ))

/-- Graph prefix adding `gamma_b`. -/
def graphGammaBroadcast {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n)
      (((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]])) :=
  .snoc (graphNormalized (m := m) (n := n) ε) (nodeGammaBroadcast (m := m) (n := n))

/-- Index of `normalized` in the context at stage `graphGammaBroadcast`. -/
def idxNormForScale {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
      [m, n] :=
  Idx.weaken (Γ := contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n]]))
    (Idx.last (Γ := contextShapes m n) (ss := (stdSavedShapes m n).append [[m], [m, n]])
      (τ := [m, n]))
    (rest := [[m, n]]ₛ)

/-- Index of `gamma_b` at stage `graphGammaBroadcast`. -/
def idxGammaBroadcast {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
      [m, n] :=
  Idx.last (Γ := contextShapes m n) (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n]])
    (τ := [m, n])

/-- Scale: `scaled := normalized ⊙ gamma_b`. -/
def nodeScaled {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit
      (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
      [m, n] :=
  Tape.LawfulNode.ofArm (Op.mul (s := [m, n])) rfl
    (Γ := contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]))
    (idxNormForScale (m := m) (n := n), idxGammaBroadcast (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => Op.mul_prod_backward_eq_adjoint xs.1 xs.2.1 δ)

/-- Graph prefix adding `scaled`. -/
def graphScaled {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n)
      (((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]])) :=
  .snoc (graphGammaBroadcast (m := m) (n := n) ε) (nodeScaled (m := m) (n := n))

/-- Broadcast `beta` to `m×n` along the first axis, the `Op.broadcast` arm. -/
def nodeBetaBroadcast {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit
        (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]]))
      [m, n] :=
  Tape.LawfulNode.ofArm (Op.broadcast (s := [n]) _ (Shape.eraseIdx_broadcastDims [m, n] 0)) rfl
    (idxBeta (m := m) (n := n) (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n],
      [m, n]]),
      ())
    (Op.Rule.adjoint_of_cert (ins := [.value _]) Prod.fst fun xs δ =>
      And.imp_left DifferentiableAt.hasFDerivAt
        (Op.broadcast_backward_eq_adjoint _ (Shape.eraseIdx_broadcastDims [m, n] 0) xs.1 δ))

/-- Graph prefix adding `beta_b`. -/
def graphBetaBroadcast {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n)
      (((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n], [m, n]])) :=
  .snoc (graphScaled (m := m) (n := n) ε) (nodeBetaBroadcast (m := m) (n := n))

/-- Index of `scaled` at stage `graphBetaBroadcast`. -/
def idxScaledForOutput {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n],
      [m, n]]))
        [m, n] :=
  Idx.weaken (Γ := contextShapes m n ++
      ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]]))
    (Idx.last (Γ := contextShapes m n)
        (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n]]) (τ := [m, n]))
    (rest := [[m, n]]ₛ)

/-- Index of `beta_b` at stage `graphBetaBroadcast`. -/
def idxBetaBroadcast {m n : Nat} :
    Idx (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n],
      [m, n]]))
        [m, n] :=
  Idx.last (Γ := contextShapes m n)
    (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n]])
    (τ := [m, n])

/-- Output: `y := scaled + beta_b`. -/
def nodeY {m n : Nat} :
    Tape.LawfulNode (α := ℝ) Unit
      (contextShapes m n ++ ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n],
        [m, n]]))
          [m, n] :=
  Tape.LawfulNode.ofArm (Op.add (s := [m, n])) rfl
    (Γ := contextShapes m n ++
        ((stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n], [m, n]]))
    (idxScaledForOutput (m := m) (n := n), idxBetaBroadcast (m := m) (n := n), ())
    (Op.Rule.adjoint_of_cert (ins := [.value _, .value _]) (fun g => WithLp.toLp 2 (g.1, g.2.1))
      fun xs δ => Op.add_prod_backward_eq_adjoint xs.1 xs.2.1 δ)

/-- Full LayerNorm graph, the `snoc` chain that ends in the output node `nodeY`. -/
def graph {m n : Nat} (ε : ℝ) :
    Tape.Graph (α := ℝ) Unit (contextShapes m n) (savedShapes m n) :=
  .snoc (graphBetaBroadcast (m := m) (n := n) ε) (nodeY (m := m) (n := n))

/-- Index of the final LayerNorm output in `contextShapes ++ LayerNorm.savedShapes`. -/
def idxY {m n : Nat} : Idx (contextShapes m n ++ LayerNorm.savedShapes m n) [m, n] :=
  Idx.last (Γ := contextShapes m n)
    (ss := (stdSavedShapes m n).append [[m], [m, n], [m, n], [m, n], [m, n], [m, n]])
    (τ := [m, n])

end LayerNorm

end

end TorchLean

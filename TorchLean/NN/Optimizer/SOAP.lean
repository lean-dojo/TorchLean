/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Update
public import TorchLean.Tensor.Householder

/-!
# SOAP

SOAP (Vyas et al., 2024, https://arxiv.org/abs/2409.11321) runs Adam in the eigenbasis of
Shampoo's preconditioner. For an `m × n` parameter with gradient `G` it keeps Shampoo's statistics
$L\gets\beta L+(1-\beta)GG^\mathsf{T}$ and $R\gets\beta R+(1-\beta)G^\mathsf{T}G$ and orthogonal
estimates $Q_L$, $Q_R$ of their eigenvectors. A step rotates the gradient into that basis,
$G'=Q_L^\mathsf{T}GQ_R$, takes Adam's step $\Delta'$ there, with Adam's moments kept in the
basis, and moves the parameters by $Q_L\Delta'Q_R^\mathsf{T}$. Every `preconditionFrequency` steps
each basis is refreshed by one step of orthogonal iteration: its columns are put in the order of the
estimated eigenvalues $\operatorname{diag}(Q^\mathsf{T}AQ)$, largest first, and replaced by the
orthogonal factor of $AQ$ (`Tensor.householderQ`). The second moment follows the new order and the
first moment is carried into the new basis. A parameter that is not a matrix takes Adam's step.

As in the reference implementation, the first step only records the statistics and the first
bases, and weight decay is decoupled: $p\gets p-\mathtt{lr}\cdot\mathtt{wd}\cdot p$ after the
step, skipped at $\mathtt{wd}=0$ (`optim.Optimizer.decoupledDecay`). Four choices differ from it:

* the first bases are a refresh of the identity, the orthogonal factor of $A$ with columns ordered
  by $\operatorname{diag}A$, where the reference takes an eigendecomposition;
* Adam's step is the one `optim.Adam.update` takes, with $\varepsilon$ added to the root of the
  bias-corrected second moment and the learning rate applied after normalizing;
* only matrices are preconditioned, where the reference also preconditions each axis of a
  higher-rank tensor;
* both sides of every matrix are preconditioned, where the reference leaves a side longer than
  `max_precond_dim` unrotated; the CUDA kernel holds a statistic of fewer than $2^{32}$ entries,
  and a model with a larger one updates on the host (`TorchLean.optim.Optimizer.soap`).

Over the reals the bases stay orthogonal, and after the first step, without weight decay, SOAP's
step seen in its basis is Adam's (`TorchLean.NN.Optimizer.SOAP.Rotation`).
-/

@[expose] public section

namespace TorchLean
namespace optim.SOAP

open TorchLean TorchLean.Tensor

/-- The rows of a matrix shape, the side of SOAP's left statistic; other shapes have none. -/
def rows : Shape → ℕ
  | .dim m (.dim _ .scalar) => m
  | _ => 0

/-- The columns of a matrix shape, the side of SOAP's right statistic. -/
def columns : Shape → ℕ
  | .dim _ (.dim n .scalar) => n
  | _ => 0

section Basis

open TorchLean.Tensor (matmul permute)

variable {α : Type} [TorchLean.Storage α] [Context α]

/-- $Q_L^\mathsf{T}XQ_R$ for a matrix, and `X` for any other shape: `X` in SOAP's basis. -/
def rotate : {s : Shape} → Tensor α [rows s, rows s] → Tensor α [columns s, columns s] →
    Tensor α s → Tensor α s
  | .dim m (.dim n .scalar), left, right, X =>
    let QL : Tensor α [m, m] := left
    let QR : Tensor α [n, n] := right
    matmul (matmul (permute QL (Shape.adjacentSwap [m, m] 0) [m, m]) X) QR
  | .scalar, _, _, X => X
  | .dim _ .scalar, _, _, X => X
  | .dim _ (.dim _ (.dim _ _)), _, _, X => X

/-- $Q_LXQ_R^\mathsf{T}$: `X` brought back from SOAP's basis. -/
def rotateBack : {s : Shape} → Tensor α [rows s, rows s] → Tensor α [columns s, columns s] →
    Tensor α s → Tensor α s
  | .dim m (.dim n .scalar), left, right, X =>
    let QL : Tensor α [m, m] := left
    let QR : Tensor α [n, n] := right
    matmul (matmul QL X) (permute QR (Shape.adjacentSwap [n, n] 0) [n, n])
  | .scalar, _, _, X => X
  | .dim _ .scalar, _, _, X => X
  | .dim _ (.dim _ (.dim _ _)), _, _, X => X

/-- A matrix with its rows and columns reordered, $X'_{ij}=X_{\sigma(i)\tau(j)}$; any other shape
is unchanged. -/
def reorder : {s : Shape} → (Fin (rows s) → Fin (rows s)) → (Fin (columns s) → Fin (columns s)) →
    Tensor α s → Tensor α s
  | .dim m (.dim n .scalar), σ, τ, X =>
    let X' : Tensor α [m, n] := X
    Tensor.ofCoordFn fun (i, j, _) => get2 X' (σ i) (τ j)
  | .scalar, _, _, X => X
  | .dim _ .scalar, _, _, X => X
  | .dim _ (.dim _ (.dim _ _)), _, _, X => X

/-- Shampoo's statistics after a gradient `G` of a matrix parameter:
$\beta L+(1-\beta)GG^\mathsf{T}$ and $\beta R+(1-\beta)G^\mathsf{T}G$. -/
def accumulate : {s : Shape} → α → Tensor α [rows s, rows s] × Tensor α [columns s, columns s] →
    Tensor α s → Tensor α [rows s, rows s] × Tensor α [columns s, columns s]
  | .dim m (.dim n .scalar), β, statistics, G =>
    let L : Tensor α [m, m] := statistics.1
    let R : Tensor α [n, n] := statistics.2
    let G' : Tensor α [m, n] := G
    let Gt : Tensor α [n, m] := permute G' (Shape.adjacentSwap [m, n] 0) [n, m]
    (Tensor.scale L β + Tensor.scale (matmul G' Gt) (1 - β),
      Tensor.scale R β + Tensor.scale (matmul Gt G') (1 - β))
  | .scalar, _, statistics, _ => statistics
  | .dim _ .scalar, _, statistics, _ => statistics
  | .dim _ (.dim _ (.dim _ _)), _, statistics, _ => statistics

/-- One refresh of an eigenbasis estimate `Q` of a symmetric statistic `A`: the columns of `Q`
in the order of the estimated eigenvalues $\operatorname{diag}(Q^\mathsf{T}AQ)$, largest first,
then the orthogonal factor of $AQ$. Returns the new basis and the order. -/
def refreshBasis {k : ℕ} (A Q : Tensor α [k, k]) : Tensor α [k, k] × (Fin k → Fin k) :=
  let AQ := matmul A Q
  -- Computed once: the sort compares stored estimates.
  let estimates : Tensor α [k] := Tensor.ofFn fun j =>
    (List.finRange k).foldl (fun acc i => acc + get2 Q i j * get2 AQ i j) 0
  let estimate (j : Fin k) : α := estimates.getScalar j
  let order := (List.finRange k).mergeSort fun i j => !Context.isGreater (estimate j) (estimate i)
  let σ : Fin k → Fin k := fun j => order.getD j.val j
  (householderQ (Tensor.ofCoordFn fun (i, j, _) => get2 AQ i (σ j)), σ)

end Basis

/-- Per-parameter SOAP state. The moments are kept in the basis `leftBasis`, `rightBasis`. -/
structure State (α : Type) [TorchLean.Storage α] [One α] [Mul α] (s : Shape) where
  /-- Learning rate. -/
  lr : α
  /-- First moment decay $\beta_1$. -/
  beta1 : α
  /-- Second moment decay $\beta_2$. -/
  beta2 : α
  /-- Numerical stability constant $\varepsilon$. -/
  eps : α
  /-- Decoupled weight decay. -/
  weightDecay : α
  /-- Decay of Shampoo's statistics. -/
  shampooBeta : α
  /-- Steps between basis refreshes. -/
  preconditionFrequency : ℕ
  /-- First moment EMA, in the basis. -/
  firstMoment : Tensor α s
  /-- Second moment EMA, in the basis. -/
  secondMoment : Tensor α s
  /-- Shampoo's left statistic $L$. -/
  leftStatistic : Tensor α [rows s, rows s]
  /-- Shampoo's right statistic $R$. -/
  rightStatistic : Tensor α [columns s, columns s]
  /-- The eigenbasis estimate $Q_L$ of `leftStatistic`. -/
  leftBasis : Tensor α [rows s, rows s]
  /-- The eigenbasis estimate $Q_R$ of `rightStatistic`. -/
  rightBasis : Tensor α [columns s, columns s]
  /-- Whether the first gradient has set the statistics and the bases. -/
  started : Bool
  /-- Adam steps taken, for bias correction and the refresh schedule. -/
  stepCount : ℕ
  /-- Cached bias-correction powers for these coefficients and this counter. -/
  powers : optim.Adam.Powers beta1 beta2 stepCount :=
      optim.Adam.Powers.compute beta1 beta2 stepCount

variable {α : Type} [TorchLean.Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-- SOAP state before the first gradient: zero moments and statistics, identity bases. -/
def init {s : Shape} (lr beta1 beta2 eps weightDecay shampooBeta : α)
    (preconditionFrequency : ℕ) (_ : Tensor α s) : State α s :=
  { lr, beta1, beta2, eps, weightDecay, shampooBeta, preconditionFrequency
    firstMoment := Tensor.full s 0
    secondMoment := Tensor.full s 0
    leftStatistic := Tensor.full _ 0
    rightStatistic := Tensor.full _ 0
    leftBasis := Tensor.eye _
    rightBasis := Tensor.eye _
    started := false
    stepCount := 0 }

/-- Refresh both bases from the current statistics, carrying the first moment into the new basis
and reordering the second. -/
def refresh {s : Shape} (state : State α s) : State α s :=
  let left := refreshBasis state.leftStatistic state.leftBasis
  let right := refreshBasis state.rightStatistic state.rightBasis
  { state with
    leftBasis := left.1
    rightBasis := right.1
    firstMoment := rotate left.1 right.1
      (rotateBack state.leftBasis state.rightBasis state.firstMoment)
    secondMoment := reorder left.2 right.2 state.secondMoment }

/-- Adam's step in SOAP's basis for the rotated gradient `rotated`: the next state without the
statistics, and the step $\Delta'$. -/
def adamStep {s : Shape} (state : State α s) (rotated : Tensor α s) :
    State α s × Tensor α s :=
  let nextPowers := state.powers.advance
  let firstMoment :=
    Tensor.scale state.firstMoment state.beta1 + Tensor.scale rotated (1 - state.beta1)
  let secondMoment :=
    Tensor.scale state.secondMoment state.beta2 +
      optim.Optimizer.weightedSquare rotated (1 - state.beta2)
  let correctedFirstMoment := optim.Optimizer.correctMoment firstMoment (1 - nextPowers.first)
  let correctedRoot := optim.Optimizer.correctedRMS secondMoment (1 - nextPowers.second)
  ({ state with
      firstMoment, secondMoment
      stepCount := state.stepCount + 1
      powers := nextPowers },
    optim.Optimizer.normalizedUpdate state.lr state.eps correctedFirstMoment correctedRoot)

/--
One SOAP step. The first step records Shampoo's statistics and the first bases and leaves the
parameters alone; every later step rotates the gradient into the basis, takes Adam's step there,
rotates it back, applies decoupled weight decay, and refreshes the bases every
`preconditionFrequency` steps.
-/
def update {s : Shape} (state : State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (State α s) :=
  let statistics := accumulate state.shampooBeta
      (state.leftStatistic, state.rightStatistic) gradients
  if state.started then
    let (next, direction) :=
      adamStep state (rotate state.leftBasis state.rightBasis gradients)
    let stepped := parameters - rotateBack state.leftBasis state.rightBasis direction
    let next := { next with leftStatistic := statistics.1, rightStatistic := statistics.2 }
    { state := if next.stepCount % state.preconditionFrequency == 0 then refresh next else next
      parameters := optim.Optimizer.decoupledDecay state.lr state.weightDecay stepped }
  else
    { state := refresh { state with
        leftStatistic := statistics.1, rightStatistic := statistics.2, started := true }
      parameters }

end optim.SOAP
end TorchLean

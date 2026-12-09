/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.LinearAlgebra.Matrix.InvariantBasisNumber
public import TorchLean.NN.Optimizer.TensorOptimizer
public import TorchLean.Tensor.Factorization.Householder

/-!
# SOAP is Adam in a rotated basis

Facts about the executable SOAP update (`TorchLean.optim.SOAP.update`) over `ℝ`.

* `refreshBasis_orthogonal`, `update_orthogonal`, `runSteps_orthogonal`: every basis SOAP holds
  is orthogonal, from the identity it starts with through every refresh of every run, whatever the
  rank of Shampoo's statistics (`Tensor.householderQ_orthogonal`).
* `rotate_rotateBack`, `rotateBack_rotate`: so moving into the basis and back is the identity.
* `rotate_update_parameters`: after the first step, which only records statistics, and with weight
  decay zero, SOAP's step seen in the basis it stepped in is Adam's: rotating the new parameters
  into that basis gives exactly `optim.Adam.update` run on the rotated parameters and gradient,
  with SOAP's moments. A refresh at the end of the step changes the basis for the next one.
  Adam's update is entrywise, so the basis is what SOAP adds to it.
* `update_parameters_eq_adam`: with identity bases, and so for every parameter that is not a
  matrix, SOAP's step after the first one is Adam's, with weight decay zero.
-/

@[expose] public section

-- Before `namespace TorchLean`, where `Matrix` would name `TorchLean.Matrix`.
open scoped Matrix

namespace TorchLean
namespace optim.SOAP

open TorchLean TorchLean.Tensor
open TorchLean.Tensor (matrixEquiv)

/-- Both bases of a state are orthogonal. -/
def Orthogonal {s : Shape} (state : State ℝ s) : Prop :=
  (matrixEquiv ℝ (rows s) (rows s) state.leftBasis)ᵀ *
      matrixEquiv ℝ (rows s) (rows s) state.leftBasis = 1 ∧
    (matrixEquiv ℝ (columns s) (columns s) state.rightBasis)ᵀ *
      matrixEquiv ℝ (columns s) (columns s) state.rightBasis = 1

/-- A refreshed basis is orthogonal. -/
theorem refreshBasis_orthogonal {k : ℕ} (A Q : Tensor ℝ [k, k]) :
    (matrixEquiv ℝ k k (refreshBasis A Q).1)ᵀ * matrixEquiv ℝ k k (refreshBasis A Q).1 = 1 :=
  householderQ_orthogonal _

/-- A refresh leaves a state with orthogonal bases. -/
theorem refresh_orthogonal {s : Shape} (state : State ℝ s) : Orthogonal (refresh state) :=
  ⟨refreshBasis_orthogonal _ _, refreshBasis_orthogonal _ _⟩

/-- The initial state's bases are the identity. -/
theorem init_orthogonal {s : Shape} (lr beta1 beta2 eps weightDecay shampooBeta : ℝ)
    (preconditionFrequency : ℕ) (parameters : Tensor ℝ s) :
    Orthogonal (init lr beta1 beta2 eps weightDecay shampooBeta preconditionFrequency
      parameters) := by
  simp [Orthogonal, init, matrixEquiv_eye]

/-- **SOAP's bases stay orthogonal**: an update of a state with orthogonal bases has orthogonal
bases. -/
theorem update_orthogonal {s : Shape} {state : State ℝ s} (h : Orthogonal state)
    (parameters gradients : Tensor ℝ s) :
    Orthogonal (update state parameters gradients).state := by
  unfold update
  split
  · dsimp only
    split
    · exact refresh_orthogonal _
    · exact h
  · exact refresh_orthogonal _

/-- Along every run of SOAP from a state with orthogonal bases, every state has orthogonal bases;
`init_orthogonal` starts such a run. -/
theorem runSteps_orthogonal (options : optim.SOAP.Options ℝ) {s : Shape}
    (current : optim.Step ℝ s (State ℝ s)) (h : Orthogonal current.state)
    (gradients : Array (Tensor ℝ s)) :
    Orthogonal ((optim.TensorOptimizer.soap options).runSteps current gradients).state := by
  exact optim.TensorOptimizer.runSteps_induction (optim.TensorOptimizer.soap options)
    (fun current => Orthogonal (s := s) current.state)
    (fun c g hc => update_orthogonal (state := c.state) hc c.parameters g) current h
    gradients

/-! ## Into the basis and back -/

/-- Moving a matrix into an orthogonal basis undoes moving it out:
$Q_L^\mathsf{T}(Q_LXQ_R^\mathsf{T})Q_R=X$. -/
theorem rotate_rotateBack_matrix {m n : ℕ} {left : Tensor ℝ [m, m]} {right : Tensor ℝ [n, n]}
    (hl : (matrixEquiv ℝ m m left)ᵀ * matrixEquiv ℝ m m left = 1)
    (hr : (matrixEquiv ℝ n n right)ᵀ * matrixEquiv ℝ n n right = 1)
    (X : Tensor ℝ [m, n]) :
    Tensor.matmul (Tensor.matmul (Tensor.permute left (Shape.adjacentSwap [m, m] 0) [m, m])
      (Tensor.matmul (Tensor.matmul left X)
        (Tensor.permute right (Shape.adjacentSwap [n, n] 0) [n, n]))) right = X := by
  apply (matrixEquiv ℝ m n).injective
  simp only [matrixEquiv_matmul, matrixEquiv_permute_adjacentSwap, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (matrixEquiv ℝ m m left)ᵀ, hl, Matrix.one_mul, hr, Matrix.mul_one]

/-- Moving a matrix out of an orthogonal basis undoes moving it in. -/
theorem rotateBack_rotate_matrix {m n : ℕ} {left : Tensor ℝ [m, m]} {right : Tensor ℝ [n, n]}
    (hl : (matrixEquiv ℝ m m left)ᵀ * matrixEquiv ℝ m m left = 1)
    (hr : (matrixEquiv ℝ n n right)ᵀ * matrixEquiv ℝ n n right = 1)
    (X : Tensor ℝ [m, n]) :
    Tensor.matmul (Tensor.matmul left
      (Tensor.matmul (Tensor.matmul (Tensor.permute left (Shape.adjacentSwap [m, m] 0) [m, m]) X)
        right)) (Tensor.permute right (Shape.adjacentSwap [n, n] 0) [n, n]) = X := by
  apply (matrixEquiv ℝ m n).injective
  simp only [matrixEquiv_matmul, matrixEquiv_permute_adjacentSwap, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (matrixEquiv ℝ m m left), mul_eq_one_comm.mp hl, Matrix.one_mul,
    mul_eq_one_comm.mp hr, Matrix.mul_one]

/-- Moving into an orthogonal basis undoes moving out of it. -/
theorem rotate_rotateBack : {s : Shape} → (left : Tensor ℝ [rows s, rows s]) →
    (right : Tensor ℝ [columns s, columns s]) →
    (matrixEquiv ℝ (rows s) (rows s) left)ᵀ * matrixEquiv ℝ (rows s) (rows s) left = 1 →
    (matrixEquiv ℝ (columns s) (columns s) right)ᵀ *
    matrixEquiv ℝ (columns s) (columns s) right = 1 →
    (X : Tensor ℝ s) →
    rotate left right (rotateBack left right X) = X
  | .dim _ (.dim _ .scalar), _, _, hl, hr, X => rotate_rotateBack_matrix hl hr X
  | .scalar, _, _, _, _, _ => rfl
  | .dim _ .scalar, _, _, _, _, _ => rfl
  | .dim _ (.dim _ (.dim _ _)), _, _, _, _, _ => rfl

/-- Moving out of an orthogonal basis undoes moving into it. -/
theorem rotateBack_rotate : {s : Shape} → (left : Tensor ℝ [rows s, rows s]) →
    (right : Tensor ℝ [columns s, columns s]) →
    (matrixEquiv ℝ (rows s) (rows s) left)ᵀ * matrixEquiv ℝ (rows s) (rows s) left = 1 →
    (matrixEquiv ℝ (columns s) (columns s) right)ᵀ *
    matrixEquiv ℝ (columns s) (columns s) right = 1 →
    (X : Tensor ℝ s) →
    rotateBack left right (rotate left right X) = X
  | .dim _ (.dim _ .scalar), _, _, hl, hr, X => rotateBack_rotate_matrix hl hr X
  | .scalar, _, _, _, _, _ => rfl
  | .dim _ .scalar, _, _, _, _, _ => rfl
  | .dim _ (.dim _ (.dim _ _)), _, _, _, _, _ => rfl

/-- Moving a matrix into a basis is linear. -/
theorem rotate_sub_matrix {m n : ℕ} (left : Tensor ℝ [m, m]) (right : Tensor ℝ [n, n])
    (X Y : Tensor ℝ [m, n]) :
    Tensor.matmul (Tensor.matmul (Tensor.permute left (Shape.adjacentSwap [m, m] 0) [m, m])
      (X - Y)) right =
      Tensor.matmul (Tensor.matmul (Tensor.permute left (Shape.adjacentSwap [m, m] 0) [m, m]) X)
          right -
        Tensor.matmul (Tensor.matmul (Tensor.permute left (Shape.adjacentSwap [m, m] 0) [m, m]) Y)
          right := by
  apply (matrixEquiv ℝ m n).injective
  simp only [matrixEquiv_matmul, matrixEquiv_sub, Matrix.mul_sub, Matrix.sub_mul]

/-- Moving into a basis is linear. -/
theorem rotate_sub : {s : Shape} → (left : Tensor ℝ [rows s, rows s]) →
    (right : Tensor ℝ [columns s, columns s]) → (X Y : Tensor ℝ s) →
    rotate left right (X - Y) = rotate left right X - rotate left right Y
  | .dim _ (.dim _ .scalar), left, right, X, Y => rotate_sub_matrix left right X Y
  | .scalar, _, _, _, _ => rfl
  | .dim _ .scalar, _, _, _, _ => rfl
  | .dim _ (.dim _ (.dim _ _)), _, _, _, _ => rfl

/-! ## Adam in the basis -/

/-- The Adam state SOAP runs in its basis: its coefficients and its moments. -/
noncomputable def adamState {s : Shape} (state : State ℝ s) : optim.Adam.State ℝ s :=
  { lr := state.lr, beta1 := state.beta1, beta2 := state.beta2
    eps := state.eps, firstMoment := state.firstMoment
    secondMoment := state.secondMoment, stepCount := state.stepCount, powers := state.powers }

/-- SOAP's step direction in its basis is the step `optim.Adam.update` takes. -/
theorem adam_update_parameters {s : Shape} (state : State ℝ s) (parameters rotated : Tensor ℝ s) :
    (optim.Adam.update (adamState state) parameters rotated).parameters =
      parameters - (adamStep state rotated).2 :=
  rfl

/-- **SOAP is Adam in its basis.** After the first step and without weight decay, rotating SOAP's
new parameters into the basis it stepped in gives Adam's update of the rotated parameters with the
rotated gradient. -/
theorem rotate_update_parameters {s : Shape} {state : State ℝ s} (h : Orthogonal state)
    (hstarted : state.started = true) (hdecay : state.weightDecay = 0)
    (parameters gradients : Tensor ℝ s) :
    rotate state.leftBasis state.rightBasis (update state parameters gradients).parameters =
      (optim.Adam.update (adamState state) (rotate state.leftBasis state.rightBasis parameters)
        (rotate state.leftBasis state.rightBasis gradients)).parameters := by
  have hzero : ∀ X : Tensor ℝ s, optim.Optimizer.decoupledDecay state.lr 0 X = X :=
    optim.Optimizer.decoupledDecay_of_isZero (beq_self_eq_true 0)
  simp only [update, hstarted, ↓reduceIte, hdecay, hzero]
  rw [adam_update_parameters, rotate_sub, rotate_rotateBack _ _ h.1 h.2]

/-- With identity bases, and so for every parameter that is not a matrix, SOAP's step after the
first one is Adam's, without weight decay. -/
theorem update_parameters_eq_adam {s : Shape} {state : State ℝ s}
    (hidentity : rotate (s := s) state.leftBasis state.rightBasis = id)
    (h : Orthogonal state) (hstarted : state.started = true) (hdecay : state.weightDecay = 0)
    (parameters gradients : Tensor ℝ s) :
    (update state parameters gradients).parameters =
      (optim.Adam.update (adamState state) parameters gradients).parameters := by
  have := rotate_update_parameters h hstarted hdecay parameters gradients
  simpa only [hidentity, id] using this

/-- Every shape other than a matrix is rotated by the identity. -/
theorem rotate_eq_id_of_not_matrix {s : Shape} (hs : ∀ m n, s ≠ .dim m (.dim n .scalar))
    (left : Tensor ℝ [rows s, rows s]) (right : Tensor ℝ [columns s, columns s]) :
    rotate left right = id := by
  funext X
  match s, hs with
  | .scalar, _ => rfl
  | .dim _ .scalar, _ => rfl
  | .dim _ (.dim _ (.dim _ _)), _ => rfl
  | .dim m (.dim n .scalar), hs => exact absurd rfl (hs m n)

end optim.SOAP
end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Muon
public import TorchLean.Tensor.Tactic.Verify

/-!
# Muon Step Certificates

A backend's orthogonalization contract on the fresh momentum buffer, or on its Nesterov look-ahead
(`optim.Muon.lookahead`), gives a certificate for one executable Muon update, covering the direction
it uses, the optimizer state it stores and the parameters it returns. The checked-backend theorems
are the public proof interface, and the QR and Newton-Schulz modules instantiate them for their own
backends.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

namespace optim.Muon

open TorchLean.optim.Optimizer (updateMomentumBuffer)

variable {α : Type} [Storage α] [Context α]

/--
Evidence that `direction` is the orthogonalizer's output on `buffer` and has column Gram matrix $I$.
-/
structure ExactCertifiedDirection {m n : Nat}
    (orthogonalizer : Orthogonalizer α (.dim m (.dim n .scalar)))
    (buffer direction : Tensor α [m, n]) : Prop where
  /-- The certified direction is the backend output. -/
  direction_eq : direction = orthogonalizer.apply buffer
  /-- The certified direction has exact column Gram $I$. -/
  hasExactColumnGram : HasExactColumnGram direction

/--
Evidence that `direction` is the orthogonalizer's output on `buffer` and that every entry of its
column-Gram residual is at most $\varepsilon$ in absolute value.
-/
structure ApproxCertifiedDirection {m n : Nat} (eps : α)
    (orthogonalizer : Orthogonalizer α (.dim m (.dim n .scalar)))
    (buffer direction : Tensor α [m, n]) : Prop where
  /-- The certified direction is the backend output. -/
  direction_eq : direction = orthogonalizer.apply buffer
  /-- The certified direction satisfies the requested residual bound. -/
  hasApproxColumnGram : HasApproxColumnGram eps direction

/--
Certificate for one exact Muon update: `direction` is the certified orthogonalization of the fresh
momentum buffer, or of its Nesterov look-ahead (`lookahead`), the returned state stores the buffer,
and the parameters move along `direction`.
-/
structure ExactCertifiedStep {m n : Nat}
    (state : State α (.dim m (.dim n .scalar)))
    (parameters gradients direction : Tensor α [m, n]) : Prop where
  /-- Certificate for the direction computed from the fresh momentum buffer. -/
  direction_cert :
    ExactCertifiedDirection state.orthogonalizer
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients) direction
  /-- Muon changes only the momentum buffer in its optimizer state. -/
  state_eq :
    (update state parameters gradients).state =
      { state with
          momentumBuffer := updateMomentumBuffer state.momentumBuffer state.momentum gradients }
  /-- The update subtracts `direction`, scaled by the learning rate, from the parameters. -/
  parameters_eq :
    (update state parameters gradients).parameters =
      parameters - Tensor.scale direction state.lr

/-- The residual-bounded counterpart of `ExactCertifiedStep`. -/
structure ApproxCertifiedStep {m n : Nat} (eps : α)
    (state : State α (.dim m (.dim n .scalar)))
    (parameters gradients direction : Tensor α [m, n]) : Prop where
  /-- Certificate for the direction computed from the fresh momentum buffer. -/
  direction_cert :
    ApproxCertifiedDirection eps state.orthogonalizer
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients) direction
  /-- Muon changes only the momentum buffer in its optimizer state. -/
  state_eq :
    (update state parameters gradients).state =
      { state with
          momentumBuffer := updateMomentumBuffer state.momentumBuffer state.momentum gradients }
  /-- The update subtracts `direction`, scaled by the learning rate, from the parameters. -/
  parameters_eq :
    (update state parameters gradients).parameters =
      parameters - Tensor.scale direction state.lr

/--
If the state's orthogonalizer exactly orthogonalizes the matrix the update orthogonalizes (the fresh
momentum buffer, or its Nesterov look-ahead: `lookahead`), the Muon update has an exact certified
step.
-/
theorem exactCertifiedStep_of_buffer {m n : Nat}
    (state : State α (.dim m (.dim n .scalar)))
    (parameters gradients : Tensor α [m, n])
    (horth : ExactOrthogonalizesBuffer state.orthogonalizer
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients)) :
    ∃ direction : Tensor α [m, n], ExactCertifiedStep state parameters gradients direction :=
  ⟨state.orthogonalizer.apply
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients), ⟨rfl, horth⟩, rfl, rfl⟩

/--
If the state's orthogonalizer meets the residual bound on the matrix the update orthogonalizes
(`lookahead`), the Muon update has an approximate certified step.
-/
theorem approxCertifiedStep_of_buffer {m n : Nat} {eps : α}
    (state : State α (.dim m (.dim n .scalar)))
    (parameters gradients : Tensor α [m, n])
    (horth : ApproxOrthogonalizesBuffer eps state.orthogonalizer
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients)) :
    ∃ direction : Tensor α [m, n],
      ApproxCertifiedStep eps state parameters gradients direction :=
  ⟨state.orthogonalizer.apply
      (lookahead state (updateMomentumBuffer state.momentumBuffer state.momentum gradients)
        gradients), ⟨rfl, horth⟩, rfl, rfl⟩

/--
If a checked exact backend's success predicate holds on the fresh momentum buffer, the Muon update
that uses this backend has an exact certified step. The state is built without Nesterov momentum
(`nesterov := false`), so the buffer is what is orthogonalized.
-/
@[verify] theorem exactCertifiedStep_of_success {m n : Nat}
    (backend : CheckedExactOrthogonalizer α m n)
    (lr momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n])
    (hsuccess :
      backend.Success
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :
    ∃ direction : Tensor α [m, n],
      ExactCertifiedStep
        ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
           backend := .custom backend.orthogonalizer } :
          State α (.dim m (.dim n .scalar)))
        parameters gradients direction := by
  let state : State α (.dim m (.dim n .scalar)) :=
    { lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
      backend := .custom backend.orthogonalizer }
  exact exactCertifiedStep_of_buffer state parameters gradients
    (backend.certified (update state parameters gradients).state.momentumBuffer hsuccess)

/--
If a checked approximate backend's success predicate holds on the fresh momentum buffer, the Muon
update that uses this backend has a certified step with Gram residual at most $\varepsilon$, for a
state without Nesterov momentum.
-/
@[verify] theorem approxCertifiedStep_of_success {m n : Nat} {eps : α}
    (backend : CheckedApproxOrthogonalizer α m n eps)
    (lr momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n])
    (hsuccess :
      backend.Success
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :
    ∃ direction : Tensor α [m, n],
      ApproxCertifiedStep eps
        ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
           backend := .custom backend.orthogonalizer } :
          State α (.dim m (.dim n .scalar)))
        parameters gradients direction := by
  let state : State α (.dim m (.dim n .scalar)) :=
    { lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
      backend := .custom backend.orthogonalizer }
  exact approxCertifiedStep_of_buffer state parameters gradients
    (backend.certified (update state parameters gradients).state.momentumBuffer hsuccess)

/--
If its success predicate holds on the fresh momentum buffer, a checked exact backend gives
$Q^\mathsf{T}Q=I$ for the direction the update uses.
-/
theorem update_hasExactColumnGram {m n : Nat}
    (backend : CheckedExactOrthogonalizer α m n)
    (lr momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n])
    (hsuccess :
      backend.Success
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :
    HasExactColumnGram
      (backend.orthogonalizer.apply
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :=
  backend.certified _ hsuccess

/--
If its success predicate holds on the fresh momentum buffer, a checked approximate backend gives its
residual bound for the direction the update uses.
-/
theorem update_hasApproxColumnGram {m n : Nat} {eps : α}
    (backend : CheckedApproxOrthogonalizer α m n eps)
    (lr momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n])
    (hsuccess :
      backend.Success
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :
    HasApproxColumnGram eps
      (backend.orthogonalizer.apply
        (update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom backend.orthogonalizer } :
            State α (.dim m (.dim n .scalar)))
          parameters gradients).state.momentumBuffer) :=
  backend.certified _ hsuccess

/-- Extract exact column orthogonality from a certified step. -/
theorem ExactCertifiedStep.hasExactColumnGram {m n : Nat}
    {state : State α (.dim m (.dim n .scalar))}
    {parameters gradients direction : Tensor α [m, n]}
    (cert : ExactCertifiedStep state parameters gradients direction) :
    HasExactColumnGram direction :=
  cert.direction_cert.hasExactColumnGram

/-- Extract the Gram-residual bound from an approximate certified step. -/
theorem ApproxCertifiedStep.hasApproxColumnGram {m n : Nat} {eps : α}
    {state : State α (.dim m (.dim n .scalar))}
    {parameters gradients direction : Tensor α [m, n]}
    (cert : ApproxCertifiedStep eps state parameters gradients direction) :
    HasApproxColumnGram eps direction :=
  cert.direction_cert.hasApproxColumnGram

end optim.Muon

end TorchLean

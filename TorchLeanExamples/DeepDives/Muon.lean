/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Muon.QR
public import TorchLean.Tensor.Literal

/-!
# Muon Step Certificates

A Muon update first forms a momentum buffer, then chooses a matrix direction `Q`, and finally
updates parameters by `P' = P - lr * Q`. An **exact step certificate** proves that the
chosen direction has orthonormal columns (`QᵀQ = I`) and is the direction actually used in that
update. It also fixes the updated momentum buffer, the only part of the optimizer state that Muon
changes.

Start with the section "A certificate with actual numbers". Its one-column direction is
`Q = (3/5, 4/5)ᵀ`, so the entire Gram condition is `(3/5)² + (4/5)² = 1`. Lean proves this
equation, rejects `(1, 1)ᵀ`, constructs a real `TorchLean.optim.Muon.ExactCertifiedStep`, and
derives the updated parameters `(97/50, 73/25)ᵀ`.

The example uses exact real arithmetic and an already-normalized buffer, and for that buffer the
identity backend suffices because it returns its input unchanged. The later QR and Newton–Schulz
examples show which backend hypotheses a general application must supply. None of these step
certificates proves convergence, lower loss, speed, or agreement with CUDA.

Build with `scripts/lake.sh build TorchLeanExamples.DeepDives.Muon`. The file is a
proof tutorial, with no CLI or training run. Runtime configuration goes through the trainer
configuration `TorchLean.optim.muon {}`, Newton–Schulz on matrix parameters, or through
`TorchLean.optim.Optimizer.muon` with `(orthogonalizer := .custom backend)` for any
orthogonalizer, and the theorem statements use `TorchLean.optim.Muon`.
-/

@[expose] public section

namespace TorchLeanExamples.DeepDives.Muon
open TorchLean

/-! ## A certificate with actual numbers -/

section
open TorchLean.Tensor

/-- A two-row, one-column matrix containing `x` above `y`. -/
noncomputable def column (x y : ℝ) : Tensor ℝ [2, 1] :=
  Tensor.stackLeading fun i => Tensor.ofFn fun _ => if i = 0 then x else y

/-- Reading the column exposes the two numbers used in the scalar calculations below. -/
@[simp] theorem get2_column (x y : ℝ) (i : Fin 2) (j : Fin 1) :
    get2 (DeepDives.Muon.column x y) i j = if i = 0 then x else y := by
  simp [DeepDives.Muon.column, get2]

/-- The 3–4–5 triangle supplies a unit column, `Q = (3/5, 4/5)ᵀ`. -/
noncomputable def direction : Tensor ℝ [2, 1] :=
  DeepDives.Muon.column (3 / 5) (4 / 5)

/-- The single entry of `QᵀQ` is `(3/5)² + (4/5)² = 1`. -/
theorem hasExactColumnGram_direction : optim.Muon.HasExactColumnGram direction := by
  apply ext_get2
  intro i j
  fin_cases i
  fin_cases j
  change get2 (Tensor.matmul (Tensor.permute direction
      (Shape.adjacentSwap [2, 1] 0) [1, 2]) direction) 0 0 = _
  rw [get2_matmul_eq_sum]
  simp only [Fin.sum_univ_two, get2_permute_adjacentSwap]
  norm_num [direction, Tensor.eye, get2, column]

/-- The column `(1, 1)ᵀ` fails the certificate because its squared length is `2`. -/
theorem not_hasExactColumnGram_column_one_one :
    ¬ optim.Muon.HasExactColumnGram (DeepDives.Muon.column 1 1) := by
  intro h
  have hEntry := congrArg (fun matrix => get2 matrix 0 0) h
  change get2 (Tensor.matmul (Tensor.permute (DeepDives.Muon.column 1 1)
      (Shape.adjacentSwap [2, 1] 0) [1, 2]) (DeepDives.Muon.column 1 1)) 0 0 = _ at hEntry
  rw [get2_matmul_eq_sum] at hEntry
  simp only [Fin.sum_univ_two, get2_permute_adjacentSwap] at hEntry
  norm_num [Tensor.eye, get2, DeepDives.Muon.column] at hEntry

end

/-!
Next, take `Q` as the gradient, start from parameters `(2, 3)ᵀ` and set momentum to zero, so the
fresh buffer is `0 * oldBuffer + Q = Q`. The identity backend passes this unit column through
unchanged. A non-unit gradient would need a different backend or would fail the exact Gram
obligation, as the counterexample above shows.
-/

section
open TorchLean.Tensor

/-- Parameters before the step. -/
noncomputable def parameters : Tensor ℝ [2, 1] :=
  column 2 3

/-- Learning rate `1/10`, zero momentum, and the identity backend, which suffices for this `Q`. -/
noncomputable def state : optim.Muon.State ℝ [2, 1] :=
  optim.Muon.init (1 / 10) 0 (.custom optim.Muon.Orthogonalizer.id) parameters

/-- Zero momentum makes the fresh buffer exactly the supplied gradient. -/
theorem fresh_buffer_eq_direction :
    (optim.Muon.update DeepDives.Muon.state parameters direction).state.momentumBuffer =
    direction := by
  apply ext_get2
  intro i j
  simp [optim.Muon.update, DeepDives.Muon.state, optim.Muon.init, optim.MomentumSGD.init,
    optim.Optimizer.updateMomentumBuffer, add_def, Tensor.scale]

/--
A complete exact step certificate for these concrete inputs, with no backend hypothesis left open.
The first field identifies the direction and proves its unit Gram matrix, and the other two tie
that direction to the next optimizer state and to the parameter update.
-/
theorem step_certified :
    optim.Muon.ExactCertifiedStep DeepDives.Muon.state parameters
    DeepDives.Muon.direction DeepDives.Muon.direction := by
  constructor
  · constructor
    · change DeepDives.Muon.direction =
        (optim.Muon.update DeepDives.Muon.state parameters
            DeepDives.Muon.direction).state.momentumBuffer
      exact fresh_buffer_eq_direction.symm
    · exact hasExactColumnGram_direction
  · rfl
  · change (parameters -
      (Tensor.scale
          (optim.Muon.update DeepDives.Muon.state parameters
          DeepDives.Muon.direction).state.momentumBuffer
        DeepDives.Muon.state.lr)) = _
    rw [fresh_buffer_eq_direction]

/-- Consuming the certificate gives `(2, 3)ᵀ - (1/10) * (3/5, 4/5)ᵀ = (97/50, 73/25)ᵀ`. -/
theorem updated_parameters_eq :
    (optim.Muon.update state DeepDives.Muon.parameters direction).parameters =
    column (97 / 50) (73 / 25) := by
  rw [step_certified.parameters_eq]
  apply ext_get2
  intro i j
  fin_cases i <;> fin_cases j <;>
    norm_num [sub_def, Tensor.scale, DeepDives.Muon.parameters, direction,
        state, optim.Muon.init,
      optim.MomentumSGD.init]

end

/-!
## Supplying a general orthogonalization backend

For multiple columns, `QᵀQ = I` says that each column has length one and distinct columns have
inner product zero. The QR example requires positive pivots. The approximate Newton–Schulz
example requires a proved entrywise residual bound on `QᵀQ - I` for the Newton–Schulz direction
before the trainer's shape scale, and a choice of iteration count does not establish that bound by
itself.

Both theorems below are conditional API examples. Where `Muon.step_certified` discharges every
obligation, they leave the backend's success obligation to the caller and then extract the Gram
fact of the direction and the parameter equation of the update.
-/

/--
With the QR checked backend, a proof of positive pivots gives a certified step, from which we
recover both the exact Gram certificate for the direction and the parameter-update equation.
-/
theorem qr_hasExactColumnGram {m n : Nat}
    (lr momentum : ℝ) (momentumBuffer parameters gradients : Tensor ℝ [m, n])
    (hpivots :
      optim.Muon.QR.HasPositivePivots
        (optim.Muon.update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom (optim.Muon.QR.orthogonalizer (m := m) (n := n)) } :
            optim.Muon.State ℝ [m, n])
          parameters gradients).state.momentumBuffer) :
    ∃ direction : Tensor ℝ [m, n],
      optim.Muon.HasExactColumnGram direction ∧
      (optim.Muon.update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .custom (optim.Muon.QR.orthogonalizer (m := m) (n := n)) } :
            optim.Muon.State ℝ [m, n])
          parameters gradients).parameters =
        parameters -
          Tensor.scale direction lr := by
  obtain ⟨direction, hstep⟩ :=
    optim.Muon.QR.exists_exactCertifiedStep
      lr momentum momentumBuffer parameters gradients hpivots
  exact ⟨direction,
    hstep.hasExactColumnGram,
    hstep.parameters_eq⟩

open FloatLib.Numerics (MathFunctions) in
/--
With the residual-checked Newton-Schulz backend, a residual proof gives the trainer's step. The
check is on `optim.Muon.newtonSchulz config` of the fresh momentum buffer, the direction before the
trainer's shape scale, and the trainer's update (`optim.Muon.NewtonSchulz.orthogonalizer config`)
moves the parameters by the learning rate times $\sqrt{\max(1,m/n)}$ times that direction, a scale
of one when `m ≤ n`. We recover the residual bound of that direction and the parameter equation.
-/
theorem newtonSchulz_hasApproxColumnGram
    {α : Type} [Storage α] [Context α] {m n : Nat} {eps : α}
    (config : optim.Muon.NewtonSchulz.Config α)
    (lr momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n])
    (hresidual :
      (optim.Muon.NewtonSchulz.residualChecked config eps).Success
        (optim.Optimizer.updateMomentumBuffer momentumBuffer momentum gradients)) :
    ∃ direction : Tensor α [m, n],
      optim.Muon.HasApproxColumnGram eps direction ∧
      (optim.Muon.update
          ({ lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
             backend := .newtonSchulz config } :
            optim.Muon.State α [m, n])
          parameters gradients).parameters =
        parameters -
          Tensor.scale
            (Tensor.scale direction (MathFunctions.sqrt (max 1 ((m : α) / (n : α))))) lr :=
  ⟨optim.Muon.newtonSchulz config
      (optim.Optimizer.updateMomentumBuffer momentumBuffer momentum gradients),
    (optim.Muon.NewtonSchulz.residualChecked config eps).certified _ hresidual, rfl⟩

end TorchLeanExamples.DeepDives.Muon

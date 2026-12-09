/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Graph.Forward
public import TorchLean.NN.Optimizer.Update

/-!
# Numerical Contracts for Optimizer Steps

An optimizer proof has two kinds of state, the mathematical recurrence and the rounded runtime
state, and `optim.Contract` records their relation once. A concrete optimizer supplies its exact
and runtime update equations, a transformer for the state and parameter error bounds, and a proof
that one step preserves the relation (`update_sound`; its parameter half is `parameters_sound`,
which proves the step's assumptions by `trivial` where they are `True`).
`runApprox_of_stepStreamApprox` then composes that local proof over any finite gradient stream.

The contract is independent of SGD, Adam and the scalar backend, so the induction over a run is
proved once for all optimizers. Its conclusion is the numerical refinement claim that training
needs: after a finite run, the rounded state and parameters are within the propagated error bounds
of the exact-real ones.

For the distinction between local rounding errors and their propagation through an iterative
algorithm, see N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002.
-/

@[expose] public section

namespace TorchLean.optim.Contract

noncomputable section

/-- Per-step optimizer-state and parameter errors computed by a numerical optimizer contract. -/
structure StepError (StateError : Shape → Type) (shape : Shape) where
  /-- Bound object for the optimizer's private state after the step. -/
  optimizerStateError : StateError shape
  /-- Infinity-norm error budget for the parameter tensor after the step. -/
  parameterError : ℝ

end
end TorchLean.optim.Contract

namespace TorchLean.optim
noncomputable section
open TorchLean.optim.Contract

/-- A numerical refinement contract for one shape-polymorphic optimizer update.

`StepAssumptions` carries numerical information required only for the current update. It is `Unit`
for unconditional rules such as SGD, while adaptive optimizers use it for denominator margins and
rounded scalar-expression bounds, so one finite-run theorem covers both cases.
-/
structure Contract (R : Type) (toSpec : R → ℝ) where
  /-- Stable optimizer name used in numerical reports. -/
  name : String
  /-- Mathematical optimizer state. -/
  ExactState : Shape → Type
  /-- Rounded runtime optimizer state. -/
  RuntimeState : Shape → Type
  /-- Error information relating mathematical and runtime state. -/
  StateError : Shape → Type
  /-- Numerical data and domain margins supplied for one update. -/
  StepAssumptions : Shape → Type
  /-- Relation certified between mathematical and runtime state. -/
  stateApprox : {shape : Shape} →
    ExactState shape → RuntimeState shape → StateError shape → Prop
  /-- Conditions under which one step's numerical data is valid. -/
  assumptionsHold : {shape : Shape} →
    ExactState shape → RuntimeState shape → StateError shape →
    Tensor ℝ shape → Tensor R shape → ℝ →
    Tensor ℝ shape → Tensor R shape → ℝ → StepAssumptions shape → Prop
  /-- One exact-real optimizer update. -/
  updateExact : {shape : Shape} →
    ExactState shape → Tensor ℝ shape → Tensor ℝ shape →
      optim.Step ℝ shape (ExactState shape)
  /-- One rounded runtime optimizer update. -/
  updateRuntime : {shape : Shape} →
    RuntimeState shape → Tensor R shape → Tensor R shape →
      optim.Step R shape (RuntimeState shape)
  /-- Compute the next state/parameter bounds from current errors and runtime values. -/
  nextError : {shape : Shape} → StateError shape → ℝ → ℝ →
    RuntimeState shape → Tensor R shape → Tensor R shape → StepAssumptions shape →
      StepError StateError shape
  /-- Labelled real-valued components of a state bound. Displaying them requires a separate
  executable representation. -/
  stateErrorReport : {shape : Shape} → StateError shape → Array (String × ℝ)
  /-- Labelled real-valued components of one step's side data. -/
  assumptionReport : {shape : Shape} → StepAssumptions shape → Array (String × ℝ)
  /-- One-step soundness: if the state, parameters and gradients are within their bounds and the
  step's assumptions hold, the updated state and parameters are within the bounds that
  `nextError` computes. -/
  update_sound : ∀ {shape : Shape}
      {exactState : ExactState shape} {runtimeState : RuntimeState shape}
      {stateError : StateError shape}
      {exactParameters : Tensor ℝ shape} {runtimeParameters : Tensor R shape}
      {parameterError : ℝ}
      {exactGradients : Tensor ℝ shape} {runtimeGradients : Tensor R shape}
      {gradientError : ℝ}
      (assumptions : StepAssumptions shape),
    stateApprox exactState runtimeState stateError →
    ApproxTensor (α := R) (toSpec := toSpec)
      exactParameters runtimeParameters parameterError →
    ApproxTensor (α := R) (toSpec := toSpec)
      exactGradients runtimeGradients gradientError →
    assumptionsHold exactState runtimeState stateError
      exactParameters runtimeParameters parameterError
      exactGradients runtimeGradients gradientError assumptions →
      let error := nextError stateError parameterError gradientError
        runtimeState runtimeParameters runtimeGradients assumptions
      stateApprox
          (updateExact exactState exactParameters exactGradients).state
          (updateRuntime runtimeState runtimeParameters runtimeGradients).state
          error.optimizerStateError ∧
        ApproxTensor (α := R) (toSpec := toSpec)
          (updateExact exactState exactParameters exactGradients).parameters
          (updateRuntime runtimeState runtimeParameters runtimeGradients).parameters
          error.parameterError

end
end TorchLean.optim

namespace TorchLean.optim.Contract
noncomputable section

variable {R : Type} {toSpec : R → ℝ}

/-- The parameter half of `update_sound`: if the state, parameters and gradients are within their
bounds and the step's assumptions hold, by `trivial` where they are `True`, the updated parameters
are within the parameter bound that `nextError` computes. -/
theorem parameters_sound (contract : optim.Contract R toSpec) {shape : Shape}
    {exactState : contract.ExactState shape} {runtimeState : contract.RuntimeState shape}
    {stateError : contract.StateError shape}
    {exactParameters : Tensor ℝ shape} {runtimeParameters : Tensor R shape} {parameterError : ℝ}
    {exactGradients : Tensor ℝ shape} {runtimeGradients : Tensor R shape} {gradientError : ℝ}
    (assumptions : contract.StepAssumptions shape)
    (hstate : contract.stateApprox exactState runtimeState stateError)
    (hparameters : ApproxTensor (α := R) (toSpec := toSpec)
      exactParameters runtimeParameters parameterError)
    (hgradients : ApproxTensor (α := R) (toSpec := toSpec)
      exactGradients runtimeGradients gradientError)
    (hassumptions : contract.assumptionsHold exactState runtimeState stateError
      exactParameters runtimeParameters parameterError
      exactGradients runtimeGradients gradientError assumptions := by trivial) :
    ApproxTensor (α := R) (toSpec := toSpec)
      (contract.updateExact exactState exactParameters exactGradients).parameters
      (contract.updateRuntime runtimeState runtimeParameters runtimeGradients).parameters
      (contract.nextError stateError parameterError gradientError
        runtimeState runtimeParameters runtimeGradients assumptions).parameterError :=
  (contract.update_sound assumptions hstate hparameters hgradients hassumptions).2

/-- Exact, rounded, and error information for one optimizer update. -/
structure StepInput (contract : optim.Contract R toSpec) (shape : Shape) where
  /-- Exact-real gradient. -/
  exactGradient : Tensor ℝ shape
  /-- Rounded runtime gradient. -/
  runtimeGradient : Tensor R shape
  /-- Infinity-norm error relating the exact and runtime gradients. -/
  gradientError : ℝ
  /-- Optimizer-specific side data and domain margins. -/
  assumptions : contract.StepAssumptions shape

/-- Fold a finite step stream using the exact-real recurrence. -/
def runExact (contract : optim.Contract R toSpec) {shape : Shape}
    (initial : optim.Step ℝ shape (contract.ExactState shape))
    (steps : Array (StepInput contract shape)) :
    optim.Step ℝ shape (contract.ExactState shape) :=
  steps.foldl
    (fun current step =>
      contract.updateExact current.state current.parameters step.exactGradient)
    initial

/-- One transition of the rounded run: the runtime update and the bounds that `nextError`
computes at the state before it. -/
def certifiedStep (contract : optim.Contract R toSpec) {shape : Shape}
    (current : optim.Step R shape (contract.RuntimeState shape) ×
      StepError contract.StateError shape)
    (step : StepInput contract shape) :
    optim.Step R shape (contract.RuntimeState shape) × StepError contract.StateError shape :=
  (contract.updateRuntime current.1.state current.1.parameters step.runtimeGradient,
    contract.nextError current.2.optimizerStateError current.2.parameterError step.gradientError
      current.1.state current.1.parameters step.runtimeGradient step.assumptions)

/-- Fold the same finite step stream with the rounded recurrence, propagating the state and
parameter error bounds with it: the final runtime step and its bounds, one runtime update per
step. -/
def runCertified (contract : optim.Contract R toSpec) {shape : Shape}
    (initial : optim.Step R shape (contract.RuntimeState shape))
    (initialError : StepError contract.StateError shape)
    (steps : Array (StepInput contract shape)) :
    optim.Step R shape (contract.RuntimeState shape) × StepError contract.StateError shape :=
  steps.foldl contract.certifiedStep (initial, initialError)

/-- Approximation and side-condition evidence for a complete optimizer run.

The indices thread exact state, runtime state and error bounds through the same recurrence as
`runExact` and `runCertified`. Each step needs its gradient bound and a proof of
`assumptionsHold` (for an adaptive optimizer, the domain margins) at the states the run reaches.
These conditions are proved, and nothing checks them at run time.
-/
inductive StepStreamApprox (contract : optim.Contract R toSpec) {shape : Shape} :
    optim.Step ℝ shape (contract.ExactState shape) →
    optim.Step R shape (contract.RuntimeState shape) →
    StepError contract.StateError shape →
    Array (StepInput contract shape) → Prop
  /-- The empty run. -/
  | empty {exact runtime error} : StepStreamApprox contract exact runtime error #[]
  /-- A step whose gradient bound and assumptions hold at the current states, followed by a run
  from the updated states. -/
  | cons {exact runtime error step steps} :
      ApproxTensor (α := R) (toSpec := toSpec)
        step.exactGradient step.runtimeGradient step.gradientError →
      contract.assumptionsHold
        exact.state
        runtime.state
        error.optimizerStateError
        exact.parameters
        runtime.parameters
        error.parameterError
        step.exactGradient
        step.runtimeGradient
        step.gradientError
        step.assumptions →
      StepStreamApprox contract
        (contract.updateExact
          exact.state exact.parameters step.exactGradient)
        (contract.updateRuntime
          runtime.state runtime.parameters step.runtimeGradient)
        (contract.nextError
          error.optimizerStateError
          error.parameterError
          step.gradientError
          runtime.state
          runtime.parameters
          step.runtimeGradient
          step.assumptions)
        steps →
      StepStreamApprox contract exact runtime error
        (#[step] ++ steps)

/-- Soundness at the end of a finite run: the final exact and runtime states satisfy `stateApprox`
at the bound that `runCertified` computes with the runtime state, and the final parameters are
within its parameter bound. -/
def RunApprox (contract : optim.Contract R toSpec) {shape : Shape}
    (exact : optim.Step ℝ shape (contract.ExactState shape))
    (runtime : optim.Step R shape (contract.RuntimeState shape))
    (error : StepError contract.StateError shape)
    (steps : Array (StepInput contract shape)) : Prop :=
  let final := contract.runCertified runtime error steps
  contract.stateApprox (contract.runExact exact steps).state final.1.state
      final.2.optimizerStateError ∧
    ApproxTensor (α := R) (toSpec := toSpec)
      (contract.runExact exact steps).parameters final.1.parameters final.2.parameterError

/-- A one-step contract composes over a finite run: if the initial states satisfy `stateApprox`
and the initial parameters are within their bound, a `StepStreamApprox` proof gives `RunApprox`. -/
theorem runApprox_of_stepStreamApprox (contract : optim.Contract R toSpec) {shape : Shape}
    {exact : optim.Step ℝ shape (contract.ExactState shape)}
    {runtime : optim.Step R shape (contract.RuntimeState shape)}
    {error : StepError contract.StateError shape}
    {steps : Array (StepInput contract shape)}
    (stepsApprox : StepStreamApprox contract exact runtime error steps) :
    contract.stateApprox
      exact.state runtime.state error.optimizerStateError →
    ApproxTensor (α := R) (toSpec := toSpec)
      exact.parameters runtime.parameters error.parameterError →
    RunApprox contract exact runtime error steps := by
  cases stepsApprox with
  | empty =>
      intro stateApprox parametersApprox
      simpa [RunApprox, runExact, runCertified] using
        And.intro stateApprox parametersApprox
  | @cons exact runtime error step steps gradientApprox assumptionsHold tail =>
      intro stateApprox parametersApprox
      have stepApprox := contract.update_sound step.assumptions
        stateApprox parametersApprox gradientApprox assumptionsHold
      rcases stepApprox with ⟨nextStateApprox, nextParametersApprox⟩
      simpa [RunApprox, runExact, runCertified, certifiedStep]
        using runApprox_of_stepStreamApprox contract
        (exact := contract.updateExact
          exact.state exact.parameters step.exactGradient)
        (runtime := contract.updateRuntime
          runtime.state runtime.parameters step.runtimeGradient)
        (error := contract.nextError
          error.optimizerStateError
          error.parameterError
          step.gradientError
          runtime.state
          runtime.parameters
          step.runtimeGradient
          step.assumptions)
        (steps := steps)
        tail nextStateApprox nextParametersApprox
termination_by steps.size
decreasing_by simp

end
end TorchLean.optim.Contract

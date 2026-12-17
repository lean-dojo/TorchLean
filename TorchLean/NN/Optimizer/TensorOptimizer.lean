/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Optimizer.Config
public import TorchLean.NN.Optimizer.Update
public import TorchLean.NN.Optimizer.SOAP

/-!
# Per-Tensor Optimizers

The update equations of `TorchLean.NN.Optimizer.Update` are executable tensor functions. The
definitions below package each `init` with its `update` once, as a shape-polymorphic
`optim.TensorOptimizer` built from the algorithm's options record (`optim.Adam.Options α` and the
others of `TorchLean.NN.Optimizer.Config`). The runtime optimizers of `TorchLean.NN.Optimizer`
lift these packages over a parameter list (`optim.Optimizer.ofTensorOptimizer`),
`nn.optimizerStep` steps them on a typed model state, and proofs reason about them through
`runSteps` and `StepLaw`.

The pattern for adding an optimizer is:

1. define a pure per-tensor `init` and `update` equation,
2. package it as an `optim.TensorOptimizer`,
3. lift it to a runtime optimizer with `optim.Optimizer.ofTensorOptimizer`,
4. state an independent `optim.TensorOptimizer.StepLaw` when a proof-facing recurrence is needed,
   as `optim.TensorOptimizer.sgdLaw` states SGD's entrywise equations, and
5. prove optimizer-specific algebraic facts as consequences of that generic interface.

TorchLean registers no definitionally identical second copy of a runtime update, because such a copy
would add a theorem name without adding an independent claim. Higher-level trainer proofs can
quantify over any `optim.TensorOptimizer`, reason about whole gradient streams via `runSteps`, and
introduce an `optim.TensorOptimizer.StepLaw` only when its equations come from a separate
mathematical description.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]

/-- A shape-polymorphic per-tensor optimizer. -/
structure optim.TensorOptimizer (α : Type) [Storage α] [Context α] where
  /-- Per-parameter optimizer state for a tensor of shape `s`. -/
  State : Shape → Type
  /-- Initialize optimizer state from the current parameter tensor. -/
  init : {s : Shape} → Tensor α s → State s
  /-- One update from state, parameters, and gradients. -/
  update : {s : Shape} → State s → Tensor α s → Tensor α s →
    optim.Step α s (State s)

namespace optim.TensorOptimizer

/-- The gradient an update with torch's coupled weight decay reads: `g + p * λ` at
`decay = some λ`, the two roundings of `Tensor.scale` and the sum, and `g` at `none`. -/
def decayGradient {s : Shape} (decay : Option α) (parameters gradients : Tensor α s) :
    Tensor α s :=
  match decay with
  | none => gradients
  | some coefficient => gradients + Tensor.scale parameters coefficient

/-- `opt` with torch's coupled weight decay: at `decay = some λ` each update reads the gradient
`g + p * λ` of the parameters `p` in place of `g`; at `none` it passes `g` on unchanged, so the
updates are `opt`'s. The state is `opt`'s. -/
def withWeightDecay (decay : Option α) (opt : optim.TensorOptimizer α) :
    optim.TensorOptimizer α :=
  { State := opt.State
    init := opt.init
    update := fun state parameters gradients =>
      opt.update state parameters (decayGradient decay parameters gradients) }

section ConcreteOptimizers

variable [DecidableRel ((· > ·) : α → α → Prop)]

/-- Package SGD as an `optim.TensorOptimizer`: plain SGD (`optim.SGD`) at `momentum := none`,
and heavy-ball momentum (`optim.MomentumSGD`) with coefficient `μ` at `momentum := some μ`, with
torch's coupled weight decay at `weightDecay := some λ` (`withWeightDecay`). The state is the
chosen update's, by a match on `options.momentum`; `some 0` keeps a buffer, and torch's
`momentum=0` is `none`. -/
def sgd (options : optim.SGD.Options α) : optim.TensorOptimizer α :=
  withWeightDecay options.weightDecay <| match options.momentum with
  | none =>
    { State := optim.SGD.State α
      init := fun {s} parameters =>
        optim.SGD.init (α := α) (s := s) options.lr parameters
      update := fun {_s} state parameters gradients =>
        optim.SGD.update (α := α) state parameters gradients }
  | some momentum =>
    { State := optim.MomentumSGD.State α
      init := fun {s} parameters =>
        optim.MomentumSGD.init (α := α) (s := s) options.lr momentum parameters
      update := fun {_s} state parameters gradients =>
        optim.MomentumSGD.update (α := α) state parameters gradients }

/-- Package AdaGrad as an `optim.TensorOptimizer`. -/
def adagrad (options : optim.Adagrad.Options α) : optim.TensorOptimizer α :=
  { State := optim.Adagrad.State α
    init := fun {s} parameters =>
      optim.Adagrad.init (α := α) (s := s) options.lr options.eps parameters
    update := fun {_s} state parameters gradients =>
      optim.Adagrad.update (α := α) state parameters gradients }

/-- Package RMSProp as an `optim.TensorOptimizer`. -/
def rmsprop (options : optim.RMSprop.Options α) : optim.TensorOptimizer α :=
  { State := optim.RMSprop.State α
    init := fun {s} parameters =>
      optim.RMSprop.init (α := α) (s := s) options.lr options.alpha options.eps parameters
    update := fun {_s} state parameters gradients =>
      optim.RMSprop.update (α := α) state parameters gradients }

/-- Package Adam as an `optim.TensorOptimizer`, with torch's coupled weight decay at
`coupledWeightDecay := some λ` (`withWeightDecay`). -/
def adam (options : optim.Adam.Options α) : optim.TensorOptimizer α :=
  withWeightDecay options.coupledWeightDecay
  { State := optim.Adam.State α
    init := fun {s} parameters =>
      optim.Adam.init (α := α) (s := s) options.lr options.betas.1 options.betas.2 options.eps
        parameters
    update := fun {_s} state parameters gradients =>
      optim.Adam.update (α := α) state parameters gradients }

/-- Package AdamW as an `optim.TensorOptimizer`. -/
def adamW (options : optim.AdamW.Options α) : optim.TensorOptimizer α :=
  { State := optim.AdamW.State α
    init := fun {s} parameters =>
      optim.AdamW.init (α := α) (s := s) options.lr options.weightDecay options.betas.1
        options.betas.2 options.eps parameters
    update := fun {_s} state parameters gradients =>
      optim.AdamW.update (α := α) state parameters gradients }

/-- Package Adadelta as an `optim.TensorOptimizer`. -/
def adadelta (options : optim.Adadelta.Options α) : optim.TensorOptimizer α :=
  { State := optim.Adadelta.State α
    init := fun {s} parameters =>
      optim.Adadelta.init (α := α) (s := s) options.lr options.rho options.eps parameters
    update := fun {_s} state parameters gradients =>
      optim.Adadelta.update (α := α) state parameters gradients }

/-- Package Muon (`optim.Muon.update`) as an `optim.TensorOptimizer`, each parameter's state
holding the backend that `orthogonalizer` returns for its shape: Newton-Schulz with
`options.nsSteps` iterations by default, or a caller's orthogonalizer (`.custom backend`). With
`nesterov := false` and the identity backend `.custom optim.Muon.Orthogonalizer.id`, a step moves
the parameters as `sgd { lr, momentum := some momentum }` does
(`optim.Muon.update_parameters_eq_sgd`). -/
def muon (options : optim.Muon.Options α)
    (orthogonalizer : {s : Shape} → optim.Muon.Backend α s :=
      .newtonSchulz (optim.Muon.NewtonSchulz.tunedQuintic options.nsSteps)) :
    optim.TensorOptimizer α :=
  { State := optim.Muon.State α
    init := fun {s} parameters =>
      optim.Muon.init (α := α) (s := s) options.lr options.momentum orthogonalizer parameters
        (nesterov := options.nesterov)
    update := fun {_s} state parameters gradients =>
      optim.Muon.update (α := α) state parameters gradients }

/-- Package SOAP (`TorchLean.optim.SOAP.update`) as an `optim.TensorOptimizer`, with Shampoo's
decay `options.shampooBeta?`, or `options.betas.2` at `none`. -/
def soap (options : optim.SOAP.Options α) : optim.TensorOptimizer α :=
  { State := TorchLean.optim.SOAP.State α
    init := fun {s} parameters =>
      TorchLean.optim.SOAP.init (α := α) (s := s) options.lr options.betas.1 options.betas.2
        options.eps options.weightDecay (options.shampooBeta?.getD options.betas.2)
        options.preconditionFrequency parameters
    update := fun {_s} state parameters gradients =>
      TorchLean.optim.SOAP.update (α := α) state parameters gradients }

/-- Package GaLore-style projected SGD (`optim.GaLore.update`) as an `optim.TensorOptimizer`.
`projector s` is the projected shape of a parameter of shape `s` with the projector into it, so a
`[128, 64]` parameter can step in an `[8, 64]` space. The identity default keeps every shape and
gives plain SGD (`optim.GaLore.update_parameters_eq_sgd`). -/
def galoreSGD (lr : α)
    (projector : (s : Shape) → (low : Shape) × optim.GaLore.Projector α s low :=
      fun s => ⟨s, optim.GaLore.Projector.id⟩) :
    optim.TensorOptimizer α :=
  { State := fun s => optim.GaLore.SGDState α s (projector s).1
    init := fun {s} _ => { lr, projector := (projector s).2 }
    update := fun {s} state parameters gradients =>
      optim.GaLore.update (α := α) (full := s) (low := (projector s).1) state parameters
        gradients }

end ConcreteOptimizers

/-- Run one optimizer step on its current state and parameters. -/
def step (opt : optim.TensorOptimizer α) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Tensor α s) :
    optim.Step α s (opt.State s) :=
  opt.update current.state current.parameters gradients

/-- Run a finite stream of gradients through an optimizer. -/
def runSteps (opt : optim.TensorOptimizer α) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Array (Tensor α s)) :
    optim.Step α s (opt.State s) :=
  gradients.foldl (fun current gradient => opt.step current gradient) current

/--
Splitting a gradient stream and running the two pieces sequentially gives the same state and
parameters as running the concatenated stream.
-/
theorem runSteps_append (opt : optim.TensorOptimizer α) {s : Shape}
    (current : optim.Step α s (opt.State s)) (left right : Array (Tensor α s)) :
    opt.runSteps current (left ++ right) = opt.runSteps (opt.runSteps current left) right := by
  simp [runSteps]

/-- A property of the optimizer's state and parameters that every step preserves holds after every
finite gradient stream. -/
theorem runSteps_induction (opt : optim.TensorOptimizer α) {s : Shape}
    (P : optim.Step α s (opt.State s) → Prop)
    (hstep : ∀ current gradient, P current → P (opt.step current gradient))
    (current : optim.Step α s (opt.State s)) (h : P current) (gradients : Array (Tensor α s)) :
    P (opt.runSteps current gradients) := by
  unfold runSteps
  rw [← Array.foldl_toList]
  induction gradients.toList generalizing current with
  | nil => exact h
  | cons g gs ih => exact ih _ (hstep _ _ h)

end optim.TensorOptimizer

/-! ## Generic step specifications -/

/--
Proof-facing specification of one optimizer step.

An optimizer-specific file only has to identify the next-state and next-parameter equations once.
The generic theorems below then lift that one-step fact to whole finite gradient streams.
-/
structure optim.TensorOptimizer.StepLaw (opt : optim.TensorOptimizer α) where
  /-- Spec equation for the next optimizer state. -/
  nextState : {s : Shape} → opt.State s → Tensor α s → Tensor α s → opt.State s
  /-- Spec equation for the next parameter tensor. -/
  nextParameters : {s : Shape} → opt.State s → Tensor α s → Tensor α s → Tensor α s
  /-- The executable optimizer update agrees with the stated step equations. -/
  update_eq : ∀ {s : Shape} (state : opt.State s) (parameters gradients : Tensor α s),
    opt.update state parameters gradients =
      { state := nextState state parameters gradients
        parameters := nextParameters state parameters gradients }

namespace optim.TensorOptimizer.StepLaw

variable {opt : optim.TensorOptimizer α}

/-- Run one step through the proof layer equations. -/
def step (law : StepLaw opt) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Tensor α s) :
    optim.Step α s (opt.State s) :=
  { state :=
      law.nextState current.state current.parameters gradients
    parameters :=
      law.nextParameters current.state current.parameters gradients }

/-- Run a finite stream of gradients through the proof layer equations. -/
def runSteps (law : StepLaw opt) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Array (Tensor α s)) :
    optim.Step α s (opt.State s) :=
  gradients.foldl (fun current gradient => law.step current gradient) current

/-- A registered step spec agrees with the executable optimizer for one step. -/
theorem step_eq (law : StepLaw opt) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Tensor α s) :
    law.step current gradients = opt.step current gradients := by
  simp [step, optim.TensorOptimizer.step, law.update_eq]

/--
A registered one-step optimizer spec agrees with the executable optimizer over any finite gradient
stream. Optimizer-specific registrations feed into this general theorem.
-/
theorem runSteps_eq (law : StepLaw opt) {s : Shape}
    (current : optim.Step α s (opt.State s)) (gradients : Array (Tensor α s)) :
    law.runSteps current gradients = opt.runSteps current gradients := by
  have hstep :
      (fun (current : optim.Step α s (opt.State s)) (gradient : Tensor α s) =>
        law.step current gradient) =
      (fun current gradient => opt.step current gradient) := by
    funext current gradient
    exact law.step_eq current gradient
  unfold runSteps optim.TensorOptimizer.runSteps
  rw [hstep]

/--
The proof layer equations compose over concatenated gradient streams just like the executable
optimizer.
-/
theorem runSteps_append (law : StepLaw opt) {s : Shape}
    (current : optim.Step α s (opt.State s))
    (left right : Array (Tensor α s)) :
    law.runSteps current (left ++ right) = law.runSteps (law.runSteps current left) right := by
  simp [runSteps]

end optim.TensorOptimizer.StepLaw

/-! ## The SGD step law -/

namespace optim.TensorOptimizer

variable [DecidableRel ((· > ·) : α → α → Prop)]

/-- The entrywise equations of SGD as a step law of `sgd options`, with `lr` and `μ` the learning
rate and the momentum stored in the state. Without momentum, a parameter entry `p` with gradient
entry `g` becomes `p - g * lr` and the state is kept. At `momentum := some μ`, a buffer entry `b`
becomes `b * μ + g` and the parameter entry becomes `p - (b * μ + g) * lr`. The law matches on the
options, so at options of a known momentum its fields reduce to these equations (`simp [sgdLaw]`).
With `weightDecay := some λ` the gradient entry `g` is that of `decayGradient`, `g + p * λ`.
By `StepLaw.runSteps_eq`, they run over any gradient stream end where `runSteps` of `sgd options`
ends. -/
def sgdLaw : (options : optim.SGD.Options α) → (sgd options).StepLaw
  | { momentum := none, weightDecay := decay, .. } =>
      { nextState := fun state _ _ => state
        nextParameters := fun (state : optim.SGD.State α _) parameters gradients =>
          let g := decayGradient decay parameters gradients
          Tensor.ofCoordFn fun i => parameters i - g i * state.lr
        update_eq := fun state parameters gradients => by
          simp only [sgd, withWeightDecay, optim.SGD.update, optim.SGD.step]
          congr 1
          apply Tensor.ext
          simp [Tensor.scale] }
  | { momentum := some _, weightDecay := decay, .. } =>
      { nextState := fun (state : optim.MomentumSGD.State α _) parameters gradients =>
          let g := decayGradient decay parameters gradients
          { state with
            momentumBuffer := Tensor.ofCoordFn fun i =>
              state.momentumBuffer i * state.momentum + g i }
        nextParameters := fun (state : optim.MomentumSGD.State α _) parameters gradients =>
          let g := decayGradient decay parameters gradients
          Tensor.ofCoordFn fun i =>
            parameters i - (state.momentumBuffer i * state.momentum + g i) * state.lr
        update_eq := fun state parameters gradients => by
          simp only [sgd, withWeightDecay, optim.MomentumSGD.update, optim.MomentumSGD.step]
          congr 2 <;> apply Tensor.ext <;> simp [Tensor.scale] }

end optim.TensorOptimizer

/-! ## Muon comparison laws -/

namespace optim.Muon

open TorchLean.optim.Optimizer (updateMomentumBuffer)

/--
If a Muon backend without Nesterov momentum returns the fresh momentum buffer unchanged on this
step, then the parameter update agrees for this step with that of SGD with the same momentum
(`optim.TensorOptimizer.sgd` at `momentum := some state.momentum`) from the state's buffer.
-/
theorem update_parameters_eq_sgd {s : Shape}
    (state : State α s) (parameters gradients : Tensor α s) (hplain : state.nesterov = false)
    (happly :
      state.orthogonalizer.apply
        (updateMomentumBuffer state.momentumBuffer state.momentum gradients) =
        updateMomentumBuffer state.momentumBuffer state.momentum gradients) :
    (update state parameters gradients).parameters =
      ((optim.TensorOptimizer.sgd { lr := state.lr, momentum := some state.momentum }).update
        state.toState parameters gradients).parameters := by
  simp only [updateMomentumBuffer] at happly
  simp [update, lookahead, hplain, optim.TensorOptimizer.sgd, optim.TensorOptimizer.withWeightDecay,
    optim.TensorOptimizer.decayGradient, optim.MomentumSGD.update,
    optim.MomentumSGD.step, updateMomentumBuffer, happly]

/--
Initialized version of `update_parameters_eq_sgd`: from `init`, the first Muon step moves the
parameters as the first step of `optim.TensorOptimizer.sgd { lr, momentum := some momentum }`.
-/
theorem init_update_parameters_eq_sgd {s : Shape}
    (lr momentum : α) (backend : Backend α s)
    (parameters gradients : Tensor α s)
    (happly :
      backend.orthogonalizer.apply (updateMomentumBuffer (Tensor.full s 0) momentum gradients) =
        updateMomentumBuffer (Tensor.full s 0) momentum gradients) :
    (update
      (init lr momentum backend parameters)
      parameters gradients).parameters =
    ((optim.TensorOptimizer.sgd { lr, momentum := some momentum }).update
      ((optim.TensorOptimizer.sgd { lr, momentum := some momentum }).init parameters)
      parameters gradients).parameters := by
  exact update_parameters_eq_sgd
    (state := init lr momentum backend parameters)
    (parameters := parameters) (gradients := gradients) rfl happly

end optim.Muon

end TorchLean

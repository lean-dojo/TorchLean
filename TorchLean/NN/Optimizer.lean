/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer.Loss
public import TorchLean.NN.Optimizer.TensorOptimizer

/-!
# Optimizer

TorchLean's runtime optimizers.

`ofTensorOptimizer` lifts a per-tensor optimizer (`optim.TensorOptimizer`, which packages an update
of `TorchLean/NN/Optimizer/Update.lean`) to the runtime training structures (`ParamList` with a
gradient `TorchLean.TensorPack`). Each constructor below takes the algorithm's options record
(`optim.Adam.Options α` and the others of `TorchLean/NN/Optimizer/Config.lean`), lifts the matching
`optim.TensorOptimizer` and adds the parts that exist only at runtime: the list of state values
that a checkpoint saves and restores, the learning-rate setter that schedules call, and the device
update (`native?`). Every constructor below has one: SGD, momentum SGD, AdaGrad, RMSProp and
Adadelta their entrywise rules (`optim.Lanes.Rule`, the step their host update runs), and Adam,
AdamW, Muon and SOAP device steps of their own. `ofAlgorithm` builds the runtime optimizer of any
`optim.Algorithm α`.
`Update.lean` holds the core math and the algorithm-level citations (Adam, AdamW, RMSProp and
others).

Design notes:
- Optimizer state is stored in a shape-indexed list aligned with the parameter shapes.
- Trainable storage aliases share one history and one update from their summed gradients.
- Updates run on *plain tensors* after the backward pass, so they are not recorded on the
  autograd tape.
- Parameters marked `requiresGrad := false` are left unchanged (state is preserved).

### PyTorch references

- `torch.optim` overview: https://pytorch.org/docs/stable/optim.html
- `torch.optim.SGD`: https://pytorch.org/docs/stable/generated/torch.optim.SGD.html
- `torch.optim.Adam`: https://pytorch.org/docs/stable/generated/torch.optim.Adam.html
- `torch.optim.AdamW`: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
-/

@[expose] public section


namespace TorchLean
namespace optim.Optimizer

open TorchLean.Tensor

/-! ## Generic optimizer interface -/

/-- The values of one parameter's optimizer state that change from step to step. -/
structure StateValues (α : Type) [Storage α] where
  /-- Momentum buffers, moment averages, accumulators, statistics and bases, in field order. -/
  tensors : List (Σ s : Shape, Tensor α s) := []
  /-- Step counters, and flags as `0` or `1`, in field order. -/
  counts : List ℕ := []
  /-- Scalars that change from step to step, such as Adam's and SOAP's bias-correction powers,
  in field order. -/
  scalars : List α := []

namespace StateValues

variable {α : Type} [Storage α]

/-- Tensor `index` of the listed values, when it has the shape `s`. -/
def tensor (values : StateValues α) (index : ℕ) (s : Shape) : Except String (Tensor α s) :=
  match values.tensors[index]? with
  | some ⟨shape, value⟩ =>
    if h : shape = s then pure (h ▸ value)
    else throw s!"optimizer state: tensor {index} has shape {shape}, expected {s}"
  | none => throw s!"optimizer state: tensor {index} is missing"

/-- Count `index` of the listed values. -/
def count (values : StateValues α) (index : ℕ) : Except String ℕ :=
  match values.counts[index]? with
  | some value => pure value
  | none => throw s!"optimizer state: count {index} is missing"

end StateValues

end optim.Optimizer

namespace optim
open TorchLean.optim.Optimizer

/--
Runtime-facing optimizer interface.

It is the analogue of a PyTorch `torch.optim.Optimizer` that also declares:
- which parameter shapes it manages (`paramShapes`), and
- how it stores internal state (`State`) aligned with those shapes.
-/
structure Optimizer (α : Type) [Storage α] [Context α]
    (paramShapes : List Shape) where
  /-- The optimizer's own state type: momentum buffers, second moments, step counts. Keeping it
  abstract lets SGD and Adam share one interface while storing different things. -/
  State : Type
  /-- Allocate initial state for the given parameters, read from their host copies. A caller with
  parameters on a device synchronizes them first (`nn.ObjectiveModule.initOptimizer` does). -/
  init : ParamList α paramShapes → IO State
  /-- One update, taking the state, parameters and gradients and returning the next state.
  Parameters are updated in place through `ParamList`, so only the state is returned. They are read
  from their host copies, synchronized by the caller as for `init`. -/
  step : State → ParamList α paramShapes → TensorPack α paramShapes → IO State
  /-- The same state with every parameter's learning rate set to the given value. Schedules call
  it between steps. -/
  setLr : α → State → State
  /--
  The device update of this optimizer from the current state, if there is one: an entrywise rule
  (`optim.Native.entrywise`) or one of the device steps of Adam, AdamW, Muon and SOAP. A trainer
  with its own step (`ScalarTrainer.step?`) then keeps the optimizer's state on the device and
  leaves the host state unchanged; an optimizer without one updates on the host from the same
  summed gradient.
  -/
  native? : State → Option (optim.Native α) := fun _ => none
  /--
  The kernel that `native?` returns for the initial state, after `setLr` has set every
  parameter's learning rate to the argument and after the shape checks that `init` performs;
  `none` when there is no kernel. (Without parameters `native?` keeps the constructor's rate, and
  there is nothing to update.) A trainer with its own step uses this kernel without building the
  host state, since a native update never reads the host moments.
  -/
  nativeAt? : Option (IO (α → optim.Native α)) := none
  /--
  Every value of a state that the next `step` reads and the settings do not determine, one entry
  per parameter in order (`StateValues`): its tensors, step counts and flags, and scalars such as
  bias-correction powers, each in the order of the state's fields. Rates and coefficients, which
  the settings and the learning-rate schedule determine, are left out. `none` when the optimizer
  does not list them; reading or saving its state then fails rather than covering part of it.
  -/
  stateValues? : Option (State → List (StateValues α)) := none
  /--
  The state with the values that `stateValues?` lists replaced by the given ones, one entry per
  parameter in order, and every setting kept. Restoring a run checkpoint applies this to the state
  that `init` built. It fails when an entry is missing or a tensor has another shape. A scalar that
  the counts and the settings determine, such as a bias-correction power, is recomputed rather than
  read. `none` when the optimizer cannot restore its values; restoring a run checkpoint then
  fails.
  -/
  restoreValues? : Option (State → List (StateValues α) → Except String State) := none

end optim

namespace optim.Optimizer
open TorchLean.Tensor

/-- An optimizer state with its shape, used to copy a canonical state into later alias slots. -/
structure SomeState (State : Shape → Type) where
  /-- Shape of the parameter that owns the state. -/
  shape : Shape
  /-- The optimizer state. -/
  state : State shape

/-- Retrieve an earlier canonical state without comparing state or tensor contents. -/
def canonicalState {State : Shape → Type} (shape : Shape)
    (states : Array (SomeState State)) (index : Nat) : IO (State shape) := do
  let some entry := states[index]?
    | throw <| IO.userError "torch: canonical optimizer state missing"
  if h : entry.shape = shape then
    pure (h ▸ entry.state)
  else
    throw <| IO.userError "torch: canonical optimizer state shape mismatch"

/-- Whether `value` is the field `get` of every state in the pack. -/
def isStateUniform {F : Shape → Type} {β : Type} [BEq β] (value : β)
    (get : {s : Shape} → F s → β) : {ss : List Shape} → Pack F ss → Bool
  | [], .nil => true
  | _ :: _, .cons st rest => get st == value && isStateUniform value get rest

/-- A shape-independent field shared by every optimizer state, `fallback` when there are no
parameters, and `none` when the states disagree. A native kernel applies one setting to every
parameter, so a state pack whose settings differ, for example per-parameter learning rates, has no
native update and takes the host path. -/
def uniformStateValue? {F : Shape → Type} {β : Type} [BEq β] (fallback : β)
    (get : {s : Shape} → F s → β) : {ss : List Shape} → Pack F ss → Option β
  | [], .nil => some fallback
  | _ :: _, .cons st rest =>
      if isStateUniform (get st) get rest then some (get st) else none

/--
Initialize `opt` once per trainable storage and copy that immutable state into its alias slots.

Frozen slots get independent placeholder states, so the public shape-indexed list keeps one entry
per parameter. All alias decisions use the same canonical-slot map as SGD and checkpoints.
-/
def initStateList {α : Type} [Storage α] [Context α] (opt : optim.TensorOptimizer α)
    {ss : List Shape} (parameters : ParamList α ss) : IO (Pack opt.State ss) := do
  let slots ← ParamList.canonicalSlotIndices parameters
  let rec
    /-- Build the states of the remaining parameters, given the slot index and the states of the
    earlier slots. -/
    buildStates : {shapes : List Shape} → ParamList α shapes → Nat →
        Array (SomeState opt.State) → IO (Pack opt.State shapes)
      | [], .nil, _, _ => pure .nil
      | shape :: _, .cons parameter rest, index, previous => do
          let some slot := slots[index]?
            | throw <| IO.userError "torch: canonical parameter slot missing"
          let state ← match slot with
            | none => pure (opt.init (← Param.getHostValue parameter))
            | some canonical =>
                if canonical = index then
                  pure (opt.init (← Param.getHostValue parameter))
                else if canonical < index then
                  canonicalState shape previous canonical
                else
                  throw <| IO.userError "torch: invalid canonical optimizer slot"
          let remaining ← buildStates rest (index + 1) (previous.push ⟨shape, state⟩)
          pure (.cons state remaining)
  buildStates parameters 0 #[]

/--
Run one update of `opt` per trainable storage using its summed occurrence gradients.

`opt.update` is called only at canonical slots. The one immutable state it returns is copied into
every alias with a shape check, and frozen states are preserved.

Alias states must be coherent, as initialization or previous steps for the same storage layout
produce them. Generic `State` has no equality operation, so divergent external histories are
outside this contract and are neither detected nor merged. Checkpoint restoration must preserve
this invariant.
-/
def stepStateList {α : Type} [Storage α] [Context α] (opt : optim.TensorOptimizer α)
    {ss : List Shape} (parameters : ParamList α ss) (states : Pack opt.State ss)
    (gradients : TensorPack α ss) : IO (Pack opt.State ss) := do
  let slots ← ParamList.canonicalSlotIndices parameters
  let sums ← ParamList.canonicalGradients slots gradients
  let rec
    /-- Update the remaining parameters and their states, given the slot index and the next
    states of the earlier slots. -/
    update : {shapes : List Shape} → ParamList α shapes →
        Pack opt.State shapes → Nat → Array (SomeState opt.State) →
        IO (Pack opt.State shapes)
      | [], .nil, .nil, _, _ => pure .nil
      | shape :: _, .cons parameter restParameters, .cons state restStates, index, previous => do
          let some slot := slots[index]?
            | throw <| IO.userError "torch: canonical parameter slot missing"
          let nextState ← match slot with
            | none => pure state
            | some canonical =>
                if canonical = index then do
                  let gradient ← ParamList.canonicalGradient shape sums index
                  let current ← Param.getHostValue parameter
                  let result := opt.update state current gradient
                  Param.setHostValue parameter result.parameters
                  pure result.state
                else if canonical < index then
                  canonicalState shape previous canonical
                else
                  throw <| IO.userError "torch: invalid canonical optimizer slot"
          let rest ← update restParameters restStates (index + 1)
            (previous.push ⟨shape, nextState⟩)
          pure (.cons nextState rest)
  update parameters states 0 #[]

/-- The values of a pack of per-parameter states, in parameter order, each state's values as
`valuesOne` lists them. -/
def packValues {α : Type} [Storage α] {State : Shape → Type} {ss : List Shape}
    (valuesOne : {s : Shape} → State s → StateValues α)
    (states : Pack State ss) : List (StateValues α) :=
  (Pack.toArray (Pack.map (G := fun _ => StateValues α) valuesOne states)).toList

/-- A pack of per-parameter states with the values of each replaced by `restoreOne` from the
list, one entry per parameter in order. It fails when the list has another length. -/
def packRestore {α : Type} [Storage α] {State : Shape → Type}
    (restoreOne : {s : Shape} → State s → StateValues α → Except String (State s)) :
    {ss : List Shape} → Pack State ss → List (StateValues α) → Except String (Pack State ss)
  | [], .nil, [] => pure .nil
  | _ :: _, .cons state rest, values :: more => do
    pure (.cons (← restoreOne state values) (← packRestore restoreOne rest more))
  | _, _, _ => throw "optimizer state: the checkpoint lists another number of parameters"

/--
The runtime optimizer that updates every trainable storage with the per-tensor optimizer `opt`
(`initStateList`, `stepStateList`) and sets each state's learning rate with `setLr`. It lists no
state values and has no device update; the constructors below add both. An optimizer that acts
entry by entry gets the device path from its `optim.Lanes.Rule`, by `native?` returning
`.entrywise` of the rule at the state's settings, as `sgd` and `rmsprop` do.
-/
def ofTensorOptimizer {α : Type} [Storage α] [Context α] (opt : optim.TensorOptimizer α)
    (setLr : {s : Shape} → α → opt.State s → opt.State s) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes where
  State := Pack opt.State paramShapes
  init := initStateList opt
  step := fun states parameters gradients => stepStateList opt parameters states gradients
  setLr := fun rate states => states.map fun state => setLr rate state

/-! ## Concrete optimizers -/

/--
Stochastic gradient descent (`optim.TensorOptimizer.sgd`): plain at `momentum := none`, and with
heavy-ball momentum at `momentum := some μ`, where the momentum buffer is the only state value it
lists. On CUDA both run on the device as their entrywise rules (`optim.SGD.rule`,
`optim.MomentumSGD.rule`), the momentum buffers kept there.

With `weightDecay := some λ` both updates read the gradient `g + p * λ`
(`optim.TensorOptimizer.sgd` through `withWeightDecay`, `optim.Lanes.Rule.withWeightDecay` on the
device).

PyTorch analogy: `torch.optim.SGD(lr=lr, momentum=momentum, weight_decay=λ)`, whose `momentum=0`
is `none` and whose `weight_decay=0` is `none`.
-/
def sgd {α : Type} [Storage α] [Context α]
    (options : optim.SGD.Options α) {paramShapes : List Shape} : optim.Optimizer α paramShapes :=
  let decay := options.weightDecay
  match options.momentum with
  | none =>
    { ofTensorOptimizer (optim.TensorOptimizer.sgd { lr := options.lr, weightDecay := decay })
        fun rate state => { state with lr := rate } with
      stateValues? := some (packValues fun _ => {})
      restoreValues? := some (packRestore fun state _ => pure state)
      native? := fun st =>
        (uniformStateValue? options.lr (fun state => state.lr) st).map
          fun rate => .entrywise ((optim.SGD.rule rate).withWeightDecay decay)
      nativeAt? := some (pure fun rate =>
        .entrywise ((optim.SGD.rule rate).withWeightDecay decay)) }
  | some momentum =>
    { ofTensorOptimizer
        (optim.TensorOptimizer.sgd
          { lr := options.lr, momentum := some momentum, weightDecay := decay })
        fun rate state => { state with lr := rate } with
      stateValues? := some (packValues fun state => { tensors := [⟨_, state.momentumBuffer⟩] })
      restoreValues? := some (packRestore fun state values => do
        pure { state with momentumBuffer := ← values.tensor 0 _ })
      native? := fun st =>
        (uniformStateValue? (options.lr, momentum) (fun state => (state.lr, state.momentum))
          st).map fun (rate, coefficient) =>
            .entrywise ((optim.MomentumSGD.rule rate coefficient).withWeightDecay decay)
      nativeAt? := some (pure fun rate =>
        .entrywise ((optim.MomentumSGD.rule rate momentum).withWeightDecay decay)) }

/--
AdaGrad (`optim.TensorOptimizer.adagrad`): per-parameter learning rate scaling by accumulated
squared gradients. On CUDA it runs on the device as its entrywise rule (`optim.Adagrad.rule`).

PyTorch analogy: `torch.optim.Adagrad(lr=lr, eps=eps)`.
-/
def adagrad {α : Type} [Storage α] [Context α]
    (options : optim.Adagrad.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  { ofTensorOptimizer (optim.TensorOptimizer.adagrad options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state => { tensors := [⟨_, state.squaredGradientSum⟩] })
    restoreValues? := some (packRestore fun state values => do
      pure { state with squaredGradientSum := ← values.tensor 0 _ })
    native? := fun st =>
      (uniformStateValue? (options.lr, options.eps) (fun state => (state.lr, state.eps)) st).map
        fun (rate, stabilizer) => .entrywise (optim.Adagrad.rule rate stabilizer)
    nativeAt? := some (pure fun rate => .entrywise (optim.Adagrad.rule rate options.eps)) }

/--
RMSProp (`optim.TensorOptimizer.rmsprop`): an exponentially decayed running average of squared
gradients. On CUDA it runs on the device as its entrywise rule (`optim.RMSprop.rule`).

PyTorch analogy: `torch.optim.RMSprop(lr=lr, alpha=alpha, eps=eps)`.
-/
def rmsprop {α : Type} [Storage α] [Context α]
    (options : optim.RMSprop.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  { ofTensorOptimizer (optim.TensorOptimizer.rmsprop options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state =>
      { tensors := [⟨_, state.squaredGradientAverage⟩] })
    restoreValues? := some (packRestore fun state values => do
      pure { state with squaredGradientAverage := ← values.tensor 0 _ })
    native? := fun st =>
      (uniformStateValue? (options.lr, options.alpha, options.eps)
        (fun state => (state.lr, state.alpha, state.eps)) st).map
        fun (rate, decay, stabilizer) => .entrywise (optim.RMSprop.rule rate decay stabilizer)
    nativeAt? := some (pure fun rate =>
      .entrywise (optim.RMSprop.rule rate options.alpha options.eps)) }

/--
Adam (`optim.TensorOptimizer.adam`): first and second moment estimates, with torch's coupled
weight decay `λ` at `coupledWeightDecay := some λ` (`optim.TensorOptimizer.withWeightDecay`: each
update reads the gradient `g + p * λ`). On CUDA both run on the device (`Session.adamStepCUDA`).

PyTorch analogy: `torch.optim.Adam(lr=lr, betas=betas, eps=eps, weight_decay=λ)`.
-/
def adam {α : Type} [Storage α] [Context α]
    (options : optim.Adam.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  let beta1 := options.betas.1
  let beta2 := options.betas.2
  let decay := options.coupledWeightDecay
  { ofTensorOptimizer (optim.TensorOptimizer.adam options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state =>
      { tensors := [⟨_, state.firstMoment⟩, ⟨_, state.secondMoment⟩]
        counts := [state.stepCount], scalars := [state.powers.first, state.powers.second] })
    restoreValues? := some (packRestore fun state values => do
      let stepCount ← values.count 0
      pure { state with
        firstMoment := ← values.tensor 0 _, secondMoment := ← values.tensor 1 _, stepCount
        powers := optim.Adam.Powers.compute state.beta1 state.beta2 stepCount })
    native? := fun st => do
      let (rate, first, second, stabilizer) ← uniformStateValue? (options.lr, beta1, beta2,
        options.eps) (fun state => (state.lr, state.beta1, state.beta2, state.eps)) st
      some (.adam rate first second stabilizer decay)
    nativeAt? := some (pure fun rate => .adam rate beta1 beta2 options.eps decay) }

/--
AdamW (`optim.TensorOptimizer.adamW`): Adam with decoupled weight decay.

PyTorch analogy: `torch.optim.AdamW(lr=lr, weight_decay=weightDecay, betas=betas, eps=eps)`.
-/
def adamW {α : Type} [Storage α] [Context α]
    (options : optim.AdamW.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  let beta1 := options.betas.1
  let beta2 := options.betas.2
  { ofTensorOptimizer (optim.TensorOptimizer.adamW options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state =>
      { tensors := [⟨_, state.firstMoment⟩, ⟨_, state.secondMoment⟩]
        counts := [state.stepCount], scalars := [state.powers.first, state.powers.second] })
    restoreValues? := some (packRestore fun state values => do
      let stepCount ← values.count 0
      pure { state with
        firstMoment := ← values.tensor 0 _, secondMoment := ← values.tensor 1 _, stepCount
        powers := optim.Adam.Powers.compute state.beta1 state.beta2 stepCount })
    native? := fun st => do
      let (rate, decay, first, second, stabilizer) ← uniformStateValue? (options.lr,
        options.weightDecay, beta1, beta2, options.eps) (fun state => (state.lr,
          state.weightDecay, state.beta1, state.beta2, state.eps)) st
      some (.adamW rate decay first second stabilizer)
    nativeAt? := some (pure fun rate =>
      .adamW rate options.weightDecay beta1 beta2 options.eps) }

/--
AdaDelta (`optim.TensorOptimizer.adadelta`): an adaptive learning rate method similar to RMSProp,
with a running RMS of the updates. On CUDA it runs on the device as its entrywise rule
(`optim.Adadelta.rule`).

PyTorch analogy: `torch.optim.Adadelta(lr=lr, rho=rho, eps=eps)`.
-/
def adadelta {α : Type} [Storage α] [Context α]
    (options : optim.Adadelta.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  { ofTensorOptimizer (optim.TensorOptimizer.adadelta options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state =>
      { tensors := [⟨_, state.squaredGradientAverage⟩, ⟨_, state.squaredUpdateAverage⟩] })
    restoreValues? := some (packRestore fun state values => do
      pure { state with
        squaredGradientAverage := ← values.tensor 0 _
        squaredUpdateAverage := ← values.tensor 1 _ })
    native? := fun st =>
      (uniformStateValue? (options.lr, options.rho, options.eps)
        (fun state => (state.lr, state.rho, state.eps)) st).map
        fun (rate, decay, stabilizer) => .entrywise (optim.Adadelta.rule rate decay stabilizer)
    nativeAt? := some (pure fun rate =>
      .entrywise (optim.Adadelta.rule rate options.rho options.eps)) }

/-! ## Muon and SOAP -/

/--
Muon (Jordan et al., 2024, `optim.TensorOptimizer.muon`): momentum, with each parameter's direction
orthogonalized as `orthogonalizer` says.

Each parameter's state holds the backend that `orthogonalizer` returns for its shape
(`optim.Muon.State`), and the host update is `optim.Muon.update`. With `.newtonSchulz config`, the
default at `options.nsSteps` iterations, every matrix parameter's direction is orthogonalized by
Newton-Schulz iterations (`optim.Muon.NewtonSchulz.orthogonalizer config`), and the other
parameters take the momentum direction. When every state's backend is Newton-Schulz with one
configuration, and the states agree on the other settings, the CUDA trainer runs the same
algorithm on the device (`optim.Native.muon`), chosen from those states.

With `.custom backend`, the caller's backend turns the momentum buffer, or its Nesterov look-ahead,
into the direction of every parameter, and the update runs on the host. With `nesterov := false`
the identity backend `.custom optim.Muon.Orthogonalizer.id` moves each parameter as
`optim.TensorOptimizer.sgd { lr, momentum := some momentum }` does
(`optim.Muon.update_parameters_eq_sgd`).

PyTorch analogy for `.newtonSchulz config`:
`torch.optim.Muon(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=config.steps)`, with its
non-matrix parameters in a momentum-SGD group of the same learning rate.
-/
def muon {α : Type} [Storage α] [Context α]
    (options : optim.Muon.Options α)
    (orthogonalizer : {s : Shape} → optim.Muon.Backend α s :=
      .newtonSchulz (optim.Muon.NewtonSchulz.tunedQuintic options.nsSteps))
    {paramShapes : List Shape} : optim.Optimizer α paramShapes :=
  { ofTensorOptimizer (optim.TensorOptimizer.muon options orthogonalizer)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state => { tensors := [⟨_, state.momentumBuffer⟩] })
    restoreValues? := some (packRestore fun state values => do
      pure { state with momentumBuffer := ← values.tensor 0 _ })
    -- One kernel serves every parameter, so the states must agree on every setting, and their
    -- backend must be Newton-Schulz.
    native? := fun st => do
      let (rate, mom, lookAhead, settings) ← uniformStateValue?
        (options.lr, options.momentum, options.nesterov, none)
        (fun state => (state.lr, state.momentum, state.nesterov, state.backend.config?)) st
      some (.muon rate mom lookAhead (← settings))
    nativeAt? := do
      let config ← match paramShapes with
        | [] => none
        | s :: rest => do
          let config ← (orthogonalizer (s := s)).config?
          if rest.all fun t => (orthogonalizer (s := t)).config? == some config then
            some config else none
      some (pure fun rate => .muon rate options.momentum options.nesterov config) }

/--
SOAP (Vyas et al., 2024): Adam in the eigenbasis of Shampoo's preconditioner for every matrix
parameter, and Adam for the others (`optim.TensorOptimizer.soap`). The CUDA trainer runs the same
algorithm on the device (`optim.Native.soap`) when every matrix parameter's statistics, `m × m`
and `n × n` for an `m × n` parameter, have fewer than $2^{32}$ entries, the size of a device
buffer; otherwise the update runs on the host.

This is SOAP for matrices: a parameter of any other rank takes Adam's step, and both sides of
every matrix are preconditioned. On CUDA the bases come from ATen's QR factorization, which
supports binary32 and binary64, and SOAP updates in the master format of the run: CUDA SOAP needs
binary32 or binary64 parameters, and binary16 or bfloat16 can only be the compute format of a
mixed-precision run over them (`Session.Config.mixed`).
-/
def soap {α : Type} [Storage α] [Context α]
    (options : optim.SOAP.Options α) {paramShapes : List Shape} :
    optim.Optimizer α paramShapes :=
  let beta1 := options.betas.1
  let beta2 := options.betas.2
  let shampooBeta := options.shampooBeta?.getD beta2
  -- Whether every statistic fits a device buffer; the host update has no such limit.
  let fitsDevice : Bool := paramShapes.all fun shape =>
    TorchLean.optim.SOAP.rows shape * TorchLean.optim.SOAP.rows shape < UInt32.size &&
      TorchLean.optim.SOAP.columns shape * TorchLean.optim.SOAP.columns shape < UInt32.size
  { ofTensorOptimizer (optim.TensorOptimizer.soap options)
      fun rate state => { state with lr := rate } with
    stateValues? := some (packValues fun state =>
      { tensors := [⟨_, state.firstMoment⟩, ⟨_, state.secondMoment⟩, ⟨_, state.leftStatistic⟩,
          ⟨_, state.rightStatistic⟩, ⟨_, state.leftBasis⟩, ⟨_, state.rightBasis⟩]
        counts := [if state.started then 1 else 0, state.stepCount]
        scalars := [state.powers.first, state.powers.second] })
    restoreValues? := some (packRestore fun state values => do
      let stepCount ← values.count 1
      pure { state with
        firstMoment := ← values.tensor 0 _, secondMoment := ← values.tensor 1 _
        leftStatistic := ← values.tensor 2 _, rightStatistic := ← values.tensor 3 _
        leftBasis := ← values.tensor 4 _, rightBasis := ← values.tensor 5 _
        started := (← values.count 0) != 0, stepCount
        powers := optim.Adam.Powers.compute state.beta1 state.beta2 stepCount })
    native? := fun st => do
      guard fitsDevice
      let (rate, first, second, stabilizer, decay, shampoo, every) ← uniformStateValue?
        (options.lr, beta1, beta2, options.eps, options.weightDecay, shampooBeta,
          options.preconditionFrequency)
        (fun state => (state.lr, state.beta1, state.beta2, state.eps,
          state.weightDecay, state.shampooBeta, state.preconditionFrequency)) st
      some (.soap rate first second stabilizer decay shampoo every)
    nativeAt? := if fitsDevice then
        some (pure fun rate => .soap rate beta1 beta2 options.eps options.weightDecay
          shampooBeta options.preconditionFrequency)
      else none }

/--
The runtime optimizer of `algorithm`: the constructor above of its algorithm at its options, Muon
with the Newton-Schulz backend at `nsSteps` iterations.
-/
def ofAlgorithm {α : Type} [Storage α] [Context α] {paramShapes : List Shape} :
    optim.Algorithm α → optim.Optimizer α paramShapes
  | .sgd options => sgd options
  | .adagrad options => adagrad options
  | .rmsprop options => rmsprop options
  | .adam options => adam options
  | .adamW options => adamW options
  | .adadelta options => adadelta options
  | .muon options => muon options
  | .soap options => soap options

end optim.Optimizer
end TorchLean

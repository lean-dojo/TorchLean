/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.AdamState
public import TorchLean.NN.Session.ParameterStorage
public import TorchLean.NN.Tape.Backward
public import TorchLean.NN.Session.References
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.NN.Optimizer.Update
public import TorchLean.NN.Checkpoint.Blocks
public import TorchLean.NN.Checkpoint.Schema
public import TorchLean.NN.Profiler.Capture

/-!
# Backward Passes and Optimizers

Gradient extraction and optimizer updates for eager sessions, including the CUDA paths that keep
parameter mirrors and moment buffers on device: SGD, Adam and AdamW, Muon (`muonStepCUDA`) and
SOAP (`soapStepCUDA`). The CUDA optimizer steps check every gradient, tape value and Adam
moment before they change any parameter. A parameter read at several leaves of one recording is
updated once, from the sum of their cotangents.

The module is the sessions' front end for these steps: each step runs on the backend of the
session's tape, so the module imports the LibTorch kernels of the CUDA paths and the device Adam
state (`TorchLean.NN.LibTorch.AdamState`).
-/


@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open FloatLib.Numerics (MathFunctions)

namespace Session

/--
Run reverse-mode backprop on the CUDA tape, returning device gradients for all tape entries.

The gradients stay on the device, and `backwardDenseAll` downloads all of them on a CUDA session.
The trainers do not use this sweep: they run `LibTorch.Tape.backwardSparse`, which keeps only the
gradients of the parameter leaves (`paramGradsCUDA` and the eager gradient readback).
-/
def backwardDenseAllCUDA {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α)
  {sh : Shape} (out : TensorRef α sh) (seed : Tensor α sh) :
  IO (Array LibTorch.SomeBuffer) := do
  s.validateTensorRef out
  if !s.options.isCUDA then
    throw <| IO.userError "torch: backwardDenseAllCUDA called on non-CUDA eager session"
  let t ← s.cudaTape
  let seedAny ← TensorTransfer.toSomeBuffer (α := α) (s := sh) seed
    (dtype? := s.options.computeDType?)
  IO.ofExcept <|
    Tape.backwardDenseAll (t := t) (outId := out.id) (seed := seedAny)

/--
Run scalar-loss CUDA backprop and return gradients only for trainable parameter leaves.

`seed` scales the loss cotangent. Batch training keeps the default `1` and merges the samples'
gradients as running means (`ScalarTrainer.step`), so it never forms the larger unnormalized
sum. `scale` multiplies the seed, as static loss scaling does. In a mixed-precision session or
with `scale ≠ 1`, the product of the seed and `scale` is formed in binary64 and then rounded to the
loss's dtype (the compute dtype of a mixed-precision session); with the default seed `1` and a
power-of-two scale the product is exact, so that conversion is the only rounding.

The sweep is the engine's `LibTorch.Tape.backwardSparse`. It walks node ids in reverse and runs a
node's VJP only once that node has received a cotangent. Every activation cotangent is retired as
soon as it has been propagated, and owned device buffers are kept only for the ids that `retain`
selects, here the trainable parameter leaves. A trainable leaf the sweep never reaches (unused, or
read only through `detach`) gets the zero of its tape value, `GradZero.zerosLike`, which is the zero
that `Tape.totalize` gives the dense sweeps. The map therefore has one entry per trainable parameter
leaf, and the optimizer update that consumes it stays on the device. While the session has a sweep
visitor (`Session.State.sweepVisitor`), the sweep runs it before each pullback.
-/
def paramGradsCUDA {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α)
    [One α]
    (loss : TensorRef α Shape.scalar) (seed : α := 1) (scale : Float := 1) :
    IO LibTorch.Tape.SparseGradMap := do
  s.validateTensorRef loss
  if !s.options.isCUDA then
    throw <| IO.userError "torch: paramGradsCUDA called on non-CUDA eager session"
  let t ← s.cudaTape
  let params ← s.paramsByLeaf.get
  if loss.id ≥ t.nodes.size then
    throw <| IO.userError "torch: scalar CUDA backward seed id out of bounds"
  let seedAny ← if s.options.computeDType?.isNone && scale == 1 then
      TensorTransfer.toSomeBuffer (α := α) (s := Shape.scalar) (Tensor.scalar seed)
    else do
      let lossValue ← IO.ofExcept <|
        LibTorch.Tape.requireValue (t := t) (id := loss.id) (s := Shape.scalar)
      let seedValue := (← TensorTransfer.toFloat (α := α) seed) * scale
      pure { shape := Shape.scalar
             buffer := ← LibTorch.Buffer.fullIO 1 seedValue (LibTorch.Buffer.dtype lossValue) }
  discard <| IO.ofExcept <| (LibTorch.SomeBuffer.validate seedAny).mapError
    (s!"torch: scalar CUDA backward seed: " ++ ·)
  let retain (id : Nat) : Bool :=
    match params.get? id with
    | some p => p.requiresGrad
    | none => false
  let visit := (← s.sweepVisitor.get).getD fun _ => pure ()
  let mut grads ← LibTorch.Tape.backwardSparse (t := t) loss.id seedAny retain visit
  for (id, _p) in params.toList.filter (fun entry => entry.2.requiresGrad) do
    unless grads.contains id do
      match t.getValue? id with
      | some value => grads := grads.insert id (GradZero.zerosLike value)
      | none =>
          LibTorch.Tape.releaseSparseGrads grads
          throw <| IO.userError s!"torch: parameter leaf {id} is not on the CUDA tape"
  pure grads

/--
Run reverse-mode backprop and return a dense gradient array for all tape entries.

`seed` is the upstream gradient for `out` (like PyTorch's `backward(gradient=...)`).

On the CPU, while the calling thread records backward spans (`Profiler.recording`), the sweep is
`Tape.backwardDenseAllAround` in `IO` with each node's pullback applied inside a backward span
named by its `Tape.Node.label` (`Profiler.backwardOf`), so the span holds the pullback's work;
otherwise it is `Tape.backwardDenseAll`.
`Tape.backwardDenseAllAround_run'` says, of a state model of such spans, that the two return the
same gradients and errors.
-/
def backwardDenseAll {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) [Add α] [Zero α]
  {sh : Shape} (out : TensorRef α sh) (seed : Tensor α sh) :
  IO (Array (SomeTensor α)) := do
  s.validateTensorRef out
  if s.options.isCUDA then
    let gradsDev ← backwardDenseAllCUDA (α := α) s (sh := sh) out seed
    gradsDev.mapM (fun g => TensorTransfer.ofSomeBuffer (α := α) g)
  else
    let t ← s.cpuTape
    let seed := SomeTensor.ofTensor seed
    if ← Profiler.recording (·.backward) then
      let spans (id : Nat) (node : Tape.Node (SomeTensor α))
          (pull : Unit → ExceptT String IO (Array (Nat × SomeTensor α))) :=
        Profiler.backwardOf id node.label pull
      IO.ofExcept (← (Tape.backwardDenseAllAround spans t out.id seed).run)
    else
      IO.ofExcept (Tape.backwardDenseAll (t := t) (outId := out.id) (seed := seed))

/--
Read the gradient of `x` from a dense gradient array.

`grads` must come from the same recording as `x`. The array holds tensor values without session
identity, so `grad` checks only the index and the shape, and a saved array can be read with its
original references after the session is reset.
-/
def grad {α : Type} [Storage α] {sh : Shape}
  (grads : Array (SomeTensor α)) (x : TensorRef α sh) : IO (Tensor α sh) := do
  let gAny ← match grads[x.id]? with
    | some g => pure g
    | none => throw <| IO.userError "torch: gradient array out of bounds"
  if h : gAny.shape = sh then
    pure (gAny.cast h)
  else
    throw <| IO.userError
      s!"torch: grad shape mismatch (expected {sh}, got {gAny.shape})"

/--
Check the gradient, tape value and optional Adam state of every trainable parameter, so that a
malformed gradient map or checkpoint state is rejected before an optimizer changes any parameter.
-/
def checkOptimizerInputs {α : Type} [Storage α] (operation : String)
    (tape : Tape LibTorch.SomeBuffer) (params : Std.HashMap Nat
        (SomeParam α))
    (grads : LibTorch.Tape.SparseGradMap) (state : Option CUDAAdamState := none) : IO Unit := do
  for (id, param) in params.toList.filter (fun entry => entry.2.requiresGrad) do
    let grad ← match grads.get? id with
      | some grad => pure grad
      | none => throw <| IO.userError s!"torch: gradient map missing parameter during {operation}"
    unless grad.shape == param.shape do
      throw <| IO.userError s!"torch: gradient shape mismatch during {operation}"
    discard <| IO.ofExcept <| (LibTorch.SomeBuffer.validate grad).mapError
      (s!"torch: {operation} gradient for parameter leaf {id}: " ++ ·)
    let value ← IO.ofExcept <|
      LibTorch.Tape.requireValue (t := tape) (id := id) (s := param.shape)
    unless LibTorch.Buffer.dtype grad.buffer ==
        LibTorch.Buffer.dtype value do
      throw <| IO.userError s!"torch: gradient dtype mismatch during {operation}"
    discard <| IO.ofExcept <|
      (LibTorch.SomeBuffer.validate { shape := param.shape, buffer := value }).mapError
        (s!"torch: {operation} value for parameter leaf {id}: " ++ ·)
    match state with
    | none => pure ()
    | some states =>
        match states.get? id with
        | none => pure ()
        | some adamState =>
            unless LibTorch.Buffer.dtype adamState.firstMoment ==
                LibTorch.Buffer.dtype value &&
                LibTorch.Buffer.dtype adamState.secondMoment ==
                LibTorch.Buffer.dtype value do
              throw <| IO.userError s!"torch: CUDA Adam state dtype mismatch during {operation}"
            let expected := LibTorch.Buffer.size value
            if LibTorch.Buffer.size adamState.firstMoment != expected ||
                LibTorch.Buffer.size adamState.secondMoment != expected then
              throw <| IO.userError
                s!"torch: CUDA Adam state size mismatch for parameter leaf {id}"

/-- Reject a non-finite or negative learning rate before an optimizer mutates device state. -/
def checkCUDALr (operation : String) (lr : Float) : IO Unit := do
  unless lr.isFinite && 0.0 ≤ lr do
    throw <| IO.userError s!"torch: {operation} learning rate must be finite and nonnegative"

/-- Reject Adam state that keeps a separate history for a later leaf of a shared parameter.

A shared parameter has one optimizer history, keyed by its first recorded leaf. Two histories of
one parameter have no justified merge of their moments, so the update fails before it starts and
discards neither. An unshared parameter has a single leaf, so its trainer slot and checkpoint key
are unaffected.
-/
def checkSharedAdamState {α : Type} [Storage α]
    (groups : Array (ParameterStorage α)) (state : CUDAAdamState) : IO Unit := do
  for group in groups do
    for id in group.leaves.toList.drop 1 do
      if state.contains id then
        throw <| IO.userError
          s!"torch: shared parameter leaves {group.id} and {id} have separate Adam histories; \
             initialize fresh optimizer state"

/--
Apply SGD from a sparse CUDA gradient map.

The CUDA trainer's native SGD step calls it. Each parameter is updated once, from the sum of its
leaves' gradients when it is shared, and no zero gradients are allocated for the forward activations
on the tape.
-/
def sgdStepCUDA {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α)
    (lr : α) (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  if !s.options.isCUDA then
    throw <| IO.userError "torch: sgdStepCUDA called on non-CUDA eager session"
  let lrF ← TensorTransfer.toFloat (α := α) lr
  checkCUDALr "CUDA SGD" lrF
  let t0 ← s.cudaTape
  let params ← s.paramsByLeaf.get
  checkOptimizerInputs "CUDA SGD" t0 params grads
  let groups ← parameterStorages s
  let currentValues ← groups.mapM ParameterStorage.cudaValue
  for (group, currentValue) in groups.zip currentValues do
    let p := group.parameter
    withCUDAStorageGradient group grads fun gAny => do
      if _hs : gAny.shape = p.shape then
        let updatedDev : LibTorch.SomeBuffer :=
          { shape := p.shape
            buffer := LibTorch.Buffer.axpy currentValue.buffer gAny.buffer (-lrF) }
        p.setCUDA updatedDev
      else
        throw <| IO.userError "torch: internal grad shape mismatch during CUDA SGD"

/-- Run the Adam update shared by `adamStepCUDA` and `adamWStepCUDA`, once the entry
point has converted and validated its options.

A parameter without state starts from zero moments at step `0`, with bias-correction powers `1`.
Each step multiplies each power by its `beta` once, rounded in the parameter dtype, the recurrence
of `npowRec`. Adam passes `decay = none`, which skips the decay step, and AdamW passes
`some (-(lr * weightDecay))`, or `none` at a zero weight decay, where
`optim.Optimizer.decoupledDecay` skips it. State kept for a leaf that is not a session parameter is
dropped.

All parameters are updated by one `Buffer.adamSteps` call, whose result for each parameter has
the bits of its own `Buffer.adamStep` on the device of its value. The call is made only once every
parameter has a gradient of its shape, so a missing or misshapen gradient leaves all of them
unchanged. A moment replaced in the state is not released explicitly: reference counting frees it
once nothing holds it, so a history saved before the update (`OptimizerState.save`) keeps the
moments it holds.
-/
def applyAdamUpdateCUDA {α : Type} [Storage α]
    (s : Session α) (operation : String)
    (configRef : IO.Ref (Option CUDAAdamConfig)) (stateRef : IO.Ref CUDAAdamState)
    (config : CUDAAdamConfig) (lrF : Float) (decay : Option Float)
    (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  let beta1F := config.beta1
  let beta2F := config.beta2
  let epsF := config.eps
  let oneMinusBeta1 := 1.0 - beta1F
  let oneMinusBeta2 := 1.0 - beta2F
  let t0 ← s.cudaTape
  let params ← s.paramsByLeaf.get
  let mut state ← stateRef.get
  checkOptimizerInputs operation t0 params grads (some state)
  let groups ← parameterStorages s
  checkSharedAdamState groups state
  let currentValues ← groups.mapM ParameterStorage.cudaValue
  bindAdamConfig configRef config
  state ← withGradients groups grads fun gradients => do
    for (group, gradient) in groups.zip gradients do
      unless gradient.shape == group.parameter.shape do
        throw <| IO.userError s!"torch: internal grad shape mismatch during {operation}"
    let mut histories : Array CUDAAdamParamState := #[]
    for (group, currentValue) in groups.zip currentValues do
      let st ←
        match state.get? group.id with
        | some st => pure st
        | none =>
            -- Moments take the device and dtype of the parameter.
            let pBuf := currentValue.buffer
            let n := LibTorch.Buffer.size pBuf
            pure { firstMoment := ← LibTorch.Buffer.zerosLikeIO pBuf n
                   secondMoment := ← LibTorch.Buffer.zerosLikeIO pBuf n
                   stepCount := 0, firstPower := 1, secondPower := 1 }
      histories := histories.push st
    let firstPowers := histories.map (config.nextPower beta1F ·.firstPower)
    let secondPowers := histories.map (config.nextPower beta2F ·.secondPower)
    let results := LibTorch.Buffer.adamSteps
      (currentValues.map (·.buffer)) (gradients.map (·.buffer))
      (histories.map (·.firstMoment)) (histories.map (·.secondMoment))
      beta1F oneMinusBeta1 beta2F oneMinusBeta2
      ⟨firstPowers.map config.correctionDenominator⟩
      ⟨secondPowers.map config.correctionDenominator⟩ epsF decay (-lrF)
    unless results.size == groups.size do
      throw <| IO.userError s!"torch: internal update count mismatch during {operation}"
    let mut state := state
    for (group, st, (updated, m', v'), firstPower, secondPower) in
        groups.zip (histories.zip (results.zip (firstPowers.zip secondPowers))) do
      group.parameter.setCUDA { shape := group.parameter.shape, buffer := updated }
      state := state.insert group.id
        { firstMoment := m', secondMoment := v', stepCount := st.stepCount + 1, firstPower
          secondPower }
      stateRef.set state
    pure state
  for (id, _) in state.toList do
    if params.contains id then
      pure ()
    else
      state := state.erase id
  stateRef.set state
where
  /-- `withCUDAStorageGradient` of every group in turn: `action` gets their gradients, in order. -/
  withGradients {β : Type} (groups : Array (ParameterStorage α))
      (gradients : LibTorch.Tape.SparseGradMap) (action : Array LibTorch.SomeBuffer → IO β) :
      IO β :=
    let rec /-- `withGradients` of a list, after the gradients of the array, held already. -/
    go : List (ParameterStorage α) → Array LibTorch.SomeBuffer → IO β
      | [], held => action held
      | group :: rest, held =>
          withCUDAStorageGradient group gradients fun gradient => go rest (held.push gradient)
    go groups.toList #[]

/-- Apply Adam using an already-computed sparse CUDA gradient map. -/
def adamStepCUDA {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α)
    (configRef : IO.Ref (Option CUDAAdamConfig)) (stateRef : IO.Ref CUDAAdamState)
    (lr beta1 beta2 eps : α)
    (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  if !s.options.isCUDA then
    throw <| IO.userError "torch: adamStepCUDA called on non-CUDA eager session"
  let lrF ← TensorTransfer.toFloat (α := α) lr
  let beta1F ← TensorTransfer.toFloat (α := α) beta1
  let beta2F ← TensorTransfer.toFloat (α := α) beta2
  let epsF ← TensorTransfer.toFloat (α := α) eps
  checkCUDALr "CUDA Adam" lrF
  let config : CUDAAdamConfig :=
    { dtype := ← TensorTransfer.dtype (α := α)
      kind := .adam, beta1 := beta1F, beta2 := beta2F, eps := epsF, weightDecay := 0.0 }
  IO.ofExcept config.validate
  applyAdamUpdateCUDA s "CUDA Adam" configRef stateRef config lrF none grads

/--
Apply AdamW from a sparse CUDA gradient map.

Training passes a sparse map, so each activation gradient is released as soon as its contributions
have been propagated.
-/
def adamWStepCUDA {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α)
    (configRef : IO.Ref (Option CUDAAdamConfig)) (stateRef : IO.Ref CUDAAdamState)
    (lr weightDecay beta1 beta2 eps : α)
    (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  if !s.options.isCUDA then
    throw <| IO.userError "torch: adamWStepCUDA called on non-CUDA eager session"
  let lrF ← TensorTransfer.toFloat (α := α) lr
  let wdF ← TensorTransfer.toFloat (α := α) weightDecay
  let beta1F ← TensorTransfer.toFloat (α := α) beta1
  let beta2F ← TensorTransfer.toFloat (α := α) beta2
  let epsF ← TensorTransfer.toFloat (α := α) eps
  checkCUDALr "CUDA AdamW" lrF
  let config : CUDAAdamConfig :=
    { dtype := ← TensorTransfer.dtype (α := α)
      kind := .adamW, beta1 := beta1F, beta2 := beta2F, eps := epsF, weightDecay := wdF }
  IO.ofExcept config.validate
  applyAdamUpdateCUDA s "CUDA AdamW" configRef stateRef config lrF
    (if wdF == 0 then none else some (-(lrF * wdF))) grads

end Session

namespace LibTorch.Buffer

/-- `buffer` on the device of `value`: itself when it is there, a copy otherwise. Optimizer
state made for a parameter is on the parameter's device; state read from a checkpoint is on the
selected device. -/
def onDeviceOf (value buffer : LibTorch.Buffer) : LibTorch.Buffer :=
  if buffer.device == value.device then buffer else buffer.toDevice value.device

end LibTorch.Buffer

namespace Session

/-- Momentum buffers of CUDA Muon, by parameter leaf. -/
abbrev CUDAMuonState := Std.HashMap Nat LibTorch.Buffer

/-- A scalar read back from the device, as the trainer's scalar. -/
def scalarOfFloat {α : Type} [Storage α] [TensorTransfer α] (x : Float) : IO α := do
  pure (← TensorTransfer.ofFloatTensor (α := α) (s := []) (Tensor.scalar x)).item

/--
`optim.Muon.newtonSchulz` on the device: normalize `x`, then `config.steps` iterations of
`optim.Muon.rowStep` when `m ≤ n` and of `optim.Muon.columnStep` otherwise, with the same
operations in the same order and the scalars computed in `α`. The device sums the squared norm and
the products in its own order; the products are the reproducible product when the process selects
it (`LibTorch.getReproducibleMatmul`), read once. With the reproducible product, an `x` of binary16,
bfloat16 or encoded words is an error before anything runs (`LibTorch.checkReproducibleProduct`).
-/
def newtonSchulzCUDA {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (config : optim.Muon.NewtonSchulz.Config α) (x : LibTorch.Buffer) (m n : ℕ) :
    IO LibTorch.Buffer := do
  let reproducible ← LibTorch.getReproducibleMatmul
  IO.ofExcept (LibTorch.checkReproducibleProduct "Muon" reproducible [x])
  let normSquared ← scalarOfFloat (α := α) ((← LibTorch.Buffer.toFloatArrayIO
    (LibTorch.Buffer.reduceSum
      (LibTorch.Buffer.mul x x)))[0]?.getD 0)
  let factor ← TensorTransfer.toFloat (α := α)
    (1 / (MathFunctions.sqrt normSquared + config.eps))
  let a ← TensorTransfer.toFloat (α := α) config.a
  let b ← TensorTransfer.toFloat (α := α) config.b
  let c ← TensorTransfer.toFloat (α := α) config.c
  let mu := m.toUInt32
  let nu := n.toUInt32
  -- `bA + cA²` for a Gram matrix `A` of side `k`.
  let poly (gram : LibTorch.Buffer) (k : UInt32) :=
    LibTorch.Buffer.add (LibTorch.Buffer.scale gram b)
      (LibTorch.Buffer.scale
        (LibTorch.Buffer.bmm reproducible gram gram 1 k k k) c)
  let mut y := LibTorch.Buffer.scale x factor
  for _ in [0:config.steps] do
    let ay := LibTorch.Buffer.scale y a
    if m ≤ n then
      let gram := LibTorch.Buffer.bmm reproducible y y 1 mu nu mu 0 1
      y := LibTorch.Buffer.add ay
        (LibTorch.Buffer.bmm reproducible (poly gram mu) y 1 mu mu nu)
    else
      let gram := LibTorch.Buffer.bmm reproducible y y 1 nu mu nu 1 0
      y := LibTorch.Buffer.add ay
        (LibTorch.Buffer.bmm reproducible y (poly gram nu) 1 mu nu nu)
  pure y

/--
`optim.Muon.update` with `optim.Muon.NewtonSchulz.orthogonalizer config` for every parameter, from a
sparse CUDA gradient map: `b ← μ b + g`, the look-ahead `μ b + g` with Nesterov momentum, for an
`m × n` parameter `newtonSchulzCUDA` scaled by `√(max 1 (m / n))` computed in `α`, and
`p ← p - lr direction`. A parameter and its momentum buffer are stored together once everything
that can fail for that parameter has run, so after a failure every parameter updated so far has
the momentum of its update, and the others have neither.
-/
def muonStepCUDA {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (s : Session α) (stateRef : IO.Ref CUDAMuonState)
    (lr momentum : α) (nesterov : Bool) (config : optim.Muon.NewtonSchulz.Config α)
    (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  if !s.options.isCUDA then
    throw <| IO.userError "torch: muonStepAllCUDAMap called on non-CUDA eager session"
  let lrF ← TensorTransfer.toFloat (α := α) lr
  let momentumF ← TensorTransfer.toFloat (α := α) momentum
  checkCUDALr "CUDA Muon" lrF
  let t0 ← s.cudaTape
  let params ← s.paramsByLeaf.get
  checkOptimizerInputs "CUDA Muon" t0 params grads
  let groups ← parameterStorages s
  let currentValues ← groups.mapM ParameterStorage.cudaValue
  let mut state ← stateRef.get
  for (group, currentValue) in groups.zip currentValues do
    let p := group.parameter
    let next ← withCUDAStorageGradient group grads fun gAny => do
      if _hs : gAny.shape = p.shape then
        let pBuf := currentValue.buffer
        let previous ← match state.get? group.id with
          | some b => pure (LibTorch.Buffer.onDeviceOf pBuf b)
          | none => LibTorch.Buffer.zerosLikeIO pBuf
        -- `optim.Optimizer.updateMomentumBuffer`: `b μ + g`.
        let momentumStep (b : LibTorch.Buffer) :=
          LibTorch.Buffer.add (LibTorch.Buffer.scale b momentumF)
            gAny.buffer
        let buffer := momentumStep previous
        let raw := if nesterov then momentumStep buffer else buffer
        let direction ← match p.shape with
          | [m, n] => do
            let aspect ← TensorTransfer.toFloat (α := α)
              (MathFunctions.sqrt (max 1 ((m : α) / (n : α))))
            pure (LibTorch.Buffer.scale (← newtonSchulzCUDA config raw m n)
              aspect)
          | _ => pure raw
        let updated := LibTorch.Buffer.sub pBuf
          (LibTorch.Buffer.scale direction lrF)
        p.setCUDA { shape := p.shape, buffer := updated }
        pure buffer
      else
        throw <| IO.userError "torch: internal grad shape mismatch during CUDA Muon"
    state := state.insert group.id next
    -- With the parameter: a later group can fail.
    stateRef.set state

/-- SOAP state of one CUDA parameter (`TorchLean.optim.SOAP.State`): the moments in the basis,
Shampoo's statistics and their bases for a matrix parameter, and the step count with its
bias-correction powers. -/
structure CUDASOAPParamState where
  /-- First moment EMA, in the basis. -/
  firstMoment : LibTorch.Buffer
  /-- Second moment EMA, in the basis. -/
  secondMoment : LibTorch.Buffer
  /-- Shampoo's left statistic `L`, for a matrix parameter. -/
  leftStatistic : Option LibTorch.Buffer
  /-- Shampoo's right statistic `R`, for a matrix parameter. -/
  rightStatistic : Option LibTorch.Buffer
  /-- The eigenbasis estimate of `leftStatistic`. -/
  leftBasis : Option LibTorch.Buffer
  /-- The eigenbasis estimate of `rightStatistic`. -/
  rightBasis : Option LibTorch.Buffer
  /-- Adam steps taken. -/
  stepCount : ℕ
  /-- $\beta_1^t$ and $\beta_2^t$ as the trainer's scalars, advanced by one multiplication per step
  as `optim.Adam.Powers`. -/
  powers : Float × Float

/-- SOAP states of CUDA parameters, by leaf. -/
abbrev CUDASOAPState := Std.HashMap Nat CUDASOAPParamState

section Soap

open TorchLean.LibTorch (Buffer)

/-- `TorchLean.optim.SOAP.rotate` on the device: $Q_L^\mathsf{T}XQ_R$ for an `m × n` matrix, by
the reproducible product when `reproducible`. -/
def soapRotate (reproducible : Bool) (left right x : Buffer) (m n : UInt32) : Buffer :=
  Buffer.bmm reproducible (Buffer.bmm reproducible left x 1 m m n 1 0) right 1 m n n

/-- `TorchLean.optim.SOAP.rotateBack` on the device: $Q_LXQ_R^\mathsf{T}$, by the reproducible
product when `reproducible`. -/
def soapRotateBack (reproducible : Bool) (left right x : Buffer) (m n : UInt32) : Buffer :=
  Buffer.bmm reproducible (Buffer.bmm reproducible left x 1 m m n) right 1 m n n 0 1

/-- The `k × k` identity on the selected device. -/
def identityCUDA (k : ℕ) (dtype : LibTorch.DType) : IO Buffer :=
  Buffer.ofFloatArrayIO
    ⟨(Array.range (k * k)).map fun e => if e / k = e % k then 1 else 0⟩ dtype

/-- `TorchLean.optim.SOAP.refreshBasis` on the device: the columns of `basis` in the order of the
estimated eigenvalues of `statistic`, largest first, then the orthogonal factor of `statistic ·
basis`, by the reproducible product when `reproducible`. The estimates are summed and compared in
`α`, as the specification does. Returns the new basis and the order. -/
def soapRefreshCUDA {α : Type} [Storage α] [Context α] [TensorTransfer α] (reproducible : Bool)
    (statistic basis : Buffer) (k : ℕ) : IO (Buffer × Array Nat) := do
  let ku := k.toUInt32
  let product := Buffer.bmm reproducible statistic basis 1 ku ku ku
  let entries ← (Buffer.mul basis product).toFloatArrayIO
  let terms ← TensorTransfer.ofFloatTensor (α := α) (s := [k * k])
    (Tensor.ofFn fun e => entries[e.val]!)
  let estimates : Array α := (Array.range k).map fun j => (List.range k).foldl (fun acc i =>
    acc + (if h : i * k + j < k * k then terms.getScalar ⟨i * k + j, h⟩ else 0)) 0
  let estimate (j : ℕ) : α := estimates[j]?.getD 0
  let order := ((List.range k).mergeSort fun i j =>
    !Context.isGreater (estimate j) (estimate i)).toArray
  let columns := Buffer.reindex product ku ku (Array.range k) order
  pure (Buffer.householderQ columns ku, order)

end Soap

/--
`TorchLean.optim.SOAP.update` for every parameter, from a sparse CUDA gradient map. The steps are
the specification's, in its order, with the scalars computed in `α` and reorderings done by copying
(`Buffer.reindex`). The first step records Shampoo's statistics and the first bases; later steps
take Adam's step in the basis, rotate it back, apply decoupled weight decay, and every
`preconditionFrequency` steps refresh the bases (`soapRefreshCUDA`), carrying the first moment into
the new basis and reordering the second. The device sums products in its own order, and its QR is
ATen's `geqrf` with the column signs of `Buffer.householderQ`; the products are the reproducible
product when the process selects it (`LibTorch.getReproducibleMatmul`), read once. Adam's step in
the basis is the native one of CUDA Adam (`Buffer.adamStep`), whose range repairs are not the
host's exact-coefficient replay. A parameter and its state are stored together once everything
that can fail for that parameter has run, the refresh of its bases included, so after a failure
every parameter updated so far has the state of its update, and the others have their old value
and state. A matrix parameter of binary16, bfloat16 or encoded words is such a failure, before its
step: the QR factorization and the reproducible product run on binary32 and binary64 only. A
parameter's state is kept on the parameter's device, whichever device is selected.
-/
def soapStepCUDA {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (s : Session α) (stateRef : IO.Ref CUDASOAPState)
    (lr beta1 beta2 eps weightDecay shampooBeta : α) (preconditionFrequency : ℕ)
    (grads : LibTorch.Tape.SparseGradMap) : IO Unit := do
  if !s.options.isCUDA then
    throw <| IO.userError "torch: soapStepAllCUDAMap called on non-CUDA eager session"
  let lrF ← TensorTransfer.toFloat (α := α) lr
  let beta1F ← TensorTransfer.toFloat (α := α) beta1
  let beta2F ← TensorTransfer.toFloat (α := α) beta2
  let epsF ← TensorTransfer.toFloat (α := α) eps
  let shampooF ← TensorTransfer.toFloat (α := α) shampooBeta
  let keep1 ← TensorTransfer.toFloat (α := α) (1 - beta1)
  let keep2 ← TensorTransfer.toFloat (α := α) (1 - beta2)
  let keepShampoo ← TensorTransfer.toFloat (α := α) (1 - shampooBeta)
  let decay ← TensorTransfer.toFloat (α := α) (lr * weightDecay)
  checkCUDALr "CUDA SOAP" lrF
  let reproducible ← LibTorch.getReproducibleMatmul
  let t0 ← s.cudaTape
  let params ← s.paramsByLeaf.get
  checkOptimizerInputs "CUDA SOAP" t0 params grads
  let groups ← parameterStorages s
  let currentValues ← groups.mapM ParameterStorage.cudaValue
  let mut state ← stateRef.get
  for (group, currentValue) in groups.zip currentValues do
    let p := group.parameter
    -- With the parameter's device selected, the statistics and bases made for it are made there.
    let next ← withCUDAStorageGradient group grads fun gAny =>
        LibTorch.withDevice currentValue.buffer.device do
      if _hs : gAny.shape = p.shape then
        let pBuf := currentValue.buffer
        let g := gAny.buffer
        let size := LibTorch.Buffer.size pBuf
        let dtype := LibTorch.Buffer.dtype pBuf
        let shape : Option (ℕ × ℕ) := match p.shape with
          | [m, n] => some (m, n)
          | _ => none
        -- The native QR factorization (`Buffer.householderQ`), like the reproducible product,
        -- ends the process on another dtype.
        if shape.isSome && !(dtype == .float32 || dtype == .float64) then
          throw <| IO.userError "torch: CUDA SOAP: the QR factorization of a matrix parameter's \
            bases supports binary32 and binary64 only"
        let rotate (st : CUDASOAPParamState) (x : LibTorch.Buffer) :=
          match shape, st.leftBasis, st.rightBasis with
          | some (m, n), some l, some r => soapRotate reproducible l r x m.toUInt32 n.toUInt32
          | _, _, _ => x
        let rotateBack (st : CUDASOAPParamState) (x : LibTorch.Buffer) :=
          match shape, st.leftBasis, st.rightBasis with
          | some (m, n), some l, some r => soapRotateBack reproducible l r x m.toUInt32 n.toUInt32
          | _, _, _ => x
        -- `TorchLean.optim.SOAP.refresh`.
        let refresh (st : CUDASOAPParamState) : IO CUDASOAPParamState := do
          match shape, st.leftStatistic, st.rightStatistic, st.leftBasis, st.rightBasis with
          | some (m, n), some l, some r, some ql, some qr =>
            let (ql', σ) ← soapRefreshCUDA (α := α) reproducible l ql m
            let (qr', τ) ← soapRefreshCUDA (α := α) reproducible r qr n
            let mu := m.toUInt32
            let nu := n.toUInt32
            pure { st with
              leftBasis := some ql'
              rightBasis := some qr'
              firstMoment := soapRotate reproducible ql' qr'
                (soapRotateBack reproducible ql qr st.firstMoment mu nu) mu nu
              secondMoment := LibTorch.Buffer.reindex st.secondMoment mu nu σ τ }
          | _, _, _, _, _ => pure st
        -- `TorchLean.optim.SOAP.accumulate`.
        let accumulate (st : CUDASOAPParamState) : CUDASOAPParamState :=
          match shape, st.leftStatistic, st.rightStatistic with
          | some (m, n), some l, some r =>
            let mu := m.toUInt32
            let nu := n.toUInt32
            { st with
              leftStatistic := some (LibTorch.Buffer.add
                (LibTorch.Buffer.scale l shampooF)
                (LibTorch.Buffer.scale
                  (LibTorch.Buffer.bmm reproducible g g 1 mu nu mu 0 1) keepShampoo))
              rightStatistic := some (LibTorch.Buffer.add
                (LibTorch.Buffer.scale r shampooF)
                (LibTorch.Buffer.scale
                  (LibTorch.Buffer.bmm reproducible g g 1 nu mu nu 1 0)
                  keepShampoo)) }
          | _, _, _ => st
        match state.get? group.id with
        | none =>
          -- The first step records the statistics and the first bases, and leaves `p` alone.
          let zeros ← LibTorch.Buffer.zerosLikeIO pBuf size
          let fresh : CUDASOAPParamState ←
            match shape with
            | some (m, n) => do
              unless m * m < UInt32.size && n * n < UInt32.size do
                throw <| IO.userError s!"torch: SOAP preconditions both sides of a {m} × {n} \
                  parameter, and its statistics would have more than 2^32 entries"
              let left ← LibTorch.Buffer.zerosIO (m * m).toUInt32 dtype
              let right ← LibTorch.Buffer.zerosIO (n * n).toUInt32 dtype
              pure { firstMoment := zeros, secondMoment := zeros
                     leftStatistic := some left
                     rightStatistic := some right
                     leftBasis := some (← identityCUDA m dtype)
                     rightBasis := some (← identityCUDA n dtype)
                     stepCount := 0, powers := (1, 1) }
            | none =>
              pure { firstMoment := zeros, secondMoment := zeros, leftStatistic := none,
                     rightStatistic := none
                     leftBasis := none, rightBasis := none, stepCount := 0, powers := (1, 1) }
          refresh (accumulate fresh)
        | some st =>
          let st : CUDASOAPParamState := { st with
            firstMoment := LibTorch.Buffer.onDeviceOf pBuf st.firstMoment
            secondMoment := LibTorch.Buffer.onDeviceOf pBuf st.secondMoment
            leftStatistic := st.leftStatistic.map (LibTorch.Buffer.onDeviceOf pBuf)
            rightStatistic := st.rightStatistic.map (LibTorch.Buffer.onDeviceOf pBuf)
            leftBasis := st.leftBasis.map (LibTorch.Buffer.onDeviceOf pBuf)
            rightBasis := st.rightBasis.map (LibTorch.Buffer.onDeviceOf pBuf) }
          -- `TorchLean.optim.SOAP.adamStep` in the basis, by the native Adam step that CUDA Adam
          -- takes (`Buffer.adamStep`), with its range repairs. From a parameter of negative
          -- zeros, the additive identity, without decay and with update scale `lr`, it returns
          -- the step `lr * (m̂ / (√v̂ + ε))` itself, signed zeros included, and the moments in the
          -- basis.
          let rotated := rotate st g
          let first := (← scalarOfFloat (α := α) st.powers.1) * beta1
          let second := (← scalarOfFloat (α := α) st.powers.2) * beta2
          let negativeZeros := LibTorch.Buffer.neg
            (← LibTorch.Buffer.zerosLikeIO rotated size)
          let (direction, firstMoment, secondMoment) := LibTorch.Buffer.adamStep
            negativeZeros rotated st.firstMoment
            st.secondMoment beta1F keep1 beta2F keep2
            (← TensorTransfer.toFloat (α := α) (1 - first))
            (← TensorTransfer.toFloat (α := α) (1 - second)) epsF none lrF
          let stepped := LibTorch.Buffer.sub pBuf (rotateBack st direction)
          -- `optim.Optimizer.decoupledDecay`: no decay at a zero weight decay.
          let decayed := if Algebraic.isZero weightDecay then stepped
            else LibTorch.Buffer.sub stepped (LibTorch.Buffer.scale stepped decay)
          let next := accumulate { st with
            firstMoment, secondMoment, stepCount := st.stepCount + 1
            powers := (← TensorTransfer.toFloat (α := α) first,
              ← TensorTransfer.toFloat (α := α) second) }
          -- The refresh reads the device and can fail: the parameter is stored after it.
          let next ←
            if next.stepCount % preconditionFrequency == 0 then refresh next else pure next
          p.setCUDA { shape := p.shape, buffer := decayed }
          pure next
      else
        throw <| IO.userError "torch: internal grad shape mismatch during CUDA SOAP"
    state := state.insert group.id next
    -- With the parameter: a later group can fail.
    stateRef.set state

/-- The history the device optimizers keep between steps for the parameters of one session:
Adam's and AdamW's configuration and moments, Muon's momentum buffers and SOAP's state, each by
the first leaf of a parameter in the session's recordings. One history belongs to one list of
parameters recorded in one order. -/
structure OptimizerState where
  /-- The configuration Adam's or AdamW's moments were made under (`bindAdamConfig`). -/
  adamConfig : IO.Ref (Option CUDAAdamConfig)
  /-- Adam's and AdamW's moments, step counts and bias-correction powers. -/
  adam : IO.Ref CUDAAdamState
  /-- Muon's momentum buffers. -/
  muon : IO.Ref CUDAMuonState
  /-- SOAP's moments, statistics and bases. -/
  soap : IO.Ref CUDASOAPState

/-- An empty history: the state before the first update. -/
def OptimizerState.create : IO OptimizerState :=
  return { adamConfig := ← IO.mkRef none
           adam := ← IO.mkRef Std.HashMap.emptyWithCapacity
           muon := ← IO.mkRef Std.HashMap.emptyWithCapacity
           soap := ← IO.mkRef Std.HashMap.emptyWithCapacity }

/-- The action that puts the history back as it is now. The updates replace the entries of the
maps and neither write into nor release the buffers they held (`applyAdamUpdateCUDA`), so the saved
maps keep the values, and no buffer is copied. Only `install` and the reset of the history release
the buffers of the history they replace; the action is not to be run after them. -/
def OptimizerState.save (history : OptimizerState) : IO (IO Unit) := do
  let adamConfig ← history.adamConfig.get
  let adam ← history.adam.get
  let muon ← history.muon.get
  let soap ← history.soap.get
  pure do
    history.adamConfig.set adamConfig
    history.adam.set adam
    history.muon.set muon
    history.soap.set soap

/-! ## The history as checkpoint blocks -/

/-- The entries of a map keyed by parameter slot, in increasing slot order. -/
def bySlot {β : Type} (entries : Std.HashMap Nat β) : List (Nat × β) :=
  entries.toList.mergeSort fun left right => left.1 ≤ right.1

namespace OptimizerState

/-- The words that describe a parameter layout: the number of parameters, then for each its rank,
dimensions, trainability and `representative + 1` (zero for a frozen slot). -/
def schemaWords (schema : Checkpoint.Schema) : List Nat :=
  schema.shapes.size :: (List.range schema.shapes.size).flatMap fun index =>
    let shape : List Nat := schema.shapes[index]?.getD []
    shape.length :: shape ++
      [if schema.requiresGrad[index]? == some true then 1 else 0,
        match schema.representative? index with
        | none => 0
        | some representative => representative + 1]

/--
The whole history as checkpoint blocks, read from the device. The first word of a block says
what it holds:

* `0`: the parameter layout (`schemaWords`);
* `1`: Adam's or AdamW's configuration: dtype, kind, and the bits of both decay rates, epsilon
  and the weight decay;
* `2`: one parameter's Adam moments: its slot, step count, the bits of both bias-correction
  powers, and the two moment buffers;
* `3`: one parameter's Muon momentum buffer;
* `4`: one parameter's SOAP state: its slot, step count, the bits of both powers, whether it has
  statistics and bases, and its buffers in field order.

Every buffer's dtype code follows the other words of its block, and its bytes are a blob.
-/
def blocks (history : OptimizerState) (schema : Checkpoint.Schema) :
    IO (List Checkpoint.Block) := do
  unless schema.isWellFormed do
    throw <| IO.userError "optimizer checkpoint: malformed parameter schema"
  let mut out : Array Checkpoint.Block := #[{ words := 0 :: schemaWords schema }]
  if let some config ← history.adamConfig.get then
    out := out.push { words := [1, config.dtype.code,
      match config.kind with | .adam => 0 | .adamW => 1,
      config.beta1.toBits.toNat, config.beta2.toBits.toNat, config.eps.toBits.toNat,
      config.weightDecay.toBits.toNat] }
  let pack (words : List Nat) (buffers : List LibTorch.Buffer) : IO Checkpoint.Block := do
    pure { words := words ++ buffers.map fun buffer =>
             (LibTorch.Buffer.dtype buffer).code
           blobs := ← buffers.mapM fun buffer => LibTorch.Buffer.toBytesIO buffer }
  for (id, entry) in bySlot (← history.adam.get) do
    out := out.push <| ← pack [2, id, entry.stepCount, entry.firstPower.toBits.toNat,
      entry.secondPower.toBits.toNat] [entry.firstMoment, entry.secondMoment]
  for (id, buffer) in bySlot (← history.muon.get) do
    out := out.push <| ← pack [3, id] [buffer]
  for (id, entry) in bySlot (← history.soap.get) do
    let moments := [entry.firstMoment, entry.secondMoment]
    match entry.leftStatistic, entry.rightStatistic, entry.leftBasis, entry.rightBasis with
    | some left, some right, some leftBasis, some rightBasis =>
      out := out.push <| ← pack [4, id, entry.stepCount, entry.powers.1.toBits.toNat,
        entry.powers.2.toBits.toNat, 1] (moments ++ [left, right, leftBasis, rightBasis])
    | none, none, none, none =>
      out := out.push <| ← pack [4, id, entry.stepCount, entry.powers.1.toBits.toNat,
        entry.powers.2.toBits.toNat, 0] moments
    | _, _, _, _ =>
      throw <| IO.userError s!"optimizer checkpoint: SOAP state of parameter {id} has some of \
        its statistics and bases and not the others"
  pure out.toList

/--
Replace the history with the one encoded in `blocks`, as `OptimizerState.blocks` writes it for a
history whose buffers have dtype `dtype`. Everything is read and checked first: `schema` must be
well formed and the layout in the blocks must be `schema`'s; every slot must own optimizer state
and appear once per optimizer; an optimizer that has state has it for every
slot that owns state; every buffer must have the dtype `dtype`, every moment its parameter's
size, and SOAP's statistics and bases, which a matrix parameter has and no other, the sizes of
its sides; every word that holds the bits of a scalar must fit in 64 bits; and Adam's
configuration must be valid and, when the history already has one, equal to it. The settings of
Muon and SOAP are not in the blocks and are not compared. When a check fails, the history is left
unchanged and the buffers made so far are released. On success, the buffers the history held
before are released.
-/
def install (history : OptimizerState) (schema : Checkpoint.Schema) (dtype : LibTorch.DType)
    (blocks : List Checkpoint.Block) : IO Unit := do
  let made ← IO.mkRef (#[] : Array LibTorch.Buffer)
  let refuse {β : Type} (message : String) : IO β :=
    throw <| IO.userError s!"optimizer checkpoint: {message}"
  let scalar (word : Nat) : IO Float := do
    unless word < 2 ^ 64 do refuse "a scalar's bits do not fit in 64 bits"
    pure (Float.ofBits (UInt64.ofNat word))
  -- The buffers of the slot `id`: one dtype code and one blob each, of `sizes` entries.
  let upload (id : Nat) (codes : List Nat) (blobs : List ByteArray) (sizes : List Nat) :
      IO (List LibTorch.Buffer) := do
    unless codes.length == sizes.length && blobs.length == sizes.length do
      refuse s!"parameter {id} holds {blobs.length} buffers, expected {sizes.length}"
    unless schema.isRepresentative id do refuse s!"parameter {id} does not own optimizer state"
    let mut buffers := []
    for (code, bytes, size) in codes.zip (blobs.zip sizes) do
      unless code == dtype.code do
        refuse s!"a buffer of parameter {id} has another dtype than the destination"
      unless bytes.size == size * dtype.bytes do
        refuse s!"a buffer of parameter {id} has {bytes.size} bytes, expected \
          {size * dtype.bytes}"
      let buffer ← LibTorch.Buffer.ofBytesIO bytes dtype
      made.modify (·.push buffer)
      buffers := buffer :: buffers
    pure buffers.reverse
  let shapeOf (id : Nat) : IO Shape := do
    let some shape := schema.shapes[id]? | refuse s!"invalid parameter slot {id}"
    pure shape
  try
    unless schema.isWellFormed do refuse "malformed parameter schema"
    let mut config? : Option CUDAAdamConfig := none
    let mut adam : CUDAAdamState := Std.HashMap.emptyWithCapacity
    let mut muon : CUDAMuonState := Std.HashMap.emptyWithCapacity
    let mut soap : CUDASOAPState := Std.HashMap.emptyWithCapacity
    let mut layout := false
    for block in blocks do
      match block.words with
      | 0 :: words =>
        unless words == schemaWords schema && block.blobs.isEmpty do
          refuse "the checkpoint belongs to another parameter layout"
        layout := true
      | [1, code, kind, beta1, beta2, epsilon, weightDecay] =>
        unless block.blobs.isEmpty do refuse "an Adam configuration with buffers"
        let kind ← match kind with
          | 0 => pure CUDAAdamKind.adam
          | 1 => pure CUDAAdamKind.adamW
          | tag => refuse s!"invalid optimizer tag {tag}"
        unless code == dtype.code do
          refuse "Adam's moments have another dtype than the destination"
        let config : CUDAAdamConfig :=
          { dtype, kind, beta1 := ← scalar beta1, beta2 := ← scalar beta2
            eps := ← scalar epsilon, weightDecay := ← scalar weightDecay }
        IO.ofExcept config.validate
        if let some expected ← history.adamConfig.get then
          unless config.isBitwiseEqual expected do
            refuse "the checkpoint belongs to a different optimizer configuration"
        if config?.isSome then refuse "two Adam configurations"
        config? := some config
      | [2, id, t, firstPower, secondPower, mCode, vCode] =>
        if adam.contains id then refuse s!"duplicate parameter slot {id}"
        if config?.isNone then refuse "Adam moments without their configuration"
        let size := Shape.size (← shapeOf id)
        match ← upload id [mCode, vCode] block.blobs [size, size] with
        | [firstMoment, secondMoment] =>
          adam := adam.insert id
              { firstMoment, secondMoment, stepCount := t,
                firstPower := ← scalar firstPower, secondPower := ← scalar secondPower }
        | _ => refuse s!"parameter {id} needs two Adam moments"
      | [3, id, code] =>
        if muon.contains id then refuse s!"duplicate parameter slot {id}"
        match ← upload id [code] block.blobs [Shape.size (← shapeOf id)] with
        | [buffer] => muon := muon.insert id buffer
        | _ => refuse s!"parameter {id} needs one momentum buffer"
      | 4 :: id :: stepCount :: first :: second :: matrix :: codes =>
        if soap.contains id then refuse s!"duplicate parameter slot {id}"
        let shape ← shapeOf id
        let size := Shape.size shape
        let powers := (← scalar first, ← scalar second)
        -- A matrix parameter, and no other, has statistics and bases.
        match shape, matrix with
        | [m, n], 1 =>
          match ← upload id codes block.blobs [size, size, m * m, n * n, m * m, n * n] with
          | [firstMoment, secondMoment, left, right, leftBasis, rightBasis] =>
            soap := soap.insert id { firstMoment, secondMoment, leftStatistic := some left
                                     rightStatistic := some right, leftBasis := some leftBasis
                                     rightBasis := some rightBasis, stepCount, powers }
          | _ => refuse s!"parameter {id} needs six SOAP buffers"
        | [_, _], _ => refuse s!"the matrix parameter {id} has no SOAP statistics"
        | _, 0 =>
          match ← upload id codes block.blobs [size, size] with
          | [firstMoment, secondMoment] =>
            soap := soap.insert id
                { firstMoment, secondMoment, leftStatistic := none, rightStatistic := none,
                  leftBasis := none, rightBasis := none, stepCount, powers }
          | _ => refuse s!"parameter {id} needs two SOAP moments"
        | _, _ => refuse s!"parameter {id} is no matrix and has SOAP statistics"
      | _ => refuse "a block that is no optimizer state"
    unless layout do refuse "the checkpoint does not say its parameter layout"
    for (name, count) in [("Adam", adam.size), ("Muon", muon.size), ("SOAP", soap.size)] do
      unless count == 0 || count == schema.optimizerStateCount do
        refuse s!"{name} state for {count} parameters of {schema.optimizerStateCount}"
    let previous ← history.adam.get
    let previousMuon ← history.muon.get
    let previousSoap ← history.soap.get
    history.adam.set adam
    history.adamConfig.set config?
    history.muon.set muon
    history.soap.set soap
    releaseAdam previous
    for (_, buffer) in previousMuon.toList do LibTorch.Buffer.release buffer
    for (_, entry) in previousSoap.toList do
      for buffer in [some entry.firstMoment, some entry.secondMoment, entry.leftStatistic,
          entry.rightStatistic,
          entry.leftBasis, entry.rightBasis] do
        if let some buffer := buffer then LibTorch.Buffer.release buffer
  catch error =>
    for buffer in ← made.get do LibTorch.Buffer.release buffer
    throw error

end OptimizerState

end Session

end TorchLean

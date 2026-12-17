/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program
public import TorchLean.NN.ScalarTrainer
public import TorchLean.NN.ScalarTrainer.Recording
public import TorchLean.NN.ScalarTrainer.Checkpoint
public import TorchLean.NN.LibTorch.BatchStep

/-!
# Eager Trainer

The eager trainer records each forward pass on a fresh tape, on the CPU or on CUDA as its
session's options select; on CUDA each batch runs a CUDA batch step
(`TorchLean.NN.LibTorch.BatchStep`). Every library optimizer updates there with its state on the
device (`optim.Native`, run by `ScalarTrainer.nativeUpdate`): the entrywise rules (SGD, momentum
SGD, AdaGrad, RMSProp, Adadelta, any `optim.Lanes.Rule`), Adam, AdamW, Muon and SOAP. Requested
losses, state reads and the products SOAP orders its bases by cross back to the host, and so does
the summed gradient of an optimizer without a device update, which updates there. A caller's own
device update (`ScalarTrainer.Update.device`, the gradients of L-BFGS) gets the summed gradients as
device buffers and continues no optimizer history.

Each recording of a sample runs in a profiler phase `forward`, each backward pass of the host
gradients in `backward`, and the reset after a recording in `finish` (`Profiler.stage`); the CUDA
batch step adds its own phases.
-/

public section

namespace TorchLean

open TorchLean.Tensor
open TorchLean.ScalarTrainer

/-- The tape ids of `refs`. -/
private def RefList.ids {α : Type} : {ss : List Shape} → Pack (TensorRef α) ss → List Nat
  | .nil, .nil => []
  | _ :: _, .cons ref refs => ref.id :: RefList.ids refs

/-- Download sparse CUDA gradients in reference order; a parameter without a gradient, such as a
frozen one, gets zeros. -/
private def RefList.gradsOfMapCUDA {α : Type} [Storage α] [Context α]
    [TensorTransfer α] :
    {ss : List Shape} → LibTorch.Tape.SparseGradMap → Pack (TensorRef α) ss →
    IO (TensorPack α ss)
  | .nil, _, .nil => pure .nil
  | s :: ss, gradients, .cons ref refs => do
      let gradient ← match gradients.get? ref.id with
        | some stored => TensorTransfer.ofSomeBuffer (α := α) stored
        | none => pure (SomeTensor.ofTensor (Tensor.zeros (α := α) s))
      if h : gradient.shape = s then
        let rest ← RefList.gradsOfMapCUDA (α := α) (ss := ss) gradients refs
        pure (.cons (gradient.cast h) rest)
      else
        throw <| IO.userError <|
          s!"torch: grad shape mismatch (expected {s}, " ++
            s!"got {gradient.shape})"

/-- Hand `visit` the CUDA optimizer state as `ScalarTrainer.OptimizerStateReader.forValues?` orders
it: Adam's and AdamW's moments, Muon's momentum buffers, SOAP's moments, statistics and bases and
an entrywise rule's state tensors, each map by slot, then one array of every Adam and SOAP slot's
step count and two bias-correction powers, the values the next update reads. A step count is
converted with `Nat.toFloat`, exact up to $2^{53}$.
-/
private def forCUDAOptimizerValues (adam : Session.CUDAAdamState)
    (muon : Session.CUDAMuonState) (soap : Session.CUDASOAPState)
    (entrywise : Session.CUDAEntrywiseState) (visit : FloatArray → IO Unit) : IO Unit := do
  let download := LibTorch.Buffer.toFloatArrayIO
  let mut counts := FloatArray.emptyWithCapacity 0
  for (_, entry) in Session.bySlot adam do
    visit (← download entry.firstMoment)
    visit (← download entry.secondMoment)
    counts := ((counts.push entry.stepCount.toFloat).push entry.firstPower).push entry.secondPower
  for (_, buffer) in Session.bySlot muon do
    visit (← download buffer)
  for (_, entry) in Session.bySlot soap do
    for buffer? in [some entry.firstMoment, some entry.secondMoment, entry.leftStatistic,
        entry.rightStatistic,
        entry.leftBasis, entry.rightBasis] do
      if let some buffer := buffer? then visit (← download buffer)
    counts := ((counts.push entry.stepCount.toFloat).push entry.powers.1).push entry.powers.2
  for (_, tensors) in Session.bySlot entrywise do
    for buffer in tensors do
      visit (← download buffer)
  visit counts

/-- One device update of `optimizer` from the sparse CUDA gradient map `gradients`, for the
parameter leaves recorded on `session`, with the history `state`: the step of its kind,
`Session.entrywiseStepCUDA`, `adamStepCUDA`, `adamWStepCUDA`, `muonStepCUDA` or `soapStepCUDA`. The
eager trainer runs every update of a `ScalarTrainer.Update.native` optimizer through it. -/
def ScalarTrainer.nativeUpdate {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (session : Session α) (state : Session.OptimizerState) (optimizer : optim.Native α)
    (gradients : LibTorch.Tape.SparseGradMap) : IO Unit :=
  match optimizer with
  | .entrywise rule =>
    Session.entrywiseStepCUDA session state.entrywiseRule state.entrywise rule gradients
  | .adam lr beta1 beta2 eps coupledWeightDecay =>
    Session.adamStepCUDA session state.adamConfig state.adam lr beta1 beta2 eps gradients
      coupledWeightDecay
  | .adamW lr weightDecay beta1 beta2 eps =>
    Session.adamWStepCUDA session state.adamConfig state.adam lr weightDecay beta1 beta2 eps
      gradients
  | .muon lr momentum nesterov newtonSchulz =>
    Session.muonStepCUDA session state.muon lr momentum nesterov newtonSchulz gradients
  | .soap lr beta1 beta2 eps weightDecay shampooBeta preconditionFrequency =>
    Session.soapStepCUDA session state.soap lr beta1 beta2 eps weightDecay shampooBeta
      preconditionFrequency gradients

/-- Construct the eager CPU or CUDA backend for a scalar trainer. On CUDA, `step` runs each batch
step (`ScalarTrainer.BatchStep`): by default the trainer's own, `ScalarTrainer.step`. Its state is
made here, once (`BatchStep.init`), its `checkpoint` runs before the optimizer state is saved,
loaded or read back, and its `reset` when the trainer starts a fresh optimizer history.

A step that fails puts back the state from before it and rethrows: the parameters and buffers, the
random counter, the update path, the optimizer history, whether a forward has handed a buffer update
to a sink in a replay region (`Session.noteBufferUpdate`), the buffers, flag and random counter that
each `StepContext.record` found, and the parameters and histories the step updated with
`StepContext.updateOn`. Nothing is copied, and no buffer put back has been released: the updates
replace the values they change and release none of them (`Session.applyAdamUpdateCUDA`), and only
a reset of the optimizer history or an install of a saved one releases the buffers it replaces,
neither of which runs inside a step. -/
def ScalarTrainer.eager {α δ : Type} [Storage α] [Storage δ]
    [Context α] [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape}
    (options : Session.Config) (parameters : ParamList α paramShapes)
    (validateDataInputsIO : TensorPack δ dataInputShapes → IO Unit)
    (loss : Program α (paramShapes ++ inputShapes) [] dataInputShapes δ)
    (step : ScalarTrainer.BatchStep := .standard) :
    IO (ScalarTrainer α δ paramShapes inputShapes dataInputShapes) := do
  -- Refused here as well as by `Session.create`, before the process-wide settings below change.
  match options.validateReproducibleMatmul (TensorTransfer.dtype? (α := α)) with
  | .ok () => pure ()
  | .error message => throw <| IO.userError s!"torch: {message}"
  -- Deterministic kernels are process-wide and, as with `torch.use_deterministic_algorithms`,
  -- stay on once a trainer turns them on.
  if options.isCUDA && options.deterministic then
    LibTorch.setDeterministic true
  -- The matrix-product kernel is process-wide too; the session selects its own before every
  -- recording (`Session.Config.selectKernel`).
  let session ← Session.create (α := α) options
  let options := session.options
  let optimizerState ← Session.OptimizerState.create
  let optimizerPathRef ← IO.mkRef (none : Option ScalarTrainer.UpdatePath)
  let checkOptimizerPath (path : ScalarTrainer.UpdatePath) : IO Unit := do
    if options.isCUDA then
      if let some current ← optimizerPathRef.get then
        unless current == path do
          throw <| IO.userError
            "torch: cannot mix generic and native optimizer updates; \
             call initOptimizer to start a fresh optimizer history"
  let useOptimizerPath (path : ScalarTrainer.UpdatePath) : IO Unit := do
    if options.isCUDA then
      checkOptimizerPath path
      optimizerPathRef.set (some path)
  let adamSchema ← ParamList.checkpointSchema parameters
  let eagerLoss := loss (m := SessionM α)
  -- The loss of one sample on a fresh tape of `session`, with `parameters` as its first leaves.
  let recordOn (session : Session α) (parameters : ParamList α paramShapes)
      (inputs : ScalarTrainer.Inputs α inputShapes) (dataInputs : TensorPack δ dataInputShapes) :
      IO (TensorRef α [] × Pack (TensorRef α) paramShapes) := Profiler.stage .phase "forward"
        options.isCUDA do
    validateDataInputsIO dataInputs
    session.resetTape
    (do
      let parameterRefs ← ParamList.use (α := α) (ss := paramShapes) parameters
      let inputRefs ← Session.inputsPack (α := α) (ss := inputShapes) inputs
      let arguments :=
        Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) parameterRefs inputRefs
      let lossWithData :=
        CurriedRef.uncurry (ss := paramShapes ++ inputShapes) eagerLoss arguments
      let lossRef ←
        CurriedRef.uncurry (Ref := Session.Data α δ) (ss := dataInputShapes) lossWithData
          (Pack.map (fun x => Session.Data.host x) dataInputs)
      pure (lossRef, parameterRefs)) |>.run session
  let recordLoss := recordOn session parameters
  -- The replays of the CUDA batch step, when the run asks for them.
  let replays? ← if options.replay then some <$> Replays.create options.replayBytes? else pure none
  -- Scalar results and gradient packs are copied to host tensors before this cleanup. Only the
  -- finished recording is reset: parameters, Adam moments and the random counter survive it.
  let finishRecording : IO Unit := Profiler.stage .phase "finish" options.isCUDA do
    session.resetTape
    if options.isCUDA then
      LibTorch.Buffer.collectGarbage
  let backwardParameterGradients (lossRef : TensorRef α [])
      (parameterRefs : Pack (TensorRef α) paramShapes) :
      IO (TensorPack α paramShapes) := Profiler.stage .phase "backward" options.isCUDA do
    if session.options.isCUDA then
      -- The sweep retains the gradients of the recorded parameter references, frozen ones
      -- included. A reference the sweep never reaches gets zeros, as in the dense sweep's
      -- `Tape.totalize`.
      session.validateTensorRef lossRef
      let tape ← session.cudaTape
      let seed ← TensorTransfer.toSomeBuffer (α := α) (s := []) (Tensor.scalar (1 : α))
        (dtype? := session.options.computeDType?)
      let ids := RefList.ids parameterRefs
      let gradients ← LibTorch.Tape.backwardSparse (t := tape) lossRef.id seed
        (fun id => ids.contains id)
      try
        RefList.gradsOfMapCUDA (α := α) (ss := paramShapes) gradients parameterRefs
      finally
        LibTorch.Tape.releaseSparseGrads gradients
    else
      let gradients ← Session.backwardDenseAll (α := α) session
        lossRef (Tensor.scalar (1 : α))
      RefList.grads (α := α) gradients parameterRefs
  -- A device optimizer's update of the parameter leaves recorded on `session`, with the history
  -- in `state`.
  let applyNativeGradient (session : Session α) (state : Session.OptimizerState)
      (optimizer : optim.Native α) (gradients : LibTorch.Tape.SparseGradMap) : IO Unit := do
    useOptimizerPath .native
    ScalarTrainer.nativeUpdate session state optimizer gradients
  -- One step draws one key from the session counter; sample `k` then draws from
  -- `streamOf base k`.
  let beginStep : IO ℕ := do
    let base ← session.rngCounter.get
    session.rngCounter.set (base + 1)
    pure base
  -- The undo journal of the current step: one restore action per recording and per `updateOn`,
  -- saved before it ran and composed so the latest runs first. A recording saves the buffers of
  -- its parameters with its session's buffer-updated flag and random counter; an `updateOn`
  -- saves the parameters and optimizer history it updates. The journal is kept until the next
  -- `saveStep`, so restoring a save taken around a step undoes these changes too.
  let journal ← IO.mkRef (pure () : IO Unit)
  -- Save everything a step can change: the parameters and buffers, the random counter, the
  -- update path, the device optimizer's history and whether a forward has handed a buffer update
  -- to a sink in a replay region, plus
  -- whatever the journal records after this point.
  let saveStep : IO (IO Unit) := do
    journal.set (pure ())
    let parametersBack ← ParamList.save (α := α) (ss := paramShapes) parameters
    let counter ← session.rngCounter.get
    let path ← optimizerPathRef.get
    let historyBack ← optimizerState.save
    let bufferUpdated ← session.bufferUpdated.get
    pure do
      let stepBack ← journal.get
      stepBack
      parametersBack
      session.rngCounter.set counter
      optimizerPathRef.set path
      historyBack
      session.bufferUpdated.set bufferUpdated
  -- The parameters of `session` and the history `state`, which `StepContext.updateOn` updates.
  let saveOn (session : Session α) (state : Session.OptimizerState) : IO (IO Unit) := do
    let mut parametersBack : IO Unit := pure ()
    for (_, parameter) in (← session.paramsByLeaf.get).toList do
      let residency ← parameter.param.residency.get
      parametersBack := parameter.param.residency.set residency *> parametersBack
    let historyBack ← state.save
    pure do
      parametersBack
      historyBack
  -- The samples are differentiated one after another, and the update is applied once to the mean
  -- gradient: by a native optimizer on the device, on the host by any other. A step that fails
  -- puts back what each recording and each `updateOn` changed, the last first, and what `saveStep`
  -- saved before it.
  let trainStep (stepState : step.State α δ paramShapes inputShapes dataInputShapes)
      (update : Update α paramShapes)
      (batch : Array
        (ScalarTrainer.Inputs α inputShapes × TensorPack δ dataInputShapes))
      (readLoss : Bool) : IO (Option (Tensor α [])) := do
    -- The update path of the optimizer history the step continues; a caller's own device update
    -- continues none.
    let path? : Option ScalarTrainer.UpdatePath := match update with
      | .native _ => some .native
      | .host _ => some .host
      | .device _ => none
    let restore ← saveStep
    tryCatch (do
        let base ← beginStep
        let lossValue? ← step.run stepState
          { session, parameters
            record := fun session parameters inputs dataInputs => do
              -- A forward can update the buffers of `parameters`, and the flag and the random
              -- counter of `session`.
              let buffersBack ← ParamList.saveBuffers (α := α) (ss := paramShapes) parameters
              let bufferUpdated ← session.bufferUpdated.get
              let counter ← session.rngCounter.get
              journal.modify ((buffersBack *> session.bufferUpdated.set bufferUpdated *>
                session.rngCounter.set counter) *> ·)
              pure (← recordOn session parameters inputs dataInputs).1
            check := match path? with
              | some path => checkOptimizerPath path
              | none => pure ()
            update := fun gradients => do
              session.resetTape
              -- The leaves the optimizer reads hold the master values, as the gradients do.
              let refs ← (ParamList.use (α := α) (ss := paramShapes) parameters
                (compute := false)).run session
              match update with
              | .native optimizer =>
                applyNativeGradient session optimizerState optimizer gradients
              | .host apply =>
                let hostGradients ←
                  RefList.gradsOfMapCUDA (α := α) (ss := paramShapes) gradients refs
                session.resetTape
                apply hostGradients
              | .device apply =>
                Session.checkOptimizerInputs "a device update" (← session.cudaTape)
                  (← session.paramsByLeaf.get) gradients
                let groups ← Session.parameterStorages session
                Session.withStorageGradients groups gradients fun buffers =>
                  apply (buffers.map (·.buffer))
            history := optimizerState
            optimizer? := match update with
              | .native optimizer => some optimizer
              | .host _ | .device _ => none
            updateOn := fun session state gradients => do
              match update with
              | .native optimizer =>
                let back ← saveOn session state
                journal.modify (back *> ·)
                applyNativeGradient session state optimizer gradients
              | .host _ | .device _ => throw <| IO.userError "torch: this step's update is not a \
                  device optimizer; StepContext.updateOn applies the device optimizers only"
            readLoss := fun total => TensorTransfer.ofBuffer (α := α) (s := []) total
            finish := finishRecording
            replays? }
          batch base readLoss
        if readLoss && lossValue?.isNone then
          throw <| IO.userError "torch: the step returned no loss"
        pure lossValue?)
      fun error => do
        restore
        throw error
  let lossFn :
      CurriedTensor α inputShapes
        (CurriedTensor δ dataInputShapes (IO (Tensor α []))) :=
    CurriedRef.curry (Ref := (Tensor α ·)) (ss := inputShapes)
      (β := CurriedTensor δ dataInputShapes (IO (Tensor α []))) (fun inputs =>
        CurriedRef.curry (Ref := (Tensor δ ·)) (ss := dataInputShapes)
          (β := IO (Tensor α [])) (fun dataInputs => do
            try
              let (lossRef, _) ← recordLoss (.values inputs) dataInputs
              Session.getValue (α := α) session (sh := []) lossRef
            finally
              finishRecording))
  let diff :
      CurriedTensor α inputShapes (CurriedTensor δ dataInputShapes
        (IO (Tensor α [] × TensorPack α paramShapes))) :=
    CurriedRef.curry (Ref := (Tensor α ·)) (ss := inputShapes)
      (β := CurriedTensor δ dataInputShapes
        (IO (Tensor α [] × TensorPack α paramShapes))) (fun inputs =>
        CurriedRef.curry (Ref := (Tensor δ ·)) (ss := dataInputShapes)
          (β := IO (Tensor α [] × TensorPack α paramShapes)) (fun dataInputs => do
            try
              let (lossRef, parameterRefs) ← recordLoss (.values inputs) dataInputs
              let lossValue ←
                Session.getValue (α := α) session (sh := []) lossRef
              let parameterGradients ← backwardParameterGradients lossRef parameterRefs
              pure (lossValue, parameterGradients)
            finally
              finishRecording))
  let grad :
      CurriedTensor α inputShapes
        (CurriedTensor δ dataInputShapes (IO (TensorPack α paramShapes))) :=
    CurriedRef.curry (Ref := (Tensor α ·)) (ss := inputShapes)
      (β := CurriedTensor δ dataInputShapes (IO (TensorPack α paramShapes)))
      (fun inputs =>
        CurriedRef.curry (Ref := (Tensor δ ·)) (ss := dataInputShapes)
          (β := IO (TensorPack α paramShapes)) (fun dataInputs => do
            try
              let (lossRef, parameterRefs) ← recordLoss (.values inputs) dataInputs
              backwardParameterGradients lossRef parameterRefs
            finally
              finishRecording))
  -- The step's state exists on CUDA only, where the step runs.
  let stepState? : Option (step.State α δ paramShapes inputShapes dataInputShapes) ←
    if options.isCUDA then some <$> step.init session parameters else pure none
  -- The step drops its own history first, so a failure there leaves the trainer's.
  let resetOptimizerState : IO Unit := do
    if let some stepState := stepState? then step.reset stepState
    if options.isCUDA then
      let previous ← optimizerState.adam.get
      optimizerState.adam.set Std.HashMap.emptyWithCapacity
      optimizerState.adamConfig.set none
      optimizerState.muon.set Std.HashMap.emptyWithCapacity
      optimizerState.soap.set Std.HashMap.emptyWithCapacity
      optimizerState.entrywiseRule.set none
      optimizerState.entrywise.set Std.HashMap.emptyWithCapacity
      optimizerPathRef.set none
      Session.releaseAdam previous
  let optimizerStateReader? : Option ScalarTrainer.OptimizerStateReader :=
    stepState?.map fun stepState =>
        { forValues? := some fun visit => do
            step.checkpoint stepState
            forCUDAOptimizerValues (← optimizerState.adam.get) (← optimizerState.muon.get)
              (← optimizerState.soap.get) (← optimizerState.entrywise.get) visit }
  -- What a run checkpoint holds of this backend, on the host and on CUDA: the random counter,
  -- the update path and the device history. The step's `checkpoint` runs first, as before the
  -- optimizer state is saved or loaded.
  let runBlocks : IO (List Checkpoint.Block) := do
    if let some stepState := stepState? then step.checkpoint stepState
    let path := match ← optimizerPathRef.get with
      | none => 0
      | some .host => 1
      | some .native => 2
    pure ({ words := [5, ← session.rngCounter.get, path] } ::
      (← optimizerState.blocks adamSchema))
  let installRunBlocks (blocks : List Checkpoint.Block) : IO Unit := do
    if let some stepState := stepState? then step.checkpoint stepState
    match blocks with
    | { words := [5, counter, path], blobs := [] } :: history =>
      let path ← match path with
        | 0 => pure none
        | 1 => pure (some ScalarTrainer.UpdatePath.host)
        | 2 => pure (some ScalarTrainer.UpdatePath.native)
        | _ => throw <| IO.userError "torch: run checkpoint with an unknown update path"
      optimizerState.install adamSchema (← TensorTransfer.dtype (α := α)) history
      optimizerPathRef.set path
      session.rngCounter.set counter
    | _ => throw <| IO.userError "torch: run checkpoint without the backend's random counter"
  pure
    { state := parameters
      runtime := options
      checkpointBlocks := runBlocks, installRunBlocks
      lossFn := lossFn
      lossAndGradFn := diff
      gradFn := grad
      step? := stepState?.map trainStep
      beginStep := beginStep
      saveStep := saveStep
      useStream := fun stream? => session.randomStream.set (stream?.map (·, 0))
      optimizerStateReader? := optimizerStateReader?
      resetOptimizerState := resetOptimizerState
      useOptimizerPath := useOptimizerPath
      getState := ParamList.values (α := α) (ss := paramShapes) parameters }

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.CUDA.LibTorch.Replay
public import TorchLeanTest.CUDA.Steps

/-!
# State across the samples and the failures of a CUDA training step
A layer whose forward reads a buffer that its previous training forward wrote must see, in sample
`k + 1` of a CUDA step, the buffer sample `k` left, as on the host; its buffer update must run once
per sample, during the forward, with replays off and on; and with replays on, a model with such a
layer must launch replays and keep the host run's bits. A buffer update must write the buffers
only, not a trainable or a frozen parameter it returns changed, and must run inside a residual
block and a layer adapted or mapped over leading axes. A step that fails in a forward must leave the
buffers that the step's earlier forwards wrote as they were before it, on the host and on CUDA, and
a CUDA step that fails after its update must leave the parameters, the buffers, the optimizer state
and the counters as they were before it. A
Muon or SOAP update that fails at its second parameter must leave the first parameter with the state
of its update and the second untouched. Muon's CUDA kernel must use the Newton-Schulz iteration
recorded in the parameters' states, and SGD's and Adam's the learning rate recorded in theirs; when
the states disagree there is no CUDA kernel and the update runs on the host. A trainer must keep its
matrix-product kernel when another trainer with the other kernel opens and steps in between. These
are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.StepState
open TorchLean

open TorchLean.LibTorch (Buffer)

/-! ## Buffer updates within a step -/

/-- The buffer updates `counter` has run in this process. -/
initialize updates : IO.Ref Nat ← IO.mkRef 0

/-- How many buffer updates of `counter` pass before one fails with an injected failure. `none`
injects nothing. -/
initialize failAt : IO.Ref (Option ℕ) ← IO.mkRef none

/-- A layer whose forward reads the buffer its previous training forward wrote: the output is
`(x + count) * scale`, and each training forward adds its input to the buffer `count` and counts
the update in `updates`, unless `failAt` makes it fail. `scale`, initially one, is its trainable
parameter. -/
def counter : nn.Layer [1] [1] :=
  { kind := "Counter"
    stateShapes := [[1], [1]]
    init := .cons (.scheme .zeros) (.cons (.scheme .ones) .nil)
    roles := .cons .buffer (.cons .trainable .nil)
    bufferEffect := .afterForward fun {α} _ _ {m} _ _ liftIO _ state x => do
      match state with
      | .cons count (.cons scale .nil) =>
          liftIO do
            if let some pass ← failAt.get then
              if pass == 0 then
                failAt.set none
                throw <| IO.userError "injected failure"
              failAt.set (some (pass - 1))
            updates.modify (· + 1)
          let next ← Ops.apply (m := m) (α := α) (.add (s := [1])) (count, x, ())
          pure (.cons next (.cons scale .nil))
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun count scale x =>
          show m (Ops.Ref m α _) from do
            let shifted ← Ops.apply (m := m) (α := α) (.add (s := [1])) (x, count, ())
            Ops.apply (m := m) (α := α) (.mul (s := [1])) (shifted, scale, ()) }

/-- `steps` steps of three samples each on `counter` with learning rate zero. Sample `k` has the
next integer as its input, and as its target that input plus the inputs of all samples before it,
which is the output exactly when the forward reads the buffer the samples before it left. Returns
the losses, the bit patterns of the state and the number of buffer updates. -/
def trainCounter (cuda replay : Bool) (steps : ℕ) : IO (Array Float × Array UInt64 × ℕ) := do
  let before ← updates.get
  let session ← (Trainer.create (nn.Sequential.fromLayer counter)
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3, deterministic := true
      objective := .mse, optimizer := optim.sgd { lr := 0 }, replay }).open
  let mut losses := #[]
  let mut sum : Float := 0
  for t in [0:steps] do
    let mut samples : Array (Sample.Supervised Float [1] [1]) := #[]
    for k in [0:3] do
      let x := (t * 3 + k + 1).toFloat
      samples := samples.push { input := Tensor.full _ x, target := Tensor.full _ (x + sum) }
      sum := sum + x
    losses := losses.push (← session.step (batch := true) (loss := true) samples)
  pure (losses, (← session.state).bits, (← updates.get) - before)

/-- On CUDA, with replays off and on, every sample's forward reads the buffer the sample before it
wrote (every loss is zero), the state has the bits of the host run, the buffer update runs once
per sample, and with replays on the steps after the first launch replays: a buffer update runs
inside a replay region. -/
def checkBufferUpdates : IO Unit := do
  let steps := 4
  let (hostLosses, hostState, hostUpdates) ← trainCounter false false steps
  unless hostLosses.all (· == 0) && hostUpdates == 3 * steps do
    throw <| IO.userError
      s!"buffer updates on the host: losses {hostLosses}, {hostUpdates} updates"
  for replay in [false, true] do
    let launches ← LibTorch.Replay.launches
    let (losses, state, ran) ← trainCounter true replay steps
    unless losses.all (· == 0) do
      throw <| IO.userError <| s!"buffer updates on CUDA (replay {replay}): a sample did not " ++
        s!"read the buffer the sample before it wrote, losses {losses}"
    unless state == hostState do
      throw <| IO.userError s!"buffer updates on CUDA (replay {replay}): the state differs from \
        the host's"
    unless ran == 3 * steps do
      throw <| IO.userError s!"buffer updates on CUDA (replay {replay}): {ran} updates for \
        {3 * steps} samples"
    let launched := (← LibTorch.Replay.launches) - launches
    if replay && launched == 0 then
      throw <| IO.userError "buffer updates on CUDA: no step that updates buffers was replayed"
    if !replay && launched != 0 then
      throw <| IO.userError "buffer updates on CUDA: a replay launched with replays off"

/-- A layer with a buffer `count`, a trainable parameter `scale`, initially one, and a frozen
parameter `offset`, initially zero, whose output is `(x + count) * scale + offset` and whose buffer
update returns all three changed: `count + x`, `scale + scale` and `offset + x`. -/
def mixedRoles : nn.Layer [1] [1] :=
  { kind := "MixedRoles"
    stateShapes := [[1], [1], [1]]
    init := .cons (.scheme .zeros) (.cons (.scheme .ones) (.cons (.scheme .zeros) .nil))
    roles := .cons .buffer (.cons .trainable (.cons .frozen .nil))
    bufferEffect := .afterForward fun {α} _ _ {m} _ _ _ _ state x => do
      match state with
      | .cons count (.cons scale (.cons offset .nil)) =>
          let add (a b : Ops.Ref (m := m) (α := α) [1]) :=
            Ops.apply (m := m) (α := α) (.add (s := [1])) (a, b, ())
          pure (.cons (← add count x) (.cons (← add scale scale) (.cons (← add offset x) .nil)))
    forward := fun _ {α} _ _ =>
      fun {m} _ _ =>
        fun count scale offset x =>
          show m (Ops.Ref m α _) from do
            let shifted ← Ops.apply (m := m) (α := α) (.add (s := [1])) (x, count, ())
            let scaled ← Ops.apply (m := m) (α := α) (.mul (s := [1])) (shifted, scale, ())
            Ops.apply (m := m) (α := α) (.add (s := [1])) (scaled, offset, ()) }

/-- The bit patterns of the state of `model` after one step of three samples at learning rate zero,
sample `k` having every input entry `k + 1` and target zero. -/
def stateAfterStep {σ τ : Shape} (cuda : Bool) (model : nn.Sequential σ τ) :
    IO (Array UInt64) := do
  let session ← (Trainer.create model
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3, deterministic := true
      objective := .mse, optimizer := optim.sgd { lr := 0 } }).open
  session.step (batch := true) <| (Array.range 3).map fun k =>
    ({ input := Tensor.full _ (k + 1).toFloat, target := Tensor.full _ 0 } :
      Sample.Supervised Float σ τ)
  pure (← session.state).bits

/-- A buffer update writes the buffers only (`nn.BufferEffect.afterForward`): after a step of
three samples with inputs 1, 2 and 3 at learning rate zero, on the host and on CUDA, the buffer of
`mixedRoles` holds the sum of the inputs and its trainable and frozen parameters their initial
values, though its update returns them changed. -/
def checkBufferOnlyWrites : IO Unit := do
  for cuda in [false, true] do
    let words ← stateAfterStep cuda (nn.Sequential.fromLayer mixedRoles)
    let expected := #[(6 : Float).toBits, (1 : Float).toBits, (0 : Float).toBits]
    unless words == expected do
      throw <| IO.userError s!"buffer updates (cuda {cuda}): the state words {words} are not \
        {expected}, the buffer's update alone"

/-- A layer's buffer update runs inside a composite: a residual block (`nn.residual`, whose effect
is `inForward`), the layer adapted to a leading shape (`nn.Layer.adaptLeadingShape`) and mapped
over a leading axis of two (`nn.mapLeading`, one update per position). After a step of three
samples with inputs 1, 2 and 3 at learning rate zero, on the host and on CUDA, `counter`'s buffer
holds the inputs' sum, 6, or twice it, 12, over the axis of two, and its scale is one. -/
def checkNestedBufferEffects : IO Unit := do
  let words (count : Float) := #[count.toBits, (1 : Float).toBits]
  for cuda in [false, true] do
    let models : List (String × IO (Array UInt64) × Array UInt64) :=
      [("residual", stateAfterStep cuda (nn.residual (nn.Sequential.fromLayer counter)), words 6),
        ("adaptLeadingShape", stateAfterStep cuda (nn.Sequential.fromLayer
          (nn.Layer.adaptLeadingShape [1] (σ := .scalar) (τ := .scalar) counter)), words 6),
        ("mapLeading", stateAfterStep cuda (nn.mapLeading [2] (nn.Sequential.fromLayer counter)),
          words 12)]
    for (name, run, expected) in models do
      let state ← run
      unless state == expected do
        throw <| IO.userError s!"nested buffer update ({name}, cuda {cuda}): the state words \
          {state} are not {expected}"

/-- Whether `action` fails with the injected failure. -/
def injected (action : IO Unit) : IO Bool := do
  try
    action
    pure false
  catch error => pure (error.toString.contains "injected failure")

/-- Two `counter`s in a row trained with SGD in steps of `size` samples, sample `k` of step `t`
having input `t * size + k + 1` and target zero: a first step, then, when `fail`, a try of the
second step whose last sample fails in the second layer's buffer update, after every earlier
buffer update of the step has written its buffer; then the second step. Returns the bit patterns
of the state after the first step, after the try and after the second step. -/
def trainFailing (cuda replay fail : Bool) (size : ℕ) :
    IO (Array UInt64 × Array UInt64 × Array UInt64) := do
  let session ← (Trainer.create (nn.Sequential.cons counter (nn.Sequential.fromLayer counter))
    { backend := .maintained (if cuda then .cuda else .cpu), seed := 3, deterministic := true
      objective := .mse, optimizer := optim.sgd { lr := 0.01 }, replay }).open
  let samples (t : ℕ) : Array (Sample.Supervised Float [1] [1]) :=
    (Array.range size).map fun k =>
      { input := Tensor.full _ (t * size + k + 1).toFloat, target := Tensor.full _ 0 }
  session.step (batch := true) (samples 0)
  let first := (← session.state).bits
  if fail then
    failAt.set (some (2 * size - 1))
    let failed ← injected <| session.step (batch := true) (samples 1)
    failAt.set none
    unless failed do
      throw <| IO.userError s!"failed step (cuda {cuda}, replay {replay}, {size} samples): the \
        injected failure did not reach the caller"
  let tried := (← session.state).bits
  session.step (batch := true) (samples 1)
  pure (first, tried, (← session.state).bits)

/-- A step that fails in a forward, after earlier forwards of the step have updated buffers, leaves
the buffers and the parameters as they were before it, on the host and on CUDA, with replays off
and on, for a batch of three samples and for one: the next step gives the bits of a run without
the failure. -/
def checkFailedStep : IO Unit := do
  for (cuda, replay) in [(false, false), (true, false), (true, true)] do
    for size in [3, 1] do
      let (_, _, reference) ← trainFailing cuda replay false size
      let (first, tried, final) ← trainFailing cuda replay true size
      unless tried == first do
        throw <| IO.userError s!"failed step (cuda {cuda}, replay {replay}, {size} samples): the \
          state after the failure is not the state before the step"
      unless final == reference do
        throw <| IO.userError s!"failed step (cuda {cuda}, replay {replay}, {size} samples): the \
          step after the failure differs from the same step without it"

/-- Whether the next step of `failingAfterUpdate` fails after its update. -/
initialize failAfterUpdate : IO.Ref Bool ← IO.mkRef false

/-- The trainer's own step, failing after its update and its loss when `failAfterUpdate` asks. -/
def failingAfterUpdate : ScalarTrainer.BatchStep :=
  .stateless fun context batch base wantLoss => do
    let loss ← ScalarTrainer.step context batch base wantLoss
    if ← failAfterUpdate.get then
      failAfterUpdate.set false
      throw <| IO.userError "injected failure"
    pure loss

/-- A CUDA step of `counter` with Adam that fails after its update, on one sample, changes nothing:
the run checkpoint after the failure, which holds the parameter, the buffer, Adam's moments and
step count, the random counter and the number of steps, is the one before it, so no buffer put back
was released (a released buffer reads back empty), and the next step gives the bits of a run
without the failure. -/
def checkFailedUpdate : IO Unit := do
  let run (fail : Bool) : IO (ByteArray × ByteArray × Array UInt64) := do
    let session ← (Trainer.create (nn.Sequential.fromLayer counter)
      { backend := .maintained .cuda, seed := 3, deterministic := true
        objective := .mse, optimizer := optim.adam { lr := 0.01 } }).open
      (step := failingAfterUpdate)
    let sample (t : ℕ) : Sample.Supervised Float [1] [1] :=
      { input := Tensor.full _ (t + 1).toFloat, target := Tensor.full _ 0 }
    session.step (sample 0)
    let before ← session.encodeRun
    if fail then
      failAfterUpdate.set true
      let failed ← injected <| session.step (sample 1)
      failAfterUpdate.set false
      unless failed do
        throw <| IO.userError "failed update: the injected failure did not reach the caller"
    let after ← session.encodeRun
    session.step (sample 1)
    pure (before, after, (← session.state).bits)
  let (_, _, reference) ← run false
  let (before, after, final) ← run true
  unless after.data == before.data do
    throw <| IO.userError "failed update: the run checkpoint after the failure is not the one \
      before the step"
  unless final == reference do
    throw <| IO.userError "failed update: the step after the failure differs from the same step \
      without it"

/-! ## Optimizer state after a failed step -/

/-- The number of entries of the host tensors whose conversion from the device is to fail, and how
many conversions of that size pass first. `none` injects nothing. -/
initialize fault : IO.Ref (Option (ℕ × ℕ)) ← IO.mkRef none

/-- The scalar whose conversion to a native `Float` (`TensorTransfer.toFloat`) is to fail once.
`none` injects nothing. -/
initialize scalarFault : IO.Ref (Option Float) ← IO.mkRef none

namespace Faulty

/-- `Float`'s transfer. -/
@[instance_reducible] def standard : TensorTransfer Float := inferInstance

/-- `Float`'s transfer, whose `ofFloatTensor` throws once when `fault` asks, and whose `toFloat`
throws once at the scalar `scalarFault` names. The checks that inject a failure open this
namespace, so that the optimizer steps they call convert through it. -/
scoped instance (priority := 2000) transfer : TensorTransfer Float :=
  { standard with
    ofFloatTensor := fun {s} tensor => do
      if let some (size, pass) ← fault.get then
        if s.size == size then
          if pass == 0 then
            fault.set none
            throw <| IO.userError "injected failure"
          fault.set (some (size, pass - 1))
      standard.ofFloatTensor tensor
    toFloat := fun x => do
      if let some target ← scalarFault.get then
        if x.toBits == target.toBits then
          scalarFault.set none
          throw <| IO.userError "injected failure"
      standard.toFloat x }

end Faulty

/-- A matrix parameter filled with `value`. -/
def parameter (m n : ℕ) (value : Float) : IO (Param Float [m, n]) :=
  Param.create (Tensor.full [m, n] value)

/-- The bit patterns of a parameter's current value. -/
def words {m n : ℕ} (parameter : Param Float [m, n]) : IO (Array UInt64) := do
  Param.syncToHost parameter
  pure (Tensor.foldl (fun words x => words.push x.toBits) #[] (← Param.getHostValue parameter))

/-- Record both parameters on a fresh tape and run `step` on uniform gradients for them, by leaf
id. -/
def withGradients {m n p q : ℕ} (session : Session Float) (first : Param Float [m, n])
    (second : Param Float [p, q]) (step : ℕ → ℕ → LibTorch.Tape.SparseGradMap → IO Unit) :
    IO Unit := do
  session.resetTape
  let a ← session.use first
  let b ← session.use second
  let gradients : LibTorch.Tape.SparseGradMap := Std.HashMap.emptyWithCapacity
    |>.insert a.id { shape := [m, n], buffer := ←
                                        Buffer.randIO (m * n).toUInt32 21 .float64 }
    |>.insert b.id { shape := [p, q], buffer := ←
                                        Buffer.randIO (p * q).toUInt32 22 .float64 }
  try
    Session.withSparseGrads gradients (step a.id b.id)
  finally
    session.resetTape

open Faulty in
/-- A CUDA Muon step that fails at its second parameter, when the scale `√(max 1 (3 / 2))` of that
`3 × 2` parameter's direction is converted for the device, after its direction is computed, leaves
the first parameter updated with its momentum buffer stored, and the second parameter without an
update and without a buffer. The next step succeeds for both. -/
def checkMuonFailure : IO Unit := do
  let first ← parameter 2 3 1
  let second ← parameter 3 2 2
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : Session.CUDAMuonState)
  let config : optim.Muon.NewtonSchulz.Config Float := optim.Muon.NewtonSchulz.tunedQuintic
  let step (check : ℕ → ℕ → IO Unit) : IO Unit :=
    withGradients session first second fun a b gradients => do
      try
        Session.muonStepCUDA session state 0.05 0.9 true config gradients
      finally
        check a b
  let before := (← words first, ← words second)
  -- The aspect scale of the second parameter; the first's is `1`.
  scalarFault.set (some (Float.sqrt 1.5))
  let failed ← injected <| step fun a b => do
    let buffers ← state.get
    unless buffers.contains a && !buffers.contains b do
      throw <| IO.userError "Muon: after a failure at the second parameter, the momentum buffers \
        are not those of the first parameter alone"
  scalarFault.set none
  unless failed do
    throw <| IO.userError "Muon: the injected failure did not reach the caller"
  unless (← words first) != before.1 && (← words second) == before.2 do
    throw <| IO.userError "Muon: after a failure at the second parameter, the first is not \
      updated or the second is"
  step fun a b => do
    let buffers ← state.get
    unless buffers.contains a && buffers.contains b do
      throw <| IO.userError "Muon: the step after a failure left a parameter without a buffer"
  if (← words second) == before.2 then
    throw <| IO.userError "Muon: the step after a failure did not update the second parameter"

open Faulty in
/-- A CUDA SOAP step that fails at its second parameter, when the first bias-correction power of
that parameter's step is converted, leaves the first parameter updated with its state advanced, and
the second parameter with its old value and state. The next step succeeds for both. -/
def checkSOAPFailure : IO Unit := do
  let first ← parameter 2 3 1
  let second ← parameter 4 5 2
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : Session.CUDASOAPState)
  let counts (a b : ℕ) : IO (Option ℕ × Option ℕ) := do
    let states ← state.get
    pure ((states.get? a).map (·.stepCount), (states.get? b).map (·.stepCount))
  let step (check : ℕ → ℕ → IO Unit) : IO Unit :=
    withGradients session first second fun a b gradients => do
      try
        Session.soapStepCUDA session state 0.05 0.9 0.999 1e-8 0 0.95 1 gradients
      finally
        check a b
  let before := (← words first, ← words second)
  -- The first step records the statistics and the bases and leaves the parameters alone.
  step fun a b => do
    unless (← counts a b) == (some 0, some 0) do
      throw <| IO.userError s!"SOAP: the first step left step counts {← counts a b}"
  unless (← words first) == before.1 && (← words second) == before.2 do
    throw <| IO.userError "SOAP: the first step changed a parameter"
  -- Each parameter's step converts its two bias-correction powers: the first parameter's pass,
  -- the second parameter's first fails.
  fault.set (some (1, 2))
  let failed ← injected <| step fun a b => do
    unless (← counts a b) == (some 1, some 0) do
      throw <| IO.userError <| "SOAP: after a failure at the second parameter the step counts " ++
        s!"are {← counts a b}, not one for the first parameter and zero for the second"
  fault.set none
  unless failed do
    throw <| IO.userError "SOAP: the injected failure did not reach the caller"
  unless (← words first) != before.1 && (← words second) == before.2 do
    throw <| IO.userError "SOAP: after a failure at the second parameter, the first is not \
      updated or the second is"
  step fun a b => do
    unless (← counts a b) == (some 2, some 1) do
      throw <| IO.userError s!"SOAP: the step after a failure left step counts {← counts a b}"
  if (← words second) == before.2 then
    throw <| IO.userError "SOAP: the step after a failure did not update the second parameter"

/-! ## The kernels a trainer runs -/

/-- Muon's CUDA kernel is chosen from the optimizer state: it uses the Newton-Schulz iteration
recorded in every parameter's state. There is no CUDA kernel when two states record different
iterations or one state has a caller-supplied backend; the update then runs on the host, each
parameter with its own iteration. For the initialized state, the kernel (`nativeAt?`) exists when
the backend gives a Newton-Schulz iteration at every parameter shape, and uses that iteration. -/
def checkMuonKernel : IO Unit := do
  let optimizer := optim.Optimizer.muon (α := Float) (paramShapes := [[2, 3], [3]])
    { lr := 0.02, momentum := 0.95 }
  let one (s : Shape) (backend : optim.Muon.Backend Float s) : optim.Muon.State Float s :=
    { toState := optim.MomentumSGD.init 0.02 0.95 (Tensor.zeros s), nesterov := true, backend }
  let iteration (steps : ℕ) {s : Shape} : optim.Muon.Backend Float s :=
    .newtonSchulz (optim.Muon.NewtonSchulz.tunedQuintic steps)
  let kernel (first : optim.Muon.Backend Float [2, 3]) (second : optim.Muon.Backend Float [3]) :
      Option ℕ :=
    match optimizer.native? (.cons (one [2, 3] first) (.cons (one [3] second) .nil)) with
    | some (.muon _ _ _ config) => some config.steps
    | _ => none
  let custom {s : Shape} : optim.Muon.Backend Float s := .custom .id
  unless kernel (iteration 5) (iteration 5) == some 5 &&
      kernel (iteration 3) (iteration 3) == some 3 &&
      kernel (iteration 5) (iteration 3) == none && kernel (iteration 5) custom == none &&
      kernel custom custom == none do
    throw <| IO.userError <| "Muon: the CUDA kernel is not the iteration of the state: " ++
      s!"{kernel (iteration 5) (iteration 5)}, {kernel (iteration 3) (iteration 3)}, " ++
      s!"{kernel (iteration 5) (iteration 3)}, {kernel (iteration 5) custom}, " ++
      s!"{kernel custom custom}"
  let initial (orthogonalizer : {s : Shape} → optim.Muon.Backend Float s) : IO (Option ℕ) := do
    let some kernelAt := (optim.Optimizer.muon (α := Float) (paramShapes := [[2, 3], [3]])
        { lr := 0.02, momentum := 0.95 } (orthogonalizer := orthogonalizer)).nativeAt?
      | pure none
    match (← kernelAt) 0.02 with
    | .muon _ _ _ config => pure (some config.steps)
    | _ => pure none
  let matrixOnly {s : Shape} : optim.Muon.Backend Float s :=
    match s with
    | .dim _ (.dim _ .scalar) => iteration 4
    | _ => custom
  let initialKernels := (← initial (iteration 4), ← initial matrixOnly, ← initial custom)
  unless initialKernels == (some 4, none, none) do
    throw <| IO.userError <|
      s!"Muon: the initialized state's kernel is not its backends' iteration: {initialKernels}"

/-- The SGD rule and the Adam kernel apply one learning rate to every parameter: each takes the
rate recorded in every parameter's state. There is no device update when two states record
different rates; the update then runs on the host, each parameter with its own rate. -/
def checkLearningRateKernel : IO Unit := do
  let sgd := optim.Optimizer.sgd (α := Float) (paramShapes := [[2, 3], [3]]) { lr := 0.1 }
  let sgdState (s : Shape) (lr : Float) : optim.SGD.State Float s :=
    optim.SGD.init lr (Tensor.zeros s)
  let sgdKernel (a b : Float) : Option Float :=
    match sgd.native? (.cons (sgdState [2, 3] a) (.cons (sgdState [3] b) .nil)) with
    | some (.entrywise rule) => some rule.lr
    | _ => none
  unless sgdKernel 0.1 0.1 == some 0.1 && sgdKernel 0.5 0.5 == some 0.5 &&
      sgdKernel 0.1 0.5 == none do
    throw <| IO.userError <| "SGD: the CUDA kernel is not the learning rate of the states: " ++
      s!"{sgdKernel 0.1 0.1}, {sgdKernel 0.5 0.5}, {sgdKernel 0.1 0.5}"
  let adam := optim.Optimizer.adam (α := Float) (paramShapes := [[2, 3], [3]])
    { lr := 0.01, betas := (0.9, 0.999), eps := 1e-8 }
  let adamState (s : Shape) (lr : Float) : optim.Adam.State Float s :=
    optim.Adam.init lr 0.9 0.999 1e-8 (Tensor.zeros s)
  let adamKernel (a b : Float) : Option Float :=
    match adam.native? (.cons (adamState [2, 3] a) (.cons (adamState [3] b) .nil)) with
    | some (.adam rate _ _ _ none) => some rate
    | _ => none
  unless adamKernel 0.01 0.01 == some 0.01 && adamKernel 0.5 0.5 == some 0.5 &&
      adamKernel 0.01 0.5 == none do
    throw <| IO.userError <| "Adam: the CUDA kernel is not the learning rate of the states: " ++
      s!"{adamKernel 0.01 0.01}, {adamKernel 0.5 0.5}, {adamKernel 0.01 0.5}"

/-- Three steps of the trainer `Steps.mlp` with the reproducible product or cuBLAS; before
the second step `between` runs. -/
def trainWith (reproducibleMatmul : Bool) (between : IO Unit := pure ()) :
    IO (Array UInt64) := do
  let session ← (Trainer.create Steps.mlp
    { backend := .maintained .cuda, seed := 3, deterministic := true, reproducibleMatmul
      optimizer := optim.adam { lr := 0.01 } }).open
  session.step (batch := true) (Steps.batch 0)
  between
  for b in [1, 2] do
    session.step (batch := true) (Steps.batch b)
  pure ((← session.state).bits)

/-- A trainer keeps its matrix-product kernel when a trainer with the other kernel opens and steps
between two of its steps: its parameters have the bits of the same run alone, for the
reproducible product and for cuBLAS. -/
def checkKernelSelection : IO Unit := do
  let mut alone := #[]
  for reproducible in [true, false] do
    let reference ← trainWith reproducible
    alone := alone.push reference
    let interleaved ← trainWith reproducible (discard <| trainWith (!reproducible))
    unless interleaved == reference do
      throw <| IO.userError <| s!"a trainer with reproducibleMatmul := {reproducible} changed " ++
        "its results when a trainer with the other kernel ran between its steps"
  if alone[0]! == alone[1]! then
    IO.println "  kernel selection: both kernels give the same words here, so the check is weak"

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA step state ==="
  checkBufferUpdates
  checkBufferOnlyWrites
  checkNestedBufferEffects
  checkFailedStep
  checkFailedUpdate
  checkMuonKernel
  checkLearningRateKernel
  checkMuonFailure
  checkSOAPFailure
  checkKernelSelection
  IO.println "  buffer updates per sample, of buffers only and in composites, state after a \
    failed step, kernel choice: ok"

end TorchLeanTest.CUDA.StepState

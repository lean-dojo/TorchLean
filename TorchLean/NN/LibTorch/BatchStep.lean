/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.ScalarTrainer
public import TorchLean.NN.ScalarTrainer.Recording
public import TorchLean.CUDA.LibTorch.Replay
public import TorchLean.NN.Profiler.LibTorch

/-!
# The CUDA batch step

One training step of the eager trainer on a batch on CUDA, for any optimizer (`step`), and the parts
it is made of, so that another step can be written from them and given to the trainer
(`BatchStep`). The eager trainer (`TorchLean.NN.ScalarTrainer.Eager`) runs it when its session runs
on CUDA; it is made of the LibTorch buffers, tape and replay.

1. Every sample is recorded on a fresh tape and differentiated, in batch order. Sample `k` draws
   its random tensors from stream `k` of the step (`Random.streamOf`). A buffer update of its
   forward (`Ops.updateBuffers?`, such as BatchNorm's running statistics) runs during that
   forward, as on the host, so the next sample reads the updated buffers. With mixed precision the
   sample is computed in the compute format and its gradients are converted to the master format.
2. The samples' gradients, and their losses when the caller reads them, are merged in sample order
   into a running mean, which never forms the larger unnormalized sum.
3. The caller's update is applied once to the mean gradient.

A step that fails, in a forward, in the update or after it, puts the trainer back as it was: the
trainer saves its parameters, buffers, random counter, update path and optimizer history, and
whether a forward has handed a buffer update to a sink in a region, before the step, the buffers of
the parameters of each `StepContext.record` and the flag and random counter of its session before
that forward, and the parameters and history of each `StepContext.updateOn` before that update, and
puts them back (`ScalarTrainer.saveStep`). What it saves during a step is kept until the next save,
so a save around the step puts it back too, as when the loss of a session step cannot be read
(`Trainer.Stepper.save`). No tensor is copied, since the forwards and the updates replace values
and neither write into nor release them. The rest of the step's own state, and the replays the
trainer keeps, stay as the step left them. What a failed step does to the replays changes what
`Replays.stats` counts, the device memory they hold and whether a later step replays or records.
That changes no value as long as each captured kernel computes inside the graph what it computes
launched alone, the condition under which a replay reproduces the bits of its calls run one at a
time (`LibTorch.Replay`). The CUDA tests check this for their own steps, with
`Session.Config.deterministic`, on the build they run on; it is tested, not proved. A later
step that replays where it would have recorded runs its forward and loss twice when its guards do
not come out as recorded (Effects, below), so their host effects must be ones that may repeat.

## Replay

With `Session.Config.replay`, off by default, the native calls of steps 1 and 2 run in a replay
region (`LibTorch.Replay`): after the first step of a batch size they run as CUDA graphs.

* Effects. A replayed region whose guards did not come out as recorded is discarded and the samples
  are recorded again one by one, so the Lean code of the forward and the loss runs twice in such a
  step. A buffer update (`Ops.updateBuffers?`, such as BatchNorm's running statistics) runs inside
  the region with the forward, its operators calls of the region, and each sample reads the
  buffers the sample before it wrote. Each write is noted (`Session.regionWrites`): when the
  region's results stand, every written buffer is replaced by a clone made after the region, so no
  parameter holds a buffer of the replay; when the region is discarded or fails, the writes are
  undone before the samples run again, so each buffer is updated once per sample
  (`Session.endRegionWrites`). An update handed to a sink (`Session.bufferSink`) fails in a region
  before it reads or writes anything (`Session.noteBufferUpdate`), the step is recorded again
  without a region, and the trainer opens no region from then on. Any other host effect of a
  forward, a loss or a buffer update program (its `IO` lift) can repeat in a step whose region is
  discarded.
* Resources. A replay holds its graphs and the device memory of their values, about the memory of
  one step, until it is dropped (`Replay.Stats.deviceBytes`). The trainer keeps the replays of the
  `Replays.capacity` keys used last, a key being a batch size, whether the losses are read and
  which samples' value inputs come in binary64 (`ScalarTrainer.Inputs`), and drops them all once a
  forward has updated buffers. With `Session.Config.replayBytes?` it also drops, after each step,
  the replays used longest ago while those it keeps hold more device memory than that, but never
  the replay of the step just run. `Replays.stats` returns the counts and bytes
  of those it keeps.

## Profiling

`step` runs its parts in profiler phases (`Profiler.stage`): `upload`, `gradient` (each sample's
`backward` inside it, after the trainer's `forward`), `update` and `readLoss`. A replay region is a
span of kind `region` named `replay` inside `gradient`, carrying the process's graph launches and
misses while it ran (`replayMeter`), and the spans inside it the tag `replay=inside`. The step's
span gets the tag `replay` from the replay's counts (`replayState`): `recording`, `replayed`,
`diverged`, or `eager` when the trainer keeps replays but none opened. The counts are read only
while the thread records.

## Writing another step

The trainer calls its step with a `StepContext`: its session and parameters, the recording of one
sample's loss, and its own update and cleanup. `step` is the trainer's default
(`BatchStep.standard`). A step of one's own computes a mean gradient keyed as `sampleGradient`
keys it, from `sampleGradient`, `Mean.push` and `mergeGradients` (or `batchGradient` for several
samples in order), finishing each value before the next sample (`now`), and hands it to
`StepContext.update`; it is selected with the `step` argument of
`ScalarTrainer.eager` and of the constructors above it, up to `Trainer.open`. When the step fails,
the trainer puts back what it saved before the step and what `StepContext.record` and
`StepContext.updateOn` changed, and leaves the rest of the step's own state as the step left it: a
step whose own state reaches its next update puts that state back itself when it fails.

A `BatchStep` is more than its function:

* What the step keeps from one batch to the next is its `State`, made once by `init` when the
  trainer is built: sessions and parameters of its own, counters, caches.
  `BatchStep.stateless` makes a step without any.
* A step that keeps parameters of its own updates them with `StepContext.updateOn`: the
  trainer's optimizer, when it updates on the device (`StepContext.optimizer?`), on another
  session's leaves, with a history of the step's or the trainer's own (`StepContext.history`).
* `settings` lists the step's settings that the bits of a run depend on. Run checkpoints compare
  it with the trainer's settings (`Trainer.RunCheckpoint.settings`).
* `checkpoint` runs before the trainer's optimizer state is saved or loaded, and fails for a
  step whose state those files would not hold.
* `reset` runs when the trainer starts a fresh optimizer history, and drops the step's own.
-/

public section

namespace TorchLean.ScalarTrainer

open TorchLean TorchLean.Tensor TorchLean.LibTorch

variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ]
  [TorchLean.Context α] [TensorTransfer α]
  {paramShapes inputShapes dataInputShapes : List Shape}

end TorchLean.ScalarTrainer

namespace TorchLean.LibTorch
open TorchLean
variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ]
  [TorchLean.Context α] [TensorTransfer α]
  {paramShapes inputShapes dataInputShapes : List Shape}

/-- Finish computing `x` now. Buffer operations are pure functions, so a value must be finished,
by passing it to an action, before the buffers it reads are released: a sample's gradients, for
example, before the next sample resets the tape that owns what they were computed from. -/
@[expose, noinline] def force {β : Type} (x : β) : IO β := pure x

end TorchLean.LibTorch

namespace TorchLean.ScalarTrainer
open TorchLean TorchLean.Tensor TorchLean.LibTorch
variable {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ]
  [TorchLean.Context α] [TensorTransfer α]
  {paramShapes inputShapes dataInputShapes : List Shape}

/-- Merge two gradient means key by key with the running-mean kernel: each result is
`a + w * (b - a)` as `Buffer.meanUpdates` computes it, all keys in one call, together with the
pairs of `more` (a mean and a sample each), whose results come second. A key missing on one side is
a parameter those samples did not reach, so its gradient there is zero. All the buffers must be
on one device. -/
def mergeGradients (a b : LibTorch.Tape.SparseGradMap) (w : Float)
    (more : Array (Buffer × Buffer) := #[]) : LibTorch.Tape.SparseGradMap × Array Buffer :=
  let zero (x : SomeBuffer) : SomeBuffer := { x with buffer := Buffer.zerosLike x.buffer }
  let pairs := b.fold (fun acc id gradient => match a.get? id with
    | some old => acc.push (id, old, gradient)
    | none => acc.push (id, zero gradient, gradient)) #[]
  let pairs := a.fold (fun acc id old =>
    if b.contains id then acc else acc.push (id, old, zero old)) pairs
  let means := Buffer.meanUpdates (pairs.map (·.2.1.buffer) ++ more.map (·.1))
    (pairs.map (·.2.2.buffer) ++ more.map (·.2)) w
  ((pairs.zip means).foldl
      (fun acc ((id, old, _), mean) => acc.insert id { old with buffer := mean })
    a, means.extract pairs.size means.size)

/-- The mean of the gradients of some samples of a batch, and their mean loss when the caller
reads it. -/
structure BatchMean where
  /-- Gradient means by parameter leaf. -/
  gradients : LibTorch.Tape.SparseGradMap
  /-- The mean loss, when the caller reads it. -/
  loss : Option Buffer

/-- The mean over `count + 1` samples from the mean over the first `count`, at least one, and the
next sample: the mean updated by the sample with weight `1 / (count + 1)` (`mergeGradients`), the
loss in the same `Buffer.meanUpdates`. Means never form an unnormalized sum, which could
overflow. -/
def BatchMean.push (mean : BatchMean) (count : ℕ) (sample : BatchMean) : BatchMean :=
  let w := (1 : ℕ).toFloat / (count + 1).toFloat
  match mean.loss, sample.loss with
  | some x, some y =>
    let (gradients, losses) := mergeGradients mean.gradients sample.gradients w #[(x, y)]
    { gradients, loss := losses[0]? }
  | _, _ => { gradients := (mergeGradients mean.gradients sample.gradients w).1, loss := none }

/-- The gradient of one sample, a mean over one sample, and when `readLoss` is set its loss.
`record` records the sample's loss on a fresh tape of `session`, which is reset afterwards, and
the sample's random tensors come from `stream` (`Session.randomStream`).

With mixed precision the sample is recorded in the compute dtype
(`Session.Config.computeDType?`), and its gradients and loss are converted to the master dtype,
exactly, before they leave the sample. With a loss scale the seed is multiplied by it and the
converted gradients divided by it.

The gradients are keyed by the leaves of the recording, the parameters in order when `record`
uses them first, and they and the loss are buffers on the device of the session's parameters. -/
def sampleGradient (session : Session α)
    (record : ScalarTrainer.Inputs α inputShapes → TorchLean.TensorPack δ dataInputShapes →
      IO (TensorRef α []))
    (inputs : ScalarTrainer.Inputs α inputShapes)
    (dataInputs : TorchLean.TensorPack δ dataInputShapes) (stream : ℕ)
    (readLoss : Bool) : IO BatchMean := do
  session.randomStream.set (some (stream, 0))
  tryFinally
    (do
      let lossRef ← record inputs dataInputs
      let master ← TensorTransfer.dtype (α := α)
      let loss ← if readLoss then do
          let sampleLoss ← IO.ofExcept <|
            LibTorch.Tape.requireValue (← session.cudaTape) lossRef.id []
          some <$> LibTorch.force (Buffer.copy (Buffer.cast sampleLoss master))
        else pure none
      let lossScale := session.options.lossScale
      let grads ← Profiler.stage .phase "backward" true <|
        Session.paramGradsCUDA (α := α) session lossRef
        (scale := lossScale)
      let grads ← if session.options.computeDType?.isNone && lossScale == 1 then pure grads
        else LibTorch.force <| grads.map fun _ gradient =>
          let up := Buffer.cast gradient.buffer master
          { gradient with buffer := if lossScale == 1 then up else up.scale (1 / lossScale) }
      pure { gradients := grads, loss })
    (do
      session.randomStream.set none
      session.resetTape)

/-- The mean gradient of a nonempty batch, and its mean loss when `readLoss` is set: the samples'
results (`sampleGradient`) merged in sample order (`Mean.push`). Sample `k` draws from stream
`Random.streamOf streamBase k`. -/
def batchGradient (session : Session α)
    (record : ScalarTrainer.Inputs α inputShapes → TorchLean.TensorPack δ dataInputShapes →
      IO (TensorRef α []))
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (readLoss : Bool) : IO BatchMean := do
  let mut mean : BatchMean := { gradients := {}, loss := none }
  for h : k in [0:batch.size] do
    let sample ← sampleGradient session record batch[k].1 batch[k].2
      (Random.streamOf streamBase k) readLoss
    mean ← if k = 0 then pure sample else LibTorch.force (mean.push k sample)
  pure mean

/-- Give every parameter its device mirror, uploading any that has none yet, so that a region that
follows reads the parameters as buffers made outside it, as it does after every update. A mirror
is made on the device selected when this runs. -/
def uploadParameters : {ss : List Shape} → ParamList α ss → IO Unit
  | [], .nil => pure ()
  | _ :: _, .cons parameter rest => do
    discard <| Param.getCUDAValue parameter
    uploadParameters rest

/-- The replays of a trainer's steps (`LibTorch.Replay`), by batch size, whether the samples
read their losses and which samples' value inputs come in binary64 (`ScalarTrainer.Inputs`), since
the native calls of a step depend on all three (a binary64 input is uploaded by another native
call); the key used last comes last. At most `Replays.capacity` are kept, and with a bound on their
device memory, after each step only as many as it allows. -/
structure Replays where
  private mk ::
  private cells : IO.Ref (Array ((ℕ × Bool × Array Bool) × LibTorch.Replay))
  private bytes? : Option ℕ

/-- The number of replays a trainer keeps: enough for the full and the last batch size of an
epoch, each with and without the loss read, for value inputs in one form. A replay of another key
replaces the one used longest ago, whose graphs and device memory are freed. -/
def Replays.capacity : ℕ := 4

/-- No replays yet, to be kept within `bytes?` bytes of device memory together after each step
(`Session.Config.replayBytes?`). -/
def Replays.create (bytes? : Option ℕ := none) : IO Replays :=
  return ⟨← IO.mkRef #[], bytes?⟩

/-- The replay of a step on `n` samples that read their losses when `readLoss` and whose value
inputs come in binary64 where `binary64` is set, sample by sample, made on first use and moved to
the end of the list; the first of the list is dropped to make room. -/
private def Replays.get (replays : Replays) (n : ℕ) (readLoss : Bool) (binary64 : Array Bool) :
    IO LibTorch.Replay := do
  let key := (n, readLoss, binary64)
  let kept ← replays.cells.get
  let replay ← match kept.find? (·.1 == key) with
    | some (_, replay) => pure replay
    | none => LibTorch.Replay.new
  let others := kept.filter (·.1 != key)
  replays.cells.set ((others.extract (others.size + 1 - Replays.capacity) others.size).push
    (key, replay))
  pure replay

/-- Drop the replays used longest ago while those kept hold more device memory together
(`LibTorch.Replay.Stats.deviceBytes`) than the bound, if there is one, keeping the one used last
whatever its size. -/
private def Replays.fit (replays : Replays) : IO Unit := do
  let some bound := replays.bytes? | return
  let kept ← replays.cells.get
  let sizes ← kept.mapM fun (_, replay) => return (← replay.stats).deviceBytes
  let (drop, _) := sizes.pop.foldl (init := (0, sizes.foldl (· + ·) 0)) fun (drop, total) size =>
    if total > bound then (drop + 1, total - size) else (drop, total)
  replays.cells.set (kept.extract drop kept.size)

/-- The counts of the replays kept (`LibTorch.Replay.stats`), each with its batch size and whether
its samples read their losses, the replay used last coming last. Replays of one batch size and
loss setting whose samples' value inputs come in other forms are listed under the same pair. -/
def Replays.stats (replays : Replays) : IO (Array ((ℕ × Bool) × LibTorch.Replay.Stats)) := do
  (← replays.cells.get).mapM fun ((n, readLoss, _), replay) =>
    return ((n, readLoss), ← replay.stats)

/-- The context that the eager CUDA trainer passes to the function that runs one of its batch
steps (`BatchStep`). -/
structure StepContext (α δ : Type) [TorchLean.Storage α] [TorchLean.Storage δ]
    (paramShapes inputShapes dataInputShapes : List Shape) where
  /-- The trainer's session, which owns the tape its updates read. -/
  session : Session α
  /-- The trainer's parameters. -/
  parameters : ParamList α paramShapes
  /-- Record one sample's loss on a fresh tape of the given session, with the given parameters as
  its first leaves and the sample's value inputs, in `α` or in binary64 (`ScalarTrainer.Inputs`),
  after them: the trainer's loss program. The trainer itself records with `session` and
  `parameters`; a step may record on a session of its own with parameters of the same shapes. When
  the step fails, the trainer puts back the buffers of the parameters, and the random counter of
  the session and whether a forward has updated its buffers, as they were before this recording. -/
  record : Session α → ParamList α paramShapes → ScalarTrainer.Inputs α inputShapes →
    TorchLean.TensorPack δ dataInputShapes → IO (TensorRef α [])
  /-- Fail if the update of this step would mix optimizer histories kept on the host and on the
  device. A step runs it before anything else. -/
  check : IO Unit
  /-- Apply the step's optimizer update once, to the mean gradient of the batch keyed as
  `sampleGradient` keys the gradients of a recording with `session` and `parameters`, in buffers
  on the device of the parameters. -/
  update : LibTorch.Tape.SparseGradMap → IO Unit
  /-- This step's optimizer update on parameters other than the trainer's: applied to the
  parameter leaves of the given session's current recording, which the caller records with
  `Session.use p (compute := false)`, with gradients keyed by those leaves and in buffers on their
  device, and with the optimizer history in the given state. The history is keyed by the first
  leaf of each parameter, so the caller records the leaves in the same order at every step. It is
  the trainer's update when that is a device update (`optim.Native`: an entrywise rule, Adam,
  AdamW, Muon or SOAP), which every library optimizer has; for an optimizer that updates on the
  host, and for a caller's own device update (`ScalarTrainer.Update.device`), it fails and says
  so. When the step fails, the trainer puts the session's parameters and the history back as they
  were before this update. -/
  updateOn : Session α → Session.OptimizerState → LibTorch.Tape.SparseGradMap → IO Unit
  /-- The trainer's own optimizer history: what `update` reads and writes, what a reset of the
  optimizer empties, and what the trainer's optimizer checkpoints and readbacks hold. A step that
  updates only with `updateOn` may keep the history of its parameters here, so that a reset
  reaches it, or in a `Session.OptimizerState` of its own, which its `BatchStep.reset` drops and
  its `BatchStep.checkpoint` puts here or rejects. -/
  history : Session.OptimizerState
  /-- The device update of this step's optimizer, with its settings for this step; `none` for an
  optimizer that updates on the host and for a caller's own device update. The entrywise rules,
  Adam and AdamW act entry by entry, so updating the parts of a parameter separately produces the
  bits of updating it whole; Muon and SOAP act on a parameter as a matrix. -/
  optimizer? : Option (optim.Native α)
  /-- Read a mean loss back to the host. -/
  readLoss : Buffer → IO (Tensor α [])
  /-- End the trainer's recording: reset its tape and collect released buffers. A step runs it
  last, also after a failure. -/
  finish : IO Unit
  /-- The trainer's replays, when its configuration asks for them (`Session.Config.replay`). -/
  replays? : Option Replays

/-- The replay state of a training step for the profiler's `replay` tag, from its replay's counts
`before` and `after` its region and whether the region's results stood: `diverged` when they did
not or a replayed region went on eagerly, `recording` when the region recorded, `replayed` when it
launched graphs, and `eager` when no region opened. -/
def replayState (before after : LibTorch.Replay.Stats) (stands : Bool) : String :=
  if !stands || before.divergences < after.divergences then "diverged"
  else if before.records < after.records then "recording"
  else if before.replays < after.replays then "replayed"
  else "eager"

/-- The profiler meter of a replay region: the graph launches, and the replayed regions whose
guards did not come out as recorded, of every replay in the process while the region ran
(`LibTorch.Replay.launches`, `LibTorch.Replay.misses`). -/
def replayMeter : Profiler.Meter where
  start := do
    let launches ← LibTorch.Replay.launches
    let misses ← LibTorch.Replay.misses
    pure { read := do
      return [(.replayLaunches, (← LibTorch.Replay.launches : Nat) - (launches : Int)),
        (.replayMisses, (← LibTorch.Replay.misses : Nat) - (misses : Int))] }

/--
One batch step of the CUDA trainer on a nonempty batch, the trainer's default
(`BatchStep.standard`). `context.check` runs first, then every parameter gets its device mirror.
The mean gradient of the batch is computed with sample `k` on stream
`Random.streamOf streamBase k`, `context.update` is applied once to it, `context.readLoss` converts
the mean loss when `wantLoss` asks for it, and `context.finish` ends the recording, also after a
failure.

With `context.replays?`, the mean gradient is computed in a replay region, unless a forward of the
session has updated buffers. When the region's results do not stand (`Replay.finish`), or a buffer
update stopped it, the mean gradient is computed again without a region; an error in the region
goes on unless the region's results did not stand either. The module docstring states what can
then run twice and what a replay holds.
-/
def step (context : StepContext α δ paramShapes inputShapes dataInputShapes)
    (batch : Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes))
    (streamBase : ℕ) (wantLoss : Bool) : IO (Option (Tensor α [])) := do
  if batch.isEmpty then
    throw <| IO.userError "torch: native optimizer batch must be nonempty"
  let session := context.session
  let replays? := context.replays?
  tryFinally
    (do
      context.check
      -- Before the region: a setting changed inside one stops its replay.
      session.options.selectKernel
      Profiler.stage .phase "upload" true (uploadParameters context.parameters)
      let eager := batchGradient session (context.record session context.parameters) batch
        streamBase wantLoss
      let replay? ← match replays? with
        | none => pure none
        | some replays =>
          if ← session.bufferUpdated.get then pure none
          else
            let binary64 := batch.map fun (inputs, _) => inputs matches .binary64 _
            some <$> replays.get batch.size wantLoss binary64
      let mean ← Profiler.stage .phase "gradient" true <| match replay? with
        | none => do
          if replays?.isSome then Profiler.annotate .step [(.replay, "eager")]
          eager
        | some replay => do
          session.replayed.set true
          session.regionWrites.set #[]
          let before ← if ← Profiler.recording then some <$> replay.stats else pure none
          let replayed ← tryCatch
            (Profiler.stage .region "replay" true (meter := replayMeter) do
              replay.begin
              let mean ← Profiler.within [(.replay, "inside")] eager
              let stands ← replay.finish
              session.replayed.set false
              -- The buffers the region wrote: copied out of the replay's buffers when its results
              -- stand, put back before the samples run again otherwise.
              session.endRegionWrites stands
              if let some before := before then
                Profiler.annotate .step [(.replay, replayState before (← replay.stats) stands)]
              pure (if stands then some mean else none))
            fun e => do
              session.replayed.set false
              let stands ← replay.cancel
              session.endRegionWrites false
              if stands && !(← session.bufferUpdated.get) then throw e
              pure none
          session.replayed.set false
          if ← session.bufferUpdated.get then
            -- A forward updates buffers: it is recorded without a region from now on.
            if let some replays := replays? then replays.cells.set #[]
            eager
          else match replayed with
            | some mean => pure mean
            | none => eager
      if let some replays := replays? then replays.fit
      Profiler.stage .phase "update" true (context.update mean.gradients)
      match mean.loss with
      | none => pure none
      | some total => some <$> Profiler.stage .phase "readLoss" true (context.readLoss total))
    (do
      session.replayed.set false
      session.regionWrites.set #[]
      context.finish)

/--
A batch step of the eager CUDA trainer, for every scalar type and signature: from the step's
state, the trainer's `StepContext`, a nonempty batch, the stream base of the step (sample `k`
draws its random tensors from stream `Random.streamOf streamBase k`) and whether the mean loss is
wanted, apply one optimizer update and return the mean loss when it was wanted.

`ScalarTrainer.eager` and the constructors above it take one, `BatchStep.standard` by default. A
step must run `context.check` first, apply one update to the mean gradient of the batch
(`context.update`, or `context.updateOn` for parameters it keeps itself), and run
`context.finish` last, also after a failure.
-/
structure BatchStep where
  /-- What the step keeps between batches, for each scalar type and signature. -/
  State : (α δ : Type) → [TorchLean.Storage α] → [TorchLean.Storage δ] →
    (paramShapes inputShapes dataInputShapes : List Shape) → Type
  /-- Make the state, from the trainer's session and parameters. `ScalarTrainer.eager` runs it
  once, when it builds a trainer on a CUDA session. -/
  init : ∀ {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
    [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape},
    Session α → ParamList α paramShapes →
    IO (State α δ paramShapes inputShapes dataInputShapes)
  /-- Run the step. -/
  run : ∀ {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
    [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape},
    State α δ paramShapes inputShapes dataInputShapes →
    StepContext α δ paramShapes inputShapes dataInputShapes →
    Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes) →
    (streamBase : ℕ) → (wantLoss : Bool) → IO (Option (Tensor α []))
  /-- The settings of this step that the bits of a run depend on, as text. A run checkpoint
  compares it, after the trainer's own settings (`Trainer.RunCheckpoint.settings`), so a run saved
  under one step does not continue under a step with other settings. -/
  settings : String := ""
  /-- Runs before the trainer saves, loads or reads back its optimizer state
  (`ScalarTrainer.checkpointBlocks`, `installRunBlocks` and `optimizerStateReader?`, so also in
  `Trainer.Session.saveRun`, `loadRun` and `forOptimizerValues`). A step that keeps that state in
  a form of its own, such as an optimizer history of parameters of its own, puts it into the
  trainer's form here or fails, and the save, load or readback fails with its error. It has no
  default, so a step with a state says what these files hold of it. -/
  checkpoint : ∀ {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ]
    {paramShapes inputShapes dataInputShapes : List Shape},
    State α δ paramShapes inputShapes dataInputShapes → IO Unit
  /-- Runs when the trainer starts a fresh optimizer history (`ScalarTrainer.resetOptimizerState`,
  so in `nn.ObjectiveModule.initOptimizer` and when `Trainer.open` binds its optimizer), before
  the trainer drops its own. A step that keeps an optimizer history of its own drops it here; a
  failure leaves the trainer's history as it was. It has no default. -/
  reset : ∀ {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ]
    {paramShapes inputShapes dataInputShapes : List Shape},
    State α δ paramShapes inputShapes dataInputShapes → IO Unit

/-- A step that keeps nothing between batches, from its function. -/
def BatchStep.stateless
    (run : ∀ {α δ : Type} [TorchLean.Storage α] [TorchLean.Storage δ] [TorchLean.Context α]
      [TensorTransfer α] {paramShapes inputShapes dataInputShapes : List Shape},
      StepContext α δ paramShapes inputShapes dataInputShapes →
      Array (ScalarTrainer.Inputs α inputShapes × TorchLean.TensorPack δ dataInputShapes) →
      (streamBase : ℕ) → (wantLoss : Bool) → IO (Option (Tensor α [])))
    (settings : String := "") : BatchStep where
  State := fun α δ [TorchLean.Storage α] [TorchLean.Storage δ] _ _ _ => Unit
  init := fun _ _ => pure ()
  run := fun _ => run
  settings := settings
  checkpoint := fun _ => pure ()
  reset := fun _ => pure ()

/-- The trainer's own step (`step`): the samples one after another on the trainer's session. -/
def BatchStep.standard : BatchStep := .stateless step

end TorchLean.ScalarTrainer

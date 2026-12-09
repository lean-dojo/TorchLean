/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Replay
public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.Harness.Process
public import TorchLeanTest.Harness
public import TorchLeanExamples.Models.Supervised.TwoGPUs

/-!
# Buffers on several CUDA devices

The check of `LibTorch.setThreadDevice` runs on every machine. With two devices visible, the
other checks run on both; with one they are skipped with a note. The checks that compare the bits
of one computation on the two devices need devices of the same compute capability
(`LibTorch.getDeviceCapability`) and are skipped with a note otherwise.

* Thread selection: `LibTorch.setThreadDevice` rejects a device index at or above the device count
  before it changes anything, and selects each device and none, returning the previous selection.
* Selection: `LibTorch.withDevice` selects a device for the calling thread and restores the
  previous one, also after a failure and when nested; `LibTorch.setDevice` changes the process's
  device while buffers are alive; a buffer stays on the device it was allocated on
  (`Buffer.device`).
* Copies: `Buffer.toDevice` preserves every byte in the four native dtypes, NaN payloads included,
  also for round trips queued back to back, each with its own payload and read only once all are
  queued.
* Parameter copies: in the flow of the `two_gpus` example, both runners start with every parameter
  buffer on the selected device. After each training step, `ParamList.copyTo` puts every buffer of
  the copy on the other device with the source's entries, and leaves every buffer of the source
  where it is.
* Host-side operations: `Buffer.mulDivTangent` and `mulDivTangentBackwardDivisor`, which compute
  native dtypes on the host, and `Buffer.mulDivSquare`, which selects its factors on the device and
  computes on the host only at the entries its products flag, return buffers on the other device
  when given buffers there (with the first device selected), with the same bytes as on the first.
* Device placement: elementwise operations, a cast, the generated reproducible product and ATen's
  product run on the device of their buffers, whatever device the thread selected, and give the
  same bytes on the other device as on the first.
* Threads: two threads, each inside `withDevice` of its own device, compute concurrently, and each
  gets the bytes of the same computation run alone.
* Rejections: an operation on buffers of two devices (also one computed on the host) and a copy to
  a device that does not exist end their process with their message (`probe`, run in a child
  process).
* Replays: a replay region whose calls run on both devices, with copies between them, an upload
  made with the other device selected, a buffer of the other device allocated outside the region
  and a guard on that device, gives the bits of the same calls run eagerly, and every region after
  the first is replayed. The same holds for regions whose only upload is made with the other device
  selected. After those, a region begun with the other device selected runs eagerly and the replay
  is kept, and a region whose upload is made with a different device selected than at recording
  diverges and runs eagerly.
* Training: two steps of a small network with a thread on the other device give the parameter and
  loss bits of the same steps on the first device, with and without replays.
* Backward sweeps: a reverse sweep over a recording on a device other than the selected one runs
  each pullback with that device selected, so a pullback that creates a constant gives the bytes
  of the same sweep on the first device.
* Optimizer state: SOAP on a parameter that lives on a device other than the selected one keeps
  its statistics and bases on that device, and gives the bytes of the same steps on the first.
* Adam on two devices: `Buffer.adamSteps` on buffers of both devices updates each on its own device
  with the bits of `Buffer.adamStep`, and Adam and AdamW on two parameters on two devices keep each
  parameter and its moments on its device and give the bytes of the same steps on the first.

These are runtime regression tests on the devices of the machine that runs them.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Devices
open TorchLean
open TorchLean.LibTorch
open TorchLeanTest.Harness (expect)

/-- A device other than `device`, of two. -/
def other (device : UInt32) : UInt32 := if device == 0 then 1 else 0

/-- `count` words of `width` bytes: normal values, both zeros, a subnormal, both infinities and
NaNs with different payloads. -/
def words (width count seed : ℕ) : ByteArray :=
  let bits := 8 * width
  let special : Array ℕ := #[0, 1 <<< (bits - 1), 1,
    (1 <<< (bits - 1)) - 1 - ((1 <<< (bits - 4)) - 1),
    ((1 <<< bits) - 1) - ((1 <<< (bits - 4)) - 1), (1 <<< bits) - 3, (1 <<< (bits - 1)) - 5]
  (List.range count).foldl (fun out i =>
    let h := (i + 1) * 2654435761 + seed * 40503
    -- Finite values of moderate size: the top exponent bits come from a small range.
    let finite := (h % (1 <<< (bits - 3))) + (3 <<< (bits - 4))
    let word := if i % 9 == 8 then special[(i / 9) % special.size]! else finite
    TorchLean.Bytes.pushWordLE out width (word % (1 <<< bits))) ByteArray.empty

/-- The dtypes of native buffers with their widths in bytes. -/
def dtypes : List (DType × ℕ) := [(.float32, 4), (.float64, 8), (.float16, 2), (.bfloat16, 2)]

/-- `withDevice` selects for the thread and restores, `setDevice` selects for the process while
buffers are alive, and buffers stay where they were made. -/
def checkSelection (first : UInt32) : IO Unit := do
  let second := other first
  let a ← Buffer.ofBytesIO (words 4 64 1)
  expect "an upload is not on the selected device" (a.device == first)
  let b ← withDevice second do
    expect "withDevice did not select its device" ((← currentDevice) == second)
    let b ← Buffer.ofBytesIO (words 4 64 2)
    expect "an upload inside withDevice is not on its device" (b.device == second)
    -- A buffer made before is used here, and its result stays with it.
    expect "an operation left the device of its buffers" ((Buffer.add a a).device == first)
    let inner ← withDevice first currentDevice
    expect "a nested withDevice did not restore" (inner == first && (← currentDevice) == second)
    pure b
  expect "withDevice did not restore the selection" ((← currentDevice) == first)
  expect "a buffer or its result changed device after withDevice"
    (b.device == second && (Buffer.add b b).device == second)
  let failed ← try
      withDevice second (throw (IO.userError "stop") : IO Unit)
      pure false
    catch _ => pure true
  expect "withDevice did not restore after a failure" (failed && (← currentDevice) == first)
  let refused ← try
      withDevice (← deviceCount) (pure ())
      pure false
    catch _ => pure true
  expect "withDevice accepted a device that does not exist" refused
  -- The process's device changes while `a` and `b` are alive.
  setDevice second
  try
    expect "setDevice did not select with buffers alive" ((← currentDevice) == second)
    expect "an upload after setDevice is not on the new device"
      ((← Buffer.ofBytesIO (words 4 8 3)).device == second)
    -- A thread's own selection comes before the process's.
    expect "withDevice did not override setDevice" ((← withDevice first currentDevice) == first)
    expect "a buffer moved or changed when the process's device changed"
      (a.device == first && (← a.toBytesIO) == words 4 64 1)
  finally
    setDevice first

/-- A copy to the other device, its copy back and a copy on the same device keep every byte, the
dtype and the size. So do round trips queued back to back, each with a payload of its own of the
same size, uploaded before the first trip. Each trip's source is released once its copy to the
other device is queued, and that copy once its copy back is queued, so later trips may reuse their
memory; every trip's result is read once all are queued. A copy that is read before it ends, or
whose memory is written again before it ends, leaves bytes of another trip in a result. -/
def checkCopies (first : UInt32) : IO Unit := do
  let second := other first
  let trips := 64
  for ((dtype, width), index) in dtypes.zipIdx do
    let seed := width + 16 * index
    let bytes := words width 257 seed
    let a ← Buffer.ofBytesIO bytes dtype
    let there := a.toDevice second
    let back := there.toDevice first
    let same := a.toDevice first
    expect s!"{repr dtype}: a copy is not on the device asked for"
      (there.device == second && back.device == first && same.device == first)
    expect s!"{repr dtype}: a copy changed dtype or size"
      (there.dtype == dtype && there.size == a.size)
    expect s!"{repr dtype}: a copy to the other device changed bytes" ((← there.toBytesIO) == bytes)
    expect s!"{repr dtype}: a copy back changed bytes" ((← back.toBytesIO) == bytes)
    expect s!"{repr dtype}: a copy on the same device changed bytes" ((← same.toBytesIO) == bytes)
    -- Trip `t` carries the block turned by `4099 * t` words.
    let count := 1 <<< 18
    let block := words width count (seed + 1)
    let payloads := (Array.range trips).map fun t =>
      let cut := (4099 * t % count) * width
      block.extract cut block.size ++ block.extract 0 cut
    let mut sources ← payloads.toList.mapM (Buffer.ofBytesIO · dtype)
    let mut results := #[]
    for _ in [0:trips] do
      if let source :: rest := sources then
        sources := rest
        results := results.push ((source.toDevice second).toDevice first)
    let mut wrong : Array (ℕ × Option ℕ) := #[]
    for ((result, payload), t) in (results.toList.zip payloads.toList).zipIdx do
      let got ← result.toBytesIO
      unless got == payload do
        wrong := wrong.push (t, payloads.findIdx? (· == got))
    expect s!"{repr dtype}: round trips between devices changed bytes; each wrong trip with the \
      trip whose payload it holds: {wrong}" (results.size == trips && wrong.isEmpty)
  let empty ← Buffer.ofBytesIO ByteArray.empty
  expect "the copy of an empty buffer"
    ((empty.toDevice second).device == second && (empty.toDevice second).size == 0)

/-- The entries of every parameter of `parameters` as binary64 words, in parameter order
(`ParamList.forFlatValues`). -/
def parameterWords {ss : List Shape} (parameters : ParamList Float ss) : IO (Array UInt64) := do
  let entries ← IO.mkRef #[]
  ParamList.forFlatValues parameters fun values =>
    entries.modify (· ++ values.data.map Float.toBits)
  entries.get

open TorchLeanExamples.Models.Supervised in
/-- The flow of the `two_gpus` example: two runners of its network, and twenty Adam steps of the
first, each followed at once by `ParamList.copyTo` of its parameters to the other device into the
second. Before the steps every parameter buffer of both runners must be on the selected device.
After each copy every buffer of the source must still be on the selected device, and every buffer
of the copy on the other device with the source's entries. The steps must have moved the source's
entries away from the initial values both runners start from. Equal outputs of the two runners
would not show where the copy's buffers are. -/
def checkParameterCopy (first : UInt32) : IO Unit := do
  let second := other first
  let network := nn.build 1 TwoGPUs.mlp
  let options : Session.Config := { backend := .maintained .cuda }
  let source ← Trainer.Runner.instantiate network .mse options (α := Float)
  let copy ← Trainer.Runner.instantiate network .mse options (α := Float)
  let parameters {α : Type} [TorchLean.Storage α] [Context α]
      (runner : Trainer.Runner α network) :=
    ScalarTrainer.state (Trainer.Runner.objectiveModule runner)
  let stepper ← source.stepper (optim.adam { lr := 0.02 })
  let expectOn (label : String) (devices : Array UInt32) (device : UInt32) : IO Unit :=
    expect s!"{label}: parameter buffers on the devices {devices}, not all on {device}"
      (devices.all (· == device))
  expectOn "the source before copyTo" (← ParamList.devices (parameters source)) first
  expectOn "the copy before copyTo" (← ParamList.devices (parameters copy)) first
  let initial ← parameterWords (parameters copy)
  for b in [0:20] do
    stepper.step (batch := true) (TwoGPUs.batch b)
    ParamList.copyTo second (parameters source) (parameters copy)
    expectOn s!"the source after copyTo at step {b + 1}" (← ParamList.devices (parameters source))
      first
    expectOn s!"the copy after copyTo at step {b + 1}" (← ParamList.devices (parameters copy))
      second
    expect s!"at step {b + 1}, the copy's parameter entries differ from the source's"
      ((← parameterWords (parameters copy)) == (← parameterWords (parameters source)))
  expect "twenty Adam steps left the source's parameters at their initial values"
    ((← parameterWords (parameters source)) != initial)

/-- `Buffer.mulDivSquare`, `mulDivTangent` and `mulDivTangentBackwardDivisor` of float32 buffers
on the other device, with the first selected, are on that device and have the bytes of the same
calls on the first. -/
def checkHostPointwise (first : UInt32) : IO Unit := do
  let second := other first
  let inputs : IO (List Buffer) :=
    (List.range 7).mapM fun i => Buffer.ofBytesIO (words 4 64 (i + 20))
  let results : List Buffer → List Buffer
    | [g, a, b, c, da, db, dc] =>
      [Buffer.mulDivSquare a b c dc, Buffer.mulDivTangent a b c da db dc,
        Buffer.mulDivTangentBackwardDivisor g a b c da db dc]
    | _ => []
  let here := results (← inputs)
  let there := results (← withDevice second inputs)
  expect "no host computations" (there.length == 3)
  for (x, y) in there.zip here do
    expect "a host computation left the device of its operands" (x.device == second)
    expect "a host computation differs between the devices"
      ((← x.toBytesIO) == (← y.toBytesIO))

/-- The bytes of a fixed computation on buffers uploaded on the selected device: elementwise
operations in each native dtype, a cast, and a `[2, 33, 70] × [2, 70, 17]` product, the
reproducible one when `reproducible`. -/
def compute (reproducible : Bool) : IO (Array ByteArray) := do
  let mut out := #[]
  for (dtype, width) in dtypes do
    let a ← Buffer.ofBytesIO (words width 300 5) dtype
    let b ← Buffer.ofBytesIO (words width 300 6) dtype
    let sum := Buffer.add (Buffer.mul a b) (Buffer.exp a)
    out := out.push (← sum.toBytesIO)
    out := out.push (← (Buffer.cast sum .float32).toBytesIO)
  for (dtype, width) in [(DType.float32, 4), (.float64, 8)] do
    let a ← Buffer.ofBytesIO (words width (2 * 33 * 70) 7) dtype
    let b ← Buffer.ofBytesIO (words width (2 * 70 * 17) 8) dtype
    out := out.push (← (Buffer.bmm reproducible a b 2 33 70 17).toBytesIO)
  pure out

/-- The computation gives the same bytes on both devices, also when the buffers are on the device
the thread did not select. -/
def checkOperations (first : UInt32) : IO Unit := do
  let second := other first
  for reproducible in [true, false] do
    let here ← compute reproducible
    let there ← withDevice second (compute reproducible)
    expect s!"a computation differs between the devices (reproducible product: \
      {reproducible})"
      (there == here)
  -- Buffers on the second device, computed with the first selected.
  let a ← withDevice second (Buffer.ofBytesIO (words 8 (33 * 70) 7) .float64)
  let b ← withDevice second (Buffer.ofBytesIO (words 8 (70 * 17) 8) .float64)
  let a' ← Buffer.ofBytesIO (words 8 (33 * 70) 7) .float64
  let b' ← Buffer.ofBytesIO (words 8 (70 * 17) 8) .float64
  let there ← (Buffer.bmm true a b 1 33 70 17).toBytesIO
  let here ← (Buffer.bmm true a' b' 1 33 70 17).toBytesIO
  expect "an operation left the device of its operands" ((Buffer.add a a).device == second)
  expect "a generated kernel on the device that is not selected gives other bytes" (there == here)

/-- Two threads, each on its own device, compute at once what one thread computes alone, with the
reproducible product. -/
def checkThreads (first : UInt32) : IO Unit := do
  let second := other first
  let reference ← compute true
  let job (device : UInt32) : IO Bool := withDevice device do
    let mut same := true
    for _ in [0:8] do
      same := same && (← compute true) == reference && (← currentDevice) == device
    pure same
  let tasks ← [first, second].mapM fun device => IO.asTask (prio := .dedicated) (job device)
  for task in tasks do
    expect "two threads on two devices: a result differs from \
      the computation alone, or a thread lost its device"
      (← IO.ofExcept (← IO.wait task))
  expect "the threads changed the caller's device" ((← currentDevice) == first)

/-- With `first` selected: an upload, its product with `weight` (on `first`) and ReLU; a copy to the
other device, an upload with that device selected, a product of the two there, a sum with `bias`
(on the other device) and whether its largest magnitude is not finite, a guard; a copy back, and a
fused multiply-add with the upload, copied to the device it is on. -/
def checkReplay.computeAcross (first : UInt32) (input : FloatArray) (weight bias : Buffer) :
    IO (Buffer × Bool) := do
  let second := other first
  let x ← Buffer.ofFloatArrayIO input
  let h ← Replay.now (Buffer.relu (Buffer.mul x weight))
  let there ← Replay.now (h.toDevice second)
  let y ← withDevice second (Buffer.ofFloatArrayIO input)
  let z ← Replay.now (Buffer.add (Buffer.mul there y) bias)
  let nonfinite ← Replay.now (Buffer.isMaxAbsNonfinite z)
  let back ← Replay.now (z.toDevice first)
  let w ← Replay.now (Buffer.axpy back (x.toDevice first) 0.5)
  pure (w, nonfinite)

/-- An upload with `device` selected, its sum with itself there, and a copy to `first`. -/
def checkReplay.compareOn.computeOn (first device : UInt32) (input : FloatArray) : IO Buffer := do
  let x ← withDevice device (Buffer.ofFloatArrayIO input)
  let y ← Replay.now (Buffer.add x x)
  Replay.now (y.toDevice first)

/-- `checkReplay.compareOn.computeOn first device` on step `step`'s input, eagerly and, with
`selected` selected, in a region of `replay`: whether the region stands and the bits agree. -/
def checkReplay.compareOn (replay : Replay) (first selected device : UInt32) (step : ℕ) :
    IO Bool := do
  let input := Replay.inputOf step
  let expected ← Replay.bits (← checkReplay.compareOn.computeOn first device input)
  withDevice selected do
    replay.begin
    let out ← checkReplay.compareOn.computeOn first device input
    let stands ← replay.finish
    pure (stands && (← Replay.bits out) == expected)

/-- Replay regions whose calls run on both devices, with copies between them, give the bits of
the calls run one by one, and every region after the first replays, its first replay checked. So
do regions whose only upload is made with the other device selected (`compareOn`); after them, a
region begun with the other device selected runs as usual and the replay stays, and a region whose
upload is made with another device selected than when it recorded goes on eagerly. -/
def checkReplay (first : UInt32) : IO Unit := do
  let second := other first
  let weight ← Buffer.ofFloatArrayIO (Replay.values 1000 fun i => Float.cos (i.toFloat * 0.013))
  let replay ← Replay.new
  let mut same := true
  -- Step 0 records and captures; every later step launches the graphs of both devices, and each
  -- step's bits are compared with those of its calls run one by one.
  let steps := 64
  for step in [0:steps] do
    let bias ← withDevice second (Replay.biasOf step)
    let (expected, nonfinite) ← checkReplay.computeAcross first (Replay.inputOf step) weight bias
    let expectedBits ← Replay.bits expected
    replay.begin
    let (out, nonfinite') ← checkReplay.computeAcross first (Replay.inputOf step) weight bias
    let stands ← replay.finish
    same := same && stands && nonfinite' == nonfinite && out.device == first &&
      (← Replay.bits out) == expectedBits
  let across ← replay.stats
  unless same && across.records == 1 && across.captures == 1 && across.replays == steps - 1 &&
      across.divergences == 0 && across.outside == 2 && across.uploads == 2 &&
      across.checked == 1 do
    throw <| IO.userError s!"devices: a replay across devices differs or did not replay: \
      {repr across}"
  let moved ← Replay.new
  let recorded ← checkReplay.compareOn moved first first second 0
  let mut replayed := true
  for step in [1:steps] do
    replayed := replayed && (← checkReplay.compareOn moved first first second step)
  let kept ← moved.stats
  -- Begun with the other device selected: no region opens.
  let elsewhere ← checkReplay.compareOn moved first second second steps
  let stayed ← moved.stats
  -- The upload is made with the first device selected, which recorded with the other.
  let diverged ← checkReplay.compareOn moved first first first (steps + 1)
  let after ← moved.stats
  unless recorded && replayed && elsewhere && diverged && kept.replays == steps - 1 &&
      stayed.ready && stayed.records == 1 && stayed.replays == steps - 1 &&
      stayed.divergences == 0 && after.divergences == 1 &&
      after.reason == "a call with another device selected" do
    throw <| IO.userError s!"devices: a replay with another device selected differs: \
      {repr kept}, {repr stayed}, {repr after}"

/-- Two training steps (`Steps.train`) run with the other device selected give the bits of the
same steps on the first device, with replays and without. -/
def checkTraining (first : UInt32) : IO Unit := do
  let second := other first
  for replay in [false, true] do
    let here ← Steps.train (replay := replay)
    let there ← withDevice second (Steps.train (replay := replay))
    expect s!"training on the other device differs (replay: {replay})" (there == here)

/-- Three SOAP steps on `tanh p` for a matrix parameter `p` whose device value is on `home`,
whatever device is selected: the parameter's bytes afterwards. The first step makes SOAP's
statistics and bases, the others read them. -/
def soapSteps (home : UInt32) : IO ByteArray := do
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let p ← Param.create
    (Tensor.ofFlatFn (s := [2, 3]) fun ⟨index, _⟩ => (index.toFloat + 1) / 7)
  withDevice home (discard <| Param.getCUDAValue p)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : Session.CUDASOAPState)
  for _ in [0:3] do
    session.resetTape
    try
      let leaf ← session.use p
      let (out, ()) ← session.apply "tanh" (.tanh (s := [2, 3])) (leaf, ())
      let tape ← session.cudaTape
      let some value := tape.getValue? out.id | throw <| IO.userError "devices: no value"
      let seed : SomeBuffer :=
        { shape := [2, 3], buffer := ←
                             withDevice home (Buffer.fullIO 6 1 (Buffer.dtype value.buffer)) }
      let trainable ← session.paramsByLeaf.get
      let gradients ← LibTorch.Tape.backwardSparse (t := tape) out.id seed
        fun id => (trainable.get? id).any (·.requiresGrad)
      Session.withSparseGrads gradients fun gradients =>
        Session.soapStepCUDA session state (0.1 : Float) 0.9 0.99 1e-8 0 0.95 1 gradients
    finally
      session.resetTape
  expect "SOAP moved its parameter" ((← Param.getCUDAValue p).buffer.device == home)
  (← Param.getCUDAValue p).buffer.toBytesIO

/-- The bytes of the gradient of `safe_log p` in a matrix parameter `p` whose device value is on
`home`, whatever device is selected. The pullback of `safe_log` makes a buffer of epsilons. -/
def sweepBytes (home : UInt32) : IO ByteArray := do
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let p ← Param.create
    (Tensor.ofFlatFn (s := [2, 3]) fun ⟨index, _⟩ => (index.toFloat + 1) / 7)
  withDevice home (discard <| Param.getCUDAValue p)
  session.resetTape
  try
    let leaf ← session.use p
    -- The forward makes its epsilons on the selected device, so it runs with `home` selected;
    -- the sweep below runs with whatever device the caller selected.
    let (out, ()) ← withDevice home <|
      session.apply "safe_log" (.safeLogSoftplus (s := [2, 3])) (leaf, Tensor.scalar 1e-6, ())
    let tape ← session.cudaTape
    let some value := tape.getValue? out.id | throw <| IO.userError "devices: no value"
    let seed : SomeBuffer :=
      { shape := [2, 3], buffer := ←
                           withDevice home (Buffer.fullIO 6 1 (Buffer.dtype value.buffer)) }
    let gradients ← LibTorch.Tape.backwardSparse (t := tape) out.id seed fun id => id == leaf.id
    try
      let some gradient := gradients.get? leaf.id
        | throw <| IO.userError "devices: no gradient"
      expect "a gradient left its parameter's device" (gradient.buffer.device == home)
      gradient.buffer.toBytesIO
    finally
      LibTorch.Tape.releaseSparseGrads gradients
  finally
    session.resetTape

/-- A reverse sweep over a recording on the other device than the selected one runs each pullback
with that device selected: a pullback that makes a constant gives the bytes of the same sweep on
the first device. -/
def checkSweep (first : UInt32) : IO Unit := do
  expect "a sweep over a recording on the other device differs from the first device"
    ((← sweepBytes (other first)) == (← sweepBytes first))

/-- SOAP on a parameter that lives on the other device than the selected one keeps its
statistics and bases with the parameter, and gives the bytes of the same steps on the first
device. -/
def checkOptimizerState (first : UInt32) : IO Unit := do
  expect "SOAP on a parameter of the other device differs from the first device"
    ((← soapSteps (other first)) == (← soapSteps first))

/-- Three Adam steps, or AdamW steps with `decoupled`, of two matrix parameters whose device values
are on `homes.1` and `homes.2`, whatever device is selected, from gradients on those devices: the
bytes of the parameters and of their moments afterwards. The parameters and their moments must
stay on their devices. -/
def adamSteps (decoupled : Bool) (homes : UInt32 × UInt32) : IO (List ByteArray) := do
  let session ← Session.create (α := Float) { backend := .maintained .cuda }
  let params ← [(homes.1, 0), (homes.2, 5)].mapM fun (home, shift) => do
    let p ← Param.create
      (Tensor.ofFlatFn (s := [2, 3]) fun ⟨index, _⟩ => ((index + shift).toFloat + 1) / 7)
    withDevice home (discard <| Param.getCUDAValue p)
    pure (p, home, shift)
  let config ← IO.mkRef (none : Option Session.CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : Session.CUDAAdamState)
  let mut homeOf : Std.HashMap ℕ UInt32 := {}
  try
    for step in [0:3] do
      session.resetTape
      try
        let mut gradients : LibTorch.Tape.SparseGradMap := {}
        for (p, home, shift) in params do
          let leaf ← session.use p
          homeOf := homeOf.insert leaf.id home
          let data : FloatArray :=
            ⟨(Array.range 6).map fun i => ((i + shift + 7 * step).toFloat * 0.9).sin⟩
          let dtype := Buffer.dtype (← Param.getCUDAValue p).buffer
          let buffer ← withDevice home (Buffer.ofFloatArrayIO data dtype)
          gradients := gradients.insert leaf.id { shape := [2, 3], buffer }
        Session.withSparseGrads gradients fun gradients =>
          if decoupled then
            Session.adamWStepCUDA session config state (0.1 : Float) 0.05 0.9 0.999 1e-8 gradients
          else
            Session.adamStepCUDA session config state (0.1 : Float) 0.9 0.999 1e-8 gradients
      finally
        session.resetTape
    let mut bytes : List ByteArray := []
    for (p, home, _) in params do
      let value ← Param.getCUDAValue p
      expect "Adam moved its parameter" (value.buffer.device == home)
      bytes := bytes ++ [← value.buffer.toBytesIO]
    for (id, entry) in (← state.get).toArray.qsort (·.1 < ·.1) do
      expect "Adam moved a moment"
        (homeOf[id]? == some entry.firstMoment.device &&
          homeOf[id]? == some entry.secondMoment.device)
      bytes := bytes ++ [← entry.firstMoment.toBytesIO, ← entry.secondMoment.toBytesIO]
    pure bytes
  finally
    Session.releaseAdam (← state.get)

/-- `Buffer.adamSteps` of buffers of both devices updates each on its own device with the bits of
its `Buffer.adamStep` (`Steps.checkAdamSteps`). -/
def checkAdamBuffers (first : UInt32) : IO Unit :=
  Steps.checkAdamSteps (homes := #[first, first, other first])

/-- Adam and AdamW on two parameters, one on each device or both on the other, keep each parameter
and its moments on its device, and give the bytes of the same steps with both on the first device.
-/
def checkAdam (first : UInt32) : IO Unit := do
  for decoupled in [false, true] do
    let here ← adamSteps decoupled (first, first)
    for homes in [(other first, first), (first, other first), (other first, other first)] do
      expect s!"Adam on parameters of devices {homes} differs from the first device \
        (AdamW: {decoupled})" ((← adamSteps decoupled homes) == here)

/-- A call the native code must reject, with the message it must give. Each runs in its own
process (`TORCHLEAN_DEVICE_PROBE`), because a rejected pure call ends the process. -/
def refusals : List (String × String) :=
  [("mixed", "copy one to the other's device first"),
   ("mixed-kernel", "copy one to the other's device first"),
   ("mixed-host", "copy one to the other's device first"),
   ("missing", "does not exist")]

/-- Make the rejected call `name`; it must not return. -/
def probe (name : String) : IO Unit := do
  let first ← currentDevice
  let a ← Buffer.ofBytesIO (words 4 12 1)
  let b ← Buffer.ofBytesIO (words 4 12 2)
  let result ← match name with
    | "mixed" => pure (Buffer.add a (b.toDevice (other first)))
    | "mixed-kernel" => pure (Buffer.bmm true a (b.toDevice (other first)) 1 3 4 3)
    | "mixed-host" => pure (Buffer.mulDivSquare a a a (b.toDevice (other first)))
    | "missing" => pure (a.toDevice (← deviceCount))
    | unknown => throw <| IO.userError s!"unknown device probe {unknown}"
  discard <| result.toBytesIO
  throw <| IO.userError s!"device probe {name} returned"

/-- Whether the selected device and `other` of it have one compute capability, so that one
computation is expected to give the same bits on both. -/
def sameComputeCapability : IO Bool := do
  let first ← currentDevice
  pure ((← getDeviceCapability first) == (← getDeviceCapability (other first)))

/-- `setThreadDevice` rejects a selection above the visible device count before it selects
anything, and takes each other one: `d + 1` selects device `d` and `0` withdraws the thread's
selection, each returning the selection it replaces in the same encoding. -/
def checkThreadSelection : IO Unit := do
  let count ← deviceCount
  let before ← currentDevice
  for selection in [count + 1, count + 2, 0x80000000, 0xffffffff] do
    let refused := (← (setThreadDevice selection).toBaseIO) matches .error _
    expect s!"setThreadDevice {selection} was accepted with {count} devices" refused
    expect s!"the refused selection {selection} changed the selected device"
      ((← currentDevice) == before)
  for d in List.range count.toNat do
    let previous ← setThreadDevice (d.toUInt32 + 1)
    expect s!"setThreadDevice {d + 1} did not select device {d}" ((← currentDevice) == d.toUInt32)
    expect s!"setThreadDevice did not return {d + 1}, the selection it replaced"
      ((← setThreadDevice previous) == d.toUInt32 + 1)
  -- A withdrawal (0) and a selection of device 0 (1) return different selections.
  let original ← setThreadDevice 0
  expect "setThreadDevice did not return 0 after a withdrawal" ((← setThreadDevice original) == 0)
  discard <| setThreadDevice 1
  expect "selecting device 0 returned the encoding of a withdrawal"
    ((← setThreadDevice original) == 1)
  expect "restoring the previous selections did not restore the device"
    ((← currentDevice) == before)

/-- Run every check of this file: `checkThreadSelection` always, the others when two devices are
visible. -/
def run : IO Unit := do
  IO.println "=== CUDA devices ==="
  checkThreadSelection
  IO.println "  setThreadDevice: a selection above the device count is refused before anything is \
    selected; every device and none are selected and restored"
  if (← deviceCount) < 2 then
    IO.println "  one device visible: buffers on several devices are not checked"
    return
  let first ← currentDevice
  checkSelection first
  checkCopies first
  checkParameterCopy first
  checkHostPointwise first
  checkAdamBuffers first
  checkReplay first
  Harness.Process.checkRefusals "device" "TORCHLEAN_DEVICE_PROBE" refusals
    (env := #[("TORCHLEAN_REQUIRE_CUDA", some "1")])
  IO.println s!"  selection per thread and per process with buffers alive, copies in \
    {dtypes.length} dtypes, a copy of a network's parameters, host computations, Adam steps of \
    buffers of both devices, replay regions on both devices, {refusals.length} refusals: ok"
  unless ← sameComputeCapability do
    IO.println "  the two devices have different compute capabilities: their bits are not compared"
    return
  checkOperations first
  checkThreads first
  checkTraining first
  checkSweep first
  checkOptimizerState first
  checkAdam first
  IO.println "  operations on the device of their buffers, two threads on two devices, training \
    on the other device, a sweep whose pullback makes a constant, SOAP on a parameter of the \
    other device and Adam and AdamW on parameters of both devices: the bits of the first device"

end TorchLeanTest.CUDA.Devices

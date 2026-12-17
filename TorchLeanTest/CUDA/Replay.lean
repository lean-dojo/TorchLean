/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.LibTorch.ConvPool
public import TorchLean.CUDA.LibTorch.Convert
public import TorchLean.Verify.LibTorch.Contract
public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.NN.LibTorch.Attention
public import TorchLean.NN.LibTorch.Fourier
public import TorchLean.NN.LibTorch.Indexing
public import TorchLean.CUDA.LibTorch.Replay
public import TorchLean.CUDA.LibTorch.Broadcast
public import TorchLean.NN.LibTorch.Tape
public import TorchLean.CUDA.LibTorch.Trusted
public import TorchLeanTest.CUDA.Batch
public import TorchLeanTest.CUDA.Initialization

/-!
# Replaying native calls as CUDA graphs

`LibTorch.Replay` records a region of buffer calls once, captures it as CUDA graphs, and replays
the graphs in later regions. These checks compare every replay with the same calls run eagerly,
one by one.

* Inputs: replays must give the eager bits on new inputs every time, for a host array the region
  uploads, an outside buffer allocated anew before each region (as a parameter is after an
  update), one allocated once, and a buffer the region releases.
* Fallback: a region whose calls differ from the log, one that reads a buffer on the host, and one
  started while a result of the last replay is still held must also give the eager bits, running
  eagerly from the point where the replay stops.
* Training: training with replays must give the parameter and loss bits of training without them,
  also with dropout (whose masks every step draws from new keys), over more batch sizes than a
  trainer keeps replays for, and for a convolutional network whose convolutions run through cuDNN
  or as products of their windows, in one group or two. Every step after the first at a batch size
  the trainer keeps must replay, according to the trainer's replay counts
  (`ScalarTrainer.Replays.stats`).
* Memory: a replay that holds its graphs must count the memory they hold, count none once it
  records again, and, after it captures again, not count memory of its earlier graphs that only a
  result still held keeps alive. A trainer whose replays may hold no bytes must keep only the
  replay of the step just run, with the same bits.
* The first replay of every capture is also checked against its calls run eagerly
  (`Replay.setCheck`).
* Settings: a region detects a concurrent setting change by comparing a counter of setting writes
  at its start and end, which is odd exactly while a write is in progress. That is sound only if
  setting writes are serialized, so two threads writing at once, released together, must leave the
  settings as one write after the other would.

These are tests of one build, not proofs.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Replay
open TorchLean

open TorchLean.LibTorch

/-- Finish computing `x` now, inside the region. -/
@[noinline] def now {β : Type} (x : β) : IO β := pure x

/-- The upload `upload`, a product with a weight, a bias, ReLU, a copy and the release of its
source, and a fused multiply-add with the upload. -/
def computeOn (upload : IO Buffer) (weight bias : Buffer) : IO Buffer := do
  let x ← upload
  let h ← now (Buffer.relu (Buffer.add (Buffer.mul x weight) bias))
  let y ← now (Buffer.copy h)
  Buffer.release h
  now (Buffer.axpy y x 0.5)

/-- `computeOn` the upload of `input`. -/
def compute (input : FloatArray) (weight bias : Buffer) : IO Buffer :=
  computeOn (Buffer.ofFloatArrayIO input) weight bias

/-- `compute`, a host read of its result, and more calls on that result: an island between two
segments. -/
def computeRead (input : FloatArray) (weight bias : Buffer) : IO (Buffer × FloatArray) := do
  let z ← compute input weight bias
  let host ← Buffer.toFloatArrayIO z
  let w ← now (Buffer.add z (Buffer.relu z))
  pure (w, host)

/-- `compute`, two host reads in a row (a segment without calls between them), a product, a scalar
guard on it (whether its largest magnitude is not finite), and a call on the product. -/
def computeIslands (input : FloatArray) (weight bias : Buffer) :
    IO (Buffer × FloatArray × FloatArray × Bool) := do
  let z ← compute input weight bias
  let host ← Buffer.toFloatArrayIO z
  let again ← Buffer.toFloatArrayIO z
  let product ← now (Buffer.bmm false z z 1 1 1000 1 0 1)
  let overflow ← now (Buffer.isMaxAbsNonfinite product)
  let w ← now (Buffer.add product product)
  pure (w, host, again, overflow)

/-- `compute` and whether its result's largest magnitude is not finite, a scalar guard. -/
def computeLargest (input : FloatArray) (weight bias : Buffer) : IO (Buffer × Bool) := do
  let z ← compute input weight bias
  let nonfinite ← now (Buffer.isMaxAbsNonfinite z)
  pure (z, nonfinite)

/-- `compute` with one more call at the end. -/
def computeLonger (input : FloatArray) (weight bias : Buffer) : IO Buffer := do
  let z ← compute input weight bias
  now (Buffer.add z z)

/-- The `n` values `f 0, …, f (n - 1)`. -/
def values (n : ℕ) (f : ℕ → Float) : FloatArray := ⟨(Array.range n).map f⟩

/-- The input of step `step`. -/
def inputOf (step : ℕ) : FloatArray :=
  values 1000 fun i => Float.sin (i.toFloat * 0.37 + step.toFloat)

/-- The bias buffer of step `step`. -/
def biasOf (step : ℕ) : IO Buffer :=
  Buffer.ofFloatArrayIO (values 1000 fun i => (i.toFloat - 400 + step.toFloat) * 0.001)

/-- The binary64 bit patterns of a buffer's values. -/
def bits (b : Buffer) : IO (Array UInt64) := do
  pure ((← Buffer.toFloatArrayIO b).data.map (·.toBits))

/-- `compute` on step `step`'s inputs, eagerly and in a region of `replay`: whether the bits agree.
With `read`, the region also reads its result on the host. -/
protected def compare (replay : Replay) (weight : Buffer) (step : ℕ)
    (longer read : Bool := false) : IO Bool := do
  let calls := if longer then computeLonger else compute
  let bias ← biasOf step
  let expected ← bits (← calls (inputOf step) weight bias)
  replay.begin
  let out ← calls (inputOf step) weight bias
  let inside ← if read then some <$> bits out else pure none
  let stands ← replay.finish
  let got ← bits out
  pure (stands && got == expected && inside.all (· == expected))

/-- `computeRead` on step `step`'s inputs, eagerly and in a region of `replay`: whether the result
and the host read agree. -/
def compareRead (replay : Replay) (weight : Buffer) (step : ℕ) : IO Bool := do
  let bias ← biasOf step
  let (expected, expectedHost) ← computeRead (inputOf step) weight bias
  let expectedBits ← bits expected
  replay.begin
  let (out, host) ← computeRead (inputOf step) weight bias
  let stands ← replay.finish
  let sameHost := host.data.map (·.toBits) == expectedHost.data.map (·.toBits)
  pure (stands && (← bits out) == expectedBits && sameHost)

/-- `computeIslands` eagerly and in a region of `replay`, closed with `Replay.cancel` when
`cancel`: whether everything agrees. -/
def compareIslands (replay : Replay) (weight : Buffer) (step : ℕ) (cancel : Bool := false) :
    IO Bool := do
  let bias ← biasOf step
  let host (a : FloatArray) := a.data.map (·.toBits)
  let (w, h, h', flag) ← computeIslands (inputOf step) weight bias
  let expected := (← bits w, host h, host h', flag)
  replay.begin
  let (w, h, h', flag) ← computeIslands (inputOf step) weight bias
  let stands ← if cancel then replay.cancel else replay.finish
  pure (stands && (← bits w, host h, host h', flag) == expected)

/-- Train three Adam steps of an attention layer, with replays on or off, on batches whose second
has entries of order `10^-25`: the products' range flags are set there, and their exact recovery
runs on the device, so a replay recorded on the first batch replays the second with no guard to
miss. The parameter bits, the loss, and the replayed regions that missed. -/
def trainTiny (replay : Bool) : IO (Array UInt64 × UInt64 × ℕ) := do
  let layer : nn.Builder (nn.Sequential [4, 8] [4, 8]) :=
    nn.multiheadAttention { headCount := 2, headWidth := 4 } (sequenceLength := 4) (modelWidth := 8)
  let batch (b : ℕ) : Array (Sample.Supervised Float [4, 8] [4, 8]) :=
    (Array.range 3).map fun i =>
      let size : Float := if b == 1 then 1e-25 else 1
      let c (j : ℕ) : Float := size * ((((b * 3 + i) * 37 + j * 11) % 17).toFloat / 8 - 1)
      { input := Tensor.ofFlatFn fun ⟨index, _⟩ => c index
        target := Tensor.ofCoordFn fun (⟨row, _⟩, ⟨column, _⟩, _) => c (row + column) }
  let trainer := Trainer.create layer
    { backend := .maintained .cuda, seed := 5, deterministic := true
      optimizer := optim.adam { lr := 0.01 }, replay }
  let before ← Replay.misses
  let session ← trainer.open
  let mut loss : Float := 0
  for b in [0, 0, 1] do
    loss ← session.step (batch := true) (loss := true) (batch b)
  pure ((← session.state).bits, loss.toBits, (← Replay.misses) - before)

/-- The trainer's step (`ScalarTrainer.step`), which also adds to `log`, after each step of a
trainer that replays, the counts of the replay used last, with its batch size and loss setting:
the last of `ScalarTrainer.Replays.stats`. -/
def loggedStep (log : IO.Ref (Array ((ℕ × Bool) × Replay.Stats))) : ScalarTrainer.BatchStep :=
  .stateless fun context batch streamBase wantLoss => do
    let loss ← ScalarTrainer.step context batch streamBase wantLoss
    if let some replays := context.replays? then
      if let some used := (← replays.stats).back? then log.modify (·.push used)
    pure loss

/-- Train `network` five steps of seven samples with replays on or off; the parameter bits, the
loss, the graphs launched, and the counts of the replay each step used (`loggedStep`). -/
def train (network : nn.Builder (nn.Sequential [3] [1])) (replay : Bool) (optimizer : optim.Config)
    (precision : Precision) (reproducibleMatmul : Bool) :
    IO (Array UInt64 × UInt64 × ℕ × Array ((ℕ × Bool) × Replay.Stats)) := do
  let before ← Replay.launches
  let log ← IO.mkRef #[]
  let batch (b : ℕ) : Array (Sample.Supervised Float [3] [1]) :=
    (Array.range 7).map fun i =>
      let c (j : ℕ) : Float := (((b * 7 + i) * 37 + j * 11) % 17).toFloat / 8 - 1
      { input := Tensor.ofFn fun j => c j.val, target := Tensor.ofFn fun _ => c 3 * c 0 }
  let trainer := Trainer.create network
    { backend := .maintained .cuda, seed := 3, deterministic := true, optimizer, precision, replay
      reproducibleMatmul }
  let session ← trainer.open (step := loggedStep log)
  let mut loss : Float := 0
  for b in [0:5] do
    loss ← session.step (batch := true) (loss := true) (batch b)
  pure ((← session.state).bits, loss.toBits, (← Replay.launches) - before, ← log.get)

/-- Whether the replay of a step, after the third step of its key, recorded and captured once and
replayed twice, each replay checked once, without a divergence, a miss or a stop. -/
def replayedTwice (s : Replay.Stats) : Bool :=
  s.ready && !s.stopped && s.records == 1 && s.captures == 1 && s.replays == 2 &&
    s.checked == 1 && s.divergences == 0 && s.misses == 0

/-- Steps on a bound dataset (`Session.bind`, its samples in binary32) and direct steps
(`Session.step`, binary64 samples) of the same seven samples, alternated three times with replays
on: each form records its own replay once and then replays it (`replayedTwice` after the last
step of each form), since a replay is kept per form of the value inputs (`ScalarTrainer.Replays`);
the parameters end with the words of the same steps without replays. Then batches of two samples
whose forms differ sample by sample, `[binary64, binary32]` and `[binary32, binary64]`, alternated
three times through the trainer's own step (`ScalarTrainer.step?`): each order has its own replay
too. -/
def checkInputForms : IO Unit := do
  let network : nn.Builder (nn.Sequential [3] [1]) :=
    nn.Sequential![nn.linear 3 40, nn.op .relu, nn.linear 40 1]
  let c (i j : ℕ) : Float := ((i * 37 + j * 11) % 17).toFloat / 8 - 1
  let data := Data.fromTensors (n := 7) (σ := [3]) (τ := [1])
    (Tensor.ofFlatFn fun index => c (index.val / 3) (index.val % 3))
    (Tensor.ofFlatFn fun index => c index.val 3 * c index.val 0)
  let rows : Array (Sample.Supervised Float [3] [1]) := (Array.range 7).map fun i =>
    { input := Tensor.ofFn fun j => c i j.val, target := Tensor.ofFn fun _ => c i 3 * c i 0 }
  let run (replay : Bool) : IO (Array UInt64 × Array ((ℕ × Bool) × Replay.Stats)) := do
    let log ← IO.mkRef #[]
    let session ← (Trainer.create network
      { backend := .maintained .cuda, seed := 3, deterministic := true, replay
        optimizer := optim.adam { lr := 0.01 } }).open (step := loggedStep log)
    let bound ← session.bind data
    let positions := (List.finRange bound.size).toArray
    for _ in [0:3] do
      bound.step positions
      session.step (batch := true) rows
    pure ((← session.state).bits, ← log.get)
  let (replayed, log) ← run true
  let (eager, _) ← run false
  let lastTwo (log : Array ((ℕ × Bool) × Replay.Stats)) : Bool :=
    log.size == 6 && (log.extract 4 6).all fun (_, s) => replayedTwice s
  unless replayed == eager && lastTwo log do
    throw <| IO.userError s!"replay: alternating bound and direct steps diverged or did not \
      replay: {repr (log.map Prod.snd)}"
  let log : IO.Ref (Array ((ℕ × Bool) × Replay.Stats)) ← IO.mkRef #[]
  let trainer := Trainer.create network
    { backend := .maintained .cuda, seed := 3, deterministic := true, replay := true
      optimizer := optim.sgd { lr := 0.01 } }
  let runner ← Trainer.Runner.instantiate trainer.model trainer.objective trainer.runtime.toConfig
    (α := Float32) (step := loggedStep log)
  let some step := (Trainer.Runner.objectiveModule runner).step?
    | throw <| IO.userError "replay: the CUDA trainer has no step of its own"
  let wide (i : ℕ) : TensorPack Float [[3], [1]] :=
    .cons (Tensor.ofFn fun j => c i j.val) (.cons (Tensor.ofFn fun _ => c i 3 * c i 0) .nil)
  let narrow (i : ℕ) : TensorPack Float32 [[3], [1]] := (wide i).map TensorTransfer.float32OfFloat
  for _ in [0:3] do
    for first in [true, false] do
      discard <| step (.native (.entrywise (optim.SGD.rule (0.01 : Float32))))
        (if first then #[(.binary64 (wide 0), .nil), (.values (narrow 1), .nil)]
          else #[(.values (narrow 0), .nil), (.binary64 (wide 1), .nil)]) false
  let entries ← log.get
  unless lastTwo entries do
    throw <| IO.userError s!"replay: batches whose samples' forms differ diverged or did not \
      replay: {repr (entries.map Prod.snd)}"
  IO.println "replay: bound and direct steps of one batch size, and batches of mixed forms in two \
    orders, alternated, each replay without a divergence, the parameters those of the steps \
    without replays: ok"

/-- Train on batches of one to five samples, twice over, with replays on or off: five keys, more
than the `ScalarTrainer.Replays.capacity` replays a trainer keeps, so replays are dropped and
recorded again, and more of them with a bound on their memory (`replayBytes?`). The parameter bits,
the graphs launched, and the counts of the replay each step used (`loggedStep`). -/
def trainSizes (replay : Bool) (replayBytes? : Option ℕ := none) :
    IO (Array UInt64 × ℕ × Array ((ℕ × Bool) × Replay.Stats)) := do
  let before ← Replay.launches
  let log ← IO.mkRef #[]
  let network : nn.Builder (nn.Sequential [3] [1]) :=
    nn.Sequential![nn.linear 3 40, nn.op .relu, nn.linear 40 1]
  let batch (b size : ℕ) : Array (Sample.Supervised Float [3] [1]) :=
    (Array.range size).map fun i =>
      let c (j : ℕ) : Float := (((b * 7 + i) * 37 + j * 11) % 17).toFloat / 8 - 1
      { input := Tensor.ofFn fun j => c j.val, target := Tensor.ofFn fun _ => c 3 * c 0 }
  let session ← (Trainer.create network
    { backend := .maintained .cuda, seed := 3, deterministic := true
      optimizer := optim.adam { lr := 0.01 }, replay, replayBytes? }).open (step := loggedStep log)
  for b in [0:10] do
    -- Sizes 1 to 5, then 5 to 1: the second half finds the last four sizes kept.
    let size := if b < 5 then b + 1 else 10 - b
    session.step (batch := true) (batch b size)
  pure ((← session.state).bits, (← Replay.launches) - before, ← log.get)

/-- A convolution in two groups, ReLU, average pooling and a linear layer, on the shapes of
`Batch.imageSample`. -/
def groupedNet :
    nn.Builder (nn.Sequential [Batch.batchSize, 2, 6, 6] [Batch.batchSize, 5]) :=
  nn.Sequential![
    nn.conv Batch.spatial { Batch.convolution with groups := 2 } (batchShape := [Batch.batchSize])
      (inChannels := 2),
    nn.op .relu,
    nn.avgPool ([6, 6] : Tensor Nat [2]) Batch.pooling (batchShape := [Batch.batchSize])
      (channels := 4),
    nn.op (.reshape (Shape.size_append_eq_size_append_singleton [Batch.batchSize] [4, 3, 3])),
    nn.linear 36 5 (batchShape := [Batch.batchSize])]

/-- Train five Adam steps of `network` on `Batch.imageSample` with replays on or off, its
convolutions run by cuDNN or, with `reproducible`, as products of their windows; the parameter
bits, the loss, the graphs launched, and the counts of the replay each step used
(`loggedStep`). -/
def trainConv
    (network : nn.Builder (nn.Sequential [Batch.batchSize, 2, 6, 6] [Batch.batchSize, 5]))
    (replay reproducible : Bool) :
    IO (Array UInt64 × UInt64 × ℕ × Array ((ℕ × Bool) × Replay.Stats)) := do
  let before ← Replay.launches
  let log ← IO.mkRef #[]
  let trainer := Trainer.create network
    { backend := .maintained .cuda, seed := 3, deterministic := true
      optimizer := optim.adam { lr := 0.01 }, reproducibleMatmul := reproducible
      reproducibleConv := reproducible, replay }
  let session ← trainer.open (step := loggedStep log)
  let mut loss : Float := 0
  for _ in [0:5] do
    loss ← session.step Batch.imageSample (loss := true)
  pure ((← session.state).bits, loss.toBits, (← Replay.launches) - before, ← log.get)

/-- The product of `x` and `weight` and its ReLU. The product's last handle goes when this returns,
unless `keep` hands it to the caller. -/
@[noinline] def reuseStage (x weight : Buffer) (keep : Bool) : IO (Buffer × Option Buffer) := do
  let h ← now (Buffer.mul x weight)
  let y ← now (Buffer.relu h)
  pure (y, if keep then some h else none)

/-- A region whose product `h` is large enough to give its memory back once `relu` has read it,
so later results may reuse it; with `keep` the caller also holds `h` past the region. -/
def computeReuse (input : FloatArray) (weight : Buffer) (keep : Bool) :
    IO (Buffer × Option Buffer) := do
  let x ← Buffer.ofFloatArrayIO input
  let (y, h) ← reuseStage x weight keep
  let z ← now (Buffer.add y y)
  let w ← now (Buffer.mul z z)
  pure (w, h)

/-- Replays whose values give their memory back keep the bits of the calls, and a region that
holds such a value longer than the recording did goes on eagerly before its memory is reused. -/
def runReuse : IO Unit := do
  let n := 20000
  let input (step : ℕ) := values n fun i => Float.sin (i.toFloat * 0.01 + step.toFloat)
  let weight ← Buffer.ofFloatArrayIO (values n fun i => Float.cos (i.toFloat * 0.003))
  let reuse ← Replay.new
  let mut same := true
  for step in [0:4] do
    let (expected, _) ← computeReuse (input step) weight false
    let expectedBits ← bits expected
    reuse.begin
    let (w, _) ← computeReuse (input step) weight false
    same := same && (← reuse.finish) && (← bits w) == expectedBits
  let (expected, some expectedH) ← computeReuse (input 4) weight true
    | throw <| IO.userError "replay: computeReuse kept no product"
  let expectedBits := (← bits expected, ← bits expectedH)
  reuse.begin
  let (w, some h) ← computeReuse (input 4) weight true
    | throw <| IO.userError "replay: computeReuse kept no product"
  let stands ← reuse.finish
  let kept := (← bits w, ← bits h) == expectedBits
  let s ← reuse.stats
  unless same && stands && kept && s.replays == 3 && s.divergences == 1 do
    throw <| IO.userError s!"replay: a value that gave its memory back went wrong: {repr s}"
  IO.println "replay: values give their memory back inside the graphs, and a region holding one \
    longer than recorded goes on eagerly with the bits of the calls run one by one: ok"

/-- The first-replay check holds the values its calls still need, not every value of its region:
a region of 48 doublings of a buffer of `2 ^ 20` binary64 values, each step releasing the value
before it, checked on its first replay (the suite runs with `Replay.setCheck` on), allocates at its
peak at most 8 such buffers more than before the region, where holding every value until the end
of the check would take 48. The check also passes, with the bits of the calls run one by one. -/
def checkCheckMemory : IO Unit := do
  let n := 2 ^ 20
  let chain (x : Buffer) : IO Buffer := do
    let mut y ← now (Buffer.add x x)
    for _ in [1:48] do
      let z ← now (Buffer.add y y)
      Buffer.release y
      y := z
    pure y
  let input ← Buffer.ofFloatArrayIO (values n fun i => i.toFloat * 1e-9)
  let expected ← bits (← chain input)
  let replay ← Replay.new
  -- The first region records and captures, the second is the first replay, which is checked.
  replay.begin
  let first ← chain input
  discard replay.finish
  Buffer.release first
  let before ← MemoryStats.read
  resetPeakMemoryStats
  replay.begin
  let second ← chain input
  let stands ← replay.finish
  let after ← MemoryStats.read
  let s ← replay.stats
  let extra := after.peakAllocatedBytes.toNat - before.allocatedBytes.toNat
  unless stands && s.checked == 1 && (← bits second) == expected do
    throw <| IO.userError s!"replay: a checked chain of releases differs: {repr s}"
  unless extra ≤ 8 * 8 * n do
    throw <| IO.userError s!"replay: the first-replay check of 48 steps of {8 * n} bytes peaked \
      {extra} bytes above the allocation before it"
  IO.println s!"replay: the first-replay check of a chain of 48 values of {8 * n} bytes peaked \
    {extra} bytes above the allocation before it, at most 8 values: ok"

/-- Two threads write settings at once, released together `rounds` times: one turns strict
deterministic mode on, which turns cuDNN benchmarking off, and the other asks for benchmarking,
which deterministic mode rejects. One write after the other never leaves both on; writes that
overlap can, when the request for benchmarking reads deterministic mode off before the other write
and turns benchmarking on after it. -/
def checkSettingWriters (rounds : Nat := 200000) : IO Unit := do
  let saved := (← getDeterministic, ← getCuDNNBenchmark)
  let arrived ← IO.mkRef (0 : Nat)
  -- Meeting `k` of the two threads: each arrives, then waits for the other's `k`-th arrival.
  let meet (k : Nat) : IO Unit := do
    arrived.modify (· + 1)
    repeat if (← arrived.get) ≥ 2 * k then break
  try
    let deterministic ← IO.asTask (prio := .dedicated) do
      let mut both := 0
      for r in [0:rounds] do
        meet (3 * r + 1)
        setDeterministic true
        meet (3 * r + 2)
        if (← getDeterministic) && (← getCuDNNBenchmark) then both := both + 1
        setDeterministic false
        setCuDNNBenchmark false
        meet (3 * r + 3)
      pure both
    let benchmark ← IO.asTask (prio := .dedicated) do
      for r in [0:rounds] do
        meet (3 * r + 1)
        -- Rejected in deterministic mode, or turned off by the other write before its readback.
        try setCuDNNBenchmark true catch _ => pure ()
        meet (3 * r + 2)
        meet (3 * r + 3)
    let both ← IO.ofExcept (← IO.wait deterministic)
    IO.ofExcept (← IO.wait benchmark)
    unless both == 0 do
      throw <| IO.userError s!"replay: two setting writers at once left deterministic mode and \
        cuDNN benchmarking both on in {both} of {rounds} rounds"
  finally
    setDeterministic false
    setCuDNNBenchmark saved.2
    setDeterministic saved.1
  IO.println s!"replay: two setting writers at once, {rounds} rounds, leave the settings as one \
    write after the other: ok"

/-- A replay given the same host array as the one its staging holds keeps the staged words when the
staging copies words (`Upload::staged`, `exact_staging`: an `Array Float32` into a binary32 buffer
here), and fills them again for another array; a `FloatArray` into a binary32 buffer is converted
and filled at every replay. `computeOn` on the same array three
steps in a row, then another, and back, in a region of one replay and one by one, agree at every
step word for word, for `FloatArray` uploads and for `Array Float32` uploads read from their boxes
(`Buffer.ofBinary32ArrayIO`), whose buffers have the words of the uploads of the widened values in
every dtype, NaN payloads included. That a replay skips the staging is not observed here; the
benchmarks measure it. -/
def checkStagedArrays (weight : Buffer) : IO Unit := do
  -- Signaling and quiet NaNs with payloads, signed zeros, the smallest subnormal, a value that
  -- binary16 and bfloat16 round, and the largest finite value, then the step inputs.
  let special : Array Float32 := (#[0x7F800001, 0xFF800123, 0x7FC00001, 0x80000000, 0x00000000,
    0x00000001, 0x3F8CCCCD, 0x7F7FFFFF] : Array UInt32).map Float32.ofBits
  -- The words of uploads of `Array Float32` values and of their binary64 widenings agree in every
  -- dtype an upload can request.
  for values in [special, (inputOf 22).data.map Float.toFloat32] do
    for dtype in [DType.float32, .float64, .float16, .bfloat16] do
      let direct ← Buffer.toBytesIO (← Buffer.ofBinary32ArrayIO values dtype)
      let viaWidened ← Buffer.toBytesIO (← Buffer.ofFloatArrayIO ⟨values.map Float32.toFloat⟩ dtype)
      unless direct.data == viaWidened.data do
        throw <| IO.userError s!"replay: an Array Float32 upload to {repr dtype} differs from the \
          upload of its widened values"
  let a := inputOf 20
  let b := inputOf 21
  let a32 : Array Float32 := a.data.map Float.toFloat32
  let b32 : Array Float32 := b.data.map Float.toFloat32
  let order := #[true, true, true, false, true, false, false, true]
  let uploads : List (String × (Bool → IO Buffer)) :=
    [("FloatArray", fun first => Buffer.ofFloatArrayIO (if first then a else b)),
     ("Array Float32", fun first => Buffer.ofBinary32ArrayIO (if first then a32 else b32))]
  for (label, upload) in uploads do
    let replay ← Replay.new
    let mut same := true
    for first in order do
      let bias ← biasOf 0
      let expected ← Buffer.toBytesIO (← computeOn (upload first) weight bias)
      replay.begin
      let out ← computeOn (upload first) weight bias
      let stands ← replay.finish
      same := same && stands && (← Buffer.toBytesIO out).data == expected.data
    let stats ← replay.stats
    unless same && stats.replays + 1 == order.size && stats.divergences == 0 do
      throw <| IO.userError s!"replay: {label} uploads of the same and of another array differ \
        from the calls run one by one: {repr stats}"
  IO.println "replay: uploads of the same host array and of another one, of a FloatArray and of an \
    Array Float32, give the words of the calls run one by one: ok"

/-- Whether the upload of `values` as a tensor of `α` at `dtype?` from binary64
(`TensorTransfer.toSomeBufferOfBinary64`) has the words of the upload of their conversion. -/
def checkBinary64Uploads.same (α : Type) [Storage α] [TensorTransfer α] {s : Shape}
    (values : Tensor Float s) (dtype? : Option DType) : IO Bool := do
  let direct ← TensorTransfer.toSomeBufferOfBinary64 (α := α) values dtype?
  let converted ← TensorTransfer.toSomeBuffer (α := α)
    (← TensorTransfer.ofFloatTensor (α := α) values) dtype?
  pure ((← Buffer.toBytesIO direct.buffer).data == (← Buffer.toBytesIO converted.buffer).data)

/-- Uploads of binary64 values as tensors of a scalar (`TensorTransfer.toSomeBufferOfBinary64`)
have the words of the uploads of their conversions (`TensorTransfer.ofFloatTensor`), for binary32,
binary64, binary16 and bfloat16, with no dtype requested and with each dtype requested, outside a
replay: the values of `Initialization.hardValues` (signed zeros, the binary32 subnormal, normal and
overflow boundaries with their ties, infinities, NaNs with payloads that binary32 keeps and drops),
a binary64 subnormal, a value that bfloat16 rounds differently from binary32 and then bfloat16,
and step inputs. -/
def checkBinary64Uploads : IO Unit := do
  let special := TorchLeanTest.CUDA.Initialization.hardValues ++
    #[Float.ofBits 1, 1 + Float.scaleB 1 (-8) + Float.scaleB 1 (-30)]
  for values in [special, (inputOf 22).data] do
    let tensor := Tensor.from (⟨values⟩ : FloatArray)
    for dtype? in [none, some DType.float32, some .float64, some .float16, some .bfloat16] do
      unless (← checkBinary64Uploads.same Float32 tensor dtype?) &&
          (← checkBinary64Uploads.same Float tensor dtype?) &&
          (← checkBinary64Uploads.same FloatLib.Floats.Native.Half tensor dtype?) &&
          (← checkBinary64Uploads.same FloatLib.Floats.Native.BFloat16 tensor dtype?) do
        throw <| IO.userError s!"replay: a binary64 upload to {repr dtype?} differs from the \
          upload of its conversion"
  IO.println "replay: uploads of binary64 values have the words of the uploads of their \
    conversions: ok"

/-- Run every check of this file. -/
def run : IO Unit := do
  checkSettingWriters
  checkCheckMemory
  let weight ← Buffer.ofFloatArrayIO (values 1000 fun i => Float.cos (i.toFloat * 0.013))
  checkStagedArrays weight
  checkBinary64Uploads
  checkInputForms
  let replay ← Replay.new
  let mut same := true
  -- Step 0 records and captures; steps 1 to 5 launch the graph.
  for step in [0:6] do
    same := same && (← Replay.compare replay weight step)
  let replayed ← replay.stats
  unless same && replayed.records == 1 && replayed.captures == 1 && replayed.replays == 5 &&
      replayed.divergences == 0 && replayed.outside == 2 && replayed.uploads == 1 &&
      replayed.checked == 1 do
    throw <| IO.userError s!"replay: a replayed region differs or did not replay: {repr replayed}"
  -- One more call goes on eagerly, and the next two regions record and replay again.
  let longer ← Replay.compare replay weight 6 (longer := true)
  let dropped ← replay.stats
  let again ← Replay.compare replay weight 7
  let again' ← Replay.compare replay weight 8
  let diverged ← replay.stats
  unless longer && again && again' && diverged.divergences == 1 && diverged.records == 2 &&
      diverged.replays == 6 do
    throw <| IO.userError s!"replay: a region with another call differs: {repr diverged}"
  -- Holding its graphs, the replay holds its copies of the weight and the bias, 4000 bytes each,
  -- its graphs' pool and its stream's workspaces on the device, and the staging of the upload on
  -- the host; none once the region that went on eagerly dropped them.
  unless 8000 < replayed.deviceBytes && 0 < replayed.hostBytes && !dropped.ready &&
      dropped.deviceBytes == 0 && dropped.hostBytes == 0 && 0 < diverged.deviceBytes do
    throw <| IO.userError s!"replay: the memory a replay holds is miscounted: {repr replayed}, \
      {repr dropped}"
  IO.println s!"replay: a replay holding its graphs holds {replayed.deviceBytes} bytes on the \
    device and {replayed.hostBytes} pinned bytes on the host, and none once it drops them: ok"
  -- A host read inside the region computes the region so far first.
  let read ← Replay.compare replay weight 9 (read := true)
  let afterRead ← replay.stats
  unless read && afterRead.divergences == 2 do
    throw <| IO.userError s!"replay: a host read inside a region differs: {repr afterRead}"
  for step in [10:12] do
    same := same && (← Replay.compare replay weight step)
  -- A result of the last replay still held: the next region runs as usual and keeps it.
  let bias ← biasOf 12
  replay.begin
  let held ← compute (inputOf 12) weight bias
  discard replay.finish
  let heldBits ← bits held
  let next ← Replay.compare replay weight 13
  let kept := (← bits held) == heldBits
  let final ← replay.stats
  -- Step 10 records again after the host read; 11 and 12 replay; 13 runs as usual.
  unless same && next && kept && final.replays == afterRead.replays + 2 do
    throw <| IO.userError s!"replay: a held result was overwritten or a region differs: \
      {repr final}"
  IO.println s!"replay: regions recorded {final.records} times, replayed {final.replays} times, \
    went on eagerly {final.divergences} times, with the bits of the calls run one by one: ok"
  -- A host read in the middle of a region: launched before it, the rest captured after it.
  let islands ← Replay.new
  let mut agree := true
  for step in [0:5] do
    agree := agree && (← compareRead islands weight step)
  let split ← islands.stats
  unless agree && split.records == 1 && split.replays == 4 && split.divergences == 0 do
    throw <| IO.userError s!"replay: a region with a host read differs or did not replay: \
      {repr split}"
  IO.println "replay: a region with a host read in it replays in two graphs around the read, \
    with the bits and the values read of the calls run one by one: ok"
  -- A region cancelled after the graph before the read ran, whose result is then still held: the
  -- replay records and captures again and holds what it held at its first capture, not the memory
  -- of its earlier graphs that the result keeps.
  let bias ← biasOf 5
  let (expected, expectedHost) ← computeRead (inputOf 5) weight bias
  let expectedBits ← bits expected
  islands.begin
  let z ← compute (inputOf 5) weight bias
  let host ← Buffer.toFloatArrayIO z
  let w ← now (Buffer.add z (Buffer.relu z))
  let cancelledRead ← islands.cancel
  let sameCancelled := (← bits w) == expectedBits &&
    host.data.map (·.toBits) == expectedHost.data.map (·.toBits)
  let zBits ← bits z
  let recaptured ← compareRead islands weight 6
  let resplit ← islands.stats
  unless cancelledRead && sameCancelled && recaptured && (← bits z) == zBits &&
      resplit.records == 2 && resplit.deviceBytes == split.deviceBytes do
    throw <| IO.userError s!"replay: a replay that captured again while a result of its earlier \
      graphs is held differs or miscounts its memory: {repr split}, {repr resplit}"
  IO.println s!"replay: a replay that captures again while a result of its earlier graphs is \
    held holds {resplit.deviceBytes} bytes on the device, as at its first capture: ok"
  -- Two reads in a row, a product and a guard on it; a region cancelled after them.
  let several ← Replay.new
  let mut same' := true
  for step in [0:4] do
    same' := same' && (← compareIslands several weight step)
  let cancelled ← compareIslands several weight 4 (cancel := true)
  let after ← compareIslands several weight 5
  let after' ← compareIslands several weight 6
  let islands' ← several.stats
  -- Steps 0 and 5 record; 1 to 3 and 6 replay; the cancelled region 4 replayed before it closed.
  unless same' && cancelled && after && after' && islands'.records == 2 &&
      islands'.replays == 4 && islands'.divergences == 0 do
    throw <| IO.userError s!"replay: a region with several islands differs: {repr islands'}"
  IO.println "replay: regions with consecutive host reads, a product and a guard on it, one of \
    them cancelled, have the bits of the calls run one by one: ok"
  -- A guard that comes out otherwise than recorded: the replay returns the recorded flag, and its
  -- end says that the region does not stand. Entries of 10^30 make the product overflow binary32,
  -- so its largest magnitude is infinite.
  let huge := values 1000 fun _ => 1e30
  let bias ← biasOf 7
  let (_, _, _, overflow) ← computeIslands huge weight bias
  several.begin
  let (_, _, _, recorded) ← computeIslands huge weight bias
  let stands ← several.finish
  let missed ← several.stats
  unless overflow && !recorded && !stands && missed.misses == 1 do
    throw <| IO.userError s!"replay: a guard that came out otherwise went unnoticed: \
      {repr missed}"
  unless ← compareIslands several weight 8 do
    throw <| IO.userError "replay: the region after a missed guard differs"
  IO.println "replay: a guard that comes out otherwise than recorded is caught, once, at the \
    end of the region: ok"
  -- A scalar guard: entries of 3 · 10^38 overflow binary32 in `compute`'s fused multiply-add.
  let largest ← Replay.new
  let mut finite := true
  for step in [0:3] do
    let bias ← biasOf step
    let (_, expected) ← computeLargest (inputOf step) weight bias
    largest.begin
    let (_, got) ← computeLargest (inputOf step) weight bias
    finite := finite && (← largest.finish) && got == expected && !got
  let large := values 1000 fun _ => 3e38
  let bias ← biasOf 0
  let (_, overflows) ← computeLargest large weight bias
  largest.begin
  let (_, recordedLargest) ← computeLargest large weight bias
  let standsLargest ← largest.finish
  unless finite && overflows && !recordedLargest && !standsLargest &&
      (← largest.stats).misses == 1 do
    throw <| IO.userError s!"replay: a scalar guard went wrong: {repr (← largest.stats)}"
  -- Attention's range recovery is decided on the device: a replay recorded where no product is
  -- flagged replays a step whose products are flagged, with the bits of training without replays.
  let (eager, eagerLoss, _) ← trainTiny false
  let (replayed, replayedLoss, misses) ← trainTiny true
  unless eager == replayed && eagerLoss == replayedLoss && misses == 0 do
    throw <| IO.userError s!"replay: a training step with flagged products differs or missed \
      ({misses} misses)"
  IO.println s!"replay: a missed scalar guard is caught, and a training step whose products are \
    flagged replays with the bits of training without replays ({misses} misses): ok"
  -- Five steps of one key: the first records and captures, and each of the other four replays,
  -- the first replay checked against its calls run one by one, none going on eagerly or missing a
  -- guard, and the replay still holds its graphs. Graph launches alone would not tell: a step
  -- launches several graphs, also in a first replay whose check fails and stops the replay.
  let replayedFour (log : Array ((ℕ × Bool) × Replay.Stats)) : Bool :=
    match log.size, log.back? with
    | 5, some (_, s) => s.ready && !s.stopped && s.records == 1 && s.captures == 1 &&
        s.replays == 4 && s.checked == 1 && s.divergences == 0 && s.misses == 0 &&
        0 < s.deviceBytes
    | _, _ => false
  let mlp : nn.Builder (nn.Sequential [3] [1]) :=
    nn.Sequential![nn.linear 3 40, nn.op .relu, nn.linear 40 1]
  -- Each step draws the dropout masks of its samples from new keys, which the replay copies in.
  let dropout : nn.Builder (nn.Sequential [3] [1]) :=
    nn.Sequential![nn.linear 3 40, nn.op .relu, nn.dropout 0.25, nn.linear 40 1]
  for (label, network, optimizer, precision, reproducible) in [
      ("Adam, binary32", mlp, optim.adam { lr := 0.01 }, Precision.binary32, false),
      ("SGD with momentum, binary64", mlp, optim.sgd { lr := 0.05, momentum := some 0.9 },
        .binary64, false),
      ("Adam, binary32, reproducible product", mlp, optim.adam { lr := 0.01 }, .binary32, true),
      ("Adam, binary32, dropout", dropout, optim.adam { lr := 0.01 }, .binary32, false)] do
    let (eager, eagerLoss, eagerLaunched, _) ← train network false optimizer precision reproducible
    let (replayed, replayedLoss, launched, log) ←
      train network true optimizer precision reproducible
    unless eager == replayed && eagerLoss == replayedLoss && eagerLaunched == 0 &&
        replayedFour log do
      throw <| IO.userError s!"replay: training with replays differs or did not replay \
        ({label}, {launched} launches, {repr log.back?})"
  IO.println "replay: training with replays, also with dropout, has the parameter and loss bits of \
    training without: ok"
  unless ScalarTrainer.Replays.capacity < 5 do
    throw <| IO.userError "replay: the batch sizes of this check do not exceed the replays kept"
  let (eager, eagerLaunched, _) ← trainSizes false
  let (replayed, launched, log) ← trainSizes true
  -- Sizes 5, 4, 3 and 2 of the second half are still kept: each replays once, checked, without
  -- going on eagerly or missing a guard. Size 1 was dropped for size 5, so it records again.
  let replayedOnce (log : Array ((ℕ × Bool) × Replay.Stats)) (k size : ℕ) : Bool :=
    match log[k]? with
    | some (key, s) => key == (size, false) && s.ready && !s.stopped && s.records == 1 &&
        s.captures == 1 && s.replays == 1 && s.checked == 1 && s.divergences == 0 &&
        s.misses == 0
    | none => false
  let recordedAgain (log : Array ((ℕ × Bool) × Replay.Stats)) (k size : ℕ) : Bool :=
    match log[k]? with
    | some (key, s) => key == (size, false) && s.records == 1 && s.captures == 1 &&
        s.replays == 0 && 0 < s.deviceBytes
    | none => false
  unless eager == replayed && eagerLaunched == 0 && log.size == 10 &&
      [(5, 5), (6, 4), (7, 3), (8, 2)].all (fun (k, size) => replayedOnce log k size) &&
      recordedAgain log 9 1 do
    throw <| IO.userError s!"replay: training over five batch sizes differs or did not replay \
      ({launched} launches, {repr log})"
  IO.println s!"replay: training over five batch sizes, more than the \
    {ScalarTrainer.Replays.capacity} replays kept, has the bits of training without: ok"
  -- Replays that may hold no bytes: the trainer keeps only the replay of the step just run, so
  -- size 5, run twice in a row, replays, and the four sizes after it record again.
  let (bounded, _, boundedLog) ← trainSizes true (replayBytes? := some 0)
  unless eager == bounded && boundedLog.size == 10 && replayedOnce boundedLog 5 5 &&
      [(6, 4), (7, 3), (8, 2), (9, 1)].all (fun (k, size) => recordedAgain boundedLog k size) do
    throw <| IO.userError s!"replay: training with replays that may hold no bytes differs or \
      kept more than one replay ({repr boundedLog})"
  IO.println "replay: training with replays that may hold no bytes keeps only the replay of the \
    step just run and has the bits of training without: ok"
  for (label, network, reproducible) in [
      ("cuDNN", Batch.convNet, false), ("windows", Batch.convNet, true),
      ("cuDNN, two groups", groupedNet, false), ("windows, two groups", groupedNet, true)] do
    let (eager, eagerLoss, eagerLaunched, _) ← trainConv network false reproducible
    let (replayed, replayedLoss, launched, log) ← trainConv network true reproducible
    unless eager == replayed && eagerLoss == replayedLoss && eagerLaunched == 0 &&
        replayedFour log do
      throw <| IO.userError s!"replay: training a convolutional network with replays differs or \
        did not replay ({label}, {launched} launches, {repr log.back?})"
  IO.println "replay: training a convolutional network with replays, its convolutions run by \
    cuDNN or as products of their windows, in one group or two, has the bits of training \
    without: ok"
  runReuse

end TorchLeanTest.CUDA.Replay

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Replay
public import TorchLeanTest.CUDA.IndexData

/-!
# Index data, constants and masks on the device

`run` checks, on CUDA:

- Replay of a mask built on the device: a region of top-`k` row masks (`Buffer.topkMaskByRow`)
  replays with the bits of the calls run one by one.
- Replay of index data: a region of outer-sum gathers and ordered scatter-adds whose position
  vectors change at every region (as labels and token ids do) records once and replays every later
  region with the bits of the calls run one by one (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`
  re-stage their vectors), with repeated positions folded in update order; so does a region of
  maximum scatters at outer sums and their pullbacks, which form the positions once and read them
  twice (`Buffer.scatterExtremumOuter`, `Buffer.scatterExtremumOuterBackward`).
- The device cache of constants and masks (`Buffer.ofConstantIO`, `Buffer.ofMask`): the same array,
  or another with the same entries, uploads nothing the second time and reads back the same bits;
  other entries upload again; inside a replay region a mask whose entries change at every region
  still gives the eager bits.
- Training with replays engages and keeps the bits of training without them for a classifier against
  class indices (`Target.labels`, the cross-entropy's label gather), a GRU (one step of the scan per
  `Op.indexAt`), and a per-token classifier over an embedding table (a masked-language-model head).

`runNoTarget` checks on `device` that an objective with no target port (`Target.none`) trains with
the bits of the same objective written against a value target that it ignores, and on CUDA uploads
less per step.

These are runtime regressions of one build, not proofs.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.DeviceData
open TorchLean
open TorchLean.LibTorch
open TorchLeanTest.Harness (expect)
open TorchLeanTest.CUDA.Replay (now values bits loggedStep)
open TorchLeanTest.Harness.CUDA (uploadedBy)

/-- Gathers and scatters at the outer sums of `base` and `rest` on a 64-entry operand: a gather, an
ordered scatter-add of its result into the operand at the same positions (repeated ones among
them), and a gather of the scattered result at other positions. -/
def outerCalls (operand : Buffer) (base rest other : Array Nat) : IO Buffer := do
  let read ← now (Buffer.gatherOuter operand 64 base rest)
  let added ← now (Buffer.scatterAddOuter operand read 64 base rest)
  now (Buffer.gatherOuter added 64 other rest)

/-- The index vectors of region `step`: bases that change at every step and repeat positions. -/
def basesOf (step : Nat) : Array Nat :=
  (Array.range 6).map fun i => ((i * 7 + step * 5) % 9) * 4

/-- A region of `outerCalls` with new bases at every step agrees with the calls run one by one, and
every region after the first replays. -/
def checkOuterReplay : IO Unit := do
  let operand ← Buffer.ofFloatArrayIO (values 64 fun i => Float.sin (i.toFloat * 0.71) * 3)
  let rest : Array Nat := #[0, 1, 3]
  let replay ← Replay.new
  let mut same := true
  for step in [0:6] do
    let base := basesOf step
    let other := basesOf (step + 3)
    let expected ← bits (← outerCalls operand base rest other)
    replay.begin
    let out ← outerCalls operand base rest other
    let stands ← replay.finish
    same := same && stands && (← bits out) == expected
  let stats ← replay.stats
  expect s!"outer gathers and scatters: replays differ or did not replay: {repr stats}"
    (same && stats.records == 1 && stats.captures == 1 && stats.replays == 5 &&
      stats.divergences == 0)

/-- A maximum scatter of `values` at the outer sums of `base` and `rest` into a 64-entry operand
and its pullback at the cotangent `g` (`Buffer.scatterExtremumOuter`,
`Buffer.scatterExtremumOuterBackward`, whose positions are formed once and read twice): the
output and the two pullbacks. -/
def extremumCalls (operand values g : Buffer) (base rest : Array Nat) :
    IO (Buffer × Buffer × Buffer) := do
  let y ← now (Buffer.scatterExtremumOuter operand values 64 base rest true)
  let (dx, dv) ← now (Buffer.scatterExtremumOuterBackward operand values y g 64 base rest)
  pure (y, dx, dv)

/-- A region of `extremumCalls` with new bases at every step, repeated positions and ties among
the updates, agrees with the calls run one by one, and every region after the first replays. -/
def checkExtremumReplay : IO Unit := do
  let operand ← Buffer.ofFloatArrayIO (values 64 fun i => Float.ofNat (i % 5))
  let updates ← Buffer.ofFloatArrayIO (values 18 fun i => Float.ofNat ((i * 3) % 7))
  let g ← Buffer.ofFloatArrayIO (values 64 fun i => Float.cos (i.toFloat * 0.37))
  let rest : Array Nat := #[0, 1, 3]
  let replay ← Replay.new
  let mut same := true
  for step in [0:6] do
    let base := basesOf step
    let (y, dx, dv) ← extremumCalls operand updates g base rest
    let expected := (← bits y) ++ (← bits dx) ++ (← bits dv)
    replay.begin
    let (y, dx, dv) ← extremumCalls operand updates g base rest
    let stands ← replay.finish
    same := same && stands && (← bits y) ++ (← bits dx) ++ (← bits dv) == expected
  let stats ← replay.stats
  expect s!"scatter maximum and its pullback: replays differ or did not replay: {repr stats}"
    (same && stats.records == 1 && stats.captures == 1 && stats.replays == 5 &&
      stats.divergences == 0)

/-- Upload the mask in `mask` through the device cache when the action runs: the mask is read from
the reference first, so the upload, a pure native call, cannot happen when the action is built. -/
def uploadNow {s : Shape} (mask : IO.Ref (Tensor Bool s)) : IO Buffer := do
  let m ← mask.get
  now (uploadMask m .float32)

/-- A region of top-`k` row masks (`Buffer.topkMaskByRow`, `Op.topkMask`) of an operand uploaded
anew at every region, with ties and NaNs among its entries, records once and replays the later
regions with the bits of the calls run one by one. -/
def checkTopkReplay : IO Unit := do
  let replay ← Replay.new
  let mut same := true
  for step in [0:5] do
    let entries := values 96 fun i =>
      if i % 17 == 3 then 0.0 / 0.0 else Float.ofNat ((i * 7 + step * 5) % 11)
    let calls : IO Buffer := do
      let x ← Buffer.ofFloatArrayIO entries
      now (Buffer.topkMaskByRow x 8 12 3)
    let expected ← bits (← calls)
    replay.begin
    let out ← calls
    let stands ← replay.finish
    same := same && stands && (← bits out) == expected
  let stats ← replay.stats
  expect s!"top-k masks: replays differ or did not replay: {repr stats}"
    (same && stats.records == 1 && stats.captures == 1 && stats.replays == 4 &&
      stats.divergences == 0)

/-- The cache uploads an array once, by identity or by its entries, and a replay region of a mask
that changes at every region keeps the eager bits. -/
def checkCache : IO Unit := do
  -- Binary64, so every value reads back with its own bits; the same array in binary32 is
  -- another entry.
  let constant := values 4096 fun i => (i.toFloat - 2000) * 0.2575
  let (first, up₁) ← uploadedBy (Buffer.ofConstantIO constant .float64)
  let (again, up₂) ← uploadedBy (Buffer.ofConstantIO constant .float64)
  let copy := values 4096 fun i => (i.toFloat - 2000) * 0.2575
  let (equal, up₃) ← uploadedBy (Buffer.ofConstantIO copy .float64)
  let (other, up₄) ←
    uploadedBy (Buffer.ofConstantIO (values 4096 fun i => i.toFloat * 0.7717) .float64)
  let (_, up₅) ← uploadedBy (Buffer.ofConstantIO constant .float32)
  let expected := constant.data.map (·.toBits)
  expect s!"constant cache: uploads {up₁}, {up₂}, {up₃}, {up₄}, {up₅} bytes" (0 < up₁ &&
    up₂ == 0 && up₃ == 0 && 0 < up₄ && 0 < up₅)
  expect "constant cache: a cached constant reads back other bits"
    ((← bits first) == expected && (← bits again) == expected && (← bits equal) == expected &&
      (← bits other) != expected)
  -- A pattern no other check uploads, so the first upload is this check's. Its stride comes from
  -- a call the compiler cannot evaluate (`now`), once for each of the two masks, so `rebuilt` is
  -- another object with the same entries.
  let k₁ ← now 13
  let k₂ ← now 13
  let mask : Tensor Bool [32, 32] :=
    Tensor.ofCoordFn fun (r, c, _) => (r.val * k₁ + c.val * 7) % 29 < 11
  let rebuilt : Tensor Bool [32, 32] :=
    Tensor.ofCoordFn fun (r, c, _) => (r.val * k₂ + c.val * 7) % 29 < 11
  let maskRef ← IO.mkRef mask
  let (m₁, u₁) ← uploadedBy (uploadNow maskRef)
  let (m₂, u₂) ← uploadedBy (uploadNow (← IO.mkRef rebuilt))
  let (m₃, u₃) ← uploadedBy (uploadNow maskRef)
  let maskBits := (Array.range 1024).map fun k =>
    (if ((k / 32) * 13 + (k % 32) * 7) % 29 < 11 then (1 : Float) else 0).toBits
  expect s!"mask cache: uploads {u₁}, {u₂} and {u₃} bytes, and its values"
    (0 < u₁ && u₂ == 0 && u₃ == 0 && (← bits m₁) == maskBits && (← bits m₂) == maskBits &&
      (← bits m₃) == maskBits)
  -- In a region the mask is a staged upload: new entries at every region.
  let x ← Buffer.ofFloatArrayIO (values 1024 fun i => Float.cos (i.toFloat * 0.3))
  let replay ← Replay.new
  let mut same := true
  for step in [0:5] do
    let band ← IO.mkRef (Tensor.ofCoordFn (s := [32, 32]) fun (r, c, _) =>
      (r.val + c.val) % 5 != step)
    let calls : IO Buffer := do
      let m ← uploadNow band
      now (Buffer.mul x m)
    let expected ← bits (← calls)
    replay.begin
    let out ← calls
    let stands ← replay.finish
    same := same && stands && (← bits out) == expected
  let stats ← replay.stats
  expect s!"mask cache: a region of changing masks differs or did not replay: {repr stats}"
    (same && stats.replays == 4 && stats.divergences == 0)

/-- Train `network` five steps of six samples with replays on or off: the parameter bits, the last
loss and the graphs launched. -/
def trainWith {σ τ : Shape}
    (network : nn.Builder (nn.Sequential σ τ)) (config : Trainer.Config σ τ) (replay : Bool)
    (sample : Nat → Nat → config.target.Sample Float σ) :
    IO (Array UInt64 × UInt64 × Nat) := do
  let before ← Replay.launches
  let log ← IO.mkRef #[]
  let trainer := Trainer.create network
    { config with backend := .maintained .cuda, seed := 3, deterministic := true
                  optimizer := optim.adam { lr := 0.01 }, replay }
  let session ← trainer.open (step := loggedStep log)
  let mut loss : Float := 0
  for b in [0:5] do
    loss ← session.step (batch := true) (loss := true)
      ((Array.range 6).map fun i => sample b i)
  pure ((← session.state).bits, loss.toBits, (← Replay.launches) - before)

/-- A deterministic value in `[-1, 1)` for sample `i` of batch `b` at entry `j`. -/
def entry (b i j : Nat) : Float := (((b * 7 + i) * 37 + j * 11) % 17).toFloat / 8 - 1

/-- Replays engage for `network` against `target` and keep the bits of training without them. -/
def checkTraining {σ τ : Shape} (label : String)
    (network : nn.Builder (nn.Sequential σ τ)) (config : Trainer.Config σ τ)
    (sample : Nat → Nat → config.target.Sample Float σ) : IO Unit := do
  let (eagerBits, eagerLoss, eagerLaunches) ← trainWith network config false sample
  let (replayBits, replayLoss, launches) ← trainWith network config true sample
  expect s!"{label}: training with replays launched {launches} graphs, or changed the bits"
    (eagerLaunches == 0 && 0 < launches && replayBits == eagerBits && replayLoss == eagerLoss)
  IO.println s!"  {label}: replays launched {launches} graphs with the bits of eager training"

/-- The three trained models of the module docstring. -/
def checkTrainers : IO Unit := do
  -- A classifier against class indices: the loss gathers the logit of each label.
  checkTraining "classifier with labels"
    (nn.Sequential![nn.linear 4 16, nn.op .relu, nn.linear 16 3])
    { target := .labels [] [] 3, objective := .crossEntropy 0 } fun b i =>
      { input := Tensor.ofFn fun j => entry b i j.val
        target := Tensor.scalar ⟨(b + 2 * i) % 3, Nat.mod_lt _ (by decide)⟩ }
  -- A GRU over five steps and a linear read-out at every step.
  checkTraining "GRU"
    (nn.Sequential![nn.gru 5 3 8, nn.linear 8 2 (batchShape := [5])]) {} fun b i =>
      { input := Tensor.ofFlatFn fun j => entry b i j.val
        target := Tensor.ofFlatFn fun j => entry b (i + 1) j.val }
  -- A per-token classifier over an embedding table: one-hot tokens, the table, and logits over
  -- the vocabulary at each of eight positions against the token ids.
  checkTraining "masked-language-model head"
    (nn.Sequential![(nn.embedding 12 6).map (·.toSequential [8]),
      nn.linear 6 12 (batchShape := [8])])
    { target := .labels [8] [] 12, objective := .crossEntropy 1 } fun b i =>
      let token (j : Nat) : Nat := (b * 5 + i * 3 + j * 7) % 12
      { input := Tensor.ofCoordFn fun (p, v, _) => if v.val == token p.val then 1 else 0
        target := Tensor.ofFlatFn fun p => ⟨token p.val, Nat.mod_lt _ (by decide)⟩ }

/-- The checks of the module docstring on CUDA. -/
def run : IO Unit := do
  checkOuterReplay
  checkExtremumReplay
  checkTopkReplay
  checkCache
  checkTrainers
  IO.println "  device data: outer gathers and scatters replay, constants and masks upload once"

/-- Train the objective `‖output‖²` three steps on `device` against `target`, with each sample's
target filled in by `fill`: the parameter bits, the last loss and the bytes uploaded. -/
def trainObjective (device : Backend.Device) (target : autograd.Model.Target)
    (objective : autograd.Model.Loss [3] target) (fill : Nat → Nat → target.Tensor Float) :
    IO (Array UInt64 × UInt64 × Nat) := do
  let network : nn.Builder (nn.Sequential [4] [3]) :=
    nn.Sequential![nn.linear 4 8, nn.op .tanh, nn.linear 8 3]
  let trainer := Trainer.create network
    { backend := .maintained device, seed := 5, deterministic := true, target, objective
      optimizer := optim.adam { lr := 0.01 } }
  let session ← trainer.open
  let mut loss : Float := 0
  let mut uploaded := 0
  for b in [0:3] do
    let samples : Array (target.Sample Float [4]) := (Array.range 6).map fun i =>
      { input := Tensor.ofFn fun j => entry b i j.val, target := fill b i }
    let (l, up) ← uploadedBy (session.step (batch := true) (loss := true) samples)
    loss := l
    uploaded := uploaded + up
  pure ((← session.state).bits, loss.toBits, uploaded)

/-- `‖output‖²`, the sum of the squared entries of the output. -/
def squares {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m]
    [Ops (m := m) (α := α)] (output : Ops.Ref (m := m) (α := α) [3]) :
    m (Ops.Ref (m := m) (α := α) Shape.scalar) := do
  let squared ← Ops.apply (m := m) (α := α) (.mul (s := [3])) (output, output, ())
  nn.functional.sum (m := m) (α := α) squared

/-- `Target.none` trains with the bits of the value target its objective ignores, on `device`, and
uploads less on CUDA. -/
def runNoTarget (device : Backend.Device) : IO Unit := do
  let (noneBits, noneLoss, noneUp) ← trainObjective device .none
    (.custom "squares" fun {_} _ _ {_} _ _ output => squares output) fun _ _ => Tensor.scalar 0
  let (valueBits, valueLoss, valueUp) ← trainObjective device (.value [3])
    (.custom "squares" fun {_} _ _ {_} _ _ output _ => squares output)
    fun b i => Tensor.ofFn fun j => entry b (i + 2) j.val
  expect s!"no target on {device.cliName}: the bits differ from a value target it ignores"
    (noneBits == valueBits && noneLoss == valueLoss)
  if device == Backend.Device.cuda then
    expect s!"no target: uploaded {noneUp} bytes, not less than {valueUp} with a value target"
      (noneUp < valueUp)
  IO.println s!"  no target on {device.cliName}: trains as the objective of the output alone"

end TorchLeanTest.CUDA.DeviceData

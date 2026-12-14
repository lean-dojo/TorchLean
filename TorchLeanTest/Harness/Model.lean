/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Batteries.Data.Float.Rat
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.Trainer.Train
public import TorchLean.Tensor.ConfiguredBinary
public import TorchLeanTest.Harness.Gradient

/-!
# Training runs and exact values for model tests

`trainSession` is the one training loop of the model tests. It opens a trainer's session, from a
given state when there is one, measures the evaluation-mode mean loss, runs the full-batch optimizer
updates and measures it again, and keeps the session, from which a test reads predictions and
state. On request it also keeps the loss of every update and the held-out loss before the updates,
after `cudaSteps` of them and after the last.
`expectLearned` asserts with `Harness.checkTrained` that the losses are finite and that the final
one is below half of the initial one and below an absolute threshold, and `expectClassified` that
the session classifies every sample. A device run of the same training makes the same updates, and
`expectSameRun` compares its losses with the host run's before them, after `cudaSteps` of them and
after the last.

`Exact` reads a binary64 or binary128 value back as its rational, failing on an infinity or a NaN,
and `cast` rounds a rational once into a format: the reference runs of `Harness.Sequence` move
values between the formats this way.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Model

open TorchLean

open FloatLib.Floats (Binary128)

/-! ## Moving values between formats -/

/-- Deterministic test values at every shape, distinct across samples, channels and positions,
in `[-1, 1]`: entry `i` is `((37 i + phase) mod 101) / 50.5 - 1`. -/
def pattern {s : Shape} (phase : Nat) : Tensor Float s :=
  Tensor.ofFlatFn fun i => Float.ofNat ((i.val * 37 + phase) % 101) / 50.5 - 1.0

/-- The entries of a rational tensor rounded once into `β`. -/
def cast {β : Type} [Storage β] [RatCast β] {s : Shape} (x : Tensor ℚ s) : Tensor β s :=
  Tensor.map (fun (q : ℚ) => (q : β)) x

/-- `cast` on every tensor of a pack. -/
def castPack {β : Type} [Storage β] [RatCast β] {ss : List Shape} (p : TensorPack ℚ ss) :
    TensorPack β ss :=
  Pack.map (fun x => cast x) p

/-- A scalar whose finite values are rationals, with the name of its format for messages. -/
class Exact (β : Type) where
  /-- The rational value, or `none` for an infinity or a NaN. -/
  toRat? : β → Option ℚ
  /-- The format, for messages. -/
  name : String

instance : Exact Float := ⟨Float.toRat?, "binary64"⟩
instance : Exact Binary128 := ⟨FloatLib.Floats.ExecFloat.Binary.toRat?, "Binary128"⟩

/-- `x` as a rational, or the error that `label` is not finite, for the pure references. -/
def exactValue {β : Type} [Exact β] (label : String) (x : β) : Except String ℚ :=
  match Exact.toRat? x with
  | some q => pure q
  | none => throw s!"{label} in {Exact.name β} is not finite"

/-- `x` as a rational, failing with `label` when it is not finite. -/
def readValue {β : Type} [Exact β] (label : String) (x : β) : IO ℚ :=
  IO.ofExcept (exactValue label x)

/-- The values `xs` as rationals, failing with `label` on a value that is not finite. -/
def readValues {β : Type} [Exact β] (label : String) (xs : Array β) : IO (Array ℚ) :=
  xs.mapIdxM fun i value => readValue s!"{label}: entry {i}" value

/-- The entries of `x` as rationals, failing with `label` on a value that is not finite. -/
def readBack {β : Type} [Storage β] [Exact β] (label : String) {s : Shape} (x : Tensor β s) :
    IO (Array ℚ) :=
  readValues label x.toArray

/-- `x` as a tensor of rationals, failing with `label` on an entry that is not finite. With
`cast`, the way every check moves a value into its reference scalar: exactly into `ℚ`, rounded
once into a format. -/
def exactTensor {β : Type} [Storage β] [Exact β] (label : String) {s : Shape} (x : Tensor β s) :
    IO (Tensor ℚ s) := do
  let values ← readBack label x
  pure (Tensor.ofFlatFn fun i => values[i.val]!)

/-- `exactTensor` of every tensor of a pack, the `k`-th labeled as tensor `first + k`. -/
def exactPack {β : Type} [Storage β] [Exact β] (label : String) {ss : List Shape}
    (p : TensorPack β ss) (first : Nat := 0) : IO (TensorPack ℚ ss) :=
  match ss, p with
  | [], .nil => pure .nil
  | _ :: _, .cons x rest => do
      let head ← exactTensor s!"{label}, tensor {first}" x
      pure (.cons head (← exactPack label rest (first + 1)))

/-! ## Training -/

/-- The number of updates after which a CUDA run of a training is compared with its host run
(`expectSameRun`, `Harness.Sequence.compareOnCUDA`). Every operator, gradient and optimizer update
of the training has run on CUDA that many times, and a wrong one has moved the loss, which is still
far from its final value. `expectSameRun` compares the runs after the last update too;
`Harness.Sequence.compareOnCUDA` runs only this many, since every step on CUDA launches each
operation of each sample's forward and backward as its own kernels, about seven times the CPU's
cost per operation at these sizes. -/
def cudaSteps : Nat := 20

/-- The result of `trainSession`: the evaluation-mode mean loss over the samples before the
updates, after the first `cudaSteps` of them and after the last, the optional measurements the run
was asked to collect, and the session in which the updates ran. -/
structure Learned {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices) where
  /-- The mean loss before the first update. -/
  before : Float
  /-- The mean loss after `cudaSteps` updates, or after the last when there are fewer. -/
  early : Float
  /-- The mean loss after the last update. -/
  after : Float
  /-- With `history`, the training loss of each update, as the update reports it. -/
  updates : Array Float
  /-- With held-out samples, their mean loss before the first update, after `cudaSteps` updates (or
  after the last when there are fewer) and after the last. -/
  heldOut : Array Float
  /-- The session, holding the trained parameters. -/
  session : Trainer.Session trainer

/-- Open `trainer`, from `initialState?` when given, measure the mean loss over `samples`, run
`steps` updates, each on all the samples, measuring the mean loss after the first `cudaSteps` of
them, and measure it again. With `history`, every update reads its training loss back; with
`heldOut` samples, their mean loss is measured at the same three points. -/
def trainSession {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    (trainer : TorchLean.Trainer σ τ target indices)
    (samples : Array (target.Sample Float σ indices)) (steps : Nat)
    (heldOut : Array (target.Sample Float σ indices) := #[])
    (history : Bool := false)
    (initialState? : Option (TensorPack Float (Trainer.Model.stateShapes trainer.model)) := none) :
    IO (Learned trainer) := do
  let session ← trainer.open (initialState? := initialState?)
  let meanLoss (samples : Array (target.Sample Float σ indices)) : IO Float :=
    session.loss (Data.SampleStream.fromArray samples) (batch := true)
  let heldOutLoss : IO (Array Float) :=
    if heldOut.isEmpty then pure #[] else do pure #[← meanLoss heldOut]
  let update : IO (Array Float) :=
    if history then do pure #[← session.step samples (batch := true) (loss := true)]
    else do session.step samples (batch := true); pure #[]
  let before ← meanLoss samples
  let heldOutBefore ← heldOutLoss
  let first := min cudaSteps steps
  let mut updates := #[]
  for _ in [0:first] do
    updates := updates ++ (← update)
  let early ← meanLoss samples
  let heldOutEarly ← heldOutLoss
  for _ in [first:steps] do
    updates := updates ++ (← update)
  let after ← if first == steps then pure early else meanLoss samples
  let heldOutAfter ← if first == steps then pure heldOutEarly else heldOutLoss
  pure { before, early, after, updates, heldOut := heldOutBefore ++ heldOutEarly ++ heldOutAfter,
         session }

/-- Require both losses to be finite and the final one below half of the initial one and below
`threshold` (`Harness.checkTrained`). -/
def expectLearned {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices} (label : String)
    (run : Learned trainer) (steps : Nat) (threshold : Float) : IO Unit := do
  Harness.checkTrained s!"{label}, {steps} steps" run.before run.after threshold
  IO.println s!"  {label}: loss {run.before} -> {run.after} in {steps} steps (< {threshold})"

/-- The index of the largest entry of each row of the last axis of `values` (`Tensor.argmax`): the
first NaN, otherwise the first of the largest. An error unless that axis exists and is nonempty and
`values` has at least one row, so that a shape such as `[0, 3]` cannot pass a comparison of rows. -/
def argmaxRows {α : Type} [Storage α] [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)]
    {τ : Shape} (values : Tensor α τ) : Except String (Array Nat) :=
  if h : 0 < τ.rank then
    let last : Fin τ.rank := ⟨τ.rank - 1, by omega⟩
    if hpos : 0 < τ.extent last then
      if τ.size == 0 then .error s!"{τ} has no rows"
      else .ok ((Tensor.argmax values last false hpos).toArray.map (·.val))
    else .error s!"the rows of {τ} are empty"
  else .error "a scalar has no rows"

/-- The class of each row of a concrete target: the index of the largest entry of each row of the
last axis of a `value` target (`argmaxRows`), and the labels themselves of a `labels` target. A
trainer without a target has no classes to compare. -/
def targetRows : (target : autograd.Model.Target) → target.Tensor Float → Except String (Array Nat)
  | .value _, values => argmaxRows values
  | .labels .., labels => .ok (labels.toArray.map (·.val))
  | .none, _ => .error "a trainer without a target has no classes"

/-- Require the session to classify every one of the nonempty `samples` correctly: the largest
logit of each row of its prediction (`argmaxRows`) at the class of the target's row
(`targetRows`), one-hot weights or labels. The rows are those of the last axis of `τ`, whose extent
`classes` must be. -/
def expectClassified {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {trainer : TorchLean.Trainer σ τ target indices} (label : String)
    (session : Trainer.Session trainer) (samples : Array (target.Sample Float σ indices))
    (classes : Nat := τ.getLastD 0) : IO Unit := do
  expect s!"{label}: no samples to classify" !samples.isEmpty
  expect s!"{label}: {classes} classes, but the rows of {τ} have {τ.getLastD 0} entries"
    (τ.getLast? == some classes)
  let rows (result : Except String (Array Nat)) : IO (Array Nat) :=
    match result with
    | .ok labels => pure labels
    | .error message => throw <| IO.userError s!"{label}: {message}"
  let mut correct := 0
  for sample in samples do
    let prediction : Tensor Float τ ← session.predict sample.input
    if (← rows (argmaxRows prediction)) == (← rows (targetRows target sample.target)) then
      correct := correct + 1
  expect s!"{label}: {correct} of {samples.size} samples classified correctly"
    (correct == samples.size)
  IO.println s!"  {label}: all {samples.size} samples classified correctly"

/-- Require two runs of one training, on the host and on CUDA, to give finite losses within
`tolerance · max 1 |host|` of each other (`Harness.isClose`) before the first update, after
`cudaSteps` updates and after the last. The two runs must make the same updates. -/
def expectSameRun {σ τ : Shape} {target : autograd.Model.Target} {indices : Option Nat}
    {host device : TorchLean.Trainer σ τ target indices} (label : String)
    (cpu : Learned host) (cuda : Learned device) (tolerance : Float) : IO Unit := do
  for (name, h, d) in [("initial", cpu.before, cuda.before),
      (s!"after {cudaSteps} updates", cpu.early, cuda.early), ("final", cpu.after, cuda.after)] do
    unless isClose d h tolerance tolerance do
      throw <| IO.userError s!"{label}: {name} loss {d} on CUDA, {h} on the host \
        (tolerance {tolerance})"
  IO.println s!"  {label}: CUDA loss {cuda.before} -> {cuda.early} -> {cuda.after}, host \
    {cpu.before} -> {cpu.early} -> {cpu.after}, after {cudaSteps} updates and the last, within \
    {tolerance}"

/-- Fail unless the loss `after` on `device` is finite, below the loss `before` and below
`threshold`, under `name`; `steps`, when given, is the number of steps between the two. -/
def expectLower (name : String) (device : Backend.Device) (threshold before after : Float)
    (steps : Option Nat := none) : IO Unit := do
  unless after.isFinite && after < before && after < threshold do
    let taken := match steps with
      | some n => s!" after {n} steps"
      | none => ""
    throw <| IO.userError
      s!"{name} ({device.cliName}): loss {before} -> {after}{taken}, expected below {threshold}"
  IO.println s!"  {name} ({device.cliName}): loss {before} -> {after}"

end TorchLeanTest.Harness.Model

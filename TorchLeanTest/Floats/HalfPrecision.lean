/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Trainer
public import TorchLean.NN.Trainer.Constructor
public import TorchLean.NN.Trainer.Session
public import TorchLean.NN.Loss
public import TorchLean.NN.ScalarTrainer.EagerOps
public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.Layer.Norm

/-!
# Binary16 and bfloat16 scalars

The carriers are FloatLib's `Native.Half` and `Native.BFloat16`, whose words, conversions and
arithmetic FloatLib's own tests compare with its software formats. These checks cover what
TorchLean adds: checkpoint words round-trip, optimizer settings that leave their domain in a
16-bit format are rejected, the mixed-precision flags parse, training on the CPU keeps every
parameter in the format, where `.native` and `.ieee` arithmetic train to the same bits, and so does
a session that keeps `Half` at its boundary (`trainer.open (.cpu Half)`), and the summed
distillation loss of 65,536 rows, a count binary16 rounds to infinity, is zero. Batch norm's
running variance of a binary16 channel whose squares sum past the format's range, though its
variance does not, is that variance, and the running mean of one whose sum does, though its mean
does not, is that mean (`BatchNorm.runningStatistics`), on a session of any device
(`checkRunningVariance`).
-/

@[expose] public section

namespace TorchLeanTest.Floats.HalfPrecision
open TorchLean

open FloatLib.Floats.Native (Half BFloat16)

/-- A linear regression, trained with addition, subtraction, multiplication and division only. -/
def regression : nn.Builder (nn.Sequential [3] [2]) :=
  nn.Sequential![nn.linear 3 2]

/-- Five samples of a linear target. -/
def samples : Array (Sample.Supervised Float [3] [2]) :=
  (Array.range 5).map fun i =>
    let c (j : ℕ) : Float := ((i * 37 + j * 11) % 17).toFloat / 8 - 1
    { input := Tensor.ofFn fun j => c j.val
      target := Tensor.ofFn fun j => c j.val * 0.5 - c ((j.val + 1) % 3) }

/-- Three SGD steps on the CPU; the parameter bits and the last loss. -/
def train (arithmetic : Arithmetic) (precision : Precision) :
    IO (Array UInt64 × UInt64) := do
  let session ← (Trainer.create regression
    { arithmetic, precision, seed := 3, optimizer := optim.sgd { lr := 0.25 } }).open
  let mut loss : Float := 0
  for _ in [0:3] do
    loss ← session.step (batch := true) (loss := true) samples
  pure ((← session.state).bits, loss.toBits)

/-- Three SGD steps of a session that keeps `Half` throughout (`.cpu Half`) on the samples in
binary16; the parameter bits and the last loss, read back exactly as binary64. -/
def trainTyped : IO (Array UInt64 × UInt64) := do
  let session ← (Trainer.create regression
    { precision := .binary16, seed := 3, optimizer := optim.sgd { lr := 0.25 } }).open (.cpu Half)
  let typed :=
    samples.map (Sample.Supervised.map (Tensor.map Half.ofFloat) (Tensor.map Half.ofFloat))
  let mut loss := Half.ofFloat 0
  for _ in [0:3] do
    loss ← session.step (batch := true) (loss := true) typed
  pure (TensorPack.bits ((← session.state).map (Tensor.map Half.toFloat)), loss.toFloat.toBits)

/-- A `.cpu Half` session trains to the bits of the session whose configured scalar is native
binary16, and a typed session on CUDA is rejected before anything is instantiated. -/
def checkTyped : IO Unit := do
  unless (← trainTyped) == (← train .native .binary16) do
    throw <| IO.userError "a .cpu Half session and the configured binary16 session differ"
  match ← (Trainer.create regression { backend := .maintained .cuda }).open (.cpu Half)
      |>.toBaseIO with
  | .ok _ => throw <| IO.userError "a typed session opened on CUDA"
  | .error e =>
      unless (e.toString.splitOn "typed sessions require CPU").length == 2 do
        throw <| IO.userError s!"a typed session on CUDA was refused with: {e}"

/-- CPU training keeps every value in the format `name`, whose rounding of a binary64 value is
`round`, and native and FloatLib arithmetic agree. -/
def checkTraining (name : String) (round : Float → Float) (precision : Precision) : IO Unit := do
  let exact (bits : UInt64) := (round (Float.ofBits bits)).toBits == bits
  let native ← train .native precision
  unless native.1.all exact && exact native.2 do
    throw <| IO.userError s!"{name} training left values outside the format"
  unless (Float.ofBits native.2).isFinite do
    throw <| IO.userError s!"{name} training loss is {Float.ofBits native.2}"
  let ieee ← train .ieee precision
  unless ieee == native do
    throw <| IO.userError s!"{name}: native and IEEE training differ"
  let wide ← train .native .binary32
  if wide.1.all exact then
    throw <| IO.userError s!"binary32 training stayed in {name}"

/-- Opening a trainer in `precision` with `optimizer` fails, naming the format. -/
def expectRejected (precision : Precision) (optimizer : optim.Config)
    (what : String) : IO Unit := do
  match ← (Trainer.create regression { precision, optimizer }).open.toBaseIO with
  | .ok _ => throw <| IO.userError s!"{precision} accepted {what}"
  | .error error =>
      unless ((toString error).splitOn precision.cliName).length > 1 do
        throw <| IO.userError s!"{precision} rejection does not name the format: {error}"

/-- Coefficients that rounding to the format makes invalid are rejected before training: Adam's
default `eps` of `1e-8` is zero in binary16, and the second of its default `betas`, `0.999`, is one
in bfloat16. -/
def checkValidation : IO Unit := do
  expectRejected .binary16 (optim.adam { lr := 0.01 }) "Adam's eps 1e-8"
  expectRejected .bfloat16 (optim.adam { lr := 0.01 }) "Adam's betas.2 0.999"
  let halfAdam := optim.adam { lr := 0.01, eps := 1e-4 }
  discard <| (Trainer.create regression { precision := .binary16, optimizer := halfAdam }).open
  let brainAdam := optim.adam { lr := 0.01, betas := (0.9, 0.95) }
  discard <| (Trainer.create regression { precision := .bfloat16, optimizer := brainAdam }).open
  for (text, precision) in [("fp16", Precision.binary16), ("half", .binary16),
      ("bf16", .bfloat16), ("bfloat16", .bfloat16)] do
    let parsed := Precision.parse text
    unless parsed.toOption == some precision do
      throw <| IO.userError s!"--precision {text} does not parse"

/-- `Session.create` at the scalar `α` rejects `options`, which ask for the reproducible matrix
product in a 16-bit format, before it opens anything. -/
def refuseReproducible (α : Type) [Storage α] [TensorTransfer α] (options : Session.Config) :
    IO Unit := do
  match ← (Session.create (α := α) options).toBaseIO with
  | .ok _ => throw <| IO.userError "a session with a 16-bit reproducible matrix product opened"
  | .error error =>
      unless ((toString error).splitOn "reproducible matrix product").length > 1 do
        throw <| IO.userError s!"expected the reproducible matrix product's rejection, got: {error}"

/-- Mixed precision and loss scaling are rejected, before anything is instantiated, where they
cannot apply, and so is the reproducible matrix product in a 16-bit format, by a trainer and by
`Session.create`; `--mixed` parses. None of these opens a CUDA session. -/
def checkMixedValidation : IO Unit := do
  let refuse (config : Trainer.Config [3] [2]) (expected : String) : IO Unit := do
    match ← (Trainer.create regression config).open.toBaseIO with
    | .ok _ => throw <| IO.userError s!"a trainer that should fail with `{expected}` opened"
    | .error error =>
        unless ((toString error).splitOn expected).length > 1 do
          throw <| IO.userError s!"expected a rejection mentioning `{expected}`, got: {error}"
  refuse { mixed := some .bfloat16 } "needs CUDA"
  refuse { backend := .maintained .cuda, mixed := some .binary32 } "not narrower"
  refuse { backend := .maintained .cuda, precision := .bfloat16, mixed := some .binary16 }
    "not narrower"
  refuse { backend := .maintained .cuda, precision := .binary16, mixed := some .binary32 }
    "not narrower"
  refuse { backend := .maintained .cuda, mixed := some .binary16, reproducibleMatmul := true }
    "reproducible matrix product"
  refuseReproducible Half { backend := .maintained .cuda, reproducibleMatmul := true }
  refuseReproducible BFloat16 { backend := .maintained .cuda, reproducibleMatmul := true }
  refuseReproducible Float
    { backend := .maintained .cuda, mixed := some .bfloat16, reproducibleMatmul := true }
  refuse { lossScale := 0 } "finite and positive"
  refuse { lossScale := 1024 } "CUDA training only"
  match Trainer.RunConfig.parse ["--mixed", "bf16", "--precision", "binary64"] with
  | .ok (run, []) =>
      unless run.mixed == some .bfloat16 && run.precision == .binary64 do
        throw <| IO.userError "--mixed bf16 --precision binary64 parsed to other settings"
  | _ => throw <| IO.userError "--mixed bf16 does not parse"

/-- Checkpoint words round-trip, and a noncanonical NaN word is rejected. -/
def checkEncoding : IO Unit := do
  for w in [0x0001, 0x03ff, 0x3c00, 0x7bff, 0x7c00, 0x8000, 0xfbff, 0x7e00] do
    let x := Half.ofBits (UInt16.ofNat w)
    let decoded : Except String Half :=
      Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x)
    unless (decoded.toOption.map Half.toBits) == some x.toBits do
      throw <| IO.userError s!"binary16 checkpoint word {w} does not round-trip"
    let y := BFloat16.ofBits (UInt16.ofNat w)
    let decoded : Except String BFloat16 :=
      Checkpoint.Encoding.decode (Checkpoint.Encoding.encode y)
    unless (decoded.toOption.map BFloat16.toBits) == some y.toBits do
      throw <| IO.userError s!"bfloat16 checkpoint word {w} does not round-trip"
  if (Checkpoint.Encoding.decode (α := Half) (0x7c01 : Nat)).toOption.isSome then
    throw <| IO.userError "binary16 checkpoints accepted a noncanonical NaN"

/-- `Loss.distill` at `.sum` on a CPU session at `rows` rows of one class and zero student and
teacher logits: the loss and the student's gradient. -/
@[noinline, nospecialize] def distillSumAt {α : Type} [Storage α] [Context α] [TensorTransfer α]
    (rows : Nat) : IO (α × Tensor α [rows, 1]) := do
  let session ← Session.create (α := α) { backend := .maintained .cpu }
  let student ← session.input (Tensor.full [rows, 1] (0 : α)) (requiresGrad := true)
  let teacher ← session.input (Tensor.full [rows, 1] (0 : α))
  let loss ← Loss.distill (m := SessionM α) (α := α) 1 student teacher .sum session
  let gradients ← session.backwardDenseAll loss (Tensor.scalar 1)
  pure ((← session.getValue loss).item, ← Session.grad gradients student)

/-- `distillSumAt` in binary16. Every row's cross-entropy is zero, so the sum is a zero, and the
student's gradient is zero. At the 65,536 rows of `run` the row count rounds to infinity in
binary16, so a sum recovered from the mean by multiplying with the count would be a NaN. -/
def checkDistillSum (rows : Nat) : IO Unit := do
  let (value, gradient) ← distillSumAt (α := Half) rows
  unless value == 0 do
    throw <| IO.userError
      s!"binary16 summed distillation loss of {rows} zero rows is {value.toFloat}, not zero"
  unless (Tensor.toArray gradient).all (· == 0) do
    throw <| IO.userError s!"binary16 summed distillation gradient of {rows} zero rows is not zero"

/-- The running mean and variance after the buffer update of `nn.Layer.batchNorm n 1 []` at
momentum `1` (through its eager hook, as a training step runs it, `BatchNorm.runningStatistics`) on
the one binary16 channel `x` of `n` entries, on a session of `device`, read back as `Float`. -/
def runningStatisticsOf (device : Backend.Device) {n : Nat} (x : Tensor Half [n, 1]) :
    IO (Float × Float) := do
  let layer := nn.Layer.batchNorm n 1 [] (momentum := 1)
  let session ← Session.create (α := Half) { backend := .maintained device }
  let half {s : Shape} (t : Tensor Float s) : Tensor Half s := Tensor.map Half.ofFloat t
  match layer.initState with
  | .cons weight (.cons bias (.cons mean (.cons variance (.cons momentum .nil)))) =>
    let weight ← Param.create (half weight)
    let bias ← Param.create (half bias)
    let mean ← Param.create (half mean) (requiresGrad := false)
    let variance ← Param.create (half variance) (requiresGrad := false)
    let momentum ← Param.create (half momentum) (requiresGrad := false)
    let refs : Pack (TensorRef Half) layer.stateShapes :=
      .cons (← session.use weight) (.cons (← session.use bias) (.cons (← session.use mean)
        (.cons (← session.use variance) (.cons (← session.use momentum) .nil))))
    let input ← session.input x
    ReaderT.run (layer.bufferEffect.observe (m := SessionM Half) (α := Half) layer.roles .train
      refs input) session
    Param.syncToHost mean
    Param.syncToHost variance
    pure (((← Param.getHostValue mean).toArray[0]!).toFloat,
      ((← Param.getHostValue variance).toArray[0]!).toFloat)
  | _ => throw <| IO.userError "batch norm: unexpected state layout"

/-- Batch norm's running statistics of two binary16 channels, on a session of `device`
(`runningStatisticsOf`). One of 2,048 entries `±8`: the squares sum to 131,072, past binary16's
largest value 65,504, in the CPU's left fold as in the device's sum, while the variance is `64`, so
the running variance is `64` unbiased by `2048 / 2047`, which rounds to `1 + 2^-10`, within `0.1`,
and the running mean is zero; the scaled squares are ones, whose sum `2048` binary16 holds exactly.
One of the two entries `40000`: their sum overflows, so the plain mean is infinite, while the mean
is `40000`, which binary16 holds, and the variance is zero; the scaled entries are ones. -/
def checkRunningVariance (device : Backend.Device) : IO Unit := do
  let magnitude := Half.ofFloat 8
  let x : Tensor Half [2048, 1] := Tensor.ofFlatFn fun i =>
    if i.val % 2 == 0 then magnitude else -magnitude
  let (meanValue, varianceValue) ← runningStatisticsOf device x
  unless meanValue == 0 && Float.abs (varianceValue - 64) < 0.1 do
    throw <| IO.userError s!"binary16 running statistics on {repr device}: mean {meanValue}, \
      variance {varianceValue}, not 0 and 64"
  let large : Tensor Half [2, 1] := Tensor.ofFlatFn fun _ => Half.ofFloat 40000
  let (meanValue, varianceValue) ← runningStatisticsOf device large
  unless meanValue == 40000 && varianceValue == 0 do
    throw <| IO.userError s!"binary16 running statistics of a row whose sum overflows on \
      {repr device}: mean {meanValue}, variance {varianceValue}, not 40000 and 0"

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "== binary16 and bfloat16 scalars =="
  checkDistillSum 65536
  checkRunningVariance .cpu
  checkEncoding
  checkValidation
  checkMixedValidation
  checkTraining "binary16" (fun x => (Half.ofFloat x).toFloat) .binary16
  checkTraining "bfloat16" (fun x => (BFloat16.ofFloat x).toFloat) .bfloat16
  checkTyped
  IO.println "  distillation sum, running variance, checkpoints, validation, mixed-precision \
    settings, CPU training and typed sessions: ok"

end TorchLeanTest.Floats.HalfPrecision

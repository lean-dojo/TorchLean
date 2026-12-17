/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Training.Reporting -- shake: keep
public import TorchLean.NN.CLI.Command -- shake: keep
public import TorchLean.NN.Data.Loader
public import TorchLean.NN.Trainer.StepLog

/-!
# Training Command-Line Options

Command-line options shared by the runnable training programs. `RunOptions` holds the step count,
the minibatch size (`--batch-size`, the batch axis a command builds its model with), the number of
minibatches accumulated into one update (`--accumulate`), the log destination, CUDA allocator
sampling and the replay flags of `ReplayOptions`, and `OptimizerOptions` adds a learning rate.
Model definitions and `Trainer.train` do not depend on these records.

`ReplayOptions` are the flags that let another framework repeat a run update for update:
`--save-init PATH` (the state before the first update), `--batch-order PATH` (the sample indices of
every minibatch, `Data.readBatchOrder`) and `--metrics-out DIR` (a `Trainer.StepLog`: the loss of
every update with its binary64 bits, the held-out metrics and the median update time). A command
that parses `RunOptions` and trains with `Trainer.train` takes them (`RunOptions.toTrainOptions`
hands them on), one whose own training loop does not refuses them (`RunOptions.requireNoReplay`),
and a command with its own training loop parses those it takes with `ReplayOptions.parse`.
-/

@[expose] public section

namespace TorchLean.CLI.Training

/-- The replay flags of a training command (see the module docstring). -/
structure ReplayOptions where
  /-- `--save-init PATH`: where to write the state before the first update. -/
  saveInit? : Option System.FilePath := none
  /-- `--batch-order PATH`: the batch-order file whose groups are the minibatches. -/
  batchOrder? : Option System.FilePath := none
  /-- `--metrics-out DIR`: the directory of the per-update log. -/
  metricsOut? : Option System.FilePath := none
  /-- `--steps N` of a command with its own training loop: an update budget below the batch
  order's length. `RunOptions.parse` reads `--steps` into `RunOptions.steps` itself, and leaves this
  `none`. -/
  steps? : Option Nat := none
deriving Repr

namespace ReplayOptions

/-- Parse the flags a command takes (`--save-init`, `--batch-order`, `--metrics-out`, `--steps`,
each unless its argument is `false`), and return the other arguments. A flag the command does not
take stays among them, so a command that refuses unknown arguments refuses it rather than running
without it. `--steps 0` is an error: a run of no update has no losses or metrics to report. -/
def parse (arguments : List String) (saveInit batchOrder metricsOut steps : Bool := true) :
    Except String (ReplayOptions × List String) := do
  let take (wanted : Bool) (flag : String) (arguments : List String) :=
    if wanted then CLI.takePathFlag? arguments flag else pure (none, arguments)
  let (saveInit?, arguments) ← take saveInit "save-init" arguments
  let (batchOrder?, arguments) ← take batchOrder "batch-order" arguments
  let (metricsOut?, arguments) ← take metricsOut "metrics-out" arguments
  let (steps?, arguments) ← if steps then CLI.takeNatFlag? arguments "steps" else
    pure (none, arguments)
  if steps? == some 0 then
    throw "--steps must be > 0"
  pure ({ saveInit?, batchOrder?, metricsOut?, steps? }, arguments)

/-- The batch-order file, for a command that trains only on given minibatches; without
`--batch-order` this is an error naming `exeName`. -/
def requireOrder (exeName : String) (options : ReplayOptions) : IO System.FilePath :=
  match options.batchOrder? with
  | some path => pure path
  | none => throw <| IO.userError s!"{exeName}: --batch-order PATH is required"

/-- The minibatches of the batch-order file at `batch` samples each (`--batch-order` required),
the first `--steps` of them when that is smaller than the file. -/
def readOrder (exeName : String) (options : ReplayOptions) (batch : Nat) :
    IO (Array (Array Nat)) := do
  let order ← Data.readBatchOrder (← options.requireOrder exeName) batch
  pure <| match options.steps? with
    | some steps => order.extract 0 steps
    | none => order

/-- The number of updates of a run with `available` minibatches: `--steps` when it is smaller. -/
def budget (options : ReplayOptions) (available : Nat) : Nat :=
  min available (options.steps?.getD available)

/-- Open the per-update log in `--metrics-out DIR`, or in `defaultDir` without the flag. -/
def openLog (options : ReplayOptions) (defaultDir : System.FilePath := "train-metrics")
    (warmup : Nat := 20) : IO Trainer.StepLog :=
  Trainer.StepLog.open (options.metricsOut?.getD defaultDir) warmup

end ReplayOptions

/-- Step, batching, logging, and allocator-reporting options for a training command. -/
structure RunOptions where
  /-- Number of optimizer updates. -/
  steps : Nat
  /-- Samples in one minibatch: the extent of the batch axis a command builds its model and data
  batches with, so one forward and backward pass covers them all. -/
  batchSize : Nat := 1
  /-- Minibatches whose gradients are averaged into one optimizer update, one after another at the
  same parameters (`Trainer.TrainOptions.samplesPerStep`). -/
  accumulate : Nat := 1
  /-- Destination for the JSON training log. -/
  logDestination : Trainer.LogDestination
  /--
  Number of completed steps between CUDA allocator samples. With `0`, `Trainer.Memory.cadence`
  samples every `steps / 10` steps on CUDA runs of at least 1000 steps and never otherwise.
  -/
  cudaMemorySampleEvery : Nat := 0
  /-- The replay flags. -/
  replay : ReplayOptions := {}
deriving Repr

namespace RunOptions

/--
Parse `--log`, `--steps`, `--batch-size`, `--accumulate`, `--cuda-mem-watch` and the replay flags
(`ReplayOptions.parse`) and return the other arguments. A zero batch size or accumulation count is
an error, and so is a zero step count unless `allowZeroSteps` is set.
-/
def parse
    (exeName : String)
    (arguments : List String)
    (defaultLogPath : System.FilePath)
    (defaultSteps : Nat := 1)
    (defaultBatchSize : Nat := 1)
    (allowZeroSteps : Bool := false) :
    Except String (RunOptions × List String) := do
  let (logRaw?, arguments) ← CLI.takeFlagValue? arguments "log"
  let (steps, arguments) ← CLI.takeNatFlag arguments "steps" (default := defaultSteps)
  let (batchSize?, arguments) ← CLI.takeNatFlag? arguments "batch-size"
  let (accumulate, arguments) ←
    CLI.takePositiveNatFlag arguments exeName "accumulate" (default := 1)
  let (cudaMemorySampleEvery?, arguments) ← CLI.takeNatFlag? arguments "cuda-mem-watch"
  let (replay, arguments) ← ReplayOptions.parse arguments (steps := false)
  if !allowZeroSteps && steps = 0 then
    throw s!"{exeName}: --steps must be > 0"
  let batchSize := batchSize?.getD defaultBatchSize
  if batchSize = 0 then
    throw s!"{exeName}: --batch-size must be > 0"
  let logDestination :=
    Trainer.LogDestination.resolve (.jsonFile defaultLogPath) logRaw?
  pure
    ({ steps, batchSize, accumulate, logDestination,
       cudaMemorySampleEvery := cudaMemorySampleEvery?.getD 0, replay }, arguments)

/-- Fail unless the parsed `--batch-size` is `batch`, for a command whose model is built at the
fixed batch `batch`: accumulation over minibatches is `--accumulate`, not a batch size. -/
def requireBatch (exeName : String) (options : RunOptions) (batch : Nat) : IO Unit := do
  unless options.batchSize == batch do
    throw <| IO.userError <|
      s!"{exeName}: the model's batch is fixed at {batch}, so --batch-size {options.batchSize} " ++
        "cannot be used; --accumulate N averages N minibatches into one update"

/-- Fail when a replay flag (`--save-init`, `--batch-order`, `--metrics-out`) was given, for a
command whose own training loop does not take them, so that such a request is refused rather than
run without them. Commands that train with `Trainer.train` pass them on (`toTrainOptions`). -/
def requireNoReplay (exeName : String) (options : RunOptions) : IO Unit := do
  let replay := options.replay
  if replay.saveInit?.isSome || replay.batchOrder?.isSome || replay.metricsOut?.isSome then
    throw <| IO.userError <|
      s!"{exeName}: --save-init, --batch-order and --metrics-out are not supported by this " ++
        "command's training loop"

/-- Fail when `--accumulate` is above `1`, for a command whose training loop takes one minibatch
per update, so that such a request is refused rather than run without accumulation. -/
def requireNoAccumulation (exeName : String) (options : RunOptions) : IO Unit := do
  unless options.accumulate == 1 do
    throw <| IO.userError <|
      s!"{exeName}: --accumulate {options.accumulate} is not supported by this command's " ++
        "training loop, which takes one minibatch per update"

end RunOptions

/-- Training command options that also select a learning rate. -/
structure OptimizerOptions extends RunOptions where
  /-- Learning rate passed to the command's optimizer constructor. -/
  lr : Float
deriving Repr

namespace OptimizerOptions

/-- Parse the run options, then a finite positive `--lr` that defaults to `defaultLr`. -/
def parse
    (exeName : String)
    (arguments : List String)
    (defaultLogPath : System.FilePath)
    (defaultSteps : Nat := 1)
    (defaultLr : Float := 1e-3)
    (defaultBatchSize : Nat := 1)
    (allowZeroSteps : Bool := false) :
    Except String (OptimizerOptions × List String) := do
  let (run, arguments) ←
    RunOptions.parse exeName arguments defaultLogPath
      (defaultSteps := defaultSteps)
      (defaultBatchSize := defaultBatchSize)
      (allowZeroSteps := allowZeroSteps)
  let (lr, arguments) ←
    CLI.takePositiveFloatFlag arguments exeName "lr" (default := defaultLr)
  pure
    ({ toRunOptions := run, lr }, arguments)

end OptimizerOptions

end TorchLean.CLI.Training

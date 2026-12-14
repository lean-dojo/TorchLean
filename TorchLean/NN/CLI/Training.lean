/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Training.Reporting -- shake: keep
public import TorchLean.NN.CLI.Command -- shake: keep

/-!
# Training Command-Line Options

Command-line options shared by the runnable training programs. `RunOptions` holds the step count,
the minibatch size (`--batch-size`, the batch axis a command builds its model with), the number of
minibatches accumulated into one update (`--accumulate`), the log destination and CUDA allocator
sampling, and `OptimizerOptions` adds a learning rate. Model definitions and `Trainer.train` do not
depend on these records.
-/

@[expose] public section

namespace TorchLean.CLI.Training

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
deriving Repr

namespace RunOptions

/--
Parse `--log`, `--steps`, `--batch-size`, `--accumulate` and `--cuda-mem-watch` and return the
other arguments. A zero batch size or accumulation count is an error, and so is a zero step count
unless `allowZeroSteps` is set.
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
  if !allowZeroSteps && steps = 0 then
    throw s!"{exeName}: --steps must be > 0"
  let batchSize := batchSize?.getD defaultBatchSize
  if batchSize = 0 then
    throw s!"{exeName}: --batch-size must be > 0"
  let logDestination :=
    Trainer.LogDestination.resolve (.jsonFile defaultLogPath) logRaw?
  pure
    ({ steps, batchSize, accumulate, logDestination,
       cudaMemorySampleEvery := cudaMemorySampleEvery?.getD 0 }, arguments)

/-- Fail unless the parsed `--batch-size` is `batch`, for a command whose model is built at the
fixed batch `batch`: accumulation over minibatches is `--accumulate`, not a batch size. -/
def requireBatch (exeName : String) (options : RunOptions) (batch : Nat) : IO Unit := do
  unless options.batchSize == batch do
    throw <| IO.userError <|
      s!"{exeName}: the model's batch is fixed at {batch}, so --batch-size {options.batchSize} " ++
        "cannot be used; --accumulate N averages N minibatches into one update"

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

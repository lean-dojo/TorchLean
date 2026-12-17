/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Training
public import TorchLean.NN.Module.Command
public import TorchLean.NN.Trainer.Run

/-!
# Trainer Runtime Flags

Command-line parsing for `Trainer.RunConfig`, for applications that accept training runtime
settings. `Trainer.RunConfig.parse` reads the flags `--arithmetic`, `--precision`, `--mixed`,
`--device` and `--show-backend` and returns every other argument to the caller; `--mixed bfloat16`
or `--mixed binary16` selects the compute format of mixed precision (`RunConfig.mixed`).
`Trainer.RunConfig.parseCommandLine` parses a whole command line, and
`CLI.Training.RunOptions.toTrainOptions` builds the options that `Trainer.train` takes.
-/

@[expose] public section

namespace TorchLean.Trainer.RunConfig

/-- Parse the runtime flags in `arguments` over `base` and return the configuration together with
the unused arguments. A setting without a flag keeps its value from `base`.

A `--device` flag selects the maintained profile of that device in place of `base`'s backend.
Complex arithmetic is rejected.
-/
def parse (arguments : List String) (base : Trainer.RunConfig := {}) :
    Except String (Trainer.RunConfig × List String) := do
  let (selection, remainingArguments) ←
    CLI.RuntimeFlags.parse arguments base.arithmetic base.precision
  let (mixedText?, remainingArguments) ← CLI.takeFlagValue? remainingArguments "mixed"
  let mixed ← match mixedText? with
    | some text => some <$> Precision.parse text
    | none => pure base.mixed
  if selection.arithmetic == .complex then
    throw <|
      "TorchLean.Trainer: supervised training supports native or IEEE arithmetic; " ++
        "complex arithmetic requires an explicit complex-valued training API"
  let backend : Backend.Selection :=
    if CLI.isFlagPresent arguments "device" then .maintained selection.device else base.backend
  pure
    ({ base with
        arithmetic := selection.arithmetic
        precision := selection.precision
        mixed
        backend
        showBackend := selection.showBackend || base.showBackend },
      remainingArguments)

/-- Parse a complete command line over `base`, raising an `IO.userError` prefixed with `exeName`
for invalid or unused arguments. -/
def parseCommandLine
    (exeName : String) (arguments : List String) (base : Trainer.RunConfig := {}) :
    IO Trainer.RunConfig := do
  let (config, remainingArguments) ← CLI.orThrow exeName (parse arguments base)
  CLI.requireNoArgs exeName remainingArguments
  pure config

end TorchLean.Trainer.RunConfig

namespace TorchLean.CLI.Training.RunOptions

/-- Build the `Trainer.TrainOptions` that `Trainer.train` takes from parsed run options. The step
count, the accumulated minibatches per update (`samplesPerStep := runOptions.accumulate`), the log
destination and CUDA memory sampling interval come from `runOptions`; the minibatch size is the
command's to build its model and data with. The replay flags become `saveInitial?`, `batchOrder?`
and `stepLog?`. `enableLog := false` disables the log, and `logEvery`, `logTitle` and `logNotes`
pass through. -/
def toTrainOptions
    (runOptions : CLI.Training.RunOptions)
    (enableLog : Bool := true)
    (logEvery : Nat := 0)
    (logTitle : String := "Training")
    (logNotes : Array String := #[]) :
    Trainer.TrainOptions :=
  { steps := runOptions.steps
    samplesPerStep := runOptions.accumulate
    logDestination := if enableLog then runOptions.logDestination else .disabled
    logEvery
    cudaMemorySampleEvery := runOptions.cudaMemorySampleEvery
    saveInitial? := runOptions.replay.saveInit?
    batchOrder? := runOptions.replay.batchOrder?
    stepLog? := runOptions.replay.metricsOut?
    logTitle
    logNotes }

end TorchLean.CLI.Training.RunOptions

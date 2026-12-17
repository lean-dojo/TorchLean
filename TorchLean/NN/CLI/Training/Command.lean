/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Trainer

/-!
# Training Application Commands

`runWithParser` runs every training command: after the runtime flags it reads the command's flags
with the command's parser, rejects a leftover argument, and prints the result of the training
callback. A training application that describes itself in a `Command` (defaults, a data-flag parser
and a training callback) runs by `Command.run`, whose parser reads the data flags and then the
shared training flags, with the command's help text and banner.
-/

@[expose] public section

namespace TorchLean.CLI.Training

/-- Run a training command: after the runtime flags `parseFlags` reads the command's flags, a
leftover argument is an error, and `print` reports what `train` returns. `precision` is the format
the command computes in, the only value its `--precision` accepts
(`CLI.Command.Config.precision`), and `requirements` the device it runs on, the default of
`--device` and the only value it accepts (`CLI.Command.Requirements`). -/
def runWithParser {φ ρ : Type}
    (exeName : String)
    (args : List String)
    (parseFlags : List String → Except String (φ × List String))
    (banner : Session.Config → String)
    (train : Session.Config → φ → IO ρ)
    (print : ρ → IO Unit)
    (usage? : Option String := none)
    (precision : Precision := .binary32)
    (requirements : CLI.Command.Requirements := {}) :
    IO UInt32 :=
  CLI.Command.run
    (config := { banner? := some banner, usage?, printSuccess := true, precision, requirements })
    exeName args
    (fun runtime rest => do
      let (flags, rest) ← CLI.orThrow exeName <| parseFlags rest
      CLI.requireNoArgs exeName rest
      print (← train runtime flags))

/--
Configuration of a training command for `Command.run`.

The application supplies its defaults, a data-flag parser and the training callback. `Command.run`
adds the training flags, the help output and the banner.
-/
structure Command (δ : Type) where
  /-- CLI subcommand name, for example `rnn`. -/
  exeName : String
  /-- Default JSON log path used when `--log` is omitted. -/
  defaultLogPath : System.FilePath
  /-- Default number of optimizer steps when `--steps` is omitted. -/
  defaultSteps : Nat
  /-- Learning rate used when `--lr` is omitted. -/
  defaultLr : Float
  /-- Model description used in banners. -/
  description : String
  /-- Command-specific data flags, rendered by `--help`. -/
  dataOptions : Array String := #[]
  /-- Parse the data flags and return the rest, which still holds the training flags. -/
  parseData : List String → Except String (δ × List String)
  /-- Training body, called once the runtime, data and training flags are parsed. -/
  train : Session.Config → δ → CLI.Training.OptimizerOptions → IO Unit

/-- The training flags `CLI.Training.OptimizerOptions.parse` accepts (with the replay flags of
`CLI.Training.ReplayOptions`), with defaults when given. -/
def OptimizerOptions.help (defaultSteps? : Option Nat := none)
    (defaultLr? : Option Float := none) : Array String :=
  let steps := defaultSteps?.elim "" fun steps => s!" (default: {steps})"
  let rate := defaultLr?.elim "" fun rate => s!" (default: {rate})"
  #[ s!"  --steps N          optimizer updates{steps}"
   , "  --batch-size N     samples per minibatch, the model's batch axis (default: 1)"
   , "  --accumulate N     minibatches averaged into one update (default: 1)"
   , s!"  --lr X             learning rate{rate}"
   , "  --log PATH|false   write a TrainLog JSON, or disable logging"
   , "  --cuda-mem-watch N sample CUDA allocator state every N updates"
   , "  --save-init PATH   write the state before the first update"
   , "  --batch-order PATH minibatches from a file of uint32 sample indices"
   , "  --metrics-out DIR  per-update losses in DIR/log.jsonl, median time in DIR/result.json" ]

/--
Help text for a training command: its usage line, its data flags, the training flags, and the
runtime flags the shared runner parses. Every training command prints this layout.
-/
def helpText (exeName : String) (dataOptions : Array String)
    (trainingOptions : Array String := OptimizerOptions.help)
    (description? : Option String := none) :
    String :=
  let title := description?.elim #[] fun description => #[s!"{exeName}: {description}", ""]
  let dataSection := if dataOptions.isEmpty then #[] else #["", "Data:"] ++ dataOptions
  String.intercalate "\n" <|
    (title ++ #[s!"Usage: scripts/lake.sh exe torchlean {exeName} [options]"] ++ dataSection ++
      #["", "Training:"] ++ trainingOptions ++
      #[ ""
       , "Runtime:"
       , s!"  --device auto|{Backend.Device.choices}"
       , "  --arithmetic native"
       , "  --seed N           runtime seed (default: 0)"
       , "  --show-backend     print backend capsules as they are selected" ]).toList

/-- Help text for `config`, showing its default step count and learning rate. -/
def Command.usage {δ : Type} (config : Command δ) : String :=
  helpText config.exeName config.dataOptions
    (OptimizerOptions.help (some config.defaultSteps) (some config.defaultLr))
    (description? := some config.description)

/--
Run the training command that `config` describes, in native arithmetic only, by `runWithParser`.
After the runtime flags, `parseData` reads the data flags and `CLI.Training.OptimizerOptions.parse`
the training flags, and a leftover argument is an error.
-/
def Command.run {δ : Type} (config : Command δ) (args : List String) : IO UInt32 :=
  runWithParser config.exeName args
    (fun rest => do
      let (data, rest) ← config.parseData rest
      let (training, rest) ←
        CLI.Training.OptimizerOptions.parse config.exeName rest config.defaultLogPath
          (defaultSteps := config.defaultSteps) (defaultLr := config.defaultLr)
      pure ((data, training), rest))
    (fun runtime => s!"{config.exeName}: {config.description} (device={runtime.device.cliName})")
    (fun runtime (data, training) => config.train runtime data training) pure
    (usage? := some (Command.usage config))

end TorchLean.CLI.Training

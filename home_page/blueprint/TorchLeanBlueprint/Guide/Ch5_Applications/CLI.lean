import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the commands of the `torchlean` and `verify` executables. -/

#doc (Manual) "Command-Line Reference" =>
%%%
tag := "cli"
%%%

TorchLean has two executables. `torchlean` runs the example models, demonstrations and data checks,
and `verify` runs verification workflows and artifact checkers:

```
# Replace the placeholders with a registered command and its
# own flags.
scripts/lake.sh exe torchlean <example> [flags...]
scripts/lake.sh exe verify -- <tool> [args...]
```

Both dispatch tables are ordinary Lean definitions:

- {src "TorchLeanExamples/Runner.lean"}[`TorchLeanExamples/Runner.lean`] registers the 71
  `torchlean` commands, in ten groups.
- {src "TorchLeanExamples/Verification/CLI.lean"}[`TorchLeanExamples/Verification/CLI.lean`]
  registers the 16 `verify` tools.

Each executable's `--help` is the authoritative list of commands and flags. The transcripts on this
page are recorded runs; numerical output, banners and backend reports can change between builds.
A training command that succeeds has completed its runtime checks, and a verification command that
succeeds has passed the checks its tool declares. Validating an artifact's schema, for example, is
different from establishing the bounds it claims.

# Listing Commands

The runner prints grouped help and a plain list of command names:

```terminal
# Grouped help, then the flat list used by scripts.
scripts/lake.sh exe torchlean --help
scripts/lake.sh exe torchlean --list
```

`--help` prints the commands by group with a one-line description each, followed by the shared
runtime flags. `--list` prints only the registered names, one per line, so scripts can parse it.
Both read the registry in `Runner.lean`, the same list the dispatcher uses, so they can't disagree
with what actually runs. Without arguments, `scripts/lake.sh exe torchlean` prints the help on
standard error and exits with status `1`, so a bare invocation in a script fails rather than doing
nothing.

`--list` begins and ends like this:

```
quickstart_tensors
quickstart_autograd
quickstart_mlp
quickstart_custom_ops
...
profile_train
profile_overhead
profile
```

An unknown name is refused before anything runs, and the help follows it:

```terminal
# An unknown name fails in dispatch, before any model is
# constructed.
scripts/lake.sh exe torchlean nosuchthing
```

```
Unknown example: nosuchthing

TorchLean runnable examples
...
```

The exit status is `1`.

# Parsing Arguments

Each command parses its own arguments with the functions in
{srcDir "TorchLean/NN/CLI"}[`TorchLean/NN/CLI/`]. The `main` of the MLP quickstart
({src "TorchLeanExamples/Quickstart/MLP.lean"}[`MLP.lean`]) shows the pattern:

```
-- Dispatch selects the registered command; that command
-- parses its remaining arguments.
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (seed, args) ← CLI.orThrow exeName <| CLI.takeSeed args
  let (steps, args) ← CLI.orThrow exeName <|
    CLI.takePositiveNatFlag args exeName "steps" 200
  let runtime ← Trainer.RunConfig.parseCommandLine exeName args

  let trainer := Trainer.create model
    { runtime with
        objective := .mse
        optimizer := optim.adam { lr := 0.03 }
        seed := seed }
  ...
```

It drops a leading `--`, answers `--help`, takes `--seed` and `--steps`, and passes what is left to
`Trainer.RunConfig.parseCommandLine`, which parses the runtime flags and rejects anything that
remains. Each binding of `args` holds only the arguments the previous parser didn't consume, and
the shared parsers put that remainder in their return types:

```lean (name := cliTypes)
-- Each result carries a typed optional value and the
-- arguments still to parse.
#check @CLI.takeFlagValue?
#check @CLI.takeNatFlag?
#check @CLI.takePathFlag?
#check @CLI.takeBoolValueFlag?
#check @CLI.checkNoArgs
```

```leanOutput cliTypes (whitespace := lax)
CLI.takeFlagValue? : List String → String →
  Except String (Option String × List String)
```

```leanOutput cliTypes (whitespace := lax)
CLI.takeNatFlag? : List String → String →
  Except String (Option ℕ × List String)
```

```leanOutput cliTypes (whitespace := lax)
CLI.takePathFlag? : List String → String →
  Except String (Option System.FilePath × List String)
```

```leanOutput cliTypes (whitespace := lax)
CLI.takeBoolValueFlag? : List String → String →
  Except String (Option Bool × List String)
```

```leanOutput cliTypes (whitespace := lax)
CLI.checkNoArgs : List String → Except String Unit
```

In these types `Except` and `Option` answer separate questions. `Except.error` means the command
line can't be used. Inside `Except.ok`, `none` means the flag was absent and `some value` that it
was present and parsed, so a command can supply a default without silently replacing a misspelled
number. The second component is the remainder that the next parser has to account for, which is
why one parser succeeding doesn't make the whole command line valid. `checkNoArgs` succeeds only
on the empty list, and calling it on the final remainder rejects every flag that no parser
consumed. Python's `argparse` draws the same line between `parse_args`, which rejects unknown
arguments by default, and `parse_known_args`, which returns them to the caller.

# Parser Behavior

The parsers can be evaluated on their own. A parser removes its flag and leaves unrelated
arguments in the remainder:

```lean (name := cliTake)
-- The steps parser removes its flag and keeps the unrelated
-- path flag.
#eval CLI.takeNatFlag?
  ["--steps", "20", "--x", "a.npy"] "steps"
```

```leanOutput cliTake (whitespace := lax)
Except.ok (some 20, ["--x", "a.npy"])
```

`--key=value` is accepted as the same thing as `--key value`:

```lean (name := cliEq)
-- The equals form gives the same typed value as the
-- separated form.
#eval CLI.takeNatFlag? ["--steps=20"] "steps"
```

```leanOutput cliEq (whitespace := lax)
Except.ok (some 20, [])
```

A repeated flag is an error, even when both values are valid:

```lean (name := cliDup)
-- Two occurrences are rejected even though each value is
-- valid on its own.
#eval CLI.takeNatFlag?
  ["--steps", "1", "--steps", "2"] "steps"
```

```leanOutput cliDup (whitespace := lax)
Except.error "--steps: duplicate flag"
```

A shell script that appends options from several variables can pass conflicting values for one
flag, and the caller has to resolve that conflict before the command runs.

An absent flag is not an error, because the caller supplies the default:

```lean (name := cliAbsent)
-- Absence leaves the other arguments intact, so the caller
-- can choose a default.
#eval CLI.takeNatFlag? ["--x", "a.npy"] "steps"
```

```leanOutput cliAbsent (whitespace := lax)
Except.ok (none, ["--x", "a.npy"])
```

A present flag with an unusable value is:

```lean (name := cliBad)
-- A malformed value is an error, not a request for the
-- default.
#eval CLI.takeNatFlag? ["--steps", "two"] "steps"
```

```leanOutput cliBad (whitespace := lax)
Except.error "--steps: expected a natural number, got `two`"
```

The final check reports the arguments that were left over, and accepts an empty remainder:

```lean (name := cliRest)
-- A flag that no earlier parser recognized.
#eval CLI.checkNoArgs ["--rollout", "8"]
```

```leanOutput cliRest (whitespace := lax)
Except.error "unexpected arguments: [--rollout, 8]"
```

```lean (name := cliRestOk)
-- Every supplied argument was consumed.
#eval CLI.checkNoArgs []
```

```leanOutput cliRestOk (whitespace := lax)
Except.ok ()
```

Paths and Booleans have typed variants, so a path becomes a `System.FilePath` at the boundary
instead of being carried around as a string:

```lean (name := cliPath)
-- Parsing constructs a path value; opening the file happens
-- later.
#eval CLI.takePathFlag?
  ["--log", "/tmp/trainlog.json"] "log"
```

```leanOutput cliPath (whitespace := lax)
Except.ok (some (FilePath.mk "/tmp/trainlog.json"), [])
```

```lean (name := cliBool)
-- This flag takes an explicit Boolean value instead of
-- toggling on presence.
#eval CLI.takeBoolValueFlag?
  ["--shuffle", "false"] "shuffle"
```

```leanOutput cliBool (whitespace := lax)
Except.ok (some false, [])
```

Two helpers deal with the shape of the command line rather than its contents. `dropDashDash`
removes a leading separator, for wrappers that insist on one, and `isHelpRequested` looks for
`--help` or `-h` anywhere in the arguments:

```lean (name := cliDash)
-- Remove the leading separator before interpreting the
-- arguments.
#eval CLI.dropDashDash
  ["--", "quickstart_mlp", "--steps", "20"]
```

```leanOutput cliDash (whitespace := lax)
["quickstart_mlp", "--steps", "20"]
```

```lean (name := cliHelp)
-- Help is detected without running the selected model.
#eval CLI.isHelpRequested ["quickstart_mlp", "--help"]
```

```leanOutput cliHelp (whitespace := lax)
true
```

The quickstart checks `isHelpRequested` before its other parsers, so its help stays available
even when another argument is invalid.

Parsing doesn't touch the file system. `FilePath.mk` doesn't check that a file exists, that its
contents have the required shape or that its directory is writable; the reader or writer that uses
the path does that. Likewise, parsing `false` only records which Boolean was requested, and the
command still has to use it when it builds its configuration. When a flag seems to have no effect,
follow its parsed value into the configuration.

# Command Syntax

A command line normally has this form:

```
# Runtime and command-specific flags share the argument list
# after the command.
scripts/lake.sh exe torchlean <subcommand> [runtime flags] [command flags]
```

For example:

```terminal
# CPU execution, with the training length and the
# initialization seed.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 20 --seed 2026
```

Runtime flags may also precede the command name:

```terminal
# The runner also accepts the runtime selection before the
# command name.
scripts/lake.sh exe torchlean --device cpu quickstart_mlp \
  --steps 20 --seed 2026
```

The runner collects the flags before the command name, finds the command and passes those flags
followed by the arguments after the name, so the command parses both. Before the name, only
`--device`, `--arithmetic` and `--seed` take a value: the runner reads the word after any other flag
as the command name, so `torchlean --precision binary64 quickstart_mlp` reports
`Unknown example: binary64`. Writing the command first avoids this and keeps the operation next to
its options. A leading separator is accepted for wrappers that require one:

```terminal
# The separator is removed before the command parses its
# flags.
scripts/lake.sh exe torchlean -- quickstart_mlp --device cpu --steps 20
```

# Strict Parsing

The GridWorld PPO command has a fixed horizon and no `--rollout` flag:

```terminal
# GridWorld has no rollout option.
scripts/lake.sh exe torchlean ppo_gridworld \
  --device cpu --updates 1 --rollout 8
```

```terminal +output
[TorchLean] arithmetic: native binary64
[TorchLean] device: cpu
ppo_gridworld: PPO on Lean-native GridWorld (4x4, horizon=64) (device=cpu)
  env: pure Lean dynamics + boundary contract check + formal MDP validity proof available
error: ppo_gridworld: unexpected arguments: [--rollout, 8]
```

The run exits with status `1` before training or writing artifacts. The runtime banners and the
description come first because the command prints them before its final `checkNoArgs`, and
`TorchLean.CLI.exitOnError` in the runner adds the `error:` prefix. Scripts should test the exit
status instead of inferring success from a banner or matching the error message.

Strict parsing also catches flags borrowed from a neighboring command. The FNO application takes
`--x` and `--y` for its training arrays, so the plausible-looking `--train-x` fails:

```terminal
# A dataset option of another command, rejected by the
# Burgers example.
scripts/lake.sh exe torchlean fno1d_burgers --train-x a.npy
```

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
fno1d_burgers: native FNO1D Burgers (device=cpu)
error: fno1d_burgers: unexpected arguments: [--train-x, a.npy]
```

The final leftover check is what lets independently written parsers compose. A training parser
consumes `--steps` and hands the remainder to the runtime parser without knowing the device
options, and at the end `checkNoArgs` makes sure no unrecognized flag survives the chain. That is
why the errors above show the original unused arguments. A new option has to be consumed by a
parser and its value placed in the configuration; doing only the first leaves a flag that parses
and has no effect.

# Runtime Flags

The shared runtime parser recognizes these flags:

:::table +header
*
  * Flag
  * Meaning
*
  * `--device auto|cpu|gpu|cuda`
  * requested execution device
*
  * `--arithmetic native|ieee|complex`
  * arithmetic implementation, where the command supports it
*
  * `--precision binary32|binary64|binary16|bfloat16`
  * floating-point format, where the command supports it (shared default `binary32`; a command
    can set its own)
*
  * `--mixed bfloat16|binary16`
  * compute format of mixed-precision training, for commands that use `Trainer.RunConfig`
*
  * `--seed N`
  * explicit random seed
*
  * `--show-backend`
  * print the selected backend capsules
:::

The runner's own flags, `--choose` and `--profile`, are described under Interactive Device
Selection and Profiling below, and
{ref "run-configuration"}[Run Configuration] describes the configuration these flags produce.
Per-command help narrows the list. The convolutional classifier, for instance, advertises only
native arithmetic:

```terminal
# The CNN's flags and defaults, before preparing image
# batches.
scripts/lake.sh exe torchlean cnn --help
```

```
Usage: scripts/lake.sh exe torchlean cnn [options]

Data:
  --x PATH           feature/image NPY file
  --y PATH           class-label NPY file
  --n-total N        rows to load

Training:
  --steps N          optimizer updates
  --batch-size N     samples per minibatch, the model's batch axis (default: 1)
  --accumulate N     minibatches averaged into one update (default: 1)
  --lr X             learning rate
  --log PATH|false   write a TrainLog JSON, or disable logging
  --cuda-mem-watch N sample CUDA allocator state every N updates
  --save-init PATH   write the state before the first update
  --batch-order PATH minibatches from a file of uint32 sample indices
  --metrics-out DIR  per-update losses in DIR/log.jsonl, median time in DIR/result.json

Runtime:
  --device auto|cpu|gpu|cuda
  --arithmetic native
  --seed N           runtime seed (default: 0)
  --show-backend     print backend capsules as they are selected
```

The `Runtime:` block is this command's contract, not a copy of the shared list.

## Devices

The parser accepts `cpu`, `cuda`, `gpu` (another name for `cuda`) and `auto`, which selects the
portable CPU runtime (`Backend.Device.parseSelector`). Any other name is rejected with the list of
known devices:

```terminal
# An unknown device name fails during parsing, not during
# backend execution.
scripts/lake.sh exe torchlean quickstart_mlp --device rocm --steps 1
```

```terminal +output
error: quickstart_mlp: unknown device rocm (known devices: cpu|gpu|cuda)
```

The request exits with status `1` and doesn't fall back to the CPU. AMD GPUs have no device name of
their own: a ROCm build of torch names its devices `cuda`, so in a build with `-Krocm=true`,
`--device cuda` (or `gpu`) selects the AMD GPU.

A build without a GPU backend rejects a GPU request at the runtime boundary. `--show-backend` shows
the implementation selected for each operation and its evidence; a device name alone doesn't show
which kernel ran.

# CPU and GPU Builds

CPU execution uses the ordinary build:

```terminal
# The CPU configuration, then a CPU run.
scripts/lake.sh build
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 20
```

GPU execution needs a LibTorch SDK of torch 2.13 or later and a Lake option, `-Kcuda=true` for
NVIDIA GPUs:

```terminal
# Point this at the installed SDK before linking the CUDA configuration.
export TORCHLEAN_LIBTORCH_HOME=/path/to/libtorch
scripts/lake.sh -R -K cuda=true build
scripts/lake.sh -R -K cuda=true exe torchlean chargpt --device cuda \
  --tiny-shakespeare --preset smoke
```

For AMD GPUs, `-Krocm=true` in place of `-Kcuda=true` builds the same backend against a ROCm build
of torch; {src "scripts/README.md"}[`scripts/README.md`] lists the ROCm settings, such as
`ROCM_PATH` and `PYTORCH_ROCM_ARCH`. The wrapper keeps separate `cpu`, `cuda-libtorch` and
`rocm-libtorch` build directories and picks one from the options it is given, so the GPU option
goes on every GPU invocation. `-R` makes Lake reconfigure the package. Without either option the
build links a stub that reports the GPU backend as not linked. The SDK, the CUDA or ROCm toolkit
and the compiler must be compatible ({ref "gpu-and-cuda"}[GPU Execution] describes the native
build).

`--show-backend` prints what was selected:

```terminal
# The contracts selected by this runtime profile.
scripts/lake.sh exe torchlean quickstart_mlp --steps 1 --show-backend
```

For each operation the report gives its provider, trust level, VJP source and reduction order,
followed by four evidence lines. Wrapped to fit this page, the affine-layer entry reads:

```
  linear: reference.linear provider=reference trust=checked
      vjp=torchlean-tape reduction=fixed-left
    shape: shape safety for linear; guarded at runtime by
      portable runtime shape checks
    layout: canonical-tensor layout compatibility for linear;
      guarded at runtime by typed tensor layout
    value: linear forward refines its TorchLean semantics;
      uses canonical definition TorchLean.Op.rule? directly
    vjp: linear torchlean-tape VJP refines its TorchLean
      semantics; uses canonical definition TorchLean.Op.rule? directly
```

This one-step run reports three operations: `linear`, `relu` and `mseLoss`. `reduction=fixed-left`
records the summation order, which matters when reproducing floating-point results
{Informal.citep goldberg1991}[]. `trust=checked` refers to maintained runtime guards and regression
tests, and the value and VJP lines say that the reference implementation uses the canonical
definition directly. None of these lines names a kernel-checked refinement proof.

The report is printed as operations are first used, so it interleaves with the command's own
output; redirect it to a file and search for `provider=` to find it.
{ref "backend-selection"}[Backend Selection] explains the fields and where they come from.

A build option and a runtime flag act at different stages. `-Kcuda=true` decides which backend is
linked, while `--device cuda` asks an already built executable to select it, so a record of the
runtime flag alone leaves out whether the executable could satisfy the request. Capsule selection
is reported before execution, which means a report can precede a missing-implementation error. A
native call needs the linked implementation and a usable device as well as an admissible capsule.

# Arithmetic

Most model commands use native `Float32`, but the arithmetic-polymorphic quickstarts and numerical
workflows also accept `--arithmetic ieee`, which selects FloatLib's executable binary32:

```terminal
# The same model configuration in two arithmetic
# implementations.
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 1 --seed 2026
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 1 --seed 2026 --arithmetic ieee
```

Native arithmetic runs the hardware's floating-point operations, and `--arithmetic ieee` runs
`ExecFloat.Binary 8 23`, binary32 with its rounding defined in FloatLib. With `--precision`, `ieee`
selects `ExecFloat.Binary` at binary64, binary16 or bfloat16, and `native` selects `Float`,
`Native.Half` or `Native.BFloat16` (`Arithmetic.withRuntime`). Comparing the reported losses and
held-out predictions of the two runs can expose a disagreement between the executable reference
and the runtime, but matching decimal output doesn't compare every bit or cover other inputs. To
attribute a difference to the arithmetic, keep the seed, data, optimizer settings and number of
updates fixed, as these two commands do. {ref "fp32-soundness"}[Float32 Soundness] states the
proofs and their assumptions, and {ref "floats"}[Floating-Point Semantics] describes the scalar
types {Informal.citep flocq2011}[].

A command that can't implement the requested semantics says so instead of approximating them:

```terminal
# Complex arithmetic isn't a training mode of this command.
scripts/lake.sh exe torchlean quickstart_mlp --steps 1 --arithmetic complex
```

```terminal +output
error: quickstart_mlp: TorchLean.Trainer: supervised training
supports native or IEEE arithmetic; complex arithmetic requires an explicit
complex-valued training API
```

The shared parser recognizes every name, and each command still checks whether it supports the
requested arithmetic, format and device.

Complex training has its own command:

```terminal
scripts/lake.sh exe torchlean complex_regression \
  --steps 50 --save-checkpoint /tmp/complex-regression.state
```

It fits the map $`z\mapsto(2-i)z+(\tfrac12+\tfrac34 i)` at four points of the unit circle,
minimizing a real squared-residual loss over complex `Float32` weights and bias, and prints the
prediction at the held-out input $`2+3i`. `--save-checkpoint` saves both components of the final
complex state. The gradient comes from the coordinate-forward reference algorithm, two dual-number
passes per complex parameter entry, which suits a model this small and isn't meant as a complex GPU
training benchmark.

# Interactive Device Selection

`--choose` asks for the device when a command is run by hand:

```terminal
# Choose the device interactively for the quickstart.
scripts/lake.sh exe torchlean --choose quickstart_mlp --steps 1
```

```
TorchLean runtime chooser
Runtime device:
  1) CPU    portable default
  2) CUDA   GPU runtime, requires `scripts/lake.sh -Kcuda=true exe ...`
Select device [1]:
```

Pressing Enter selects the CPU. The chooser is opt-in, so shell scripts, tests and continuous
integration never wait for input.

The registry marks the commands that offer a device choice (`offersDeviceChoice`), and only those
prompt. Fixed-runtime commands run directly, and help requests, unknown names and invocations
without a command name never prompt:

```terminal
# A command with a fixed runtime skips the chooser.
scripts/lake.sh exe torchlean --choose quickstart_tensors
```

That runs the tensor quickstart without a prompt. A `--device` already on the command line
suppresses the prompt, and the command still validates its value.

# Profiling

`--profile[=DIR]` runs any command under TorchLean's profiler and writes `DIR/trace-N.json` and
`DIR/summary-N.json` for each capture, with `DIR` defaulting to `profile`. Each saved capture's
table is printed after the command finishes:

```terminal
# Profile twenty training steps of the quickstart MLP.
scripts/lake.sh exe torchlean --profile=profile/mlp quickstart_mlp --steps 20
```

Setting `TORCHLEAN_PROFILE=DIR` does the same without the flag, and the other
`TORCHLEAN_PROFILE_*` variables configure the capture; a `--profile` directory takes precedence
over `TORCHLEAN_PROFILE`. The Profiling group holds three commands. `profile_train` trains the
quickstart MLP under a schedule, `profile_overhead` measures the profiler's cost on a training
step, and `profile compare BASE CAND` compares two summaries:

```terminal
# Compare a candidate summary against a baseline.
scripts/lake.sh exe torchlean profile compare \
  profile/base/summary-0.json profile/mlp/summary-0.json
```

`profile compare` exits with `0` when the comparison passes, `1` when it fails and `2` when the
arguments or input are invalid, and it is never profiled itself. The
{ref "profiling"}[Profiling] page documents the options, the summary format and what the profiler
proves.

# Command-Specific Flags

Each command documents its own flags. The character-level GPT, for example:

```terminal
# Model dimensions, data, evaluation and generation options.
scripts/lake.sh exe torchlean chargpt --help
```

```
torchlean chargpt: character-level GPT training

Usage:
  scripts/lake.sh -Kcuda=true exe torchlean chargpt --device cuda --tiny-shakespeare \
    --preset PRESET [flags]

Presets:
  smoke       two-update training run
  karpathy    full Tiny Shakespeare lecture experiment

Corpus:
  --data-file PATH | --tiny-shakespeare

Architecture:
  --width N       embedding width
  --heads N       attention heads; must divide width
  --layers N      Transformer blocks
  --dropout P     dropout probability in [0, 1)
  --batch-size N  training windows per update
  --seq-len N     context length
  --steps N       optimizer updates
  --lr FLOAT      AdamW learning rate
  --eval-every N  validation cadence; 0 disables intermediate evaluation
  --eval-iters N  batches averaged at each validation point
  --load-checkpoint P restore model state before training
  --save-checkpoint P save final model state
  --log PATH|false   write a TrainLog JSON, or disable logging
  --cuda-mem-watch N sample CUDA allocator state every N updates

Generation:
  --prompt TEXT --generate N --temperature X --top-k N
  --repeat-penalty X --repeat-window N --sample-seed N
  --ascii-only [true|false]

Notes:
  - Training and validation use disjoint 90/10 corpus splits.
  - CPU and CUDA runs both use native Float32 arithmetic.
```

The usage line is wrapped here. The help gives the presets, the corpus, architecture and training
options, checkpoint paths and generation options, along with constraints such as `--heads`
dividing `--width`. The batch size is `--batch-size`; another spelling such as `--batch` is left
over and rejected.

Not every command's help is this detailed. When a command prints only the generic runtime help,
read the parser next to the command; the source links in the earlier chapters point at it.

Dimensions and training controls constrain each other. The context length fixes how many token
positions an example has, the batch size how many examples an update processes, and
`--eval-iters` how many validation batches are averaged, so changing it changes the measurement
even with fixed parameters. To reproduce a run, record these values together with the seed and
step count; the command name alone doesn't identify the experiment.

# Preparing Data

Synthetic examples need no download. Real-data examples have separate preparation steps, and some
text workflows download their corpus themselves, so check the command. One script prepares several
public datasets:

```terminal
# Prepare the datasets before running the examples that
# read them.
python3 scripts/datasets/download_example_data.py \
  --auto-mpg --tiny-shakespeare --tinystories-valid --cifar10
```

The script writes under `data/real/`, and `--cifar10-limit-train -1` exports all 50000 training
images instead of the small default subset. Forecasting and the Burgers operator have their own
preparation:

```terminal
# Convert the source data into the formats of the sequence
# and operator examples.
python3 scripts/datasets/download_example_data.py \
  --household-power --household-power-windows 512

python3 TorchLeanExamples/Data/prepare_fno1d_burgers.py \
  --download --grid 32 --ntrain 128 --ntest 32
```

A local folder of labeled images converts with:

```terminal
# Match the converted image size and labels to the image
# training command.
python3 scripts/datasets/torchlean_data_convert.py image-folder \
  --input /path/to/images \
  --x-output data/real/imagenet64/imagenet64_train_X.npy \
  --y-output data/real/imagenet64/imagenet64_train_y.npy \
  --height 64 --width 64 \
  --labels-from-dirs --limit 2000
```

The Python tools download and preprocess the data, including image decoding and array conversion.
The Lean loaders then check that the files exist, their array metadata and dimensions, finiteness
where required, and the conversion to typed tensors. Those checks can't establish that the labels
or the preprocessing are semantically right. {ref "datasets-loaders"}[Data and Loaders] describes
the loader contracts.

Preparation fixes the interface the trainer sees: resizing an image changes its spatial
dimensions, choosing a label column changes the target, and converting a sequence fixes the order
of its observations. These choices have to agree with the model configuration. A limit on input
rows also differs from a minibatch size: one bounds the dataset, the other groups examples for an
update.

# Artifact Paths

Pass explicit paths when an output will be inspected later:

```terminal
# The autoencoder's training log at an explicit path.
scripts/lake.sh exe torchlean autoencoder --device cpu \
  --n-total 1 --steps 1 \
  --log /tmp/autoencoder-trainlog.json
```

```terminal
# The training log, greedy policy and greedy path as three
# separate artifacts.
scripts/lake.sh exe torchlean ppo_gridworld --device cpu \
  --updates 1 --eval-every 1 \
  --log /tmp/ppo-trainlog.json \
  --policy /tmp/ppo-policy.json \
  --path /tmp/ppo-path.json
```

```terminal
# The sampled image, written to the requested PPM file.
scripts/lake.sh -R -K cuda=true exe torchlean diffusion --device cuda \
  --dataset cifar10 --n-total 8 --steps 20 --T 20 \
  --sample-ppm /tmp/diffusion-sample.ppm
```

Most training commands take `--log PATH|false`, and `false` turns logging off rather than writing
a file named `false`. The log is the object that widgets, plotting scripts and checkers read
({ref "widgets"}[Widgets] consumes these files). A path gives a run a destination but doesn't
record its provenance, so keep the command, configuration and input identity with any log or
checkpoint that will be compared with another run. Explicit paths matter most when an example runs
repeatedly, since a default path such as `data/examples/cnn_trainlog.json` holds whichever run
wrote it last. The PPO command's three outputs serve different purposes: keeping the log doesn't
keep the policy parameters or the recorded path.

# Verification Commands

List the registry, then run one workflow:

```terminal
# The checker names, then the in-memory IBP workflow.
scripts/lake.sh exe verify -- list
scripts/lake.sh exe verify -- torchlean-ibp
```

Each row below is one `Tool` record in
{src "TorchLeanExamples/Verification/CLI.lean"}[`TorchLeanExamples/Verification/CLI.lean`], and the
last column is its `includeInAll` field:

:::table +header
*
  * Tool
  * Reads
  * In `all`
*
  * `ibp-cert`
  * IBP certificate for a 3 → 4 → 2 ReLU MLP
  * yes
*
  * `ir`
  * typed graph structure, dtype checks, and optional binary sample comparison
  * no
*
  * `camera-box3d-cert`
  * 3D camera-box projection certificate
  * yes
*
  * `pinn-cert`
  * PINN certificate recomputation check
  * yes
*
  * `spline-cert`
  * piecewise-polynomial certificate
  * yes
*
  * `pinn-cli`
  * interactive PINN residual bounding
  * no
*
  * `abcrown-leaf`
  * α,β-CROWN leaf artifact consistency
  * yes
*
  * `crown-query`
  * exact rational CROWN output query
  * no
*
  * `torchlean-ibp`
  * TorchLean to IR to IBP, in memory
  * no
*
  * `torchlean-transformer-ibp`
  * the same for attention and encoder blocks
  * no
*
  * `torchlean-crown-ops`
  * IBP and CROWN for softmax and loss operations
  * no
*
  * `torchlean-mlp-workflow`
  * train, then check robustness
  * no
*
  * `pinn-dataset-check`
  * pointwise interval containment for a dataset
  * no
*
  * `ode`
  * ODE enclosure with network sub- and super-solutions
  * no
*
  * `vnncomp-mnistfc`
  * VNN-COMP-style MNIST-FC suite
  * no
*
  * `twostage-torchlean-cegis-van`
  * all-in-Lean two-stage Lyapunov refinement
  * no
:::

`ibp-cert`, `torchlean-ibp` and `torchlean-transformer-ibp` use interval bound propagation
{Informal.citep gowal2018}[], and the CROWN tools use the linear relaxations of the LiRPA framework
{Informal.citep autolirpa2020}[]. The other names refer to α,β-CROWN
{Informal.citep betacrown2021}[] for `abcrown-leaf`, physics-informed residuals
{Informal.citep pinn2019}[] for the PINN tools, and neural Lyapunov functions
{Informal.citep neurallyapunov2019}[] for the two-stage workflow.

The table holds both in-memory computations and readers of external artifacts. An in-memory
workflow such as `torchlean-ibp` builds a model, lowers it to IR and runs a bound algorithm inside
the current process:

```terminal
# This workflow builds and lowers its model inside the
# current process.
scripts/lake.sh exe verify -- torchlean-ibp
```

```terminal +output
=== TorchLean → IR → IBP (small MLP) workflow ===
[TorchLean] arithmetic: native binary32
lowered IR nodes: 8
output box lo: [1.903999]
output box hi: [2.256001]
```

That workflow computes the output box from its built-in model
({ref "examples"}[Worked Calculations] derives the box by hand). An artifact checker such as
`pinn-cert` or `abcrown-leaf` parses a file produced elsewhere and applies its declared checks, and
these differ between checkers: the α,β-CROWN leaf reader checks that the leaves cover the root and
clear their thresholds without recomputing the bounds, while a semantic certificate checker also
establishes the claimed bounds. The distinction is the one behind proof-carrying code
{Informal.citep necula1997}[]: the producer may be untrusted as long as the consumer can check the
evidence. A checker accepts only its declared schema and semantic fragment, and it doesn't verify
the process that produced the artifact.

## The `all` Command

For a quick local check, `all` runs the bundled tools that can use the inputs in the checkout,
the ones marked `yes` in the table:

```terminal
# The registry entries whose includeInAll field is enabled.
scripts/lake.sh exe verify -- all
```

They run one after another:

```terminal +output
== ibp-cert ==
IBP certificate accepted: serialized bounds contain Lean's host-Float recomputation.
...
== abcrown-leaf ==
[artifact] Checked 1 leaves: ok=1, bad=0
[artifact] consistent: the leaves cover the root and every leaf clears its threshold.
[artifact] The lower bounds are the producer's claims; TorchLean did not recompute them.
```

The tools marked `no` are interactive, depend on external inputs, run long or wait for an artifact
from the caller. They include every `torchlean-*` in-memory workflow and `ir`, so a passing `all`
is no evidence that model lowering and bound propagation still work; run those by name. In the
leaf reader's output, `ok=1` records acceptance under its consistency checks, which is not a
semantic bound.

`verify all` runs each included tool with an empty argument list, and arguments after `all` aren't
forwarded. To give a tool an artifact path or another argument, invoke it on its own. This differs
from the strict per-command parsers above and comes from the `all` branch of the verification
dispatcher, not from `checkNoArgs`.

# Checking a Checkout

After a fresh clone or a substantial local change, run these commands in order:

```terminal
# Elaboration, small executions, training and verification,
# in sequence.
scripts/lake.sh build
scripts/lake.sh build TorchLeanExamples
scripts/lake.sh exe torchlean quickstart_tensors
scripts/lake.sh exe torchlean quickstart_autograd
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 20 --seed 2026
scripts/lake.sh exe verify -- torchlean-ibp
```

They check different things:

:::table +header
*
  * Command
  * Checks
*
  * `scripts/lake.sh build`
  * whether the project elaborates and links
*
  * `scripts/lake.sh build TorchLeanExamples`
  * whether the curated examples elaborate
*
  * tensor/autograd quickstarts
  * whether small executable values and derivatives behave as expected
*
  * MLP training
  * whether a complete optimizer path runs
*
  * TorchLean IBP
  * whether model lowering and bound propagation complete
:::

For GPU changes, follow with the GPU builds and runtime checks;
`scripts/lake.sh -Kcuda=true exe gpu_checks list` names the device checks. External tools need
their own dependencies, and their acceptance conditions differ from the CPU checks above.

# Building the Website

`scripts/docs/build_site.sh` builds the Lean libraries, the API reference, this guide, the import
graph and the Jekyll site, then checks the site's links and anchors. Given step names, such as
`guide`, it runs only those steps:

```terminal
# Regenerate the blueprint before serving the website that
# includes it.
scripts/docs/build_site.sh
```

For a local Jekyll preview after the generated site exists:

```terminal
# Serve the generated site from the website directory.
cd home_page
bundle _2.3.14_ exec jekyll serve \
  --config _config.yml,_config_dev.yml \
  --host 127.0.0.1 --port 4001
```

Then open:

```
http://127.0.0.1:4001/
http://127.0.0.1:4001/blueprint/
http://127.0.0.1:4001/examples/
http://127.0.0.1:4001/docs/
```

Jekyll serves the files the build wrote, so if the source changed but the browser didn't, rebuild
the generated site before restarting Jekyll. After rebuilding, read the edited prose next to its
output blocks: the build checks that the Lean blocks elaborate and produce their recorded outputs,
and reading checks that the explanation still fits them.

# Exercises

Each exercise varies one part of a run. Check the accepted options first, then compare the output
or the failure.

1. Run `scripts/lake.sh exe torchlean --list | wc -l` and account for the commands across the
   groups shown by `--help`.
2. Pick any training command and pass it a flag from a different one. Read the message and find
   the parser that rejected it.
3. Run one command twice with `--seed 1` and `--seed 2`, then twice with the same seed, and check
   which pairs agree exactly.
4. Run `quickstart_mlp --steps 1` with `--arithmetic native` and `--arithmetic ieee` and diff the
   two outputs. Then try `--steps 200` and compare the losses and predictions again.
5. Redirect the `--show-backend` output to a file and count the distinct `provider=` values.
6. Run `scripts/lake.sh exe verify -- all`, then run each `torchlean-*` tool by hand, and note how
   much of the registry a passing `all` left untouched.
7. Write a `--log` under a new directory and inspect the parent directories it creates. Then try a
   path whose parent is a regular file and read the reported write failure.

A successful process, a backend selection report and an accepted certificate answer different
questions. When recording a result, keep the command, the selected implementation and the tool's
actual acceptance condition together. {ref "verification"}[Neural Network Verification] describes
the properties that the verification commands check.

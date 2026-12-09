import VersoManual
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.Tensor.Operations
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
open TorchLean Arithmetic Backend.Device
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the runtime configuration of a model run, its defaults and its flags. -/

#doc (Manual) "Run Configuration" =>
%%%
tag := "run-configuration"
file := "Run-Configuration"
%%%

A run configuration determines how a model's computation is executed, separately from what it
computes. It fixes the arithmetic and the floating-point format of every scalar operation, the
backend profile that selects an implementation for each operation on a device, and the session
settings such as the seed, determinism and mixed precision. Train or evaluation mode is a further,
independent choice made by the operation a program calls. None of these choices changes a model's
type: a model $`F_\theta:[2]\to[1]` has the same type on the CPU, with FloatLib's bit-level
binary32 and with LibTorch's CUDA operations. On every device TorchLean records the operations on
its own autograd tape, and the profile determines which implementation executes each recorded
operation.

This page documents the configuration records and their defaults, the command-line flags, the CPU,
CUDA and IEEE execution paths, lowering to a typed graph, train and evaluation mode, and the
configurations TorchLean rejects. The examples use the $`2\to8\to1` regression MLP of
{ref "training-from-scratch"}[Training], with the architecture, seed and data held fixed so that
runs differ only in their configuration. The command transcripts were recorded on the machine used
for the guide; the Lean comparisons run whenever the guide is built.

# Configuration Records

TorchLean configures arithmetic, providers and mode separately. Not every combination is
supported, and the runtime validates the combination when a session opens.

:::table +header
*
  * Setting
  * Values
  * What it determines
*
  * arithmetic
  * `native`, `ieee`
  * the semantics of every scalar operation: native hardware floats or FloatLib's bit-level IEEE
    implementation
*
  * precision
  * `binary32`, `binary64`, `binary16`, `bfloat16`
  * the floating-point format of the run
*
  * device and providers
  * `cpu`, `cuda`, a full profile
  * which implementation of each operation is selected, and what evidence backs it
*
  * train or evaluation mode
  * `nn.Mode.train`, `nn.Mode.eval`
  * how mode-sensitive layers such as dropout behave
:::

Changing the device selects other implementations of the same operations. Changing the mode can
change the operations themselves, as the dropout experiment under *Train And Evaluation Mode*
shows. A comparison of providers is only meaningful if both runs record the same mode.

```lean (name := runArith)
-- The dispatcher accepts more arithmetics than the
-- supervised trainer.
#print Arithmetic
```

```leanOutput runArith (whitespace := lax)
inductive TorchLean.Arithmetic : Type
number of parameters: 0
constructors:
TorchLean.Arithmetic.native : Arithmetic
TorchLean.Arithmetic.ieee : Arithmetic
TorchLean.Arithmetic.complex : Arithmetic
```

The supervised trainer accepts two of the three constructors. The lower dispatcher can execute
complex binary32, but the supervised interface exchanges real data and results. Complex training
instead uses a hand-written real loss with `autograd.Complex.grad`, followed by `nn.sgdStep` on
complex state; the `complex_regression` command follows this path and keeps both components in its
predictions and checkpoints.

The device type has two constructors:

```lean (name := runDevices)
-- A device names a target; it doesn't assert that an
-- implementation is linked.
#print Backend.Device
```

```leanOutput runDevices (whitespace := lax)
inductive TorchLean.Backend.Device : Type
number of parameters: 0
constructors:
TorchLean.Backend.Device.cpu : Backend.Device
TorchLean.Backend.Device.cuda : Backend.Device
```

Their maintained runtime profiles are `checked_cpu` and `libtorch_cuda`. A CPU-only build can still
name `cuda`, so naming a device doesn't mean that a provider for it is linked. On AMD GPUs, a ROCm
build of torch presents the GPUs as `cuda` devices, and TorchLean keeps the device name `cuda`
there too.

A configuration's `backend` holds either the maintained profile of a device or a profile supplied
by the caller, and the configuration's device is that profile's device. `validateForExecution`
checks whether the linked binary can provide the requested runtime:

```lean (name := runValidate)
-- Profile selection is pure; validation is an IO action.
#check @Session.Config.effectiveBackendProfile

#check @Session.Config.validateForExecution
```

```leanOutput runValidate (whitespace := lax)
@Session.Config.effectiveBackendProfile :
  Session.Config → optParam Bool true → Backend.Profile
```

```leanOutput runValidate (whitespace := lax)
Session.Config.validateForExecution :
  Session.Config → IO Unit
```

Since `effectiveBackendProfile` is a pure function, the selected profile can be inspected without
running anything:

```lean (name := runProfiles)
-- The named devices need not be present to inspect their
-- maintained profiles.
#eval do
  let devices : List Backend.Device :=
    [.cpu, .cuda]
  devices.forM fun d => do
    let config : Session.Config :=
      { backend := .maintained d }
    IO.println s!"{d.cliName}: \
      {config.effectiveBackendProfile.name}"
```

```leanOutput runProfiles (whitespace := lax)
cpu: checked_cpu
cuda: libtorch_cuda
```

Selecting a profile can't fail. Execution validation then checks the linked runtime, the profile's
implementation table for its device, and the availability of the device. Beyond these checks,
individual operations have their own shape, layout, arithmetic and gradient requirements. A custom
backend needs both a profile describing admissible kernels and runtime implementations that
execute them; capsule metadata alone doesn't implement a provider.

## Fields And Defaults

`Session.Config` holds the settings shared by every session, and `Trainer.RunConfig` extends it
with the optimizer, the arithmetic and the precision. The defaults below are those declared in
{src "TorchLean/NN/Session/Config.lean"}[`Session/Config.lean`] and
{src "TorchLean/NN/Trainer.lean"}[`Trainer.lean`]:

:::table +header
*
  * Field
  * Default
  * Meaning
*
  * `backend`
  * `.maintained .cpu`
  * the device's maintained profile, or a supplied profile
*
  * `seed`
  * `0`
  * seed for initialization, shuffles, sampling and session randomness such as dropout
*
  * `showBackend`
  * `false`
  * print the first selection of each capsule in an eager session
*
  * `refused`
  * `#[]`
  * capsules this run refuses in addition to its profile's, each with a reason
*
  * `deterministic`
  * `false`
  * use deterministic CUDA kernels for the whole process and reject operations that have none
*
  * `reproducibleMatmul`
  * `false`
  * compute CUDA matrix products with FloatLib's reproducible blocked kernel instead of cuBLAS
*
  * `reproducibleConv`
  * `false`
  * compute CUDA convolutions as reproducible matrix products of their windows
*
  * `replay`
  * `false`
  * replay the native calls of a CUDA training step as CUDA graphs after the first step
*
  * `replayBytes?`
  * `none`
  * a bound on the device memory held by those replays
*
  * `mixed`
  * `none`
  * the compute format of mixed precision on CUDA, for example `some .bfloat16`
*
  * `lossScale`
  * `1`
  * static loss scaling on CUDA, typically with `mixed := some .binary16`
*
  * `optimizer`
  * `optim.sgd { lr := 0.01 }`
  * the optimizer of the run
*
  * `arithmetic`
  * `.native`
  * native floats or FloatLib's bit-level IEEE implementation
*
  * `precision`
  * `.binary32`
  * the floating-point format of the run
:::

With `native` arithmetic, a CPU run trains binary32 in Lean's `Float32`, binary64 in `Float`,
binary16 in `Half` and bfloat16 in `BFloat16`, and a CUDA run uses ATen tensors of the same format.
With `ieee`, each format runs in its FloatLib `ExecFloat.Binary` instance, `ExecFloat.Binary 8 23`
for binary32. Every value, parameters and optimizer moments included, is stored in the run's format.
With `mixed`, the forward and backward passes compute in the narrower format while the parameters,
optimizer state, gradient sums and updates stay in the run's format. Mixed precision needs CUDA,
`native` arithmetic and eager execution. The field documentation in the source states the precise
conditions, for example that the reproducible matrix product supports binary32 and binary64 only.

# Command-Line Flags

The runner lists its examples and the runtime flags they share:

```terminal
# Runnable examples and the shared runtime flags.
scripts/lake.sh exe torchlean --help
```

After the list of examples it prints:

```
Runtime flags:
  --choose                         ask for a device when the example supports --device
  --device auto|cpu|gpu|cuda
  --arithmetic native|ieee|complex
      arithmetic availability depends on the example; check its --help
  --seed N
  --show-backend

Verification commands live under `scripts/lake.sh exe verify -- list`.
Use `scripts/lake.sh exe torchlean <example> --help` for command-specific flags.
```

`gpu` is an alias of `cuda`. The top-level parser knows three arithmetics, and each example states
which ones it supports:

```terminal
# The flags accepted by this training example.
scripts/lake.sh exe torchlean quickstart_mlp --help
```

```
TorchLean simple MLP quickstart

Usage:
  scripts/lake.sh exe torchlean quickstart_mlp [--steps N] [--seed S]
    [--arithmetic native|ieee] [--device cpu|cuda]
    [--show-backend]
```

This example supports `native|ieee` and `cpu|cuda`. It parses its runtime flags with
`Trainer.RunConfig.parseCommandLine`, which also reads `--precision` (`binary32`, `binary64`,
`binary16` or `bfloat16`) and `--mixed`. The opt-in interactive chooser `--choose` can also select
the device ({ref "cli"}[Command-Line Reference] shows its prompt). The chooser and the flags only
request a configuration: the banner echoes the request, and the backend report below names the
implementations actually selected for the model's operations.

# CPU Execution

The baseline uses native binary32 arithmetic on the CPU and twenty training steps:

```terminal
# The short CPU baseline, printing the selected backend
# capsules.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu \
  --steps 20 \
  --seed 2026 \
  --show-backend
```

Without the `--show-backend` lines, the run prints:

```terminal +output
== Quickstart: simple MLP training (seed=2026, steps=20) ==
target(heldout)    = [0.200000]
untrained(heldout) = [-0.047640]
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.471118
steps=20 arithmetic=native scalar=Float32 loss=0.629263 -> 0.471118
trained(heldout) = [0.369533]
```

Training opens one session and records each sample's operations on a fresh tape. For every
registered operator it records, the session asks the active profile for an admissible capsule and
records the operator with the implementation that capsule names. On the CPU this is the operator's
rule in `Op.rule?`, which supplies its value and its local VJP. A capsule bundles a provider, a
trust level, a VJP owner and a numerical policy, and `--show-backend` prints each capsule the first
time the session selects it. The entry for the affine layer, wrapped to fit the page (in the
terminal, the summary line and each evidence line are single lines):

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

The four evidence lines separate shape, layout, forward-value and VJP claims. Two cite runtime
guards and two cite the canonical definition that the CPU tape runs. They record the declared
evidence for the selected capsule; they don't assert a theorem. The proof interfaces are developed
in {ref "verification"}[Neural Network Verification].

The twenty-step CPU run selects three capsules. The first word of each entry is the operator's
tag, its constructor name in `TorchLean.Op`, and the reference capsule is named after it: each
`nn.linear` of the model records one `linear` operator, and the loss is `mseLoss`. The first lines
of the three entries:

:::table +header
*
  * Operation
  * Capsule
  * VJP owner
  * Reduction policy
*
  * `linear`
  * `reference.linear`
  * `torchlean-tape`
  * `fixed-left`
*
  * `relu`
  * `reference.relu`
  * `torchlean-tape`
  * `n/a`
*
  * `mseLoss`
  * `reference.mseLoss`
  * `torchlean-tape`
  * `fixed-left`
:::

Every provider is `reference`, every trust level is `checked`, and every VJP is owned by
TorchLean's tape. For the two reducing operations, the `fixed-left` policy specifies the summation
order, one of the conditions for reproducing floating-point results. The CUDA profile below changes
this policy.

With `--show-backend`, the banner `[TorchLean] backend capsules used:` appears several times. An
eager session prints it when it is created
({src "TorchLean/NN/Session/Lifecycle.lean"}[`Session/Lifecycle.lean`]), so banners count
sessions, not operations. `trainer.predict` and `trainer.train` each open a trainer session, which
creates one eager session that records a fresh tape for each training sample and further eager
sessions without gradients for prediction and evaluation loss. Their banners print together when
the trainer session opens, so a banner can have no entries under it. A banner marks a session
opening, and the entries beneath it mark capsule selections.

The three capsule kinds describe the operations of the model and the loss; they aren't a count of
kernel launches or arithmetic instructions. Repeated operations can select the same capsule, so a
session that adds no entries during prediction still performed work: it just made no new
selections.

The tape lets us inspect provider choices and use the maintained CUDA runtime, and a manually
assembled eager session can record a different operation sequence on each call. The model
frontend, however, hides tensor elements behind `Function`, so the tape doesn't make arbitrary
tensor-dependent Lean branches possible. *Data-Dependent Control Flow* below discusses this
boundary.

The run reports three different loss measurements. The initial `0.629263` is the mean over the 25
training examples. The loss `0.330237` at `step 0` belongs to the single example of that update
(this run doesn't log it; {ref "training-from-scratch"}[Training] prints it). The final `0.471118`
is again a mean over the dataset. The first and last values measure a change in dataset loss, and
neither is comparable with a single-example step loss. Twenty updates also need not visit every
example equally often. The held-out prediction is a fourth measurement: its target is `0.2` and its
trained value here is `0.369533`, so a lower training loss doesn't make that prediction exact.

# Comparisons Inside The Guide

Comparisons can also run inside the guide, where building the page checks them. The setup fixes
the quickstart model, target, dataset, optimizer and seed:

```lean (name := runSetup)
-- Model, target, data and seed are fixed; arithmetic and
-- device are arguments.
/-- The `2 -> 8 -> 1` regression MLP from the quickstart. -/
def runModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 8, nn.op .relu, nn.linear 8 1]

/-- Target `0.8 relu(x₁+x₂) - 0.4 relu(x₂-x₁) + 0.2`. -/
def runTarget (x : Tensor Float [2]) : Tensor Float [1] :=
  let relu (v : Float) := if v < 0.0 then 0.0 else v
  let rise := 0.8 * relu (x[0] + x[1])
  let fall := 0.4 * relu (x[1] - x[0])
  [rise - fall + 0.2]

def runInputs : Tensor Float [25, 2] :=
  let axis : Tensor Float [5] :=
    Tensor.linspace (-1.0) 1.0 5
  Tensor.cartesianProd [5, 5] (axis, axis, ())

def runData : Data.Dataset [2] [1] :=
  Data.fromTensors runInputs
    (Tensor.mapLeading [25] runTarget runInputs)

/-- A grid point that is not in the training set. -/
def runPoint : Tensor Float [2] := [0.25, -0.75]

/-- One trainer per choice of arithmetic and device. -/
def trainerOn (arithmetic : Arithmetic)
    (device : Backend.Device) : Trainer [2] [1] :=
  Trainer.create runModel
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      arithmetic := arithmetic
      backend := .maintained device
      seed := 2026 }
```

Each call of `trainerOn` opens a fresh run from seed `2026`, so two runs differ only in the
argument that changed, not in parameters left over from an earlier run.

# CUDA Execution Through LibTorch

CUDA support is a build-time choice. Set `TORCHLEAN_LIBTORCH_HOME` to a CUDA-enabled SDK as
described in the installation guide and build with `-K cuda=true`:

```terminal
# The CUDA build profile, then a CUDA training session.
scripts/lake.sh -K cuda=true exe torchlean quickstart_mlp \
  --device cuda \
  --steps 20 \
  --seed 2026 \
  --show-backend
```

On an AMD GPU, the same LibTorch backend is linked from a ROCm build of torch with `-K rocm=true`
in place of `-K cuda=true`, and the device is still requested as `cuda`.

The report now names a different provider for every operation:

:::table +header
*
  * Operation
  * CPU capsule
  * CUDA capsule
  * CUDA reduction policy
*
  * `linear`
  * `reference.linear`
  * `libtorch.linear`
  * `implementation-defined`
*
  * `relu`
  * `reference.relu`
  * `libtorch.relu`
  * `n/a`
*
  * `mseLoss`
  * `reference.mseLoss`
  * `libtorch.mse_loss`
  * `implementation-defined`
:::

The provider labels change from `reference` to `libtorch`. The evidence lines name the retained
CUDA comparison for each tested operation, and operations without one record a LibTorch trust
boundary. Shape guards become CUDA FFI size and rank checks at the boundary between Lean and native
code. The default GPU profile admits these external implementation assumptions; the strict checked
profile doesn't.

Ownership of the local VJP depends on the operation. ReLU uses `backend-vjp`: its derivative calls
a native backward primitive. The affine layer and MSE keep `torchlean-tape`: Lean composes their
derivatives from LibTorch numerical operations. In both cases TorchLean records and traverses the
tape, with LibTorch's autograd recording disabled. The two reducing operations change from
`fixed-left` to `implementation-defined`.

To compare the two devices, hold the model, dataset, seed, optimizer and step count fixed. A
provider with `reduction=implementation-defined` may sum in a different order, and floating-point
addition isn't associative {Informal.citep goldberg1991}[]. Compare the artifact the experiment is
about, such as predictions or parameter buffers, and record its dtype, provider and comparison
tolerance. Agreement of printed decimals establishes neither equal parameter bits nor equal
behavior on other inputs.

The module and the CUDA buffer both hold binary32 values, but the upload isn't free of conversion:
the bridge widens host `Float32` elements to `Float` staging values before packing them into a CUDA
float32 buffer. This preserves finite binary32 values and costs transfer work. A capsule identifies
the trusted native provider; it doesn't prove the kernel, compiler, driver or device correct.

A build without CUDA support rejects the request. Without a GPU, the default CPU profile supports
the portable runtime, but compiling it doesn't exercise the CUDA provider.

A common seed fixes initialization and the order of examples, but not the order in which a backend
adds partial sums. Small differences carry into later updates, and a ReLU near zero can switch
branches. To investigate a discrepancy, compare the inputs and outputs of the first operation that
differs before attributing a difference in final loss to the optimizer.

# Bit-Level IEEE Arithmetic

The `ieee` setting runs every scalar operation in FloatLib's executable IEEE implementation, which
gives a binary32 reference run whose operations can be inspected. The model, seed and device stay
fixed:

```terminal
# Bit-level binary32 arithmetic on the same short CPU
# workload.
scripts/lake.sh exe torchlean quickstart_mlp \
  --arithmetic ieee \
  --device cpu \
  --steps 2 \
  --seed 2026
```

The `ieee` path evaluates arithmetic with FloatLib's binary32, so comparing it with native
execution can expose errors in rounding or in the handling of exceptional values that a comparison
of decimal output may miss. Formal floating-point models make these rules explicit
{Informal.citep goldberg1991}[]. Flocq made such a model reusable inside a proof assistant
{Informal.citep flocq2011}[], and later work by the same group connects such a model to the
arithmetic a compiler actually emits {Informal.citep boldo2015}[]. FloatLib supplies the executable
format and arithmetic used here. The `precision` field selects binary64, binary16 or bfloat16
instead of binary32; for other FloatLib formats, such as binary128, use typed CPU sessions, tensors
and graphs.

For typed training, `trainer.open (.cpu α)` keeps inputs, state, predictions and losses in the
scalar type `α` on the CPU. It rejects GPU devices and custom backend profiles. Supply
`initialState?` when the parameters need more precision than the seeded `Float` initializers,
since converting those initializers into a wider format doesn't add precision. Optimizer and
scheduler coefficients are configured in `Float` and converted into the selected scalar, in typed
training too.

The next comparison trains for two hundred steps with each arithmetic, with the seed and dataset
fixed, and checks whether the predictions are equal:

```lean (name := runNativeVsIeee)
-- Same device; only the binary32 implementation changes.
#eval do
  let opts : Trainer.TrainOptions :=
    { steps := 200, logEvery := 0 }
  let native ← (trainerOn native cpu).train runData opts
  let ieee ← (trainerOn ieee cpu).train runData opts
  IO.println s!"native = {native.summary}"
  IO.println s!"ieee   = {ieee.summary}"
  let a ← native.predict runPoint
  let b ← ieee.predict runPoint
  IO.println s!"native prediction = {a}"
  IO.println s!"ieee   prediction = {b}"
  IO.println s!"predictions equal = {a == b}"
```

```leanOutput runNativeVsIeee (whitespace := lax)
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.002308
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.002308
native = steps=200 arithmetic=native scalar=Float32
  loss=0.629263 -> 0.002308
ieee   = steps=200 arithmetic=ieee scalar=ExecFloat.Binary 8 23
  loss=0.629263 -> 0.002308
native prediction = [0.189033]
ieee   prediction = [0.189033]
predictions equal = true
```

The held-out target can be checked by hand. At `[0.25, -0.75]` the sum of the coordinates is
`-0.5` and their difference `x₁ - x₀` is `-1`, so both ReLU terms of the target vanish and the
target is the constant `0.2`. The common prediction `0.189033` is about `0.010967` below it: a small
final dataset loss and the error at one held-out point are different measurements.

Agreement on one model, one seed and one dataset is a test result. A differential test between
hardware instructions and a bit-level implementation can expose rounding, tie or sign errors on the
inputs it exercises, and says nothing about other inputs. {ref "floats"}[Floating-Point Semantics]
covers the theorem side. There, the proof-oriented `Rounded .binary32` model and exact `Real` appear
in statements rather than in `IO`, and the bridge between `Rounded .binary32` and FloatLib binary32
is stated under finiteness and no-overflow hypotheses. `Rounded .binary32` rounds reals at binary32
precision with gradual underflow and doesn't model overflow, NaN, infinity or signed zero, which is
why the bridge needs those hypotheses.

FloatLib's bit-level implementation can cost more than native arithmetic. Measure the cost on the
workload and hardware of interest, separating process startup from repeated execution, and record
the commands, software versions, thread settings and actual provider with the timings. Keep the
training horizon fixed when comparing arithmetics: a two-step demonstration and a two-hundred-step
run answer different questions.

There is also an interface boundary in these examples. The trainer accepts and reports `Float`
values, while the selected implementation works with a binary32 scalar. An explicit `Float`
autograd program elsewhere in the guide is a separate arithmetic choice, and matching the public
input type doesn't imply matching internal arithmetic.

# Configuration Records In Lean

`Trainer.RunConfig` exposes the runtime choices as typed fields:

```lean (name := runConfigs)
-- Record updates change one runtime field and keep the
-- optimizer.
def runCpu : Trainer.RunConfig :=
  { arithmetic := native
    backend := .maintained cpu
    optimizer := optim.adam { lr := 0.03 } }

def runIeeeCpu : Trainer.RunConfig :=
  { runCpu with arithmetic := ieee }

def runCuda : Trainer.RunConfig :=
  { runCpu with backend := .maintained cuda }

/-- Bind a run configuration to an objective and a seed. -/
def trainerFromRun (run : Trainer.RunConfig) :
    Trainer [2] [1] :=
  Trainer.create runModel
    { run with objective := .mse, seed := 2026 }

#eval do
  let runs := [runCpu, runIeeeCpu, runCuda]
  runs.forM fun (run : Trainer.RunConfig) => do
    let device := run.toConfig.device.cliName
    IO.println s!"{device} {run.arithmetic.cliName}"
```

```leanOutput runConfigs (whitespace := lax)
cpu native
cpu ieee
cuda native
```

`runIeeeCpu` and `runCuda` each differ from `runCpu` in exactly one field. `RunConfig` extends
`Session.Config` with the optimizer, the arithmetic and the precision, and `Trainer.Config` extends
`RunConfig` with the target and the objective, so one record update such as
`{ run with objective := .mse, seed := 2026 }` produces a full `Trainer.Config`, and one runtime
configuration can be reused across several objectives. `run.toConfig` is the `Session.Config` that
the session layer validates, the value `validateForExecution` inspects.

Record updates also go the other way: `{ runtime with optimizer := ... }` builds a `RunConfig` from
a `Session.Config` parsed from the command line. A sweep can therefore declare the model once, keep
one base `RunConfig` and derive each cell of the sweep from it.

Constructing `runCuda` doesn't open CUDA. The printed labels show only the device and arithmetic of
each record and omit the optimizer settings and any supplied profile, which should be recorded too
when runs are compared.

# Lowering To A Typed Graph

The trainer runs on the tape and keeps no graph. When a program needs a typed graph, for example to
compute forward-mode derivatives, it lowers the model directly:

```lean (name := runGraphTypes)
-- The graph's leaves are the state followed by the input;
-- the wrapper separates them.
#check @nn.Sequential.lowerToTypedGraph
#check @nn.TypedGraphModel.forward
```

```leanOutput runGraphTypes (whitespace := lax)
@nn.Sequential.lowerToTypedGraph :
  {σ τ : Shape} → (model : nn.Sequential σ τ) →
  optParam nn.Mode
    nn.Mode.eval →
  {α : Type} → [inst : Storage α] → [Context α] →
  IO (TypedGraph α
    (model.stateShapes ++ [σ]) τ)
```

```leanOutput runGraphTypes (whitespace := lax)
@nn.TypedGraphModel.forward : {σ τ : Shape} → {α : Type} →
  [inst : Storage α] → {stateShapes : List Shape} →
  nn.TypedGraphModel stateShapes σ τ α →
  TensorPack α stateShapes → Tensor α σ → Tensor α τ
```

`lowerToTypedGraph` returns a `TypedGraph α (model.stateShapes ++ [σ]) τ`, whose index is the flat
list of graph leaves: the parameters first, then the model input. `nn.TypedGraphModel` is the
model-facing view of the same type, and its `forward` splits the leaves into
`TensorPack α stateShapes` and `Tensor α σ`. No conversion takes place; the second signature
describes the same graph with the parameters and the input kept apart.

`nn.TypedGraphModel` is an `abbrev` and so transparent to dot notation. `g.forward state input`
therefore resolves to the raw `TypedGraph.forward`, which expects one `TensorPack` over the
concatenated leaves and the unit data `()`, and rejects the two arguments. Call the model-facing
wrappers by their full names, as below.

```lean (name := runGraph)
-- A zero parameter tangent gives derivatives with respect
-- to the input alone.
#eval do
  let built := nn.build 2026 runModel
  let g ← nn.Sequential.lowerToTypedGraph built (α := Float)
  let state := nn.initialState built
  let shapes := nn.Sequential.stateShapes built
  let y := nn.TypedGraphModel.forward g state runPoint
  IO.println s!"forward = {y}"
  let (_, inputGradient) :=
    nn.TypedGraphModel.vjp g state runPoint [1.0]
  IO.println s!"input gradient = {inputGradient}"
  IO.println s!"parameter shapes = {shapes}"
  let zero : TensorPack Float shapes := .fill 0
  let jvp := nn.TypedGraphModel.jvp g state zero runPoint
  let d0 := jvp [1.0, 0.0]
  let d1 := jvp [0.0, 1.0]
  IO.println s!"jvp along e₀ = {d0}, jvp along e₁ = {d1}"
```

```leanOutput runGraph (whitespace := lax)
forward = [-0.047640]
input gradient = [0.142060, 0.110873]
parameter shapes = [[8, 2], [8], [1, 8], [1]]
jvp along e₀ = [0.142060], jvp along e₁ = [0.110873]
```

`forward = [-0.047640]` is the `untrained(heldout)` value of the runs above, a small consistency
check between the lowered graph and the trainer. The parameter shapes are the two weight matrices
and two bias vectors of the $`2\to8\to1` MLP, in declaration order.

With the output cotangent `[1.0]`, reverse mode returns the input gradient `[0.142060, 0.110873]`.
The two forward-mode passes, with the basis tangents `[1.0, 0.0]` and `[0.0, 1.0]` and a zero
parameter tangent, return `[0.142060]` and `[0.110873]`. For a scalar output the two must agree:
both compute the same $`1 \times 2` Jacobian, reverse mode one row at a time and forward mode one
column at a time. They agree to the last printed digit. Comparing forward and reverse directional
derivatives checks the two implementations against each other without a separate symbolic
derivative {Informal.citep baydin2018}[], and the retained graph lets all three calls use the same
recorded operations.

The typed graph and the eager tape have different lifetimes. The graph returned by
`nn.Sequential.lowerToTypedGraph` lives as long as the reference to it, whereas an eager session
records one tape per recording phase, and `resetTape` starts a fresh one. When the graph must
survive across calls, lower it.

This example runs in `Float`, so it isn't another run of the trainer's binary32 comparison, even
though the printed initial prediction is the same.

# Supplied Profiles

Ordinary code selects a device, `backend := .maintained cuda`, and runs the maintained profile for
it. Advanced code supplies a complete profile, `backend := .supplied profile`, which fixes provider
preference, assurance policy, VJP ownership, target availability and implementation tables
together; the run's device is then the one named by the profile's policy. A configuration holds
exactly one of the two. {ref "backend-selection"}[Backend Selection] follows an operation request
through provider selection, contract checks and the implementation that runs it.

# Train And Evaluation Mode

At the high level, `Trainer.Session` selects the mode from the operation called. Lower-level module
APIs also provide explicit mode setters.

:::table +header
*
  * Call
  * Mode
*
  * `session.step sample`
  * training
*
  * `session.step batch (batch := true)`
  * training
*
  * `session.predict input`
  * evaluation
*
  * `session.loss sample`
  * evaluation
*
  * `session.eval data`
  * evaluation
:::

`trainer.train` uses the training path for updates and the evaluation path for the losses it
reports, for the summary prediction and for later calls to `Trainer.TrainedModel.predict`. Mode is
independent of the device: a CUDA session switches mode without changing the architecture or the
provider profile.

`step` returns `Unit` by default, so an update doesn't read the loss back to the host; add
`(loss := true)` to get the loss of that update. The `batch` flag selects a nonempty array of
samples and doesn't change the mode.

Dropout {Informal.citep dropout2014}[] makes the effect of mode visible. In training mode it samples
a mask; in evaluation mode it applies its deterministic inference behavior. The next block inserts
dropout between the hidden activation and the output layer of the MLP and evaluates the same
dataset through both session paths:

```lean (name := runDropout)
-- Evaluate before the batch update, so both measurements
-- see the same parameters.
/-- The same MLP with one dropout layer. -/
def runDropoutModel (p : Float) :
    nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![nn.linear 2 8, nn.op .relu, nn.dropout p,
    nn.linear 8 1]

def runDropoutTrainer (p : Float) : Trainer [2] [1] :=
  Trainer.create (runDropoutModel p)
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 2026 }

#eval do
  let batch := (← runData.materialize (α := Float)).toArray
  for p in [0.0, 0.5] do
    let session ← (runDropoutTrainer p).open
    let evaluation ← session.eval runData
    let training ← session.step batch
      (batch := true) (loss := true)
    IO.println s!"p = {p}"
    IO.println s!"  evaluation mode {evaluation}"
    IO.println s!"  training mode   {training}"
    let gap := (training - evaluation) * 1e9
    IO.println s!"  gap * 1e9 = {gap}"
```

```leanOutput runDropout (whitespace := lax)
p = 0.000000
  evaluation mode 0.629263
  training mode   0.629263
  gap * 1e9 = -57.220459
p = 0.500000
  evaluation mode 0.360462
  training mode   0.451462
  gap * 1e9 = 90999656.468630
```

The gaps carry the information here. At `p = 0.0` the layer is the identity in both modes and the
two losses agree to six decimals, yet the gap is a nonzero `-5.7e-8`. `eval` converts per-sample
losses to `Float` and averages them there, while `step` with `(batch := true)` reduces the batch in
the runtime scalar. The comparison changes both the reduction structure and the precision of the
final average, so it doesn't isolate the summation order. At `p = 0.5` the gap is larger by six
orders of magnitude, the effect of training-mode dropout in this example; the `p = 0` run is a
control, not a general bound on floating-point discrepancies.

Each measurement starts a fresh session and evaluates before the batch update, so the evaluation
and the training loss refer to the same initial parameters. The training loss is computed as part
of the update; it isn't a second evaluation of the updated model, which would mix the effect of
mode with that of changed parameters.

Repeating the `p = 0.5` measurement in fresh sessions gives the same result for this seed. The
builder derives the dropout layer's seed from the model's build seed, and in a training step each
sample draws its mask from its own stream, keyed by that seed, the step and the sample's position in
the batch. This shows seeded reproducibility; it doesn't establish independence of masks across
calls. `Session.save` saves the model state but not the optimizer history, loader position or
random stream needed for an exact resume. `Session.saveRun` and `Session.loadRun` save and restore
all of these except the loader position. At a lower level, `Checkpoint.Optimizer.save` writes the
optimizer state held on a GPU and the eager random counter.

In PyTorch the same distinction is carried by a mutable attribute of the module
{Informal.citep pytorch2019}[]:

```
>>> # Repeated calls before and after disabling
>>> # training-mode dropout.
>>> torch.manual_seed(2026)
>>> x = torch.tensor([0.25, -0.75])
>>> net = torch.nn.Sequential(
...     torch.nn.Linear(2, 8), torch.nn.ReLU(),
...     torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
>>> net.training
True
>>> [net(x).item() for _ in range(3)]
[-0.8670920133590698, 0.04916824400424957, -0.2292545586824417]
>>> net.eval()
>>> [net(x).item() for _ in range(3)]
[-0.1853325217962265, -0.1853325217962265, -0.1853325217962265]
```

Three calls on the same input return three different values, and after `net.eval()` the calls are
deterministic. In PyTorch the mode is a flag on the module and defaults to training. In TorchLean,
`Trainer.Session` chooses the mode for these operations, lower-level APIs require the caller to
select it, and training-mode randomness is derived from the build seed.

The mode also determines which random state the reverse rule must keep. For

$$`y=\operatorname{Dropout}_{p}(x)`,

a mask is realized during training. A backward pass with a freshly sampled mask would differentiate
a different function with the same input and output shapes, not the forward value that was
computed, so the reverse rule must keep the realized mask or enough state to reproduce exactly that
draw.

# Data-Dependent Control Flow

A fixed typed model graph needs its operation structure and shapes to be known when it is recorded.
A program that reads a token value and then changes that structure can't be represented by this
recorder as one fixed graph.

A scalar conditional inside a tensor computation is a different matter. The
{ref "custom-computations"}[custom computation frontend] supports `if` expressions on tensor
elements on CPU and GPU, and such a conditional stays inside the scalar program without changing
the model graph's nodes or shapes.

Tracing and export show why the restriction matters. Consider a function whose branch depends on
the input values:

```
# A branch on a tensor value.
def f(x):
    if x.sum() > 0:
        return x * 2
    else:
        return x - 100
```

Tracing on an input with positive sum records only the first branch, and PyTorch warns that the
trace may not generalize:

```
>>> # Trace the positive branch, then call it on a
>>> # negative input of the same shape.
>>> traced = torch.jit.trace(f, torch.tensor([1.0, 1.0]))
TracerWarning: Converting a tensor to a Python boolean might cause the
trace to be incorrect. ... the trace might not generalize to other inputs!
>>> f(torch.tensor([-1.0, -1.0])).tolist()
[-101.0, -101.0]
>>> traced(torch.tensor([-1.0, -1.0])).tolist()
[-2.0, -2.0]
>>> traced.graph
graph(%x : Float(2, strides=[1], requires_grad=0, device=cpu)):
  %5 : Long(requires_grad=0, device=cpu) = prim::Constant[value={2}]()
  %6 : Float(2, strides=[1], requires_grad=0, device=cpu) = aten::mul(%x, %5)
  return (%6)
```

The recorded graph contains one `aten::mul` and no comparison, so on the negative input it returns
`[-2.0, -2.0]`, while the original function takes the `else` branch and returns
`[-101.0, -101.0]`. Matching the input shape didn't preserve the input-dependent choice.

PyTorch's export path refuses the function instead:

```
>>> # Export a module whose branch depends on a tensor
>>> # value.
>>> class F(torch.nn.Module):
...     def forward(self, x):
...         return f(x)
>>> torch.export.export(F(), (torch.tensor([1.0, 1.0]),))
GuardOnDataDependentSymNode: Could not guard on data-dependent expression
Eq(u0, 1) (unhinted: Eq(u0, 1)).
```

The partial graph ends at `torch.ops.aten.item.default`: the branch condition needs a tensor value
that the input shape doesn't determine.

TorchLean's typed graph recorder supports a fixed operation structure and rejects unsupported
recording operations. Its shape indices check tensor dimensions and references, but they don't
prove that an arbitrary frontend program preserves data-dependent branching. A fixed graph has to
represent the intended choice explicitly rather than specialize it to the values of one sample.
Data-dependent structure can stay in an eager frontend that supports it. Alternatively, the choice
can be expressed as a supported tensor operation, such as a mask or a select, or as separate static
branches chosen between at runtime. In each case the implementation must preserve the choice on
later inputs.

Agreement on several inputs with positive sum wouldn't expose the trace's defect, since all of them
follow the recorded branch. A useful test input crosses the decision boundary while keeping the
shape fixed, as the negative input above does. More generally, validating a captured program needs
inputs that distinguish its possible behaviors, not more examples from the region where it was
captured.

A branch on a fixed model configuration can be resolved while the graph is constructed, but a
branch on a future tensor value needs a representation of the decision in the executable program.
TorchLean's polymorphic function interface uses opaque tensor references even when run eagerly and
doesn't expose their elements as Lean booleans. The model API doesn't provide the frontend and
runtime interface that this style of dynamic control flow would need.

# Rejected Configurations

The requests below fail at different stages. Their messages are wrapped to fit the page; each is a
single line in the terminal.

An unknown device:

```terminal +output
$ # A device name the parser doesn't know.
$ scripts/lake.sh exe torchlean quickstart_mlp --device metal --steps 1
error: quickstart_mlp: unknown device metal (known devices:
cpu|gpu|cuda)
```

An arithmetic the lower dispatcher can execute but the supervised trainer can't use,
`--arithmetic complex`, is refused when the flags are parsed ({ref "cli"}[Command-Line Reference]
shows the message).

A CUDA build with no visible device:

```terminal +output
$ # A CUDA build with every GPU hidden, which isolates
$ # runtime availability.
$ CUDA_VISIBLE_DEVICES="" scripts/lake.sh -K cuda=true exe torchlean quickstart_mlp --device cuda
error: torch eager session: CUDA was requested and
this is a CUDA build, but no usable CUDA device is visible
```

The message distinguishes two failures. A build without LibTorch says so and asks for a rebuild
with `-K cuda=true`, while a CUDA build with no device gives the message above. Both are raised
when the session opens, not when the flags are parsed, so session validation covers programmatic
configurations as well as command-line requests.

Because a rejection is a value in Lean, it can be shown here without a terminal. A configuration
built in code passes through no flag parser, so the same complex-arithmetic request fails when the
session opens:

```lean (name := runReject)
-- Complex arithmetic for the supervised trainer, with the
-- session-opening failure caught.
#eval do
  try
    let trainer := Trainer.create runModel
      { objective := .mse, arithmetic := complex,
        seed := 2026 }
    let _ ← trainer.train runData
      { steps := 1, logEvery := 0 }
    IO.println "the run was accepted"
  catch e => IO.println s!"rejected: {e.toString}"
```

```leanOutput runReject (whitespace := lax)
rejected: TorchLean.Trainer: supervised training supports real
  arithmetic; complex arithmetic requires an explicit complex-valued
  training API
```

The rule is general. CUDA in a CPU-only build, proof-only arithmetic in `IO` and an operation with
no admissible capsule all fail rather than silently changing the requested configuration. This
protects the provenance of benchmarks: record the accepted configuration and the actual providers,
so that a requested device isn't mistaken for evidence of where an operation ran.

# Choosing A Configuration

The configuration follows from the question a run should answer. The CPU gives the ordinary
training baseline, and a numerical discrepancy is investigated with the input and seed fixed and
the IEEE reference.

:::table +header
*
  * Goal
  * Arithmetic
  * Profile
*
  * inspect ordinary training
  * native `Float32`
  * CPU
*
  * run native GPU training
  * native `Float32`
  * CUDA
*
  * inspect binary32 reference behavior
  * FloatLib binary32
  * CPU
*
  * run Lean-composed attention on GPU primitives
  * native `Float32`
  * CUDA through LibTorch
*
  * verify or export an operation graph
  * semantic context
  * the IR semantics, no trainer profile
:::

For the last row, TorchLean lowers a model to a graph of registered operators (`IR.Graph`) for
semantic inspection and proof; {ref "spec-layer"}[Mathematical Specification] explains how to
reason about that graph.

# Reproducible Comparisons

A reproducible comparison of runs records:

```
model architecture and parameter count
dataset identity and preprocessing
seed and optimizer
arithmetic
device and provider capsules
train or evaluation mode
checkpoint and code revision
```

Without these, two loss curves can be incomparable even when both are labeled "TorchLean float32".
The `p = 0` dropout comparison above, for instance, has a nonzero gap that a six-decimal summary
hides. Provider and reduction-policy metadata help to investigate such differences, but explaining
them takes exact buffer comparisons and controlled experiments.

Sources:

- {src "TorchLean/NN/Trainer.lean"}[NN/Trainer.lean], the `RunConfig` record
- {src "TorchLean/NN/Trainer/Session.lean"}[Session.lean], the single session choke point
- {src "TorchLean/NN/Session/Config.lean"}[Config.lean], `Session.Config` and
  `validateForExecution`
- {srcDir "TorchLean/NN/Session"}[Session/], capsule reporting
- {src "TorchLean/NN/Backend/Report.lean"}[Report.lean], the evidence lines
- {src "TorchLeanExamples/Quickstart/MLP.lean"}[MLP.lean], the runnable
  example.

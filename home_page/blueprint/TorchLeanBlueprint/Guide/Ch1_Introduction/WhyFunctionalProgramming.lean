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
import TorchLean.NN.Layer.Norm
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device
open Shape (size)
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: pure functions, explicit state, dependent types and effects in TorchLean. -/

#doc (Manual) "Functional Programming" =>
%%%
tag := "why_functional"
file := "Functional-Programming"
%%%

For an input space $`X`, an output space $`Y` and parameters $`\theta`, a neural network is
usually written as a function

$$`f_\theta : X\to Y`.

Training code depends on more than $`x` and $`\theta`. Batch normalization reads and updates
running statistics {Informal.citep batchnorm2015}[], and dropout depends on a mode and on a random
mask {Informal.citep dropout2014}[]. An optimizer carries momentum or moment estimates
{Informal.citep polyak1964}[], a checkpoint loader reads a file, and GPU execution manages device
buffers whose lifetime matters. In PyTorch {Informal.citep pytorch2019}[] these dependencies are
fields of mutable objects.

Lean is a pure functional language, and TorchLean makes each of these dependencies an argument, a
result or an effect that appears in a type. We'll focus on four aspects of this design.

- pure functions, whose results are determined by their arguments
- explicit state, where parameters, buffers and optimizer state are values passed in and returned
- dependent types, which index that state by its shapes
- effects, which `IO` separates from pure computation.

For verification all four serve the same purpose. A theorem can mention only values it can name,
and when every input of a computation is an argument, a proposition can state exactly which
computation it is about.

# Pure Functions

The result of a pure function depends only on its arguments. An affine model can store its weight
and bias in a record, with `forward` taking the record and the input:

```lean (name := wfAffineEval)
-- The parameters are an ordinary value passed to forward.
structure WfAffine where
  weight : Float
  bias : Float
deriving Repr

def WfAffine.forward (p : WfAffine) (x : Float) :
    Float :=
  p.weight * x + p.bias

def wfSmall : WfAffine :=
  { weight := 2.0, bias := 0.5 }

#eval WfAffine.forward wfSmall 3.0
```
```leanOutput wfAffineEval
6.500000
```

The result of {lean}`WfAffine.forward` is determined by its {lean}`WfAffine` and {lean}`Float`
arguments, so a proposition can refer to this exact application:

```lean (name := wfAffineProof)
-- Both sides are closed terms, so rfl can reduce them.
example : WfAffine.forward wfSmall 3.0 = 6.5 := by
  rfl
```

The coefficients and intermediate values are exactly representable in binary64, so `rfl` reduces
both sides to the same Float value. The proof works by evaluation. It doesn't give Float
arithmetic the algebraic laws of the reals.

## Floating-Point Equality

For an equality that holds over the reals but not in binary64, the same tactic fails:

```lean +error (name := wfFloatFail)
-- Decimal notation does not make binary floating-point
-- addition obey rational arithmetic.
example : (0.1 + 0.2 : Float) = 0.3 := by rfl
```
```leanOutput wfFloatFail (whitespace := lax)
Tactic `rfl` failed: The left-hand side
  0.1 + 0.2
is not definitionally equal to the right-hand side
  0.3

⊢ 0.1 + 0.2 = 0.3
```

The two sides are different binary64 values. The equality that does hold can be proved, and
scaling the difference from `0.3` shows its size:

```lean (name := wfFloatTrue)
-- Scale the difference by 1e18 so that the six printed
-- decimals show it.
example :
    (0.1 + 0.2 : Float) = 0.30000000000000004 := by
  rfl

#eval ((0.1 + 0.2 : Float) - 0.3) * 1e18
```
```leanOutput wfFloatTrue
55.511151
```

The sum lies about $`5.55\times 10^{-17}` above the double nearest to $`0.3`, one unit in the last
place at that magnitude. `#eval` on the sum alone prints `0.300000`, because {lean}`Float` values
print with six decimals. The proof establishes the equality, and the scaled difference shows what
the printed value hides.

Purity fixes which computation a statement refers to, and the arithmetic determines which
equalities hold. TorchLean executes {lean}`Float` and {lean}`Float32` computations, models IEEE 754
rounding explicitly and states specifications over $`\mathbb{R}`. Relating these interpretations
requires a choice of format and rounding rule, as in Flocq {Informal.citet flocq2011}[]. Goldberg's
survey covers the effects of representation and rounding {Informal.citep goldberg1991}[].
{ref "floats"}[Floating-Point Semantics] develops TorchLean's floating-point semantics, and
{ref "runtime-approximation"}[Runtime Approximation] relates a rounded run to a real-valued
specification.

# Parameters As Typed State

TorchLean's layers apply the same idea at tensor scale, and dependent types put the layout of the
state into its type. A {src "TorchLean/NN/Layer.lean"}[`Layer σ τ`] extends `StateSpec`, whose
fields include:

- `stateShapes`, the shapes of the parameters and persistent buffers, in the order `forward`
  expects them
- `init`, an initialization plan with a seeded scheme or a supplied `Float` tensor for each shape
  (its tensors are `StateSpec.initState`)
- `roles`, one `StateRole` per state tensor: a trainable parameter, a frozen parameter or a buffer

and `Layer` adds

- `bufferEffect`, what a training forward does to the buffers, such as updating running statistics
- `forward`, a typed program that takes a mode and then the state followed by the input.

These are fields of an ordinary structure. Training replaces the parameter values many times and
leaves the architecture, the value that holds the shapes and the forward program, unchanged.

For a two-layer MLP:

```lean (name := wfShapes)
-- Initialize a fixed architecture and print its ordered
-- state shapes.
def wfMlp : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 4,
    nn.op .relu,
    nn.linear 4 1
  ]

def wfInit := nn.build 2026 wfMlp

#eval nn.Sequential.stateShapes wfInit
```
```leanOutput wfShapes
[[4, 2], [4], [1, 4], [1]]
```

These are the first weight matrix, the first bias, the second weight matrix and the second bias.
Their order is part of the type of the forward program, and {lean}`nn.initialState wfInit` is the
matching initial state:

```lean (name := wfPayload)
-- The type of the state records the complete parameter and
-- buffer layout of this architecture.
#check nn.initialState wfInit
```
```leanOutput wfPayload (whitespace := lax)
nn.initialState wfInit Float : TensorPack Float
  wfInit.stateShapes
```

The state is indexed by the list of shapes, not by its length, so four tensors with other extents
can't stand in for these four. `StateRole.requiresGrad` marks the trainable entries, and only those
receive gradients and optimizer updates. Persistent buffers belong to the same state, and a forward
pass may read both. Batch normalization needs the distinction: the optimizer updates its learned
coefficients, while its running statistics change through the buffer update.

A trained runtime holds a later state with the same ordered shape list. Models with different
state shapes can't exchange states, and models with identical state shapes still need a value-level
argument to establish which parameters they hold.

## Incompatible State Shapes

Input and output shapes don't determine the parameter layout. A model with the same interface and a
different hidden width has a different state type, and its initial state doesn't typecheck as a
state of the first model:

```lean +error (name := wfPayloadClash)
-- Equal input and output shapes do not make different
-- hidden-state layouts compatible.
def wfWide : nn.Sequential [2] [1] :=
  nn.build 2026 <| nn.Sequential![
    nn.linear 2 6,
    nn.op .relu,
    nn.linear 6 1
  ]

example : TensorPack Float
    (nn.Sequential.stateShapes
      wfInit) :=
  nn.initialState wfWide
```
```leanOutput wfPayloadClash (whitespace := lax)
Type mismatch
  nn.initialState wfWide Float
has type
  TensorPack Float
    wfWide.stateShapes
but is expected to have type
  TensorPack Float
    wfInit.stateShapes
```

Both models map $`\mathbb{R}^2` to $`\mathbb{R}^1`, both have four state entries, and both were
built from the same seed. Only the hidden width differs. A state is a
{src "TorchLean/Tensor/TensorPack.lean"}[`TensorPack`], an inductive family indexed by the shapes
it holds, so `[[4, 2], [4], [1, 4], [1]]` and `[[6, 2], [6], [1, 6], [1]]` give two different
types. A loader must check external data before constructing either state, and a theorem about one
state can't be applied to a value of the other type. Equal shape lists would still leave the
separate question of which parameter values a state holds.

The verification interfaces keep the same separation. Soundness statements in
{ref "verification"}[the verification chapter] name their parameter payloads, and `Graph.eval` in
{ref "graphs-and-ir"}[the IR chapter] takes a payload as an argument. Types establish that the
state fits, and passing it as an argument identifies which values a claim is about.

With hidden width `6` in both linear layers, the printed shapes become
`[[6, 2], [6], [1, 6], [1]]`. Changing only the final layer, to `nn.linear 6 1`, makes the model
fail to elaborate:

```lean +error -keep (name := wfWidthClash)
-- Change only the input width of the final layer.
def wfBroken : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 4,
    nn.op .relu,
    nn.linear 6 1
  ]
```
```leanOutput wfWidthClash (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [6], but layer 1 outputs [4].
Change layer 2's input shape or insert a layer that converts [4] to [6].
```

The ReLU outputs a vector of length four and the final layer takes length six, so the composition
has no type. PyTorch reports the same mismatch as a `RuntimeError` when the first batch reaches the
matrix multiply, and {ref "torchlean_vs_pytorch"}[TorchLean and PyTorch] compares the two
diagnostics.

Some shape conditions are propositions rather than shared indices.
`Tensor.narrow x dim start length` takes a proof of `start + length ≤ s.extent dim`. When the
shape and the bounds are literals and the bound holds, the default `simp` proof discharges it. With
a symbolic shape the caller may have to supply the proof.

## Parameter Counts

Because the state shapes are part of the architecture value, a parameter count is arithmetic on a
list of naturals and doesn't read any tensor entries:

```lean (name := wfCount)
-- Count stored scalars from the shapes alone.
def wfParamCount {σ τ : Shape}
    (m : nn.Sequential σ τ) : Nat :=
  ((nn.Sequential.stateShapes m).map Shape.size).sum

#eval wfParamCount wfInit
#eval (wfParamCount (nn.build 7 wfMlp),
  wfParamCount (nn.build 2026 wfMlp))
```
```leanOutput wfCount
17
```
```leanOutput wfCount
(17, 17)
```

Seventeen is $`4\times 2` weights plus $`4` biases plus $`1\times 4` weights plus one bias, and the
second line gives the same count for another seed. This builder fixes the shapes and the seed only
determines the values in them, so its parameter count doesn't depend on the seed. A custom builder
can inspect the seed and choose a different architecture, so this is a property of this layer
construction, not of the `Builder` type.

The count can also be proved:

```lean (name := wfCountProof)
-- Natural-number shape arithmetic establishes the count by
-- reduction.
example : wfParamCount wfInit = 17 := by rfl
```

Lean reduces the sum of the shape sizes to seventeen. The theorem is about `wfInit`; a statement
about every builder or every seed would have to quantify over them. The PyTorch analogue,
`sum(p.numel() for p in model.parameters())`, reads the sizes of the parameter tensors.
`wfParamCount` counts every state entry, including persistent buffers in models that have them, and
for this MLP that equals the number of trainable parameters.

# Seeded Initialization

Linear layers need random initial weights. Layer constructors return an {lean}`nn.Builder`, a
deterministic computation over a seed stream, instead of drawing from a global generator.
`nn.build` runs that computation from an initial seed:

```lean (name := wfBuildType)
#check @nn.build
```
```leanOutput wfBuildType
@nn.build : {α : Type u_1} → ℕ → nn.Builder α → α
```

Here `α` is the type of the value the builder produces, a sequential model in this example.
`nn.build` returns that value without `IO`, so the same seed and builder always give the same
value. A custom builder could use the seed to choose an architecture as well; this one uses it to
draw the weights:

```lean (name := wfSeeds)
-- Repeat one seed and compare another, with the builder
-- fixed.
def wfModel : nn.Builder (nn.Sequential [2] [2]) :=
  nn.Sequential![nn.linear 2 2]

def wfFirst := nn.build 2026 wfModel
def wfSecond := nn.build 2026 wfModel
def wfOther := nn.build 7 wfModel

#eval do
  let same := reprStr (nn.initialState wfFirst) ==
    reprStr (nn.initialState wfSecond)
  IO.println s!"2026: {reprStr (nn.initialState wfFirst)}"
  IO.println s!"   7: {reprStr (nn.initialState wfOther)}"
  IO.println s!"2026 twice equal: {same}"
```
```leanOutput wfSeeds (whitespace := lax)
2026: [[2, 2]: [[-0.534110, 0.833175], [-1.213642, 0.820955]], [2]: [0.000000, 0.000000]]
   7: [[2, 2]: [[0.964935, -0.659584], [0.073548, -1.193925]], [2]: [0.000000, 0.000000]]
2026 twice equal: true
```

The two seeds give different weight matrices and the same zero bias. The Boolean in the last line
compares printed strings, so it checks only what the printer shows. Exact reproducibility follows
from `nn.build` being a function of the seed and the builder.

Unrelated random draws don't advance the seed stream of the builder. Repeating the build after an
`IO` draw and the initialization of another model gives the same state:

```lean (name := wfNoise)
-- An unrelated IO draw and another builder do not advance
-- this seed stream.
#eval do
  let _ ← (IO.rand 0 1000 : IO Nat)
  let noise := nn.build 99 (nn.Sequential![nn.linear 8 8])
  let again := nn.build 2026 wfModel
  let same := reprStr (nn.initialState again) ==
    reprStr (nn.initialState wfSecond)
  let shapes := nn.Sequential.stateShapes noise
  IO.println s!"unrelated build: {shapes}"
  IO.println s!"still equal: {same}"
```
```leanOutput wfNoise
unrelated build: [[8, 8], [8]]
still equal: true
```

## Initialization In PyTorch

A new PyTorch module draws its weights from the default generator. Resetting the seed reproduces
the initialization only when the draws in between also agree:

```
# Compare initialization without a seed, after a seed reset,
# and after a reset followed by an extra draw.
import torch, torch.nn as nn

a = nn.Linear(2, 2)
b = nn.Linear(2, 2)
print(torch.equal(a.weight, b.weight))

torch.manual_seed(2026); c = nn.Linear(2, 2)
torch.manual_seed(2026); d = nn.Linear(2, 2)
print(torch.equal(c.weight, d.weight))

torch.manual_seed(2026); e = nn.Linear(2, 2)
torch.manual_seed(2026); _ = torch.randn(1); f = nn.Linear(2, 2)
print(torch.equal(e.weight, f.weight))
```

A recorded PyTorch 2.13 run prints:

```
False
True
False
```

The second line shows that resetting the seed reproduces the weights. In the third, one extra draw
advances the generator before construction, so the same architecture receives different weights. A
seed passed to a TorchLean builder fixes the stream for that construction alone. Reproducing an
entire training run also requires the other settings in PyTorch's reproducibility notes, linked
below.

## Builders And Initialized Models

The `seed` of a trainer configuration is used only when the model still needs initialization:

```lean (name := wfTrainers)
-- A builder consumes the config seed. An initialized model
-- ignores it.
def wfFromBuilder :=
  Trainer.create wfMlp
    { objective := .mse, seed := 2026 }

def wfFromValue :=
  Trainer.create wfInit
    { objective := .mse, seed := 999 }

example : Tensor Float [2] → IO (Tensor Float [1]) :=
  wfFromBuilder.predict
example : Tensor Float [2] → IO (Tensor Float [1]) :=
  wfFromValue.predict
```

Both prediction methods take a length-two Float tensor and return an `IO` action producing a
length-one tensor. The first trainer runs the builder with seed `2026`. The second receives
`wfInit`, which already has its weights, so the seed `999` doesn't reinitialize them, and a trainer
can start from a deliberately constructed or loaded model.

The `Trainer.ToModel` instance chosen during elaboration decides which case applies: for an
`nn.Sequential` (or an `nn.IndexedModel` of token ids) it returns the model unchanged, and for an
`nn.Builder` it calls `nn.build` with the seed. Equal prediction types don't identify the weights,
so an analysis after training still has to read the updated parameters.

# Optimizer State

Let $`\theta_t` be the parameter tensor at step $`t`, $`g_t` its loss gradient and $`\eta` the
learning rate. Gradient descent updates the parameters by

$$`\theta_{t+1}=\theta_t-\eta g_t`,

and momentum {Informal.citep polyak1964}[] adds a velocity $`v_t` whose previous value is
weighted by the coefficient $`\mu`:

$$`
\begin{aligned}
v_{t+1} &= \mu v_t+g_t,\\
\theta_{t+1} &= \theta_t-\eta v_{t+1}.
\end{aligned}
`

A step therefore returns both the updated parameters and the updated velocity. TorchLean returns
them together:

```lean (name := wfStepType)
#check @optim.Step
```
```leanOutput wfStepType
optim.Step : (α : Type) → [Storage α] → Shape → Type → Type
```

`optim.Step α s σ` pairs the next parameters, of shape `s`, with the next optimizer state, of type
`σ`. The momentum update is a function from the old state, the parameters and the gradient to that
pair:

```lean (name := wfMomentumType)
#check @optim.MomentumSGD.update
```
```leanOutput wfMomentumType (whitespace := lax)
@optim.MomentumSGD.update : {α : Type} →
  [inst : Storage α] →
    [Add α] →
      [Sub α] →
        [Mul α] →
          {s : Shape} →
            optim.MomentumSGD.State α s → Tensor α s → Tensor α s →
              optim.Step α s (optim.MomentumSGD.State α s)
```

The next call needs both fields of the `Step`: new parameters with the old momentum buffer would
follow a different recurrence. The single shape variable `s` aligns parameters, gradients and
buffer entries coordinate by coordinate, and the instance arguments supply the storage and the
three arithmetic operations the update uses.

Two steps from $`\theta_0 = 2`, with $`\eta = 0.1`, $`\mu = 0.9` and a constant gradient
$`g = 0.25`, show the stored velocity. By hand, $`v_1 = 0.25`, so
$`\theta_1 = 2 - 0.025 = 1.975`, and then
$`v_2 = 0.9\cdot 0.25 + 0.25 = 0.475`, so $`\theta_2 = 1.975 - 0.0475 = 1.9275`.

```lean (name := wfMomentum)
-- Pass the state returned by the first step to the second.
def wfTheta : Tensor Float [1] := [2.0]
def wfGrad : Tensor Float [1] := [0.25]

#eval do
  let s0 := optim.MomentumSGD.init (α := Float)
    0.1 0.9 wfTheta
  let step1 := optim.MomentumSGD.update s0 wfTheta wfGrad
  let step2 := optim.MomentumSGD.update
    step1.state step1.parameters wfGrad
  IO.println s!"step 1: {step1.parameters}, \
    buffer {step1.state.momentumBuffer}"
  IO.println s!"step 2: {step2.parameters}, \
    buffer {step2.state.momentumBuffer}"
```
```leanOutput wfMomentum (whitespace := lax)
step 1: [1.975000], buffer [0.250000]
step 2: [1.927500], buffer [0.475000]
```

The gradient is constant, but the second step is larger because the buffer still holds the
contribution of the first gradient. Resuming this trajectory therefore needs the momentum buffer as
well as the parameter. The parameter alone is enough to run the forward function, but not to take
the next training step.

The same two steps in PyTorch:

```
# Feed the same gradient twice and print the stored
# momentum buffer.
p = torch.nn.Parameter(torch.tensor([2.0]))
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
for _ in range(2):
    opt.zero_grad()
    p.grad = torch.tensor([0.25])
    opt.step()
    print(p.detach().tolist(), opt.state[p]["momentum_buffer"].tolist())
```

```
[1.975000023841858] [0.25]
[1.9275000095367432] [0.4749999940395355]
```

Both follow the same recurrence at the displayed precision (the PyTorch example computes in
binary32, the Lean example in binary64). The docstring of `optim.MomentumSGD.State` specifies
PyTorch's SGD convention with `dampening = 0` and `nesterov = false`, and these two steps check
that convention numerically on one input.

The Lean update doesn't mutate the old state; it returns a new one. Adam and AdamW
{Informal.citep adamw2019}[] carry more state fields and follow the same pattern. Parameters,
gradients and optimizer state of `optim.MomentumSGD.update` share the scalar type `α`, so the
optimizer state has no dtype of its own: the update runs in the precision of the parameters.

## Exact And Rounded Updates

`optim.MomentumSGD.update` takes its state as an argument and is polymorphic in the scalar type, so
one definition can be instantiated over $`\mathbb{R}`, where the recurrence above holds exactly,
and over a rounded arithmetic that models machine execution. `NF.MomentumSGD.contract` in
{src "TorchLean/Verify/RuntimeApprox/NF/Optimizers.lean"}[`NF/Optimizers.lean`] sets both
`updateExact` and `updateRuntime` to `optim.MomentumSGD.update`, with the exact state over
$`\mathbb{R}` and the runtime state over the rounded type. Its `update_sound` field proves that
one step preserves the approximation relation: if the state, parameters and gradients are within
their error bounds, the updated state and parameters are within the bounds that the contract's
`nextError` computes. The generic theorem `optim.Contract.runApprox_of_stepStreamApprox` composes
that one-step result over any finite gradient stream. An optimizer whose state lives inside a
mutable object would need a model of that state before this comparison could be stated.

## Gradient Accumulation

An update also needs a precise choice of gradient. In PyTorch the gradient is a mutable field of
the parameter, and `backward()` adds into it, so repeated backward calls without `zero_grad`
accumulate:

```
# Keep earlier gradients to show how accumulation changes
# the update.
p = torch.nn.Parameter(torch.tensor([2.0]))
opt = torch.optim.SGD([p], lr=0.1)
for i in range(3):
    (0.25 * p).sum().backward()   # no opt.zero_grad()
    opt.step()
    print(i, p.grad.tolist(), p.detach().tolist())
```

For this loss the gradient is the constant $`0.25`, so an update using only the current gradient
moves the parameter by $`0.025`. The recorded PyTorch 2.13 run shows growing steps instead:

```
0 [0.25] [1.975000023841858]
1 [0.5]  [1.9250000715255737]
2 [0.75] [1.850000023841858]
```

With `opt.zero_grad()` at the top of the loop the parameters are `1.975`, `1.95` and `1.925`, each
step using only the current gradient. Without the reset, each update also includes the earlier
gradients. Accumulation is useful when intended, but here it changes the update rule of the loop.

In TorchLean the gradient is an argument of the update, so both trajectories can be written and
neither is the default:

```lean (name := wfAccum)
-- Compare the same gradient at every step with an
-- explicitly accumulated gradient.
#eval do
  let mut p := wfTheta
  let mut s := optim.SGD.init (α := Float) 0.1 wfTheta
  for _ in [0:3] do
    let st := optim.SGD.update s p wfGrad
    p := st.parameters
    s := st.state
    IO.print s!"{p} "
  IO.println ""
  -- The loop without zero_grad: after k backward calls the
  -- gradient field holds k copies of the same gradient.
  let mut q := wfTheta
  let mut t := optim.SGD.init (α := Float) 0.1 wfTheta
  for k in [0:3] do
    let acc : Tensor Float [1] :=
      Tensor.full [1] (0.25 * Nat.toFloat (k + 1))
    let st := optim.SGD.update t q acc
    q := st.parameters
    t := st.state
    IO.print s!"{q} "
  IO.println ""
```
```leanOutput wfAccum (whitespace := lax)
[1.975000] [1.950000] [1.925000]
[1.975000] [1.925000] [1.850000]
```

The first trajectory subtracts 0.025 three times, matching PyTorch with `zero_grad`. The second
subtracts 0.025, then 0.05, then 0.075, matching the accumulating loop. The choice is visible in the
argument passed to {name}`optim.SGD.update`. Both programs have the same types, so the caller, not
the type checker, decides whether the objective calls for the current gradient, a sum over samples
or a mean with the appropriate sample count.

For accumulation across micro-batches, a TorchLean loop adds the gradient tensors and calls the
update once the intended batch gradient is formed. The accumulated gradient is then one more
explicit value carried by the loop.

## Zero Momentum

Setting $`\mu=0` in the momentum recurrence gives $`v_{t+1}=g_t`, so momentum SGD with zero
momentum should agree with plain SGD. Both updates are definitions, so this is a statement about
two functions, and we can evaluate both sides:

```lean (name := wfTwoOptims)
-- Zero-momentum SGD and plain SGD on the same parameter and
-- gradient.
def wfMomStep : Tensor Float [1] :=
  (optim.MomentumSGD.update
      (optim.MomentumSGD.init (α := Float) 0.1 0.0 wfTheta)
      wfTheta wfGrad).parameters

def wfSgdStep : Tensor Float [1] :=
  (optim.SGD.update
      (optim.SGD.init (α := Float) 0.1 wfTheta)
      wfTheta wfGrad).parameters

#eval (wfMomStep, wfSgdStep, wfMomStep[0] == wfSgdStep[0])
```
```leanOutput wfTwoOptims
([1.975000], [1.975000], true)
```

The `==` on the entries confirms that the agreement isn't an artifact of printing. As in the affine
example, `rfl` turns this observation into a proof:

```lean (name := wfTensorRfl)
-- Both sides are closed terms, so the kernel can compute
-- them.
example : wfMomStep[0] = wfSgdStep[0] := by rfl
```

The kernel reduces both updates through the tensor storage and the Float arithmetic to one value on
each side. With zero momentum the new buffer entry is exactly `0.25`, so both updates compute
`2.0 - 0.25 * 0.1` from the same operands and round it the same way. Like the affine example, this
proof covers one parameter, one gradient and one learning rate.

A proof for every parameter tensor, gradient and learning rate needs a scalar type with the right
algebraic laws. `optim.TensorOptimizer.sgdLaw` records the entrywise equations of both updates: a
momentum buffer entry `b` becomes `b * μ + g` and the parameter entry becomes
`p - (b * μ + g) * lr`, while plain SGD gives `p - g * lr`. In a ring such as $`\mathbb{R}`,
$`\mu = 0` makes the two equal. The library doesn't state this identity as a separate theorem, and
it fails in binary64 for an infinite or NaN buffer entry, since `b * 0` is then NaN. The `rfl`
proof above is a statement about one finite computation. {ref "runtime-approximation"}[Runtime
Approximation] bounds the distance between exact and rounded updates.

# Training And Evaluation Modes

Some layers compute different functions in training and in evaluation. Dropout samples a mask
during training and is the identity during evaluation {Informal.citep dropout2014}[]. Batch
normalization uses batch statistics and updates running buffers during training, then reads the
saved statistics during evaluation {Informal.citep batchnorm2015}[]. In TorchLean the mode is the
first argument of `Layer.forward`, before the state and the input.

```lean (name := wfMode)
-- nn.Mode.train is a value. Checking its type does not
-- switch the mode of any module.
#check nn.Mode.train
```
```leanOutput wfMode (whitespace := lax)
TorchLean.nn.Mode.train :
  nn.Mode
```

The running-statistics update of batch normalization is a function too, of the batch and the old
running mean and variance:

```lean (name := wfRunning)
-- Two identical samples of two channels, the old running
-- mean and variance, momentum 0.1.
#eval BatchNorm.runningStatistics (m := Id) (α := Float)
  (s := [2, 2])
  ([[3.0, 4.0], [3.0, 4.0]] : Tensor Float [2, 2])
  ⟨1, by decide⟩ 2 ([1.0, 2.0] : Tensor Float [2])
  ([1.0, 1.0] : Tensor Float [2]) 0.1
```
```leanOutput wfRunning
([1.200000, 2.200000], [0.900000, 0.900000])
```

The channels lie along axis `1`, so the batch's channel means are $`(3,4)` and its variances zero.
The running mean becomes $`0.9\cdot(1,2) + 0.1\cdot(3,4)`, the exponential moving average with
momentum $`0.1`, and the running variance $`0.9\cdot(1,1)`. The update is written with the
operators of the interpreter that runs it, so on a CUDA session it runs on the device. Optimizer
momentum weights the old buffer instead, so the same word names two different equations. In
PyTorch, the corresponding `running_mean` update is:

```
# Identical rows make the batch mean exactly the vector
# blended into the buffer.
bn = nn.BatchNorm1d(2, momentum=0.1, affine=False)
with torch.no_grad():
    bn.running_mean.copy_(torch.tensor([1.0, 2.0]))
bn.train()
bn(torch.tensor([[3.0, 4.0], [3.0, 4.0]]))
print(bn.running_mean.tolist())
```

```
[1.2000000476837158, 2.200000047683716]
```

For dropout, let $`p` be the probability of dropping an entry. In evaluation the layer is the
identity. In training this construction applies a seeded mask and scales the surviving entries by
$`1/(1-p)`. For ideal independent Bernoulli masks this scaling preserves each entry in
expectation, a statement about repeated draws that no single deterministic mask can confirm:

```lean (name := wfDropout)
-- Run one module in both modes.
def wfDrop : nn.Sequential [4] [4] :=
  nn.build 2026 (nn.dropout 0.5)

#eval do
  let m ← nn.Module.instantiate wfDrop
    { backend := .maintained cpu }
  m.eval
  let a ← m.forward [1.0, 1.0, 1.0, 1.0]
  m.train
  let b ← m.forward [1.0, 1.0, 1.0, 1.0]
  IO.println s!"eval  = {a}"
  IO.println s!"train = {b}"
```
```leanOutput wfDropout (whitespace := lax)
eval  = [1.000000, 1.000000, 1.000000, 1.000000]
train = [0.000000, 2.000000, 0.000000, 2.000000]
```

Evaluation leaves the four ones unchanged. Training keeps two entries and doubles them. This mask
happens to preserve the sum of the input, but another mask need not.

The same layer and input in PyTorch:

```
# Evaluation is the identity. Training draws one mask from
# PyTorch's generator.
torch.manual_seed(2026)
drop = nn.Dropout(0.5)
x = torch.ones(4)
drop.eval();  print(drop(x).tolist())
drop.train(); print(drop(x).tolist())
```

```
[1.0, 1.0, 1.0, 1.0]
[2.0, 0.0, 2.0, 2.0]
```

Both follow the same convention: the identity in evaluation, and survivors scaled by $`2` in
training (the inverted-dropout scaling described in section 10 of the original paper). The masks
differ because they come from different generators. Ours comes from the seed that the builder
consumed, so `nn.build 2026 (nn.dropout 0.5)` reproduces it, while PyTorch's comes from the state of
the global generator at the time of the call.

With the mode as an argument, an exported graph or a theorem says which of the two functions it is
about. A statement about a model containing dropout is ambiguous until the mode is fixed, and in
TorchLean `forward` can't run without one.

# Effects

Reading a dataset and launching a kernel are effects, and their types say so. Switching a live
module into evaluation mode is an `IO` action:

```lean (name := wfEffect)
#check @nn.ModuleState.eval
```
```leanOutput wfEffect (whitespace := lax)
@nn.ModuleState.eval : {α : Type} →
  [inst : Storage α] → [inst_1 : Context α] →
    {stateShapes : List Shape} → nn.ModuleState α stateShapes →
      IO Unit
```

The explicit argument is the live state of a module: its parameter and buffer storage, its runtime
configuration, its mode cell and its counter of random operations (the fields of `nn.ModuleState`
in {src "TorchLean/NN/Module.lean"}[`Module.lean`]). `nn.Module` extends `nn.ModuleState`, so
`m.eval` runs this function on the state of the module, and the implicit `stateShapes` lists the
shapes of that state. None of these arguments is an input tensor. After the action runs, later
forward calls read the new mode. Despite the spelling, `m.eval` and the `#eval` command are
unrelated: the first changes runtime state, and the second asks Lean to run an expression.

The result type `IO Unit` says that the action returns no data. For a `Float` model with output
shape `[1]`, `nn.Module.forward` returns {lean}`IO (Tensor Float [1])`, an action that produces a
tensor.

The same separation applies to a saved certificate. `IO.FS.readFile` reads its bytes, a pure parser
turns the string into a certificate, and a pure checker inspects it, so a theorem can state what
acceptance implies without modelling the file system. Training performs its parameter updates, tape
operations and device work in `IO`, while the specification layer reasons about pure
interpretations of the model.

# Storage Reuse

Returning a new state describes the meaning of an update without prescribing a copy of its
buffers. Lean 4 uses reference counting, and compiled code can update a uniquely referenced value
in place {Informal.citep immutablebeans2019}[]. TorchLean also uses mutable runtime objects and
native device buffers where the workload calls for them, as described in
{ref "backend-selection"}[Backend Selection]. {ref "lean_ecosystem"}[Lean Basics] has two small
loops that show the two ownership patterns.

At the source level the interface fixes the dependencies, while storage ownership and mutation
belong to the execution strategy. This is what lets the CPU evaluator and the LibTorch backend run
the same model: both receive the same explicit inputs, so changing the device doesn't mean
rewriting the model around a different set of hidden fields.

# Reading TorchLean Definitions

Three questions place a TorchLean definition:

1. which values determine the result
2. whether it is pure, a deterministic computation over a seed stream such as {lean}`nn.Builder`,
   or an `IO` action
3. if it changes state, where the old state and the new state appear.

For `optim.MomentumSGD.update`, the result depends on the optimizer state, the parameters and the
gradients and on nothing else. It is pure. The old state is the first argument, and the new state is
the `state` field of the returned `optim.Step`. For `autograd.Model.grad`, used in
{ref "torchlean_vs_pytorch"}[TorchLean and PyTorch], the arguments are a model, a loss, a state, an
input and a target, and the result is in `IO` because it runs a tape on a device.

The same answers matter for verification. The first lists what a theorem about the definition has
to name, and the second says whether a proof can unfold the definition and compute with it. A
pure function that is neither opaque nor `partial` can be unfolded, while the result of an `IO`
action exists only when the action runs.

# References

Reference counting for a purely functional language is {Informal.citet immutablebeans2019}[]. Our
two mode-dependent example layers are {Informal.citet dropout2014}[] and
{Informal.citet batchnorm2015}[]. Momentum is {Informal.citet polyak1964}[] and the weight-decay
variant is {Informal.citet adamw2019}[]. For the floating-point discussion we follow
{Informal.citet goldberg1991}[] and {Informal.citet flocq2011}[], and the framework we compare
against throughout is {Informal.citet pytorch2019}[].

- Lean 4 language reference:
  [Functions](https://lean-lang.org/doc/reference/latest/Terms/Functions/) and
  [Do notation](https://lean-lang.org/doc/reference/latest/Terms/do--Notation/).
- PyTorch reproducibility notes:
  [Randomness](https://pytorch.org/docs/stable/notes/randomness.html).
- PyTorch API pages:
  [`torch.optim.SGD`](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html),
  [`nn.Dropout`](https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html), and
  [`nn.BatchNorm1d`](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html).
- TorchLean sources:
  {src "TorchLean/NN/Layer.lean"}[`Layer`],
  {src "TorchLean/NN/Sequential.lean"}[`Sequential`],
  {src "TorchLean/NN/Optimizer/Update.lean"}[`optim`],
  {src "TorchLean/NN/Optimizer/TensorOptimizer.lean"}[`optim.TensorOptimizer`], and
  {src "TorchLean/Verify/RuntimeApprox/OptimizerContract.lean"}[`optim.Contract`].

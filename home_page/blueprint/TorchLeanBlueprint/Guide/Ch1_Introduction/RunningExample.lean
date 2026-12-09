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
import TorchLean.NN.Builder
import TorchLean.NN.Sequential.Execution
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.NN.Sequential
import TorchLean.NN.Models.MLP
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open CROWN.FlatBox (linfBox)
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the `quickstart_mlp` program, which fits a two-layer network to a known function. -/

#doc (Manual) "Running Example" =>
%%%
tag := "running-example"
file := "Running-Example"
%%%

This tutorial follows one small program from its definition to a verification query: the
`quickstart_mlp` example, which fits a two-layer ReLU network to a known piecewise-linear function.
Because the target is known, we can do more than watch the loss decrease. We can write down weights
that represent the target exactly, check the backward pass against difference quotients, and
propagate an input region through the lowered graph to see how the output bounds change. The program
is {src "TorchLeanExamples/Quickstart/MLP.lean"}[`TorchLeanExamples/Quickstart/MLP.lean`]; the
examples on this page restate its definitions so that each step can be run on its own.

The task is to learn the piecewise-linear function

$$`y(x_1,x_2)
  =0.8\,\operatorname{ReLU}(x_1+x_2)
   -0.4\,\operatorname{ReLU}(x_2-x_1)+0.2`

on a grid in $`[-1,1]^2`, where $`x_1` and $`x_2` are the two input coordinates and ReLU replaces
negative values with zero. Each term changes slope along a line through the input plane. A single
affine layer can't represent these changes, but two ReLU units suffice, so we can separate the
network's ability to represent the target from the optimizer's success in finding it.

# Model Definition

The model is a two-layer MLP:

```lean (name := reSource)
-- The architecture stays fixed while we inspect
-- initialization, gradients, and input bounds.
def reModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]
```

The type carries most of the information. `nn.Builder` means that constructing the model consumes a
deterministic seed stream, and `nn.Sequential [2] [1]` means that the initialized model maps a
length-two tensor to a length-one tensor. Composition checks the hidden width `8`: the first linear
layer produces length eight, ReLU preserves the shape, and the second linear layer expects length
eight.

With the second layer's input width changed to `7`, the composition fails:

```lean +error -keep (name := reBad)
-- The final layer asks for seven inputs, but the preceding
-- layer produces eight.
def reBadModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 7 1
  ]
```

```leanOutput reBad (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [7], but layer 1 outputs [8].
Change layer 2's input shape or insert a layer that converts [8] to [7].
```

Layers are numbered from one. Since ReLU preserves shape, the final layer forces ReLU's input
shape to `[7]`, so the diagnostic reports that layer 2, the ReLU, can't consume the `[8]` output of
layer 1. Lean rejects the composition before any forward pass runs.

The model returns a one-element tensor rather than a scalar, because the shape-indexed layer API
treats the output feature dimension uniformly. Dataset targets therefore have shape `[1]`, not `[]`
and not `[batch]`.

# Seeded Initialization

Linear layers need initial weights and biases. Drawing them from a global random generator would
make the model definition depend on ambient state, so TorchLean represents initialization as a pure
state computation:

```lean (name := reInitDef)
-- Materialize the builder with seed 2026. Later examples
-- refer to this initial payload.
def reInit : nn.Sequential [2] [1] := nn.build 2026 reModel
```

The same builder and seed always produce the same initialization stream, and {lean}`reInit`
records both the architecture and its initial parameter values. Its parameter shapes are:

```lean (name := reShapes)
-- Inspect the four state tensors in the order consumed by
-- the forward program.
#eval nn.Sequential.stateShapes reInit
```

```leanOutput reShapes
[[8, 2], [8], [1, 8], [1]]
```

In layer order, these are the first-layer weights `[8, 2]`, the first-layer bias `[8]`, the
second-layer weights `[1, 8]` and the second-layer bias `[1]`. The ReLU has no parameters. The
initial values form a payload indexed by exactly this shape list:

```lean (name := reState)
-- The state type depends on this model's complete internal
-- shape list.
#check nn.initialState reInit
```

```leanOutput reState (whitespace := lax)
nn.initialState reInit Float : TensorPack Float
  reInit.stateShapes
```

The payload's type mentions `reInit.stateShapes`, so it records the hidden layout as well as the
input and output shapes: sixteen entries in the first weight tensor, eight in its bias, eight in
the second weight tensor and one in its bias, thirty-three numbers in four tensors. A function
consuming this state can pattern-match on the four groups without looking up string keys. The type
doesn't identify which training run produced a payload, though: two states with the same layout
have the same type.

The order is part of the forward program's interface, not a PyTorch-style dictionary of names.
Checkpoint adapters can use names at an external boundary, but they eventually have to construct
this typed, ordered payload.

## PyTorch State Dictionaries

PyTorch's `state_dict` names the corresponding tensors
{Informal.citep pytorch2019}[]:

```
>>> # Compare state names and shapes; the parameterless ReLU
>>> # contributes no dictionary entries.
>>> model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
>>> list(model.state_dict().keys())
['0.weight', '0.bias', '2.weight', '2.bias']
>>> [tuple(v.shape) for v in model.state_dict().values()]
[(8, 2), (8,), (1, 8), (1,)]
```

The four shapes and their order match the Lean shape list. The keys differ: PyTorch's strings
encode a position in the module list, which is why index `1`, the parameterless ReLU, is missing,
while Lean identifies each tensor by its position in a type-level list. Reordering entries of
different shapes is a type error, but swapping two entries of the same shape still requires a
value-level check. The {ref "pytorch-roundtrip"}[round trip page] translates between the two
conventions.

# The Dataset

With ReLU written out on scalars, the target is:

```lean (name := reTargetDef)
-- Two ReLU terms create sloped regions separated by a flat
-- region with value 0.2.
def reTarget (x : Tensor Float [2]) : Tensor Float [1] :=
  let relu (v : Float) := if v < 0.0 then 0.0 else v
  [0.8 * relu (x[0] + x[1])
    - 0.4 * relu (x[1] - x[0]) + 0.2]
```

Three grid corners and a held-out point cover the sloped and flat parts of the target:

```lean (name := reTargetEval)
-- Evaluate three grid corners and one point between grid
-- coordinates to locate those regions.
#eval reTarget [1.0, 1.0]
#eval reTarget [-1.0, 1.0]
#eval reTarget [-1.0, -1.0]
#eval reTarget [0.25, -0.75]
```

```leanOutput reTargetEval
[1.800000]
```

```leanOutput reTargetEval
[-0.600000]
```

```leanOutput reTargetEval
[0.200000]
```

```leanOutput reTargetEval
[0.200000]
```

At `[1, 1]`, the first ReLU receives two and the second zero, giving `0.8 * 2 + 0.2 = 1.8`. At
`[-1, 1]` the roles switch, giving `-0.4 * 2 + 0.2 = -0.6`. At the remaining two points both terms
vanish. A learner therefore has to find where each contribution turns on, which a single affine map
can't express.

Both ReLUs are off when $`x_1+x_2\le0` and $`x_2\le x_1`, so the target is flat at `0.2` on that
region. The held-out point `[0.25, -0.75]` lies inside it and between the grid coordinates used for
training, so its prediction tests the learned function away from the sampled inputs. A small
training loss on the grid doesn't determine what the fitted function does between grid points.

Sampling five positions on each input axis gives 25 examples:

```lean (name := reGrid)
-- Five positions on each axis produce 25 rows, each
-- containing two input coordinates.
#check Tensor.cartesianProd [5, 5]
  (Tensor.linspace (-1.0 : Float) 1.0 5,
    Tensor.linspace (-1.0) 1.0 5, ())
```

```leanOutput reGrid (whitespace := lax)
Tensor.cartesianProd [5, 5] (Tensor.linspace (-1.0) 1.0 5, Tensor.linspace (-1.0) 1.0 5, ()) :
  Tensor Float [Shape.size [5, 5], Shape.rank [5, 5]]
```

The printed type keeps the generator's expressions `Shape.size [5, 5]`, the number of points, and
`Shape.rank [5, 5]`, one column per axis. They reduce to `25` and `2`, so this shape is
definitionally equal to `[25, 2]` and to `[5 * 5, 2]`.

`Tensor.mapLeading` applies the target to each row; the operation isn't specific to vectors or to
regression:

```lean (name := reData)
-- Apply the same target to each input row before pairing
-- inputs and length-one labels.
def reData : Data.Dataset [2] [1] :=
  let axis : Tensor Float [5] :=
    Tensor.linspace (-1.0) 1.0 5
  let inputs := Tensor.cartesianProd [5, 5] (axis, axis, ())
  Data.fromTensors inputs
    (Tensor.mapLeading [5 * 5] reTarget inputs)
```

`mapLeading [5 * 5]` treats the first axis as the sample axis and passes each length-two row to
`reTarget`. That function returns shape `[1]`, so the target tensor has shape `[25, 1]`.
`Data.fromTensors` then pairs rows with the same sample index. The construction never reorders rows
or generates targets separately, so the pairing of inputs and labels can be read off the
expression. This matters when debugging training, since correct shapes alone don't rule out labels
attached to the wrong rows.

# Training

A trainer combines the model, objective, optimizer, seed and runtime choices:

```
-- Preserve the command-line runtime choices while setting
-- the training objective and optimizer.
def trainer := Trainer.create model
  { runtime with
      objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := seed }
```

The complete checked-in command, run from the repository root:

```terminal
# Train the checked-in MLP example for 200 updates from
# initialization seed 2026.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu \
  --steps 200 \
  --seed 2026
```

The command reports the dataset size, the mean loss before and after training, periodic step
losses, and predictions at the held-out input. The two kinds of loss measure different things:
`mean_loss` averages over all 25 examples, while a step loss is the loss of the single example used
for that update, so a low step loss can coexist with a much larger dataset mean.

`trained(heldout)` should be compared with the target `0.2`. It measures the fit at one point
between grid locations, which is a different question from the average error on the training grid.

## IEEE Binary32 Reference Execution

With `--arithmetic ieee`, the same command replaces the native binary32 operations (Lean's
`Float32`, the default) with FloatLib's executable software binary32:

```terminal
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 200 \
  --seed 2026 --arithmetic ieee
```

The model, seed, samples and Adam settings are those of the native command above. Only the scalar
type changes, to FloatLib's `ExecFloat.Binary 8 23`, so the forward pass, the backward pass and the
optimizer all use the reference arithmetic. Matching printed decimals in the starting loss, final
loss and held-out prediction would establish agreement only at display precision, for these runs.
The {ref "floats"}[floating-point chapter] explains how rounding can separate the results, and the
{ref "motivation"}[motivation page] shows a bound-propagation example where native and reference
arithmetic disagree.

## PyTorch Training Comparison

The following PyTorch program uses the same architecture, 25-point grid, target, mean squared error
and Adam learning rate. Its loop takes a full batch at each step, and that difference matters when
comparing the results.

```terminal
python3 - <<'PY'
# Compare a full-batch PyTorch run; its initial weights and
# update schedule differ.
import torch
from torch import nn

torch.manual_seed(2026)
model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
axis = torch.linspace(-1, 1, 5)
grid = torch.cartesian_prod(axis, axis)
ys = (0.8 * torch.relu(grid[:, 0] + grid[:, 1])
      - 0.4 * torch.relu(grid[:, 1] - grid[:, 0]) + 0.2).unsqueeze(1)
heldout = torch.tensor([0.25, -0.75])
opt = torch.optim.Adam(model.parameters(), lr=0.03)
with torch.no_grad():
    print("mean_loss(before) =", nn.MSELoss()(model(grid), ys).item())
for step in range(200):
    opt.zero_grad()
    loss = nn.MSELoss()(model(grid), ys)
    loss.backward()
    opt.step()
with torch.no_grad():
    print("mean_loss(after) =", nn.MSELoss()(model(grid), ys).item())
    print("trained(heldout) =", model(heldout).item())
PY
```

The PyTorch loop evaluates 25 examples per update, 5000 example gradients over 200 steps against
200 for the Lean command, and the two libraries use different initialization generators. Comparing
their final losses therefore compares two training procedures and doesn't isolate the arithmetic.
That comparison needs the same initial parameter tensors and the same samples in the same update
order.

# The Training Step

For one sampled pair $`(x,y)`, the runtime performs:

1. read the current four parameter tensors
2. compute `Linear -> ReLU -> Linear`
3. compute the regression loss
4. seed the loss cotangent with one
5. traverse the autograd tape backward to obtain parameter gradients
6. update Adam's first and second moments
7. replace each parameter with its updated value
8. release or retain runtime buffers according to ownership.

Write the four parameter tensors as $`\theta=(W_1,b_1,W_2,b_2)`. The weight matrices map two input
coordinates to eight hidden coordinates and eight hidden coordinates to one output, and the biases
have lengths eight and one. The forward map is

$$`f_\theta(x)
  =W_2\,\operatorname{ReLU}(W_1x+b_1)+b_2`.

Step 2 has a specification-level counterpart that runs on its own. `MLP.forward` is this equation
as a pure function of two weight-and-bias records, with no autograd tape, although its tensor
operations can still allocate intermediate buffers:

```lean (name := reForward)
-- Unpack the initial state in layer order and evaluate it
-- at the held-out input.
def reHeldout : Tensor Float [2] := [0.25, -0.75]

def rePred : Tensor Float [1] :=
  match nn.Sequential.initState
      (m := reInit) with
  | .cons w1 (.cons b1 (.cons w2 (.cons b2 .nil))) =>
      MLP.forward (α := Float)
        { weight := w1, bias := b1 }
        { weight := w2, bias := b2 } reHeldout

#eval rePred
```

```leanOutput reForward
[-0.047640]
```

The pattern match reads the four tensors of the initial state. This value can be compared with
`untrained(heldout)` from the command above: both start from the seed-2026 payload, but this
calculation uses binary64 `Float`, while the trainer uses its configured arithmetic. A disagreement
beyond rounding would point to an error in the MLP equations or in loading or executing the state.
The pure forward map also gives proofs a computation to refer to without tape management. The
comparison covers one input; equality for all inputs requires a theorem. The derivative and
interval examples below keep using this initial payload.

For a single example the loss is a scalar function of $`\theta`, even though the prediction has
shape `[1]`. Reverse mode computes vector-Jacobian products from that scalar back to all four
tensors {Informal.citep baydin2018}[], and Adam uses those gradients and its optimizer state to
construct the next payload.

Reasoning about that update means connecting the eager runtime's saved tensors and tape nodes to an
ideal VJP. TorchLean's autograd proofs state the derivative rules, rounded VJP error transformers
bound the numerical discrepancy, and optimizer contracts describe how the gradients enter SGD,
momentum and AdamW updates {Informal.citep adamw2019}[].

# Exact Representation of the Target

The target needs only two of the eight hidden units, and their parameters can be read off its
definition. The term $`0.8\operatorname{ReLU}(x_1+x_2)` is one hidden unit with incoming row
$`(1,1)` and outgoing weight $`0.8`, and $`-0.4\operatorname{ReLU}(x_2-x_1)` is a second unit with
row $`(-1,1)` and outgoing weight $`-0.4`. That leaves $`+0.2` as the output bias:

```lean (name := reExact)
-- Encode the target directly with two hidden units, then
-- check its finite-grid loss.
def reExactHidden : Linear Float 2 2 :=
  { weight := [[1.0, 1.0], [-1.0, 1.0]]
    bias := [0.0, 0.0] }

def reExactOut : Linear Float 2 1 :=
  { weight := [[0.8, -0.4]], bias := [0.2] }

def reExact (x : Tensor Float [2]) : Tensor Float [1] :=
  MLP.forward (α := Float)
    reExactHidden reExactOut x

def reGridInputs : Tensor Float [5 * 5, 2] :=
  let axis : Tensor Float [5] :=
    Tensor.linspace (-1.0) 1.0 5
  Tensor.cartesianProd [5, 5] (axis, axis, ())

/-- Mean squared error of any candidate forward map over
the 25 training points, so competing parameter settings can
be compared on the same footing. -/
def reGridLoss
    (f : Tensor Float [2] → Tensor Float [1]) : Float :=
  Tensor.mseLoss
    (Tensor.mapLeading [5 * 5] f reGridInputs)
    (Tensor.mapLeading [5 * 5] reTarget reGridInputs)

#eval (reExact [0.25, -0.75], reExact [1.0, 1.0])
#eval reGridLoss reExact
-- Six printed decimals could hide a small nonzero loss, so
-- compare with zero directly.
#eval reGridLoss reExact == 0.0
```

```leanOutput reExact (whitespace := lax)
([0.200000], [1.800000])
```

```leanOutput reExact (whitespace := lax)
0.000000
```

```leanOutput reExact (whitespace := lax)
true
```

The hidden rows compute the two linear forms in `reTarget`, and the readout applies their
coefficients. The computed grid loss is zero, also beyond the six printed decimals, as the Boolean
test confirms, and the held-out prediction is `0.2`.

Over the reals, this network represents the target by construction. The floating-point test covers
only the finite grid; it doesn't establish equality for every input, including overflow and
non-finite cases. Since the eight-unit architecture contains this two-unit network, a nonzero error
after training can't be explained by insufficient width alone. That is the distinction between
{ref "approximation-theory"}[approximation theory] and {ref "optimization-theory"}[optimization
theory]. A zero-loss run also need not recover these particular weights, because of the symmetries
below.

## Parameter Symmetries

These weights are not the only exact solution. ReLU is positively homogeneous, so scaling a hidden
row by $`c>0` and its outgoing weight by $`1/c` leaves the function unchanged, and so does
permuting the hidden units:

```lean (name := reSymmetry)
-- Row scaled up by four, outgoing weight down by four.
def reScaledHidden : Linear Float 2 2 :=
  { weight := [[4.0, 4.0], [-1.0, 1.0]]
    bias := [0.0, 0.0] }

def reScaledOut : Linear Float 2 1 :=
  { weight := [[0.2, -0.4]], bias := [0.2] }

-- The same two units, listed in the other order.
def rePermHidden : Linear Float 2 2 :=
  { weight := [[-1.0, 1.0], [1.0, 1.0]]
    bias := [0.0, 0.0] }

def rePermOut : Linear Float 2 1 :=
  { weight := [[-0.4, 0.8]], bias := [0.2] }

def reScaled (x : Tensor Float [2]) : Tensor Float [1] :=
  MLP.forward (α := Float)
    reScaledHidden reScaledOut x

def rePerm (x : Tensor Float [2]) : Tensor Float [1] :=
  MLP.forward (α := Float)
    rePermHidden rePermOut x

#eval (reGridLoss reScaled, reGridLoss rePerm)
#eval (reGridLoss reScaled == 0.0,
  reGridLoss rePerm == 0.0)
```

```leanOutput reSymmetry (whitespace := lax)
(0.000000, 0.000000)
```

```leanOutput reSymmetry (whitespace := lax)
(true, true)
```

Both alternatives have zero computed loss on the grid. For the rescaling, floating-point agreement
also depends on the scale: multiplying by four only shifts an exponent, and
$`4\cdot\mathtt{fl}(0.2)` happens to equal $`\mathtt{fl}(0.8)`. With $`c=3` the two networks
would agree over $`ℝ` but could differ in the last bit.

Over the reals, positive rescaling and permutation of hidden units give distinct parameters for the
same function, while repeated or zero units can make some of these transformations coincide.
Recovering weights therefore needs an identifiability convention; the eight-unit model, for
instance, can embed the two-unit network with six inactive units. The properties that can be
stated, and that {ref "verification"}[the verification chapter] states, concern the *function* a
parameter vector denotes: its value at a point, its bound over a region, its distance from another
function. These properties are invariant under the real-valued symmetries above, even though the
individual weights are not.

# Checking the Gradient Against a Difference Quotient

A decreasing loss doesn't validate a backward pass, since some incorrect updates still reduce the
objective. A separate derivative check compares the backward implementation with changes in the
forward computation {Informal.citep griewank2000}[].

The standard check perturbs a parameter and takes a difference quotient, as
`torch.autograd.gradcheck` does. On the TorchLean side, `autograd.Model.vjp` pulls a cotangent
back through the model and returns the gradients of its four state tensors, in the order first
weights, first bias, second weights, second bias, together with the gradient with respect to the
input. For the comparison we return to the seeded eight-unit model and split its payload into two
weight-and-bias records. Its first-layer pre-activations at the held-out point are:

```lean (name := reGradPre)
-- Find which initial hidden units can transmit a derivative
-- at the held-out point.
def reL1 : Linear Float 2 8 :=
  match nn.Sequential.initState
      (m := reInit) with
  | .cons w1 (.cons b1 (.cons _ (.cons _ .nil))) =>
      { weight := w1, bias := b1 }

def reL2 : Linear Float 8 1 :=
  match nn.Sequential.initState
      (m := reInit) with
  | .cons _ (.cons _ (.cons w2 (.cons b2 .nil))) =>
      { weight := w2, bias := b2 }

def rePre : Tensor Float [8] :=
  Linear.forward (α := Float) reL1 reHeldout

#eval (List.finRange 8).map
  fun i => decide (0.0 < rePre[i])
#eval (rePre[0], rePre[5])
```

```leanOutput reGradPre
[false, false, false, false, false, true, false, false]
```

```leanOutput reGradPre
(-0.479660, 0.154824)
```

Only hidden unit five has a positive pre-activation at `[0.25, -0.75]`, so the other seven output
zero after ReLU. This is the activation pattern of the randomly initialized model, not of the
two-unit construction, and it leaves a single active path for the gradient.

Hold the other parameters fixed and consider the loss as a function of the first-layer weights. At
the held-out point, with prediction $`y` and target $`t`, the loss is the squared difference, so
the cotangent supplied to the backward pass is $`\partial L/\partial y = 2(y-t)`:

```lean (name := reGradAn)
-- Hold three parameter tensors fixed and differentiate the
-- loss with respect to W1.
def reLossAt (w1 : Tensor Float [8, 2]) : Float :=
  let y := MLP.forward (α := Float)
    { weight := w1, bias := reL1.bias } reL2 reHeldout
  let d := y[0] - (reTarget reHeldout)[0]
  d * d

def reAnalyticW1 : IO (Tensor Float [8, 2]) := do
  let y := MLP.forward (α := Float)
    reL1 reL2 reHeldout
  let dLdy : Tensor Float [1] :=
    [2.0 * (y[0] - (reTarget reHeldout)[0])]
  let (grads, _) ←
    autograd.Model.vjp reInit
      (nn.Sequential.initState (m := reInit))
      reHeldout dLdy
  match grads with
  | .cons dW1 _ => pure dW1

#eval reLossAt reL1.weight
#eval reAnalyticW1
```

```leanOutput reGradAn
0.061326
```

```leanOutput reGradAn
[[0.000000, 0.000000],
 [0.000000, 0.000000],
 [0.000000, 0.000000],
 [0.000000, 0.000000],
 [0.000000, 0.000000],
 [0.038100, -0.114300],
 [0.000000, 0.000000],
 [0.000000, 0.000000]]
```

The first value is the squared error of the initial network at this one input, not the mean
training loss that the command reports. The second is a matrix with the shape of `W1` whose entries
are the partial derivatives of this loss with respect to each weight. The cotangent `2 * (y - t)`
already includes the derivative of the loss; supplying one instead would compute the derivative of
the prediction. Both cotangents have the same tensor shape, so this mistake is easy to make when
calling a backward routine by hand.

Seven rows are zero because their ReLU units are inactive. In row five the two entries are in ratio
$`-3`, which is $`x_2/x_1=-0.75/0.25`. If $`\delta_i` denotes the loss derivative with respect to
unit $`i`'s pre-activation, then $`\partial L/\partial (W_1)_{ij}=\delta_i x_j`, so each row is a
scalar multiple of the input vector.

To check that `0.038100` is a derivative, perturb that entry up and down and take a central
difference of the loss:

```lean (name := reGradFd)
-- Change only one weight in each direction. Invalid
-- coordinates propagate as none.
def reCentral (row col : Nat) (delta : Float) :
    Option Float := do
  let w1 := reL1.weight
  let up   ← w1.modify? [row, col] (· + delta)
  let down ← w1.modify? [row, col] (· - delta)
  pure ((reLossAt up - reLossAt down) / (2.0 * delta))

#eval reCentral 5 0 1.0e-5
#eval reCentral 5 1 1.0e-5
```

```leanOutput reGradFd
some 0.038100
```

```leanOutput reGradFd
some (-0.114300)
```

Both entries agree with the backward pass to every printed digit. Each quotient changes one weight
and holds the other weights, the biases, the input and the target fixed.

`Tensor.modify?` returns an `Option` because its coordinates are runtime natural numbers. The `do`
block propagates a failed lookup, and `some` confirms that these coordinates exist. The helper
doesn't check that `delta` is nonzero or small enough; every call here uses a nonzero value.

## Finite-Difference Step Size

For a smooth function, the error of a central difference typically has a shallow U shape as a
function of the step. Truncation error scales as $`\delta^2`, while rounding in the subtracted
values is amplified by $`1/\delta`, and the best step depends on the function and on the
evaluation error. The relative error against the backward pass, in units of $`10^{-12}`:

```lean (name := reGradSweep)
-- Report relative disagreement in units of 1e-12 while
-- reducing the perturbation size.
def reRelErr (delta : Float) : IO Float := do
  let w1 ← reAnalyticW1
  pure <| match reCentral 5 0 delta, w1.get? [5, 0] with
    | some fd, some ad =>
        Float.abs (fd - ad) / Float.abs ad * 1.0e12
    | _, _ => 1.0e12

#eval [1.0e-2, 1.0e-3, 1.0e-4].mapM reRelErr
#eval [1.0e-5, 1.0e-6, 1.0e-8].mapM reRelErr
```

```leanOutput reGradSweep
[0.010199, 0.128579, 1.130258]
```

```leanOutput reGradSweep
[8.415194, 99.476902, 3178.744561]
```

A displayed value of about 99 means a relative disagreement of about `99 * 1e-12`, not a factor of
99 between the derivatives. The division is by the absolute analytic entry, which is nonzero for
this active weight; a zero entry would need a different criterion, such as an absolute error. The
fallback value in `reRelErr` marks a failed coordinate lookup, not a measured error, and with the
fixed valid indices used here every displayed value comes from the successful branch.

The error is already at rounding level for $`\delta=10^{-2}` and grows as the step shrinks. As long
as the ReLU pattern doesn't change, the real-valued loss is *exactly* quadratic in this weight.
Unit five is affine in $`(W_1)_{50}`, the second layer is affine in that unit, and the squared
error turns the composition into a parabola. A central difference is exact on a parabola, so there
is no truncation error to trade against cancellation, and shrinking $`\delta` only destroys
significant digits.

The finite-difference test checks local agreement in one activation region. It doesn't certify
every input or settle the derivative convention at a kink.

## Crossing an Activation Boundary

Perturbing an entry of an inactive row instead:

```lean (name := reGradDead)
-- A large perturbation can activate a unit whose derivative
-- at the original point is zero.
#eval reCentral 0 0 1.0e-5
#eval reCentral 0 0 1.0
#eval reCentral 0 0 3.0
```

```leanOutput reGradDead
some 0.000000
```

```leanOutput reGradDead
some 0.000000
```

```leanOutput reGradDead
some (-0.008110)
```

The difference quotient is zero for steps of $`10^{-5}` and $`1`. Unit zero has pre-activation
$`-0.4797`, and the perturbed entry enters it multiplied by $`x_1=0.25`, so the unit becomes active
only for $`\delta>1.92`. At $`\delta=3` the upward perturbation activates it and the downward one
doesn't, the two loss values differ, and the quotient reports `-0.008110` where the derivative is
zero.

With a step this large the quotient spans two activation regions, so it need not approximate the
derivative at the original weights. At an activation boundary the ordinary derivative may not exist;
generalized derivatives give a set-valued description {Informal.citep bolte2020}[]. A
finite-difference check alone doesn't establish that both perturbations stay in one region. The
derivative theorems in {ref "autograd-proofs"}[the autograd proofs chapter] state their activation
hypotheses, and {ref "verification"}[the verification chapters] use relaxations that are valid over
an entire input region.

## PyTorch Gradient Checks

PyTorch's `gradcheck` packages the perturbations and comparisons into one call:

```
# Initialize a separate PyTorch model in double precision
# and check its derivatives by finite differences.
# Python / PyTorch
import torch
torch.manual_seed(2026)

net = torch.nn.Sequential(
    torch.nn.Linear(2, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 1),
).double()

x = torch.tensor([0.25, -0.75], dtype=torch.float64)
t = torch.tensor([0.2], dtype=torch.float64)

def loss(w1):
    hidden = torch.relu(torch.nn.functional.linear(x, w1, net[0].bias))
    prediction = torch.nn.functional.linear(hidden, net[2].weight, net[2].bias)
    return ((prediction - t) ** 2).sum()

w1 = net[0].weight.detach().clone()
w1.requires_grad_(True)
print(torch.autograd.gradcheck(loss, (w1,), eps=1e-6))
```

The recorded run reports `True`. It checks PyTorch's own, separately initialized payload and
doesn't compare its gradients with the Lean payload above. Double precision suits `gradcheck`'s
default tolerances (the Lean version already uses binary64 `Float`). The Python loss uses its
argument `w1` as given, which keeps the autograd connection that wrapping it in a fresh `Parameter`
would break. `gradcheck` compares all coordinates and returns a Boolean on success. That suits a
test suite, but it hides the structure examined above: which rows are inactive, which entries are
proportional to the input, and how the error behaves as the step shrinks.

# Device Selection

The model definition doesn't mention CPU or GPU. Device selection belongs to the runtime
configuration:

```terminal
# Run the training example with a CPU execution request.
scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 200
```

or, in a build with LibTorch for an NVIDIA GPU:

```terminal
# Build with CUDA support and request CUDA execution for the
# same example.
scripts/lake.sh -R -Kcuda=true exe torchlean \
  quickstart_mlp --device cuda --steps 200
```

On an AMD GPU, `-Krocm=true`, with `-Klibtorch_home` pointing at a ROCm build of torch, takes the
place of `-Kcuda=true`. The device is still requested as `--device cuda`, because a ROCm build of
torch names its devices `cuda`.

In each case the model type and parameter layout are unchanged. The selected backend profile plans
the operations with the capsules available in that build, and `--show-backend` prints the resulting
plan. Each entry names the provider, the trust level, the VJP source and the reduction order,
followed by how the operation is justified (the layout line is wrapped here to fit the page):

```
  linear: reference.linear provider=reference trust=checked vjp=torchlean-tape reduction=fixed-left
    shape: shape safety for linear; guarded at runtime by portable runtime shape checks
    layout: canonical-tensor layout compatibility for linear;
      guarded at runtime by typed tensor layout
```

The complete report lists the capsules selected by the profile. It describes the intended
implementations and isn't evidence that each native kernel executed.
{ref "backend-selection"}[Backend Selection] explains how the planner selects capsules and what each
trust level means.

# Lowering the Forward Map

Verification starts from an initialized model and a concrete parameter payload:

```lean (name := reLower)
-- Ask for the lowering type without claiming that a
-- particular call has succeeded.
#check IR.lowerForward
  (nn.Sequential.forward reInit (α := Float))
  (nn.initialState reInit)
```

```leanOutput reLower (whitespace := lax)
IR.lowerForward (fun {m} [Monad m] [Ops m Float] => reInit.forward nn.Mode.eval)
  (nn.initialState reInit Float) : Except String (IR.LoweredGraph Float)
```

The lowered program is the model's forward pass in evaluation mode, written against an interpreter
monad `m` with operations `Ops m Float`; `IR.lowerForward` runs it under its recording interpreter.

On success, `IR.LoweredGraph Float` holds a graph of registered operators (`IR.Graph`), its payload
of constants (`IR.Payload Float`) and the reference of every recorded value. The graph's input is
node `0`, and its one output is the model's output. Each node records its operator, typed by its
ports, and the references it reads, while the payload's scalar type fixes how its entries are
represented. The other case of the `Except` is a lowering error, which the examples below propagate
through a `do` block.

Each layer becomes a registered operator reading its parameter constants. The node count is:

```lean (name := reNodes)
-- Evaluate the lowering and extract its node count only
-- from a successful result.
#eval (IR.lowerForward
    (nn.Sequential.forward reInit (α := Float))
    (nn.initialState reInit)).map
  fun l => l.graph.nodes.size
```

```leanOutput reNodes
Except.ok 8
```

The eight nodes are the graph input (node `0`), one constant node per parameter tensor, one `linear`
node per linear layer reading its weight, its bias and its input, and one ReLU node. The output
ports of each operator node follow from its operator (`IR.Node.outs`). The
{ref "graphs-and-ir"}[graph IR page] walks through the node list.

Lowering with `nn.initialState reInit` analyzes the initial model. For a supported training result,
`trained.verify` analyzes its snapshot, and `trained.state` gives the payload for a graph-level
workflow; a saved exact-bits checkpoint is another way to keep it. Reusing the initial state after
training would analyze a different function, so everything below describes the network at seed
`2026`, before any Adam step.

# Input Regions

A forward evaluation gives the model's output at one input $`x`. Verification usually asks a
quantified question. Around the held-out point

$$`c=(0.25,-0.75)`,

an $`\ell_\infty` ball of radius $`\varepsilon` is the box

$$`B_\varepsilon(c)
 =\{x\mid |x_i-c_i|\leq\varepsilon\text{ for }i=1,2\}`.

`FlatBox.linfBox` builds this box from the center and a radius `eps` in every coordinate, and
`CROWN.Op.IntervalTable.ibp` places it at the input of the lowered graph and propagates one interval
per coordinate through the graph {Informal.citep gowal2018}[]. `reBox` rejects a radius that is not
finite or has its sign bit set, which covers the negative radii and `-0.0`
(`Verification.validateRadius`), and checks the output shape before returning the bounds:

```lean (name := reBoxDef)
-- Check the radius, place the input region at the input
-- of the lowered graph and check the output dimension.
def reBox (eps : Float) :
    Except String
      (Tensor Float [1] × Tensor Float [1]) := do
  Verification.validateRadius eps
  let lowered ← IR.lowerForward
    (nn.Sequential.forward reInit (α := Float))
    (nn.initialState reInit)
  let ibp := CROWN.Op.IntervalTable.ibp lowered.graph
    lowered.payload (linfBox reHeldout (Tensor.full _ eps))
  let out ← CROWN.BoundRun.outputBox lowered.graph ibp.boxes
  if h : out.dim = 1 then
    return ((out.cast h).lo, (out.cast h).hi)
  else
    throw "expected one output coordinate"
```

The branch `if h : out.dim = 1` provides evidence that the flat output box has one coordinate, and
`out.cast h` uses that evidence to return the box over vectors of shape `[1]` without rounding its
endpoints again. If the dimension differs, the function returns an error.

At radius zero, the region is the held-out point. `linfBox` rounds the endpoints outward, so the box
extends the point to the adjacent floating-point value on each side. Its output bounds can be
compared with the earlier prediction:

```lean (name := reBoxZero)
-- Collapse the region to the held-out input to compare with
-- the earlier forward value.
#eval reBox 0.0
```

```leanOutput reBoxZero
Except.ok ([-0.047640], [-0.047640])
```

Both endpoints print as `-0.047640`, matching {lean}`rePred` at this point and precision. This is a
regression check of lowering and payload handling, not a proof that the two functions agree on all
inputs. Outward rounding of the input box and of each operation can also give an output enclosure
of nonzero width.

With radius `0.05`, the box contains a neighborhood of the point:

```lean (name := reBoxEps)
-- Allow each input coordinate to move by 0.05 in either
-- direction.
#eval reBox 0.05
```

```leanOutput reBoxEps
Except.ok ([-0.060287], [-0.034993])
```

These are the computed endpoints, rounded for display. Reading them as an enclosure of the output
over the whole input box requires a soundness theorem for this graph and arithmetic, and it requires
the exact outward-rounded endpoint bits rather than the printed decimals.

## Output Width and Input Radius

Dividing the width of the output interval by the input radius at several scales shows how the
enclosure grows with the region:

```lean (name := reWidths)
-- Compare width per unit input radius. These calls use
-- positive radii and the initial state.
def reWidth (eps : Float) : Float :=
  match reBox eps with
  | .ok (lo, hi) => hi[0]! - lo[0]!
  | .error _ => 0.0

#eval [0.01, 0.05, 0.1].map fun e => reWidth e / e
#eval [0.5, 1.0].map fun e => reWidth e / e
```

```leanOutput reWidths
[0.505866, 0.505866, 0.505866]
```

```leanOutput reWidths
[0.414648, 1.326461]
```

The helper returns zero on an error to keep this display short. A verification tool has to keep
the `Except` result instead, since a failure is not an interval of zero width.

The first three ratios agree at the displayed precision. In the ideal real computation on these
small boxes, only one hidden unit is active. Its affine output has width
$`2\varepsilon\lVert a\rVert_1` for the effective row $`a`, and with a single active path there is
none of the dependency loss that can arise even in a multi-path affine network.

For the last two ratios, the output width no longer scales linearly with the radius. ReLU crossings
change the piecewise affine behavior, and interval dependency loss may also contribute. The ratio of
width to radius doesn't measure looseness directly, which would require an independent bound on the
true range. Affine relaxations reduce this loss by propagating a linear function of the input
instead of a pair of numbers {Informal.citep crown2018}[]{Informal.citep autolirpa2020}[].

## Output Properties

For this one-output regression model, fix a tolerance $`\delta` around the target value `0.2`. The
property is

$$`\forall x\in B_\varepsilon(c),\qquad
  |f_\theta(x)-0.2|\leq\delta`.

A computed output interval $`[\ell,u]` establishes it when

$$`0.2-\delta\leq \ell
  \quad\text{and}\quad
  u\leq 0.2+\delta`,

provided a soundness theorem covers the graph operations, payload, input bounds and scalar
semantics used by the pass.

For $`\varepsilon=0.05`, the computed interval `[-0.060287, -0.034993]` passes this sufficient test
only for $`\delta \ge 0.260287`. A loose enclosure can't determine the smallest valid tolerance or
refute a property by itself, but the center prediction already refutes every tolerance below
`0.247640`. Given a sound enclosure, the upper endpoint shows that every output in this region is
negative; it doesn't establish an upper bound of `-0.06`.

# Trained Parameters

The interval above encloses negative outputs because `reBox` lowers `nn.initialState reInit`,
while training updates a separate parameter payload. A held-out prediction from the trainer can't
be compared with this box as though both described the same fitted function: the architecture and
the input point agree, but the weights need not.

Bounding the trained network requires its parameter values after training, followed by lowering
and bound propagation with that payload. A saved verification result has to identify those values
together with its input region and arithmetic. Tensor shapes ensure that the forward program accepts
the trained payload, but not that it is the payload a particular claim was proved about.

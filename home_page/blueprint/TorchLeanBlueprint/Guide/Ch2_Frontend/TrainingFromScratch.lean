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
open TorchLean Trainer Arithmetic
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: the training API, the optimizer update rule, and checkpoints. -/

#doc (Manual) "Training" =>
%%%
tag := "training-from-scratch"
file := "Training"
%%%

Training a model means computing a sequence of parameter packs $`\theta_0,\theta_1,\ldots`, where
$`\theta_0` comes from a seeded initializer and each $`\theta_{t+1}` is obtained from $`\theta_t`
by an optimizer update applied to the gradient of a loss. TorchLean exposes this computation at
three levels:

- `Trainer.create` binds a model builder to an objective, an optimizer and a seed, and returns a
  `Trainer`;
- `trainer.train` runs a managed loop over a dataset and returns a `Trainer.TrainedModel` with the
  final parameters and the mean losses before and after training;
- `trainer.open` returns a `Trainer.Session` for programs that drive the loop themselves.

We'll go through the API and the mathematics behind the loss, initialization, the
SGD and Adam update rules, the state an optimizer carries between updates, gradient accumulation
and tensor minibatches, learning-rate schedules, checkpoints, custom loops and training in other
scalar types. Device and arithmetic selection are covered in
{ref "run-configuration"}[Run Configuration].

All examples use one small regression problem, so that the numbers can be compared across
sections. A $`2\to8\to1` ReLU network is fitted to a piecewise-linear function sampled on a
$`5\times5` grid in $`[-1,1]^2`. The held-out input $`x=(0.25,-0.75)` lies between the grid lines,
where the target is $`0.2`.

# A Small Regression Problem

The quickstart command trains the model on the CPU for 200 Adam updates with seed 2026:

```terminal
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 200 --seed 2026
```

```terminal +output
== Quickstart: simple MLP training (seed=2026, steps=200) ==
target(heldout)    = [0.200000]
untrained(heldout) = [-0.047640]
dataset size = 25
mean_loss(before training) = 0.629263
step 25: loss=0.921334
step 50: loss=1.020417
step 75: loss=0.212800
step 100: loss=0.102320
step 125: loss=0.036408
step 150: loss=0.016481
step 175: loss=0.001890
step 200: loss=0.002248
mean_loss(after training) = 0.002308
steps=200 arithmetic=native scalar=Float32 loss=0.629263 -> 0.002308
trained(heldout) = [0.189033]
```

The untrained network predicts `-0.047640` at the held-out point and the trained one `0.189033`.
Each update uses one grid point, and the trainer visits the 25 points in a fixed order, so steps
25, 50 and 75 land on the last grid point of successive passes. The loss on a `step` line is the
loss of that one sample, measured before its update. It rises from `0.921334` to `1.020417`
between the first two passes while the mean loss over the grid falls from `0.629263` to
`0.002308` overall. The complete program is
{src "TorchLeanExamples/Quickstart/MLP.lean"}[`MLP.lean`].

# Model Definition

The model has a two-coordinate input, a hidden layer of eight ReLU units and one output:

```lean (name := tfModelDef)
def tfModel : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]
```

```lean (name := tfModelType)
#check tfModel
```

```leanOutput tfModelType
tfModel : nn.Builder (nn.Sequential [2] [1])
```

An `nn.Builder` is a model description that still needs a seed to initialize its parameters. Its
type records the input and output shapes, `[2]` and `[1]`. The hidden width fixes the shapes of
the internal weights, `[8, 2]` for the first layer and `[1, 8]` for the second.

# Loss And Optimizer

`Trainer.create` attaches the objective, the optimizer and the initialization seed. We use mean
squared error and Adam {Informal.citet adam2015}[] with learning rate `0.03`. Seed 2026 reproduces
the initial weights of the command above.

```lean (name := tfTrainerDef)
-- The quickstart's loss, optimizer and seed.
def tfTrainer (seed : Nat) : Trainer [2] [1] :=
  Trainer.create tfModel
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := seed }
```

The summary lists the layers with their parameter counts and state shapes:

```lean (name := tfSummaryRun)
#eval (tfTrainer 2026).printSummary
```

```leanOutput tfSummaryRun (whitespace := lax)
model:
Sequential: [2] -> [1], layers=3, params=33, state=33
  [0] Linear(2, 8): [2] -> [8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [8] -> [8] params=0, state=0 []
  [2] Linear(8, 1): [8] -> [1] params=9, state=9 [[1, 8], [1]]
```

The first affine layer has $`8\times2` weights and $`8` biases, the second $`1\times8` weights and
one bias, 33 trainable parameters in all. `params` counts trainable parameters and `state` counts
all persistent state, which also includes buffers such as normalization statistics. This model has
none, so the two agree.

For regression the default objective is mean squared error. For a prediction and a target with
$`n>0` entries, the loss is

$$`
L(\theta;x,y)
=
\frac1n\sum_{i=1}^{n}
\left(F_\theta(x)_i-y_i\right)^2.
`

Here the output has shape `[1]`, so the mean has one term. For the batched model later on the page
the output has shape `[5, 1]` and the loss averages five residuals. The reduction is part of the
loss definition, and it fixes the scale of the gradients passed to the optimizer.

# Initialization

Seed 2026 fixes all 33 initial parameter values. Reading them before training separates what came
from initialization from what the optimizer changed:

```lean (name := tfInitDef)
-- Name the four state shapes so that each initialized
-- tensor can be read at its index.
abbrev tfShapes : List Shape := [[8, 2], [8], [1, 8], [1]]

def tfInitial : TensorPack Float tfShapes :=
  (nn.initialState (nn.build 2026 tfModel)).cast (by rfl)

#eval show IO Unit from do
  IO.println s!"input weights = {tfInitial.get 0}"
  IO.println s!"input bias    = {tfInitial.get 1}"
  IO.println s!"output bias   = {tfInitial.get 3}"
```

```leanOutput tfInitDef (whitespace := lax)
input weights = [[-0.337801, 0.526946],
 [-0.767575, 0.519218],
 [0.116565, 0.347734],
 [-0.242321, 0.244720],
 [-0.419680, 0.002862],
 [-0.461676, -0.360324],
 [-0.510277, 0.741238],
 [-0.108099, 0.091942]]
input bias    = [0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
 0.000000, 0.000000, 0.000000]
output bias   = [0.000000]
```

Biases start at zero. Weights are drawn from the Xavier uniform distribution
{Informal.citep glorot2010}[], whose bound for a $`2\to8` layer is $`\sqrt{6/(2+8)}`:

```lean (name := tfXavier)
-- Xavier's bound uses the fan-in 2 and the fan-out 8.
#eval Float.sqrt (6.0 / (2.0 + 8.0))
```

```leanOutput tfXavier
0.774597
```

Every weight above lies in $`[-0.774597, 0.774597]`; the largest magnitude is `0.767575`. The
initial model isn't zero, since the weight matrices are nonzero.

PyTorch's `Linear` initializes differently. It uses Kaiming uniform initialization
{Informal.citep he2015}[] with bound $`1/\sqrt{n_{\text{in}}}` and draws the bias from the same
interval:

```terminal +output
== default Linear(2,8) initialization, seed 2026 ==
weight max |.| = 0.705845
kaiming bound  = 0.707107
bias           = [0.582698, 0.278374, 0.009535, 0.614985, -0.093329,
                  0.385542, 0.295646, 0.047354]
xavier bound   = 0.774597
```

This is why the same architecture and seed start from different losses in the two libraries,
`0.629263` here against `0.510072` in PyTorch. Neither the random generators nor the
initialization schemes match, so equal seeds don't give equal parameters. Where we do claim
agreement with PyTorch (in {ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability]), the claim
concerns imported weights and forward values, not initialization.

# Training Data

The dataset is a deterministic grid over $`[-1,1]^2`, labeled with a piecewise-linear function
that a $`2\to8\to1` ReLU network can represent exactly:

$$`
y(x)
=
0.8\,\mathrm{relu}(x_1+x_2)
-0.4\,\mathrm{relu}(x_2-x_1)
+0.2.
`

The mathematical coordinates $`x_1,x_2` are the zero-based `x[0]` and `x[1]` in Lean:

```lean (name := tfDataDef)
def tfTarget (x : Tensor Float [2]) : Tensor Float [1] :=
  let relu (v : Float) := if v < 0.0 then 0.0 else v
  [0.8 * relu (x[0] + x[1])
     - 0.4 * relu (x[1] - x[0]) + 0.2]

def tfData : Data.Dataset [2] [1] :=
  let axis : Tensor Float [5] :=
    Tensor.linspace (-1.0) 1.0 5
  let inputs := Tensor.cartesianProd [5, 5] (axis, axis, ())
  Data.fromTensors inputs
    (Tensor.mapLeading [5 * 5] tfTarget inputs)
```

`Tensor.linspace` and `Tensor.cartesianProd` build the grid as a `Tensor Float [25, 2]`, and
`Tensor.mapLeading` applies `tfTarget` to each of its 25 rows. Materializing the dataset gives the
sample stream the trainer consumes:

```lean (name := tfDataRun)
#eval show IO Unit from do
  let stream ← tfData.materialize (α := Float)
  IO.println s!"samples = {stream.size}"
  match stream.get? 0 with
  | some sample =>
      IO.println s!"input  = {sample.input}"
      IO.println s!"target = {sample.target}"
  | none => IO.println "empty dataset"
```

```leanOutput tfDataRun
samples = 25
input  = [-1.000000, -1.000000]
target = [0.200000]
```

At the corner $`(-1,-1)` both ReLU terms vanish, so the label is the constant `0.2`. The 25 samples
match the `dataset size = 25` of the command-line run.

The labels are computed once from the grid and don't depend on the parameters. The two ReLU terms
of the target also explain the architecture: hidden units can form each linear combination before
the ReLU, and the output layer can combine them. That the target is representable doesn't tell
Adam which representation to find or how many updates it needs.

The dataset type matches the model's map $`[2]\to[1]`. A batched model needs a batched dataset with
a leading dimension in both item shapes, as in the minibatch section below. Sources, shuffling and
the treatment of a short final batch are covered in {ref "datasets-loaders"}[Data and Loaders].
With the grid fixed, the experiments on this page can vary initialization, optimizer or update
grouping on the same samples.

# Training And Prediction

This is the Lean call behind the command-line run: 200 updates, followed by a prediction at the
held-out point.

```lean (name := tfFullRun)
#eval show IO Unit from do
  let trained ← (tfTrainer 2026).train tfData
    { steps := 200, logEvery := 50 }
  trained.printSummary
  let heldout : Tensor Float [2] := [0.25, -0.75]
  let prediction ← trained.predict heldout
  IO.println s!"trained(heldout) = {prediction}"
```

```leanOutput tfFullRun
dataset size = 25
mean_loss(before training) = 0.629263
step 50: loss=1.020417
step 100: loss=0.102320
step 150: loss=0.016481
step 200: loss=0.002248
mean_loss(after training) = 0.002308
steps=200 arithmetic=native scalar=Float32 loss=0.629263 -> 0.002308
trained(heldout) = [0.189033]
```

The mean losses and the final prediction agree with the command-line transcript. The logging
interval here is 50 updates, every second pass over the grid. `train` returns the final parameters
together with the two mean losses, and `trained.predict` evaluates the model at those parameters.

## Reading The Trained Parameters

`trained.state` returns the trained values in the layout of the model summary. Comparing the output
bias with its initial value shows one component of the update:

```lean (name := tfStateRun)
-- Check the returned shape list before reading the output
-- bias as the fourth state tensor.
#eval show IO Unit from do
  let trained ← (tfTrainer 2026).train tfData
    { steps := 40 }
  IO.println s!"state shapes = {trained.stateShapes}"
  let state ← trained.state
  if sameShapes : trained.stateShapes = tfShapes then
    let known := state.cast sameShapes
    IO.println s!"initial output bias = {tfInitial.get 3}"
    IO.println s!"trained output bias = {known.get 3}"
  else
    IO.println "unexpected state layout"
```

```leanOutput tfStateRun
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.103062
state shapes = [[8, 2], [8], [1, 8], [1]]
initial output bias = [0.000000]
trained output bias = [0.244378]
```

`trained.stateShapes` is a field of a value returned by `IO`, so Lean can't know during
elaboration that it equals `[[8, 2], [8], [1, 8], [1]]`. The equality is checked once at runtime,
and its proof `sameShapes` then transports the state into a type in which `get 3` is well typed. A
checkpoint loader performs the same check, which is why a checkpoint for a wider model is rejected
here.

# The Update Rule

Let $`\theta_t` be the parameter pack at update $`t`, $`(x_t,y_t)` the selected sample and
$`\eta` the learning rate. A plain SGD update is

$$`
g_t=\nabla_\theta L(\theta_t;x_t,y_t),
\qquad
\theta_{t+1}=\theta_t-\eta g_t.
`

Each symbol has more structure than a flat vector:

- $`\theta_t` is a shape-indexed pack of tensors of different shapes sharing the element type `α`;
- $`g_t` has exactly the same pack structure;
- $`L` is a scalar-valued tensor program;
- subtraction and scaling act coordinatewise in the selected arithmetic.

An optimizer is therefore a map on shape-aligned packs, together with state kept for each parameter
tensor. For this model, reverse mode returns gradients with shapes `[[8, 2], [8], [1, 8], [1]]`, in
the order of the parameters, and a bias gradient can't be applied to a weight because the two have
different types. The optimizer traverses corresponding tensors and then corresponding coordinates,
so the same update code serves this MLP and models with other layer counts and tensor ranks.

`Session.step` performs one update. With `(loss := true)` it returns the loss measured *before*
the update, so calling it twice on the same sample shows the effect of exactly one update on that
sample. Without the flag it returns `Unit` and doesn't read the loss back to the host:

```lean (name := tfOneStep)
-- The second pre-update loss measures the effect of the
-- first update.
#eval show IO Unit from do
  let session ← (tfTrainer 2026).open
  let stream ← tfData.materialize (α := Float)
  match stream.get? 0 with
  | some sample =>
      let first ← session.step sample (loss := true)
      let second ← session.step sample (loss := true)
      IO.println s!"loss before update 1 = {first}"
      IO.println s!"loss before update 2 = {second}"
  | none => IO.println "empty dataset"
```

```leanOutput tfOneStep
loss before update 1 = 0.330237
loss before update 2 = 0.167230
```

One Adam update on the corner sample reduces its loss from `0.330237` to `0.167230`. The seed,
sample and arithmetic are those of the longer run, so the first value is also the loss of that
run's first update (which falls before its first log line at 25 updates). Both values concern the
corner sample alone; an update that helps it can increase the loss on other samples, so the
dataset loss has to be measured separately. For the stochastic approximation setting behind such
updates, see {Informal.citet robbins1951}[].

# Optimizer State

The next update depends on more than the current parameters. This table lists the state a training
run carries between updates:

:::table +header
*
  * State
  * Why the next update needs it
*
  * parameters
  * they are the point at which the next loss and gradient are evaluated
*
  * optimizer memory
  * Adam moments, momentum buffers, and step counters change the update
*
  * scheduler state
  * the update index determines the learning rate
*
  * loader or stream position
  * it determines the next samples and final partial-batch behavior
*
  * random-generator state
  * dropout, augmentation, sampling, and some data sources consume it
*
  * model buffers and mode
  * normalization statistics and other persistent state may change in training mode
*
  * backend profile
  * it fixes the providers and backward ownership used by the executable step
:::

A live session owns the model and optimizer state, the training loop owns the sample order, and
external random generators remain the caller's responsibility. A trained result doesn't record
every row of this table; the session API exposes the rows for custom loops and for checkpoints that
must record more than parameters. Model state suffices for inference, but resuming Adam at the
same update also needs its moments and counter.

Model buffers matter in practice. Dropout consumes randomness and computes a different function in
training and evaluation mode {Informal.citep dropout2014}[], and batch normalization keeps running
statistics that the forward pass updates without the optimizer {Informal.citep batchnorm2015}[].
The summary above has `state=33` equal to `params=33` only because this model has neither.

# Adam

Adam {Informal.citep adam2015}[] maintains an exponentially weighted mean $`m_t` of the gradients
and a mean $`v_t` of their coordinatewise squares. Here $`t=1` denotes the first update:
$`\theta_0` is the initial parameter pack, $`m_0=v_0=0`, and $`g_t` is the gradient evaluated
at $`\theta_{t-1}`. The decay factors $`\beta_1,\beta_2\in[0,1)` determine how much of each
previous estimate is retained:

$$`
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
`

$$`
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
`

At the first update, the zero initial moments give $`m_1=(1-\beta_1)g_1` and
$`v_1=(1-\beta_2)g_1^2`. Dividing by $`1-\beta_1` for the first moment and by $`1-\beta_2` for the
second recovers $`g_1` and $`g_1^2`. After $`t` updates, the weights assigned to the observed
gradients sum to $`(1-\beta_1)\sum_{k=0}^{t-1}\beta_1^k=1-\beta_1^t`, and the corresponding weights
on their squares sum to $`1-\beta_2^t`. Bias correction normalizes each estimate by this total
weight:

$$`
\widehat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},
`

and the parameter update is

$$`
\theta_t
=
\theta_{t-1}-\eta
\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
`

The counter $`t` records completed updates, so the first iteration of a zero-based loop has
$`t=1`. Squares, square roots and division act coordinatewise. The first moment is a smoothed
gradient, and the square root of the second moment rescales each coordinate. Since $`\epsilon>0`, a
zero second-moment estimate can't produce a zero denominator. Both moment packs have the same
dependent tensor shapes as $`\theta`.

PyTorch exposes the corresponding state for each parameter:

```
per-parameter state keys: ['exp_avg', 'exp_avg_sq', 'step']
step = 1.0 exp_avg shape [8, 2]
```

`exp_avg` is $`m_t`, `exp_avg_sq` is $`v_t` and `step` is $`t`. That the shape of `exp_avg` matches
its weight is, in PyTorch, a runtime fact; in TorchLean it is part of the type of the moment pack.
Momentum {Informal.citep polyak1964}[] keeps one buffer of the same layout instead of two, and
decoupled weight decay {Informal.citep adamw2019}[] changes the update without changing the state
layout.

`optim.Config` offers `optim.sgd` (plain, or with heavy-ball momentum through `momentum`),
`optim.adagrad`, `optim.rmsprop`, `optim.adam`, `optim.adamW`, `optim.adadelta`, `optim.muon` and
`optim.soap`. Muon orthogonalizes the momentum update of each matrix parameter with Newton–Schulz
iterations, and SOAP runs Adam in the eigenbasis of Shampoo's preconditioner for each matrix
parameter. Each optimizer has its own state layout and update law. L-BFGS, which evaluates the
loss several times per step, runs on an objective module through `nn.ObjectiveModule.lbfgs`, with
the defaults and the strong Wolfe line search of `torch.optim.LBFGS`.

# Gradient Accumulation And Minibatches

For the unbatched model $`[2]\to[1]`, the configuration

```
-- 200 optimizer updates, each averaging four sample
-- gradients.
steps := 200
samplesPerStep := 4
```

means 200 optimizer updates, each of which differentiates four samples at the same parameter point
and averages their gradient packs. The logged loss is the mean pre-update loss of those same four
forward tapes, so logging costs no extra forward pass. Mutable model buffers advance once per item
before the tapes are built, while the trainable parameters stay fixed until the mean gradient is
ready. For dropout, batch normalization and any operation whose tape keeps data for the backward
pass, the displayed loss, the saved state and the gradient therefore come from the same step.

Fifty updates with one sample each and fifty updates with four samples each are different amounts
of work, and they end in different places:

```lean (name := tfAccum)
-- Same number of updates, different number of sample
-- gradients per update.
#eval show IO Unit from do
  IO.println "-- samplesPerStep = 1"
  let _ ← (tfTrainer 2026).train tfData
    { steps := 50, samplesPerStep := 1 }
  IO.println "-- samplesPerStep = 4"
  let _ ← (tfTrainer 2026).train tfData
    { steps := 50, samplesPerStep := 4 }
```

```leanOutput tfAccum
-- samplesPerStep = 1
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.145653
-- samplesPerStep = 4
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.014066
```

The second run processes four times as many samples, so the comparison says nothing about whether
averaging is better per unit of work. It does confirm the semantics of the option: `steps` counts
updates, and both runs start from the same point because `samplesPerStep` doesn't affect
initialization.

Averaging four gradients at one parameter point also differs from four consecutive updates. In the
consecutive case the second gradient is evaluated at parameters already changed by the first
update, whereas accumulated gradients are all evaluated at the original parameters, and Adam then
updates its moments once from their mean. The option therefore changes both how much data enters
each update and how often the optimizer state advances.

A vectorized minibatch puts the batch axis into the model type, and `nn.linear` takes it as
`batchShape`:

```lean (name := tfBatchedDef)
-- Five samples per tensor item, with the batch axis carried
-- through both linear layers.
def tfBatchedModel :
    nn.Builder (nn.Sequential [5, 2] [5, 1]) :=
  nn.Sequential![
    nn.linear 2 8 (batchShape := [5]),
    nn.op .relu,
    nn.linear 8 1 (batchShape := [5])
  ]

def tfBatchedData : Data.Dataset [5, 2] [5, 1] :=
  Data.batch 5 tfData (shuffle := true) (seed := 2026)
```

Training uses the same call:

```lean (name := tfBatchedRun)
#eval show IO Unit from do
  let trainer := Trainer.create tfBatchedModel
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 2026 }
  trainer.printSummary "batched model"
  let trained ← trainer.train tfBatchedData { steps := 40 }
  trained.printSummary
```

```leanOutput tfBatchedRun (whitespace := lax)
batched model:
Sequential: [5, 2] -> [5, 1], layers=3, params=33, state=33
  [0] Linear(2, 8): [5, 2] -> [5, 8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [5, 8] -> [5, 8] params=0, state=0 []
  [2] Linear(8, 1): [5, 8] -> [5, 1] params=9, state=9 [[1, 8], [1]]
dataset size = 5
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.017705
steps=40 arithmetic=native scalar=Float32 loss=0.629263 -> 0.017705
```

The parameter count stays at 33 because the five samples of an item share the layer weights. The
dataset now has five items of five samples each, with no incomplete group. The initial mean loss is
again `0.629263`: the same initial parameters are applied to the same 25 samples, grouped
differently, which checks the grouping independently of the later optimizer trajectory.

With the default `TrainOptions.samplesPerStep := 1`, an update consumes one item and so runs one
vectorized forward and backward pass over five samples. Setting `samplesPerStep` above one
accumulates gradients across several such minibatches. Vectorization can change the reduction order
and the performance, and it changes the model's type, so it isn't an optimization flag that can be
applied to the unbatched model.

The maintained CSV example is batched in the same way:

```terminal
# Tensor batches of five on the example's own
# regression data.
python3 TorchLeanExamples/Data/generate_small_data.py
scripts/lake.sh exe torchlean data_csv \
  --device cpu --batch 5 --steps 5 --seed 2026
```

```terminal +output
== CSV loader training tutorial ==
model:
Sequential: [5, 2] -> [5, 1], layers=3, params=33, state=33
  [0] Linear(2, 8): [5, 2] -> [5, 8] params=24, state=24 [[8, 2], [8]]
  [1] relu: [5, 8] -> [5, 8] params=0, state=0 []
  [2] Linear(8, 1): [5, 8] -> [5, 1] params=9, state=9 [[1, 8], [1]]
data_dir = TorchLeanExamples/Data
csv_path  = TorchLeanExamples/Data/small_regression.csv
seed      = 2026
train     = Adam(lr=0.05), steps=5, batch_size=5, shuffle=true, drop_last=true
dataset size = 5
mean_loss(before training) = 0.207376
mean_loss(after training) = 0.074301
steps=5 arithmetic=native scalar=Float32 loss=0.207376 -> 0.074301
predict(batch=heldout) = [[0.293354], [0.293354], [0.293354], [0.293354], [0.293354]]
```

The held-out batch repeats one row five times, so the batched model returns the same prediction
five times. This experiment uses its own data and learning rate, so its numbers aren't comparable
with the grid runs despite the matching architecture.

# Learning-Rate Schedules

`Trainer.Schedule` provides constant rates, step, multi-step and exponential decay, linear
warm-up, cosine decay, cyclic triangles, one-cycle schedules, and warm-up followed by cosine decay.
A schedule is indexed by the number of completed optimizer updates. The step schedule below
halves a rate of `0.1` after every three updates:

```lean (name := tfDecay)
-- Index 0 is the rate of the first update, before any
-- update has completed.
def tfDecay := Trainer.Schedule.step 0.1 3 0.5

#eval (List.range 10).map
  tfDecay.rate
```

```leanOutput tfDecay (whitespace := lax)
[0.100000, 0.100000, 0.100000, 0.050000, 0.050000, 0.050000,
 0.025000, 0.025000, 0.025000, 0.012500]
```

PyTorch's `StepLR(optimizer, step_size=3, gamma=0.5)` with initial optimizer rate `0.1` produces the
same ten numbers on the same machine:

```
[0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025, 0.025, 0.0125]
```

The agreement checks the indexing convention as well as the decay factor: the counter starts at
zero, so the first decay occurs at index three. A step schedule requires a positive `stepSize`, and
validation rejects zero before the schedule reaches the optimizer.

`Trainer.Schedule.multiStep 0.1 [5, 12, 30] 0.1` is PyTorch's `MultiStepLR(optimizer,
milestones=[5, 12, 30], gamma=0.1)`: the rate is multiplied by `0.1` once for every milestone at or
below the update index. Its rates over forty updates, and those of `warmupCosine` over two
thousand, are checked against PyTorch's schedulers by the test suite
(`TorchLeanTest/Interop/Recipe.lean`).

Because the index counts optimizer updates, `samplesPerStep` doesn't change its meaning. The rate
at index three is used after three updates whether each update consumed one sample, four
accumulated samples or one tensor minibatch, and the index counts neither epochs nor rows read.
When a schedule moves between these configurations, the number of examples per update has to be
tracked separately, since the same sequence of rates can then act at very different points of a
pass through the dataset.

The same schedule attaches to a managed run through the `scheduler` field of
`Trainer.TrainOptions` and to a session through the `scheduler` argument of `trainer.open`:

```
-- A managed run and a caller-driven session with the
-- same schedule.
def scheduledOptions : Trainer.TrainOptions :=
  { steps := 10
    scheduler := some tfDecay }

def scheduledSession := trainer.open (scheduler := some tfDecay)
```

An attached schedule replaces the optimizer's configured learning rate for the whole run. With the
model, data and seed fixed:

```lean (name := tfScheduled)
-- The scheduled run uses the tfDecay sequence in place of
-- Adam's constant rate.
#eval show IO Unit from do
  IO.println "-- constant 0.03 from optim.adam"
  let _ ← (tfTrainer 2026).train tfData { steps := 100 }
  IO.println "-- tfDecay, starting from 0.1"
  let _ ← (tfTrainer 2026).train tfData
    { steps := 100, scheduler := some tfDecay }
```

```leanOutput tfScheduled
-- constant 0.03 from optim.adam
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.043302
-- tfDecay, starting from 0.1
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.364432
```

The scheduled run ends with a much higher loss. `tfDecay` starts at `0.1`, more than three times
the constant rate, and by index 100 it has decayed far below `0.03`, so the comparison changes the
entire sequence of rates. The schedule illustrates the indexing convention; these particular
settings don't help this problem.

Large-batch training can benefit from a gradual warm-up {Informal.citep goyal2017}[]. The next
schedule combines linear warm-up with cosine annealing {Informal.citep sgdr2017}[]. With a peak of
`0.001`, a floor of `0.0001`, four warm-up updates and twelve updates in total, the whole curve fits
on one line:

```lean (name := tfWarmup)
-- Thirteen indices, so that the endpoint at index twelve is
-- included.
def tfWarmup :=
  Trainer.Schedule.warmupCosine 0.001 0.0001 4 12

#eval (List.range 13).map
  tfWarmup.rate
```

```leanOutput tfWarmup (whitespace := lax)
[0.000250, 0.000500, 0.000750, 0.001000, 0.001000, 0.000966,
 0.000868, 0.000722, 0.000550, 0.000378, 0.000232, 0.000134,
 0.000100]
```

Index 0 is `peak / warmupSteps`, index 3 reaches the peak, and index 12 is exactly the floor. The
peak appears twice, at indices three and four, because the schedule has two pieces: the last
warm-up update reaches the peak, and the cosine segment starts from it. The same function with
pretraining-sized counts:

```lean (name := tfPretraining)
-- A few indices from warm-up and decay. Six-decimal
-- printing hides the smallest rates.
def tfPretraining :=
  Trainer.Schedule.warmupCosine
    0.0006 0.00006 2000 162761

#eval [0, 1, 1000, 2000, 100000, 162761].map
  tfPretraining.rate
```

```leanOutput tfPretraining (whitespace := lax)
[0.000000, 0.000001, 0.000300, 0.000600, 0.000239, 0.000060]
```

At six decimals the first entry prints as zero, but it is $`3\times10^{-7}`, and the second is
$`6\times10^{-7}`. Halfway through warm-up the rate is half the peak, at update 2000 it is the
peak `0.0006`, and at the final update it is the floor `0.00006`. At and after `totalSteps`,
`Schedule.rate` returns the floor exactly. A warm-up longer than the run is clamped to
`totalSteps`. The scheduler changes optimizer state only, and doesn't depend on the model, the
loss, the dataset or the device.

# Devices And Backend Profiles

`Trainer.Config` extends `Trainer.RunConfig`, so the device is set in the same record as the
objective and the seed. Its `backend` field, inherited from `Session.Config`, selects the
maintained backend profile of a device, and the run's device is that profile's device:

```lean (name := tfDevices)
-- Selecting a device selects its maintained profile.
-- Nothing runs until a session opens.
#eval show IO Unit from do
  let run : Trainer.RunConfig :=
    { optimizer := optim.adam { lr := 0.03 } }
  for device in [Backend.Device.cpu, .cuda] do
    let onDevice : Trainer.RunConfig :=
      { run with backend := .maintained device }
    let profile := onDevice.effectiveBackendProfile
    IO.println s!"{onDevice.device.cliName}: {profile.name}"
```

```leanOutput tfDevices (whitespace := lax)
cpu: checked_cpu
cuda: libtorch_cuda
```

The guide is built in the CPU profile, and it can still select `cuda` here, because selection
doesn't execute anything. Opening a session checks whether the binary can execute the profile, and
CUDA execution requires a binary linked with the native runtime:

```terminal
# A native-runtime build; the report lists the selected
# operation providers.
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp \
  --device cuda --steps 20 --seed 2026 --show-backend
```

`--show-backend` prints each capsule the first time the session selects it.
{ref "run-configuration"}[Run Configuration] reads that report for this model, and
{ref "backend-selection"}[Backend Selection] explains its profile, provider, VJP and evidence
fields.

# Checkpoints

A checkpoint stores every scalar as its exact bits in one binary format, for `Float32`, `Float`,
configured binary formats and complex values, on CPU and CUDA. No value passes through decimal
text. The expected state shapes come from the model, and every tensor must have the right shape and
scalar count before the checkpoint is accepted:

```
-- The model's state shapes are the expected manifest of
-- the loaded state.
def loadForThisModel (path : System.FilePath) :=
  let shapes :=
    nn.Sequential.stateShapes (nn.build 2026 tfModel)
  Checkpoint.State.load (α := Float) shapes path
```

The result is an `IO` action returning tensors whose dependent shape list is exactly
`nn.Sequential.stateShapes (nn.build 2026 tfModel)`. An instantiated runtime module saves its
current state with `Checkpoint.State.save (← module.state) path` and installs a loaded one with
`module.setState`.

Loading requires an exact tensor manifest, so missing tensors, extra tensors, shape mismatches and
malformed scalar payloads are rejected before any state is installed. In particular, when two
models share a prefix of their state shapes, a checkpoint of the larger model isn't accepted for the
smaller one.

A round trip through a temporary directory, which is deleted when the block finishes:

```lean (name := tfCheckpoint)
-- Restore into a trainer with another seed, so that an
-- unchanged fresh initialization would show in the
-- prediction.
#eval show IO Unit from do
  let trained ← (tfTrainer 2026).train tfData
    { steps := 40 }
  IO.FS.withTempDir fun dir => do
    let path := dir / "mlp.state"
    trained.save path
    let restored ← (tfTrainer 999).load path tfData
    restored.printSummary
    let heldout : Tensor Float [2] := [0.25, -0.75]
    let before ← trained.predict heldout
    let after ← restored.predict heldout
    IO.println s!"trained  = {before}"
    IO.println s!"restored = {after}"
```

```leanOutput tfCheckpoint
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.103062
steps=0 arithmetic=native scalar=Float32 loss=0.103062 -> 0.103062
trained  = [0.275755]
restored = [0.275755]
```

The restoring trainer uses seed `999`, so the matching predictions show that loading replaced its
initial state. `steps=0` records that the restored result performed no updates. Both losses in the
restored summary are `0.103062`, the trained run's final loss, because `Trainer.load` evaluates the
supplied dataset once at the loaded parameters.

The restored model reproduces the prediction, but continuing with update 41 of the original Adam
run would also require its optimizer state, which a model checkpoint doesn't contain.

Supervised training wires the `loadCheckpoint?` and `saveCheckpoint?` fields of
`Trainer.TrainOptions` into the checkpoint format of the runtime arithmetic:

```
-- Save the model state after the requested updates.
def saveClassifier : Trainer.TrainOptions :=
  { steps := 200
    logEvery := 25
    saveCheckpoint? := some "artifacts/classifier.state" }
```

Three more fields let another framework repeat a run update for update. `saveInitial?` writes the
same kind of checkpoint before the first update, `batchOrder?` names a file of `uint32` sample
indices whose `i`-th group of `samplesPerStep` is the minibatch of update `i`
(`Data.readBatchOrder`), and `stepLog?` names a directory where a `Trainer.StepLog` records the
loss of every update with its binary64 bits, and the median update time. The training commands
take them as
`--save-init`, `--batch-order` and `--metrics-out` (`CLI.Training.ReplayOptions`).

The same file can be written after training with `trained.save` and read back with
`Trainer.load`. Loading through `loadCheckpoint?` continues training from the stored parameters.
Loading through `Trainer.load` produces a result with `steps` zero and both losses equal to the
mean loss of the restored parameters on the supplied data, as above.

This is a *model-state* checkpoint, not a complete training snapshot. A session writes the complete
one with `saveRun` and continues from it with `loadRun`: the parameters, the state of every
optimizer (on the host or on the GPU), the random counter and the step count. `loadRun` refuses a
run saved with other settings, in another scalar, or with a model of another identity
(`nn.Sequential.identity`: the operations its forward issues in training and in evaluation mode,
and its constants as the run's scalar holds them), such as a model with the same parameters and a
different activation. The eager CUDA runtime can also save the optimizer state held on a GPU with
`Checkpoint.Optimizer.save` and restore it with `Checkpoint.Optimizer.load`. Both write blocks of
numbers and byte strings whose decoding inverts their encoding by theorem
(`Checkpoint.Blocks.decode_encode`). Loading rejects a different parameter schema or Adam
configuration instead of attaching moments to the wrong model, and a save is written to a fresh
sibling file before it replaces the destination.

Even the optimizer file isn't a complete training snapshot. Replaying the next batch also needs the
loader or stream position and any external generator state; the eager dropout counter is always in
the file. Interpreting the result also needs the model, the preprocessing, the arithmetic, the
backend profile and the device. A model-state checkpoint is the right artifact for inference or a
fresh optimizer run. Together with the native optimizer state it resumes more of an Adam
trajectory, but only the state those two files contain.

# Custom Training Loops

`trainer.train` owns the optimizer loop. For custom control at the same level of the API, open the
trainer as a session and write the loop in the calling program:

```lean (name := tfSession)
-- Six explicit updates, then the full dataset at the
-- resulting parameters.
#eval show IO Unit from do
  let session ← (tfTrainer 2026).open
  let stream ← tfData.materialize (α := Float)
  for step in [0:6] do
    match stream.get? step with
    | some sample =>
        let loss ← session.step sample (loss := true)
        IO.println s!"step {step}: loss = {loss}"
    | none => pure ()
  let after ← session.eval tfData
  IO.println s!"mean loss after 6 updates = {after}"
```

```leanOutput tfSession
step 0: loss = 0.330237
step 1: loss = 0.117362
step 2: loss = 0.014422
step 3: loss = 0.004912
step 4: loss = 0.014774
step 5: loss = 0.001398
mean loss after 6 updates = 0.476638
```

The six update lines report pre-update losses on neighboring grid points. The final `eval` measures
all 25 samples at the parameters reached after those updates, `0.476638` against an initial mean of
`0.629263`. The low losses on the visited samples coexist with a much larger dataset mean, and a
custom loop can measure both by choosing when to call `eval`.

`Trainer.Session` provides:

```
-- State and measurements can be queried between updates
-- before finish freezes a result.
Session.step
Session.steps
Session.predict
Session.loss
Session.eval
Session.bind
Session.state
Session.save
Session.load
Session.finish
```

A session is the right interface for a custom accumulation policy, several losses, generated
batches, reinforcement-learning interaction or detailed instrumentation. Generated batches are the
nonempty sample arrays passed to `step` with `(batch := true)`. Simulator outputs can supply samples
when their shapes and the configured objective fit this interface, but a PINN residual may need
derivatives with respect to coordinates and hence a custom objective. `(loss := true)` returns the
mean pre-update loss as a host `Float`. Evaluation over a `Data.SampleStream` uses
`session.loss stream (batch := true)` and returns zero for an empty stream.

`trainer.train` itself opens a session, loops over `step` and calls `finish`. Writing the loop by
hand gives access to the live parameters between updates, with the same model and autograd
semantics, and `finish` packages them as the usual `Trainer.TrainedModel`.

Loading into an existing session differs from constructing a restored result. `Session.load`
replaces the model parameters and buffers but keeps the session's optimizer history and
completed-step counter, so old Adam moments affect the next update of the loaded parameters. For a
fresh optimizer run from saved weights, open a fresh session.

# Training In Other Scalar Types

The managed trainer runs in binary32 by default, and its `precision` field selects binary64,
binary16 or bfloat16 instead ({ref "run-configuration"}[Run Configuration]). For any other FloatLib
binary format, a typed CPU session `trainer.open (.cpu α)` keeps the parameters, predictions,
losses, gradients and optimizer state in `α`.

As an example, take $`a = 1 + 2^{-100}` and the model $`x \mapsto ax+a`. Binary64 rounds $`a` to
one before training starts, while binary128 retains it. For input two and target zero, the mean
squared error is $`(2w+b)^2`. At $`w=b=a` its gradients with respect to $`w` and $`b` are $`12a`
and $`6a`, so an SGD step of size $`1/16` gives $`w=a/4` and $`b=5a/8`, and the prediction at two
is $`9a/8`. These parameters, gradients and the final prediction are representable in binary128:

```lean (name := tfWideSession)
abbrev TrainingScalar :=
  FloatLib.Floats.ExecFloat.Binary
    (exponentBits := 15) (fractionBits := 112)

def tfWideStep : IO (Option Rat) := do
  let model := nn.build 0 (nn.linear 1 1)
  let trainer := Trainer.create model
    { objective := .mse
      optimizer := optim.sgd { lr := 0.0625 } }
  let a : TrainingScalar :=
    Rat.cast (1 + 1 / (2 ^ 100 : Nat) : Rat)
  let state : TensorPack TrainingScalar
      (nn.Sequential.stateShapes model) := .fill a
  let session ← trainer.open (.cpu TrainingScalar)
    (initialState? := some state)
  let input : Tensor TrainingScalar [1] := [2]
  let sample : Sample.Supervised TrainingScalar [1] [1] :=
    { input, target := Tensor.zeros [1] }
  session.step sample
  let prediction : Tensor TrainingScalar [1] ←
    session.predict input
  return FloatLib.Floats.ExecFloat.Binary.toRat?
    (prediction.getScalar ⟨0, by decide⟩)

#eval do
  let prediction ← tfWideStep
  pure (prediction == some
    ((9 / 8 : Rat) * (1 + 1 / (2 ^ 100 : Nat))))
```

```leanOutput tfWideSession
true
```

The comparison is exact over `Rat`, so it observes the increment $`2^{-100}` that a printed `Float`
would lose. `session.finish` keeps the typed losses and freezes the current parameters, so later
updates to the session leave the result unchanged. `session.save`, `session.load` and the finished
result's `save` use the exact checkpoint encoding of the selected scalar.

Typed sessions run on the CPU. Their optimizer and scheduler coefficients are configured as `Float`
and converted into the selected scalar; the rate $`1/16` above is exact in both. For a coefficient
that itself needs extra precision, use `nn.sgdStep` with typed parameters and gradients (as on the
{ref "tensors-shapes"}[Tensors] page). Without an explicit initial state, seeded initialization
starts from the model's stored `Float` values, even in a typed session. A typed session doesn't
supply a verifier or a CUDA provider.

# Mixed Element Types

A tensor has one element type, but a training problem can use several. Language models are the
standard case: parameters, logits and the scalar loss use a floating-point type `α`, while input
and target tokens are bounded indices such as `Fin vocab`. The objective API keeps the two types
apart:

```lean (name := tfPackStep)
-- The step takes β-valued data, while the objective and the
-- parameters use α.
#check @nn.ObjectiveModule.packStep
```

```leanOutput tfPackStep (whitespace := lax)
@nn.ObjectiveModule.packStep : {α β : Type} →
  [inst : Storage α] →
    [inst_1 : Storage β] →
      [Context α] →
        [FromFloat α] →
          {stateShapes inputShapes dataInputShapes : List Shape} →
            nn.ObjectiveModule α β stateShapes inputShapes dataInputShapes →
              optim.Config →
                IO (TensorPack α inputShapes → TensorPack β dataInputShapes → IO Unit)
```

The outer `IO` action creates a reusable step function that takes a pack of `α` inputs and a pack
of `β` data tensors. A language model has no `α` inputs and two `β` tensors, the input and target
tokens, and the step updates the module state and returns `Unit`. A character-level GPT uses this
interface in {src "TorchLeanExamples/Models/Sequence/CharGPT.lean"}[`CharGPT.lean`]:

```
-- Token tensors stay discrete; logits and losses are
-- floating point.
let trainStep ← module.packStep <|
  optim.adamW { lr := train.training.lr }
let evaluateLoss ← module.dataLossEvaluator evalDef
let predict ← module.indexedPredictor model
trainStep Pack.nil (Pack.pair inputTokens targetTokens)
```

`inputTokens` and `targetTokens` keep their discrete element type, while the loss and the logits use
`α`. `dataLossEvaluator` creates a reusable evaluator for repeated loss measurements on the trained
state. These functions hide the heterogeneous runtime context and the session lifecycle.
`TensorPack` is the typed representation of a list of differently shaped tensors: the step takes
its inputs and data as packs, built with `Pack.nil`, `Pack.singleton` and `Pack.pair`, while the
loss evaluator and the predictor take plain tensors.

The distinction between `α` and `β` is computational as well as notational. A token selects a row
of an embedding table; that row holds floating-point parameters that receive gradients, while the
integer index is not a parameter. The step's only observable effect is the updated module state,
hence its `Unit` result. Use the loss evaluator for a scalar measurement and the predictor for the
full output tensor.

# Option Validation

An update that consumes zero samples is meaningless, so `TrainOptions.validate` rejects it before
any tape is built:

```lean +error (name := tfBadOptions)
#eval show IO Unit from do
  let trained ← (tfTrainer 2026).train tfData
    { steps := 5, samplesPerStep := 0 }
  trained.printSummary
```

```leanOutput tfBadOptions
training: samplesPerStep must be positive
```

The quickstart command also requires a positive step count:

```terminal +output
$ scripts/lake.sh exe torchlean quickstart_mlp --device cpu --steps 0 --seed 2026
error: quickstart_mlp: --steps must be > 0
```

{src "TorchLean/NN/CLI/Command.lean"}[`TorchLean.CLI.orThrow`] turns a parse failure into an `IO`
exception and prefixes the command name unless the message already contains it. Initialization
alone is inspected with a session evaluation, as in the next section.

# Experiments

The experiments below keep the held-out point and the dataset fixed and change one aspect of the
run at a time, to separate the effects of initialization, the optimizer and the choice of samples.

## Initialization Only

The quickstart already evaluates the untrained model at the held-out point, so no zero-step run is
needed for it:

```terminal +output
untrained(heldout) = [-0.047640]
trained(heldout) = [0.189033]
```

The initial loss on the whole dataset is the `mean_loss(before training)` line of any run, measured
before the first update. Without any training, open a session and evaluate the dataset before the
first step:

```lean (name := tfInitializationOnly)
#eval show IO Unit from do
  let session ← (tfTrainer 2026).open
  IO.println s!"initial loss = {← session.eval tfData}"
```
```leanOutput tfInitializationOnly
initial loss = 0.629263
```

## Seed Sensitivity

Changing the seed changes the initial weights, while the biases stay at zero. The dataset is a
deterministic grid consumed in order, so this experiment isolates initialization:

```lean (name := tfSeeds)
-- The sample order is fixed; only the initial weights
-- change with the seed.
#eval show IO Unit from do
  for seed in [2026, 2027, 2028] do
    IO.println s!"-- seed {seed}"
    let _ ← (tfTrainer seed).train tfData
      { steps := 100 }
```

```leanOutput tfSeeds
-- seed 2026
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.043302
-- seed 2027
dataset size = 25
mean_loss(before training) = 0.328121
mean_loss(after training) = 0.035807
-- seed 2028
dataset size = 25
mean_loss(before training) = 0.448431
mean_loss(after training) = 0.043052
```

After the same 100 updates the best and worst final losses differ by a factor of about 1.2, while
the initial losses range from `0.328121` to `0.629263`. Explaining the spread, for instance through
the ReLU activation patterns of each run, would require inspecting the runs themselves. The same
caution applies to the optimizer comparison below: several seeds give a fuller picture than one
final loss.

## Optimizer Sensitivity

With the model, seed, dataset and step count fixed, only the optimizer changes:

```lean (name := tfOptimizers)
-- SGD and Adam from the same initial parameters, with the
-- same number of updates.
def tfSgdTrainer : Trainer [2] [1] :=
  Trainer.create tfModel
    { objective := .mse
      optimizer := optim.sgd { lr := 0.03 }
      seed := 2026 }

#eval show IO Unit from do
  IO.println "-- adam, lr 0.03"
  let _ ← (tfTrainer 2026).train tfData { steps := 100 }
  IO.println "-- sgd, lr 0.03"
  let _ ← tfSgdTrainer.train tfData { steps := 100 }
```

```leanOutput tfOptimizers
-- adam, lr 0.03
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.043302
-- sgd, lr 0.03
dataset size = 25
mean_loss(before training) = 0.629263
mean_loss(after training) = 0.056843
```

Both runs start from the same parameters and visit the same samples in the same order. After 100
updates Adam ends lower, at `0.043302` against `0.056843`. PyTorch, running the same recipe from its
own initialization, gives the same ordering with different magnitudes: `0.510072 -> 0.013152` for
Adam against `0.510072 -> 0.049435` for SGD. The comparison fixes the number of updates; it
doesn't compare wall-clock time or tune the two optimizers separately.

These runs describe one model on one grid for a fixed number of updates, and the point
$`(0.25,-0.75)` is a single check between grid lines. Statements about convergence from every
initialization, or about behavior throughout an input region, need the hypotheses developed in
{ref "optimization-theory"}[Optimization Theory] and {ref "certificates"}[Verification
Certificates].

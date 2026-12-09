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
import TorchLean.Verify.CROWN.BoundOps
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)


/-! Guide page: short examples whose results can be checked by hand or against Python or PyTorch. -/

#doc (Manual) "Worked Calculations" =>
%%%
tag := "examples"
file := "Worked-Calculations"
%%%

This page collects short examples whose results can be checked by hand, or against the same
computation in Python or PyTorch. Each section says what its example computes, gives the Lean block
or command that runs it and points to the chapter that develops the topic. The Lean blocks are
elaborated when the guide is built, so their outputs are the ones Lean produces. The terminal
transcripts are recorded runs of the `torchlean` and `verify` executables
({ref "cli"}[Command-Line Reference]).

:::table +header
*
  * Section
  * Example
  * Developed in
*
  * Scalar Types and Shapes
  * rank-zero tensors, exact rationals against binary64, the size check of `reshape`
  * {ref "tensors-shapes"}[Tensors], {ref "floats"}[Floating-Point Semantics]
*
  * Differentiation
  * gradients of a mean of squares and of a linear layer's loss, Jacobians, Hessians, JVPs, HVPs
    and stop-gradient
  * {ref "autograd-walkthrough"}[Differentiation], {ref "autograd-proofs"}[Autograd Proofs]
*
  * Training a Small MLP
  * the MLP quickstart in native and FloatLib binary32, one step of a CNN
  * {ref "training-from-scratch"}[Training]
*
  * Interval Bound Propagation
  * IBP through a two-layer ReLU network, by hand and with `verify`
  * {ref "verification"}[Neural Network Verification]
*
  * Binary32 Semantics and Numerical Certificates
  * native and FloatLib gradients of the same network, certificate replay
  * {ref "certificates"}[Verification Certificates]
*
  * Importing PyTorch Graphs
  * what a successful import establishes
  * {ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability]
*
  * Building and Testing the Examples
  * the build and test commands
  * {ref "cli"}[Command-Line Reference]
:::

# Scalar Types and Shapes

A `Tensor α s` has its element type `α` and its shape `s : Shape` in its type. The shape determines
which operations compose, and the element type determines the arithmetic that evaluates them. The
block below writes the same four values at three scalar types, together with a rank-zero tensor:

```lean (name := exBasics)
-- The same values at three scalar types, and one tensor of
-- rank zero.
#eval show IO Unit from do
  let threshold : Tensor Float [] := 0.5
  let floats : Tensor Float [4] := [0.1, 0.2, 0.3, 0.4]
  let rationals : Tensor ℚ [4] := [0.1, 0.2, 0.3, 0.4]
  let integers : Tensor Int [4] := [1, 2, 3, 4]
  IO.println s!"rank zero = {threshold}"
  IO.println s!"Float     = {floats}"
  IO.println s!"Rat       = {rationals}"
  IO.println s!"Int       = {integers}"
```
```leanOutput exBasics
rank zero = 0.500000
Float     = [0.100000, 0.200000, 0.300000, 0.400000]
Rat       = [(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10, (2 : Rat)/5]
Int       = [1, 2, 3, 4]
```

A rank-zero tensor has shape `[]`. There is no separate scalar tensor type, so a loss value and a
batch of images are both values of `Tensor α s`. `Shape.size` is the product of the axis lengths,
so the empty shape has size one and holds exactly one value, while a shape such as `[0]` has an axis
with no entries. The two cases behave differently under reductions and for empty batches.

Writing `0.1` at `ℚ` gives the exact number $`\tfrac1{10}`, and the display says so. At `Float` it
gives the nearest binary64 value, which is not $`\tfrac1{10}` {Informal.citep goldberg1991}[]. The
display rounds to six decimals, so the Float row still prints `0.100000`.

## Floating-Point and Rational Arithmetic

Equality tests compare the values themselves rather than their six-decimal displays:

```lean (name := exExact)
-- Compare values, not their rounded displays.
#eval show IO Unit from do
  let floats : Tensor Float [4] := [0.1, 0.2, 0.3, 0.4]
  let rationals : Tensor ℚ [4] := [0.1, 0.2, 0.3, 0.4]
  let floatSum := Tensor.sum floats
  IO.println s!"Float sum   = {floatSum}"
  IO.println s!"Rat sum     = {Tensor.sum rationals}"
  IO.println s!"Float sum 1 = {floatSum == 1.0}"
  IO.println s!"0.1+0.2=0.3 = {(0.1 : Float) + 0.2 == 0.3}"
  IO.println s!"exact       = {(0.1 : Rat) + 0.2 == 0.3}"
```
```leanOutput exExact
Float sum   = 1.000000
Rat sum     = 1
Float sum 1 = true
0.1+0.2=0.3 = false
exact       = true
```

In binary64, `0.1 + 0.2` isn't `0.3`, but the sum of all four tenths is exactly `1.0`: along this
order of additions the rounding errors cancel. `Tensor.sum` adds the entries to zero in row-major
order by default (`Tensor.sum_eq_foldl`) and takes another `ReduceOrder` as an optional argument.
Python evaluates the same left-to-right expression in binary64 and agrees:

```
# The same order of additions as the four-element reduction.
print(0.1 + 0.2 == 0.3, 0.1 + 0.2 + 0.3 + 0.4 == 1.0)
```

```
False True
```

TorchLean keeps `Float`, `Float32`, FloatLib binary32, `ℚ` and $`\mathbb R` as separate element
types, so every definition and theorem names the arithmetic it is about
({ref "floats"}[Floating-Point Semantics]; {Informal.citet boldo2015}[] make the same separation in
Coq). A rational computation is a useful reference because no rounding enters it. It doesn't
replace checking the arithmetic a run actually uses: if the weights are stored in binary32, a
theorem about the rational expression still has to be connected to conversion and rounding. These
decimals are convenient because their exact values stay easy to see while we compare the two kinds
of arithmetic.

## Reshaping and the Size Check

A tensor literal fixes the shape, and `reshape` reinterprets the stored entries in their row-major
order:

```lean (name := exCube)
-- Four stored elements read as two rows, in the same order.
#eval show IO Unit from do
  let cube : Tensor Float [2, 2, 2] :=
    [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
  let digits : Array Float := #[1.0, 2.0, 3.0, 4.0]
  let flat := Tensor.from digits
  IO.println s!"cube = {cube}"
  IO.println s!"mat  = {flat.reshape [2, 2]}"
```
```leanOutput exCube (whitespace := lax)
cube = [[[1.000000, 2.000000], [3.000000, 4.000000]],
  [[5.000000, 6.000000], [7.000000, 8.000000]]]
mat  = [[1.000000, 2.000000], [3.000000, 4.000000]]
```

`Tensor.reshape` takes the size equality as an argument whose default is `by decide`, so a reshape
that changes the number of elements fails while the file is elaborated:

```lean +error (name := exBadReshape)
-- Four source elements cannot fill the nine entries of
-- this result type.
def exDigits : Array Float := #[1.0, 2.0, 3.0, 4.0]

def exBroken : Tensor Float [3, 3] :=
  (Tensor.from exDigits).reshape [3, 3]
```
```leanOutput exBadReshape (whitespace := lax)
could not synthesize default value for parameter 'hSize' using tactics
```

```leanOutput exBadReshape (whitespace := lax)
Tactic `decide` proved that the proposition
  (Tensor.SourceShape.shape exDigits).size = Shape.size [3, 3]
is false
```

The first message reports the default argument that failed and the second the false proposition.
Because the equality is a proof argument, the check costs nothing at run time. It fixes the element
count and the linear order of the entries; which axis order is intended is still the caller's
choice.

PyTorch reports incompatible shapes when the operation executes {Informal.citep pytorch2019}[]:

```
# Non-singleton dimensions that broadcasting cannot make
# equal.
torch.zeros(2, 2) + torch.zeros(3, 3)
```

```
RuntimeError: The size of tensor a (2) must match the size of tensor b (3)
at non-singleton dimension 1
```

The Lean error comes from elaboration and the PyTorch error from execution. Both establish specific
shape requirements, and neither establishes that the program implements the intended model.

The tensor quickstart, {src "TorchLeanExamples/Quickstart/Tensors.lean"}[`Tensors.lean`], prints
the same values and a `Float32` cast:

```terminal
# The standalone tensor quickstart, with its explicit
# Float32 cast.
scripts/lake.sh exe torchlean quickstart_tensors
```

```terminal +output
== Quickstart: tensor basics ==
Rank-zero tensor: 0.500000
Float tensor:    [0.100000, 0.200000, 0.300000, 0.400000]
Rational tensor: [(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10, (2 : Rat)/5]
Integer tensor:  [1, 2, 3, 4]
Float32 cast:    [0.100000, 0.200000, 0.300000, 0.400000]
Rank-3 tensor:   [[[1.000000, 2.000000], [3.000000, 4.000000]], ...
Reshaped matrix: [[0.100000, 0.200000], [0.300000, 0.400000]]
```

The rank-3 line is truncated here; it is the value printed by the block above. Changing one
element type at a time in that file shows which operations need a different algebraic context.

Lean checks the dimensions, not what they mean. The same four values can be two points with two
features each or a two-by-two image. In the later examples a leading axis is a batch and a trailing
axis holds features or classes, and transposing the two changes the computation even when their
sizes agree.

# Differentiation

`autograd.grad` differentiates a scalar tensor function with respect to its input tensor, and
`autograd.Model.grad` differentiates a loss with respect to the model's typed state. With
`(value := true)` both also return the value computed by the same evaluation, so a training loop
can report the loss it differentiated without a second forward pass. The first example is a mean
of squares:

```lean (name := exGrad)
-- Differentiate a scalar mean with respect to all three
-- input coordinates.
def exMeanSquare : autograd.TensorFunction [3] [] :=
  fun x => do
    let squared ← nn.functional.square x
    nn.functional.mean squared

#eval show IO Unit from do
  let x : Tensor Float [3] := [1.0, 2.0, 3.0]
  let (g, v) ← autograd.grad exMeanSquare x (value := true)
  IO.println s!"mean(x^2) = {v}"
  IO.println s!"d/dx      = {g}"
```
```leanOutput exGrad
mean(x^2) = 4.666667
d/dx      = [0.666667, 1.333333, 2.000000]
```

For $`f(x)=\tfrac13\sum_i x_i^2` we have $`\partial f/\partial x_i = \tfrac23 x_i`, so the gradient
at $`(1,2,3)` is $`(\tfrac23,\tfrac43,2)` and $`f(1,2,3)=\tfrac{14}3=4.6\overline6`. PyTorch
computes the same values by the same rules {Informal.citep baydin2018}[]:

```
# Binary64 arithmetic; backward() seeds reverse mode with
# the scalar output's cotangent.
x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
y = (x ** 2).mean()
y.backward()
print(y.item(), x.grad.tolist())
```

```
4.666666666666667 [0.6666666666666666, 1.3333333333333333, 2.0]
```

The extra digits come from the display: PyTorch prints the shortest decimal that round-trips each
binary64 value, and TorchLean's tensor display rounds to six decimals. The factor $`\tfrac13` of the
mean appears in every coordinate of the gradient. With a sum in place of the mean, the squared
tensor would be unchanged and the gradient three times larger, which makes this example a quick
check for a missing reduction factor.

## Gradients with Respect to Model Parameters

For a model, `autograd.Model.grad` returns a gradient with the shapes of the model's state:

```lean (name := exModelGrad)
-- The differentiation variable is the typed weight-and-bias
-- state.
def exModel : nn.Sequential [2] [1] :=
  nn.build 0 (nn.linear 2 1)

#eval show IO Unit from do
  let state : autograd.Model.State exModel Float :=
    nn.initialState exModel
  let input : Tensor Float [2] := [0.5, -1.0]
  let target : Tensor Float [1] := [0.25]
  let (g, loss) ← autograd.Model.grad exModel
    autograd.Model.Loss.mse state input target
    (value := true)
  IO.println s!"loss     = {loss}"
  IO.println s!"gradient = {reprStr g}"
```
```leanOutput exModelGrad (whitespace := lax)
loss     = 0.769887
gradient = [[1, 2]: [[-0.877432, 1.754865]], [1]: [-1.754865]]
```

The gradient prints with its shapes, `[1, 2]` for the weight and `[1]` for the bias, the list that
`nn.Sequential.stateShapes` gives for this model. Each tensor stays paired with its parameter, so an
optimizer updates the weight and the bias without flattening them into one untyped vector. For
$`y=Wx+b` and the squared error of one output, the chain rule gives

$$`\frac{\partial L}{\partial b}=2(y-t),
\qquad
\frac{\partial L}{\partial W}=2(y-t)\,x^{\top},
\qquad
L=(y-t)^2.`

The bias gradient is therefore twice the residual, and the weight gradient is the bias gradient
times the input $`(0.5,-1)`. Halving the printed bias gradient gives a residual of about
$`-0.8774325`, so the untrained prediction lies below the target. Its square is about
$`0.769887`, the printed loss, and multiplying the bias gradient by $`0.5` and $`-1` gives the two
weight entries to the displayed precision.

PyTorch with explicitly chosen parameters satisfies the same three relations:

```
# Fixed parameters, so the chain-rule arithmetic can be
# checked by hand.
lin = torch.nn.Linear(2, 1).double()
with torch.no_grad():
    lin.weight.copy_(torch.tensor([[0.1, 0.2]], dtype=torch.float64))
    lin.bias.copy_(torch.tensor([0.0], dtype=torch.float64))
x = torch.tensor([0.5, -1.0], dtype=torch.float64)
t = torch.tensor([0.25], dtype=torch.float64)
loss = ((lin(x) - t) ** 2).sum()
loss.backward()
print("loss     :", loss.item())
print("grad W   :", lin.weight.grad.tolist())
print("grad b   :", lin.bias.grad.tolist())
print("2(y - t) :", (2 * (lin(x) - t)).item())
```

```
loss     : 0.16000000000000003
grad W   : [[-0.4, 0.8]]
grad b   : [-0.8]
2(y - t) : -0.8
```

Here $`y = 0.1\cdot0.5 + 0.2\cdot(-1) = -0.15`, so $`y-t=-0.4`, the loss is $`0.16`, the bias
gradient is $`-0.8` and the weight gradient is $`-0.8\cdot(0.5,-1)=(-0.4,0.8)`. The trailing `3` in
`0.16000000000000003` is binary64 rounding error, which PyTorch's round-trip display shows.

## Jacobians, Hessians and Directional Derivatives

The `autograd_transforms` command computes a Jacobian, a Hessian, a directional derivative of a
loss (a JVP), a Hessian-vector product (HVP) and a gradient through a detached model output:

```terminal
# Jacobian, Hessian, JVP, HVP and detached-gradient results.
scripts/lake.sh exe torchlean autograd_transforms
```

```terminal +output
Jacobian of x^2: [[1.000000, 0.000000], [0.000000, -2.400000]]
Hessian of mean(x^2): [[1.000000, 0.000000], [0.000000, 1.000000]]
loss directional derivative = 0.011629
loss Hessian-vector product =
  [[3, 2]: [[0.010000, -0.024000], [0.010000, -0.024000],
    [0.010000, -0.024000]], [3]: [0.020000, 0.020000, 0.020000]]
state gradient after detaching the model output =
  [[3, 2]: [[0.000000, 0.000000], [0.000000, 0.000000],
    [0.000000, 0.000000]], [3]: [0.000000, 0.000000, 0.000000]]
mixed input derivative of tanh at zero: [0.000000, 0.000000] (expected [0, 0])
third input derivative along [1, 0]: [-2.000000, 0.000000] (expected [-2, 0])
```

The command prints the Hessian-vector product and the detached gradient on one line each; they are
wrapped here.

The input is $`x=(0.5,-1.2)`. The Jacobian of $`x\mapsto x^2` is diagonal with entries $`2x_i`,
and the Hessian of $`\tfrac1n\sum_i x_i^2` is $`\tfrac2n I`, the identity for $`n=2` at every
point.

The model is one affine layer `2 → 3` with the mean squared error, and the probe direction sets
every weight and bias perturbation to $`0.1`. Each output then moves by
$`0.1(0.5-1.2)+0.1=0.03`. The loss averages three squared residuals, so the bias component of the
Hessian-vector product is $`(2/3)\cdot0.03=0.02`, and multiplying by $`x` gives the weight row
$`(0.01,-0.024)`. All three rows agree because the outputs share the input, the loss weighting and
the probe; a different loss or model wouldn't give equal rows just because the input is shared.

After `autograd.Model.Loss.detach`, every component of the state gradient is exactly `0.000000`.
The detached output contributes nothing to the reverse pass, so the zero is structural rather than
a cancellation. Target networks in reinforcement learning and the stop-gradient branches of
self-supervised objectives rely on this behavior. The JVP measures how the loss changes along the
chosen perturbation and the HVP how the gradient changes along it; a zero in either concerns that
direction only, whereas detaching removes a subcomputation from the reverse pass altogether.

Sources: {src "TorchLeanExamples/Quickstart/Autograd.lean"}[`Autograd.lean`] and
{src "TorchLeanExamples/DeepDives/AutogradTransforms.lean"}[`AutogradTransforms.lean`]. These runs
check particular values. The theorems that relate the runtime derivatives to real derivatives are
in {ref "autograd-proofs"}[Autograd Proofs].

# Training a Small MLP

The `quickstart_mlp` command trains a `2 → 8 → 1` ReLU network with Adam at learning rate $`0.03`
on the mean squared error over the 25 points of a five-by-five grid in $`[-1,1]^2`. The target is
$`0.8\operatorname{relu}(x_1+x_2)-0.4\operatorname{relu}(x_2-x_1)+0.2`, which a hidden layer of
width eight can represent, so the optimizer isn't asked to fit a smooth curve with an undersized
piecewise-linear model. The command also predicts at the held-out point $`(0.25,-0.75)`, which lies
between grid points and where the target is $`0.2`
({src "TorchLeanExamples/Quickstart/MLP.lean"}[`MLP.lean`]).

```terminal
# A fixed seed and a short run.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 20 --seed 2026
```

It prints `mean_loss`, the mean loss over all 25 points, before and after training, and the
held-out prediction before and after. Continuing from the same seed with more updates:

```terminal
# Only the number of updates changes.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 200 --seed 2026
```

In our runs the two commands print:

:::table +header
*
  * Steps
  * `mean_loss` before
  * `mean_loss` after
  * held-out prediction before
  * held-out prediction after
*
  * 20
  * 0.629263
  * 0.471118
  * -0.047640
  * 0.369533
*
  * 200
  * 0.629263
  * 0.002308
  * -0.047640
  * 0.189033
:::

After 20 steps the mean loss has dropped, yet the held-out prediction has moved past the target,
from $`-0.048` to $`0.370`. The 200-step run also prints a step loss every 25 updates, the loss of
the sample used at that step, and that column doesn't track a fixed objective: it rises to
`1.020417` at step 50 before falling to `0.002248` at step 200. Without assumptions on the
objective, the sampling and the step size, neither the mean loss nor the held-out prediction is
guaranteed to improve, and neither is a convergence theorem or a generalization bound.

## Training in FloatLib Binary32

The quickstart is polymorphic in its scalar type, so the same code runs on FloatLib's executable
binary32:

```terminal
# Native and FloatLib binary32 on the same two-update workload.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --arithmetic native --steps 2 --seed 2026
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --arithmetic ieee --steps 2 --seed 2026
```

The second command uses `ExecFloat.Binary 8 23` for the forward pass, the gradients and the
optimizer update. In our runs both print the same initial loss, final loss and held-out prediction
(`0.629263`, `0.491944` and `0.041230`). Equal decimal displays don't establish bitwise agreement;
{ref "floats"}[Floating-Point Semantics] covers the rounding behind such comparisons.

`--precision` selects another format. `--precision binary64` runs the quickstart in Lean's `Float`,
and adding `--arithmetic ieee` runs it in FloatLib's `ExecFloat.Binary 11 52`. Code using the typed
trainer can choose other FloatLib formats through its scalar type, including binary128 or a
configured exponent and fraction width. A format also has to fit the command's settings: in
binary16 the quickstart stops because Adam's epsilon rounds to zero, with the message
`optimizer: eps must be finite and above 0.000000, got 0.000000 after conversion to binary16`.
A command rejects an arithmetic it doesn't support with an error rather than substituting another.

## One Step of a Convolutional Classifier

The `cnn` command trains `nn.cnn` on CIFAR-10 images cropped to their top-left $`8\times8` pixels,
with batch size one. Prepare the data and run one CPU update:

```terminal
# Prepare the CIFAR arrays, then run the cropped-image
# classifier.
python3 scripts/datasets/download_example_data.py --cifar10
scripts/lake.sh exe torchlean cnn --device cpu --n-total 1 --steps 1 --seed 2026
```

The input shape is `[1, 3, 8, 8]` and the output `[1, 10]`, one row of class logits. The command
derives both from one `nn.CNN.Config` value, loads one shuffled epoch of full batches through the
NPY loader and trains with `Trainer.create` and `trainer.train`, using Adam and the cross-entropy
({src "TorchLeanExamples/Models/Vision/CNN.lean"}[`CNN.lean`]). `dataset size` counts batches:
`--n-total` sets how many images are loaded, hence how many one-image batches there are, and
`--steps` independently sets the number of updates.

A uniform prediction over ten classes has cross-entropy $`\ln 10`, a reference value for the
initial loss:

```lean (name := exLn10)
-- A uniform prediction gives the target class probability
-- one tenth.
#eval Float.log 10.0
```
```leanOutput exLn10
2.302585
```

A loss near $`\ln 10` on one sample doesn't show that the whole prediction vector is near uniform,
and a very small or very large initial loss is a reason to inspect the logits, labels and
objective, not proof of a particular bug. With one image, the run checks the training path and says
nothing about accuracy. Convolution reuses one small kernel at every spatial position of an image,
and the crop exercises that path and its gradients at a small cost; classification quality needs
held-out images and an accuracy evaluation.

# Interval Bound Propagation

The predictions and gradients above concern particular inputs. To bound an output over a whole
region, interval bound propagation (IBP) starts from an input box

$$`x\in[\ell,u]`

and propagates an enclosure through the network one operation at a time
{Informal.citep gowal2018}[]. For an affine layer $`y=Wx+b`, positive and negative weights are
treated separately, because a negative coefficient maps the lower endpoint to the upper one:

$$`\begin{aligned}
\ell'_i
&=\sum_j
  \left(\max(W_{ij},0)\ell_j+\min(W_{ij},0)u_j\right)+b_i,\\
u'_i
&=\sum_j
  \left(\max(W_{ij},0)u_j+\min(W_{ij},0)\ell_j\right)+b_i.
\end{aligned}`

ReLU is monotone, so it maps endpoints to endpoints:

$$`[\ell_i,u_i]
\longmapsto
[\max(0,\ell_i),\max(0,u_i)].`

## The Bounds by Hand

The `torchlean-ibp` workflow bounds a fixed `2 → 3 → 1` ReLU network on the box of radius $`0.1`
around $`(0.5,0.8)`. Its constants, from
{src "TorchLeanExamples/Verification/IBPWorkflow.lean"}[`IBPWorkflow.lean`], are small enough to
write out:

```lean (name := exIbpModel)
-- The workflow's fixed parameters, and a radius around its
-- two-dimensional center.
def exW1 : Tensor Float [3, 2] :=
  [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
def exB1 : Tensor Float [3] := [0.1, 0.2, 0.3]
def exW2 : Tensor Float [1, 3] := [[0.7, 0.8, 0.9]]
def exB2 : Float := 0.4
def exCenter : Tensor Float [2] := [0.5, 0.8]
def exEps : Float := 0.1
```

One function implements the affine rule for any width:

```lean (name := exIbpRow)
/-- One affine row under interval arithmetic. A positive
weight pairs each endpoint with itself, and a negative
weight swaps them. -/
def exRow {n : Nat} (w : Fin n → Float) (bias : Float)
    (lo hi : Fin n → Float) : Float × Float :=
  (List.finRange n).foldl
    (fun acc j =>
      let wj := w j
      if wj ≥ 0.0 then
        (acc.fst + wj * lo j, acc.snd + wj * hi j)
      else
        (acc.fst + wj * hi j, acc.snd + wj * lo j))
    (bias, bias)
```

Every weight is positive, and every hidden lower bound turns out to be positive too, so the ReLU
acts as the identity on the box and the two affine layers can be chained directly:

```lean (name := exIbpRun)
-- Propagate each hidden interval, then combine the three
-- output contributions.
#eval show IO Unit from do
  let xLo := fun j => exCenter (j, ()) - exEps
  let xHi := fun j => exCenter (j, ()) + exEps
  let intervals := (List.finRange 3).map fun i =>
    exRow (fun j => exW1 (i, (j, ())))
      (exB1 (i, ())) xLo xHi
  for (box, i) in intervals.zipIdx do
    IO.println s!"h{i + 1} = ({box.fst}, {box.snd})"
  let y := exRow (fun i => exW2 (0, (i, ()))) exB2
    (fun i => (intervals[i]!).fst)
    (fun i => (intervals[i]!).snd)
  IO.println s!"y   = ({y.fst}, {y.snd})"
  IO.println s!"mid = {0.5 * (y.fst + y.snd)}"
```
```leanOutput exIbpRun
h1 = (0.280000, 0.340000)
h2 = (0.600000, 0.740000)
h3 = (0.920000, 1.140000)
y   = (1.904000, 2.256000)
mid = 2.080000
```

The positive hidden lower bounds justify dropping the ReLU. For the first hidden unit, the lower
input corner $`(0.4,0.7)` gives $`0.1\cdot0.4+0.2\cdot0.7+0.1=0.28` and the upper corner gives
$`0.34`. Because all weights are nonnegative, the lower and upper input corners attain the extrema
of every unit, so with the decimal constants read as exact reals $`[1.904, 2.256]` is the exact
output range. That is special to this network. IBP is usually conservative, and stable ReLUs alone
don't make multilayer IBP exact, since weights of mixed signs lose the dependencies between units.
The binary64 calculation above also uses no outward rounding, so it illustrates the formula and is
not a certified enclosure.

The box stays inside one linear piece of the network, so the midpoints of the hidden intervals are
the hidden activations at the center and the output midpoint $`2.08` is the output there. If a
hidden interval crossed zero, the active linear expression could change inside the box and this
argument would no longer apply.

## The IBP Workflow

The `verify` workflow lowers the same network to IR and propagates the same box in binary32 with
outward rounding:

```terminal
# Lower the fixed model and propagate its input box with
# native bound arithmetic.
scripts/lake.sh exe verify -- torchlean-ibp
```

It prints the box `[1.903999, 2.256001]` (the full transcript is in
{ref "cli"}[Command-Line Reference]). Both endpoints lie outside the exact range, as an outward
enclosure requires: rounding a lower endpoint up or an upper endpoint down could exclude the exact
result. The native path computes in `Float32`, which rounds to nearest, and widens every finite
result by one representable value with `Numeric.HostFloat.nextUp` and `Numeric.HostFloat.nextDown`
from {srcDir "TorchLean/Verify/CROWN"}[`TorchLean/Verify/CROWN`]. One step suffices because
rounding to nearest leaves the exact result within half a gap of the computed one. That argument
rests on the host's IEEE 754 arithmetic, and `Float32` has no `LawfulBoundOps` instance, so no Lean
theorem states the bracket for the native path. The size of one such step near the upper endpoint:

```lean (name := exUlp)
-- Representable spacing near the upper endpoint, in
-- billionths of a unit.
#eval show IO Unit from do
  let top : Float32 := 2.256
  let above := Numeric.HostFloat.nextUp top
  let step := above.toFloat - top.toFloat
  IO.println s!"one ulp   = {1000000000.0 * step} nano"
  IO.println s!"four ulps = {4000000000.0 * step} nano"
```
```leanOutput exUlp
one ulp   = 238.418579 nano
four ulps = 953.674316 nano
```

Four ulps at this magnitude are just under one millionth. The FloatLib path computes directed
rounding in Lean instead:

```terminal
# Directed reference arithmetic for the same lowered model
# and box.
scripts/lake.sh exe verify -- torchlean-ibp --arithmetic ieee
```

The `BoundOps` instance of `ExecFloat.Binary 8 23` uses FloatLib's `Binary.add`, `Binary.sub` and
`Binary.mul` with `mode := .down` and `mode := .up`, which round the exact result down or up to
a binary32 value instead of widening a nearest-rounded one
({src "TorchLean/Verify/CROWN/BoundOps/Binary32.lean"}[`Binary32.lean`]). This gives outward
rounding on the binary32 grid as long as the endpoints stay finite. In our run it prints
`[1.9039997, 2.2560005]`, and the arithmetic banner of each run names the policy that produced the
box.

Lowering follows this path:

```
TorchLean model
  -> graph IR
  -> graph of registered operators
  -> interval propagation
  -> output box
```

The workflow's `lowered IR nodes: 8` counts the nodes of the lowered graph, not the three layers of
the model. `Op.IntervalTable.ibp` computes a box for each node from its operator's interval rule. A
node whose operator has no interval rule gets no box, and neither does a node whose rule needs a
box or constant that is missing.

The result applies to this IR fragment and this numerical policy; another model needs its own
lowering and supported-operation checks. IBP carries no linear coefficients and so loses the
dependencies between intermediate values. CROWN-style relaxations {Informal.citep crown2018}[] keep
more of that information and give tighter bounds for suitable networks and relaxations, though no
unconditional precision ordering holds for arbitrary implementations. Related methods appear in
{Informal.citet autolirpa2020}[] and in {ref "verification"}[Neural Network Verification].

The other registered workflows, from `ibp-cert` to the two-stage Lyapunov refinement, are listed by

```terminal
# The workflows that the verification dispatcher registers.
scripts/lake.sh exe verify -- list
```

and dispatched from {src "TorchLeanExamples/Verification/CLI.lean"}[
`TorchLeanExamples/Verification/CLI.lean`].

An output box decides a property only once it is compared with it. In this scalar example the lower
endpoint establishes any threshold below it, while a threshold inside the interval stays undecided
by this enclosure. A box can be numerically sound and still too wide for the property at hand, so
successful propagation isn't the same as successful verification.

# Binary32 Semantics and Numerical Certificates

The `float32_semantics` command evaluates the same network at the center of its input box, with the
same parameters, in native `Float32` and in FloatLib's `ExecFloat.Binary 8 23`. For each it prints
the output and the five gradient tensors of a reverse pass:

```terminal
# Native and reference outputs and reverse-mode gradients
# of the fixed MLP.
scripts/lake.sh exe torchlean float32_semantics
```

Over the reals, the output $`y=2.08` is the midpoint of the interval computed above, since the
parameters and the center are the same. The differentiated scalar is the output itself, so the
cotangent is one and the reverse pass reduces to three products:

$$`\frac{\partial y}{\partial W_2}=h,
\qquad
\frac{\partial y}{\partial b_1}=W_2^{\top},
\qquad
\frac{\partial y}{\partial x}=W_2W_1.`

```lean (name := exFpIdent)
-- The three gradient factors, from the model constants
-- declared above.
#eval show IO Unit from do
  let x := fun j => exCenter (j, ())
  let w2 := fun i => exW2 (0, (i, ()))
  let activations := (List.finRange 3).map fun i =>
    (List.finRange 2).foldl
      (fun acc j => acc + exW1 (i, (j, ())) * x j)
      (exB1 (i, ()))
  let dInput := (List.finRange 2).map fun j =>
    (List.finRange 3).foldl
      (fun acc i =>
        acc + w2 i * exW1 (i, (j, ())))
      0.0
  IO.println s!"h      = {activations}"
  IO.println s!"W2     = {(List.finRange 3).map w2}"
  IO.println s!"W2 W1  = {dInput}"
```
```leanOutput exFpIdent
h      = [0.310000, 0.670000, 1.030000]
W2     = [0.700000, 0.800000, 0.900000]
W2 W1  = [0.760000, 1.000000]
```

These are the `outputWeightGrad`, `hiddenBiasGrad` and `inputGrad` rows of the command's output.
The `hiddenWeightGrad` row is the outer product $`W_2^{\top}x^{\top}`, whose first entry is
$`0.7\times0.5=0.35`. Comparing these factors with the computed gradients catches transposed
matrices and dropped chain-rule factors. The block computes in `Float`, so it doesn't predict the
bits of a binary32 result.

The command converts both runs' results to `Float` and prints the largest absolute difference over
the output and the five gradients; in our run it is `0`. For finite values a zero difference means
the two implementations agree on these 16 numbers for this one network and input, without
distinguishing signed zeros or inspecting intermediate rounding. The test
{src "TorchLeanTest/Floats/Float32Semantics.lean"}[`Float32Semantics.lean`] compares the same 16
entries bit for bit. The command also names the rounded-real binary32 model, which is selected only
in theorem statements and never executed. {ref "floats"}[Floating-Point Semantics] develops this
distinction, which has the same shape as the separation of real and float models in
{Informal.citet flocq2011}[].

The input-gradient row connects back to the interval calculation. Inside this stable ReLU region,
changing the inputs by $`(\delta_1,\delta_2)` changes the exact output by
$`0.76\delta_1+\delta_2`, so a radius of $`0.1` in each coordinate moves it by at most $`0.176`,
and $`2.08\pm0.176` is the interval found above. The two calculations agree because the network is
affine on the box. A local gradient doesn't bound a region that crosses an activation change.

## Certificate Generation and Replay

A numerical certificate records an interval for every node of a graph so that an independent
checker can replay it {Informal.citep necula1997}[]. The example certifies the four-node scalar
graph $`z=(x+c)\cdot c` and a ten-node two-layer MLP. It then replaces the interval of the scalar
graph's addition with $`[0,0]`, a well-formed interval that the checker rejects because it
recomputes the range. The checker and its proof layer live in:

- {src "TorchLeanExamples/DeepDives/Floats/GraphNumericalCertificate.lean"}[
  `GraphNumericalCertificate.lean`].
- {srcDir "TorchLean/Verify/NumericalCertificate"}[
  `TorchLean/Verify/NumericalCertificate`].

The certified ranges are FloatLib binary32 intervals propagated with directed rounding, and concrete
inputs are replayed with bit-level binary32 semantics. The replay is an executable check of these
definitions, not a proof about every real input. That the exact-real execution lies in the same
intervals is a separate proof, a `NumericalCertificate.RealEnclosure`, and the theorem
`NumericalCertificate.CheckedExecution.errorTrace` combines a checked replay with such a proof into
a pointwise error bound over the whole graph, with each node's interval width as its error budget.
A native runtime is a separate provider: comparing its outputs and gradients with FloatLib on one
trajectory doesn't prove agreement on other executions.

# Importing PyTorch Graphs

Supported PyTorch graphs enter Lean as typed programs of registered operators
(`TorchLean.IR.Program`), which the Lean evaluators run. Import follows this path:

```
Python/PyTorch producer
  -> JSON capture document with a torchlean.ir artifact
  -> Lean loader (TorchLean.IR.load, or TorchLean.IR.loadFlow for control flow):
     references, ports and constants checked
  -> program of registered operators or explicit rejection
```

`TorchLean.IR.load_ok` states what a successful load establishes: the program passes the shape,
type and interface check and its payload passes the payload check. `TorchLean.IR.loadFlow_ok`
states the same for every block of a control-flow artifact. Numerical agreement needs a separate
comparison or a semantic proof, since a graph with correct shapes can still compute the wrong
function, and structural validation says nothing about the correctness of the Python exporter.
Unsupported operations and malformed artifacts must be rejected at the capture or import boundary
({ref "pytorch-roundtrip"}[PyTorch and JAX Interoperability] gives the supported schema and its
limits).

The loader is {src "TorchLean/NN/IR/Loaded.lean"}[`TorchLean.IR.load`]. Each supported operator
needs its attributes, state and numerical conventions mapped, not only its output shape: an affine
scale and bias must keep their orientation, and a normalization's epsilon belongs in a particular
place in the denominator.

# Building and Testing the Examples

Before changing a maintained example, elaborate the example library:

```terminal
# Elaborate the maintained example targets before running
# their entry points.
scripts/lake.sh build TorchLeanExamples
```

Elaboration doesn't execute the examples. The test executable runs them:

```terminal
# Run the test suite; the last two commands build and run
# it with the CUDA backend.
scripts/lake.sh exe nn_tests_suite
scripts/lake.sh -R -K cuda=true build nn_tests_suite
scripts/lake.sh -K cuda=true env .lake/build/bin/nn_tests_suite
```

`nn_tests_suite` is also the test driver that `scripts/lake.sh test` runs. It checks TorchLean's
executable code against references outside Lean's proofs, among them recorded PyTorch and JAX
outputs, LibTorch on a GPU, the C kernels, CPython and NumPy, and it runs one short training of each
model family ({src "TorchLeanTest/README.md"}[`TorchLeanTest/README.md`] lists the checks). After
changing an example, also run its command on a small input and read the output.

Some examples run public executable APIs such as `Tensor.qr`, `Tensor.cholesky`, `nn.linear` and
`Trainer.train`. Others evaluate mathematical specifications or demonstrate theorems. Many
specifications are executable reference functions, but running one doesn't test the backend
implementation that a model would select.

Inside a command's namespace, configuration types have short role names, since the namespace
already names the command: `Options` for parsed flags, `Preset` for a named model setup, and names
such as `Splits` or `Evaluation` for prepared data.

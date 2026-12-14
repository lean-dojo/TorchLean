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
import TorchLean.NN.Session.Selection
import TorchLean.NN.Sequential.Execution
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.NN.Backend.Graph
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import TorchLean.NN.Models.MLP
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Tensor.Op.Pointwise.Real
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: TorchLean and PyTorch compared on APIs, state, typing, autograd and numerics. -/

#doc (Manual) "TorchLean and PyTorch" =>
%%%
tag := "torchlean_vs_pytorch"
%%%

TorchLean and PyTorch share the vocabulary of tensors, modules, parameters, autograd and
optimizers. They differ in where shapes are checked, how parameter state is held, how backward
rules are specified, and how an implementation is chosen for each operation. The sections below put
PyTorch transcripts next to the corresponding TorchLean code for small MLPs and compare model
definitions and typing, parameter state, differentiation, optimizers, dispatch, graph capture,
checkpoints and floating-point behavior. The Python transcripts were recorded with PyTorch 2.13.0.

# Model Definitions and Shape Typing

A PyTorch model typically owns its parameters through `nn.Module`:

```
# Build a four-feature, two-output MLP and call it on one
# input vector.
# Python / PyTorch
import torch
net = torch.nn.Sequential(
    torch.nn.Linear(4, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 2),
)

x = torch.zeros(4)
logits = net(x)
```

The corresponding TorchLean builder is:

```lean (name := tpModelDef)
-- The same architecture, with its input and output shapes
-- in the type.
def tpModel :
    nn.Builder (nn.Sequential [4] [2]) :=
  nn.Sequential![
    nn.linear 4 8,
    nn.op .relu,
    nn.linear 8 2
  ]
```

In eager PyTorch, a tensor's shape is runtime metadata, and a layer checks the dimensions of its
input when it's called. PyTorch's export and compilation systems can attach symbolic shape
constraints, but an ordinary annotation such as `torch.Tensor` doesn't distinguish a vector of
length four from a matrix with four columns.

In TorchLean, the input and output shapes are indices of the type `nn.Sequential [4] [2]`, and
layer composition is checked when Lean elaborates the definition. The `nn.Builder` wrapper makes
initialization explicit: `tpModel` is a deterministic computation that consumes a seed and produces
the initial parameters.

## Shape Errors

If the second linear layer is declared with the wrong input width, the definition fails to
elaborate:

```lean +error -keep (name := tpWidth)
-- A seven-input readout cannot follow an eight-output
-- hidden layer.
def tpBroken :
    nn.Builder (nn.Sequential [4] [2]) :=
  nn.Sequential![
    nn.linear 4 8,
    nn.op .relu,
    nn.linear 7 2
  ]
```
```leanOutput tpWidth (whitespace := lax)
nn.Sequential!: layer 2 expects input shape [7], but layer 1 outputs [8].
Change layer 2's input shape or insert a layer that converts [8] to [7].
```

Lean rejects the model before anything executes. In PyTorch, dimensions are checked during the
call, as when the valid four-input model receives a width-three input:

```
# Python / PyTorch
>>> net(torch.zeros(3))
RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x3 and 4x8)
```

An invalid operation in a conditional branch is therefore detected only when that branch executes.
For a shape-indexed program, Lean checks the shape contracts of every branch during elaboration.

Dynamic shapes are convenient during exploration and for data-dependent programs. Shape-indexed
types ask for more information up front, and in return layer composition and theorem statements
can refer to exact shapes. Data loaded at runtime is still supported: TorchLean checks its
dimensions once at the boundary and then works with the resulting typed tensor.

The same contracts cover higher-rank inputs. `matmul` accepts matrices, batches of matrices and
higher-rank collections, broadcasting compatible leading dimensions. There is no separate batch
tensor type. Operations that preserve outer axes take a leading shape as an argument, so a reshape
from `[batch, time] ++ s` to `[batch, time, s.size]` keeps the batch and time axes and flattens
everything after them. Classification and regression heads take the same argument, so one
definition serves single examples, batches, sequences of examples and higher-rank collections, and
the input and output shapes are still checked when the model is built.

# Parameter State

A PyTorch `nn.Module` registers parameter objects as fields. Calling `model(x)` reads the current
values of those fields, and an optimizer mutates them in place, usually from the gradient fields
that autograd fills in.

A TorchLean model description holds parameter shapes, initialization tensors, gradient flags and a
forward program, and the forward program receives the *parameter payload* as an explicit argument.
Initialization and execution are therefore separate steps:

```lean (name := tpInitDef)
-- Initialize once, then check the type of the initial
-- state of this model.
def tpInit : nn.Sequential [4] [2] :=
  nn.build 2026 tpModel

#check nn.initialState tpInit
```
```leanOutput tpInitDef (whitespace := lax)
nn.initialState tpInit Float : TensorPack Float
  tpInit.stateShapes
```

The initialized description lists the shapes of its state:

```lean (name := tpShapes)
-- List weights and biases in the order required by the
-- forward program.
#eval nn.Sequential.stateShapes tpInit
```
```leanOutput tpShapes
[[8, 4], [8], [2, 8], [2]]
```

These are 32 first-layer weights, eight hidden biases, sixteen readout weights and two readout
biases. The interface `[4] -> [2]` doesn't determine this layout, since another model with the
same interface could use a different hidden width. PyTorch exposes the same information through the
module's `state_dict`, whose keys also record where each tensor sits in the module tree:

```
# Inspect the named state tensors that must be matched by
# any checkpoint adapter.
# Python / PyTorch
for name, t in net.state_dict().items():
    print(f"{name:10s} {tuple(t.shape)}")
```

```
0.weight   (8, 4)
0.bias     (8,)
2.weight   (2, 8)
2.bias     (2,)
```

Both lists contain the same four tensors in the same order. PyTorch identifies each tensor by a
string key, so loading has to handle missing, unexpected or renamed keys. TorchLean identifies it by
position, with a shape computed from the model. A state with the wrong shape list is rejected, but
another architecture with the same shape list can supply a payload of the same type, so neither
convention alone shows that the intended weights were loaded. An adapter between the two maps names
to positions and validates shapes before the payload can be compared or executed.

For execution, `nn.Module.instantiate` creates a mutable `nn.Module` from the initialized
description, and the whole lifecycle runs in `IO`:

```lean (name := tpRun)
-- Instantiate on CPU, choose evaluation mode, and predict
-- from the initialized weights.
#eval do
  let module ← nn.Module.instantiate tpInit
    { backend := .maintained cpu }
  module.eval
  let output ← module.forward [0.1, 0.2, 0.3, 0.4]
  IO.println s!"{output}"
```
```leanOutput tpRun
[-0.138766, 0.021430]
```

The module holds the live parameters, persistent buffers and the train/eval mode, and
`module.state` reads the current payload back out. Graph lowering and proofs use the immutable
`nn.Sequential`. A theorem about `nn.initialState tpInit` is therefore a theorem about the initial
parameters, not about the parameters after 10,000 optimizer steps, and a claim about trained
weights has to name the saved payload it analyzes.

Lowering takes the initialized model together with the tensors to analyze, so the values in the
resulting graph don't change with later module updates. A PyTorch checkpoint importer has to map
the external names, shapes, order and layout into this payload.

The same separation applies beyond linear layers. For integer-indexed embeddings,
`nn.embedding vocab embedDim` constructs a trainable table, `nn.Embedding.fromWeight weight` keeps
an existing table exactly, and `freeze := true` keeps the table in module state without requesting
a parameter gradient for it. An index tensor with dimensions `dims` produces an output with
dimensions `dims ++ [embedDim]`, and repeated ids accumulate into the same gradient row.

# Automatic Differentiation

PyTorch builds its autograd graph dynamically while tensor operations run. During the backward
pass, saved tensors and derivative rules propagate vector-Jacobian products to the leaves through
its dispatcher and autograd engine
{Informal.citep pytorch2019 baydin2018}[].

TorchLean's eager runtime records its own tape, including when its GPU backend calls LibTorch (the
native bridge disables LibTorch's autograd recording). TorchLean defines the local backward rules
and accumulates their results while traversing its tape. Each rule belongs to a registered operator
of `TorchLean.Op`. On CPU, `Tape.apply` takes the operator's rule from `Op.rule?` and prepares it
with the gradient flags of its parents, so the pullback computes contributions only for the parents
that need one, as PyTorch's `needs_input_grad` does. On the LibTorch backend, `LibTorch.Tape.apply`
runs the operator's entry in `LibTorch.OpKernel.ofOp`, whose backward rules either call a backend
VJP or combine ATen operations. The matrix-product rule, for example, computes its two input
gradients with transposed matrix products rather than asking LibTorch to differentiate a graph.

The proofs refer to an ideal derivative or VJP definition. For covered operations, correctness
theorems show that this definition is the mathematical derivative, and numerical results relate it
to the rule evaluated with the runtime node's saved values.

For a scalar loss $`L(\theta)`, reverse mode starts with derivative $`1` at the loss and
propagates derivatives backward. At a node $`y=f(x)`, let $`J_f(x)` be the Jacobian and
$`\bar{y}` the derivative of the loss with respect to the node's output, represented as a column
vector. The corresponding input derivative $`\bar{x}` is obtained by the local VJP:

$$`\bar{x}=J_f(x)^\mathsf{T}\bar{y}`.

Each node computes this product without materializing the Jacobian of the whole network. The ideal
VJP specifies the rule, and the correctness and numerical error results relate it to the runtime
implementation under their hypotheses.

With native kernels, the forward and backward computations of one operation can come from different
providers. The backend report therefore names the source of each operation's VJP, as
{ref "backend-selection"}[Backend Selection] describes.

## Comparing Gradients

A smaller network, with two inputs, two hidden units and one output, keeps the whole gradient small
enough to derive by hand. The weights are chosen so that one hidden unit is inactive and the other
active at the chosen input, which determines the derivatives that pass through ReLU.

```lean (name := tpWeights)
-- Fix asymmetric weights and nonzero biases so the two
-- implementations see identical data.
def tpW1 : Tensor Float [2, 2] :=
  [[0.5, -0.5], [1.0, 0.25]]
def tpB1 : Tensor Float [2] := [0.1, -0.2]
def tpW2 : Tensor Float [1, 2] := [[1.5, -0.75]]
def tpB2 : Tensor Float [1] := [0.05]

def tpX : Tensor Float [2] := [1.0, 2.0]
def tpY : Tensor Float [1] := [0.5]

def tpNet : nn.Sequential [2] [1] :=
  nn.build 0 nn.Sequential![
    nn.linear 2 2,
    nn.op .relu,
    nn.linear 2 1
  ]

def tpState : autograd.Model.State tpNet Float :=
  Pack.nil
    |>.snoc tpW1 |>.snoc tpB1
    |>.snoc tpW2 |>.snoc tpB2
```

The seed `0` in `nn.build` only fixes the architecture and its shape list. Autograd receives the
payload `tpState`, which replaces the model's initial values for this call, so the computation uses
the same weights as the hand calculation.

Write the first layer's weights and bias as $`W_1` and $`b_1`, and its pre-activation vector as
$`z`. For the input $`x` above,

$$`z=W_1x+b_1=(0.5-1.0+0.1,\; 1.0+0.5-0.2)=(-0.4,\;1.3)`,

so the hidden activation $`h=\operatorname{ReLU}(z)` has first coordinate zero. With the second
layer's weights $`W_2` and bias $`b_2`, the prediction is

$$`\hat{y}=1.5\cdot 0+(-0.75)\cdot 1.3+0.05=-0.925`,

giving squared error $`(-0.925-0.5)^2=2.030625`. The specification-level forward agrees:

```lean (name := tpSpecForward)
-- Evaluate the explicit payload before comparing its loss
-- derivatives.
#eval MLP.forward (α := Float)
  { weight := tpW1, bias := tpB1 }
  { weight := tpW2, bias := tpB2 } tpX
```
```leanOutput tpSpecForward
[-0.925000]
```

Only the second hidden unit can pass a nonzero derivative, so a nonzero gradient through the first
unit would contradict its inactive ReLU.

In the derivation, $`y=0.5` is the target and $`\bar{y}` is the derivative of the loss with respect
to the prediction $`\hat{y}` (bars on other quantities denote their loss derivatives as well). The
symbol $`\odot` denotes elementwise multiplication, and $`\mathbf{1}[z>0]` is the vector of
indicators of the active ReLU units. Applying the chain rule from the output toward the input, with
$`\bar{y}=2(\hat{y}-y)=-2.85`, gives

$$`\overline{W_2}=\bar{y}\,h^\mathsf{T}=(0,\;-3.705),\qquad \overline{b_2}=-2.85`,

$$`\bar{z}=\bar{y}\,W_2^\mathsf{T}\odot\mathbf{1}[z>0]=(0,\;2.1375)`,

$$`\overline{W_1}=\bar{z}\,x^\mathsf{T}=\begin{pmatrix}0&0\\2.1375&4.275\end{pmatrix},\qquad
  \overline{b_1}=(0,\;2.1375)`.

The runtime computes the loss and all four gradients in one forward and backward pass:

```lean (name := tpGradRun)
-- Request parameter cotangents and the scalar loss from the
-- same forward/backward run.
#eval do
  let (grads, loss) ← autograd.Model.grad tpNet
    autograd.Model.Loss.mse
    tpState tpX tpY (value := true)
  IO.println s!"loss  = {loss}"
  IO.println s!"grads = {reprStr grads}"
```
```leanOutput tpGradRun (whitespace := lax)
loss  = 2.030625
grads = [[2, 2]:
 [[0.000000, 0.000000], [2.137500, 4.275000]],
 [2]:
 [0.000000, 2.137500],
 [1, 2]:
 [[0.000000, -3.705000]],
 [1]:
 [-2.850000]]
```

The groups are in parameter order: first weights, first bias, second weights, second bias. The first
weight row is zero, and the second is the hidden cotangent `2.1375` times the input `[1, 2]`. The
remaining groups match the bias and readout derivatives above.

In PyTorch, with the same four tensors copied in:

```
# Copy all four parameter tensors before comparing the loss
# and parameter gradients.
# Python / PyTorch
grad_net = torch.nn.Sequential(
    torch.nn.Linear(2, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1))
with torch.no_grad():
    grad_net[0].weight.copy_(torch.tensor([[0.5, -0.5], [1.0, 0.25]]))
    grad_net[0].bias.copy_(torch.tensor([0.1, -0.2]))
    grad_net[2].weight.copy_(torch.tensor([[1.5, -0.75]]))
    grad_net[2].bias.copy_(torch.tensor([0.05]))

loss = torch.nn.functional.mse_loss(grad_net(torch.tensor([1.0, 2.0])),
                                    torch.tensor([0.5]))
loss.backward()
```

```
loss = 2.0306248664855957
0.weight grad = [0.0, 0.0, 2.1374998092651367, 4.274999618530273]
0.bias grad = [0.0, 2.1374998092651367]
2.weight grad = [0.0, -3.7049996852874756]
2.bias grad = [-2.8499999046325684]
```

The printed entries approximate the hand-derived values, including the zeros from the inactive
ReLU, but the two runs use different formats: TorchLean's `Float` is binary64, while PyTorch's
default dtype is binary32. Running the TorchLean computation in binary32 allows a comparison of the
stored bits:

```lean (name := tpCastDefs)
/-- The same four tensors, cast into any runtime scalar. -/
def tpStateIn (α : Type) [Storage α] [Context α]
    [FromFloat α] :
    autograd.Model.State tpNet α :=
  let c : Float → α := ofFloat
  Pack.nil
    |>.snoc (Tensor.map c tpW1)
    |>.snoc (Tensor.map c tpB1)
    |>.snoc (Tensor.map c tpW2)
    |>.snoc (Tensor.map c tpB2)

/-- Gradient payload flattened in state order. -/
def tpFlat {α : Type} [Storage α] [Context α]
    (g : autograd.Model.State tpNet α) : Array α :=
  match g with
  | .cons w1 (.cons b1 (.cons w2 (.cons b2 .nil))) =>
      Tensor.to w1 (Array α) ++ Tensor.to b1 (Array α)
        ++ Tensor.to w2 (Array α)
        ++ Tensor.to b2 (Array α)
```

```lean (name := tpBits)
-- Flatten Float32 gradients in state order and compare
-- their exact stored words.
#eval do
  let g ← autograd.Model.grad (α := Float32) tpNet
    autograd.Model.Loss.mse
    (tpStateIn Float32)
    (Tensor.map ofFloat tpX)
    (Tensor.map ofFloat tpY)
  IO.println s!"{(tpFlat g).map Float32.toBits}"
```
```leanOutput tpBits
#[0, 0, 1074318540, 1082707148, 0, 1074318540, 0, 3228376759, 3224790630]
```

The comparison depends on a layout convention: each tensor is flattened, and the four groups are
concatenated in weight, bias, weight, bias order. Reordering the groups could make a correct
backward pass look wrong, or hide a swap whose entries happen to agree. On the Python side,
`view(torch.int32)` reinterprets the storage words without converting values to integers, and
masking with `0xffffffff` prints them as unsigned values. The comparison therefore checks this
layout convention and every bit of the nine gradient entries at this input.

```
# Reinterpret gradient storage as 32-bit words; do not
# numerically convert the values to ints.
# Python / PyTorch
bits = []
for _, p in grad_net.named_parameters():
    bits += p.grad.view(torch.int32).flatten().tolist()
print([b & 0xffffffff for b in bits])
```

```
[0, 0, 1074318540, 1082707148, 0, 1074318540, 0, 3228376759, 3224790630]
```

All nine 32-bit words match. Agreement between two implementations doesn't mean that either one
correctly rounds the exact real derivative, though. One entry has exact value
$`2.85\times 0.75=2.1375`, and its nearest binary32 number differs from the shared word
`1074318540`:

```lean (name := tpRound)
-- Compare rounding the final real derivative with the
-- recorded multistep Float32 result.
#eval (2.1375 : Float).toFloat32.toBits
#eval ((Float32.ofBits 1074318540).toFloat - 2.1375)
  * 1000000000.0
```
```leanOutput tpRound
1074318541
```
```leanOutput tpRound
-190.734863
```

Rounding the exact derivative once gives `1074318541`. Both libraries return `1074318540`, one ULP
lower and about $`1.9\times 10^{-7}` below the exact value. The computation rounds its intermediate
results, so it need not equal a single rounding of the final real expression, and two
implementations that perform the same intermediate operations in the same order can reproduce each
other's bits. A different evaluation order can break that agreement, as the batched matrix product
in the floating-point section below shows.

`Float.toString` prints six decimals, which hides this one-ULP difference. Comparing stored words is
a stronger check than comparing printed decimals, but it still covers only this payload and input.
The guide build reruns the Lean half of each comparison, while the Python transcripts are recorded
output. The proof chapters state quantified results over the specification VJPs of covered
operations instead.

# Training Loops

A conventional PyTorch loop writes out its mutations in Python:

```
# Clear old gradients before differentiating this batch and
# updating the parameters.
for x, y in loader:
    optimizer.zero_grad()
    prediction = model(x)
    loss = loss_fn(prediction, y)
    loss.backward()
    optimizer.step()
```

TorchLean's trainer packages the same lifecycle:

```lean (name := tpTrainer)
-- Configure the objective, optimizer and seed; a later
-- training call supplies the data.
def tpTrainer :=
  Trainer.create tpModel
    { objective := .crossEntropy 0
      optimizer := optim.adam
        { lr := 0.001 }
      seed := 2026 }
```

The output is a vector of two class logits, so its class axis is zero. The argument of
`.crossEntropy 0` selects that axis, and a one-hot target of shape `[2]` selects the class. The
objective reduces the logits to a scalar loss. `tpTrainer` only configures this objective and Adam;
a subsequent training call supplies the dataset and performs the updates.

Internally, the runtime owns mutable parameters, gradients, optimizer moments, tape state and
possibly device buffers. TorchLean doesn't make a large GPU training loop allocate a new pure
tensor tree at every step: the semantic interfaces stay explicit while the execution engine uses
mutation and ownership where performance requires it.

Calling `train` returns a trained result whose prediction functions refer to the trained runner.
Lower-level APIs expose the parameter tensors and individual forward, backward and optimizer steps
for verification and research code. The {ref "running-example"}[running example] trains a small
regression model for 200 steps and compares it with a PyTorch loop, including the differences in
batch size and initialization.

## Momentum SGD

Reproducing a training run requires the same optimizer recurrence, not only the same optimizer
name. Let $`p` be a parameter, $`g` its gradient, $`\eta` the learning rate and $`\mu` the momentum
coefficient. The momentum form associated with Polyak {Informal.citep polyak1964}[] keeps the
learning rate inside the buffer: $`v\gets\mu v-\eta g`, then $`p\gets p+v`. PyTorch uses a buffer
$`b` with the learning rate outside: $`b\gets\mu b+g`, then $`p\gets p-\eta b`. For constant
$`\eta` the two recurrences are related by rescaling the buffer, but a changing learning rate
generally breaks that relationship. TorchLean's `optim.Optimizer.updateMomentumBuffer` computes
$`b\mu+g`, the PyTorch convention.

Three steps on the same parameter with the same repeated gradient:

```lean (name := tpOptSgd)
-- Thread the returned momentum state through each update
-- with the same fixed gradient.
def tpTheta : Tensor Float [3] := [1.0, -2.0, 0.5]
def tpGradient : Tensor Float [3] := [0.1, 0.3, -0.2]

def tpSgdSteps (n : Nat) : Tensor Float [3] :=
  let rec go (k : Nat)
      (st : optim.MomentumSGD.State Float [3])
      (p : Tensor Float [3]) : Tensor Float [3] :=
    match k with
    | 0 => p
    | k + 1 =>
      let step := optim.MomentumSGD.update st p tpGradient
      go k step.state step.parameters
  go n (optim.MomentumSGD.init 0.1 0.9 tpTheta) tpTheta

#eval tpSgdSteps 1
#eval tpSgdSteps 3
```
```leanOutput tpOptSgd
[0.990000, -2.030000, 0.520000]
```
```leanOutput tpOptSgd
[0.943900, -2.168300, 0.612200]
```

Starting from a zero buffer, the first three buffers are `g`, `1.9 * g` and `2.71 * g`, so in exact
arithmetic the three updates move the parameter by `-0.1 * 5.61 * g`. For the first coordinate that
subtracts 0.0561 from one, and for the third it adds 0.1122 to 0.5 because the gradient is
negative. Each step has to receive the state returned by the previous one: reinitializing the
buffer on every call would discard this history and reduce the update to plain SGD.

PyTorch, also in binary64 so that the scalar format is the same:

```
# Reuse one fixed gradient for three momentum steps in
# binary64 arithmetic.
# Python / PyTorch
import torch
p = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64,
                 requires_grad=True)
g = torch.tensor([0.1, 0.3, -0.2], dtype=torch.float64)
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
for _ in range(3):
    p.grad = g.clone()
    opt.step()
print(p.detach().tolist())
```

```
[0.9439, -2.1683, 0.6122000000000001]
```

PyTorch prints the third coordinate as `0.6122000000000001` because that's the binary64 number it
holds, while TorchLean's printer stops at six decimals. Comparing against the full literal confirms
that the stored values agree:

```lean (name := tpOptBits)
-- Check the full binary64 value behind the shorter
-- six-decimal display.
#eval (tpSgdSteps 3)[2] == 0.6122000000000001
```
```leanOutput tpOptBits
true
```

## Epsilon in Adam

Adam adds a second convention: where the small positive constant $`\varepsilon` enters the
denominator {Informal.citep adam2015}[]. TorchLean adds it after the square root, as Kingma and Ba
do and as PyTorch's `denom` does. Besides keeping the denominator nonzero, epsilon changes the
update for every nonzero gradient. With a constant gradient, bias correction removes the initial
attenuation of the moment estimates, which isolates that effect:

```lean (name := tpOptAdam)
-- Repeated identical gradients make the denominator's
-- epsilon effect easier to inspect.
def tpAdamSteps (n : Nat) : Tensor Float [3] :=
  let rec go (k : Nat)
      (st : optim.Adam.State Float [3])
      (p : Tensor Float [3]) : Tensor Float [3] :=
    match k with
    | 0 => p
    | k + 1 =>
      let step := optim.Adam.update st p tpGradient
      go k step.state step.parameters
  go n
    (optim.Adam.init 0.1 0.9 0.999 1.0e-8 tpTheta) tpTheta

#eval tpAdamSteps 1
#eval tpAdamSteps 3
```
```leanOutput tpOptAdam
[0.900000, -2.100000, 0.600000]
```
```leanOutput tpOptAdam
[0.700000, -2.300000, 0.800000]
```

For a constant gradient and zero initial moments, bias correction makes the ideal first moment
equal to `g` and the ideal second moment equal to `g^2`, so the update is
`lr * g / (abs g + epsilon)`. Every coordinate with a nonzero gradient then moves by approximately
$`0.1` per step, against the sign of its gradient, whatever the gradient's magnitude. This
cancellation depends on holding the gradient fixed. Epsilon and rounding change the step slightly.
PyTorch prints the same runs, after one step and after three, with more digits:

```
# Hold the gradient fixed to isolate Adam's bias correction
# and epsilon placement.
# Python / PyTorch
def adam_run(steps):
    p = torch.tensor([1.0, -2.0, 0.5],
                     dtype=torch.float64,
                     requires_grad=True)
    g = torch.tensor([0.1, 0.3, -0.2],
                     dtype=torch.float64)
    opt = torch.optim.Adam([p], lr=0.1,
                           betas=(0.9, 0.999), eps=1e-8)
    for _ in range(steps):
        p.grad = g.clone()
        opt.step()
    return p.detach().tolist()

print(adam_run(1))
print(adam_run(3))
```

```
[0.900000009999999, -2.099999996666667, 0.5999999950000002]
[0.7000000299999976, -2.29999999, 0.799999985]
```

Scaling the deviation from the nominal step shows the effect that six-decimal printing hides:

```lean (name := tpOptEps)
-- Magnify the residual relative to an idealized step of
-- exactly 0.1 per update.
#eval ((tpAdamSteps 1)[0] - 0.9) * 1.0e9
#eval ((tpAdamSteps 3)[0] - 0.7) * 1.0e9
```
```leanOutput tpOptEps
9.999999
```
```leanOutput tpOptEps
29.999998
```

Write $`\hat m` and $`\hat v` for the bias-corrected first and second moments. The update is
$`\eta\hat m/(\sqrt{\hat v}+\varepsilon)` rather than $`\eta\hat m/\sqrt{\hat v}`, so in exact
arithmetic it falls short of $`\eta` by the relative factor $`\varepsilon/(|g|+\varepsilon)`. For
the first coordinate the shortfall is approximately $`10^{-8}` per step, the same shortfall as in
PyTorch's `0.900000009999999`, and three steps accumulate three times as much.

These runs check the placement of epsilon along one trajectory. Binary64 makes its small effect
visible; with these parameter values, binary32 can hide it below one ULP.
{ref "fp32-soundness"}[The Float32 soundness page] separates the update equation from the format in
which it is evaluated, so that both sources of numerical behavior can be accounted for.

# Dispatch and Backend Selection

PyTorch routes each operation through its dispatcher. Device, dtype, layout, compilation state and
the available libraries determine the implementation: a CUDA matrix multiplication may use cuBLAS,
a convolution cuDNN, and attention one of several fused kernels.

TorchLean records the corresponding choice explicitly, as a device, an operation, a provider and an
accepted kernel capsule. Reports name the implementation selected for each operation, and a request
that no available capsule can serve fails instead of silently running on CPU. The model, parameter
layout, graph and tape stay the same while selected operations cross a native boundary.
{ref "backend-selection"}[Backend Selection] covers capsules, provider preference, local VJP
ownership and assurance policies, and {ref "gpu-and-cuda"}[GPU Execution] covers the native GPU
boundary.

## Inspecting Dispatch

For the four-input model, both systems can report how `linear` is dispatched. PyTorch derives a
dispatch key set from the tensors and the execution context:

```
>>> # Inspect CPU and CUDA dispatch keys, then count the
>>> # recorded linear registrations.
>>> torch._C._dispatch_key_set(torch.zeros(4))
DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
>>> torch._C._dispatch_key_set(torch.zeros(4, device='cuda'))
DispatchKeySet(CUDA, ADInplaceOrView, AutogradCUDA, AutocastCUDA)
>>> d = torch._C._dispatch_dump("aten::linear")
>>> len([l for l in d.splitlines() if ': registered at' in l])
15
```

The dump lists fifteen registrations for `aten::linear`, and the key set selects among them.
TorchLean plans against a backend profile before anything executes, and the plan is an ordinary
value that can be printed:

```lean (name := tpDispatch)
-- Ask each declared backend profile for a plan without
-- executing its kernels.
section
open Backend

/-- A CUDA request against a build that declares only CPU
availability. The model, the graph, and the parameters are
untouched. The policy is the only thing that changed. -/
def tpCudaOnCpuBuild : Profile :=
  { Profile.checkedCPU with
    name := "cuda_request_cpu_build"
    policy :=
      { Profile.checkedCPU.policy with
        device := cuda } }

#eval show IO Unit from do
  let l ← IO.ofExcept
    (IR.lowerForward
      (nn.Sequential.forward tpInit (α := Float))
      (nn.initialState tpInit))
  for p in [Profile.checkedCPU,
      Profile.libTorchCUDA, tpCudaOnCpuBuild] do
    match l.graph.plan p.policy p.availability
        p.implementations with
    | .ok plan =>
        let names := (plan.kernels.map
          (·.capsule.name)).toList.eraseDups
        IO.println s!"{p.name}: {names.length} capsules"
        for n in names do IO.println s!"  {n}"
    | .error e =>
        IO.println s!"{p.name}: rejected"
        IO.println s!"  {e}"

end
```

```leanOutput tpDispatch (whitespace := lax)
checked_cpu: 2 capsules
  reference.linear
  reference.relu
libtorch_cuda: 2 capsules
  libtorch.linear
  libtorch.relu
cuda_request_cpu_build: rejected
  no admissible kernel capsule for op linear on device cuda
```

The three profiles plan the same eight-node graph. The CPU profile selects two reference capsules,
and the CUDA profile selects LibTorch capsules for the same operations. The third profile requests
CUDA while declaring only CPU availability, so planning rejects it and names the unsupported
operation before any allocation or launch.

That failure comes from the runtime configuration, not from the graph: the graph's shapes are valid,
but the declared providers can't implement the requested operation on CUDA. Conversely, a
successful plan shows only that the graph fits the profile's declarations. This example doesn't
execute any kernel.

PyTorch also rejects incompatible device placement:

```
>>> # The layer retains CPU parameters while its input is
>>> # allocated on CUDA.
>>> torch.nn.Linear(4, 2)(torch.zeros(4, device='cuda'))
RuntimeError: Expected all tensors to be on the same device, but got mat1 is
on cuda:0, different from other tensors on cpu (when checking argument in
method wrapper_CUDA_addmm)
```

The difference is in when the decision is made and what determines it. In PyTorch the
implementation is a function of the ambient tensor state at the call (device, dtype, autocast mode
and grad mode), although dispatch inspection can expose parts of that choice in advance, as the key
sets above show. In TorchLean the plan is a function of one profile record, which can be named,
printed, compared with another profile and referred to in a proof. The record's `availability` field
is what the build declares, not a probe of the driver. Planning is a pure function of the profile
and the graph, so the same plan comes out on a machine without a GPU, and a host that can't honour
it fails at the capsule boundary instead of producing a different plan.
{ref "backend-selection"}[The backend planner page] describes that record and the limits of what a
plan controls.

# Graph Capture and Lowering

PyTorch provides FX, `torch.export`, AOTAutograd and compiler stacks such as `torch.compile`. Their
graphs support transformation and deployment within the PyTorch ecosystem.

TorchLean has two graph-facing layers with different purposes:

- `nn.Sequential` describes layer architectures with shapes in their types and lowers them to typed
  graphs and to the IR
- `IR.Graph`, a graph of registered operators, is the canonical operation DAG used for lower-level
  evaluation and verification.

An IR node is a graph input at a port, a constant at a port, or a registered operator
(`TorchLean.Op ins outs`, typed by its input and output ports) with references to the outputs it
reads, one per input port in a well-formed graph (`IR.Graph.WellFormed`). Parameter and constant
values are stored by node id in the payload (`IR.Payload`). `IR.Graph.eval` interprets a graph over
a scalar type: each registered operator by its rule (`Op.rule?`), and a custom operation by the
checked program that the payload holds for its node.

For the four-input MLP, the two systems' graphs differ in granularity. `torch.export` produces nine
nodes:

```
# Export the existing model and inspect how this graph
# represents its two affine layers.
# Python / PyTorch
exported = torch.export.export(net, (torch.zeros(4),))
for node in exported.graph_module.graph.nodes:
    print(f"  {node.op:15s} {node.target}")
```

```
placeholder     p_0_weight
placeholder     p_0_bias
placeholder     p_2_weight
placeholder     p_2_bias
placeholder     input
call_function   aten.linear.default
call_function   aten.relu.default
call_function   aten.linear.default
output          output
```

TorchLean's verification lowering produces eight:

```lean (name := tpNodes)
-- Node count and output node ids of the lowered graph
-- (not a timing measurement).
#eval (IR.lowerForward
    (nn.Sequential.forward tpInit (α := Float))
    (nn.initialState tpInit)).map fun l =>
  (l.graph.nodes.size, l.graph.outputs.map (·.node))
```
```leanOutput tpNodes
Except.ok (8, #[7])
```

`aten.linear.default` keeps each affine layer as one graph operation, whose execution depends on
later dispatch and compilation choices. TorchLean's graph also has one `linear` node per layer, and
its semantic equation, `W x + b` at every leading index, is what reasoning about the graph node by
node uses. Weights and biases are constant nodes where `torch.export` has placeholders, and the
graph lists its outputs where `torch.export` has an `output` node. The {ref "graphs-and-ir"}[graph
IR page] lists the node kinds. Neither count measures memory use or speed, which depend on how the
operations execute.

TorchLean calls the conversion to `IR.Graph` *verification lowering*. It lowers supported
initialized models and parameter payloads, and a successful lowering provably evaluates as the
typed graph the pass records (`IR.lowerForward_eq_ok`), but no theorem relates that graph to the
source model. Typed graph lowering is a separate path: it records a shape-indexed SSA graph whose
nodes store forward and differentiation functions, and separate theorems over proof-carrying nodes
and graphs establish derivative correctness. Neither path performs optimization, fusion, scheduling
or native code generation, so recording a typed graph isn't a `torch.compile`-style compilation.

# Checkpoints and Graph Import

PyTorch checkpoints are zip and pickle artifacts tied to Python, and TorchLean doesn't reimplement
that loader in Lean. Its Python module `torchlean.state` asks PyTorch for a module's `state_dict`
and writes each named tensor as plain JSON with the words of its elements.
`TorchLean.PyTorch.loadStateDict` then reads each requested tensor, word for word, into a statically
known shape.

Graph import is separate. The Python module `torchlean.export` captures a model with
`torch.export` or FX and writes it as a `torchlean.ir` artifact of registered operators with the
exact words of its constants. The module `torchlean.onnx` writes supported static ONNX models in
the same format with the exact words of their initializers, which it lists as the program's state.
Lean decodes and checks both with `TorchLean.IR.Artifact.ofJson` and
`TorchLean.IR.Artifact.load` and runs them with `IR.Program.eval`, and `TorchLean.IR.Imported`
turns such a program into an `nn.Layer` whose state is that list, which trains with
`Trainer.create` on the CPU and on CUDA (`docs/ONNX.md`). JAX programs enter the same IR through
`torchlean.jaxpr`, which lowers a captured jaxpr, and StableHLO modules from any framework through
`torchlean.stablehlo`, which reads MLIR text or bytecode; the {ref "stablehlo"}[StableHLO page]
covers that route.

Parsing checks the JSON schema and the requested tensor shapes, and graph checks validate node
references and shape contracts. These checks catch a malformed export, but a transposed square
weight matrix passes them; a value comparison can expose that error. Proving equivalence with the
source graph would require a refinement result for each operator and a link from graph semantics to
the deployed kernels. The {ref "pytorch-roundtrip"}[round trip page] runs the import and comparison
on a real checkpoint.

# Floating-Point Behavior

PyTorch's numerical behavior depends on dtype, device, library versions, compiler transformations
and reduction algorithms, and its numerical accuracy notes warn that mathematically identical
computations aren't guaranteed to be bitwise identical across batched, sliced, device or backend
paths. A batched matrix product and the product of one selected row show the effect:

```
# Compare a row computed as part of a batch with the same
# row computed on its own.
# Python / PyTorch
a, b = torch.randn(64, 128), torch.randn(128, 128)
full, sliced = a @ b, a[:1] @ b
print(torch.equal(full[:1], sliced))
print((full[:1] - sliced).abs().max().item())
print(full[0, 0].view(torch.int32).item() & 0xffffffff,
      sliced[0, 0].view(torch.int32).item() & 0xffffffff)
```

```
False
8.58306884765625e-06
3206383400 3206383430
```

`False` means that at least one entry differs, and the second line is the maximum absolute
difference across the row. The two integer words describe only the first entry, which need not
attain that maximum. The snippet fixes no random seed, so these numbers come from the recorded run.

On the recorded platform, the two mathematically equal products differ in binary32, and the first
entry differs by thirty ULPs, because blocking and reduction choices change the rounding. Other
platforms or inputs may give equal results. A claim about executed outputs may therefore have to
include the batching policy: grouping requests can change the numerical computation even when the
ideal function acts on each row independently.

TorchLean distinguishes several numerical semantics, so that each statement can say which one it
uses:

- real-valued specifications for ideal mathematics
- `NF`, a configurable rounded-real arithmetic
- `Rounded format`, the rounded-real specialization to the precision and gradual underflow of a
  binary format, without an upper exponent bound or IEEE special values
- FloatLib binary32, an executable bit-level binary32 model
- runtime CPU representations and LibTorch GPU tensors.

For batching, the library proves a property of the reference semantics. If a batched computation
applies the same function to each row independently, reading one row back out gives that row's own
result:

```lean (name := tpBatch)
-- Read the precise rowwise equation guaranteed for the pure
-- mapLeading construction.
open TorchLean.Tensor in
#check @unstack_mapLeading
```
```leanOutput tpBatch (whitespace := lax)
@unstack_mapLeading : ∀ {α : Type} [inst : Storage α] {batch : ℕ}
  {inShape outShape : Shape} (f : Tensor α inShape → Tensor α outShape)
  (xs : Tensor α (Shape.dim batch inShape)) (i : Fin batch),
  (mapLeading [batch] f xs).unstack i = f (xs.unstack i)
```

The statement is quantified over the element type, the batch length, the input and output shapes,
the function `f`, the batch tensor `xs` and the row index `i`. The left side applies `f` to every
row through `mapLeading` and then selects row `i`; the right side selects row `i` and applies `f`
once. Since `i : Fin batch`, the selected row exists. The independence hypothesis is built into the
construction: `mapLeading` processes each row with the same pure function and never consults the
other rows.

The theorem, in {src "TorchLean/Tensor/Operations.lean"}[`Operations.lean`], establishes batch
invariance for the reference semantics. Applying it to cuBLAS or another native kernel requires a
contract relating that kernel to the specification, and the theorem states exactly what such a
contract has to preserve.

Flocq's separation of formats from rounding operators {Informal.citep flocq2011}[] influenced the
generic layer, and the CompCert floating-point work {Informal.citep boldo2015}[] connects
floating-point semantics with compiled code. FloatLib supplies executable binary formats, binary32
among them. The {ref "floats"}[floating-point chapter] develops these layers from examples and
connects them to the runtime.

# Verification Artifacts

For this MLP, TorchLean exposes a chain of objects between the model and a verification claim:

```
shape-typed model
  -> initialized parameter layout
  -> runtime tape and trained payload
  -> canonical operation graph
  -> exact or rounded arithmetic
  -> bound or certificate
  -> theorem with named assumptions
```

Each arrow is an interface that can be tested, checked or proved separately, as far as coverage
allows. Training can stay in PyTorch while TorchLean checks a supported exported artifact, or run in
TorchLean while selected operations use PyTorch kernels. Either way, a claim about the executed
model has to identify the imported weights, the graph semantics and the kernel contracts.

# References

The comparison uses the system described in {Informal.citet pytorch2019}[], and the reverse-mode
machinery both libraries implement is surveyed in
{Informal.citet baydin2018}[]. For floating-point design, the references are
{Informal.citet flocq2011}[] and {Informal.citet boldo2015}[]. The transcripts above follow these
PyTorch documentation pages:

- [`nn.Module`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [`nn.Embedding`](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
- [`torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [`torch.export`](https://docs.pytorch.org/docs/stable/export.html)
- [numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

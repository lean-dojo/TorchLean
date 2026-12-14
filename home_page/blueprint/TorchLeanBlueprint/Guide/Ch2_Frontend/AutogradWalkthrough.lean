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
import TorchLean.NN.Op.Pointwise.Everywhere
import TorchLean.NN.Op.Pointwise.Domain
import TorchLean.NN.Op.Pointwise.Binary
import TorchLean.NN.Op.Pointwise.ForwardMode
import TorchLean.NN.FDeriv
import TorchLean.NN.Gradients.Linear
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open TorchLean (Ops)
open Tape
open Tape.AdjointOp (mlp)
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: reverse-mode differentiation worked through small examples. -/

#doc (Manual) "Differentiation" =>
%%%
tag := "autograd-walkthrough"
file := "Differentiation"
%%%

Let $`f:\mathbb R^n\to\mathbb R^m` be differentiable at $`x`, with derivative
$`Df(x)\in\mathbb R^{m\times n}`. Automatic differentiation evaluates two linear maps of this
derivative without forming the matrix. The Jacobian-vector product (JVP) and the vector-Jacobian
product (VJP) are

$$`\operatorname{JVP}_f(x,v)=Df(x)\,v,\qquad \operatorname{VJP}_f(x,w)=Df(x)^{\mathsf T}w,`

with a tangent $`v\in\mathbb R^n` and a cotangent $`w\in\mathbb R^m`. Forward mode computes the
JVP alongside $`f(x)`. Reverse mode records the evaluation of $`f(x)` and then computes the VJP.
For a scalar function ($`m=1`) the gradient is $`\nabla f(x)=\operatorname{VJP}_f(x,1)`, and the
Hessian-vector product $`H_f(x)v` is the JVP of $`\nabla f` along $`v`. The chain rule
$`D(g\circ f)(x)=Dg(f(x))\,Df(x)` makes both maps compositional:

$$`
\operatorname{JVP}_{g\circ f}(x,v)=\operatorname{JVP}_g\bigl(f(x),\operatorname{JVP}_f(x,v)\bigr),
\qquad
\operatorname{VJP}_{g\circ f}(x,w)=\operatorname{VJP}_f\bigl(x,\operatorname{VJP}_g(f(x),w)\bigr).
`

TorchLean represents a differentiable function as an `autograd.TensorFunction σ τ`, a program from
shape `σ` to shape `τ` written against the operation interface `Ops`. The function transforms
`autograd.grad`, `autograd.vjp`, `autograd.jacfwd`, `autograd.jacrev` and `autograd.hessian` take
such a program and a point. The model transforms `autograd.Model.grad`, `vjp`, `jvp`, `hvp` and
`jacrev` differentiate a model with respect to its parameters and its input. Each transform lowers
the program once to a typed graph and runs a checked forward-mode or reverse-mode pass on it, and
the Hessian transforms run the reverse pass over dual numbers. The derivative comes back as a
value, with its shape in its type.

The proofs follow the same structure. Each local rule satisfies an adjointness law between its
forward-mode and reverse-mode maps, `AdjointOp.compose` shows that composition preserves the law,
and {ref "autograd-proofs"}[Autograd Proofs] identifies the executed reverse sweep with the adjoint
of Mathlib's Fréchet derivative. This page works through the API on small inputs whose derivatives
can be computed by hand. Most tensor examples are evaluated at

$$`x=(0.5,\,-1.2).`

# Runnable Examples

Two executables exercise the transforms from the command line:

```terminal
# Differentiate a tensor function and a model loss.
scripts/lake.sh exe torchlean quickstart_autograd
```

```terminal +output
== Differentiate a tensor function ==
mean(x^2) = 4.666667
d/dx       = [0.666667, 1.333333, 2.000000]

== Differentiate a model loss ==
loss     = 0.769887
gradient = [[1, 2]: [[-0.877432, 1.754865]], [1]: [-1.754865]]
```

and

```terminal
# Directional derivatives and curvature, without an
# optimizer update.
scripts/lake.sh exe torchlean autograd_transforms
```

```terminal +output
Jacobian of x^2: [[1.000000, 0.000000], [0.000000, -2.400000]]
Hessian of mean(x^2): [[1.000000, 0.000000], [0.000000, 1.000000]]
loss directional derivative = 0.011629
loss Hessian-vector product = [[3, 2]: [[0.010000, -0.024000],
  [0.010000, -0.024000], [0.010000, -0.024000]], [3]: [0.020000, 0.020000, 0.020000]]
state gradient after detaching the model output = [[3, 2]: [[0.000000, 0.000000],
  [0.000000, 0.000000], [0.000000, 0.000000]], [3]: [0.000000, 0.000000, 0.000000]]
mixed input derivative of tanh at zero: [0.000000, 0.000000] (expected [0, 0])
third input derivative along [1, 0]: [-2.000000, 0.000000] (expected [-2, 0])
```

Their sources are {src "TorchLeanExamples/Quickstart/Autograd.lean"}[`Autograd.lean`]
and {src "TorchLeanExamples/DeepDives/AutogradTransforms.lean"}[`AutogradTransforms.lean`].

The first transcript uses $`x=(1,2,3)`: `mean(x^2) = 4.666667` is $`(1+4+9)/3`, and the gradient is
$`2x/3`. Its model result depends on the weights drawn by `nn.build 0 (nn.linear 2 1)`, so it can't
be reproduced by hand without them. The model calculations below set every parameter to a stated
constant instead.

In the second transcript the Jacobian of the elementwise square has one row per output, and
$`\operatorname{diag}(2x_0,2x_1)` at $`x=(0.5,-1.2)` gives the two diagonal entries. The Hessian
belongs to a different function, the scalar mean of the squares, whose gradient is $`x` and whose
Hessian is therefore the identity. The zero pack is the gradient of a loss whose model output is
detached. Its forward loss is unchanged, and only the derivative along the model output is removed.

The last two lines differentiate a model with respect to its input. The model applies $`\tanh`
to each coordinate independently, so its mixed derivative in the two coordinate directions is zero,
and the third derivative along the first coordinate is $`\tanh'''(0)=-2`.
`autograd.Model.derivative` takes one tensor of directions, whose leading axis is the derivative
order, so two directions of shape `[2]` form a tensor of shape `[2, 2]`.

The affine model in this transcript starts from seeded random parameters, while `agState` below
fixes every parameter to `0.1`. That is why the transcript's directional derivative is `0.011629`
and the later fixed-parameter calculation gives `-0.004200`.

# Differentiable Programs

The transforms don't differentiate a function `Tensor α σ → Tensor α τ`:

```lean (name := agFnType)
#check @autograd.TensorFunction
```

```leanOutput agFnType (whitespace := lax)
autograd.TensorFunction : Shape → Shape → Type 1
```

The declaration is an abbreviation:

```
-- Scalar and interpreter choices remain arguments of the
-- program.
abbrev TensorFunction (σ τ : Shape) :=
  ∀ {α : Type}, [TorchLean.Storage α] → [Context α] → {m : Type → Type} → [Monad m] →
      [TorchLean.Ops (m := m) (α := α)] →
      TorchLean.Ops.Ref (m := m) (α := α) σ →
      m (TorchLean.Ops.Ref (m := m) (α := α) τ)
```

Each binder separates the program from one part of its execution.

- `{α : Type}` with `[Storage α]` and `[Context α]` abstracts the scalar type. The same program
  runs at `Float`, at software binary32, and at `ℝ` in proofs.
- `{m : Type → Type}` with `[Monad m]` abstracts how operations are executed or recorded: on an
  eager tape, into a typed graph, or by a pure interpreter.
- `[Ops (m := m) (α := α)]` is the operation interface. `Ops.apply` runs or records a registered
  operator (`Op.add`, `Op.matmul`, `Op.relu`, `Op.detach` and the others) at a scalar with the
  capability the operator needs. An interpreter may refuse an operator it doesn't implement: the
  typed graph refuses one without a forward-mode rule (`Op.Rule.jvp?`).
- `Ops.Ref … σ` is a handle whose shape is in its type, not a tensor. The program passes handles
  between operations and cannot read their values. The one exception is `Ops.observe`, which reads
  a scalar for eager control flow. The typed graph builder that the transforms use rejects it, with
  the error `autograd: input-dependent scalar control requires an eager tape`.

This is a typed tagless-final encoding {Informal.citep kiselyov2012}[]: the program is written
against an abstract interpreter, and `autograd.grad` differentiates it by running it in a
graph-building interpreter, not by inspecting Lean syntax. JAX also makes differentiation a
transformation of functions instead of a method on tensors {Informal.citep jax2018}[]. JAX obtains
the program by tracing a Python function into a jaxpr. In TorchLean the polymorphism is in the
type, and Lean's elaborator instantiates it.

Because a `TensorFunction` quantifies over `α`, it lives in `Type 1`, so it can't be stored in an
`IO` reference or returned from `IO` without care. For the transforms, data-dependent control flow
has to be expressed as an operation (a `clamp`, a mask, a `max`) instead of an `if` on an
intermediate value. That restriction is what lets the same text be differentiated, proved about
and executed at several scalar types.

The transforms take the program at the scalar they run, `Program α [σ] τ`, and `autograd.hessian`
takes it at dual scalars, `Program (Dual α) [σ] []`. A `TensorFunction` is passed as it is and
instantiated there. A program that records a tensor of one fixed scalar type with `Ops.const` is
accepted at that type only.

The shape indices also say which handle each operation returns. In `agSumSq` below, the input
handle has shape `[2]`, squaring preserves it, and the reduction returns shape `[]`, which denotes
a single scalar (not an empty tensor). Since the body never extracts a host array, the recorder
keeps the dependence of the scalar result on both input coordinates. Computing with host arithmetic
on extracted numbers would leave the recorded graph, and the derivative would be lost unless the
new operation came with its own derivative rule.

# Gradients

Take

$$`f(x_0,x_1)=\frac{x_0^2+x_1^2}{2},`

which in TorchLean is a two-line `do` block, and differentiate it:

```lean (name := agGrad)
def agX : Tensor Float [2] := [0.5, -1.2]

def agSumSq : autograd.TensorFunction [2] [] := fun x => do
  let squared ← nn.functional.square x
  nn.functional.mean squared

#eval show IO Unit from do
  let (gradient, value) ←
    autograd.grad agSumSq agX (value := true)
  IO.println s!"value    = {value}"
  IO.println s!"gradient = {reprStr gradient}"
```

```leanOutput agGrad (whitespace := lax)
value    = 0.845000
gradient = [0.500000, -1.200000]
```

By hand, $`f(x)=(0.25+1.44)/2=0.845` and $`\nabla f(x)=x=(0.5,-1.2)`. Replacing `mean` with `sum`
leaves the square rule unchanged and doubles the gradient.

The signature explains `(value := true)`:

```lean (name := agGradSig)
#check @autograd.grad
```

```leanOutput agGradSig (whitespace := lax)
@autograd.grad : {σ : Shape} →
  {α : Type} →
    [inst : Storage α] →
      [inst_1 : Context α] →
        Program α [σ] [] [] Unit →
          Tensor α σ →
            (value : optParam Bool false) →
              IO
                (match value with
                | false => Tensor α σ
                | true => Tensor α σ × Tensor α [])
```

The return type is computed from `value`. With the default `false` the result is the input-shaped
gradient. With `true` it is the pair of that gradient and the scalar forward value (the primal),
both from one evaluation, in the order `(gradient, value)`. The `IO` in the result lets the
transform build and run its graph and report failures. The tensor it returns is an ordinary value,
not a mutable gradient buffer. The polymorphic signature also doesn't promise that every
interpreter implements every operator: the selected interpreter must support the operations the
function calls.

## Comparison With PyTorch

The same computation in PyTorch prints a different second gradient component. The difference comes
from the input dtype, not from differentiation:

```
# PyTorch's default dtype is float32.
import torch
x = torch.tensor([0.5, -1.2], requires_grad=True)
y = (x ** 2).mean()
(g,) = torch.autograd.grad(y, x)
print("%.6f" % y.item(), g.tolist())
```

```
0.845000 [0.5, -1.2000000476837158]
```

`torch.tensor([0.5, -1.2])` is float32, and `-1.2` has no finite binary expansion, so the stored
value is `-1.2000000476837158`. TorchLean's `Float` is binary64, where the same literal rounds to a
value that prints as `-1.200000`. Both libraries differentiate correctly, at slightly different
points {Informal.citep goldberg1991}[]. {ref "floats"}[Floating-Point Semantics] treats these
representation effects in general, and {ref "tensors-shapes"}[Tensors] states which scalar
contract each entry point uses.

A numerical comparison should therefore align the input dtype first. Printing six digits hides the
difference in this example, and printing all digits shows it. A tolerance comparison asks whether
two results are close enough for a stated purpose, and a bitwise comparison asks whether their
representations agree. Both are useful, and they answer different questions even before a
reduction order or a GPU kernel is involved.

# Vector-Jacobian Products

For $`f:\mathbb R^n\to\mathbb R^m` with Jacobian $`J_f(x)\in\mathbb R^{m\times n}`, reverse mode
takes an output cotangent $`\bar y\in\mathbb R^m` and returns

$$`\bar x=J_f(x)^{\mathsf T}\bar y.`

Equivalently, $`\bar x` is the gradient of the scalar $`\langle\bar y,f(x)\rangle` with
$`\bar y` held fixed. The Jacobian is never formed, and one reverse pass costs a small constant
multiple of one forward evaluation, independent of $`n` {Informal.citep baydin2018}[]. This is why
reverse mode is the standard way to compute gradients of a scalar loss with respect to many
parameters.

Take the elementwise square

$$`g(x_0,x_1)=(x_0^2,x_1^2),
\qquad
J_g(x)=\begin{bmatrix}2x_0&0\\0&2x_1\end{bmatrix},`

and pull back two cotangents:

```lean (name := agVjp)
def agSquare : autograd.TensorFunction [2] [2] := fun x =>
  nn.functional.square x

#eval show IO Unit from do
  let ones : Tensor Float [2] := [1.0, 1.0]
  let tilted : Tensor Float [2] := [1.0, 10.0]
  let dx1 ← autograd.vjp agSquare agX ones
  let dx2 ← autograd.vjp agSquare agX tilted
  IO.println s!"seed (1, 1)  -> {reprStr dx1}"
  IO.println s!"seed (1, 10) -> {reprStr dx2}"
```

```leanOutput agVjp (whitespace := lax)
seed (1, 1)  -> [1.000000, -2.400000]
seed (1, 10) -> [1.000000, -24.000000]
```

$`J_g(x)^{\mathsf T}(1,1)=(2\cdot0.5,\,2\cdot(-1.2))=(1,-2.4)`. Scaling the second component of the
cotangent by ten scales the second component of the result by ten, since $`J_g(x)` is diagonal.
PyTorch reports the same two vectors from `torch.autograd.grad(out, x, grad_outputs=seed)`.

`autograd.vjp` takes the cotangent as an argument of the output shape:

```lean (name := agVjpSig)
#check @autograd.vjp
```

```leanOutput agVjpSig (whitespace := lax)
@autograd.vjp : {σ τ : Shape} →
  {α : Type} →
    [inst : Storage α] → [inst_1 : Context α] → Program α [σ] τ [] Unit →
      Tensor α σ → Tensor α τ → IO (Tensor α σ)
```

The input, the cotangent and the result have types `Tensor α σ`, `Tensor α τ` and `Tensor α σ`, so
a cotangent of the wrong shape is a type error, not a runtime broadcast.

A gradient is the special case of a scalar output with cotangent one. The cotangent is part of the
definition of a VJP: over the reals a zero cotangent gives a zero result even where $`f` is
sensitive to its inputs. In floating point, rules evaluated at singular or nonfinite values need
more care, since an intermediate such as `0 * Inf` produces NaN. An output-shaped cotangent is
also all the reverse pass needs: it combines the cotangent with the local rules without allocating
a matrix with one entry per input/output pair.

# Jacobians and Signed Zeros

When the whole Jacobian is needed, TorchLean computes it in either mode:

- `jacfwd` runs one forward-mode pass per input coordinate.
- `jacrev` runs one reverse-mode pass per output coordinate.

Both lower the program once and return a tensor whose output axes come first, followed by the
input axes.

```lean (name := agJac)
#eval show IO Unit from do
  let forward ← autograd.jacfwd agSquare agX
  let reverse ← autograd.jacrev agSquare agX
  IO.println s!"jacfwd {forward}"
  IO.println s!"jacrev {reverse}"
```

```leanOutput agJac (whitespace := lax)
jacfwd [[1.000000, 0.000000], [-0.000000, -2.400000]]
jacrev [[1.000000, 0.000000], [0.000000, -2.400000]]
```

Both compute $`\operatorname{diag}(1,-2.4)` as a `Tensor Float [2, 2]`. For inputs and outputs of
higher rank the concatenated shape keeps all their axes.

The off-diagonal entry `-0.000000` at $`(1,0)` in the forward-mode result is a negative zero.
Forward mode computes it as $`2x_1\cdot 0 = 2\cdot(-1.2)\cdot 0`, which is $`-0` in IEEE 754
arithmetic. Reverse mode forms the same product at the transposed entry $`(0,1)`, where
accumulation can add it to an initial $`+0`, and $`(+0)+(-0)=+0` under round-to-nearest.
PyTorch's `jacfwd` has the same negative zero at $`(1,0)`, and its `jacrev` keeps the $`-0`
product at $`(0,1)`:

```
jacfwd = [[1.0, 0.0], [-0.0, -2.4000000953674316]]
jacrev = [[1.0, -0.0], [0.0, -2.4000000953674316]]
```

IEEE equality treats `-0.0` and `0.0` as equal, but their bit patterns differ, and operations such
as reciprocal and copy-sign distinguish them. Over the reals the Jacobian has no signed zeros.
{ref "floats"}[Floating-Point Semantics] explains why numerical equality and bitwise equality have
to be reported separately.

The choice between the modes depends on the shape of the function. Forward mode costs one pass per
input coordinate and reverse mode one pass per output coordinate, so `jacrev` suits many inputs and
few outputs, and `jacfwd` suits few inputs and many outputs. Either way the cheaper mode takes
$`\min(n,m)` passes and stores $`nm` entries.

Often the full Jacobian isn't needed at all. For a function from an image to ten class scores, the
Jacobian holds ten image-sized arrays. If the next computation needs only a weighted sum of the
scores, one VJP computes exactly that combination. Training on a scalar loss needs only the VJP
with cotangent one, that is, the gradient.

# Gradients as Values

In PyTorch's usual training loop, gradients are stored on tensors. Two backward calls without
clearing that storage show how it accumulates:

```
# Two backward passes into the same leaf gradient buffer.
xa = torch.tensor([0.5, -1.2], requires_grad=True)
(xa ** 2).mean().backward()
print("after one backward :", xa.grad.tolist())
(xa ** 2).mean().backward()
print("after two backwards:", xa.grad.tolist())
xa.grad = None
(xa ** 2).mean().backward()
print("after zeroing      :", xa.grad.tolist())
```

```
after one backward : [0.5, -1.2000000476837158]
after two backwards: [1.0, -2.4000000953674316]
after zeroing      : [0.5, -1.2000000476837158]
```

The second backward call adds to the first result because `.grad` is a mutable buffer that
`backward` accumulates into. PyTorch does this deliberately: it is how gradients are accumulated
over microbatches, and how a parameter shared between two subgraphs collects both contributions
{Informal.citep pytorch2019}[]. It is also behind a familiar training error, a forgotten
`optimizer.zero_grad()`, which raises no error and trains with the wrong gradient.

TorchLean's transforms return the derivative as a value. There is no `.grad` field to clear, and
repeating the query above returns the same result instead of adding to a retained gradient.
(Stochastic programs also need the same random state for two queries to agree.) Accumulating over
microbatches means adding the returned gradient packs explicitly.

Lean values are immutable and their sharing is managed by reference counting
{Informal.citep immutablebeans2019}[], so a returned pack can be updated in place when it is not
shared. The actual allocation cost depends on the operations that build and consume the pack.
{ref "runtime-autograd"}[Runtime and Autograd] shows the tape underneath, where contributions from
several consumers of one value are added within one reverse pass, as PyTorch adds them.

# Model VJPs

Take the affine model

$$`y=Wx+b,\qquad W\in\mathbb R^{3\times2},\ b\in\mathbb R^3,`

with every entry of $`W` and $`b` set to $`0.1`, so that the forward value and all three parts of
the pullback can be computed by hand. For an output cotangent $`\bar y`,

$$`
\bar W=\bar y\,x^{\mathsf T},
\qquad
\bar b=\bar y,
\qquad
\bar x=W^{\mathsf T}\bar y.
`

With $`\bar y=(1,1,1)`, every row of $`\bar W` equals $`x=(0.5,-1.2)`, every component of
$`\bar b` is one, and $`\bar x=(0.3,0.3)` because each column of $`W` sums to $`0.3`. One reverse
pass computes all three:

```lean (name := agModelVjp)
def agModel : nn.Sequential [2] [3] :=
  nn.build 0 (nn.linear 2 3)

/-- Every weight and bias pinned to `0.1`, so the numbers
below can be checked by hand. -/
def agState : autograd.Model.State agModel Float :=
  .fill 0.1

def agIn : Tensor Float [2] := [0.5, -1.2]

#eval show IO Unit from do
  let ones : Tensor Float [3] := [1.0, 1.0, 1.0]
  let (stateGrad, inputGrad) ←
    autograd.Model.vjp agModel agState agIn ones
  IO.println s!"state gradient = {reprStr stateGrad}"
  IO.println s!"input gradient = {reprStr inputGrad}"
```

```leanOutput agModelVjp (whitespace := lax)
state gradient = [[3, 2]: [[0.500000, -1.200000],
  [0.500000, -1.200000], [0.500000, -1.200000]],
  [3]: [1.000000, 1.000000, 1.000000]]
input gradient = [0.300000, 0.300000]
```

PyTorch's `torch.autograd.grad(out, [lin.weight, lin.bias, xi], grad_outputs=torch.ones(3))`
returns the same three tensors.

The printed shape tags follow the return type:

```lean (name := agModelVjpSig)
#check @autograd.Model.vjp
```

```leanOutput agModelVjpSig (whitespace := lax)
@autograd.Model.vjp : {σ τ : Shape} →
  (model : nn.Sequential σ τ) →
  {α : Type} → [inst : Storage α] → [Context α] →
  autograd.Model.State model α → Tensor α σ →
  Tensor α τ → optParam nn.Mode nn.Mode.eval →
  IO (autograd.Model.State model α × Tensor α σ)
```

The state gradient has type `autograd.Model.State model α`, the type of the parameters themselves.
That type fixes the ordered list of parameter shapes, so it rules out a gradient of the wrong
shape, though not a swap between two parameters of equal shape. The state gradient and the input
gradient come from the same reverse pass.

For a model with persistent state, `State` can also hold buffers. The model transforms compute
derivatives for every state entry, and the optimizer's trainability mask separately decides which
entries are updated.

# Loss Gradients

A loss determines the output cotangent. Write the model output as $`\widehat y=F_\theta(x)` and the
target as $`y`, with the same shape. With $`J_{F_\theta}^{\theta}(x)` the Jacobian of the output
with respect to the parameters $`\theta`, the chain rule gives

$$`
\nabla_\theta L
=
J_{F_\theta}^{\theta}(x)^{\mathsf T}\,
\nabla_{\widehat y}L(\widehat y,y).
`

With all parameters at $`0.1` and $`x=(0.5,-1.2)`, each of the three output components is
$`0.1\cdot0.5+0.1\cdot(-1.2)+0.1=0.03`. Against the target $`(0.7,0.1,-0.5)` the residuals are
$`(-0.67,-0.07,0.53)`, so the mean squared error is

$$`\frac{0.4489+0.0049+0.2809}{3}=0.2449,`

and its output gradient is
$`\tfrac23(\widehat y-y)=(-0.446\overline6,\,-0.046\overline6,\,0.353\overline3)`:

```lean (name := agModelGrad)
def agTarget : Tensor Float [3] := [0.7, 0.1, -0.5]

def agMse : autograd.Model.Loss [3] (.value [3]) :=
  autograd.Model.Loss.mse

#eval show IO Unit from do
  let (gradient, lossValue) ←
    autograd.Model.grad agModel agMse agState agIn agTarget
      (value := true)
  IO.println s!"loss     = {lossValue}"
  IO.println s!"gradient = {reprStr gradient}"
```

```leanOutput agModelGrad (whitespace := lax)
loss     = 0.244900
gradient = [[3, 2]: [[-0.223333, 0.536000],
  [-0.023333, 0.056000], [0.176667, -0.424000]],
  [3]: [-0.446667, -0.046667, 0.353333]]
```

PyTorch's `mse_loss` with `torch.autograd.grad` returns `0.244900` and the same two arrays.

The bias gradient equals the output gradient, and each weight row is the corresponding bias
gradient times $`x`, for example $`-0.446\overline6\cdot0.5=-0.223\overline3` and
$`-0.446\overline6\cdot(-1.2)=0.536`. This is $`\bar W=\bar y\,x^{\mathsf T}` again, with
$`\bar y` now supplied by the loss.

## The Outer-Product Rule

The same rule gives the gradient of the last layer of a two-layer ReLU network. Write
$`a_1=\operatorname{ReLU}(W_1x+b_1)` for the hidden activation and $`y=W_2a_1+b_2` for the output.
With respect to $`W_2`, the activation $`a_1` is a constant input to the last layer, so
$`\bar W_2=\bar y\,a_1^{\mathsf T}`.

{src "TorchLean/NN/Gradients/Linear.lean"}[`Linear.lean`] states this rule for the derivative
specification of a linear layer, with the layer input in the role of $`a_1`:

```lean (name := agFDeriv)
-- A statement about the specification over ℝ, independent
-- of any floating-point run.
#check @Linear.batchBackwardWeight_scalar_apply
```

```leanOutput agFDeriv (whitespace := lax)
@Linear.batchBackwardWeight_scalar_apply :
  ∀ {inDim outDim : ℕ} (x : Tensor ℝ [inDim])
    (δ : Tensor ℝ [outDim]) (i : Fin outDim) (j : Fin inDim),
  (Linear.batchBackwardWeight [] x δ).get2 i j = δ.getScalar i * x.getScalar j
```

Entry $`(i,j)` of the weight gradient is $`\delta_i x_j`, so with $`\delta=\bar y` and $`x=a_1`
it is $`\bar W_2=\bar y\,a_1^{\mathsf T}`. This theorem is an identity about the specification
and says nothing about derivatives by itself. The derivative theorems use Mathlib's Fréchet
derivative and adjoint {Informal.citep mathlib2020}[]. `Tape.AdjointOp.mlp_backward_eq_fderiv`,
shown below, proves that the specification's backward pass of a two-layer ReLU network is the
adjoint of its derivative. `Tape.Graph.backwardDenseAll_eq_fderiv` proves the same identity for the
executed backward sweep of a lowered `Tape.Graph` over `ℝ`, at an input where the graph's nodes
are differentiable (`GraphData.FDerivCorrectAt`).

The runtime printed `-0.223333` for one input in binary64, and the theorem establishes the
outer-product formula for all inputs over `ℝ`. Relating a floating-point run to the real-valued
statement takes a separate rounding argument, developed in {ref "fp32-soundness"}[Float32
Soundness].

# ReLU at Zero

ReLU is not differentiable at zero, and an autograd system still has to return a value there.
TorchLean returns zero:

```lean (name := agKink)
-- The middle input sits on the kink.
def agRelu : autograd.TensorFunction [3] [3] := fun x =>
  Ops.apply .relu (x, ())

#eval show IO Unit from do
  let z : Tensor Float [3] := [-1.0, 0.0, 1.0]
  let seed : Tensor Float [3] := [1.0, 1.0, 1.0]
  let dz ← autograd.vjp agRelu z seed
  IO.println s!"relu vjp at (-1, 0, 1) = {reprStr dz}"
```

```leanOutput agKink (whitespace := lax)
relu vjp at (-1, 0, 1) = [0.000000, 0.000000, 1.000000]
```

PyTorch prints `[0.0, 0.0, 1.0]` for the same input, so the two libraries use the same convention.
Any value in $`[0,1]` is an element of the Clarke subdifferential at the kink. Bolte and Pauwels'
conservative fields {Informal.citep bolte2020}[] justify treating such a selection as a generalized
derivative, with convergence results for nonsmooth training under stated hypotheses. These results
are not an unconditional guarantee for arbitrary selections.

The theorem for the two-layer network states its smoothness requirement as a hypothesis:

```lean (name := agKinkThm)
#check @Tape.AdjointOp.mlp_backward_eq_fderiv
```

```leanOutput agKinkThm (whitespace := lax)
@AdjointOp.mlp_backward_eq_fderiv : ∀ {inDim hidDim outDim : ℕ}
  (l1 : Linear ℝ inDim hidDim)
  (l2 : Linear ℝ hidDim outDim) (x : Tensor ℝ [inDim]),
  (∀ (i : Fin hidDim),
      have W1 := (Tensor.matrixEquiv ℝ hidDim inDim) l1.weight;
      have b1 := l1.bias.vectorToVec;
      (Vec.affine W1 b1 x.vectorToVec).ofLp i ≠ 0) →
    ∀ (δ : Tensor ℝ [outDim]),
      ((mlp l1 l2).op.backward x δ).vectorToVec =
        (ContinuousLinearMap.adjoint (fderiv ℝ (Vec.mlp l1 l2) x.vectorToVec))
          δ.vectorToVec
```

The hypothesis requires every hidden pre-activation $`(W_1x+b_1)_i` to be nonzero. The backward
pass multiplies the cotangent by the ReLU derivative, so the theorem is stated only where that
derivative exists. A theorem covering the kink would have to say which generalized derivative it
describes.

In the three-entry example, the negative input gets zero because ReLU is locally constant there,
and the positive input gets one because ReLU is locally the identity. The middle zero is the
selected value at the boundary. A central finite difference at that point averages the two sides
and reports $`\tfrac12`, so a gradient check at a nonsmooth point has to account for the selection
before treating a mismatch as an implementation error.

# Local Rules and Reverse Accumulation

At runtime each primitive contributes a forward value, references to its parents and a local VJP
rule. The reverse pass seeds the output, applies the local rules in reverse topological order, and
adds the cotangents wherever several paths meet. For

$$`z=\tfrac12\!\left(x^2+x^2\right),`

each of the two paths contributes $`x`, so the gradient is $`2x`:

```lean (name := agAccum)
-- Both square nodes read x, so their cotangents are added
-- at that shared input.
def agTwice : autograd.TensorFunction [2] [] := fun x => do
  let a ← nn.functional.square x
  let b ← nn.functional.square x
  let s ← Ops.apply .add (a, b, ())
  nn.functional.mean s

#eval show IO Unit from do
  let g ← autograd.grad agTwice agX
  IO.println s!"grad of mean(x^2 + x^2) = {reprStr g}"
```

```leanOutput agAccum (whitespace := lax)
grad of mean(x^2 + x^2) = [1.000000, -2.400000]
```

This is twice the single-path result `[0.500000, -1.200000]`. A reverse pass that overwrote one
contribution instead of adding would print the single-path result here, even with every local rule
correct. This accumulation happens within one reverse pass whenever a value has several consumers.
It is a different mechanism from accumulating across backward calls, as PyTorch's `.grad` buffers
do.

The proofs follow the same split into local rules and a global traversal. The property each local
rule must satisfy is adjointness of its forward-mode and reverse-mode maps:

```lean (name := agVjpCorrect)
-- The first function is the selected JVP, the second the
-- selected VJP.
#check @Tape.IsAdjointPair
```

```leanOutput agVjpCorrect (whitespace := lax)
@IsAdjointPair : {α : Type} →
  [inst : Storage α] → [CommSemiring α] → {σ τ : Shape} →
  (Tensor α σ → Tensor α σ → Tensor α τ) →
  (Tensor α σ → Tensor α τ → Tensor α σ) → Prop
```

The scalars form a commutative semiring, and the rules below take `α := ℝ`. Unfolded, the
definition says

$$`
\bigl\langle \operatorname{JVP}(x,dx),\,\delta\bigr\rangle
=
\bigl\langle dx,\,\operatorname{VJP}(x,\delta)\bigr\rangle
\quad\text{for all }x,\ dx,\ \delta,
`

where $`\langle\cdot,\cdot\rangle` is the tensor dot product. Identifying the selected JVP with
the analytic derivative is a separate result. Once it is established, this is the
Jacobian-transpose law $`\langle J\,dx,\delta\rangle=\langle dx,J^{\mathsf T}\delta\rangle`. We
state correctness as adjointness rather than as "the VJP equals the analytic Jacobian transpose"
for three reasons: it is provable by algebra for elementwise rules, it is the property that
composes along the reverse pass, and it makes sense for rules whose local derivative is a selected
mask rather than a classical derivative {Informal.citep pearlmutter2008}[].

`Tape.AdjointOp` bundles the forward map, the reverse rule, the forward-mode rule and the proof:

```lean (name := agOpSpec)
#check @Tape.AdjointOp
```

```leanOutput agOpSpec (whitespace := lax)
AdjointOp : (α : Type) → [Storage α] → [CommSemiring α] →
  Shape → Shape → Type
```

The operators of the operator table carry the same identity for the rules the runtimes execute.
The `algebraic` certificate of `Op.square`, registered with `op_cert`, states that the forward-mode
map `jvp?` of its rule in `Op.rule?` and its backward rule are adjoint at every shape:

```lean (name := agSquareCorrect)
#check @Op.square_jvp_adjoint
```

```leanOutput agSquareCorrect (whitespace := lax)
@Op.square_jvp_adjoint : ∀ {s : Shape} (x dx δ : Tensor ℝ s),
  let rule := Op.square.rule?.get ⋯;
  Tensor.dotProduct (rule.jvp?.get ⋯ (x, ()) (dx, ())).1 δ =
    dx.dotProduct (rule.backward (x, ()) (δ, ())).1
```

It specializes to the shape of this example:

```lean (name := agAdjointThm)
/-- Adjointness for `square`, at the shape we use. -/
theorem agSquareAdjoint (x dx delta : Tensor ℝ [2]) :
    let rule :=
      (Op.square (s := [2])).rule? (α := ℝ) |>.get rfl
    Tensor.dotProduct
        ((rule.jvp?.get rfl) (x, ()) (dx, ())).1 delta =
      Tensor.dotProduct dx
        (rule.backward (x, ()) (delta, ())).1 :=
  Op.square_jvp_adjoint x dx delta
```

The reverse-mode chain rule is a function on these bundles:

```lean (name := agCompose)
-- The intermediate shape τ is the first output and the
-- second input.
#check @AdjointOp.compose
```

```leanOutput agCompose (whitespace := lax)
@AdjointOp.compose : {α : Type} →
  [inst : Storage α] → [inst_1 : CommSemiring α] → {σ τ υ : Shape} →
  AdjointOp α σ τ → AdjointOp α τ υ →
  AdjointOp α σ υ
```

Composing two certified operations gives a certified operation, with no new proof obligation:

```lean (name := agChain)
/-- A linear layer followed by ReLU, carrying its own
proof. -/
noncomputable def agLinearRelu (layer : Linear ℝ 2 2) :
    Tape.AdjointOp ℝ [2] [2] :=
  (AdjointOp.linear layer).compose
    (AdjointOp.relu (α := ℝ) (s := [2]))

/-- The composite obeys the same law. Nothing to prove here:
`compose` already did it. -/
theorem agChainAdjoint (layer : Linear ℝ 2 2)
    (x dx delta : Tensor ℝ [2]) :
    Tensor.dotProduct
        ((agLinearRelu layer).jvp x dx) delta =
      Tensor.dotProduct dx
        ((agLinearRelu layer).op.backward x delta) :=
  (agLinearRelu layer).isAdjointPair x dx delta
```

Primitive rules establish adjointness, `compose` preserves it, and the tape soundness results in
{ref "autograd-proofs"}[Autograd Proofs] connect a recorded traversal to that composition.
{src "TorchLean/NN/Tape/AdjointOp.lean"}[`AdjointOp.lean`] holds the interface, `compose`, and the
two bundles that need only commutative semiring algebra, ReLU and the linear layer, so exact
scalars such as `ℚ` can use them without real analysis. Over `ℝ`, the operator table that the CPU
tape records with has an `algebraic` certificate like `Op.square_jvp_adjoint` at every shape for
the pointwise operators ReLU, sigmoid, tanh, exp, square, log, abs, reciprocal, square root (both
variants) and division ({src "TorchLean/NN/Op/Pointwise/ForwardMode.lean"}[`ForwardMode.lean`]),
for the sum and mean reductions in every reduction order that covers the reduced entries, for
softmax and log-softmax at every axis, and for the linear layer at every leading shape.

# Stopping Gradients

`autograd.Model.Loss.detach` keeps the forward value and replaces the backward map by zero:

```lean (name := agDetach)
#eval show IO Unit from do
  let detached := autograd.Model.Loss.detach agMse
  let (gradient, lossValue) ←
    autograd.Model.grad agModel detached agState agIn
      agTarget (value := true)
  IO.println s!"detached loss     = {lossValue}"
  IO.println s!"detached gradient = {reprStr gradient}"
```

```leanOutput agDetach (whitespace := lax)
detached loss     = 0.244900
detached gradient = [[3, 2]: [[0.000000, 0.000000],
  [0.000000, 0.000000], [0.000000, 0.000000]],
  [3]: [0.000000, 0.000000, 0.000000]]
```

The loss is still `0.244900`, and every parameter gradient is zero: detach preserves the forward
value and removes the derivative contribution along this path.

Stop-gradients appear in target networks, stop-gradient estimators, contrastive objectives, and
statistics that must not receive gradients. They change the update rule without changing the
forward value. The resulting vector field need not be the gradient of any scalar objective, so a
detach changes the mathematics of the method and should be placed deliberately. Likewise, this zero
gradient says nothing about whether the undetached loss is at a stationary point.
{ref "runtime-autograd"}[Runtime and Autograd] shows the same operation on the tape, where detach
is a node that the reverse traversal never crosses.

# JVPs and Hessian-Vector Products

Forward mode computes $`J_f(x)v`. Applying it to the gradient computed by reverse mode gives a
Hessian-vector product $`H_f(x)v` without forming $`H_f(x)` {Informal.citep pearlmutter2008}[]. For
model parameters:

```lean (name := agHvp)
-- One state-shaped direction for both the directional
-- derivative and the Hessian-vector product.
#eval show IO Unit from do
  let direction : autograd.Model.State agModel Float :=
    .fill 0.1
  let d ←
    autograd.Model.jvp agModel agMse agState agIn agTarget
      direction
  let c ←
    autograd.Model.hvp agModel agMse agState agIn agTarget
      direction
  IO.println s!"directional derivative = {d}"
  IO.println s!"Hessian-vector product = {reprStr c}"
```

```leanOutput agHvp (whitespace := lax)
directional derivative = -0.004200
Hessian-vector product = [[3, 2]: [[0.010000, -0.024000],
  [0.010000, -0.024000], [0.010000, -0.024000]],
  [3]: [0.020000, 0.020000, 0.020000]]
```

Both results can be checked by hand. The direction sets every parameter to $`0.1`, so it changes
each output component by $`0.1\cdot0.5+0.1\cdot(-1.2)+0.1=0.03`. With the factor $`\tfrac23` from
the mean squared error, the bias block of $`Hv` is $`\tfrac23\cdot0.03=0.02` and each weight row is
$`0.02\,x=(0.01,-0.024)`. The directional derivative is the dot product of the earlier gradient
with the direction, $`0.1\cdot0.098-0.1\cdot0.14=-0.0042` in exact arithmetic. Because the output is
linear in the parameters, the Hessian of this loss is exactly $`\tfrac23 J^{\mathsf T}J`. A model
that is nonlinear in its parameters adds second-order terms.

`autograd.Model.hvp` lowers the loss at dual scalars and runs one reverse pass over dual values
whose tangents are the direction. The tangent part of the resulting gradient is the
Hessian-vector product. At a point where the loss is not twice differentiable, such as a ReLU
input at zero, the result is the derivative of the gradient on the branch selected at that point,
not a Hessian-vector product.

For a scalar function of a small input, the full Hessian is also available. For
$`f(x)=\tfrac12(x_0^2+x_1^2)` it is the identity:

```lean (name := agHessian)
#eval show IO Unit from do
  let hessian ← autograd.hessian agSumSq agX
  IO.println s!"hessian {hessian}"
```

```leanOutput agHessian (whitespace := lax)
hessian [[1.000000, 0.000000], [0.000000, 1.000000]]
```

`torch.func.hessian(lambda v: (v ** 2).mean())` prints the same matrix. With `sum` instead of `mean`
it becomes $`2I`, the reduction convention again, now in the second derivative.

`autograd.hessian` computes column $`i` as the Hessian-vector product along the $`i`-th basis
vector. A Hessian-vector product costs a constant number of passes, while a full Hessian of a model
with $`p` parameters costs $`p` of them and stores $`p^2` numbers.

The Hessian-vector product has the same two blocks as the parameter direction, so it can be paired
with the direction or passed to an iterative curvature method without flattening the state. The
signs of its entries follow the signs of the two input coordinates and say nothing by themselves
about the definiteness of the Hessian. For this affine model with squared loss the Hessian is
positive semidefinite because $`v^{\mathsf T}Hv=\tfrac23\lVert Jv\rVert^2`, a conclusion that comes
from the model and the loss, not from the printed vector.

# Derivatives Inside a Loss

The transforms above run on host tensors. A loss that contains input derivatives of a model, such
as a PDE residual or a gradient penalty, takes them inside the program instead:
`autograd.Model.jetRef model state input [d₀, ..., dₖ₋₁]` returns all $`2^k` mixed directional
derivatives of the model at `input` from one run, and `autograd.Model.derivativeRef` the last of
them. They run the model under the forward-mode interpreter `Dual.M`, whose references pair a
primal with a tangent of the interpreter that runs the loss: each operator runs once on the
primals, and its tangent is the operator's forward rule. On an eager CUDA session the derivatives
are device tensors recorded on the session's tape, and the session's reverse sweep differentiates
the loss built from them, so the loss trains in `nn.ObjectiveModule` like any other. An operator
without a forward rule is an error, never a zero tangent. No theorem relates `Dual.M` to the
derivative: its forward rules are tested against the host transforms, and the
{src "docs/AUTOGRAD.md"}[autograd reference] lists the operators that have one.

# Executable and Mathematical Derivatives

Differentiation involves three distinct objects:

1. the derivative of the ideal real-valued function,
2. the derivative program that a TorchLean transform builds,
3. the numbers produced when that program runs on a CPU, a GPU kernel or an external provider.

The adjointness bundles and the `fderiv` theorems relate 1 and 2 for supported primitives and
well-formed graphs. Relating 2 and 3 needs a rounding argument or an explicit backend boundary. A
CUDA kernel can implement the same VJP equation with a different reduction tree and produce
different low-order bits. That is neither a bug in the kernel nor a contradiction of the theorem,
which is why the two relations are stated separately.

The first-order transforms lower the program to a typed graph. Forward-mode queries run its
checked JVP rules, and reverse-mode queries run a seeded pullback. Hessian-vector products run a
reverse pass over dual scalars and read the tangent parts of the gradients.
{ref "runtime-autograd"}[Runtime and Autograd] describes this checked execution and its relation
to the eager tape. A trainer's device and arithmetic, and its selection of native kernels, are
configured separately, as described in {ref "run-configuration"}[Run Configuration] and
{ref "backend-selection"}[Backend Selection]. Primals, cotangents, parameters and returned
derivatives all follow the scalar contract of {ref "tensors-shapes"}[Tensors].

# Tape Inspection in VS Code

Place the cursor on one of

```
#tape_view ...
#tape_grads_view ...
#tape_trace_view ...
```

For `agTwice`, the views show the two square nodes and the cotangents that meet at their shared
input. For the detached loss, they show where the reverse path stops. They also mark parameter
leaves and show the accumulated gradient at each node the reverse pass reaches.
{ref "widgets"}[Widgets] documents the controls.

# API Summary

The transforms differ in what they seed and what they return:

:::table +header
*
  * Query
  * Seed
  * Result
  * Best use
*
  * `grad`
  * scalar output cotangent `1`
  * one gradient with the input shape
  * scalar objectives
*
  * `grad (value := true)`
  * scalar output cotangent `1`
  * gradient and primal value
  * losses that should be evaluated only once
*
  * `vjp`
  * caller-supplied output cotangent
  * pullback into the input shape
  * vector-valued functions
*
  * `jacfwd`
  * input basis tangents
  * Jacobian tensor, output axes then input axes
  * small input dimension
*
  * `jacrev`
  * output basis cotangents
  * Jacobian tensor, output axes then input axes
  * small output dimension
*
  * `hessian`
  * input basis tangents, over dual scalars
  * Hessian tensor, input axes repeated
  * small scalar problems
*
  * `hvp`
  * one parameter-shaped direction
  * Hessian-vector product
  * curvature without a full Hessian
:::

Completion after `autograd.` lists the function transforms, and after `autograd.Model.` the model
transforms and the `Loss` namespace. Options such as `value` are named arguments in the signature,
so there is no separate declaration per variant.

# Exercises

Each of these small changes isolates one aspect of the derivative rules:

1. Replacing `nn.functional.mean` with a sum in `agSumSq` doubles the gradient, since the division
   by two is gone.
2. In `autograd.vjp agSquare`, the cotangent $`(0,1)` selects the second row of the Jacobian.
3. Setting `agState` to `.fill 0.2` changes the loss through the affine model output, and the same
   residual calculation predicts the new value.
4. Setting one coordinate of `agIn` to $`0` makes the corresponding column of the weight gradient
   zero.
5. Evaluating `agRelu` at `[-1.0, 1.0e-30, 1.0]` and then at `[-1.0, -1.0e-30, 1.0]` crosses the
   kink: the derivative jumps between $`1` and $`0` across a distance of $`2\cdot10^{-30}`.
6. Replacing `AdjointOp.relu (α := ℝ) (s := [2])` in `agLinearRelu` with `AdjointOp.linear layer`
   keeps the adjointness proof through `compose`. Operations whose intermediate shapes disagree
   can't be composed at all.
7. Adding a third `nn.functional.square` path to `agTwice` adds one more copy of the single-path
   gradient.

{ref "runtime-autograd"}[Runtime and Autograd] shows which graph or tape each of these calls
builds, and how the eager tape used for training differs from the typed graph used by the
transforms. {ref "autograd-proofs"}[Autograd Proofs] then states the correctness theorems, and
{ref "scientific-forward-models"}[Differentiable Scientific Models] uses input derivatives to build
the residual of a differential equation.

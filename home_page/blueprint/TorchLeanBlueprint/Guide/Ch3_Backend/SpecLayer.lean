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
import TorchLean.Tensor.Layers.Linear
import TorchLean.Tensor.Layers.Activation
import TorchLean.Tensor.Layers.Attention
import TorchLean.Tensor.Layers.Conv
import TorchLean.Tensor.Layers.Dropout
import TorchLean.NN.Models.MLP
import TorchLean.Tensor.Context.Rational
import TorchLean.NN.Models.MLP.Sequential
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Softmax Dropout Attention Conv
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)
open FloatLib.Numerics (MathFunctions)

/-! Guide page: the mathematical specifications of tensor operations and how executable
definitions relate to them. -/

#doc (Manual) "Mathematical Specification" =>
%%%
tag := "spec-layer"
file := "Mathematical-Specification"
%%%

A specification in TorchLean is a Lean definition of the function a tensor operation computes,
written over shape-indexed tensors and parametric in the scalar type. Each definition asks only for
the scalar operations it uses. The same `Linear.forward` can therefore be read over `ℝ` when we
state analytic theorems, evaluated over `ℚ` to get exact values, and run over `Float` or FloatLib's
binary formats to compare with floating-point execution. The operator table builds its executable
rules from these definitions, so the reference meaning of a recorded operator is its specification
at the chosen scalar type. Native kernels are related to that meaning by separate contracts.

A linear layer, for instance, can be evaluated by a reference Lean loop, a native CPU loop, cuBLAS
or an ATen kernel. These differ in storage layout and in the order of their floating-point
operations, and the specification is the one function they are all compared against.

The examples on this page use a two-layer perceptron,

$$`F_\theta(x)=W_2\,\operatorname{ReLU}(W_1x+b_1)+b_2,`

whose parameters $`\theta` are the four tensors $`W_1`, $`b_1`, $`W_2` and $`b_2`. The first affine
layer produces the hidden preactivations, ReLU sets the negative ones to zero, and the second affine
layer produces the output. Most examples evaluate over `ℚ`, so every intermediate value is an exact
fraction that can be compared with a hand calculation before rounding enters. Lean checks every
named Lean block during the documentation build; the Python examples record the corresponding
PyTorch behavior.

# Tensors

Specifications and execution use one tensor type:

```
-- The scalar type and the shape are independent indices.
Tensor α shape
```

A tensor is one row-major buffer, chosen by `Storage α`, together with a proof `size_eq` that the
buffer has one entry per coordinate of `shape`. Code generation erases the proof, so at runtime a
tensor is its buffer. Executable scalar types can use packed native storage, while general scalar
types use arrays that may contain boxed values. `Float` and `UInt8` have packed storage, but that
doesn't imply an unboxed buffer for every executable scalar type.

Proofs don't reason about buffer offsets. A tensor coerces to a total function on the typed
coordinate space of its shape, and extensionality says that tensors with equal values at every
coordinate are equal. A vector coordinate contains `Fin n`, so an out-of-range lookup can't be
expressed. Shape induction is available through rank-zero observation and leading-axis slicing,
but these are proof views and smart constructors over the same stored tensor, not a second
recursive datatype. Shapes are written as lists: `[]`, `[n]`, `[m, n]`.

A linear layer is a structure with a weight and a bias:

```lean (name := slTypes)
-- A vector, a matrix and a linear layer over ℚ.
#check Tensor ℚ [2]
#check Tensor ℚ [3, 2]
#check Linear ℚ 2 3
```

```leanOutput slTypes (whitespace := lax)
Tensor ℚ [2] : Type
```

```leanOutput slTypes (whitespace := lax)
Tensor ℚ [3, 2] : Type
```

```leanOutput slTypes (whitespace := lax)
Linear ℚ 2 3 : Type
```

For a linear map from two inputs to three outputs, `Linear ℚ 2 3` contains

$$`W\in\mathbb{Q}^{3\times 2},
\qquad b\in\mathbb{Q}^{3}.`

Output features index the rows of the weight matrix, following the `nn.Linear` convention of
PyTorch {Informal.citet pytorch2019}[], so each row holds the coefficients of one output
coordinate. With the same layout in the specification, an imported PyTorch weight matrix keeps its
meaning.

These indices fix shapes, not values. A caller can't pass a tensor of another shape, but
positivity, normalization and closeness to another tensor are separate propositions.

# Scalar Types And Algebraic Assumptions

The shape determines the index set of a tensor, and the scalar type the semantics of its arithmetic
operations. A linear layer needs zero, addition and multiplication. Softmax also needs
exponentiation and division, and square root, comparison, trigonometric functions and Boolean
decisions each need their own structure. The signature of `Linear.forward` has a storage instance
and the three arithmetic operations the linear formula uses:

```lean (name := slLinearSig)
-- Only the arithmetic used by the linear formula appears in
-- its constraints.
#check @Linear.forward
```

```leanOutput slLinearSig (whitespace := lax)
@Linear.forward : {α : Type} → [inst : Storage α] → [Add α] → [Mul α] → [Zero α] →
  {inDim outDim : ℕ} → Linear α inDim outDim → Tensor α [inDim] → Tensor α [outDim]
```

`Tensor.relu` asks for zero, a maximum and Boolean equality:

```lean (name := slReluSig)
-- The zero comparison fixes the ReLU branch, and with it
-- the tangent of a dual number at the kink.
#check @Tensor.relu
```

```leanOutput slReluSig (whitespace := lax)
@Tensor.relu : {α : Type} → [inst : Storage α] → [Zero α] → [Max α] → [BEq α] →
  {s : Shape} → Tensor α s → Tensor α s
```

At zero, ReLU returns the scalar context's zero. For a dual number this also sets the tangent to
zero, which is TorchLean's selected derivative at the kink. Boolean equality selects that branch,
and away from zero the definition uses the maximum.

Neither signature asserts algebraic or order laws. The instances determine how the operations are
evaluated, so the same linear-layer definition runs over integers, intervals or binary32 bit
patterns, and an algebraic law used in a proof is a separate hypothesis.

`Context α` packages the common operations (`Algebraic α`, FloatLib's elementary functions
`MathFunctions α` and a total power), so one tensor definition can be interpreted over reals,
rounded formats, interval endpoints or executable binary32. Hypotheses need care here: a proof of a
softmax identity over `ℝ` may use properties of the real exponential that an arbitrary `Context α`
doesn't provide.

The hypotheses a theorem needs depend on what it states:

:::table +header
*
  * Level
  * Typical statement
*
  * generic scalar context
  * the operation is well shaped and computes the declared recursion
*
  * algebraic structure
  * addition, multiplication, linearity, or order laws
*
  * real analysis
  * derivatives, continuity, convexity, and analytic bounds
*
  * rounded arithmetic
  * representability, rounding error, and finite-path conditions
*
  * native execution
  * agreement with one selected provider and reduction policy
:::

Requiring a field just to define the linear formula would be unnecessarily strong. A derivative
theorem over the reals asks for the analytic structure it needs. Reusing the definition at another
scalar type keeps the sequence of operations, while the laws available for reasoning about it
depend on the chosen instances. Native execution also needs a contract relating that sequence to
the provider's implementation.

## Interpretations Of The Scalar Type

The type parameter $`\alpha` determines what `+`, `*`, `max`, `exp` and division mean. TorchLean
uses the same tensor definitions at several scalar types:

:::table +header
*
  * Scalar
  * Meaning
*
  * `ℝ`
  * exact real arithmetic used for mathematical statements
*
  * `ℚ`
  * exact rational arithmetic, executable, algebraic fragments only
*
  * `Rounded .binary32`
  * binary32-precision, gradual-underflow rounded-real values with no upper exponent cutoff
*
  * FloatLib binary32
  * executable binary32 bit patterns, including signed zero, infinity, and NaN
*
  * runtime `Float`
  * Lean's native executable floating-point value
:::

`Context ℚ` is a *scoped* instance in
{src "TorchLean/Tensor/Context/Rational.lean"}[`Context/Rational.lean`]. A file opts in with
`open scoped RationalAlgebraic`, as the examples on this page that need `Context ℚ` do. The real
exponential doesn't return a rational in general, so this algebraic context supplies zero
placeholders for the transcendental operations:

```lean (name := slQExp)
-- The scoped rational context supplies placeholders for
-- transcendental operations.
open scoped RationalAlgebraic in
#eval (MathFunctions.exp (1 : ℚ), MathFunctions.log (1 : ℚ))
```

```leanOutput slQExp (whitespace := lax)
(0, 0)
```

Softmax still evaluates with these placeholders. The second argument of `Tensor.softmax` is the
axis, a `Fin` of the tensor's rank, so `⟨0, Nat.one_pos⟩` is axis `0` and an axis out of range
doesn't typecheck:

```lean (name := slQSoftmax)
-- A well-typed call can still lack the intended analytic
-- interpretation.
open scoped RationalAlgebraic in
#eval Tensor.softmax ([0, 1, 2] : Tensor ℚ [3])
  ⟨0, Nat.one_pos⟩
```

```leanOutput slQSoftmax (whitespace := lax)
[0, 0, 0]
```

The entries sum to zero, so the result isn't a probability distribution. The call typechecks, but
the laws of the real exponential that justify softmax don't hold for the placeholders. The scoped
instance makes the choice explicit in each file, and its use has to stay within the algebraic
fragment.

With the real exponential, softmax is

$$`\operatorname{softmax}(x)_i=
\frac{\exp(x_i-m)}{\sum_j\exp(x_j-m)},\qquad m=\max_jx_j`

For finite binary32 inputs, `max` selects an existing value without rounding. Subtraction, the
exponential, summation and division can each introduce error, and a CUDA reduction may use a
different summation tree. {ref "floats"}[Floating-Point Semantics] and
{ref "runtime-approximation"}[Runtime Approximation] state the conditions under which one
interpretation encloses or approximates another. In Rocq, {Informal.citet flocq2011}[] and
{Informal.citet boldo2015}[] develop formal accounts of rounding and numerical error. An executable
softmax needs a relation between its scalar operations and the real operations of this formula.

`Tensor.softmax x dim mask schedule` also takes a `Softmax.Schedule`, the order in which a fiber is
traversed. The default `.twoPass` finds the maximum and the denominator before the weights, as the
formula reads. `.online blocks` makes one pass over blocks of entries, keeps a running maximum, and
multiplies the partial denominator by $`\exp(m-m')` whenever a block raises the running maximum
from $`m` to $`m'`. This is the schedule of FlashAttention. Over the reals the two schedules define
the same function (`Tensor.softmax_online_eq`); in floating point they round differently, and
{ref "attention-roundoff"}[Rounding Error In Attention] bounds the online one.

## Summation Order

Fix four inputs and change only the grouping of their sum. Left-to-right and paired addition agree
whenever addition is associative. Two definitions compare both orders over `ℚ` and `Float`:

```lean (name := slSumOrder)
-- Keep the association explicit when comparing exact and
-- rounded scalar arithmetic.
def slLeft (α : Type) [Add α] (a b c d : α) : α :=
  a + b + c + d

def slPaired (α : Type) [Add α] (a b c d : α) : α :=
  (a + b) + (c + d)

#eval (slLeft ℚ (10^16) 1 1 1,
  slPaired ℚ (10^16) 1 1 1)
#eval (slLeft Float 1e16 1.0 1.0 1.0,
  slPaired Float 1e16 1.0 1.0 1.0)
```

```leanOutput slSumOrder (whitespace := lax)
(10000000000000003, 10000000000000003)
```

```leanOutput slSumOrder (whitespace := lax)
(10000000000000000.000000,
 10000000000000002.000000)
```

Over `ℚ` the two orders agree. In `Float` they differ by two, because the spacing of representable
numbers near $`10^{16}` is `2`. Adding `1` to $`10^{16}` rounds back to $`10^{16}` three times in
the left-to-right order, while the paired order adds `1 + 1` first, and $`10^{16}+2` is
representable. Both results follow from rounding each addition in its specified order. A
specification over `ℚ` or `ℝ` doesn't determine which of the two numbers a kernel returns, so a
claim about a fused reduction, a multi-threaded partial-sum tree or a tensor-core accumulation
needs a rounding-aware statement. We make those statements in {ref "runtime-approximation"}[Runtime
Approximation], and Higham's *Accuracy and Stability of Numerical Algorithms* is the standard
reference for how summation error depends on the order.

# Linear Layers

`Linear.forward` is a matrix-vector contraction followed by the bias addition:

```
def Linear.forward {α : Type} [Storage α] [Add α] [Mul α] [Zero α]
    {inDim outDim : Nat}
    (m : Linear α inDim outDim)
    (input : Tensor α [inDim]) :
    Tensor α [outDim] :=
  Tensor.contract m.weight input _ _ [outDim] .matvec + m.bias
```

At coordinate $`i` this is

$$`y_i=\left(\sum_{j=0}^{\mathrm{inDim}-1}W_{ij}x_j\right)+b_i.`

For $`W=\begin{bmatrix}0.8&-0.4\end{bmatrix}`, $`b=0.2` and $`x=(0.1,-1)`,

$$`y_0=0.2+0.8\cdot\tfrac{1}{10}-0.4\cdot(-1)
     =\tfrac15+\tfrac{2}{25}+\tfrac25=\tfrac{17}{25},`

and over `ℚ` the definition returns exactly that fraction:

```lean (name := slLinearEval)
-- An affine layer over ℚ.
#eval Linear.forward
  { weight := ([[4/5, -2/5]] : Tensor ℚ [1, 2]),
    bias := ([1/5] : Tensor ℚ [1]) }
  ([1/10, -1] : Tensor ℚ [2])
```

```leanOutput slLinearEval (whitespace := lax)
[(17 : Rat)/25]
```

The backward specification takes an upstream cotangent $`g=\partial L/\partial y` and returns

$$`
\frac{\partial L}{\partial W}=g\,x^\mathsf{T},\qquad
\frac{\partial L}{\partial b}=g,\qquad
\frac{\partial L}{\partial x}=W^\mathsf{T}g.
`

In Lean these tensors have shapes `[outDim, inDim]`, `[outDim]` and `[inDim]`. A transposed weight
gradient is therefore a type error when the input and output dimensions differ, but for a square
weight matrix the shape can't detect the transpose.

`Linear.backward` returns all three in a `Linear.Gradients` record: the weight and bias gradients as
a `Linear` in its `parameters` field, and the input gradient beside it. Its first argument is the
leading shape of the input, and the empty shape `[]` is one sample. The gradient of a parameter has
the parameter's shape, so the layer's own record holds it, and the named fields keep the bias and
input gradients apart even in a square layer, where their shapes agree. For the second layer of the
MLP, at a hidden activation of $`(\tfrac1{10},0)` and a cotangent of $`1`:

```lean (name := slBackward)
-- Seed the scalar output with one; the record separates the
-- parameter gradients from the input gradient.
def slSecond : Linear ℚ 2 1 :=
  { weight := [[4/5, -2/5]], bias := [1/5] }

#eval Linear.backward [] slSecond
  ([1/10, 0] : Tensor ℚ [2]) ([1] : Tensor ℚ [1])
```

```leanOutput slBackward (whitespace := lax)
{ parameters := { weight := [[(1 : Rat)/10, 0]], bias := [1] },
  input := [(4 : Rat)/5, (-2 : Rat)/5] }
```

The weight gradient $`g\,x^\mathsf{T}` is the hidden activation written as a row, the bias gradient
is $`g`, and the input gradient $`W^\mathsf{T}g` is the weight row transposed, all as exact
rationals.

The definitions `Linear.forward`, `Linear.backwardInput`, the gradients at a leading shape
`Linear.batchBackwardWeight` and `Linear.batchBackwardBias`, and `Linear.backward` are in
{src "TorchLean/Tensor/Layers/Linear.lean"}[`TorchLean/Tensor/Layers/Linear.lean`]. The autograd
proofs compare the executable VJP rules with these definitions, and
{ref "autograd-proofs"}[Autograd Proofs] states the agreement theorems and their assumptions.

The seed `1` gives the derivative of this scalar output. With seed `2` every returned cotangent
would double. In a composed model a layer receives the cotangent produced by the layer after it,
so its backward rule can't assume a seed of one.

# A Two-Layer MLP

`MLP.forward` composes two linear layers with ReLU between them:

```lean (name := slMlpSig)
-- The model composes the same layer specifications as the
-- individual examples.
#check @MLP.forward
```

```leanOutput slMlpSig (whitespace := lax)
@MLP.forward : {α : Type} → [inst : Storage α] → [Context α] → {inDim hidDim outDim : ℕ} →
  Linear α inDim hidDim → Linear α hidDim outDim → Tensor α [inDim] → Tensor α [outDim]
```

We take the parameters of $`F_\theta`

$$`
W_1=\begin{bmatrix}1&1\\-1&1\end{bmatrix},
\quad b_1=0,\quad
W_2=\begin{bmatrix}0.8&-0.4\end{bmatrix},
\quad b_2=0.2,
`

and evaluate at $`x=(0.25,-0.75)`:

```lean (name := slMlp)
-- Rational parameters, so the hidden preactivations are
-- exact.
def slFirst : Linear ℚ 2 2 :=
  { weight := [[1, 1], [-1, 1]], bias := [0, 0] }

def slPoint : Tensor ℚ [2] := [1/4, -3/4]

open scoped RationalAlgebraic in
#eval MLP.forward slFirst slSecond slPoint
```

```leanOutput slMlp (whitespace := lax)
[(1 : Rat)/5]
```

Evaluating the three stages separately shows the two negative preactivations:

```lean (name := slStages)
-- The first affine layer, ReLU, then the second layer.
#eval Linear.forward slFirst slPoint
#eval Tensor.relu (Linear.forward slFirst slPoint)
#eval Linear.forward slSecond
  (Tensor.relu (Linear.forward slFirst slPoint))
```

```leanOutput slStages (whitespace := lax)
[(-1 : Rat)/2, -1]
```

```leanOutput slStages (whitespace := lax)
[0, 0]
```

```leanOutput slStages (whitespace := lax)
[(1 : Rat)/5]
```

So $`W_1x=(-\tfrac12,-1)`, ReLU sends both hidden units to zero, and the output is the second bias,
exactly $`\tfrac15`. The same model as an `nn.Sequential` is `MLP.sequential`, whose default
activation is ReLU, and {ref "spec-sequential-equivalence"}[the equivalence theorem] below proves
that it computes `MLP.forward` at every scalar type with `Storage` and `Context` instances.

## Activation Regions

As long as both hidden preactivations stay negative, changes to the first layer or to $`W_2`
leave the output at $`b_2`. Changing only the first bias from $`0` to $`0.6` moves the first
preactivation from $`-\tfrac12` to $`\tfrac1{10}`, so it survives ReLU, and the output becomes

$$`0.8\cdot0.1+0.2=0.28=\tfrac{7}{25}.`

```lean (name := slPerturb)
-- Move one hidden preactivation across zero.
def slShifted : Linear ℚ 2 2 :=
  { slFirst with bias := ([3/5, 0] : Tensor ℚ [2]) }

#eval Linear.forward slShifted slPoint
#eval Linear.forward slSecond
  (Tensor.relu (Linear.forward slShifted slPoint))
```

```leanOutput slPerturb (whitespace := lax)
[(1 : Rat)/10, -1]
```

```leanOutput slPerturb (whitespace := lax)
[(7 : Rat)/25]
```

The first hidden unit contributed zero before the bias changed and $`1/10` afterwards. Interval
propagation extends this calculation from one point to a set of inputs and bounds every
intermediate tensor. For an input region it has to determine which preactivation intervals stay on
one side of zero and which can cross it, which is part of the analysis that
{ref "verification"}[Neural Network Verification] formalizes.

Within a fixed activation region the model is affine, and an analytic proof can use that formula
once it has established the branch conditions. At the boundary the proof has to distinguish the
selected backward rule from differentiability.

## ReLU At Zero

ReLU's definition fixes two things, the function

$$`\operatorname{ReLU}(z)=\max(z,0),`

and the selected derivative

$$`\operatorname{ReLU}'(z)=
  \begin{cases}
    1 & z>0,\\
    0 & z\le 0.
  \end{cases}`

Every value in $`[0,1]` is a subgradient of $`\max(z,0)` at zero, so the value at the kink is a
convention. A theorem relating the forward and backward rules needs one concrete rule, and
TorchLean selects zero. This agrees with TorchLean's runtime and with PyTorch:

```
>>> # The gradient PyTorch assigns at the kink.
>>> x = torch.tensor(0.0, requires_grad=True)
>>> y = torch.relu(x); y.backward()
>>> x.grad.item()
0.0
```

Selecting $`\tfrac12` would leave forward values unchanged (and a surrounding model might mask the
gradient difference), but the local backward rule would then disagree with PyTorch's eager ReLU at
zero.

## Difference Quotients

Over `ℚ` a derivative check separates branch behavior from rounding. A floating-point
finite-difference check has to choose a step size and accept the error that comes with it, as
{ref "running-example"}[the running example] shows. The second layer is affine, so over `ℚ` the
step cancels algebraically and the quotient equals the derivative for every nonzero step:

```lean (name := slQuot)
-- Affine difference quotients are exact at every nonzero
-- step used here.
/-- Forward difference quotients of the second layer in
both input coordinates, at step `h`, over `ℚ`. -/
def slQuot (h : ℚ) : ℚ × ℚ :=
  let y := (Linear.forward slSecond [1/10, 0])[0]
  let y₀ := (Linear.forward slSecond [1/10 + h, 0])[0]
  let y₁ := (Linear.forward slSecond [1/10, h])[0]
  ((y₀ - y) / h, (y₁ - y) / h)

#eval (slQuot (1/1000), slQuot (10^6))
#eval slQuot (1/1000) == slQuot (-10^6)
```

```leanOutput slQuot (whitespace := lax)
((4 / 5, -2 / 5), 4 / 5, -2 / 5)
```

```leanOutput slQuot (whitespace := lax)
true
```

Both coordinates return the weight row $`(\tfrac45,-\tfrac25)`, for the small positive step and for
the large steps of either sign. With $`e_j` the $`j`-th unit vector, the identity
$`W(x+he_j)+b-(Wx+b)=hW e_j` explains this: subtracting the original output cancels the bias and
the unchanged coordinates, and division by nonzero $`h` leaves column $`j` of $`W`. At the ReLU
kink, the two signs of the step select different branches:

```lean (name := slKink)
-- Opposite sides of the kink give different quotients, so
-- no two-sided derivative exists.
def slReluQuot (h : ℚ) : ℚ :=
  ((Tensor.relu ([h] : Tensor ℚ [1]))[0]
    - (Tensor.relu ([0] : Tensor ℚ [1]))[0]) / h

#eval (slReluQuot (1/1000), slReluQuot (-1/1000))
```

```leanOutput slKink (whitespace := lax)
(1, 0)
```

For every positive step the quotient is one and for every negative step it's zero, so the one-sided
limits differ and ReLU has no derivative at zero. TorchLean's backward rule selects the subgradient
`0` from $`[0,1]`.

# Specifications And Executable Operations

## Linear Maps Over Leading Axes

`Linear.forward` is the affine map of one row. `Tensor.linear`, the operation programs call,
applies that map along the last axis: it casts its input to a leading shape followed by the input
width and maps `Linear.forward` over the leading shape (`Linear.batchForward`). On an input of rank
one the leading shape is empty and the two are one computation, so `slRuntime` checks the wrapper,
its casts and its result shape, not an independent kernel. No native backend runs here.

```lean (name := slRuntime)
-- Tensor.linear on one row against Linear.forward of that
-- row, at scalar type Float.
def slWeight : Tensor Float [1, 2] := [[0.8, -0.4]]
def slBias : Tensor Float [1] := [0.2]
def slInput : Tensor Float [2] := [0.1, -1.0]

#eval Tensor.linear slInput slWeight (some slBias)
#eval Linear.forward
  { weight := slWeight, bias := slBias } slInput
#eval (Tensor.linear slInput slWeight (some slBias))[0] ==
  (Linear.forward
    { weight := slWeight, bias := slBias } slInput)[0]
```

```leanOutput slRuntime (whitespace := lax)
[0.680000]
```

```leanOutput slRuntime (whitespace := lax)
[0.680000]
```

```leanOutput slRuntime (whitespace := lax)
true
```

PyTorch's `F.linear` gives the same value:

```
>>> # binary64, the format of Lean's Float.
>>> import torch
>>> import torch.nn.functional as F
>>> from torch import nn
>>> F.linear(torch.tensor([0.1, -1.0], dtype=torch.float64),
...          torch.tensor([[0.8, -0.4]], dtype=torch.float64),
...          torch.tensor([0.2], dtype=torch.float64)).tolist()
[0.68]
```

On a tensor with leading axes, `Tensor.linear` applies the affine map to each row:

```lean (name := slBatch)
-- The same affine map on each row of a batch.
def slRows : Tensor Float [3, 2] :=
  [[0.1, -1.0], [0.0, 0.0], [1.0, 1.0]]

def slProjected :=
  Tensor.linear slRows slWeight (some slBias)

#eval slProjected
```

```leanOutput slBatch (whitespace := lax)
[[0.680000], [0.200000], [0.600000]]
```

The same call in PyTorch:

```
>>> # binary64, as in the Lean calculation.
>>> W = torch.tensor([[0.8, -0.4]], dtype=torch.float64)
>>> b = torch.tensor([0.2], dtype=torch.float64)
>>> F.linear(torch.tensor([[0.1, -1.], [0., 0.], [1., 1.]], dtype=torch.float64),
...          W, b).tolist()
[[0.68], [0.2], [0.6000000000000001]]
```

The map introduces no reduction across rows, so the value of one row doesn't depend on the
features of another.

## Printed And Stored Values

In the third row PyTorch prints `0.6000000000000001` and TorchLean prints `0.600000`. Comparing the
stored value with the literal `0.6` shows a difference that TorchLean's printer hides:

```lean (name := slNotSix)
-- A short decimal display can hide a nonzero difference
-- between stored values.
#eval slProjected[2][0] == 0.6
#eval slProjected[2][0] - 0.6
```

```leanOutput slNotSix (whitespace := lax)
false
```

```leanOutput slNotSix (whitespace := lax)
0.000000
```

The stored result differs from the literal $`0.6`, although the difference prints as `0.000000`.
PyTorch's longer decimal output shows a difference that six decimal places hide. These displays
don't establish that the two libraries stored the same bit patterns; that takes a bit-level
comparison. Formatted output isn't enough for an exact numerical comparison, even for one affine
row. {Informal.citet goldberg1991}[] is the standard account, and
{ref "runtime-approximation"}[Runtime Approximation] states what TorchLean proves about the gap.

## From Specifications To Runtimes

The `slRuntime`, `slBatch` and `slNotSix` examples evaluate forward operations and build no
autograd tape. In model execution, the `nn.linear` builder fixes the parameter shapes and emits the
runtime linear operation, the graph interpreter gives `.linear` the denotation
`Linear.batchForward`, which is `Linear.forward` on one sample, and the VJP proof relates the
selected backward rule to `Linear.backward`. All three use the same parameter layout and backward
convention.

The operators the runtimes record are the constructors of `TorchLean.Op` in
{src "TorchLean/Tensor/Op/Table.lean"}[the operator table], one per registered operator with its
attributes, indexed by its input and output ports. `Op.rule?` gives each one its rule at a scalar
type, built from these specifications: the forward map, the pullback, and the node a
recorder prepares. TorchLean's CPU tape records an operator through this rule (`Tape.apply`), and
the CUDA path and the operator graph `IR.Graph` name operators of the same table. An operator whose
scalar lacks a capability (such as the error function on `Float`) has no rule at that scalar.
{ref "registered-operators"}[Registered Operators] describes the table.

The shape index $`s` and the element type $`\alpha` of `Tensor α s` are fixed for each value.
`IR.Graph.eval` evaluates a graph at one scalar type `α`, as model programs in
{ref "tensors-shapes"}[Tensors] select one numeric `α`. A value, frozen or detached port holds a
tensor over `α`, while an index, Boolean or integer port holds a tensor of index tuples, Booleans
or fixed-width words (`TorchLean.Port.Carrier`). In {ref "graphs-and-ir"}[the graph IR],
“heterogeneous” refers only to a table of values at different ports, not to a graph over several
scalar types.

Native execution adds another boundary. A capsule records the provider selected at planning time
and its declared obligations, and execution checks establish which provider actually ran. What is
known about that provider's agreement with the specification is what the capsule's evidence says.

# Specification Conventions

Several definitions settle choices on which reasonable libraries differ. Four of them are loss
reduction, attention masks, dropout and invalid convolution windows.

## Loss Reductions

With `reduction := .mean`, the default, `Tensor.mseLoss` takes a global mean over all entries, and
`Tensor.crossEntropy .logits` applies log-softmax along the selected class axis and divides by the
number of remaining slices. Summing (`reduction := .sum`) scales the loss and every gradient by a
constant factor.

Between the output $`\tfrac{17}{25}` of the linear example and a target of $`\tfrac15`, the
mean-squared error is $`\left(\tfrac{12}{25}\right)^2=\tfrac{144}{625}`:

```lean (name := slMse)
-- The mean divides through `Algebraic.divNat`, so ℚ needs
-- the scoped rational context.
open scoped RationalAlgebraic in
#eval Tensor.mseLoss ([17/25] : Tensor ℚ [1])
  ([1/5] : Tensor ℚ [1])
```

```leanOutput slMse (whitespace := lax)
144 / 625
```

Because the objective is a mean, adding a fifth example to a batch of four rescales the
contributions of the first four, and a sum-reduced loss would not. Neither convention is wrong, but
a learning rate tuned under one may need rescaling under the other, which is why the reduction is
part of the definition and not of a training script. With one coordinate, mean and sum coincide,
so a test of the reduction needs several entries, and the specification must say which axes
participate.

## Attention Masks

A Boolean attention mask is a hard support constraint:

- `true` allows the key
- `false` gives the key exactly zero softmax numerator
- if every key in a row is blocked, the output row is zero

This is the finite formulation of a negative-infinity mask. `causalMask n` is the lower-triangular
mask of {Informal.citet transformer2017}[]:

```lean (name := slCausal)
-- The Boolean causal support and the normalized rows it
-- permits.
#eval causalMask 3
#eval Softmax.innermost
  ([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]] :
    Tensor Float [3, 3])
  (some (causalMask 3))
```

```leanOutput slCausal (whitespace := lax)
[[true, false, false], [true, true, false], [true, true, true]]
```

```leanOutput slCausal (whitespace := lax)
[[1.000000, 0.000000, 0.000000],
 [0.268941, 0.731059, 0.000000],
 [0.090031, 0.244728, 0.665241]]
```

Row 0 attends only to itself and gets all the mass. Row 1 sees positions 0 and 1 with scores
$`0` and $`1`, and $`e/(1+e)\approx0.731059` is the logistic function at $`1`. Row 2 sees all
three. Blocked entries are exactly zero. PyTorch's `masked_fill` with $`-\infty` agrees to the six
decimals that `slCausal` prints:

```
>>> # The same causal support in PyTorch.
>>> scores = torch.tensor([[0., 1., 2.]] * 3, dtype=torch.float64)
>>> causal = torch.ones(3, 3, dtype=torch.bool).tril()
>>> F.softmax(scores.masked_fill(~causal, float('-inf')), dim=-1).tolist()
[[1.0, 0.0, 0.0],
 [0.26894142136999516, 0.7310585786300049, 0.0],
 [0.09003057317038045, 0.2447284710547976, 0.6652409557748218]]
```

A finite additive bias can leave mass on a blocked key. Take two positions with scores $`0` and
$`1000`, block the second, and compare the hard mask with adding $`-1000` to its score:

```lean (name := slLeak)
-- Hard exclusion and a finite negative bias define
-- different forward functions.
#eval Softmax.vec
  ([0.0, 1000.0] : Tensor Float [2])
  (some ([true, false] : Tensor Bool [2]))
#eval Tensor.softmax
  (Tensor.add ([0.0, 1000.0] : Tensor Float [2])
    ([0.0, -1000.0] : Tensor Float [2])) ⟨0, Nat.one_pos⟩
```

```leanOutput slLeak (whitespace := lax)
[1.000000, 0.000000]
```

```leanOutput slLeak (whitespace := lax)
[0.500000, 0.500000]
```

The finite penalty gives the blocked position half the mass. With scores $`1` and $`1200` it takes
essentially all of it:

```lean (name := slLeak2)
-- A blocked score above the finite penalty takes the
-- probability mass.
#eval Tensor.softmax
  (Tensor.add ([1.0, 1200.0] : Tensor Float [2])
    ([0.0, -1000.0] : Tensor Float [2])) ⟨0, Nat.one_pos⟩
#eval Softmax.vec
  ([1.0, 1200.0] : Tensor Float [2])
  (some ([true, false] : Tensor Bool [2]))
```

```leanOutput slLeak2 (whitespace := lax)
[0.000000, 1.000000]
```

```leanOutput slLeak2 (whitespace := lax)
[1.000000, 0.000000]
```

Here the $`-1000` bias leaves the blocked score above the allowed one, so attention concentrates on
the blocked key. What matters is the score difference, not whether either unshifted score exceeds
$`1000`. PyTorch gives the same result, since it follows from the arithmetic and not from either
library:

```
>>> # The same two score choices as the Lean example.
>>> F.softmax(torch.tensor([0., 1000.]) + torch.tensor([0., -1000.]), dim=-1)
tensor([0.5000, 0.5000])
>>> F.softmax(torch.tensor([1., 1200.], dtype=torch.float64)
...           + torch.tensor([0., -1000.], dtype=torch.float64), dim=-1)
tensor([3.7618e-87, 1.0000e+00], dtype=torch.float64)
```

Under a mask, `Softmax.vec` shifts by its pivot `Softmax.pivot?`, the first largest allowed entry,
and sums the denominator over the allowed entries only, so a blocked numerator is exactly zero.
With the real exponential and at least one allowed entry, the denominator is positive, since the
pivot contributes $`\exp(0)=1`. This argument needs laws for the scalar operations, which the
generic `Context` interface doesn't provide, and floating-point execution also needs a contract for
exponentiation and non-finite inputs. We define a fully blocked row to be zero, not $`0/0`, matching
PyTorch's scaled dot-product attention and TorchLean's CUDA providers:

```lean (name := slAllBlocked)
-- The all-blocked convention returns zero weights instead
-- of dividing by zero.
#eval Softmax.vec
  ([0.0, 1000.0] : Tensor Float [2])
  (some ([false, false] : Tensor Bool [2]))
```

```leanOutput slAllBlocked (whitespace := lax)
[0.000000, 0.000000]
```

Tiled attention algorithms such as {Informal.citet flashattention2022}[] also have to preserve the
mask support while accumulating the softmax denominator, and excluding a key remains a different
operation from approximating its exclusion with a finite penalty. In `Tensor.softmax` and
`Tensor.scaledDotProductAttention`, the online schedule folds over the allowed keys only, so a
blocked key enters neither the running maximum nor the denominator, and a row without an allowed
key is zero under both schedules.

The mask is fixed data describing which coordinates may interact. A derivative theorem with respect
to the scores differentiates the function with that mask held fixed. It doesn't define a derivative
with respect to a Boolean choice, and a theorem about a finite additive score bias describes
another function. These distinctions matter when an attention proof is compared with the mask
convention of an execution backend.

## Dropout

Randomness is explicit: the masked dropout specification takes the mask as an argument. Runtime
training code may draw that mask from a seed and tape state, but the semantic function doesn't
read hidden global randomness.

Ordinary inverted dropout scales the kept entries by $`1/(1-p)` {Informal.citet dropout2014}[].
TorchLean divides each kept entry by $`1-p` once, so a kept entry is the correctly rounded quotient
of $`x` by the rounded $`1-p`, and a dropped entry is $`x\cdot 0`. At $`p\ge 1` every entry is
$`+0`. `Op.dropout` keeps an entry iff its uniform sample $`u` satisfies $`u\ge p`. At
$`p=\tfrac12` the kept entries are doubled:

```lean (name := slDropout)
-- A fixed mask selects the coordinates that are kept and
-- divided by 1 - p.
open scoped RationalAlgebraic in
#eval masked ((1 : ℚ)/2)
  ([true, false, true, false] : Tensor Bool [4])
  ([1, 2, 3, 4] : Tensor ℚ [4])
```

```leanOutput slDropout (whitespace := lax)
[2, 0, 6, 0]
```

If each mask entry is Bernoulli with keep probability $`1/2`, this preserves each entry in
expectation over that distribution. A dropped entry is the product $`x\cdot 0`, not a literal zero,
so a negative entry gives $`-0` and an infinite or NaN entry gives NaN, as in PyTorch:

```lean (name := slDropoutSigned)
-- Dropped entries are x * 0 in IEEE arithmetic.
#eval masked (0.5 : Float)
  ([false, false, true] : Tensor Bool [3])
  ([-1.0, 1.0 / 0.0, 3.0] : Tensor Float [3])
```

```leanOutput slDropoutSigned (whitespace := lax)
[-0.000000, NaN, 6.000000]
```

In `Mode.eval` the dropout layer returns its input, as PyTorch does in evaluation mode:

```
>>> # training=False is evaluation mode.
>>> x = torch.tensor([1., 2., 3., 4.])
>>> F.dropout(x, p=0.5, training=False).tolist()
[1.0, 2.0, 3.0, 4.0]
```

An expectation theorem needs a distributional assumption on the mask, and a stateful specification
also includes the generator state in its contract.

## Invalid Convolution Windows

Some mathematical operations are total where the runtime is partial. For unit dilation, input
extent $`n`, positive kernel extent $`k`, symmetric padding $`p` and positive stride $`s`, the
usual convolution output extent, when $`k \le n+2p`, is

$$`\left\lfloor\frac{n+2p-k}{s}\right\rfloor+1.`

`Shape.windowCount` computes it and agrees with PyTorch on the ordinary cases:

```lean (name := slConv)
-- Spatial output lengths under two strides, then a full
-- two-dimensional output shape.
#eval Shape.windowCount 28 3 1 1 1 1
#eval Shape.windowCount 28 3 2 1 1 1
#eval Tensor.to (outSpatialDilated
  ([28, 28] : Tensor Nat [2])
  ([5, 5] : Tensor Nat [2]) ([2, 2] : Tensor Nat [2])
  ([1, 1] : Tensor Nat [2]) ([0, 0] : Tensor Nat [2])
  ([0, 0] : Tensor Nat [2])) (List Nat)
```

```leanOutput slConv (whitespace := lax)
28
```

```leanOutput slConv (whitespace := lax)
14
```

```leanOutput slConv (whitespace := lax)
[12, 12]
```

```
>>> # The corresponding convolution shapes in PyTorch.
>>> nn.Conv2d(1, 1, 3, stride=1, padding=1)(torch.zeros(1, 1, 28, 28)).shape
torch.Size([1, 1, 28, 28])
>>> nn.Conv2d(1, 1, 5, stride=2, padding=0)(torch.zeros(1, 1, 28, 28)).shape
torch.Size([1, 1, 12, 12])
```

For a zero stride or a kernel wider than the padded input the formula doesn't apply, but the shape
helper still returns a `Nat`:

```lean (name := slConvBad)
-- Total shape arithmetic returns zero for these invalid or
-- empty windows.
#eval Shape.windowCount 28 3 0 1 1 1
#eval Shape.windowCount 3 5 1 1 0 0
```

```leanOutput slConvBad (whitespace := lax)
0
```

```leanOutput slConvBad (whitespace := lax)
0
```

PyTorch rejects both, with different errors:

```
>>> # PyTorch rejects configurations for which the total
>>> # shape formula returns zero.
>>> nn.Conv2d(1, 1, 5, stride=1, padding=0)(torch.zeros(1, 1, 3, 3))
RuntimeError: Calculated padded input size per channel: (3 x 3). Kernel size: (5 x 5).
Kernel size can't be greater than actual input size
>>> nn.Conv2d(1, 1, 3, stride=0, padding=1)(torch.zeros(1, 1, 8, 8))
RuntimeError: non-positive stride is not supported
```

`Shape.windowCount` is a total function used inside type indices, so it returns a value for every
configuration, here `0` for no output positions. Runtime validation separately determines whether
a configuration may be executed and rejects these cases before native code is reached. A computed
shape can therefore appear in a type without implying that the runtime admits every configuration
that produces it.

A convolution theorem states its well-formedness and positive-stride hypotheses alongside the
computed output length, and those hypotheses identify the configurations it applies to.

# Sequential MLP Equivalence
%%%
tag := "spec-sequential-equivalence"
%%%

`MLP.sequential` uses the same four parameter tensors, in this order:

```
-- The ordered parameter roles matter even when two entries
-- have equal shapes.
[W₁ : [hidden, input],
 b₁ : [hidden],
 W₂ : [output, hidden],
 b₂ : [output]]
```

`MLP.forwardState_sequential` proves that, at every scalar type with `Storage` and `Context`
instances, for every activation kind, every two linear layers supplying the parameters and every
input, evaluating `MLP.sequential` in evaluation mode under the pure interpreter gives
`Linear.forward l2 (activation.apply (Linear.forward l1 x))`. At ReLU, the default activation, this
is `MLP.forward`, the two-layer specification above.

```lean (name := slAxioms)
-- The axioms of the pure model-equivalence theorem; this is
-- not a statement about native execution.
#print axioms MLP.forwardState_sequential
```

```leanOutput slAxioms (whitespace := lax)
'TorchLean.MLP.forwardState_sequential' depends on axioms:
[propext, Classical.choice, Quot.sound]
```

These are Lean's three standard axioms, also used throughout {Informal.citet mathlib2020}[], so the
theorem adds no TorchLean-specific axiom or unproved placeholder.

Its conclusion identifies the pure interpretation of the sequential model with
$`W_2\operatorname{ReLU}(W_1x+b_1)+b_2`, so a bound on that interpretation is a bound on the
formula with the same parameters and input. Relating the result to an imported checkpoint, an eager
tape or a CUDA execution needs the corresponding import and runtime arguments.

# Specifications In The Library

The specifications go well beyond the linear layer.
{srcDir "TorchLean/Tensor/Layers"}[`TorchLean/Tensor/Layers`] contains typed definitions of
linear algebra, rank-polymorphic convolution, transposed convolution and pooling, activations and
losses, normalization, dropout, embeddings, recurrent cells, selective scan and scaled dot-product
attention. Model definitions under {srcDir "TorchLean/NN/Models"}[`TorchLean/NN/Models`] compose
these operations into families such as CNNs, transformers, recurrent networks and state-space
models.

An operation can have a pure definition before it has an eager tape rule, typed graph lowering, a
CUDA kernel or an end-to-end correctness theorem. The runtime and lowering chapters list the
operations each route supports.

# Sources

Source files for the definitions used on this page:

- {src "TorchLean/Tensor/Layers/Linear.lean"}[`Layers/Linear.lean`], `Linear` and the four
  forward and backward definitions
- {src "TorchLean/Tensor/Layers/Activation.lean"}[`Layers/Activation.lean`], `Tensor.relu`, and
  the row softmax `Softmax.vec` and `Softmax.innermost` under an optional mask, with the pivot
  `Softmax.pivot?`
- {src "TorchLean/Tensor/Layers/Softmax.lean"}[`Layers/Softmax.lean`], `Tensor.softmax` and
  `Tensor.logSoftmax` along any axis, and the `Softmax.Schedule` that softmax takes
- {src "TorchLean/Tensor/Layers/Attention.lean"}[`Layers/Attention.lean`], `causalMask`
- {src "TorchLean/Tensor/Layers/Dropout.lean"}[`Layers/Dropout.lean`], `Dropout.masked`
- {src "TorchLean/Tensor/Layers/Conv.lean"}[`Layers/Conv.lean`], the window geometry
- {src "TorchLean/NN/Models/MLP.lean"}[`Models/MLP.lean`], `MLP.forward`
- {src "TorchLean/Tensor/Context/Rational.lean"}[`Context/Rational.lean`], the
  scoped rational backend
- {src "TorchLean/NN/Models/MLP/Sequential.lean"}[`Models/MLP/Sequential.lean`], the sequential
  MLP and its evaluation theorem

{ref "sequential"}[Sequential Models] builds typed architectures with explicit parameter layouts
from these definitions.

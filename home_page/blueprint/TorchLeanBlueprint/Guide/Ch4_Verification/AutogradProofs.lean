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
import TorchLean.NN.Softmax.Log
import TorchLean.NN.Softmax.Correctness
import TorchLean.NN.Tape.Lowering.FDeriv
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.FDeriv
import TorchLean.NN.Op.Conv
import TorchLean.NN.Norm.BatchNorm
import TorchLean.NN.Norm.LayerNorm
import TorchLean.NN.Norm.LayerNorm.Adjoint
import TorchLean.NN.Attention.HardMask
import TorchLean.NN.Op.Certificates
import TorchLean.NN.Op.Softmax
import TorchLean.NN.Tactic.Autograd
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer
import TorchLean.NN.Op.Piecewise
import TorchLean.NN.Tactic.OpDeriv

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The autograd proofs live under the `TorchLean` namespace with one sub-namespace per operator
-- family. Opening the namespaces lets each `#check` below use the short name, and printed
-- signatures shorten names the same way where the short form is unambiguous.
open TorchLean.Tensor TorchLean.Vec
open TorchLean.Tape.Graph
open TorchLean.Attention
open TorchLean.BatchNorm
open TorchLean.Conv
open TorchLean.LayerNorm
open TorchLean.Softmax

-- Several signatures below print wider than this file's 100-column limit, so their `leanOutput`
-- blocks use `whitespace := lax` and wrap in the source. The rendered page shows each message as
-- Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: correctness of reverse-mode differentiation, from local rules to whole graphs. -/

#doc (Manual) "Autograd Proofs" =>
%%%
tag := "autograd-proofs"
%%%

Calling `loss.backward()` runs reverse-mode differentiation: the engine traverses the recorded
operations from the loss back to the inputs, applies each operation's local backward rule to the
cotangent it receives, and adds the contributions that reach one value along several paths. This
is the algorithm used by frameworks such as PyTorch {Informal.citep pytorch2019}[] and surveyed by
{Informal.citet baydin2018}[].

Fix an input $`x` of a differentiable map $`f`. The derivative $`Df(x)` sends a *tangent*, an input
perturbation, to the first-order change of the output. A *cotangent* $`w` assigns a scalar
sensitivity to output perturbations, and reverse mode pulls it back to the inputs. Under the
Euclidean inner products we use throughout, that pullback is the adjoint of the derivative, the
transposed Jacobian applied to $`w` (the program never builds the Jacobian matrix). Correctness of
reverse mode is the statement

$$`\operatorname{backward}(x,w) = Df(x)^{*}\,w`

for every cotangent $`w` and every input $`x` in the stated domain.

We prove it in four parts. The local rules are proved beside their operators, in
{srcDir "TorchLean/NN/Op"}[TorchLean/NN/Op] and layer directories such as `TorchLean/NN/Softmax`,
and the graph-level parts in {srcDir "TorchLean/NN/Tape"}[TorchLean/NN/Tape]:

1. *Local derivative correctness.* Each operator's forward-mode rule (its JVP) is the Fréchet
   derivative of its forward map, on a stated domain.
2. *Adjointness.* Each operator's backward rule (its VJP) is the adjoint of its JVP.
3. *Composition.* An induction over the graph shows that reverse accumulation, including the sums at
   shared values, preserves the adjoint law.
4. *Graph-level correctness.* Given the local derivative premises at one input, the reverse pass of
   the whole graph, and of the tape lowered from it, is the adjoint of the derivative of graph
   evaluation there.

Further theorems connect the proof graph to the tape the runtime records, assemble model blocks
such as Transformer layers, and hand the gradient to an optimizer update. The dependencies are:

```
-- Dependencies of the autograd correctness theorems, from
-- local rules to training.
local op derivative
  -> local JVP/VJP adjointness
  -> graph backprop correctness
  -> Fréchet derivative theorem
  -> model block theorem
  -> training step algebra
```

A theorem about a Transformer sublayer is assembled from local derivative rules, graph composition,
and the analytic bridge to the derivative of the denotation. The derivative theorems on this page
are stated over ℝ, and the algebraic ones (the pairing laws, tape lowering and the recorded tape)
hold in any scalar type of their stated class; none of them bounds rounding error. Executed `Float`
gradients need the separate error bounds of {ref "runtime-approximation"}[Runtime Approximation].

# Worked Examples

The autograd quickstart of {ref "autograd-walkthrough"}[Differentiation] prints two gradients that
we can derive by hand:

```terminal
# Print tensor and model gradients for the losses discussed
# below.
scripts/lake.sh exe torchlean quickstart_autograd
```

which prints

```terminal +output
== Differentiate a tensor function ==
mean(x^2) = 4.666667
d/dx       = [0.666667, 1.333333, 2.000000]

== Differentiate a model loss ==
loss     = 0.769887
gradient = [[1, 2]: [[-0.877432, 1.754865]], [1]: [-1.754865]]
```

The first differentiates $`x\mapsto\frac{1}{3}\sum_i x_i^2` at $`x=(1,2,3)`. Its value there is
$`14/3` and its gradient is $`\frac{2}{3}x=(2/3,4/3,2)`. The same computation in PyTorch:

```
# Differentiate the matching scalar mean-square loss in the
# comparison API.
import torch
x = torch.tensor([1., 2., 3.], requires_grad=True)
(x ** 2).mean().backward()
x.grad          # tensor([0.6667, 1.3333, 2.0000])
```

With the other two coordinates held fixed, the first component is a scalar derivative, and the
`autograd` tactic proves it:

```lean
-- Hold the other two squared entries fixed and
-- differentiate one input coordinate.
example (a b c : ℝ) :
    HasDerivAt (fun t : ℝ => (t ^ 2 + b + c) / 3)
      (2 * a / 3) a := by
  apply HasDerivAt.div_const
  autograd
```

The second half of the quickstart differentiates a single affine layer `y = W x + b` with two
inputs, one output and squared-error loss, at `x = [0.5, -1.0]` and `t = [0.25]`. The weights come
from a seeded initialization, but the weight gradient follows from the bias gradient and the input
alone. The bias gradient is $`\partial L/\partial b=2(y-t)`, and the weight gradient is that scalar
times the input:

$$`\nabla_W L = (2(y-t))\,x^\top = (-1.754865)\cdot(0.5,-1.0) = (-0.877432,\;1.754865),`

which agrees with the printed row, and $`L=(y-t)^2\approx0.769887` (the rounded printed gradient
doesn't recover every digit of the loss). For one weight, the chain rule is again a `HasDerivAt`
proof, this time in a parameter:

```lean
-- Apply the chain rule to the affine prediction and then
-- square the residual.
example (w₁ w₂ b t x₁ x₂ : ℝ) :
    HasDerivAt
      (fun w : ℝ => (w * x₁ + w₂ * x₂ + b - t) ^ 2)
      (2 * (w₁ * x₁ + w₂ * x₂ + b - t) * x₁) w₁ := by
  have residual : HasDerivAt
      (fun w : ℝ => w * x₁ + w₂ * x₂ + b - t) x₁ w₁ := by
    autograd
  simpa using residual.fun_pow 2
```

`autograd` composes Mathlib's derivative rules and checks the resulting formula; it doesn't estimate
a gradient from samples. Import `TorchLean.NN.Tactic.Autograd` to use it, and `autograd?` shows the
proof it found. For a named operation, register a proved derivative rule with `@[autograd]`, or an
identity to rewrite inside expressions with `@[autograd simp]`. Domain conditions remain proof
obligations.

These examples prove one gradient component each. The rest of the page proves the general
statement: a graph theorem that assembles local derivatives and adds the contributions of a value
used along several paths.

# Proof Obligations

In outline, PyTorch's eager autograd works as follows:

1. the eager engine records operations into a dynamic tape
2. each operation has a backward rule, either built in or registered by extension code
3. the engine traverses the tape in reverse and accumulates gradients
4. tests, numerical checks, and framework maintenance give confidence that the result is right.

JAX expresses the same algorithm as a functional transformation pipeline: `grad`, `vjp`, `jvp`,
`jit`, and lowering passes cooperate to produce differentiated programs and typed graphs. See the
PyTorch autograd overview at https://pytorch.org/docs/stable/autograd.html and JAX's autodiff guide
at https://jax.readthedocs.io/en/latest/automatic-differentiation.html for the user-facing version
of that workflow.

TorchLean uses the same algorithm, local derivative rules plus reverse accumulation, and replaces
the fourth item by named theorems:

- A registered backward rule becomes a local JVP/VJP or Fréchet derivative lemma for the op.
- A tape reversal becomes global tape soundness by induction over the graph.
- A scalar loss training step becomes a theorem about the loss seed and parameter update algebra.
- A model block (such as attention or an RNN cell) becomes a packaged theorem with stated
  hypotheses.

The derivative proof is then checked separately from the agreement of representations and of
arithmetic. A proof about a real-valued graph becomes a claim about executed gradients only once
those connections are supplied.

Local formulas are not enough on their own, as a graph computing $`x\,x` shows. Multiplication
receives two references to the same variable, and reverse accumulation adds its two local input
cotangents at that variable to obtain $`2x` for seed one. Keeping only one contribution would
produce a tensor of the right shape with the wrong value. The graph theorem handles this
accumulation uniformly, while the local derivative theorem shows that each of the two
contributions is correct.

# Local Derivative Rules

A local rule consists of a forward map, a JVP and a VJP, together with two theorems: the JVP is the
derivative of the forward map, and the VJP is adjoint to the JVP. Softmax is a good first example,
because its normalization denominator couples every output to every input. Its two API files are:

- {src "TorchLean/NN/Softmax/FDeriv.lean"}[
  TorchLean.NN.Softmax.FDeriv API]
- {src "TorchLean/NN/Softmax/Log.lean"}[
  TorchLean.NN.Softmax.Log API]

## Softmax And Log-Softmax

The softmax file defines `TorchLean.Vec.softmax`, `softmaxDerivCLM`, and `softmaxJVP`. The vector
softmax and its JVP are the tensor kernels `Tensor.softmax` and `Tensor.softmaxBackward` read in
Euclidean coordinates, with the closed forms `softmax_apply` and `softmaxJVP_apply`. The theorem
`softmaxJVP_eq_deriv` identifies the implemented JVP formula with the derivative formula, and
`TorchLean.Vec.hasFDerivAt_softmax` states the Fréchet derivative of the vector softmax. The
theorem `inner_softmaxJVP_comm` states that the softmax Jacobian is self-adjoint, which is why the
VJP can reuse the JVP formula. Both are proved once, for softmax under a fixed Boolean mask
(`Softmax.HardMask.hasFDerivAt_weights` and `Softmax.HardMask.inner_weightsDerivCLM`, which also
cover the zero row of a fully blocked mask): unmasked softmax is the case where every key is
allowed (`Vec.softmax_eq_weights`), and `softmaxDerivCLM` is that case's Jacobian.

The log-softmax file has the same structure with `TorchLean.Vec.logSoftmax`,
`TorchLean.Vec.logSoftmaxJVP`, and `logSoftmaxBackward`, the tensor log-softmax kernels in
Euclidean coordinates. Its theorem `logSoftmaxJVP_eq_deriv` gives the derivative formula, and
`inner_logSoftmaxJVP_logSoftmaxBackward` states that the JVP and the VJP are adjoint.

For softmax,

$$`s_i=\frac{e^{x_i}}{\sum_j e^{x_j}}.`

Perturbing one input changes its numerator and also the shared denominator, so the quotient rule
subtracts the $`s`-weighted mean of the input direction from each coordinate before multiplying by
$`s_i`:

$$`D\,\operatorname{softmax}(x)[dx]_i
=
s_i\left(dx_i-\sum_j s_j dx_j\right).`

For log-softmax, differentiating the outer logarithm cancels the leading $`s_i`, and the same
weighted mean remains:

$$`D\,\log\operatorname{softmax}(x)[dx]_i
=
dx_i-\sum_j \operatorname{softmax}(x)_j\,dx_j.`

Both formulas are JVPs. The softmax Jacobian is symmetric, so its VJP is the same formula with the
cotangent in place of the tangent. The log-softmax Jacobian is in general not symmetric: its VJP
subtracts the softmax vector times the sum of the cotangent entries. The adjointness theorem checks
that distinct reverse rule against the directional derivative above.

The comments in both files cite the PyTorch API reference for naming, not as proof sources:

- [PyTorch softmax docs](https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)
- [PyTorch log-softmax
  docs](https://pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html)

The documentation fixes what users expect the operation to mean, and Lean proves the derivative law
for TorchLean's mathematical definition.

## The Two Local Theorems

A new differentiable operator needs the same three objects as the softmax files:

```
-- Mathematical forward map.
def forward : Vec n -> Vec m := ...

-- Directional derivative used by the forward-mode view.
def jvp : Vec n -> Vec n -> Vec m := ...

-- Reverse rule used by backprop.
def vjp : Vec n -> Vec m -> Vec n := ...
```

and two theorems about them, both short enough to print in full. `Vec n` abbreviates
`EuclideanSpace ℝ (Fin n)`, the flat vector space on which {Informal.citet mathlib2020}[] provides
`HasFDerivAt` and `ContinuousLinearMap.adjoint`:

```lean (name := sfx)
-- The JVP is the derivative of the forward denotation.
#check @TorchLean.Vec.hasFDerivAt_softmax
```

```leanOutput sfx (whitespace := lax)
@hasFDerivAt_softmax : ∀ {n : ℕ} (x : TorchLean.Vec n),
  HasFDerivAt TorchLean.Vec.softmax x.softmaxDerivCLM x
```

Here `softmaxDerivCLM x` is the continuous linear map proposed as the derivative at `x`, and
`HasFDerivAt` asserts that it is the first-order approximation of `TorchLean.Vec.softmax` there.
The theorem holds at every vector `x`, so a caller has no differentiability condition to discharge.
This is a stronger statement than an expression written with `fderiv`, which by itself says nothing
about whether a proposed formula is correct.

```lean (name := lsfx)
-- The VJP is adjoint to the JVP.
#check @inner_logSoftmaxJVP_logSoftmaxBackward
```

```leanOutput lsfx (whitespace := lax)
@inner_logSoftmaxJVP_logSoftmaxBackward : ∀ {n : ℕ} (x dx δ : TorchLean.Vec n),
  inner ℝ (x.logSoftmaxJVP dx) δ = inner ℝ dx (x.logSoftmaxBackward δ)
```

The second theorem pairs the JVP with an arbitrary output cotangent `δ` and pairs `dx` with the
VJP. Equality for every `dx` and `δ` is the local adjoint law that the graph induction below
consumes.

Softmax outputs sum to one, so differentiating that constant sum shows that every output tangent
sums to zero. At $`n=2` this is a `ring` computation once $`s_1+s_2=1` is substituted:

```lean
-- Normalization makes the common-shift contribution cancel
-- from the summed JVP.
example (s₁ s₂ dx₁ dx₂ : ℝ) (h : s₁ + s₂ = 1) :
    s₁ * (dx₁ - (s₁ * dx₁ + s₂ * dx₂))
      + s₂ * (dx₂ - (s₁ * dx₁ + s₂ * dx₂)) = 0 := by
  have hs : s₂ = 1 - s₁ := by linarith
  subst hs
  ring
```

Each tangent coordinate is $`s_i(dx_i-\langle s,dx\rangle)`, and the $`s`-weighted average of
$`dx_i-\langle s,dx\rangle` is zero by construction. Since the softmax Jacobian is symmetric, its
VJP also has zero sum, and a backward rule that violates this can't be the adjoint of the softmax
derivative. Zero sum is an invariant of the rule; the cotangent itself isn't a probability vector.

## From Vector Functions To Tensor Kernels

The two theorems above are about analytic vector functions. We define `Tensor.softmax` in the
specification layer on tensors, in the numerically stable max-shifted form, so a third file
(`TorchLean.NN.Softmax.Correctness`) connects them: it identifies each fiber of `Tensor.softmax`
along an axis with `TorchLean.Vec.softmax` and each fiber of the specification backward rule with
`softmaxJVP`. `TorchLean.Op.softmax_backward_eq_adjoint` then proves, at every shape and axis, that
the forward map of the softmax arm has the fiberwise softmax derivative and that its backward rule
is the vector-Jacobian product. Log-softmax has the analogous theorem, with its backward kernel
applied to the saved log-softmax output instead of the input. Without this step, a theorem about
`TorchLean.Vec.softmax` would say nothing about the kernel the runtime lowers.

```lean (name := agSpecBridge)
-- Connect the stable specification’s forward function and
-- its actual backward formula.
#check @TorchLean.Op.softmax_backward_eq_adjoint
```
```leanOutput agSpecBridge (whitespace := lax)
@TorchLean.Op.softmax_backward_eq_adjoint : ∀ {s : TorchLean.Shape} (dim : Fin s.rank)
  (x δ : TorchLean.Tensor ℝ s),
  HasFDerivAt (fun y => (((TorchLean.Op.softmax dim).rule?.get ⋯).forward (y, ())).1)
      (fiberwiseCLM (TorchLean.Shape.Coord.axisEquiv ↑dim) fun r =>
        ((fiberCLM (TorchLean.Shape.Coord.axisEquiv ↑dim) r) x).softmaxDerivCLM)
      x ∧
    (((TorchLean.Op.softmax dim).rule?.get ⋯).backward (x, ()) (δ, ())).1 =
      (ContinuousLinearMap.adjoint (fderiv ℝ (fun y =>
        (((TorchLean.Op.softmax dim).rule?.get ⋯).forward (y, ())).1) x))
        δ
```

`Coord.axisEquiv dim` splits a coordinate into its index along `dim` and the remaining
coordinates, `Tensor.fiberCLM` reads the fiber of a tensor along `dim` as a Euclidean vector, and
`Tensor.fiberwiseCLM` applies one linear map to every fiber. The second conjunct identifies the
specification backward kernel with the VJP of the specification forward kernel, max shift
included.

Over the reals, subtracting the same maximum from all inputs cancels between numerator and
denominator and leaves softmax unchanged. That equality lets the derivative transfer even at inputs
where the maximum itself isn't differentiable. The statement concerns the kernel over `ℝ`; rounding
in an executable scalar type needs a separate approximation proof.

The two-coordinate computation above gives an invariant of the softmax JVP: since the probabilities
sum to one, the tangent of their sum is zero, so a perturbation redistributes mass between entries
without changing the total to first order. Separately, adding the same scalar to every input score
leaves softmax unchanged, so a constant input tangent is annihilated. Both follow from the
derivative formula and are useful checks on its indexing, but neither characterizes the full
derivative.

## Attention, LayerNorm And BatchNorm

The same pattern applies to three layer-level specifications. For scaled dot-product attention,
`TorchLean.Op.scaledDotProductAttention_prod_backward_eq_adjoint` identifies the stored backward of
the attention operator with the adjoint derivative of `TorchLean.Tensor.scaledDotProductAttention`,
at every leading shape, mask, softmax schedule and scale. `innermost_allTrueMask` shows that the
masked and unmasked code paths agree when every position is allowed. For LayerNorm,
`outputCLM_evalVec_graph` identifies the graph output with `Tensor.layerNorm`, and
`TorchLean.LayerNorm.jvp_backward_adjoint` shows that the specification backward rule is adjoint
to the specification JVP in all three cotangents. For BatchNorm,
`TorchLean.BatchNorm.hasFDerivAt_forwardVec` and `fderiv_forwardVec_eq_jvp` prove that the
specification map is differentiable and that its derivative equals `TorchLean.BatchNorm.jvp`,
wherever the spatial shape has a single position or every channel has a nonzero sum of its
variance and `ε`, which every `0 < ε` gives.

```lean (name := layerLevel)
-- Forward equality, analytic derivative and adjointness
-- for three layers.
open TorchLean.Op in
#check @scaledDotProductAttention_prod_backward_eq_adjoint
#check @innermost_allTrueMask
#check @outputCLM_evalVec_graph
#check @TorchLean.LayerNorm.jvp_backward_adjoint
#check @TorchLean.BatchNorm.hasFDerivAt_forwardVec
#check @TorchLean.BatchNorm.fderiv_forwardVec_eq_jvp
```

```leanOutput layerLevel (whitespace := lax)
@innermost_allTrueMask : ∀ {α : Type} [inst : TorchLean.Storage α] [inst_1 : TorchLean.Context α]
  {nQ nK : ℕ} (scores : TorchLean.Tensor α [nQ, nK]),
  innermost scores (some (full [nQ, nK] true)) = innermost scores
```

The mask lemma quantifies over every score tensor of the two stated dimensions, in every scalar
type. Its equality concerns forward values: an all-true Boolean mask permits every entry, so it
produces the ordinary row softmax. The statement involves no derivative and no native execution.
Other masks need their own semantic and derivative results, including the convention for a fully
blocked row.

The attention theorem takes the query, key and value, the frozen scale and an arbitrary output
cotangent. Its conclusion identifies the operator's returned cotangents, on the L2 product of the
three inputs, with the adjoint derivative of the specification at that input. LayerNorm's forward
theorem assumes positive row and column counts and concludes that the selected graph output equals
the specification output, an equality that holds independently of differentiability. LayerNorm's
adjoint theorem pairs the input, scale and bias tangents with their three returned cotangents;
epsilon is an argument there, with no positivity hypothesis in that algebraic identity.

BatchNorm's two declarations supply the analytic step. They require a well-formed input shape and,
unless the spatial shape has a single position, a nonzero sum of variance and epsilon in every
channel. They differentiate jointly in input, scale and bias, and identify the derivative applied
to a tangent triple with `TorchLean.BatchNorm.jvp`. Where that sum is negative the real square root
makes the channel zero nearby, and a positive epsilon always gives a positive sum. Together with the
backward adjoint identity below, these theorems justify the reverse rule of that specification.

## Convolution And The BatchNorm Adjoint

Convolution and BatchNorm have no separate one-, two- and three-dimensional proof families.
`Tensor.conv` takes its layout as `Shape.ConvDims` and its stride, padding and dilation as functions
on its spatial axes, and BatchNorm takes a spatial `Shape`, so the same theorems cover sequences,
images, volumes and higher-dimensional grids.

For convolution, {src "TorchLean/NN/Op/Conv.lean"}[the convolution proofs] first prove the two
transpose identities: pairing a convolution with a cotangent gives the cotangent's
`Tensor.convBackwardInput` paired with the input, and its `Tensor.convBackwardWeight` paired with
the kernel. `TorchLean.HasPullbackAt.conv` turns them into the product rule. Its derivative is the
sum of the convolution with the kernel tangent and the convolution with the input tangent, and the
input and kernel cotangents are the two gradients. It holds at every geometry the forward accepts:
its only hypothesis is the validity condition `Shape.ConvDims.Valid` that `Tensor.conv` itself
takes, with nothing on the padding. `TorchLean.Op.conv_prod_backward_eq_adjoint` then proves that
the three tensors returned by the backward of `Op.conv` (a kernel gradient, a bias gradient and an
input gradient) are the adjoint of the derivative of its forward on the L2 product of kernel, bias
and input.

In the {src "TorchLean/NN/Norm/BatchNorm.lean"}[BatchNorm proof], the forward differential includes
the dependence of the batch mean and variance on every value in the channel, and
`TorchLean.BatchNorm.jvp_backward_adjoint` proves that the implemented reverse rule for the input,
learned scale and learned bias is adjoint to that full differential.

```lean (name := agConvBn)
-- Separate convolution differentiability from the algebraic
-- adjoint identities.
#check @TorchLean.HasPullbackAt.conv
#check @TorchLean.Op.conv_prod_backward_eq_adjoint
#check @TorchLean.BatchNorm.jvp_backward_adjoint
```
```leanOutput agConvBn (whitespace := lax)
@TorchLean.BatchNorm.jvp_backward_adjoint : ∀ {channels : ℕ} {sSpatial : TorchLean.Shape}
  (x tangent gradOutput : TorchLean.Tensor ℝ (TorchLean.Shape.dim channels sSpatial))
  (gamma dgamma beta dbeta : TorchLean.Tensor ℝ [channels]) (epsilon : optParam ℝ
    TorchLean.normalizationEpsilon)
  [(TorchLean.Shape.dim channels sSpatial).IsPositive],
  (TorchLean.BatchNorm.jvp x tangent gamma dgamma beta dbeta epsilon).dotProduct gradOutput =
    have backward := TorchLean.BatchNorm.backward x gamma gradOutput epsilon;
    tangent.dotProduct backward.input + dgamma.dotProduct backward.scale +
      dbeta.dotProduct backward.bias
```

For a layer with several parameters, the convolution adjoint statement shows clearly what "the
backward pass is a transpose" means. The adjoint of the derivative sends an output cotangent to one
cotangent per argument, and the theorem equates that triple with the one the backward of `Op.conv`
returns, component by component. A backward rule with the right kernel gradient and a wrong bias
gradient fails this equation for some output cotangent. Because the identity is required for every
cotangent, an error can't pass because one test direction happens to hide it, and so the statement
works as a specification.

Both adjoint identities name the components of the backward result. The backward of `Op.conv`
returns the kernel, bias and input gradients in the order of its arguments, and BatchNorm's
`Normalization.Gradients` supplies `input`, `scale` and `bias`. Each component is paired with the
argument it differentiates.

`Op.conv_prod_backward_eq_adjoint` assumes only that the geometry is valid
(`Shape.ConvDims.Valid`), a hypothesis that every `Op.conv` carries in its type. BatchNorm's printed
adjoint identity is algebraic and has no premise on `epsilon`, while the analytic theorems above
need a nonzero sum of variance and epsilon in every channel (or a single spatial position). An
`optParam` supplies a default when the argument is omitted, but it establishes no connection to the
epsilon chosen by a particular runtime call.

The joint convolution derivative has three terms. Perturbing the kernel with the input fixed gives
convolution with the kernel tangent, perturbing the input with the kernel fixed gives convolution
with the input tangent, and perturbing the bias contributes its broadcast tangent. When kernel and
input are perturbed together, their product also has a term containing both perturbations, but it
is second order and doesn't belong to the derivative. The analytic theorem justifies this
first-order decomposition, and the adjoint identity regroups its three terms into the returned
gradients.

## Operator Certificates

In the operator table, these statements are attached to the operator's arm of `Op.rule?`, the rule
the runtimes execute. `@[op_cert Op.<operator> <kind>]` on a theorem registers it as a certificate
of that operator. The attribute checks that the statement mentions the arm's rule, and the kind
says what the theorem claims:

- `algebraic`: the pullback is adjoint to a tangent map, such as the rule's own forward-mode map
  `jvp?`, with no claim that this map is a derivative
- `derivative`: a Fréchet derivative and its adjoint
- `convention`: a rule fixed by an AD convention, as for `detach` or a subgradient
- `prepared`: a compact pullback returns the dense one
- `roundoff`: a floating-point error bound
- `enclosure`: an interval encloses the operator's real forward value
- `forward`: an equation for the operator's forward map.

For `derivative` the attribute checks the statement against one proposition, `DerivCert f x δ v`:
the operator's forward `f` is differentiable at `x`, and the stored backward `v` of `δ` is the
adjoint of its derivative. `enclosure` and `forward` statements are also checked against their
forms. For `algebraic`, `convention`, `prepared` and `roundoff` the attribute doesn't check that
the statement says what its kind says. {src "TorchLean/NN/Op/Softmax.lean"}[The softmax
certificates] state the derivatives of `softmax` and `logSoftmax` at every shape and axis, and that
each rule's forward-mode map `jvp?` is adjoint to its backward. `#op_certs` lists the certificates
of one operator:

```lean (name := agOpCerts)
-- The certificates of the softmax arm.
#op_certs TorchLean.Op.softmax
```
```leanOutput agOpCerts (whitespace := lax)
TorchLean.Op.softmax: [derivative TorchLean.Op.softmax_backward_eq_adjoint,
  algebraic TorchLean.Op.softmax_jvp_adjoint]
```

Both state the arm at every shape and axis. The algebraic certificate concerns the rule's two linear
maps alone and needs no derivative, so it holds wherever the rule runs.

The distinction matters at a ReLU kink. A theorem phrased as a Fréchet derivative at a point must
either avoid coordinates where the pre-activation is zero or state a subgradient convention in a
separate theorem. The table does both. The derivative certificate of `relu` assumes that no entry is
zero. Its convention certificate states the stored backward at every input: the cotangent where the
entry is positive and zero elsewhere, which at a kink is the cotangent times the left derivative.

```lean (name := agReluCerts)
-- The certificates of the ReLU arm.
#op_certs TorchLean.Op.relu
```
```leanOutput agReluCerts (whitespace := lax)
TorchLean.Op.relu: [derivative TorchLean.Op.relu_backward_eq_adjoint,
  algebraic TorchLean.Op.relu_jvp_adjoint,
  convention TorchLean.Op.relu_backward_eq]
```

`copysign`, `fmax`, `fmin` and `atan2` have derivative certificates on the exact set where the
derivative exists. `maximum` and `minimum` have theirs off ties, and at a tie their convention
certificates give each input half of the cotangent.

Over the reals, the gradient of every value input of every operator with a rule must have a
`derivative` certificate, taken in all the value inputs together. The one exemption is a rule that
declares its backward a surrogate, as `Op.straightThrough` does. Up to unfolding, each certificate
states `DerivCert f x δ v` for the operator's forward and stored backward, which `op_cert` checks on
registration. A certificate holds at the points its hypotheses name, such as nonzero divisors for
division, positive arguments for `igamma` and `igammac`, `s > 1` with `q > 0` for `zeta`, and
positive `a` and `b` with `x ∈ (0, 1)` for `betainc` (`Op.special`). `scripts/checks/Library.lean`
fails when a gradient has no such certificate. `cat`, whose inputs are mapped from a list, has
`Op.cat_backward_eq_adjoint`.

The operator names differ, but the contract is the same for all of them. A runtime rule doesn't
count as proved merely because it returns a tensor of the right shape. It needs a mathematical
forward function, a derivative statement, and an adjointness statement that lets the graph theorem
compose the local rule with the surrounding nodes.

## Proving Backward Passes With `op_deriv`

The tactic `op_deriv` in {src "TorchLean/NN/Tactic/OpDeriv.lean"}[`OpDeriv.lean`] proves
statements of this form for programs outside the table. `fun_prop` composes the `HasPullbackAt`
rules of the operators, the rule set `OpDeriv` supplies the scalar derivatives, and the tactic
compares the backward in the goal with the composed pullback up to the order of products and the
grouping of sums. Here it proves the backward pass of softplus applied entrywise:

```lean (name := agOpDeriv)
section
open TorchLean

theorem apSoftplusPullback {s : Shape}
    (x δ : Tensor ℝ s) :
    DifferentiableAt ℝ
        (fun y : Tensor ℝ s => Tensor.map
          (fun a => Real.log (1 + Real.exp a)) y) x ∧
      δ * Tensor.map
          (fun a => Real.exp a / (1 + Real.exp a)) x =
        (fderiv ℝ (fun y : Tensor ℝ s => Tensor.map
          (fun a => Real.log (1 + Real.exp a)) y) x).adjoint
          δ := by
  op_deriv

#print axioms apSoftplusPullback

end
```
```leanOutput agOpDeriv (whitespace := lax)
'apSoftplusPullback' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The proof is checked by Lean's kernel, so a gap in the tactic can make it fail on a true goal but
never prove a false one. A wrong backward pass fails with the equations the tactic couldn't close,
and some true goals fail too, such as some real powers, `y / y` and `fmax y y`. Like the
certificates, these theorems concern real arithmetic and bound no rounding error. For custom tensor
computations, `Program.gradient` derives a gradient program, and `Expr.gradient_eq_adjoint` proves
over the reals that the gradient kernel computes the adjoint of the derivative where the evaluation
is regular.

# Composition: The Adjoint Law On Graphs

`LawfulNode` states the adjoint law for one operation, and `Graph.jvpCtx_backpropCtx_adjoint`
extends it to a graph whose nodes share earlier values. The graph, node data and typed indices are
defined in {src "TorchLean/NN/Tape/Graph.lean"}[Tape/Graph.lean],
{src "TorchLean/NN/TypedGraph/Data.lean"}[TypedGraph/Data.lean], and
{src "TorchLean/NN/TypedGraph/Idx.lean"}[TypedGraph/Idx.lean].

The proof uses seven objects:

- `TensorPack`: a typed tuple of tensors indexed by a list of shapes. It carries model state,
  inputs and cotangents without introducing another tensor representation.
- `Idx`: a pointer into a context, carrying the needed proof data.
- `NodeData`: forward, JVP and VJP data for one local operation.
- `LawfulNode`: a node together with its local inner-product law.
- `GraphData`: executable graph data built by appending nodes, each referring to earlier values.
- `Graph`: a graph whose nodes can share earlier values and carry local proof obligations.
- `Graph.jvpCtx_backpropCtx_adjoint`: the global inner-product theorem.

For an input context `x`, let `dx` be a tangent of the same shape and `seed` a cotangent for the
context returned by graph evaluation. `Graph.jvpCtx_backpropCtx_adjoint` states the pairing
identity

$$`\langle \operatorname{jvp}_G(x, dx), seed\rangle = \langle dx, \operatorname{backprop}_G(x,
seed)\rangle`

A tangent `dx` pushed forward through the graph and paired with an output cotangent gives the same
scalar as `dx` paired with the cotangent that reverse accumulation produces. The proof obligation
is compositional: each node must satisfy its local adjoint law, and induction over `Graph` shows
that reverse accumulation preserves the pairing through the whole graph. The identity relates the
supplied JVP and reverse rules to each other; the next section supplies the further fact that the
JVP is a derivative.

For a linear example, take a graph whose forward map is a $`2\times2` matrix $`A`. The forward
sensitivity is $`dx\mapsto A\,dx`, the reverse rule is $`seed\mapsto A^\top seed`, and the adjoint
law says that the two pairings agree:

```lean
-- Expand both inner products to verify the transpose
-- identity for a two-by-two matrix.
example (a b c d x₁ x₂ y₁ y₂ : ℝ) :
    (a * x₁ + b * x₂) * y₁ + (c * x₁ + d * x₂) * y₂
      = x₁ * (a * y₁ + c * y₂)
        + x₂ * (b * y₁ + d * y₂) := by
  ring
```

The left-hand side pushes `x` forward and pairs the result with `y`, and the right-hand side pairs
`x` with `y` pulled back. Read coefficientwise, the right-hand side shows why a reverse pass is a
transpose: the first input cotangent is $`a y_1+c y_2`, from the first *column* of $`A`, and the
second is $`b y_1+d y_2`. `Graph.jvpCtx_backpropCtx_adjoint` is the compositional form of this
statement, with the induction over `Graph` in place of `ring`.

PyTorch's engine walks a dynamic graph in reverse and accumulates cotangents into inputs.
TorchLean's algebraic graph performs the same accumulation, and its graph object carries enough
structure for Lean to prove that the accumulation is sound for every input context in the supported
fragment.

# Graph-Level Correctness

The pairing law alone doesn't establish that the JVP differentiates the forward function. Take the
scalar function $`f(x)=x^2` and set both its JVP and its VJP to zero: their pairings agree for every
tangent and cotangent, so the adjoint identity holds, yet at $`x=1` the derivative is
multiplication by two. The {src "TorchLean/NN/Tape/RealGraph/FDeriv.lean"}[Fréchet derivative
theorem] supplies the missing analytic statement: the proposed linear map approximates the change
of the forward function to first order, with a remainder negligible relative to the input
perturbation.

That file vectorizes shaped tensor contexts into Euclidean spaces and connects three views:

- shaped tensors: `Tensor Real s`, `TensorPack Real Gamma`
- flat Euclidean vectors: `CtxVec Gamma`, `TorchLean.TensorPack.toVec`, `TorchLean.TensorPack.ofVec`
- analytic derivatives: `HasFDerivAt`, `fderiv`, and `ContinuousLinearMap.adjoint`.

The main theorem is `TorchLean.Tape.Graph.backpropVec_eq_fderiv`, stated for the algebraic graph at
scalar type `Real` with its environment fixed:

> If every node in the graph has the stated Fréchet derivative at the values it receives from an
> input, then graph backprop at that input equals the adjoint of the Fréchet derivative of graph
> evaluation there.

The hypothesis is pointwise (`TorchLean.Tape.GraphData.FDerivCorrectAt`) because ReLU,
normalization, division, logarithms and square roots all have domain restrictions or points of
nondifferentiability. TorchLean states the local smoothness or nonzero conditions that the graph
being differentiated needs. A graph whose nodes are differentiable everywhere
(`TorchLean.Tape.GraphData.FDerivCorrect`) meets the hypothesis at every input through
`TorchLean.Tape.GraphData.FDerivCorrect.at`.

Flattening the typed context is a change of representation, not a change in which variables are
differentiated. Each tensor contributes its coordinates to the Euclidean space, and unflattening
recovers the same tensor positions and shapes, so Mathlib's derivative and adjoint APIs apply to a
heterogeneous parameter pack. The coordinate order must be the same on the tangent and cotangent
sides: transposing a matrix representation in one order and interpreting the result in another
would describe a different pullback. The context conversion lemmas let the graph theorem move
between the representations with that correspondence proved.

## A Numerical Check Of The Adjoint Identity

Let `J` denote the Jacobian of the forward map at the chosen input. A numerical check of the
adjoint identity compares two scalar pairings:

$$`\langle J u,\, w\rangle = \langle u,\, J^\top w\rangle`

for every tangent $`u` at the input and every cotangent $`w` at the output. TorchLean can run both
sides. `autograd.jacfwd` pushes forward once per input coordinate and assembles the Jacobian
tensor, and `autograd.vjp` runs the reverse pass once against a cotangent and returns $`J^\top w`.
The two traversals share graph construction, forward operations and local derivative definitions,
so their agreement can miss an error in a shared local rule.

The map below is deliberately non-diagonal: squaring and then multiplying by a mean couples every
output to every input, so an index error in a transpose wouldn't cancel.

```lean (name := apAdj)
section
open TorchLean
open scoped TorchLean.Einops

-- f(x) = exp(x) * mean(x^2). The mean makes the Jacobian
-- dense: every output reads every input.
def apAdjMap :
    autograd.TensorFunction [3] [3] := fun x => do
  let squared ← nn.functional.square x
  let scaleFactor ← nn.functional.mean squared
  let curved ← Ops.apply .exp (x, ())
  nn.functional.mul curved scaleFactor

def apAdjPoint : Tensor Float [3] := [0.4, -0.7, 1.1]

-- An arbitrary tangent and cotangent. Over ℝ the
-- identity holds for every pair.
def apAdjTangent : Tensor Float [3] := [1.0, 0.5, -2.0]

def apAdjCotangent : Tensor Float [3] := [0.25, -1.5, 2.0]

#eval show IO Unit from do
  let jacobian ← autograd.jacfwd apAdjMap apAdjPoint
  let pullback ←
    autograd.vjp apAdjMap apAdjPoint apAdjCotangent
  let pushed : Tensor Float [3] :=
    einsum jacobian, apAdjTangent
      "output input, input -> output"
  let forward := Tensor.dot pushed apAdjCotangent
  -- Reverse side: one backward pass, then one dot product.
  let reverse := Tensor.dot apAdjTangent pullback
  IO.println s!"forward    = {forward}"
  IO.println s!"reverse    = {reverse}"
  IO.println s!"difference = {forward - reverse}"
  IO.println s!"equal      = {forward == reverse}"

end
```
```leanOutput apAdj
forward    = -15.528866
reverse    = -15.528866
difference = 0.000000
equal      = true
```

For this input and this tangent and cotangent, the two scalars are equal as `Float`s. That exact
agreement depends on these particular binary64 computations. Over ℝ the theorem applies to every
direction under its hypotheses, but it doesn't promise bitwise equality between floating-point sums
evaluated in different orders. A general numerical claim needs local error bounds and a graph-level
approximation theorem, as in {ref "runtime-approximation"}[Runtime Approximation]. The run is a
useful check of indexing and accumulation, while errors shared by both traversals can still escape
it.

# The Lowered Tape

The tape-lowering correctness theorem holds for every algebraic graph: its scalar type is an
abstract commutative semiring, and each node may read a non-differentiable environment. It
identifies the reverse pass of the lowered tape with the graph's reverse accumulation, and the
derivative theorem of the previous section identifies that accumulation, at scalar type `Real` and
a fixed environment, with the adjoint derivative.
{src "TorchLean/NN/Tape/Lowering/FDeriv.lean"}[
TorchLean.NN.Tape.Lowering.FDeriv] composes the two for one graph and one environment.

On the algebraic side, the reverse pass returns cotangents for the inputs and for every intermediate
value, while the analytic theorem needs only the input cotangent. The left half of `Pack.split`
selects that input prefix, and `takeLeft_backpropAllCtx` proves that it equals the inputs-only
reverse pass of the derivative theorem.

Over `Real`, the theorem below connects the dense tape result to the adjoint derivative; the fixed
environment and the differentiability hypothesis appear in its signature:

```lean (name := agLink)
-- The derivative premise is local to the input `x`.
#check @backwardDenseFrom_eq_fderiv
```
```leanOutput agLink (whitespace := lax)
@backwardDenseFrom_eq_fderiv : ∀ {Δ : Type} {Γ : List TorchLean.Shape}
  {ss : TorchLean.SnocList TorchLean.Shape}
  (g : TorchLean.Tape.Graph Δ Γ ss)
  (x : TorchLean.TensorPack ℝ Γ) (d0 : Δ) (seed : TorchLean.TensorPack ℝ (Γ ++ ↑ss))
  (hg : g.toData.FDerivCorrectAt d0 x.toVec),
  (g.toData.toTape x d0).1.backwardDenseFrom seed.erase =
      Except.ok (g.toData.backpropAllCtx x d0 seed).erase ∧
    TorchLean.TensorPack.toVec (TorchLean.Pack.split (g.toData.backpropAllCtx x d0 seed)).1 =
      (ContinuousLinearMap.adjoint (fderiv ℝ (g.toData.evalVec d0) x.toVec))
        seed.toVec
```

Here `g` is an algebraic graph over `Real`, `x` its typed input context, `d0` its fixed
environment, and `seed` a cotangent for the full evaluated context `Γ ++ ss`, which includes the
input prefix and the intermediate values. To differentiate a loss attached only to the final
output, put its seed in that output slot and zeros in the other slots. Because the environment is
held fixed, a parameter to be differentiated must be part of the input context. The conclusion is a
conjunction:

1. compiling `g` and running `Tape.backwardDenseFrom` succeeds with the graph's full reverse
   context
2. the input prefix of that context, after flattening, is
   $`(\operatorname{fderiv}\,\operatorname{eval}(x))^\dagger seed`.

`TorchLean.Tape.GraphData.FDerivCorrectAt` asks for the node derivative rules only along the
evaluation at the given input, so the graph may contain operators whose derivatives exist only on
part of their domain. A graph whose rules hold everywhere (`TorchLean.Tape.GraphData.FDerivCorrect`)
supplies the hypothesis at every input as `hg.at (TorchLean.TensorPack.toVec x)`.

This point-local form matters for piecewise operations: the local derivative conditions are needed
at the values this execution reaches, not at every possible input. That justifies an ordinary
derivative inside a fixed ReLU region, but it doesn't turn the slope selected at a kink into a
Fréchet derivative there. The analytic premise still has to hold at the point where the theorem is
applied.

For a softmax classifier $`forward(x) = softmax(Wx + b)`, the scalar loss supplies an output
cotangent $`seed = dL/dforward`, and the reverse pass returns the input and parameter cotangents
$`dL/dx`, $`dL/dW`, and $`dL/db`. To obtain all three, `x`, `W` and `b` must all be part of the
differentiated input context. Composing the loss seed with the adjoint of the forward map gives the
corresponding derivatives of the loss.

These are theorems about the exact tape instantiated over `Real`. A Lean `Float` or CUDA run needs
an additional numerical-refinement argument, which {ref "runtime-approximation"}[Runtime
Approximation] develops as a separate layer rather than folding it into the exact derivative claim.

# The Recorded Tape

The algebraic and Fréchet-derivative theorems concern mathematical graphs, and the runtime autograd
engine is a separate object. A link layer relates executed reverse graphs to proof graphs:

- {src "TorchLean/NN/Tape/Lowering.lean"}[runtime/autograd link core]
- {src "TorchLean/NN/Tape/Lowering/BackwardGraph.lean"}[backward graph link]
- {src "TorchLean/NN/Tape/Lowering/Accumulation.lean"}[accumulation invariants]

These files prove agreement of representations, not new derivative formulas: the runtime graph,
its saved forward values and its accumulation discipline can be read as the proof-level graph when
the required invariants hold.

Every registered operator is recorded on the CPU tape through one function, `TorchLean.Tape.apply`.
It reads the operator's rule from `Op.rule?`, checks the attributes and input values, prepares the
node with the flags of the parents that need a gradient, and records it. In
{src "TorchLean/NN/Tape/Apply/Correctness.lean"}[the tape-apply proofs] we state once, for every
operator, what a successful call records: the rule's forward value at the next node id, and a
backward that sends the rule's pullback to each input that needs a gradient.
`Tape.apply_backward_eq_filter` states that the recorded backward is the backward of the node
prepared with every input flagged, with the contributions to parents that need no gradient removed.
`Tape.apply_backwardDenseFrom` states that replacing the recorded backward by that node's backward
leaves the reverse sweep unchanged. Each way the call can fail is a theorem with its error (such as
`Tape.apply_of_rule?_eq_none` when the scalar has no rule for the operator), and
`Tape.exists_apply_eq_ok` states that the call succeeds when none of them occurs. These theorems,
together with a certificate of the arm, describe the recorded node.

A new runtime node is audited at the same granularity:

- local derivative theorem for the mathematical operator
- runtime link theorem that the recorded node carries the same forward/VJP structure
- finite precision or backend theorem if the runtime scalar path is not the ideal real path.

A claim about executed gradients names each of these layers:

```
-- Runtime transfer needs the same forward function and the
-- same selected reverse rule.
ideal VJP theorem
  + runtime graph/link invariant
  + scalar/runtime approximation bridge
  = claim about executed gradients
```

Without the middle step we only have a theorem about the proof graph, and without the last one only
a theorem about ideal arithmetic.

# MLP Gradients

The {src "TorchLean/NN/FDeriv.lean"}[MLP derivative API] instantiates the general theorem for a
two-layer ReLU network over `ℝ`:

- `affine` for an affine layer on Euclidean vectors
- `mlp` for the network Linear, ReLU, Linear, and `mlpDerivCLM` for its chain-rule derivative
- `hasFDerivAt_mlp`, which shows that `mlpDerivCLM` is the Fréchet derivative of `mlp` where no
  hidden pre-activation is zero
- `TorchLean.Tape.AdjointOp.mlp_backward_eq_fderiv`, which equates the spec-level backward pass
  with the adjoint of that derivative.
- `TorchLean.Vec.mlp_vectorToVec`, which shows that `mlp` on Euclidean vectors is the
  specification forward `TorchLean.MLP.forward`
- `TorchLean.MLP.vjpOp_backward_eq_fderiv` in {src "TorchLean/NN/FDeriv/MLP.lean"}[the MLP gradient
  API], which shows that the backward pass of the executable input VJP `TorchLean.MLP.vjpOp` is
  the adjoint of the derivative of `mlp`; the parameter gradients of the model come from the
  autograd tape.

The theorem has the form

$$`\operatorname{backward}(x,\delta)
=
\left(D f(x)\right)^{\!*}\delta`

For parameters $`\theta` and a scalar loss $`L(\theta)=\ell(f_\theta(x),t)`, the chain rule gives
the parameter gradient the same form:

$$`\nabla_\theta L(\theta)
=
\left(D_\theta f_\theta(x)\right)^{\!*}\nabla_y \ell(y,t).`

The theorem assumes that the pre-activation is nonzero at every hidden coordinate. Runtime systems
usually leave that condition implicit, and PyTorch chooses a subgradient convention at zero, while
the real-analysis statement names the differentiability condition.

The theorem proves the ideal real-valued MLP gradient. A float32 training run connects to it
through a finite-precision bridge, the subject of {ref "runtime-approximation"}[Runtime
Approximation] and the {srcDir "TorchLean/Verify/RuntimeApprox/"}[runtime approximation proof API].

Nonzero hidden pre-activations are sufficient for composing the ReLU derivative rules, but not
necessary for every complete model to be differentiable: a later computation could cancel a kink,
and such a cancellation would need its own proof about the composite function. The local-rule
approach uses conditions that can be checked at each node and composed uniformly, which is both
the strength and the limit of the nonzero hypotheses in the MLP result.

# Attention, Transformers, And Recurrent Cells

For attention, Transformer and recurrent blocks, the model-level APIs compose the local and graph
theorems. Each result keeps the hypotheses of the operations it uses, and connecting the runtime of
a complete model remains a separate obligation.

The theorems are in:

- {src "TorchLean/NN/Op/Attention.lean"}[attention operators API]
- {src "TorchLean/NN/Norm/LayerNorm.lean"}[LayerNorm API]
- {src "TorchLean/NN/TypedGraph/GraphM/Programs.lean"}[smooth programs API], with the
  Transformer encoder and decoder layers and the recurrent cells

Coverage is theorem by theorem: a proof about an operator doesn't imply that every runtime
registration, backend kernel, mask convention or whole-model unroll has been connected to it.

For attention, the scaled dot-product form of {Informal.citet transformer2017}[], the certificates
are those of the operators. `TorchLean.Op.multiheadAttention_backward_eq_adjoint` proves that the
stored backward of fused multi-head self-attention is the adjoint of its derivative jointly in the
input and the four projections, at every Boolean mask and leading shape. The head split reshapes
`[n, numHeads * headDim]` to `[n, numHeads, headDim]` and exchanges the token and head axes, as the
executable specification does. `TorchLean.Op.attentionFromScores_prod_backward_eq_adjoint` covers
attention after the score product, so a score bias or another score map composes in front of it. A
row without an allowed key has constant zero weights.

The Transformer layers are proved on the graphs the recorder builds, not on hand-built proof graphs.
`TorchLean.TypedGraph.GraphM.KeepsSmooth` says that recording a builder keeps every node's pullback
the adjoint of its derivative, and `TorchLean.TypedGraph.vjp_eq_fderiv_of_keepsSmooth` turns it
into the reverse-pass theorem of every graph lowered from the builder. The smooth programs API
proves `KeepsSmooth` for the LayerNorm sublayer, the feed-forward network at every activation that
keeps smoothness, the general and fused multi-head attention and self-attention, and for
`Transformer.EncoderLayer.forward` and `Transformer.DecoderLayer.forward` in either order of
normalization, with or without RoPE at every rotary table, without dropout or RMS normalization and
at a positive epsilon. So `TorchLean.Transformer.EncoderLayer.vjp_eq_fderiv` and
`TorchLean.Transformer.DecoderLayer.vjp_eq_fderiv` identify the reverse pass of the recorded layer
with the adjoint of the derivative of its output at every input and seed; the post-norm block of
Vaswani et al. is the case `normalizeFirst := false`.
`TorchLean.nn.Sequential.transformerEncoderLayer.vjp_eq_fderiv` states the same for the layer of
`nn.transformerEncoderLayer` at every configuration whose activation keeps smoothness.
`TorchLean.TypedGraph.backpropVec_eq_fderiv_of_keepsSmooth` gives the same for the reverse pass of
the whole recorded trace, at a seed over the inputs and every recorded node, and
`TorchLean.Transformer.postNormBlock_backpropVec_eq_fderiv` states it for a post-norm block of any
two sublayers that keep smoothness, such as self-attention with a score bias or an affine map of the
whole stream that mixes positions, each followed by the residual add and a LayerNorm at its own
positive epsilon.

The recurrent models are proved the same way, on the graph recorded from the whole sequence.
`TorchLean.TypedGraph.GraphM.KeepsSmooth.recurrentRun` says that running a cell over a sequence
(`Recurrent.run`, which reads the rows with `Ops.splitBatch`, threads the state and stacks the
hidden rows) keeps smoothness when one step of the cell does, at every length;
`KeepsSmooth.rnnCell`, `KeepsSmooth.lstmCell` and `KeepsSmooth.gruCell` prove it for the Elman,
LSTM and GRU cells, the last under both conventions. So `TorchLean.Recurrent.run.vjp_eq_fderiv`
identifies the reverse pass of the recorded unroll, backpropagation through time, with the
adjoint of the derivative of its hidden stream in the graph's inputs, at every initial state,
sequence, environment and seed.
`TorchLean.TypedGraph.differentiableAt_unroll_of_keepsSmooth` takes the graph of one step instead,
with transitions from its trace, the inputs and every node output, to the inputs of the next step:
where each transition is differentiable at the trace it reads, the last trace is differentiable in
the first inputs.

# Training Step Algebra

Backprop correctness concerns gradients. A training step also has to seed those gradients and
consume them, and two facts connect the proved backward pass to an optimizer update.

First, a scalar loss is an application of `TorchLean.Tape.Graph.jvpCtx_backpropCtx_adjoint` (the
algebraic pairing law) to the seed that is zero on every non-output cotangent and `1` on the loss,
which is what $`loss.backward()` does when it seeds $`d loss / d loss = 1`. Identifying the supplied
JVP with a derivative still requires the graph-level derivative theorem above.

Second, `TorchLean.optim.SGD.update` in the {src "TorchLean/NN/Optimizer/Update.lean"}[optimizer
API] is the plain SGD update of one parameter tensor:

$$`\theta_{t+1} = \theta_t - \eta\,\nabla_\theta L(\theta_t)`

It returns `parameters - Tensor.scale gradients state.lr`, which is that formula with the learning
rate multiplying each gradient entry on the right. As a pure function, the update can be stated and
reasoned about like any other definition. The same file defines momentum SGD, Adagrad, RMSprop,
Adam, AdamW and the other updates beside it.

No optimizer convergence claim follows from the gradient results. They prove the gradient side of
the handoff:

$$`\text{reverse pass returns }(D_\theta L(\theta))^{\ast} 1.`

Optimization theory then establishes what an update using that gradient achieves under step-size,
smoothness, convexity or backend-certification hypotheses. A gradient theorem identifies a local
sensitivity of the loss, and an optimizer step combines it with a learning rate and retained state.
Whether the step decreases the loss depends on further properties such as smoothness and step size.
Keeping the training-step algebra separate lets the same proved gradient feed several update rules
without implying a convergence claim for any of them.

# Proof Dependencies

An autograd claim can be audited from the graph theorem down to its local derivative rules and back
up to training. The proof stack has four levels:

1. The
   {src "TorchLean/NN/Tape/Graph.lean"}[tape algebra soundness API]
   contains `TorchLean.Tape.Graph.jvpCtx_backpropCtx_adjoint`.
2. The
   {src "TorchLean/NN/Tape/RealGraph/FDeriv.lean"}[Fréchet derivative tape API] contains
   `TorchLean.Tape.Graph.backpropVec_eq_fderiv`.
3. Local derivative files include the
   {src "TorchLean/NN/Softmax/FDeriv.lean"}[softmax derivative API] and
   {src "TorchLean/NN/Softmax/Log.lean"}[log-softmax derivative API].
4. Model-block proofs include the
   {src "TorchLean/NN/TypedGraph/GraphM/Programs.lean"}[smooth programs API] of the
   Transformer layers.

Training then consumes the gradient in `TorchLean.optim.SGD.update` and the other updates of the
{src "TorchLean/NN/Optimizer/Update.lean"}[optimizer API].

For a given model, the dependency chain identifies the local rules that reverse mode uses and the
hypotheses under which they are derivatives, and the runtime link determines whether the executed
tape has the same meaning. What remains is numerical rather than differential: the ideal reverse
pass is assembled from local rules, and {ref "runtime-approximation"}[Runtime Approximation] bounds
how far an executable reverse pass can drift when those rules use rounded arithmetic.

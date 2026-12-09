import VersoManual
import TorchLean.NN.Models.Diffusion.ForwardProcess.Gaussian
import TorchLean.NN.Gradients.Linear
import TorchLean.NN.Gradients.Activation
import TorchLean.NN.FDeriv
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.LinearAlgebra
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.Tensor.Constructors

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The declarations on this page live under `TorchLean`: the linear-layer specs and gradient
-- identities in `Linear`, the tensor helpers in `Tensor`, the activation calculus in `Activation`
-- and `Context`, the measure-theoretic layer in `Diffusion`, and the Fréchet-derivative layer in
-- `VJPOp` and `Vec`. Opening them keeps the printed signatures close to what a caller types and
-- inside Verso's narrow code column.
open TorchLean
open Linear Tensor
open Activation Context
open MeasureTheory ProbabilityTheory
open Diffusion
open VJPOp Vec

-- A few signatures below are wider than this file's 100-column limit, so their `leanOutput` blocks
-- ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows each
-- message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: Gaussian lemmas and the local derivative proofs of the primitives. -/

#doc (Manual) "Probability and Local Gradient Proofs" =>
%%%
tag := "probability-and-gradients"
%%%

This page collects two groups of local results that model-level proofs cite. The first is
probabilistic: the forward transition of a Gaussian diffusion model, defined as a measure and as a
Markov kernel, together with its mean and its variance along every continuous linear functional.
The second is differential: the reverse rules of a linear layer, unbatched and batched, the
derivatives of the scalar activations, and the theorem that the backward rule of a two-layer MLP
is the adjoint of its Fréchet derivative.

Each result carries its hypotheses explicitly. The Gaussian theorems need a finite-dimensional
real inner-product space with its Borel structure, and they hold for every pair of noise
coefficients, so one statement covers every diffusion schedule. The derivative theorems are stated
over $`\mathbb R`, and the nonsmooth primitives carry a condition at the point of evaluation. A
diffusion or autograd proof can reuse them without redoing the local calculation, provided it
discharges those conditions at the values it actually uses. The `Float` evaluations and PyTorch
runs on this page execute the same definitions on particular inputs; they are measurements, not
instances of the theorems.

# Forward Diffusion Kernels

Let `E` be a finite-dimensional real inner-product space and let `Z` have the standard Gaussian law
on `E`. Given scalars `a` and `b` and a clean state `x`, the forward noising step is

$$`X'=a x+bZ.`

In a DDPM schedule one usually takes

$$`a=\sqrt{\bar\alpha_t},
\qquad
b=\sqrt{1-\bar\alpha_t},`

so that

$$`x_t=\sqrt{\bar\alpha_t}\,x_0
      +\sqrt{1-\bar\alpha_t}\,\epsilon,`

which is the closed-form marginal of the forward chain in Ho, Jain, and Abbeel
{Informal.citep ddpm2020}[]. The theorems below accept arbitrary `a` and `b`; a diffusion model
chooses them elsewhere. DDIM {Informal.citep ddim2021}[] uses a different reverse-sampling
construction, and the forward Gaussian theorem says nothing about the correctness of that sampler.

We define {src "TorchLean/NN/Models/Diffusion/ForwardProcess/Gaussian.lean"}[`forwardNoising`] as a
measure obtained by two pushforwards:

```lean (name := fwdNoising)
#check @forwardNoising
```

```leanOutput fwdNoising (whitespace := lax)
@forwardNoising : {E : Type u_1} →
  [inst : NormedAddCommGroup E] →
    [inst_1 : InnerProductSpace ℝ E] → [FiniteDimensional ℝ E] →
      [inst : MeasurableSpace E] → ℝ → ℝ → E → Measure E
```

The body applies the continuous linear scaling first and the translation second:

```
-- Scale the standard Gaussian by b, then translate by a • x.
def forwardNoising (a b : ℝ) (x : E) : Measure E :=
  ((stdGaussian E).map
      (b • (ContinuousLinearMap.id ℝ E))).map
    (fun y => a • x + y)
```

The pushforward of a measure along a measurable map assigns to each event the original measure of
its preimage; for samples, it is the law of the mapped sample. The first `map` scales the noise and
the second shifts its center. The return type `Measure E` is more general than a probability
measure, and `forwardNoising_univ` below supplies the normalization. The definition admits
`b = 0`, where the law is the point mass at `a • x`. Mathlib's Gaussian class includes such
degenerate laws, so none of the theorems has a nonzero-noise hypothesis.

The two stages are chosen to match Mathlib's closure instances (a continuous linear image of a
Gaussian is Gaussian, and so is a translation), so `infer_instance` proves that the law is
Gaussian. For calculations, we also prove that the two stages form one affine pushforward:

```lean (name := fwdEqMap)
#check @forwardNoising_eq_map
```

```leanOutput fwdEqMap (whitespace := lax)
@forwardNoising_eq_map : ∀ {E : Type u_1}
  [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  [inst_2 : FiniteDimensional ℝ E] [inst_3 : MeasurableSpace E]
  [BorelSpace E] (a b : ℝ) (x : E),
  forwardNoising a b x =
    Measure.map (fun z => a • x + b • z) (stdGaussian E)
```

The right-hand side is

$$`\operatorname{map}
  \bigl(z\mapsto ax+bz\bigr)
  \bigl(\mathcal N(0,I)\bigr),`

and the theorem is tagged `@[simp]`, so downstream proofs rarely see the staged form. A Gaussian
measure is a probability measure, and the file records the total mass as its own theorem:

```lean (name := fwdUniv)
#check @forwardNoising_univ
```

```leanOutput fwdUniv (whitespace := lax)
@forwardNoising_univ : ∀ {E : Type u_1}
  [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  [inst_2 : FiniteDimensional ℝ E] [inst_3 : MeasurableSpace E]
  [BorelSpace E] (a b : ℝ) (x : E),
  (forwardNoising a b x) Set.univ = 1
```

A diffusion process composes transitions, so it needs a Markov kernel and not only one measure per
starting state. `forwardKernel a b : Kernel E E` is the image of the product kernel
`Kernel.id ×ₖ Kernel.const E (stdGaussian E)`, which pairs the current state with fresh Gaussian
noise, under the affine map; this places it inside Mathlib's kernel composition
{Informal.citep mathlib2020}[]. The next theorem identifies its value at a state with the measure
defined above:

```lean (name := kernelApply)
#check @forwardKernel_apply
```

```leanOutput kernelApply (whitespace := lax)
@forwardKernel_apply : ∀ {E : Type u_1}
  [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  [inst_2 : FiniteDimensional ℝ E] [inst_3 : MeasurableSpace E]
  [BorelSpace E] (a b : ℝ) (x : E),
  (forwardKernel a b) x = forwardNoising a b x
```

Every fact about the measure then transfers to the kernel by rewriting; `isGaussian_forwardKernel`
is proved this way in two lines.

The kernel also packages the measurability in the starting state that is needed to integrate over a
distribution of starting states. `forwardKernel_apply` is an equality of measures at each state, not
a statement about one sampled noise vector. A later transition uses kernel composition, while a
moment calculation at a fixed clean input rewrites to `forwardNoising`.

# Mean And Variance Of Forward Noising

`IsGaussian μ` says that `μ` belongs to the class of Gaussian measures without saying which one. A
signal-to-noise argument needs the mean and covariance, so we prove them separately. The mean:

```lean (name := meanThm)
#check @integral_id_forwardNoising
```

```leanOutput meanThm (whitespace := lax)
@integral_id_forwardNoising : ∀ {E : Type u_1}
  [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  [inst_2 : FiniteDimensional ℝ E] [inst_3 : MeasurableSpace E]
  [BorelSpace E] (a b : ℝ) (x : E),
  ∫ (y : E), y ∂forwardNoising a b x = a • x
```

Both sides are vectors in `E`: the left side is the Bochner integral of the identity against
`forwardNoising a b x`, and `•` is scalar multiplication. The proof rewrites with
`forwardNoising_eq_map`, turning the goal into an integral against `stdGaussian E`, and splits the
integral of the sum. Splitting needs both summands integrable, because Mathlib's integral is total
and returns zero on non-integrable functions: the constant is integrable because the measure is
finite, and the identity is integrable under a Gaussian by Fernique's theorem
(`IsGaussian.integrable_id`). The standard Gaussian is centred, so the noise term vanishes and the
mean is `a • x`.

The variance is stated along a continuous linear functional:

```lean (name := varThm)
#check @variance_dual_forwardNoising
```

```leanOutput varThm (whitespace := lax)
@variance_dual_forwardNoising : ∀ {E : Type u_1}
  [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  [inst_2 : FiniteDimensional ℝ E] [inst_3 : MeasurableSpace E]
  [BorelSpace E] (a b : ℝ) (x : E) (L : StrongDual ℝ E),
  Var[⇑L; forwardNoising a b x] = b ^ 2 * ‖L‖ ^ 2
```

Here `L : StrongDual ℝ E` is a continuous linear map from the state space to $`\mathbb R`. Applied
to the noised state it gives a constant plus `b` times a scalar Gaussian. Translation leaves the
variance unchanged and scaling multiplies it by the square of the scale; Mathlib's
`variance_dual_stdGaussian` supplies the variance of the scalar Gaussian. Taking for `L` the inner
product with a unit vector gives variance $`b^2` in every direction, which is the isotropy of the
noise, stated without a covariance matrix.

The right-hand side does not depend on `a` or `x`, whose contribution is a translation; this is the
conditional variance given the clean state. If the clean state is itself random, its variability
adds to the unconditional variance. The factor $`\|L\|^2` accounts for the scale of the readout:
doubling `L` multiplies the variance by four, and `L = 0` gives zero. Because the theorem
quantifies over all continuous linear functionals and not only coordinate projections, any fixed
linear readout of the noisy state is covered without a change of basis: its mean is `L (a • x)` and
its conditional variance is $`b^2\|L\|^2`. The sign of `b` does not matter, since it enters
quadratically.

Both statements have kernel versions, `integral_id_forwardKernel` and
`variance_dual_forwardKernel`, proved by rewriting with `forwardKernel_apply` and applying the
measure-level theorem.

# Gaussian Noising Proofs

The next two proofs use the same instances as the library theorems. The first shows that the
kernel has total mass one:

```lean
section
variable {E : Type*}
  [NormedAddCommGroup E]
  [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E]
  [MeasurableSpace E]
  [BorelSpace E]

example (a b : ℝ) (x : E) :
    forwardKernel (E := E) a b x Set.univ = 1 := by
  rw [forwardKernel_apply]
  exact forwardNoising_univ a b x
```

The second specializes the variance theorem to a unit direction:

```lean
-- A unit measurement direction removes the norm factor.
example (a b : ℝ) (x v : E) (hv : ‖v‖ = 1) :
    Var[innerSL ℝ v; forwardKernel (E := E) a b x]
      = b ^ 2 := by
  rw [variance_dual_forwardKernel]
  simp [hv]

end
```

After the rewrite, `simp` only has to show $`\|\operatorname{innerSL} v\|^2=\|v\|^2=1`, which
Mathlib provides because `innerSL` is an isometry.

The instance `[BorelSpace E]` is necessary. Without it, the measurable-space instance is still
available but is not tied to the topology, and the mass-one theorem no longer applies:

```lean +error (name := noBorel)
-- The same instances as above, without `BorelSpace E`.
section
variable {E : Type*}
  [NormedAddCommGroup E]
  [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E]
  [MeasurableSpace E]

example (a b : ℝ) (x : E) :
    forwardNoising (E := E) a b x Set.univ = 1 :=
  forwardNoising_univ a b x

end
```

```leanOutput noBorel (whitespace := lax)
failed to synthesize instance of type class
  BorelSpace E

Hint: Type class instance resolution failures can be inspected
with the `set_option trace.Meta.synthInstance true` command.
```

The Borel structure is what makes continuous maps measurable, and the pushforwards in the
definition need that. Removing `[FiniteDimensional ℝ E]` instead removes `stdGaussian E` itself,
since Mathlib builds the standard Gaussian from a finite orthonormal basis.

These results do not sample noise, execute a diffusion network, or say anything about a
reverse-time sampler. They establish the forward transition law that such developments can cite.

# Gaussian Noising In PyTorch

A sampling experiment gives a finite statistical check of the same formulas. Take
$`\bar\alpha_t=0.36` (so $`a=0.6` and $`b=0.8`) and the clean state $`x_0=(1,-2,0.5)`; with PyTorch
2.13 {Informal.citep pytorch2019}[] on the CPU:

```
import torch, math
torch.manual_seed(0)
abar = 0.36
a, b = math.sqrt(abar), math.sqrt(1 - abar)
x0 = torch.tensor([1.0, -2.0, 0.5])
eps = torch.randn(2_000_000, 3)
xt = a * x0 + b * eps
print("empirical mean ", [round(v, 4) for v in xt.mean(0).tolist()])
print("a * x0         ", [round(v, 4) for v in (a * x0).tolist()])
print("empirical var  ", [round(v, 4) for v in xt.var(0).tolist()])
print(f"b^2 = {b*b:.2f}")
cov = torch.cov(xt.T)
off = cov - torch.diag(torch.diag(cov))
print(f"off-diagonal max |cov| = {off.abs().max().item():.5f}")
```

```
empirical mean  [0.5994, -1.1995, 0.3004]
a * x0          [0.6, -1.2, 0.3]
empirical var   [0.6406, 0.6395, 0.6392]
b^2 = 0.64
off-diagonal max |cov| = 0.00081
```

The empirical mean is close to `a • x0`, the exact mean of `integral_id_forwardNoising`, and the
three empirical variances are close to $`b^2=0.64`, the value of `variance_dual_forwardNoising`
along each coordinate direction. The largest off-diagonal covariance, $`8\times10^{-4}`, is
consistent with the same theorem along the directions $`(e_i\pm e_j)/\sqrt2`: equal variances in
those two directions imply zero cross-covariance, and for a Gaussian, uncorrelated coordinates are
independent.

The deviations include sampling error and floating-point rounding. A finite run cannot establish
the theorem's quantification over every functional and every pair `(a, b)`, and it does not
validate the random number generator. It can expose a mismatch between the model and an
implementation: a variance of $`b` instead of $`b^2` would predict `0.8`, which these samples rule
out.

# Vector-Jacobian Products

The rest of the page concerns reverse-mode derivatives. Let $`f:\mathbb R^n\to\mathbb R^m` be
differentiable at $`x`, with derivative the linear map $`Df(x)`. Forward mode evaluates
$`Df(x)` on a direction: given $`v`, it returns the *Jacobian-vector product* $`Df(x)\,v`. Reverse
mode evaluates the adjoint: given a cotangent $`\delta\in\mathbb R^m`, it returns the unique vector
$`\bar x` satisfying

$$`\langle Df(x)\,v,\ \delta\rangle
  =\langle v,\ \bar x\rangle
  \quad\text{for every }v,`

which in coordinates is the *vector-Jacobian product* $`\bar x=Df(x)^{\mathsf T}\delta`. For a
scalar loss, $`m=1` and $`\delta=1` give the gradient. For example, if the computation after $`f`
is $`L(y)=2y_0-y_1`, the incoming cotangent is $`(2,-1)`, and $`\bar x` is the gradient of
$`L\circ f` at $`x`.

The defining identity has two consequences for how TorchLean states backward rules. First, a
backward rule can be stated without tapes, graphs or memory: it is an identity between two vectors.
TorchLean's tensor dot-product theorems use this characterization, which avoids constructing the
Jacobian (one entry per input and output coordinate pair). Second, identifying a rule with the
adjoint of an actual derivative requires differentiability. A chosen linear rule can be defined at
a kink where no derivative exists, so the analytic theorems for nonsmooth primitives carry domain
hypotheses, while the algebraic tape theorems prove adjointness of the supplied JVP and VJP rules
without them. Baydin and coauthors {Informal.citep baydin2018}[] survey automatic differentiation
more broadly, including why reverse mode is preferred when $`m\ll n`.

# The Linear Layer's Local Reverse Rule

TorchLean stores a linear layer's weight tensor with shape

$$`\texttt{[outDim, inDim]},`

the convention of PyTorch's `torch.nn.functional.linear`. Row $`i` of $`W` holds the weights of
output coordinate $`i`, and in row-major storage the input index varies fastest. Sharing the layout
keeps checkpoint and gradient comparisons free of transposes. Shape checking rejects a transposed
rectangular matrix, but for a square matrix only the entries reveal a transpose.

For one input vector,

$$`y_i=\sum_j W_{ij}x_j+b_i.`

If $`\delta_i` is the cotangent arriving from the rest of the computation, elementary
differentiation gives

$$`\frac{\partial L}{\partial x_j}
  =\sum_i W_{ij}\delta_i,\qquad
\frac{\partial L}{\partial W_{ij}}
  =\delta_i x_j,\qquad
\frac{\partial L}{\partial b_i}
  =\delta_i.`

In matrix notation:

$$`\bar x=W^\top\bar y,\qquad
\bar W=\bar y\,x^\top,\qquad
\bar b=\bar y.`

{src "TorchLean/NN/Gradients/Linear.lean"}[`TorchLean.NN.Gradients.Linear`] states these three
equations for tensors over $`\mathbb R`. The weight rule:

```lean (name := wRule)
#check @batchBackwardWeight_scalar_apply
```

```leanOutput wRule (whitespace := lax)
@batchBackwardWeight_scalar_apply :
  ∀ {inDim outDim : ℕ} (x : Tensor ℝ [inDim])
    (δ : Tensor ℝ [outDim]) (i : Fin outDim) (j : Fin inDim),
  (batchBackwardWeight [] x δ).get2 i j = δ.getScalar i * x.getScalar j
```

The input rule, as a contraction of the cotangent with the weight matrix over the output index:

```lean (name := xRule)
#check @backwardInput_eq_contract
```

```leanOutput xRule (whitespace := lax)
@backwardInput_eq_contract :
  ∀ {inDim outDim : ℕ} (layer : Linear ℝ inDim outDim)
    (δ : Tensor ℝ [outDim]),
  backwardInput layer.weight δ =
    δ.contract layer.weight (Shape.vecmatDims outDim inDim)
      (Shape.noBatch [outDim] [outDim, inDim]) [inDim] ⋯ ⋯
```

And the bias rule:

```lean (name := bRule)
#check @backward_parameters_bias
```

```leanOutput bRule (whitespace := lax)
@backward_parameters_bias : ∀ {inDim outDim : ℕ}
  (layer : Linear ℝ inDim outDim) (x : Tensor ℝ [inDim]) (δ : Tensor ℝ [outDim]),
  (Linear.backward [] layer x δ).parameters.bias = δ
```

At the empty leading shape `[]`, a single sample, the bias gradient is the incoming cotangent
itself. `Linear.backward` returns it in the `parameters` field of its result, next to the weight
gradient.

The types also distinguish the two orientations of the outer product: $`\delta\otimes x` has shape
`[outDim, inDim]`, while $`x\otimes\delta` has shape `[inDim, outDim]`. When the input and output
dimensions differ, the swapped product does not typecheck as a weight gradient; for square layers
the values have to be checked, as in the next example.

# Linear-Layer Gradient Example

The definitions are polymorphic over the scalar type, so the same rules that the theorems describe
over $`\mathbb R` also run at `Float`. Take

$$`W=\begin{pmatrix}1&2\\-1&3\end{pmatrix},
\quad x=\begin{pmatrix}4\\5\end{pmatrix},
\quad b=\delta=\begin{pmatrix}2\\-1\end{pmatrix}.`

```lean
-- A nonsymmetric square matrix, so a mistaken transpose
-- changes the values.
def layerW : Tensor Float [2, 2] :=
  [[1, 2],
   [-1, 3]]

def layerX : Tensor Float [2] := [4, 5]
def layerB : Tensor Float [2] := [2, -1]
def cotangent : Tensor Float [2] := [2, -1]

```

The forward pass:

```lean (name := fwdRun)
#eval Tensor.to
  (Linear.forward
    { weight := layerW, bias := layerB } layerX)
  (Array Float)
```

```leanOutput fwdRun
#[16.000000, 10.000000]
```

By hand, $`1\cdot4+2\cdot5+2=16` and $`-1\cdot4+3\cdot5-1=10`. The three reverse rules, printed as
flat arrays:

```lean (name := revRun)
#eval Tensor.to (batchBackwardWeight [] layerX cotangent)
  (Array Float)
#eval Tensor.to (backwardInput layerW cotangent)
  (Array Float)
#eval Tensor.to cotangent (Array Float)
```

```leanOutput revRun
#[8.000000, 10.000000, -4.000000, -5.000000]
```

```leanOutput revRun
#[3.000000, 1.000000]
```

```leanOutput revRun
#[2.000000, -1.000000]
```

The first array is $`\bar W=\delta x^\top` flattened row-major: $`(2\cdot4,\ 2\cdot5,\
-1\cdot4,\ -1\cdot5)`. The second is $`\bar x=W^\top\delta=(1\cdot2+(-1)(-1),\
2\cdot2+3\cdot(-1))=(3,1)`. The third is $`\delta` itself, the bias gradient.

All products and sums here are small integers, exactly representable in binary32 and binary64, so
the run checks the index order: no discrepancy could be attributed to rounding.

# Linear-Layer Gradients In PyTorch

The same numbers through PyTorch's autograd (PyTorch 2.13, CPU):

```
W = torch.tensor([[1., 2.], [-1., 3.]], requires_grad=True)
b = torch.tensor([2., -1.], requires_grad=True)
x = torch.tensor([4., 5.], requires_grad=True)
y = torch.nn.functional.linear(x, W, b)
y.backward(torch.tensor([2., -1.]))
print("forward", y.tolist())
print("W.grad ", W.grad.tolist())
print("b.grad ", b.grad.tolist())
print("x.grad ", x.grad.tolist())
```

```
forward [16.0, 10.0]
W.grad  [[8.0, 10.0], [-4.0, -5.0]]
b.grad  [2.0, -1.0]
x.grad  [3.0, 1.0]
```

The entries agree, and so does the layout of `W.grad`: PyTorch reports the weight gradient in the
same `[outDim, inDim]` arrangement as the outer product, so a gradient computed on one side can be
loaded on the other without a transpose. This compares the two conventions on one input; an
equivalence theorem would have to relate the two definitions on all inputs, including their
arithmetic.

# Batched Linear-Layer Gradients

In training, the layer sees a batch, and the three gradients batch differently: the input gradient
has one row per sample, while the weight and bias gradients are sums over the samples.
`batchBackwardWeight` and `batchBackwardBias` take a leading shape; at a leading shape of positive
rank they flatten the leading axes and compute each entry as one sum from zero over the samples in
row-major order, so an empty leading axis gives zero gradients. `batchBackwardInput` applies the
single-sample input rule at every leading index. `Op.linear` uses these three rules at every
leading shape. At the empty leading shape they are the single-sample rules, and the bias gradient
is the cotangent itself rather than a sum from zero:

```lean (name := batchRun)
-- Shared parameter gradients are summed over the batch;
-- the input gradient keeps one row per sample.
def batchX : Tensor Float [3, 2] :=
  [[4, 5], [1, 0], [0, 1]]

def batchD : Tensor Float [3, 2] :=
  [[2, -1], [1, 1], [0, 2]]

#eval
  (Tensor.to (batchBackwardWeight [3] batchX batchD)
     (Array Float),
   Tensor.to (batchBackwardBias [3] batchD)
     (Array Float),
   Tensor.to (batchBackwardInput [3] layerW batchD)
     (Array Float))
```

```leanOutput batchRun (whitespace := lax)
(#[9.000000, 10.000000, -3.000000, -3.000000],
 #[3.000000, 2.000000],
 #[3.000000, 1.000000, 0.000000, 5.000000, -2.000000, 6.000000])
```

Per sample, the weight gradients are
$`\begin{pmatrix}8&10\\-4&-5\end{pmatrix}`, $`\begin{pmatrix}1&0\\1&0\end{pmatrix}` and
$`\begin{pmatrix}0&0\\0&2\end{pmatrix}`, whose sum
$`\begin{pmatrix}9&10\\-3&-3\end{pmatrix}` is the first array. The bias gradient is
$`(2+1+0,\ -1+1+2)=(3,2)`, and the input gradient has the three rows $`(3,1)`, $`(0,5)` and
$`(-2,6)`, one $`W^\top\delta` per sample. PyTorch gives the same entries:

```
# Clear the gradients from the previous run first.
W.grad = None
b.grad = None
X = torch.tensor([[4., 5.], [1., 0.], [0., 1.]], requires_grad=True)
D = torch.tensor([[2., -1.], [1., 1.], [0., 2.]])
torch.nn.functional.linear(X, W, b).backward(D)
print("W.grad ", W.grad.tolist())
print("b.grad ", b.grad.tolist())
print("X.grad ", X.grad.tolist())
```

```
W.grad  [[9.0, 10.0], [-3.0, -3.0]]
b.grad  [3.0, 2.0]
X.grad  [[3.0, 1.0], [0.0, 5.0], [-2.0, 6.0]]
```

The Python block resets `W.grad` and `b.grad` because PyTorch accumulates into them, and the
previous run used the same parameters. Neither side divides by the batch size: the incoming tensor
`batchD` is already the derivative of the downstream computation with respect to each output. If
that computation averages a loss over three samples, its cotangents carry the factor $`1/3`, and by
linearity so do the summed parameter gradients. Averaging again inside the layer would divide
twice.

The unbatched identities do not show that the flattening, summation and output layout implement
the batched derivative, so the batched rules have their own theorems in
{src "TorchLean/NN/Op/Matmul.lean"}[`TorchLean/NN/Op/Matmul.lean`]. Over $`\mathbb R`,
`Linear.inner_mapLeading_batchBackwardInput`, `Linear.inner_mapLeading_batchBackwardWeight` and
`Linear.inner_mapLeading_const_batchBackwardBias` show that each rule is the transpose of the
batched forward map in its operand, and `HasPullbackAt.linearBatchForward` combines the three into
the derivative and pullback of `Linear.batchForward`. `Op.linear_prod_backward_eq_adjoint`, the
derivative certificate of `Op.linear`, is proved from it at every leading shape, the empty one
included.

# Definitional Linear-Layer Identities

At the empty leading shape, `batchBackwardWeight` multiplies the cotangent broadcast along the rows
with the input broadcast along the columns, so each entry of the weight gradient is a single
product:

```lean
example (x : Tensor ℝ [2]) (δ : Tensor ℝ [2])
    (i j : Fin 2) :
    get2 (batchBackwardWeight [] x δ) i j =
      δ.getScalar i * x.getScalar j :=
  batchBackwardWeight_scalar_apply x δ i j
```

These theorems are named equations for the backward-rule interface, useful for rewriting larger
expressions. Identifying a rule with the derivative of the forward map is a separate `HasFDerivAt`
argument, and none of these equations concerns a tape or a CUDA kernel.

# Scalar Activation Calculus

{src "TorchLean/NN/Gradients/Activation.lean"}[`TorchLean.NN.Gradients.Activation`] proves Mathlib
`HasDerivAt` statements for the real activation functions. `HasDerivAt f d x` asserts that `f` is
differentiable at `x` with derivative `d`, a limit statement that is stronger than an equation
unfolding a derivative helper. Placing TorchLean's executable derivative formula in the `d` slot
connects that formula's real interpretation to calculus. For the sigmoid,

$$`\sigma(x)=\frac{1}{1+e^{-x}},
\qquad
\sigma'(x)=\sigma(x)\bigl(1-\sigma(x)\bigr),`

and the theorem holds at every real `x`, with no hypothesis:

```lean (name := sigThm)
#check @hasDerivAt_sigmoid
```

```leanOutput sigThm (whitespace := lax)
hasDerivAt_sigmoid : ∀ (x : ℝ),
  HasDerivAt Context.sigmoid
    (Numeric.sigmoidDeriv x) x
```

The proof identifies both branches of the branch-stable `Context.sigmoid` with Mathlib's
`Real.sigmoid` over the reals using `sigmoid_eq_inv_exp`, and then applies
`Real.hasDerivAt_sigmoid`. The factored form $`\sigma(1-\sigma)` lets the backward pass reuse the
forward value instead of evaluating $`e^{-x}/(1+e^{-x})^2`.

ReLU is different:

$$`\operatorname{ReLU}(x)=\max(x,0),\qquad
\operatorname{ReLU}'(x)=
\begin{cases}
0,&x<0,\\
1,&x>0.
\end{cases}`

ReLU has no derivative at zero, and its theorem takes $`x\ne0` as a hypothesis:

```lean (name := reluThm)
#check @hasDerivAt_relu
```

```leanOutput reluThm (whitespace := lax)
hasDerivAt_relu : ∀ (x : ℝ), x ≠ 0 →
  HasDerivAt Activation.relu
    (reluDeriv x) x
```

Leaky ReLU has the same hypothesis at every slope (`hasDerivAt_leakyReLU`). The general ELU theorem
`hasDerivAt_elu` assumes `x ≠ 0 ∨ alpha * scale * inputScale = scale`, since the kink disappears
when the two one-sided slopes agree. The smooth activations (sigmoid, tanh, softplus, SiLU and the
tanh form of GELU) have derivative theorems at every point, while the guarded `safeLogSoftplus`
assumes a positive `ε`.

Away from the kink, the ReLU theorem applies and the derivative evaluates to `1`; the sigmoid
theorem applies everywhere:

```lean
example :
    HasDerivAt (Activation.relu : ℝ → ℝ) (1 : ℝ)
      (2 : ℝ) := by
  simpa [Activation.reluDeriv] using
    hasDerivAt_relu (2 : ℝ) (by norm_num)

example :
    HasDerivAt (Context.sigmoid : ℝ → ℝ)
      (TorchLean.Numeric.sigmoidDeriv (0 : ℝ)) (0 : ℝ) :=
  hasDerivAt_sigmoid 0
```

At the kink the hypothesis cannot be discharged:

```lean +error (name := kinkFail)
-- At zero the side condition is `0 ≠ 0`.
example :
    HasDerivAt (TorchLean.Activation.relu : ℝ → ℝ)
      (TorchLean.Activation.reluDeriv (0 : ℝ)) (0 : ℝ) :=
  hasDerivAt_relu (0 : ℝ) (by norm_num)
```

```leanOutput kinkFail
unsolved goals
⊢ False
```

`norm_num` reduces the side goal $`0\ne0` to `False` and stops. No other proof exists either: ReLU
is not differentiable at zero, so the statement is false.

# ReLU Backward Values At Zero

The executable `Activation.reluDeriv` still returns a value at zero, `0`, a subgradient
convention that lies outside the derivative theorem:

```lean (name := kinkRun)
#eval Activation.reluDeriv (0.0 : Float)
#eval Context.sigmoid (0.0 : Float)
#eval TorchLean.Numeric.sigmoidDeriv (0.0 : Float)
```

```leanOutput kinkRun
0.000000
```

```leanOutput kinkRun
0.500000
```

```leanOutput kinkRun
0.250000
```

PyTorch 2.13 on the CPU makes the same choice: the gradient of `torch.relu` at a scalar tensor
holding `0.0` is `0.0`, and the gradient of `torch.sigmoid` there is `0.25`. The two libraries
differ in the forward value at negative zero:

```lean (name := signedZero)
-- The reciprocal exposes the sign of the returned zero.
#eval Activation.relu (-0.0 : Float)
#eval (1.0 : Float) /
  Activation.relu (-0.0 : Float)
```

```leanOutput signedZero
0.000000
```

```leanOutput signedZero
inf
```

Division gives `inf` for $`+0` and `-inf` for $`-0`, so the second `#eval` shows that TorchLean's
ReLU returns $`+0` on $`-0`. The spec has a branch that returns the scalar zero when `x == 0`; that
test also succeeds for `-0.0`, so the branch returns `+0.0`. Other inputs take `max x 0`, and the
real identity `relu_eq_max` recovers the usual formula. In the same PyTorch build, `torch.relu`
returns `-0.0` on `-0.0`, and `1.0 / torch.relu(torch.tensor(-0.0))` is `-inf`. Both results are
legal in IEEE 754, where signed zero is part of the format {Informal.citep goldberg1991}[].

So the two implementations agree on the gradient at the kink but not on the sign of the forward
zero, which matters to a downstream division or any other sign-sensitive operation. The
real-valued derivative theorem cannot distinguish the two, since $`\mathbb R` has one zero.

Other primitives have domain conditions as well. A theorem about `log` on its usual domain needs
positivity, a reciprocal or division needs a nonzero denominator, and the square root needs a
strictly positive point. The epsilon-protected `safeLogSoftplus` and safe-division operations are
different functions, and their theorems do not remove the hypotheses from the raw ones. When a
graph is composed, these domain facts have to hold at the saved forward values that the reverse
rule actually uses.

# MLP Derivative Composition

For the network

$$`x\longmapsto W_2\,\sigma(W_1x+b_1)+b_2,`

a differentiation proof combines the affine derivative of each linear layer, the scalar derivative
of $`\sigma` lifted pointwise, the chain rule, and the bookkeeping between tensor shapes and
adjoints. For ReLU, the lifting step turns the scalar hypothesis into a condition on every
coordinate:

```lean (name := reluVecThm)
#check @hasFDerivAt_relu
```

```leanOutput reluVecThm (whitespace := lax)
@hasFDerivAt_relu : ∀ {n : ℕ} (x : Vec n),
  (∀ (i : Fin n), x.ofLp i ≠ 0) →
    HasFDerivAt Vec.relu x.reluDerivCLM x
```

The $`n`-dimensional ReLU map is not differentiable on the union of the $`n` coordinate
hyperplanes, and the theorem proves differentiability away from that union.

Composing the affine and activation derivatives gives the theorem for the MLP backward rule:

```lean (name := mlpThm)
#check @Tape.AdjointOp.mlp_backward_eq_fderiv
```

```leanOutput mlpThm (whitespace := lax)
@Tape.AdjointOp.mlp_backward_eq_fderiv : ∀ {inDim hidDim outDim : ℕ}
  (l1 : Linear ℝ inDim hidDim)
  (l2 : Linear ℝ hidDim outDim) (x : Tensor ℝ [inDim]),
  (∀ (i : Fin hidDim),
      have W1 := (matrixEquiv ℝ hidDim inDim) l1.weight;
      have b1 := l1.bias.vectorToVec;
      (affine W1 b1 x.vectorToVec).ofLp i ≠ 0) →
    ∀ (δ : Tensor ℝ [outDim]),
      ((Tape.AdjointOp.mlp l1 l2).op.backward x δ).vectorToVec =
        (ContinuousLinearMap.adjoint (fderiv ℝ (mlp l1 l2) x.vectorToVec))
          δ.vectorToVec
```

The left side is what the spec-level backward rule returns for a cotangent `δ`. On the right,
`ContinuousLinearMap.adjoint (fderiv ℝ f x)` is the adjoint of the Fréchet derivative of `f` at
`x`, so the right side is the vector-Jacobian product of *Vector-Jacobian Products*. The hypothesis
is the lifted kink condition at the pre-activation $`W_1x+b_1`, where ReLU is applied, not at the
input. The theorem is the proof-level counterpart of the claim that `loss.backward()` computes the
correct VJP for a composed model {Informal.citep pytorch2019}[].

In the printed hypothesis, `have W1 := ...; have b1 := ...;` are local abbreviations for the
vectorized weight and bias, not propositions the caller has to prove, and `vectorToVec` moves
tensors into the Euclidean representation that `fderiv` uses. The conclusion holds for every
cotangent `δ` once the hypothesis holds at `x`, so a new cotangent needs no new differentiability
proof, while a new input requires checking the pre-activations again.

A proof about runtime autograd has three further obligations: the tape records the graph
correctly, saved tensors and cotangent accumulation are right, and the selected backend agrees
with the operator semantics. For tapes lowered from a proof-carrying graph, the first two are
proved. `Tape.Graph.backwardDenseAll_toTape` shows, over any commutative semiring, that the dense
reverse sweep on the lowered tape returns the graph's proved backpropagation, and over
$`\mathbb R`, `Tape.Graph.backwardDenseAll_eq_fderiv` identifies the input block of that result
with the adjoint of the Fréchet derivative. Its hypothesis `FDerivCorrectAt` asks each node to be
differentiable, with its JVP rule equal to that derivative, at the intermediate value that reaches
it from the input, not everywhere. The third obligation, agreement of the `Float` and CUDA
executions with the operator semantics, is a question of approximation and testing, not a theorem.

The diffusion theorems play the analogous role on the probabilistic side: they supply the exact
forward transition law and its two moments, and a model proof still has to connect that law to a
schedule, a denoising objective and an executable sampler.

# Probability And Autograd Proof Gaps

Extending these local results to model and runtime proofs needs the following, which this page
does not provide:

* the reverse-time transition and any statement about a denoising objective
* Fréchet-derivative statements for the tensor-typed linear map itself, as opposed to its
  vectorization through `vectorToVec`
* the runtime-layout lowering theorems that connect proved SSA graphs to the executable model
  wrappers
* a numerical bridge for the particular executed `Float` or CUDA path. Existing rounded-model
  approximation theorems and runtime tests provide separate pieces, not automatic coverage.

The Gaussian construction rests on Mathlib's multivariate Gaussian and kernel libraries
{Informal.citep mathlib2020}[], and the reverse-mode formulas are standard matrix calculus. What
TorchLean adds is their statement for its own definitions, with the assumptions on measurability,
differentiability and the point of evaluation made explicit, so that later graph and runtime proofs
can use them.

import VersoManual
import TorchLeanExamples.Transcendentals
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.Image
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.PPO
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.UNet
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Op.Pointwise.Everywhere
import TorchLean.NN.Op.Pointwise.Domain
import TorchLean.NN.Op.Pointwise.Binary
import TorchLean.NN.Op.Pointwise.ForwardMode
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)
open FloatLib.Numerics (MathFunctions)

/-! Guide page: differentiable forward models, inverse problems and PDE residuals. -/

#doc (Manual) "Differentiable Scientific Models" =>
%%%
tag := "scientific-forward-models"
%%%

Many scientific computations are forward models: maps from physical parameters and coordinates to
predicted observations. Fitting a forward model to measurements, an inverse problem, needs
derivatives with respect to its parameters. A physics-informed residual needs derivatives with
respect to the input coordinates. In TorchLean both are `autograd.TensorFunction`s differentiated
by the same transforms as a neural network. The type is polymorphic in its scalar, so one
definition can be run at host `Float` or `Float32` and read at `ℝ`, where the derivative theorems
of the operator table apply.

The running model here is an exponential attenuation law whose derivatives can be computed by hand.
Every gradient, Jacobian, Hessian and floating-point counterexample below is evaluated in a named
Lean block during the guide build, and closed-form calculations and PyTorch transcripts give
independent values to compare against.

# An Exponential Attenuation Model

Consider a simplified vegetation-attenuation law with an exponential transmission term and an
additive surface offset. The model is illustrative, and its coefficients are fixed so that each
derivative can be computed by hand:

$$`f(x)=\tfrac12 e^{-2x}+\tfrac1{10}.`

Here $`x` is the attenuation variable. For nonnegative $`x`, increasing it moves the prediction
down toward the offset $`\tfrac1{10}`. Input and output are rank-zero tensors, that is, scalars:

```lean (name := sfmModel)
-- Keep the attenuation scale, exponential, and surface
-- offset explicit.
def sfmAttenuation : autograd.TensorFunction [] [] :=
  fun x => do
    let u ← Ops.apply .scale
        (x, .data (Ops.dataConst
          (Tensor.scalar (-2))), ())
    let e ← Ops.apply .exp (u, ())
    nn.functional.affine e (1 / 2) (1 / 10)
```

The three lines are the three stages of the formula,

$$`
u=-2x,\qquad
v=e^u,\qquad
f=\tfrac12 v+\tfrac1{10},
`

and the chain rule gives

$$`
f'(x)
=\tfrac12 e^{-2x}\cdot(-2)
=-e^{-2x},
`

so $`f'(0.5)=-e^{-1}\approx-0.367879`. The factor $`-2` from the inner scaling cancels the outer
$`\tfrac12` in magnitude, and autograd has to propagate both through the three operations.

`autograd.grad` differentiates the program. With `value := true` it returns the gradient and the
forward value from a single evaluation, like PyTorch's `torch.func.grad_and_value`:

```lean (name := sfmGrad)
-- Return the primal and its input gradient from the same
-- transform invocation.
#eval do
  let x : Tensor Float [] := Tensor.full [] 0.5
  let (g, y) ←
    autograd.grad (σ := []) (α := Float)
      sfmAttenuation x (value := true)
  IO.println s!"f(0.5)  = {y.item}"
  IO.println s!"f'(0.5) = {g.item}"
  IO.println s!"-e^-1   = {-Float.exp (-1.0)}"
```

```leanOutput sfmGrad (whitespace := lax)
f(0.5)  = 0.283940
f'(0.5) = -0.367879
-e^-1   = -0.367879
```

The last line is the closed form evaluated directly in host `Float`, without autograd, and it
agrees to every printed digit.

Second derivatives come from the same program. Here

$$`
f''(x)=2e^{-2x},\qquad
f''(0.5)=2e^{-1}\approx0.735759,
`

and the forward-mode Jacobian should reproduce the first derivative:

```lean (name := sfmSecond)
-- Compare forward differentiation and curvature with
-- independently evaluated formulas.
#eval do
  let x : Tensor Float [] := Tensor.full [] 0.5
  let j ←
    autograd.jacfwd (σ := []) (α := Float)
      sfmAttenuation x
  IO.println s!"jacfwd  = {j}"
  let h ←
    autograd.hessian (σ := []) (α := Float)
      sfmAttenuation x
  IO.println s!"hessian = {h}"
  IO.println s!"2e^-1   = {2.0 * Float.exp (-1.0)}"
```

```leanOutput sfmSecond (whitespace := lax)
jacfwd  = -0.367879
hessian = 0.735759
2e^-1   = 0.735759
```

Forward and reverse mode agree at the printed precision, and the Hessian matches $`2e^{-2x}`. For a
scalar input and output, either mode needs one directional pass, though their overheads differ. In
general forward mode takes one pass per input direction and reverse mode one per output direction.
A PDE residual may need derivatives with respect to only a few coordinates, while a scalar training
loss may depend on millions of parameters, and those dimensions determine which mode is cheaper
{Informal.citep baydin2018}[].

The same program in PyTorch, in float64, prints the same values:

```
# Use float64 to compare the same scalar formula and
# derivative queries.
import torch
from torch.func import grad_and_value, jacfwd, hessian

def f(x):
    return 0.5 * torch.exp(-2.0 * x) + 0.1

x = torch.tensor(0.5, dtype=torch.float64)
g, y = grad_and_value(f)(x)
print("f(0.5)  =", f"{y.item():.6f}")
print("f'(0.5) =", f"{g.item():.6f}")
print("jacfwd  =", f"{jacfwd(f)(x).item():.6f}")
print("hessian =", f"{hessian(f)(x).item():.6f}")
```

```
f(0.5)  = 0.283940
f'(0.5) = -0.367879
jacfwd  = -0.367879
hessian = 0.735759
```

The difference is in how the two programs expose their structure. `f` is a Python function traced
by the differentiation transform, while `sfmAttenuation` has a type that says it maps a rank-zero
tensor to a rank-zero tensor, for every supported scalar type.

Together, the three values describe the local shape of the curve. At `0.5` the prediction
`0.283940` lies above the limiting offset `0.1`, the negative slope says that the prediction
decreases as attenuation increases, and the positive second derivative says that this decrease
flattens out. The curve is decreasing and convex, approaching its offset.

The argument of the exponential is dimensionless. In a physical model, the units or normalization
of the attenuation variable and its coefficient have to make that true; the scalar tensor type
doesn't track units. With fixed coefficients, the example is a simplified forward law, not a
retrieval model. Connecting it to observations also requires a measurement model, parameter ranges
and noise assumptions, which the derivative calculation leaves open.

# Constants In Scalar-Polymorphic Programs

A decimal literal needs an instance that `autograd.TensorFunction` doesn't assume:

```lean +error (name := sfmLiteral)
-- A scalar-polymorphic function cannot assume
-- decimal-literal support.
example : autograd.TensorFunction [] [] :=
  fun x => TorchLean.Ops.apply .scale
      (x, .data (TorchLean.Ops.dataConst
        (Tensor.scalar 0.8)), ())
```

```leanOutput sfmLiteral (whitespace := lax)
failed to synthesize instance of type class
  OfScientific α✝

Hint: Type class instance resolution failures can be inspected
with the `set_option trace.Meta.synthInstance true` command.
```

The definition of the type shows why:

```lean (name := sfmFunctionType)
-- Inspect the scalar and operation interfaces available
-- inside the function body.
#print TorchLean.autograd.TensorFunction
```

```leanOutput sfmFunctionType (whitespace := lax)
@[reducible] def TorchLean.autograd.TensorFunction : Shape → Shape → Type 1 :=
fun σ τ =>
  {α : Type} →
    [inst : Storage α] →
      [inst_1 : Context α] →
        {m : Type → Type} →
          [Monad m] →
            [inst_3 : Ops m α] →
              Ops.Ref m α σ →
              m (Ops.Ref m α τ)
```

Inside the body, `α` is an abstract scalar type constrained only by `Storage` and `Context`. There
is no `OfScientific α`, because `0.8` isn't meaningful for every scalar a tensor can hold. Integer
constants and arithmetic expressions come from the standard `Zero`, `One`, `NatCast`, `Div` and
`Neg` interfaces, and `Algebraic.defaultEpsilon` supplies a backend-selected numerical safeguard.
At host `Float` they evaluate to:

```lean (name := sfmNumbers)
-- These values instantiate the generic constants and
-- safeguard at host Float.
#eval ( ((1 / 2) : Float)
      , ((1 / 10) : Float)
      , (Algebraic.defaultEpsilon : Float) )
```

```leanOutput sfmNumbers (whitespace := lax)
(0.500000, 0.100000, 0.000001)
```

Other fixed coefficients are written with integer constants and scalar operations: four fifths,
for example, is `(2 * 2) / 5`. The value of such an expression follows the chosen scalar
arithmetic, so it is exact over `ℝ` and rounded in a floating-point instance. A coefficient that
should be learned, and so needs a gradient, belongs among the inputs or parameters instead.

The same `sfmAttenuation` can be instantiated at host `Float`, at `Float32`, or at `ℝ` for a
proof-facing interpretation. Sharing the source keeps the formula aligned across them, but
numerical refinement between them needs separate evidence. In particular, the tuple above doesn't
say that every backend represents one tenth exactly or uses the same epsilon. In a scientific
objective, changing epsilon changes the regularized function, so its selected value is part of the
computation being differentiated.

# Composing Functional Primitives

The attenuation model uses the same `nn.functional` operations as a neural network's forward pass,
and their compositions are differentiated by the same transforms.

`scale x c` is $`c\,x`, `shift x k` is $`x+k`, and `affine x c k` is $`c\,x+k`. `affine` is a named
helper that composes `scale` and `shift`; it isn't a fused primitive and doesn't promise a single
memory pass. The following scalar objective combines several primitives:

```lean (name := sfmMixed)
-- The mean contributes a factor of one third to each input
-- derivative.
def sfmMixed : autograd.TensorFunction [3] [] :=
  fun xs => do
    let sq ← nn.functional.square xs
    let up ← nn.functional.shift sq 1
    let sc ← Ops.apply .scale
        (up, .data (Ops.dataConst
          (Tensor.scalar (1 / 2))), ())
    nn.functional.mean sc
```

The composite is $`g(x)=\frac1{3}\sum_i \tfrac12(x_i^2+1)`, so
$`\partial g/\partial x_i=\tfrac13 x_i`:

```lean (name := sfmMixedGrad)
-- The three coordinates should have gradients xᵢ / 3.
#eval do
  let xs : Tensor Float [3] := [1.0, 2.0, 3.0]
  let g ←
    autograd.grad (σ := [3]) (α := Float) sfmMixed xs
  IO.println s!"grad = {g}"
```

```leanOutput sfmMixedGrad (whitespace := lax)
grad = [0.333333, 0.666667, 1.000000]
```

`detach` keeps the forward value and removes the derivative contribution. In
$`h(x)=x\cdot\operatorname{detach}(x)` the forward value is $`x^2`, but the second factor is a
constant for differentiation, so the transform returns $`\operatorname{detach}(x)`, which is $`3`
at $`x=3` instead of $`6`. This is the stop-gradient rule, not the classical derivative of
$`x^2`:

```lean (name := sfmDetach)
-- Only the first factor contributes a derivative path
-- through this product.
def sfmDetached : autograd.TensorFunction [] [] :=
  fun x => do
    let c ← Ops.apply .detach (x, ())
    nn.functional.mul (s₁ := []) (s₂ := []) x c

#eval do
  let x : Tensor Float [] := Tensor.full [] 3.0
  let g ←
    autograd.grad (σ := []) (α := Float)
      sfmDetached x
  IO.println s!"h(3) = 9, stop-gradient result = {g.item}"
```

```leanOutput sfmDetach (whitespace := lax)
h(3) = 9, stop-gradient result = 3.000000
```

In that output, `h(3) = 9` is literal text in the format string; only the gradient is computed.
Self-supervised objectives and the detached targets of temporal-difference learning use the same
stop-gradient mechanism.

# Changing The Inner Coefficient

Changing the coefficient in the exponent changes the derivative in two ways: the exponential takes
a different value, and the chain rule contributes the new coefficient. The scaled exponential
{src "TorchLeanExamples/Transcendentals.lean"}[`exponential`] computes $`x\mapsto e^{cx}` for an
integer $`c`, and at $`c=-3` its derivative at $`0.5` is $`-3e^{-1.5}`:

```lean (name := sfmThree)
-- Update the closed form when the inner coefficient
-- changes.
def sfmSteeper : autograd.TensorFunction [] [] :=
  TorchLeanExamples.Transcendentals.exponential
    (scale := -3)

#eval do
  let x : Tensor Float [] := Tensor.full [] 0.5
  let g ←
    autograd.grad (σ := []) (α := Float) sfmSteeper x
  IO.println s!"autograd       = {g.item}"
  IO.println s!"-3e^-1.5       = {-3.0 * Float.exp (-1.5)}"
  IO.println s!"stale -2e^-1   = {-2.0 * Float.exp (-1.0)}"
```

```leanOutput sfmThree (whitespace := lax)
autograd       = -0.669390
-3e^-1.5       = -0.669390
stale -2e^-1   = -0.735759
```

Autograd returns $`-3e^{-1.5}`, the derivative of the program as edited. The closed form for
$`c=-2`, namely $`-2e^{-1}`, is printed as a stale reference that autograd doesn't match. Keeping an
independent closed form lets a test detect when the implementation and the intended formula
diverge.

The example also shows that the size of a coefficient doesn't by itself predict the size of the
derivative. At `x = 0.5`, going from `-2` to `-3` increases the chain-rule factor but decreases the
exponential from `exp(-1)` to `exp(-1.5)`. The product has magnitude `0.669390`, smaller than the
`0.735759` for $`c=-2`, so a smaller gradient here isn't evidence that the inner scale was ignored.

# The Real-Valued Derivative Theorem

The computations above run in host `Float` at the input `0.5`. Over the reals, the derivative of
`exp` is a theorem about the `exp` arm of the operator table, at every shape:

```lean (name := sfmAdjoint)
-- The theorem covers every real input and cotangent of
-- every shape.
#check @TorchLean.Op.exp_backward_eq_adjoint
```

```leanOutput sfmAdjoint (whitespace := lax)
@Op.exp_backward_eq_adjoint : ∀ {s : Shape} (x δ : Tensor ℝ s),
  HasFDerivAt (fun y => ((Op.exp.rule?.get ⋯).forward (y, ())).1)
      (Tensor.slopeCLM fun c => Real.exp (x.get c)) x ∧
    ((Op.exp.rule?.get ⋯).backward (x, ()) (δ, ())).1 =
      (ContinuousLinearMap.adjoint
        (fderiv ℝ (fun y => ((Op.exp.rule?.get ⋯).forward (y, ())).1) x)) δ
```

The theorem says two things. The map that multiplies each entry of a tangent by `Real.exp` of the
corresponding input entry is the Fréchet derivative of the arm's forward map at `x`, and the arm's
backward rule is the adjoint of that derivative for the Euclidean inner product of tensors. The
shape `s` is arbitrary, so the rank-zero shape of the examples is included, and the cotangent `δ` is
arbitrary, while `grad` uses only the unit seed. Its axioms are:

```lean (name := sfmAxioms)
-- Inspect the theorem dependencies separately from
-- executable numerical behavior.
#print axioms TorchLean.Op.exp_backward_eq_adjoint
```

```leanOutput sfmAxioms (whitespace := lax)
'TorchLean.Op.exp_backward_eq_adjoint' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
```

These are the three standard Lean axioms, with no `sorryAx` and no TorchLean-specific axiom.

The theorem is about the real-valued operation. Relating it to host `Float`, CUDA or LibTorch needs
the runtime refinement results of {ref "runtime-approximation"}[Runtime Approximation], which
{ref "autograd-proofs"}[Autograd Proofs] connects to the differentiation rules.

# The Domain Of `log`

The real logarithm is defined for positive arguments, and its derivative

$$`\frac{d}{dx}\log x=\frac1x`

carries the same hypothesis. Floating-point arithmetic has no such hypothesis; it has NaN and
infinity instead:

```lean (name := sfmFloatLog)
-- Direct host arithmetic exposes exceptional values without
-- a domain guard.
#eval (Float.log (-1.0), Float.log 0.0)
```

```leanOutput sfmFloatLog (whitespace := lax)
(NaN, -inf)
```

Host floating-point operations and the differentiation transforms follow IEEE 754 on these inputs,
as PyTorch does, while total real-valued denotations treat them differently.

At the positive input $`2`, the transform returns the expected value and derivative:

```lean (name := sfmLogGood)
-- At a positive argument the value and the derivative
-- are those of the real logarithm.
def sfmLog : autograd.TensorFunction [] [] :=
  fun x => Ops.apply .log (x, ())

#eval do
  let x : Tensor Float [] := Tensor.full [] 2.0
  let (g, y) ←
    autograd.grad (σ := []) (α := Float) sfmLog x
      (value := true)
  IO.println s!"log 2 = {y.item}, grad = {g.item}"
```

```leanOutput sfmLogGood (whitespace := lax)
log 2 = 0.693147, grad = 0.500000
```

Outside the positive domain the transform raises no error, on any device: the forward value is
IEEE's NaN or $`-\infty`, and the pullback applies the registered $`1/x` formula:

```lean (name := sfmLogBad)
-- Value and gradient outside the real log domain: neither
-- raises an error.
#eval do
  for x0 in [-1.0, 0.0] do
    let x : Tensor Float [] := Tensor.full [] x0
    let (g, y) ←
      autograd.grad (σ := []) (α := Float) sfmLog x
        (value := true)
    IO.println s!"log {x0} = {y.item}, grad = {g.item}"
```

```leanOutput sfmLogBad (whitespace := lax)
log -1.000000 = NaN, grad = -1.000000
log 0.000000 = -inf, grad = inf
```

PyTorch applies the same $`1/x` backward formula on these inputs:

```
>>> # Inspect the registered backward formula at inputs
>>> # outside the real log domain.
>>> x = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
>>> y = torch.log(x); torch.autograd.grad(y, x)
(tensor(-1., dtype=torch.float64),)
>>> x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
>>> y = torch.log(x); torch.autograd.grad(y, x)
(tensor(inf, dtype=torch.float64),)
```

The value $`-1` is what the formula gives, but it isn't a derivative of the real logarithm, whose
domain excludes $`-1`. A parameter update computed from it can hide an invalid forward loss; the NaN
value is the signal. The real-valued theorems about `log` keep the hypothesis $`x>0`, which the
runtime doesn't check.

Writing $`\log(x+\epsilon)` doesn't fix this for arbitrary negative $`x`, because adding a small
positive $`\varepsilon` doesn't make a negative number positive. The options that work are:

- prove the precondition $`x>0` where the model guarantees it
- construct a positive quantity (for instance $`\operatorname{softplus}(x)+\varepsilon`) and
  document that you changed the model
- call a deliberately total operation and state its semantics.

TorchLean provides `safeLogSoftplus` for models that need the third option. Its argument is
positive whenever its epsilon is, and its specification is a definition:

```lean (name := sfmSafeLogSpec)
-- Read the transformed argument: safeLogSoftplus changes
-- the model even at positive inputs.
#print Activation.safeLogSoftplus
```

```leanOutput sfmSafeLogSpec (whitespace := lax)
def TorchLean.Activation.safeLogSoftplus : {α : Type} → [inst : Context α] → α →
  optParam α Algebraic.defaultEpsilon → α :=
fun {α} [Context α] x ε =>
  MathFunctions.log (Activation.softplus x + ε)
```

So $`\operatorname{safelog}(x;\varepsilon)=\log(\operatorname{softplus}(x)+\varepsilon)`, with
derivative $`\operatorname{softplus}'(x)/(\operatorname{softplus}(x)+\varepsilon)`, and both are
defined for every real $`x` when $`\varepsilon>0`. An arbitrary `Context` or an invalid epsilon
doesn't provide that guarantee. The runtime operation and the specification, side by side at the
inputs where raw `log` returns NaN and $`-\infty`:

```lean (name := sfmSafeLog)
-- Compare the selected runtime rule with the
-- softplus-plus-epsilon specification.
def sfmSafeLog : autograd.TensorFunction [] [] :=
  fun x =>
    Ops.apply .safeLogSoftplus
        (x, .data (Ops.dataConst
          (Tensor.scalar Algebraic.defaultEpsilon)), ())

#eval do
  for x0 in [2.0, -1.0, 0.0] do
    let x : Tensor Float [] := Tensor.full [] x0
    let (g, y) ←
      autograd.grad (σ := []) (α := Float)
        sfmSafeLog x (value := true)
    let spec := Activation.safeLogSoftplus x0
    IO.println s!"x = {x0}"
    IO.println s!"  runtime {y.item}, spec {spec}"
    IO.println s!"  grad {g.item}"
```

```leanOutput sfmSafeLog (whitespace := lax)
x = 2.000000
  runtime 0.754679, spec 0.754679
  grad 0.414117
x = -1.000000
  runtime -1.160713, spec -1.160713
  grad 0.858517
x = 0.000000
  runtime -0.366511, spec -0.366511
  grad 0.721346
```

The runtime and the specification agree to every printed digit, as does the PyTorch computation
with the same $`\varepsilon=10^{-6}`:

```
# Match the transformed logarithm and epsilon used by the
# Lean example.
import torch, torch.nn.functional as F
eps = 1e-6
for v in [2.0, -1.0, 0.0]:
    x = torch.tensor(v, dtype=torch.float64, requires_grad=True)
    y = torch.log(F.softplus(x) + eps)
    g, = torch.autograd.grad(y, x)
    print(f"safelog({v}) = {y.item():.6f}  grad = {g.item():.6f}")
```

```
safelog(2.0) = 0.754679  grad = 0.414117
safelog(-1.0) = -1.160713  grad = 0.858517
safelog(0.0) = -0.366511  grad = 0.721346
```

The first row shows that `safeLogSoftplus` changes the function even where the raw logarithm is
defined: $`\operatorname{safelog}(2)=0.754679`, while $`\log 2=0.693147`. Its softplus
transformation and epsilon therefore belong in the model definition and in any theorem about it.

The specifications have a subtlety of their own. Mathlib's real `log` and `sqrt` are total
functions: `Real.log 0 = 0`, `Real.log (-x) = Real.log x`, and `Real.sqrt x = 0` for `x ≤ 0`. The
rounded-real `NF` and `Rounded format` operations built in {ref "runtime-approximation"}[Runtime
Approximation] inherit that totalization and never produce NaN or infinity. A theorem about the
rounded-real layer therefore says nothing about the `NaN` printed above unless it states the
positivity hypothesis. Executable IEEE behavior is modeled by FloatLib binary32 and described in
{ref "floats"}[Floating-Point Semantics], and real-valued theorems should carry the domain
hypotheses they mean.

An inverse-problem loop can test the objective with `Float.isFinite` and reject the proposed
parameter state instead of updating from an invalid objective. A finite objective isn't
necessarily a useful one, though: a very large positive argument, an upstream overflow or later
arithmetic may need further checks. The real statement that softplus plus a positive epsilon is
positive is separate from finite-range and accuracy claims about its floating-point
implementation.

# Several Inputs

Scientific equations mix parameters with observations. The two-argument form of the same decay,

$$`g(b,x)=e^{-bx},`

has partial derivatives $`\partial_b g=-x\,e^{-bx}` and $`\partial_x g=-b\,e^{-bx}`. With both
arguments packed into one input tensor, `indexAt` reads each coordinate along a given axis, with
the index bounded by the shape:

```lean (name := sfmPair)
-- Coordinate zero is b and coordinate one is x in this
-- input interface.
def sfmDecay : autograd.TensorFunction [2] [] :=
  fun input => do
    let b ← Ops.apply
        (.indexAt (s := [2]) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (input, ())
    let x ← Ops.apply
        (.indexAt (s := [2]) ⟨0, by decide⟩ ⟨1, by decide⟩)
        (input, ())
    let bx ← nn.functional.mul (s₁ := [])
      (s₂ := []) b x
    let u ← Ops.apply .scale
        (bx, .data (Ops.dataConst
          (Tensor.scalar (-1))), ())
    Ops.apply .exp (u, ())

#eval do
  let v : Tensor Float [2] := [2.0, 0.5]
  let g ←
    autograd.grad (σ := [2]) (α := Float) sfmDecay v
  IO.println s!"grad (b, x) = {g}"
  let e := Float.exp (-1.0)
  IO.println s!"-x e^-bx    = {-0.5 * e}"
  IO.println s!"-b e^-bx    = {-2.0 * e}"
```

```leanOutput sfmPair (whitespace := lax)
grad (b, x) = [-0.183940, -0.735759]
-x e^-bx    = -0.183940
-b e^-bx    = -0.735759
```

PyTorch agrees, with the gradient taken with respect to two leaf tensors instead of two
coordinates:

```
>>> # Keep parameter and coordinate as separate leaves to
>>> # read both partial derivatives.
>>> b = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
>>> x = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
>>> torch.autograd.grad(torch.exp(-(b * x)), (b, x))
(tensor(-0.1839, dtype=torch.float64), tensor(-0.7358, dtype=torch.float64))
```

The arguments `⟨0, by decide⟩` and `⟨1, by decide⟩` have a `Fin` type bounded by the axis size, so
the proof that the coordinate exists is discharged during elaboration and an out-of-range read
can't be written. The type doesn't fix what the coordinates mean: shape `[2]` doesn't say that
position zero is the attenuation parameter and position one the observation. When the arguments
have different shapes or physical meanings, a typed input pack is usually clearer, and
`nn.functional.indexSelect` reads several positions along one axis at once when a subset of
features is wanted, passing only the vector of selected indices to the backend. Either way, the
feature order belongs to the input interface and its documentation.

Both partial derivatives are negative, but they measure different things. The first changes the
attenuation coefficient with the observation coordinate fixed, and the second changes the
coordinate with the coefficient fixed. At `[2, 0.5]` their magnitudes differ by a factor of four,
because the chain-rule factors are `0.5` and `2`. Before a gradient descent step can treat these
coordinates as comparable, it also needs a choice of parameter scaling and units. The packed tensor
fixes the order of the coordinates, and the model fixes which of them are unknowns.

# Inverse Problems

Let $`x_i` denote known observation locations, $`y_i` the measured values, and $`\eta_i` the
measurement errors. A model with unknown parameters $`\theta` assumes

$$`y_i=f_\theta(x_i)+\eta_i,`

and estimates $`\theta` by least squares from $`N>0` observations:

$$`
L(\theta)=
\frac1N\sum_{i=1}^{N}
\left(f_\theta(x_i)-y_i\right)^2.
`

The factor $`1/N` scales the gradient of every term. To isolate this reduction before introducing
residuals or unknown parameters, the next block averages the attenuation values themselves and
differentiates the mean with respect to its three input coordinates. Since
$`\frac{\partial}{\partial x_i}\frac1N\sum_j f(x_j)=\frac1N f'(x_i)` and $`f'(x)=-e^{-2x}`, each
coordinate should get $`-e^{-2x_i}/3`:

```lean (name := sfmMean)
-- Isolate mean reduction before adding residual weights
-- from a fitting objective.
def sfmBatchMean : autograd.TensorFunction [3] [] :=
  fun xs => do
    let u ← Ops.apply .scale
        (xs, .data (Ops.dataConst
          (Tensor.scalar (-2))), ())
    let e ← Ops.apply .exp (u, ())
    let a ←
      nn.functional.affine e (1 / 2) (1 / 10)
    nn.functional.mean a

#eval do
  let xs : Tensor Float [3] := [0.0, 0.5, 1.0]
  let g ←
    autograd.grad (σ := [3]) (α := Float) sfmBatchMean xs
  IO.println s!"grad     = {g}"
  let third := 1.0 / 3.0
  let closed : Tensor Float [3] :=
    [-third, -third * Float.exp (-1.0),
      -third * Float.exp (-2.0)]
  IO.println s!"-e^-2x/3 = {closed}"
```

```leanOutput sfmMean (whitespace := lax)
grad     = [-0.333333, -0.122626, -0.045112]
-e^-2x/3 = [-0.333333, -0.122626, -0.045112]
```

The offset $`\tfrac1{10}` contributes nothing to any partial derivative: an additive bias in a
forward model doesn't appear in the gradient with respect to its inputs. If the offset were the
unknown, it would have to be a parameter.

This is the derivative of a mean output, not a least-squares parameter gradient. A least-squares
gradient also includes each residual and a factor of two, and residuals of different signs can
change its direction. To fit $`f_\theta`, the optimizer needs derivatives with respect to its
parameter pack, as in {ref "training-from-scratch"}[Training], and
{ref "backend-selection"}[Backend Selection] explains how the selected runtime records its
implementation and evidence. Neither resolves an ambiguity in the model itself: if both $`b` and
$`x` are unknown and the observations depend only on their product, different parameter pairs fit
equally well.

## Identifiability And A Flat Direction

Treat both inputs of `sfmDecay` as unknown parameters of a single observation. Its value depends on
them only through the product $`bx`, so every parameter pair on the hyperbola $`bx=1` predicts the
same value:

```lean (name := sfmFlat)
#eval do
  for (b, x) in
      [(2.0, 0.5), (1.0, 1.0), (4.0, 0.25)] do
    let v : Tensor Float [2] := [b, x]
    let (g, y) ←
      autograd.grad (σ := [2]) (α := Float) sfmDecay v
        (value := true)
    IO.println s!"b={b} x={x} g={y.item} grad={g}"
  -- The hyperbola through (2, 0.5) has tangent (b, -x)
  -- there, so this directional derivative must vanish.
  let v : Tensor Float [2] := [2.0, 0.5]
  let d ←
    autograd.grad (σ := [2]) (α := Float) sfmDecay v
  IO.println
    s!"grad . (2, -0.5) = {2.0 * d[0] - 0.5 * d[1]}"
```

```leanOutput sfmFlat (whitespace := lax)
b=2.000000 x=0.500000 g=0.367879 grad=[-0.183940, -0.735759]
b=1.000000 x=1.000000 g=0.367879 grad=[-0.367879, -0.367879]
b=4.000000 x=0.250000 g=0.367879 grad=[-0.091970, -1.471518]
grad . (2, -0.5) = 0.000000
```

For any observed target, these three parameter vectors give the same residual and hence the same
least-squares loss. The last line is the local form of the same fact: the gradient is
$`-e^{-bx}(x,b)`, the tangent to the level curve at $`(b,x)` is $`(b,-x)`, and their inner product
is $`-e^{-bx}(xb-bx)=0`. In `Float` it is zero here as well, because the two products cancel with
matching power-of-two scalings in this example.

The three rows share the product `bx` and differ in the individual coordinates. Their gradients
differ because the level curve has a different tangent at each point, while the predicted
observation stays `0.367879`. A nonzero gradient therefore doesn't rule out non-identifiability: it
can point across a level curve while giving no information along it.

Resolving the ambiguity needs more information. If a nonzero $`x` is known, one noiseless
observation $`y=e^{-bx}>0` determines $`b=-\log(y)/x`. If both coordinates remain unknown, more
measurements must constrain them independently. In a larger model, the smallest eigenvalue of the
Gauss-Newton matrix $`J^\top J`, where $`J` is the Jacobian of the observations with respect to
the unknown parameters, can reveal directions in which the predictions are locally insensitive.
For a single observation, that matrix is the outer product of one vector with itself, so it has
rank at most one and is singular at every $`(b,x)`; at $`(0,0)` its rank is zero. A floating-point
spectrum is evidence about one particular matrix, and a small eigenvalue alone doesn't prove
non-identifiability. When the model is simple enough, the proof is the algebraic statement that
$`(b,x)\mapsto f_{b,x}` is not injective, which the collision above witnesses at one point.

The vanishing directional derivative is local. Moving a finite distance along the straight tangent
line leaves the hyperbola, while moving along the hyperbola doesn't. Here the product identity
gives the global ambiguity. In a larger model without such an identity, a small numerical
directional derivative is only local evidence of weak sensitivity.

# PINN Residuals

For a PDE with differential operator $`\mathcal N`, written as

$$`\mathcal N[u]=0,`

a physics-informed neural network {Informal.citep pinn2019}[] represents the solution by a neural
field $`u_\theta(x,t)` and minimizes the residual at sampled collocation points,

$$`
L_{\mathrm{PDE}}(\theta)
=
\frac1N\sum_i
\left|\mathcal N[u_\theta](x_i,t_i)\right|^2,
`

where $`N` is the number of collocation points. Computing this objective and optimizing it need
derivatives with respect to different variables:

- derivatives with respect to *input coordinates* build the PDE terms $`u_t`, $`u_x`, $`u_{xx}`
- derivatives with respect to *parameters* drive the optimizer.

The input-coordinate part is a function transform of a small map, which is what `jacfwd` and
`hessian` compute. The transport equation $`u_t+2u_x=0` has the travelling-wave solution
$`u(x,t)=e^{x-2t}`, so its real input derivatives cancel exactly:

```lean (name := sfmPinn)
-- Read spatial and temporal coordinates in the same order
-- used by the residual.
def sfmField : autograd.TensorFunction [2] [] :=
  fun input => do
    let x ← Ops.apply
        (.indexAt (s := [2]) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (input, ())
    let t ← Ops.apply
        (.indexAt (s := [2]) ⟨0, by decide⟩ ⟨1, by decide⟩)
        (input, ())
    let drift ← Ops.apply .scale
        (t, .data (Ops.dataConst
          (Tensor.scalar (-2))), ())
    let arg ← nn.functional.add (s₁ := [])
      (s₂ := []) x drift
    Ops.apply .exp (arg, ())

#eval do
  let p : Tensor Float [2] := [0.3, 0.1]
  let d ←
    autograd.jacfwd (σ := [2]) (α := Float) sfmField p
  IO.println s!"(u_x, u_t) = {d}"
```

```leanOutput sfmPinn (whitespace := lax)
(u_x, u_t) = [1.105171, -2.210342]
```

Here $`u_x=e^{0.1}=1.105171` and $`u_t=-2e^{0.1}=-2.210342`, so the residual $`u_t+2u_x` is zero,
and exactly zero in `Float` as well because the two values differ by a power of two. PyTorch's
`torch.func.jacfwd` on the same function returns `[1.105171, -2.210342]` and a residual of
`0.000000`.

A zero residual is a statement about one equation, not about the field. The same $`u` doesn't solve
the diffusion equation $`u_t=u_{xx}`, and the second input derivatives give the size of the
violation:

```lean (name := sfmHeat)
-- Use the spatial Hessian entry to test a different
-- differential equation.
#eval do
  let p : Tensor Float [2] := [0.3, 0.1]
  let h : Tensor Float [2, 2] ←
    autograd.hessian (σ := [2]) (α := Float) sfmField p
  let (d, y) ←
    autograd.grad (σ := [2]) (α := Float) sfmField p
      (value := true)
  let uxx := h[0][0]
  IO.println s!"u           = {y.item}"
  IO.println s!"hessian     = {h}"
  IO.println s!"u_t + 2 u_x = {d[1] + 2.0 * d[0]}"
  IO.println s!"u_t - u_xx  = {d[1] - uxx}"
```

```leanOutput sfmHeat (whitespace := lax)
u           = 1.105171
hessian     = [[1.105171, -2.210342],
 [-2.210342, 4.420684]]
u_t + 2 u_x = 0.000000
u_t - u_xx  = -3.315513
```

`hessian` returns a `Tensor Float [2, 2]` with rows $`(u_{xx},u_{xt})` and $`(u_{tx},u_{tt})`,
indexed by the two input coordinates. For this field the entries are $`u`, $`-2u`, $`-2u` and
$`4u`, the powers of the drift coefficient that differentiating $`e^{x-2t}` twice produces. The
transport residual is zero and the diffusion residual is $`-3u`, so the field satisfies one equation
and not the other, and the residual has to encode the intended differential operator. The Hessian
costs one Hessian-vector product per input coordinate, which is why input-coordinate derivatives
are cheap on a two-dimensional domain while second derivatives in parameter space aren't.

The off-diagonal entries agree because both mixed derivatives of this smooth exponential equal
`-2u`. Selecting `[0][0]` extracts `u_xx`, and selecting another entry would define a different
residual although every entry has the same scalar type. The coordinate order fixed when the input
is unpacked must therefore be the one used when the differential operator is assembled.

A residual that vanishes at sampled points says nothing about the field between them, and a PDE
solution also has to meet its initial and boundary conditions.
{ref "scientific-ml-verification"}[Scientific ML Verification] explains how a finite residual
artifact becomes a checked claim and what remains to be established over the domain.

The field above has no learned parameters. It checks the coordinate derivatives needed to assemble
a residual, using a closed-form field with known answers, and the Hessian shown is a coordinate
Hessian, not the Hessian of a training objective. Training a neural field adds a derivative of the
residual with respect to the parameter state.

For that step, `autograd.Model.derivative` evaluates repeated input-directional derivatives of a
sequential model, and `autograd.Model.derivativeBackward` pulls a residual cotangent back to the
model parameters. A direction tensor with rows `[dx, dx]` selects the second derivative in
direction `dx`, and rows `[dx, dt]` select a mixed derivative; each row has the input shape. We
implement both by nesting dual scalars around the existing evaluator and reverse pass, with the
directions and the supplied cotangent held constant.

The runnable example trains a tanh MLP on $`u''=-2` over $`[-1,1]`, with zero values at both
boundaries and no solution labels:

```terminal
scripts/lake.sh exe torchlean pinn
```

Its loss is half the mean squared equation residual plus half the mean squared boundary residual.
For each equation term, the pullback seed is the residual divided by the number of collocation
points. The returned parameter gradients are added to the boundary gradients and passed to
`nn.sgdStep`. In a 1,500-step CPU run, the objective fell from `2.324871` to `0.008627`. The exact
solution $`1-x^2` appears only in the final comparison and supplies no training data. As before,
sampled residuals don't establish a uniform guarantee over the domain.

# Floating-Point Transcendentals

Over the reals,

$$`e^{a+b}=e^ae^b.`

In floating point the two sides are different programs. Each `exp` call rounds, the product rounds
again, and the two roundings needn't land on the same representable number:

```lean (name := sfmExpIdentity)
-- Scale the discrepancy for display without changing either
-- exponential program.
#eval
  ( (Float.exp (1.0 + 1.0)
      - Float.exp 1.0 * Float.exp 1.0) * 1e18
  , (Float.exp (0.7 + 1.3)
      - Float.exp 0.7 * Float.exp 1.3) * 1e18 )
```

```leanOutput sfmExpIdentity (whitespace := lax)
(888.178420, -888.178420)
```

Both differences are one unit in the last place of $`e^2\approx7.389`, scaled by $`10^{18}` to make
them visible. Their opposite signs show that neither evaluation is consistently larger. PyTorch in
float64 gives the same two values (`888.1784197001252` and `-888.1784197001252`), which is a parity
observation; it doesn't establish that both dispatch to the same implementation of `exp`. A theorem
about the real identity specifies neither floating-point evaluation, so a proof obligation stated
over $`ℝ` needs a rounding or refinement step before it says anything about the numbers a run
produces.

{Informal.citet goldberg1991}[] explains rounding and evaluation-order effects.
{Informal.citet flocq2011}[] separates formats from rounding operators in Coq, a separation that
TorchLean's float layer also uses. {Informal.citet boldo2015}[] connects rounded-arithmetic proofs
to emitted code in CompCert. {ref "floating-point-literature"}[Rounding Error Analysis] discusses
how TorchLean's layer relates to each of them.

FloatLib's executable transcendental approximations are deterministic definitions, and
{ref "fp32-soundness"}[Float32 Soundness] states what has been proved about them. A universal
correctly-rounded contract hasn't been proved. A passing derivative check at $`\exp(-2x)` supports
that input on that code path, but it doesn't establish accuracy for `exp`, `log`, `sin` or `cos`
over all finite bit patterns.

# Variations And Further Reading

Three variations isolate different parts of the model:

1. Replacing the $`-2` by a parameter and querying its gradient turns the forward model into the
   inverse problem above.
2. Widening `sfmBatchMean` from three observations to thirty reduces the contribution of each
   unchanged coordinate by the factor predicted by $`1/N`.
3. Evaluating the same finite input through FloatLib binary32 and host Float compares different
   arithmetic interpretations of the formula.

Change one choice at a time and update the independent derivative calculation with it, as the
inner-coefficient example changed both the exponential argument and its chain-rule factor.

Sources and further reading:

- {src "TorchLeanExamples/Transcendentals.lean"}[`Transcendentals.lean`], the scaled
  exponential used above
- {src "TorchLean/NN/Functional.lean"}[`TorchLean/NN/Functional.lean`], the
  `nn.functional` primitives
- {src "TorchLean/Tensor/Layers/Activation.lean"}[`Activation.lean`], the `softplus` and
  `safeLogSoftplus` specifications
- {Informal.citet baydin2018}[] on automatic differentiation, and {Informal.citep pytorch2019}[]
  for the framework the comparisons above use
- {Informal.citet pinn2019}[] for the residual objective
- {Informal.citet goldberg1991}[], {Informal.citet flocq2011}[], and {Informal.citet boldo2015}[]
  on floating-point arithmetic and its formalizations.

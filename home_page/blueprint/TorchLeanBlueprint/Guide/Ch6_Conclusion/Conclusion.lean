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
import TorchLean.Tensor.Context.Real
import TorchLean.NN.Gradients.Activation
import FloatLib
import FloatLib.Floats.Formats.Flocq.Theory.Error.Directed
import TorchLean.Verify.CROWN
import TorchLean.NN.PyTorch.Import
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open FloatLib.Numerics
open FloatLib.Floats.Formats.Flocq
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: the conclusion, with a closing worked example. -/

#doc (Manual) "Conclusion" =>
%%%
tag := "conclusion"
file := "Conclusion"
%%%

TorchLean is a framework for tensor programming, machine learning and scientific computing in
Lean 4. Its specifications, executable implementations and proofs are definitions and theorems of
one library, so a theorem and an execution can refer to the same definition, instantiated at
different scalar types.

Our motivation goes beyond checking algorithms that already exist. A formal specification of an ML
algorithm lets us study how it behaves once it is implemented, identify errors in implementations
and explore new algorithms with the same definitions we execute.

# What TorchLean Supports

The tensor type `Tensor α s` has a scalar type `α` and a shape `s : Shape`, and the `Storage`
typeclass abstracts how the elements are stored. Tensor operations are generic in the scalar type,
so the same operations work over `Float`, the real numbers, FloatLib formats and other scalar types,
and shape constraints are checked during elaboration. Models are built from layers whose parameters
are typed tensors, and training is a function from one training state, the parameters together with
the optimizer's state, to the next. On top of these sit datasets and loaders, optimizers, a run
configuration for precision and backends, and the architectures of
{ref "ch-applications"}[chapter 13], from residual networks and transformers to diffusion models
and reinforcement learning with PPO.

Automatic differentiation composes JVPs in forward mode and accumulates VJPs on a tape in reverse
mode, and the proofs cover local derivative rules, their composition and correctness at the level of
whole graphs. For example, `Tape.Graph.backwardDenseAll_eq_fderiv` states that over $`\mathbb R`, at
an input where the graph's nodes are differentiable, the backward sweep on a lowered graph succeeds
and the input block of its result is the adjoint of the Fréchet derivative of the forward map,
applied to the seed ({ref "autograd-proofs"}[Autograd Proofs]).

The operators are the constructors of one type, `TorchLean.Op`, indexed by the typed ports of their
inputs and outputs. Each carries its mathematical specification, shape rules, executable semantics
and derivative rules, and, where they are established, floating-point error bounds, backend kernels
and verification rules ({ref "operator-semantics"}[Operator Semantics]). The operator catalog in
{ref "registered-operators"}[Registered Operators] is generated from the library. The graph IR is a
list of nodes over these operators with a checker and an evaluator, and `IR.lowerForward_eq_ok`
states that a successful lowering of a Lean model returns the recorded typed graph's value on every
input. Computations from existing frameworks enter the same IR: PyTorch programs through FX and ATen
capture, JAX programs through their jaxprs, and StableHLO modules as MLIR text or bytecode. Each
importer accepts a specified fragment of its source language, and an imported graph can be evaluated
with TorchLean's reference semantics, compared against the framework's own execution, and analyzed
with the same IR theorems as a lowered Lean model
({ref "ir-and-compilers"}[IR and Compilers], {ref "stablehlo"}[StableHLO]).

FloatLib supplies the IEEE formats, rounding and configurable precision, so a numerical result
states the arithmetic it assumes; its `roundoff` tactic derives rounding-error bounds for the
registered operators where its analysis succeeds
({ref "ch-floating-point"}[chapter 8]). Kernels generated from Lean definitions of scalar
computations are compiled at run time with NVRTC on NVIDIA GPUs and hipRTC on AMD GPUs, while
LibTorch provides tensor storage and its native operations ({ref "ch-gpu-and-kernels"}[chapter 9]).
For verification, TorchLean implements interval bound propagation and CROWN, certificate checkers
with soundness theorems, two-stage workflows in which an external tool proposes a certificate that
Lean checks, and residual certificates for scientific ML ({ref "ch-verification"}[chapter 10]).
{ref "ch-ml-foundations"}[Chapter 11] formalizes results in learning theory, optimization,
approximation theory and numerical linear algebra for the same tensors and models.

Formalizing operators precisely is also a way of finding bugs in existing libraries.
{ref "ch-software-bugs"}[Chapter 12] catalogs classes of ML software bugs, each with its expected
mathematical behavior, an executable reproducer and the Lean result.

# Mathematical and Executable Foundations

A TorchLean definition is usually generic in its scalar type. At $`\mathbb R` it denotes a
mathematical function, at `Float` it executes on the host, and at a FloatLib format it executes in
that format's arithmetic; the `Context` instance supplies the operations in each case. A theorem
about such a definition is about the expression that runs, at the scalar type the theorem names, and
the scalar instance decides what its arithmetic means.

Shapes and layer composition, mathematical operator specifications, the registered operators with
their rules and certificates, graph well-formedness, autograd rules, generic rounding,
rounding-error bounds of operators, finite FP32 mathematics, executable binary32 reference
algorithms, optimizer laws and checker soundness are all stated as named definitions or theorems
with explicit hypotheses. TorchLean declares no axioms of its own, and `scripts/lake.sh lint` fails
unless every theorem of the library, its examples and its tests depends on at most `propext`,
`Classical.choice` and `Quot.sound`.

The statements behind each area live in these source directories:

:::table +header
*
  * directory
  * what to inspect
*
  * `TorchLean/NN/Op`, `TorchLean/NN/Tape`, `TorchLean/NN/FDeriv`, `TorchLean/NN/RL`,
    `TorchLean/Verify/RuntimeApprox`, and `TorchLean/NN/Gradients`
  * operator certificates, autograd soundness, RL, runtime approximation and rounding-error bounds,
    analytic gradients
*
  * `TorchLeanExamples/DeepDives/Floats`
  * rounded-real binary32 analysis, finite-operation bridges, and real-scale quantization
*
  * FloatLib dependency
  * generic rounding theory, configured executable scalars, and scalar interval arithmetic
*
  * `TorchLean/Verify/CROWN`, `TorchLean/NN/LearningTheory`, and `TorchLean/NN/Optimizer`
  * bound propagation, learning theory, and optimizer mathematics
*
  * `TorchLean/Tensor`
  * shape algebra and tensor representation identities
*
  * `TorchLean/Tensor/Op` and `TorchLean/Tensor/Layers`
  * the operator table `TorchLean.Op` with each operator's rule, operator definitions, and their
    local semantic laws
*
  * `TorchLean/NN/IR`
  * graph invariants, shape soundness, semantic interfaces, and the operator graph with the
    theorems relating it to the evaluator
*
  * `TorchLean/Verify`
  * artifact checkers and acceptance implications
*
  * `TorchLean/NN/Session`, `TorchLean/NN/Module`, `TorchLean/NN/Builder`, `TorchLean/NN/Trainer`,
    and `TorchLean/NN/Models`
  * execution and public interfaces, connected to selected proved models
:::

To check a claim, find the declaration that supports it and follow its imports and hypotheses.
A module with many theorems doesn't thereby have a proved runtime implementation, and a thin API
module can still
expose a well-supported operation by delegating to a proved specification.

## Theorem Hypotheses

The theorems that support a claim come with different kinds of hypotheses. Derivative rules use
Mathlib's `HasDerivAt`, which states differentiability with a specified derivative at a point
{Informal.citep mathlib2020}[]:

```lean (name := ccRelu)
open Activation in
#check @hasDerivAt_relu
```

```leanOutput ccRelu (whitespace := lax)
hasDerivAt_relu : ∀ (x : ℝ), x ≠ 0 →
  HasDerivAt relu (reluDeriv x) x
```

The arguments of `HasDerivAt` are the function, its derivative value and the point: here `relu`,
`reluDeriv x` and `x`. The theorem identifies the derivative specification with the ordinary real
derivative at every nonzero point, where it is zero for negative inputs and one for positive
inputs. The premise `x ≠ 0` excludes ReLU's kink, where the left and right derivatives differ, and
a caller must establish it before using the conclusion. PyTorch selects 0 at zero for its backward
rule {Informal.citep pytorch2019}[]; that convention can be specified and checked, but it isn't an
ordinary derivative of ReLU at zero.

FloatLib proves rounding facts generically in the radix and the exponent function, and TorchLean
instantiates them for its numerical models:

```lean (name := ccRound)
#check @round_abs_error_le_ulp
```

```leanOutput ccRound (whitespace := lax)
@round_abs_error_le_ulp : ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] (rnd : ℝ → ℤ)
  [ValidRnd rnd] (x : ℝ),
  |FloatLib.Floats.Formats.Flocq.round rnd x - x| ≤ ulp β fexp x
```

The radix `β` and the exponent function `fexp` determine the set of representable numbers, and
`rnd` rounds a real significand to an integer. `ValidExp` supplies laws for the exponent function,
and `ValidRnd` requires the rounder to be monotone and to fix every integer. The conclusion bounds
the absolute error of one rounding by one unit in the last place at the input. Because any valid
rounding is allowed, this isn't the sharper half-ULP bound of rounding to nearest, nor an IEEE
overflow or whole-network error theorem. Choosing a new format means supplying those laws, after
which the same theorem applies. This separation of formats and rounding is developed in
{Informal.citet flocq2011}[] and {Informal.citet boldo2015}[], and we work through FloatLib's
definitions in {ref "floats"}[Floating-Point Semantics].

Checker soundness theorems have a third kind of hypothesis, a Boolean acceptance equality; the
worked example below shows one. Expensive search can propose evidence outside the kernel, while a
sound checker and a kernel-checked acceptance witness establish the resulting proposition
{Informal.citep necula1997}[].

## Numerical Semantics

A numerical claim is stated at one of three levels of representation:

```
FloatLib.Floats.Formats.Flocq
  generic radix, format, and rounding mathematics; FloatRep and NF

Rounded format
  rounded-real semantics on the grid of a binary format, with no upper exponent cutoff

FloatLib.Floats.ExecFloat.Binary e f
  configured executable binary representation and operations
  8 23 gives binary32; 15 112 gives binary128; valid custom widths use the same API
```

The generic theory supports reasoning about spacing and rounding across formats
{Informal.citep flocq2011}[], and configured values also retain encodings and exceptional values.
Connecting either account to a CPU or GPU run requires the contract of the selected provider.

Let $`f` be the target function, $`F_{\mathbb R}` the ideal real-valued network, and
$`F_{\mathrm{runtime}}` its runtime implementation. With both outputs interpreted in a common real
space, the total error splits as

$$`
|F_{\mathrm{runtime}}(x)-f(x)|
\leq
|F_{\mathrm{runtime}}(x)-F_{\mathbb R}(x)|
+
|F_{\mathbb R}(x)-f(x)|.
`

The first term is the numerical implementation error. Rounding theorems at the
`Rounded .binary32` or FloatLib binary32 level bound it once the runtime is connected to that
formal semantics. The second term, the model approximation error, is the subject of the real-valued
theory in {ref "approximation-theory"}[Approximation Theory]. Bounds on the two terms must use
compatible input domains and the same parameters to give an end-to-end bound against $`f`.

For the first term, FloatLib's `roundoff` tactic states rounding theorems in every IEEE format for
the routes of the registered operators where its analysis succeeds, with or without premises, and a
composite route gets its bound as a chain of its operators' bounds. A route conditional on computed
values doesn't give an a priori bound. Hand proofs bound FlashAttention's online softmax (taking
the scores as inputs, so the rounding of the score product isn't included). For a pre-normalization
transformer block at GPT-2-small sizes, a theorem bounds the block in binary32 or binary64 within
`0.589` of the exact block per token: its hypotheses are bounds on the exact stages and the
weights, and its stores are unrounded. It covers the op-table block run on the rounded-real
carrier of the format, which has no upper exponent bound, so nothing overflows; the theorem
doesn't cover native `Float32`.

# Limits of Verification Coverage

Proofs establish propositions about formal objects under their stated hypotheses, and several parts
of a realistic ML workflow lie outside them. No theorem relates an imported document to its
framework source; an imported graph is analyzed as the IR program the importer wrote.
`Tape.Graph.backwardDenseAll_eq_fderiv` is a statement about the exact tape model, and no runtime
path sweeps a lowered tape. A proof about a generated GPU kernel expression relates it to its scalar
specification and doesn't cover the GPU compiler, the driver or the hardware. Rounded-real bounds,
the transformer block bound among them, are stated on a grid with no upper exponent, so they say
nothing about overflow; the analyses of configured IEEE formats carry finiteness premises instead.
Tests exercise wiring, FFI, builds, command lines, documentation and platform behavior that the
propositions may not cover, so validation should include the paths an application actually uses.

## Runtime Boundaries

An end-to-end ML workflow crosses boundaries that the Lean kernel can't inspect directly:

:::table +header
*
  * Lean-side object
  * Boundary needed to connect it to a run
*
  * typed tensor or model
  * dataset loader, parameter artifact, and preprocessing
*
  * operation graph semantics
  * model lowering, importer, or compiler
*
  * FloatLib binary32 reference operation
  * CPU/CUDA kernel, compiler, driver, and hardware conformance
*
  * spectral or matrix operation contract
  * cuFFT, cuBLAS, LibTorch, or another selected provider
*
  * checker acceptance theorem
  * acceptance proof, artifact identity, and conformance of the executed checker
*
  * PINN or neural-operator proposition
  * equation encoding, simulator, sampling, and dataset provenance
:::

Kernel capsules record the registered operator they implement, provider, device, shape and layout
contracts, numerical policy, derivative implementation responsibility, and evidence. Artifact
parsers and policy gates reject malformed or inadmissible input. These mechanisms make the
remaining trust visible, but wrapping a native library or Python script in a Lean function doesn't
make it proved.

## Backend Contracts

Large models rely on specialized matrix multiplication, convolution, attention and FFT libraries.
TorchLean specifies those operations and dispatches them to a provider, with a stated contract for
the values and derivatives the provider returns:

```
one semantic operation graph
  -> several admissible kernel providers
  -> explicit contract and evidence per boundary
```

TorchLean records graph structure, shapes, loss, optimizer semantics and proof statements, while a
provider supplies a fast value or a local VJP. A provider's assurance level ranges from a proved
internal implementation to a checked or explicitly trusted external kernel, and the capsule
records which. Examples that dispatch backend operations report their contracts with
`--show-backend`:

```terminal +output
$ scripts/lake.sh exe torchlean quickstart_mlp --steps 3 --show-backend
== Quickstart: simple MLP training (seed=0, steps=3) ==
...
  linear: reference.linear provider=reference trust=checked
      vjp=torchlean-tape reduction=fixed-left
    shape: shape safety for linear; guarded at runtime by portable
      runtime shape checks
    layout: canonical-tensor layout compatibility for linear;
      guarded at runtime by typed tensor layout
    value: linear forward refines its TorchLean semantics; uses
      canonical definition TorchLean.Op.rule? directly
    vjp: linear torchlean-tape VJP refines its TorchLean semantics;
      uses canonical definition TorchLean.Op.rule? directly
```

Long lines are wrapped here; the tool prints one line per claim. `provider=reference` identifies the
selected implementation, and `trust=checked` records maintained runtime guards and regression
evidence, not a proof. `reduction=fixed-left` specifies the summation order, which can affect
floating-point results. The shape claim cites runtime checks and the layout claim the typed tensor
layout. The value and VJP claims cite `Op.rule?`, because the reference tape runs the forward map
and the pullback of the operator's rule. That is shared code, not a refinement theorem or a
floating-point accuracy guarantee. Strengthening one entry from shared code or test coverage to a
proof requires a theorem for the stated provider, semantics and numerical policy.

## Scientific ML

A PINN or neural operator is usually one stage of a longer pipeline:

```
equation and domain
  -> discretization or simulator
  -> dataset
  -> model and training
  -> prediction artifact
  -> residual, invariant, or error certificate
  -> Lean checker and theorem
```

Boundary conditions, quadrature, sampling coverage, simulator accuracy and interpolation between
grid points can dominate the final claim. A residual that is small at the collocation points says
nothing about the points in between unless another argument supplies that step, and for the
Fourier neural operator the discretization is part of the operator, not an implementation detail
{Informal.citep fno2021}[]. A checker soundness theorem can connect an accepted artifact to a
precise scientific claim, and validating a sufficient certificate doesn't require repeating the
external search or training {Informal.citep necula1997}[]. The guarantee still depends on the
encoded equation, domain and assumptions matching the scientific problem.

# TorchLean and the Lean Ecosystem

TorchLean is built on Mathlib {Informal.citep mathlib2020}[]. Its real analysis supplies the
derivatives (`HasDerivAt`, the Fréchet derivative `fderiv`) in which the autograd theorems are
stated, and its analysis, linear algebra and measure theory carry the results of
{ref "ch-ml-foundations"}[chapter 11]. FloatLib is our companion library for floating-point
arithmetic: it develops generic radix and rounding theory in the style of Flocq
{Informal.citep flocq2011}[], IEEE binary formats with configurable widths, executable
floating-point scalars and the `roundoff` tactic. TorchLean's numerical models are instances of
these definitions; `Rounded format`, for example, is FloatLib's `NF` at the exponent function of a
binary format with rounding to nearest, ties to even.

TorchLean also relies on Lean's tooling. The interactive widgets use ProofWidgets, the API
documentation is generated with doc-gen4, and this guide is written in Verso, whose Lean code blocks
are elaborated against the library every time the guide is built. A guide example that no longer
compiles, or whose printed output has changed, fails the build.

{ref "related-work"}[Related Work] compares TorchLean with ML compiler infrastructure, verified
compilers, formal semantics of tensor languages, verified automatic differentiation,
floating-point verification, neural network verification and differential testing of ML systems.

# Research Directions

There are several interesting directions here, particularly in numerical analysis and the
verification of ML infrastructure. One question we're particularly interested in is how numerical
errors propagate through different implementations of the same ML algorithm: how rounding,
precision and the choice of kernel affect training and inference, and which of those effects can
be bounded in advance.

A second set of questions concerns implementations rather than mathematical formulations. Most of
the theory of neural networks is stated for an idealized algorithm over the reals, while a
framework runs a particular program through an IR and a set of kernels. We want to reason about
that program directly and to establish the correspondence between a specification, the
intermediate representations it passes through and the code that executes. Since computations
from PyTorch, JAX and StableHLO enter one IR, this reasoning doesn't require rewriting a model in
Lean, as long as the model stays within the fragments the importers support.

We are also interested in whether formal verification can help identify bugs and guide the
development of more reliable ML software, and in using Lean to explore mathematical properties of
modern architectures. In each case the goal is to use the same definitions to study the
mathematical model and its implementation.

# A Closing Worked Example

The running example of {ref "running-example"}[chapter 1] is the regression model
$`F_\theta(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2`. Suppose we save its weights and biases and want
a bound on the saved model's predictions. The theorem must use those parameters and the inputs we
care about, and if it uses real arithmetic while the model runs in binary32, we also need a bound
on what rounding changes. The argument passes through a sequence of objects:

```
typed model
  -> initialized parameters
  -> executable graph and derivatives
  -> explicit scalar and backend semantics
  -> verifier input
  -> checked proposition
```

Shapes constrain composition, parameter artifacts identify the function being evaluated, and
numerical semantics determine how operations round. At the last step, a checker soundness theorem
states what follows from acceptance. A shifted ReLU, one hidden unit with its readout, keeps these
obligations small enough to inspect together.

## A Shifted ReLU

The function below is flat at 1 for real inputs at most 1 and grows with slope 2 after that point.
The same definition supports a universal theorem, two concrete evaluations, a box membership check
and the soundness theorem that turns checker acceptance into membership.

```lean (name := ccDef)
/-- The closing example: a shifted ReLU and a readout. -/
def ccScalar {α : Type} [TorchLean.Storage α] [Context α]
    (x : α) : α :=
  2 * max 0 (x - 1) + 1
```

As in {ref "twostage"}[Two-Stage Verification], the definition is generic in the scalar type, so
the real, host `Float` and FloatLib binary32 readings below all evaluate this one expression.

## Real-Valued Output Bound

Over the reals, every output is at least 1:

```lean (name := ccThm)
/-- The readout never drops below its bias. -/
theorem ccLowerBound (x : ℝ) : 1 ≤ ccScalar x := by
  -- The ReLU term is nonnegative; the rest is linear.
  have h : (0 : ℝ) ≤ max 0 (x - 1) := le_max_left _ _
  simp only [ccScalar]
  linarith
```

Because `x` is arbitrary, the result covers both branches and the threshold itself; the kink is
harmless here because the statement involves no derivative. The arithmetic of the statement is
exact real arithmetic, so relating it to an execution requires a separate numerical argument.

## Float Evaluation

One input on each side of the threshold exercises both branches with host floats:

```lean (name := ccEvalHigh)
#eval ccScalar (3.5 : Float)
```

```leanOutput ccEvalHigh (whitespace := lax)
6.000000
```

```lean (name := ccEvalLow)
#eval ccScalar (0.5 : Float)
```

```leanOutput ccEvalLow (whitespace := lax)
1.000000
```

At 3.5 the shifted input is 2.5, giving $`2\cdot 2.5+1=6`. At $`0.5` the shifted input is
$`-0.5`, so ReLU returns zero and the output is 1. These are two host `Float` inputs; they don't
extend the real-valued theorem to every floating-point input.

## Box Membership Checks

A box membership check asks whether one computed value lies in an output box. It checks point
membership and doesn't establish an enclosure over an input region:

```lean (name := ccBoxDef)
-- A window for one output, not a region of inputs.
open CROWN in
/-- An output window the value at `3.5` should satisfy. -/
def ccBox : Box Float [1] :=
  { lo := Tensor.from #[5.5], hi := Tensor.from #[6.5] }
```

```lean (name := ccBoxTrue)
#eval ccBox.checkContains
  (Tensor.from #[ccScalar (3.5 : Float)])
```

```leanOutput ccBoxTrue (whitespace := lax)
true
```

```lean (name := ccBoxFalse)
#eval ccBox.checkContains
  (Tensor.from #[ccScalar (0.5 : Float)])
```

```leanOutput ccBoxFalse (whitespace := lax)
false
```

The first value, 6, lies in $`[5.5,6.5]`, and the second, 1, doesn't. The second value still
satisfies the real lower bound proved above; the output window is a stricter property. Testing
both cases catches a checker that returns `true` unconditionally on them, and larger certificate
workflows also test malformed evidence ({ref "certificates"}[Verification Certificates]).

## Checker Soundness

A proposition follows from acceptance through the checker's soundness theorem:

```lean (name := ccSound)
open CROWN in
#check @Box.checkContains_sound
```

```leanOutput ccSound (whitespace := lax)
@Box.checkContains_sound : ∀ {α : Type} [inst : Storage α] [inst_1 : Context α]
  [inst_2 : DecidableRel fun x1 x2 => x1 ≤ x2] {s : Shape} (b : Box α s) (x : Tensor α s),
  b.checkContains x = true → b.Contains x
```

Here `α` is the scalar type and `s` the common tensor shape. `Storage` and `Context` supply the
tensor and scalar operations, and `DecidableRel` a decision procedure for `≤` on `α`. Given a box
`b`, a tensor `x` and a proof that the Boolean check returns `true`, the theorem concludes
`b.Contains x`: every coordinate lies between the matching lower and upper entries. No graph,
network or input region occurs in the statement, so applying it to a network output doesn't add a
universal quantifier over that network's inputs.

A printed `true` is a runtime observation. To apply the theorem inside Lean we must supply a
kernel-checked proof of the acceptance equality. Our pinned Lean version includes logical models of
core `Float` arithmetic, so a closed scalar comparison can be decided in the kernel:

```lean (name := ccFloatModel)
-- A closed scalar comparison; no tensor is traversed.
example : ((0.1 + 0.2 : Float) == 0.3) = false := by
  decide
```

The `ccBox` expression also traverses packed tensor storage, and `decide` doesn't close its
acceptance equality with the current instances. We have observed acceptance for that example but
haven't constructed the witness the theorem needs. Agreement between the logical scalar model and
its native implementation is a further runtime assumption.

## Evidence Scope

A float evaluation gives a result for one run, and a theorem covers every input that meets its
hypotheses. The other evidence above falls between the two:

:::table +header
*
  * evidence
  * covers
  * does not cover
*
  * theorem at `ℝ`
  * exact values for inputs satisfying the hypotheses
  * rounding, kernels, devices, data
*
  * `#eval` at `Float`
  * one input, on this host
  * every other input or other arithmetics
*
  * checker returning `true`
  * observed membership of the supplied value in the supplied box
  * an enclosure over an input region or a formal acceptance proof
*
  * soundness theorem
  * every accepting run of that checker
  * whether the checker was run on the object you care about
:::

A certificate proof needs both the soundness theorem and a proof that the particular certificate
was accepted. A runtime comparison also needs to identify the artifact and implementation that
produced the observed result. {ref "verification"}[Neural Network Verification] and
{ref "proof-systems-beyond-bounds"}[Proof Systems] develop these connections for larger examples.

## Printed Precision

A six-decimal rendering can hide differences between stored values:

```lean (name := ccSum)
#eval (0.1 + 0.2 : Float)
```

```leanOutput ccSum (whitespace := lax)
0.300000
```

```lean (name := ccSumEq)
-- Compare the stored values, not their decimal renderings.
#eval (0.1 + 0.2 : Float) == 0.3
```

```leanOutput ccSumEq (whitespace := lax)
false
```

```lean (name := ccSumGap)
-- Scale the difference so the default formatter shows it.
#eval ((0.1 + 0.2 : Float) - 0.3) * 1e17
```

```leanOutput ccSumGap (whitespace := lax)
5.551115
```

The printed sum matches the printed literal, but the equality test detects a gap, and the scaled
difference puts it at about $`5.55\times 10^{-17}`, one ULP at that magnitude
{Informal.citep goldberg1991}[]. Agreement to six decimal places establishes only that displayed
precision; equality tests and numerical differences expose more, as in
{ref "floats"}[Floating-Point Semantics].

## Binary64 and Binary32

The same distinction appears between formats. The function below evaluates `ccScalar` in binary64
and in FloatLib's executable binary32 and reports the difference in units of $`10^{-9}`:

```lean (name := ccSem)
-- The binary32 path rounds the input before evaluating.
/-- The readout at binary64, at binary32, and the gap. -/
def ccSemantics (x : Float) : Float × Float × Float :=
  let binary64 := ccScalar x
  let input : FloatLib.Floats.Binary32 :=
    ExecFloat.Binary.ofFloat32 x.toFloat32
  let f32 :=
    (ExecFloat.Binary.toFloat32 (ccScalar input)).toFloat
  (binary64, f32, (f32 - binary64) * 1000000000)

#eval ccSemantics 1.1
```

```leanOutput ccSem (whitespace := lax)
(1.200000, 1.200000, 47.683716)
```

The tuple holds the binary64 result, the binary32 result converted to binary64 for display, and
their signed difference multiplied by $`10^9`. The binary32 path rounds the input `x` first, so its
discrepancy includes input representation as well as the rounding of later operations and can't be
attributed to the final addition alone. Converting the binary32 result to binary64 displays its
value without restoring the digits the narrower format discarded. The positive last component
says that at 1.1 the binary32 result is slightly larger.

Both values print as `1.200000`, but their difference is about $`4.768\times 10^{-8}`, roughly
four tenths of a binary32 ULP near $`1.2`. The six-decimal display has rounded it away
{Informal.citep goldberg1991}[], so comparing the strings would miss it. FloatLib makes the
representation and each arithmetic operation explicit {Informal.citep boldo2015}[], so the example
identifies a particular numerical computation; its relation to a native implementation still has to
be established.

## Shape and Configuration Errors

Shape and configuration errors are caught at three stages: a typed expression fails during
elaboration, an external tensor fails during parsing, and a command rejects an unsupported flag
before it starts computing.

A shape error in a matrix product is a compile-time error. Multiplying a two-by-three tensor by
itself fails to elaborate:

```lean (name := ccMM) +error -keep
-- The contracted dimensions, 3 and 2, disagree.
def ccA : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def ccMismatch : Tensor Float [2, 2] :=
  Tensor.matmul ccA ccA
```

```leanOutput ccMM (whitespace := lax)
failed to synthesize instance of type class
  Shape.MatmulLayout [2, 3] [2, 3] [2, 2]

Hint: Type class instance resolution failures can be inspected
with the `set_option trace.Meta.synthInstance true` command.
```

The two shapes have no matrix-product layout, and the elaborator reports them before evaluation.

A payload that arrives as a string at run time can't be checked by the elaborator, so its shape is
checked by the parser. TorchLean's JSON tensor reader `TorchLean.Json.tensorOf`, here reading each
scalar as a JSON number (`TorchLean.Json.floatNumber`), returns the tensor or an error, which this
wrapper turns into a message:

```lean (name := ccParseDef)
/-- Read a JSON payload as a two by two tensor. -/
def ccParse (payload : String) : String :=
  match Lean.Json.parse payload >>=
      TorchLean.Json.tensorOf TorchLean.Json.floatNumber
        "payload" [2, 2] with
  | .ok t => toString t
  | .error _ => "refused: shape does not match [2, 2]"

#eval ccParse "[[1.0, 2.0], [3.0, 4.0]]"
```

```leanOutput ccParseDef (whitespace := lax)
"[[1.000000, 2.000000], [3.000000, 4.000000]]"
```

The wrapper first parses the string as JSON and then requires the nested numeric-array structure
of shape `[2, 2]`. A successful parse produces a tensor whose shape is known to Lean; the example
returns its formatted contents only to make it easy to inspect. On failure, the wrapper reports
malformed JSON and an incompatible tensor payload with the same message, so the message isn't a
precise diagnosis. A production loader can keep the reader's error, which names the index path of
the refused value.

A row of the wrong width is refused, not truncated or zero-padded:

```lean (name := ccParseBad)
#eval ccParse "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]"
```

```leanOutput ccParseBad (whitespace := lax)
"refused: shape does not match [2, 2]"
```

So is a JSON object where an array was expected:

```lean (name := ccParseObj)
-- Valid JSON, but not the nested-array tensor encoding.
#eval ccParse "{\"weight\": 1.0}"
```

```leanOutput ccParseObj (whitespace := lax)
"refused: shape does not match [2, 2]"
```

The rejected matrix has two rows of three entries and fails the inner extent check. The object
with a `weight` key is valid JSON but fails a different requirement: the reader expects the tensor
itself, not a state-dictionary wrapper, so a caller must select the intended field first. These
checks establish the shape and encoding of the imported value, not that its numbers are the
intended checkpoint or that the external model uses the same weight convention.

Command-line flags are parsed strictly, so an unknown flag stops the example instead of being
ignored:

```terminal +output
$ scripts/lake.sh exe torchlean quickstart_tensors --show-backend
error: quickstart_tensors: unexpected arguments: [--show-backend]
```

Rejecting unknown flags prevents a requested device or arithmetic mode from being silently
ignored. The command's help lists the supported options.

# Reporting a Verification Result

A claim such as "the trained model is robust on a box of inputs" can be assessed only if the
artifact identifies:

1. *The model.* Architecture, parameter artifact and graph payload.
2. *The input box.* Lower and upper tensors with checked shapes.
3. *The robustness property.* The output inequality or class-margin condition.
4. *The scalar semantics.* Exact real, finite FP32, executable binary32, or a native runtime.
5. *The method.* IBP, CROWN, α,β-CROWN artifact replay, branch-and-bound, or another checker.
6. *The theorem.* The proposition obtained when the checker accepts.
7. *The trusted boundary.* Unproved assumptions about artifact identity, parsing, the backend,
   compiler or hardware. A soundly checked certificate need not trust the search that proposed it.

For example, a certificate could establish that graph `G`, with parameter artifact `P`, has
positive class margin `Q` throughout $`[\mathrm{lo},\mathrm{hi}]` under exact real semantics. Its
evidence would be the checker's acceptance proof and the theorem deriving that margin from
acceptance. Deploying a float implementation adds a separate obligation: the margin must survive
the numerical error. Changing `P`, the input box or the implementation changes which parts of this
argument must be repeated.

An application should begin with the property it needs and follow that property's hypotheses
through the model, the arithmetic and the selected runtime. A classifier may need a positive
verified margin; an ODE candidate may need successful certificate replay over its stated domain.
A training loss alone establishes neither. The verification workflow and the backend checks are
then run for the runtime the application deploys.

For a model from the model collection, the same record has these fields:

```
input and output shapes
parameter shapes
loss
data source and preprocessing
arithmetic
device and selected providers
forward and backward implementation responsibility
available theorem or checker
remaining trusted assumptions
```

For an example that supports backend reporting, `--show-backend` gives the selected provider,
trust level, reduction order and evidence before the implementation runs; it isn't a log of
completed calls. The loss, the data provenance and the application's assumptions come from the
model and workflow artifacts. The shifted ReLU above has a theorem over every real input but no
training artifact, while a training workflow such as `chargpt` or `fno1d_burgers` adds parameter
state, data, optimization and backend choices; for such a workflow, the record shows which
component theorems apply and which connections still rely on tests or assumptions.

For a result built with TorchLean {Informal.citep torchlean2026}[], record the exact model and
artifact, the proposition established, and the evidence connecting that proposition to the
selected runtime. With those identifiers, a later change to parameters, preprocessing or backend
can be traced to the guarantees that must be checked again.

# Adding an Operation

A new operation needs its tensor shapes and scalar semantics, and then an entry in the operator
table: a constructor of `TorchLean.Op` with its ports and attributes, and its rule in `Op.rule?`,
which gives the forward value, the pullback and the prepared node a recorder builds. Both the CPU
tape and an eager session on CPU run that rule, and the verifier's recorder records the same
operator. A CUDA implementation is the operator's entry in `LibTorch.OpKernel.ofOp`, and
correctness theorems attach to the rule with `@[op_cert]`. An IR representation is needed if the
operation takes part in export, lowering or graph verification.

Each provider needs a declared layout, numerical policy and evidence level. Reusable semantic
facts belong in theorems, and rejection behavior needs executable checks: a bad shape, a nonfinite
parameter, an unsupported policy or a malformed artifact should fail for the documented reason, and
recorded negative cases make that behavior reviewable.

Running a shared model through each claimed path checks that its definition, derivative rule,
lowering case and dispatch agree on concrete inputs. Property-based and structure-aware fuzzing
explore a wider range of such interactions {Informal.citep tensorfuzz2019}[]
{Informal.citep nnsmith2023}[]. These executions complement the declarations checked by Lean, but a
small example suite doesn't give the coverage of a fuzzing campaign.

# Commands

These commands exercise the tensor, differentiation, graph, arithmetic and certificate interfaces
used on this page:

```terminal
# Compare tensor shapes and scalar representations.
scripts/lake.sh exe torchlean quickstart_tensors
# Differentiate a tensor function and a model loss.
scripts/lake.sh exe torchlean quickstart_autograd
# Train the small model from a stated seed and update
# budget.
scripts/lake.sh exe torchlean quickstart_mlp \
  --device cpu --steps 200 --seed 2026
# Evaluate and train a sequential model on the CPU.
scripts/lake.sh exe torchlean sequential --device cpu
# Compare evaluation and bounds attached to one operation
# graph.
scripts/lake.sh exe torchlean graph_semantics
# Compare native Float32 values and derivatives with the
# executable reference.
scripts/lake.sh exe torchlean float32_semantics
```

`quickstart_tensors` prints one small array under four element types, which shows the scalar
genericity of `Context` at the command line:

```terminal +output
== Quickstart: tensor basics ==
Rank-zero tensor: 0.500000
Float tensor:    [0.100000, 0.200000, 0.300000, 0.400000]
Rational tensor: [(1 : Rat)/10, (1 : Rat)/5, (3 : Rat)/10,
                  (2 : Rat)/5]
Integer tensor:  [1, 2, 3, 4]
Float32 cast:    [0.100000, 0.200000, 0.300000, 0.400000]
[two longer rank-3 lines elided]
```

The rational entry `(1 : Rat)/10` is exactly one tenth. The `Float` entry is the binary64 value
nearest to one tenth and the `Float32 cast` entry the nearest binary32 value; both print as
`0.100000` although they are different numbers.

`quickstart_autograd` differentiates a tensor function and then a model loss:

```terminal +output
== Differentiate a tensor function ==
mean(x^2) = 4.666667
d/dx       = [0.666667, 1.333333, 2.000000]

== Differentiate a model loss ==
loss     = 0.769887
gradient = [[1, 2]: [[-0.877432, 1.754865]],
            [1]: [-1.754865]]
```

For $`x=(1,2,3)` the mean of squares is $`\tfrac{14}{3}=4.\overline{6}` and its gradient is
$`\tfrac{2}{3}x`. The first gradient has one entry per input coordinate. The model gradient is
indexed by parameter shape, `[1, 2]` for the weight and `[1]` for the bias, because a gradient in
TorchLean is a shaped object, not a flat vector ({ref "autograd-walkthrough"}[Differentiation]).
The two loss values belong to different objectives and aren't comparable.

`sequential` evaluates and trains the MLP of {ref "sequential"}[Sequential Models].
`graph_semantics` evaluates one operation graph for values and interprets it for bounds, printing
the propagated interval. A final $`\tanh` activation has the general range bound $`[-1,1]`, and a
useful input-specific enclosure may be tighter; printing a soundness theorem's name doesn't supply
an acceptance proof. `float32_semantics` compares native `Float32` with FloatLib binary32 on
forward values, parameter gradients and input gradients. Its scope is the graph and inputs it
runs, and relating native operations to the reference needs the argument of
{ref "fp32-soundness"}[Float32 Soundness].

## Validation Commands

Before relying on a larger change, run the validation command that reaches the relevant boundary:

```terminal
# Compile and run the curated CPU suite without LibTorch.
scripts/lake.sh -Kcuda=false test

# Build with the CUDA-enabled LibTorch SDK, then execute on a device.
export TORCHLEAN_LIBTORCH_HOME=/path/to/libtorch
scripts/lake.sh -R -K cuda=true build nn_tests_suite
CUDA_VISIBLE_DEVICES=0 TORCHLEAN_REQUIRE_CUDA=1 \
  scripts/lake.sh -K cuda=true env ./.lake/build/bin/nn_tests_suite

# Check native kernels for memory, race, and synchronization defects.
scripts/checks/cuda.sh sanitize \
  --all-tools --cuda-home /usr/local/cuda --skip-build

# Replay the default checked-artifact suite.
scripts/lake.sh exe verify -- all

# Check conventions and rebuild the documentation site.
scripts/lake.sh lint
scripts/docs/build_site.sh
```

A successful CUDA-enabled build establishes that the selected native sources compile and link;
exercising GPU execution also needs a visible CUDA device. A theorem build checks Lean
declarations, while certificate replay exercises parsers, policy gates and stored artifacts.
Building the documentation checks that its elaborated examples and imports remain valid. Compute
Sanitizer checks the tested binaries with `memcheck`, `racecheck`, `initcheck` and `synccheck`,
and its results are specific to the executions it observes.

`verify -- all` runs the bundled checks whose registry entries opt in. Five entries opt in
(`ibp-cert`, `camera-box3d-cert`, `pinn-cert`, `spline-cert` and `abcrown-leaf`), and the other
eleven are excluded: every `torchlean-*` workflow, the two-stage Lyapunov pipeline, `crown-query`,
the `ir` checker, `pinn-cli`, `pinn-dataset-check`, `ode` and `vnncomp-mnistfc`. The
`includeInAll` fields of {src "TorchLeanExamples/Verification/CLI.lean"}[the command registry]
define this scope, so success doesn't mean that the excluded tools passed; they can be invoked
individually.

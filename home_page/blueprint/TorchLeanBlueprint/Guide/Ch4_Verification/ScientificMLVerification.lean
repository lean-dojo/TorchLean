import VersoManual
import TorchLean.Tensor.Conversion
import TorchLeanExamples.Verification.ODE.AST
import TorchLeanExamples.Verification.ODE.Verify
import TorchLeanExamples.Verification.PINN.Certificate
import TorchLeanExamples.Verification.PINN
import TorchLeanExamples.Verification.PINN.DatasetCheck
import TorchLeanExamples.Verification.PINN.PDEAST
import TorchLeanExamples.Verification.PINN.ResidualAffine
import TorchLeanExamples.Verification.Splines.PiecewisePolyCert
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The three scientific checkers live in three sibling namespaces under
-- `TorchLeanExamples.Verification`. The ODE and PINN languages share one interval syntax,
-- `AST.Arith`, and each names its instance `Expr`, so we open the ODE and PINN namespaces and let
-- the module names disambiguate: `AST.Expr` is the right-hand-side language, `PDEAST.Expr` is the
-- residual language. `Certificate` is the spline certificate.
open TorchLeanExamples.Verification TorchLean
open ODE
open PINN hiding Certificate
open Splines.PiecewisePolyCert Splines.PiecewisePolyCert.Certificate

-- A few signatures below print wider than this file's 100-column limit, so their `leanOutput`
-- blocks ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows
-- each message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: residual bounds, ODE enclosures and polynomial certificates for scientific ML. -/

#doc (Manual) "Scientific ML Verification" =>
%%%
tag := "scientific-ml-verification"
%%%

Scientific machine learning uses neural networks and other fitted surrogates alongside classical
numerical methods: physics-informed neural networks (PINNs) for PDEs, neural sub- and
supersolutions that enclose an ODE trajectory, and piecewise polynomials fitted to data. The
properties of interest quantify over a domain. For a PINN $`u_\theta` with PDE residual
$`R_\theta`, the target is

$$`\forall x\in\Omega,\qquad |R_\theta(x)|\le\varepsilon,`

and for an ODE enclosure it's that the solution stays between two functions on a time interval.
A training loss or a plot evaluates the model at finitely many points and says nothing about the
points in between.

TorchLean has three checkers for this setting. Each takes a finite certificate produced outside
Lean and recomputes a condition on it:

- the ODE checker tests interval subsolution, supersolution, ordering and initial-value
  conditions for two candidate corridor networks;
- the PINN checker recomputes value, derivative and residual bounds for the network stored in the
  certificate and compares them with the stored intervals;
- the spline checker verifies that rational polynomial pieces interpolate their declared knots
  exactly. It doesn't bound a polynomial between its knots.

The ODE comparison theorem is proved over the reals. For none of the three checkers is there a
theorem saying that a successful run supplies the hypotheses of a real-valued enclosure theorem,
and each section below states where its checker stops.

# Certificate Checkers

The verification CLI lists its registered tools:

```terminal
scripts/lake.sh exe verify -- list
```

Three entries cover the ODE, PINN and spline checks (shown without the default artifact paths
that the listing prints after each description):

```
pinn-cert [<path>]    -- PINN certificate recomputation check
spline-cert [<path>]  -- piecewise-polynomial certificate checker (optional Julia regen)
ode                   -- ODE enclosure verification (sub/super NN bounds)
```

Each section below runs its checker on the bundled certificate. The PINN and ODE checkers share
an interval evaluator, which we describe first.

# Interval Arithmetic

Both the ODE and PINN commands evaluate expressions on intervals. The right-hand-side language and
its interval evaluator are in the {src "TorchLeanExamples/Verification/ODE/AST.lean"}[ODE AST
module]:

```lean (name := odeAst)
#check AST.Expr
#check @AST.Arith.eval
#check @Verify.main
```

```leanOutput odeAst
TorchLeanExamples.Verification.ODE.AST.Expr : Type
```

```leanOutput odeAst (whitespace := lax)
@AST.Arith.eval : {α ι : Type} → [inst : Storage α] →
  [inst_1 : Context α] → [CROWN.BoundOps α] →
  [CROWN.NonlinearBoundOps α] →
  [FromFloat α] →
  (AST.Op → Bool) → (ι → Option (α × α)) →
  AST.Arith ι → optParam ℕ AST.maxDepth → Option (α × α)
```

```leanOutput odeAst
Verify.main : List String → IO Unit
```

`AST.Expr` is `AST.Arith AST.Var`, arithmetic whose leaves are the time `t` and the state `u`. The
PINN residuals below are the same `Arith` over other leaves, so one evaluator serves both. Its
arguments are the admitted operations (`AST.isRhsOp` admits them all, and an operation outside the
set evaluates to `none`) and a bound for each leaf. Expressions deeper than `AST.maxDepth`, the
depth the parsers accept, are refused.

`eval` is generic in the scalar `α`, so the same expression can be evaluated in host `Float` or in
FloatLib binary32. This is why `--arithmetic=native|ieee` changes the semantics without changing
the code. The instances fix the arithmetic: `BoundOps` rounds each sum, difference and product
outward, `NonlinearBoundOps` bounds division, `sin`, `cos`, `exp` and `log`, and `FromFloat`
converts constants. A decimal such as `0.1` has no exact binary64 value, so the parser stores its
binary64 roundings down and up as the constant, and `eval` converts them to `α` downward and
upward. Each constant's interval therefore contains the real number it stands for.

The result type is `Option (α × α)` because a rule can refuse: host `Float` has no `exp` or `log`
bound, and an infinite or NaN endpoint, or a lower endpoint above the upper one, stops the
evaluation. `AST.Env α` supplies intervals for time and state (its `get?` is the leaf bound). A
result `some (lo, hi)` is a pair of endpoints with no proof attached. An enclosure theorem would
have to relate those endpoints to every real input the environment represents.

## The Product Rule

The extreme values of a product of two intervals can come from any of the four corner
combinations, so pairing lower with lower and upper with upper endpoints isn't enough:

```lean (name := cornerMul)
-- The minimum product uses endpoints from opposite sides of
-- the two intervals.
#eval CROWN.Interval.mul
  (⟨-1.0, 2.0⟩ : FloatLib.Numerics.Interval Float)
  ⟨-3.0, 1.0⟩
```

```leanOutput cornerMul
{ lo := -6.000000, hi := 3.000000 }
```

The lower endpoint $`-6` is $`2\cdot(-3)`, from the upper end of the first interval and the lower
end of the second. {src "TorchLean/Verify/CROWN/FlatBox/Transfer.lean"}[`Interval.mul`], the
product rule of both the ODE and the PINN evaluators, computes all four products, rounds each one
outward and takes their minimum and maximum. In host `Float` the printed endpoints are the
binary64 neighbours just outside $`-6` and $`3`.

## The Dependency Problem

Interval evaluation of a compound expression can overestimate its range even without rounding.
Take the logistic right-hand side $`f(t,u)=u(1-u)`, written in the checker's AST:

```lean
-- Both occurrences of the state variable are
-- separate leaves.
def logistic : AST.Expr :=
  .mul (.leaf .u) (.sub (.const 1.0 1.0) (.leaf .u))

def unitBox : AST.Env Float :=
  { t := (0.0, 1.0), u := (0.0, 0.5) }
```

```lean (name := logisticEval)
#eval logistic.eval AST.isRhsOp unitBox.get?
```

```leanOutput logisticEval
some (-0.000000, 0.500000)
```

On $`u\in[0,\tfrac12]` the derivative $`1-2u` is nonnegative, so $`u(1-u)` increases from $`0` to
$`\tfrac14` and its range is $`[0,\tfrac14]`. The evaluator returns
$`[-2^{-1074},\tfrac12+2^{-52}]`, twice as wide. The printed `-0.000000` is the smallest negative
subnormal: host `Float` widens each result by one adjacent binary64 value, and the exact corner
product $`0` becomes $`-2^{-1074}`.

The factor of two comes from `.mul` treating its operands as independent intervals. It maximizes
over the rectangle $`[0,\tfrac12]\times[\tfrac12,1]`, while the pairs that actually occur lie on
the segment $`(u,1-u)` inside it, so it allows $`u=\tfrac12` on the left together with $`1-u=1` on
the right. This loss of information about shared variables is the dependency problem of interval
arithmetic. More floating-point precision can't remove it.

Rewriting the expression can reduce the loss. Completing the square gives

$$`u(1-u)=\tfrac14-\left(u-\tfrac12\right)^2.`

```lean
-- The shifted variable ranges over [-1/2, 0] on this box.
def logisticShifted : AST.Expr :=
  .sub (.const 0.25 0.25)
    (.mul (.sub (.leaf .u) (.const 0.5 0.5))
      (.sub (.leaf .u) (.const 0.5 0.5)))
```

```lean (name := shiftedEval)
#eval logisticShifted.eval AST.isRhsOp unitBox.get?
```

```leanOutput shiftedEval
some (-0.000000, 0.250000)
```

The result matches the true range up to rounding, from about $`-1.7\times10^{-16}` to
$`\tfrac14+2^{-54}`. The AST still multiplies two copies of the shifted variable, but both range
over $`[-\tfrac12,0]`, and on that one-sided interval the four corner products give the range of the
square. The evaluator has no general rule for repeated variables; the rewrite only happens to
suit this box.

The two expressions agree over the reals and differ as interval computations. A failed tube check
may therefore pass after an algebraically justified rewrite of the right-hand side, although such
a rewrite needs care in floating-point arithmetic, where algebraic identities need not preserve
results.

## Division And Transcendental Functions

The reciprocal of an interval that contains zero has no finite enclosure, so the evaluator
declines:

```lean (name := divEval)
#eval AST.Arith.eval AST.isRhsOp
  (AST.Env.get? { t := (0.0, 1.0), u := ((-1.0), 1.0) })
  (.div (.const 1.0 1.0) (.leaf .u))
```

```leanOutput divEval
none
```

Extended intervals could represent the unbounded range, but this checker requires finite
endpoints. The two endpoint quotients alone would miss the unbounded behavior, and returning
`none` lets the caller report the failed expression.

The transcendental functions go through `NonlinearBoundOps`, and there the two arithmetics differ.
Host `Float` has no proved bound for its `sin` library call, so it returns the global range
$`[-1,1]` even on a narrow interval:

```lean (name := sinNarrow)
#eval AST.Arith.eval AST.isRhsOp
  (AST.Env.get? { t := (0.0, 0.0), u := (0.0, 0.1) })
  (.sin (.leaf .u))
```

```leanOutput sinNarrow
some (-1.000000, 1.000000)
```

FloatLib binary32 bounds sine with rational kernels, which
{src "TorchLean/Verify/CROWN/BoundOps/Binary32.lean"}[`NonlinearBoundOps.rational_encloses`]
proves enclose it:

```lean (name := sinBinary)
#eval AST.Arith.eval AST.isRhsOp
  (AST.Env.get? (α := FloatLib.Floats.ExecFloat.Binary 8 23)
    { t := (0, 0), u := (0, 0.1) })
  (.sin (.leaf .u))
```

```leanOutput sinBinary
some (-2.0830732e-5, 0.09997918)
```

The true range is $`[0,\sin 0.1]\approx[0,0.0998]`, and the computed interval extends about
$`2.1\times10^{-5}` below zero and $`1.5\times10^{-4}` above $`\sin 0.1`. On a wide interval the
same bound degenerates to the global range:

```lean (name := sinWide)
#eval AST.Arith.eval AST.isRhsOp
  (AST.Env.get? (α := FloatLib.Floats.ExecFloat.Binary 8 23)
    { t := (0, 0), u := (0, 6.3) })
  (.sin (.leaf .u))
```

```leanOutput sinWide
some (-1, 1)
```

Subdividing the time interval helps the ODE checker for the same reason: the bound rules are
applied to smaller boxes.

## Parsing

Expression parsing is part of the checked boundary. In both ODE and PINN expressions,
exponentiation binds more tightly than unary minus, so `-u^2` means `-(u^2)` (write `(-u)^2` for
the other tree). Natural powers use the identities $`u^0=1` and $`u^1=u`. The parser consumes the
whole input and rejects unknown identifiers and trailing tokens, so a certificate can't be checked
against a silently truncated equation.

# ODE Enclosures

An ODE enclosure certificate describes a corridor around the solution of

$$`\dot x(t)=f(t,x(t)).`

It supplies lower and upper functions $`u_L(t)` and $`u_U(t)`, here two small neural networks. The
mathematical statement is a comparison theorem; the executable side checks interval versions of
its hypotheses on finitely many time boxes.

## The Comparison Theorem

In the {src "TorchLean/Verify/ODE.lean"}[ODE enclosure API] the theorem is stated on a nonnegative
time interval starting at zero. Its hypotheses are continuity of the solution and of both walls on
the closed interval, right derivatives before the final time, ordering of the walls throughout,
initial inclusion, and

$$`u_L'(t)\le f(t,u_L(t)),\qquad f(t,u_U(t))\le u_U'(t).`

The solution hypothesis is the clamped dynamics
$`u'(t)=f(t,\max(u_L(t),\min(u_U(t),u(t))))`. In words:

> A continuous solution of the clamped dynamics stays between continuous subsolution and
> supersolution walls under the stated right-derivative, initial-value, and ordering hypotheses.

Once the solution is known to stay between the walls, the clamp is the identity along it, so the
solution also solves the original ODE. Identifying it with an independently given solution of
the original ODE needs further evidence, such as uniqueness. A bound on the range of the
derivative over a box is a different statement from this theorem.

The two derivative inequalities control the walls at a possible crossing: at the upper wall the
vector field rises no faster than the wall, and at the lower wall it falls no faster. The proof is
a one-dimensional fencing argument. It perturbs each wall strictly by a small amount, shows the
solution can't cross the perturbed walls, and lets the perturbation go to zero. Continuity and the
right-derivative hypotheses are what make the argument work on the whole interval, and checking a
few slopes can't replace them.

The same module proves, in `decoded_eq_of_continuousOn`, that a directly decoded trajectory of any
configured binary format that is continuous on an interval is constant there. Sampled values can
reach the real statement only through a real-valued interpolant, whose hypotheses have to be
proved separately.

## The Executable Check

The {src "TorchLeanExamples/Verification/ODE/Verify.lean"}[ODE checker] parses the right-hand
side, imports the two corridor networks as graphs, bounds each network and its time derivative on
time boxes, and tests the four corridor conditions on the computed intervals. Without an equation
or certificate the command prints its two modes (the certificate placeholder is spelled out and
the trailing option list omitted here):

```terminal
scripts/lake.sh exe verify -- ode
```

```
Usage:
  scripts/lake.sh exe verify -- ode [--model=direct|torchlean]
    [--arithmetic=native|ieee] --cert=<certificate JSON>
  scripts/lake.sh exe verify -- ode [--model=direct|torchlean]
    [--arithmetic=native|ieee] --rhs="<expr>" --t0=<float>
    --t1=<float> --init=<float> --lower=<wL.json> --upper=<wU.json>
```

In certificate mode the right-hand side, the time segments, the initial interval, the two
corridor networks and the search settings all come from the JSON. In inline mode they come from
the command line, and only there do `--maxDepth`, `--minWidth`, `--slack` and `--verbose` apply.
Passing one of them together with `--cert` is an error:

```terminal
scripts/lake.sh exe verify -- ode \
  --cert=TorchLeanExamples/Verification/ODE/sample_ode_cert.json \
  --verbose=true
```

```terminal +output
error: unexpected arguments: [--verbose=true]
```

This keeps the search settings tied to the artifact. `slack` changes which inequalities pass and
`maxDepth` limits how far the checker subdivides a failed box, so a result is reproducible from
the JSON alone.

`--model` selects how the corridor networks are evaluated: directly from the imported graph, or
after lowering through TorchLean. `--arithmetic` selects the arithmetic of the direct evaluator.
When either switch is omitted, the certificate's setting is used, and an inline run defaults to
direct and native. The TorchLean-lowered route supports only `--arithmetic=native`, and pairing it
with `ieee` is an error.

Certificate times and initial endpoints must be finite and correctly ordered, and `minWidth` and
`slack` must be finite and nonnegative. Unknown backend names and JSON fields of the wrong type
are rejected, not replaced by defaults. During checking, a NaN or infinity in an interval
comparison counts as a failure.

Each segment is its own initial-value problem, and nothing requires a segment to start where the
previous one ends. A certificate is most useful when its segments cover the intended time
interval: each accepted segment discharges a local obligation, and the cover accounts for every
time. Refining a segment can tighten the interval estimates, but it adds nothing about a segment
that is missing. The initial interval stands for every permitted starting value, not one sampled
initial state, which is why the checker reports the initial condition before the segment results.

## The Bundled ODE Certificate

The bundled certificate is `TorchLeanExamples/Verification/ODE/sample_ode_cert.json`. Its
corridor can be checked by hand: on $`[0,1]` the right-hand side is the constant `0`, and both
corridor networks are a single linear layer with zero weight and zero bias, so both walls are the
zero function. (The weight file's metadata says `tanh`, but a one-layer network has no hidden
activation.)

```terminal
scripts/lake.sh exe verify -- ode \
  --cert=TorchLeanExamples/Verification/ODE/sample_ode_cert.json
```

All four conditions hold with zero slack in exact arithmetic, which makes this certificate useful
for isolating the effect of the arithmetic. It declares `"arithmetic": "ieee"`; overriding that
one field gives:

```terminal
scripts/lake.sh exe verify -- ode --arithmetic=native \
  --cert=TorchLeanExamples/Verification/ODE/sample_ode_cert.json
```

The native run rejects the initial condition. The check requires the upper endpoint of the lower
wall's value at $`t_0` to be at most `init.lo = 0`, and host `Float` widens the computed zero by
adjacent binary64 values, so that upper endpoint is a tiny positive number. Six-decimal printing
shows it as `0.000000`, and the diagnostic has to be read as an endpoint comparison, not as
equality of the printed text. The corridor is valid; the rejection is a false negative caused by
the arithmetic.

For each wall the initial comparison uses the conservative endpoint. Every possible value of the
lower wall is below the initial lower bound only if the wall's *upper* endpoint is, and dually the
*lower* endpoint of the upper wall must exceed the initial upper bound. This is stronger than
asking whether the wall intervals overlap the initial interval.

Every endpoint the evaluator computes is rounded outward. FloatLib binary32 rounds each operation
in the needed direction, while host `Float` widens each correctly rounded sum, product and
quotient by one adjacent value and bounds `sin` and `cos` by $`[-1,1]`. Excess width can cause
false negatives in either arithmetic.

## Subdivision And Slack

Time boxes are seeded from their endpoints, which avoids rounding through a center and radius.
Recursive subdivision uses an overflow-resistant midpoint and stops when no representable interior
midpoint remains; the rejection message distinguishes this case from the configured maximum depth
and minimum width. Subdivision doesn't change the inequalities, and a failure at the initial time
is a point check that subdivision can't repair.

`slack` does change the segment inequalities: `checkSubsolution`, `checkSupersolution` and
`checkOrder` each add it to one side of a comparison, with the sum rounded down. The comparison
theorem has no such tolerance, so a success with positive slack needs a further argument that
recovers the exact inequalities. Of the initial checks, the two containment checks use no slack
and the ordering check between the walls does.

## Guarantees

Lean has a real comparison theorem, and the checker computes the kinds of inequalities that
theorem consumes. No theorem says that a successful `runCertificate` call supplies its
hypotheses, and no theorem about `runCertificate` states that the computed intervals contain the
exact values. The missing links are continuity, agreement of each network's tangent graph with its
time derivative, interval soundness, the treatment of slack, and the interpretation of finite
values as real functions. Neural ODE and integrator claims would need their own enclosure
conditions and agreement evidence as well. The division of responsibility is:

```
external integrator/search -> proposed tube JSON
Lean parser/checker        -> interval side conditions for the tube
ODE theorem                -> statement about true trajectories, if theorem hypotheses match
runtime bridge             -> needed for a claim about a concrete finite-precision integrator
```

# PINN Certificates

A uniform guarantee for a PINN needs several pieces of evidence:

1. the imported parameters match the architecture
2. the PDE expression is the one being checked
3. the residual is bounded over the domain
4. boundary or dataset constraints are respected

The PINN modules cover these pieces. The
{src "TorchLeanExamples/Verification/PINN/Architecture.lean"}[PINN architecture API] defines
sequential network records and graph construction, and the
{src "TorchLeanExamples/Verification/PINN/PDEAST.lean"}[PDE expression API] defines the residual
language. A checkpoint's graph is built by the
{src "TorchLeanExamples/Verification/PINN/PyTorch/Model.lean"}[PyTorch model API] from the
checkpoint's loaded layers, so a raw tensor dictionary never reaches the bound computation
unchecked. CROWN bounds on the network output `u(x)` are in the
{src "TorchLeanExamples/Verification/PINN/ResidualAffine.lean"}[residual affine API], and the box
splitters of the interactive command are in {src "TorchLeanExamples/Verification/PINN/CLI.lean"}[the
PINN CLI].

## The Bundled PINN Certificate

```terminal
scripts/lake.sh exe verify -- pinn-cert
```

The certificate stores its network as a PyTorch-style state dict under `model`. The checker
builds the graph from that state dict, requires one input and one output, and requires every
sample point to lie in the declared domain; `parseCheckpoint_eq_ok` and `checkDomain_sound` prove
what these two input checks accept. The JSON also supplies three sample points, a box radius, a
stencil spacing, the PDE string `uxx`, value intervals, and two kinds of residual interval.
`Certificate.verify` recomputes values and input derivatives on the graph and its tangent graphs
(`Derivatives.ofGraph`) with the `Float` bound implementation, and compares the stored value and
residual intervals with the recomputation using the absolute tolerance `certTol = 1e-5`. The
derivative intervals are printed but aren't separate fields of the artifact. The command succeeds
or throws; it doesn't construct a proof of a uniform residual proposition.

The command prints one block per sample point, and the stored `residual_bounds_deriv` interval is
approximately $`[-25.6479,25.6479]` at all three. Two scales are involved. The residual half-width
of about $`25.6` belongs to the candidate enclosure, while the tolerance $`10^{-5}` says how
closely each stored endpoint must match the recomputation. A small tolerance can faithfully
reproduce a very wide interval. If a theorem required $`|R(x)|\le0.01`, a sound enclosure would
have to fit inside $`[-0.01,0.01]`; an interval that contains zero only fails to rule out a zero
residual. Nor does a small residual by itself imply that the network is close to the true PDE
solution. That needs a stability or a posteriori error estimate for the PDE.

The certificate's state dict is the reference network of
{src "TorchLeanExamples/Verification/PINN.lean"}[PINN.lean] at input dimension one: its weights and
biases are the demonstration parameters of `referenceLayers 1`, which the bundled exporter writes.
`pinn-cli` and `pinn-dataset-check` use the reference network when no weights are given:

```lean (name := pinnArch)
#check PINN.Architecture
#check @referenceGraph
#check @referenceLayers
#check @DatasetCheck.DatasetOptions
```

```leanOutput pinnArch
TorchLeanExamples.Verification.PINN.Architecture : Type
```

```leanOutput pinnArch (whitespace := lax)
@referenceGraph : {α : Type} → [inst : Storage α] →
  [Context α] → ℕ → Except String (IR.Graph × IR.Payload α)
```

```leanOutput pinnArch (whitespace := lax)
@referenceLayers : {α : Type} → [inst : Storage α] →
  [Context α] → ℕ → Array (SomeLinear α)
```

```leanOutput pinnArch
DatasetCheck.DatasetOptions : Type
```

`referenceLayers` is generic in the scalar type for the same reason as `AST.Arith.eval`: the same
weights are needed as `Float` and as FloatLib binary32 for checks with bit-level semantics. At
input dimension one the architecture is `1 -> 16 -> 16 -> 1`:

```lean (name := archDims)
-- Affine layer dimensions, then the number of graph nodes.
#eval (referenceArch 1).linearDims
#eval (referenceGraph (α := Float) 1).map
  (·.1.nodes.size)
```

```leanOutput archDims
#[(1, 16), (16, 16), (16, 1)]
```

```leanOutput archDims
Except.ok 12
```

The graph places the three affine maps in `12` nodes: after the input node, each linear layer is
three nodes (its weight and bias constants and `Op.linear`), with a tanh node between consecutive
layers, and the output is the last `Op.linear` (node `11`). One coordinate goes in and the final
map produces the scalar field value. The PDE residual needs derivatives with respect to that input
coordinate, not gradients with respect to the trainable weights: the parameters select the field,
and the PDE expression selects which of its input derivatives enter the residual.

## Residual Interval Width

Each tanh activation lies in $`[-1,1]`, and the final affine layer has positive weights summing to
$`2.8` and zero bias, which gives the certificate's value bounds $`[-2.8,2.8]`. On this `Float`
path the tanh rule returns the whole range $`[-1,1]` regardless of its input interval, and the
derivative rules also use global bounds, so shrinking the input box doesn't tighten these
enclosures.

The certificate carries *two* residual fields. `residual_bounds` comes from the three-point second
difference

$$`\frac{u(x-h)-2u(x)+u(x+h)}{h^2},`

with $`h=0.01`. Interval arithmetic treats the three values as independent, so a $`\pm2.8`
enclosure at each point gives a numerator of half-width $`4\times2.8=11.2`, and division by
$`h^2=10^{-4}` multiplies the width by ten thousand:

```lean (name := fdResidual)
-- Independent value boxes lose the cancellation in the
-- second-difference numerator.
#eval finiteDifferenceResidual?
  { lo := -2.8, hi := 2.8 }
  { lo := -2.8, hi := 2.8 }
  { lo := -2.8, hi := 2.8 } 0.01
```

```leanOutput fdResidual
some { lo := -112000.000000, hi := 112000.000000 }
```

The helper evaluates the quotient with `AST.Arith.eval`, so the numerator, $`h^2` and the quotient
are all rounded outward, and the result contains the second difference at every choice of the
three values. It returns `none` when the enclosure of $`h^2` doesn't avoid zero. Within `certTol`,
the result agrees with the JSON's `residual_bounds` (±112000.00000000017). This is a numerical
replay: the checker doesn't require the stored interval to contain the recomputed one. The
amplification is one line of real arithmetic:

```lean
example :
    (2.8 + 2.8 + 2.8 + 2.8) / ((1 : ℝ) / 100 * (1 / 100))
      = 112000 := by
  norm_num
```

For a smooth function the three values are strongly correlated: Taylor expansion cancels the
constant and first-order terms of $`u(x-h)-2u(x)+u(x+h)`, leaving $`h^2u''(x)` plus a remainder.
Independent intervals discard that correlation, so the numerator's width doesn't shrink with $`h`
and the division amplifies it. This is a different error from the Taylor remainder. A smaller
spacing reduces the remainder (given enough regularity) and can make the independent-interval
estimate much worse.

Propagating derivative bounds through the tangent graphs avoids the difference quotient. That's
the `residual_bounds_deriv` field and the printed `u''` lines: for the same value bounds of about
$`\pm2.8`, the stored second-derivative enclosure is about $`\pm25.6479`, against $`\pm112000` for
the difference quotient, a factor of about four thousand. Because the PDE string is `uxx`, the
printed residual is the derivative-based one. The finite-difference helper's signature shows why
the two differ:

```lean (name := fdSig)
#check @finiteDifferenceResidual?
```

```leanOutput fdSig (whitespace := lax)
finiteDifferenceResidual? : FloatLib.Numerics.Interval Float → FloatLib.Numerics.Interval Float →
  FloatLib.Numerics.Interval Float → Float → Option (FloatLib.Numerics.Interval Float)
```

It receives three *value* enclosures and a spacing, and nothing about how the values vary together
along the network. Checking both fields makes the loss from independent stencil intervals visible
next to the derivative calculation. Relating the difference quotient to the derivative would
also need a truncation-error bound.

## The Residual Expression Language

Residuals are written in the same `AST.Arith` syntax, over the primitives of the solution: its
value `u` and its first and second partial derivatives. `AST.Arith.eval` evaluates them on the
primitive enclosures from the graph propagation. `PDEAST.isResidualOp` admits none of the
operations in `AST.Op`, so a residual is built from sums, differences, products, negations and
constants, with no division or scalar functions.

```lean (name := pdeSig)
#check PDEAST.Expr
#check @PDEAST.PrimitiveBounds.get?
#check @ResidualAffine.crownOutputBoundsNodewise
```

```leanOutput pdeSig
TorchLeanExamples.Verification.PINN.PDEAST.Expr : Type
```

```leanOutput pdeSig
PDEAST.PrimitiveBounds.get? : PDEAST.PrimitiveBounds → PDEAST.Primitive → Option (Float × Float)
```

```leanOutput pdeSig (whitespace := lax)
@ResidualAffine.crownOutputBoundsNodewise : {G : IR.Graph} →
  {P : IR.Payload Float} → {xB : CROWN.FlatBox Float} →
    CROWN.Op.IntervalTable G P xB → Option (Float × Float)
```

`PrimitiveBounds` is a record of five optional intervals: the value, the two first partials and
the two second partials. The one-dimensional checker fills three of them and leaves the two
$`y`-entries empty. The record below holds the artifact's endpoints rounded to the printed
decimals:

```lean
def artifactPrims : PDEAST.PrimitiveBounds where
  u := some ((-2.8), 2.8)
  duX := some ((-0.0), 4.488)
  duY := none
  d2uX := some ((-25.6479), 25.6479)
  d2uY := none
```

The PDE string `uxx` selects the second-derivative interval:

```lean (name := pdeX)
#eval AST.Arith.eval PDEAST.isResidualOp artifactPrims.get?
  (.leaf (.d2u .x))
```

```leanOutput pdeX
some (-25.647900, 25.647900)
```

A two-dimensional PDE string would also ask for a $`y`-derivative, which isn't there:

```lean (name := pdeY)
#eval AST.Arith.eval PDEAST.isResidualOp artifactPrims.get?
  (.leaf (.d2u .y))
```

```leanOutput pdeY
none
```

The checker then reports `PINN PDE '...' evaluation failed: a primitive is missing, or a bound is
not a finite interval`. An absent derivative is not a zero derivative: supplying zero would assert
that the field has no curvature in that direction and change the equation being checked. The
optional fields let one- and two-dimensional callers share the language.

Addition is endpointwise and rounded outward, so a residual $`u_{xx}+u` adds the two enclosures:

```lean (name := pdeSum)
#eval AST.Arith.eval PDEAST.isResidualOp artifactPrims.get?
  (.add (.leaf (.d2u .x)) (.leaf .u))
```

```leanOutput pdeSum
some (-28.447900, 28.447900)
```

Products use `Interval.mul`, so the two factors of `u * u` are independent intervals:

```lean (name := pdeSquare)
#eval AST.Arith.eval PDEAST.isResidualOp artifactPrims.get?
  (.mul (.leaf .u) (.leaf .u))
```

```leanOutput pdeSquare
some (-7.840000, 7.840000)
```

On $`u\in[-2.8,2.8]` the square ranges over $`[0,7.84]`, but the product rule also pairs $`u=-2.8`
with $`u=2.8` and gets the lower endpoint $`-7.84`. This is the dependency problem again. The
parser reads `u^2` as the same product, so a squared term keeps the negative lower endpoint in
this evaluator.

## Uniform Residual And Boundary Bounds

For a Burgers-type equation the residual is

$$`R_\theta(t,x)
=
\partial_t u_\theta(t,x)
+u_\theta(t,x)\partial_x u_\theta(t,x)
-\nu\partial_{xx}u_\theta(t,x).`

The certificate target is a uniform bound over the domain,

$$`\forall (t,x)\in\Omega,\qquad |R_\theta(t,x)|\le\varepsilon,`

and boundary or data conditions have the same form:

$$`\forall z\in\partial\Omega,\qquad |u_\theta(z)-g(z)|\le\varepsilon_b.`

The {src "TorchLeanExamples/Verification/PINN/Certificate.lean"}[PINN certificate API], the
{src "TorchLeanExamples/Verification/PINN/DatasetCheck.lean"}[dataset checker API] and the
{src "TorchLeanExamples/Verification/PINN/CLI.lean"}[PINN command API] are the user-facing pieces.
A PINN claim names the PDE residual, the domain, the boundary data and the parameters as well as
the architecture, and the PINN tools record each of these inputs. `pinn-cli` explores one- and
two-dimensional residual boxes with IBP or CROWN-style methods. `pinn-dataset-check` performs
pointwise interval containment checks and can load a PyTorch parameter file. By default it only
reports: it prints `ok` and `bad` counts and exits successfully even when points miss. With
`--strict` a nonzero `bad` count fails the command (replace the bundled sample path with your
dataset):

```terminal
scripts/lake.sh exe verify -- pinn-dataset-check \
  --dataset=TorchLeanExamples/Verification/PINN/sample_dataset_1d.json --strict
```

A strict success is still a checker result, not a theorem: a soundness argument would have to
connect the bound path and the imported parameters to a quantified PDE statement.

The physics-informed neural network of {Informal.citet pinn2019}[] is the reference point for the
residual objective. The bundled `pinn-cert` replay is narrower: for the network in the
certificate, the stored value interval and the two residual intervals agree, within `certTol`,
with the `Float` quantities recomputed on the declared boxes. The dataset and interactive commands
have their own inputs and checks.

The residual alone doesn't determine the solution. For $`u''=0` every affine function has zero
residual, and only the boundary values select one. For a general PDE, the implication from
residual and boundary error to solution error depends on the equation and the domain. This is why
the boundary tolerance $`\varepsilon_b` is kept separate from the residual tolerance
$`\varepsilon`: they enter different hypotheses of a stability estimate, even when the same
network and parameters appear in both checks.

## Sampled Residuals In PyTorch

A PINN training loop computes the residual in PyTorch {Informal.citep pytorch2019}[] by
differentiating the network twice with respect to its input. With `create_graph=True` the first
gradient keeps the graph needed for the second differentiation {Informal.citep baydin2018}[]:

```
# create_graph=True keeps the first derivative differentiable.
xy = torch.rand(4096, 2, requires_grad=True)
u = model(xy)
g = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
uxx = torch.autograd.grad(g[:, 0].sum(), xy,
                          create_graph=True)[0][:, 0]
loss = ((uxx + u.squeeze()) ** 2).mean()
```

For a smooth model that processes each row independently, the sums give the per-point derivatives
(a model that couples rows would need a different Jacobian computation). `loss` is a mean over
4096 sampled points. Replacing `.mean()` with `.max()` gives the sample maximum, which is still a
statement about those 4096 points and not about the domain. Between them the residual is
unconstrained, and a network can drive the sampled residual to $`10^{-6}` while violating the
equation elsewhere.

The box claim quantifies over every input in the box. The Lean checker recomputes candidate bounds
for it, and a soundness argument would be needed before those `Float` bounds become a theorem about
the residual. A sampled residual of $`10^{-6}` and an interval bound of $`25.6` can describe the
same network: one measures selected inputs, while the other may lose information in propagation.
Direct derivative bounds, subdivision and affine relaxations reduce that loss in different ways,
and each needs its own soundness argument.

# Piecewise Polynomial Certificates

The spline checker is in
{src "TorchLeanExamples/Verification/Splines/PiecewisePolyCert.lean"}[PiecewisePolyCert]. It
parses `piecewise_poly_v0` JSON, evaluates polynomial pieces by Horner's rule, checks exact
rational interpolation at adjacent knots, and has an optional FloatLib binary32 replay.

A piecewise polynomial certificate names intervals $`I_i` and polynomial pieces

$$`p_i(x)=\sum_k a_{ik}(x-x_i)^k,\qquad x\in I_i.`

For a piece on $`I_i=[x_i,x_{i+1}]`, the checked equations are

$$`p_i(x_i)=y_i,
\qquad p_i(x_{i+1})=y_{i+1}.`

```terminal
scripts/lake.sh exe verify -- spline-cert
```

Acceptance means that the knots are strictly increasing, each piece names the matching adjacent
knots, every coefficient array has the declared length, and Horner evaluation at both endpoints
equals the declared knot values over exact rationals.

## Exact Rational Checking

The checker is built from a generic Horner evaluation and a checker over exact rationals:

```lean (name := splineSigs)
#check @evalPolyHorner
#check @checkRat
```

```leanOutput splineSigs (whitespace := lax)
@evalPolyHorner : {α : Type} → [Zero α] → [Add α] → [Mul α] →
  Array α → α → α
```

```leanOutput splineSigs
checkRat : Certificate → IO Unit
```

`evalPolyHorner` needs only `Zero`, `Add` and `Mul`, so the same evaluation runs over `Rat` for
the exact check and over FloatLib binary32 for the `--arithmetic ieee` pass. `checkRat` returns
`IO Unit` and throws on the first mismatch: a success prints nothing, and a failed endpoint
comparison names the piece and the two unequal values. Both checkers validate the knot partition
and piece metadata before evaluation (at least two knots, exactly one piece per adjacent pair),
and a certificate constructed in Lean goes through the same checks.

Horner's rule reads the coefficient array from the highest degree down: for $`[a_0,a_1,a_2]` it
forms $`(a_2t+a_1)t+a_0`, so the array is in ascending powers even though evaluation folds from
the right. Each piece uses its local coordinate, which is zero at the left endpoint and `hi - lo`
at the right one. Evaluating at the absolute right knot would describe a different polynomial
whenever `lo` is nonzero, so the checker translates before comparing.

## Interior Values

The checked equations say nothing about a piece between its knots. An interior range bound would
be a statement such as

$$`\forall x\in I_i,\qquad p_i(x)\in[\ell_i,u_i],`

together with data or a proof sufficient to check it, and `piecewise_poly_v0` contains no such
condition. A passing certificate shows the difference. On $`[0,1]` the coefficients $`[0,1,-1]`
mean $`p(t)=t-t^2` in the local coordinate $`t=x-\mathrm{lo}`:

```lean
-- Ascending coefficients: the bump t - t² in the local
-- coordinate.
def bumpCoeffs : Array ℚ := #[0, 1, -1]
```

```lean (name := bumpEnds)
#eval evalPolyHorner bumpCoeffs (0 : ℚ)
#eval evalPolyHorner bumpCoeffs (1 : ℚ)
```

```leanOutput bumpEnds
0
```

```leanOutput bumpEnds
0
```

Both knot values are zero, so a certificate with knots $`x=0,1` and values $`y=0,0` is accepted,
and the checker prints nothing:

```lean (name := bumpCheck)
def bumpCert : Certificate where
  degree := 2
  knotCount := 2
  xs := TorchLean.Tensor.from #[(0 : ℚ), 1]
  ys := TorchLean.Tensor.from #[(0 : ℚ), 0]
  pieces := #[{ lo := 0, hi := 1, coeffs := bumpCoeffs }]

#eval checkRat bumpCert
```

At the midpoint the polynomial is nonzero:

```lean (name := bumpMid)
#eval evalPolyHorner bumpCoeffs (1 / 2 : ℚ)
```

```leanOutput bumpMid
1 / 4
```

Completing the square, $`t-t^2=\tfrac14-(t-\tfrac12)^2`, so on $`0\le t\le1` the range is
$`[0,\tfrac14]`. That's additional mathematics beyond the two endpoint checks. Any positive
multiple of the bump has the same knot values and a different midpoint height, so interpolation
data alone can't bound the deviation from the zero line between the knots. A surrogate that is
used between its knots needs the polynomial and a range argument.

Matching values at a knot gives continuity when adjacent pieces share the knot value, but not
matching derivatives. The bump has derivative `1` at its left endpoint and `-1` at its right
endpoint, so joining it to a zero piece produces a derivative jump. A certificate for a smooth
surrogate would also have to check derivative equalities at each join, which matters when the
surrogate is later differentiated to form an ODE or PDE residual.

Changing the right knot value while keeping the polynomial gives an endpoint mismatch:

```lean
def tamperedYs : Array ℚ := #[0, 1]

def tamperedCert : Certificate :=
  { bumpCert with
    ys := TorchLean.Tensor.from tamperedYs }
```

```lean (name := tamperedCheck) +error
#eval checkRat tamperedCert
```

```leanOutput tamperedCheck
endpoint mismatch at i=0: p(hi)=0 ≠ yNext=1
```

There's no tolerance in this comparison. The certificate is parsed into `Rat`, evaluated in `Rat`
and compared with `==` on `Rat`, so a passing check is an exact algebraic identity. An external
spline fitter can produce the coefficients and knots, and the rational check then validates
interpolation independently of the fitter's numerical procedure. It says nothing about
approximation error, derivative continuity at the knots, or interior ranges.

## Binary32 Replay

Two flags exercise neighbouring checks:

```terminal
scripts/lake.sh exe verify -- spline-cert --arithmetic ieee
scripts/lake.sh exe verify -- spline-cert --regen
```

`--arithmetic ieee` additionally requires every rational in the document to be exactly
representable as a finite binary32 number, and replays the endpoint equalities with FloatLib's
binary32 arithmetic in the Horner order of `evalPolyHorner`. `--regen` runs the Julia producer to
write a fresh JSON document before Lean checks it. Neither flag proves an interior range bound.

Representability and rounded evaluation are different questions. $`1/2` is exactly representable
in binary32 and $`1/3` isn't, but exactly representable coefficients don't make the products and
sums of Horner's rule exact: intermediate results can need more significand bits or leave the
finite range. So the binary32 pass checks both the conversion of the document and the endpoint
computations, and a certificate can pass the rational check and fail this one. The rational pass
on its own identifies the polynomial the artifact describes, independently of any execution
format.

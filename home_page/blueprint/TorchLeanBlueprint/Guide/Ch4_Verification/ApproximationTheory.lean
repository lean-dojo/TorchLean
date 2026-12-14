import VersoManual
import TorchLean.NN.UniversalApproximation.StoneWeierstrass
import TorchLean.NN.UniversalApproximation
import TorchLean.Verify.UniversalApproximation.Rounded
import TorchLean.Verify.UniversalApproximation.Binary
import TorchLean.Verify.UniversalApproximation.BinaryMLP.Error
import TorchLean.NN.UniversalApproximation.Rate
-- The worked mesh uses FloatLib scalar construction and bit observations directly.
import FloatLib
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- Opening the approximation namespaces keeps displayed declarations within Verso's narrow code
-- column. The printed signatures still name everything in full.
open TorchLean.UniversalApproximation
open TorchLean.IEEE754 (toRounded)

-- Several of these signatures print wider than this file's 100-column limit, so their `leanOutput`
-- blocks ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows
-- each message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: approximation theorems for ReLU networks. -/

#doc (Manual) "Approximation Theory" =>
%%%
tag := "approximation-theory"
%%%

We've formalized several approximation results for ReLU networks, including a constructive
one-dimensional theorem with an explicit width, versions of it in rounded and in IEEE arithmetic,
and the Stone-Weierstrass argument for compact domains in several dimensions. Three kinds of
statement appear, and their quantifiers distinguish them:

$$`\begin{aligned}
\text{representation:}\quad&
  \forall f\,\forall\varepsilon>0\,\exists\theta\,
  \sup_{x\in K}|N_\theta(x)-f(x)|<\varepsilon,\\
\text{verification:}\quad&
  \forall x\in B,\quad N_\theta(x)\in\mathcal A_\theta(B),\\
\text{execution:}\quad&
  \forall x\in B,\quad
  |N_{\theta,\mathrm{run}}(x)-N_{\theta,\mathbb R}(x)|\leq\delta(x).
\end{aligned}`

Only the first line is universal approximation. Here $`N_\theta` is a network with parameters
$`\theta` and $`K` is a compact domain. The second line is a verification statement about one fixed
network: its outputs over an input region $`B` lie in a computed enclosure
$`\mathcal A_\theta(B)`, as in {ref "verification"}[neural network verification]. The third
compares a floating-point evaluation of fixed parameters with the same network over $`\mathbb R`.
A representation theorem does not certify a trained checkpoint, choose parameters for an
optimizer, or bound floating-point error. The statements can be composed, as the floating-point
theorems below do for the first and third, but they are not interchangeable.

The position of $`\exists\theta` matters. The target and tolerance are fixed first, and one
parameter vector must then work for every input in the domain. With the existential inside the
input quantifier, the statement would allow a different network at every point and would say
little about representation. For a trained model the parameters are already fixed, so the relevant
questions concern those parameters: whether they meet an approximation bound, whether their outputs
over a region stay in an acceptable range (the second line), and how far their floating-point
evaluation is from the real network (the third).

# ReLU Approximation On An Interval

On an interval we work with hinge functions

$$`H(x)=b_0+\sum_{i=0}^{N-1} c_i\,\operatorname{ReLU}(x-t_i).`

The term $`c_i\operatorname{ReLU}(x-t_i)` is zero to the left of the knot $`t_i` and has slope
$`c_i` to its right, so $`H` is piecewise linear with slope $`\sum_{t_i\leq x}c_i`. With knots on
a uniform mesh of $`[a,b]`, bias $`b_0=f(a)`, $`c_0` the slope of the first chord and $`c_i` the
difference of consecutive chord slopes, $`H` is the piecewise-linear interpolant of $`f` at the
mesh points. It is also a one-hidden-layer network: the first linear layer computes $`x-t_i`, ReLU
applies the hinges, and the second linear layer forms their weighted sum.

The absolute value is the smallest example. It is the sum of two hinges at the knot $`0`, one
reading $`x` and one reading $`-x`, both with coefficient one:

```lean
-- Split at zero, where the active hinge changes. Either
-- branch leaves one copy of the magnitude.
example (x : ℝ) : |x| = max x 0 + max (-x) 0 := by
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h, max_eq_left h,
      max_eq_right (neg_nonpos.mpr h), add_zero]
  · rw [abs_of_nonpos h, max_eq_right h,
      max_eq_left (neg_nonneg.mpr h), zero_add]
```

Here `max y 0` is ReLU, so the right-hand side is a width-two ReLU network with first-layer weights
$`+1` and $`-1`, zero biases and second-layer weights $`1`. This example uses a hinge facing each
direction, while the interpolation formula uses only hinges facing right. In both, the proof splits
at the knot: on one side the hinge vanishes, and on the other it contributes its slope.

For a Lipschitz target the interpolant is uniformly close to $`f`. Suppose $`f` is $`L`-Lipschitz
on $`[a,b]` and the mesh has $`N` cells of width $`\delta=(b-a)/N`. On each cell, both $`f` and
$`H` stay within $`L\delta` of the value of $`f` at the left mesh point, so
$`|f(x)-H(x)|\leq 2L\delta`. A mesh with $`2L(b-a)/N<\varepsilon` therefore gives error below
$`\varepsilon` on all of $`[a,b]`, and `relu_Icc_hinge_of_mesh` takes exactly this mesh condition
as its hypothesis. The theorem {src "TorchLean/NN/UniversalApproximation.lean"}[`relu_Icc`] states
the result for TorchLean's two-layer MLP:

```lean (name := uatIcc)
-- Expose the interval and Lipschitz premises before the
-- existential choice of network layers.
#check @relu_Icc
```

```leanOutput uatIcc (whitespace := lax)
@relu_Icc : ∀ {f : ℝ → ℝ} {a b L : ℝ},
  a < b →
    0 < L →
      (∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |f x - f y| ≤ L * |x - y|) →
        ∀ ε > 0, ∃ hidDim l1 l2, ∀ x ∈ Set.Icc a b,
          |f x - mlpEval l1 l2 (TorchLean.Tensor.singleton x)| < ε
```

The premises are those of the estimate above: $`a<b` gives an interval of positive length, the
Lipschitz hypothesis with $`L>0` gives a quantitative modulus of continuity, and $`\varepsilon>0`
allows a finite mesh. In the printed signature, `∀ x ∈ Set.Icc a b` abbreviates an input `x`
together with a proof that $`a\leq x\leq b`, and the braces around `{f : ℝ → ℝ}` mark an implicit
argument that Lean infers from the premises. The conclusion produces a hidden dimension and two
TorchLean `Linear` layers, the input-to-hidden layer `l1` and the hidden-to-output layer `l2`
evaluated by `mlpEval`. Their types depend on `hidDim`, so the two layers agree on the hidden width
by construction. Requiring $`L>0` loses nothing for a constant target, since any positive number is
a Lipschitz constant for it.

# Approximation Rate And Network Width

The proof chooses the width

$$`N(L,a,b,\varepsilon)
  = \left\lceil\frac{2L(b-a)}{\varepsilon}\right\rceil+1,`

which is {src "TorchLean/NN/UniversalApproximation.lean"}[`width`] in Lean and the witness for
`hidDim` in `relu_Icc`. The arithmetic lemma `div_width_lt` shows that it satisfies the mesh
condition

$$`\frac{2L(b-a)}{N}<\varepsilon,`

and `relu_Icc_rate` states the approximation theorem with this hidden dimension in place of the
existential. The bound is conservative. It gives a construction of a stated size, not the minimal
width, and it says nothing about whether gradient descent finds these hinge parameters.

The width takes four real arguments and returns a natural number:

```lean (name := widthSig)
-- The width is a natural count computed from four
-- real-valued specification parameters.
#check @width
```

```leanOutput widthSig
width : ℝ → ℝ → ℝ → ℝ → ℕ
```

The mesh condition, where `↑` casts the positive natural width to a real denominator:

```lean (name := widthLt)
-- Inspect the strict mesh estimate obtained by adding one
-- after the ceiling.
#check @div_width_lt
```

```leanOutput widthLt (whitespace := lax)
@div_width_lt : ∀ {L a b ε : ℝ},
  0 < ε → 2 * L * (b - a) / ↑(width L a b ε) < ε
```

The rate theorem has the hypotheses of `relu_Icc`, and only the two layers remain existential:

```lean (name := uatRate)
-- The hidden dimension is fixed here, and only the two
-- layer parameter records remain existential.
#check @relu_Icc_rate
```

```leanOutput uatRate (whitespace := lax)
@relu_Icc_rate : ∀ {f : ℝ → ℝ} {a b L : ℝ},
  a < b →
    0 < L →
      (∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |f x - f y| ≤ L * |x - y|) →
        ∀ ε > 0, ∃ l1 l2, ∀ x ∈ Set.Icc a b,
          |f x - mlpEval l1 l2 (TorchLean.Tensor.singleton x)| < ε
```

`width` is a function of real numbers, so the compiler cannot evaluate it:

```lean (name := widthEval) +error
-- This deliberately asks the compiler to execute a width
-- defined using mathematical reals.
#eval width 1 0 1 (1 / 10)
```

```leanOutput widthEval (whitespace := lax)
failed to compile definition, consider marking it as 'noncomputable' because it depends on
'width', which is 'noncomputable'
```

Because `width` applies `Nat.ceil` to real numbers, it is a definition for proofs, not a compiled
numerical routine. An executable parameter-selection program would compute the same formula on
rational inputs and would need its own refinement theorem relating it to `width`. Values at
specific inputs can still be proved. For a $`1`-Lipschitz target on $`[0,1]` and
$`\varepsilon=1/10`, the width is $`21` hidden units:

```lean
-- Prove the real ceiling calculation for this tolerance
-- without compiling it as a numerical
-- routine.
example :
    width 1 0 1 (1 / 10) = 21 := by
  norm_num [width]
```

Here $`\lceil 2\cdot 1\cdot 1/(1/10)\rceil+1=21`, and `norm_num` evaluates the ceiling. The width
grows linearly in $`1/\varepsilon`: halving $`\varepsilon` roughly doubles it. The final $`+1`
makes the mesh estimate strict even when the ratio $`2L(b-a)/\varepsilon` is an integer.

# Worked Examples In Binary32

We now build concrete parameters for $`f(x)=x^2` on $`[0,1]` with four hinges. The code below
computes the knots and chord slopes in `Float`, converts the knots and slope increments to FloatLib
binary32 values, and prints them. The next example evaluates the hinge sum in binary32 arithmetic.

```lean (name := meshParams)
-- Each coefficient records a slope increment, so active
-- hinges reconstruct the chord slope.
def meshN : Nat := 4
def meshStep : Float := 1.0 / 4.0
def target (x : Float) : Float := x * x

def knot (i : Fin meshN) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (Nat.toFloat i.val * meshStep)

-- Slope of the chord of `target` over subinterval `i`.
def chordSlope (i : Nat) : Float :=
  (target (Nat.toFloat (i + 1) * meshStep)
    - target (Nat.toFloat i * meshStep)) / meshStep

def coeff (i : Fin meshN) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (if i.val = 0 then chordSlope 0
     else chordSlope i.val - chordSlope (i.val - 1))

#eval do
  let ts := (List.finRange meshN).map
    (knot · |> ExecFloat.Binary.toFloat32 |>.toFloat)
  let cs := (List.finRange meshN).map
    (coeff · |> ExecFloat.Binary.toFloat32 |>.toFloat)
  let ss := (List.range meshN).map chordSlope
  IO.println s!"knots  {ts}"
  IO.println s!"slopes {ss}"
  IO.println s!"coeffs {cs}"
```

```leanOutput meshParams (whitespace := lax)
knots  [0.000000, 0.250000, 0.500000, 0.750000]
slopes [0.250000, 0.750000, 1.250000, 1.750000]
coeffs [0.250000, 0.500000, 0.500000, 0.500000]
```

Between knots, $`H` has slope $`\sum_{t_i\leq x}c_i`. For this running sum to equal the chord
slopes $`s_0,\dots,s_{N-1}`, the coefficients must be the increments $`c_0=s_0` and
$`c_i=s_i-s_{i-1}`, which is what `coeff` computes: the slopes $`0.25,0.75,1.25,1.75` give the
coefficients $`0.25,0.5,0.5,0.5`. After the second knot, for instance, the first two hinges are
active and their coefficients add up to the slope of the second chord.

At $`x=3/8` only the hinges at $`0` and $`1/4` are active. They contribute $`(1/4)(3/8)=3/32` and
$`(1/2)(1/8)=1/16`, so $`H(3/8)=5/32`. The target is $`9/64`, a difference of $`1/64`, the
`0.015625` reported by `meshRun` below. The same layout appears in the PyTorch transcription
further down: each hidden coordinate holds a distance from a knot, and the output weight on it holds
a slope increment. Placing the chord slopes themselves in the output layer would give a different
function with the same layer dimensions.

We evaluate the network on a grid twice as fine as its mesh, so that both the knots and the
midpoints between them appear:

```lean (name := meshRun)
-- Sample both knots and midpoints to distinguish
-- interpolation agreement from between-knot error.
#eval do
  for k in [0, 1, 2, 3, 4, 5, 6, 7, 8] do
    let x := Nat.toFloat k * 0.125
    let xe :=
      (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32) x
    let hv :=
      (ExecFloat.Binary.toFloat32
        (hingeFun knot coeff 0 xe)).toFloat
    IO.println s!"x={x}  f={target x}  H={hv}"
```

```leanOutput meshRun (whitespace := lax)
x=0.000000  f=0.000000  H=0.000000
x=0.125000  f=0.015625  H=0.031250
x=0.250000  f=0.062500  H=0.062500
x=0.375000  f=0.140625  H=0.156250
x=0.500000  f=0.250000  H=0.250000
x=0.625000  f=0.390625  H=0.406250
x=0.750000  f=0.562500  H=0.562500
x=0.875000  f=0.765625  H=0.781250
x=1.000000  f=1.000000  H=1.000000
```

At every knot the hinge sum equals $`x^2`, since its slopes match the chords. Between knots the
chord interpolant lies above the curve because the target is convex. The overshoot is $`0.015625`
at every midpoint, which is the midpoint error $`\tfrac18 f''h^2=\tfrac18\cdot 2\cdot(1/4)^2` of
linear interpolation of a quadratic.

The rate theorem guarantees much less at this width. Since $`x^2` is $`2`-Lipschitz on $`[0,1]`,
the formula gives four or fewer hidden units only when $`\varepsilon\geq 4/3`:

```lean
-- Compare the prescribed widths for the same Lipschitz
-- bound at three tolerances.
example :
    width 2 0 1 (4 / 3) = 4 := by
  norm_num [width]

example :
    width 2 0 1 (1 / 10) = 41 := by
  norm_num [width]

example :
    width 2 0 1 (1 / 20) = 81 := by
  norm_num [width]
```

At width four, the theorem guarantees a real network with error below $`4/3`, while the binary32
mesh above has a sampled error of $`0.015625`. The two numbers describe different claims. The rate
theorem uses only the Lipschitz constant, and a sharper interpolation bound for this target would
use its second derivative, which the Lipschitz hypotheses do not mention. The sampled error is a
statement about nine binary32 evaluations. Applying a theorem to these particular parameters means
identifying its real construction with this mesh and then bounding the conversion and execution
error, which the width calculation does not do.

## A Sine Wave

Convexity explains why the error for $`x^2` has one sign and why its chord slopes increase, but the
construction itself uses only the slopes and their differences. With eight hinges on $`[0,1]` for
$`f(x)=\sin(2\pi x)`:

```lean (name := meshWave)
-- Allow signed slope increments so the interpolant can
-- follow both halves of the wave.
def waveN : Nat := 8
def waveStep : Float := 1.0 / 8.0

def wave (x : Float) : Float :=
  Float.sin (2.0 * 3.141592653589793 * x)

def waveKnot (i : Fin waveN) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (Nat.toFloat i.val * waveStep)

def waveChord (i : Nat) : Float :=
  (wave (Nat.toFloat (i + 1) * waveStep)
    - wave (Nat.toFloat i * waveStep)) / waveStep

def waveCoeff (i : Fin waveN) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (if i.val = 0 then waveChord 0
     else waveChord i.val - waveChord (i.val - 1))

def waveHinge (x : Float) : Float :=
  (ExecFloat.Binary.toFloat32
    (hingeFun waveKnot waveCoeff 0
      ((ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
        x))).toFloat

#eval do
  let cs :=
    (List.finRange waveN).map
      (waveCoeff · |> ExecFloat.Binary.toFloat32 |>.toFloat)
  IO.println s!"coeffs {cs}"
  -- Signed error at four midpoints, two per half.
  for k in [1, 3, 9, 11] do
    let x := Nat.toFloat k * 0.0625
    IO.println
      s!"x={x} f={wave x} H-f={waveHinge x - wave x}"
  let mut worst := 0.0
  for k in [0:17] do
    let x := Nat.toFloat k * 0.0625
    worst := max worst (waveHinge x - wave x).abs
  IO.println s!"worst on this grid = {worst}"
```
```leanOutput meshWave (whitespace := lax)
coeffs [5.656854, -3.313709, -4.686292,
  -3.313709, -0.000000, 3.313709, 4.686292,
  3.313709]
x=0.062500 f=0.382683 H-f=-0.029130
x=0.187500 f=0.923880 H-f=-0.070326
x=0.562500 f=-0.382683 H-f=0.029130
x=0.687500 f=-0.923880 H-f=0.070326
worst on this grid = 0.070326
```

The coefficients change sign because the chord slopes decrease as well as increase, so a hinge can
cancel slope added by earlier hinges. The midpoint errors have both signs: the interpolant lies
below $`f` where $`f` is concave and above it where $`f` is convex, so there is no one-sided
statement like the one for $`x^2`. The Lipschitz bound controls the absolute error in both cases.

Since $`\sin(2\pi x)` is $`2\pi`-Lipschitz, $`L=7` is a rational Lipschitz constant, and we can ask
which tolerance the formula assigns to eight hidden units:

```lean
-- Use the rational Lipschitz upper bound seven in the same
-- width formula.
example : width 7 0 1 2 = 8 := by
  norm_num [width]
```

Width eight corresponds to $`\varepsilon=2`. For this target that tolerance says little, since its
range is $`[-1,1]` and the zero function already has error at most one, while the measured error
on the grid is about $`0.07`. The bound covers every $`7`-Lipschitz target with the same width and
does not use the curvature of the sine.

In the other direction, `worst` is a maximum over seventeen inputs, whereas the theorem quantifies
over the whole interval. A grid measurement becomes a bound on the interval only together with an
estimate of how the error varies between neighbouring grid points; in the Lipschitz construction
that estimate comes from the hypotheses and the mesh argument. The signed column `H-f` is printed
because it shows the change of curvature between the two halves of the wave, which an absolute
value would hide.

## The Same Network In PyTorch

The knots and slope increments fit into two `torch.nn` linear layers. The first has unit weights and
biases $`-t_i`, and the second weights the resulting hinges:

```
# Place each knot in the first-layer bias and each slope
# increment in the output weight.
import torch, torch.nn as nn

knots = torch.tensor([0.0, 0.25, 0.50, 0.75])
coeff = torch.tensor([[0.25, 0.5, 0.5, 0.5]])

net = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
with torch.no_grad():
    net[0].weight.copy_(torch.ones(4, 1))
    net[0].bias.copy_(-knots)
    net[2].weight.copy_(coeff)
    net[2].bias.zero_()

xs = torch.arange(0, 9, dtype=torch.float32).mul(0.125).unsqueeze(1)
with torch.no_grad():
    ys = net(xs).squeeze(1)
```

On CPU, this transcription produces the nine values of `H` printed by `meshRun`
{Informal.citep pytorch2019}[]. Every input, parameter, product and partial sum on this grid is
exactly representable in binary32, so the agreement is exact, but it covers these nine inputs on
one backend, not every input or backend.

The Lean table evaluates `hingeFun` on binary32 values, the evaluation that the executable
approximation theorem below is about. Applying that theorem to these parameters still requires
proofs of its approximation, quantization and finiteness premises. Agreement between a Lean model
and its transcription into another framework is a separate claim, checked as described in
{ref "pytorch-roundtrip"}[the PyTorch round-trip page].

## Rounding At The Knots

In the quadratic example, the hinge sum agrees with the target at the knots to the last bit. The
knots and chord slopes are multiples of $`1/4`, and on this grid the products and partial sums are
also exactly representable in binary32. Decimal output can hide a difference, so the comparison
below subtracts the bit patterns of the two positive outputs:

```lean (name := meshExact)
-- Compare stored encodings at interior dyadic knots, where
-- decimal output could hide a difference.
#eval do
  for k in [1, 2, 3] do
    let x := Nat.toFloat k * meshStep
    let xe :=
      (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32) x
    let hx := hingeFun knot coeff 0 xe
    let fx := (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
      (target x)
    let distance :=
      ExecFloat.Binary.toBits32 hx -
        ExecFloat.Binary.toBits32 fx
    IO.println s!"knot {k}: {distance} ulp"
```

```leanOutput meshExact
knot 1: 0 ulp
knot 2: 0 ulp
knot 3: 0 ulp
```

On a mesh of three cells the knots are multiples of $`1/3`, which binary32 cannot represent:

```lean (name := meshThirds)
-- Convert the thirds-based construction to binary32 before
-- comparing its interior-knot outputs.
def thirds : Float := 1.0 / 3.0

def knot3 (i : Fin 3) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (Nat.toFloat i.val * thirds)

def chord3 (i : Nat) : Float :=
  (target (Nat.toFloat (i + 1) * thirds)
    - target (Nat.toFloat i * thirds)) / thirds

def coeff3 (i : Fin 3) : (ExecFloat.Binary 8 23) :=
  (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
    (if i.val = 0 then chord3 0
     else chord3 i.val - chord3 (i.val - 1))

#eval do
  for k in [1, 2] do
    let x := Nat.toFloat k * thirds
    let xe :=
      (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32) x
    let hx := hingeFun knot3 coeff3 0 xe
    let fx := (ExecFloat.Binary.ofFloat32 ∘ Float.toFloat32)
      (target x)
    let distance :=
      ExecFloat.Binary.toBits32 hx -
        ExecFloat.Binary.toBits32 fx
    IO.println s!"knot {k}: {distance} ulp"
```

```leanOutput meshThirds
knot 1: 1 ulp
knot 2: 1 ulp
```

At each interior knot, the two outputs are adjacent positive binary32 values, one ULP apart.
`Float`'s six-digit rendering prints `0.111111` for both outputs at the first knot and `0.444444`
for both at the second, so the difference does not show in decimal output. This is the distinction
between a stored value and its decimal display discussed by Goldberg
{Informal.citep goldberg1991}[].

The comparison combines several rounding steps: conversion of the input and coefficients,
evaluation of the hinge sum, and conversion of the reference value. The theorems in the next
section separate parameter conversion from evaluation error, and they require finite executable
intermediates so that each arithmetic step can be related to a real-valued expression.

# Approximation In Floating-Point Arithmetic

The worked examples use binary32, but the theorems take the format as a parameter. An executable
value is also described by a storage plan and a FloatLib codec relating stored values to the
format's model. The arithmetic refinement assumes `format.isIEEE = true`, so the same theorem
covers binary16, binary32, binary64 and binary128. Once the knots, coefficients and bias are stored
in the chosen format, the total error splits as

$$`\begin{aligned}
|f(x)-H_{\mathrm{IEEE}}(x)|
\leq{}&
|f(x)-H_{\mathbb R}(x)|\\
&+|H_{\mathbb R}(x)-H_{\mathrm{embedded}}(x)|\\
&+|H_{\mathrm{embedded}}(x)-H_{\mathrm{IEEE}}(x)|.
\end{aligned}`

The three terms are

1. the approximation error of the real hinge network,
2. the parameter-quantization error, and
3. the rounding error of the evaluation.

The theorem for this decomposition, with an explicit bias, is
{src "TorchLean/Verify/UniversalApproximation/Binary.lean"}[`relu_Icc_binary_bias`]. It takes real
parameters `bR`, `tR`, `cR` and executable parameters `t`, `c`, `b0` in the chosen format, and it
takes the first two terms as hypotheses with budgets $`\varepsilon_{\mathrm{Approx}}` and
$`\varepsilon_Q`. The third term is derived: the conclusion adds the rounding bound
`hingeFunErrorBound` to the two budgets. The theorem also requires the hinge sum and its result to
be finite at every input of the interval:

```lean (name := ieeeThree)
-- Inspect the separate approximation,
-- parameter-quantization, and finite-execution obligations.
#check @relu_Icc_binary_bias
```

```leanOutput ieeeThree (whitespace := lax)
@relu_Icc_binary_bias : ∀ {format : FloatFormat}
  {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} {code : Type}
  [inst : ExecFloat.ModelCodec plan (Model format) code],
  format.isIEEE = true →
    ∀ {f : ℝ → ℝ} {a b : ℝ} {hidDim : ℕ} (bR : ℝ) (tR cR : Fin hidDim → ℝ)
      (t c : Fin hidDim → ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family
    format code plan))
      (b0 : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
    plan))
      (ht : ∀ (i : Fin hidDim), ExecFloat.Binary.isFinite (t i) = true)
      (hc : ∀ (i : Fin hidDim), ExecFloat.Binary.isFinite (c i) = true) (hb0 :
    ExecFloat.Binary.isFinite b0 = true)
      (εApprox εQ : ℝ),
      (∀ (x : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
    plan)),
          ExecFloat.Binary.isFinite x = true →
            (ExecFloat.Binary.toModel x).toReal ∈ Set.Icc a b →
              HingeSumFinite t c x 0 (List.finRange hidDim) ∧ (hingeFun t c b0 x).isFinite = true) →
        (∀ (x : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code
    plan)),
            ExecFloat.Binary.isFinite x = true →
              (ExecFloat.Binary.toModel x).toReal ∈ Set.Icc a b →
                |f (ExecFloat.Binary.toModel x).toReal - hingeFun tR cR bR
    (ExecFloat.Binary.toModel x).toReal| <
                  εApprox) →
          (∀ (x : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format
    code plan)),
              ExecFloat.Binary.isFinite x = true →
                (ExecFloat.Binary.toModel x).toReal ∈ Set.Icc a b →
                  |hingeFun tR cR bR (ExecFloat.Binary.toModel x).toReal -
                        hingeFun (fun i => (ExecFloat.Binary.toModel (t i)).toReal)
                          (fun i => (ExecFloat.Binary.toModel (c i)).toReal)
                          (ExecFloat.Binary.toModel b0).toReal
                          (ExecFloat.Binary.toModel x).toReal| ≤
                    εQ) →
            ∀ (x : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format
    code plan))
              (hx : ExecFloat.Binary.isFinite x = true),
              (ExecFloat.Binary.toModel x).toReal ∈ Set.Icc a b →
                |f (ExecFloat.Binary.toModel x).toReal - (hingeFun t c b0 x).toModel.toReal| <
                  εApprox + εQ +
                    Rounded.hingeFunErrorBound format (toRoundedVec t ht) (toRoundedVec c hc)
    (toRounded b0 hb0)
                      (toRounded x hx)
```


The hypotheses, in order:

- `format.isIEEE = true` selects an IEEE interchange format.
- The real network has its own parameters `bR`, `tR` and `cR`, and the executable network has `t`,
  `c` and `b0` in the configured format. The theorem needs both in order to relate them.
- `ht`, `hc` and `hb0`, together with the `hx` bound by the quantifier of the conclusion, are
  finiteness proofs for the parameters and the input. `toRoundedVec t ht` and `toRounded x hx` read
  finite values into `Rounded format`, and a NaN or an infinity has no rounded real value, a case a
  statement over the reals cannot even express.
- The finiteness premise asks for `HingeSumFinite`, which requires *every* intermediate of the fold
  to be finite, not only the result. The proof relates each arithmetic step to its real
  counterpart through finite real embeddings, and an overflowing intermediate breaks that step.
- The approximation premise bounds the distance between `f` and the real network by
  $`\varepsilon_{\mathrm{Approx}}`.
- The quantization premise bounds by $`\varepsilon_Q` the distance between the real network and
  `hingeFun` over `ℝ` at the decoded values of `t`, `c` and `b0`. It is a statement about real
  numbers and needs no finiteness proofs.

The input `x` is a stored value in the chosen format. Interval membership is tested on its decoded
value `Model.toReal (ExecFloat.Binary.toModel x)`, and the target is evaluated at that real number.
If an application starts from a real measurement and rounds it before evaluating the model, the
input-conversion error is a further term. A Lipschitz bound on the target can relate the two
inputs, but that step is not part of $`\varepsilon_Q`, which compares two parameterizations at the
same embedded input. With the input fixed this way, each of the three terms is the distance between
two identified functions.

For a particular checkpoint, every premise must be proved for its stored parameters and the input
domain. `HingeSumFinite` is a `FoldlAll` fold of finiteness tests, so `FoldlAll.decidable` decides
it for one fixed input and concrete parameters, and `decide` can prove a true instance. A premise
quantified over every input of an interval still needs an argument covering the whole domain.

For dyadic reference parameters, `relu_Icc_binary_dyadic` replaces the hypothesis with budget
$`\varepsilon_Q` by a derived half-ULP bound. It assumes knots in $`[a,b]` and finite rounded
parameters, and it propagates the per-parameter half-ULP errors through the hinge sensitivities,
which involve the interval length $`|b-a|`. This is the more convenient form when the reference
parameters are dyadic. The finite-evaluation premises remain, because finite stored parameters can
still produce an overflowing intermediate:

```lean (name := ieeeHalfUlp)
-- Dyadic reference parameters supply the quantization
-- estimate, but finite evaluation is still required.
#check @relu_Icc_binary_dyadic
```

Between the real and the IEEE theorems sits a
{src "TorchLean/Verify/UniversalApproximation/Rounded.lean"}[
rounded-real theorem].
`Rounded.relu_Icc format` evaluates the hinge construction with rounding at each operation and
proves a pointwise bound of the form

$$`|f(x)-H_{\mathrm{rounded}}(x)|
  < \varepsilon+\operatorname{hingeFunErrorBound}(x).`

```lean (name := roundedUat)
-- This bound concerns the rounded-real carrier and reads
-- its result through the val field.
#check @Rounded.relu_Icc
```

```leanOutput roundedUat (whitespace := lax)
Rounded.relu_Icc : ∀ (format : FloatFormat)
  {f : ℝ → ℝ} {a b L : ℝ},
  a < b →
    0 < L →
      (∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |f x - f y| ≤ L * |x - y|) →
        ∀ ε > 0,
          ∃ hidDim t c b0,
            ∀ x ∈ Set.Icc a b,
              |f x - (hingeFun t c b0 { val := x }).val| <
                ε + Rounded.hingeFunErrorBound format t c b0 { val := x }
```


The hypotheses are those of `relu_Icc`. The existential now produces hinge parameters in place of
a `Linear` pair, and the bound gains a second term, the rounding error of the evaluation in this
model. That term depends on the input and on parameters chosen after $`\varepsilon`, and no theorem
bounds it uniformly on $`[a,b]`. The statement also leaves out the conversion of arbitrary real
parameters into finite storage.

A value of `Rounded format` carries an arbitrary real number, and each primitive operation rounds
its result to the precision and underflow grid of the format, with no upper exponent bound. The
carrier is FloatLib's `NF` on that grid. Under the IEEE-format and finite-intermediate hypotheses,
the theorems above connect it to stored values. Changing `format` changes the grid and the error
bounds, and the same proof applies to every format.

# Higher-Dimensional Domains

In several dimensions the development takes a different, non-quantitative route through the
Stone-Weierstrass theorem. In
{src "TorchLean/NN/UniversalApproximation/StoneWeierstrass.lean"}[`StoneWeierstrass`],
`Tensor ℝ [n]` is identified with `Fin n → ℝ` by a homeomorphism, and the coordinate projections
generate a subalgebra `coordSubalg` of the continuous functions on a set $`K`. This subalgebra
separates points: two distinct tensors differ in some coordinate, and that coordinate function
distinguishes them. Mathlib's Stone-Weierstrass theorem {Informal.citep mathlib2020}[] then gives
density on compact $`K`. TorchLean's part is the homeomorphism and the point-separation proof.

The elements of the subalgebra are polynomials in the coordinates. It contains the constants and is
closed under addition, multiplication and scalar multiplication, so it contains, for instance, the
square of a coordinate and the product of two coordinates. On a compact domain density means
uniform approximation, and the source states it as `∃ g : coordSubalg, ‖(g : C(K, ℝ)) - f‖ < ε`.
Here `C(K, ℝ)` is the type of continuous functions on $`K`, and its norm is the largest absolute
error over $`K`.

The network theorem `relu_compact` in
{src "TorchLean/NN/UniversalApproximation/CompactSet.lean"}[`CompactSet`] builds on this density
result. For compact $`K`, every continuous $`f` and every $`\varepsilon>0`, it gives a
single-hidden-layer ReLU network within $`\varepsilon` of $`f` on all of $`K`. Approximability is
closed under sums (hidden layers placed side by side) and scalar multiples, so it suffices to
approximate products of coordinates. Polarization writes a product of $`d` coordinates as a
combination of $`d`-th powers of linear forms, and each such power is a ridge function,
approximated by composing the one-dimensional ReLU construction for $`u\mapsto u^d` with the linear
form. The same module also proves `relu_mul_coord_box`, the product of two coordinates on a box,
by reading the two-input product theorem `relu_mul_box` of
{ref "classical-ml-proofs"}[Structural Model Proofs] through a coordinate map; the proof of
`relu_compact` does not go through it.

The two routes complement each other:

- the hinge construction gives explicit parameters and a width on $`[a,b]`, and
- the Stone-Weierstrass route covers compact domains in any dimension, without a width bound.

# Error Budgets For Two-Layer Networks

In the
{src "TorchLean/Verify/UniversalApproximation/BinaryMLP/Error.lean"}[
two-layer configured binary approximation API], `relu_mlp_binary_three_term` composes the three
error terms for a two-layer MLP with any input dimension, on any set of stored inputs. Unlike the
hinge theorem, it takes all three budgets, the execution bound included, as hypotheses and combines
them by the triangle inequality:

```lean (name := endpoints)
-- The network theorem takes all three error budgets as
-- hypotheses.
#check @relu_mlp_binary_three_term
```

For every input in the set, the theorem gives

$$`\text{target error}
\leq
\text{representation error}
+\text{parameter rounding error}
+\text{execution error},`

with the target evaluated at the decoded input. The execution budget bounds the decoded output, and
decoding sends NaN and infinities to `0`, so the caller proves the rounding and finiteness facts
behind it. Writing the sum out lets an application decide where to spend its error budget. A CROWN
or interval certificate is a different kind of statement: it gives a sound enclosure of the chosen
network's outputs over an input region, not an additional term in this inequality.

These constructions follow the classical universal approximation results.
{Informal.citet cybenko1989}[] proved density for superpositions of a sigmoidal function, and
{Informal.citet hornik1991}[] removed the sigmoid-specific hypothesis for multilayer feedforward
networks. Both are density results: they give existence and say nothing about size. The
one-dimensional ReLU construction above obtains a width by choosing a mesh and computing its slope
increments.

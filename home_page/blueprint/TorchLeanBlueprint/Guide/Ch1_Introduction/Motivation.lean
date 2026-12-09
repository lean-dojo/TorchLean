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
import TorchLean.Tensor.Layers.Attention
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean

/-! Guide page: verification of ML software, numerical correctness and implementation bugs. -/

#doc (Manual) "Motivation" =>
%%%
tag := "motivation"
file := "Motivation"
%%%

Much of the mathematical analysis of neural networks assumes exact real arithmetic and a
particular formulation of the underlying algorithms. In practice, implementations involve
finite-precision arithmetic, compiler transformations, approximate operators and hardware-specific
kernels. Understanding the relationship between these implementations and their mathematical
specifications is an important problem in verified machine learning, and it motivates much of
TorchLean's design.

This page works through concrete instances: an attention mask that is right on ordinary inputs and
wrong on others, a change of input coordinates that changes the region being verified, the gap
between an interval bound and the exact range, native and reference binary32 bounds that differ,
a stale parameter payload, and floating-point rewrites that change results. Shape errors,
transposed weights and fused multiply-add are in the {ref "overview"}[overview]. Comparing
implementations against TorchLean's specifications in this way has also found bugs in major ML
libraries; {ref "ch-software-bugs"}[Software Bugs and Case Studies] organizes reproducers and Lean
results by class of ML software bug.

# The Verification Problem

Given a network $`f_\theta` with parameters $`\theta`, an input region $`\mathcal{X}` and a
property $`P`, verification asks for a proof of $`\forall x\in\mathcal{X},\ P(f_\theta(x))`. For a
classifier, let $`f_\theta(x)` be the vector of class scores and let $`c_\theta(x)` select a class
with maximal score, using a fixed rule for ties. A prediction at an image $`x_0` is one
computation:

$$`c_\theta(x_0)=y`.

Local robustness concerns every point of a region. Below, $`j` names a competing class, the indexed
outputs are class scores, and the $`\ell_\infty` distance bounds the change in each input
coordinate by $`\varepsilon`:

$$`\forall x,\quad \lVert x-x_0\rVert_\infty\leq\varepsilon
  \Longrightarrow
  f_\theta(x)_y-f_\theta(x)_j>0
  \quad\text{for every }j\ne y`.

Adversarial examples showed that this property can fail at inputs that are hard to tell from
$`x_0` by eye and may be absent from a test set {Informal.citep szegedy2014}[]. Over real-valued
inputs the region is uncountable. Sampling can find a counterexample, but sampled predictions can't
establish the universal claim, so a verifier needs a description of the region and a sound way to
bound the network everywhere inside it.

# Attention Masking

An attention mask should give a blocked key zero weight. A common implementation subtracts a large
constant from the blocked scores instead. It agrees with the hard mask in ordinary tests, yet for
some inputs it puts almost all of the attention on the blocked key.

For query $`i`, let $`s_{ij}` be its score for key $`j`, and let $`A_i` be the keys that are
allowed to receive attention. When there is at least one allowed key, a hard mask means

$$`
\operatorname{attention}_{ij}
=
\begin{cases}
\dfrac{\exp(s_{ij})}
      {\sum_{k\in A_i}\exp(s_{ik})}, & j\in A_i,\\[1.2ex]
0, & j\notin A_i.
\end{cases}
`

Blocked entries never enter the denominator and receive exactly zero weight. The additive shortcut
subtracts a large positive constant $`C` from a blocked logit before softmax. For a blocked
position $`j\notin A_i`, its weight is

$$`
\widetilde{\operatorname{attention}}_{ij}
=
\frac{\exp(s_{ij}-C)}
     {\sum_{k\in A_i}\exp(s_{ik})
       +\sum_{k\notin A_i}\exp(s_{ik}-C)}.
`

For ordinary logits and a large $`C`, this weight may underflow to zero in a floating-point run,
but over the reals it is positive for every finite $`C`. And the shortcut isn't safe for arbitrary
logits: if a blocked score is $`C+100`, subtracting $`C` leaves the score $`100`, and the blocked
key can dominate the softmax.

## Hard and Additive Masks

Take three scores with the third key blocked and a mask shift of $`C=10^9`. The blocked score is
larger than the shift, so after subtraction it is still above both allowed scores:

```lean (name := moMaskDefs)
-- The blocked score exceeds the finite penalty, so the two
-- masking rules disagree.
def moScores : Tensor Float [3] :=
  Tensor.ofFn fun i => [1.0, 2.0, 1000000100.0][i.val]!

def moMask : Tensor Bool [3] :=
  Tensor.ofFn fun i => [true, true, false][i.val]!

def moBig : Float := 1000000000.0

def moShortcut (s : Tensor Float [3]) : Tensor Float [3] :=
  Tensor.softmax (Tensor.ofFn fun i =>
    if moMask.getScalar i then s.getScalar i
    else s.getScalar i - moBig) ⟨0, Nat.one_pos⟩
```

{lean}`Softmax.vec moScores (some moMask)` is TorchLean's specification applied to those
scores, the hard-mask equation as written. {lean}`moShortcut moScores` subtracts the finite penalty
before softmax:

```lean (name := moMaskEval)
-- Exclusion from the normalization versus subtraction of a
-- large finite number.
#eval Softmax.vec moScores (some moMask)
#eval moShortcut moScores
```

```leanOutput moMaskEval
[0.268941, 0.731059, 0.000000]
```

```leanOutput moMaskEval
[0.000000, 0.000000, 1.000000]
```

The first two scores differ by one, so their unnormalized weights have ratio $`1:\exp(1)`, and
dividing by their sum gives the first two entries of the hard-mask result. The third score never
enters that sum. In the shortcut, subtracting a billion leaves a score of one hundred, much larger
than either allowed score, and normalization gives almost all the weight to the position that was
meant to be excluded. The error is in the forward equation itself, before gradients, training or
backend selection play any role.

With the blocked score lowered to `0.5`, the displayed results agree:

```lean (name := moTameEval)
-- Lower only the blocked score: this easier input hides
-- the faulty masking rule.
def moTame : Tensor Float [3] :=
  Tensor.ofFn fun i => [1.0, 2.0, 0.5][i.val]!

#eval Softmax.vec moTame (some moMask)
#eval moShortcut moTame
```

```leanOutput moTameEval
[0.268941, 0.731059, 0.000000]
```

```leanOutput moTameEval
[0.268941, 0.731059, 0.000000]
```

:::table +header
*
  * scores
  * hard mask
  * additive shortcut
*
  * `[1.0, 2.0, 0.5]`
  * `[0.268941, 0.731059, 0.0]`
  * `[0.268941, 0.731059, 0.0]`
*
  * `[1.0, 2.0, 1e9+100]`
  * `[0.268941, 0.731059, 0.0]`
  * `[0.0, 0.0, 1.0]`
:::

On the first row the shortcut agrees because $`\exp(0.5-10^9)` underflows to zero in binary64,
although over the reals that exponential is positive. The second row shows why agreement on
moderate scores can't justify substituting the shortcut for the hard-mask definition.

## Attention Masking in PyTorch

In PyTorch 2.13.0 the same comparison uses `masked_fill` with `-inf` for the hard mask and
subtraction for the shortcut:

```
>>> # A forbidden score can exceed a finite penalty;
>>> # replacing it by -inf excludes it.
>>> scores = torch.tensor([1.0, 2.0, 1_000_000_100.0])
>>> mask   = torch.tensor([True, True, False])
>>> torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=0)
tensor([0.2689, 0.7311, 0.0000])
>>> torch.softmax(scores - (~mask) * 1_000_000_000.0, dim=0)
tensor([0., 0., 1.])
```

Both implementations accept the same tensor shapes, so {ref "tensors-shapes"}[shape typing] can't
distinguish them. The {ref "spec-layer"}[specification layer] can, because it defines the hard-mask
function with zero numerators for blocked entries. A runtime provider needs a contract relating
its computation to that function.

## Limits of Random Testing

Which tests can expose the difference depends on where the blocked exponential stops underflowing.
In binary64 that happens near an exponent of $`-745`. Stable softmax first subtracts the row
maximum, so the threshold for one score also depends on the other scores, and rounding can hide a
difference even when a blocked exponential is nonzero:

```lean (name := moUnderflow)
-- Two adjacent integer exponents where Float changes from
-- tiny nonzero to zero.
#eval (Float.exp (-745.0) == 0.0,
  Float.exp (-746.0) == 0.0)

-- Undo the additive mask shift for this illustrative
-- exponent threshold (before softmax's max shift).
#eval moBig - 745.0

-- The largest blocked weight over a grid of ordinary
-- logits.
#eval ((List.range 21).map fun k =>
  Float.exp ((-10.0 + k.toFloat) - moBig)).foldl max 0.0
```

```leanOutput moUnderflow
(false, true)
```

```leanOutput moUnderflow
999999255.000000
```

```leanOutput moUnderflow
0.000000
```

The exponential at $`-745` is still nonzero, while the one at $`-746` has rounded to zero. The
second number translates that exponent threshold back through the finite mask penalty. It isn't a
universal cutoff for a softmax row, since the stability shift also depends on the row maximum. The
last check samples a grid of moderate scores.

For the moderate allowed scores used here, a blocked score must approach $`10^9` before its
exponential survives the masking and stability shifts. Scores in $`[-10,10]` underflow with room to
spare, so a random test restricted to that range never proposes an input where the large-score
failure occurs. More samples don't change its support, even if the tests execute both branches of
the mask. On the large-score example the blocked key takes the entire distribution, weight $`1.0`.
A specification quantified over all logits includes this case whatever distribution generates the
tests.

# Input Normalization

Which function is being checked also depends on preprocessing. Suppose the model consumes
normalized vectors, where $`\mu_i` and $`\sigma_i` are the mean and positive scale for coordinate
$`i`:

$$`N(x)_i=\frac{x_i-\mu_i}{\sigma_i}`.

If the raw input lies in a box

$$`x_i\in[\ell_i,u_i]`,

then, when $`\sigma_i>0`, the normalized box is

$$`N(x)_i\in
  \left[
    \frac{\ell_i-\mu_i}{\sigma_i},
    \frac{u_i-\mu_i}{\sigma_i}
  \right]`.

With the MNIST normalization constants and the raw pixel range $`[0,1]`:

```lean (name := moNormBox)
-- Move the raw endpoints and perturbation radius into the
-- coordinates the model sees.
def moMu : Float := 0.1307
def moSigma : Float := 0.3081

def moNormBox (lo hi : Float) : Float × Float :=
  ((lo - moMu) / moSigma, (hi - moMu) / moSigma)

#eval moNormBox 0.0 1.0
#eval 0.1 / moSigma
```

```leanOutput moNormBox
(-0.424213, 2.821487)
```

```leanOutput moNormBox
0.324570
```

Because the scale is positive, endpoint order is preserved. For a perturbation the mean cancels
between the original and perturbed inputs, leaving the radius divided by `moSigma`. These `Float`
calculations identify the change of coordinates; a certified enclosure would also have to account
for the rounding of the endpoints.

A verifier that starts after normalization needs the first pair as its pixel bounds. Using
$`[0,1]` there would describe a different region, since the transformed interval is more than three
times as wide and has a different center. The second number is the matching correction for a
radius: $`\varepsilon=0.1` in raw pixels is a radius of about $`0.3246` after dividing by
$`\sigma`, so a verifier given the raw radius would check a region roughly a third of the intended
size, and a successful check would cover too little of the intended neighborhood. Both regions
have the same tensor shape, so the coordinate convention has to be recorded separately.

# Interval Bound Propagation

The `verify` executable runs interval propagation on a small MLP from the repository root:

```terminal
# Lower the fixed small MLP and propagate the input box
# through its graph.
scripts/lake.sh exe verify -- torchlean-ibp
```

A recorded run printed:

```terminal +output
=== TorchLean → IR → IBP (small MLP) workflow ===
[TorchLean] arithmetic: native binary32
lowered IR nodes: 18
output box lo: [1.903999]
output box hi: [2.256001]
```

The workflow's source is {src "TorchLeanExamples/Verification/IBPWorkflow.lean"}[
`TorchLeanExamples/Verification/IBPWorkflow.lean`]. It constructs a ReLU MLP with two inputs and
three hidden units, with its parameter payload written out, and lowers the forward program to a
graph of registered operators (`IR.Graph`) with its payload. It then places an $`\ell_\infty` box
of radius $`0.1` around $`(0.5,0.8)` and runs interval bound propagation on that graph
(`CROWN.Op.runIBP`).

The two vectors are the computed lower and upper endpoints of the output box. Before rounding, the
ideal endpoints are `1.904` and `2.256`, with midpoint

$$`\frac{1.904+2.256}{2}=2.08`

and radius

$$`\frac{2.256-1.904}{2}=0.176`.

## Derivation of the Output Bounds

The endpoints follow from the parameters. The first layer has weights $`W_1` with rows
$`(0.1,0.2)`, $`(0.3,0.4)`, $`(0.5,0.6)` and bias $`b_1=(0.1,0.2,0.3)`, and the second layer has
$`W_2=(0.7,0.8,0.9)` with bias $`b_2=0.4`. The input box is $`x_1\in[0.4,0.6]`,
$`x_2\in[0.7,0.9]`.

Every weight is positive, so each pre-activation is largest at the corner $`(0.6,0.9)` and smallest
at $`(0.4,0.7)`. At the low corner the three pre-activations are

$$`(0.1)(0.4)+(0.2)(0.7)+0.1=0.28,\quad 0.6,\quad 0.92`,

all positive, so on this box every ReLU is the identity and the network is affine. At the low
corner its output is

$$`(0.7)(0.28)+(0.8)(0.6)+(0.9)(0.92)+0.4=1.904`,

and the same computation at $`(0.6,0.9)` gives $`2.256`. Because the map is affine and monotone
here, those corner values *are* the exact range, and interval propagation loses nothing.

## Real-Valued Enclosure Proof

To prove the bound on the whole box, we define the same network over the reals, with `max 0` for
ReLU:

```lean (name := moNetDef)
-- The real-valued network with its parameters, fixed
-- before stating an enclosure for all inputs.
noncomputable def moNet (x1 x2 : ℝ) : ℝ :=
  0.7 * max 0 (0.1 * x1 + 0.2 * x2 + 0.1)
    + 0.8 * max 0 (0.3 * x1 + 0.4 * x2 + 0.2)
    + 0.9 * max 0 (0.5 * x1 + 0.6 * x2 + 0.3)
    + 0.4
```

The four hypotheses of the theorem below bound the two inputs. The proof uses them to show that
each pre-activation is nonnegative, replaces the ReLUs by their inputs, and then proves the two
affine inequalities.

```lean (name := moProof)
-- Both output inequalities, for any point satisfying the
-- four input inequalities.
theorem moEnclosure (x1 x2 : ℝ)
    (h1 : 0.4 ≤ x1) (h2 : x1 ≤ 0.6)
    (h3 : 0.7 ≤ x2) (h4 : x2 ≤ 0.9) :
    1.904 ≤ moNet x1 x2 ∧ moNet x1 x2 ≤ 2.256 := by
  -- On this box every pre-activation is positive, so each
  -- `max 0 ·` is the identity and the network is affine.
  have e1 : max 0 (0.1 * x1 + 0.2 * x2 + 0.1)
      = 0.1 * x1 + 0.2 * x2 + 0.1 :=
    max_eq_right (by linarith)
  have e2 : max 0 (0.3 * x1 + 0.4 * x2 + 0.2)
      = 0.3 * x1 + 0.4 * x2 + 0.2 :=
    max_eq_right (by linarith)
  have e3 : max 0 (0.5 * x1 + 0.6 * x2 + 0.3)
      = 0.5 * x1 + 0.6 * x2 + 0.3 :=
    max_eq_right (by linarith)
  rw [moNet, e1, e2, e3]
  constructor <;> nlinarith
```

Throughout the proof `x1` and `x2` stay arbitrary: `h1` through `h4` are evidence that they lie in
the rectangle, not assignments of values. Each equality removes a ReLU only after establishing that
its input is nonnegative on the whole rectangle, and once the three are substituted the remaining
inequalities concern an affine expression, which `nlinarith` discharges.

An enclosure may be loose. Evaluating the two corners shows that these endpoints are attained:

```lean (name := moCorners)
-- Neither real endpoint can be tightened: each is reached
-- at a box corner.
theorem moLowerCorner : moNet 0.4 0.7 = 1.904 := by
  norm_num [moNet]

theorem moUpperCorner : moNet 0.6 0.9 = 2.256 := by
  norm_num [moNet]
```

A sound procedure could return a much wider interval and still contain every output, so
attainment answers a question that enclosure leaves open. The lower-corner equality rules out
raising the lower bound, and the upper-corner equality rules out lowering the upper bound. These
are exact real equalities, with the decimal constants read as rationals. They don't say that
either native endpoint has the bit pattern of those rationals; that numerical question comes up
below, in the comparison of native and reference bounds.

Together, {lean}`moEnclosure`, {lean}`moLowerCorner` and {lean}`moUpperCorner` say that
$`[1.904,2.256]` is the exact range of this network over this box. The exactness depends on the
structure of the example. Dependency loss can make intervals overapproximate, especially across
several layers, but a crossing ReLU or mixed weight signs alone don't force a loose result. Affine
relaxations can retain relationships that separate intervals discard
{Informal.citep crown2018}[]{Informal.citep autolirpa2020}[].

The theorem is about $`\mathbb{R}`, while the command above ran in binary32. Connecting the two
requires the arithmetic argument of {ref "fp32-soundness"}[Float32 soundness]. Before that, there
is a source of looseness that arises even in exact arithmetic: dependencies between intermediate
values.

# Dependency Loss and Affine Relaxations

In the network above every weight was positive and every ReLU was active on the whole box, so all
intermediate maxima occurred at the same corner and combining their bounds lost no information.
Consider instead one input feeding two hidden ReLU units with weights $`+1` and $`-1`, whose
outputs are added:

$$`g(x)=\operatorname{ReLU}(x)+\operatorname{ReLU}(-x)=|x|.`

Over the box $`x\in[-1,1]` the true range of $`g` is $`[0,1]`. Interval propagation bounds each
hidden unit separately and then adds the intervals, without the relationship between them:

```lean (name := moBoxOps)
-- A toy interval calculation illustrating dependency loss.
-- The checker also follows its selected rounding policy.
def moReluBox (lo hi : Float) : Float × Float :=
  (max 0.0 lo, max 0.0 hi)

def moAddBox (a b : Float × Float) : Float × Float :=
  let (aLo, aHi) := a
  let (bLo, bHi) := b
  (aLo + bLo, aHi + bHi)

def moAbsF (x : Float) : Float :=
  max 0.0 x + max 0.0 (-x)

-- `x ∈ [-1, 1]` gives `-x ∈ [-1, 1]`, so both hidden
-- units get the same input box.
#eval moAddBox (moReluBox (-1.0) 1.0)
  (moReluBox (-1.0) 1.0)
```

```leanOutput moBoxOps
(0.000000, 2.000000)
```

The interval for `relu(x)` reaches one at `x = 1`, and the interval for `relu(-x)` reaches one at
`x = -1`. Adding the endpoints lets both maxima occur together, which no input does. A linear bound
that keeps the common symbolic input prevents that combination, which is why a more expensive bound
representation can improve the result even when both procedures use correct arithmetic.

Propagation gives the box $`[0,2]`, while the function never leaves $`[0,1]` (the theorem below
proves the upper bound). A finite grid gives a numerical check:

```lean (name := moGrid)
-- Sample 201 points as a numerical check. The following
-- proof handles the whole interval.
#eval ((List.range 201).map fun k =>
  moAbsF (-1.0 + 0.01 * k.toFloat)).foldl max 0.0
```

```leanOutput moGrid
1.000000
```

With two hidden units, the upper bound is off by a factor of two. The arithmetic is correct:
$`\operatorname{ReLU}(x)\in[0,1]` and $`\operatorname{ReLU}(-x)\in[0,1]` both hold, and
$`[0,1]+[0,1]=[0,2]` is the correct interval sum. What is lost is that the two summands can't both
be $`1`. Interval arithmetic drops the dependency as soon as it replaces each summand by a box, and
the loss is systematic, not a rounding artifact.

A CROWN relaxation retains some of this dependency by bounding each ReLU with a line in the input.
On this interval, the chord of the ReLU graph gives the upper bound

$$`\operatorname{ReLU}(x)\leq\frac{x+1}{2}
\qquad\text{for }x\in[-1,1].`

Both bounds remain functions of the same variable, and their slopes cancel when they are added:
$`\frac{x+1}{2}+\frac{-x+1}{2}=1`. The first theorem below proves the line bound, and the second
applies it at $`x` and at $`-x` and adds the two inequalities:

```lean (name := moRelax)
-- Bound each ReLU by a line in the same input x so their
-- shared dependence is retained.
noncomputable def moAbsR (x : ℝ) : ℝ :=
  max 0 x + max 0 (-x)

theorem moReluRelax (x : ℝ) (h1 : -1 ≤ x) (h2 : x ≤ 1) :
    max 0 x ≤ (x + 1) / 2 := by
  rcases le_total 0 x with h | h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left h]; linarith

theorem moAbsUpper (x : ℝ) (h1 : -1 ≤ x) (h2 : x ≤ 1) :
    moAbsR x ≤ 1 := by
  -- The same relaxation at `x` and at `-x`. Because both
  -- lines are linear in `x`, adding them cancels `x`.
  have hx := moReluRelax x h1 h2
  have hn := moReluRelax (-x) (by linarith) (by linarith)
  rw [moAbsR]
  linarith

theorem moAbsAttained : moAbsR 1 = 1 := by
  norm_num [moAbsR]
```

The hypotheses of `moReluRelax` are exactly the range on which the chord is an upper bound: for a
negative input ReLU is zero and the line is nonnegative, and for a positive input the inequality
reduces to `x ≤ 1`. At `-x` the line has the opposite slope, so the sum is one and the dependence on
`x` cancels before any interval endpoints are chosen. This argument explains the improvement
without the grid experiment.

{lean}`moAbsUpper` recovers $`1`, and {lean}`moAbsAttained` says $`1` is reached, so the linear
relaxation is exact on this example while the interval upper bound was off by a factor of two.
Retaining input dependence is the reason to carry affine bounds through a graph, as developed in
{ref "certificates"}[verification certificates] and the CROWN literature
{Informal.citep crown2018}[]{Informal.citep autolirpa2020}[].

The linear relaxation isn't always exact. Here its two slopes cancel and its upper bound is
attained at an endpoint, which piecewise linearity alone doesn't guarantee, and dependency loss can
grow across layers. Training with an IBP objective can encourage more useful interval bounds
{Informal.citep gowal2018}[].

Looseness doesn't invalidate a sound bound. An IBP result of $`[0,2]` can't establish
$`g\leq1`, but it supplies no counterexample either, so the check is inconclusive, and a tighter
relaxation such as the affine one above can establish the property.

# Native and Reference Binary32 Bounds

The workflow takes an `--arithmetic` flag. Running the same graph, parameters and input box in the
reference IEEE binary32 semantics instead of the host's native `Float32` changes the answer:

```terminal +output
$ scripts/lake.sh exe verify -- torchlean-ibp --arithmetic=ieee
=== TorchLean → IR → IBP (small MLP) workflow ===
[TorchLean] arithmetic: IEEE-754 binary32 reference
lowered IR nodes: 18
output box lo: [1.9039997]
output box hi: [2.2560005]
```

The native run printed `1.903999` and `2.256001`, and this run prints `1.9039997` and `2.2560005`.
Both runs return binary32 numbers, and their bit patterns show the difference more precisely than
the decimals. Here are the approximate offsets from the ideal decimal endpoints, in units of
$`10^{-9}`:

```lean (name := moUlp)
-- Decode recorded binary32 endpoints and magnify their
-- signed offsets for inspection.
def moOff (bits : UInt32) (exact : Float) : Float :=
  ((Float32.ofBits bits).toFloat - exact) * 1000000000.0

#eval (moOff 1072936511 1.904, moOff 1072936515 1.904)
#eval (moOff 1074815571 2.256, moOff 1074815568 2.256)
```

```leanOutput moUlp
(-790.596008, -313.758850)
```

```leanOutput moUlp
(1234.054566, 518.798828)
```

In each pair the first component is the native run and the second the IEEE reference run. Both
lower endpoints lie below the comparison value and both upper endpoints above it. Multiplying by a
billion makes the offsets readable but adds no precision: `moOff` computes in host binary64,
including its decimal reference value. These are numerical diagnostics, not exact real identities
or a proof of outward rounding for the native implementation.

:::table +header
*
  * endpoint
  * native `Float32`
  * IEEE binary32 reference
  * exact
*
  * lower, bits
  * `1072936511`
  * `1072936515`
  * not representable
*
  * lower, offset
  * `-7.906e-7`
  * `-3.138e-7`
  * `1.904`
*
  * upper, bits
  * `1074815571`
  * `1074815568`
  * not representable
*
  * upper, offset
  * `+1.234e-6`
  * `+5.188e-7`
  * `2.256`
:::

The lower endpoints lie below the ideal lower bound and the upper endpoints above the ideal upper
bound, so both boxes contain the real-valued range proved earlier. The runs differ by four units in
the last place at the lower endpoint and by three at the upper endpoint (one ULP is
$`1.192\times10^{-7}` near $`1.904` and $`2.384\times10^{-7}` near $`2.256`). In this example the
native box is wider, but the comparison doesn't establish a soundness theorem for either backend
over arbitrary graphs or inputs, nor an ordering of the widths on other inputs.

A verifier that computes bounds in one arithmetic and reports them as if they held in another has
an unproved step in the middle, and that step has been turned into working attacks on published
verifiers {Informal.citep jiarinard2020}[]. Neither decimal endpoint is a binary32 number, and
neither is any printed endpoint, so the digits in `output box hi: [2.2560005]` are a rounded
display of the computed value, not the value itself.

# Certificate Soundness

A verification claim rests on a chain of named objects:

$$`
\begin{aligned}
\text{model source}
&\longrightarrow \text{initialized architecture and parameters}\\
&\longrightarrow \text{semantic graph}\\
&\longrightarrow \text{input region}\\
&\longrightarrow \text{bound or certificate}\\
&\longrightarrow \text{proved property}.
\end{aligned}
`

Each arrow carries one piece of the argument and settles one question:

- whether initialization produced the parameter payload that was later analyzed
- whether lowering preserved the model's forward computation
- whether the region describes raw inputs or already transformed inputs
- whether the checker interpreted each graph operation with the intended scalar arithmetic
- whether acceptance implies the property written in the theorem.

## Stale Parameter Payloads

The first link fails when parameters change after verification. Take the network whose real-valued
range we proved and change one weight, as an optimizer step might: the second layer's
$`W_2=(0.7,0.8,0.9)` becomes $`(0.7,0.8,0.95)`. The graph structure and parameter shapes stay the
same.

```lean (name := moStale)
-- Change one readout weight while preserving every tensor
-- shape and input coordinate.
def moW2 : Tensor Float [3] := [0.7, 0.8, 0.9]
def moW2' : Tensor Float [3] := [0.7, 0.8, 0.95]

def moHidden (x1 x2 : Float) : Tensor Float [3] :=
  [ max 0.0 (0.1 * x1 + 0.2 * x2 + 0.1)
   , max 0.0 (0.3 * x1 + 0.4 * x2 + 0.2)
   , max 0.0 (0.5 * x1 + 0.6 * x2 + 0.3) ]

def moOutput (w : Tensor Float [3])
    (x1 x2 : Float) : Float :=
  let h := moHidden x1 x2
  (Tensor.mul w h).sum + 0.4

#eval do
  let a := moOutput moW2 0.6 0.9
  let b := moOutput moW2' 0.6 0.9
  IO.println s!"certified upper   = 2.256"
  IO.println s!"analyzed payload  = {a}"
  IO.println s!"deployed payload  = {b}"
  let ok : Bool := b <= 2.256
  IO.println s!"still in the box  = {ok}"
```

```leanOutput moStale
certified upper   = 2.256
analyzed payload  = 2.256000
deployed payload  = 2.313000
still in the box  = false
```

At the upper corner the third hidden activation is 1.14, so raising its readout coefficient by
0.05 raises the prediction from 2.256 to 2.313. That overshoots the proved bound by $`0.057`, about
a third of the box's radius. {lean}`moEnclosure` remains true for the weights it names, but it says
nothing about the changed payload, which describes a different function. A verification pipeline
has to track the parameter values it analyzed through to deployment, even when the architecture is
unchanged.

For the same reason, specification functions such as {name}`Softmax.vec` take all their inputs as
arguments, and `Graph.eval` in the {ref "graphs-and-ir"}[graph IR] takes a payload instead of
reading weights from anywhere ambient. A soundness theorem whose statement mentions $`\theta`
forces the caller to say which $`\theta`, and the {ref "twostage"}[two-stage workflows] carry the
same payload through search and checking.

Let $`g` be the graph, $`\theta` its parameter payload, $`B` the input region and $`c` a
certificate supplied to the checker. A checker soundness theorem usually has the form

$$`\operatorname{check}(g,\theta,B,c)=\mathrm{true}
  \Longrightarrow
  \operatorname{Property}(\operatorname{denote}(g,\theta),B)`.

The certificate may come from an expensive external search, while the checker validates the
resulting artifact. Branch-and-bound verifiers make the split concrete: they explore a tree of
neuron splits and emit a bound per leaf {Informal.citep bunel2020}[]. In
{ref "certificates"}[verification certificates] we inspect imported leaf boxes and their claimed
bounds. The external leaf-artifact checker checks box coverage and threshold witnesses without
repeating the search, but it doesn't recompute the claimed bounds, and that page treats this
consistency check separately from theorem-backed bound checking.

# Floating-Point Arithmetic

For real numbers $`a`, $`b` and $`c`, the expression

$$`(a+b)+c`

can be regrouped without changing its value. Binary floating-point addition rounds after each
operation, so regrouping may change the result:

```lean (name := moAssoc)
-- Change only the parentheses, then compare the complete
-- binary64 encodings.
#eval (0.1 + 0.2) + 0.3 == 0.1 + (0.2 + 0.3)
#eval ((0.1 + 0.2) + 0.3).toBits
#eval (0.1 + (0.2 + 0.3)).toBits
```

```leanOutput moAssoc
false
```

```leanOutput moAssoc
4603579539098121012
```

```leanOutput moAssoc
4603579539098121011
```

The two encodings differ by one, although both sides print as `0.600000`. Each parenthesization
rounds a different intermediate sum, so real associativity can't justify replacing one evaluation
order by the other without a numerical argument, and a comparison against a threshold can expose
the difference. Fused multiply-add, reduction order, subnormal handling, NaNs and overflow
introduce further distinctions, and {ref "floating-point-literature"}[rounding error analysis]
traces how Flocq and related libraries handle the same questions in Rocq
{Informal.citep flocq2011}[].

A statement has to name its arithmetic, which can be any of:

- exact real-valued specifications
- configurable rounded-real arithmetic with checked positive format precision
- `Rounded format`, a rounded-real model with the precision and gradual-underflow parameters of a
  binary format but no upper exponent bound or IEEE special values
- executable bit-level IEEE binary32
- native `Float32`, host `Float`, GPU execution through LibTorch (CUDA or ROCm), and external
  runtime providers.

A real-valued enclosure theorem can't be relabeled as a theorem about every GPU execution: a
bridge theorem or a stated backend contract has to carry the result across that boundary. We
develop these relationships in {ref "floats"}[floating-point semantics].

A change of formula can also reduce overflow risk while preserving the real-valued function. For
smooth-max pooling, let $`\beta` be a nonzero scale and choose a shift $`p` from the extreme input
value:

$$`
p+\frac{1}{\beta}
  \log\!\left(\sum_i e^{\beta(x_i-p)}\right),
\qquad
p=
\begin{cases}
\max_i x_i,&\beta>0,\\
\min_i x_i,&\beta<0.
\end{cases}
`

The shift keeps every exponential argument nonpositive. With $`\beta=1000` and inputs $`\{0,1\}`,
the unshifted sum of exponentials overflows:

```lean (name := moShiftBad)
-- The larger exponent overflows even though the smooth
-- maximum itself is near one.
def moBeta : Float := 1000.0

#eval Float.exp (moBeta * 0.0) + Float.exp (moBeta * 1.0)
```

```leanOutput moShiftBad
inf
```

Subtracting the maximum first gives an algebraically equivalent expression with finite
intermediates in this example:

```lean (name := moShiftGood)
-- Shift by the largest input so the exponent arguments are
-- zero or negative.
def moP : Float := 1.0

#eval moP + Float.log
    (Float.exp (moBeta * (0.0 - moP))
      + Float.exp (moBeta * (1.0 - moP))) / moBeta
```

```leanOutput moShiftGood
1.000000
```

The shifted exponentials are `exp(-1000)` and `exp(0)`. The second contributes one to the sum, and
the first is too small to affect this `Float` result. Over the reals the smooth maximum is slightly
above one, by `log(1 + exp(-1000)) / 1000`, and the printed one is the rounded evaluation. The
example separates two goals: avoiding an infinite intermediate, and bounding the error of the
finite answer that remains. The algebraic rewrite addresses the first, and the second still needs
a numerical error statement.

TorchLean uses the same shifted weights in the forward and derivative paths. When the extreme input
is infinite, the forward path uses a zero shift so that it doesn't form $`\infty-\infty`, and the
derivative weights remain NaN in that case. Executable entry points also reject zero or non-finite
$`\beta`. The real identity explains the transformation, and the specification over $`\mathbb{R}`
fixes the intended function. Validation and backend tests check its executable form in the
selected format.

# Proof Dependencies and Executable Examples

Because the program, its mathematical interpretation, the checker and the theorem refer to the same
definitions in Lean, a schema change can expose a parser's missing cases, and changing an operation
can invalidate proofs that depend on its old equation. Applying a soundness theorem requires every
hypothesis in its statement, including those that connect the artifact to the intended model.

The named Lean output blocks give another check: the guide build reruns the broken mask and checks
the two bit patterns of `0.6`. Shell transcripts, such as the IBP workflow, and the Python examples
need separate execution, and prose claims need review. Executable documentation catches drift only
in the examples it actually runs.

The current verification commands are listed by:

```terminal
scripts/lake.sh exe verify -- list
```

The list includes certificate replay, TorchLean-to-IR bound propagation, ODE and PINN checks, a
VNN-COMP-style MNIST-FC run and the all-in-Lean Lyapunov workflow, and the full output names each
command's default artifact.

# References

Adversarial examples and the quantifier problem come from {Informal.citet szegedy2014}[]. Bound
propagation as used above, and its use during training, is developed in
{Informal.citet gowal2018}[]. The linear-relaxation family that tightens it is
{Informal.citet crown2018}[], {Informal.citet autolirpa2020}[], and
{Informal.citet betacrown2021}[], with the branch-and-bound search in {Informal.citet bunel2020}[].
The floating-point gap between a verifier's arithmetic and the network's is the subject of
{Informal.citet jiarinard2020}[], and the Rocq formalization we compare against throughout the
floating-point chapters is {Informal.citet flocq2011}[].

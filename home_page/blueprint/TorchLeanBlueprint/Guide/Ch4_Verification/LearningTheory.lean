import VersoManual
import FloatLib
import TorchLean.NN.LearningTheory.DifferentialPrivacy
import TorchLean.NN.Robustness.Empirical
import TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
import TorchLean.Verify.Robustness.LipschitzCertified
import TorchLean.Verify.Robustness.MLP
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
open FloatLib.Floats (ExecFloat)

-- Privacy lives under `TorchLean.LearningTheory`, and the robustness definitions and the theorems
-- that connect them under `TorchLean.Robustness`. Opening them here lets the displayed signatures
-- below read the way a caller would type them, inside Verso's narrow column.
open TorchLean
open Linear
open LearningTheory DifferentialPrivacy
open Dataset
open TorchLeanExamples.DeepDives.Stability.RidgeRegression1D
open Robustness
open IsCertifiedRobust IsAdversariallyRobust
open MeasureTheory

-- Several signatures below are wider than this file's 100-column limit, so their `leanOutput`
-- blocks ask for `whitespace := lax` and are wrapped in the source. The rendered page still shows
-- each message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: differential privacy, robustness, algorithmic stability and ridge regression. -/

#doc (Manual) "Learning Theory" =>
%%%
tag := "learning-theory"
%%%

Learning theory makes statements about algorithms over whole classes of inputs: a mechanism is
private for *every* pair of neighboring datasets, a classifier is robust for *every* perturbation
in a ball, and a learning algorithm is stable for *every* replacement of one training example.
TorchLean defines three such properties (differential privacy, adversarial robustness and
uniform algorithmic stability) and proves a stability bound for one-dimensional ridge regression,
together with theorems about its binary32 execution.

Each of these properties has an empirical counterpart that is easy to compute: a sampled
probability ratio, an attack that finds no adversarial example, a retraining experiment. These
diagnostics evaluate finitely many cases, while the definitions quantify over all of them. The
examples below put the two side by side, and the theorems state which hypotheses close the gap.

# Overview

The material is organized around five mathematical objects:

- *Randomized mechanisms*: maps from inputs to probability measures over outputs. Lean defines
  $`(\varepsilon,\delta)`-differential privacy and proves monotonicity in $`\delta` and
  $`\varepsilon` and closure under post-processing.
- *Robustness predicates*: tensor norms, perturbation balls, Lipschitz continuity, adversarial and
  certified robustness, with proved implications from a Lipschitz bound and a logit margin to
  certified robustness.
- *Algorithmic stability*: typed datasets, `replaceAt` and `removeAt`, learning maps and uniform
  replace-one stability.
- *Dynamical stability*: Lyapunov and asymptotic stability of an equilibrium of a discrete-time
  system (`System.IsLyapunovStable` and `System.IsAsymptoticallyStable` in
  {src "TorchLean/NN/Dynamics.lean"}[Dynamics]), and contraction (`Robustness.IsContractive`). The
  two stability predicates are definitions; no theorem uses them.
- *Ridge regression*: a replace-one stability theorem for the one-dimensional regularized ERM
  estimator over the reals, and a binary32 implementation with theorems relating it to the real
  fit.

These results don't share one proof method. Differential privacy is an inequality between
measures, robustness quantifies over a neighborhood of an input, algorithmic stability compares two
runs of a learning algorithm on neighboring datasets, and dynamical stability concerns a whole
trajectory. The ridge result is an algebraic proof with explicit constants that can be carried
into a numerical analysis.

# Differential Privacy

## Definition

The privacy definitions are in
{src "TorchLean/NN/LearningTheory/DifferentialPrivacy.lean"}[
TorchLean.NN.LearningTheory.DifferentialPrivacy API]. The main definition takes the adjacency
relation, the mechanism and both privacy parameters:

```lean (name := dpDef)
#check @DifferentialPrivacy
```

```leanOutput dpDef (whitespace := lax)
@DifferentialPrivacy : {α β : Type} →
  (α → α → Prop) →
    [inst : MeasurableSpace β] →
      Mechanism α β → ℝ → ENNReal → Prop
```

`α` is the input type (typically a dataset) and `β` the output type (typically a model or a
released statistic). The *adjacency* relation `α → α → Prop` says which pairs of inputs are
neighbors. It's a parameter because "differ in one record" and "differ in one person's whole
history" are different privacy claims about the same mechanism. `Mechanism α β` abbreviates
`α → ProbabilityMeasure β`, a randomized map. The last two arguments are the budget
$`\varepsilon` and the slack $`\delta`. The instance argument `[MeasurableSpace β]` equips the
output type with its measurable events, and the result is a `Prop`: a value of type
`Mechanism α β` carries no proof that it's private.

For every adjacent pair and every measurable event `S`, the predicate states the standard event
inequality

$$`\forall D\sim D',\;\forall S,\qquad
\Pr[M(D)\in S]\le e^\varepsilon \Pr[M(D')\in S]+\delta.`

Probabilities and the slack live in `ENNReal`, the extended nonnegative reals. Nonnegativity is
part of the type and addition and multiplication are monotone, so the closure proofs work with the
event inequality directly. Subtraction in `ENNReal` is truncated at zero, and the additive form
avoids it.

Three restrictions are left to the caller. The relation need not be symmetric: with a symmetric
adjacency the same inequality applies with the datasets exchanged, and otherwise the reverse
comparison needs its own adjacency premise. The predicate doesn't require $`\varepsilon\ge0` or
$`\delta<1`; the usual guarantee uses $`\varepsilon\ge0` and $`0\le\delta<1`, and `ENNReal` only
ensures $`\delta\ge0`.

The output of a mechanism is a `ProbabilityMeasure`, not a density or a sampler. One definition
therefore covers discrete mechanisms such as randomized response, continuous ones such as Laplace
or Gaussian noise, and whole randomized training procedures. It specifies what a privacy proof
must establish and says nothing about how the randomness is produced.

## Constant Mechanisms

A mechanism that ignores its input has the same output distribution on every pair of inputs, so it
is private with zero budget:

```lean
example {α β : Type} [MeasurableSpace β]
    (Adj : α → α → Prop) (μ : ProbabilityMeasure β) :
    DifferentialPrivacy (α := α) (β := β) Adj
      (fun _ => μ) 0 0 := by
  intro a a' _ S _
  simp
```

After `intro` the goal is $`\mu(S)\le e^0\cdot\mu(S)+0`, which `simp` closes with $`e^0=1`. Pure
differential privacy is the case $`\delta=0`.

## Monotonicity In The Budget

`mono_delta` says that a mechanism private for $`\delta_1` is private for every
$`\delta_2\ge\delta_1`, and `mono_eps` allows the same relaxation of $`\varepsilon`:

```lean (name := dpMono)
#check @mono_eps
```

```leanOutput dpMono (whitespace := lax)
@mono_eps : ∀ {α β : Type}
  {Adj : α → α → Prop} [inst : MeasurableSpace β]
  {M : Mechanism α β} {ε₁ ε₂ : ℝ} {δ : ENNReal},
  ε₁ ≤ ε₂ →
    DifferentialPrivacy Adj M ε₁ δ →
      DifferentialPrivacy Adj M ε₂ δ
```

Together the two lemmas make the predicate monotone in the pair $`(\varepsilon,\delta)`. For
`mono_eps`, monotonicity of $`\exp` increases the multiplier on the right-hand side, and
multiplying a nonnegative probability preserves the inequality; `gcongr` handles that comparison.
For example, a proof at $`(0.5,0)` gives one at $`(1,0)` from the real inequality $`0.5\le1`. The
theorem keeps the mechanism and adjacency fixed. It says nothing about the budget of two
successive releases, which is a statement about a joint output distribution (composition).

## Post-Processing

A fixed measurable function of the released output doesn't spend more privacy budget:

```lean (name := dpPost)
#check @postprocess
```

```leanOutput dpPost (whitespace := lax)
@postprocess : ∀ {α β γ : Type}
  {Adj : α → α → Prop} [inst : MeasurableSpace β]
  [inst_1 : MeasurableSpace γ] {M : Mechanism α β}
  {ε : ℝ} {δ : ENNReal} {f : β → γ},
  Measurable f → DifferentialPrivacy Adj M ε δ →
    DifferentialPrivacy Adj (M.postprocess f) ε δ
```

`f` may convert a private model into an exported representation or a report, provided it reads
only the released output and fixed public information. An evaluator that reads the private
dataset again is outside this theorem.

The proof is short. For a measurable output event `T`, the post-processed mechanism lands in `T`
exactly when the original mechanism lands in the measurable preimage $`f^{-1}(T)`, and the DP
inequality for that preimage gives

$$`\begin{aligned}
\Pr[f(M(D))\in T]
&=\Pr[M(D)\in f^{-1}(T)]\\
&\le e^\varepsilon\Pr[M(D')\in f^{-1}(T)]+\delta\\
&=e^\varepsilon\Pr[f(M(D'))\in T]+\delta.
\end{aligned}`

Measurability of `f` is what makes the preimage an event, and together with the original privacy
premise it's all the proof needs. A typical instance is a private weight vector followed by a
fixed prediction rule at a public input: `β` is the weight space, `γ` the prediction space, and
`f` performs inference. The event "the prediction is class 2" pulls back to the set of weights for
which inference returns class 2, whose probability is already controlled. We follow the event
formulation of {Informal.citet dwork2006}[].

## Sampling Versus Proof

A finite experiment can't establish the universally quantified privacy predicate. Consider the
Laplace mechanism on a counting query. Adjacent datasets differ in one record, so the count has
sensitivity $`\Delta=1`, and releasing the count plus $`\mathrm{Laplace}(0,\Delta/\varepsilon)`
noise is $`(\varepsilon,0)`-DP. With $`\varepsilon=0.5` the noise scale is $`2`. Take the true
counts $`10` and $`11` and the tail event $`S=\{\text{output}\ge 12\}`, where the inequality is
tight in the direction from the larger count to the smaller one. Two million samples per dataset
in PyTorch {Informal.citep pytorch2019}[]:

```
# One Laplace tail event, in both directions of adjacency.
import torch, math
torch.manual_seed(0)
lap = torch.distributions.Laplace(torch.tensor(0.), torch.tensor(2.))
zD  = 10. + lap.sample((2_000_000,))
zDp = 11. + lap.sample((2_000_000,))
pD  = (zD  >= 12.).float().mean().item()
pDp = (zDp >= 12.).float().mean().item()
print(f"P[M(D)>=12]  emp {pD:.5f}  exact {0.5 * math.exp(-1):.5f}")
print(f"P[M(D')>=12] emp {pDp:.5f}  exact {0.5 * math.exp(-0.5):.5f}")
print(f"ratio D/D'   {pD / pDp:.5f}")
print(f"ratio D'/D   {pDp / pD:.5f}")
print(f"e^eps        {math.exp(0.5):.5f}")
```

```
P[M(D)>=12]  emp 0.18385  exact 0.18394
P[M(D')>=12] emp 0.30330  exact 0.30327
ratio D/D'   0.60618
ratio D'/D   1.64968
e^eps        1.64872
```

The exact tail probabilities are $`\tfrac12 e^{-1}` and $`\tfrac12 e^{-1/2}`, with ratio exactly
$`e^{1/2}`, so this event attains the bound. The empirical ratio $`1.64968` exceeds
$`e^{0.5}=1.64872` by about six parts in ten thousand, purely from sampling error. More samples
improve the estimate for this one event, but no number of samples covers every measurable event
and every neighboring pair, and rare events are the hardest to estimate because few samples land
in them.

## What Is Not Formalized

The source supplies the semantic target and the closure laws. It doesn't contain a privacy
accountant, a calibration theorem for the Laplace or Gaussian mechanism, a composition theorem, or
an end-to-end theorem for a training command. Between these definitions and a DP-SGD claim lie
subsampling with its amplification argument, per-example gradient clipping with a sensitivity
bound, noise calibrated to that sensitivity, and composition accounting across steps, each a
separate implementation and proof obligation.

# Robustness

Robustness is split across two files:

- {src "TorchLean/NN/Robustness.lean"}[Robustness] defines the mathematical predicates for any
  scalar type.
- {src "TorchLean/NN/Robustness/Empirical.lean"}[Robustness.Empirical] defines executable `Float`
  diagnostics.

The specification side defines `distance`, closed balls, global Lipschitz continuity, adversarial
robustness at a point, certified robustness of classifiers, contraction, and a local sensitivity
ratio, with the $`\ell^\infty` norm given by `Tensor.maxAbs`. A local robustness predicate has the
form

$$`\operatorname{Robust}(f,x,y,\varepsilon)
\Longleftrightarrow
\forall x',\;\|x'-x\|_\infty\le \varepsilon
\Rightarrow
\operatorname*{argmax} f(x')=y,`

the perturbation model studied by {Informal.citet szegedy2014}[]: every input in the ball keeps the
label.

The predicates take the input and output norms as separate arguments, each a function on the shape
it measures, so every step of an argument records its metric. A Lipschitz bound proved in
$`\ell^2` can feed a margin argument in $`\ell^\infty` once a norm-comparison theorem connects
them. `IsCertifiedRobust.of_lipschitz` keeps the input norm `normIn` general and fixes the output
norm needed to compare logits.

## Tensor Norms And Perturbation Balls

The executable side is ordinary code. The calculation below applies a two-by-two linear map to two
directions and compares their gains in two norms:

```lean
def lipW : Tensor Float [2, 2] :=
  [[3, 1],
   [0, 2]]

def lipLayer : Linear Float 2 2 :=
  { weight := lipW, bias := [0, 0] }

def lipMap (x : Tensor Float [2]) : Tensor Float [2] :=
  forward lipLayer x

def lipX : Tensor Float [2] := [1, 1]
def lipY : Tensor Float [2] := [0, 1]

-- The top right singular direction of `lipW`, to
-- seven digits. It is where the L2 gain is largest.
def lipTop : Tensor Float [2] :=
  [0.8816746, 0.4718579]

def lipZero : Tensor Float [2] := [0, 0]
```

```lean (name := robNorms)
#eval lipMap lipX
#eval Tensor.maxAbs (lipMap lipX)
#eval Tensor.l2Norm (lipMap lipX)
#eval Tensor.dist lipX lipY
#eval decide (Tensor.maxAbsDiff lipX lipY ≤ 0.5)
```

```leanOutput robNorms
[4.000000, 2.000000]
```

```leanOutput robNorms
4.000000
```

```leanOutput robNorms
4.472136
```

```leanOutput robNorms
1.000000
```

```leanOutput robNorms
false
```

$`W(1,1)^\top=(4,2)^\top`, with $`\ell^\infty` norm $`4` and $`\ell^2` norm
$`\sqrt{20}\approx4.4721360`. The inputs $`(1,1)` and $`(0,1)` differ only in the first
coordinate, so their distance is $`1` in every $`\ell^p`, and $`(0,1)` lies outside the
$`\ell^\infty` ball of radius $`0.5` around $`(1,1)`. The norm and radius of such a ball test
must be the ones the robustness theorem uses. PyTorch gives the same values:

```
W = torch.tensor([[3., 1.], [0., 2.]])
x = torch.tensor([1., 1.])
print("f(x)      ", (W @ x).tolist())
print(f"linf f(x)  {torch.linalg.vector_norm(W @ x, float('inf')).item():.6f}")
print(f"l2   f(x)  {torch.linalg.vector_norm(W @ x).item():.6f}")
```

```
f(x)       [4.0, 2.0]
linf f(x)  4.000000
l2   f(x)  4.472136
```

A radius means nothing without its norm. Around $`(1,1)` the $`\ell^\infty` ball of radius
$`0.5` lets each coordinate move independently by $`0.5`; its corner $`(1.5,1.5)` is at Euclidean
distance $`\sqrt{0.5}` from the center and so outside the Euclidean ball of the same radius. When
a model normalizes its input before inference, the tensor in the theorem is the normalized input,
and a radius in normalized coordinates has to be converted before it describes a perturbation of
raw pixels or physical measurements.

## Empirical Lipschitz Ratios

`maxL2LipschitzRatio` returns the largest $`\ell^2` gain over a finite array of input pairs. The
observed gain depends on the sampled direction, even for this linear map:

```lean (name := robRatio)
-- Each singleton array measures one direction.
#eval maxL2LipschitzRatio lipMap #[(lipX, lipY)]
#eval maxL2LipschitzRatio lipMap #[(lipTop, lipZero)]
```

```leanOutput robRatio
Except.ok 3.000000
```

```leanOutput robRatio
Except.ok 3.256617
```

The first pair measures the gain on $`(1,0)^\top`, which is $`\|(3,0)^\top\|_2=3`. The second
approximates the top singular direction, and the spectral norm is
$`\sigma_{\max}(W)=\sqrt{7+\sqrt{13}}\approx3.2566165`. In exact arithmetic, ratios at distinct
points are lower bounds on the least Lipschitz constant. Here the direction and the arithmetic are
rounded, so the diagnostic approximates such a lower bound without proving one. `Except.ok` only
says that the array was nonempty, every distance was finite and at least one pair had a positive
input distance.

```
print(f"spectral norm {torch.linalg.matrix_norm(W, 2).item():.6f}")
print(f"frobenius     {torch.linalg.matrix_norm(W, 'fro').item():.6f}")
```

```
spectral norm 3.256617
frobenius     3.741657
```

The three numbers are ordered:

$$`\underbrace{3}_{\text{sampled pair}}
\;\le\;
\underbrace{\sqrt{7+\sqrt{13}}}_{\sigma_{\max}(W),\ \text{least Lipschitz constant}}
\;\le\;
\underbrace{\sqrt{14}}_{\|W\|_F,\ \text{Frobenius bound}}.`

A robustness argument would ideally use the middle number, but `Linear.dist_forward_le` in
{src "TorchLean/Verify/Robustness/MLP.lean"}[Verify.Robustness.MLP] proves the one on the right,
bounding the operator norm by the Frobenius norm. For an arbitrary displacement $`v`, each output
coordinate is a row dot product, Cauchy–Schwarz bounds its square, and summing over rows gives
$`\|Wv\|_2^2\le\|W\|_F^2\|v\|_2^2`; the bias cancels when two outputs are subtracted. This covers
every direction, including those absent from any sample, without computing singular values. On
this matrix it's loose by about $`15\%`, and in general by up to a factor of $`\sqrt{\min(m,n)}`.
A certificate that needs the spectral constant needs another theorem, not another diagnostic.

The spec-level `sensitivity` measures one direction:

```lean (name := robSens)
-- Perturb only the first input coordinate.
#eval sensitivity (α := Float) lipMap Tensor.l2Norm
  Tensor.l2Norm lipX ([0.001, 0] : Tensor Float [2])
```

```leanOutput robSens
3.000000
```

It computes $`\|f(x+p)-f(x)\|_2/\|p\|_2`. For a linear map and a fixed nonzero direction the exact
ratio doesn't depend on the step size. For a nonlinear network it varies with the point and the
step, and in either case floating-point subtraction of nearby outputs can lose precision.

## From Lipschitz Bounds To Certified Robustness

{src "TorchLean/Verify/Robustness/LipschitzCertified.lean"}[LipschitzCertified] proves the
implications that turn a Lipschitz bound into a robustness certificate. A Lipschitz bound first
becomes an output-perturbation bound:

```lean (name := lipThm)
#check @IsAdversariallyRobust.of_lipschitz
```

```leanOutput lipThm (whitespace := lax)
@IsAdversariallyRobust.of_lipschitz : ∀ {s₁ s₂ : Shape}
  {f : Tensor ℝ s₁ → Tensor ℝ s₂}
  {norm₁ : Tensor ℝ s₁ → ℝ} {norm₂ : Tensor ℝ s₂ → ℝ} {L : ℝ},
  0 ≤ L →
    IsLipschitzContinuous f norm₁ norm₂ L →
      ∀ (x₀ : Tensor ℝ s₁) (ε : ℝ),
        IsAdversariallyRobust f norm₁ norm₂ x₀ ε (L * ε)
```

The output radius is $`L\varepsilon`, with no hypothesis on $`\varepsilon`. Preserving a label
needs one more quantity, the margin by which the winning logit leads:

```lean (name := marginDef)
#check @HasLogitMargin
```

```leanOutput marginDef
@HasLogitMargin : {n : ℕ} → Tensor ℝ [n] → Fin n → ℝ → Prop
```

`HasLogitMargin y c m` says that class `c` beats every competitor by at least `m`. Combining the
two gives the classical margin-over-Lipschitz certificate:

```lean (name := certThm)
#check @IsCertifiedRobust.of_lipschitz
```

```leanOutput certThm (whitespace := lax)
@IsCertifiedRobust.of_lipschitz :
  ∀ {s₁ : Shape} {n : ℕ} {f : Tensor ℝ s₁ → Tensor ℝ [n]}
  {normIn : Tensor ℝ s₁ → ℝ} {L : ℝ},
  0 ≤ L →
    IsLipschitzContinuous f normIn Tensor.maxAbs L →
      ∀ {x₀ : Tensor ℝ s₁} {ε m : ℝ} {c : Fin n},
        0 ≤ ε →
          HasLogitMargin (f x₀) c m →
            2 * (L * ε) < m →
              IsCertifiedRobust
                (fun x => argmaxClassifier (f x))
                normIn x₀ ε
```

The side condition is $`2L\varepsilon<m`: the winning logit can fall by $`L\varepsilon` while a
competitor rises by $`L\varepsilon`, so the gap closes at twice the drift. For $`L>0` this is
$`\varepsilon<m/(2L)`, so the certified radius scales with $`1/L`. Using $`\|W\|_F` instead of
$`\sigma_{\max}(W)` for the matrix above shrinks the radius by the factor
$`\sigma_{\max}(W)/\|W\|_F\approx0.87`.

The output norm is fixed to $`\ell^\infty` because the margin argument compares individual logits,
and the sup norm is the one that controls individual coordinates. The input norm `normIn` is free.
An $`\ell^2` Lipschitz bound can be converted with `IsLipschitzContinuous.linf_of_l2` in the same
file.

The strict inequality rules out ties: with a positive gap remaining, every competitor is strictly
below `c` throughout the ball, and the classifier's tie-breaking convention never matters.
`IsCertifiedRobust` compares the prediction throughout the ball with the prediction at its center,
not with a ground-truth label. Robust accuracy additionally needs the fact that the center's
predicted class is the intended label.

## A Margin Certificate

Take the logits $`(2,0)`, with margin $`2`, and the identity map as the classifier's last stage,
so $`L=1`:

```lean
-- Discharge the margin and radius conditions for the
-- two-logit identity map.
def marginLogits : Tensor ℝ [2] := [2, 0]

example : IsCertifiedRobust (α := ℝ)
    (classifier := fun y : Tensor ℝ [2] =>
      argmaxClassifier (n := 2) y)
    (norm := Tensor.maxAbs (α := ℝ))
    marginLogits 0.4 := by
  have hLip :
      IsLipschitzContinuous (α := ℝ)
        (fun y : Tensor ℝ [2] => y)
        (Tensor.maxAbs (α := ℝ))
        (Tensor.maxAbs (α := ℝ)) 1 := by
    intro x y
    simp
  have hMargin :
      HasLogitMargin marginLogits ⟨0, by decide⟩ 2 := by
    intro k hk
    fin_cases k
    · exact absurd rfl hk
    · norm_num [marginLogits]
  exact
    IsCertifiedRobust.of_lipschitz
      (L := 1) zero_le_one hLip (by norm_num)
      hMargin (by norm_num)
```

`HasLogitMargin` quantifies over competitors, so `fin_cases k` splits on the class index. The
winning class is excluded by the hypothesis `k ≠ c`, and the remaining obligation is
$`0\le 2-2`, which `norm_num` closes after unfolding the literal. That works because
`getScalar_ofList` is a simp lemma, so a rank-one tensor literal reduces to list lookup.

The two final `by norm_num` arguments are $`0\le 0.4` and $`2\cdot(1\cdot 0.4)=0.8<2`. Within
radius $`0.4` in $`\ell^\infty` each logit moves by at most $`0.4`, so the gap shrinks from $`2`
to at least $`1.2`. At $`\varepsilon=1.2` the same call fails, because $`2.4` isn't below $`2`.
A failed sufficient condition doesn't by itself give an adversarial example, but here one is easy
to exhibit: $`(0.8,1.2)` is within radius $`1.2` of $`(2,0)` and class 1 wins. In a full model,
the Lipschitz bound of the earlier layers converts an input radius into this bound on logit
movement.

## Lipschitz Bounds For MLPs

{src "TorchLean/Verify/Robustness/MLP.lean"}[Verify.Robustness.MLP] composes the layer bounds into
a bound for a two-layer ReLU network:

```lean (name := mlpThm)
-- The constant is the product of the two Frobenius norms.
#check @MLP.forward_lipschitz
```

```leanOutput mlpThm (whitespace := lax)
@MLP.forward_lipschitz :
  ∀ {inDim hidDim outDim : ℕ}
  (l1 : Linear ℝ inDim hidDim)
  (l2 : Linear ℝ hidDim outDim),
  IsLipschitzContinuous
    (fun x => MLP.forward l1 l2 x)
    (fun x => ‖x‖)
    (fun x => ‖x‖)
    (‖l2.weight‖ * ‖l1.weight‖)
```

The constant is the bound of `MLP.forward_dist_le` in the same file. A certificate can evaluate
$`L` and check the margin condition $`2(L\varepsilon)<m` of `IsCertifiedRobust.of_l2_lipschitz`,
the margin lemma for the Euclidean output norm, whose only hypothesis on $`L` is $`L\ge0`. For the
ReLU the proof uses `Tensor.dist_relu_le`: ReLU is 1-Lipschitz in $`\ell^2`, so the activation
adds no looseness. The slack comes from bounding each linear layer by its Frobenius norm and from
multiplying layer constants whose maximizing directions need not align.

Both norm arguments are `fun x => ‖x‖`, Mathlib's Euclidean norm on real tensors from
{src "TorchLean/Tensor/Euclidean.lean"}[Euclidean], so Mathlib's lemmas about norms and distances
apply to the bound. The computed ordering $`3.000000\le 3.256617\le 3.741657` above is the reason
an observed ratio can't stand in for the upper bound a certificate needs.

# Algorithmic Stability

## Datasets

In the {src "TorchLean/NN/LearningTheory/Stability.lean"}[algorithmic stability API] a dataset of
size `n` is a `TorchLean.Tensor Z [n]`, so the sample size is part of the type. On top of this
representation the module defines coordinate access, `replaceAt` and `removeAt`, deterministic
learning maps `Dataset n Z → H`, real-valued losses, empirical error, i.i.d. sampling of datasets
(`iid`), and uniform replace-one stability (`UniformStableReplace`).

Replacement preserves the size and removal reduces it:

```lean
def dataset3 : Dataset 3 Nat :=
  Tensor.ofFn (fun i => i.val + 10)

def dataset3Replaced : Dataset 3 Nat :=
  replaceAt dataset3 ⟨1, by decide⟩ 99

def dataset3Dropped : Dataset 2 Nat :=
  removeAt (n := 2) dataset3 ⟨1, by decide⟩
```

```lean (name := dsRun)
#eval dataset3
#eval dataset3Replaced
#eval dataset3Dropped
```

```leanOutput dsRun
[10, 11, 12]
```

```leanOutput dsRun
[10, 99, 12]
```

```leanOutput dsRun
[10, 12]
```

`removeAt` takes a dataset of size `n + 1` and returns one of size `n`. The index has type
`Fin 3`, so it carries a proof that it's less than three, and an out-of-range index fails during
elaboration:

```lean +error (name := dsBad)
-- A three-element dataset ends at index two.
def datasetBad : Dataset 3 Nat :=
  replaceAt dataset3 ⟨3, by decide⟩ 99
```

```leanOutput dsBad
Tactic `decide` proved that the proposition
  3 < 3
is false
```

Lookup after removal is a reindexing by `Fin.succAbove`: after removing index one, the new index
one refers to the old index two.

```lean
example (S : Dataset 3 Nat) :
    (removeAt (n := 2) S ⟨1, by decide⟩).getScalar
        ⟨1, by decide⟩
      = S.getScalar ⟨2, by decide⟩ := by
  exact getScalar_removeAt S ⟨1, by decide⟩ ⟨1, by decide⟩
```

Empirical error is the mean loss, with the $`1/n` normalization in its definition, so downstream
constants can't silently absorb a factor of the sample size. With the loss that returns the
example itself and the dataset $`(0,1,2)`, the mean is $`1`:

```lean
-- (0 + 1 + 2) / 3.
example :
    empiricalError (n := 3) (H := ℝ) (Z := ℝ)
        (fun _ z => z) 0
        (Tensor.ofFn (fun i => (i.val : ℝ)))
      = 1 := by
  simp only [empiricalError, Fin.sum_univ_three,
    Tensor.getScalar_ofFn]
  norm_num
```

## Uniform Replace-One Stability

```lean (name := stabDef)
#check @UniformStableReplace
```

```leanOutput stabDef (whitespace := lax)
@UniformStableReplace : {Z H : Type} → {n : ℕ} →
  LearningMap n Z H → Loss H Z → ℝ → Prop
```

The definition unfolds to the standard uniform stability inequality

$$`\forall S,S^{(i)},z,\qquad
|\ell(A(S),z)-\ell(A(S^{(i)}),z)|\le \beta,`

over all datasets, all replaced indices and all test points, as in {Informal.citet bousquet2002}[].
The test point `z` and the replacement example `z'` have different roles. The learner is retrained
on `replaceAt S i z'`, and both resulting hypotheses are evaluated on the same `z`; changing the
test point at the same time would mix the sensitivity of the learner with the variation of the
loss across examples. Uniformity means the bound holds for every `z`, including points that never
appear in training, and no sampling distribution enters this pointwise definition. `replaceAt` is
`Function.update` on the coordinates, which needs decidable equality only of the index type
`Fin n`, so `UniformStableReplace` carries no extra hypothesis on `Z`.

# Ridge Regression

## The Stability Theorem

{src "TorchLeanExamples/DeepDives/Stability/RidgeRegression1D.lean"}[
TorchLeanExamples.DeepDives.Stability.RidgeRegression1D API] proves a replace-one uniform stability
bound for one-dimensional ridge regression with squared loss and bounded examples. The argument is
the classical one for strongly convex ERM, in a setting small enough to read end to end:

1. Each example is a pair $`(x,y)` with $`\lvert x\rvert\le X` and $`\lvert y\rvert\le Y`,
   carried as a subtype so the bounds travel with the data.
2. The fit has the closed form $`\hat w(S) = \frac{\sum_i x_i y_i}{\sum_i x_i^2 + \lambda N}`.
3. Replacing one example changes the numerator by at most $`2XY` and the denominator by at most
   $`2X^2`.
4. Those two bounds combine into a bound on $`|\hat w(S)-\hat w(S')|`, using
   $`\sum_i x_i^2+\lambda N\ge\lambda N` to control the reciprocal.
5. A difference of squares converts the bound on the change in the weight into a bound on the
   change in the loss.

```lean (name := ridgeThm)
-- The bounded-example type carries the data restrictions
-- used in this constant.
#check @uniformStableReplace_estimator
```

```leanOutput ridgeThm (whitespace := lax)
@uniformStableReplace_estimator :
  ∀ {n : ℕ} {X Y lam : ℝ},
  0 < lam →
    UniformStableReplace (fun S => estimator lam S)
      (fun w z => sqLoss w z)
      (4 * X ^ 2 * Y ^ 2 * (lam + X ^ 2) ^ 2 /
        (lam ^ 3 * sampleSize))
```

The only explicit premise is `0 < lam`. The data restrictions are in the type `BoundedExample X Y`
of every training, replacement and test example, whose values carry both coordinates and proofs of
their bounds. The dataset has size `n + 1`, so it is nonempty by construction, and the denominator
is positive because the sum of squares is nonnegative and $`\lambda(n+1)>0`. For an unbounded test
point the uniform squared-loss constant would not hold.

The denominator fixes how the regularization is normalized. The fit is the stationary point of
$`N^{-1}\sum_i(wx_i-y_i)^2+\lambda w^2`, and multiplying the stationarity equation by $`N`
produces the term $`\lambda N`. With an unnormalized data-fit sum and the same penalty
coefficient, the denominator would contain $`\lambda` instead, so the training objective has to
match before the theorem's regularization parameter can be substituted.

With $`N=n+1`, the constant is

$$`\beta
=\frac{4X^2Y^2(\lambda+X^2)^2}{\lambda^3N}.`

The $`1/N` comes from the ridge denominator: adding $`\lambda N` to a sum of squares means one
example moves the fit by $`O(1/N)`. The $`\lambda^{-3}` reflects bounding both the fitted weight and
the change in its reciprocal denominator. The constant is explicit and valid, and we make no claim
that it's optimal. At $`X=Y=\lambda=1` and $`N=16` it equals $`1`:

```lean
-- Sixteen examples and unit bounds.
example :
    UniformStableReplace (Z := BoundedExample 1 1) (H := ℝ)
      (A := fun S =>
        estimator (n := 15) (X := 1) (Y := 1) 1 S)
      (ℓ := fun w z => sqLoss (X := 1) (Y := 1) w z)
      (β := 1) := by
  have h :=
    uniformStableReplace_estimator
      (n := 15) (X := 1) (Y := 1) (lam := 1) one_pos
  norm_num [sampleSize] at h
  exact h
```

A private lemma in the same file proves $`|\hat w x-y|\le Y(\lambda+X^2)/\lambda`, which is $`2`
at these constants, so the squared loss never exceeds $`4` and any two losses differ by at most
$`4`. Since $`\beta=16/N` here, the theorem improves on this trivial bound once $`N>4`; at $`N=2`
it gives $`8`, which says nothing new. A smaller general constant would need a sharper proof.

For two fits $`w,w'` evaluated at the same $`(x,y)`, the loss difference factors as

$$`(wx-y)^2-(w'x-y)^2=(w-w')x\bigl((wx-y)+(w'x-y)\bigr).`

The bound on the change in the fit controls the first factor, the subtype controls $`|x|`, and the
residual bound controls the last factor. For a larger model, a bound on parameter movement would
need an analogous argument for its network and loss; small parameter movement is not by itself
the uniform stability predicate.

## Ridge Regression In Binary32

The same file evaluates the estimator in binary32 with FloatLib. `fit` adds with `Fin.foldl`, so
the summation order is fixed, and every multiplication, addition and division rounds in the
chosen format. The bundled dataset is $`x=(1,3)`, $`y=(2,4)`, with $`\lambda=1` and $`N=2`:

```lean (name := ridgeExec)
-- The decimal rendering and the binary32 bit pattern of
-- the fit.
#eval
  (ExecFloat.Binary.toFloat32
    Sample.wHat).toFloat
#eval ExecFloat.Binary.toBits32
  Sample.wHat
```

```leanOutput ridgeExec
1.166667
```

```leanOutput ridgeExec
1066751317
```

By hand, $`\sum x_iy_i=14`, $`\sum x_i^2=10`, the denominator is $`10+1\cdot2=12`, and
$`14/12=1.1\overline{6}`. PyTorch in float32 gives the same bit pattern:

```
xs = torch.tensor([1., 3.]); ys = torch.tensor([2., 4.])
w = (xs @ ys) / (xs @ xs + 1.0 * 2.0)
print(w.item(), w.view(torch.int32).item())
```

```
1.1666666269302368 1066751317
```

`1066751317` is `0x3F955555`. Every intermediate ($`14`, $`10`, $`12`) is exactly representable in
binary32, so the only rounding is the final division, and both implementations round it to
nearest with ties to even {Informal.citep goldberg1991}[]. With inexact intermediates the two
implementations would agree only if they also agreed on the order of operations and the
intermediate precision, and the executable model lets us check that agreement instead of assuming
it {Informal.citep flocq2011}[].

The first theorem about the executable fit identifies its real value:

```lean (name := ridgeBridge)
-- The expression and the direct fit perform the same
-- ordered binary32 operations. Finite evaluation is
-- assumed.
#check @toReal_fit
```

```leanOutput ridgeBridge (whitespace := lax)
@toReal_fit : ∀ {n : ℕ}
  {format : FloatLib.Floats.Formats.BinaryInterchange.FloatFormat}
  {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} {code : Type}
  [inst : ExecFloat.ModelCodec plan (FloatLib.Floats.Formats.BinaryInterchange.Model format) code]
  (lam : ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan))
  (S :
    Dataset (n + 1)
      (ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan) ×
        ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan)))
  {d : FloatLib.Numerics.Dyadic},
  IEEE754.Expr.FiniteEval (fun x => 0) (fitExpr lam S) d →
    autoParam (format.isIEEE = true) toReal_fit._auto_1 →
      (fit lam S).toModel.toReal = fitEvalReal lam S
```

The theorem holds in every configured IEEE binary format and for every dataset. `eval_fitExpr`
shows that evaluating the expression `fitExpr` gives exactly `fit`, with the same left-to-right
additions, multiplications and final division, so no associativity law for floating-point
addition is needed. *If* the expression evaluates without overflow or NaN (the `FiniteEval`
premise, whose `d` records the dyadic result), the real value of the fit equals `fitEvalReal`,
the round-after-each-operation semantics of `fitExpr`. The right-hand side is a rounded
computation, not the exact real ridge quotient.

The distance to the exact quotient is the subject of `abs_toReal_fit_sub_fit_le`. Under the same
finiteness premise, the hypothesis that every divisor exceeds its error bound, and exact
conversion of the count $`n+1`, it bounds the distance between the real value of the binary32 fit
and the real fit of the decoded data by `IEEE754.Expr.errorBound` of `fitExpr`, and
`errorBound_ridgeExpr_le` bounds that quantity in closed form in terms of the unit roundoff, the
underflow error, $`n` and the data.

These are statements about one execution. No theorem transfers the real stability constant to
the binary32 estimator. Such a transfer would combine the fit error bound for *both* neighboring
datasets, since both fits appear in the loss difference, with a bound on how the loss responds to
an error in the fit.

# Specifications And Diagnostics

Every result on this page keeps the specification separate from the executable diagnostic and
connects them only through a theorem with stated hypotheses. For robustness the predicates are in
`TorchLean.NN.Robustness`, the diagnostics in `TorchLean.NN.Robustness.Empirical`, and the proofs
that join them in the `Verify.Robustness` modules. For ridge regression,
`uniformStableReplace_estimator` proves stability over the reals, and the binary32 theorems
relate one execution to its real counterpart without transferring the stability bound.

A learning-theory claim has four parts:

```
object       : mechanism, classifier, algorithm, dataset, trajectory, or estimator
property     : privacy, robustness, stability, convergence, or bounded residual
evidence     : theorem, checker, runtime diagnostic, or imported artifact
boundary     : real semantics, finite binary32 refinement, or external producer assumption
```

They separate a theorem from runtime evidence about the same object:

- A script that uses a DP library hasn't proved privacy. The formal claim defines a mechanism and
  proves the event inequality, or imports a checked theorem.
- An attack that finds no adversarial example is runtime evidence unless it implies
  `IsCertifiedRobust`. Exact sampled ratios are lower bounds on the least Lipschitz constant, and a
  floating-point diagnostic also has to account for its own rounding error.
- A model that seems stable when retrained is evidence for a replace-one stability predicate over
  `Dataset n Z`, whose constant has to be read at the actual sample size.
- A dynamical system that stays bounded in simulation is evidence on the inputs tried. The formal
  predicates are Lyapunov and asymptotic stability of an equilibrium.
- A theorem over the reals about code that runs in float32 needs a FloatLib bridge with its
  finiteness hypotheses spelled out.

The outer quantifiers differ even when the proofs share a norm estimate. A robustness application
needs a bound on output change and a margin at a particular input; a stability application needs a
comparison of two trained hypotheses under a common test loss; a recurrent controller needs a
statement about its state evolution under admissible inputs. Writing the desired conclusion first
shows whether a proposed theorem is about the right object, and whether a runtime report measured
anything the theorem uses.

# Limitations

- *Privacy*: no accountant, no calibration theorem for the Laplace or Gaussian mechanism, and no
  composition theorem, so no path from these definitions to a DP-SGD claim.
- *Robustness constants*: `MLP.forward_dist_le` uses the product of the layerwise Frobenius norms.
  It's an explicit upper bound for a radius calculation; a sharper spectral bound needs another
  theorem.
- *Algorithmic stability*: the only proved bound is for the closed-form one-dimensional ridge
  estimator. An iterative solver, a minibatch trainer or an early-stopped run needs its own
  argument, and the generalization consequence of stability isn't formalized.
- *Dynamical stability*: no theorem uses the Lyapunov and asymptotic stability predicates.
- *Numerics*: the binary32 ridge fit has a forward error bound, but no theorem connects it to the
  real stability constant.

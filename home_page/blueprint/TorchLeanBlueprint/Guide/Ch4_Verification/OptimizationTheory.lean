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
import TorchLean.NN.Optimizer.AdamW
import TorchLean.NN.Optimizer.TensorOptimizer
import TorchLean.NN.Optimizer.GD
import TorchLean.NN.Optimizer.GD.Convergence
import TorchLean.NN.Optimizer.GD.StrongConvexity
import TorchLeanExamples.DeepDives.Muon
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

open TorchLean
open TorchLean.optim.TensorOptimizer
open TorchLean.optim.Muon NewtonSchulz QR
open TorchLean.optim.GD FirstOrderStrongConvex

-- `lax` whitespace on the expected-output blocks lets a long printed signature be
-- rewrapped to fit this file's line budget without changing what is being asserted.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: optimizer update equations, their algebraic laws, and convergence of gradient
descent under smoothness and strong convexity. -/

#doc (Manual) "Optimization Theory" =>
%%%
tag := "optimization-theory"
%%%

Training a model means iterating an update map on its parameters. Whether the iteration converges
depends on the objective (its convexity and smoothness), on the update rule and on the step size,
and a convergence theorem has to state all three. We study the first-order optimizers implemented
in TorchLean (SGD, momentum, Adam and AdamW, Muon and GaLore-style projected updates), the
algebraic laws relating them, the quasi-Newton method L-BFGS, and the convergence of gradient
descent under strong monotonicity and Lipschitz continuity of the gradient, with the bridge from
strong convexity of the objective.

# Overview

The results separate three layers:

- *Runtime update*: the executable operation that writes new parameter tensors, such as one SGD,
  momentum or Adam step.
- *Ideal update*: the mathematical map the runtime update is meant to compute, for example
  $`x\mapsto x-\eta g(x)`.
- *Convergence theorem*: a conditional statement that iterating the ideal map makes progress,
  under hypotheses such as strong monotonicity, Lipschitz continuity and a bound on the step size.

A decreasing loss curve describes one run. A contraction theorem compares the update at arbitrary
pairs of states, which is information a single curve doesn't contain.

# First-Order Optimizers

## Three Steps With A Constant Gradient

Start a single parameter at $`1`, supply the constant gradient $`1` at every step, and use the
learning rate $`0.1`. SGD subtracts the same amount each time, while momentum and Adam carry state
from one step to the next. Holding the gradient fixed isolates the effect of that state and of
weight decay over three steps:

```lean (name := otRuns)
-- Three identical gradients through each optimizer, with
-- its state carried along.
def otParams : Tensor Float [1] := [1.0]

def otGrad : Tensor Float [1] := [1.0]

/-- Three steps of `opt` from `otParams`, handing the same
gradient to the optimizer every time. -/
def otRun (opt : optim.TensorOptimizer Float) :
    Tensor Float [1] :=
  (optim.TensorOptimizer.runSteps opt
      { state := opt.init otParams,
        parameters := otParams }
      #[otGrad, otGrad, otGrad]).parameters

#eval otRun (optim.TensorOptimizer.sgd { lr := 0.1 })

#eval otRun (optim.TensorOptimizer.sgd
  { lr := 0.1, momentum := some 0.9 })

#eval otRun (optim.TensorOptimizer.adam
  { lr := 0.1, betas := (0.9, 0.999), eps := 1e-8 })

#eval otRun (optim.TensorOptimizer.adamW
  { lr := 0.1, weightDecay := 0.0, betas := (0.9, 0.999),
    eps := 1e-8 })

#eval otRun (optim.TensorOptimizer.adamW
  { lr := 0.1, weightDecay := 0.5, betas := (0.9, 0.999),
    eps := 1e-8 })

#eval otRun (optim.TensorOptimizer.adam
  { lr := 0.1, betas := (0.9, 0.999), eps := 1e-8,
    coupledWeightDecay := some 0.5 })
```

```leanOutput otRuns (whitespace := lax)
[0.700000]
```

```leanOutput otRuns (whitespace := lax)
[0.439000]
```

```leanOutput otRuns (whitespace := lax)
[0.700000]
```

```leanOutput otRuns (whitespace := lax)
[0.700000]
```

```leanOutput otRuns (whitespace := lax)
[0.572125]
```

```leanOutput otRuns (whitespace := lax)
[0.700382]
```

Each number can be checked by hand. SGD subtracts $`0.1` three times, giving $`0.7`. Momentum
accumulates the buffer $`1`, $`1.9`, $`2.71`, and subtracting $`0.1` times each from $`1` gives
$`0.439`. Adam divides the gradient by the square root of its bias-corrected second moment plus
epsilon; with a constant gradient each step is close to $`0.1`, and the result rounds to $`0.7` at
six decimals. AdamW at zero weight decay repeats the Adam run. At weight decay $`0.5` it also
subtracts $`\eta\lambda p` from the parameter, which, ignoring epsilon, gives the recurrence
$`p_{t+1}=0.95p_t-0.1` with values $`0.85`, $`0.7075`, $`0.572125`. The decay acts on the current
parameter at each step; it isn't a fixed subtraction of $`0.05`. The last run is Adam with
coupled weight decay $`0.5` (the option `coupledWeightDecay` of `optim.Adam.Options`, which
`optim.TensorOptimizer.adam` applies with `optim.TensorOptimizer.withWeightDecay`): each step reads
the gradient $`g+\lambda p` instead of $`g`, so the decay passes through the moment estimates and
is divided by the adaptive denominator, and the parameter barely moves from the Adam run.

Because of the buffers, the parameter alone isn't enough to resume these runs. At the third
momentum step the update uses the accumulated $`2.71` although the gradient is still $`1`, and
restarting momentum from a zero buffer at the same parameter would subtract $`0.1` instead. Adam
carries two moment buffers and a step count, since bias correction depends on how many updates the
buffers have seen. `otRun` passes the whole `state` forward.

## Comparison With PyTorch

We recorded the same runs in PyTorch {Informal.citep pytorch2019}[] in double precision, which
matches Lean's `Float`:

```
SGD                     [0.7000000000000001]
SGD momentum 0.9        [0.43900000000000006]
Adam                    [0.7000000030000006]
AdamW weight_decay=0    [0.7000000030000006]
AdamW weight_decay=0.5  [0.5721250028525007]
Adam  weight_decay=0.5  [0.7003815249719783]
```

All six lines agree with Lean at the displayed precision. The sixth is coupled weight decay:
PyTorch's `Adam(weight_decay=0.5)` adds $`\lambda p` to the gradient before the moment estimates
see it, as `withWeightDecay` does, so the adaptive denominator divides the decay along with
everything else. Three steps of coupled decay leave the parameter at $`0.7003815`, against
$`0.5721250` for decoupled decay. Adam's adaptive normalization changes how
an L2 gradient penalty affects the step, which is the reason AdamW exposes decoupled decay as a
separate parameter {Informal.citep adamw2019}[].

## Adam And Zero-Decay AdamW

At six decimals the Adam result prints as `0.700000`, while its value is about $`0.7000000030`.
Comparing full values shows the difference (this compares Lean values only, not PyTorch bits):

```lean (name := otAdamEq)
-- Compare full values, not the six-decimal rendering.
def otAdamResult : Tensor Float [1] :=
  otRun (optim.TensorOptimizer.adam
    { lr := 0.1, betas := (0.9, 0.999), eps := 1e-8 })

def otAdamwResult : Tensor Float [1] :=
  otRun (optim.TensorOptimizer.adamW
    { lr := 0.1, weightDecay := 0.0, betas := (0.9, 0.999),
      eps := 1e-8 })

#eval otAdamResult == otAdamwResult

#eval otAdamResult[0] == 0.7

#eval (otAdamResult[0] - 0.7) * 1000000000.0
```

```leanOutput otAdamEq (whitespace := lax)
true
```

```leanOutput otAdamEq (whitespace := lax)
false
```

```leanOutput otAdamEq (whitespace := lax)
3.000001
```

Adam and zero-decay AdamW agree on this input, and neither equals $`0.7`: the residual is about
$`3\times 10^{-9}`, on the scale of the PyTorch residual above. Most of it comes from
$`\varepsilon = 10^{-8}` in the denominator, which makes each Adam step slightly smaller than the
SGD step even in exact arithmetic; rounding adds the rest.

The agreement holds in general. `update_parameters_eq_adam` (in the `AdamW` namespace) states it
for one update at every scalar type, quantified over the state and the parameters:

```lean (name := otAdamwThm)
open TorchLean.optim.AdamW in
#check @update_parameters_eq_adam
```

```leanOutput otAdamwThm (whitespace := lax)
@update_parameters_eq_adam : ∀ {α : Type} [inst : Storage α] [inst_1 : Context α] {s : Shape}
  (state : optim.AdamW.State α s) (parameters gradients : Tensor α s),
  Algebraic.isZero state.weightDecay = true → (optim.AdamW.update state parameters
  gradients).parameters = (optim.Adam.update state.toState parameters gradients).parameters
```

`state.toState` is the Adam state that the AdamW state extends: the same hyperparameters, moments,
step counter and bias-correction powers, without the decay field. Both updates therefore see the
same parameters, gradients and moment history. Since the statement quantifies over `state`, it
applies at any intermediate step, provided the weight decay passes the zero test
`Algebraic.isZero`. Extending the equality across several steps also requires relating the
evolving states, and the conclusion concerns `.parameters`, not the whole state or the loss curve
of a training run.

The statement holds for `Float` and `Float32` as well as `ℝ` because AdamW skips the decay when
the weight decay is zero (`optim.Optimizer.decoupledDecay`) instead of subtracting `p * (lr * 0)`.
In IEEE arithmetic that product is a NaN at an infinite parameter or learning rate, and
`-0 - (-0)` is `+0`, so the subtraction wouldn't preserve `p`.
{ref "runtime-approximation"}[*Runtime Approximation*] bounds the distance between a rounded AdamW
step and its real specification, with or without decay.

## Optimizer State And Update Laws

In the {src "TorchLean/NN/Optimizer/TensorOptimizer.lean"}[optimizer laws API] an optimizer is a
record with a state type, an initializer and an update, so the choice of optimizer is a value that
theorems can quantify over:

```lean (name := otLaws)
#check @optim.TensorOptimizer.sgd
#check @optim.TensorOptimizer.adamW
#check @optim.TensorOptimizer.runSteps_append
#check @StepLaw
#check @StepLaw.runSteps_eq
```

```leanOutput otLaws (whitespace := lax)
@sgd : {α : Type} → [inst : Storage α] → [inst_1 : Context α] →
  optim.SGD.Options α → optim.TensorOptimizer α
```

```leanOutput otLaws (whitespace := lax)
@adamW : {α : Type} → [inst : Storage α] → [inst_1 : Context α] →
  optim.AdamW.Options α → optim.TensorOptimizer α
```

```leanOutput otLaws (whitespace := lax)
@runSteps_append : ∀ {α : Type} [inst : Storage α] [inst_1 : Context α] (opt :
  optim.TensorOptimizer α) {s : Shape} (current : optim.Step α s (opt.State s)) (left right :
  Array (Tensor α s)), opt.runSteps current (left ++ right) = opt.runSteps (opt.runSteps current
  left) right
```

```leanOutput otLaws (whitespace := lax)
@StepLaw : {α : Type} → [inst : Storage α] → [inst_1 : Context α] → optim.TensorOptimizer α →
  Type
```

```leanOutput otLaws (whitespace := lax)
@StepLaw.runSteps_eq : ∀ {α : Type} [inst : Storage α] [inst_1 : Context α] {opt :
  optim.TensorOptimizer α} (law : opt.StepLaw) {s : Shape} (current : optim.Step α s (opt.State s))
  (gradients : Array (Tensor α s)), law.runSteps current gradients = opt.runSteps current
  gradients
```

`optim.TensorOptimizer.sgd` takes SGD's options record, whose momentum is `none` (plain SGD) by
default and `some μ` for heavy-ball momentum with coefficient `μ`. `optim.TensorOptimizer.adamW`
takes AdamW's: Adam's learning rate, `betas` and `eps`, plus the decoupled weight decay. The
trainer's `optim.sgd` and `optim.adamW` configurations extend the same records at `Float`, with
PyTorch's defaults for AdamW.

`optim.TensorOptimizer.runSteps_append` says that running a stream of gradients is associative
under concatenation, for every packaged optimizer at once. It lets a proof about an epoch be
assembled from proofs about batches. On its right-hand side the inner call's result, including the
updated moment buffers and counter, is the starting point for `right`; reinitializing the
optimizer in between would be a different computation. Gradient order is preserved, so the theorem
permits splitting a stream, not shuffling it. In a trainer that recomputes gradients from the
current parameters, showing that two executions produce the same gradient stream is a separate
obligation, since the stream is an input to the law.

`StepLaw` covers the stronger situation in which a separately stated mathematical recurrence is
proved equal to an executable update, and `StepLaw.runSteps_eq` lifts that equality to a stream
of gradients. The concrete update equations are in `TorchLean.NN.Optimizer.Update`; the
optimizer-specific theory files prove algebraic invariants and comparisons, not restatements of
those definitions.

# Muon And GaLore

Several recent optimizers combine a familiar base update with a specialized backend: an
orthogonalization routine for Muon, a projector for GaLore. The runtime layer gives the executable
update equation, and the theory layer states what must hold of the backend's output before the
update can be used in a proof.

## Gram Certificates

Muon is momentum followed by an orthogonalization backend. One step updates the momentum buffer

$$`m_{t+1}=\beta m_t+g_t,`

then applies the backend to obtain the direction used in the parameter update. With the identity
backend and `nesterov := false`, Muon's parameter update is exactly momentum SGD. With a matrix
backend, the claim is about the direction $`Q` the backend actually returns: exact column
orthogonality

$$`Q^\top Q = I`

or an approximate Gram-residual bound

$$`\max_{i,j}|(Q^\top Q-I)_{ij}| \le \varepsilon.`

These two predicates and the residual matrix are defined as follows:

```lean (name := otGramApi)
-- The Gram matrix records column lengths and pairwise
-- column inner products.
#check @HasExactColumnGram
#check @HasApproxColumnGram
#check @columnGramResidual
```

```leanOutput otGramApi (whitespace := lax)
@HasExactColumnGram : {α : Type} → [inst : Storage α] → [Context α] → {m n : ℕ} → MatrixTensor α
  m n → Prop
```

```leanOutput otGramApi (whitespace := lax)
@HasApproxColumnGram : {α : Type} → [inst : Storage α] → [Context α] → {m n : ℕ} → α →
  MatrixTensor α m n → Prop
```

```leanOutput otGramApi (whitespace := lax)
@columnGramResidual : {α : Type} → [inst : Storage α] → [Context α] → {m n : ℕ} → MatrixTensor α
  m n → MatrixTensor α n n
```

`MatrixTensor α m n` is a rank-two tensor with `m` rows and `n` columns. `columnGramResidual Q`
is $`Q^\top Q-I`; `HasExactColumnGram` says it's zero, and `HasApproxColumnGram eps` says every
entry is within `eps`.

The diagonal entries of $`Q^\top Q` are squared column lengths and the off-diagonal entries are
inner products of distinct columns, so an entrywise Gram bound controls both the deviation from
unit length and the failure of pairwise orthogonality. It says nothing about the direction relative
to the objective's gradient: a descent theorem for Muon would still have to connect the
orthogonalized direction to the loss. $`n` orthonormal columns also need $`m\ge n` ambient
coordinates.

## Newton-Schulz Iteration

TorchLean's Newton-Schulz iteration `iter`, the one Muon's orthogonalizer runs, takes each step
through the smaller Gram matrix. For a tall $`Q` it forms $`G=Q^\top Q` and evaluates
$`aQ+Q(bG+cG^2)`; otherwise it forms $`A=QQ^\top` and evaluates $`aQ+(bA+cA^2)Q`. Over the reals
both are the odd polynomial $`aQ+b\,QG+c\,(QG)G`, but the evaluation orders can differ in
floating-point arithmetic.

We compare the quintic coefficients `otQuintic` with the classical cubic
$`\tfrac32 Q-\tfrac12 QQ^\top Q`. If the columns are already orthonormal, the Gram matrix is the
identity, so one step multiplies the matrix by $`a+b+c` and its Gram matrix by $`(a+b+c)^2`. The
theorem `columnStep_hasExactColumnGram`, which says one step preserves an exact Gram certificate,
therefore needs $`(a+b+c)^2=1`:

```lean (name := otMuonSums)
-- An exactly orthonormal input is rescaled by the sum of
-- these coefficients.
def otQuintic : Coeffs Float :=
  { a := 3.4445, b := -4.7750, c := 2.0315 }

def otCubic : Coeffs Float :=
  { a := 1.5, b := -0.5, c := 0.0 }

#eval (otQuintic.a + otQuintic.b + otQuintic.c,
       otCubic.a + otCubic.b + otCubic.c)
```

```leanOutput otMuonSums (whitespace := lax)
(0.701000, 1.000000)
```

Only the cubic coefficients satisfy the condition. The next calculation tracks the Gram residual
of `otRaw` after dividing it by its Frobenius norm, which is what Muon does to its momentum buffer
before orthogonalizing:

```lean (name := otCubicRun)
-- Track the Gram residual after several cubic iterations,
-- then test exact zero.
def otRaw : Tensor Float [2, 2] := [[1.0, 0.5], [0.0, 1.0]]

def otScaled : Tensor Float [2, 2] :=
  [[0.6666666666666666, 0.3333333333333333],
   [0.0, 0.6666666666666666]]

/-- Largest absolute entry of `columnGramResidual`, the
entrywise maximum that `HasApproxColumnGram` bounds. -/
def otResidualMax {m n : ℕ}
    (Q : Tensor Float [m, n]) : Float :=
  (columnGramResidual Q).foldl
    (fun acc x =>
      if acc.isNaN || x.isNaN then 0.0 / 0.0
      else max acc x.abs) 0.0

#eval otResidualMax otScaled

#eval otResidualMax (iter otCubic 1 otScaled)

#eval otResidualMax (iter otCubic 3 otScaled)

#eval otResidualMax (iter otCubic 6 otScaled)

#eval columnGram (iter otCubic 10 otScaled)

#eval otResidualMax
        (iter otCubic 10 otScaled) == 0.0
```

```leanOutput otCubicRun (whitespace := lax)
0.555556
```

```leanOutput otCubicRun (whitespace := lax)
0.330590
```

```leanOutput otCubicRun (whitespace := lax)
0.022991
```

```leanOutput otCubicRun (whitespace := lax)
0.000000
```

```leanOutput otCubicRun (whitespace := lax)
[[1.000000, -0.000000], [-0.000000, 1.000000]]
```

```leanOutput otCubicRun (whitespace := lax)
false
```

The residual falls from $`0.556` to $`0.331` to $`0.023` and prints as zero after six steps. After
ten steps the Gram matrix prints as the identity, with negative zeros off the diagonal, but the
equality test returns `false`: the residual is nonzero and below the six-decimal display. An
approximate certificate needs a chosen `eps` and a proof that every residual entry is within it,
and printed output supplies neither that nor an exact certificate. A finite trace also says
nothing about later iterates, which depending on the input can settle, cycle, or reach an exact
representable solution. The {ref "floats"}[floating-point chapter] makes the same point with
Flocq's treatment of rounding {Informal.citep flocq2011}[]: a decimal rendering can hide the
difference between a small error and zero.

On an unnormalized matrix the quintic coefficients diverge:

```lean (name := otQuinticRun)
-- The quintic iteration on the raw matrix and on its
-- normalized version.
#eval otResidualMax (iter otQuintic 1 otRaw)

#eval otResidualMax (iter otQuintic 3 otRaw)

#eval otResidualMax (iter otQuintic 5 otScaled)
```

```leanOutput otQuinticRun (whitespace := lax)
0.567997
```

```leanOutput otQuinticRun (whitespace := lax)
6182.917801
```

```leanOutput otQuinticRun (whitespace := lax)
0.318189
```

From `otRaw`, whose largest singular value exceeds one, the residual grows from $`0.568` to
$`6182.9` in two more steps. On the normalized input it is about $`0.32` after five steps, which
establishes neither convergence nor stalling.

A scalar picture explains the sensitivity to scaling. Along a singular direction with singular
value $`s`, the matrix polynomial acts as $`s\mapsto as+bs^3+cs^5` in exact arithmetic. For the
cubic coefficients this is $`s\mapsto(3s-s^3)/2`, with a fixed point at $`s=1`. For large $`s` the
highest-degree term dominates and drives the value away from one. Dividing by the Frobenius norm
bounds the initial singular values, but that alone doesn't prove convergence for an arbitrary
choice of coefficients. `columnStep_hasExactColumnGram` answers the narrower algebraic question of
what one step does when the Gram matrix is already exactly the identity.

`iter` leaves normalization to the caller. Muon's `newtonSchulz` normalizes first, and its
`orthogonalizer` multiplies the result by the shape scale $`\sqrt{\max(1,m/n)}`. The
residual-checked backend checks the direction `newtonSchulz` returns, before that scale, so input
normalization and output certification are separate obligations.

## Muon Backend Contracts

{src "TorchLean/NN/Optimizer/Muon.lean"}[The Muon contract file] and the
{srcDir "TorchLean/NN/Optimizer/Muon"}[Muon theory directory] package three cases: exact,
approximate and checked-backend contracts. A QR backend gives an exact path under positive-pivot
hypotheses. It is a noncomputable specification over the reals, and a floating-point QR kernel
would need its own bridge. Newton-Schulz gives a residual-checked approximate path. These
theorems consume the checked-backend and QR hypotheses:

```lean
-- These consumers require evidence for the backend used by
-- the actual update.
#check @exactCertifiedStep_of_success
#check @approxCertifiedStep_of_success
#check @exists_exactCertifiedStep
```

For a `CheckedApproxOrthogonalizer`, whose contract connects its success predicate to a Gram
bound, the next theorem derives that bound for the direction used in the update:

```lean (name := otChecked)
-- Success must be established for the freshly updated
-- momentum buffer.
#check @update_hasApproxColumnGram
```

```leanOutput otChecked (whitespace := lax)
@update_hasApproxColumnGram : ∀ {α : Type} [inst : Storage α] [inst_1 :
  Context α] {m n : ℕ} {eps : α} (backend : CheckedApproxOrthogonalizer α m n eps) (lr
  momentum : α) (momentumBuffer parameters gradients : Tensor α [m, n]), backend.Success
  (optim.Muon.update { lr := lr, momentum := momentum, momentumBuffer :=
  momentumBuffer, backend := Backend.custom backend.orthogonalizer } parameters
  gradients).state.momentumBuffer → HasApproxColumnGram eps
  (backend.orthogonalizer.apply (optim.Muon.update { lr := lr, momentum := momentum,
  momentumBuffer := momentumBuffer, backend := Backend.custom backend.orthogonalizer }
  parameters gradients).state.momentumBuffer)
```

The premise `backend.Success` is about the *post-momentum* buffer, the matrix the orthogonalizer
actually receives. The backend may be fast, randomized, iterative or external; the theorem uses
its output as an orthogonalized direction only once that premise has been proved for that buffer,
and running the update doesn't discharge it.

{src "TorchLeanExamples/DeepDives/Muon.lean"}[TorchLeanExamples.DeepDives.Muon] combines the
certificates with the update equation to make statements about a parameter step. In its
`Concrete` namespace the direction is the column $`Q=(3/5,4/5)^\mathsf{T}`, whose Gram condition
reduces to $`9/25+16/25=1`; the column $`(1,1)^\mathsf{T}` would be rejected because its squared
length is two. With zero momentum, parameters $`(2,3)^\mathsf{T}` and learning rate $`1/10`, the
certified update is $`(97/50,73/25)^\mathsf{T}`:

```lean
-- The unit column supplies both a Gram certificate and a
-- concrete parameter step.
open TorchLeanExamples.DeepDives.Muon in
example :
    ExactCertifiedStep state parameters direction
      direction :=
  step_certified

open TorchLeanExamples.DeepDives.Muon in
example :
    (optim.Muon.update state parameters
        direction).parameters
      = column (97 / 50) (73 / 25) :=
  updated_parameters_eq
```

This case supplies the whole certificate with no unproved backend hypothesis. The identity backend
works because the chosen buffer is already a unit column; it doesn't orthogonalize arbitrary
gradients, and nothing here concerns convergence. `Concrete.step_certified` can be inspected in
the Infoview after `scripts/lake.sh build TorchLeanExamples.DeepDives.Muon`. For a general QR
backend the certificate comes with a hypothesis:

```lean (name := otQrCert)
-- The shared direction witness, then the theorem's
-- logical dependencies.
open TorchLeanExamples.DeepDives.Muon in
#check @qr_hasExactColumnGram

open TorchLeanExamples.DeepDives.Muon in
#print axioms qr_hasExactColumnGram
```

```leanOutput otQrCert (whitespace := lax)
@qr_hasExactColumnGram : ∀ {m n : ℕ} (lr momentum : ℝ)
  (momentumBuffer parameters gradients : Tensor ℝ [m, n]), HasPositivePivots (optim.Muon.update {
  lr := lr, momentum := momentum, momentumBuffer := momentumBuffer,
  backend := Backend.custom QR.orthogonalizer } parameters gradients).state.momentumBuffer → ∃
  direction, HasExactColumnGram direction ∧ (optim.Muon.update { lr := lr, momentum :=
  momentum, momentumBuffer := momentumBuffer, backend := Backend.custom QR.orthogonalizer }
  parameters gradients).parameters = parameters - direction.scale lr
```

```leanOutput otQrCert (whitespace := lax)
'TorchLeanExamples.DeepDives.Muon.qr_hasExactColumnGram' depends on
  axioms: [propext, Classical.choice, Quot.sound]
```

The conclusion supplies a direction with orthonormal columns and identifies the updated parameters
as the old ones minus the learning rate times that direction. The existential binds one matrix
for both conjuncts, so the orthonormality fact is about the matrix actually used in the step. The
hypothesis `HasPositivePivots` is the admissibility condition for the QR path, and it is stated on
the momentum buffer, not on the raw gradient. The axioms are Lean's standard three, explained in
the gradient descent section below.

## GaLore Projection Contracts

GaLore is a gradient-projection strategy rather than a single optimizer, and its runtime object is
a projector/lift pair around a base update:

$$`p_{t+1}=p_t-\eta\,\mathrm{lift}(\mathrm{project}(g_t)).`

The projection interface is in
{src "TorchLean/NN/Optimizer/Update.lean"}[TorchLean.NN.Optimizer.Update]. With the identity
projector the update is ordinary SGD by definition, and `optim.GaLore.update_parameters_eq_sgd`
states that equality at every scalar type. A low-rank projector or refresh policy can save memory
and exploit matrix structure, and it has to state its own projection contract.

The trainer API reflects this. Standard trainer configurations have names such as `optim.sgd`,
`optim.adamW`, `optim.adadelta` and `optim.muon`. The runtime-level extension points take the
backend from the caller: `optim.Optimizer.muon` with `(orthogonalizer := .custom backend)` takes
the orthogonalizer and `optim.Optimizer.galoreSGD` the projector, so the backend or projection is
part of the mathematical object being stated about.

# L-BFGS

L-BFGS (Nocedal 1980; Liu and Nocedal 1989) approximates the inverse Hessian from the last $`m`
pairs $`s_i=x_{i+1}-x_i` and $`y_i=g_{i+1}-g_i`, and its direction $`d=-H g` comes from the
two-loop recursion: with $`\rho_i=1/(y_i^\top s_i)`, the first loop runs from the newest pair to
the oldest,

$$`\alpha_i=\rho_i s_i^\top q,\qquad q\gets q-\alpha_i y_i,\qquad q_0=-g,`

then $`r=\gamma q` with $`\gamma=y^\top s/y^\top y` of the newest pair, and the second loop runs
from the oldest to the newest,

$$`\beta_i=\rho_i y_i^\top r,\qquad r\gets r+(\alpha_i-\beta_i)s_i,`

so $`d=r`. A pair enters the history only when $`y^\top s>10^{-10}`, which keeps $`H` positive
definite. The step length is either fixed, or found by the strong Wolfe line search, which accepts
$`t` when

$$`f(x+td)\le f(x)+c_1t\,g^\top d,\qquad |g(x+td)^\top d|\le c_2|g^\top d|,`

with $`c_1=10^{-4}` and $`c_2=0.9`, first bracketing such a point and then zooming in by cubic
interpolation.

`optim.LBFGS.step` ({src "TorchLean/NN/Optimizer/LBFGS.lean"}[`NN/Optimizer/LBFGS.lean`]) is one
call of `torch.optim.LBFGS.step(closure)`, written operation by operation from PyTorch 2.13's code,
with its options and defaults (`optim.LBFGS.Config`). Since one step evaluates the objective
several times, it takes the objective as a closure and the parameters as one flat vector of a
carrier, host tensors (`optim.LBFGS.Space.tensor`) or device buffers (`optim.LBFGS.Space.buffer`),
and `nn.ObjectiveModule.lbfgs` binds it to the trainable parameters of an objective module:

```
-- `torch.optim.LBFGS(model.parameters(), line_search_fn="strong_wolfe")`
let run ← module.lbfgs { lineSearch? := some .torch }
let loss ← run.step inputs .nil
```

Nothing about L-BFGS is proved here: the step is an executable function, and the tests compare it
with PyTorch. On Rosenbrock's function in binary64, with both closures computing the loss and the
gradient in the same operations, eight steps give PyTorch's losses and parameters word for word,
with and without the line search. On a small least-squares MLP the forward and backward passes
round differently from PyTorch's, and L-BFGS amplifies such differences: PyTorch's own run from
the start with one weight moved by one ulp is a relative $`4\cdot 10^{-6}` from PyTorch's after
five steps without the line search and $`10^{-4}` with it. The test therefore compares TorchLean
with PyTorch against four such runs of PyTorch: at every step TorchLean makes PyTorch's
evaluations and iterations, and its distance from PyTorch is at most 16 times the farthest
control's, with and without the line search and after ten steps of Adam, as long as the controls
stay within a relative $`10^{-5}` of PyTorch and make its counts; past that point a one-ulp change
of the start decides where the line search stops. The largest ratio was 4.4 on the CPU and
0.85 on CUDA.

# Gradient Descent As A Contraction

The convergence theorem is about the deterministic update `step eta g x = x - eta * g x`, that is,

$$`x_{t+1}=x_t-\eta g(x_t).`

## A Worked Example

For

$$`f(x)=x^2,\qquad \nabla f(x)=2x,\qquad \eta=\frac14,`

the three constants of the general theorem are known exactly. The gradient $`x\mapsto 2x` is
strongly monotone with $`\mu=2` and Lipschitz with $`L=2`, so the contraction factor
$`q=1-2\eta\mu+\eta^2L^2` can be computed directly. Rational arithmetic keeps every iterate exact:

```lean (name := gdDemo)
-- Rational arithmetic shows the contraction factor and
-- the iterates exactly.
def demoGrad (x : ℚ) : ℚ := 2 * x

def demoStep (x : ℚ) : ℚ :=
  x - (1 / 4) * demoGrad x

-- The three constants the general theorem quantifies over,
-- instantiated for this one gradient map.
def demoEta : ℚ := 1 / 4
def demoMu : ℚ := 2
def demoLip : ℚ := 2

def demoQ : ℚ :=
  1 - 2 * demoEta * demoMu + demoEta ^ 2 * demoLip ^ 2

/-- The first `k + 1` iterates of `demoStep` from `x`. -/
def demoTrace (x : ℚ) (k : ℕ) : Tensor ℚ [k + 1] :=
  Tensor.ofFn fun i => (demoStep^[i.val]) x

#eval demoQ

#eval (demoEta * demoLip ^ 2, 2 * demoMu)

#eval demoTrace 4 4

#eval Tensor.map (fun x => x ^ 2) (demoTrace 4 4)

#eval (demoStep (demoStep 4)) ^ 2
        == demoQ ^ 2 * (4 : ℚ) ^ 2

example (x : ℚ) : demoStep x = x / 2 := by
  simp [demoStep, demoGrad]
  ring
```

```leanOutput gdDemo (whitespace := lax)
1 / 4
```

```leanOutput gdDemo (whitespace := lax)
(1, 4)
```

```leanOutput gdDemo (whitespace := lax)
[4, 2, 1, (1 : Rat)/2, (1 : Rat)/4]
```

```leanOutput gdDemo (whitespace := lax)
[16, 4, 1, (1 : Rat)/4, (1 : Rat)/16]
```

```leanOutput gdDemo (whitespace := lax)
true
```

The contraction factor is $`1/4`, and the step-size condition $`\eta L^2<2\mu` reads $`1<4`. The
iterates `4, 2, 1, 1/2, 1/4` halve at each step, as the `example` proves, and their squared
distances to the minimizer, `16, 4, 1, 1/4, 1/16`, fall by the factor $`1/4`. The last output
compares the run with the theorem's bound $`\|x_k-x^\star\|^2\le q^k\|x_0-x^\star\|^2`: at $`k=2`
the two sides are equal. Since every step halves the iterate, the rate is attained at
$`\mu=L=2` and $`\eta=1/4`, so no uniformly better rate holds at these values. That doesn't show
the formula is optimal for every $`\mu<L`.

## Strong Monotonicity And Lipschitz Gradients

The {src "TorchLean/NN/Optimizer/GD.lean"}[linear convergence API] defines strong monotonicity as
`StrongMonotone mu g`. With Lipschitz continuity the two analytic hypotheses are

$$`\langle g(x)-g(y),x-y\rangle\ge \mu\|x-y\|^2`

and

$$`\|g(x)-g(y)\|\le L\|x-y\|.`

If $`g` satisfies both and the step size is small enough, one step is a contraction:

> the squared distance between `step eta g x` and `step eta g y` is at most $`q` times the squared
> distance between $`x` and $`y`, and the distance itself has factor $`\sqrt q`.

The parameter space `E` is any real inner product space: `NormedAddCommGroup E` supplies addition,
subtraction and a norm, and `InnerProductSpace ℝ E` the inner product in the cross term. Model
parameters can be viewed in such a space once their representation and norm are connected to
this interface. `L : NNReal` carries nonnegativity in its type (`↑L` is its coercion to a real
number). Strong monotonicity compares $`g` at every pair of inputs, so a positive gradient at one
point doesn't establish it.

## The Convergence Theorems

```lean (name := otGdThms)
#check @StrongMonotone
#check @step_norm_sq_le
#check @dist_sq_iterate_le_of_contractionFactor_nonneg
#check @contractionFactor_lt_one_of_mul_sq_lt
#check @dist_sq_iterate_le_of_step_size
#print axioms optim.GD.dist_sq_iterate_le_of_step_size
```

```leanOutput otGdThms (whitespace := lax)
@StrongMonotone : {E : Type} → [inst : NormedAddCommGroup E] → [InnerProductSpace ℝ E] → ℝ → (E
  → E) → Prop
```

```leanOutput otGdThms (whitespace := lax)
@step_norm_sq_le : ∀ {E : Type} [inst : NormedAddCommGroup E] [inst_1 : InnerProductSpace ℝ E]
  (η μ : ℝ), 0 ≤ η → ∀ {L : NNReal} (g : E → E), StrongMonotone μ g → LipschitzWith L g → ∀ (x y
  : E), ‖optim.GD.step η g x - optim.GD.step η g y‖ ^ 2 ≤
      (1 - 2 * η * μ + η ^ 2 * ↑L ^ 2) * ‖x - y‖ ^ 2
```

```leanOutput otGdThms (whitespace := lax)
@dist_sq_iterate_le_of_contractionFactor_nonneg : ∀ {E : Type} [inst : NormedAddCommGroup E]
  [inst_1 : InnerProductSpace ℝ E] (η μ : ℝ), 0 ≤ η → ∀ {L : NNReal} (g : E → E),
  StrongMonotone μ g → LipschitzWith L g → ∀ {xStar x : E}, g xStar = 0 →
  0 ≤ contractionFactor η μ L → ∀ (k : ℕ),
  ‖(optim.GD.step η g)^[k] x - xStar‖ ^ 2 ≤ contractionFactor η μ L ^ k * ‖x - xStar‖ ^ 2
```

```leanOutput otGdThms (whitespace := lax)
contractionFactor_lt_one_of_mul_sq_lt : ∀ (η μ : ℝ) (L : NNReal), 0 < η →
  η * ↑L ^ 2 < 2 * μ → contractionFactor η μ L < 1
```

```leanOutput otGdThms (whitespace := lax)
@dist_sq_iterate_le_of_step_size : ∀ {E : Type} [inst : NormedAddCommGroup E] [inst_1 :
  InnerProductSpace ℝ E] (η μ : ℝ) {L : NNReal} (g : E → E), StrongMonotone μ g → LipschitzWith
  L g → ∀ {xStar x : E}, g xStar = 0 → 0 ≤ μ → μ ≤ ↑L → 0 < η → η * ↑L ^ 2 < 2 * μ → ∀ (k : ℕ),
  ‖(optim.GD.step η g)^[k] x - xStar‖ ^ 2 ≤ contractionFactor η μ L ^ k * ‖x - xStar‖ ^ 2 ∧
    contractionFactor η μ L < 1
```

```leanOutput otGdThms (whitespace := lax)
'TorchLean.optim.GD.dist_sq_iterate_le_of_step_size' depends on axioms: [propext,
  Classical.choice, Quot.sound]
```

`step_norm_sq_le` is the one-step inequality, with the factor $`1-2\eta\mu+\eta^2L^2` written out.
The proof expands the squared norm of the difference of two updates into the original squared
distance, a cross term with coefficient $`-2\eta`, and $`\eta^2` times the squared gradient
difference. Strong monotonicity bounds the cross term (its coefficient is nonpositive) and
Lipschitz continuity bounds the squared gradient difference.

The {src "TorchLean/NN/Optimizer/GD/Convergence.lean"}[strongly convex gradient descent API]
iterates this bound in `dist_sq_iterate_le_of_contractionFactor_nonneg`:

> If the contraction factor $`q(\eta,\mu,L)` is nonnegative, then after $`k` gradient descent
> steps the squared distance to the root is at most $`q^k` times the initial squared distance.

`(step η g)^[k]` is Mathlib's function iteration {Informal.citep mathlib2020}[], so "after $`k`
steps" is literal. The caller supplies the root through the hypothesis `g xStar = 0`; the theorem
doesn't prove that a root exists, and it doesn't require $`g` to be the gradient of an objective.
The root equation makes $`x^\star` a fixed point,
$`T_\eta(x^\star)=x^\star-\eta g(x^\star)=x^\star`. At $`k=0` the estimate is an equality,
and the inductive step multiplies the previous bound by $`q`,
which preserves the inequality because $`q\ge0`. That's why $`0\le q` is a separate hypothesis
from $`q<1`: the first supports the induction, and the second makes the bound decrease. When
$`q<1`, `tendsto_iterate_of_contractionFactor_lt_one` proves that the iterates converge to the
root.

Two companions turn the condition on $`q` into a condition on the step size.
`contractionFactor_lt_one_of_mul_sq_lt` shows $`q<1` whenever $`0<\eta` and $`\eta L^2<2\mu`, and
`dist_sq_iterate_le_of_step_size` packages the geometric bound with $`q<1` under $`0\le\mu\le L`
and that step-size inequality, so a caller checks numbers instead of an inequality about $`q`.
These are the numbers in `gdDemo`: $`\eta L^2=1` against $`2\mu=4`.

The axiom report lists the logical dependencies of the proof: `propext` (propositional
extensionality), `Classical.choice` and `Quot.sound` (quotient soundness), the standard axioms of
Lean and Mathlib. Every mathematical condition on the update map is a premise in the theorem
statement.

The scalar specialization `optim.ScalarGD.abs_step_sub_target_lt` is the closest result to the
rational calculation in `gdDemo`:

```lean
-- The scalar result isolates the error multiplier for a
-- quadratic objective.
#check @optim.ScalarGD.abs_step_sub_target_lt
```

Mathematically this is the standard contraction argument for smooth, strongly monotone gradients
found in convex optimization texts such as Nesterov's [*Introductory Lectures on Convex
Optimization*](https://link.springer.com/book/10.1007/978-1-4419-8853-9). TorchLean states it for
the update map `optim.GD.step` on an arbitrary real inner product space.

# Smoothness And Strong Convexity

Most papers state convergence in terms of smoothness and strong convexity of an objective $`f`,
not strong monotonicity of a gradient map. TorchLean has both vocabularies and proves the bridge.
First-order strong convexity says that $`f(y)` lies above the tangent model at $`x` plus a
quadratic term with coefficient $`\mu/2`. In the
{src "TorchLean/NN/Optimizer/GD/StrongConvexity.lean"}[smooth strong convex bridge API],
`strongMonotone_gradient` shows that under this hypothesis the gradient is strongly monotone:

```lean (name := otBridge)
#check @FirstOrderStrongConvex
#check @strongMonotone_gradient
```

```leanOutput otBridge (whitespace := lax)
@FirstOrderStrongConvex : {E : Type} → [inst : NormedAddCommGroup E] → [InnerProductSpace ℝ E] →
  [CompleteSpace E] → ℝ → (E → ℝ) → Prop
```

```leanOutput otBridge (whitespace := lax)
@strongMonotone_gradient : ∀ {E : Type} [inst : NormedAddCommGroup E]
  [inst_1 : InnerProductSpace ℝ E] [inst_2 : CompleteSpace E] (μ : ℝ) {f : E → ℝ},
  FirstOrderStrongConvex μ f → StrongMonotone μ fun x => gradient f x
```

The conclusion `StrongMonotone μ fun x => gradient f x` is exactly the hypothesis of
`step_norm_sq_le`, with the same $`\mu`. `FirstOrderStrongConvex` needs `[CompleteSpace E]`
because `gradient` is Mathlib's gradient, defined from the Fréchet derivative through the Riesz
representation, which requires a complete inner product space. The proof applies first-order
strong convexity in both directions and adds the two inequalities: the objective values cancel and
leave the lower bound on the gradient inner product. Applying the convergence theorem still needs
a Lipschitz bound on the gradient, a root, and the step-size hypotheses.

The first-order inequality is stated with Mathlib's `gradient f x`. To obtain it from the usual
convex-analysis definition, the same file proves a pointwise bridge from `StrongConvexOn` on the
whole space and differentiability at the base point, and differentiability everywhere then gives
the global first-order hypothesis. This justifies using the gradient as the tangent term; the
Lipschitz bound remains a separate hypothesis. Autograd theorems concern derivatives of a loss and
convergence theorems concern a gradient map, and this bridge connects the two.

# Optimization And Training

Autograd theorems state that the gradient path computes the intended derivative, runtime
approximation theorems bound the distance between a rounded update and the ideal update, and the
results on this page state what the ideal update does as an algorithm. A convergence statement for
a training run would compose three facts:

- an autograd theorem saying the computed gradient is the adjoint derivative of the loss;
- a runtime approximation theorem saying the executable update is close to the ideal update;
- an optimization theorem saying the ideal update contracts under smoothness and strong convexity
  hypotheses.

The hypotheses of the last step (convexity, smoothness, strong monotonicity, the step size) stay
visible in the theorem statement, and a loss curve doesn't supply any of them.

The examples above separate algorithmic effects from numerical ones. The AdamW theorem compares
two update rules; the Adam result's distance of about $`3\times10^{-9}` from $`0.7` comes mostly
from epsilon in the recurrence; and the Newton-Schulz residual prints as zero while the equality
test returns `false`. A runtime error theorem has to compare an execution with the same ideal
recurrence, epsilon and backend included.

There is also a state boundary between these equations and a native trainer. Runtime Adam-family
optimizers keep moment buffers and a step counter for each parameter, and checkpoints must restore
them with the same parameter identity and order. Each runtime optimizer lifts a `TensorOptimizer`
over the parameter list (`optim.Optimizer.ofTensorOptimizer`), so its update of a trainable tensor
is that record's `update`. The `TensorOptimizer` and `StepLaw` theorems prove the recurrences they
state; they don't cover allocation, aliasing, checkpoint restoration or the mutable runtime state
machine, and an end-to-end claim needs a proof that the trainer's stored state implements the same
recurrence.

For a rounded implementation the natural next statement is a one-step comparison with the ideal
map, $`\|\widehat T(x)-T(x)\|\le e`. With a distance contraction factor $`r=\sqrt q`, the
triangle inequality gives the error recurrence $`d_{t+1}\le e+r d_t` wherever those bounds apply.
Small per-step errors accumulate through training and have to be tracked at every step, not
checked only at the end, and the argument needs a stepwise numerical error bound and a contraction
theorem for the same update.

A theorem about a particular training run has to identify the gradient, the scalar semantics, the
step-size condition and any backend contract (a Muon orthogonalizer certificate or a projector
law). The results here supply some of the components; the trainer has to satisfy their premises
and connect its mutable state to the stated recurrence.

# Source Files

- {src "TorchLean/NN/Optimizer/AdamW.lean"}[AdamW.lean], the zero-decay
  AdamW/Adam agreement theorem.
- {src "TorchLean/NN/Optimizer/Update.lean"}[Update.lean], the executable optimizer update
  equations.
- {src "TorchLean/NN/Optimizer/TensorOptimizer.lean"}[TensorOptimizer.lean],
  `TensorOptimizer`, the packaged optimizers used by `otRuns`, and `StepLaw`.
- {src "TorchLean/NN/Optimizer/Muon.lean"}[Optimizer/Muon.lean], the Gram predicates and the
  checked-backend contracts.
- {srcDir "TorchLean/NN/Optimizer/Muon"}[the Muon directory], the Newton-Schulz iteration, the QR
  backend, and the step certificates.
- {src "TorchLeanExamples/DeepDives/Muon.lean"}[Muon.lean], the consumer
  theorems that combine a certificate with the update equation.
- {src "TorchLean/NN/Optimizer/LBFGS.lean"}[LBFGS.lean], L-BFGS's step, line search and carriers,
  and {src "TorchLean/NN/Module/LBFGS.lean"}[Module/LBFGS.lean], its binding to an objective
  module on the CPU and on CUDA.
- {src "TorchLean/NN/Optimizer/GD.lean"}[GD.lean],
  `StrongMonotone`, `optim.GD.step`, and the one-step contraction.
- {src "TorchLean/NN/Optimizer/GD/Convergence.lean"}[Convergence.lean], the
  contraction factor `contractionFactor`, the iterated geometric bounds, and the step-size
  packaging.
- {src "TorchLean/NN/Optimizer/GD/StrongConvexity.lean"}[
  StrongConvexity.lean], first order strong convexity and the bridge to strong
  monotonicity.

# References

The gradient-descent proof follows the contraction argument in Yurii Nesterov's
[*Introductory Lectures on Convex
Optimization*](https://link.springer.com/book/10.1007/978-1-4419-8853-9), Springer 2004.
L-BFGS is Jorge Nocedal's "Updating quasi-Newton matrices with limited storage", Mathematics of
Computation 35 (1980), and Dong C. Liu and Jorge Nocedal's "On the limited memory BFGS method for
large scale optimization", Mathematical Programming 45 (1989); its line search is algorithms 3.5
and 3.6 of Nocedal and Wright's *Numerical Optimization* (Springer, 2nd edition 2006), as PyTorch
ports it from Torch7's `lswolfe.lua`.

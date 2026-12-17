/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Contract

/-!
# Optimizers

This module holds the update equations of SGD, momentum SGD, AdaGrad, RMSProp, Adam, AdamW,
Adadelta, GaLore-style projected SGD and Muon-style momentum, with Muon's Newton-Schulz
orthogonalization (`optim.Muon.NewtonSchulz.orthogonalizer`), as pure functions on typed tensors
`Tensor α s`. Each optimizer has a state record and an update, which takes the state, a parameter
tensor and its gradient and returns the next state and parameters as a `Step`.

PyTorch's optimizers mutate parameters in place and keep their state in Python objects. We write
each update once, as a function, and its callers share it:
- `TorchLean.NN.Optimizer.TensorOptimizer` pairs each update with its `init` once, as an
  `optim.TensorOptimizer`, which `nn.optimizerStep`, examples and tests step,
- the runtime optimizers of `TorchLean.NN.Optimizer` lift that record to one state per parameter
  in a shape-indexed `Pack` (`optim.Optimizer.ofTensorOptimizer`), a typed analogue of a PyTorch
  optimizer object,
- and proofs such as `TorchLean.Verify.RuntimeApprox.NF.Optimizers` compare the same equations
  over ℝ and in the rounded-real model `NF`.

`TorchLean.NN.Optimizer.Constructor` exposes the configurations `optim.sgd`, `optim.adam` and the
rest. The updates follow the textbook formulas. PyTorch's foreach and fused kernels have no
counterpart here, and neither do flags such as `amsgrad` and `centered`; Muon alone takes
`nesterov`. On eager CUDA every update keeps its state on the device (`optim.Native`): SGD,
momentum SGD, AdaGrad, RMSProp and Adadelta through their entrywise rules (`optim.Lanes.Rule`),
whose step is the one these updates run on host tensors, and Adam, AdamW, Muon and SOAP through
device steps of their own.

SGD, momentum SGD, AdaGrad, RMSProp and Adadelta are written once each, as a `step` over the
entrywise operations of `optim.Lanes` on any carrier of one tensor's entries. Their `update` is
that step on host tensors (`optim.Lanes.tensor`), and their `rule` packages the same step for the
eager CUDA trainer, which runs it on device buffers.

Each `State` holds the fields its update reads, so the records differ: SGD keeps only `lr`,
momentum SGD a buffer, AdaGrad a sum of squared gradients and RMSProp their moving average. Adam
keeps two moment averages, a step counter and cached bias-correction powers (`Powers`), and
Adadelta keeps averages of squared gradients and of squared updates. As separate types, the
records rule out mixed states: an SGD state has no `secondMoment` field, and an `optim.AdamW.State`
can't be built without its `weightDecay`. `optim.AdamW.State` extends `optim.Adam.State` with that
decay coefficient, `optim.Muon.State` extends `optim.MomentumSGD.State` with the orthogonalization
backend and the Nesterov flag, and `optim.GaLore.SGDState` is a learning rate and a projector.

The SGD, momentum SGD and projected SGD updates need only `Add`, `Sub` and `Mul` on the scalar,
with no order and no square root, and the GaLore projector brings its own maps. Muon takes
`Context α`, for the square roots of its Newton-Schulz backend. Every `init` needs at most `Zero`,
`One` and `Mul`. The adaptive updates (AdaGrad, RMSProp, Adam, AdamW, Adadelta) take `Context α` and
a decidable `>` for their square roots and divisions.

We wrote each update by hand from its entry in the list below and then read it against its
PyTorch 2.8 class (GaLore and Muon have none). Besides the flags above, no record has `maximize`,
`dampening` or `lr_decay`, and only `optim.AdamW.State` has a weight decay, so each update is the
torch step with those arguments at their defaults, with AdamW's `weightDecay` as torch's
`weight_decay`. Over ℝ the two sides agree. In floating point some operations are grouped
differently from torch 2.8 on the CPU, and the last bits can differ with them, for example:
- we divide by $\sigma+\varepsilon$ and then multiply by `lr`, while the kernel of torch's
  `addcdiv_` multiplies by the step size before it divides,
- we square a gradient and then weight it, and the kernel of `addcmul_` forms `value * g * g`
  from the left,
- torch's single-tensor Adam updates the first moment with `lerp_`, takes
  `step_size = lr / bias_correction1` and `sqrt(v) / sqrt(bias_correction2) + eps`, and computes
  `beta1**step` afresh at each step, where we correct both moments first, from the running
  products of `optim.Adam.Powers`.

No TorchLeanTest test runs `torch.optim` against these functions.
`TorchLeanTest.CUDA.Trainer.checkAdamSpec` compares the CUDA Adam and AdamW steps with
`optim.Adam.update` and `optim.AdamW.update` bit for bit, with any NaN matching any NaN, at a few
scalar inputs: in `Float32` and `Float`, four steps from `0` at gradient `1`, and one step from
infinities and signed zeros with weight decay `0` and `1/2`; in FloatLib's native `Half` and
`BFloat16`, four steps at gradient `1/2` and learning rate `1`. These are tests at those inputs,
not a proof that the kernels compute the specification elsewhere.

References for the algorithms and their common variants:
- AdaGrad: Duchi, Hazan and Singer (2011), "Adaptive Subgradient Methods for Online Learning and
  Stochastic Optimization", JMLR 12(61):2121-2159, eq. (5) and Figure 1:
  https://jmlr.org/papers/v12/duchi11a.html
- RMSProp: Hinton, with Srivastava and Swersky, Neural Networks for Machine Learning, lecture 6e,
  "rmsprop: Divide the gradient by a running average of its recent magnitude" (slides):
  https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf
- Adam: Kingma and Ba (2015), "Adam: A Method for Stochastic Optimization", ICLR 2015,
  Algorithm 1: https://arxiv.org/abs/1412.6980
- AdamW: Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019,
  Algorithm 2 and Proposition 1: https://arxiv.org/abs/1711.05101
- Adadelta: Zeiler (2012), "ADADELTA: An Adaptive Learning Rate Method", arXiv:1212.5701,
  eq. (14) and Algorithm 1: https://arxiv.org/abs/1212.5701
- SGD with momentum: Sutskever, Martens, Dahl and Hinton (2013), "On the importance of
  initialization and momentum in deep learning", ICML 2013, PMLR 28(3):1139-1147, Section 2,
  eqs. (1) and (2): https://proceedings.mlr.press/v28/sutskever13.html
- GaLore: Zhao, Zhang, Chen, Wang, Anandkumar and Tian (2024), "GaLore: Memory-Efficient LLM
  Training by Gradient Low-Rank Projection", ICML 2024, Algorithms 1 and 2:
  https://arxiv.org/abs/2403.03507
- Muon: Jordan, Jin, Boza, You, Cesista, Newhouse and Bernstein (2024), "Muon: An optimizer for
  hidden layers in neural networks", blog post, 8 December 2024, Algorithm 2 and
  `newtonschulz5`: https://kellerjordan.github.io/posts/muon/

PyTorch 2.8 documentation, for API and parameter names:
- `torch.optim` overview: https://docs.pytorch.org/docs/2.8/optim.html
- `torch.optim.SGD`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html
- `torch.optim.Adagrad`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.Adagrad.html
- `torch.optim.RMSprop`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.RMSprop.html
- `torch.optim.Adam`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.Adam.html
- `torch.optim.AdamW`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html
- `torch.optim.Adadelta`: https://docs.pytorch.org/docs/2.8/generated/torch.optim.Adadelta.html
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean
open TorchLean.Tensor

variable {α : Type} [Storage α] [Context α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-- Optimizer state and parameters produced by one tensor update. -/
structure optim.Step (α : Type) [Storage α]
    (shape : Shape) (OptimizerState : Type) where
  /-- Optimizer state to use for the next update. -/
  state : OptimizerState
  /-- Updated parameter tensor. -/
  parameters : Tensor α shape

/--
Adam bias-correction powers with their coefficients and step count in the type.

Each power is `npowRec stepCount beta`, the left-associated product (`Context α` has `Pow α α`
but no `Pow α Nat`). The certificates keep this multiplication order, including for rounded
scalars without associative multiplication. A cache is valid only for the coefficients and step
count in its type, and no cache is validated by scalar Boolean equality.
-/
structure optim.Adam.Powers {α : Type} [One α] [Mul α] (beta1 beta2 : α) (stepCount : Nat) where
  /-- First moment bias-correction power. -/
  first : α
  /-- Second moment bias-correction power. -/
  second : α
  /-- The first power follows the canonical scalar recurrence. -/
  first_eq : first = npowRec stepCount beta1
  /-- The second power follows the canonical scalar recurrence. -/
  second_eq : second = npowRec stepCount beta2

attribute [simp] optim.Adam.Powers.first_eq optim.Adam.Powers.second_eq

-- The generated injectivity lemma is redundant: simp proves it from the two field equations.
attribute [nolint simpNF] optim.Adam.Powers.mk.injEq

/-- Reconstruct bias-correction powers, for initialization or a restored counter. -/
def optim.Adam.Powers.compute {α : Type} [One α] [Mul α] (beta1 beta2 : α)
    (stepCount : Nat) : Powers beta1 beta2 stepCount :=
  ⟨npowRec stepCount beta1, npowRec stepCount beta2, rfl, rfl⟩

/-- Advance both powers by one step, multiplying each on the right by its coefficient. -/
def optim.Adam.Powers.advance {α : Type} [One α] [Mul α] {beta1 beta2 : α}
    {stepCount : Nat} (powers : Powers beta1 beta2 stepCount) :
    Powers beta1 beta2 (stepCount + 1) :=
  ⟨powers.first * beta1, powers.second * beta2,
    by rw [powers.first_eq]; rfl, by rw [powers.second_eq]; rfl⟩

/-! ## Shared equations -/

/-- Each entry's square scaled by `weight`: `(x * x) * weight` when `x * x` is finite, and
`(x * weight) * x` otherwise, so an overflowing square can give a finite weighted value. -/
def optim.Optimizer.weightedSquare {α : Type} [Storage α] [Zero α] [Sub α] [Mul α] [BEq α]
    {s : Shape} (values : Tensor α s) (weight : α) : Tensor α s :=
  Tensor.map (fun x =>
    let squared := x * x
    if squared - squared == 0 then squared * weight else (x * weight) * x) values

/-- Decoupled weight decay $p - p\,(\mathtt{lr}\cdot\mathtt{wd})$, and `parameters` themselves
when `weightDecay` is zero (`Algebraic.isZero`): no decay is the identity at every scalar, where
`p - p * (lr * 0)` turns `±∞` into NaN and `-0` into `+0`. A nonzero coefficient decays the
parameters whatever the gradient. AdamW and SOAP decay through it. -/
def optim.Optimizer.decoupledDecay {α : Type} [Storage α] [Context α] {s : Shape}
    (lr weightDecay : α) (parameters : Tensor α s) : Tensor α s :=
  if Algebraic.isZero weightDecay then parameters
  else parameters - Tensor.scale parameters (lr * weightDecay)

/-- Decoupled decay at a zero coefficient leaves the parameters as they are. -/
theorem optim.Optimizer.decoupledDecay_of_isZero {α : Type} [Storage α] [Context α] {s : Shape}
    {lr weightDecay : α} (h : Algebraic.isZero weightDecay = true) (parameters : Tensor α s) :
    optim.Optimizer.decoupledDecay lr weightDecay parameters = parameters := by
  simp [optim.Optimizer.decoupledDecay, h]

/-- Divide `moment` by the bias-correction `denominator`, scaling by `1 / denominator` when that
reciprocal is finite and dividing each entry by `denominator` when it is not. -/
def optim.Optimizer.correctMoment {α : Type} [Storage α] [Context α] {s : Shape}
    (moment : Tensor α s) (denominator : α) : Tensor α s :=
  let inverse := 1 / denominator
  if inverse - inverse == 0 then Tensor.scale moment inverse
  else Tensor.map (fun x => x / denominator) moment

/-- The root $\sqrt{\max(\widehat v,0)}$ of each entry $\widehat v$ of the corrected second
moment. Where $\widehat v$ is not finite and `denominator` is positive, the root is
$\sqrt{\max(v,0)}/\sqrt{\mathtt{denominator}}$ from the uncorrected entry $v$, so an entry whose
correction overflows can have a finite root. -/
def optim.Optimizer.correctedRMS {α : Type} [Storage α] [Context α] {s : Shape}
    (moment : Tensor α s) (denominator : α) : Tensor α s :=
  let corrected := correctMoment moment denominator
  zipWith (fun x v =>
    if v - v == 0 || !(denominator > 0) then MathFunctions.sqrt (Max.max v 0)
    else MathFunctions.sqrt (Max.max x 0) / MathFunctions.sqrt denominator) moment corrected

/-- The update $(m/(\sigma+\varepsilon))\,\mathtt{lr}$ for each entry $m$ of `moment` and the
matching entry $\sigma$ of `standardDeviation`, normalized before the learning rate is applied.

When the scalar's `Numeric.QuotientArithmetic` is supported and the quotient or the product
reports range loss, the entry is the exact $(m\,\mathtt{lr})/(\sigma+\varepsilon)$ over the
finite coefficient trees of its inputs rounded once (`Numeric.QuotientArithmetic.recover`). This
recovers an update lost by either association of the product and quotient, its dual coefficients
included, and at `Dual α` a range loss in the tangent arithmetic alone leaves the primal of the
update at `α`. Nonfinite inputs, a zero divisor and unsupported carriers keep the ordinary result,
and recovery cannot undo rounding already present in the inputs. A zero entry takes the sign of
$(m\,\mathtt{lr})/(\sigma+\varepsilon)$ evaluated in that order where that is zero too
(`copyPrimal`): an exact zero has no sign, and the ordinary result is $\infty\cdot0$ where the
quotient overflows and `lr` is zero.
-/
def optim.Optimizer.normalizedUpdate {α : Type} [Storage α] [Context α] {s : Shape}
    (lr eps : α) (moment standardDeviation : Tensor α s) : Tensor α s :=
  let ops : Numeric.QuotientArithmetic α := inferInstance
  zipWith (fun x root =>
    let denominator := root + eps
    if !ops.supported then (x / denominator) * lr
    else
      let (quotient, divisionFlags) := ops.divWithFlags x denominator
      let (ordinary, productFlags) := ops.mulWithFlags quotient lr
      let recovered := ops.recover (divisionFlags ||| productFlags) ![x, lr, denominator]
        (fun v => v 0 * v 1 / v 2) ordinary
      if recovered == 0 then
        let reordered := (x * lr) / denominator
        if reordered == 0 then ops.copyPrimal reordered recovered else recovered
      else recovered) moment standardDeviation

/-- The next momentum buffer $b\mu+g$, each buffer entry multiplied on the right by `momentum` as
in `Tensor.scale`. -/
def optim.Optimizer.updateMomentumBuffer {α : Type} [Storage α] [Add α] [Mul α] {s : Shape}
    (momentumBuffer : Tensor α s) (momentum : α)
    (gradients : Tensor α s) : Tensor α s :=
  Tensor.scale momentumBuffer momentum + gradients

/-! ## Entrywise operations and rules -/

/--
The entrywise operations that the updates of SGD, momentum SGD, AdaGrad, RMSProp and Adadelta are
written in, on a carrier `T` that holds the entries of one tensor of scalars `α`. Each operation
acts on every entry alone, and one with two operands pairs equal entries. `optim.Lanes.tensor`
performs them on host tensors; the eager CUDA trainer performs them on device buffers
(`TorchLean.NN.LibTorch.Lanes`), with the operations of the host's and in its order.
-/
structure optim.Lanes (α T : Type) where
  /-- `x + y`. -/
  add : T → T → T
  /-- `x - y`. -/
  sub : T → T → T
  /-- `x * y`. -/
  mul : T → T → T
  /-- `x / y`. -/
  div : T → T → T
  /-- `x * c`, the scalar on the right, as in `Tensor.scale`. -/
  scale : T → α → T
  /-- `x * x`, as in `Tensor.square`. -/
  square : T → T
  /-- `√(max x 0)`, as in `Tensor.sqrt` at `.clampNegative`. -/
  sqrt : T → T
  /-- `√(max (x + c) 0)`, Adadelta's root of an average with the stabilizer `c` added. -/
  shiftedRoot : α → T → T
  /-- `optim.Optimizer.weightedSquare`, the square weighted by the scalar. -/
  weightedSquare : T → α → T
  /-- `optim.Optimizer.normalizedUpdate lr eps`, `(m / (σ + ε)) lr` with its range recovery. -/
  normalizedUpdate : α → α → T → T → T

/-- The entrywise operations on host tensors of shape `s`: the tensor operations and the shared
equations above. A rule's `step` on these is the `update` of its optimizer. -/
def optim.Lanes.tensor {α : Type} [Storage α] [Context α] (s : Shape) :
    optim.Lanes α (Tensor α s) where
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  div := (· / ·)
  scale := Tensor.scale
  square := Tensor.square
  sqrt x := Tensor.sqrt x .clampNegative
  shiftedRoot c := Tensor.map fun v => MathFunctions.sqrt (Max.max (v + c) 0)
  weightedSquare := optim.Optimizer.weightedSquare
  normalizedUpdate := optim.Optimizer.normalizedUpdate

/--
An optimizer that acts on each parameter entry by entry, given by its step on the carrier `T` of
`optim.Lanes`. Every parameter has `slots` state tensors of its own shape, all zero before its
first step. The library's rules (`optim.SGD.rule` and the others below) are defined for every
carrier; the eager CUDA trainer takes them at device buffers, keeps the state tensors on the device
and runs `step` there (`optim.Native.entrywise`), and any optimizer with such a rule trains on the
device that way.
-/
structure optim.Lanes.Rule (α T : Type) where
  /-- The optimizer's name. A device history records it with `slots`, so that the history of one
  rule is not continued by another. -/
  name : String
  /-- The learning rate, which the device checks before a step: finite and nonnegative. -/
  lr : α
  /-- The number of state tensors of a parameter. -/
  slots : ℕ
  /-- One step: the next state tensors and the next parameter, from the state tensors (by their
  index below `slots`), the parameter and its gradient. The device keeps the state tensors it
  returns and may release the gradient after the step, so a step returns no state tensor that is
  its gradient argument. -/
  step : optim.Lanes α T → (Fin slots → T) → T → T → (Fin slots → T) × T

/-- `rule` with torch's coupled weight decay: at `decay = some λ` each step reads the gradient
`g + p * λ` of the parameter `p` in place of `g`, as `torch.optim.SGD(weight_decay=λ)` does before
its momentum, under the name `rule.name ++ " with weight decay"`; at `none` it is `rule`. -/
def optim.Lanes.Rule.withWeightDecay {α T : Type} (decay : Option α)
    (rule : optim.Lanes.Rule α T) : optim.Lanes.Rule α T :=
  match decay with
  | none => rule
  | some coefficient =>
    { name := rule.name ++ " with weight decay"
      lr := rule.lr
      slots := rule.slots
      step lanes state parameters gradients :=
        rule.step lanes state parameters
          (lanes.add gradients (lanes.scale parameters coefficient)) }

/-! ## SGD -/

/--
SGD state (per parameter tensor).

The state holds only the learning rate.
-/
structure optim.SGD.State (α : Type) [Storage α] (s : Shape) where
  /-- Learning rate. -/
  lr : α

/--
Initialize SGD state.

The parameter tensor is unused. It is in the signature so that all optimizers share the same
“init from parameters” calling convention.
-/
def optim.SGD.init {α : Type} [Storage α] {s : Shape}
  (lr : α) (_ : Tensor α s) : optim.SGD.State α s :=
  { lr := lr }

/-- SGD's equation `p - g * lr` on a carrier with the difference `sub` and the scaling `scale`. -/
def optim.SGD.step {α T : Type} (sub : T → T → T) (scale : T → α → T) (lr : α)
    (parameters gradients : T) : T :=
  sub parameters (scale gradients lr)

/--
One SGD step: `p ← p - g * lr`, with the learning rate on the right of each gradient element
(`optim.SGD.step` on host tensors).

It is the step of `torch.optim.SGD` with zero `momentum` and `weight_decay`.
-/
def optim.SGD.update {α : Type} [Storage α] [Sub α] [Mul α] {s : Shape}
    (state : optim.SGD.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.SGD.State α s) :=
  { state := state
    parameters := optim.SGD.step (· - ·) Tensor.scale state.lr parameters gradients }

/-- SGD at the learning rate `lr` as an entrywise rule, without state tensors. -/
def optim.SGD.rule {α T : Type} (lr : α) : optim.Lanes.Rule α T where
  name := "SGD"
  lr := lr
  slots := 0
  step lanes _ parameters gradients :=
    (![], optim.SGD.step lanes.sub lanes.scale lr parameters gradients)

/-! ## Polyak averaging -/

/--
Polyak averaging at the rate `tau` as an entrywise rule without state tensors: the parameter
position holds the average `t` and the gradient position the value `p` it follows, and a step
returns `p * tau + t * (1 - tau)`, with `1 - tau` rounded in `α` first. It is the soft target update
of DQN, DDPG, TD3 and SAC (Stable-Baselines3's `polyak_update`) and the exponential moving
average of weights. `ParamList.update` runs it over two parameter lists, on the device on CUDA;
`RL.DQN.polyakRule_tensor` is its host value. `lr` holds `tau`.
-/
def optim.Polyak.rule {α T : Type} [One α] [Sub α] (tau : α) : optim.Lanes.Rule α T where
  name := "Polyak"
  lr := tau
  slots := 0
  step lanes _ average value :=
    (![], lanes.add (lanes.scale value tau) (lanes.scale average (1 - tau)))

/-! ## Momentum SGD -/

/--
Momentum SGD state (per parameter tensor).

It stores a momentum buffer $b$ and a momentum coefficient $\mu$, and a step updates the buffer,
then the parameters:

- $b\gets b\mu+g$,
- $p\gets p-b\,\mathtt{lr}$.

PyTorch's SGD momentum computes the same update when `dampening = 0` and `nesterov = false`.
Sutskever et al. (2013), eqs. (1) and (2), scale each gradient by the learning rate as it enters
the velocity. With a constant `lr` both forms give the same iterates, and when `lr` changes
between steps ours rescales the whole buffer, the form the `torch.optim.SGD` docs describe.
-/
structure optim.MomentumSGD.State (α : Type) [Storage α] (s : Shape) where
  /-- Learning rate. -/
  lr : α
  /-- Momentum coefficient $\mu$. -/
  momentum : α
  /-- Momentum buffer. -/
  momentumBuffer : Tensor α s

/-- Initialize momentum SGD with a zero buffer.

Torch copies the first gradient into its buffer. We start from zero, so the first buffer is
$0\mu+g$, the same value for a finite $\mu$ except that a `-0` gradient entry becomes `+0` when
$\mu$ is `+0` or positive. -/
def optim.MomentumSGD.init {α : Type} [Storage α] [Zero α] {s : Shape}
  (lr momentum : α) (_ : Tensor α s) : optim.MomentumSGD.State α s :=
  { lr := lr, momentum := momentum, momentumBuffer := Tensor.full s 0 }

/-- Momentum SGD's equations on a carrier with the sum `add`, the difference `sub` and the scaling
`scale`: the next buffer `b' = b μ + g` and the next parameters `p - b' lr`. -/
def optim.MomentumSGD.step {α T : Type} (add sub : T → T → T) (scale : T → α → T)
    (lr momentum : α) (momentumBuffer parameters gradients : T) : T × T :=
  let next := add (scale momentumBuffer momentum) gradients
  (next, sub parameters (scale next lr))

/-- One momentum-SGD step: `optim.MomentumSGD.step` on host tensors, whose buffer is
`optim.Optimizer.updateMomentumBuffer`. -/
def optim.MomentumSGD.update {α : Type} [Storage α] [Add α] [Sub α] [Mul α]
    {s : Shape}
    (state : optim.MomentumSGD.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.MomentumSGD.State α s) :=
  let next := optim.MomentumSGD.step (· + ·) (· - ·) Tensor.scale state.lr state.momentum
    state.momentumBuffer parameters gradients
  { state := { state with momentumBuffer := next.1 }
    parameters := next.2 }

/-- Momentum SGD at the learning rate `lr` and the coefficient `momentum` as an entrywise rule,
with the momentum buffer as its one state tensor. -/
def optim.MomentumSGD.rule {α T : Type} (lr momentum : α) : optim.Lanes.Rule α T where
  name := "momentum SGD"
  lr := lr
  slots := 1
  step lanes state parameters gradients :=
    let next := optim.MomentumSGD.step lanes.add lanes.sub lanes.scale lr momentum (state 0)
      parameters gradients
    (![next.1], next.2)

/-! ## AdaGrad -/

/--
AdaGrad state (per parameter tensor).

It stores an accumulator $G$ of squared gradients, of the same shape as the parameters. The
effective step size is scaled by $1/(\sqrt G+\varepsilon)$.

This is the diagonal case of eq. (5) in Duchi, Hazan and Singer,
$H_t=\delta I+\mathrm{diag}(G_t)^{1/2}$, with their $\delta$ as `eps`, outside the root as in
`torch.optim.Adagrad`. Our zero start is torch's default `initial_accumulator_value=0`.
-/
structure optim.Adagrad.State (α : Type) [Storage α] (s : Shape) where
  /-- Base learning rate. -/
  lr : α
  /-- Numerical stability constant $\varepsilon$. -/
  eps : α
  /-- Accumulated squared gradients. -/
  squaredGradientSum : Tensor α s

/-- Initialize AdaGrad with a zero accumulator. -/
def optim.Adagrad.init {α : Type} [Storage α] [Zero α] {s : Shape}
  (lr eps : α) (_ : Tensor α s) : optim.Adagrad.State α s :=
  { lr, eps, squaredGradientSum := Tensor.full s 0 }

/-- AdaGrad's equations on a carrier: the next sum `G' = G + g²` and the next parameters
`p - (g / (√G' + ε)) lr` (`normalizedUpdate`). -/
def optim.Adagrad.step {α T : Type} (lanes : optim.Lanes α T) (lr eps : α)
    (squaredGradientSum parameters gradients : T) : T × T :=
  let next := lanes.add squaredGradientSum (lanes.square gradients)
  (next, lanes.sub parameters (lanes.normalizedUpdate lr eps gradients (lanes.sqrt next)))

/-- One AdaGrad step: `optim.Adagrad.step` on host tensors. -/
def optim.Adagrad.update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.Adagrad.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.Adagrad.State α s) :=
  let next := optim.Adagrad.step (optim.Lanes.tensor s) state.lr state.eps
    state.squaredGradientSum parameters gradients
  { state := { state with squaredGradientSum := next.1 }
    parameters := next.2 }

/-- AdaGrad at `lr` and `eps` as an entrywise rule, with the sum of squared gradients as its one
state tensor. -/
def optim.Adagrad.rule {α T : Type} (lr eps : α) : optim.Lanes.Rule α T where
  name := "AdaGrad"
  lr := lr
  slots := 1
  step lanes state parameters gradients :=
    let next := optim.Adagrad.step lanes lr eps (state 0) parameters gradients
    (![next.1], next.2)

/-! ## RMSProp -/

/--
RMSProp state (per parameter tensor).

It stores an exponential moving average of squared gradients.

We took the update from Hinton's lecture 6e slide, which credits Tijmen Tieleman (unpublished),
weights the mean square 0.9 and 0.1 and adds no $\varepsilon$. Ours adds `eps` after the
square root, where `torch.optim.RMSprop` adds its `eps`.
-/
structure optim.RMSprop.State (α : Type) [Storage α] (s : Shape) where
  /-- Learning rate. -/
  lr : α
  /-- Decay coefficient of the EMA of $g^2$, PyTorch's `alpha`. -/
  alpha : α
  /-- Numerical stability constant $\varepsilon$. -/
  eps : α
  /-- EMA of squared gradients. -/
  squaredGradientAverage : Tensor α s

/-- Initialize RMSProp with a zero average of squared gradients. -/
def optim.RMSprop.init {α : Type} [Storage α] [Zero α] {s : Shape}
  (lr alpha eps : α) (_ : Tensor α s) : optim.RMSprop.State α s :=
  { lr, alpha, eps, squaredGradientAverage := Tensor.full s 0 }

/-- RMSProp's equations on a carrier: the next average `v' = v α + g² (1 - α)` (`weightedSquare`)
and the next parameters `p - (g / (√v' + ε)) lr` (`normalizedUpdate`). -/
def optim.RMSprop.step {α T : Type} [One α] [Sub α] (lanes : optim.Lanes α T) (lr alpha eps : α)
    (squaredGradientAverage parameters gradients : T) : T × T :=
  let next := lanes.add (lanes.scale squaredGradientAverage alpha)
    (lanes.weightedSquare gradients (1 - alpha))
  (next, lanes.sub parameters (lanes.normalizedUpdate lr eps gradients (lanes.sqrt next)))

/-- One RMSProp step: `optim.RMSprop.step` on host tensors. -/
def optim.RMSprop.update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.RMSprop.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.RMSprop.State α s) :=
  let next := optim.RMSprop.step (optim.Lanes.tensor s) state.lr state.alpha state.eps
    state.squaredGradientAverage parameters gradients
  { state := { state with squaredGradientAverage := next.1 }
    parameters := next.2 }

/-- RMSProp at `lr`, `alpha` and `eps` as an entrywise rule, with the average of squared gradients
as its one state tensor. -/
def optim.RMSprop.rule {α T : Type} [One α] [Sub α] (lr alpha eps : α) :
    optim.Lanes.Rule α T where
  name := "RMSProp"
  lr := lr
  slots := 1
  step lanes state parameters gradients :=
    let next := optim.RMSprop.step lanes lr alpha eps (state 0) parameters gradients
    (![next.1], next.2)

/-! ## Adam -/

/--
Adam state (per parameter tensor).

It stores first and second moment averages, a step counter and certified bias-correction powers.
The default `powers` is `Powers.compute`, so a state created at a nonzero step gets the powers
of the recurrence. A record update that changes either beta or the counter must also set `powers`
to `Powers.compute` at the updated values, and updates to other fields keep the cache.
-/
structure optim.Adam.State (α : Type) [Storage α] [One α] [Mul α] (s : Shape) where
  /-- Learning rate. -/
  lr : α
  /-- First moment decay $\beta_1$. -/
  beta1 : α
  /-- Second moment decay $\beta_2$. -/
  beta2 : α
  /-- Numerical stability constant $\varepsilon$. -/
  eps : α
  /-- First moment EMA. -/
  firstMoment : Tensor α s
  /-- Second moment EMA. -/
  secondMoment : Tensor α s
  /-- Step counter (used for bias correction). -/
  stepCount : Nat
  /-- Cached powers for these coefficients and this counter. -/
  powers : Powers beta1 beta2 stepCount := Powers.compute beta1 beta2 stepCount

/-- Initialize Adam with zero moments and a zero step count. -/
def optim.Adam.init {α : Type} [Storage α] [Zero α] [One α] [Mul α] {s : Shape}
  (lr beta1 beta2 eps : α) (_ : Tensor α s) : optim.Adam.State α s :=
  { lr, beta1, beta2, eps
    firstMoment := Tensor.full s 0
    secondMoment := Tensor.full s 0
    stepCount := 0 }

/--
One Adam step.

Elementwise, with $t$ the updated step count:

- $m\gets\beta_1m+(1-\beta_1)g$,
- $v\gets\beta_2v+(1-\beta_2)g^2$,
- $\widehat m\gets m/(1-\beta_1^t)$,
- $\widehat v\gets v/(1-\beta_2^t)$,
- $p\gets p-\mathtt{lr}\,\widehat m/(\sqrt{\widehat v}+\varepsilon)$.

We copied these five lines by hand from Algorithm 1 of the Adam paper, with `lr` for its $\alpha$.
The $\varepsilon$ placement matches Kingma and Ba: it is added after $\sqrt{\widehat v}$.
Weighted squares, moment corrections and the corrected square root avoid unnecessary overflow.
The learning rate is applied after normalization, and supported scalars replay the finite
coefficient trees when that product or the quotient loses range
(`optim.Optimizer.normalizedUpdate`). Stored moments and final updates can overflow the chosen
scalar format.
-/
def optim.Adam.update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.Adam.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.Adam.State α s) :=
  let nextStepCount := state.stepCount + 1
  let nextPowers := state.powers.advance
  let nextFirstMoment :=
    Tensor.scale state.firstMoment state.beta1 +
      Tensor.scale gradients (1 - state.beta1)
  let nextSecondMoment :=
    Tensor.scale state.secondMoment state.beta2 +
      optim.Optimizer.weightedSquare gradients (1 - state.beta2)
  let correctedFirstMoment :=
    optim.Optimizer.correctMoment nextFirstMoment (1 - nextPowers.first)
  let correctedRoot :=
    optim.Optimizer.correctedRMS nextSecondMoment (1 - nextPowers.second)
  { state :=
      { state with
        firstMoment := nextFirstMoment
        secondMoment := nextSecondMoment
        stepCount := nextStepCount
        powers := nextPowers }
    parameters :=
      parameters -
        optim.Optimizer.normalizedUpdate state.lr state.eps correctedFirstMoment correctedRoot }

/-- Adam increments its step counter by one on every update. -/
@[simp] theorem optim.Adam.update_stepCount {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.Adam.State α s) (parameters gradients : Tensor α s) :
    (optim.Adam.update state parameters gradients).state.stepCount =
      state.stepCount + 1 := rfl

/-! ## AdamW -/

/--
AdamW state (per parameter tensor).

AdamW is “Adam + decoupled weight decay”: the decay acts on the parameters as a separate term, and
the gradient that feeds the moments carries no decay. The state is an `optim.Adam.State` with the
decay coefficient, and its certified powers follow `optim.Adam.State`, so replacing either beta or
the counter also requires `powers := optim.Adam.Powers.compute` at the updated values.
-/
structure optim.AdamW.State (α : Type) [Storage α] [One α] [Mul α] (s : Shape)
    extends optim.Adam.State α s where
  /-- Weight decay coefficient `wd`. -/
  weightDecay : α

/-- Initialize AdamW state for a parameter tensor (moments start at `0`). -/
def optim.AdamW.init {α : Type} [Storage α] [Zero α] [One α] [Mul α] {s : Shape}
    (lr weightDecay beta1 beta2 eps : α) (parameters : Tensor α s) : optim.AdamW.State α s :=
  { toState := optim.Adam.init lr beta1 beta2 eps parameters, weightDecay }

/--
One AdamW step.

It follows the decoupled form of the AdamW paper:
- apply weight decay to the parameters (`p ← p - lr * wd * p`, `optim.Optimizer.decoupledDecay`,
  which keeps `p` at `wd = 0`),
- apply the canonical Adam update to the decayed parameters, using the *raw* gradient `g`,
- keep the AdamW decay coefficient with the updated moments and powers.

`torch.optim.AdamW` orders a single step the same way.

Line 12 of the paper's Algorithm 2 subtracts $\eta_t\lambda\theta_{t-1}$ with `lr` in the role of
$\eta_t\alpha$, so our `wd` is their $\lambda/\alpha$, and torch's default `weight_decay=0.01` at
`lr=1e-3` is their $\lambda=10^{-5}$ when $\eta_t=1$. At `wd = 0` the decay is skipped, as torch
skips its `1 - lr * weight_decay` factor, so the step is Adam's at every scalar, `±∞` and `-0`
included (`optim.AdamW.update_parameters_eq_adam`); `TorchLeanTest.CUDA.Trainer.checkAdamSpec`
tests the CUDA AdamW's bit patterns at those values.
-/
def optim.AdamW.update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.AdamW.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.AdamW.State α s) :=
  let result := optim.Adam.update state.toState
    (optim.Optimizer.decoupledDecay state.lr state.weightDecay parameters) gradients
  { state := { state with toState := result.state }
    parameters := result.parameters }

/-- AdamW increments its step counter by one on every update. -/
@[simp] theorem optim.AdamW.update_stepCount {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.AdamW.State α s) (parameters gradients : Tensor α s) :
    (optim.AdamW.update state parameters gradients).state.stepCount =
      state.stepCount + 1 := rfl

/-! ## Adadelta -/

/--
Adadelta state (per parameter tensor).

It stores two EMAs:
- `squaredGradientAverage`,
- `squaredUpdateAverage`.
-/
structure optim.Adadelta.State (α : Type) [Storage α] (s : Shape) where
  /-- Learning rate. Zeiler's update has none, which corresponds to `1`. -/
  lr : α
  /-- Decay coefficient $\rho$. -/
  rho : α
  /-- Numerical stability constant $\varepsilon$. -/
  eps : α
  /-- EMA of squared gradients. -/
  squaredGradientAverage : Tensor α s
  /-- EMA of squared updates. -/
  squaredUpdateAverage : Tensor α s

/-- Initialize Adadelta state for a parameter tensor (EMAs start at `0`). -/
def optim.Adadelta.init {α : Type} [Storage α] [Zero α] {s : Shape}
  (lr rho eps : α) (_ : Tensor α s) : optim.Adadelta.State α s :=
  { lr, rho, eps
    squaredGradientAverage := Tensor.full s 0
    squaredUpdateAverage := Tensor.full s 0 }

/-- Adadelta's equations on a carrier, in the order of `optim.Adadelta.update`: the next average of
squared gradients, the next average of squared updates and the next parameters. -/
def optim.Adadelta.step {α T : Type} [One α] [Sub α] (lanes : optim.Lanes α T) (lr rho eps : α)
    (squaredGradientAverage squaredUpdateAverage parameters gradients : T) : T × T × T :=
  let nextSquaredGradientAverage := lanes.add (lanes.scale squaredGradientAverage rho)
    (lanes.weightedSquare gradients (1 - rho))
  let ratio := lanes.div (lanes.shiftedRoot eps squaredUpdateAverage)
    (lanes.shiftedRoot eps nextSquaredGradientAverage)
  let parameterUpdate := lanes.mul ratio gradients
  let nextParameters := lanes.sub parameters (lanes.scale parameterUpdate lr)
  let nextSquaredUpdateAverage := lanes.add (lanes.scale squaredUpdateAverage rho)
    (lanes.weightedSquare parameterUpdate (1 - rho))
  (nextSquaredGradientAverage, nextSquaredUpdateAverage, nextParameters)

/--
One Adadelta step (`optim.Adadelta.step` on host tensors).

Elementwise equations:

- $v\gets\rho v+(1-\rho)g^2$,
- $\Delta p\gets
  \dfrac{\sqrt{u+\varepsilon}}{\sqrt{v+\varepsilon}}\odot g$,
- $p\gets p-\mathtt{lr}\,\Delta p$,
- $u\gets\rho u+(1-\rho)(\Delta p)^2$.

The $\varepsilon$ placement is inside the RMS terms, matching Zeiler's Adadelta update.
With `lr = 1` these lines are eq. (14) and Algorithm 1 of Zeiler (2012). For any other `lr` we
follow `torch.optim.Adadelta`, which also feeds the unscaled $\Delta p$ into the update average.
-/
def optim.Adadelta.update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : optim.Adadelta.State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (optim.Adadelta.State α s) :=
  let next := optim.Adadelta.step (optim.Lanes.tensor s) state.lr state.rho state.eps
    state.squaredGradientAverage state.squaredUpdateAverage parameters gradients
  { state :=
      { state with
        squaredGradientAverage := next.1
        squaredUpdateAverage := next.2.1 }
    parameters := next.2.2 }

/-- Adadelta at `lr`, `rho` and `eps` as an entrywise rule, with the averages of squared
gradients and of squared updates as its two state tensors, in that order. -/
def optim.Adadelta.rule {α T : Type} [One α] [Sub α] (lr rho eps : α) :
    optim.Lanes.Rule α T where
  name := "Adadelta"
  lr := lr
  slots := 2
  step lanes state parameters gradients :=
    let next := optim.Adadelta.step lanes lr rho eps (state 0) (state 1) parameters gradients
    (![next.1, next.2.1], next.2.2)

/-! ## GaLore-style projected SGD -/

namespace optim.GaLore

/--
A shape-safe gradient projector.

GaLore-style training periodically builds a low-rank subspace for a large matrix parameter,
projects the gradient into that subspace, runs a base optimizer there, and lifts the update back to
the original parameter shape. The record holds only the two maps, and computing or refreshing a
projector, the costly part, is left to the caller.
-/
structure Projector (α : Type) [Storage α] (full low : Shape) where
  /-- Project a full gradient into the low-rank optimizer space. -/
  project : Tensor α full → Tensor α low
  /-- Lift a low-rank update back to the full parameter shape. -/
  lift : Tensor α low → Tensor α full

/-- Identity projector, used when projected SGD is requested without a projection backend. -/
def Projector.id {α : Type} [Storage α] {s : Shape} : Projector α s s :=
  { project := fun x => x, lift := fun x => x }

/--
GaLore-style projected SGD state for one tensor.

It holds the learning rate and the projector, which `optim.GaLore.update` leaves unchanged. Full
GaLore also needs a refresh schedule and a way to build projectors for large matrix parameters,
which lie outside this state.
-/
structure SGDState (α : Type) [Storage α] (full low : Shape) where
  /-- Learning rate used after the gradient has been projected and lifted. -/
  lr : α
  /-- Current gradient projector. -/
  projector : Projector α full low

/-- One projected-SGD update: `p ← p - lift(project(g)) * lr`.

We wrote it by hand as the SGD case of Algorithm 1 in Zhao et al. (2024), scaling by `lr` after
the lift, the same step whenever `lift` is linear. Their Algorithm 2 runs Adam in the compact space
and multiplies the lifted step by a scale $\alpha$, which a `lift` can carry. -/
def update {α : Type} [Storage α] [Sub α] [Mul α]
    {full low : Shape} (state : SGDState α full low)
    (parameters gradients : Tensor α full) :
    optim.Step α full (SGDState α full low) :=
  { state := state
    parameters :=
      parameters -
        (Tensor.scale
          (state.projector.lift (state.projector.project gradients))
          state.lr) }

/-- Projected SGD with the identity projector gives the parameters of SGD with the same learning
rate, at every scalar type. -/
theorem update_parameters_eq_sgd {α : Type} [Storage α] [Sub α] [Mul α]
    {s : Shape} (lr : α) (parameters gradients : Tensor α s) :
    (update { lr := lr, projector := Projector.id } parameters gradients).parameters =
      (optim.SGD.update { lr := lr } parameters gradients).parameters :=
  rfl

end optim.GaLore

/-! ## Muon-style orthogonalized momentum -/

namespace optim.Muon

/--
Orthogonalization backend for a matrix-shaped update.

Muon uses a momentum buffer and then replaces the raw momentum direction by an approximately
orthogonalized update, commonly via Newton-Schulz iterations. The backend is a field of the state,
so one update rule serves different orthogonalization algorithms.
-/
structure Orthogonalizer (α : Type) [Storage α] (s : Shape) where
  /-- Convert a momentum buffer into the direction used for the parameter update. -/
  apply : Tensor α s → Tensor α s

/-- The identity orthogonalizer. `NewtonSchulz.orthogonalizer` uses it for every parameter that is
not a matrix, and with it and `nesterov := false` a Muon step moves the parameters as momentum SGD
does. -/
def Orthogonalizer.id {α : Type} [Storage α] {s : Shape} :
    Orthogonalizer α s :=
  { apply := fun x => x }

/--
Coefficients $(a, b, c)$ of the odd Newton-Schulz polynomial $p(s)=as+bs^3+cs^5$ used by
Muon-style orthogonalization.

The column-oriented step is $X\mapsto aX+bX(X^\mathsf{T}X)+cX(X^\mathsf{T}X)^2$, which matches the
$Q^\mathsf{T}Q$ certificate `HasExactColumnGram`. One step takes a matrix $Q$ with orthonormal
columns to $(a+b+c)Q$, and $sQ$ to $p(s)Q$ (`optim.Muon.columnStep_eq_scale`,
`optim.Muon.columnStep_scale`). Muon's tuned quintic $(3.4445, -4.7750, 2.0315)$ sums to $0.701$,
the classical cubic $(3/2, -1/2, 0)$ to one. That sum is a fact about one step on such a $Q$.
`optim.Muon.newtonSchulz` first divides by the Frobenius norm plus $\varepsilon$, which is
$\sqrt n+\varepsilon$ for such a $Q$ with `n` columns, so over ℝ it returns $Q$ times the `steps`-th
iterate of $p$ at $1/(\sqrt n+\varepsilon)$, whatever the sum
(`optim.Muon.newtonSchulz_of_hasExactColumnGram`, `optim.Muon.NewtonSchulz.gain`).
-/
structure NewtonSchulz.Coeffs (α : Type) where
  /-- Linear coefficient. -/
  a : α
  /-- Cubic coefficient. -/
  b : α
  /-- Quintic coefficient. -/
  c : α
  deriving BEq

/-- Muon's orthogonalization: the quintic, how many times it is applied, and the guard added to
the Frobenius norm when the matrix is first normalized. -/
structure NewtonSchulz.Config (α : Type) extends NewtonSchulz.Coeffs α where
  /-- Number of iterations. -/
  steps : ℕ
  /-- Added to the Frobenius norm before dividing by it. -/
  eps : α
  deriving BEq

/-- The orthogonalization of Jordan et al. (2024): $a=3.4445$, $b=-4.7750$, $c=2.0315$,
`steps` iterations, and $\varepsilon=10^{-7}$. -/
def NewtonSchulz.tunedQuintic {α : Type} [RatCast α] (steps : ℕ := 5) : NewtonSchulz.Config α :=
  { a := ((34445 / 10000 : ℚ) : α), b := ((-4775 / 1000 : ℚ) : α)
    c := ((20315 / 10000 : ℚ) : α), steps, eps := ((1 / 10000000 : ℚ) : α) }

section Steps

variable {α : Type} [Storage α] [Add α] [Mul α] [Zero α]

open TorchLean.Tensor (matmul permute)

/-- One iteration through the row Gram matrix $A=XX^\mathsf{T}$: $X\mapsto aX+(bA+cA^2)X$. -/
def rowStep {m n : ℕ} (coeffs : NewtonSchulz.Coeffs α) (X : Tensor α [m, n]) :
    Tensor α [m, n] :=
  let A : Tensor α [m, m] := matmul X (permute X (Shape.adjacentSwap [m, n] 0) [n, m])
  Tensor.scale X coeffs.a + matmul (Tensor.scale A coeffs.b + Tensor.scale (matmul A A) coeffs.c) X

/-- One iteration through the column Gram matrix $A=X^\mathsf{T}X$: $X\mapsto aX+X(bA+cA^2)$.
Over every commutative semiring it equals `rowStep` (`optim.Muon.rowStep_eq_columnStep`) and
$aX+bXA+c(XA)A$ (`optim.Muon.columnStep_eq`); in floating point the three round differently, and the
smaller Gram matrix is cheaper. -/
def columnStep {m n : ℕ} (coeffs : NewtonSchulz.Coeffs α) (X : Tensor α [m, n]) :
    Tensor α [m, n] :=
  let A : Tensor α [n, n] := matmul (permute X (Shape.adjacentSwap [m, n] 0) [n, m]) X
  Tensor.scale X coeffs.a + matmul X (Tensor.scale A coeffs.b + Tensor.scale (matmul A A) coeffs.c)

/-- `steps` Newton-Schulz iterations without normalization, each through the smaller Gram matrix:
`rowStep` when `m ≤ n`, square matrices included, and `columnStep` when `m > n`. `newtonSchulz`
runs it after normalizing. Over every commutative semiring each step equals the expanded form
$aX+bXG+c(XG)G$ (`optim.Muon.rowStep_eq_columnStep`, `optim.Muon.columnStep_eq`). In floating point
the three forms round differently, and `iter` evaluates `rowStep` or `columnStep`, never the
expanded form. -/
def NewtonSchulz.iter {m n : ℕ} (coeffs : NewtonSchulz.Coeffs α) (steps : ℕ) :
    Tensor α [m, n] → Tensor α [m, n] :=
  (if m ≤ n then rowStep coeffs else columnStep coeffs)^[steps]

end Steps

section NewtonSchulz

variable {α : Type} [Storage α] [Context α]

/-- $X/(\lVert X\rVert_F+\varepsilon)$. -/
def normalize {s : Shape} (eps : α) (X : Tensor α s) : Tensor α s :=
  Tensor.scale X (1 / (MathFunctions.sqrt (dot X X) + eps))

/-- Muon's orthogonalization of an `m × n` matrix: normalize it, then iterate through the smaller
Gram matrix (`NewtonSchulz.iter`), `rowStep` when `m ≤ n` and `columnStep` otherwise. -/
def newtonSchulz {m n : ℕ} (config : NewtonSchulz.Config α) (X : Tensor α [m, n]) :
    Tensor α [m, n] :=
  NewtonSchulz.iter config.toCoeffs config.steps (normalize config.eps X)

/-- Muon's direction for a parameter of shape `s`. An `m × n` matrix takes `newtonSchulz`, scaled
by $\sqrt{\max(1, m/n)}$ so that tall matrices move as far as square ones; any other shape keeps
its momentum direction. -/
def NewtonSchulz.orthogonalizer (config : NewtonSchulz.Config α) : (s : Shape) → Orthogonalizer α s
  | .dim m (.dim n .scalar) =>
    { apply := fun X =>
        Tensor.scale (newtonSchulz config X) (MathFunctions.sqrt (max 1 ((m : α) / (n : α)))) }
  | _ => Orthogonalizer.id

end NewtonSchulz

/-- How Muon orthogonalizes the update of a parameter of shape `s`: Newton-Schulz with a
configuration, which the state records so that a CUDA kernel can run it (`optim.Native.muon`), or a
caller's backend, which runs on the host. -/
inductive Backend (α : Type) [Storage α] (s : Shape) where
  /-- Newton-Schulz with this configuration, `NewtonSchulz.orthogonalizer config s`. -/
  | newtonSchulz (config : NewtonSchulz.Config α)
  /-- The caller's orthogonalizer. -/
  | custom (orthogonalizer : Orthogonalizer α s)

/-- The orthogonalizer of a backend: `NewtonSchulz.orthogonalizer config s` for
`.newtonSchulz config`. -/
def Backend.orthogonalizer {α : Type} [Storage α] [Context α] {s : Shape} :
    Backend α s → Orthogonalizer α s
  | .newtonSchulz config => NewtonSchulz.orthogonalizer config s
  | .custom orthogonalizer => orthogonalizer

/-- The Newton-Schulz configuration of a backend, `none` for a caller's backend. -/
def Backend.config? {α : Type} [Storage α] {s : Shape} :
    Backend α s → Option (NewtonSchulz.Config α)
  | .newtonSchulz config => some config
  | .custom _ => none

/-- Per-parameter state for Muon-style momentum: a momentum-SGD state with an orthogonalization
backend and a Nesterov flag. A Newton-Schulz backend is kept as its configuration, so a CUDA kernel
chosen from the state's settings (`optim.Native.muon`) runs the state's algorithm. -/
structure State (α : Type) [Storage α] (s : Shape)
    extends optim.MomentumSGD.State α s where
  /-- Backend that turns the momentum buffer into the update direction. -/
  backend : Backend α s
  /-- Orthogonalize the Nesterov look-ahead $g+\mu b$ instead of the buffer $b$. -/
  nesterov : Bool := false

/-- The orthogonalizer of the state's backend. -/
def State.orthogonalizer {α : Type} [Storage α] [Context α] {s : Shape} (state : State α s) :
    Orthogonalizer α s :=
  state.backend.orthogonalizer

/-- Initialize Muon-style state with a zero momentum buffer. -/
def init {α : Type} [Storage α] [Zero α] {s : Shape}
    (lr momentum : α) (backend : Backend α s)
    (parameters : Tensor α s) (nesterov : Bool := false) : State α s :=
  { toState := optim.MomentumSGD.init lr momentum parameters, backend, nesterov }

/-- The matrix Muon orthogonalizes, given the new momentum buffer `buffer` $b'=\mu b+g$: the
buffer, or with Nesterov momentum the look-ahead $\mu b'+g$. -/
def lookahead {α : Type} [Storage α] [Add α] [Mul α] {s : Shape}
    (state : State α s) (buffer gradients : Tensor α s) : Tensor α s :=
  if state.nesterov then
      optim.Optimizer.updateMomentumBuffer buffer state.momentum gradients else buffer

/--
One Muon-style update:
- update the momentum buffer,
- orthogonalize the buffer, or its Nesterov look-ahead (`lookahead`), with the state's backend
  (`State.orthogonalizer`),
- subtract the orthogonalized direction scaled by the learning rate.

For actual Muon, the backend is `.newtonSchulz config`: Newton-Schulz for matrix shapes
(`NewtonSchulz.orthogonalizer config s`) and the momentum direction for the rest.

With that backend and `nesterov := false` these are lines 4 to 6 of Algorithm 2 in Jordan et al.
(2024), `lr` for $\eta$ and `momentum` for $\mu$. Their post finds Nesterov-style momentum a bit
better in every case they tested; `nesterov := true` orthogonalizes the look-ahead $\mu b'+g$
(`lookahead`) instead of the buffer.
-/
def update {α : Type} [Storage α] [Context α] {s : Shape}
    (state : State α s) (parameters gradients : Tensor α s) :
    optim.Step α s (State α s) :=
  let buffer := optim.Optimizer.updateMomentumBuffer state.momentumBuffer state.momentum gradients
  let direction := state.orthogonalizer.apply (lookahead state buffer gradients)
  { state := { state with momentumBuffer := buffer }
    parameters := parameters - Tensor.scale direction state.lr }

end optim.Muon

end TorchLean

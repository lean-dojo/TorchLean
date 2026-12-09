/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Sequential

/-!
# Autograd Policy-Gradient Objectives

Differentiable policy-gradient and actor-critic helpers written against TorchLean's backend-generic
`Ops` interface, so they run under:

- the eager runtime backend (imperative autograd, GPU-capable), and
- typed graph execution (recorded graph and proof tooling).

The module sits in the RL runtime because these are RL objectives that happen to be differentiable
through TorchLean. It is the autograd companion of
`TorchLean.NN.RL.PolicyGradient`, whose pure helpers work with concrete spec
tensors (`Tensor α s`). The helpers here work with backend refs (`Ref (m := m) (α := α) s`), so
autograd can differentiate the objectives.

## Action Encoding

We assume categorical (finite-action) policies parameterized by logits. A sampled action is a
`Fin nActions` index carried as non-differentiable data, so an out-of-range action is
unrepresentable. The selected log-probability is read from the log-softmax by
the gather of `Loss.nll` without a reduction, and the pure helpers of
`TorchLean.NN.RL.PolicyGradient` run the same program through the pure
interpreter.

## Log policies

`PolicyGradient.LogPolicy` selects how an objective computes, from the log-softmax `L` of the
logits, the log-probabilities `ℓ` it uses and the weights `w` of the entropy terms:

- `unclamped`: `ℓ = L` and `w = exp L`. In the entropy a non-finite factor reads as `0`
  (`Op.nanToNum`, whose pullback is `0` there), so an action of probability zero adds `0` and no
  `0 * -∞`; at every finite factor this is the identity, and over ℝ everywhere.
- `clampProbability ε`: `w = clamp (softmax z) ε (1 - ε)`, not renormalized, and `ℓ = log w`.
- `clampLog b`: `ℓ = clamp L (-b) b` and `w = exp L`. A bound that the carrier rounds to an
  infinity clamps nothing, so the entropy of a zero probability is NaN again.

`logProb`, `reinforceLoss` and `entropy` take a policy, `unclamped` by default, and
`reinforceLoss` and `entropy` a batch reduction, the mean by default. The single-sample helpers of
`TorchLean.NN.RL.PolicyGradient` are these programs run by the pure interpreter on a batch of one,
so a policy and its values are the same on the tape and off it.

We matched `torch.distributions.Categorical` (PyTorch 2.8 docs) by hand. `logProb` reads
the log-softmax at the action, as its `log_prob` does. Torch's `entropy` clamps the same log factor
from below at the dtype's most negative finite value, which changes only the factor `-∞` of an
action of probability zero, whose term it makes `0`. The unclamped entropy here replaces that
factor by `0`, so its terms are torch's at every carrier without a carrier-dependent bound. Torch
returns one entropy per row, which the reduction sums or averages. `PPO.Autograd.objective` is
eq. (7) of Schulman et al. (2017) per sample, and `loss` is their eq. (9), negated and averaged
over the batch, at one configuration `PPO.Autograd.LossConfig` that the single-sample `PPO.loss`
reads too. Its defaults `clipEps = 1/5` and `entropyCoef = 1/100` are the $\epsilon = 0.2$ of
their Section 3 and the $c_2 = 0.01$ of their Table 5. The $c_1$ of that table is 1, twice our
`valueCoef`. We found no test that runs these objectives against PyTorch.

## REINFORCE

`reinforceLoss` at the mean and unclamped is $-\frac1N \sum_i G_i \log \pi(a_i \mid s_i)$, whose
gradient is the REINFORCE estimate of Williams (1992). The gradient bandit of Sutton and Barto
(Section 2.8) is REINFORCE on one-step episodes with the mean reward as baseline:
`Bandits.PreferenceState.update` takes one SGD step on this loss over the preferences, with the
gradient from the tape. The A2C and PPO
objectives below replace the log-probability by the ratio to the collecting policy, whose
gradient at that policy is the same (`RL.PolicyGradient.hasFDerivAt_importanceRatio_mul`).

## A2C

`clipEps := none` drops the clip and leaves the surrogate $r_t A_t$, their eq. (6). At the
parameters that collected the batch the ratio is one and its gradient is that of the
log-probability, so one gradient step on $r_t A_t$ is the policy step $A_t \nabla \log \pi$ of the
advantage actor-critic of Mnih et al. (2016), Algorithm S3
(`RL.PolicyGradient.hasFDerivAt_importanceRatio_mul`). `PPO.train` runs A2C with one epoch,
`lam = 1` and no advantage normalization (`PPO.TrainConfig`). Mnih et al. weight the entropy by
$\beta = 0.01$, our default `entropyCoef`; Stable-Baselines3's `A2C` takes `vf_coef = 0.5`, our
default `valueCoef`.

## Primary References

- Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement
  Learning" (1992), Machine Learning 8(3-4):229-256: https://doi.org/10.1023/A:1022672621406
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), Chapters 12 and 13:
  http://incompleteideas.net/book/the-book-2nd.html
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
  (2015), ICLR 2016: https://arxiv.org/abs/1506.02438
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017), arXiv:1707.06347, Section 3,
  eqs. (7) and (9) and Table 5: https://arxiv.org/abs/1707.06347
- Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning" (2016), ICML 2016,
  Algorithm S3: https://arxiv.org/abs/1602.01783
- Stable-Baselines3 `A2C` documentation:
  https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html
- `torch.distributions.Categorical` (PyTorch 2.8 docs), `log_prob` and `entropy`:
  https://docs.pytorch.org/docs/2.8/distributions.html
-/

@[expose] public section

namespace TorchLean
namespace RL

/--
How a categorical objective computes, from the log-softmax `L` of logits `z`, the
log-probabilities `ℓ` of the policy `softmax z` and the weights `w` of its entropy
`-Σ_a w(a) ℓ(a)`.
-/
inductive PolicyGradient.LogPolicy (α : Type) where
  /-- `ℓ = L` and `w = exp L`. The entropy replaces a non-finite factor by `0`, so an action of
  probability zero adds `0`. -/
  | unclamped
  /-- `w = clamp (softmax z) epsilon (1 - epsilon)`, not renormalized, and `ℓ = log w`. -/
  | clampProbability (epsilon : α)
  /-- `ℓ = clamp L (-bound) bound` and `w = exp L`. -/
  | clampLog (bound : α)

/-- The policy whose parameter is `f` of `policy`'s, as `LossConfig` casts a rational one. -/
def PolicyGradient.LogPolicy.map {α β : Type} (f : α → β) :
    PolicyGradient.LogPolicy α → PolicyGradient.LogPolicy β
  | .unclamped => .unclamped
  | .clampProbability epsilon => .clampProbability (f epsilon)
  | .clampLog bound => .clampLog (f bound)

variable {α : Type} [Storage α] [Context α]

/-! ## Log-probabilities and entropy (batched) -/

/-- `x` clamped into `[lo, hi]` by `Op.clamp`, the bounds frozen. -/
def PolicyGradient.Autograd.clampInto
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {s : Shape}
    (lo hi : α) (x : Ops.Ref (m := m) (α := α) s) : m (Ops.Ref (m := m) (α := α) s) :=
  Ops.apply (m := m) (α := α) (.clamp (s := s))
    (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar lo)),
      .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar hi)), ())

/--
The log factors `ℓ` of `policy` (`PolicyGradient.LogPolicy`) at every row and action of `logits`:
the log-softmax along the action axis, `log (clamp (softmax z) ε (1 - ε))`, or the log-softmax
clamped into `[-b, b]`.

Input and output shape: `(N × A)`.
-/
def PolicyGradient.Autograd.logFactors
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (logits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (policy : PolicyGradient.LogPolicy α := .unclamped) :
    m (Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar))) := do
  let s : Shape := .dim batch (.dim nActions .scalar)
  let _ : Shape.IsPositive s := by infer_instance
  let _ : Shape.NonemptyAxis 1 s :=
    Shape.nonemptyAxis_of_lt_rank (by simp [s])
  match policy with
  | .unclamped =>
    Ops.apply (m := m) (α := α) (.logSoftmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
  | .clampProbability epsilon => do
    let probs ← Ops.apply (m := m) (α := α)
        (.softmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
    let clamped ← PolicyGradient.Autograd.clampInto (m := m) epsilon (1 - epsilon) probs
    Ops.apply (m := m) (α := α) (.log (s := s)) (clamped, ())
  | .clampLog bound => do
    let logp ← Ops.apply (m := m) (α := α)
        (.logSoftmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
    PolicyGradient.Autograd.clampInto (m := m) (-bound) bound logp

/--
Per-sample selected log factor `ℓ_i(a_i)` of `policy` (`logFactors`), by default the
log-probability `log_softmax(logits)[i, actions[i]]`: read at each action by the gather of
`Loss.nll` without a reduction and negated, which is exact.

Input shapes: `logits : (N × A)` and the actions `(N)` as data. Output shape: `(N)`.

Only the selected entry is read, so an unselected `-inf` logit reaches neither the value nor the
gradient. `PolicyGradient.logProb` runs this program through the pure interpreter. The eager CPU
tape and the typed graph evaluate each operator by its `Op.rule?` rule, as the pure interpreter
does, while the eager CUDA tape runs LibTorch kernels, whose values need not agree with those bit
for bit.
-/
def PolicyGradient.Autograd.logProb
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (logits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (actions : Ops.DataRef (m := m) (α := α) (Fin nActions) [batch])
    (policy : PolicyGradient.LogPolicy α := .unclamped) :
    m (Ops.Ref (m := m) (α := α) (.dim batch .scalar)) := do
  let logp ← PolicyGradient.Autograd.logFactors (m := m) (α := α) logits policy
  let negated ← Loss.nll (m := m) (α := α) (leading := [batch])
    (trailing := []) (classes := nActions) 1 rfl logp actions (reduction := none)
  Ops.apply (m := m) (α := α) (.scale (s := [batch]))
      (negated, .data (Ops.dataConst (m := m) (α := α)
        (Tensor.scalar (-1))), ())

/--
REINFORCE loss `-reduce_i (ℓ_i * G_i)` of a batch of sampled actions, their selected log factors
`ℓ_i` of `policy` (`logProb`) and their returns `G_i`, the mean by default: the loss whose gradient
is the REINFORCE step, eq. (13.8) of Sutton and Barto, and with a baseline subtracted from the
return their eq. (13.11) (Williams 1992).

Input shapes: `logits : (N × A)`, the actions `(N)` as data and `returns : (N)`. Output: scalar.

Unclamped, at the mean, its gradient with respect to the logits of row `i` is
`-(G_i / N) (onehot(a_i) - softmax(logits_i))`, so one SGD step of size `η` on a single row adds
`η G (onehot(a) - π)` to the logits, the gradient-bandit step (2.12) of Sutton and Barto, which
`Bandits.PreferenceState.update` takes. A clamped policy has derivative zero where its clamp
saturates.
-/
def PolicyGradient.Autograd.reinforceLoss
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (logits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (actions : Ops.DataRef (m := m) (α := α) (Fin nActions) [batch])
    (returns : Ops.Ref (m := m) (α := α) (.dim batch .scalar))
    (policy : PolicyGradient.LogPolicy α := .unclamped)
    (reduction : Loss.Reduction := .mean) :
    m (Ops.Ref (m := m) (α := α) Shape.scalar) := do
  let sVec : Shape := .dim batch .scalar
  let logp ← PolicyGradient.Autograd.logProb (m := m) (α := α) logits actions policy
  let weighted ← Ops.apply (m := m) (α := α) (.mul (s := sVec)) (logp, returns, ())
  let reduced ← Loss.reduce (m := m) (α := α) (s := sVec) weighted reduction
  Ops.apply (m := m) (α := α) (.scale (s := Shape.scalar))
      (reduced, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1))), ())

/--
Categorical entropy `-Σ_a w_i(a) ℓ_i(a)` of each row under `policy` (`PolicyGradient.LogPolicy`),
reduced over the batch, the mean by default.

Input shape `(N × A)`, output scalar.

Unclamped it is the Shannon entropy of each row, with `0 log 0 = 0`: the weights are
`exp (logSoftmax z)` and a non-finite log factor reads as `0` (`Op.nanToNum`), so a logit `-∞`
gives the term `0` and the pullback `0` at every carrier, binary16 included, and a row whose
log-softmax is NaN stays NaN through its weight. `clampProbability ε` is the previous
single-sample `PolicyGradient.entropy`, with the clamped probabilities as both weights and log
inputs, not renormalized, so for positive `ε` it can differ from the Shannon entropy.
`clampLog b` is the previous form of this function at `b = 10^30`, which clamps nothing in
binary16, where `10^30` rounds to `+∞`.
-/
def PolicyGradient.Autograd.entropy
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (logits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (policy : PolicyGradient.LogPolicy α := .unclamped)
    (reduction : Loss.Reduction := .mean) :
    m (Ops.Ref (m := m) (α := α) Shape.scalar) := do
  let s : Shape := .dim batch (.dim nActions .scalar)
  let _ : Shape.IsPositive s := by infer_instance
  let _ : Shape.NonemptyAxis 1 s :=
    Shape.nonemptyAxis_of_lt_rank (by simp [s])
  let (weights, factors) ← match policy with
    | .unclamped => do
      let logp ← Ops.apply (m := m) (α := α)
          (.logSoftmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
      let weights ← Ops.apply (m := m) (α := α) (.exp (s := s)) (logp, ())
      let zero := Ops.dataConst (m := m) (α := α) (Tensor.scalar (0 : α))
      let factors ← Ops.apply (m := m) (α := α) (.nanToNum (s := s))
          (logp, .data zero, .data zero, .data zero, ())
      pure (weights, factors)
    | .clampProbability epsilon => do
      let probs ← Ops.apply (m := m) (α := α)
          (.softmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
      let weights ← PolicyGradient.Autograd.clampInto (m := m) epsilon (1 - epsilon) probs
      let factors ← Ops.apply (m := m) (α := α) (.log (s := s)) (weights, ())
      pure (weights, factors)
    | .clampLog bound => do
      let logp ← Ops.apply (m := m) (α := α)
          (.logSoftmax (s := s) ⟨1, Shape.AxisInBounds.proof⟩) (logits, ())
      let weights ← Ops.apply (m := m) (α := α) (.exp (s := s)) (logp, ())
      let factors ← PolicyGradient.Autograd.clampInto (m := m) (-bound) bound logp
      pure (weights, factors)
  let terms ← Ops.apply (m := m) (α := α) (.mul (s := s)) (weights, factors, ())
  let sumActions ←
      (Ops.Ref.cast (Shape.reduce_singleton s ⟨1, Shape.AxisInBounds.proof⟩) <$>
        nn.functional.sum (m := m) (α := α) terms (some [⟨1, Shape.AxisInBounds.proof⟩]))
  let entropyVec ← Ops.apply (m := m) (α := α)
      (.scale (s := .dim batch .scalar))
      (sumActions, .data
        (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1))), ())
  Loss.reduce (m := m) (α := α) (s := .dim batch .scalar) entropyVec reduction

/-! ## PPO (batched) -/

namespace PPO.Autograd

open PolicyGradient.Autograd (entropy logProb)

/-- The configuration of the PPO loss, which `loss` on the tape, the single-sample `PPO.loss` and
`objectiveDef` read: rational, so that one configuration serves every scalar, which casts it in.
The defaults are PPO's; `clipEps := none` gives A2C's surrogate. -/
structure LossConfig where
  /-- The clip range `ε` of the surrogate, or `none` for the unclipped surrogate `r A`. -/
  clipEps : Option ℚ := some (1 / 5)
  /-- The weight `c_v` of the value loss. -/
  valueCoef : ℚ := 1 / 2
  /-- The weight `c_e` of the entropy bonus. -/
  entropyCoef : ℚ := 1 / 100
  /-- How the entropy bonus reads the policy's logarithms (`PolicyGradient.LogPolicy`). -/
  entropyPolicy : PolicyGradient.LogPolicy ℚ := .unclamped

/--
PPO surrogate objective (the thing to maximize), computed per sample: with `clipEps = some ε`

`L_clip_i = min(r_i * A_i, clip(r_i, 1-ε, 1+ε) * A_i)`,

and with `clipEps = none` the unclipped `L_i = r_i * A_i` of A2C, where
`r_i = exp(logπ_new(a_i|s_i) - logπ_old(a_i|s_i))`, with the new log-probability from
`logProb`. When the interpreter running this objective reproduces bit for bit the logits
`PPO.collect` used and the `PolicyGradient.logProb` value it cached, the ratio at unchanged
parameters is that of a value with itself, which for a finite value decodes to exactly one at IEEE
configured formats (`RL.PolicyGradient.toReal_importanceRatio_self`). The eager CPU tape and the
typed graph evaluate the `Op.rule?` rules the pure interpreter evaluates. The eager CUDA tape runs
LibTorch kernels, so under `--device cuda` the ratio at unchanged parameters need not be exactly
one.
-/
def objective
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (newLogits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (actions : Ops.DataRef (m := m) (α := α) (Fin nActions) [batch])
    (oldLogProb : Ops.Ref (m := m) (α := α) (.dim batch .scalar))
    (advantage : Ops.Ref (m := m) (α := α) (.dim batch .scalar))
    (clipEps : Option α) :
    m (Ops.Ref (m := m) (α := α) (.dim batch .scalar)) := do
  let sVec : Shape := .dim batch .scalar
  let newLogProb ←
    logProb (m := m) (α := α) (batch := batch) (nActions := nActions)
      newLogits actions
  let diff ← Ops.apply (m := m) (α := α) (.sub (s := sVec))
      (newLogProb, oldLogProb, ())
  let ratio ← Ops.apply (m := m) (α := α) (.exp (s := sVec)) (diff, ())
  match clipEps with
  | none => Ops.apply (m := m) (α := α) (.mul (s := sVec)) (ratio, advantage, ())
  | some clipEps =>
    let clippedRatio ←
      Ops.apply (m := m) (α := α) (.clamp (s := sVec))
          (ratio, .data
            (Ops.dataConst (m := m) (α := α)
              (Tensor.scalar ((1 : α) - clipEps))), .data
            (Ops.dataConst (m := m) (α := α)
              (Tensor.scalar ((1 : α) + clipEps))), ())
    let unclipped ← Ops.apply (m := m) (α := α) (.mul (s := sVec))
        (ratio, advantage, ())
    let clipped ← Ops.apply (m := m) (α := α) (.mul (s := sVec))
        (clippedRatio, advantage, ())
    Ops.apply (m := m) (α := α) (.minimum (s := sVec)) (unclipped, clipped, ())

/--
PPO scalar loss to *minimize* (mean over batch):

`loss = -mean(L_clip) + c_v * MSE(v, v_target) - c_e * mean(entropy)`

It is the standard discrete-action PPO loss of many reference implementations, at the
configuration `config` (`LossConfig`) cast into the scalar: the clip range `clipEps`, `valueCoef`
for `c_v`, `entropyCoef` for `c_e` and the `entropyPolicy` of `PolicyGradient.Autograd.entropy`,
by default `some (1/5)`, `1/2`, `1/100` and unclamped. The ratio reads the unclamped `logProb`, the
value `PPO.collect` caches. With `clipEps := none` it is the A2C loss.
-/
def loss
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (newLogits :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim nActions .scalar)))
    (actions : Ops.DataRef (m := m) (α := α) (Fin nActions) [batch])
    (oldLogProb : Ops.Ref (m := m) (α := α) (.dim batch .scalar))
    (advantage : Ops.Ref (m := m) (α := α) (.dim batch .scalar))
    (valuePred valueTarget :
      Ops.Ref (m := m) (α := α) (.dim batch (.dim 1 .scalar)))
    (config : LossConfig := {}) :
    m (Ops.Ref (m := m) (α := α) Shape.scalar) := do
  let obj ←
    objective (m := m) (α := α) (batch := batch) (nActions := nActions)
      newLogits actions oldLogProb advantage (config.clipEps.map fun q => (q : α))
  let objMean ← nn.functional.mean (m := m) (α := α) (s := .dim batch .scalar) obj
  let policyLoss ← Ops.apply (m := m) (α := α) (.scale (s := Shape.scalar))
      (objMean, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1))),
        ())
  let valueLoss ←
    Loss.mse (m := m) (α := α) (s := .dim batch (.dim 1 .scalar)) valuePred valueTarget
  let valueLossScaled ← Ops.apply (m := m) (α := α)
      (.scale (s := Shape.scalar))
      (valueLoss, .data
        (Ops.dataConst (m := m) (α := α) (Tensor.scalar (config.valueCoef : α))), ())
  let entropy ←
    entropy (m := m) (α := α) (batch := batch) (nActions := nActions) newLogits
      (config.entropyPolicy.map fun q : ℚ => (q : α))
  let entropyScaled ← Ops.apply (m := m) (α := α)
      (.scale (s := Shape.scalar))
      (entropy, .data
        (Ops.dataConst (m := m) (α := α) (Tensor.scalar (config.entropyCoef : α))), ())
  let policyValueLoss ← Ops.apply (m := m) (α := α)
      (.add (s := Shape.scalar)) (policyLoss, valueLossScaled, ())
  Ops.apply (m := m) (α := α) (.sub (s := Shape.scalar))
      (policyValueLoss, entropyScaled, ())

/-! ## PPO module wrapper (two-model actor/critic) -/

/--
Bundle an actor and critic into an `ObjectiveDef` whose inputs are a PPO minibatch:

- `states : (N × stateDim)`
- `oldLogProb : (N)`
- `advantages : (N)`
- `valueTarget : (N × 1)`

and whose data input is the sampled actions `(N)` as `Fin A`. The model state is
`actor.state ++ critic.state`, and one optimizer step updates both models. The loss is `loss` at
`config`.
-/
def objectiveDef
    {stateShape : Shape} {batch nActions : Nat} [NeZero batch] [NeZero nActions]
    (actor : nn.Sequential stateShape (.dim batch (.dim nActions .scalar)))
    (critic : nn.Sequential stateShape (.dim batch (.dim 1 .scalar)))
    (config : LossConfig := {}) :
    ObjectiveDef (Fin nActions)
      (nn.Sequential.stateShapes actor ++
        nn.Sequential.stateShapes critic)
      [stateShape, (.dim batch .scalar), (.dim batch .scalar), (.dim batch (.dim 1 .scalar))]
      [[batch]] :=
  { init := (nn.Sequential.init actor).append (nn.Sequential.init critic)
    roles := (nn.Sequential.roles actor).append (nn.Sequential.roles critic)
    validate := do
      nn.Sequential.validate actor
      nn.Sequential.validate critic
    loss := fun {α} => by
      intro _ _; exact
        (fun {m} _ _ =>
          CurriedRef.curry
            (Ref := fun sh => Ops.Ref (m := m) (α := α) sh)
            (ss := (nn.Sequential.stateShapes actor ++
              nn.Sequential.stateShapes critic) ++
              [stateShape, (.dim batch .scalar), (.dim batch .scalar),
                (.dim batch (.dim 1 .scalar))])
            (β := Ops.DataRef (m := m) (α := α) (Fin nActions) [batch] →
              m (Ops.Ref (m := m) (α := α) Shape.scalar))
            (fun args actions => do
              let (ps, xs) :=
                Pack.split
                  (F := fun sh => Ops.Ref (m := m) (α := α) sh)
                  (ss₁ := (nn.Sequential.stateShapes actor ++
                    nn.Sequential.stateShapes critic))
                  (ss₂ := [stateShape, (.dim batch .scalar), (.dim batch .scalar),
                    (.dim batch (.dim 1 .scalar))])
                  args
              let (psActor, psCritic) :=
                Pack.split
                  (F := fun sh => Ops.Ref (m := m) (α := α) sh)
                  (ss₁ := nn.Sequential.stateShapes actor)
                  (ss₂ := nn.Sequential.stateShapes critic)
                  ps
              let .cons states (.cons oldLogProb
                  (.cons advantages (.cons valueTarget .nil))) := xs
              let logits ←
                nn.Sequential.forwardState
                  (model := actor) (α := α) (m := m) .train psActor states
              let values ←
                nn.Sequential.forwardState
                  (model := critic) (α := α) (m := m) .train psCritic states
              loss (m := m) (α := α) (batch := batch) (nActions := nActions)
                logits actions oldLogProb advantages values valueTarget config))
  }

end PPO.Autograd
end RL
end TorchLean

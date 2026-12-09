/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Sequential
public import TorchLean.NN.Models.ContinuousControl

/-!
# Autograd Programs of DDPG, TD3 and SAC

The differentiable parts of DDPG, TD3 and SAC, written against the backend-generic `Ops`
interface, so the eager runtime differentiates them on the CPU and on CUDA and the pure interpreter
evaluates them on the host. One program of each kind serves the three algorithms, which differ in
the policy of `nn.ContinuousControl.actor`, the number of critics of `nn.ContinuousControl.critics`
and the noise the caller passes.

- `act policy output noise` turns the actor output and a standard-normal draw (or a scaled or
  clipped one) into an action and its log-probability. A deterministic actor's action is moved by
  the noise and clipped to `[-1, 1]` (`perturb`), with log-probability zero: the exploration of
  Fujimoto et al., Algorithm 1, with the noise `σ ε`, and their target policy smoothing, eq. (15),
  with the noise `clip(σ ε, -c, c)`. A squashed-Gaussian actor samples `tanh(μ + σ ε)` and its
  log-probability (`squashedGaussian`).
- `criticLoss` regresses every critic on the target, the sum of one mean squared error per critic of
  Stable-Baselines3's `TD3`, whose `SAC` halves it.
- `actorObjectiveDef` holds the actor and the log-temperature `log α`, and takes the critics'
  parameters as inputs, so its gradient moves the actor and the temperature alone. A deterministic
  actor minimizes `-Q_1(s, μ(s))`, the critic TD3's Algorithm 1 differentiates, and a squashed
  Gaussian minimizes `α log π(a|s) - min_i Q_i(s, a)` at the reparameterized action, eq. (10) of
  the second Haarnoja et al. paper, plus the temperature loss `-log α (log π(a|s) + H̄)` with the
  target entropy `H̄ = -actionWidth` of its eq. (18) and Section 5, the gradient flowing neither
  from the temperature into the policy term nor from the policy into the temperature term. These
  are `RL.ValueLearning.actorObjective`, averaged over the batch.
- `nextValues` evaluates the critics at the next observations and the action `act` takes there,
  with that action's log-probability as the last row, for the targets
  `RL.ValueLearning.criticTarget`.

Concatenating observations and actions for the critics transposes both, joins them along the first
axis and transposes back (`concatFeatures`), since the LibTorch backend concatenates only along the
first axis.

The squashed Gaussian clamps the log standard deviation to `[-20, 2]`, the `LOG_STD_MIN` and
`LOG_STD_MAX` of Stable-Baselines3's SAC actor. With `u = μ + σ ε` its log-probability is that of
the Gaussian, `Σ_i (-ε_i² / 2 - log σ_i - log(2π) / 2)`, less the change of variables
`Σ_i log(1 - tanh(u_i)²)` of Haarnoja et al. (2018a), Appendix C, eq. (21). We write that term as
`2 (log 2 - u - softplus(-2 u))`, as OpenAI Spinning Up does, where Stable-Baselines3 takes
`log(1 - tanh(u)² + 10⁻⁶)`. The Gaussian term uses `ε` where those take `(u - μ) / σ`: the two are
equal, and with `ε` held fixed both give the same gradient in the mean and the standard deviation.

References:
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  Algorithm 1: https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018, Algorithm 1 and eq. (15): https://arxiv.org/abs/1802.09477
- Haarnoja et al., "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a
  Stochastic Actor" (2018a), ICML 2018, Appendix C: https://arxiv.org/abs/1801.01290
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905,
  eqs. (10) and (18) and Section 5: https://arxiv.org/abs/1812.05905
- Stable-Baselines3 `TD3` and `SAC`:
  https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
- OpenAI Spinning Up, Soft Actor-Critic: https://spinningup.openai.com/en/latest/algorithms/sac.html
-/

@[expose] public section

namespace TorchLean
namespace RL
namespace OffPolicy
namespace Autograd

open Ops
open FloatLib.Numerics (MathFunctions)
open nn.ContinuousControl (Policy)

section Programs

variable {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]

/-- `x` times the constant `c`. -/
def scaleBy {s : Shape} (x : Ref (m := m) (α := α) s) (c : α) : m (Ref (m := m) (α := α) s) :=
  Ops.apply (.scale (s := s)) (x, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar c)), ())

/-- The rows of `observations` and `actions` side by side: row `b` is observation `b` followed by
action `b`. -/
def concatFeatures {batch observationWidth actionWidth : Nat}
    (observations : Ref (m := m) (α := α) [batch, observationWidth])
    (actions : Ref (m := m) (α := α) [batch, actionWidth]) :
    m (Ref (m := m) (α := α) [batch, observationWidth + actionWidth]) := do
  let observationColumns ← Ops.apply
      (.permute (s := [batch, observationWidth]) (Shape.adjacentSwap [batch, observationWidth] 0)
        (Shape.swapAdjacentAtDepth [batch, observationWidth] 0) (by tensor_shape))
      (observations, ())
  let actionColumns ← Ops.apply
      (.permute (s := [batch, actionWidth]) (Shape.adjacentSwap [batch, actionWidth] 0)
        (Shape.swapAdjacentAtDepth [batch, actionWidth] 0) (by tensor_shape)) (actions, ())
  let columns : Ref (m := m) (α := α) [observationWidth + actionWidth, batch] ← Ops.apply
      (.cat (s := .dim 0 [batch]) ⟨0, by simp⟩ [observationWidth, actionWidth])
      (observationColumns, actionColumns, ())
  Ops.apply
      (.permute (s := [observationWidth + actionWidth, batch])
        (Shape.adjacentSwap [observationWidth + actionWidth, batch] 0)
        (Shape.swapAdjacentAtDepth [observationWidth + actionWidth, batch] 0) (by tensor_shape))
      (columns, ())

/-- The values of `count + 1` critics at the observations and actions: row `i` holds `Q_i`. -/
def criticValues {batch observationWidth actionWidth count : Nat}
    (critics : nn.Sequential [batch, observationWidth + actionWidth] [count + 1, batch])
    (params : Pack (Ref (m := m) (α := α)) (nn.Sequential.stateShapes critics))
    (observations : Ref (m := m) (α := α) [batch, observationWidth])
    (actions : Ref (m := m) (α := α) [batch, actionWidth]) :
    m (Ref (m := m) (α := α) [count + 1, batch]) := do
  let features ← concatFeatures observations actions
  nn.Sequential.forwardState (model := critics) (α := α) (m := m) .train params features

/-- The smallest of the `count + 1` rows at every column, a left fold of `.minimum` seeded by the
first row: `RL.ValueLearning.minimum` of every column. -/
def minimumRows {count batch : Nat} (values : Ref (m := m) (α := α) [count + 1, batch]) :
    m (Ref (m := m) (α := α) [batch]) := do
  let first ← Ops.apply
      (.indexAt (s := [count + 1, batch]) ⟨0, Shape.AxisInBounds.proof⟩
        ⟨0, by change 0 < count + 1; omega⟩) (values, ())
  (List.finRange count).foldlM (init := first) fun smallest i => do
    let row ← Ops.apply
        (.indexAt (s := [count + 1, batch]) ⟨0, Shape.AxisInBounds.proof⟩
          ⟨i.val + 1, by change i.val + 1 < count + 1; omega⟩) (values, ())
    Ops.apply (.minimum (s := [batch])) (smallest, row, ())

/-- The action moved by `noise` and clipped to `[-1, 1]`. -/
def perturb {batch actionWidth : Nat} (action noise : Ref (m := m) (α := α) [batch, actionWidth]) :
    m (Ref (m := m) (α := α) [batch, actionWidth]) := do
  let moved ← Ops.apply (.add (s := [batch, actionWidth])) (action, noise, ())
  Ops.apply (.clamp (s := [batch, actionWidth]))
    (moved, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-1))),
      .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar 1)), ())

/-- The squashed-Gaussian action `tanh(μ + σ ε)` and its log-probability, from the mean `μ` and the
log standard deviation, the two halves of each row of `output`, and the standard-normal `noise`
`ε`. The log standard deviation is clamped to `[-20, 2]`. -/
def squashedGaussian {batch actionWidth : Nat}
    (output : Ref (m := m) (α := α) [batch, actionWidth + actionWidth])
    (noise : Ref (m := m) (α := α) [batch, actionWidth]) :
    m (Ref (m := m) (α := α) [batch, actionWidth] × Ref (m := m) (α := α) [batch]) := do
  let mean : Ref (m := m) (α := α) [batch, actionWidth] ←
    Ref.cast
        (Shape.slice_singleton [batch, actionWidth + actionWidth] ⟨1, by simp⟩ 0 actionWidth) <$>
      Ops.apply
        (.slice (s := [batch, actionWidth + actionWidth]) [⟨1, by simp⟩] [0] [0 + actionWidth]
          [1]
          (Shape.sliceValid_singleton _ ⟨1, by simp⟩ 0 actionWidth
            (by show 0 + actionWidth ≤ actionWidth + actionWidth; omega))) (output, ())
  let rawLogStd : Ref (m := m) (α := α) [batch, actionWidth] ←
    Ref.cast
        (Shape.slice_singleton [batch, actionWidth + actionWidth] ⟨1, by simp⟩ actionWidth
          actionWidth) <$>
      Ops.apply
        (.slice (s := [batch, actionWidth + actionWidth]) [⟨1, by simp⟩] [actionWidth]
          [actionWidth + actionWidth] [1]
          (Shape.sliceValid_singleton _ ⟨1, by simp⟩ actionWidth actionWidth
            (by show actionWidth + actionWidth ≤ actionWidth + actionWidth; omega)))
        (output, ())
  let logStd ← Ops.apply (.clamp (s := [batch, actionWidth]))
    (rawLogStd, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar (-20))),
      .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar 2)), ())
  let std ← Ops.apply (.exp (s := [batch, actionWidth])) (logStd, ())
  let step ← Ops.apply (.mul (s := [batch, actionWidth])) (std, noise, ())
  let preSquash ← Ops.apply (.add (s := [batch, actionWidth])) (mean, step, ())
  let action ← Ops.apply (.tanh (s := [batch, actionWidth])) (preSquash, ())
  -- `-log(1 - tanh(u)²) = 2 (u + softplus(-2 u) - log 2)`; the `log 2` joins the constant below.
  let doubled ← scaleBy preSquash (-2)
  let softplus ← Ops.apply (.softplus (s := [batch, actionWidth]))
    (doubled, .data (Ops.dataConst (m := m) (α := α) (Tensor.scalar 1)), ())
  let shifted ← Ops.apply (.add (s := [batch, actionWidth])) (preSquash, softplus, ())
  let squash ← scaleBy shifted 2
  let noiseSquared ← nn.functional.square (m := m) (α := α) noise
  let gaussian ← scaleBy noiseSquared (((-1) / 2 : ℚ) : α)
  let withSquash ← Ops.apply (.add (s := [batch, actionWidth])) (squash, gaussian, ())
  let perEntry ← Ops.apply (.sub (s := [batch, actionWidth])) (withSquash, logStd, ())
  let summed ←
    Ref.cast (Shape.reduce_singleton [batch, actionWidth] ⟨1, Shape.AxisInBounds.proof⟩) <$>
      nn.functional.sum perEntry (some [⟨1, Shape.AxisInBounds.proof⟩])
  let two : α := ((2 : Nat) : α)
  let constant : α := (actionWidth : α) *
    (-(MathFunctions.log (two * MathFunctions.pi) / two) - two * MathFunctions.log two)
  let logProb ← nn.functional.shift (m := m) (α := α) (s := [batch]) summed constant
  pure (action, logProb)

/-- The action and its log-probability under `policy`. A deterministic actor's output is moved by
`noise` and clipped, at log-probability zero; a squashed Gaussian samples with the standard-normal
`noise`. -/
def act {batch actionWidth : Nat} : (policy : Policy) →
    Ref (m := m) (α := α) [batch, policy.outputWidth actionWidth] →
    Ref (m := m) (α := α) [batch, actionWidth] →
    m (Ref (m := m) (α := α) [batch, actionWidth] × Ref (m := m) (α := α) [batch])
  | .deterministic, action, noise => do
      let perturbed ← perturb action noise
      let logProb ← Ops.const (m := m) (α := α) (Tensor.zeros (α := α) [batch])
      pure (perturbed, logProb)
  | .squashedGaussian, output, noise => squashedGaussian output noise

/-- The critic loss: the sum over the critics of the mean squared error of each against the
targets. -/
def criticLoss {count batch : Nat} (values : Ref (m := m) (α := α) [count + 1, batch])
    (targets : Ref (m := m) (α := α) [batch]) : m (Ref (m := m) (α := α) Shape.scalar) := do
  let repeated ← nn.functional.broadcastTo (m := m) (α := α) (s := [batch])
    (t := [count + 1, batch]) targets
  let average ← Loss.mse (m := m) (α := α) (s := [count + 1, batch]) values repeated
  scaleBy average ((count + 1 : Nat) : α)

/-- The actor loss at the actor `output` on `observations`. A deterministic actor minimizes the
negated mean of the first critic; a squashed Gaussian minimizes the mean of
`exp(log α) log π - min_i Q_i` at the sampled action, with `log α` detached, plus
`-log α (mean(log π) - actionWidth)`, with `log π` detached. -/
def actorLoss {batch observationWidth actionWidth count : Nat}
    (critics : nn.Sequential [batch, observationWidth + actionWidth] [count + 1, batch])
    (criticParams : Pack (Ref (m := m) (α := α)) (nn.Sequential.stateShapes critics))
    (observations : Ref (m := m) (α := α) [batch, observationWidth])
    (logTemperature : Ref (m := m) (α := α) Shape.scalar) : (policy : Policy) →
    Ref (m := m) (α := α) [batch, policy.outputWidth actionWidth] →
    Ref (m := m) (α := α) [batch, actionWidth] → m (Ref (m := m) (α := α) Shape.scalar)
  | .deterministic, action, _ => do
      let values ← criticValues critics criticParams observations action
      let first ← Ops.apply
          (.indexAt (s := [count + 1, batch]) ⟨0, Shape.AxisInBounds.proof⟩
            ⟨0, by change 0 < count + 1; omega⟩) (values, ())
      let average ← nn.functional.mean (m := m) (α := α) (s := [batch]) first
      scaleBy average (-1)
  | .squashedGaussian, output, noise => do
      let (action, logProb) ← squashedGaussian output noise
      let values ← criticValues critics criticParams observations action
      let smallest ← minimumRows values
      let fixedLogTemperature ← Ops.apply (.detach (s := Shape.scalar)) (logTemperature, ())
      let temperature ← Ops.apply (.exp (s := Shape.scalar)) (fixedLogTemperature, ())
      let weighted ← nn.functional.mul (m := m) (α := α) temperature logProb
      let objective ← Ops.apply (.sub (s := [batch])) (weighted, smallest, ())
      let policyLoss ← nn.functional.mean (m := m) (α := α) (s := [batch]) objective
      let fixedLogProb ← Ops.apply (.detach (s := [batch])) (logProb, ())
      let averageLogProb ← nn.functional.mean (m := m) (α := α) (s := [batch]) fixedLogProb
      let excess ← nn.functional.shift (m := m) (α := α) (s := Shape.scalar) averageLogProb
        (-(actionWidth : α))
      let product ← Ops.apply (.mul (s := Shape.scalar)) (logTemperature, excess, ())
      let temperatureLoss ← scaleBy product (-1)
      Ops.apply (.add (s := Shape.scalar)) (policyLoss, temperatureLoss, ())

end Programs

/-- The critic regression: the state is the critics, the inputs the observations, the actions and
the targets, and the loss `criticLoss`. -/
def criticObjectiveDef {batch observationWidth actionWidth count : Nat}
    (critics : nn.Sequential [batch, observationWidth + actionWidth] [count + 1, batch]) :
    ObjectiveDef Unit (nn.Sequential.stateShapes critics)
      [[batch, observationWidth], [batch, actionWidth], [batch]] :=
  { init := nn.Sequential.init critics
    roles := nn.Sequential.roles critics
    validate := nn.Sequential.validate critics
    loss := fun {α} => by
      intro _ _; exact
        (fun {m} _ _ =>
          CurriedRef.curry (Ref := Ref (m := m) (α := α))
            (ss := nn.Sequential.stateShapes critics ++
              [[batch, observationWidth], [batch, actionWidth], [batch]])
            (β := m (Ref (m := m) (α := α) Shape.scalar)) (fun args => do
              let (params, inputs) :=
                Pack.split (F := Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes critics)
                  (ss₂ := [[batch, observationWidth], [batch, actionWidth], [batch]]) args
              let .cons observations (.cons actions (.cons targets .nil)) := inputs
              let values ← criticValues (m := m) (α := α) critics params observations actions
              criticLoss (m := m) (α := α) values targets)) }

/-- The actor update: the state is the actor followed by the log-temperature, initially
`initialLogTemperature` and trained when `learnTemperature` holds and the policy is a squashed
Gaussian; the inputs are the critics' parameters, the observations and the noise of `act`; the loss
is `actorLoss`. -/
def actorObjectiveDef {batch observationWidth actionWidth count : Nat} (policy : Policy)
    (actor : nn.Sequential [batch, observationWidth] [batch, policy.outputWidth actionWidth])
    (critics : nn.Sequential [batch, observationWidth + actionWidth] [count + 1, batch])
    (initialLogTemperature : Float) (learnTemperature : Bool) :
    ObjectiveDef Unit (nn.Sequential.stateShapes actor ++ [Shape.scalar])
      (nn.Sequential.stateShapes critics ++ [[batch, observationWidth], [batch, actionWidth]]) :=
  { init := (nn.Sequential.init actor).append
      (.cons (.tensor (Tensor.scalar initialLogTemperature)) .nil)
    roles := (nn.Sequential.roles actor).append
      (.cons (if learnTemperature && policy == .squashedGaussian then .trainable else .frozen) .nil)
    validate := nn.Sequential.validate actor
    loss := fun {α} => by
      intro _ _; exact
        (fun {m} _ _ =>
          CurriedRef.curry (Ref := Ref (m := m) (α := α))
            (ss := (nn.Sequential.stateShapes actor ++ [Shape.scalar]) ++
              (nn.Sequential.stateShapes critics ++
                [[batch, observationWidth], [batch, actionWidth]]))
            (β := m (Ref (m := m) (α := α) Shape.scalar)) (fun args => do
              let (state, inputs) :=
                Pack.split (F := Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes actor ++ [Shape.scalar])
                  (ss₂ := nn.Sequential.stateShapes critics ++
                    [[batch, observationWidth], [batch, actionWidth]]) args
              let (actorParams, temperatureState) :=
                Pack.split (F := Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes actor) (ss₂ := [Shape.scalar]) state
              let .cons logTemperature .nil := temperatureState
              let (criticParams, batchInputs) :=
                Pack.split (F := Ref (m := m) (α := α))
                  (ss₁ := nn.Sequential.stateShapes critics)
                  (ss₂ := [[batch, observationWidth], [batch, actionWidth]]) inputs
              let .cons observations (.cons noise .nil) := batchInputs
              let output ← nn.Sequential.forwardState (model := actor) (α := α) (m := m) .train
                actorParams observations
              actorLoss (m := m) (α := α) critics criticParams observations logTemperature policy
                output noise)) }

/-- The critics at the next observations and the action `act` takes there with `noise`, rows
`0` to `count`, and that action's log-probability, row `count + 1`. The inputs are the actor's
parameters, the critics' parameters, the next observations and the noise. -/
def nextValues {α : Type} [Storage α] [Context α]
    {batch observationWidth actionWidth count : Nat} (policy : Policy)
    (actor : nn.Sequential [batch, observationWidth] [batch, policy.outputWidth actionWidth])
    (critics : nn.Sequential [batch, observationWidth + actionWidth] [count + 1, batch]) :
    Program α (nn.Sequential.stateShapes actor ++ nn.Sequential.stateShapes critics ++
        [[batch, observationWidth], [batch, actionWidth]]) [count + 1 + 1, batch] :=
  fun {m} _ _ =>
    CurriedRef.curry (Ref := Ref (m := m) (α := α))
      (ss := nn.Sequential.stateShapes actor ++ nn.Sequential.stateShapes critics ++
        [[batch, observationWidth], [batch, actionWidth]])
      (β := m (Ref (m := m) (α := α) [count + 1 + 1, batch])) (fun args => do
        let (params, inputs) :=
          Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := nn.Sequential.stateShapes actor ++ nn.Sequential.stateShapes critics)
            (ss₂ := [[batch, observationWidth], [batch, actionWidth]]) args
        let (actorParams, criticParams) :=
          Pack.split (F := Ref (m := m) (α := α))
            (ss₁ := nn.Sequential.stateShapes actor)
            (ss₂ := nn.Sequential.stateShapes critics) params
        let .cons observations (.cons noise .nil) := inputs
        let output ← nn.Sequential.forwardState (model := actor) (α := α) (m := m) .eval
          actorParams observations
        let (action, logProb) ← act (m := m) (α := α) policy output noise
        let values ← criticValues (m := m) (α := α) critics criticParams observations action
        let logProbRow ← Ops.apply (m := m) (α := α)
            (.reshape (s := [batch]) (t := [1, batch]) (by simp)) (logProb, ())
        Ops.apply (m := m) (α := α) (.cat (s := .dim 0 [batch]) ⟨0, by simp⟩ [count + 1, 1])
          (values, logProbRow, ()))

end Autograd
end OffPolicy
end RL
end TorchLean

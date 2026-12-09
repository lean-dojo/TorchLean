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
import TorchLean.NN.RL.Backup
import TorchLean.NN.RL.Boundary
import TorchLean.NN.RL.Environment.Safety
import TorchLean.NN.RL.MDP.Bellman
import TorchLeanExamples.Models.RL.GridWorld.Properties
import TorchLean.NN.RL.Replay.Capacity
import TorchLean.NN.RL.DQN.SoftUpdate
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.NN.RL.Numerics.Advantage
import TorchLean.NN.RL.Numerics.Intervals
import TorchLean.NN.RL.Numerics.PPO
import TorchLean.NN.RL.PolicyGradient
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat Binary32)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)


/-! Guide page: reinforcement learning. MDPs and Bellman operators, returns and GAE, PPO, checked
binary32 recurrences, the GridWorld and CartPole examples, replay buffers and DQN. -/

#doc (Manual) "Reinforcement Learning" =>
%%%
tag := "reinforcement-learning"
%%%

Reinforcement learning studies an agent that chooses actions in an environment and receives
rewards, with the aim of maximizing its expected discounted return. TorchLean models the
environment as a discounted Markov decision process, `RL.MDP α S A T` in
{src "TorchLean/NN/RL/MDP.lean"}[`TorchLean.NN.RL.MDP`]. It has states `S`, actions `A`, a reward
`reward s a` and a discount in the scalar type `α`, a terminal flag `terminated s a`, and from each
state-action pair a transition in `T`. The type of the transition fixes its law: a deterministic
successor (`T = S`), a probability row over finitely many states (`T = Tensor α [n]` with
`S = Fin n`), or a measure on a measurable state space (`T = Measure S` with `α = ℝ`). Policies in
the Bellman development are deterministic, `S → A`. The value $`V^\pi(s)` of a policy $`\pi` is the
expected discounted return from state $`s`, and the optimal value is the best value over all
policies. Both are fixed points of Bellman operators, and TorchLean proves the contraction and
fixed-point theorems once for all three laws.

Model-free algorithms don't use the transition law. They estimate returns and advantages from
sampled trajectories, and the policy being trained, or an earlier version of it, generates the
training data. An update therefore depends on every stage of the loop

$$`\text{environment}
\longrightarrow\text{transition}
\longrightarrow\text{rollout or replay}
\longrightarrow\text{return and advantage}
\longrightarrow\text{policy/value update}.`

Each stage relies on assumptions about observation shapes, valid actions, finite rewards, episode
boundaries and the alignment of rollout fields. TorchLean records them at three levels: observation
and action shapes appear in the types, transitions from external environments pass runtime checks,
and theorems state the remaining assumptions as hypotheses. A guarantee covers only the level that
establishes it.

The code lives in {src "TorchLean/NN/RL.lean"}[`TorchLean.NN.RL`] and its submodules in
{srcDir "TorchLean/NN/RL"}[`TorchLean/NN/RL`]:

- `TorchLean.NN.RL` itself, `Environment`, and `MDP` define environments, MDPs, Bellman
  operators, returns, and advantages. Numerical trajectories use shape-indexed tensors over the
  chosen scalar type.
- `Transition`, `Boundary`, `Replay`, `Session`, and the modules under `PPO` and `Gymnasium`
  implement checked transitions, replay, rollouts, PPO, and Gymnasium communication. A checked
  transition carries the proof of its contract.
- `Backup`, `Environment.Safety`, `Replay.Capacity`, and `MDP.Bellman` prove structural,
  numerical, and dynamic-programming facts about named objects from the first two groups.

The same modules implement the standard algorithm families:

- tabular TD(0), SARSA, Expected SARSA, Q-learning and Double Q-learning in `Tabular`;
- finite-armed bandits (greedy and $`\epsilon`-greedy selection, UCB, Thompson sampling and
  gradient bandits) in `Bandits`;
- REINFORCE, advantage actor-critic and PPO in `PolicyGradient` and `PPO`;
- DQN and Double DQN in `DQN` and `ValueLearning`;
- DDPG, TD3 and SAC in `OffPolicy`, one actor-critic runtime that tells them apart by four
  settings of `OffPolicy.Config`;
- Monte Carlo tree search in its UCT and AlphaZero forms in `Search`.

PPO and DQN are developed in detail below. The tabular rules, the value-learning targets and the
tree search compute their backups with the same `RL.discountedBackup`, and DQN and the off-policy
actor-critics share the replay buffer `RL.Replay.Buffer`.

The algebraic return and advantage recurrences are polymorphic in the scalar type. Running them at
`ℚ` gives exact fractions, and the same recurrence then runs at `Float`. Exponentials, logarithms
and other analytic operations need a different scalar interpretation (scalar polymorphism alone
doesn't make them exact rational computations). The examples use this distinction to separate the
recurrence from rounding.

Sutton and Barto's [*Reinforcement Learning: An
Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (second edition) is the standard
textbook for the material below. We also draw on {Informal.citet gae2015}[] for advantage
estimation, {Informal.citet ppo2017}[] for the clipped policy objective, and
{Informal.citet dqn2015}[] for replay-based value learning.

# Bellman Operators And Fixed Points

For a fixed policy $`\pi`,

$$`(T^\pi V)(s)
=r(s,\pi(s))
+\gamma\mathbb E_{s'\sim P(\cdot\mid s,\pi(s))}[V(s')],`

and the optimality operator takes the best action instead:

$$`(T^\star V)(s)
=\max_a\left(
r(s,a)+\gamma\mathbb E_{s'\sim P(\cdot\mid s,a)}[V(s')]
\right).`

For $`0\le\gamma<1` both are contractions in the sup metric. Value iteration, uniqueness of the
fixed point, and the geometric error bounds all follow from this one fact. TorchLean proves it once,
for every kind of transition:

```lean (name := rlContraction)
-- Lawful transitions satisfy Blackwell's conditions;
-- the discount only has to be nonnegative.
#check @RL.MDP.bellmanMax_contraction
```

```leanOutput rlContraction (whitespace := lax)
@RL.MDP.bellmanMax_contraction : ∀ {S : Type u_1} {A : Type u_2} {T : Type u_3}
  [inst : MeasurableSpace S] [inst_1 : RL.TransitionLaw T S ℝ]
  {mdp : RL.MDP ℝ S A T} [inst_2 : Fintype A] [inst_3 : Nonempty A],
  mdp.LawfulTransition →
    0 ≤ mdp.discount →
      ∀ {values₁ values₂ : S → ℝ},
        RL.MDP.IsBoundedMeasurable values₁ →
          RL.MDP.IsBoundedMeasurable values₂ →
            RL.MDP.valueSupDist (mdp.bellmanMax values₁) (mdp.bellmanMax values₂) ≤
              mdp.discount * RL.MDP.valueSupDist values₁ values₂
```

An `RL.MDP ℝ S A T` moves from each state-action pair by a transition in `T`, and the class
`RL.TransitionLaw T S ℝ` reads off its expected next value: the value at the successor for a
deterministic MDP (`T = S`), a weighted sum for a probability row over `Fin n`, and the integral
for a measure. The proof never inspects the law. Its assumptions on the law arrive through
`LawfulTransition mdp`, which asks for Blackwell's conditions {Informal.citep blackwell1965}[]:
the expected next value is monotone, is zero at zero, and moves by `c` when every value does. The
discount only has to be nonnegative, so the bound also holds at discount one, where it isn't a
contraction. The action space is finite and nonempty, and the state space may be empty.
`valueSupDist` is the supremum of the pointwise distance, and on a finite state space it's
Mathlib's sup distance on `S → ℝ` (`valueSupDist_eq_dist`).

Iterating that inequality gives a geometric error bound. It's proved once for any
`BoundedContraction`, an operator that keeps value functions bounded and measurable and contracts
the sup distance between them by a factor below one:

```lean (name := rlIterate)
-- Iterate toward a supplied fixed point and inspect the
-- discount power in the bound.
#check @RL.MDP.BoundedContraction.iterate_error
```

```leanOutput rlIterate (whitespace := lax)
@RL.MDP.BoundedContraction.iterate_error : ∀ {S : Type u_1} [inst : MeasurableSpace S]
  {γ : ℝ} {T : (S → ℝ) → S → ℝ},
  RL.MDP.BoundedContraction γ T →
    ∀ {v vStar : S → ℝ},
      RL.MDP.IsBoundedMeasurable v →
        RL.MDP.IsBoundedMeasurable vStar →
          T vStar = vStar → ∀ (k : ℕ),
            RL.MDP.valueSupDist (T^[k] v) vStar ≤ γ ^ k * RL.MDP.valueSupDist v vStar
```

`Valid mdp` adds what a fixed point needs: a discount below one, and a reward, terminal flag and
expected next value measurable in the state-action pair, so that a backup of a measurable value
function is measurable. Bellman optimality of a valid MDP with bounded rewards is a
`BoundedContraction`:

```lean (name := rlBoundedContraction)
-- Bounded rewards keep every backup of a bounded
-- value function bounded.
#check @RL.MDP.bellmanMax_boundedContraction
```

```leanOutput rlBoundedContraction (whitespace := lax)
@RL.MDP.bellmanMax_boundedContraction : ∀ {S : Type u_1} {A : Type u_2} {T : Type u_3}
  [inst : MeasurableSpace S] [inst_1 : MeasurableSpace A]
  [inst_2 : RL.TransitionLaw T S ℝ] {mdp : RL.MDP ℝ S A T}
  [inst_3 : Fintype A] [inst_4 : Nonempty A],
  mdp.Valid →
    ∀ {R : ℝ}, (∀ (s : S) (a : A), |mdp.reward s a| ≤ R) →
      RL.MDP.BoundedContraction mdp.discount mdp.bellmanMax
```

$`k` applications of the operator shrink the distance to a fixed point by $`\gamma^k`. The fixed
point isn't an extra assumption: `BoundedContraction.existsUnique_fixedPoint`, Banach's
fixed-point theorem, shows that exactly one bounded measurable fixed point exists, and
`BoundedContraction.tendsto_iterate` shows that value iteration reaches it from any bounded
measurable start. The same holds for policy evaluation once the policy is measurable
(`bellmanPolicy_boundedContraction`). On a finite state space every value function is bounded and
measurable, so these hypotheses hold for the value tables that `MDP.valueIteration` and
`MDP.policyEvaluation` compute. All of it is proved in
{src "TorchLean/NN/RL/MDP/Bellman.lean"}[`TorchLean.NN.RL.MDP.Bellman`], which also proves
`LawfulTransition` and `Valid` for the three laws (`lawfulTransition_of_deterministic`,
`lawfulTransition_of_rows` and `lawfulTransition_of_measure`, and `valid_of_deterministic`,
`valid_of_rows` and `valid_of_measure`).

The same file compares policies over a finite nonempty action space `Fin m`. For lawful
transitions and a nonnegative discount, and given the bounded contractions whose fixed points are
the values, `fixedPoint_le_fixedPoint_bellmanMax` says that the value of every policy is at most
the optimal value, and `fixedPoint_le_fixedPoint_greedyPolicy` is policy improvement (Sutton and
Barto, Section 4.2): the greedy policy of a policy's value is at least as good as the policy at
every state. `eq_fixedPoint_of_greedyPolicy_eq` needs only the bounded contraction for Bellman
optimality: a bounded measurable fixed point of a policy's Bellman operator whose greedy policy is
that policy is the optimal value, which is where policy iteration stops.

The proof of the contraction is short. Sup distance measures the largest error over all states. An
expected next value averages the successor errors, and monotonicity with the constant shift is all
it takes to keep that average below the largest error
(`LawfulTransition.expectedNextValue_abs_sub_le`): a value function within `d` of another lies
between it minus `d` and it plus `d`. Discounting then multiplies the error by $`\gamma`, which is
the contraction factor. This explains the two parts of `Valid`: the transition conditions control
the averaging, and a discount below one makes the factor contractive. Neither condition concerns
how a neural network is initialized or optimized.

In these theorems the iteration counter counts exact Bellman applications. A PPO epoch instead
updates policy and value-network parameters using a sampled surrogate objective, so its epoch
number can't be substituted for $`k` in the displayed bound. To use the bound for an approximate
value-iteration implementation, one would also need to quantify the error introduced at each
approximate application. The fixed-point hypothesis supplies the comparison function $`vStar`, and
the theorem then controls distance to it from any initial value function.

# Returns And Generalized Advantage Estimation

Model-free methods replace the expectation in the Bellman operator by sampled trajectories. Let
$`d_t` mark an episode boundary and $`z_t` mark task termination (both are zero or one). An
external time-limit truncation has $`d_t=1` and $`z_t=0`. The one-step temporal difference
residual used by PPO is

$$`\delta_t
=r_t+\gamma(1-z_t)V(s_{t+1})-V(s_t),`

generalized advantage estimation runs the backward recursion

$$`A_t
=\delta_t+\gamma\lambda(1-d_t)A_{t+1},`

and the matching value target is $`R_t=A_t+V(s_t)` {Informal.citep gae2015}[].

`RL.gae` takes the termination mask $`z` and the boundary mask $`d` separately. The examples below
have no external truncations, so $`z_t=d_t` and they pass the same mask twice. PPO's
`Rollout.generalizedAdvantages` passes `terminated` and `isDone`.

`RL.discountedReturns` computes the discounted returns $`G_t=r_t+\gamma G_{t+1}`. At
$`\gamma=1/2` over rewards $`1,2,3`:

```lean (name := rlReturns)
-- Accumulate rewards backwards with discount one half and
-- no episode boundaries.
#eval RL.discountedReturns (α := ℚ) (1/2)
  ([1, 2, 3] : Tensor ℚ [3])
```

```leanOutput rlReturns (whitespace := lax)
[(11 : Rat)/4, (7 : Rat)/2, 3]
```

By hand: $`G_2=3`, $`G_1=2+\tfrac12\cdot3=\tfrac72`, $`G_0=1+\tfrac12\cdot\tfrac72=\tfrac{11}4`.
At `ℚ` the fractions are exact. At `Float` the same call gives the decimal form, and here the two
agree because every value is a dyadic rational:

```lean (name := rlReturnsFloat)
-- These particular dyadic results are also exactly
-- representable in binary64.
#eval RL.discountedReturns (α := Float) 0.5
  ([1.0, 2.0, 3.0] : Tensor Float [3])
```

```leanOutput rlReturnsFloat (whitespace := lax)
[2.750000, 3.500000, 3.000000]
```

A `done` flag stops the return recursion at an episode boundary:

```lean (name := rlReturnsDone)
-- Stop continuation after the middle reward, leaving the
-- third reward in another episode.
#eval RL.discountedReturns (α := ℚ) (1/2)
  ([1, 2, 3] : Tensor ℚ [3])
  (dones := some [false, true, false])
```

```leanOutput rlReturnsDone (whitespace := lax)
[2, 2, 3]
```

Step 1 terminates, so its return is its own reward, $`2` (no $`\tfrac12\cdot3` attached). Step 0
still bootstraps from step 1, giving $`1+\tfrac12\cdot2=2`. Compared with `[11/4, 7/2, 3]` above,
one Boolean changed two of the three targets. An incorrect boundary flag changes these targets
while leaving every tensor shape intact.

With $`\lambda=1` and a zero baseline, GAE reduces to the discounted return, which checks the
direction of the recursion:

```lean (name := rlGaeMonteCarlo)
-- A zero baseline and lambda one reduce this finite
-- recurrence to discounted returns.
#eval RL.gae (α := ℚ)
  (1/2) 1
  ([1, 2, 3] : Tensor ℚ [3]) [0, 0, 0] [0, 0, 0]
  [false, false, false] [false, false, false]
```

```leanOutput rlGaeMonteCarlo (whitespace := lax)
[(11 : Rat)/4, (7 : Rat)/2, 3]
```

With nonzero baselines and $`\lambda=1/2` the advantages are smaller:

```lean (name := rlGae)
-- Nonzero baselines and a terminal final step expose each
-- temporal-difference residual.
#eval RL.gae (α := ℚ)
  (1/2) (1/2)
  ([1, 2, 3] : Tensor ℚ [3]) [1, 2, 3] [2, 3, 0]
  [false, false, true] [false, false, true]
```

```leanOutput rlGae (whitespace := lax)
[(11 : Rat)/8, (3 : Rat)/2, 0]
```

The five tensors contain rewards, values, next values, termination flags and boundary flags,
in that order. The recursion gives $`\delta_2=3+0-3=0` because the step is terminal,
$`\delta_1=2+\tfrac12\cdot3-2=\tfrac32` and $`A_1=\tfrac32`, then $`\delta_0=1+\tfrac12\cdot2-1=1`
and $`A_0=1+\tfrac14\cdot\tfrac32=\tfrac{11}8`. Adding the baseline back recovers the value
targets:

```lean (name := rlLambdaReturns)
-- Add the original baseline back before any normalization
-- of policy advantages.
#eval RL.returnsFromAdvantages (α := ℚ)
  ([11/8, 3/2, 0] : Tensor ℚ [3]) [1, 2, 3]
```

```leanOutput rlLambdaReturns (whitespace := lax)
[(19 : Rat)/8, (7 : Rat)/2, 3]
```

The parameter $`\lambda` controls how far a temporal-difference residual propagates backward.
With $`\gamma=\lambda=1/2`, each additional step multiplies that contribution by $`1/4`. This is
distinct from discounting the raw reward by $`1/2`: the residual has already compared a
reward-plus-bootstrap prediction against the current baseline. In the final terminal step here,
the baseline equals the reward, so its residual and advantage are zero even though the reward
itself is three. Adding the baseline back restores a value target of three.

## Comparison With PyTorch

In PyTorch the same backward recursion is usually written as a loop:

```
# Carry only the following advantage backwards through the
# episode mask.
rewards     = torch.tensor([1.0, 2.0, 3.0])
values      = torch.tensor([1.0, 2.0, 3.0])
next_values = torch.tensor([2.0, 3.0, 0.0])
dones       = torch.tensor([0.0, 0.0, 1.0])
terminated  = torch.tensor([0.0, 0.0, 1.0])
gamma, lam = 0.5, 0.5

adv = torch.zeros_like(rewards)
running = 0.0
for t in reversed(range(len(rewards))):
    bootstrap_mask = 1.0 - terminated[t]
    continuation_mask = 1.0 - dones[t]
    delta = rewards[t] + gamma * bootstrap_mask * next_values[t] - values[t]
    running = delta + gamma * lam * continuation_mask * running
    adv[t] = running
print("advantages", adv.tolist())
print("returns   ", (adv + values).tolist())
```

The loop prints:

```
advantages [1.375, 1.5, 0.0]
returns    [2.375, 3.5, 3.0]
```

$`11/8 = 1.375` and $`19/8 = 2.375`, so the two implementations agree exactly on these inputs.
TorchLean's generic runtime reuses the spec-layer recurrence, which can first be checked at `ℚ`.

The implementations differ on mismatched shapes. The `values` tensor above is one-dimensional. If
it is stored as a column instead (easy to do by accident when values come from a critic whose
output has a trailing axis of size one), PyTorch broadcasts:

```
# A column baseline broadcasts against a vector into an
# unintended pairwise matrix.
adv = torch.tensor([1.375, 1.5, 0.0])
values_column = torch.tensor([[1.0], [2.0], [3.0]])
print(tuple((adv + values_column).shape))
```

```
(3, 3)
```

TorchLean requires the advantages and values to have the same tensor shape, and a length mismatch
is a type error:

```lean (name := rlShapeMismatch) +error -keep
-- The return operation requires one value for every
-- advantage coordinate.
def rlAdvThree : Tensor Float [3] :=
  [1.375, 1.5, 0.0]

def rlValTwo : Tensor Float [2] :=
  [1.0, 2.0]

def rlMismatch : Tensor Float [3] :=
  RL.returnsFromAdvantages rlAdvThree rlValTwo
```

```leanOutput rlShapeMismatch (whitespace := lax)
Application type mismatch: The argument
  rlValTwo
has type
  Tensor Float [2]
but is expected to have type
  Tensor Float [3]
in the application
  RL.returnsFromAdvantages rlAdvThree
    rlValTwo
```

The broadcast in PyTorch forms all nine pairwise sums of three advantages and three values. Those
entries can look numerically plausible, and a mean taken afterwards hides the extra axis. The
intended computation pairs step $`t` with value $`t`. The shared shape parameter expresses that
coordinatewise pairing, so a critic column needs an explicit reshape before it can enter the
target calculation.

# Proximal Policy Optimization

PPO {Informal.citep ppo2017}[] is an on-policy actor-critic method. It collects a fixed-horizon
rollout with the current policy, computes advantages by GAE, and then runs several optimization
epochs on a clipped surrogate objective before collecting the next rollout. TorchLean implements
collection, batching and training under {srcDir "TorchLean/NN/RL/PPO"}[`TorchLean/NN/RL/PPO`],
with the differentiable losses in
{src "TorchLean/NN/RL/PolicyGradient/Autograd.lean"}[`TorchLean.NN.RL.PolicyGradient.Autograd`].

## The Clipped Surrogate Objective

For the sampled action at timestep $`t`, the importance ratio is

$$`r_t(\theta)
=\exp\!\left(
\log\pi_\theta(a_t\mid s_t)
-\log\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)
\right),`

and the clipped surrogate that {Informal.citet ppo2017}[] maximize is

$$`L^{\mathrm{clip}}_t(\theta)
=\min\!\left(
r_t(\theta)A_t,\;
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right).`

Because of the minimum, clipping depends on the sign of the advantage. Take $`\epsilon=1/4` and a
positive advantage $`A_t=1`. At ratio one, the objective is one:

```lean (name := rlClipOne)
-- At ratio one, the new and behavior policies agree on the
-- sampled action probability.
#eval RL.PPO.objective (α := Float)
  1.0 1.0 0.25
```

```leanOutput rlClipOne (whitespace := lax)
1.000000
```

At ratio $`3/2`, the clipped branch reaches $`1+\epsilon`:

```lean (name := rlClipUp)
-- A positive advantage stops rewarding ratio increases
-- beyond the upper clip.
#eval RL.PPO.objective (α := Float)
  1.5 1.0 0.25
```

```leanOutput rlClipUp (whitespace := lax)
1.250000
```

The value is $`1.25`, not $`1.5`, and the gradient of this term with respect to the ratio is zero,
so this sample no longer pushes the ratio up. The zero gradient doesn't bound the policy change:
other samples, shared parameters and optimizer state still move it. At ratio $`1/2` nothing is
clipped, because the minimum picks the unclipped branch:

```lean (name := rlClipDown)
-- Reducing a positively advantaged action remains penalized
-- below the lower clip.
#eval RL.PPO.objective (α := Float)
  0.5 1.0 0.25
```

```leanOutput rlClipDown (whitespace := lax)
0.500000
```

With a negative advantage, multiplication by $`A_t` reverses the order of the two candidate terms:

```lean (name := rlClipNegUp)
-- For a negative advantage, an increased action probability
-- stays on the penalized branch.
#eval RL.PPO.objective (α := Float)
  1.5 (-1.0) 0.25
```

```leanOutput rlClipNegUp (whitespace := lax)
-1.500000
```

```lean (name := rlClipNegDown)
-- A negative advantage flattens after the ratio falls below
-- the lower clip.
#eval RL.PPO.objective (α := Float)
  0.5 (-1.0) 0.25
```

```leanOutput rlClipNegDown (whitespace := lax)
-0.750000
```

At ratio $`3/2` with $`A_t=-1`, the objective is $`-1.5` (since $`\min(-1.5,-1.25)=-1.5`). So the
clipped objective keeps penalizing an increase of the ratio beyond $`1+\epsilon` and doesn't
flatten there. In the opposite direction it flattens at $`-0.75` once the ratio falls below
$`1-\epsilon`, so the objective isn't a symmetric constraint on the policy change. For a
categorical action with fixed positive old probability, the ratio also has the separate bound
$`r_t\le 1/\pi_{\mathrm{old}}(a_t\mid s_t)`.

The same expression in PyTorch gives the same five numbers:

```
# Evaluate both signs with one shared clipping interval.
ratio = torch.tensor([1.0, 1.5, 0.5, 1.5, 0.5])
advan = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0])
eps = 0.25
obj = torch.min(ratio * advan,
                torch.clamp(ratio, 1 - eps, 1 + eps) * advan)
print(obj.tolist())
```

```
[1.0, 1.25, 0.5, -1.5, -0.75]
```

The full loss to minimize adds a critic term and an optional entropy bonus,

$$`-L^{\mathrm{clip}}_t
+c_v\,\bigl(V_\theta(s_t)-R_t\bigr)^2
-c_e\,H\!\left[\pi_\theta(\cdot\mid s_t)\right],`

and the differentiable batch version over backend references lives in
{src "TorchLean/NN/RL/PolicyGradient/Autograd.lean"}[
`TorchLean.NN.RL.PolicyGradient.Autograd`]. There the categorical log probability is the
`logSoftmax` entry of each sampled action, read by the gather of the indexed negative
log-likelihood with the actions as `Fin` data. Only the selected entry is read, so an unselected
$`-\infty` logit reaches neither the value nor the gradient. `RL.PolicyGradient.logProb` (the value
`PPO.collect` caches and `objectiveFromLogits` compares) runs the same program through the pure
interpreter. So at unchanged logits `objectiveFromLogits` compares a cached value with itself, a
ratio that decodes to exactly one for a finite value at IEEE configured formats
(`toReal_importanceRatio_self`). On a tape, the objective compares the cached value with itself
only when the tape's interpreter reproduces that value bit for bit. Both the eager CPU tape and the
typed graph evaluate the same `Op.rule?` rules as the pure interpreter, while the eager CUDA tape
runs LibTorch kernels, which need not reproduce that value. The pure scalar functions above are the
scalar formulas without a tape. The ratio-based clipped objective can be checked exactly at `ℚ`,
but computing the ratio from log probabilities also needs an exponential. The tape implementations
live inside {ref "runtime-autograd"}[the autograd runtime] and need their own agreement arguments.

A training loss minimizes the negative surrogate. At positive advantage, increasing the ratio
inside the unclipped interval improves the surrogate and lowers that loss. The critic term fits the
return target used in estimating advantages. With a positive coefficient, the entropy term rewards
a less concentrated action distribution. These terms can pull shared parameters in different
directions, so the flat branch of one sample's surrogate isn't a bound on the complete update.

## KL Penalty

A KL penalty (`RL.PolicyGradient.klLoss`) needs the divergence of the new policy from the old one,
which is small when the update is. The textbook sum $`\sum_a p(a)\,(\log p(a)-\log q(a))` then
subtracts nearly equal logarithms, and its rounding error can exceed the divergence and make it
negative. `RL.PolicyGradient.kl` and `klFromLogits` use the form of Section 4.1 of
[Amos (2026)](https://arxiv.org/abs/2611.18511) instead (`RL.PolicyGradient.klTilted`), with the
log-ratios centered at their largest value instead of their mean. From $`s=-2` to $`s=1` each term
is a weight times $`e^s-1-s`, which FloatLib rounds once and never makes negative. `klFromLogits`
centers a quarter of each logit vector at its largest entry before the difference and takes the old
weights from the log-softmax, so an old probability that underflows keeps its mass. Tests check
these inputs only, and no theorem bounds the rounding: binary32
`klFromLogits [0, 0] [-2^127, 2^127]` is `2^127` and `klFromLogits [0, -384, -2^33] [0, 2^33, 2^32]`
is `2^33`, each the divergence rounded. The docstring states the range limit: old logits may be at
most one largest-finite value apart. It also names two limits of rounding the shift between the
logit vectors: a change of a logit below about half a unit in the last place of its distance from
its vector's largest entry reads as `0` (binary32 `[0, 1]` against `[2^-26, 1]`), and an entry of
the shift far below its largest one keeps only the precision of that distance (against `[0, 5]`,
where the divergence is about `5.0067`, `[0, -2^24]` gives about `4.0181` and `[0, -2^100]` gives
`log 2`). Over the reals, `kl_eq_sum` and `klFromLogits_eq_sum` in
{src "TorchLean/NN/RL/PolicyGradient/Real.lean"}[`TorchLean.NN.RL.PolicyGradient.Real`] prove that
both are the textbook sum, of the clamped and renormalized probabilities for `kl` and of the two
softmax policies for `klFromLogits`.

In binary32, policies far apart give the divergence $`100-\log 2`, about $`99.3069`:

```lean (name := rlKlFar)
-- The old policy is uniform, and the new one puts nearly
-- all of its mass on the second action.
#eval RL.PolicyGradient.klFromLogits
  ([0, 0] : Tensor Float32 [2]) [-100, 100]
```

```leanOutput rlKlFar (whitespace := lax)
99.306854
```

An old probability that underflows binary32 does not make `klFromLogits` nonfinite: against a
uniform new policy, the old logits `[0, -110]` give about $`\log 2`:

```lean (name := rlKlUnderflow)
-- The old probability of the second action is e^(-110),
-- below the smallest binary32 subnormal.
#eval RL.PolicyGradient.klFromLogits
  ([0, -110] : Tensor Float32 [2]) [0, 0]
```

```leanOutput rlKlUnderflow (whitespace := lax)
0.693147
```

## Actor And Critic Networks

{src "TorchLean/NN/Models/PPO.lean"}[`nn.PPO`] builds the actor and the critic from one small
configuration. Each is an MLP with one `tanh` hidden layer, the two share no parameters, the actor
ends in one logit per action and the critic in one value. Each constructor takes a leading batch
shape, so one configuration describes both individual observations and batches. The widths below
are those of the GridWorld example (sixteen one-hot state features, four actions):

```lean (name := rlCfg)
-- One-hot state features feed separate action-logit and
-- scalar-value heads.
def rlPpoCfg : nn.PPO.Config :=
  { observationWidth := 16, hiddenWidth := 32,
    actionCount := 4 }

#eval (rlPpoCfg.inputShape [], rlPpoCfg.actorOutputShape [],
  rlPpoCfg.criticOutputShape [])
```

```leanOutput rlCfg (whitespace := lax)
([16], [4], [1])
```

```lean (name := rlCfgBatch)
-- Add the rollout horizon as a shared leading axis for both
-- models.
#eval (rlPpoCfg.inputShape [64],
  rlPpoCfg.actorOutputShape [64],
  rlPpoCfg.criticOutputShape [64])
```

```leanOutput rlCfgBatch (whitespace := lax)
([64, 16], [64, 4], [64, 1])
```

Scoring a single state during a rollout and a whole horizon during optimization uses the same model
at two batch shapes. PyTorch's `nn.Linear(16, 4)` accepts leading dimensions implicitly
{Informal.citep pytorch2019}[]. Here the prefix belongs to the sequential model's type, so
{ref "building-models"}[the model layer] can state and check it.

The configuration also validates, which matters because these numbers usually come from
command-line flags:

```lean (name := rlCfgOk)
-- The chosen widths provide at least one valid action and
-- one feature.
#eval rlPpoCfg.validate
```

```leanOutput rlCfgOk (whitespace := lax)
Except.ok ()
```

```lean (name := rlCfgBad)
-- An empty action axis cannot supply a categorical choice.
#eval { rlPpoCfg with actionCount := 0 :
  nn.PPO.Config }.validate
```

```leanOutput rlCfgBad (whitespace := lax)
Except.error "PPO: action count must be positive"
```

A zero action count would otherwise build a model whose logit axis has length zero, and the first
symptom would be a categorical sampler that cannot return anything.

GridWorld and CartPole reuse these two constructors with different observation and action widths.
Environment collection and boundary checking stay outside the model helper, so the same actor
definition serves both a single-state rollout and a full-horizon update.

The actor's four outputs are logits, and their differences determine the action distribution after
normalization. The critic's one output estimates future reward in the units of the chosen reward
convention. The two heads have different training targets even though they share the same
observation width and hidden-width configuration. Downstream, the `[64, 1]` critic output must
align with one scalar target per collected step (the singleton axis is a model interface choice,
not sixty-four additional value predictions).

For a single observation, `RL.PPO.valueFunction` accepts any output shape with exactly one
element. By default the critic returns `[1]`, but a scalar `[]` or a tensor `[1, 1]` holds the same
single prediction. The adapter reshapes that one element to a scalar and reads it:

```lean (name := rlSingletonCritic)
#eval show IO Unit from do
  let model : nn.Sequential [1, 1] [1, 1] := .id [1, 1]
  let graph ←
    nn.Sequential.lowerToTypedGraph model (α := Float)
  let value := RL.PPO.valueFunction
    graph model model .nil
  IO.println (value ([[2.5]] : Tensor Float [1, 1]))
```

```leanOutput rlSingletonCritic (whitespace := lax)
2.500000
```

The identity model isolates scalar extraction from any learned computation. A `[64, 1]` batch has
64 elements, so it can't satisfy the adapter's requirement `valueShape.size = 1`. Batch training
still needs one target per prediction, with matching shapes.

## Rollout Data

For a discrete action space of size $`A`, one PPO step stores

$$`(s_t,\;a_t,\;\log\pi_{\mathrm{old}}(a_t\mid s_t),\;
r_t,\;\mathrm{terminated}_t,\;\mathrm{truncated}_t,\;V(s_t),\;V(s_{t+1})).`

The Lean structure in
{src "TorchLean/NN/RL/PPO/Rollout.lean"}[`TorchLean.NN.RL.PPO.Rollout`] holds one
observation tensor, one `Fin nActions` action, four scalars, and the step's `EpisodeBoundary`,
which holds Gymnasium's two flags. `terminated` suppresses the next-state value bootstrap, and
`EpisodeBoundary.isDone`, either flag, stops advantage continuation. A truncated step has
`terminated := false` and `truncated := true`, so it ends its episode and still bootstraps. The
rollout container also fixes the number of steps:

```
structure Rollout (α : Type) [TorchLean.Storage α]
    (observationShape : Shape) (nActions horizon : Nat) where
  steps : Array (Step α observationShape nActions)
  /-- Invariant: fixed-horizon rollouts always have exactly `horizon` steps. -/
  steps_size_eq_horizon : steps.size = horizon
```

The array carries its length as a proof field. With separate arrays for rewards, values and
observations, an extra entry after an early episode end can misalign the fields. A single step
record keeps its fields together, and the proof fixes the number of records. Neither prevents a
caller from putting semantically mismatched observations and rewards into a step.

`Rollout.trainingBatch` converts the records into five named tensors whose shapes are computed
from the horizon:

:::table +header
*
  * Field
  * Shape for horizon 64, 16 features, 4 actions
*
  * `states`
  * $`64\times16`
*
  * `actions`
  * $`64`, entries in `Fin 4`
*
  * `oldLogProb`
  * $`64`
*
  * `advantages`
  * $`64`
*
  * `valueTargets`
  * $`64\times1`
:::

The runtime's shape abbreviations compute these dimensions:

```lean (name := rlBatchShapes)
-- Distinguish the flat scalar batch from the critic’s
-- trailing singleton axis.
#eval (RL.PPO.stateBatchShape 64 [16],
  RL.PPO.logitsBatchShape 64 4,
  RL.PPO.scalarBatchShape 64,
  RL.PPO.valueBatchShape 64)
```

```leanOutput rlBatchShapes (whitespace := lax)
([64, 16], [64, 4], [64], [64, 1])
```

The horizon invariant makes every step lookup in the packing valid. `trainingBatch` returns
`IO (TrainingBatch ...)`, not an `Except` for mismatched field lengths; the length proof
establishes neither finite numerical results nor successful allocation. Value targets use the
*unnormalized* advantages, and only the policy term sees z-score normalized advantages. Normalizing
the advantages that feed the value target would change what the critic regresses to, which is a
different algorithm from the one {Informal.citet ppo2017}[] describe.

The stored old log probability belongs to the policy that sampled the action. Recomputing it after
an optimizer update would change the denominator of the importance ratio and remove the comparison
PPO is designed to make. Likewise, `nextValue` refers to the successor before any automatic
environment reset. A correctly sized rollout could still be wrong if either field were filled from
the wrong policy version or episode. The record keeps related fields adjacent, but collection
determines their semantic alignment.

# Checked Arithmetic For Returns And Ratios

Returns, advantages and importance ratios are the three places where non-finite values typically
enter. A return accumulates over a horizon, a ratio is an exponential of a difference of
logarithms, and normalization divides by a standard deviation that can be zero. Binary32 arithmetic
can produce an infinity or a NaN and continue the calculation with that value
{Informal.citep goldberg1991}[].

The checked helpers under
{srcDir "TorchLean/NN/RL/Numerics"}[`TorchLean/NN/RL/Numerics`] run the same
recurrences in any configured FloatLib binary format and return `Except String ...`. The examples
run them at FloatLib's `Binary32`, the type `ExecFloat.Binary 8 23` whose semantics
{ref "fp32-soundness"}[Float32 Soundness] describes.

The checks begin at the conversion of host values. Casting a binary64 value into the executable
binary32 type can overflow, and the cast then returns an error instead of an infinity:

```lean (name := rlCastReject)
-- Reject a host value whose conversion overflows the
-- binary32 range.
#eval match (RL.Checked.ofFloat 1e39 :
    Except String Binary32) with
  | .ok _ => "accepted"
  | .error _ => "rejected before it reached the update"
```

```leanOutput rlCastReject (whitespace := lax)
"rejected before it reached the update"
```

The full error message names the input and the resulting value. The example matches on the
constructor to keep the rejection of $`10^{39}` short. An accepted value carries its bit pattern
(this type is a binary32 encoding, not a real number):

```lean (name := rlCastOk)
-- Inspect the accepted binary32 encoding of one half.
#eval (RL.Checked.ofFloat 0.5).map
  ExecFloat.Binary.toBits32
```

```leanOutput rlCastOk (whitespace := lax)
Except.ok 1056964608
```

$`1056964608` (`0x3F000000`) is the binary32 encoding of $`0.5`.

The discounted backup is $`r` at a terminal step and $`r+\gamma\,V(s')` otherwise. On ordinary
inputs, with the reward given the type `Binary32`:

```lean (name := rlBackupOk)
-- Compute one reward plus a discounted, nonterminal
-- bootstrap.
open RL.Checked in
#eval
  let r :=
    discountedBackup (1 : Binary32) (1 / 2) 2 false
  r.map (Float32.toFloat ∘ ExecFloat.Binary.toFloat32)
```

```leanOutput rlBackupOk (whitespace := lax)
Except.ok 2.000000
```

With a bootstrap value that is already infinite:

```lean (name := rlBackupInf)
-- Supply an infinite critic value to locate the failed
-- intermediate operation.
open RL.Checked in
#eval discountedBackup (1 : Binary32) (1 / 2)
  (ExecFloat.Binary.infinity false) false
```

```leanOutput rlBackupInf (whitespace := lax)
Except.error "RL numerics: non-finite value at
  discountedBackup/mul(gamma,bootstrap): inf"
```

The label names the routine and the multiplication that produced the non-finite value,
$`\gamma\cdot V(s')`. A terminal step reads neither $`\gamma` nor $`V(s')`, so the same infinite
bootstrap with `done := true` returns the reward. This checked routine and the interval form below
are one program, `RL.LabelledArithmetic.discountedBackup`, run in two arithmetics, and in the plain
arithmetic of a scalar type the program is the spec `RL.discountedBackup`
(`RL.LabelledArithmetic.plain_discountedBackup`), so all three perform the same operations in the
same order. Inside a larger checked routine the label names that routine, as
`gae/mul(gamma,bootstrap)` does in the checked GAE, so the diagnostic locates the failing
calculation within the update.

For background on formal floating-point analysis, see {Informal.citep flocq2011}[]. The same
recurrence can also be run with intervals: compute the returns in binary32, propagate intervals
alongside them, and check whether each binary32 result lies inside its interval:

```lean (name := rlEnclosure)
-- Compare the checked recurrence’s values with
-- independently propagated intervals.
open RL.Checked in
#eval do
  let g : Binary32 ← RL.Checked.ofFloat 0.5
  let r ← castTensor (s := [3])
    ([1.0, 2.0, 3.0] : Tensor Float [3])
  let out ← discountedReturns (n := 3) g r
  let iv := discountedReturnsIntervals (n := 3) g r
  pure (isReturnVectorEnclosed (n := 3) out iv)
```

```leanOutput rlEnclosure (whitespace := lax)
Except.ok true
```

The two parts of `Except.ok true` are separate conditions: the outer constructor says the checked
binary32 calculations completed, and the Boolean says their returned values passed the enclosure
test. A failed cast or intermediate overflow would return an error before there were finite results
to compare. The dyadic three-reward example has known expected values. It shows how the numerical
checks connect to the recurrence, and it doesn't estimate error for an unknown long trajectory.

## Finiteness And Refinement Hypotheses

An equality proving that the checked routine returns `.ok` supplies the finiteness hypotheses
needed by refinement theorems:

```lean (name := rlBackupBridge)
-- Successful execution gives both the spec equality and
-- finite intermediate values.
open RL.Checked RL in
example
    (reward gamma bootstrap out : ExecFloat.Binary 8 23)
    (done : Bool)
    (h : Checked.discountedBackup
      reward gamma bootstrap done = .ok out) :
    (if done then ExecFloat.Binary.isFinite reward = true
      else
        ExecFloat.Binary.isFinite
          (ExecFloat.mul gamma bootstrap) = true ∧
        ExecFloat.Binary.isFinite
          (ExecFloat.add reward
            (ExecFloat.mul gamma bootstrap)) = true) ∧
    out = RL.discountedBackup reward gamma bootstrap done :=
  discountedBackup_eq_ok reward gamma bootstrap done out h
```

The second conjunct says the checked routine agrees with the spec-layer formula, and the first says
every value the routine computed was finite (the reward at a terminal step, the product and the sum
otherwise). One successful call therefore gives both the value equality and the finiteness
conditions that the bridge theorems in
{src "TorchLean/Verify/RuntimeApprox/RL/Backup.lean"}[`TorchLean.Verify.RuntimeApprox.RL.Backup`]
ask for.

These results cover selected scalar recurrences. They do not establish agreement with a parallel
CUDA implementation or bound the numerical error of a complete PPO training run.

# GridWorld

GridWorld is a grid environment defined in Lean, in
{src "TorchLeanExamples/Models/RL/GridWorld/Env.lean"}[`TorchLeanExamples.Models.RL.GridWorld.Env`].
An action is one of four directions, the next cell can be computed without an external simulator,
and in the PPO example an observation is the one-hot vector of the current cell. The training run
and the MDP theorems use the same transition and reward definitions, so a statement about the
specification and a measurement of the trained policy refer to the same environment.

## Environment Definition

The state is a pair of `Fin` coordinates. Movement is border-clamped instead of wrapping or
erroring:

```lean (name := rlClamp)
-- An upward action at the top boundary leaves the state
-- unchanged.
open TorchLeanExamples.Models.RL.GridWorld in
#eval nextState (width := 4) (height := 4)
  (0, 0) Action.up
```

```leanOutput rlClamp (whitespace := lax)
(0, 0)
```

```lean (name := rlClampRight)
-- A rightward action at the final column is clamped at that
-- column.
open TorchLeanExamples.Models.RL.GridWorld in
#eval nextState (width := 4) (height := 4)
  (1, 3) Action.right
```

```leanOutput rlClampRight (whitespace := lax)
(1, 3)
```

Clamping makes the transition a total function, so the environment needs no error case and the
induced MDP has no absorbing failure state.

For the finite MDP layer, coordinates are flattened row-major through Mathlib's `finProdFinEquiv`
{Informal.citep mathlib2020}[]:

```lean (name := rlEncode)
-- Flatten one coordinate pair and decode its corresponding
-- state index.
open TorchLeanExamples.Models.RL.GridWorld in
#eval (encode (width := 4) (height := 4) (1, 3),
  decode (width := 4) (height := 4) 7)
```

```leanOutput rlEncode (whitespace := lax)
(7, 1, 3)
```

The Mathlib equivalence supplies both the encoding and its inverse laws, so later proofs can use
the flattening as a bijection.

The following definition fixes the $`4\times4` grid and its reward rule, and the theorem computes
the reward for a step that does not reach the goal:

```lean (name := rlGridDefs)
/-- The 4x4 grid used throughout this chapter. -/
noncomputable def rlGrid :
    TorchLeanExamples.Models.RL.GridWorld ℝ 4 4 :=
  { start := (0, 0), goal := (3, 3), discount := 99/100 }

open TorchLeanExamples.Models.RL.GridWorld in
/-- A step that does not enter the goal costs one unit. -/
theorem rlGridStepCost :
    (rlGrid.step (0, 0) Action.right).reward = -1 := by
  norm_num [step, rlGrid, nextState, Action.right,
    Action.up, Action.down, Action.left, colRight,
    Prod.ext_iff, Fin.ext_iff]
```

Because the reward has type `ℝ`, the block proves an equality and evaluates no float. In the
specification the reward is exactly $`-1`, and rounding isn't part of this statement. After
unfolding the step definition, `norm_num` discharges $`(0,0)\neq(3,3)` and $`(0,1)\neq(3,3)`
(using `Fin.ext_iff`) and reads off the reward field. A change to the reward convention would
require revisiting this proof.

## MDP Validity

The Bellman theorems above take `Valid mdp` as a hypothesis. GridWorld satisfies it, and the only
proof obligation left is the discount condition:

```lean (name := rlValidCheck)
-- GridWorld's deterministic successor induces a valid
-- MDP.
open TorchLeanExamples.Models.RL.GridWorld in
#check @toMDP_valid
```

```leanOutput rlValidCheck (whitespace := lax)
@toMDP_valid : ∀ {width height : ℕ} {rewards : Rewards ℝ width height}
  (gw : TorchLeanExamples.Models.RL.GridWorld ℝ width height),
  0 ≤ gw.discount → gw.discount < 1 → (gw.toMDP rewards).Valid
```

`toMDP` reads the grid under any rewards as a deterministic MDP on the flattened cells, and the
theorem is `valid_of_deterministic`: on a finite state space every successor, reward and terminal
flag is measurable, so only the discount is left. Applying it to the grid defined above takes two
`norm_num` calls:

```lean (name := rlValidGrid)
open TorchLeanExamples.Models.RL.GridWorld in
/-- The MDP induced by `rlGrid` is well formed. -/
theorem rlGridValid : RL.MDP.Valid rlGrid.toMDP :=
  toMDP_valid
    rlGrid (by norm_num [rlGrid]) (by norm_num [rlGrid])
```

The `ppo_gridworld` example proves the same statement for its own grid, and that theorem is what
its banner refers to when it says a formal MDP validity proof is available.

These Bellman results concern an operator on value functions with a known transition law. PPO
optimizes a parameterized stochastic policy from sampled finite trajectories with a clipped
surrogate and a learned critic, so the operator theorems don't establish convergence of that
sampled optimization procedure.

## A PPO Run

`ppo_gridworld` trains the actor and critic above on the $`4\times4` grid with a rollout horizon of
64. One update on the CPU, with the artifacts written to files:

```terminal
# Keep the evaluation path and policy so the measured return
# can be reconstructed.
scripts/lake.sh exe torchlean ppo_gridworld --device cpu \
  --updates 1 \
  --eval-every 1 --eval-episodes 1 --eval-max-steps 8 \
  --log /tmp/ppo-gridworld-trainlog.json \
  --policy /tmp/ppo-gridworld-policy.json \
  --path /tmp/ppo-gridworld-path.json
```

A captured run produced the following output and exited 0. Terminal transcripts on this page record
earlier runs (banners and results can change with the backend, seed, and package versions).

```terminal +output
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
ppo_gridworld: PPO on Lean-native GridWorld (4x4, horizon=64) (device=cpu)
  env: pure Lean dynamics + boundary contract check + formal MDP validity proof available
  eval(step=0) avg_return=1.600000
  update=1 avg_return=1.600000
  wrote TrainLog JSON: /tmp/ppo-gridworld-trainlog.json
ppo_gridworld: wrote policy snapshot to /tmp/ppo-gridworld-policy.json
ppo_gridworld: wrote path snapshot to /tmp/ppo-gridworld-path.json
ppo_gridworld: done
ppo_gridworld: ok
```

The transcript contains four kinds of information:

1. The two `[TorchLean]` banners are configuration facts, described in {ref "cli"}[the command-line
   reference].
2. `update=1` is an execution fact: the PPO program completed one rollout/update cycle without
   failing a contract check (the configured optimization epochs reuse that collected batch).
3. Both `avg_return` numbers are measurements from one seeded run, not properties of PPO.
4. The `env:` line refers to the validity theorem of the previous section, a theorem about the
   specification.

The implementation is in {src "TorchLeanExamples/Models/RL/PPOGridWorld.lean"}[
`TorchLeanExamples/Models/RL/PPOGridWorld.lean`]. Training collection uses the horizon of
sixty-four, while the eight-step evaluation cap applies to a separate greedy episode, and the two
need not have the same length. The command uses eight optimization epochs per collected rollout,
so `--updates 1` is neither a count of individual environment actions nor one gradient evaluation.

## Policy And Path Artifacts

The evaluation metric is {src "TorchLean/NN/RL/Eval.lean"}[`RL.Eval.meanReward`], the undiscounted
sum of rewards over a greedy episode (capped at `--eval-max-steps`). The command also writes the
greedy policy and path, and with the reward definition these artifacts determine both reported
returns. The initial return equals the return after the update even though the update changed the
policy, and the artifacts show why.

In the path artifact, states are decoded `(row, column)` pairs:

```
before: [[0,0],[0,1],[0,2],[1,2],[0,2],[1,2],[0,2],[1,2],[0,2]]
after:  [[0,0],[0,1],[0,2],[1,2],[0,2],[1,2],[0,2],[1,2],[0,2]]
```

The two greedy policies follow the same path: three steps toward the goal, then five steps between
`(1,2)` and `(0,2)`. The policy artifact accounts for this. Actions are encoded `0=up`, `1=down`,
`2=left`, `3=right`, and state index `row * 4 + column` is the row-major flattening:

```
before: [3, 3, 1, 0, 2, 2, 0, 1, 3, 3, 2, 3, 1, 3, 0, 2]
after:  [3, 3, 1, 0, 2, 2, 0, 2, 3, 1, 2, 3, 1, 2, 1, 2]
```

Along the visited cells, both rows give the same actions: cell 0 right, cell 1 right, cell 2 down,
and cell 6 up, back to cell 2. That is the recorded path. The update changed the action at cells 7,
9, 13 and 14, and the path visits none of them, so the evaluation can't detect the change.

The path contains nine states because eight transitions need a starting state and a successor for
every action. The policy snapshot, by contrast, assigns an action to every cell, including cells
the path never visits. Reading the two together checks that the chosen actions explain the observed
transitions, and shows that an unchanged return does not imply an unchanged policy.
`#gridworld_policy_file_view` and `#gridworld_path_file_view` render both files on the grid; see
{ref "widgets"}[Widgets].

## Reward Shaping And The Evaluation Return

Under its default sparse rewards, `TorchLeanExamples.Models.RL.GridWorld.Env` pays $`-1` for every
non-terminal step, so no episode can have a positive total. The example program runs the same
`step` under dense progress rewards, `shapedRewards`:

```
-- Reward distance reduction, then charge a small cost for
-- spending another step.
def shapedRewards : GridWorld.Rewards Float width height :=
  { toGoal := 1
    move := fun pos next =>
      goalDistance pos - goalDistance next - 0.05 }
```

The shaped variant gives reward $`+1` for entering the goal, $`0` once at the goal (the absorbing
reward under every `Rewards`), and a declared reward range of $`[-1.05, 1]`.

Reward shaping changes the objective presented to the learner, and the example records it next to
the environment. There are two environments to distinguish: the sparse specification used by the
MDP theorems and the shaped variant used by the optimizer. They share one `step` but don't define
the same value function. A value is an expected accumulated reward under a particular reward
convention and discount, so changing the progress rewards can change which policy is preferred
unless an appropriate invariance result is supplied. Keeping the two apart lets us use the
GridWorld theorem for its stated MDP without transferring an optimality claim to the shaped PPO
experiment.

The returns can then be computed by hand. Manhattan distance to the goal $`(3,3)` along the path
runs $`6,5,4,3` and then alternates between $`4` and $`3`:

:::table +header
*
  * Step
  * From
  * To
  * Progress
  * Reward
*
  * 1
  * (0,0)
  * (0,1)
  * $`+1`
  * $`0.95`
*
  * 2
  * (0,1)
  * (0,2)
  * $`+1`
  * $`0.95`
*
  * 3
  * (0,2)
  * (1,2)
  * $`+1`
  * $`0.95`
*
  * 4, 6, 8
  * (1,2)
  * (0,2)
  * $`-1`
  * $`-1.05` each
*
  * 5, 7
  * (0,2)
  * (1,2)
  * $`+1`
  * $`0.95` each
:::

Since the metric is an undiscounted sum, the spec-layer return function at $`\gamma=1` and exact
rational arithmetic computes it. The first entry of the result is the total return from the first
step:

```lean (name := rlAfterReturn)
-- Read the first entry as the undiscounted total of this
-- eight-step path.
#eval RL.discountedReturns (α := ℚ) 1
  ([19/20, 19/20, 19/20, -21/20,
    19/20, -21/20, 19/20, -21/20] : Tensor ℚ [8])
```

```leanOutput rlAfterReturn (whitespace := lax)
[(8 : Rat)/5, (13 : Rat)/20, (-3 : Rat)/10, (-5 : Rat)/4,
 (-1 : Rat)/5, (-23 : Rat)/20, (-1 : Rat)/10, (-21 : Rat)/20]
```

$`8/5 = 1.6` is the number the command reported before and after the update, because the two
paths are the same. Under the shaped reward, the return measures progress toward the goal, and
neither policy reaches the goal within this evaluation.

At every timestep the return tensor lists a suffix total. Its first coordinate summarizes the whole
evaluation, and the later coordinates give the reward remaining after each visited state. In this
path, every suffix from the third step on is negative: from each of those steps the path takes at
least as many steps away from the goal as toward it, and a step away costs `1.05` while a step
toward earns `0.95`. Training uses the full vector even when the evaluation report displays only
one total. A sum over the entire tensor would count the same rewards repeatedly and wouldn't
reproduce the episode metric.

# External Environments

GridWorld's transition function is a Lean definition that proofs can refer to. CartPole instead
runs in Gymnasium (a Python library), and its transitions enter Lean through a checked
communication boundary.

Lean communicates with a Python subprocess over JSON lines (one object per line) and checks a
contract on its side of the exchange.
{src "scripts/rl/gymnasium_server.py"}[`scripts/rl/gymnasium_server.py`] is the subprocess, and its
docstring explains how to run the file by itself and type the protocol by hand. An exchange:

```terminal +output
$ python3 scripts/rl/gymnasium_server.py --env-id CartPole-v1
{"cmd": "describe"}
{"ok":true,"n_actions":2,"obs_shape":[4],"obs_dtype":"float32"}
{"cmd": "reset", "seed": 0}
{"ok":true,"obs":[0.013696168549358845,
                  -0.023021329194307327,
                  -0.04590264707803726,
                  -0.04834723472595215]}
{"cmd": "step", "action": 0}
{"ok":true,"obs":[0.013235742226243019,
                  0.17272774875164032,
                  -0.04686959087848663,
                  -0.3551521897315979],
 "reward":1.0,"terminated":false,"truncated":false}
{"cmd": "step", "action": 99}
{"ok":false,"error":"AssertionError: 99 (<class 'int'>) invalid"}
{"cmd": "close"}
{"ok":true}
```

The observation lines are wrapped to fit the page (on the wire each reply is one line). Lean
constructs its tensor shapes from the dimensions in the `describe` reply. Gymnasium's `terminated`
and `truncated` arrive as separate flags: an external time-limit truncation generally retains the
value bootstrap, while termination ends it. The PPO collector records both flags, the step's
`EpisodeBoundary`. GAE uses `terminated` to mask the next-state value and `isDone` to stop
advantage continuation. A truncated step therefore bootstraps from the final observation before
auto-reset, without including rewards from the following episode. Training and the rollout viewer
use the same calculation: PPO's `Rollout.generalizedAdvantages` calls the generic `RL.gae` with
`terminated` and `isDone`. There's no single-mask variant, so pass the same mask twice only when
every episode end is a true termination.

Python refuses the out-of-range action. Since the `close` command gets an acknowledgement, the Lean
side can distinguish a clean shutdown from a crash.

The `describe` handshake fixes the observation and action contract before any training tensors are
constructed. CartPole supplies four real-valued observations and two actions. Once that boundary
has been checked, the common collector uses the same rollout structure. The Python process still
owns the transition dynamics: a successful JSON exchange establishes that the data reached Lean in
the expected form, and it doesn't prove how the simulator produced that data.

## Transition Contracts

Every message that comes back is checked against a
{src "TorchLean/NN/RL/Boundary.lean"}[`RL.Boundary.Contract`]
before it becomes a `Transition`. A contract records the range, finiteness and flag checks
requested by its caller. The two environment examples declare:

:::table +header
*
  * Environment
  * `observationRange?`
  * `rewardRange?`
  * Finiteness
*
  * GridWorld (Lean-native)
  * `some (0, 1)`
  * `some (-1.05, 1)`
  * both on
*
  * CartPole (Gymnasium)
  * `none`
  * `none`
  * both on
:::

GridWorld's one-hot observations permit a $`[0,1]` range check. CartPole's contract leaves the
ranges unspecified. Both contracts require finite observations and rewards, rejecting NaNs and
infinities before they reach an update.

The following contract uses GridWorld's range settings and also enables the done-flag exclusivity
check that the shipped example leaves off:

```lean (name := rlContractDef)
/-- A contract for a 2-wide observation and 4 actions. -/
def rlContract : RL.Boundary.Contract [2] 4 :=
  { checkObservationFinite := true
    checkRewardFinite := true
    observationRange? := some (0, 1)
    rewardRange? := some (-1.05, 1)
    requireExclusiveDoneFlags := true }

/-- An in-range observation pair. -/
def rlObs : Tensor Float [2] := [0.25, 0.75]

/-- An observation with an entry above the upper bound. -/
def rlObsBad : Tensor Float [2] := [0.25, 1.75]
```

A well formed step passes and yields a typed transition. Printing its reward shows that the
`Except` carries a value, not only a verdict:

```lean (name := rlCheckOk)
-- Preserve the accepted reward while checking both
-- observations and the action.
#eval (RL.Boundary.checkTransition rlContract rlObs rlObs 2
  0.95 false false).map (fun tr => tr.reward)
```

```leanOutput rlCheckOk (whitespace := lax)
Except.ok 0.950000
```

A NaN reward is rejected with a message naming the field:

```lean (name := rlCheckNaN)
-- Exercise reward finiteness without changing any other
-- transition field.
#eval (RL.Boundary.checkTransition rlContract rlObs rlObs 2
  (0.0 / 0.0) false false).map (fun tr => tr.reward)
```

```leanOutput rlCheckNaN (whitespace := lax)
Except.error "RL boundary: reward must be finite, got NaN"
```

A reward that is finite but outside the declared range is rejected with both numbers, which
identifies an environment wrapper that has rescaled its rewards:

```lean (name := rlCheckRange)
-- A finite reward can still violate the environment’s
-- declared range.
#eval (RL.Boundary.checkTransition rlContract rlObs rlObs 2
  7.5 false false).map (fun tr => tr.reward)
```

```leanOutput rlCheckRange (whitespace := lax)
Except.error "RL boundary: reward must lie in
  [-1.050000, 1.000000], got 7.500000"
```

The observation check names the field, so a bad `nextObservation` is distinguished from a bad
`observation`:

```lean (name := rlCheckObs)
-- Change only the next observation to identify that field
-- in the error.
#eval (RL.Boundary.checkTransition rlContract rlObs rlObsBad
  2 0.95 false false).map (fun tr => tr.reward)
```

```leanOutput rlCheckObs (whitespace := lax)
Except.error "RL boundary: nextObservation tensor out of
  range: expected all entries in [0.000000, 1.000000]."
```

With exclusivity requested, a step with both `terminated` and `truncated` set is rejected.
Gymnasium does not promise that the two are mutually exclusive, so the check is opt-in:

```lean (name := rlCheckFlags)
-- This contract explicitly forbids simultaneous termination
-- and truncation flags.
#eval (RL.Boundary.checkTransition rlContract rlObs rlObs 2
  0.95 true true).map (fun tr => tr.reward)
```

```leanOutput rlCheckFlags (whitespace := lax)
Except.error "RL boundary: both `terminated` and
  `truncated` are true (contract requires exclusivity)."
```

The action check turns an untyped index from outside into a `Fin nActions`:

```lean (name := rlCheckAction)
-- Seven cannot index an action space containing four
-- choices.
#eval RL.Boundary.checkAction 4 7
```

```leanOutput rlCheckAction (whitespace := lax)
Except.error "RL boundary: action out of range:
  7 (nActions=4)."
```

After this check, the action has type `Fin nActions`, and subsequent indexing uses that bounded
index without repeating the range check.

## Checker Soundness

The checker returns the transition together with the proof that it meets the declared contract:

```lean (name := rlContractBridge)
-- The proof a checked transition carries for its
-- contract.
open RL.Boundary in
#check @CheckedTransition.holds
```

```leanOutput rlContractBridge (whitespace := lax)
@CheckedTransition.holds : ∀ {observationShape : Shape} {nActions : ℕ}
  {c : Contract observationShape nActions} (self : CheckedTransition c),
  ContractHolds c self.toObservedTransition
```

`ContractHolds` is a Prop-level structure with one field per clause of the contract (the done
flags, the reward, and both observations). `checkTransitionFin` builds the proof from one soundness
lemma per check (`checkDoneFlags_sound`, `checkReward_sound`, `checkObservation_sound`), and
`checkTransitionFin_toObservedTransition` says that the transition it returns is the one it was
given. A checked session returns such a transition from every step, so downstream lemmas take the
contract hypotheses from the data they are about. Native execution erases the proof: it lives in
the type of the value the program holds, not in a printed `.ok`. This is proof-carrying code in
miniature {Informal.citep necula1997}[]: the untrusted producer supplies data, the consumer checks
it once at the boundary, and downstream lemmas use the resulting contract hypotheses.

The proof establishes the checked contract clauses. An environment with incorrect dynamics could
still emit finite, correctly shaped values that pass those checks. Agreement with CartPole's
intended dynamics requires a separate specification.

## CartPole

`ppo_cartpole` runs the same PPO loop and collector against Gymnasium. The following transcript
records 30 updates with the shipped hyperparameters, evaluating every fifth update over five
episodes with a 200-step cap:

```terminal +output
$ torchlean ppo_cartpole --updates 30 --eval-every 5 \
    --eval-episodes 5 --eval-max-steps 200 \
    --log rl-cartpole-log.json
[TorchLean] arithmetic: native binary32
[TorchLean] device: cpu
ppo_cartpole: PPO on CartPole-v1 (horizon=64) (device=cpu)
  env: Python Gymnasium subprocess (JSON-lines bridge)
       + Lean boundary contract
  eval(step=0) avg_return=28.400000
  update=5 avg_return=27.600000
  update=10 avg_return=35.200000
  update=15 avg_return=34.200000
  update=20 avg_return=37.600000
  update=25 avg_return=30.800000
  update=30 avg_return=41.200000
  wrote TrainLog JSON: rl-cartpole-log.json
ppo_cartpole: done
ppo_cartpole: ok
```

The evaluated greedy policy survives about 28 steps before training and about 41 after thirty
updates, far below the 200-step cap. With horizon $`64`, thirty updates collect roughly two thousand
environment steps. Each point averages only five episodes, and the curve is not monotone: update 25
scores below update 20. This run alone doesn't show whether collecting more steps would keep
raising the return.

For CartPole, `avg_return` is capped by `--eval-max-steps`: an episode that survives all eight
steps under an eight-step cap reports `8.000000`, so that measurement can't distinguish policies
that survive eight steps from those that survive much longer. The run above uses $`200`, and the
JSON log records the cap alongside the curve.

# Replay Buffers And DQN

PPO reuses a collected rollout for its optimization epochs and then collects another rollout. DQN
retains past transitions for later updates {Informal.citep dqn2015}[]. Drawing random minibatches
from that buffer lets an update combine transitions collected at different times. The example
below uses a deterministic sampler whose selected entries can be inspected.

A replay buffer keeps its size within its capacity. Pushing three transitions into a buffer of
capacity two exercises the full-buffer case:

```lean (name := rlReplay)
/-- A one-entry observation, keeping the print short. -/
def rlObsOne (x : Float) : Tensor Float [1] :=
  [x]

open RL.Replay in
#eval
  let mk (k : Float) : RL.Transition Float [1] (Fin 2) :=
    { state := rlObsOne k, action := ⟨0, by decide⟩,
      reward := k, nextState := rlObsOne k,
      terminated := false, truncated := false }
  let b0 : Buffer (RL.Transition Float [1] (Fin 2)) :=
    Buffer.empty 2
  let b := ((b0.push (mk 1)).push (mk 2)).push (mk 3)
  (b.size, b.items.map (fun tr => tr.reward))
```

```leanOutput rlReplay (whitespace := lax)
(2, #[2.000000, 3.000000])
```

The oldest transition is evicted and the size stays at the capacity. A bounded Python `deque` has
the same eviction behavior:

```
# Compare oldest-first eviction with a capacity-two Python
# container.
>>> from collections import deque
>>> b = deque(maxlen=2)
>>> for k in (1.0, 2.0, 3.0): b.append(k)
>>> list(b)
[2.0, 3.0]
```

TorchLean also proves the size after pushing into a full buffer:

```lean (name := rlPushFull)
-- Positivity and a full initial buffer are needed for this
-- capacity equality.
open RL.Replay.Buffer in
#check @size_items_push_of_full
```

```leanOutput rlPushFull (whitespace := lax)
@size_items_push_of_full : ∀ {Item : Type}
  (b : RL.Replay.Buffer Item) (t : Item),
  0 < b.capacity → b.items.size = b.capacity →
    (b.push t).items.size = b.capacity
```

`size_items_push_of_room` says the size increases by one when it's below capacity.
`size_items_push_of_full` says it stays at capacity when the buffer is full and capacity is
positive. These are size statements under their respective hypotheses. The push definition
appends the new transition and, if necessary, removes the oldest entry, but the displayed size
theorem alone doesn't establish which transitions were retained.

The type also fixes the items. `Buffer (RL.Transition Float [1] (Fin 2))` fixes the observation
shape and the action type, here two discrete actions, which is why the literal above needs
`by decide`. A continuous-control buffer takes `Tensor Float [d]` as its action type, and
AlphaZero's buffer holds self-play positions (`RL.Search.AlphaZero.Position`). A `deque` does not
check these fields when an item is appended, and its callers must arrange those checks separately.

## A DQN Example

`dqn_replay` uses two transitions and two hand-written Q-functions, with no training loop, which is
small enough to follow each TD target into both loss functions.

```terminal +output
$ torchlean dqn_replay
dqn_replay: begin
stored transitions: 2
sampled transitions: 4
DQN minibatch MSE loss:   0.917800
DQN minibatch Huber loss: 0.452500
soft target update example: 1.000000
dqn_replay: ok
```

`sampleContiguous` indexes modulo the buffer size, so a batch of four from a buffer of two contains
each transition twice. This deterministic wraparound repeats data without decorrelating samples.
Callers that need randomized replay must choose a sampler with that policy.

The observations are two-dimensional, there are three actions, and both Q-functions are affine in
the features:

```lean (name := rlDqnSetup)
/-- The first observation in the `dqn_replay` example. -/
def rlObsA : Tensor Float [2] := [0.0, 1.0]

/-- The second observation, and the first's next state. -/
def rlObsB : Tensor Float [2] := [1.0, 0.0]

/-- The example's online Q-function. -/
def rlOnlineQ (obs : Tensor Float [2]) : Tensor Float [3] :=
  [obs[0] + 0.2, obs[1] + 1.0, 0.5]

/-- The example's frozen target Q-function. -/
def rlTargetQ (obs : Tensor Float [2]) : Tensor Float [3] :=
  [0.1 + obs[1], 1.4 + obs[0], 0.3]

/-- The non-terminal transition stored by the example. -/
def rlTrA : RL.Transition Float [2] (Fin 3) :=
  { state := rlObsA, action := 1, reward := 1.0,
    nextState := rlObsB, terminated := false,
    truncated := false }

/-- The terminal transition stored by the example. -/
def rlTrB : RL.Transition Float [2] (Fin 3) :=
  { state := rlObsB, action := 0, reward := 0.5,
    nextState := rlObsA, terminated := true,
    truncated := false }
```

The two Q-functions at the states that matter for the first transition:

```lean (name := rlDqnQ)
-- Inspect the online action prediction and the target
-- network’s next-state scores.
#eval (rlOnlineQ rlObsA, rlTargetQ rlObsB)
```

```leanOutput rlDqnQ (whitespace := lax)
([0.200000, 2.000000, 0.500000],
  [0.100000, 2.400000, 0.300000])
```

Transition A took action $`1`, so the prediction is $`Q_\theta(s,1)=2.0`. It isn't terminal, so the
target bootstraps from the frozen network:
$`y=r+\gamma\max_a Q_{\bar\theta}(s',a)=1.0+0.9\cdot 2.4=3.16`. The TD error is $`2.0-3.16=-1.16`,
so the squared loss is $`1.3456` and the Huber loss with $`\delta=1` is in the linear regime,
$`|e|-\tfrac12=0.66`. Transition B took action $`0` from $`s'=[1,0]`, predicting $`1.2`, and it is
terminal, so the target is just $`r=0.5`. Its error is $`0.7`, squared $`0.49`, Huber
$`\tfrac12(0.7)^2=0.245`. Lean computes the same four values:

```lean (name := rlDqnLossA)
-- The nonterminal target includes the maximum next-state
-- target value.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9 rlTrA
```

```leanOutput rlDqnLossA (whitespace := lax)
1.345600
```

```lean (name := rlDqnLossB)
-- The terminal target contains only its immediate reward.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9 rlTrB
```

```leanOutput rlDqnLossB (whitespace := lax)
0.490000
```

```lean (name := rlDqnHuberA)
-- Error magnitude above one enters the linear branch of the
-- Huber loss.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9 rlTrA
  (error := fun prediction target =>
    Loss.Huber.term prediction target 1.0)
```

```leanOutput rlDqnHuberA (whitespace := lax)
0.660000
```

```lean (name := rlDqnHuberB)
-- Error magnitude below one remains in the quadratic
-- branch.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9 rlTrB
  (error := fun prediction target =>
    Loss.Huber.term prediction target 1.0)
```

```leanOutput rlDqnHuberB (whitespace := lax)
0.245000
```

`RL.DQN.loss` uses squared error by default. Supply `error` to choose another scalar loss,
`batch := true` to average a replay batch, or `double := true` to select next actions with the
online network and evaluate them with the target network.

Both minibatch losses are means, and because the batch is `[A, B, A, B]` the mean over four equals
the mean over two: $`(1.3456+0.49)/2=0.9178` and $`(0.66+0.245)/2=0.4525`. These are the two
numbers the example printed:

```lean (name := rlDqnBatch)
-- Repeating both transitions equally preserves their mean
-- squared loss.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9
  #[rlTrA, rlTrB, rlTrA, rlTrB] (batch := true)
```

```leanOutput rlDqnBatch (whitespace := lax)
0.917800
```

```lean (name := rlDqnBatchHuber)
-- Apply the same repeated batch to the Huber objective.
#eval RL.DQN.loss rlOnlineQ rlTargetQ 0.9
  #[rlTrA, rlTrB, rlTrA, rlTrB] (batch := true)
  (error := fun prediction target =>
    Loss.Huber.term prediction target 1.0)
```

```leanOutput rlDqnBatchHuber (whitespace := lax)
0.452500
```

The target's `done` argument, a transition's `terminated` flag, decides whether the target
includes a next-state value. A time-limit truncation passes `false`, because the state after it
has a value. With the reward, discount and next-state values fixed:

```lean (name := rlDqnTarget)
-- The largest next-state value contributes when the
-- transition continues.
#eval RL.ValueLearning.dqnTarget 1.0 0.5 false
  ([2.0, 10.0, 4.0] : Tensor Float [3])
```

```leanOutput rlDqnTarget (whitespace := lax)
6.000000
```

```lean (name := rlDqnTargetDone)
-- Termination drops the bootstrap value.
#eval RL.ValueLearning.dqnTarget 1.0 0.5 true
  ([2.0, 10.0, 4.0] : Tensor Float [3])
```

```leanOutput rlDqnTargetDone (whitespace := lax)
1.000000
```

With $`r=1`, $`\gamma=\tfrac12`, and next-state values $`(2,10,4)`, the non-terminal target is
$`1+\tfrac12\cdot 10=6` and the terminal target is $`1`. `done := true` returns the reward
without reading the next-state values, so an infinite or NaN next-state value cannot reach a
terminal target.

The two transitions lie on opposite sides of the Huber threshold. For A, the linear branch reduces
the weight of a large residual compared with squared error. For B, the quadratic branch still
responds smoothly to a smaller residual. Repeating both transitions twice preserves their relative
weighting, which is why the minibatch mean is unchanged. Repeating only one would change the
empirical objective even though no new environment information had been collected.

## Target Networks

The last line of the example is a Polyak average {Informal.citep polyak1964}[], the standard way to
move a target network slowly toward the online one:

$$`\bar\theta\leftarrow\tau\theta+(1-\tau)\bar\theta.`

With $`\tau=\tfrac1{100}`, an online value of $`5` and a target of $`1`:

```lean (name := rlSoft)
-- Move the target one percent of the way toward the online
-- value.
#eval RL.DQN.updateTarget 0.01 5.0 1.0
```

```leanOutput rlSoft (whitespace := lax)
1.040000
```

This gives $`1+0.01\cdot(5-1)=1.04`. The `dqn_replay` transcript above uses online value 10,
target value 0 and weight 0.1, which gives 1. The real-valued theorem expresses the displacement as
a fraction of the original gap:

```lean (name := rlSoftThm)
-- Over the reals, the displacement equals the mixing weight
-- times the original gap.
open RL.DQN in
#check @updateTarget_sub_target
```

```leanOutput rlSoftThm (whitespace := lax)
updateTarget_sub_target : ∀ (tau online target : ℝ),
  updateTarget tau online target - target =
    tau * (online - target)
```

Written as `target + tau * (online - target)`, the update shows the contraction argument: for
$`0<\tau\le 1` the gap to the online parameters shrinks by a factor of $`1-\tau` per update. The
lemma is stated over $`\mathbb R` and not over `Float` because in floating point the identity
fails for extreme values, so an executable claim requires the binary32 treatment discussed earlier.

This identity concerns one scalar update. The buffer capacity invariants, terminal TD targets and
hand-computed losses above are specific checks on the implementation. A DQN convergence argument
would also have to address the replay distribution and the interaction of bootstrapping,
off-policy data and function approximation, and none of those results follow from the scalar
identity.

The target network is a temporarily fixed source of bootstrap values. Its delayed update keeps the
target of each regression step from moving immediately with the online prediction. With the online
value held fixed, the scalar averaging identity explains the synchronization rule. During learning
that online value also changes, so repeatedly applying the identity doesn't by itself give a
convergence theorem for the coupled online and target networks.

# Implementation And Proof Coverage

Specifications, runtime code and proofs are separate modules under `TorchLean/NN/RL` and
`TorchLean/Verify/RuntimeApprox/RL`, and the command registry identifies maintained examples. The
table pairs each implementation area with its proof scope.

:::table +header
*
  * Area
  * What exists
  * What is proved
*
  * Returns and GAE
  * returns, GAE, targets
  * common shape, pointwise target addition
*
  * Environments
  * `RL.Env`, GridWorld
  * `Env.size_rollout`, step and encoding
*
  * MDP theory
  * deterministic, finite stochastic, measurable
  * contraction, fixed point, bound, policy comparison
*
  * PPO
  * clipped objective, rollout collection
  * shape facts (evaluations are tests)
*
  * Binary32
  * checked returns and PPO helpers, intervals
  * finiteness, agreement with the spec
*
  * Trust boundary
  * contracts, checkers, JSON schema
  * checker soundness for `ContractHolds`
*
  * Replay and DQN
  * bounded FIFO buffer, TD targets, losses, Polyak
  * capacity invariants, Polyak over ℝ
:::

The MDP theorems apply to their named mathematical environments (the sparse-reward GridWorld among
them), while the executable PPO example uses the shaped reward described above. For a deployment,
check the selected environment contract, termination policy, arithmetic and runtime. The sections
above state these contracts beside the corresponding code.

# Exercises

The exercises recompute a return from a saved rollout and then change the horizon, the arithmetic
or a done flag to see which assumptions each check uses.

1. Run `torchlean ppo_gridworld --updates 40 --eval-episodes 1 --eval-max-steps 8
   --log /tmp/rl.json --path /tmp/rl-path.json`. Recompute the final return from that path
   and the shaped reward, rather than assuming it follows the one-update path shown above.
2. Change the discount in the `rlGrid` definition above to $`1` and see which hypothesis of
   `toMDP_valid` fails, and what the error message says.
3. Evaluate `discountedReturns` at `ℚ` on a reward tensor of your own, then evaluate the same tensor
   at `Float`, and find the shortest trajectory where the two answers disagree once you convert.
4. Write the GAE recursion in NumPy for $`\lambda=0.5` and cross-check three horizons against
   `RL.gae`. Then break the shapes on purpose and compare the two error
   messages.
5. Set `requireExclusiveDoneFlags := false` in `rlContract` and rerun the both-flags-true check.
   Then decide which setting you would want for a Gymnasium wrapper you did not write.
6. Change `batchSize := 4` to `batchSize := 16` in the DQN replay example source and predict the
   repeated sample loss before rebuilding and running it (the command has no batch-size flag).
7. Feed `RL.Checked.ofFloat` the largest binary64 value that still converts, then the next one
   up, and read both messages.
8. Run `ppo_cartpole` with `--eval-max-steps 8` and then with `--eval-max-steps 500`, and compare
   how the cap limits what each return curve can establish.

{ref "verification"}[Neural Network Verification] explains how executable checks connect to
mathematical claims. {ref "scientific-ml-verification"}[Scientific ML Verification] examines the
corresponding obligations for PDE surrogates, including the meaning of a measured residual.

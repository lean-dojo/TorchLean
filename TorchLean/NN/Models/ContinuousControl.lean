/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder
public import TorchLean.NN.Builder.MoE

/-!
# Continuous-Control Actor and Critic Models

`ContinuousControl.actor` and `ContinuousControl.critics` build the ReLU MLPs of DDPG, TD3 and
SAC from one `ContinuousControl.Config`, for observations of `observationWidth` features and
actions in `[-1, 1]^actionWidth`.

- `actor config .deterministic` is the deterministic policy `μ(s) = tanh(f(s))` of DDPG and TD3.
- `actor config .squashedGaussian` returns the mean and the log standard deviation of the Gaussian
  that SAC squashes through `tanh`, side by side in a row of `2 * actionWidth` entries.
- `critics config batch count` holds `count + 1` critics `Q_i(s, a)`, each an MLP on the
  observation and the action concatenated, with their values stacked along a leading axis by
  `nn.stackBranches`: one critic for DDPG, the twin critics of TD3 and SAC.

The hidden widths default to the `[256, 256]` of Fujimoto et al. (2018), Appendix C, and of the
MLP policies of Stable-Baselines3's `TD3` and `SAC`. A squashed-Gaussian actor with one linear
output of width `2 * actionWidth` is the two linear heads `mu` and `log_std` of
Stable-Baselines3's `SAC` actor on the shared trunk, with their rows concatenated.

References:
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (2015), ICLR 2016,
  Section 7: https://arxiv.org/abs/1509.02971
- Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (2018),
  ICML 2018, Appendix C: https://arxiv.org/abs/1802.09477
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), arXiv:1812.05905,
  Appendix C: https://arxiv.org/abs/1812.05905
- Stable-Baselines3 `TD3` and `SAC` policies:
  https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
-/

@[expose] public section

namespace TorchLean
namespace nn
namespace ContinuousControl

/-- The policy an actor represents. -/
inductive Policy where
  /-- A deterministic action `μ(s)`, the policy of DDPG and TD3. -/
  | deterministic
  /-- A `tanh`-squashed diagonal Gaussian, the policy of SAC. -/
  | squashedGaussian
deriving Repr, DecidableEq, Inhabited

/-- The width of the actor output: the action, or the mean and the log standard deviation. -/
def Policy.outputWidth : Policy → Nat → Nat
  | .deterministic, actionWidth => actionWidth
  | .squashedGaussian, actionWidth => actionWidth + actionWidth

/-- Sizes of the actor and the critics. -/
structure Config where
  /-- Number of features in each observation. -/
  observationWidth : Nat
  /-- Number of action dimensions, each in `[-1, 1]`. -/
  actionWidth : Nat
  /-- Hidden widths of the actor and of every critic. -/
  hiddenWidths : List Nat := [256, 256]
deriving Repr

/-- The MLP layout shared by the actor and the critics: ReLU after every hidden layer. -/
def Config.mlp (config : Config) : MLP.Config :=
  { hiddenWidths := config.hiddenWidths, activation := .relu }

/-- The actor MLP over observations with leading `batchShape`. A deterministic actor ends in
`tanh`: over the reals a finite logit gives an action in `(-1, 1)`, in floating point a finite
logit gives one in `[-1, 1]`, as `tanh 1000` rounds to `1` in binary64, and a NaN logit gives a
NaN action. -/
def actor (config : Config) (policy : Policy) (batchShape : Shape := []) :
    nn.Builder (nn.Sequential (batchShape ++ [config.observationWidth])
      (batchShape ++ [policy.outputWidth config.actionWidth])) :=
  match policy with
  | .deterministic =>
      nn.Sequential![
        nn.mlp config.observationWidth config.actionWidth config.mlp batchShape,
        nn.op .tanh
      ]
  | .squashedGaussian =>
      nn.mlp config.observationWidth (config.actionWidth + config.actionWidth) config.mlp
        batchShape

/-- One critic on a batch of observations and actions concatenated, returning one value per
row. -/
def critic (config : Config) (batch : Nat) :
    nn.Builder (nn.Sequential [batch, config.observationWidth + config.actionWidth] [batch]) :=
  nn.Sequential![
    nn.mlp (config.observationWidth + config.actionWidth) 1 config.mlp [batch],
    nn.op (.reshape (s := [batch, 1]) (t := [batch]) (by simp))
  ]

/-- `count + 1` critics, drawn from the builder's seed stream in order. -/
def criticFamily (config : Config) (batch : Nat) : (count : Nat) →
    nn.Builder (Fin (count + 1) →
      nn.Sequential [batch, config.observationWidth + config.actionWidth] [batch])
  | 0 => do
      let first ← critic config batch
      pure fun _ => first
  | count + 1 => do
      let first ← critic config batch
      let rest ← criticFamily config batch count
      pure (Fin.cases first rest)

/-- `count + 1` critics with their values stacked: row `i` holds `Q_i(s, a)` for every row of
the batch. Their states follow each other in order. -/
def critics (config : Config) (batch count : Nat) :
    nn.Builder (nn.Sequential [batch, config.observationWidth + config.actionWidth]
      [count + 1, batch]) := do
  let family ← criticFamily config batch count
  pure (nn.stackBranches count family)

end ContinuousControl
end nn
end TorchLean

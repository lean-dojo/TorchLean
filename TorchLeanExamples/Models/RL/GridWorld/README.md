# Lean-native GridWorld

Run `torchlean ppo_gridworld` to train an agent, then open the JSON snapshots in the Infoview
widgets to see how its policy changes. The environment and the proofs about its rewards and Markov
decision process are here too.

## An example

```lean
import TorchLeanExamples.Models.RL.GridWorld.Properties
import TorchLeanExamples.Models.RL.GridWorld.Widgets
open TorchLean TorchLeanExamples.Models.RL

-- The MDP view of the 4×4 grid from (0, 0) to (3, 3), under the sparse rewards, is valid.
example : RL.MDP.Valid (GridWorld.toMDP GridWorld.cornerToCorner) :=
  GridWorld.toMDP_valid _ (by norm_num [GridWorld.cornerToCorner])
    (by norm_num [GridWorld.cornerToCorner])

-- Draw the policy that always moves right in the infoview.
#gridworld_policy_view GridWorld.cornerToCorner, fun _ => GridWorld.Action.right
```

## Building and using it

- `Env.lean` (namespace `TorchLeanExamples.Models.RL`): `GridWorld α width height` with a `start`
  cell, a `goal` cell and a `discount` in the scalar type `α`, `ℝ` for the theorems and `Float`
  for `torchlean dynamic_programming`. A state is a `(row, col)` pair and the actions up, down, left
  and right are 0 to 3. A move past the border leaves that coordinate unchanged. `step` stays at
  the goal with reward 0, and terminates there or on reaching it; it pays `Rewards`' `toGoal` on
  reaching the goal and `move` for any other step, by default `Rewards.sparse` (0 and -1).
  `truncated` is always false. `toEnv` and `toMDP` view the grid under the same rewards as an
  environment and as a deterministic `RL.MDP` over `height * width` states, numbered row-major by
  `encode` and `decode`.
- `Properties.lean` (namespace `TorchLeanExamples.Models.RL.GridWorld`): `step_reward_bounds`
  (every reward of the sparse rewards lies in `[-1, 0]`, and `abs_toMDP_reward_le` for the MDP
  view) and `toMDP_valid` (the MDP view under any rewards is `RL.MDP.Valid` when `0 ≤ discount`
  and `discount < 1`).
- `Artifacts.lean` (namespace `TorchLeanExamples.Models.RL.GridWorld.Artifacts`): `Artifacts.Diff`,
  a before/after snapshot with the grid size and notes, and its JSON codecs `Artifacts.Codec.policy`
  (one action below 4 per cell, row-major) and `Artifacts.Codec.path` (`[row, col]` positions inside
  the grid). `Artifacts.Diff.writeJson` validates before writing and creates parent directories, and
  `Artifacts.Diff.readJson` validates what it reads.
- `Widgets.lean` (namespace `TorchLeanExamples.Models.RL.GridWorld`): `#gridworld_view gw, pos`,
  `#gridworld_policy_view gw, policy` and `#gridworld_path_view gw, path` draw a grid, a policy and
  a path. `#gridworld_policy_file_view gw, path` and `#gridworld_path_file_view gw, path` draw a
  saved snapshot, or an error panel when the file is missing or invalid. No widget runs training.

A short CPU run from the repository root saves the snapshots:

```bash
scripts/lake.sh exe torchlean ppo_gridworld --updates 1 --eval-every 1 \
  --eval-episodes 1 --eval-max-steps 8
```

It writes the training log `data/rl/ppo_gridworld_trainlog.json` and the snapshots
`data/rl/ppo_gridworld_policy.json` and `data/rl/ppo_gridworld_path.json`. `--log`, `--policy` and
`--path` change the three paths.

[`../PPOGridWorld.lean`](../PPOGridWorld.lean) trains PPO on a 4×4 grid from (0, 0) to (3, 3) with
horizon 64 and saves its snapshots with `Artifacts.Diff.writeJson`. Its `gridWorld α` (discount
99/100) is that grid in any scalar, and `realGridWorld_valid` applies `toMDP_valid` to
`gridWorld ℝ` under the sparse rewards. Training runs on the MDP view of `gridWorld Float` under
`shapedRewards`, 1 for reaching the goal and otherwise the decrease in Manhattan distance minus
0.05, with one-hot observations. No theorem relates the two rewards.

## Documentation

[`../PPOGridWorld/View.lean`](../PPOGridWorld/View.lean) draws the start cell and the saved
snapshots of a run, and
[`../../../DeepDives/WidgetGallery.lean`](../../../DeepDives/WidgetGallery.lean) shows the three
direct widgets. The guide's reinforcement-learning and widget chapters use `Properties.lean` and
`Widgets.lean`, and [`../README.md`](../README.md) lists the other RL examples.

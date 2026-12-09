# Reinforcement-learning examples

These are runnable RL commands, from PPO and DQN to bandits and tree search, and the editor views of
the artifacts they save. The algorithms, sessions and theorems they use are in
`TorchLean/NN/RL.lean` and `TorchLean/NN/RL/`.

## An example

```bash
scripts/lake.sh exe torchlean dynamic_programming
```

```text
dynamic_programming: begin
always-up return from the start: -10.000000
value iteration, 50 sweeps from zero:
   -4.095000   -3.439000   -2.710000   -1.900000
   -3.439000   -2.710000   -1.900000   -1.000000
   -2.710000   -1.900000   -1.000000    0.000000
   -1.900000   -1.000000    0.000000    0.000000
  ↓ ↓ ↓ ↓
  ↓ ↓ ↓ ↓
  ↓ ↓ ↓ ↓
  → → → G
  largest error against the closed form: 0.000000
  greedy return from the start: -4.095000
policy iteration from always-up, 50 evaluation sweeps per round:
  ↓ ↓ ↓ ↓
  ↓ ↓ ↓ ↓
  ↓ ↓ ↓ ↓
  → → → G
  stable: true
  return from the start: -4.095000
  closed form at the start: -4.095000
dynamic_programming: ok
```

`RL.MDP.valueIteration` and `RL.MDP.policyIteration` solve the 4×4 GridWorld with discount
`γ = 9/10`, where every step costs `-1` until the move that enters the goal. The definitions take
the scalar: the command runs them on `Float`, and `valueIteration_converges` applies
`RL.MDP.tendsto_valueIteration` to the same MDP over `ℝ`.

## Building and using them

| File | Commands | What it runs |
| --- | --- | --- |
| `PPOGridWorld.lean` | `ppo_gridworld` | PPO on the Lean GridWorld of [`GridWorld/`](GridWorld/README.md) |
| `A2CGridWorld.lean` | `a2c_gridworld` | A2C: the PPO runtime with the unclipped surrogate, one epoch per rollout, `lam = 1`, raw advantages and RMSprop |
| `PPOCartPole.lean`, `CartPole.lean` | `ppo_cartpole` | PPO on Gymnasium's `CartPole-v1`, or with `--lean-env` on the Lean cart-pole of `CartPole.lean` |
| `OffPolicyPointMass.lean` | `ddpg_point_mass`, `td3_point_mass`, `sac_point_mass` | the three settings of `RL.OffPolicy` on a point mass that has to reach `0` from `1` in ten steps |
| `TreeSearchNim.lean` | `uct_nim`, `alphazero_nim` | the two uses of `RL.Search.run` on Nim with a pile of ten |
| `DynamicProgramming.lean` | `dynamic_programming` | value iteration and policy iteration (`RL.MDP`) |
| `TabularGridWorld.lean` | `tabular_gridworld` | Q-learning, SARSA, Expected SARSA and Double Q-learning through `RL.Tabular.train` |
| `DQNGridWorld.lean` | `dqn_gridworld`, `double_dqn_gridworld` | DQN and Double DQN (`RL.DQN.Agent`) with one-hot observations, a replay buffer and a target network |
| `Bandits.lean` | `bandits` | ε-greedy, UCB1, Thompson sampling and the gradient bandit (`RL.Bandits`) on a Bernoulli and a Gaussian four-armed bandit |
| `DQNReplay.lean` | `dqn_replay` | a replay buffer and the DQN minibatch loss over hand-written Q functions |

Each command's `--help` lists its flags. The PPO commands train on CUDA too:

```bash
scripts/lake.sh -Kcuda=true exe torchlean ppo_gridworld --device cuda \
  --updates 1 --eval-every 1 --eval-episodes 1 --eval-max-steps 8
python3 -m pip install --user 'gymnasium>=1.0'
scripts/lake.sh -Kcuda=true exe torchlean ppo_cartpole --device cuda \
  --updates 1 --eval-every 1 --eval-episodes 1 --eval-max-steps 8
scripts/lake.sh exe torchlean ppo_cartpole --lean-env
```

`ppo_cartpole` talks to Gymnasium through `scripts/rl/gymnasium_server.py` over standard input and
output. In the PPO and A2C commands every transition, from Gymnasium or from a Lean environment,
goes through a `RL.Boundary.Contract` check before it becomes training data. `CartPole.contract`
asks for finite observations and rewards and allows both done flags at once. These checks do not
show that the external simulator obeys an MDP model or that a policy is optimal.

The PPO commands write their JSON artifacts under `data/rl/`. A Lean file can show the CartPole
training log in the infoview:

```lean
import TorchLean.NN.Widget.Training

#train_log_file_view "data/rl/ppo_cartpole_trainlog.json"
```

`PPOGridWorld/View.lean` shows the return curve, policies and episode paths of `ppo_gridworld`, and
`GymnasiumRollout.lean` the transitions and check results that
`scripts/rl/gymnasium_server.py --out data/rl/gym_cartpole_rollout.json` records. The views read
saved files and start no training, and a missing file shows as an error panel.

## Documentation

The module docstring of each file gives its environment, settings and references.
[`GridWorld/`](GridWorld/README.md) describes the GridWorld environment and its theorems, and
[`../README.md`](../README.md) lists the other model families.

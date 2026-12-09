/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import TorchLean.NN.Widget.RL.Boundary
public meta import TorchLeanExamples.Models.RL.CartPole

/-!
# Gymnasium Rollout Boundary Viewer

Open this view first when an external Gymnasium rollout looks wrong.

Workflow:

1. Export a rollout in Python:

```bash
python3 -m pip install --user 'gymnasium>=1.0'
python3 scripts/rl/gymnasium_server.py --env-id CartPole-v1 --steps 256 --seed 0 \
  --out data/rl/gym_cartpole_rollout.json
```

2. Open this file in an editor and put the cursor on the `#rl_boundary_rollout_file_view` command.

The widget validates every transition against `CartPole.contract`, the contract of
`ppo_cartpole`, counts the passing and failing ones, and lists up to 12 violations. The same
contract check separates untrusted Python environments from the Lean-side PPO code.
-/

open TorchLean.Tensor

namespace TorchLeanExamples.Models.RL.GymnasiumRollout
open TorchLean

/--
Path of the local CartPole rollout. Run the export command above before opening the view.
-/
def rolloutPath : System.FilePath :=
  ("data/rl/gym_cartpole_rollout.json" : System.FilePath)

#rl_boundary_rollout_file_view rolloutPath, CartPole.contract, 12

end TorchLeanExamples.Models.RL.GymnasiumRollout

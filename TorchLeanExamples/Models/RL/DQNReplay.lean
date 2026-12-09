/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.Replay
public import TorchLean.NN.RL.DQN
public import TorchLean.NN.CLI.Command
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Layers.Loss

/-!
# DQN Replay Mini-Example

The runtime pieces of an off-policy DQN-style update, run once on fixed data:

1. Construct typed transitions.
2. Insert them into a bounded replay buffer.
3. Sample a minibatch.
4. Evaluate the DQN minibatch loss, with squared and with Huber error, from caller-provided online
   and target Q-functions.
5. Apply one soft target-network update.

The Q-functions are hand-written closures, which keeps the example on replay buffers and minibatch
losses. The example is generic in the scalar: `run` prints `summary Float`.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean dqn_replay
```

References:
- Mnih et al., "Human-level control through deep reinforcement learning" (2015):
  https://doi.org/10.1038/nature14236
- Lin, "Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching"
  (1992), early experience replay.
-/

@[expose] public section

open TorchLean.RL

namespace TorchLeanExamples.Models.RL.DQNReplay
open TorchLean

/-- Subcommand name. -/
def exeName : String := "dqn_replay"

/--
Two observation features, small enough that the replay buffer's contents can be printed in full.
-/
abbrev observationShape : Shape := [2]
/-- Three discrete actions. -/
abbrev actionCount : Nat := 3

/-- What `run` prints. -/
structure Summary (α : Type) where
  /-- The number of transitions in the buffer. -/
  stored : Nat
  /-- The size of the sampled minibatch. -/
  sampled : Nat
  /-- The minibatch DQN loss with squared error. -/
  squaredLoss : α
  /-- The minibatch DQN loss with Huber error at `delta = 1`. -/
  huberLoss : α
  /-- One soft target update with `τ = 1/10` from the target `0` toward the online value `10`. -/
  softUpdate : α

variable (α : Type) [Storage α] [Context α]

/-- A compact two-feature observation. -/
def obsA : Tensor α observationShape := [0, 1]

/-- A second observation used as the next state. -/
def obsB : Tensor α observationShape := [1, 0]

/-- One typed transition inserted into the replay buffer. -/
def transitionA : RL.Transition α observationShape (Fin actionCount) :=
  { state := obsA α
    action := 1
    reward := 1
    nextState := obsB α
    terminated := false
    truncated := false }

/-- A second transition, marked terminal, so the sample contains both bootstrap modes. -/
def transitionB : RL.Transition α observationShape (Fin actionCount) :=
  { state := obsB α
    action := 0
    reward := ((1 / 2 : ℚ) : α)
    nextState := obsA α
    terminated := true
    truncated := false }

/-- Hand-written online Q-function, affine in the two observation features. -/
def onlineQ (obs : Tensor α observationShape) : Tensor α [actionCount] :=
  [obs[0] + ((1 / 5 : ℚ) : α), obs[1] + 1, ((1 / 2 : ℚ) : α)]

/-- Hand-written target Q-function, also affine in the observation. -/
def targetQ (obs : Tensor α observationShape) : Tensor α [actionCount] :=
  [((1 / 10 : ℚ) : α) + obs[1], ((7 / 5 : ℚ) : α) + obs[0], ((3 / 10 : ℚ) : α)]

/--
Fill a replay buffer of capacity 8 with the two transitions, sample a contiguous minibatch of four
(the sample wraps around), and evaluate its DQN losses for `γ = 9/10` and one soft target update
with `τ = 1/10`. Over `ℚ` the losses are `4589/5000` and `181/400` and the update is `1`.
-/
def summary : Summary α :=
  let buffer := Replay.Buffer.pushMany (Replay.Buffer.empty 8) #[transitionA α, transitionB α]
  let batch := Replay.Buffer.sampleContiguous buffer (start := 0) (batchSize := 4)
  let gamma : α := ((9 / 10 : ℚ) : α)
  { stored := Replay.Buffer.size buffer
    sampled := batch.size
    squaredLoss := DQN.loss (onlineQ α) (targetQ α) gamma batch (batch := true)
    huberLoss := DQN.loss (onlineQ α) (targetQ α) gamma batch (batch := true)
      (error := fun prediction target => Loss.Huber.term prediction target 1)
    softUpdate := DQN.updateTarget ((1 / 10 : ℚ) : α) 10 0 }

/-- Print `summary` on `Float`. -/
def run : IO Unit := do
  IO.println "dqn_replay: begin"
  let result := summary Float
  IO.println s!"stored transitions: {result.stored}"
  IO.println s!"sampled transitions: {result.sampled}"
  IO.println s!"DQN minibatch MSE loss:   {result.squaredLoss}"
  IO.println s!"DQN minibatch Huber loss: {result.huberLoss}"
  IO.println s!"soft target update example: {result.softUpdate}"
  IO.println "dqn_replay: ok"

/-- Command-line help for the replay-buffer mini-example. -/
def usage : String :=
  String.intercalate "\n"
    [ "Usage:"
    , "  scripts/lake.sh exe torchlean dqn_replay"
    , ""
    , "Stores two fixed transitions in a replay buffer, samples a minibatch, and prints the sizes,"
    , "the minibatch DQN losses and one soft target update. This command has no training flags."
    ]

/-- Runner entrypoint used by `scripts/lake.sh exe torchlean dqn_replay`. -/
def main (args : List String) : IO UInt32 := do
  if CLI.isHelpRequested args then
    IO.println usage
  else
    CLI.requireNoArgs exeName args
    run
  pure 0

end TorchLeanExamples.Models.RL.DQNReplay

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanExamples.Models.RL.TreeSearchNim

/-!
# AlphaZero learns Nim

`run` trains the agent of `alphazero_nim` with `TreeSearchNim.trainAlphaZero` on the CPU for `20`
iterations from `Random.manualSeed 0`. The mean loss of the updates must go from above `1.5` in
the first iteration to below `1` in the last, and the network's greedy move must be the winning
one at no fewer than `7` of the eight winning piles. From this seed the loss goes from about
`1.86` to about `0.688` and the network wins at all eight piles.
-/

@[expose] public section

namespace TorchLeanTest.RL.AlphaZero
open TorchLean
open TorchLeanExamples.Models.RL

/-- 20 iterations of AlphaZero on the CPU from `Random.manualSeed 0` lower the mean loss of the
updates from above `1.5` to below `1`, and the network plays the winning move at no fewer than `7`
of the eight winning piles. -/
def run : IO Unit := do
  Random.manualSeed 0
  let (agent, curve) ← TreeSearchNim.trainAlphaZero {} 20 (verbose := false)
  let losses := curve.values "loss"
  let initial := losses[0]!
  let final := losses.back!
  unless losses.size == 20 && initial > 1.5 && final < 1 do
    throw <| IO.userError s!"AlphaZero: losses {losses}, expected from above 1.5 to below 1"
  let moves := TreeSearchNim.correctMoves (TreeSearchNim.networkMove (← agent.evaluate))
  unless moves ≥ 7 do
    throw <| IO.userError s!"AlphaZero: the winning move at {moves} of the eight winning piles"
  IO.println s!"  AlphaZero: loss {initial} -> {final}, winning moves at {moves} of 8 piles"

end TorchLeanTest.RL.AlphaZero

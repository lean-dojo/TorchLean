/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.RL.CLI
public import TorchLean.NN.RL.Search.AlphaZero
public import TorchLeanExamples.Models.Training

/-!
# UCT and AlphaZero on Nim

UCT and AlphaZero, the two uses of the one tree search `RL.Search.run`, on Nim: two players take
turns removing one, two or three stones from a pile of `10`, and whoever takes the last stone wins,
a reward of `1` and the end of the game. A pile that is a multiple of `4` is lost for the player to
move, and from any other pile the winning move takes `pile % 4` stones, which leaves a multiple of
`4`. The observation is the one-hot vector of the pile, of width `11`.

- `uct_nim` runs UCT (`Search.Config` with UCB1 and `Search.rolloutEvaluator`) from every pile and
  prints the move of the most visits and whether it is the winning one.
- `alphazero_nim` trains AlphaZero (`Search.AlphaZero.train`): self-play with PUCT and Dirichlet
  root noise, policy and value `nn.mlp`s with one `tanh` hidden layer of `32`, Adam at `3e-3`.
  The forward pass is their composition, the gradients come from the autograd tape of
  `nn.ObjectiveModule`, and the steps from `optim.adam`. It prints the mean loss of every
  iteration and, at the end, the network's greedy move at every winning pile.

## CLI flags

- `--device cuda`: run the Torch backend of `alphazero_nim` on CUDA (requires building with
  `-Kcuda=true`).
- `--updates <n>`: the simulations of each UCT search (default 1000), or the AlphaZero iterations
  (default 20).
- `--log <path>`: override the training-log path of `alphazero_nim`.
- `--eval-every`, `--eval-episodes` and `--eval-max-steps`: accepted for the shared RL flags and
  unused.

Run from the repository root:

```bash
scripts/lake.sh exe torchlean uct_nim
scripts/lake.sh exe torchlean alphazero_nim
```

References:
- Kocsis and Szepesvári, "Bandit Based Monte-Carlo Planning" (2006), ECML 2006:
  https://doi.org/10.1007/11871842_29
- Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play" (2018), Science 362(6419):1140-1144: https://doi.org/10.1126/science.aar6404
- Bouton, "Nim, a game with a complete mathematical theory" (1901), Annals of Mathematics
  3(1/4):35-39: https://doi.org/10.2307/1967631
-/

@[expose] public section

namespace TorchLeanExamples.Models.RL.TreeSearchNim
open TorchLean TorchLean.RL

/-- The two searches of `RL.Search`. -/
inductive Algorithm where
  /-- UCT, Kocsis and Szepesvári. -/
  | uct
  /-- AlphaZero, Silver et al. -/
  | alphaZero
deriving Repr, DecidableEq, Inhabited

/-- The name of the command of an algorithm. -/
def Algorithm.exeName : Algorithm → String
  | .uct => "uct_nim"
  | .alphaZero => "alphazero_nim"

/-- The starting pile. -/
def startingPile : Nat := 10

/-- The width of the observation, a one-hot vector of the pile. -/
def observationWidth : Nat := startingPile + 1

/-- Nim on a pile of `startingPile`: action `a` takes `a + 1` stones, legal when that many are
left, and taking the last stone gives the reward `1` and ends the game. -/
def game : Search.Game Nat (Tensor Float [observationWidth]) 3 where
  env :=
    { initialState := startingPile
      observe pile := Tensor.ofFn fun i => if i.val = pile then 1 else 0
      step pile action :=
        let left := pile - (action.val + 1)
        { state := left, reward := if left = 0 then 1 else 0, terminated := left = 0 } }
  legal pile action := action.val + 1 ≤ pile

/-- The winning move at a pile, taking `pile % 4` stones, or `none` at a lost pile. -/
def winningMove (pile : Nat) : Option (Fin 3) :=
  if h : pile % 4 = 0 then none else some ⟨pile % 4 - 1, by omega⟩

/-- The piles from which the player to move wins. -/
def winningPiles : List Nat :=
  (List.range (startingPile + 1)).filter fun pile => (winningMove pile).isSome

/-- UCT with `simulations` simulations and seed `seed` from `pile`: the move of the most visits. -/
def uctMove (pile simulations seed : Nat) : Option (Fin 3) :=
  let result := Id.run (Search.run game { simulations } (Search.rolloutEvaluator game) pile seed)
  result.bestAction (game.legal pile)

/-- The AlphaZero settings of this example: 25 simulations, 10 games and 20 updates of 32
positions per iteration, Adam at `3e-3`. -/
def alphaZeroConfig : Search.AlphaZero.Config :=
  { search := { simulations := 25, rule := .puct 1.5, rootNoise := some (0.3, 0.25) },
    optimizer := optim.adam { lr := 3e-3 } }

/-- The greedy move of `network` at `pile`: the legal move of the largest prior. -/
def networkMove (network : Tensor Float [observationWidth] → IO (Tensor Float [3] × Float))
    (pile : Nat) : IO (Option (Fin 3)) := do
  let (prior, _) ← network (game.env.observe pile)
  pure (Search.argmaxLegal (game.legal pile) prior.getScalar)

/-- The greedy moves of `network` at every pile up to `startingPile` (`networkMove`), read once, as
a function of the pile; `none` above `startingPile`. -/
def networkMoves (network : Tensor Float [observationWidth] → IO (Tensor Float [3] × Float)) :
    IO (Nat → Option (Fin 3)) := do
  let moves ← (List.range (startingPile + 1)).toArray.mapM (networkMove network)
  pure fun pile => moves[pile]?.join

/-- The number of winning piles at which `move` is the winning move. -/
def correctMoves (move : Nat → Option (Fin 3)) : Nat :=
  (winningPiles.filter fun pile => move pile == winningMove pile).length

/-- Default UCT simulations (`--updates` of `uct_nim`). -/
def defaultSimulations : Nat := 1000

/-- Default AlphaZero iterations (`--updates` of `alphazero_nim`). -/
def defaultIterations : Nat := 20

/-- Build an AlphaZero agent from the global seed stream and train it for `iterations` iterations
on `runtime`. With `verbose` each iteration's loss is printed. -/
def trainAlphaZero (runtime : Session.Config) (iterations : Nat) (verbose : Bool := true) :
    IO (Search.AlphaZero.Agent observationWidth 3 × Trainer.MetricHistory) := do
  let agent ← Search.AlphaZero.Agent.create observationWidth 3 alphaZeroConfig runtime
  let curve ← Search.AlphaZero.train agent game alphaZeroConfig iterations
    (onIteration := fun iteration loss => do
      if verbose then IO.println s!"  iteration={iteration} loss={loss}")
  pure (agent, curve)

/-- Print the move of `move` at every winning pile and the number of winning moves. -/
def report (label : String) (move : Nat → Option (Fin 3)) : IO Unit := do
  for pile in winningPiles do
    let chosen := (move pile).map (·.val + 1)
    IO.println s!"  {label} pile={pile} takes={chosen} winning={move pile == winningMove pile}"
  IO.println s!"  {label}: {correctMoves move}/{winningPiles.length} winning moves"

/-- Entry point for `scripts/lake.sh exe torchlean uct_nim` and `alphazero_nim`. -/
def main (algorithm : Algorithm) (args : List String) : IO UInt32 := do
  let exeName := algorithm.exeName
  CLI.Command.run
    (config := {
      banner? := some <| Training.banner exeName s!"tree search on Nim (pile={startingPile})"
      usage? := some <| CLI.Options.usage exeName #[]
      printSuccess := true
      precision := .binary64 })
    exeName args
    (fun runtime rest => do
      let defaultUpdates := match algorithm with
        | .uct => defaultSimulations
        | .alphaZero => defaultIterations
      let (options, rest) ← CLI.orThrow exeName <|
        CLI.Options.parse exeName rest (Training.artifactPath exeName (dir := "rl"))
          (defaultUpdates := defaultUpdates) (defaultEvaluationEvery := 1)
          (defaultEvaluationEpisodes := 1) (defaultMaximumEvaluationSteps := 1)
      CLI.orThrow exeName <| CLI.checkNoArgs rest
      match algorithm with
      | .uct => report "UCT" fun pile => uctMove pile options.updates 0
      | .alphaZero =>
          let (agent, curve) ← trainAlphaZero runtime options.updates
          report "network" (← networkMoves agent.evaluate)
          curve.writeLog options.logDestination "AlphaZero Nim (TorchLean)"
            #[ s!"pile={startingPile}", s!"simulations={alphaZeroConfig.search.simulations}",
               s!"games={alphaZeroConfig.gamesPerIteration}",
               s!"updates={alphaZeroConfig.updatesPerIteration}",
               s!"batch={alphaZeroConfig.batchSize}", s!"iterations={options.updates}",
               Training.deviceNote runtime ]
      IO.println s!"{exeName}: done")

end TorchLeanExamples.Models.RL.TreeSearchNim

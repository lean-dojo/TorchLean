/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Random

/-!
# The global seed stream under concurrent draws

`Random.runGlobal` advances the process-wide seed stream in one atomic step, so draws from
concurrent tasks neither repeat a seed nor lose an advance. Eight dedicated tasks draw 250 seeds
each after `Random.manualSeed 5`: the stream must end at counter `2000`, and the draws, sorted, must
be the seeds `Random.nextSeed 5 c` for `c < 2000`, sorted. The check restores the stream it found.
-/

@[expose] public section

namespace TorchLeanTest.Init.Seed

open TorchLean

/-- Fail unless eight concurrent tasks of 250 global draws each take the seeds of the counters `0`
to `1999` of base seed `5`, each once, and leave the global stream at counter `2000`. -/
def checkConcurrentDraws : IO Unit := do
  let saved ← Random.globalSeedStream.get
  try
    Random.manualSeed 5
    let tasks ← (List.range 8).mapM fun _ =>
      IO.asTask (prio := .dedicated) do
        let mut draws : Array Nat := #[]
        for _ in [0:250] do
          draws := draws.push (← Random.nextSeedGlobal)
        pure draws
    let mut draws : Array Nat := #[]
    for task in tasks do
      draws := draws ++ (← IO.ofExcept (← IO.wait task))
    let stream ← Random.globalSeedStream.get
    unless stream == ({ seed := 5, counter := 2000 } : Random.SeedStream) do
      throw <| IO.userError s!"global seed stream after 2000 concurrent draws: {repr stream}"
    let expected := (Array.range 2000).map (Random.nextSeed 5)
    unless draws.qsort (· < ·) == expected.qsort (· < ·) do
      throw <| IO.userError "concurrent global draws repeat or skip a seed"
  finally
    Random.globalSeedStream.set saved

/-- Run the check of the global seed stream. -/
def run : IO Unit := do
  checkConcurrentDraws
  IO.println "  global seed stream under concurrent draws: passed"

end TorchLeanTest.Init.Seed

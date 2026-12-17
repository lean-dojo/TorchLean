/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.CLI.Training
public import TorchLean.NN.CLI.Training.Recipe
public import TorchLeanTest.Harness

/-!
# The recipe flags of `CLI.Training.RecipeOptions`

`run` checks, on the host, that `RecipeOptions.parse` reads every flag of the module docstring of
`TorchLean.NN.CLI.Training.Recipe` over the command's defaults and leaves the other arguments; that
`optimizerConfig` gives SGD's momentum and coupled decay, Adam's coupled decay and AdamW's decoupled
decay, with `--weight-decay 0` and `--momentum 0` meaning none; that `schedule` gives `warmupCosine`
with `--cosine`, `multiStep` by `0.1` at the milestones, and no schedule otherwise; that `target` is
`Loss.smoothedTarget` in either form; and that an unknown optimizer, a bad milestone, a smoothing
above `1` and the flags the recipe would not use (momentum with Adam, a cosine schedule with
milestones, warm-up or a final rate without it) are refused, and that without `smoothing` the
smoothing flags are left among the other arguments. `RunOptions.requireNoReplay` refuses the replay
flags, and `ReplayOptions.parse` leaves each flag it is told the command does not take among the
other arguments. A command's defaults that the chosen recipe does not use are dropped, and
`--steps 0` and `--accumulate` above 1 where a loop takes one minibatch per update are refused.
-/

@[expose] public section

namespace TorchLeanTest.CLI.Recipe
open TorchLean
open TorchLean.CLI.Training

/-- The parse of `args` over `{ lr := 0.1 }`, or a test failure. -/
def parsed (args : List String) : IO (RecipeOptions × List String) :=
  Harness.expectOk s!"RecipeOptions.parse {args}" (RecipeOptions.parse "test" { lr := 0.1 } args)

/-- The rates of `schedule?` at the updates below `count`, the empty list without a schedule. -/
def rates (schedule? : Option Trainer.Schedule) (count : Nat) : Array Float :=
  match schedule? with
  | some schedule => (Array.range count).map schedule.rate
  | none => #[]

/-- Run the checks of the module docstring. -/
def run : IO Unit := do
  let (sgd, rest) ← parsed
    ["--momentum", "0.9", "--weight-decay", "5e-4", "--milestones", "3, 7", "--other", "x"]
  Harness.expect s!"sgd: rest {rest}" (rest == ["--other", "x"])
  Harness.expect s!"sgd: {optim.Config.describe sgd.optimizerConfig}"
    (optim.Config.describe sgd.optimizerConfig == optim.Config.describe
      (optim.sgd { lr := 0.1, momentum := some 0.9, weightDecay := some 5e-4 }))
  Harness.expect "sgd: milestones" (sgd.milestones == [3, 7])
  Harness.expect "sgd: multiStep rates"
    (rates (sgd.schedule 100) 9 == rates (some (.multiStep 0.1 [3, 7] 0.1)) 9 &&
      (rates (sgd.schedule 100) 9).size == 9)
  let (plain, _) ← parsed ["--momentum", "0", "--weight-decay", "0"]
  Harness.expect "plain sgd: no momentum, no decay, no schedule"
    (optim.Config.describe plain.optimizerConfig == optim.Config.describe (optim.sgd { lr := 0.1 })
      && (plain.schedule 100).isNone)
  let (adam, _) ← parsed ["--optimizer", "adam", "--lr", "0.005", "--weight-decay", "5e-4"]
  Harness.expect "adam: coupled decay"
    (optim.Config.describe adam.optimizerConfig == optim.Config.describe
      (optim.adam { lr := 0.005, coupledWeightDecay := some 5e-4 }))
  let (adamW, _) ← parsed ["--optimizer", "adamw", "--weight-decay", "0.05", "--cosine",
    "--warmup-steps", "10", "--min-lr", "1e-5", "--label-smoothing", "0.1", "--smooth-others"]
  Harness.expect "adamw: decoupled decay"
    (optim.Config.describe adamW.optimizerConfig == optim.Config.describe
      (optim.adamW { lr := 0.1, weightDecay := 0.05 }))
  Harness.expect "adamw: warmupCosine"
    (rates (adamW.schedule 100) 101 == rates (some (.warmupCosine 0.1 1e-5 10 100)) 101 &&
      (rates (adamW.schedule 100) 101).size == 101)
  Harness.expect "adamw: smoothed targets"
    ((List.range 10).map (adamW.target 10 3) ==
      (List.range 10).map (Loss.smoothedTarget 10 0.1 3 · (spreadOverOthers := true)))
  Harness.expect "default: the one-hot target"
    ((List.range 4).map (plain.target 4 1) == [0, 1, 0, 0])
  for bad in [["--optimizer", "lion"], ["--milestones", "3,x"], ["--label-smoothing", "1.5"],
      ["--optimizer", "adam", "--momentum", "0.9"], ["--cosine", "--milestones", "3"],
      ["--warmup-steps", "10"], ["--min-lr", "1e-5"], ["--optimizer", "adamw", "--momentum", "0"],
      ["--warmup-steps", "0"]] do
    Harness.expect s!"RecipeOptions.parse refuses {bad}"
      (Harness.errorOf (RecipeOptions.parse "test" { lr := 0.1 } bad)).isSome
  -- A command's defaults that the chosen recipe does not use are dropped, not refused.
  let (dropped, _) ← Harness.expectOk "RecipeOptions.parse over SGD defaults"
    (RecipeOptions.parse "test" { lr := 0.1, momentum := some 0.9, milestones := [3] }
      ["--optimizer", "adam", "--cosine"])
  Harness.expect "adam with --cosine over SGD defaults: no momentum, no milestones"
    (dropped.momentum.isNone && dropped.milestones.isEmpty && dropped.cosine)
  -- `--steps 0` is refused.
  Harness.expect "ReplayOptions.parse refuses --steps 0"
    (Harness.errorOf (ReplayOptions.parse ["--steps", "0"])).isSome
  -- Without class targets the smoothing flags are left for the command to refuse.
  let (_, rest) ← IO.ofExcept <| RecipeOptions.parse "test" { lr := 0.1 }
    ["--label-smoothing", "0.1", "--smooth-others"] (smoothing := false)
  Harness.expect s!"RecipeOptions.parse without smoothing: rest {rest}"
    (rest == ["--label-smoothing", "0.1", "--smooth-others"])
  -- A command whose own loop takes no replay flags refuses them instead of ignoring them.
  let (withReplay, _) ← IO.ofExcept <|
    RunOptions.parse "test" ["--save-init", "init.state"] "unused.json"
  let (plainRun, _) ← IO.ofExcept <| RunOptions.parse "test" [] "unused.json"
  Harness.refuses "requireNoReplay with --save-init" "not supported"
    (RunOptions.requireNoReplay "test" withReplay)
  RunOptions.requireNoReplay "test" plainRun
  -- `--accumulate` above 1 is refused where a loop takes one minibatch per update.
  let (accumulating, _) ← IO.ofExcept <|
    RunOptions.parse "test" ["--accumulate", "2"] "unused.json"
  Harness.refuses "requireNoAccumulation with --accumulate 2" "not supported"
    (RunOptions.requireNoAccumulation "test" accumulating)
  RunOptions.requireNoAccumulation "test" plainRun
  -- `ReplayOptions.parse` leaves the flags a command does not take for its unknown-argument check.
  let given := ["--save-init", "a", "--batch-order", "b", "--metrics-out", "c", "--steps", "3"]
  let (all, rest) ← IO.ofExcept <| ReplayOptions.parse given
  Harness.expect s!"ReplayOptions.parse takes all four: {rest}"
    (rest.isEmpty && all.saveInit?.isSome && all.batchOrder?.isSome &&
      all.metricsOut?.isSome && all.steps? == some 3)
  let (fewer, rest) ← IO.ofExcept <|
    ReplayOptions.parse given (saveInit := false) (batchOrder := false) (steps := false)
  Harness.expect s!"ReplayOptions.parse leaves the flags it does not take: {rest}"
    (rest == ["--save-init", "a", "--batch-order", "b", "--steps", "3"] &&
      fewer.metricsOut?.isSome && fewer.saveInit?.isNone && fewer.batchOrder?.isNone)
  IO.println "CLI.Recipe.run: the recipe flags parse into their optimizer, schedule and targets"

end TorchLeanTest.CLI.Recipe

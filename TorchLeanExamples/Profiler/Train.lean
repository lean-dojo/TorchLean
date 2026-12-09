/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Run
public import TorchLeanExamples.Quickstart.MLP

/-!
# Profiling a Training Loop

Trains the quickstart MLP in a loop of our own and profiles it with `Profiler.run` under a
schedule: one step skipped, one warmup step and three recorded steps per cycle, as
`torch.profiler.schedule(wait=1, warmup=1, active=3)`. Each iteration runs inside a user span
named `iteration`, and `Profiler.step` ends it, as `prof.step()` does. Inside it the trainer
records its own spans: the step, its phases (`forward`, `backward`, `update`, and on CUDA
`upload`, `gradient` and `readLoss`) and one span per operator. On CUDA the step and phase spans
also measure device time, from timed marks on torch's stream (`Profiler.DeviceTiming.events`),
and carry the counts of native work; the table shows them in its device columns and the trace on a
track per device. Every saved capture prints its table; with `--out DIR` its trace and summary go
into `DIR`.

Run:

- `scripts/lake.sh exe torchlean profile_train`
- `scripts/lake.sh exe torchlean profile_train --steps 20 --out profile/mlp --device cuda`

Then open `profile/mlp/trace-0.json` in Perfetto, or compare two runs with
`scripts/lake.sh exe torchlean profile compare base/summary-0.json profile/mlp/summary-0.json`.
-/

@[expose] public section

namespace TorchLeanExamples.Profiler.Train
open TorchLean

/-- Command name used in diagnostics and by the top-level example runner. -/
def exeName : String := "profile_train"

/-- The 25 grid points of the quickstart's dataset, as one batch of samples. -/
def samples : Array (Sample.Supervised Float [2] [1]) :=
  (List.range 25).toArray.map fun i =>
    let x : Tensor Float [2] := [(i / 5).toFloat / 2 - 1, (i % 5).toFloat / 2 - 1]
    { input := x, target := Quickstart.MLP.target x }

/-- Command-line help. -/
def usage : String :=
  String.intercalate "\n"
    [ "Profile a training loop of the quickstart MLP"
    , ""
    , "Usage:"
    , "  scripts/lake.sh exe torchlean profile_train [--steps N] [--out DIR]"
    , "    [--arithmetic native|ieee] [--device cpu|cuda] [--show-backend]"
    ]

/-- Entry point: parse `--steps` (default 10), `--out` and the runtime flags, train for that many
batch steps under the profiler and print the table of every saved capture. -/
def main (args : List String) : IO Unit := do
  let args := CLI.dropDashDash args
  if CLI.isHelpRequested args then
    IO.println usage
    return
  let (steps, args) ← CLI.orThrow exeName <| CLI.takePositiveNatFlag args exeName "steps" 10
  let (out, args) ← CLI.orThrow exeName <| CLI.takeFlagValue? args "out"
  let runtime ← Trainer.RunConfig.parseCommandLine exeName args
  let trainer := Trainer.create Quickstart.MLP.model
    { runtime with objective := .mse, optimizer := optim.adam { lr := 0.03 } }
  let session ← trainer.open
  let config : Profiler.Config :=
    { schedule := some { wait := 1, warmup := 1, active := 3 }
      output? := out.map System.FilePath.mk }
  let ((), reports) ← Profiler.run config do
    for _ in [0:steps] do
      Profiler.scope { kind := .user, name := "iteration" } (session.step samples (batch := true))
      Profiler.step
  for report in reports do
    IO.println (report.table (limit := 12))
  let heldout : Tensor Float [2] := [0.25, -0.75]
  let loss ← session.loss { input := heldout, target := Quickstart.MLP.target heldout }
  IO.println s!"held-out loss after {steps} steps: {loss}"
  if let some dir := out then
    IO.println s!"{reports.size} captures written to {dir}"

end TorchLeanExamples.Profiler.Train

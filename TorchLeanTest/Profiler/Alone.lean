/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Run

/-!
# The profiler in a program of its own

The root of the executable `profiler_alone`. It imports only the profiler's modules of
`TorchLean.NN` (`TorchLean.NN.Profiler.Run` and what it imports, which is Lean's `Std`), so its link
holds Lean's runtime and the profiler's thread state (`csrc/cpu/profiler_thread.c`) and none of
TorchLean's other native code. It runs one `Profiler.run` with scopes on the main thread and on a
task attached to one of them, checks the report, and prints one line, which
`TorchLeanTest.Profiler.runAlone` reads.
-/

@[expose] public section

namespace TorchLeanTest.Profiler.Alone

open TorchLean.Profiler

/-- A user key named `name`. -/
def key (name : String) : Key := { kind := .user, name }

/-- Run the capture and print `profiler alone: 2 threads, N spans, R rows`, or exit with status 1
and the reason. -/
def check : IO UInt32 := do
  let ((), reports) ← run {} do
    scope (key "outer") do
      scope (key "inner") (pure ())
      let some parent ← current | throw (IO.userError "no current span")
      let task ← IO.asTask (prio := .dedicated) <| attach parent do
        scope (key "task") (pure ())
      discard <| IO.ofExcept (← IO.wait task)
  let [r] := reports.toList | do
    IO.eprintln s!"profiler alone: {reports.size} reports"
    return 1
  let names := r.events.toList.map (·.key.name)
  unless r.issues.isEmpty && r.threads.size == 2 && names.length == 3 &&
      ["outer", "inner", "task"].all names.contains do
    IO.eprintln s!"profiler alone: issues {r.issues.map (·.message)}, threads {r.threads}, \
      spans {names}"
    return 1
  IO.println s!"profiler alone: {r.threads.size} threads, {names.length} spans, \
    {r.summary.rows.length} rows"
  return 0

end TorchLeanTest.Profiler.Alone

end

/-- The entry point of `profiler_alone` (`TorchLeanTest.Profiler.Alone.check`). -/
public def main : IO UInt32 := TorchLeanTest.Profiler.Alone.check

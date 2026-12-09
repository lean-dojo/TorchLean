/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Std

/-!
# Built executables as subprocesses

The suite runs some checks through the executables the lakefile builds before it (`needs` of
`nn_tests_suite`): `verify` for the bundled certificate checks and `torchlean` for the example
commands. A check runs one in a fresh process, as a user would, so it sees the command-line
parsing, the exit code and the printed output, and a failure prints both output streams.
-/

@[expose] public section

namespace TorchLeanTest.Harness.Process

/-- The path of the built executable `name`: the value of the environment variable `override` when
it is set, as the Python checks do with `TORCHLEAN_VERIFY`, and otherwise `.lake/build/bin/<name>`
under the repository root the suite runs in. Throws when no file is there. -/
def executable (name override : String) : IO System.FilePath := do
  let path : System.FilePath :=
    (← IO.getEnv override).getD (System.FilePath.mk ".lake" / "build" / "bin" / name).toString
  unless ← path.pathExists do
    throw <| IO.userError
      s!"{name}: no executable at {path}; build it first, or set {override} to its path"
  pure path

/-- Run `path` with `args` in the current directory and return its output. Throws, with both
output streams, unless it exits with status 0. -/
def runChecked (label : String) (path : System.FilePath) (args : Array String)
    (env : Array (String × Option String) := #[]) : IO IO.Process.Output := do
  let output ← IO.Process.output { cmd := path.toString, args, env, cwd := some "." }
  unless output.exitCode == 0 do
    throw <| IO.userError s!"{label}: exit {output.exitCode}\n--- stdout\n{output.stdout}\n\
      --- stderr\n{output.stderr}"
  pure output

/-- Fail unless each call `(name, message)` of `probes` ends its process with `message`: this
executable, run again with the environment variable `key` set to `name` and with `env`, exits
with a nonzero status and prints `message` on standard error. For rejections that end the process,
which `Harness.refuses` cannot catch. Skipped, saying so, without Linux `/proc/self/exe`. -/
def checkRefusals (label key : String) (probes : List (String × String))
    (env : Array (String × Option String) := #[]) : IO Unit := do
  let self : System.FilePath := "/proc/self/exe"
  unless ← self.pathExists do
    IO.println s!"  {label} refusals skipped: they need Linux /proc/self/exe"
    return
  for (name, message) in probes do
    let result ← IO.Process.output
      { cmd := self.toString, env := env.push (key, some name) }
    unless result.exitCode != 0 && (result.stderr.splitOn message).length > 1 do
      throw <| IO.userError s!"{label} refusal {name} (exit {result.exitCode}):\n\
        {result.stdout}\n{result.stderr}"

end TorchLeanTest.Harness.Process

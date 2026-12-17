/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Std

/-!
# Shared test support

The interop dependency policy, the labeled assertions of a condition (`expect`) and of a successful
result (`expectOk`, with `errorOf` for a failed one), the comparison of a value with a reference
within a tolerance and its assertion, on one value and entry by entry on two `FloatArray`s
(`assertFloatArrayApprox`, and `assertFloatArrayEq` for equal numbers), the assertion of every
training run, the timer that prints how long each check of the suite takes, and the runner of the
suite's checks on several threads at once (`runChecks`).
This module depends only on `Std` so each suite can import it independently.
-/

@[expose] public section

namespace TorchLeanTest
namespace Harness

/-- Return `available`, so a test can skip itself when its Python dependency `name` is missing.
With `TORCHLEAN_REQUIRE_INTEROP=1`, a missing dependency throws instead. -/
def checkInteropDependency (name : String) (available : Bool) : IO Bool := do
  if !available && (← IO.getEnv "TORCHLEAN_REQUIRE_INTEROP") == some "1" then
    throw <| IO.userError <|
      s!"required interop dependency {name} is unavailable in python3; " ++
      s!"install {name} in the active Python environment " ++
      "(scripts/checks/requirements-interop.txt pins numpy, onnx and safetensors)"
  pure available

/-- Whether `python3` has PyTorch at the release `scripts/checks/frontends.py` names or a later one
(the script prints that requirement and exits with status 0 exactly when it is met). A missing one
prints that the check `label` is skipped, and throws under `TORCHLEAN_REQUIRE_INTEROP=1`
(`checkInteropDependency`). -/
def torchAvailable (label : String) : IO Bool := do
  let probe ← try
      some <$> IO.Process.output
        { cmd := "python3", args := #["-B", "scripts/checks/frontends.py", "torch"] }
    catch _ => pure none
  let printed := (probe.map (·.stdout.trimAscii.toString)).getD ""
  let requirement := if printed.isEmpty then "PyTorch" else printed
  let available ← checkInteropDependency requirement (probe.any (·.exitCode == 0))
  unless available do
    IO.println s!"{label}: skipped ({requirement} not installed)"
  pure available

/-- Throw `label` unless `ok`. -/
def expect (label : String) (ok : Bool) : IO Unit := do
  unless ok do
    throw <| IO.userError label

/-- The error of a failed `result`, `none` for a success. -/
def errorOf {ε β : Type} : Except ε β → Option ε
  | .error e => some e
  | .ok _ => none

/-- The value of a successful `result`; for a failed one, throw `label` and the error. -/
def expectOk {ε β : Type} [Repr ε] (label : String) (result : Except ε β) : IO β :=
  match result with
  | .ok value => pure value
  | .error e => throw <| IO.userError s!"{label} failed with {repr e}"

/-- The message of the error `action` throws, `none` when it succeeds. -/
def failure {β : Type} (action : IO β) : IO (Option String) := do
  try
    discard action
    pure none
  catch e =>
    pure (some e.toString)

/-- Fail unless `action` throws an error that mentions `text`. A rejection that ends the process is
checked in a child process, by `Harness.Process.checkRefusals`. -/
def refuses {β : Type} (label text : String) (action : IO β) : IO Unit := do
  match ← failure action with
  | none => throw <| IO.userError s!"{label}: accepted"
  | some message =>
    unless message.contains text do
      throw <| IO.userError s!"{label}: refused with \"{message}\", expected \"{text}\""

/-- Whether `x` is within `absolute` of the reference `y`, or within `relative · |y|` when that is
larger, both finite. The difference and the relative tolerance are rounded to binary64 before they
are compared, so within a rounding of the boundary the decision is that of the rounded values.
False unless both tolerances are finite and nonnegative: with an infinite reference the relative
tolerance is infinite too, and would accept any finite `x`. Where `x - y` overflows, `x` and `y`
are at least `2^970` in magnitude and the comparison is of the halves, `|x / 2 - y / 2|` against
`absolute / 2` and `relative · (|y| / 2)`. Halving `x` and `y` is exact there, and the subtraction
and the product round as in the other case, so an overflowing relative tolerance does not accept
an overflowing difference. -/
def isClose (x y : Float) (absolute : Float := 1e-5) (relative : Float := 0) : Bool :=
  [absolute, relative].all (fun t => t.isFinite && 0 ≤ t) && x.isFinite && y.isFinite &&
    if (x - y).isFinite then Float.abs (x - y) ≤ max absolute (relative * Float.abs y)
    else Float.abs (x / 2 - y / 2) ≤ max (absolute / 2) (relative * (Float.abs y / 2))

/-- Throw unless `isClose x y tol relative`. -/
def assertApprox (msg : String) (x y : Float) (tol : Float := 1e-5) (relative : Float := 0) :
    IO Unit := do
  unless isClose x y tol relative do
    let within :=
      if relative == 0 then s!"{tol}" else s!"the larger of {tol} and {relative} · |{y}|"
    throw <| IO.userError s!"{msg}: got {x}, expected {y} within {within}, the values and the \
      tolerances finite"

/-- Throw unless `a` and `b` have the same size and equal entries as numbers (`-0` equal to `+0`, a
NaN equal to nothing), naming the first index that differs and its bits. -/
def assertFloatArrayEq (msg : String) (a b : FloatArray) : IO Unit := do
  if a.size != b.size then
    throw <| IO.userError s!"{msg}: size mismatch ({a.size} vs {b.size})"
  for i in [:a.size] do
    let x := a.get! i
    let y := b.get! i
    if x != y then
      throw <| IO.userError s!"{msg}[{i}]: got {x} (0x{x.toBits.toBitVec.toHex}), expected {y} \
        (0x{y.toBits.toBitVec.toHex})"

/-- Whether `x` and `y` have the same size and, entry by entry, the same binary64 encoding, or,
with `anyNaN`, are both NaNs, whatever their signs and payloads. `==` on `Float` identifies `0.0`
with `-0.0` and makes every NaN unequal to itself. -/
def isBitwiseEqual (x y : Array Float) (anyNaN : Bool := false) : Bool :=
  x.size == y.size && (x.zip y).all fun (a, b) =>
    a.toBits == b.toBits || anyNaN && a.isNaN && b.isNaN

/-- Throw unless `a` and `b` have the same size and their entries at each index pass
`assertApprox` at the absolute tolerance `tol`. -/
def assertFloatArrayApprox (msg : String) (a b : FloatArray) (tol : Float) : IO Unit := do
  if a.size != b.size then
    throw <| IO.userError s!"{msg}: size mismatch ({a.size} vs {b.size})"
  for i in [:a.size] do
    assertApprox s!"{msg}[{i}]" (a.get! i) (b.get! i) tol

/-- Throw unless a training took the loss from a finite `initial` to a finite `final` below half of
it and below `threshold`. -/
def checkTrained (label : String) (initial final threshold : Float) : IO Unit := do
  unless initial.isFinite && final.isFinite && final < initial / 2 && final < threshold do
    throw <| IO.userError <|
      s!"{label}: the loss went from {initial} to {final}, expected both finite and the last " ++
        s!"below half of the first and below {threshold}"

/-- Run `check` and print how long it took, in milliseconds, under `name`. -/
def timed {α : Type} (name : String) (check : IO α) : IO α := do
  let start ← IO.monoMsNow
  let result ← check
  IO.println s!"  [time] {name}: {(← IO.monoMsNow) - start} ms"
  pure result

/-- The number of threads `runChecks` runs checks on: `TORCHLEAN_TEST_JOBS` when set, else the
host's hardware threads, at most 8. -/
def testJobs : IO Nat := do
  match ← IO.getEnv "TORCHLEAN_TEST_JOBS" with
  | some text =>
      match text.toNat? with
      | some jobs => if 0 < jobs then pure jobs else
          throw <| IO.userError "TORCHLEAN_TEST_JOBS=0: no check would run"
      | none => throw <| IO.userError s!"TORCHLEAN_TEST_JOBS={text}: not a number"
  | none => pure (max 1 (min 8 (System.Platform.Internal.getHardwareConcurrency ()).toNat))

/-- A check of the suite under its name. It gives the CUDA checks that compare CUDA runs with the
runs it made, and runs on CUDA itself when `cuda`. -/
structure Check where
  /-- The name its time is printed under. -/
  name : String
  /-- The check, which gives its CUDA checks. -/
  run : IO (List (IO Unit))
  /-- Whether the check runs on CUDA, so that `runChecks` runs it with the CUDA checks. -/
  cuda : Bool := false

/-- The host check `run` under `name`, which gives no CUDA checks. -/
def Check.host (name : String) (run : IO Unit) : Check :=
  { name, run := do run; pure [] }

/-- The CUDA check `run` under `name`. -/
def Check.onCUDA (name : String) (run : IO Unit) : Check :=
  { name, run := do run; pure [], cuda := true }

/-- Run `check` with its output held back (`IO.FS.withIsolatedStreams`), then print the output
whole, so that the outputs of checks that run at the same time do not interleave. -/
def isolated {α : Type} (check : IO α) : IO (Except IO.Error α) := do
  let (output, result) ← IO.FS.withIsolatedStreams (m := BaseIO) check.toBaseIO
  IO.print output
  (← IO.getStdout).flush
  pure result

/--
Run `checks`: the host checks on `testJobs` threads, taken in order, and, when `cuda`, the CUDA
checks on the calling thread while the host checks run on one thread fewer (at least one), so that
the CUDA checks, the longest chain, keep a thread to themselves. That thread runs the CUDA checks a
host check gave as soon as it ends, the host checks that end first first, and runs a CUDA check
(`Check.cuda`) once every host check before it in `checks` has ended and the CUDA checks those gave
have run. So no two CUDA checks run at once, as they share the device and the process-wide LibTorch
settings, and a CUDA check that changes those settings comes after every host check before it. Each
check is timed under its name, and its output is held back and printed whole when it ends
(`isolated`). Every check runs except the CUDA checks of a host check that failed. The CUDA checks
a check gave run one by one, each timed apart and numbered when there are several, so that a
failure of one does not stop the next. The error at the end names each failure, in the order of
`checks`. Without `cuda` only the host checks run.
-/
def runChecks (cuda : Bool) (checks : List Check) : IO Unit := do
  let checks := checks.toArray
  let entries := checks.zipIdx.zip (← checks.mapM fun _ => IO.Promise.new (α := List (IO Unit)))
  let failures ← IO.mkRef (Array.replicate entries.size (#[] : Array String))
  let attempt {α : Type} (index : Nat) (name : String) (check : IO α) : IO (Option α) := do
    match ← isolated (timed name check) with
    | .ok value => pure (some value)
    | .error e =>
        failures.modify (·.modify index (·.push s!"{name}: {e}"))
        pure none
  let onCUDA (index : Nat) (name : String) (comparisons : List (IO Unit)) : IO Unit := do
    for (comparison, k) in comparisons.zipIdx do
      let number := if comparisons.length == 1 then "" else s!" {k + 1} of {comparisons.length}"
      discard <| attempt index s!"{name} on CUDA{number}" comparison
  -- Run the CUDA comparisons of each host check in `pending` as soon as its task finishes.
  let drain (pending : Array (Nat × String × Task (List (IO Unit)))) : IO Unit := do
    let mut pending := pending
    while !pending.isEmpty do
      let ended ← pending.filterM fun (_, _, task) => IO.hasFinished task
      if ended.isEmpty then IO.sleep 20
      for (index, name, task) in ended do
        onCUDA index name (← IO.wait task)
      pending := pending.filter fun (index, _, _) => !ended.any (·.1 == index)
  let next ← IO.mkRef 0
  let host : IO Unit := do
    repeat
      let index ← next.modifyGet fun index => (index, index + 1)
      let some ((check, _), ended) := entries[index]? | break
      unless check.cuda do
        ended.resolve ((← attempt index check.name check.run).getD [])
  let jobs ← testJobs
  let workers ← (List.range (if cuda then max 1 (jobs - 1) else jobs)).mapM fun _ =>
    IO.asTask host .dedicated
  if cuda then
    let mut pending := #[]
    for ((check, index), ended) in entries do
      if check.cuda then
        drain pending
        pending := #[]
        if let some comparisons ← attempt index check.name check.run then
          onCUDA index check.name comparisons
      else
        pending := pending.push (index, check.name, ended.result!)
    drain pending
  for worker in workers do IO.ofExcept (← IO.wait worker)
  let failures := (← failures.get).flatten
  unless failures.isEmpty do
    throw <| IO.userError <|
      s!"failures ({failures.size}):\n" ++ "\n".intercalate failures.toList

end Harness
end TorchLeanTest

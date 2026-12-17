/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Text.Formatting
public import Lean.Data.Json.Printer

/-!
# Per-update training logs

A `Trainer.StepLog` writes the record of a training run that another framework can be compared
against update by update. `StepLog.open dir` creates `dir` and its `log.jsonl`; every update run
through `StepLog.update` appends one JSON object with the update count, its loss and the bits of
the loss's binary64 value, and its time from a clock reading before it to the loss it reads back
joins the median; `StepLog.eval` appends a line of held-out metrics; `StepLog.finish` writes
`dir/result.json` with the final metrics and the median update time after the warm-up updates.

`Trainer.train` and `Trainer.trainStream` write one when `TrainOptions.stepLog?` names a directory,
and a hand-written training loop opens one itself.
-/

@[expose] public section

namespace TorchLean.Trainer

/-- The median of `xs`: the middle value of the sorted array, the mean of the two middle values for
an even size, and `0` for an empty array. -/
def median (xs : Array Float) : Float :=
  let s := xs.qsort (· < ·)
  if s.isEmpty then 0 else if s.size % 2 == 1 then s.getD (s.size / 2) 0 else
    (s.getD (s.size / 2 - 1) 0 + s.getD (s.size / 2) 0) / 2

/-- `text` as a JSON string, quoted and escaped. -/
def jsonString (text : String) : String := (Lean.Json.str text).compress

/-- `x` as a JSON value: a finite `x` as FloatLib's display of its binary64 value (`Model.format`),
a decimal that reads back as the same bits, so the log keeps every digit (Lean's `toString` keeps
six after the point); a display without a point or an exponent gets `.0`, so that readers that
parse integers apart from floats read a float, and `-0` keeps its sign. JSON has no non-finite
numbers, so a NaN or an infinity is written as the string Lean prints for it (`"NaN"`, `"inf"`,
`"-inf"`). -/
def jsonFloat (x : Float) : String :=
  if x.isFinite then
    let text :=
      (FloatLib.Floats.Formats.BinaryInterchange.Model.ofNatBits (fmt := .binary64)
        x.toBits.toNat).format
    if text.any (fun c => c == '.' || c == 'e') then text else text ++ ".0"
  else jsonString (toString x)

/-- The JSON member `"key": x`, the key escaped (`jsonString`) and `x` as `jsonFloat` writes it. -/
def jsonNumber (key : String) (x : Float) : String :=
  s!"{jsonString key}: {jsonFloat x}"

/-- An open per-update log: the directory, the handle of its `log.jsonl` and the update times
recorded so far. -/
structure StepLog where
  /-- The directory of `log.jsonl` and `result.json`. -/
  dir : System.FilePath
  /-- The open `log.jsonl`. -/
  log : IO.FS.Handle
  /-- Update times in milliseconds, of the updates after the warm-up. -/
  times : IO.Ref (Array Float)
  /-- The number of leading updates whose times the median leaves out. -/
  warmup : Nat := 20

namespace StepLog

/-- Create `dir` and open a new `dir/log.jsonl`, replacing an existing one. -/
def «open» (dir : System.FilePath) (warmup : Nat := 20) : IO StepLog := do
  IO.FS.createDirAll dir
  let log ← IO.FS.Handle.mk (dir / "log.jsonl") .write
  pure { dir, log, times := ← IO.mkRef #[], warmup }

/-- Run `body`, update `step` counting from zero, and return its loss. The time from a clock
reading before `body` to its return joins the median unless `step` is a warm-up update, and the
line `{"step": step + 1, "loss": loss, "loss_bits": bits}` is appended, `bits` being the binary64
bits of the loss as a natural number. -/
def update (log : StepLog) (step : Nat) (body : IO Float) : IO Float := do
  let t0 ← IO.monoNanosNow
  let loss ← body
  let t1 ← IO.monoNanosNow
  if step ≥ log.warmup then log.times.modify (·.push ((t1 - t0).toFloat / 1e6))
  log.log.putStrLn
    s!"\{\"step\": {step + 1}, {jsonNumber "loss" loss}, \"loss_bits\": {loss.toBits.toNat}}"
  pure loss

/-- Record `ms` milliseconds as the time of update `step`, counting from zero, for an update that
returns no loss and that the caller timed itself (one that spans several calls, say): the time
joins the median unless the update is a warm-up one (by default, `step < warmup`; a caller whose
steps count something else than updates says so with `warm`), and the line
`{"step": step + 1, "update_ms": ms}` is appended. -/
def record (log : StepLog) (step : Nat) (ms : Float) (warm : Bool := step < log.warmup) :
    IO Unit := do
  unless warm do log.times.modify (·.push ms)
  log.log.putStrLn s!"\{\"step\": {step + 1}, {jsonNumber "update_ms" ms}}"

/-- Run `body`, update `step` counting from zero, for an update that returns no loss, and
`record` the time from a clock reading before `body` to its return. -/
def timed (log : StepLog) (step : Nat) (body : IO Unit) : IO Unit := do
  let t0 ← IO.monoNanosNow
  body
  let t1 ← IO.monoNanosNow
  log.record step ((t1 - t0).toFloat / 1e6)

/-- Append the line `{"step": step, k₁: x₁, ...}` of `fields` (an evaluation after `step` updates)
and flush the log. With `withBits` every field `k` is followed by `k_bits`, the binary64 bits of
its value as a natural number, as `update` logs a loss. -/
def eval (log : StepLog) (step : Nat) (fields : List (String × Float)) (withBits : Bool := false) :
    IO Unit := do
  let member (k : String) (x : Float) : String :=
    if withBits then s!"{jsonNumber k x}, {jsonString (k ++ "_bits")}: {x.toBits.toNat}"
    else jsonNumber k x
  let body := String.intercalate ", " (s!"\"step\": {step}" :: fields.map fun (k, x) => member k x)
  log.log.putStrLn s!"\{{body}}"
  log.log.flush

/-- The median of the recorded update times in milliseconds. -/
def medianMs (log : StepLog) : IO Float := do
  pure (median (← log.times.get))

/-- Flush the log and write `result.json`: `"framework": "torchlean"`, `"command": command`,
`"steps": steps`, the numbers `fields`, the members `extra` (escaped keys and the JSON values as
given), `timed_updates`, the number of updates past the warm-up whose times were recorded, and
`step_ms_median`, their median time, or `null` when there is none (a run within its warm-up). -/
def finish (log : StepLog) (command : String) (steps : Nat)
    (fields : List (String × Float)) (extra : List (String × String) := []) : IO Unit := do
  log.log.flush
  let times ← log.times.get
  let median := if times.isEmpty then "\"step_ms_median\": null"
    else jsonNumber "step_ms_median" (Trainer.median times)
  let body := String.intercalate ", " <|
    [s!"\"framework\": \"torchlean\"", s!"\"command\": {jsonString command}",
      s!"\"steps\": {steps}"] ++
    fields.map (fun (k, x) => jsonNumber k x) ++
    extra.map (fun (k, v) => s!"{jsonString k}: {v}") ++
    [s!"\"timed_updates\": {times.size}", median]
  IO.FS.writeFile (log.dir / "result.json") ("{" ++ body ++ "}\n")

end StepLog

end TorchLean.Trainer

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Arithmetic
public import TorchLean.NN.Training.Reporting

/-!
# Training Reports

`Trainer.Report` records the step count, the loss before and after training and the runtime scalar
of a finished run. `Report.summary` formats it as one line, which `Report.printSummary` prints.
-/

@[expose] public section

namespace TorchLean

namespace Trainer

/--
Backend-independent training report.

The default trainer API reads the run's losses back to `Float` exactly, while typed sessions keep
their own scalar in the loss values.
-/
structure Report (α : Type := Float) where
  /-- Number of optimizer updates applied by the session. -/
  steps : Nat
  /-- Scalar-valued loss measured before and after training. -/
  loss : Trainer.LossProgress α
  /-- Runtime selector used by `open`. For a `.cpu α` session, `scalarFormat?` names the scalar
  and takes precedence. -/
  arithmetic : Arithmetic
  /-- Floating-point format used by `open` with `arithmetic`. -/
  precision : Precision := .binary32
  /-- Encoding descriptor of a typed session's scalar, `none` for a session from `open`. -/
  scalarFormat? : Option String := none
deriving Repr

namespace Report

/-- Name of the runtime scalar type that produced this report. -/
def scalarName {α : Type} (report : Report α) : String :=
  match report.scalarFormat? with
  | some format => format
  | none =>
      match report.arithmetic, report.precision with
      | .native, .binary32 => "Float32"
      | .native, .binary64 => "Float"
      | .ieee, .binary32 => "ExecFloat.Binary 8 23"
      | .ieee, .binary64 => "ExecFloat.Binary 11 52"
      | .native, .binary16 => "Half"
      | .native, .bfloat16 => "BFloat16"
      | .ieee, .binary16 => "ExecFloat.Binary 5 10"
      | .ieee, .bfloat16 => "ExecFloat.Binary 8 7"
      | .complex, _ => "ComplexScalar (ExecFloat.Binary 8 23)"

/-- One-line summary `steps=... arithmetic=... scalar=... loss=before -> after`, which leaves out
the arithmetic field for a typed session. -/
def summary {α : Type} [ToString α] (report : Report α) : String :=
  let arithmetic :=
    if report.scalarFormat?.isSome then "" else s!"arithmetic={report.arithmetic} "
  s!"steps={report.steps} {arithmetic}scalar={report.scalarName} " ++
    s!"loss={report.loss.before} -> {report.loss.after}"

/-- Print the one-line training summary. -/
def printSummary {α : Type} [ToString α] (report : Report α) : IO Unit :=
  IO.println (summary report)

instance {α : Type} [ToString α] : ToString (Report α) where
  toString := summary

end Report

end Trainer

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Report
public import TorchLean.NN.Session

/-!
# Eager Backend Dispatch

Select the accepted backend capsule of each registered operator a session records.
`Session.apply` runs the selected capsule only with an implementation of that exact operator,
provider and device. Reports describe selections made before execution, so a reported capsule may
never have run.
-/

public section

namespace TorchLean

namespace Session

namespace Selection

/-- The selection in `selections` of the wire record `wire` at `gradEnabled`, if there is one. -/
def find? {config : Config} (selections : Selections config) (wire : Op.Wire)
    (gradEnabled : Bool) :
    Option {e : Selection config // e.wire = wire ∧ e.gradEnabled = gradEnabled} :=
  selections.get? (wire, gradEnabled)

/-- `selections` with `e` under its wire record and `gradEnabled`, in place of all the selections
of `selections` if there are `capacity` of them. -/
def keep {config : Config} (selections : Selections config) (e : Selection config) :
    Selections config :=
  (if selections.size < capacity then selections else {}).insert (e.wire, e.gradEnabled)
    ⟨e, rfl, rfl⟩

/-- `keep` returns at most `capacity` selections. -/
theorem size_keep_le {config : Config} (selections : Selections config) (e : Selection config) :
    (keep selections e).size ≤ capacity := by
  unfold keep
  split
  next h => exact Std.DHashMap.size_insert_le.trans (Nat.succ_le_of_lt h)
  next => exact Std.DHashMap.size_insert_le.trans (by simp [capacity])

/-- The selection of the kernel `config.planOp` accepts for `op` at `gradEnabled`, if its capsule
passes the eager check for the wire record of `op` on `config.device`, or the message of the
planner's or the check's failure. -/
def plan (config : Config) {ins outs : List Port} (op : Op ins outs) (gradEnabled : Bool) :
    Except String
      {e : Selection config // e.wire = Op.encode ⟨ins, outs, op⟩ ∧ e.gradEnabled = gradEnabled} :=
  let wire := Op.encode ⟨ins, outs, op⟩
  match hplan : config.planOp op gradEnabled with
  | .error msg =>
      .error <| s!"torch: kernel selection failed for `{wire.tag}`: {msg}" ++
        config.refusalNote op gradEnabled
  | .ok kernel =>
      match hvalid : kernel.capsule.validateEagerRequest wire config.device with
      | .error msg => .error s!"torch: invalid backend selection during eager execution: {msg}"
      | .ok () =>
          -- `Op.decode` inverts `Op.encode`, so an operator of the record `wire` is `op`.
          have planOp_eq_ok {ins' outs' : List Port} (op' : Op ins' outs')
              (hwire : Op.encode ⟨ins', outs', op'⟩ = wire) :
              config.planOp op' gradEnabled = .ok kernel := by
            have hwire : Op.encode ⟨ins', outs', op'⟩ = Op.encode ⟨ins, outs, op⟩ := hwire
            have : (⟨ins', outs', op'⟩ : Σ ins outs, Op ins outs) = ⟨ins, outs, op⟩ :=
              Option.some.inj ((Op.decode_encode _).symm.trans (hwire ▸ Op.decode_encode _))
            cases this
            exact hplan
          .ok ⟨{ wire, gradEnabled, kernel, planOp_eq_ok, validateEagerRequest_eq_ok := hvalid },
            rfl, rfl⟩

end Selection

/--
Select the accepted capsule for one registered operator, attributes included.

Every operator is selected on its own: a capsule names its operator's wire record, so a capsule
accepted for one operator is never reused for another. The first selection of an operator at the
session's `gradEnabled` plans it (`Selection.plan`) and keeps the selection in `selections` under
its wire record and `gradEnabled` (`Selection.keep`), and later selections of the operator read it
there. A session keeps at most `Selection.capacity` selections: a selection planned while that
many are kept replaces them all, so an operator whose selection was dropped is planned again.
`Session.selectedCapsule_sound` states that a returned capsule
is the capsule of the kernel `planOp` accepts, with the operator's wire record and the session's
device. The first acceptance of each capsule name is kept for `backendSelections` and reported when
`showBackend` is set.
-/
def selectedCapsule {α : Type} [Storage α]
    (s : Session α) {ins outs : List Port} (op : Op ins outs) :
    IO Backend.KernelCapsule := do
  let wire := Op.encode ⟨ins, outs, op⟩
  match Selection.find? (← s.selections.get) wire s.gradEnabled with
  | some selection => pure selection.1.kernel.capsule
  | none =>
    let selection ←
      match Selection.plan s.options op s.gradEnabled with
      | .ok selection => pure selection
      | .error msg => throw <| IO.userError msg
    s.selections.modify (Selection.keep · selection.1)
    let planned := selection.1.kernel
    let selected ← s.selectedBackends.get
    unless selected.any (fun accepted => accepted.capsule.name == planned.capsule.name) do
      s.selectedBackends.set (selected.push planned)
      if s.options.showBackend then
        for line in planned.toPlannedKernel.detailedReportLines do
          IO.println line
    pure planned.capsule

/-- A representative report of this eager session's selections: the first acceptance of each
capsule name. A later selection under the same name may be for another operator, and execution
never reads this array. -/
def backendSelections {α : Type} [Storage α]
    (s : Session α) : IO (Array Backend.AcceptedKernel) :=
  s.selectedBackends.get

end Session

end TorchLean

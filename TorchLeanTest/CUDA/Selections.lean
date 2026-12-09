/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Lifecycle
public import TorchLeanTest.Harness

/-!
# Kept selections

A session keeps the selection of each operator it has selected for (`Session.selectedCapsule`) by
the operator's wire record and `gradEnabled`, at most `Session.Selection.capacity` of them. The
wire record of `rand` holds its key, so a session that draws fresh keys selects for a new record
at every draw. `run` selects `rand` at more keys than the capacity, each after a tape reset, and
then draws as many samples of `rand` through `Session.applyRandom`, each after a tape reset, as
dropout does. Every selection must return a capsule of its operator's wire record and the
session's device, every sample's selection must be kept under its record, and the session must
never keep more selections than the capacity. An operator selected before the kept selections
were dropped must be selected again with its own record. These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Selections
open TorchLean
open TorchLeanTest.Harness (expect)

/-- Checks that `s` keeps at most `Session.Selection.capacity` selections. -/
def checkBound (s : Session Float) (what : String) : IO Unit := do
  expect s!"{what}: the session keeps more than {Session.Selection.capacity} selections"
    ((← s.selections.get).size ≤ Session.Selection.capacity)

/-- Selects `op` on `s` and checks that the capsule has the wire record of `op` and the session's
device, and the bound of `checkBound`. -/
def run.checkSelect (s : Session Float) {ins outs : List Port} (op : Op ins outs) (what : String) :
    IO Unit := do
  let capsule ← s.selectedCapsule op
  expect s!"{what}: the capsule is not of the operator's wire record"
    (capsule.op == Op.encode ⟨ins, outs, op⟩)
  expect s!"{what}: the capsule is not of the session's device"
    (capsule.device == s.options.device)
  checkBound s what

/-- The checks of the module docstring on a session on `device`. -/
def run (device : Backend.Device) : IO Unit := do
  let s ← Session.create (α := Float) { backend := .maintained device }
  let draws := Session.Selection.capacity + 100
  run.checkSelect s (Op.tanh (s := [2, 2])) "tanh"
  for key in [0:draws] do
    s.resetTape
    run.checkSelect s (Op.rand (s := [2]) key.toUInt64) s!"rand at key {key}"
  run.checkSelect s (Op.tanh (s := [2, 2])) "tanh after the kept selections were dropped"
  let counter ← s.rngCounter.get
  for draw in [0:draws] do
    s.resetTape
    let key ← s.peekRandomKey 7
    discard <| s.applyRandom "rand" (fun key => Op.rand (s := [2]) key) 7 ()
    let wire := Op.encode ⟨_, _, Op.rand (s := [2]) key⟩
    expect s!"sample {draw}: its selection is not kept under its wire record"
      ((← s.selections.get).get? (wire, s.gradEnabled)).isSome
    checkBound s s!"sample {draw}"
  expect "a sample did not take one key" ((← s.rngCounter.get) == counter + draws)

end TorchLeanTest.CUDA.Selections

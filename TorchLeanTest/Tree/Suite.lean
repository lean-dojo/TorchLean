/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLeanTest.Harness
public import TorchLeanTest.Tree.Elab
public import TorchLeanTest.Tree.Hylo
public import TorchLeanTest.Tree.Table
public import TorchLeanTest.Tree.Unfold
public import TorchLeanTest.Tree.Word

/-!
# Tree checks

The device checks of tree arenas, folds, folds compiled from functions, hylomorphisms, unfolds,
scalars held as their encodings and unary functions as kernel tables, for builds with LibTorch
and a visible device.
-/

@[expose] public section

namespace TorchLeanTest.Tree.Suite
open TorchLeanTest.Harness (timed)
open TorchLean

/-- The kernel tables of the device checks, for `runCUDA`. -/
def run : IO Table.Tables :=
  timed "Tree.Table.run" Table.run

/-- The device checks of tree arenas, folds, folds compiled from functions, hylomorphisms,
unfolds, scalars held as their encodings and unary functions as kernel tables, with the tables
that `run` made. -/
def runCUDA (tables : Table.Tables) : IO Unit := do
  Arena.runCUDA
  Fold.runCUDA
  Elab.runCUDA
  Hylo.runCUDA
  Unfold.runCUDA
  Word.runCUDA
  Table.runCUDA tables

end TorchLeanTest.Tree.Suite

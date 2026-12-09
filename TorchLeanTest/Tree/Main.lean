/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLeanTest.Harness.Runtime
import TorchLeanTest.Tree.Suite

/-!
Entry point for `scripts/lake.sh exe tree_tests`: the device checks of tree arenas, folds, folds
compiled from functions, hylomorphisms, unfolds, scalars stored as bit patterns and unary
functions as kernel tables, when LibTorch and a device are available, as
`Harness.Runtime.cudaChecks` decides. With `TORCHLEAN_REQUIRE_CUDA=1` a build without LibTorch is
an error, and so is a CUDA build on a machine without a usable device.
-/

/-- Run the device checks of the tree kernels, or say that the build has none. -/
public def main : IO Unit := do
  if ← TorchLeanTest.Harness.Runtime.cudaChecks then
    TorchLeanTest.Tree.Suite.runCUDA (← TorchLeanTest.Tree.Suite.run)
  else
    IO.println "tree checks: a build without LibTorch has no device checks"

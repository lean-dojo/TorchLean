/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Scan -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the Fourier transforms and the selective scan of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

This is the one coverage module that imports the rules of
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Scan`, which read the states, adjoint states and
tangents of the selective scan as folds over its steps: no other module analyzes a program that
reads them, and each `roundoff` session normalizes every registered rule.
-/

public section

namespace TorchLean

#roundoff_coverage
  indexing := Op.rfft, Op.irfft, Op.selectiveScan

end TorchLean

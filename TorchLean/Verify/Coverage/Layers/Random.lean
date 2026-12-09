/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Elementwise.Arithmetic -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the random operators of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the coverage of the arithmetic of the operator table (`Elementwise/Arithmetic.lean`), so
that a route with the statement of a route there records that theorem instead of declaring another.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.rand, Op.randn, Op.dropout

end TorchLean

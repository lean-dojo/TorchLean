/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Elementwise.Arithmetic -- shake: keep
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeSoftmax -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the masks of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the coverage of the arithmetic of the operator table (`Elementwise/Arithmetic.lean`), so
that a route with the statement of a route there records that theorem instead of declaring another.
It imports the rules of the native softmax pullback (`Roundoff/Rules/NativeSoftmax.lean`), which
read the native pullback of `Op.maskedSoftmax`, privately, so that the modules that import this one
neither load nor apply them.
-/

public section

namespace TorchLean

#roundoff_coverage
  indexing := Op.maskedSoftmax, Op.topkMask, Op.bernoulli

end TorchLean

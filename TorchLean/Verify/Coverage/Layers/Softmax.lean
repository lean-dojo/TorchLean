/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Op.Table.Rule
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ImportedReads -- shake: keep
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeSoftmax -- shake: keep

/-!
# Roundoff coverage of the softmax and log-softmax of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the restatement of `TorchLean.Verify.RuntimeApprox.Roundoff.Rules.ImportedReads`, which
reads an imported entry of a producer stuck on its length at the successor length, and the rules of
the native softmax pullback (`Roundoff/Rules/NativeSoftmax.lean`), which together read the native
pullback of `Op.softmax` on its fibers, `Softmax.innermostBackward`. It imports both privately, so
that the modules that import this one neither load nor apply them.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.softmax, Op.logSoftmax

end TorchLean

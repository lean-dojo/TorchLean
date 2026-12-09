/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeMaxAbs -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the regression losses of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. `Op.mseLoss`, `Op.l1Loss`, `Op.huberLoss` and `Op.logCoshLoss` have their
routes once at `.mean` and once at `.sum`, since the command takes their reduction through the
constructors of `Loss.Reduction`. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.

It imports the rule of the native largest magnitude (`Roundoff/Rules/NativeMaxAbs.lean`), which
reads the scale of the native `Op.cosineLoss`, and with it the rules of the native absolute value
(`Roundoff/Rules/NativeAbs.lean`), which read the native `Op.l1Loss` and `Op.huberLoss`, and opens
their scope `TorchLean.Roundoff.NativeMagnitude`.
-/

public section

namespace TorchLean

open scoped TorchLean.Roundoff.NativeMagnitude

#roundoff_coverage
  losses :=
    Op.mseLoss, Op.l1Loss, Op.huberLoss, Op.logCoshLoss, Op.cosineLoss

end TorchLean

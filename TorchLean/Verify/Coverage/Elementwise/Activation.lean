/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeSlope -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeErf -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the activations of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the rules of the native recovered slope (`Roundoff/Rules/NativeSlope.lean`), which read
the slope that the native backward of `Op.silu` and of the tanh `Op.gelu` recovers with
`enclosedSlope?`, and those of the native error function (`Roundoff/Rules/NativeErf.lean`), which
read the native forward and backward of the exact `Op.gelu .none`.
-/

public section

namespace TorchLean

#roundoff_coverage
  elementwise := Op.relu, Op.softplus, Op.silu, Op.elu, Op.leakyReLU, Op.gelu

end TorchLean

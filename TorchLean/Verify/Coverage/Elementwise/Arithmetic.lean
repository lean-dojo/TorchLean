/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Pointwise.Arithmetic -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeAbs -- shake: keep
import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeSlope -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the arithmetic, powers and roots of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

It imports the coverage of the tensor arithmetic (`Pointwise/Arithmetic.lean`), so that a route with
the statement of a route there records that theorem instead of declaring another, and the rules of
the native absolute value (`Roundoff/Rules/NativeAbs.lean`), which read the native `Op.abs`,
`Op.smoothAbs` and the derivative of the unclamped `Op.sqrt`; it opens their scope
`TorchLean.Roundoff.NativeMagnitude`, so the modules that import this one analyze without them.
It imports the rules of the native recovered slopes (`Roundoff/Rules/NativeSlope.lean`), which read
the power slope of the native `Op.pow` pullback, privately, so that the modules that import this one
neither load nor apply them.

`Op.cumsum` is also covered in the orders `pairwise`, `blocked ?width` and `ofTree ?tree`
(`Tensor.ReduceOrder`): each prefix sum is bounded at the depth of the order's tree on the prefix
(`Roundoff.Rules.ReduceOrder`).
-/

public section

namespace TorchLean

open scoped TorchLean.Roundoff.NativeMagnitude

#roundoff_coverage
  elementwise :=
    Op.abs, Op.sqrt, Op.neg, Op.add, Op.mul, Op.square, Op.reciprocal, Op.sub, Op.div, Op.cumsum,
    Op.scale, Op.rsqrt, Op.hypot, Op.lerp, Op.addcmul, Op.addcdiv, Op.safeInv, Op.smoothAbs,
    Op.safeDiv, Op.pow, Op.detach, Op.straightThrough, Op.cbrt, Op.fma, Op.mulDiv,
    Op.mulDivTangent,
    Op.cumsum (order := .pairwise), Op.cumsum (order := .blocked ?width),
    Op.cumsum (order := .ofTree ?tree)

end TorchLean

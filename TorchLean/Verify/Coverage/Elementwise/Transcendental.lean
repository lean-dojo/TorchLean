/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Pointwise.Transcendental -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Complex -- shake: keep
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.NativeAbs -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the transcendental functions of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. `Op.special`, whose input ports are mapped from its `orders` attribute, is
read at one, two and three orders, each a variable, the numbers of arguments a special function has,
and at a variable function of that many arguments. `Op.complexUnary` is read at each of its
functions (`ComplexFn`), one constructor at a time. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.

It imports the coverage of the tensor transcendental functions (`Pointwise/Transcendental.lean`), so
that a route with the statement of a route there records that theorem instead of declaring another,
the rules of FloatLib's complex functions (`Roundoff/Rules/Complex.lean`), which bound each part
of `Op.complexUnary` at a pair of exact finite scalars, the reciprocal square root of the computed
values its derivatives take and the power at the computed exponent of the derivative of
`Op.complexPow` in its base, and those of the native absolute value
(`Roundoff/Rules/NativeAbs.lean`), which read the native derivatives of `Op.atan2`, in their scope
`TorchLean.Roundoff.NativeMagnitude`, which it opens.
-/

public section

namespace TorchLean

open scoped TorchLean.Roundoff.NativeMagnitude

#roundoff_coverage
  elementwise :=
    Op.exp, Op.sin, Op.cos, Op.log, Op.safeLogSoftplus, Op.exp2, Op.expm1,
        Op.log2, Op.log10, Op.log1p,
    Op.tan, Op.asinh, Op.acosh, Op.atanh, Op.atan, Op.asin, Op.acos, Op.erf, Op.atan2, Op.sinh,
    Op.cosh, Op.special, Op.complexUnary, Op.complexPow

end TorchLean

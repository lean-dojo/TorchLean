/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Pointwise.Arithmetic -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the multiply-divide jets of the operator table

`#roundoff_coverage` reads the routes of `Op.mulDivJet` from its arm of `TorchLean.Op.rule?`, as
`Coverage/Elementwise/Arithmetic.lean` does for the arithmetic it extends. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.

It imports the coverage of the tensor arithmetic (`Pointwise/Arithmetic.lean`), so that a route with
the statement of a route there records that theorem instead of declaring another.

`Op.mulDivJet` is covered at the order `2`, whose twelve inputs are the value ports of
`List.replicate (3 * 2 ^ 2)`: at a variable order its ports are no list the analysis can read. Its
value there is `Tensor.mulDivTangentJVP`, and its tangent and gradients are `mulDivJet 3`. Each
route rounds through `Numeric.QuotientArithmetic.rational`, for which no numerical rule exists: an
analysis there unfolds its checked arithmetic and its exact recovery. Read that way, the two
absolute forward routes at the configured scalar and at the rounded reals `Rounded .binary32` are
conditional, and the other 54 analyses run past the heartbeat budget of a declaration. So the entry
awaits a rule for `rational`, and all its routes, those two among them, are recorded unsupported
without their analyses until one is registered; the entry has a module of its own, which no other
coverage module imports, as its analyses will then be long.
-/

public section

namespace TorchLean

#roundoff_coverage
  elementwise := Op.mulDivJet (k := 2) awaiting Numeric.QuotientArithmetic.rational

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the affine map and the matrix product of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

`Op.linear` has one rule at every leading shape, which matches on the leading shape for its weight
and bias gradients, so it is covered at the empty leading shape, the rule of one sample, and at a
leading shape `.dim ?n ?rest` of positive rank, where the weight gradient is a matrix product with
the leading axes flattened and the bias gradient a sum over them. The two cover every leading shape.

`Op.matmul` is also covered in the orders `pairwise`, `blocked ?width` and `ofTree ?tree`
(`Tensor.ReduceOrder`). Its forward and tangent in those orders read an entry through
`Tensor.matmulCommonBatch_apply_eq_fold`, so their bounds carry the depth of the order's tree.
`TorchLean.Verify.Coverage.Layers.ScaledMatmul` covers `Op.scaledMatmul` in the same orders, in a
module of its own that builds in parallel with this one.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.linear (lead := []), Op.linear (lead := .dim ?n ?rest), Op.matmul,
    Op.matmul (order := .pairwise), Op.matmul (order := .blocked ?width),
    Op.matmul (order := .ofTree ?tree)

end TorchLean

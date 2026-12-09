/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the scaled matrix product of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after
the declaration it bounds.

`Op.scaledMatmul` is also covered in the orders `pairwise`, `blocked ?width` and `ofTree ?tree`
(`Tensor.ReduceOrder`), as `Op.matmul` is in `TorchLean.Verify.Coverage.Layers.Linear`.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.scaledMatmul, Op.scaledMatmul (order := .pairwise),
    Op.scaledMatmul (order := .blocked ?width), Op.scaledMatmul (order := .ofTree ?tree)

end TorchLean

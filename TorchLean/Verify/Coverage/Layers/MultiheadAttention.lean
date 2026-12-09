/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Layers.AttentionCallees -- shake: keep
public import TorchLean.Verify.Coverage.Layers.Linear -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the multi-head attention of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. It imports `TorchLean.Verify.Coverage.Layers.AttentionCallees`, so the
propagation theorems that module and `TorchLean.Verify.Coverage.TensorComposites.Attention` declare,
such as those of `TorchLean.Attention.weights`, are applied from there rather than generated again.
It imports `TorchLean.Verify.Coverage.Layers.Linear` for the same reason: each projection is
`MultiheadAttention.project`, an affine map at the zero bias, whose callee theorems that module
declares.
Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it
bounds.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.multiheadAttention

end TorchLean

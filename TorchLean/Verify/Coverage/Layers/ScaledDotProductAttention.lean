/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.Layers.AttentionCallees -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule

/-!
# Roundoff coverage of the scaled dot-product attention of the operator table

`#roundoff_coverage` reads the routes of each registered operator from its arm of
`TorchLean.Op.rule?`. The propagation theorems its value and gradients compose are those of
`TorchLean.Tensor.softmax`, which `TorchLean.Verify.Coverage.Layers.AttentionCallees` declares, and
those of `TorchLean.Tensor.matmul`, `TorchLean.Attention.weights` and
`TorchLean.Attention.scaledMatmul`, which `TorchLean.Verify.Coverage.TensorComposites.Attention`
declares. Each theorem is named `TorchLean.Roundoff.<declaration>.<route>_<kind>` after the
declaration it bounds.
-/

public section

namespace TorchLean

#roundoff_coverage
  layers := Op.scaledDotProductAttention

end TorchLean

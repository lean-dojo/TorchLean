/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.Coverage.TensorComposites.Attention -- shake: keep
public import TorchLean.Tensor.Op.Table.Rule -- shake: keep

/-!
# Propagation theorems that the attention layers of the operator table share

`#roundoff_propagation` declares the absolute and mixed propagation theorems of
`TorchLean.Tensor.softmax`, each an error bound under real bounds on its inputs. The routes of
`Op.attentionFromScores` and `Op.scaledDotProductAttention` that a first analysis does not bound
within its heartbeat budget apply them, with those of `TorchLean.Tensor.matmul`,
`TorchLean.Attention.weights` and `TorchLean.Attention.scaledMatmul` that
`TorchLean.Verify.Coverage.TensorComposites.Attention` declares. The two operators and
`Op.multiheadAttention` are analyzed in modules of their own, which build in parallel, and each
imports these theorems from here rather than analyzing them again. This module imports what those
modules do, so the theorems are the ones their analyses would generate.
-/

public section

namespace TorchLean

#roundoff_propagation
  absolute := Tensor.softmax
  mixed := Tensor.softmax

end TorchLean

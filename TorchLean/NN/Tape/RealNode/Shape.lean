/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Vec

/-!
# Shape

`Tensor.toVec_reshape_apply` reads coordinate `k` of a reshaped tensor's vectorization as the
coordinate of the original at the same flat index: a reshape keeps the row-major order, so its
vectorization is the original's transported along the size equality. Reshapes and axis
permutations on the tape are the `Op.reshape` and `Op.permute` arm nodes.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- `toVec` of a reshaped tensor is a reindexing of `toVec`. -/
theorem Tensor.toVec_reshape_apply {s₁ s₂ : Shape} (t : Tensor ℝ s₁) (h : s₁.size = s₂.size)
    (k : Fin (Shape.size s₂)) :
    toVec (t := Tensor.reshape t _ h) k = toVec (t := t) (Fin.cast h.symm k) :=
  rfl

end TorchLean

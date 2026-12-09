/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Transfer
public import TorchLean.Tensor.Context.Real

/-!
# CROWN Graph Theorems

Shape, dimension and enclosure lemmas for the graph CROWN engine, kept apart from the executable
passes. The `CatLayout` lemmas say that `concat` and `split` are inverse and that concatenation
preserves enclosure, and `FlatBox.relu_dim` and `FlatBox.square_dim` say that the ReLU and square
boxes keep the dimension.
-/

public section

namespace TorchLean.CROWN.CatLayout

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

omit [Context α] [BoundOps α] in
/-- Reading the concatenation at the flat position of `(parent, index)` gives entry `index` of that
parent. -/
@[simp] theorem cat_apply (layout : CROWN.CatLayout)
    (values : (parent : Fin layout.lengths.length) →
      Tensor α [(layout.parentShape parent).size])
    (parent : Fin layout.lengths.length) (index : Fin (layout.parentShape parent).size) :
    Tensor.getScalar (layout.cat values) (layout.flatEquiv ⟨parent, index⟩) =
      Tensor.getScalar (values parent) index := by
  simp only [CROWN.CatLayout.cat, Tensor.getScalar_ofFn]
  exact congrArg (fun source => Tensor.getScalar (values source.1) source.2)
    (layout.flatEquiv.symm_apply_apply ⟨parent, index⟩)

omit [Context α] [BoundOps α] in
/-- `split` undoes `concat` at every parent, including repeated parents and zero-length segments. -/
@[simp] theorem split_cat (layout : CROWN.CatLayout)
    (values : (parent : Fin layout.lengths.length) →
      Tensor α [(layout.parentShape parent).size])
    (parent : Fin layout.lengths.length) :
    layout.split (layout.cat values) parent = values parent := by
  apply Tensor.ext_vector
  intro index
  simp only [CROWN.CatLayout.split, Tensor.getScalar_ofFn, CROWN.CatLayout.cat_apply]

omit [Context α] [BoundOps α] in
/-- `concat` undoes `split`: rejoining the parent slices of a vector gives the vector back. -/
@[simp] theorem cat_split (layout : CROWN.CatLayout)
    (value : Tensor α [layout.outputShape.size]) :
    layout.cat (layout.split value) = value := by
  apply Tensor.ext_vector
  intro index
  simp only [CROWN.CatLayout.cat, CROWN.CatLayout.split, Tensor.getScalar_ofFn]
  exact congrArg (Tensor.getScalar value) (layout.flatEquiv.apply_symm_apply index)

omit [BoundOps α] in
/-- If every parent's values lie between its lower and upper tensors, the concatenated values lie
between the concatenated bounds. Concatenation only moves entries, so no rounding enters. -/
theorem cat_encloses (layout : CROWN.CatLayout)
    (lower upper values : (parent : Fin layout.lengths.length) →
      Tensor α [(layout.parentShape parent).size])
    (h : ∀ parent index,
      Tensor.getScalar (lower parent) index ≤ Tensor.getScalar (values parent) index ∧
      Tensor.getScalar (values parent) index ≤ Tensor.getScalar (upper parent) index) :
    ∀ index,
      Tensor.getScalar (layout.cat lower) index ≤
          Tensor.getScalar (layout.cat values) index ∧
        Tensor.getScalar (layout.cat values) index ≤
          Tensor.getScalar (layout.cat upper) index := by
  intro index
  simpa only [CROWN.CatLayout.cat, Tensor.getScalar_ofFn] using
    h (layout.flatEquiv.symm index).1 (layout.flatEquiv.symm index).2

end TorchLean.CROWN.CatLayout

namespace TorchLean.CROWN.FlatBox

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

omit [BoundOps α] in
/-- `FlatBox.relu` preserves `dim`. -/
@[simp] theorem relu_dim (B : FlatBox α) : (FlatBox.relu (α:=α) B).dim = B.dim := by
  simp [FlatBox.relu]

/-- `FlatBox.square` preserves `dim`. -/
@[simp] theorem square_dim (B : FlatBox α) : (FlatBox.square (α:=α) B).dim = B.dim := by
  cases B; simp [FlatBox.square]

end TorchLean.CROWN.FlatBox

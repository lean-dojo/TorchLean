/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Enclosure
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Sequence
public import TorchLean.Tensor.SomeTensor
import TorchLean.Tensor.Algebra
import TorchLean.Tensor.ShapeChange.Flatten
import TorchLean.Tensor.Rep.Reindex

/-!
# Flattening shaped values

`flatOfSome` flattens a shaped real value into the flat tensor the bound passes work on. The
lemmas say how flattening commutes with pointwise maps and when two flat values are equal.
-/

@[expose] public section

open TorchLean.Shape (size_append)

namespace TorchLean.CROWN.Graph

open TorchLean.Tensor

noncomputable section

/-- Flatten a real tensor of any shape into a `FlatTensor ℝ` whose length is the size of its
shape. -/
def flatOfSome (t : SomeTensor ℝ) : FlatTensor ℝ :=
  ⟨t.shape.size, Tensor.reshape t.tensor [_] (Shape.size_vector _).symm⟩

end
end TorchLean.CROWN.Graph

namespace TorchLean.Tensor
noncomputable section

/-- Flattening commutes with pointwise binary operations. -/
theorem reshape_vector_zipWith {s : Shape} (f : ℝ → ℝ → ℝ)
    (a b : Tensor ℝ s) :
    Tensor.reshape (Tensor.zipWith f a b) [_] (Shape.size_vector _).symm =
      Tensor.zipWith f (Tensor.reshape a [_] (Shape.size_vector _).symm)
        (Tensor.reshape b [_] (Shape.size_vector _).symm) := by
  exact (Tensor.zipWith_reshape _ _ _ _).symm

/-- Flattening commutes with pointwise ternary operations. -/
theorem reshape_vector_zipWith3 {s : Shape} (f : ℝ → ℝ → ℝ → ℝ)
    (a b c : Tensor ℝ s) :
    Tensor.reshape (Tensor.zipWith3 f a b c) [_] (Shape.size_vector _).symm =
      Tensor.zipWith3 f (Tensor.reshape a [_] (Shape.size_vector _).symm)
        (Tensor.reshape b [_] (Shape.size_vector _).symm)
        (Tensor.reshape c [_] (Shape.size_vector _).symm) := by
  refine Tensor.ext fun coordinate => ?_
  simp only [Tensor.zipWith3_apply, Tensor.reshape_apply_reshapeEquiv]

/-- Flattening commutes with pointwise unary operations. -/
theorem reshape_vector_map {s : Shape} (f : ℝ → ℝ) (a : Tensor ℝ s) :
    Tensor.reshape (Tensor.map f a) [_] (Shape.size_vector _).symm =
      Tensor.map f (Tensor.reshape a [_] (Shape.size_vector _).symm) := by
  exact (Tensor.map_reshape _ _ _).symm

end
end TorchLean.Tensor

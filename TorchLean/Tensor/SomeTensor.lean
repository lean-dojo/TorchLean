/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.AdjacentSwap

/-!
# Shape-Erased Tensors

`SomeTensorOf shapeOf α` stores a `TorchLean.Tensor` of shape `shapeOf i` together with the index
`i`, for a family `shapeOf : ι → Shape` of the shapes a package may hold. `SomeTensor` takes the
shape itself as the index and erases the shape of a tensor over a fixed element type. The flat
values of the bound passes, `TorchLean.CROWN.FlatTensor`, take a length `n` for the shape `[n]`, so
their type keeps the rank. `TorchLean.ErasedValue` erases a whole port, its element type and its
shape, and `TorchLean.ErasedValue.toSomeTensor` reads a value at a value port as a `SomeTensor`.
Runtime collections use `SomeTensor` when they must contain tensors of different shapes, including
autograd tapes, graph interpreters, and certificate checkers.

Backend resources have records of their own. The CUDA tape keeps an opaque device buffer with its
runtime shape (`SomeBuffer`), and operation-polymorphic programs package references owned by a
monad.
-/

@[expose] public section

universe u v w x

namespace TorchLean

/-- A tensor paired with the index of its shape in the family `shapeOf`. -/
structure SomeTensorOf {ι : Type} (shapeOf : ι → Shape) (α : Type u) [Storage α] where
  /-- The runtime index of the tensor's shape. -/
  shape : ι
  /-- The tensor value, at the shape of its stored index. -/
  tensor : Tensor α (shapeOf shape)

namespace SomeTensorOf

variable {ι : Type} {shapeOf : ι → Shape} {α : Type u} [Storage α]

/-- Two packages are equal when their indices are equal and the first tensor, cast to the second
index, is the second tensor. -/
theorem mk_eq_mk {i i' : ι} (h : i = i') {t : Tensor α (shapeOf i)} {t' : Tensor α (shapeOf i')}
    (ht : Tensor.castShape t (congrArg shapeOf h) = t') :
    (⟨i, t⟩ : SomeTensorOf shapeOf α) = ⟨i', t'⟩ := by
  cases h
  cases ht
  rfl

end SomeTensorOf

/-- A tensor paired with the shape that indexes its type. -/
abbrev SomeTensor (α : Type u) [Storage α] :=
  SomeTensorOf (fun shape : Shape => shape) α

namespace SomeTensor

variable {α : Type u} [Storage α]

/-- Package a statically shaped tensor for shape-erased storage. -/
@[simp] def ofTensor {shape : Shape} (tensor : Tensor α shape) : SomeTensor α :=
  ⟨shape, tensor⟩

/-- Packing a tensor records its static shape as the runtime shape. -/
@[simp] theorem shape_ofTensor {shape : Shape} (tensor : Tensor α shape) :
    (ofTensor tensor).shape = shape :=
  rfl

/-- Packing and unpacking a tensor returns it unchanged, since the recorded shape matches. -/
@[simp] theorem tensor_ofTensor {shape : Shape} (tensor : Tensor α shape) :
    (ofTensor tensor).tensor = tensor :=
  rfl

/-- The stored tensor at type `Tensor α shape`, given a proof that its runtime shape is `shape`. -/
protected def cast {shape : Shape} (value : SomeTensor α) (h : value.shape = shape) :
    Tensor α shape :=
  Tensor.castShape value.tensor h

/-- Casting to the shape already recorded returns the stored tensor. -/
@[simp] theorem cast_self (value : SomeTensor α) (h : value.shape = value.shape) :
    value.cast h = value.tensor := by
  exact Tensor.castShape_self value.tensor h

/-- Reading a cast tensor at a coordinate reads the stored tensor at the transported
coordinate. -/
theorem cast_apply {shape : Shape} (value : SomeTensor α) (h : value.shape = shape)
    (index : Shape.Coord shape) :
    value.cast h index = value.tensor (cast (congrArg Shape.Coord h.symm) index) := by
  cases value
  cases h
  rfl

/-- Reading a value equal to `⟨s, x⟩` reads `x` at the coordinate transported along the shape
equality. -/
theorem tensor_apply_of_eq {value : SomeTensor α} {s : Shape} {x : Tensor α s}
    (h : value = ⟨s, x⟩) (c : value.shape.Coord) :
    value.tensor c = x (Shape.Coord.reindexEq (by rw [h]) c) := by
  subst h
  rw [Shape.Coord.reindexEq_self]

/-- Repacking a cast tensor recovers the original value. -/
-- Not a simpNF failure: the linter unfolds `ofTensor` first, and proofs use this lemma with
-- `simp [-SomeTensor.ofTensor]`.
@[simp, nolint simpNF]
theorem ofTensor_cast (value : SomeTensor α) {shape : Shape}
    (h : value.shape = shape) : ofTensor (value.cast h) = value := by
  subst shape
  rw [cast_self]
  cases value
  rfl

/-- Erasing a tensor's shape after transport recovers the original shape-erased value. -/
-- Not a simpNF failure: the linter unfolds `ofTensor` first, and proofs use this lemma with
-- `simp [-SomeTensor.ofTensor]`.
@[simp, nolint simpNF]
theorem ofTensor_castShape {shape shape' : Shape}
    (tensor : Tensor α shape) (h : shape = shape') :
    ofTensor (Tensor.castShape tensor h) = ofTensor tensor := by
  cases h
  rfl

end SomeTensor
end TorchLean

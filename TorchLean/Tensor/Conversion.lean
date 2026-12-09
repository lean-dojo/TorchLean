/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.OfFn -- shake: keep
public import TorchLean.Tensor.LinearAlgebra.Identity -- shake: keep

/-!
# Tensor Conversion

`Tensor.from` turns an in-memory value into a tensor of the shape the value describes
(`SourceShape`), with no failure branch. `Array`, `List`, `Vector`, `FloatArray` and `ByteArray`
each become a rank-one tensor of their length. `Tensor.to` reads a tensor out as an `Array`, a
`List`, a `Vector` or, for `Float` and byte tensors, the native buffer.

`Tensor.reshape` changes only the interpretation of a flat row-major buffer and needs a proof that
the scalar count is unchanged. `Tensor.reshape?` decides the same equality at run time, for buffers
whose length is known only then. External files and untrusted runtime metadata are validated by the
corresponding loader.
-/

@[expose] public section

universe u v w x

open TorchLean.Shape (size size_eq_prod)

namespace TorchLean.Tensor

/-- Intrinsic tensor shape described by an in-memory source value. -/
class SourceShape (source : Type v) where
  /-- Shape intrinsically described by the source value. -/
  shape : source → Shape

/-- Extensible, total materialization of a shaped in-memory source. -/
class From (source : Type v) (α : outParam (Type u)) [TorchLean.Storage α]
    [SourceShape source] where
  /-- Construct the tensor without a runtime failure branch. -/
  make : (value : source) → Tensor α (SourceShape.shape value)

/-- Convert an in-memory value into a tensor with its intrinsic shape. -/
def «from» {source : Type v} {α : Type u} [TorchLean.Storage α]
    [SourceShape source] [conversion : From source α] (value : source) :
    Tensor α (SourceShape.shape value) :=
  conversion.make value

/-- An `Array` describes one dimension, its length.

The shape is computed from the value, so `Tensor.from` needs no shape annotation. -/
@[instance_reducible] instance arraySourceShape {α : Type u} :
    SourceShape (Array α) where
  shape values := [values.size]

/-- The shape an `Array` describes is its length. -/
@[simp] theorem sourceShape_array {α : Type u} (values : Array α) :
    SourceShape.shape values = [values.size] :=
  rfl

/-- Materialize an `Array` as a rank-one tensor. The buffer is already row-major. -/
@[instance_reducible] instance arrayFrom {α : Type u} [TorchLean.Storage α] :
    From (Array α) α where
  make values :=
    Tensor.ofArray values (by
      simp [Shape.size])

/-- A `List` behaves like an `Array`: one dimension, its length. -/
@[instance_reducible] instance listSourceShape {α : Type u} :
    SourceShape (List α) where
  shape values := [values.length]

/-- The shape a `List` describes is its length. -/
@[simp] theorem sourceShape_list {α : Type u} (values : List α) :
    SourceShape.shape values = [values.length] :=
  rfl

/-- Materialize a `List` as a rank-one tensor, copying once through `List.toArray`. -/
@[instance_reducible] instance listFrom {α : Type u} [TorchLean.Storage α] :
    From (List α) α where
  make values :=
    Tensor.ofArray values.toArray (by
      simp [Shape.size])

/-- A `Vector α n` carries its length in its type, so the shape is known without inspecting the
value at all. -/
@[instance_reducible] instance vectorSourceShape {α : Type u} {n : Nat} :
    SourceShape (Vector α n) where
  shape _ := [n]

/-- The shape a `Vector α n` describes is `[n]`, independently of the value. -/
@[simp] theorem sourceShape_vector {α : Type u} {n : Nat} (values : Vector α n) :
    SourceShape.shape values = [n] :=
  rfl

/-- Materialize a `Vector α n` as a `Tensor α [n]`. No length check is needed. -/
@[instance_reducible] instance vectorFrom
    {α : Type u} [TorchLean.Storage α] {n : Nat} :
    From (Vector α n) α where
  make values :=
    Tensor.ofArray values.toArray (by
      simp [Shape.size])

/-- A `FloatArray` describes one dimension, the length reported by its `Storage` instance. -/
@[instance_reducible] instance floatArraySourceShape : SourceShape FloatArray where
  shape values :=
    [@TorchLean.Storage.size Float TorchLean.instStorageFloat values]

/-- A `FloatArray` is already the unboxed `Float` storage, so materialization is a rewrap. -/
@[instance_reducible] instance floatArrayFrom :
    @From FloatArray Float TorchLean.instStorageFloat floatArraySourceShape where
  make values := by
    change Tensor Float
      [@TorchLean.Storage.size Float TorchLean.instStorageFloat values]
    exact
      { buffer := values
        size_eq := by simp [Shape.size] }

/-- A `ByteArray` describes one dimension, the length reported by its `Storage` instance. -/
@[instance_reducible] instance byteArraySourceShape : SourceShape ByteArray where
  shape values :=
    [@TorchLean.Storage.size UInt8 TorchLean.instUInt8Storage values]

/-- A `ByteArray` is already the unboxed `UInt8` storage, so materialization is a rewrap. -/
@[instance_reducible] instance byteArrayFrom :
    @From ByteArray UInt8 TorchLean.instUInt8Storage byteArraySourceShape where
  make values := by
    change Tensor UInt8
      [@TorchLean.Storage.size UInt8 TorchLean.instUInt8Storage values]
    exact
      { buffer := values
        size_eq := by simp [Shape.size] }

/-- `tensor` read at the shape `target` when `source.size = target.size`, and `none` otherwise. -/
def reshape? {α : Type u} [TorchLean.Storage α]
    {source : Shape} (tensor : Tensor α source) (target : Shape) :
    Option (Tensor α target) :=
  if hSize : source.size = target.size then some (tensor.reshape target hSize) else none

/-- Extensible conversion from a tensor to a requested in-memory target type. -/
class To (α : Type u) [TorchLean.Storage α] (shape : Shape)
    (target : Type v) where
  /-- Materialize or expose the requested target representation. -/
  convert : Tensor α shape → target

/-- Convert a tensor to the requested target type. -/
abbrev «to» {α : Type u} [TorchLean.Storage α] {shape : Shape}
    (tensor : Tensor α shape) (target : Type v)
    [conversion : To α shape target] : target :=
  conversion.convert tensor

/-- Read a tensor out as its row-major array. -/
instance arrayTo
    {α : Type u} [TorchLean.Storage α] {shape : Shape} :
    To α shape (Array α) where
  convert tensor := tensor.toArray

/-- Read a tensor out as its row-major list. -/
instance listTo
    {α : Type u} [TorchLean.Storage α] {shape : Shape} :
    To α shape (List α) where
  convert tensor := tensor.toArray.toList

-- A rank-one natural-number tensor reads out as a shape through `listTo`, because a shape is a
-- list of dimensions. A separate instance for `Shape` would overlap with it.

/-- Read a tensor out as a length-indexed vector. -/
instance vectorTo
    {α : Type u} [TorchLean.Storage α] {shape : Shape} :
    To α shape (Vector α (Shape.size shape)) where
  convert tensor :=
    ⟨tensor.toArray, Tensor.toArray_size tensor⟩

/-- Expose the native buffer of a `Float` tensor. -/
instance floatArrayTo {shape : Shape} :
    To Float shape FloatArray where
  convert tensor := tensor.buffer

/-- Expose the native buffer of a byte tensor. -/
instance byteArrayTo {shape : Shape} :
    To UInt8 shape ByteArray where
  convert tensor := tensor.buffer

/-- Converting to `Array` exposes the row-major observation, boxing packed storage if needed. -/
@[simp] theorem to_array_eq_toArray {α : Type u} [TorchLean.Storage α]
    {shape : Shape} (tensor : Tensor α shape) :
    Tensor.to tensor (Array α) = tensor.toArray :=
  rfl

/-- Converting to `List` is the array conversion followed by `Array.toList`. -/
@[simp] theorem to_list_eq_toArray {α : Type u} [TorchLean.Storage α]
    {shape : Shape} (tensor : Tensor α shape) :
    Tensor.to tensor (List α) = tensor.toArray.toList :=
  rfl

/-- Array in, array out: `Tensor.from` then `Tensor.to` is the identity.

Importing and exporting preserve the entries and their order, and the list round trips
`to_list_from_array` and `to_list_from_list` are proved from this array result. -/
theorem to_array_from_array {α : Type u} [TorchLean.Storage α]
    (values : Array α) :
    Tensor.to (Tensor.from values) (Array α) = values := by
  change
    (Tensor.ofArray values
      (by simp [Shape.size])).toArray = values
  exact Tensor.toArray_ofArray values _

/-- Array in, list out. -/
theorem to_list_from_array {α : Type u} [TorchLean.Storage α]
    (values : Array α) :
    Tensor.to (Tensor.from values) (List α) = values.toList := by
  change (Tensor.to (Tensor.from values) (Array α)).toList = values.toList
  rw [to_array_from_array]

/-- List in, list out. -/
theorem to_list_from_list {α : Type u} [TorchLean.Storage α]
    (values : List α) :
    Tensor.to (Tensor.from values) (List α) = values := by
  change Tensor.to (Tensor.from values.toArray) (List α) = values
  rw [to_list_from_array, List.toList_toArray]

/-- Exporting to an `Array` gives the same array before and after `castShape`.

The cast copies nothing: `Tensor.castShape` (`TorchLean/Tensor/Datatype.lean`) returns
its argument at the target shape. -/
theorem to_array_castShape {α : Type u} [TorchLean.Storage α]
    {source target : Shape} (tensor : Tensor α source)
    (hShape : source = target) :
    Tensor.to (Tensor.castShape tensor hShape) (Array α) =
      Tensor.to tensor (Array α) := by
  cases hShape
  rfl

/-- The list version of `to_array_castShape`. -/
theorem to_list_castShape {α : Type u} [TorchLean.Storage α]
    {source target : Shape} (tensor : Tensor α source)
    (hShape : source = target) :
    Tensor.to (Tensor.castShape tensor hShape) (List α) =
      Tensor.to tensor (List α) := by
  cases hShape
  rfl

/-- Exporting to an `Array` gives the same array before and after `reshape`, which reuses the
buffer. A reshape that reordered entries would break this lemma.

The coordinate statement is `reshape_apply` (`TorchLean/Tensor/Rep/Reindex.lean`):
an output coordinate reads the input coordinate with the same row-major index. -/
theorem to_array_reshape {α : Type u} [TorchLean.Storage α]
    {source target : Shape} (tensor : Tensor α source)
    (hSize : source.size = target.size) :
    Tensor.to (tensor.reshape target hSize) (Array α) =
      Tensor.to tensor (Array α) := by
  rfl

/-- Converting a filled tensor to a list produces one value per scalar position. -/
theorem to_list_full {α : Type u} [TorchLean.Storage α]
    (shape : Shape) (value : α) :
    Tensor.to (Tensor.full shape value) (List α) =
      List.replicate shape.size value := by
  apply List.ext_getElem
  · simp
  · intro index hLeft hRight
    simp only [to_list_eq_toArray]
    have hFlat : index < Shape.size shape := by
      rw [← Tensor.toArray_size (Tensor.full shape value),
        ← Array.length_toList]
      exact hLeft
    change
      (Tensor.toArray (Tensor.full shape value))[index]'_ =
        (List.replicate shape.size value)[index]
    calc
      _ = Tensor.getFlat (Tensor.full shape value) ⟨index, hFlat⟩ := by
        exact Tensor.toArray_getFlat (Tensor.full shape value) ⟨index, hFlat⟩
      _ = value := by simp [Tensor.full]
      _ = (List.replicate shape.size value)[index] := by simp

/-- A filled natural-number vector describes the corresponding uniform shape. -/
theorem to_shape_full (rank value : Nat) :
    Tensor.to (Tensor.full [rank] value) Shape =
      List.replicate rank value := by
  change Tensor.to (Tensor.full [rank] value) (List Nat) = _
  rw [to_list_full]
  simp

end TorchLean.Tensor

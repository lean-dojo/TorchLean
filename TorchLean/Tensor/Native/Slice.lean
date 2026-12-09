/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Rep.Reindex -- shake: keep
public import TorchLean.Tensor.Rep.Traversal -- shake: keep

/-!
# Certified native array slices

Contiguous tensor blocks are copied with the storage's `appendSlice`, which
avoids recomputing a source index for every scalar. The helpers keep
`Array.ofFn` as their independent semantic reference.
-/

@[expose] public section

namespace TorchLean.Native

universe u

/--
Appending fixed-width rows in finite-index order reconstructs their flattened
finite function.
-/
theorem fin_foldl_append_rows_eq_ofFn
    {α : Type u} (rowCount rowLength : Nat)
    (values : Fin (rowCount * rowLength) → α) :
    Fin.foldl rowCount
        (fun output row =>
          output ++ Array.ofFn fun column : Fin rowLength =>
            values (finProdFinEquiv (row, column)))
        (Array.emptyWithCapacity (rowCount * rowLength)) =
      Array.ofFn values := by
  rw [Fin.foldl_eq_foldl_finRange]
  apply Array.toList_inj.mp
  calc
    (List.foldl
        (fun output row =>
          output ++ Array.ofFn fun column : Fin rowLength =>
            values (finProdFinEquiv (row, column)))
        (Array.emptyWithCapacity (rowCount * rowLength))
        (List.finRange rowCount)).toList =
      List.foldl
        (fun output row =>
          output ++ List.ofFn fun column : Fin rowLength =>
            values (finProdFinEquiv (row, column)))
        []
        (List.finRange rowCount) := by
          symm
          apply List.foldl_hom Array.toList
          intro output row
          simp only [Array.toList_append, Array.toList_ofFn]
    _ = (List.map
          (fun row =>
            List.ofFn fun column : Fin rowLength =>
              values (finProdFinEquiv (row, column)))
          (List.finRange rowCount)).flatten := by
          rw [List.foldl_append_eq_append]
          exact List.nil_append _
    _ = List.ofFn values := by
          rw [List.ofFn_mul, List.ofFn_eq_map]
          apply congrArg List.flatten
          apply List.map_congr_left
          intro row hRow
          apply congrArg List.ofFn
          funext column
          apply congrArg values
          apply Fin.ext
          simp [Nat.add_comm, Nat.mul_comm]
    _ = (Array.ofFn values).toList :=
      Array.toList_ofFn.symm

/--
Build a physical buffer by appending one fixed-width source slice per row.

For `Float`, compiled code performs each `appendSlice` as one native bulk copy
of the unboxed `FloatArray`.
-/
@[inline] def bufferOfSlices
    {α : Type u} [storage : Storage α]
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (rowBound : USize) (hRowBound : rowBound.toNat = rowCount)
    (source : storage.Buffer) : storage.Buffer :=
  finFoldl rowCount rowBound hRowBound
    (fun output row _ =>
      let start := row.toNat * sourceStride + sourceOffset
      storage.appendSlice source start (start + rowLength) output)
    (storage.emptyWithCapacity (rowCount * rowLength))

/-- Observing a finite physical slice fold commutes with every row append. -/
private theorem toArray_fin_foldl_appendSlices
    {α : Type u} [storage : Storage α]
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (source initial : storage.Buffer) :
    storage.toArray
        (Fin.foldl rowCount
          (fun output row =>
            let start := row * sourceStride + sourceOffset
            storage.appendSlice source start (start + rowLength) output)
          initial) =
      Fin.foldl rowCount
        (fun output row =>
          let start := row * sourceStride + sourceOffset
          output ++ (storage.toArray source).extract
            start (start + rowLength))
        (storage.toArray initial) := by
  rw [Fin.foldl_eq_foldl_finRange, Fin.foldl_eq_foldl_finRange]
  symm
  apply List.foldl_hom storage.toArray
  intro output row
  exact (storage.toArray_appendSlice source
    (row * sourceStride + sourceOffset)
    (row * sourceStride + sourceOffset + rowLength) output).symm

/--
The physical slice builder observes as `Array.ofFn` when each copied source
row agrees with the corresponding semantic row.
-/
theorem bufferOfSlices_toArray
    {α : Type u} [storage : Storage α]
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (rowBound : USize) (hRowBound : rowBound.toNat = rowCount)
    (source : storage.Buffer) (values : Fin (rowCount * rowLength) → α)
    (hRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤ storage.size source)
    (hValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        storage.get source
            (row * sourceStride + sourceOffset + column) (by
              have hRange := hRanges row
              have hColumn := column.isLt
              omega) =
          values (finProdFinEquiv (row, column))) :
    storage.toArray
        (bufferOfSlices rowCount rowLength sourceStride sourceOffset
          rowBound hRowBound source) =
      Array.ofFn values := by
  rw [bufferOfSlices]
  rw [finFoldl_eq_fin_foldl_of_eq rowCount rowBound hRowBound
    (fun output row _ =>
      storage.appendSlice source
        (row.toNat * sourceStride + sourceOffset)
        (row.toNat * sourceStride + sourceOffset + rowLength) output)
    (fun output row =>
      storage.appendSlice source
        (row * sourceStride + sourceOffset)
        (row * sourceStride + sourceOffset + rowLength) output)
    (storage.emptyWithCapacity (rowCount * rowLength)) (by
      intros
      rfl)]
  rw [toArray_fin_foldl_appendSlices]
  rw [storage.toArray_emptyWithCapacity]
  have hRows :
      (fun output (row : Fin rowCount) =>
        output ++ (storage.toArray source).extract
          (row * sourceStride + sourceOffset)
          (row * sourceStride + sourceOffset + rowLength)) =
      (fun output (row : Fin rowCount) =>
        output ++ Array.ofFn fun column : Fin rowLength =>
          values (finProdFinEquiv (row, column))) := by
    funext output row
    apply congrArg (output ++ ·)
    apply Array.ext
    · rw [Array.size_extract,
        Nat.min_eq_left (by
          rw [storage.toArray_size]
          exact hRanges row),
        Array.size_ofFn]
      omega
    · intro column hColumnLeft hColumnRight
      simp only [Array.getElem_extract, Array.getElem_ofFn]
      have hBuffer :
          row * sourceStride + sourceOffset + column <
            storage.size source := by
        have hRange := hRanges row
        have hColumn : column < rowLength := by
          simpa only [Array.size_ofFn] using hColumnRight
        omega
      rw [storage.toArray_get source
        (row * sourceStride + sourceOffset + column) hBuffer]
      exact hValues row
        ⟨column, by simpa only [Array.size_ofFn] using hColumnRight⟩
  rw [hRows]
  exact fin_foldl_append_rows_eq_ofFn rowCount rowLength values

/-- The physical slice builder produces exactly the requested scalar count. -/
theorem bufferOfSlices_size
    {α : Type u} [storage : Storage α]
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (rowBound : USize) (hRowBound : rowBound.toNat = rowCount)
    (source : storage.Buffer) (values : Fin (rowCount * rowLength) → α)
    (hRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤ storage.size source)
    (hValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        storage.get source
            (row * sourceStride + sourceOffset + column) (by
              have hRange := hRanges row
              have hColumn := column.isLt
              omega) =
          values (finProdFinEquiv (row, column))) :
    storage.size
        (bufferOfSlices rowCount rowLength sourceStride sourceOffset
          rowBound hRowBound source) =
      rowCount * rowLength := by
  rw [← storage.toArray_size,
    bufferOfSlices_toArray rowCount rowLength sourceStride
      sourceOffset rowBound hRowBound source values hRanges hValues,
    Array.size_ofFn]

/--
Build a shaped tensor by copying a fixed-width source slice for each row.

The shape equality and row certificates erase, leaving only the source array,
four static index constants, and the native outer loop.
-/
@[inline] def tensorOfSlices
    {α : Type u} [storage : Storage α]
    {shape sourceShape : Shape}
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (hShapeSize : rowCount * rowLength = Shape.size shape)
    (rowBound : USize) (hRowBound : rowBound.toNat = rowCount)
    (source : Tensor α sourceShape)
    (values : Fin (Shape.size shape) → α)
    (hRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤
          Shape.size sourceShape)
    (hValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        source.getFlat
            ⟨row * sourceStride + sourceOffset + column, by
              have hRange := hRanges row
              have hColumn := column.isLt
              omega⟩ =
          values (Fin.cast hShapeSize (finProdFinEquiv (row, column)))) :
    Tensor α shape :=
  let rectangularValues : Fin (rowCount * rowLength) → α :=
    fun index => values (Fin.cast hShapeSize index)
  let hBufferRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤
          storage.size source.buffer :=
    fun row => by
      rw [source.size_eq]
      exact hRanges row
  let hBufferValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        storage.get source.buffer
            (row * sourceStride + sourceOffset + column) (by
          have hRange := hBufferRanges row
          have hColumn := column.isLt
          omega) =
        rectangularValues (finProdFinEquiv (row, column)) :=
    fun row column => by
      exact hValues row column
  Tensor.mk
    (bufferOfSlices rowCount rowLength sourceStride sourceOffset
      rowBound hRowBound source.buffer)
    (by
      rw [bufferOfSlices_size rowCount rowLength sourceStride
        sourceOffset rowBound hRowBound source.buffer rectangularValues
        hBufferRanges]
      · exact hShapeSize
      · exact hBufferValues)

/--
The native tensor slice builder equals its ordinary finite-function tensor.
-/
theorem tensorOfSlices_eq_ofFlatFn
    {α : Type u} [storage : Storage α]
    {shape sourceShape : Shape}
    (rowCount rowLength sourceStride sourceOffset : Nat)
    (hShapeSize : rowCount * rowLength = Shape.size shape)
    (rowBound : USize) (hRowBound : rowBound.toNat = rowCount)
    (source : Tensor α sourceShape)
    (values : Fin (Shape.size shape) → α)
    (hRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤
          Shape.size sourceShape)
    (hValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        source.getFlat
            ⟨row * sourceStride + sourceOffset + column, by
              have hRange := hRanges row
              have hColumn := column.isLt
              omega⟩ =
          values (Fin.cast hShapeSize (finProdFinEquiv (row, column)))) :
    tensorOfSlices rowCount rowLength sourceStride sourceOffset
        hShapeSize rowBound hRowBound source values hRanges hValues =
      Tensor.ofFlatFn values := by
  apply Tensor.mk_eq_ofFlatFn values
  let rectangularValues : Fin (rowCount * rowLength) → α :=
    fun index => values (Fin.cast hShapeSize index)
  let hBufferRanges :
      ∀ row : Fin rowCount,
        row * sourceStride + sourceOffset + rowLength ≤
          storage.size source.buffer :=
    fun row => by
      rw [source.size_eq]
      exact hRanges row
  let hBufferValues :
      ∀ (row : Fin rowCount) (column : Fin rowLength),
        storage.get source.buffer
            (row * sourceStride + sourceOffset + column) (by
          have hRange := hBufferRanges row
          have hColumn := column.isLt
          omega) =
        rectangularValues (finProdFinEquiv (row, column)) :=
    fun row column => by
      exact hValues row column
  rw [bufferOfSlices_toArray rowCount rowLength sourceStride
    sourceOffset rowBound hRowBound source.buffer rectangularValues
    hBufferRanges hBufferValues]
  apply Array.ext
  · simpa only [Array.size_ofFn] using hShapeSize
  · intro index hRectangular hShape
    simp only [Array.getElem_ofFn, rectangularValues]
    apply congrArg values
    apply Fin.ext
    rfl

end TorchLean.Native

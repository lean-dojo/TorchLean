/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.Format
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.TensorPack
public import TorchLean.NN.Checkpoint.Encoding
import TorchLean.Tensor.Rep.Traversal.Sequence

/-!
# Model State IO

A state checkpoint holds the complete shape-indexed state of a TorchLean model: its trainable
parameters and its persistent buffers. Optimizer state has a separate format.

`Checkpoint.Encoding` gives each scalar type a format tag and maps every value to one word of a
fixed bit width. All scalar types share one versioned binary container:

1. the magic `TLSTATE` and the format version of `stateFormat`,
2. the scalar format tag, as its UTF-8 byte length followed by those bytes,
3. the number of state tensors, and
4. for each tensor, its rank, dimensions, and element count, then its row-major scalar words, each
   in `(width + 7) / 8` little-endian bytes.

Counts, dimensions, and lengths are unsigned 64-bit little-endian fields. The container is exact
for every exported scalar encoding, including subnormals and configured NaN payloads, and does not
depend on the locale. The writer and the reader stream one tensor record at a time. Loading checks
the format tag, the tensor count, every shape and element count, every scalar word, and the end of
the file before it returns a state pack.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean
namespace Checkpoint

/-- Versioned header of model state checkpoints. -/
def stateFormat : Format where
  name := "TorchLean state checkpoint"
  magic := "TLSTATE".toUTF8
  version := 1

/-- Write the shape fields of a tensor record: its rank, its dimensions and its element count. -/
def writeShape (handle : IO.FS.Handle) (shape : Shape) : IO Unit := do
  let dims : List Nat := shape
  writeNat64 "StateIO" handle dims.length
  for dim in dims do
    writeNat64 "StateIO" handle dim
  writeNat64 "StateIO" handle (Shape.size shape)

/--
Read the shape fields of a tensor record and fail unless its rank, dimensions and element count
match `expected`.
-/
def readShape (handle : IO.FS.Handle) (expected : Shape) : IO Unit := do
  let rank ← readNat64 "StateIO" handle
  -- The destination fixes the rank, so a wrong rank fails before any dimension is read.
  if rank != expected.rank then
    throw <| IO.userError
      s!"StateIO: checkpoint rank mismatch (file={rank}, expected={expected.rank})"
  let mut reversedDims := []
  for _ in [0:rank] do
    reversedDims := (← readNat64 "StateIO" handle) :: reversedDims
  let dims := reversedDims.reverse
  let count ← readNat64 "StateIO" handle
  if dims != expected then
    throw <| IO.userError
      s!"StateIO: checkpoint shape mismatch (file={dims}, expected={expected})"
  if count != Shape.size expected then
    throw <| IO.userError <|
      s!"StateIO: checkpoint element count mismatch for {expected} "
        ++ s!"(file={count}, expected={Shape.size expected})"

section Tensors

variable {α : Type} [Storage α] [Checkpoint.Encoding α]

/-- Append the word of `value` to `out` in `(width + 7) / 8` little-endian bytes, or fail when it
does not fit in the encoding's width. -/
def pushScalar (out : ByteArray) (value : α) : Except String ByteArray :=
  let width := Checkpoint.Encoding.width (α := α)
  let word := Checkpoint.Encoding.encode value
  if word < 2 ^ width then .ok (Bytes.pushWordLE out ((width + 7) / 8) word)
  else .error s!"StateIO: encoded scalar does not fit in {width} bits"

/-- The row-major scalar words of a tensor, each in `(width + 7) / 8` little-endian bytes, encoded
and checked once each into one array of their size. An encoded word that does not fit in the
encoding's width is an error. `tensorOfBytes` reads the bytes back (`tensorOfBytes_tensorBytes`). -/
def tensorBytes {shape : Shape} (tensor : Tensor α shape) : Except String ByteArray :=
  (Tensor.to tensor (Array α)).foldlM pushScalar
    (ByteArray.emptyWithCapacity
      (Shape.size shape * ((Checkpoint.Encoding.width (α := α) + 7) / 8)))

omit [Storage α] in
/-- Pushing the scalars one by one succeeds exactly when every word fits, and then appends their
words (`Bytes.pushWords`). -/
theorem foldlM_pushScalar (values : List α) (out : ByteArray) :
    values.foldlM pushScalar out =
      if values.all fun value =>
          Checkpoint.Encoding.encode value < 2 ^ Checkpoint.Encoding.width (α := α) then
        .ok (values.foldl (fun b x => Bytes.pushWordLE b
          ((Checkpoint.Encoding.width (α := α) + 7) / 8) (Checkpoint.Encoding.encode x)) out)
      else .error s!"StateIO: encoded scalar does not fit in {Checkpoint.Encoding.width (α := α)} \
        bits" := by
  induction values generalizing out with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.foldlM_cons, List.all_cons, List.foldl_cons, pushScalar]
    by_cases hx : Checkpoint.Encoding.encode x < 2 ^ Checkpoint.Encoding.width (α := α)
    · simp only [hx, ↓reduceIte, decide_true, Bool.true_and]
      exact ih _
    · simp only [hx, ↓reduceIte, decide_false, Bool.false_and, Bool.false_eq_true]
      rfl

/-- `tensorBytes` checks that every word fits, then appends the words (`Bytes.pushWords`). -/
theorem tensorBytes_eq {shape : Shape} (tensor : Tensor α shape) :
    tensorBytes tensor =
      if (Tensor.to tensor (Array α)).all fun value =>
          Checkpoint.Encoding.encode value < 2 ^ Checkpoint.Encoding.width (α := α) then
        .ok (Bytes.pushWords .empty ((Checkpoint.Encoding.width (α := α) + 7) / 8)
          Checkpoint.Encoding.encode (Tensor.to tensor (Array α)))
      else .error s!"StateIO: encoded scalar does not fit in {Checkpoint.Encoding.width (α := α)} \
        bits" := by
  rw [tensorBytes, ← Array.foldlM_toList, foldlM_pushScalar, Array.all_toList, Bytes.pushWords,
    ← Array.foldl_toList]
  rfl

/-- The tensor of shape `shape` whose row-major scalar words are `bytes`, as `tensorBytes` writes
them. Another number of bytes and a malformed word are errors. -/
def tensorOfBytes (shape : Shape) (bytes : ByteArray) : Except String (Tensor α shape) := do
  let count := (Checkpoint.Encoding.width (α := α) + 7) / 8
  unless bytes.size == Shape.size shape * count do
    throw s!"StateIO: a tensor of shape {shape} takes {Shape.size shape * count} bytes, \
      found {bytes.size}"
  Tensor.generateFlatM shape fun index =>
    Checkpoint.Encoding.decode (Bytes.wordFromLE bytes (count * index.val) count)

omit [Checkpoint.Encoding α] in
/-- `generateFlatM` builds `tensor` from reads that return its elements in row-major order. -/
theorem generateFlatM_ok {shape : Shape} (tensor : Tensor α shape)
    (f : Fin shape.size → Except String α)
    (hf : ∀ index : Fin (Shape.size shape), f index = .ok (Tensor.getFlat tensor index)) :
    Tensor.generateFlatM shape f = .ok tensor :=
  calc Tensor.generateFlatM shape f
      = Tensor.generateFlatM shape (pure ∘ Tensor.getFlat tensor) :=
        congrArg (Tensor.generateFlatM shape) (funext hf)
    _ = .ok tensor := by
        unfold Tensor.generateFlatM
        rw [Tensor.sequenceFinM_pure]
        exact congrArg Except.ok (Tensor.ofFlatFn_getFlat tensor)

/-- `tensorOfBytes` reads back the bytes of `tensorBytes` when every word decodes to the scalar it
encodes. -/
theorem tensorOfBytes_tensorBytes
    (hword : ∀ x : α, Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) =
      (.ok x : Except String α))
    {shape : Shape} {tensor : Tensor α shape} {bytes : ByteArray}
    (h : tensorBytes tensor = .ok bytes) : tensorOfBytes shape bytes = .ok tensor := by
  rw [tensorBytes_eq] at h
  split at h
  · next hall =>
    cases h
    have hsize := tensor.toArray_size
    unfold tensorOfBytes
    simp only [Tensor.to_array_eq_toArray, Bytes.size_pushWords, ByteArray.size_empty,
      Nat.zero_add, hsize, Nat.mul_comm, beq_self_eq_true, ↓reduceIte]
    refine generateFlatM_ok tensor _ fun index => ?_
    have hi : index.val < tensor.toArray.size := by rw [hsize]; exact index.isLt
    have hw := Bytes.wordFromLE_pushWords ByteArray.empty
      ((Checkpoint.Encoding.width (α := α) + 7) / 8) Checkpoint.Encoding.encode tensor.toArray hi
    simp only [ByteArray.size_empty, Nat.zero_add] at hw
    rw [Nat.mul_comm] at hw
    rw [hw]
    have hlt := (Array.all_eq_true.mp hall) index.val hi
    simp only [Tensor.to_array_eq_toArray, decide_eq_true_eq] at hlt
    rw [Nat.mod_eq_of_lt (lt_of_lt_of_le hlt ?_), hword, Tensor.toArray_getFlat]
    calc 2 ^ Checkpoint.Encoding.width (α := α)
        ≤ 2 ^ (8 * ((Checkpoint.Encoding.width (α := α) + 7) / 8)) :=
          Nat.pow_le_pow_right (by decide) (by omega)
      _ = 256 ^ ((Checkpoint.Encoding.width (α := α) + 7) / 8) := by rw [Nat.pow_mul]
  · cases h

/-- Write one tensor record: its shape fields, then its row-major scalar words (`tensorBytes`). -/
def writeTensor (handle : IO.FS.Handle) (shape : Shape) (tensor : Tensor α shape) :
    IO Unit := do
  writeShape handle shape
  handle.write (← IO.ofExcept (tensorBytes tensor))

/-- Read one tensor record of the expected shape and decode its row-major scalar words. -/
def readTensor (handle : IO.FS.Handle) (shape : Shape) : IO (Tensor α shape) := do
  readShape handle shape
  let count := (Checkpoint.Encoding.width (α := α) + 7) / 8
  let bytes ← readExact "StateIO" handle (Shape.size shape * count)
  IO.ofExcept (tensorOfBytes shape bytes)

/-- The bytes of the tensors of a state pack (`tensorBytes`), in order. -/
def packBytes : {shapes : List Shape} → TensorPack α shapes → Except String (List ByteArray)
  | .nil, .nil => pure []
  | .cons _ _, .cons tensor tensors => do
    pure ((← tensorBytes tensor) :: (← packBytes tensors))

/-- The state pack of layout `shapes` whose tensors have the bytes `blobs`, one byte string per
tensor in order (`tensorOfBytes`). Another number of byte strings is an error. -/
def packOfBytes : (shapes : List Shape) → List ByteArray → Except String (TensorPack α shapes)
  | .nil, [] => pure .nil
  | .cons shape shapes, bytes :: rest => do
    pure (.cons (← tensorOfBytes shape bytes) (← packOfBytes shapes rest))
  | _, _ => throw "StateIO: the checkpoint holds another number of state tensors"

/-- Write the tensor records of a state pack in order. -/
def writeTensors (handle : IO.FS.Handle) :
    {shapes : List Shape} → TensorPack α shapes → IO Unit
  | .nil, .nil => pure ()
  | .cons shape _, .cons tensor tensors => do
      writeTensor handle shape tensor
      writeTensors handle tensors

/-- Read the tensor records of the expected state layout in order. -/
def readTensors (handle : IO.FS.Handle) :
    (shapes : List Shape) → IO (TensorPack α shapes)
  | .nil => pure .nil
  | .cons shape shapes => do
      let tensor ← readTensor handle shape
      pure (.cons tensor (← readTensors handle shapes))

/-- Write a state pack atomically, tagged with its scalar format. -/
def writeStateBits (path : System.FilePath) {ss : List Shape}
    (state : TensorPack α ss) : IO Unit :=
  writeAtomically path fun handle => do
    writeFormat stateFormat handle
    let tag := (Checkpoint.Encoding.format (α := α)).toUTF8
    writeNat64 "StateIO" handle tag.size
    handle.write tag
    writeNat64 "StateIO" handle ss.length
    writeTensors handle state

/--
Read a state pack of layout `ss` from `path`. Loading fails on a wrong header or format tag, a
different tensor count, a shape or element-count mismatch, a malformed scalar word, a truncated
payload or trailing bytes.
-/
def readStateBits (path : System.FilePath) {ss : List Shape} :
    IO (TensorPack α ss) :=
  IO.FS.withFile path IO.FS.Mode.read fun handle => do
    readFormat stateFormat handle
    let tag := Checkpoint.Encoding.format (α := α)
    let length ← readNat64 "StateIO" handle
    -- Read at most 1024 bytes past the expected tag length, so a corrupt length field cannot force
    -- a large allocation.
    let stored ← readExact "StateIO" handle
      (min length (tag.utf8ByteSize + 1024))
    unless length == tag.utf8ByteSize && stored == tag.toUTF8 do
      let shown := match String.fromUTF8? stored with
        | some text => text.quote
        | none => s!"<{stored.size} bytes>"
      throw <| IO.userError s!"StateIO: unsupported format {shown} (expected {tag.quote})"
    let tensorCount ← readNat64 "StateIO" handle
    if tensorCount != ss.length then
      throw <| IO.userError <|
        s!"StateIO: checkpoint state-tensor count mismatch "
          ++ s!"(file={tensorCount}, expected={ss.length})"
    let state ← readTensors (α := α) handle ss
    if (← handle.read 1).size != 0 then
      throw <| IO.userError "StateIO: trailing bytes after final state tensor"
    pure state

end Tensors

end Checkpoint
end TorchLean

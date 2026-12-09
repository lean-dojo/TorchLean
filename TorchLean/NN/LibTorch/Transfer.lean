/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Tape
public import TorchLean.NN.TensorTransfer
public import TorchLean.Tensor.SomeTensor

/-!
# CUDA Tensor Storage Bridge

Adapt the public `TensorTransfer` capability to the dtype-carrying row-major buffers owned by the
eager CUDA tape. Both directions follow `TensorTransfer.bufferPlan`: a scalar with a binary
configured encoding travels as its packed words, and every other scalar travels as `Float` values
converted to its native dtype or to a native dtype the upload requests. A frozen input of a CUDA
entry is a host `Float` tensor, read with `TensorTransfer.readFloatTensor`.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean

namespace TensorTransfer

/-- Upload a tensor with its shape into the buffer `bufferPlan α dtype?` selects, packed
configured words or `Float` values in a native dtype. `dtype?` requests another native dtype, such
as the compute dtype of a mixed-precision session, and each value then rounds once to it. A request
the scalar cannot honor fails before any data moves. -/
def toSomeBuffer {α : Type} [Storage α] [TensorTransfer α] {s : Shape}
    (tensor : Tensor α s) (dtype? : Option LibTorch.DType := none) :
    IO LibTorch.SomeBuffer := do
  let buffer ← match ← IO.ofExcept (bufferPlan α dtype?) with
    | .encoded scalar format =>
        LibTorch.Buffer.ofEncodedIO (scalar.pack tensor) format scalar.precision.bytes.toUInt64
    | .native dtype =>
        let values ← match TensorTransfer.toFloatArray? (α := α) with
          | some flatten => pure (flatten tensor)
          | none => pure ((← TensorTransfer.toFloatTensor tensor).to FloatArray)
        LibTorch.Buffer.ofFloatArrayIO values dtype
  pure { shape := s, buffer := buffer }

/-- Download a buffer as a tensor of shape `s`, checking its format or dtype and its length. A
native buffer may hold a narrower dtype that embeds in the scalar's, as a mixed-precision tape
does; its values then convert exactly. -/
def ofBuffer {α : Type} [Storage α] [TensorTransfer α] {s : Shape}
    (buffer : LibTorch.Buffer) : IO (Tensor α s) := do
  match ← IO.ofExcept (bufferPlan α) with
  | .encoded scalar format =>
      unless LibTorch.Buffer.format? buffer == some format do
        throw <| IO.userError "torch: buffer format does not match the requested scalar"
      IO.ofExcept <| scalar.unpack s (← LibTorch.Buffer.toEncodedIO buffer)
  | .native dtype =>
      unless (LibTorch.Buffer.dtype buffer).isExactlyRepresentableIn dtype do
        throw <| IO.userError "torch: native buffer dtype does not match the requested scalar"
      let values := LibTorch.Buffer.toFloatArray buffer
      match (Tensor.from values).reshape? s with
      | some tensor =>
          TensorTransfer.ofFloatTensor tensor
      | none =>
          throw <| IO.userError <|
            s!"torch: cuda: bad buffer length (expected {Shape.size s}, " ++
              s!"got {values.size})"

/-- Download a shape-erased buffer through the scalar type's runtime transfer representation. -/
def ofSomeBuffer {α : Type} [Storage α] [TensorTransfer α]
    (stored : LibTorch.SomeBuffer) : IO (SomeTensor α) := do
  pure <| SomeTensor.ofTensor (← ofBuffer (α := α) (s := stored.shape) stored.buffer)

end TensorTransfer
end TorchLean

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
the scalar cannot honor fails before any data moves. With `constant := true` the native values go
through the device cache of constants (`Buffer.ofConstantIO`), so a constant that a program makes
again and again is uploaded once while its entry stays cached; the buffer's values are the same
either way in the default floating-point environment. Any other upload of a scalar stored as boxed
binary32 values (`binary32Array?`) reads those boxes directly (`Buffer.ofBinary32ArrayIO`), without
an intermediate `FloatArray`. -/
def toSomeBuffer {α : Type} [Storage α] [TensorTransfer α] {s : Shape}
    (tensor : Tensor α s) (dtype? : Option LibTorch.DType := none) (constant : Bool := false) :
    IO LibTorch.SomeBuffer := do
  let buffer ← match ← IO.ofExcept (bufferPlan α dtype?) with
    | .encoded scalar format =>
        LibTorch.Buffer.ofEncodedIO (scalar.pack tensor) format scalar.precision.bytes.toUInt64
    | .native dtype =>
        match TensorTransfer.binary32Array? (α := α), constant with
        | some boxed, false => LibTorch.Buffer.ofBinary32ArrayIO (boxed tensor) dtype
        | _, _ =>
          let values ← match TensorTransfer.toFloatArray? (α := α) with
            | some flatten => pure (flatten tensor)
            | none => pure ((← TensorTransfer.toFloatTensor tensor).to FloatArray)
          if constant then LibTorch.Buffer.ofConstantIO values dtype
          else LibTorch.Buffer.ofFloatArrayIO values dtype
  pure { shape := s, buffer := buffer }

/-- Upload binary64 values as a tensor of `α`: the buffer of `toSomeBuffer` of their conversion
(`ofFloatTensor`). For a scalar with `deferredInitial` and no dtype requested other than its own,
the values go to the device as they are (`Buffer.ofFloatArrayIO`), each rounded once to the
scalar's dtype, which `deferredInitial` states gives the same words in the default floating-point
environment (the upload rounds under `HostFloatMode`, the conversion in the caller's environment),
so no host tensor of `α` is made. Any other request, such as a mixed-precision compute dtype,
converts first. -/
def toSomeBufferOfBinary64 {α : Type} [Storage α] [TensorTransfer α] {s : Shape}
    (values : Tensor Float s) (dtype? : Option LibTorch.DType := none) :
    IO LibTorch.SomeBuffer := do
  match TensorTransfer.deferredInitial (α := α), ← IO.ofExcept (bufferPlan α dtype?) with
  | true, .native dtype =>
      if TensorTransfer.dtype? (α := α) == some dtype then
        return { shape := s, buffer := ← LibTorch.Buffer.ofFloatArrayIO values.buffer dtype }
      toSomeBuffer (← TensorTransfer.ofFloatTensor (α := α) values) dtype?
  | _, _ => toSomeBuffer (← TensorTransfer.ofFloatTensor (α := α) values) dtype?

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

/-- Download a CUDA tape value at port `p`, checking its shape: a scalar port's tensor
(`ofBuffer`), and at a Boolean port the buffer of `1` and `0` the comparisons and predicates write,
read as Booleans (every nonzero entry `true`). A value node at a Boolean port and a Boolean node at
a scalar port are errors (`SomeBuffer.bool`), as on the CPU tape. An index or integer port has no
device form on the CUDA tape (its buffers hold the floating-point formats only), so it is an
error. -/
def ofPortBuffer {α : Type} [Storage α] [TensorTransfer α] :
    (p : Port) → LibTorch.SomeBuffer → IO (p.Carrier α)
  | ⟨.value, s⟩, stored | ⟨.frozen, s⟩, stored | ⟨.detached, s⟩, stored => do
      atShape s stored
      if stored.bool then
        throw <| IO.userError "torch: cuda: a Boolean node where a value is expected"
      ofBuffer (α := α) (s := s) stored.buffer
  | ⟨.bool, s⟩, stored => do
      atShape s stored
      unless stored.bool do
        throw <| IO.userError "torch: cuda: a value node where Boolean data is expected"
      let values ← LibTorch.Buffer.toFloatArrayIO stored.buffer
      match (Tensor.from values).reshape? s with
      | some tensor => pure (Tensor.map (· != 0.0) tensor)
      | none => throw <| IO.userError <|
          s!"torch: cuda: bad mask length (expected {Shape.size s}, got {values.size})"
  | ⟨.index _, _⟩, _ | ⟨.integer _ _, _⟩, _ =>
      throw <| IO.userError "torch: cuda: index and integer data have no device form"
where
  /-- The value's shape is `s`. -/
  atShape (s : Shape) (stored : LibTorch.SomeBuffer) : IO Unit :=
    unless stored.shape = s do
      throw <| IO.userError <|
        s!"torch: cuda: a value of shape {stored.shape} where {s} is expected"

end TensorTransfer
end TorchLean

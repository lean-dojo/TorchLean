/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.IEEE754.Native
public import TorchLean.CUDA.LibTorch.DType
public import TorchLean.Tensor.Datatype
public import TorchLean.CUDA.Kernel.Scalar
public import TorchLean.Tensor.HalfPrecision
import all Init.Data.FloatArray.Basic

/-!
# Runtime Tensor Transfer

Backend-neutral conversion between executable tensors and the host `Float` representation used at
native runtime boundaries. `Float`, `Float32`, `Native.Half` and `Native.BFloat16` map to native
float64, float32, float16 and bfloat16 tensors; the three narrower formats get their conversions
and instances from one command, `native_transfer`. A scalar with a configured encoding
(`Kernel.Scalar`) moves as its packed words, and any other scalar stays on CPU.
`TensorTransfer.bufferPlan` chooses the buffer of a transfer before any data moves, and
`TensorTransfer.devicePlan?` the buffer on the GPU tape, which sessions, custom kernels and
recordings read to choose their tape (`Session.Config.tapeDevice`).
-/

@[expose] public section

namespace TorchLean

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/--
Conversion between an executable scalar type and the host `Float` representation used at native
runtime boundaries.

Native transfer and host inspection are separate operations. A scalar can let `readFloatTensor`
show every element as a `Float` while `toFloatTensor` rejects a native transfer, as the configured
binary32 instance does.
-/
class TensorTransfer (α : Type) [Storage α] where
  /-- Native dtype, when this carrier can use the native tensor runtime. The default `none` keeps
  custom scalar types on CPU, so they are never narrowed through `Float`. Device availability is
  checked separately, and the dtype does not certify native arithmetic. -/
  dtype? : Option LibTorch.DType := none
  /-- Lossless configured encoding for custom arithmetic on the tape. A byte encoding alone does not
  make a scalar usable by native tensor kernels or optimizers. -/
  encoding? : Option (Kernel.Scalar α) := none
  /-- Encode a tensor in the host representation used by native runtimes. -/
  toFloatTensor : {s : Shape} → Tensor α s → IO (Tensor Float s)
  /-- Decode a tensor received from a native runtime without changing its shape. -/
  ofFloatTensor : {s : Shape} → Tensor Float s → IO (Tensor α s)
  /-- Convert one scalar to the host representation used by native runtimes. -/
  toFloat : α → IO Float
  /-- Read a tensor as host `Float` values, at every shape alike and separate from native
  transfer: for inspection and for the frozen inputs of CUDA entries. The configured instance
  reads exactly, NaN payloads aside, where its format embeds in binary64, and throws otherwise. -/
  readFloatTensor : {s : Shape} → Tensor α s → IO (Tensor Float s) := toFloatTensor
  /-- Row-major `Float` values for a native upload, produced in one pass over the storage. The
  default leaves the upload to `toFloatTensor` followed by flattening, which builds an
  intermediate `Float` tensor first. -/
  toFloatArray? : Option ({s : Shape} → Tensor α s → FloatArray) := none
  /-- The binary32 values of a tensor as an `Array Float32` in row-major order, for a scalar whose
  storage is that array: a native upload then reads the boxed values directly
  (`LibTorch.Buffer.ofBinary32ArrayIO`), without the `FloatArray` of `toFloatArray?`. Its widened
  values must be those of `toFloatArray?`. Only the stock binary32 instance sets it. -/
  binary32Array? : Option ({s : Shape} → Tensor α s → Array Float32) := none
  /-- Whether a CUDA run may keep binary64 values unconverted until they are uploaded, a
  parameter's initial values (`Param.Residency.source`) and the value inputs of a step
  (`TensorTransfer.toSomeBufferOfBinary64`): `ofFloatTensor` rounds every entry with the scalar's
  `FromFloat.ofFloat` to nearest, and uploading binary64 values to `dtype?` stores the words of
  uploading their conversion, in the default floating-point environment. Only the stock binary32
  and binary64 instances set it; the second half is tested (`TorchLeanTest.CUDA.Initialization`,
  `TorchLeanTest.CUDA.Replay`), not proved. -/
  deferredInitial : Bool := false

/-- The device buffer that holds a tensor of `α`. -/
inductive BufferPlan (α : Type) where
  /-- The packed words of a configured binary format, copied without conversion. -/
  | encoded (scalar : Kernel.Scalar α) (format : FloatFormat)
  /-- `Float` values, each rounded once to a native dtype. -/
  | native (dtype : LibTorch.DType)

/-- The dtype of the buffer, `encoded` for configured words. -/
def BufferPlan.dtype {α : Type} : BufferPlan α → LibTorch.DType
  | .encoded .. => .encoded
  | .native dtype => dtype

/-- The configured format of the buffer, if it holds packed words. -/
def BufferPlan.format? {α : Type} : BufferPlan α → Option FloatFormat
  | .encoded _ format => some format
  | .native _ => none

/--
The buffer that holds a tensor of `α` when a transfer requests the dtype `dtype?`, chosen before
any data moves. Without a request the transfer is lossless: a scalar with a configured binary
encoding keeps its packed words, and a scalar with a native dtype uses it. A request for another
native dtype rounds each value of a native scalar once to it, as the compute dtype of a
mixed-precision session does. A request that would convert configured words, a request for
configured words of a scalar without them, and every transfer of a scalar with neither
representation are rejected.
-/
def TensorTransfer.bufferPlan (α : Type) [Storage α] [TensorTransfer α]
    (dtype? : Option LibTorch.DType := none) : Except String (BufferPlan α) :=
  let native : Except String (BufferPlan α) :=
    match TensorTransfer.dtype? (α := α), dtype? with
    | none, _ | some .encoded, _ =>
        .error "torch: this scalar has no native tensor representation; run it on CPU"
    | some _, some .encoded =>
        .error "torch: this scalar has no configured words to store as `encoded`"
    | some source, request => .ok (.native (request.getD source))
  match TensorTransfer.encoding? (α := α) with
  | some scalar => match scalar.precision, dtype? with
    | .binary format, none | .binary format, some .encoded => .ok (.encoded scalar format)
    | .binary _, some dtype =>
        .error s!"torch: configured words move without conversion; the dtype {repr dtype} \
          requested for them is refused"
    | .native _, _ => native
  | none => native

/--
The buffer that holds a tensor of `α` on the GPU tape, or `none` when `α` stays on the CPU: the
lossless `bufferPlan`, kept for packed words only when the device supports their format
(`Kernel.ScalarFormat.isSupportedOnGPU`). Device availability is checked separately, and a plan does
not certify native arithmetic: native kernels and optimizers do not read configured words.
-/
def TensorTransfer.devicePlan? (α : Type) [Storage α] [TensorTransfer α] :
    Option (BufferPlan α) :=
  match bufferPlan α with
  | .ok (.encoded scalar format) =>
      if scalar.precision.isSupportedOnGPU then some (.encoded scalar format) else none
  | .ok plan => some plan
  | .error _ => none

/-- The dtype of the GPU tape's buffers of `α` (`devicePlan?`): its native dtype, or `encoded` for
configured words. A carrier without a device plan must stay on CPU. -/
def TensorTransfer.dtype {α : Type} [Storage α] [TensorTransfer α] :
    IO LibTorch.DType :=
  match devicePlan? α with
  | some plan => pure plan.dtype
  | none => throw <| IO.userError
      "torch: this scalar has no native tensor representation; run it on CPU"

/-- `Float` retains binary64 on the native tape, without an intermediate binary32 conversion. -/
instance (priority := 1000) : TensorTransfer Float where
  dtype? := some .float64
  toFloatTensor := fun tensor => pure tensor
  ofFloatTensor := fun tensor => pure tensor
  toFloat := pure
  -- A `Float` tensor is stored as a row-major `FloatArray` already.
  toFloatArray? := some fun tensor => tensor.buffer
  deferredInitial := true

/-- Every binary64 entry of `values` rounded once to binary32 with `Float.toFloat32`, ties to even.
Compiled code runs the C loop `torchlean_float32_array_of_float_array`
(`csrc/cpu/torchlean_tensor.c`), which rounds each entry with the C conversion that Lean's runtime
uses for `Float.toFloat32` and boxes it into a new array of the final size, without a closure call
or a reallocation per entry. -/
@[extern "torchlean_float32_array_of_float_array"]
def TensorTransfer.float32Array (values : @& FloatArray) : Array Float32 :=
  values.data.map Float.toFloat32

/-- The rounded array has one entry for every entry of `values`. -/
theorem TensorTransfer.size_float32Array (values : FloatArray) :
    (TensorTransfer.float32Array values).size = values.size := by
  rw [TensorTransfer.float32Array, Array.size_map]
  cases values
  rfl

/-- Every binary32 entry of `values` widened exactly to binary64 with `Float32.toFloat`, in order.
Compiled code runs the C loop `torchlean_float_array_of_float32_array`
(`csrc/cpu/torchlean_tensor.c`), which widens each entry with the C conversion that Lean's runtime
uses for `Float32.toFloat` into a `FloatArray` of the final size, without a push per entry. -/
@[extern "torchlean_float_array_of_float32_array"]
def TensorTransfer.float32Values (values : @& Array Float32) : FloatArray :=
  values.foldl (fun output value => output.push value.toFloat)
    (FloatArray.emptyWithCapacity values.size)

/--
`native_transfer τ dtype rnd widen flat boxed ofName toName flatName deferred` declares, for a
scalar `τ` that the native dtype `dtype` holds exactly, three conversions and an instance: `ofName`
rounds every binary64 entry of a tensor once to `τ` with `rnd`, `toName` widens every entry exactly
with `widen`, `flatName` lists the widened entries in row-major order, read once from the
storage by `flat`, and `TensorTransfer τ` uses them. `boxed` is `TensorTransfer.binary32Array?`
and `deferred` is `TensorTransfer.deferredInitial`.

The conversions are top-level definitions with both scalar types fixed, which the compiler turns
into one loop over the two storages. The same map written inside an instance, or in code generic
in the scalar, compiles to calls of the conversion and the storage operations through closures
for every entry (read in the generated C; the cost was not measured).
-/
local macro "native_transfer " τ:term:max dtype:term:max rnd:term:max widen:term:max
    flat:term:max boxed:term:max ofName:ident toName:ident flatName:ident deferred:term:max :
    command =>
  `(/-- Round every binary64 entry once to this native scalar, ties to even; values downloaded from
    a buffer of its dtype are values of the scalar already, so for them the rounding is exact. -/
    def $ofName {s : Shape} (tensor : Tensor Float s) : Tensor $τ s :=
      $rnd tensor
    /-- Widen every entry of this native scalar to binary64, exactly. -/
    def $toName {s : Shape} (tensor : Tensor $τ s) : Tensor Float s :=
      Tensor.map $widen tensor
    /-- The widened entries in row-major order, read once from the storage. -/
    def $flatName {s : Shape} (tensor : Tensor $τ s) : FloatArray :=
      $flat tensor.buffer
    /-- Native transfers of this scalar use ATen buffers of its dtype. Every value that is not a
    NaN crosses with its bits, and a NaN crosses as a NaN. -/
    instance (priority := 1000) : TensorTransfer $τ where
      dtype? := some $dtype
      toFloatTensor := fun tensor => pure ($toName tensor)
      ofFloatTensor := fun tensor => pure ($ofName tensor)
      toFloat := fun x => pure ($widen x)
      toFloatArray? := some $flatName
      binary32Array? := $boxed
      deferredInitial := $deferred)

/-- The widened entries of a 16-bit scalar's storage in order, one push per entry. -/
local macro "widened_values " τ:term:max widen:term:max : term =>
  `(fun (values : Array $τ) => values.foldl (fun output value => output.push ($widen value))
      (FloatArray.emptyWithCapacity values.size))

-- Binary32 entries are boxed objects (`Storage Float32` is an `Array`), so the rounding and the
-- widening run as native loops (`TensorTransfer.float32Array`, `TensorTransfer.float32Values`);
-- the 16-bit scalars are not boxed and keep the map and the fold.
native_transfer Float32 .float32
  (fun {s : Shape} (tensor : Tensor Float s) => (⟨TensorTransfer.float32Array tensor.buffer,
    (TensorTransfer.size_float32Array tensor.buffer).trans tensor.size_eq⟩ : Tensor Float32 s))
  Float32.toFloat TensorTransfer.float32Values
  (some fun {s : Shape} (tensor : Tensor Float32 s) => (tensor.buffer : Array Float32))
  TensorTransfer.float32OfFloat TensorTransfer.floatOfFloat32 TensorTransfer.flattenFloat32 true
native_transfer Native.Half .float16 (Tensor.map Native.Half.ofFloat) Native.Half.toFloat
  (widened_values Native.Half Native.Half.toFloat) none
  TensorTransfer.halfOfFloat TensorTransfer.floatOfHalf TensorTransfer.flattenHalf false
native_transfer Native.BFloat16 .bfloat16 (Tensor.map Native.BFloat16.ofFloat)
  Native.BFloat16.toFloat (widened_values Native.BFloat16 Native.BFloat16.toFloat) none
  TensorTransfer.bfloat16OfFloat TensorTransfer.floatOfBFloat16 TensorTransfer.flattenBFloat16 false

/--
Host-side conversion for a scalar with a configured encoding (`Kernel.Scalar`), which `encoding?`
records. Transfer between configured words and native tensors throws in both directions.

`toFloat` and `readFloatTensor` read back through `ExecFloat.Binary.toFloat`, for a binary format
whose words have the format's width and whose values are binary64 values (`formatEmbedsIn`). The
cast into binary64 is then exact except for NaN payloads (`cast_exact_of_formatEmbedsIn`). Other
readback throws.
-/
instance (priority := 100) (α : Type) [Storage α] [Kernel.Scalar α] :
    TensorTransfer α :=
  -- One check of the format serves every element of a tensor.
  let read? : Option (α → Float) :=
    match Kernel.Scalar.precision (α := α) with
    | .binary format =>
        if h : Numeric.Word.width α = format.bitWidth then
          if formatEmbedsIn format .binary64 then
            some fun x => ExecFloat.Binary.toFloat (format := format) (plan := .wide)
              (ExecFloat.Binary.ofModel ⟨(Numeric.Word.toBits x).cast h⟩)
          else none
        else none
    | .native _ => none
  { encoding? := some inferInstance
    toFloatTensor := fun {_s} _ =>
      throw <| IO.userError "torch: configured words cannot be converted to a native tensor"
    ofFloatTensor := fun {_s} _ =>
      throw <| IO.userError "torch: native tensors cannot supply configured words"
    toFloat := fun x => match read? with
      | some read => pure (read x)
      | none => throw <| IO.userError "torch: inspect this scalar in its own format"
    readFloatTensor := fun tensor => match read? with
      | some read => pure (Tensor.map read tensor)
      | none => throw <| IO.userError "torch: inspect this scalar in its own format" }

/--
CPU-preserving fallback for scalar types without a native tensor representation.

Add a higher-priority `TensorTransfer α` instance when a scalar type has an honest host `Float`
encoding. CPU execution does not invoke these failing transfer operations.
-/
instance (priority := 10) (α : Type) [Storage α] : TensorTransfer α where
  toFloatTensor := fun {_s} _ =>
    throw <| IO.userError <|
      "torch: this scalar type cannot be converted to a native tensor; " ++
        "use Float for native execution or run this scalar on CPU"
  ofFloatTensor := fun {_s} _ =>
    throw <| IO.userError <|
      "torch: native tensors cannot be converted to this scalar type; " ++
        "use Float for native execution or run this scalar on CPU"
  toFloat := fun _ =>
    throw <| IO.userError <|
      "torch: this scalar type cannot be converted to a native scalar; " ++
        "use Float for native execution or run this scalar on CPU"

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.ConfiguredBinary
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Value.CoreProof
public import TorchLean.Tensor.Bytes
public import TorchLean.Tensor.Precision

/-!
# Exact scalar encodings for custom computations

A `Scalar` instance fixes a type's `ScalarFormat`, the arithmetic it uses on the device and a
lossless encoding into unsigned words, and it is checked against the format: the words are as wide
as the format (`Scalar.width_eq`), and decoding a word in the format (`ScalarFormat.decode`)
carries the arithmetic of the type to the arithmetic of the format (`Scalar.isHom_arithmetic`,
`ScalarFormat.arithmetic`), so an instance cannot give the device's operations another meaning.
Native floats run on hardware arithmetic. Configured binary values travel as complete interchange
words, and the device picks native operations or software arithmetic from the format, so wide
values are never narrowed through binary64. Support is per format (`ScalarFormat.isSupportedOnGPU`)
and per operation: the configured template has no fused multiply-add
(`ScalarFormat.supportsFma`), so it rejects `Expr.fma` rather than round twice.

`Scalar.packArray` and `Scalar.unpackWords` are the one codec of scalar words for the device:
`precision.bytes` little-endian bytes per word, which hold every word of the type
(`Scalar.width_le_bytes`) on the way in, and no word wider than the format on the way out.
`Scalar.pack` and `Scalar.unpack` apply them to tensors, and `Table.Of.runDevice` to arrays.

The round-trip law `TorchLean.Numeric.Word.ofBits_toBits` is about Lean values. Moving the bytes
and computing with them on the device is native code.
-/
@[expose] public section

namespace TorchLean.Kernel

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- Arithmetic from the type's own `+`, `-`, `*`, `/`, negation, `FMA.fma`, `==`, `<` and `≤`
and its `IndexCast` conversions, applied in the original evaluation order without algebraic
reassociation. -/
def Arithmetic.ofOps {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [FMA α]
    [BEq α] [LT α] [LE α] [DecidableLT α] [DecidableLE α] [IndexCast α] :
    Arithmetic α where
  binary
    | .add, x, y => x + y
    | .sub, x, y => x - y
    | .mul, x, y => x * y
    | .div, x, y => x / y
  neg := fun x => -x
  compare
    | .eq, x, y => x == y
    | .lt, x, y => x < y
    | .le, x, y => x ≤ y
  fma := FMA.fma
  toIndex := IndexCast.toIndex
  ofIndex := IndexCast.ofIndex

/-- The precision of a native kernel format. -/
def CUDA.Format.precision : CUDA.Format → Precision
  | .binary32 => .binary32
  | .binary64 => .binary64

/-- The arithmetic representation of a scalar type: a native CUDA format or a configured binary
format. It does not depend on the execution device. It is not the session's `TorchLean.Precision`,
which identifies one of four run formats independently of the arithmetic that implements it; this
one is the representation emitted CUDA code computes in, and its native formats are two of the
precisions (`CUDA.Format.precision`). -/
inductive ScalarFormat where
  /-- A native CUDA format, `float` or `double`. -/
  | native (format : Kernel.CUDA.Format)
  /-- A configured binary format, emitted by `emitBinary`. -/
  | binary (format : FloatFormat)

/-- The width of the words of a format. -/
def ScalarFormat.width : ScalarFormat → Nat
  | .native format => format.precision.format.bitWidth
  | .binary format => format.bitWidth

/-- The storage of scalars as the native runtime names it, for generated kernels and device tree
arenas alike: `0` for binary32, `1` for binary64 and `2` for the bytes of a configured binary
format. -/
def ScalarFormat.tag : ScalarFormat → UInt32
  | .native .binary32 => 0
  | .native .binary64 => 1
  | .binary _ => 2

/-- The configured binary format, and `none` for a native one. -/
def ScalarFormat.encoding : ScalarFormat → Option FloatFormat
  | .native _ => none
  | .binary format => some format

/-- The values of a format: `Float32`, `Float`, or the configured binary values `Model format`. -/
abbrev ScalarFormat.Value : ScalarFormat → Type
  | .native .binary32 => Float32
  | .native .binary64 => Float
  | .binary format => Model format

/-- The value of a word in a format. The bits above the format's width are dropped, and for `Float`
and `Float32` every NaN word gives Lean's one NaN. -/
def ScalarFormat.decode : (precision : ScalarFormat) → Nat → precision.Value
  | .native .binary32, n => Float32.ofBits n.toUInt32
  | .native .binary64, n => Float.ofBits n.toUInt64
  | .binary format, n => ⟨BitVec.ofNat format.bitWidth n⟩

/-- The index of a configured binary value: its exact value truncated toward zero and saturated to
the `UInt64` range, `0` at a NaN and below zero and `2^64 - 1` at a positive infinity, as
`Float32.toUInt64` converts. -/
def ScalarFormat.modelToIndex {format : FloatFormat} (m : Model format) : UInt64 :=
  match (Model.toDyadic? m).map (Model.roundDyadicToInt .towardZero) with
  | some n =>
      if n ≤ 0 then 0 else if n < 2 ^ 64 then n.toNat.toUInt64 else UInt64.ofNat (2 ^ 64 - 1)
  | none => if m.isNaN || m.signBit then 0 else UInt64.ofNat (2 ^ 64 - 1)

/-- The configured binary value of an index: the index rounded once to nearest even in the
format (the model's `NatCast`), with the format's overflow convention. -/
def ScalarFormat.modelOfIndex {format : FloatFormat} (i : UInt64) : Model format :=
  ((i.toNat : Nat) : Model format)

/-- The arithmetic that the device computes in a format: the operations of `Float32` and `Float`
for the native formats, and round-to-nearest-even `Model` arithmetic with IEEE comparisons and the
conversions `ScalarFormat.modelToIndex` and `ScalarFormat.modelOfIndex` for a configured binary
format. -/
def ScalarFormat.arithmetic : (precision : ScalarFormat) → Arithmetic precision.Value
  | .native .binary32 => Arithmetic.ofOps
  | .native .binary64 => Arithmetic.ofOps
  | .binary _ =>
    { binary
        | .add, x, y => Model.add x y
        | .sub, x, y => Model.sub x y
        | .mul, x, y => Model.mul x y
        | .div, x, y => Model.div x y
      neg := Model.neg
      compare
        | .eq, x, y => Model.compare x y == some .eq
        | .lt, x, y => Model.compare x y == some .lt
        | .le, x, y => match Model.compare x y with
          | some .lt | some .eq => true
          | none | some .gt => false
      fma := Model.Spec.fma
      toIndex := ScalarFormat.modelToIndex
      ofIndex := ScalarFormat.modelOfIndex }

/-- A scalar type of custom computations: its words, the format the device computes in and the
arithmetic of the type, which decoding its words in the format carries to the arithmetic of the
format. -/
class Scalar (α : Type) extends Numeric.Word α where
  /-- The arithmetic representation of the scalar type. -/
  precision : ScalarFormat
  /-- The words are as wide as the format. -/
  width_eq : width = precision.width
  /-- The arithmetic of the scalar type. -/
  arithmetic : Arithmetic α
  /-- Decoding the word of a value in the format carries `arithmetic` to the format's. -/
  isHom_arithmetic :
    arithmetic.IsHom precision.arithmetic fun x => precision.decode (toBits x).toNat
  /-- A word read back gives the value of the word in the format. -/
  decode_toBits_ofBits :
    ∀ b, precision.decode (toBits (ofBits b)).toNat = precision.decode b.toNat

/-- A `Float32` is the value of its word in binary32. -/
theorem ScalarFormat.decode_binary32_toBits (x : Float32) :
    (ScalarFormat.native .binary32).decode (Numeric.Word.toBits x).toNat = x := by
  show Float32.ofBits x.toBits.toBitVec.toNat.toUInt32 = x
  rw [UInt32.toNat_toBitVec, Nat.toUInt32, UInt32.ofNat_toNat]
  exact Numeric.Word.ofBits_toBits x

/-- A `Float` is the value of its word in binary64. -/
theorem ScalarFormat.decode_binary64_toBits (x : Float) :
    (ScalarFormat.native .binary64).decode (Numeric.Word.toBits x).toNat = x := by
  show Float.ofBits x.toBits.toBitVec.toNat.toUInt64 = x
  rw [UInt64.toNat_toBitVec, Nat.toUInt64, UInt64.ofNat_toNat]
  exact Numeric.Word.ofBits_toBits x

/-- `Float32` computes in native binary32 with its own operations. -/
instance instScalarFloat32 : Scalar Float32 where
  precision := .native .binary32
  width_eq := rfl
  arithmetic := Arithmetic.ofOps
  isHom_arithmetic := Arithmetic.isHom_of_eq_id ScalarFormat.decode_binary32_toBits
  decode_toBits_ofBits b := by
    rw [ScalarFormat.decode_binary32_toBits]
    show Float32.ofBits ⟨b⟩ = Float32.ofBits b.toNat.toUInt32
    rw [Nat.toUInt32, UInt32.ofNat, BitVec.ofNat_toNat]
    exact congrArg (Float32.ofBits ⟨·⟩) (BitVec.setWidth_eq (n := 32) b).symm

/-- `Float` computes in native binary64 with its own operations. -/
instance instScalarFloat : Scalar Float where
  precision := .native .binary64
  width_eq := rfl
  arithmetic := Arithmetic.ofOps
  isHom_arithmetic := Arithmetic.isHom_of_eq_id ScalarFormat.decode_binary64_toBits
  decode_toBits_ofBits b := by
    rw [ScalarFormat.decode_binary64_toBits]
    show Float.ofBits ⟨b⟩ = Float.ofBits b.toNat.toUInt64
    rw [Nat.toUInt64, UInt64.ofNat, BitVec.ofNat_toNat]
    exact congrArg (Float.ofBits ⟨·⟩) (BitVec.setWidth_eq (n := 64) b).symm

section Configured

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
  [ExecFloat.ModelCodec plan (Model format) code]

/-- A configured binary value is its `Model` value in its format. -/
theorem ScalarFormat.decode_binary_toBits (x : ExecFloat (Configured.Family format code plan)) :
    (ScalarFormat.binary format).decode (Numeric.Word.toBits x).toNat =
      ExecFloat.Binary.toModel x := by
  show (⟨BitVec.ofNat format.bitWidth (ExecFloat.Binary.toModel x).bits.toNat⟩ : Model format) = _
  rw [BitVec.ofNat_toNat, BitVec.setWidth_eq]

/-- The index of a configured binary value: the index of its `Model` value
(`ScalarFormat.modelToIndex`), which truncates the exact value toward zero
(`configuredToIndex_eq`). -/
def configuredToIndex (x : ExecFloat (Configured.Family format code plan)) : UInt64 :=
  ScalarFormat.modelToIndex (ExecFloat.Binary.toModel x)

/-- The index of a finite configured binary value is its exact value truncated toward zero
(`ExecFloat.Binary.toInt?`) and saturated to the `UInt64` range, and the index of a NaN or an
infinity is `0` at a NaN and below zero and `2^64 - 1` at a positive infinity. -/
theorem configuredToIndex_eq (x : ExecFloat (Configured.Family format code plan)) :
    configuredToIndex x = match ExecFloat.Binary.toInt? x with
      | some n =>
          if n ≤ 0 then 0 else if n < 2 ^ 64 then n.toNat.toUInt64 else UInt64.ofNat (2 ^ 64 - 1)
      | none =>
          let m := ExecFloat.Binary.toModel x
          if m.isNaN || m.signBit then 0 else UInt64.ofNat (2 ^ 64 - 1) :=
  rfl

/-- The configured binary value of an index: the value of `ScalarFormat.modelOfIndex`, the index
rounded once to nearest even in the format with the format's overflow convention. -/
def configuredOfIndex (i : UInt64) : ExecFloat (Configured.Family format code plan) :=
  ExecFloat.Binary.ofModel (ScalarFormat.modelOfIndex i)

/-- A configured binary format converts to and from indices by `configuredToIndex` and
`configuredOfIndex`. -/
instance instIndexCastConfigured : IndexCast (ExecFloat (Configured.Family format code plan)) where
  toIndex := configuredToIndex
  ofIndex := configuredOfIndex

/-- A configured binary format computes in that format with its own operations. -/
instance instScalarConfigured : Scalar (ExecFloat (Configured.Family format code plan)) where
  precision := .binary format
  width_eq := rfl
  arithmetic := Arithmetic.ofOps
  isHom_arithmetic := by
    simp only [ScalarFormat.decode_binary_toBits]
    constructor
    · intro op x y
      cases op
      · exact ExecFloat.Binary.toModel_hAdd x y
      · exact ExecFloat.Binary.toModel_hSub x y
      · exact ExecFloat.Binary.toModel_hMul x y
      · exact ExecFloat.Binary.toModel_hDiv x y
    · exact ExecFloat.Binary.toModel_neg
    · intro op x y
      cases op
      · rfl
      · exact Bool.decide_eq_true
      · exact Bool.decide_eq_true
    · exact TorchLean.ConfiguredBinary.toModel_fma
    · exact fun _ => rfl
    · exact fun _ => ExecFloat.Binary.toModel_ofModel _
  decode_toBits_ofBits b := by
    rw [ScalarFormat.decode_binary_toBits]
    show ExecFloat.Binary.toModel (ExecFloat.Binary.ofModel (plan := plan) (code := code) ⟨b⟩) =
      ⟨BitVec.ofNat format.bitWidth b.toNat⟩
    rw [ExecFloat.Binary.toModel_ofModel, BitVec.ofNat_toNat]
    exact congrArg (Model.mk (fmt := format)) (BitVec.setWidth_eq (n := format.bitWidth) b).symm

end Configured

/-- Bytes per complete value: the width rounded up to whole bytes, 4 for binary32 and 8 for
binary64. -/
def ScalarFormat.bytes (precision : ScalarFormat) : Nat :=
  (precision.width + 7) / 8

/-- The bytes of a value hold its word. -/
theorem Scalar.width_le_bytes {α : Type} (scalar : Scalar α) :
    scalar.width ≤ 8 * scalar.precision.bytes := by
  rw [scalar.width_eq, ScalarFormat.bytes]
  omega

/-- Whether custom GPU arithmetic supports the format: every native format, and configured binary
formats with at most 30 exponent bits and 4096 fraction bits. Only the format is inspected, so the
check says nothing about an available GPU or free memory, nor about the operations of a kernel
(`ScalarFormat.supportsFma`). -/
def ScalarFormat.isSupportedOnGPU : ScalarFormat → Bool
  | .native _ => true
  | .binary format => format.expWidth ≤ 30 && format.fracWidth ≤ 4096

/-- Whether the device computes the fused multiply-add of the format with one rounding: the native
formats do, and the configured template has none, so `emitBinary` rejects `Expr.fma` rather than
round twice. -/
def ScalarFormat.supportsFma : ScalarFormat → Bool
  | .native _ => true
  | .binary _ => false

/-- The words of `xs` in order, `precision.bytes` little-endian bytes each (`Bytes.pushWords`),
which hold whole words (`Scalar.width_le_bytes`). -/
def Scalar.packArray {α : Type} (scalar : Scalar α) (xs : Array α) : ByteArray :=
  Bytes.pushWords .empty scalar.precision.bytes (fun x => (scalar.toBits x).toNat) xs

/-- The reader of `count` scalars from `bytes`, `precision.bytes` little-endian bytes per word:
scalar `i` is the value of word `i`. It fails unless `bytes` holds exactly `count` words and every
word is below `2 ^ width`, so a word with a bit set above the format's width is rejected rather
than truncated by `ofNatBits`. -/
def Scalar.unpackWords {α : Type} (scalar : Scalar α) (count : Nat) (bytes : ByteArray) :
    Except String (Nat → α) := do
  let size := scalar.precision.bytes
  unless bytes.size == count * size do
    throw s!"expected {count * size} bytes, received {bytes.size}"
  let word (i : Nat) := Bytes.wordFromLE bytes (i * size) size
  for i in [:count] do
    unless word i < 2 ^ scalar.width do
      throw "a word is wider than the scalar format"
  return fun i => scalar.ofNatBits (word i)

/-- A tensor's scalar words in row-major order, as `Scalar.packArray` writes them. -/
def Scalar.pack {α : Type} [Storage α] {shape : Shape} (scalar : Scalar α)
    (tensor : Tensor α shape) : ByteArray :=
  scalar.packArray (Array.ofFn (Tensor.getFlat tensor))

/-- A tensor of `shape` from its row-major scalar words, as `Scalar.unpackWords` reads them. -/
def Scalar.unpack {α : Type} [Storage α] (scalar : Scalar α) (shape : Shape)
    (bytes : ByteArray) : Except String (Tensor α shape) :=
  ((fun read => Tensor.ofFlatFn fun index => read index.val) <$>
      scalar.unpackWords shape.size bytes).mapError
    ("custom computation: " ++ ·)

end TorchLean.Kernel

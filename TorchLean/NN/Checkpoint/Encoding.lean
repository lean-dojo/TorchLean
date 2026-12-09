/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Complex
public import TorchLean.Tensor.HalfPrecision
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import TorchLean.CUDA.Kernel.Scalar

/-!
# Scalar encodings for model checkpoints

`Checkpoint.Encoding` maps each scalar to one word of a fixed bit width and checks every word it
decodes, while the state container checks shapes, lengths and word widths. Native `Float` and
`Float32` values store the bits they export. Lean canonicalizes native NaNs, so their decoders
reject any NaN word that would not read back bit for bit. Configured binary formats preserve every
encoding, NaN payloads included. A Boolean is stored as `0` or `1`, and an integer of `width` bits
as its own word, under a tag that names its signedness. A complex value packs both coordinate words
into one word of twice the component width, and no value passes through a narrower native format.
-/

@[expose] public section

namespace TorchLean.Checkpoint

open FloatLib.Floats.Native (Half BFloat16)

/--
Checkpoint encoding of a scalar type: a versioned format tag, a word width, an encoder, and a
decoder that rejects malformed words.
-/
class Encoding (α : Type) where
  /-- Identifies the scalar format and schema. Different interpretations need different tags. -/
  format : String
  /-- Number of bits in one stored word. -/
  width : Nat
  /-- Encode one scalar as a word below `2 ^ width`, without changing its precision. -/
  encode : α → Nat
  /-- Decode one word, rejecting out-of-range or noncanonical payloads. -/
  decode : Nat → Except String α

namespace Encoding

/--
Accept `bits` as a `width`-bit storage word when `bits < 2 ^ width` and fail otherwise, so that no
out-of-range word wraps modulo the width.
-/
def checkedWord (width bits : Nat) : Except String Nat :=
  if bits < 2 ^ width then pure bits
  else throw s!"Checkpoint: scalar bits out of range for {width}-bit storage"

/-- The tag of a scalar representation. A configured binary format's tag names its exponent width,
fraction width, bias and exceptional-value encoding but not its storage plan, so two equal-width
formats with different interpretations cannot be confused on loading. -/
def tag : Kernel.ScalarFormat → String
  | .native .binary64 => "torchlean_state_bits_v1"
  | .native .binary32 => "torchlean_state_float32_bits_v1"
  | .binary format =>
    let encoding := match format.encoding with
      | .ieee => "ieee"
      | .finiteMaxNaN => "finite-max-nan"
      | .finiteUnsignedZero => "finite-unsigned-zero"
      | .finite => "finite"
    s!"torchlean_state_binary_{format.expWidth}_{format.fracWidth}_" ++
      s!"{format.exponentBias}_{encoding}_v1"

/-- The name of a scalar representation in decoding errors. -/
def valueName : Kernel.ScalarFormat → String
  | .native .binary64 => "native Float"
  | .native .binary32 => "native Float32"
  | .binary _ => "configured binary"

/-- A scalar of custom computations is stored as its word. A stored word must be the word of its
value, so a native NaN word that Lean would change is rejected. -/
instance {α : Type} [scalar : Kernel.Scalar α] : Encoding α where
  format := tag scalar.precision
  width := scalar.width
  encode value := (scalar.toBits value).toNat
  decode word := do
    let value := scalar.ofNatBits (← checkedWord scalar.width word)
    if (scalar.toBits value).toNat == word then pure value
    else throw s!"Checkpoint: noncanonical {valueName scalar.precision} NaN encoding"

/-- The checkpoint word of a scalar of custom computations decodes to that scalar, NaN payloads
included. -/
theorem decode_encode_scalar {β : Type} [Kernel.Scalar β] (x : β) :
    (Checkpoint.Encoding.decode (Checkpoint.Encoding.encode x) :
      Except String β) = .ok x := by
  have hlt : (Numeric.Word.toBits x).toNat < 2 ^ Numeric.Word.width β :=
    BitVec.isLt _
  simp [Checkpoint.Encoding.decode, Checkpoint.Encoding.encode,
    Checkpoint.Encoding.checkedWord, Numeric.Word.ofNatBits_eq,
    Numeric.Word.ofBits_toBits, hlt, bind, Except.bind, pure, Except.pure]

/-- The encoding of a scalar stored as one 16-bit interchange word, with format tag `format` and
name `name` in errors: `toBits` encodes, and the decoder rejects any word that `ofBits` and
`toBits` do not return unchanged, such as a NaN word other than the canonical one. The word of a
`Half` or `BFloat16` decodes to that value (`Half.ofBits_toBits`,
`BFloat16.ofBits_toBits`). -/
@[instance_reducible] def ofWord16 {α : Type} (format name : String) (toBits : α → UInt16)
    (ofBits : UInt16 → α) : Encoding α where
  format := format
  width := 16
  encode value := (toBits value).toNat
  decode word := do
    let bits ← checkedWord 16 word
    let value := ofBits bits.toUInt16
    if (toBits value).toNat == bits then pure value
    else throw s!"Checkpoint: noncanonical native {name} NaN encoding"

/-- Exact binary16 words; the canonical NaN word is `0x7E00`. -/
instance : Encoding Half :=
  ofWord16 "torchlean_state_float16_bits_v1" "binary16" Half.toBits Half.ofBits

/-- Exact bfloat16 words; the canonical NaN word is `0x7FC0`. -/
instance : Encoding BFloat16 :=
  ofWord16 "torchlean_state_bfloat16_bits_v1" "bfloat16" BFloat16.toBits
    BFloat16.ofBits

/-- The words of `width`-bit integers, `int8` to `int64` when `signed` and `uint8` to `uint64`
otherwise. An integer is stored as its `BitVec width`, which is its own word, the two's complement
word when it is signed, so the signedness is in the format tag alone. Every word below
`2 ^ width` decodes. -/
@[instance_reducible] def integer (signed : Bool) (width : Nat) : Encoding (BitVec width) where
  format := s!"torchlean_state_{if signed then "int" else "uint"}{width}_v1"
  width := width
  encode value := value.toNat
  decode word := do pure (BitVec.ofNat width (← checkedWord width word))

/-- The word of an integer decodes to that integer. -/
theorem decode_encode_integer (signed : Bool) {width : Nat} (x : BitVec width) :
    @decode _ (integer signed width) (@encode _ (integer signed width) x) = .ok x := by
  simp [decode, encode, checkedWord, x.isLt, bind, Except.bind, pure, Except.pure]

/-- Booleans as the words `0` and `1`, the byte values of PyTorch's `bool` tensors. -/
instance : Encoding Bool where
  format := "torchlean_state_bool_v1"
  width := 1
  encode value := value.toNat
  decode word := do pure ((← checkedWord 1 word) == 1)

/-- The word of a Boolean decodes to that Boolean. -/
theorem decode_encode_bool (x : Bool) :
    (decode (encode x) : Except String Bool) = .ok x := by
  cases x <;> rfl

/--
A complex scalar stores its real word in the low half and its imaginary word in the high half,
each in the component encoding.
-/
instance {α : Type} [Encoding α] : Encoding (ComplexScalar α) where
  format := s!"torchlean_state_complex_v1({Encoding.format (α := α)})"
  width := 2 * Encoding.width (α := α)
  encode value :=
    Encoding.encode value.re + 2 ^ Encoding.width (α := α) * Encoding.encode value.im
  decode word := do
    let base := 2 ^ Encoding.width (α := α)
    pure ⟨← Encoding.decode (word % base), ← Encoding.decode (word / base)⟩

end Encoding
end TorchLean.Checkpoint

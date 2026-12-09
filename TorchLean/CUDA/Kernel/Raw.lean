/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Scalar

/-!
# Scalars held as their words

Lean's `Float` and `Float32` hold a single NaN. In the logical model every NaN is the same value,
and `Float.toBits` gives it one encoding, so a `Float` cannot carry a NaN payload or a signaling
NaN, and an arena of them cannot either. `Raw α` holds a value of the scalar type `α` as its word
of `Numeric.Word.width α` bits, so every word is a different value (`Raw.toBits_ofBits`, and the
instance of `TorchLean.Bits`) and every word read back is the word written
(`Raw.toNat_toBits_ofNatBits`). `Raw Float` and `Raw Float32` hold binary64 and binary32 values as
their encodings, a `BitVec 64` and a `BitVec 32`. With them the round trips of
`TorchLean.Tree.Arena.Columns.ofBlocks_words_scalars` and
`TorchLean.Tree.Arena.decode_ofBlocks_encode`, which hold for every scalar type, return each
word as it was, NaN payloads included. So do the device blocks of `Arena.upload` and
`Tree.DeviceArena.download`, and kernels that only move scalars, such as the nodes of an unfold that
reads them from an input.

We decode only at the edge, with `Raw.decode` and, for a whole arena, `Arena.map Raw.decode`.
Arithmetic on words decodes its operands, computes with the arithmetic of `α` and encodes the
result (`Arithmetic.transfer`), so decoding commutes with every operation and a comparison
compares the decoded operands (`Raw.isHom_decode`). The device computes in the representation of
`α`. A NaN that arithmetic makes is then Lean's one NaN on the host and the GPU's NaN on the device
for `Float` and `Float32`, which compute in `double` and `float`, so the results of arithmetic
agree with the host up to the encoding of NaNs, as for `Float`.
-/

@[expose] public section

namespace TorchLean.Kernel

/-- A value of the scalar type `α` held as its word, so that every word is a different value:
`Raw Float` and `Raw Float32` keep the sign, the quiet bit and the payload of a NaN. -/
structure Raw (α : Type) [Scalar α] where
  /-- The word. -/
  bits : BitVec (Numeric.Word.width α)
  deriving Inhabited

namespace Raw

variable {α : Type} [Scalar α]

-- Written out rather than derived: the derived instances require `DecidableEq α` and `Repr α`,
-- which a word does not need.
/-- Two words are equal when their bits are. -/
instance : DecidableEq (Raw α) := fun x y =>
  decidable_of_iff (x.bits = y.bits) ⟨fun h => by cases x; cases y; cases h; rfl, fun h => h ▸ rfl⟩

/-- A word is printed as its bits. -/
instance : Repr (Raw α) where
  reprPrec x _ := Std.Format.bracket "{ " ("bits := " ++ repr x.bits) " }"

/-- The value of a word. For `Float` and `Float32` every NaN word gives Lean's one NaN. -/
def decode (x : Raw α) : α :=
  Numeric.Word.ofBits x.bits

/-- The word of a value, as `Numeric.Word.toBits` gives it. -/
def encode (x : α) : Raw α :=
  ⟨Numeric.Word.toBits x⟩

/-- Decoding the word of a value gives the value. -/
@[simp] theorem decode_encode (x : α) : (encode x).decode = x :=
  Numeric.Word.ofBits_toBits x

/-- The words of `Raw α` are its bits. -/
instance : Numeric.Word (Raw α) where
  width := Numeric.Word.width α
  toBits x := x.bits
  ofBits b := ⟨b⟩
  ofBits_toBits _ := rfl

/-- Every word is the word of the value it gives, so no two words are the same value, NaNs
included. -/
theorem toBits_ofBits (b : BitVec (Numeric.Word.width α)) :
    Numeric.Word.toBits (Numeric.Word.ofBits (α := Raw α) b) = b :=
  rfl

/-- Every word of `Raw α` is the word of one value. -/
instance : TorchLean.Bits (Raw α) where
  toBits_ofBits := toBits_ofBits

/-- A word read with `Numeric.Word.ofNatBits` is held as it was read: the word of `ofNatBits n` is
`n` modulo `2 ^ width`. -/
theorem toNat_toBits_ofNatBits (n : Nat) :
    (Numeric.Word.toBits (Numeric.Word.ofNatBits n : Raw α)).toNat =
      n % 2 ^ Numeric.Word.width α :=
  BitVec.toNat_ofNat n _

/-- Words compute in the representation of `α` and with its arithmetic, decoded with `decode` and
encoded with `encode`. -/
instance : Scalar (Raw α) where
  precision := Scalar.precision α
  width_eq := Scalar.width_eq (α := α)
  arithmetic := (Scalar.arithmetic : Arithmetic α).transfer decode encode
  isHom_arithmetic := by
    show Arithmetic.IsHom _ _ fun x : Raw α => (Scalar.precision α).decode x.bits.toNat
    have h : (fun x : Raw α => (Scalar.precision α).decode x.bits.toNat) =
        (fun a : α => (Scalar.precision α).decode (Numeric.Word.toBits a).toNat) ∘ decode :=
      funext fun x => (Scalar.decode_toBits_ofBits x.bits).symm
    rw [h]
    exact Scalar.isHom_arithmetic.comp (Arithmetic.isHom_transfer decode_encode)
  decode_toBits_ofBits _ := rfl

/-- Decoding commutes with every operation on words, the fused multiply-add included, and a
comparison of words compares the decoded operands. -/
theorem isHom_decode : (Scalar.arithmetic : Arithmetic (Raw α)).IsHom Scalar.arithmetic decode :=
  Arithmetic.isHom_transfer decode_encode

end Raw

end TorchLean.Kernel

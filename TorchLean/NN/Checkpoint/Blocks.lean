/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Init.Data.ByteArray.Lemmas
public import Init.Data.List.Lemmas

/-!
# Blocks: the bytes of a run checkpoint

A run checkpoint is a list of blocks. A `Block` holds natural numbers (`words`: counts, keys,
flags, the bit patterns of scalars) and byte strings (`blobs`: the bytes of tensors and device
buffers). `encode` writes a list of blocks as one byte string and `decode` reads one back. Both
are pure: the file layer only writes and reads the byte string.

The format: the number `magic`, then the number of blocks, then each block as its number of
words, its words, its number of blobs, and each blob as its length and its bytes. A number is
written seven bits to a byte, low bits first, the high bit of a byte saying that more follow, so
a number of any size has an encoding and the format has no field that can overflow.

`decode_encode` is the round trip, for every list of blocks: `decode (encode blocks) = some
blocks`. `decode` reads the whole string: bytes after the last block, a missing byte, another
magic number, and a length that runs past the end are all `none`, and so is a number written with
more bytes than it needs, which `encode` never writes. So every list of blocks has one encoding,
and `encode_decode` is the converse: a byte string that decodes is the encoding of its blocks,
`decode bytes = some blocks` exactly when `encode blocks = bytes` (`decode_eq_some_iff`).

A decoder `read` takes the bytes and a position and returns a value and the position after it.
`Reads put read` says that `read` inverts `put` wherever the bytes of `put x` stand in a byte
string, and `Writes put read` that the bytes `read` reads are those of `put` of what it returns;
both are proved once for numbers, blobs and blocks, and once for lists of anything that reads
(`Reads.list`, `Writes.list`).
-/

@[expose] public section

namespace TorchLean
namespace Checkpoint

/-- One block of a checkpoint: numbers and byte strings, in the order their writer chose. -/
structure Block where
  /-- Counts, keys, flags and the bit patterns of scalars. -/
  words : List Nat := []
  /-- The bytes of tensors and buffers. -/
  blobs : List ByteArray := []
  deriving Inhabited, DecidableEq

namespace Blocks

/-! ## What follows a position -/

/-- When the bytes from `pos` on are `piece ++ rest`, `piece` stands at `pos` and `rest` follows
it. -/
theorem view_append {bytes piece rest : ByteArray} {pos : Nat} (hpos : pos ≤ bytes.size)
    (h : bytes.extract pos bytes.size = piece ++ rest) :
    pos + piece.size ≤ bytes.size ∧ bytes.extract pos (pos + piece.size) = piece ∧
      bytes.extract (pos + piece.size) bytes.size = rest := by
  have hsize := congrArg ByteArray.size h
  simp only [ByteArray.size_extract, ByteArray.size_append, Nat.min_self] at hsize
  refine ⟨by omega, ?_, ?_⟩
  · have hpiece := congrArg (fun t => t.extract 0 piece.size) h
    simp only [ByteArray.extract_extract] at hpiece
    rw [ByteArray.extract_append_eq_left rfl] at hpiece
    simpa [Nat.min_eq_left (show pos + piece.size ≤ bytes.size by omega)] using hpiece
  · have hrest := congrArg (fun t => t.extract piece.size (piece.size + rest.size)) h
    simp only [ByteArray.extract_extract] at hrest
    rw [ByteArray.extract_append_eq_right rfl rfl] at hrest
    rw [← hrest]
    congr 1
    omega

/-- When the bytes from `pos` on begin with the byte `byte`, it is the byte at `pos`. -/
theorem view_push {bytes rest : ByteArray} {pos : Nat} {byte : UInt8} (hpos : pos ≤ bytes.size)
    (h : bytes.extract pos bytes.size = ByteArray.empty.push byte ++ rest) :
    ∃ hlt : pos < bytes.size, bytes[pos] = byte := by
  obtain ⟨hle, hpiece, -⟩ := view_append hpos h
  simp only [ByteArray.size_push, ByteArray.size_empty] at hle hpiece
  refine ⟨by omega, ?_⟩
  have hbyte : (bytes.extract pos (pos + (0 + 1)))[0]'(by
      simp only [ByteArray.size_extract]; omega) = byte := by
    simp only [hpiece]
    rfl
  rw [ByteArray.getElem_extract] at hbyte
  simpa using hbyte

/-- `read` inverts `put`: wherever the bytes of `put x` stand in a byte string, `read` returns
`x` and the position after them. -/
def Reads {α : Type} (put : α → ByteArray) (read : ByteArray → Nat → Option (α × Nat)) : Prop :=
  ∀ (x : α) (bytes rest : ByteArray) (pos : Nat), pos ≤ bytes.size →
    bytes.extract pos bytes.size = put x ++ rest → read bytes pos = some (x, pos + (put x).size)

/-- `read` reads only what `put` writes: when `read` returns `x` and the position `next` from
`pos`, the bytes from `pos` to `next` are those of `put x`. -/
def Writes {α : Type} (put : α → ByteArray) (read : ByteArray → Nat → Option (α × Nat)) : Prop :=
  ∀ (bytes : ByteArray) (pos : Nat) (x : α) (next : Nat), read bytes pos = some (x, next) →
    pos ≤ next ∧ next ≤ bytes.size ∧ bytes.extract pos next = put x

/-! ## Numbers -/

/-- The bytes of a number: seven bits to a byte, low bits first, the high bit set on every byte
but the last. -/
def putNat (n : Nat) : ByteArray :=
  if n < 128 then ByteArray.empty.push n.toUInt8
  else ByteArray.empty.push (n % 128 + 128).toUInt8 ++ putNat (n / 128)
decreasing_by omega

/-- Read the number at `pos`. `none` when the bytes end inside it, and when a byte that says more
follow is followed by the byte `0`, which `putNat` never writes, so that a number is read only
from its own bytes. -/
def readNat (bytes : ByteArray) (pos : Nat) : Option (Nat × Nat) :=
  if h : pos < bytes.size then
    let byte := bytes[pos].toNat
    if byte < 128 then some (byte, pos + 1)
    else (readNat bytes (pos + 1)).bind fun (value, next) =>
      if value = 0 then none else some (byte - 128 + 128 * value, next)
  else none
termination_by bytes.size - pos

/-- `readNat` inverts `putNat`, for every number. -/
theorem reads_nat : Reads putNat readNat := by
  intro n
  induction n using Nat.strongRecOn with
  | _ n ih =>
    intro bytes rest pos hpos h
    rw [putNat] at h ⊢
    by_cases hn : n < 128
    · simp only [hn, ↓reduceIte] at h ⊢
      obtain ⟨hlt, hbyte⟩ := view_push hpos h
      rw [readNat]
      have hval : bytes[pos].toNat = n := by
        rw [hbyte, Nat.toUInt8, UInt8.toNat_ofNat']
        exact Nat.mod_eq_of_lt (by omega)
      simp [hlt, hval, hn, ByteArray.size_push]
    · simp only [hn, ↓reduceIte] at h ⊢
      rw [ByteArray.append_assoc] at h
      obtain ⟨hlt, hbyte⟩ := view_push hpos h
      obtain ⟨-, -, hnext⟩ := view_append hpos h
      simp only [ByteArray.size_push, ByteArray.size_empty, Nat.zero_add] at hnext
      have hval : bytes[pos].toNat = n % 128 + 128 := by
        rw [hbyte, Nat.toUInt8, UInt8.toNat_ofNat']
        exact Nat.mod_eq_of_lt (by omega)
      rw [readNat]
      simp only [hlt, ↓reduceDIte, hval, show ¬ n % 128 + 128 < 128 by omega, ↓reduceIte]
      rw [ih (n / 128) (by omega) bytes rest (pos + 1) (by omega) hnext]
      simp only [Option.bind_some, show ¬ n / 128 = 0 by omega, ↓reduceIte,
        ByteArray.size_append, ByteArray.size_push, ByteArray.size_empty, Option.some.injEq,
        Prod.mk.injEq]
      omega

/-- `readNat` reads only the bytes `putNat` writes. -/
theorem writes_nat : Writes putNat readNat := by
  intro bytes pos
  induction hgap : bytes.size - pos using Nat.strongRecOn generalizing pos with
  | _ gap ih =>
    intro n next hread
    rw [readNat] at hread
    by_cases hlt : pos < bytes.size
    · simp only [hlt, ↓reduceDIte] at hread
      have hbyte := bytes[pos].toNat_lt
      by_cases hsmall : bytes[pos].toNat < 128
      · simp only [hsmall, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hread
        obtain ⟨rfl, rfl⟩ := hread
        refine ⟨by omega, by omega, ?_⟩
        rw [ByteArray.extract_add_one (by omega), putNat]
        simp only [hsmall, ↓reduceIte]
        ext1
        simp
      · simp only [hsmall, ↓reduceIte] at hread
        cases hrest : readNat bytes (pos + 1) with
        | none => simp [hrest] at hread
        | some read =>
          obtain ⟨value, last⟩ := read
          by_cases hvalue : value = 0
          · simp [hrest, hvalue] at hread
          simp only [hrest, Option.bind_some, hvalue, ↓reduceIte, Option.some.injEq,
            Prod.mk.injEq] at hread
          obtain ⟨rfl, rfl⟩ := hread
          obtain ⟨hle, hlast, hbytes⟩ := ih (bytes.size - (pos + 1)) (by omega) (pos + 1) rfl
            value last hrest
          refine ⟨by omega, hlast, ?_⟩
          rw [ByteArray.extract_eq_extract_append_extract (pos + 1) (by omega) hle, hbytes,
            ByteArray.extract_add_one (by omega)]
          conv => rhs; rw [putNat]
          have hlow : (bytes[pos].toNat - 128 + 128 * value) % 128 + 128 = bytes[pos].toNat := by
            omega
          have hhigh : (bytes[pos].toNat - 128 + 128 * value) / 128 = value := by omega
          simp only [show ¬ bytes[pos].toNat - 128 + 128 * value < 128 by omega, ↓reduceIte,
            hlow, hhigh]
          congr 1
          ext1
          simp
    · simp [hlt] at hread

/-! ## Lists -/

/-- The bytes of the items of a list, one after another: every item is appended to one growing
byte string, so each byte is copied once. -/
def putItems {α : Type} (put : α → ByteArray) (items : List α) : ByteArray :=
  items.foldl (fun out x => out ++ put x) ByteArray.empty

/-- Appending the items to `out` one by one appends their bytes. -/
theorem foldl_append_put {α : Type} (put : α → ByteArray) (items : List α) (out : ByteArray) :
    items.foldl (fun out x => out ++ put x) out = out ++ putItems put items := by
  induction items generalizing out with
  | nil => simp [putItems]
  | cons x rest ih =>
    rw [List.foldl_cons, ih]
    show _ = out ++ List.foldl (fun out x => out ++ put x) ByteArray.empty (x :: rest)
    rw [List.foldl_cons, ih (ByteArray.empty ++ put x), ByteArray.empty_append,
      ByteArray.append_assoc]

@[simp] theorem putItems_nil {α : Type} (put : α → ByteArray) :
    putItems put [] = ByteArray.empty := rfl

/-- The bytes of a list begin with the bytes of its first item. -/
theorem putItems_cons {α : Type} (put : α → ByteArray) (x : α) (rest : List α) :
    putItems put (x :: rest) = put x ++ putItems put rest := by
  rw [putItems, List.foldl_cons, foldl_append_put, ByteArray.empty_append]

/-- The bytes of a list are as many as those of its items together. -/
theorem size_putItems {α : Type} (put : α → ByteArray) (items : List α) :
    (putItems put items).size = (items.map fun x => (put x).size).sum := by
  induction items with
  | nil => rfl
  | cons x rest ih => rw [putItems_cons, ByteArray.size_append, ih]; simp

/-- Read `count` items from `pos` on. `none` when one of them does not read. -/
def readItems {α : Type} (read : ByteArray → Nat → Option (α × Nat)) (bytes : ByteArray) :
    Nat → Nat → Option (List α × Nat)
  | 0, pos => some ([], pos)
  | count + 1, pos =>
    match read bytes pos with
    | none => none
    | some (x, next) =>
      -- A position past the end of the bytes is rejected.
      if next ≤ bytes.size then
        (readItems read bytes count next).map fun (rest, last) => (x :: rest, last)
      else none

/-- A list: its length, then its items. -/
def putList {α : Type} (put : α → ByteArray) (items : List α) : ByteArray :=
  putNat items.length ++ putItems put items

/-- Read a list: its length, then that many items. -/
def readList {α : Type} (read : ByteArray → Nat → Option (α × Nat)) (bytes : ByteArray)
    (pos : Nat) : Option (List α × Nat) :=
  match readNat bytes pos with
  | none => none
  | some (count, next) => if next ≤ bytes.size then readItems read bytes count next else none

/-- The items of a list read back when each of them does. -/
theorem readItems_putItems {α : Type} {put : α → ByteArray}
    {read : ByteArray → Nat → Option (α × Nat)} (h : Reads put read) :
    ∀ (items : List α) (bytes rest : ByteArray) (pos : Nat), pos ≤ bytes.size →
      bytes.extract pos bytes.size = putItems put items ++ rest →
      readItems read bytes items.length pos = some (items, pos + (putItems put items).size)
  | [], _, _, _, _, _ => by simp [readItems]
  | x :: items, bytes, rest, pos, hpos, hview => by
    rw [putItems_cons, ByteArray.append_assoc] at hview
    obtain ⟨hle, -, hnext⟩ := view_append hpos hview
    simp only [List.length_cons, readItems, h x bytes _ pos hpos hview, hle, ↓reduceIte,
      readItems_putItems h items bytes rest _ hle hnext, Option.map_some, putItems_cons,
      ByteArray.size_append, Nat.add_assoc]

/-- The items `readItems` reads are as many as it is asked for, and their bytes are those of
`putItems`, when each item's are. -/
theorem putItems_readItems {α : Type} {put : α → ByteArray}
    {read : ByteArray → Nat → Option (α × Nat)} (h : Writes put read) (bytes : ByteArray) :
    ∀ (count pos : Nat) (items : List α) (last : Nat), pos ≤ bytes.size →
      readItems read bytes count pos = some (items, last) →
      items.length = count ∧ pos ≤ last ∧ last ≤ bytes.size ∧
        bytes.extract pos last = putItems put items
  | 0, pos, items, last, hpos, hread => by
    simp only [readItems, Option.some.injEq, Prod.mk.injEq] at hread
    obtain ⟨rfl, rfl⟩ := hread
    simp [hpos]
  | count + 1, pos, items, last, hpos, hread => by
    simp only [readItems] at hread
    cases hx : read bytes pos with
    | none => simp [hx] at hread
    | some x =>
      obtain ⟨x, next⟩ := x
      obtain ⟨hle, hnext, hbytes⟩ := h bytes pos x next hx
      cases hrest : readItems read bytes count next with
      | none => simp [hx, hnext, hrest] at hread
      | some rest =>
        obtain ⟨rest, restLast⟩ := rest
        simp only [hx, hnext, ↓reduceIte, hrest, Option.map_some, Option.some.injEq,
          Prod.mk.injEq] at hread
        obtain ⟨rfl, rfl⟩ := hread
        obtain ⟨hlen, hle', hlast, hbytes'⟩ :=
          putItems_readItems h bytes count next rest restLast hnext hrest
        refine ⟨by simp [hlen], by omega, hlast, ?_⟩
        rw [ByteArray.extract_eq_extract_append_extract next hle hle', hbytes, hbytes',
          putItems_cons]

/-- **Lists read back.** A list of items that read back reads back. -/
theorem Reads.list {α : Type} {put : α → ByteArray} {read : ByteArray → Nat → Option (α × Nat)}
    (h : Reads put read) : Reads (putList put) (readList read) := by
  intro items bytes rest pos hpos hview
  rw [putList, ByteArray.append_assoc] at hview
  obtain ⟨hle, -, hnext⟩ := view_append hpos hview
  simp only [readList, reads_nat items.length bytes _ pos hpos hview, hle, ↓reduceIte,
    readItems_putItems h items bytes rest _ hle hnext, putList, ByteArray.size_append,
    Nat.add_assoc]

/-- A list reads only the bytes `putList` writes, when its items do. -/
theorem Writes.list {α : Type} {put : α → ByteArray} {read : ByteArray → Nat → Option (α × Nat)}
    (h : Writes put read) : Writes (putList put) (readList read) := by
  intro bytes pos items last hread
  simp only [readList] at hread
  cases hcount : readNat bytes pos with
  | none => simp [hcount] at hread
  | some count =>
    obtain ⟨count, next⟩ := count
    obtain ⟨hle, hnext, hbytes⟩ := writes_nat bytes pos count next hcount
    simp only [hcount, hnext, ↓reduceIte] at hread
    obtain ⟨rfl, hle', hlast, hbytes'⟩ :=
      putItems_readItems h bytes count next items last hnext hread
    refine ⟨by omega, hlast, ?_⟩
    rw [ByteArray.extract_eq_extract_append_extract next hle hle', hbytes, hbytes', putList]

/-! ## Blobs and blocks -/

/-- A byte string: its length, then its bytes. -/
def putBlob (blob : ByteArray) : ByteArray :=
  putNat blob.size ++ blob

/-- Read a byte string: its length, then that many bytes. `none` when fewer are left. -/
def readBlob (bytes : ByteArray) (pos : Nat) : Option (ByteArray × Nat) :=
  match readNat bytes pos with
  | none => none
  | some (size, next) =>
    if next + size ≤ bytes.size then some (bytes.extract next (next + size), next + size)
    else none

/-- `readBlob` inverts `putBlob`. -/
theorem reads_blob : Reads putBlob readBlob := by
  intro blob bytes rest pos hpos hview
  rw [putBlob, ByteArray.append_assoc] at hview
  obtain ⟨hle, -, hnext⟩ := view_append hpos hview
  obtain ⟨hle', hblob, -⟩ := view_append hle hnext
  rw [Nat.add_assoc] at hle' hblob
  simp only [readBlob, reads_nat blob.size bytes _ pos hpos hview, hle', ↓reduceIte, hblob,
    putBlob, ByteArray.size_append, Nat.add_assoc]

/-- `readBlob` reads only the bytes `putBlob` writes. -/
theorem writes_blob : Writes putBlob readBlob := by
  intro bytes pos blob last hread
  simp only [readBlob] at hread
  cases hsize : readNat bytes pos with
  | none => simp [hsize] at hread
  | some size =>
    obtain ⟨size, next⟩ := size
    obtain ⟨hle, -, hbytes⟩ := writes_nat bytes pos size next hsize
    by_cases hfits : next + size ≤ bytes.size
    · simp only [hsize, hfits, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hread
      obtain ⟨rfl, rfl⟩ := hread
      refine ⟨by omega, hfits, ?_⟩
      rw [ByteArray.extract_eq_extract_append_extract next hle (by omega), hbytes, putBlob,
        ByteArray.size_extract, Nat.min_eq_left hfits, Nat.add_sub_cancel_left]
    · simp [hsize, hfits] at hread

/-- A block: its words, then its blobs. -/
def putBlock (block : Block) : ByteArray :=
  putList putNat block.words ++ putList putBlob block.blobs

/-- Read a block. -/
def readBlock (bytes : ByteArray) (pos : Nat) : Option (Block × Nat) :=
  match readList readNat bytes pos with
  | none => none
  | some (words, next) =>
    if next ≤ bytes.size then
      (readList readBlob bytes next).map fun (blobs, last) => ({ words, blobs }, last)
    else none

/-- `readBlock` inverts `putBlock`. -/
theorem reads_block : Reads putBlock readBlock := by
  intro block bytes rest pos hpos hview
  rw [putBlock, ByteArray.append_assoc] at hview
  obtain ⟨hle, -, hnext⟩ := view_append hpos hview
  simp only [readBlock, reads_nat.list block.words bytes _ pos hpos hview, hle, ↓reduceIte,
    reads_blob.list block.blobs bytes rest _ hle hnext, Option.map_some, putBlock,
    ByteArray.size_append, Nat.add_assoc]

/-- `readBlock` reads only the bytes `putBlock` writes. -/
theorem writes_block : Writes putBlock readBlock := by
  intro bytes pos block last hread
  simp only [readBlock] at hread
  cases hwords : readList readNat bytes pos with
  | none => simp [hwords] at hread
  | some words =>
    obtain ⟨words, next⟩ := words
    obtain ⟨hle, hnext, hbytes⟩ := writes_nat.list bytes pos words next hwords
    cases hblobs : readList readBlob bytes next with
    | none => simp [hwords, hnext, hblobs] at hread
    | some blobs =>
      obtain ⟨blobs, blobsLast⟩ := blobs
      simp only [hwords, hnext, ↓reduceIte, hblobs, Option.map_some, Option.some.injEq,
        Prod.mk.injEq] at hread
      obtain ⟨rfl, rfl⟩ := hread
      obtain ⟨hle', hlast, hbytes'⟩ := writes_blob.list bytes next blobs blobsLast hblobs
      refine ⟨by omega, hlast, ?_⟩
      rw [ByteArray.extract_eq_extract_append_extract next hle hle', hbytes, hbytes', putBlock]

/-! ## A checkpoint -/

/-- The number every encoding begins with: the letters `TLRUN` and the format version `1`. -/
def magic : Nat := 0x544C52554E01

/-- The bytes of a list of blocks. -/
def encode (blocks : List Block) : ByteArray :=
  putNat magic ++ putList putBlock blocks

/-- The list of blocks that `bytes` encodes: `none` unless `bytes` is the magic number and one
list of blocks, with no byte missing and none left over. -/
def decode (bytes : ByteArray) : Option (List Block) :=
  match readNat bytes 0 with
  | none => none
  | some (found, next) =>
    if found = magic ∧ next ≤ bytes.size then
      match readList readBlock bytes next with
      | none => none
      | some (blocks, last) => if last = bytes.size then some blocks else none
    else none

/-- **Round trip.** Every list of blocks decodes from its encoding, byte for byte. -/
theorem decode_encode (blocks : List Block) : decode (encode blocks) = some blocks := by
  have hview : (encode blocks).extract 0 (encode blocks).size =
      putNat magic ++ (putList putBlock blocks ++ ByteArray.empty) := by
    rw [ByteArray.extract_zero_size, ByteArray.append_empty, encode]
  obtain ⟨hle, -, hnext⟩ := view_append (Nat.zero_le _) hview
  have hlast : 0 + (putNat magic).size + (putList putBlock blocks).size =
      (encode blocks).size := by
    simp [encode, ByteArray.size_append]
  simp only [decode, reads_nat magic _ _ 0 (Nat.zero_le _) hview, hle, and_self, ↓reduceIte,
    reads_block.list blocks _ _ _ hle hnext, hlast]

/-- **The converse.** A byte string that decodes is the encoding of the blocks it decodes to. -/
theorem encode_decode {bytes : ByteArray} {blocks : List Block}
    (h : decode bytes = some blocks) : encode blocks = bytes := by
  simp only [decode] at h
  cases hmagic : readNat bytes 0 with
  | none => simp [hmagic] at h
  | some found =>
    obtain ⟨found, next⟩ := found
    obtain ⟨-, -, hbytes⟩ := writes_nat bytes 0 found next hmagic
    by_cases hfound : found = magic ∧ next ≤ bytes.size
    · obtain ⟨rfl, hnext⟩ := hfound
      cases hblocks : readList readBlock bytes next with
      | none => simp [hmagic, hnext, hblocks] at h
      | some read =>
        obtain ⟨read, last⟩ := read
        by_cases hlast : last = bytes.size
        · simp only [hmagic, hnext, and_self, ↓reduceIte, hblocks, hlast,
            Option.some.injEq] at h
          subst h hlast
          obtain ⟨hle, -, hbytes'⟩ := writes_block.list bytes next read bytes.size hblocks
          rw [encode, ← hbytes, ← hbytes', ← ByteArray.extract_eq_extract_append_extract next
            (Nat.zero_le _) hle, ByteArray.extract_zero_size]
        · simp [hmagic, hnext, hblocks, hlast] at h
    · simp [hmagic, hfound] at h

/-- A byte string decodes to a list of blocks exactly when it is their encoding. -/
theorem decode_eq_some_iff {bytes : ByteArray} {blocks : List Block} :
    decode bytes = some blocks ↔ encode blocks = bytes :=
  ⟨encode_decode, fun h => h ▸ decode_encode blocks⟩

/-- Two lists of blocks with the same bytes are the same list. -/
theorem encode_injective : Function.Injective encode := fun a b h =>
  Option.some.inj <| by rw [← decode_encode a, ← decode_encode b, h]

end Blocks

end Checkpoint
end TorchLean

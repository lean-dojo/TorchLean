/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.Safetensors.Json

/-!
# The JSON of a safetensors header

A safetensors header is one JSON object. Its member `__metadata__` is an object of strings, or
`null` (the Rust reader's `Option`); every other member is a tensor, an object with the keys `dtype`
(a dtype name), `shape` and `data_offsets` (arrays of natural numbers). A `Header` is the list of
the outer members in the order of the text, each a `Value`: an object of `Field`s, an array of
fields, or `null`.

`read` parses a header from a byte array, in time linear in its bytes. It accepts what `serde_json`
parses for the Rust reader's types: whitespace between tokens, every string escape of RFC 8259 and
raw UTF-8, members in any order. A field is a string, an array of natural numbers, a dtype in
`serde`'s one-key form `{"F32":null}` (`Field.tag`), or any other JSON value (`Field.other`, which
the format layer ignores under a key it does not know). A tensor may be the array
`[dtype, shape, data_offsets]`, `serde`'s sequence form of a struct (`Value.arr`). Values nest at
most as deep as `serde_json`'s recursion limit allows (`nesting`), and a number in an ignored value
must be in its range (`Json.numberInRange`). `read` refuses what the format forbids and the Rust
reader takes: whitespace before the opening `{` ("The header data MUST begin with a `{`") and an
object with a key twice ("Duplicate keys are disallowed"), here inside ignored values; keys twice
in the header itself are refused by the format layer.

`bytes` writes a header compactly, with no whitespace, escaping `"` and `\` with a backslash and
each control character as `\u00XX` with lowercase hexadecimal digits, so a string with no control
character is written as `serde_json` writes it; `write` writes the same bytes into a byte array
(`write_toList`). `read_bytes` is the round trip, for every header and every number of padding
spaces: `read ⟨(bytes h ++ List.replicate n 32).toArray⟩ = some h`. It composes the round trips of
`Json` (`reads_string`, `reads_nat`, `reads_seq`, `reads_member`, `reads_null`) through the readers
here, and it holds for `read` because each reader's array twin agrees with its list specification
(`Json.Reader.agrees`, `read_eq`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors

open Json

/-- The value of a member of an inner header object. -/
inductive Field where
  /-- A JSON string, such as a dtype name or a metadata value. -/
  | str (value : String)
  /-- A JSON array of natural numbers, such as a shape or a pair of offsets. -/
  | nats (values : List Nat)
  /-- An object of one key whose value is `null`: `serde`'s form of a dtype name. -/
  | tag (name : String)
  /-- Any other JSON value. -/
  | other
  deriving DecidableEq, Inhabited, Repr

/-- The members of an inner header object, in the order of the text. -/
abbrev Fields := List (String × Field)

/-- The value of a member of a header. -/
inductive Value where
  /-- An object of fields: a tensor's entry, or the metadata. -/
  | obj (fields : Fields)
  /-- An array of fields: a tensor's entry as `[dtype, shape, data_offsets]`. -/
  | arr (items : List Field)
  /-- `null`: no metadata. -/
  | null
  deriving DecidableEq, Inhabited, Repr

/-- The members of a header, in the order of the text. -/
abbrev Header := List (String × Value)

namespace Header

/-! ## Readers -/

/-- The arrays and objects a field may open: `serde_json` refuses the 128th nested one, and the
header and a tensor's entry are the first two. -/
def nesting : Nat := 125

/-- Any other JSON value. -/
def other : Reader Field := (Json.value nesting).map fun _ => .other

/-- An object of one key whose value is `null`. -/
def tag : Reader Field :=
  (seq 123 125 (member Json.null)).filterMap fun
    | [(k, ())] => some (.tag k)
    | _ => none

/-- The reader of fields. -/
def field : Reader Field :=
  Reader.dispatch fun c =>
    if c = 34 then string.map .str
    else if c = 91 then ((seq 91 93 nat).map .nats).orElse other
    else if c = 123 then tag.orElse other
    else other

/-- The reader of an object of fields. -/
def fields : Reader Fields := seq 123 125 (member field)

/-- The reader of the value of a header member. -/
def value : Reader Value :=
  Reader.dispatch fun c =>
    if c = 123 then fields.map .obj
    else if c = 91 then (seq 91 93 field).map .arr
    else Json.null.map fun _ => .null

/-- The reader of a header. -/
def header : Reader Header := seq 123 125 (member value)

/-- Parse a header: bytes that start with `{`, a header, then nothing but whitespace. -/
def readList (bs : Bytes) : Option Header :=
  if bs.head? = some 123 then
    match header.run bs with
    | some (h, rest) => if skip rest = [] then some h else none
    | none => none
  else none

/-- Parse a header from a byte array: `readList` on its bytes (`read_eq`). -/
def read (b : ByteArray) : Option Header :=
  if h : 0 < b.size then
    if b[0] = 123 then
      match header.scan b 0 with
      | some (hd, j) => if skipAt b j < b.size then none else some hd
      | none => none
    else none
  else none

/-- `read` is `readList` on the bytes of the array. -/
theorem read_eq (b : ByteArray) : read b = readList b.data.toList := by
  rw [← view_zero]
  unfold read readList
  by_cases h : 0 < b.size
  · rw [dite_eq_left h, view_cons h]
    simp only [List.head?_cons, Option.some.injEq]
    by_cases h0 : b[0] = 123
    · rw [ite_eq_left h0, ite_eq_left h0, ← view_cons h]
      cases hs : header.scan b 0 with
      | none => rw [header.run_of_scan_none hs]
      | some p =>
        obtain ⟨hd, j⟩ := p
        rw [header.run_of_scan hs]
        simp only
        rw [← view_skipAt]
        by_cases hj : skipAt b j < b.size
        · rw [ite_eq_left hj, view_cons hj]; simp
        · rw [ite_eq_right hj, view_nil (show b.size ≤ skipAt b j by omega)]; simp
    · rw [ite_eq_right h0, ite_eq_right h0]
  · rw [dite_eq_right h, view_nil (show b.size ≤ 0 by omega)]
    rfl

/-! ## Writing -/

/-- A one-key object with the value `null`, as the writer writes it. -/
def tagBytes (k : String) : Bytes :=
  seqBytes 123 125 (memberBytes fun (_ : Unit) => nullBytes) [(k, ())]

/-- A field as the writer writes it. -/
def fieldBytes : Field → Bytes
  | .str s => stringBytes s
  | .nats ns => seqBytes 91 93 natBytes ns
  | .tag k => tagBytes k
  | .other => nullBytes

/-- An object of fields as the writer writes it. -/
def fieldsBytes : Fields → Bytes := seqBytes 123 125 (memberBytes fieldBytes)

/-- The value of a header member as the writer writes it. -/
def valueBytes : Value → Bytes
  | .obj fs => fieldsBytes fs
  | .arr fs => seqBytes 91 93 fieldBytes fs
  | .null => nullBytes

/-- A header as the writer writes it, with no whitespace. -/
def bytes : Header → Bytes := seqBytes 123 125 (memberBytes valueBytes)

/-! ## The round trip -/

/-- The bytes of a field start with a quote, `[`, `{` or `n`: neither whitespace nor `]`. -/
theorem starts_field : Starts fieldBytes 93 := by
  intro f
  cases f with
  | str s => exact ⟨34, _, rfl, by decide, by decide⟩
  | nats ns => cases ns <;> exact ⟨91, _, rfl, by decide, by decide⟩
  | tag k => exact ⟨123, _, rfl, by decide, by decide⟩
  | other => exact ⟨110, _, rfl, by decide, by decide⟩

/-- `tag` reads every name back from `tagBytes`. -/
theorem tag_run (k : String) (rest : Bytes) (hrest : Delimited rest) :
    tag.run (tagBytes k ++ rest) = some (.tag k, rest) := by
  have h := reads_seq (reads_member reads_null) (opening := 123) (by decide) closing_125
    (starts_member _ (by decide)) [(k, ())] rest hrest
  rw [tag, Reader.run_filterMap, tagBytes, h]
  rfl

/-- `field` reads every field back from `fieldBytes`. -/
theorem reads_field : Reads fieldBytes field := by
  intro f rest hrest
  cases f with
  | str s =>
    rw [fieldBytes, stringBytes, List.cons_append, field, Reader.dispatch_run _ (by decide),
      ite_eq_left rfl, Reader.run_map, ← List.cons_append, ← stringBytes, reads_string s rest hrest]
    rfl
  | nats ns =>
    obtain ⟨t, ht⟩ : ∃ t, seqBytes 91 93 natBytes ns = 91 :: t := by
      cases ns <;> exact ⟨_, rfl⟩
    have hseq := reads_seq reads_nat (opening := 91) (by decide) closing_93 starts_natBytes
      ns rest hrest
    rw [fieldBytes, ht, List.cons_append, field, Reader.dispatch_run _ (by decide),
      ite_eq_right (by decide), ite_eq_left rfl, ← List.cons_append, ← ht]
    rw [Reader.run_orElse_of_some _ (by rw [Reader.run_map, hseq]; rfl)]
  | tag k =>
    obtain ⟨t, ht⟩ : ∃ t, tagBytes k = 123 :: t := ⟨_, rfl⟩
    rw [fieldBytes, ht, List.cons_append, field, Reader.dispatch_run _ (by decide),
      ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_left rfl, ← List.cons_append, ← ht,
      Reader.run_orElse_of_some _ (tag_run k rest hrest)]
  | other =>
    rw [fieldBytes, nullBytes, List.cons_append, field, Reader.dispatch_run _ (by decide),
      ite_eq_right (by decide), ite_eq_right (by decide), ite_eq_right (by decide), other,
      Reader.run_map,
      ← List.cons_append, ← nullBytes, reads_value_null nesting () rest hrest]
    rfl

/-- `fields` reads every object of fields back from `fieldsBytes`. -/
theorem reads_fields : Reads fieldsBytes fields :=
  reads_seq (reads_member reads_field) (by decide) closing_125 (starts_member _ (by decide))

/-- `value` reads every value back from `valueBytes`. -/
theorem reads_value : Reads valueBytes value := by
  intro v rest hrest
  cases v with
  | obj fs =>
    obtain ⟨t, ht⟩ : ∃ t, fieldsBytes fs = 123 :: t := by
      cases fs <;> exact ⟨_, rfl⟩
    rw [valueBytes, ht, List.cons_append, value, Reader.dispatch_run _ (by decide), ite_eq_left rfl,
      Reader.run_map, ← List.cons_append, ← ht, reads_fields fs rest hrest]
    rfl
  | arr fs =>
    obtain ⟨t, ht⟩ : ∃ t, seqBytes 91 93 fieldBytes fs = 91 :: t := by
      cases fs <;> exact ⟨_, rfl⟩
    have hseq := reads_seq reads_field (opening := 91) (by decide) closing_93 starts_field
      fs rest hrest
    rw [valueBytes, ht, List.cons_append, value, Reader.dispatch_run _ (by decide),
      ite_eq_right (by decide), ite_eq_left rfl, Reader.run_map, ← List.cons_append, ← ht, hseq]
    rfl
  | null =>
    rw [valueBytes, nullBytes, List.cons_append, value, Reader.dispatch_run _ (by decide),
      ite_eq_right (by decide), ite_eq_right (by decide), Reader.run_map, ← List.cons_append,
      ← nullBytes,
      reads_null () rest hrest]
    rfl

/-- `header` reads every header back from `bytes`, in front of any non-digit. -/
theorem reads_header : Reads bytes header :=
  reads_seq (reads_member reads_value) (by decide) closing_125 (starts_member _ (by decide))

/-- Spaces skip to nothing. -/
theorem skip_replicate (n : Nat) : skip (List.replicate n 32) = [] := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, skip, List.dropWhile_cons]
    simp only [show isSpace 32 = true by decide, ↓reduceIte]
    exact ih

/-- Every header reads back from its bytes followed by spaces. -/
theorem readList_bytes (h : Header) (n : Nat) :
    readList (bytes h ++ List.replicate n 32) = some h := by
  have hdel : Delimited (List.replicate n 32) := by
    cases n with
    | zero => exact delimited_nil
    | succ n => rw [List.replicate_succ]; exact delimited_cons (by decide) _
  obtain ⟨t, ht⟩ : ∃ t, bytes h = 123 :: t := by cases h <;> exact ⟨_, rfl⟩
  have hr := reads_header h _ hdel
  unfold readList
  rw [hr, ht]
  simp [skip_replicate]

/-- Every header reads back from the array of its bytes followed by spaces. -/
theorem read_bytes (h : Header) (n : Nat) :
    read ⟨(bytes h ++ List.replicate n 32).toArray⟩ = some h := by
  rw [read_eq]
  simpa using readList_bytes h n

/-! ## Writing into a byte array -/

/-- `natBytes n` after `out`. -/
def natInto (out : ByteArray) (n : Nat) : ByteArray :=
  if n < 10 then out.push (n + 48).toUInt8 else (natInto out (n / 10)).push (n % 10 + 48).toUInt8
decreasing_by omega

/-- `natInto` appends the bytes of `natBytes`. -/
theorem natInto_toList (out : ByteArray) (n : Nat) :
    (natInto out n).data.toList = out.data.toList ++ natBytes n := by
  induction n using Nat.strongRecOn generalizing out with
  | _ n ih =>
    rw [natInto, natBytes]
    split
    · rw [toList_push]
    · rw [toList_push, ih _ (by omega), List.append_assoc]

/-- `escapeByte c` after `out`. -/
def escapeInto (out : ByteArray) (c : UInt8) : ByteArray :=
  if c = 34 then (out.push 92).push 34
  else if c = 92 then (out.push 92).push 92
  else if c < 32 then
    (((((out.push 92).push 117).push 48).push 48).push (hexDigit (c.toNat / 16))).push
      (hexDigit (c.toNat % 16))
  else out.push c

/-- `escapeInto` appends the bytes of `escapeByte`. -/
theorem escapeInto_toList (out : ByteArray) (c : UInt8) :
    (escapeInto out c).data.toList = out.data.toList ++ escapeByte c := by
  unfold escapeInto escapeByte
  split
  · simp
  · split
    · simp
    · split <;> simp

/-- `stringBytes s` after `out`. -/
def stringInto (out : ByteArray) (s : String) : ByteArray :=
  (s.toUTF8.data.foldl escapeInto (out.push 34)).push 34

private theorem foldl_escapeInto (l : Bytes) (o : ByteArray) :
    (l.foldl escapeInto o).data.toList = o.data.toList ++ escape l := by
  induction l generalizing o with
  | nil => simp [escape]
  | cons c l ih =>
    rw [List.foldl_cons, ih, escapeInto_toList, escape, escape, List.flatMap_cons,
      List.append_assoc]

/-- `stringInto` appends the bytes of `stringBytes`. -/
theorem stringInto_toList (out : ByteArray) (s : String) :
    (stringInto out s).data.toList = out.data.toList ++ stringBytes s := by
  unfold stringInto stringBytes
  rw [toList_push, ← Array.foldl_toList, foldl_escapeInto, toList_push]
  simp

/-- `nullBytes` after `out`. -/
def nullInto (out : ByteArray) : ByteArray := (((out.push 110).push 117).push 108).push 108

/-- `nullInto` appends the bytes of `nullBytes`. -/
theorem nullInto_toList (out : ByteArray) :
    (nullInto out).data.toList = out.data.toList ++ nullBytes := by
  simp [nullInto, nullBytes]

/-- `moreBytes p close xs` after `out`, for a writer `put` of `p`. -/
def moreInto {α : Type} (put : ByteArray → α → ByteArray) (close : UInt8) (out : ByteArray)
    (xs : List α) : ByteArray :=
  (xs.foldl (fun o x => put (o.push 44) x) out).push close

/-- `seqBytes opening close p xs` after `out`, for a writer `put` of `p`. -/
def seqInto {α : Type} (opening close : UInt8) (put : ByteArray → α → ByteArray) (out : ByteArray) :
    List α → ByteArray
  | [] => (out.push opening).push close
  | a :: as => moreInto put close (put (out.push opening) a) as

/-- `seqInto` appends the bytes of `seqBytes`, for a writer of the items' bytes. -/
theorem seqInto_toList {α : Type} {p : α → Bytes} {put : ByteArray → α → ByteArray}
    (hput : ∀ o x, (put o x).data.toList = o.data.toList ++ p x) (opening close : UInt8)
    (out : ByteArray) (xs : List α) :
    (seqInto opening close put out xs).data.toList =
      out.data.toList ++ seqBytes opening close p xs := by
  have hmore : ∀ (ys : List α) (o : ByteArray),
      (moreInto put close o ys).data.toList = o.data.toList ++ moreBytes p close ys := by
    intro ys
    induction ys with
    | nil => intro o; simp [moreInto, moreBytes]
    | cons y ys ih =>
      intro o
      have := ih (put (o.push 44) y)
      simp only [moreInto, List.foldl_cons] at this ⊢
      rw [this, hput, toList_push]
      simp [moreBytes]
  cases xs with
  | nil => simp [seqInto, seqBytes]
  | cons a as =>
    rw [seqInto, hmore, hput, toList_push]
    simp [seqBytes]

/-- `memberBytes p m` after `out`, for a writer `put` of `p`. -/
def memberInto {β : Type} (put : ByteArray → β → ByteArray) (out : ByteArray) (m : String × β) :
    ByteArray :=
  put ((stringInto out m.1).push 58) m.2

/-- `memberInto` appends the bytes of `memberBytes`, for a writer of the values' bytes. -/
theorem memberInto_toList {β : Type} {p : β → Bytes} {put : ByteArray → β → ByteArray}
    (hput : ∀ o x, (put o x).data.toList = o.data.toList ++ p x) (out : ByteArray)
    (m : String × β) :
    (memberInto put out m).data.toList = out.data.toList ++ memberBytes p m := by
  rw [memberInto, hput, toList_push, stringInto_toList]
  simp [memberBytes]

/-- `fieldBytes f` after `out`. -/
def fieldInto (out : ByteArray) : Field → ByteArray
  | .str s => stringInto out s
  | .nats ns => seqInto 91 93 natInto out ns
  | .tag k => seqInto 123 125 (memberInto fun o (_ : Unit) => nullInto o) out [(k, ())]
  | .other => nullInto out

/-- `fieldInto` appends the bytes of `fieldBytes`. -/
theorem fieldInto_toList (out : ByteArray) (f : Field) :
    (fieldInto out f).data.toList = out.data.toList ++ fieldBytes f := by
  cases f with
  | str s => exact stringInto_toList out s
  | nats ns => exact seqInto_toList natInto_toList 91 93 out ns
  | tag k =>
    exact seqInto_toList (memberInto_toList fun o _ => nullInto_toList o) 123 125 out [(k, ())]
  | other => exact nullInto_toList out

/-- `valueBytes v` after `out`. -/
def valueInto (out : ByteArray) : Value → ByteArray
  | .obj fs => seqInto 123 125 (memberInto fieldInto) out fs
  | .arr fs => seqInto 91 93 fieldInto out fs
  | .null => nullInto out

/-- `valueInto` appends the bytes of `valueBytes`. -/
theorem valueInto_toList (out : ByteArray) (v : Value) :
    (valueInto out v).data.toList = out.data.toList ++ valueBytes v := by
  cases v with
  | obj fs => exact seqInto_toList (memberInto_toList fieldInto_toList) 123 125 out fs
  | arr fs => exact seqInto_toList fieldInto_toList 91 93 out fs
  | null => exact nullInto_toList out

/-- The bytes of a header in a byte array. -/
def write (h : Header) : ByteArray := seqInto 123 125 (memberInto valueInto) .empty h

/-- `write` writes the bytes of `bytes`. -/
theorem write_toList (h : Header) : (write h).data.toList = bytes h := by
  rw [write, seqInto_toList (memberInto_toList valueInto_toList)]
  rfl

end Header
end TorchLean.Checkpoint.Safetensors

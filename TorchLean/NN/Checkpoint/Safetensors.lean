/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint.Safetensors.Header
public import TorchLean.Tensor.List.Nodup
public import TorchLean.NN.Checkpoint.Format
public import TorchLean.Tensor.Bytes
public import TorchLean.Tensor.Shape.Coord
public import TorchLean.NN.Checkpoint.Blocks
public import FloatLib.Floats.Formats.BinaryInterchange.KernelPath.Exact
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public import FloatLib.Numerics.Exact.Dyadic.Order

/-!
# Safetensors files

A safetensors file (Hugging Face's format, read and written by `safetensors.torch`,
`safetensors.flax`, Candle, Burn and MLX) is an unsigned 64-bit little-endian header length `n`,
`n` bytes of a JSON header, then the tensors' bytes. The header maps each tensor's name to its
`dtype`, `shape` and `data_offsets`, a pair of byte offsets into the data, and may hold a
`__metadata__` object of strings. A tensor's bytes are its elements in row-major order, each in
little-endian byte order (sub-byte types packed).

A `File` is the optional metadata and the tensors (`Entry`: name, `DType`, shape, bytes) in the
order of their data. `encode` writes a file: the header in `Header.bytes` (compact JSON, the
metadata first, then the tensors in order, each as `{"dtype":..,"shape":..,"data_offsets":..}`)
padded with spaces to a multiple of 8 bytes, as the Rust `safetensors` crate pads it, then the
tensors' bytes one after another. `decode` reads any file that the format allows, with
`Header.read` for the JSON, and checks what the crate's reader checks (`read_metadata` and
`Metadata::validate` of `safetensors` 0.8.0): the header length is at most `maxHeader`
(100,000,000 bytes) and inside the file, the header is the JSON of a header, the tensors sorted by
their offsets cover the data exactly, with no gap, overlap or trailing byte, each tensor's byte
range has the size of its shape and dtype, and no size computation overflows 64 bits. It also
rejects, where the crate's `serde` parser would take the last one, a name or key that appears
twice, and any key of a tensor other than the three.

The round trips, for every file:

- `decode_encode`: `decode (encode f) = .ok f` for every `File.Valid` file whose header fits
  (`File.Fits`), so every list of tensors with distinct names and consistent sizes is written
  and read back exactly;
- `valid_of_decode`: every file `decode` returns is `File.Valid`, so `decode b = .ok f` and
  `f.Fits` give `decode (encode f) = .ok f`: the canonical file of anything read has the same
  content (`decode_encode_decode`);
- `encode_decode`: `encode f = b` for the file `f` that `decode` reads from a canonical `b`, one
  that `encode` writes (`Canonical`). A file written another way (other key order, whitespace,
  escapes or padding) is not canonical, and `encode (decode b)` is its canonical form, not `b`.

`convertWord` converts an element exactly between any two dtypes of whole bytes: it reads the
element's value (`Elem`, `DType.value?`: FloatLib's exact value of a float word, the integer of an
integer or Boolean word) and finds the destination word of that value (`DType.word?`: FloatLib's
rounding of a number, kept only when its value is the same), so a converted word has the value it
came from (`convertWord_same`), and an element whose value the destination does not hold is not
converted.
`Entry.convert` converts a tensor's elements; it accepts only a valid entry and returns a valid one
(`Entry.valid_convert`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors

open FloatLib.Floats.Formats.BinaryInterchange (FloatFormat)

/-- The element types of safetensors 0.8.0 (`safetensors::Dtype`). -/
inductive DType where
  | bool | f4 | f6e2m3 | f6e3m2 | u8 | i8 | f8e5m2 | f8e4m3 | f8e8m0 | f8e4m3fnuz | f8e5m2fnuz
  | i16 | u16 | f16 | bf16 | i32 | u32 | f32 | c64 | f64 | i64 | u64
  deriving DecidableEq, Repr, Inhabited

namespace DType

/-- The name of a dtype in a header. -/
def name : DType → String
  | .bool => "BOOL" | .f4 => "F4" | .f6e2m3 => "F6_E2M3" | .f6e3m2 => "F6_E3M2" | .u8 => "U8"
  | .i8 => "I8" | .f8e5m2 => "F8_E5M2" | .f8e4m3 => "F8_E4M3" | .f8e8m0 => "F8_E8M0"
  | .f8e4m3fnuz => "F8_E4M3FNUZ" | .f8e5m2fnuz => "F8_E5M2FNUZ" | .i16 => "I16" | .u16 => "U16"
  | .f16 => "F16" | .bf16 => "BF16" | .i32 => "I32" | .u32 => "U32" | .f32 => "F32"
  | .c64 => "C64" | .f64 => "F64" | .i64 => "I64" | .u64 => "U64"

/-- The bits of one element (`Dtype::bitsize`). A Boolean takes a byte. -/
def bits : DType → Nat
  | .f4 => 4 | .f6e2m3 | .f6e3m2 => 6
  | .bool | .u8 | .i8 | .f8e5m2 | .f8e4m3 | .f8e8m0 | .f8e4m3fnuz | .f8e5m2fnuz => 8
  | .i16 | .u16 | .f16 | .bf16 => 16
  | .i32 | .u32 | .f32 => 32
  | .c64 | .f64 | .i64 | .u64 => 64

/-- Every dtype. -/
def all : List DType :=
  [.bool, .f4, .f6e2m3, .f6e3m2, .u8, .i8, .f8e5m2, .f8e4m3, .f8e8m0, .f8e4m3fnuz, .f8e5m2fnuz,
    .i16, .u16, .f16, .bf16, .i32, .u32, .f32, .c64, .f64, .i64, .u64]

/-- The dtype of a header name. -/
def ofName? (s : String) : Option DType := all.find? (·.name == s)

/-- Every dtype is read back from its name. -/
theorem ofName?_name (d : DType) : ofName? d.name = some d := by
  cases d <;> rfl

end DType

/-- One tensor of a file: its name, dtype, shape and bytes. -/
structure Entry where
  /-- The tensor's key in the header. -/
  name : String
  /-- Its element type. -/
  dtype : DType
  /-- Its dimensions, outermost first. -/
  shape : List Nat
  /-- Its elements in row-major order, each little-endian. -/
  data : ByteArray
  deriving DecidableEq, Inhabited

/-- A safetensors file: the optional `__metadata__` strings and the tensors in the order of their
bytes. -/
structure File where
  /-- The `__metadata__` object, its members in order. -/
  metadata : Option (List (String × String)) := none
  /-- The tensors, in the order of their data. -/
  entries : List Entry
  deriving DecidableEq, Inhabited

/-- The largest header length readers accept (`MAX_HEADER_SIZE`). -/
def maxHeader : Nat := 100000000

/-- Whether multiplying the dimensions one after another from `acc` stays below `2 ^ 64`, as the
reader's checked products must. -/
def productFits (acc : Nat) : List Nat → Bool
  | [] => true
  | d :: ds => acc * d < 2 ^ 64 && productFits (acc * d) ds

namespace Entry

/-- What the format requires of one tensor: dimensions that are 64-bit numbers whose products do
not overflow, a bit count below `2 ^ 64`, and a byte count of the elements' bits. -/
structure Valid (e : Entry) : Prop where
  /-- Every dimension is a 64-bit number. -/
  dims : ∀ d ∈ e.shape, d < 2 ^ 64
  /-- The running products of the dimensions do not overflow 64 bits. -/
  product : productFits 1 e.shape = true
  /-- The bit count does not overflow 64 bits. -/
  bitsFit : Shape.size e.shape * e.dtype.bits < 2 ^ 64
  /-- The bytes hold exactly the elements' bits. -/
  size : Shape.size e.shape * e.dtype.bits = 8 * e.data.size

/-- `Entry.Valid` is decided by its four checks. -/
instance (e : Entry) : Decidable e.Valid :=
  decidable_of_iff ((∀ d ∈ e.shape, d < 2 ^ 64) ∧ productFits 1 e.shape = true ∧
      Shape.size e.shape * e.dtype.bits < 2 ^ 64 ∧
      Shape.size e.shape * e.dtype.bits = 8 * e.data.size)
    ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩, fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩

end Entry

namespace File

/-- The tensor names of a file. -/
def names (f : File) : List String := f.entries.map (·.name)

/-- The number of data bytes of a file. -/
def dataSize (f : File) : Nat := (f.entries.map (·.data.size)).sum

/-- What the format requires of a file: distinct tensor names other than `__metadata__`,
distinct metadata keys, valid tensors, and data offsets below `2 ^ 64`. -/
structure Valid (f : File) : Prop where
  /-- No two tensors share a name. -/
  nodup : f.names.Nodup
  /-- No tensor is named `__metadata__`. -/
  noMetadataName : "__metadata__" ∉ f.names
  /-- No two metadata entries share a key. -/
  metadataNodup : ∀ m, f.metadata = some m → (m.map (·.1)).Nodup
  /-- Every tensor is valid. -/
  entries : ∀ e ∈ f.entries, e.Valid
  /-- The data offsets are 64-bit numbers. -/
  dataSize : f.dataSize < 2 ^ 64

/-- `File.Valid` is decided by its five checks, the distinct names and keys by `nodupB` (linear in
their number). -/
instance (f : File) : Decidable f.Valid :=
  decidable_of_iff (TorchLean.List.nodupB f.names = true ∧ "__metadata__" ∉ f.names ∧
      (∀ m, f.metadata = some m → TorchLean.List.nodupB (m.map (·.1)) = true) ∧
      (∀ e ∈ f.entries, e.Valid) ∧ f.dataSize < 2 ^ 64) <| by
    simp only [TorchLean.List.nodupB_iff]
    exact ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩⟩

end File

/-! ## Writing -/

/-- The header fields of a tensor whose bytes start at `start`. -/
def infoFields (e : Entry) (start : Nat) : Fields :=
  [("dtype", .str e.dtype.name), ("shape", .nats e.shape),
    ("data_offsets", .nats [start, start + e.data.size])]

/-- The header members of tensors whose bytes start at `start`, one after another. -/
def members : Nat → List Entry → Header
  | _, [] => []
  | start, e :: es => (e.name, .obj (infoFields e start)) :: members (start + e.data.size) es

/-- The header member of the metadata, if any. -/
def metadataMembers : Option (List (String × String)) → Header
  | none => []
  | some m => [("__metadata__", .obj (m.map fun kv => (kv.1, .str kv.2)))]

namespace File

/-- The header of a file: the metadata, then the tensors in order. -/
def header (f : File) : Header := metadataMembers f.metadata ++ members 0 f.entries

/-- The spaces that pad `n` header bytes to a multiple of 8. -/
def padding (n : Nat) : Nat := (8 - n % 8) % 8

/-- The header bytes of a file, padded with spaces to a multiple of 8. -/
def headerBytes (f : File) : Json.Bytes :=
  Header.bytes f.header ++ List.replicate (padding (Header.bytes f.header).length) 32

/-- `count` spaces after `out`. -/
def pushSpaces (out : ByteArray) : Nat → ByteArray
  | 0 => out
  | k + 1 => pushSpaces (out.push 32) k

/-- The header bytes of a file in a byte array (`headerArray_eq`). -/
def headerArray (f : File) : ByteArray :=
  let h := Header.write f.header
  pushSpaces h (padding h.size)

private theorem pushSpaces_toList (out : ByteArray) (k : Nat) :
    (pushSpaces out k).data.toList = out.data.toList ++ List.replicate k 32 := by
  induction k generalizing out with
  | zero => simp [pushSpaces]
  | succ k ih => rw [pushSpaces, ih, Json.toList_push, List.replicate_succ]; simp

/-- `headerArray` holds the bytes of `headerBytes`. -/
theorem headerArray_eq (f : File) : f.headerArray = ⟨f.headerBytes.toArray⟩ := by
  apply ByteArray.ext
  apply Array.toList_inj.mp
  have hw := Header.write_toList f.header
  have hs : (Header.write f.header).size = (Header.bytes f.header).length := by
    rw [← hw]; rfl
  simp only [headerArray, pushSpaces_toList, hw, hs, headerBytes]

/-- The header is at most `maxHeader` bytes, as readers require. -/
def Fits (f : File) : Prop := f.headerBytes.length ≤ maxHeader

/-- `File.Fits` compares the size of `headerArray` with `maxHeader`. -/
instance (f : File) : Decidable f.Fits :=
  decidable_of_iff (f.headerArray.size ≤ maxHeader) <| by
    rw [headerArray_eq]; rfl

end File

/-- The bytes of a file: the header length, the header, the data, in one array of their size. -/
def encode (f : File) : ByteArray :=
  let h := f.headerArray
  f.entries.foldl (fun out e => out ++ e.data)
    (Bytes.pushWordLE (ByteArray.emptyWithCapacity (8 + h.size + f.dataSize)) 8 h.size ++ h)

/-! ## Reading -/

/-- What the header says of one tensor. -/
structure Info where
  /-- The tensor's key. -/
  name : String
  /-- Its dtype. -/
  dtype : DType
  /-- Its dimensions. -/
  shape : List Nat
  /-- The first byte of its data, counted from the end of the header. -/
  start : Nat
  /-- The byte after its data. -/
  stop : Nat
  deriving DecidableEq, Inhabited

/-- The dtype name of a `dtype` field: a string, or `serde`'s one-key form `{"F32":null}`. -/
def dtypeName? : Field → Option String
  | .str d | .tag d => some d
  | _ => none

/-- The tensor `name` from the fields of its header member: distinct keys, among them `dtype` (a
known dtype name), `shape` (an array of dimensions) and `data_offsets` (two offsets), in any
order; the values of other keys are ignored. -/
def fieldsInfo (name : String) (fs : Fields) : Except String Info :=
  if TorchLean.List.nodupB (fs.map (·.1)) then
    match (fs.lookup "dtype").bind dtypeName?, fs.lookup "shape", fs.lookup "data_offsets" with
    | some d, some (.nats shape), some (.nats [start, stop]) =>
      match DType.ofName? d with
      | some dtype => .ok { name, dtype, shape, start, stop }
      | none => .error s!"safetensors: tensor `{name}` has the unknown dtype {d.quote}"
    | _, _, _ => .error s!"safetensors: tensor `{name}` needs a dtype name, a shape array and \
        two data offsets"
  else .error s!"safetensors: tensor `{name}` has a key twice"

/-- The fields of a tensor's header member: an object, or the array `[dtype, shape, data_offsets]`
(`serde`'s sequence form of a struct). -/
def tensorFields (name : String) : Value → Except String Fields
  | .obj fs => .ok fs
  | .arr [d, s, o] => .ok [("dtype", d), ("shape", s), ("data_offsets", o)]
  | .arr _ => .error s!"safetensors: tensor `{name}` as an array must hold its dtype, shape and \
      data offsets"
  | .null => .error s!"safetensors: tensor `{name}` must be an object"

/-- The tensor of a header member. -/
def memberInfo (m : String × Value) : Except String Info := do
  fieldsInfo m.1 (← tensorFields m.1 m.2)

/-- The metadata from the fields of `__metadata__`: distinct keys, each with a string. -/
def metadataFields (fs : Fields) : Except String (List (String × String)) :=
  if TorchLean.List.nodupB (fs.map (·.1)) then
    fs.mapM fun kv => match kv.2 with
      | .str s => .ok (kv.1, s)
      | _ => .error s!"safetensors: metadata `{kv.1}` must be a string"
  else .error "safetensors: a metadata key appears twice"

/-- The metadata of the value of `__metadata__`: an object of strings, or none for `null`. -/
def metadataOf : Value → Except String (Option (List (String × String)))
  | .null => .ok none
  | .obj fs => (metadataFields fs).map some
  | .arr _ => .error "safetensors: __metadata__ must be an object of strings"

/-- The metadata and the tensors of a header whose names are distinct. -/
def classify (h : Header) : Except String (Option (List (String × String)) × List Info) :=
  if TorchLean.List.nodupB (h.map (·.1)) then
    match ((h.lookup "__metadata__").mapM metadataOf).map Option.join,
        (h.filter (·.1 != "__metadata__")).mapM memberInfo with
    | .ok md, .ok infos => .ok (md, infos)
    | .error e, _ => .error e
    | _, .error e => .error e
  else .error "safetensors: a tensor name appears twice"

/-- The order of tensors by their offsets, the start first (`sort_by_key(data_offsets)`). -/
def before (a b : Info) : Bool := a.start < b.start || (a.start == b.start && a.stop ≤ b.stop)

/-- The checks of one tensor beyond its place: 64-bit offsets and dimensions, products that do not
overflow, whole bytes, and a byte range of the size of its elements. -/
def checkInfo (i : Info) : Except String Unit :=
  if ¬ (i.start ≤ i.stop) then .error s!"safetensors: invalid offset for tensor `{i.name}`"
  else if ¬ (i.stop < 2 ^ 64 ∧ ∀ d ∈ i.shape, d < 2 ^ 64) then
    .error s!"safetensors: tensor `{i.name}` has a number that does not fit in 64 bits"
  else if ¬ (productFits 1 i.shape = true ∧ Shape.size i.shape * i.dtype.bits < 2 ^ 64) then
    .error "safetensors: overflow computing buffer size from shape and/or element type"
  else if ¬ (Shape.size i.shape * i.dtype.bits = 8 * (i.stop - i.start)) then
    .error s!"safetensors: tensor `{i.name}`: shape and dtype do not match its byte range"
  else .ok ()

/-- Check tensors sorted by offset, the first starting at `pos`: each starts where the one before
stops and passes `checkInfo`. Returns where the last one stops. -/
def layout : Nat → List Info → Except String Nat
  | pos, [] => .ok pos
  | pos, i :: is =>
    if i.start = pos then
      match checkInfo i with
      | .ok () => layout i.stop is
      | .error e => .error e
    else .error s!"safetensors: invalid offset for tensor `{i.name}`"

/-- The tensor of an info whose data starts at byte `base` of `b`. -/
def sliceOf (b : ByteArray) (base : Nat) (i : Info) : Entry :=
  { name := i.name, dtype := i.dtype, shape := i.shape,
    data := b.extract (base + i.start) (base + i.stop) }

/-- Read a file, or say what the format forbids in it. -/
def decode (b : ByteArray) : Except String File :=
  if b.size < 8 then .error "safetensors: header too small"
  else
    let n := Bytes.wordFromLE b 0 8
    if maxHeader < n then .error "safetensors: header too large"
    else if b.size < 8 + n then .error "safetensors: invalid header length"
    else
      match Header.read (b.extract 8 (8 + n)) with
      | none => .error "safetensors: the header is not the JSON of a safetensors header"
      | some h =>
        match classify h with
        | .error e => .error e
        | .ok (metadata, infos) =>
          let sorted := infos.mergeSort before
          match layout 0 sorted with
          | .error e => .error e
          | .ok stop =>
            if 8 + n + stop = b.size then
              .ok { metadata, entries := sorted.map (sliceOf b (8 + n)) }
            else .error "safetensors: incomplete metadata, file not fully covered"

/-! ## The round trip -/

private theorem emptyWithCapacity_eq (c : Nat) : ByteArray.emptyWithCapacity c = .empty := rfl

private theorem extract_mid (a b c : ByteArray) : (a ++ b ++ c).extract a.size
    (a.size + b.size) = b := by
  rw [ByteArray.extract_append, ByteArray.extract_append_eq_right rfl rfl]
  have : (c.extract (a.size - (a ++ b).size) (a.size + b.size - (a ++ b).size)) = .empty := by
    rw [ByteArray.extract_eq_empty_iff, ByteArray.size_append]; omega
  rw [this, ByteArray.append_empty]

/-- The tensors of `members start es`, with their offsets. -/
def infosFrom : Nat → List Entry → List Info
  | _, [] => []
  | start, e :: es =>
    { name := e.name, dtype := e.dtype, shape := e.shape, start, stop := start + e.data.size } ::
      infosFrom (start + e.data.size) es

private theorem fieldsInfo_infoFields (e : Entry) (start : Nat) :
    fieldsInfo e.name (infoFields e start) =
      .ok { name := e.name, dtype := e.dtype, shape := e.shape, start := start,
            stop := start + e.data.size } := by
  have hk : TorchLean.List.nodupB ((infoFields e start).map (·.1)) = true :=
    TorchLean.List.nodupB_iff.mpr (by simp [infoFields])
  rw [fieldsInfo, ite_eq_left hk]
  simp [infoFields, List.lookup, dtypeName?, DType.ofName?_name]

private theorem memberInfo_obj (n : String) (fs : Fields) :
    memberInfo (n, .obj fs) = fieldsInfo n fs := rfl

private theorem mapM_members (start : Nat) (es : List Entry) :
    (members start es).mapM memberInfo = .ok (infosFrom start es) := by
  induction es generalizing start with
  | nil => rfl
  | cons e es ih =>
    simp only [members, infosFrom, List.mapM_cons, memberInfo_obj, fieldsInfo_infoFields, ih]
    rfl

private theorem names_members (start : Nat) (es : List Entry) :
    (members start es).map (·.1) = es.map (·.name) := by
  induction es generalizing start with
  | nil => rfl
  | cons e es ih => simp [members, ih]

private theorem metadataFields_ok (m : List (String × String)) (h : (m.map (·.1)).Nodup) :
    metadataFields (m.map fun kv => (kv.1, Field.str kv.2)) = .ok m := by
  have hm : (m.map fun kv => (kv.1, Field.str kv.2)).map (·.1) = m.map (·.1) := by simp
  have hk : TorchLean.List.nodupB ((m.map fun kv => (kv.1, Field.str kv.2)).map (·.1)) = true := by
    rw [hm]; exact TorchLean.List.nodupB_iff.mpr h
  rw [metadataFields, ite_eq_left hk]
  clear hk hm h
  induction m with
  | nil => rfl
  | cons kv m ih =>
    simp only [List.map_cons, List.mapM_cons]
    rw [ih]
    rfl

private theorem metadataOf_ok (m : List (String × String)) (h : (m.map (·.1)).Nodup) :
    metadataOf (.obj (m.map fun kv => (kv.1, Field.str kv.2))) = .ok (some m) := by
  rw [metadataOf, metadataFields_ok m h]
  rfl

private theorem lookup_members_none (start : Nat) (es : List Entry)
    (h : "__metadata__" ∉ es.map (·.name)) :
    (members start es).lookup "__metadata__" = none := by
  induction es generalizing start with
  | nil => rfl
  | cons e es ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [members, List.lookup]
    rw [show ("__metadata__" == e.name) = false from by simp [h.1]]
    exact ih _ h.2

private theorem filter_members (start : Nat) (es : List Entry) (h : "__metadata__" ∉ es.map
    (·.name)) :
    (members start es).filter (·.1 != "__metadata__") = members start es := by
  rw [List.filter_eq_self]
  intro m hm
  have : m.1 ∈ (members start es).map (·.1) := List.mem_map_of_mem hm
  rw [names_members] at this
  simp only [bne_iff_ne, ne_eq]
  rintro heq
  exact h (heq ▸ this)

private theorem classify_header (f : File) (hf : f.Valid) :
    classify f.header = .ok (f.metadata, infosFrom 0 f.entries) := by
  have hnames : (f.header.map (·.1)) =
      (metadataMembers f.metadata).map (·.1) ++ f.names := by
    simp [File.header, names_members, File.names]
  have hlookup := lookup_members_none 0 f.entries hf.noMetadataName
  have hfilter := filter_members 0 f.entries hf.noMetadataName
  unfold classify
  cases hm : f.metadata with
  | none =>
    have hnodup : TorchLean.List.nodupB (f.header.map (·.1)) = true := by
      rw [TorchLean.List.nodupB_iff, hnames, hm]; exact hf.nodup
    rw [ite_eq_left hnodup]
    simp only [File.header, hm, metadataMembers, List.nil_append, hlookup, hfilter, mapM_members]
    rfl
  | some m =>
    have hnodup : TorchLean.List.nodupB (f.header.map (·.1)) = true := by
      rw [TorchLean.List.nodupB_iff, hnames, hm]
      simp only [metadataMembers, List.map_cons, List.map_nil, List.singleton_append,
        List.nodup_cons]
      exact ⟨hf.noMetadataName, hf.nodup⟩
    rw [ite_eq_left hnodup]
    simp only [File.header, hm, metadataMembers, List.singleton_append, List.lookup,
      beq_self_eq_true, Option.mapM_some, metadataOf_ok m (hf.metadataNodup m hm)]
    rw [List.filter_cons]
    simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, hfilter, mapM_members]
    rfl

private theorem infosFrom_start_le (start : Nat) (es : List Entry) :
    ∀ i ∈ infosFrom start es, start ≤ i.start ∧ i.start ≤ i.stop := by
  induction es generalizing start with
  | nil => simp [infosFrom]
  | cons e es ih =>
    intro i hi
    simp only [infosFrom, List.mem_cons] at hi
    rcases hi with rfl | hi
    · simp
    · have := ih _ i hi; omega

private theorem pairwise_infosFrom (start : Nat) (es : List Entry) :
    (infosFrom start es).Pairwise (fun a b => before a b = true) := by
  induction es generalizing start with
  | nil => simp [infosFrom]
  | cons e es ih =>
    simp only [infosFrom, List.pairwise_cons]
    refine ⟨fun j hj => ?_, ih _⟩
    have := infosFrom_start_le _ es j hj
    simp only [before, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq]
    omega

private theorem sort_infosFrom (es : List Entry) :
    (infosFrom 0 es).mergeSort before = infosFrom 0 es :=
  List.mergeSort_of_pairwise (pairwise_infosFrom 0 es)

private theorem layout_infosFrom (start : Nat) (es : List Entry) (hv : ∀ e ∈ es, e.Valid)
    (hbound : start + (es.map (·.data.size)).sum < 2 ^ 64) :
    layout start (infosFrom start es) = .ok (start + (es.map (·.data.size)).sum) := by
  induction es generalizing start with
  | nil => simp [infosFrom, layout]
  | cons e es ih =>
    have he := hv e (by simp)
    simp only [List.map_cons, List.sum_cons] at hbound
    have hcheck : checkInfo
        { name := e.name, dtype := e.dtype, shape := e.shape, start := start,
          stop := start + e.data.size } = .ok () := by
      simp only [checkInfo, Nat.add_sub_cancel_left]
      rw [ite_eq_right (fun h => h (by omega)), ite_eq_right (fun h => h ⟨by omega, he.dims⟩),
        ite_eq_right (fun h => h ⟨he.product, he.bitsFit⟩), ite_eq_right (fun h => h he.size)]
    simp only [infosFrom, layout, ↓reduceIte, hcheck]
    rw [ih (start + e.data.size) (fun e' he' => hv e' (by simp [he'])) (by omega)]
    simp [Nat.add_assoc]

private theorem slices_infosFrom (x y : ByteArray) (base start : Nat) (es : List Entry)
    (hx : x.size = base + start) :
    (infosFrom start es).map (sliceOf (x ++ Blocks.putItems Entry.data es ++ y) base) = es := by
  induction es generalizing x start with
  | nil => rfl
  | cons e es ih =>
    simp only [infosFrom, List.map_cons, List.cons.injEq]
    constructor
    · simp only [sliceOf]
      have : x ++ Blocks.putItems Entry.data (e :: es) ++ y =
          x ++ e.data ++ (Blocks.putItems Entry.data es ++ y) := by
        simp [Blocks.putItems_cons, ByteArray.append_assoc]
      rw [this, show base + start = x.size from hx.symm,
        show base + (start + e.data.size) = x.size + e.data.size by omega, extract_mid]
    · have := ih (x ++ e.data) (start + e.data.size) (by rw [ByteArray.size_append, hx]; omega)
      have h2 : x ++ Blocks.putItems Entry.data (e :: es) ++ y =
          x ++ e.data ++ Blocks.putItems Entry.data es ++ y := by
        simp [Blocks.putItems_cons, ByteArray.append_assoc]
      rw [h2]
      exact this

private theorem getElem!_append_left {a b : ByteArray} {i : Nat} (h : i < a.size) :
    (a ++ b)[i]! = a[i]! := by
  rw [getElem!_pos (a ++ b) i (by rw [ByteArray.size_append]; omega), getElem!_pos a i h,
    ByteArray.getElem_append_left h]

/-- `decode` reads back every valid file whose header fits. -/
theorem decode_encode (f : File) (hf : f.Valid) (hfits : f.Fits) : decode (encode f) = .ok f := by
  have hlen : f.headerBytes.length ≤ maxHeader := hfits
  have henc : encode f = Bytes.pushWordLE .empty 8 f.headerBytes.length ++
      ⟨f.headerBytes.toArray⟩ ++ Blocks.putItems Entry.data f.entries := by
    unfold encode
    dsimp only
    rw [File.headerArray_eq, emptyWithCapacity_eq,
      show (⟨f.headerBytes.toArray⟩ : ByteArray).size = f.headerBytes.length by
        simp [ByteArray.size]]
    exact Blocks.foldl_append_put _ _ _
  have hW : (Bytes.pushWordLE .empty 8 f.headerBytes.length).size = 8 := by simp
  have hHb : (⟨f.headerBytes.toArray⟩ : ByteArray).size = f.headerBytes.length := by
    simp [ByteArray.size]
  have hD : (Blocks.putItems Entry.data f.entries).size = f.dataSize := Blocks.size_putItems _ _
  have hsize : (encode f).size = 8 + f.headerBytes.length + f.dataSize := by
    rw [henc, ByteArray.size_append, ByteArray.size_append, hW, hHb, hD]
  have hword : Bytes.wordFromLE (encode f) 0 8 = f.headerBytes.length := by
    rw [henc, ByteArray.append_assoc,
      Bytes.wordFromLE_congr (b := Bytes.pushWordLE .empty 8 f.headerBytes.length)
        (fun i hi => getElem!_append_left (by rw [hW]; omega))]
    have := Bytes.wordFromLE_pushWordLE ByteArray.empty 8 f.headerBytes.length
    simp only [ByteArray.size_empty] at this
    rw [this]
    exact Nat.mod_eq_of_lt (by have : maxHeader = 100000000 := rfl; omega)
  have hext : (encode f).extract 8 (8 + f.headerBytes.length) = ⟨f.headerBytes.toArray⟩ := by
    rw [henc]
    have := extract_mid (Bytes.pushWordLE .empty 8 f.headerBytes.length) ⟨f.headerBytes.toArray⟩
      (Blocks.putItems Entry.data f.entries)
    rwa [hW, hHb] at this
  have hread : Header.read ⟨f.headerBytes.toArray⟩ = some f.header := Header.read_bytes _ _
  have hdata : f.dataSize < 2 ^ 64 := hf.dataSize
  have hlayout := layout_infosFrom 0 f.entries hf.entries (by simpa [File.dataSize] using hdata)
  have hslices := slices_infosFrom
    (Bytes.pushWordLE .empty 8 f.headerBytes.length ++ ⟨f.headerBytes.toArray⟩) .empty
    (8 + f.headerBytes.length) 0 f.entries (by rw [ByteArray.size_append, hW, hHb]; omega)
  rw [ByteArray.append_empty, ← henc] at hslices
  unfold decode
  dsimp only
  rw [hword, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), hext]
  simp only [hread, classify_header f hf, sort_infosFrom, hlayout]
  rw [ite_eq_left (by simp only [Nat.zero_add]; rw [hsize]; rfl), hslices]

/-- The files that `encode` writes: valid files whose header fits. -/
def Canonical (b : ByteArray) : Prop := ∃ f, f.Valid ∧ f.Fits ∧ encode f = b

/-- A canonical file is the encoding of what `decode` reads from it. -/
theorem encode_decode {b : ByteArray} (hb : Canonical b) :
    ∃ f, decode b = .ok f ∧ encode f = b := by
  obtain ⟨f, hf, hfits, rfl⟩ := hb
  exact ⟨f, decode_encode f hf hfits, rfl⟩

/-- `encode` is injective on valid files whose header fits. -/
theorem encode_injective {f g : File} (hf : f.Valid) (hfits : f.Fits) (hg : g.Valid)
    (hgfits : g.Fits) (h : encode f = encode g) : f = g := by
  have := decode_encode f hf hfits
  rw [h, decode_encode g hg hgfits] at this
  exact (Except.ok.inj this).symm

/-! ## What `decode` returns -/

private theorem fieldsInfo_name {n : String} {fs : Fields} {i : Info}
    (h : fieldsInfo n fs = .ok i) :
    i.name = n := by
  unfold fieldsInfo at h
  split at h
  · split at h
    · split at h
      · cases h; rfl
      · cases h
    · cases h
  · cases h

private theorem memberInfo_name {m : String × Value} {i : Info} (h : memberInfo m = .ok i) :
    i.name = m.1 := by
  unfold memberInfo at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · exact fieldsInfo_name h

/-- The results of a `mapM` keep a key of the inputs that every step keeps. -/
private theorem mapM_keys {α β : Type} {g : α → Except String β} (key : α → String)
    (key' : β → String)
    (hg : ∀ x y, g x = .ok y → key' y = key x) :
    ∀ {l : List α} {r : List β}, l.mapM g = .ok r → r.map key' = l.map key
  | [], r, h => by cases h; rfl
  | x :: l, r, h => by
    simp only [List.mapM_cons, bind, Except.bind] at h
    split at h
    · cases h
    · next y hy =>
      split at h
      · cases h
      · next ys hys =>
        cases h
        simp [hg x y hy, mapM_keys key key' hg hys]

private theorem metadataFields_keys {fs : Fields} {mm : List (String × String)}
    (h : metadataFields fs = .ok mm) : (mm.map (·.1)).Nodup := by
  unfold metadataFields at h
  split at h
  · next hk =>
    have := mapM_keys (·.1) (·.1) (fun x y hy => by
      revert hy; split <;> intro hy <;> cases hy; rfl) h
    rw [this]
    exact TorchLean.List.nodupB_iff.mp hk
  · cases h

private theorem metadataOf_keys {v : Value} {mm : List (String × String)}
    (h : metadataOf v = .ok (some mm)) : (mm.map (·.1)).Nodup := by
  cases v with
  | null => cases h
  | arr _ => cases h
  | obj fs =>
    simp only [metadataOf] at h
    cases hr : metadataFields fs with
    | error e => rw [hr] at h; cases h
    | ok r =>
      rw [hr] at h
      simp only [Except.map, Except.ok.injEq, Option.some.injEq] at h
      subst h
      exact metadataFields_keys hr

private theorem classify_ok {h : Header} {m : Option (List (String × String))} {infos : List Info}
    (hc : classify h = .ok (m, infos)) :
    (infos.map (·.name)).Nodup ∧ "__metadata__" ∉ infos.map (·.name) ∧
      ∀ mm, m = some mm → (mm.map (·.1)).Nodup := by
  unfold classify at hc
  split at hc
  · next hnodup =>
    have hnodup := TorchLean.List.nodupB_iff.mp hnodup
    split at hc
    · next md is hmd his =>
      simp only [Except.ok.injEq, Prod.mk.injEq] at hc
      obtain ⟨rfl, rfl⟩ := hc
      have hnames := mapM_keys (g := memberInfo) (fun x => x.1) (·.name)
        (fun x y hy => memberInfo_name hy) his
      refine ⟨?_, ?_, ?_⟩
      · rw [hnames]
        exact hnodup.sublist ((List.filter_sublist).map _)
      · rw [hnames]
        simp
      · intro mm hmm
        subst hmm
        cases hl : h.lookup "__metadata__" with
        | none => rw [hl] at hmd; cases hmd
        | some v =>
          rw [hl, Option.mapM_some] at hmd
          cases hr : metadataOf v with
          | error e => rw [hr] at hmd; cases hmd
          | ok r =>
            rw [hr] at hmd
            simp only [Functor.map, Except.map, Except.ok.injEq] at hmd
            cases r with
            | none => cases hmd
            | some r' =>
              obtain rfl : r' = mm := Option.some.inj hmd
              exact metadataOf_keys hr
    · cases hc
    · cases hc
  · cases hc

private theorem checkInfo_ok {i : Info} (h : checkInfo i = .ok ()) :
    i.start ≤ i.stop ∧ i.stop < 2 ^ 64 ∧ (∀ d ∈ i.shape, d < 2 ^ 64) ∧
      productFits 1 i.shape = true ∧ Shape.size i.shape * i.dtype.bits < 2 ^ 64 ∧
      Shape.size i.shape * i.dtype.bits = 8 * (i.stop - i.start) := by
  unfold checkInfo at h
  split at h
  · cases h
  · split at h
    · cases h
    · split at h
      · cases h
      · split at h
        · cases h
        · next h1 h2 h3 h4 =>
          simp only [Classical.not_not] at h1 h2 h3 h4
          exact ⟨h1, h2.1, h2.2, h3.1, h3.2, h4⟩

private theorem layout_ok : ∀ {pos stop : Nat} {is : List Info}, layout pos is = .ok stop →
    pos ≤ stop ∧ (stop = pos ∨ stop < 2 ^ 64) ∧
      (is.map fun i => i.stop - i.start).sum = stop - pos ∧
      ∀ i ∈ is, checkInfo i = .ok () ∧ i.stop ≤ stop
  | pos, stop, [], h => by
    simp only [layout, Except.ok.injEq] at h
    subst h
    simp
  | pos, stop, i :: is, h => by
    simp only [layout] at h
    split at h
    · next hstart =>
      split at h
      · next hci =>
        obtain ⟨h1, h2, h3, h4⟩ := layout_ok h
        obtain ⟨c1, c2, -⟩ := checkInfo_ok hci
        refine ⟨by omega, Or.inr (by omega), ?_, ?_⟩
        · simp only [List.map_cons, List.sum_cons, h3]; omega
        · intro j hj
          rcases List.mem_cons.mp hj with rfl | hj
          · exact ⟨hci, h1⟩
          · exact h4 j hj
      · cases h
    · cases h

private theorem size_sliceOf {b : ByteArray} {base : Nat} {i : Info} (hi : base + i.stop ≤ b.size) :
    (sliceOf b base i).data.size = i.stop - i.start := by
  simp only [sliceOf, ByteArray.size_extract]
  omega

/-- Every file that `decode` reads is valid. -/
theorem valid_of_decode {b : ByteArray} {f : File} (h : decode b = .ok f) : f.Valid := by
  unfold decode at h
  dsimp only at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  next hdr _ =>
  split at h
  · cases h
  next md infos hc =>
  split at h
  · cases h
  next stop hl =>
  split at h
  · next hend =>
    simp only [Except.ok.injEq] at h
    subst h
    obtain ⟨hnodup, hmeta, hmm⟩ := classify_ok hc
    obtain ⟨-, hstop, hsum, hall⟩ := layout_ok hl
    have hperm := List.mergeSort_perm infos before
    have hnames : ((infos.mergeSort before).map (·.name)).Perm (infos.map (·.name)) :=
      hperm.map _
    have hsizes : ∀ i ∈ infos.mergeSort before,
        (sliceOf b (8 + Bytes.wordFromLE b 0 8) i).data.size = i.stop - i.start := by
      intro i hi
      exact size_sliceOf (by have := (hall i hi).2; omega)
    refine ⟨?_, ?_, hmm, ?_, ?_⟩
    · simp only [File.names, List.map_map]
      exact (hnames.nodup_iff).mpr hnodup
    · simp only [File.names, List.map_map]
      exact fun hm => hmeta (hnames.mem_iff.mp hm)
    · intro e he
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
      obtain ⟨c1, c2, c3, c4, c5, c6⟩ := checkInfo_ok (hall i hi).1
      exact ⟨c3, c4, c5, by rw [hsizes i hi]; exact c6⟩
    · show (((infos.mergeSort before).map (sliceOf b _)).map (·.data.size)).sum < 2 ^ 64
      rw [List.map_map, List.map_congr_left (f := (fun x => x.data.size) ∘ sliceOf b _)
        (g := fun i => i.stop - i.start) (fun i hi => hsizes i hi), hsum]
      omega
  · cases h

/-- The canonical file of what `decode` reads has the same content: when its header fits, it
decodes to the same file. -/
theorem decode_encode_decode {b : ByteArray} {f : File} (h : decode b = .ok f) (hfits : f.Fits) :
    decode (encode f) = .ok f :=
  decode_encode f (valid_of_decode h) hfits

/-! ## The values of elements, and exact conversions -/

/-- The FloatLib format of each dtype that has one: binary16, bfloat16, binary32, binary64 and the
8-bit E5M2, E4M3 (no infinity), E4M3FNUZ and E5M2FNUZ (no infinity and no negative zero). -/
def DType.format? : DType → Option FloatFormat
  | .f16 => some .binary16 | .bf16 => some .bfloat16 | .f32 => some .binary32
  | .f64 => some .binary64 | .f8e5m2 => some .e5m2 | .f8e4m3 => some .e4m3
  | .f8e4m3fnuz => some .e4m3fnuz | .f8e5m2fnuz => some .e5m2fnuz
  | _ => none

/-- The integer dtypes: `some true` for the two's complement `I8` to `I64`, `some false` for `U8`
to `U64`. -/
def DType.signed? : DType → Option Bool
  | .i8 | .i16 | .i32 | .i64 => some true
  | .u8 | .u16 | .u32 | .u64 => some false
  | _ => none

/-- The bytes a tensor of dtype `d` is copied by, one unit at a time: an element of a dtype of whole
bytes, a byte of a packed one (F4, F6). -/
def DType.unit (d : DType) : Nat := if d.bits % 8 = 0 then d.bits / 8 else 1

/-- The elements, among the first `count` of a tensor of `d`, with bits in the units `units`
(`DType.unit`, in increasing order), in increasing order and each once: the units themselves for a
dtype of whole bytes; the two elements of a byte of `F4`, and the elements of `F6_E2M3` and
`F6_E3M2` that a byte holds bits of. -/
def DType.unitElements (d : DType) (count : Nat) (units : List Nat) : List Nat := Id.run do
  let mut out := #[]
  let mut next := 0
  for k in units do
    let stop := min count ((8 * d.unit * (k + 1) - 1) / d.bits + 1)
    for e in [max next (8 * d.unit * k / d.bits):stop] do
      out := out.push e
    next := max next stop
  pure out.toList

/-- The value of one element: a number with the sign of its zero (a FloatLib dyadic), a signed
infinity, or a NaN with its sign and its fraction field read as a binary fraction (the field over
`2 ^ width`, the reading by which hardware widens and narrows a NaN). -/
inductive Elem where
  /-- A number, `-0` apart from `+0`. -/
  | num (x : FloatLib.Numerics.Dyadic)
  /-- An infinity, negative when `negative`. -/
  | inf (negative : Bool)
  /-- A NaN with its sign and its fraction. -/
  | nan (negative : Bool) (fraction : FloatLib.Numerics.Dyadic)
  deriving Repr, Inhabited

namespace Elem

/-- Two values are the same: numbers of one rational value and one sign (so `-0` is not `+0`),
infinities of one sign, NaNs of one sign and fraction. -/
def Same : Elem → Elem → Prop
  | .num x, .num y => x.toRat = y.toRat ∧ x.negative = y.negative
  | .inf s, .inf t => s = t
  | .nan s x, .nan t y => s = t ∧ x.toRat = y.toRat
  | _, _ => False

/-- `Same` is decided by FloatLib's comparison of dyadics (`Dyadic.isEqual`), which builds no
rational. -/
instance (a b : Elem) : Decidable (a.Same b) :=
  match a, b with
  | .num x, .num y =>
    decidable_of_iff (x.isEqual y = true ∧ x.negative = y.negative) <| by
      rw [FloatLib.Numerics.Dyadic.isEqual_eq_decide, decide_eq_true_iff]; rfl
  | .inf s, .inf t => inferInstanceAs (Decidable (s = t))
  | .nan s x, .nan t y =>
    decidable_of_iff (s = t ∧ x.isEqual y = true) <| by
      rw [FloatLib.Numerics.Dyadic.isEqual_eq_decide, decide_eq_true_iff]; rfl
  | .num _, .inf _ | .num _, .nan .. | .inf _, .num _ | .inf _, .nan .. | .nan .., .num _
  | .nan .., .inf _ => isFalse nofun

/-- The value FloatLib reads from the word `w` of the format `fmt` (`KernelPath.exactValue`). -/
def ofFormat (fmt : FloatFormat) (w : Nat) : Elem :=
  match FloatLib.Floats.Formats.BinaryInterchange.KernelPath.exactValue fmt w with
  | .finite x => .num x
  | .infinity s => .inf s
  | .nan s _ fraction => .nan s ⟨false, fraction, -(fmt.fracWidth : Int)⟩

/-- The integer a number stands for, `none` when it has a fraction. -/
def integer? (x : FloatLib.Numerics.Dyadic) : Option Int :=
  let sign (n : Nat) : Int := if x.negative then -(n : Int) else n
  if 0 ≤ x.exponent then some (sign (x.significand * 2 ^ x.exponent.toNat))
  else if x.significand % 2 ^ (-x.exponent).toNat = 0 then
    some (sign (x.significand / 2 ^ (-x.exponent).toNat))
  else none

/-- The word with the sign `negative`, the exponent field `exp` and the fraction field `frac` of
the format `fmt`. -/
def fields (fmt : FloatFormat) (negative : Bool) (exp frac : Nat) : Nat :=
  (if negative then 2 ^ (fmt.expWidth + fmt.fracWidth) else 0) + exp * 2 ^ fmt.fracWidth + frac

/-- The exponent field of the NaNs of the format `fmt`, by its encoding (`FloatFormat.Encoding`):
all ones for an IEEE format and for one whose NaN is the word of all-ones fields (E4M3), zero for
one whose NaN is the word of `-0` (E4M3FNUZ, E5M2FNUZ), and `none` for a format with no NaN. -/
def nanExponent? (fmt : FloatFormat) : Option Nat :=
  match fmt.encoding with
  | .ieee | .finiteMaxNaN => some (2 ^ fmt.expWidth - 1)
  | .finiteUnsignedZero => some 0
  | .finite => none

/-- The one word of the format `fmt` that can stand for a value: the nearest-even rounding of a
number (FloatLib's `KernelPath.roundDyadic`); in a format with infinities, the all-ones exponent
with the sign of an infinity; and the sign and the fraction of a NaN, in the exponent field of
`fmt`'s NaNs (`nanExponent?`), when its fraction is a whole number of `fmt`'s bits. -/
def candidate (fmt : FloatFormat) : Elem → Option Nat
  | .num x =>
    some (FloatLib.Floats.Formats.BinaryInterchange.KernelPath.roundDyadic fmt .nearest x)
  | .inf s => if fmt.supportsInfinity then some (fields fmt s (2 ^ fmt.expWidth - 1) 0) else none
  | .nan s f => (nanExponent? fmt).bind fun exp =>
    (integer? ⟨false, f.significand, f.exponent + fmt.fracWidth⟩).map fun frac =>
      fields fmt s exp frac.toNat

end Elem

/-- The value of the element word `w` of a dtype: FloatLib's reading for a format
(`DType.format?`), the integer of the word of an integer dtype, `0` or `1` for a Boolean,
`2 ^ (w - 127)` or the NaN `255` for `F8_E8M0`, and the real part of a `C64` element whose imaginary
part is `+0`. `none` for the elements it gives no value: a Boolean byte other than `0` and `1`, a
`C64` element with another imaginary part, and the packed `F4`, `F6_E2M3` and `F6_E3M2`, whose order
in a byte the format leaves to the library. -/
def DType.value? (d : DType) (w : Nat) : Option Elem :=
  match d.format?, d.signed?, d with
  | some fmt, _, _ => some (.ofFormat fmt w)
  | none, some true, _ =>
    some (.num (if 2 ^ (d.bits - 1) ≤ w then ⟨true, 2 ^ d.bits - w, 0⟩ else ⟨false, w, 0⟩))
  | none, some false, _ => some (.num ⟨false, w, 0⟩)
  | none, none, .bool => if w ≤ 1 then some (.num ⟨false, w, 0⟩) else none
  | none, none, .f8e8m0 =>
    some (if w = 255 then .nan false ⟨false, 0, 0⟩ else .num ⟨false, 1, (w : Int) - 127⟩)
  | none, none, .c64 => if w >>> 32 = 0 then some (.ofFormat .binary32 w) else none
  | none, none, _ => none

/-- The one word of `d` that can stand for `v`: `Elem.candidate` of its format (binary32 for
`C64`), the exponent of a power of two or the NaN `255` for `F8_E8M0`, and the two's complement or
unsigned word of an integer. -/
def DType.candidate (d : DType) (v : Elem) : Option Nat :=
  match d.format?, d, v with
  | some fmt, _, v => Elem.candidate fmt v
  | none, .c64, v => Elem.candidate .binary32 v
  | none, .f8e8m0, .num x => some (x.exponent + Nat.log2 x.significand + 127).toNat
  | none, .f8e8m0, .nan .. => some 255
  | none, _, .num x =>
    (Elem.integer? x).map fun n => if n < 0 then (2 ^ d.bits + n).toNat else n.toNat
  | none, _, _ => none

/-- The word of `d` that stands for `v`, if one does: its `candidate`, kept when it is a word of
`d`'s bits whose value (`DType.value?`) is `v`. -/
def DType.word? (d : DType) (v : Elem) : Option Nat :=
  (d.candidate v).filter fun w =>
    decide (w < 2 ^ d.bits) && (d.value? w).any fun v' => decide (v'.Same v)

/-- The word of `dst` with the value of the word `w` of `src` (`DType.value?`, `DType.word?`):
`none` when `w` has no value here or its value has no `dst` word. This converts exactly between
every pair of dtypes of whole bytes: widening and narrowing integers, Booleans, every pair of
FloatLib formats, integers to and from floats, `F8_E8M0` and the `C64` of a real number. -/
def convertWord (src dst : DType) (w : Nat) : Option Nat := (src.value? w).bind dst.word?

/-- A converted word is a word of `dst`'s bits with the value of the word it came from. -/
theorem convertWord_same {src dst : DType} {w w' : Nat} (h : convertWord src dst w = some w') :
    w' < 2 ^ dst.bits ∧
      ∃ v v', src.value? w = some v ∧ dst.value? w' = some v' ∧ v'.Same v := by
  unfold convertWord DType.word? at h
  obtain ⟨v, hv, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨-, hw⟩ := Option.filter_eq_some_iff.mp h
  simp only [Bool.and_eq_true, decide_eq_true_eq, Option.any_eq_true] at hw
  obtain ⟨hlt, v', hv', hsame⟩ := hw
  exact ⟨hlt, v, v', hv, hv', hsame⟩

/-- `convertWord src dst` of every word of `src`, in a table. -/
def wordTable (src dst : DType) : Array (Option Nat) :=
  Array.ofFn (n := 2 ^ src.bits) fun w => convertWord src dst w

/-- An entry of `wordTable` is `convertWord` of its index. -/
theorem wordTable_get {src dst : DType} {w w' : Nat} (h : (wordTable src dst)[w]?.join = some w') :
    convertWord src dst w = some w' := by
  unfold wordTable at h
  by_cases hw : w < 2 ^ src.bits
  · simpa [hw] using h
  · simp [hw] at h

/-- How the elements of one tensor are converted from `src` to `dst`: word by word (`convertWord`);
through `wordTable` of a source of 8 or 16 bits; or, for a destination of 8 or 16 bits, through the
source word each destination word converts to (`inverse`: an element found there is that word's,
checked against `back`, the `wordTable` of the reverse conversion). -/
inductive Converter where
  /-- Each element by `convertWord`. -/
  | words
  /-- Each element looked up in `wordTable src dst`. -/
  | table (table : Array (Option Nat))
  /-- Each element looked up among the source words of the destination's words. -/
  | inverse (index : Std.HashMap Nat Nat) (back : Array (Option Nat))

namespace Converter

/-- The converter of a tensor of `count` elements from `src` to another dtype `dst`: a table when
the tensor has at least as many elements as the table has words, else word by word. -/
def choose (src dst : DType) (count : Nat) : Converter :=
  if src = dst then .words
  else if src.bits % 8 = 0 ∧ src.bits ≤ 16 ∧ 2 ^ src.bits ≤ count then .table (wordTable src dst)
  else if src.bits % 8 = 0 ∧ dst.bits % 8 = 0 ∧ dst.bits ≤ 16 ∧ 2 ^ dst.bits ≤ count then
    let back := wordTable dst src
    .inverse (Std.HashMap.ofList ((List.range back.size).filterMap fun y =>
      back[y]?.join.map fun x => (x, y))) back
  else .words

/-- The `dst` word of the `src` word `w`, or `none`. -/
def convert (src dst : DType) : Converter → Nat → Option Nat
  | .words, w => convertWord src dst w
  | .table t, w => t[w]?.join
  | .inverse m back, w => m[w]?.bind fun y =>
    if back[y]?.join == some w then some y else none

end Converter

/-- `Same` is symmetric. -/
theorem Elem.Same.symm {a b : Elem} (h : a.Same b) : b.Same a := by
  cases a <;> cases b <;> simp_all [Elem.Same]

/-- What the converter of `Converter.choose` returns is what `convertWord_same` says of a converted
word: a word of `dst`'s bits with the value of the word it came from. -/
theorem Converter.convert_same {src dst : DType} {count w w' : Nat}
    (h : (Converter.choose src dst count).convert src dst w = some w') :
    w' < 2 ^ dst.bits ∧
      ∃ v v', src.value? w = some v ∧ dst.value? w' = some v' ∧ v'.Same v := by
  unfold Converter.choose at h
  split at h
  · exact convertWord_same (by simpa [Converter.convert] using h)
  split at h
  · exact convertWord_same (wordTable_get (by simpa [Converter.convert] using h))
  · split at h
    · simp only [Converter.convert, Option.bind_eq_some_iff] at h
      obtain ⟨y, -, hy⟩ := h
      split at hy
      · next hback =>
        cases hy
        obtain ⟨-, v, v', hv, hv', hsame⟩ :=
          convertWord_same (wordTable_get (beq_iff_eq.mp hback))
        refine ⟨?_, v', v, hv', hv, hsame.symm⟩
        unfold wordTable at hback
        by_cases hy : w' < 2 ^ dst.bits
        · exact hy
        · simp [hy] at hback
      · cases hy
    · exact convertWord_same (by simpa [Converter.convert] using h)

/-- Unit `k` of `data`, a tensor of `src`, as the word of a unit of `dst` (`DType.unit`): its own
word when the dtypes are equal, else its element converted exactly by `converter`
(`Converter.convert_same`); `none` when the element has no exact `dst` value. -/
def unitWord? (src dst : DType) (converter : Converter) (data : ByteArray)
    (k : Nat) : Option Nat :=
  if src = dst then some (Bytes.wordFromLE data (k * src.unit) src.unit)
  else converter.convert src dst (Bytes.wordFromLE data (k * (src.bits / 8)) (src.bits / 8))

/-- The words `word 0, …, word (n - 1)` pushed in order as units of `width` bytes, with the indices
whose word is `none` in increasing order: in eight tasks (`Task.spawn`), each of consecutive
indices, when `n` is at least `2 ^ 16`, so the conversion of a large tensor is spread over threads.
With `first`, each task stops at its first such index, so the first index listed is the first of
all. -/
def convertUnits (n width : Nat) (word : Nat → Option Nat) (first : Bool := false) :
    ByteArray × Array Nat :=
  let run (lo hi : Nat) : ByteArray × Array Nat := Id.run do
    let mut out := ByteArray.emptyWithCapacity ((hi - lo) * width)
    let mut bad := #[]
    for k in [lo:hi] do
      match word k with
      | some w => out := Bytes.pushWordLE out width w
      | none =>
        bad := bad.push k
        if first then break
    pure (out, bad)
  if n < 2 ^ 16 then run 0 n
  else
    let chunk := (n + 7) / 8
    let parts := (Array.range 8).map fun t =>
      Task.spawn fun _ => run (min n (t * chunk)) (min n ((t + 1) * chunk))
    parts.foldl (fun (out, bad) part => (out ++ part.get.1, bad ++ part.get.2))
      (ByteArray.emptyWithCapacity (n * width), #[])

/-- The bytes of `data` (elements of `src`) as elements of `dst`, when every element has an exact
`dst` value (`convertWord`); the same bytes when the dtypes are equal. An error naming the first
element with none, when the bytes are not a whole number of `src` elements, and between two dtypes
one of which is packed (F4, F6), as the format does not fix the order of their elements in a
byte. -/
def convertData (src dst : DType) (data : ByteArray) : Except String ByteArray :=
  if src = dst then .ok data
  else if src.bits % 8 ≠ 0 ∨ dst.bits % 8 ≠ 0 then
    .error s!"safetensors: no conversion between {src.name} and {dst.name}: the format does not \
      fix the order of a packed dtype's elements in a byte"
  else if data.size % (src.bits / 8) ≠ 0 then
    .error s!"safetensors: {data.size} bytes are not a whole number of {src.name} elements"
  else
    let n := data.size / (src.bits / 8)
    let converter := Converter.choose src dst n
    let (out, bad) :=
      convertUnits n (dst.bits / 8) (unitWord? src dst converter data) (first := true)
    match bad[0]? with
    | some k => .error s!"safetensors: element {k} of a {src.name} tensor has no exact {dst.name} \
        value"
    | none =>
      if out.size = n * (dst.bits / 8) then .ok out
      else .error "safetensors: the converted bytes are not those of the elements"

/-- An entry with its elements converted to `dst` (`convertData`). An error unless the entry is
valid (`Entry.Valid`: its bytes are those of its shape and dtype) and the converted bit count fits
in 64 bits, so the result is valid too (`Entry.valid_convert`). -/
def Entry.convert (e : Entry) (dst : DType) : Except String Entry := do
  unless decide e.Valid do
    throw s!"{e.name}: {e.data.size} bytes are not those of its {e.dtype.name} shape {e.shape}, \
      or its size does not fit in 64 bits"
  unless Shape.size e.shape * dst.bits < 2 ^ 64 do
    throw s!"{e.name}: {Shape.size e.shape} {dst.name} elements do not fit in 64 bits"
  let data ← (convertData e.dtype dst e.data).mapError fun err => s!"{e.name}: {err}"
  pure { e with dtype := dst, data }

private theorem bits_of_whole {d : DType} (h : d.bits % 8 = 0) :
    d.bits = 8 * (d.bits / 8) ∧ 0 < d.bits / 8 := by
  cases d <;> simp_all [DType.bits]

/-- What `convertData` returns: the same bytes at the same dtype, else, between two dtypes of whole
bytes, a whole number of `src` elements converted to as many `dst` elements. -/
private theorem convertData_ok {src dst : DType} {data out : ByteArray}
    (h : convertData src dst data = .ok out) :
    (src = dst ∧ out = data) ∨ (src.bits = 8 * (src.bits / 8) ∧ 0 < src.bits / 8 ∧
      dst.bits = 8 * (dst.bits / 8) ∧
      out.size = data.size / (src.bits / 8) * (dst.bits / 8)) := by
  unfold convertData at h
  split at h
  · next heq => exact .inl ⟨heq, by cases h; rfl⟩
  · right
    split at h
    · cases h
    · next hwhole =>
      split at h
      · cases h
      · dsimp only at h
        split at h
        · cases h
        · split at h
          · next hsize =>
            cases h
            simp only [not_or, Decidable.not_not] at hwhole
            obtain ⟨hs8, hs0⟩ := bits_of_whole hwhole.1
            obtain ⟨hd8, -⟩ := bits_of_whole hwhole.2
            exact ⟨hs8, hs0, hd8, hsize⟩
          · cases h

/-- `convert` accepts only a valid entry and returns a valid one of the same name and shape and the
dtype `dst`. -/
theorem Entry.valid_convert {e e' : Entry} {dst : DType} (h : e.convert dst = .ok e') :
    e.Valid ∧ e'.Valid ∧ e'.name = e.name ∧ e'.shape = e.shape ∧ e'.dtype = dst := by
  unfold Entry.convert at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  by_cases hv : e.Valid
  · by_cases hfit : Shape.size e.shape * dst.bits < 2 ^ 64
    · simp only [hv, hfit, decide_true, ↓reduceIte] at h
      cases hc : convertData e.dtype dst e.data with
      | error err => simp [hc, Except.mapError] at h
      | ok data =>
        simp only [hc, Except.mapError, Except.ok.injEq] at h
        subst h
        refine ⟨hv, ⟨hv.dims, hv.product, hfit, ?_⟩, rfl, rfl, rfl⟩
        rcases convertData_ok hc with ⟨heq, rfl⟩ | ⟨hs8, hs0, hd8, hsize⟩
        · rw [← heq]; exact hv.size
        · have hdata : e.data.size = Shape.size e.shape * (e.dtype.bits / 8) := by
            have hvs := hv.size
            rw [hs8, Nat.mul_left_comm] at hvs
            exact (Nat.eq_of_mul_eq_mul_left (by decide) hvs).symm
          show Shape.size e.shape * dst.bits = 8 * data.size
          calc Shape.size e.shape * dst.bits = Shape.size e.shape * (8 * (dst.bits / 8)) := by
                rw [← hd8]
            _ = 8 * (Shape.size e.shape * (dst.bits / 8)) := Nat.mul_left_comm _ _ _
            _ = 8 * data.size := by rw [hsize, hdata, Nat.mul_div_cancel _ hs0]
    · have hfit' : ¬Shape.size e.shape * dst.bits < 18446744073709551616 := hfit
      simp [hv, hfit'] at h
  · simp [hv] at h

/-! ## Files on disk -/

/-- The first thing that keeps a file from being valid with a header that fits. -/
def diagnose (f : File) : String :=
  if !TorchLean.List.nodupB f.names then "safetensors: a tensor name appears twice"
  else if "__metadata__" ∈ f.names then "safetensors: a tensor is named __metadata__"
  else if f.metadata.any (fun m => !TorchLean.List.nodupB (m.map (·.1))) then
    "safetensors: a metadata key appears twice"
  else match f.entries.find? (fun e => !decide e.Valid) with
    | some e => s!"safetensors: tensor `{e.name}` has {e.data.size} bytes, not those of its \
        {e.dtype.name} shape {e.shape}, or a size that does not fit in 64 bits"
    | none =>
      if ¬ f.dataSize < 2 ^ 64 then "safetensors: the data does not fit in 64 bits"
      else "safetensors: header too large"

/-- Why a file cannot be written, or `none` when it is valid and its header fits. -/
def problem? (f : File) : Option String :=
  if f.Valid ∧ f.Fits then none else some (diagnose f)

/-- A file with no problem is valid and its header fits. -/
theorem problem?_eq_none {f : File} (h : problem? f = none) : f.Valid ∧ f.Fits := by
  unfold problem? at h
  split at h
  · assumption
  · cases h

/-- The bytes of a file that is valid and fits, or why it cannot be written. A result reads back
as the file (`decode_encodeChecked`). -/
def encodeChecked (f : File) : Except String ByteArray :=
  match problem? f with
  | none => .ok (encode f)
  | some e => .error e

/-- The bytes `encodeChecked` returns decode to the file. -/
theorem decode_encodeChecked {f : File} {b : ByteArray} (h : encodeChecked f = .ok b) :
    decode b = .ok f := by
  unfold encodeChecked at h
  split at h
  · next hp =>
    cases h
    obtain ⟨hv, hfits⟩ := problem?_eq_none hp
    exact decode_encode f hv hfits
  · cases h

/-- Read a safetensors file (`safetensors.torch.load_file`, `safetensors.flax.load_file`,
`candle_core::safetensors::load`, `mx.load`). -/
def read (path : System.FilePath) : IO File := do
  match decode (← IO.FS.readBinFile path) with
  | .ok f => pure f
  | .error e => throw <| IO.userError s!"{path}: {e}"

/-- Write a file with `Checkpoint.writeAtomically` after checking that it is valid and fits
(`safetensors.torch.save_file`). -/
def write (path : System.FilePath) (f : File) : IO Unit := do
  let bytes ← IO.ofExcept (encodeChecked f)
  writeAtomically path fun handle => handle.write bytes

end TorchLean.Checkpoint.Safetensors

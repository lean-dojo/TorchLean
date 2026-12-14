/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.PyTorch.Import.Conventions
public import TorchLeanExamples.Interop.Safetensors
public import TorchLeanTest.Harness
public import TorchLean.NN.Subprocess
public meta import TorchLean.Tensor.Bytes
public meta import TorchLean.NN.Checkpoint.Safetensors
public meta import TorchLean.NN.PyTorch.Import.Conventions

/-!
# Safetensors against the Rust reader, PyTorch, NumPy, JAX and Hugging Face

The round trips of the format are theorems (`Checkpoint.Safetensors.decode_encode`,
`toState_fromState`); this module checks what they do not cover.

- At compile time (`#guard`): the test file of the Rust crate decodes; keys in any order,
  whitespace, `null` metadata, `serde`'s array form of a tensor and one-key form of a dtype are
  read; a key the reader does not know is ignored with any JSON value, up to `serde_json`'s nesting
  limit and in its number range (`1.7976931348623158e308` is out of it, as `serde_json` computes
  it); and each kind of malformed file is rejected with its message: a short file, a header length
  past the end or above `maxHeader`, whitespace before the header, JSON that is not a header's (a
  missing key, an unknown dtype, a number with a leading zero, a fraction or a negative number
  where a natural number belongs, a lone surrogate, an unescaped control character, invalid UTF-8,
  bytes after the JSON, nesting past the limit, a number out of range), a name, key or metadata
  key twice, offsets that overlap, leave a gap, run past the data or are reversed, trailing bytes,
  a byte range of another size than the shape's, a dimension of 64 bits or more, an overflowing
  size and a sub-byte tensor of an odd element count. Exact conversions between dtypes (floats,
  integers, Booleans, `F8_E8M0`, `C64`, and none for packed dtypes), the name patterns and a packed
  projection read and written back through a name map are checked on values, and so are the
  instances of the round trip of plain maps (`NameMap.entries_write`):
  packed `F4` and `F6_E2M3` tensors through the identity map, a repeat group that starts with a
  kept slot and two repeat groups of different depths; slots of the conventions' rendered maps;
  every convention's map of every architecture, tied and untied, reading its own file with every
  derived buffer and tied alias added, and writing no derived buffer; saves over a file whose
  tensor has another dtype (written in the file's dtype when it holds every element exactly, else
  in the state's, refused with the elements named only when neither does, or in the dtype asked
  for), the two FNUZ formats over each other, their shared NaN included, or another shape (the
  state's tensor, in the state's dtype), in the file's order with its metadata; a packed state
  refused in another dtype with its elements, not its bytes, named;
  `Entry.convert` refusing bytes of another shape; and a file built with a name twice refused by
  every read by name.
- `run`, first: every word of every dtype of 8 or 16 bits converted to every dtype of whole bytes
  converts back to itself; it converts to a dtype of 8 or 16 bits exactly when that has a word of
  its value, to that word (`valueKey`, over all the destination's words); it converts to binary32,
  binary64 and `C64` unless it is a NaN with no fraction bits, and to `I32` to `U64` when it is an
  integer of their range other than `-0`; the integers and Booleans convert to binary64 as Lean's
  `Float.ofInt` does; and whole tensors of those words (and of their binary32, binary64 and `I32`
  words) convert through the tables of `Converter` as word by word.
- `run`, through `scripts/checks/safetensors_interop.py`: a file of every dtype written by
  `safetensors.torch` (or `safetensors.numpy` without PyTorch) decodes to the bytes the writer
  reports, its canonical copy is the same file and loads bit for bit in PyTorch and JAX, and the
  tensors read into TorchLean's scalar types and written back load bit for bit. The Rust reader
  rejects every malformed file, and on the edge files of the script (`edges`, 586 headers, 542 of
  them numbers) TorchLean gives the Rust reader's verdict except where the format forbids what the
  Rust reader accepts (whitespace before the header, a key twice), which TorchLean refuses. With
  `transformers`, random two-layer GPT-2, BERT (epsilon `1e-12`) and LLaMA models (grouped-query
  attention, with and without a tied output projection) are read from their `save_pretrained`
  directories into `nn.CausalTransformer.indexed` and `nn.bert`, evaluated in binary64 and compared
  with transformers' float64 logits, then written back through the Hugging Face name map over the
  files they were read from, in those files' dtype: each is its file bit for bit, and loads with
  `from_pretrained` with every tensor equal bit for bit, the full position tables included; and
  written back as `F64` (`--save-dtype`), every tensor the file's converted exactly, full tables
  included.

These are fixed files and four small models, not all files.
-/

@[expose] public section

namespace TorchLeanTest.Interop.Safetensors

open Lean
open TorchLean
open TorchLean.Checkpoint.Safetensors
open TorchLeanTest.Harness (expect)

/-- A file of the header text `header` (its length `n?`, or its byte count) and the data `data`. -/
def mk (header : String) (data : Array UInt8) (n? : Option Nat := none) : ByteArray :=
  Bytes.pushWordLE .empty 8 (n?.getD header.utf8ByteSize) ++ header.toUTF8 ++ ⟨data⟩

/-- A file whose header bytes are `header`. -/
def mkBytes (header : Array UInt8) (data : Array UInt8) : ByteArray :=
  Bytes.pushWordLE .empty 8 header.size ++ ⟨header⟩ ++ ⟨data⟩

/-- Whether `decode` rejects `b` with a message containing `text`. -/
def rejects (b : ByteArray) (text : String) : Bool :=
  match decode b with
  | .error e => e.contains text
  | .ok _ => false

/-- The names, dtypes, shapes and byte counts `decode` reads from `b`. -/
def summary (b : ByteArray) : Option (List (String × String × List Nat × Nat)) :=
  match decode b with
  | .ok f => some (f.entries.map fun e => (e.name, e.dtype.name, e.shape, e.data.size))
  | .error _ => none

/-- One tensor's header member. -/
def info (name dtype : String) (shape : String) (start stop : Nat) : String :=
  s!"\"{name}\":\{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[{start},{stop}]}"

/-- A header of members. -/
def header (members : List String) : String := "{" ++ ",".intercalate members ++ "}"

/-- A header whose tensor `a` has a fourth key `x` with the JSON value `value`. -/
def extraKey (value : String) : String :=
  "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],\"x\":" ++ value ++ "}}"

/-- Whether `decode` reads one `F32` tensor `a` of one element from `extraKey value`. -/
def readsExtra (value : String) : Bool :=
  summary (mk (extraKey value) #[0, 0, 0, 0]) == some [("a", "F32", [1], 4)]

/-! ## Files the format allows -/

-- The test file of the Rust crate (`safetensors` 0.8.0, `tensor.rs`).
#guard summary (mk (header [info "test" "I32" "[2,2]" 0 16]) (Array.replicate 16 0)) ==
  some [("test", "I32", [2, 2], 16)]
-- Keys in any order, whitespace, metadata, tensors listed in another order than their data.
#guard summary (mk ("{ \"__metadata__\" : {\"format\":\"pt\"},\n \"b\": {\"shape\":[1], " ++
    "\"data_offsets\": [4, 8], \"dtype\":\"F32\"}, " ++ info "a" "F32" "[1]" 0 4 ++ " }   ")
    (Array.replicate 8 1)) == some [("a", "F32", [1], 4), ("b", "F32", [1], 4)]
-- Escapes and a surrogate pair in a name, a scalar, an empty tensor and a packed `F4` tensor.
#guard summary (mk (header [info "\\u00e9\\ud83d\\ude00\\n" "BOOL" "[]" 0 1,
    info "e" "U8" "[0,7]" 1 1, info "z" "F4" "[2]" 1 2]) #[1, 0x21]) ==
  some [("é😀\n", "BOOL", [], 1), ("e", "U8", [0, 7], 0), ("z", "F4", [2], 1)]
-- `null` metadata (the Rust reader's `Option`), `serde`'s array form of a tensor and its one-key
-- form of a dtype.
#guard match decode (mk ("{\"__metadata__\":null," ++ info "a" "U8" "[1]" 0 1 ++ "}")
    #[7]) with
  | .ok f => f.metadata == none && f.names == ["a"]
  | .error _ => false
#guard summary (mk ("{\"a\":[\"U8\",[2],[0,2]]," ++
    "\"b\":{\"dtype\":{\"I8\":null},\"shape\":[],\"data_offsets\":[2,3]}}")
    #[1, 2, 3]) == some [("a", "U8", [2], 2), ("b", "I8", [], 1)]
-- A key the reader does not know, with any JSON value, is ignored: strings, numbers in
-- `serde_json`'s range, literals, arrays and objects up to its nesting limit.
#guard readsExtra "\"y\""
#guard readsExtra "null"
#guard readsExtra "{\"k\":[1,-2.5e-3,true,false,null,\"\\u00e9\",{}],\"l\":0}"
#guard readsExtra "1.7e308"
#guard readsExtra "1e-99999999999"
#guard readsExtra "0e99999999999"
#guard readsExtra ("[" ++ "".pushn '[' 124 ++ "".pushn ']' 124 ++ "]")
#guard !readsExtra ("[" ++ "".pushn '[' 125 ++ "".pushn ']' 125 ++ "]")
#guard !readsExtra "1e400"
#guard !readsExtra "1e99999999999"
-- `serde_json` multiplies the binary64 of the significand by that of `10 ^ e`, which overflows
-- for the largest binary64 written with 17 digits.
#guard !readsExtra "1.7976931348623158e308"
#guard !readsExtra ("1" ++ "".pushn '0' 309)
#guard readsExtra ("1" ++ "".pushn '0' 308)
#guard !readsExtra "01"
#guard !readsExtra "1."
#guard !readsExtra "-"
#guard !readsExtra "{\"k\":1,\"k\":2}"

/-- A file with metadata whose keys need escapes, a control character in a name and three dtypes. -/
def sample : File :=
  { metadata := some [("format", "pt"), ("q\"\\\n", "v")],
    entries := [⟨"x\u0001y", .f16, [2], ⟨#[1, 2, 3, 4]⟩⟩, ⟨"z", .f4, [2], ⟨#[0x21]⟩⟩,
      ⟨"e", .u8, [0, 5], .empty⟩] }

#guard decide (decode (encode sample) = .ok sample)
#guard sample.headerBytes.length % 8 == 0
#guard encodeChecked { entries := [⟨"a", .f32, [2], ⟨#[0, 0, 0, 0]⟩⟩] } matches .error _

/-! ## Files the format forbids -/

-- Too short, a header length past the end or above the limit.
#guard rejects ⟨#[1, 0, 0]⟩ "header too small"
#guard rejects (mk "{}" #[] (n? := some 100)) "invalid header length"
#guard rejects (mk "{}" #[] (n? := some 100000001)) "header too large"
-- JSON that is not a header's.
#guard rejects (mk "garbage" #[]) "not the JSON"
#guard rejects (mk (" " ++ header [info "a" "F32" "[1]" 0 4]) #[0, 0, 0, 0]) "not the JSON"
#guard rejects (mk "{\"a\":{\"dtype\":\"F32\",\"shape\":[1]}}" #[0, 0, 0, 0]) "needs a dtype"
#guard rejects (mk "{\"a\":[\"F32\",[1]]}" #[0, 0, 0, 0]) "as an array"
#guard rejects (mk "{\"a\":null}" #[0, 0, 0, 0]) "must be an object"
#guard rejects (mk "{\"__metadata__\":[]}" #[]) "object of strings"
#guard rejects (mk (header [info "a" "F33" "[1]" 0 4]) #[0, 0, 0, 0]) "unknown dtype"
#guard rejects (mk (header [info "a" "F32" "[01]" 0 4]) #[0, 0, 0, 0]) "not the JSON"
#guard rejects (mk (header [info "a" "F32" "[1.0]" 0 4]) #[0, 0, 0, 0]) "needs a dtype"
#guard rejects (mk (header [info "a" "F32" "[-1]" 0 4]) #[0, 0, 0, 0]) "needs a dtype"
#guard rejects (mk "{\"__metadata__\":{\"x\":true}}" #[]) "must be a string"
#guard rejects (mk "{\"__metadata__\":{\"x\":{\"y\":\"z\"}}}" #[]) "must be a string"
#guard rejects (mk "{\"__metadata__\":{\"x\":[1]}}" #[]) "must be a string"
#guard rejects (mk (header [info "\\ud83d" "BOOL" "[]" 0 1]) #[1]) "not the JSON"
#guard rejects (mk (header [info "a\u0001" "BOOL" "[]" 0 1]) #[1]) "not the JSON"
#guard rejects (mkBytes #[123, 34, 0xff, 34, 58, 123, 125, 125] #[]) "not the JSON"
#guard rejects (mk (header [info "a" "BOOL" "[]" 0 1] ++ " x") #[1]) "not the JSON"
-- A name, a key or a metadata key twice.
#guard rejects (mk (header [info "a" "F32" "[1]" 0 4, info "a" "F32" "[1]" 4 8])
    (Array.replicate 8 0)) "name appears twice"
#guard rejects (mk ("{\"a\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[1]," ++
    "\"data_offsets\":[0,4]}}") #[0, 0, 0, 0]) "a key twice"
#guard rejects (mk "{\"__metadata__\":{\"k\":\"1\",\"k\":\"2\"}}" #[]) "metadata key appears twice"
-- Offsets that overlap, leave a gap, run past the data, are reversed; bytes after the data.
#guard rejects (mk (header [info "a" "F32" "[1]" 0 4, info "b" "F32" "[1]" 2 6])
    (Array.replicate 6 0)) "invalid offset"
#guard rejects (mk (header [info "a" "F32" "[1]" 0 4, info "b" "F32" "[1]" 6 10])
    (Array.replicate 10 0)) "invalid offset"
#guard rejects (mk (header [info "a" "F32" "[1]" 0 4]) #[0, 0]) "not fully covered"
#guard rejects (mk (header [info "a" "F32" "[0]" 4 0]) #[0, 0, 0, 0]) "invalid offset"
#guard rejects (mk (header [info "a" "F32" "[1]" 0 4]) #[0, 0, 0, 0, 9]) "not fully covered"
-- A byte range of another size than the shape's; numbers and sizes past 64 bits; half a byte.
#guard rejects (mk (header [info "a" "F32" "[2]" 0 4]) #[0, 0, 0, 0]) "do not match"
#guard rejects (mk (header [info "a" "U8" "[0,18446744073709551616]" 0 0]) #[]) "64 bits"
#guard rejects (mk (header [info "a" "U8" "[4294967296,4294967296,0]" 0 0]) #[]) "overflow"
#guard rejects (mk (header [info "a" "F4" "[3]" 0 1]) #[0]) "do not match"

/-! ## Exact conversions, patterns and name maps -/

-- Binary32 `1.0` to binary64 and back; the smallest binary16 subnormal to binary64 and back; a
-- binary64 value with more fraction bits than binary32 has no binary32.
#guard convertWord .f32 .f64 0x3f800000 == some 0x3ff0000000000000
#guard convertWord .f64 .f32 0x3ff0000000000000 == some 0x3f800000
#guard convertWord .f16 .f64 1 == some 0x3e70000000000000
#guard convertWord .f64 .f16 0x3e70000000000000 == some 1
#guard convertWord .f64 .f32 0x3ff0000000000001 == none
-- A NaN payload survives widening, and a payload binary16 cannot hold is refused.
#guard convertWord .f32 .f64 0x7fc00001 == some 0x7ff8000020000000
#guard convertWord .f64 .f16 0x7ff0000000000001 == none
-- Integers by value (`-1` as `I32` to `I64`, no `U8` for `-1` and no `I8` for `200`), a Boolean as
-- `0` or `1`, a float to an integer only when it is one (`3.0`, not `1.5` or `-0`), an integer to a
-- float only when it has the bits (`2048`, not `2049`, in binary16); E4M3's largest value and no
-- infinity; FNUZ's NaN, which has no fraction, to the other FNUZ format (not to the all-ones
-- exponent, a number in FNUZ) and to no IEEE format; `F8_E8M0` as a power of two; a real number as
-- `C64` and back, not `1 + i`; nothing to or from a packed dtype.
#guard convertWord .i32 .i64 0xffffffff == some 0xffffffffffffffff
#guard convertWord .i8 .u8 0xff == none
#guard convertWord .u8 .i8 200 == none
#guard convertWord .bool .u8 1 == some 1
#guard convertWord .u8 .bool 2 == none
#guard convertWord .f32 .i32 0x40400000 == some 3
#guard convertWord .f32 .i32 0x3fc00000 == none
#guard convertWord .f32 .i32 0x80000000 == none
#guard convertWord .i32 .f16 2048 == some 0x6800
#guard convertWord .i32 .f16 2049 == none
#guard convertWord .f32 .f8e4m3 0x43e00000 == some 0x7e
#guard convertWord .f32 .f8e4m3 0x7f800000 == none
#guard convertWord .f8e4m3fnuz .f8e5m2fnuz 0x80 == some 0x80
#guard convertWord .f8e5m2fnuz .f8e4m3fnuz 0x80 == some 0x80
#guard convertWord .f8e4m3fnuz .f32 0x80 == none
#guard convertWord .f8e5m2fnuz .f8e4m3 0x80 == none
#guard convertWord .f32 .f8e8m0 0x3f800000 == some 127
#guard convertWord .f8e8m0 .f32 0 == some 0x00400000
#guard convertWord .f32 .c64 0x3f800000 == some 0x3f800000
#guard convertWord .c64 .f32 0x3f800000 == some 0x3f800000
#guard convertWord .c64 .f32 (0x3f800000 + 2 ^ 32 * 0x3f800000) == none
#guard convertWord .f16 .f4 0x3c00 == none
#guard matchesPattern "h.{i}.attn.bias" "h.12.attn.bias"
#guard !matchesPattern "h.{i}.attn.bias" "h.x.attn.bias"
#guard !matchesPattern "h.{i}.attn.bias" "h.1.attn.bias.extra"

/-- A slot of the names `sources` and the steps `steps`. -/
def slot (sources : List String) (steps : List Step := []) : Slot := { sources, steps }

/-- A packed `[in, 3 * out]` projection of `in = 2`, `out = 1`, written as `0, …, 5` in binary32
words, and the map that splits it into three `[1, 2]` weights. -/
def packed : File :=
  { entries := [⟨"w", .u8, [2, 3], ⟨#[0, 1, 2, 3, 4, 5]⟩⟩] }

/-- Three slots of one packed tensor, each a part along axis 1, transposed. -/
def packedMap : NameMap :=
  { groups := [.once [slot ["w"] [.chunk 1 3 0, .transpose],
      slot ["w"] [.chunk 1 3 1, .transpose],
      slot ["w"] [.chunk 1 3 2, .transpose]]] }

#guard match packedMap.entries packed [[1, 2], [1, 2], [1, 2]] .u8 with
  | .ok es => es.map (·.data.data.toList) == [[0, 3], [1, 4], [2, 5]]
  | .error _ => false
#guard match packedMap.entries packed [[1, 2], [1, 2], [1, 2]] .u8 >>= packedMap.write with
  | .ok f => f.entries.map (fun e => (e.name, e.shape, e.data.data.toList)) ==
      [("w", [2, 3], [0, 1, 2, 3, 4, 5])]
  | .error _ => false
-- A gate order, a crop, a permutation, and two slots that disagree on one tensor.
#guard match (NameMap.mk [.once [slot ["w"] [.reorder 0 [2, 0, 1]]]] [] none).entries
    { entries := [⟨"w", .u8, [3, 1], ⟨#[7, 8, 9]⟩⟩] } [[3, 1]] .u8 with
  | .ok [e] => e.data.data.toList == [9, 7, 8]
  | _ => false
#guard match (NameMap.mk [.once [slot ["w"] [.crop 0, .permute [1, 0]]]] [] none).entries
    { entries := [⟨"w", .u8, [3, 2], ⟨#[1, 2, 3, 4, 5, 6]⟩⟩] } [[2, 2]] .u8 with
  | .ok [e] => e.data.data.toList == [1, 3, 2, 4]
  | _ => false
#guard match (NameMap.mk [.once [slot ["w"], slot ["w"]]] [] none).write
    [⟨"0", .u8, [1], ⟨#[1]⟩⟩, ⟨"1", .u8, [1], ⟨#[2]⟩⟩] with
  | .error e => e.contains "differ"
  | .ok _ => false
-- The rotary layout of Hugging Face's LLaMA: within each head of width 4, rows `0, 1, 2, 3` (pairs
-- `(0, 2)`, `(1, 3)`) become `0, 2, 1, 3` (pairs `(0, 1)`, `(2, 3)`), and writing puts them back.
#guard match (NameMap.mk [.once [slot ["q"] [.riffle 0 4 2]]] [] none).entries
    { entries := [⟨"q", .u8, [8, 1], ⟨#[0, 1, 2, 3, 4, 5, 6, 7]⟩⟩] } [[8, 1]] .u8 with
  | .ok [e] => e.data.data.toList == [0, 2, 1, 3, 4, 6, 5, 7]
  | _ => false
#guard match (NameMap.mk [.once [slot ["q"] [.riffle 0 4 2]]] [] none).write
    [⟨"0", .u8, [8, 1], ⟨#[0, 2, 1, 3, 4, 6, 5, 7]⟩⟩] with
  | .ok f => f.entries.map (·.data.data.toList) == [[0, 1, 2, 3, 4, 5, 6, 7]]
  | .error _ => false
-- A cropped table written over the file it was read from keeps the file's rows beyond the model's;
-- without that file, only the model's rows are written.
#guard match (NameMap.mk [.once [slot ["p"] [.crop 0]]] [] none).write
    [⟨"0", .u8, [2, 1], ⟨#[9, 8]⟩⟩] { entries := [⟨"p", .u8, [4, 1], ⟨#[1, 2, 3, 4]⟩⟩] } with
  | .ok f => f.entries.map (fun e => (e.shape, e.data.data.toList)) == [([4, 1], [9, 8, 3, 4])]
  | .error _ => false
#guard match (NameMap.mk [.once [slot ["p"] [.crop 0]]] [] none).write
    [⟨"0", .u8, [2, 1], ⟨#[9, 8]⟩⟩] with
  | .ok f => f.entries.map (fun e => (e.shape, e.data.data.toList)) == [([2, 1], [9, 8])]
  | .error _ => false
-- A tensor written twice by a convention: once as itself, once transposed under another name.
#guard match (NameMap.mk [.once [{ slot ["e"] with mirrors := [("h", [.transpose])] }]]
    [] none).write [⟨"0", .u8, [2, 1], ⟨#[3, 4]⟩⟩] with
  | .ok f => f.entries.map (fun e => (e.name, e.shape, e.data.data.toList)) ==
      [("e", [2, 1], [3, 4]), ("h", [1, 2], [3, 4])]
  | .error _ => false
-- A slot the model keeps takes the model's own value and is not written.
#guard match (NameMap.mk [.once [slot ["w"], { sources := [], keep := true }]] [] none
    ).entries
    { entries := [⟨"w", .u8, [1], ⟨#[5]⟩⟩] } [[1], [2]] .u8
    (initial := [⟨"0", .u8, [1], ⟨#[0]⟩⟩, ⟨"1", .u8, [2], ⟨#[7, 7]⟩⟩]) with
  | .ok [w, kept] => w.data.data.toList == [5] && kept.data.data.toList == [7, 7]
  | _ => false
#guard match packedMap.entries { entries := packed.entries ++ [⟨"x", .u8, [], ⟨#[0]⟩⟩] }
    [[1, 2], [1, 2], [1, 2]] .u8 with
  | .error e => e.contains "Unexpected key(s) in state_dict: \"x\""
  | .ok _ => false

/-! ## Maps that hold their tensors as they are, and the conventions -/

-- The identity map writes packed `F4` and `F6_E2M3` tensors as they are and reads them back
-- (`NameMap.entries_write_pytorch`), elements of less than a byte included.
/-- Two packed tensors. -/
def packedState : List Entry := [⟨"0", .f4, [2], ⟨#[0x21]⟩⟩, ⟨"1", .f6e2m3, [4], ⟨#[1, 2, 3]⟩⟩]

#guard decide (NameMap.pytorch ["z", "s"]).Plain
#guard !decide (NameMap.pytorch ["z", "z"]).Plain

#guard match (NameMap.pytorch ["z", "s"]).write packedState with
  | .ok f => f.entries.map (fun e => (e.name, e.dtype.name, e.shape, e.data.data.toList)) ==
      [("z", "F4", [2], [0x21]), ("s", "F6_E2M3", [4], [1, 2, 3])]
  | .error _ => false
#guard match (NameMap.pytorch ["z", "s"]).write packedState >>= fun f =>
    (NameMap.pytorch ["z", "s"]).entries f [[2], [4]] .u8 with
  | .ok es => es.map (fun e => (e.dtype, e.shape, e.data)) ==
      packedState.map (fun e => (e.dtype, e.shape, e.data))
  | .error _ => false

-- A repeat group that starts with a kept slot, and two repeat groups of different depths, are
-- written and read back (`NameMap.entries_write`): reading finds the block of the first, and
-- writing splits the five tensors of the second into blocks of two.
/-- A repeat group whose first slot is the model's own. -/
def keepFirst : NameMap := { groups := [.each 2 [{ sources := [], keep := true }, slot ["w.{i}"]]] }

/-- A state of `keepFirst`: kept, written, kept, written. -/
def keepState : List Entry :=
  [⟨"0", .u8, [1], ⟨#[7]⟩⟩, ⟨"1", .u8, [1], ⟨#[1]⟩⟩, ⟨"2", .u8, [1], ⟨#[8]⟩⟩,
    ⟨"3", .u8, [1], ⟨#[2]⟩⟩]

#guard decide keepFirst.Plain
#guard match keepFirst.write keepState >>= fun f =>
    keepFirst.entries f [[1], [1], [1], [1]] .u8 (initial := keepState) with
  | .ok es => es.map (·.data.data.toList) == [[7], [1], [8], [2]]
  | .error _ => false

/-- Two blocks of `a`, then three of `b`. -/
def twoDepths : NameMap := { groups := [.each 2 [slot ["a.{i}"]], .each 3 [slot ["b.{i}"]]] }

/-- The file of `twoDepths`. -/
def depthFile : File :=
  { entries := [⟨"a.0", .u8, [1], ⟨#[1]⟩⟩, ⟨"a.1", .u8, [1], ⟨#[2]⟩⟩, ⟨"b.0", .u8, [1], ⟨#[3]⟩⟩,
    ⟨"b.1", .u8, [1], ⟨#[4]⟩⟩, ⟨"b.2", .u8, [1], ⟨#[5]⟩⟩] }

#guard decide twoDepths.Plain
#guard match twoDepths.entries depthFile [[1], [1], [1], [1], [1]] .u8 >>= twoDepths.write with
  | .ok f => f == depthFile
  | .error _ => false

-- Each architecture rendered by each convention's rule: Hugging Face's packed `c_attn` weight
-- (with and without the base prefix), Flax's LLaMA query transposed then riffled, a tied LLaMA's
-- token table mirrored as Flax's `lm_head.kernel`, and no BERT in `mlx-lm`.
#guard match NameMap.lookup "huggingface" "gpt2" { blocks := 1 } with
  | .ok m => m.slots.length == 20 && m.slots[4]? == some
      (slot ["transformer.h.0.attn.c_attn.weight", "h.0.attn.c_attn.weight"]
        [.chunk 1 3 0, .transpose])
  | .error _ => false
#guard match NameMap.lookup "flax" "llama"
    { blocks := 2, headWidth := 4, tiedEmbeddings := true } with
  | .ok m => m.slots.length == 30 &&
      m.ignore == ["model.rotary_emb.inv_freq", "model.layers.{i}.self_attn.rotary_emb.inv_freq",
        "lm_head.kernel"] &&
      m.slots[0]? == some { slot ["model.embed_tokens.embedding"] with
        mirrors := [("lm_head.kernel", [.transpose])] } &&
      m.slots[16]? == some (slot ["model.layers.1.self_attn.q_proj.kernel"]
        [.transpose, .riffle 0 4 2])
  | .error _ => false
#guard NameMap.lookup "mlx" "bert" {} matches .error _
-- The restriction is the architecture's capability, not a list of names: any causal architecture
-- table has an MLX map, and the same table marked non-causal has none.
#guard NameMap.mlx.mapOf { NameMap.gpt2 {} with base := "decoder" } matches .ok _
#guard NameMap.mlx.mapOf { NameMap.gpt2 {} with causal := false } matches .error _

/-! ## Derived buffers and tied aliases -/

/-- Zero `[4, 4]` byte tensors, one per slot of `m`: a state every rendered map writes. -/
def zeros (m : NameMap) : List Entry :=
  m.slots.map fun _ => ⟨"", .u8, [4, 4], ⟨Array.replicate 16 0⟩⟩

/-- Whether `m` reads the file it writes of `zeros m`, with a one-byte tensor added under each name
of `extra` the file does not hold, back to `zeros m`. -/
def readsWith (m : NameMap) (extra : List String) : Bool :=
  match m.write (zeros m) with
  | .ok f =>
    let added := (extra.eraseDups.filter (!f.names.contains ·)).map fun n => ⟨n, .u8, [1], ⟨#[0]⟩⟩
    match m.entries { f with entries := f.entries ++ added } ((zeros m).map (·.shape)) .u8
        (initial := zeros m) with
    | .ok es => es.map (·.data) == (zeros m).map (·.data)
    | .error _ => false
  | .error _ => false

-- A file of `mlx-lm`'s LLaMA names before its `sanitize`, with the rotary inverse frequencies and a
-- tied `lm_head.weight`; Flax GPT-2 and BERT files holding PyTorch's buffers and the tied aliases
-- are read. A name no architecture lists is refused.
#guard match NameMap.lookup "mlx" "llama" { blocks := 2, headWidth := 4, tiedEmbeddings := true }
    with
  | .ok m => readsWith m ["model.layers.0.self_attn.rotary_emb.inv_freq",
      "model.layers.1.self_attn.rotary_emb.inv_freq", "model.rotary_emb.inv_freq", "lm_head.weight"]
      && !readsWith m ["model.layers.0.self_attn.other"]
  | .error _ => false
#guard match NameMap.lookup "flax" "gpt2" { blocks := 2 } with
  | .ok m => readsWith m ["transformer.h.0.attn.bias", "transformer.h.1.attn.masked_bias",
      "lm_head.kernel"]
  | .error _ => false
#guard match NameMap.lookup "flax" "bert" { blocks := 2 } with
  | .ok m => readsWith m ["bert.embeddings.position_ids", "bert.embeddings.token_type_ids",
      "cls.predictions.decoder.kernel", "cls.predictions.decoder.bias"]
  | .error _ => false

/-- Every derived buffer of the architecture `a` (at blocks `0` and `1`, under every prefix of the
base model) and every tied alias (the tied output projection, each parameter's other paths, a
tied parameter's own path), in the naming of the convention `c`. -/
def derivedAndAliases (c : NameMap.Convention) (a : NameMap.Architecture) : List String :=
  (a.derived.flatMap fun b => (c.prefixes a false).flatMap fun p =>
    [0, 1].map (instantiate · (p ++ b))) ++
  (match a.tiedHead with
    | some (h, _) => c.names a true h c.linear.names
    | none => []) ++
  (a.params.flatMap Group.items).flatMap fun p =>
    (p.aliases ++ if p.tied.isSome then [p.path] else []).flatMap
      (c.names a p.head · (c.spelling p.kind).names)

/-- Each convention's map of each architecture the framework has, tied and untied, writes no
derived buffer, and reads the file it writes with every derived buffer and tied alias added. -/
def derivedAndAliasesRead : Bool :=
  NameMap.conventions.all fun c => NameMap.architectures.all fun (family, arch) =>
    [false, true].all fun tied =>
      let facts : NameMap.Facts := { blocks := 2, headWidth := 4, tiedEmbeddings := tied }
      match NameMap.lookup c.name family facts with
      | .error _ => c.causalOnly && !(arch facts).causal
      | .ok m =>
        let a := arch facts
        let derived := a.derived.flatMap fun b => (c.prefixes a false).map (· ++ b)
        (match m.write (zeros m) with
          | .ok f => f.names.all fun n => !derived.any (matchesPattern · n)
          | .error _ => false) &&
        readsWith m (derivedAndAliases c a)

#guard derivedAndAliasesRead

/-! ## Saves over a file of another dtype, conversions and repeated names -/

/-- The key of a value, one key for two values exactly when they are `Elem.Same`: a number by its
sign and rational value, an infinity by its sign, a NaN by its sign and fraction. -/
def valueKey : Elem → Nat × Bool × Int × Nat
  | .num x => (0, x.negative, x.toRat.num, x.toRat.den)
  | .inf s => (1, s, 0, 1)
  | .nan s f => (2, s, f.toRat.num, f.toRat.den)

/-- For dtypes `a` and `b` of 8 bits: each word of `a` whose value `b` holds, with `b`'s word of
that value (by `valueKey`), in the order of `a`'s words. -/
def sameValue (a b : DType) : List (Nat × Nat) :=
  let keys := (List.range 256).filterMap fun w => (b.value? w).map fun v => (valueKey v, w)
  (List.range 256).filterMap fun w =>
    (a.value? w).bind fun v => (keys.lookup (valueKey v)).map (w, ·)

/-- The dtype, shape and bytes of each tensor of a written file. -/
def written (r : Except String File) : Option (List (DType × List Nat × Array UInt8)) :=
  r.toOption.map (·.entries.map fun e => (e.dtype, e.shape, e.data.data))

/-- The map of one tensor `p` read through a crop of its rows. -/
def cropMap : NameMap := NameMap.mk [.once [slot ["p"] [.crop 0]]] [] none

/-- A tensor `x` of `dtype` and `shape` with the bytes `bytes`. -/
def tensor (dtype : DType) (shape : List Nat) (bytes : Array UInt8) (name := "x") : Entry :=
  ⟨name, dtype, shape, ⟨bytes⟩⟩

-- A file tensor of another dtype than the state's is written in the file's dtype when that holds
-- every element exactly (`I64` `1, 2` over `I32`, `U8` `1, 2` over `I8`, a Boolean over `U8`,
-- binary32 `1` over E4M3), else in the state's own
-- (`2 ^ 40` over `I32`, `200` over `I8`, `0.1` over E4M3).
#guard written ((NameMap.pytorch ["x"]).write [tensor .i64 [2] #[1,0,0,0,0,0,0,0, 2,0,0,0,0,0,0,0]]
    { entries := [tensor .i32 [2] #[5,0,0,0, 6,0,0,0]] }) == some [(.i32, [2], #[1,0,0,0, 2,0,0,0])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .i64 [2] #[0,0,0,0,0,1,0,0, 1,0,0,0,0,0,0,0]]
    { entries := [tensor .i32 [2] #[5,0,0,0, 6,0,0,0]] }) ==
  some [(.i64, [2], #[0,0,0,0,0,1,0,0, 1,0,0,0,0,0,0,0])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .u8 [2] #[1, 2]]
    { entries := [tensor .i8 [2] #[5, 6]] }) == some [(.i8, [2], #[1, 2])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .u8 [2] #[200, 1]]
    { entries := [tensor .i8 [2] #[5, 6]] }) == some [(.u8, [2], #[200, 1])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .bool [2] #[1, 0]]
    { entries := [tensor .u8 [2] #[5, 6]] }) == some [(.u8, [2], #[1, 0])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .f32 [1] #[0, 0, 0x80, 0x3f]]
    { entries := [tensor .f8e4m3 [1] #[0x40]] }) == some [(.f8e4m3, [1], #[0x38])]
#guard written ((NameMap.pytorch ["x"]).write [tensor .f32 [1] #[0xcd, 0xcc, 0xcc, 0x3d]]
    { entries := [tensor .f8e4m3 [1] #[0x40]] }) == some [(.f32, [1], #[0xcd, 0xcc, 0xcc, 0x3d])]

-- A whole tensor of another shape than the file's is the state's, and so is a table the file holds
-- fewer rows of than the model.
#guard written ((NameMap.pytorch ["x"]).write
    [tensor .f64 [2] #[0,0,0,0,0,0,0xf0,0x3f, 0,0,0,0,0,0,0,0x40]]
    { entries := [tensor .f32 [1] #[0, 0, 0x80, 0x3f]] }) ==
  some [(.f64, [2], #[0,0,0,0,0,0,0xf0,0x3f, 0,0,0,0,0,0,0,0x40])]
#guard written (cropMap.write [tensor .f32 [5, 1] (Array.replicate 5 #[0, 0, 0x80, 0x3f]).flatten]
    { entries := [tensor .f32 [4, 1] (Array.replicate 4 #[0, 0, 0, 0x40]).flatten (name := "p")] })
  == some [(.f32, [5, 1], (Array.replicate 5 #[0, 0, 0x80, 0x3f]).flatten)]

-- A cropped table over a file that holds it in another dtype is written in the file's, the rows
-- beyond the model's as they are, not converted to the state's: binary32 `9, 8`
-- over binary16 `1, 2, 3, 4`, binary64 `9, 8` over binary32 `1, 2, 3, 4`. Asked for `F64`, it is
-- binary64, the file's rows converted.
#guard written (cropMap.write [tensor .f32 [2, 1] #[0, 0, 0x10, 0x41, 0, 0, 0, 0x41]]
    { entries := [tensor .f16 [4, 1] #[0, 0x3c, 0, 0x40, 0, 0x42, 0, 0x44] (name := "p")] }) ==
  some [(.f16, [4, 1], #[0x80, 0x48, 0, 0x48, 0, 0x42, 0, 0x44])]
#guard written (cropMap.write [tensor .f64 [2, 1] #[0,0,0,0,0,0,0x22,0x40, 0,0,0,0,0,0,0x20,0x40]]
    { entries := [tensor .f32 [4, 1] #[0,0,0x80,0x3f, 0,0,0,0x40, 0,0,0x40,0x40, 0,0,0x80,0x40]
      (name := "p")] }) ==
  some [(.f32, [4, 1], #[0,0,0x10,0x41, 0,0,0,0x41, 0,0,0x40,0x40, 0,0,0x80,0x40])]
#guard written (cropMap.write [tensor .f32 [2, 1] #[0, 0, 0x10, 0x41, 0, 0, 0, 0x41]]
    { entries := [tensor .f16 [4, 1] #[0, 0x3c, 0, 0x40, 0, 0x42, 0, 0x44] (name := "p")] }
    (as? := some .f64)) ==
  some [(.f64, [4, 1], #[0,0,0,0,0,0,0x22,0x40, 0,0,0,0,0,0,0x20,0x40, 0,0,0,0,0,0,0x08,0x40,
    0,0,0,0,0,0,0x10,0x40])]

-- Refused, the elements named, only when no dtype holds them all: bfloat16 `2 ^ 20, 8` over
-- binary16 `1, 2, 3, 1 + 2 ^ -10` (binary16 has no `2 ^ 20`, bfloat16 no `1 + 2 ^ -10`).
#guard match cropMap.write [tensor .bf16 [2, 1] #[0x80, 0x49, 0, 0x41]]
    { entries := [tensor .f16 [4, 1] #[0, 0x3c, 0, 0x40, 0, 0x42, 1, 0x3c] (name := "p")] } with
  | .error e => e.contains "F16 holds no exact value of the state's elements [0]" &&
      e.contains "BF16 holds no exact value of the elements [3] of the file written over"
  | .ok _ => false

/-- The writes between the two FNUZ formats `s` (the state's) and `b` (the file's), which share
136 values, their NaN `0x80` among them: a state of the 136 over a `b` tensor is written in `b`; a
crop of one row with a value `b` lacks, over a `b` table of the 136 below one row, is written in
`s`, the file's rows converted, since the NaN has a word in each format. -/
def fnuzWrites (s b : DType) : Bool :=
  let fit := sameValue s b
  let back := sameValue b s
  let bytes (ws : List Nat) : Array UInt8 := (ws.map (·.toUInt8)).toArray
  fit.length == 136 && fit.contains (0x80, 0x80) && back.contains (0x80, 0x80) &&
  written ((NameMap.pytorch ["x"]).write [tensor s [fit.length] (bytes (fit.map (·.1)))]
      { entries := [tensor b [fit.length] (Array.replicate fit.length 0)] }) ==
    some [(b, [fit.length], bytes (fit.map (·.2)))] &&
  match (List.range 256).find? fun w => (s.value? w).isSome && !fit.any (·.1 == w) with
  | none => false
  | some w =>
    written (cropMap.write [tensor s [1, 1] #[w.toUInt8]]
        { entries := [tensor b [back.length + 1, 1] (bytes (0 :: back.map (·.1))) (name := "p")] })
      == some [(s, [back.length + 1, 1], bytes (w :: back.map (·.2)))]

#guard fnuzWrites .f8e4m3fnuz .f8e5m2fnuz
#guard fnuzWrites .f8e5m2fnuz .f8e4m3fnuz

-- A packed state asked for in a dtype it has no value in is refused with its elements named, not
-- its bytes (`F4 [12]` is 6 bytes of 12 elements); a byte of `F4` holds two elements, one of
-- `F6_E2M3` bits of one or two.
#guard DType.f4.unitElements 12 [5] == [10, 11]
#guard DType.f6e2m3.unitElements 12 [0, 1, 8] == [0, 1, 2, 10, 11]
#guard DType.f32.unitElements 4 [1, 3] == [1, 3]
#guard match (NameMap.pytorch ["x"]).write [tensor .f4 [12] (Array.replicate 6 0)]
    (as? := some .f32) with
  | .error e => e.contains "the state's elements [0, 1, 2, 3, 4, 5, 6, 7] and 4 more"
  | .ok _ => false
#guard match (NameMap.pytorch ["x"]).write [tensor .f6e2m3 [12] (Array.replicate 9 0)]
    (as? := some .f32) with
  | .error e => e.contains "the state's elements [0, 1, 2, 3, 4, 5, 6, 7] and 4 more"
  | .ok _ => false

-- Over a file, the tensors keep its order and metadata, not the state's order and the map's
-- metadata, so an unchanged state gives the file back.
#guard match (NameMap.pytorch ["a", "b"]).write [tensor .u8 [1] #[1], tensor .u8 [1] #[2]]
    { metadata := some [("format", "np")],
      entries := [tensor .u8 [1] #[7] (name := "b"), tensor .u8 [1] #[8] (name := "a")] } with
  | .ok f => f.metadata == some [("format", "np")] && f.names == ["b", "a"]
  | .error _ => false
#guard match (NameMap.pytorch ["a", "b"]).write [tensor .u8 [1] #[8], tensor .u8 [1] #[7]]
    { metadata := some [("format", "np")],
      entries := [tensor .u8 [1] #[7] (name := "b"), tensor .u8 [1] #[8] (name := "a")] } with
  | .ok f => f ==
      { metadata := some [("format", "np")],
        entries := [tensor .u8 [1] #[7] (name := "b"), tensor .u8 [1] #[8] (name := "a")] }
  | .error _ => false

-- `convert` checks a tensor's bytes against its shape: two bytes are not an `F16` tensor of shape
-- `[2]`, nor an `F32` tensor of four bytes; one element converts.
#guard Entry.convert ⟨"x", .f16, [2], ⟨#[0, 0x3c]⟩⟩ .f32 matches .error _
#guard match Entry.convert ⟨"x", .f16, [1], ⟨#[0, 0x3c]⟩⟩ .f32 with
  | .ok e => e.data.data.toList == [0, 0, 0x80, 0x3f] && decide e.Valid
  | .error _ => false

/-- Two tensors named `x`, a file `decode` refuses and Lean can build. -/
def twice : File :=
  { entries := [⟨"x", .f32, [1], ⟨#[0, 0, 0x80, 0x3f]⟩⟩, ⟨"x", .f32, [1], ⟨#[0, 0, 0, 0x40]⟩⟩] }

-- Every read by name refuses it, and so does a write over it: neither `toState` nor `entries` takes
-- the later tensor.
#guard toState [⟨"x", [1], Float32⟩] twice matches .error _
#guard (NameMap.pytorch ["x"]).entries twice [[1]] .f32 matches .error _
#guard (NameMap.pytorch ["x"]).write [⟨"0", .f32, [1], ⟨#[0, 0, 0x80, 0x3f]⟩⟩] twice matches
  .error _

/-! ## Every element of the dtypes of 8 and 16 bits -/

/-- The dtypes of whole bytes. -/
def wholeBytes : List DType := DType.all.filter (·.bits % 8 == 0)

/-- The word of each value of `d` by its `valueKey`; an error when two words have one value. -/
def wordsByValue (d : DType) : Except String (Std.HashMap (Nat × Bool × Int × Nat) Nat) :=
  (List.range (2 ^ d.bits)).foldlM (init := ∅) fun m w =>
    match d.value? w with
    | none => pure m
    | some v =>
      match m[valueKey v]? with
      | some w' => throw s!"{d.name} words {w'} and {w} have one value"
      | none => pure (m.insert (valueKey v) w)

/-- Whether `d`, a dtype of 32 or 64 bits, holds the value of key `k` of a dtype of 8 or 16 bits:
an integer dtype every integer of its range but `-0`; binary32, binary64 and `C64` every value but
a NaN with no fraction bits, which no IEEE format has. -/
def holdsWide (d : DType) (k : Nat × Bool × Int × Nat) : Bool :=
  let (kind, negative, num, den) := k
  match d.signed? with
  | some signed =>
    kind == 0 && den == 1 && !(negative && num == 0) &&
      if signed then -(2 ^ (d.bits - 1) : Int) ≤ num && num < 2 ^ (d.bits - 1)
      else 0 ≤ num && num < 2 ^ d.bits
  | none => !(kind == 2 && num == 0)

/-- Every word of every dtype of 8 or 16 bits converted to every dtype of whole bytes: what converts
converts back to the same word; to a dtype of 8 or 16 bits it converts exactly to the word of that
dtype with its value (`wordsByValue`), and to nothing when there is none; it converts to every dtype
of 32 or 64 bits that holds its value (`holdsWide`); the word of an integer or a Boolean converts to
the binary64 word of Lean's `Float.ofInt` and back; a tensor of all the words converts
(`convertData`, through `Converter.table`) to `F16`, `BF16`, `I16`, `F32`, `I32` and `F64` as word
by word; and a tensor of the binary32, binary64 and `I32` words of all the words that have one
converts back to them (through `Converter.inverse`). Returns the number of conversions. -/
def conversions : IO Nat := do
  let small := wholeBytes.filter (·.bits ≤ 16)
  let byValue ← IO.ofExcept (small.mapM fun d => (d, ·) <$> wordsByValue d)
  let dsts := wholeBytes.map fun dst => (dst, byValue.lookup dst)
  let mut count := 0
  for src in small do
    for w in List.range (2 ^ src.bits) do
      let key := valueKey <$> src.value? w
      for (dst, words?) in dsts do
        let converted := convertWord src dst w
        if let some w' := converted then
          count := count + 1
          unless convertWord dst src w' == some w do
            throw <| IO.userError s!"{src.name} {w} to {dst.name} {w'} does not convert back"
        match words? with
        | some words =>
          unless converted == key.bind (words[·]?) do
            throw <| IO.userError s!"{src.name} {w} to {dst.name}: {converted}, the word of its \
              value {key.bind (words[·]?)}"
        | none =>
          if key.any (holdsWide dst) && converted.isNone then
            throw <| IO.userError s!"{src.name} {w} has no {dst.name}"
      let integer? : Option Int := match src.signed?, src with
        | some true, _ => some (if 2 ^ (src.bits - 1) ≤ w then (w : Int) - 2 ^ src.bits else w)
        | some false, _ => some w
        | none, .bool => if w ≤ 1 then some w else none
        | none, _ => none
      if let some n := integer? then
        let bits := (Float.ofInt n).toBits.toNat
        unless convertWord src .f64 w == some bits && convertWord .f64 src bits == some w do
          throw <| IO.userError s!"{src.name} {w} is not binary64 {bits}, Float.ofInt {n}"
    -- A tensor of every word converts through a table as word by word, to the dtypes of 16 bits
    -- or more.
    let data : ByteArray := (Array.range (2 ^ src.bits)).foldl
      (fun out w => Bytes.pushWordLE out (src.bits / 8) w) .empty
    for dst in [DType.f16, .bf16, .i16, .f32, .i32, .f64].filter (· != src) do
      let byWord := ((Array.range (2 ^ src.bits)).mapM (convertWord src dst)).map
        (·.foldl (fun out w => Bytes.pushWordLE out (dst.bits / 8) w) ByteArray.empty)
      unless (convertData src dst data).toOption == byWord do
        throw <| IO.userError s!"{src.name} to {dst.name}: a whole tensor converts otherwise"
    -- The wider words of every word, at least `2 ^ src.bits` of them, convert back through the
    -- words they came from.
    for wide in [DType.f32, .f64, .i32] do
      let pairs := (Array.range (2 ^ src.bits)).filterMap fun y =>
        (convertWord src wide y).map (·, y)
      unless pairs.isEmpty do
        let xs := (Array.replicate ((2 ^ src.bits + pairs.size - 1) / pairs.size) pairs).flatten
        let input := xs.foldl (fun out (x, _) => Bytes.pushWordLE out (wide.bits / 8) x) .empty
        let back := xs.foldl (fun out (_, y) => Bytes.pushWordLE out (src.bits / 8) y) .empty
        unless (convertData wide src input).toOption == some back do
          throw <| IO.userError s!"{wide.name} to {src.name}: the words of {src.name} do not \
            convert back"
  pure count

/-! ## Against Python -/

/-- The directory of the checks' files. -/
def workDir : System.FilePath := ".lake/torchlean-test/safetensors"

/-- Run the checker on a command and a directory. -/
def python (command : String) (dir : System.FilePath) : IO Json :=
  Subprocess.runJson (ctx := s!"safetensors_interop {command}") (cmd := "python3")
    (args := #["-B", "scripts/checks/safetensors_interop.py", command, dir.toString])

/-- The malformed files whose verdict the Rust reader is asked for. -/
def malformed : List (String × ByteArray) :=
  [("overlap", mk (header [info "a" "F32" "[1]" 0 4, info "b" "F32" "[1]" 2 6])
      (Array.replicate 6 0)),
    ("gap", mk (header [info "a" "F32" "[1]" 0 4, info "b" "F32" "[1]" 6 10])
      (Array.replicate 10 0)),
    ("past_end", mk (header [info "a" "F32" "[1]" 0 4]) #[0, 0]),
    ("reversed", mk (header [info "a" "F32" "[0]" 4 0]) #[0, 0, 0, 0]),
    ("trailing", mk (header [info "a" "F32" "[1]" 0 4]) #[0, 0, 0, 0, 9]),
    ("size", mk (header [info "a" "F32" "[2]" 0 4]) #[0, 0, 0, 0]),
    ("not_json", mk "garbage" #[]),
    ("unknown_dtype", mk (header [info "a" "F33" "[1]" 0 4]) #[0, 0, 0, 0]),
    ("lone_surrogate", mk (header [info "\\ud83d" "BOOL" "[]" 0 1]) #[1]),
    ("overflow", mk (header [info "a" "U8" "[4294967296,4294967296,0]" 0 0]) #[]),
    ("half_byte", mk (header [info "a" "F4" "[3]" 0 1]) #[0]),
    ("duplicate_name", mk (header [info "a" "F32" "[1]" 0 4, info "a" "F32" "[1]" 4 8])
      (Array.replicate 8 0))]

/-- Read the tensors that have a TorchLean scalar type into it, at the shapes the file gives (the
PyTorch and the NumPy writers' fixtures differ), then write them back. -/
def typedCopy (f : File) : Except String File := do
  let signature : List PyTorch.StateEntry :=
    [⟨"f64", [], Float⟩, ⟨"f32", [], Float32⟩, ⟨"f16", [], FloatLib.Floats.Native.Half⟩,
      ⟨"bf16", [], FloatLib.Floats.Native.BFloat16⟩, ⟨"bool", [], Bool⟩,
      ⟨"c64", [], ComplexScalar Float32⟩,
      { name := "i64", shape := [], scalar := BitVec 64, encoding := .integer true 64 },
      { name := "i32", shape := [], scalar := BitVec 32, encoding := .integer true 32 },
      { name := "i16", shape := [], scalar := BitVec 16, encoding := .integer true 16 },
      { name := "i8", shape := [], scalar := BitVec 8, encoding := .integer true 8 },
      { name := "u8", shape := [], scalar := BitVec 8, encoding := .integer false 8 },
      { name := "u16", shape := [], scalar := BitVec 16, encoding := .integer false 16 },
      { name := "u32", shape := [], scalar := BitVec 32, encoding := .integer false 32 },
      { name := "u64", shape := [], scalar := BitVec 64, encoding := .integer false 64 }]
  let present := signature.filterMap fun e =>
    (f.entries.find? (·.name == e.name)).map fun x => { e with shape := x.shape }
  fromState present (← stateOf f present)

/-- The file checks against Python. -/
def run.files : IO Unit := do
  let dir := workDir / "files"
  IO.FS.createDirAll (dir / "bad")
  let written ← python "write" dir
  let reference ← IO.ofExcept (Json.parse (← IO.FS.readFile (dir / "reference.json")))
  let f ← read (dir / "reference.safetensors")
  for e in f.entries do
    let hexOf ← IO.ofExcept (reference.getObjValAs? Json e.name >>= (·.getObjValAs? String "hex"))
    expect s!"safetensors: {e.name}: TorchLean read other bytes than the writer reports"
      (TorchLeanExamples.Interop.Safetensors.hex e.data == hexOf)
  write (dir / "lean.safetensors") f
  write (dir / "typed.safetensors") (← IO.ofExcept (typedCopy f))
  let verdict ← python "check" dir
  for key in ["copy", "typed"] do
    expect s!"safetensors: {key} differs: {verdict.compress}"
      (verdict.getObjValAs? Bool key == .ok true)
  expect s!"safetensors: JAX loads other bytes: {verdict.compress}"
    (verdict.getObjValAs? Bool "flax" != .ok false)
  for (name, bytes) in malformed do
    expect s!"safetensors: the malformed file {name} decodes" (decode bytes matches .error _)
    IO.FS.writeBinFile (dir / "bad" / s!"{name}.safetensors") bytes
  let classes ← python "edges" dir
  let rust ← python "reject" dir
  let accepted := malformed.filter fun (name, _) => rust.getObjValAs? Bool name == .ok false
  expect s!"safetensors: the Rust reader accepts the malformed files {accepted.map (·.1)}"
    accepted.isEmpty
  let some members := (classes.getObj?.toOption.map (·.toArray))
    | throw <| IO.userError s!"safetensors: no edge files: {classes.compress}"
  let mut agree := 0
  let mut forbidden := #[]
  for ⟨name, cls⟩ in members do
    let ours := (decode (← IO.FS.readBinFile (dir / "edges" / s!"{name}.safetensors"))).toBool
    let theirs := rust.getObjValAs? Bool name == .ok false
    if cls == Json.str "forbidden" then
      expect s!"safetensors: {name}: the format forbids it, the Rust reader accepts it \
        ({theirs}), TorchLean must refuse it ({!ours})" (theirs && !ours)
      forbidden := forbidden.push name
    else
      expect s!"safetensors: {name}: TorchLean {if ours then "accepts" else "rejects"} it, the \
        Rust reader {if theirs then "accepts" else "rejects"} it" (ours == theirs)
      agree := agree + 1
  let same := if verdict.getObjValAs? Bool "identical" == .ok true then "the same file"
    else "another file"
  IO.println s!"  safetensors: {f.entries.length} tensors from {written.compress}: decoded, copied \
    ({same}), typed and loaded back bit for bit (JAX: {verdict.getObjValD "flax"}); \
    {malformed.length} malformed files rejected by both readers; {agree} edge files with the Rust \
    reader's verdict; refused where the format forbids what Rust accepts: {forbidden.toList}"

/-- The tiny Hugging Face models: a directory, the family that reads it, extra arguments. -/
def tinyModels : List (String × String × List String) :=
  [("gpt2", "gpt2", []), ("bert", "bert", ["--segments", "0,0,0,1,1,1"]),
    ("llama", "llama", []), ("llama-tied", "llama", [])]

/-- Whether each tensor of `saved` is the tensor of its name in `original` converted exactly to
`F64`, with its full shape. -/
def convertedOf (original saved : File) : Bool :=
  saved.entries.all fun e => original.entries.any fun o =>
    o.name == e.name && e.dtype == .f64 && match o.convert .f64 with
      | .ok o' => o'.shape == e.shape && o'.data == e.data
      | .error _ => false

/-- The tiny Hugging Face models against transformers. -/
def run.models : IO Unit := do
  let dir := workDir / "tiny"
  IO.FS.createDirAll dir
  discard <| python "tiny" dir
  for (name, family, extra) in tinyModels do
    let model := dir / name
    -- A binary64 state saved over the `F32` file it was read from, in that file's dtype.
    TorchLeanExamples.Interop.Safetensors.main
      ([family, model.toString, "--tokens", "5,17,3,29,11,2", "--precision", "binary64",
        "--out", (model / "lean.safetensors").toString, "--save",
        (model / "saved" / "model.safetensors").toString] ++ extra)
    let reference ← IO.ofExcept (Json.parse (← IO.FS.readFile (model / "reference.json")))
    let logits ← read (model / "lean.safetensors")
    for e in logits.entries do
      let want ← IO.ofExcept (reference.getObjValAs? (Array Float) e.name)
      let got := (List.range (e.data.size / 8)).toArray.map fun k =>
        Float.ofBits (Bytes.wordFromLE e.data (8 * k) 8).toUInt64
      let worst := (got.zip want).foldl (fun m (a, b) => max m (Float.abs (a - b))) 0
      expect s!"safetensors: {name} {e.name}: {got.size} logits, {want.size} from transformers, \
        largest difference {worst}" (got.size == want.size && worst ≤ 1e-12)
      IO.println s!"  safetensors: {name} {e.name}: {got.size} logits within {worst} of \
        transformers' float64"
    let original ← IO.FS.readBinFile (model / "model.safetensors")
    expect s!"safetensors: {name} saved over its file is not that file bit for bit"
      ((← IO.FS.readBinFile (model / "saved" / "model.safetensors")) == original)
    -- Saved as `F64` (`--save-dtype`) over the same file.
    TorchLeanExamples.Interop.Safetensors.main
      ([family, model.toString, "--tokens", "5,17,3,29,11,2", "--precision", "binary64",
        "--out", (model / "lean64.safetensors").toString, "--save",
        (model / "saved64" / "model.safetensors").toString, "--save-dtype", "F64"] ++ extra)
    let saved64 ← read (model / "saved64" / "model.safetensors")
    let file ← IO.ofExcept (decode original)
    expect s!"safetensors: {name} saved as F64 over its file is not that file converted exactly"
      (saved64.entries.length == file.entries.length && convertedOf file saved64)
  let saved ← python "tiny-check" dir
  for (name, _, _) in tinyModels do
    expect s!"safetensors: {name} written back does not load bit for bit: {saved.compress}"
      (saved.getObjValAs? Bool name == .ok true)
  IO.println s!"  safetensors: the states of {tinyModels.map (·.1)} written back over their files \
    are those files bit for bit and load in transformers bit for bit, full position tables \
    included, and written as F64 are those files converted exactly"

/-- Whether `module` imports in `python3`. -/
def imports (module : String) : IO Bool := do
  let out ← IO.Process.output { cmd := "python3", args := #["-c", s!"import {module}"] }
  pure (out.exitCode == 0)

/-- The conversions of every word of 8 and 16 bits, then the checks against Python, each skipped
when its Python package is missing (`numpy` and `safetensors` for the files; `torch` and
`transformers` for the Hugging Face models), and failing instead with `TORCHLEAN_REQUIRE_INTEROP=1`
(`Harness.checkInteropDependency`). -/
def run : IO Unit := do
  let count ← conversions
  IO.println s!"  safetensors: {count} conversions of every word of the dtypes of 8 and 16 bits to \
    every dtype of whole bytes convert back; each word converts to every dtype of whole bytes that \
    holds its value, to the dtypes of 8 and 16 bits as their words of that value; integers and \
    Booleans are binary64 as Float.ofInt gives"
  unless ← Harness.checkInteropDependency "numpy, safetensors"
      ((← imports "numpy") && (← imports "safetensors")) do
    IO.println "  safetensors: skipped (no numpy or safetensors in python3)"
    return
  run.files
  if ← Harness.checkInteropDependency "torch, transformers"
      ((← imports "torch") && (← imports "transformers")) then
    run.models
  else IO.println "  safetensors: the Hugging Face models skipped (no torch or transformers)"

end TorchLeanTest.Interop.Safetensors

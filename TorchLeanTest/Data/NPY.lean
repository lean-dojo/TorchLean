/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Data.NPY
public import TorchLeanTest.Harness

/-!
# NPY loader tests

Regression checks for the `.npy` payload decoders. The files are synthesised in memory, so the
expected values are known exactly. The file-backed readers are exercised on the same bytes written
to a scratch fixture.

The checks cover three properties:

- Every decode path agrees bit for bit, not approximately. The decoders reinterpret stored bits
  rather than computing, so the checks use exact equality; a tolerance would hide transcription
  errors.
- The values `==` on `Float` cannot see are checked from their bit patterns: both signed zeros,
  both infinities and the extremes of either format exactly. NaNs are checked as the canonical NaN
  that Lean's `Float.ofBits` makes of every NaN pattern, sign and payload included.
- The concurrent leading-axis path agrees with the sequential one, and agrees with itself across
  repeated runs. Blocks are decoded on separate tasks and reassembled by index, so a
  scheduling-order dependence would show up as a block permutation.

The header parser must read dictionaries that differ only in spacing and quotes, whitespace before
a colon included, as the same metadata, and reject one that gives `shape` twice, which NumPy reads
as its last value (`testHeaderSpellings`).
-/

@[expose] public section

namespace TorchLeanTest.Data.NPY
open TorchLean

open Data.NPY
open TorchLeanTest.Harness (errorOf expect expectOk isBitwiseEqual)

/-! ## Synthetic `.npy` construction -/

/-- Build a version-1 `.npy` header block, padded to the 64-byte alignment NumPy uses. -/
def header (descr : String) (shape : List Nat) (fortran : Bool) : ByteArray := Id.run do
  let dims :=
    match shape with
    | [] => "()"
    | [d] => s!"({d},)"
    | _ => "(" ++ String.intercalate ", " (shape.map toString) ++ ")"
  let order := if fortran then "True" else "False"
  let dict := s!"\{'descr': '{descr}', 'fortran_order': {order}, 'shape': {dims}, }"
  -- magic (6) + version (2) + length (2) + dict + '\n', padded to a multiple of 64
  let unpadded := 10 + dict.length + 1
  let pad := (64 - unpadded % 64) % 64
  let body := dict ++ String.ofList (List.replicate pad ' ') ++ "\n"
  let mut ba := ByteArray.empty
  ba := ba.push 0x93
  for c in "NUMPY".toList do ba := ba.push (UInt8.ofNat c.toNat)
  ba := ba.push 1
  ba := ba.push 0
  ba := ba.push (UInt8.ofNat (body.length % 256))
  ba := ba.push (UInt8.ofNat (body.length / 256))
  for c in body.toList do ba := ba.push (UInt8.ofNat c.toNat)
  pure ba

/-- Deterministic test values spanning several exponents. -/
def sample (i : Nat) : Float :=
  let x := Float.ofNat (i % 9973) + 0.5
  x * Float.exp (Float.ofNat (i % 17) - 8.0) - 3.25

/-- A `<f8` file holding `sample 0 … sample (count-1)` in C order. -/
def buildF8 (shape : List Nat) : ByteArray := Id.run do
  let count := shape.foldl (fun acc n => acc * n) 1
  let mut ba := header "<f8" shape false
  for i in [0:count] do
    ba := Bytes.pushWordLE ba 8 (sample i).toBits.toNat
  pure ba

/-- A `<f4` file holding the `Float32` roundings of the same samples. -/
def buildF4 (shape : List Nat) : ByteArray := Id.run do
  let count := shape.foldl (fun acc n => acc * n) 1
  let mut ba := header "<f4" shape false
  for i in [0:count] do
    ba := Bytes.pushWordLE ba 4 (sample i).toFloat32.toBits.toNat
  pure ba

/-! ## Comparisons -/

/-- Flatten decoded blocks back into one payload, for comparison against `parse`. -/
def concatBlocks (blocks : Array FloatArray) : FloatArray := Id.run do
  let total := blocks.foldl (fun acc b => acc + b.size) 0
  let mut out := FloatArray.emptyWithCapacity total
  for b in blocks do
    for i in [0:b.size] do
      out := out.push (b[i]!)
  pure out

/-! ## Tests -/

/-- Every element survives the round trip exactly, for both supported dtypes. -/
def testRoundTrip : IO Unit := do
  let shape := [3, 5, 7]
  let count := 105
  let d8 ← expectOk "f8 parse" (parse "t" (buildF8 shape))
  expect "f8 dtype" (d8.dtype == "<f8")
  expect "f8 shape" (d8.shape.toList == shape)
  expect "f8 size" (d8.values.size == count)
  for i in [0:count] do
    expect s!"f8 element {i}" ((d8.values[i]!).toBits == (sample i).toBits)
  let d4 ← expectOk "f4 parse" (parse "t" (buildF4 shape))
  expect "f4 size" (d4.values.size == count)
  for i in [0:count] do
    expect s!"f4 element {i}" ((d4.values[i]!).toBits == (sample i).toFloat32.toFloat.toBits)
  let scalar ← expectOk "scalar parse" (parse "t" (buildF8 []))
  expect "scalar shape" scalar.shape.isEmpty
  expect "scalar value" (scalar.values.size == 1 && (scalar.values[0]!).toBits == (sample 0).toBits)

/-! ## Special values -/

/-- A `<f8` file holding exactly these bit patterns, in C order. -/
def buildF8Bits (shape : List Nat) (bits : Array UInt64) : ByteArray := Id.run do
  let mut ba := header "<f8" shape false
  for w in bits do
    ba := Bytes.pushWordLE ba 8 w.toNat
  pure ba

/-- A `<f4` file holding exactly these bit patterns, in C order. -/
def buildF4Bits (shape : List Nat) (bits : Array UInt32) : ByteArray := Id.run do
  let mut ba := header "<f4" shape false
  for w in bits do
    ba := Bytes.pushWordLE ba 4 w.toNat
  pure ba

/-- The `<f8` patterns a decoder can get wrong without `==` on `Float` noticing: both signed
zeros, both infinities, quiet NaNs of either sign, NaNs carrying a payload, and the largest
finite and smallest subnormal magnitudes of either sign. Twelve, so the block path cuts them
into three blocks of four. -/
def specialF8 : Array UInt64 :=
  #[0x0000000000000000, 0x8000000000000000,   -- +0.0, -0.0
    0x7ff0000000000000, 0xfff0000000000000,   -- +inf, -inf
    0x7ff8000000000000, 0xfff8000000000000,   -- quiet NaN, negative quiet NaN
    0x7ff00000deadbeef, 0xfff00000deadbeef,   -- NaN with a payload, either sign
    0x7fefffffffffffff, 0xffefffffffffffff,   -- largest finite, either sign
    0x0000000000000001, 0x8000000000000001]   -- smallest subnormal, either sign

/-- The same twelve patterns in `<f4`. -/
def specialF4 : Array UInt32 :=
  #[0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
    0x7f80beef, 0xff80beef, 0x7f7fffff, 0xff7fffff, 0x00000001, 0x80000001]

/-- The sign bit of a value, read from its bits so that it is defined for `-0.0`. -/
def isSignBitSet (x : Float) : Bool := x.toBits >>> 63 == 1

/-- The canonical quiet NaN: what Lean's `Float.ofBits` returns for every NaN bit pattern. -/
def canonicalNaN : UInt64 := 0x7ff8000000000000

/-- Whether entry `i` of `specialF8` and `specialF4` is a NaN pattern. -/
def isNaNPattern (i : Nat) : Bool := 4 ≤ i && i < 8

/-- The patterns `==` on `Float` cannot see survive every decode path, with one exception the
runtime imposes: a NaN's sign and payload. `Float.ofBits` and `Float32.ofBits` return the
canonical quiet NaN for every NaN pattern, so no decoder over `Float` can keep those bits. What
the decoders preserve, and what is checked here, is that a NaN decodes as a NaN. The canonical
result is pinned so that a change in the runtime shows up here rather than downstream.

For `<f8` the stored bits are the decoded bits, except for the four NaNs. For `<f4` the decoded
value is the stored `Float32` widened to `Float`, so the bits are checked against that widening,
and what the widening must preserve is checked on the decoded values themselves: the sign of each
zero, the NaN-ness of each NaN, the exact infinities, and the magnitude of the extremes. -/
def testSpecialValues (fixtureDirectory : System.FilePath) : IO Unit := do
  let shape := [3, 4]
  let n := specialF8.size
  let bs8 := buildF8Bits shape specialF8
  let bs4 := buildF4Bits shape specialF4
  -- `<f8`: exact bits, flat and by blocks, in memory and from a file.
  let d8 ← expectOk "special f8 parse" (parse "t" bs8)
  expect "special f8 size" (d8.values.size == n)
  for i in [0:n] do
    if isNaNPattern i then
      expect s!"special f8 element {i} is the canonical NaN"
        ((d8.values[i]!).isNaN && (d8.values[i]!).toBits == canonicalNaN)
    else
      expect s!"special f8 element {i}" ((d8.values[i]!).toBits == specialF8[i]!)
  let b8 ← expectOk "special f8 blocks" (parseBlocks "t" bs8)
  expect "special f8 blocks = flat" (isBitwiseEqual (concatBlocks b8.values).data d8.values.data)
  let path8 := fixtureDirectory / "nn_data_io_npy_special_f8.npy"
  IO.FS.writeBinFile path8 bs8
  let f8 ← expectOk "special f8 file" (← Data.NPY.read path8)
  expect "special f8 readNpy = parseNpy" (isBitwiseEqual f8.values.data d8.values.data)
  let fb8 ← expectOk "special f8 file blocks" (← readBlocks path8)
  expect "special f8 file blocks = flat"
    (isBitwiseEqual (concatBlocks fb8.values).data d8.values.data)
  -- `<f4`: the widening, flat and by blocks, in memory and from a file.
  let d4 ← expectOk "special f4 parse" (parse "t" bs4)
  expect "special f4 size" (d4.values.size == n)
  for i in [0:n] do
    expect s!"special f4 element {i}"
      ((d4.values[i]!).toBits == (Float32.ofBits specialF4[i]!).toFloat.toBits)
  let b4 ← expectOk "special f4 blocks" (parseBlocks "t" bs4)
  expect "special f4 blocks = flat" (isBitwiseEqual (concatBlocks b4.values).data d4.values.data)
  let path4 := fixtureDirectory / "nn_data_io_npy_special_f4.npy"
  IO.FS.writeBinFile path4 bs4
  let f4 ← expectOk "special f4 file" (← Data.NPY.read path4)
  expect "special f4 readNpy = parseNpy" (isBitwiseEqual f4.values.data d4.values.data)
  let fb4 ← expectOk "special f4 file blocks" (← readBlocks path4)
  expect "special f4 file blocks = flat"
    (isBitwiseEqual (concatBlocks fb4.values).data d4.values.data)
  -- What the widening must preserve, checked on the decoded values themselves.
  let v := d4.values
  expect "f4 +0.0 is zero with the sign clear" (v[0]! == 0.0 && !isSignBitSet v[0]!)
  expect "f4 -0.0 is zero with the sign set" (v[1]! == 0.0 && isSignBitSet v[1]!)
  expect "f4 +inf" ((v[2]!).toBits == 0x7ff0000000000000)
  expect "f4 -inf" ((v[3]!).toBits == 0xfff0000000000000)
  for i in [4:8] do
    expect s!"f4 element {i} is the canonical NaN, whatever its sign or payload"
      ((v[i]!).isNaN && (v[i]!).toBits == canonicalNaN)
  expect "f4 largest finite" ((v[8]!).isFinite && v[8]! > 3.4028e38 && v[8]! < 3.40283e38)
  expect "f4 negative largest finite" ((v[9]!).isFinite && v[9]! < -3.4028e38)
  expect "f4 smallest subnormal" (v[10]! > 0.0 && v[10]! < 1.5e-45)
  expect "f4 negative smallest subnormal" (v[11]! < 0.0 && v[11]! > -1.5e-45)

/-- The leading-axis blocks are exactly the payload, cut at the leading-axis stride. -/
def testBlocksMatchFlat (shape : List Nat) (tag : String) : IO Unit := do
  let bs := buildF8 shape
  let flat ← expectOk s!"{tag} flat" (parse "t" bs)
  let blk ← expectOk s!"{tag} blocks" (parseBlocks "t" bs)
  let d0 := shape.headD 0
  let blockSize := (shape.drop 1).foldl (fun acc n => acc * n) 1
  expect s!"{tag} block count" (blk.values.size == d0)
  expect s!"{tag} block sizes" (blk.values.all (fun b => b.size == blockSize))
  expect s!"{tag} blocks = flat" (isBitwiseEqual (concatBlocks blk.values).data flat.values.data)

/-- Every task count decodes the same payload, bit for bit.

This is the property that makes the task count a free choice: it may be tuned for a machine
without changing what the loader returns. A block permutation, an off-by-one in the block
grouping, or a torn write would all break it. The sweep deliberately includes counts above
the block count and above the core count, which `resolveTaskCount` clamps. -/
def testParallelismAgrees : IO Unit := do
  -- Keep all eight blocks large enough to exercise eight tasks, not just two.
  let shape := [8, 257, 257]
  let count := shape.foldl (fun acc n => acc * n) 1
  expect "test payload exercises eight tasks" (resolveTaskCount (.tasks 8) 8 count == 8)
  let bs := buildF8 shape
  let flat ← expectOk "parallel flat" (parse "t" bs)
  let seq ← expectOk "sequential blocks" (parseBlocks "t" bs .sequential)
  expect "sequential = flat" (isBitwiseEqual (concatBlocks seq.values).data flat.values.data)
  for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 64] do
    let got ← expectOk s!"tasks {n}" (parseBlocks "t" bs (.tasks n))
    expect s!"tasks {n} block count" (got.values.size == seq.values.size)
    for b in [0:seq.values.size] do
      expect s!"tasks {n} block {b}" (isBitwiseEqual (got.values[b]!).data (seq.values[b]!).data)
  let auto ← expectOk "auto" (parseBlocks "t" bs .auto)
  expect "auto block count" (auto.values.size == seq.values.size)
  for b in [0:seq.values.size] do
    expect s!"auto block {b}" (isBitwiseEqual (auto.values[b]!).data (seq.values[b]!).data)

/-- Repeated concurrent decodes of one payload agree, so the result does not depend on the
order in which tasks happen to finish. -/
def testConcurrentDeterminism : IO Unit := do
  let shape := [8, 257, 257]
  let bs := buildF8 shape
  let first ← expectOk "concurrent first" (parseBlocks "t" bs .auto)
  for r in [0:8] do
    let again ← expectOk s!"concurrent repeat {r}"
      (parseBlocks s!"concurrent repeat {r}" bs .auto)
    expect s!"concurrent repeat {r} block count" (again.values.size == first.values.size)
    for b in [0:first.values.size] do
      expect s!"concurrent repeat {r} block {b}"
        (isBitwiseEqual (again.values[b]!).data (first.values[b]!).data)

/-- Fortran-order payloads are still reordered into C order by `parse`. -/
def testFortranOrder : IO Unit := do
  let shape := [2, 3]
  -- Fortran storage of [[a b c], [d e f]] is a d b e c f
  let cOrder : Array Float := #[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let mut ba := header "<f8" shape true
  for v in #[1.0, 4.0, 2.0, 5.0, 3.0, 6.0] do
    ba := Bytes.pushWordLE ba 8 (Float.toBits v).toNat
  let d ← expectOk "fortran parse" (parse "t" ba)
  for i in [0:6] do
    expect s!"fortran element {i}" ((d.values[i]!).toBits == (cOrder[i]!).toBits)

/-- The integer dtypes NumPy writes for indices and labels decode to the `Float` of each value:
`<i8` and `<i4` in two's complement (`-100`, PyTorch's ignore index, stays `-100`, and an `<i8`
of `2 ^ 53 + 1` rounds to `2 ^ 53`), `|u1` unsigned. -/
def testIntegers : IO Unit := do
  let cases : Array (String × Nat × Array Int) :=
    #[("<i8", 8, #[0, 1, -1, -100, 2 ^ 31, -(2 ^ 62), 2 ^ 53 + 1]),
      ("<i4", 4, #[0, 7, -1, -100, 2 ^ 31 - 1, -(2 ^ 31)]),
      ("|u1", 1, #[0, 1, 200, 255])]
  for (descr, width, values) in cases do
    let mut ba := header descr [values.size] false
    for v in values do
      ba := Bytes.pushWordLE ba width (v % (2 ^ (8 * width) : Int)).toNat
    match parse "t" ba with
    | .error e => throw <| IO.userError s!"npy {descr}: {e}"
    | .ok d =>
      for (got, want) in d.values.data.zip values do
        expect s!"npy {descr}: {want}" (got == Float.ofInt want)

/-- Malformed and unsupported files are rejected rather than silently decoded. -/
def testRejections : IO Unit := do
  let good := buildF8 [4, 4]
  expect "rejects bad magic" ((errorOf (parse "t" (good.set! 1 0x00))).isSome)
  expect "rejects truncated payload" ((errorOf (parse "t" (good.extract 0 (good.size - 8)))).isSome)
  expect "rejects truncated blocks"
    ((errorOf (parseBlocks "t" (good.extract 0 (good.size - 8)))).isSome)
  expect "rejects unsupported dtype" ((errorOf (parse "t" (header "<c8" [4] false))).isSome)
  expect "rejects fortran order for blocks"
    ((errorOf (parseBlocks "t" (header "<f8" [2, 2] true))).isSome)
  expect "rejects scalar shape for blocks" ((errorOf (parseBlocks "t" (buildF8 []))).isSome)

/-- Header dictionaries that differ only in their spacing and quotes, one whose `descr` value is
spelled like the key `shape`, one with a Python comment that gives `shape` too, and two whose
comment ends at a carriage return, alone and before a line feed, with the metadata they denote. -/
def headerSpellings : List (String × (String × Bool × Array Nat)) :=
  [("{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }", ("<f4", false, #[1])),
   ("{'descr' : '<f4', 'fortran_order' : False, 'shape' : (1,)}", ("<f4", false, #[1])),
   ("{\"descr\"\t:\"<f4\",\"fortran_order\":  False,\"shape\" :(1,)}", ("<f4", false, #[1])),
   ("{'descr': 'shape', 'fortran_order': True, 'shape': (2, 3)}", ("shape", true, #[2, 3])),
   ("{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), # \"shape\": (3, 2)\n}",
     ("<f8", false, #[2, 3])),
   ("{'descr': '<f8', # comment\r 'fortran_order': False, 'shape': (2, 3)}\n",
     ("<f8", false, #[2, 3])),
   ("{'descr': '<f8', # comment\r\n 'fortran_order': False, 'shape': (2, 3)}\n",
     ("<f8", false, #[2, 3]))]

/-- `parseHeader` reads each spelling of `headerSpellings` as the metadata it denotes, and rejects
a dictionary that gives `shape` twice, whose shape NumPy reads as the last, `(3, 2)`. -/
def testHeaderSpellings : IO Unit := do
  for (dict, expected) in headerSpellings do
    match parseHeader "t" dict with
    | .ok metadata => expect s!"header {dict}" (metadata == expected)
    | .error message => throw <| IO.userError s!"npy header {dict}: {message}"
  let repeated := "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), 'shape': (3, 2)}"
  if let .ok metadata := parseHeader "t" repeated then
    throw <| IO.userError s!"npy header {repeated}: read as {repr metadata}"

/-- The file-backed readers return the same bits as the in-memory parsers, name a truncated payload,
and reject a file whose header is unfit for block loading before reading its payload. -/
def testFileReaders (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "nn_data_io_npy.npy"
  let bs := buildF8 [6, 5, 7]
  IO.FS.writeBinFile path bs
  let flat ← expectOk "file flat" (← Data.NPY.read path)
  let parsed ← expectOk "memory flat" (parse "t" bs)
  expect "readNpy = parseNpy" (isBitwiseEqual flat.values.data parsed.values.data)
  let fromFile ← expectOk "file blocks" (← readBlocks path)
  let fromMemory ← expectOk "memory blocks" (parseBlocks "t" bs)
  expect "file block count" (fromFile.values.size == fromMemory.values.size)
  for b in [0:fromMemory.values.size] do
    expect s!"file block {b}"
      (isBitwiseEqual (fromFile.values[b]!).data (fromMemory.values[b]!).data)
  IO.FS.writeBinFile path (bs.extract 0 (bs.size - 8))
  for message in [errorOf (← Data.NPY.read path), errorOf (← readBlocks path)] do
    expect "file names its truncated payload"
      (match message with | some message => message.contains "NPY data truncated" | none => false)
  -- The header alone is written: a payload-free Fortran-order file must fail on the storage order,
  -- which shows the check runs before the payload read rather than as a truncation error.
  IO.FS.writeBinFile path (header "<f8" [2, 2] true)
  match ← readBlocks path with
  | .ok _ => expect "file rejects fortran order for blocks" false
  | .error message =>
      expect "fortran rejection names the storage order" ((message.splitOn "C-order").length > 1)
  IO.FS.writeBinFile path (header "<f8" [] false)
  match ← readBlocks path with
  | .ok _ => expect "file rejects scalar shape for blocks" false
  | .error message =>
      expect "scalar rejection names the leading axis"
        ((message.splitOn "leading axis").length > 1)

/-- `parse` and `read` with `leadingPrefix` decode only the requested C-order rows, even when later
rows are absent, and reject a prefix of a Fortran-order array. -/
def testPrefixReaders (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "nn_data_io_npy_prefix.npy"
  for bytes in #[buildF8 [6, 5], buildF4 [6, 5]] do
    let full ← expectOk "prefix reference" (parse "t" bytes)
    let hdr ← expectOk "prefix header" (Header.parse "t" bytes)
    let prefixOnly := bytes.extract 0 (hdr.dataStart + 10 * hdr.elementBytes)
    let selected ← expectOk "memory prefix"
      (parse "t" prefixOnly (leadingPrefix := some #[2, 5]))
    expect "prefix shape" (selected.shape == #[2, 5])
    expect "prefix size" (selected.values.size == 10)
    for i in [:10] do
      expect s!"prefix element {i}" ((selected.values[i]!).toBits == (full.values[i]!).toBits)
    expect "full reader rejects missing later rows" ((errorOf (parse "t" prefixOnly)).isSome)
    expect "prefix rejects wrong trailing shape"
      ((errorOf (parse "t" bytes (leadingPrefix := some #[2, 4]))).isSome)
    expect "prefix rejects too many rows"
      ((errorOf (parse "t" bytes (leadingPrefix := some #[7, 5]))).isSome)
    expect "prefix rejects missing requested data"
      ((errorOf (parse "t" (prefixOnly.extract 0 (prefixOnly.size - 1))
        (leadingPrefix := some #[2, 5]))).isSome)
    IO.FS.writeBinFile path prefixOnly
    let fromFile ← expectOk "file prefix" (← Data.NPY.read path (leadingPrefix := some #[2, 5]))
    expect "file prefix shape" (fromFile.shape == selected.shape)
    expect "file prefix = memory prefix" (isBitwiseEqual fromFile.values.data selected.values.data)
  -- A complete Fortran-order file, which reads whole, rejected for its storage order.
  let fortran := Id.run do
    let mut ba := header "<f8" [2, 2] true
    for i in [0:4] do
      ba := Bytes.pushWordLE ba 8 (sample i).toBits.toNat
    pure ba
  let orderError := fun (result : Except String Contents) =>
    match result with
    | .error message => (message.splitOn "C-order").length > 1
    | .ok _ => false
  expect "a whole Fortran-order array reads" ((errorOf (parse "t" fortran)).isNone)
  expect "prefix rejects a Fortran-order array"
    (orderError (parse "t" fortran (leadingPrefix := some #[1, 2])))
  IO.FS.writeBinFile path fortran
  expect "file prefix rejects a Fortran-order array"
    (orderError (← Data.NPY.read path (leadingPrefix := some #[1, 2])))

/-- Run every check, with the fixture files under `.lake/build/tmp`. -/
def run : IO Unit := do
  IO.println "-- npy loader --"
  let fixtureDirectory : System.FilePath := ".lake/build/tmp"
  IO.FS.createDirAll fixtureDirectory
  testRoundTrip
  testSpecialValues fixtureDirectory
  testBlocksMatchFlat [4, 6] "2d"
  testBlocksMatchFlat [3, 5, 7] "3d"
  testBlocksMatchFlat [5] "1d"
  testBlocksMatchFlat [3, 0] "empty blocks"
  testBlocksMatchFlat [0, 3] "no blocks"
  testParallelismAgrees
  testConcurrentDeterminism
  testFortranOrder
  testIntegers
  testRejections
  testHeaderSpellings
  testFileReaders fixtureDirectory
  testPrefixReaders fixtureDirectory
  IO.println "npy loader: ok"

end TorchLeanTest.Data.NPY

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import FloatLib.Floats
public import TorchLean.CUDA.Tree.Device
public import TorchLeanExamples.Tree.Types
public import TorchLeanTest.Harness

/-!
# Tree arenas on the device

The checks upload arenas of binary and rose trees with binary64, binary32, binary16 and configured
12-bit, 17-bit, 65-bit and 256-bit scalars, download them and compare the blocks byte for byte, both
as `Tree.DeviceArena.download` reads them and as the runtime returns them, and the decoded trees by
their bit patterns. Besides pseudorandom bit patterns, each format gets trees of its special values:
both zeros, both infinities, quiet and signaling NaNs with payloads, and the smallest and largest
subnormals and normals. Lean's `Float` and `Float32` hold a single NaN, so for them the payloads are
checked in raw device blocks. The empty batch comes back with no root, and an assignment of a
constant, a value of a mutual block of two types and so of a signature of two sorts, comes back with
its operand. The runtime must reject a handle read with another scalar storage, width or descriptor
(binary16 read as bfloat16 among them), blocks that do not match their descriptor and sizes that
overflow.
-/
@[expose] public section

namespace TorchLeanTest.Tree.Arena
open TorchLean

open Kernel TorchLeanExamples.Tree.Types
open FloatLib.Floats
open TorchLeanTest.Harness (expect refuses)

variable {α : Type}

/-- The full encoding of a scalar. -/
def bits [Numeric.Word α] (x : α) : Nat := (Numeric.Word.toBits x).toNat

/-- The scalar whose encoding is made of pseudorandom words from `w`, enough to fill its width. -/
def scalarOf [Numeric.Word α] (w : UInt64) : α := Id.run do
  let mut word := 0
  let mut state := w
  for j in [:Numeric.Word.width α / 64 + 1] do
    word := word + state.toNat * 2 ^ (64 * j)
    state := Random.splitmix64 state
  return Numeric.Word.ofNatBits word

/-- The exponent and fraction widths of a precision. -/
def fieldWidths : ScalarFormat → Nat × Nat
  | .native .binary32 => (8, 23)
  | .native .binary64 => (11, 52)
  | .binary f => (f.expWidth, f.fracWidth)

/-- The special encodings of a binary format with `e` exponent and `f` fraction bits: both zeros,
both infinities, a quiet NaN, a signaling NaN, a NaN with every fraction bit set, a negative NaN
with a payload, the smallest and largest subnormals and normals, and the negative smallest
subnormal. -/
def specials (e f : Nat) : List Nat :=
  let sign := 2 ^ (e + f)
  let inf := (2 ^ e - 1) * 2 ^ f
  [0, sign, inf, sign + inf, inf + 2 ^ (f - 1), inf + 1, inf + 2 ^ f - 1,
    sign + inf + 2 ^ (f - 1) + 1, 1, 2 ^ f - 1, 2 ^ f, inf - 1, sign + 1]

/-- The binary tree with the scalars `xs` down its left spine. -/
def spine (xs : List α) : BTree α := xs.foldr (fun x t => .node t x .leaf) .leaf

/-- The arena of a binary tree. -/
def arenaOfBTree [Inhabited α] (t : BTree α) : Tree.Arena α :=
  Tree.Arena.encode (σ := BTree.sig) (T := fun _ => BTree α) (s := 0) t

/-- The arena of a rose tree. -/
def arenaR [Inhabited α] (t : Rose α) : Tree.Arena α :=
  Tree.Arena.encode (σ := Rose.sig) (T := fun _ => Rose α) (s := 0) t

/-- The arena of a batch of binary trees, one per row of level zero. -/
def batchB [Inhabited α] (ts : List (BTree α)) : Tree.Arena α :=
  Tree.Arena.ofValues (σ := BTree.sig) (T := fun _ => BTree α) (ts.map (⟨0, ·⟩))

/-- The binary tree that an arena decodes to, with each scalar replaced by its encoding. -/
def decodeB [Numeric.Word α] (a : Tree.Arena α) : Option (BTree Nat) :=
  (a.decode (σ := BTree.sig) (fun _ => BTree α) 0).map (·.map bits)

/-- The rose tree that an arena decodes to, with each scalar replaced by its encoding. -/
def decodeR [Numeric.Word α] (a : Tree.Arena α) : Option (Rose Nat) :=
  (a.decode (σ := Rose.sig) (fun _ => Rose α) 0).map (·.map bits)

mutual
/-- Programs of a signature of two sorts: an assignment of an operand to a variable. -/
inductive Prog where
  | assign (v : UInt64) (e : Operand)
  deriving BEq, Tree.Sig.Inductive

/-- Operands, the second sort: constants and variables. -/
inductive Operand where
  | const (x : Float)
  | var (v : UInt64)
  deriving BEq, Tree.Sig.Inductive
end

/-- The little-endian bytes of words of `width` bytes. -/
def bytesLE (width : Nat) (words : Array Nat) : ByteArray :=
  ⟨words.flatMap fun w => (Array.range width).map fun j => (w / 256 ^ j % 256).toUInt8⟩

/-- A level of a binary64 arena with the given tag, index and scalar columns. -/
def level (tag : Array UInt64) (index : Array (Array UInt64)) (scalar : Array (Array Float)) :
    Tree.Arena.Level Float :=
  ⟨tag, index, scalar⟩

/-- Checks that a device round trip of an arena of signature `σ` returns the same blocks, from
the runtime and through `Tree.DeviceArena.download`, and an arena that decodes to `expected`. -/
@[noinline, nospecialize] def checkDevice {β : Type} [BEq β] [Scalar α]
    (label : String) (σ : Tree.Sig)
    (a : Tree.Arena α) (decode : Tree.Arena α → Option β) (expected : Option β) : IO Unit := do
  let p := Scalar.precision α
  let width := p.bytes
  let c := a.columns σ
  let d ← Tree.Arena.upload σ a
  let words ← d.handle.words p.tag p.descriptor width.toUInt64
  let scalars ← d.handle.scalars p.tag p.descriptor width.toUInt64
  expect s!"{label}: the runtime returned another words block" (words.data == c.words.data)
  expect s!"{label}: the runtime returned another scalar block"
    (scalars.data == (c.scalars width).data)
  expect s!"{label}: the handle keeps other level sizes than the arena's"
    ((← d.handle.sizes).map (·.toNat) == c.sizes)
  let back ← d.download
  let c' := back.columns σ
  expect s!"{label}: level sizes changed on the device" (c'.sizes == c.sizes)
  expect s!"{label}: the words block changed on the device" (c'.words.data == c.words.data)
  expect s!"{label}: the scalar block changed on the device"
    ((c'.scalars width).data == (c.scalars width).data)
  expect s!"{label}: the downloaded arena does not decode" (decode back == expected)

/-- The device checks for scalars of one type: pseudorandom and special encodings in binary and
rose trees. -/
@[noinline, nospecialize] def checkDeviceTrees [Scalar α] [Inhabited α] (label : String) :
    IO Unit := do
  let (e, f) := fieldWidths (Scalar.precision α)
  let xs : List α := (specials e f).map Numeric.Word.ofNatBits
  for (name, t) in [("leaf", BTree.leaf), ("random", BTree.random (scalarOf (α := α)) 20000 17),
      ("caterpillar", BTree.caterpillar (scalarOf 5) 200), ("specials", spine xs)] do
    checkDevice s!"{label} {name}" BTree.sig (arenaOfBTree t) decodeB (some (t.map bits))
  for (name, t) in [("random", Rose.random (scalarOf (α := α)) 20000 19),
      ("specials", Rose.node (scalarOf 3) (xs.map (Rose.node · [])))] do
    checkDevice s!"{label} rose {name}" Rose.sig (arenaR t) decodeR (some (t.map bits))

/-- Checks that the runtime rejects a handle read with another scalar storage, width or
descriptor, while it reads a handle with its own. -/
def checkHandles : IO Unit := do
  let p := Scalar.precision Float
  let d ← Tree.Arena.upload BTree.sig (arenaOfBTree (BTree.perfect (2.5 : Float) 4))
  let reads : List (String × UInt32 × String × UInt64) := [("binary32", 0, "binary32", 4),
    ("another width", 1, "binary64", 4), ("another descriptor", 1, "binary32", 8),
    ("byte storage", 2, p.descriptor, 8)]
  for (name, format, descriptor, width) in reads do
    refuses s!"binary64 read as {name}" "another layout"
      (d.handle.words format descriptor width)
    refuses s!"binary64 scalars read as {name}" "another layout"
      (d.handle.scalars format descriptor width)
  let half ← Tree.Arena.upload BTree.sig
      (arenaOfBTree (BTree.perfect (scalarOf 3 : ExecFloat.Binary 5 10) 4))
  let bfloat := Scalar.precision (ExecFloat.Binary 8 7)
  let halfPrecision := Scalar.precision (ExecFloat.Binary 5 10)
  expect "handles: bfloat16 and binary16 have different storage"
    (bfloat.tag == halfPrecision.tag && bfloat.bytes == halfPrecision.bytes)
  refuses "binary16 read as bfloat16" "another layout"
    (half.handle.scalars bfloat.tag bfloat.descriptor 2)

/-- Checks that the runtime rejects uploads whose blocks do not match their description, whose
sizes overflow or whose scalar layout it cannot store, that it keeps the level sizes of a handle,
and that it keeps empty blocks. -/
def checkUploads : IO Unit := do
  let p := Scalar.precision Float
  let zeros (n : Nat) : ByteArray := ⟨Array.replicate n 0⟩
  -- Two rows with two index slots and one binary64 slot take 48 and 16 bytes.
  let up := Tree.Arena.Handle.ofBlocks p.tag p.descriptor
  for sizes in [#[2], #[1, 1]] do
    let h ← up 8 2 1 sizes (zeros 48) (zeros 16)
    expect s!"uploads: a handle of level sizes {sizes} keeps {← h.sizes}" ((← h.sizes) == sizes)
  let uploads : List (String × String × IO Tree.Arena.Handle) := [
    ("a short words block", "words block", up 8 2 1 #[1] (zeros 16) (zeros 8)),
    ("a long scalar block", "scalar block", up 8 2 1 #[1] (zeros 24) (zeros 16)),
    ("levels of more rows than the blocks", "words block", up 8 2 1 #[1, 1] (zeros 24) (zeros 8)),
    ("too many rows", "overflow", up 8 3 1 #[2 ^ 62] (zeros 0) (zeros 0)),
    -- `1 + (2 ^ 64 - 1)` rows, which a 64-bit count would take for one.
    ("level sizes that overflow", "level sizes overflow",
      up 8 2 1 #[1, 0xFFFFFFFFFFFFFFFF] (zeros 24) (zeros 8)),
    ("too many index slots", "overflow", up 8 0xFFFFFFFFFFFFFFFF 1 #[1] (zeros 0) (zeros 8)),
    ("an unknown storage", "invalid scalar layout",
      Tree.Arena.Handle.ofBlocks 3 p.descriptor 8 2 1 #[1] (zeros 24) (zeros 8)),
    ("empty scalar words", "invalid scalar layout",
      Tree.Arena.Handle.ofBlocks 2 p.descriptor 0 2 1 #[1] (zeros 24) (zeros 0)),
    ("binary64 in four bytes", "native scalar width", up 4 2 1 #[1] (zeros 24) (zeros 4))]
  for (name, expected, upload) in uploads do
    refuses s!"upload of {name}" expected upload
  let empty ← up 8 2 1 #[] (zeros 0) (zeros 0)
  let words ← empty.words p.tag p.descriptor 8
  let scalars ← empty.scalars p.tag p.descriptor 8
  expect "uploads: empty blocks came back non-empty" (words.size == 0 && scalars.size == 0)
  expect "uploads: an empty handle has levels" ((← empty.sizes).isEmpty)

/-- Checks that the runtime keeps every special encoding of the native formats, NaN payloads
included, which Lean's `Float` and `Float32` do not hold. -/
def checkNativeSpecials : IO Unit := do
  for p in [Scalar.precision Float, Scalar.precision Float32] do
    let (e, f) := fieldWidths p
    let xs := specials e f
    let scalars := bytesLE p.bytes xs.toArray
    let words : ByteArray := ⟨Array.replicate (8 * xs.length) 0⟩
    let h ← Tree.Arena.Handle.ofBlocks p.tag p.descriptor p.bytes.toUInt64 0 1
      #[xs.length.toUInt64] words scalars
    let back ← h.scalars p.tag p.descriptor p.bytes.toUInt64
    expect s!"{p.descriptor}: the runtime changed a special encoding" (back.data == scalars.data)

/-- The device checks: the rejections of the runtime, the special encodings of the native formats,
round trips for each scalar type, the empty batch and a program of a signature of two sorts. -/
def runCUDA : IO Unit := do
  checkHandles
  checkUploads
  checkNativeSpecials
  checkDeviceTrees (α := Float) "binary64"
  checkDeviceTrees (α := Float32) "binary32"
  checkDeviceTrees (α := ExecFloat.Binary 5 10) "binary16"
  checkDeviceTrees (α := ExecFloat.Binary 5 6) "12-bit"
  checkDeviceTrees (α := ExecFloat.Binary 5 11) "17-bit"
  checkDeviceTrees (α := ExecFloat.Binary 11 53) "65-bit"
  checkDeviceTrees (α := ExecFloat.Binary 15 240) "256-bit"
  checkDevice "empty batch" BTree.sig (batchB ([] : List (BTree Float))) decodeB none
  let program := Prog.assign 7 (.const 2.5)
  checkDevice (β := Prog) "two sorts" Prog.sig
    (Tree.Arena.encode (σ := Prog.sig) (T := Prog.SigFamily) (s := 0) program)
    (·.decode (σ := Prog.sig) Prog.SigFamily 0) (some program)
  IO.println "  tree arenas: device round trips are byte for byte, bad reads and uploads refused"

end TorchLeanTest.Tree.Arena

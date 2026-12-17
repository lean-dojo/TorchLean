/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import TorchLean.Tensor.Einops.Elab.Einsum
public meta import TorchLean.Tensor.Einops.Elab.Pack
public meta import TorchLean.Tensor.Literal
public meta import TorchLean.Tensor.Einops.Elab.Transform
public meta import TorchLean.Tensor.Tactic.Einops.Report
public import TorchLean.Tensor.Bytes
public meta import TorchLean.Tensor.Bytes
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Reduce.Fold
public import TorchLean.Tensor.Tactic.Init
public import TorchLeanTest.Harness
public import TorchLean.NN.TensorTransfer

/-!
# Tensor storage through the C kernels

These checks run the C kernels of `csrc/cpu/torchlean_tensor.c` and the core `FloatArray` and
`ByteArray` primitives that compiled code calls. The packed `Float` arithmetic truncates unequal
buffers, `torchlean_float_array_append_slice` keeps order under aliasing and clamps big-`Nat`
bounds, byte slicing through `ByteArray.copySlice` clamps before it allocates, and mixed `UInt8`
and `Float` arithmetic promotes to `Float`.
Compiled stacking runs `stackLeadingFast`, which `Tensor.stackLeading_eq_stackLeadingFast` proves
equal to `dim`. Its packed `Float` copies run native C code, so its values are compared with
coordinate construction, including signed zeros, a NaN, and empty tensors.

The little-endian readers of `TorchLean.Bytes` zero-extend a word that runs past the end of the
bytes: from no bytes `wordFromLE`, `uint64LE` and `uint32LE` read `0`, and from the bytes `[1, 2]`
the words at offset `0` are `0x0201` and at offset `1` are `0x02`.

The tensor API is universe-polymorphic in the scalar type: over `ULift.{1} Nat`, a type in `Type 1`
with the low-priority `Array` storage, the scalar, item, indexing, reshape and callback
constructors and `Tensor.map` back to `Nat` compute the expected entries.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.Storage
open TorchLean
open TorchLeanTest.Harness (expect)

/-- The `UInt8` vector `[1, 2, 3]`, left operand of the mixed `UInt8` and `Float` arithmetic. -/
def bytes : Tensor UInt8 [3] :=
  Tensor.ofFn fun
    | ⟨0, _⟩ => 1
    | ⟨1, _⟩ => 2
    | _ => 3

/-- The `Float` vector `[0.5, 1.5, 2.5]`, right operand of the mixed arithmetic and input of the
coordinate reads and updates. -/
def floats : Tensor Float [3] :=
  Tensor.ofFn fun
    | ⟨0, _⟩ => 0.5
    | ⟨1, _⟩ => 1.5
    | _ => 2.5

/-- The bytes `[1, 2]`, shorter than every word read from them below. -/
def twoBytes : ByteArray := ByteArray.mk #[1, 2]

#guard Bytes.wordFromLE .empty 0 1 == 0 && Bytes.uint64LE .empty 0 == 0 &&
  Bytes.uint32LE .empty 0 == 0
#guard Bytes.wordFromLE twoBytes 0 8 == 0x0201 && Bytes.uint64LE twoBytes 0 == 0x0201 &&
  Bytes.uint32LE twoBytes 0 == 0x0201
#guard Bytes.wordFromLE twoBytes 1 4 == 0x02 && Bytes.uint64LE twoBytes 1 == 0x02 &&
  Bytes.uint32LE twoBytes 1 == 0x02

/-- Native byte slicing must clamp before allocating, even for heap-allocated naturals. -/
def checkByteSliceBounds : IO Unit := do
  let source := ByteArray.mk #[10, 20, 30, 40]
  let output := ByteArray.mk #[1, 2]
  let endpoints := [0, 1, 3, 4, 5, 2^64, 2^64 + 1, 2^200]
  for start in endpoints do
    for stop in endpoints do
      let actual := Storage.byteBufferAppendSlice source start stop output
      expect s!"byte slice clamp {start}:{stop}"
        (actual.data == output.data ++ source.data.extract start stop)

/-- Compare compiled stacking with coordinate construction on packed and boxed storage. -/
def checkStack : IO Unit := do
  let components : Fin 5 → Tensor Float [2, 3] := fun i =>
    Tensor.ofFlatFn fun ⟨index, _⟩ =>
      if index % 3 = 0 then
        if index = 0 then -0.0 else Float.ofBits 0x7ff8000000000017
      else (i.val * 10 + index).toFloat
  let actual := Tensor.stackLeading components
  let expected : Tensor Float [5, 2, 3] :=
    Tensor.ofCoordFn fun coordinate => components coordinate.1 coordinate.2
  expect "Float stacking agrees bit for bit with coordinate construction"
    (Tensor.foldl (· && ·) true
      (Tensor.zipWith (fun x y => x.toBits == y.toBits) actual expected))
  let boxed : Fin 4 → Tensor Nat [3] := fun i =>
    Tensor.ofFn fun j => i.val * 100 + j.val
  let boxedActual := Tensor.stackLeading boxed
  let boxedExpected : Tensor Nat [4, 3] :=
    Tensor.ofCoordFn fun coordinate => boxed coordinate.1 coordinate.2
  expect "boxed stacking agrees with coordinate construction"
    (Tensor.foldl (· && ·) true
      (Tensor.zipWith (· == ·) boxedActual boxedExpected))
  let emptyTail := Tensor.stackLeading
    (fun (_ : Fin 6) => Tensor.full [0] (0 : Float))
  let emptyHead := Tensor.stackLeading
    (fun (i : Fin 0) => (nomatch i : Tensor Float [3]))
  expect "stacking preserves empty outputs"
    (Tensor.foldl (fun count _ => count + 1) (0 : Nat) emptyTail == 0 &&
      Tensor.foldl (fun count _ => count + 1) (0 : Nat) emptyHead == 0)

/-- Values of every binary32 rounding case: signed zeros, ties to even below and above the
largest finite binary32 value, binary32 subnormals and values that round to zero, both infinities,
a NaN, binary64 values with no binary32 neighbour as close, and generated values over a wide
exponent range. -/
def float32Cases : Array Float :=
  #[0.0, -0.0, 1.0, -1.0, 0.1, 1.0 + 2.0 ^ (-24 : Float), 1.0 + 3.0 * 2.0 ^ (-25 : Float),
    3.4028235677973366e38, 3.4028235677973366e38 * (1 + 2.0 ^ (-30 : Float)), 1.0e39, -1.0e39,
    1.401298464324817e-45, 7.006492321624085e-46, 7.006492321624087e-46, 1.0e-46, -1.0e-46,
    1.1754942106924411e-38, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 4.9406564584124654e-324] ++
  (Array.range 4096).map fun i =>
    Float.sin (i.toFloat * 1.7) * Float.pow 2.0 ((i % 300).toFloat - 150.0)

/-- `TensorTransfer.float32Array`, which compiled code runs as the C loop
`torchlean_float32_array_of_float_array`, rounds every entry as `Float.toFloat32` does, and
`TensorTransfer.float32OfFloat` gives the entries of `Tensor.map Float.toFloat32`. -/
def checkFloat32Array : IO Unit := do
  let values := float32Cases
  let rounded := TorchLean.TensorTransfer.float32Array ⟨values⟩
  expect "float32Array: one entry per entry" (rounded.size == values.size)
  expect "float32Array: the bits of Float.toFloat32 at every entry"
    ((rounded.zip values).all fun (x, v) => x.toBits == v.toFloat32.toBits)
  let tensor : Tensor Float [float32Cases.size] := Tensor.ofFlatFn fun i => values[i.val]!
  let viaMap := Tensor.map Float.toFloat32 tensor
  let native := TorchLean.TensorTransfer.float32OfFloat tensor
  expect "float32OfFloat: the bits of Tensor.map Float.toFloat32"
    ((native.to (Array Float32)).map (·.toBits) == (viaMap.to (Array Float32)).map (·.toBits))
  -- Repeated values, which the C loop may give one shared box: each case three times over,
  -- interleaved with a one-hot pattern, signed zeros next to each other and NaNs whose payloads
  -- survive the rounding (the bits, not the values, decide which entries share).
  let nans := #[Float.ofBits 0x7FF8000000000001, Float.ofBits 0xFFF8000020000000,
    Float.ofBits 0x7FF8000040000000]
  let repeated := (Array.range (3 * values.size)).map (fun i => values[i % values.size]!) ++
    (Array.range 10000).map (fun i => if i % 70 == i / 70 % 70 then 1.0 else 0.0) ++
    #[0.0, -0.0, -0.0, 0.0] ++ nans ++ nans.reverse
  let shared := TorchLean.TensorTransfer.float32Array ⟨repeated⟩
  expect "float32Array: repeated values keep the bits of Float.toFloat32 at every entry"
    (shared.size == repeated.size &&
      (shared.zip repeated).all fun (x, v) => x.toBits == v.toFloat32.toBits)
  -- `TensorTransfer.float32Values`, which compiled code runs as the C loop
  -- `torchlean_float_array_of_float32_array`, widens every entry as `Float32.toFloat` does, and it
  -- is the upload flattening of binary32 tensors.
  let widened := TorchLean.TensorTransfer.float32Values shared
  expect "float32Values: the bits of Float32.toFloat at every entry"
    (widened.size == shared.size &&
      (widened.data.zip shared).all fun (w, x) => w.toBits == x.toFloat.toBits)
  let flat := match TorchLean.TensorTransfer.toFloatArray? (α := Float32) with
    | some flatten => flatten native
    | none => FloatArray.emptyWithCapacity 0
  expect "flattenFloat32: the widened entries in order"
    (flat.data.map (·.toBits) == (native.to (Array Float32)).map (·.toFloat.toBits))

/--
Check native slice bounds, aliasing, buffer round trips, and mixed-element arithmetic.
-/
def run : IO Unit := do
  checkStack
  checkByteSliceBounds
  let floatSource := FloatArray.mk #[0.25, 0.5, 0.75]
  let floatRoundtrip : FloatArray := (Tensor.from floatSource).to FloatArray
  expect "FloatArray conversion preserves packed values"
    (floatRoundtrip.data == floatSource.data)

  let floatStorage := (inferInstance : Storage Float)
  let wideFloatSource :=
    FloatArray.mk #[0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
      6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
  let wideFloatCopy :=
    floatStorage.appendSlice wideFloatSource 2 11
      (FloatArray.mk #[99.0])
  expect "FloatArray bulk slice preserves order"
    (wideFloatCopy.data ==
      #[99.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
  let aliasedFloatCopy :=
    floatStorage.appendSlice wideFloatSource 1 9 wideFloatSource
  expect "FloatArray bulk slice handles aliased source and output"
    (aliasedFloatCopy.data ==
      #[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  let huge : Nat := 2 ^ 100
  let hugeStopCopy :=
    floatStorage.appendSlice wideFloatSource 0 huge
      (FloatArray.mk #[99.0])
  expect "FloatArray bulk slice clamps a big-Nat stop"
    (hugeStopCopy.data ==
      #[99.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
        6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
  let hugeStartCopy :=
    floatStorage.appendSlice wideFloatSource huge (huge + 20)
      (FloatArray.mk #[99.0])
  expect "FloatArray bulk slice clamps a big-Nat start"
    (hugeStartCopy.data == #[99.0])

  -- Buffer primitives are total even when callers bypass matching tensor shapes.
  let shortFloat := FloatArray.mk #[2.0]
  let longFloat := FloatArray.mk #[4.0, 8.0]
  let shortByte := ByteArray.mk #[2]
  let longByte := ByteArray.mk #[4, 8]
  let emptyFloat := FloatArray.mk #[]
  let emptyByte := ByteArray.mk #[]
  let kernels := #[
    ("add", Native.floatBufferBinary .add, #[6.0]),
    ("sub", Native.floatBufferBinary .sub, #[-2.0]),
    ("mul", Native.floatBufferBinary .mul, #[8.0]),
    ("div", Native.floatBufferBinary .div, #[0.5])]
  for (label, kernel, expected) in kernels do
    expect s!"native {label} truncates unequal buffer lengths"
      ((kernel shortFloat longFloat).data == expected)
    expect s!"native {label} accepts empty left buffers"
      (kernel emptyFloat longFloat).data.isEmpty
    expect s!"native {label} accepts empty right buffers"
      (kernel longFloat emptyFloat).data.isEmpty
  expect "byte/float addition truncates unequal buffers"
    ((Native.byteFloatBufferBinary .add shortByte longFloat).data ==
      #[6.0])
  expect "float/byte addition truncates unequal buffers"
    ((Native.floatByteBufferBinary .add shortFloat longByte).data ==
      #[6.0])
  expect "byte/float addition accepts empty buffers"
    (Native.byteFloatBufferBinary .add
      emptyByte longFloat).data.isEmpty
  expect "float/byte addition accepts empty buffers"
    (Native.floatByteBufferBinary .add
      longFloat emptyByte).data.isEmpty

  let byteSource := ByteArray.mk #[1, 2, 3]
  let byteRoundtrip : ByteArray := (Tensor.from byteSource).to ByteArray
  expect "ByteArray conversion preserves packed values"
    (byteRoundtrip.data == byteSource.data)

  let multiplied : Tensor Float [3] := Tensor.mul bytes floats
  expect "UInt8 * Float infers Float output"
    (multiplied.to (Array Float) == #[0.5, 3.0, 7.5])

  let subtracted : Tensor Float [3] := bytes - floats
  expect "UInt8 - Float infers Float output"
    (subtracted.to (Array Float) == #[0.5, 0.5, 0.5])

  let divided : Tensor Float [3] := bytes / floats
  expect "UInt8 / Float infers Float output"
    (divided.to (Array Float) == #[2.0, 2.0 / 1.5, 3.0 / 2.5])

  let floatCoordinate : Shape.Coord [3] :=
    (⟨1, by decide⟩, PUnit.unit)
  expect "typed coordinate lookup"
    (floats floatCoordinate == 1.5)
  let replaced := floats.set floatCoordinate 9.5
  expect "packed Float update"
    (replaced.to (Array Float) == #[0.5, 9.5, 2.5])
  let modified := replaced.modify floatCoordinate (· + 0.5)
  expect "packed Float modify"
    (modified.to (Array Float) == #[0.5, 10.0, 2.5])
  expect "runtime coordinate lookup"
    (floats.get? [2] == some 2.5)
  expect "runtime coordinate validation rejects wrong rank"
    (floats.get? [0, 0] == none)
  expect "runtime coordinate replacement"
    ((floats.set? [0] 7.0).map (Tensor.to · (Array Float)) ==
      some #[7.0, 1.5, 2.5])
  expect "runtime coordinate replacement and modification reject a wrong rank or bound"
    ((floats.set? [0, 0] 7.0).isNone && (floats.modify? [3] (· + 0.5)).isNone)
  expect "runtime lookup after a runtime modification reads the modified entry (get_modify_self)"
    ((floats.modify? [1] (· + 0.5)).bind (·.get? [1]) == some 2.0)

  IO.println "  tensor storage and mixed-element promotion: passed"
  checkFloat32Array
  IO.println "  binary32 rounding of a binary64 array: passed"

/-! ## Scalars in a higher universe -/

/-- A natural number lifted to `Type 1`. -/
abbrev Lifted : Type 1 := ULift.{1} Nat

/-- The vector `[0, 1, 2, 3, 4, 5]` over `Lifted`. -/
def liftedVector : Tensor Lifted [6] := Tensor.ofFn fun index => ⟨index.val⟩

#guard (Tensor.scalar (⟨7⟩ : Lifted)).item.down == 7
#guard liftedVector[(4 : Fin 6)].down == 4
#guard ((liftedVector.reshape [2, 3]).get (1, 2, PUnit.unit)).down == 5
#guard ((Tensor.ofCoordFn (s := [2, 3]) fun c =>
    (⟨(Shape.Coord.toList _ c).foldl (· * 10 + ·) 0⟩ : Lifted)).get
  (1, 2, PUnit.unit)).down == 12
#guard (Tensor.ofCoordFn (s := [2, 3]) fun (i, j, _) => (⟨3 * i.val + j.val⟩ : Lifted))[
  ((1 : Fin 2), (2 : Fin 3))].down == 5
#guard ((Tensor.map ULift.down liftedVector).to (Array Nat)) == #[0, 1, 2, 3, 4, 5]

end TorchLeanTest.Tensor.Storage

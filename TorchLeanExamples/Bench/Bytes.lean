/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Data.Dataset

/-!
# Reading the benchmark data files

`scripts/datasets/prepare_bench_data.py` writes the benchmarks' data as NPY files of version 1.
`npyData` checks the magic bytes and the version and returns the bytes with the offset of the first
data byte; the readers below decode little-endian words at a byte offset, `0` for the bytes past the
end. `argmaxAt` is the class a row of logits predicts.
-/

@[expose] public section

namespace TorchLeanExamples.Bench

/-- The byte at `i`, `0` past the end. -/
@[inline] def byteAt (bytes : ByteArray) (i : Nat) : UInt8 := bytes[i]?.getD 0

/-- The data of an NPY file of version 1, with the offset of its first data byte. -/
def npyData (path : System.FilePath) : IO (ByteArray × Nat) := do
  let bytes ← IO.FS.readBinFile path
  unless bytes.size ≥ 10 && byteAt bytes 0 == 0x93 && byteAt bytes 6 == 1 do
    throw <| IO.userError s!"{path}: not an NPY file of version 1"
  pure (bytes, 10 + (byteAt bytes 8).toNat + 256 * (byteAt bytes 9).toNat)

/-- The little-endian `uint32` at byte `i`. -/
@[inline] def u32At (bytes : ByteArray) (i : Nat) : UInt32 :=
  (byteAt bytes i).toUInt32 ||| ((byteAt bytes (i + 1)).toUInt32 <<< 8) |||
    ((byteAt bytes (i + 2)).toUInt32 <<< 16) ||| ((byteAt bytes (i + 3)).toUInt32 <<< 24)

/-- The little-endian `uint64` at byte `i`. -/
@[inline] def u64At (bytes : ByteArray) (i : Nat) : UInt64 :=
  (List.range 8).foldl (fun acc k => acc ||| ((byteAt bytes (i + k)).toUInt64 <<< (8 * k).toUInt64))
    0

/-- The little-endian binary32 word at byte `i`, widened exactly. -/
@[inline] def f32At (bytes : ByteArray) (i : Nat) : Float :=
  (Float32.ofBits (u32At bytes i)).toFloat

/-- The little-endian binary64 word at byte `i`. -/
@[inline] def f64At (bytes : ByteArray) (i : Nat) : Float :=
  Float.ofBits (u64At bytes i)

/-- The little-endian `int64` at byte `i`, for values below `2^63`. -/
@[inline] def i64At (bytes : ByteArray) (i : Nat) : Nat :=
  (u64At bytes i).toNat

/-- The index of the largest of `values[offset : offset + width]`, the first on ties. -/
def argmaxAt (values : Array Float) (offset width : Nat) : Nat := Id.run do
  let mut best := 0
  for j in [1:width] do
    if values.getD (offset + j) 0 > values.getD (offset + best) 0 then best := j
  return best

end TorchLeanExamples.Bench

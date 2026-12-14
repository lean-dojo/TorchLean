/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Checkpoint
public import TorchLean.NN.Data.Loader
public import TorchLean.Tensor.TensorPack
public import TorchLeanTest.Harness

/-!
# Exact reads and loader epochs

Regression checks for the one exact-length reader and the lazy epoch. `Data.readExact` returns
exactly the requested bytes, or the count it found when the file ends first, and a checkpoint turns
that count into its truncation error. An epoch's batches are the collated stream of the loader's
samples in shuffled order, `firstBatch` is its first batch, and both reject a loader with no full
batch with the same error message.
-/

@[expose] public section

namespace TorchLeanTest.Data.Readers
open TorchLean
open TorchLeanTest.Harness (expect refuses)

/-- `Data.readExact` on a five-byte file: a longer request reports the five bytes it found, and an
exact or shorter one returns that prefix. -/
def checkReadExact (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "nn_data_read_exact.bin"
  IO.FS.writeBinFile path ⟨#[1, 2, 3, 4, 5]⟩
  let read (count : Nat) : IO (Except Nat ByteArray) :=
    IO.FS.withFile path .read fun handle => Data.readExact handle count id
  expect "readExact reports the bytes of a short read"
    (match ← read 8 with | .error 5 => true | _ => false)
  for count in [0, 3, 5] do
    expect s!"readExact reads {count} bytes"
      (match ← read count with
        | .ok bytes => bytes.data == (#[1, 2, 3, 4, 5] : Array UInt8).extract 0 count
        | .error _ => false)

/-- A saved two-entry state reloads bit for bit. Cut three bytes short, its last read finds 13 of
the 16 payload bytes and the load names both counts. -/
def checkCheckpointTruncation (fixtureDirectory : System.FilePath) : IO Unit := do
  let path := fixtureDirectory / "nn_data_read_exact.state"
  let entries : Array Float := #[1.5, -0.0]
  let state : TensorPack Float [[2]] := .cons (Tensor.ofFn fun i : Fin 2 => entries[i]!) .nil
  Checkpoint.State.save state path
  match ← Checkpoint.State.load (α := Float) [[2]] path with
  | .cons tensor .nil =>
      expect "checkpoint reloads bit for bit"
        (tensor.bits == entries.map Float.toBits)
  let bytes ← IO.FS.readBinFile path
  IO.FS.writeBinFile path (bytes.extract 0 (bytes.size - 3))
  refuses "truncated checkpoint" "StateIO: truncated checkpoint (wanted 16 bytes, got 13)"
    (Checkpoint.State.load (α := Float) [[2]] path)

/-- Twenty-three rows whose input is the row index and whose target is twice it. -/
def rows : Data.SampleStream (Sample.Supervised Float [1] [1]) :=
  Data.SampleStream.mk 23 fun i =>
    { input := Tensor.ofFn fun _ : Fin 1 => i.val.toFloat
      target := Tensor.ofFn fun _ : Fin 1 => (2 * i.val).toFloat }

/-- The row indices a batch of `rows` holds, read from its inputs, and whether every target is twice
its input. -/
def batchRows {n : Nat} (batch : Sample.Batch Float n [1] [1]) : Array Nat × Bool :=
  (batch.input.toArray.map Float.toUInt64 |>.map UInt64.toNat,
    (batch.input.toArray.zip batch.target.toArray).all fun (x, y) => y == 2 * x)

/-- An epoch of five-row batches over `rows`: four batches of consecutive rows in order, of the
shuffled rows under a shuffle, the shuffle seed advanced by `Random.nextSeed`, `firstBatch` the
first batch, and the same rejection from both when no batch is full. -/
def checkEpochs : IO Unit := do
  let ordered : Data.Loader Float 5 [1] [1] := Data.Loader.fromStream rows 5 (seed := 7)
  let epoch ← IO.ofExcept (Data.Loader.nextEpoch "ordered" ordered)
  expect "ordered epoch" (epoch.batches.toArray.map batchRows ==
    (Array.range 4).map fun b => ((Array.range 5).map (5 * b + ·), true))
  expect "ordered epoch keeps its seed" (epoch.nextLoader.seed == 7)
  let shuffled : Data.Loader Float 5 [1] [1] := { ordered with shuffle := true }
  let epoch ← IO.ofExcept (Data.Loader.nextEpoch "shuffled" shuffled)
  let order := (Data.SampleStream.shuffled 7 rows).toArray.map fun row =>
    row.input.toArray[0]!.toUInt64.toNat
  expect "shuffle permutes the rows"
    (order.qsort (· < ·) == Array.range 23 && order != Array.range 23)
  expect "shuffled epoch" (epoch.batches.toArray.map batchRows ==
    (Array.range 4).map fun b => (order.extract (5 * b) (5 * b + 5), true))
  expect "shuffled epoch advances its seed" (epoch.nextLoader.seed == Random.nextSeed 7 0)
  let first ← IO.ofExcept (Data.Loader.firstBatch "shuffled" shuffled)
  expect "firstBatch is the first batch" (batchRows first == (order.extract 0 5, true))
  let short : Data.Loader Float 30 [1] [1] := Data.Loader.fromStream rows 30
  let message := "short: no full minibatch available (batch=30, rows=23)"
  expect "a short loader gives an empty epoch"
    (match Data.Loader.nextEpoch "short" short with | .ok e => e.batches.size == 0 | _ => false)
  expect "nextEpoch refuses a short loader"
    (match Data.Loader.nextEpoch "short" short (requireBatch := true) with
      | .error e => e == message | _ => false)
  expect "firstBatch refuses a short loader"
    (match Data.Loader.firstBatch "short" short with | .error e => e == message | _ => false)

/-- Run every check, with the fixture files under `.lake/build/tmp`. -/
def run : IO Unit := do
  let fixtureDirectory : System.FilePath := ".lake/build/tmp"
  IO.FS.createDirAll fixtureDirectory
  checkReadExact fixtureDirectory
  checkCheckpointTruncation fixtureDirectory
  checkEpochs
  IO.println "  exact reads and loader epochs: passed"

end TorchLeanTest.Data.Readers

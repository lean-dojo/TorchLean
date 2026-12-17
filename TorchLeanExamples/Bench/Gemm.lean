/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Kernels
public import TorchLean.CUDA.LibTorch.Controls

/-!
# Timing and bits of the reproducible matrix product

`bench_gemm` runs the reproducible product (`LibTorch.Buffer.bmm true`) on operands read from a
directory: `A_N.bin` (the logical `n × n` left operand stored row-major), `A_T.bin` (the same
matrix stored transposed), `B_N.bin` and `B_T.bin` (the right operand, row-major and transposed),
little-endian words of `--dtype` (`f32` or `f64`).

`--mode time` times every layout (`NN`, `TN`, `NT`, `TT`: whether the left and the right operand
are stored transposed) and kernel (`staged`, `tiled`, `scalar`, and `aten`, ATen's `bmm` of the
same LibTorch) with `LibTorch.Timing.mark` before and after each call: `--warmup` calls, then
`--reps` timed ones. One JSON line per layout and kernel; a `--kernels` filter (prefixes of the
kernel names) that selects nothing is an error.

`--mode bits` computes, per layout, the product with the kernel `Variant.choose` picks and compares
its words with the staged, tiled and scalar kernels' (forced), with `--repeats` more calls, and with
the same product computed in parts: in row blocks of each size of `--rows` (one product per block),
and as a batch of `b` products of `n / b` rows for each `b` of `--batches` (`bmmShared`, the right
operand shared). Writes the chosen kernel's output to `--out` as `C_<dtype>_<layout>.bin` and one
JSON line per comparison. Every `--rows` and `--batches` entry must divide `--n`, and a flag of the
other mode is an error.
-/

@[expose] public section

namespace TorchLeanExamples.Bench.Gemm
open TorchLean TorchLean.LibTorch

/-- Read a little-endian file into a device buffer. -/
def load (dir : System.FilePath) (name : String) (dtype : DType) : IO (ByteArray × Buffer) := do
  let bytes ← IO.FS.readBinFile (dir / name)
  return (bytes, ← Buffer.ofBytesIO bytes dtype)

/-- Rows `[s, s + r)` of the logical `m × k` left operand, stored like it: a byte range when it is
row-major, and `k` ranges when it is stored transposed. -/
def rowBlock (bytes : ByteArray) (width m k s r : Nat) (transposed : Bool) : ByteArray :=
  if transposed then
    (List.range k).foldl (fun acc t =>
      acc ++ bytes.extract ((t * m + s) * width) ((t * m + s + r) * width))
      (ByteArray.emptyWithCapacity (r * k * width))
  else bytes.extract (s * k * width) ((s + r) * k * width)

/-- The kernels of the product of one layout: the staged, the tiled with the tile that
`Variant.choose` would take for its operands, and one thread per entry. -/
def variants (n : Nat) (tA tB : Bool) : List (String × Kernel.Matmul.Variant) :=
  let s := Kernel.Matmul.Problem.batched 1 n n n tA tB
  let g : Kernel.Matmul.Tile :=
    if s.right.outer = 1 then if s.left.outer = 1 then ⟨4, 4⟩ else ⟨4, 2⟩ else ⟨8, 2⟩
  [("staged", .staged), (s!"tiled{g.rows}x{g.cols}", .tiled g), ("scalar", .scalar)]

/-- Make the caller wait for `c`'s handle before its next action. -/
@[noinline] def force (c : Buffer) (want : Nat) : IO Unit := do
  let size ← c.sizeIO
  unless size.toNat == want do
    throw <| IO.userError s!"bench_gemm: product of {size} entries, expected {want}"

/-- How many words of width `width` differ between two byte arrays (all of them when the sizes
differ). -/
def differing (width : Nat) (x y : ByteArray) : Nat := Id.run do
  if x.size != y.size then return x.size / width
  let mut d := 0
  for i in [0:x.size / width] do
    let mut same := true
    for j in [0:width] do
      if x.get! (i * width + j) != y.get! (i * width + j) then same := false
    if !same then d := d + 1
  return d

/-- The layouts: name and whether each operand is stored transposed. -/
def layouts : List (String × Bool × Bool) :=
  [("NN", false, false), ("TN", true, false), ("NT", false, true), ("TT", true, true)]

/-- Parse a natural number, or fail naming `key`. -/
def nat (key value : String) : Except String Nat :=
  match value.trimAscii.toString.toNat? with
  | some n => .ok n
  | none => .error s!"bench_gemm: {key} takes a natural number, got {value}"

/-- Parse a comma-separated list of naturals, or fail naming `key`. -/
def nats (key value : String) : Except String (List Nat) :=
  (value.splitOn ",").mapM (nat key)

/-- Flags. -/
structure Flags where
  dir : System.FilePath := "."
  out : System.FilePath := "."
  dtype : String := "f32"
  n : Nat := 2048
  mode : String := "time"
  warmup : Nat := 5
  reps : Nat := 30
  repeats : Nat := 20
  rows : List Nat := [1024, 512, 256, 128, 64, 16, 1]
  batches : List Nat := [2, 4, 8, 16, 64, 256, 2048]
  only : Option String := none
  kernels : Option (List String) := none
  /-- The flags given, to refuse those of the other mode. -/
  given : List String := []

/-- Parse `--key value` pairs. -/
def parseFlags : List String → Flags → Except String Flags
  | [], f => .ok f
  | key :: value :: rest, f => do
    let f ← match key with
      | "--dir" => pure { f with dir := value }
      | "--out" => pure { f with out := value }
      | "--dtype" => pure { f with dtype := value }
      | "--n" => pure { f with n := ← nat key value }
      | "--mode" => pure { f with mode := value }
      | "--warmup" => pure { f with warmup := ← nat key value }
      | "--reps" => pure { f with reps := ← nat key value }
      | "--repeats" => pure { f with repeats := ← nat key value }
      | "--rows" => pure { f with rows := ← nats key value }
      | "--batches" => pure { f with batches := ← nats key value }
      | "--layout" => pure { f with only := some value }
      | "--kernels" => pure { f with kernels := some (value.splitOn ",") }
      | other => throw s!"bench_gemm: unknown flag {other}"
    parseFlags rest { f with given := key :: f.given }
  | [x], _ => .error s!"bench_gemm: flag {x} has no value"

/-- Parse the flags and check them: a known mode and layout, a positive `--n`, `--reps` and
`--repeats`, in `bits` mode row blocks and batch counts that are positive and divide `--n`, and no
flag of the other mode (`--out`, `--repeats`, `--rows`, `--batches` are `bits`'s; `--warmup`,
`--reps`, `--kernels` are `time`'s). -/
def parse (args : List String) (base : Flags) : Except String Flags := do
  let f ← parseFlags args base
  let other : List String := match f.mode with
    | "time" => ["--out", "--repeats", "--rows", "--batches"]
    | "bits" => ["--warmup", "--reps", "--kernels"]
    | _ => []
  unless f.mode == "time" || f.mode == "bits" do
    throw s!"bench_gemm: --mode is time or bits, got {f.mode}"
  if let some flag := other.find? f.given.contains then
    throw s!"bench_gemm: {flag} is not a flag of --mode {f.mode}"
  if let some layout := f.only then
    unless (layouts.map (·.1)).contains layout do
      throw s!"bench_gemm: --layout is NN, TN, NT or TT, got {layout}"
  unless f.n > 0 && f.reps > 0 && f.repeats > 0 do
    throw "bench_gemm: --n, --reps and --repeats must be > 0"
  if f.mode == "bits" then
    if let some bad := (f.rows ++ f.batches).find? fun d => d == 0 || f.n % d != 0 then
      throw s!"bench_gemm: every --rows and --batches entry must divide --n {f.n}, got {bad}"
  pure f

/-- One product of the layout `(tA, tB)`: the reproducible product with kernel `v`, or the one
`Variant.choose` picks for `none`, or ATen's `bmm` when `aten`. -/
def product (a b : Buffer) (n : Nat) (tA tB : Bool) (v : Option Kernel.Matmul.Variant)
    (aten : Bool := false) : Buffer :=
  let bit (x : Bool) : UInt32 := if x then 1 else 0
  Buffer.bmm (!aten) a b 1 n.toUInt32 n.toUInt32 n.toUInt32 (bit tA) (bit tB) v

/-- Device times, in ms, of `reps` calls after `warmup`, each between two marks. -/
def time (a b : Buffer) (n : Nat) (tA tB : Bool) (v : Option Kernel.Matmul.Variant) (aten : Bool)
    (warmup reps : Nat) : IO (Array Float) := do
  for _ in [0:warmup] do
    force (product a b n tA tB v aten) (n * n)
  synchronize
  let mut out := #[]
  for _ in [0:reps] do
    let m0 ← Timing.mark
    force (product a b n tA tB v aten) (n * n)
    let m1 ← Timing.mark
    let r ← Timing.resolve #[m0, m1]
    match r.getD 0 default, r.getD 1 default with
    | some x, some y => out := out.push ((y.time - x.time).toFloat / 1.0e6)
    | _, _ => throw <| IO.userError "bench_gemm: a timing mark has no reading"
  return out

/-- `bench_gemm`. -/
def main (args : List String) : IO UInt32 := do
  let f ← IO.ofExcept (parse args {})
  let mut measured := 0
  let (dtype, width) ← match f.dtype with
    | "f32" => pure (DType.float32, 4)
    | "f64" => pure (DType.float64, 8)
    | other => throw <| IO.userError s!"bench_gemm: dtype {other}"
  let n := f.n
  let (aN, bufAN) ← load f.dir "A_N.bin" dtype
  let (aT, bufAT) ← load f.dir "A_T.bin" dtype
  let (_, bufBN) ← load f.dir "B_N.bin" dtype
  let (_, bufBT) ← load f.dir "B_T.bin" dtype
  let bit (x : Bool) : UInt32 := if x then 1 else 0
  let emit (s : String) : IO Unit := do
    IO.println s
    (← IO.getStdout).flush
  for (name, tA, tB) in layouts do
    if f.only.isSome && f.only != some name then continue
    let a := if tA then bufAT else bufAN
    let b := if tB then bufBT else bufBN
    let aBytes := if tA then aT else aN
    if f.mode == "time" then
      let ks := (variants n tA tB).map (fun (s, v) => (s, some v, false)) ++ [("aten", none, true)]
      for (kname, v, aten) in ks do
        if let some keep := f.kernels then
          unless keep.any (fun k => kname.startsWith k) do continue
        let ms ← time a b n tA tB v aten f.warmup f.reps
        measured := measured + 1
        emit s!"\{\"kind\":\"time\",\"dtype\":\"{f.dtype}\",\"layout\":\"{name}\",\
          \"kernel\":\"{kname}\",\"ms\":{ms.toList}}"
    else
      let base ← (product a b n tA tB none).toBytesIO
      IO.FS.createDirAll f.out
      IO.FS.writeBinFile (f.out / s!"C_{f.dtype}_{name}.bin") base
      let line (what : String) (d : Nat) : IO Unit :=
        emit s!"\{\"kind\":\"bits\",\"dtype\":\"{f.dtype}\",\"layout\":\"{name}\",\
          \"against\":\"{what}\",\"differing\":{d},\"words\":{n * n}}"
      for (kname, v) in variants n tA tB do
        let got ← (product a b n tA tB (some v)).toBytesIO
        line kname (differing width base got)
      let mut worst := 0
      for _ in [0:f.repeats] do
        let got ← (product a b n tA tB none).toBytesIO
        worst := max worst (differing width base got)
      line s!"repeats{f.repeats}" worst
      for r in f.rows do
        let mut acc := ByteArray.emptyWithCapacity base.size
        for blk in [0:n / r] do
          let pa ← Buffer.ofBytesIO (rowBlock aBytes width n n (blk * r) r tA) dtype
          let c := Buffer.bmm true pa b 1 r.toUInt32 n.toUInt32 n.toUInt32 (bit tA) (bit tB) none
          acc := acc ++ (← c.toBytesIO)
        line s!"rows{r}" (differing width base acc)
      for nb in f.batches do
        let r := n / nb
        let stacked := if tA then
            (List.range nb).foldl (fun acc i => acc ++ rowBlock aBytes width n n (i * r) r tA)
              ByteArray.empty
          else aBytes
        let pa ← Buffer.ofBytesIO stacked dtype
        let c := Buffer.bmmShared true pa b nb.toUInt32 r.toUInt32 n.toUInt32 n.toUInt32
          false true (bit tA) (bit tB)
        line s!"batch{nb}" (differing width base (← c.toBytesIO))
      measured := measured + 1
  if measured == 0 then
    throw <| IO.userError "bench_gemm: --layout and --kernels select nothing to measure"
  return 0

end TorchLeanExamples.Bench.Gemm

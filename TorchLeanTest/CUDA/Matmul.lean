/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLeanTest.CUDA.Steps
public import TorchLeanTest.Harness.Process

/-!
# The generated reproducible matrix product

The kernel of the reproducible product is generated from `TorchLean.Kernel.Matmul.entry`. Every case
here runs it on the GPU and compares each output word with
`FloatLib.Numerics.BlockedDot.kernelEntry` evaluated on the host with Lean's `Float32.fma` and
`Float.fma`, which round once. The cases cover binary32 and binary64, inner dimensions around
multiples of 32 and zero, empty and non-square outputs, batches, every transposition, sums where a
fused multiply-add differs from a product followed by a sum, signed zeros, subnormals and
infinities. The fused cases have exact expected words (`Case.exact`).

A NaN must be a NaN on both sides. IEEE 754 does not specify which of several input NaNs an
operation's result carries, so NaN entries whose payload differs from the host's are counted and
reported, not failed.

The tiled kernels (`TorchLean.Kernel.Matmul.Tiled`) run the same checks with tiles forced, on
shapes around their tile boundaries, and with the kernel that
`TorchLean.Kernel.Matmul.Variant.choose` selects for large products. So does the staged kernel
(`TorchLean.Kernel.Matmul.Staged`), on shapes around its `64 × 64` tiles and its rounds of 32
terms. The outputs of the tiled and staged kernels are also compared word for word with the scalar
kernel's on the same operands.

Training with the reproducible product must give the same bits twice, and on the platform that
recorded the pinned digests (`recordedDigestsOn`) those digests (`recordedDigests`). A product
recorded on the CUDA tape keeps the implementation that was selected when it was recorded: if it
is differentiated after ATen's product is selected, its pullback is still `kernelEntry`'s
(`checkRecordedChoice`). With the reproducible product selected, the tape rejects a product of
binary16, bfloat16 or encoded operands with an error and returns the tape it was given, in a matrix
product and in two-pass attention (`checkTapeRefusals`).
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Matmul
open TorchLean

open TorchLean.LibTorch

/-- A native scalar on both sides of the comparison. -/
class NativeScalar (α : Type) where
  dtype : DType
  bytes : ℕ
  ofBits : UInt64 → α
  toBits : α → UInt64
  fma : α → α → α → α
  add : α → α → α
  mul : α → α → α
  isNaN : α → Bool

instance : NativeScalar Float32 :=
  ⟨.float32, 4, fun w => Float32.ofBits w.toUInt32, fun x => x.toBits.toUInt64, Float32.fma,
    (· + ·), (· * ·), Float32.isNaN⟩

instance : NativeScalar Float :=
  ⟨.float64, 8, Float.ofBits, Float.toBits, Float.fma, (· + ·), (· * ·), Float.isNaN⟩

/-- A mixing hash, so that the operands are fixed but varied. -/
def mix (seed i : ℕ) : UInt64 :=
  let x := (seed * 1000003 + i * 7919 + 17).toUInt64 * 0x9E3779B97F4A7C15
  let x := (x ^^^ (x >>> 31)) * 0xBF58476D1CE4E5B9
  x ^^^ (x >>> 29)

/-- How the operand words are chosen. -/
inductive OperandKind where
  /-- Normal numbers of magnitudes 2^-7 to 2^7, so products round and sums cancel. -/
  | normal
  /-- Subnormal numbers and the smallest normals on the left, `±1`, `±1/2`, `±2` and `±3/4` on the
  right: products and sums in the subnormal range, some rounded. -/
  | subnormal
  /-- Signed zeros, ones and minus ones: zero results, whose signs follow the order of the sums. -/
  | zeros
  /-- Infinities, NaNs with and without payloads, the largest finite numbers and signed zeros
  among normal numbers. -/
  | special
  /-- Terms `-(1 + 2u) · 1` at even addresses and `(1 + u) · (1 + u)` at odd ones, with
  `u = 2^-12` in binary32 and `2^-27` in binary64: each odd term's fused multiply-add leaves `u²`,
  where a product followed by a sum leaves zero. The terms alternate with the inner coordinate when
  it moves the address by one, as in the cases that use them. -/
  | fused
  deriving Repr, DecidableEq

/-- Word `i` of the left operand, or of the right one when `right`, in binary32 (`bytes = 4`) or
binary64. -/
def word (bytes : ℕ) (values : OperandKind) (right : Bool) (seed i : ℕ) : UInt64 :=
  let h := mix seed i
  let wide := bytes == 8
  let fraction := if wide then 52 else 23
  let bias := if wide then 1023 else 127
  let sign := (h >>> 63) <<< (if wide then 63 else 31)
  let normal (e : UInt64) : UInt64 :=
    sign ||| ((bias.toUInt64 + e - 7) <<< fraction.toUInt64) |||
      (h &&& ((1 <<< fraction.toUInt64) - 1))
  match values with
  | .normal => normal (h >>> 40 % 15)
  | .subnormal =>
      if right then
        let scale : UInt64 := match h >>> 40 % 4 with
          | 0 => bias.toUInt64 <<< fraction.toUInt64
          | 1 => (bias.toUInt64 - 1) <<< fraction.toUInt64
          | 2 => (bias.toUInt64 + 1) <<< fraction.toUInt64
          | _ => ((bias.toUInt64 - 1) <<< fraction.toUInt64) ||| (1 <<< (fraction.toUInt64 - 1))
        sign ||| scale
      else if h >>> 40 % 4 == 0 then sign ||| (1 <<< fraction.toUInt64) ||| (h &&& 0xff)
      else sign ||| (h &&& ((1 <<< fraction.toUInt64) - 1))
  | .zeros =>
      let one := bias.toUInt64 <<< fraction.toUInt64
      match h >>> 40 % 4 with
      | 0 => sign
      | 1 => sign ||| one
      | _ => sign
  | .special =>
      let exponent := (if wide then 2047 else 255 : UInt64) <<< fraction.toUInt64
      match h >>> 40 % 16 with
      | 0 => sign ||| exponent
      | 1 => exponent ||| (1 <<< (fraction.toUInt64 - 1))
      | 2 => sign ||| (exponent - (1 <<< fraction.toUInt64)) ||| ((1 <<< fraction.toUInt64) - 1)
      | 3 => sign
      | 4 => sign ||| exponent ||| (h &&& 0xffff) ||| 1
      | _ => normal (h >>> 44 % 15)
  | .fused =>
      let u := if wide then 27 else 12
      let one := bias.toUInt64 <<< fraction.toUInt64
      if i % 2 == 1 then one ||| (1 <<< (fraction - u).toUInt64)
      else if right then one
      else ((1 : UInt64) <<< (if wide then 63 else 31)) ||| one |||
        ((1 : UInt64) <<< (fraction - u + 1).toUInt64)

/-- One reproducible batched product. -/
structure Case where
  batch : ℕ := 1
  m : ℕ
  k : ℕ
  p : ℕ
  transposeA : Bool := false
  transposeB : Bool := false
  /-- Every entry's binary32 and binary64 word, when they are known exactly. -/
  exact : Option (UInt64 × UInt64) := none
  /-- The kernel, when not the one `TorchLean.Kernel.Matmul.Variant.choose` picks. -/
  variant : Option TorchLean.Kernel.Matmul.Variant := none
  values : OperandKind := .normal
  seed : ℕ := 1
  deriving Repr

/-- Words of the stored left and right operands. -/
def Case.sizes (c : Case) : ℕ × ℕ := (c.batch * c.m * c.k, c.batch * c.k * c.p)

/-- Where entry `t` of row `i` of matrix `b` of the left operand is stored: `[batch, m, k]`, or
`[batch, k, m]` when transposed (`TorchLean.Kernel.Matmul.Operand.address_left`). -/
def Case.left (c : Case) (b i t : ℕ) : ℕ :=
  b * c.m * c.k + if c.transposeA then t * c.m + i else i * c.k + t

/-- Where entry `t` of column `j` of matrix `b` of the right operand is stored: `[batch, k, p]`, or
`[batch, p, k]` when transposed (`TorchLean.Kernel.Matmul.Operand.address_right`). -/
def Case.right (c : Case) (b j t : ℕ) : ℕ :=
  b * c.k * c.p + if c.transposeB then j * c.k + t else t * c.p + j

/-- `kernelEntry` of every output entry, computed on the host with `fma`. -/
def expected {α : Type} [NativeScalar α] [Inhabited α] (c : Case) (a b : Array α)
    (fma : α → α → α → α := NativeScalar.fma) : Array α :=
  (Array.range (c.batch * c.m * c.p)).map fun q =>
    let matrix := q / (c.m * c.p)
    let i := q / c.p % c.m
    let j := q % c.p
    FloatLib.Numerics.BlockedDot.kernelEntry fma NativeScalar.add (NativeScalar.ofBits 0)
      (fun t => a[c.left matrix i t]!) (fun t => b[c.right matrix j t]!) 32 c.k none

/-- How many expected entries are NaN, infinite, negative zero and subnormal. -/
structure Tally where
  cases : ℕ := 0
  entries : ℕ := 0
  nan : ℕ := 0
  infinite : ℕ := 0
  negativeZero : ℕ := 0
  subnormal : ℕ := 0
  /-- NaN entries whose GPU word differs from the host's: a NaN payload difference. -/
  nanPayload : ℕ := 0
  /-- Words of tiled and staged kernels compared with the scalar kernel's on the same operands;
  how many differ while not both NaN, and how many are NaN on both sides with different
  payloads. -/
  compared : ℕ := 0
  differing : ℕ := 0
  payloads : ℕ := 0

/-- Count one expected word. -/
def Tally.add (t : Tally) (width : ℕ) (w : UInt64) : Tally :=
  let fraction : UInt64 := if width == 8 then 52 else 23
  let top : UInt64 := if width == 8 then 2047 else 255
  let exponent := (w >>> fraction) &&& top
  let mantissa := w &&& ((1 <<< fraction) - 1)
  let sign := w >>> (if width == 8 then 63 else 31) == 1
  { t with entries := t.entries + 1
           nan := t.nan + if exponent == top && mantissa != 0 then 1 else 0
           infinite := t.infinite + if exponent == top && mantissa == 0 then 1 else 0
           negativeZero := t.negativeZero + if exponent == 0 && mantissa == 0 && sign then 1 else 0
           subnormal := t.subnormal + if exponent == 0 && mantissa != 0 then 1 else 0 }

/-- Run `c`. -/
def Case.run (c : Case) (a b : Buffer) : Buffer :=
  let bit (x : Bool) : UInt32 := if x then 1 else 0
  Buffer.bmm true a b c.batch.toUInt32 c.m.toUInt32
    c.k.toUInt32 c.p.toUInt32 (bit c.transposeA) (bit c.transposeB) c.variant

/-- Upload words, little-endian. -/
def upload (width : ℕ) (dtype : DType) (words : Array UInt64) : IO Buffer :=
  Buffer.ofBytesIO
    (words.foldl (fun out w => TorchLean.Bytes.pushWordLE out width w.toNat) ByteArray.empty) dtype

/-- Check one case in one precision against `kernelEntry` on the host, and against its exact
words when it has them. -/
def check {α : Type} [NativeScalar α] [Inhabited α] (c : Case)
    (tally : IO.Ref Tally) : IO Unit := do
  let width := NativeScalar.bytes α
  let (sizeA, sizeB) := c.sizes
  let wordsA := (Array.range sizeA).map (word width c.values false c.seed)
  let wordsB := (Array.range sizeB).map (word width c.values true (c.seed + 1))
  let a ← upload width (NativeScalar.dtype α) wordsA
  let b ← upload width (NativeScalar.dtype α) wordsB
  let wordsOf (bytes : ByteArray) : Array UInt64 :=
    (Array.range (bytes.size / width)).map fun i =>
      (TorchLean.Bytes.wordFromLE bytes (i * width) width).toUInt64
  let got := wordsOf (← (c.run a b).toBytesIO)
  if c.variant.isSome && c.variant != some .scalar then
    let scalar := wordsOf (← ({ c with variant := some .scalar }.run a b).toBytesIO)
    let nan (w : UInt64) : Bool := NativeScalar.isNaN (NativeScalar.ofBits w : α)
    let other := (List.range got.size).filter fun q => got[q]! != scalar[q]!
    let payloads := other.countP fun q => nan got[q]! && nan scalar[q]!
    let extra := if got.size == scalar.size then 0 else 1
    let different := other.length - payloads + extra
    tally.modify fun t =>
      { t with compared := t.compared + got.size, differing := t.differing + different,
               payloads := t.payloads + payloads }
  let want : Array α := expected c (wordsA.map NativeScalar.ofBits) (wordsB.map NativeScalar.ofBits)
  if c.values == .fused then
    -- The cases are ones where a product followed by a sum would give other bits.
    let unfused : Array α :=
        expected c (wordsA.map NativeScalar.ofBits) (wordsB.map NativeScalar.ofBits)
      fun x y z => NativeScalar.add (NativeScalar.mul x y) z
    unless (unfused.map NativeScalar.toBits) != want.map NativeScalar.toBits do
      throw <| IO.userError s!"rgemm {repr c}: the fused case does not tell FMA from a product \
        and a sum"
  tally.modify fun t => (want.foldl (fun t w => t.add width (NativeScalar.toBits w)) t)
  tally.modify fun t => { t with cases := t.cases + 1 }
  unless got.size == want.size do
    throw <| IO.userError s!"rgemm {repr c}: {got.size} entries, expected {want.size}"
  for h : q in [0:want.size] do
    let w := want[q]'h.upper
    let g := got[q]!
    if NativeScalar.isNaN w && g != NativeScalar.toBits w then
      tally.modify fun t => { t with nanPayload := t.nanPayload + 1 }
    unless g == NativeScalar.toBits w ||
        (NativeScalar.isNaN w && NativeScalar.isNaN (NativeScalar.ofBits g : α)) do
      throw <| IO.userError s!"rgemm {repr c}, {NativeScalar.bytes α * 8}-bit: entry {q} has bits \
        {g}, kernelEntry gives {NativeScalar.toBits w}"
  if let some (single, double) := c.exact then
    unless got.all (· == if width == 8 then double else single) do
      throw <| IO.userError s!"rgemm {repr c}, {NativeScalar.bytes α * 8}-bit: not the exact words"

/-- The words of the fused cases with two and three blocks. The inner coordinate moves both
addresses by one: `p = 1`, or a transposed `m = 1`. Each block's partial is `u²`, so an entry is
`2u²` with two blocks and `3u²` with three: `2^-23`, `2^-53` and `3 · 2^-24`, `3 · 2^-54`. A product
followed by a sum gives zero. -/
def twoBlockWords : Option (UInt64 × UInt64) := some (0x34000000, 0x3CA0000000000000)

@[inherit_doc twoBlockWords]
def thrice : Option (UInt64 × UInt64) := some (0x34400000, 0x3CA8000000000000)

/-- The tiled kernels with their tiles forced: shapes around the tile boundaries, with inner
dimensions around 0, 32 and 64. The four shapes with an empty extent run in every transposition;
each other shape runs in one transposition per tile, a different one in each of the four tiles.
Then a product `choose` stages and one it tiles, of about `2 ^ 18` entries each. -/
def tiled : List Case :=
  let transposes := [(false, false), (true, false), (false, true), (true, true)]
  let tiles : List (ℕ × ℕ) := [(4, 2), (8, 2), (4, 4), (3, 5)]
  let around := tiles.zipIdx.flatMap fun ((r, c), ti) =>
    let one (batch m k p : ℕ) (t : Bool × Bool) : Case :=
      { batch, m, k, p, transposeA := t.1, transposeB := t.2, variant := some (.tiled ⟨r, c⟩),
        seed := r * 7 + c }
    let empty : List (ℕ × ℕ × ℕ × ℕ) := [(0, r, 5, c), (1, 0, 5, c), (1, r, 5, 0), (1, r, 0, c)]
    let shapes : List (ℕ × ℕ × ℕ × ℕ) := [
      (1, 2 * r - 1, 17, 2 * c + 1), (1, 2 * r + 1, 17, 2 * c - 1), (1, 2 * r, 17, 2 * c),
      (1, r + 1, 1, c + 1),
      (2, r - 1, 31, 2 * c + 1), (1, 2 * r + 1, 32, c - 1), (3, r, 33, 3 * c),
      (1, 1, 63, 2 * c + 1),
      (1, 2 * r, 64, 1), (2, r + 1, 65, c + 1)]
    (empty.flatMap fun (batch, m, k, p) => transposes.map (one batch m k p)) ++
      shapes.zipIdx.map fun ((batch, m, k, p), si) => one batch m k p transposes[(si + ti) % 4]!
  let families := [OperandKind.subnormal, .zeros, .special].flatMap fun values =>
    [({ m := 6, k := 40, p := 5, values, variant := some (.tiled ⟨4, 2⟩) } : Case),
      { batch := 2, m := 3, k := 70, p := 4, values, transposeA := true, seed := 5,
        variant := some (.tiled ⟨3, 5⟩) },
      { m := 4, k := 33, p := 3, values, seed := 9, variant := some (.tiled ⟨8, 2⟩) },
      { m := 9, k := 65, p := 6, values, transposeB := true, seed := 7,
        variant := some (.tiled ⟨4, 4⟩) }]
  let fused : List Case := [
    { m := 3, k := 40, p := 1, values := .fused, exact := twoBlockWords,
      variant := some (.tiled ⟨4, 2⟩) },
    { batch := 2, m := 1, k := 70, p := 1, transposeA := true, values := .fused, exact := thrice,
      variant := some (.tiled ⟨8, 2⟩) },
    { m := 1, k := 64, p := 3, transposeA := true, transposeB := true, values := .fused,
      exact := twoBlockWords, variant := some (.tiled ⟨4, 4⟩) }]
  -- 255, 256 and 257 threads: a partial block, one full block, and one thread more.
  let threads : List Case := [510, 512, 514].map fun p =>
    { m := 4, k := 33, p, variant := some (.tiled ⟨4, 2⟩), seed := p }
  -- Tiles whose former cache codes were equal must not share a kernel.
  let distinct : List Case := [⟨4, 2⟩, ⟨3, 258⟩].map fun g =>
    { m := 4, k := 1, p := 258, variant := some (.tiled g), seed := g.rows }
  -- A product `choose` stages and one it tiles.
  let chosen : List Case :=
    [{ m := 512, k := 17, p := 513, seed := 13 }, { m := 8, k := 33, p := 32768, seed := 14 }]
  around ++ families ++ fused ++ threads ++ distinct ++ chosen

/-- The staged kernel: shapes around its `64 × 64` tiles, partial tiles down and across, with inner
dimensions around 0, 32 and 64 and every transposition; the value families; and fused cases over
two and three rounds. A product needs as many
entries as the kernel has threads, 256 per tile. -/
def stagedCases : List Case :=
  let transposes := [(false, false), (true, false), (false, true), (true, true)]
  let shapes : List (ℕ × ℕ × ℕ × ℕ) := [(1, 64, 0, 64), (1, 64, 1, 64), (1, 20, 40, 20),
    (1, 63, 31, 65), (2, 65, 32, 63), (1, 64, 33, 64), (1, 127, 63, 129), (1, 129, 64, 127),
    (3, 64, 65, 70), (1, 128, 96, 130)]
  let around := shapes.flatMap fun (batch, m, k, p) => transposes.map fun (tA, tB) =>
    ({ batch, m, k, p, transposeA := tA, transposeB := tB, variant := some .staged,
       seed := m + k + p } : Case)
  let families := [OperandKind.subnormal, .zeros, .special].flatMap fun values =>
    [({ m := 64, k := 40, p := 65, values, variant := some .staged } : Case),
      { batch := 2, m := 65, k := 70, p := 64, values, transposeA := true, seed := 5,
        variant := some .staged },
      { m := 66, k := 33, p := 64, values, seed := 9, variant := some .staged }]
  -- With the right operand transposed and `k` even, the inner coordinate moves both addresses by
  -- one, as the fused values need.
  let fused : List Case := [
    { m := 64, k := 40, p := 65, transposeB := true, values := .fused, exact := twoBlockWords,
      variant := some .staged },
    { m := 70, k := 64, p := 64, transposeB := true, values := .fused, exact := twoBlockWords,
      variant := some .staged },
    { batch := 2, m := 64, k := 70, p := 66, transposeB := true, values := .fused,
      exact := thrice, variant := some .staged }]
  around ++ families ++ fused

/-- The cases: the batched product with every transposition over a range of shapes, then the
value families, inner dimensions with short last blocks, and the fused cases. -/
def cases : List Case :=
  let shapes : List (ℕ × ℕ × ℕ × ℕ) := [(1, 5, 0, 7), (1, 3, 1, 2), (2, 7, 31, 5), (1, 9, 32, 4),
    (3, 4, 33, 6), (1, 17, 63, 3), (1, 6, 64, 11), (2, 5, 65, 9), (1, 33, 97, 2), (1, 0, 5, 3),
    (1, 4, 5, 0), (0, 3, 4, 5), (1, 70, 200, 66)]
  let transposes := [(false, false), (true, false), (false, true), (true, true)]
  let batched := shapes.flatMap fun (batch, m, k, p) => transposes.map fun (tA, tB) =>
    ({ batch, m, k, p, transposeA := tA, transposeB := tB } : Case)
  let families := [OperandKind.subnormal, .zeros, .special].flatMap fun values =>
    [({ m := 6, k := 40, p := 5, values } : Case), { m := 5, k := 3, p := 4, values, seed := 3 },
      { batch := 2, m := 3, k := 70, p := 4, values, transposeA := true, seed := 5 },
      { m := 4, k := 33, p := 3, values, seed := 9 },
      { m := 3, k := 0, p := 4, values, seed := 11 }]
  -- Short last blocks.
  let tails := transposes.flatMap fun (tA, tB) => [37, 5, 64].map fun k =>
    ({ m := 4, k, p := 5, transposeA := tA, transposeB := tB } : Case)
  let fused : List Case := [{ m := 3, k := 40, p := 1, values := .fused, exact := twoBlockWords },
    { batch := 2, m := 1, k := 70, p := 1, transposeA := true, values := .fused, exact := thrice },
    { m := 1, k := 64, p := 3, transposeA := true, transposeB := true, values := .fused
      exact := twoBlockWords }]
  batched ++ families ++ tails ++ fused ++ tiled ++ stagedCases

/-- A call the native code must reject, with the message it must give. Each runs in its own
process (`TORCHLEAN_RGEMM_PROBE`), because a rejected pure call ends the process. -/
def refusals : List (String × String) :=
  [("size", "buffer size does not match shape"),
   ("dtype", "batched product: dtype mismatch"),
   ("empty-dtype", "batched product: dtype mismatch"),
   ("empty-scaled-dtype", "batched product: dtype mismatch"),
   ("half", "binary16 and bfloat16 training must leave reproducibleMatmul off"),
   ("extent", "more than 2^32 - 1 entries"),
   ("tile", "no generated kernel for these operands"),
   ("staged", "no generated kernel for these operands"),
   ("overflow", "shape size overflow")]

/-- Make the rejected call `name`; it must not return. -/
def probe (name : String) : IO Unit := do
  let ones (n : ℕ) (dtype : DType := .float32) : IO Buffer :=
    let one := if dtype == .float64 then 0x3ff0000000000000 else 0x3f800000
    Buffer.ofBytesIO ((List.range n).foldl
      (fun out _ => TorchLean.Bytes.pushWordLE out dtype.bytes one) ByteArray.empty) dtype
  let a ← ones 12
  let b ← ones 12
  let result ← match name with
    | "size" => pure (Buffer.bmm true a b 1 3 5 3)
    | "dtype" => do
        let wide ← ones 12 .float64
        pure (Buffer.bmm true a wide 1 3 4 3)
    | "empty-dtype" => do
        -- An empty batch is checked as a nonempty one is, before its empty result.
        let wide ← ones 0 .float64
        pure (Buffer.bmm true (← ones 0) wide 0 1 1 1)
    | "empty-scaled-dtype" => do
        let wide ← ones 0 .float64
        pure (Buffer.scaledBmmGroups true (← ones 0) wide 0 1 1 1 0 0 0.5).1
    | "half" => do
        let half := Buffer.cast a .float16
        pure (Buffer.bmm true half half 1 3 4 3 0 0)
    | "extent" => do
        let empty ← ones 0
        pure (Buffer.bmm true empty empty 1 0xffffffff 0 2)
    | "tile" => do
        -- A tile with no rows, after a valid tile of the same shape has been cached.
        discard <| (Buffer.bmm true a b 1 3 4 3 0 0 (some (.tiled ⟨4, 2⟩))).toBytesIO
        pure (Buffer.bmm true a b 1 3 4 3 0 0 (some (.tiled ⟨0, 1026⟩)))
    | "staged" =>
        -- Nine entries, fewer than the staged kernel's 256 threads.
        pure (Buffer.bmm true a b 1 3 4 3 0 0 (some .staged))
    | "overflow" => do
        let empty ← ones 0
        pure (Buffer.bmm true empty empty 1 0xffffffff 0 0xffffffff)
    | other => throw <| IO.userError s!"unknown rgemm probe {other}"
  discard <| result.toBytesIO
  throw <| IO.userError s!"rgemm probe {name} returned"

/-- Two Adam steps of `Steps.mlp` with the reproducible product, in `precision`. -/
def train (precision : Precision) : IO (Array UInt64 × UInt64) := do
  let trainer := Trainer.create Steps.mlp
    { backend := .maintained .cuda, precision, reproducibleMatmul := true, seed := 3
      deterministic := true, optimizer := optim.adam { lr := 0.01 } }
  let session ← trainer.open
  let mut loss : Float := 0
  for b in [0, 1] do
    loss ← session.step (batch := true) (loss := true) (Steps.batch b)
  pure ((← session.state).bits, loss.toBits)

/-- A hash of parameter and loss bits. -/
def digest (bits : Array UInt64 × UInt64) : UInt64 :=
  (bits.1.push bits.2).foldl (fun h x => (h ^^^ x) * 0x100000001b3) 0xcbf29ce484222325

/-- The parameter and loss bits of `train` in binary32 and binary64, recorded on
`recordedDigestsOn`. They depend on LibTorch's other operations too, so another LibTorch version or
GPU may change them. -/
def recordedDigests : UInt64 × UInt64 := (13336188186190009997, 14074230697775683463)

/-- A product recorded on the CUDA tape with the reproducible product selected and differentiated
after ATen's is selected: the value, and the left pullback for the value's own cotangent, are
`kernelEntry`'s words on the host, and ATen's product of the same operands has different words. -/
def checkRecordedChoice {α : Type} [NativeScalar α] [Inhabited α] : IO Unit := do
  let width := NativeScalar.bytes α
  let dtype := NativeScalar.dtype α
  let c : Case := { m := 4, k := 3, p := 700 }
  let (sizeA, sizeB) := c.sizes
  let wordsA := (Array.range sizeA).map (word width c.values false c.seed)
  let wordsB := (Array.range sizeB).map (word width c.values true (c.seed + 1))
  let wordsOf (bytes : ByteArray) : Array UInt64 :=
    (Array.range (bytes.size / width)).map fun i =>
      (TorchLean.Bytes.wordFromLE bytes (i * width) width).toUInt64
  let ofBits (words : Array UInt64) : Array α := words.map NativeScalar.ofBits
  let op := Op.matmul (batchA := []) (batchB := []) (batch := []) (m := c.m) (n := c.k) (p := c.p)
    false false (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])
  let leaf := TorchLean.Tape.leaf (V := SomeBuffer)
  let b ← upload width dtype wordsB
  let (t, aId) := leaf .empty { shape := [c.m, c.k], buffer := ← upload width dtype wordsA }
  let (t, bId) := leaf t { shape := [c.k, c.p], buffer := b }
  let selected ← getReproducibleMatmul
  try
    setReproducibleMatmul true
    let (t, result) ← LibTorch.Tape.apply t "matmul" op (aId, bId, ()) (pure dtype)
    setReproducibleMatmul false
    let (y, ()) ← IO.ofExcept result
    let some value := t.getValue? y | throw <| IO.userError "rgemm tape: no product"
    let grads ← IO.ofExcept (TorchLean.Tape.backwardDenseAll t y value)
    let some gradient := grads[aId]? | throw <| IO.userError "rgemm tape: no left gradient"
    let values := wordsOf (← value.buffer.toBytesIO)
    unless values == (expected c (ofBits wordsA) (ofBits wordsB)).map NativeScalar.toBits do
      throw <| IO.userError s!"rgemm tape, {width * 8}-bit: the value is not kernelEntry's"
    -- The left pullback `value · bᵀ`, whose inner dimension is `c.p`.
    let back : Case := { m := c.m, k := c.p, p := c.k, transposeB := true }
    let want := (expected back (ofBits values) (ofBits wordsB)).map NativeScalar.toBits
    unless wordsOf (← gradient.buffer.toBytesIO) == want do
      throw <| IO.userError s!"rgemm tape, {width * 8}-bit: the left pullback is not \
        kernelEntry's, so it did not keep the product selected at the recording"
    let aten := Buffer.bmm false value.buffer b 1 c.m.toUInt32 c.p.toUInt32 c.k.toUInt32
      (transposeB := 1)
    if wordsOf (← aten.toBytesIO) == want then
      throw <| IO.userError s!"rgemm tape, {width * 8}-bit: ATen's product gives kernelEntry's \
        words too, so the check does not tell the products apart"
  finally
    setReproducibleMatmul selected

/-- With the reproducible product selected, `LibTorch.Tape.apply` rejects a product of binary16,
bfloat16 or encoded operands, returning an error and the tape it was given, at a point where the
product's native code would end the process. Two-pass attention of binary16 or bfloat16 leaves is
rejected the same way, since it multiplies the scaled scores with that product. -/
def checkTapeRefusals : IO Unit := do
  let op := Op.matmul (batchA := []) (batchB := []) (batch := []) (m := 3) (n := 4) (p := 3)
    false false (fun h => nomatch h) (fun h => nomatch h) (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])
  let ones ← upload 4 .float32 (Array.replicate 12 0x3f800000)
  let encoded ← Buffer.ofEncodedIO ((List.range 12).foldl
    (fun out _ => TorchLean.Bytes.pushWordLE out 2 0x3c00) ByteArray.empty) .binary16 2
  let operands := [("binary16", Buffer.cast ones .float16),
    ("bfloat16", Buffer.cast ones .bfloat16), ("encoded binary16", encoded)]
  let selected ← getReproducibleMatmul
  try
    setReproducibleMatmul true
    for (label, a) in operands do
      let leaf := TorchLean.Tape.leaf (V := SomeBuffer)
      let (t, aId) := leaf .empty { shape := [3, 4], buffer := a }
      let (t, bId) := leaf t { shape := [4, 3], buffer := a }
      let (recorded, result) ←
        LibTorch.Tape.apply t "matmul" op (aId, bId, ()) (pure (Buffer.dtype a))
      if result.isOk then
        throw <| IO.userError s!"rgemm tape: a reproducible product of {label} operands was \
          recorded"
      unless recorded.nodes.size == t.nodes.size do
        throw <| IO.userError s!"rgemm tape: the refused product of {label} operands changed \
          the tape"
    let attention := Op.scaledDotProductAttention (batch := []) (rows := 3) (keys := 3)
      (depth := 4) (width := 4) .unmasked .twoPass
    for (label, a) in operands.take 2 do
      let leaf := TorchLean.Tape.leaf (V := SomeBuffer)
      let (t, queryId) := leaf .empty { shape := [3, 4], buffer := a }
      let (t, keyId) := leaf t { shape := [3, 4], buffer := a }
      let (t, valueId) := leaf t { shape := [3, 4], buffer := a }
      let (recorded, result) ← LibTorch.Tape.apply t "scaled_dot_product_attention" attention
        (queryId, keyId, valueId, .data (Tensor.scalar 0.5), ()) (pure (Buffer.dtype a))
      if result.isOk then
        throw <| IO.userError s!"rgemm tape: two-pass attention of {label} leaves was recorded \
          with the reproducible product"
      unless recorded.nodes.size == t.nodes.size do
        throw <| IO.userError s!"rgemm tape: the refused two-pass attention of {label} leaves \
          changed the tape"
  finally
    setReproducibleMatmul selected

/-- The platform `recordedDigests` was recorded on, an A100: the LibTorch version that `version`
reports (the SDK's `TORCH_VERSION`) and the compute capability that `getDeviceCapability` reports
for the selected device. -/
def recordedDigestsOn : String × (UInt32 × UInt32) := ("2.13.0", (8, 0))

/-- In binary32 and in binary64, training twice with the reproducible product gives one digest. On
the platform `recordedDigestsOn` that digest must also be the pinned one (`recordedDigests`). On
any other platform the digests are printed with a note that they were not compared with the pin,
and only their agreement is checked. -/
def checkTraining : IO Unit := do
  let libtorch ← version
  let capability ← getDeviceCapability (← currentDevice)
  let recorded := libtorch == recordedDigestsOn.1 && capability == recordedDigestsOn.2
  let mut wrong := #[]
  let mut digests : Array UInt64 := #[]
  for (precision, pinned) in
      [(Precision.binary32, recordedDigests.1), (.binary64, recordedDigests.2)] do
    let one := digest (← train precision)
    digests := digests.push one
    let again := digest (← train precision)
    unless again == one do
      wrong := wrong.push s!"{repr precision}: {again} after {one}"
    if recorded && one != pinned then
      wrong := wrong.push s!"{repr precision}: {one}, pinned {pinned}"
  unless wrong.isEmpty do
    throw <| IO.userError s!"training bits: {wrong}"
  let runs := "training with the reproducible product, binary32 and binary64"
  if recorded then
    IO.println s!"  {runs}: the pinned bits"
  else
    IO.println s!"  {runs}: one digest each, {digests}; not compared with the pin, recorded on \
      LibTorch {recordedDigestsOn.1} with compute capability {recordedDigestsOn.2}, while this \
      is LibTorch {libtorch} with compute capability {capability}"

/-- `choose` stages products with at least 64 rows and columns that are large or whose right
operand is transposed, tiles other large products with the measured tile for each layout, and keeps
one thread per entry for small and matrix-vector products. -/
def checkChoice : IO Unit := do
  let cases : List (TorchLean.Kernel.Matmul.Problem × TorchLean.Kernel.Matmul.Variant) :=
    [(.batched 1 512 17 513 false false, .staged), (.batched 1 512 17 513 true false, .staged),
     (.batched 1 512 17 513 false true, .staged), (.batched 1 256 256 256 false false, .scalar),
     (.batched 1 256 256 256 false true, .staged), (.batched 1 64 4096 4096 false false, .staged),
     (.batched 1 63 64 8192 false false, .tiled ⟨4, 2⟩),
     (.batched 1 63 64 8192 true false, .tiled ⟨4, 4⟩),
     (.batched 1 8192 64 63 false true, .tiled ⟨8, 2⟩),
     (.batched 1 1 4096 4096 false false, .scalar), (.batched 1 32 128 128 false true, .scalar),
     (.batched 1 7 33 37449 false false, .scalar),
     (.batched 1 8 33 32768 false false, .tiled ⟨4, 2⟩),
     (.batched 1 2 33 262144 false false, .scalar),
     (.batched 1 (2 ^ 33) 1 (2 ^ 33) false false, .scalar),
     (.batched 1 256 33 1024 false false, .staged)]
  for (s, want) in cases do
    unless TorchLean.Kernel.Matmul.Variant.choose s == want do
      throw <| IO.userError
          s!"rgemm choose {repr s}: {repr (TorchLean.Kernel.Matmul.Variant.choose s)}, \
        expected {repr want}"
  -- Two tiles of one shape whose former cache codes were equal have distinct keys and kernels.
  let s : TorchLean.Kernel.Matmul.Problem := .batched 1 4 1 258 false false
  let variants : List TorchLean.Kernel.Matmul.Variant := [.tiled ⟨4, 2⟩, .tiled ⟨3, 258⟩]
  let launches ← variants.mapM fun v =>
    IO.ofExcept (TorchLean.Kernel.Matmul.launch .binary32 s false v)
  unless (variants.map (·.key)).eraseDups.length == 2 &&
      launches.map (·.threads) == [129, 2] do
    throw <| IO.userError "rgemm: two tiles of one shape share a key or a thread count"

/-- The generated kernels read directly: no per-read check, one guard before the body. Each launch
carries the product's output entries and its inputs' extents, which the native code checks before
it launches into an uninitialized output. -/
def checkSources : IO Unit := do
  let shapes := [TorchLean.Kernel.Matmul.Problem.batched 2 5 65 9 false true,
    .batched 1 4 37 5 true false]
  for s in shapes do
    for start in [false, true] do
      for format in [TorchLean.Kernel.CUDA.Format.binary32, .binary64] do
        for variant in [TorchLean.Kernel.Matmul.Variant.scalar, .tiled ⟨4, 2⟩] do
          match TorchLean.Kernel.Matmul.launch format s start variant with
          | .error message => throw <| IO.userError s!"rgemm source {repr s}: {message}"
          | .ok launch =>
              unless (launch.text.splitOn "atomicCAS").length == 1 &&
                  (launch.text.splitOn "if (count > ").length == 2 do
                throw <| IO.userError s!"rgemm source {repr s}: not a direct-read kernel"
              let workers := match variant with
                | .scalar => s.count
                | .tiled g => TorchLean.Kernel.Matmul.tiles s g
                | .staged => TorchLean.Kernel.Matmul.Staged.workers s
              unless launch.threads == workers.toUInt64 && launch.lanes == 256 do
                throw <| IO.userError
                  s!"rgemm source {repr s}: {launch.threads} threads in blocks of {launch.lanes}"
              unless launch.count == s.count.toUInt64 && launch.need == s.need start do
                throw <| IO.userError
                  s!"rgemm source {repr s}: {launch.count} output entries, extents {launch.need}"
  -- The staged kernel returns only in its two guards, the third and fourth lines, and its two
  -- barriers are statements of its loop over the rounds, the second one closing it.
  for s in [TorchLean.Kernel.Matmul.Problem.batched 2 65 33 70 false true,
      .batched 1 70 33 65 true false] do
    for start in [false, true] do
      for format in [TorchLean.Kernel.CUDA.Format.binary32, .binary64] do
        match TorchLean.Kernel.Matmul.launch format s start .staged with
        | .error message => throw <| IO.userError s!"rgemm staged source {repr s}: {message}"
        | .ok launch =>
            let lines := (launch.text.splitOn "\n").toArray
            let has (line pattern : String) : Bool := (line.splitOn pattern).length > 1
            let returns := (List.range lines.size).filter fun i => has lines[i]! "return;"
            let barriers := (List.range lines.size).filter fun i => lines[i]! == "__syncthreads();"
            let loop := (List.range lines.size).filter fun i =>
              lines[i]!.startsWith "for (unsigned long long "
            unless returns == [2, 3] && lines[2]! == "if (index >= count) return;" &&
                lines[3]!.startsWith "if (count != " &&
                launch.lanes == TorchLean.Kernel.Matmul.Staged.lanes.toUInt64 &&
                has lines[3]! s!"blockDim.x != {launch.lanes}ULL" &&
                (launch.text.splitOn "__syncthreads").length == 3 && barriers.length == 2 &&
                loop.length ≥ 1 && loop[0]! < barriers[0]! &&
                lines[barriers[1]! + 1]! == "}" &&
                (launch.text.splitOn "atomicCAS").length == 1 &&
                launch.threads == (TorchLean.Kernel.Matmul.Staged.workers s).toUInt64 &&
                launch.count == s.count.toUInt64 && launch.need == s.need start do
              throw <| IO.userError s!"rgemm staged source {repr s}: its returns are not its two \
                guards, its guard not its lanes', or its barriers not the two of its rounds' loop"

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA generated reproducible product ==="
  checkSources
  checkChoice
  let tally ← IO.mkRef ({} : Tally)
  for c in cases do
    check (α := Float32) c tally
    check (α := Float) c tally
  let t ← tally.get
  IO.println s!"  {t.cases} products, {t.entries} entries equal to kernelEntry on the host; \
    {t.nan} NaN, {t.infinite} infinite, {t.negativeZero} negative zero, {t.subnormal} subnormal; \
    {t.nanPayload} NaN with another payload than the host's"
  IO.println s!"  tiled and staged kernels against the scalar one on the same operands: \
    {t.compared} words, {t.differing} different, {t.payloads} NaN on both with different payloads"
  unless t.differing == 0 do
    throw <| IO.userError "rgemm: a tiled or staged kernel and the scalar one wrote different words"
  Harness.Process.checkRefusals "rgemm" "TORCHLEAN_RGEMM_PROBE" refusals
    (env := #[("TORCHLEAN_REQUIRE_CUDA", some "1")])
  IO.println s!"  {refusals.length} invalid calls refused"
  checkRecordedChoice (α := Float32)
  checkRecordedChoice (α := Float)
  IO.println "  a product on the tape keeps the product selected when it was recorded"
  checkTapeRefusals
  IO.println "  the tape refuses the reproducible product of binary16, bfloat16 or encoded \
    operands, in attention too"
  checkTraining

end TorchLeanTest.CUDA.Matmul

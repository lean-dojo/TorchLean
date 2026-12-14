/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.CUDA.LibTorch.Controls
public import TorchLean.Verify.LibTorch.TreeSum
public import TorchLean.Verify.Reveal.Run
public import TorchLeanTest.Harness.CUDA

/-!
# The deterministic CUDA sum against its tree specification

With deterministic algorithms enabled, the native flat sum `Buffer.reduceSum` returns the bits of
`LibTorch.reduceSumTree` on each fixture below: empty and one-element inputs, a cancellation the
left fold rounds away, lengths around one and two blocks, operand order across the halves of the
tree, signed zeros, overflow, opposite infinities, subnormals and NaN. These are regression checks
on fixtures, not a proof that the native sum agrees with `LibTorch.reduceSumTree` on every input.
A NaN result is compared as a NaN only.

The fixtures check values. `checkRevealedTree` checks the whole tree at a few counts: it reveals
the tree of the native sum from its outputs on probe inputs (`TorchLean.Reveal.Kernel.reveal`) and
compares it with the tree of `LibTorch.sumOrder`, which `TorchLeanExamples.Reveal.Sum` proves is
the revealed tree of `LibTorch.reduceSumTree`. Its records hold on the probe inputs only.

`checkLong` sums an input longer than the 65535 blocks of a pass, so that the lanes step through
it, against `scheduleSum32`, the schedule in the host's binary32 arithmetic, which every fixture
also checks against `reduceSumTree`. `checkPasses` checks that the sum launches one kernel a pass.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
namespace CUDA
namespace ReduceTree

open LibTorch

/-- The native binary32 sum of the entries of `a`, downloaded, with both buffers released. -/
def nativeSum (a : FloatArray) : IO FloatArray := do
  let input ← Buffer.ofFloatArrayIO a
  try
    let sum := Buffer.reduceSum input
    try Buffer.toFloatArrayIO sum
    finally discard <| Buffer.releaseIO sum
  finally discard <| Buffer.releaseIO input

/-- The blocks of one pass of the schedule over `m` values: `min ⌈m / 256⌉ 65535`. -/
def blocksOf (m : Nat) : Nat := min ((m + 255) / 256) 65535

/-- The schedule of `LibTorch.reduceSumTree` over the binary32 values `xs` (binary64 copies), in
the host's binary32 arithmetic: each pass adds into each of its `256 · blocksOf m` lanes, from
`+0`, the values at the lane's index plus each multiple of the lane count, in increasing order,
then halves every block's 256 lanes eight times, lane `i` plus lane `i + width`; passes repeat
while more than one value remains, and no values sum to `+0`. -/
def scheduleSum32 (xs : FloatArray) : Float32 := Id.run do
  let plus (a b : Float) : Float := (a.toFloat32 + b.toFloat32).toFloat
  let mut current := xs
  if current.size == 0 then return 0
  -- Each pass divides the count by at least 256, so 8 passes reach one value below 2^64.
  for _ in [0:8] do
    let blocks := blocksOf current.size
    let lanes := 256 * blocks
    let mut acc : FloatArray := ⟨Array.replicate lanes 0⟩
    for i in [0:current.size] do
      acc := acc.set! (i % lanes) (plus acc[i % lanes]! current[i]!)
    let mut out : FloatArray := ⟨Array.replicate blocks 0⟩
    for b in [0:blocks] do
      let mut width := 128
      while width ≠ 0 do
        for i in [0:width] do
          acc := acc.set! (256 * b + i) (plus acc[256 * b + i]! acc[256 * b + i + width]!)
        width := width / 2
      out := out.set! b acc[256 * b]!
    current := out
    if current.size ≤ 1 then break
  return current[0]!.toFloat32

/-- Checks that the native sum of `xs`, each entry rounded to binary32, has the bits of
`reduceSumTree` on the same entries, or that both sums are NaN, and that `scheduleSum32` agrees
with `reduceSumTree` there. -/
def checkFixture (label : String) (xs : Array Float) : IO Unit := do
  let inputBits := xs.map fun x => x.toFloat32.toBits
  let expected := FloatLib.Floats.ExecFloat.Binary.toBits32 <|
    LibTorch.reduceSumTree (inputBits.toList.map FloatLib.Floats.ExecFloat.Binary.ofBits32)
  let values := FloatArray.mk (inputBits.map fun b => (Float32.ofBits b).toFloat)
  let scheduled := scheduleSum32 values
  unless scheduled.toBits == expected || (scheduled.isNaN && (Float32.ofBits expected).isNaN) do
    throw <| IO.userError
      s!"{label}: the binary32 schedule's bits {scheduled.toBits} differ from reduceSumTree's \
        {expected}"
  let host ← nativeSum values
  unless host.size == 1 do
    throw <| IO.userError s!"{label}: native sum returned {host.size} values"
  let native := host[0]!.toFloat32
  let expectedValue := Float32.ofBits expected
  unless native.toBits == expected || (native.isNaN && expectedValue.isNaN) do
    throw <| IO.userError
      s!"{label}: native sum bits {native.toBits} differ from the tree specification {expected}"

/-- Checks that the tree the native binary32 sum reveals over each count is that of
`LibTorch.sumOrder`: inside one block, at a block and one entry past it, and over several blocks.
The sum is called once per probe (`Reveal.Kernel.ofCalls` at batch 1). -/
def checkRevealedTree : IO Unit := do
  let kernel := Reveal.Kernel.ofCalls
    { implementation := "sum", library := "libtorch", version := "-", device := "cuda"
      dtype := "binary32" }
    (Reveal.float .binary32) 1
    (fun n xs => FloatArray.mk (Array.ofFn (n := n) (xs.headD fun _ => 0))) nativeSum
    fun host => [host[0]!]
  for n in [1, 2, 3, 31, 32, 33, 255, 256, 257, 513] do
    kernel.expect [n] (sumOrder n)

/-- The native sum of `65535 · 256 + 4097` binary32 values, so that every lane of the first pass
adds more than one value, has the bits of `scheduleSum32`, which differ from the left fold's. -/
def checkLong : IO Unit := do
  let n := 65535 * 256 + 4097
  -- Multiples of 2^-12 below 2^9 in magnitude, with a 2^20 at every 4099th entry and its negation
  -- at every 4111th: the left fold and the schedule round them differently.
  let value (i : Nat) : Float :=
    if i % 4099 == 0 then 1048576.0 else if i % 4111 == 0 then -1048576.0
    else (Float.ofNat ((i * 7919) % 4000001) - 2000000.0) / 4096.0
  let xs : FloatArray := Id.run do
    let mut xs := FloatArray.emptyWithCapacity n
    for i in [0:n] do
      xs := xs.push (value i).toFloat32.toFloat
    return xs
  let expected := scheduleSum32 xs
  let fold := xs.foldl (fun acc x => acc + x.toFloat32) (0 : Float32)
  unless fold.toBits != expected.toBits do
    throw <| IO.userError "reduce tree: the long input's left fold has the schedule's bits"
  let host ← nativeSum xs
  unless host.size == 1 && host[0]!.toFloat32.toBits == expected.toBits do
    throw <| IO.userError
      s!"reduce tree: the native sum of {n} values {host.toList} is not the schedule's {expected}"

/-- The native sum launches one kernel for each pass of the schedule over `n` values. -/
def checkPasses : IO Unit := do
  for (n, passes) in [(1, 1), (256, 1), (257, 2), (65536, 2), (1048576, 3)] do
    let input ← Buffer.ofFloatArrayIO ⟨Array.replicate n 1.0⟩
    -- The first call compiles the kernel, the second is counted.
    discard <| Buffer.toFloatArrayIO (Buffer.reduceSum input)
    let (host, launched, _) ← Harness.CUDA.countOf fun _ =>
      Buffer.toFloatArrayIO (Buffer.reduceSum input)
    discard <| Buffer.releaseIO input
    unless launched == passes && host.data == #[Float.ofNat n] do
      throw <| IO.userError
        s!"reduce tree: the sum of {n} ones launched {launched} kernels, not {passes}, or is \
          {host.toList}"

/-- The fixtures, run with deterministic algorithms enabled and the previous setting restored. -/
def run : IO Unit := do
  let previous ← getDeterministic
  setDeterministic true
  unless ← getDeterministic do
    throw <| IO.userError "reduce tree: deterministic algorithms could not be enabled"
  try
    let big : Float := 67108864.0
    checkFixture "empty" #[]
    checkFixture "negative zero alone" #[-0.0]
    checkFixture "cancellation the left fold loses" #[big, 1.0, -big]
    let ramp (n : Nat) : Array Float :=
      (Array.range n).map fun i => (Float.ofNat (i % 7) - 3.0) * 0.1 + Float.ofNat i * 1e-3
    for n in [255, 256, 257, 513] do
      checkFixture s!"ramp of {n}" (ramp n)
    -- Lane 0 holds `2^24` and lane 128 holds `-2^24`, among copies of `1/3`, and the first
    -- halving of the 256-lane tree adds these two, one from each half.
    let order := (Array.replicate 256 (1.0 / 3.0)).set! 0 16777216.0 |>.set! 128 (-16777216.0)
    checkFixture "operand order across the halves" order
    checkFixture "all negative zeros" (Array.replicate 300 (-0.0))
    checkFixture "overflow to infinity" #[3.0e38, 3.0e38, 1.0]
    checkFixture "subnormals" (Array.replicate 513 1.0e-45)
    checkFixture "opposite infinities" #[1.0 / 0.0, 1.0, -1.0 / 0.0]
    checkFixture "NaN input" #[1.0, 0.0 / 0.0, 2.0]
    checkRevealedTree
    checkLong
    checkPasses
    IO.println "  reduce tree: deterministic native sums match LibTorch.reduceSumTree, and their \
      revealed trees that of LibTorch.sumOrder; a long sum matches the schedule, one launch a pass"
  finally
    setDeterministic previous

end ReduceTree
end CUDA
end TorchLeanTest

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

/-- Checks that the native sum of `xs`, each entry rounded to binary32, has the bits of
`reduceSumTree` on the same entries, or that both sums are NaN. -/
def checkFixture (label : String) (xs : Array Float) : IO Unit := do
  let inputBits := xs.map fun x => x.toFloat32.toBits
  let expected := FloatLib.Floats.ExecFloat.Binary.toBits32 <|
    LibTorch.reduceSumTree (inputBits.toList.map FloatLib.Floats.ExecFloat.Binary.ofBits32)
  let host ← nativeSum <| FloatArray.mk (inputBits.map fun b => (Float32.ofBits b).toFloat)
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
    IO.println "  reduce tree: deterministic native sums match LibTorch.reduceSumTree, and their \
      revealed trees that of LibTorch.sumOrder"
  finally
    setDeterministic previous

end ReduceTree
end CUDA
end TorchLeanTest

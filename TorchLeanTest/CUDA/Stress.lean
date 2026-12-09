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
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness.CUDA
public import TorchLean.NN.Module
public import TorchLean.NN.Builder
public import TorchLean.Tensor.Tactic.Init

/-!
# CUDA runtime checks

The CUDA runtime against the host semantics, and fixed bugs of the CUDA tape:

- `randUniform` and `bernoulliMask` against the reference draws, and the masks at the keep
  probabilities `0` and `1`,
- the initial parameters of a seeded module on CUDA, word for word those of the CPU,
- the result of `Buffer.releaseIO` and the empty wrapper it leaves,
- the rejection of malformed native lengths before a kernel launches,
- the tape: a parent read twice by an add node, a disconnected reciprocal at zero, masked scaling
  with a constant and with a trainable probability, and storage that stays live across repeated
  sparse backward passes,
- pointwise kernels and reductions on buffers of 200003 entries against the host, and the binary32
  edge cases of the empty mean, `divCount`, `mse` and `mseSlope`,
- ATen's matrix product in binary32 and binary64 against `Tensor.matmul` on rectangular inputs.

Only the LibTorch CUDA build runs these checks.
-/

@[expose] public section

namespace TorchLeanTest
open TorchLean
open Harness.Gradient (assertTensorApprox)
namespace CUDA
namespace Stress

open LibTorch Buffer

-- Buffer comparisons come from `Test.Harness`. The RNG prefix checks are exact, and only the
-- pointwise-pipeline check passes a tolerance to `assertFloatArrayApprox`.
open Harness (assertFloatArrayEq assertFloatArrayApprox)
open TorchLean.Tensor

/-- The array `f 0, ..., f (n - 1)`. -/
def buildFloatArray (n : Nat) (f : Nat → Float) : FloatArray :=
  Id.run do
    let mut out : Array Float := Array.mkEmpty n
    for i in [0:n] do
      out := out.push (f i)
    return FloatArray.mk out

/-- The reference uniform draw at index `i` of `key`: the low 32 bits of `splitmix64 (key + i)`
divided by `2^32`. -/
def expectedUniformValue (key : UInt64) (i : Nat) : Float :=
  let z := Random.splitmix64 (key + UInt64.ofNat i)
  -- The cross-backend contract: the LibTorch backend and pure Lean both use
  -- `splitmix64(key + i) mod 2^32`, the low 32 bits.
  let u : Nat := z.toUInt32.toNat
  (u : Float) / (((2 : Nat) ^ 32 : Nat) : Float)

/-- The first `n` reference uniform draws of `key`, rounded to binary32 as a float32 buffer
stores them. -/
def expectedUniformArray (n : Nat) (key : UInt64) : FloatArray :=
  buildFloatArray n (fun i => (expectedUniformValue key i).toFloat32.toFloat)

/-- The first `n` entries of the reference keep mask of `key` with keep probability `keepProb`,
from `Random.keepBit` in binary32. -/
def expectedBernoulliArray (n : Nat) (keepProb : Float) (key : UInt64) : FloatArray :=
  buildFloatArray n (fun i =>
    let denom := (2 : Nat) ^ 32
    let draw := Random.sampleNat key i denom
    (Random.keepBit (α := Float32) keepProb.toFloat32 draw denom).toFloat)

/-- The masks at the probability endpoints `0` and `1` are exact at a key whose first draw is the
largest 32-bit value, `2^32 - 1`, which rounds to binary32 `1` as a fraction of `2^32`. -/
def runBernoulliEndpointRegression : IO Unit := do
  let key : UInt64 := 0x25114ed53327345a
  unless Random.sampleNat key 0 == 4294967295 do
    throw <| IO.userError "bernoulliMask regression key no longer reaches the largest 32-bit draw"

  -- Literal masks check the endpoint contract independently of the Spec implementation.
  -- The interior case contains both kept and dropped entries at the same key.
  let cases : List (Float × Array Float) :=
    [ (0.0, #[0, 0, 0, 0, 0, 0, 0, 0])
    , (1.0, #[1, 1, 1, 1, 1, 1, 1, 1])
    , (0.5, #[0, 0, 1, 0, 0, 1, 1, 1])
    ]
  for (keepProb, expected) in cases do
    let mask ← Buffer.bernoulliIO 8 keepProb key
    let actual ← Buffer.toFloatArrayIO mask
    assertFloatArrayEq s!"bernoulliMask endpoint fixture p={keepProb}"
      actual (FloatArray.mk expected)
    assertFloatArrayEq s!"bernoulliMask Float32 Spec parity p={keepProb}"
      actual (expectedBernoulliArray 8 keepProb key)

/--
Three seeded affine layers whose weights use the Xavier-uniform, normal and uniform
initializers, the last over bounds whose width overflows binary64. The biases use the uniform,
Kaiming-uniform and zeros initializers.
-/
def initializerModel : nn.Sequential [3] [4] :=
  nn.build 17 do
    let first ← nn.linear 3 16 (config := { biasInit := .uniform (-0.25) 0.75 })
    let second ← nn.linear 16 8 (config :=
      { weightInit? := some (.normal (-0.25) 0.75)
        biasInit := .kaimingUniform 16 })
    let third ← nn.linear 8 4 (config :=
      { weightInit? :=
          some (.uniform (-1.7976931348623157e308) 1.7976931348623157e308) })
    pure (nn.compose (nn.compose first second) third)

/-- Append the words `bits x` of every tensor in `pack`, each in row-major order, to `words`. -/
def packWords {α : Type} [Storage α] (bits : α → UInt64) :
    {shapes : List Shape} → TensorPack α shapes → Array UInt64 → Array UInt64
  | [], .nil, words => words
  | _ :: _, .cons tensor rest, words =>
      packWords bits rest (Tensor.foldl (fun acc x => acc.push (bits x)) words tensor)

/-- Check that `initializerModel` instantiated on CUDA with element type `α` has, word for
word, the initial parameters of its CPU instantiation. -/
def checkModuleInitializerParity (name : String) (α : Type) [Storage α] [Context α]
    [FromFloat α] [TensorTransfer α] (bits : α → UInt64) :
    IO Unit := do
  let words (runtime : Session.Config) : IO (Array UInt64) := do
    let module ← nn.Module.instantiate initializerModel runtime α
    pure (packWords bits (← module.state) #[])
  let expected ← words {}
  let actual ← words { backend := .maintained .cuda }
  unless actual.size == expected.size do
    throw <| IO.userError
      s!"CUDA module initialization ({name}): {actual.size} words, expected {expected.size}"
  for i in [:expected.size] do
    unless actual[i]! == expected[i]! do
      throw <| IO.userError s!"CUDA module initialization ({name})[{i}]: got \
        0x{actual[i]!.toBitVec.toHex}, expected 0x{expected[i]!.toBitVec.toHex}"

/-- Compare the initial parameter words of `initializerModel` on CUDA and on the CPU, for
`Float32` and `Float` parameters. -/
def runInitializerParity : IO Unit := do
  IO.println "== CUDA module initialization parity =="
  checkModuleInitializerParity "Float32" Float32 fun x => x.toBits.toUInt64
  checkModuleInitializerParity "Float" Float Float.toBits

/-- The Bernoulli endpoint regression, then `randUniform` and `bernoulliMask` buffers of 64 entries
against the reference draws and buffers of 4096 entries against a second draw of the same key. -/
def runRNG : IO Unit := do
  IO.println "== low-level RNG stress =="
  runBernoulliEndpointRegression

  let key : UInt64 := 0x123456789abcdef
  let nSmall : Nat := 64
  let nLarge : Nat := 4096

  -- Prefix comparisons are exact, since each draw `u / 2^32` rounds once to binary32. They catch
  -- low-bits versus high-bits SplitMix64 mismatches between the Lean reference and CUDA seeded
  -- buffers.
  let uSmall := Buffer.toFloatArray (← Buffer.randIO (UInt32.ofNat nSmall) key)
  let uExpected := expectedUniformArray nSmall key
  assertFloatArrayEq "randUniform exact prefix" uSmall uExpected

  -- Repeated larger buffers are a cheap stress path for launch coverage and deterministic replay.
  let uLarge1 := Buffer.toFloatArray (← Buffer.randIO (UInt32.ofNat nLarge) key)
  let uLarge2 := Buffer.toFloatArray (← Buffer.randIO (UInt32.ofNat nLarge) key)
  assertFloatArrayEq "randUniform deterministic repeat" uLarge1 uLarge2

  let keepProb : Float := 0.35
  let mSmall := Buffer.toFloatArray (← Buffer.bernoulliIO (UInt32.ofNat nSmall) keepProb key)
  let mExpected := expectedBernoulliArray nSmall keepProb key
  assertFloatArrayEq "bernoulliMask exact prefix" mSmall mExpected

  let mLarge1 := Buffer.toFloatArray (← Buffer.bernoulliIO (UInt32.ofNat nLarge) keepProb key)
  let mLarge2 := Buffer.toFloatArray (← Buffer.bernoulliIO (UInt32.ofNat nLarge) keepProb key)
  assertFloatArrayEq "bernoulliMask deterministic repeat" mLarge1 mLarge2

/-- A first `Buffer.releaseIO` of a live buffer returns `1` and leaves an empty wrapper. -/
def runRelease : IO Unit := do
  IO.println "== explicit release semantics =="

  let b ← Buffer.fullIO 8 3.25
  -- `releaseIO` is a lifetime hint for long eager loops. The result `1` means it freed the
  -- allocation and turned the wrapper into an empty buffer, so a later finalizer is safe.
  let r1 ← Buffer.releaseIO b
  if r1 != 1 then
    throw <| IO.userError s!"release first call: expected 1, got {r1}"
  if Buffer.size b != 0 then
    throw <| IO.userError s!"release size reset: expected 0, got {Buffer.size b}"

/-- On the CUDA tape the gradient of `x` through `sum (x + x)` is `2` in every entry, so the two
contributions of the add node do not alias. -/
def runGradientAliasing : IO Unit := do
  IO.println "== CUDA tape gradient aliasing regression =="

  let s : Shape := [4]
  let x : Tensor Float s := (Tensor.from #[0.25, -0.50, 0.75, -1.00]).reshape [4] (by dsimp; decide)

  let t0 : Tape LibTorch.SomeBuffer := Tape.empty
  let (t1, xId) := Tape.leaf (t := t0) (Harness.CUDA.tensorToSomeBuffer x) (name := some "x")
  -- `x + x` sends the same upstream gradient to both parents of an add node. The gradient of `x`
  -- must accumulate to `2` in every entry, which catches aliasing between the two contributions.
  let (t2, yId) ← Harness.CUDA.record t1 "add" (.add (s := s)) (xId, xId, ())
  let (t3, outId) ← Harness.CUDA.record t2 "sum" (Harness.CUDA.sumAll s) (yId, ())
  let seed : LibTorch.SomeBuffer := { shape := Shape.scalar, buffer := ← Buffer.fullIO 1 1.0 }
  let grads ← IO.ofExcept (Tape.backwardDenseAll (t := t3) outId seed)
  let dx ← Harness.CUDA.cudaGrad (s := s) grads xId
  let expected : Tensor Float s :=
    (Tensor.from #[2.0, 2.0, 2.0, 2.0]).reshape [4] (by dsimp; decide)
  assertTensorApprox (s := s) "add backward duplicate-parent gradient" dx expected

/-- Shape-erased CUDA entry points must reject malformed native lengths before launching kernels.
`LibTorch.SomeBuffer.validate` accepts the empty shape `[0]` and rejects a buffer shorter than its
shape, an element count beyond `UInt32`, and an axis beyond `UInt32` that an axis of extent zero
hides from the count. On the tape a sum over the short buffer as a leaf fails, as do dense and
sparse backward passes from seeds of the wrong length and a dense pass from a short initial
gradient. -/
def runMalformedBuffers : IO Unit := do
  IO.println "== malformed CUDA buffer validation =="

  let vectorShape : Shape := [4]
  let shortBuffer ← Buffer.fullIO 3 1.0
  let malformed : LibTorch.SomeBuffer := { shape := vectorShape, buffer := shortBuffer }
  match LibTorch.SomeBuffer.validate malformed with
  | .ok _ =>
      throw <| IO.userError "SomeBuffer.validate accepted a native buffer shorter than its shape"
  | .error _ => pure ()

  let (malformedTape, malformedId)
      := Tape.leaf Tape.empty malformed
  match (← LibTorch.Tape.apply malformedTape "sum"
      (Harness.CUDA.sumAll vectorShape) (malformedId, ())
      (pure .float32)).2
  with
  | .ok _ =>
      throw <| IO.userError "CUDA tape accepted a malformed leaf buffer"
  | .error _ => pure ()
  discard <| Buffer.releaseIO shortBuffer

  let scalarBuffer ← Buffer.fullIO 1 2.0
  let singleElementValue : LibTorch.SomeBuffer := { shape := Shape.scalar, buffer := scalarBuffer }
  let (scalarTape, scalarId)
      := Tape.leaf Tape.empty singleElementValue
  let badSeedBuffer ← Buffer.fullIO 2 1.0
  let badSeed : LibTorch.SomeBuffer := { shape := Shape.scalar, buffer := badSeedBuffer }
  match Tape.backwardDenseAll scalarTape scalarId badSeed with
  | .ok _ =>
      throw <| IO.userError "dense CUDA backward accepted a wrong-length output seed"
  | .error _ => pure ()
  discard <| Buffer.releaseIO badSeedBuffer

  let sparseSeedBuffer ← Buffer.fullIO 2 1.0
  let sparseSeed : LibTorch.SomeBuffer := { shape := Shape.scalar, buffer := sparseSeedBuffer }
  let sparseRejected ←
    try
      discard <| LibTorch.Tape.backwardSparse scalarTape scalarId sparseSeed (fun _ => true)
      pure false
    catch _ => pure true
  unless sparseRejected do
    throw <| IO.userError "sparse CUDA backward accepted a wrong-length output seed"
  discard <| Buffer.releaseIO scalarBuffer

  let vectorBuffer ← Buffer.fullIO 4 2.0
  let vectorValue : LibTorch.SomeBuffer := { shape := vectorShape, buffer := vectorBuffer }
  let (vectorTape, _vectorId)
      := Tape.leaf Tape.empty vectorValue
  let shortGradBuffer ← Buffer.fullIO 3 0.0
  let shortGrad : LibTorch.SomeBuffer := { shape := vectorShape, buffer := shortGradBuffer }
  match Tape.backwardDenseFrom vectorTape #[shortGrad] with
  | .ok _ =>
      throw <| IO.userError "dense CUDA backward accepted a malformed initial gradient"
  | .error _ => pure ()
  discard <| Buffer.releaseIO shortGradBuffer
  discard <| Buffer.releaseIO vectorBuffer

  let empty : LibTorch.SomeBuffer := { shape := [0], buffer := ← Buffer.zerosIO 0 }
  discard <| IO.ofExcept (LibTorch.SomeBuffer.validate empty)

  let oversized : LibTorch.SomeBuffer :=
    { shape := [UInt32.size], buffer := ← Buffer.zerosIO 0 }
  match LibTorch.SomeBuffer.validate oversized with
  | .ok _ =>
      throw <| IO.userError "SomeBuffer.validate accepted a shape whose numel exceeds UInt32"
  | .error _ => pure ()

  let hiddenOversizedAxis : LibTorch.SomeBuffer :=
    { shape := [0, UInt32.size], buffer := ← Buffer.zerosIO 0 }
  match LibTorch.SomeBuffer.validate hiddenOversizedAxis with
  | .ok _ =>
      throw <| IO.userError
        "SomeBuffer.validate accepted an oversized axis hidden by a zero-sized axis"
  | .error _ => pure ()

/-- A reciprocal at zero that the output does not read, and its input, must get dense CUDA
gradients that are finite zeros. -/
def runDisconnectedDenseGradient : IO Unit := do
  IO.println "== disconnected CUDA dense gradient =="

  let scalarShape : Shape := Shape.scalar
  let zero : Tensor Float scalarShape := Tensor.scalar 0.0
  let output : Tensor Float scalarShape := Tensor.scalar 3.0
  let t0 : Tape LibTorch.SomeBuffer := Tape.empty
  let (t1, xId) := Tape.leaf (t := t0) (Harness.CUDA.tensorToSomeBuffer zero) (name := some "x")
  let (t2, outId) :=
    Tape.leaf (t := t1) (Harness.CUDA.tensorToSomeBuffer output) (name := some "output")
  let (t3, invId) ← Harness.CUDA.record t2 "inv" (.reciprocal (s := scalarShape)) (xId, ())
  let seed : LibTorch.SomeBuffer := { shape := scalarShape, buffer := ← Buffer.fullIO 1 1.0 }
  let grads ← IO.ofExcept <| Tape.backwardDenseAll (t := t3) outId seed
  unless grads.size = t3.nodes.size do
    throw <| IO.userError "disconnected CUDA dense gradient: result length mismatch"
  let xGrad := Tensor.item (← Harness.CUDA.cudaGrad (s := scalarShape) grads xId)
  let invGrad := Tensor.item (← Harness.CUDA.cudaGrad (s := scalarShape) grads invId)
  unless xGrad.isFinite && xGrad == 0.0 do
    throw <| IO.userError s!"disconnected CUDA reciprocal input: expected finite zero, got {xGrad}"
  unless invGrad.isFinite && invGrad == 0.0 do
    throw <| IO.userError
      s!"disconnected CUDA reciprocal output: expected finite zero, got {invGrad}"

/--
The masked scaling `x * mask / (1 - p * mask)` built from tape records: a constant probability must
not trigger scalar broadcast reductions in backward, and a trainable one keeps its local derivative
with the sampled mask held fixed.
-/
def runConstantBranchGradient : IO Unit := do
  IO.println "== constant branches and trainable dropout probability =="
  let vector : Shape := [4]
  let scalar : Shape := .scalar
  let key : UInt64 := 0x25114ed53327345a
  for probability in #[0.0, 0.5, 1.0] do
    for trainable in #[false, true] do
      let x ← Buffer.ofFloatArrayIO (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
      let p ← Buffer.fullIO 1 probability
      let mask ← Buffer.bernoulliIO 4 (1.0 - probability) key
      let ones ← Buffer.fullIO 4 1.0
      let (t1, xId) :=
        Tape.leaf Tape.empty { shape := vector, buffer := x : SomeBuffer }
      let (t2, pId) := Tape.leaf t1 { shape := scalar, buffer := p } (requiresGrad := trainable)
      let (t3, maskId) := Tape.leaf t2 { shape := vector, buffer := mask } (requiresGrad := false)
      let (t4, onesId) := Tape.leaf t3 { shape := vector, buffer := ones } (requiresGrad := false)
      let cb := Shape.scalar_canBroadcastTo vector
      let (t5, broadcastId) ←
          Harness.CUDA.record t4 "broadcastTo" (.broadcast cb.dims cb.broadcastDims)
        (pId, ())
      let (t6, retainedId) ←
          Harness.CUDA.record t5 "mul" (.mul (s := vector)) (broadcastId, maskId, ())
      let (t7, denominatorId) ← Harness.CUDA.record t6 "sub" (.sub (s := vector))
        (onesId, retainedId, ())
      let (t8, inverseId) ←
          Harness.CUDA.record t7 "inv" (.reciprocal (s := vector)) (denominatorId, ())
      for id in #[broadcastId, retainedId, denominatorId, inverseId] do
        unless (t8.getNode? id).any (fun node => node.requiresGrad == trainable) do
          throw <| IO.userError "dropout probability gradient flag was not propagated"
      -- A failing closure detects accidental traversal independently of the numerical assertions.
      let t8 : Tape LibTorch.SomeBuffer
          := if trainable then t8 else
        { nodes := t8.nodes.mapIdx fun id node =>
            if id == broadcastId then
              { node with backward := fun _ => .error "constant probability was differentiated" }
            else node }
      let (t9, maskedId) ← Harness.CUDA.record t8 "mul" (.mul (s := vector)) (xId, maskId, ())
      let (t10, yId) ← Harness.CUDA.record t9 "mul" (.mul (s := vector)) (maskedId, inverseId, ())
      let (tape, outId) ← Harness.CUDA.record t10 "sum" (Harness.CUDA.sumAll vector) (yId, ())
      let expectedValue := if probability == 0.0 then 10.0 else
        if probability == 0.5 then 6.0 else 0.0
      let expectedInput := FloatArray.mk <| if probability == 0.0 then #[1.0, 1.0, 1.0, 1.0]
        else if probability == 0.5 then #[0.0, 0.0, 2.0, 0.0] else #[0.0, 0.0, 0.0, 0.0]
      let expectedProbability := if probability == 0.0 then 10.0 else
        if probability == 0.5 then 12.0 else 0.0
      let output ← IO.ofExcept <| LibTorch.Tape.requireValue tape outId scalar
      assertFloatArrayEq "dropout forward value"
        (← Buffer.toFloatArrayIO output) (FloatArray.mk #[expectedValue])
      let denseSeed : LibTorch.SomeBuffer := { shape := scalar, buffer := ← Buffer.fullIO 1 1.0 }
      let dense ← IO.ofExcept <| tape.backwardDenseAll outId denseSeed
      let inputGradient ← Harness.CUDA.cudaGrad (s := vector) dense xId
      assertFloatArrayEq "dropout dense input gradient"
        (inputGradient.to FloatArray) expectedInput
      let probabilityGradient ← Harness.CUDA.cudaGrad (s := scalar) dense pId
      unless probabilityGradient.item == (if trainable then expectedProbability else 0.0) do
        throw <| IO.userError "dropout dense probability gradient mismatch"
      for gradient in dense do
        discard <| Buffer.releaseIO gradient.buffer
      let sparseSeed : LibTorch.SomeBuffer := { shape := scalar, buffer := ← Buffer.fullIO 1 1.0 }
      let sparse ← LibTorch.Tape.backwardSparse tape outId sparseSeed
          (fun id => id == xId || id == pId)
      try
        let inputGradient ← match sparse.get? xId with
          | some gradient => pure gradient
          | none => throw <| IO.userError "dropout sparse input gradient missing"
        assertFloatArrayEq "dropout sparse input gradient"
          (← Buffer.toFloatArrayIO inputGradient.buffer) expectedInput
        match sparse.get? pId with
        | some gradient =>
            unless trainable do
              throw <| IO.userError "dropout sparse backward retained a constant gradient"
            assertFloatArrayEq "dropout sparse probability gradient"
              (← Buffer.toFloatArrayIO gradient.buffer) (FloatArray.mk #[expectedProbability])
        | none =>
            if trainable then
              throw <| IO.userError "dropout sparse probability gradient missing"
      finally
        LibTorch.Tape.releaseSparseGrads sparse
        for node in tape.nodes do
          if node.ownsValue then
            discard <| Buffer.releaseIO node.value.buffer
          for buffer in node.workspace do
            discard <| Buffer.releaseIO buffer.buffer

/-- Eight sparse backward passes through `sum x` on the CUDA tape each give the gradient `1` in
every entry, and the live bytes do not grow once the gradients and the values are released. -/
def runSparseLifetime : IO Unit := do
  IO.println "== repeated sparse-backward ownership =="

  let before ← MemoryStats.read
  let s : Shape := [4]
  let x : Tensor Float s := (Tensor.from #[0.25, -0.50, 0.75, -1.00]).reshape [4] (by dsimp; decide)
  let t0 : Tape LibTorch.SomeBuffer := Tape.empty
  let (t1, xId) := Tape.leaf (t := t0) (Harness.CUDA.tensorToSomeBuffer x) (name := some "x")
  let (t2, outId) ← Harness.CUDA.record t1 "sum" (Harness.CUDA.sumAll s) (xId, ())

  -- The output cotangent must be allocated afresh on every pass. A pure constant allocation can
  -- be hoisted by Lean and then reused after sparse backward has retired its native storage.
  for pass in [0:8] do
    let seed : LibTorch.SomeBuffer := { shape := Shape.scalar, buffer := ← Buffer.fullIO 1 1.0 }
    let grads ← LibTorch.Tape.backwardSparse (t := t2) outId seed (fun id => id == xId)
    let dx ← match grads.get? xId with
      | some dx => pure dx
      | none => throw <| IO.userError s!"sparse backward pass {pass}: missing leaf gradient"
    let dx ← Harness.CUDA.someBufferToTensor (s := s) dx
    let expected : Tensor Float s :=
      (Tensor.from #[1.0, 1.0, 1.0, 1.0]).reshape [4] (by dsimp; decide)
    assertTensorApprox (s := s) s!"sparse backward pass {pass}" dx expected
    LibTorch.Tape.releaseSparseGrads grads

  -- The test owns the tape, so it releases the forward values of the tape's nodes itself.
  for node in t2.nodes do
    discard <| Buffer.releaseIO node.value.buffer
  let after ← MemoryStats.read
  if after.liveBytes > before.liveBytes then
    throw <| IO.userError
      s!"sparse backward ownership: live bytes grew from {before.liveBytes} to {after.liveBytes}"
/-- The pointwise kernels `add`, `mul`, `axpy`, `clamp` and `relu` on buffers of 200003 entries
against the host values, their sum and mean under strict determinism, and the binary32 edge cases
of the empty mean, `divCount`, `mse` and `mseSlope`. -/
def runLargeBufferBody : IO Unit := do
  IO.println "== large buffer elementwise/reduction stress =="

  let n : Nat := 200003
  let aHost := buildFloatArray n (fun i =>
    (((i % 97 : Nat) : Float) / 17.0) - 2.5)
  let bHost := buildFloatArray n (fun i =>
    ((((i * 7 + 3) % 101 : Nat) : Float) / 19.0) - 1.75)

  let aBuf ← Buffer.ofFloatArrayIO aHost
  let bBuf ← Buffer.ofFloatArrayIO bHost
  -- Several buffer kernels run here without the autograd tape, on low-level launch paths that the
  -- small tape tests can miss.
  let added := Buffer.add aBuf bBuf
  let muld := Buffer.mul added aBuf
  let shifted := Buffer.axpy muld bBuf 0.125
  let clamped := Buffer.clamp shifted (-3.5) 4.25
  let relued := Buffer.relu clamped
  let got := Buffer.toFloatArray relued

  let expected := buildFloatArray n (fun i =>
    let a := aHost.get! i
    let b := bHost.get! i
    let y := (a + b) * a + 0.125 * b
    let y := Max.max y (-3.5)
    let y := Min.min y 4.25
    if y > 0.0 then y else 0.0)
  assertFloatArrayApprox "large buffer pointwise pipeline" got expected (tol := 2e-5)

  let previousSettings : Option (Bool × Bool) ←
    match (← RuntimeStatus.query) with
    | .nativeAvailable =>
        pure (some (← LibTorch.getDeterministic, ←
          LibTorch.getCuDNNBenchmark))
    | .notLinked => pure none
    | .nativeUnavailable =>
        throw <| IO.userError "large buffer stress requires a usable CUDA device"
  -- Strict determinism is requested through LibTorch for the sum and the mean, whose assertions
  -- keep the absolute tolerances `0.5` and `5e-4`, and the `finally` block restores the previous
  -- settings.
  try
    if previousSettings.isSome then
      LibTorch.setDeterministic true
    let sumGot := (Buffer.toFloatArray (Buffer.reduceSum relued)).get! 0
    let meanGot := (Buffer.toFloatArray (Buffer.reduceMean relued)).get! 0
    let mut sumExpected : Float := 0.0
    for i in [0:n] do
      sumExpected := sumExpected + expected.get! i
    let meanExpected : Float := sumExpected / (n : Float)

    Harness.assertApprox "large buffer reduceSum" sumGot sumExpected (tol := 0.5)
    Harness.assertApprox "large buffer reduceMean" meanGot meanExpected (tol := 5e-4)
  finally
    if let some (deterministic, benchmark) := previousSettings then
      LibTorch.setDeterministic deterministic
      LibTorch.setCuDNNBenchmark benchmark

  -- `Op.mean` divides an empty fiber by one: the empty mean is its zero sum.
  let emptyMean := Buffer.toFloatArray (Buffer.reduceMean (← Buffer.zerosIO 0))
  if emptyMean.size != 1 then
    throw <| IO.userError s!"reduceMean empty size: expected 1, got {emptyMean.size}"
  if (emptyMean.get! 0).toBits != 0 then
    throw <| IO.userError s!"reduceMean empty result: expected +0, got {emptyMean.get! 0}"
  -- One division by the count, not a product with a rounded reciprocal: binary32
  -- 147 * 2^-149 / 98 rounds to 2^-148, while 147 * 2^-149 * RN(1 / 98) rounds to 2^-149.
  let tiny ← Buffer.ofFloatArrayIO (FloatArray.mk #[Float.scaleB 147 (-149)]) .float32
  let quotient := (Buffer.toFloatArray (Buffer.divCount tiny 98)).get! 0
  if quotient != Float.scaleB 1 (-148) then
    throw <| IO.userError s!"divCount binary32 147 * 2^-149 / 98: expected 2^-148, got {quotient}"
  -- The mean squared error of binary32 `[2e19, 0, 0, 0]` is `1e38` although its squares overflow.
  -- The slope `2 d / 3` at `d = 3e38` is `2e38` rounded once, where `(d + d) / 3` is infinite, and
  -- a negative zero difference keeps its sign.
  let residuals ← Buffer.ofFloatArrayIO
    (FloatArray.mk #[(2e19 : Float32).toFloat, 0, 0, 0]) .float32
  let mse := (Buffer.toFloatArray (Buffer.mse residuals 4)).get! 0
  if mse.toFloat32.toBits != (1e38 : Float32).toBits then
    throw <| IO.userError s!"mseMean binary32 [2e19, 0, 0, 0]: expected 1e38, got {mse}"
  let large ← Buffer.ofFloatArrayIO (FloatArray.mk #[(3e38 : Float32).toFloat, -0.0]) .float32
  let slopes := Buffer.toFloatArray (Buffer.mseSlope large 3)
  if (slopes.get! 0).toFloat32.toBits != (2e38 : Float32).toBits ||
      (slopes.get! 1).toBits != (-0.0 : Float).toBits then
    throw <| IO.userError s!"mseSlope binary32 [3e38, -0] over 3: expected [2e38, -0], got {slopes}"

/-- Large-buffer pointwise and reduction checks under strict LibTorch determinism. -/
def runLargeBuffer : IO Unit := do
  match (← RuntimeStatus.query) with
  | .notLinked => IO.println "  skipped: LibTorch is not linked"
  | .nativeAvailable => runLargeBufferBody
  | .nativeUnavailable => requireNativeRuntime

/-- ATen matmul in float32 and float64 against `Tensor.matmul` on `[3, 4] × [4, 5]` and on
`[1, 7] × [7, 1]`, to `7e-3` and `1e-9`. -/
def checkMatmul : IO Unit := do
  IO.println "== ATen matmul reference parity stress =="

  -- Preserve binary64 uploads and reject dimensions or result sizes outside the ABI contract.
  let matmul (dtype : LibTorch.DType) {m n p : Nat}
      (a : Tensor Float [m, n]) (b : Tensor Float [n, p]) :
      Result (Tensor Float [m, p]) := do
    let some rows := Bytes.toUInt32? m | throw SomeBuffer.tooLarge
    let some inner := Bytes.toUInt32? n | throw SomeBuffer.tooLarge
    let some columns := Bytes.toUInt32? p | throw SomeBuffer.tooLarge
    let upload {r c : Nat} (x : Tensor Float [r, c]) :=
      Buffer.ofFloatArray (x.to FloatArray) dtype
    let flat := Buffer.toFloatArray (Buffer.bmm false (upload a) (upload b) 1 rows inner columns)
    match (Tensor.from flat).reshape? [m, p] with
    | some tensor => pure tensor
    | none =>
        throw s!"autograd: native matmul: ATen {repr dtype} bmm returned {flat.size} elements, \
          expected {m * p}"

  -- Rectangular case: catches row-major/column-major leading-dimension mistakes that square
  -- matrices can accidentally hide.
  let sA1 : Shape := [3, 4]
  let sB1 : Shape := [4, 5]
  let sY1 : Shape := [3, 5]
  let a1 : Tensor Float sA1 :=
    (Tensor.from #[
      0.10, -0.20, 0.30, -0.40,
      0.55, 0.65, -0.75, 0.85,
      -0.15, 0.25, -0.35, 0.45
    ]).reshape [3, 4] (by dsimp; decide)
  let b1 : Tensor Float sB1 :=
    (Tensor.from #[
      0.20, -0.10, 0.05, 0.30, -0.40,
      -0.15, 0.25, -0.35, 0.45, 0.10,
      0.50, -0.60, 0.70, -0.80, 0.90,
      -0.05, 0.15, -0.25, 0.35, -0.45
    ]).reshape [4, 5] (by dsimp; decide)
  let yRef1 := Tensor.matmul (α := Float) (s := [3, 4]) (t := [4, 5]) a1 b1
  let yFp321 ← IO.ofExcept
    (matmul .float32 (m := 3) (n := 4) (p := 5) a1 b1)
  let yFp641 ← IO.ofExcept
    (matmul .float64 (m := 3) (n := 4) (p := 5) a1 b1)
  assertTensorApprox (s := sY1) "matmul stress case1 fp32" yFp321 yRef1 (tol := 7e-3)
  assertTensorApprox (s := sY1) "matmul stress case1 fp64" yFp641 yRef1 (tol := 1e-9)

  -- Dot-product-shaped case: small but asymmetric enough to exercise the degenerate leading
  -- dimensions of the float32 and float64 products.
  let sA2 : Shape := [1, 7]
  let sB2 : Shape := [7, 1]
  let sY2 : Shape := [1, 1]
  let a2 : Tensor Float sA2 :=
    (Tensor.from #[0.25, -0.50, 0.75, -1.00, 1.25, -1.50, 1.75]).reshape [1, 7] (by dsimp; decide)
  let b2 : Tensor Float sB2 :=
    (Tensor.from #[0.10, 0.20, -0.30, 0.40, -0.50, 0.60, -0.70]).reshape [7, 1] (by dsimp; decide)
  let yRef2 := Tensor.matmul (α := Float) (s := [1, 7]) (t := [7, 1]) a2 b2
  let yFp322 ← IO.ofExcept
    (matmul .float32 (m := 1) (n := 7) (p := 1) a2 b2)
  let yFp642 ← IO.ofExcept
    (matmul .float64 (m := 1) (n := 7) (p := 1) a2 b2)
  assertTensorApprox (s := sY2) "matmul stress case2 fp32" yFp322 yRef2 (tol := 7e-3)
  assertTensorApprox (s := sY2) "matmul stress case2 fp64" yFp642 yRef2 (tol := 1e-9)

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA runtime stress suite ==="
  runRNG
  runInitializerParity
  runRelease
  runGradientAliasing
  runMalformedBuffers
  runDisconnectedDenseGradient
  runConstantBranchGradient
  runSparseLifetime
  runLargeBuffer
  checkMatmul

end Stress
end CUDA
end TorchLeanTest

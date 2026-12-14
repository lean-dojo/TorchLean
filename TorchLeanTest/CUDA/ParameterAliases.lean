/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.ScalarTrainer.Checkpoint
public import TorchLean.Tensor.Literal
public import TorchLeanTest.Harness
import Std.Data.TreeMap.Basic -- shake: keep

/-!
# Parameter storage aliases

Parameters on LibTorch's CUDA backend, and the residency and storage identity of a parameter on the
host. A recording snapshots the parameter's value, tied AdamW parameters follow an independent run
whose gradients are summed before the optimizer, a retied layout with separate histories is rejected
without updating storage, and the shared AdamW checkpoint restores byte for byte. Native binary32
division keeps the eager successive-division pullback at the extremes.
-/

public section

namespace TorchLeanTest.CUDA.ParameterAliases
open TorchLean

open Backend.Device ParamList Param
open Session
open TorchLeanTest.Harness (expect)

private def rejects (label : String) (action : IO Unit) : IO Unit := do
  let rejected ← try
    action
    pure false
  catch _ => pure true
  expect label rejected

private def scalar (value : Float := 2.0) : IO (Param Float []) :=
  Param.create (Tensor.scalar value)

private def bits (p : Param Float []) : IO UInt64 := do
  syncToHost p
  pure (← Param.getHostValue p).item.toBits

/-- A recording snapshots the parameter's value across host mutation, repeated reads of one
parameter form one storage group, and resetting one session keeps another session's snapshots. -/
def checkSnapshots (device : Backend.Device) : IO Unit := do
  let p ← scalar 1.0
  let session ← Session.create (α := Float) { backend := .maintained device }
  let observer ← Session.create (α := Float) { backend := .maintained device }
  let observed ← observer.use p
  let first ← session.use p
  setHostValue p (Tensor.scalar 5.0)
  let second ← session.use p
  let groups ← session.parameterStorages
  expect "two reads form one storage group"
    (groups.map (·.leaves) == #[#[first.id, second.id]])
  expect "first recording remains a snapshot" ((← session.getValue first).item == 1.0)
  expect "second recording observes host mutation" ((← session.getValue second).item == 5.0)
  session.resetTape
  expect "reset preserves other session snapshot" ((← observer.getValue observed).item == 1.0)
  observer.resetTape

private def triple (p q : Param Float []) : ParamList Float [[], [], []] :=
  .cons p (.cons q (.cons p .nil))

private def cudaGradients (a b c : Float) : IO LibTorch.Tape.SparseGradMap := do
  let first ← TensorTransfer.toSomeBuffer (Tensor.scalar a)
  let second ← TensorTransfer.toSomeBuffer (Tensor.scalar b)
  let third ← TensorTransfer.toSomeBuffer (Tensor.scalar c)
  pure <| (Std.HashMap.emptyWithCapacity : LibTorch.Tape.SparseGradMap)
    |>.insert 0 first |>.insert 1 second |>.insert 2 third

private def recordTriple (session : Session Float) (p q : Param Float []) : IO Unit := do
  session.resetTape
  discard <| session.use p
  discard <| session.use q
  discard <| session.use p

private def firstMomentBytes (state : CUDAAdamState) (index : Nat) : IO ByteArray := do
  let some entry := state.get? index
    | throw <| IO.userError "parameter aliases: missing CUDA Adam state"
  LibTorch.Buffer.toBytesIO entry.firstMoment

/-- After an untied CUDA AdamW step, a step that ties the two slots is rejected without updating
storage, since their optimizer histories are separate. -/
def checkCUDARetie : IO Unit := do
  let p ← scalar
  let q ← scalar
  let session ← Session.create (α := Float) { backend := .maintained cuda }
  let config ← IO.mkRef (none : Option CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  try
    discard <| session.use p
    discard <| session.use q
    let first ← TensorTransfer.toSomeBuffer (Tensor.scalar (1.0 : Float))
    let second ← TensorTransfer.toSomeBuffer (Tensor.scalar (3.0 : Float))
    let gradients := (Std.HashMap.emptyWithCapacity : LibTorch.Tape.SparseGradMap)
      |>.insert 0 first |>.insert 1 second
    withSparseGrads gradients fun gradients =>
      session.adamWStepCUDA config state 0.1 0.05 0.8 0.9 1e-8 gradients
    let before ← bits p
    let beforeState ← state.get
    let beforeFirst ← firstMomentBytes beforeState 0
    let beforeSecond ← firstMomentBytes beforeState 1
    session.resetTape
    discard <| session.use p
    discard <| session.use p
    let first ← TensorTransfer.toSomeBuffer (Tensor.scalar (1.0 : Float))
    let second ← TensorTransfer.toSomeBuffer (Tensor.scalar (3.0 : Float))
    let gradients := (Std.HashMap.emptyWithCapacity : LibTorch.Tape.SparseGradMap)
      |>.insert 0 first |>.insert 1 second
    withSparseGrads gradients fun gradients =>
      rejects "retied CUDA layout with separate histories"
        (session.adamWStepCUDA config state 0.1 0.05 0.8 0.9 1e-8 gradients)
    expect "rejected retie preserves parameter" ((← bits p) == before)
    let afterState ← state.get
    expect "rejected retie preserves state count and steps"
      (afterState.size == 2 && afterState.toList.all (fun entry => entry.2.stepCount == 1))
    expect "rejected retie preserves first moment"
      ((← firstMomentBytes afterState 0) == beforeFirst)
    expect "rejected retie preserves second moment"
      ((← firstMomentBytes afterState 1) == beforeSecond)
  finally
    session.resetTape
    releaseAdam (← state.get)

private def cudaStep (session : Session Float)
    (config : IO.Ref (Option CUDAAdamConfig)) (state : IO.Ref CUDAAdamState) : IO Unit := do
  let gradients ← cudaGradients 1.0 5.0 3.0
  withSparseGrads gradients fun gradients =>
    session.adamWStepCUDA config state 0.1 0.05 0.8 0.9 1e-8 gradients

private def sameCUDAState (left right : CUDAAdamState) : IO Bool := do
  unless left.size == right.size do return false
  for (id, entry) in left.toList do
    let some other := right.get? id | return false
    unless entry.stepCount == other.stepCount do return false
    unless entry.firstPower.toBits == other.firstPower.toBits &&
        entry.secondPower.toBits == other.secondPower.toBits do return false
    unless (← LibTorch.Buffer.toBytesIO entry.firstMoment) ==
        (← LibTorch.Buffer.toBytesIO other.firstMoment) do return false
    unless (← LibTorch.Buffer.toBytesIO entry.secondMoment) ==
        (← LibTorch.Buffer.toBytesIO other.secondMoment) do return false
  pure true

/-- Tied CUDA AdamW follows an independent run with gradients summed before the optimizer. -/
def checkCUDAOptimizer : IO Unit := do
  let p ← scalar
  let q ← scalar
  let referenceP ← scalar
  let referenceQ ← scalar
  let session ← Session.create (α := Float) { backend := .maintained cuda }
  let reference ← Session.create (α := Float) { backend := .maintained cuda }
  let config ← IO.mkRef (none : Option CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  let referenceConfig ← IO.mkRef (none : Option CUDAAdamConfig)
  let referenceState ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  try
    for step in [:6] do
      recordTriple session p q
      reference.resetTape
      discard <| reference.use referenceP
      discard <| reference.use referenceQ
      let a := (step + 1).toFloat
      let b := (step + 3).toFloat
      let c := (step + 5).toFloat
      let gradients ← cudaGradients a b c
      withSparseGrads gradients fun gradients =>
        session.adamWStepCUDA config state 0.1 0.05 0.8 0.9 1e-8 gradients
      let first ← TensorTransfer.toSomeBuffer (Tensor.scalar (a + c))
      let second ← TensorTransfer.toSomeBuffer (Tensor.scalar b)
      let referenceGradients := (Std.HashMap.emptyWithCapacity : LibTorch.Tape.SparseGradMap)
        |>.insert 0 first |>.insert 1 second
      withSparseGrads referenceGradients fun gradients =>
        reference.adamWStepCUDA referenceConfig referenceState
          0.1 0.05 0.8 0.9 1e-8 gradients
      expect "CUDA tied AdamW trajectory" ((← bits p) == (← bits referenceP))
      expect "CUDA independent AdamW trajectory" ((← bits q) == (← bits referenceQ))
      expect "CUDA tied AdamW histories"
        (← sameCUDAState (← state.get) (← referenceState.get))
  finally
    session.resetTape
    reference.resetTape
    releaseAdam (← state.get)
    releaseAdam (← referenceState.get)

/--
Restore tied AdamW state byte-for-byte, reject retied destinations, then match the next update.
-/
def checkCUDACheckpoint : IO Unit := do
  let p ← scalar
  let q ← scalar
  let session ← Session.create (α := Float) { backend := .maintained cuda }
  let config ← IO.mkRef (none : Option CUDAAdamConfig)
  let state ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  let restoredConfig ← IO.mkRef (none : Option CUDAAdamConfig)
  let restoredState ← IO.mkRef (Std.HashMap.emptyWithCapacity : CUDAAdamState)
  let resumed ← Session.create (α := Float) { backend := .maintained cuda }
  try
    for _ in [:4] do
      recordTriple session p q
      cudaStep session config state
    let currentState ← state.get
    expect "CUDA tied parameters have one history per storage"
      (currentState.size == 2 && currentState.contains 0 && currentState.contains 1 &&
        !currentState.contains 2 && currentState.toList.all (fun entry => entry.2.stepCount == 4))
    let schema ← checkpointSchema (triple p q)
    let history (config : IO.Ref (Option CUDAAdamConfig)) (state : IO.Ref CUDAAdamState) :
        IO Session.OptimizerState :=
      return { adamConfig := config, adam := state
               muon := ← IO.mkRef Std.HashMap.emptyWithCapacity
               soap := ← IO.mkRef Std.HashMap.emptyWithCapacity
               entrywiseRule := ← IO.mkRef none
               entrywise := ← IO.mkRef Std.HashMap.emptyWithCapacity }
    let live ← history config state
    let restored ← history restoredConfig restoredState
    let saved ← live.blocks schema
    let pValue ← bits p
    let qValue ← bits q
    let restoredP ← scalar (Float.ofBits pValue)
    let restoredQ ← scalar (Float.ofBits qValue)
    let restoredSchema ← checkpointSchema (triple restoredP restoredQ)
    restored.install restoredSchema .float64 saved
    expect "restored moment bytes" (← sameCUDAState (← state.get) (← restoredState.get))
    let wrong : ParamList Float [[], [], []] :=
      .cons restoredP (.cons restoredQ (.cons restoredQ .nil))
    let wrongSchema ← checkpointSchema wrong
    rejects "retied checkpoint destination" (restored.install wrongSchema .float64 saved)
    rejects "checkpoint of another dtype" (restored.install restoredSchema .float32 saved)
    expect "rejected restore preserves existing histories"
      (← sameCUDAState (← state.get) (← restoredState.get))
    recordTriple session p q
    recordTriple resumed restoredP restoredQ
    cudaStep session config state
    cudaStep resumed restoredConfig restoredState
    expect "checkpoint next tied update" ((← bits p) == (← bits restoredP))
    expect "checkpoint next independent update" ((← bits q) == (← bits restoredQ))
    expect "checkpoint next moment bytes" (← sameCUDAState (← state.get) (← restoredState.get))
    let next ← live.blocks schema
    expect "next checkpoint bytes"
      (Checkpoint.Blocks.encode next ==
        Checkpoint.Blocks.encode (← restored.blocks restoredSchema))
    -- Damaged blocks: a moment cut short, a moment missing, a slot twice, a slot missing,
    -- words out of range.
    let damaged : List (List Checkpoint.Block) := [
      next.map (fun block =>
        { block with blobs := block.blobs.map (fun bytes => bytes.extract 0 (bytes.size - 1)) }),
      next.map (fun block => { block with blobs := block.blobs.drop 1 }),
      next ++ next.drop 2, next.dropLast,
      next.map (fun block => { block with words := block.words.map (· + 2 ^ 64) })]
    for blocks in damaged do
      rejects "damaged optimizer checkpoint" (restored.install restoredSchema .float64 blocks)
    expect "rejected checkpoint preserves moments"
      (← sameCUDAState (← state.get) (← restoredState.get))
    let bytes := Checkpoint.Blocks.encode next
    expect "truncated checkpoint bytes are refused"
      (Checkpoint.Blocks.decode (bytes.extract 0 (bytes.size - 1)) == none &&
        Checkpoint.Blocks.decode bytes == some next)
  finally
    session.resetTape
    resumed.resetTape
    releaseAdam (← state.get)
    releaseAdam (← restoredState.get)

/-- Native division retains the eager successive-division VJP at binary32 extremes. -/
def checkCUDADivisionSchedule : IO Unit := do
  for (a, b) in [(1.0e30, 1.0e20), (1.0e-30, 1.0e-25)] do
    let session ← Session.create (α := Float32) (options := { backend := .maintained cuda })
    let x ← session.input (Tensor.scalar a.toFloat32) (requiresGrad := true)
    let y ← session.input (Tensor.scalar b.toFloat32) (requiresGrad := true)
    let (quotient, ()) ← session.apply "div" (.div (s := []) .none) (x, y, ())
    let gradients ← session.backwardDenseAll quotient (Tensor.scalar 1)
    let db ← Session.grad gradients y
    let expected := (-((a.toFloat32 / b.toFloat32) / b.toFloat32)).toFloat
    expect "native denominator VJP stays finite and follows successive division"
      (expected.isFinite && expected < 0 && db.item.toFloat.toBits == expected.toBits)
    session.resetTape

/-- A parameter's residency on the host. A deferred parameter has no current host value until its
readback converts its initial values, and one without initial values cannot be read. A parameter
made from another's storage (`Param.Cells.toParam`) shares its residency cell, so it sees the
other's writes and groups with it, and a separately created parameter of the same value does not. -/
def checkResidency : IO Unit := do
  let deferred ← Param.createDeferred (α := Float) (shape := []) (some (Tensor.scalar 3.0))
  expect "a deferred parameter has a current host value before its readback"
    !(← deferred.hostCurrent)
  expect "the readback of a deferred parameter is not its initial value"
    ((← bits deferred) == (3.0 : Float).toBits)
  let empty ← Param.createDeferred (α := Float) (shape := []) none
  rejects "a parameter without a value was read" (discard <| Param.getHostValue empty)
  let p ← scalar 1.0
  let same := Param.Cells.toParam (⟨[], p.residency⟩ : Param.Cells Float)
  Param.setHostValue same (Tensor.scalar 2.0)
  expect "a write through a parameter of the same storage is not seen"
    ((← bits p) == (2.0 : Float).toBits)
  let other ← scalar 2.0
  let slots ← Param.Cells.canonicalIndices #[some p.cells, some same.cells, some other.cells]
  expect "parameters are not grouped by their residency cell" (slots == #[some 0, some 0, some 2])

/-- Run `checkResidency` and `checkSnapshots` on the host, which builds without LibTorch also
run. -/
def runCPU : IO Unit := do
  checkResidency
  checkSnapshots .cpu

/-- Require the native runtime, then run `checkCUDADivisionSchedule`, `checkSnapshots .cuda`,
`checkCUDARetie`, `checkCUDAOptimizer` and `checkCUDACheckpoint`. -/
def runCUDA : IO Unit := do
  LibTorch.requireNativeRuntime
  checkCUDADivisionSchedule
  checkSnapshots .cuda
  checkCUDARetie
  checkCUDAOptimizer
  checkCUDACheckpoint
  LibTorch.Buffer.collectGarbage

end TorchLeanTest.CUDA.ParameterAliases

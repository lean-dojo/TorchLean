/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Optimizer
public import TorchLean.NN.Session.Apply

/-!
# Output references at the backward entry points

When the native runtime is available, `run` checks on a CUDA session that the backward entry points
reject foreign, unowned and stale output references without recording anything, changing a cache or
allocating native memory. It also checks that a valid backward returns its gradient and that
releasing the cached CUDA value of a parameter clears it.
-/

@[expose] public section

open TorchLean.Tensor
open TorchLean.LibTorch
open TorchLean (Session)

namespace TorchLeanTest.CUDA.SessionRefIdentity
open TorchLean

/-- Observe recording and cache counters without evaluating or changing the session. -/
def recordingState (state : Session Float) : IO (Array Nat) := do
  pure #[(← state.tape.get).size,
    ← state.rngCounter.get, ← state.refGeneration.get,
    (← state.selectedBackends.get).size, (← state.paramsByLeaf.get).size]

/-- Rejected references fail before recording, cache changes, or native allocations. -/
def expectReferenceFailure {α : Type} (session : Session Float)
    (label expected : String) (action : IO α) : IO Unit := do
  let before ← recordingState session
  let memoryBefore ← LibTorch.MemoryStats.read
  let error? ← try
    let _ ← action
    pure none
  catch error =>
    pure (some error.toString)
  unless error? == some expected do
    throw <| IO.userError s!"{label}: expected {expected}, got {error?}"
  unless (← recordingState session) == before do
    throw <| IO.userError s!"{label}: rejection changed recording or cache state"
  let memoryAfter ← LibTorch.MemoryStats.read
  unless memoryAfter.allocCount == memoryBefore.allocCount &&
      memoryAfter.wrapperAllocCount == memoryBefore.wrapperAllocCount do
    throw <| IO.userError s!"{label}: rejection allocated native buffers"

/-- Reused output ids must not bypass ownership checks, even before a CUDA device gate. -/
def checkBackwardReferences (device : Backend.Device) : IO Unit := do
  let session ← Session.create (α := Float) { backend := .maintained device }
  let foreignSession ← Session.create (α := Float) { backend := .maintained device }
  try
    let input ← session.input (Tensor.scalar 2.0) (requiresGrad := true)
    let (output, ()) ← session.apply "mul" .mul (input, input, ())
    let foreignInput ← foreignSession.input (Tensor.scalar 4.0) (requiresGrad := true)
    let (foreignOutput, ()) ← foreignSession.apply "mul" .mul (foreignInput, foreignInput, ())
    let unowned : TensorRef Float Shape.scalar := { id := output.id }
    let actions : Array (String × (TensorRef Float Shape.scalar → IO Unit)) := #[
      ("backwardDenseAll", fun ref =>
        discard <| session.backwardDenseAll ref (Tensor.scalar 1.0)),
      ("backwardDenseAllCuda", fun ref =>
        discard <| session.backwardDenseAllCUDA ref (Tensor.scalar 1.0)),
      ("paramGradsCuda", fun ref =>
        discard <| session.paramGradsCUDA ref)]
    for (name, action) in actions do
      expectReferenceFailure session s!"{device.cliName} {name}: foreign output"
        "torch: tensor reference belongs to a different session" (action foreignOutput)
      expectReferenceFailure session s!"{device.cliName} {name}: unowned output"
        "torch: tensor reference has no session owner" (action unowned)

    session.resetTape
    let parameter ← Param.create (Tensor.scalar 3.0)
    let current ← session.use parameter
    let (square, ()) ← session.apply "mul" .mul (current, current, ())
    unless square.id == output.id do
      throw <| IO.userError "backward reference check did not reuse the output id"
    for (name, action) in actions do
      expectReferenceFailure session s!"{device.cliName} {name}: stale output"
        ("torch: stale tensor reference from generation 0; current generation is 1 " ++
          "(resetTape invalidates recorded references)") (action output)
    let gradients ← session.backwardDenseAll square (Tensor.scalar 1.0)
    let gradient ← Session.grad gradients current
    unless gradient.item == 6.0 do
      throw <| IO.userError "valid square backward failed after rejected references"
    if device == .cuda then
      let gradients ← session.paramGradsCUDA square
      try
        let some gradient := gradients.get? current.id
          | throw <| IO.userError "valid sparse square backward omitted its parameter gradient"
        let values ← LibTorch.Buffer.toFloatArrayIO gradient.buffer
        unless values.size == 1 && values.get! 0 == 6.0 do
          throw <| IO.userError "valid sparse square backward returned the wrong gradient"
      finally
        LibTorch.Tape.releaseSparseGrads gradients
  finally
    session.resetTape
    foreignSession.resetTape

/-- An upload keeps the device copy of a parameter's host value; a host write drops it
(`Param.Residency.setHost`), and the buffer read before the write, as a recorded snapshot holds it,
keeps the old value. -/
def checkHostWriteDropsCopy : IO Unit := do
  let param ← Param.create (α := Float) (shape := Shape.scalar) (Tensor.scalar 1.0)
  let snapshot ← Param.getCUDAValue param
  unless (← param.residency.get).buffer?.isSome do
    throw <| IO.userError "an upload did not keep the device copy"
  Param.setHostValue param (Tensor.scalar 2.0)
  unless (← param.residency.get).buffer?.isNone do
    throw <| IO.userError "a host write kept the device copy"
  unless (← snapshot.buffer.toFloatArrayIO).data == #[1.0] do
    throw <| IO.userError "a host write changed a snapshot of the device copy"

/-- Give `checkBackwardReferences .cuda` and `checkHostWriteDropsCopy` as its CUDA checks, and
`checkBackwardReferences .cpu` before them when LibTorch is linked, else run that check here. A host
session rejects a foreign, unowned or stale reference before any CUDA entry point looks for a
device, so the host check runs in every build. Its allocation counters are process-wide, and with
LibTorch the CUDA checks allocate on their thread while the host checks run, so there the host check
runs on that thread too. Without LibTorch nothing allocates. -/
def run : IO (List (IO Unit)) := do
  let onCUDA := [checkBackwardReferences .cuda, checkHostWriteDropsCopy]
  if (← RuntimeStatus.query) matches .notLinked then
    checkBackwardReferences .cpu
    pure onCUDA
  else
    pure (checkBackwardReferences .cpu :: onCUDA)

end TorchLeanTest.CUDA.SessionRefIdentity

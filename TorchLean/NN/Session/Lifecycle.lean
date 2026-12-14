/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session
public import TorchLean.NN.TensorTransfer
public import TorchLean.NN.LibTorch.Admission
public import TorchLean.NN.Profiler.Capture

/-!
# Eager Session Lifecycle

Create and reset sessions, and release the intermediates their CUDA tapes own. Parameter snapshots
use Lean reference counting so a reset or update in one session cannot invalidate another session.

The module is the sessions' front end for their backend: on CUDA, `create` makes the LibTorch
runtime's matrix-product and convolution kernels the ones its options select
(`Config.selectKernel`) and adds the capsules that the linked backend's admission record rejects
(`Backend.Admission.current`), so the module imports the LibTorch adapter's admission.
-/

public section

namespace TorchLean.Session.Config

/--
The device whose tape records a session of `α` with these options. A CUDA request keeps the GPU
tape for a scalar with a native dtype and, when `encoded` is set, for a scalar stored as packed
words of a configured binary format that the device supports (`TensorTransfer.devicePlan?`).
Every other scalar records on the CPU tape. Only a recording sets `encoded`
(`autograd.Recording.run`): its program computes with the scalar's own arithmetic, while native
kernels and optimizers do not read packed words.
-/
def tapeDevice {α : Type} [TorchLean.Storage α] [TensorTransfer α] (options : Config)
    (encoded : Bool := false) : Backend.Device :=
  match options.device, TensorTransfer.devicePlan? α with
  | .cuda, some (.native _) => .cuda
  | .cuda, some (.encoded ..) => if encoded then .cuda else .cpu
  | _, _ => .cpu

/-- Move a request for the maintained CUDA profile to the maintained CPU profile, with a
diagnostic, when `tapeDevice` records the scalar on the CPU tape. `create` calls this before it
chooses the session's tape. A native carrier keeps the requested device, so its runtime failures
are reported and never turned into a CPU fallback. A supplied CUDA profile is rejected for such a
scalar, since it fixes the tables that run the operators and none of them is the CPU tape's. -/
def forScalar {α : Type} [TorchLean.Storage α] [TensorTransfer α]
    (options : Config) (encoded : Bool := false) : IO Config := do
  if options.device == .cuda && options.tapeDevice (α := α) encoded == .cpu then
    match options.backend with
    | .maintained _ =>
        IO.eprintln "autograd: this scalar type uses the CPU tape; keeping its type and precision"
        return { options with backend := .maintained .cpu }
    | .supplied profile =>
        throw <| IO.userError (s!"backend profile `{profile.name}` runs on CUDA, "
          ++ "but this scalar type has no CUDA tape")
  return options

end TorchLean.Session.Config

namespace TorchLean

namespace Session

/-- On CUDA, make the process-wide matrix-product kernel and convolution the ones the options
select (`Config.reproducibleMatmul`, `Config.reproducibleConv`). Every recording starts with them
(`create`, `resetTape`), so a session's products and convolutions use its own choice whichever
session recorded before. The switches are one per process: sessions with different choices must
not record at once. -/
def Config.selectKernel (options : Config) : IO Unit := do
  if options.isCUDA then
    unless (← LibTorch.getReproducibleMatmul) == options.reproducibleMatmul do
      LibTorch.setReproducibleMatmul options.reproducibleMatmul
    unless (← LibTorch.getReproducibleConv) == options.reproducibleConv do
      LibTorch.setReproducibleConv options.reproducibleConv

/-- Allocate an eager session once `Config.validateForSession` at the scalar's tape dtype accepts
the options that `forScalar` returns. The resulting device chooses a CPU or CUDA tape, and the
session gets a fresh owner id. On CUDA the session also rejects the capsules its backend's
admission record rejects (`Backend.Admission.current`), and its matrix-product kernel is selected
(`Config.selectKernel`). `operators?` installs the overrides for operators that the owner records
itself (`Session.Overrides`). `encodedTape` keeps a scalar stored as packed words on the CUDA
tape (`Config.tapeDevice`), for a recording. -/
def create {α : Type} [Storage α] [TensorTransfer α]
    (options : Config := {}) (gradEnabled : Bool := true)
    (operators? : Option (Overrides α) := none) (encodedTape : Bool := false) :
    IO (Session α) := do
  let options ← options.forScalar (α := α) encodedTape
  options.validateForSession (TensorTransfer.dtype? (α := α))
  let options ←
    if options.isCUDA then
      pure { options with refused := options.refused ++ (← Backend.Admission.current) }
    else pure options
  let tape ← IO.mkRef (DeviceTape.empty (α := α) (Config.device options))
  let paramsByLeaf ← IO.mkRef (Std.HashMap.emptyWithCapacity)
  let rngCounter ← IO.mkRef 0
  let randomStream ← IO.mkRef none
  let bufferUpdated ← IO.mkRef false
  let replayed ← IO.mkRef false
  let regionWrites ← IO.mkRef #[]
  let bufferSink ← IO.mkRef none
  let sweepVisitor ← IO.mkRef none
  let selectedBackends ← IO.mkRef (#[] : Array Backend.AcceptedKernel)
  let selections ← IO.mkRef {}
  let refOwner ← RefIdentity.freshOwner
  let refGeneration ← IO.mkRef 0
  if options.showBackend then
    IO.println "[TorchLean] backend capsules used:"
  options.selectKernel
  pure
    { options := options
      gradEnabled := gradEnabled
      tape := tape
      paramsByLeaf := paramsByLeaf
      rngCounter := rngCounter
      randomStream := randomStream
      bufferUpdated := bufferUpdated
      replayed := replayed
      regionWrites := regionWrites
      bufferSink := bufferSink
      sweepVisitor := sweepVisitor
      selectedBackends := selectedBackends
      selections := selections
      refOwner := refOwner
      refGeneration := refGeneration
      operators? := operators? }

end Session

namespace LibTorch.SomeBuffer

/-- Force-release a shape-erased CUDA buffer. -/
def release (b : LibTorch.SomeBuffer) : IO Unit :=
  LibTorch.Buffer.release b.buffer

end LibTorch.SomeBuffer

namespace Session

/-- Release the values the tape owns and each node's cleanup buffers. Parameter leaves are left to
reference counting, since other sessions may share their snapshots. -/
private def releaseCUDATapeValues {α : Type} [Storage α]
    (session : Session α) : IO Unit := do
  let tape ← session.cudaTape
  let parameters ← session.paramsByLeaf.get
  for id in [0:tape.nodes.size] do
    match tape.nodes[id]? with
    | none => pure ()
    | some node =>
        if node.ownsValue && !parameters.contains id then
          LibTorch.SomeBuffer.release node.value
        for buffer in node.workspace do
          LibTorch.Buffer.release buffer.buffer

/--
Run an action that borrows a sparse CUDA gradient map, then release every buffer in the map.

The action must not retain a gradient buffer after it returns. Cleanup also runs when the action
throws, which keeps optimizer failures from leaking device memory.
-/
def withSparseGrads {β : Type} (xs : LibTorch.Tape.SparseGradMap)
    (action : LibTorch.Tape.SparseGradMap → IO β) : IO β := do
  try
    action xs
  finally
    LibTorch.Tape.releaseSparseGrads xs

/--
Discard the current forward pass and invalidate its handles. The parameter registrations go with
the tape, while the parameters themselves and the random counter are kept.

Owned CUDA intermediates are released before the tape drops its references. A parameter leaf can
hold the current mirror or a value recorded at an earlier `use`, so its snapshot is left to Lean
reference counting and stays valid in any other session that refers to it. Resetting the tape
neither empties LibTorch's allocator cache nor changes optimizer history. On CUDA it selects the
session's matrix-product kernel for the recording that follows (`Config.selectKernel`). The
profiler forgets the forward spans of the old tape's nodes (`Profiler.forget`), so that no backward
span of the next recording links to a span of this one.
-/
def resetTape {α : Type} [Storage α] (s : Session α) : IO Unit := do
  Profiler.forget
  if s.options.isCUDA then
    releaseCUDATapeValues s
  s.options.selectKernel
  s.tape.set (DeviceTape.empty (Config.device s.options))
  s.paramsByLeaf.set (Std.HashMap.emptyWithCapacity)
  s.refGeneration.modify (fun generation => generation + 1)

end Session

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Kernel
public import TorchLeanTest.Harness.Gradient
public import TorchLean.NN.Tape.CPU
public import TorchLean.CUDA.LibTorch.Controls

/-!
# CUDA runtime test helpers

Helpers for the CUDA kernel-coverage tests. They compare results of the CPU eager tape (`Tape` over
`Float`) with those of the CUDA eager tape (`Tape LibTorch.SomeBuffer`). The conversions here
create the device buffers in float32.

The default build does not link LibTorch, and the curated runner skips this GPU suite there. Native
coverage needs a CUDA build and a visible device, and a CUDA build without one fails the run.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLeanTest
open TorchLean
namespace Harness.CUDA

/-- The result of `act` and the bytes it downloaded from and uploaded to the device on the calling
thread (`LibTorch.NativeCounter.downloadBytes`, `uploadBytes`). -/
def traffic {β : Type} (act : IO β) : IO (β × Nat × Nat) := do
  let downloaded ← LibTorch.nativeCounter .downloadBytes
  let uploaded ← LibTorch.nativeCounter .uploadBytes
  let result ← act
  pure (result, (← LibTorch.nativeCounter .downloadBytes) - downloaded,
    (← LibTorch.nativeCounter .uploadBytes) - uploaded)

/-- The result of `act` and the bytes it uploaded to the device on the calling thread. -/
def uploadedBy {β : Type} (act : IO β) : IO (β × Nat) := do
  let (result, _, uploaded) ← traffic act
  pure (result, uploaded)

/-- The generated kernels launched and the native calls of `run ()` on this thread. `run` takes
`()` so that a pure computation inside it runs between the two readings, not before them. -/
def countOf {α : Type} (run : Unit → IO α) : IO (α × Nat × Nat) := do
  let launches ← LibTorch.nativeCounter .launches
  let calls ← LibTorch.nativeCounter .calls
  let a ← run ()
  pure (a, (← LibTorch.nativeCounter .launches) - launches,
    (← LibTorch.nativeCounter .calls) - calls)

open TorchLean.Tensor

/-- The sum over every axis of `s`, the registered reduction behind a scalar loss. -/
def sumAll (s : Shape) :
    Op [.value s] [.value (s.reduce (List.finRange s.rank) false)] :=
  .reduce .sum (List.finRange s.rank) false fun h => by rcases h with h | h <;> cases h

/-- Record a registered operator with one value output on a CUDA tape through its entry. -/
def record {ins : List Port} {s : Shape}
    (t : Tape LibTorch.SomeBuffer) (name : String)
    (op : Op ins [.value s]) (args : Tape.Args (Tensor Float ·) ins) :
    IO (Tape LibTorch.SomeBuffer × Nat) := do
  let (t, result) ← LibTorch.Tape.apply t name op args (pure .float32)
  let (id, ()) ← IO.ofExcept result
  pure (t, id)

/-- Convert a spec tensor to a CUDA buffer (row-major, cast to float32). -/
def tensorToBuffer {s : Shape} (t : Tensor Float s) : LibTorch.Buffer :=
  LibTorch.Buffer.ofFloatArray (t.to FloatArray)

/-- Convert a spec tensor to a CUDA `SomeBuffer` wrapper. -/
def tensorToSomeBuffer {s : Shape} (t : Tensor Float s) : LibTorch.SomeBuffer :=
  { shape := s, buffer := tensorToBuffer (s := s) t }

/-- Convert a CUDA buffer back to a spec tensor of shape `s`, failing when the sizes differ. -/
def bufferToTensor {s : Shape} (b : LibTorch.Buffer) : IO (Tensor Float s) := do
  let a := LibTorch.Buffer.toFloatArray b
  match (Tensor.from a).reshape? s with
  | some t => pure t
  | none =>
      throw <| IO.userError
        s!"cuda test: buffer size mismatch (expected {Shape.size s} elements, got {a.size})"

/-- Convert a CUDA `SomeBuffer` back to a spec tensor of shape `s`, failing when its shape or size
differs. -/
def someBufferToTensor {s : Shape} (ab : LibTorch.SomeBuffer) : IO (Tensor
  Float s) := do
  if _h : ab.shape = s then
    bufferToTensor (s := s) ab.buffer
  else
    throw <| IO.userError "cuda test: SomeBuffer shape mismatch"

/-- Read a typed CPU tape value from an id. -/
def cpuValue {s : Shape} (t : Tape (Tape.Value Float)) (id : Nat) : IO
    (Tensor Float s) :=
  IO.ofExcept (Tape.requireValue (α := Float) (t := t) (s := s) id)

/-- Read a typed CUDA tape value from an id. -/
def cudaValue {s : Shape} (t : Tape LibTorch.SomeBuffer) (id
    : Nat) : IO (Tensor
  Float s) := do
  let b ← IO.ofExcept (LibTorch.Tape.requireValue (t := t) id s)
  bufferToTensor (s := s) b

/-- The gradient of node `id` in the dense gradient array of the CPU tape, failing when `id` is out
of bounds or the gradient's shape is not `s`. -/
def cpuGrad {s : Shape} (grads : Array (Tape.Value Float)) (id : Nat) :
    IO (Tensor Float s) := do
  let g ← match grads[id]? with
    | some g => pure g.toSomeTensor
    | none => throw <| IO.userError s!"cuda test: gradient id out of bounds: {id}"
  if h : g.shape = s then
    pure (g.cast h)
  else
    throw <| IO.userError s!"cuda test: CPU grad shape mismatch at id {id}"

/-- The gradient of node `id` in the dense gradient array of the CUDA tape, failing when `id` is out
of bounds or the buffer's shape or size is not that of `s`. -/
def cudaGrad {s : Shape} (grads : Array LibTorch.SomeBuffer) (id : Nat) :
    IO (Tensor Float s) := do
  let g ← match grads[id]? with
    | some g => pure g
    | none => throw <| IO.userError s!"cuda test: gradient id out of bounds: {id}"
  someBufferToTensor (s := s) g

end Harness.CUDA
end TorchLeanTest

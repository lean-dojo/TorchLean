/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Parameters
public import TorchLean.NN.Session.References

/-!
# Eager Tensor Recording

Record input, constant and parameter leaves, and read tensor values back (`getValue`, and on CUDA
`cudaValue` without a download). `store` keeps a recorded value off the tape, `record` records a
kept value as a node without gradient, and `current` records a parameter's current value that way. A
CUDA parameter leaf reuses the parameter's persistent mirror, so the host tensor is uploaded only
when the cache is empty. With mixed precision (`Session.Config.computeDType?`) inputs upload in the
compute dtype and a parameter leaf is the mirror rounded once to it. Readbacks convert to the
session's scalar, which is exact because the compute format is narrower than the session's format.
-/

public section

namespace TorchLean

namespace Session

/-- The device buffer recorded at `x` on a CUDA session, read without a download. Foreign or stale
handles, missing ids and mismatched shapes are rejected, and `x` is first resolved to a tape node
with `Overrides.node?` in a session with overrides. -/
def cudaValue {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape} (x : TensorRef α sh) : IO LibTorch.SomeBuffer := do
  s.validateTensorRef x
  let x ← s.node x
  let some stored := (← s.cudaTape).getValue? x.id |
    throw <| IO.userError "torch: invalid tensor id (missing CUDA value)"
  unless stored.shape == sh do
    throw <| IO.userError <|
      s!"torch: shape mismatch when reading value (expected {sh}, got {stored.shape})"
  pure stored

/--
Read back the concrete tensor value stored at a `TensorRef`.

Foreign or stale handles, missing ids and mismatched shapes are rejected. On a CUDA session the
value is downloaded (`cudaValue`). In a session with overrides, `x` is first resolved to a tape
node with `Overrides.node?`.
-/
def getValue {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
  (x : TensorRef α sh) : IO (Tensor α sh) := do
  if s.options.isCUDA then
    let hostValue ← TensorTransfer.ofSomeBuffer (α := α) (← s.cudaValue x)
    if h : hostValue.shape = sh then
      pure (hostValue.cast h)
    else
      throw <| IO.userError <|
        s!"torch: shape mismatch when reading value (expected {sh}, got "
          ++ s!"{hostValue.shape})"
  else
    s.validateTensorRef x
    let x ← s.node x
    let tape ← s.cpuTape
    let stored ← match tape.getValue? x.id with
      | some (.tensor v) => pure v
      | some (.data _ _) =>
          throw <| IO.userError "torch: a data node where a tensor value is expected"
      | none => throw <| IO.userError "torch: invalid tensor id (missing value)"
    if h : stored.shape = sh then
      pure (stored.cast h)
    else
      throw <| IO.userError <|
        s!"torch: shape mismatch when reading value (expected {sh}, got "
          ++ s!"{stored.shape})"

/--
Read back the data of port `p` (an index, Boolean or integer output) recorded at node `id`, whose
reference carries `identity?`: the node's data on the CPU tape, and on CUDA the node's buffer read
back at the port (`TensorTransfer.ofPortBuffer`: a Boolean buffer of `1` and `0` as Booleans).
Foreign or stale references, missing ids and a node of another port are rejected.
-/
def getData {α : Type} [Storage α] [TensorTransfer α] (s : Session α) (p : Port) (id : Nat)
    (identity? : Option RefIdentity := none) : IO (p.Carrier α) := do
  RefIdentity.validate s.refOwner s.refGeneration identity? "data reference"
  if s.options.isCUDA then
    let some stored := (← s.cudaTape).getValue? id |
      throw <| IO.userError "torch: invalid data id (missing CUDA value)"
    TensorTransfer.ofPortBuffer (α := α) p stored
  else
    IO.ofExcept <| (Tape.requireData (← s.cpuTape) p id).mapError fun e =>
      IO.userError s!"torch: {e}"

/-- Record an uploaded input as a leaf on the CUDA tape (`input`, `inputBinary64`). -/
private def cudaInputLeaf {α : Type} [Storage α] (s : Session α) {sh : Shape}
    (buffer : LibTorch.SomeBuffer) (name : Option String) (requiresGrad : Bool) :
    IO (TensorRef α sh) := do
  let id ← s.recordCUDAPure fun tape =>
    Tape.leaf (t := tape) (value := buffer) (name := name) (requiresGrad := requiresGrad)
  s.makeTensorRef id

/--
Record an external input tensor as a leaf on the tape.

The session's `gradEnabled` flag gates `requiresGrad`, so inference sessions keep inputs
non-differentiable even when the caller requests gradients. With `constant`, a CUDA leaf's values
go through the device cache of constants (`TensorTransfer.toSomeBuffer` with `constant := true`),
as `Session.const` records them.
-/
def input {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
  (v : Tensor α sh) (name : Option String := none) (requiresGrad : Bool := false)
  (constant : Bool := false) :
  IO (TensorRef α sh) := do
  let requiresGrad := s.gradEnabled && requiresGrad
  if s.options.isCUDA then
    s.cudaInputLeaf (sh := sh) (← TensorTransfer.toSomeBuffer (α := α) (s := sh) v
      (dtype? := s.options.computeDType?) (constant := constant)) name requiresGrad
  else
    let id ← s.recordCPUPure fun tape =>
      Tape.leaf (t := tape) (value := .ofTensor v)
        (name := name) (requiresGrad := requiresGrad)
    s.makeTensorRef id

/-- Record binary64 values as an input leaf of `α`, with the values `input` records for their
conversion (`TensorTransfer.ofFloatTensor`). On CUDA they are uploaded with
`TensorTransfer.toSomeBufferOfBinary64` at the session's compute dtype, which makes no host tensor
of `α` for a scalar with `TensorTransfer.deferredInitial` and no other compute dtype; on the CPU
they are converted and recorded with `input`. -/
def inputBinary64 {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
    (v : Tensor Float sh) (name : Option String := none) (requiresGrad : Bool := false) :
    IO (TensorRef α sh) := do
  if s.options.isCUDA then
    s.cudaInputLeaf (sh := sh) (← TensorTransfer.toSomeBufferOfBinary64 (α := α) (s := sh) v
      (dtype? := s.options.computeDType?)) name (s.gradEnabled && requiresGrad)
  else
    s.input (← TensorTransfer.ofFloatTensor v) name requiresGrad

/-- Record a constant leaf that never receives gradients (`Ops.const`). On CUDA its values go
through the device cache of constants (`TensorTransfer.toSomeBuffer` with `constant := true`,
`LibTorch.Buffer.ofConstantIO`): a constant that is the same tensor as, or has the values of, one
recorded before is not uploaded again, outside replay regions: `input` with `constant`. -/
def const {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
    (v : Tensor α sh) (name : Option String := none) : IO (TensorRef α sh) :=
  s.input v name (requiresGrad := false) (constant := true)

/--
Record the current value of a parameter as a leaf on the tape.

Every call registers a separate leaf, including calls after the parameter changes. A CUDA leaf
holds the mirror observed at that call, so replacing the parameter leaves an earlier leaf valid,
and a CPU leaf holds the host value, synchronized first if it is stale. The registration is kept
when gradients are disabled too, because tape cleanup must spare these shared snapshots.

In a mixed-precision session the leaf is the mirror rounded once to the compute dtype, and its
gradient is in that dtype. `compute := false` records the mirror itself, as an optimizer
update that reads the leaves next to master-format gradients needs. The leaf's value is
`Param.getCUDAValue p (dtype? := if compute then s.options.computeDType? else none)`.

A session with overrides (`Session.operators?`) asks `Overrides.use?` first. A `some` answer is
returned as the result, and nothing else is recorded or registered here.
-/
def use {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
  (p : Param α sh) (compute : Bool := true) : IO (TensorRef α sh) := do
  if let some operators := s.operators? then
    if let some ref ← operators.use? s.toState p compute then
      return ref
  let requiresGrad := s.gradEnabled && p.requiresGrad
  let id ←
    if s.options.isCUDA then
      let buffer ← Param.getCUDAValue p
        (dtype? := if compute then s.options.computeDType? else none)
      s.recordCUDAPure fun tape =>
        tape.addNode
          { name := p.name
            value := buffer
            ownsValue := false
            requiresGrad := requiresGrad
            parents := #[]
            backward := fun _ => .ok #[] }
    else
      Param.syncToHost (α := α) (sh := sh) p
      let v ← Param.getHostValue p
      s.recordCPUPure fun tape =>
        Tape.leaf (t := tape)
          (value := .ofTensor v) (name := p.name) (requiresGrad := requiresGrad)
  s.paramsByLeaf.modify (fun m => m.insert id (SomeParam.ofParam p))
  s.makeTensorRef id

/-- A recorded value kept off the tape, so that a reset of the tape does not drop it: on a CUDA
session a handle of its device buffer released on its own (`LibTorch.Buffer.copy`, which copies no
bytes of a buffer that spans its storage), on the CPU the host tensor. -/
inductive Stored (α : Type) [Storage α] (sh : Shape) where
  /-- A device buffer of shape `sh`. -/
  | device (buffer : LibTorch.SomeBuffer)
  /-- A host tensor. -/
  | host (value : Tensor α sh)

/-- The value recorded at `x`, kept off the tape (`Stored`). -/
def store {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape} (x : TensorRef α sh) : IO (Stored α sh) := do
  if s.options.isCUDA then
    let v ← s.cudaValue x
    pure (.device { shape := v.shape, buffer := LibTorch.Buffer.copy v.buffer })
  else
    pure (.host (← s.getValue x))

/-- Record a value as a node that receives no gradient and is the leaf of no parameter: a device
buffer as it is, a host tensor uploaded at the session's own dtype (also under mixed precision).
The node does not own its value, so a reset of the tape releases nothing a caller still holds. -/
def record {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape} (v : Stored α sh) (name : Option String := none) :
    IO (TensorRef α sh) := do
  let id ←
    if s.options.isCUDA then
      let buffer ← match v with
        | .device buffer => pure buffer
        | .host value => TensorTransfer.toSomeBuffer (α := α) (s := sh) value
      s.recordCUDAPure fun tape =>
        tape.addNode { Tape.Node.leaf buffer name (requiresGrad := false) with ownsValue := false }
    else
      let value ← match v with
        | .host value => pure value
        | .device buffer =>
            let hostValue ← TensorTransfer.ofSomeBuffer (α := α) buffer
            if h : hostValue.shape = sh then pure (hostValue.cast h)
            else throw <| IO.userError "torch: a stored value has another shape"
      s.recordCPUPure fun tape =>
        Tape.leaf (t := tape) (value := .ofTensor value) (name := name) (requiresGrad := false)
  s.makeTensorRef id

/-- Record the current value of a parameter at its own dtype, the master value under mixed
precision, as a node that receives no gradient and is not a leaf of the parameter (`record`). On a
CUDA session it is the parameter's device buffer (`Param.getCUDAValue`), on the CPU its host
value, synchronized first if it is stale. A buffer update reads the state through it. -/
def current {α : Type} [Storage α] [TensorTransfer α]
    (s : Session α) {sh : Shape} (p : Param α sh) : IO (TensorRef α sh) := do
  if s.options.isCUDA then
    s.record (.device (← Param.getCUDAValue p)) p.name
  else
    Param.syncToHost (α := α) (sh := sh) p
    s.record (.host (← Param.getHostValue p)) p.name

end Session

end TorchLean

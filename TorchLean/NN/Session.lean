/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.CPU
public import TorchLean.NN.Session.Config
import Std.Data.TreeMap.Basic
public import TorchLean.NN.TensorTransfer
public import TorchLean.Tensor.Op.Args

/-!
# Eager Session State

The tapes and side tables shared by eager operations (`Session.State`). Parameters own their CUDA
mirrors, and the session owns recorded intermediates. Handle generations separate consecutive
forward passes. A session is this state together with optional overrides
(`Session.Overrides`): operators that the session's owner records itself instead of the default
recording.
-/

public section

namespace TorchLean

/-- The storage of a parameter: its residency cell with its shape, without reading or comparing
tensor elements.

Two registrations share optimizer storage exactly when they share the cell. Equal values and equal
names do not make separately allocated parameters aliases.
-/
structure Param.Cells (α : Type) [Storage α] where
  /-- Shape of the parameter. -/
  shape : Shape
  /-- The `Param.residency` cell of the parameter. -/
  residency : IO.Ref (Param.Residency α shape)

/-- The storage of a parameter. -/
def Param.cells {α : Type} [Storage α] {s : Shape} (p : Param α s) : Param.Cells α :=
  ⟨s, p.residency⟩

/-- The storage of a parameter of runtime shape. -/
def SomeParam.cells {α : Type} [Storage α] (p : SomeParam α) : Param.Cells α := p.param.cells

/-- Compare storage identity using Lean's safe stateful reference operation. -/
def Param.Cells.ptrEq {α : Type} [Storage α] (left right : Cells α) : IO Bool := do
  if h : left.shape = right.shape then
    left.residency.ptrEq (h.symm ▸ right.residency)
  else
    pure false

private structure Param.StorageKey where
  shape : Shape
  residency : USize
  deriving Ord

/--
The key of a storage: its shape and the address of its residency cell, never tensor data or CUDA
allocations. `Param.Cells.canonicalIndices` retains each representative, so its cell cannot be
freed and its address reused while its key is present. Keys are local to one grouping operation.
-/
private unsafe def Param.Storage.addressKey {α : Type} [Storage α]
    (storage : Cells α) : IO StorageKey :=
  pure ⟨storage.shape, ptrAddrUnsafe storage.residency⟩

/--
A partition hint, not an identity decision: compiled code runs `addressKey`, which reads the
live address of the residency cell. The logic has no model of addresses, so the key is opaque,
and `canonicalIndices` checks every candidate in a bucket with `Cells.ptrEq`.
-/
@[implemented_by addressKey]
private opaque Param.Storage.key {α : Type} [Storage α]
    (storage : Cells α) : IO StorageKey

/--
Map each present storage to the index of its first occurrence, with `none` at absent slots.

A balanced tree of full-width reference keys avoids pairwise searches among independent storages,
and reference equality decides even when keys collide. Representatives keep their cells alive
until the operation ends. Neither keys nor references are cached between calls, so a different
parameter list or recording can change its alias layout with no cache to invalidate.
-/
def Param.Cells.canonicalIndices {α : Type} [Storage α]
    (storages : Array (Option (Cells α))) : IO (Array (Option Nat)) := do
  let mut representatives :
      Std.TreeMap StorageKey (Array (Nat × Cells α)) := ∅
  let mut slots : Array (Option Nat) := Array.emptyWithCapacity storages.size
  for storage? in storages do
    let index := slots.size
    match storage? with
    | none => slots := slots.push none
    | some storage =>
        let key ← Storage.key storage
        let bucket := (representatives.get? key).getD #[]
        let mut canonical := index
        for (earlier, previous) in bucket do
          if ← storage.ptrEq previous then
            canonical := earlier
            break
        if canonical == index then
          representatives := representatives.insert key (bucket.push (index, storage))
        slots := slots.push (some canonical)
  pure slots

/--
The tape a session records on. Its values follow the session's device: shape-erased tensors on the
CPU, device buffers on CUDA. A session has exactly one, made empty for `options.device` when the
session opens and again at every reset.
-/
inductive Session.DeviceTape (α : Type) [Storage α] where
  /-- The tape of a CPU session. -/
  | cpu (tape : Tape (SomeTensor α))
  /-- The tape of a CUDA session. -/
  | cuda (tape : Tape LibTorch.SomeBuffer)

namespace Session.DeviceTape

/-- An empty tape for a session on `device`. -/
def empty {α : Type} [Storage α] (device : Backend.Device) : DeviceTape α :=
  if device == .cuda then .cuda Tape.empty else .cpu Tape.empty

/-- Number of recorded nodes. -/
def size {α : Type} [Storage α] : DeviceTape α → Nat
  | .cpu tape => tape.size
  | .cuda tape => tape.size

end Session.DeviceTape

/-- A buffer update of a forward (`Ops.updateBuffers?`, such as BatchNorm's running statistics),
reified as a value so that a session can hand it to its sink (`Session.State.bufferSink`)
instead of running it. -/
structure Session.BufferUpdate (α : Type) [Storage α] where
  /-- The storage of each value the update reads, by position, and `none` for a value that is not
  a parameter. -/
  storages : List (Option (Param.Cells α))
  /-- Compute the update and write its results. `read i` supplies the input at position `i`;
  `none` means "use the default": the value the forward recorded for a non-parameter input, and
  the parameter's current value (read when `run` runs) for a parameter. `write i v` receives the
  new value of each position whose role is a buffer (`StateRole.buffer`), which are exactly the
  positions the session would have written itself. -/
  run : (read : Nat → IO (Option (SomeTensor α))) →
    (write : Nat → SomeTensor α → IO Unit) → IO Unit

namespace Session

/-- A kernel that the selection of a session with options `config` accepted for the operators of
the wire record `wire` at `gradEnabled`: `config.planOp` accepts `kernel` for every operator of
that record, and its capsule passes the eager check for `wire` on the session's device. -/
structure Selection (config : Config) where
  /-- The wire record of the operators. -/
  wire : Op.Wire
  /-- Whether the selection asked for gradients. -/
  gradEnabled : Bool
  /-- The accepted kernel. -/
  kernel : Backend.AcceptedKernel
  /-- `config.planOp` accepts `kernel` for every operator of the record. -/
  planOp_eq_ok : ∀ {ins outs : List Port} (op : Op ins outs), Op.encode ⟨ins, outs, op⟩ = wire →
    config.planOp op gradEnabled = .ok kernel
  /-- The capsule names the record and the session's device. -/
  validateEagerRequest_eq_ok : kernel.capsule.validateEagerRequest wire config.device = .ok ()

/-- The selections of operators, each under its wire record and `gradEnabled`. -/
abbrev Selections (config : Config) : Type :=
  Std.DHashMap (Op.Wire × Bool) fun key =>
    {e : Selection config // e.wire = key.1 ∧ e.gradEnabled = key.2}

/-- The number of selections a session keeps (`Session.State.selections`). A selection planned
while that many are kept replaces them all (`Session.Selection.keep`), and their operators are
planned again when they are next selected. -/
@[expose] def Selection.capacity : Nat := 1024

end Session

/--
The tape and side tables of eager execution.

`paramsByLeaf` links parameter leaves to their persistent storage. A reset drops the recording and
advances `refGeneration`, but keeps the owner id, random counter, and backend selections.
-/
structure Session.State (α : Type) [Storage α] where
  /-- Session options controlling backend/device/kernel behavior. -/
  options : Session.Config
  /--
  Whether newly recorded leaves track gradients. Inference sessions set this to `false`: forward
  values are materialized so they can be read back, but parameter and input leaves are recorded
  with `requiresGrad = false`, and backend planning asks for no VJP.
  -/
  gradEnabled : Bool := true
  /-- The session's tape, on the device `options` selects. -/
  tape : IO.Ref (Session.DeviceTape α)
  /-- Map from tape leaf ids to parameter objects, including frozen snapshot owners. A parameter's
  storage identity is its residency cell (`SomeParam.cells`), never a tensor snapshot. -/
  paramsByLeaf : IO.Ref (Std.HashMap Nat (SomeParam α))
  /-- The session's random counter. Outside a training sample, every seeded random tensor takes
  the counter as its key and advances it by one (`Session.advanceRandomKey`). A training step
  advances it once and uses the value it had as the base of the step's sample streams
  (`ScalarTrainer.beginStep`, `Random.streamOf`); the random tensors of a sample advance
  `randomStream`, not the counter. Optimizer and run checkpoints store this counter. -/
  rngCounter : IO.Ref Nat
  /-- While a training sample is recorded, the random stream it draws from and the number of
  random tensors drawn from it so far. Keys then depend on the sample's stream, not on the number
  of random tensors the session drew before it (`Session.advanceRandomKey`). -/
  randomStream : IO.Ref (Option (Nat × Nat))
  /-- Whether a forward recorded on this session has updated buffers (`Ops.updateBuffers?`), as
  BatchNorm's running statistics do. Such a forward is not replayed (`replayed`). -/
  bufferUpdated : IO.Ref Bool
  /-- Whether the native calls being recorded run in a replay region (`LibTorch.Replay`), whose
  recording may be discarded and run again. A buffer update then stops the recording before it
  changes anything (`Session.noteBufferUpdate`). -/
  replayed : IO.Ref Bool
  /-- Where a forward's buffer update goes while it is set: the update is handed to this action
  as a `Session.BufferUpdate` and is not run. Whoever set the sink runs the update when and where
  it chooses, for example after the step or on other parameters. `none`, the default, runs every
  update during its forward. -/
  bufferSink : IO.Ref (Option (Session.BufferUpdate α → IO Unit))
  /-- While it is set, the reverse sweep of `Session.paramGradsCUDA` runs this action with the id
  of each node just before the node's pullback, in decreasing id order
  (`LibTorch.Tape.backwardSparse`). Whoever set it can trace or time a sweep, stop it by
  failing, or make it wait for other work. `none`, the default, runs nothing. -/
  sweepVisitor : IO.Ref (Option (Nat → IO Unit))
  /-- The first accepted selection of each capsule name in this session, in selection order. -/
  selectedBackends : IO.Ref (Array Backend.AcceptedKernel)
  /-- The selections of the operators this session has selected for (`Session.selectedCapsule`),
  at most `Session.Selection.capacity` of them: an operator is planned at the first selection of
  its record and `gradEnabled`, and again after the kept selections were dropped. -/
  selections : IO.Ref (Session.Selections options)
  /-- Process-unique owner id for session references. -/
  refOwner : Nat
  /-- Current recording generation for session references. -/
  refGeneration : IO.Ref Nat

/--
Operators the owner of a session records itself. `Session.use` and `Session.apply` ask them first,
with the session's state; `none` from either means that the session records as usual. Both get
the state and not the session, so what they record through `State.toSession` is recorded as usual
and they are not asked again.

`Session.detach` and `Session.getValue` do not ask `apply?`. They ask `node?` to resolve the
reference they read, so an owner that hands out references that are not tape nodes maps them to
tape nodes there. `Session.applyRandom`, `Session.input` and `Session.const` consult no override.
-/
structure Session.Overrides (α : Type) [Storage α] where
  /-- Asked first by `Session.use`. `some ref` means the owner recorded the parameter itself (one
  leaf, or several leaves and a node that joins them) and `ref` refers to the result. The owner
  must register the leaves an optimizer is to update, as `Session.use` on the plain session does.
  A CUDA leaf the owner records itself (`Tape.addNode`) should hold the value `Session.use` would
  record, which in a mixed-precision session is the mirror rounded to the compute dtype:
  `Param.getCUDAValue p (dtype? := if compute then s.options.computeDType? else none)` for the
  state `s`. -/
  use? : {sh : Shape} → [TensorTransfer α] → Session.State α → Param α sh → (compute : Bool) →
    IO (Option (TensorRef α sh)) := fun _ _ _ => pure none
  /-- Asked first by `Session.apply`, once the references of `args` are validated, with the node
  label and the operator. `some outs` means the owner recorded the operator itself and `outs` are
  its outputs (`Port.Outs`): with nodes of its own (`Session.recordCUDA`, `Tape.addNode`), or with
  `Session.apply` on the plain session and other arguments. The owner takes the operator apart with
  one `match op, args with`, whose patterns fix the ports and so the types of `args` and of the
  outputs; in a `do` block that match is `match (dependent := true) op, args with`, since a `match`
  of `do` is not dependent by default. -/
  apply? : {ins outs : List Port} → [Context α] → [Op.Capabilities α] → [TensorTransfer α] →
    Session.State α → String → Op ins outs → Port.Args (TensorRef α) (Tensor α ·) ins →
    IO (Option (Port.Outs (TensorRef α) outs)) :=
    fun _ _ _ _ => pure none
  /-- Asked by `Session.detach` and `Session.getValue` (and so also by a buffer update) to resolve
  the reference they read. `some node` is a reference to a tape node holding the same value: an
  owner whose `use?` or `apply?` hands out references that are not tape nodes resolves them here.
  `none` uses the reference unchanged. -/
  node? : {sh : Shape} → [TensorTransfer α] → Session.State α → TensorRef α sh →
    IO (Option (TensorRef α sh)) := fun _ _ => pure none

/-- An eager session: its tape and side tables (`Session.State`) and, optionally, the overrides
for the operators its owner records itself. -/
structure Session (α : Type) [Storage α] extends Session.State α where
  /-- The operators the session's owner records itself; `none`, the default, records every
  parameter and operator as usual. -/
  operators? : Option (Session.Overrides α) := none

/-- The session on this state without overrides, which records every parameter and operator as
usual. An operator of `Session.Overrides` records through it. Its references are valid for every
session built on the same state. -/
def Session.State.toSession {α : Type} [Storage α] (state : Session.State α) : Session α :=
  { toState := state }

/-- Resolve `x` to a reference of a tape node: the result of the owner's `Overrides.node?` when
the session has overrides and it returns `some`, else `x` itself. -/
def Session.node {α : Type} [Storage α] [TensorTransfer α] (s : Session α) {sh : Shape}
    (x : TensorRef α sh) : IO (TensorRef α sh) :=
  match s.operators? with
  | none => pure x
  | some operators => do pure ((← operators.node? s.toState x).getD x)

namespace Session

/--
Pair the result of a tape constructor with the tape to store afterwards.

On success this is the extended tape. Tape constructors fail before they append, so on failure
it is the tape the constructor started from. Call it inside the lambda passed to `recordCPU` or
`recordCUDA`, as `fun t0 => keepTapeOnError t0 (Tape.apply t0 ...)`. There the constructor is
inlined next to the match, the compiler sees that the failure branches are the only other uses of
`t0`, and the final `Array.push` in `addNode` updates the node array in place.
-/
@[inline] def keepTapeOnError {τ β : Type} (t : τ)
    (result : Except String (τ × β)) : τ × Except String β :=
  match result with
  | .ok (t', b) => (t', .ok b)
  | .error e => (t, .error e)

/-- A forward is about to update buffers (`Ops.updateBuffers?`): the session remembers it
(`bufferUpdated`), and inside a replay region (`replayed`) the update fails before it reads or
writes anything, so a recording that may run again has made no buffer update. The trainer then
records the step again without a region (`ScalarTrainer.step`). -/
def noteBufferUpdate {α : Type} [Storage α] (s : Session α) : IO Unit := do
  s.bufferUpdated.set true
  if ← s.replayed.get then
    throw <| IO.userError "torch: a buffer update in a replayed step; the step runs again as usual"

/-- The session's tape, when the session runs on the CPU. -/
def cpuTape {α : Type} [Storage α] (s : Session α) :
    IO (Tape (SomeTensor α)) := do
  match ← s.tape.get with
  | .cpu tape => pure tape
  | .cuda _ => throw <| IO.userError "torch: this session records on CUDA, not on the CPU"

/-- The session's tape, when the session runs on CUDA. -/
def cudaTape {α : Type} [Storage α] (s : Session α) :
    IO (Tape LibTorch.SomeBuffer) := do
  match ← s.tape.get with
  | .cuda tape => pure tape
  | .cpu _ => throw <| IO.userError "torch: this session records on the CPU, not on CUDA"

/-- Replace the tape of a CUDA session. -/
def setCUDATape {α : Type} [Storage α] (s : Session α)
    (tape : Tape LibTorch.SomeBuffer) : IO Unit :=
  s.tape.set (.cuda tape)

/--
Run a CPU tape step on the session tape and return its result, such as the new node id.

The tape leaves the reference while `op` runs, and `op` returns the tape to store back together
with the result (see `keepTapeOnError`). The tape is not used after `op`, so it stays unshared even
when this function is not inlined, which happens when the calling IO action is passed around as a
value, as in the backend dispatch.
-/
@[inline] def recordCPU {α β : Type} [Storage α] (s : Session α)
    (op : Tape (SomeTensor α) → Tape (SomeTensor α) × Except String β) : IO β := do
  let result ← s.tape.modifyGet fun
    | .cpu t =>
        let (t', result) := op t
        (result, .cpu t')
    | .cuda t => (.error "torch: this session records on CUDA, not on the CPU", .cuda t)
  IO.ofExcept result

/-- `recordCPU` for constructors that cannot fail, such as leaves. -/
@[inline] def recordCPUPure {α : Type} [Storage α] (s : Session α)
    (op : Tape (SomeTensor α) → Tape (SomeTensor α)
        × Nat) : IO Nat :=
  s.recordCPU fun t =>
    let (t', id) := op t
    (t', .ok id)

/-- `recordCPU` for the tape of a CUDA session. -/
@[inline] def recordCUDA {α : Type} [Storage α] (s : Session α)
    (op : Tape LibTorch.SomeBuffer
        → Tape LibTorch.SomeBuffer × Except String Nat) :
    IO Nat := do
  let result ← s.tape.modifyGet fun
    | .cuda t =>
        let (t', result) := op t
        (result, .cuda t')
    | .cpu t => (.error "torch: this session records on the CPU, not on CUDA", .cpu t)
  IO.ofExcept result

/-- `recordCPUPure` for the tape of a CUDA session. -/
@[inline] def recordCUDAPure {α : Type} [Storage α] (s : Session α)
    (op : Tape LibTorch.SomeBuffer
        → Tape LibTorch.SomeBuffer × Nat) : IO Nat :=
  s.recordCUDA fun t =>
    let (t', id) := op t
    (t', .ok id)

end Session


end TorchLean

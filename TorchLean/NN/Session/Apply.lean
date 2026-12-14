/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Tape.Apply
public import TorchLean.Tensor.Op.Args
public import TorchLean.NN.Session.Backend
public import TorchLean.NN.Session.Recording
public import TorchLean.NN.Session.Random

/-!
# Recording a registered operator in an eager session

`Session.apply` records one registered operator on the session's tape: on the CPU tape with
`Tape.apply` and the operator's rule in `Op.rule?`, on the CUDA tape with `LibTorch.Tape.apply` and
the operator's entry in `LibTorch.OpKernel.ofOp`. It returns every output of the operator
(`Session.Outs`): a reference to the node of its value output and to the node of each index,
Boolean or integer output the tape holds (`Session.outputs`), host data where the CUDA tape has no
device form. Its arguments (`Session.Args`) take a reference or host data at every frozen and data
port, so a Boolean output reaches a later operator as a tape position. The session's device chose
the tape when the session was created. The session's profile selects the backend capsule of the
operator, and the capsule must name the provider and device of that tape. `atomic` records several
operators as one operation. `detach` records `Op.detach`, a reference that receives no gradient, on
either tape without a capsule selection.

PyTorch comparison: this is the standard eager autograd mechanism (a dynamic tape of ops).
-/

@[expose] public section

namespace TorchLean

namespace Session

namespace Args

variable {α : Type} [Storage α]

/-- The identity of the reference at one port, if it holds one: the reference of a value or
detached port, and a recorded node at a frozen, index, Boolean or integer port. -/
def identityAt : (p : Port) → Port.Slot (TensorRef α) (Port.FrozenArg (TensorRef α) (Tensor α ·))
    (TensorRef α) (fun β _ s => Port.FrozenArg (TensorRef β) (Tensor β ·) s) p →
      Option (Option RefIdentity)
  | ⟨.value, _⟩, x | ⟨.detached, _⟩, x => some x.identity?
  | ⟨.frozen, _⟩, x => Port.FrozenArg.ref? (·.identity?) x
  | ⟨.index _, _⟩, x | ⟨.bool, _⟩, x | ⟨.integer _ _, _⟩, x =>
      Port.FrozenArg.ref? (·.identity?) x

/-- The identities of the references, in port order: the tensor references and the recorded nodes
read at frozen, index, Boolean and integer ports. -/
def identities (ps : List Port) (args : Session.Args α ps) : Array (Option RefIdentity) :=
  ((List.TProd.toList identityAt ps args).filterMap id).toArray

/-- The parents on the CPU tape: the node id of every reference. -/
def cpu (ps : List Port) (args : Session.Args α ps) : Tape.Args (Tensor α ·) ps :=
  List.TProd.map (Port.Slot.map (value' := fun _ => Nat)
    (frozen' := Port.FrozenArg (fun _ => Nat) (Tensor α ·)) (detached' := fun _ => Nat)
    (data' := fun β _ s => Port.FrozenArg (fun _ => Nat) (Tensor β ·) s)
    (fun x => x.id) (fun x => x.mapRef (·.id)) (fun x => x.id) (fun x => x.mapRef (·.id))) ps args

/-- The parents on the CUDA tape: the node id of every reference, and the host frozen tensors read
as host `Float` in port order (`TensorTransfer.readFloatTensor`). A recorded node stays on the
device. -/
def cuda [TensorTransfer α] (ps : List Port) (args : Session.Args α ps) :
    IO (Tape.Args (Tensor Float ·) ps) :=
  List.TProd.mapM
    (Port.Slot.mapM (value' := fun _ => Nat)
      (frozen' := Port.FrozenArg (fun _ => Nat) (Tensor Float ·)) (detached' := fun _ => Nat)
      (data' := fun β _ s => Port.FrozenArg (fun _ => Nat) (Tensor β ·) s) (fun x => pure x.id)
      (fun x => match x with
        | .data x => .data <$> TensorTransfer.readFloatTensor x
        | .ref x => pure (.ref x.id))
      (fun x => pure x.id) (fun x => pure (x.mapRef (·.id)))) ps args

end Args

/-- Record the registered operator `op` on the session's CPU tape with `Tape.apply` under the
node name `name`, and return its outputs: the id of the node of its value output and the ids of
the data nodes of the others. A failure leaves the tape unchanged. It runs `Tape.applyKeep`, which
checks before it appends, so the tape is extended in place. -/
def recordApply {α : Type} [Storage α] [Context α] [Op.Capabilities α]
    (s : Session α) {ins outs : List Port} (name : String) (op : Op ins outs)
    (args : Tape.Args (Tensor α ·) ins) : IO (Tape.Outs outs) :=
  s.recordCPU fun t => Tape.applyKeep t name op args

/-- `recordCUDA` for a recording in `IO` that returns the tape it records on. The tape leaves the
session's reference while `record` runs, so a recording that keeps no second reference appends in
place. The returned tape is stored back and a failure in the result is rethrown. `record` must not
throw, because the session would be left holding the empty tape put in its place. -/
def recordCUDAIO {α β : Type} [Storage α] (s : Session α)
    (record : Tape LibTorch.SomeBuffer → IO (Tape LibTorch.SomeBuffer × Result β)) : IO β := do
  let taken ← s.tape.modifyGet fun
    | .cuda t => (some t, .cuda Tape.empty)
    | other => (none, other)
  let some tape := taken |
    throw <| IO.userError "torch: this session records on the CPU, not on CUDA"
  let (tape, result) ← record tape
  s.setCUDATape tape
  IO.ofExcept result

/-- Whether the selected `capsule` for the operator named `tag` runs on the CUDA tape (`true`, a
LibTorch or generated CUDA capsule) or on the reference CPU rules (`false`). A capsule of any other
provider or device has no handler linked in this build, and the error lists those that are. -/
def runsOnCUDA (tag : String) (capsule : Backend.KernelCapsule) : Except String Bool :=
  if capsule.provider == .reference && capsule.device == .cpu then pure false
  else if (capsule.provider == .libTorch || capsule.provider == .torchLean) &&
      capsule.device == .cuda then pure true
  else throw <|
    s!"torch: `{tag}` selected capsule `{capsule.name}` " ++
      s!"({reprStr capsule.provider}/{capsule.device.cliName}), but no matching executable " ++
      s!"handler is linked; available handlers: " ++
      s!"TorchLean reference CPU ({reprStr Backend.Provider.reference}/" ++
      s!"{Backend.Device.cpu.cliName}), " ++
      s!"LibTorch CUDA executor ({reprStr Backend.Provider.libTorch}/" ++
      s!"{Backend.Device.cuda.cliName}), " ++
      s!"generated CUDA kernels ({reprStr Backend.Provider.torchLean}/" ++
      s!"{Backend.Device.cuda.cliName})"

/-- The CUDA entry of `op` for its selected `capsule`: `LibTorch.OpKernel.generated op` for a
generated capsule (provider `torchLean`) and `LibTorch.OpKernel.ofOp op` otherwise. It fails when
the session records on the CPU, when `α` is stored on the GPU as packed words of a configured
binary format (`TensorTransfer.devicePlan?` is `.encoded`) that the entry does not support, or
when `op` has no entry or its entry has no capsule. It also fails when the entry's own capsule
does not implement the selected one (`isImplementationOf`). The format is read from `α`, not from
the tape, so the first recording on an empty tape is rejected too. -/
def cudaEntry {α : Type} [Storage α] [TensorTransfer α] (s : Session α) {ins outs : List Port}
    (capsule : Backend.KernelCapsule) (op : Op ins outs) :
    IO (LibTorch.OpKernel ins outs) := do
  let tag := op.tag
  discard s.cudaTape
  let configured := match TensorTransfer.devicePlan? α with
    | some (.encoded ..) => true
    | _ => false
  let entry :=
    if capsule.provider == .torchLean then LibTorch.OpKernel.generated op
    else LibTorch.OpKernel.ofOp op
  if configured && !entry.any (·.configuredFormats) then
    throw <| IO.userError
      s!"autograd: configured GPU arithmetic does not support `{tag}`; use CPU"
  let some kernel := entry |
    throw <| IO.userError s!"torch: cuda: `{tag}` is unsupported by LibTorch"
  let some contract := kernel.contract? |
    throw <| IO.userError s!"torch: cuda: the entry of `{tag}` has no capsule to select"
  let own := contract.capsule capsule.provider .cuda op
  unless own.isImplementationOf capsule do
    throw <| IO.userError <|
      s!"torch: invalid executable backend binding: entry `{own.name}` " ++
        s!"implements `{own.op.tag}`, but capsule `{capsule.name}` implements `{capsule.op.tag}`"
  pure kernel

/-- The outputs `ids` of a recording as outputs of the session: a reference to the node of each
value output and of each index, Boolean or integer output the tape holds, stamped with the
session's current owner and generation, and the host data of a data output the tape returned as
host data. -/
def outputs {α : Type} [Storage α] (s : Session α) (ps : List Port)
    (ids : Tape.Outs ps) : IO (Session.Outs α ps) := do
  let identity ← s.refIdentity
  pure (Port.Outs.map (fun id => { id, identity? := some identity })
    (·.mapRef fun id => { id, identity? := some identity }) ps ids)

/-- Record `op` under its selected `capsule` after `checks`, which run once the implementation is
known and before anything is recorded: the CUDA entry after `cudaEntry`'s checks, or the operator's
rule on the CPU tape. We state the two programs in
`Session.recordSelected_of_cuda` and
`Session.recordSelected_of_reference_cpu`. -/
def recordSelected {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]
    (s : Session α) {ins outs : List Port} (name : String) (capsule : Backend.KernelCapsule)
    (op : Op ins outs) (args : Session.Args α ins) (checks : IO Unit) :
    IO (Session.Outs α outs) := do
  let ids ←
    if ← IO.ofExcept (runsOnCUDA op.tag capsule) then do
      let kernel ← s.cudaEntry capsule op
      checks
      let parents ← Args.cuda ins args
      s.recordCUDAIO fun tape => kernel.record tape name (TensorTransfer.dtype (α := α)) parents
    else do
      checks
      s.recordApply name op (Args.cpu ins args)
  s.outputs outs ids

/-- Record the registered operator `op` under the node label `name` and return its outputs
(`Session.outputs`): a reference to the node of its value output, stamped with the session's
current owner and generation, and the tensors of the others. The references are validated first.
A session with overrides (`Session.operators?`) then asks `Overrides.apply?`, and a `some` answer
is returned as the result. Otherwise the session's profile selects the capsule of `op`. A reference
CPU capsule records `Tape.apply` on the CPU tape, with the operator's rule. A LibTorch CUDA capsule
records the operator's entry on the CUDA tape after `cudaEntry`'s checks. On a maintained profile,
with no operators, `Session.apply_of_cpu` and `Session.apply_of_cuda` state the program on the CPU
and on CUDA. A capsule of another provider or device is rejected (`runsOnCUDA`). A failure of the
session's own recording leaves the tape unchanged. -/
def apply {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]
    (s : Session α) {ins outs : List Port} (name : String) (op : Op ins outs)
    (args : Session.Args α ins) : IO (Session.Outs α outs) := do
  s.validateRefIdentities (Args.identities ins args)
  let own : IO (Session.Outs α outs) := do
    let capsule ← s.selectedCapsule op
    s.recordSelected name capsule op args (pure ())
  match s.operators? with
  | none => own
  | some operators => do
    match ← operators.apply? s.toState name op args with
    | some ys => pure ys
    | none => own

/-- `apply` for the random operator `operator key`, where `key` is the session's next key for
`seed` (`peekRandomKey`: from the sample's stream while one is set, otherwise from the session's
counter). The selection and the checks before recording see that key, and `advanceRandomKey` takes
it only once they pass. A rejected reference, selection or implementation takes no key. A failure
after those checks, in argument conversion or in the recording, has already taken it. -/
def applyRandom {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]
    (s : Session α) {ins outs : List Port} (name : String) (operator : UInt64 → Op ins outs)
    (seed : Nat) (args : Session.Args α ins) :
    IO (Session.Outs α outs) := do
  s.validateRefIdentities (Args.identities ins args)
  let op := operator (← s.peekRandomKey seed)
  if s.options.isCUDA then
    -- A CUDA session over a CPU tape is rejected before the selection.
    let _ ← s.cudaTape
  let capsule ← s.selectedCapsule op
  s.recordSelected name capsule op args s.advanceRandomKey

/--
Keep the primal value and record a reference that receives no gradient.

The node is `Op.detach`, recorded without a capsule selection and labeled `name`, or `detach` when
`name` is `none`. On the CPU tape it runs the rule in `Op.rule?`, whose forward `Tensor.detach` also
clears the differentiation metadata of carriers that have it. On CUDA it runs the entry in
`LibTorch.OpKernel.ofOp`, which borrows the stored buffer. In a session with overrides, `x` is
first resolved to a tape node with `Overrides.node?`.
-/
def detach {α : Type} [Storage α] [Context α] [Op.Capabilities α] [TensorTransfer α]
    (s : Session α) {sh : Shape}
    (x : TensorRef α sh) (name : Option String := none) : IO (TensorRef α sh) := do
  s.validateTensorRef x
  let x ← s.node x
  if s.options.isCUDA then
    let some stored := (← s.cudaTape).getValue? x.id |
      throw <| IO.userError "torch: detach: invalid tensor id (missing CUDA value)"
    unless stored.shape = sh do
      throw <| IO.userError <|
        s!"torch: detach: shape mismatch (expected {sh}, got {stored.shape})"
    let (id, ()) ← s.recordCUDAIO fun tape =>
      LibTorch.Tape.apply tape (name.getD "detach") (.detach (s := sh)) (x.id, ())
        (TensorTransfer.dtype (α := α))
    s.makeTensorRef id
  else
    let (id, ()) ← s.recordApply (name.getD "detach") (.detach (s := sh)) (x.id, ())
    s.makeTensorRef id

/-- Run `program`, several recordings on the session's tape, as one operation. When it throws, the
tape is cut back to the nodes it had at the start (`DeviceTape.truncate`) and the exception
rethrown, so the program keeps all of its nodes or none. Only the node count is kept meanwhile, not
the tape, so the recordings inside extend the tape in place. Only the append-only tape rolls back:
selections and their reports, random keys, parameters, reference generations and released buffers
keep what `program` did to them, so `program` should only record. A tape left with fewer nodes
than at the start, which a recording that throws inside `recordCUDAIO` leaves (the empty tape put
in its place while it ran), cannot be restored from the count: that is an error of its own, which
says to reset the session's tape, with the program's error after it. -/
def atomic {α β : Type} [Storage α] (s : Session α) (program : IO β) : IO β := do
  let start := (← s.tape.get).size
  try program
  catch error =>
    let kept ← s.tape.modifyGet fun tape =>
      if tape.size < start then (false, tape) else (true, tape.truncate start)
    unless kept do
      throw <| IO.userError s!"torch: a failed transaction left the tape with fewer nodes than \
        its {start}, which cannot be restored: reset the session's tape (Session.resetTape) before \
        recording again: {error}"
    throw error

end Session

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.NN.IR.Eval
public import TorchLean.NN.LibTorch.Kernel
public import TorchLean.NN.LibTorch.Transfer

/-!
# Resident execution of IR graphs

`TorchLean.IR.Graph.runBuffers` runs a graph of registered operators (`TorchLean.IR.Graph`) over a
scalar type `α` on resident buffers stored as the CUDA tape stores `α`
(`TensorTransfer.devicePlan?`): native buffers of its dtype, or the packed words of its configured
binary format. Each operator node runs its operator's entry in `LibTorch.OpKernel.ofOp`, the
implementation the CUDA tape records with, on a tape of its own whose leaves are the node's inputs
held in buffers, and the tape is dropped afterwards. A value or detached input is a buffer, and a
frozen, index, Boolean or integer input is a buffer or host data (`IR.Resident`): a value read at a
frozen port stays a buffer, a Boolean output of a comparison stays the buffer of `1` and `0` its
entry wrote, and a frozen constant is the host `Float` the CUDA tape passes
(`TensorTransfer.readFloatTensor`). So index tensors and masks flow between nodes, masks on the
device, and every output of a node is kept. A custom operation
runs its checked program, compiled by the runtime compiler (NVRTC, or hipRTC in a ROCm build), an
input node reads its supplied value and a constant node places its payload constant at its port.

Before any node is launched, the graph passes `Graph.check`, `α` has a device plan, the runner
requires a native CUDA runtime, and every node is checked. Each input is found, accepted by its
node's port and, in a buffer, of the port's length and stored in the plan's format. Each constant is
read at its port. Each custom program is found and in the plan's format, has one reference per input
shape and has its CUDA source generated. Each other operator has an entry, one that runs configured
formats when the plan stores packed words, and each buffered output shape fits the `UInt32` ABI. An
entry's own recording checks (folded sizes, spatial ranks, the dtypes it runs) and runtime
compilation run when the node runs, after earlier nodes. Every buffer a node returns has its port's
length and the plan's format, checked before later nodes read it.

Softmax runs the tape's entry: the axis moved to the last place, the row maximum subtracted, the
exponentials summed and divided. Like the other pure native primitives, it aborts on a native
exception (the convolution's forward and the uploads of running statistics return their native
failures as errors). Matrix products run the tape's program of broadcasts, views and one batched
product.

The runner is forward only. It keeps no differentiation tape of the graph, runs no backward pass
and derives no VJP for a custom operation, and no theorem here covers native execution. Buffers
and their view aliases are reference counted, and the runner releases no borrowed input or view
alias by hand.
-/

public section

/-! ## Graphs of registered operators -/

namespace TorchLean.IR

open LibTorch

/-- A value of the resident runner at port `p`, as the CUDA entries take it: a device buffer at a
value or detached port, and a device buffer or host data (`Port.FrozenArg`) at a frozen, index,
Boolean or integer port. -/
abbrev Resident.Carrier : Port → Type :=
  Port.Slot (fun _ => Buffer) (Port.FrozenArg (fun _ => Buffer) (Tensor Float ·)) (fun _ => Buffer)
    fun β _ s => Port.FrozenArg (fun _ => Buffer) (Tensor β ·) s

/-- A value of the resident runner with its port. -/
abbrev Resident := Σ p : Port, Resident.Carrier p

/-- Whether the values of port `p` live in device buffers. -/
private def Resident.buffered (p : Port) : Bool :=
  match p.kind with
  | .value | .detached => true
  | _ => false

/-- The buffers of `plan` in a message. -/
private def Resident.describe {α : Type} : BufferPlan α → String
  | .native dtype => s!"a {(dtype.precision?.map toString).getD "native"} buffer"
  | .encoded .. => "the configured words of the graph's format"

/-- A value's buffer checked against its port and the graph's plan: its length is the port shape's
size and fits the `UInt32` ABI, and it is stored in the plan's format. `what` names the value in
the message, and host values need no check. -/
private def Resident.checkBuffer {α : Type} (plan : BufferPlan α) (what : String) :
    Resident → Except String Unit
  | ⟨⟨.value, s⟩, buf⟩ | ⟨⟨.detached, s⟩, buf⟩ => do
      discard <| (SomeBuffer.validate { shape := s, buffer := buf }).mapError fun message =>
          s!"{what}: {message}"
      unless Buffer.storedFormat buf == ({ dtype := plan.dtype, encoding := plan.format? } :
          BufferFormat) do
        throw s!"{what} must be {describe plan}"
  | _ => pure ()

/-- Value `v` read at port `p`, as `Port.read` reads an operator's input: the same port, or a value
buffer where a detached or frozen port of its shape is expected, kept on the device. -/
private def Resident.read :
    (p : Port) → Resident → IO (Resident.Carrier p)
  | ⟨.frozen, s⟩, ⟨⟨.value, t⟩, buf⟩ => do
      unless t = s do throw (IO.userError s!"IR native: a value of shape {t} where {s} is expected")
      pure (.ref buf)
  | ⟨.detached, s⟩, ⟨⟨.value, t⟩, buf⟩ =>
      if t = s then pure buf
      else throw (IO.userError s!"IR native: a value of shape {t} where {s} is expected")
  | p, ⟨q, x⟩ =>
      if h : q = p then pure (h ▸ x)
      else throw (IO.userError s!"IR native: a value at port {repr q} where {repr p} is expected")

/-- A payload constant at port `p` as a resident value: uploaded as the CUDA tape stores `α` at a
value or detached port, host `Float` data as the CUDA tape passes it at a frozen port, host data at
an index, Boolean or integer port. -/
private def Resident.place {α : Type} [Storage α] [TensorTransfer α] :
    (p : Port) → p.Carrier α → IO (Resident.Carrier p)
  | ⟨.value, _⟩, x | ⟨.detached, _⟩, x => do pure (← TensorTransfer.toSomeBuffer x).buffer
  | ⟨.frozen, _⟩, x => .data <$> TensorTransfer.readFloatTensor x
  | ⟨.index _, _⟩, x | ⟨.bool, _⟩, x | ⟨.integer _ _, _⟩, x => pure (.data x)

/-- The value at reference `r` among the outputs of earlier nodes. -/
private def Resident.readRef (values : Array (List Resident)) (r : Ref) : IO Resident :=
  match values[r.node]? >>= (·[r.out]?) with
  | some v => pure v
  | none => throw (IO.userError s!"IR native: no output {r.out} of node {r.node}")

/-- A frozen or data input held in a buffer as a leaf of the node's tape, marked as Boolean data
when `bool` (`SomeBuffer.bool`), host data as it is. -/
private def Resident.leafOf {D : Shape → Type} {s : Shape} (tape : Tape SomeBuffer)
    (bool : Bool) :
    Port.FrozenArg (fun _ => Buffer) D s → Tape SomeBuffer × Port.FrozenArg (fun _ => Nat) D s
  | .data x => (tape, .data x)
  | .ref buf =>
    let (tape, id) := tape.leaf { shape := s, buffer := buf, bool } (requiresGrad := false)
    (tape, .ref id)

/-- The entry arguments of the input ports `ps` from the values `vs`, one per port, on the node's
tape: every input held in a buffer is a leaf of it, host data is passed as it is. -/
private def Resident.bind :
    (ps : List Port) → List Resident → Tape SomeBuffer →
    IO (Tape SomeBuffer × Tape.Args (Tensor Float ·) ps)
  | [], [], tape => pure (tape, ())
  | ⟨.value, s⟩ :: ps, v :: vs, tape => do
      let buf ← read ⟨.value, s⟩ v
      let (tape, id) := tape.leaf { shape := s, buffer := buf } (requiresGrad := false)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (id, rest))
  | ⟨.detached, s⟩ :: ps, v :: vs, tape => do
      let buf ← read ⟨.detached, s⟩ v
      let (tape, id) := tape.leaf { shape := s, buffer := buf } (requiresGrad := false)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (id, rest))
  | ⟨.frozen, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape false (← read ⟨.frozen, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.index bounds, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape false (← read ⟨.index bounds, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.bool, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape true (← read ⟨.bool, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | ⟨.integer signed width, s⟩ :: ps, v :: vs, tape => do
      let (tape, x) := leafOf tape false (← read ⟨.integer signed width, s⟩ v)
      let (tape, rest) ← bind ps vs tape
      pure (tape, (x, rest))
  | _, _, _ => throw (IO.userError "IR native: one input per port is expected")

/-- The buffer of a value output `id` of the node's tape, whose recorded shape must be `s`. -/
private def Resident.output (tape : Tape SomeBuffer) (s : Shape) (id : Nat) :
    Except String Buffer := do
  let some value := tape.getValue? id | throw s!"no value at tape node {id}"
  unless value.shape = s do throw s!"a value of shape {value.shape} where {s} is declared"
  pure value.buffer

/-- A data output of an entry as a resident value: the buffer of its tape node, or host data. -/
private def Resident.dataOf {β : Type} [Storage β] {s : Shape} (tape : Tape SomeBuffer) :
    Port.FrozenArg (fun _ => Nat) (Tensor β ·) s →
      Except String (Port.FrozenArg (fun _ => Buffer) (Tensor β ·) s)
  | .data x => pure (.data x)
  | .ref id => .ref <$> output tape s id

/-- The outputs of an entry at the ports `ps` as resident values: the buffer of each value
output's tape node, and of an index, Boolean or integer output its node's buffer or its host data.
A frozen or detached output, which no operator has (`Port.Outs`), is an error. -/
private def Resident.collect (tape : Tape SomeBuffer) :
    (ps : List Port) → Tape.Outs ps → Except String (List Resident)
  | [], () => pure []
  | ⟨.value, s⟩ :: ps, (id, ys) => do
      pure (⟨⟨.value, s⟩, ← output tape s id⟩ :: (← collect tape ps ys))
  | ⟨.frozen, _⟩ :: _, _ | ⟨.detached, _⟩ :: _, _ => throw "a frozen or detached output"
  | ⟨.index bounds, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.index bounds, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))
  | ⟨.bool, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.bool, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))
  | ⟨.integer signed width, s⟩ :: ps, (y, ys) => do
      pure (⟨⟨.integer signed width, s⟩, ← dataOf tape y⟩ :: (← collect tape ps ys))

/-- Whether a program in `format` reads and writes the buffers of `plan`: a native program the
native buffers of its precision, a configured one the packed words of its format. -/
private def Resident.runsOn {α : Type} : BufferPlan α → Kernel.ScalarFormat → Bool
  | .native dtype, .native format => format.precision.dtype == dtype
  | .encoded _ format, .binary binary => binary == format
  | _, _ => false

/-- The action of the custom operation at node `id` reading `refs`: the launch of the payload's
checked program, in the format of the graph's buffers, generated once here, compiled by the runtime
compiler and run on one input buffer per input shape. -/
private def Resident.custom {α : Type} [Storage α] (plan : BufferPlan α)
    (payload : Payload α) (id : Nat) (refs : Array Ref) (name : String) (shapes : List Shape)
    (out : Shape) : Except String (Array (List Resident) → IO (List Resident)) := do
  let some program := payload.custom? id | throw s!"custom {name}: missing checked body"
  unless runsOn plan program.scalar.precision do
    throw s!"custom {name}: the program's scalar format is not the graph's buffers' format"
  unless refs.size = shapes.length do
    throw s!"custom {name}: expected {shapes.length} inputs"
  let launch ← (Kernel.Launch.ofScalar program.scalar refs.size program.expression).mapError
    fun message => s!"custom {name}: {message}"
  pure fun values => do
    let inputs ← (refs.toList.zip shapes).mapM fun (r, s) => do
      read ⟨.value, s⟩ (← readRef values r)
    let buf ← IO.ofExcept (launch.runBuffers inputs.toArray out.size.toUInt64)
    pure [⟨⟨.value, out⟩, buf⟩]

/-- The action of node `n` at id `id`, checked before any node runs: an input is supplied, a
constant placed from the payload, a custom operation runs its checked program (its CUDA source
generated here, compiled by the runtime compiler when it runs) and any other operator its entry in
`LibTorch.OpKernel.ofOp` on a tape of its own, dropped afterwards. -/
private def Resident.prepare {α : Type} [Storage α] [TensorTransfer α] (plan : BufferPlan α)
    (payload : Payload α) (inputs : Array Resident) (id : Nat) (n : Node) :
    Except String (Array (List Resident) → IO (List Resident)) := do
  for p in n.outs do
    if buffered p then
      discard <| (SomeBuffer.numelU32 p.shape).mapError fun message =>
        s!"IR native: node {id}: {message}"
  match n with
  | .input index p =>
      let some v := inputs[index]? | throw s!"IR native: node {id}: missing input {index}"
      unless p.isCompatibleWithSource v.1 do
        throw s!"IR native: node {id}: input {index} at port {repr v.1} where {repr p} is expected"
      (checkBuffer plan s!"input {index}" v).mapError fun message =>
        s!"IR native: node {id}: {message}"
      pure fun _ => do pure [⟨p, ← read p v⟩]
  | .const p =>
      let some v := payload.const? id | throw s!"IR native: node {id}: missing constant"
      let x ← (p.read v).mapError fun message => s!"IR native: node {id}: {message}"
      pure fun _ => do pure [⟨p, ← place p x⟩]
  | .op ⟨_, _, .custom name shapes out⟩ refs =>
      (custom plan payload id refs name shapes out).mapError fun message =>
        s!"IR native: node {id}: {message}"
  | .op ⟨ins, outs, op⟩ refs =>
      let tag := op.tag
      let some entry := LibTorch.OpKernel.ofOp op |
        throw s!"IR native: node {id}: no CUDA entry for {tag}"
      if plan.format?.isSome && !entry.configuredFormats then
        throw s!"IR native: node {id}: configured GPU arithmetic does not support {tag}"
      pure fun values => do
        let (tape, args) ← bind ins (← refs.toList.mapM (readRef values)) .empty
        let (tape, result) ← entry.record tape tag (pure plan.dtype) args
        let ys ← IO.ofExcept (result.mapError fun message => s!"IR native: node {id}: {message}")
        IO.ofExcept ((collect tape outs ys).mapError fun message =>
          s!"IR native: node {id}: {message}")

/-- Execute the graph over `α` on resident buffers stored as the CUDA tape stores `α`
(`TensorTransfer.devicePlan?`), returning every output of every node. The checks the module
documentation lists run before the first node, and every buffer a node returns is checked against
its port and the plan before later nodes read it. -/
def Graph.runBuffers {α : Type} [Storage α] [TensorTransfer α] (g : Graph) (payload : Payload α)
    (inputs : Array Resident) : IO (Array (List Resident)) := do
  IO.ofExcept g.check
  let some plan := TensorTransfer.devicePlan? α |
    throw (IO.userError "IR native: the scalar type has no device buffers; run the graph on CPU")
  requireNativeRuntime
  let mut actions : Array (Array (List Resident) → IO (List Resident)) := #[]
  for (n, id) in g.nodes.zipIdx do
    actions := actions.push (← IO.ofExcept (Resident.prepare plan payload inputs id n))
  let mut values : Array (List Resident) := #[]
  for (action, id) in actions.zipIdx do
    let outputs ← action values
    for (v, k) in outputs.zipIdx do
      IO.ofExcept ((Resident.checkBuffer plan s!"output {k}" v).mapError fun message =>
        s!"IR native: node {id}: {message}")
    values := values.push outputs
  pure values

end TorchLean.IR

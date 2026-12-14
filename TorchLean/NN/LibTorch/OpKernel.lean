/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.LibTorch.Activation
public import TorchLean.NN.LibTorch.Indexing
public import TorchLean.CUDA.LibTorch.ConvPool
public import TorchLean.CUDA.LibTorch.ConvWindows
public import TorchLean.NN.LibTorch.Attention
public import TorchLean.NN.LibTorch.Fourier
public import TorchLean.CUDA.LibTorch.Broadcast
public import TorchLean.Tensor.Axes
public import TorchLean.Tensor.Movement.Positions
public import TorchLean.Tensor.Op.Args
public import TorchLean.NN.Backend.LibTorch
public import TorchLean.Tensor.Op.Table.Rule
public import TorchLean.Tensor.Op.Run

/-!
# Entries of the CUDA implementation table

`LibTorch.OpKernel ins outs` is the CUDA implementation of one registered operator with its
attributes (`TorchLean.NN.LibTorch.Kernel` builds the table `OpKernel.ofOp`). This module holds the
structure, the readers of an entry's arguments on the CUDA tape (`Tape.readFloat`,
`Tape.hostParents`, `Tape.requireMask`, `Tape.hostData`), the checks every family of entries runs
first (`checkDivCount`, `checkReproducibleProduct`), the builders of entries (`onHost`, `ofResult`,
`ofRecording`, `ofProducts`, with `Recording` and `recordSteps`), and the helpers several families
share (`foldRowsColsLastAxis`, `reshapeNode`, `broadcastScalarToShape`). A builder's recording
returns the tape it was given, or the tape without the nodes it appended, with the error.
-/

public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch

/-- The parents of an entry that takes its frozen inputs on the host: a tape node for a value or
detached port, a host tensor of `Float` for a frozen port, and a tape node or host data for an
index, Boolean or integer port. `Tape.hostParents` reads every frozen node back to the host. -/
abbrev Parents (ins : List Port) : Type :=
  Port.Args (fun _ => Nat) (Tensor Float ·) ins
    fun β _ s => Port.FrozenArg (fun _ => Nat) (Tensor β ·) s

namespace Tape

/-- The tensor of node `id` read back to the host as `Float`, at shape `s`: an entry's frozen input
recorded on the tape. A buffer of a configured scalar format is an error, since its words are read
only through the session's scalar, and so is a failed download, which is this function's error
and not an exception, so an entry that reads its inputs with it returns the tape it was given
(`OpKernel.record`). -/
def readFloat (t : Tape SomeBuffer) (id : Nat) (s : Shape) :
    ExceptT String IO (Tensor Float s) := do
  let buffer ← ExceptT.mk (pure (requireValue t id s))
  if (Buffer.format? buffer).isSome then
    throw "autograd: cuda: a frozen input in a configured format is read through the session"
  let values ← ExceptT.mk do
    try pure (.ok (← Buffer.toFloatArrayIO buffer)) catch e => pure (.error (toString e))
  match (Tensor.from values).reshape? s with
  | some x => pure x
  | none => throw s!"autograd: cuda: bad buffer length (expected {Shape.size s}, got {values.size})"

/-- The parents with every frozen node read back to the host (`readFloat`), for an entry that takes
its frozen inputs on the host (an attribute such as a slope or a bound, a running statistic). -/
def hostParents (t : Tape SomeBuffer) (ps : List Port) (args : Tape.Args (Tensor Float ·) ps) :
    IO (Result (Parents ps)) :=
  ExceptT.run <| List.TProd.mapM
    (Port.Slot.mapM (m := ExceptT String IO) (fun x => pure x)
      (fun {s} x => match x with
        | .data x => pure x
        | .ref id => readFloat t id s) (fun x => pure x)
      (fun x => pure x)) ps args

/-- A frozen scalar on the host: host data as it is, a tape node read back (`readFloat`). An entry
reads a frozen attribute such as an epsilon or a threshold this way and its frozen tensors on the
device (`OpKernel.operand`). -/
def hostScalar (t : Tape SomeBuffer) :
    Port.FrozenArg (fun _ => Nat) (Tensor Float ·) [] → IO (Result Float)
  | .data x => pure (.ok x.item)
  | .ref id => ExceptT.run do pure (← readFloat t id []).item

/-- The buffer of the Boolean node `id` at shape `s`. A node that does not hold Boolean data
(`SomeBuffer.bool`) is an error, as a Boolean port of the CPU tape reads only a Boolean node. -/
def requireBool (t : Tape SomeBuffer) (id : Nat) (s : Shape) : Result Buffer := do
  if let some value := t.getValue? id then
    unless value.bool do
      throw "autograd: cuda: a value node where Boolean data is expected"
  requireValue t id s

/-- The buffer of a Boolean input in `dtype`, `1` where it holds and `0` elsewhere, and whether it
was made here: the Boolean node's buffer for a tape node (`requireBool`), cast to `dtype` when it
is in another, and the host mask through the device cache of masks otherwise (`uploadMask`). -/
def requireMask {s : Shape} (t : Tape SomeBuffer)
    (mask : Port.FrozenArg (fun _ => Nat) (Tensor Bool ·) s) (dtype : DType) :
    Result (Buffer × Bool) :=
  match mask with
  | .ref id => do
    let b ← requireBool t id s
    if Buffer.dtype b == dtype then pure (b, false) else pure (Buffer.cast b dtype, true)
  | .data m => pure (uploadMask m dtype, true)

/-- The host data of an index or integer input. Such data has no device form on this tape, so a
tape node, which no entry appends, is an error. -/
def hostData {β : Type} [Storage β] {s : Shape} (name : String) :
    Port.FrozenArg (fun _ => Nat) (Tensor β ·) s → Result (Tensor β s)
  | .data x => pure x
  | .ref _ =>
    throw s!"autograd: cuda: {name}: index or integer data at a tape node has no device form"

end Tape

/-- The CUDA implementation of one registered operator with its attributes. Its parents
(`Tape.Args (Tensor Float ·)`) are a tape node for a value or detached port, and a tape node or
host data (`Port.FrozenArg`, a host tensor of `Float` for a frozen port) for a frozen, index,
Boolean or integer port. Its outputs (`Tape.Outs`) are a tape node for a value port, and a tape node
for a Boolean output on the device or host data for an index, Boolean or integer output computed on
the host. -/
structure OpKernel (ins outs : List Port) where
  /-- Record the operator on the tape from its parents under the node label given, reading the
  session's buffer format only where it creates a buffer without inputs. It returns the
  extended tape with the outputs, or the tape it was given with the error, and throws no
  exception. An entry reads each node from the tape before it appends it and keeps no second
  reference to the tape across an append, so each append updates the node array in place. -/
  record : Tape SomeBuffer → String → IO LibTorch.DType → Tape.Args (Tensor Float ·) ins →
    IO (Tape SomeBuffer × Result (Tape.Outs outs))
  /-- Whether the entry runs on buffers of a configured scalar format (`Buffer.format?`). -/
  configuredFormats : Bool := false
  /-- The entry's contract, built with the builders of `Backend.LibTorch` or, for
  multi-head attention, `Backend.LibTorch.multiheadAttentionContract`: name, trust level, forward
  and VJP support, layout, notes on its shape, layout, value and VJP claims, and numerical policy.
  `detach`'s entry, which no planner selects, has none. -/
  contract? : Option Backend.KernelContract

/-- `.ok ()` when the native `Buffer.divCount` boundary accepts a division of a `dtype` buffer by
`count`, and otherwise the error of the kernel `op`. The boundary aborts the process on a binary32,
binary16 or bfloat16 count of `2 ^ 29` or more, a binary64 count of `2 ^ 53` or more and an encoded
buffer, so the means, losses and normalizations below run this check first. -/
def checkDivCount (op : String) (dtype : DType) (count : Nat) : Result Unit :=
  match dtype with
  | .float32 =>
    if count < 2 ^ 29 then pure ()
    else throw s!"autograd: cuda: {op}: a binary32 count must be below 2^29, got {count}"
  | .float16 | .bfloat16 =>
    if count < 2 ^ 29 then pure ()
    else throw s!"autograd: cuda: {op}: a 16-bit count must be below 2^29, got {count}"
  | .float64 =>
    if count < 2 ^ 53 then pure ()
    else throw s!"autograd: cuda: {op}: a binary64 count must be below 2^53, got {count}"
  | .encoded =>
    throw s!"autograd: cuda: {op}: a binary16, bfloat16, binary32 or binary64 buffer is required"

/-- `.ok ()` unless `reproducible` and an operand among `operands` has no reproducible matrix
product, which exists in binary32 and binary64 only (`Buffer.withMatmulSource`). Its native
boundary ends the process on a binary16, bfloat16 or encoded operand, so the entries with products
run this check first. -/
def checkReproducibleProduct (op : String) (reproducible : Bool) (operands : List Buffer) :
    Result Unit :=
  if reproducible then
    operands.forM fun operand => match Buffer.dtype operand with
      | .float32 | .float64 => pure ()
      | .float16 | .bfloat16 => throw s!"autograd: cuda: {op}: the reproducible matrix product \
          supports binary32 and binary64 only; binary16 and bfloat16 buffers need \
          reproducibleMatmul off"
      | .encoded => throw s!"autograd: cuda: {op}: the reproducible matrix product needs \
          binary32 or binary64 buffers, not encoded ones"
  else pure ()

namespace OpKernel

open Backend.LibTorch Coverage
open TorchLean.Tape (Node)

/-- A recording of host parents (`Parents`) as a recording of the tape's arguments: every frozen
node is read back to the host first (`Tape.hostParents`), and a failed read, a malformed buffer or
a failed download (`Tape.readFloat`), returns the tape with its error. -/
@[inline] def onHost {ins outs : List Port}
    (record : Tape SomeBuffer → String → IO LibTorch.DType → Parents ins →
      IO (Tape SomeBuffer × Result (Tape.Outs outs))) :
    Tape SomeBuffer → String → IO LibTorch.DType → Tape.Args (Tensor Float ·) ins →
      IO (Tape SomeBuffer × Result (Tape.Outs outs)) :=
  fun t name dtype args => do
    match ← Tape.hostParents t ins args with
    | .error message => pure (t, .error message)
    | .ok parents => record t name dtype parents

/-- `t` with `node` appended and the node as the one output, or `t` with the error. An entry
reads its node from the tape before it appends it, so the append updates the node array in
place. -/
@[inline] def appendValue {s : Shape} (t : Tape SomeBuffer) :
    Result (Node SomeBuffer) → Tape SomeBuffer × Result (Tape.Outs [.value s])
  | .ok node => let (t, id) := t.addNode node; (t, .ok (id, ()))
  | .error message => (t, .error message)

/-- An entry whose recording is pure and returns one value node: `node` reads the node from the
tape, which it does not extend, and the entry appends it. A failed recording returns the tape it
was given. -/
@[inline] def ofResult {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (node : Tape SomeBuffer → String → Parents ins → Result (Node SomeBuffer))
    (configuredFormats : Bool := false) : OpKernel ins [.value s] where
  record := onHost fun t name _ args => pure (appendValue t (node t name args))
  configuredFormats
  contract?

/-- The recording of an entry with several nodes: it extends the tape, or fails with the tape as it
stands. -/
abbrev Recording := EStateM String (Tape SomeBuffer)

/-- Append the node that `node` reads from the tape, and return its id. -/
@[inline] def Recording.append (node : Tape SomeBuffer → Result (Node SomeBuffer)) :
    Recording Nat := fun t => match node t with
  | .ok node => let (t, id) := t.addNode node; .ok id t
  | .error message => .error message t

/-- Run the steps of an entry with several nodes on `t`, a tape of `size` nodes: the tape they
extend with the outputs, or the first `size` nodes of the tape with the error. The size is an
argument, read before the steps take the tape; read in the error arm, it would keep a second
reference to the tape across the steps, and each append would copy the node array. -/
@[noinline] def recordSteps {α : Type} (size : Nat)
    (steps : Tape SomeBuffer → IO (Tape SomeBuffer × Result α)) (t : Tape SomeBuffer) :
    IO (Tape SomeBuffer × Result α) := do
  let (t, result) ← steps t
  pure <| match result with
    | .ok outputs => (t, .ok outputs)
    | .error message => ({ nodes := t.nodes.shrink size }, .error message)

/-- An entry whose recording is pure and appends several nodes, the last of them its value. A
failed recording returns the tape it was given, without the nodes appended before it failed. -/
@[inline] def ofRecording {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (steps : String → Parents ins → Recording Nat)
    (configuredFormats : Bool := false) : OpKernel ins [.value s] where
  record := onHost fun t name _ args =>
    recordSteps t.size (fun t => pure <| match steps name args t with
      | .ok id t => (t, .ok (id, ()))
      | .error message t => (t, .error message)) t
  configuredFormats
  contract?

/-- `ofRecording` for an entry with matrix products: the recording reads once whether they are the
reproducible product (`getReproducibleMatmul`) and passes it to `steps`, whose values and
pullbacks then use it. With the reproducible product, a parent that it does not run on is an error
(`checkReproducibleProduct`). -/
@[inline] def ofProducts {ins : List Port} {s : Shape}
    (contract? : Option Backend.KernelContract)
    (steps : Bool → String → Parents ins → Recording Nat) :
    OpKernel ins [.value s] where
  record t name dtype args := do
    let reproducible ← getReproducibleMatmul
    let parents := ((Port.Args.refs (κ := Nat) (fun id => id) ins args).filterMap id).filterMap
      fun id => (t.getValue? id).map (·.buffer)
    match checkReproducibleProduct name reproducible parents with
    | .error message => pure (t, .error message)
    | .ok () => (ofRecording contract? (steps reproducible)).record t name dtype args
  contract?

/-! ## Shared helpers -/

/-- Fold the leading axes into a row count and keep the last axis as the column count, for the row
kernels. A scalar, an empty last axis or an empty leading fold is an error. -/
def foldRowsColsLastAxis (s : Shape) : Result (UInt32 × UInt32) := do
  match s.reverse with
  | [] =>
      throw "autograd: softmax: scalar input is not supported"
  | cols :: restRev =>
      let rowsFold : Nat := restRev.foldl (init := 1) (fun acc d => acc * d)
      if cols = 0 then
        throw "autograd: softmax: last dimension is 0"
      else if rowsFold = 0 then
        throw "autograd: softmax: folded leading dimension is 0"
      else
        let some rows32 := Bytes.toUInt32? rowsFold | throw SomeBuffer.tooLarge
        let some cols32 := Bytes.toUInt32? cols | throw SomeBuffer.tooLarge
        pure (rows32, cols32)

/-- The same buffer at another shape of equal size, as a view the node does not own. The pullback
copies the cotangent. -/
@[inline] def reshapeNode (s t : Shape) (tape : Tape SomeBuffer) (name : String) (x : Nat) :
    Result (Node SomeBuffer) :=
  Tape.unary tape name x s t (fun x => x) (fun _x dLdy => Buffer.copy dLdy) (ownsValue := false)

/-- A scalar buffer broadcast to `outShape`, the pullback of a reduction to a scalar. -/
def broadcastScalarToShape (g : Buffer) (outShape : Shape) : Buffer :=
  Buffer.broadcastTo g #[] outShape.toArray
    (Broadcast.axisMap (s := .scalar) (t := outShape) Fin.elim0)

end OpKernel

end LibTorch
end TorchLean

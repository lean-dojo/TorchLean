/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team

-/

module

public import TorchLean.CUDA.LibTorch.Buffer
public import TorchLean.NN.Tape
public import TorchLean.NN.Profiler.LibTorch

/-!
# CUDA tape values

The CUDA tape is `Tape SomeBuffer`: the one tape of `TorchLean.NN.Tape`,
storing device buffers with their runtime shapes. This module gives those values their `GradValue`
instance and the buffer-level constructors every CUDA operation is built from.

Notes:
- Buffers retain their scalar dtype. Shape-erased inputs are checked against
  `Shape.size s` before shape-derived indexing or reverse-mode propagation.
- Training uses `backwardSparse`, which keeps only the gradients the caller retains and releases
  every other activation gradient during the traversal. Its traversal is `Tape.Sweep.run`, the
  one of `Tape.backwardDense`, over a store of device buffers (`sparseSweep`), with each node's
  pullback in a profiler span (`Tape.Sweep.around`).
- Differentiable CUDA operations are the entries of `TorchLean.LibTorch.OpKernel.ofOp`
  (`TorchLean.NN.LibTorch.Kernel`). Each builds its nodes with `Tape.node`, which fixes a flag for
  every parent position when the node is recorded (whether that parent requires a gradient) and
  passes the flags to the node's pullback, so no contribution is computed for an input, a target or
  a frozen weight; `unary`, `binary` and `binaryWith` are its forms for one and two parents, `pick`
  runs the parts of flagged positions, and `mask` and `keep` serve a native call that returns
  several gradients.
- `TorchLean.Tape.leaf` records a buffer without checking it: code that wraps an
  externally supplied `Buffer` must call `SomeBuffer.validate` first. Tape operations check their
  operands again when they read them.
-/

@[expose] public section

open TorchLean.Shape (size)

namespace TorchLean
namespace LibTorch

/--
Runtime, shape-erased CUDA buffer.

Like `SomeTensor` on the CPU tape, it pairs runtime `Shape` metadata with an opaque
`LibTorch.Buffer` handle.
-/
structure SomeBuffer where
  /-- Runtime shape metadata for the buffer. -/
  shape : Shape
  /-- Device buffer. Its length is expected to be `Shape.size shape` and its dtype is retained
  natively. -/
  buffer : Buffer
  /-- Whether the buffer is Boolean data: `1` where it holds and `0` elsewhere, in a floating-point
  dtype, as a comparison's output is. A Boolean port reads only such a buffer
  (`Tape.requireBool`). -/
  bool : Bool := false

namespace SomeBuffer

/-- The error for a length that does not fit in the `UInt32` counts of the CUDA buffer API. -/
def tooLarge : String := "autograd: tensor too large (numel does not fit in UInt32)"

/-- Number of scalar elements as a `UInt32`, with every individual shape dimension checked too. -/
def numelU32 (s : Shape) : Result UInt32 := do
  for dim in s do
    if (Bytes.toUInt32? dim).isNone then throw tooLarge
  let some numel := Bytes.toUInt32? (Shape.size s) | throw tooLarge
  pure numel

/-- Reject an implicit promotion at a value or cotangent boundary. -/
def checkDType (value reference : SomeBuffer) : Result Unit := do
  unless Buffer.storedFormat value.buffer == Buffer.storedFormat reference.buffer do
    throw "autograd: native buffer dtype mismatch"

/--
Check that runtime shape metadata agrees with the native CUDA buffer length.

`SomeBuffer` is intentionally shape-erased, so its structure alone cannot enforce this invariant.
Call this at boundaries that accept buffers assembled outside the typed tensor conversion path,
before any kernel uses shape-derived indexing.
-/
def validate (value : SomeBuffer) : Result SomeBuffer := do
  let expected ← numelU32 value.shape
  let actual := Buffer.size value.buffer
  if actual = expected then
    pure value
  else
    throw
      s!"autograd: CUDA buffer size mismatch \
         (shape elements={expected.toNat}, native elements={actual.toNat})"

/--
Check that the upstream gradient `g` has shape `expected`, both its shape tag and its native
buffer length, and return it. Backward closures call it before a VJP reads the cotangent.
-/
def validateAt (g : SomeBuffer) (expected : Shape) : Result SomeBuffer := do
  if decide (g.shape = expected) then
    validate { shape := expected, buffer := g.buffer }
  else
    throw "autograd: upstream gradient shape mismatch"

/--
Accumulate two `SomeBuffer` values by elementwise addition, with a dynamic shape check.

Backprop uses it to sum gradient contributions in DAGs. The addition runs only after the shape
metadata, dtypes and formats agree and both native buffer lengths match that shape.
-/
def add (a b : SomeBuffer) : Result SomeBuffer := do
  unless a.shape == b.shape do
    throw "autograd: gradient shape mismatch during accumulation"
  checkDType a b
  let a ← validate a
  let b ← validate b
  pure { shape := a.shape, buffer := Buffer.add a.buffer b.buffer }

end SomeBuffer

/-- A device workspace buffer kept on a node, shaped by its length. -/
def SomeBuffer.ofWorkspace (buf : Buffer) : SomeBuffer :=
  { shape := [(Buffer.size buf).toNat], buffer := buf }

/--
CUDA gradients are device buffers. A buffer that no gradient keeps any more, such as a summand or a
contribution that no node keeps, is freed with its last reference.
-/
instance : GradValue SomeBuffer where
  shape b := b.shape
  retag g v _ := { shape := v.shape, buffer := g.buffer }
  check g v := do
    SomeBuffer.checkDType g v
    discard <| SomeBuffer.validate { shape := v.shape, buffer := g.buffer }
  add := SomeBuffer.add

/-- The CUDA zero gradient of a value: zeros of its shape in its buffer's format, also for a node
whose buffer is an empty stand-in for a value it does not keep (`scoresNode` in
`TorchLean.NN.LibTorch.Kernel`). -/
instance : GradZero SomeBuffer where
  zerosLike v :=
    { shape := v.shape, buffer := Buffer.zerosLike v.buffer (Shape.size v.shape).toUInt32 }

namespace Tape

open TorchLean.Tape (Node Sweep)

/--
Read a buffer value from a tape node id, requiring a specific runtime shape.

Fails if:
- the id is invalid,
- the stored shape does not match `s`,
- the shape cannot be represented by the `UInt32` CUDA ABI, or
- the native buffer length differs from `Shape.size s`.
-/
def requireValue (t : Tape SomeBuffer) (id : Nat) (s : Shape) : Result Buffer := do
  match t.getValue? id with
  | none => throw "autograd: invalid node id"
  | some any =>
      if decide (any.shape = s) then
        let checked ← SomeBuffer.validate { shape := s, buffer := any.buffer }
        pure checked.buffer
      else
        throw "autograd: shape mismatch"

/-- Whether the node `id` requires a gradient, `false` for an id that is not on the tape. -/
@[inline] def needsGrad (t : Tape SomeBuffer) (id : Nat) : Bool :=
  (t.getNode? id).any (·.requiresGrad)

/--
The node with value `value` of an operation on the nodes `parents`, read from the tape without
extending it; the entry that records the operation appends it. This is the one constructor of CUDA
nodes with parents.

The parent at position `k` needs a contribution when `k` is not in `detached` (a detached parent,
such as a sample or a teacher, is read and receives nothing) and its node requires a gradient.
These flags are fixed when the node is recorded, as a node's flag never changes, and the node
requires a gradient when one of them is set. Its backward checks the cotangent against the value's
shape and runs `pullback` on the cotangent's buffer with the flags, one per position, so a pullback
computes only the contributions of flagged positions (PyTorch's `ctx.needs_input_grad`), and drops
any contribution it returns at another position. The reverse sweeps drop a contribution to a parent
that requires no gradient too (`Tape.addGradDense`, `addSparseGrad`), so the gradients of every
sweep are those of a pullback that returns all of them; only the work differs.
-/
@[inline] def node (t : Tape SomeBuffer) (name : String) (value : SomeBuffer) (parents : Array Nat)
    (pullback : Buffer → Array Bool → Result (Array (Nat × SomeBuffer)))
    (detached : List Nat := []) (ownsValue : Bool := true)
    (workspace : Array SomeBuffer := #[]) : Node SomeBuffer :=
  let flags := parents.mapIdx fun k id => !detached.contains k && needsGrad t id
  { name := some name
    value
    ownsValue
    requiresGrad := flags.any id
    parents
    workspace
    backward := fun dLdyAny => do
      let dLdy ← dLdyAny.validateAt value.shape
      let contributions ← pullback dLdy.buffer flags
      pure (contributions.filter fun c => flags[c.1]?.getD false) }

/-- The contributions `(k, s, f)` of `parts` at the positions `k` that `flags` sets, each the
buffer `f ()` at the shape `s`; `f` runs only at a flagged position. -/
@[inline] def pick (flags : Array Bool) (parts : Array (Nat × Shape × (Unit → Buffer))) :
    Array (Nat × SomeBuffer) :=
  parts.filterMap fun (k, s, f) =>
    if flags[k]?.getD false then some (k, { shape := s, buffer := f () }) else none

/-- The flags of a node's positions as the bits of a word, position `k` at bit `k`: the output mask
of a native backward call that returns several gradients and computes only the masked ones (an
unmasked one is an empty buffer). -/
def mask (flags : Array Bool) : UInt32 :=
  flags.foldr (fun flag m => (m <<< 1) ||| (if flag then 1 else 0)) 0

/-- The contributions `(k, s, g)` of `gradients` at the positions `k` that `flags` sets, the buffer
`g` at the shape `s`: the gradients of a native call that computed them together, under `mask`. -/
@[inline] def keep (flags : Array Bool) (gradients : Array (Nat × Shape × Buffer)) :
    Array (Nat × SomeBuffer) :=
  gradients.filterMap fun (k, s, g) =>
    if flags[k]?.getD false then some (k, { shape := s, buffer := g }) else none

/--
The node of a unary op on the node `xId`, read from the tape without extending it; the entry that
records the op appends it.

The caller supplies:
- `forward : Buffer → Buffer`
- `backward : Buffer → Buffer → Buffer`, the VJP, which takes the input `x` and the upstream
  `dLdy` and returns `dLdx`

Shapes are passed as arguments and checked at run time. Reverse mode visits the result only when
the input requires gradients, so constant subexpressions do not execute their backward closures.
-/
@[inline] def unary
    (t : Tape SomeBuffer) (opName : String) (xId : Nat) (σ τ : Shape)
    (forward : Buffer → Buffer)
    (backward : Buffer → Buffer → Buffer)
    (ownsValue : Bool := true) :
    Result (Node SomeBuffer) := do
  let x ← requireValue (t := t) xId σ
  pure <| node t opName { shape := τ, buffer := forward x } #[xId] (ownsValue := ownsValue)
    fun g _ => pure #[(0, { shape := σ, buffer := backward x g })]

/-- The node of a binary op on the nodes `aId` and `bId` whose pullback gets the inputs, the
upstream gradient and the flags of the two positions (`node`), for a VJP whose two parts share a
native call; `binary` is the one with separate parts. -/
@[inline] def binaryWith
    (t : Tape SomeBuffer) (opName : String) (aId bId : Nat) (σ₁ σ₂ τ : Shape)
    (forward : Buffer → Buffer → Buffer)
    (backward : Buffer → Buffer → Buffer → Array Bool → Array (Nat × SomeBuffer)) :
    Result (Node SomeBuffer) := do
  let a ← requireValue (t := t) aId σ₁
  let b ← requireValue (t := t) bId σ₂
  unless Buffer.storedFormat a == Buffer.storedFormat b do
    throw "autograd: binary operands have different dtypes"
  pure <| node t opName { shape := τ, buffer := forward a b } #[aId, bId] fun g flags =>
    pure (backward a b g flags)

/--
The node of a binary op on the nodes `aId` and `bId`, read from the tape without extending it; the
entry that records the op appends it.

The caller supplies:
- `forward : Buffer → Buffer → Buffer`
- `da db : Buffer → Buffer → Buffer → Buffer`, the two parts of the VJP, which take the inputs `a`
  and `b` and the upstream `dLdy` and return `dLda` and `dLdb`

Shapes are passed as arguments and checked at run time. The result requires gradients if either
input does, and its backward runs only the part of an input that requires one (`node`).
-/
@[inline] def binary
    (t : Tape SomeBuffer) (opName : String) (aId bId : Nat) (σ₁ σ₂ τ : Shape)
    (forward : Buffer → Buffer → Buffer)
    (da db : Buffer → Buffer → Buffer → Buffer) :
    Result (Node SomeBuffer) :=
  binaryWith t opName aId bId σ₁ σ₂ τ forward fun a b g flags =>
    pick flags #[(0, σ₁, fun _ => da a b g), (1, σ₂, fun _ => db a b g)]

/-!
Sparse gradients

Training only needs cotangents for parameter leaves. The sparse traversal below releases each
activation cotangent immediately after its local VJP has propagated it and retains owned copies
only for node ids selected by the caller.
-/

/-- Device gradients retained for selected tape node ids. -/
abbrev SparseGradMap := Std.HashMap Nat SomeBuffer

/-- Release every buffer owned by a sparse gradient map. -/
def releaseSparseGrads (grads : SparseGradMap) : IO Unit := do
  for (_id, grad) in grads.toList do
    Buffer.release grad.buffer

/--
Insert or accumulate an owned VJP contribution into the sparse gradient map.

CUDA backward rules return fresh contribution buffers. The sparse map copies a first contribution
so its retained values have uniform ownership, then retires the consumed contribution immediately.
-/
def addSparseGrad (t : Tape SomeBuffer) (gradsRef : IO.Ref SparseGradMap)
    (id : Nat) (g : SomeBuffer) : IO Unit := do
  let node ← match t.getNode? id with
    | some node => pure node
    | none =>
        Buffer.release g.buffer
        throw <| IO.userError "autograd: invalid parent id during sparse CUDA backward"
  if !node.requiresGrad then
    Buffer.release g.buffer
  else if _h : g.shape = node.value.shape then
    match SomeBuffer.checkDType g node.value with
    | .ok () => pure ()
    | .error message =>
        Buffer.release g.buffer
        throw <| IO.userError message
    let contribution ← match SomeBuffer.validate
        { shape := node.value.shape, buffer := g.buffer } with
      | .ok contribution => pure contribution
      | .error msg =>
          Buffer.release g.buffer
          throw <| IO.userError msg
    let grads ← gradsRef.get
    match grads.get? id with
    | none =>
        -- The map keeps a copy and the contribution is retired, so the map is the only owner of
        -- what it keeps.
        let owned : SomeBuffer := {
          shape := contribution.shape
          buffer := Buffer.copy contribution.buffer }
        gradsRef.set (grads.insert id owned)
        Buffer.release contribution.buffer
    | some old =>
        if _hOld : old.shape = node.value.shape then
          let old' : SomeBuffer := { shape := node.value.shape, buffer := old.buffer }
          let summed ← match SomeBuffer.add old' contribution with
            | .ok summed => pure summed
            | .error msg =>
                Buffer.release contribution.buffer
                throw <| IO.userError msg
          Buffer.release old'.buffer
          gradsRef.set (grads.insert id summed)
          Buffer.release contribution.buffer
        else
          Buffer.release contribution.buffer
          throw <| IO.userError "autograd: sparse CUDA gradient shape mismatch"
  else
    Buffer.release g.buffer
    throw <| IO.userError "autograd: sparse CUDA gradient contribution has wrong shape"

/-- Run a node's pullback when this action runs, not when it is built, so that the caller can
select a device around it. Not inlined: inlined, the pullback would be evaluated where the
action is mentioned. -/
@[noinline] def pullback
    (backward : SomeBuffer → Result (Array (Nat × SomeBuffer))) (upstream : SomeBuffer) :
    IO (Result (Array (Nat × SomeBuffer))) :=
  pure (backward upstream)

/-- The store of `backwardSparse`: the map in `gradsRef`, with `retain` and `visit` as there.
The pullback of a visited node checks its cotangent's buffer length, runs `visit`, then the node's
backward with the device of the node's value selected, and releases the contributions when they do
not resolve. Retiring releases the cotangent of a node that is not retained, and adding a
contribution consumes it (`addSparseGrad`); when one fails, every contribution of the node is
released. -/
def sparseSweep (t : Tape SomeBuffer) (gradsRef : IO.Ref SparseGradMap) (retain : Nat → Bool)
    (visit : Nat → IO Unit) : Sweep IO SomeBuffer Unit where
  cotangent _ id _ := return (← gradsRef.get).get? id
  pullback id node upstream := do
    let expectedSize := Shape.size node.value.shape
    let actualSize := (← Buffer.sizeIO upstream.buffer).toNat
    if actualSize != expectedSize then
      let nodeName := node.name.getD "<unnamed>"
      throw <| IO.userError
        s!"autograd: sparse CUDA gradient buffer size mismatch \
           at node {id} ({nodeName}): expected {expectedSize}, got {actualSize}"
    visit id
    -- With the device of the node's value selected, a buffer its pullback makes from host data is
    -- made where the node's value is.
    let pulled ← LibTorch.withDevice node.value.buffer.device (pullback node.backward upstream)
    let raw ← match pulled with
      | .ok raw => pure raw
      | .error msg => throw <| IO.userError msg
    match node.resolve id raw with
    | .ok contributions => pure contributions
    | .error msg =>
        for (_slot, contribution) in raw do
          Buffer.release contribution.buffer
        throw <| IO.userError msg
  retire _ id := do
    if !retain id then
      let current ← gradsRef.get
      match current.get? id with
      | none => pure ()
      | some stale =>
          Buffer.release stale.buffer
          gradsRef.set (current.erase id)
  accumulate _ contributions := do
    try
      for (parentId, contribution) in contributions do
        addSparseGrad t gradsRef parentId contribution
    catch e =>
      -- Contributions already consumed by `addSparseGrad` have null native handles, so releasing
      -- the whole list is idempotent and also retires every unvisited tail.
      for (_parentId, contribution) in contributions do
        Buffer.release contribution.buffer
      throw e
  fail msg := throw <| IO.userError msg

/--
Run reverse mode while retaining gradients only for node ids accepted by `retain`.

The call consumes `seed`. The map owns the returned buffers, which must be released with
`releaseSparseGrads` after the optimizer has consumed them. All other activation gradients are
retired during the traversal, `Sweep.run` of `sparseSweep`, the traversal of `Tape.backwardDense`.
The seed is checked against the output's value, and an output with `requiresGrad = false` keeps no
gradient, as in `Tape.backwardDense`, so the map is then empty.

`visit` runs with the id of each node that requires a gradient and has received a cotangent, just
before the node's pullback, so in decreasing id order. An error it throws stops the sweep, which
then releases what it holds. Each pullback runs with the device of its node's value selected for
the thread, so a constant it makes is on the device of the buffers it is combined with, whatever
device the caller selected.

Each pullback, `visit` included, runs in a profiler span of kind `backward` named by the node's
`Tape.Node.label` and linked to the node's forward span
(`Profiler.backward` through `Tape.Sweep.around`), which takes device marks or times the node's
native calls as the capture's `Profiler.DeviceTiming` asks (an `IO` pullback does its work when it
runs, so inside the span); when no capture is in progress the span
reads one reference and records nothing. `Tape.Sweep.run_around` says, of a state model of such
spans, that they change no gradient.
-/
def backwardSparse (t : Tape SomeBuffer) (outId : Nat) (seed : SomeBuffer)
    (retain : Nat → Bool) (visit : Nat → IO Unit := fun _ => pure ()) : IO SparseGradMap := do
  let outNode ← match t.getNode? outId with
    | some node => pure node
    | none =>
        Buffer.release seed.buffer
        throw <| IO.userError "autograd: invalid output id"
  if _h : seed.shape = outNode.value.shape then
    match SomeBuffer.checkDType seed outNode.value with
    | .ok () => pure ()
    | .error message =>
        Buffer.release seed.buffer
        throw <| IO.userError message
    let _ ← match SomeBuffer.validate outNode.value with
      | .ok value => pure value
      | .error msg =>
          Buffer.release seed.buffer
          throw <| IO.userError msg
    let seedChecked ← match SomeBuffer.validate
        { shape := outNode.value.shape, buffer := seed.buffer } with
      | .ok value => pure value
      | .error msg =>
          Buffer.release seed.buffer
          throw <| IO.userError msg
    if !outNode.requiresGrad then
      Buffer.release seedChecked.buffer
      return Std.HashMap.emptyWithCapacity
    let seedOwned : SomeBuffer := {
      shape := outNode.value.shape
      buffer := Buffer.copy seedChecked.buffer }
    let gradsRef ← IO.mkRef
      ((Std.HashMap.emptyWithCapacity).insert outId seedOwned : SparseGradMap)
    Buffer.release seed.buffer
    try
      ((sparseSweep t gradsRef retain visit).around fun id node pull =>
        Profiler.backward id node.label (pull ()) (device := true)).run t t.nodes.size ()
      gradsRef.get
    catch e =>
      releaseSparseGrads (← gradsRef.get)
      throw e
  else
    Buffer.release seed.buffer
    throw <| IO.userError "autograd: seed gradient shape mismatch for sparse output"

end Tape

end LibTorch
end TorchLean

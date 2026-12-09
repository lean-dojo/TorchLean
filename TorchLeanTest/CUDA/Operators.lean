/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Session.Optimizer
public import TorchLeanTest.Harness

/-!
# Operators a session's owner records itself

A session made with `Session.Overrides` asks its owner first when it records an operator
(`apply?`) or a parameter (`use?`). Two owners, each against a plain session on the same values:

* `scaling` records `x * 2` as `x + x`, one node made here with `Tape.addNode`, and `x * 4` as
  two built-in scalings by `2` through the plain session of its state; every other operator it
  leaves to the session. The value and the gradient must have the bytes of the built-in scalings,
  the owner must be asked once per `apply` and not by `detach`, and not again for what it records
  through the plain session.
* `rows` keeps a matrix parameter of two rows as two parameters, records both as leaves and joins
  them in a node of its own. The value and the rows of the gradient must have the bytes of a whole
  parameter's, and an SGD update of the recording, which sees the two row parameters, must leave
  them with the rows of the updated whole parameter.

* `late` hands out, for the parameter named `late`, a reference to no tape node, and records the
  leaf only when asked for the node (`node?`). `Session.getValue` and `Session.detach` on
  that reference must give the bytes they give on a plain session, and the leaf must be recorded
  once.

These are runtime regressions.
-/

@[expose] public section

namespace TorchLeanTest.CUDA.Operators
open TorchLean

open TorchLean.LibTorch
open TorchLeanTest.Harness (expect)

/-- The binary64 bit patterns of a tensor's entries, row-major. -/
def words {s : Shape} (x : Tensor Float s) : Array UInt64 :=
  TorchLean.Tensor.foldl (fun out v => out.push v.toBits) #[] x

/-! ## An operator recorded by the owner -/

/-- `x + x` as one node made here, labeled `name`: the value of `x * 2`, and its gradient
`g + g`. -/
def double (state : Session.State Float) (name : String) {s : Shape} (x : TensorRef Float s) :
    IO (TensorRef Float s) := do
  let session := state.toSession
  let id ← session.recordCUDA fun tape => Session.keepTapeOnError tape do
    let value ← LibTorch.Tape.requireValue tape x.id s
    pure <| tape.addNode
      { name := some name
        value := { shape := s, buffer := Buffer.add value value }
        requiresGrad := (tape.getNode? x.id).any (·.requiresGrad)
        parents := #[x.id]
        backward := fun gradient => do
          let gradient ← gradient.validateAt s
          pure #[(0, { shape := s, buffer := Buffer.add gradient.buffer gradient.buffer })] }
  session.makeTensorRef id

/-- The answer of `scaling` to one operator: a scaling by `2` is `double`, a scaling by `4` is two
built-in scalings by `2` on the plain session, and every other operator is the session's. `asked`
counts the questions and `answered` the operators recorded here. The `match` on the operator and
its arguments is dependent, so the operand of a scaling has the output's shape and the answer is
the scaling's one output. -/
def scale (asked answered : IO.Ref ℕ) {ins outs : List Port}
    (state : Session.State Float) (name : String)
    (op : Op ins outs) (args : Port.Args (TensorRef Float) (Tensor Float ·) ins) :
    IO (Option (Port.Outs (TensorRef Float) outs)) := do
  asked.modify (· + 1)
  let session := state.toSession
  match (dependent := true) op, args with
  | .scale, (x, factor, ()) =>
    let recorded ←
      if factor.item == 2 then (fun y => some (y, ())) <$> double state name x
      else if factor.item == 4 then do
        let (once, ()) ← session.apply name .scale (x, Tensor.scalar 2, ())
        some <$> session.apply name .scale (once, Tensor.scalar 2, ())
      else pure none
    if recorded.isSome then answered.modify (· + 1)
    pure recorded
  | _, _ => pure none

/-- An owner that records scalings by `2` and by `4` itself (`scale`). -/
def scalingOwner (asked answered : IO.Ref ℕ) : Session.Overrides Float where
  apply? := scale asked answered

/-- Record `tanh (((x * 2) * 4) * 3)` on five values and differentiate it: the bytes of the value
and of the gradient at `x`, and the number of nodes. A `detach` is recorded last. -/
def scaled (session : Session Float) : IO (ByteArray × ByteArray × ℕ) := do
  session.resetTape
  try
    let x ← session.input (Tensor.ofFn fun i : Fin 5 => (i.val.toFloat + 1) / 64)
      (requiresGrad := true)
    let (doubled, ()) ← session.apply "double" (.scale (s := [5])) (x, Tensor.scalar 2, ())
    let (fourfold, ()) ← session.apply "fourfold" (.scale (s := [5])) (doubled, Tensor.scalar 4, ())
    let (tripled, ()) ← session.apply "tripled" (.scale (s := [5])) (fourfold, Tensor.scalar 3, ())
    let (out, ()) ← session.apply "tanh" (.tanh (s := [5])) (tripled, ())
    let gradients ← session.backwardDenseAllCUDA out (Tensor.full [5] 1)
    let tape ← session.cudaTape
    let some value := tape.getValue? out.id | throw <| IO.userError "operators: no value"
    let some gradient := gradients[x.id]? | throw <| IO.userError "operators: no gradient"
    let result := (← value.buffer.toBytesIO, ← gradient.buffer.toBytesIO, tape.size)
    discard <| session.detach out
    pure result
  finally
    session.resetTape

/-- `scaling` against the built-in scalings. -/
def checkApply : IO Unit := do
  let plain ← Session.create (α := Float) { backend := .maintained .cuda }
  let asked ← IO.mkRef 0
  let answered ← IO.mkRef 0
  let owned ← Session.create (α := Float) { backend := .maintained .cuda }
    (operators? := some (scalingOwner asked answered))
  let (value, gradient, nodes) ← scaled plain
  let (ownValue, ownGradient, ownNodes) ← scaled owned
  expect "the owner's scalings give other bytes than the built-in ones" (ownValue == value)
  expect "the owner's scalings give another gradient than the built-in" (ownGradient == gradient)
  expect s!"{nodes} nodes without an owner and {ownNodes} with one, not 5 and 6"
    (nodes == 5 && ownNodes == 6)
  expect s!"the owner was asked {← asked.get} times and answered {← answered.get}, not 4 and 2"
    ((← asked.get) == 4 && (← answered.get) == 2)

/-! ## A parameter recorded by the owner -/

/-- The answer of `rows` to one parameter: the parameter named `rows` is `top` and `bottom`, each
recorded as a leaf of the plain session, joined in one node made here whose pullback sends each
row its half of the gradient. Every other parameter is the session's. -/
def join {c : ℕ} (top bottom : Param Float [c]) {sh : Shape} (state : Session.State Float)
    (p : Param Float sh) (compute : Bool) : IO (Option (TensorRef Float sh)) := do
  unless p.name == some "rows" do return none
  let session := state.toSession
  let a ← session.use top compute
  let b ← session.use bottom compute
  let n := c.toUInt32
  let id ← session.recordCUDA fun tape => Session.keepTapeOnError tape do
    let first ← LibTorch.Tape.requireValue tape a.id [c]
    let second ← LibTorch.Tape.requireValue tape b.id [c]
    pure <| tape.addNode
      { name := p.name
        value := { shape := sh, buffer := Buffer.concat first second n n }
        requiresGrad :=
          (tape.getNode? a.id).any (·.requiresGrad) || (tape.getNode? b.id).any (·.requiresGrad)
        parents := #[a.id, b.id]
        backward := fun gradient => do
          let gradient ← gradient.validateAt sh
          pure #[(0, { shape := [c], buffer := Buffer.slice gradient.buffer (2 * n) 0 n }),
            (1, { shape := [c], buffer := Buffer.slice gradient.buffer (2 * n) n n })] }
  some <$> session.makeTensorRef id

/-- An owner that keeps the parameter named `rows` as two row parameters (`join`). -/
def rows {c : ℕ} (top bottom : Param Float [c]) : Session.Overrides Float where
  use? := join top bottom

/-- Record `tanh p` for the matrix parameter `p`, differentiate it with a seed of ones, and apply
one SGD update to the parameters the recording registered: the bytes of the value. -/
def descend (session : Session Float) (p : Param Float [2, 3]) : IO ByteArray := do
  session.resetTape
  try
    let leaf ← session.use p
    let (out, ()) ← session.apply "tanh" (.tanh (s := [2, 3])) (leaf, ())
    let tape ← session.cudaTape
    let some value := tape.getValue? out.id | throw <| IO.userError "operators: no value"
    let bytes ← value.buffer.toBytesIO
    let seed : SomeBuffer :=
        { shape := [2, 3], buffer := ← Buffer.fullIO 6 1 (Buffer.dtype value.buffer) }
    let trainable ← session.paramsByLeaf.get
    let gradients ← LibTorch.Tape.backwardSparse (t := tape) out.id seed
      fun id => (trainable.get? id).any (·.requiresGrad)
    Session.withSparseGrads gradients fun gradients =>
      Session.sgdStepCUDA session (0.25 : Float) gradients
    pure bytes
  finally
    session.resetTape

/-- `rows` against a whole parameter. -/
def checkUse : IO Unit := do
  let entry (i j : ℕ) : Float := ((i * 3 + j).toFloat + 1) / 7
  let whole ← Param.create
    (Tensor.ofCoordFn (s := [2, 3]) fun (⟨i, _⟩, ⟨j, _⟩, _) => entry i j)
  let row (i : ℕ) := Param.create (Tensor.ofFn fun j : Fin 3 => entry i j.val)
  let top ← row 0
  let bottom ← row 1
  let joined ← Param.createDeferred (α := Float) (shape := [2, 3]) none (name := some "rows")
  let plain ← Session.create (α := Float) { backend := .maintained .cuda }
  let owned ← Session.create (α := Float) { backend := .maintained .cuda }
    (operators? := some (rows top bottom))
  let value ← descend plain whole
  let ownValue ← descend owned joined
  expect "the joined rows give other bytes than the whole parameter" (ownValue == value)
  Param.syncToHost whole
  Param.syncToHost top
  Param.syncToHost bottom
  let updated := words (← Param.getHostValue whole)
  expect "the update left the whole parameter unchanged"
    (updated != (Array.range 6).map fun k => (entry (k / 3) (k % 3)).toBits)
  expect "the updated rows differ from the rows of the updated whole parameter"
    (words (← Param.getHostValue top) ++ words (← Param.getHostValue bottom) == updated)

/-! ## A reference to no tape node -/

/-- The id of the reference `late` hands out: no tape has so many nodes. -/
def lateId : ℕ := 2 ^ 60

/-- An owner whose reference to the parameter named `late` points to no tape node (`lateId`). The
leaf is recorded when a reader asks for the node, once per recording; `leaf` holds the recording
generation and the leaf's id, and `recorded` counts the leaves. -/
def late (leaf : IO.Ref (Option (ℕ × ℕ))) (recorded : IO.Ref ℕ) (p : Param Float [4]) :
    Session.Overrides Float where
  use? := fun {sh} _ state q _ => do
    unless q.name == some "late" do return none
    some <$> state.toSession.makeTensorRef (sh := sh) lateId
  node? := fun {sh} _ state x => do
    unless x.id == lateId do return none
    let session := state.toSession
    let generation ← state.refGeneration.get
    let id ← match ← leaf.get with
      | some (seen, id) => if seen == generation then pure id else pure lateId
      | none => pure lateId
    let id ← if id == lateId then do
        let id := (← session.use p).id
        leaf.set (some (generation, id))
        recorded.modify (· + 1)
        pure id
      else pure id
    some <$> session.makeTensorRef (sh := sh) id

/-- Use `p`, read its value and detach it: the bit patterns of the value read and the bytes of
the detached node. -/
def readers (session : Session Float) (p : Param Float [4]) : IO (Array UInt64 × ByteArray) := do
  session.resetTape
  try
    let x ← session.use p
    let value ← session.getValue x
    let detached ← session.detach x
    let tape ← session.cudaTape
    let some stored := tape.getValue? detached.id | throw <| IO.userError "operators: no value"
    pure (words value, ← stored.buffer.toBytesIO)
  finally
    session.resetTape

/-- `late` against a plain session. -/
def checkNode : IO Unit := do
  let value : Tensor Float [4] := Tensor.ofFn fun i : Fin 4 => (i.val.toFloat + 1) / 5
  let whole ← Param.create value
  let kept ← Param.create value (name := some "late")
  let leaf ← IO.mkRef none
  let recorded ← IO.mkRef 0
  let plain ← Session.create (α := Float) { backend := .maintained .cuda }
  let owned ← Session.create (α := Float) { backend := .maintained .cuda }
    (operators? := some (late leaf recorded kept))
  let reference ← readers plain whole
  let own ← readers owned kept
  expect "getValue on a reference of the owner reads other values" (own.1 == reference.1)
  expect "detach on a reference of the owner gives other bytes" (own.2 == reference.2)
  expect s!"the leaf was recorded {← recorded.get} times, not once" ((← recorded.get) == 1)

/-- Run every check of this file. -/
def run : IO Unit := do
  IO.println "=== CUDA operators recorded by a session's owner ==="
  checkApply
  checkUse
  checkNode
  IO.println "  scalings recorded by a node of the owner and by other operators, a matrix \
    parameter recorded as two row parameters: the bytes of the built-in recording, values, \
    gradients and the SGD update; getValue and detach on a reference of the owner that names \
    no node: the bytes of a plain session"

end TorchLeanTest.CUDA.Operators

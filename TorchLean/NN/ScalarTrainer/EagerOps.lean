/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Batch
public import TorchLean.NN.Ops
public import TorchLean.NN.Session.Apply
public import TorchLean.NN.Profiler.LibTorch

/-!
# Eager Operations

Run an `Ops` program on the tape of an eager session. The instance lives here so evaluation and
recording can use it without importing trainer construction.

Every operator it records, `detach` and the random operators included, runs inside a profiler
operator span (`Profiler.op`) keyed by its wire tag, tagged with the session's device, dtype,
backend and mixed-precision format (`Session.profilerTags`), naming the tape node of its first
value output, and carrying the operator's static cost (`Op.work`) with the bytes of its ports at
the width of the session's scalar (`Session.profilerScalarBytes`). On a CUDA session the span
measures device time as the capture's `Profiler.DeviceTiming` asks. The tags and the cost are
built only while the calling thread records into a capture.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/-- The tags of the operator spans of session `s` (`Profiler.op`): its device, the native dtype of
its scalar (`host` for a scalar without one), its backend profile, and the compute format of mixed
precision when it has one. -/
def Session.profilerTags {α : Type} [Storage α] [TensorTransfer α] (s : Session α) :
    Profiler.Tags :=
  [(.device, s.options.device.cliName),
    (.dtype, ((TensorTransfer.dtype? (α := α)).map LibTorch.DType.name).getD "host"),
    (.backend, s.options.backend.profile.name)] ++
    (s.options.mixed.map fun p => [(Profiler.Dim.precision, p.cliName)]).getD []

/-- The bytes of one scalar of a session over `α` in profiler counters (`Profiler.workTail`): those
of its native dtype (`LibTorch.DType.bytes`), and `0`, not known, for a scalar without one or an
encoded dtype. -/
def Session.profilerScalarBytes (α : Type) [Storage α] [TensorTransfer α] : Nat :=
  ((TensorTransfer.dtype? (α := α)).map LibTorch.DType.bytes).getD 0

/-- The tape node of the first value output among `outs`, if there is one. -/
def Port.Outs.firstNode {α : Type} : (ps : List Port) → Port.Outs (TensorRef α) ps → Option Nat
  | [], () => none
  | ⟨.value, _⟩ :: _, (x, _) => some x.id
  | ⟨.frozen, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => firstNode ps xs

/--
Monad used for the eager `Ops` instance: read an `Session α` and execute in `IO`.

An `Ops` program in this monad runs each operation as it is called, on the session's mutable tape.
-/
abbrev SessionM (α : Type) [Storage α] :=
  ReaderT (Session α) IO

/--
`Ops` instance for the eager Torch-style runtime. Each operator is recorded at once on the hidden
mutable tape of the `Session` it reads: `detach` by `Session.detach`, every other
operator by `Session.apply` under its selected capsule, whose outputs it returns.

`updateBuffers?` reads each parameter among its inputs at the parameter's own current value, not
at the recorded leaf, which under mixed precision is the compute-format copy; a stale host copy is
synchronized first (`Param.syncToHost`). A value that is not a parameter is read as recorded. It
writes the updated values back to the state tensors whose role is a buffer (`StateRole.buffer`),
never to a trainable or frozen parameter. While the session has a sink
(`Session.State.bufferSink`), it instead hands the update to the sink as a `Session.BufferUpdate`
and writes nothing. With a sink the forward reads only the values that are not parameters, since a
reset of the tape drops them; a parameter is read when the sink runs the update, and only if the
sink's `read` returns no value for it, so a parameter whose value the sink supplies is not fetched
again.
-/
instance instOpsSessionM {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    Ops (SessionM α) α where
  Ref := fun s => TensorRef α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  observe := fun x session => do return (← session.getValue x).item
  updateBuffers? := some fun roles refs input update session => do
    let parameters ← session.paramsByLeaf.get
    -- How each value the update starts from is read. A parameter is read at its current value,
    -- with a stale host copy synchronized first. Under mixed precision the recorded leaf is the
    -- compute-format copy, so reading it would make a step depend on whether the parameters had
    -- been read back. A value that is not a parameter is read now, as recorded.
    let rec readersOf : {ss : List Shape} → Pack (TensorRef α) ss →
        IO (Pack (fun s => IO (Tensor α s)) ss)
      | [], .nil => pure .nil
      | shape :: _, .cons ref rest => do
          session.validateTensorRef ref
          let reader : IO (Tensor α shape) ← match parameters[ref.id]? with
            | some parameter => pure do
                Param.syncToHost parameter.param
                let value ← parameter.get
                if h : value.shape = shape then pure (value.cast h)
                else throw <| IO.userError "buffer update: state shape mismatch"
            | none => do
                let value ← session.getValue ref
                pure (pure value)
          pure (.cons reader (← readersOf rest))
    let rec readAll : {ss : List Shape} → Pack (fun s => IO (Tensor α s)) ss → IO (TensorPack α ss)
      | [], .nil => pure .nil
      | _ :: _, .cons reader rest => do pure (.cons (← reader) (← readAll rest))
    -- Before anything is read or written: inside a replay region the update does not run.
    session.noteBufferUpdate
    let readers ← readersOf refs
    let x ← session.getValue input
    -- Hand `put` each new value of a buffer, with its position.
    let rec write : {ss : List Shape} → StateRoles ss → Pack (TensorRef α) ss → TensorPack α ss →
        Nat → (Nat → SomeParam α → SomeTensor α → IO Unit) → IO Unit
      | [], .nil, .nil, .nil, _, _ => pure ()
      | _ :: _, .cons role roles, .cons ref rest, .cons value values, i, put => do
          if role == .buffer then
            if let some parameter := parameters[ref.id]? then
              put i parameter (SomeTensor.ofTensor value)
          write roles rest values (i + 1) put
    match ← session.bufferSink.get with
    | none =>
      write roles refs (← update (← readAll readers) x) 0 fun _ parameter value =>
        parameter.set value
    | some sink =>
      let rec storagesOf : {ss : List Shape} → Pack (TensorRef α) ss →
          List (Option (Param.Cells α))
        | [], .nil => []
        | _ :: _, .cons ref rest => (parameters[ref.id]?.map (·.cells)) :: storagesOf rest
      -- The values the update starts from: the one `lookup` returns, else the one `readers`
      -- reads, a parameter being read only now.
      let rec reread : {ss : List Shape} → Pack (fun s => IO (Tensor α s)) ss → Nat →
          (Nat → IO (Option (SomeTensor α))) → IO (TensorPack α ss)
        | [], .nil, _, _ => pure .nil
        | shape :: _, .cons reader rest, i, lookup => do
          let value ← match ← lookup i with
            | some stored =>
              if h : stored.shape = shape then pure (stored.cast h)
              else throw <| IO.userError "buffer update: state shape mismatch"
            | none => reader
          pure (.cons value (← reread rest (i + 1) lookup))
      sink
        { storages := storagesOf refs
          run := fun lookup put => do
            write roles refs (← update (← reread readers 0 lookup) x) 0 fun i _ value =>
              put i value }
  applyAll := fun {ins outs} op [supported : Op.Supported α op] args sess =>
    match ins, outs, op, args with
    | _, _, .detach (s := s), (x, ()) => do
      letI := supported.caps
      let tag := (Op.encode ⟨_, _, Op.detach (s := s)⟩).tag
      Profiler.op tag [.detached s] [.value s] (fun _ => sess.profilerTags)
        (fun _ => (Op.detach (s := s)).work)
        (do return (← Session.detach (α := α) sess (sh := s) x (name := some tag), ()))
        (fun (y, ()) => some y.id) (device := sess.options.isCUDA)
        (scalarBytes := Session.profilerScalarBytes α)
    | ins, outs, op, args => do
        letI := supported.caps
        let tag := (Op.encode ⟨ins, _, op⟩).tag
        Profiler.op tag ins outs (fun _ => sess.profilerTags) (fun _ => op.work)
          (do sess.apply tag op (← Session.Args.ofPorts sess ins args))
          (Port.Outs.firstNode outs) (device := sess.options.isCUDA)
          (scalarBytes := Session.profilerScalarBytes α)
  applyRandom := fun {ins s} op seed args sess => do
    letI : Op.Capabilities α := Op.Need.Supplied.empty.caps
    let tag := (Op.encode ⟨ins, _, op.at 0⟩).tag
    Profiler.op tag ins [.value s] (fun _ => sess.profilerTags) (fun _ => (op.at 0).work)
      (do return (← sess.applyRandom tag op.at seed (← Session.Args.ofPorts sess ins args)).1)
      (fun y => some y.id) (device := sess.options.isCUDA)
      (scalarBytes := Session.profilerScalarBytes α)
  atomic := fun act sess => Session.atomic sess (act sess)
  const := fun {s} t => fun sess => Session.const (α := α) sess (sh := s) t

end TorchLean

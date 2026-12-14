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
def Port.Outs.firstNode {α : Type} {Data : (β : Type) → [Storage β] → Shape → Type} :
    (ps : List Port) → Port.Outs (TensorRef α) ps Data → Option Nat
  | [], () => none
  | ⟨.value, _⟩ :: _, (x, _) => some x.id
  | ⟨.frozen, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.detached, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.index _, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.bool, _⟩ :: ps, (_, xs) => firstNode ps xs
  | ⟨.integer _ _, _⟩ :: ps, (_, xs) => firstNode ps xs

/-- The data of an index, Boolean or integer port in an eager `Ops` program (`Ops.DataRef` of
`SessionM`): the recorded node that holds it, if any (`ref?`), and a host read of its entries
(`read`). An output of an operator is its node, read back on demand (`Session.getData`, a download
on CUDA); `Ops.dataConst` and a pure map of data (`Ops.mapData`) are host data, whose read applies
the map to the read of the data it maps. An operator reads its data at the node when there is one,
so a comparison's mask stays on the tape, and through `read` otherwise. -/
structure Session.Data (α : Type) [Storage α] (β : Type) [Storage β] (s : Shape) where
  /-- The node that holds the data, `none` for host data. -/
  ref? : Option (TensorRef β s) := none
  /-- The entries, read on the host. -/
  read : Session α → IO (Tensor β s)

namespace Session.Data

variable {α : Type} [Storage α]

/-- Host data. -/
def host {β : Type} [Storage β] {s : Shape} (x : Tensor β s) : Session.Data α β s :=
  { read := fun _ => pure x }

/-- The data as an argument of a session (`Session.Args`): its node, or its entries read now. -/
def resolve {β : Type} [Storage β] {s : Shape} (session : Session α) (d : Session.Data α β s) :
    IO (Port.FrozenArg (TensorRef β) (Tensor β ·) s) :=
  match d.ref? with
  | some r => pure (.ref r)
  | none => .data <$> d.read session

/-- The output of a session at port `p` as data of an `Ops` program: a recorded node, read back
with `Session.getData` at `p`, or host data. -/
def ofOutput [TensorTransfer α] : (p : Port) →
    Port.Slot (fun _ => Unit) (fun _ => Unit) (fun _ => Unit)
      (fun β _ s => Port.FrozenArg (TensorRef β) (Tensor β ·) s) p →
    Port.Slot (fun _ => Unit) (fun _ => Unit) (fun _ => Unit) (Session.Data α) p
  | ⟨.value, _⟩, _ | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ => ()
  | ⟨.index b, s⟩, x => match x with
    | .data x => host x
    | .ref r => { ref? := some r, read := fun session =>
        session.getData ⟨.index b, s⟩ r.id r.identity? }
  | ⟨.bool, s⟩, x => match x with
    | .data x => host x
    | .ref r => { ref? := some r, read := fun session =>
        session.getData ⟨.bool, s⟩ r.id r.identity? }
  | ⟨.integer signed width, s⟩, x => match x with
    | .data x => host x
    | .ref r => { ref? := some r, read := fun session =>
        session.getData ⟨.integer signed width, s⟩ r.id r.identity? }

end Session.Data

/-- The session's arguments of a model's call: frozen data and data are resolved
(`Session.Data.resolve`: a node stays a reference, host data is read), and every other argument,
a frozen reference included, is passed as it is. -/
def Session.Args.ofPorts {α : Type} [Storage α] (session : Session α) (ps : List Port)
    (args : Port.Args (TensorRef α) (Port.FrozenArg (TensorRef α) (Session.Data α α)) ps
      (Session.Data α)) : IO (Session.Args α ps) :=
  List.TProd.mapM (Port.Slot.mapM (value' := TensorRef α)
    (frozen' := Port.FrozenArg (TensorRef α) (Tensor α ·)) (detached' := TensorRef α)
    (data' := fun β _ s => Port.FrozenArg (TensorRef β) (Tensor β ·) s) (fun x => pure x)
    (fun x => match x with
      | .data x => x.resolve session
      | .ref x => pure (.ref x))
    (fun x => pure x) (fun x => x.resolve session)) ps args

/-- The outputs of a session as the outputs of an `Ops` program (`Session.Data.ofOutput` at each
index, Boolean or integer output). -/
def Session.Outs.toData {α : Type} [Storage α] [TensorTransfer α] (ps : List Port)
    (outs : Session.Outs α ps) : Port.Outs (TensorRef α) ps (Session.Data α) :=
  List.TProd.map (fun p x => match p, x with
    | ⟨.value, _⟩, x => x
    | ⟨.frozen, _⟩, _ | ⟨.detached, _⟩, _ => ()
    | ⟨.index b, s⟩, x => Session.Data.ofOutput ⟨.index b, s⟩ x
    | ⟨.bool, s⟩, x => Session.Data.ofOutput ⟨.bool, s⟩ x
    | ⟨.integer signed width, s⟩, x => Session.Data.ofOutput ⟨.integer signed width, s⟩ x)
    ps outs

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

`updateBuffers?` runs a layer's buffer update with this instance's own operators, on the session's
device, outside differentiation: the update's operators are recorded on the tape after the forward,
and no gradient reaches them. It reads each parameter among the state at the parameter's own current
value (`Session.current`), not at the recorded leaf, which under mixed precision is the
compute-format copy; a value that is not a parameter is read as recorded. The update's host reads
(`read`) of a parameter's value return the parameter's host copy, synchronized from the device the
first time and kept afterwards, so a value the update never changes, such as BatchNorm's momentum,
is read back once per run rather than once per step; any other reference is read back. Under mixed
precision the input is read in the session's own dtype. The hook installs the results at the state
positions whose role is a buffer (`StateRole.buffer`) in the parameter's storage, on the device of a
CUDA session (`SomeParam.setCUDA`), never at a trainable or frozen parameter, and leaves a buffer
whose result is the value it read as it is. Inside a replay region (`Session.replayed`) its
operators are calls of the region like the forward's, and each write is noted in
`Session.regionWrites`, which the trainer settles or undoes when the region closes
(`Session.endRegionWrites`). While the session has a sink
(`Session.State.bufferSink`), it instead hands the update to the sink as a `Session.BufferUpdate`
and writes nothing. With a sink the forward keeps only the input and the values that are not
parameters, off the tape (`Session.store`), since a reset of the tape drops them; a parameter is
read when the sink runs the update, and only if the sink's `read` returns no value for it, so a
parameter whose value the sink supplies is not fetched again. The sink's run records the update on
the session's tape, then reads back each buffer's new value for its `write`.
-/
instance instOpsSessionM {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    Ops (SessionM α) α where
  Ref := fun s => TensorRef α s
  DataRef := Session.Data α
  dataConst := Session.Data.host
  mapData := fun f x => { read := fun session => f <$> x.read session }
  observe := fun x session => do return (← session.getValue x).item
  updateBuffers? := some fun {ss s} roles refs input update session => do
    let parameters ← session.paramsByLeaf.get
    -- Before anything is read or written: inside a replay region an update for a sink does not run.
    session.noteBufferUpdate
    discard <| Pack.mapM (G := fun _ => Unit) (fun ref => session.validateTensorRef ref) refs
    -- The parameter at each state position, if it holds one.
    let owners : List (Option (SomeParam α)) :=
      (Pack.toArray (Pack.map (G := fun _ => Option (SomeParam α))
        (fun ref => parameters[ref.id]?) refs)).toList
    -- A parameter's current value as a node of the update, with its shape checked.
    let currentOf {sh : Shape} (owner : SomeParam α) : IO (TensorRef α sh) := do
      if h : owner.shape = sh then session.current (h ▸ owner.param)
      else throw <| IO.userError "buffer update: state shape mismatch"
    -- The input in the session's own dtype: under mixed precision it was computed in the
    -- compute format.
    let inputOf : IO (TensorRef α s) := do
      if session.options.isCUDA && session.options.computeDType?.isSome then
        let v ← session.cudaValue input
        let dtype ← TensorTransfer.dtype (α := α)
        session.record (.device { shape := v.shape, buffer := LibTorch.Buffer.cast v.buffer dtype })
      else pure input
    -- The host value of a reference: for a node the update read from a parameter, or from a value
    -- the sink supplied, that value (a parameter's host copy, synchronized once and then kept);
    -- otherwise the recorded value, read back.
    let readOf (hosts : Std.HashMap Nat (IO (SomeTensor α))) {sh : Shape} (ref : TensorRef α sh) :
        SessionM α (Tensor α sh) := fun session => do
      match hosts[ref.id]? with
      | some value => do
          let v ← value
          if h : v.shape = sh then pure (v.cast h)
          else throw <| IO.userError "buffer update: state shape mismatch"
      | none => session.getValue ref
    -- Run the update on `reads` and `x`, then hand `put` each buffer's new result with its
    -- position and parameter, skipping a result that is the value the update read there.
    let runUpdate (reads : Pack (TensorRef α) ss) (hosts : Std.HashMap Nat (IO (SomeTensor α)))
        (x : TensorRef α s)
        (put : Nat → SomeParam α → (sh : Shape) → TensorRef α sh → IO Unit) : IO Unit := do
      let results ← (update (fun {β} (act : IO β) => (monadLift act : SessionM α β))
        (readOf hosts) reads x).run session
      let rec write : {ss : List Shape} → StateRoles ss → Pack (TensorRef α) ss →
          Pack (TensorRef α) ss → List (Option (SomeParam α)) → Nat → IO Unit
        | [], .nil, .nil, .nil, _, _ => pure ()
        | sh :: _, .cons role roles, .cons read reads, .cons result results, owner :: owners,
            i => do
            if role == .buffer && result.id != read.id then
              if let some parameter := owner then put i parameter sh result
            write roles reads results owners (i + 1)
        | _ :: _, .cons _ roles, .cons _ reads, .cons _ results, [], i =>
            write roles reads results [] (i + 1)
      write roles reads results owners 0
    -- A parameter's host value, synchronized from its device once and then kept with its device
    -- copy, which the buffer update does not replace when it leaves the value as it was.
    let hostOf (parameter : SomeParam α) : IO (SomeTensor α) := do
      Param.syncToHost parameter.param
      pure (SomeTensor.ofTensor (← Param.getHostValue parameter.param))
    match ← session.bufferSink.get with
    | none =>
      let rec readsOf : {ss : List Shape} → Pack (TensorRef α) ss → List (Option (SomeParam α)) →
          IO (Pack (TensorRef α) ss × List (Nat × IO (SomeTensor α)))
        | [], .nil, _ => pure (.nil, [])
        | _ :: _, .cons ref rest, owner :: owners => do
            let (read, host) ← match owner with
              | some parameter => do
                  let read ← currentOf parameter
                  pure (read, [(read.id, hostOf parameter)])
              | none => pure (ref, [])
            let (reads, hosts) ← readsOf rest owners
            pure (.cons read reads, host ++ hosts)
        | _ :: _, .cons ref rest, [] => do
            let (reads, hosts) ← readsOf rest []
            pure (.cons ref reads, hosts)
      let (reads, hosts) ← readsOf refs owners
      runUpdate reads (Std.HashMap.ofList hosts) (← inputOf) fun _ parameter _ result => do
        if session.options.isCUDA then
          let v ← session.cudaValue result
          if ← session.replayed.get then
            -- Inside a replay region: note how to undo the write and how to settle it outside.
            let before ← parameter.param.residency.get
            session.regionWrites.modify (·.push
              (parameter.cells, parameter.param.residency.set before, do
                let value ← Param.getCUDAValue parameter.param
                parameter.setCUDA { value with buffer := LibTorch.Buffer.clone value.buffer }))
          parameter.setCUDA { shape := v.shape, buffer := LibTorch.Buffer.copy v.buffer }
        else
          parameter.set (SomeTensor.ofTensor (← session.getValue result))
    | some sink =>
      -- Kept off the tape now: the input and each value that is not a parameter.
      let x ← session.store (← inputOf)
      let rec keep : {ss : List Shape} → Pack (TensorRef α) ss → List (Option (SomeParam α)) →
          IO (Pack (fun sh => Option (Session.Stored α sh)) ss)
        | [], .nil, _ => pure .nil
        | _ :: _, .cons ref rest, owner :: owners => do
            let kept ← if owner.isSome then pure none else some <$> session.store ref
            pure (.cons kept (← keep rest owners))
        | _ :: _, .cons ref rest, [] => do
            pure (.cons (some (← session.store ref)) (← keep rest []))
      let kept ← keep refs owners
      sink
        { storages := owners.map (·.map (·.cells))
          run := fun lookup put => do
            -- The value at each position: the one `lookup` returns, else a kept value, else the
            -- parameter's current value, a parameter being read only now.
            let rec sinkReadsOf : {ss : List Shape} →
                Pack (fun sh => Option (Session.Stored α sh)) ss →
                List (Option (SomeParam α)) → Nat →
                IO (Pack (TensorRef α) ss × List (Nat × IO (SomeTensor α)))
              | [], .nil, _, _ => pure (.nil, [])
              | sh :: _, .cons kept rest, owners, i => do
                  let (read, host) ← match ← lookup i, kept, owners.head?.join with
                    | some stored, _, _ =>
                        if h : stored.shape = sh then do
                          let read ← session.record (.host (stored.cast h))
                          pure (read, [(read.id, pure stored)])
                        else throw <| IO.userError "buffer update: state shape mismatch"
                    | none, some value, _ => do pure (← session.record value, [])
                    | none, none, some parameter => do
                        let read ← currentOf parameter
                        pure (read, [(read.id, hostOf parameter)])
                    | none, none, none => throw <| IO.userError "buffer update: no value to read"
                  let (reads, hosts) ← sinkReadsOf rest owners.tail (i + 1)
                  pure (.cons read reads, host ++ hosts)
            let (reads, hosts) ← sinkReadsOf kept owners 0
            runUpdate reads (Std.HashMap.ofList hosts) (← session.record x) fun i _ sh result => do
              put i (SomeTensor.ofTensor (← session.getValue (sh := sh) result)) }
  rescaledMoments? := some fun {c n} x mean variance session => do
    unless session.options.isCUDA do return none
    let x ← session.cudaValue x
    let mean ← session.cudaValue mean
    let variance ← session.cudaValue variance
    if LibTorch.Buffer.dtype x.buffer == .encoded then return none
    let (mean, variance) := LibTorch.Buffer.rescaledMoments x.buffer mean.buffer variance.buffer
      c.toUInt64 n.toUInt64
    return some (← session.record (sh := [c]) (.device { shape := [c], buffer := mean }),
      ← session.record (sh := [c]) (.device { shape := [c], buffer := variance }))
  applyAll := fun {ins outs} op [supported : Op.Supported α op] args sess =>
    match ins, outs, op, args with
    | _, _, .detach (s := s), (x, ()) => do
      letI := supported.caps
      let tag := (Op.detach (s := s)).tag
      Profiler.op tag [.detached s] [.value s] (fun _ => sess.profilerTags)
        (fun _ => (Op.detach (s := s)).work)
        (do return (← Session.detach (α := α) sess (sh := s) x (name := some tag), ()))
        (fun (y, ()) => some y.id) (device := sess.options.isCUDA)
        (scalarBytes := Session.profilerScalarBytes α)
    | ins, outs, op, args => do
        letI := supported.caps
        let tag := op.tag
        Profiler.op tag ins outs (fun _ => sess.profilerTags) (fun _ => op.work)
          (do
            let ys ← sess.apply tag op (← Session.Args.ofPorts sess ins args)
            return Session.Outs.toData outs ys)
          (Port.Outs.firstNode outs) (device := sess.options.isCUDA)
          (scalarBytes := Session.profilerScalarBytes α)
  applyRandom := fun {ins s} op seed args sess => do
    letI : Op.Capabilities α := Op.Need.Supplied.empty.caps
    let tag := (op.at 0).tag
    Profiler.op tag ins [.value s] (fun _ => sess.profilerTags) (fun _ => (op.at 0).work)
      (do return (← sess.applyRandom tag op.at seed (← Session.Args.ofPorts sess ins args)).1)
      (fun y => some y.id) (device := sess.options.isCUDA)
      (scalarBytes := Session.profilerScalarBytes α)
  atomic := fun act sess => Session.atomic sess (act sess)
  fail := fun message _ => throw (IO.userError message)
  const := fun {s} t => fun sess => Session.const (α := α) sess (sh := s) t

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Run
public import TorchLeanExamples.Quickstart.MLP
public import TorchLeanTest.Harness
public import TorchLeanTest.Harness.Sequence

/-!
# Profiler checks on the trainer

Checks of the automatic spans of TorchLean's own code (`Profiler.op` in the eager `Ops`
instance, the step span of every `Trainer.Stepper`, the phases of the eager trainer and of the
training loops, and `Profiler.step` at the end of each iteration) on the quickstart MLP trained on
the CPU with `Session.Samples.runSteps`, under `Profiler.run`.

- The tree: one root span of kind `step` per step, carrying its index; inside each, one
  `forward`, one `backward` and one `finish` phase per sample and one `update` phase, and nothing
  else; every operator span inside a step lies inside a `forward` phase, each forward holds the
  same number of operator spans, and the rows of `linear`, `relu` and `mseLoss` have the calls
  that number gives. Inside each `backward` phase, one span of kind `backward` per node the CPU
  sweep visits (`Session.backwardDenseAll`), the same number in every phase, and no backward span
  elsewhere; in each step the backward spans of operator nodes have the names of the step's
  operator spans, each linked to the operator span of its node. Checked with batches of five
  samples (`Runner.step`) and of one sample (`nn.ObjectiveModule.step`), with no issue.
- Determinism: two profiled runs, after one that warms the process up, have the same rows, each
  with the same calls and heartbeats, so a comparison with zero tolerance passes on both.
- Profiling changes no bit: the run checkpoint (`Session.encodeRun`, parameters, optimizer state,
  random counter and steps) after six profiled steps equals the one after six unprofiled steps,
  and a profiled session that continues an unprofiled run's checkpoint (`Session.installRun`,
  which rejects other settings) ends where the unprofiled run ends.
- The operators' static cost (`Op.work`): every operator span has FLOPs and the bytes of its
  ports, every operator row the sum of its spans' FLOPs, and the two linear layers cost 32 and 16
  FLOPs per sample.
- With `ops := false` no operator span is recorded, with `shapes := false` no operator key
  carries shapes, and with `backward := false` no backward span.
- The CPU session's sweep with backward spans (`runDense`): the output and the gradients of the
  quickstart MLP's state and input under `Session.backwardDenseAll`
  (`Harness.Sequence.tapeGradients`) have the bits of the unprofiled sweep, with and without
  `backward`. With it, there is one backward span per operator span, of the same name and linked
  to it, and one per state tensor and the input; without it, none.
- Backward spans (`runSweep`): the sweep of `Tape.backwardDense` on a six-node tape of integers,
  lifted to `ExceptT String IO` with each pullback in `Profiler.backwardOf` (`Tape.Sweep.around`, as
  `LibTorch.Tape.backwardSparse` runs it on CUDA), gives the gradients of the plain sweep and its
  error on a tape whose pullback fails, recorded or not. It records one backward span per node
  the sweep visits, in the order it visits them, each named by its node and linked to that node's
  forward span; nothing for the node that requires no gradient or the one the seed never
  reaches; and nothing with `backward := false`.
- A pure pullback in a backward span (`runHeavy`): a node whose pullback does pure work of
  `200000` iterations, swept through `Profiler.backwardOf` as the CPU session sweeps, has at least
  that many heartbeats in its backward span, and the span around the sweep less than a tenth of
  them, so the work is inside the span.
- The update count (`runCount`): `runSteps` returns the updates it took: `steps` without a batch
  order, and the smaller of `steps` and the file's minibatches with one.

These cover this model, these batch sizes, this tape and the CPU; the CUDA checks cover the
device.
-/

@[expose] public section

namespace TorchLeanTest.Profiler.Trainer

open TorchLean TorchLean.Profiler TorchLeanExamples
open TorchLeanTest.Harness (expect)

/-- The quickstart MLP with Adam, on the CPU. -/
def trainer : TorchLean.Trainer [2] [1] :=
  Trainer.create Quickstart.MLP.model { objective := .mse, optimizer := optim.adam { lr := 0.03 } }

/-- Take `steps` steps of `samplesPerStep` samples of the quickstart dataset on `session`, the
batches cycling from the first sample, or those of `batchOrder?`; return the updates taken. -/
def trainCounted (session : Trainer.Session trainer) (steps samplesPerStep : Nat)
    (batchOrder? : Option System.FilePath := none) : IO Nat := do
  let samples ← session.bind Quickstart.MLP.dataset
  samples.runSteps { steps, samplesPerStep, batchOrder? } fun _ _ => pure ()

/-- `trainCounted` without a batch order, for the profiled runs. -/
def train (session : Trainer.Session trainer) (steps samplesPerStep : Nat) : IO Unit :=
  discard <| trainCounted session steps samplesPerStep

/-- `runSteps` takes `--steps` updates, or the batch order's groups when there are fewer. -/
def runCount : IO Unit := do
  let (handle, path) ← IO.FS.createTempFile
  -- Two minibatches of five samples: indices 0 to 9 as little-endian `uint32`.
  handle.write <| ByteArray.mk <| (Array.range 10).flatMap fun i => #[i.toUInt8, 0, 0, 0]
  handle.flush
  let plain ← trainCounted (← trainer.open) 6 5
  let ordered ← trainCounted (← trainer.open) 6 5 (batchOrder? := some path)
  let shorter ← trainCounted (← trainer.open) 1 5 (batchOrder? := some path)
  IO.FS.removeFile path
  expect s!"runSteps counts: {plain}, {ordered}, {shorter}"
    (plain == 6 && ordered == 2 && shorter == 1)

/-- The one report of a profiled run of `action` under `config`. -/
def profiled (action : IO Unit) (config : Config := {}) : IO Report := do
  let ((), reports) ← Profiler.run config action
  match reports.toList with
  | [r] => pure r
  | rs => throw <| IO.userError s!"expected one capture, got {rs.length}"

/-- The events of `r` by thread and index. -/
def byIndex (r : Report) : Std.HashMap (UInt64 × Nat) (Event Key) :=
  r.events.foldl (fun m e => m.insert (e.thread, e.index) e) {}

/-- The kinds and names of the spans enclosing `e`, the innermost first. -/
partial def ancestors (m : Std.HashMap (UInt64 × Nat) (Event Key)) (e : Event Key) :
    List (Event Key) :=
  match e.parent.bind fun i => m[(e.thread, i)]? with
  | some p => p :: ancestors m p
  | none => []

/-- The failures of the tree of a run of `steps` steps of `samplesPerStep` samples. -/
def treeFailures (r : Report) (steps samplesPerStep : Nat) : List String := Id.run do
  let m := byIndex r
  let es := r.events.toList
  let mut bad := []
  let stepSpans := es.filter (·.key.kind == .step)
  unless stepSpans.map (·.step) == (List.range steps).map some do
    bad := s!"step spans {stepSpans.map (·.step)}" :: bad
  unless stepSpans.all (·.parent.isNone) do bad := "a step span is not a root" :: bad
  for s in stepSpans do
    let children := es.filter fun e => e.thread == s.thread && e.parent == some s.index
    let count (name : String) := (children.filter (·.key.name == name)).length
    unless children.all (·.key.kind == .phase) && count "forward" == samplesPerStep &&
        count "backward" == samplesPerStep && count "finish" == samplesPerStep &&
        count "update" == 1 && children.length == 3 * samplesPerStep + 1 do
      bad := s!"children of step {s.step}: {children.map (·.key.name)}" :: bad
  let inSteps := es.filter fun e => e.key.kind == .op && (ancestors m e).any (·.key.kind == .step)
  unless inSteps.all fun e => (ancestors m e).any (·.key.name == "forward") do
    bad := "an operator span in a step outside a forward phase" :: bad
  let forwards := es.filter fun e =>
    e.key.name == "forward" && (ancestors m e).any (·.key.kind == .step)
  let opsIn (f : Event Key) := (inSteps.filter fun e => (ancestors m e).any (·.index == f.index))
  let perForward := forwards.map fun f => (opsIn f).length
  unless perForward.all (· == perForward.headD 0) && perForward.headD 0 > 0 do
    bad := s!"operator spans per forward {perForward}" :: bad
  -- Each named operator runs the same number of times in every forward.
  for name in ["linear", "relu", "mseLoss"] do
    let per := forwards.map fun f => ((opsIn f).filter (·.key.name == name)).length
    unless per.all (· == per.headD 0) && per.headD 0 > 0 do
      bad := s!"{name} spans per forward {per} in {(forwards.head?.map opsIn).getD []
        |>.map (·.key.name)}" :: bad
    let row := r.summary.rows.filter fun row => row.key.kind == .op && row.key.name == name
    let calls := (row.map (·.totals.calls)).sum
    unless calls ≥ steps * samplesPerStep * per.headD 0 do
      bad := s!"{name} rows have {calls} calls" :: bad
  -- Each node the CPU sweep visits runs in a backward span inside a backward phase.
  let parentOf (e : Event Key) := e.parent.bind fun i => m[(e.thread, i)]?
  unless es.all fun e => e.key.kind != .backward ||
      (parentOf e).any fun p => p.key.kind == .phase && p.key.name == "backward" do
    bad := "a backward span outside a backward phase" :: bad
  let backwards := es.filter fun e =>
    e.key.kind == .phase && e.key.name == "backward" && (ancestors m e).any (·.key.kind == .step)
  let perBackward := backwards.map fun b => (es.filter fun e =>
    e.key.kind == .backward && (parentOf e).any (·.index == b.index)).length
  unless perBackward.all (· == perBackward.headD 0) && perBackward.headD 0 > 0 do
    bad := s!"backward spans per backward phase {perBackward}" :: bad
  -- In each step the operator nodes' backward spans are those of the step's operators, linked to
  -- the last operator span of their node before them (each sample's recording reuses node ids).
  let forwardOf (e : Event Key) := inSteps.foldl (init := none) fun best f =>
    if f.thread == e.thread && f.node == e.node && f.index < e.index &&
        best.all (·.index < f.index) then some f else best
  for s in stepSpans do
    let within (e : Event Key) := (ancestors m e).any (·.index == s.index)
    let names (l : List (Event Key)) := (l.map (·.key.name)).mergeSort (· ≤ ·)
    let backs := es.filter fun e => e.key.kind == .backward && within e && (forwardOf e).isSome
    unless names backs == names (inSteps.filter within) do
      bad := s!"backward spans of step {s.step}: {names backs}" :: bad
    unless backs.all fun e => (forwardOf e).any fun f =>
        f.key.name == e.key.name && e.link == some (f.thread, f.index) do
      bad := s!"backward spans of step {s.step} not linked to their operator spans" :: bad
  unless r.issues == [] do bad := s!"issues {r.issues.length}" :: bad
  return bad

/-- The rows of a summary with their calls and heartbeats, by key. -/
def fingerprint (r : Report) : List (Key × Nat × Nat) :=
  (r.summary.rows.map fun row => (row.key, row.totals.calls, row.totals.beats)).mergeSort
    fun a b => compare a.1 b.1 != .gt

/-! ## Backward spans -/

/-- An integer as a tape value of shape `[]`. -/
structure Val where
  /-- The integer. -/
  x : Int
  deriving BEq, Repr

instance : GradValue Val where
  shape _ := []
  retag g _ _ := g
  add a b := pure ⟨a.x + b.x⟩

/-- A node named `name` with value `x` reading `parents`, whose pullback is `pull`. -/
def node (name : String) (x : Int) (parents : Array Nat := #[])
    (pull : Val → Result (Array (Nat × Val)) := fun _ => pure #[]) (requiresGrad := true) :
    Tape.Node Val :=
  { name := some name, value := ⟨x⟩, parents, requiresGrad, backward := pull }

/-- `2 * 3 + 1` with a constant `1` that requires no gradient and a node `5` the output does not
read; `fail` makes the pullback of the sum fail. -/
def sweepTape (fail : Bool) : Tape Val := { nodes := #[
  node "x" 2,
  node "y" 3,
  node "mul" 6 #[0, 1] fun d => pure #[(0, ⟨d.x * 3⟩), (1, ⟨d.x * 2⟩)],
  node "one" 1 (requiresGrad := false),
  node "add" 7 #[2, 3] fun d => if fail then throw "boom" else pure #[(0, d), (1, d)],
  node "z" 5] }

/-- The seed `1` at the sum, node 4. -/
def seed : Array (Option Val) := #[none, none, none, none, some ⟨1⟩, none]

/-- The sweep of `Tape.backwardDense` on `t`, lifted to `ExceptT String IO`, with each pullback in
a backward span. -/
def profiledSweep (t : Tape Val) : ExceptT String IO (Array (Option Val)) :=
  (((Tape.denseSweep t).lift (n := ExceptT String IO)).around fun id n pull =>
    Profiler.backwardOf id n.label pull).run t t.nodes.size seed

/-- Whether two sweep results are equal. -/
def same : Except String (Array (Option Val)) → Except String (Array (Option Val)) → Bool
  | .ok a, .ok b => a == b
  | .error a, .error b => a == b
  | _, _ => false

/-- The backward-span checks of the module docstring. -/
def runSweep : IO Unit := do
  for fail in [false, true] do
    let t := sweepTape fail
    let plain := (Tape.denseSweep t).run t t.nodes.size seed
    expect s!"the plain sweep (fail {fail})" (same plain
      (if fail then .error "boom" else .ok #[some ⟨3⟩, some ⟨2⟩, some ⟨1⟩, none, some ⟨1⟩, none]))
    expect s!"the wrapped sweep without a capture (fail {fail})"
      (same plain (← (profiledSweep t).run))
    for backward in [true, false] do
      let out ← IO.mkRef (Except.error "not run")
      let r ← profiled (config := { backward }) do
        for i in [0:t.nodes.size] do
          Profiler.scope { kind := .op, name := s!"forward {i}" } (pure ())
            (node := fun _ => some i)
        out.set (← (profiledSweep t).run)
      expect s!"the wrapped sweep in a capture (fail {fail}, backward {backward})"
        (same plain (← out.get))
      let spans := r.events.toList.filter (·.key.kind == .backward) |>.mergeSort
        fun a b => a.index ≤ b.index
      let forwardOf (i : Nat) :=
        r.events.toList.find? fun e => e.key.kind == .op && e.node == some i
      let expected := if !backward then [] else if fail then [(4, "add")]
        else [(4, "add"), (2, "mul"), (1, "y"), (0, "x")]
      expect s!"backward spans (fail {fail}, backward {backward}): \
        {spans.map fun e => (e.node, e.key.name)}"
        (spans.map (fun e => (e.node, e.key.name)) == expected.map fun (i, n) => (some i, n))
      expect s!"backward spans link to their forward spans (fail {fail})"
        (spans.all fun e => match e.node.bind forwardOf with
          | some f => e.link == some (f.thread, f.index) && f.index < e.index
          | none => false)
  IO.println "profiler backward: sweeps with and without spans give the same gradients"

/-- The sum of `3 k` for `k < n`, through two lists of `n` entries: pure work that allocates about
`2 n` times. -/
@[noinline] def heavySum (n : Nat) : Int := ((List.range n).map (Int.ofNat · * 3)).foldl (· + ·) 0

/-- A leaf and a node whose pure pullback adds `heavySum n` to its cotangent. -/
def heavyTape (n : Nat) : Tape Val :=
  { nodes := #[node "x" 1, node "heavy" 2 #[0] fun d => pure #[(0, ⟨d.x + heavySum n⟩)]] }

/-- A pure pullback lifted into `IO` runs inside its backward span (`Profiler.backwardOf`): the
heartbeats of its work are the span's, and the span around the sweep keeps almost none of them,
also when the compiler evaluates arguments before calls. -/
def runHeavy : IO Unit := do
  -- A size read at run time, so that `heavySum n` is not a closed term computed in advance.
  let n := 200000 + (← IO.monoNanosNow) % 2
  let t := heavyTape n
  let seed : Array (Option Val) := #[none, some ⟨1⟩]
  let sweep : ExceptT String IO (Array (Option Val)) :=
    (((Tape.denseSweep t).lift (n := ExceptT String IO)).around fun id nd pull =>
      Profiler.backwardOf id nd.label pull).run t t.nodes.size seed
  let ((), reports) ← TorchLean.Profiler.run {} do
    let r ← Profiler.scope { kind := .user, name := "sweep" } sweep.run
    expect s!"heavy sweep result" (match r with
      | .ok g => g[0]?.join.map (·.x) == some (heavySum n + 1)
      | .error _ => false)
  let some r := reports[0]? | throw (IO.userError "no capture")
  let find (kind : Kind) (name : String) :=
    r.events.find? fun e => e.key.kind == kind && e.key.name == name
  let (some heavy, some outer) := (find .backward "heavy", find .user "sweep")
    | throw (IO.userError "no heavy backward span")
  expect s!"the pullback's heartbeats in its span: {heavy.selfBeats} there, {outer.selfBeats} \
      around it" (heavy.selfBeats ≥ n && outer.selfBeats * 10 < heavy.selfBeats)
  IO.println s!"profiler pure pullback: {heavy.selfBeats} heartbeats inside its backward span"

/-- The bits of every entry of the tensors of a pack. -/
def packBits : {ss : List Shape} → TensorPack Float ss → List (Array UInt64)
  | [], .nil => []
  | _ :: _, .cons t ts => t.toArray.map Float.toBits :: packBits ts

/-- The CPU session's backward-span checks of the module docstring. -/
def runDense : IO Unit := do
  let model := nn.build 0 Quickstart.MLP.model
  let state := Harness.Sequence.seededPack 1 0 model.stateShapes
  let x := Harness.Sequence.seededTensor [2] 10
  let cotangent := Harness.Sequence.seededTensor [1] 20
  let gradients := Harness.Sequence.tapeGradients model state x cotangent
  let bits (r : Tensor Float [1] × TensorPack Float model.stateShapes × Tensor Float [2]) :=
    (r.1.toArray.map Float.toBits :: packBits r.2.1) ++ [r.2.2.toArray.map Float.toBits]
  let plain ← gradients
  for backward in [true, false] do
    let out ← IO.mkRef plain
    let r ← profiled (config := { backward }) do out.set (← gradients)
    expect s!"the CPU sweep with backward {backward} gives the bits of the plain sweep"
      (bits (← out.get) == bits plain)
    let es := r.events.toList
    let ops := es.filter (·.key.kind == .op)
    let backs := es.filter (·.key.kind == .backward)
    let forwardOf (e : Event Key) := ops.find? (·.node == e.node)
    let (linked, rest) := backs.partition fun e => (forwardOf e).isSome
    let names (l : List (Event Key)) := (l.map (·.key.name)).mergeSort (· ≤ ·)
    if backward then
      expect s!"one backward span per operator span: {names linked} and {names ops}"
        (!ops.isEmpty && names linked == names ops)
      expect "backward spans link to the operator spans of their nodes"
        (linked.all fun e => (forwardOf e).any fun f => e.link == some (f.thread, f.index))
      expect s!"one backward span per state tensor and the input: {names rest}"
        (rest.length == model.stateShapes.length + 1)
    else
      expect "no backward span without backward" backs.isEmpty
  IO.println s!"profiler CPU sweep: gradients with and without backward spans have the same bits"

/-- The checks of the module docstring. -/
def run : IO Unit := do
  runCount
  runSweep
  runHeavy
  runDense
  -- The tree, with batches of five and of one sample.
  for samplesPerStep in [5, 1] do
    let session ← trainer.open
    let r ← profiled (train session 6 samplesPerStep)
    let bad := treeFailures r 6 samplesPerStep
    expect s!"profiled tree with {samplesPerStep} samples per step: {bad}" bad.isEmpty
  -- Determinism, after a run that warms the process up.
  let once : IO Report := do profiled (train (← trainer.open) 4 5)
  discard once
  let first ← once
  let second ← once
  let differ := (fingerprint first).zip (fingerprint second) |>.filter fun (a, b) => a != b
  expect s!"two profiled runs have the same rows, calls and heartbeats: \
    {(fingerprint first).length} and {(fingerprint second).length} rows, differing \
    {differ.take 4 |>.map fun ((k, c, b), (_, c', b')) => (k.kind.name, k.name, c, c', b, b')}"
    (fingerprint first == fingerprint second)
  for metric in ["calls", "beats"] do
    let m ← IO.ofExcept (Metric.parse metric)
    let c := Comparison.of m {} first.summary second.summary
    expect s!"zero-tolerance comparison of {metric}" (!c.fails true true)
  -- Profiling changes no bit.
  let plain ← trainer.open
  train plain 6 5
  let traced ← trainer.open
  discard <| profiled (train traced 6 5)
  expect "profiled steps give the bits of unprofiled steps"
    ((← plain.encodeRun) == (← traced.encodeRun))
  -- A profiled session continues an unprofiled run.
  let before ← trainer.open
  train before 3 5
  let saved ← before.encodeRun
  train before 3 5
  let continued ← trainer.open
  discard <| profiled do
    discard <| continued.installRun saved
    train continued 3 5
  expect "a profiled session continues an unprofiled run's checkpoint"
    ((← before.encodeRun) == (← continued.encodeRun))
  -- The settings of the automatic spans.
  let r ← profiled (train (← trainer.open) 2 5) { ops := false }
  expect "no operator span without ops" (r.events.all (·.key.kind != .op))
  let r ← profiled (train (← trainer.open) 2 5) { backward := false }
  expect "no backward span without backward" (r.events.all (·.key.kind != .backward))
  let r ← profiled (train (← trainer.open) 2 5) { shapes := false }
  expect "operator spans without shapes"
    (r.events.any (·.key.kind == .op) &&
      r.events.all fun e => (e.key.tags.lookup .shapes).isNone)
  let r ← profiled (train (← trainer.open) 2 5)
  expect "operator spans with shapes and the session's tags"
    (r.events.all fun e => e.key.kind != .op ||
      ((e.key.tags.lookup .shapes).isSome && e.key.tags.lookup .device == some "cpu"))
  -- The operators' static cost: every operator span has FLOPs and the bytes of its ports, every
  -- operator row the sum of its spans' FLOPs, and a linear layer from `i` to `o` features costs
  -- `2 i o` per sample.
  let ops := r.events.toList.filter (·.key.kind == .op)
  expect "operator spans with FLOPs and bytes" (ops.all fun e => e.flops.isSome &&
    (e.counters.lookup .inputBytes).isSome && (e.counters.lookup .outputBytes).isSome)
  expect "operator rows add up the FLOPs of their spans"
    ((r.summary.rows.filter (·.key.kind == .op)).all fun row => row.flops ==
      some ((ops.filter (Key.group r.groupBy ·.key == row.key)).filterMap (·.flops)).sum)
  expect "linear FLOPs per sample"
    (((ops.filter (·.key.name == "linear")).filterMap (·.flops)).eraseDups.mergeSort (· ≤ ·) ==
      [16, 32])
  IO.println s!"profiler trainer: {r.events.size} spans in a two-step run, \
    {(r.summary.rows.filter (·.key.kind == .op)).length} operator rows"

end TorchLeanTest.Profiler.Trainer

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Capture
public import TorchLean.NN.Profiler.Compare
public import Lean.Data.Json.Parser
public import Lean.Data.Json.Printer

/-!
# Profiler Export

What the profiler writes and reads: the `Report` of one capture, its trace for Perfetto and
`chrome://tracing`, its summary file, its terminal table, and the comparison of two summary files
behind `profile compare`.

- A `Profile` is the content of a summary file: the capture's cycle and steps, the grouping, the
  `Build` it ran under, the settings it was recorded under (`Profile.capture`: the device timing,
  which spans and meters were recorded, and the devices it timed), the process's counters, the
  issues, and the `Summary` of its rows. A `Report` adds the events, the counter events, the
  threads and the process name of its trace. `Report.of` builds the report of a `Captured`.
- `Profile.toJson` writes a summary and `Profile.ofJson` reads one strictly: every field the
  writer emits is required (FLOPs and counters only where they were measured), unknown fields are
  rejected, numbers must be integers (and natural numbers where the field is one), every error
  names its JSON path, and the summary must pass `Summary.check`. A file that is read back
  therefore satisfies the laws that `check_summarize` proves for the summaries the profiler
  computes. Counters are written twice: as self readings under their names, and over whole events
  under `total_` followed by their names (`Totals.counters`, `Totals.totalCounters`). Encoder and
  decoder share the same tables: `Totals.columns` with its inverse `Totals.ofColumns`,
  `Row.statistics` with `Row.ofStatistics`, and the names of `Dim`, `Kind` and `Counter` with
  `ofName`. A LeanProfiler summary is rejected with a message that says what it is.
- `Report.trace` is the capture in the Trace Event format: an `X` event per span with its tags,
  heartbeats, FLOPs and counters as arguments, `M` events naming the process and threads, `C`
  events for counter readings, an `s`/`f` pair for each link (forward to backward, and attached
  tasks), and device spans on one track per device. Times are microseconds since the earliest
  reading of the capture, written as exact decimals (the nanoseconds as mantissa with exponent
  3, trailing zeros removed), so no precision is lost. No value is `null`.
- `Report.table` is the terminal table, sorted by any `Metric`, with each row labelled by its
  key's kind, name and tags (`Key.label`). A row whose device total time is within 10% of its host
  total time is marked `tracks-host` (`Row.tracksHost`): its device intervals follow the host's,
  so they include whatever the host did between the marks (launch gaps, or waiting for the
  device) and are not kernel time alone. The flag says nothing about which side waited.
- `compareFiles` and `route` run `profile compare`. They reject summaries with issues (unless
  `--allow-incomplete` is given), summaries of different builds, capture settings or devices, or
  with different numbers of steps (unless `--allow-mixed` is given), and summaries with different
  groupings. Otherwise they print the comparison, write it as JSON on request, and exit with 0
  when it passes and 1 when it fails. The exit code is 2 for bad arguments, for a file that
  cannot be read or written, and for summaries that must not be compared. No read or write error
  escapes `route`.

The summary round trip (writing a summary and reading it back) is tested on generated summaries,
not proved: Lean's JSON printer and parser are outside what this module proves.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

open Lean

/-! ## Reading JSON strictly -/

namespace Codec

/-- A natural number. -/
def nat (n : Nat) : Json := .num (JsonNumber.fromNat n)

/-- An integer. -/
def int (n : Int) : Json := .num (JsonNumber.fromInt n)

/-- Nanoseconds as microseconds, exactly: the mantissa is the nanoseconds, the exponent 3, less
the trailing zeros, so the number reads back as the same `JsonNumber`. -/
def micros (ns : Int) : Json :=
  if ns % 1000 == 0 then .num ⟨ns / 1000, 0⟩
  else if ns % 100 == 0 then .num ⟨ns / 100, 1⟩
  else if ns % 10 == 0 then .num ⟨ns / 10, 2⟩
  else .num ⟨ns, 3⟩

/-- `j` shown in an error message. -/
def brief (j : Json) : String :=
  let s := j.compress
  if s.length ≤ 60 then s else (s.take 57).toString ++ "..."

/-- The integer `j`, which must be written without a fraction. -/
def readInt (path : String) : Json → Except String Int
  | .num ⟨m, 0⟩ => .ok m
  | j => .error s!"{path}: expected an integer, found {brief j}"

/-- The natural number `j`. -/
def readNat (path : String) (j : Json) : Except String Nat := do
  let n ← readInt path j
  if n < 0 then throw s!"{path}: expected a natural number, found {n}"
  pure n.toNat

/-- The string `j`. -/
def readString (path : String) : Json → Except String String
  | .str s => .ok s
  | j => .error s!"{path}: expected a string, found {brief j}"

/-- The array `j`. -/
def readArray (path : String) : Json → Except String (Array Json)
  | .arr xs => .ok xs
  | j => .error s!"{path}: expected an array, found {brief j}"

/-- The object `j`, whose fields must be among `allowed`. -/
def readObject (path : String) (allowed : List String) :
    Json → Except String (Std.TreeMap.Raw String Json)
  | .obj o => do
    if let some k := o.keys.find? (!allowed.contains ·) then
      throw s!"{path}.{k}: unknown field"
    pure o
  | j => .error s!"{path}: expected an object, found {brief j}"

/-- The required field `k` of the object `o` at `path`. -/
def field (path : String) (o : Std.TreeMap.Raw String Json) (k : String) : Except String Json :=
  match o.get? k with
  | some j => .ok j
  | none => .error s!"{path}.{k}: missing field"

/-- The element of `all` named `s` under `name`, for the field at `path`. -/
def readName {α : Type} (path what : String) (all : List α) (name : α → String) (j : Json) :
    Except String α := do
  let s ← readString path j
  match ofName all name s with
  | some a => pure a
  | none => throw s!"{path}: unknown {what} `{s}`; expected one of {", ".intercalate
      (all.map name)}"

/-- The counters of `cs` that were measured as fields, each under its name by `name`. -/
def counterFields (cs : Counter → Option Int) (name : Counter → String := Counter.name) :
    List (String × Json) :=
  Counter.all.filterMap fun c => (cs c).map fun v => (name c, int v)

/-- The elements of `all` that have a field of `o` at `path` under their name by `name`, each with
that field read by `read`. -/
def readNamed {α β : Type} (path : String) (o : Std.TreeMap.Raw String Json) (all : List α)
    (name : α → String) (read : String → Json → Except String β) : Except String (List (α × β)) :=
  all.filterMapM fun a => (o.get? (name a)).mapM fun j => return (a, ← read s!"{path}.{name a}" j)

/-- The counters among the fields of `o` at `path`, by name. -/
def readCounters (path : String) (o : Std.TreeMap.Raw String Json) :
    Except String (List (Counter × Int)) :=
  readNamed path o Counter.all Counter.name readInt

end Codec

open Codec

/-! ## Keys, totals, rows and issues -/

/-- The names of a key's fields. -/
def Key.fieldNames : List String := ["kind", "name", "tags"]

/-- A key as fields: its kind, name and tags, each tag by its dimension's name. -/
def Key.fields (k : Key) : List (String × Json) :=
  [("kind", .str k.kind.name), ("name", .str k.name),
    ("tags", Json.mkObj (k.tags.map fun (d, v) => (d.name, .str v)))]

/-- The key among the fields of `o` at `path`. -/
def Key.read (path : String) (o : Std.TreeMap.Raw String Json) : Except String Key := do
  let kind ← readName s!"{path}.kind" "kind" Kind.all Kind.name (← field path o "kind")
  let name ← readString s!"{path}.name" (← field path o "name")
  let t ← readObject s!"{path}.tags" (Dim.all.map Dim.name) (← field path o "tags")
  pure { kind, name, tags := ← readNamed s!"{path}.tags" t Dim.all Dim.name readString }

/-- The key as one line: its kind, its name, then its tags, so that an operator row and the
backward row of the same rule read apart. -/
def Key.label (k : Key) : String :=
  let base := s!"{k.kind.name} {k.name}"
  if k.tags.isEmpty then base
  else s!"{base} [{", ".intercalate (k.tags.map fun (d, v) => s!"{d.name}={v}")}]"

/-- The names of the fields of `Totals`: its columns, then its self counters, then its counters
over whole events. -/
def Totals.fieldNames : List String :=
  Totals.columns.map (·.1) ++ Counter.all.map Counter.name ++ Counter.all.map Counter.totalName

/-- Totals as fields: every column, and the counters that were measured, as self readings and
over whole events. -/
def Totals.fields (t : Totals) : List (String × Json) :=
  Totals.columns.map (fun (n, c) => (n, nat (c t))) ++ counterFields t.counters ++
    counterFields t.totalCounters Counter.totalName

/-- The totals among the fields of `o` at `path`. -/
def Totals.read (path : String) (o : Std.TreeMap.Raw String Json) : Except String Totals := do
  let ns ← Totals.columns.mapM fun (n, _) => do readNat s!"{path}.{n}" (← field path o n)
  let cs ← readCounters path o
  let totals ← readNamed path o Counter.all Counter.totalName readInt
  match Totals.ofColumns ns (fun c => cs.lookup c) (fun c => totals.lookup c) with
  | some t => pure t
  | none => throw s!"{path}: the columns do not make totals"

/-- The names of the fields of a row: its key, its share, its totals, its statistics and FLOPs. -/
def Row.fieldNames : List String :=
  Key.fieldNames ++ ["self_share_bps"] ++ Totals.fieldNames ++
    (Row.statistics (ρ := Key)).map (·.1) ++ ["flops"]

/-- A row with its share `share` of the self time, as a JSON object. -/
def Row.toJson (r : Row Key) (share : Nat) : Json :=
  Json.mkObj <| r.key.fields ++ [("self_share_bps", nat share)] ++ r.totals.fields ++
    Row.statistics.map (fun (n, s) => (n, nat (s r))) ++
    (r.flops.map fun f => [("flops", nat f)]).getD []

/-- The row at `path` and its share. -/
def Row.ofJson (path : String) (j : Json) : Except String (Row Key × Nat) := do
  let o ← readObject path Row.fieldNames j
  let key ← Key.read path o
  let share ← readNat s!"{path}.self_share_bps" (← field path o "self_share_bps")
  let totals ← Totals.read path o
  let stats ← (Row.statistics (ρ := Key)).mapM fun (n, _) => do
    readNat s!"{path}.{n}" (← field path o n)
  let flops ← (o.get? "flops").mapM (readNat s!"{path}.flops")
  match Row.ofStatistics key totals flops stats with
  | some r => pure (r, share)
  | none => throw s!"{path}: the statistics do not make a row"

namespace Issue

/-- The issue's name and its fields, in the order of its constructor's arguments. -/
def parts : Issue → String × List (String × Json)
  | .clamped t n => ("clamped", [("thread", nat t.toNat), ("readings", nat n)])
  | .unmatched t n => ("unmatched", [("thread", nat t.toNat), ("finishes", nat n)])
  | .dropped t n s => ("dropped", [("thread", nat t.toNat), ("spans", nat n), ("self_ns", nat s)])
  | .reversed t i => ("reversed", [("thread", nat t.toNat), ("index", nat i)])
  | .early t i => ("early", [("thread", nat t.toNat), ("index", nat i)])
  | .escapes t i => ("escapes", [("thread", nat t.toNat), ("index", nat i)])
  | .unfinished t n => ("unfinished", [("thread", nat t.toNat), ("spans", nat n)])
  | .meter t i m => ("meter", [("thread", nat t.toNat), ("index", nat i), ("message", .str m)])
  | .untimed t n => ("untimed", [("thread", nat t.toNat), ("marks", nat n)])
  | .uncorrected t n => ("uncorrected", [("thread", nat t.toNat), ("readings", nat n)])

/-- The issue as a JSON object: its name under `issue`, and its fields. -/
def toJson (i : Issue) : Json := Json.mkObj (("issue", .str i.parts.1) :: i.parts.2)

/-- The issue at `path`. -/
def ofJson (path : String) (j : Json) : Except String Issue := do
  let name ← readString s!"{path}.issue" (← j.getObjVal? "issue" |>.mapError
    fun _ => s!"{path}.issue: missing field")
  let fields : List String := match name with
    | "clamped" | "uncorrected" => ["readings"] | "unmatched" => ["finishes"]
    | "dropped" => ["spans", "self_ns"]
    | "reversed" | "early" | "escapes" => ["index"] | "unfinished" => ["spans"]
    | "meter" => ["index", "message"] | "untimed" => ["marks"] | _ => []
  if fields.isEmpty then throw s!"{path}.issue: unknown issue `{name}`"
  let o ← readObject path ("issue" :: "thread" :: fields) j
  let thread := (← readNat s!"{path}.thread" (← field path o "thread")).toUInt64
  let n (k : String) : Except String Nat := do readNat s!"{path}.{k}" (← field path o k)
  match name with
  | "clamped" => return .clamped thread (← n "readings")
  | "unmatched" => return .unmatched thread (← n "finishes")
  | "dropped" => return .dropped thread (← n "spans") (← n "self_ns")
  | "reversed" => return .reversed thread (← n "index")
  | "early" => return .early thread (← n "index")
  | "escapes" => return .escapes thread (← n "index")
  | "unfinished" => return .unfinished thread (← n "spans")
  | "untimed" => return .untimed thread (← n "marks")
  | "uncorrected" => return .uncorrected thread (← n "readings")
  | _ =>
    let message ← readString s!"{path}.message" (← field path o "message")
    return .meter thread (← n "index") message

/-- The issue as a sentence. -/
def message : Issue → String
  | .clamped t n => s!"thread {t}: {n} clock or heartbeat readings ran backward and were clamped"
  | .unmatched t n => s!"thread {t}: {n} finishes found no open span"
  | .dropped t n s => s!"thread {t}: {n} spans past the event limit were not stored ({s} ns)"
  | .reversed t i => s!"thread {t}, span {i}: the device interval stops before it starts"
  | .early t i => s!"thread {t}, span {i}: the device interval starts before the span"
  | .escapes t i => s!"thread {t}, span {i}: the device interval leaves its parent's"
  | .unfinished t n => s!"thread {t}: {n} spans were still open at the end"
  | .meter t i m => s!"thread {t}, span {i}: a meter failed: {m}"
  | .untimed t n => s!"thread {t}: {n} device marks or native calls were dropped or gave no time"
  | .uncorrected t n => s!"thread {t}: {n} device readings leave the device clock's drift out of \
      their error"

end Issue

/-! ## Profiles and reports -/

/-- What a profile's numbers depend on beyond the program: heartbeats and times are comparable
only between profiles of the same Lean version and platform. -/
structure Build where
  /-- `Lean.versionString` of the program that recorded. -/
  lean : String
  /-- `System.Platform.target`, the platform it was built for. -/
  target : String
  deriving DecidableEq, Repr

/-- The build of the running program. -/
def Build.current : Build := { lean := Lean.versionString, target := System.Platform.target }

/-- What a summary file holds: one capture's context and the summary of its rows. -/
structure Profile where
  /-- The capture's number in its run, from 0. -/
  cycle : Nat
  /-- The training steps it holds, each ended by `Profiler.step`. -/
  steps : List Nat
  /-- The dimensions the rows are grouped by. -/
  groupBy : List Dim
  /-- The build that recorded it. -/
  build : Build
  /-- What it recorded under, by name: the device timing (`timing`), operator, backward and shape
  spans (`ops`, `backward`, `shapes`), `flush_at`, the meters (`memory`, `counters`) and the
  devices it timed (`devices`, `Device.describe`). Summaries compare only when these agree. -/
  capture : List (String × String) := []
  /-- The process's CPU time over the capture and its peak resident set. -/
  process : Counters
  /-- What the numbers alone do not show: clamped readings, dropped spans and the like. -/
  issues : List Issue
  /-- The rows, their shares and the totals. -/
  summary : Summary Key

/-- The name of the summary format. -/
def Profile.schema : String := "torchlean-profiler-summary-1"

/-- The fields of a summary file. -/
def Profile.fieldNames : List String :=
  ["schema", "cycle", "steps", "group_by", "build", "capture", "process", "issues", "totals",
    "rows"]

/-- The summary file of `p`. -/
def Profile.toJson (p : Profile) : Json :=
  Json.mkObj
    [ ("schema", .str Profile.schema), ("cycle", nat p.cycle),
      ("steps", .arr (p.steps.map nat).toArray),
      ("group_by", .arr (p.groupBy.map (.str ·.name)).toArray),
      ("build", Json.mkObj [("lean", .str p.build.lean), ("target", .str p.build.target)]),
      ("capture", Json.mkObj (p.capture.map fun (k, v) => (k, .str v))),
      ("process", Json.mkObj (counterFields fun c => p.process.lookup c)),
      ("issues", .arr (p.issues.map Issue.toJson).toArray),
      ("totals", Json.mkObj p.summary.totals.fields),
      ("rows", .arr ((p.summary.rows.zip p.summary.shares).map fun (r, s) =>
        r.toJson s).toArray) ]

/-- The profile of a summary file, read strictly. -/
def Profile.ofJson (j : Json) : Except String Profile := do
  if (j.getObjVal? "schema").isOk then pure () else
    if (j.getObjVal? "schema_version").isOk then
      throw "$: a LeanProfiler summary (`schema_version`), which this profiler does not read; \
        record it again with TorchLean's profiler"
  let o ← readObject "$" Profile.fieldNames j
  let schema ← readString "$.schema" (← field "$" o "schema")
  unless schema == Profile.schema do
    throw s!"$.schema: expected `{Profile.schema}`, found `{schema}`"
  let cycle ← readNat "$.cycle" (← field "$" o "cycle")
  let steps ← (← readArray "$.steps" (← field "$" o "steps")).toList.mapIdxM fun i j =>
    readNat s!"$.steps[{i}]" j
  let groupBy ← (← readArray "$.group_by" (← field "$" o "group_by")).toList.mapIdxM fun i j =>
    readName s!"$.group_by[{i}]" "dimension" Dim.all Dim.name j
  let b ← readObject "$.build" ["lean", "target"] (← field "$" o "build")
  let build : Build := { lean := ← readString "$.build.lean" (← field "$.build" b "lean")
                         target := ← readString "$.build.target" (← field "$.build" b "target") }
  let capture ← match ← field "$" o "capture" with
    | .obj m => m.toList.mapM fun (k, j) => do return (k, ← readString s!"$.capture.{k}" j)
    | j => throw s!"$.capture: expected an object, found {brief j}"
  let process ← readCounters "$.process"
    (← readObject "$.process" (Counter.all.map Counter.name) (← field "$" o "process"))
  let issues ← (← readArray "$.issues" (← field "$" o "issues")).toList.mapIdxM fun i j =>
    Issue.ofJson s!"$.issues[{i}]" j
  let totals ← Totals.read "$.totals"
    (← readObject "$.totals" Totals.fieldNames (← field "$" o "totals"))
  let rows ← (← readArray "$.rows" (← field "$" o "rows")).toList.mapIdxM fun i j =>
    Row.ofJson s!"$.rows[{i}]" j
  let summary : Summary Key := { rows := rows.map (·.1), shares := rows.map (·.2), totals }
  if let .error message := summary.check then throw message
  pure { cycle, steps, groupBy, build, capture, process, issues, summary }

/-- Read the summary file at `path`. -/
def Profile.read (path : System.FilePath) : IO Profile := do
  let text ← IO.FS.readFile path
  match Json.parse text >>= Profile.ofJson with
  | .ok p => pure p
  | .error message => throw <| IO.userError s!"{path}: {message}"

/-- One capture as the profiler hands it on: its profile, its events, its counter readings and
its threads, the thread that ran the capture first. -/
structure Report extends Profile where
  /-- The stored events of every thread. -/
  events : Array (Event Key)
  /-- The counter events of `count`. -/
  counterEvents : Array CounterEvent
  /-- The threads that recorded, the capture's own first. -/
  threads : Array UInt64
  /-- The name of the process in its trace. -/
  processName : String := "TorchLean"
  /-- The device of each event with a device interval from a mark or a native call, by thread
  and index. -/
  devices : Std.HashMap (UInt64 × Nat) Nat := {}

/-- The event `e` with the device time `c` measured for it (`Captured.devices`): its device
interval, and the counters of its native calls after its own. Its marks are dropped, since they are
resolved. -/
def Captured.timed (c : Captured) (e : Event Key) : Event Key :=
  match c.devices[(e.thread, e.index)]? with
  | some t =>
    { e with marks := none, device := some t.interval, counters := e.counters ++ t.counters }
  | none => { e with marks := none }

/-- The report of the capture `c`, number `cycle` of its run, holding the steps `steps`, with
rows grouped by `groupBy`, and device intervals that start more than
`slack` nanoseconds before their span reported, by default the largest error of the capture's
device readings. Spans still open when the capture ended are not reported when `atStep` holds:
a capture saved between two steps of a schedule leaves out the spans around the steps. Each
event is reported with its device time (`Captured.timed`) under its settled key
(`Event.settle`). `capture` adds to what the capture recorded under (`Captured.info`), and
`processName` names the trace's process. -/
def Report.of (c : Captured) (cycle : Nat) (steps : List Nat) (groupBy : List Dim)
    (slack : Nat := c.error) (atStep : Bool := false) (capture : List (String × String) := [])
    (processName : String := "TorchLean") : Report :=
  let events := (c.threads.flatMap (·.events)).map fun e => (c.timed e).settle
  let issues := c.issues.filter fun | .unfinished .. => !atStep | _ => true
  { cycle, steps, groupBy, build := .current
    capture := (c.info ++ capture).mergeSort fun a b => decide (a.1 ≤ b.1)
    process := c.counters
    issues := issues ++ causality slack events.toList
    summary := summarize (Key.group groupBy) (samples events.toList)
    events, counterEvents := c.counterEvents, threads := c.threads.map (·.id), processName
    devices := c.devices.fold (fun m k t => m.insert k t.device) {} }

/-! ## Traces -/

/-- The first thread id of the device tracks, `2 ^ 32`: above every thread id of the operating
system, which are 32-bit. -/
def deviceTrack : Nat := UInt32.size

/-- The arguments of an event's `X` event: its tags, index, parent, step, node, self time,
heartbeats, dropped time, FLOPs and counters. -/
def Event.args (e : Event Key) : Json :=
  Json.mkObj <| e.key.tags.map (fun (d, v) => (d.name, .str v)) ++
    [("index", nat e.index), ("self_ns", nat e.self), ("beats", nat e.beats),
      ("self_beats", nat e.selfBeats)] ++
    (e.parent.map fun p => [("parent", nat p)]).getD [] ++
    (e.step.map fun s => [("step", nat s)]).getD [] ++
    (e.node.map fun n => [("node", nat n)]).getD [] ++
    (if e.droppedTime = 0 then [] else [("dropped_ns", nat e.droppedTime)]) ++
    (e.flops.map fun f => [("flops", nat f)]).getD [] ++
    e.counters.map fun (c, v) => (c.name, int v)

/-- The Trace Event JSON of the report. -/
def Report.trace (r : Report) : Json := Id.run do
  let starts := r.events.toList.flatMap (fun e => e.host.start :: (e.device.map (·.start)).toList)
    ++ r.counterEvents.toList.map (·.time)
  let origin := starts.min?.getD 0
  let ts (ns : Nat) : Json := micros ((ns : Int) - origin)
  let base (ph : String) (tid : Nat) : List (String × Json) :=
    [("ph", .str ph), ("pid", nat 1), ("tid", nat tid)]
  -- A device track per device: the device a mark was read on, else the event's device tag.
  let track (e : Event Key) : String := match r.devices[(e.thread, e.index)]? with
    | some d => s!"device {d}"
    | none => s!"device {(e.key.tags.lookup .device).getD "?"}"
  let devices := (r.events.toList.filterMap fun e => e.device.map fun _ => track e).eraseDups
    |>.mergeSort
  let mut out : Array Json := #[Json.mkObj (base "M" 0 ++
    [("name", .str "process_name"), ("args", Json.mkObj [("name", .str r.processName)])])]
  for (tid, i) in r.threads.toList.zipIdx do
    out := out.push <| Json.mkObj (base "M" tid.toNat ++ [("name", .str "thread_name"),
      ("args", Json.mkObj [("name", .str (if i = 0 then "run" else s!"task {tid}"))])])
  for (d, i) in devices.zipIdx do
    out := out.push <| Json.mkObj (base "M" (deviceTrack + i) ++ [("name", .str "thread_name"),
      ("args", Json.mkObj [("name", .str d)])])
  let byIndex : Std.HashMap (UInt64 × Nat) (Event Key) :=
    r.events.foldl (fun m e => m.insert (e.thread, e.index) e) {}
  let mut flow := 0
  for e in r.events do
    let common := [("name", .str e.key.name), ("cat", .str e.key.kind.name)]
    out := out.push <| Json.mkObj (base "X" e.thread.toNat ++ common ++
      [("ts", ts e.host.start), ("dur", micros e.host.length), ("args", e.args)])
    if let some d := e.device then
      let track := deviceTrack + devices.idxOf (track e)
      out := out.push <| Json.mkObj (base "X" track ++ common ++
        [("ts", ts d.start), ("dur", micros d.length)])
    if let some src := e.link.bind byIndex.get? then
      let link := [("name", .str "link"), ("cat", .str "link"), ("id", nat flow)]
      out := out.push <| Json.mkObj (base "s" src.thread.toNat ++ link ++
        [("ts", ts src.host.start)])
      out := out.push <| Json.mkObj (base "f" e.thread.toNat ++ link ++
        [("bp", .str "e"), ("ts", ts e.host.start)])
      flow := flow + 1
  for g in r.counterEvents do
    for (c, v) in g.counters do
      out := out.push <| Json.mkObj (base "C" g.thread.toNat ++
        [("name", .str c.name), ("ts", ts g.time), ("args", Json.mkObj [("value", int v)])])
  return Json.mkObj
    [ ("traceEvents", .arr out), ("displayTimeUnit", .str "ns"),
      ("otherData", Json.mkObj [("schema", .str "torchlean-profiler-trace-1"),
        ("cycle", nat r.cycle), ("steps", .arr (r.steps.map nat).toArray),
        ("origin_ns", nat origin)]) ]

/-! ## Tables -/

/-- `n / unit` with two decimals, rounded down. -/
def decimals (n unit : Nat) : String :=
  let hundredths := n * 100 / unit
  let frac := toString (hundredths % 100)
  s!"{hundredths / 100}.{if frac.length < 2 then "0" ++ frac else frac}"

/-- Nanoseconds in the largest unit that keeps them at least 1. -/
def formatNs (ns : Nat) : String :=
  if ns < 1000 then s!"{ns} ns"
  else if ns < 1000000 then s!"{decimals ns 1000} µs"
  else if ns < 1000000000 then s!"{decimals ns 1000000} ms"
  else s!"{decimals ns 1000000000} s"

/-- Whether a row's device total time is within 10% of its host total time: its device intervals
then follow its host intervals, so they hold whatever the host did between the marks, such as
launch gaps or waiting for the device, rather than kernel time alone. Totals, not self times: a
span's device self time keeps the device time of children without device intervals, which its
host self time leaves out. It says nothing about which side waited for the other. -/
def Row.tracksHost {ρ : Type} (r : Row ρ) : Bool :=
  0 < r.totals.deviceCalls &&
    10 * ((r.totals.deviceTotalNs : Int) - r.totals.totalNs).natAbs ≤ r.totals.totalNs

/-- Lines padded into columns, each column as wide as its widest cell; the first `left` columns
are aligned left, the others right. -/
def columnsText (left : Nat) (lines : List (List String)) : String :=
  let width (i : Nat) := (lines.map fun l => (l.getD i "").length).foldl max 0
  let pad (i : Nat) (s : String) :=
    let fill := "".pushn ' ' (width i - s.length)
    if i < left then s ++ fill else fill ++ s
  "\n".intercalate <| lines.map fun l => ("  ".intercalate (l.zipIdx.map fun (s, i) => pad i s))
    |>.trimAsciiEnd.toString

/-- The report's table: a header, the issues, then at most `limit` rows, largest `sortBy` first. -/
def Report.table (r : Report) (sortBy : Metric := .selfNs) (limit : Nat := 20) : String :=
  let s := r.summary
  let rows := ((s.rows.zip s.shares).mergeSort fun a b =>
    match sortBy.value a.1, sortBy.value b.1 with
    | some x, some y => y ≤ x
    | some _, none => true
    | none, some _ => false
    | none, none => true).take limit
  let device (r : Row Key) (n : Nat) := if r.totals.deviceCalls = 0 then "-" else formatNs n
  let header := ["row", "calls", "self", "share", "total", "mean", "p95", "max",
    "device self", "device total", "heartbeats", "output bytes", "FLOPs", "replay", ""]
  let line (p : Row Key × Nat) : List String :=
    let (row, share) := p
    let t := row.totals
    [ (row.key.label.replace "\n" "\\n"), toString t.calls, formatNs t.selfNs,
      s!"{decimals share 100}%", formatNs t.totalNs, formatNs row.mean, formatNs row.p95,
      formatNs row.max, device row t.deviceSelfNs, device row t.deviceTotalNs, toString t.beats,
      ((t.counters .outputBytes).map toString).getD "",
      match row.flops with
      | some f => toString f
      | none => if row.key.kind == .op then "?" else "",
      (row.key.tags.lookup .replay).getD "", if row.tracksHost then "tracks-host" else "" ]
  let steps := match r.steps.head?, r.steps.getLast? with
    | some a, some b => if a = b then s!", step {a}" else s!", steps {a}-{b}"
    | _, _ => ""
  let threads := if r.threads.size == 1 then "1 thread" else s!"{r.threads.size} threads"
  let title := s!"profile {r.cycle}{steps}: {r.events.size} spans in {threads}, \
    {s.rows.length} rows, self time {formatNs s.totals.selfNs}"
  "\n".intercalate <| title :: r.issues.map (s!"issue: {·.message}") ++
    [columnsText 1 (header :: rows.map line)]

/-! ## Comparing summary files -/

/-- The comparison as JSON, with the options that decided whether it fails. -/
def Comparison.toJson (c : Comparison Key) (o : Options) : Json :=
  let value (r : Row Key) := ((c.metric.value r).map fun v => [("value", int v)]).getD []
  Json.mkObj
    [ ("schema", .str "torchlean-profiler-comparison-1"), ("metric", .str c.metric.name),
      ("absolute", nat c.threshold.absolute), ("relative_bps", nat c.threshold.relativeBps),
      ("changes", .arr (c.changes.map fun ch => Json.mkObj <| ch.key.fields ++
        [("base", int ch.base), ("cand", int ch.cand), ("status", .str ch.status.name)] ++
        (ch.bps.map fun b => [("change_bps", int b)]).getD []).toArray),
      ("unmeasured", .arr (c.unmeasured.map fun k => Json.mkObj k.fields).toArray),
      ("missing", .arr (c.missing.map fun r => Json.mkObj (r.key.fields ++ value r)).toArray),
      ("added", .arr (c.added.map fun r => Json.mkObj (r.key.fields ++ value r)).toArray),
      ("fail_on_new", .bool o.failOnNew), ("fail_on_missing", .bool o.failOnMissing),
      ("allow_incomplete", .bool o.allowIncomplete), ("allow_mixed", .bool o.allowMixed),
      ("fails", .bool (c.fails o.failOnNew o.failOnMissing)) ]

/-- The comparison as text. -/
def Comparison.text (c : Comparison Key) (o : Options) : String :=
  let count (s : Status) := (c.changes.filter (·.status == s)).length
  let policy (fails : Bool) := if fails then "fails the comparison" else "reported only"
  let value (r : Row Key) := ((c.metric.value r).map toString).getD "unmeasured"
  let rows (title : String) (fails : Bool) (rs : List (Row Key)) : List String :=
    if rs.isEmpty then [] else
      s!"{title}: {rs.length} ({policy fails})" :: rs.map fun r => s!"  {r.key.label}: {value r}"
  "\n".intercalate <|
    [ s!"compared {c.changes.length} rows on {c.metric.name}: {count .regression} regressions, \
        {count .improvement} improvements, {count .within} within the threshold",
      s!"a regression is above its baseline by more than {c.threshold.absolute} and by more \
        than {c.threshold.relativeBps} basis points" ] ++
    (c.regressions.map fun ch => s!"regression: {ch.key.label}: {ch.base} -> {ch.cand}" ++
      ((ch.bps.map fun b => s!" ({b} bps)").getD "")) ++
    (if c.unmeasured.isEmpty then [] else
      [s!"unmeasured: {c.unmeasured.length} rows lack {c.metric.name} on one side"]) ++
    rows "new rows" o.failOnNew c.added ++ rows "missing rows" o.failOnMissing c.missing

/-- Why the two profiles must not be compared under `o`, if they must not. -/
def Options.refusal (o : Options) (base cand : Profile) : Option String :=
  let incomplete (side : String) (p : Profile) :=
    if o.allowIncomplete || p.issues.isEmpty then none else
      some s!"the {side} has {p.issues.length} issues ({(p.issues.head?.map
        (·.message)).getD ""}); pass --allow-incomplete to compare its rows anyway"
  (incomplete "baseline" base).orElse fun _ => (incomplete "candidate" cand).orElse fun _ =>
    if !o.allowMixed && base.build != cand.build then
      some s!"the baseline ran on Lean {base.build.lean} for {base.build.target} and the \
        candidate on Lean {cand.build.lean} for {cand.build.target}; pass --allow-mixed to \
        compare them anyway"
    else if !o.allowMixed && base.capture != cand.capture then
      some s!"the baseline was recorded under {base.capture} and the candidate under \
        {cand.capture}; pass --allow-mixed to compare them anyway"
    else if !o.allowMixed && base.steps.length != cand.steps.length then
      some s!"the baseline holds {base.steps.length} steps and the candidate \
        {cand.steps.length}, so their totals do not pair; pass --allow-mixed to compare them \
        anyway"
    else if base.groupBy != cand.groupBy then
      some s!"the baseline is grouped by {base.groupBy.map Dim.name} and the candidate by \
        {cand.groupBy.map Dim.name}, so their rows do not pair"
    else none

/-- Run `profile compare` with the options `o`: 0 when the comparison passes, 1 when it fails, 2
when a file cannot be read or written or the summaries must not be compared. -/
def compareFiles (o : Options) : IO UInt32 := do
  let result ← (do
    let base ← Profile.read o.base
    let cand ← Profile.read o.cand
    if let some why := o.refusal base cand then
      IO.eprintln s!"profile compare: {why}"
      return 2
    let c := Comparison.of o.metric o.threshold base.summary cand.summary
    IO.println (c.text o)
    if let some path := o.json then
      IO.FS.writeFile path ((c.toJson o).pretty ++ "\n")
      IO.println s!"comparison written to {path}"
    return if c.fails o.failOnNew o.failOnMissing then 1 else 0 : IO UInt32).toBaseIO
  match result with
  | .ok code => pure code
  | .error e => do IO.eprintln s!"profile compare: {e}"; pure 2

/-- Run a profiler command: `compare BASELINE CANDIDATE [options]`, or `compare --help`. `none`
when `args` is not a profiler command, so a program with its own commands can route through it. -/
def route : List String → IO (Option UInt32)
  | "--" :: args => route args
  | ["compare", "--help"] | ["compare", "-h"] => do IO.println Options.usage; pure (some 0)
  | "compare" :: args =>
    match Options.parse args with
    | .ok o => some <$> compareFiles o
    | .error message => do
      IO.eprintln s!"profile compare: {message}"
      IO.eprintln Options.usage
      pure (some 2)
  | _ => pure none

end Profiler
end TorchLean

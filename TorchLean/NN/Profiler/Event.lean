/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public meta import Lean.Elab.Command

/-!
# Profiler Events

The records of TorchLean's profiler, `TorchLean.Profiler`, which measures where a program spends
its time. The kernel-selection profiles of `TorchLean.Backend.Profile` are a separate mechanism.

An `Event κ` is one finished span with a key of type `κ`. It holds the span's host interval in
nanoseconds, its heartbeats, the host time and heartbeats of its finished children, and the part
of the children's time that came from spans the recorder did not store. The caller supplies the
remaining fields when the span finishes (`Event.Tail`): device marks or a resolved device
interval, the training step, the tape node, counter readings, FLOPs, and tags that are known only
after the span has run, which `Event.settle` merges into the key.
`TorchLean.Profiler.Thread` records events and proves how they nest.

TorchLean's own key type is `Key`: a `Kind`, a name, and `Tags` with at most one string per
`Dim`. Keys are ordered lexicographically, and the order is lawful (`Std.TransOrd`,
`Std.LawfulEqOrd`); `TorchLean.Profiler.Analysis` uses this to prove that grouping and sorting do
not depend on the order of the events. `Interval.clip_within` states that an interval clipped to a
well-formed bound lies inside it.

The names of dimensions, kinds and counters in summaries and traces are generated from their
constructors by the command `enumeration_names`. For each such type `T` it defines `T.all`, the
constructors in declaration order, and `T.name`, a constructor's name in snake case, and it proves
`T.mem_all` (`T.all` contains every constructor) and `T.ofName_name` (`ofName` maps each name back
to its constructor). This command is why the module imports Lean's command elaborator, and it
imports nothing else.
-/

public meta section

namespace TorchLean.Profiler

open Lean Elab Command

/-- `s` in snake case: each capital letter as an underscore and the lower-case letter, so
`peakRssKb` is `peak_rss_kb`. -/
def snakeCase (s : String) : String :=
  s.foldl (fun out c => if c.isUpper then out ++ "_" ++ c.toLower.toString else out.push c) ""

/-- `enumeration_names T`, for an inductive type `T` without parameters whose constructors take no
arguments, written as it is named relative to the current namespace (the new declarations are
named after it), defines `T.all`, the constructors in declaration order, and `T.name`, each
constructor's name in snake case (`snakeCase`), and proves
`T.mem_all`, that `T.all` contains every constructor, and `T.ofName_name`, that
`ofName T.all T.name` maps every name back to its constructor. `T.mem_all` is one membership term
per constructor, which the kernel checks in time linear in the constructor's position;
`T.ofName_name` follows from `ofName_name` and one kernel check that the names are distinct, which
compares every pair of names. -/
elab "enumeration_names " t:ident : command => do
  let full ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo t
  let some (.inductInfo info) := (← getEnv).find? full
    | throwErrorAt t "enumeration_names: `{full}` is not an inductive type"
  for c in info.ctors do
    let some (.ctorInfo ci) := (← getEnv).find? c | throwErrorAt t "no constructor `{c}`"
    unless info.numParams == 0 && ci.numFields == 0 do
      throwErrorAt t "enumeration_names: `{c}` takes arguments"
  let ctors := info.ctors.toArray.map mkIdent
  let terms : Array Term := ctors.map fun c => c
  let names := info.ctors.toArray.map fun c => Syntax.mkStrLit (snakeCase c.getString!)
  let decl (field : String) : Ident := mkIdent (t.getId.str field)
  let alts ← (ctors.zip names).mapM fun (c, n) => `(Parser.Term.matchAltExpr| | $c:ident => $n)
  let ofName := mkIdent `TorchLean.Profiler.ofName
  let x := mkIdent `x
  elabCommand <| ← `(def $(decl "all") : List $t := [$terms,*])
  elabCommand <| ← `(def $(decl "name") : $t → String $alts:matchAlt*)
  let ns ← getCurrNamespace
  -- `T.mem_all` is one `List.Mem` term per constructor, over the cells of `T.all`'s own value, so
  -- the kernel checks the `i`-th case in `i` steps and no membership test is evaluated.
  let allName := ns ++ t.getId.str "all"
  liftTermElabM do
    let type := mkConst full
    let all := mkConst allName
    let mut tails := #[]
    let mut cell ← Meta.zetaReduce (← getConstInfo allName).value!
    while cell.isAppOfArity ``List.cons 3 do
      tails := tails.push cell
      cell := cell.appArg!
    unless tails.size == info.ctors.length do
      throwErrorAt t "enumeration_names: `{allName}` is not the list of the constructors"
    tails := tails.push cell
    let cases := (Array.range info.ctors.length).map fun i => Id.run do
      let ctor := tails[i]!.appFn!.appArg!
      let mut proof := mkApp3 (mkConst ``List.Mem.head [Level.zero]) type ctor tails[i + 1]!
      for j in (List.range i).reverse do
        proof := mkApp5 (mkConst ``List.Mem.tail [Level.zero]) type ctor
          tails[j]!.appFn!.appArg! tails[j + 1]! proof
      return proof
    let (statement, proof) ← Meta.withLocalDeclD `x type fun x => do
      let member ← Meta.mkAppM ``Membership.mem #[all, x]
      let motive ← Meta.mkLambdaFVars #[x] member
      return (← Meta.mkForallFVars #[x] member, ← Meta.mkLambdaFVars #[x]
        (mkAppN (mkConst (full ++ `casesOn) [Level.zero]) (#[motive, x] ++ cases)))
    addDecl (.thmDecl
      { name := ns ++ t.getId.str "mem_all", levelParams := [], type := statement, value := proof })
  -- `T.ofName_name` from `ofName_name`: the names are distinct, by the kernel, once for the type.
  elabCommand <| ← `(theorem $(decl "ofName_name") ($x : $t) :
      $ofName $(decl "all") $(decl "name") ($(decl "name") $x) = some $x :=
    $(mkIdent `TorchLean.Profiler.ofName_name) (by decide +kernel) ($(decl "mem_all") $x))
  let doc (field text : String) := addDocStringCore (ns ++ t.getId.str field) text
  doc "all" s!"Every `{t.getId}`, in constructor order (`enumeration_names`)."
  doc "name" s!"The name of a `{t.getId}` in summaries, traces and tables: its constructor's name \
    in snake case (`enumeration_names`)."
  doc "mem_all" s!"`{t.getId}.all` lists every `{t.getId}`."
  doc "ofName_name" s!"Reading the name of a `{t.getId}` gives it back."

end TorchLean.Profiler

end

@[expose] public section

namespace TorchLean
namespace Profiler

/-- A half-open interval `[start, stop)` of clock readings in nanoseconds. -/
structure Interval where
  /-- The reading at the start. -/
  start : Nat
  /-- The reading at the end. -/
  stop : Nat
  deriving DecidableEq, Inhabited, Repr

namespace Interval

/-- The nanoseconds from `start` to `stop`, or 0 when `stop` comes first. -/
def length (i : Interval) : Nat := i.stop - i.start

/-- `i` and `j` do not overlap: one stops before the other starts. -/
def Disjoint (i j : Interval) : Prop := i.stop ≤ j.start ∨ j.stop ≤ i.start

/-- `i` with each end clamped into `bound`: the part of `i` inside `bound`, or an empty interval at
an end of `bound` when the two do not overlap. -/
def clip (i bound : Interval) : Interval :=
  let clamp (x : Nat) := max bound.start (min x bound.stop)
  ⟨clamp i.start, clamp i.stop⟩

/-- A clipped interval lies inside its bound. -/
theorem clip_within (i : Interval) {bound : Interval} (h : bound.start ≤ bound.stop) :
    bound.start ≤ (i.clip bound).start ∧ (i.clip bound).stop ≤ bound.stop := by
  simp only [clip]
  omega

end Interval

/-- What a span is: a user scope, a training step, a phase of a step, one operator, one backward
node, a replay region, one native call, or the profiler's own work that waits for a device (taking
an anchor, resolving marks early). -/
inductive Kind
  | user | step | phase | op | backward | region | native | profiler
  deriving DecidableEq, Hashable, Inhabited, Repr

/-- The dimensions an event can be tagged with, and so grouped by. `module` names the part of a
program a span ran in, such as a layer of a model (`Profiler.inModule`). -/
inductive Dim
  | device | dtype | backend | arithmetic | precision | shapes | replay | capsule | module
  deriving DecidableEq, Hashable, Inhabited, Repr

/-- The order of `Kind` by constructor. -/
instance : Ord Kind := ⟨compareOn Kind.ctorIdx⟩

/-- The order of `Dim` by constructor. -/
instance : Ord Dim := ⟨compareOn Dim.ctorIdx⟩

/-- `compareOn f` is a lawful order when `f` has a left inverse and the order on its values is
lawful. -/
theorem lawfulEqOrd_compareOn {α β : Type} [Ord β] [Std.LawfulEqOrd β] (f : α → β) (g : β → α)
    (h : ∀ a, g (f a) = a) : letI : Ord α := ⟨compareOn f⟩; Std.LawfulEqOrd α :=
  letI : Ord α := ⟨compareOn f⟩
  { compare_self := Std.ReflOrd.compare_self (α := β)
    eq_of_compare := fun {a b} hab => by
      rw [← h a, ← h b, Std.LawfulEqOrd.eq_of_compare (α := β) hab] }

instance : Std.TransOrd Kind := inferInstanceAs (Std.TransCmp (compareOn Kind.ctorIdx))
instance : Std.LawfulEqOrd Kind := lawfulEqOrd_compareOn _ _ Kind.ofNat_ctorIdx
instance : Std.TransOrd Dim := inferInstanceAs (Std.TransCmp (compareOn Dim.ctorIdx))
instance : Std.LawfulEqOrd Dim := lawfulEqOrd_compareOn _ _ Dim.ofNat_ctorIdx

/-- The element of `all` called `s` under `name`: the inverse of a naming of an enumeration. -/
def ofName {α : Type} (all : List α) (name : α → String) (s : String) : Option α :=
  all.find? (name · == s)

/-- `ofName all name` maps the name of every element of `all` back to it when the names of the
elements of `all` are distinct. -/
theorem ofName_name {α : Type} {all : List α} {name : α → String}
    (distinct : (all.map name).Nodup) {x : α} (member : x ∈ all) :
    ofName all name (name x) = some x := by
  induction all with
  | nil => cases member
  | cons a rest ih =>
    rw [List.map_cons, List.nodup_cons] at distinct
    unfold ofName at *
    rw [List.find?_cons]
    by_cases same : name a = name x
    · have equal : a = x := by
        rcases List.mem_cons.1 member with h | h
        · exact h.symm
        · exact absurd (same ▸ List.mem_map_of_mem h) distinct.1
      rw [show (name a == name x) = true from beq_iff_eq.2 same, equal]
    · have restMember : x ∈ rest := by
        rcases List.mem_cons.1 member with h | h
        · exact absurd (congrArg name h).symm same
        · exact h
      rw [show (name a == name x) = false from beq_eq_false_iff_ne.2 same]
      exact ih distinct.2 restMember

enumeration_names Dim
enumeration_names Kind

/-- Tags: at most one string per dimension, in the order of `Dim.all`. -/
abbrev Tags := List (Dim × String)

/-- The tags of `inner`, and those of `outer` for the dimensions `inner` does not tag, in the order
of `Dim.all`. A scope's own tags win over the ones it inherits. -/
def Tags.merge (inner outer : Tags) : Tags :=
  Dim.all.filterMap fun d => ((inner.lookup d).orElse fun _ => outer.lookup d).map (d, ·)

/-- The tags of `t` for the dimensions `dims`. -/
def Tags.project (dims : List Dim) (t : Tags) : Tags :=
  t.filter fun entry => dims.contains entry.1

/-- A counter that a span or a capture can carry. The peaks and the device error are not
additive; the others add up. On an operator span `inputBytes` and `outputBytes` are the bytes of
its input and output ports and `transcendentals` its transcendental evaluations, from its static
cost (`Op.work`). `nativeCalls` counts the exports a span's thread ran, and on an operator or
backward span timed per native call (`Granularity.native`) the calls timed; `nativeNs` is the
device time of those calls (the union of their intervals). `deviceErrorNs` is the largest error
of the device readings of a capture (`LibTorch.Timing.Reading.error`). -/
inductive Counter
  | allocatedBytes | reservedBytes | peakAllocatedBytes | inputBytes | outputBytes
  | transcendentals | compiles | compileNs | cacheHits | launches | nativeCalls | nativeNs
  | uploadBytes | downloadBytes | replayLaunches | replayMisses | userCpuMs | systemCpuMs
  | peakRssKb | deviceErrorNs
  deriving DecidableEq, Hashable, Inhabited, Repr

namespace Counter

/-- Whether two readings of the counter add up: false for the peaks and the device error. -/
def additive : Counter → Bool
  | peakAllocatedBytes | peakRssKb | deviceErrorNs => false
  | _ => true

/-- Two readings of `c` combined: their sum, or their maximum when `c` is not additive. -/
def combine (c : Counter) (a b : Int) : Int :=
  if c.additive then a + b else max a b

end Counter

enumeration_names Counter

/-- Counter readings, at most one per counter. -/
abbrev Counters := List (Counter × Int)

/-- TorchLean's key of an event: what it is, its name (a wire tag, a phase name or a user label)
and its tags. -/
structure Key where
  /-- What the span is. -/
  kind : Kind
  /-- The wire tag of an operator or a backward node, the name of a phase, or a user label. -/
  name : String
  /-- The tags, at most one per dimension. -/
  tags : Tags := []
  deriving DecidableEq, Hashable, Inhabited, Repr

section
attribute [local instance] lexOrd

/-- The order of keys: by kind, then name, then tags, each list of tags lexicographically. -/
instance : Ord Key :=
  ⟨compareLex (compareOn Key.kind) (compareLex (compareOn Key.name) (compareOn Key.tags))⟩

instance : Std.TransOrd Key :=
  inferInstanceAs (Std.TransCmp
    (compareLex (compareOn Key.kind) (compareLex (compareOn Key.name) (compareOn Key.tags))))

instance : Std.LawfulEqOrd Key where
  eq_of_compare {a b} h := by
    simp only [compare, compareLex_eq_eq, compareOn] at h
    cases a; cases b
    simp only [Key.mk.injEq]
    exact ⟨Std.LawfulEqOrd.eq_of_compare h.1, Std.LawfulEqOrd.eq_of_compare h.2.1,
      Std.LawfulEqOrd.eq_of_compare h.2.2⟩

end

/-- The fields of an event that its caller supplies when the span finishes. -/
structure Event.Tail where
  /-- Device marks taken at the start and the end, before they are resolved. -/
  marks : Option (UInt64 × UInt64) := none
  /-- The device interval, once the marks are resolved. -/
  device : Option Interval := none
  /-- The training step the span belongs to. -/
  step : Option Nat := none
  /-- The tape node the span produced or ran, which pairs forward and backward spans. -/
  node : Option Nat := none
  /-- Counter readings over the span. -/
  counters : Counters := []
  /-- The FLOPs of the span's own work, `none` when they are not counted: on an operator span,
  those of its static cost (`Op.work`). -/
  flops : Option Nat := none
  /-- Tags known only once the span ran, such as whether a training step replayed; they win over
  the key's own (`Event.settle`). -/
  tags : Tags := []
  deriving DecidableEq, Inhabited, Repr

/-- One finished span, with a key of type `κ`. Times are in nanoseconds, and `index` and
`parent` are indices of spans on the same thread. -/
structure Event (κ : Type) extends Event.Tail where
  /-- What the span measured. -/
  key : κ
  /-- The span's index on its thread, assigned when it began. -/
  index : Nat
  /-- The index of the span it ran inside, on the same thread; `none` for a root span. -/
  parent : Option Nat
  /-- A span on another thread that it ran under, drawn as a flow. -/
  link : Option (UInt64 × Nat) := none
  /-- The thread it ran on. -/
  thread : UInt64
  /-- The host clock readings at its start and end. -/
  host : Interval
  /-- The host time of its finished children, the dropped ones included. -/
  childTime : Nat
  /-- The part of `childTime` from children the recorder did not store. -/
  droppedTime : Nat
  /-- The heartbeats from its start to its end. -/
  beats : Nat
  /-- The heartbeats of its finished children. -/
  childBeats : Nat
  deriving DecidableEq, Inhabited, Repr

namespace Event

variable {κ : Type}

/-- The host time of the span outside its children. -/
def self (e : Event κ) : Nat := e.host.length - e.childTime

/-- The heartbeats of the span outside its children. -/
def selfBeats (e : Event κ) : Nat := e.beats - e.childBeats

end Event

/-- The event with the tags it received when it finished (`Event.Tail.tags`) merged into its key,
the late tags taking precedence: the key under which the event is reported and grouped. -/
def Event.settle (e : Event Key) : Event Key :=
  if e.tags.isEmpty then e else { e with key.tags := e.tags.merge e.key.tags, tags := [] }

end Profiler
end TorchLean

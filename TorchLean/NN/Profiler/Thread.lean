/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Profiler.Event

/-!
# Profiler Threads

`Thread κ` is the pure recorder of one thread: a stack of open spans (`Span κ`) and the array of
finished events. `Thread.begin` opens a span at a host clock reading and a heartbeat reading, and
`Thread.finish` closes the innermost open span. The recorder accepts any sequence of readings and
calls, and three rules keep its record consistent:

- Each reading is clamped to be at least the previous one, and every clamp is counted (`clamps`),
  so the clock the recorder sees never runs backward.
- A finish with no open span changes nothing except the count `unmatched`.
- A span whose index is at least `limit` is not stored. Its time is still added to its parent's
  `childTime`, and also to the parent's `droppedTime`, and the self time of all unstored spans
  accumulates in `droppedSelf`.

`Invariant` holds for the empty thread (`invariant_empty`) and is preserved by `begin` and
`finish` (`invariant_apply`), so it holds after every sequence of calls (`invariant_foldl`). This
needs no assumption on the readings and no assumption that begins and finishes are balanced. From
the invariant:

- `wellNested`: every event starts before it stops; a parent on the same thread has a smaller
  index, and its interval contains the child's; siblings are disjoint; and no two events of a
  thread have the same index. When no span is open, every event's parent is stored
  (`parent_mem`).
- `childTime_eq`: an event's `childTime` is the host time of its stored children plus its
  `droppedTime`. `childTime_le`: it is at most the event's length, so the natural-number
  subtraction in `Event.self` never truncates. `childBeats_le` is the same bound for heartbeats.
- `sum_self`: when no span is open, the self times of the stored events plus `droppedSelf` add up
  to `rootTime`, the host time of the root spans.
- `index_lt_limit`: every stored index is below `limit`.

These theorems hold for every key type, every sequence of readings and every sequence of calls.
The readings are plain natural numbers here. That they are nanoseconds of a monotonic clock and
heartbeats of one thread is a property of the runtime, which the callers of the recorder supply.
-/

@[expose] public section

namespace TorchLean
namespace Profiler

/-- A span that began on a thread and has not finished yet. -/
structure Span (κ : Type) where
  /-- What the span measures. -/
  key : κ
  /-- Its index on the thread. -/
  index : Nat
  /-- A span on another thread that it runs under. -/
  link : Option (UInt64 × Nat)
  /-- The clamped host reading at its start. -/
  start : Nat
  /-- The clamped heartbeat reading at its start. -/
  beats : Nat
  /-- The host time of its finished children. -/
  childTime : Nat := 0
  /-- The part of `childTime` from children that were not stored. -/
  droppedTime : Nat := 0
  /-- The heartbeats of its finished children. -/
  childBeats : Nat := 0
  deriving Repr

namespace Span

variable {κ : Type}

/-- The event of `s` finished at the host reading `stop` and the heartbeat reading `beats`, on
`thread`, inside the span with index `parent`, with the caller's fields `tail`. -/
def close (s : Span κ) (thread : UInt64) (parent : Option Nat) (stop beats : Nat)
    (tail : Event.Tail) : Event κ :=
  { toTail := tail, key := s.key, index := s.index, parent, link := s.link, thread
    host := ⟨s.start, stop⟩, childTime := s.childTime, droppedTime := s.droppedTime
    beats := beats - s.beats, childBeats := s.childBeats }

/-- The stack after a child of its top span finished: `length` nanoseconds, `dropped` of them
from spans not stored, and `spent` heartbeats are credited to the top span. -/
def credit (length dropped spent : Nat) : List (Span κ) → List (Span κ)
  | [] => []
  | p :: rest =>
    { p with childTime := p.childTime + length, droppedTime := p.droppedTime + dropped
             childBeats := p.childBeats + spent } :: rest

/-- Crediting the top span keeps the indices. -/
theorem map_index_credit (length dropped spent : Nat) (l : List (Span κ)) :
    (credit length dropped spent l).map Span.index = l.map Span.index := by
  cases l <;> rfl

/-- Crediting adds `length` to the child times of a nonempty stack. -/
theorem sum_credit (length dropped spent : Nat) (l : List (Span κ)) :
    ((credit length dropped spent l).map Span.childTime).sum + (if l.isEmpty then length else 0) =
      (l.map Span.childTime).sum + length := by
  cases l <;> simp [credit] <;> omega

end Span

/-- The pure recorder of one thread. -/
structure Thread (κ : Type) where
  /-- The thread's id, written into its events. -/
  id : UInt64
  /-- Spans with an index below `limit` are stored. -/
  limit : Nat
  /-- The finished events, in the order they finished. -/
  events : Array (Event κ) := #[]
  /-- The open spans, innermost first. -/
  stack : List (Span κ) := []
  /-- The index of the next span. -/
  next : Nat := 0
  /-- The last host reading, after clamping. -/
  clock : Nat := 0
  /-- The last heartbeat reading, after clamping. -/
  beatClock : Nat := 0
  /-- The host time of the finished root spans. -/
  rootTime : Nat := 0
  /-- The self time of the finished spans that were not stored. -/
  droppedSelf : Nat := 0
  /-- The readings that were behind the last one and were clamped. -/
  clamps : Nat := 0
  /-- The finishes with no open span. -/
  unmatched : Nat := 0
  deriving Repr

/-- The events of `es` that ran directly inside the span with index `i`. -/
def under {κ : Type} (es : List (Event κ)) (i : Nat) : List (Event κ) :=
  es.filter fun c => decide (c.parent = some i)

/-- The events of `es` on the thread of `e` that ran directly inside `e`. -/
def children {κ : Type} (es : List (Event κ)) (e : Event κ) : List (Event κ) :=
  (under es e.index).filter fun c => decide (c.thread = e.thread)

/-- The host time of the events `es`. -/
def hostTime {κ : Type} (es : List (Event κ)) : Nat :=
  (es.map fun e => e.host.length).sum

/-- The events `es` nest: every event starts before it stops; a parent on the same thread has a
smaller index and an interval that contains its child's; two events of a thread with the same
parent and different indices are disjoint; and no two events of a thread share an index. -/
def WellNested {κ : Type} (es : List (Event κ)) : Prop :=
  (∀ e ∈ es, e.host.start ≤ e.host.stop) ∧
  (∀ e ∈ es, ∀ q ∈ es, q.thread = e.thread → e.parent = some q.index →
    q.index < e.index ∧ q.host.start ≤ e.host.start ∧ e.host.stop ≤ q.host.stop) ∧
  (∀ a ∈ es, ∀ b ∈ es, a.thread = b.thread → a.parent = b.parent → a.index ≠ b.index →
    a.host.Disjoint b.host) ∧
  (es.map fun e => (e.thread, e.index)).Nodup

namespace Thread

variable {κ : Type}

/-- The thread `id` with nothing recorded, storing spans with an index below `limit`. -/
def empty (id : UInt64) (limit : Nat) : Thread κ := { id, limit }

/-- 1 when the reading `now` is behind the last reading `last`, else 0. -/
def behind (last now : Nat) : Nat := if now < last then 1 else 0

/-- Open a span with key `key` at the host reading `now` and the heartbeat reading `beats`, each
clamped to the last reading, under the span `link` of another thread. -/
def begin (t : Thread κ) (key : κ) (now beats : Nat) (link : Option (UInt64 × Nat) := none) :
    Thread κ :=
  { t with
    stack := ⟨key, t.next, link, max t.clock now, max t.beatClock beats, 0, 0, 0⟩ :: t.stack
    next := t.next + 1
    clock := max t.clock now
    beatClock := max t.beatClock beats
    clamps := t.clamps + behind t.clock now + behind t.beatClock beats }

/-- Close the innermost open span at the host reading `now` and the heartbeat reading `beats`,
each clamped to the last reading, with the caller's fields `tail`. Its event is stored when its
index is below `limit`, and its time is credited to its parent, or to `rootTime` when it has
none. With no open span, only `unmatched` changes. -/
def finish (t : Thread κ) (now beats : Nat) (tail : Event.Tail := {}) : Thread κ :=
  match t.stack with
  | [] => { t with unmatched := t.unmatched + 1 }
  | s :: rest =>
    let stop := max t.clock now
    let length := stop - s.start
    { t with
      events := if s.index < t.limit then
          t.events.push (s.close t.id (rest.head?.map Span.index) stop (max t.beatClock beats) tail)
        else t.events
      stack := Span.credit length (if s.index < t.limit then 0 else length)
        (max t.beatClock beats - s.beats) rest
      clock := stop
      beatClock := max t.beatClock beats
      rootTime := t.rootTime + (if rest.isEmpty then length else 0)
      droppedSelf := t.droppedSelf + (if s.index < t.limit then 0 else length - s.childTime)
      clamps := t.clamps + behind t.clock now + behind t.beatClock beats }

/-- One call on the recorder. -/
inductive Call (κ : Type)
  /-- `Thread.begin`. -/
  | begin (key : κ) (now beats : Nat) (link : Option (UInt64 × Nat))
  /-- `Thread.finish`. -/
  | finish (now beats : Nat) (tail : Event.Tail)

/-- Run one call on `t`. -/
def apply (t : Thread κ) : Call κ → Thread κ
  | .begin key now beats link => t.begin key now beats link
  | .finish now beats tail => t.finish now beats tail

/-- The indices of the finished events, then those of the open spans. -/
def indices (t : Thread κ) : List Nat :=
  t.events.toList.map Event.index ++ t.stack.map Span.index

/-- Along an open stack, innermost first, under the bound `b`: each span's `start` reading is at
most the bound, its `child` total at most the time from its start to the bound, and the bound of
the span below it is its own start. -/
def Chain (start child : Span κ → Nat) : Nat → List (Span κ) → Prop
  | _, [] => True
  | b, s :: rest => start s ≤ b ∧ child s ≤ b - start s ∧ Chain start child (start s) rest

/-- The finished events `es` sit where an open stack, innermost first, allows: an event inside
an open span starts after it and stops before the bound `b` of that span (the clock for the
innermost one, the start of the span above it otherwise), and so does a root event under the
bound of the root. -/
def Frontier (es : List (Event κ)) : Nat → List (Span κ) → Prop
  | b, [] => ∀ e ∈ es, e.parent = none → e.host.stop ≤ b
  | b, s :: rest =>
    (∀ e ∈ es, e.parent = some s.index → s.start ≤ e.host.start ∧ e.host.stop ≤ b) ∧
      Frontier es s.start rest

/-- What the recorder keeps true. Its consequences are `wellNested`, `childTime_eq`,
`childTime_le`, `childBeats_le`, `sum_self`, `parent_mem` and `index_lt_limit`. -/
structure Invariant (t : Thread κ) : Prop where
  /-- Every event is on the thread. -/
  thread : ∀ e ∈ t.events.toList, e.thread = t.id
  /-- Every stored index is below the limit. -/
  limit : ∀ e ∈ t.events.toList, e.index < t.limit
  /-- Every index in use is below `next`. -/
  fresh : ∀ i ∈ t.indices, i < t.next
  /-- No index is used twice. -/
  nodup : t.indices.Nodup
  /-- Indices decrease from the innermost open span outward. -/
  descending : (t.stack.map Span.index).Pairwise (· > ·)
  /-- A parent's index is below its child's. -/
  parent_lt : ∀ e ∈ t.events.toList, ∀ p, e.parent = some p → p < e.index
  /-- A parent is stored or open. -/
  parent_mem : ∀ e ∈ t.events.toList, ∀ p, e.parent = some p → p ∈ t.indices
  /-- Every event starts before it stops, and stops by the clock. -/
  ordered : ∀ e ∈ t.events.toList, e.host.start ≤ e.host.stop ∧ e.host.stop ≤ t.clock
  /-- The open spans' host readings and child times fit along the stack. -/
  time : Chain Span.start Span.childTime t.clock t.stack
  /-- The open spans' heartbeat readings and child heartbeats fit along the stack. -/
  heartbeats : Chain Span.beats Span.childBeats t.beatClock t.stack
  /-- An event's children took at most its own time and heartbeats. -/
  within : ∀ e ∈ t.events.toList, e.childTime ≤ e.host.length ∧ e.childBeats ≤ e.beats
  /-- A stored parent's interval contains its child's. -/
  contains : ∀ e ∈ t.events.toList, ∀ q ∈ t.events.toList, e.parent = some q.index →
    q.host.start ≤ e.host.start ∧ e.host.stop ≤ q.host.stop
  /-- Stored siblings are disjoint. -/
  disjoint : ∀ a ∈ t.events.toList, ∀ b ∈ t.events.toList, a.parent = b.parent →
    a.index ≠ b.index → a.host.Disjoint b.host
  /-- Events sit where the open stack allows (`Frontier`). -/
  frontier : Frontier t.events.toList t.clock t.stack
  /-- A stored event's child time is that of its stored children plus its dropped time. -/
  closed : ∀ e ∈ t.events.toList,
    e.childTime = hostTime (under t.events.toList e.index) + e.droppedTime
  /-- So is an open span's, so far. -/
  pending : ∀ s ∈ t.stack, s.childTime = hostTime (under t.events.toList s.index) + s.droppedTime
  /-- Self times, dropped self time, root time and open child times balance. -/
  conserve : (t.events.toList.map Event.self).sum + t.droppedSelf =
    t.rootTime + (t.stack.map Span.childTime).sum

section Lemmas

variable {start child : Span κ → Nat}

/-- A chain under a bound is one under every larger bound. -/
theorem Chain.mono {b b' : Nat} {l : List (Span κ)} (h : Chain start child b l) (hb : b ≤ b') :
    Chain start child b' l := by
  cases l with
  | nil => trivial
  | cons s rest => exact ⟨by have := h.1; omega, by have := h.2.1; omega, h.2.2⟩

/-- Finishing the top span `s` of a chain at a bound `b'` past `b` credits its time to the
span below it, `p'`, and keeps the chain. -/
theorem Chain.pop {b b' : Nat} {s p p' : Span κ} {l : List (Span κ)}
    (h : Chain start child b (s :: p :: l)) (hb : b ≤ b') (hs : start p' = start p)
    (hc : child p' = child p + (b' - start s)) : Chain start child b' (p' :: l) := by
  obtain ⟨h1, -, h2, h3, h4⟩ := h
  exact ⟨by omega, by omega, hs ▸ h4⟩

/-- Host time adds over appended lists. -/
theorem hostTime_append (es xs : List (Event κ)) :
    hostTime (es ++ xs) = hostTime es + hostTime xs := by
  simp [hostTime, List.sum_append]

/-- An appended event that is not a child of `i` leaves its children unchanged. -/
theorem under_append_of_ne {es : List (Event κ)} {x : Event κ} {i : Nat}
    (h : x.parent ≠ some i) : under (es ++ [x]) i = under es i := by
  simp [under, List.filter_append, h]

/-- An appended child of `i` is its last child. -/
theorem under_append_self {es : List (Event κ)} {x : Event κ} {i : Nat}
    (h : x.parent = some i) : under (es ++ [x]) i = under es i ++ [x] := by
  simp [under, List.filter_append, h]

/-- A frontier under a bound is one under every larger bound. -/
theorem Frontier.mono {es : List (Event κ)} {b b' : Nat} {l : List (Span κ)}
    (h : Frontier es b l) (hb : b ≤ b') : Frontier es b' l := by
  cases l with
  | nil => exact fun e he hp => Nat.le_trans (h e he hp) hb
  | cons s rest =>
    exact ⟨fun e he hp => ⟨(h.1 e he hp).1, Nat.le_trans (h.1 e he hp).2 hb⟩, h.2⟩

/-- Appending an event whose parent is no span of the stack keeps the frontier. -/
theorem Frontier.append {es : List (Event κ)} {x : Event κ} (hx : x.parent ≠ none) :
    ∀ {b : Nat} {l : List (Span κ)}, (∀ s ∈ l, x.parent ≠ some s.index) →
      Frontier es b l → Frontier (es ++ [x]) b l
  | _, [], _, h => by
    intro e he hp
    rcases List.mem_append.1 he with he | he
    · exact h e he hp
    · rw [List.mem_singleton.1 he] at hp; exact absurd hp hx
  | _, s :: rest, hl, h => by
    refine ⟨fun e he hp => ?_, Frontier.append hx (fun u hu => hl u (.tail _ hu)) h.2⟩
    rcases List.mem_append.1 he with he | he
    · exact h.1 e he hp
    · rw [List.mem_singleton.1 he] at hp; exact absurd hp (hl s (.head _))

/-- Crediting the top span changes no index or start, so it keeps the frontier. -/
theorem frontier_credit {es : List (Event κ)} {b length dropped spent : Nat}
    {l : List (Span κ)} : Frontier es b (Span.credit length dropped spent l) ↔ Frontier es b l := by
  cases l <;> exact Iff.rfl

/-- `Chain.pop` for host time, at the stack `finish` leaves. -/
theorem Chain.credit_time {b b' D B : Nat} {s : Span κ} {rest : List (Span κ)}
    (h : Chain Span.start Span.childTime b (s :: rest)) (hb : b ≤ b') :
    Chain Span.start Span.childTime b' (Span.credit (b' - s.start) D B rest) := by
  cases rest with
  | nil => trivial
  | cons p l => exact Chain.pop h hb rfl rfl

/-- `Chain.pop` for heartbeats, at the stack `finish` leaves. -/
theorem Chain.credit_beats {b b' L D : Nat} {s : Span κ} {rest : List (Span κ)}
    (h : Chain Span.beats Span.childBeats b (s :: rest)) (hb : b ≤ b') :
    Chain Span.beats Span.childBeats b' (Span.credit L D (b' - s.beats) rest) := by
  cases rest with
  | nil => trivial
  | cons p l => exact Chain.pop h hb rfl rfl

end Lemmas

/-- The empty thread satisfies the invariant. -/
theorem invariant_empty (id : UInt64) (limit : Nat) :
    (Thread.empty id limit : Thread κ).Invariant :=
  { thread := by simp [empty], limit := by simp [empty], fresh := by simp [empty, indices]
    nodup := by simp [empty, indices], descending := by simp [empty]
    parent_lt := by simp [empty], parent_mem := by simp [empty]
    ordered := by simp [empty], time := trivial, heartbeats := trivial
    within := by simp [empty], contains := by simp [empty], disjoint := by simp [empty]
    frontier := by simp [empty, Frontier], closed := by simp [empty]
    pending := by simp [empty], conserve := by simp [empty] }

/-- `begin` keeps the invariant. -/
theorem invariant_begin {t : Thread κ} (h : t.Invariant) (key : κ) (now beats : Nat)
    (link : Option (UInt64 × Nat)) : (t.begin key now beats link).Invariant := by
  have hlt : ∀ e ∈ t.events.toList, ∀ p, e.parent = some p → p < t.next := fun e he p hp =>
    Nat.lt_trans (h.parent_lt e he p hp)
      (h.fresh _ (List.mem_append_left _ (List.mem_map_of_mem he)))
  have hne : ∀ e ∈ t.events.toList, e.parent ≠ some t.next := fun e he hp =>
    Nat.lt_irrefl _ (hlt e he _ hp)
  have hidx : (t.begin key now beats link).indices =
      t.events.toList.map Event.index ++ t.next :: t.stack.map Span.index := rfl
  refine
    { thread := h.thread, limit := h.limit
      fresh := ?_, nodup := ?_, descending := ?_, parent_lt := h.parent_lt
      parent_mem := ?_, ordered := ?_, time := ?_, heartbeats := ?_, within := h.within
      contains := h.contains, disjoint := h.disjoint, frontier := ?_, closed := h.closed
      pending := ?_, conserve := ?_ }
  · intro i hi
    rw [hidx] at hi
    rcases List.mem_append.1 hi with hi | hi
    · exact Nat.lt_succ_of_lt (h.fresh i (List.mem_append_left _ hi))
    · rcases List.mem_cons.1 hi with rfl | hi
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (h.fresh i (List.mem_append_right _ hi))
  · rw [hidx, List.perm_middle.nodup_iff, List.nodup_cons]
    exact ⟨fun hm => Nat.lt_irrefl _ (h.fresh _ hm), h.nodup⟩
  · refine List.Pairwise.cons (fun j hj => ?_) h.descending
    exact h.fresh j (List.mem_append_right _ hj)
  · intro e he p hp
    have := h.parent_mem e he p hp
    rw [hidx]
    rcases List.mem_append.1 this with hm | hm
    · exact List.mem_append_left _ hm
    · exact List.mem_append_right _ (List.mem_cons_of_mem _ hm)
  · intro e he
    have := h.ordered e he
    exact ⟨this.1, Nat.le_trans this.2 (Nat.le_max_left _ _)⟩
  · exact ⟨Nat.le_refl _, Nat.zero_le _, h.time.mono (Nat.le_max_left _ _)⟩
  · exact ⟨Nat.le_refl _, Nat.zero_le _, h.heartbeats.mono (Nat.le_max_left _ _)⟩
  · exact ⟨fun e he hp => absurd hp (hne e he), h.frontier.mono (Nat.le_max_left _ _)⟩
  · intro s hs
    rcases List.mem_cons.1 hs with rfl | hs
    · have : under t.events.toList t.next = [] :=
        List.filter_eq_nil_iff.2 fun e he => by simpa using hne e he
      show _ = hostTime (under t.events.toList t.next) + 0
      simp [this, hostTime]
    · exact h.pending s hs
  · have := h.conserve
    show (t.events.toList.map Event.self).sum + t.droppedSelf =
      t.rootTime + (0 :: t.stack.map Span.childTime).sum
    simp only [List.sum_cons]
    omega

/-- `finish` keeps the invariant. -/
theorem invariant_finish {t : Thread κ} (h : t.Invariant) (now beats : Nat) (tail : Event.Tail) :
    (t.finish now beats tail).Invariant := by
  obtain ⟨id, limit, events, stack, next, clock, beatClock, rootTime, droppedSelf, clamps,
    unmatched⟩ := t
  cases stack with
  | nil => cases h; constructor <;> assumption
  | cons s rest =>
  have hstop : clock ≤ max clock now := Nat.le_max_left _ _
  have hbs : beatClock ≤ max beatClock beats := Nat.le_max_left _ _
  have hfin : finish ⟨id, limit, events, s :: rest, next, clock, beatClock, rootTime, droppedSelf,
        clamps, unmatched⟩ now beats tail =
      ⟨id, limit,
        if s.index < limit then
          events.push (s.close id (rest.head?.map Span.index) (max clock now)
            (max beatClock beats) tail)
        else events,
        Span.credit (max clock now - s.start)
          (if s.index < limit then 0 else max clock now - s.start) (max beatClock beats - s.beats)
          rest,
        next, max clock now, max beatClock beats,
        rootTime + (if rest.isEmpty then max clock now - s.start else 0),
        droppedSelf + (if s.index < limit then 0 else max clock now - s.start - s.childTime),
        clamps + behind clock now + behind beatClock beats, unmatched⟩ := rfl
  rw [hfin]
  generalize max clock now = stop at hstop ⊢
  generalize max beatClock beats = bs at hbs ⊢
  have hth : ∀ e ∈ events.toList, e.thread = id := h.thread
  have hlim : ∀ e ∈ events.toList, e.index < limit := h.limit
  have hfresh : ∀ i ∈ events.toList.map Event.index ++ s.index :: rest.map Span.index, i < next :=
    h.fresh
  have hnd : (events.toList.map Event.index ++ s.index :: rest.map Span.index).Nodup := h.nodup
  have hdesc : (s.index :: rest.map Span.index).Pairwise (· > ·) := h.descending
  have hplt : ∀ e ∈ events.toList, ∀ p, e.parent = some p → p < e.index := h.parent_lt
  have hpm : ∀ e ∈ events.toList, ∀ p, e.parent = some p →
      p ∈ events.toList.map Event.index ++ s.index :: rest.map Span.index := h.parent_mem
  have hord : ∀ e ∈ events.toList, e.host.start ≤ e.host.stop ∧ e.host.stop ≤ clock := h.ordered
  have htime : Chain Span.start Span.childTime clock (s :: rest) := h.time
  have hbeats : Chain Span.beats Span.childBeats beatClock (s :: rest) := h.heartbeats
  have hwithin : ∀ e ∈ events.toList, e.childTime ≤ e.host.length ∧ e.childBeats ≤ e.beats :=
    h.within
  have hcont : ∀ e ∈ events.toList, ∀ q ∈ events.toList, e.parent = some q.index →
      q.host.start ≤ e.host.start ∧ e.host.stop ≤ q.host.stop := h.contains
  have hdisj : ∀ a ∈ events.toList, ∀ b ∈ events.toList, a.parent = b.parent →
      a.index ≠ b.index → a.host.Disjoint b.host := h.disjoint
  have hF : Frontier events.toList clock (s :: rest) := h.frontier
  have hclosed : ∀ e ∈ events.toList,
      e.childTime = hostTime (under events.toList e.index) + e.droppedTime := h.closed
  have hpend : ∀ u ∈ s :: rest,
      u.childTime = hostTime (under events.toList u.index) + u.droppedTime := h.pending
  have hcons : (events.toList.map Event.self).sum + droppedSelf =
      rootTime + ((s :: rest).map Span.childTime).sum := h.conserve
  obtain ⟨hs1, hs2, hcr⟩ := htime
  obtain ⟨hb1, hb2, hbr⟩ := hbeats
  obtain ⟨hF1, hFr⟩ := hF
  rw [List.pairwise_cons] at hdesc
  have hne : ∀ e ∈ events.toList, ∀ u ∈ s :: rest, e.index ≠ u.index := fun e he u hu =>
    (List.nodup_append.1 hnd).2.2 _ (List.mem_map_of_mem he) _ (List.mem_map_of_mem hu)
  -- Where the parent of the finished span sits.
  have hpar_lt : ∀ p, rest.head?.map Span.index = some p → p < s.index := by
    intro p hp
    cases rest with
    | nil => cases hp
    | cons q r => cases hp; exact hdesc.1 _ (.head _)
  have hpar_mem : ∀ p, rest.head?.map Span.index = some p → p ∈ rest.map Span.index := by
    intro p hp
    cases rest with
    | nil => cases hp
    | cons q r => cases hp; exact .head _
  have hpar_ev : ∀ e ∈ events.toList, rest.head?.map Span.index ≠ some e.index := by
    intro e he hp
    obtain ⟨u, hu, hue⟩ := List.mem_map.1 (hpar_mem _ hp)
    exact hne e he u (.tail _ hu) hue.symm
  have hpar_self : rest.head?.map Span.index ≠ some s.index := fun hp =>
    Nat.lt_irrefl _ (hpar_lt _ hp)
  have hpar_deep : ∀ u ∈ rest.tail, rest.head?.map Span.index ≠ some u.index := by
    intro u hu hp
    cases rest with
    | nil => cases hu
    | cons q r =>
      have := (List.pairwise_cons.1 (List.pairwise_map.1 hdesc.2)).1 u hu
      have := Option.some.inj hp
      omega
  have hsib : ∀ e ∈ events.toList, e.parent = rest.head?.map Span.index →
      e.host.stop ≤ s.start := by
    intro e he hp
    cases rest with
    | nil => exact hFr e he hp
    | cons q r => exact (hFr.1 e he hp).2
  by_cases hl : s.index < limit
  · simp only [hl, ite_true, Nat.add_zero]
    generalize hx : s.close id (rest.head?.map Span.index) stop bs tail = x
    have hxi : x.index = s.index := by rw [← hx]; rfl
    have hxp : x.parent = rest.head?.map Span.index := by rw [← hx]; rfl
    have hxh : x.host = ⟨s.start, stop⟩ := by rw [← hx]; rfl
    have hxt : x.thread = id := by rw [← hx]; rfl
    have hxc : x.childTime = s.childTime := by rw [← hx]; rfl
    have hxd : x.droppedTime = s.droppedTime := by rw [← hx]; rfl
    have hxb : x.beats = bs - s.beats ∧ x.childBeats = s.childBeats := by
      rw [← hx]; exact ⟨rfl, rfl⟩
    have hxl : x.host.length = stop - s.start := by rw [hxh]; rfl
    have hmem : ∀ e, e ∈ (events.push x).toList ↔ e ∈ events.toList ∨ e = x := by
      intro e; simp [Array.toList_push]
    have hidx : (events.push x).toList.map Event.index ++
        (Span.credit (stop - s.start) 0 (bs - s.beats) rest).map Span.index =
        events.toList.map Event.index ++ s.index :: rest.map Span.index := by
      simp [Array.toList_push, Span.map_index_credit, hxi]
    refine
      { thread := ?_, limit := ?_, fresh := ?_, nodup := ?_, descending := ?_
        parent_lt := ?_, parent_mem := ?_, ordered := ?_, time := ?_, heartbeats := ?_
        within := ?_, contains := ?_, disjoint := ?_, frontier := ?_, closed := ?_
        pending := ?_, conserve := ?_ }
    all_goals try dsimp only
    · intro e he
      rcases (hmem e).1 he with he | rfl
      · exact hth e he
      · exact hxt
    · intro e he
      rcases (hmem e).1 he with he | rfl
      · exact hlim e he
      · rw [hxi]; exact hl
    · intro i hi
      exact hfresh i (by simpa only [indices, hidx] using hi)
    · show List.Nodup (_ ++ _)
      rw [hidx]; exact hnd
    · show ((Span.credit _ _ _ rest).map Span.index).Pairwise _
      rw [Span.map_index_credit]; exact hdesc.2
    · intro e he p hp
      rcases (hmem e).1 he with he | rfl
      · exact hplt e he p hp
      · rw [hxi]; exact hpar_lt p (hxp ▸ hp)
    · intro e he p hp
      show p ∈ _ ++ _
      rw [hidx]
      rcases (hmem e).1 he with he | rfl
      · exact hpm e he p hp
      · exact List.mem_append_right _ (.tail _ (hpar_mem p (hxp ▸ hp)))
    · intro e he
      rcases (hmem e).1 he with he | rfl
      · exact ⟨(hord e he).1, Nat.le_trans (hord e he).2 hstop⟩
      · rw [hxh]; exact ⟨Nat.le_trans hs1 hstop, Nat.le_refl _⟩
    · exact Chain.credit_time ⟨hs1, hs2, hcr⟩ hstop
    · exact Chain.credit_beats ⟨hb1, hb2, hbr⟩ hbs
    · intro e he
      rcases (hmem e).1 he with he | rfl
      · exact hwithin e he
      · rw [hxc, hxl, hxb.1, hxb.2]; exact ⟨by omega, by omega⟩
    · intro e he q hq hp
      rcases (hmem e).1 he with he' | rfl
      · rcases (hmem q).1 hq with hq' | rfl
        · exact hcont e he' q hq' hp
        · rw [hxi] at hp
          rw [hxh]
          exact ⟨(hF1 e he' hp).1, Nat.le_trans (hF1 e he' hp).2 hstop⟩
      · rcases (hmem q).1 hq with hq' | rfl
        · exact absurd (hxp ▸ hp) (hpar_ev q hq')
        · rw [hxp, hxi] at hp; exact absurd hp hpar_self
    · intro a ha b hb hab hab'
      rcases (hmem a).1 ha with ha' | rfl <;> rcases (hmem b).1 hb with hb' | rfl
      · exact hdisj a ha' b hb' hab hab'
      · left; rw [hxh]; exact hsib a ha' (hab.trans hxp)
      · right; rw [hxh]; exact hsib b hb' (hab.symm.trans hxp)
      · exact absurd rfl hab'
    · rw [frontier_credit, Array.toList_push]
      cases rest with
      | nil =>
        intro e he hp
        rcases List.mem_append.1 he with he | he
        · exact Nat.le_trans (hord e he).2 hstop
        · rw [List.mem_singleton.1 he, hxh]; exact Nat.le_refl _
      | cons q r =>
        refine ⟨fun e he hp => ?_, Frontier.append (by rw [hxp]; simp) ?_ hFr.2⟩
        · rcases List.mem_append.1 he with he | he
          · exact ⟨(hFr.1 e he hp).1, by have := (hFr.1 e he hp).2; omega⟩
          · rw [List.mem_singleton.1 he, hxh]; exact ⟨hcr.1, Nat.le_refl _⟩
        · intro u hu; rw [hxp]; exact hpar_deep u hu
    · intro e he
      rw [Array.toList_push]
      rcases (hmem e).1 he with he | rfl
      · rw [under_append_of_ne (by rw [hxp]; exact hpar_ev e he)]; exact hclosed e he
      · rw [under_append_of_ne (by rw [hxp, hxi]; exact hpar_self), hxc, hxd, hxi]
        exact hpend s (.head _)
    · rw [Array.toList_push]
      intro u hu
      cases rest with
      | nil => cases hu
      | cons q r =>
        rcases List.mem_cons.1 hu with rfl | hu
        · show q.childTime + (stop - s.start) =
            hostTime (under (events.toList ++ [x]) q.index) + (q.droppedTime + 0)
          rw [under_append_self (by rw [hxp]; rfl), hostTime_append, hpend q (.tail _ (.head _))]
          simp only [hostTime, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hxl]
          omega
        · rw [under_append_of_ne (by rw [hxp]; exact hpar_deep u hu)]
          exact hpend u (.tail _ (.tail _ hu))
    · rw [Array.toList_push, List.map_append, List.sum_append]
      have hsum := Span.sum_credit (stop - s.start) 0 (bs - s.beats) rest
      have hself : x.self = stop - s.start - s.childTime := by
        simp only [Event.self, hxl, hxc]
      simp only [List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] at hcons ⊢
      rw [hself]
      omega
  · simp only [hl, ite_false]
    refine
      { thread := hth, limit := hlim, fresh := ?_, nodup := ?_, descending := ?_
        parent_lt := hplt, parent_mem := ?_, ordered := ?_, time := ?_, heartbeats := ?_
        within := hwithin, contains := hcont, disjoint := hdisj, frontier := ?_
        closed := hclosed, pending := ?_, conserve := ?_ }
    all_goals try dsimp only
    · intro i hi
      simp only [indices, Span.map_index_credit, List.mem_append] at hi
      exact hfresh i (hi.elim (fun hi => List.mem_append_left _ hi)
        fun hi => List.mem_append_right _ (.tail _ hi))
    · show List.Nodup (_ ++ _)
      rw [Span.map_index_credit]
      exact hnd.sublist (List.Sublist.append_left (List.sublist_cons_self _ _) _)
    · show ((Span.credit _ _ _ rest).map Span.index).Pairwise _
      rw [Span.map_index_credit]; exact hdesc.2
    · intro e he p hp
      show p ∈ _ ++ _
      rw [Span.map_index_credit]
      rcases List.mem_append.1 (hpm e he p hp) with hm | hm
      · exact List.mem_append_left _ hm
      · rcases List.mem_cons.1 hm with rfl | hm
        · exact absurd (Nat.lt_trans (hplt e he _ hp) (hlim e he)) hl
        · exact List.mem_append_right _ hm
    · intro e he
      exact ⟨(hord e he).1, Nat.le_trans (hord e he).2 hstop⟩
    · exact Chain.credit_time ⟨hs1, hs2, hcr⟩ hstop
    · exact Chain.credit_beats ⟨hb1, hb2, hbr⟩ hbs
    · rw [frontier_credit]; exact hFr.mono (Nat.le_trans hs1 hstop)
    · intro u hu
      cases rest with
      | nil => cases hu
      | cons q r =>
        rcases List.mem_cons.1 hu with rfl | hu
        · show q.childTime + (stop - s.start) =
            hostTime (under events.toList q.index) + (q.droppedTime + (stop - s.start))
          rw [hpend q (.tail _ (.head _))]
          omega
        · exact hpend u (.tail _ (.tail _ hu))
    · have hsum := Span.sum_credit (stop - s.start) (stop - s.start) (bs - s.beats) rest
      simp only [List.map_cons, List.sum_cons] at hcons
      show (events.toList.map Event.self).sum + (droppedSelf + (stop - s.start - s.childTime)) =
        rootTime + (if rest.isEmpty then stop - s.start else 0) +
          ((Span.credit _ _ _ rest).map Span.childTime).sum
      omega

/-- Every call keeps the invariant. -/
theorem invariant_apply {t : Thread κ} (h : t.Invariant) (o : Call κ) : (t.apply o).Invariant := by
  cases o with
  | begin key now beats link => exact invariant_begin h key now beats link
  | finish now beats tail => exact invariant_finish h now beats tail

/-- Every sequence of calls keeps the invariant; from `invariant_empty`, it holds for every
recording. -/
theorem invariant_foldl {t : Thread κ} (h : t.Invariant) (calls : List (Call κ)) :
    (calls.foldl apply t).Invariant := by
  induction calls generalizing t with
  | nil => exact h
  | cons o calls ih => exact ih (invariant_apply h o)

/-- The events of a thread nest (`WellNested`). -/
theorem wellNested {t : Thread κ} (h : t.Invariant) : WellNested t.events.toList := by
  refine ⟨fun e he => (h.ordered e he).1, fun e he q hq _ hp => ?_, fun a ha b hb _ =>
    h.disjoint a ha b hb, ?_⟩
  · exact ⟨h.parent_lt e he _ hp, h.contains e he q hq hp⟩
  · have hmap : (t.events.toList.map fun e => (e.thread, e.index)) =
        (t.events.toList.map Event.index).map fun i => (t.id, i) := by
      rw [List.map_map]
      exact List.map_congr_left fun e he => by simp [h.thread e he]
    rw [hmap]
    exact List.pairwise_map.2 <|
      (List.nodup_append.1 h.nodup).1.imp fun hij heq => hij (Prod.mk.inj heq).2

/-- With no span open, the parent of every event is stored. -/
theorem parent_mem {t : Thread κ} (h : t.Invariant) (ho : t.stack = []) {e : Event κ}
    (he : e ∈ t.events) {p : Nat} (hp : e.parent = some p) : ∃ q ∈ t.events, q.index = p := by
  have := h.parent_mem e (Array.mem_def.1 he) p hp
  simp only [indices, ho, List.map_nil, List.append_nil, List.mem_map] at this
  obtain ⟨q, hq, rfl⟩ := this
  exact ⟨q, Array.mem_def.2 hq, rfl⟩

/-- An event's `childTime` is the host time of its stored children plus its `droppedTime`. -/
theorem childTime_eq {t : Thread κ} (h : t.Invariant) {e : Event κ} (he : e ∈ t.events) :
    e.childTime = ((children t.events.toList e).map (·.host.length)).sum + e.droppedTime := by
  have he := Array.mem_def.1 he
  have : children t.events.toList e = under t.events.toList e.index :=
    List.filter_eq_self.2 fun c hc => by
      simp [h.thread c (List.mem_filter.1 hc).1, h.thread e he]
  rw [this]
  exact h.closed e he

/-- An event's `childTime` is at most its length, so its self time is length minus children. -/
theorem childTime_le {t : Thread κ} (h : t.Invariant) {e : Event κ} (he : e ∈ t.events) :
    e.childTime ≤ e.host.length :=
  (h.within e (Array.mem_def.1 he)).1

/-- An event's `childBeats` is at most its heartbeats. -/
theorem childBeats_le {t : Thread κ} (h : t.Invariant) {e : Event κ} (he : e ∈ t.events) :
    e.childBeats ≤ e.beats :=
  (h.within e (Array.mem_def.1 he)).2

/-- With no span open, the self times of the events plus the self time of the spans that were not
stored add up to the host time of the root spans. -/
theorem sum_self {t : Thread κ} (h : t.Invariant) (ho : t.stack = []) :
    (t.events.toList.map Event.self).sum + t.droppedSelf = t.rootTime := by
  have := h.conserve
  rw [ho] at this
  simpa using this

/-- Every stored event has an index below `limit`. -/
theorem index_lt_limit {t : Thread κ} (h : t.Invariant) {e : Event κ} (he : e ∈ t.events) :
    e.index < t.limit :=
  h.limit e (Array.mem_def.1 he)

end Thread

end Profiler
end TorchLean

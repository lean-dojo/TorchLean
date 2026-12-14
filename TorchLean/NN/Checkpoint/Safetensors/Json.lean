/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.List.Nodup
public import TorchLean.NN.Text.Unicode
public import FloatLib.Numerics.Quantization.Deterministic.ShiftRight

/-!
# JSON readers over bytes, each with its twin over a byte array

The readers of a safetensors header. Each one is specified on a list of bytes, where its round
trip is an induction, and runs on a `ByteArray` and a position, which is linear in the bytes read
and holds no list: `Reader.agrees` proves, for every array and position, that the array reader
returns what the list reader returns on `view b i`, the bytes from position `i` on. The theorems
proved over lists hold for what the array readers return.

- `Reader α`: a parser that consumes at least one byte when it succeeds (`shrinks`), so readers of
  sequences terminate; `Scanner α` may consume nothing. `Reads put r` says that `r` reads `x`
  back from `put x` in front of any remainder that does not start with a digit.
- Primitives, each with its round trip: natural numbers (`nat`, `reads_nat`), strings with every
  escape of RFC 8259 and raw UTF-8 (`string`, `reads_string`), the literal `null` (`null`,
  `reads_null`), arrays and objects of any items (`seq`, `reads_seq`) and object members
  (`member`, `reads_member`).
- `value d` recognizes any JSON value with at most `d` nested arrays and objects, as
  `serde_json` 1.0 parses one into its buffered `Content` (`Deserializer::deserialize_any`): every
  JSON number, with `serde_json`'s range check (`number`, `numberInRange`: a number whose
  significand and exponent `f64_from_parts` would take to infinity is refused), strings, `true`,
  `false`, `null`, and arrays and objects, where an object with a key twice is refused.
- The combinators `Reader.map`, `filterMap`, `orElse`, `andThen`, `dispatch` and `Scanner.bind`
  prove their agreement once, so every reader built from them has its array twin.

Whitespace is JSON's: space, tab, line feed and carriage return.

These readers do not reuse `TorchLean.Certificate.DecimalJson`, the verified reader of
certificates: that one reads a `String` as `Lean.Json.parse` does (a lone surrogate escape becomes
U+FFFD), while a safetensors header is bytes that `serde_json` reads, which refuses a lone
surrogate. A key twice in one object is refused here (`value`), which `serde_json` itself accepts
(`docs/SAFETENSORS.md`).
-/

@[expose] public section

namespace TorchLean.Checkpoint.Safetensors.Json

/-! ## Bytes and views -/

/-- Bytes as a list: the readers are specified on it and their round trips are inductions on it. -/
abbrev Bytes := List UInt8

/-- The bytes of `b` from position `i` on. -/
def view (b : ByteArray) (i : Nat) : Bytes := b.data.toList.drop i

/-- A view has the bytes after its position. -/
theorem length_view (b : ByteArray) (i : Nat) : (view b i).length = b.size - i := by
  unfold view
  rw [List.length_drop, Array.length_toList]
  rfl

/-- A view inside the array starts with the byte at its position. -/
theorem view_cons {b : ByteArray} {i : Nat} (h : i < b.size) :
    view b i = b[i] :: view b (i + 1) := by
  unfold view
  rw [List.drop_eq_getElem_cons (by rw [Array.length_toList]; exact h), Array.getElem_toList]
  rfl

/-- A view at or past the end is empty. -/
theorem view_nil {b : ByteArray} {i : Nat} (h : b.size ≤ i) : view b i = [] := by
  unfold view
  rw [List.drop_eq_nil_iff, Array.length_toList]
  exact h

/-- The view at position `0` is all the bytes. -/
theorem view_zero (b : ByteArray) : view b 0 = b.data.toList := List.drop_zero

/-- The bytes of an array with one more byte. -/
theorem toList_push (a : ByteArray) (c : UInt8) :
    (a.push c).data.toList = a.data.toList ++ [c] := by
  rw [ByteArray.data_push, Array.toList_push]

/-! ## Whitespace and digits -/

/-- JSON whitespace: space, tab, line feed and carriage return. -/
def isSpace (b : UInt8) : Bool := b == 32 || b == 9 || b == 10 || b == 13

/-- An ASCII decimal digit. -/
def isDigit (b : UInt8) : Bool := 48 ≤ b && b ≤ 57

/-- A digit is not whitespace. -/
theorem isSpace_of_isDigit {b : UInt8} (h : isDigit b = true) : isSpace b = false := by
  revert h; revert b; decide

/-- The bytes after the leading whitespace. -/
def skip (bs : Bytes) : Bytes := bs.dropWhile isSpace

/-- Skipping whitespace never lengthens the bytes. -/
theorem length_skip_le (bs : Bytes) : (skip bs).length ≤ bs.length :=
  (List.dropWhile_suffix isSpace).length_le

/-- Bytes that start with a non-space byte are their own `skip`. -/
theorem skip_cons_of_not_space {b : UInt8} (h : isSpace b = false) (bs : Bytes) :
    skip (b :: bs) = b :: bs := by
  simp [skip, h]

/-- The position after the whitespace at position `i`. -/
def skipAt (b : ByteArray) (i : Nat) : Nat :=
  if h : i < b.size then if isSpace b[i] then skipAt b (i + 1) else i else i
termination_by b.size - i

/-- `skipAt` skips what `skip` skips. -/
theorem view_skipAt (b : ByteArray) (i : Nat) : view b (skipAt b i) = skip (view b i) := by
  fun_induction skipAt b i with
  | case1 i h hs ih => rw [ih, view_cons h]; simp only [skip, List.dropWhile_cons, hs, ↓reduceIte]
  | case2 i h hs =>
    rw [view_cons h]; simp only [skip, List.dropWhile_cons, hs, Bool.false_eq_true, ↓reduceIte]
  | case3 i h => rw [view_nil (by omega)]; rfl

/-- `skipAt` never moves back. -/
theorem le_skipAt (b : ByteArray) (i : Nat) : i ≤ skipAt b i := by
  fun_induction skipAt b i <;> omega

/-- A remainder that does not start with a digit, so a number before it ends where it should. -/
def Delimited (rest : Bytes) : Prop := ∀ b ∈ rest.head?, isDigit b = false

/-- Bytes that start with a non-digit are `Delimited`. -/
theorem delimited_cons {b : UInt8} (h : isDigit b = false) (rest : Bytes) :
    Delimited (b :: rest) := by
  simp [Delimited, h]

/-- No bytes are `Delimited`. -/
theorem delimited_nil : Delimited [] := by simp [Delimited]

/-! ## Readers and scanners -/

/-- A parser that may consume nothing, specified on lists and run on arrays. -/
structure Scanner (α : Type) where
  /-- The value at the head of the bytes and the bytes after it. -/
  run : Bytes → Option (α × Bytes)
  /-- What is left is never longer than what was read. -/
  le : ∀ {bs a rest}, run bs = some (a, rest) → rest.length ≤ bs.length
  /-- The value at position `i` of an array and the position after it. -/
  scan : ByteArray → Nat → Option (α × Nat)
  /-- `scan` returns what `run` returns on the view. -/
  agrees : ∀ b i, (scan b i).map (fun p => (p.1, view b p.2)) = run (view b i)

/-- A parser that consumes at least one byte whenever it succeeds, specified on lists and run on
arrays. -/
structure Reader (α : Type) where
  /-- The value at the head of the bytes and the bytes after it. -/
  run : Bytes → Option (α × Bytes)
  /-- What is left is shorter than what was read. -/
  shrinks : ∀ {bs a rest}, run bs = some (a, rest) → rest.length < bs.length
  /-- The value at position `i` of an array and the position after it. -/
  scan : ByteArray → Nat → Option (α × Nat)
  /-- `scan` returns what `run` returns on the view. -/
  agrees : ∀ b i, (scan b i).map (fun p => (p.1, view b p.2)) = run (view b i)

/-- A successful scan is a successful run on the view. -/
theorem Reader.run_of_scan {α : Type} (r : Reader α) {b : ByteArray} {i j : Nat} {a : α}
    (h : r.scan b i = some (a, j)) : r.run (view b i) = some (a, view b j) := by
  rw [← r.agrees, h]; rfl

/-- A failed scan is a failed run on the view. -/
theorem Reader.run_of_scan_none {α : Type} (r : Reader α) {b : ByteArray} {i : Nat}
    (h : r.scan b i = none) : r.run (view b i) = none := by
  rw [← r.agrees, h]; rfl

/-- A successful scan moves forward inside the array. -/
theorem Reader.scan_lt {α : Type} (r : Reader α) {b : ByteArray} {i j : Nat} {a : α}
    (h : r.scan b i = some (a, j)) : b.size - j < b.size - i := by
  have := r.shrinks (r.run_of_scan h)
  rwa [length_view, length_view] at this

/-- A successful scan is a successful run on the view. -/
theorem Scanner.run_of_scan {α : Type} (s : Scanner α) {b : ByteArray} {i j : Nat} {a : α}
    (h : s.scan b i = some (a, j)) : s.run (view b i) = some (a, view b j) := by
  rw [← s.agrees, h]; rfl

/-- A failed scan is a failed run on the view. -/
theorem Scanner.run_of_scan_none {α : Type} (s : Scanner α) {b : ByteArray} {i : Nat}
    (h : s.scan b i = none) : s.run (view b i) = none := by
  rw [← s.agrees, h]; rfl

/-- `r` inverts `put`: it reads `x` back from `put x` followed by any remainder that does not
start with a digit, and returns that remainder. -/
def Reads {α : Type} (put : α → Bytes) (r : Reader α) : Prop :=
  ∀ x rest, Delimited rest → r.run (put x ++ rest) = some (x, rest)

/-- The bytes `put x` start with a byte that is neither whitespace nor `stop`. -/
def Starts {α : Type} (put : α → Bytes) (stop : UInt8) : Prop :=
  ∀ x, ∃ b t, put x = b :: t ∧ isSpace b = false ∧ b ≠ stop

namespace Scanner

/-- Return `a` and consume nothing. -/
def pure {α : Type} (a : α) : Scanner α where
  run bs := some (a, bs)
  le := by intro bs a' rest h; cases h; exact Nat.le_refl _
  scan _ i := some (a, i)
  agrees _ _ := rfl

/-- Fail. -/
def fail {α : Type} : Scanner α where
  run _ := none
  le := by intro _ _ _ h; cases h
  scan _ _ := none
  agrees _ _ := rfl

/-- Run `s`, then `k` of its value. -/
def bind {α β : Type} (s : Scanner α) (k : α → Scanner β) : Scanner β where
  run bs := match s.run bs with
    | some (a, rest) => (k a).run rest
    | none => none
  le := by
    intro bs b rest h
    split at h
    · next a r hs => exact Nat.le_trans ((k a).le h) (s.le hs)
    · cases h
  scan b i := match s.scan b i with
    | some (a, j) => (k a).scan b j
    | none => none
  agrees b i := by
    cases hs : s.scan b i with
    | none => simp [s.run_of_scan_none hs]
    | some p =>
      obtain ⟨a, j⟩ := p
      simp only [s.run_of_scan hs]
      exact (k a).agrees b j

/-- The next byte, if any, without consuming it. -/
def peek : Scanner (Option UInt8) where
  run bs := some (bs.head?, bs)
  le := by intro bs a rest h; cases h; exact Nat.le_refl _
  scan b i := some ((if h : i < b.size then some b[i] else none), i)
  agrees b i := by
    by_cases h : i < b.size
    · simp [h, view_cons h]
    · simp [h, view_nil (show b.size ≤ i by omega)]

/-- Consume one byte. -/
def advance : Scanner Unit where
  run bs := match bs with
    | _ :: t => some ((), t)
    | [] => none
  le := by
    intro bs a rest h
    split at h
    · cases h; simp
    · cases h
  scan b i := if i < b.size then some ((), i + 1) else none
  agrees b i := by
    by_cases h : i < b.size
    · simp [h, view_cons h]
    · simp [h, view_nil (show b.size ≤ i by omega)]

/-- The position after the bytes satisfying `p` from position `i`. -/
def spanEnd (p : UInt8 → Bool) (b : ByteArray) (i : Nat) : Nat :=
  if h : i < b.size then if p b[i] then spanEnd p b (i + 1) else i else i
termination_by b.size - i

/-- `spanEnd` stops where `takeWhile` and `dropWhile` split the bytes. -/
theorem spanEnd_spec (p : UInt8 → Bool) (b : ByteArray) (i : Nat) :
    i ≤ spanEnd p b i ∧ view b (spanEnd p b i) = (view b i).dropWhile p ∧
      (view b i).takeWhile p = (view b i).take (spanEnd p b i - i) := by
  fun_induction spanEnd p b i with
  | case1 i h hp ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    rw [view_cons h, List.dropWhile_cons, ite_eq_left hp, List.takeWhile_cons, ite_eq_left hp, h3,
      show spanEnd p b (i + 1) - i = (spanEnd p b (i + 1) - (i + 1)) + 1 by omega,
      List.take_succ_cons]
    exact ⟨by omega, h2, rfl⟩
  | case2 i h hp =>
    rw [view_cons h, List.dropWhile_cons, ite_eq_right hp, List.takeWhile_cons, ite_eq_right hp]
    simp
  | case3 i h =>
    rw [view_nil (show b.size ≤ i by omega)]
    simp

/-- The bytes satisfying `p` at the head, possibly none, as an array. -/
def span (p : UInt8 → Bool) : Scanner ByteArray where
  run bs := some (⟨(bs.takeWhile p).toArray⟩, bs.dropWhile p)
  le := by
    intro bs a rest h
    cases h
    exact (List.dropWhile_suffix p).length_le
  scan b i := let j := spanEnd p b i; some (b.extract i j, j)
  agrees b i := by
    obtain ⟨h1, h2, h3⟩ := spanEnd_spec p b i
    simp only [Option.map_some, h2, h3, Option.some.injEq, Prod.mk.injEq, and_true]
    apply ByteArray.ext
    simp only [ByteArray.data_extract]
    apply Array.toList_inj.mp
    simp [Array.toList_extract, view, List.extract]

/-- If the next byte is `c`, consume it and run `s`; otherwise consume nothing. -/
def option {α : Type} (c : UInt8) (s : Scanner α) : Scanner (Option α) :=
  peek.bind fun x => if x = some c then advance.bind fun _ => s.bind fun a => pure (some a)
    else pure none

/-- If the next byte is in `cs`, consume it and return it; otherwise consume nothing. -/
def oneOf (cs : Bytes) : Scanner (Option UInt8) :=
  peek.bind fun x => match x with
    | some c => if c ∈ cs then advance.bind fun _ => pure (some c) else pure none
    | none => pure none

/-- The bytes `w`, exactly. -/
def word : Bytes → Scanner Unit
  | [] => pure ()
  | c :: cs => peek.bind fun x => if x = some c then advance.bind fun _ => word cs else fail

end Scanner

namespace Reader

/-- The values of `r` under `f`. -/
def map {α β : Type} (f : α → β) (r : Reader α) : Reader β where
  run bs := (r.run bs).map fun p => (f p.1, p.2)
  shrinks := by
    intro bs b rest h
    cases hr : r.run bs with
    | none => simp [hr] at h
    | some p =>
      simp only [hr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨-, rfl⟩ := h
      exact r.shrinks hr
  scan b i := (r.scan b i).map fun p => (f p.1, p.2)
  agrees b i := by rw [← r.agrees]; cases r.scan b i <;> rfl

/-- The values of `r` that `f` takes to some value, as those values. -/
def filterMap {α β : Type} (r : Reader α) (f : α → Option β) : Reader β where
  run bs := match r.run bs with
    | some (a, rest) => (f a).map fun c => (c, rest)
    | none => none
  shrinks := by
    intro bs c rest h
    split at h
    · next a r' hr =>
      cases hf : f a with
      | none => simp [hf] at h
      | some c' =>
        simp only [hf, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨-, rfl⟩ := h
        exact r.shrinks hr
    · cases h
  scan b i := match r.scan b i with
    | some (a, j) => (f a).map fun c => (c, j)
    | none => none
  agrees b i := by
    cases hs : r.scan b i with
    | none => simp [r.run_of_scan_none hs]
    | some p =>
      obtain ⟨a, j⟩ := p
      simp only [r.run_of_scan hs]
      cases f a <;> rfl

/-- `r`, or `s` where `r` fails. -/
def orElse {α : Type} (r s : Reader α) : Reader α where
  run bs := match r.run bs with
    | some p => some p
    | none => s.run bs
  shrinks := by
    intro bs a rest h
    split at h
    · next p hr => cases h; exact r.shrinks hr
    · exact s.shrinks h
  scan b i := match r.scan b i with
    | some p => some p
    | none => s.scan b i
  agrees b i := by
    cases hs : r.scan b i with
    | none => simp only [r.run_of_scan_none hs]; exact s.agrees b i
    | some p => obtain ⟨a, j⟩ := p; simp [r.run_of_scan hs]

/-- Run `r`, then the scanner `k` of its value. -/
def andThen {α β : Type} (r : Reader α) (k : α → Scanner β) : Reader β where
  run bs := match r.run bs with
    | some (a, rest) => (k a).run rest
    | none => none
  shrinks := by
    intro bs c rest h
    split at h
    · next a r' hr => exact Nat.lt_of_le_of_lt ((k a).le h) (r.shrinks hr)
    · cases h
  scan b i := match r.scan b i with
    | some (a, j) => (k a).scan b j
    | none => none
  agrees b i := by
    cases hs : r.scan b i with
    | none => simp [r.run_of_scan_none hs]
    | some p =>
      obtain ⟨a, j⟩ := p
      simp only [r.run_of_scan hs]
      exact (k a).agrees b j

/-- The reader `k c` for the first byte `c` after whitespace, run on the bytes before that
whitespace. -/
def dispatch {α : Type} (k : UInt8 → Reader α) : Reader α where
  run bs := match skip bs with
    | c :: _ => (k c).run bs
    | [] => none
  shrinks := by
    intro bs a rest h
    split at h
    · exact (k _).shrinks h
    · cases h
  scan b i := let j := skipAt b i; if h : j < b.size then (k b[j]).scan b i else none
  agrees b i := by
    simp only
    have hs := view_skipAt b i
    by_cases h : skipAt b i < b.size
    · rw [dite_eq_left h, ← hs, view_cons h]
      exact (k _).agrees b i
    · rw [dite_eq_right h, ← hs, view_nil (show b.size ≤ skipAt b i by omega)]
      rfl

/-- One byte satisfying `p`, after whitespace. -/
def one (p : UInt8 → Bool) : Reader UInt8 where
  run bs := match skip bs with
    | c :: rest => if p c then some (c, rest) else none
    | [] => none
  shrinks := by
    intro bs a rest h
    have hle := length_skip_le bs
    split at h
    · next c t ht =>
      split at h
      · cases h; rw [ht] at hle; simp at hle; omega
      · cases h
    · cases h
  scan b i := let j := skipAt b i
    if h : j < b.size then if p b[j] then some (b[j], j + 1) else none else none
  agrees b i := by
    simp only
    have hs := view_skipAt b i
    by_cases h : skipAt b i < b.size
    · rw [dite_eq_left h, ← hs, view_cons h]
      by_cases hp : p b[skipAt b i] = true <;> simp [hp]
    · rw [dite_eq_right h, ← hs, view_nil (show b.size ≤ skipAt b i by omega)]
      rfl

/-- What `map` runs. -/
theorem run_map {α β : Type} (f : α → β) (r : Reader α) (bs : Bytes) :
    (r.map f).run bs = (r.run bs).map fun p => (f p.1, p.2) := rfl

/-- What `filterMap` runs. -/
theorem run_filterMap {α β : Type} (r : Reader α) (f : α → Option β) (bs : Bytes) :
    (r.filterMap f).run bs = match r.run bs with
      | some (a, rest) => (f a).map fun c => (c, rest)
      | none => none := rfl

/-- `orElse` returns what its first reader returns, when it returns something. -/
theorem run_orElse_of_some {α : Type} {r : Reader α} (s : Reader α) {bs : Bytes} {p : α × Bytes}
    (h : r.run bs = some p) : (r.orElse s).run bs = some p := by
  show (match r.run bs with | some p => some p | none => s.run bs) = _
  rw [h]

/-- `dispatch k` on bytes that start with a non-space byte `c` is `k c`. -/
theorem dispatch_run {α : Type} (k : UInt8 → Reader α) {c : UInt8} (hc : isSpace c = false)
    (bs : Bytes) : (dispatch k).run (c :: bs) = (k c).run (c :: bs) := by
  show (match skip (c :: bs) with | c :: _ => (k c).run _ | [] => none) = _
  rw [skip_cons_of_not_space hc]

end Reader

/-! ## The byte `c` -/

/-- Read the byte `c` after whitespace. -/
def expect (c : UInt8) (bs : Bytes) : Option Bytes :=
  match skip bs with
  | b :: rest => if b = c then some rest else none
  | [] => none

/-- `expect` on an array. -/
def expectAt (c : UInt8) (b : ByteArray) (i : Nat) : Option Nat :=
  let j := skipAt b i
  if h : j < b.size then if b[j] = c then some (j + 1) else none else none

/-- `expectAt` returns what `expect` returns. -/
theorem expectAt_agrees (c : UInt8) (b : ByteArray) (i : Nat) :
    (expectAt c b i).map (view b) = expect c (view b i) := by
  unfold expectAt expect
  simp only
  rw [← view_skipAt]
  by_cases h : skipAt b i < b.size
  · rw [dite_eq_left h, view_cons h]
    by_cases hc : b[skipAt b i] = c <;> simp [hc]
  · rw [dite_eq_right h, view_nil (show b.size ≤ skipAt b i by omega)]
    rfl

/-- `expect` consumes at least the byte it expects. -/
theorem expect_length {c : UInt8} {bs rest : Bytes} (h : expect c bs = some rest) :
    rest.length < bs.length := by
  unfold expect at h
  have hle := length_skip_le bs
  split at h
  · next b t ht =>
    split at h
    · cases h
      rw [ht] at hle
      simp at hle
      omega
    · cases h
  · cases h

/-- `expect c` reads `c` at the head of the bytes when `c` is not whitespace. -/
theorem expect_cons {c : UInt8} (h : isSpace c = false) (rest : Bytes) :
    expect c (c :: rest) = some rest := by
  simp [expect, skip_cons_of_not_space h]

/-! ## Natural numbers -/

/-- The decimal digits of `n`, most significant first, with no leading zero. -/
def natBytes (n : Nat) : Bytes :=
  if n < 10 then [(n + 48).toUInt8] else natBytes (n / 10) ++ [(n % 10 + 48).toUInt8]
decreasing_by omega

/-- Read decimal digits onto `acc`, stopping at the first byte that is not a digit. -/
def digits (acc : Nat) : Bytes → Nat × Bytes
  | b :: rest => if isDigit b then digits (acc * 10 + (b.toNat - 48)) rest else (acc, b :: rest)
  | [] => (acc, [])

/-- `digits` on an array: the value and the position after the digits. -/
def digitsAt (acc : Nat) (b : ByteArray) (i : Nat) : Nat × Nat :=
  if h : i < b.size then
    if isDigit b[i] then digitsAt (acc * 10 + (b[i].toNat - 48)) b (i + 1) else (acc, i)
  else (acc, i)
termination_by b.size - i

/-- `digits` never lengthens the bytes. -/
theorem digits_length_le (acc : Nat) (bs : Bytes) : (digits acc bs).2.length ≤ bs.length := by
  induction bs generalizing acc with
  | nil => simp [digits]
  | cons b bs ih =>
    unfold digits
    split
    · exact Nat.le_succ_of_le (ih _)
    · simp

/-- `digits` takes a leading digit into the accumulator. -/
theorem digits_cons {b : UInt8} (h : isDigit b = true) (acc : Nat) (rest : Bytes) :
    digits acc (b :: rest) = digits (acc * 10 + (b.toNat - 48)) rest := by
  simp [digits, h]

/-- `digitsAt` returns what `digits` returns. -/
theorem digitsAt_agrees (acc : Nat) (b : ByteArray) (i : Nat) :
    ((digitsAt acc b i).1, view b (digitsAt acc b i).2) = digits acc (view b i) := by
  fun_induction digitsAt acc b i with
  | case1 acc i h hd ih => rw [ih, view_cons h, digits_cons hd]
  | case2 acc i h hd => rw [view_cons h]; simp [digits, hd]
  | case3 acc i h => rw [view_nil (show b.size ≤ i by omega)]; rfl

/-- `digits` stops at once before a non-digit. -/
theorem digits_delimited {rest : Bytes} (h : Delimited rest) (acc : Nat) :
    digits acc rest = (acc, rest) := by
  cases rest with
  | nil => rfl
  | cons b t => simp [digits, h b (by simp)]

private theorem toNat_digit {d : Nat} (h : d < 10) : ((d + 48).toUInt8).toNat = d + 48 := by
  rw [Nat.toUInt8, UInt8.toNat_ofNat']
  exact Nat.mod_eq_of_lt (by omega)

private theorem isDigit_digit {d : Nat} (h : d < 10) : isDigit (d + 48).toUInt8 = true := by
  simp only [isDigit, Bool.and_eq_true, decide_eq_true_eq, UInt8.le_iff_toNat_le, toNat_digit h]
  exact ⟨by simp, by simp; omega⟩

/-- `digits` reads the digits of `n` onto an accumulator, whatever follows them. -/
theorem digits_natBytes (n acc : Nat) (rest : Bytes) :
    digits acc (natBytes n ++ rest) = digits (acc * 10 ^ (natBytes n).length + n) rest := by
  induction n using Nat.strongRecOn generalizing acc rest with
  | _ n ih =>
    rw [natBytes]
    by_cases hn : n < 10
    · simp only [hn, ↓reduceIte, List.singleton_append, List.length_singleton, Nat.pow_one]
      rw [digits_cons (isDigit_digit hn), toNat_digit hn, Nat.add_sub_cancel]
    · simp only [hn, ↓reduceIte, List.append_assoc, List.singleton_append, List.length_append,
        List.length_singleton]
      have hd : n % 10 < 10 := Nat.mod_lt _ (by omega)
      rw [ih (n / 10) (by omega) acc _, digits_cons (isDigit_digit hd), toNat_digit hd,
        Nat.add_sub_cancel, Nat.pow_succ, ← Nat.mul_assoc]
      have := Nat.div_add_mod n 10
      generalize acc * 10 ^ (natBytes (n / 10)).length = x
      congr 1
      omega

/-- The first digit of a positive number is not `0`. -/
theorem head_natBytes {n : Nat} (hn : 0 < n) :
    ∃ b t, natBytes n = b :: t ∧ isDigit b = true ∧ b ≠ 48 := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    by_cases h10 : n < 10
    · refine ⟨(n + 48).toUInt8, [], by rw [natBytes]; simp [h10], isDigit_digit h10, ?_⟩
      intro h
      have := congrArg UInt8.toNat h
      rw [toNat_digit h10] at this
      simp at this
      omega
    · obtain ⟨b, t, ht, hd, h0⟩ := ih (n / 10) (by omega) (by omega)
      refine ⟨b, t ++ [(n % 10 + 48).toUInt8], ?_, hd, h0⟩
      rw [natBytes]
      simp [h10, ht]

/-- Zero is written as the one digit `0`. -/
theorem natBytes_zero : natBytes 0 = [48] := by
  simp [natBytes]

/-- A natural number: digits after whitespace, with no leading zero (`0` alone is allowed). -/
def readNat (bs : Bytes) : Option (Nat × Bytes) :=
  match skip bs with
  | b :: rest =>
    if isDigit b then
      let read := digits 0 (b :: rest)
      if b = 48 ∧ read.2.length < rest.length then none else some read
    else none
  | [] => none

/-- `readNat` on an array. -/
def natAt (b : ByteArray) (i : Nat) : Option (Nat × Nat) :=
  let j := skipAt b i
  if h : j < b.size then
    if isDigit b[j] then
      let r := digitsAt 0 b j
      if b[j] = 48 ∧ b.size - r.2 < b.size - (j + 1) then none else some r
    else none
  else none

/-- `readNat` consumes at least one digit. -/
theorem readNat_shrinks {bs : Bytes} {a : Nat} {rest : Bytes}
    (h : readNat bs = some (a, rest)) : rest.length < bs.length := by
  unfold readNat at h
  have hle := length_skip_le bs
  split at h
  · next b t ht =>
    rw [ht] at hle
    split at h
    · next hb =>
      have hd := digits_length_le (0 * 10 + (b.toNat - 48)) t
      rw [digits_cons hb] at h
      dsimp only at h
      split at h
      · cases h
      · simp only [Option.some.injEq] at h
        rw [h] at hd
        simp only [List.length_cons] at hle hd
        omega
    · cases h
  · cases h

/-- The reader of natural numbers. -/
def nat : Reader Nat where
  run := readNat
  shrinks := readNat_shrinks
  scan := natAt
  agrees b i := by
    unfold natAt readNat
    simp only
    rw [← view_skipAt]
    by_cases h : skipAt b i < b.size
    · rw [dite_eq_left h, view_cons h]
      simp only
      by_cases hd : isDigit b[skipAt b i] = true
      · rw [ite_eq_left hd, ite_eq_left hd]
        have ha := digitsAt_agrees 0 b (skipAt b i)
        rw [view_cons h] at ha
        rw [← ha, length_view, length_view]
        split <;> simp
      · simp [hd]
    · rw [dite_eq_right h, view_nil (show b.size ≤ skipAt b i by omega)]
      rfl

/-- `nat` reads every number back from its digits, in front of any non-digit. -/
theorem reads_nat : Reads natBytes nat := by
  intro n rest hrest
  show readNat _ = _
  have hdig := digits_natBytes n 0 rest
  rw [Nat.zero_mul, Nat.zero_add, digits_delimited hrest] at hdig
  by_cases hn : n = 0
  · subst hn
    rw [natBytes_zero] at hdig ⊢
    have h48 : isDigit (48 : UInt8) = true := by decide
    simp only [List.cons_append, List.nil_append] at hdig ⊢
    simp [readNat, skip_cons_of_not_space (isSpace_of_isDigit h48), h48, hdig]
  · obtain ⟨b, t, ht, hd, h0⟩ := head_natBytes (Nat.pos_of_ne_zero hn)
    rw [ht] at hdig ⊢
    simp only [List.cons_append] at hdig ⊢
    simp [readNat, skip_cons_of_not_space (isSpace_of_isDigit hd), hd, hdig, h0]

/-- The digits of a number start with a digit, which is neither whitespace nor `]`. -/
theorem starts_natBytes : Starts natBytes 93 := by
  intro n
  by_cases hn : n = 0
  · subst hn; exact ⟨48, [], natBytes_zero, by decide, by decide⟩
  · obtain ⟨b, t, ht, hd, -⟩ := head_natBytes (Nat.pos_of_ne_zero hn)
    refine ⟨b, t, ht, isSpace_of_isDigit hd, ?_⟩
    rintro rfl
    exact absurd hd (by decide)

/-! ## Strings -/

/-- A lowercase hexadecimal digit of `d < 16`. -/
def hexDigit (d : Nat) : UInt8 := if d < 10 then (d + 48).toUInt8 else (d + 87).toUInt8

/-- `Unicode.hexDigitValue` reads back every digit `hexDigit` writes. -/
theorem hexDigitValue_hexDigit {d : Nat} (h : d < 16) :
    Text.Unicode.hexDigitValue (hexDigit d).toNat = some d := by
  have ht : (hexDigit d).toNat = if d < 10 then d + 48 else d + 87 := by
    unfold hexDigit
    split <;> (rw [Nat.toUInt8, UInt8.toNat_ofNat']; exact Nat.mod_eq_of_lt (by omega))
  unfold Text.Unicode.hexDigitValue
  by_cases h10 : d < 10 <;> simp only [h10, ↓reduceIte] at ht <;> simp [ht] <;> omega

/-- How the writer spells one byte of a string: `"` and `\` after a backslash, a control
character as `\u00XX`, every other byte as itself. -/
def escapeByte (b : UInt8) : Bytes :=
  if b = 34 then [92, 34]
  else if b = 92 then [92, 92]
  else if b < 32 then [92, 117, 48, 48, hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)]
  else [b]

/-- The written body of a string with these UTF-8 bytes. -/
def escape (bs : Bytes) : Bytes := bs.flatMap escapeByte

/-- A string as the writer writes it, quotes included. -/
def stringBytes (s : String) : Bytes := 34 :: (escape s.toUTF8.data.toList ++ [34])

/-- The value of four hexadecimal digits and the bytes after them. -/
def hex4 : Bytes → Option (Nat × Bytes)
  | a :: b :: c :: d :: rest =>
    match Text.Unicode.hexDigitValue a.toNat, Text.Unicode.hexDigitValue b.toNat,
        Text.Unicode.hexDigitValue c.toNat, Text.Unicode.hexDigitValue d.toNat with
    | some a, some b, some c, some d => some (Text.Unicode.hex4Value a b c d, rest)
    | _, _, _, _ => none
  | _ => none

/-- `hex4` on an array. -/
def hex4At (b : ByteArray) (i : Nat) : Option (Nat × Nat) :=
  if h : i + 4 ≤ b.size then
    match Text.Unicode.hexDigitValue b[i].toNat, Text.Unicode.hexDigitValue b[i + 1].toNat,
        Text.Unicode.hexDigitValue b[i + 2].toNat, Text.Unicode.hexDigitValue b[i + 3].toNat with
    | some a, some b', some c, some d => some (Text.Unicode.hex4Value a b' c d, i + 4)
    | _, _, _, _ => none
  else none

/-- `hex4At` returns what `hex4` returns. -/
theorem hex4At_agrees (b : ByteArray) (i : Nat) :
    (hex4At b i).map (fun p => (p.1, view b p.2)) = hex4 (view b i) := by
  unfold hex4At
  by_cases h : i + 4 ≤ b.size
  · rw [dite_eq_left h, view_cons (by omega), view_cons (by omega), view_cons (by omega),
      view_cons (by omega)]
    simp only [hex4]
    split <;> simp_all
  · rw [dite_eq_right h]
    have hl : (view b i).length < 4 := by rw [length_view]; omega
    generalize view b i = l at hl
    match l, hl with
    | [], _ | [_], _ | [_, _], _ | [_, _, _], _ => rfl

/-- `hex4` consumes four bytes. -/
theorem hex4_length {bs rest : Bytes} {v : Nat} (h : hex4 bs = some (v, rest)) :
    rest.length + 4 = bs.length := by
  unfold hex4 at h
  split at h
  · split at h
    · cases h; simp
    · cases h
  · cases h

/-- `hex4At` moves four bytes, inside the array. -/
theorem hex4At_pos {b : ByteArray} {i j v : Nat} (h : hex4At b i = some (v, j)) :
    j = i + 4 ∧ j ≤ b.size := by
  unfold hex4At at h
  split at h
  · split at h
    · cases h; omega
    · cases h
  · cases h

/-- The code point of a `\u` escape whose digits start `bs`, a high surrogate combined with the
low surrogate escape after it, and the bytes after the escape. A lone surrogate is `none`. -/
def unicode (bs : Bytes) : Option (Nat × Bytes) :=
  match hex4 bs with
  | none => none
  | some (hi, rest) =>
    if 0xD800 ≤ hi ∧ hi < 0xDC00 then
      match rest with
      | b :: u :: tail =>
        if b = 92 ∧ u = 117 then
          match hex4 tail with
          | some (lo, after) =>
            if 0xDC00 ≤ lo ∧ lo < 0xE000 then
              some (Text.Unicode.surrogatePair hi lo, after)
            else none
          | none => none
        else none
      | _ => none
    else if 0xDC00 ≤ hi ∧ hi < 0xE000 then none
    else some (hi, rest)

/-- `unicode` on an array. -/
def unicodeAt (b : ByteArray) (i : Nat) : Option (Nat × Nat) :=
  match hex4At b i with
  | none => none
  | some (hi, j) =>
    if 0xD800 ≤ hi ∧ hi < 0xDC00 then
      if h : j + 2 ≤ b.size then
        if b[j] = 92 ∧ b[j + 1] = 117 then
          match hex4At b (j + 2) with
          | some (lo, after) =>
            if 0xDC00 ≤ lo ∧ lo < 0xE000 then
              some (Text.Unicode.surrogatePair hi lo, after)
            else none
          | none => none
        else none
      else none
    else if 0xDC00 ≤ hi ∧ hi < 0xE000 then none
    else some (hi, j)

/-- `unicodeAt` returns what `unicode` returns. -/
theorem unicodeAt_agrees (b : ByteArray) (i : Nat) :
    (unicodeAt b i).map (fun p => (p.1, view b p.2)) = unicode (view b i) := by
  unfold unicodeAt unicode
  rw [← hex4At_agrees]
  cases hh : hex4At b i with
  | none => rfl
  | some p =>
    obtain ⟨hi, j⟩ := p
    simp only [Option.map_some]
    split
    · by_cases h : j + 2 ≤ b.size
      · rw [dite_eq_left h, view_cons (by omega), view_cons (by omega)]
        simp only
        split
        · rw [← hex4At_agrees]
          cases hex4At b (j + 1 + 1) with
          | none => simp
          | some q =>
            obtain ⟨lo, after⟩ := q
            simp only [Option.map_some]
            split <;> rfl
        · rfl
      · rw [dite_eq_right h]
        have hl : (view b j).length < 2 := by rw [length_view]; omega
        generalize view b j = l at hl
        match l, hl with
        | [], _ | [_], _ => rfl
    · split <;> rfl

/-- `unicode` consumes at least its four digits. -/
theorem unicode_length {bs rest : Bytes} {c : Nat} (h : unicode bs = some (c, rest)) :
    rest.length < bs.length := by
  unfold unicode at h
  split at h
  · cases h
  · next hi r hp =>
    have h4 := hex4_length hp
    split at h
    · split at h
      · next b u t =>
        split at h
        · split at h
          · next lo after hq =>
            have h4' := hex4_length hq
            split at h
            · simp only [Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨-, rfl⟩ := h
              simp at h4
              omega
            · cases h
          · cases h
        · cases h
      · cases h
    · split at h
      · cases h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨-, rfl⟩ := h
        omega

/-- `unicodeAt` moves past its four digits, inside the array. -/
theorem unicodeAt_pos {b : ByteArray} {i j c : Nat} (h : unicodeAt b i = some (c, j)) :
    i + 4 ≤ j ∧ j ≤ b.size := by
  unfold unicodeAt at h
  split at h
  · cases h
  · next hi k hp =>
    obtain ⟨hk, hks⟩ := hex4At_pos hp
    split at h
    · split at h
      · split at h
        · split at h
          · next lo after hq =>
            obtain ⟨h1, h2⟩ := hex4At_pos hq
            split at h
            · simp only [Option.some.injEq, Prod.mk.injEq] at h; omega
            · cases h
          · cases h
        · cases h
      · cases h
    · split at h
      · cases h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; omega

/-- The byte of a one-letter escape: `"`, `\`, `/`, backspace, form feed, line feed, carriage
return and tab. -/
def simpleEscape (e : UInt8) : Option UInt8 :=
  if e = 34 then some 34 else if e = 92 then some 92 else if e = 47 then some 47
  else if e = 98 then some 8 else if e = 102 then some 12 else if e = 110 then some 10
  else if e = 114 then some 13 else if e = 116 then some 9 else none

/-- The UTF-8 bytes of a code point. -/
def utf8 (c : Nat) : Bytes := String.utf8EncodeChar (Char.ofNat c)

/-- The UTF-8 bytes of a string body up to its closing quote, escapes resolved, and the bytes
after the quote. -/
def chars (bs : Bytes) : Option (Bytes × Bytes) :=
  match bs with
  | [] => none
  | b :: rest =>
    if b = 34 then some ([], rest)
    else if b = 92 then
      match rest with
      | [] => none
      | e :: tail =>
        if e = 117 then
          match h : unicode tail with
          | some (c, after) =>
            have := unicode_length h
            (chars after).map fun (cs, t) => (utf8 c ++ cs, t)
          | none => none
        else
          match simpleEscape e with
          | some c => (chars tail).map fun (cs, t) => (c :: cs, t)
          | none => none
    else if b < 32 then none
    else (chars rest).map fun (cs, t) => (b :: cs, t)
termination_by bs.length

/-- `chars` on an array, the bytes resolved so far in `acc`. -/
def charsAt (b : ByteArray) (i : Nat) (acc : ByteArray) : Option (ByteArray × Nat) :=
  if h : i < b.size then
    if b[i] = 34 then some (acc, i + 1)
    else if b[i] = 92 then
      if h' : i + 1 < b.size then
        if b[i + 1] = 117 then
          match hu : unicodeAt b (i + 2) with
          | some (c, after) =>
            have := unicodeAt_pos hu
            charsAt b after (acc ++ ⟨(utf8 c).toArray⟩)
          | none => none
        else
          match simpleEscape b[i + 1] with
          | some c => charsAt b (i + 2) (acc.push c)
          | none => none
      else none
    else if b[i] < 32 then none
    else charsAt b (i + 1) (acc.push b[i])
  else none
termination_by b.size - i

/-- `charsAt` returns what `chars` returns, after the bytes of `acc`. -/
theorem charsAt_agrees (b : ByteArray) (i : Nat) (acc : ByteArray) :
    (charsAt b i acc).map (fun p => (p.1.data.toList, view b p.2)) =
      (chars (view b i)).map fun p => (acc.data.toList ++ p.1, p.2) := by
  fun_induction charsAt b i acc with
  | case1 i acc h hq =>
    rw [view_cons h, chars.eq_def]
    dsimp only
    rw [ite_eq_left hq]
    simp
  | case2 i acc h hq hb h' hu c after hca _ ih =>
    have hag := unicodeAt_agrees b (i + 2)
    rw [hca, Option.map_some] at hag
    rw [ih, view_cons h, view_cons h', show i + 1 + 1 = i + 2 from rfl]
    conv => rhs; rw [chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_left hb]
    rw [ite_eq_left hu]
    split
    · next c' after' hu' =>
      rw [← hag] at hu'
      simp only [Option.some.injEq, Prod.mk.injEq] at hu'
      obtain ⟨rfl, rfl⟩ := hu'
      cases chars (view b after) <;> simp
    · next hu' => rw [← hag] at hu'; cases hu'
  | case3 i acc h hq hb h' hu hca =>
    have hag := unicodeAt_agrees b (i + 2)
    rw [hca, Option.map_none] at hag
    rw [view_cons h, view_cons h', show i + 1 + 1 = i + 2 from rfl, chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_left hb]
    rw [ite_eq_left hu]
    split
    · next c' after' hu' => rw [← hag] at hu'; cases hu'
    · rfl
  | case4 i acc h hq hb h' hu c hc ih =>
    rw [ih, view_cons h, view_cons h', show i + 1 + 1 = i + 2 from rfl]
    conv => rhs; rw [chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_left hb]
    rw [ite_eq_right hu, hc]
    dsimp only
    cases chars (view b (i + 2)) <;> simp
  | case5 i acc h hq hb h' hu hc =>
    rw [view_cons h, view_cons h', chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_left hb]
    rw [ite_eq_right hu, hc]
    rfl
  | case6 i acc h hq hb h' =>
    rw [view_cons h, view_nil (show b.size ≤ i + 1 by omega), chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_left hb]
    rfl
  | case7 i acc h hq hb hc =>
    rw [view_cons h, chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_right hb, ite_eq_left hc]
    rfl
  | case8 i acc h hq hb hc ih =>
    rw [ih, view_cons h]
    conv => rhs; rw [chars.eq_def]
    dsimp only
    rw [ite_eq_right hq, ite_eq_right hb, ite_eq_right hc]
    cases chars (view b (i + 1)) <;> simp
  | case9 i acc h =>
    rw [view_nil (show b.size ≤ i by omega), chars.eq_def]
    rfl

/-- `chars` consumes at least the closing quote. -/
theorem chars_length : ∀ {bs cs rest : Bytes}, chars bs = some (cs, rest) →
    rest.length < bs.length := by
  intro bs
  induction hn : bs.length using Nat.strongRecOn generalizing bs with
  | _ n ih =>
    intro cs rest h
    subst hn
    unfold chars at h
    split at h
    · cases h
    · next b tail =>
      split at h
      · cases h; simp
      · split at h
        · split at h
          · cases h
          · next e t =>
            split at h
            · split at h
              · next c after hu =>
                have hlen := unicode_length hu
                cases hc : chars after with
                | none => simp [hc] at h
                | some p =>
                  rw [hc] at h
                  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨-, rfl⟩ := h
                  have := ih after.length (by simp; omega) rfl hc
                  simp; omega
              · cases h
            · split at h
              · cases hc : chars t with
                | none => simp [hc] at h
                | some p =>
                  rw [hc] at h
                  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨-, rfl⟩ := h
                  have := ih t.length (by simp only [List.length_cons]; omega) rfl hc
                  simp; omega
              · cases h
        · split at h
          · cases h
          · cases hc : chars tail with
            | none => simp [hc] at h
            | some p =>
              rw [hc] at h
              simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨-, rfl⟩ := h
              have := ih tail.length (by simp only [List.length_cons]; omega) rfl hc
              simp; omega

/-- The UTF-8 of an ASCII code point is its byte. -/
theorem utf8_of_lt {n : Nat} (h : n < 128) : utf8 n = [n.toUInt8] := by
  have hv : n.isValidChar := Or.inl (by omega)
  have hc : (Char.ofNat n).val.toNat = n := by
    simp [Char.ofNat, hv, Char.ofNatAux]
  unfold utf8 String.utf8EncodeChar
  simp only [hc]
  rw [ite_eq_left (by omega)]

/-- One escaped byte reads back as that byte, whatever follows it. -/
theorem chars_escapeByte (b : UInt8) (tail : Bytes) :
    chars (escapeByte b ++ tail) = (chars tail).map fun (cs, t) => (b :: cs, t) := by
  unfold escapeByte
  by_cases h34 : b = 34
  · subst h34; rw [ite_eq_left rfl]; simp [chars, simpleEscape]
  rw [ite_eq_right h34]
  by_cases h92 : b = 92
  · subst h92; rw [ite_eq_left rfl]; simp [chars, simpleEscape]
  rw [ite_eq_right h92]
  by_cases h32 : b < 32
  · rw [ite_eq_left h32]
    have hb : b.toNat < 32 := by simpa [UInt8.lt_iff_toNat_lt] using h32
    have hu : unicode (48 :: 48 :: hexDigit (b.toNat / 16) :: hexDigit (b.toNat % 16) :: tail) =
        some (b.toNat, tail) := by
      have h0 : Text.Unicode.hexDigitValue (48 : UInt8).toNat = some 0 := by decide
      have hv : Text.Unicode.hex4Value 0 0 (b.toNat / 16) (b.toNat % 16) = b.toNat := by
        unfold Text.Unicode.hex4Value; omega
      simp only [unicode, hex4, h0, hexDigitValue_hexDigit (show b.toNat / 16 < 16 by omega),
        hexDigitValue_hexDigit (show b.toNat % 16 < 16 by omega), hv]
      rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [List.cons_append, chars.eq_def]
    simp only [show (92 : UInt8) ≠ 34 by decide, ↓reduceIte, List.cons_append]
    split
    · next c after h =>
      simp only [List.nil_append] at h
      rw [hu] at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [utf8_of_lt (by omega)]
      simp
    · next h => simp only [List.nil_append] at h; rw [hu] at h; cases h
  · rw [ite_eq_right h32, List.singleton_append, chars.eq_def]
    simp [h34, h92, h32]

/-- An escaped string body followed by the closing quote reads back as its bytes. -/
theorem chars_escape (bs rest : Bytes) :
    chars (escape bs ++ 34 :: rest) = some (bs, rest) := by
  induction bs with
  | nil => rw [escape, List.flatMap_nil, List.nil_append, chars.eq_def]; simp
  | cons b bs ih =>
    rw [escape, List.flatMap_cons, List.append_assoc, chars_escapeByte, ← escape, ih]
    rfl

/-- The UTF-8 bytes of a string decode to that string. -/
theorem fromUTF8?_toByteArray (s : String) : String.fromUTF8? s.toByteArray = some s := by
  simp [String.fromUTF8?, s.isValidUTF8]

/-- A string: its quoted body after whitespace, every escape resolved and the bytes valid UTF-8. -/
def readString (bs : Bytes) : Option (String × Bytes) :=
  match skip bs with
  | b :: rest =>
    if b = 34 then
      match chars rest with
      | some (cs, after) => (String.fromUTF8? ⟨cs.toArray⟩).map fun s => (s, after)
      | none => none
    else none
  | [] => none

/-- `readString` on an array. -/
def stringAt (b : ByteArray) (i : Nat) : Option (String × Nat) :=
  let j := skipAt b i
  if h : j < b.size then
    if b[j] = 34 then
      match charsAt b (j + 1) .empty with
      | some (cs, after) => (String.fromUTF8? cs).map fun s => (s, after)
      | none => none
    else none
  else none

/-- `readString` consumes at least the two quotes. -/
theorem readString_shrinks {bs : Bytes} {a : String} {rest : Bytes}
    (h : readString bs = some (a, rest)) : rest.length < bs.length := by
  unfold readString at h
  have hle := length_skip_le bs
  split at h
  · next b t ht =>
    rw [ht] at hle
    split at h
    · split at h
      · next cs after hc =>
        have := chars_length hc
        cases hs : String.fromUTF8? ⟨cs.toArray⟩ with
        | none => simp [hs] at h
        | some s =>
          simp only [hs, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨-, rfl⟩ := h
          simp at hle
          omega
      · cases h
    · cases h
  · cases h

/-- The reader of strings. -/
def string : Reader String where
  run := readString
  shrinks := readString_shrinks
  scan := stringAt
  agrees b i := by
    unfold stringAt readString
    simp only
    rw [← view_skipAt]
    by_cases h : skipAt b i < b.size
    · rw [dite_eq_left h, view_cons h]
      simp only
      by_cases hq : b[skipAt b i] = 34
      · rw [ite_eq_left hq, ite_eq_left hq]
        have ha := charsAt_agrees b (skipAt b i + 1) .empty
        cases hc : charsAt b (skipAt b i + 1) .empty with
        | none =>
          rw [hc] at ha
          cases hc' : chars (view b (skipAt b i + 1)) with
          | none => rfl
          | some p => rw [hc'] at ha; cases ha
        | some p =>
          obtain ⟨cs, after⟩ := p
          rw [hc] at ha
          cases hc' : chars (view b (skipAt b i + 1)) with
          | none => rw [hc'] at ha; cases ha
          | some q =>
            obtain ⟨cs', after'⟩ := q
            rw [hc'] at ha
            simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at ha
            obtain ⟨h1, h2⟩ := ha
            simp only [ByteArray.data_empty, Array.toList_empty, List.nil_append] at h1
            subst h1 h2
            have hcs : (⟨cs.data.toList.toArray⟩ : ByteArray) = cs := by
              rw [Array.toArray_toList]
            dsimp only
            rw [hcs]
            cases String.fromUTF8? cs <;> rfl
      · simp [hq]
    · rw [dite_eq_right h, view_nil (show b.size ≤ skipAt b i by omega)]
      rfl

/-- `string` reads every string back from `stringBytes`, whatever follows it. -/
theorem reads_string : Reads stringBytes string := by
  intro s rest _
  rw [show string.run = readString from rfl]
  have hq : isSpace 34 = false := by decide
  simp only [stringBytes, List.cons_append, List.append_assoc, readString,
    skip_cons_of_not_space hq, ↓reduceIte, chars_escape]
  have hb : ({ data := s.toUTF8.data } : ByteArray) = s.toByteArray := rfl
  rw [hb, fromUTF8?_toByteArray]
  simp

/-! ## Arrays and objects -/

/-- The items after the first one: `,` and an item, again and again, then `close`. -/
def more {α : Type} (item : Reader α) (close : UInt8) (bs : Bytes) :
    Option (List α × Bytes) :=
  match _hs : skip bs with
  | b :: rest =>
    if b = 44 then
      match hi : item.run rest with
      | some (a, after) =>
        have := item.shrinks hi
        have := length_skip_le bs
        (more item close after).map fun (as, t) => (a :: as, t)
      | none => none
    else if b = close then some ([], rest) else none
  | [] => none
termination_by bs.length
decreasing_by rw [_hs] at *; simp at *; omega

/-- `more` on an array, the items read so far in `acc`. -/
def moreAt {α : Type} (item : Reader α) (close : UInt8) (b : ByteArray) (i : Nat)
    (acc : Array α) : Option (List α × Nat) :=
  let j := skipAt b i
  if h : j < b.size then
    if b[j] = 44 then
      match hi : item.scan b (j + 1) with
      | some (a, after) =>
        have := item.scan_lt hi
        have := le_skipAt b i
        moreAt item close b after (acc.push a)
      | none => none
    else if b[j] = close then some (acc.toList, j + 1) else none
  else none
termination_by b.size - i

/-- `moreAt` returns what `more` returns, after the items of `acc`. -/
theorem moreAt_agrees {α : Type} (item : Reader α) (close : UInt8) (b : ByteArray) (i : Nat)
    (acc : Array α) :
    (moreAt item close b i acc).map (fun p => (p.1, view b p.2)) =
      (more item close (view b i)).map fun p => (acc.toList ++ p.1, p.2) := by
  fun_induction moreAt item close b i acc with
  | case1 i acc j h hc a after hi _ _ ih =>
    have h : skipAt b i < b.size := h
    rw [ih]
    conv => rhs; rw [more.eq_def]
    split
    · next c rest hs =>
      rw [← view_skipAt, view_cons h] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      rw [ite_eq_left hc]
      split
      · next a' after' hi' =>
        rw [item.run_of_scan hi] at hi'
        simp only [Option.some.injEq, Prod.mk.injEq] at hi'
        obtain ⟨rfl, rfl⟩ := hi'
        cases more item close (view b after) <;> simp
      · next hi' => rw [item.run_of_scan hi] at hi'; cases hi'
    · next hs => rw [← view_skipAt, view_cons h] at hs; cases hs
  | case2 i acc j h hc hi =>
    have h : skipAt b i < b.size := h
    rw [more.eq_def]
    split
    · next c rest hs =>
      rw [← view_skipAt, view_cons h] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      rw [ite_eq_left hc]
      split
      · next a' after' hi' => rw [item.run_of_scan_none hi] at hi'; cases hi'
      · rfl
    · rfl
  | case3 i acc j h hc hcl =>
    have h : skipAt b i < b.size := h
    rw [more.eq_def]
    split
    · next c rest hs =>
      rw [← view_skipAt, view_cons h] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      rw [ite_eq_right hc, ite_eq_left hcl]
      simp
      rfl
    · next hs => rw [← view_skipAt, view_cons h] at hs; cases hs
  | case4 i acc j h hc hcl =>
    have h : skipAt b i < b.size := h
    rw [more.eq_def]
    split
    · next c rest hs =>
      rw [← view_skipAt, view_cons h] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      rw [ite_eq_right hc, ite_eq_right hcl]
      rfl
    · rfl
  | case5 i acc j h =>
    have h : ¬ skipAt b i < b.size := h
    rw [more.eq_def]
    split
    · next c rest hs =>
      rw [← view_skipAt, view_nil (show b.size ≤ skipAt b i by omega)] at hs; cases hs
    · rfl

/-- `more` consumes at least the closing byte. -/
theorem more_length {α : Type} {item : Reader α} {close : UInt8} :
    ∀ {bs : Bytes} {as : List α} {rest : Bytes},
      more item close bs = some (as, rest) → rest.length < bs.length := by
  intro bs
  induction hn : bs.length using Nat.strongRecOn generalizing bs with
  | _ n ih =>
    intro as rest h
    subst hn
    have hle := length_skip_le bs
    rw [more.eq_def] at h
    split at h
    · next b t hs =>
      rw [hs] at hle
      simp only [List.length_cons] at hle
      split at h
      · split at h
        · next a after hi =>
          have h1 := item.shrinks hi
          cases hm : more item close after with
          | none => simp [hm] at h
          | some p =>
            rw [hm] at h
            simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨-, rfl⟩ := h
            have := ih after.length (by omega) rfl hm
            omega
        · cases h
      · split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨-, rfl⟩ := h
          omega
        · cases h
    · cases h

/-- An array or object with the delimiters `opening` and `close`: `close` right after `opening`,
or items separated by `,`. -/
def seqRun {α : Type} (opening close : UInt8) (item : Reader α) (bs : Bytes) :
    Option (List α × Bytes) :=
  match skip bs with
  | b :: rest =>
    if b = opening then
      match skip rest with
      | c :: after =>
        if c = close then some ([], after)
        else
          match item.run rest with
          | some (a, r) => (more item close r).map fun (as, t) => (a :: as, t)
          | none => none
      | [] => none
    else none
  | [] => none

/-- `seqRun` on an array. -/
def seqAt {α : Type} (opening close : UInt8) (item : Reader α) (b : ByteArray) (i : Nat) :
    Option (List α × Nat) :=
  let j := skipAt b i
  if h : j < b.size then
    if b[j] = opening then
      let k := skipAt b (j + 1)
      if h' : k < b.size then
        if b[k] = close then some ([], k + 1)
        else
          match item.scan b (j + 1) with
          | some (a, r) => moreAt item close b r #[a]
          | none => none
      else none
    else none
  else none

/-- `seqRun` consumes at least the two delimiters. -/
theorem seqRun_shrinks {α : Type} {opening close : UInt8} {item : Reader α} {bs : Bytes}
    {as : List α} {rest : Bytes} (h : seqRun opening close item bs = some (as, rest)) :
    rest.length < bs.length := by
  unfold seqRun at h
  have hle := length_skip_le bs
  split at h
  · next b t hs =>
    rw [hs] at hle
    simp only [List.length_cons] at hle
    split at h
    · have hle' := length_skip_le t
      split at h
      · next c after ht =>
        rw [ht] at hle'
        simp only [List.length_cons] at hle'
        split at h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨-, rfl⟩ := h
          omega
        · split at h
          · next a r hi =>
            have h1 := item.shrinks hi
            cases hm : more item close r with
            | none => simp [hm] at h
            | some p =>
              rw [hm] at h
              simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨-, rfl⟩ := h
              have := more_length hm
              omega
          · cases h
      · cases h
    · cases h
  · cases h

/-- The reader of an array or object of items read by `item`. -/
def seq {α : Type} (opening close : UInt8) (item : Reader α) : Reader (List α) where
  run := seqRun opening close item
  shrinks := seqRun_shrinks
  scan := seqAt opening close item
  agrees b i := by
    unfold seqAt seqRun
    simp only
    rw [← view_skipAt]
    by_cases h : skipAt b i < b.size
    · rw [dite_eq_left h, view_cons h]
      simp only
      by_cases ho : b[skipAt b i] = opening
      · rw [ite_eq_left ho, ite_eq_left ho, ← view_skipAt]
        by_cases h' : skipAt b (skipAt b i + 1) < b.size
        · rw [dite_eq_left h', view_cons h']
          simp only
          by_cases hc : b[skipAt b (skipAt b i + 1)] = close
          · rw [ite_eq_left hc, ite_eq_left hc]; rfl
          · rw [ite_eq_right hc, ite_eq_right hc]
            cases hs : item.scan b (skipAt b i + 1) with
            | none => rw [item.run_of_scan_none hs]; rfl
            | some p =>
              obtain ⟨a, r⟩ := p
              simp only [item.run_of_scan hs]
              rw [moreAt_agrees]
              cases more item close (view b r) <;> rfl
        · rw [dite_eq_right h', view_nil (show b.size ≤ skipAt b (skipAt b i + 1) by omega)]
          rfl
      · simp [ho]
    · rw [dite_eq_right h, view_nil (show b.size ≤ skipAt b i by omega)]
      rfl

/-- The bytes after the first item: `,` before each item, then `close`. -/
def moreBytes {α : Type} (put : α → Bytes) (close : UInt8) : List α → Bytes
  | [] => [close]
  | a :: as => 44 :: (put a ++ moreBytes put close as)

/-- An array or object as the writer writes it. -/
def seqBytes {α : Type} (opening close : UInt8) (put : α → Bytes) : List α → Bytes
  | [] => [opening, close]
  | a :: as => opening :: (put a ++ moreBytes put close as)

/-- A closing delimiter: not whitespace, not a digit, not a comma. -/
def Closing (c : UInt8) : Prop := isSpace c = false ∧ isDigit c = false ∧ c ≠ 44

/-- `]` closes an array. -/
theorem closing_93 : Closing 93 := ⟨by decide, by decide, by decide⟩
/-- `}` closes an object. -/
theorem closing_125 : Closing 125 := ⟨by decide, by decide, by decide⟩

/-- `more` reads back the items after the first one, for every list. -/
theorem more_moreBytes {α : Type} {put : α → Bytes} {item : Reader α} (hr : Reads put item)
    {close : UInt8} (hc : Closing close) :
    ∀ (as : List α) (rest : Bytes), Delimited rest →
      more item close (moreBytes put close as ++ rest) = some (as, rest)
  | [], rest, _ => by
    rw [more.eq_def]
    simp only [moreBytes, List.cons_append, List.nil_append]
    split
    · next b t hs =>
      rw [skip_cons_of_not_space hc.1] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      simp [hc.2.2]
    · next hs => rw [skip_cons_of_not_space hc.1] at hs; cases hs
  | a :: as, rest, hrest => by
    have h44 : isSpace 44 = false := by decide
    have hdel : Delimited (moreBytes put close as ++ rest) := by
      cases as with
      | nil => exact delimited_cons hc.2.1 _
      | cons _ _ => exact delimited_cons (by decide) _
    rw [more.eq_def]
    simp only [moreBytes, List.cons_append]
    split
    · next b t hs =>
      rw [skip_cons_of_not_space h44] at hs
      simp only [List.cons.injEq] at hs
      obtain ⟨rfl, rfl⟩ := hs
      simp only [↓reduceIte]
      split
      · next a' after hi =>
        rw [List.append_assoc, hr a _ hdel] at hi
        simp only [Option.some.injEq, Prod.mk.injEq] at hi
        obtain ⟨rfl, rfl⟩ := hi
        rw [more_moreBytes hr hc as rest hrest]
        rfl
      · next hi => rw [List.append_assoc, hr a _ hdel] at hi; cases hi
    · next hs => rw [skip_cons_of_not_space h44] at hs; cases hs

/-- `seq` reads every list back from `seqBytes`, for items that a reader inverts and whose bytes
start with neither whitespace nor the closing byte. -/
theorem reads_seq {α : Type} {put : α → Bytes} {item : Reader α} (hr : Reads put item)
    {opening close : UInt8} (ho : isSpace opening = false) (hc : Closing close)
    (hs : Starts put close) : Reads (seqBytes opening close put) (seq opening close item) := by
  intro as rest hrest
  show seqRun _ _ _ _ = _
  cases as with
  | nil =>
    simp [seqRun, seqBytes, skip_cons_of_not_space ho, skip_cons_of_not_space hc.1]
  | cons a as =>
    obtain ⟨b, t, hput, hb, hbc⟩ := hs a
    have hdel : Delimited (moreBytes put close as ++ rest) := by
      cases as with
      | nil => exact delimited_cons hc.2.1 _
      | cons _ _ => exact delimited_cons (by decide) _
    simp only [seqRun, seqBytes, List.cons_append, List.append_assoc, skip_cons_of_not_space ho,
      ↓reduceIte]
    rw [hput, List.cons_append, skip_cons_of_not_space hb]
    simp only [hbc, ↓reduceIte]
    rw [← List.cons_append, ← hput, hr a _ hdel]
    simp [more_moreBytes hr hc as rest hrest]

/-- A member of an object: a key, `:` and a value. -/
def memberRun {β : Type} (value : Reader β) (bs : Bytes) :
    Option ((String × β) × Bytes) :=
  match string.run bs with
  | some (k, r) =>
    match expect 58 r with
    | some r' => (value.run r').map fun (v, t) => ((k, v), t)
    | none => none
  | none => none

/-- `memberRun` on an array. -/
def memberAt {β : Type} (value : Reader β) (b : ByteArray) (i : Nat) :
    Option ((String × β) × Nat) :=
  match string.scan b i with
  | some (k, r) =>
    match expectAt 58 b r with
    | some r' => (value.scan b r').map fun (v, t) => ((k, v), t)
    | none => none
  | none => none

/-- `memberRun` consumes at least the key, `:` and the value. -/
theorem memberRun_shrinks {β : Type} {value : Reader β} {bs : Bytes} {m : String × β}
    {rest : Bytes} (h : memberRun value bs = some (m, rest)) : rest.length < bs.length := by
  unfold memberRun at h
  split at h
  · next k r hk =>
    have h1 := string.shrinks hk
    split at h
    · next r' he =>
      have h2 := expect_length he
      cases hv : value.run r' with
      | none => simp [hv] at h
      | some p =>
        have h3 := value.shrinks hv
        rw [hv] at h
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨-, rfl⟩ := h
        omega
    · cases h
  · cases h

/-- The reader of the members of an object whose values `value` reads. -/
def member {β : Type} (value : Reader β) : Reader (String × β) where
  run := memberRun value
  shrinks := memberRun_shrinks
  scan := memberAt value
  agrees b i := by
    unfold memberAt memberRun
    cases hs : string.scan b i with
    | none => rw [string.run_of_scan_none hs]; rfl
    | some p =>
      obtain ⟨k, r⟩ := p
      simp only [string.run_of_scan hs]
      have he := expectAt_agrees 58 b r
      cases he' : expectAt 58 b r with
      | none => rw [he'] at he; simp only [Option.map_none] at he; rw [← he]; rfl
      | some r' =>
        rw [he'] at he
        simp only [Option.map_some] at he
        rw [← he]
        simp only
        rw [← value.agrees]
        cases value.scan b r' <;> rfl

/-- A member as the writer writes it: the key, `:` and the value. -/
def memberBytes {β : Type} (put : β → Bytes) (m : String × β) : Bytes :=
  stringBytes m.1 ++ 58 :: put m.2

/-- `member` reads every key and value back from `memberBytes`. -/
theorem reads_member {β : Type} {put : β → Bytes} {value : Reader β} (hr : Reads put value) :
    Reads (memberBytes put) (member value) := by
  intro m rest hrest
  obtain ⟨k, v⟩ := m
  show memberRun _ _ = _
  have h58 : isSpace 58 = false := by decide
  simp only [memberRun, memberBytes, List.append_assoc, List.cons_append]
  rw [reads_string k _ (delimited_cons (by decide) _)]
  simp only [expect_cons h58]
  rw [hr v rest hrest]
  rfl

/-- The bytes of a member start with the quote of its key. -/
theorem starts_member {β : Type} (put : β → Bytes) {stop : UInt8} (h : (34 : UInt8) ≠ stop) :
    Starts (memberBytes put) stop :=
  fun m => ⟨34, _, rfl, by decide, h⟩

/-! ## Literals -/

/-- The literal `c :: cs` after whitespace: `null`, `true`, `false`. -/
def literal (c : UInt8) (cs : Bytes) : Reader Unit :=
  (Reader.one (· == c)).andThen fun _ => Scanner.word cs

/-- The reader of `null`. -/
def null : Reader Unit := literal 110 [117, 108, 108]

/-- `null` as the writer writes it. -/
def nullBytes : Bytes := [110, 117, 108, 108]

/-- `null` reads back from `nullBytes`, whatever follows it. -/
theorem reads_null : Reads (fun (_ : Unit) => nullBytes) null := by
  intro x rest _
  cases x
  rfl

/-! ## Numbers -/

/-- The value of the decimal digits of `ds` appended to `acc` while it stays at most `bound`, and
the index of the first digit not appended (`ds.size` when all were). -/
def appendDigits (bound acc : Nat) (ds : ByteArray) : Nat × Nat :=
  go acc 0
where
  /-- From index `k` on. -/
  go (acc k : Nat) : Nat × Nat :=
    if h : k < ds.size then
      let next := acc * 10 + (ds[k].toNat - 48)
      if bound < next then (acc, k) else go next (k + 1)
    else (acc, k)
  termination_by ds.size - k

/-- `n` rounded to the nearest number of 53 significant bits, ties to even
(`FloatLib.Numerics.roundShiftRightEven`): `n` as a binary64. -/
def roundBinary64 (n : Nat) : Nat :=
  let s := n.log2 + 1 - 53
  FloatLib.Numerics.roundShiftRightEven n s <<< s

/-- Whether `serde_json` 1.0 (without its `float_roundtrip` feature) reads the JSON number with the
integer digits `int`, the fraction digits `frac` and the exponent `exp` (its sign, `true` for
`+`, and digits) without the error "number out of range". Its parser keeps a 64-bit significand:
digits are appended while it fits and the integer digits after it are counted as a power of ten;
an exponent past 32 bits is an error for a nonzero significand and a positive exponent, and
otherwise zero; `f64_from_parts` multiplies the binary64 of the significand by the binary64 of
`10 ^ e` for `0 ≤ e ≤ 308`, an error when the product rounds to infinity (at least
`2 ^ 1024 - 2 ^ 970`), and fails for every larger `e` and nonzero significand. A number that
fits in 64 bits with no fraction or exponent is read as an integer and is always in range. -/
def numberInRange (int : ByteArray) (frac : Option ByteArray) (exp : Option (Bool × ByteArray)) :
    Bool :=
  let (sig, used) := appendDigits (2 ^ 64 - 1) 0 int
  if used = int.size ∧ frac.isNone ∧ exp.isNone then true
  else
    let scale : Int := int.size - used
    let (sig, scale) := match frac with
      | some fd => let (sig', k) := appendDigits (2 ^ 64 - 1) sig fd; (sig', scale - k)
      | none => (sig, scale)
    let final? : Option Int := match exp with
      | some (positive, ed) =>
        let (e, k) := appendDigits (2 ^ 31 - 1) 0 ed
        if k < ed.size then none else some (if positive then scale + e else scale - e)
      | none => some scale
    match final?, exp with
    | none, some (positive, _) => !(sig ≠ 0 ∧ positive)
    | none, none => true
    | some e, _ =>
      if e < 0 ∨ sig = 0 then true
      else if 308 < e then false
      else roundBinary64 sig * roundBinary64 (10 ^ e.toNat) < 2 ^ 1024 - 2 ^ 970

/-- The exponent of a number: `e` or `E`, an optional sign, then digits, if the next byte is `e` or
`E`. -/
def exponent : Scanner (Option (Bool × ByteArray)) :=
  (Scanner.oneOf [101, 69]).bind fun e? => match e? with
    | none => Scanner.pure none
    | some _ => (Scanner.oneOf [43, 45]).bind fun sign? =>
      (Scanner.span isDigit).bind fun ds => Scanner.pure (some (sign? ≠ some 45, ds))

/-- A JSON number: an optional `-`, integer digits with no leading zero, an optional fraction and
an optional exponent, each with at least one digit, in the range of `numberInRange`. -/
def number : Reader Unit :=
  (Reader.one fun c => c == 45 || isDigit c).andThen fun c =>
    (Scanner.span isDigit).bind fun ds =>
      let int : ByteArray := if c = 45 then ds else ⟨#[c] ++ ds.data⟩
      if int.size = 0 ∨ (1 < int.size ∧ int[0]! = 48) then Scanner.fail
      else (Scanner.option 46 (Scanner.span isDigit)).bind fun frac =>
        if frac.any (·.size = 0) then Scanner.fail
        else exponent.bind fun exp =>
          if exp.any (·.2.size = 0) then Scanner.fail
          else if numberInRange int frac exp then Scanner.pure () else Scanner.fail

/-! ## Any value -/

/-- An object of members read by `member value` with no key twice. -/
def object (value : Reader Unit) : Reader Unit :=
  (seq 123 125 (member value)).filterMap fun ms =>
    if TorchLean.List.nodupB (ms.map (·.1)) then some () else none

/-- A string, a number, `true`, `false` or `null`. -/
def scalar : Reader Unit :=
  Reader.dispatch fun c =>
    if c = 34 then string.map fun _ => ()
    else if c = 116 then literal 116 [114, 117, 101]
    else if c = 102 then literal 102 [97, 108, 115, 101]
    else if c = 110 then null
    else number

/-- Any JSON value with at most `depth` nested arrays and objects, an object with a key twice
refused. -/
def value : Nat → Reader Unit
  | 0 => scalar
  | depth + 1 => Reader.dispatch fun c =>
    if c = 91 then (seq 91 93 (value depth)).map fun _ => ()
    else if c = 123 then object (value depth)
    else scalar

/-- Every `value` reads `null`, whatever follows it. -/
theorem reads_value_null (depth : Nat) : Reads (fun (_ : Unit) => nullBytes) (value depth) := by
  intro x rest _
  cases x
  cases depth with
  | zero => rfl
  | succ depth => rfl

end TorchLean.Checkpoint.Safetensors.Json

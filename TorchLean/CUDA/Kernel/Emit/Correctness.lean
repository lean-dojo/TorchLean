/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit

/-!
# Correctness of named kernel lowering

CUDA rendering uses numbered temporaries and mutable loop locals, so allocation must keep earlier
source bindings intact across branch-result copies and repeated loop updates.
`Kernel.CUDA.lower_bounds` shows that the allocation counter never decreases and that every
destination is fresh, and `Statement.eval_frame` that a successful run of statements with fresh
destinations never overwrites a name allocated before it started. `eval_lower` then proves that
the named statements give each scoped block's result, checked read errors included, for any
arithmetic and without reassociation laws.

A loop runs its body at most its unsigned bound times. `Statement.steps_get_eq_iterate` gives those
steps as an iteration of the step that the body computes on the loop state a projection reads,
under an invariant. Its case for the whole local state is `Statement.steps_eq_iterate`, and with it
a loop whose body has defined semantics runs `iterate` for the unsigned bound's count of steps,
the loop of `Target.Block.eval` (`Statement.eval_loop_eq`).

These theorems are about `Statement.eval`. `denotes_emit` connects them to the rendered text,
and the runtime compiler (NVRTC, or hipRTC in a ROCm build) and GPU execution are outside both.
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA

open Kernel

/-- Every destination is outside the local names allocated before `first`. -/
def Statement.WritesAfter {α : Type} (first : Nat) : Statement α → Prop
  | .skip => True
  | .assign value => ¬ value.name.Before first
  | .seq firstBlock secondBlock => WritesAfter first firstBlock ∧ WritesAfter first secondBlock
  | .branch name _ yes _ no _ => ¬ name.Before first ∧ WritesAfter first yes ∧ WritesAfter first no
  | .loop counter _ initial body copies =>
      (∀ p ∈ initial, ¬ p.1.Before first) ∧ (∀ p ∈ copies, ¬ p.1.Before first) ∧
        ¬ counter.Before first ∧ WritesAfter first body

/-- A name allocated before `m` is also allocated before any `n ≥ m`. -/
theorem Name.before_mono {t : Ty} {m n : Nat} (name : Name t) (h : m ≤ n)
    (hName : name.Before m) : name.Before n := by
  cases name with
  | index => trivial
  | temporary number => exact Nat.lt_of_lt_of_le hName h

/-- If no destination of a statement is allocated before `n`, none is allocated before any
`m ≤ n`. -/
theorem Statement.writesAfter_mono {α : Type} {m n : Nat} (statement : Statement α) (h : m ≤ n)
    (hWrites : WritesAfter n statement) : WritesAfter m statement := by
  induction statement with
  | skip => trivial
  | assign value => exact fun hName => hWrites (Name.before_mono value.name h hName)
  | seq first second ihFirst ihSecond => exact ⟨ihFirst hWrites.1, ihSecond hWrites.2⟩
  | branch name condition yes y no r ihYes ihNo =>
      exact ⟨fun hName => hWrites.1 (Name.before_mono name h hName),
        ihYes hWrites.2.1, ihNo hWrites.2.2⟩
  | loop counter count initial body copies ih =>
      exact ⟨fun p hp hName => hWrites.1 p hp (Name.before_mono p.1 h hName),
        fun p hp hName => hWrites.2.1 p hp (Name.before_mono p.1 h hName),
        fun hName => hWrites.2.2.1 (Name.before_mono counter h hName), ih hWrites.2.2.2⟩

/-- Allocation never decreases the counter, returns a name allocated before the final counter
and writes only names not allocated before `first`. -/
theorem lower_bounds {α : Type} {Γ : List Ty} {t : Ty} (block : Target.Block α Γ t)
    (names : Names Γ) (first : Nat)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first) :
    let ((statement, result), finish) := (lower names block).run first
    first ≤ finish ∧ result.Before finish ∧ Statement.WritesAfter first statement := by
  induction block generalizing first with
  | result value =>
      -- A literal takes one fresh temporary, a variable none.
      cases value with
      | scalar value =>
          change first ≤ first + 1 ∧ first < first + 1 ∧ ¬ first < first
          omega
      | index value =>
          change first ≤ first + 1 ∧ first < first + 1 ∧ ¬ first < first
          omega
      | predicate value =>
          change first ≤ first + 1 ∧ first < first + 1 ∧ ¬ first < first
          omega
      | var v => exact ⟨Nat.le_refl _, hNames v, trivial⟩
  | compute operation =>
      change first ≤ first + 1 ∧ first < first + 1 ∧ ¬ first < first
      omega
  | branch p yes no ihYes ihNo =>
      -- A branch takes the temporary `first` and lowers both arms after it.
      change let ((yc, y), ny) := (lower names yes).run (first + 1)
        let ((nc, n), nn) := (lower names no).run ny
        first ≤ nn ∧ (Name.temporary first : Name _).Before nn ∧
          Statement.WritesAfter first
            (.branch (.temporary first) (Atom.map names.get p) yc y nc n)
      have hYes := ihYes names (first + 1) (fun v =>
        Name.before_mono (names.get v) (Nat.le_succ first) (hNames v))
      generalize hY : (lower names yes).run (first + 1) = y at hYes ⊢
      rcases y with ⟨⟨yc, y⟩, ny⟩
      dsimp only at ⊢
      have hNo := ihNo names ny (fun v =>
        Name.before_mono (names.get v) (Nat.le_trans (Nat.le_succ first) hYes.1) (hNames v))
      generalize hN : (lower names no).run ny = n at hNo ⊢
      rcases n with ⟨⟨nc, n⟩, nn⟩
      change first ≤ nn ∧ first < nn ∧
        (¬ first < first ∧ Statement.WritesAfter first yc ∧ Statement.WritesAfter first nc)
      refine ⟨?_, ?_, by omega, ?_, ?_⟩
      · omega
      · omega
      · exact Statement.writesAfter_mono yc (Nat.le_succ first) hYes.2.2
      · exact Statement.writesAfter_mono nc (by omega) hNo.2.2
  | bind value body ihValue ihBody =>
      -- The value is lowered first, and its result extends the body's scope.
      change let ((vc, v), nv) := (lower names value).run first
        let ((bc, b), nb) := (lower (names.push v) body).run nv
        first ≤ nb ∧ b.Before nb ∧ Statement.WritesAfter first (.seq vc bc)
      have hValue := ihValue names first hNames
      generalize hV : (lower names value).run first = v at hValue ⊢
      rcases v with ⟨⟨vc, v⟩, nv⟩
      dsimp only at ⊢
      have hScope : ∀ {s : Ty} (w : Var _ s), ((names.push v).get w).Before nv := by
        intro s w
        cases w with
        | zero => exact hValue.2.1
        | succ w => exact Name.before_mono (names.get w) hValue.1 (hNames w)
      have hBody := ihBody (names.push v) nv hScope
      generalize hB : (lower (names.push v) body).run nv = b at hBody ⊢
      rcases b with ⟨⟨bc, b⟩, nb⟩
      change first ≤ nb ∧ b.Before nb ∧
        (Statement.WritesAfter first vc ∧ Statement.WritesAfter first bc)
      exact ⟨Nat.le_trans hValue.1 hBody.1, hBody.2.1, hValue.2.2,
        Statement.writesAfter_mono bc hValue.1 hBody.2.2⟩
  | loop count initial body ih =>
      -- A loop takes `first` for the accumulator and `first + 1` for the counter, and lowers its
      -- body after both.
      change let ((bc, b), nb) := (lower
          ((names.push (.temporary (first + 1) : Name .index)).push
            (.temporary first : Name .scalar)) body).run (first + 2)
        first ≤ nb ∧ (Name.temporary first : Name .scalar).Before nb ∧
          Statement.WritesAfter first (.loop (.temporary (first + 1)) (Atom.map names.get count)
            [(.temporary first, Atom.map names.get initial)] bc [(.temporary first, b)])
      have hActualScope : ∀ {s : Ty} (w : Var _ s),
          ((names.push (.temporary (first + 1) : Name .index)).push
            (.temporary first : Name .scalar)).get w |>.Before (first + 2) := by
        intro s w
        cases w with
        | zero => change first < first + 2; omega
        | succ w =>
            cases w with
            | zero => change first + 1 < first + 2; omega
            | succ w => exact Name.before_mono (names.get w) (by omega) (hNames w)
      have hBody := ih
        ((names.push (.temporary (first + 1) : Name .index)).push
          (.temporary first : Name .scalar)) (first + 2) hActualScope
      generalize hB : (lower
        ((names.push (.temporary (first + 1) : Name .index)).push
          (.temporary first : Name .scalar)) body).run (first + 2) = b at hBody ⊢
      rcases b with ⟨⟨bc, b⟩, nb⟩
      change first ≤ nb ∧ first < nb ∧
        ((∀ p ∈ [((.temporary first : Name .scalar), Atom.map names.get initial)],
            ¬ p.1.Before first) ∧
          (∀ p ∈ [((.temporary first : Name .scalar), b)], ¬ p.1.Before first) ∧
          ¬ first + 1 < first ∧ Statement.WritesAfter first bc)
      refine ⟨by omega, by omega, ?_, ?_, by omega,
        Statement.writesAfter_mono bc (by omega) hBody.2.2⟩
      all_goals
        simp only [List.mem_singleton, forall_eq]
        exact Nat.lt_irrefl first

/-- A name allocated before `first` and a destination outside that prefix have different CUDA
spellings. -/
theorem Name.render_ne_of_before {s t : Ty} {first : Nat} (earlier : Name s) (later : Name t)
    (hBefore : earlier.Before first) (hAfter : ¬ later.Before first) :
    earlier.render ≠ later.render := by
  cases later with
  | index => exact False.elim (hAfter trivial)
  | temporary n =>
      cases earlier with
      | index => exact Name.index_ne_temporary n
      | temporary m =>
          intro h
          have hNumber := (Name.temporary_render_eq h).2
          subst n
          exact hAfter hBefore

/-- Writing outside an allocation prefix leaves every name in that prefix unchanged. -/
theorem Locals.get_set_fresh {α : Type} {s t : Ty} {first : Nat} (locals : Locals α)
    (name : Name t) (value : t.Value α) (other : Name s)
    (hBefore : other.Before first) (hAfter : ¬ name.Before first) :
    (locals.set name value).get other = locals.get other :=
  Locals.get_set_of_ne locals name value other (Name.render_ne_of_before other name hBefore hAfter)

/-- Two local valuations agree on every name allocated before `first`. -/
def Locals.Frame {α : Type} (first : Nat) (before after : Locals α) : Prop :=
  ∀ (t : Ty) (name : Name t), name.Before first → after.get name = before.get name

/-- Agreement on an allocation prefix composes across successive blocks. -/
theorem Locals.Frame.trans {α : Type} {first : Nat} {a b c : Locals α}
    (hAB : Frame first a b) (hBC : Frame first b c) : Frame first a c := by
  intro t name h
  rw [hBC _ name h, hAB _ name h]

/-- Assigning names outside an allocation prefix retains every local in it. -/
theorem Statement.assignAll_frame {α : Type} (first : Nat) :
    ∀ (locals : Locals α) (assignments : List (Name .scalar × Atom α Name .scalar)),
      (∀ p ∈ assignments, ¬ p.1.Before first) →
      Locals.Frame first locals (Statement.assignAll locals assignments)
  | _, [], _ => fun _ _ _ => rfl
  | locals, (name, atom) :: rest, h => by
      have hTail := assignAll_frame first (locals.set name (atom.eval locals.get)) rest
        (fun p hp => h p (List.mem_cons_of_mem _ hp))
      intro t other hOther
      rw [Statement.assignAll, hTail t other hOther,
        Locals.get_set_fresh _ _ _ _ hOther (h (name, atom) List.mem_cons_self)]

/-- A successful run of loop steps keeps every local allocated before `first` when the body and
the step's final `copy` do and the counter lies outside that prefix. -/
theorem Statement.steps_frame {α : Type} (first : Nat)
    (body : Locals α → ExceptT Error Option (Locals α))
    (hBody : ∀ before after, (body before).run = some (Except.ok (ε := Error) after) →
      Locals.Frame first before after)
    (copy : Locals α → Locals α) (hCopy : ∀ locals, Locals.Frame first locals (copy locals))
    (counter : Name .index) (count : UInt64) (hCounter : ¬ counter.Before first)
    (n : Nat) (i : UInt64) (locals after : Locals α)
    (hResult : (Statement.steps body copy counter count n i locals).run =
      some (Except.ok (ε := Error) after)) : Locals.Frame first locals after := by
  induction n generalizing i locals with
  | zero =>
      change some (Except.ok (ε := Error) locals) = some (Except.ok (ε := Error) after) at hResult
      cases hResult
      exact fun _ _ _ => rfl
  | succ n ih =>
      by_cases h : i < count
      · simp only [Statement.steps, h, ↓reduceIte] at hResult
        cases hEval : (body (locals.set counter i)).run with
        | none =>
            change ((body (locals.set counter i)).run >>= _) =
              some (Except.ok (ε := Error) after) at hResult
            simp [hEval] at hResult
        | some result =>
            cases result with
            | error error =>
                change ((body (locals.set counter i)).run >>= _) =
                  some (Except.ok (ε := Error) after) at hResult
                simp [hEval, ExceptT.bindCont] at hResult
            | ok current =>
                change ((body (locals.set counter i)).run >>= _) =
                  some (Except.ok (ε := Error) after) at hResult
                simp only [hEval] at hResult
                have hTail : Locals.Frame first (copy current) after :=
                  ih (i + 1) (copy current) hResult
                intro t name hName
                rw [hTail _ name hName, hCopy current _ name hName,
                  hBody _ _ hEval _ name hName, Locals.get_set_fresh _ _ _ _ hName hCounter]
      · simp only [Statement.steps, h, ↓reduceIte] at hResult
        change some (Except.ok (ε := Error) locals) = some (Except.ok (ε := Error) after) at hResult
        cases hResult
        exact fun _ _ _ => rfl

/-- A successful run of a statement whose destinations are all fresh keeps every local allocated
before `first`. -/
theorem Statement.eval_frame {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    (statement : Statement α) (first : Nat) (hWrites : WritesAfter first statement)
    (locals after : Locals α)
    (hResult : (statement.eval arithmetic read locals).run = some (Except.ok (ε := Error) after)) :
    Locals.Frame first locals after := by
  induction statement generalizing locals after with
  | skip =>
      change some (Except.ok (ε := Error) locals) = some (Except.ok (ε := Error) after) at hResult
      cases hResult
      exact fun _ _ _ => rfl
  | assign value =>
      -- An assignment writes one name, which is not before `first`.
      change value.eval arithmetic read locals = some (Except.ok (ε := Error) after) at hResult
      cases hEval : value.operation.eval arithmetic read locals.get with
      | none => simp [Assignment.eval, hEval] at hResult
      | some result =>
          cases result with
          | error error => simp [Assignment.eval, hEval, Except.map] at hResult
          | ok result =>
              simp only [Assignment.eval, hEval, Option.map_some, Except.map,
                Option.some.injEq, Except.ok.injEq] at hResult
              subst after
              exact fun _ name hName => Locals.get_set_fresh _ _ _ _ hName hWrites
  | seq a b ihA ihB =>
      change ((a.eval arithmetic read locals).run >>= _) =
        some (Except.ok (ε := Error) after) at hResult
      cases hEval : (a.eval arithmetic read locals).run with
      | none => simp [hEval] at hResult
      | some result =>
          cases result with
          | error error => simp [hEval, ExceptT.bindCont] at hResult
          | ok current =>
              simp only [hEval] at hResult
              exact Locals.Frame.trans (ihA hWrites.1 _ _ hEval) (ihB hWrites.2 _ _ hResult)
  | branch name condition yes y no n ihYes ihNo =>
      -- The taken arm keeps the names before `first`, and so does copying its result to `name`.
      cases hCondition : condition.eval locals.get with
      | false =>
          simp only [Statement.eval, hCondition, Bool.false_eq_true, ↓reduceIte] at hResult
          cases hEval : (no.eval arithmetic read locals).run with
          | none =>
              change ((no.eval arithmetic read locals).run >>= _) =
                some (Except.ok (ε := Error) after) at hResult
              simp [hEval] at hResult
          | some result =>
              cases result with
              | error error =>
                  change ((no.eval arithmetic read locals).run >>= _) =
                    some (Except.ok (ε := Error) after) at hResult
                  simp [hEval, ExceptT.bindCont] at hResult
              | ok current =>
                  change ((no.eval arithmetic read locals).run >>= _) =
                    some (Except.ok (ε := Error) after) at hResult
                  simp only [hEval] at hResult
                  change some (Except.ok (ε := Error) (current.set name (current.get n))) =
                    some (Except.ok (ε := Error) after) at hResult
                  cases hResult
                  intro t other hName
                  rw [Locals.get_set_fresh _ _ _ _ hName hWrites.1]
                  exact ihNo hWrites.2.2 _ _ hEval _ other hName
      | true =>
          simp only [Statement.eval, hCondition, ↓reduceIte] at hResult
          cases hEval : (yes.eval arithmetic read locals).run with
          | none =>
              change ((yes.eval arithmetic read locals).run >>= _) =
                some (Except.ok (ε := Error) after) at hResult
              simp [hEval] at hResult
          | some result =>
              cases result with
              | error error =>
                  change ((yes.eval arithmetic read locals).run >>= _) =
                    some (Except.ok (ε := Error) after) at hResult
                  simp [hEval, ExceptT.bindCont] at hResult
              | ok current =>
                  change ((yes.eval arithmetic read locals).run >>= _) =
                    some (Except.ok (ε := Error) after) at hResult
                  simp only [hEval] at hResult
                  change some (Except.ok (ε := Error) (current.set name (current.get y))) =
                    some (Except.ok (ε := Error) after) at hResult
                  cases hResult
                  intro t other hName
                  rw [Locals.get_set_fresh _ _ _ _ hName hWrites.1]
                  exact ihYes hWrites.2.1 _ _ hEval _ other hName
  | loop counter count initial body copies ih =>
      have hCopies : ∀ p ∈ (Statement.copying copies : List (_ × Atom α Name _)),
          ¬ p.1.Before first := by
        intro p hp
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
        exact hWrites.2.1 q hq
      have hLoop := steps_frame first (body.eval arithmetic read)
        (fun before after h => ih hWrites.2.2.2 before after h)
        (fun after => Statement.assignAll after (Statement.copying copies))
        (fun l => assignAll_frame first l _ hCopies) counter
        (count.eval locals.get) hWrites.2.2.1 _ 0
        (Statement.assignAll locals initial) after hResult
      intro t name hName
      rw [hLoop _ name hName, assignAll_frame first locals _ hWrites.1 _ name hName]

/-- A successful projected result comes from a successful unprojected valuation. -/
theorem exists_eq_ok_of_map {α β : Type} (value : Option (Except Error α)) (f : α → β) (y : β)
    (h : value.map (·.map f) = some (.ok y)) :
    ∃ x, value = some (.ok x) ∧ f x = y := by
  cases value with
  | none => cases h
  | some result =>
      cases result with
      | error error => cases h
      | ok x => exact ⟨x, rfl, by simpa [Except.map] using h⟩

/-- Projecting successful values cannot create or change a checked error. -/
theorem eq_error_of_map {α β : Type} (value : Option (Except Error α)) (f : α → β)
    (error : Error) (h : value.map (·.map f) = some (.error error)) :
    value = some (.error error) := by
  cases value with
  | none => cases h
  | some result =>
      cases result with
      | error e => simpa [Except.map] using h
      | ok x => cases h

/-- If the body computes `step` on the loop state that `project` reads of the locals and
preserves `invariant`, then `n` loop steps within the bound compute `iterate step n i`, errors
included. -/
theorem Statement.steps_get_eq_iterate {α β : Type}
    (body : Locals α → ExceptT Error Option (Locals α))
    (copy : Locals α → Locals α) (project : Locals α → β)
    (step : UInt64 → β → Except Error β) (invariant : Locals α → Prop)
    (counter : Name .index) (count : UInt64)
    (hBody : ∀ i locals, invariant locals →
      (body (locals.set counter i)).run.map (·.map fun after => project (copy after)) =
        some (step i (project locals)))
    (hNext : ∀ i locals after, invariant locals →
      (body (locals.set counter i)).run = some (.ok after) → invariant (copy after))
    (n : Nat) (i : UInt64) (locals : Locals α) (hInvariant : invariant locals)
    (hBound : n + i.toNat ≤ count.toNat) :
    (Statement.steps body copy counter count n i locals).run.map
      (·.map project) = some (iterate step n i (project locals)) := by
  induction n generalizing i locals with
  | zero => rfl
  | succ n ih =>
      have h : i < count := by
        simp only [UInt64.lt_iff_toNat_lt]
        omega
      have hNextBound : n + (i + 1).toNat ≤ count.toNat := by
        rw [UInt64.toNat_add_one_of_lt h]
        omega
      have hCurrent := hBody i locals hInvariant
      cases hStep : step i (project locals) with
      | error error =>
          rw [hStep] at hCurrent
          have hEval := eq_error_of_map _ _ _ hCurrent
          simp only [Statement.steps, h, ↓reduceIte, iterate, hStep]
          change (((body (locals.set counter i)).run >>= _).map _) = _
          rw [hEval]
          rfl
      | ok value =>
          rw [hStep] at hCurrent
          obtain ⟨after, hEval, hValue⟩ := exists_eq_ok_of_map _ _ _ hCurrent
          simp only [Statement.steps, h, ↓reduceIte, iterate, hStep]
          change (((body (locals.set counter i)).run >>= _).map _) = _
          rw [hEval]
          change (Statement.steps body copy counter count n (i + 1)
            (copy after)).run.map (·.map project) = _
          rw [ih (i + 1) (copy after) (hNext i locals after hInvariant hEval) hNextBound, hValue]
          rfl

/-- A defined body gives exactly the remaining source iterations, including their errors: the case
of `Statement.steps_get_eq_iterate` that reads the whole local state. -/
theorem Statement.steps_eq_iterate {α : Type}
    (body : Locals α → ExceptT Error Option (Locals α))
    (step : Locals α → Except Error (Locals α))
    (hBody : ∀ locals, (body locals).run = some (step locals))
    (copy : Locals α → Locals α) (counter : Name .index) (count : UInt64)
    (n : Nat) (i : UInt64) (locals : Locals α)
    (hBound : n + i.toNat ≤ count.toNat) :
    (steps body copy counter count n i locals).run =
      some (iterate (fun i locals => (step (locals.set counter i)).map copy) n i locals) := by
  simpa only [Except.map_id, Option.map_id', id] using
    steps_get_eq_iterate body copy id (fun i locals => (step (locals.set counter i)).map copy)
      (fun _ => True) counter count (fun i locals _ => by rw [hBody]; rfl)
      (fun _ _ _ _ _ => trivial) n i locals trivial hBound

/-- A named loop runs `iterate` for the count of its unsigned bound on the whole local state when
its body has defined semantics: the guard `i < count` stops it after that many steps, and the
increment below the bound does not wrap (`UInt64.toNat_add_one_of_lt`).

The step may fail with a checked error. The hypothesis excludes only undefined raw arithmetic,
not failed input reads. Each successful step copies its results into the loop's state locals.
-/
theorem Statement.eval_loop_eq {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    (counter : Name .index) (count : Atom α Name .index)
    (initial : List (Name .scalar × Atom α Name .scalar)) (body : Statement α)
    (copies : List (Name .scalar × Name .scalar))
    (step : Locals α → Except Error (Locals α))
    (hBody : ∀ locals, (body.eval arithmetic read locals).run = some (step locals))
    (locals : Locals α) :
    ((Statement.loop counter count initial body copies).eval arithmetic read locals).run =
      some (iterate (fun i locals =>
        (step (locals.set counter i)).map fun after => assignAll after (copying copies))
        (count.eval locals.get).toNat 0 (assignAll locals initial)) := by
  simpa [eval] using steps_eq_iterate (body.eval arithmetic read) step hBody
    (fun after => assignAll after (copying copies)) counter (count.eval locals.get)
    (count.eval locals.get).toNat 0 (assignAll locals initial) (by simp)

/-- `Statement.steps_get_eq_iterate` for a loop with one state local `acc`: if, from every state
that meets `invariant`, the body computes `step` from `acc` into `next` (`hBody`), every successful
step keeps `invariant` once `next` is copied into `acc` (`hNext`), and `locals` meets it, then `n`
loop steps from counter `i` with `n + i` within `count` compute `iterate step n i` on `acc`,
errors included. -/
theorem Statement.steps_get_eq_iterate_acc {α : Type}
    (body : Locals α → ExceptT Error Option (Locals α))
    (step : UInt64 → α → Except Error α) (invariant : Locals α → Prop)
    (acc : Name .scalar) (counter : Name .index) (next : Name .scalar) (count : UInt64)
    (hBody : ∀ i locals, invariant locals →
      (body (locals.set counter i)).run.map (·.map (·.get next)) =
        some (step i (locals.get acc)))
    (hNext : ∀ i locals after, invariant locals →
      (body (locals.set counter i)).run = some (.ok after) →
        invariant (after.set acc (after.get next)))
    (n : Nat) (i : UInt64) (locals : Locals α) (hInvariant : invariant locals)
    (hBound : n + i.toNat ≤ count.toNat) :
    (Statement.steps body (fun after => after.set acc (after.get next)) counter count n i
        locals).run.map (·.map (·.get acc)) =
      some (iterate step n i (locals.get acc)) :=
  Statement.steps_get_eq_iterate body _ _ step invariant counter count
    (fun i locals h => by simpa only [Locals.get_set] using hBody i locals h) hNext n i locals
    hInvariant hBound

/-- Copying the selected branch result retains its value and its read failures. -/
theorem Statement.eval_branch_get {α : Type} {t : Ty} (arithmetic : Arithmetic α) (read : Reader α)
    (name : Name t) (condition : Atom α Name .predicate) (yes no : Statement α)
    (y n : Name t) (locals : Locals α) :
    ((Statement.branch name condition yes y no n).eval arithmetic read locals).run.map
        (·.map (·.get name)) =
      if condition.eval locals.get then
        (yes.eval arithmetic read locals).run.map (·.map (·.get y))
      else (no.eval arithmetic read locals).run.map (·.map (·.get n)) := by
  cases hCondition : condition.eval locals.get with
  | false =>
      cases hEval : (no.eval arithmetic read locals).run with
      | none => simp [Statement.eval, hCondition, hEval]
      | some result =>
          cases result <;>
            simp [Statement.eval, hCondition, hEval, Except.map, Locals.get_set]
  | true =>
      cases hEval : (yes.eval arithmetic read locals).run with
      | none => simp [Statement.eval, hCondition, hEval]
      | some result =>
          cases result <;>
            simp [Statement.eval, hCondition, hEval, Except.map, Locals.get_set]

/-- Running an allocated block leaves every local allocated before `first` unchanged.

The initial source names must lie before the allocation counter `first`. The theorem concerns a
successful run, since failed reads produce no output valuation.
-/
theorem lower_preserves_local {α : Type} {Γ : List Ty} {s t : Ty}
    (block : Target.Block α Γ t) (names : Names Γ) (first : Nat)
    (hNames : ∀ {u : Ty} (v : Var Γ u), (names.get v).Before first)
    (arithmetic : Arithmetic α) (read : Reader α) (locals after : Locals α)
    (other : Name s) (hBefore : other.Before first)
    (hResult : (((lower names block).run first).1.1.eval
      arithmetic read locals).run = some (.ok after)) :
    after.get other = locals.get other := by
  have hBounds := lower_bounds block names first hNames
  exact Statement.eval_frame arithmetic read _ first hBounds.2.2 locals after hResult s
    other hBefore

open Name Locals Statement

/-- Allocating a scoped block into named statements preserves its result and its checked errors.

The initial locals must represent the source scope (`hScope`), whose names lie before the
allocation counter (`hNames`), and all other initial locals are arbitrary. The arithmetic needs no
algebraic laws, because the statements keep the block's operation and accumulation order. The
theorem is about `Statement.eval`: running the rendered CUDA through NVIDIA's compiler and device
is outside it.
-/
theorem eval_lower {α : Type} {Γ : List Ty} {t : Ty} (block : Target.Block α Γ t)
    (names : Names Γ) (first : Nat) (locals : Locals α) (env : Env α Γ)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first)
    (hScope : ∀ {s : Ty} (v : Var Γ s), locals.get (names.get v) = env.get v)
    (arithmetic : Arithmetic α) (read : Reader α) :
    let ((statement, result), _) := (lower names block).run first
    (statement.eval arithmetic read locals).run.map (·.map (·.get result)) =
      some (block.eval arithmetic read env) := by
  induction block generalizing first locals with
  -- A result stores its value into the fresh temporary `first`, or names the variable's local.
  | result value =>
      cases value with
      | scalar value =>
          change (some (Except.ok (ε := Error)
            (locals.set (.temporary first : Name .scalar) value))).map
            (·.map (·.get (.temporary first : Name .scalar))) = some (.ok value)
          simp [Except.map, Locals.get_set]
      | index value =>
          change (some (Except.ok (ε := Error)
            (locals.set (.temporary first : Name .index) value))).map
            (·.map (·.get (.temporary first : Name .index))) = some (.ok value)
          simp [Except.map, Locals.get_set]
      | predicate value =>
          change (some (Except.ok (ε := Error)
            (locals.set (.temporary first : Name .predicate) value))).map
            (·.map (·.get (.temporary first : Name .predicate))) = some (.ok value)
          simp [Except.map, Locals.get_set]
      | var v =>
          change some (Except.ok (ε := Error) (locals.get (names.get v))) =
            some (.ok (env.get v))
          rw [hScope]
  | compute operation =>
      change (Assignment.eval ⟨.temporary first, Primitive.lower names.get operation⟩
        arithmetic read locals).map (·.map (·.get (.temporary first))) =
          some (operation.eval arithmetic read env)
      rw [Assignment.eval_lower names.get locals env hScope]
      cases operation.eval arithmetic read env <;> simp [Except.map, Locals.get_set]
  | branch p yes no ihYes ihNo =>
      change let ((yc, y), ny) := (lower names yes).run (first + 1)
        let ((nc, n), _) := (lower names no).run ny
        ((Statement.branch (.temporary first) (Atom.map names.get p) yc y nc n).eval
          arithmetic read locals).run.map (·.map (·.get (.temporary first))) =
            some ((Target.Block.branch p yes no).eval arithmetic read env)
      -- `first` holds the result; the branches are allocated from `first + 1`, one after the
      -- other, and both read the same scope.
      have hYesNames : ∀ {s : Ty} (v : Var _ s), (names.get v).Before (first + 1) :=
        fun v => before_mono _ (Nat.le_succ first) (hNames v)
      have hYes := ihYes names (first + 1) locals env hYesNames hScope
      have hBounds := lower_bounds yes names (first + 1) hYesNames
      generalize hY : (lower names yes).run (first + 1) = yr at hYes hBounds ⊢
      rcases yr with ⟨⟨yc, y⟩, ny⟩
      dsimp only at ⊢
      have hNoNames : ∀ {s : Ty} (v : Var _ s), (names.get v).Before ny :=
        fun v => before_mono _ (by omega) (hNames v)
      have hNo := ihNo names ny locals env hNoNames hScope
      generalize hN : (lower names no).run ny = nr at hNo ⊢
      rcases nr with ⟨⟨nc, n⟩, nn⟩
      dsimp only at ⊢
      rw [eval_branch_get, Atom.eval_map names.get locals.get env.get hScope]
      cases hP : p.eval env.get with
      | false => simpa only [Target.Block.eval, hP, Bool.false_eq_true, ↓reduceIte] using hNo
      | true => simpa only [Target.Block.eval, hP, ↓reduceIte] using hYes
  | bind value body ihValue ihBody =>
      change let ((vc, v), nv) := (lower names value).run first
        let ((bc, b), _) := (lower (names.push v) body).run nv
        ((Statement.seq vc bc).eval arithmetic read locals).run.map (·.map (·.get b)) =
          some ((Target.Block.bind value body).eval arithmetic read env)
      have hValue := ihValue names first locals env hNames hScope
      have hBounds := lower_bounds value names first hNames
      generalize hV : (lower names value).run first = vr at hValue hBounds ⊢
      rcases vr with ⟨⟨vc, v⟩, nv⟩
      dsimp only at ⊢
      have hBodyNames : ∀ {s : Ty} (w : Var _ s), ((names.push v).get w).Before nv := by
        intro s w
        cases w with
        | zero => exact hBounds.2.1
        | succ w => exact before_mono _ hBounds.1 (hNames w)
      -- An error in the value stops the sequence; otherwise the locals after the value
      -- represent the scope extended by its result.
      cases hValueEval : value.eval arithmetic read env with
      | error error =>
          rw [hValueEval] at hValue
          have hEval := eq_error_of_map _ _ _ hValue
          simp only [Statement.eval, Target.Block.eval, hValueEval]
          change (((vc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval]
          rfl
      | ok x =>
          rw [hValueEval] at hValue
          obtain ⟨after, hEval, hStored⟩ := exists_eq_ok_of_map _ _ _ hValue
          have hBodyScope : ∀ {s : Ty} (w : Var _ s),
              after.get ((names.push v).get w) = (env.push x).get w := by
            intro s w
            cases w with
            | zero => exact hStored
            | succ w =>
                change after.get (names.get w) = env.get w
                rw [show after.get (names.get w) = locals.get (names.get w) from
                  eval_frame arithmetic read vc first hBounds.2.2 locals after hEval
                    _ (names.get w) (hNames w)]
                exact hScope w
          have hBody := ihBody (names.push v) nv after (env.push x) hBodyNames hBodyScope
          generalize hB : (lower (names.push v) body).run nv = br at hBody ⊢
          rcases br with ⟨⟨bc, b⟩, nb⟩
          simp only [Statement.eval, Target.Block.eval, hValueEval]
          change (((vc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval]
          exact hBody
  | loop count initial body ih =>
      change let ((bc, next), _) := (lower
          ((names.push (.temporary (first + 1) : Name .index)).push
            (.temporary first : Name .scalar)) body).run (first + 2)
        ((Statement.loop (.temporary (first + 1)) (Atom.map names.get count)
          [(.temporary first, Atom.map names.get initial)] bc [(.temporary first, next)]).eval
          arithmetic read locals).run.map (·.map (·.get (.temporary first))) =
            some ((Target.Block.loop count initial body).eval arithmetic read env)
      -- The accumulator is `first`, the counter `first + 1`, and the body is allocated from
      -- `first + 2`.
      let bodyNames := (names.push (.temporary (first + 1) : Name .index)).push
        (.temporary first : Name .scalar)
      have hBodyNames : ∀ {s : Ty} (w : Var _ s), (bodyNames.get w).Before (first + 2) := by
        intro s w
        cases w with
        | zero => change first < first + 2; omega
        | succ w =>
            cases w with
            | zero => change first + 1 < first + 2; omega
            | succ w => exact before_mono _ (by omega) (hNames w)
      have hBounds := lower_bounds body bodyNames (first + 2) hBodyNames
      generalize hB : (lower bodyNames body).run (first + 2) = br at hBounds ⊢
      rcases br with ⟨⟨bc, next⟩, nb⟩
      -- Between iterations the locals still represent the source scope.
      let invariant := fun current : Locals α =>
        ∀ (s : Ty) (v : Var _ s), current.get (names.get v) = env.get v
      let step := fun i acc => body.eval arithmetic read
        (Env.push (t := .scalar) acc (Env.push (t := .index) i env))
      have hCounter : ¬ (Name.temporary (first + 1) : Name .index).Before first := by
        change ¬ first + 1 < first; omega
      have hAcc : ¬ (Name.temporary first : Name .scalar).Before first := by
        change ¬ first < first; omega
      -- One iteration with counter `i` computes the source body's step.
      have hBody : ∀ i current, invariant current →
          (bc.eval arithmetic read (current.set (.temporary (first + 1) : Name .index) i)).run.map
            (·.map (·.get next)) = some (step i (current.get (.temporary first))) := by
        intro i current hInvariant
        have hBodyScope : ∀ {s : Ty} (w : Var _ s),
            (current.set (.temporary (first + 1) : Name .index) i).get (bodyNames.get w) =
              ((env.push i).push (current.get (.temporary first : Name .scalar))).get w := by
          intro s w
          cases w with
          | zero =>
              apply Locals.get_set_of_ne
              intro h
              have hn := (Name.temporary_render_eq h).2
              omega
          | succ w =>
              cases w with
              | zero => exact Locals.get_set _ _ _
              | succ w =>
                  change (current.set (.temporary (first + 1) : Name .index) i).get
                    (names.get w) = env.get w
                  rw [get_set_fresh _ _ _ _ (hNames w) hCounter]
                  exact hInvariant _ w
        have h := ih bodyNames (first + 2)
          (current.set (.temporary (first + 1) : Name .index) i)
          ((env.push i).push (current.get (.temporary first : Name .scalar)))
          hBodyNames hBodyScope
        simpa only [hB] using h
      -- Writing the counter, running the body and storing the accumulator keep the invariant.
      have hNext : ∀ (i : UInt64) (current after : Locals α), invariant current →
          (bc.eval arithmetic read (current.set (.temporary (first + 1) : Name .index) i)).run =
            some (.ok after) →
              invariant (after.set (.temporary first : Name .scalar) (after.get next)) := by
        intro i current after hInvariant hEval s v
        rw [get_set_fresh _ _ _ _ (hNames v) hAcc]
        have hFrame := eval_frame arithmetic read bc (first + 2) hBounds.2.2
          (current.set (.temporary (first + 1) : Name .index) i) after hEval
        rw [hFrame _ (names.get v) (before_mono _ (by omega) (hNames v)),
          get_set_fresh _ _ _ _ (hNames v) hCounter]
        exact hInvariant _ v
      have hInitial : invariant
          (locals.set (.temporary first) ((Atom.map names.get initial).eval locals.get)) := by
        intro s v
        rw [get_set_fresh _ _ _ _ (hNames v) hAcc]
        exact hScope v
      have hSteps := steps_get_eq_iterate_acc (bc.eval arithmetic read) step invariant
        (.temporary first) (.temporary (first + 1)) next
        ((Atom.map names.get count).eval locals.get) hBody hNext
        ((Atom.map names.get count).eval locals.get).toNat 0
        (locals.set (.temporary first) ((Atom.map names.get initial).eval locals.get))
        hInitial (by simp)
      rw [Target.Block.eval]
      simp only [Statement.eval, Statement.assignAll, Statement.copying,
        List.map_cons, List.map_nil, Locals.get_set,
        Atom.eval_map names.get locals.get env.get hScope] at hSteps ⊢
      exact hSteps

end TorchLean.Kernel.CUDA

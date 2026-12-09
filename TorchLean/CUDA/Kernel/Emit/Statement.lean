/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Emit.Parsing
import TorchLean.CUDA.Kernel.Emit.Correctness

/-!
# Semantics of emitted kernel statements

`Statement.Denotes` composes checked assignments in source order. A branch decodes its condition,
destination and result names, runs only the selected arm, then copies that arm's result. An error
or an undefined expression stops all later writes. `Loop.Denotes` re-reads the guard at each step
and stops before copying a failed body result. Fresh name allocation keeps the body from changing
the bound or the counter, and `Statement.denotes_lower` uses this to connect the guard-based
semantics to bounded evaluation. Text with direct reads runs the named evaluator's successful
executions and is undefined where a checked read fails (`Loads.run`).

The grammar covers the emitter's structured statements only, and `Source.Denotes` adds the global
entry point.
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA

open Kernel

/-- Finite execution of an unsigned `for` loop, with its guard re-evaluated at every step.

The counter is scoped to the loop: the guard and the body see its current value, and after the
loop its slot is out of scope. A successful step ends with `copy`, which moves the step's results
into the loop's state locals, and continues from the counter value the body leaves, plus one.
Errors and undefined arithmetic stop before that copy. There is no fuel parameter, so a derivation
ends only at a false guard or an early failure.
-/
inductive Loop.Denotes {α : Type} (body : Locals α → ExceptT Error Option (Locals α))
    (copy : Locals α → Locals α) (counter : Name .index) (count : Atom α Name .index) :
    UInt64 → Locals α → Option (Except Error (Locals α)) → Prop where
  /-- A false guard ends the loop with the locals unchanged. -/
  | halt {i : UInt64} {locals : Locals α}
      (h : ¬i < count.eval (locals.set counter i).get) :
      Loop.Denotes body copy counter count i locals (some (.ok locals))
  /-- Undefined arithmetic in the body stops the loop as undefined. -/
  | undefined {i : UInt64} {locals : Locals α}
      (h : i < count.eval (locals.set counter i).get)
      (hBody : (body (locals.set counter i)).run = none) :
      Loop.Denotes body copy counter count i locals none
  /-- An error in the body stops the loop with that error. -/
  | error {i : UInt64} {locals : Locals α} {error : Error}
      (h : i < count.eval (locals.set counter i).get)
      (hBody : (body (locals.set counter i)).run = some (.error error)) :
      Loop.Denotes body copy counter count i locals (some (.error error))
  /-- A successful body ends with `copy` and continues from the counter it leaves, plus one. -/
  | step {i : UInt64} {locals after : Locals α} {result : Option (Except Error (Locals α))}
      (h : i < count.eval (locals.set counter i).get)
      (hBody : (body (locals.set counter i)).run = some (.ok after))
      (hNext : Loop.Denotes body copy counter count (after.get counter + 1) (copy after) result) :
      Loop.Denotes body copy counter count i locals result

/-- Bounded evaluation by `Statement.steps` is a `Loop.Denotes` derivation when successful
steps leave the bound and the active counter unchanged (`hCount`, `hStep`).

`hRemaining` makes the fuel equal to the number of remaining steps, so the fuel never cuts the loop
short. While the guard holds, the unsigned increment does not wrap, even at the largest bound.
-/
theorem Loop.denotes_steps {α : Type} (body : Locals α → ExceptT Error Option (Locals α))
    (copy : Locals α → Locals α) (counter : Name .index) (count : Atom α Name .index)
    (hCount : ∀ (locals : Locals α) i,
      count.eval (locals.set counter i).get = count.eval locals.get)
    (hStep : ∀ (locals : Locals α) i after,
      (body (locals.set counter i)).run = some (.ok after) →
      after.get counter = i ∧ count.eval (copy after).get = count.eval locals.get)
    (bound : UInt64) (n : Nat) (i : UInt64) (locals : Locals α)
    (hValue : count.eval locals.get = bound) (hRemaining : n + i.toNat = bound.toNat) :
    Loop.Denotes body copy counter count i locals
      (Statement.steps body copy counter bound n i locals).run := by
  induction n generalizing i locals with
  | zero =>
      apply Loop.Denotes.halt
      rw [hCount, hValue, UInt64.lt_iff_toNat_lt]
      omega
  | succ n ih =>
      have hGuard : i < bound := by
        rw [UInt64.lt_iff_toNat_lt]
        omega
      have hTextGuard : i < count.eval (locals.set counter i).get := by
        rw [hCount, hValue]
        exact hGuard
      have hNext : n + (i + 1).toNat = bound.toNat := by
        rw [UInt64.toNat_add_one_of_lt hGuard]
        omega
      simp only [Statement.steps, hGuard, ↓reduceIte]
      cases hBody : (body (locals.set counter i)).run with
      | none =>
          rw [show body (locals.set counter i) = ExceptT.mk none from hBody]
          exact Loop.Denotes.undefined hTextGuard hBody
      | some result =>
          rw [show body (locals.set counter i) = ExceptT.mk (some result) from hBody]
          cases result with
          | error error => exact Loop.Denotes.error hTextGuard hBody
          | ok after =>
              have hStable := hStep locals i after hBody
              apply Loop.Denotes.step hTextGuard hBody
              rw [hStable.1]
              exact ih (i + 1) (copy after) (hStable.2.trans hValue) hNext

/-- The execution of text emitted in read mode `loads`, from the checked execution `run`
(`Loads.observe`). -/
def Loads.run {α : Type} (loads : Loads) (run : Locals α → ExceptT Error Option (Locals α)) :
    Locals α → ExceptT Error Option (Locals α) :=
  fun locals => ExceptT.mk (loads.observe (run locals).run)

/-- Checked reads run the checked execution itself. -/
@[simp] theorem Loads.run_checked {α : Type} (run : Locals α → ExceptT Error Option (Locals α)) :
    Loads.checked.run run = run := rfl

/-- Observing a sequence observes its first part, then the rest from the first part's result. -/
theorem Loads.observe_bind {α β : Type} (loads : Loads) (x : ExceptT Error Option α)
    (f : α → ExceptT Error Option β) :
    loads.observe (x >>= f).run =
      (ExceptT.mk (loads.observe x.run) >>= fun a => ExceptT.mk (loads.observe (f a).run)).run := by
  cases loads with
  | checked => rfl
  | direct =>
      rw [ExceptT.run_bind, ExceptT.run_bind]
      rcases hx : x.run with _ | _ | a
      · rfl
      · rfl
      · simp only [Loads.observe, Option.bind_some, ExceptT.run_mk]
        rfl

/-- Observing a sequence that ends in a pure update observes its first part. -/
theorem Loads.observe_bind_pure {α β : Type} (loads : Loads) (x : ExceptT Error Option α)
    (g : α → β) :
    ExceptT.mk (loads.observe (x >>= fun a => pure (g a)).run) =
      (ExceptT.mk (loads.observe x.run) >>= fun a => pure (g a)) := by
  cases loads with
  | checked => rfl
  | direct =>
      apply ExceptT.ext
      rw [ExceptT.run_mk, ExceptT.run_bind, ExceptT.run_bind, ExceptT.run_mk]
      rcases hx : x.run with _ | _ | a
      · rfl
      · rfl
      · simp only [Loads.observe, Option.bind_some]
        rfl

/-- A loop step relation for checked bodies gives the one for bodies emitted in mode `loads`. -/
theorem Loop.Denotes.observe {α : Type} (loads : Loads)
    {body : Locals α → ExceptT Error Option (Locals α)} {copy : Locals α → Locals α}
    {counter : Name .index} {count : Atom α Name .index} {i : UInt64} {locals : Locals α}
    {result : Option (Except Error (Locals α))}
    (h : Loop.Denotes body copy counter count i locals result) :
    Loop.Denotes (loads.run body) copy counter count i locals (loads.observe result) := by
  induction h with
  | halt hGuard =>
      rw [Loads.observe_ok]
      exact Loop.Denotes.halt hGuard
  | undefined hGuard hBody =>
      rw [Loads.observe_none]
      apply Loop.Denotes.undefined hGuard
      change loads.observe _ = none
      rw [hBody, Loads.observe_none]
  | error hGuard hBody =>
      cases loads with
      | checked => exact Loop.Denotes.error hGuard hBody
      | direct =>
          apply Loop.Denotes.undefined hGuard
          change Loads.direct.observe _ = none
          rw [hBody]
          rfl
  | step hGuard hBody hNext ih =>
      apply Loop.Denotes.step hGuard _ ih
      change loads.observe _ = _
      rw [hBody, Loads.observe_ok]

/-- Declarations of scalar locals, `T name = value;` lines, decoded to their names and values. -/
inductive Declarations.Denotes (format : Format) :
    String → List (Name .scalar × Atom format.Value Name .scalar) → Prop where
  /-- Empty text declares nothing. -/
  | nil : Declarations.Denotes format "" []
  /-- One scalar declaration, then the rest. -/
  | cons {typeText nameText valueText rest : String}
      {pairs : List (Name .scalar × Atom format.Value Name .scalar)}
      (name : Name .scalar) (value : Atom format.Value Name .scalar)
      (ht : Format.parseType format typeText = some .scalar)
      (hn : Name.parse .scalar nameText = some name)
      (hv : Atom.parse format .scalar valueText = some value)
      (hRest : Declarations.Denotes format rest pairs) :
      Declarations.Denotes format (s!"{typeText} {nameText} = {valueText};\n" ++ rest)
        ((name, value) :: pairs)

/-- Copies between scalar locals, `name = next;` lines, decoded to their names. -/
inductive Copies.Denotes : String → List (Name .scalar × Name .scalar) → Prop where
  /-- Empty text copies nothing. -/
  | nil : Copies.Denotes "" []
  /-- One copy `name = next;`, then the rest. -/
  | cons {nameText nextText rest : String} {copies : List (Name .scalar × Name .scalar)}
      (name next : Name .scalar) (hn : Name.parse .scalar nameText = some name)
      (hx : Name.parse .scalar nextText = some next) (hRest : Copies.Denotes rest copies) :
      Copies.Denotes (s!"{nameText} = {nextText};\n" ++ rest) ((name, next) :: copies)

/-- Source-order semantics for empty text, assignments, sequences, conditionals and unsigned loops.

The buffer and arithmetic contracts come from `Assignment.Denotes`. The relation works on decoded
tokens and is independent of how the renderer picks types and names. Both branch arms need a
derivation, but a run evaluates only the selected one. Loops use the finite guard-based
derivations of `Loop.Denotes` instead of a fuel-bounded interpreter. `Source.Denotes` covers the
entry point text, and native atomics, memory, compilation and device execution are external
boundaries.
-/
inductive Statement.Denotes (format : Format) (arithmetic : Arithmetic format.Value)
    (inputs : Nat) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) :
    String → (Locals format.Value → ExceptT Error Option (Locals format.Value)) → Prop where
  /-- Empty text leaves the locals unchanged. -/
  | skip : Statement.Denotes format arithmetic inputs size load "" (fun locals => pure locals)
  /-- An assignment denotes `run` when `Assignment.Denotes` relates its text to `run` for all
  locals. -/
  | assign {text : String}
      {run : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      (h : ∀ locals, Assignment.Denotes format arithmetic inputs size load locals text
        (run locals).run) :
      Statement.Denotes format arithmetic inputs size load text run
  /-- Concatenated text runs the first part, then the second. -/
  | seq {firstText secondText : String}
      {first second : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      (hFirst : Statement.Denotes format arithmetic inputs size load firstText first)
      (hSecond : Statement.Denotes format arithmetic inputs size load secondText second) :
      Statement.Denotes format arithmetic inputs size load (firstText ++ secondText)
        (fun locals => do
          let after ← first locals
          second after)
  /-- A declared conditional runs the arm that its condition selects and sets the declared name
  from the result name of that arm. -/
  | branch {t : Ty} {typeText nameText conditionText yesText yesName noText noName : String}
      {yes no : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      (name : Name t) (condition : Atom format.Value Name .predicate) (y n : Name t)
      (ht : Format.parseType format typeText = some t)
      (hn : Name.parse t nameText = some name)
      (hp : Atom.parse format .predicate conditionText = some condition)
      (hy : Name.parse t yesName = some y) (hno : Name.parse t noName = some n)
      (hYes : Statement.Denotes format arithmetic inputs size load yesText yes)
      (hNo : Statement.Denotes format arithmetic inputs size load noText no) :
      Statement.Denotes format arithmetic inputs size load
        (s!"{typeText} {nameText};\nif ({conditionText}) \{\n" ++ yesText ++
          s!"{nameText} = {yesName};\n} else \{\n" ++ noText ++
          s!"{nameText} = {noName};\n}\n")
        (fun locals => do
          if condition.eval locals.get then
            let after ← yes locals
            pure (after.set name (after.get y))
          else
            let after ← no locals
            pure (after.set name (after.get n)))
  /-- A loop: its declarations assign the state locals in turn, and each step runs the body, then
  the copies, in turn. -/
  | loop {declarationsText counterText countText bodyText copiesText : String}
      {body run : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      (counter : Name .index) (count : Atom format.Value Name .index)
      (initial : List (Name .scalar × Atom format.Value Name .scalar))
      (copies : List (Name .scalar × Name .scalar))
      (hd : Declarations.Denotes format declarationsText initial)
      (hi : Name.parse .index counterText = some counter)
      (hc : Atom.parse format .index countText = some count)
      (hBody : Statement.Denotes format arithmetic inputs size load bodyText body)
      (hCopies : Copies.Denotes copiesText copies)
      (hLoop : ∀ locals, Loop.Denotes body
        (fun after => Statement.assignAll after (Statement.copying copies))
        counter count 0 (Statement.assignAll locals initial) (run locals).run) :
      Statement.Denotes format arithmetic inputs size load
        (declarationsText ++
          s!"for (unsigned long long {counterText} = 0ULL; {counterText} < {countText}; " ++
          s!"++{counterText}) \{\n" ++ bodyText ++ copiesText ++ "}\n") run

/-- The empty statement's text semantics in either read mode. -/
theorem Statement.denotes_render_skip (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value) :
    Statement.Denotes format arithmetic inputs size load ""
      (loads.run ((Statement.skip : Statement format.Value).eval arithmetic read)) := by
  have hRun : loads.run ((Statement.skip : Statement format.Value).eval arithmetic read) =
      fun locals => pure locals := by
    funext locals
    exact congrArg ExceptT.mk (Loads.observe_ok loads locals)
  rw [hRun]
  exact Statement.Denotes.skip

/-- A rendered assignment statement denotes its evaluation, results and errors included, under the
reader contract `hRead`. -/
theorem Statement.denotes_render_assign (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value)
    (hRead : ∀ operand, operand < inputs → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {t : Ty} (assignment : Assignment format.Value t) {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
      (.assign assignment) loads = .ok text) :
    Statement.Denotes format arithmetic inputs size load text
      (loads.run ((Statement.assign assignment).eval arithmetic read)) := by
  apply Statement.Denotes.assign
  intro locals
  exact Assignment.denotes_render format arithmetic read inputs loads size load hRead locals
    assignment h

/-- If both parts of a sequence denote their evaluations, so does the rendered sequence, with an
early error stopping the second part. -/
theorem Statement.denotes_render_seq (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value) (first second : Statement format.Value)
    (hFirst : ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits)) inputs first loads =
        .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (first.eval arithmetic read)))
    (hSecond : ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits)) inputs second loads =
        .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (second.eval arithmetic read)))
    {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
      (.seq first second) loads = .ok text) :
    Statement.Denotes format arithmetic inputs size load text
      (loads.run ((Statement.seq first second).eval arithmetic read)) := by
  cases hf : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
      first loads with
  | error error =>
      simp [render, hf, bind, Except.bind] at h
  | ok firstText =>
      cases hs : render (.native format (fun x => (Literal.ofValue format x).bits))
          inputs second loads with
      | error error =>
          simp [render, hf, hs, bind, Except.bind] at h
      | ok secondText =>
          simp only [render, hf, hs] at h
          dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
            Except.pure] at h
          injection h with htext
          subst text
          have hRun : loads.run ((Statement.seq first second).eval arithmetic read) =
              fun locals => (do
                let after ← loads.run (first.eval arithmetic read) locals
                loads.run (second.eval arithmetic read) after) := by
            funext locals
            exact Loads.observe_bind loads _ _
          rw [hRun]
          exact Statement.Denotes.seq (hFirst hf) (hSecond hs)

/-- A rendered conditional denotes its evaluation: the selected arm runs and its result is copied
into the destination.

The premises `hYes` and `hNo` give text semantics for each arm, so the result composes with
further statements and neither arm has to run for the proof.
-/
theorem Statement.denotes_render_branch (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value) {t : Ty} (name : Name t)
    (condition : Atom format.Value Name .predicate) (yes no : Statement format.Value)
    (y n : Name t)
    (hYes : ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits)) inputs yes loads =
        .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (yes.eval arithmetic read)))
    (hNo : ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits)) inputs no loads =
        .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (no.eval arithmetic read)))
    {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
      (.branch name condition yes y no n) loads = .ok text) :
    Statement.Denotes format arithmetic inputs size load text
      (loads.run ((Statement.branch name condition yes y no n).eval arithmetic read)) := by
  cases hp : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) condition with
  | error error =>
      simp [render, hp, bind, Except.bind] at h
  | ok conditionText =>
      cases hy : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
          yes loads with
      | error error =>
          simp [render, hp, hy, bind, Except.bind] at h
      | ok yesText =>
          cases hn : render (.native format (fun x => (Literal.ofValue format x).bits))
              inputs no loads with
          | error error =>
              simp [render, hp, hy, hn, bind, Except.bind] at h
          | ok noText =>
              simp only [render, hp, hy, hn] at h
              dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
                Except.pure] at h
              injection h with htext
              subst text
              have hRun : loads.run ((Statement.branch name condition yes y no n).eval
                  arithmetic read) = fun locals => (do
                    if condition.eval locals.get then
                      let after ← loads.run (yes.eval arithmetic read) locals
                      pure (after.set name (after.get y))
                    else
                      let after ← loads.run (no.eval arithmetic read) locals
                      pure (after.set name (after.get n))) := by
                funext locals
                simp only [Loads.run, Statement.eval]
                split
                · exact Loads.observe_bind_pure loads _ _
                · exact Loads.observe_bind_pure loads _ _
              rw [hRun]
              apply Statement.Denotes.branch name condition y n
                (Format.parseType_typeName format (fun x => (Literal.ofValue format x).bits) t)
                (Name.parse_render name) _
                (Name.parse_render y) (Name.parse_render n) (hYes hy) (hNo hn)
              have hparse := Atom.parse_render format condition
              simp only [hp, Except.toOption, Option.bind_some] at hparse
              exact hparse

/-- Rendered declarations decode to the declared locals and values. -/
theorem Declarations.denotes_declarationsWith (format : Format) :
    ∀ (initial : List (Name .scalar × Atom format.Value Name .scalar)) {text : String},
      declarationsWith (Dialect.native format (fun x => (Literal.ofValue format x).bits))
        initial = .ok text →
      Declarations.Denotes format text initial
  | [], text, h => by
      cases h
      exact Declarations.Denotes.nil
  | (name, atom) :: rest, text, h => by
      have hParse := Atom.parse_render format atom
      cases ha : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) atom with
      | error error =>
          simp only [Atom.render] at ha
          simp [declarationsWith, ha, bind, Except.bind] at h
      | ok atomText =>
          rw [ha] at hParse
          simp only [Except.toOption, Option.bind_some] at hParse
          simp only [Atom.render] at ha
          cases hr : declarationsWith
              (Dialect.native format (fun x => (Literal.ofValue format x).bits)) rest with
          | error error => simp [declarationsWith, ha, hr, bind, Except.bind] at h
          | ok restText =>
              simp only [declarationsWith, ha, hr, bind, Except.bind, pure,
                Except.pure] at h
              injection h with h
              subst text
              have ht : Format.parseType format
                  (Dialect.native format (fun x => (Literal.ofValue format x).bits)).scalar =
                  some .scalar := by
                cases format <;> rfl
              exact Declarations.Denotes.cons name atom ht (Name.parse_render name) hParse
                (Declarations.denotes_declarationsWith format rest hr)

/-- Rendered copies decode to the copied locals. -/
theorem Copies.denotes_copyLines :
    ∀ (copies : List (Name .scalar × Name .scalar)),
      Copies.Denotes (copyLines copies) copies
  | [] => Copies.Denotes.nil
  | (name, next) :: rest => Copies.Denotes.cons name next (Name.parse_render name)
      (Name.parse_render next) (Copies.denotes_copyLines rest)

/-- Rendering a loop agrees with its bounded evaluation when the guard's bound and the active
counter stay unchanged by the declarations and by successful steps and their copies.

The text semantics re-reads the bound at every step. `hCount`, `hInitial` and `hStep` rule out
changes to the bound or the counter, while body failures and undefined arithmetic stay possible.
For generated blocks, fresh name allocation discharges these premises.
-/
theorem Statement.denotes_render_loop (format : Format)
    (arithmetic : Arithmetic format.Value) (read : Reader format.Value) (inputs : Nat)
    (loads : Loads) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (counter : Name .index) (count : Atom format.Value Name .index)
    (initial : List (Name .scalar × Atom format.Value Name .scalar))
    (body : Statement format.Value) (copies : List (Name .scalar × Name .scalar))
    (hCount : ∀ (locals : Locals format.Value) i,
      count.eval (locals.set counter i).get = count.eval locals.get)
    (hInitial : ∀ (locals : Locals format.Value),
      count.eval (Statement.assignAll locals initial).get = count.eval locals.get)
    (hStep : ∀ (locals : Locals format.Value) i after,
      (body.eval arithmetic read (locals.set counter i)).run = some (.ok after) →
      after.get counter = i ∧
        count.eval (Statement.assignAll after
          (Statement.copying copies)).get = count.eval locals.get)
    (hBody : ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits)) inputs body loads =
        .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (body.eval arithmetic read)))
    {text : String}
    (h : render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
      (.loop counter count initial body copies) loads = .ok text) :
    Statement.Denotes format arithmetic inputs size load text
      (loads.run ((Statement.loop counter count initial body copies).eval arithmetic
        read)) := by
  cases hc : Atom.render (.native format (fun x => (Literal.ofValue format x).bits)) count with
  | error error => simp [render, hc, bind, Except.bind] at h
  | ok countText =>
      cases hd : declarationsWith
          (Dialect.native format (fun x => (Literal.ofValue format x).bits)) initial with
      | error error =>
          simp [render, hc, hd, bind, Except.bind] at h
      | ok declarations =>
          cases hb : render (.native format (fun x => (Literal.ofValue format x).bits))
              inputs body loads with
          | error error =>
              simp [render, hc, hd, hb, bind, Except.bind] at h
          | ok bodyText =>
              simp only [render, hc, hd, hb] at h
              dsimp only [bind, Functor.map, Except.instMonad, Except.bind, Except.map,
                Except.pure] at h
              injection h with htext
              subst text
              have hCountParse := Atom.parse_render format count
              simp only [hc, Except.toOption, Option.bind_some] at hCountParse
              refine Statement.Denotes.loop counter count initial copies
                (Declarations.denotes_declarationsWith format initial hd)
                    (Name.parse_render counter)
                hCountParse (hBody hb) (Copies.denotes_copyLines copies) ?_
              intro locals
              exact (Loop.denotes_steps (body.eval arithmetic read)
                (fun after =>
                  Statement.assignAll after (Statement.copying copies))
                counter count hCount hStep (count.eval locals.get) (count.eval locals.get).toNat 0
                (Statement.assignAll locals initial) (hInitial locals) (by simp)).observe
                loads

/-- Every successfully rendered allocated block denotes its named evaluation.

The source names must lie before the allocation counter (`hNames`). Fresh allocation gives every
generated loop, nested loops and branches included, a bound and counter that the body leaves
unchanged. Arithmetic and buffer contents enter only through `arithmetic` and the reader contract
`hRead`, and agreement with native execution is outside the theorem.
With direct reads, the text runs the named evaluator's successful executions and has undefined
behavior where a checked read fails (`Loads.run`).
-/
theorem Statement.denotes_lower (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (loads : Loads) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value)
    (hRead : ∀ operand, operand < inputs → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {Γ : List Ty} {t : Ty} (block : Target.Block format.Value Γ t)
    (names : Names Γ) (first : Nat)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first) :
    let ((statement, _), _) := (lower names block).run first
    ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits))
        inputs statement loads = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (statement.eval arithmetic read)) := by
  induction block generalizing first with
  -- A result renders as one assignment, or as nothing for a variable.
  | result value =>
      cases value with
      | scalar value =>
          intro text h
          exact Statement.denotes_render_assign format arithmetic read inputs loads size load
            hRead _ h
      | index value =>
          intro text h
          exact Statement.denotes_render_assign format arithmetic read inputs loads size load
            hRead _ h
      | predicate value =>
          intro text h
          exact Statement.denotes_render_assign format arithmetic read inputs loads size load
            hRead _ h
      | var v =>
          intro text h
          change Except.ok "" = Except.ok text at h
          cases h
          exact Statement.denotes_render_skip format arithmetic read inputs loads size load
  | compute operation =>
      intro text h
      exact Statement.denotes_render_assign format arithmetic read inputs loads size load hRead _ h
  | branch p yes no ihYes ihNo =>
      change let ((yc, y), ny) := (lower names yes).run (first + 1)
        let ((nc, n), _) := (lower names no).run ny
        ∀ {text : String}, render (.native format (fun x => (Literal.ofValue format x).bits))
          inputs (.branch (.temporary first) (Atom.map names.get p) yc y nc n) loads = .ok text →
          Statement.Denotes format arithmetic inputs size load text
            (loads.run ((Statement.branch (.temporary first) (Atom.map names.get p) yc y nc
              n).eval arithmetic read))
      have hYesNames : ∀ {s : Ty} (v : Var _ s), (names.get v).Before (first + 1) :=
        fun v => Name.before_mono _ (Nat.le_succ first) (hNames v)
      have hYes := @ihYes names (first + 1) hYesNames
      have hBounds := lower_bounds yes names (first + 1) hYesNames
      generalize hY : (lower names yes).run (first + 1) = yr at hYes hBounds ⊢
      rcases yr with ⟨⟨yc, y⟩, ny⟩
      dsimp only at ⊢
      have hNoNames : ∀ {s : Ty} (v : Var _ s), (names.get v).Before ny :=
        fun v => Name.before_mono _ (by omega) (hNames v)
      have hNo := @ihNo names ny hNoNames
      generalize hN : (lower names no).run ny = nr at hNo ⊢
      rcases nr with ⟨⟨nc, n⟩, nn⟩
      intro text h
      exact Statement.denotes_render_branch format arithmetic read inputs loads size load
        (.temporary first) (Atom.map names.get p) yc nc y n hYes hNo h
  | bind value body ihValue ihBody =>
      change let ((vc, v), nv) := (lower names value).run first
        let ((bc, _), _) := (lower (names.push v) body).run nv
        ∀ {text : String}, render (.native format (fun x => (Literal.ofValue format x).bits))
          inputs (.seq vc bc) loads = .ok text →
            Statement.Denotes format arithmetic inputs size load text
              (loads.run ((Statement.seq vc bc).eval arithmetic read))
      have hValue := @ihValue names first hNames
      have hBounds := lower_bounds value names first hNames
      generalize hV : (lower names value).run first = vr at hValue hBounds ⊢
      rcases vr with ⟨⟨vc, v⟩, nv⟩
      dsimp only at ⊢
      have hBodyNames : ∀ {s : Ty} (w : Var _ s), ((names.push v).get w).Before nv := by
        intro s w
        cases w with
        | zero => exact hBounds.2.1
        | succ w => exact Name.before_mono _ hBounds.1 (hNames w)
      have hBody := @ihBody (names.push v) nv hBodyNames
      generalize hB : (lower (names.push v) body).run nv = br at hBody ⊢
      rcases br with ⟨⟨bc, b⟩, nb⟩
      intro text h
      exact Statement.denotes_render_seq format arithmetic read inputs loads size load
        vc bc hValue hBody h
  | loop count initial body ih =>
      change let ((bc, next), _) := (lower
          ((names.push (.temporary (first + 1) : Name .index)).push
            (.temporary first : Name .scalar)) body).run (first + 2)
        ∀ {text : String}, render (.native format (fun x => (Literal.ofValue format x).bits))
          inputs (.loop (.temporary (first + 1)) (Atom.map names.get count)
            [(.temporary first, Atom.map names.get initial)] bc [(.temporary first, next)])
            loads = .ok text →
          Statement.Denotes format arithmetic inputs size load text
            (loads.run ((Statement.loop (.temporary (first + 1)) (Atom.map names.get count)
              [(.temporary first, Atom.map names.get initial)] bc
              [(.temporary first, next)]).eval arithmetic read))
      let bodyNames := (names.push (.temporary (first + 1) : Name .index)).push
        (.temporary first : Name .scalar)
      have hBodyNames : ∀ {s : Ty} (w : Var _ s), (bodyNames.get w).Before (first + 2) := by
        intro s w
        cases w with
        | zero => change first < first + 2; omega
        | succ w =>
            cases w with
            | zero => change first + 1 < first + 2; omega
            | succ w => exact Name.before_mono _ (by omega) (hNames w)
      have hBody := @ih bodyNames (first + 2) hBodyNames
      have hBounds := lower_bounds body bodyNames (first + 2) hBodyNames
      generalize hB : (lower bodyNames body).run (first + 2) = br at hBody hBounds ⊢
      rcases br with ⟨⟨bc, next⟩, nb⟩
      have hCounter : ¬ (Name.temporary (first + 1) : Name .index).Before first := by
        change ¬ first + 1 < first
        omega
      have hAcc : ¬ (Name.temporary first : Name .scalar).Before first := by
        change ¬ first < first
        omega
      -- Writing the counter or the accumulator leaves the bound unchanged, and a body run
      -- keeps the counter and the bound.
      intro text h
      apply Statement.denotes_render_loop format arithmetic read inputs loads size load
        (.temporary (first + 1)) (Atom.map names.get count)
        [(.temporary first, Atom.map names.get initial)] bc [(.temporary first, next)]
        _ _ _ hBody h
      · intro locals i
        cases count with
        | index value => rfl
        | var v =>
            exact Locals.get_set_fresh locals (.temporary (first + 1)) i
              (names.get v) (hNames v) hCounter
      · intro locals
        cases count with
        | index value => rfl
        | var v =>
            exact Locals.get_set_fresh locals (.temporary first)
              ((Atom.map names.get initial).eval locals.get) (names.get v) (hNames v) hAcc
      · intro locals i after hResult
        have hFrame := eval_frame arithmetic read bc (first + 2) hBounds.2.2
          (locals.set (.temporary (first + 1) : Name .index) i) after hResult
        constructor
        · rw [hFrame .index (.temporary (first + 1)) (by change first + 1 < first + 2; omega),
            Locals.get_set]
        · cases count with
          | index value => rfl
          | var v =>
              change (after.set (.temporary first : Name .scalar) (after.get next)).get
                (names.get v) = locals.get (names.get v)
              rw [Locals.get_set_fresh _ _ _ _ (hNames v) hAcc,
                hFrame .index (names.get v) (Name.before_mono _ (by omega) (hNames v)),
                Locals.get_set_fresh _ _ _ _ (hNames v) hCounter]

/-- **The checked emitter.** Text rendered with every read checked (`Loads.checked`) denotes the
named statements' evaluation itself, as `Statement.denotes_lower` gives at `loads := .checked`. -/
theorem Statement.denotes_lower_checked (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (inputs : Nat) (size : Nat → UInt64)
    (load : Nat → UInt64 → format.Value)
    (hRead : ∀ operand, operand < inputs → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {Γ : List Ty} {t : Ty} (block : Target.Block format.Value Γ t)
    (names : Names Γ) (first : Nat)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first) :
    let ((statement, _), _) := (lower names block).run first
    ∀ {text : String},
      render (.native format (fun x => (Literal.ofValue format x).bits))
        inputs statement .checked = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (statement.eval arithmetic read) :=
  Statement.denotes_lower format arithmetic read inputs .checked size load hRead block names first
    hNames

end TorchLean.Kernel.CUDA

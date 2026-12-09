/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Thread
public import TorchLean.CUDA.Kernel.Emit.Source
import TorchLean.CUDA.Kernel.Emit.Correctness

/-!
# CUDA emission for thread programs

A thread body is lowered to named statements (`TorchLean.Kernel.CUDA.Statement`): each binding is a
kernel expression lowered by `TorchLean.Kernel.CUDA.lower`, as `Kernel.CUDA.emit` lowers one, and
each loop over a tuple of scalars becomes a `Statement.loop` whose state lives in fresh locals.
Results are copied into fresh locals, so that the copies ending a loop step read the next state only
from locals the copies do not write. The kernel then stores the slots as the program's store says:
the `identity` store writes its one slot at the thread's index, a `masked` store computes every
slot's mask and address and stores the slots whose masks hold. `render` is the one renderer of
direct-read thread kernels, for every store, and takes the program's certificate of direct reads
(`Kernel.Thread.Program.Fits`); `denotes_source` gives its text the stores of `Program.run` under
that certificate alone, and `denotes_ofExpr` is its case of one expression (`Program.ofExpr`): the
text writes the expression's value at the thread's index. `source`, the launch builder into a fresh
output, is that text for a program with a certificate of a fresh output as well
(`Kernel.Thread.Program.Owns`), and `launch_owns` gives a launcher what both certificates state:
under the launch they cover, the guard passes and every output index is stored once.
-/

@[expose] public section

namespace TorchLean.Kernel.CUDA.Thread

open TorchLean.Kernel.CUDA TorchLean.Kernel

/-- The names of a tuple pushed onto a scope, component `0` newest. -/
def pushNames {Γ : List Ty} {t : Ty} : (n : Nat) → (Fin n → Name t) → Names Γ →
    Names (Kernel.Thread.tuple t n ++ Γ)
  | 0, _, names => names
  | n + 1, fresh, names => (pushNames n (fun i => fresh i.succ) names).push (fresh 0)

/-- Allocate `n` consecutive fresh locals. -/
def freshAll (t : Ty) (n : Nat) : Allocate (Fin n → Name t) := do
  let first ← get
  set (first + n)
  return fun i => .temporary (first + i.val)

end TorchLean.Kernel.CUDA.Thread

namespace TorchLean.Kernel.CUDA

/-- Statements one after the other. -/
def Statement.sequence {α : Type} (statements : List (Statement α)) : Statement α :=
  statements.foldr .seq .skip

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.CUDA.Thread

open TorchLean.Kernel.CUDA TorchLean.Kernel

/-- Lower a thread body to named statements, with its results in fresh locals. -/
def lower {α : Type} : {Γ : List Ty} → {n : Nat} → Names Γ → Kernel.Thread.Body α Γ n →
    Allocate (Statement α × (Fin n → Name .scalar))
  | _, n, names, .result values => do
      let results ← freshAll .scalar n
      return (Statement.sequence (List.ofFn fun i =>
        .assign ⟨results i, .copy (.var (names.get (values i)))⟩), results)
  | _, _, names, .bind value rest => do
      let (vc, v) ← TorchLean.Kernel.CUDA.lower names (Target.lower value)
      let (rc, results) ← lower (names.push v) rest
      return (.seq vc rc, results)
  | _, _, names, .loop (m := m) count initial step rest => do
      let (cc, c) ← TorchLean.Kernel.CUDA.lower names (Target.lower count)
      let state ← freshAll .scalar m
      let counter ← fresh .index
      let (sc, next) ← lower (pushNames m state (names.push counter)) step
      let (rc, results) ← lower (pushNames m state names) rest
      return (.seq cc (.seq (.loop counter (.var c)
        (List.ofFn fun j => (state j, .var (names.get (initial j)))) sc
        (List.ofFn fun j => (state j, next j))) rc), results)

/-! ## Allocation -/

/-- When the fresh names of a tuple and the names of the scope below it are all allocated before
`bound`, so is every name of the scope with the tuple pushed. -/
theorem pushNames_before {Γ : List Ty} {t : Ty} {n : Nat} (fresh : Fin n → Name t)
    (names : Names Γ) (bound : Nat) (hFresh : ∀ i, (fresh i).Before bound)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before bound) :
    ∀ {s : Ty} (v : Var (Kernel.Thread.tuple t n ++ Γ) s),
      ((pushNames n fresh names).get v).Before bound := by
  induction n generalizing Γ with
  | zero => exact hNames
  | succ n ih =>
      intro s v
      cases v with
      | zero => exact hFresh 0
      | succ v => exact ih (fun i => fresh i.succ) names (fun i => hFresh i.succ) hNames v

end TorchLean.Kernel.CUDA.Thread

namespace TorchLean.Kernel.CUDA

/-- A local outside the `n` temporaries allocated from `first`. -/
def Name.Outside (first n : Nat) {t : Ty} : Name t → Prop
  | .index => True
  | .temporary k => k < first ∨ first + n ≤ k

/-- A name allocated before `first` lies outside the temporaries allocated from `first`. -/
theorem Name.Outside.of_before {first n : Nat} {t : Ty} {name : Name t} (h : name.Before first) :
    Name.Outside first n name := by
  cases name with
  | index => trivial
  | temporary k => exact Or.inl h

/-- A name outside the `n` temporaries from `first` has a spelling different from each of them, so
writing them does not change it. -/
theorem Name.Outside.ne {first n : Nat} {t : Ty} {name : Name t} (h : Name.Outside first n name)
    {i : Nat} (hi : i < n) : name.render ≠ (Name.temporary (t := .scalar) (first + i)).render := by
  cases name with
  | index => exact Name.index_ne_temporary _
  | temporary k =>
      intro hk
      have := (Name.temporary_render_eq hk).2
      simp only [Name.Outside] at h
      omega

/-- A name outside the `n + 1` temporaries from `first` lies outside the `n` temporaries from `first
+ 1`. -/
theorem Name.Outside.succ {first n : Nat} {t : Ty} {name : Name t}
    (h : Name.Outside first (n + 1) name) : Name.Outside (first + 1) n name := by
  cases name with
  | index => trivial
  | temporary k => simp only [Name.Outside] at h ⊢; omega

/-- An atom reads only locals outside the `n` temporaries from `first`. -/
def Atom.Outside {α : Type} (first n : Nat) {t : Ty} : Atom α Name t → Prop
  | .var name => Name.Outside first n name
  | _ => True

/-- An atom outside the `n + 1` temporaries from `first` lies outside the `n` temporaries from
`first + 1`. -/
theorem Atom.Outside.succ {α : Type} {first n : Nat} {t : Ty} {atom : Atom α Name t}
    (h : Atom.Outside first (n + 1) atom) : Atom.Outside (first + 1) n atom := by
  cases atom with
  | var name => exact Name.Outside.succ h
  | _ => trivial

end TorchLean.Kernel.CUDA

namespace TorchLean.Kernel.CUDA.Thread

open TorchLean.Kernel.CUDA TorchLean.Kernel

/-- Pairing temporary `first + (i + 1)` with atom `i + 1` is pairing temporary `(first + 1) + i`
with it: the assignments after the first, renumbered from `first + 1`. -/
theorem ofFn_shift {α : Type} {n first : Nat} (atoms : Fin (n + 1) → Atom α Name .scalar) :
    (List.ofFn fun i : Fin n =>
      (Name.temporary (t := .scalar) (first + i.succ.val), atoms i.succ)) =
      List.ofFn fun i : Fin n => (Name.temporary (first + 1 + i.val), atoms i.succ) := by
  congr 1
  funext i
  rw [Fin.val_succ, show first + (i.val + 1) = first + 1 + i.val by omega]

/-- Assigning the temporaries from `first` keeps every other local. -/
theorem get_assignAll_outside {α : Type} {t : Ty} :
    ∀ (n first : Nat) (locals : Locals α) (atoms : Fin n → Atom α Name .scalar)
      (other : Name t), Name.Outside first n other →
      (Statement.assignAll locals
        (List.ofFn fun i => (Name.temporary (first + i.val), atoms i))).get other =
        locals.get other
  | 0, _, _, _, _, _ => rfl
  | n + 1, first, locals, atoms, other, h => by
      rw [List.ofFn_succ, Statement.assignAll, ofFn_shift,
        get_assignAll_outside n (first + 1) _ (fun i => atoms i.succ) other h.succ]
      exact Locals.get_set_of_ne _ _ _ _ (h.ne (Nat.zero_lt_succ n))

/-- Assigning the temporaries from `first` from atoms that read none of them gives each its
atom's value. -/
theorem get_assignAll_self {α : Type} :
    ∀ (n first : Nat) (locals : Locals α) (atoms : Fin n → Atom α Name .scalar),
      (∀ i, Atom.Outside first n (atoms i)) → ∀ (i : Fin n),
      (Statement.assignAll locals
        (List.ofFn fun i => (Name.temporary (first + i.val), atoms i))).get
          (Name.temporary (first + i.val)) = (atoms i).eval locals.get
  | 0, _, _, _, _, i => i.elim0
  | n + 1, first, locals, atoms, h, i => by
      rw [List.ofFn_succ, Statement.assignAll, ofFn_shift]
      rcases i with ⟨_ | i, hi⟩
      · rw [get_assignAll_outside n (first + 1) _ (fun i => atoms i.succ)
          (Name.temporary (t := .scalar) (first + 0)) (by simp only [Name.Outside]; omega)]
        exact Locals.get_set _ _ _
      · rw [show first + (i + 1) = first + 1 + (⟨i, Nat.lt_of_succ_lt_succ hi⟩ : Fin n).val by
          simp only; omega]
        rw [get_assignAll_self n (first + 1) _ (fun i => atoms i.succ)
          (fun j => (h j.succ).succ) ⟨i, Nat.lt_of_succ_lt_succ hi⟩]
        have hAtom := h ⟨i + 1, hi⟩
        change (atoms ⟨i + 1, hi⟩).eval _ = (atoms ⟨i + 1, hi⟩).eval locals.get
        cases hA : atoms ⟨i + 1, hi⟩ with
        | var name =>
            rw [hA] at hAtom
            exact Locals.get_set_of_ne _ _ _ _ (hAtom.ne (Nat.zero_lt_succ n))
        | _ => rfl

/-- A sequence of copies assigns its locals one after the other. -/
theorem eval_sequence_copies {α : Type} (arithmetic : Arithmetic α) (read : Reader α) :
    ∀ (copies : List (Name .scalar × Atom α Name .scalar)) (locals : Locals α),
      ((Statement.sequence (copies.map fun p => Statement.assign ⟨p.1, .copy p.2⟩)).eval arithmetic
        read locals).run = some (.ok (Statement.assignAll locals copies))
  | [], _ => rfl
  | (name, atom) :: rest, locals => by
      simp only [List.map_cons, Statement.sequence, List.foldr_cons]
      change ((Statement.assign ⟨name, .copy atom⟩).eval arithmetic read locals >>= _).run = _
      exact eval_sequence_copies arithmetic read rest _

/-- Lowering the results of a body allocates `n` fresh temporaries from `first` and copies result
`i` into temporary `first + i`. -/
theorem run_lower_result {α : Type} {Γ : List Ty} {n : Nat} (names : Names Γ)
    (values : Fin n → Var Γ .scalar) (first : Nat) :
    (lower names (Kernel.Thread.Body.result (α := α) values)).run first =
      ((Statement.sequence (List.ofFn fun i => .assign ⟨.temporary (first + i.val),
        .copy (.var (names.get (values i)))⟩), fun i => .temporary (first + i.val)), first + n) :=
  rfl

/-- Lowering a binding lowers its expression, then the rest with the expression's result name
pushed, and sequences the two. -/
theorem run_lower_bind {α : Type} {Γ : List Ty} {s : Ty} {n : Nat} (names : Names Γ)
    (value : Expr α Γ s) (rest : Kernel.Thread.Body α (s :: Γ) n) (first : Nat) :
    (lower names (.bind value rest)).run first =
      let ((vc, v), nv) := (TorchLean.Kernel.CUDA.lower names (Target.lower value)).run first
      let ((rc, results), finish) := (lower (names.push v) rest).run nv
      ((.seq vc rc, results), finish) :=
  rfl

/-- Lowering a loop lowers its count, allocates `m` state temporaries and the counter after it,
lowers the step under the state and the counter and the rest under the state, and emits the
count, the loop and the rest in sequence. -/
theorem run_lower_loop {α : Type} {Γ : List Ty} {m n : Nat} (names : Names Γ)
    (count : Expr α Γ .index) (initial : Fin m → Var Γ .scalar)
    (step : Kernel.Thread.Body α (Kernel.Thread.tuple .scalar m ++ .index :: Γ) m)
    (rest : Kernel.Thread.Body α (Kernel.Thread.tuple .scalar m ++ Γ) n) (first : Nat) :
    (lower names (.loop count initial step rest)).run first =
      let ((cc, c), nc) := (TorchLean.Kernel.CUDA.lower names (Target.lower count)).run first
      let ((sc, next), ns) := (lower (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) step).run (nc + m + 1)
      let ((rc, results), finish) :=
        (lower (pushNames m (fun i => .temporary (nc + i.val)) names) rest).run ns
      ((.seq cc (.seq (.loop (.temporary (nc + m)) (.var c)
        (List.ofFn fun j => (.temporary (nc + j.val), .var (names.get (initial j)))) sc
        (List.ofFn fun j => (.temporary (nc + j.val), next j))) rc), results), finish) :=
  rfl

/-- A sequence of statements that each write only locals from `first` on writes only locals from
`first` on. -/
theorem writesAfter_sequence {α : Type} {first : Nat} :
    ∀ (statements : List (Statement α)), (∀ s ∈ statements, Statement.WritesAfter first s) →
      Statement.WritesAfter first (Statement.sequence statements)
  | [], _ => trivial
  | s :: rest, h => ⟨h s List.mem_cons_self,
      writesAfter_sequence rest fun t ht => h t (List.mem_cons_of_mem _ ht)⟩

/-- Allocation advances, leaves the results in consecutive temporaries allocated by it, and writes
only fresh locals. -/
theorem lower_bounds {α : Type} {Γ : List Ty} {n : Nat} (body : Kernel.Thread.Body α Γ n)
    (names : Names Γ) (first : Nat)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first) :
    let ((statement, results), finish) := (lower names body).run first
    first ≤ finish ∧ (∃ k, (∀ i, results i = .temporary (k + i.val)) ∧ first ≤ k ∧ k + n ≤ finish) ∧
      Statement.WritesAfter first statement := by
  induction body generalizing first with
  | result values =>
      rw [run_lower_result]
      refine ⟨by omega, ⟨first, fun _ => rfl, Nat.le_refl _, Nat.le_refl _⟩, ?_⟩
      apply writesAfter_sequence
      intro s hs
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hs
      change ¬ first + i.val < first
      omega
  | bind value rest ih =>
      rw [run_lower_bind]
      have hValue := TorchLean.Kernel.CUDA.lower_bounds (Target.lower value) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower value)).run first = vr at hValue ⊢
      rcases vr with ⟨⟨vc, v⟩, nv⟩
      dsimp only at hValue ⊢
      have hRest := ih (names.push v) nv (fun w => by
        cases w with
        | zero => exact hValue.2.1
        | succ w => exact Name.before_mono _ hValue.1 (hNames w))
      generalize (lower (names.push v) rest).run nv = rr at hRest ⊢
      rcases rr with ⟨⟨rc, results⟩, finish⟩
      obtain ⟨h₁, ⟨k, hk, hk₁, hk₂⟩, h₃⟩ := hRest
      exact ⟨by omega, ⟨k, hk, by omega, hk₂⟩, hValue.2.2, Statement.writesAfter_mono rc hValue.1
          h₃⟩
  | @loop Γ m n count initial step rest ihStep ihRest =>
      rw [run_lower_loop]
      have hCount := TorchLean.Kernel.CUDA.lower_bounds (Target.lower count) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower count)).run first = cr at hCount ⊢
      rcases cr with ⟨⟨cc, c⟩, nc⟩
      dsimp only at hCount ⊢
      have hStep := ihStep (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) (nc + m + 1)
        (pushNames_before _ _ _ (fun i => by change nc + i.val < nc + m + 1; omega) (fun v => by
          cases v with
          | zero => change nc + m < nc + m + 1; omega
          | succ v => exact Name.before_mono _ (by omega) (hNames v)))
      generalize (lower (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) step).run (nc + m + 1) = sr at hStep ⊢
      rcases sr with ⟨⟨sc, next⟩, ns⟩
      obtain ⟨hs₁, -, hs₃⟩ := hStep
      have hRest := ihRest (pushNames m (fun i => .temporary (nc + i.val)) names) ns
        (pushNames_before _ _ _ (fun i => by change nc + i.val < ns; omega)
          (fun v => Name.before_mono _ (by omega) (hNames v)))
      simp only [StateT.run] at hRest ⊢
      generalize (lower (pushNames m (fun i => .temporary (nc + i.val)) names) rest) ns =
        rr at hRest ⊢
      rcases rr with ⟨⟨rc, results⟩, finish⟩
      obtain ⟨hr₁, ⟨k, hk, hk₁, hk₂⟩, hr₃⟩ := hRest
      refine ⟨by omega, ⟨k, hk, by omega, hk₂⟩, hCount.2.2, ?_, Statement.writesAfter_mono rc (by
          omega) hr₃⟩
      · refine ⟨fun p hp => ?_, fun p hp => ?_, by change ¬ nc + m < first; omega,
          Statement.writesAfter_mono sc (by omega) hs₃⟩
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
          change ¬ nc + j.val < first; omega
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
          change ¬ nc + j.val < first; omega

/-- Locals holding a tuple's values in its fresh names, over a represented scope, represent the
scope with the tuple pushed. -/
theorem pushNames_scope {α : Type} {Γ : List Ty} {t : Ty} {n : Nat} (fresh : Fin n → Name t)
    (names : Names Γ) (values : Fin n → t.Value α) (env : Env α Γ) (locals : Locals α)
    (hFresh : ∀ j, locals.get (fresh j) = values j)
    (hScope : ∀ {s : Ty} (v : Var Γ s), locals.get (names.get v) = env.get v) :
    ∀ {s : Ty} (v : Var (Kernel.Thread.tuple t n ++ Γ) s),
      locals.get ((pushNames n fresh names).get v) = (Env.slots n values env).get v
    := by
  induction n generalizing Γ with
  | zero => exact hScope
  | succ n ih =>
      intro s v
      cases v with
      | zero => exact hFresh 0
      | succ v =>
          exact ih (fun i => fresh i.succ) names (fun i => values i.succ) env
            (fun j => hFresh j.succ) hScope v

/-- **Lowering a thread body preserves it.** When the named locals represent the source scope,
the lowered statements leave the body's results in the result locals, and fail with the body's
failed read. Other initial locals are arbitrary. -/
theorem eval_lower {α : Type} {Γ : List Ty} {n : Nat} (body : Kernel.Thread.Body α Γ n)
    (names : Names Γ) (first : Nat) (locals : Locals α) (env : Env α Γ)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first)
    (hScope : ∀ {s : Ty} (v : Var Γ s), locals.get (names.get v) = env.get v)
    (arithmetic : Arithmetic α) (read : Reader α) :
    let ((statement, results), _) := (lower names body).run first
    (statement.eval arithmetic read locals).run.map
        (·.map fun after i => after.get (results i)) =
      some (body.eval arithmetic read env) := by
  induction body generalizing first locals with
  | @result Γ n values =>
      rw [run_lower_result]
      dsimp only
      have hList : (List.ofFn fun i => Statement.assign ⟨Name.temporary (first + i.val),
          .copy (.var (names.get (values i)))⟩ : List (Statement α)) =
          (List.ofFn fun i => (Name.temporary (first + i.val),
            (Atom.var (names.get (values i)) : Atom α Name .scalar))).map
            fun p => Statement.assign ⟨p.1, .copy p.2⟩ := by
        simp [List.map_ofFn, Function.comp_def]
      rw [hList, eval_sequence_copies]
      simp only [Option.map_some, Except.map, Kernel.Thread.Body.eval, Option.some.injEq,
        Except.ok.injEq]
      funext i
      rw [get_assignAll_self n first locals (fun j => .var (names.get (values j)))
        (fun j => Name.Outside.of_before (hNames (values j))) i]
      exact hScope (values i)
  | bind value rest ih =>
      rw [run_lower_bind]
      have hValue := TorchLean.Kernel.CUDA.eval_lower (Target.lower value) names
          first locals env hNames
          hScope
        arithmetic read
      have hBounds := TorchLean.Kernel.CUDA.lower_bounds (Target.lower value) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower value)).run first = vr
        at hValue hBounds ⊢
      rcases vr with ⟨⟨vc, v⟩, nv⟩
      dsimp only at hValue hBounds ⊢
      rw [Target.eval_lower] at hValue
      cases hx : value.eval arithmetic read env with
      | error error =>
          rw [hx] at hValue
          have hEval := eq_error_of_map _ _ _ hValue
          simp only [Kernel.Thread.Body.eval, hx]
          change (((vc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval]
          rfl
      | ok x =>
          rw [hx] at hValue
          obtain ⟨after, hEval, hStored⟩ := exists_eq_ok_of_map _ _ _ hValue
          have hRest := ih (names.push v) nv after (env.push x)
            (fun w => by
              cases w with
              | zero => exact hBounds.2.1
              | succ w => exact Name.before_mono _ hBounds.1 (hNames w))
            (fun w => by
              cases w with
              | zero => exact hStored
              | succ w =>
                  change after.get (names.get w) = env.get w
                  rw [Statement.eval_frame arithmetic read vc first hBounds.2.2 locals after hEval _
                    (names.get w) (hNames w)]
                  exact hScope w)
          generalize (lower (names.push v) rest).run nv = rr at hRest ⊢
          rcases rr with ⟨⟨rc, results⟩, finish⟩
          simp only [Statement.eval, Kernel.Thread.Body.eval, hx]
          change (((vc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval]
          exact hRest
  | @loop Γ m n count initial step rest ihStep ihRest =>
      rw [run_lower_loop]
      have hCount := TorchLean.Kernel.CUDA.eval_lower (Target.lower count) names
          first locals env hNames
          hScope
        arithmetic read
      have hCountBounds :=
          TorchLean.Kernel.CUDA.lower_bounds (Target.lower count) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower count)).run first = cr
        at hCount hCountBounds ⊢
      rcases cr with ⟨⟨cc, c⟩, nc⟩
      dsimp only at hCount hCountBounds ⊢
      rw [Target.eval_lower] at hCount
      have hFirst : first ≤ nc := hCountBounds.1
      -- The step body, lowered after the state locals and the counter.
      have hStepNames : ∀ {s : Ty} (v : Var (Kernel.Thread.tuple .scalar m ++ .index :: Γ) s),
          ((pushNames m (fun i => .temporary (nc + i.val))
            (names.push (.temporary (nc + m)))).get v).Before (nc + m + 1) :=
        pushNames_before _ _ _ (fun i => by change nc + i.val < nc + m + 1; omega) (fun v => by
          cases v with
          | zero => change nc + m < nc + m + 1; omega
          | succ v => exact Name.before_mono _ (by omega) (hNames v))
      have hStepBounds := lower_bounds step _ (nc + m + 1) hStepNames
      have hStepEval := fun l e hl => ihStep (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) (nc + m + 1) l e hStepNames hl
      generalize hS : (lower (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) step).run (nc + m + 1) = sr at hStepBounds hStepEval ⊢
      rcases sr with ⟨⟨sc, next⟩, ns⟩
      obtain ⟨hs₁, hs₂, hs₃⟩ := hStepBounds
      dsimp only at hStepEval
      cases hN : count.eval arithmetic read env with
      | error error =>
          rw [hN] at hCount
          have hEval := eq_error_of_map _ _ _ hCount
          simp only [Kernel.Thread.Body.eval, hN]
          change (((cc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval]
          rfl
      | ok N =>
          rw [hN] at hCount
          obtain ⟨afterC, hEvalC, hStoredC⟩ := exists_eq_ok_of_map _ _ _ hCount
          have hScopeC : ∀ {s : Ty} (v : Var Γ s), afterC.get (names.get v) = env.get v := by
            intro s v
            rw [Statement.eval_frame arithmetic read cc first hCountBounds.2.2 locals afterC hEvalC
                _
              (names.get v) (hNames v)]
            exact hScope v
          have hOut : ∀ {s : Ty} (v : Var Γ s), Name.Outside nc m (names.get v) :=
            fun v => Name.Outside.of_before (Name.before_mono _ hFirst (hNames v))
          have hNext : ∀ j, Atom.Outside nc m (Atom.var (α := α) (next j)) := by
            intro j
            obtain ⟨k, hk, hk₁, -⟩ := hs₂
            change Name.Outside nc m (next j)
            rw [hk j]
            simp only [Name.Outside]
            omega
          have hCopies : Statement.copying
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j)) =
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar),
                (Atom.var (next j) : Atom α Name .scalar))) := by
            simp [Statement.copying, List.map_ofFn, Function.comp_def]
          let project : Locals α → Fin m → α :=
            fun l j => l.get (Name.temporary (t := .scalar) (nc + j.val))
          let copy : Locals α → Locals α := fun after => Statement.assignAll after
            (Statement.copying
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j)))
          let invariant : Locals α → Prop :=
            fun l => ∀ {s : Ty} (v : Var Γ s), l.get (names.get v) = env.get v
          let initialPairs : List (Name .scalar × Atom α Name .scalar) :=
            List.ofFn fun j => (.temporary (nc + j.val), .var (names.get (initial j)))
          let start := Statement.assignAll afterC initialPairs
          let counter : Name .index := .temporary (nc + m)
          have hCounter : ¬ counter.Before nc := by change ¬ nc + m < nc; omega
          have hProjectCopy : ∀ after, project (copy after) = fun j => after.get (next j) := by
            intro after
            funext j
            simp only [project, copy, hCopies]
            exact get_assignAll_self m nc after (fun j => .var (next j)) hNext j
          -- One step of the loop is one step of the body.
          have hBody : ∀ (i : UInt64) (l : Locals α), invariant l →
              (sc.eval arithmetic read (l.set counter i)).run.map
                (·.map fun after => project (copy after)) =
              some ((fun i state => step.eval arithmetic read
                (Env.slots m state (env.push i))) i (project l)) := by
            intro i l hl
            have h := hStepEval (l.set counter i)
              (Env.slots m (project l) (env.push i))
              (pushNames_scope _ _ _ _ _
                (fun j => by
                  rw [Locals.get_set_fresh (first := nc + m) _ _ _ _
                    (by change nc + j.val < nc + m; omega) (by change ¬ nc + m < nc + m; omega)])
                (fun w => by
                  cases w with
                  | zero => exact Locals.get_set _ _ _
                  | succ w =>
                      change (l.set counter i).get (names.get w) = env.get w
                      rw [Locals.get_set_fresh _ _ _ _ (Name.before_mono _ hFirst (hNames w))
                          hCounter]
                      exact hl w))
            simp only [hProjectCopy]
            exact h
          have hStepFrame : ∀ (i : UInt64) (l after : Locals α),
              (sc.eval arithmetic read (l.set counter i)).run = some (.ok after) →
              Locals.Frame nc l (copy after) := by
            intro i l after hRun t other hOther
            have hCopyFrame := Statement.assignAll_frame nc after (Statement.copying
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j)))
              (fun p hp => by
                obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
                obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hq
                change ¬ nc + j.val < nc; omega) t other hOther
            rw [hCopyFrame, Statement.eval_frame arithmetic read sc nc (Statement.writesAfter_mono
                sc (by omega) hs₃)
              _ after hRun t other hOther, Locals.get_set_fresh _ _ _ _ hOther hCounter]
          have hNextInv : ∀ (i : UInt64) (l after : Locals α), invariant l →
              (sc.eval arithmetic read (l.set counter i)).run = some (.ok after) →
              invariant (copy after) := by
            intro i l after hl hRun s v
            rw [hStepFrame i l after hRun _ (names.get v) (Name.before_mono _ hFirst (hNames v))]
            exact hl v
          have hStart : invariant start := by
            intro s v
            simp only [start, initialPairs]
            rw [get_assignAll_outside m nc afterC _ (names.get v) (hOut v)]
            exact hScopeC v
          have hStartProject : project start = fun j => env.get (initial j) := by
            funext j
            simp only [project, start, initialPairs]
            rw [get_assignAll_self m nc afterC (fun j => .var (names.get (initial j)))
              (fun j => hOut (initial j)) j]
            exact hScopeC (initial j)
          have hSteps := Statement.steps_get_eq_iterate (sc.eval arithmetic read) copy project
            (fun i state => step.eval arithmetic read
              (Env.slots m state (env.push i))) invariant counter N hBody
            hNextInv N.toNat 0 start hStart (by simp)
          rw [hStartProject] at hSteps
          have hLoop : ((Statement.loop counter (.var c) initialPairs sc
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j))).eval
                arithmetic read afterC) =
              Statement.steps (sc.eval arithmetic read) copy counter N N.toNat 0
                start := by
            simp only [Statement.eval, Atom.eval, hStoredC]
            rfl
          simp only [Kernel.Thread.Body.eval, hN]
          change (((cc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEvalC]
          change ((((Statement.loop counter (.var c) initialPairs sc
              (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j))).eval
                arithmetic read afterC).run >>= _).map _) = _
          rw [hLoop]
          cases hIt : iterate (fun i state => step.eval arithmetic read
              (Env.slots m state (env.push i))) N.toNat 0
              (fun j => env.get (initial j)) with
          | error error =>
              rw [hIt] at hSteps
              rw [eq_error_of_map _ _ _ hSteps]
              simp only [bind, Except.bind, hIt]
              rfl
          | ok final =>
              rw [hIt] at hSteps
              obtain ⟨lFinal, hRun, hProj⟩ := exists_eq_ok_of_map _ _ _ hSteps
              have hFinalFrame := Statement.steps_frame nc (sc.eval arithmetic read)
                (fun before after h => Statement.eval_frame arithmetic read sc nc
                  (Statement.writesAfter_mono sc (by omega) hs₃) before after h) copy
                (fun l t other hOther => Statement.assignAll_frame nc l (Statement.copying
                  (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j)))
                  (fun p hp => by
                    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
                    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hq
                    change ¬ nc + j.val < nc; omega) t other hOther)
                counter N hCounter N.toNat 0 start lFinal hRun
              have hRestNames : ∀ {s : Ty} (v : Var (Kernel.Thread.tuple .scalar m ++ Γ) s),
                  ((pushNames m (fun i => .temporary (nc + i.val)) names).get v).Before ns :=
                pushNames_before _ _ _ (fun i => by change nc + i.val < ns; omega)
                  (fun v => Name.before_mono _ (by omega) (hNames v))
              have hRest := ihRest (pushNames m (fun i => .temporary (nc + i.val)) names) ns lFinal
                (Env.slots m final env) hRestNames
                (pushNames_scope _ _ _ _ _ (fun j => congrFun hProj j)
                  (fun v => by
                    rw [hFinalFrame _ (names.get v) (Name.before_mono _ hFirst (hNames v))]
                    exact hStart v))
              simp only [StateT.run] at hRest ⊢
              generalize (lower (pushNames m (fun i => .temporary (nc + i.val)) names) rest)
                ns = rr at hRest ⊢
              rcases rr with ⟨⟨rc, results⟩, finish⟩
              dsimp only at hRest ⊢
              change (((Statement.steps (sc.eval arithmetic read) copy counter N N.toNat 0
                start).run >>= _).map _) = _
              rw [hRun]
              simp only [bind, Except.bind, hIt]
              exact hRest

/-! ## Masked lists -/

/-- The masks and addresses of the listed items, one item after the other, over the scope
`names`; with each item and the names of its mask and address. -/
def lowerMasked {α ι : Type} {Γ : List Ty} (names : Names Γ) (mask : ι → Expr α Γ .predicate)
    (address : ι → Expr α Γ .index) :
    List ι → Allocate (Statement α × List (ι × Name .predicate × Name .index))
  | [] => return (.skip, [])
  | i :: rest => do
      let (mc, m) ← TorchLean.Kernel.CUDA.lower names (Target.lower (mask i))
      let (ac, a) ← TorchLean.Kernel.CUDA.lower names (Target.lower (address i))
      let (rc, items) ← lowerMasked names mask address rest
      return (.seq mc (.seq ac rc), (i, m, a) :: items)

/-- The stores the locals describe: each listed slot whose mask holds, in order. -/
def storesOf {α : Type} (slots : List (Name .predicate × Name .index × Name .scalar))
    (locals : Locals α) : List (UInt64 × α) :=
  slots.filterMap fun slot =>
    if locals.get slot.1 then some (locals.get slot.2.1, locals.get slot.2.2) else none

/-- The conditional stores of a thread, in slot order. -/
def storeLines : List (Name .predicate × Name .index × Name .scalar) → String
  | [] => ""
  | (mask, address, value) :: rest =>
      s!"if ({mask.render}) output[{address.render}] = {value.render};\n" ++ storeLines rest

/-- Lower the stores of slots whose values are in the locals `values`: the statements that compute
their masks and addresses, the text of the stores, and what they store from the final locals. The
`identity` store has no statements and writes its one slot at the thread's index. -/
def lowerStore {α : Type} : {slots : Nat} → {β : Type} → Kernel.Thread.Store α slots β →
    (Fin slots → Name .scalar) → Allocate (Statement α × String × (Locals α → β))
  | _, _, .identity, values =>
      return (.skip, s!"output[index] = {(values 0).render};\n",
        fun after => some (after.get (values 0)))
  | slots, _, .masked mask address, values => do
      let (sc, items) ← lowerMasked Names.output mask address (List.finRange slots)
      let named := items.map fun x => (x.2.1, x.2.2, values x.1)
      return (sc, storeLines named, storesOf named)

/-- A thread program's statements: its body, then those of its stores; with the text of the
stores and what they store from the final locals. -/
def lowerProgram {α β : Type} (p : Kernel.Thread.Program α β) :
    Allocate (Statement α × String × (Locals α → β)) := do
  let (bc, values) ← lower Names.output p.body
  let (sc, text, stores) ← lowerStore p.store values
  return (.seq bc sc, text, stores)

/-- The masks and addresses the locals hold for the listed items. -/
def maskedOf {α ι : Type} (items : List (ι × Name .predicate × Name .index)) (locals : Locals α) :
    List (Bool × UInt64 × ι) :=
  items.map fun x => (locals.get x.2.1, locals.get x.2.2, x.1)

/-- The stores of the slots `items` describe, values in the names `value`, are the masked stores
of their masks, addresses and values. -/
theorem storesOf_map {α ι : Type} (items : List (ι × Name .predicate × Name .index))
    (value : ι → Name .scalar) (locals : Locals α) :
    storesOf (items.map fun x => (x.2.1, x.2.2, value x.1)) locals =
      Kernel.Thread.masked (maskedOf items locals) fun a i => (a, locals.get (value i)) := by
  simp only [storesOf, Kernel.Thread.masked, maskedOf, List.filterMap_map]
  rfl

/-- Lowering the masks and addresses of a nonempty list lowers the first item's mask, then its
address, then the rest, and sequences them. -/
theorem run_lowerMasked_cons {α ι : Type} {Γ : List Ty} (names : Names Γ)
    (mask : ι → Expr α Γ .predicate) (address : ι → Expr α Γ .index) (i : ι) (rest : List ι)
    (first : Nat) :
    (lowerMasked names mask address (i :: rest)).run first =
      let ((mc, m), n₁) := (TorchLean.Kernel.CUDA.lower names (Target.lower (mask i))).run first
      let ((ac, a), n₂) := (TorchLean.Kernel.CUDA.lower names (Target.lower (address i))).run n₁
      let ((rc, items), n₃) := (lowerMasked names mask address rest).run n₂
      ((.seq mc (.seq ac rc), (i, m, a) :: items), n₃) :=
  rfl

/-- Lowering masks and addresses advances the allocation and writes only locals allocated by it,
when the scope's names are allocated before it. -/
theorem lowerMasked_bounds {α ι : Type} {Γ : List Ty} (names : Names Γ)
    (mask : ι → Expr α Γ .predicate) (address : ι → Expr α Γ .index) :
    ∀ (l : List ι) (first : Nat), (∀ {t : Ty} (v : Var Γ t), (names.get v).Before first) →
      let ((statement, _), finish) := (lowerMasked names mask address l).run first
      first ≤ finish ∧ Statement.WritesAfter first statement
  | [], _, _ => ⟨Nat.le_refl _, trivial⟩
  | i :: rest, first, hb => by
      rw [run_lowerMasked_cons]
      have hm := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (mask i)) names first hb
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (mask i))).run first = mr at hm ⊢
      rcases mr with ⟨⟨mc, m⟩, n₁⟩
      dsimp only at hm ⊢
      have ha := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (address i)) names n₁
        (fun v => Name.before_mono _ hm.1 (hb v))
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (address i))).run n₁ = ar at ha ⊢
      rcases ar with ⟨⟨ac, a⟩, n₂⟩
      dsimp only at ha ⊢
      have hr := lowerMasked_bounds names mask address rest n₂
        (fun v => Name.before_mono _ (Nat.le_trans hm.1 ha.1) (hb v))
      generalize (lowerMasked names mask address rest).run n₂ = rr at hr ⊢
      rcases rr with ⟨⟨rc, items⟩, n₃⟩
      exact ⟨by omega, hm.2.2, Statement.writesAfter_mono ac hm.1 ha.2.2,
        Statement.writesAfter_mono rc (by omega) hr.2⟩

/-- **The statements of a masked list compute its masks and addresses.** When the named locals
represent the scope, they leave each item's mask and address in its names, and fail with the
first failed read. -/
theorem eval_lowerMasked {α ι : Type} {Γ : List Ty} (names : Names Γ)
    (mask : ι → Expr α Γ .predicate) (address : ι → Expr α Γ .index)
    (arithmetic : Arithmetic α) (read : Reader α) (env : Env α Γ) :
    ∀ (l : List ι) (first : Nat) (locals : Locals α),
      (∀ {t : Ty} (v : Var Γ t), (names.get v).Before first) →
      (∀ {t : Ty} (v : Var Γ t), locals.get (names.get v) = env.get v) →
      let ((statement, items), _) := (lowerMasked names mask address l).run first
      (statement.eval arithmetic read locals).run.map (·.map (maskedOf items)) =
        some (Kernel.Thread.evalMasked arithmetic read env mask address l)
  | [], _, _, _, _ => rfl
  | i :: rest, first, locals, hNames, hScope => by
      rw [run_lowerMasked_cons]
      have hm := TorchLean.Kernel.CUDA.eval_lower (Target.lower (mask i)) names
          first locals env hNames
          hScope
        arithmetic read
      have hmb := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (mask i)) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (mask i))).run
          first = mr at hm hmb ⊢
      rcases mr with ⟨⟨mc, m⟩, n₁⟩
      dsimp only at hm hmb ⊢
      rw [Target.eval_lower] at hm
      rw [Kernel.Thread.evalMasked, List.mapM_cons]
      simp only [bind, Except.bind]
      cases hM : (mask i).eval arithmetic read env with
      | error error =>
          rw [hM] at hm
          change (((mc.eval arithmetic read locals).run >>= _).map _) = _
          rw [eq_error_of_map _ _ _ hm]
          rfl
      | ok mv =>
          rw [hM] at hm
          obtain ⟨after₁, hEval₁, hStored₁⟩ := exists_eq_ok_of_map _ _ _ hm
          have hFrame₁ := Statement.eval_frame arithmetic read mc first hmb.2.2 locals after₁ hEval₁
          have hNames₁ : ∀ {t : Ty} (v : Var Γ t), (names.get v).Before n₁ :=
            fun v => Name.before_mono _ hmb.1 (hNames v)
          have hScope₁ : ∀ {t : Ty} (v : Var Γ t), after₁.get (names.get v) = env.get v :=
            fun v => by rw [hFrame₁ _ _ (hNames v)]; exact hScope v
          have ha := TorchLean.Kernel.CUDA.eval_lower (Target.lower (address i)) names n₁ after₁ env
              hNames₁
            hScope₁ arithmetic read
          have hab := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (address i)) names n₁ hNames₁
          generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (address i))).run n₁ =
              ar at ha hab ⊢
          rcases ar with ⟨⟨ac, a⟩, n₂⟩
          dsimp only at ha hab ⊢
          rw [Target.eval_lower] at ha
          change (((mc.eval arithmetic read locals).run >>= _).map _) = _
          rw [hEval₁]
          change ((((ac.eval arithmetic read after₁).run >>= _)).map _) = _
          cases hA : (address i).eval arithmetic read env with
          | error error =>
              rw [hA] at ha
              rw [eq_error_of_map _ _ _ ha]
              rfl
          | ok av =>
              rw [hA] at ha
              obtain ⟨after₂, hEval₂, hStored₂⟩ := exists_eq_ok_of_map _ _ _ ha
              have hFrame₂ := Statement.eval_frame arithmetic read ac n₁ hab.2.2 after₁ after₂
                  hEval₂
              rw [hEval₂]
              have hNames₂ : ∀ {t : Ty} (v : Var Γ t), (names.get v).Before n₂ :=
                fun v => Name.before_mono _ hab.1 (hNames₁ v)
              have hRest := eval_lowerMasked names mask address arithmetic read env rest n₂ after₂
                hNames₂ (fun v => by rw [hFrame₂ _ _ (hNames₁ v)]; exact hScope₁ v)
              have hrb := lowerMasked_bounds names mask address rest n₂ hNames₂
              simp only [StateT.run] at hRest hrb ⊢
              generalize (lowerMasked names mask address rest) n₂ = rr at hRest hrb ⊢
              rcases rr with ⟨⟨rc, items⟩, n₃⟩
              dsimp only at hRest hrb ⊢
              change Option.map _ (rc.eval arithmetic read after₂).run = _
              cases hR : Kernel.Thread.evalMasked arithmetic read env mask address rest with
              | error error =>
                  rw [hR] at hRest
                  rw [eq_error_of_map _ _ _ hRest]
                  change _ = some
                    (Kernel.Thread.evalMasked arithmetic read env mask address rest >>= _)
                  rw [hR]
                  rfl
              | ok xs =>
                  rw [hR] at hRest
                  obtain ⟨final, hFinal, hxs⟩ := exists_eq_ok_of_map _ _ _ hRest
                  have hFrame₃ := Statement.eval_frame arithmetic read rc n₂ hrb.2 after₂ final
                      hFinal
                  rw [hFinal]
                  change _ = some
                    (Kernel.Thread.evalMasked arithmetic read env mask address rest >>= _)
                  rw [hR]
                  simp only [Option.map_some, Except.map, maskedOf, List.map_cons]
                  rw [hFrame₃ _ _ (Name.before_mono _ hab.1 hmb.2.1), hFrame₃ _ _ hab.2.1,
                    hFrame₂ _ _ hmb.2.1, hStored₁, hStored₂]
                  simp only [maskedOf] at hxs
                  rw [hxs]
                  rfl

/-- Lowering a masked store lowers each slot's mask and address under the output scope. -/
theorem run_lowerStore_masked {α : Type} {slots : Nat}
    (mask : Fin slots → Expr α [.index] .predicate) (address : Fin slots → Expr α [.index] .index)
    (values : Fin slots → Name .scalar) (first : Nat) :
    (lowerStore (.masked mask address) values).run first =
      let ((sc, items), n) :=
        (lowerMasked Names.output mask address (List.finRange slots)).run first
      let named := items.map fun x => (x.2.1, x.2.2, values x.1)
      ((sc, storeLines named, storesOf named), n) :=
  rfl

/-- **A store's statements compute its stores.** Run from locals whose index local is the thread
index and whose `values` hold the slot values `results`, named before the allocation starts, the
statements describe exactly the stores of `Store.run`, and fail with its failed read. -/
theorem eval_lowerStore {α β : Type} {slots : Nat} (store : Kernel.Thread.Store α slots β)
    (values : Fin slots → Name .scalar) (arithmetic : Arithmetic α) (read : Reader α)
    (index : UInt64) (results : Fin slots → α) (first : Nat) (locals : Locals α)
    (hIndex : locals.get .index = index) (hBefore : ∀ s, (values s).Before first)
    (hValues : ∀ s, locals.get (values s) = results s) :
    let ((statement, _, stores), _) := (lowerStore store values).run first
    (statement.eval arithmetic read locals).run.map (·.map stores) =
      some (store.run arithmetic read index results) := by
  cases store with
  | identity =>
      exact congrArg (fun v : α => (some (.ok (some v)) : Option (Except Error (Option α))))
        (hValues 0)
  | masked mask address =>
      rw [run_lowerStore_masked]
      have hMasks := eval_lowerMasked Names.output mask address arithmetic read
        (Env.output index) (List.finRange slots) first locals (Names.output_before first)
        (Names.output_scope hIndex)
      have hmb := lowerMasked_bounds Names.output mask address (List.finRange slots) first
        (Names.output_before first)
      generalize (lowerMasked Names.output mask address (List.finRange slots)).run first = sr
        at hMasks hmb ⊢
      rcases sr with ⟨⟨sc, items⟩, n⟩
      dsimp only at hMasks hmb ⊢
      simp only [Kernel.Thread.Store.run]
      cases hX : Kernel.Thread.evalMasked arithmetic read (Env.output index) mask address
          (List.finRange slots) with
      | error error =>
          rw [hX] at hMasks
          rw [eq_error_of_map _ _ _ hMasks]
          rfl
      | ok xs =>
          rw [hX] at hMasks
          obtain ⟨final, hFinal, hxs⟩ := exists_eq_ok_of_map _ _ _ hMasks
          have hFrame := Statement.eval_frame arithmetic read sc first hmb.2 locals final hFinal
          rw [hFinal]
          simp only [Option.map_some, Except.map, bind, Except.bind, pure, Except.pure,
            storesOf_map, hxs]
          congr 3
          funext a s
          rw [hFrame _ _ (hBefore s), hValues s]

/-- Lowering a thread program lowers its body under the output scope, then its stores, and
sequences the two. -/
theorem run_lowerProgram {α β : Type} (p : Kernel.Thread.Program α β) (first : Nat) :
    (lowerProgram p).run first =
      let ((bc, values), n₁) := (lower Names.output p.body).run first
      let ((sc, text, stores), n₂) := (lowerStore p.store values).run n₁
      ((.seq bc sc, text, stores), n₂) :=
  rfl

/-- **The program's statements compute its stores.** Run from any locals whose index local is
the thread index, the statements describe exactly the stores of `Program.run`, and fail with its
failed read. -/
theorem eval_lowerProgram {α β : Type} (p : Kernel.Thread.Program α β)
    (arithmetic : Arithmetic α) (read : Reader α) (index : UInt64) (locals : Locals α)
    (hIndex : locals.get .index = index) :
    let ((statement, _, stores), _) := (lowerProgram p).run 0
    (statement.eval arithmetic read locals).run.map (·.map stores) =
      some (p.run arithmetic read index) := by
  rw [run_lowerProgram]
  have hBody := eval_lower p.body Names.output 0 locals _ (Names.output_before 0)
    (Names.output_scope hIndex) arithmetic read
  have hBounds := lower_bounds p.body Names.output 0 (Names.output_before 0)
  generalize (lower Names.output p.body).run 0 = br at hBody hBounds ⊢
  rcases br with ⟨⟨bc, values⟩, n₁⟩
  dsimp only at hBody hBounds ⊢
  unfold Kernel.Thread.Program.run
  cases hB : p.body.eval arithmetic read (Env.output index) with
  | error error =>
      rw [hB] at hBody
      change (((bc.eval arithmetic read locals).run >>= _).map _) = _
      rw [eq_error_of_map _ _ _ hBody]
      rfl
  | ok results =>
      rw [hB] at hBody
      obtain ⟨after, hEval, hValues⟩ := exists_eq_ok_of_map _ _ _ hBody
      have hFrame := Statement.eval_frame arithmetic read bc 0 hBounds.2.2 locals after hEval
      obtain ⟨k, hk, -, hk₂⟩ := hBounds.2.1
      have hStore := eval_lowerStore p.store values arithmetic read index results n₁ after
        (by rw [hFrame .index .index trivial]; exact hIndex)
        (fun s => by rw [hk s]; change k + s.val < n₁; omega) (fun s => congrFun hValues s)
      generalize (lowerStore p.store values).run n₁ = sr at hStore ⊢
      rcases sr with ⟨⟨sc, text, stores⟩, n₂⟩
      dsimp only at hStore ⊢
      change (((bc.eval arithmetic read locals).run >>= _).map _) = _
      rw [hEval]
      exact hStore

/-! ## Text -/

section Text

variable (format : Format) (arithmetic : Arithmetic format.Value) (read : Reader format.Value)
  (inputs : Nat) (loads : Loads) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)

/-- Rendering statements one after the other composes their text semantics. -/
theorem denotes_render_sequence :
    ∀ (statements : List (Statement format.Value)),
      (∀ st ∈ statements, ∀ {text : String},
        Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs st
            loads = .ok text →
        Statement.Denotes format arithmetic inputs size load text
          (loads.run (st.eval arithmetic read))) →
      ∀ {text : String},
        Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs
          (Statement.sequence statements) loads = .ok text →
        Statement.Denotes format arithmetic inputs size load text
          (loads.run ((Statement.sequence statements).eval arithmetic read))
  | [], _, text, h => by
      change Except.ok "" = Except.ok text at h
      cases h
      exact Statement.denotes_render_skip format arithmetic read inputs loads size load
  | st :: rest, hAll, text, h =>
      Statement.denotes_render_seq format arithmetic read inputs loads size load st
        (Statement.sequence rest) (hAll st List.mem_cons_self)
        (denotes_render_sequence rest fun st' hst' => hAll st' (List.mem_cons_of_mem _ hst')) h

variable (hRead : ∀ operand, operand < inputs → ∀ index,
  read operand index = if index ≥ size operand then
    .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
include hRead

/-- **The text of a lowered thread body has its named semantics**, in either read mode. -/
theorem denotes_lower {Γ : List Ty} {n : Nat} (body : Kernel.Thread.Body format.Value Γ n)
    (names : Names Γ) (first : Nat)
    (hNames : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before first) :
    let ((statement, _), _) := (lower names body).run first
    ∀ {text : String},
      Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs statement
        loads = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (statement.eval arithmetic read)) := by
  induction body generalizing first with
  | @result Γ n values =>
      rw [run_lower_result]
      intro text h
      apply denotes_render_sequence format arithmetic read inputs loads size load _ _ h
      intro st hst text' h'
      obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hst
      exact Statement.denotes_render_assign format arithmetic read inputs loads size load hRead
        _ h'
  | bind value rest ih =>
      rw [run_lower_bind]
      have hValue := @Statement.denotes_lower format arithmetic read inputs loads size load hRead
        _ _ (Target.lower value) names first hNames
      have hBounds := TorchLean.Kernel.CUDA.lower_bounds (Target.lower value) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower value)).run first = vr
        at hValue hBounds ⊢
      rcases vr with ⟨⟨vc, v⟩, nv⟩
      dsimp only at hValue hBounds ⊢
      have hRest := @ih (names.push v) nv (fun w => by
        cases w with
        | zero => exact hBounds.2.1
        | succ w => exact Name.before_mono _ hBounds.1 (hNames w))
      generalize (lower (names.push v) rest).run nv = rr at hRest ⊢
      rcases rr with ⟨⟨rc, results⟩, finish⟩
      intro text h
      exact Statement.denotes_render_seq format arithmetic read inputs loads size load vc rc
        hValue hRest h
  | @loop Γ m n count initial step rest ihStep ihRest =>
      rw [run_lower_loop]
      have hCount := @Statement.denotes_lower format arithmetic read inputs loads size load hRead
        _ _ (Target.lower count) names first hNames
      have hCountBounds :=
          TorchLean.Kernel.CUDA.lower_bounds (Target.lower count) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower count)).run first = cr
        at hCount hCountBounds ⊢
      rcases cr with ⟨⟨cc, c⟩, nc⟩
      dsimp only at hCount hCountBounds ⊢
      have hStepNames : ∀ {s : Ty} (v : Var (Kernel.Thread.tuple .scalar m ++ .index :: Γ) s),
          ((pushNames m (fun i => .temporary (nc + i.val))
            (names.push (.temporary (nc + m)))).get v).Before (nc + m + 1) :=
        pushNames_before _ _ _ (fun i => by change nc + i.val < nc + m + 1; omega) (fun v => by
          cases v with
          | zero => change nc + m < nc + m + 1; omega
          | succ v => exact Name.before_mono _ (by omega) (hNames v))
      have hStep := @ihStep _ (nc + m + 1) hStepNames
      have hStepBounds := lower_bounds step _ (nc + m + 1) hStepNames
      generalize (lower (pushNames m (fun i => .temporary (nc + i.val))
        (names.push (.temporary (nc + m)))) step).run (nc + m + 1) = sr at hStep hStepBounds ⊢
      rcases sr with ⟨⟨sc, next⟩, ns⟩
      obtain ⟨hs₁, -, hs₃⟩ := hStepBounds
      have hRest := @ihRest (pushNames m (fun i => .temporary (nc + i.val)) names) ns
        (pushNames_before _ _ _ (fun i => by change nc + i.val < ns; omega)
          (fun v => Name.before_mono _ (by omega) (hNames v)))
      simp only [StateT.run] at hRest ⊢
      generalize (lower (pushNames m (fun i => .temporary (nc + i.val)) names) rest) ns =
        rr at hRest ⊢
      rcases rr with ⟨⟨rc, results⟩, finish⟩
      dsimp only at hRest ⊢
      let counter : Name .index := .temporary (nc + m)
      have hCounter : ¬ counter.Before nc := by change ¬ nc + m < nc; omega
      have hc : c.Before nc := hCountBounds.2.1
      have hInitialFrame : ∀ (l : Locals format.Value),
          Locals.Frame nc l (Statement.assignAll l
            (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar),
              (Atom.var (names.get (initial j)) : Atom format.Value Name .scalar)))) :=
        fun l => Statement.assignAll_frame nc l _ (fun p hp => by
          obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
          change ¬ nc + j.val < nc; omega)
      have hCopyFrame : ∀ (l : Locals format.Value),
          Locals.Frame nc l (Statement.assignAll l (Statement.copying
            (List.ofFn fun j => ((Name.temporary (nc + j.val) : Name .scalar), next j)))) :=
        fun l => Statement.assignAll_frame nc l _ (fun p hp => by
          obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
          obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hq
          change ¬ nc + j.val < nc; omega)
      intro text h
      apply Statement.denotes_render_seq format arithmetic read inputs loads size load cc _ hCount
        _ h
      intro text' h'
      apply Statement.denotes_render_seq format arithmetic read inputs loads size load _ rc _
        hRest h'
      intro text'' h''
      apply Statement.denotes_render_loop format arithmetic read inputs loads size load
        counter (.var c) _ sc _ _ _ _ hStep h''
      · intro l i
        exact Locals.get_set_fresh l counter i c hc hCounter
      · intro l
        exact hInitialFrame l _ c hc
      · intro l i after hRun
        have hFrame := Statement.eval_frame arithmetic read sc (nc + m + 1) hs₃ _ after hRun
        constructor
        · rw [hFrame .index counter (by change nc + m < nc + m + 1; omega)]
          exact Locals.get_set _ _ _
        · change (Statement.assignAll after _).get c = l.get c
          rw [hCopyFrame after _ c hc, hFrame _ c (Name.before_mono _ (by omega) hc),
            Locals.get_set_fresh l counter i c hc hCounter]

/-- The text of a masked list's statements has their named semantics. -/
theorem denotes_lowerMasked {ι : Type} {Γ : List Ty} (names : Names Γ)
    (mask : ι → Expr format.Value Γ .predicate) (address : ι → Expr format.Value Γ .index)
    (l : List ι) (first : Nat) (hNames : ∀ {t : Ty} (v : Var Γ t), (names.get v).Before first) :
    let ((statement, _), _) := (lowerMasked names mask address l).run first
    ∀ {text : String},
      Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs statement
        loads = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (statement.eval arithmetic read)) := by
  induction l generalizing first with
  | nil =>
      intro text h
      change Except.ok "" = Except.ok text at h
      cases h
      exact Statement.denotes_render_skip format arithmetic read inputs loads size load
  | cons i rest ih =>
      rw [run_lowerMasked_cons]
      have hm := @Statement.denotes_lower format arithmetic read inputs loads size load hRead
        _ _ (Target.lower (mask i)) names first hNames
      have hmb := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (mask i)) names first hNames
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (mask i))).run
          first = mr at hm hmb ⊢
      rcases mr with ⟨⟨mc, m⟩, n₁⟩
      dsimp only at hm hmb ⊢
      have hNames₁ : ∀ {s : Ty} (v : Var Γ s), (names.get v).Before n₁ :=
        fun v => Name.before_mono _ hmb.1 (hNames v)
      have ha := @Statement.denotes_lower format arithmetic read inputs loads size load hRead
        _ _ (Target.lower (address i)) names n₁ hNames₁
      have hab := TorchLean.Kernel.CUDA.lower_bounds (Target.lower (address i)) names n₁ hNames₁
      generalize (TorchLean.Kernel.CUDA.lower names (Target.lower (address i))).run n₁ =
          ar at ha hab ⊢
      rcases ar with ⟨⟨ac, a⟩, n₂⟩
      dsimp only at ha hab ⊢
      have hr := @ih n₂ fun v => Name.before_mono _ hab.1 (hNames₁ v)
      simp only [StateT.run] at hr ⊢
      generalize (lowerMasked names mask address rest) n₂ = rr at hr ⊢
      rcases rr with ⟨⟨rc, items⟩, n₃⟩
      dsimp only at hr ⊢
      intro text h
      apply Statement.denotes_render_seq format arithmetic read inputs loads size load mc _ hm _ h
      intro text' h'
      exact Statement.denotes_render_seq format arithmetic read inputs loads size load ac rc ha
        hr h'

/-- The text of a store's statements has their named semantics. -/
theorem denotes_lowerStore {β : Type} {slots : Nat}
    (store : Kernel.Thread.Store format.Value slots β) (values : Fin slots → Name .scalar)
    (first : Nat) :
    let ((statement, _), _) := (lowerStore store values).run first
    ∀ {text : String},
      Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs statement
        loads = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (statement.eval arithmetic read)) := by
  cases store with
  | identity =>
      intro text h
      change Except.ok "" = Except.ok text at h
      cases h
      exact Statement.denotes_render_skip format arithmetic read inputs loads size load
  | masked mask address =>
      rw [run_lowerStore_masked]
      have h := @denotes_lowerMasked format arithmetic read inputs loads size load hRead _ _
        Names.output mask address (List.finRange slots) first (Names.output_before first)
      generalize (lowerMasked Names.output mask address (List.finRange slots)).run first = sr
        at h ⊢
      rcases sr with ⟨⟨sc, items⟩, n⟩
      dsimp only at h ⊢
      intro text hr
      exact h hr

/-- The text of a lowered thread program has its named semantics. -/
theorem denotes_lowerProgram {β : Type} (p : Kernel.Thread.Program format.Value β) :
    let ((statement, _), _) := (lowerProgram p).run 0
    ∀ {text : String},
      Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) inputs statement
        loads = .ok text →
      Statement.Denotes format arithmetic inputs size load text
        (loads.run (statement.eval arithmetic read)) := by
  rw [run_lowerProgram]
  have hBody := @denotes_lower format arithmetic read inputs loads size load hRead _ _ p.body
    Names.output 0 (Names.output_before 0)
  generalize (lower Names.output p.body).run 0 = br at hBody ⊢
  rcases br with ⟨⟨bc, values⟩, n₁⟩
  dsimp only at hBody ⊢
  have hStore := @denotes_lowerStore format arithmetic read inputs loads size load hRead _ _
    p.store values n₁
  generalize (lowerStore p.store values).run n₁ = sr at hStore ⊢
  rcases sr with ⟨⟨sc, text', stores⟩, n₂⟩
  dsimp only at hStore ⊢
  intro text h
  exact Statement.denotes_render_seq format arithmetic read inputs loads size load bc sc hBody
    hStore h

end Text

/-- The entrypoint of a thread kernel: signature, body, then the text of its stores. -/
def entrypoint (scalar : String) (inputs : Nat) (body stores : String) : String :=
  header scalar inputs ++ body ++ stores ++ "}\n"

/-- Render a thread program with direct reads: `fits` proves that no read leaves inputs of at least
`need[i]` scalars for threads below `bound`, and each thread checks those extents before its body
(`TorchLean.Kernel.CUDA.extentGuard`). Scalars are native values with their exact encodings. This
is the one renderer of direct-read thread kernels: the program's store says how the thread writes
its slots. -/
def render {β : Type} (format : Format) (p : Kernel.Thread.Program format.Value β)
    (bound : UInt64) (need : Array UInt64) (_fits : p.Fits bound need) : Except String Source := do
  let ((statement, stores, _), _) := (lowerProgram p).run 0
  let body ← Statement.render (.native format (fun x => (Literal.ofValue format x).bits)) need.size
      statement .direct
  let text := entrypoint (Format.typeName format) need.size (extentGuard bound need ++ body) stores
  return { format, inputs := need.size, text }

/-- The direct launch builder into a fresh output of `count` scalars: the text of `render`, for a
program whose threads below `bound` also write every output index below `count` once (`owns`), so
that a launcher may allocate the output uninitialized (`launch_owns`). -/
def source {β : Type} (format : Format) (p : Kernel.Thread.Program format.Value β)
    (bound : UInt64) (need : Array UInt64) (fits : p.Fits bound need) (count : Nat)
    (_owns : p.Owns bound count need) : Except String Source :=
  render format p bound need fits

/-! ## Entrypoint semantics -/

/-- The stores of a thread kernel, `if (mask) output[address] = value;` lines, decoded to their
names. -/
inductive Stores.Denotes : String → List (Name .predicate × Name .index × Name .scalar) → Prop where
  /-- Empty text stores nothing. -/
  | nil : Stores.Denotes "" []
  /-- One masked store, then the rest. -/
  | cons {maskText addressText valueText rest : String}
      {slots : List (Name .predicate × Name .index × Name .scalar)}
      (mask : Name .predicate) (address : Name .index) (value : Name .scalar)
      (hm : Name.parse .predicate maskText = some mask)
      (ha : Name.parse .index addressText = some address)
      (hv : Name.parse .scalar valueText = some value) (hRest : Stores.Denotes rest slots) :
      Stores.Denotes (s!"if ({maskText}) output[{addressText}] = {valueText};\n" ++ rest)
        ((mask, address, value) :: slots)

/-- The emitted store lines decode to the stores they were rendered from, in order. -/
theorem Stores.denotes_storeLines :
    ∀ (slots : List (Name .predicate × Name .index × Name .scalar)),
      Stores.Denotes (storeLines slots) slots
  | [] => Stores.Denotes.nil
  | (mask, address, value) :: rest => Stores.Denotes.cons mask address value
      (Name.parse_render mask) (Name.parse_render address) (Name.parse_render value)
      (Stores.denotes_storeLines rest)

/-- The store text of a thread kernel, with what an idle thread stores and what a finished one
stores from its final locals. The `identity` store `output[index] = value;` writes one value at the
thread's index; a masked store's lines store the slots whose masks hold. -/
inductive Store.Denotes (format : Format) :
    (β : Type) → String → β → (Locals format.Value → β) → Prop where
  /-- One value at the thread's index. -/
  | identity {valueText : String} (value : Name .scalar)
      (hv : Name.parse .scalar valueText = some value) :
      Store.Denotes format (Option format.Value) s!"output[index] = {valueText};\n" none
        fun after => some (after.get value)
  /-- Masked stores, in slot order. -/
  | masked {text : String} {slots : List (Name .predicate × Name .index × Name .scalar)}
      (h : Stores.Denotes text slots) :
      Store.Denotes format (List (UInt64 × format.Value)) text [] (storesOf slots)

/-- The emitted store text decodes to the store it was lowered from. -/
theorem Store.denotes_lowerStore {format : Format} {β : Type} {slots : Nat}
    (store : Kernel.Thread.Store format.Value slots β) (values : Fin slots → Name .scalar)
    (first : Nat) :
    let ((_, text, stores), _) := (lowerStore store values).run first
    Store.Denotes format β text store.idle stores := by
  cases store with
  | identity => exact .identity (values 0) (Name.parse_render (values 0))
  | masked mask address =>
      rw [run_lowerStore_masked]
      generalize (lowerMasked Names.output mask address (List.finRange slots)).run first = sr
      rcases sr with ⟨⟨sc, items⟩, n⟩
      exact .masked (Stores.denotes_storeLines _)

/-- The complete text of a thread kernel, with a decoded signature, guard, body and stores. As
for `Source.Denotes`, physical buffers, launch coordinates and NVIDIA compilation remain external
contracts; that the threads store every output entry once is their program's `Owns`. -/
inductive Denotes (format : Format) (arithmetic : Arithmetic format.Value) (inputs : Nat)
    (size : Nat → UInt64) (load : Nat → UInt64 → format.Value) {β : Type} :
    String → (UInt32 → UInt32 → UInt32 → UInt64 → Locals format.Value →
      Option (Except Error β)) → Prop where
  /-- The entry point with decoded arguments, guard, body and stores denotes `runThread` of the
  body's run under the guard, storing what the stores take from the final locals. -/
  | kernel {arguments : List String} {boundText checksText body storesText : String}
      {run : Locals format.Value → ExceptT Error Option (Locals format.Value)}
      {idle : β} {stores : Locals format.Value → β}
      (bound : UInt64) (checks : List (Nat × UInt64))
      (hArguments : Arguments.Denotes format 0 inputs arguments)
      (hBound : Atom.parse format .index boundText = some (.index bound))
      (hChecks : Guard.Denotes format checksText checks)
      (hBody : Statement.Denotes format arithmetic inputs size load body run)
      (hStores : Store.Denotes format β storesText idle stores) :
      Denotes format arithmetic inputs size load
        (s!"extern \"C\" __global__ void torchlean_kernel({", ".intercalate arguments}) \{\n" ++
        "unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n" ++
        "if (index >= count) return;\n" ++
        ((s!"if (count > {boundText}" ++ checksText ++ ") return;\n") ++ body) ++ storesText ++
        "}\n")
        (runThread (Guard.isAccepted bound checks size) idle stores run)

/-- **A thread kernel stores what its program stores.** Successfully rendered thread source has,
at every thread coordinate, the stores of `Program.run` with checked reads: when the logical
thread count and the input lengths pass the guard, the certificate makes every read succeed, so
the direct reads never leave their inputs; otherwise the thread returns before reading and stores
what an idle thread of the program's store stores. It needs no certificate of a fresh output, and
holds for the text of `source`, which is that of `render`. -/
theorem denotes_source {β : Type} (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (p : Kernel.Thread.Program format.Value β) (bound : UInt64) (need : Array UInt64)
    (fits : p.Fits bound need)
    (hRead : ∀ operand, operand < need.size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : Source} (hSource : render format p bound need fits = .ok generated) :
    Denotes format arithmetic need.size size load generated.text
      (guarded (TorchLean.Kernel.CUDA.isWithinExtents bound need size) p.store.idle
        (p.run arithmetic read)) := by
  have hText := @denotes_lowerProgram format arithmetic read need.size .direct size load hRead _ p
  have hEval := fun (locals : Locals format.Value) (index : UInt64) =>
    eval_lowerProgram p arithmetic read index (locals.set .index index) (Locals.get_set _ _ _)
  have hStores : let ((_, text, stores), _) := (lowerProgram p).run 0
      Store.Denotes format β text p.store.idle stores := by
    rw [run_lowerProgram]
    generalize (lower Names.output p.body).run 0 = br
    rcases br with ⟨⟨bc, values⟩, n₁⟩
    dsimp only
    have h := Store.denotes_lowerStore p.store values n₁
    generalize (lowerStore p.store values).run n₁ = sr at h ⊢
    rcases sr with ⟨⟨sc, text, stores⟩, n₂⟩
    exact h
  unfold render at hSource
  generalize (lowerProgram p).run 0 = allocated at hSource hText hEval hStores
  rcases allocated with ⟨⟨statement, storesText, stores⟩, next⟩
  dsimp only at hText hEval hSource hStores
  cases hRender : Statement.render (.native format (fun x => (Literal.ofValue format x).bits))
      need.size statement .direct with
  | error message => simp [hRender, bind, Except.bind] at hSource
  | ok body =>
      simp [hRender, bind, Except.bind] at hSource
      dsimp [pure, Except.instMonad, Except.pure] at hSource
      injection hSource with hSource
      subst generated
      have hDenotes := Denotes.kernel (arithmetic := arithmetic) (size := size) (load := load)
        bound _ (Arguments.denotes_range format need.size) (Atom.parse_indexLiteral format bound)
        (Guard.denotes_extentChecks format need) (hText hRender) hStores
      rw [Guard.isAccepted_extentChecks] at hDenotes
      have hRun := runThread_direct (TorchLean.Kernel.CUDA.isWithinExtents bound need size)
        p.store.idle stores (statement.eval arithmetic read) (p.run arithmetic read)
        (fun locals index => hEval locals index)
        (fun _ hFits index hIndex =>
          let ⟨hlt, hReads⟩ := checked_of_isWithinExtents hRead hFits hIndex
          fits arithmetic read size load hReads index hlt)
      rw [hRun] at hDenotes
      unfold entrypoint TorchLean.Kernel.CUDA.header TorchLean.Kernel.CUDA.extentGuard
      simpa only [String.append_assoc] using hDenotes

/-- **A launch of a fresh output writes it once.** When the logical thread count is the
certificates' `bound` and the inputs hold at least `need` scalars, the guard of `render` passes,
every thread runs to its stores (`fits`), and those stores write each output index below `count`
exactly once (`owns`), so a launcher may allocate the `count` output scalars uninitialized. A
launch whose inputs are shorter is rejected by the guard and stores nothing, so the native launcher
checks the extents first (`Matmul.Launch.need`). -/
theorem launch_owns {α β : Type} (p : Kernel.Thread.Program α β) {bound : UInt64}
    {need : Array UInt64} {count : Nat} (fits : p.Fits bound need) (owns : p.Owns bound count need)
    (arithmetic : Arithmetic α) (read : Reader α) (size : Nat → UInt64) (load : Nat → UInt64 → α)
    (hRead : ∀ operand, operand < need.size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    (hExtents : ∀ operand n, need[operand]? = some n → n ≤ size operand) :
    TorchLean.Kernel.CUDA.isWithinExtents bound need size bound = true ∧
      ∃ stores : UInt64 → β, (∀ index < bound, p.run arithmetic read index = .ok (stores index)) ∧
        ((List.range bound.toNat).flatMap fun w =>
          p.store.addresses w.toUInt64 (stores w.toUInt64)).Perm (List.range count) := by
  have hReads : read.Checked need size load := .of hRead hExtents
  refine ⟨(isWithinExtents_iff bound need size bound).mpr ⟨UInt64.le_refl _, hExtents⟩, ?_⟩
  let stores : UInt64 → β := fun index =>
    if h : index < bound then Classical.choose (fits arithmetic read size load hReads index h)
    else p.store.idle
  have hStores : ∀ index < bound, p.run arithmetic read index = .ok (stores index) :=
    fun index h => by
      simp only [stores, h, ↓reduceDIte]
      exact Classical.choose_spec (fits arithmetic read size load hReads index h)
  exact ⟨stores, hStores, owns arithmetic read size load hReads stores hStores⟩

/-- A certificate for direct reads of an expression is one for its thread program. -/
theorem fits_ofExpr {format : Format} {expr : Expr format.Value [.index] .scalar}
    {bound : UInt64} {need : Array UInt64} (fits : Kernel.Expr.Fits expr bound need) :
    (Kernel.Thread.Program.ofExpr expr).Fits bound need :=
  fun arithmetic read size load hReads index hIndex =>
    let ⟨value, hValue⟩ := fits arithmetic read size load hReads index hIndex
    ⟨some value, by rw [Kernel.Thread.Program.run_ofExpr, hValue]; rfl⟩

/-- **The kernel of one expression writes its value.** For every expression `expr` with a
certificate `fits`, when the thread kernel of its program (`Program.ofExpr`) is rendered, and for
reads tied to bounds-checked loads (`hRead`), the text has this meaning: behind the guard, every
thread below the logical count has the outcome of `expr` evaluated with checked reads at its
index, written as `output[index]` (`some value`). It is `denotes_source` at `Program.ofExpr expr`,
whose identity store keeps the scalar result type; `Program.owns_ofExpr` is its certificate of a
fresh output of `count` scalars, one thread per scalar, which `source` takes. -/
theorem denotes_ofExpr (format : Format) (arithmetic : Arithmetic format.Value)
    (read : Reader format.Value) (size : Nat → UInt64) (load : Nat → UInt64 → format.Value)
    (expr : Expr format.Value [.index] .scalar) (bound : UInt64) (need : Array UInt64)
    (fits : Kernel.Expr.Fits expr bound need)
    (hRead : ∀ operand, operand < need.size → ∀ index,
      read operand index = if index ≥ size operand then
        .error (.bounds operand index (size operand).toNat) else .ok (load operand index))
    {generated : Source}
    (hSource : render format (.ofExpr expr) bound need (fits_ofExpr fits) = .ok generated) :
    Denotes format arithmetic need.size size load generated.text
      (guarded (TorchLean.Kernel.CUDA.isWithinExtents bound need size) none fun index =>
        (expr.eval arithmetic read (Env.output index)).map some) := by
  have h := denotes_source format arithmetic read size load _ bound need _ hRead hSource
  rwa [show (Kernel.Thread.Program.ofExpr expr).run arithmetic read = fun index =>
      (expr.eval arithmetic read (Env.output index)).map some from
    funext (Kernel.Thread.Program.run_ofExpr expr arithmetic read)] at h

end TorchLean.Kernel.CUDA.Thread

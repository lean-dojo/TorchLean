/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Expr

/-!
# Thread programs: several outputs per thread

A kernel expression computes one output entry per thread. A thread program computes several: its
body binds values with kernel expressions and runs loops whose state is a tuple of scalars, and its
stores write some of the resulting scalars, each at an output index of its own when its mask holds.
A value read once can then feed several outputs, while every scalar still follows its own sequence
of operations: a loop step computes the next state from the previous one, component by component,
in the order the body gives. How a program stores its scalars is its `Store`, which fixes the type
of what one thread stores: `identity` writes the one scalar at the thread's own index, `masked`
writes slot `s` at its own address when its mask holds.

A tuple is bound with `TorchLean.Kernel.Env.slots`, component `0` newest, and its components are
the variables `Var.slot`. As for expressions, arithmetic is a parameter and no algebraic law is
assumed. `Body.eval` is the reference semantics; `TorchLean.CUDA.Thread` lowers bodies to named
CUDA statements and renders them. `Program.ofExpr` is the program of one kernel expression, which
stores the expression's value at the thread's index through the `identity` store.

`Program.Fits` certifies that a program's reads succeed and `Program.Owns` that its threads write
every output index below a count exactly once (`Program.owns_ofExpr`; `perm_range_of_owner` turns a
one-owner-per-index argument into that statement), so a launcher may hand them a fresh, unfilled
output.
-/

@[expose] public section

namespace TorchLean.List

/-- A `mapM` whose step at every item of the list is `pure (g x)` is `pure` of the mapped list, in
any lawful monad. -/
theorem mapM_eq_pure {m : Type → Type} [Monad m] [LawfulMonad m] {β γ : Type} (f : β → m γ)
    (g : β → γ) : (l : List β) → (∀ x ∈ l, f x = pure (g x)) → l.mapM f = pure (l.map g)
  | [], _ => rfl
  | x :: rest, h => by
    rw [List.mapM_cons, h x List.mem_cons_self,
      List.mapM_eq_pure f g rest fun y hy => h y (List.mem_cons_of_mem _ hy)]
    simp

end TorchLean.List

namespace TorchLean.Kernel.Thread

open TorchLean.Kernel

/-- The scope of a tuple of `n` values of type `t`. -/
abbrev tuple (t : Ty) (n : Nat) : List Ty := List.replicate n t

/-- A thread body over scope `Γ` with `n` scalar results.

`bind` evaluates a kernel expression and puts its value in scope. `loop` runs `count` steps over a
tuple of `m` scalars starting at `initial`; each step takes the tuple and the step counter and gives
the next tuple, and `rest` continues with the final tuple in scope. -/
inductive Body (α : Type) : List Ty → Nat → Type where
  /-- The results: result `i` is the scalar variable `values i`. -/
  | result {Γ : List Ty} {n : Nat} (values : Fin n → Var Γ .scalar) : Body α Γ n
  /-- Evaluate `value`, bind it as the newest variable and continue with `rest`. -/
  | bind {Γ : List Ty} {s : Ty} {n : Nat} (value : Expr α Γ s) (rest : Body α (s :: Γ) n) :
      Body α Γ n
  /-- Run `step` `count` times over a tuple of `m` scalars from `initial`, then `rest` with the
  final tuple in scope. -/
  | loop {Γ : List Ty} {m n : Nat} (count : Expr α Γ .index) (initial : Fin m → Var Γ .scalar)
      (step : Body α (tuple .scalar m ++ .index :: Γ) m) (rest : Body α (tuple .scalar m ++ Γ) n) :
      Body α Γ n

/-- Reference semantics: bindings in order, `count` loop steps in increasing counter order, and the
first failed read ends the body. -/
def Body.eval {α : Type} (arithmetic : Arithmetic α) (read : Reader α) :
    {Γ : List Ty} → {n : Nat} → Env α Γ → Body α Γ n → Except Error (Fin n → α)
  | _, _, env, .result values => .ok fun i => env.get (values i)
  | _, _, env, .bind value rest => do
      let value ← value.eval arithmetic read env
      rest.eval arithmetic read (env.push value)
  | _, _, env, .loop count initial step rest => do
      let count ← count.eval arithmetic read env
      let final ← iterate
        (fun i state => step.eval arithmetic read (Env.slots _ state (env.push i)))
        count.toNat 0 (fun j => env.get (initial j))
      rest.eval arithmetic read (Env.slots _ final env)

/-- Bind `k` values of type `s`, computed by expressions over the scope in turn from the last to
the first, so that the scope of `rest` has value `i` at `Var.slot k i`. -/
def Body.bindAll {α : Type} {Γ : List Ty} {s : Ty} {n : Nat} :
    (k : Nat) → (Fin k → Expr α Γ s) → Body α (tuple s k ++ Γ) n → Body α Γ n
  | 0, _, rest => rest
  | k + 1, values, rest =>
      Body.bindAll k (fun i => values i.succ) (.bind ((values 0).rename (Var.skip k)) rest)

/-- Binding values that evaluate successfully pushes them as one tuple. -/
theorem Body.eval_bindAll {α : Type} (arithmetic : Arithmetic α) (read : Reader α)
    {Γ : List Ty} {s : Ty} {n : Nat} (env : Env α Γ) :
    ∀ (k : Nat) (values : Fin k → Expr α Γ s) (results : Fin k → s.Value α)
      (rest : Body α (tuple s k ++ Γ) n),
      (∀ i, (values i).eval arithmetic read env = .ok (results i)) →
      (Body.bindAll k values rest).eval arithmetic read env =
        rest.eval arithmetic read (Env.slots k results env)
  | 0, _, _, _, _ => rfl
  | k + 1, values, results, rest, h => by
      rw [Body.bindAll, Body.eval_bindAll arithmetic read env k _ (fun i => results i.succ)
        _ (fun i => h i.succ)]
      simp only [Body.eval, Expr.eval_rename, Env.pull_slots_skip, h 0]
      rfl

/-- The mask and then the address of each listed item, item after item, each with its item. An
address is evaluated whatever its mask, so its failed read fails the whole list. -/
def evalMasked {α ι : Type} {Γ : List Ty} (arithmetic : Arithmetic α) (read : Reader α)
    (env : Env α Γ) (mask : ι → Expr α Γ .predicate) (address : ι → Expr α Γ .index) (l : List ι) :
    Except Error (List (Bool × UInt64 × ι)) :=
  l.mapM fun i => do
    let m ← (mask i).eval arithmetic read env
    let a ← (address i).eval arithmetic read env
    pure (m, a, i)

/-- What masked writes write: `out a i` for each item `i` whose mask holds, `a` its address. -/
def masked {ι β : Type} (xs : List (Bool × UInt64 × ι)) (out : UInt64 → ι → β) : List β :=
  xs.filterMap fun (m, a, i) => if m then some (out a i) else none

/-- Masks and addresses that evaluate to `m i` and `a i`. -/
theorem evalMasked_ok {α ι : Type} {Γ : List Ty} (arithmetic : Arithmetic α) (read : Reader α)
    (env : Env α Γ) (mask : ι → Expr α Γ .predicate) (address : ι → Expr α Γ .index)
    (l : List ι) (m : ι → Bool) (a : ι → UInt64)
    (hm : ∀ i ∈ l, (mask i).eval arithmetic read env = .ok (m i))
    (ha : ∀ i ∈ l, (address i).eval arithmetic read env = .ok (a i)) :
    evalMasked arithmetic read env mask address l = .ok (l.map fun i => (m i, a i, i)) :=
  TorchLean.List.mapM_eq_pure _ _ l fun i hi => by
    simp only [hm i hi, ha i hi, bind, Except.bind, pure, Except.pure]

/-- Where a thread stores the `slots` scalars it computes, with the type `β` of what one thread
stores. `identity` writes the one scalar at the thread's own index, unconditionally: a thread
stores `some` value, and one that returns before its stores stores `none`. `masked` writes slot
`s` at output index `address s` when `mask s` holds: a thread stores the list of its stored slots
with their indices, in slot order. -/
inductive Store (α : Type) : Nat → Type → Type where
  /-- The one slot, at the thread's own index. -/
  | identity : Store α 1 (Option α)
  /-- Slot `s` at output index `address s` when `mask s` holds. -/
  | masked {slots : Nat} (mask : Fin slots → Expr α [.index] .predicate)
      (address : Fin slots → Expr α [.index] .index) : Store α slots (List (UInt64 × α))

/-- What a thread that returns before its stores stores: nothing. -/
def Store.idle {α : Type} {slots : Nat} {β : Type} : Store α slots β → β
  | .identity => none
  | .masked _ _ => []

/-- The stores of thread `index` with slot values `values`: for `masked`, each slot's mask and
then its address, in slot order, and the first failed read fails them. -/
def Store.run {α : Type} : {slots : Nat} → {β : Type} → Store α slots β → Arithmetic α →
    Reader α → UInt64 → (Fin slots → α) → Except Error β
  | _, _, .identity, _, _, _, values => .ok (some (values 0))
  | slots, _, .masked mask address, arithmetic, read, index, values => do
      let xs ← evalMasked arithmetic read (Env.output index) mask address (List.finRange slots)
      pure (Thread.masked xs fun a s => (a, values s))

/-- A thread program: each thread computes `slots` scalars with `body` from its index and stores
them as `store` says, `β` being what one thread stores. -/
structure Program (α : Type) (β : Type) where
  /-- The number of scalars each thread computes and may store. -/
  slots : Nat
  /-- The body that computes the slots from the thread index. -/
  body : Body α [.index] slots
  /-- Where the slots are stored. -/
  store : Store α slots β

/-- The stores of thread `index`: the body, then the stores of its slots. -/
def Program.run {α β : Type} (p : Program α β) (arithmetic : Arithmetic α) (read : Reader α)
    (index : UInt64) : Except Error β := do
  let values ← p.body.eval arithmetic read (Env.output index)
  p.store.run arithmetic read index values

/-- **A certificate for direct reads.** With inputs of at least `need[i]` scalars, read through a
checked reader, every thread below `bound` runs without a failed read, for every arithmetic and all
input values. -/
def Program.Fits {α β : Type} (p : Program α β) (bound : UInt64) (need : Array UInt64) : Prop :=
  ∀ (arithmetic : Arithmetic α) (read : Reader α) (size : Nat → UInt64)
    (load : Nat → UInt64 → α),
    read.Checked need size load →
    ∀ index < bound, ∃ stores, p.run arithmetic read index = .ok stores

/-- The output indices that thread `index` writes when it stores `stored`: its own index for each
value of `identity`, the address of each entry of `masked`. -/
def Store.addresses {α : Type} : {slots : Nat} → {β : Type} → Store α slots β → UInt64 → β →
    List Nat
  | _, _, .identity, index, stored => stored.toList.map fun _ => index.toNat
  | _, _, .masked _ _, _, stored => stored.map fun entry => entry.1.toNat

/-- **A certificate for a fresh output.** With inputs of at least `need[i]` scalars, read through a
checked reader, the threads below `bound` write the output indices below `count` once each: their
addresses, thread after thread, are a permutation of `List.range count`. A launcher that allocates
`count` uninitialized scalars therefore leaves no entry unwritten and no two threads race on one. -/
def Program.Owns {α β : Type} (p : Program α β) (bound : UInt64) (count : Nat)
    (need : Array UInt64) : Prop :=
  ∀ (arithmetic : Arithmetic α) (read : Reader α) (size : Nat → UInt64)
    (load : Nat → UInt64 → α), read.Checked need size load →
    ∀ stores : UInt64 → β, (∀ index < bound, p.run arithmetic read index = .ok (stores index)) →
      ((List.range bound.toNat).flatMap fun w =>
        p.store.addresses w.toUInt64 (stores w.toUInt64)).Perm (List.range count)

/-- **Stores with one owner per output index.** Workers below `workers` each write, for every item
of a list without duplicates where `valid` holds, the output index `out`. When those indices lie
below `count`, every index below `count` has a writer and no two (worker, item) pairs share one,
the written indices, worker after worker, are a permutation of `List.range count`. -/
theorem perm_range_of_owner {α ι : Type} {workers count : Nat} (hCount : count < 2 ^ 64)
    {items : List ι} (hItems : items.Nodup) (valid : Nat → ι → Prop) [∀ w i, Decidable (valid w i)]
    (out : Nat → ι → Nat) (value : Nat → ι → α)
    (hlt : ∀ w < workers, ∀ i ∈ items, valid w i → out w i < count)
    (hexists : ∀ q < count, ∃ w < workers, ∃ i ∈ items, valid w i ∧ out w i = q)
    (hunique : ∀ w < workers, ∀ w' < workers, ∀ i ∈ items, ∀ i' ∈ items, valid w i →
      valid w' i' → out w i = out w' i' → w = w' ∧ i = i') :
    ((List.range workers).flatMap fun w => (items.filterMap fun i =>
      if valid w i then some ((out w i).toUInt64, value w i) else none).map fun entry =>
        entry.1.toNat).Perm (List.range count) := by
  have hL : ((List.range workers).flatMap fun w => (items.filterMap fun i =>
      if valid w i then some ((out w i).toUInt64, value w i) else none).map fun entry =>
        entry.1.toNat) =
      (List.range workers).flatMap fun w => items.filterMap fun i =>
        if valid w i then some (out w i) else none := by
    simp only [List.flatMap_def]
    refine congrArg List.flatten (List.map_congr_left fun w hw => ?_)
    have hFit : ∀ i ∈ items, valid w i → out w i < 2 ^ 64 := fun i hi hv =>
      Nat.lt_trans (hlt w (List.mem_range.mp hw) i hi hv) hCount
    rw [List.map_filterMap]
    clear hItems hlt hexists hunique
    induction items with
    | nil => rfl
    | cons a l ih =>
        rw [List.filterMap_cons, List.filterMap_cons,
          ih fun i hi => hFit i (List.mem_cons_of_mem _ hi)]
        by_cases hv : valid w a
        · simp [hv, Nat.toNat_toUInt64_of_lt (hFit a List.mem_cons_self hv)]
        · simp [hv]
  rw [hL]
  refine (List.perm_ext_iff_of_nodup ?_ List.nodup_range).mpr fun q => ?_
  · refine List.pairwise_flatMap.mpr ⟨fun w hw => List.pairwise_filterMap.mpr ?_, ?_⟩
    · refine (List.Pairwise.and_mem.mp hItems).imp ?_
      rintro i i' ⟨hi, hi', hne⟩ b hb b' hb' rfl
      simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hb hb'
      exact hne (hunique w (List.mem_range.mp hw) w (List.mem_range.mp hw) i hi i' hi' hb.1 hb'.1
        (hb.2.trans hb'.2.symm)).2
    · refine (List.Pairwise.and_mem.mp List.nodup_range).imp ?_
      rintro w w' ⟨hw, hw', hne⟩ x hx y hy rfl
      simp only [List.mem_filterMap, Option.ite_none_right_eq_some, Option.some.injEq] at hx hy
      obtain ⟨i, hi, hv, rfl⟩ := hx
      obtain ⟨i', hi', hv', hq⟩ := hy
      exact hne (hunique w (List.mem_range.mp hw) w' (List.mem_range.mp hw') i hi i' hi' hv hv'
        hq.symm).1
  · simp only [List.mem_flatMap, List.mem_range, List.mem_filterMap,
      Option.ite_none_right_eq_some, Option.some.injEq]
    constructor
    · rintro ⟨w, hw, i, hi, hv, rfl⟩
      exact hlt w hw i hi hv
    · intro hq
      obtain ⟨w, hw, i, hi, hv, rfl⟩ := hexists q hq
      exact ⟨w, hw, i, hi, hv, rfl⟩

/-- The thread program of a kernel expression: one slot, the expression's value, stored at the
thread's own index (`identity`). -/
def Program.ofExpr {α : Type} (expr : Expr α [.index] .scalar) : Program α (Option α) where
  slots := 1
  body := .bind expr (.result fun _ => .zero)
  store := .identity

/-- The program of an expression stores the expression's value at the thread's index, and fails
with the expression's error. -/
theorem Program.run_ofExpr {α : Type} (expr : Expr α [.index] .scalar) (arithmetic : Arithmetic α)
    (read : Reader α) (index : UInt64) :
    (Program.ofExpr expr).run arithmetic read index =
      (expr.eval arithmetic read (Env.output index)).map some := by
  simp only [Program.run, Program.ofExpr, Body.eval, Store.run]
  cases expr.eval arithmetic read (Env.output index) <;> rfl

/-- **One expression owns a fresh output.** With one thread per output index, below a count that
fits in a word, the program of an expression writes each index once: its own. -/
theorem Program.owns_ofExpr {α : Type} (expr : Expr α [.index] .scalar) {count : Nat}
    (hCount : count < 2 ^ 64) (need : Array UInt64) :
    (Program.ofExpr expr).Owns count.toUInt64 count need := by
  intro arithmetic read size load _ stores hStores
  rw [Nat.toNat_toUInt64_of_lt hCount]
  refine List.Perm.of_eq ?_
  conv => rhs; rw [← List.flatMap_singleton' (List.range count)]
  simp only [List.flatMap_def]
  refine congrArg List.flatten (List.map_congr_left fun w hw => ?_)
  have hw : w < count := List.mem_range.mp hw
  have h := hStores w.toUInt64 ((Nat.toUInt64_lt_iff (Nat.lt_trans hw hCount) hCount).mpr hw)
  rw [Program.run_ofExpr] at h
  cases hEval : expr.eval arithmetic read (Env.output w.toUInt64) with
  | error e => simp [hEval, Except.map] at h
  | ok v =>
      simp only [hEval, Except.map, Except.ok.injEq] at h
      simp [Program.ofExpr, Store.addresses, ← h, Nat.toNat_toUInt64_of_lt (Nat.lt_trans hw hCount)]

end TorchLean.Kernel.Thread

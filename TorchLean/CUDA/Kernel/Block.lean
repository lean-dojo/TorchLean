/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.CUDA.Kernel.Thread

/-!
# Block programs: lanes that share staged values

A thread program (`Thread.Program`) reads its inputs itself. A block program runs the `lanes`
threads of a CUDA thread block together, in rounds of two phases. In the staging phase every lane
computes values from the inputs and writes each into a slot of a shared array. A barrier publishes
the writes. In the compute phase every lane advances its own state, reading the shared arrays,
which nothing writes; a second barrier ends the round, so that no write of the next round overtakes
a read of this one. After the last round every lane stores some of its state, each value at an
output index of its own when its mask holds.

There is no early return: every lane runs every round, the number of rounds is fixed, and a lane
with nothing to stage or store masks its writes and stores instead of leaving. `runBlock` is the
semantics over all lanes' states and the shared storage. The storage starts with arbitrary contents
(`junk`), and a slot keeps its value until it is written again. Two writes to one slot in one phase,
or a write outside its array, make the block undefined (`none`). Shared array `a` is operand
`inputs + a` of the compute phase's reads, which stay inside its length or fail. A read of a slot
no write has filled gives the starting contents; which slots a program reads is a theorem about
that program (`Matmul.Staged.reads_apply_blockWrites`), not something this semantics checks.

* `apply_perm`: writes to distinct slots leave the same storage in any order, so however the lanes
  of a phase interleave their writes, the phase stages the same values.
* `apply_get`: after a phase a written slot holds the value written into it, and every other slot
  keeps its value. A program's staging lemma (`Matmul.Staged.apply_blockWrites`) builds on it to
  give each shared slot the value of the input read at its address.
-/

@[expose] public section

namespace TorchLean.List

/-- Numbering the images of `0, …, n - 1` pairs the image of `ℓ` with `ℓ`. -/
theorem zipIdx_map_range {β : Type} (f : Nat → β) (n : Nat) :
    ((List.range n).map f).zipIdx = (List.range n).map fun ℓ => (f ℓ, ℓ) := by
  refine List.ext_getElem (by simp) fun i h₁ h₂ => ?_
  simp

end TorchLean.List

namespace TorchLean.Kernel.Block

open TorchLean.Kernel

open Thread

variable {α : Type}

/-- What a lane stages in a round: `writes` values computed by `body` from the round and the
thread index (the round newest), value `w` into slot `address w` of shared array `array w` when
`mask w` holds. -/
structure Stage (α : Type) where
  /-- The number of values a lane may write in a round. -/
  writes : Nat
  /-- The body that computes the values from the round and the thread index. -/
  body : Body α [.index, .index] writes
  /-- The shared array value `w` is written into. -/
  array : Fin writes → Nat
  /-- Whether the lane writes value `w`. -/
  mask : Fin writes → Expr α [.index, .index] .predicate
  /-- The slot of its array value `w` is written into. -/
  address : Fin writes → Expr α [.index, .index] .index

/-- A block program. Each lane starts with `state` scalars computed by `init` from its thread
index; each of `rounds` rounds stages `stage` and then advances the state with `step`, which takes
the state, the round and the thread index and reads shared array `a` as operand `inputs + a`;
finally each lane stores state value `value σ` at `address σ` when `mask σ` holds. -/
structure Program (α : Type) where
  /-- The lanes of a block: the kernel is launched with blocks of `lanes × 1 × 1` threads, which
  the emitted guard requires (`TorchLean.Kernel.CUDA.Block.render`, from 1 to 1024). -/
  lanes : Nat
  /-- The number of global inputs; shared array `a` is read as operand `inputs + a`. -/
  inputs : Nat
  /-- The length of each shared array. -/
  shared : List Nat
  /-- The number of rounds. -/
  rounds : Nat
  /-- The number of scalars of a lane's state. -/
  state : Nat
  /-- The body that computes a lane's initial state from its thread index. -/
  init : Body α [.index] state
  /-- What a lane stages in each round. -/
  stage : Stage α
  /-- The body that computes a lane's next state from its state, the round and the thread
  index. -/
  step : Body α (tuple .scalar state ++ [.index, .index]) state
  /-- The number of values a lane may store at the end. -/
  slots : Nat
  /-- The state scalar that store slot `σ` stores. -/
  stateOf : Fin slots → Fin state
  /-- Whether the lane stores slot `σ`. -/
  mask : Fin slots → Expr α [.index] .predicate
  /-- The output index slot `σ` is stored at. -/
  address : Fin slots → Expr α [.index] .index

/-- Shared storage: the value in slot `i` of array `a`. -/
abbrev Shared (α : Type) := Nat → UInt64 → α

/-- A write into shared storage: array, slot, value. -/
abbrev Write (α : Type) := Nat × UInt64 × α

/-- Storage after writing `w`. -/
def write (shared : Shared α) (w : Write α) : Shared α :=
  fun a i => if a = w.1 ∧ i = w.2.1 then w.2.2 else shared a i

/-- Storage after the writes, in order. -/
def apply (shared : Shared α) (writes : List (Write α)) : Shared α :=
  writes.foldl write shared

/-- The writes go to distinct slots, each inside an array of length `sizes`. -/
def DisjointWrites (sizes : List Nat) (writes : List (Write α)) : Prop :=
  (writes.map fun w => (w.1, w.2.1)).Nodup ∧
    ∀ w ∈ writes, ∃ n, sizes[w.1]? = some n ∧ w.2.1.toNat < n

/-- Whether writes are disjoint and inside their arrays is decidable, so a block's semantics can
test it. -/
instance (sizes : List Nat) (writes : List (Write α)) : Decidable (DisjointWrites sizes writes) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- The reads of the compute phase: input `operand` below `inputs`, then the shared arrays, each
read inside its length. -/
def reader (read : Reader α) (inputs : Nat) (sizes : List Nat) (shared : Shared α) : Reader α :=
  fun operand index =>
    if operand < inputs then read operand index
    else match sizes[operand - inputs]? with
      | some n => if index.toNat < n then .ok (shared (operand - inputs) index)
          else .error (.bounds operand index n)
      | none => .error (.missingInput operand)

end TorchLean.Kernel.Block

namespace TorchLean.Kernel.Env
open TorchLean.Kernel
variable {α : Type}

/-- The scope of a stage: the round, newest, and the thread index. -/
def stage (round index : UInt64) : Env α [.index, .index] :=
  (Env.output index).push round

end TorchLean.Kernel.Env

namespace TorchLean.Kernel.Block
open TorchLean.Kernel
open Thread
variable {α : Type}

/-- The writes of thread `index` in round `round`, in write order. -/
def Stage.run (st : Stage α) (arithmetic : Arithmetic α) (read : Reader α)
    (round index : UInt64) : Except Error (List (Write α)) := do
  let env := Env.stage round index
  let values ← st.body.eval arithmetic read env
  let xs ← evalMasked arithmetic read env st.mask st.address (List.finRange st.writes)
  pure (masked xs fun i w => (st.array w, i, values w))

/-- The thread index of lane `lane` of block `block`, in blocks of `lanes` lanes. -/
def thread (lanes block lane : Nat) : UInt64 := (block * lanes + lane).toUInt64

/-- An `Except` computation as a defined one. -/
def defined {β : Type} (x : Except Error β) : ExceptT Error Option β := ExceptT.mk (some x)

/-- Undefined behavior. -/
def undefined {β : Type} : ExceptT Error Option β := ExceptT.mk none

/-- Round `r` of block `block`: every lane's writes, in lane order; the storage they leave when they
are disjoint; then every lane's step, reading it. -/
def Program.round (p : Program α) (arithmetic : Arithmetic α) (read : Reader α) (block r : Nat)
    (now : Shared α × List (Fin p.state → α)) :
    ExceptT Error Option (Shared α × List (Fin p.state → α)) := do
  let writes ← defined ((List.range p.lanes).mapM fun ℓ =>
    p.stage.run arithmetic read r.toUInt64 (thread p.lanes block ℓ))
  if DisjointWrites p.shared writes.flatten then
    let shared := apply now.1 writes.flatten
    let states ← defined (now.2.zipIdx.mapM fun (s, ℓ) =>
      p.step.eval arithmetic (reader read p.inputs p.shared shared)
        (Env.slots (t := .scalar) p.state s (Env.stage r.toUInt64 (thread p.lanes block ℓ))))
    pure (shared, states)
  else undefined

/-- The stores of a lane with state `s`: its slots whose masks hold, in slot order. -/
def Program.stores (p : Program α) (arithmetic : Arithmetic α) (read : Reader α) (index : UInt64)
    (s : Fin p.state → α) : Except Error (List (UInt64 × α)) := do
  let xs ← evalMasked arithmetic read (Env.output index) p.mask p.address (List.finRange p.slots)
  pure (masked xs fun a σ => (a, s (p.stateOf σ)))

/-- **The block semantics.** Block `block` from shared contents `junk`: every lane's initial
state, the rounds in order, then every lane's stores, in lane order. -/
def Program.runBlock (p : Program α) (arithmetic : Arithmetic α) (read : Reader α) (block : Nat)
    (junk : Shared α) : ExceptT Error Option (List (UInt64 × α)) := do
  let states ← defined ((List.range p.lanes).mapM fun ℓ =>
    p.init.eval arithmetic read (Env.output (thread p.lanes block ℓ)))
  let final ← (List.range p.rounds).foldlM (fun now r => p.round arithmetic read block r now)
    (junk, states)
  let stores ← defined (final.2.zipIdx.mapM fun (s, ℓ) =>
    p.stores arithmetic read (thread p.lanes block ℓ) s)
  pure stores.flatten

/-! ## Writes in any order -/

/-- Two writes to different slots commute: the storage after both is the same in either order. -/
theorem write_comm (shared : Shared α) (w w' : Write α) (h : (w.1, w.2.1) ≠ (w'.1, w'.2.1)) :
    write (write shared w) w' = write (write shared w') w := by
  funext a i
  simp only [write]
  by_cases h₁ : a = w'.1 ∧ i = w'.2.1
  · by_cases h₂ : a = w.1 ∧ i = w.2.1
    · exact absurd (by rw [← h₁.1, ← h₁.2, h₂.1, h₂.2]) h
    · obtain ⟨rfl, rfl⟩ := h₁
      simp [h₂]
  · simp [h₁]

/-- **Writes to distinct slots give the same storage in any order.** The lanes of a staging phase
run concurrently; whatever order their writes take, a permutation of the phase's writes, the
storage after it is the same. -/
theorem apply_perm {writes writes' : List (Write α)} (hp : writes.Perm writes')
    (hd : (writes.map fun w => (w.1, w.2.1)).Nodup) (shared : Shared α) :
    apply shared writes = apply shared writes' := by
  induction hp generalizing shared with
  | nil => rfl
  | cons w _ ih =>
    exact ih (List.nodup_cons.mp hd).2 _
  | swap w w' l =>
    simp only [List.map_cons, List.nodup_cons, List.mem_cons, not_or] at hd
    simp only [apply, List.foldl_cons]
    rw [write_comm _ _ _ (Ne.symm hd.1.1)]
  | trans h₁ h₂ ih₁ ih₂ =>
    exact (ih₁ hd shared).trans (ih₂ ((h₁.map _).nodup_iff.mp hd) shared)

/-- After writes, a slot no write touches keeps its value. -/
theorem apply_other (shared : Shared α) {a : Nat} {i : UInt64} :
    (writes : List (Write α)) → (∀ w ∈ writes, (w.1, w.2.1) ≠ (a, i)) →
      apply shared writes a i = shared a i
  | [], _ => rfl
  | w :: rest, h => by
    simp only [apply, List.foldl_cons]
    rw [show rest.foldl write (write shared w) = apply (write shared w) rest from rfl,
      apply_other _ rest fun y hy => h y (List.mem_cons_of_mem _ hy)]
    simp only [write]
    have hne : ¬(a = w.1 ∧ i = w.2.1) := fun e => h w List.mem_cons_self (by rw [e.1, e.2])
    simp only [hne, ite_false]

/-- After disjoint writes, a written slot holds the value written into it. -/
theorem apply_get {writes : List (Write α)} (hd : (writes.map fun w => (w.1, w.2.1)).Nodup)
    (shared : Shared α) {w : Write α} (hw : w ∈ writes) :
    apply shared writes w.1 w.2.1 = w.2.2 := by
  induction writes generalizing shared with
  | nil => exact absurd hw List.not_mem_nil
  | cons x rest ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hd
    rcases List.mem_cons.mp hw with rfl | hw
    · simp only [apply, List.foldl_cons]
      rw [show rest.foldl write (write shared w) = apply (write shared w) rest from rfl,
        apply_other _ rest fun y hy e => hd.1 ⟨y, hy, e⟩]
      simp [write]
    · exact ih hd.2 _ hw

/-! ## Lanes that interleave their writes -/

/-- `ws` is the lanes' write lists `ls` run concurrently: an interleaving that keeps each lane's
writes in its own order. -/
inductive Interleaving {β : Type} : List (List β) → List β → Prop
  /-- Lanes with nothing left to write interleave to no writes. -/
  | nil {ls : List (List β)} (h : ∀ l ∈ ls, l = []) : Interleaving ls []
  /-- The next write is the first remaining write `w` of some lane `i`. -/
  | step {ls : List (List β)} {i : Nat} {w : β} {rest ws : List β} (hi : i < ls.length)
      (h : ls[i] = w :: rest) (hrest : Interleaving (ls.set i rest) ws) : Interleaving ls (w :: ws)

/-- An interleaving of the lanes' write lists is a permutation of their concatenation in lane
order. -/
theorem Interleaving.perm {β : Type} {ls : List (List β)} {ws : List β} (h : Interleaving ls ws) :
    ws.Perm ls.flatten := by
  induction h with
  | nil h =>
    rw [List.flatten_eq_nil_iff.mpr h]
  | @step ls i w rest ws hi hw _ ih =>
    have hsplit : ls = ls.take i ++ (w :: rest) :: ls.drop (i + 1) := by
      rw [← hw, ← List.drop_eq_getElem_cons hi, List.take_append_drop]
    have hset : ls.set i rest = ls.take i ++ rest :: ls.drop (i + 1) := by
      rw [List.set_eq_take_append_cons_drop, ite_eq_left hi]
    rw [hset, List.flatten_append, List.flatten_cons] at ih
    conv => rhs; rw [hsplit]
    rw [List.flatten_append, List.flatten_cons, List.cons_append]
    exact (ih.cons w).trans (List.perm_middle.symm.trans (by simp))

/-- **However the lanes interleave their writes, a phase stages the same values**: any
interleaving of disjoint lane writes leaves the storage `runBlock` gives, which applies them in
lane order. -/
theorem Interleaving.apply {ls : List (List (Write α))} {ws : List (Write α)}
    (h : Interleaving ls ws) (hd : (ls.flatten.map fun w => (w.1, w.2.1)).Nodup)
    (shared : Shared α) : apply shared ws = apply shared ls.flatten :=
  apply_perm h.perm ((h.perm.map _).nodup_iff.mpr hd) shared

/-! ## Evaluating a block -/

section Run

variable (arithmetic : Arithmetic α) (read : Reader α)

/-- A defined successful value followed by `f` is `f` of the value. -/
theorem defined_ok_bind {β γ : Type} (x : β) (f : β → ExceptT Error Option γ) :
    defined (pure x) >>= f = f x := rfl

/-- **A round of lanes that stage and step.** When every lane's stage writes `W ℓ`, the writes
are disjoint, and every lane's step from state `S ℓ`, reading the storage they leave, gives
`S' ℓ`, the round leaves that storage and those states. -/
theorem Program.round_ok (p : Program α) (block r : Nat) (shared : Shared α)
    (S S' : Nat → Fin p.state → α) (W : Nat → List (Write α))
    (hW : ∀ ℓ < p.lanes,
      p.stage.run arithmetic read r.toUInt64 (thread p.lanes block ℓ) = .ok (W ℓ))
    (hd : DisjointWrites p.shared ((List.range p.lanes).map W).flatten)
    (hS : ∀ ℓ < p.lanes, p.step.eval arithmetic
      (reader read p.inputs p.shared (apply shared ((List.range p.lanes).map W).flatten))
      (Env.slots (t := .scalar) p.state (S ℓ) (Env.stage r.toUInt64 (thread p.lanes block ℓ))) =
        .ok (S' ℓ)) :
    p.round arithmetic read block r (shared, (List.range p.lanes).map S) =
      pure (apply shared ((List.range p.lanes).map W).flatten, (List.range p.lanes).map S') := by
  unfold Program.round
  rw [TorchLean.List.mapM_eq_pure (m := Except Error) _ W _
    fun ℓ hℓ => hW ℓ (List.mem_range.mp hℓ), defined_ok_bind]
  simp only [hd, ↓reduceIte]
  rw [List.zipIdx_map_range, TorchLean.List.mapM_eq_pure (m := Except Error) _ (fun x => S' x.2) _
    (fun x hx => by
      obtain ⟨ℓ, hℓ, rfl⟩ := List.mem_map.mp hx
      exact hS ℓ (List.mem_range.mp hℓ)), defined_ok_bind, List.map_map]
  rfl

/-- **Rounds of lanes.** When every round takes the lanes' states `S r` to `S (r + 1)` whatever the
storage holds, the rounds take `S 0` to `S rounds`. -/
theorem Program.rounds_ok (p : Program α) (block : Nat) (S : Nat → Nat → Fin p.state → α)
    (hround : ∀ r < p.rounds, ∀ shared, ∃ shared', p.round arithmetic read block r
      (shared, (List.range p.lanes).map (S r)) =
        pure (shared', (List.range p.lanes).map (S (r + 1))))
    (shared : Shared α) : ∃ shared', (List.range p.rounds).foldlM
      (fun now r => p.round arithmetic read block r now) (shared, (List.range p.lanes).map (S 0)) =
        pure (shared', (List.range p.lanes).map (S p.rounds)) := by
  suffices ∀ n ≤ p.rounds, ∃ shared', (List.range n).foldlM
      (fun now r => p.round arithmetic read block r now) (shared, (List.range p.lanes).map (S 0)) =
        pure (shared', (List.range p.lanes).map (S n)) from this p.rounds (Nat.le_refl _)
  intro n hn
  induction n with
  | zero => exact ⟨shared, rfl⟩
  | succ n ih =>
    obtain ⟨sh, hsh⟩ := ih (by omega)
    obtain ⟨sh', hsh'⟩ := hround n (by omega) sh
    refine ⟨sh', ?_⟩
    rw [List.range_succ, List.foldlM_append, hsh]
    simp only [List.foldlM_cons, List.foldlM_nil]
    rw [show (pure (sh, (List.range p.lanes).map (S n)) : ExceptT Error Option _) >>=
      (fun now => p.round arithmetic read block n now >>= fun x => pure x) =
      p.round arithmetic read block n (sh, (List.range p.lanes).map (S n)) >>= fun x => pure x
      from rfl, hsh']
    rfl

/-- **A block of lanes.** When every lane's initial state is `S 0 ℓ`, the rounds take the lanes'
states `S r` to `S (r + 1)` whatever the storage holds, and every lane's stores from `S rounds ℓ`
are `out ℓ`, the block stores `out 0`, `out 1`, … in lane order, whatever the storage held. -/
theorem Program.runBlock_ok (p : Program α) (block : Nat) (S : Nat → Nat → Fin p.state → α)
    (hinit : ∀ ℓ < p.lanes,
      p.init.eval arithmetic read (Env.output (thread p.lanes block ℓ)) = .ok (S 0 ℓ))
    (hround : ∀ r < p.rounds, ∀ shared, ∃ shared', p.round arithmetic read block r
      (shared, (List.range p.lanes).map (S r)) =
        pure (shared', (List.range p.lanes).map (S (r + 1))))
    (out : Nat → List (UInt64 × α))
    (hstores : ∀ ℓ < p.lanes,
      p.stores arithmetic read (thread p.lanes block ℓ) (S p.rounds ℓ) = .ok (out ℓ))
    (junk : Shared α) :
    p.runBlock arithmetic read block junk = pure ((List.range p.lanes).map out).flatten := by
  obtain ⟨sh, hsh⟩ := p.rounds_ok arithmetic read block S hround junk
  unfold Program.runBlock
  rw [TorchLean.List.mapM_eq_pure (m := Except Error) _ (S 0) _
    (fun ℓ hℓ => hinit ℓ (List.mem_range.mp hℓ)), defined_ok_bind, hsh]
  show (do
      let stores ← defined (((List.range p.lanes).map (S p.rounds)).zipIdx.mapM fun x =>
        p.stores arithmetic read (thread p.lanes block x.2) x.1)
      pure stores.flatten : ExceptT Error Option _) = _
  rw [List.zipIdx_map_range, TorchLean.List.mapM_eq_pure (m := Except Error) _ (fun x => out x.2) _
    (fun x hx => by
      obtain ⟨ℓ, hℓ, rfl⟩ := List.mem_map.mp hx
      exact hstores ℓ (List.mem_range.mp hℓ)), defined_ok_bind, List.map_map]
  rfl

end Run

end TorchLean.Kernel.Block

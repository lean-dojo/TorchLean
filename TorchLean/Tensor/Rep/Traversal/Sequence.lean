/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Rep.Pointwise

/-!
# Finite optional traversal

A successful finite traversal returns, at every coordinate, the value produced by that
coordinate's action, including over an empty index type. An `Except` traversal fails when any one
of its actions fails, and so does a tensor built by `generateFlatM` from such actions. Public
statements use only the returned function or tensor, and the intermediate `Vector` stays inside
private lemmas.
-/

public section

universe u v

namespace TorchLean.Tensor

/-- Sequencing a pure finite family retains the original indexed values. -/
@[simp] theorem sequenceFinM_pure {m : Type u → Type v} [Monad m] [LawfulMonad m]
    {α : Type u} {n : Nat} (values : Fin n → α) :
    sequenceFinM (pure ∘ values : Fin n → m α) = pure values := by
  unfold sequenceFinM
  rw [Vector.ofFnM_pure_comp]
  simp only [pure_bind]
  congr 1
  funext index
  simp [Vector.get]
  congr 1

/-- Each coordinate of a successful finite traversal is the value returned at that coordinate. -/
private theorem vector_ofFnM_get_of_eq_some {α : Type u} {n : Nat}
    {f : Fin n → Option α} {values : Vector α n}
    (h : Vector.ofFnM f = some values) (i : Fin n) : f i = some (values.get i) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
      rw [Vector.ofFnM_succ] at h
      obtain ⟨collected, hp, ht⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨last, hl, hv⟩ := Option.bind_eq_some_iff.mp ht
      have heq : collected.push last = values := Option.some.inj hv
      subst values
      refine Fin.lastCases ?_ (fun j => ?_) i
      · change f (Fin.last n) = some ((collected.push last)[n])
        simpa using hl
      · change f j.castSucc = some ((collected.push last)[j.val])
        rw [Vector.getElem_push_lt j.isLt]
        exact ih hp j

/-- If `Tensor.sequenceFinM f` returns `some values`, each `f i` returns `some (values i)`, for any
`n`. -/
theorem sequenceFinM_get_of_eq_some {α : Type u} {n : Nat}
    {f : Fin n → Option α} {values : Fin n → α}
    (h : sequenceFinM f = some values) (i : Fin n) :
    f i = some (values i) := by
  unfold sequenceFinM at h
  obtain ⟨vector, hv, heq⟩ := Option.bind_eq_some_iff.mp h
  have heq : vector.get = values := Option.some.inj heq
  rw [← heq]
  exact vector_ofFnM_get_of_eq_some hv i

/-- A finite `Except` traversal into a `Vector` fails when the action at any one index fails. -/
private theorem vector_ofFnM_isOk_eq_false {ε : Type v} {β : Type u} {n : Nat}
    {f : Fin n → Except ε β} (i : Fin n) (h : (f i).isOk = false) :
    (Vector.ofFnM f).isOk = false := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
      rw [Vector.ofFnM_succ]
      cases hp : Vector.ofFnM fun j => f j.castSucc with
      | error e => rfl
      | ok collected =>
          refine Fin.lastCases (motive := fun i => (f i).isOk = false → _) (fun hl => ?_)
            (fun j hj => ?_) i h
          · cases hf : f (Fin.last n) with
            | error e => rfl
            | ok last => rw [hf] at hl; cases hl
          · have := ih (f := fun j => f j.castSucc) j hj
            rw [hp] at this
            cases this

/-- `Tensor.sequenceFinM f` over `Except` fails when `f i` fails at any one index `i`. -/
theorem sequenceFinM_isOk {ε : Type v} {β : Type u} {n : Nat} {f : Fin n → Except ε β}
    (i : Fin n) (h : (f i).isOk = false) : (sequenceFinM f).isOk = false := by
  unfold sequenceFinM
  have hv := vector_ofFnM_isOk_eq_false i h
  cases hf : Vector.ofFnM f with
  | error e => rfl
  | ok values => rw [hf] at hv; cases hv

/-- A tensor built by `Tensor.generateFlatM` over `Except` fails when the action at any one flat
index fails. -/
theorem generateFlatM_isOk {ε : Type v} {β : Type u} [Storage β] {s : Shape}
    {f : Fin s.size → Except ε β} (j : Fin s.size) (h : (f j).isOk = false) :
    (generateFlatM s f).isOk = false := by
  unfold generateFlatM
  have hv := sequenceFinM_isOk j h
  cases hf : sequenceFinM f with
  | error e => rfl
  | ok values => rw [hf] at hv; cases hv

end TorchLean.Tensor

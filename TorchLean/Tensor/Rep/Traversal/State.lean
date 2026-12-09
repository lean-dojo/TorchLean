/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Rep.Pointwise

/-!
# Finite stateful traversal

A finite traversal in `StateT β Id` whose action at `k` replaces the state `s` by `step k s` and
returns it computes the running values of `step` from left to right
(`sequenceFinM_modifyGet_apply`): the value at `k` is `step k` of the value at `k - 1`, or of the
initial state at `0`. `Tensor.scanr` runs such a traversal. As in `Traversal/Sequence.lean`, the
public statement uses only the returned function, and the intermediate `Vector` stays inside one
private lemma.
-/

public section

namespace TorchLean.Tensor

/-- A traversal in `StateT β Id` whose action at `k` replaces the state `s` by `step k s` and
returns it: the value at `k` is `step k` of the value at `k - 1`, or of the initial state at `0`,
and the final state is the last value. -/
private theorem vector_ofFnM_run_step {β : Type} {n : Nat} (step : Fin n → β → β)
    (initial : β) (values : Vector β n) (final : β)
    (hrun : ((Vector.ofFnM (m := StateT β Id)
      fun k => modifyGet fun s => (step k s, step k s)).run initial).run = (values, final)) :
    (∀ k : Fin n, values[k.val] = step k
      (if k.val = 0 then initial else values[k.val - 1]'(by have := k.isLt; omega))) ∧
      final = if h : n = 0 then initial else values[n - 1]'(by omega) := by
  induction n generalizing final with
  | zero =>
      rw [Vector.ofFnM_zero] at hrun
      obtain ⟨-, rfl⟩ := Prod.mk.inj hrun
      exact ⟨fun k => k.elim0, by simp⟩
  | succ n ih =>
      set prev := ((Vector.ofFnM (m := StateT β Id) fun k : Fin n =>
        modifyGet fun s => (step k.castSucc s, step k.castSucc s)).run initial).run
      obtain ⟨hvalues, hfinal⟩ :=
        ih (fun k => step k.castSucc) prev.1 prev.2 Prod.mk.eta.symm
      have hstep : ((Vector.ofFnM (m := StateT β Id)
          fun k => modifyGet fun s => (step k s, step k s)).run initial).run =
          (prev.1.push (step (Fin.last n) prev.2), step (Fin.last n) prev.2) := by
        rw [Vector.ofFnM_succ]
        rfl
      rw [hstep, Prod.mk.injEq] at hrun
      obtain ⟨rfl, rfl⟩ := hrun
      refine ⟨fun k => ?_, by simp⟩
      refine Fin.lastCases ?_ (fun j => ?_) k
      · show (prev.1.push _)[n] = step (Fin.last n)
          (if n = 0 then initial else (prev.1.push _)[n - 1]'(by omega))
        rw [Vector.getElem_push_eq]
        congr 1
        rw [hfinal]
        by_cases h : n = 0
        · simp [h]
        · rw [dite_eq_right h, ite_eq_right h, Vector.getElem_push_lt (by omega)]
      · have hj := j.isLt
        show (prev.1.push _)[j.val] = step j.castSucc
          (if j.val = 0 then initial else (prev.1.push _)[j.val - 1]'(by omega))
        rw [Vector.getElem_push_lt hj, hvalues j]
        show step j.castSucc _ = step j.castSucc _
        congr 1
        by_cases h : j.val = 0
        · rw [ite_eq_left h, ite_eq_left h]
        · rw [ite_eq_right h, ite_eq_right h, Vector.getElem_push_lt (by omega)]

/-- Entry `k` of `sequenceFinM` in `StateT β Id`, over the actions that replace the state `s` by
`step k s` and return it, is `step k` of entry `k - 1`, or of the initial state at `0`. -/
theorem sequenceFinM_modifyGet_apply {β : Type} {n : Nat} (step : Fin n → β → β)
    (initial : β) (k : Fin n) :
    ((sequenceFinM (m := StateT β Id)
        fun k => modifyGet fun s => (step k s, step k s)).run initial).run.1 k =
      step k (if k.val = 0 then initial else
        ((sequenceFinM (m := StateT β Id)
          fun k => modifyGet fun s => (step k s, step k s)).run initial).run.1
            ⟨k.val - 1, by have := k.isLt; omega⟩) :=
  (vector_ofFnM_run_step step initial _ _ Prod.mk.eta.symm).1 k

end TorchLean.Tensor

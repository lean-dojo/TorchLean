/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.ShapeChange
public import TorchLean.Tensor.Rep.Traversal.State

/-!
# Right-to-Left Scans

`Tensor.scanr step initial values` satisfies the recursion it is written for (`getElem_scanr`):
entry `i` is `step values[i]` applied to entry `i + 1`, and the last entry is `step values[n - 1]`
applied to `initial`. The proof runs the state-passing traversal of `scanrM` in `StateT β Id`
through `sequenceFinM_modifyGet_apply`.
-/

public section

namespace TorchLean.Tensor

/-- Entry `i` of `scanr step initial values` is `step values[i]` applied to entry `i + 1`, and the
last entry is `step` applied to `initial`. -/
theorem getElem_scanr {α β : Type} [Storage α] [Storage β] {n : Nat} (step : α → β → β)
    (initial : β) (values : Tensor α [n]) (i : Fin n) :
    (scanr step initial values)[i] = step values[i]
      (if h : i.val + 1 < n then (scanr step initial values)[(⟨i.val + 1, h⟩ : Fin n)]
        else initial) := by
  let g : Fin (Shape.size [n]) → β → β := fun flat =>
    step values[(⟨flat.val, by simpa using flat.isLt⟩ : Fin n).rev]
  set trace := ((sequenceFinM (m := StateT β Id)
    fun k => modifyGet fun s => (g k s, g k s)).run initial).run
  have hvalues : ∀ k : Fin (Shape.size [n]), trace.1 k =
      g k (if k.val = 0 then initial else trace.1 ⟨k.val - 1, by have := k.isLt; omega⟩) :=
    sequenceFinM_modifyGet_apply g initial
  have hentry : ∀ j : Fin n, (scanr step initial values)[j] =
      trace.1 ⟨j.rev.val, by simpa using j.rev.isLt⟩ := by
    intro j
    have hscan : scanr step initial values = ofFn fun index : Fin n =>
        (Tensor.ofFlatFn trace.1 : Tensor β [n]) (index.rev, PUnit.unit) := rfl
    rw [hscan]
    change ofFn _ (j, PUnit.unit) = _
    simp only [ofFn_apply, Tensor.get_ofFlatFn]
    rw [show Shape.Coord.linearize (s := [n]) (j.rev, PUnit.unit) =
      ⟨j.rev.val, by simpa using j.rev.isLt⟩ from
        Fin.ext (Shape.Coord.val_linearize_vector j.rev)]
  have hi := i.isLt
  have hsize : Shape.size [n] = n := by simp
  rw [hentry i]
  change trace.1 ⟨n - (i.val + 1), by omega⟩ = _
  rw [hvalues ⟨n - (i.val + 1), by omega⟩]
  have hrev : (⟨n - (i.val + 1), by omega⟩ : Fin n).rev = i :=
    Fin.ext (by simp only [Fin.val_rev]; omega)
  show step values[(⟨n - (i.val + 1), _⟩ : Fin n).rev] _ = _
  rw [hrev]
  congr 1
  by_cases hnext : i.val + 1 < n
  · rw [ite_eq_right (show ¬n - (i.val + 1) = 0 by omega), dite_eq_left hnext, hentry]
    exact congrArg trace.1 (Fin.ext (by simp only [Fin.val_rev]; omega))
  · rw [ite_eq_left (show n - (i.val + 1) = 0 by omega), dite_eq_right hnext]

end TorchLean.Tensor

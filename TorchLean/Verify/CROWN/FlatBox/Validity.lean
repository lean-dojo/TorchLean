/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Real

/-!
# Valid boxes over `ℝ`

A vector box is valid (`Box.Valid`) when `lo ≤ hi` at every coordinate, and a flat box is valid
(`FlatBox.Valid`) when its vector box is.

Over `ℝ`, a box that contains a point is valid (`Box.valid_of_contains`) and a valid box contains
its lower endpoint (`Box.contains_lo_of_valid`). Point boxes are valid at every scalar type with a
reflexive order (`Box.valid_point`), and so is every row of a valid flat box (`FlatBox.valid_row`).
Interval addition, subtraction and ReLU keep boxes valid (`Box.valid_add_real`,
`Box.valid_sub_real`, `FlatBox.valid_relu_real`), and so does `FlatBox.zip?` of such an operation
whenever it gives a box (`FlatBox.valid_zip?_real`). On valid inputs the linear rules give valid
boxes: `IBP.linear` (`IBP.linear_valid_real`, from `IBP.linear_sound_real`), and `FlatBox.linear?`
at any number of rows whenever it gives a box (`FlatBox.valid_linear?_real`); at any scalar type its
box has `rows * p.outDim` entries (`FlatBox.linear?_dim`).
-/

@[expose] public section

namespace TorchLean.CROWN

open Tensor

namespace Box

/-- A vector box that contains a point is valid. -/
theorem valid_of_contains {n : Nat} (B : Box ℝ [n]) (x : Tensor ℝ [n])
    (hx : Box.Contains (α := ℝ) B x) : B.Valid := by
  intro i
  exact le_trans (hx i).1 (hx i).2

/-- A valid vector box contains its lower endpoint `B.lo`. -/
theorem contains_lo_of_valid {n : Nat} (B : Box ℝ [n]) (hB : B.Valid) :
    Box.Contains (α := ℝ) B B.lo := by
  intro i
  exact ⟨le_rfl, hB i⟩

/-- The interval sum `Box.add B₁ B₂` of two valid vector boxes over `ℝ` is valid. -/
theorem valid_add_real {n : Nat} (B₁ B₂ : Box ℝ [n]) (h₁ : B₁.Valid) (h₂ : B₂.Valid) :
    (Box.add (α := ℝ) B₁ B₂).Valid := by
  intro i
  simp only [Box.add, getScalar_zipWith]
  exact add_le_add (h₁ i) (h₂ i)

/-- The interval difference `Box.sub B₁ B₂` of two valid vector boxes over `ℝ` is valid. -/
theorem valid_sub_real {n : Nat} (B₁ B₂ : Box ℝ [n]) (h₁ : B₁.Valid) (h₂ : B₂.Valid) :
    (Box.sub (α := ℝ) B₁ B₂).Valid := by
  intro i
  simp only [Box.sub, getScalar_zipWith]
  exact sub_le_sub (h₁ i) (h₂ i)

end Box

namespace FlatBox

/-- Every row `B.row width r` of a valid flat box `B` is valid; an entry past the end of `B` reads
`0` at both endpoints. -/
theorem valid_row (B : FlatBox ℝ) (hB : B.Valid) (width r : Nat) : (B.row width r).Valid := by
  obtain ⟨d, lo, hi⟩ := B
  intro j
  simp only [FlatBox.row, Tensor.getScalar_ofFn]
  by_cases hk : r * width + j.val < d
  · rw [getAtOrZero_eq_getScalar lo ⟨_, hk⟩, getAtOrZero_eq_getScalar hi ⟨_, hk⟩]
    exact hB ⟨_, hk⟩
  · simp [getAtOrZero_stackLeading_cons, hk]

/-- The ReLU image `FlatBox.relu B` of a valid flat box over `ℝ` is valid. -/
theorem valid_relu_real (B : FlatBox ℝ) (hB : B.Valid) : (FlatBox.relu (α := ℝ) B).Valid := by
  change ∀ i : Fin B.dim,
    (Tensor.map (fun x => Activation.relu (α := ℝ) x) B.box.lo).getScalar i ≤
      (Tensor.map (fun x => Activation.relu (α := ℝ) x) B.box.hi).getScalar i
  intro i
  rw [getScalar_map, getScalar_map]
  simpa only [Activation.relu_eq_max] using max_le_max (hB i) (le_refl 0)

/-- `FlatBox.zip? op B₁ B₂` of two valid flat boxes over `ℝ` is valid whenever it gives a box, for
an `op` that keeps vector boxes valid, such as `Box.add` and `Box.sub` (`Box.valid_add_real`,
`Box.valid_sub_real`). -/
theorem valid_zip?_real {op : ∀ {n : Nat}, Box ℝ [n] → Box ℝ [n] → Box ℝ [n]}
    (hop : ∀ {n : Nat} (B₁ B₂ : Box ℝ [n]), B₁.Valid → B₂.Valid → (op B₁ B₂).Valid)
    {B₁ B₂ B : FlatBox ℝ} (h₁ : B₁.Valid) (h₂ : B₂.Valid) (h : FlatBox.zip? op B₁ B₂ = some B) :
    B.Valid := by
  obtain ⟨d₁, b₁⟩ := B₁
  obtain ⟨d₂, b₂⟩ := B₂
  by_cases hd : d₂ = d₁
  · subst hd
    simp only [FlatBox.zip?, dite_true, Option.some.injEq] at h
    subst h
    exact hop _ _ h₁ h₂
  · simp [FlatBox.zip?, hd] at h

end FlatBox

/-- If the vector boxes `xB` and `bB` are valid, then so is `IBP.linear W xB bB` (over `ℝ`). -/
theorem IBP.linear_valid_real {m n : Nat}
    (W : Tensor ℝ [m, n])
    (xB : Box ℝ [n])
    (bB : Box ℝ [m])
    (hxB : xB.Valid) (hbB : bB.Valid) :
    (IBP.linear (α := ℝ) W xB bB).Valid :=
  Box.valid_of_contains (IBP.linear (α := ℝ) W xB bB) _
    (IBP.linear_sound_real W xB bB xB.lo bB.lo
      (Box.contains_lo_of_valid xB hxB) (Box.contains_lo_of_valid bB hbB))

namespace FlatBox

/-- On a valid input box `Xin`, `linear? p rows Xin` is none or a valid box (over `ℝ`). -/
theorem valid_linear?_real (p : SomeLinear ℝ) (rows : Nat) (Xin : FlatBox ℝ) (hXin : Xin.Valid) :
    match FlatBox.linear? p rows Xin with
    | none => True
    | some Bout => Bout.Valid := by
  by_cases hdim : Xin.dim = rows * p.inDim
  · simp only [FlatBox.linear?, hdim, ↓reduceIte, FlatBox.ofRows, FlatBox.Valid, Box.Valid]
    intro k
    simp only [Tensor.getScalar_ofFn, Array.getElem_ofFn]
    exact IBP.linear_valid_real p.layer.weight _ _ (FlatBox.valid_row Xin hXin _ _)
      (Box.valid_point le_refl p.layer.bias) k.modNat
  · simp [FlatBox.linear?, hdim]

/-- At an input of width `rows * p.inDim`, `linear? p rows` gives a box of width
`rows * p.outDim`, at any scalar type. -/
theorem linear?_dim {α : Type} [Storage α] [Context α] [BoundOps α] (p : SomeLinear α)
    (rows : Nat) (Xin : FlatBox α) (h : Xin.dim = rows * p.inDim) :
    (FlatBox.linear? p rows Xin).map (·.dim) = some (rows * p.outDim) := by
  simp [FlatBox.linear?, h, FlatBox.ofRows]

end FlatBox

end TorchLean.CROWN

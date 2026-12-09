/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.FlatBox.Transfer

/-!
# Coverage of input subdivision

`splitAt_covers` proves that subdividing a box loses no point comparable with the cut, which over
`ℝ` is every point (`le_total`). The split sets one upper endpoint and one lower endpoint to the
same cut, and every such point of the original box lies in at least one child, points on the cut
included. The comparability is a premise because a NaN coordinate of an IEEE box compares with
nothing. The cut is arbitrary, so the result holds whatever
midpoint arithmetic chose it and whatever layers are evaluated afterwards. It does not establish
soundness of an arbitrary enclosure procedure passed to `Refinement.bound`.
-/

public section

namespace TorchLean.CROWN.Graph.Refinement

/-- Subdividing at a shared coordinate cut never loses an original input comparable with the cut. -/
theorem splitAt_covers {α : Type} [Storage α] [Context α] (box : FlatBox α) (axis : Fin box.dim)
    (cut : α) (x : Fin box.dim → α)
    (hx : ∀ i, box.box.lo.getScalar i ≤ x i ∧ x i ≤ box.box.hi.getScalar i)
    (hcomparable : x axis ≤ cut ∨ cut ≤ x axis) :
    (∀ i, (splitAt box axis cut).1.box.lo.getScalar i ≤ x i ∧
      x i ≤ (splitAt box axis cut).1.box.hi.getScalar i) ∨
    (∀ i, (splitAt box axis cut).2.box.lo.getScalar i ≤ x i ∧
      x i ≤ (splitAt box axis cut).2.box.hi.getScalar i) := by
  dsimp only [splitAt]
  rcases hcomparable with hcut | hcut
  · left
    intro i
    by_cases hi : i = axis
    · subst i
      simpa [splitAt] using And.intro (hx axis).1 hcut
    · simpa only [splitAt, Tensor.getScalar_ofFn, ite_eq_right hi] using hx i
  · right
    intro i
    by_cases hi : i = axis
    · subst i
      simpa [splitAt] using And.intro hcut (hx axis).2
    · simpa only [splitAt, Tensor.getScalar_ofFn, ite_eq_right hi] using hx i

end TorchLean.CROWN.Graph.Refinement

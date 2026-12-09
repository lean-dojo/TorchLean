/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Einops.Lowering.Einsum

/-!
# Einsum in a reduction order

`einsum checked inputTensors order` adds the contracted products of each output entry in the order
`order`, through `einsum.contraction order`: with no contracted axis an output entry is its product;
otherwise it is `ReduceOrder.fold` from zero over the contracted coordinates in row-major flat
order. The products keep the operand order of `einsumInputProduct`.

- `einsum.contraction_leftFold`: in `leftFold` the contraction is `Semantics.contraction`, by
  `Shape.Coord.foldl_eq_foldl_finRange`, so `einsum_eq_fold` gives `einsum` in every order, the left
  fold included, through `einsum.contraction`.
- `einsum.contraction_eq_contraction`, `einsum_eq_leftFold`: with an associative and commutative
  addition every order that covers the contracted coordinates gives the left fold, over `ℝ` among
  others.
-/

@[expose] public section

namespace TorchLean.Shape.Coord

/-- The row-major coordinate fold is the fold over the flat indices in order. -/
theorem foldl_eq_foldl_finRange {β : Type} (shape : Shape) (step : β → Coord shape → β)
    (init : β) :
    Coord.foldl shape step init =
      (List.finRange (Shape.size shape)).foldl (fun acc i => step acc (Coord.unlinearize i))
        init := by
  rw [← Tensor.foldl_coordinates_eq_foldl, Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_foldl_finRange]
  simp only [Tensor.coordinates, Tensor.ofCoordFn, Tensor.getFlat_ofFlatFn, id_eq]

end TorchLean.Shape.Coord

namespace TorchLean.Einops.Lowering

open Shape (Coord)
open Tensor (ReduceOrder)

/-- In the left fold, `einsum.contraction` is `Semantics.contraction`. -/
theorem einsum.contraction_leftFold {R : Type} [Add R] [OfNat R 0] :
    (shape : Shape) → (values : Coord shape → R) →
      einsum.contraction .leftFold shape values = Semantics.contraction shape values
  | [], _ => rfl
  | length :: shape, values => by
    simp only [einsum.contraction, Semantics.contraction, ReduceOrder.fold_leftFold,
      Shape.Coord.foldl_eq_foldl_finRange]

/-- With an associative and commutative addition, `einsum.contraction` in an order that covers the
coordinates of the shape is `Semantics.contraction`. -/
theorem einsum.contraction_eq_contraction {R : Type} [AddCommSemigroup R] [OfNat R 0]
    {order : ReduceOrder} :
    (shape : Shape) → order.Covers (Shape.size shape) → (values : Coord shape → R) →
      einsum.contraction order shape values = Semantics.contraction shape values
  | [], _, _ => rfl
  | length :: shape, hcov, values => by
    rw [← einsum.contraction_leftFold]
    exact ReduceOrder.fold_eq_leftFold (β := R) hcov add_assoc add_comm _ _

/-- In every order, `einsum` adds the contracted products of each output entry with
`einsum.contraction` in that order. -/
theorem einsum_eq_fold {R : Type} [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R) (order : ReduceOrder) :
    einsum checked inputTensors order = Tensor.ofFlatFn fun o =>
      einsum.contraction order _
        (einsumInputProduct checked inputTensors (Coord.unlinearize o)) := by
  cases order
  · simp only [einsum]
    congr 1
    funext o
    exact (einsum.contraction_leftFold _ _).symm
  all_goals rfl

/-- With an associative and commutative addition, `einsum` in an order that covers the contracted
coordinates is the left fold. -/
theorem einsum_eq_leftFold {R : Type} [Storage R] [AddCommSemigroup R] [Mul R] [OfNat R 0]
    [OfNat R 1] {order : ReduceOrder} (checked : Einsum) (inputTensors : checked.InputTensors R)
    (hcov : order.Covers (Shape.size (checked.contractedAxes.map checked.axisLength))) :
    einsum checked inputTensors order = einsum checked inputTensors := by
  rw [einsum_eq_fold _ _ order, einsum_eq_fold _ _ .leftFold]
  congr 1
  funext o
  rw [einsum.contraction_eq_contraction _ hcov, einsum.contraction_leftFold]

end TorchLean.Einops.Lowering

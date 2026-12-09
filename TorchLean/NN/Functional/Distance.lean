/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Functional
public import TorchLean.NN.Ops.Pure

/-!
# Squared distances to a set of centres

`nn.functional.squaredDistances` is the one squared Euclidean distance of the library: from a point
of any shape to each of `k` centres stacked along a leading axis, in any interpreter. The k-means
layer `nn.kmeans` runs it per sample, and the vector-quantization codebook (`Codebook.distances`,
whose nearest code `KMeans.lloydStep` and `KMeans.plusPlus` also use) is its pure run.
`squaredDistances_id` unfolds that run, and over `ℝ` `squaredDistances_real` reads entry `i` as
`Σⱼ (xⱼ - cᵢⱼ)²`.
-/

@[expose] public section

namespace TorchLean
namespace nn.functional

open TorchLean.Tensor
open Ops

/-- The squared Euclidean distances `‖x - cᵢ‖²` of a point `x` to the centres `cᵢ`, the rows of
`centres : k :: event`: `Op.broadcast` of `x` to `k` rows, `Op.sub` of the centres, `Op.square`
and `sum` (one `Op.reduce`) over the event axes. PyTorch analogue: `torch.cdist(x, c) ** 2`. -/
def squaredDistances {α : Type} [Storage α] [Context α]
    {m : Type → Type} [Monad m] [Ops (m := m) (α := α)] {k : Nat} {event : Shape}
    (centres : Ref (m := m) (α := α) (.dim k event)) (x : Ref (m := m) (α := α) event) :
    m (Ref (m := m) (α := α) [k]) := do
  let toRows := Shape.CanBroadcastTo.expand_dims (n := k) (Shape.CanBroadcastTo.refl event)
  let rows ← Ops.apply (m := m) (α := α)
    (.broadcast (s := event) (t := .dim k event) toRows.dims toRows.broadcastDims) (x, ())
  let difference ← Ops.apply (m := m) (α := α) (.sub (s := .dim k event)) (rows, centres, ())
  let squared ← square (m := m) (α := α) difference
  let distances ← sum (m := m) (α := α) squared
    (some ((Shape.dim k event).otherAxes [⟨0, by simp⟩]))
  pure (Ref.cast (Shape.eraseAxes_otherAxes_singleton (.dim k event) ⟨0, by simp⟩) distances)

/-- The pure run of `squaredDistances`: the tensor expression of its four operators. -/
theorem squaredDistances_id {α : Type} [Storage α] [Context α] {k : Nat} {event : Shape}
    (centres : Tensor α (.dim k event)) (x : Tensor α event) :
    squaredDistances (m := Id) centres x =
      castShape (Tensor.reduce .sum (Tensor.map Algebraic.square
          (Tensor.broadcast x (.dim k event)
            (Shape.CanBroadcastTo.expand_dims (Shape.CanBroadcastTo.refl event)).dims
            (Shape.CanBroadcastTo.expand_dims (Shape.CanBroadcastTo.refl event)).broadcastDims -
            centres))
        ((Shape.dim k event).otherAxes [⟨0, by simp⟩]) false (by simp))
        (Shape.eraseAxes_otherAxes_singleton (.dim k event) ⟨0, by simp⟩) :=
  rfl

/-- Over `ℝ`, entry `i` of the pure `squaredDistances` is `Σⱼ (xⱼ - cᵢⱼ)²`. -/
theorem squaredDistances_real {k d : Nat} (centres : Tensor ℝ [k, d]) (x : Tensor ℝ [d])
    (i : Fin k) :
    (squaredDistances (m := Id) centres x).getScalar i =
      ∑ j : Fin d, (x.getScalar j - (centres.unstack i).getScalar j) ^ 2 := by
  rw [Tensor.getScalar_eq_apply, squaredDistances_id]
  refine (Tensor.reduce_sum_otherAxes_apply (α := ℝ) (s := Shape.dim k (Shape.dim d .scalar))
    ⟨0, by simp⟩ _ (i, PUnit.unit)).trans ?_
  rw [Fintype.sum_prod_type]
  refine (Finset.sum_eq_single i (fun a _ hai => Finset.sum_eq_zero fun b _ =>
    ite_eq_right_iff.mpr fun h => absurd h hai) (fun h => absurd (Finset.mem_univ i) h)).trans ?_
  rw [Fintype.sum_prod_type]
  simp only [Finset.univ_unique, Finset.sum_singleton]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [ite_true, sq]
  have toRows := Shape.CanBroadcastTo.expand_dims (n := k) (Shape.CanBroadcastTo.refl [d])
  have row :
      Tensor.get (Tensor.broadcast x [k, d] toRows.dims toRows.broadcastDims) (i, j, default) =
        x.getScalar j := by
    rw [Tensor.broadcast_apply_of_extent_eq x _ _ (fun l => by fin_cases l; rfl),
      Tensor.getScalar_eq_apply]
    congr 1
  simp only [Tensor.map_apply, Tensor.sub_apply, row, Tensor.getScalar_eq_apply,
    Tensor.unstack_apply]
  rfl

end nn.functional
end TorchLean

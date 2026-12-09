/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Movement.BroadcastAdjoint

/-!
# Fibers of a reduction

Over a commutative additive monoid, an entry of a sum over `dims` is the sum of the input entries
that broadcasting back along `Shape.reduceAxes` reads from it (`reduce_sum_apply_eq_sum_ite`), so
the sum is `broadcastBackward` along `Shape.reduceAxes` (`reduce_sum_eq_broadcastBackward`), whose
adjoint for the finite dot product is the broadcast back (`dot_reduce_sum`). A tensor can be built
fiber by fiber (`ofFibers`). These hold for every list of axes, in any order, with or without
`keepdim`.
-/

@[expose] public section

namespace TorchLean

namespace Tensor

variable {s : Shape} {dims : List (Fin s.rank)} {keepdim : Bool}

/-- Over a commutative additive monoid, a sum over `dims` is `broadcastBackward` along the axes the
output broadcasts back to. -/
theorem reduce_sum_eq_broadcastBackward {α : Type} [Storage α] [AddCommMonoid α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) :
    reduce .sum x dims keepdim =
      broadcastBackward (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) x := by
  refine Tensor.ext fun o => ?_
  rw [reduce_sum_apply_eq_sum_ite, broadcastBackward_apply, ← Finset.sum_filter,
    Finset.sum_subtype (p := fun c => broadcastSource (s.reduceAxes dims keepdim)
      (s.reduce_broadcastDims dims keepdim) c = o) _ (fun c => by simp)]

/-- Over a non-unital non-associative semiring, the adjoint of a sum over `dims` for the finite dot
product is the broadcast back along `Shape.reduceAxes`. -/
theorem dot_reduce_sum {α : Type} [Storage α] [NonUnitalNonAssocSemiring α] (x : Tensor α s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (g : Tensor α (s.reduce dims keepdim)) :
    Tensor.dotProduct (reduce .sum x dims keepdim) g =
      Tensor.dotProduct x
        (broadcast g s (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim)) := by
  rw [reduce_sum_eq_broadcastBackward, dot_broadcastBackward]

/-- The tensor whose fiber over `dims` through each output coordinate `o` of the reduction is
`f o`: its entry at `c` is `f o` at the indices of `c` along `dims`, where `o` is the coordinate
that `c` broadcasts from. `f` is evaluated once at each output coordinate. -/
def ofFibers {α : Type} [Storage α] (dims : List (Fin s.rank)) (keepdim : Bool)
    (f : (s.reduce dims keepdim).Coord → Tensor α (s.selectAxes dims)) : Tensor α s :=
  let fibers := Array.ofFn fun k => f (Shape.Coord.unlinearize k)
  Tensor.ofCoordFn fun c =>
    let o := broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c
    have h : (Shape.Coord.linearize o).val < fibers.size := by simp [fibers]
    fibers[(Shape.Coord.linearize o).val] (listedCoord dims c)

/-- An entry of `ofFibers dims keepdim f` is `f` at the output coordinate it broadcasts from, read
at its indices along `dims`. -/
theorem ofFibers_apply {α : Type} [Storage α]
    (f : (s.reduce dims keepdim).Coord → Tensor α (s.selectAxes dims)) (c : s.Coord) :
    ofFibers dims keepdim f c =
      f (broadcastSource (s.reduceAxes dims keepdim) (s.reduce_broadcastDims dims keepdim) c)
        (listedCoord dims c) := by
  simp [ofFibers]

/-- The fiber of `ofFibers dims keepdim f` through `o` is `f o`. -/
theorem ofFibers_reduceSource {α : Type} [Storage α]
    (f : (s.reduce dims keepdim).Coord → Tensor α (s.selectAxes dims))
    (o : (s.reduce dims keepdim).Coord) (r : (s.selectAxes dims).Coord) :
    ofFibers dims keepdim f (s.reduceSource dims keepdim o r) = f o r := by
  rw [ofFibers_apply, broadcastSource_reduceSource, listedCoord_reduceSource]

/-- The pairing of `x` with `ofFibers dims keepdim f` is the sum over the output coordinates `o`
of the pairings of the fiber of `x` through `o` with `f o`. -/
theorem dotProduct_ofFibers {α : Type} [Storage α] [AddCommMonoid α] [Mul α] (x : Tensor α s)
    (f : (s.reduce dims keepdim).Coord → Tensor α (s.selectAxes dims)) :
    Tensor.dotProduct x (ofFibers dims keepdim f) =
      ∑ o, Tensor.dotProduct
        (Tensor.ofCoordFn fun r => x (s.reduceSource dims keepdim o r)) (f o) := by
  let e : (s.reduce dims keepdim).Coord × (s.selectAxes dims).Coord ≃ s.Coord :=
    { toFun := fun p => s.reduceSource dims keepdim p.1 p.2
      invFun := fun c => (broadcastSource (s.reduceAxes dims keepdim)
        (s.reduce_broadcastDims dims keepdim) c, listedCoord dims c)
      left_inv := fun p => Prod.ext (broadcastSource_reduceSource p.1 p.2)
        (listedCoord_reduceSource p.1 p.2)
      right_inv := fun c => reduceSource_broadcastSource_listedCoord c }
  simp only [Tensor.dotProduct, get_ofCoordFn]
  rw [← e.sum_comp, Fintype.sum_prod_type]
  simp only [e, Equiv.coe_fn_mk, ofFibers_reduceSource]

end Tensor

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Table.Movement
public import TorchLean.Tensor.Op.Table.Reduce

/-!
# Bridges from the operator table to the per-frontend definitions

Each theorem here says that one arm of `Op.rule?` computes what a separate definition computes, so
results about the definition can be read about the table. `(op.rule?).get rfl` is the arm's rule.
The arms are the one-axis reductions, the pullbacks of the scatter-add along one axis, the
selection at one index and the concatenation of two inputs.

The one-axis sum and mean are the arms of `Op.reduce` and `Op.mean`, read through the cast of
`Shape.reduce_singleton` to the shape without the reduced axis. `reduce_sum_singleton` and
`mean_singleton` give their forward maps and pullbacks on a nonempty axis. The scatter-add
along one axis is the sum arm of `Op.scatter` over every axis at the index tuples of
`Tensor.selectSources` (`scatter_select`). Its base receives the upstream gradient, and its updates
read that gradient at the selected indices, the way the index selection along one axis reads its
input. The selection at one index of an axis is the one-index `Op.slice` followed by the
`Op.reshape` that drops the axis (`indexAt_slice`). The value of `Op.cat` along the leading axis at
two sizes is the two-block `Tensor.cat` (`cat_parts_two`).
-/

@[expose] public section

open TorchLean.Shape (size size_cons size_nil)

namespace TorchLean.Op

open TorchLean.Tensor Shape

variable {α : Type} [Storage α] [Context α]

/-! ## Reductions -/

section Reductions

variable {s : Shape} (x : Tensor α s)

/-- Read through the cast of `Shape.reduce_singleton`, the arm of `Op.reduce` summing over the one
axis `axis` is `Tensor.reduce .sum` over that axis, and its pullback broadcasts the upstream
gradient along `axis`. -/
theorem reduce_sum_singleton (axis : Nat) [Shape.NonemptyAxis axis s]
    (dz : Tensor α (s.eraseIdx axis)) :
    let rule := (Op.reduce (s := s) .sum [⟨axis, Shape.AxisInBounds.proof⟩] false
      (fun h => absurd h (by decide))).rule? (α := α) |>.get rfl
    castShape (rule.forward (x, ())).1
          (Shape.reduce_singleton s ⟨axis, Shape.AxisInBounds.proof⟩) =
        castShape (Tensor.reduce .sum x [⟨axis, Shape.AxisInBounds.proof⟩] false)
          (Shape.reduce_singleton _ _) ∧
      (rule.backward (x, ()) (castShape dz
          (Shape.reduce_singleton s ⟨axis, Shape.AxisInBounds.proof⟩).symm, ())).1 =
        Tensor.broadcast dz s _ (s.eraseIdx_broadcastDims axis) := by
  refine ⟨rfl, ?_⟩
  simp only [Op.rule?_reduce, Option.get_some, Tensor.reduceBackward]
  apply Tensor.broadcast_castShape
  intro i
  simp only [Shape.reduceAxes]
  rw [Shape.val_getElem_otherAxes_singleton]
  rfl

/-- The arm of `Op.mean` over the one nonempty axis `axis`, read through the cast of
`Shape.reduce_singleton`: it divides the sum once by the axis size, and its pullback broadcasts
the upstream gradient along `axis` and divides each entry once by that size (`Algebraic.divNat`). -/
theorem mean_singleton (axis : Nat) [hv : Shape.NonemptyAxis axis s]
    (dz : Tensor α (s.eraseIdx axis)) :
    let rule := (Op.mean (s := s) [⟨axis, Shape.AxisInBounds.proof⟩] false).rule? (α := α)
      |>.get rfl
    castShape (rule.forward (x, ())).1
          (Shape.reduce_singleton s ⟨axis, Shape.AxisInBounds.proof⟩) =
        Tensor.map (Algebraic.divNat · (Shape.axisSize s axis))
          (castShape (Tensor.reduce .sum x [⟨axis, Shape.AxisInBounds.proof⟩] false)
            (Shape.reduce_singleton _ _)) ∧
      (rule.backward (x, ()) (castShape dz
          (Shape.reduce_singleton s ⟨axis, Shape.AxisInBounds.proof⟩).symm, ())).1 =
        Tensor.map (Algebraic.divNat · (Shape.axisSize s axis))
          (Tensor.broadcast dz s _ (s.eraseIdx_broadcastDims axis)) := by
  have hpos : 0 < s.extent ⟨axis, Shape.AxisInBounds.proof⟩ := hv.extent_pos _
  have hcount : (if Shape.size (s.selectAxes [⟨axis, Shape.AxisInBounds.proof⟩]) = 0
      then 1 else Shape.size (s.selectAxes [⟨axis, Shape.AxisInBounds.proof⟩])) =
      Shape.axisSize s axis := by
    rw [Shape.selectAxes_singleton]
    simp only [Shape.size_nil, Shape.size_cons, Nat.mul_one]
    rw [ite_eq_right (Nat.pos_iff_ne_zero.mp hpos)]
    exact (Shape.axisSize_eq_extent s ⟨axis, Shape.AxisInBounds.proof⟩).symm
  constructor
  · show castShape (Tensor.mean x _ false) _ = _
    rw [Tensor.mean, ← Tensor.map_castShape]
    simp only [hcount]
  · show Tensor.meanBackward _ false _ = _
    rw [Tensor.meanBackward]
    simp only [hcount]
    congr 1
    apply Tensor.broadcast_castShape
    intro i
    simp only [Shape.reduceAxes]
    rw [Shape.val_getElem_otherAxes_singleton]
    rfl

end Reductions

/-! ## Index selection -/

section Select

/-- For the scatter-add along `dim`, the sum arm of `Op.scatter` over every axis at the index tuples
of `Tensor.selectSources`, the base receives the upstream gradient. The updates, read at shape
`s.set dim count`, receive it gathered at the selected indices, as the index selection
reads its input. -/
theorem scatter_select {s : Shape} (dim : Fin s.rank) {count : Nat}
    (base : Tensor α s) (indices : Tensor (Fin (s.axisSize dim)) [count])
    (source : Tensor α (s.set dim count)) (g : Tensor α s) :
    let rule := (Op.scatter (t := s.set dim count) (.reduce .sum) (List.finRange s.rank)
      (List.nodup_finRange _)).rule? (α := α) |>.get rfl
    let index := Tensor.map (Port.IndexTuple.ofAxisTuple s.extent (List.finRange s.rank))
      (Tensor.selectSources dim indices)
    let hshape : s.set dim count ++ s.eraseAxes (List.finRange s.rank) =
        s.set dim count := by rw [Shape.eraseAxes_finRange, List.append_nil]
    (rule.backward (base, index, castShape source hshape.symm, ()) (g, ())).1 = g ∧
      castShape (rule.backward (base, index, castShape source hshape.symm, ()) (g, ())).2.2.1
          hshape =
        Tensor.gather g (s.selectDims dim) (s.selectBatch dim count)
          (Tensor.selectIndices dim indices) (s.set dim count)
          (.select s dim count) := by
  intro rule index hshape
  have hidx : Tensor.map (Port.IndexTuple.toAxisTuple s.extent (List.finRange s.rank)) index =
      Tensor.selectSources dim indices := by
    refine Tensor.ext fun u => ?_
    simp only [index, Tensor.map_apply]
    exact Port.IndexTuple.toAxisTuple_ofAxisTuple _ _ _
  refine ⟨rfl, ?_⟩
  show castShape (Tensor.scatterBackwardUpdates (.reduce .sum) (List.finRange s.rank)
      (List.nodup_finRange _)
      (Tensor.map (fun i => some (Port.IndexTuple.toAxisTuple _ _ i)) index) g) hshape = _
  rw [Tensor.scatterBackwardUpdates_eq_gather .sum (List.finRange s.rank) (List.nodup_finRange _)
    (Tensor.selectSources dim indices) fun j => by simp only [← hidx, Tensor.map_apply]]
  refine Tensor.ext fun u => ?_
  rw [castShape_apply, gather_select_apply]
  simp only [gather_apply]
  congr 1
  apply Shape.Coord.ext_val
  intro a
  rw [Shape.GatherValid.source, Shape.Coord.get_ofFun, dite_eq_left (List.mem_finRange a)]
  simp only [Fin.val_cast, selectSources, Tensor.get_ofCoordFn, Shape.Coord.val_get]
  rw [Coord.appendEquiv_reindexEq_cast_fst hshape]
  simp

/-- The selection at `index` along `dim` is the one-index slice along `dim` followed by the
reshape that drops the axis: its value is the reshape arm's value at the slice arm's value, and its
pullback is the slice arm's pullback of the reshape arm's pullback. -/
theorem indexAt_slice {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim))
    (x : Tensor α s) (g : Tensor α (s.eraseIdx dim)) :
    let hslice : Shape.SliceValid s [dim] [index.val] [index.val + 1] [1] :=
      Shape.sliceValid_singleton _ dim index.val 1 index.isLt
    let hsize :
        (s.slice [dim] [index.val] [index.val + 1] [1]).size = Shape.size (s.eraseIdx dim) := by
      rw [Shape.slice_singleton]; exact Shape.size_keepAxis _ dim
    let rule := (Op.indexAt dim index).rule? (α := α) |>.get rfl
    let slice := (Op.slice [dim] [index.val] [index.val + 1] [1] hslice).rule? (α := α) |>.get rfl
    let reshape := (Op.reshape hsize).rule? (α := α) |>.get rfl
    (rule.forward (x, ())).1 = (reshape.forward ((slice.forward (x, ())).1, ())).1 ∧
      (rule.backward (x, ()) (g, ())).1 =
        (slice.backward (x, ()) (reshape.backward ((slice.forward (x, ())).1, ()) (g, ()))).1 := by
  intro hslice hsize rule slice reshape
  exact ⟨rfl, rfl⟩

end Select

/-! ## Concatenation -/

section Concat

omit [Context α] in
/-- Two `cat`s along one axis with equal sizes and equal blocks are equal. -/
private theorem cat_congr {s : Shape} {k : Nat} (dim : Fin s.rank) {sizes sizes' : Fin k → Nat}
    (hs : sizes = sizes') {xs : (i : Fin k) → Tensor α (s.set dim (sizes i))}
    {xs' : (i : Fin k) → Tensor α (s.set dim (sizes' i))} (hx : ∀ i, HEq (xs i) (xs' i))
    (out : Shape) (hout : out = s.set dim (∑ i, sizes i))
    (hout' : out = s.set dim (∑ i, sizes' i)) :
    Tensor.cat dim sizes xs out hout = Tensor.cat dim sizes' xs' out hout' := by
  subst hs
  obtain rfl : xs = xs' := funext fun i => eq_of_heq (hx i)
  rfl

omit [Context α] in
/-- The inputs of `Op.cat` along the leading axis at two sizes, concatenated, are the two-block
`Tensor.cat` of the two inputs. -/
theorem cat_parts_two {n m : Nat} {s : Shape} (a : Tensor α (.dim n s))
    (b : Tensor α (.dim m s)) :
    Tensor.cat (s := .dim 0 s) ⟨0, Shape.AxisInBounds.proof⟩ [n, m].get
        (List.TProd.parts (fun n => Op.Element.scalar.port .value ((Shape.dim 0 s).set 0 n)) [n, m]
          (β := Port.Carrier α) (a, b, ()))
        ((Shape.dim 0 s).set 0 [n, m].sum) (by simp) =
      Tensor.cat (s := .dim 0 s) ⟨0, Shape.AxisInBounds.proof⟩ ![n, m]
        (Fin.cons a (Fin.cons b finZeroElim)) (.dim (n + m) s) := by
  exact cat_congr _ (by funext i; fin_cases i <;> rfl) (fun i => by fin_cases i <;> rfl) _ _ _

end Concat

end TorchLean.Op

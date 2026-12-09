/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.IR.MatmulLayout
public import TorchLean.Verify.CROWN.FlatBox.Real
public import TorchLean.Verify.CROWN.BoundOps.Interval

/-!
# The interval matrix product on flat boxes

`FlatBox.matmul` is the directed interval contraction of two flat boxes over the layout
`IR.MatmulDims`, with the scalar indexing and summation order of `IR.MatmulDims.matmulFlat`; it
reads an operand entry past the operand's length as zero. `FlatBox.matmul?` is the product the
bound passes take: none unless the operand lengths are the sizes of the layout's operand shapes.
`FlatBox.scale` multiplies each entry of a box by an interval, and `FlatBox.scalar?` reads the
interval of a box of length one and returns none at every other length. Over a lawful backend,
`FlatBox.matmul_encloses` proves that the product encloses `IR.MatmulDims.matmulFlat` on the real
vectors (`pointVector`) of enclosed operands, and `FlatBox.scale_encloses` and
`FlatBox.scalar?_encloses` prove the same for the scaled values.
-/

public section

namespace TorchLean.CROWN

open Tensor
open FloatLib.Numerics (Interval)

variable {α : Type} [Storage α] [Context α]
variable [BoundOps α]

open BoundOps


/-- Interval box of the matrix product over `dims`. Each output entry sums the `CROWN.Interval.mul`
products of the operand entries that `IR.MatmulDims.matmulFlat` pairs, in its order, rounding the
lower sum down and the upper sum up. -/
@[expose] def FlatBox.matmul (dims : IR.MatmulDims) (left right : FlatBox α) :
    FlatBox α :=
  let endpoints (index : Fin dims.outShape.size) : Interval α :=
    (List.range dims.inner).foldl (fun acc inner =>
      let leftIndex := dims.leftIndex index.val inner
      let rightIndex := dims.rightIndex index.val inner
      let product := Interval.mul (α := α)
        ⟨getAtOrZero left.box.lo [leftIndex], getAtOrZero left.box.hi [leftIndex]⟩
        ⟨getAtOrZero right.box.lo [rightIndex], getAtOrZero right.box.hi [rightIndex]⟩
      ⟨addDown acc.lo product.lo, addUp acc.hi product.hi⟩) ⟨0, 0⟩
  ⟨dims.outShape.size,
    Tensor.ofFn fun index => (endpoints index).lo,
    Tensor.ofFn fun index => (endpoints index).hi⟩

/-- The interval box of the matrix product over `dims` when the lengths of `left` and `right` are
the sizes of the layout's operand shapes, and none otherwise. -/
@[expose] def FlatBox.matmul? (dims : IR.MatmulDims) (left right : FlatBox α) :
    Option (FlatBox α) :=
  if left.dim = dims.leftShape.size ∧ right.dim = dims.rightShape.size then
    some (FlatBox.matmul dims left right)
  else none

/-- A checked product is the product. -/
theorem FlatBox.matmul?_eq_some {dims : IR.MatmulDims} {left right box : FlatBox α}
    (h : FlatBox.matmul? dims left right = some box) : FlatBox.matmul dims left right = box := by
  unfold FlatBox.matmul? at h
  split at h
  · exact Option.some.inj h
  · cases h

/-- The box `B` scaled entrywise by the interval `s`. -/
@[expose] def FlatBox.scale (B : FlatBox α) (s : Interval α) : FlatBox α :=
  let product (i : Fin B.dim) := Interval.mul (α := α) ⟨Tensor.getScalar B.box.lo i,
    Tensor.getScalar B.box.hi i⟩ s
  ⟨B.dim,
    Tensor.ofFn fun i => (product i).lo,
    Tensor.ofFn fun i => (product i).hi⟩

/-- The interval of a box of length one, and none at any other length. -/
@[expose] def FlatBox.scalar? (S : FlatBox α) : Option (Interval α) :=
  if S.dim = 1 then some ⟨getAtOrZero S.box.lo [0], getAtOrZero S.box.hi [0]⟩ else none

namespace Directed

open CROWN.Interval (mul_encloses)

noncomputable section

variable [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The real vector of length `n` whose `i`-th coordinate is `f i`. -/
@[expose] def pointVector (n : Nat) (f : Nat → ℝ) : Tensor ℝ [n] :=
  Tensor.ofFn fun i => f i.val

/-- Zero-extended reads keep an enclosure: past index `n` the box endpoints and the vector all read
as zero. -/
theorem rowEncloses_read {box : FlatBox α} {n : Nat} {f : Nat → ℝ}
    (h : RowEncloses box n f) (i : Nat) :
    value (getAtOrZero box.box.lo [i]) ≤ getAtOrZero (pointVector n f) [i] ∧
      getAtOrZero (pointVector n f) [i] ≤ value (getAtOrZero box.box.hi [i]) := by
  rcases box with ⟨d, lo, hi⟩
  obtain ⟨hd, h⟩ := h
  change d = n at hd
  subst d
  by_cases hi' : i < n
  · simpa [getAtOrZero_stackLeading_cons, hi', pointVector, Tensor.getScalar_ofFn] using h ⟨i, hi'⟩
  · simp [getAtOrZero_stackLeading_cons, hi', LawfulBoundOps.toReal_zero]

end
end Directed

namespace FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open CROWN.Interval (mul_encloses)
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- If `left` and `right` enclose `x` and `y`, then `FlatBox.matmul layout left right` encloses
`MatmulDims.matmulFlat layout` on the real vectors of `x` and `y`. -/
theorem matmul_encloses (layout : IR.MatmulDims)
    {left right : FlatBox α} {n m : Nat} {x y : Nat → ℝ}
    (hx : RowEncloses left n x) (hy : RowEncloses right m y) :
    RowEncloses (FlatBox.matmul layout left right) layout.outShape.size
      (fun i => getAtOrZero
        (IR.MatmulDims.matmulFlat layout (pointVector n x) (pointVector m y)) [i]) := by
  refine ⟨rfl, ?_⟩
  intro output
  simp only [FlatBox.matmul, IR.MatmulDims.matmulFlat, Tensor.getAtOrZero_eq_getScalar,
    Tensor.getScalar_ofFn]
  let p (inner : Nat) : Interval α := Interval.mul
    ⟨getAtOrZero left.box.lo [layout.leftIndex output.val inner],
    getAtOrZero left.box.hi [layout.leftIndex output.val inner]⟩
    ⟨getAtOrZero right.box.lo [layout.rightIndex output.val inner],
    getAtOrZero right.box.hi [layout.rightIndex output.val inner]⟩
  have h := foldl_encloses (List.range layout.inner) (fun inner => (p inner).lo)
    (fun inner => (p inner).hi)
    (fun inner => getAtOrZero (pointVector n x) [layout.leftIndex output.val inner] *
      getAtOrZero (pointVector m y) [layout.rightIndex output.val inner]) 0 0 0
    (by simp [LawfulBoundOps.toReal_zero]) (by simp [LawfulBoundOps.toReal_zero])
    fun inner _ => mul_encloses
      (rowEncloses_read hx (layout.leftIndex output.val inner))
      (rowEncloses_read hy (layout.rightIndex output.val inner))
  -- The interval fold is the interval of the endpoint folds, and the real fold is the list sum.
  rw [zero_add, List.sum_eq_foldl, List.foldl_map,
    List.foldl_hom Interval.lo (g₁ := fun a t => ⟨BoundOps.addDown a.lo (p t).lo,
      BoundOps.addUp a.hi (p t).hi⟩) (g₂ := fun a t => BoundOps.addDown a (p t).lo)
      (init := ⟨0, 0⟩) fun _ _ => rfl,
    List.foldl_hom Interval.hi (g₁ := fun a t => ⟨BoundOps.addDown a.lo (p t).lo,
      BoundOps.addUp a.hi (p t).hi⟩) (g₂ := fun a t => BoundOps.addUp a (p t).hi)
      (init := ⟨0, 0⟩) fun _ _ => rfl] at h
  exact h

end
end FlatBox

namespace Directed
open CROWN.Interval (mul_encloses)
noncomputable section
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The real vector of the zero-extended reads of a vector is the vector. -/
theorem pointVector_getAtOrZero {n : Nat} (v : Tensor ℝ [n]) :
    pointVector n (fun i => getAtOrZero v [i]) = v := by
  simp only [pointVector, Tensor.getAtOrZero_eq_getScalar, Tensor.ofFn_getScalar]

end
end Directed

namespace FlatBox
noncomputable section
open TorchLean.CROWN.Directed
open CROWN.Interval (mul_encloses)
variable [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- If `B` encloses `x` and the interval `s` holds `y`, then `FlatBox.scale B s` encloses
`fun i => x i * y`. -/
theorem scale_encloses {B : FlatBox α} {s : Interval α} {n : Nat} {x : Nat → ℝ} {y : ℝ}
    (hx : RowEncloses B n x) (hs : value s.lo ≤ y ∧ y ≤ value s.hi) :
    RowEncloses (FlatBox.scale B s) n fun i => x i * y := by
  rcases B with ⟨d, lo, hi⟩
  obtain ⟨hd, h⟩ := hx
  change d = n at hd
  subst d
  refine ⟨rfl, fun i => ?_⟩
  have hi := h i
  simp only [Tensor.getAtOrZero_eq_getScalar] at hi
  simp only [FlatBox.scale, Tensor.getAtOrZero_eq_getScalar, Tensor.getScalar_ofFn]
  exact mul_encloses hi hs

/-- The interval that `FlatBox.scalar?` reads from a box of length one that encloses `y` holds
`y 0`. -/
theorem scalar?_encloses {S : FlatBox α} {s : Interval α} {y : Nat → ℝ}
    (hS : RowEncloses S 1 y) (h : FlatBox.scalar? S = some s) :
    value s.lo ≤ y 0 ∧ y 0 ≤ value s.hi := by
  rw [FlatBox.scalar?, ite_eq_left hS.1] at h
  obtain rfl := Option.some.inj h
  exact hS.2 ⟨0, Nat.one_pos⟩

end
end FlatBox

end TorchLean.CROWN

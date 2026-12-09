/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Lowering.Einsum

/-!
# Algebraic contraction planning

A generated einsum kernel may change the nesting order of its contracted axes,
and the certificate for that step is proved here. A permutation of
duplicate-free logical axes induces an equivalence of coordinate spaces,
`AxisTuple.coordinatePermutationEquiv`. Transporting a coordinate sum along it
needs an additive commutative monoid, so ordered scalar folds keep their
original traversal.
-/

@[expose] public section

namespace TorchLean.Einops.Lowering

open Shape (Coord)

universe u v

/--
In an additive commutative monoid, changing the nesting order of contracted
axes preserves a coordinate sum.

The executable planner uses this theorem as its only algebraic permission to
reorder contraction coordinates. Floating-point addition is not associative
and has no such theorem, so float contractions keep their source order.
-/
theorem foldl_add_permute {R : Type v} [AddCommMonoid R]
    {ι : Type u} [BEq ι] [LawfulBEq ι]
    (length : ι → Nat) {original planned : List ι}
    (hOriginal : original.Nodup) (hPermutation : planned.Perm original)
    (values : Coord (original.map length) → R) (initial : R) :
    Coord.foldl (planned.map length)
        (fun total coordinate =>
          total +
            values
              (AxisTuple.coordinatePermutationEquiv length hOriginal hPermutation
                coordinate))
        initial =
      Coord.foldl (original.map length)
        (fun total coordinate => total + values coordinate) initial := by
  rw [Shape.Coord.foldl_add_eq_add_sum, Shape.Coord.foldl_add_eq_add_sum]
  apply congrArg (initial + ·)
  refine Fintype.sum_equiv
    (AxisTuple.coordinatePermutationEquiv length hOriginal hPermutation) _ _ ?_
  intro coordinate
  rfl

/--
The transport of `foldl_add_permute` holds for any `coordinateMap` that
agrees pointwise with `AxisTuple.coordinatePermutationEquiv`.

The compiler can then generate a direct projection for the coordinate map and
skip evaluating the abstract equivalence.
-/
theorem foldl_add_permute_of_eq {R : Type v} [AddCommMonoid R]
    {ι : Type u} [BEq ι] [LawfulBEq ι]
    (length : ι → Nat) {original planned : List ι}
    (hOriginal : original.Nodup) (hPermutation : planned.Perm original)
    (coordinateMap : Coord (planned.map length) →
      Coord (original.map length))
    (hCoordinateMap :
      ∀ coordinate,
        coordinateMap coordinate =
          AxisTuple.coordinatePermutationEquiv length hOriginal hPermutation
            coordinate)
    (values : Coord (original.map length) → R) (initial : R) :
    Coord.foldl (planned.map length)
        (fun total coordinate => total + values (coordinateMap coordinate)) initial =
      Coord.foldl (original.map length)
        (fun total coordinate => total + values coordinate) initial := by
  rw [Shape.Coord.foldl_add_congr
    (planned.map length)
    (fun coordinate => values (coordinateMap coordinate))
    (fun coordinate =>
      values
        (AxisTuple.coordinatePermutationEquiv length hOriginal hPermutation
          coordinate))
    initial
    (fun coordinate => congrArg values (hCoordinateMap coordinate))]
  exact foldl_add_permute length hOriginal hPermutation values initial

end TorchLean.Einops.Lowering

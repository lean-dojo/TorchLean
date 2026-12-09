/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ReduceOrder
public import TorchLean.Tensor.Reduce.TreeError

import Mathlib.Algebra.BigOperators.Fin
import TorchLean.Tensor.Reduce.ZeroStart
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Error bounds for dot products accumulated in a wider format

A dot product accumulated in a wider format forms each product in the narrow format, converts it
to the wide format, adds the converted products in the wide format in some order, and converts the
sum back to the narrow format once. This module bounds its rounding error against the exact dot
product, for any order of the additions.

## Example

```lean
import TorchLean.Tensor.Reduce.WideSum

open TorchLean.Tensor (ReduceOrder)

-- Products of `Float32` entries converted to `Float`, added in `Float` in the pairwise order,
-- and the sum converted back to `Float32` once.
def a (i : Fin 4) : Float32 := (i.val + 1).toFloat32 / 3
def b (_ : Fin 4) : Float32 := 3

#eval (ReduceOrder.pairwise.fold 4 (· + ·) (0 : Float) fun i => (a i * b i).toFloat).toFloat32
```

The last line has the shape that `abs_fold_sub_le` bounds,
`down (order.fold n add zero fun i => up (mul (a i) (b i)))`, with `mul` the product of `Float32`,
`up` and `down` the conversions and `add` the addition of `Float`.

## The bound

`abs_fold_sub_le` holds over any narrow type of values `β` read as reals by `r`, any wide type `γ`
read by `r'` and any order, from a zero that reads as `0`. Every order reads each entry once
(`Tensor.ReduceOrder.filterMap_leaves_tree_perm`), even where its tree reads the start value more
than once, as at the padded lanes of a kernel whose lanes each start from zero. Its premises are
the local errors of the four operations, each only where its result satisfies a predicate (for
floating point, that it is finite):

- the product: `|r (mul x y) - r x · r y| ≤ u · |r x · r y| + η`;
- the conversion up: exact, `r' (up x) = r x`;
- the wide addition: `|r' (add x y) - (r' x + r' y)| ≤ v · (|r' x| + |r' y|) + ε`;
- the conversion down: `|r (down x) - r' x| ≤ u · |r' x| + η`.

With `d` the depth and `c` the count of nodes of the order's tree over the `n` entries, the result
is within

  `((1 + u)^2 (1 + v)^d - 1) · Σ |aᵢ · bᵢ| + (n (1 + u) (1 + v)^d + 1) · η + (1 + u) · m · ε`,
  `m = c (1 + v)^d`,

of `Σ aᵢ · bᵢ`, and `c = n` at an order that covers the entries (`abs_fold_sub_le_of_covers`). The
narrow format enters twice, once for the products and once for the result, and the wide format `d`
times. Only the result needs to satisfy the predicate: the premises carry it down to every
addition, conversion and product.

The proof composes `TorchLean.ReductionTree.abs_eval_sub_le`
(`TorchLean/Tensor/Reduce/TreeError.lean`), the bound of a sum over any tree with an addition of
local error `v · (|x| + |y|) + ε`, with `abs_sub_sum_le`, the real inequality that composes the
three stages.

## Verifying a kernel

A kernel that multiplies in one format and accumulates in a wider one is verified in three steps:

1. Write its accumulation order as a `Tensor.ReduceOrder` (with `#reduce_order` and the tactic
   `reduce_order` to check the order and its depth) and prove that the kernel computes
   `down (order.fold n add zero fun i => up (mul (a i) (b i)))`.
2. Prove the four local errors for the kernel's operations; for IEEE 754 formats they are in
   FloatLib, and `TorchLean.IEEE754.abs_fold_wide_sub_le` is this bound for every pair of
   configured IEEE formats where the wide one holds every value of the narrow one.
3. Apply `abs_fold_sub_le`, or `abs_fold_sub_le_of_covers` with the order's coverage, and bound
   the depth.

## References

- N. J. Higham, *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4),
  783–799, 1993, DOI 10.1137/0914050: the error of a summation order through its tree.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)

namespace TorchLean.WideSum

open Tensor (ReduceOrder)

variable {β γ : Type*}

/-- Rounding the terms `e i` to `p i` with error `u · |e i| + η`, summing them to `S` with error
`g · Σ |p i| + H` and rounding the sum to `R` with error `u · |S| + η` gives `R` within
`((1 + u)^2 (1 + g) - 1) · Σ |e i| + (|s| (1 + u) (1 + g) + 1) · η + (1 + u) · H` of `Σ e i`. -/
theorem abs_sub_sum_le {ι : Type*} (s : Finset ι) (e p : ι → ℝ) {S R u η g H : ℝ}
    (hu : 0 ≤ u) (hg : 0 ≤ g)
    (hp : ∀ i ∈ s, |p i - e i| ≤ u * |e i| + η)
    (hS : |S - ∑ i ∈ s, p i| ≤ g * ∑ i ∈ s, |p i| + H)
    (hR : |R - S| ≤ u * |S| + η) :
    |R - ∑ i ∈ s, e i| ≤ ((1 + u) ^ 2 * (1 + g) - 1) * ∑ i ∈ s, |e i| +
      (s.card * (1 + u) * (1 + g) + 1) * η + (1 + u) * H := by
  have hE : 0 ≤ ∑ i ∈ s, |e i| := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hdiff : |∑ i ∈ s, p i - ∑ i ∈ s, e i| ≤ u * ∑ i ∈ s, |e i| + s.card * η := by
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum hp).trans (le_of_eq ?_))
    rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
  have hP : ∑ i ∈ s, |p i| ≤ (1 + u) * ∑ i ∈ s, |e i| + s.card * η := by
    have hterm : ∀ i ∈ s, |p i| ≤ (1 + u) * |e i| + η := fun i hi => by
      have := hp i hi
      have := abs_sub_abs_le_abs_sub (p i) (e i)
      linarith
    refine (Finset.sum_le_sum hterm).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
  have hSabs : |S| ≤ (1 + g) * ∑ i ∈ s, |p i| + H := by
    have := abs_sub_abs_le_abs_sub S (∑ i ∈ s, p i)
    have := Finset.abs_sum_le_sum_abs p s
    linarith
  have htri := (abs_sub_le R S (∑ i ∈ s, e i)).trans
    (add_le_add le_rfl (abs_sub_le S (∑ i ∈ s, p i) (∑ i ∈ s, e i)))
  have huS := mul_le_mul_of_nonneg_left hSabs hu
  have hk : 0 ≤ u * (1 + g) + g := by positivity
  have hPk := mul_le_mul_of_nonneg_left hP hk
  nlinarith

/-- A dot product of `n` terms with products `mul` in a narrow carrier, converted by `up` to a
wide carrier, added there by `add` from a `zero` that reads as `0` in any order, and the sum
converted back by `down`, is within `((1 + u)^2 (1 + v)^d - 1) · Σ |aᵢ · bᵢ|` plus
`(n (1 + u) (1 + v)^d + 1) · η + (1 + u) · c (1 + v)^d · ε` of the exact dot product when its
result satisfies `ok`, `d` the depth and `c` the count of nodes of the order's tree. The products
and the conversion down have the local error `u · |t| + η` of the narrow carrier, the conversion
up is exact and the addition has the local error `v · (|x| + |y|) + ε`, each where its result
satisfies `ok` or `ok'`. -/
theorem abs_fold_sub_le (mul : β → β → β) (up : β → γ) (add : γ → γ → γ) (down : γ → β)
    (zero : γ) (r : β → ℝ) (r' : γ → ℝ) (ok : β → Prop) (ok' : γ → Prop) {u η v ε : ℝ}
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hmul : ∀ x y, ok (mul x y) → |r (mul x y) - r x * r y| ≤ u * |r x * r y| + η)
    (hup : ∀ x, ok' (up x) → ok x ∧ r' (up x) = r x)
    (hadd : ∀ x y, ok' (add x y) → ok' x ∧ ok' y ∧
      |r' (add x y) - (r' x + r' y)| ≤ v * (|r' x| + |r' y|) + ε)
    (hdown : ∀ x, ok (down x) → ok' x ∧ |r (down x) - r' x| ≤ u * |r' x| + η)
    (hzero : r' zero = 0) {order : ReduceOrder} {n : ℕ} (a b : Fin n → β)
    (hfinite : ok (down (order.fold n add zero fun i => up (mul (a i) (b i))))) :
    |r (down (order.fold n add zero fun i => up (mul (a i) (b i)))) -
        ∑ i, r (a i) * r (b i)| ≤
      ((1 + u) ^ 2 * (1 + v) ^ (order.tree n).depth - 1) * ∑ i, |r (a i) * r (b i)| +
        (n * (1 + u) * (1 + v) ^ (order.tree n).depth + 1) * η +
          (1 + u) * ((order.tree n).nodeCount * (1 + v) ^ (order.tree n).depth * ε) := by
  set t := order.tree n
  set leaf : Option (Fin n) → γ := (·.elim zero fun i => up (mul (a i) (b i)))
  have hfold : order.fold n add zero (fun i => up (mul (a i) (b i))) = t.eval add leaf := rfl
  obtain ⟨hsum_ok, hR⟩ := hdown _ hfinite
  rw [hfold] at hsum_ok hR ⊢
  have hleaf := TorchLean.ReductionTree.forall_leaves_of_eval
    (fun x y h => ⟨(hadd x y h).1, (hadd x y h).2.1⟩) hsum_ok
  have hok : ∀ i, ok (mul (a i) (b i)) ∧ r' (up (mul (a i) (b i))) = r (mul (a i) (b i)) := by
    intro i
    obtain ⟨x, hx, hxi⟩ := List.mem_filterMap.1
      ((ReduceOrder.filterMap_leaves_tree_perm order n).mem_iff.2 (List.mem_finRange i))
    rw [id_eq] at hxi
    exact hup _ (hleaf (some i) (hxi ▸ hx))
  have hsum : ∀ g : Option (Fin n) → ℝ, g none = 0 → t.eval (· + ·) g = ∑ i, g (some i) :=
    ReduceOrder.eval_add_tree_eq_sum order n
  have hS := TorchLean.ReductionTree.abs_eval_sub_le t add leaf r' ok' hv hε hadd hsum_ok
  rw [hsum _ (by simp [leaf, hzero]), ReductionTree.sumAbs, hsum _ (by simp [leaf, hzero])] at hS
  simp only [Function.comp_def, leaf, Option.elim, fun i => (hok i).2] at hS
  have hg : 0 ≤ (1 + v) ^ t.depth - 1 :=
    sub_nonneg.2 (one_le_pow₀ (le_add_of_nonneg_right hv))
  have h := abs_sub_sum_le Finset.univ (fun i => r (a i) * r (b i))
    (fun i => r (mul (a i) (b i))) hu hg (fun i _ => hmul _ _ (hok i).1) hS hR
  simp only [Finset.card_univ, Fintype.card_fin, add_sub_cancel] at h
  exact h

/-- `abs_fold_sub_le` at an order that covers the `n` terms, whose tree has `n` nodes
(`ReduceOrder.nodeCount_tree_of_covers`): the error is within
`((1 + u)^2 (1 + v)^d - 1) · Σ |aᵢ · bᵢ|` plus
`(n (1 + u) (1 + v)^d + 1) · η + (1 + u) · n (1 + v)^d · ε`. -/
theorem abs_fold_sub_le_of_covers (mul : β → β → β) (up : β → γ) (add : γ → γ → γ)
    (down : γ → β) (zero : γ) (r : β → ℝ) (r' : γ → ℝ) (ok : β → Prop) (ok' : γ → Prop)
    {u η v ε : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hmul : ∀ x y, ok (mul x y) → |r (mul x y) - r x * r y| ≤ u * |r x * r y| + η)
    (hup : ∀ x, ok' (up x) → ok x ∧ r' (up x) = r x)
    (hadd : ∀ x y, ok' (add x y) → ok' x ∧ ok' y ∧
      |r' (add x y) - (r' x + r' y)| ≤ v * (|r' x| + |r' y|) + ε)
    (hdown : ∀ x, ok (down x) → ok' x ∧ |r (down x) - r' x| ≤ u * |r' x| + η)
    (hzero : r' zero = 0) {order : ReduceOrder} {n : ℕ} (hcov : order.Covers n)
    (a b : Fin n → β)
    (hfinite : ok (down (order.fold n add zero fun i => up (mul (a i) (b i))))) :
    |r (down (order.fold n add zero fun i => up (mul (a i) (b i)))) -
        ∑ i, r (a i) * r (b i)| ≤
      ((1 + u) ^ 2 * (1 + v) ^ (order.tree n).depth - 1) * ∑ i, |r (a i) * r (b i)| +
        (n * (1 + u) * (1 + v) ^ (order.tree n).depth + 1) * η +
          (1 + u) * (n * (1 + v) ^ (order.tree n).depth * ε) := by
  have h := abs_fold_sub_le mul up add down zero r r' ok ok' hu hv hε hmul hup hadd hdown hzero a b
    hfinite
  rwa [ReduceOrder.nodeCount_tree_of_covers hcov] at h

end TorchLean.WideSum

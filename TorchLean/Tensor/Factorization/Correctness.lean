/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

import Mathlib.Data.List.GetD
public import TorchLean.Tensor.Factorization
public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Elementwise.Real
public import TorchLean.Tensor.ShapeChange.Flatten -- shake: keep

/-!
# The Cholesky factorization predicate

Over `ℝ` the scaled norm `normFn` is the square root of the sum of squares (`normFn_eq_sqrt`).
`IsCholesky` states the Cholesky factorization property using mathlib matrices over `ℝ` and `ℂ`,
with the lower or the upper factor; the QR predicate `IsQR` is in
`TorchLean.Tensor.Factorization.Decomposition`. The fold-indexing
lemmas track the columns appended by the Cholesky recurrence, and
`cholesky_lower_triangular` shows that the Cholesky recurrence sets above-diagonal entries to
zero without a pivot assumption.

`TorchLean.Tensor.Factorization.Reconstruction` proves Cholesky reconstruction under symmetry and
positive pivots, and QR reconstruction under positive pivots.
`TorchLean.Tensor.Factorization.Orthonormal` supplies QR orthonormality, and
`TorchLean.Tensor.Factorization.Solve` proves that the Cholesky solves return exact solutions. These
are exact real-arithmetic results about the specification bodies. They do not establish
floating-point stability. Compiled code runs array versions of `choleskyColumns`,
`choleskySolve` and `solveRidge`, which `@[csimp]` theorems in the spec file prove equal to
these definitions for every scalar type.
-/

@[expose] public section

namespace TorchLean.Factorization

open Matrix
open scoped BigOperators

variable {n : Nat}

/-- Over `ℝ`, the scaled norm is the square root of the sum of squares. -/
theorem normFn_eq_sqrt {p : Nat} (x : Fin p → ℝ) : normFn x = Real.sqrt (x ⬝ᵥ x) := by
  unfold normFn
  simp only [Context.maximum_real, LawfulContext.abs_eq, Context.isInf_real, Bool.not_false,
    Bool.and_true]
  set m : ℝ := (List.finRange p).foldl (fun acc i => max acc |x i|) 0
  have habs : ∀ i, |x i| ≤ m := fun i =>
    TorchLean.List.le_foldl_max_of_mem (acc := 0) (List.finRange p) (fun i => |x i|)
      (List.mem_finRange i)
  by_cases hpos : m > 0
  · have hgt : Context.isGreater m 0 = true := by simpa [Context.isGreater] using hpos
    have hdepth : Numeric.QuotientArithmetic.depth (α := ℝ) = 0 := rfl
    simp only [hgt, hdepth, Bool.false_eq_true, ↓reduceIte]
    have hfold (f : Fin p → ℝ) : (List.finRange p).foldl (fun s i => s + f i) 0 = ∑ i, f i :=
      ((Fin.sum_univ_def f).trans (List.sum_eq_foldl.trans List.foldl_map)).symm
    have hsum : dotFn (fun i => x i / m) (fun i => x i / m) = (x ⬝ᵥ x) / (m * m) := by
      rw [dotFn, hfold, dotProduct, Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => by rw [div_mul_div_comm]
    change m * Real.sqrt (dotFn (fun i => x i / m) (fun i => x i / m)) = _
    have hnn : (0 : ℝ) ≤ x ⬝ᵥ x := Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)
    rw [hsum, Real.sqrt_div hnn, Real.sqrt_mul_self hpos.le, mul_div_cancel₀ _ hpos.ne']
  · have hgt : Context.isGreater m 0 = false := by simpa [Context.isGreater] using hpos
    simp only [hgt, Bool.false_eq_true, ↓reduceIte]
    have hm : m = 0 := le_antisymm (not_lt.mp hpos)
      (TorchLean.List.le_foldl_max_init (List.finRange p) (fun i => |x i|) 0)
    have hzero : ∀ i, x i = 0 := fun i =>
      abs_eq_zero.mp (le_antisymm (le_trans (habs i) (not_lt.mp hpos)) (abs_nonneg _))
    simp [hm, dotProduct, hzero]

/-! ## Specifications

`Factorization.IsCholesky` states the factorization as a predicate on matrices over any `RCLike`
field, with the conjugate transpose `Lᴴ`; over `ℝ`, `star = id`, so `Lᴴ = Lᵀ`.
-/

/-- `L` is a Cholesky factor of `A`: by default lower triangular with a real positive diagonal and
`A = L Lᴴ`, and with `upper := true` upper triangular with a real positive diagonal and `A = Lᴴ L`.
That is the factor of `torch.linalg.cholesky` (PyTorch 2.13 docs), "a lower triangular matrix with
real positive diagonal (even in the complex case)", and its `upper` option: "The tensor returned
with upper=True is the conjugate transpose of the tensor returned with upper=False". Without the
diagonal condition `L = [-1]` would factor `A = [1]`. The executable `choleskyFn` is a real
recurrence; `isCholesky_of_pos` gives its lower real factor, and nothing here says that it computes
a complex one. -/
def IsCholesky {𝕜 : Type*} [RCLike 𝕜] (A L : Matrix (Fin n) (Fin n) 𝕜)
    (upper : Bool := false) : Prop :=
  (∀ i j, (if upper then j < i else i < j) → L i j = 0) ∧ (∀ i, ∃ r : ℝ, 0 < r ∧ L i i = r) ∧
    A = if upper then Lᴴ * L else L * Lᴴ

end TorchLean.Factorization

namespace TorchLean.List
open scoped BigOperators
variable {n : Nat}
variable {β : Type*} {ι : Type*}

/-! ### Fold-indexing for the column-building specs

`choleskyColumns` builds its output with a left fold that appends one column per index. The
lemmas here read off the column produced at a given position, bridging the executable `List.foldl`
form to per-entry reasoning. They are generic over the appended-value function `g`. -/

/-- A left fold that appends one element per input grows the accumulator by `l.length`. -/
theorem length_foldl_snoc (g : List β → ι → β) (l : List ι) (acc : List β) :
    (l.foldl (fun s a => s ++ [g s a]) acc).length = acc.length + l.length := by
  induction l generalizing acc with
  | nil => simp
  | cons a t ih =>
      rw [List.foldl_cons, ih]
      simp only [List.length_append, List.length_cons, List.length_nil]
      grind

/-- A fold that only appends leaves every element already in the accumulator unchanged. -/
theorem getD_foldl_snoc_lt (g : List β → ι → β) (d : β) (l : List ι) (acc : List β)
    (k : Nat) (hk : k < acc.length) :
    (l.foldl (fun s a => s ++ [g s a]) acc).getD k d = acc.getD k d := by
  induction l generalizing acc with
  | nil => simp
  | cons a t ih =>
      rw [List.foldl_cons,
        ih (acc ++ [g acc a]) (by rw [List.length_append]; grind),
        List.getD_append _ _ _ _ hk]

/-- The element at position `k` of the snoc-fold over an arbitrary list `l` is `g` applied to the
fold of the length-`k` prefix and the `k`-th element. -/
theorem getD_foldl_snoc_read (g : List β → ι → β) (d : β) (l : List ι) (k : Nat)
    (hk : k < l.length) :
    (l.foldl (fun s a => s ++ [g s a]) []).getD k d
      = g ((l.take k).foldl (fun s a => s ++ [g s a]) []) (l[k]'hk) := by
  have htake : l.take (k + 1) = l.take k ++ [l[k]'hk] := List.take_succ_eq_append_getElem hk
  have hplen : ((l.take k).foldl (fun s a => s ++ [g s a]) []).length = k := by
    rw [List.length_foldl_snoc, List.length_nil, List.length_take, Nat.zero_add,
      Nat.min_eq_left (le_of_lt hk)]
  calc
    (l.foldl (fun s a => s ++ [g s a]) []).getD k d
        = ((l.drop (k + 1)).foldl (fun s a => s ++ [g s a])
            ((l.take (k + 1)).foldl (fun s a => s ++ [g s a]) [])).getD k d := by
          conv_lhs => rw [show l = l.take (k + 1) ++ l.drop (k + 1) from
            (List.take_append_drop _ _).symm]
          rw [List.foldl_append]
    _ = ((l.take (k + 1)).foldl (fun s a => s ++ [g s a]) []).getD k d := by
          apply List.getD_foldl_snoc_lt
          rw [List.length_foldl_snoc, List.length_nil, List.length_take, Nat.zero_add]
          grind
    _ = g ((l.take k).foldl (fun s a => s ++ [g s a]) []) (l[k]'hk) := by
          rw [htake, List.foldl_append, List.foldl_cons, List.foldl_nil]
          rw [List.getD_append_right _ _ _ _ (le_of_eq hplen), hplen, Nat.sub_self]
          rfl

/-- The element at position `j` of the snoc-fold over `finRange n` is `g` applied to the fold of the
length-`j` prefix and the index `j`. -/
theorem getD_foldl_finRange (g : List β → Fin n → β) (d : β) (j : Fin n) :
    ((List.finRange n).foldl (fun s a => s ++ [g s a]) []).getD j.val d
      = g (((List.finRange n).take j.val).foldl (fun s a => s ++ [g s a]) []) j := by
  have hjlen : j.val < (List.finRange n).length := by
    rw [List.length_finRange]; exact j.isLt
  have hj : (List.finRange n)[j.val]'hjlen = j := by simp [List.getElem_finRange]
  rw [List.getD_foldl_snoc_read g d (List.finRange n) j.val hjlen, hj]

end TorchLean.List

namespace TorchLean.Factorization
open Matrix
open scoped BigOperators
variable {n : Nat}

/-! ### Cholesky factor is lower-triangular

Each column of the executable `choleskyFn` is `0` above the diagonal by construction, so the
factor is lower-triangular for every input matrix, with no pivot hypothesis. -/

/-- The executable Cholesky factor is lower-triangular: entries strictly above the diagonal
vanish. -/
theorem choleskyFn_lower_triangular (A : Fin n → Fin n → ℝ) {i j : Fin n} (hij : i.val < j.val) :
    Factorization.choleskyFn A i j = 0 := by
  unfold Factorization.choleskyFn Factorization.choleskyColumns
  rw [List.getD_foldl_finRange, choleskyStep]
  exact ite_eq_left hij

end TorchLean.Factorization

namespace TorchLean.Tensor
open TorchLean.Factorization
open Matrix
open scoped BigOperators
variable {n : Nat}

/-- Tensor-level statement: the Cholesky factor `Tensor.cholesky A` is lower-triangular. -/
theorem cholesky_lower_triangular (A : Tensor ℝ [n, n])
    {i j : Fin n} (hij : i.val < j.val) :
    Tensor.get2 A.cholesky i j = 0 := by
  rw [show A.cholesky =
      Tensor.ofCoordFn fun (i, j, _) => Factorization.choleskyFn (Tensor.get2 A) i j from rfl,
    Tensor.get2_repOfCoordFn]
  exact choleskyFn_lower_triangular _ hij

end TorchLean.Tensor

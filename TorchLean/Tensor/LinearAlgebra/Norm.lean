/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

-- Downstream Lipschitz proofs (`TorchLean.NN.Lipschitz.Network`) reach the
-- `Context ℝ` instance only through this public import, so keep it even though nothing here names
-- it.
public import TorchLean.Tensor.Context.Real -- shake: keep-downstream
public import TorchLean.Tensor.LinearAlgebra.Matrix
public import TorchLean.Tensor.LinearAlgebra.Algorithms
public import TorchLean.Tensor.Elementwise.Real

/-!
# Regularized normalization of real tensors

`normalizeL2_eq`, the direct real formula of the scaled regularized normalization.

The proofs use coordinate extensionality and finite sums, so they describe the mathematical tensor
whatever its packed storage.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean.Tensor

open scoped BigOperators
open Tensor (dotProduct)

/-- Every entry of a real tensor is at most `maxAbs` in magnitude. -/
private theorem abs_le_maxAbs {s : Shape} (x : Tensor ℝ s) (c : s.Coord) :
    |x c| ≤ Tensor.maxAbs x := by
  rw [get_eq_toArray_getElem x c]
  simp only [maxAbs, beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
    foldl_eq_toArray_foldl, ← Array.foldl_toList]
  exact TorchLean.List.le_foldl_max_of_mem _ MathFunctions.abs (Array.getElem_mem_toList _)

/-- At every epsilon the scaled evaluation in `Tensor.normalizeL2` equals the direct real quotient
`x / √(∑ x² + epsilon)` over every entry of a tensor of any shape: the common scale of `x` and
`epsilon` cancels where it is positive, and where it is zero so are `epsilon` and every entry. With
`mean` true the sum of squares is divided by `meanDenominator s`, the RMS form. -/
theorem normalizeL2_eq {s : Shape} (x : Tensor ℝ s) (epsilon : ℝ) (mean : Bool := false) :
    normalizeL2 x epsilon (mean := mean) =
      Tensor.map (fun value => value / Real.sqrt
        ((if mean then Tensor.sum (Tensor.square x) / (meanDenominator s : ℝ) else Tensor.sum
            (Tensor.square x)) +
          epsilon)) x := by
  apply Tensor.ext
  intro c
  have hone (o o' : (s.reduce (List.finRange s.rank) false).Coord) : o' = o := by
    have : Subsingleton (s.reduce (List.finRange s.rank) false).Coord := by
      rw [Shape.reduce_finRange]
      infer_instance
    exact Subsingleton.elim _ _
  obtain ⟨o⟩ : Nonempty (s.reduce (List.finRange s.rank) false).Coord := ⟨keptCoord _ c⟩
  have hstd (y : Tensor ℝ (s.eraseAxes (List.finRange s.rank))) (c' : s.Coord) :
      broadcast y s (s.keptAxis (List.finRange s.rank))
        (s.broadcastDims_eraseAxes (List.finRange s.rank)) c' = y o :=
    (broadcast_keptAxis_apply _ y c').trans (congrArg y (hone o _))
  obtain ⟨σ, hσ⟩ : ∃ σ, max (Tensor.maxAbs (Tensor.ofFn fun k =>
      x (s.reduceSource (List.finRange s.rank) false o (Shape.Coord.unlinearize k))))
      (Real.sqrt |epsilon|) = σ := ⟨_, rfl⟩
  have hscale : Context.detach (Context.maximum (Tensor.maxAbs (Tensor.ofFn fun k =>
        x (s.reduceSource (List.finRange s.rank) false o (Shape.Coord.unlinearize k))))
      (FloatLib.Numerics.MathFunctions.sqrt (max (Algebraic.abs epsilon) 0))) = σ := by
    show Context.maximum _ _ = _
    rw [Context.maximum_real, LawfulContext.abs_eq, max_eq_left (abs_nonneg epsilon), ← hσ]
    rfl
  have hc (c' : s.Coord) : |x c'| ≤ σ := by
    rw [← hσ, hone (keptCoord _ c') o]
    refine le_max_of_le_left ?_
    have h := abs_le_maxAbs (Tensor.ofFn fun k => x (s.reduceSource (List.finRange s.rank) false
        (keptCoord _ c') (Shape.Coord.unlinearize k)))
      ((Shape.Coord.linearize (listedCoord (List.finRange s.rank) c'), ()) : Shape.Coord [_])
    rwa [ofFn_apply, Shape.Coord.unlinearize_linearize, reduceSource_keptCoord_listedCoord] at h
  have hred (t : Tensor ℝ s) (h) :
      Tensor.get (s := s.eraseAxes (List.finRange s.rank))
        (reduce .sum t (List.finRange s.rank) false h) o = Tensor.sum t :=
    (reduce_sum_finRange_apply t false h o).trans (sum_eq_foldl t).symm
  have hadd (t : Tensor ℝ s) (h) (y : Tensor ℝ (s.eraseAxes (List.finRange s.rank))) :
      Tensor.get (@HAdd.hAdd (Tensor ℝ (s.eraseAxes (List.finRange s.rank)))
        (Tensor ℝ (s.eraseAxes (List.finRange s.rank)))
        (Tensor ℝ (s.eraseAxes (List.finRange s.rank))) _
        (reduce .sum t (List.finRange s.rank) false h) y) o = Tensor.sum t + y o :=
    (Tensor.add_apply _ y o).trans (congrArg (· + y o) (hred t h))
  have hmap (f : ℝ → ℝ) (t : Tensor ℝ s) (h) :
      Tensor.get (s := s.eraseAxes (List.finRange s.rank))
        (Tensor.map f (reduce .sum t (List.finRange s.rank) false h)) o = f (Tensor.sum t) :=
    (Tensor.map_apply f _ o).trans (congrArg f (hred t h))
  have hsq (y : Tensor ℝ (s.eraseAxes (List.finRange s.rank))) :
      Tensor.sum (Tensor.square (x / broadcast y s (s.keptAxis (List.finRange s.rank))
        (s.broadcastDims_eraseAxes (List.finRange s.rank)))) =
        Tensor.sum (Tensor.square x) / y o ^ 2 := by
    rw [sum_eq_coord_sum, sum_eq_coord_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun c' _ => ?_
    simp only [Tensor.square, Tensor.map_apply, Tensor.div_apply, hstd]
    ring
  have key (T : ℝ) : x c / σ / MathFunctions.sqrt (T / σ ^ 2 + epsilon / σ / σ) =
      x c / Real.sqrt (T + epsilon) := by
    show x c / σ / Real.sqrt _ = _
    rcases ((abs_nonneg _).trans (hc c)).eq_or_lt with hσ0 | hσ0
    · -- Where the scale is zero so is every entry.
      simp only [abs_nonpos_iff.mp ((hc c).trans_eq hσ0.symm), zero_div]
    · rw [show T / σ ^ 2 + epsilon / σ / σ = (T + epsilon) / σ ^ 2 by ring,
        Real.sqrt_div' _ (sq_nonneg σ), Real.sqrt_sq hσ0.le]
      exact div_div_div_cancel_right₀ hσ0.ne' _ _
  cases mean <;>
  simp only [normalizeL2, Normalization.rmsFibers, Normalization.rmsStatistics, Tensor.abs,
    Tensor.div_apply, hstd, Bool.false_eq_true, ↓reduceIte,
    Tensor.map_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    sqrt_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    Tensor.add_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    Tensor.div_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o), hadd, hmap, hsq] <;>
  simp only [Tensor.map_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    Tensor.maximum_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    Tensor.get_ofCoordFn (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    sqrt_clampNegative_apply (s := s.eraseAxes (List.finRange s.rank)) (i := o),
    full_apply (s.eraseAxes (List.finRange s.rank)) (coordinate := o), Tensor.map_apply, hscale]
  · exact key _
  · rw [Shape.selectAxes_finRange, Context.divNat_real,
      div_right_comm (Tensor.sum (Tensor.square x))]
    exact key _

end TorchLean.Tensor

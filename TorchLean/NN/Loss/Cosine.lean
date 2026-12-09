/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context.Real
public import TorchLean.Tensor.Layers.Loss.Axis
import TorchLean.Tensor.Reduce.Sum

/-!
# Cosine loss properties

Algebraic facts over `ℝ` about the cosine loss, whose executable definition lives in
`TorchLean.Tensor.Layers.Loss`. For positive epsilon, the scaled cosine loss and its selected
gradient equal the epsilon-clipped real formulas. For every epsilon, the half squared distance
that the loss computes between unit normalized vectors is one minus their dot product
(`fiberLoss_eq_one_sub_dot`). These identities are stated over the reals only; a floating-point
execution rounds each division, multiplication and addition, and any reordering of them needs its
own rounding analysis.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open Tensor

noncomputable section

/-! ## Scaled cosine normalization -/

private theorem Loss.Cosine.normFactors_eq {s : Shape} (x : Tensor ℝ s) (epsilon : ℝ)
    (he : 0 < epsilon) :
    Loss.Cosine.normFactors x epsilon =
      let scale := max (Tensor.maxAbs x) epsilon
      (scale, max (Real.sqrt (Tensor.sum (Tensor.square x))) epsilon / scale) := by
  let scale := max (Tensor.maxAbs x) epsilon
  have hs : 0 < scale := lt_of_lt_of_le he (le_max_right _ _)
  have hsum : Tensor.sum (Tensor.map (fun value => (value / scale) * (value / scale)) x) =
      Tensor.sum (Tensor.square x) / scale ^ 2 := by
    rw [sum_eq_coord_sum, sum_eq_coord_sum, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    simp only [Tensor.map_apply, Tensor.square]
    ring
  simp only [Loss.Cosine.normFactors, Context.detach, Algebraic.detach?, MathFunctions.sqrt]
  change (scale, if Real.sqrt (Tensor.sum (Tensor.map
    (fun value => (value / scale) * (value / scale)) x)) > epsilon / scale then
    Real.sqrt (Tensor.sum (Tensor.map (fun value => (value / scale) * (value / scale)) x))
    else epsilon / scale) = _
  rw [hsum, Real.sqrt_div' _ (sq_nonneg scale), Real.sqrt_sq hs.le]
  simp only [gt_iff_lt, div_lt_div_iff_of_pos_right hs]
  split_ifs with h
  · rw [max_eq_left h.le]
  · rw [max_eq_right (le_of_not_gt h)]

private theorem Loss.Cosine.normalized_eq {s : Shape} (x : Tensor ℝ s) (epsilon : ℝ)
    (he : 0 < epsilon) :
    let f := Loss.Cosine.normFactors x epsilon
    Tensor.map (fun value => (value / f.1) / f.2) x =
      Tensor.map (fun value => value / max (Real.sqrt (Tensor.sum (Tensor.square x))) epsilon)
        x := by
  rw [normFactors_eq x epsilon he]
  let scale := max (Tensor.maxAbs x) epsilon
  have hs : 0 < scale := lt_of_lt_of_le he (le_max_right _ _)
  apply Tensor.ext
  intro coordinate
  simp only [Tensor.map_apply]
  exact div_div_div_cancel_right₀ hs.ne' _ _

private theorem Loss.Cosine.dot_div {s : Shape} (x t : Tensor ℝ s) (a b : ℝ) :
    Tensor.sum (Tensor.map (fun value => value / a) x *
      Tensor.map (fun value => value / b) t) = Tensor.sum (x * t) / (a * b) := by
  conv_lhs => rw [sum_eq_coord_sum]
  conv_rhs => rw [sum_eq_coord_sum, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  simp only [mul_def, Tensor.zipWith_apply,
    Tensor.map_apply]
  ring

/-- With a positive norm above its floor, the normalized vector of the cosine loss has unit
squared norm, for every epsilon. -/
private theorem Loss.Cosine.normalized_dot_self {s : Shape} (x : Tensor ℝ s) (epsilon : ℝ)
    (hpos : (Loss.Cosine.normFactors x epsilon).2 > 0)
    (hfloor : (Loss.Cosine.normFactors x epsilon).2 >
      epsilon / (Loss.Cosine.normFactors x epsilon).1) :
    Tensor.sum ((Tensor.map (fun value => (value / (Loss.Cosine.normFactors x epsilon).1) /
        (Loss.Cosine.normFactors x epsilon).2) x) *
      (Tensor.map (fun value => (value / (Loss.Cosine.normFactors x epsilon).1) /
        (Loss.Cosine.normFactors x epsilon).2) x)) = 1 := by
  set scale := (Loss.Cosine.normFactors x epsilon).1
  set squares := Tensor.sum (Tensor.map (fun value => (value / scale) * (value / scale)) x)
  have hsnd : (Loss.Cosine.normFactors x epsilon).2 =
      if Real.sqrt squares > epsilon / scale then Real.sqrt squares else epsilon / scale := rfl
  have hnorm : (Loss.Cosine.normFactors x epsilon).2 = Real.sqrt squares := by
    rw [hsnd] at hfloor ⊢
    split_ifs at hfloor ⊢
    · rfl
    · exact absurd hfloor (lt_irrefl _)
  rw [hnorm] at hpos ⊢
  have hnonneg : 0 ≤ squares := by
    simp only [squares]
    rw [sum_eq_coord_sum]
    exact Finset.sum_nonneg fun c _ => by
      simp only [Tensor.map_apply]
      exact mul_self_nonneg _
  have hsq : Real.sqrt squares ^ 2 = squares := Real.sq_sqrt hnonneg
  have hsum : Tensor.sum (Tensor.map (fun value => (value / scale) / Real.sqrt squares) x *
      Tensor.map (fun value => (value / scale) / Real.sqrt squares) x) =
      squares / Real.sqrt squares ^ 2 := by
    simp only [squares]
    rw [sum_eq_coord_sum, sum_eq_coord_sum, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro c _
    simp only [mul_def, Tensor.zipWith_apply,
      Tensor.map_apply]
    ring
  rw [hsum, hsq]
  exact div_self (ne_of_gt (lt_of_lt_of_le (pow_pos hpos 2) hsq.le))

/-- Half the squared distance of two unit vectors is one minus their dot product. -/
private theorem Loss.Cosine.dot_sub_self_div_two {s : Shape} (a b : Tensor ℝ s)
    (ha : Tensor.sum (a * a) = 1) (hb : Tensor.sum (b * b) = 1) :
    Tensor.sum ((a - b) * (a - b)) / 2 = 1 - Tensor.sum (a * b) := by
  rw [sum_eq_coord_sum] at ha hb ⊢
  rw [sum_eq_coord_sum]
  simp only [mul_def, sub_def, Tensor.zipWith_apply] at ha hb ⊢
  have expand : ∑ c : s.Coord, (a c - b c) * (a c - b c) =
      ∑ c : s.Coord, a c * a c + ∑ c : s.Coord, b c * b c - 2 * ∑ c : s.Coord, a c * b c := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  rw [expand, ha, hb]
  ring

/-- Over the reals the cosine loss of two tensors is one minus the dot product of the normalized
tensors, in both of its branches and for every epsilon. -/
theorem Loss.Cosine.fiberLoss_eq_one_sub_dot {s : Shape} (x t : Tensor ℝ s) (epsilon : ℝ) :
    Loss.Cosine.fiberLoss x t epsilon =
      1 - Tensor.sum ((Tensor.map (fun value => (value / (Loss.Cosine.normFactors x epsilon).1) /
          (Loss.Cosine.normFactors x epsilon).2) x) *
        (Tensor.map (fun value => (value / (Loss.Cosine.normFactors t epsilon).1) /
          (Loss.Cosine.normFactors t epsilon).2) t)) := by
  unfold Loss.Cosine.fiberLoss
  set f := Loss.Cosine.normFactors x epsilon
  set g := Loss.Cosine.normFactors t epsilon
  set p := Tensor.map (fun value => (value / f.1) / f.2) x
  set q := Tensor.map (fun value => (value / g.1) / g.2) t
  change @ite ℝ (f.2 > 0 ∧ f.2 > epsilon / f.1 ∧ g.2 > 0 ∧ g.2 > epsilon / g.1) _
      (Tensor.sum ((p - q) * (p - q)) / 2) (1 - Tensor.sum (p * q)) =
    1 - Tensor.sum (p * q)
  split_ifs with h
  · obtain ⟨hx₀, hx, ht₀, ht⟩ := h
    exact dot_sub_self_div_two p q (normalized_dot_self x epsilon hx₀ hx)
      (normalized_dot_self t epsilon ht₀ ht)
  · rfl

/-- Over the reals the cosine loss over every axis is one minus the dot product of the normalized
tensors, in both of its branches. -/
theorem Tensor.cosineLoss_eq_one_sub_dot {s : Shape} (x t : Tensor ℝ s) (keepdim : Bool)
    (epsilon : ℝ) (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    cosineLoss x t (List.finRange s.rank) keepdim epsilon o =
      1 - Tensor.sum ((Tensor.map (fun value => (value / (Loss.Cosine.normFactors x epsilon).1) /
          (Loss.Cosine.normFactors x epsilon).2) x) *
        (Tensor.map (fun value => (value / (Loss.Cosine.normFactors t epsilon).1) /
          (Loss.Cosine.normFactors t epsilon).2) t)) := by
  rw [cosineLoss_finRange, Loss.Cosine.fiberLoss_eq_one_sub_dot]

/-- For positive `epsilon`, scaling before normalization leaves the real cosine loss at its
epsilon-clipped formula. In floating point the scaled and unscaled schedules can round
differently. -/
theorem Tensor.cosineLoss_eq {s : Shape} (x t : Tensor ℝ s) (keepdim : Bool) (epsilon : ℝ)
    (he : 0 < epsilon) (o : (s.reduce (List.finRange s.rank) keepdim).Coord) :
    cosineLoss x t (List.finRange s.rank) keepdim epsilon o =
      1 - Tensor.sum (x * t) /
        (max (Real.sqrt (Tensor.sum (Tensor.square x))) epsilon *
          max (Real.sqrt (Tensor.sum (Tensor.square t))) epsilon) := by
  rw [cosineLoss_eq_one_sub_dot, Loss.Cosine.normalized_eq x epsilon he,
    Loss.Cosine.normalized_eq t epsilon he, Loss.Cosine.dot_div]

/-- Over the reals, for every epsilon, the derivative of the cosine loss is
`((p̂ · t̂) p̂ - t̂) / ‖p‖` from the normalized vectors, its radial term `(p̂ · t̂) p̂` zero where
the predicted norm is at or below its floor. Where both norms are above their floors `p̂` is a
unit vector, so `d = p̂ - t̂` less its component along `p̂` is `(p̂ · t̂) p̂ - t̂`, as is `d = -t̂`
less its component along `p̂` elsewhere. -/
theorem Loss.Cosine.fiberLossDeriv_eq_radial {s : Shape} (x t : Tensor ℝ s) (epsilon : ℝ) :
    Loss.Cosine.fiberLossDeriv x t epsilon =
      let f := Loss.Cosine.normFactors x epsilon
      let g := Loss.Cosine.normFactors t epsilon
      let p := Tensor.map (fun value => (value / f.1) / f.2) x
      let q := Tensor.map (fun value => (value / g.1) / g.2) t
      zipWith (fun u v =>
        let radial := if f.2 > epsilon / f.1 then Tensor.sum (p * q) * u else 0
        ((radial - v) / f.2) / f.1) p q := by
  dsimp only
  unfold Loss.Cosine.fiberLossDeriv
  set f := Loss.Cosine.normFactors x epsilon
  set g := Loss.Cosine.normFactors t epsilon
  set p := Tensor.map (fun value => (value / f.1) / f.2) x
  set q := Tensor.map (fun value => (value / g.1) / g.2) t
  set d := zipWith (fun u v =>
    (if f.2 > 0 ∧ f.2 > epsilon / f.1 ∧ g.2 > 0 ∧ g.2 > epsilon / g.1 then u else 0) - v) p q
    with hd
  have hc : (if f.2 > epsilon / f.1 then Tensor.sum (p * d) else 0) =
      if f.2 > 0 ∧ f.2 > epsilon / f.1 ∧ g.2 > 0 ∧ g.2 > epsilon / g.1 then
        1 - Tensor.sum (p * q)
      else if f.2 > epsilon / f.1 then -Tensor.sum (p * q) else 0 := by
    by_cases h : f.2 > 0 ∧ f.2 > epsilon / f.1 ∧ g.2 > 0 ∧ g.2 > epsilon / g.1
    · rw [ite_eq_left h, ite_eq_left h.2.1, ← normalized_dot_self x epsilon h.1 h.2.1,
        sum_eq_coord_sum, sum_eq_coord_sum, sum_eq_coord_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun c _ => by
        simp only [hd, mul_def, Tensor.zipWith_apply, ite_eq_left h]
        ring
    · rw [ite_eq_right h, sum_eq_coord_sum, sum_eq_coord_sum, ← Finset.sum_neg_distrib]
      congr 1
      exact Finset.sum_congr rfl fun c _ => by
        simp only [hd, mul_def, Tensor.zipWith_apply, ite_eq_right h]
        ring
  change zipWith (fun u v =>
    ((v - (if f.2 > epsilon / f.1 then Tensor.sum (p * d) else 0) * u) / f.2) / f.1) p d = _
  rw [hc]
  refine Tensor.ext fun c => ?_
  simp only [hd, Tensor.zipWith_apply]
  by_cases h : f.2 > 0 ∧ f.2 > epsilon / f.1 ∧ g.2 > 0 ∧ g.2 > epsilon / g.1
  · simp only [ite_eq_left h, ite_eq_left h.2.1]
    ring
  · simp only [ite_eq_right h]
    split_ifs <;> ring

/-- For positive `epsilon`, the scaled pullback equals the clipped real gradient, whose radial term
is zero when the predicted norm is at or below `epsilon`. -/
theorem Loss.Cosine.fiberLossDeriv_eq {s : Shape} (x t : Tensor ℝ s) (epsilon : ℝ)
    (he : 0 < epsilon) :
    Loss.Cosine.fiberLossDeriv x t epsilon =
      let xn := Real.sqrt (Tensor.sum (Tensor.square x))
      let tn := Real.sqrt (Tensor.sum (Tensor.square t))
      let xd := max xn epsilon
      let td := max tn epsilon
      zipWith (fun p q =>
        (if xn > epsilon then Tensor.sum (x * t) / (xd ^ 3 * td) * p else 0) -
          q / (xd * td)) x t := by
  let xs := max (Tensor.maxAbs x) epsilon
  let ts := max (Tensor.maxAbs t) epsilon
  let xn := Real.sqrt (Tensor.sum (Tensor.square x))
  let tn := Real.sqrt (Tensor.sum (Tensor.square t))
  let xd := max xn epsilon
  let td := max tn epsilon
  have hxs : 0 < xs := lt_of_lt_of_le he (le_max_right _ _)
  have hts : 0 < ts := lt_of_lt_of_le he (le_max_right _ _)
  have hxd : 0 < xd := lt_of_lt_of_le he (le_max_right _ _)
  have htd : 0 < td := lt_of_lt_of_le he (le_max_right _ _)
  rw [fiberLossDeriv_eq_radial]
  simp only [normFactors_eq x epsilon he, normFactors_eq t epsilon he]
  dsimp only [xs] at hxs
  dsimp only [ts] at hts
  simp_rw [div_div_div_cancel_right₀ hxs.ne', div_div_div_cancel_right₀ hts.ne']
  change zipWith (fun u v =>
    let radial := if xd / xs > epsilon / xs then
      Tensor.sum (Tensor.map (fun w => w / xd) x *
        Tensor.map (fun w => w / td) t) * u else 0
    ((radial - v) / (xd / xs)) / xs)
    (Tensor.map (fun w => w / xd) x) (Tensor.map (fun w => w / td) t) = _
  rw [dot_div]
  have hactive : epsilon / xs < xd / xs ↔ epsilon < xn := by
    rw [div_lt_div_iff_of_pos_right (show 0 < xs from hxs)]
    simp [xd, lt_max_iff]
  simp only [gt_iff_lt, hactive]
  apply Tensor.ext
  intro coordinate
  simp only [Tensor.zipWith_apply,
    Tensor.map_apply]
  dsimp only [xs, xd, td, xn, tn] at *
  split_ifs <;> field_simp [hxs.ne', hxd.ne', htd.ne']
  ring

/-! ## The backward over chosen axes -/

/-- Over ℝ, at every list of axes and either `keepdim`, `cosineLossBackward` is the adjoint of
`cosineLossJvp` for the finite dot product. -/
theorem Tensor.dotProduct_cosineLossJvp {s : Shape} (x t dx : Tensor ℝ s)
    (dims : List (Fin s.rank)) (keepdim : Bool) (epsilon : ℝ)
    (g : Tensor ℝ (s.reduce dims keepdim)) :
    Tensor.dotProduct (cosineLossJvp x t dx dims keepdim epsilon) g =
      Tensor.dotProduct dx (cosineLossBackward x t dims keepdim epsilon g) := by
  rw [cosineLossBackward, dotProduct_ofFibers]
  unfold Tensor.dotProduct
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [cosineLossJvp_apply, Tensor.dot, Tensor.sum_eq_coord_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [Tensor.mul_apply, Tensor.scale, Tensor.map_apply]
  ring

end

end TorchLean

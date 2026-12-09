/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.DirectedBasic
import TorchLean.Verify.CROWN.BoundOps.Interval
import TorchLean.NN.Softmax

/-!
# Enclosures of the rounded IBP boxes at nonlinear endpoint operations

The lemmas here are stated at a scalar whose nonlinear endpoint operations are lawful as well
(`LawfulNonlinearBoundOps`). The boxes of the exponential, logarithmic, hyperbolic and trigonometric
transfers enclose the real function values (`FlatBox.safeLogSoftplus?_encloses`,
`coshBounds_enclosure`, `asinhBounds_enclosure`, `tanBounds_enclosure`), softplus's box at a scale
`beta` and at its linear tail encloses `Activation.softplusWith` and `Activation.softplusThreshold`
(`FlatBox.softplusWith?_encloses`, `FlatBox.softplusThreshold_encloses`), and log softmax's box
encloses the real log probabilities (`logSoftmaxEntry_encloses`). The box of `mulDiv`, the meet of
the boxes of its two factor orders, encloses `x y / z` (`mulDivBounds_enclosure`), and the box of
its tangent encloses `u y / z + x v / z - w x y / z²` (`mulDivTangentBounds_enclosure`,
`encloses_mulDivTangent`). Mean squared error divides an enclosure of the sum of the squared
differences by an enclosure of the exact coordinate count (`Box.mean?_encloses`), batch norm's box
encloses the real normalization (`batchNormBounds_encloses`), and a layer norm's box, the directed
box of each row met with the uniform range of each entry, encloses the real layer norm
(`layerNormBox?_encloses`, `layerNormRange_encloses`).
-/

@[expose] public section

open FloatLib.Numerics (Interval)

namespace TorchLean.CROWN.Directed
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- Both `safeLogSoftplus` paths enclose `log (softplus x + epsilon)`, including its varying
epsilon.

The executable positivity check supplies the logarithm's domain. If the logarithm transfer
declines, directed reciprocal bounds give `1 - 1/z ≤ log z ≤ z - 1`.
-/
theorem safeLogSoftplusBounds_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains
      (fun x epsilon => Real.log (Real.log (1 + Real.exp x) + epsilon))
      (NonlinearBoundOps.safeLogSoftplusBounds (α := α)) := by
  intro I E J x epsilon hout hx he
  obtain ⟨helo, hehi⟩ := he
  unfold NonlinearBoundOps.safeLogSoftplusBounds at hout
  obtain ⟨soft, hsoft, hout⟩ := Option.bind_eq_some_iff.mp hout
  dsimp only at hout
  have hsoftBounds := softplusBounds_enclosure hsoft hx
  have hlo : value (BoundOps.addDown soft.lo E.lo) ≤
      Real.log (1 + Real.exp x) + epsilon :=
    (LawfulBoundOps.addDown_le _ _).trans (add_le_add hsoftBounds.1 helo)
  have hhi : Real.log (1 + Real.exp x) + epsilon ≤
      value (BoundOps.addUp soft.hi E.hi) :=
    (add_le_add hsoftBounds.2 hehi).trans (LawfulBoundOps.le_addUp _ _)
  split at hout
  next hpos =>
    have hposReal : 0 < value (BoundOps.addDown soft.lo E.lo) := by
      simpa only [(LawfulBoundOps.toReal_zero (α := α))] using
        (LawfulBoundOps.lt_iff 0 _).mp hpos
    have hz := hposReal.trans_le hlo
    split at hout
    next bounds hlog =>
      cases Option.some.inj hout
      exact LawfulNonlinearBoundOps.encloses.log hlog ⟨hlo, hhi⟩
    next hlog =>
      obtain ⟨reciprocal, hdiv, hout⟩ := Option.bind_eq_some_iff.mp hout
      cases Option.some.inj hout
      have hone : LawfulBoundOps.Contains (.point (1 : α)) 1 :=
        ⟨LawfulBoundOps.toReal_one.le, LawfulBoundOps.toReal_one.ge⟩
      have hreciprocal := LawfulNonlinearBoundOps.encloses.div hdiv hone ⟨hlo, hhi⟩
      constructor
      · calc
          value (BoundOps.subDown 1 reciprocal.hi) ≤ 1 - value reciprocal.hi := by
            simpa only [(LawfulBoundOps.toReal_one (α := α))] using
              LawfulBoundOps.subDown_le (1 : α) reciprocal.hi
          _ ≤ 1 - 1 / (Real.log (1 + Real.exp x) + epsilon) :=
            sub_le_sub_left hreciprocal.2 1
          _ ≤ Real.log (Real.log (1 + Real.exp x) + epsilon) := by
            simpa only [one_div] using Real.one_sub_inv_le_log_of_pos hz
      · calc
          Real.log (Real.log (1 + Real.exp x) + epsilon) ≤
              Real.log (1 + Real.exp x) + epsilon - 1 :=
            Real.log_le_sub_one_of_pos hz
          _ ≤ value (BoundOps.addUp soft.hi E.hi) - 1 := sub_le_sub_right hhi 1
          _ ≤ value (BoundOps.subUp (BoundOps.addUp soft.hi E.hi) 1) := by
            simpa only [(LawfulBoundOps.toReal_one (α := α))] using
              LawfulBoundOps.le_subUp (BoundOps.addUp soft.hi E.hi) (1 : α)
  next => contradiction

end
end TorchLean.CROWN.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- `safeLogSoftplus` uses the same enclosed scalar epsilon at every input coordinate. -/
theorem safeLogSoftplus?_encloses
    {x epsilon box : FlatBox α} {n : Nat} {f e : Nat → ℝ}
    (hx : RowEncloses x n f) (he : RowEncloses epsilon 1 e)
    (hbox : FlatBox.safeLogSoftplus? x epsilon = some box) :
    RowEncloses box n (fun i => Real.log (Real.log (1 + Real.exp (f i)) + e 0)) := by
  obtain ⟨d, lo, hi⟩ := epsilon
  have hd := he.1
  change d = 1 at hd
  subst hd
  rw [rowEncloses_iff] at he
  simp only [FlatBox.safeLogSoftplus?, dite_true] at hbox
  apply CROWN.FlatBox.mapEnclosure?_encloses
      (F := fun x => Real.log (Real.log (1 + Real.exp x) + e 0))
    ?_ hx hbox
  intro I J x' hout hx'
  exact safeLogSoftplusBounds_enclosure hout hx' (he 0)

/-- The smooth softplus transfer at a shared scale (`FlatBox.softplusWith?`) encloses
`softplusWith x beta`, the softplus of `x * beta` divided by `beta`, which is `softplus x` on its
branch where both endpoints of `beta` are one. -/
theorem softplusWith?_encloses
    {x beta box : FlatBox α} {n : Nat} {f b : Nat → ℝ}
    (hx : RowEncloses x n f) (hb : RowEncloses beta 1 b)
    (hbox : FlatBox.softplusWith? x beta = some box) :
    RowEncloses box n (fun i => Activation.softplusWith (f i) (b 0)) := by
  obtain ⟨d, lo, hi⟩ := beta
  have hd := hb.1
  change d = 1 at hd
  subst hd
  rw [rowEncloses_iff] at hb
  simp only [FlatBox.softplusWith?, dite_true] at hbox
  split at hbox
  · -- Both endpoints of `beta` are one, so `beta` is one and `softplusWith x 1` is `softplus x`.
    rename_i hone
    simp only [Bool.and_eq_true] at hone
    obtain ⟨hlo, hhi⟩ := hone
    have hlo1 := (LawfulBoundOps.toReal_eq_of_beq hlo).trans LawfulBoundOps.toReal_one
    have hhi1 := (LawfulBoundOps.toReal_eq_of_beq hhi).trans LawfulBoundOps.toReal_one
    have h1 : b 0 = 1 := le_antisymm ((hb 0).2.trans_eq hhi1) (hlo1.symm.trans_le (hb 0).1)
    apply CROWN.FlatBox.mapEnclosure?_encloses (F := fun x => Activation.softplusWith x (b 0)) ?_
      hx hbox
    intro I J x' hout hx'
    simpa only [h1, Activation.softplusWith_eq_div, mul_one, div_one,
      Activation.softplus_eq_log_one_add_exp] using softplusBounds_enclosure hout hx'
  · apply CROWN.FlatBox.mapEnclosure?_encloses (F := fun x => Activation.softplusWith x (b 0)) ?_
      hx hbox
    intro I J x' hout hx'
    obtain ⟨soft, hsoft, hout⟩ := Option.bind_eq_some_iff.mp hout
    have hs := softplusBounds_enclosure hsoft (Interval.mul_encloses hx' (hb 0))
    beta_reduce at hs
    rw [← Activation.softplus_eq_log_one_add_exp] at hs
    simp only [Activation.softplusWith_eq_div]
    exact LawfulNonlinearBoundOps.encloses.div hout hs (hb 0)

/-- At the linear tail, the hull of the input box and the smooth transfer's box encloses
`softplusThreshold x beta threshold` at every threshold, which is `x` or `softplusWith x beta` at
each entry. -/
theorem softplusThreshold_encloses
    {x beta S box : FlatBox α} {n : Nat} {f b : Nat → ℝ} (threshold : ℝ)
    (hx : RowEncloses x n f) (hb : RowEncloses beta 1 b)
    (hS : FlatBox.softplusWith? x beta = some S) (hbox : (x.combine .hull S).toOption = some box) :
    RowEncloses box n (fun i => Activation.softplusThreshold (f i) (b 0) threshold) := by
  cases hC : x.combine .hull S with
  | error e => simp [hC, Except.toOption] at hbox
  | ok C =>
    simp only [hC, Except.toOption, Option.some.injEq] at hbox
    subst hbox
    refine FlatBox.hull_encloses hx (softplusWith?_encloses hx hb hS) (fun i _ => ?_) hC
    unfold Activation.softplusThreshold
    split_ifs
    exacts [Or.inl rfl, Or.inr rfl]

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- `eluBounds a s t` encloses `x * s` above 0 and `(exp (x * t) - 1) * (a * s)` at most 0, for
any signs of `a`, `s` and `t`. -/
theorem eluBounds_enclosure (a s t : α) :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => if 0 < x then x * value s
      else (Real.exp (x * value t) - 1) * (value a * value s)) (eluBounds a s t) := by
  intro I J x h hx
  obtain ⟨hlo, hhi⟩ := hx
  have hpos : ∀ e : α, 0 < e ↔ 0 < value e := fun e => by
    rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero]
  unfold eluBounds at h
  by_cases h₀ : 0 < I.lo
  · simp only [h₀, ↓reduceIte, Option.some.injEq] at h
    have hx : 0 < x := ((hpos I.lo).mp h₀).trans_le hlo
    simp only [hx, ↓reduceIte]
    subst h
    exact Interval.mul_encloses (al := I.lo) (au := I.hi) (bl := s) (bu := s) ⟨hlo, hhi⟩
      ⟨le_rfl, le_rfl⟩
  simp only [h₀, ↓reduceIte, Option.bind_eq_bind] at h
  obtain ⟨e, he, h⟩ := Option.bind_eq_some_iff.mp h
  -- the negative branch, on `[I.lo, min I.hi 0]`
  have hneg : x ≤ 0 → LawfulBoundOps.Contains
      (Interval.mul ⟨BoundOps.subDown e.lo 1, BoundOps.subUp e.hi 1⟩
        (Interval.mul (.point a) (.point s)))
      ((Real.exp (x * value t) - 1) * (value a * value s)) := by
    intro hx0
    have hxm : x ≤ value (Context.minimum I.hi 0) := by
      rw [LawfulBoundOps.toReal_minimum, LawfulBoundOps.toReal_zero]
      exact le_min hhi hx0
    have hu := Interval.mul_encloses (al := I.lo) (au := Context.minimum I.hi 0) (bl := t)
      (bu := t) ⟨hlo, hxm⟩ ⟨le_rfl, le_rfl⟩
    obtain ⟨hex₁, hex₂⟩ := LawfulNonlinearBoundOps.encloses.exp he hu
    have hd := LawfulBoundOps.subDown_le e.lo 1
    have hu' := LawfulBoundOps.le_subUp e.hi 1
    rw [LawfulBoundOps.toReal_one] at hd hu'
    have hl : value (BoundOps.subDown e.lo 1) ≤ Real.exp (x * value t) - 1 := by linarith
    have hh : Real.exp (x * value t) - 1 ≤ value (BoundOps.subUp e.hi 1) := by linarith
    have hc := Interval.mul_encloses (al := a) (au := a) (bl := s) (bu := s) ⟨le_rfl, le_rfl⟩
      ⟨le_rfl, le_rfl⟩
    exact Interval.mul_encloses ⟨hl, hh⟩ hc
  split_ifs at h with h₁
  · cases Option.some.inj h
    simp only [LawfulBoundOps.Contains, LawfulBoundOps.toReal_minimum,
      LawfulBoundOps.toReal_maximum]
    split_ifs with hx
    · have hp := Interval.mul_encloses (al := 0) (au := I.hi) (bl := s) (bu := s) (x := x)
        ⟨(by rw [LawfulBoundOps.toReal_zero]; exact hx.le), hhi⟩ ⟨le_rfl, le_rfl⟩
      exact ⟨(min_le_right _ _).trans hp.1, hp.2.trans (le_max_right _ _)⟩
    · have hn := hneg (not_lt.mp hx)
      exact ⟨(min_le_left _ _).trans hn.1, hn.2.trans (le_max_left _ _)⟩
  · cases Option.some.inj h
    have hx : ¬ 0 < x := fun hx => h₁ ((hpos I.hi).mpr (hx.trans_le hhi))
    simp only [hx, ↓reduceIte]
    exact hneg (not_lt.mp hx)

/-- `halfBounds` encloses `x / 2`. -/
theorem halfBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => x / 2) (halfBounds (α := α)) := by
  intro I J x h hx
  have hd := LawfulBoundOps.addDown_le (1 : α) 1
  have hu := LawfulBoundOps.le_addUp (1 : α) 1
  rw [LawfulBoundOps.toReal_one] at hd hu
  have h2 : value (BoundOps.addDown (1 : α) 1) ≤ (2 : ℝ) ∧
      (2 : ℝ) ≤ value (BoundOps.addUp (1 : α) 1) := ⟨by linarith, by linarith⟩
  exact LawfulNonlinearBoundOps.encloses.div h hx h2

/-- `expNegBounds` encloses `exp (-x)`. -/
theorem expNegBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => Real.exp (-x)) (expNegBounds (α := α)) := by
  intro I J x h hx
  have hd := LawfulBoundOps.subDown_le (0 : α) I.hi
  have hu := LawfulBoundOps.le_subUp (0 : α) I.lo
  rw [LawfulBoundOps.toReal_zero] at hd hu
  have hl : value (BoundOps.subDown 0 I.hi) ≤ -x := by linarith [hx.2]
  have hh : -x ≤ value (BoundOps.subUp 0 I.lo) := by linarith [hx.1]
  exact LawfulNonlinearBoundOps.encloses.exp h ⟨hl, hh⟩

/-- `sinhBounds` encloses `sinh`. -/
theorem sinhBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains Real.sinh (sinhBounds (α := α)) := by
  intro I J x h hx
  unfold sinhBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨e, he, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨f, hf, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨hex₁, hex₂⟩ := LawfulNonlinearBoundOps.encloses.exp he hx
  obtain ⟨hfx₁, hfx₂⟩ : LawfulBoundOps.Contains f (Real.exp (-x)) :=
    expNegBounds_enclosure (α := α) hf hx
  have hd := LawfulBoundOps.subDown_le e.lo f.hi
  have hu := LawfulBoundOps.le_subUp e.hi f.lo
  have hl : value (BoundOps.subDown e.lo f.hi) ≤ Real.exp x - Real.exp (-x) := by linarith
  have hh : Real.exp x - Real.exp (-x) ≤ value (BoundOps.subUp e.hi f.lo) := by linarith
  have hJ : LawfulBoundOps.Contains J ((Real.exp x - Real.exp (-x)) / 2) :=
    halfBounds_enclosure (α := α) h ⟨hl, hh⟩
  rwa [Real.sinh_eq]

/-- `twoCoshAt a` bounds `2 cosh a`. -/
theorem twoCoshAt_mem {a : α} {I : Interval α} (h : twoCoshAt a = some I) :
    LawfulBoundOps.Contains I (2 * Real.cosh (value a)) := by
  unfold twoCoshAt at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨e, he, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨f, hf, h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  have hpoint : LawfulBoundOps.Contains (.point a) (value a) := ⟨le_rfl, le_rfl⟩
  obtain ⟨hex₁, hex₂⟩ := LawfulNonlinearBoundOps.encloses.exp he hpoint
  obtain ⟨hfx₁, hfx₂⟩ : LawfulBoundOps.Contains f (Real.exp (-value a)) :=
    expNegBounds_enclosure (α := α) hf hpoint
  have hd := LawfulBoundOps.addDown_le e.lo f.lo
  have hu := LawfulBoundOps.le_addUp e.hi f.hi
  rw [Real.cosh_eq]
  constructor <;> dsimp only <;> linarith

/-- `coshBounds` encloses `cosh`. -/
theorem coshBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains Real.cosh (coshBounds (α := α)) := by
  intro I J x h hx
  obtain ⟨hlo, hhi⟩ := hx
  unfold coshBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨hL₁, hL₂⟩ := twoCoshAt_mem (α := α) hl
  obtain ⟨hU₁, hU₂⟩ := twoCoshAt_mem (α := α) hu
  have hz : ∀ e : α, (0 < e ↔ 0 < value e) ∧ (e < 0 ↔ value e < 0) := fun e => by
    rw [LawfulBoundOps.lt_iff (α := α) 0 e, LawfulBoundOps.lt_iff (α := α) e 0,
      LawfulBoundOps.toReal_zero]
    exact ⟨.rfl, .rfl⟩
  have hup : 2 * Real.cosh x ≤ value (Context.maximum l.hi u.hi) := by
    rw [LawfulBoundOps.toReal_maximum]
    have habs : |x| ≤ max |value I.lo| |value I.hi| := abs_le_max_abs_abs hlo hhi
    rcases le_total |value I.lo| |value I.hi| with hle | hle
    · have hc : Real.cosh x ≤ Real.cosh (value I.hi) :=
        Real.cosh_le_cosh.mpr (by rwa [max_eq_right hle] at habs)
      exact le_max_of_le_right (by linarith)
    · have hc : Real.cosh x ≤ Real.cosh (value I.lo) :=
        Real.cosh_le_cosh.mpr (by rwa [max_eq_left hle] at habs)
      exact le_max_of_le_left (by linarith)
  have hlow :
      value (if 0 < I.lo then l.lo else if I.hi < 0 then u.lo else BoundOps.addDown 1 1) ≤
        2 * Real.cosh x := by
    split_ifs with h₀ h₁
    · have h0 := (hz I.lo).1.mp h₀
      have hc : Real.cosh (value I.lo) ≤ Real.cosh x := Real.cosh_le_cosh.mpr (by
        rw [abs_of_pos h0, abs_of_pos (h0.trans_le hlo)]; exact hlo)
      linarith
    · have h1 := (hz I.hi).2.mp h₁
      have hc : Real.cosh (value I.hi) ≤ Real.cosh x := Real.cosh_le_cosh.mpr (by
        rw [abs_of_neg h1, abs_of_neg (hhi.trans_lt h1)]; linarith)
      linarith
    · have hd := LawfulBoundOps.addDown_le (1 : α) 1
      rw [LawfulBoundOps.toReal_one] at hd
      linarith [Real.one_le_cosh x]
  obtain ⟨hx₁, hx₂⟩ : LawfulBoundOps.Contains J (2 * Real.cosh x / 2) :=
    halfBounds_enclosure (α := α) h ⟨hlow, hup⟩
  constructor <;> linarith

/-- `logSoftmaxBounds bounds k` encloses entry `k` of the log-softmax of `t` when `bounds`
encloses `t` at every index: at R that entry is `t k - log (∑ j, exp (t j))`
(`LogSoftmax.getScalar_vec_eq_sub_log`), which is
`-log (∑ j, if j = k then 1 else exp (t j - t k))`. -/
theorem logSoftmaxBounds_encloses {n : Nat} {bounds : Fin n → Interval α} {k : Fin n}
    {b : Interval α} {t : Tensor ℝ [n]}
    (ht : ∀ j, LawfulBoundOps.Contains (bounds j) (t.getScalar j))
    (h : logSoftmaxBounds bounds k = some b) :
    LawfulBoundOps.Contains b ((LogSoftmax.vec t).getScalar k) := by
  cases n with
  | zero => exact k.elim0
  | succ n =>
  set x : Fin (n + 1) → ℝ := fun j => t.getScalar j with hxdef
  have hshift : x k - Real.log (∑ j, Real.exp (x j)) =
      -Real.log (∑ j, if j = k then 1 else Real.exp (x j - x k)) := by
    have hs : (∑ j, if j = k then (1 : ℝ) else Real.exp (x j - x k)) =
        ∑ j, Real.exp (x j - x k) :=
      Finset.sum_congr rfl fun j _ => by split_ifs with hj <;> simp [hj]
    have hpos : 0 < ∑ j, Real.exp (x j - x k) :=
      Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨k, Finset.mem_univ _⟩
    have hfac : (∑ j, Real.exp (x j)) = Real.exp (x k) * ∑ j, Real.exp (x j - x k) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by rw [← Real.exp_add]; ring_nf
    rw [hs, hfac, Real.log_mul (Real.exp_pos _).ne' hpos.ne', Real.log_exp]; ring
  unfold logSoftmaxBounds at h
  obtain ⟨e, he, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  have hterm : ∀ j, value (e j).lo ≤ (if j = k then 1 else Real.exp (x j - x k)) ∧
      (if j = k then 1 else Real.exp (x j - x k)) ≤ value (e j).hi := by
    intro j
    have hj := Tensor.sequenceFinM_get_of_eq_some he j
    by_cases hjk : j = k
    · simp only [hjk, ↓reduceIte, Option.some.injEq] at hj ⊢
      simp [← hj, Interval.point, LawfulBoundOps.toReal_one (α := α)]
    · simp only [hjk, ↓reduceIte] at hj ⊢
      have hd := LawfulBoundOps.subDown_le (bounds j).lo (bounds k).hi
      have hu := LawfulBoundOps.le_subUp (bounds j).hi (bounds k).lo
      have hl' : value (BoundOps.subDown (bounds j).lo (bounds k).hi) ≤ x j - x k := by
        linarith [(ht j).1, (ht k).2]
      have hh' : x j - x k ≤ value (BoundOps.subUp (bounds j).hi (bounds k).lo) := by
        linarith [(ht j).2, (ht k).1]
      exact LawfulNonlinearBoundOps.encloses.exp hj ⟨hl', hh'⟩
  have hs := sum_encloses (fun j => (e j).lo) (fun j => (e j).hi)
    (fun j => if j = k then 1 else Real.exp (x j - x k)) hterm
  obtain ⟨hL₁, hL₂⟩ := LawfulNonlinearBoundOps.encloses.log hl hs
  have hd := LawfulBoundOps.subDown_le (0 : α) l.hi
  have hu := LawfulBoundOps.le_subUp (0 : α) l.lo
  rw [LawfulBoundOps.toReal_zero] at hd hu
  rw [LogSoftmax.getScalar_vec_eq_sub_log]
  change value (BoundOps.subDown 0 l.hi) ≤ x k - Real.log (∑ j, Real.exp (x j)) ∧
    x k - Real.log (∑ j, Real.exp (x j)) ≤ value (BoundOps.subUp 0 l.lo)
  rw [hshift]
  exact ⟨by linarith, by linarith⟩

/-- `logSoftmaxEntry dim lo hi c` encloses entry `c` of the log-softmax of `x` along `dim`
when `lo` and `hi` enclose `x` at every coordinate. -/
theorem logSoftmaxEntry_encloses {s : Shape} (dim : Fin s.rank) {lo hi : Tensor α s}
    {x : Tensor ℝ s} (hx : ∀ c, value (lo c) ≤ x c ∧ x c ≤ value (hi c)) (c : s.Coord)
    {b : Interval α} (h : logSoftmaxEntry dim lo hi c = some b) :
    LawfulBoundOps.Contains b ((Tensor.logSoftmax x dim) c) := by
  rw [Tensor.logSoftmax_apply, LogSoftmax.Normalizer.vec_oneLevel]
  refine logSoftmaxBounds_encloses (fun j => ?_) h
  simp only [LawfulBoundOps.Contains, getScalar_eq_apply, fiber_apply]
  exact hx _

/-- `expm1Bounds` encloses `exp x - 1`. -/
theorem expm1Bounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => Real.exp x - 1) (expm1Bounds (α := α)) := by
  intro I J x h hx
  unfold expm1Bounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨e, he, h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  obtain ⟨hex₁, hex₂⟩ := LawfulNonlinearBoundOps.encloses.exp he hx
  have hd := LawfulBoundOps.subDown_le e.lo (1 : α)
  have hu := LawfulBoundOps.le_subUp e.hi (1 : α)
  rw [LawfulBoundOps.toReal_one] at hd hu
  constructor <;> dsimp only <;> linarith

/-- `log1pBounds` encloses `log (1 + x)`. -/
theorem log1pBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => Real.log (1 + x)) (log1pBounds (α := α)) := by
  intro I J x h hx
  have hd := LawfulBoundOps.addDown_le (1 : α) I.lo
  have hu := LawfulBoundOps.le_addUp (1 : α) I.hi
  rw [LawfulBoundOps.toReal_one] at hd hu
  have hl : value (BoundOps.addDown (1 : α) I.lo) ≤ 1 + x := by linarith [hx.1]
  have hh : 1 + x ≤ value (BoundOps.addUp (1 : α) I.hi) := by linarith [hx.2]
  exact LawfulNonlinearBoundOps.encloses.log h ⟨hl, hh⟩

/-- `rsqrtBounds` encloses `1 / sqrt x`. -/
theorem rsqrtBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => 1 / Real.sqrt x) (rsqrtBounds (α := α)) := by
  intro I J x h hx
  unfold rsqrtBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
  have hone : LawfulBoundOps.Contains (.point (1 : α)) 1 :=
    ⟨LawfulBoundOps.toReal_one.le, LawfulBoundOps.toReal_one.ge⟩
  exact LawfulNonlinearBoundOps.encloses.div h hone (LawfulNonlinearBoundOps.encloses.sqrt hr hx)

/-- `tanBounds` encloses `tan`. -/
theorem tanBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains Real.tan (tanBounds (α := α)) := by
  intro I J x h hx
  unfold tanBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨s, hs, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
  rw [Real.tan_eq_sin_div_cos]
  exact LawfulNonlinearBoundOps.encloses.div h (LawfulNonlinearBoundOps.encloses.sin hs hx)
    (LawfulNonlinearBoundOps.encloses.cos hc hx)

/-- `logbBounds b` encloses `logb b`. -/
theorem logbBounds_enclosure (b : Nat) :
    UnaryEnclosure LawfulBoundOps.Contains (Real.logb b) (logbBounds (α := α) b) := by
  intro I J x h hx
  unfold logbBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
  exact LawfulNonlinearBoundOps.encloses.div h (LawfulNonlinearBoundOps.encloses.log hl hx)
    (LawfulNonlinearBoundOps.encloses.log hd (Interval.ofNat_encloses (α := α) b))

/-- `exp2Bounds` encloses `2 ^ x`. -/
theorem exp2Bounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains (fun x => (2 : ℝ) ^ x) (exp2Bounds (α := α)) := by
  intro I J x h hx
  unfold exp2Bounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
  have hb := Interval.ofNat_encloses (α := α) 2
  simp only [Nat.cast_ofNat] at hb
  have hp : LawfulBoundOps.Contains (Interval.mul d I) (Real.log 2 * x) :=
    Interval.mul_encloses (LawfulNonlinearBoundOps.encloses.log hd hb) hx
  beta_reduce
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
  exact LawfulNonlinearBoundOps.encloses.exp h hp

/-- `asinhAt a` bounds `arsinh a`. -/
theorem asinhAt_mem {a : α} {I : Interval α} (h : asinhAt a = some I) :
    LawfulBoundOps.Contains I (Real.arsinh (value a)) := by
  unfold asinhAt at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
  have hd := LawfulBoundOps.addDown_le (1 : α) (BoundOps.mulDown a a)
  have hu := LawfulBoundOps.le_addUp (1 : α) (BoundOps.mulUp a a)
  have hmd := LawfulBoundOps.mulDown_le a a
  have hmu := LawfulBoundOps.le_mulUp a a
  rw [LawfulBoundOps.toReal_one] at hd hu
  have hsq : value (BoundOps.addDown (1 : α) (BoundOps.mulDown a a)) ≤ 1 + value a ^ 2 ∧
      1 + value a ^ 2 ≤ value (BoundOps.addUp (1 : α) (BoundOps.mulUp a a)) := by
    rw [sq]; constructor <;> linarith
  obtain ⟨hr₁, hr₂⟩ := LawfulNonlinearBoundOps.encloses.sqrt hr hsq
  have hsd := LawfulBoundOps.addDown_le a r.lo
  have hsu := LawfulBoundOps.le_addUp a r.hi
  have hl : value (BoundOps.addDown a r.lo) ≤ value a + Real.sqrt (1 + value a ^ 2) := by
    linarith
  have hh : value a + Real.sqrt (1 + value a ^ 2) ≤ value (BoundOps.addUp a r.hi) := by
    linarith
  rw [Real.arsinh]
  exact LawfulNonlinearBoundOps.encloses.log h ⟨hl, hh⟩

/-- `asinhBounds` encloses `arsinh`. -/
theorem asinhBounds_enclosure :
    UnaryEnclosure LawfulBoundOps.Contains Real.arsinh (asinhBounds (α := α)) := by
  intro I J x h hx
  obtain ⟨hlo, hhi⟩ := hx
  unfold asinhBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  exact ⟨(asinhAt_mem hl).1.trans (Real.arsinh_le_arsinh.mpr hlo),
    (Real.arsinh_le_arsinh.mpr hhi).trans (asinhAt_mem hu).2⟩

/-- `hypotBounds` encloses `hypot` at `ℝ`. -/
theorem hypotBounds_enclosure :
    BinaryEnclosure LawfulBoundOps.Contains (Context.hypot (α := ℝ)) (hypotBounds (α := α)) := by
  intro A B J x y h hx hy
  rw [Context.hypot_real]
  have hp : LawfulBoundOps.Contains (Interval.mul A A) (x * x) := Interval.mul_encloses hx hx
  have hq : LawfulBoundOps.Contains (Interval.mul B B) (y * y) := Interval.mul_encloses hy hy
  have hd := LawfulBoundOps.addDown_le (Context.maximum (0 : α) (Interval.mul A A).lo)
    (Context.maximum 0 (Interval.mul B B).lo)
  have hu := LawfulBoundOps.le_addUp (Interval.mul A A).hi (Interval.mul B B).hi
  simp only [LawfulBoundOps.toReal_maximum, LawfulBoundOps.toReal_zero] at hd
  have hx2 : 0 ≤ x * x := mul_self_nonneg x
  have hy2 : 0 ≤ y * y := mul_self_nonneg y
  have hl : value (BoundOps.addDown (Context.maximum (0 : α) (Interval.mul A A).lo)
      (Context.maximum 0 (Interval.mul B B).lo)) ≤ x * x + y * y := by
    linarith [max_le hx2 hp.1, max_le hy2 hq.1]
  have hh : x * x + y * y ≤ value (BoundOps.addUp (Interval.mul A A).hi (Interval.mul B B).hi) := by
    linarith [hp.2, hq.2]
  exact LawfulNonlinearBoundOps.encloses.sqrt h ⟨hl, hh⟩

/-- `mulDivBounds` encloses `Algebraic.mulDiv` at `ℝ`, `x y / z`: each factor order encloses
`x (y / z) = (x / z) y`, so their meet does too. -/
theorem mulDivBounds_enclosure :
    TernaryEnclosure LawfulBoundOps.Contains (Algebraic.mulDiv (α := ℝ))
      (mulDivBounds (α := α)) := by
  intro A B C J x y z h hx hy hz
  rw [Context.mulDiv_real]
  refine meetBounds_encloses (fun p hp => ?_) (fun p hp => ?_) h
  · obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.mp hp
    rw [mul_div_assoc]
    exact Interval.mul_encloses hx (LawfulNonlinearBoundOps.encloses.div hq hy hz)
  · obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.mp hp
    rw [← div_mul_eq_mul_div]
    exact Interval.mul_encloses (LawfulNonlinearBoundOps.encloses.div hq hx hz) hy

/-- `mulDivTangentBounds` encloses `Context.mulDivTangent` at `ℝ`, `u y / z + x v / z - w x y / z²`:
each order of the last term encloses `w x y / z²`, so their meet does too, and the outward sum and
difference of the boxes of the three terms enclose their real sum and difference. -/
theorem mulDivTangentBounds_enclosure {b : Fin 6 → Interval α} {x : Fin 6 → ℝ} {out : Interval α}
    (h : mulDivTangentBounds (b 0) (b 1) (b 2) (b 3) (b 4) (b 5) = some out)
    (hx : ∀ j, LawfulBoundOps.Contains (b j) (x j)) :
    LawfulBoundOps.Contains out (Context.mulDivTangent (x 0) (x 1) (x 2) (x 3) (x 4) (x 5)) := by
  have square : ∀ {X Y Z : Interval α} {x' y' z' : ℝ} {p : Interval α},
      ((mulDivBounds X Y (b 2)).bind fun q => mulDivBounds q Z (b 2)) = some p →
      LawfulBoundOps.Contains X x' → LawfulBoundOps.Contains Y y' →
      LawfulBoundOps.Contains Z z' → x' * y' * z' = x 5 * x 0 * x 1 →
      LawfulBoundOps.Contains p (x 5 * x 0 * x 1 / x 2 ^ 2) := by
    intro X Y Z x' y' z' p hp hX hY hZ hXYZ
    obtain ⟨q, hq, hp⟩ := Option.bind_eq_some_iff.mp hp
    have eq := mulDivBounds_enclosure (α := α) hq hX hY (hx 2)
    have ep := mulDivBounds_enclosure (α := α) hp eq hZ (hx 2)
    have e : Algebraic.mulDiv (Algebraic.mulDiv x' y' (x 2)) z' (x 2) =
        x 5 * x 0 * x 1 / x 2 ^ 2 := by
      rw [Context.mulDiv_real, Context.mulDiv_real, ← hXYZ]
      ring
    rwa [e] at ep
  unfold mulDivTangentBounds at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨t₁, h₁, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨t₂, h₂, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨t₃, h₃, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  have e₁ := mulDivBounds_enclosure (α := α) h₁ (hx 3) (hx 1) (hx 2)
  have e₂ := mulDivBounds_enclosure (α := α) h₂ (hx 0) (hx 4) (hx 2)
  have e₃ := meetBounds_encloses (fun p hp => meetBounds_encloses
      (fun p hp => square hp (hx 5) (hx 0) (hx 1) rfl)
      (fun p hp => square hp (hx 5) (hx 1) (hx 0) (by ring)) hp)
    (fun p hp => square hp (hx 0) (hx 1) (hx 5) (by ring)) h₃
  rw [Context.mulDiv_real] at e₁ e₂
  rw [Context.mulDivTangent_real]
  have hd := LawfulBoundOps.addDown_le t₁.lo t₂.lo
  have hu := LawfulBoundOps.le_addUp t₁.hi t₂.hi
  have hd' := LawfulBoundOps.subDown_le (BoundOps.addDown t₁.lo t₂.lo) t₃.hi
  have hu' := LawfulBoundOps.le_subUp (BoundOps.addUp t₁.hi t₂.hi) t₃.lo
  exact ⟨by linarith [e₁.1, e₂.1, e₃.2], by linarith [e₁.2, e₂.2, e₃.1]⟩

/-- The box of `mulDivTangentBox?` encloses `Context.mulDivTangent` at `ℝ` of the values its six
boxes enclose, entry by entry. -/
theorem mulDivTangentBox?_encloses {Ba Bb Bc Bda Bdb Bdc B : FlatBox α} {n : Nat}
    {fa fb fc fda fdb fdc : Nat → ℝ} (ha : RowEncloses Ba n fa) (hb : RowEncloses Bb n fb)
    (hc : RowEncloses Bc n fc) (hda : RowEncloses Bda n fda) (hdb : RowEncloses Bdb n fdb)
    (hdc : RowEncloses Bdc n fdc) (h : mulDivTangentBox? Ba Bb Bc Bda Bdb Bdc = some B) :
    RowEncloses B n fun i =>
      Context.mulDivTangent (fa i) (fb i) (fc i) (fda i) (fdb i) (fdc i) := by
  unfold mulDivTangentBox? at h
  rw [ha.1] at h
  exact pointwiseBox?_encloses (f := ![fa, fb, fc, fda, fdb, fdc])
    (F := fun x => Context.mulDivTangent (x 0) (x 1) (x 2) (x 3) (x 4) (x 5))
    mulDivTangentBounds_enclosure (fun j => by fin_cases j <;> assumption) h

/-- The tangent of `a b / c` at value ports: where six boxes enclose the flat entries of `a`, `b`,
`c`, `da`, `db` and `dc`, the box of `mulDivTangentBox?` encloses the flat entries of
`Tensor.mulDivTangent a b c da db dc`. -/
theorem encloses_mulDivTangent {s : Shape} {a b c da db dc : Tensor ℝ s}
    {Ba Bb Bc Bda Bdb Bdc B : FlatBox α} (ha : Encloses Ba (Graph.flatOfSome ⟨s, a⟩))
    (hb : Encloses Bb (Graph.flatOfSome ⟨s, b⟩)) (hc : Encloses Bc (Graph.flatOfSome ⟨s, c⟩))
    (hda : Encloses Bda (Graph.flatOfSome ⟨s, da⟩))
    (hdb : Encloses Bdb (Graph.flatOfSome ⟨s, db⟩))
    (hdc : Encloses Bdc (Graph.flatOfSome ⟨s, dc⟩))
    (h : mulDivTangentBox? Ba Bb Bc Bda Bdb Bdc = some B) :
    Encloses B (Graph.flatOfSome ⟨s, Tensor.mulDivTangent a b c da db dc⟩) :=
  (mulDivTangentBox?_encloses (n := s.size) ha hb hc hda hdb hdc h).congr fun i =>
    flat_mulDivTangent a b c da db dc i

/-- A box of `batchNormDenominator?` encloses `sqrt (var + epsilon)`. -/
theorem batchNormDenominator?_encloses {mean var gamma beta epsilon : α} {d : Interval α}
    (h : batchNormDenominator? mean var gamma beta epsilon = some d) :
    LawfulBoundOps.Contains d (Real.sqrt (value var + value epsilon)) := by
  simp only [batchNormDenominator?, Option.bind_eq_bind] at h
  obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d', hd', h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d₀, hd₀, hcheck⟩ := Option.bind_eq_some_iff.mp hd'
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hr
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hcheck
  have hd : d₀ = d := by
    split at h
    · exact Option.some.inj h
    · contradiction
  subst hd
  exact LawfulNonlinearBoundOps.encloses.sqrt hd₀
    ⟨LawfulBoundOps.addDown_le _ _, LawfulBoundOps.le_addUp _ _⟩

/-- `batchNormBounds` encloses `(x - mean) / r * gamma + beta` when `I` encloses `x` and `d`
encloses `r`. -/
theorem batchNormBounds_encloses {mean gamma beta : α} {I d : Interval α} {x r : ℝ}
    (hx : LawfulBoundOps.Contains I x) (hr : LawfulBoundOps.Contains d r) {b : Interval α}
    (h : batchNormBounds mean gamma beta d I = some b) :
    LawfulBoundOps.Contains b ((x - value mean) / r * value gamma + value beta) := by
  simp only [batchNormBounds, Option.bind_eq_bind] at h
  obtain ⟨_, -, h₁⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨c, hc, h₂⟩ := Option.bind_eq_some_iff.mp h₁
  obtain ⟨q, hq, h₃⟩ := Option.bind_eq_some_iff.mp h₂
  obtain ⟨p, hp, h₄⟩ := Option.bind_eq_some_iff.mp h₃
  obtain ⟨q₀, hq₀, hqc⟩ := Option.bind_eq_some_iff.mp hq
  clear h h₁ h₂ h₃ hq
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hc
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hqc
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some hp
  obtain rfl := Interval.ofFiniteEndpoints?_eq_of_eq_some h₄
  have hql : value (BoundOps.subDown I.lo mean) ≤ x - value mean :=
    (LawfulBoundOps.subDown_le _ _).trans (sub_le_sub hx.1 le_rfl)
  have hqu : x - value mean ≤ value (BoundOps.subUp I.hi mean) :=
    (sub_le_sub hx.2 le_rfl).trans (LawfulBoundOps.le_subUp _ _)
  have hqq := LawfulNonlinearBoundOps.encloses.div hq₀ ⟨hql, hqu⟩ hr
  have hm := Interval.mul_encloses (bl := gamma) (bu := gamma) hqq ⟨le_rfl, le_rfl⟩
  exact ⟨(LawfulBoundOps.addDown_le _ _).trans (add_le_add hm.1 le_rfl),
    (add_le_add hm.2 le_rfl).trans (LawfulBoundOps.le_addUp _ _)⟩

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.FlatBox
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

end
end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Box
noncomputable section
open TorchLean.Tensor
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- A successful mean transfer divides the enclosed sum by the exact coordinate count. -/
theorem mean?_encloses {x box : FlatBox α}
    {n : Nat} {f g : Nat → ℝ} (hx : RowEncloses x n f) (hg : g 0 = (∑ i : Fin n, f i.val) / n)
    (hbox : CROWN.Box.mean? x = some box) :
    RowEncloses box 1 g := by
  obtain ⟨d, lo, hi⟩ := x
  have hd := hx.1
  change d = n at hd
  subst d
  rw [rowEncloses_iff] at hx
  unfold CROWN.Box.mean? at hbox
  obtain ⟨mean, hmean, hbox⟩ := Option.bind_eq_some_iff.mp hbox
  have hn : 0 < n := by
    by_contra hn
    have hn : n = 0 := Nat.eq_zero_of_not_pos hn
    subst hn
    simp [Interval.mean?] at hmean
  obtain rfl := Option.some.inj hbox
  rw [rowEncloses_iff]
  intro i
  have hi : i = 0 := Subsingleton.elim _ _
  subst hi
  simpa only [LawfulBoundOps.Contains, getScalar_full, Fin.val_zero, hg] using
    Interval.mean?_encloses hn _ (fun i => f i.val) hx hmean

end
end TorchLean.CROWN.Box

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- The layer norm over the last axis of a real matrix, with the real values of the rounded scale,
bias and a nonnegative epsilon, lies within `|gamma| * radius` of the bias, for the radius that
`layerNormAbsBound` gives the row width. -/
theorem layerNorm_abs_sub_le {rows w : Nat} (hw : 0 < w)
    {gamma beta : Tensor α [w]} {epsilon radius : α} (hepsilon : 0 ≤ value epsilon)
    (hradius : NonlinearBoundOps.layerNormAbsBound (α := α) w = some radius)
    (x : Tensor ℝ [rows, w]) (i : Fin rows) (j : Fin w) :
    |Tensor.get2 (Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] (Tensor.map value gamma)
        (Tensor.map value beta) (value epsilon)) i j - value (beta.getScalar j)| ≤
      |value (gamma.getScalar j)| * value radius := by
  have hl := Normalization.get2_layerNorm hw (value epsilon) x
    (Tensor.map value gamma) (Tensor.map value beta) i j
  erw [hl]
  rw [getScalar_map, getScalar_map, add_sub_cancel_right, abs_mul]
  exact (mul_le_mul_of_nonneg_right
    ((Graph.layerNorm_abs_le_sqrt hw x _ hepsilon i j).trans
      (LawfulNonlinearBoundOps.encloses.layerNormAbsBound hradius).2) (abs_nonneg _)).trans_eq
    (mul_comm _ _)

/-- An entry of the layer norm over the last axis of a real matrix, with the real values of the
rounded scale, bias and a nonnegative epsilon, lies in the range `layerNormRange` gives
its column. -/
theorem layerNormRange_encloses {rows w : Nat} (hw : 0 < w) {gamma beta : Tensor α [w]}
    {epsilon : α} {I : Interval α} (hepsilon : 0 ≤ value epsilon) (x : Tensor ℝ [rows, w])
    (i : Fin rows) (j : Fin w)
    (h : layerNormRange w (gamma.getScalar j) (beta.getScalar j) = some I) :
    LawfulBoundOps.Contains I (Tensor.get2 (Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩]
      (Tensor.map value gamma) (Tensor.map value beta) (value epsilon)) i j) := by
  unfold layerNormRange at h
  by_cases hw1 : w ≤ 1
  · rw [ite_eq_left hw1] at h
    obtain rfl : w = 1 := by omega
    cases Option.some.inj h
    have h0 := Fintype.sum_balance (Tensor.get2 x i)
    simp only [Fintype.sum_subsingleton _ j, Fintype.balance_apply] at h0
    have hl := Normalization.get2_layerNorm hw (value epsilon) x
      (Tensor.map value gamma) (Tensor.map value beta) i j
    erw [hl]
    rw [h0, zero_div, zero_mul, zero_add, getScalar_map]
    exact ⟨le_rfl, le_rfl⟩
  · rw [ite_eq_right hw1] at h
    obtain ⟨r, hr, h⟩ := Option.map_eq_some_iff.mp h
    have habs := abs_sub_le_iff.mp
      (layerNorm_abs_sub_le (gamma := gamma) (beta := beta) hw hepsilon hr x i j)
    split_ifs at h with hgb
    · obtain ⟨hg, hb⟩ := Bool.and_eq_true_iff.mp hgb
      rw [LawfulBoundOps.toReal_eq_of_beq hg, LawfulBoundOps.toReal_eq_of_beq hb,
        LawfulBoundOps.toReal_one, LawfulBoundOps.toReal_zero, abs_one, one_mul, sub_zero,
        zero_sub] at habs
      cases h
      refine ⟨(LawfulBoundOps.subDown_le _ _).trans ?_, habs.1⟩
      rw [LawfulBoundOps.toReal_zero]
      linarith [habs.2]
    · cases h
      have hs : |value (gamma.getScalar j)| * value r ≤ value (BoundOps.mulUp
          (Interval.absUpper (gamma.getScalar j) (gamma.getScalar j)) r) := by
        refine (mul_le_mul_of_nonneg_right ?_ ((Real.sqrt_nonneg _).trans
          (LawfulNonlinearBoundOps.encloses.layerNormAbsBound hr).2)).trans
          (LawfulBoundOps.le_mulUp _ _)
        exact Interval.abs_le_absUpper le_rfl le_rfl
      exact ⟨(LawfulBoundOps.subDown_le _ _).trans (by linarith [habs.2]),
        le_trans (by linarith [habs.1]) (LawfulBoundOps.le_addUp _ _)⟩

end
end TorchLean.CROWN.Op.Directed

namespace TorchLean.CROWN.LayerNorm
noncomputable section
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

omit [LawfulNonlinearBoundOps α] in
/-- A successful `row?` has a positive epsilon, read as a real. -/
theorem row?_epsilon_pos
    {n : Nat} {lo hi gamma beta : Tensor α [n]} {epsilon : α} {out : Tensor α [n] × Tensor α [n]}
    (h : LayerNorm.row? lo hi gamma beta epsilon = some out) : 0 < value epsilon := by
  unfold LayerNorm.row? at h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  split at h
  · contradiction
  · rename_i hepsilon
    rw [← LawfulBoundOps.toReal_zero (α := α), ← LawfulBoundOps.lt_iff]
    simpa using hepsilon

end
end TorchLean.CROWN.LayerNorm

namespace TorchLean.CROWN.Op.Directed
open Tensor
open Graph
open CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)
noncomputable section
variable [NonlinearBoundOps α] [LawfulNonlinearBoundOps α]

/-- `layerNormBox?` encloses the layer norm over the last axis of a real matrix, with the
real values of the rounded scale, bias and epsilon, when its input box encloses the matrix. -/
theorem layerNormBox?_encloses {rows w : Nat} {gamma beta : Tensor α [w]}
    {epsilon : α} {Bx B : FlatBox α} {x : Tensor ℝ [rows, w]}
    (hx : Encloses Bx (Graph.flatOfSome ⟨[rows, w], x⟩))
    (h : layerNormBox? rows w gamma beta epsilon Bx = some B) :
    Encloses B (Graph.flatOfSome ⟨[rows, w], Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩]
      (Tensor.map value gamma) (Tensor.map value beta) (value epsilon)⟩) := by
  unfold layerNormBox? at h
  dsimp only at h
  split at h
  · rename_i hd
    simp only [Option.bind_eq_bind] at h
    obtain ⟨bounds, hbounds, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    have hreal : realTensor [rows, w]
        (fun i => getAtOrZero (Graph.flatOfSome ⟨[rows, w], x⟩).tensor [i]) = x := by
      apply Tensor.ext
      intro c
      rw [realTensor_apply]
      exact Tensor.getAtOrZero_reshape_linearize x c
    have hin := tensorEncloses_unflattenVector hd hx
    rw [hreal] at hin
    have hmap (t : Tensor α [w]) :
        Tensor.map value t = Tensor.ofFn fun k => value (t.getScalar k) :=
      Tensor.ext_vector fun k => by rw [getScalar_map, getScalar_ofFn]
    have e : Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] (Tensor.map value gamma)
        (Tensor.map value beta) (value epsilon) = Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩]
          (Tensor.ofFn fun k : Fin w => value (gamma.getScalar k))
          (Tensor.ofFn fun k : Fin w => value (beta.getScalar k)) (value epsilon) :=
      congrArg₂ (fun g b => Tensor.layerNorm x [⟨1, Nat.one_lt_two⟩] g b (value epsilon))
        (hmap gamma) (hmap beta)
    rw [e]
    refine encloses_of_coord rfl fun ⟨i, j, ⟨⟩⟩ => ?_
    have hw : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le _) j.2
    have hbi := Tensor.sequenceFinM_get_of_eq_some hbounds i
    have hrow := LayerNorm.row?_encloses hw _ _ gamma beta epsilon x i
      (fun k => by
        simpa only [Tensor.getScalar_eq_apply,
          Tensor.unstack_apply, Tensor.get2_eq_apply] using hin (i, k, ⟨⟩))
      hbi j
    simp only [Tensor.getAtOrZero_reshape_linearize,
      Tensor.stackLeading_apply, Tensor.ofFn_apply]
    rcases hr : layerNormRange w (gamma.getScalar j) (beta.getScalar j) with _ | I
    · simpa only [Tensor.get2_eq_apply] using hrow
    · have hlu := layerNormRange_encloses hw
        (LayerNorm.row?_epsilon_pos hbi).le x i j hr
      rw [e] at hlu
      simp only [LawfulBoundOps.Contains, Tensor.get2_eq_apply, LawfulBoundOps.toReal_maximum,
        LawfulBoundOps.toReal_minimum] at hrow hlu ⊢
      exact ⟨max_le hrow.1 hlu.1, le_min hrow.2 hlu.2⟩
  · cases h

end

end TorchLean.CROWN.Op.Directed

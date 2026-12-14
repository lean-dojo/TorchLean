/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.CROWN.Op.Backward

/-!
# Soundness of the McCormick product rules and of the CROWN queries on operator graphs

At a lawful scalar, each backward rule of direction `dir` bounds the real contribution of its node
in that direction (`backwardRule_sound`). The products `mul`, `matmul` and `scaledMatmul` bound each
term `a·(x·y)` linearly in one operand when the other's interval is a point. Otherwise a McCormick
plane bounds the term when the coefficient interval has one sign, and the interval product of the
operands bounds it when that interval changes sign (`productTerm_sound`). A ReLU bounds each term
`a·relu(x)` exactly when the box of `x` has one sign, and otherwise by a line below ReLU or the
rounded chord above it when the coefficient interval has one sign, and by `[0, ux]` when it has both
(`reluTerm_sound`). Every other operator falls through to `affineRule_sound`. The planes are the
bounds Shi et al. (2020, arXiv:2002.06622, Sec. 3.3) give for `z = x·y`, and `productTerm_sound`
gets them from `(x - lx)(y - ly) ≥ 0` and `(x - lx)(uy - y) ≥ 0`, each multiplied by the coefficient
or its negation, whichever is nonnegative.

The CROWN queries of `Op.ExecCROWN` are sound at a supplied real point of the graph (`GraphPoint`)
whose every operator node satisfies its real equations (`Equation`, `ProductEquation`), whether or
not the query reaches the node or passes it by a fallback. The point and the equations are premises
here, and `Op.BackwardRun` derives them from a successful run of the graph. The queries are the
objective forms (`objectiveForms_encloses`, `backwardObjective?_encloses`), the affine bounds of a
matrix objective (`affineBounds?_encloses`), the bounds of a node (`nodeBounds?_encloses`) and the
boxes of a graph output (`objectiveBox?_encloses`, `backwardObjectiveBox?_encloses`,
`outputBox_encloses`).
-/

@[expose] public section

open FloatLib.Numerics (Interval)

namespace TorchLean.CROWN.ProductAccumulator
open TorchLean.CROWN.Op
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- An accumulator of product terms bounds `z` in direction `dir` at operand coordinates `x`
(`nx` entries) and `y` (`ny` entries) when its tables and its constant enclose real coefficients
and a real constant whose value at `x` and `y` bounds `z` in that direction. -/
def Bounds {nx ny : Nat} (dir : BoundDirection)
    (acc : PartialCoefficients α nx × PartialCoefficients α ny × Interval α)
    (x y : Nat → ℝ) (z : ℝ) : Prop :=
  ∃ fx fy cr, PartialCoefficients.Encloses acc.1 fx ∧ PartialCoefficients.Encloses acc.2.1 fy ∧
    LawfulBoundOps.Contains acc.2.2 cr ∧
    BoundDirection.Bounds dir (Directed.dot nx fx x + Directed.dot ny fy y + cr) z

/-- Empty tables with a constant interval that holds `cr` bound `cr` in either direction. -/
theorem bounds_full (dir : BoundDirection) (nx ny : Nat) (x y : Nat → ℝ)
    {c : Interval α} {cr : ℝ} (hc : LawfulBoundOps.Contains c cr) :
    ProductAccumulator.Bounds dir (Tensor.full [nx] none, Tensor.full [ny] none, c) x y cr :=
  ⟨_, _, cr, PartialCoefficients.encloses_full nx, PartialCoefficients.encloses_full ny, hc, by
    simp only [Directed.dot, Function.comp_def, zero_dotProduct', zero_add]
    exact BoundDirection.Bounds.refl dir cr⟩

/-- A fold of steps that each add their term `g e` to the bounded value adds the terms' sum. -/
theorem bounds_foldl {β : Type} (dir : BoundDirection) {nx ny : Nat} {x y : Nat → ℝ}
    (step : PartialCoefficients α nx × PartialCoefficients α ny × Interval α → β →
      PartialCoefficients α nx × PartialCoefficients α ny × Interval α) (g : β → ℝ) (l : List β)
    (hstep : ∀ e ∈ l, ∀ acc z, ProductAccumulator.Bounds dir acc x y z →
      ProductAccumulator.Bounds dir (step acc e) x y (z + g e)) :
    ∀ acc z, ProductAccumulator.Bounds dir acc x y z →
      ProductAccumulator.Bounds dir (l.foldl step acc) x y (z + (l.map g).sum) := by
  induction l with
  | nil => intro acc z h; simpa using h
  | cons e l ih =>
    intro acc z h
    have h' := ih (fun e' he' => hstep e' (List.mem_cons_of_mem e he')) _ _
      (hstep e (List.mem_cons_self ..) acc z h)
    simpa only [List.foldl_cons, List.map_cons, List.sum_cons, add_assoc] using h'

end TorchLean.CROWN.ProductAccumulator

namespace TorchLean.CROWN.Op
open Tensor
open Graph
open CROWN.Directed
section Lawful
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The interval `negProduct e f` holds `-(e * f)`, read as reals. -/
theorem negProduct_encloses (e f : α) :
    LawfulBoundOps.Contains (negProduct e f) (-(value e * value f)) := by
  simp only [negProduct]
  constructor
  · linarith [LawfulBoundOps.subDown_le (0 : α) (BoundOps.mulUp e f),
      LawfulBoundOps.le_mulUp e f, LawfulBoundOps.toReal_zero (α := α)]
  · linarith [LawfulBoundOps.le_subUp (0 : α) (BoundOps.mulDown e f),
      LawfulBoundOps.mulDown_le e f, LawfulBoundOps.toReal_zero (α := α)]

/-- Intervals that hold `cr` and `d` add, rounding outward, to an interval that holds `cr + d`. -/
theorem addPair_encloses {c v : Interval α} {cr d : ℝ} (hc : LawfulBoundOps.Contains c cr)
    (hv : LawfulBoundOps.Contains v d) :
    LawfulBoundOps.Contains ⟨BoundOps.addDown c.lo v.lo, BoundOps.addUp c.hi v.hi⟩ (cr + d) :=
  ⟨by linarith [LawfulBoundOps.addDown_le c.lo v.lo, hc.1, hv.1],
    by linarith [LawfulBoundOps.le_addUp c.hi v.hi, hc.2, hv.2]⟩

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.LawfulBoundOps
open TorchLean.Tensor
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A value that is not below zero is nonnegative as a real. -/
theorem toReal_nonneg_of_not_lt {a : α} (h : ¬ a < 0) : 0 ≤ value a := by
  rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h
  exact not_lt.mp h

end TorchLean.CROWN.LawfulBoundOps

namespace TorchLean.CROWN.Op
open Tensor
open Graph
open CROWN.Directed
section Lawful
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- A value that is not above zero is nonpositive as a real. -/
theorem toReal_nonpos_of_not_lt {a : α} (h : ¬ 0 < a) : value a ≤ 0 := by
  rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h
  exact not_lt.mp h

/-- One product term keeps the bound: with its coefficient's interval holding `ar` and the operand
boxes holding `x i` and `y j`, the accumulator after the term bounds `z + ar · x i · y j` in
direction `dir`. -/
theorem productTerm_sound (dir : BoundDirection) {nx ny : Nat}
    {acc : PartialCoefficients α nx × PartialCoefficients α ny × Interval α} {x y : Nat → ℝ}
    {z : ℝ} (h : ProductAccumulator.Bounds dir acc x y z) {a : Interval α} {ar : ℝ}
    (ha : LawfulBoundOps.Contains a ar) (i : Fin nx) (j : Fin ny)
    {lx ux ly uy : α} (hx : value lx ≤ x i ∧ x i ≤ value ux)
    (hy : value ly ≤ y j ∧ y j ≤ value uy) :
    ProductAccumulator.Bounds dir (productTerm dir acc a i j ⟨lx, ux⟩ ⟨ly, uy⟩) x y
      (z + ar * (x i * y j)) := by
  have hi := i.isLt
  have hj := j.isLt
  obtain ⟨cx, cy, c⟩ := acc
  obtain ⟨fx, fy, cr, hfx, hfy, hc, hb⟩ := h
  have hb' := hb.add_right (ar * (x i * y j))
  unfold productTerm
  dsimp only
  split_ifs with h1 h2 h3 h4
  · -- `y` is a point.
    have hyy : y j = value ly := by
      simp only [Bool.not_eq_true', decide_eq_false_iff_not] at h1
      rw [LawfulBoundOps.lt_iff] at h1
      linarith [hy.1, hy.2]
    have hm := Interval.mul_encloses (bl := ly) (bu := ly) ha ⟨le_rfl, le_rfl⟩
    refine ⟨Function.update fx i (fx i + ar * value ly), fy, cr,
        PartialCoefficients.add_encloses hfx i hm, hfy,
      hc, ?_⟩
    convert hb' using 1
    rw [Directed.dot_update_add hi, hyy]
    ring
  · -- `x` is a point.
    have hxx : x i = value lx := by
      simp only [Bool.not_eq_true', decide_eq_false_iff_not] at h2
      rw [LawfulBoundOps.lt_iff] at h2
      linarith [hx.1, hx.2]
    have hm := Interval.mul_encloses (bl := lx) (bu := lx) ha ⟨le_rfl, le_rfl⟩
    refine ⟨fx, Function.update fy j (fy j + ar * value lx), cr, hfx,
        PartialCoefficients.add_encloses hfy j hm,
      hc, ?_⟩
    convert hb' using 1
    rw [Directed.dot_update_add hj, hxx]
    ring
  · -- One sign, the plane through `(lx, ly)`.
    dsimp only
    have hmx := Interval.mul_encloses (bl := ly) (bu := ly) ha ⟨le_rfl, le_rfl⟩
    have hmy := Interval.mul_encloses (bl := lx) (bu := lx) ha ⟨le_rfl, le_rfl⟩
    have hr := negProduct_encloses lx ly
    have hmc := Interval.mul_encloses ha hr
    refine ⟨Function.update fx i (fx i + ar * value ly),
      Function.update fy j (fy j + ar * value lx),
      cr + ar * -(value lx * value ly), PartialCoefficients.add_encloses hfx i hmx,
          PartialCoefficients.add_encloses hfy j hmy,
      addPair_encloses hc hmc, ?_⟩
    rw [Directed.dot_update_add hi, Directed.dot_update_add hj]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
    cases dir
    · simp only [Bool.not_eq_true', decide_eq_false_iff_not] at h4
      have har : 0 ≤ ar := (LawfulBoundOps.toReal_nonneg_of_not_lt h4).trans ha.1
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_nonneg (mul_nonneg har (sub_nonneg.2 hx.1)) (sub_nonneg.2 hy.1)]
    · simp only [Bool.not_not, decide_eq_true_eq] at h4
      have har : ar ≤ 0 := ha.2.trans (toReal_nonpos_of_not_lt (h3.resolve_left (not_not.2 h4)))
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_nonneg (mul_nonneg (neg_nonneg.2 har) (sub_nonneg.2 hx.1))
        (sub_nonneg.2 hy.1)]
  · -- One sign, the plane through `(lx, uy)`.
    dsimp only
    have hmx := Interval.mul_encloses (bl := uy) (bu := uy) ha ⟨le_rfl, le_rfl⟩
    have hmy := Interval.mul_encloses (bl := lx) (bu := lx) ha ⟨le_rfl, le_rfl⟩
    have hr := negProduct_encloses lx uy
    have hmc := Interval.mul_encloses ha hr
    refine ⟨Function.update fx i (fx i + ar * value uy),
      Function.update fy j (fy j + ar * value lx),
      cr + ar * -(value lx * value uy), PartialCoefficients.add_encloses hfx i hmx,
          PartialCoefficients.add_encloses hfy j hmy,
      addPair_encloses hc hmc, ?_⟩
    rw [Directed.dot_update_add hi, Directed.dot_update_add hj]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
    cases dir
    · simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at h4
      have har : ar ≤ 0 := ha.2.trans (toReal_nonpos_of_not_lt (h3.resolve_left (not_not.2 h4)))
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_nonneg (mul_nonneg (neg_nonneg.2 har) (sub_nonneg.2 hx.1))
        (sub_nonneg.2 hy.2)]
    · simp only [Bool.not_not, decide_eq_true_eq] at h4
      have har : 0 ≤ ar := (LawfulBoundOps.toReal_nonneg_of_not_lt h4).trans ha.1
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_nonneg (mul_nonneg har (sub_nonneg.2 hx.1)) (sub_nonneg.2 hy.2)]
  · -- Both signs: the term against the operand boxes.
    have hz := Interval.mul_encloses hx hy
    have hmc := Interval.mul_encloses ha hz
    refine ⟨fx, fy, cr + ar * (x i * y j), hfx, hfy, addPair_encloses hc hmc, ?_⟩
    convert hb' using 1
    ring

/-- One ReLU term keeps the bound: with its coefficient's interval holding `ar` and `x i` in
`[lx, ux]`, the accumulator after the term bounds `z + ar · max (x i) 0` in direction `dir`. The
line below ReLU bounds the term when the coefficient has the sign that asks for a lower bound of
ReLU, the line above (`ReLU.chordUpper_sound`) when it has the other, and `[0, ux]` when its
interval has both signs. -/
theorem reluTerm_sound (dir : BoundDirection) {nx ny : Nat}
    {acc : PartialCoefficients α nx × PartialCoefficients α ny × Interval α} {x y : Nat → ℝ}
    {z : ℝ} (h : ProductAccumulator.Bounds dir acc x y z) {a : Interval α} {ar : ℝ}
    (ha : LawfulBoundOps.Contains a ar) (i : Fin nx) {lx ux : α}
    (hx : value lx ≤ x i ∧ x i ≤ value ux) :
    ProductAccumulator.Bounds dir (reluTerm dir acc a i ⟨lx, ux⟩) x y
      (z + ar * max (x i) 0) := by
  have hi := i.isLt
  obtain ⟨cx, cy, c⟩ := acc
  obtain ⟨fx, fy, cr, hfx, hfy, hc, hb⟩ := h
  -- The term passes `a` to `x i`: `ar * x i` bounds `ar * max (x i) 0`.
  have hpass (hle : BoundDirection.Bounds dir (ar * x i) (ar * max (x i) 0)) :
      ProductAccumulator.Bounds dir (PartialCoefficients.add cx i a, cy, c) x y
        (z + ar * max (x i) 0) := by
    refine ⟨Function.update fx i (fx i + ar), fy, cr, PartialCoefficients.add_encloses hfx i ha,
      hfy, hc, ?_⟩
    rw [Directed.dot_update_add hi]
    have := (hb.add_right (ar * x i)).trans (hle.add_left z)
    convert this using 1
    ring
  -- The term adds nothing: `0` bounds `ar * max (x i) 0`.
  have hkeep (hle : BoundDirection.Bounds dir 0 (ar * max (x i) 0)) :
      ProductAccumulator.Bounds dir (cx, cy, c) x y (z + ar * max (x i) 0) :=
    ⟨fx, fy, cr, hfx, hfy, hc, by
      simpa only [add_zero] using (hb.add_right 0).trans (hle.add_left z)⟩
  unfold reluTerm
  dsimp only
  split_ifs with h1 h2 h3 h4 h5
  · -- `0 ≤ lx`: ReLU is the identity on the interval.
    have hl : 0 ≤ value lx := LawfulBoundOps.toReal_nonneg_of_not_lt (by simpa using h1)
    refine hpass ?_
    rw [max_eq_left (hl.trans hx.1)]
    exact BoundDirection.Bounds.refl dir _
  · -- `ux ≤ 0`: ReLU is zero on the interval.
    have hu : value ux ≤ 0 := toReal_nonpos_of_not_lt (by simpa using h2)
    refine hkeep ?_
    rw [max_eq_right (hx.2.trans hu), mul_zero]
    exact BoundDirection.Bounds.refl dir _
  · -- One sign, the line `relu z ≥ z`.
    refine hpass ?_
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
    cases dir
    · simp only [Bool.not_eq_true', decide_eq_false_iff_not] at h4
      have har : 0 ≤ ar := (LawfulBoundOps.toReal_nonneg_of_not_lt h4).trans ha.1
      exact mul_le_mul_of_nonneg_left (le_max_left _ _) har
    · simp only [Bool.not_not, decide_eq_true_eq] at h4
      have har : ar ≤ 0 := ha.2.trans (toReal_nonpos_of_not_lt (h3.resolve_left (not_not.2 h4)))
      exact mul_le_mul_of_nonpos_left (le_max_left _ _) har
  · -- One sign, the line `relu z ≥ 0`.
    refine hkeep ?_
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
    cases dir
    · simp only [Bool.not_eq_true', decide_eq_false_iff_not] at h4
      have har : 0 ≤ ar := (LawfulBoundOps.toReal_nonneg_of_not_lt h4).trans ha.1
      exact mul_nonneg har (le_max_right _ _)
    · simp only [Bool.not_not, decide_eq_true_eq] at h4
      have har : ar ≤ 0 := ha.2.trans (toReal_nonpos_of_not_lt (h3.resolve_left (not_not.2 h4)))
      exact mul_nonpos_of_nonpos_of_nonneg har (le_max_right _ _)
  · -- One sign, the line above ReLU.
    have hline := ReLU.chordUpper_sound lx ux (ReLU.relaxUpperScalar lx ux).slope hx.1 hx.2
    set r := ReLU.chordUpper lx ux (ReLU.relaxUpperScalar lx ux).slope
    have hms := Interval.mul_encloses (bl := r.slope) (bu := r.slope) ha ⟨le_rfl, le_rfl⟩
    have hmc := Interval.mul_encloses (bl := r.bias) (bu := r.bias) ha ⟨le_rfl, le_rfl⟩
    refine ⟨Function.update fx i (fx i + ar * value r.slope), fy, cr + ar * value r.bias,
      PartialCoefficients.add_encloses hfx i hms, hfy, addPair_encloses hc hmc, ?_⟩
    rw [Directed.dot_update_add hi]
    simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
    cases dir
    · simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at h4
      have har : ar ≤ 0 := ha.2.trans (toReal_nonpos_of_not_lt (h3.resolve_left (not_not.2 h4)))
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_le_mul_of_nonpos_left hline har]
    · simp only [Bool.not_not, decide_eq_true_eq] at h4
      have har : 0 ≤ ar := (LawfulBoundOps.toReal_nonneg_of_not_lt h4).trans ha.1
      simp only [BoundDirection.Bounds] at hb ⊢
      nlinarith [mul_le_mul_of_nonneg_left hline har]
  · -- Both signs: the term against `[0, ux]`.
    have hu : 0 < value ux := by
      simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at h2
      rw [LawfulBoundOps.lt_iff, LawfulBoundOps.toReal_zero] at h2
      exact h2
    have hz : LawfulBoundOps.Contains (⟨0, ux⟩ : Interval α) (max (x i) 0) :=
      ⟨by rw [LawfulBoundOps.toReal_zero]; exact le_max_right _ _, max_le hx.2 hu.le⟩
    have hmc := Interval.mul_encloses ha hz
    refine ⟨fx, fy, cr + ar * max (x i) 0, hfx, hfy, addPair_encloses hc hmc, ?_⟩
    convert hb.add_right (ar * max (x i) 0) using 1
    ring

/-- Applying an accumulator that bounds `w` at the coordinates of nodes `p` and `q` (earlier than
`k`) to a state that represents `z` gives a state whose represented value bounds `z + w`. -/
theorem applyProduct_sound (dir : BoundDirection) {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input k : Nat} {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p q : Nat} (hp : p < k) (hq : q < k) {nx ny : Nat}
    (hnx : nx = dims p) (hny : ny = dims q)
    {acc : PartialCoefficients α nx × PartialCoefficients α ny × Interval α} {w : ℝ}
    (hacc : ProductAccumulator.Bounds dir acc (v p) (v q) w) :
    BoundDirection.SweepInvariant dir dims v input st.coeffs.size k (z + w)
      (applyProduct st p q acc) := by
  subst hnx hny
  obtain ⟨cx, cy, c⟩ := acc
  obtain ⟨fx, fy, cr, hfx, hfy, hc, hb⟩ := hacc
  have hb' : BoundDirection.Bounds dir (z +
      (Directed.dot (dims p) fx (v p) + Directed.dot (dims q) fy (v q) + cr)) (z + w) :=
    hb.add_left z
  refine ⟨_, hb', Or.inr ?_⟩
  unfold applyProduct
  dsimp only
  rcases hB1 : PartialCoefficients.toBox? cx with _ | B1 <;>
    rcases hB2 : PartialCoefficients.toBox? cy with _ | B2 <;> dsimp only
  · rw [PartialCoefficients.dot_eq_zero_of_toBox?_eq_none hfx hB1,
      PartialCoefficients.dot_eq_zero_of_toBox?_eq_none hfy hB2, zero_add, zero_add]
    exact ⟨rfl, represents_addConstant h c.lo c.hi cr hc⟩
  · rw [PartialCoefficients.dot_eq_zero_of_toBox?_eq_none hfx hB1, zero_add]
    refine ⟨State.addCoefficient_size .., ?_⟩
    have h2 := represents_add h q (by omega) (mem_pending_of_lt hq) B2 fy
      (PartialCoefficients.toBox?_encloses hfy hB2)
    simpa only [add_assoc] using represents_addConstant h2 c.lo c.hi cr hc
  · rw [PartialCoefficients.dot_eq_zero_of_toBox?_eq_none hfy hB2, add_zero]
    refine ⟨State.addCoefficient_size .., ?_⟩
    have h1 := represents_add h p (by omega) (mem_pending_of_lt hp) B1 fx
      (PartialCoefficients.toBox?_encloses hfx hB1)
    have := represents_addConstant h1 c.lo c.hi cr hc
    rwa [add_assoc] at this
  · refine ⟨(State.addCoefficient_size ..).trans (State.addCoefficient_size ..), ?_⟩
    have h1 := represents_add h p (by omega) (mem_pending_of_lt hp) B1 fx
      (PartialCoefficients.toBox?_encloses hfx hB1)
    have h2 := represents_add h1 q (by simp; omega) (mem_pending_of_lt hq) B2 fy
      (PartialCoefficients.toBox?_encloses hfy hB2)
    have := represents_addConstant h2 c.lo c.hi cr hc
    simpa only [add_assoc] using this

/-- The real equation of a matrix product node `id` at the layout `D`: each result coordinate is
the sum over the contraction of the products of the operand coordinates the layout pairs. -/
def MatmulEquation (dims : Nat → Nat) (v : Nat → Nat → ℝ) (id p q : Nat)
    (D : IR.MatmulDims) : Prop :=
  ∀ o : Fin (dims id), v id o.val =
    ∑ t : Fin D.inner, v p (D.leftIndex o.val t.val) * v q (D.rightIndex o.val t.val)

/-- From an accumulator that bounds `z`, the product terms of a matrix product at layout `D` bound
`z` plus the sum over result coordinates of the coefficient `ar` times the contraction. Each
coefficient interval must hold its `ar` (a missing coefficient has `ar` zero), every pair the layout
reads must be in range and the boxes must enclose the operands. -/
theorem matmulTerms_sound (dir : BoundDirection) {D : IR.MatmulDims}
    {a : Fin D.outShape.size → Option (Interval α)} {L R : FlatBox α}
    {x y : Nat → ℝ} (ar : Nat → ℝ)
    (ha : ∀ o : Fin D.outShape.size, ∀ ao, a o = some ao →
      LawfulBoundOps.Contains ao (ar o.val))
    (hnone : ∀ o : Fin D.outShape.size, a o = none → ar o.val = 0)
    (hidx : ∀ o : Fin D.outShape.size, ∀ t : Fin D.inner,
      D.leftIndex o t < L.dim ∧ D.rightIndex o t < R.dim)
    (hL : RowEncloses L L.dim x) (hR : RowEncloses R R.dim y)
    {acc : PartialCoefficients α L.dim × PartialCoefficients α R.dim × Interval α} {z : ℝ}
    (hacc : ProductAccumulator.Bounds dir acc x y z) :
    ProductAccumulator.Bounds dir (matmulTerms dir D a L R hidx acc) x y
      (z + ∑ o : Fin D.outShape.size, ar o.val *
        ∑ t : Fin D.inner, x (D.leftIndex o.val t.val) * y (D.rightIndex o.val t.val)) := by
  unfold matmulTerms
  rw [Fin.sum_univ_def]
  refine ProductAccumulator.bounds_foldl dir _ (fun o : Fin D.outShape.size => ar o.val *
    ∑ t : Fin D.inner, x (D.leftIndex o.val t.val) * y (D.rightIndex o.val t.val)) _ ?_ _ _ hacc
  intro o _ acc' z' h'
  dsimp only
  rcases hao : a o with _ | ao
  · dsimp only
    rw [hnone o hao, zero_mul, add_zero]
    exact h'
  · dsimp only
    rw [Finset.mul_sum, Fin.sum_univ_def]
    refine ProductAccumulator.bounds_foldl dir _ (fun t : Fin D.inner => ar o.val *
      (x (D.leftIndex o.val t.val) * y (D.rightIndex o.val t.val))) _ ?_ _ _ h'
    intro t _ acc'' z'' h''
    exact productTerm_sound dir h'' (ha o ao hao) _ _ (hL.2 ⟨_, (hidx o t).1⟩)
      (hR.2 ⟨_, (hidx o t).2⟩)

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.FlatBox
open TorchLean.Tensor
open TorchLean.CROWN.Graph
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- When the boxes enclose the operands and every coordinate the layout reads is in range, the
interval matrix product at layout `D` encloses the contractions. -/
theorem matmul_rowEncloses (D : IR.MatmulDims) {L R : FlatBox α}
    {nx ny : Nat} {x y : Nat → ℝ}
    (hidx : ∀ o : Fin D.outShape.size, ∀ t : Fin D.inner,
      D.leftIndex o t < nx ∧ D.rightIndex o t < ny)
    (hL : RowEncloses L nx x) (hR : RowEncloses R ny y) :
    RowEncloses (FlatBox.matmul D L R) D.outShape.size
      (fun o => ∑ t : Fin D.inner, x (D.leftIndex o t.val) * y (D.rightIndex o t.val)) := by
  refine ⟨rfl, fun o => ?_⟩
  simp only [FlatBox.matmul]
  rw [getAtOrZero_eq_getScalar, getAtOrZero_eq_getScalar, Tensor.getScalar_ofFn,
    Tensor.getScalar_ofFn, show (∑ t : Fin D.inner,
        x (D.leftIndex o.val t.val) * y (D.rightIndex o.val t.val)) =
        ((List.range D.inner).map fun t => x (D.leftIndex o.val t) * y (D.rightIndex o.val t)).sum
      from by rw [Fin.sum_univ_def, ← List.map_coe_finRange_eq_range, List.map_map]; rfl]
  have h := foldl_encloses (List.range D.inner)
    (fun t => (Interval.mul ⟨getAtOrZero L.box.lo [D.leftIndex o.val t],
      getAtOrZero L.box.hi [D.leftIndex o.val t]⟩ ⟨getAtOrZero R.box.lo [D.rightIndex o.val t],
      getAtOrZero R.box.hi [D.rightIndex o.val t]⟩).lo)
    (fun t => (Interval.mul ⟨getAtOrZero L.box.lo [D.leftIndex o.val t],
      getAtOrZero L.box.hi [D.leftIndex o.val t]⟩ ⟨getAtOrZero R.box.lo [D.rightIndex o.val t],
      getAtOrZero R.box.hi [D.rightIndex o.val t]⟩).hi)
    (fun t => x (D.leftIndex o.val t) * y (D.rightIndex o.val t)) 0 0 0
    (by simp [LawfulBoundOps.toReal_zero]) (by simp [LawfulBoundOps.toReal_zero]) ?_
  · -- The directed pair fold of the box is the pair of the directed folds of its endpoints.
    have hp : ∀ (l : List Nat) (p : Nat → Interval α) (acc : Interval α),
        (l.foldl (fun a t => (⟨BoundOps.addDown a.lo (p t).lo, BoundOps.addUp a.hi (p t).hi⟩ :
          Interval α)) acc).lo = l.foldl (fun a t => BoundOps.addDown a (p t).lo) acc.lo ∧
        (l.foldl (fun a t => (⟨BoundOps.addDown a.lo (p t).lo, BoundOps.addUp a.hi (p t).hi⟩ :
          Interval α)) acc).hi = l.foldl (fun a t => BoundOps.addUp a (p t).hi) acc.hi :=
      fun _ _ _ => ⟨Eq.symm (List.foldl_hom Interval.lo fun _ _ => rfl),
        Eq.symm (List.foldl_hom Interval.hi fun _ _ => rfl)⟩
    rw [← (hp _ _ ⟨0, 0⟩).1, ← (hp _ _ ⟨0, 0⟩).2] at h
    simpa only [zero_add] using h
  · intro t ht
    rw [List.mem_range] at ht
    obtain ⟨hi, hj⟩ := hidx o ⟨t, ht⟩
    exact CROWN.Interval.mul_encloses (hL.2 ⟨_, hi⟩) (hR.2 ⟨_, hj⟩)

end TorchLean.CROWN.FlatBox

namespace TorchLean.CROWN.Op
open Tensor
open Graph
open CROWN.Directed
section Lawful
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The real equation of a scaled matrix product node `id` at the layout `D`: each result
coordinate is the contraction of `MatmulEquation` times the scale, the first coordinate of `r`. -/
def ScaledMatmulEquation (dims : Nat → Nat) (v : Nat → Nat → ℝ) (id p q r : Nat)
    (D : IR.MatmulDims) : Prop :=
  ∀ o : Fin (dims id), v id o.val =
    (∑ t : Fin D.inner, v p (D.leftIndex o.val t.val) * v q (D.rightIndex o.val t.val)) * v r 0

/-- The second half of the scaled matrix product rule. Let `F` be an accumulator of the products
`w_o·s` that bounds `w`, where `w_o` are the contractions at layout `D` and `s` is the scale at
`r`. Adding its coefficient of the scale at `r` (when it has one), then the matrix product's terms
at its coefficients of `w`, started from its constant, gives a state whose represented value bounds
`z + w`. -/
theorem scaledMatmul_tail (dir : BoundDirection) {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    {input k : Nat} {st : State α} {z : ℝ} (h : Represents dims v input k st z)
    (hk : k < st.coeffs.size) {p q r : Nat} (hp : p < k) (hq : q < k) (hr : r < k)
    (h1r : dims r = 1) {D : IR.MatmulDims} {L R : FlatBox α}
    (hidx : ∀ o : Fin D.outShape.size, ∀ t : Fin D.inner,
      D.leftIndex o t < L.dim ∧ D.rightIndex o t < R.dim)
    (hL : RowEncloses L L.dim (v p)) (hR : RowEncloses R R.dim (v q)) (hLd : L.dim = dims p)
    (hRd : R.dim = dims q) {N : Nat} (hN : N = D.outShape.size)
    {F : PartialCoefficients α N × PartialCoefficients α 1 × Interval α} {w : ℝ}
    (hF : ProductAccumulator.Bounds dir F (fun o => ∑ t : Fin D.inner,
      v p (D.leftIndex o t.val) * v q (D.rightIndex o t.val)) (v r) w)
    {st₁ : State α}
    (hst₁ : (PartialCoefficients.toBox? F.2.1 = none ∧ st₁ = st) ∨
      ∃ B, PartialCoefficients.toBox? F.2.1 = some B ∧ st₁ = State.addCoefficient st r B) :
    BoundDirection.SweepInvariant dir dims v input st.coeffs.size k (z + w)
      (applyProduct st₁ p q
        (matmulTerms dir D (fun o => F.1.getScalar (o.cast hN.symm)) L R hidx
          (Tensor.full _ none, Tensor.full _ none, F.2.2))) := by
  subst hN
  obtain ⟨fx, fs, cr, hfx, hfs, hc, hb⟩ := hF
  have hst : st₁.coeffs.size = st.coeffs.size ∧
      Represents dims v input k st₁ (z + Directed.dot 1 fs (v r)) := by
    rcases hst₁ with ⟨hB, rfl⟩ | ⟨B, hB, rfl⟩
    · exact ⟨rfl, by
        rw [PartialCoefficients.dot_eq_zero_of_toBox?_eq_none hfs hB, add_zero]; exact h⟩
    · refine ⟨State.addCoefficient_size .., ?_⟩
      have := represents_add h r (by omega) (mem_pending_of_lt hr) B fs
        (h1r ▸ PartialCoefficients.toBox?_encloses hfs hB)
      rwa [h1r] at this
  obtain ⟨hsz, h₁⟩ := hst
  have hacc := matmulTerms_sound dir (D := D) (a := fun o => F.1.getScalar (o.cast rfl)) fx ?_ ?_
    hidx hL hR (ProductAccumulator.bounds_full dir L.dim R.dim (v p) (v q) hc)
  · have hfin := applyProduct_sound dir h₁ (hsz ▸ hk) hp hq hLd hRd hacc
    rw [hsz] at hfin
    refine BoundDirection.SweepInvariant.mono ?_ hfin
    have e : z + Directed.dot 1 fs (v r) + (cr + ∑ o : Fin D.outShape.size, fx o.val *
        ∑ t : Fin D.inner, v p (D.leftIndex o.val t.val) * v q (D.rightIndex o.val t.val)) =
        z + (Directed.dot D.outShape.size fx (fun o => ∑ t : Fin D.inner,
          v p (D.leftIndex o t.val) * v q (D.rightIndex o t.val)) + Directed.dot 1 fs (v r) + cr) :=
            by
      simp only [Directed.dot, dotProduct, Function.comp_apply]
      ring
    rw [e]
    exact hb.add_left z
  · intro o ao hao
    have := hfx o
    simp only [Fin.cast_eq_self] at hao
    rw [PartialCoefficients.lower, PartialCoefficients.upper, hao] at this
    exact this
  · intro o hao
    simp only [Fin.cast_eq_self] at hao
    exact hfx.eq_zero hao

/-- The real equations the product and ReLU rules use at operator node `id`: an entrywise product
of two references multiplies them entry by entry, a matrix product is `MatmulEquation` and a scaled
matrix product `ScaledMatmulEquation` at its layout, and a ReLU of one reference has its width and
takes `max · 0` entry by entry. Every other operator needs none. -/
def ProductEquation (dims : Nat → Nat) (v : Nat → Nat → ℝ) (id : Nat) :
    IR.Operator → List IR.Ref → Prop
  | ⟨_, _, .mul⟩, [r₁, r₂] => BinaryEquation dims v id r₁.node r₂.node (· * ·)
  | ⟨_, _, .relu⟩, [r] =>
      dims r.node = dims id ∧ ∀ i : Fin (dims id), v id i.val = max (v r.node i.val) 0
  | ⟨_, _, .matmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv rv
      _ _ _ _⟩, [r₁, r₂] =>
      MatmulEquation dims v id r₁.node r₂.node (matmulLayout lv rv bA bB b m n p)
  | ⟨_, _, .scaledMatmul (batchA := bA) (batchB := bB) (batch := b) (m := m) (n := n) (p := p) lv
      rv _ _ _ _⟩, [r₁, r₂, r₃] =>
      ScaledMatmulEquation dims v id r₁.node r₂.node r₃.node (matmulLayout lv rv bA bB b m n p)
  | _, _ => True

/-- The backward rules of direction `dir` are sound at operator node `k` when its real equations
hold: the entrywise, matrix and scaled matrix products by their McCormick terms, ReLU by its lines
(`reluTerm_sound`), every other operator by the shared rules (`affineRule_sound`). -/
theorem backwardRule_sound [Op.Capabilities α] (dir : BoundDirection)
    {G : IR.Graph} {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v) {input k : Nat}
    (heq : ∀ o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList) :
    RuleSound dir G (backwardRule dir G P ibp) dims v input k := by
  intro o refs hnode hall st z aY a hk h ha
  have hd := affineRule_sound dir hG (input := input) heq o refs hnode hall st z aY a hk h ha
  obtain ⟨hlt, -⟩ := Array.getElem?_eq_some_iff.mp hnode
  have hpar : ∀ r ∈ refs.toList, r.node < k := fun r hr =>
    hG.topo k hlt o refs hnode r (Array.mem_toList_iff.mp hr)
  have hpe := hprod o refs hnode
  generalize refs.toList = l at hpar hpe hd
  obtain ⟨ins, outs, op⟩ := o
  cases op <;> (try cases ‹Op.Element›) <;> (try cases ‹Op.NumericElement›)
  case mul s =>
    rcases l with _ | ⟨r₁, _ | ⟨r₂, _ | ⟨r₃, l⟩⟩⟩
    all_goals try exact hd
    have hp := hpar r₁ (by simp)
    have hq := hpar r₂ (by simp)
    unfold backwardRule
    dsimp only
    split
    · next X Y hX hY =>
      have hXe := box?_encloses hG hX
      have hYe := box?_encloses hG hY
      split
      · next hdim =>
        obtain ⟨hdk, hdx, hdy⟩ := hdim
        have hak : aY.dim = dims k := ha.1
        refine BoundDirection.SweepInvariant.mono ?_ (applyProduct_sound dir h hk hp hq hXe.1 hYe.1
          (ProductAccumulator.bounds_foldl dir _
            (fun i : Fin aY.dim => a i * (v r₁.node i * v r₂.node i)) _ ?_ _ _
            (ProductAccumulator.bounds_full dir _ _ _ _ (cr := 0) ⟨?_, ?_⟩)))
        · rw [zero_add, ← Fin.sum_univ_def, hak]
          have : (∑ i : Fin (dims k), a i.val * (v r₁.node i.val * v r₂.node i.val)) =
              Directed.dot (dims k) a (v k) := by
            simp only [Directed.dot, dotProduct, Function.comp_apply]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [hpe.2.2 i]
          rw [this]
          exact BoundDirection.Bounds.refl dir _
        · intro i _ acc z' hacc
          have hiX : i.val < X.dim := by rw [hdx, ← hdk]; exact i.isLt
          have hiY : i.val < Y.dim := by rw [hdy, ← hdk]; exact i.isLt
          exact productTerm_sound dir hacc (ha.2 ⟨i, hak ▸ i.isLt⟩) _ _
            (hXe.2 ⟨i, hXe.1 ▸ hiX⟩) (hYe.2 ⟨i, hYe.1 ▸ hiY⟩)
        · simp [LawfulBoundOps.toReal_zero]
        · simp [LawfulBoundOps.toReal_zero]
      · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
    · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
  case matmul bA bB b m n p lv rv hl hr hA hB order =>
    cases order <;> rcases l with _ | ⟨r₁, _ | ⟨r₂, _ | ⟨r₃, l⟩⟩⟩
    all_goals try exact hd
    have hp := hpar r₁ (by simp)
    have hq := hpar r₂ (by simp)
    unfold backwardRule
    dsimp only
    split
    · next L R hL hR =>
      have hLe := box?_encloses hG hL
      have hRe := box?_encloses hG hR
      split
      · next hdim =>
        obtain ⟨hdk, hdl, hdr⟩ := hdim
        have hak : aY.dim = dims k := ha.1
        refine BoundDirection.SweepInvariant.mono ?_ (applyProduct_sound dir h hk hp hq hLe.1 hRe.1
          (matmulTerms_sound dir a ?_ ?_ (matmulLayout_index_lt hl hr hA hB hdl hdr)
            (by rw [hLe.1]; exact hLe) (by rw [hRe.1]; exact hRe)
            (ProductAccumulator.bounds_full dir _ _ _ _ (cr := 0) ⟨?_, ?_⟩)))
        · rw [zero_add]
          have hN : (matmulLayout lv rv bA bB b m n p).outShape.size = dims k := hdk.symm.trans hak
          rw [hN]
          simp only [Directed.dot, dotProduct, Function.comp_apply]
          have hpe' : MatmulEquation dims v k r₁.node r₂.node
              (matmulLayout lv rv bA bB b m n p) := hpe
          simp only [MatmulEquation] at hpe'
          simp only [← hpe']
          exact BoundDirection.Bounds.refl dir _
        · intro o ao hao
          cases hao
          exact ha.2 ⟨o.val, by rw [← hak, hdk]; exact o.isLt⟩
        · intro o hao
          simp at hao
        · simp [LawfulBoundOps.toReal_zero]
        · simp [LawfulBoundOps.toReal_zero]
      · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
    · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
  case scaledMatmul bA bB b m n p lv rv hl hr hA hB order =>
    cases order <;> rcases l with _ | ⟨r₁, _ | ⟨r₂, _ | ⟨r₃, _ | ⟨r₄, l⟩⟩⟩⟩
    all_goals try exact hd
    have hp := hpar r₁ (by simp)
    have hq := hpar r₂ (by simp)
    have hs := hpar r₃ (by simp)
    unfold backwardRule
    dsimp only
    split
    · next L R S hL hR hS =>
      have hLe := box?_encloses hG hL
      have hRe := box?_encloses hG hR
      have hSe := box?_encloses hG hS
      split
      · next hdim =>
        obtain ⟨hdk, hdl, hdr, hds⟩ := hdim
        have hak : aY.dim = dims k := ha.1
        have h1r : dims r₃.node = 1 := hSe.1.symm.trans hds
        have hidx := matmulLayout_index_lt hl hr hA hB hdl hdr
        have hL' : RowEncloses L L.dim (v r₁.node) := by rw [hLe.1]; exact hLe
        have hR' : RowEncloses R R.dim (v r₂.node) := by rw [hRe.1]; exact hRe
        have hW := CROWN.FlatBox.matmul_rowEncloses _ hidx hL' hR'
        have hpe' : ScaledMatmulEquation dims v k r₁.node r₂.node r₃.node
            (matmulLayout lv rv bA bB b m n p) := hpe
        simp only [ScaledMatmulEquation] at hpe'
        split
        rotate_left
        all_goals
          refine BoundDirection.SweepInvariant.mono ?_
              (scaledMatmul_tail dir h hk hp hq hs h1r hidx hL' hR' hLe.1
            hRe.1 hdk (ProductAccumulator.bounds_foldl dir _ (fun o : Fin aY.dim => a o *
              ((∑ t : Fin (matmulLayout lv rv bA bB b m n p).inner,
                v r₁.node ((matmulLayout lv rv bA bB b m n p).leftIndex o t.val) *
                v r₂.node ((matmulLayout lv rv bA bB b m n p).rightIndex o t.val)) *
                  v r₃.node 0)) _ ?_ _ _
              (ProductAccumulator.bounds_full dir _ _ _ _ (cr := 0) ⟨?_, ?_⟩)) ?_)
          · rw [zero_add, ← Fin.sum_univ_def]
            have : (∑ i : Fin aY.dim, a i.val *
                ((∑ t : Fin (matmulLayout lv rv bA bB b m n p).inner,
                  v r₁.node ((matmulLayout lv rv bA bB b m n p).leftIndex i.val t.val) *
                  v r₂.node ((matmulLayout lv rv bA bB b m n p).rightIndex i.val t.val)) *
                    v r₃.node 0)) = Directed.dot (dims k) a (v k) := by
              rw [hak]
              simp only [Directed.dot, dotProduct, Function.comp_apply]
              refine Finset.sum_congr rfl fun o _ => ?_
              rw [hpe' o]
            rw [this]
            exact BoundDirection.Bounds.refl dir _
          · intro o _ acc' z' h'
            exact productTerm_sound dir h' (ha.2 ⟨o, hak ▸ o.isLt⟩) o 0
              (hW.2 ⟨o, hdk ▸ o.isLt⟩) (hSe.2 ⟨0, h1r ▸ Nat.zero_lt_one⟩)
          · simp [LawfulBoundOps.toReal_zero]
          · simp [LawfulBoundOps.toReal_zero]
        · next hB => exact Or.inl ⟨hB, rfl⟩
        · next B hB => exact Or.inr ⟨B, hB, rfl⟩
      · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
    · exact BoundDirection.SweepInvariant.of_eq (Or.inl rfl)
  case relu s =>
    rcases l with _ | ⟨r₁, _ | ⟨r₂, l⟩⟩
    all_goals try exact hd
    have hp := hpar r₁ (by simp)
    have hpe' : dims r₁.node = dims k ∧
        ∀ i : Fin (dims k), v k i.val = max (v r₁.node i.val) 0 := hpe
    unfold backwardRule
    dsimp only
    split
    · next X hX =>
      have hXe := box?_encloses hG hX
      split
      · next hdim =>
        have hak : aY.dim = dims k := ha.1
        refine BoundDirection.SweepInvariant.mono ?_ (applyProduct_sound dir h hk hp hp hXe.1
          hXe.1 (ProductAccumulator.bounds_foldl dir _
            (fun i : Fin aY.dim => a i * max (v r₁.node i) 0) _ ?_ _ _
            (ProductAccumulator.bounds_full dir _ _ _ _ (cr := 0) ⟨?_, ?_⟩)))
        · rw [zero_add, ← Fin.sum_univ_def, hak]
          have : (∑ i : Fin (dims k), a i.val * max (v r₁.node i.val) 0) =
              Directed.dot (dims k) a (v k) := by
            simp only [Directed.dot, dotProduct, Function.comp_apply]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [hpe'.2 i]
          rw [this]
          exact BoundDirection.Bounds.refl dir _
        · intro i _ acc z' hacc
          have hiX : i.val < X.dim := hdim ▸ i.isLt
          exact reluTerm_sound dir hacc (ha.2 ⟨i, hak ▸ i.isLt⟩) _ (hXe.2 ⟨i, hXe.1 ▸ hiX⟩)
        · simp [LawfulBoundOps.toReal_zero]
        · simp [LawfulBoundOps.toReal_zero]
      · exact hd
    · exact hd
  all_goals exact hd

omit [LawfulBoundOps α] in
/-- The tighter of two forms is one of them. -/
theorem tighterForm_eq_or (dir : BoundDirection)
    (xB? : Option (FlatBox α)) {n : Nat} (a b : Linear α n 1) :
    tighterForm dir xB? a b = a ∨ tighterForm dir xB? a b = b := by
  unfold tighterForm
  split
  · split_ifs <;> simp
  · exact Or.inl rfl

/-- The forms of `objectiveForms` bound the objective `obj · v out` at a real point of the
graph whose operator nodes satisfy their real equations, for any input box: the lower form from
below and the upper form from above, when there is one. -/
theorem objectiveForms_encloses [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    {out : Nat} {obj : FlatTensor α} (hobj : obj.shape = dims out) (xB? : Option (FlatBox α)) :
    (∀ l, (objectiveForms G P ctx ibp out obj xB?).1 = some l →
      affineValue l (fun i => v ctx.inputId i.val) ≤ objectiveValue dims v out obj) ∧
    (∀ u, (objectiveForms G P ctx ibp out obj xB?).2 = some u →
      objectiveValue dims v out obj ≤ affineValue u (fun i => v ctx.inputId i.val)) := by
  have hs : ∀ dir l u, sweep (directedStep G P ibp ctx) G ctx ibp out obj = some (l, u) →
      BoundDirection.Bounds dir
          (affineValue (BoundDirection.selectForm dir l u) (fun i => v ctx.inputId i.val))
        (objectiveValue dims v out obj) := by
    intro dir _ _ hsw
    have h := directedSweep_encloses hG heq hobj hsw
    cases dir
    exacts [h.1, h.2]
  have hb : ∀ dir l u, sweep (backwardStep dir G P ibp ctx) G ctx ibp out obj = some (l, u) →
      BoundDirection.Bounds dir
          (affineValue (BoundDirection.selectForm dir l u) (fun i => v ctx.inputId i.val))
        (objectiveValue dims v out obj) :=
    fun dir _ _ hsw => sweep_bound dir hG
      (fun k _ => backwardRule_sound dir hG (heq k) (hprod k)) hobj hsw
  have hform : ∀ dir f, objectiveForm dir G P ctx ibp out obj xB?
      (sweep (directedStep G P ibp ctx) G ctx ibp out obj) = some f →
      BoundDirection.Bounds dir (affineValue f (fun i => v ctx.inputId i.val))
        (objectiveValue dims v out obj) := by
    intro dir f h
    unfold objectiveForm at h
    generalize hd : sweep (backwardStep dir G P ibp ctx) G ctx ibp out obj = SD at h
    generalize hsh : sweep (directedStep G P ibp ctx) G ctx ibp out obj = SS at h
    rcases SD with _ | ⟨l₁, u₁⟩ <;> rcases SS with _ | ⟨l₂, u₂⟩ <;>
      simp only [Option.map_some, Option.map_none, Option.some.injEq, reduceCtorEq] at h
    · subst h
      exact hs dir _ _ hsh
    · subst h
      exact hb dir _ _ hd
    · subst h
      rcases tighterForm_eq_or dir xB? (BoundDirection.selectForm dir l₁ u₁)
          (BoundDirection.selectForm dir l₂ u₂) with e | e <;>
        rw [e]
      · exact hb dir _ _ hd
      · exact hs dir _ _ hsh
  exact ⟨hform .lower, hform .upper⟩

/-- The lower and upper forms of `backwardObjective?` bound the objective `obj · v out` at a real
point of the graph whose operator nodes satisfy their real equations (`objectiveForms_encloses` on
the input's box). -/
theorem backwardObjective?_encloses [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    {out : Nat} {obj : FlatTensor α} (hobj : obj.shape = dims out)
    {lower upper : Linear α ctx.inputDim 1}
    (h : backwardObjective? G P ctx ibp out obj = some (lower, upper)) :
    affineValue lower (fun i => v ctx.inputId i.val) ≤ objectiveValue dims v out obj ∧
      objectiveValue dims v out obj ≤ affineValue upper (fun i => v ctx.inputId i.val) := by
  have hf := objectiveForms_encloses hG heq hprod hobj (ibp[ctx.inputId]?).join
  unfold backwardObjective? at h
  split at h
  · rename_i l u he
    obtain ⟨rfl, rfl⟩ : l = lower ∧ u = upper := by simpa using h
    rw [he] at hf
    exact ⟨hf.1 _ rfl, hf.2 _ rfl⟩
  · cases h

/-- The rows of `affineBounds?` enclose the rows of `C · v out` at a real point of the graph whose
operator nodes satisfy their real equations, when `outputSize?` gives the width of node `out`: row
`r` bounds `∑ j, C r j * v out j`. -/
theorem affineBounds?_encloses [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    {out : Nat} (hdim : IR.Graph.outputSize? G out = some (dims out)) {k n : Nat}
    (C : Tensor α [k, n])
    {bounds : FlatAffineBounds α} (h : affineBounds? G P ctx ibp out C = some bounds) :
    bounds.inDim = ctx.inputDim ∧ bounds.outDim = k ∧ n = dims out ∧
      AffineRowsEnclose bounds (v ctx.inputId)
        (fun r => Directed.dot n (fun j => value (getAtOrZero C [r, j])) (v out)) := by
  by_cases hn : n = dims out
  · subst hn
    unfold affineBounds? at h
    simp only [hdim, Option.bind_eq_bind, Option.bind_some, guard, ↓reduceIte,
      Option.pure_def] at h
    obtain ⟨rows, hrows, hb⟩ := Option.bind_eq_some_iff.mp h
    cases hb
    refine ⟨rfl, rfl, rfl, fun r => ?_⟩
    have hs := backwardObjective?_encloses hG heq hprod rfl
      (Tensor.sequenceFinM_get_of_eq_some hrows r)
    simpa [objectiveValue, Directed.dot, dotProduct, affineValue,
      Tensor.getAtOrZero_eq_getScalar,
      Tensor.getAtOrZero_eq_get2, Tensor.get2, Tensor.item, Tensor.unstack_apply] using hs
  · unfold affineBounds? at h
    simp [hdim, guard, hn] at h

/-- The rows of `nodeBounds?` enclose the coordinates of node `out` at a real point of the graph
whose operator nodes satisfy their real equations, when `outputSize?` gives the node's width: the
rows of the identity objective, or the constant rows of the node's box when a sweep fails. -/
theorem nodeBounds?_encloses [Op.Capabilities α] {G : IR.Graph}
    {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {ctx : AffineContext}
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    {out : Nat} (hdim : IR.Graph.outputSize? G out = some (dims out)) {bounds : FlatAffineBounds α}
    (h : nodeBounds? G P ctx ibp out = some bounds) :
    bounds.inDim = ctx.inputDim ∧ bounds.outDim = dims out ∧
      AffineRowsEnclose bounds (v ctx.inputId) (v out) := by
  unfold nodeBounds? at h
  simp only [hdim, Option.bind_eq_bind, Option.bind_some] at h
  split at h
  · rename_i bounds' hb
    cases h
    unfold affineBounds? at hb
    simp only [hdim, Option.bind_eq_bind, Option.bind_some, guard, ↓reduceIte,
      Option.pure_def] at hb
    obtain ⟨rows, hrows, hb⟩ := Option.bind_eq_some_iff.mp hb
    cases hb
    refine ⟨rfl, rfl, fun i => ?_⟩
    have hs := backwardObjective?_encloses hG heq hprod rfl
      (Tensor.sequenceFinM_get_of_eq_some hrows i)
    simpa [objectiveValue, Directed.dot, dotProduct, affineValue,
      Tensor.getAtOrZero_eq_getScalar,
      apply_ite, apply_dite, LawfulBoundOps.toReal_zero (α := α),
      LawfulBoundOps.toReal_one (α := α), Tensor.eye, Fin.val_inj] using hs
  · obtain ⟨B, hB, hb⟩ := Option.bind_eq_some_iff.mp h
    cases hb
    have hy := hG.ibp_encloses out B hB
    exact ⟨rfl, hy.1, CROWN.FlatAffineBounds.const_encloses ctx.inputDim B (v ctx.inputId) (v out)
      (by simpa only [hy.1] using hy)⟩

/-- The box of `objectiveBox?` at graph output `i` over the table `ibp` encloses the objective
`obj · v out` of its node `out` at a real point of the graph whose operator nodes satisfy their real
equations, when the boxes of `ibp` enclose the point and the box `xB` encloses its input. -/
theorem objectiveBox?_encloses [Op.Capabilities α]
    {G : IR.Graph} {P : IR.Payload α} {ibp : Array (Option (FlatBox α))} {xB : FlatBox α}
    {i out : Nat} {ctx : AffineContext} (hctx : outputContext G xB i = .ok (out, ctx))
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P ibp ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    (hx : RowEncloses xB ctx.inputDim (v ctx.inputId)) {obj : FlatTensor α}
    (hobj : obj.shape = dims out) {result : FlatBox α}
    (h : objectiveBox? G P ibp xB obj i = .ok result) :
    RowEncloses result 1 (fun _ => objectiveValue dims v out obj) := by
  have hf := objectiveForms_encloses hG heq hprod hobj (some xB)
  have hbox : ∀ B, ibp[out]! = some B → RowEncloses B obj.shape (v out) := by
    intro B hB
    rw [hobj]
    by_cases hlt : out < ibp.size
    · rw [getElem!_pos ibp out hlt] at hB
      exact hG.ibp_encloses out B (by rw [getElem?_pos ibp out hlt, hB]; rfl)
    · rw [getElem!_neg ibp out hlt] at hB
      cases hB
  have hL : ∀ l, ((objectiveForms G P ctx ibp out obj (some xB)).1 <|>
      outputBoxBound .lower ibp out ctx.inputDim obj) = some l →
      affineValue l (fun i => v ctx.inputId i.val) ≤ objectiveValue dims v out obj := by
    intro l hl
    cases hF : (objectiveForms G P ctx ibp out obj (some xB)).1 with
    | some l' =>
      rw [hF] at hl
      cases hl
      exact hf.1 _ hF
    | none =>
      rw [hF] at hl
      have := outputBoxBound_encloses .lower ibp out ctx.inputDim obj (v out) hbox
        hl (fun i => v ctx.inputId i.val)
      simpa only [BoundDirection.Bounds, objectiveValue, ← hobj] using this
  have hU : ∀ u, ((objectiveForms G P ctx ibp out obj (some xB)).2 <|>
      outputBoxBound .upper ibp out ctx.inputDim obj) = some u →
      objectiveValue dims v out obj ≤ affineValue u (fun i => v ctx.inputId i.val) := by
    intro u hu
    cases hF : (objectiveForms G P ctx ibp out obj (some xB)).2 with
    | some u' =>
      rw [hF] at hu
      cases hu
      exact hf.2 _ hF
    | none =>
      rw [hF] at hu
      have := outputBoxBound_encloses .upper ibp out ctx.inputDim obj (v out) hbox
        hu (fun i => v ctx.inputId i.val)
      simpa only [BoundDirection.Bounds, objectiveValue, ← hobj] using this
  unfold objectiveBox? at h
  rw [hctx] at h
  simp only [bind, Except.bind] at h
  split at h
  · rename_i lower upper hlo hhi
    split at h
    · cases h
    · rename_i B hB
      split at h
      · rename_i I hI
        split at h
        · rename_i l u hl hu
          split at h
          · rename_i C hC
            simp only [pure, Except.pure, Except.ok.injEq] at h
            subst h
            have hz : RowEncloses B 1 (fun _ => objectiveValue dims v out obj) :=
              AffineBounds.evalObjective_encloses _ xB ctx.inputDim (v ctx.inputId) _ hx
                (scalarBounds_enclose ⟨hL _ hlo, hU _ hhi⟩) hB
            have hc : RowEncloses I obj.shape (v out) := by
              rw [hobj]
              exact hG.ibp_encloses out I hI
            have hcl := consumeBox_encloses .lower obj I (v out) hc hl
            have hcu := consumeBox_encloses .upper obj I (v out) hc hu
            refine FlatBox.meet_encloses hz ⟨rfl, fun j => ?_⟩ hC
            rw [objectiveValue, ← hobj]
            simpa only [BoundDirection.Bounds, Tensor.getAtOrZero_eq_getScalar,
              Tensor.getScalar_full] using
              And.intro hcl hcu
          all_goals cases h
        · cases h
      · cases h
  · split at h
    · cases h
    · rename_i heq'
      cases heq'

/-- The box of `backwardObjectiveBox?` at graph output `i` over the table `T` encloses the objective
`obj · v out` of its node `out` at a real point of the graph whose operator nodes satisfy their real
equations, when the boxes of `T` enclose the point and the box `xB` encloses its input
(`objectiveBox?_encloses`). -/
theorem backwardObjectiveBox?_encloses [Op.Capabilities α] [NonlinearBoundOps α]
    {G : IR.Graph} {P : IR.Payload α} {xB : FlatBox α} {T : IntervalTable G P xB}
    {i out : Nat} {ctx : AffineContext} (hctx : outputContext G xB i = .ok (out, ctx))
    {dims : Nat → Nat} {v : Nat → Nat → ℝ} (hG : GraphPoint G P T.boxes ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    (hx : RowEncloses xB ctx.inputDim (v ctx.inputId)) {obj : FlatTensor α}
    (hobj : obj.shape = dims out) {result : FlatBox α}
    (h : backwardObjectiveBox? T obj i = .ok result) :
    RowEncloses result 1 (fun _ => objectiveValue dims v out obj) :=
  objectiveBox?_encloses hctx hG heq hprod hx hobj h

end Lawful
end TorchLean.CROWN.Op

namespace TorchLean.CROWN.BoundRun
open TorchLean.CROWN.Op
open TorchLean.CROWN.Directed
variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]
local notation "value" => LawfulBoundOps.toReal (α := α)

/-- The CROWN box of graph output `i` encloses the coordinates of its node `out` at a real point of
the graph whose operator nodes satisfy their real equations, when the interval boxes of the run
enclose the point, the box `xB` encloses its input and `outputSize?` gives the node's width. -/
theorem outputBox_encloses [Op.Capabilities α] [NonlinearBoundOps α]
    {G : IR.Graph} {P : IR.Payload α} {xB : FlatBox α} {i out : Nat} {ctx : AffineContext}
    (hctx : outputContext G xB i = .ok (out, ctx)) {dims : Nat → Nat} {v : Nat → Nat → ℝ}
    (hG : GraphPoint G P (runIBP G P (inputSeeds G [xB])) ctx dims v)
    (heq : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      Equation G P dims v k o refs.toList)
    (hprod : ∀ k o refs, G.nodes[k]? = some (.op o refs) →
      ProductEquation dims v k o refs.toList)
    (hdim : IR.Graph.outputSize? G out = some (dims out))
    (hx : RowEncloses xB ctx.inputDim (v ctx.inputId))
    {result : FlatBox α} (h : outputBoxCROWN? G P xB i = .ok result) :
    RowEncloses result (dims out) (v out) := by
  unfold outputBoxCROWN? at h
  rw [hctx] at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · rename_i B hB
    unfold AffineBounds.evalOutputAt at hB
    simp only [bind, Except.bind, Array.set!_eq_setIfInBounds,
      Array.getElem?_setIfInBounds_self, Array.size_replicate] at hB
    by_cases hlt : out < G.nodes.size
    · simp only [hlt, ↓reduceIte] at hB
      generalize hNB : nodeBounds? G P ctx (runIBP G P (inputSeeds G [xB])) out = NB at hB
      rcases NB with _ | bounds
      · simp only [throw, throwThe, MonadExceptOf.throw, reduceCtorEq] at hB
      · simp only [pure, Except.pure] at hB
        obtain ⟨hin, hout, hrows⟩ := nodeBounds?_encloses hG heq hprod hdim hNB
        rw [dite_eq_left hin, dite_eq_left hx.1] at hB
        obtain rfl := Except.ok.inj hB
        have hE := FlatAffineBounds.evalOnFlatBox_encloses bounds xB (v ctx.inputId) (v out)
          (by rw [hin]; exact hx) hrows
        rw [← hout]
        exact meetWith_encloses h hE fun I hI => by rw [hout]; exact hG.ibp_encloses out I hI
    · simp only [hlt, ↓reduceIte, throw, throwThe, MonadExceptOf.throw, reduceCtorEq] at hB

end TorchLean.CROWN.BoundRun

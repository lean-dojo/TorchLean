/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import FloatLib.Numerics.Enclosure.Interval.Bounds
public import FloatLib.Floats.Interval.Rounders
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Verify.CROWN.FlatBox.Transfer
public import TorchLean.Tensor.NF

/-!
# Interval arithmetic lemmas

Scalar facts shared by the CROWN soundness proofs: monotonicity of `tanh`, the enclosure law for the
four-corner product `Interval.mul`, and the exact real instance of `LawfulNonlinearBoundOps`.

`BoundOps.outward` and its lawful and nonlinear companions build the instances on rounded reals
`NF β fexp rnd` from the real ones. Each endpoint is the exact real result, rounded down (lower) or
up (upper) by a `FloatLib.Floats.Interval.Rounder`, so the real laws carry over when `1` is on the
grid.
-/

@[expose] public section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq


namespace TorchLean.CROWN

/-! ### Monotone nonlinear functions -/

/-- The derivative of `Real.tanh` at `x` is `1 / (Real.cosh x) ^ 2`. -/
theorem hasDerivAt_tanh (x : ℝ) :
    HasDerivAt Real.tanh (1 / (Real.cosh x) ^ 2) x := by
  convert (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
    using 1
  · funext y
    exact Real.tanh_eq_sinh_div_cosh y
  · simp only [← pow_two, Real.cosh_sq_sub_sinh_sq]

end TorchLean.CROWN

namespace TorchLean.Activation
open TorchLean.CROWN

/-- `Real.tanh` is strictly monotone. -/
theorem tanh_strictMono : StrictMono Real.tanh := by
  refine strictMono_of_deriv_pos fun x ↦ ?_
  rw [(hasDerivAt_tanh x).deriv]
  exact one_div_pos.mpr (sq_pos_of_pos (Real.cosh_pos x))

end TorchLean.Activation

namespace TorchLean.CROWN

/-- `Real.tanh` is monotone. -/
theorem tanh_monotone : Monotone Real.tanh :=
  Activation.tanh_strictMono.monotone

/-- A scalar square lies below the larger square of any enclosing interval's endpoints. -/
theorem square_le_max {lo x hi : ℝ} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    x * x ≤ max (lo * lo) (hi * hi) := by
  by_cases hx : 0 ≤ x
  · exact (mul_self_le_mul_self hx hhi).trans (le_max_right _ _)
  · have hx' : 0 ≤ -x := neg_nonneg.mpr (le_of_not_ge hx)
    have h := mul_self_le_mul_self hx' (neg_le_neg hlo)
    have hsquare : x * x ≤ lo * lo := by simpa only [neg_mul_neg] using h
    exact hsquare.trans (le_max_left _ _)

/-! ### Directed endpoint arithmetic -/

section Directed

variable {α : Type} [Storage α] [Context α] [BoundOps α] [LawfulBoundOps α]

local notation "value" => LawfulBoundOps.toReal (α := α)

/--
For a lawful scalar, if `x` lies in `⟨al, au⟩` and `y` in `⟨bl, bu⟩` (as reals), then the
outward-rounded four-corner product `Interval.mul ⟨al, au⟩ ⟨bl, bu⟩` contains `x * y`.

The proof needs only the endpoint interpretation and the directed-operation laws, with no ring
structure on the rounded scalars and no exact reassociation. The real four-corner bound is
FloatLib's `mul_bounds_Icc`.
-/
theorem Interval.mul_encloses {al au bl bu : α} {x y : ℝ}
    (hx : LawfulBoundOps.Contains ⟨al, au⟩ x) (hy : LawfulBoundOps.Contains ⟨bl, bu⟩ y) :
    LawfulBoundOps.Contains (Interval.mul ⟨al, au⟩ ⟨bl, bu⟩) (x * y) := by
  have h := FloatLib.Numerics.Interval.mul_bounds_Icc _ _ _ _ x y hx hy
  simp only [LawfulBoundOps.Contains, Interval.mul, LawfulBoundOps.toReal_minimum,
    LawfulBoundOps.toReal_maximum]
  exact ⟨(min_le_min
      (min_le_min (LawfulBoundOps.mulDown_le al bl) (LawfulBoundOps.mulDown_le al bu))
      (min_le_min (LawfulBoundOps.mulDown_le au bl) (LawfulBoundOps.mulDown_le au bu))).trans h.1,
    h.2.trans (max_le_max
      (max_le_max (LawfulBoundOps.le_mulUp al bl) (LawfulBoundOps.le_mulUp al bu))
      (max_le_max (LawfulBoundOps.le_mulUp au bl) (LawfulBoundOps.le_mulUp au bu)))⟩

end Directed

/-! ### Nonlinear transfer laws over the reals -/

private theorem unaryEnclosure_of_monotone (f : ℝ → ℝ) (hf : Monotone f) :
    UnaryEnclosure (α := ℝ) LawfulBoundOps.Contains f (fun I ↦ some (I.map f)) := by
  rintro ⟨lo, hi⟩ J x hout ⟨hxLo, hxHi⟩
  cases Option.some.inj hout
  exact ⟨hf hxLo, hf hxHi⟩

private theorem unaryEnclosure_of_unit_range (f : ℝ → ℝ)
    (hf : ∀ x, -1 ≤ f x ∧ f x ≤ 1) :
    UnaryEnclosure (α := ℝ) LawfulBoundOps.Contains f (fun _ ↦ some ⟨-1, 1⟩) := by
  rintro I J x hout -
  cases Option.some.inj hout
  exact hf x

/-- Exact real nonlinear transfers satisfy their mathematical interval contracts. -/
noncomputable instance instLawfulNonlinearBoundOpsReal : LawfulNonlinearBoundOps ℝ where
  encloses :=
    { div := by
        rintro ⟨aLo, aHi⟩ ⟨bLo, bHi⟩ J x y hout ⟨hxLo, hxHi⟩ ⟨hyLo, hyHi⟩
        change
          (if bLo > 0 || 0 > bHi then
            some
              ⟨min (min (aLo / bLo) (aLo / bHi)) (min (aHi / bLo) (aHi / bHi)),
                max (max (aLo / bLo) (aLo / bHi)) (max (aHi / bLo) (aHi / bHi))⟩
          else none) = some J at hout
        split at hout
        next hAvoidsZero =>
          cases Option.some.inj hout
          have hside : bHi < 0 ∨ 0 < bLo := by
            have hz : 0 < bLo ∨ bHi < 0 := by
              simpa using hAvoidsZero
            exact hz.elim Or.inr Or.inl
          have hExact := FloatLib.Numerics.Interval.div_bounds_Icc
            aLo aHi bLo bHi x y ⟨hxLo, hxHi⟩ ⟨hyLo, hyHi⟩ hside
          change
            min (min (aLo / bLo) (aLo / bHi)) (min (aHi / bLo) (aHi / bHi)) ≤ x / y ∧
              x / y ≤ max (max (aLo / bLo) (aLo / bHi)) (max (aHi / bLo) (aHi / bHi))
          simpa only [Set.mem_Icc, FloatLib.Numerics.Interval.minOfFour,
            FloatLib.Numerics.Interval.maxOfFour] using hExact
        next hIncludesZero => simp at hout
      exp := unaryEnclosure_of_monotone Real.exp Real.exp_monotone
      log := by
        rintro ⟨lo, hi⟩ J x hout ⟨hxLo, hxHi⟩
        change (if lo > 0 then some (Interval.map Real.log ⟨lo, hi⟩) else none) = some J at hout
        split at hout
        next hlo =>
          cases Option.some.inj hout
          exact ⟨Real.log_le_log hlo hxLo, Real.log_le_log (hlo.trans_le hxLo) hxHi⟩
        next hnlo => simp at hout
      sqrt := by
        rintro ⟨lo, hi⟩ J x hout ⟨hxLo, hxHi⟩
        change (if hi < 0 then none else some ⟨Real.sqrt (max lo 0), Real.sqrt hi⟩) =
          some J at hout
        split at hout
        next hhi => simp at hout
        next hnhi =>
          cases Option.some.inj hout
          have hLower : Real.sqrt (max lo 0) = Real.sqrt lo := by
            by_cases hlo : lo ≤ 0
            · simp [max_eq_right hlo, Real.sqrt_eq_zero_of_nonpos hlo]
            · simp [max_eq_left (le_of_not_ge hlo)]
          change Real.sqrt (max lo 0) ≤ Real.sqrt x ∧ Real.sqrt x ≤ Real.sqrt hi
          rw [hLower]
          exact ⟨Real.sqrt_le_sqrt hxLo, Real.sqrt_le_sqrt hxHi⟩
      sigmoid := unaryEnclosure_of_monotone Real.sigmoid Real.sigmoid_monotone
      tanh := unaryEnclosure_of_monotone Real.tanh tanh_monotone
      sin := unaryEnclosure_of_unit_range Real.sin
        fun x ↦ ⟨Real.neg_one_le_sin x, Real.sin_le_one x⟩
      cos := unaryEnclosure_of_unit_range Real.cos
        fun x ↦ ⟨Real.neg_one_le_cos x, Real.cos_le_one x⟩
      layerNormAbsBound := by
        intro n radius hout
        change some (Real.sqrt n) = some radius at hout
        cases Option.some.inj hout
        exact ⟨Real.sqrt_nonneg _, le_rfl⟩ }

end TorchLean.CROWN

namespace TorchLean.CROWN

/-! ### Outward rounding -/

open FloatLib.Floats.Interval (Rounder)

variable {β : Radix} {fexp : ℤ → ℤ} {rnd : ℝ → ℤ} [ValidExp fexp] [ValidRnd rnd]

/-- Endpoint arithmetic on rounded reals: the exact real result, with the lower endpoint rounded
down and the upper endpoint rounded up by `R`. -/
@[instance_reducible] noncomputable def BoundOps.outward (R : Rounder) :
    BoundOps (NF β fexp rnd) where
  addDown a b := ⟨R.down (BoundOps.addDown a.val b.val)⟩
  addUp a b := ⟨R.up (BoundOps.addUp a.val b.val)⟩
  subDown a b := ⟨R.down (BoundOps.subDown a.val b.val)⟩
  subUp a b := ⟨R.up (BoundOps.subUp a.val b.val)⟩
  mulDown a b := ⟨R.down (BoundOps.mulDown a.val b.val)⟩
  mulUp a b := ⟨R.up (BoundOps.mulUp a.val b.val)⟩

/-- Outward-rounded endpoints enclose exact real arithmetic. The hypothesis puts `1` on the grid,
so that the endpoint `1` means `1`. -/
@[instance_reducible] noncomputable def LawfulBoundOps.outward (R : Rounder)
    (hone : GenericRepresentable β fexp 1) :
    @LawfulBoundOps (NF β fexp rnd) _ _ (BoundOps.outward R) :=
  letI := BoundOps.outward (β := β) (fexp := fexp) (rnd := rnd) R
  { toReal := NF.val
    lt_iff _ _ := Iff.rfl
    toReal_zero := round_preserves_generic _ _ genericRepresentable_zero
    toReal_one := round_preserves_generic _ _ hone
    toReal_max _ _ := Monotone.map_max fun _ _ h => h
    toReal_min _ _ := Monotone.map_min fun _ _ h => h
    toReal_maximum a b := by
      rw [NF.maximum_eq_max]
      exact Monotone.map_max fun _ _ h => h
    toReal_minimum a b := by
      rw [NF.minimum_eq_min]
      exact Monotone.map_min fun _ _ h => h
    toReal_eq_of_beq h := by rw [beq_iff_eq.mp h]
    addDown_le a b := (R.down_le _).trans (addDown_le (α := ℝ) a.val b.val)
    le_addUp a b := (le_addUp (α := ℝ) a.val b.val).trans (R.le_up _)
    subDown_le a b := (R.down_le _).trans (subDown_le (α := ℝ) a.val b.val)
    le_subUp a b := (le_subUp (α := ℝ) a.val b.val).trans (R.le_up _)
    mulDown_le a b := (R.down_le _).trans (mulDown_le (α := ℝ) a.val b.val)
    le_mulUp a b := (le_mulUp (α := ℝ) a.val b.val).trans (R.le_up _) }

/-- An interval of reals rounded outward onto the grid by `R`: the lower endpoint down and the
upper endpoint up. -/
noncomputable def NonlinearBoundOps.roundOutward (R : Rounder) (I : Interval ℝ) :
    Interval (NF β fexp rnd) :=
  ⟨⟨R.down I.lo⟩, ⟨R.up I.hi⟩⟩

/-- Nonlinear transfers on rounded reals: the exact real transfer, with the lower endpoint rounded
down and the upper endpoint rounded up by `R`. -/
@[instance_reducible] noncomputable def NonlinearBoundOps.outward (R : Rounder) :
    NonlinearBoundOps (NF β fexp rnd) where
  divBounds a b :=
    (NonlinearBoundOps.divBounds (a.map NF.val) (b.map NF.val)).map (roundOutward R)
  expBounds I := (NonlinearBoundOps.expBounds (I.map NF.val)).map (roundOutward R)
  logBounds I := (NonlinearBoundOps.logBounds (I.map NF.val)).map (roundOutward R)
  sqrtBounds I := (NonlinearBoundOps.sqrtBounds (I.map NF.val)).map (roundOutward R)
  sigmoidBounds I := (NonlinearBoundOps.sigmoidBounds (I.map NF.val)).map (roundOutward R)
  tanhBounds I := (NonlinearBoundOps.tanhBounds (I.map NF.val)).map (roundOutward R)
  sinBounds I := (NonlinearBoundOps.sinBounds (I.map NF.val)).map (roundOutward R)
  cosBounds I := (NonlinearBoundOps.cosBounds (I.map NF.val)).map (roundOutward R)
  layerNormAbsBound n := (NonlinearBoundOps.layerNormAbsBound (α := ℝ) n).map fun r => ⟨R.up r⟩

/-- The real reading of outward-rounded endpoints, `LawfulBoundOps.Contains` at
`LawfulBoundOps.outward R hone`. -/
private abbrev OutwardContains (R : Rounder) (hone : GenericRepresentable β fexp 1)
    (I : Interval (NF β fexp rnd)) (x : ℝ) : Prop :=
  @LawfulBoundOps.Contains (NF β fexp rnd) _ _ (BoundOps.outward R)
    (LawfulBoundOps.outward R hone) I x

private theorem contains_roundOutward (R : Rounder) (hone : GenericRepresentable β fexp 1)
    {I : Interval ℝ} {x : ℝ} (h : LawfulBoundOps.Contains I x) :
    OutwardContains (rnd := rnd) R hone (NonlinearBoundOps.roundOutward R I) x :=
  ⟨(R.down_le I.lo).trans h.1, h.2.trans (R.le_up I.hi)⟩

private theorem unaryEnclosure_outward (R : Rounder) (hone : GenericRepresentable β fexp 1)
    {f : ℝ → ℝ} {transfer : Interval ℝ → Option (Interval ℝ)}
    (h : UnaryEnclosure LawfulBoundOps.Contains f transfer) :
    UnaryEnclosure (OutwardContains (rnd := rnd) R hone) f
      fun I => (transfer (I.map NF.val)).map (NonlinearBoundOps.roundOutward R) := by
  intro I J x hout hx
  obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp hout
  exact contains_roundOutward R hone (h hK hx)

private theorem binaryEnclosure_outward (R : Rounder) (hone : GenericRepresentable β fexp 1)
    {f : ℝ → ℝ → ℝ} {transfer : Interval ℝ → Interval ℝ → Option (Interval ℝ)}
    (h : BinaryEnclosure LawfulBoundOps.Contains f transfer) :
    BinaryEnclosure (OutwardContains (rnd := rnd) R hone) f
      fun a b =>
        (transfer (a.map NF.val) (b.map NF.val)).map (NonlinearBoundOps.roundOutward R) := by
  intro a b J x y hout hx hy
  obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp hout
  exact contains_roundOutward R hone (h hK hx hy)

/-- If `1` is on the grid, the outward-rounded transfers satisfy `LawfulNonlinearBoundOps`: rounding
lower endpoints down and upper endpoints up keeps every exact real enclosure an enclosure. -/
theorem LawfulNonlinearBoundOps.outward (R : Rounder) (hone : GenericRepresentable β fexp 1) :
    @LawfulNonlinearBoundOps (NF β fexp rnd) _ _ (BoundOps.outward R)
      (LawfulBoundOps.outward R hone) (NonlinearBoundOps.outward R) :=
  letI := BoundOps.outward (β := β) (fexp := fexp) (rnd := rnd) R
  letI := LawfulBoundOps.outward (rnd := rnd) R hone
  letI := NonlinearBoundOps.outward (β := β) (fexp := fexp) (rnd := rnd) R
  have real := LawfulNonlinearBoundOps.encloses (α := ℝ)
  { encloses :=
    { div := binaryEnclosure_outward R hone real.div
      exp := unaryEnclosure_outward R hone real.exp
      log := unaryEnclosure_outward R hone real.log
      sqrt := unaryEnclosure_outward R hone real.sqrt
      sigmoid := unaryEnclosure_outward R hone real.sigmoid
      tanh := unaryEnclosure_outward R hone real.tanh
      sin := unaryEnclosure_outward R hone real.sin
      cos := unaryEnclosure_outward R hone real.cos
      layerNormAbsBound := fun hout => by
        obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp hout
        have h := real.layerNormAbsBound hr
        exact ⟨LawfulBoundOps.toReal_zero.trans_le h.1, h.2.trans (R.le_up r)⟩ } }

end TorchLean.CROWN

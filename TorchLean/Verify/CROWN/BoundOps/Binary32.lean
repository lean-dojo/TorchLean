/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import TorchLean.Verify.CROWN.BoundOps.Lawful
public import TorchLean.Tensor.ConfiguredBinary
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Interval.Outward
public import FloatLib.Numerics.Enclosure.Interval.ElementaryProof

/-!
# Bound-propagation instances for `ExecFloat.Binary 8 23`

`BoundOps.configured` builds the directed endpoint operations of a configured IEEE binary format
from FloatLib's arithmetic rounded down and up. Binary32 registers it as its `BoundOps` instance, so
IBP and CROWN code written against `BoundOps` runs on `α := ExecFloat.Binary 8 23` with outward
rounding on the float32 grid, as long as the endpoints stay finite.

`NonlinearBoundOps.rational R` computes a rational enclosure of each transfer and rounds it outward
with FloatLib's outward rounding `R`, for any format that `R` decodes.
`NonlinearBoundOps.rational_encloses` proves once that each successful result contains the real
image of its input interval, read by the finite decoding `Interval.ContainsReal R.decode`, which
gives no real value to a NaN or an infinity. Binary32 registers it with its own cutoff and working
precisions.

Neither instance follows a paper. We built both by hand on FloatLib's directed arithmetic and its
rational enclosures.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat (Binary)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics (Interval OutwardRounding)

namespace TorchLean.CROWN

open FloatLib.Floats.Formats.BinaryInterchange in
/-- `BoundOps` for a configured IEEE binary format, from FloatLib's addition, subtraction and
multiplication rounded down and up. It is not an instance: a format without infinities gives its
native overflow value on a directed overflow, which can lie inside the true bound. -/
@[instance_reducible] def BoundOps.configured {format : FloatFormat}
    {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code] (_hformat : format.isIEEE = true) :
    BoundOps (ExecFloat (Configured.Family format code plan)) where
  addDown := Binary.add (mode := .down)
  addUp := Binary.add (mode := .up)
  subDown := Binary.sub (mode := .down)
  subUp := Binary.sub (mode := .up)
  mulDown := Binary.mul (mode := .down)
  mulUp := Binary.mul (mode := .up)

/-- `BoundOps` for `ExecFloat.Binary 8 23`, `BoundOps.configured` at IEEE binary32. -/
instance (priority := 1000) instBoundOpsBinary32 :
    BoundOps (ExecFloat.Binary 8 23) := BoundOps.configured rfl

namespace NonlinearBoundOps

variable {α : Type} [Storage α] [Context α]

/--
Decode both endpoints with `R`, enclose the image with the rational kernel `f`, and round the
result outward with `R`. The result is `none` when an endpoint does not decode, the interval is
reversed, `f` returns `none`, or `R` cannot round an endpoint.
-/
def rationalUnary? (R : OutwardRounding α ℚ) (f : Interval ℚ → Option (Interval ℚ))
    (I : Interval α) : Option (Interval α) := do
  let a ← I.decode? R.decode
  if a.lo ≤ a.hi then
    let J ← f a
    Interval.encloseInterval? R J
  else
    none

/--
Rational enclosure of `exp` with the argument clamped at `-cutoff`, so that argument reduction stays
bounded, and `terms` the working precision of FloatLib's kernel. An upper endpoint above `cutoff`
gives `none`: the cutoff is a format's choice, above which no finite enclosure exists. A lower
endpoint below `-cutoff` gets the lower bound zero. The upper bound is the enclosure of `exp` at the
upper endpoint, or of `exp (-cutoff)` when the whole interval lies below `-cutoff`.

The clamp avoids repeatedly squaring enormous exact rationals for extreme finite inputs.
-/
def expRationalBounds? (cutoff : ℚ) (terms : Nat) (I : Interval ℚ) : Option (Interval ℚ) :=
  if I.hi ≤ cutoff then
    let J := Interval.expBounds ⟨max I.lo (-cutoff), max I.hi (-cutoff)⟩ terms
    some ⟨if I.lo < -cutoff then 0 else J.lo, J.hi⟩
  else
    none

/--
Rational enclosure of `sqrt` on the nonnegative part of an interval, on FloatLib's dyadic grid of
precision `precision`: an interval that crosses zero has its lower endpoint clamped to zero, and an
interval below zero gives `none`.
-/
def sqrtRationalBounds? (precision : Nat) (I : Interval ℚ) : Option (Interval ℚ) :=
  if 0 ≤ I.hi then Interval.sqrtBounds? ⟨max 0 I.lo, I.hi⟩ precision else none

/--
Nonlinear enclosures from FloatLib's whole-interval rational kernels, rounded outward by `R`. The
argument of `exp` is cut off at `expCutoff` (`expRationalBounds?`), `terms` is the working precision
of the `exp`, `log`, sine and cosine kernels and `sqrtPrecision` the grid of the square root.
Sigmoid and tanh get the fixed ranges `[0, 1]` and `[-1, 1]`, and layer normalization returns
`none`. Endpoints that do not decode, reversed intervals, division through zero, invalid logarithm
and square-root domains, and an endpoint `R` cannot round return `none`.

It is not an instance: the cutoff and precisions belong to a format. A format whose `R` decodes
exceptional values to nothing gets no lawful instance; `rational_encloses` reads its intervals by
finite decoding.
-/
@[instance_reducible] def rational (R : OutwardRounding α ℚ) (expCutoff : ℚ)
    (terms sqrtPrecision : Nat) : NonlinearBoundOps α where
  divBounds a b :=
    if (Interval.ofBounds? R.decode a.lo a.hi).isSome &&
        (Interval.ofBounds? R.decode b.lo b.hi).isSome then
      Interval.div? R a b
    else
      none
  expBounds := rationalUnary? R (expRationalBounds? expCutoff terms)
  logBounds := rationalUnary? R (fun I => Interval.logBounds? I terms)
  sqrtBounds := rationalUnary? R (sqrtRationalBounds? sqrtPrecision)
  sigmoidBounds := rationalUnary? R (fun _ => some ⟨0, 1⟩)
  tanhBounds := rationalUnary? R (fun _ => some ⟨-1, 1⟩)
  sinBounds := rationalUnary? R (fun I => some (Interval.sinBounds I terms))
  cosBounds := rationalUnary? R (fun I => some (Interval.cosBounds I terms))
  layerNormAbsBound := fun _ => none

omit [Storage α] [Context α] in
private theorem rationalUnary?_sound {R : OutwardRounding α ℚ}
    {f : Interval ℚ → Option (Interval ℚ)} {g : ℝ → ℝ}
    (hf : ∀ {I J : Interval ℚ}, f I = some J → ∀ {x : ℝ},
      I.ContainsReal some x → J.ContainsReal some (g x)) :
    UnaryEnclosure (Interval.ContainsReal R.decode) g (rationalUnary? R f) := by
  intro I K x h hx
  cases hI : I.decode? R.decode with
  | none => simp [rationalUnary?, hI] at h
  | some a =>
    by_cases horder : a.lo ≤ a.hi
    · cases hJ : f a with
      | none => simp [rationalUnary?, hI, horder, hJ] at h
      | some J =>
        have hK : Interval.encloseInterval? R J = some K := by
          simpa [rationalUnary?, hI, horder, hJ] using h
        apply Interval.containsReal_encloseInterval? R hK
        exact (Interval.containsReal_some_iff _ _).1
          (hf hJ ((Interval.containsReal_some_iff _ _).2
            ((Interval.containsReal_iff_of_decode? hI x).1 hx)))
    · simp [rationalUnary?, hI, horder] at h

private theorem expRationalBounds?_sound {cutoff : ℚ} {terms : Nat} {I J : Interval ℚ}
    (h : expRationalBounds? cutoff terms I = some J) {x : ℝ} (hx : I.ContainsReal some x) :
    J.ContainsReal some (Real.exp x) := by
  unfold expRationalBounds? at h
  split at h
  · cases h
    have hx' : (⟨max I.lo (-cutoff), max I.hi (-cutoff)⟩ : Interval ℚ).ContainsReal
        some (max x (-(cutoff : ℝ))) := by
      obtain ⟨hl, hu⟩ := (Interval.containsReal_some_iff _ _).1 hx
      apply (Interval.containsReal_some_iff _ _).2
      simpa using And.intro (max_le_max hl (le_refl (-(cutoff : ℝ))))
        (max_le_max hu (le_refl (-(cutoff : ℝ))))
    obtain ⟨hl, hu⟩ := (Interval.containsReal_some_iff _ _).1
      (Interval.containsReal_expBounds _ terms hx')
    apply (Interval.containsReal_some_iff _ _).2
    refine ⟨?_, (Real.exp_le_exp.mpr (le_max_left _ _)).trans hu⟩
    dsimp only
    split_ifs with hlo
    · simpa using (Real.exp_pos x).le
    · have hlow : (-(cutoff : ℝ)) ≤ (I.lo : ℝ) := by exact_mod_cast le_of_not_gt hlo
      have hlowx := hlow.trans ((Interval.containsReal_some_iff _ _).1 hx).1
      simpa [max_eq_left hlowx] using hl
  · contradiction

private theorem sqrtRationalBounds?_sound {precision : Nat} {I J : Interval ℚ}
    (h : sqrtRationalBounds? precision I = some J) {x : ℝ} (hx : I.ContainsReal some x) :
    J.ContainsReal some (Real.sqrt x) := by
  unfold sqrtRationalBounds? at h
  split at h
  · rename_i hnonneg
    have hx' : (⟨max 0 I.lo, I.hi⟩ : Interval ℚ).ContainsReal some (max 0 x) := by
      obtain ⟨hl, hu⟩ := (Interval.containsReal_some_iff _ _).1 hx
      apply (Interval.containsReal_some_iff _ _).2
      have hhi : (0 : ℝ) ≤ (I.hi : ℝ) := by exact_mod_cast hnonneg
      simpa using And.intro (max_le_max (le_refl (0 : ℝ)) hl) (max_le hhi hu)
    have hb := Interval.containsReal_sqrtBounds? h hx'
    by_cases hx0 : 0 ≤ x
    · simpa [max_eq_right hx0] using hb
    · have hx0' : x ≤ 0 := le_of_not_ge hx0
      simpa [max_eq_left hx0', Real.sqrt_eq_zero_of_nonpos hx0'] using hb
  · contradiction

/-- Every successful transfer of `rational R` contains the real image of every real its input
intervals contain, read by the finite decoding of `R`: the evidence of every format with an
outward rounding into `ℚ`. -/
theorem rational_encloses (R : OutwardRounding α ℚ) (expCutoff : ℚ) (terms sqrtPrecision : Nat) :
    @Encloses α _ _ (rational R expCutoff terms sqrtPrecision)
      (Interval.ContainsReal R.decode) :=
  letI := rational R expCutoff terms sqrtPrecision
  { div {I₁ I₂ J x y} h hx hy := by
      change (if _ then _ else none) = some J at h
      split at h
      · exact Interval.containsReal_div? R h hx hy
      · contradiction
    exp := rationalUnary?_sound fun {_I _J} h {_x} hx => expRationalBounds?_sound h hx
    log := rationalUnary?_sound fun {_I _J} h {_x} hx => Interval.containsReal_logBounds? h hx
    sqrt := rationalUnary?_sound fun {_I _J} h {_x} hx => sqrtRationalBounds?_sound h hx
    sigmoid := rationalUnary?_sound fun {_I _J} h {x} _ => by
      cases h
      apply (Interval.containsReal_some_iff _ _).2
      simpa using And.intro (Real.sigmoid_nonneg x) (Real.sigmoid_le_one x)
    tanh := rationalUnary?_sound fun {_I _J} h {x} _ => by
      cases h
      apply (Interval.containsReal_some_iff _ _).2
      simpa using And.intro (Real.neg_one_lt_tanh x).le (Real.tanh_lt_one x).le
    sin := rationalUnary?_sound fun {I _J} h {_x} hx => by
      cases h
      exact Interval.containsReal_sinBounds I terms hx
    cos := rationalUnary?_sound fun {I _J} h {_x} hx => by
      cases h
      exact Interval.containsReal_cosBounds I terms hx
    layerNormAbsBound h := nomatch h }

end NonlinearBoundOps

/--
Nonlinear enclosures for `ExecFloat.Binary 8 23`: `NonlinearBoundOps.rational` with binary32's
outward rounding, the `exp` cutoff `128` (`exp 128` is above the largest finite binary32 value),
working precision `16`, and square-root grid `100`, which resolves binary32 square roots even at
the smallest positive input. Successful results have finite endpoints. The IEEE carrier also holds
exceptional values, so it gets no global lawful instance; `NonlinearBoundOps.rational_encloses` is
its evidence.
-/
instance (priority := 1000) instNonlinearBoundOpsBinary32 :
    NonlinearBoundOps (ExecFloat.Binary 8 23) :=
  .rational Binary.intervalRounding 128 16 100

end TorchLean.CROWN

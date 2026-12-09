/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.Reveal.Probe
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.MixedError.Rounding
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Real
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Absorption
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.RoundedDifference
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Semantics
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Basic
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Exact
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Positive

/-!
# Probes in binary floating-point formats

`TorchLean.Reveal.Probe` reveals the tree of a reduction from its outputs on probe inputs, and
`TorchLean.Reveal.reveal_fold` proves that it recovers the tree of a fold from a zero whose step
obeys the probe's laws, without the leaves of the start value and up to the order of children. This
module gives those probes, and proves their laws under `Fits`, in every IEEE format of FloatLib's
configured binary family (`ExecFloat (Configured.Family format code plan)`, at any storage plan),
with the step its configured addition, rounded to nearest, ties to even. These are theorems about
FloatLib's model of that family, not about native IEEE arithmetic.

## Example

```lean
import TorchLean.Verify.Reveal.Binary

open TorchLean.Reveal

-- In binary32, units of `2 ^ 0` and the large pair `±2 ^ 100` fit runs of `2 ^ 20` entries.
example : Binary.Fits .binary32 100 0 (2 ^ 20) := by constructor <;> decide +kernel
```

## Contents

- `probe e u chunk`: units `2 ^ u`, the large pair `±2 ^ e`, runs of `chunk` entries, and the count
  of units read from a value's exact rational.
- `Fits format e u chunk`: integer inequalities under which every sum the probes form is exact or
  absorbed. At a concrete format `by constructor <;> decide +kernel` checks them.
- `laws`: the probe laws of `probe e u chunk` for addition, given `Fits`.
- `reveal_fold`: revealing any `ReduceOrder.fold` of the rounded addition from a finite zero gives
  `canon` of the order's tree without the leaves of the start value: neither where the start value
  enters nor the order of two children is revealed.

## Why the sums are exact

A probe holds `2 ^ e` at one entry, `-2 ^ e` at another, units in one run of at most `chunk`
entries, and zeros. Every partial sum is a whole number of units at most `chunk`, possibly plus
`±2 ^ e`. The first is on the grid of the format when `chunk < 2 ^ (fracWidth + 1)` and `2 ^ u` is
at least the least subnormal. The second rounds back to `±2 ^ e` when `chunk * 2 ^ u` is at most a
quarter of the spacing at `2 ^ e`, `2 ^ (e - fracWidth - 2)` for a normal `2 ^ e`: FloatLib's
`roundAt_bpow_add_eq_of_le`. The two large values cancel exactly. `Fits` states these conditions,
and that `2 ^ (e + 1)` is at most the largest finite value, so that no sum overflows.

For binary32 (`fracWidth = 23`) the choice `e = 100`, `u = 0`, `chunk = 2 ^ 20` fits: units of
one, and `2 ^ 100` absorbs `2 ^ 20` units with room to spare. For binary16 (`fracWidth = 10`)
`e = 14`, `u = -13`, `chunk = 1024` fits.

## Revealing the tree of your own kernel

Pick `e`, `u` and `chunk` in the format the kernel accumulates in, and check `Fits` there. Then run
the kernel on the probes of `probe e u chunk` with `Probe.labels` and `reveal`, as in
`TorchLean.Reveal.Probe`. A kernel that accumulates in a format wider than its inputs needs `Fits`
in the accumulator's format and units representable in the inputs' format. `reveal_fold` is the
statement that a kernel that is a fold of this addition in some order from a zero gives back that
order's tree, without the leaves of the start value and up to the order of children.

## Trust

The theorems are about FloatLib's model of the format. A native kernel is not covered by them:
running it on the probes is a measurement. A kernel that is a fold in some order from a zero gives
the canonical tree of that order without the start value; an answer from a kernel that is no such
fold, for example one that adds several terms in a wider format before one rounding, is evidence
about it and not a proof.

## References

- P. Xie, Y. Gao, Y. Wang and J. Xue, Revealing floating-point accumulation orders in
  software/hardware implementations, arXiv:2411.00442. https://arxiv.org/abs/2411.00442
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toReal toRat? ofRat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics (ReductionTree)
open TorchLean.Tensor (ReduceOrder)

namespace TorchLean.Reveal.Binary

open FloatLib.Floats.Formats.BinaryInterchange

/-- The units in an exact rational `q`: the whole number `q / 2 ^ u`, if it is one and is at least
zero. -/
def units (u : ℤ) (q : ℚ) : Option Nat :=
  let r := q / 2 ^ u
  if r.den = 1 ∧ 0 ≤ r.num then some r.num.toNat else none

/-- The conditions under which the probe sums of `probe e u chunk` in `format` are exact or
absorbed. All are integer inequalities: at a concrete format
`by constructor <;> decide +kernel` checks them. -/
structure Fits (format : FloatFormat) (e u : ℤ) (chunk : Nat) : Prop where
  /-- The format is an IEEE interchange format. -/
  ieee : format.isIEEE = true
  /-- A run has at least one entry. -/
  chunk_pos : 0 < chunk
  /-- A run's count of units is exact in the significand. -/
  exact : chunk < 2 ^ (format.fracWidth + 1)
  /-- A unit is at least the least subnormal. -/
  unit_ge : format.minSubnormalExponent ≤ u
  /-- A unit is below a quarter of the spacing at `2 ^ e`. -/
  room : u + format.fracWidth + 2 ≤ e
  /-- A run's units are at most a quarter of the spacing at `2 ^ e`. -/
  absorb : chunk ≤ 2 ^ (e - u - format.fracWidth - 2).toNat
  /-- `2 ^ e` is above the least normal value. -/
  normal : format.minNormalExponent < e
  /-- `2 ^ (e + 1)` is at most the largest finite value. -/
  finite : e < format.maxNormalExponent

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- The probe in runs of `chunk` entries with units `2 ^ u` and the large pair `±2 ^ e`. A value is
read as its whole number of units, from its exact rational. -/
def probe (e u : ℤ) (chunk : Nat) : Probe Value where
  zero := 0
  unit := ofRat (2 ^ u)
  big := ofRat (2 ^ e)
  negBig := ofRat (-2 ^ e)
  read x := (toRat? x).bind (units u)
  chunk := chunk

section Proof

variable {e u : ℤ} {chunk : Nat}

private theorem bpow_eq (k : ℤ) : Model.bpow k = (2 : ℝ) ^ k :=
  FloatLib.Floats.Formats.Flocq.bpow_binaryRadix k

/-- A whole number of units below `2 ^ (fracWidth + 1)` is on the grid. -/
private theorem roundAt_units {k : Nat} (hk : k < 2 ^ (format.fracWidth + 1))
    (hu : format.minSubnormalExponent ≤ u) :
    Model.roundAt format ((k : ℝ) * 2 ^ u) = k * 2 ^ u := by
  have h := Model.Dyadic.genericFormat_of_significand_lt format ⟨false, k, u⟩ hk hu
  have hd : (⟨false, k, u⟩ : FloatLib.Numerics.Dyadic).toReal = k * 2 ^ u := by
    simp [FloatLib.Numerics.Dyadic.toReal, FloatLib.Numerics.Dyadic.signedSignificand]
  rw [hd] at h
  exact Model.roundAt_of_genericFormat format h

/-- A run's units are at most `2 ^ (e - fracWidth - 2)`. -/
private theorem Fits.units_le (h : Fits format e u chunk) :
    (chunk : ℝ) * 2 ^ u ≤ 2 ^ (e - format.fracWidth - 2) := by
  have ht : (0 : ℤ) ≤ e - u - format.fracWidth - 2 := by have := h.room; omega
  have hc : (chunk : ℝ) ≤ 2 ^ (e - u - format.fracWidth - 2) := by
    rw [← Int.toNat_of_nonneg ht, zpow_natCast]
    exact_mod_cast h.absorb
  calc (chunk : ℝ) * 2 ^ u ≤ 2 ^ (e - u - format.fracWidth - 2) * 2 ^ u :=
        mul_le_mul_of_nonneg_right hc (by positivity)
    _ = 2 ^ (e - format.fracWidth - 2) := by
        rw [← zpow_add₀ two_ne_zero]
        congr 1
        ring

/-- A run's units are at most a quarter of the spacing at `2 ^ e`. -/
private theorem Fits.units_le_ulp (h : Fits format e u chunk) :
    (chunk : ℝ) * 2 ^ u ≤ Model.ulpAt format (Model.bpow e) / 4 := by
  rw [Model.ulpAt_bpow, bpow_eq]
  refine h.units_le.trans ?_
  have hle : (2 : ℝ) ^ (e - format.fracWidth) ≤ 2 ^ (max (e - format.fracWidth)
      format.minSubnormalExponent) :=
    zpow_le_zpow_right₀ one_le_two (le_max_left _ _)
  have h4 : (2 : ℝ) ^ (e - format.fracWidth - 2) = 2 ^ (e - format.fracWidth) / 4 := by
    rw [zpow_sub₀ two_ne_zero]
    norm_num
  rw [h4]
  linarith

/-- `2 ^ e` plus at most a run's units, or minus them, is within the largest finite value. -/
private theorem Fits.le_posMaxFinite (h : Fits format e u chunk) :
    (2 : ℝ) ^ e + chunk * 2 ^ u ≤ Model.toReal (Model.posMaxFinite format) := by
  have h1 : (2 : ℝ) ^ (e - format.fracWidth - 2) ≤ 2 ^ e :=
    zpow_le_zpow_right₀ one_le_two (by omega)
  have h2 : (2 : ℝ) ^ (e + 1) ≤ 2 ^ format.maxNormalExponent :=
    zpow_le_zpow_right₀ one_le_two (by have := h.finite; omega)
  have h3 := Model.bpow_maxNormalExponent_le_toReal_posMaxFinite format
  rw [bpow_eq] at h3
  rw [zpow_add_one₀ two_ne_zero] at h2
  linarith [h.units_le]

omit [ExecFloat.ModelCodec plan (Model format) code] in
private theorem ulpAt_pos (k : ℤ) : 0 < Model.ulpAt format (Model.bpow k) := by
  rw [Model.ulpAt_bpow]
  exact Model.bpow_pos _

/-- `2 ^ e` absorbs at most a run's units. -/
private theorem Fits.roundAt_big_add (h : Fits format e u chunk) {b : ℝ} (hb0 : 0 ≤ b)
    (hb : b ≤ chunk * 2 ^ u) : Model.roundAt format (2 ^ e + b) = 2 ^ e := by
  have hulp := h.units_le_ulp
  have hpos := ulpAt_pos (format := format) e
  rw [← bpow_eq]
  exact Model.roundAt_bpow_add_eq_of_le format h.normal (by linarith) (by linarith)

/-- `-2 ^ e` absorbs at most a run's units. -/
private theorem Fits.roundAt_negBig_add (h : Fits format e u chunk) {b : ℝ} (hb0 : 0 ≤ b)
    (hb : b ≤ chunk * 2 ^ u) : Model.roundAt format (-2 ^ e + b) = -2 ^ e := by
  have hulp := h.units_le_ulp
  have hpos := ulpAt_pos (format := format) e
  rw [show -(2 : ℝ) ^ e + b = -(Model.bpow e + -b) by rw [bpow_eq]; ring,
    Model.roundAt_neg_nearest, Model.roundAt_bpow_add_eq_of_le format h.normal (by linarith)
      (by linarith), bpow_eq]

omit [ExecFloat.ModelCodec plan (Model format) code] in
private theorem Fits.posMaxFinite_nonneg (h : Fits format e u chunk) :
    0 ≤ Model.toReal (Model.posMaxFinite format) := by
  linarith [h.le_posMaxFinite, (by positivity : (0 : ℝ) < 2 ^ e),
    (by positivity : (0 : ℝ) ≤ chunk * 2 ^ u)]

omit [ExecFloat.ModelCodec plan (Model format) code] in
private theorem abs_le_of_le {r : ℝ} (b : ℝ) (hl : -b ≤ r) (hr : r ≤ b) (hb : b ≤ Model.toReal
    (Model.posMaxFinite format)) : |r| ≤ Model.toReal (Model.posMaxFinite format) :=
  (abs_le.2 ⟨hl, hr⟩).trans hb

variable [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
  [cap : ExecFloat.Add (Configured.Family format code plan)]
  [ExecFloat.Capability.HasSpec cap Configured.Spec.add]

/-- A sum of finite values whose exact sum `r` is within the largest finite value is finite, and
its value is `r` rounded. -/
private theorem add_eq (hformat : format.isIEEE = true) {x y : Value} {r : ℝ}
    (hx : isFinite x = true) (hy : isFinite y = true) (hsum : toReal x + toReal y = r)
    (hr : |r| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (x + y) = true ∧ toReal (x + y) = Model.roundAt format r := by
  have hfin : isFinite (x + y) = true := by
    unfold isFinite at *
    rw [ExecFloat.Binary.toModel_hAdd]
    exact Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite _ _ hformat hx hy (hsum ▸ hr)
  exact ⟨hfin, by rw [ExecFloat.Binary.toReal_add_eq_roundAt hfin hformat, hsum]⟩

omit [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)] in
/-- A rational of at most the largest finite magnitude converts to a finite value whose real value
is the rational rounded. -/
private theorem ofRat_eq (hformat : format.isIEEE = true) (q : ℚ)
    (hq : |(q : ℝ)| ≤ Model.toReal (Model.posMaxFinite format)) :
    isFinite (ofRat q : Value) = true ∧ toReal (ofRat q : Value) = Model.roundAt format q := by
  have hfin := ExecFloat.Binary.isFinite_ofRat (plan := plan) (code := code) q hq hformat
  exact ⟨hfin, ExecFloat.Binary.toReal_ofRat_eq_roundAt q hfin hformat⟩

/-- The laws of `probe e u chunk` for the rounded addition. A value counts `k` units when it is
finite with real value `k * 2 ^ u`, and it is the large value or its negation when it is finite
with real value `2 ^ e` or `-2 ^ e`. -/
def laws (h : Fits format e u chunk) :
    (probe (plan := plan) (code := code) e u chunk).Laws (· + ·) where
  Count k x := isFinite x = true ∧ toReal x = k * 2 ^ u
  IsBig x := isFinite x = true ∧ toReal x = 2 ^ e
  IsNegBig x := isFinite x = true ∧ toReal x = -2 ^ e
  zero := ⟨ExecFloat.Binary.isFinite_zero, by simp [probe]⟩
  unit := by
    have hq : |(((2 : ℚ) ^ u : ℚ) : ℝ)| ≤ Model.toReal (Model.posMaxFinite format) := by
      have h1 : (1 : ℝ) ≤ chunk := by exact_mod_cast h.chunk_pos
      push_cast
      rw [abs_of_pos (by positivity)]
      nlinarith [h.le_posMaxFinite, (by positivity : (0 : ℝ) < 2 ^ u),
        (by positivity : (0 : ℝ) < 2 ^ e)]
    obtain ⟨hfin, hval⟩ := ofRat_eq (plan := plan) (code := code) h.ieee _ hq
    refine ⟨hfin, hval.trans ?_⟩
    push_cast
    simpa using roundAt_units (format := format) (k := 1) (u := u)
      (Nat.one_lt_two_pow (by omega)) h.unit_ge
  big := by
    have hq : |(((2 : ℚ) ^ e : ℚ) : ℝ)| ≤ Model.toReal (Model.posMaxFinite format) := by
      push_cast
      rw [abs_of_pos (by positivity)]
      linarith [h.le_posMaxFinite, (by positivity : (0 : ℝ) ≤ chunk * 2 ^ u)]
    obtain ⟨hfin, hval⟩ := ofRat_eq (plan := plan) (code := code) h.ieee _ hq
    refine ⟨hfin, hval.trans ?_⟩
    push_cast
    simpa using h.roundAt_big_add le_rfl (by positivity)
  negBig := by
    have hq : |((-(2 : ℚ) ^ e : ℚ) : ℝ)| ≤ Model.toReal (Model.posMaxFinite format) := by
      push_cast
      rw [abs_neg, abs_of_pos (by positivity)]
      linarith [h.le_posMaxFinite, (by positivity : (0 : ℝ) ≤ chunk * 2 ^ u)]
    obtain ⟨hfin, hval⟩ := ofRat_eq (plan := plan) (code := code) h.ieee _ hq
    refine ⟨hfin, hval.trans ?_⟩
    push_cast
    simpa using h.roundAt_negBig_add le_rfl (by positivity)
  count_step {a b x y} hx hy hab := by
    have hsum : toReal x + toReal y = ((a + b : Nat) : ℝ) * 2 ^ u := by
      rw [hx.2, hy.2]
      push_cast
      ring
    have hc : ((a + b : Nat) : ℝ) * 2 ^ u ≤ chunk * 2 ^ u :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hab) (by positivity)
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 hsum
      (abs_le_of_le _ (by nlinarith [(by positivity : (0 : ℝ) ≤ ((a + b : Nat) : ℝ) * 2 ^ u)])
        hc (by linarith [h.le_posMaxFinite, (by positivity : (0 : ℝ) < 2 ^ e)]))
    have hab' : a + b ≤ chunk := hab
    exact ⟨hfin, by rw [hval, roundAt_units (by have := h.exact; omega) h.unit_ge]⟩
  big_step {k x y} hx hy hk := by
    have hc : (k : ℝ) * 2 ^ u ≤ chunk * 2 ^ u :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by positivity)
    have h0 : (0 : ℝ) ≤ k * 2 ^ u := by positivity
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2])
      (abs_le_of_le _ (by linarith [(by positivity : (0 : ℝ) < 2 ^ e)]) (by linarith)
        h.le_posMaxFinite)
    exact ⟨hfin, by rw [hval, h.roundAt_big_add h0 hc]⟩
  step_big {k x y} hx hy hk := by
    have hc : (k : ℝ) * 2 ^ u ≤ chunk * 2 ^ u :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by positivity)
    have h0 : (0 : ℝ) ≤ k * 2 ^ u := by positivity
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2, add_comm])
      (abs_le_of_le _ (by linarith [(by positivity : (0 : ℝ) < 2 ^ e)]) (by linarith)
        h.le_posMaxFinite)
    exact ⟨hfin, by rw [hval, h.roundAt_big_add h0 hc]⟩
  negBig_step {k x y} hx hy hk := by
    have hc : (k : ℝ) * 2 ^ u ≤ chunk * 2 ^ u :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by positivity)
    have h0 : (0 : ℝ) ≤ k * 2 ^ u := by positivity
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2])
      (abs_le_of_le _ (by linarith) (by linarith [(by positivity : (0 : ℝ) < 2 ^ e)])
        h.le_posMaxFinite)
    exact ⟨hfin, by rw [hval, h.roundAt_negBig_add h0 hc]⟩
  step_negBig {k x y} hx hy hk := by
    have hc : (k : ℝ) * 2 ^ u ≤ chunk * 2 ^ u :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by positivity)
    have h0 : (0 : ℝ) ≤ k * 2 ^ u := by positivity
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2, add_comm])
      (abs_le_of_le _ (by linarith) (by linarith [(by positivity : (0 : ℝ) < 2 ^ e)])
        h.le_posMaxFinite)
    exact ⟨hfin, by rw [hval, h.roundAt_negBig_add h0 hc]⟩
  big_negBig {x y} hx hy := by
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2, add_neg_cancel])
      (by simpa using h.posMaxFinite_nonneg)
    exact ⟨hfin, by simp [hval]⟩
  negBig_big {x y} hx hy := by
    obtain ⟨hfin, hval⟩ := add_eq h.ieee hx.1 hy.1 (by rw [hx.2, hy.2, neg_add_cancel])
      (by simpa using h.posMaxFinite_nonneg)
    exact ⟨hfin, by simp [hval]⟩
  read {k x} hx := by
    have hq := ExecFloat.Binary.toRat?_eq_some_of_toReal_eq (q := (k : ℚ) * 2 ^ u) hx.1
      (by rw [hx.2]; push_cast; rfl)
    simp [probe, hq, units, zpow_ne_zero]

end Proof

/-- **Revealing a fold in a binary format.** In a format where `probe e u chunk` fits, revealing
the fold of the rounded addition in any order, from any finite zero, gives the canonical tree of
the order's tree pruned to its entries. -/
theorem reveal_fold {m : Type → Type} [Monad m] [LawfulMonad m]
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]
    [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] {e u : ℤ} {chunk : Nat}
    (h : Fits format e u chunk) {start : Value} (hstart : isFinite start = true)
    (hzero : toReal start = 0) (order : ReduceOrder) (n : Nat) :
    reveal ((probe e u chunk).labels (m := m)
        fun xs => pure (xs.map (order.fold n (· + ·) start))) (List.finRange n) =
      pure ((ReduceOrder.prune id (order.tree n)).map fun t => (canon t, [])) :=
  TorchLean.Reveal.reveal_fold (laws h) h.chunk_pos ⟨hstart, by simp [hzero]⟩ order n

end TorchLean.Reveal.Binary

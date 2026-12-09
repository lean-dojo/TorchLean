/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.Random
public import TorchLean.Tensor.Constructors
public import TorchLean.Tensor.Literal
public import FloatLib.Floats.Formats.IEEE754.Native.Roundoff

/-!
# Deterministic parameter initialization

Pure, reproducible initializers for TorchLean tensors. A scheme draws `Float` samples, and
`tensor` converts each sample once through the element type's `FromFloat` instance. These
definitions are used when building model parameters before they enter a runtime session.
`Init.Source.toParam` allocates parameters, on the host or on CUDA, from these samples, each
rounded once to the parameter's format.

The formulas follow the corresponding PyTorch initializers:

* `Scheme.xavierUniform` uses the Glorot bound `sqrt (6 / (fanIn + fanOut))`.
* `Scheme.kaimingUniform` uses the ReLU-oriented He bound `sqrt (6 / fanIn)`.

References:

* Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks*,
  AISTATS 2010.
* He et al., *Delving Deep into Rectifiers*, ICCV 2015.
* PyTorch initialization reference: https://pytorch.org/docs/stable/nn.init.html
-/

@[expose] public section

namespace TorchLean
namespace Init

open TorchLean.Tensor

/-- A deterministic initialization scheme whose samples are `Float` values. -/
inductive Scheme where
  | zeros
  | ones
  | uniform (lo hi : Float)
  | normal (mean std : Float)
  | xavierUniform (fanIn fanOut : Nat)
  | kaimingUniform (fanIn : Nat)
  deriving Repr

/-- Check the parameter domains of a declared initialization scheme. -/
def Scheme.validate : Scheme → Except String Unit
  | .zeros
  | .ones
  | .xavierUniform _ _
  | .kaimingUniform _ =>
      pure ()
  | .uniform lo hi => do
      unless lo.isFinite && hi.isFinite do
        throw "initialization: uniform bounds must be finite"
      unless lo ≤ hi do
        throw "initialization: uniform lower bound must not exceed the upper bound"
  | .normal mean std => do
      unless mean.isFinite && std.isFinite do
        throw "initialization: normal mean and standard deviation must be finite"
      unless 0.0 ≤ std do
        throw "initialization: normal standard deviation must be nonnegative"

/-- The bound `sqrt (6 / denominator)` for a positive fan, and `0` for a zero fan.

The denominator keeps each scheme's own casting and addition order. When it overflows to
infinity, the ordinary root is zero, and FloatLib then rounds the square root of the exact
rational ratio `6 / fan` without casting the count first. -/
def uniformLimit (fan : Nat) (denominator : Float) : Float :=
  if fan = 0 then 0
  else
    let ordinary := Float.sqrt (6.0 / denominator)
    if ordinary == 0 then
      FloatLib.Floats.ExecFloat.Binary.toFloat <|
        (FloatLib.Floats.ExecFloat.Binary.ofModel
          (FloatLib.Floats.Formats.BinaryInterchange.Model.AlgebraicRounding.sqrtRat
            FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary64 false
            (6 / (fan : Rat))) : FloatLib.Floats.Binary64)
    else ordinary

/--
Xavier/Glorot uniform bound `sqrt (6 / (fanIn + fanOut))`.

A zero total fan has no meaningful random interval and gives `0`, which keeps scheme samples
finite and matches a weight with no elements. A count that overflows binary64 is handled before
the root is rounded, and the root may be representable.
-/
def xavierUniformLimit (fanIn fanOut : Nat) : Float :=
  uniformLimit (fanIn + fanOut) (Float.ofNat fanIn + Float.ofNat fanOut)

/--
Kaiming/He uniform bound `sqrt (6 / fanIn)`.

A zero fan-in uses the degenerate interval `[0, 0]`, avoiding infinities and `NaN` in host and
runtime initialization paths. Overflowing counts use the same exact-root recovery as Xavier.
-/
def kaimingUniformLimit (fanIn : Nat) : Float :=
  uniformLimit fanIn (Float.ofNat fanIn)

/-- The bound `limit` of the symmetric interval `[-limit, limit]` of the Xavier and Kaiming
schemes, and `0` for the others, which do not use it. -/
def Scheme.limit : Scheme → Float
  | .xavierUniform fanIn fanOut => xavierUniformLimit fanIn fanOut
  | .kaimingUniform fanIn => kaimingUniformLimit fanIn
  | _ => 0.0

/-- Return sample `idx` from `sch`, using the counter-based stream determined by `seed`. The Xavier
and Kaiming schemes draw from `[-limit, limit]`, where `limit` is `sch.limit`. The argument holds
that bound with its equation, so a caller drawing many samples, such as `tensor`, computes it once,
and no other bound can be passed.

Uniform sampling uses the affine formula `lo + u * (hi - lo)` on a unit draw `u` unless the span
of two finite bounds overflows. The endpoints are then interpolated separately as
`(1 - u) * lo + u * hi`, which never forms that span.

A draw `d < 2^32` becomes the unit `sampleAt.unit d`, the binary64 quotient of `d` by `2^32`.
Both operands are exactly representable in binary64, so the quotient is the fraction `d / 2^32`
rounded once, which is `Random.sampleUnit d (2^32)` (`sampleAt.unit_eq_randomSampleUnit`), and
no rational is formed per sample. -/
def sampleAt (sch : Scheme) (seed idx : Nat)
    (limit : {limit : Float // limit = sch.limit} := ⟨sch.limit, rfl⟩) : Float :=
  let key := Random.keyOf seed 0
  let unit := sampleAt.unit (Random.sampleNat key idx drawCount)
  match sch with
  | .zeros => 0.0
  | .ones => 1.0
  | .uniform lo hi =>
      let width := hi - lo
      if width.isFinite || !(lo.isFinite && hi.isFinite) then lo + unit * width
      else (1.0 - unit) * lo + unit * hi
  | .normal mean std =>
      mean + std * Random.normalScalar key idx
  | .xavierUniform _ _ | .kaimingUniform _ =>
      (-limit.val) + unit * (2.0 * limit.val)
where
  /-- The number of draws a unit is taken from, `2^32`, built once: as a literal the compiled code
  would parse it from its decimal string for every sample. -/
  @[noinline] drawCount : Nat := 2 ^ 32
  /-- The unit of a draw `d`, the binary64 quotient of `d` by `drawCount`. -/
  @[inline] unit (d : Nat) : Float := Float.ofNat d / Float.ofNat drawCount

section Unit

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

/-- The binary64 quotient of two natural numbers in `(0, 2^53]` is their exact quotient rounded
once: both are binary64 numbers. -/
private theorem sampleAt.unit_eq_randomSampleUnit.toModel_ofFloat_ofNat_div_ofNat {a b : Nat}
    (ha : 0 < a) (ha' : a ≤ 2 ^ 53) (hb : 0 < b) (hb' : b ≤ 2 ^ 53) :
    ExecFloat.Binary.toModel
        (ExecFloat.Binary.ofFloat (Float.ofNat a / Float.ofNat b) : Binary64) =
      Model.ofRat .binary64 ((a : ℚ) / b) := by
  have hfmt : FloatFormat.binary64.isIEEE = true := by decide
  have hmax : (2 : ℝ) ^ 53 ≤ Model.toReal (Model.posMaxFinite .binary64) := by
    rw [Model.toReal_posMaxFinite_ieee _ hfmt]
    norm_num [FloatFormat.ieeeMaxNormalExponent, FloatLib.Floats.Formats.Flocq.bpow,
      Model.pow2_eq_two_pow, FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal,
      show FloatFormat.binary64.fracWidth = 52 from rfl,
      show FloatFormat.binary64.bias = 1023 from rfl]
    have h2 : (2 : ℝ) ≤ 2 ^ 971 := le_self_pow₀ (by norm_num) (by norm_num)
    exact le_trans (by norm_num) (mul_le_mul_of_nonneg_left h2 (by norm_num))
  -- A natural number `n ≤ 2^53` converts to a finite model of value `n`.
  have hnat : ∀ n : Nat, n ≤ 2 ^ 53 →
      Model.isFinite (Model.ofRat .binary64 (n : ℚ)) = true ∧
        Model.toReal (Model.ofRat .binary64 (n : ℚ)) = n := by
    intro n hn
    have hfin := Model.isFinite_ofRat (format := .binary64) (n : ℚ) hfmt (by
      rw [Rat.cast_natCast, Nat.abs_cast]
      exact le_trans (by exact_mod_cast hn) hmax)
    refine ⟨hfin, ?_⟩
    rw [Model.toReal_ofRat_eq_roundAt _ hfmt hfin, Rat.cast_natCast]
    have := Model.roundAt_intCast_of_abs_le .binary64 (n := (n : ℤ)) (by
      rw [Int.cast_natCast, Nat.abs_cast]
      exact_mod_cast hn)
    simpa using this
  have hofNat : ∀ n : Nat,
      ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat (Float.ofNat n) : Binary64) =
        Model.ofRat .binary64 (n : ℚ) := by
    intro n
    rw [ExecFloat.Binary.toModel_ofFloat_ofNat]
    change _ = Model.roundRat FloatFormat.binary64 (decide ((n : ℚ).num < 0)) (n : ℚ).num.natAbs
      (n : ℚ).den
    simp [show ¬((n : ℤ) < 0) from not_lt.mpr (Int.natCast_nonneg n)]
  have hnative : ∀ n : Nat, n ≤ 2 ^ 53 → (Float.ofNat n).isFinite = true := by
    intro n hn
    rw [← ExecFloat.Binary.isFinite_ofFloat]
    change Model.isFinite
      (ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat (Float.ofNat n) : Binary64)) = true
    rw [hofNat]
    exact (hnat n hn).1
  obtain ⟨hxfin, hx⟩ := hnat a ha'
  obtain ⟨hyfin, hy⟩ := hnat b hb'
  have hy0 : Model.isZero (Model.ofRat .binary64 (b : ℚ)) = false := by
    cases h : Model.isZero (Model.ofRat .binary64 (b : ℚ)) with
    | false => rfl
    | true =>
        have := (Model.isZero_eq_true_iff_toReal_eq_zero _ hyfin).mp h
        rw [hy] at this
        exact absurd this (by positivity)
  have hquot : (0 : ℝ) < (a : ℝ) / b := by positivity
  have hbound : |(a : ℝ) / b| ≤ Model.toReal (Model.posMaxFinite .binary64) := by
    rw [abs_of_pos hquot]
    refine le_trans (div_le_self (by positivity) (by exact_mod_cast hb)) (le_trans ?_ hmax)
    exact_mod_cast ha'
  have hdivfin := Model.isFinite_div_of_abs_div_le_posMaxFinite _ _ hfmt hxfin hyfin hy0
    (by rwa [hx, hy])
  have hqfin := Model.isFinite_ofRat (format := .binary64) ((a : ℚ) / b) hfmt
    (by rwa [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast])
  rw [ExecFloat.Binary.toModel_ofFloat_div_of_isFinite _ _ (hnative a ha') (hnative b hb'),
    hofNat, hofNat]
  have hdiv := Model.toReal_div_eq_roundAt _ _ hfmt hyfin hdivfin
  rw [hx, hy] at hdiv
  have hq := Model.toReal_ofRat_eq_roundAt _ hfmt hqfin
  rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast] at hq
  have hpos : Model.underflowErrorAt .binary64 < (a : ℝ) / b := by
    rw [Model.underflowErrorAt_eq,
      show FloatFormat.binary64.minSubnormalExponent - 1 = -((1075 : ℕ) : ℤ) from rfl, zpow_neg,
      zpow_natCast]
    refine lt_of_lt_of_le (b := 1 / 2 ^ 53) ?_ ?_
    · rw [one_div]
      exact inv_strictAnti₀ (by positivity) (pow_lt_pow_right₀ one_lt_two (by norm_num))
    rw [div_le_div_iff₀ (by positivity) (by positivity), one_mul]
    exact le_trans (by exact_mod_cast hb')
      (le_mul_of_one_le_left (by positivity) (by exact_mod_cast ha))
  apply Model.eq_of_toReal_eq_of_nonzero
  · exact hdiv.trans hq.symm
  · intro h0
    exact (Model.roundAt_pos _ hpos).ne' (hdiv.symm.trans h0)

/-- The unit of a draw `d < 2^32` is `Random.sampleUnit d (2^32)`, the fraction `d / 2^32` rounded
once to binary64: `Random.sampleUnit` divides the numerator and the denominator of the fraction in
lowest terms, which are at most `2^32`, and both quotients round the same fraction once. -/
theorem sampleAt.unit_eq_randomSampleUnit {d : Nat} (hd : d < 2 ^ 32) :
    sampleAt.unit d = Random.sampleUnit d (2 ^ 32) := by
  set q : ℚ := (d : ℚ) / ((2 ^ 32 : ℕ) : ℚ)
  have hqdiv : q = Rat.divInt d (2 ^ 32 : ℕ) := Rat.natCast_div_eq_divInt _ _
  have hden : q.den ≤ 2 ^ 32 := by
    have h := Rat.den_dvd (d : ℤ) ((2 ^ 32 : ℕ) : ℤ)
    rw [← hqdiv] at h
    exact_mod_cast Int.le_of_dvd (by positivity) h
  have hnum : q.num.natAbs ≤ d := by
    rcases Nat.eq_zero_or_pos d with h0 | hpos
    · subst h0
      simp [q]
    · have h := Rat.num_dvd (d : ℤ) (b := ((2 ^ 32 : ℕ) : ℤ)) (by positivity)
      rw [← hqdiv] at h
      exact Nat.le_of_dvd hpos (by simpa using Int.natAbs_dvd_natAbs.mpr h)
  have hnonneg : ¬ q.num < 0 := not_lt.mpr (Rat.num_nonneg.mpr (by positivity))
  have hbound : q.num.natAbs ≤ 2 ^ 53 ∧ q.den ≤ 2 ^ 53 :=
    ⟨le_trans hnum (le_trans hd.le (by norm_num)), le_trans hden (by norm_num)⟩
  -- `Random.sampleUnit` takes the fast path of `HostFloat.ofRat`.
  have hrhs : Random.sampleUnit (α := Float) d (2 ^ 32) =
      Float.ofNat q.num.natAbs / Float.ofNat q.den := by
    simp only [Random.sampleUnit, show (2 : ℕ) ^ 32 ≠ 0 by norm_num, ↓reduceIte]
    change Numeric.HostFloat.ofRat q = _
    unfold Numeric.HostFloat.ofRat
    simp only [show (Numeric.HostFloat.format Float).fracWidth + 1 = 53 from rfl, hbound.1,
      hbound.2, decide_true, Bool.and_self, ↓reduceIte, hnonneg]
    rfl
  rw [hrhs]
  rcases Nat.eq_zero_or_pos d with h0 | hpos
  · subst h0
    have hq0 : q = 0 := by simp [q]
    rw [hq0]
    change sampleAt.unit 0 = Float.ofNat 0 / Float.ofNat 1
    have h : (sampleAt.unit 0).toBits = (Float.ofNat 0 / Float.ofNat 1).toBits := by decide
    calc sampleAt.unit 0
        = Numeric.Word.ofBits (Numeric.Word.toBits (sampleAt.unit 0)) :=
          (Numeric.Word.ofBits_toBits _).symm
      _ = Numeric.Word.ofBits (Numeric.Word.toBits (Float.ofNat 0 / Float.ofNat 1)) :=
          congrArg Numeric.Word.ofBits (congrArg UInt64.toBitVec h)
      _ = _ := Numeric.Word.ofBits_toBits _
  · have hnumpos : 0 < q.num.natAbs :=
      Int.natAbs_pos.mpr (Rat.num_ne_zero.mpr (by positivity))
    have hcast : ((q.num.natAbs : ℕ) : ℚ) = q.num := by
      rw [← Int.cast_natCast, Int.natAbs_of_nonneg (le_of_not_gt hnonneg)]
    have hval : ((q.num.natAbs : ℕ) : ℚ) / (q.den : ℚ) = q := by
      rw [hcast]
      exact Rat.num_div_den q
    have hl := unit_eq_randomSampleUnit.toModel_ofFloat_ofNat_div_ofNat hpos
      (le_trans hd.le (by norm_num)) (by positivity : 0 < 2 ^ 32) (by norm_num)
    have hr := unit_eq_randomSampleUnit.toModel_ofFloat_ofNat_div_ofNat hnumpos hbound.1
      q.den_pos hbound.2
    have heq :
        ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat (sampleAt.unit d) : Binary64) =
          ExecFloat.Binary.toModel (ExecFloat.Binary.ofFloat
            (Float.ofNat q.num.natAbs / Float.ofNat q.den) : Binary64) := by
      rw [hr, hval]
      exact hl
    calc sampleAt.unit d
        = ExecFloat.Binary.toFloat (ExecFloat.Binary.ofFloat (sampleAt.unit d) : Binary64) :=
          (ExecFloat.Binary.toFloat_ofFloat _).symm
      _ = ExecFloat.Binary.toFloat (ExecFloat.Binary.ofFloat
            (Float.ofNat q.num.natAbs / Float.ofNat q.den) : Binary64) :=
          by rw [Configured.Family.toModel_injective heq]
      _ = _ := ExecFloat.Binary.toFloat_ofFloat _

end Unit

/--
Build a tensor from `scheme` in row-major order: flat index `i` receives
`ofFloat (sampleAt scheme seed i)`. The element type and the shape are normally inferred
from the expected tensor type.
-/
def tensor {α : Type} [TorchLean.Storage α] [FromFloat α] {shape : Shape}
    (scheme : Scheme) (seed : Nat := 0) : Tensor α shape :=
  let limit : {limit : Float // limit = scheme.limit} := ⟨scheme.limit, rfl⟩
  Tensor.ofFlatFn fun i => ofFloat (sampleAt scheme seed i.val (limit := limit))

end Init
end TorchLean

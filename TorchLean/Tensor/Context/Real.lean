/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Numeric.InverseTrig.Real
public import TorchLean.Tensor.Context
public import TorchLean.Tensor.Erf
public import TorchLean.Tensor.Numeric.Frexp
public import Mathlib.Analysis.SpecialFunctions.Arcosh
public import Mathlib.Analysis.SpecialFunctions.Artanh
public import Mathlib.Analysis.SpecialFunctions.Arsinh
public import Mathlib.Analysis.SpecialFunctions.Log.Base
public import FloatLib.Floats.Formats.Flocq.Theory.Rounding.Core

/-!
# The real scalar dictionary

The noncomputable `Context ℝ` instance and its compatibility laws with Mathlib's real field. These
instances live apart from the general `Context` interface, so a caller can import that interface
without selecting the real scalar instance.

Alongside them are the real integral roundings, `Rounding ℝ` (`⌊x⌋`, `⌈x⌉`,
`FloatLib.Floats.Formats.Flocq.truncRound`, the nearest integer with ties to even, and C's `fmod`
as `TorchLean.fmod`), the real error function, `Erf ℝ` (`TorchLean.erf`), the real
cube root, `Cbrt ℝ` (`TorchLean.cbrt`), the real mantissa and exponent, `Frexp ℝ`
(`TorchLean.frexpMantissa` and `TorchLean.frexpExponent`, with `ldexp x n = x 2ⁿ`), and the exact
fused multiply-add, `FMA ℝ`.
-/

@[expose] public section

namespace TorchLean

/-- C's `fmod` over the reals: `x - y * trunc (x / y)`. At `y = 0` it's `x`, because Lean's `x / 0`
is `0`, where C99 F.9.7.1 (WG14 N1256) returns a NaN. -/
noncomputable def fmod (x y : ℝ) : ℝ := x - y * FloatLib.Floats.Formats.Flocq.truncRound (x / y)

/-- The real cube root: `x ^ (1 / 3)` from zero and `-(-x) ^ (1 / 3)` below zero. -/
noncomputable def cbrt (x : ℝ) : ℝ := if x < 0 then -(-x) ^ (1 / 3 : ℝ) else x ^ (1 / 3 : ℝ)

/-- The real integral roundings: `⌊x⌋`, `⌈x⌉`, truncation, the nearest integer with ties to even,
and `x - y * trunc (x / y)`. -/
noncomputable instance : Rounding ℝ where
  floor x := ⌊x⌋
  ceil x := ⌈x⌉
  trunc x := FloatLib.Floats.Formats.Flocq.truncRound x
  round x := FloatLib.Floats.Formats.Flocq.nearestEven x
  fmod := fmod

/-- The real error function. -/
noncomputable instance : Erf ℝ := ⟨erf⟩

/-- The real cube root. -/
noncomputable instance : Cbrt ℝ := ⟨cbrt⟩

/-- Full `Context` instance for `ℝ` (proof backend, noncomputable). -/
noncomputable instance : Context ℝ :=
  { decidableGT := Classical.decRel _, ratCast := Rat.cast,
    tan := Real.tan, exp2 := fun x => (2 : ℝ) ^ x, log2 := Real.logb 2, log10 := Real.logb 10,
    asinh := Real.arsinh, acosh := Real.arcosh, atanh := Real.artanh,
    expm1x := fun x => Real.exp x - 1 - x, mulDiv := fun x y z => x * y / z }

/-- The real mantissa and exponent of `torch.frexp`, and `ldexp x n = x 2ⁿ`. -/
noncomputable instance : Frexp ℝ where
  frexp x := (frexpMantissa x, frexpExponent x)
  ldexp x n := x * 2 ^ n

/-- The real fused multiply-add, `x y + z` exactly. -/
noncomputable instance : FMA ℝ := ⟨fun x y z => x * y + z⟩

/-- The real fused multiply-add is `x y + z`. -/
@[simp] theorem FMA.fma_real (x y z : ℝ) : FMA.fma x y z = x * y + z := rfl

/-- The real dictionary divides by a count as the field divides by its cast. -/
@[simp] theorem Context.divNat_real (x : ℝ) (n : Nat) : Algebraic.divNat x n = x / n := rfl

/-- The real dictionary has no differentiation metadata, so detaching a real number is the
identity. -/
@[simp] theorem Context.detach_real (x : ℝ) : Context.detach x = x := rfl

/-- The real dictionary's `expm1x` is `exp x - 1 - x`. -/
@[simp] theorem Context.expm1x_real (x : ℝ) : Context.expm1x x = Real.exp x - 1 - x := rfl

/-- The real dictionary is an unsupported quotient carrier, so it uses the ordinary operations. -/
theorem Numeric.QuotientArithmetic.supported_real :
    TorchLean.Numeric.QuotientArithmetic.supported (α := ℝ) = false := rfl

/-- The real dictionary uses Mathlib's field operations and has strictly positive tolerance. -/
instance : LawfulContext ℝ where
  add_eq _ _ := rfl
  mul_eq _ _ := rfl
  sub_eq _ _ := rfl
  div_eq _ _ := rfl
  neg_eq _ := rfl
  zero_eq := rfl
  one_eq := rfl
  lt_iff _ _ := Iff.rfl
  le_iff _ _ := Iff.rfl
  max_eq _ _ := rfl
  min_eq _ _ := rfl
  beq_iff _ _ := beq_iff_eq
  natCast_eq _ := rfl
  divNat_eq _ _ := rfl
  ratCast_eq _ := rfl
  abs_eq _ := rfl
  defaultEpsilon_pos := by
    show (0 : ℝ) < ((1 / 1000000 : ℚ) : ℝ)
    norm_num

end TorchLean

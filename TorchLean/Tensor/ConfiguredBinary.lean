/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Context
public import TorchLean.Tensor.Storage
public import FloatLib.Floats.Formats.BinaryInterchange.Configured
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals
public import FloatLib.Floats.Formats.BinaryInterchange.KernelPath.Compare
public import TorchLean.Tensor.ConfiguredBinary.InverseTrigonometric
public import TorchLean.Tensor.ConfiguredBinary.Elementary
public import TorchLean.Tensor.ConfiguredBinary.Frexp
public import TorchLean.Tensor.ConfiguredBinary.Complex
public import TorchLean.Tensor.ConfiguredBinary.Erf

/-!
# Configured binary scalars for TorchLean specifications

FloatLib owns the binary formats, representations, arithmetic, and elementary-function class. The
`Context` dictionary `configuredBinaryContext` makes those formats the scalars of TorchLean's
tensors and models. Select a format with `FloatLib.Floats.ExecFloat.Binary`, including
formats wider than binary64. The descriptor carries proofs that the exponent width is at least two,
the fraction width and bias are positive, and the bias is at most the encoding's largest finite
exponent field. Concrete valid widths discharge these requirements automatically, while
parameterized formats must provide the proofs.

Integer and rational casts round their exact value once in the destination format. The `pow`
field is FloatLib's `ExecFloat.Binary.pow`, the model operation lifted without converting through
a native `Float`. For an IEEE descriptor, `exp`, `log`, `log1p`, `expm1`, `expm1x` and `expMul`
are FloatLib's correctly rounded functions, and the last four round `log (1 + x)`, `exp x - 1`,
`exp x - 1 - x` and `exp x * w` once. Other descriptors use FloatLib's deterministic
approximations for `exp` and `log`, the compensated defaults for `log1p` and `expm1`, and
`expm1 x - x` for `expm1x`. These, like `sin`, `cos`, `sinh`, `cosh` and `tanh` in every format,
carry no accuracy theorem. `tan`, `exp2`, `log2`, `log10`, `asinh`, `acosh` and `atanh` are the
real functions rounded once to nearest even, with the special values of C99 Annex F
(`TorchLean.Tensor.ConfiguredBinary.Elementary`).

Dimension roots use the ordinary cast-then-root schedule unless the count overflows. That branch
rounds the exact rational square root, so a representable root is not lost with the cast.
Division by a count (`divNat`) rounds the exact quotient once without casting the count, so a
count beyond the format's precision or range is used exactly. The pullbacks of means divide each
entry the same way.

The operations in this instance use FloatLib's CPU software arithmetic. FloatLib's instances decide
`<` and `≤` through the exact comparison of the decoded values (`Model.compare`); compiled code
decides them on the two encodings by FloatLib's `KernelPath.compareCode` (`decidableLtFast`,
`decidableLeFast`), whose format constants `2 ^ k` it computes by a `UInt64` shift when `k < 64`
and by `Nat.pow` otherwise (`compareCodeFast`), and the elaborated instances stay FloatLib's.
Custom computations can select configured GPU arithmetic through `Kernel`. This dictionary alone
supplies neither that execution path nor a `LawfulContext` or trainer/checkpoint encoding.

At a configured format the registered operators (`TorchLean.Op`) use FloatLib's correctly rounded
division and square root, `Rounding` (FloatLib's integral rounding in each direction and C's `fmod`
from the exact IEEE remainder), FloatLib's power function, the `InverseTrig` instance of
`TorchLean.Tensor.ConfiguredBinary.InverseTrigonometric`, whose functions round the real
function once in an IEEE format, FloatLib's `rootn` as the cube root (IEEE 754-2019 `rootn(x, 3)`,
which in an IEEE format rounds the real cube root once at a finite input with a finite result),
its `nextUp` and `nextDown` in `nextafter`, and its exact `logB` and `scaleB` in `frexp`, which an
IEEE format of exponent width at least three has (`TorchLean.Tensor.ConfiguredBinary.Frexp`).
`hypot` is FloatLib's, which rounds the exact norm once, and `FMA` is its fused multiply-add,
which rounds the exact `x y + z` once. `ComplexFunctions` is FloatLib's `ExecComplex` functions:
in an IEEE format, at a finite argument, each part of the result is the part of an exact result
rounded once, and that exact result is the function's value up to the branch-cut conventions of
`TorchLean.Tensor.ConfiguredBinary.Complex`.
Flooring division (`Tensor.floorDivide`) runs `divFloorSchedule` with the format's rounded
operations and `Rounding` functions, which gives the floor of the IEEE quotient at an infinite
dividend. Over the reals the schedule computes `⌊a / b⌋` (`divFloorSchedule_real`). The `Erf`
instance is FloatLib's `Model.erf` to nearest even (`TorchLean.Tensor.ConfiguredBinary.Erf`), so
`Op.erf` and `Op.gelu .none` have rules there.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

-- On IEEE descriptors, TorchLean uses FloatLib's correctly rounded `exp` and `log`.
attribute [instance high] ExecFloat.Binary.CorrectlyRounded.mathFunctions

/-- Storage that compares configured scalars by their encodings, as saved reverse programs need.
Numerical equality is too coarse there: signed zeros and NaNs must keep their distinct storage
representations. -/
instance configuredBinaryStorage : Storage Value :=
  { instArrayStorage Value with decEq? := some inferInstance }

namespace ConfiguredBinary

/-- The square root of the count `n`: the root of the cast count, or, where the cast overflows,
FloatLib's exact rational root rounded once, since the root can be representable when the count is
not. That branch also covers custom exponent biases and finite encodings. -/
def sqrtNat (n : Nat) : Value :=
  let input := Model.ofRat format (n : Rat) (status := true)
  if input.status.overflow then
    ExecFloat.Binary.ofModel (Model.AlgebraicRounding.sqrtRat format false (n : Rat))
  else
    ExecFloat.Binary.ofModel (Model.sqrt input.value)

/-- `x` divided by the count `n`, without casting `n`. For an IEEE descriptor, a finite `x` and a
positive `n`, the exact quotient `value(x) / n` is rounded once to nearest-even, and a zero `x`
keeps its sign. The count `0` gives `x / 0`, a nonfinite `x` over a positive `n` gives `x / 1`,
and the result carries no exception status. -/
def divNat (x : Value) (n : Nat) : Value :=
  if n = 0 then x / ExecFloat.Binary.ofModel (Model.ofRat format 0) else
    match ExecFloat.Binary.toRat? x with
    | some q => if q = 0 then x else ExecFloat.Binary.ofRat (q / n)
    | none => x / ExecFloat.Binary.ofModel (Model.ofRat format 1)

end ConfiguredBinary

/-- FloatLib's integral rounding in each direction, with ties to even for `round`, and C's `fmod`
from FloatLib's exact IEEE remainder. -/
instance configuredBinaryRounding : Rounding Value where
  floor x := ExecFloat.Binary.roundToIntegral x .down
  ceil x := ExecFloat.Binary.roundToIntegral x .up
  trunc x := ExecFloat.Binary.roundToIntegral x .towardZero
  round x := ExecFloat.Binary.roundToIntegral x .nearest
  fmod := fmodSchedule (ExecFloat.Binary.remainder · ·) ExecFloat.Binary.isZero
    ExecFloat.Binary.signBit ExecFloat.Binary.copySign

namespace ConfiguredBinary

/-- `2 ^ k`, by a `UInt64` shift when `k < 64`. -/
def compareCodeFast.twoPow (k : Nat) : Nat :=
  if k < 64 then ((1 : UInt64) <<< k.toUInt64).toNat else 2 ^ k

/-- `twoPow` is the power of two. -/
theorem compareCodeFast.twoPow_eq (k : Nat) : twoPow k = 2 ^ k := by
  unfold twoPow
  split
  · rw [UInt64.toNat_shiftLeft]
    simp only [UInt64.toNat_one, Nat.toUInt64_eq, UInt64.toNat_ofNat']
    rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 64), Nat.mod_eq_of_lt (by omega : k < 64),
      Nat.one_shiftLeft, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) (by omega))]
  · rfl

/-- FloatLib's `KernelPath.compareCode`, the comparison of two encodings as a number (`0` less,
`1` equal, `2` greater, `3` unordered), with the format's constants `2 ^ k` computed by a `UInt64`
shift when `k < 64` and by `Nat.pow` otherwise (`twoPow`; binary128's `2 ^ 127` and `2 ^ 112`).
Compiled code computes a `Nat` power or shift through the runtime's big-number code, about 100 ns
each, and `KernelPath.compareCode` computes the constants again at each call. -/
def compareCodeFast (format : FloatFormat) (a b : Nat) : Nat :=
  let signPos := format.expWidth + format.fracWidth
  let top := compareCodeFast.twoPow signPos
  let expTop := compareCodeFast.twoPow format.expWidth
  let fracTop := compareCodeFast.twoPow format.fracWidth
  let maxFinite := match format.encoding with
    | .ieee => (expTop - 2) * fracTop + (fracTop - 1)
    | .finiteMaxNaN => (expTop - 1) * fracTop + (fracTop - 1 - 1)
    | .finiteUnsignedZero | .finite => (expTop - 1) * fracTop + (fracTop - 1)
  let infMagnitude := match format.encoding with
    | .ieee => (expTop - 1) * fracTop
    | .finiteMaxNaN | .finiteUnsignedZero | .finite => top
  let nanFlag (sign magnitude : Nat) :=
    (1 - (1 - (magnitude - maxFinite + KernelPath.negZeroNaN format * (sign - magnitude)))) *
      (1 - (1 - (magnitude - infMagnitude + (infMagnitude - magnitude))))
  let key (sign magnitude : Nat) := top + magnitude - 2 * sign * magnitude
  let sa := a >>> signPos
  let sb := b >>> signPos
  let ua := a &&& (top - 1)
  let ub := b &&& (top - 1)
  bif Nat.beq (nanFlag sa ua + nanFlag sb ub) 0 then
    let ka := key sa ua
    let kb := key sb ub
    1 + (1 - (1 - (ka - kb))) - (1 - (1 - (kb - ka)))
  else 3

/-- Compiled code compares encodings by `compareCodeFast`. -/
@[csimp] theorem compareCode_eq_compareCodeFast :
    @KernelPath.compareCode = @compareCodeFast := by
  funext format a b
  simp only [KernelPath.compareCode, KernelPath.compareKey, KernelPath.nanFlag,
    KernelPath.nonFinite, KernelPath.infFlag, KernelPath.signPos, KernelPath.magnitudeMask,
    KernelPath.maxFinite, KernelPath.infMagnitude, FloatFormat.maxFiniteExpField,
    FloatFormat.Encoding.maxFiniteExponent, FloatFormat.maxFiniteFracField,
    FloatFormat.fracMaskNat, FloatFormat.expAllOnesNat, compareCodeFast,
    compareCodeFast.twoPow_eq, Bool.rec_eq, Bool.cond_eq_ite]
  cases format.encoding <;> rfl

/-- `x < y` when FloatLib's comparison of the encodings gives "less". -/
theorem lt_iff_compareCode (x y : Value) :
    x < y ↔ KernelPath.compareCode format (ExecFloat.Binary.toNatBits x)
      (ExecFloat.Binary.toNatBits y) = 0 := by
  rw [ExecFloat.Binary.lt_iff_compareLess, ExecFloat.compareLess,
    ExecFloat.Binary.compare_eq_compare_toModel, ← KernelPath.compareCode_eq,
    KernelPath.decodeOrdering_beq_lt, Nat.beq_eq]
  rfl

/-- `x ≤ y` when FloatLib's comparison of the encodings gives "less" or "equal". -/
theorem le_iff_compareCode (x y : Value) :
    x ≤ y ↔ KernelPath.compareCode format (ExecFloat.Binary.toNatBits x)
      (ExecFloat.Binary.toNatBits y) ≤ 1 := by
  rw [ExecFloat.Binary.le_iff_compareLessEqual, ExecFloat.compareLessEqual,
    ExecFloat.Binary.compare_eq_compare_toModel, ← KernelPath.compareCode_eq, ← Nat.ble_eq]
  unfold ExecFloat.Binary.toNatBits
  generalize KernelPath.compareCode .. = c
  rcases c with _ | _ | _ | c <;> rfl

/-- `x < y` decided on the encodings by `KernelPath.compareCode`. -/
def decidableLtFast (x y : Value) : Decidable (x < y) :=
  decidable_of_iff _ (lt_iff_compareCode x y).symm

/-- `x ≤ y` decided on the encodings by `KernelPath.compareCode`. -/
def decidableLeFast (x y : Value) : Decidable (x ≤ y) :=
  decidable_of_iff _ (le_iff_compareCode x y).symm

/-- Compiled code decides `x < y` by `decidableLtFast`. -/
@[csimp] theorem instDecidableLtFamily_eq_decidableLtFast :
    @ExecFloat.Binary.instDecidableLtFamily = @decidableLtFast := by
  funext format plan code codec x y
  exact Subsingleton.elim _ _

/-- Compiled code decides `x ≤ y` by `decidableLeFast`. -/
@[csimp] theorem instDecidableLeFamily_eq_decidableLeFast :
    @ExecFloat.Binary.instDecidableLeFamily = @decidableLeFast := by
  funext format plan code codec x y
  exact Subsingleton.elim _ _

/--
C's `nextafter`, which `torch.nextafter` (PyTorch 2.8 docs) and StableHLO's `next_after` follow: a
quiet NaN (the sum of the operands) where either is a NaN, `y` where `x == y` (so
`nextafter (-0) (+0)` is `+0`), and otherwise FloatLib's IEEE 754-2019 `nextUp` or `nextDown` of
`x` toward `y`, subnormals included.

We wrote it by hand from C99 7.12.11.3 (WG14 N1256), and its NaN result `x + y` is the one glibc's
`nextafterf` returns. PyTorch 2.8.0's CPU kernel calls `std::nextafter` in its scalar loop and
SLEEF's `nextafter` in the vectorized loop it runs on AVX2 and AVX-512 CPUs.
-/
def nextafter (x y : Value) : Value :=
  if ExecFloat.Binary.isNaN x || ExecFloat.Binary.isNaN y then x + y
  else if x == y then y
  else if x < y then ExecFloat.Binary.nextUp x else ExecFloat.Binary.nextDown x

end ConfiguredBinary

/-- FloatLib's `rootn x 3`, IEEE 754-2019 `rootn(x, 3)`: in an IEEE format, at a finite input
with a finite result, the real cube root rounded once (`toReal_rootn_eq_roundAt`). -/
instance configuredBinaryCbrt : Cbrt Value := ⟨(ExecFloat.Binary.rootn · 3)⟩

/-- C's `nextafter`, `ConfiguredBinary.nextafter`. -/
instance configuredBinaryNextAfter : NextAfter Value := ⟨ConfiguredBinary.nextafter⟩

/-- IEEE 754-2019's `fusedMultiplyAdd` (5.4.1), FloatLib's selected kernel `ExecFloat.fma`, whose
capability computes FloatLib's `Configured.Spec.fma` (`ConfiguredBinary.toModel_fma`): the exact
`x × y + z` rounded once to nearest-even (`ConfiguredBinary.toReal_fma`), and a NaN where an
operand is one or where an infinity meets a zero in the product or opposite infinities meet in
the sum (7.2). The reference itself computes the same words through FloatLib's model. -/
instance configuredBinaryFMA : FMA Value := ⟨ExecFloat.fma⟩

namespace ConfiguredBinary

/-- The configured fused multiply-add decodes to FloatLib's `Model.Spec.fma` of the decoded
operands. -/
theorem toModel_fma (x y z : Value) :
    ExecFloat.Binary.toModel (FMA.fma x y z) =
      Model.Spec.fma (ExecFloat.Binary.toModel x) (ExecFloat.Binary.toModel y)
        (ExecFloat.Binary.toModel z) := by
  change ExecFloat.Binary.toModel (ExecFloat.fma x y z) = _
  rw [ExecFloat.Proof.fma_eq_spec, ExecFloat.Spec.fma, ExecFloat.Fma.spec,
    ExecFloat.Capability.HasSpec.spec_eq (spec := Configured.Spec.fma)]
  simp [Configured.Spec.fma, ExecFloat.Binary.toModel, Configured.Family.toModel]

/-- In an IEEE format, a finite fused multiply-add is the exact `x y + z` rounded once to
nearest-even. -/
theorem toReal_fma (x y z : Value) (hresult : ExecFloat.Binary.isFinite (FMA.fma x y z) = true)
    (hformat : format.isIEEE = true) :
    ExecFloat.Binary.toReal (FMA.fma x y z) = Model.roundAt format
      (ExecFloat.Binary.toReal x * ExecFloat.Binary.toReal y + ExecFloat.Binary.toReal z) := by
  have h := Model.toReal_fma_eq_roundAt (ExecFloat.Binary.toModel x)
    (ExecFloat.Binary.toModel y) (ExecFloat.Binary.toModel z) hformat
    (by simpa only [ExecFloat.Binary.isFinite, toModel_fma, ← Model.Proof.fma_eq_spec]
      using hresult)
  simpa only [ExecFloat.Binary.toReal, toModel_fma, ← Model.Proof.fma_eq_spec] using h

end ConfiguredBinary

/-- FloatLib's complete interchange word of `format.bitWidth` bits, a bijection with the values. -/
instance configuredBinaryBits : Bits Value where
  toBits_ofBits b := congrArg Model.bits (ExecFloat.Binary.toModel_ofModel ⟨b⟩)

/--
The `Context` of any configured binary format, as a tensor and model scalar.

The default safeguard is the class default, the rational `1 / 1000000` rounded once by `ratCast`,
which the instance writes out because it checks that rounding for zero. A coarse format that
rounds it to zero uses its smallest positive subnormal (encoding word `1`): exponent width `3` and
fraction width `2` give `1/16`, and the minimal default-bias format with widths `2` and `1` gives
`1/2`. Such a large safeguard can materially change a guarded formula. It is a nonzero default,
neither machine epsilon nor an error bound, and callers should choose tolerances for their format
and problem.
-/
instance configuredBinaryContext : Context Value where
  natCast n := ExecFloat.Binary.ofModel (Model.ofRat format (n : Rat))
  ratCast value := ExecFloat.Binary.ofModel (Model.ofRat format value)
  sqrtNat := ConfiguredBinary.sqrtNat
  divNat := ConfiguredBinary.divNat
  pow := ExecFloat.Binary.pow
  defaultEpsilon :=
    let candidate : Value := ExecFloat.Binary.ofModel
      (Model.ofRat format (1 / 1000000 : Rat))
    if ExecFloat.Binary.isZero candidate then ExecFloat.Binary.ofNatBits 1 else candidate
  decidableGT := fun x y => inferInstanceAs (Decidable (x > y))
  log1p x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.logp1 x
    else Numeric.log1p x
  expm1 x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expm1 x
    else Numeric.expm1 x
  expm1x x := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expm1x x
    else Numeric.expm1 x - x
  expMul x w := if format.isIEEE then ExecFloat.Binary.CorrectlyRounded.expMul x w
    else MathFunctions.exp x * w
  mulDiv := Numeric.mulDiv
  copysign := ExecFloat.Binary.copySign
  hypot := ExecFloat.Binary.hypot
  isNaN := ExecFloat.Binary.isNaN
  isInf := ExecFloat.Binary.isInfinite
  quietNaN x := ExecFloat.Binary.ofModel (Model.quietNaN (ExecFloat.Binary.toModel x))
  tan := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.tan
  exp2 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.exp2
  log2 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    (ConfiguredBinary.Elementary.logb 2 ·)
  log10 := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    (ConfiguredBinary.Elementary.logb 10 ·)
  asinh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.asinh
  acosh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.acosh
  atanh := ExecFloat.ModelCodec.liftUnary (Model := Model format) (plan := plan)
    ConfiguredBinary.Elementary.atanh

namespace ConfiguredBinary

/-- A configured power decodes to `Model.pow` of the decoded operands. -/
theorem toModel_hPow (base exponent : Value) :
    ExecFloat.Binary.toModel (base ^ exponent : Value) =
      Model.pow (ExecFloat.Binary.toModel base) (ExecFloat.Binary.toModel exponent) :=
  ExecFloat.Binary.toModel_pow base exponent

/-! ## Correctly rounded transcendentals

Operators reach these functions through their `Context`. For an IEEE descriptor, each is
FloatLib's correctly rounded function. -/

/-- The exponential is FloatLib's correctly rounded one. -/
theorem exp_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    MathFunctions.exp (self := Context.toMathFunctions) x =
      ExecFloat.Binary.CorrectlyRounded.exp x :=
  ExecFloat.Binary.CorrectlyRounded.mathFunctions_exp_of_isIEEE x

/-- The logarithm is FloatLib's correctly rounded one. -/
theorem log_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    MathFunctions.log (self := Context.toMathFunctions) x =
      ExecFloat.Binary.CorrectlyRounded.log x :=
  ExecFloat.Binary.CorrectlyRounded.mathFunctions_log_of_isIEEE x

/-- `log1p` is FloatLib's correctly rounded `logp1`, which rounds `log (1 + x)` once. -/
theorem log1p_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.log1p x = ExecFloat.Binary.CorrectlyRounded.logp1 x :=
  ite_eq_left hformat

/-- `expm1` is FloatLib's correctly rounded one, which rounds `exp x - 1` once. -/
theorem expm1_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.expm1 x = ExecFloat.Binary.CorrectlyRounded.expm1 x :=
  ite_eq_left hformat

/-- `expm1x` is FloatLib's correctly rounded one, which rounds `exp x - 1 - x` once. -/
theorem expm1x_of_isIEEE (hformat : format.isIEEE = true) (x : Value) :
    Context.expm1x x = ExecFloat.Binary.CorrectlyRounded.expm1x x :=
  ite_eq_left hformat

/-- `expMul` is FloatLib's `expMul`, which rounds `exp x * w` once. -/
theorem expMul_of_isIEEE (hformat : format.isIEEE = true) (x w : Value) :
    Context.expMul x w = ExecFloat.Binary.CorrectlyRounded.expMul x w :=
  ite_eq_left hformat

end ConfiguredBinary

end TorchLean

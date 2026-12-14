/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Numeric
public import TorchLean.Tensor.Numeric.Quotient
public import TorchLean.Tensor.Numeric.InverseTrig
public import TorchLean.Tensor.Op.Pointwise
public import FloatLib.Floats.Formats.BinaryInterchange.Algebraic.Rounding.SqrtRuntime
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Algebraic.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Operations.Runtime
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.CorrectlyRounded
public import FloatLib.Floats.Formats.BinaryInterchange.Configured.Expm1x

/-!
# `Context α`: the scalar interface for models and proofs

TorchLean is designed to be *scalar-polymorphic*: the same model/layer definitions can be
instantiated over many numeric backends:

- `Float` (fast binary64 execution with a logical model and a separate native boundary),
- FloatLib configured binary values, with the exponent and fraction widths selected in their type
  (import `TorchLean.Tensor.ConfiguredBinary` for their adapters),
- `Float32`, FloatLib's rounded-real model `NF β fexp rnd` and the scoped rationals `ℚ`,
- complex numbers `TorchLean.ComplexScalar α` and the dual numbers `TorchLean.Dual α`, nested as
  `Dual.Nested α n`,
- `ℝ` (proof-level mathematics).

No interval type has a `Context` instance: IBP and CROWN bound tensors by boxes of endpoint
tensors over one of these scalars (`TorchLean.CROWN.Box`).

With the scalar as a parameter, each layer and model has one definition for execution, proofs and
verification bounds, and the scalar instance determines its numerical meaning. We move between
these uses on one model: execute it, state its proof-level contract, then compute verification
bounds. Rewriting the model for each use would be error-prone, and separate copies would drift
apart. Cross-checks compare one shared definition at different scalars. `Context α` is larger
than a minimal arithmetic interface, and in exchange no architecture is duplicated across
execution, proof and verification code.

Related work:

- Bezanson et al., "Julia: A Fresh Approach to Numerical Computing" (generic numeric code across
  many scalar types, with performance from specialization): https://arxiv.org/abs/1411.1607
- Spitters and van der Weegen, "Type classes for mathematics in type theory" (typeclass-based
  algebraic interfaces for reusable formalization and instances):
  https://doi.org/10.1017/S0960129511000119
- Elliott, "The Simple Essence of Automatic Differentiation" (one abstract formulation specialized
  to multiple concrete semantics/representations): https://arxiv.org/abs/1804.00746

Our `Context α` is the same engineering pattern in a Lean setting: one model/layer definition, many
scalar interpretations, and stated tradeoffs about semantics.

To make this practical, we collect the numeric operations required by neural networks into the
typeclass `Context α`. It is broader than a standard algebraic structure: it bundles arithmetic,
ordering, and the common transcendental functions (exp/tanh/log/sqrt) of activations and losses.
It is built on `Algebraic α`, the arithmetic, comparisons, casts, division by a count, absolute
value and floating-point classification, and an operation that needs nothing more, such as a sum,
a mean or an extremum, requires only `Algebraic α`.

## Notes

- Many spec definitions assume `[Context α]`, or `[Algebraic α]` where they use no elementary
  function, so they can be reused at multiple dtypes.
- The theorems about exact semantics use the scalar `ℝ`.
- `TorchLean.Algebraic.decidableGT` is included so executable code can decide comparisons (e.g.
  ReLU / argmax). The derived global `DecidableRel` instance has low priority so native decision
  procedures win.
- `LawfulContext α` (below) records when an `Algebraic` dictionary agrees with a Mathlib ordered
  field on `α`.
- The `ℝ` context dictionary lives in `TorchLean.Tensor.Context.Real` and the opt-in
  rational one in `TorchLean.Tensor.Context.Rational`. FloatLib's shared
  elementary-function class already imports real analysis. Selecting a context adds no accuracy
  theorem for finite-precision arithmetic.
- For executable examples, `TorchLean.Context.isGreater` converts `x > y` into a printable `Bool`.
- `TorchLean.Algebraic.isZero` includes differentiation metadata, unlike the primal-only comparisons
  of dual numbers. Composite carriers lift this test through every component.
- `TorchLean.Algebraic.weightedMul w v` is `w * v`, and `0` where `w` is zero by `isZero`, which
  drops a zero-weight term of a weighted sum of logarithms (`Loss.weightedLog`).
  `TorchLean.Algebraic.square x` is `x * x`. Both are differentiation hooks, as `mulDiv` is: a
  carrier that keeps the defaults differentiates them through its `*`, so dual numbers override
  both. They test the weight of each product of the product rule of `weightedMul` separately, and
  give `square` the tangent of `Op.square`'s rule.
- `Context` requires neither a linear order nor agreement between its comparisons and those of the
  reals. Binary formats leave a NaN unordered, and `TorchLean.ComplexScalar α` compares real parts.
- The functions PyTorch adds to `MathFunctions` (`copysign`, `isNaN` and `isInf` of `Algebraic`,
  and `tan`, `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh` and `hypot` of `Context`) are
  fields whose defaults are formulas in the other fields. `Float` and `Float32` replace every one,
  the transcendental ones with the C library's functions. Configured binary formats replace every
  one, `tan` to `atanh` with the real functions rounded once. `ℝ` replaces the transcendental ones
  with Mathlib's, and dual numbers replace every one by the chain rule over their scalar's
  functions. FloatLib's rounded reals `NF` and the rational fragment keep the defaults, and
  `ComplexScalar α` replaces only `tan`, `asinh` and `acosh`. Each step of a default formula rounds
  in a rounded type: `log2` and `log10` can miss the exact result at a power of their base and
  `exp2` at an integer, `x * x` in `asinh`, `acosh` and `hypot` can overflow where the result is
  representable, and `asinh` loses a small `x` in `|x| + √(x² + 1)`. Over `ℚ` the defaults inherit
  the rational dictionary's placeholder transcendentals.
- `quietNaN` makes a signaling NaN quiet and returns every other value, as IEEE 754-2019 requires
  of an operation that returns a NaN operand, such as `Context.maximum`. Its default, the
  identity, is right for a scalar type without signaling NaNs, Lean's `Float` and `Float32`
  included: their model has one NaN, which is quiet. FloatLib binary formats set the quiet bit.
- `extremaTie x y r` is the result of `Context.maximum` or `Context.minimum` of `x` and `y` when
  neither operand wins strictly (equal operands or a NaN) and `r` is the value chosen. Its default
  is `r`. Dual numbers keep `r`'s primal and average the two tangents, the tie rule of their `max`
  and `min`.
- `Rounding` supplies `floor`, `ceil`, `trunc`, `round` with ties to even and C's `fmod`. It is a
  separate class, so a scalar type without these operations, such as `ComplexScalar α`, has none of
  the operators that need them. `Float` and `Float32` share `TorchLean.Numeric.HostFloat.rounding`,
  built on C's `floor`, `ceil` and `round` and FloatLib's exact IEEE remainder. We wrote it by
  hand from the C99 committee draft WG14 N1256: C's `round` is its 7.12.9.6, and `fmodSchedule`
  follows the `fmod` that F.9.7.1 builds from `remainder`. `Erf`, the error function, is optional
  in the same way.
-/

@[expose] public section

namespace TorchLean

open FloatLib.Numerics (MathFunctions)

/-- The algebraic part of the scalar interface: arithmetic, comparisons, the casts, division by a
count, the absolute value, the floating-point classification of `isNaN` and `isInf`, and the
range-aware `addSub` and `mulDiv`. None of it needs an elementary function, so an operation built
from these alone, such as a sum, a mean, an extremum or a movement of entries, requires only
`Algebraic α`. `Context α` adds the elementary functions. -/
class Algebraic (α : Type) extends
  Inhabited α, One α, Zero α,
  Add α, Sub α, Mul α, Div α, Neg α, Max α, Min α,
  BEq α, LT α, LE α, -- For ordering
  NatCast α, RatCast α, Numeric.QuotientArithmetic α where
  /--
  Convert a rational constant using the backend's arithmetic.

  The default casts its numerator and denominator separately. Native `Float`, `Float32`, and
  configured binary backends override this to round the exact fraction, avoiding overflow in
  either intermediate integer cast.
  -/
  ratCast value :=
    let numerator : α := match value.num with
      | .ofNat n => (n : α)
      | .negSucc n => -((n + 1 : Nat) : α)
    numerator / (value.den : α)
  /-- The absolute value. In a binary format it clears the sign bit, so `abs (-0) = 0` and the
  absolute value of a NaN is a NaN. `Context α` merges it with `MathFunctions.abs`. -/
  abs : α → α
  /-- `x` divided by the count `n`. The default divides by the cast count, which in a lawful
  context is field division by the cast count (`LawfulContext.divNat_eq`). Binary backends round
  the exact quotient once, so no count is rounded or overflows first, and divide by zero at the
  count zero. The result is a value, without exception status. -/
  divNat (x : α) (n : Nat) : α := x / (n : α)
  /-- Test for zero including differentiation metadata.

  Ordinary scalars use Boolean equality. Dual and compound scalars must inspect every component:
  a zero primal with a nonzero tangent is not a constant zero in a differentiated expression. -/
  isZero (value : α) : Bool := value == 0
  /-- `weight * value`, and `0` where `weight` is zero by `isZero`, even where `value` is infinite
  or NaN. Dual numbers apply it to each product of the product rule: the primal is
  `weightedMul w v` and the tangent `weightedMul w' v + weightedMul w v'`, so a weight with a zero
  primal and a nonzero tangent has the primal `0` and the tangent `w' v`. -/
  weightedMul (weight value : α) : α := if isZero weight then 0 else weight * value
  /-- The safeguard constant that guarded formulas use by default. It is not machine epsilon. The
  default is the rational `1 / 1000000` through `ratCast`, so a backend whose rational casts round
  the exact fraction rounds it once. A configured binary format writes the same fraction out, since
  it checks its rounding for zero and takes its smallest positive value there. -/
  defaultEpsilon : α := Rat.cast (1 / 1000000 : Rat)
  /-- The unit of a 32-bit draw `d`, the fraction `d / 2^32` rounded as `ratCast` rounds it, for
  every draw `d < 2^32`, computed without forming the rational: `Random.sampleUnit` takes it
  (`Random.sampleUnit_eq_sampleUnitFast`), so the uniform, Bernoulli and normal draws do. The
  default casts the fraction; binary64 divides the draw by `2^32` in binary64
  (`Numeric.HostFloat.unitDraw`), which rounds the fraction once. -/
  unitDraw : {unit : Nat → α //
      ∀ d, d < 2 ^ 32 → unit d = Rat.cast ((d : Rat) / ((2 ^ 32 : Nat) : Rat))} :=
    ⟨fun d => Rat.cast ((d : Rat) / ((2 ^ 32 : Nat) : Rat)), fun _ _ => rfl⟩
  /-- Decision procedure for the scalar type's strict order. -/
  decidableGT : DecidableRel (· > · : α → α → Prop)
  /--
  Remove differentiation metadata from a scalar at a `detach` boundary.

  Ordinary numeric carriers leave this as `none`, so detaching a tensor can reuse its storage.
  A carrier such as `Dual α` supplies a map that keeps the primal value and clears its tangents.
  A reverse pass over dual numbers needs it, since cutting the tape edge alone would leave the
  detached value's forward tangent available to later operations.
  -/
  detach? : Option (α → α) := none
  /--
  The value `y` with the differentiation metadata of `x`, at a straight-through boundary
  (`Op.straightThrough`).

  Ordinary numeric carriers leave this as `none`, so the boundary is `y` itself and can reuse its
  storage. `Dual α` supplies a map that keeps the primal value of `y` and takes the tangents of
  `x`, so the tangent rule of the boundary is the encoder's.
  -/
  straightThrough? : Option (α → α → α) := none
  /-- The magnitude of `x` with the sign of `y`. The default tests `0 > y`, so it gives `|x|` when
  `y` is a zero or a NaN of either sign. IEEE formats copy the sign bit. -/
  copysign (x y : α) : α :=
    letI : DecidableRel ((· > ·) : α → α → Prop) := decidableGT
    if 0 > y then -abs x else abs x
  /-- Whether `x` is a NaN, by default whether `x == x` fails. -/
  isNaN (x : α) : Bool := !(x == x)
  /-- Whether `x` is an infinity, by default whether `x == x` holds and `x - x == 0` fails. -/
  isInf (x : α) : Bool := x == x && !(x - x == 0)
  /-- `x` with a signaling NaN made quiet and every other value unchanged. The default is the
  identity, which suits a scalar type without signaling NaNs. -/
  quietNaN (x : α) : α := x
  /-- The tie rule of an extremum: `extremaTie x y r` is the result when neither `x` nor `y` wins
  strictly (equal operands or a NaN) and `r` is the value chosen. The default returns `r`. -/
  extremaTie : α → α → α → α := fun _ _ r => r
  /-- `x + y - z`, by default `Numeric.addSub`: where the checked sum or difference of
  `QuotientArithmetic` loses range, as where `x + y` overflows before `z` cancels it, the binary
  formats round the exact value once. `ComplexScalar α` and `Dual α` apply it to each real part
  and coefficient, so a part that loses range is recomputed and the others are kept. Dual numbers
  over a scalar without checked arithmetic sum the three terms of the tangent of `mulDiv` with
  it. -/
  addSub (x y z : α) : α := Numeric.addSub x y z
  /-- `a * b / c` in two roundings, the product of `Numeric.mulDivFactors abs a b c`: `a / c * b`
  or `a * (b / c)`, dividing by `c` the larger of `|a|` and `|b|` where `|c| > 1` and the smaller
  elsewhere, so that the quotient stays in range where `a`, `b`, `c` and the exact `a b / c` are
  normal and at most the largest finite value `M`, which `a * (b / c)` and `a / c * b` alone each
  miss at some such operands. The second rounding can still overflow there: in binary64,
  `M / 3 * 3` is `∞`, since `M / 3` rounds up. The binary formats compute `Numeric.mulDiv`, which
  rounds the exact `a b / c` once where the quotient or the product leaves the normal range, so
  where `a`, `b`, `c` and `a b / c` are normal and `|a b / c| ≤ M` the result is finite and within
  relative error `5u + 3u²` of `a b / c` at unit roundoff `u`
  (`Roundoff.isFinite_and_mixedError_mulDiv`).
  Differentiation carriers supply the range-aware tangent `mulDiv a' b c + mulDiv a b' c -
  mulDivSquare c' a b c`. -/
  mulDiv (a b c : α) : α :=
    letI : DecidableRel ((· > ·) : α → α → Prop) := decidableGT
    let (x, y) := Numeric.mulDivFactors abs a b c
    x * y
  /-- `x * x`, the value of `Op.square`. Differentiation carriers give it the tangent
  `mulDiv x x' (1 / 2)` of `Op.square`'s rule (`Tensor.squareBackward`), which rounds `2 x x'`
  once where the product rule rounds `x' x` and `x x'` each: in binary64 at `x = 1 / 2` and
  `x' = 2^-1074` the product rule gives the tangent `0` and `square` gives `2^-1074`. -/
  square (x : α) : α := x * x

/-- The full scalar interface required by spec-level tensors and models: `Algebraic α`, FloatLib's
elementary functions (`MathFunctions`, whose `abs` is `Algebraic.abs`), a total power and the
functions derived from them. -/
class Context (α : Type) extends Algebraic α, MathFunctions α, Pow α α where
  /-- Construct a square-root constant from a natural count.

  The default takes the square root after casting. Binary backends retain that path when the cast
  does not overflow, but use FloatLib's exact rational-root algorithm otherwise. A dimension can
  exceed the scalar range even when its square root is representable. -/
  sqrtNat (value : Nat) : α := MathFunctions.sqrt (value : α)
  /-- Branch-stable sigmoid. Differentiation carriers apply its complete weighted chain rule. -/
  sigmoid : α → α :=
    letI : DecidableRel ((· > ·) : α → α → Prop) := decidableGT
    Numeric.sigmoid
  /-- `log(1 + x)`, rounded once in configured IEEE formats and by default compensated for
  rounding in the addition. Differentiation carriers supply its analytic chain rule. -/
  log1p : α → α := Numeric.log1p
  /-- `exp x - 1`, rounded once in configured IEEE formats. The default compensates for rounding in
  the exponential when `|x| < 1` and otherwise subtracts `1` from the rounded `exp x`, rounding
  twice (`Float`'s `expm1 1` is one ulp below the correctly rounded value). Differentiation carriers
  supply its analytic chain rule. -/
  expm1 : α → α :=
    letI : DecidableRel ((· > ·) : α → α → Prop) := decidableGT
    Numeric.expm1
  /-- `exp x - 1 - x`, about `x ^ 2 / 2` near zero. Configured IEEE formats and the native `Float`
  and `Float32` contexts round it once with FloatLib's `expm1x`. The default `expm1 x - x` loses
  relative accuracy as `|x|` shrinks, because the result is about `|x| / 2` times either term.
  Differentiation carriers supply its chain rule, the tangent `expm1 x * x'`. -/
  expm1x : α → α := fun x => expm1 x - x
  /-- `exp x * w`. Differentiation carriers use it for the tangents of `exp` and `expm1`, and
  `Op.exp` and `Op.expm1` for their pullbacks. The default multiplies the rounded exponential. A
  backend that rounds the product once keeps it finite when `exp x` alone overflows, and zero when
  `w` is. It can also overflow where the default does not: in binary32 with `x = 3 * 2^-26` and the
  largest finite `w`, the exponential rounds to one and the default returns `w`, while the exact
  product is above the overflow threshold, so its correct rounding is infinity. -/
  expMul (x w : α) : α := MathFunctions.exp x * w
  /-- Tangent, by default `sin x / cos x`, three rounded operations in a rounded type. -/
  tan (x : α) : α := MathFunctions.sin x / MathFunctions.cos x
  /-- `2 ^ x`, by default `exp (x * log 2)`. In a rounded type the product rounds first and the
  exponential turns that rounding into a relative error growing with `|x|`, so an exact power of
  two can be missed. -/
  exp2 (x : α) : α := MathFunctions.exp (x * MathFunctions.log (1 + 1))
  /-- Base-two logarithm, by default `log x / log 2`, which in a rounded type can miss the exact
  result at a power of two. -/
  log2 (x : α) : α := MathFunctions.log x / MathFunctions.log (1 + 1)
  /-- Base-ten logarithm, by default `log x / log 10`, which in a rounded type can miss the exact
  result at a power of ten. -/
  log10 (x : α) : α := MathFunctions.log x / MathFunctions.log ((10 : Nat) : α)
  /-- Inverse hyperbolic sine, by default `log (|x| + √(x² + 1))` with the sign of `x` given by
  `copysign`, so a zero keeps its sign where `copysign` reads it. In a rounded type `x²` can
  overflow where the result is representable, and the sum loses a small `x`. -/
  asinh (x : α) : α :=
    copysign (MathFunctions.log (abs x + MathFunctions.sqrt (x * x + 1))) x
  /-- Inverse hyperbolic cosine, by default `log (x + √(x² - 1))`. In a rounded type `x²` can
  overflow where the result is representable, and `x² - 1` cancels near one. -/
  acosh (x : α) : α := MathFunctions.log (x + MathFunctions.sqrt (x * x - 1))
  /-- Inverse hyperbolic tangent, by default `(log1p x - log1p (-x)) / 2`, three rounded
  operations after the two logarithms. -/
  atanh (x : α) : α := (log1p x - log1p (-x)) / (1 + 1)
  /-- `√(x² + y²)`, by default computed as written, which can overflow or underflow in a binary
  format where the result is representable. The binary formats round the exact value once. -/
  hypot (x y : α) : α := MathFunctions.sqrt (x * x + y * y)

/--
Rounding to an integral value and the truncating remainder, for scalar types that have them.

In IEEE formats the four roundings return an infinity or a zero unchanged and a NaN at a NaN, and
every zero result of the five operations has the sign of `x`. A scalar type without these
operations has no instance, so the operators that need them are unavailable there.

`floor`, `ceil`, `trunc` and `round` model IEEE 754-2019's roundToIntegralTowardNegative,
roundToIntegralTowardPositive, roundToIntegralTowardZero and roundToIntegralTiesToEven, which the
C23 draft WG14 N3096 binds to C's `floor`, `ceil`, `trunc` and `roundeven` (F.3).
-/
class Rounding (α : Type) where
  /-- The largest integer not above `x`. -/
  floor : α → α
  /-- The smallest integer not below `x`. -/
  ceil : α → α
  /-- `x` rounded toward zero. -/
  trunc : α → α
  /-- `x` rounded to the nearest integer, a tie to the even one, as `torch.round` (PyTorch 2.8
  docs) does. `TorchLeanTest.Tensor.Elementwise.run` tests the halves `-2.5` to `2.5` on `Float`,
  where `-0.5` goes to `-0`. -/
  round : α → α
  /-- C's `fmod`: `x - y * trunc (x / y)` computed exactly, with the sign of `x`. It's C99
  7.12.10.1 (WG14 N1256), the `std::fmod` that `torch.fmod` (PyTorch 2.8 docs) applies. -/
  fmod : α → α → α

/-- The Gauss error function `erf x = 2 / √π ∫₀ˣ exp (-t²) dt`, for scalar types that have it. -/
class Erf (α : Type) where
  /-- The error function. -/
  erf : α → α

/-- The real cube root, IEEE 754-2019 `rootn(x, 3)`, for scalar types that have it: `-0` at `-0`,
`±∞` at `±∞` and a quiet NaN at a NaN in a binary format. -/
class Cbrt (α : Type) where
  /-- The cube root. -/
  cbrt : α → α

/-- C's `nextafter`, for scalar types with neighbouring values: a NaN where either operand is one,
the second operand where they are equal, and otherwise the neighbour of the first toward the
second, IEEE 754-2019 `nextUp` or `nextDown`. -/
class NextAfter (α : Type) where
  /-- The neighbour of the first operand toward the second. -/
  nextafter : α → α → α

/-- C's `frexp` and `ldexp` (C99 7.12.6.4 and 7.12.6.6, WG14 N1256), for scalar types with a
binary exponent. -/
class Frexp (α : Type) where
  /-- The mantissa `m` and the exponent `e` of `x = m 2ᵉ` with `1/2 ≤ |m| < 1`, and the exponent
  `0` at a zero, an infinity or a NaN, with the mantissa `x` at a zero or an infinity and a quiet
  NaN at a NaN, as `torch.frexp` returns them. -/
  frexp : α → α × ℤ
  /-- `x 2ⁿ`, rounded once in a binary format. -/
  ldexp : α → ℤ → α

/-- IEEE 754-2019's `fusedMultiplyAdd` (5.4.1), C99's `fma` (7.12.13.1, WG14 N1256), for scalar
types that have it: `x × y + z` computed as if with unbounded range and precision and rounded once
to the format, so no rounding, overflow or underflow of the product alone. -/
class FMA (α : Type) where
  /-- `x × y + z`, rounded once. -/
  fma : α → α → α → α

/-- The interchange word of a binary floating-point scalar (IEEE 754-2019 3.4) where every word of
`TorchLean.Numeric.Word.width α` bits is the word of one value, NaN payloads and signaling NaNs
included. -/
class Bits (α : Type) extends Numeric.Word α where
  /-- A word is the word of its value. -/
  toBits_ofBits : ∀ b, toBits (ofBits b) = b

/-- An instance of `C α` where the scalar type has one, for the capabilities above that the
operators read (`TorchLean.Tensor.Op.Capability`), and `none` otherwise. A scalar type whose
formats differ in a capability decides it from the format. -/
class Op.Capability (C : Type → Type) (α : Type) where
  /-- The instance, or `none`. -/
  get? : Option (C α)

/-- The low-priority fallback, `none`, for a scalar type without the capability. -/
instance (priority := low) Op.Capability.absent {C : Type → Type} {α : Type} :
    Op.Capability C α := ⟨none⟩

namespace Context

open Algebraic

/-- `1 / √x`, two roundings in a binary format, so not always the correctly rounded `rSqrt x`: in
binary64, `rsqrt 3` is one ulp above it. -/
def rsqrt {α : Type} [One α] [Div α] [MathFunctions α] (x : α) : α :=
  1 / MathFunctions.sqrt x

/-- The fractional part `x - trunc x`: it has the sign of `x` at a finite non-integer, is zero at
an integer, `-0` included (`+0` when a binary format rounds to nearest, like `1 - 1` in C99 F.8.2,
WG14 N1256), and is a NaN at an infinity or a NaN. -/
def frac {α : Type} [Sub α] [Rounding α] (x : α) : α := x - Rounding.trunc x

/-- Python's `%`, which `torch.remainder` (PyTorch 2.8 docs) documents: `fmod x y`, moved by `y`
when it is nonzero and its sign differs from `y`'s, and a zero result with the sign of `y`. The
addition rounds, so a nonzero result need not be the exact remainder. We keep the documented sign
at a zero, so `-0.0 % 3.0` is `0.0` as in Python, where PyTorch 2.8.0's CPU kernel returns
`fmod`'s `-0.0`. `TorchLeanTest.Tensor.Elementwise.run` checks it on `pythonRemainders`, 20 values
from CPython 3.12 and a NaN at the zero divisor. -/
def remainder {α : Type} [Zero α] [Neg α] [Add α] [Sub α] [LT α] [DecidableRel (α := α) (· < ·)]
    [BEq α] [Rounding α] (x y : α) : α :=
  remainderSchedule Rounding.fmod x y

/-- Decide `x > y` as a `Bool` using `Algebraic.decidableGT`. -/
@[inline] def isGreater {α : Type} [Algebraic α] (x y : α) : Bool :=
  let _ : Decidable (x > y) := (Algebraic.decidableGT) x y
  decide (x > y)

/-- `a * b * c / d²` as two `mulDiv`s, the product over `d` of the largest and the smallest of
`|a|`, `|b|` and `|c|`, times the middle one over `d`. The exact first quotient `q` has
`q² = l s r / m` for the largest, smallest and middle factors `l`, `s`, `m` and the exact
`r = a b c / d²`, so `|q|` lies between `√|s r|` and `√|l r|`: where `a`, `b`, `c`, `d` and `r` are
normal and at most the largest finite value `M`, `q` is too. The second `mulDiv` rounds from the
rounded `q`, so the result needs room for that rounding: in an IEEE format whose unit roundoff is
`u ≤ 1/8`, with `k = 5u + 3u²` the relative error of one `mulDiv`, it is finite and within
relative error `2k + k²` of `r` where `a`, `b`, `c` and `d` are normal, `(1 + k) |r| ≤ M` and
`(1 - k)² |r|` is normal
(`Roundoff.isFinite_and_mixedError_mulDivSquare`). A fixed pair first fails at some such operands:
in binary64 `b c / d` underflows to zero at `a = 2^1000`, `b = c = 2^-600` and `d = 1`, where
`r = 2^-200`, and `a b / d` overflows at `a = b = 2^1000`, `c = 2^-500` and `d = 2^500`, where
`r = 2^500`. `Op.div`'s pullback to its divisor `y` is `-(mulDivSquare g x 1 y)` and `Op.addcdiv`'s
to its divisor `b` is `-(mulDivSquare g value a b)`. -/
def mulDivSquare {α : Type} [Algebraic α] (a b c d : α) : α :=
  letI : DecidableRel ((· > ·) : α → α → Prop) := decidableGT
  if Algebraic.abs a > Algebraic.abs b then
    if Algebraic.abs b > Algebraic.abs c then mulDiv (mulDiv a c d) b d
    else if Algebraic.abs a > Algebraic.abs c then mulDiv (mulDiv a b d) c d
    else mulDiv (mulDiv b c d) a d
  else if Algebraic.abs b > Algebraic.abs c then
    if Algebraic.abs a > Algebraic.abs c then mulDiv (mulDiv b c d) a d
    else mulDiv (mulDiv a b d) c d
  else mulDiv (mulDiv a c d) b d

/-- The tangent of `a * b / c` along the tangents `da`, `db` and `dc` of `a`, `b` and `c`, the sum
of `mulDiv da b c`, `mulDiv a db c` and `-(mulDivSquare dc a b c)`. The last term is formed from
`a`, `b` and `c`, so a quotient `a b / c` that underflows does not erase it: at `a = b = 2^-600`,
`c = 1` and `dc = 2^1000` in binary64 the tangent is `-2^-200`. Where a term is subnormal or not
finite or is zero while none of its factors is, or where the checked sum of the terms
(`Numeric.QuotientArithmetic`) loses range, the exact tangent is computed over the finite
coefficients of `a`, `b`, `c` and their tangents and rounded once, so the tangent is finite
wherever that rounding is. With `A = 2^1023`, at `a = da = A` and `b = c = db = dc = 1` the sum
`(A + A) - A` of the terms overflows and the tangent is `A`; at `a = A`, `b = c = 1`, `da = -M`,
`db = 2` and `dc = 0`, with `M` the largest finite value, the second term is `∞` and the tangent
is `2^1024 - M = 2^971`; and at `a = b = 2^-537`, `c = 1`, `da = db = 2^-538` and `dc = 0` the
first two terms round `2^-1075` to zero and the tangent is `2^-1074`. At `Dual α` the zero test
of a term reads its scalar primal, only the tangent of the result is rounded from its exact
value, and its primal is `mulDivTangent` at the primals (`Numeric.QuotientArithmetic.recover`).
So a term whose tangent alone rounds to zero raises no flag: over `Dual Float`, with `a` and `b`
the constants `2^-537`, `c = 1`, `dc = 0` and `da` and `db` of primal `0` and tangent `2^-538`, the
result has the tangent `0`, where the exact value is `2^-1074`.
Carriers without checked arithmetic, such as `ComplexScalar`, sum the terms with
`Algebraic.addSub`, which sums each real part of a complex value and each coefficient of a nested
`Dual` separately and, where that sum loses range and its three terms are finite, rounds their
exact sum once. A part with finite terms is then finite wherever that rounding is, and a part in
range keeps its sum. `Dual α`'s `mulDiv`, `Op.mulDiv`'s JVP and the operator `Op.mulDivTangent`
take their tangents from it. -/
def mulDivTangent {α : Type} [Algebraic α] (a b c da db dc : α) : α :=
  let ops : Numeric.QuotientArithmetic α := inferInstance
  let t₁ := mulDiv da b c
  let t₂ := mulDiv a db c
  let t₃ := mulDivSquare dc a b c
  if !ops.supported then addSub t₁ t₂ t₃
  else
    -- A term is flagged where it is subnormal or not finite, the flags of the checked `t + 0`, or
    -- zero while none of its factors is. `==` compares scalar primals, so at `Dual α` the zero
    -- test is that of the primals.
    let termFlags := (ops.addWithFlags t₁ 0).2 ||| (ops.addWithFlags t₂ 0).2 |||
      (ops.addWithFlags t₃ 0).2 |||
      (t₁ == 0 && !(da == 0) && !(b == 0) || t₂ == 0 && !(a == 0) && !(db == 0) ||
        t₃ == 0 && !(dc == 0) && !(a == 0) && !(b == 0)).toNat
    let (sum, sumFlags) := ops.addWithFlags t₁ t₂
    let (tangent, differenceFlags) := ops.subWithFlags sum t₃
    let flags := termFlags ||| sumFlags ||| differenceFlags
    if flags == 0 then tangent
    else
      -- The tangent of `(a + da ε) (b + db ε) / (c + dc ε)` in the inputs `a, b, c, da, db, dc`.
      ops.recover flags ![a, b, c, da, db, dc]
        (fun x => ((x 3 * x 1 + x 0 * x 4) * x 2 - x 0 * x 1 * x 5) / (x 2 * x 2)) tangent

/-- The pullback of the seed `g` to `c` of `mulDivTangent a b c da db dc`,
`g (2 dc a b / c³ - (da b + a db) / c²)`. It is `g ((dc + dc) (a b) / c - (da b + a db)) / c / c`
in checked arithmetic, and where a step loses range its exact value rounded once
(`Numeric.QuotientArithmetic.rational`): in binary64 it is `2^-199` at `a = b = 2^-600`, `c = 1`,
`da = db = 0`, `dc = 1` and `g = 2^1000`, where `a b` underflows, and `2^424` at
`a = b = 2^-300`, `c = 1`, `da = db = 0`, `dc = 2^1023` and `g = 1`, where `dc + dc` overflows.
Carriers without checked arithmetic, such as `ComplexScalar`, compute
`-(mulDiv (mulDivTangent a b c da db (dc + dc)) g c)`. `Op.mulDivTangent`'s pullback to `c` is
this function. -/
def mulDivTangentBackwardDivisor {α : Type} [Algebraic α] (g a b c da db dc : α) : α :=
  Numeric.QuotientArithmetic.rational
    (fun x => x 0 * ((x 6 + x 6) * (x 1 * x 2) / x 3 - (x 4 * x 2 + x 1 * x 5)) / x 3 / x 3)
    ![g, a, b, c, da, db, dc]
    fun _ => -(mulDiv (mulDivTangent a b c da db (dc + dc)) g c)

/-- The tangent of `mulDivTangent a b c da db dc` along the tangents `ta`, `tb`, `tc`, `tda`,
`tdb` and `tdc` of its inputs:
`(tda b + da tb + ta db + a tdb) / c - ((da b + a db) tc + tdc a b + dc (ta b + a tb)) / c² +
2 dc a b tc / c³`. It is `(first - (second - (dc + dc) (a b) tc / c) / c) / c` in checked
arithmetic, with `first` and `second` the numerators over `c` and `c²`, and where a step loses
range its exact value rounded once (`Numeric.QuotientArithmetic.rational`): with `A = 2^1023` it
is `A` at `(a, b, c) = (A, 1, 1)`, `(da, db, dc) = (0, 1, 0)` and the tangents
`(A, 0, 1, 0, 1, 0)`, where `first` is `2A`, and so at `A = 2^127` in binary32. Carriers without
checked arithmetic, such as `ComplexScalar`, add `mulDivTangent a b c tda tdb tdc`,
`mulDivTangent ta b c 0 db dc` and `mulDivTangent tb a c 0 da dc` and subtract
`mulDiv (mulDivTangent a b c da db (dc + dc)) tc c`.
`Op.mulDivTangent`'s JVP is this function. -/
def mulDivTangentJVP {α : Type} [Algebraic α] (a b c da db dc ta tb tc tda tdb tdc : α) : α :=
  Numeric.QuotientArithmetic.rational
    (fun x =>
      let a := x 0; let b := x 1; let c := x 2; let da := x 3; let db := x 4; let dc := x 5
      let ta := x 6; let tb := x 7; let tc := x 8; let tda := x 9; let tdb := x 10
      let tdc := x 11
      let first := tda * b + a * tdb + (da * tb + ta * db)
      let second := tdc * (a * b) + dc * (ta * b + a * tb) + (da * b + a * db) * tc
      (first - (second - (dc + dc) * (a * b) * tc / c) / c) / c)
    ![a, b, c, da, db, dc, ta, tb, tc, tda, tdb, tdc]
    fun _ => mulDivTangent a b c tda tdb tdc + mulDivTangent ta b c 0 db dc +
      mulDivTangent tb a c 0 da dc - mulDiv (mulDivTangent a b c da db (dc + dc)) tc c

/-- The inputs of `mulDivJet (k + 1)` for the tangent of `mulDivJet k x` along `dx`: `x` followed
by `dx`. -/
def mulDivJetInputs {α : Type} {k : Nat} (x dx : Fin (3 * 2 ^ k) → α) :
    Fin (3 * 2 ^ (k + 1)) → α :=
  fun i => Fin.append x dx (i.cast (by rw [Nat.pow_succ]; omega))

/-- The mixed derivative of order `k` of `a b / c`, the coefficient of the product of `k`
square-zero variables in `a b / c` where `x` holds the coefficients of `a`, `b` and `c`
(`Numeric.CoefficientTree.mulDivTop`). Its inputs at `k + 1` are those at `k` followed by their
tangents, so `mulDivJet 2` reads the inputs of `mulDivTangentJVP` in their order, and the tangent
of `mulDivJet k x` along `dx` is `mulDivJet (k + 1) (mulDivJetInputs x dx)`. At `k = 2` it is
`mulDivTangentJVP` at every carrier, `Op.mulDivTangent`'s JVP with its rounding, so a tangent
graph's `mulDivJet 2` node computes that JVP. At the other orders it is the tree expression in
checked arithmetic, and where a step loses range its exact value rounded once
(`Numeric.QuotientArithmetic.rational`): with `A = 2^1023`, at `(A, 1, 1, 0, 1, 0)` along
`(A, 0, 1, 0, 1, 0)`, `mulDivJet 3` gives the derivative `a / c = A` of the tangent along `tdb`,
where the coefficient `a tdb + ta db` of the jet of `a b` overflows. Carriers without checked
arithmetic, such as `ComplexScalar`, compute the tree expression in their own arithmetic there.
The operator `Op.mulDivJet` is this function at `k ≥ 2`. -/
def mulDivJet {α : Type} [Algebraic α] (k : Nat) (x : Fin (3 * 2 ^ k) → α) : α :=
  if h : k = 2 then
    let y (i : Fin 12) : α := x (i.cast (by subst h; rfl))
    mulDivTangentJVP (y 0) (y 1) (y 2) (y 3) (y 4) (y 5) (y 6) (y 7) (y 8) (y 9) (y 10) (y 11)
  else
    Numeric.QuotientArithmetic.rational (fun x => Numeric.CoefficientTree.mulDivTop k x) x
      fun _ => Numeric.CoefficientTree.mulDivTop k x

/-- Clear a scalar's differentiation metadata, if its carrier has any. -/
def detach {α : Type} [Algebraic α] (x : α) : α :=
  match Algebraic.detach? (α := α) with
  | none => x
  | some clear => clear x

/-- `y` with the differentiation metadata of `x`, if the carrier has any
(`Algebraic.straightThrough?`), and otherwise `y`. -/
def straightThrough {α : Type} [Algebraic α] (x y : α) : α :=
  match Algebraic.straightThrough? (α := α) with
  | none => y
  | some f => f x y

end Context

/--
The decidable `>` of an `Algebraic` dictionary, as a `DecidableRel` instance.

The instance has low priority so that a type's own decision procedure (`Real.decidableLT`,
`Float.decLt`, ...) wins whenever one exists.
-/
@[inline] instance (priority := low) Context.decidableRelGt {α : Type} [Algebraic α] :
    DecidableRel ((· > ·) : α → α → Prop) :=
  Algebraic.decidableGT

/-!
## Lawful contexts

`Algebraic α` and `Context α` carry no laws: they only bundle operations. `LawfulContext α`
records, for a scalar type that also carries a Mathlib ordered field structure, that the
`Algebraic` dictionary computes the same operations. Generic proofs about scalar-polymorphic
specifications can then rewrite the dictionary operations into the ordinary ring operations and
finish with Mathlib.

Only exact facts are recorded: the field operations, the order, `max`, `min`, `==`, the natural and
rational casts, `divNat`, `abs` and a positive `defaultEpsilon`. The remaining fields of
`Algebraic`, the other `MathFunctions` members (`sqrt`, `exp`, `pi`, ...), the total power
operation and the fields of `Context` are backend specific and stay unconstrained.
-/

/--
An `Algebraic` dictionary that agrees with a linearly ordered field structure on the same type.

Each field equates an `Algebraic` projection, written through its instance path `Algebraic.to*`,
with the corresponding Mathlib operation.
-/
class LawfulContext (α : Type) [Algebraic α] [Field α] [LinearOrder α]
    [IsStrictOrderedRing α] : Prop where
  /-- Dictionary addition is ring addition. -/
  add_eq (x y : α) :
    @HAdd.hAdd α α α (@instHAdd α Algebraic.toAdd) x y =
      @HAdd.hAdd α α α (@instHAdd α Distrib.toAdd) x y
  /-- Dictionary multiplication is ring multiplication. -/
  mul_eq (x y : α) :
    @HMul.hMul α α α (@instHMul α Algebraic.toMul) x y =
      @HMul.hMul α α α (@instHMul α Distrib.toMul) x y
  /-- Dictionary subtraction is ring subtraction. -/
  sub_eq (x y : α) :
    @HSub.hSub α α α (@instHSub α Algebraic.toSub) x y =
      @HSub.hSub α α α (@instHSub α SubNegMonoid.toSub) x y
  /-- Dictionary division is field division. -/
  div_eq (x y : α) :
    @HDiv.hDiv α α α (@instHDiv α Algebraic.toDiv) x y =
      @HDiv.hDiv α α α (@instHDiv α DivisionRing.toDiv) x y
  /-- Dictionary negation is ring negation. -/
  neg_eq (x : α) :
    @Neg.neg α Algebraic.toNeg x = @Neg.neg α NegZeroClass.toNeg x
  /-- The dictionary zero is the ring zero. -/
  zero_eq : @Zero.zero α Algebraic.toZero = @Zero.zero α MulZeroClass.toZero
  /-- The dictionary one is the ring one. -/
  one_eq : @One.one α Algebraic.toOne = @One.one α Monoid.toOne
  /-- The dictionary strict order is the field order. -/
  lt_iff (x y : α) : @LT.lt α Algebraic.toLT x y ↔ @LT.lt α Preorder.toLT x y
  /-- The dictionary order is the field order. -/
  le_iff (x y : α) : @LE.le α Algebraic.toLE x y ↔ @LE.le α Preorder.toLE x y
  /-- Dictionary `max` is the lattice maximum. -/
  max_eq (x y : α) : @Max.max α Algebraic.toMax x y = @Max.max α LinearOrder.toMax x y
  /-- Dictionary `min` is the lattice minimum. -/
  min_eq (x y : α) : @Min.min α Algebraic.toMin x y = @Min.min α LinearOrder.toMin x y
  /-- Boolean equality decides propositional equality. -/
  beq_iff (x y : α) : (x == y) = true ↔ x = y
  /-- The natural-number cast is the semiring cast. -/
  natCast_eq (n : Nat) :
    @Nat.cast α Algebraic.toNatCast n = @Nat.cast α Semiring.toNatCast n
  /-- Dictionary division by a count is field division by the cast count. -/
  divNat_eq (x : α) (n : Nat) :
    Algebraic.divNat x n =
      @HDiv.hDiv α α α (@instHDiv α DivisionRing.toDiv) x (@Nat.cast α Semiring.toNatCast n)
  /-- The rational-number cast is the field cast. -/
  ratCast_eq (value : Rat) :
    @Rat.cast α Algebraic.toRatCast value = @Rat.cast α DivisionRing.toRatCast value
  /-- The dictionary absolute value is the lattice absolute value. -/
  abs_eq (x : α) : Algebraic.abs x = |x|
  /-- The backend tolerance is strictly positive. -/
  defaultEpsilon_pos : (0 : α) < Algebraic.defaultEpsilon

attribute [simp] LawfulContext.add_eq LawfulContext.mul_eq LawfulContext.sub_eq
  LawfulContext.div_eq LawfulContext.neg_eq LawfulContext.zero_eq LawfulContext.one_eq
  LawfulContext.lt_iff LawfulContext.le_iff LawfulContext.max_eq LawfulContext.min_eq
  LawfulContext.beq_iff LawfulContext.natCast_eq LawfulContext.divNat_eq LawfulContext.abs_eq
  LawfulContext.ratCast_eq

/-! The instances of a lawful `Context` are those of the ordered field, so a statement written with
the dictionary's instances rewrites to one written with Mathlib's. -/

section

variable {α : Type} [Field α] [LinearOrder α] [IsStrictOrderedRing α] {context : Context α}
  [@LawfulContext α context.toAlgebraic _ _ _]

/-- The addition instance of a lawful context is the ring addition. -/
theorem LawfulContext.toAdd_eq : context.toAdd = Distrib.toAdd := by
  show Add.mk (fun x y => @HAdd.hAdd α α α (@instHAdd α context.toAdd) x y) =
    Add.mk (fun x y => @HAdd.hAdd α α α (@instHAdd α Distrib.toAdd) x y)
  simp only [LawfulContext.add_eq]

/-- The multiplication instance of a lawful context is the ring multiplication. -/
theorem LawfulContext.toMul_eq : context.toMul = Distrib.toMul := by
  show Mul.mk (fun x y => @HMul.hMul α α α (@instHMul α context.toMul) x y) =
    Mul.mk (fun x y => @HMul.hMul α α α (@instHMul α Distrib.toMul) x y)
  simp only [LawfulContext.mul_eq]

/-- The zero instance of a lawful context is the ring zero. -/
theorem LawfulContext.toZero_eq : context.toZero = MulZeroClass.toZero := by
  show Zero.mk (@Zero.zero α context.toZero) = Zero.mk (@Zero.zero α MulZeroClass.toZero)
  rw [LawfulContext.zero_eq]

/-- The `max` instance of a lawful context is the lattice maximum. -/
theorem LawfulContext.toMax_eq : context.toMax = LinearOrder.toMax := by
  show Max.mk (fun x y => @Max.max α context.toMax x y) =
    Max.mk (fun x y => @Max.max α LinearOrder.toMax x y)
  simp only [LawfulContext.max_eq]

/-- The `==` instance of a lawful context is the one of decidable equality. -/
theorem LawfulContext.toBEq_eq : context.toBEq = instBEqOfDecidableEq := by
  show BEq.mk (fun x y => @BEq.beq α context.toBEq x y) =
    BEq.mk (fun x y => @BEq.beq α instBEqOfDecidableEq x y)
  congr
  funext x y
  exact Bool.eq_iff_iff.mpr
    ((LawfulContext.beq_iff x y).trans (@beq_iff_eq α instBEqOfDecidableEq _ x y).symm)

/-- The order instance of a lawful context is the field order. -/
theorem LawfulContext.toLE_eq : context.toLE = Preorder.toLE := by
  show LE.mk (fun x y => @LE.le α context.toLE x y) =
    LE.mk (fun x y => @LE.le α Preorder.toLE x y)
  simp only [LawfulContext.le_iff]

/-- The rational cast instance of a lawful context is the field cast. -/
theorem LawfulContext.toRatCast_eq : context.toRatCast = DivisionRing.toRatCast := by
  show RatCast.mk (fun q => @Rat.cast α context.toRatCast q) =
    RatCast.mk (fun q => @Rat.cast α DivisionRing.toRatCast q)
  simp only [LawfulContext.ratCast_eq]

end

/-- C's `fmod` from the exact IEEE remainder `remainder a b`: that remainder where it is zero or
has the sign bit of `a`, and otherwise the remainder plus the magnitude of `b` with the sign of `a`.
The sum is the exact truncating remainder, so a binary format's rounded addition returns it
unchanged. C99's reference `fmod` (F.9.7.1 in WG14 N1256) takes `remainder (fabs x) (fabs y)` and
adds `fabs y` to a negative one before copying the sign of `x`, which gives our values, NaN signs
and payloads aside. `TorchLean.Roundoff.toReal_fmod` proves the configured result exact at finite
operands and a nonzero divisor. -/
@[inline] def fmodSchedule {α : Type} [Add α] (remainder : α → α → α) (isZero signBit : α → Bool)
    (copysign : α → α → α) (a b : α) : α :=
  let r := remainder a b
  if !isZero r && signBit r != signBit a then r + copysign b a else r

namespace Numeric.HostFloat

open FloatLib.Floats.Formats.BinaryInterchange

variable {α : Type} [HostFloat α]

/-- `x` rounded to the nearest integer with ties to even, from C's `round`, which sends ties away
from zero. `roundAway x - x` is exact, so a tie is detected exactly, and then
`2 * roundAway (x / 2)` is the even neighbour, `x / 2` being exact because a tie is at least one
half in magnitude. -/
@[inline] def roundEven [Context α] (x : α) : α :=
  let two : α := 1 + 1
  let away := roundAway x
  if Algebraic.abs (away - x) == 1 / two then two * roundAway (x / two) else away

/-- C's `hypot`, FloatLib's `Model.hypot`: the exact norm `√(x² + y²)` rounded once. -/
@[inline] def hypot (x y : α) : α := ofModel (Model.hypot (toModel x) (toModel y))

/-- The IEEE 754-2019 `remainder` of `x` and `y`: `x - n * y` for the integer `n` nearest to
`x / y`, a tie to the even one, computed exactly. -/
@[inline] def remainder (x y : α) : α := ofModel (Model.remainder (toModel x) (toModel y))

/-- The square root of the count `n`: the root of its cast where the cast is finite, and otherwise
the exact root rounded once. -/
@[inline] def sqrtNat [NatCast α] [MathFunctions α] (n : Nat) : α :=
  let input : α := n
  if (toModel input).isFinite then MathFunctions.sqrt input else
    ofModel (Model.AlgebraicRounding.sqrtRat _ false (n : Rat))

/-- `x` divided by the count `n`: one host division where `n ≤ 2 ^ p` for the precision `p`,
which makes the cast of `n` exact. For larger `n` it is the exact quotient rounded once, `x`
itself when `x` is a zero and `x / 1` when it is an infinity or a NaN. -/
@[inline] def divNat [NatCast α] [Div α] [One α] (x : α) (n : Nat) : α :=
  if n ≤ 2 ^ ((HostFloat.format α).fracWidth + 1) then x / (n : α) else
    match Model.toRat? (toModel x) with
    | some q => if q = 0 then x else ofModel (Model.ofRat _ (q / n))
    | none => x / 1

/-- `Rounding` for a host binary type: C's `floor` and `ceil`, `trunc` from them by sign,
`roundEven`, and C's `fmod` from the exact IEEE `remainder`. -/
abbrev rounding [Context α] : Rounding α where
  floor x := HostFloat.floor x
  ceil x := HostFloat.ceil x
  trunc x := if Context.isGreater 0 x then HostFloat.ceil x else HostFloat.floor x
  round x := roundEven x
  fmod x y := fmodSchedule remainder (· == 0) HostFloat.signBit HostFloat.copysign x y

end Numeric.HostFloat

/-- Full `Context` instance for `Float` (runtime backend). -/
@[inline] instance : Context Float where
  toRatCast := inferInstance
  unitDraw := ⟨Numeric.HostFloat.unitDraw, fun _ hd => Numeric.HostFloat.unitDraw_eq hd⟩
  sqrtNat n := Numeric.HostFloat.sqrtNat n
  divNat x n := Numeric.HostFloat.divNat x n
  decidableGT := inferInstance
  copysign x y := Numeric.HostFloat.copysign x y
  hypot x y := Numeric.HostFloat.hypot x y
  -- The native product is kept where it is finite and either `w` is zero or both it and `exp x`
  -- are normal. Elsewhere `exp x` may overflow, or be subnormal with bits lost before the
  -- product, and FloatLib's `expMul` rounds once.
  expMul x w :=
    let e := MathFunctions.exp x
    let product := e * w
    let minNormal := Numeric.NativeFormat.minNormal (α := Float)
    if product - product == 0 && (w == 0 || minNormal ≤ product.abs && minNormal ≤ e) then product
    else FloatLib.Floats.ExecFloat.Binary.toFloat
      (FloatLib.Floats.ExecFloat.Binary.CorrectlyRounded.expMul
        (FloatLib.Floats.ExecFloat.Binary.ofFloat x : FloatLib.Floats.Binary64)
        (FloatLib.Floats.ExecFloat.Binary.ofFloat w))
  expm1x x := FloatLib.Floats.ExecFloat.Binary.toFloat
    (FloatLib.Floats.ExecFloat.Binary.CorrectlyRounded.expm1x
      (FloatLib.Floats.ExecFloat.Binary.ofFloat x : FloatLib.Floats.Binary64))
  mulDiv := Numeric.mulDiv
  isNaN := Float.isNaN
  isInf := Float.isInf
  tan := Float.tan
  exp2 := Float.exp2
  log2 := Float.log2
  log10 := Float.log10
  asinh := Float.asinh
  acosh := Float.acosh
  atanh := Float.atanh

/-- Full `Context` instance for native binary32 execution. -/
@[inline] instance : Context Float32 where
  toRatCast := inferInstance
  sqrtNat n := Numeric.HostFloat.sqrtNat n
  divNat x n := Numeric.HostFloat.divNat x n
  decidableGT := inferInstance
  copysign x y := Numeric.HostFloat.copysign x y
  hypot x y := Numeric.HostFloat.hypot x y
  expMul x w :=
    let e := MathFunctions.exp x
    let product := e * w
    let minNormal := Numeric.NativeFormat.minNormal (α := Float32)
    if product - product == 0 && (w == 0 || minNormal ≤ product.abs && minNormal ≤ e) then product
    else FloatLib.Floats.ExecFloat.Binary.toFloat32
      (FloatLib.Floats.ExecFloat.Binary.CorrectlyRounded.expMul
        (FloatLib.Floats.ExecFloat.Binary.ofFloat32 x : FloatLib.Floats.Binary32)
        (FloatLib.Floats.ExecFloat.Binary.ofFloat32 w))
  expm1x x := FloatLib.Floats.ExecFloat.Binary.toFloat32
    (FloatLib.Floats.ExecFloat.Binary.CorrectlyRounded.expm1x
      (FloatLib.Floats.ExecFloat.Binary.ofFloat32 x : FloatLib.Floats.Binary32))
  mulDiv := Numeric.mulDiv
  isNaN := Float32.isNaN
  isInf := Float32.isInf
  tan := Float32.tan
  exp2 := Float32.exp2
  log2 := Float32.log2
  log10 := Float32.log10
  asinh := Float32.asinh
  acosh := Float32.acosh
  atanh := Float32.atanh

/-- `Rounding` for `Float`: `TorchLean.Numeric.HostFloat.rounding`. -/
instance : Rounding Float := Numeric.HostFloat.rounding

/-- `Rounding` for `Float32`: `TorchLean.Numeric.HostFloat.rounding`. -/
instance : Rounding Float32 := Numeric.HostFloat.rounding

/-- `FMA` for `Float`: core's `Float.fma`, compiled to C's `fma` (C99 7.12.13.1, WG14 N1256),
which rounds `x × y + z` once. -/
instance : FMA Float := ⟨Float.fma⟩

/-- `FMA` for `Float32`: core's `Float32.fma`, compiled to C's `fmaf` (C99 7.12.13.1). -/
instance : FMA Float32 := ⟨Float32.fma⟩

end TorchLean



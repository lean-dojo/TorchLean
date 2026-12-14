/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.FromFloat
public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.Numeric.InverseTrig

/-!
# Dual numbers

Dual numbers for forward-mode differentiation.

The runtime scalar `Dual α` computes:
- Jacobian-vector products by running a function once with dual inputs, and
- Hessian-vector products by running reverse-mode over dual scalars (forward-over-reverse).

The rules follow the primal branch. Absolute value has the tangent `Context.sign x * x'` of
`Op.abs`: a signed zero at a zero and a NaN at a NaN. The guarded square root selects zero tangent
at zero. Minimum and maximum, both `Min`/`Max` and the IEEE `Context.minimum`/`Context.maximum`
(through `Algebraic.extremaTie`), average the two tangents where neither operand wins strictly: at a
tie or an unordered pair. These extrema choices agree with the tie and unordered-pair conventions of
`Op.maximum`/`Op.minimum` (forward and `jvp?`, which GraphM also runs), whose pullback gives each
input half of the cotangent there. Folded over three or more tied entries, the binary average
weights the later ones more: at three ties of tangents `0`, `3` and `6` a maximum reduction run at
dual numbers gives `3.75`, where `Tensor.reduceJVP` and the pullback of the reduction share evenly
and give `3`. A scatter at `.max` or `.min` folds its participants the same way.
`Context.fmax` and `Context.fmin` carry the tangent of the operand they return (the one selected
by `Context.isFmaxFirst` or `Context.isFminFirst`), as the pullbacks of `Op.fmax` and `Op.fmin`
send the cotangent to that operand.
ReLU separately selects zero at its kink. `Context.clamp` composes the extrema, so it averages at an
endpoint tie. The forward of `Op.clamp` is `Tensor.clampSelect` or a one-bound form of it, which
carries the tangent of the operand that the pullback at its `ClampTies` sends the seed to, so where
the input ties a bound its dual forward agrees with its `jvp?`. At a tie of `.split` it carries the
clamp's average of the two tangents, which is the `jvp?`'s sum of their halves over the reals. At
a NaN operand it carries the input's tangent where `x < lo` and `x > hi` both fail and none where
one holds, as the masks give; the `jvp?` adds a bound's tangent too where its mask is also one, at
a one-bound clamp and at a NaN `x` with `lo > hi` (the upper bound).

`detach` removes the tangent and recursively clears differentiation metadata from the primal,
so nested dual computations respect the same boundary. `straightThrough x y` takes the primal of
`y`, recursively, and the tangent of `x`. A power with a constant exponent uses
$yx^{y-1}x'$, without evaluating a logarithm. A varying exponent uses
$x^y(y'\log x+yx'/x)$ on its domain. Mathematical derivative theorems state their domain
assumptions in the separate `fderiv` proof layer.

`Algebraic.square` has the tangent `mulDiv x x' (1 / 2)` of `Op.square`'s `jvp?`, which rounds
`2 x x'` once, where the product `x * x` rounds `x' x` and `x x'` each.
`Algebraic.weightedMul` tests the weight of each product of the product rule for zero, so a weight
with a zero primal and a nonzero tangent `w'` gives the primal `0` at every value `v` and the
tangent `w' v`.

`log1p`, `expm1` and `expm1x` follow analytic chain rules and ignore the rounding-dependent
branches of their compensated defaults, which also preserves higher derivatives when dual numbers
are nested. The tangent of `expm1x` is `expm1 x * x'`.
The tangents of `exp` and `expm1` are `TorchLean.Context.expMul x x'`, so a backend that rounds
`exp x * x'` once keeps them finite when `exp x` alone overflows. Nested duals differentiate
`expMul x w` as `exp x * (x' * w + w')`.
`TorchLean.NN.Dual.Rule` checks these rules against the registered `jvp?` of the operators: at
`sigmoid`, `tanh`, `exp`, `abs`, `sin`, `cos`, `log`, `detach`, `straightThrough`, `neg`, `add`,
`sub`, `mul` and `square` the forward of the rule at `Dual α` has the `jvp?` at `α` as output
tangents (`Op.dualTangent_sigmoid`, ...).
-/

@[expose] public section


open FloatLib.Numerics (MathFunctions)

namespace TorchLean

open TorchLean.Tensor

/--
A dual number $x+\varepsilon\,dx$ used for forward-mode automatic differentiation.

`primal` is the primal value and `tangent` is the tangent (directional derivative). Running a
computation once on dual inputs gives a Jacobian-vector product in the resulting `tangent`
component.
-/
structure Dual (α : Type) where
  /-- Primal part: the value the ordinary computation would have produced. -/
  primal : α
  /-- Tangent part, the coefficient of `ε`. Truncating at `ε² = 0` makes the arithmetic rules
  below the chain rule over exact arithmetic; at a rounded scalar the tangent of each rule is
  itself computed with rounding. -/
  tangent : α
deriving Repr

namespace Dual

/-- Embed a primal value as a dual number with zero tangent. -/
def ofPrimal {α : Type} [Zero α] (x : α) : Dual α := ⟨x, 0⟩
/-- `Dual` is inhabited by the `default` primal value with zero tangent. -/
instance {α : Type} [Inhabited α] [Zero α] : Inhabited (Dual α) :=
  ⟨⟨default, 0⟩⟩

/--
Inject binary64 literals into the dual-number backend used by the runtime autograd engine.

A literal becomes a primal value with zero tangent/adjoint component.
-/
instance {α : Type} [FromFloat α] [Zero α] :
    FromFloat (Dual α) where
  ofFloat x mode := ofPrimal (ofFloat x mode)
  roundForValidation := FromFloat.roundForValidation (α := α)

/-- Zero dual number: $0+\varepsilon\cdot0$. -/
instance {α : Type} [Zero α] : Zero (Dual α) where
  zero := ⟨0, 0⟩
/-- One dual number: $1+\varepsilon\cdot0$. -/
instance {α : Type} [One α] [Zero α] : One (Dual α) where
  one := ⟨1, 0⟩
/-- Negation is componentwise:
$-(x+\varepsilon\,dx)=-x+\varepsilon(-dx)$. -/
instance {α : Type} [Neg α] : Neg (Dual α) where
  neg x := ⟨-x.primal, -x.tangent⟩

/-- Addition is componentwise, so tangents add linearly. -/
instance {α : Type} [Add α] : Add (Dual α) where
  add x y := ⟨x.primal + y.primal, x.tangent + y.tangent⟩
/-- Subtraction is componentwise, so tangents subtract linearly. -/
instance {α : Type} [Sub α] : Sub (Dual α) where
  sub x y := ⟨x.primal - y.primal, x.tangent - y.tangent⟩

/-- Multiplication uses the product rule: $(xy)'=x'y+xy'$. -/
instance {α : Type} [Mul α] [Add α] : Mul (Dual α) :=
  ⟨fun x y => ⟨x.primal * y.primal, x.tangent * y.primal + x.primal * y.tangent⟩⟩

/-- The flag of the tangent arithmetic at `Dual α` (`Numeric.QuotientArithmetic`): bit
`lower.depth + 1` where `flags` is nonzero, and zero otherwise. -/
@[inline] def tangentFlags {α : Type} (lower : Numeric.QuotientArithmetic α) (flags : Nat) : Nat :=
  if flags == 0 then 0 else 1 <<< (lower.depth + 1)

/-- The flags of the primal arithmetic at `α` among the flags `flags` at `Dual α`: bits `0` to
`lower.depth`. -/
@[inline] def primalFlags {α : Type} (lower : Numeric.QuotientArithmetic α) (flags : Nat) : Nat :=
  flags &&& ((1 <<< (lower.depth + 1)) - 1)

/-- Evaluate a complete quotient layer while keeping all enclosed range flags. -/
@[inline] def checkedDiv {α : Type}
    (ops : Numeric.QuotientArithmetic α) (x y : Dual α) : Dual α × Nat :=
  let (re, a) := ops.divWithFlags x.primal y.primal
  let (denom, b) := ops.mulWithFlags y.primal y.primal
  let (left, c) := ops.mulWithFlags x.tangent y.primal
  let (right, d) := ops.mulWithFlags x.primal y.tangent
  let (numerator, e) := ops.subWithFlags left right
  let (du, f) := ops.divWithFlags numerator denom
  (⟨re, du⟩, a ||| tangentFlags ops (b ||| c ||| d ||| e ||| f))

/-- The finite coefficient tree of a dual number, from those of its primal and tangent. -/
@[inline] def encode {α : Type} (lower : Numeric.QuotientArithmetic α) (x : Dual α) :
    Option (Numeric.CoefficientTree (lower.depth + 1)) := do
  return .dual (← lower.encode x.primal) (← lower.encode x.tangent)

/-- Lift checked arithmetic through both coefficients without discarding inner range flags. The
flags of the primal arithmetic are those at `α`, and a flag of the tangent arithmetic is bit
`lower.depth + 1` (`tangentFlags`). `recover` takes the primal from `recover` at `α`, with the
primals and the primal flags (`primalFlags`), and rounds only the exact tangent, so the primal is
the output of the computation at `α`, wherever the flag came from. `merge` keeps the primal of the
ordinary value where the primal flags are zero and merges the primals at `α` otherwise. -/
@[inline] instance {α : Type} [lower : Numeric.QuotientArithmetic α] :
    Numeric.QuotientArithmetic (Dual α) where
  supported := lower.supported
  depth := lower.depth + 1
  addWithFlags x y :=
    let (re, a) := lower.addWithFlags x.primal y.primal
    let (du, b) := lower.addWithFlags x.tangent y.tangent
    (⟨re, du⟩, a ||| tangentFlags lower b)
  subWithFlags x y :=
    let (re, a) := lower.subWithFlags x.primal y.primal
    let (du, b) := lower.subWithFlags x.tangent y.tangent
    (⟨re, du⟩, a ||| tangentFlags lower b)
  mulWithFlags x y :=
    let (re, a) := lower.mulWithFlags x.primal y.primal
    let (left, b) := lower.mulWithFlags x.tangent y.primal
    let (right, c) := lower.mulWithFlags x.primal y.tangent
    let (du, d) := lower.addWithFlags left right
    (⟨re, du⟩, a ||| tangentFlags lower (b ||| c ||| d))
  divWithFlags x y :=
    checkedDiv lower x y
  encode := encode lower
  decode | .dual re du => do
    let re ← lower.decode re
    let du ← lower.decode du
    return ⟨re, du⟩
  copyPrimal native exact := ⟨lower.copyPrimal native.primal exact.primal, exact.tangent⟩
  merge flags ordinary repaired :=
    let flags := primalFlags lower flags
    ⟨if flags == 0 then ordinary.primal else lower.merge flags ordinary.primal repaired.primal,
      repaired.tangent⟩
  recover flags inputs exact ordinary :=
    let primal := lower.recover (primalFlags lower flags) (fun i => (inputs i).primal) exact
      ordinary.primal
    let tangent :=
      if flags == 0 then ordinary.tangent
      else if h : ∀ i, (encode lower (inputs i)).isSome then
        let value := exact fun i =>
          (⟨(encode lower (inputs i)).get (h i), true⟩ : Numeric.Exact (lower.depth + 1))
        match value.defined, value.tree with
        | true, .dual _ du => (lower.decode du).getD ordinary.tangent
        | false, _ => ordinary.tangent
      else ordinary.tangent
    ⟨primal, tangent⟩

/--
Division uses the quotient rule $(x/y)'=(x'y-xy')/y^2$ at every nesting depth.

For native binary32/64 coefficient trees, ordinary operations keep this evaluation order. If any
enclosed operation exposes a nonfinite or subnormal value, including a nonzero product or quotient
rounded to zero, the quotient is recovered (`Numeric.QuotientArithmetic.recover`). The primal is the
quotient of the primals at `α`, which replays the same way at an inner depth and is the native
quotient at a scalar carrier, so a flag that only the tangent raises, as an overflowing `y²`, leaves
it unchanged. The tangent is evaluated over exact rational coefficients, and each of its
coefficients is rounded independently to its native format. A representable mixed derivative can
therefore survive an intermediate overflow or underflow at an inner depth. Replay requires all input
coefficients finite and the denominator's scalar primal nonzero. Otherwise the native quotient-rule
tangent is returned. An unrepresentable exact coefficient rounds to infinity or zero, and
coefficients are never clamped or deleted.

Each replay covers one quotient of the given coefficient trees. Rounding before entry is
irreversible, and ordinary rounding and cancellation outside a detected range event keep their
native semantics. Carriers without checked coefficient arithmetic evaluate $(x'y-xy')/y^2$. If $y^2$
is zero or not finite or that tangent is not finite, while the inputs and the quotient are finite
and the quotient of a nonzero numerator is nonzero, they evaluate $(x'-(x/y)y')/y$.
-/
@[inline] instance instDiv {α : Type} [Div α] [Mul α] [Sub α] [BEq α] [Zero α]
    [Numeric.QuotientArithmetic α] : Div (Dual α) :=
  ⟨fun x y =>
    let ops : Numeric.QuotientArithmetic (Dual α) := inferInstance
    if ops.supported then
      let (result, flags) := ops.divWithFlags x y
      if flags == 0 then result
      else ops.recover flags ![x, y] (fun x => x 0 / x 1) result
    else
      let quotient := x.primal / y.primal
      let denom := y.primal * y.primal
      let tangent := (x.tangent * y.primal - x.primal * y.tangent) / denom
      let needsFallback := denom == 0 || !((denom - denom) == 0) ||
        !((tangent - tangent) == 0)
      let finiteInputs := (x.primal - x.primal) == 0 && (x.tangent - x.tangent) == 0 &&
        (y.primal - y.primal) == 0 && (y.tangent - y.tangent) == 0
      let quotientRoundedAway := quotient == 0 && !(x.primal == 0)
      let derivative :=
        if needsFallback && finiteInputs && (quotient - quotient) == 0 &&
            !quotientRoundedAway then
          (x.tangent - quotient * y.tangent) / y.primal
        else tangent
      ⟨quotient, derivative⟩⟩

/-- Boolean equality compares primals only (tangents are treated as metadata). -/
instance {α : Type} [BEq α] : BEq (Dual α) where
  beq x y := x.primal == y.primal
/-- Strict order compares primals only. -/
instance {α : Type} [LT α] : LT (Dual α) where
  lt x y := x.primal < y.primal
/-- Non-strict order compares primals only. -/
instance {α : Type} [LE α] : LE (Dual α) where
  le x y := x.primal ≤ y.primal

/--
Take the larger primal and its tangent. Equal primals split the tangent equally between the two
arguments, matching the graph's elementwise maximum rule. The shared average scales before adding
and replays finite coefficients if halving loses range. Neither an overflowing raw sum nor two
rounded-zero halves should erase a representable average. An unordered pair also averages the
tangents, and its primal is the scalar's `Max.max`. For `Float` and `Float32` that is core
`Float.maximum` and `Float32.maximum`, IEEE 754-2019 `maximum`: a NaN where either primal is a NaN,
and `+0` for two zeros of opposite signs.
-/
instance {α : Type} [Context α] : Max (Dual α) where
  max x y :=
    if x.primal > y.primal then x
    else if y.primal > x.primal then y
    else
      ⟨Max.max x.primal y.primal, Numeric.average x.tangent y.tangent⟩

/-- Elementwise minimum uses the same equal split at a tie as the graph's minimum rule. An
unordered pair also averages the tangents, and its primal is the scalar's `Min.min`. For `Float`
and `Float32` that is core `Float.minimum` and `Float32.minimum`, IEEE 754-2019 `minimum`: a NaN
where either primal is a NaN, and `-0` for two zeros of opposite signs. -/
instance {α : Type} [Context α] : Min (Dual α) where
  min x y :=
    if x.primal < y.primal then x
    else if y.primal < x.primal then y
    else
      ⟨Min.min x.primal y.primal, Numeric.average x.tangent y.tangent⟩

/-- Coerce naturals into dual numbers with zero tangent. -/
instance {α : Type} [Context α] : NatCast (Dual α) where
  natCast n := ⟨(n : α), 0⟩

/-- Forward-mode chain rule implementations for `MathFunctions` over dual numbers. -/
instance instMathFunctions {α : Type} [Context α] : MathFunctions (Dual α) where
  exp x := ⟨MathFunctions.exp x.primal, Context.expMul x.primal x.tangent⟩
  tanh x :=
    let th := MathFunctions.tanh x.primal
    ⟨th, Numeric.tanhBackward x.primal x.tangent⟩
  cosh x :=
    let ch := MathFunctions.cosh x.primal
    ⟨ch, MathFunctions.sinh x.primal * x.tangent⟩
  sinh x :=
    let sh := MathFunctions.sinh x.primal
    ⟨sh, MathFunctions.cosh x.primal * x.tangent⟩
  sqrt x :=
    let r := MathFunctions.sqrt x.primal
    ⟨r, if x.primal > 0 then Numeric.sqrtBackward r x.tangent else 0⟩
  abs x := ⟨Algebraic.abs x.primal, Context.sign x.primal * x.tangent⟩
  log x :=
    ⟨MathFunctions.log x.primal, x.tangent / x.primal⟩
  pi := ⟨MathFunctions.pi, 0⟩
  cos x :=
    ⟨MathFunctions.cos x.primal, -(MathFunctions.sin x.primal) * x.tangent⟩
  sin x :=
    ⟨MathFunctions.sin x.primal, (MathFunctions.cos x.primal) * x.tangent⟩

/--
Power rule for `x^y` over dual numbers.

If the exponent tangent is identically zero, the tangent is $yx^{y-1}x'$, computed without a
logarithm or a division by the base, which covers polynomial derivatives at zero and at negative
inputs. The zero test inspects all nested coefficients, primals and tangents alike. A varying
exponent uses the logarithmic rule on the scalar backend's domain. When its arithmetic loses
range, a bounded positive-base enclosure combines both directions before rounding.
-/
instance {α : Type} [Context α] : Pow (Dual α) (Dual α) where
  pow x y :=
    let r : α := x.primal ^ y.primal
    let dr : α :=
      if Algebraic.isZero y.tangent then
        Numeric.powBackwardBase Algebraic.isZero x.primal y.primal x.tangent
      else
        Numeric.powJVP x.primal y.primal r x.tangent y.tangent
    ⟨r, dr⟩

/-- Lift a scalar `Context` to dual numbers by deciding comparisons on primals. -/
instance instContext {α : Type} [Context α] : Context (Dual α) where
  sqrtNat n := ⟨Context.sqrtNat (α := α) n, 0⟩
  isZero x := Algebraic.isZero x.primal && Algebraic.isZero x.tangent
  -- The zero-weight test of each product of the product rule `(w v)' = w' v + w v'`.
  weightedMul w v := ⟨Algebraic.weightedMul w.primal v.primal,
    Algebraic.weightedMul w.tangent v.primal + Algebraic.weightedMul w.primal v.tangent⟩
  defaultEpsilon := ⟨Algebraic.defaultEpsilon (α := α), 0⟩
  decidableGT := fun x y => (Algebraic.decidableGT) x.primal y.primal
  detach? := some fun x => ⟨Context.detach x.primal, 0⟩
  straightThrough? := some fun x y => ⟨Context.straightThrough x.primal y.primal, x.tangent⟩
  ratCast value := ⟨(value : α), 0⟩
  -- `x / n` for the constant count `n` has tangent `x' / n`: each part divided once.
  divNat x n := ⟨Algebraic.divNat x.primal n, Algebraic.divNat x.tangent n⟩
  -- Each coefficient separately, so a coefficient whose sum loses range does not change the others.
  addSub x y z :=
    ⟨Algebraic.addSub x.primal y.primal z.primal, Algebraic.addSub x.tangent y.tangent z.tangent⟩
  -- Tangents follow the mathematical functions and ignore their rounding-compensation branches.
  sigmoid x := ⟨Context.sigmoid x.primal, Numeric.sigmoidBackward x.primal x.tangent⟩
  log1p x := ⟨Context.log1p x.primal, Numeric.log1pBackward x.primal x.tangent⟩
  expm1 x := ⟨Context.expm1 x.primal, Context.expMul x.primal x.tangent⟩
  -- `(exp x - 1 - x)' = (exp x - 1) * x'`.
  expm1x x := ⟨Context.expm1x x.primal, Context.expm1 x.primal * x.tangent⟩
  -- The product rule for `exp x * w` with `(exp x)' = exp x * x'`.
  expMul x w :=
      ⟨Context.expMul x.primal w.primal, Context.expMul x.primal (x.tangent * w.primal + w.tangent)⟩
  copysign x y :=
      ⟨Algebraic.copysign x.primal y.primal, Context.copysignJVP x.primal y.primal x.tangent⟩
  -- `(a b / c)' = a' b / c + a b' / c - c' a b / c²`, summed by `Context.mulDivTangent`, which
  -- forms the last term from `a`, `b` and `c` and rounds the exact tangent once where the checked
  -- sum of the terms loses range.
  mulDiv a b c :=
    ⟨Algebraic.mulDiv a.primal b.primal c.primal,
      Context.mulDivTangent a.primal b.primal c.primal a.tangent b.tangent c.tangent⟩
  -- The tangent `2 x x'` of `Op.square`'s rule, rounded once.
  square x := ⟨Algebraic.square x.primal, Algebraic.mulDiv x.primal x.tangent ((1 / 2 : Rat) : α)⟩
  isNaN x := Algebraic.isNaN x.primal
  isInf x := Algebraic.isInf x.primal
  quietNaN x := ⟨Algebraic.quietNaN x.primal, x.tangent⟩
  -- The IEEE primal of the tie with the average tangent of `Max (Dual α)` and `Min (Dual α)`.
  -- The primal goes through `extremaTie` itself, so nested duals average at every level.
  extremaTie x y r :=
    ⟨Algebraic.extremaTie x.primal y.primal r.primal, Numeric.average x.tangent y.tangent⟩
  tan x :=
    let t := Context.tan x.primal
    ⟨t, (1 + t * t) * x.tangent⟩
  exp2 x :=
    let y := Context.exp2 x.primal
    ⟨y, y * MathFunctions.log (1 + 1 : α) * x.tangent⟩
  log2 x := ⟨Context.log2 x.primal, x.tangent / (x.primal * MathFunctions.log (1 + 1 : α))⟩
  log10 x := ⟨Context.log10 x.primal, x.tangent / (x.primal * MathFunctions.log ((10 : Nat) : α))⟩
  -- The chain rules of `Tensor.asinhBackward`, `acoshBackward`, `atanhBackward` and
  -- `hypotBackward`, so that a tangent is the registered operator's JVP.
  asinh x := ⟨Context.asinh x.primal,
    Numeric.asinhBackward (Context.hypot x.primal 1) x.tangent⟩
  acosh x := ⟨Context.acosh x.primal, Numeric.acoshBackward x.primal x.tangent⟩
  atanh x := ⟨Context.atanh x.primal, Numeric.atanhBackward x.primal x.tangent⟩
  -- The tangent of the radius is the radial component of the tangent, zero at the origin, and a
  -- zero where the radius overflows and the products `x x'` and `y y'` do not.
  hypot x y :=
    let h := Context.hypot x.primal y.primal
    ⟨h, Numeric.hypotBackward x.primal h x.tangent +
      Numeric.hypotBackward y.primal h y.tangent⟩

/-- Integral roundings are locally constant, so their tangents are zero. `fmod x y` is `x - n y`
for the truncated exact quotient `n`, locally constant, so its tangent is `x' - y' n`, with `n`
from `Context.fmodQuotient x y`, exact while `|n| < 2 ^ (p - 2)` at precision `p` (PyTorch's
truncates the rounded quotient). -/
instance {α : Type} [Context α] [Rounding α] : Rounding (Dual α) where
  floor x := ⟨Rounding.floor x.primal, 0⟩
  ceil x := ⟨Rounding.ceil x.primal, 0⟩
  trunc x := ⟨Rounding.trunc x.primal, 0⟩
  round x := ⟨Rounding.round x.primal, 0⟩
  fmod x y :=
      ⟨Rounding.fmod x.primal y.primal,
      x.tangent - y.tangent * Context.fmodQuotient x.primal y.primal⟩

/-- The error function with tangent `2 / √π * exp (-x²) * x'`. -/
instance {α : Type} [Context α] [Erf α] : Erf (Dual α) where
  erf x :=
    ⟨Erf.erf x.primal, (1 + 1) / MathFunctions.sqrt (MathFunctions.pi : α) *
      MathFunctions.exp (-(x.primal * x.primal)) * x.tangent⟩

/--
Differentiate the polar angle in real coordinates away from the origin and branch cut, and the
inverse trigonometric functions with the tangent schedules of the registered operators' JVPs.

Scaling both coordinates avoids squaring a large magnitude. At the origin, where the angle has no
classical derivative, the tangent is zero. The primal keeps the component backend's signed-zero
and branch-cut convention. The shared tangent rule combines the original finite coefficients if
scaled seeds lose range or their products cancel. The tangents of `atan`, `asin` and `acos` are
`dx / (x * x + 1)`, or `dx / x / x` where that denominator is not finite, `dx / √((1 - x)(1 + x))`
and `-(dx / √((1 - x)(1 + x)))`, as `Tensor.atanBackward`, `asinBackward` and `acosBackward` compute
them.
-/
instance instInverseTrig {α : Type} [Context α] [InverseTrig α] :
    InverseTrig (Dual α) where
  atan2 y x :=
    ⟨InverseTrig.atan2 y.primal x.primal,
      Numeric.atan2JVP x.primal y.primal x.tangent y.tangent⟩
  atan x := ⟨InverseTrig.atan x.primal, Numeric.atanBackward x.primal x.tangent⟩
  asin x :=
      ⟨InverseTrig.asin x.primal, x.tangent / MathFunctions.sqrt ((1 - x.primal) * (1 + x.primal))⟩
  acos x :=
      ⟨InverseTrig.acos x.primal,
      -(x.tangent / MathFunctions.sqrt ((1 - x.primal) * (1 + x.primal)))⟩

end Dual

namespace DualTensor

/--
Combine a primal tensor and a tangent tensor into a dual tensor, the tensor-level analogue of
`Dual.mk`.
-/
def withTangents {α : Type} [Storage α]
    [Storage (Dual α)]
    {s : Shape} (primal tangent : Tensor α s) : Tensor (Dual α) s :=
  Tensor.zipWith Dual.mk primal tangent

/-- Project the tangent part of a dual tensor. -/
def tangent {α : Type} [Storage α]
    [Storage (Dual α)] {s : Shape}
    (tensor : Tensor (Dual α) s) : Tensor α s :=
  Tensor.map Dual.tangent tensor

end DualTensor

end TorchLean

import VersoManual
-- The executable examples use FloatLib directly. The imports below supply TorchLean's bounds.
import FloatLib
import TorchLean.Verify.Floats.Rounded
import TorchLean.Verify.RuntimeApprox.NF.CROWN
import TorchLean.Verify.LibTorch.Contract
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open FloatLib.Numerics
open FloatLib.Floats.Formats.Flocq

-- The bounds quoted below are stated once for every `NF β fexp rnd` with round-to-nearest, in
-- these two namespaces. Opening them keeps the displayed `#check` lines short.
open TorchLean.Roundoff TorchLean.NF

-- TorchLean specializes rounded-real error bounds at binary32.
open TorchLean

-- The native arithmetic contract states agreement with a native provider as a hypothesis, and the
-- section on native execution quotes it directly.
open LibTorch.Contract

-- Verso compares each `leanOutput` block against the real compiler message. Several signatures
-- below print wider than this file's 100-column limit, so those blocks ask for
-- `whitespace := lax`, which ignores where the expected text happens to be wrapped. The
-- rendered page still shows the message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (ofBits32 ofFloat32)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: carrying a real-valued verification result to Float32 execution. -/

#doc (Manual) "Float32 Soundness" =>
%%%
tag := "fp32-soundness"
file := "Float32-Soundness"
%%%

This page states which floating-point semantics TorchLean's binary32 results are about and which
operations each result covers. Three semantics appear, from the most abstract to the most concrete:

- *The rounded-real proof model* `Rounded .binary32`: exact real arithmetic followed by
  nearest-even rounding onto the binary32 grid, with gradual underflow and without NaN, infinity,
  signed zero or an upper exponent bound. The single-operation half-ULP bound holds in every
  format. The linear-layer bound, the network bounds for `Linear → ReLU → Linear` and for a
  three-layer tanh MLP, and the IBP inflation theorem are stated for every rounded-real format
  `NF β fexp rnd` with round-to-nearest, and `Rounded .binary32` is one instance.
- *FloatLib binary32* (`ExecFloat.Binary 8 23`): an executable model of all 32-bit encodings.
  Exact bridge theorems identify its finite results with the `Rounded format` operation for
  addition, subtraction, multiplication, division, fused multiply-add, square root and maximum,
  and its minimum and order on finite operands with those of the reals. Its `exp` and `log` are
  correctly rounded for finite inputs in their domains whose exact results lie below the overflow
  threshold, and TorchLean's configured inverse trigonometric functions are correctly rounded on
  their domains. Its `tanh` has no error theorem.
- *Native providers*, such as a LibTorch kernel: agreement with FloatLib's addition, subtraction,
  multiplication, division, square root and fused multiply-add is a hypothesis, `Agreement`, from
  which the half-ULP bound follows for every finite native result on the operation's domain.

These results exist to carry a margin proved over the reals to a rounded execution. Suppose a
verifier over the reals proves that the winning logit leads a competitor by `0.12`. If each
rounded logit may move by `0.03`, the winner may move down while the competitor moves up, leaving

$$`0.12-0.03-0.03=0.06.`

The remaining margin is positive. With an original margin of `0.04`, the same two error budgets
leave a negative lower bound and don't establish that the winner survives. Both comparisons are
exact real arithmetic:

```lean
-- Pay the possible error of both competing logits before
-- testing the remaining margin.
example : (0.12 : ℝ) - 0.03 - 0.03 = 0.06 := by
  norm_num

example : (0.04 : ℝ) - 0.03 - 0.03 < 0 := by
  norm_num
```

The second calculation doesn't show that the rounded classifier changes its answer, only that the
error budget is too large to rule out a change.

Justifying the `0.03` takes four steps: choose a binary32 model, derive an error budget for each
operator, compose those bounds through the network, and subtract the result from the verifier's
final margin.

The direction of each inequality matters. Protecting the winner needs a lower bound on its rounded
logit and an upper bound on the competitor's rounded logit, and an absolute error estimate gives
both. A negative remaining lower bound makes the argument inconclusive without exhibiting an input
that changes the prediction, so a verifier can report an insufficient numerical margin without
mistaking it for a counterexample to the network's property.

# Binary32 Representation

Rounding error depends on the spacing of representable values. FloatLib's binary32 is
`ExecFloat.Binary 8 23`, with eight exponent bits and twenty-three stored fraction bits. FloatLib
exposes its encoding as a `UInt32` and decodes a finite value as a dyadic rational. In the four
decoded records below, `significand` is a nonnegative integer and `exponent` its power-of-two
scale. With `negative := false` the value is `significand * 2^exponent`, and a true `negative` flag
negates it.

```lean (name := fpsGrid)
-- Decode exact grid points at one and at both ends of the
-- finite binary32 range.
-- The word 0x3f800000 encodes one.
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  (ofBits32 0x3f800000))
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  (ExecFloat.Binary.nextUp (ofBits32 0x3f800000)))
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  (ofBits32 1))
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  (ofBits32 0x7f7fffff))
```

```leanOutput fpsGrid (whitespace := lax)
some { negative := false, significand := 8388608, exponent := -23 }
```

```leanOutput fpsGrid (whitespace := lax)
some { negative := false, significand := 8388609, exponent := -23 }
```

```leanOutput fpsGrid (whitespace := lax)
some { negative := false, significand := 1, exponent := -149 }
```

```leanOutput fpsGrid (whitespace := lax)
some { negative := false, significand := 16777215, exponent := 104 }
```

In the first record, one appears as $`2^{23}\cdot2^{-23}`, so the significand carries 24 bits and
the grid immediately above `1` has spacing $`2^{-23}`: the next float above `1` is
`8388609 * 2^-23`. The largest finite float is $`(2^{24}-1)\cdot2^{104}`, and the smallest positive
float is $`1\cdot2^{-149}`, which FloatLib also returns as an exact rational:

```lean (name := fpsMinSub)
-- The rational output exposes the minimum subnormal without
-- decimal rounding.
#eval ExecFloat.Binary.toRat? (ExecFloat.Binary.ofBits32 1)
```

```leanOutput fpsMinSub (whitespace := lax)
some (1 / 713623846352979940529142984724747568191373312)
```

The exponent function of the proof model is `fltExp (-149) 24`. Evaluated at a normal and at a
subnormal magnitude, it gives the two spacing exponents `-23` and `-149` of the decoded values:

```lean
-- The same exponent policy describes normal spacing and the
-- fixed subnormal floor.
example : Model.fexpOf FloatFormat.binary32 1 = -23 := by
  decide

example :
    Model.fexpOf FloatFormat.binary32 (-200) = -149 := by
  decide
```

`fltExp emin prec` is `fun e => max (e - prec) emin`. Here `e` is the magnitude exponent, and
the result gives the exponent of the grid spacing. In the normal range, subtracting `prec` lets
the spacing track the magnitude. Near zero, the lower limit fixes the spacing at
$`2^{\mathtt{emin}}`, allowing successively smaller subnormal significands on the same grid.

The table compares these exact values with the `float32` metadata of PyTorch and NumPy. The field
names `smallest_subnormal` and `nmant` are NumPy's (the two libraries' `finfo` interfaces differ),
and the printed decimals approximate the same format limits.

:::table +header
*
  * quantity
  * Lean, from FloatLib binary32
  * PyTorch / NumPy `float32`
*
  * step above `1`
  * `8388609 * 2^-23`, so $`2^{-23}`
  * `finfo.eps = 1.1920929e-07`
*
  * smallest positive
  * `1 * 2^-149`
  * `smallest_subnormal = 1e-45`
*
  * largest finite
  * `16777215 * 2^104`
  * `finfo.max = 3.4028235e+38`
*
  * significand bits
  * `significand` reaches $`2^{24}-1`
  * `finfo.nmant = 23` plus the hidden bit
:::

The decoded significand isn't the stored fraction field. At one, the decoded integer includes the
leading bit that normal binary32 values leave implicit in their encoding. The subnormal record
instead has significand one and the fixed exponent `-149`, with no leading bit to recover, which
is why the printed integers differ so much in size. All four records have the same interpretation,
an integer times a power of two, so they compare exactly, independently of how many decimal places
a printer chooses.

# Decimal Rounding In Binary32

Whether the familiar binary64 example `0.1 + 0.2 != 0.3` holds depends on the precision. With the
binary32 operations shown here, the sum and the literal round to the same value:

```lean (name := fpsFolklore)
-- Check both equality and exact decoding for this
-- precision-dependent decimal example.
#eval
  (ofFloat32 0.1 : FloatLib.Floats.Binary32) +
    ofFloat32 0.2 == ofFloat32 0.3
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  ((ofFloat32 0.1 : FloatLib.Floats.Binary32) +
    ofFloat32 0.2))
#eval Model.toDyadic? (ExecFloat.Binary.toModel
  (ofFloat32 0.3 : FloatLib.Floats.Binary32))
```

```leanOutput fpsFolklore (whitespace := lax)
true
```

```leanOutput fpsFolklore (whitespace := lax)
some { negative := false, significand := 10066330, exponent := -25 }
```

```leanOutput fpsFolklore (whitespace := lax)
some { negative := false, significand := 10066330, exponent := -25 }
```

PyTorch gives the same answer in `float32`:

```
>>> # Use binary32 explicitly; the familiar binary64 example
>>> # answers a different question.
>>> import torch
>>> t = lambda v: torch.tensor(v, dtype=torch.float32)
>>> bool(t(0.1) + t(0.2) == t(0.3))
True
```

Rounding `0.1` and `0.2` to 24 bits, adding exactly and rounding once more lands on the same grid
point as rounding `0.3` itself. The coincidence depends on the precision.

Changing precision therefore requires recomputing the relevant error budgets. Moving from `float32`
to `bfloat16`, which has eight significand bits, reuses the generic format theory, but the
binary32-specific bridges, constants and composed budgets need new specializations, and changing
one exponent function doesn't establish a new native backend bridge.

The shared grid point `10066330 * 2^-25` isn't the rational number three tenths. `ofFloat32`
imports Lean's native `Float32` arguments by their interchange words, so the decimal literals have
already been rounded to binary32, and the addition and comparison then use FloatLib's configured
operations. The example says nothing about decimal fractions becoming exactly representable.

# Machine Epsilon And Unit Roundoff

The spacing at one and the unit roundoff are different constants, though both are sometimes called
"machine epsilon". Two additions distinguish them:

```lean (name := fpsEps)
-- Compare a half-spacing tie with an increment of one full
-- spacing.
#eval
  let one := ofBits32 0x3f800000
  one + ofBits32 0x33800000 == one
#eval
  let one := ofBits32 0x3f800000
  one + ofBits32 0x34000000 == one
```

```leanOutput fpsEps (whitespace := lax)
true
```

```leanOutput fpsEps (whitespace := lax)
false
```

The two bit patterns are $`2^{-24}` and $`2^{-23}`. Adding $`2^{-24}` to `1` gives back `1`,
because the exact sum sits exactly halfway between `1` and its neighbour and ties round to even.
Adding $`2^{-23}` moves to the next float. So $`2^{-23}` is the spacing, reported by NumPy as
`finfo(float32).eps`, and $`2^{-24}`, half the spacing immediately above `1`, is what Higham calls
the unit roundoff $`u`. Both constants appear in TorchLean. The absolute error theorem uses half
the local ULP, which also accounts for the fixed spacing in the subnormal range.

The spacing at `1` is a theorem:

```lean
-- Express one as a radix power so the generic ULP theorem
-- applies directly.
theorem fpsUlpOne :
    Model.ulpAt FloatFormat.binary32 1 = 1 / 8388608 := by
  have h : (1 : ℝ) = bpow binaryRadix 0 := by
    simp [bpow]
  change ulp binaryRadix
    (Model.fexpOf FloatFormat.binary32) 1 = _
  rw [h, ulp_bpow]
  change bpow binaryRadix (-23) = _
  norm_num [bpow, Radix.toReal, binaryRadix]
```

The rounding theorem holds at every real `x`, representable or not. (At a grid point such as $`1`
the actual rounding error is zero.)

```lean
-- Instantiate the nearest-rounding theorem at an arbitrary
-- exact real result.
theorem fpsHalfUlp (x : ℝ) :
    |Model.roundAt FloatFormat.binary32 x - x| ≤
      Model.ulpAt FloatFormat.binary32 x / 2 := by
  exact error_bound_ulp (β := binaryRadix)
    (fexp := Model.fexpOf FloatFormat.binary32)
    nearestEven x
```

The absolute half-ULP form holds where a uniform relative-error form fails. At the midpoint between
zero and the least positive subnormal, rounding to zero loses the entire nonzero value, so the
relative error is one, while the absolute error is half the subnormal spacing. `fpsHalfUlp` covers
that point with the same statement it uses near one, whereas a relative estimate with the
normal-range unit roundoff needs a hypothesis excluding underflow.

Rounding also breaks associativity, which is why the evaluation order belongs in an error bound.
Adding the same two increments in different orders gives different results:

```lean (name := fpsAssoc)
-- Only the parentheses change, and each addition still
-- rounds independently.
#eval
  let one := ofBits32 0x3f800000
  let halfUlp := ofBits32 0x33800000
  (one + halfUlp) + halfUlp == one
#eval
  let one := ofBits32 0x3f800000
  let halfUlp := ofBits32 0x33800000
  one + (halfUlp + halfUlp) == one
```

```leanOutput fpsAssoc (whitespace := lax)
true
```

```leanOutput fpsAssoc (whitespace := lax)
false
```

Left to right, each $`2^{-24}` is absorbed separately and the result is `1`. Grouped to the right,
the two halves first combine exactly into $`2^{-23}`, which survives the second addition. PyTorch
gives the same two results:

```
>>> # Repeat both associations with the same binary32
>>> # midpoint increment.
>>> e = t(2.0) ** -24
>>> bool((t(1.0) + e) + e == t(1.0))
True
>>> bool(t(1.0) + (e + e) == t(1.0))
False
```

A floating-point sum of $`n` terms has one value per evaluation order. Our dot-product bound is
therefore stated for a specific fold, and an error claim about a GPU kernel has to specify the
kernel's reduction order.

# Rounded Reals And Executable Formats

`Rounded format` is TorchLean's rounded-real proof model, used here at `FloatFormat.binary32`:

```
-- The proof model fixes binary radix, gradual underflow,
-- and nearest-even rounding.
abbrev Rounded (format : FloatFormat) :=
  NF binaryRadix (Model.fexpOf format) nearestEven
```

In this model, arithmetic is performed exactly over the reals and then rounded to the
binary32-precision grid with gradual underflow and nearest-even rounding, following the rounded-real
construction of {Informal.citep flocq2011}[]. An error such as `round(x + y) - (x + y)` can then be
bounded with real analysis. A bit-level model needs decoding and an operation-agreement theorem to
reach the same comparison.

`Rounded .binary32` has no NaN, infinity, signed zero, exception flags or upper exponent cutoff. It
describes rounding error, not every binary32 behavior, and connecting it to native code requires a
separate account of those cases, whose numerical consequences {Informal.citet goldberg1991}[]
discusses.

The two ends of the format show where the models agree and where they differ. At the bottom they
agree, because `Rounded .binary32` keeps the same smallest step:

```lean
-- Specialize the spacing theorem at binary32.
example :
    Model.ulpAt FloatFormat.binary32 0 =
      bpow binaryRadix (-149) := by
  exact ulp_zero_flt (β := binaryRadix)
    FloatFormat.binary32.minSubnormalExponent
    (FloatFormat.binary32.fracWidth + 1) (by positivity)
```

Under nearest-even rounding, an exact magnitude at or below half of $`2^{-149}` rounds to zero. The
value below lies exactly halfway between zero and the least positive subnormal, and both models
resolve the tie toward zero:

```lean (name := fpsUnderflow)
-- The midpoint between zero and the least positive
-- subnormal rounds to even zero.
#eval ExecFloat.Binary.isZero (ofBits32 1 / 2)
```

```leanOutput fpsUnderflow (whitespace := lax)
true
```

At the upper end, adding the largest finite binary32 value to itself produces infinity in FloatLib
binary32, while the rounded-real model, which has no upper cutoff, represents the rounded sum as a
finite real value:

```lean (name := fpsOverflow)
-- Finite operands can overflow, so input finiteness alone
-- is insufficient for a bridge.
#eval ExecFloat.Binary.isInfinite
  (ofBits32 0x7f7fffff + ofBits32 0x7f7fffff)
```

```leanOutput fpsOverflow (whitespace := lax)
true
```

Without an upper exponent cutoff, `Rounded .binary32` arithmetic is total, with unbounded
exponents, and connecting it to a network execution requires finite-path hypotheses. FloatLib
binary32 represents all 32-bit encodings, including NaN, infinity, subnormals and signed zero, and
is the model for claims that depend on those cases or on exact result bits. The source of the
[rounded-real proof
semantics](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/Floats/Rounded.lean)
and {ref "floats"}[Floating-Point Semantics], for the FloatLib representation and arithmetic,
document the two APIs.

Exact bridge theorems join the models for covered finite-path operations: basic arithmetic, FMA,
square root, order, and min/max. `IEEE754.toRounded x hx` reads a configured value `x` with a
finiteness proof `hx` as a point of `Rounded format`; a NaN or an infinity has no rounded reading.
`IEEE754.toRounded_add`, `toRounded_sub`, `toRounded_mul`, `toRounded_div`, `toRounded_fma`,
`toRounded_sqrt` and `toRounded_max` state that a finite configured result reads as the
`Rounded format` operation on the read operands, whose finiteness follows from the result's.
Their qualifications are operation-specific. `toRounded_div` also asks for a finite divisor,
because a finite value divided by an infinity is a finite signed zero; that case stays on `Model`
(`IEEE754.model_div_eq_zero_of_isInfinite_right`). The total division bridge assumes a finite
quotient, while the dyadic form states a nonzero-denominator condition explicitly. A composite
expression needs finite intermediate results, not merely finite inputs. On IEEE formats, the
configured `exp`, `log`, `atan`, `asin`, `acos` and `atan2` are correctly rounded, while the
approximate `tanh` still needs a separate accuracy or refinement contract. A subnormal result is
finite, but `0/0`, overflow to infinity, and square root of a negative value aren't paths that the
rounded-real theorem silently absorbs.

For a composite expression, finiteness must be available at the point where each bridge is applied.
Finite weights and inputs don't exclude an overflowing product inside a dot product, even if later
terms would cancel it in real arithmetic. Once infinity has appeared, a later subtraction need not
recover the finite real answer. Tracking intermediate ranges is therefore part of transferring the
composed theorem to binary32, and bounding only the network's ideal final output isn't enough.

# Correspondence With Flocq

The float layer follows Flocq's format vocabulary and statement structure
{Informal.citep flocq2011}[], while the corresponding proofs are Lean proofs over Mathlib's reals.
Its source docstrings record the following correspondences:

:::table +header
*
  * Flocq (Rocq)
  * FloatLib / TorchLean (Lean 4)
*
  * `Valid_exp`
  * `ValidExp`, whose one field is literally named `flocq_valid`
*
  * `FLT_exp emin prec`
  * `fltExp emin prec`; `Model.fexpOf FloatFormat.binary32 = fltExp (-149) 24`
*
  * `FLX_exp prec`
  * `flxExp prec`, the same family without a lower cutoff
*
  * `mag`
  * `magnitude`
*
  * `cexp`
  * `cexp`
*
  * `scaled_mantissa`
  * `scaledMantissa`
*
  * `generic_format`
  * `GenericRepresentable`
*
  * `negligible_exp`
  * `negligibleExp`
*
  * `ulp`
  * `ulp`, with descriptor-based specialization `Model.ulpAt`
*
  * `round`
  * `round`, with nearest-even descriptor-based specialization `Model.roundAt`
*
  * `error_le_half_ulp`
  * `error_bound_ulp`
*
  * `error_le_ulp`
  * `round_abs_error_le_ulp`
*
  * `error_lt_ulp`
  * `round_abs_error_lt_ulp_of_inexact`
*
  * relative-error FLT lemmas
  * `relative_error_round_ulp`, `ulp_div_abs_le_FLT_normal`
*
  * `binary_float`, `Bplus` and friends
  * no analogue in `Rounded format` (FloatLib binary32 fills that role)
:::

Three design choices in that table explain the reusable interface.

First, the float layer follows Flocq's generic format instead of a standalone binary32 definition,
since separate format-specific developments would duplicate most of the grid and rounding theory.
In the generic construction a format is a function $`\mathtt{fexp}:\mathbb{Z}\to\mathbb{Z}` plus a
validity condition, so binary32 is a single definition and every bound about it is an instance of a
bound proved once.

The validity class records the conditions on the exponent function that the generic rounding proofs
need. Its `flocq_valid` field and names such as `negligibleExp` keep Flocq's terminology, so the two
definitions can be compared side by side.

`round` takes the rounding mode as a separate argument, and `nearestEven` supplies that choice for
this specialization. Directed interval rounding uses the same format and ULP machinery, but the
half-ULP estimate depends on nearest rounding: the grid alone only determines which values are
representable.

Flocq also contains a bounded-exponent `binary_float` type with the IEEE-754 special values and
proved operations over it. `Rounded format` has no counterpart; FloatLib binary32 plays that
role. Beyond the paper {Informal.citep flocq2011}[], Boldo and Melquiond's *Computer Arithmetic
and Formal Proofs* (ISTE Press, 2017) gives a book-length account of Flocq's approach. TorchLean
imports the corresponding generic theory from `FloatLib.Floats.Formats.Flocq`, and its binary32
specialization and network error bounds build on those Lean definitions and proofs.

# Rounding Error For A Single Operation

Every local rounding term in the bounds below is an instance of one fact: one operation, one
rounding, and half an ULP of the exact real result. For addition:

```lean
-- The bound covers only the rounding of the addition
-- itself.
example (a b : Rounded .binary32) :
    |(a + b).val - (a.val + b.val)| ≤
      Model.halfUlpAt FloatFormat.binary32
        (a.val + b.val) :=
  Model.abs_roundAt_sub_le FloatFormat.binary32
    (a.val + b.val)
```

Here `a.val` is the exact real value of the float `a` and `(a + b).val` the real value of the
rounded sum. They differ by at most `Model.halfUlpAt FloatFormat.binary32` of the exact sum, which
is `Model.ulpAt FloatFormat.binary32` of it divided by two, as in `fpsHalfUlp`. Subtraction,
multiplication, division, square root, `exp`, `log`, the trigonometric and hyperbolic functions,
and `abs` also round their exact real result once, so `Model.abs_roundAt_sub_le` gives each of
them the same bound.

The tolerance is `Model.halfUlpAt FloatFormat.binary32` evaluated at the exact real result of the
operation. It covers the rounding introduced by this step; errors already present in the operands
are accounted for separately when operations are composed. The relative form
`relative_error_round_ulp` is the better tool when the question is about significant digits
instead of an absolute margin.

For the transcendental operations, the single-operation statement is about the NF definition:
evaluate the real function and round its result once. The bound therefore involves no polynomial
approximation, table or range-reduction algorithm. An executable implementation of the function
can introduce approximation error before its final rounding, and `Model.abs_roundAt_sub_le`
doesn't estimate that error. For this reason the tanh network theorem holds over
`Rounded .binary32` while the bridge to an executable `tanh` remains a separate obligation.

The local theorem can be conservative even for addition. If the exact sum is a grid point, its
actual rounding error is zero while the half-ULP allowance stays positive, and a composed bound may
overestimate in this way. Removing such a term requires an exactness argument for that operation at
those operands; a reported budget larger than a measured discrepancy is not such an argument.

# Linear Layer Error Bounds

A single output of a linear layer already combines several rounded operations:

$$`y_i=b_i+\sum_{j=0}^{n-1}W_{ij}x_j.`

The runtime weights, bias and input may already differ from their real counterparts. Each product
is rounded, the dot product accumulates the products in a declared order, and the bias addition
rounds once more. `linearErrorBudget` is the expression obtained by composing the matrix-vector and
final-addition bounds, and `approxTensor_linear` proves that it bounds every output coordinate.

The budget takes error bounds for weights, bias, and input, and the theorem requires approximation
evidence for each of those three quantities:

```lean (name := fpsLinBudget)
-- The budget depends on the rounded layer parameters and
-- rounded input.
#check @linearErrorBudget
```

```leanOutput fpsLinBudget (whitespace := lax)
@linearErrorBudget : {β : Radix} → {fexp : ℤ → ℤ} → [ValidExp fexp] → {rnd : ℝ → ℤ} →
  {inDim outDim : ℕ} → ℝ → ℝ → ℝ → Linear (NF β fexp rnd) inDim outDim →
  Tensor (NF β fexp rnd) [inDim] → ℝ
```

```lean (name := fpsLinThm)
-- Three approximation premises feed the bound for the
-- shaped affine output.
#check @approxTensor_linear
```

```leanOutput fpsLinThm (whitespace := lax)
@approxTensor_linear : ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ}
  [ValidRndToNearest rnd] {inDim outDim : ℕ}
  {WS : Linear ℝ inDim outDim} {xS : Tensor ℝ [inDim]}
  {WR : Linear (NF β fexp rnd) inDim outDim}
  {xR : Tensor (NF β fexp rnd) [inDim]} {epsW epsb epsx : ℝ},
  ApproxTensor NF.toReal WS.weight WR.weight epsW →
    ApproxTensor NF.toReal WS.bias WR.bias epsb →
      ApproxTensor NF.toReal xS xR epsx →
        ApproxTensor NF.toReal (WS.forward xS) (WR.forward xR)
          (linearErrorBudget epsW epsb epsx WR xR)
```

The real side uses `Linear ℝ inDim outDim`. The rounded side uses the same tensor specification
over `NF β fexp rnd`, the reals rounded by the rule `rnd` onto the grid of the exponent function
`fexp` in radix `β`. `Rounded format` is this type on the grid of a binary format, so the theorem
applies to it as stated. `ApproxTensor` relates the two tensors componentwise after interpreting
the rounded values as reals, so the theorem is about a shaped layer, not an isolated scalar
multiplication.

The dot-product budget follows the same index list as the runtime fold. At each index `k`, it adds
three contributions to the accumulated error:

- $`|a_k|\varepsilon_b+|b_k|\varepsilon_a+\varepsilon_a\varepsilon_b`, a bound on existing
  operand errors, including the product of the error budgets
- `ulp(a_k * b_k) / 2`, from rounding the product
- `ulp(acc + prod) / 2`, from rounding the accumulation

The fold starts at an exact zero with budget `0`. The bias addition then contributes one more
$`\varepsilon_x+\varepsilon_y+\mathtt{ulp}(x+y)/2` term, and `Tensor.maxAbs` reduces the
per-coordinate tensor of bounds to one number for the layer. The definitions are in
{src "TorchLean/Verify/RuntimeApprox/NF/Sum.lean"}[`productError` and `listSumBoundState`],
{src "TorchLean/Verify/RuntimeApprox/NF/Linalg.lean"}[`dotBound`] and
{src "TorchLean/Verify/RuntimeApprox/NF/Elementwise.lean"}[`addBoundTensor`].

Two consequences follow. The bound depends on the actual runtime weights and input, not only on
their sizes, because `ulp` is evaluated at the intermediate values: a network whose activations lie
near `1` gets a much smaller budget than one whose activations lie near `10^4`. And the bound is
tied to the left-to-right fold, as the non-associativity example shows, so it doesn't apply to a
reassociated sum.

This is the difference between a proved budget and a tuned tolerance such as the dtype-based
defaults of `torch.testing.assert_close` {Informal.citep pytorch2019}[]. Those defaults are
engineering choices, not a per-model theorem: they aren't derived from the operations a particular
model performs, and they don't indicate when a deeper network needs a looser value. A caller with
`linearErrorBudget` can inspect the budget, compare it with a safety margin, and see whether the
weights, the bias or the input width is responsible when the margin fails.

The budget keeps input sensitivity and arithmetic rounding apart. With exact,
fixed weights and a coordinatewise input error at most `epsx`, the perturbation in row `i` is
bounded by `epsx` times the sum of the absolute weights in that row. Weight uncertainty and rounded
arithmetic then add further terms. A small final dot product doesn't make these contributions
small: large positive and negative products can cancel in the value while their error bounds
accumulate. Following the intermediate magnitudes keeps that cancellation from being mistaken for
numerical accuracy.

# Composed Network Error Bounds

The two-layer ReLU theorem passes the first linear budget through the rounded ReLU rule and uses
the result as the input budget of the second linear layer. The three-layer tanh theorem repeats the
pattern through two smooth activations. Both theorems state their final budget as an explicit
expression, not as an existentially quantified tolerance.

```lean (name := fpsMlpBudget)
-- The two-layer expression carries separate errors for both
-- parameter pairs and the input.
#check @reluTwoLayerMLPErrorBudget
```

```leanOutput fpsMlpBudget (whitespace := lax)
@reluTwoLayerMLPErrorBudget : {β : Radix} → {fexp : ℤ → ℤ} → [ValidExp fexp] →
  {rnd : ℝ → ℤ} → {d0 d1 d2 : ℕ} → ℝ → ℝ → ℝ → ℝ → ℝ → Linear (NF β fexp rnd) d0 d1 →
  Linear (NF β fexp rnd) d1 d2 → Tensor (NF β fexp rnd) [d0] → ℝ
```

Five real errors go into this budget: the weight and bias errors of each layer, and the input
error. The composed correctness theorems are long, so the page elaborates them without displaying
the result. Their conclusion has the same shape as
`approxTensor_linear`, with the network's forward expression in place of the single
`Linear.forward` call:

```lean
-- Inspect the composed network statements rather than
-- assuming closure for every architecture.
#check @approxTensor_reluTwoLayerMLP
#check @tanhThreeLayerMLPErrorBudget
#check @approxTensor_tanhThreeLayerMLP
```

The argument lists show the composition. The three-layer tanh budget takes seven errors, one for
each of its six parameter tensors and one for the input, and the approximation theorem takes
evidence for each of them. The error of each hidden layer, passed through its tanh, is the input
error of the next. These explicit real-valued expressions can be analyzed and bounded further, but
they are noncomputable Lean definitions, so printing them as executable numerical certificates
needs a separate computable bound. ULP-dependent expressions also need not be differentiable
everywhere.

ReLU is 1-Lipschitz, so it doesn't amplify existing forward error. The NF implementation still
wraps `max x 0` in `ofReal`, and its generic bound conservatively adds a half-ULP rounding term.
For representable inputs that rounding is exact, but the composed budget doesn't remove the term
automatically. The tanh theorem accounts for activation rounding as well.

These theorems are specific to the architectures `Linear → ReLU → Linear` and
`Linear → tanh → Linear → tanh → Linear`. They show how the bounds compose and cover the
corresponding examples, but they don't give a binary32 theorem for every model assembled from
arbitrary operations.

In the three-layer theorem, the affine stages consume input and parameter errors. Each tanh stage
turns the error `e` of its pre-activation into `min e 2 + ulp(tanh a) / 2` per coordinate: `tanh` is
1-Lipschitz, and no two of its values differ by more than 2. Small input errors therefore pass
through tanh as they pass through ReLU, plus one rounding term, and exact inputs cost only that
rounding term.

These statements are about forward values. ReLU's Lipschitz property remains valid when an input
perturbation crosses zero, so the forward bound doesn't need a fixed activation pattern. A
derivative theorem asks a different question at zero and needs its own smoothness conditions or
selected-rule interpretation. Nothing in the composed forward budget supplies the missing analytic
derivative at that kink.

# IBP Bounds With Rounding Error

Suppose real IBP proves that an output lies in a box $`[\mathrm{lo},\mathrm{hi}]`, while the rounded
network theorem gives an error `epsOut` at a fixed input. Inflating every output coordinate by that
amount gives

$$`[\mathrm{lo}-\varepsilon_{\mathrm{out}},\;\mathrm{hi}+\varepsilon_{\mathrm{out}}].`

`reluTwoLayerMLP_ibp_sound` proves this construction pointwise for the two-layer ReLU MLP. It
combines the real IBP theorem `CROWN.MLP.boundIBP_sound`, stated over the two layers of
`MLP.forward`, with `approxTensor_reluTwoLayerMLP`, and its `epsOut` is the network's forward-error
budget `reluTwoLayerMLPErrorBudget` above.

```lean
-- Combine real enclosure at the input with the network’s
-- numerical approximation.
#check @reluTwoLayerMLP_ibp_sound
```

The tensor argument makes this budget pointwise in the runtime input. `CROWN.Box.inflate` uses one
amount across output coordinates, but it doesn't make that amount uniform over the input box. A
box-wide enclosure needs an upper bound that dominates the pointwise budget for every admissible
input. The theorem establishes the pointwise result and leaves that estimate to the application.

The enclosure theorem's hypotheses relate four parameter tensors and the exact and rounded inputs.
Its box-membership premise concerns the exact input `xS`, and the rounded input `xR` is related to
it by `ex`, which is then propagated through the network. Requiring `xR` to lie in a similar box
doesn't replace the premise about `xS`. An application must identify
the intended real input and provide both its membership and approximation evidence.

Bounds on parameter magnitudes, activations, and intermediate sums can supply a uniform budget. A
maximum observed over sampled inputs can't replace that proof.

The two margin-transfer lemmas are the formal content of the `0.12` calculation at the top of the
page:

```lean (name := leMargin)
-- An upper-threshold proof must reserve room for upward
-- runtime error.
#check @le_of_real_le_sub_margin
```

```leanOutput leMargin (whitespace := lax)
@le_of_real_le_sub_margin : ∀ {y t z eps : ℝ}, y ≤ t - eps → |z - y| ≤ eps → z ≤ t
```

```lean (name := geMargin)
-- A lower-threshold proof must reserve room for downward
-- runtime error.
#check @ge_of_real_ge_add_margin
```

```leanOutput geMargin (whitespace := lax)
@ge_of_real_ge_add_margin : ∀ {y t z eps : ℝ}, y ≥ t + eps → |z - y| ≤ eps → z ≥ t
```

Here `z` is the real value of the rounded output, such as `NF.toReal yR` for a runtime value `yR`,
so both lemmas hold in every format. For a scalar threshold, `le_of_real_le_sub_margin` and
`ge_of_real_ge_add_margin` apply directly. For a classifier they apply to both logits: the true
logit may fall by its budget and the competitor may rise by its budget, so the real margin must
absorb both, as in the `0.12` example.

Both lemmas have non-strict conclusions: the rounded value may land exactly on the threshold after
using the entire error budget, which suffices for a property stated with `≤` or `≥`. For a unique
winning class, the surviving pairwise margin must instead be strictly positive, unless a separate
argument uses the classifier's tie convention. The final comparison has to match the property being
certified, including whether equality is acceptable.

# Executable Refinement And Native Execution

The results so far are about the rounded reals `Rounded .binary32`. For a network whose
primitives are covered, a claim about FloatLib binary32 can use the exact finite-path bridges and
discharge their domain and finiteness hypotheses. The bridges cover basic arithmetic, FMA, square
root, order and min/max. For `exp` and `log`, the configured binary32 versions are
FloatLib's correctly rounded functions: `ExecFloat.Binary.CorrectlyRounded.toReal_exp_eq_roundAt`
and `toReal_log_eq_roundAt` state that a finite input in the domain whose exact result lies below
the overflow threshold rounds that result once. TorchLean's configured inverse trigonometric
functions round once in the same sense (`ConfiguredBinary.toReal_atan`, `toReal_asin`, `toReal_acos`
and `toReal_atan2`). Their real results are at most $`\pi` in magnitude, so a finite input in the
domain never overflows. `roundoff` has no numerical rule for them, so `#roundoff_coverage` records
their routes as unsupported. FloatLib's `tanh` is an approximation without such a theorem, so the
three-layer tanh MLP theorem remains a result about the `Rounded .binary32` proof model.

FloatLib also proves correspondence with Lean's logical native float model. Its native round-trip
theorem covers every value. Addition and subtraction correspondence require finite inputs, while
their results may overflow. Its square-root theorem covers every configured input through native
export, which canonicalizes NaNs. These are operation-specific statements about Lean's logical
definitions, with the hypotheses shown in {ref "floats"}[Floating-Point Semantics].

Agreement with a compiled provider requires a further account of the native program and its
compilation path. TorchLean's native arithmetic contract (`LibTorch.Contract`) states that
agreement as an assumption and proves its consequences. A native kernel returns a bit word, which
enters as a value of the format, and its agreement with one of FloatLib's operations is a named
hypothesis. For binary32 addition it unfolds as follows:

```lean (name := fpsNativeAgree)
-- Agreement is a proposition about one supplied native
-- function and one of FloatLib's operations.
example (native : FloatLib.Floats.Binary32 →
      FloatLib.Floats.Binary32 → FloatLib.Floats.Binary32 →
      FloatLib.Floats.Binary32) :
    Agreement .add native ↔
      ∀ x y z, EqUpToNaN (native x y z) (x + y) :=
  Iff.rfl
```

`Agreement operation native` is stated in every format of FloatLib's configured binary
family, binary32 and binary64 among them, for FloatLib's addition, subtraction, multiplication,
division, square root and fused multiply-add. The native function takes three operands, of which
an operation reads as many as its arity. The comparison uses a relation that permits differences
in NaN encodings:

```lean (name := fpsAgreeUpToNaN)
-- The comparison deliberately distinguishes equal values
-- from NaN classification.
#check @EqUpToNaN
```

```leanOutput fpsAgreeUpToNaN (whitespace := lax)
@EqUpToNaN : {format : FloatFormat} →
  {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} →
    {code : Type} →
      [ExecFloat.ModelCodec plan (Model format) code] →
        ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan) →
          ExecFloat
            (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan) →
            Prop
```

`EqUpToNaN native reference` holds when the two values are equal, which for values of one format
means equal bit words, or both are NaNs. A native provider can return a different NaN encoding for
an invalid operation (the parity sweep below counts these differences separately), and strict bit
equality would reject it. Allowing the difference loses none of the finite-result consequences: if
the native result is finite, the NaN alternative is impossible.

```lean (name := fpsAgreeFinite)
-- Finiteness eliminates the alternative in which both
-- values are merely NaNs.
#check @EqUpToNaN.eq_of_isFinite
```

```leanOutput fpsAgreeFinite (whitespace := lax)
@EqUpToNaN.eq_of_isFinite : ∀ {format : FloatFormat}
  {plan : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} {code : Type}
  [inst : ExecFloat.ModelCodec plan (Model format) code]
  {native reference :
    ExecFloat (FloatLib.Floats.Formats.BinaryInterchange.Configured.Family format code plan)},
  EqUpToNaN native reference → ExecFloat.Binary.isFinite native = true → native = reference
```

Under the assumption, a finite native sum *is* FloatLib's sum, as a value and not only up to a NaN
payload. The equality also retains the sign of zero, which conversion to a real number erases:

```lean (name := fpsNativeEq)
-- Provider agreement and a finite result identify
-- FloatLib's sum.
example (native : FloatLib.Floats.Binary32 →
      FloatLib.Floats.Binary32 → FloatLib.Floats.Binary32 →
      FloatLib.Floats.Binary32)
    (h : Agreement .add native)
    (x y z : FloatLib.Floats.Binary32)
    (hresult :
      ExecFloat.Binary.isFinite (native x y z) = true) :
    native x y z = x + y :=
  h.eq_of_isFinite x y z hresult
```

And the half-ULP bound follows for the native result in every IEEE format, with the same
finiteness side condition and the operation's `Domain`, which asks for a finite divisor in a
division and a finite operand that is zero or has sign bit `false` in a square root. For binary64
multiplication:

```lean (name := fpsNativeBound)
-- Transfer the reference rounding bound only after
-- that identification.
example (native : FloatLib.Floats.Binary64 →
      FloatLib.Floats.Binary64 → FloatLib.Floats.Binary64 →
      FloatLib.Floats.Binary64)
    (h : Agreement .mul native)
    (x y z : FloatLib.Floats.Binary64)
    (hresult :
      ExecFloat.Binary.isFinite (native x y z) = true) :
    |ExecFloat.Binary.toReal (native x y z) -
        ExecFloat.Binary.toReal x *
          ExecFloat.Binary.toReal y| ≤
      Model.halfUlpAt FloatFormat.binary64
        (ExecFloat.Binary.toReal x *
          ExecFloat.Binary.toReal y) :=
  h.abs_toReal_sub_le trivial hresult
```

`Agreement.abs_toReal_sub_le` covers the six operations at once: `toReal_reference_eq_roundAt`
rounds each exact result once, by FloatLib's `ExecFloat.Binary.toReal_*_eq_roundAt` theorems, and
`Model.abs_roundAt_sub_le` bounds that rounding.

`Agreement` remains an assumption about the provider's operations. `scripts/checks/cuda.sh parity`
tests it in binary32 for addition, multiplication, division, square root and fused multiply-add,
but a finite sweep doesn't establish the universal statements, and no sweep covers subtraction or
binary64. Fast-math settings can break agreement. FMA contraction can also change which expression
is evaluated, and reductions can use different schedules even when each scalar operation satisfies
the contract. Those expression-level choices need their own agreement statements. For the
deterministic CUDA sum, `LibTorch.reduceSumTree` fixes the schedule, and
`LibTorch.abs_toReal_sub_sum_le` bounds a finite native sum that agrees with it. Work on verified
compilation {Informal.citep boldo2015}[] addresses another part of this connection between source
arithmetic and machine execution.

The `float32_semantics` example of {ref "floating-point-literature"}[Rounding Error Analysis] is
regression evidence for one execution path, not an agreement theorem. A complete deployment claim
is a chain of results:

```
-- The hypotheses must describe the same model, input
-- region, and execution path.
real property
  + FP32 approximation budget
  + finite IEEE bridge for each covered primitive
  + native-provider agreement
  = property of the selected execution path
```

Some applications stop earlier because their theorem is about the rounded-real model, which is a
legitimate claim when it says so. {ref "floats"}[*Floating-Point Semantics*] constructs the two
numerical representations, and {ref "verification"}[*Neural Network Verification*] develops the
graph and checker side of the argument.

# Limitations

Applying these results to a complete deployment still requires the following work.

- The budgets are pointwise in the input. Turning `reluTwoLayerMLPErrorBudget` into a box-wide
  constant needs an upper bound valid over the whole input box (not necessarily the least one), and
  no such bound is proved here.
- The architecture-specific theorems cover `Linear → ReLU → Linear` and a three-layer tanh network.
  For other models, {ref "runtime-approximation"}[Runtime Approximation] states
  `RuntimeApprox.backprop_approx` for a reverse graph whose nodes carry proved local error bounds.
  No model is lowered to a reverse graph, so applying it to a model needs the graph, its local
  rules and a proof that the graph computes the model.
- The tanh network theorem doesn't cover the executable `tanh`, one of FloatLib's approximation
  kernels with no error theorem, and the correctly rounded `exp` and `log` don't supply that
  bridge.
- Native agreement remains an assumption. The parity sweep tests concrete inputs and rejects
  finite-bit disagreements, but it proves nothing about other inputs. Contraction and reduction
  schedules need additional expression-level policies, and native conformance rests on tests and
  the declared toolchain boundary.

# References

Binary32 is defined by the [IEEE 754-2019
standard](https://standards.ieee.org/standard/754-2019.html), and the
[Flocq](https://flocq.gitlabpages.inria.fr/) Rocq development supplies the generic-format
vocabulary used by the Lean definitions.

- Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed., SIAM, 2002), the standard
  numerical analysis reference for forward error and stability arguments of the kind TorchLean
  packages into margin-transfer lemmas, and the source of the unit roundoff notation used here.
- Boldo and Melquiond, *Computer Arithmetic and Formal Proofs: Verifying Floating-point Algorithms
  with the Coq System* (ISTE Press, 2017), the book-length account of the library this float layer
  is modelled on.

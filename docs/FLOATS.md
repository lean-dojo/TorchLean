# Floating-point semantics

This is the reference for `TorchLean/Verify/Floats`, the modules that connect TorchLean's tensor
code to FloatLib's floating-point semantics. Its [README](../TorchLean/Verify/Floats/README.md) has
a first example. File names that do not start with `TorchLean/` are relative to
`TorchLean/Verify/Floats`.

TorchLean computes with three kinds of floating-point scalar, and the theorems below relate them:

- **Configured binary values**, `ExecFloat.Binary e f`: FloatLib's executable encodings of a binary
  format with `e` exponent bits and `f` stored fraction bits. In the default IEEE encoding their
  arithmetic has signed zeros, infinities, NaN payloads, rounding modes and status flags; an
  optional encoding argument selects other readings of the special bit patterns.
  `TorchLean.Tensor.ConfiguredBinary` makes these formats scalars of TorchLean's tensors and models.
- **Rounded reals**, `TorchLean.Rounded format`: real numbers whose arithmetic operations round the
  real result once to nearest even on the grid of a binary format (`max` and `min` select an
  operand). A stored value carries no representability invariant, the grid has no upper exponent
  bound, and there are no special values.
- **Native floats**, Lean's `Float32` and `Float`, which compile to host instructions. FloatLib
  relates them to the configured binary32 and binary64 formats through Lean's logical model of
  these types.

A rounding-error theorem compares real values: it reads a finite configured value or a rounded real
as the real number it denotes, and a native float through its import into the configured format
(`ofFloat32`, `ofFloat`). A claim about the sign of a zero or a NaN payload needs equality of
encodings instead.

## Files

- `Rounded.lean`: the rounded reals `TorchLean.Rounded format` of a binary format.
- `IEEE754.lean`: finite rounding equalities for configured IEEE arithmetic, in
  `TorchLean.IEEE754`, and the reading `toRounded` of configured values as rounded reals.
- `IEEE754/Expressions.lean`: a scalar expression AST over any configured IEEE format and its
  finite-evaluation refinement `Expr.toReal_eval`.
- `IEEE754/Reductions.lean`: FloatLib's `ReductionTree` schedules evaluated with configured
  operations, and their error enclosures.
- `IEEE754/Order.lean`: the rounding error of a sum in a `Tensor.ReduceOrder`
  (`abs_fold_add_sub_le`, and `abs_fold_pairwise_sub_le` for `pairwise`).
- `IEEE754/ZeroStart.lean`: the rounding error of a sum in any order from a start value whose real
  value is zero, with no coverage premise, so that the start value may sit at several leaves, as in
  a kernel whose blocks each start from zero (`abs_fold_add_sub_sum_le`).
- `IEEE754/BlockedDot.lean`: the rounding error of FloatLib's blocked dot product with fused
  multiply-add (`BlockedDot.kernelEntry`), the entry of the reproducible matrix product and
  convolution (`abs_kernelEntry_sub_le`).
- `IEEE754/WideSum.lean`: the rounding error of a dot product whose products are rounded in one
  IEEE format, summed from zero in any order in a wider one and converted back once
  (`abs_fold_wide_sub_le`).
- `IEEE754/Native.lean`: the bounds of the zero-start sum and the blocked dot product for Lean's
  native `Float32`, given that the configured computation on the imported values is finite
  (`abs_float32_fold_add_sub_sum_le`, `abs_float32_kernelEntry_sub_le`).

## Rounded reals

`Rounded format` abbreviates `NF binaryRadix (Model.fexpOf format) nearestEven`. At
`FloatFormat.binary32` the exponent function unfolds to `fltExp (-149) 24`: each real operation
rounds to a grid with 24 significant bits and gradual underflow down to the binary32 subnormal
spacing `2^-149`. **The exponent has no upper bound.** NaNs, infinities and signed zeros are absent,
so `Rounded format` has no largest element, and `2^127 + 2^127` is `2^128` in `Rounded .binary32`
where binary32 overflows to `+∞`.

Transferring an executable IEEE result into this model therefore needs a finiteness hypothesis on
that result. `IEEE754.toRounded` reads a finite configured value as a rounded real, and
`toRounded_add`, `toRounded_sub`, `toRounded_mul`, `toRounded_div`, `toRounded_fma`,
`toRounded_sqrt` and `toRounded_max` turn a finite configured result into the `Rounded format`
operation on the read operands.

FloatLib's rounding theorems are stated for any format descriptor and apply to `Rounded format`. In
`FloatLib/Floats/Formats/BinaryInterchange/Analysis/Error.lean`, `Model.abs_roundAt_sub_le` and
`Model.roundAt_mem_Icc` give the half-ULP error of one rounding and the enclosure it implies, and
`Model.relativeError_roundAt_le_of_normal` gives the relative error `2^(1 - p) / 2` in the normal
range, for precision `p`. In `.../Analysis/Sterbenz.lean`, `Model.roundAt_sub_eq_of_sterbenz`
states Sterbenz's lemma: the difference of two representable reals `u` and `v` with `u ≤ 2v` and
`v ≤ 2u` (so both nonnegative) is exact. `Model.roundAt_sub_eq_of_sterbenz_of_same_sign` states it
for operands of one sign.

## Configured binary formats

For executable encoded arithmetic in binary32, use `ExecFloat.Binary 8 23`; the two parameters
count the exponent and stored fraction bits. FloatLib owns the arithmetic, the special-value
behavior and the conversions between words and its exact model. Its `ofBits32` and `toBits32`
preserve every encoded bit.

Other precisions use `ExecFloat.Binary` with other parameters, and FloatLib provides their
configured arithmetic, rational conversion, rounding modes and status APIs. A wider carrier does
not make a conversion through native `Float` exact, so code that needs more than binary64
precision must keep its values in the configured carrier and use that carrier's exact conversions.

## Native `Float32` and `Float`

FloatLib's `FloatLib.Floats.Formats.IEEE754.Native` modules supply exact round trips between
native values and interchange words, and equations between configured and native operations.
`Native.AddSub` proves equality for finite inputs, including both signed zeros and results that
overflow to infinity. `Native.Sqrt` covers every input after NaN canonicalization. These theorems
concern Lean's logical float model. They do not verify a compiler's floating-point instructions or
the host's floating-point environment. Native `Float32` conversions have the separate NaN boundary
documented in the source.

For native addition the finite-input premise is part of the theorem. Square root compares
canonicalized results, because Lean's model has one NaN encoding while the configured carrier can
retain payloads:

```lean
import FloatLib.Floats.Formats.IEEE754.Native.AddSub
import FloatLib.Floats.Formats.IEEE754.Native.Sqrt

open FloatLib.Floats
open FloatLib.Floats.ExecFloat.Binary
open FloatLib.Floats.Formats.BinaryInterchange

example (x : Float32) :
    toFloat32 (ofFloat32 x : Binary32) = x :=
  toFloat32_ofFloat32 x

example (x y : Float32) (hx : x.isFinite = true) (hy : y.isFinite = true) :
    (ofFloat32 (x + y) : Binary32) = ofFloat32 x + ofFloat32 y :=
  ofFloat32_add_of_isFinite x y hx hy

example (x : Float32) :
    toModel (ofFloat32 x.sqrt : Binary32) =
      Model.canonicalizeModel (Model.sqrt (toModel (ofFloat32 x : Binary32))) :=
  toModel_ofFloat32_sqrt x
```

Native CPU instructions and LibTorch have separate execution contracts, recorded in
[Executable Floating Point](TRUST_BOUNDARIES.md#executable-floating-point).

## Elementary functions

`TorchLean.Tensor.ConfiguredBinary` imports
`FloatLib.Floats.Formats.BinaryInterchange.Configured.Transcendentals`. The
`ExecFloat.Binary.exp`, `log` and other elementary functions defined there are deterministic
approximations with no real-error or correct-rounding theorem. For IEEE formats,
`ExecFloat.Binary.CorrectlyRounded.exp`, `log`, `expm1`, `logp1` and `expMul` are correctly
rounded, and so is `expm1x` of the separate module
`FloatLib.Floats.Formats.BinaryInterchange.Configured.Expm1x`. TorchLean's configured `Context`
uses all six on IEEE formats, as `ConfiguredBinary.exp_of_isIEEE`, `log_of_isIEEE`,
`log1p_of_isIEEE`, `expm1_of_isIEEE`, `expm1x_of_isIEEE` and `expMul_of_isIEEE` state.

In `TorchLean/Tensor/ConfiguredBinary/InverseTrigonometric.lean`, TorchLean's own
`ConfiguredBinary.InverseTrigonometric.atan`, `asin`, `acos` and `atan2` round the real function
once in every IEEE format, and their `ConfiguredBinary` versions form the `InverseTrig` instance of
every configured format. `TorchLean/Verify/RuntimeApprox/InverseTrigonometric.lean` proves the
rounding, the finiteness of results at finite inputs in the domain, and the special values. Square
root is part of FloatLib's configured arithmetic and needs no transcendental import.
`TorchLean.Tensor.Numeric` supplies the native scalar instances, including a `NatCast Float32` that
rounds a natural number once to binary32.

## Rounding equalities at the TorchLean boundary

FloatLib's `ExecFloat.Binary.toReal_add_eq_roundAt`, `toReal_sub_eq_roundAt`,
`toReal_mul_eq_roundAt` and `toReal_fma_eq_roundAt` identify a finite configured result with one
rounding of the exact operation. `IEEE754.lean` adds the division and square-root theorems
`toReal_div_eq_round` and `toReal_sqrt_eq_round`, which require only a finite result, and the
decoding facts that the reduction proofs use. FloatLib's `ieee_format` tactic discharges the IEEE
format hypothesis by default, so binary32 code applies the same theorems. Subnormal results need
no global relative-error assumption.

Proofs about native scalars import FloatLib's native bridge; the tensor error bounds use
`IEEE754.lean`.

## Expressions and reductions

`TorchLean.Verify.Floats.IEEE754.Expressions` defines the scalar expression AST over any configured
IEEE format and proves its finite-evaluation refinement `Expr.toReal_eval` from the FloatLib and
`IEEE754.lean` rounding equalities. The ridge-regression example in
`TorchLeanExamples/DeepDives/Stability/RidgeRegression1D.lean` uses it in any configured format,
with a binary32 dataset.

`TorchLean.Verify.Floats.IEEE754.Reductions` evaluates FloatLib's `ReductionTree` schedules with
the executable operations of a configured IEEE format and applies FloatLib's reduction-tree error
bounds. These bounds account for a rounding at each node of the chosen tree, whereas FloatLib's
exact sum and dot-product accumulators round once, at the end.

The enclosures `evalSum_enclosure_depth`, in the depth of the tree, and `evalSum_enclosure` and
`SumResult.enclosure`, in its number of additions, use the format's unit roundoff
`Model.unitRoundoffAt format` (`2⁻²⁴` for binary32) on the tree's representable operands. They
require finite leaves and finite intermediate sums, and they cover subnormal sums without a global
relative-error bound on all real inputs.

A schedule computes each leaf's value with a leaf map: the identity for a sum, and `mulLeaf`, the
executable product of an operand pair, for a dot product. With `mulLeaf` the enclosure bounds the
accumulation relative to the exact sum of the already-rounded products.
`SumResult.enclosure_of_leaf` adds leaf errors given as hypotheses, such as the errors of the
multiplications against the real dot product. A reduction computed outside Lean needs evidence
that it follows one of these tree schedules before the bounds apply to it.

`IEEE754/Order.lean` reads a sum in a `Tensor.ReduceOrder` as the order's tree
(`fold_add_eq_evalSum`) and bounds it in the depth of that tree. Every entry of
`Tensor.reduce .sum`, `Tensor.contract`, `Tensor.poolSum`, `Tensor.cumsum` and `Tensor.sum` in an
order is such a sum, so the bound holds entrywise for each of them.

## Derivative quotients

The repair of nested derivative quotients is TorchLean code, in `TorchLean.Tensor.Numeric.Quotient`
and `TorchLean.NN.Dual`. FloatLib supplies exact finite rational decoding, scalar rounding and
configured operation status. TorchLean detects unsafe intermediates and, when needed, replays the
complete nested coefficient tree. A finite exact derivative can still overflow its destination
format, and neither the scalar library nor the replay can produce a finite encoded result for a
derivative the format cannot represent.

## Other FloatLib APIs

### Encodings and rounding

`FloatLib.Floats.Formats.Flocq` supplies `NF` and the `Calculation.Round`, `.Operations`,
`.Arithmetic` and `.Bracket` proof modules. Its `round_nearestEven_computed` writes nearest-even
rounding as an integer selection on the scaled mantissa at the canonical exponent. Code that works
with encoded formats imports `FloatLib.Floats.Formats.BinaryInterchange` and uses
`ExecFloat.Binary.toModel` for the exact conversion from configured values to FloatLib's model.

### Certified kernels

On eligible formats, configured division and square root run FloatLib's certified word-accumulator
kernels. A finite cast between formats with the same exponent width, bias and encoding into a
fraction at least as wide compiles to one shift of the stored word. FloatLib's exact sums and dot
products also determine the sign of a zero total and keep an invalid flag raised by any term. None
of these changes the accumulation order of TorchLean's tensor sums or of native GPU kernels.

### Interval bounds on real expressions

For real inequalities, the `interval` tactic of `FloatLib.Tactic.Interval` proves bounds directly.
It handles real powers on a strictly positive base interval, `Real.logb` and the inverse hyperbolic
functions, and checks each operation's domain. `@[interval_extension]` registers a function's
executable enclosure with its containment theorem, and the tactic evaluates that enclosure again on
each subdivided input box. The guide's [floating-point page][floats] proves one such bound. These
are bounds on real expressions, not checks of native GPU output.

### Interval arithmetic

`BinaryInterchange.Model.Interval` gives outward-rounded interval arithmetic for any format, and
`FloatLib.Floats.Interval` holds real-valued enclosure proofs whose endpoints move outward through
directed rounding. Binary32 interval endpoints are
`FloatLib.Numerics.Interval (ExecFloat.Binary 8 23)`, with arithmetic and conversion proofs in
`ExecFloat.Binary.Interval`. TorchLean's numerical graph certificates use these endpoints, and
selecting another scalar format does not supply a graph certificate for it.

### Quantization

FloatLib's `RealAffineQuantizer` is an integer grid with a real scale, a zero point and the code
bounds `qmin` and `qmax`, so it covers int8, uint8, int4 and custom code ranges. It acts on a shaped
tensor through `Tensor.map`, and `Tensor.forall_map` and `Tensor.forall₂_map` carry its code-range,
monotonicity, round-trip and error theorems to every coordinate.

[floats]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/

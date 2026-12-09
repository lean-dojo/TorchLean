# `TorchLean/Verify/Floats`

These modules connect FloatLib's executable IEEE arithmetic to the rounded reals that TorchLean's
numerical proofs use. A finite configured result is one rounding of the exact operation on its
operands, and the runtime-approximation, CROWN, approximation and LibTorch contract proofs build on
that.

## An example

```lean
import TorchLean.Verify.Floats.IEEE754
open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)

-- A finite binary32 quotient is within half an ulp of the real quotient of its operands, also
-- when the divisor is infinite and the quotient a signed zero.
example (x y : Binary32) (h : isFinite (ExecFloat.div x y) = true) :
    |(toModel (ExecFloat.div x y)).toReal - (toModel x).toReal / (toModel y).toReal| ≤
      Model.halfUlpAt .binary32 ((toModel x).toReal / (toModel y).toReal) := by
  rw [TorchLean.IEEE754.toReal_div_eq_round h]
  exact Model.abs_roundAt_sub_le _ _
```

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the modules. A proof imports the one it uses:

- `Rounded.lean`: the rounded reals `TorchLean.Rounded format` of a binary format.
- `IEEE754.lean`: finite rounding equalities for configured IEEE arithmetic, in
  `TorchLean.IEEE754`, and the reading `toRounded` of configured values as rounded reals.
- `IEEE754/Expressions.lean`: a scalar expression AST and its finite-evaluation refinement.
- `IEEE754/Reductions.lean`: FloatLib's reduction trees evaluated with configured operations, and
  their error enclosures.
- `IEEE754/Order.lean`: the rounding error of a sum in a `Tensor.ReduceOrder`.
- `IEEE754/BlockedDot.lean`, `IEEE754/WideSum.lean`, `IEEE754/ZeroStart.lean`: the rounding error of
  the blocked dot product with fused multiply-add, of a dot product accumulated in a wider format,
  and of a sum from a zero start value in any order.
- `IEEE754/Native.lean`: the same for the zero-start sum and the blocked dot product run with Lean's
  `Float32`.

## Documentation

[docs/FLOATS.md](../../../docs/FLOATS.md) describes the rounded reals, the theorems at the boundary
with FloatLib and the FloatLib interfaces TorchLean relies on. The guide's
[floating-point page][floats] works through the semantics, and
[Executable Floating Point](../../../docs/TRUST_BOUNDARIES.md#executable-floating-point) records
what native execution is trusted for.

[floats]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/

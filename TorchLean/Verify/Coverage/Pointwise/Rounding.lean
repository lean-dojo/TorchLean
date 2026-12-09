/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
public import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Elementwise -- shake: keep
public import TorchLean.Tensor.Elementwise

/-!
# Roundoff coverage of the rounding operators of core ATen and `jax.lax`

`#roundoff_coverage` runs `roundoff` on the value of each rounding, sign and remainder operator of
`TorchLean.Tensor.Elementwise` at a coordinate of the result, for the configured scalar of an
arbitrary format, for native `Float32` and for the rounded reals `Rounded .binary32`. Shapes are
variables, so each theorem holds at every shape. Each theorem is named
`TorchLean.Roundoff.<declaration>.<route>_<kind>` after the declaration it bounds.
-/

public section

namespace TorchLean

open FloatLib.Floats FloatLib.Floats.Formats.BinaryInterchange

#roundoff_coverage
  rounding :=
    Tensor.floor, Tensor.ceil, Tensor.round, Tensor.trunc, Tensor.frac, Tensor.sign, Tensor.fmod,
    Tensor.remainder, Tensor.copysign

end TorchLean

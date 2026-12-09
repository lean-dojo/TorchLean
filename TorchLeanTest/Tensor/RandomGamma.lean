/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Random.Gamma
public meta import TorchLean.Tensor.Random.Gamma

/-!
# Beta draws at underflowing gamma draws

`Random.betaScalar` on `Float` at the index `0` of fixed keys, where the gamma draw at a small
shape underflows to `0` and the beta draw comes from the logarithms of the gamma factors:

- beside the shape `1e-20`, a NaN parameter in either position gives NaN. Comparing the
  logarithms before testing for NaN gives `1 / 2` there.
- at `a = b = 1e-20`, both gamma draws of `Random.keyOf 11 8` are `0`, where `X / (X + Y)` is
  NaN, and the beta draw is `+0`, as `log u < log v` for the unit draws `u` and `v` of the boosts.
- at `a = b = 1e-320`, the boost logarithms `log u / a` and `log v / b` of `Random.keyOf 11 9`
  both overflow to `-∞`, where their difference is NaN, and the beta draw is `1`, as
  `log u > log v`: `betaScalar` divides `log u - log v` by the smaller shape once.
-/

@[expose] public section

namespace TorchLeanTest.Tensor.RandomGamma
open TorchLean

/-- A NaN. -/
def nan : Float := 0.0 / 0.0

#guard (Random.betaScalar (Random.keyOf 11 11) 0 1e-20 nan).isNaN
#guard (Random.betaScalar (Random.keyOf 11 11) 0 nan 1e-20).isNaN
#guard (Random.betaScalar (Random.keyOf 11 8) 0 (1e-20 : Float) 1e-20).toBits == 0
#guard (Random.betaScalar (Random.keyOf 11 9) 0 (1e-320 : Float) 1e-320).toBits ==
  0x3ff0000000000000

end TorchLeanTest.Tensor.RandomGamma

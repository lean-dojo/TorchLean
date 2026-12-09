# `TorchLean/Verify/LibTorch`

Contracts that connect native LibTorch results to FloatLib's arithmetic, in any format of
FloatLib's configured binary family. A native result that agrees with FloatLib's, up to the
encoding of NaNs, carries FloatLib's rounding theorems in the IEEE formats, binary32 and binary64
among them. The agreement itself is a hypothesis that tests check for a particular build, not a
theorem about the native code.

## An example

`reduceSumTree` is the schedule of the deterministic CUDA sum, and it can differ from the left
fold:

```lean
import TorchLean.Verify.LibTorch.TreeSum
open FloatLib.Floats

#eval TorchLean.LibTorch.reduceSumTree ([67108864, 1, -67108864] : List Binary32)
#eval ([67108864, 1, -67108864] : List Binary32).foldl (· + ·) 0
```

The tree gives `1` and the fold `0`.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the contracts. A proof imports the module it uses:

- `Contract.lean`: `Agreement`, the agreement of a native function with FloatLib's addition,
  subtraction, multiplication, division, square root or fused multiply-add. A finite agreeing
  result is FloatLib's result (`Agreement.eq_of_isFinite`) and, on the operation's domain, lies
  within half an ulp of the exact result (`Agreement.abs_toReal_sub_le`).
  `scripts/checks/cuda.sh parity` compares binary32 addition, multiplication, division, square root
  and fused multiply-add bit for bit, except NaN encodings.
- `TreeSum.lean`: the schedule `treeSum` of the deterministic CUDA sum, its evaluation
  `reduceSumTree`, and the unit-roundoff enclosure, in the depth of the schedule, of a finite
  native sum that agrees with it (`abs_toReal_sub_sum_le`). `reduceSumTree_eq_fold` proves for
  every input list that the sum is `Tensor.ReduceOrder.fold` in the order `sumOrder`. That order
  is not `blocked`, since a lane adds entries one stride apart. For a nonempty input it does not
  satisfy `ReduceOrder.Covers`, because every lane starts from a padding leaf.

## Documentation

The buffers and FFI declarations these contracts describe are in
[`TorchLean/CUDA/LibTorch`](../../CUDA/LibTorch/README.md), and
[docs/TRUST_BOUNDARIES.md](../../../docs/TRUST_BOUNDARIES.md) lists what the native code is
trusted for. The guide's page [Float32 Soundness][guide] shows where the agreement hypothesis
enters the binary32 proofs.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Float32-Soundness/

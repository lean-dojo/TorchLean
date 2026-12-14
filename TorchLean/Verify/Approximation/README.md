# `TorchLean/Verify/Approximation`

Here we study how rounding affects universal approximation by ReLU networks. `FloatInterval/`, in
this directory, bounds the library's two-layer ReLU network in every configured binary format and
at every weight and bias, NaN included. `TorchLean/Verify/UniversalApproximation/` carries the
one-dimensional ReLU hinge network `hingeFun` through the rounded reals `Rounded format` and
configured binary arithmetic. The real constructions are in
`TorchLean/NN/UniversalApproximation.lean` and `TorchLean/NN/UniversalApproximation/`.

## An example

```lean
import TorchLean.Verify.Approximation.FloatInterval.Semantics
open TorchLean FloatLib.Floats

-- At every weight and bias, NaN included, the binary32 outputs of a two-layer ReLU network on a
-- box lie in its abstract evaluation `FloatInterval.mlp`.
example (l1 : Linear Binary32 2 4) (l2 : Linear Binary32 4 1)
    (B : Fin 2 → FloatInterval Binary32) :
    (fun x => UniversalApproximation.mlpEval l1 l2 (Tensor.ofFn x)) '' FloatInterval.boxSet B ⊆
      FloatInterval.toSet (FloatInterval.mlp l1 l2 B 0) :=
  FloatInterval.image_mlpEval_subset l1 l2 B
```

`FloatInterval.sound_mlp` gives the same at every output width, built from the sound layers
`sound_linear` and `sound_map` by `Sound.comp`. Membership is of format values, not of the reals
they decode to.

## Building and using it

`scripts/lake.sh build TorchLean.Verify` builds the theorems. A proof imports the module it uses:

- `FloatInterval/Semantics.lean`: interval semantics of ReLU networks in a configured binary
  format, its soundness, exact interval images and their base case, a constant target `[c, c]`.
- `TorchLean/Verify/UniversalApproximation/Rounded.lean`: rounded hinge interpolation in
  `Rounded format`.
- `TorchLean/Verify/UniversalApproximation/Binary.lean`: hinge sums with IEEE finite
  intermediates.
- `TorchLean/Verify/UniversalApproximation/BinaryMLP.lean`: real readings of configured binary
  tensors and linear layers.
- `TorchLean/Verify/UniversalApproximation/BinaryMLP/Error.lean`: the three-term error
  decomposition `relu_mlp_binary_three_term`, which separates real approximation, parameter
  quantization and execution and takes all three bounds as hypotheses.

Read as reals (`IEEE754.toRounded`), `hingeFun` at configured values is `hingeFun` in
`Rounded format` when `format.isIEEE = true`, the intermediates are finite (`HingeSumFinite`, which
`HingeSumBounds` establishes from bounds on the exact terms) and the output is finite.
`relu_Icc_binary_of_bounds` states the three-term error from such bounds and from bounds on the
parameter errors. The `Rounded format` carrier has no upper exponent bound. In `Rounded.relu_Icc`
and `relu_Icc_binary_of_hinge` the rounding term `hingeFunErrorBound` depends on the input and the
parameters, and no theorem bounds it uniformly. Only over ℝ is `hingeFun` identified with
`MLP.forward` (`mlpEval_hinge`).

## Documentation

[docs/VERIFY.md](../../../docs/VERIFY.md) describes the verification layer, and the guide's page
[Approximation Theory][guide] covers ReLU approximation on an interval, its floating-point version
and the error budgets of two-layer networks. The setting of `FloatInterval/` is that of Hwang, Lee,
Park, Park and Saad, *Floating-Point Neural Networks Are Provably Robust Universal Approximators*
(arXiv:2506.16065).

- Cybenko, "Approximation by superpositions of a sigmoidal function," 1989.
- Leshno, Lin, Pinkus, and Schocken, "Multilayer feedforward networks with a nonpolynomial
  activation function can approximate any function," 1993.
- Pinkus, *Approximation Theory of the MLP Model in Neural Networks*, 1999.
- Yarotsky, "Error bounds for approximations with deep ReLU networks," 2017.

[guide]: https://lean-dojo.github.io/TorchLean/blueprint/Mathematical-Foundations-of-Machine-Learning/Approximation-Theory/

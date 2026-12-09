/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Robustness
public import TorchLean.Tensor.LinearAlgebra.Algorithms

/-!
# Executable robustness utilities

Float-specialized executable versions of the robustness specifications in
`TorchLean.Robustness`.
-/

@[expose] public section

namespace TorchLean.Robustness

/-!
# Robustness runtime utilities (Float)

This file holds an executable `Float` helper for experiments, examples and command-line diagnostics.
The L∞ norm and distance of `Float` tensors are `Tensor.maxAbs` and `Tensor.maxAbsDiff`, and the
Euclidean ones `Tensor.l2Norm` and `Tensor.dist`, which k-nearest neighbors also uses. For `[3, 4]`
the L∞ norm is `4` and the Euclidean norm `5`. `maxL2LipschitzRatio` is the largest L2 Lipschitz
ratio observed over a chosen set of input pairs.

It returns an `Except` result computed from finite samples. An error records absent or non-finite
evidence. A successful value is empirical: it is neither a certificate nor a `Prop`-level
guarantee.
-/

/-! ## Empirical (sampling-based) Lipschitz ratio -/

/--
Maximum observed $L^2$ Lipschitz ratio over a given finite array of input pairs:

$$
\max_{(x,y)\in\mathrm{pairs}}
\frac{\lVert f(x)-f(y)\rVert_2}{\lVert x-y\rVert_2}
$$

The maximum ranges over the given pairs only and certifies no global bound. Empty input,
non-finite distances or ratios, and collections containing no positive input distance are
reported as errors. Zero-distance pairs are ignored when another pair is informative.
-/
def maxL2LipschitzRatio {s₁ s₂ : Shape}
    (f : Tensor Float s₁ → Tensor Float s₂)
    (pairs : Array (Tensor Float s₁ × Tensor Float s₁)) : Except String Float := do
  if pairs.isEmpty then
    throw "empirical Lipschitz ratio requires at least one input pair"
  let mut foundInformative := false
  let mut maxRatio := 0.0
  for p in pairs do
    let (x, y) := p
    let inputDist := Tensor.dist x y
    let outputDist := Tensor.dist (f x) (f y)
    unless inputDist.isFinite && outputDist.isFinite do
      throw "empirical Lipschitz ratio encountered a non-finite distance"
    if inputDist < 0.0 || outputDist < 0.0 then
      throw "empirical Lipschitz ratio encountered a negative distance"
    if inputDist > 0.0 then
      let ratio := outputDist / inputDist
      unless ratio.isFinite do
        throw "empirical Lipschitz ratio overflowed to a non-finite value"
      foundInformative := true
      maxRatio := max maxRatio ratio
  unless foundInformative do
    throw "empirical Lipschitz ratio requires a pair with positive input distance"
  pure maxRatio

end TorchLean.Robustness

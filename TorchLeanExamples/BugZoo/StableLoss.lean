/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.VJPOp
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Layers.Dropout
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.Loss
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Layers.Softmax

/-!
# BugZoo: numerically stable losses and domain-sensitive ops

TensorFuzz found rare-input failures that ordinary test sets missed, including broken loss
functions that produced `NaN` and quantization/full-precision disagreements:

- Odena, Olsson, Andersen, and Goodfellow, “TensorFuzz: Debugging Neural Networks with
  Coverage-Guided Fuzzing”, ICML 2019.
  https://proceedings.mlr.press/v97/odena19a.html

The numerical-bugs study by Wang et al. gives a complementary source of real PyTorch/TensorFlow
failures: invalid domains for `log`, `sqrt`, division, `exp`, and related math APIs:

- Wang et al., “An Empirical Study on Numerical Bugs in Deep Learning Programs”, ASE NIER 2022.
  https://doi.org/10.1145/3551349.3559561

TorchLean cannot repair an arbitrary hand-written unstable loss. It provides stable primitives and
domain-aware variants as named spec definitions. For logits, use `crossEntropy .logits`. Its
log-probabilities come from `Tensor.logSoftmax x dim .twoLevel`: by default the one-level
log-softmax `LogSoftmax.vec` of `Tensor.logSoftmax`, and the two-level normalizer when
`LogSoftmax.isTwoLevelCandidate` holds: another class exists, neither the largest logit nor the
runner-up is infinite, the computed sum of the exponentials of the classes other than the largest is
zero, and the computed exponential of the log-sum-exp of those classes and every entry of the
two-level result are finite. When an unweighted log-probability overflows it rebuilds the weighted
term from the original logits. That avoids the fragile `softmax` followed by `log`, and the
zero-times-infinity of an overflowing logit difference. Its real formula and both derivatives are
proved in `TorchLean.NN.Softmax.Correctness`. Those are identities over `ℝ`, and two floating-point
schedules of the same formula can differ in their bits. In the same way, `safeDiv` (the registered
operator `TorchLean.Op.safeDiv`) puts epsilon-protected division into the graph as a node of its
own.

The PyTorch patterns:

```python
# Unstable: softmax can round to 0, then log(0) gives -inf and the loss can become NaN.
probs = torch.softmax(logits, dim=-1)
loss = -(target * torch.log(probs)).sum()

# Avoids probability underflow, but a log-probability can still overflow on extreme logits.
loss = -(target * torch.log_softmax(logits, dim=-1)).sum()
```

TorchLean equivalent:

```lean
Tensor.crossEntropy .logits logits target dim
```

For division/domain bugs:

```python
# Risky when denom can be zero or denormal-sized.
y = x / denom
```

TorchLean makes the protected variant visible:

```lean
TorchLean.Tensor.div x denom (eps := some Algebraic.defaultEpsilon)
```

`Tensor.div` with `eps := some e` (`TorchLean/Tensor/Operations.lean`) divides by the shifted
denominator `denom + e`. Adding epsilon does not prevent division by zero when
`denom = -epsilon` and does not guarantee finite floating-point results, so callers must establish
the domain conditions for their inputs.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLeanExamples.BugZoo.StableLoss
open TorchLean

open TorchLean.Tensor

/--
Probability-space cross entropy clamps each predicted probability into `[epsilon, 1 - epsilon]`
before the logarithm. It tests the upper clamp as `1 - x > epsilon` and computes
`log (1 - epsilon)` there as `log1p (-epsilon)`, so neither rounds `1 - epsilon`: the term, about
`-epsilon`, survives even where `1 - epsilon` rounds to one. A zero target weight
drops its term (`Loss.weightedLog`), so a correct one-hot prediction has loss zero even at
`epsilon = 0`, where the other logarithms are `-∞`.

Logits go to `crossEntropy .logits`, and this form is for probabilities.
-/
theorem crossEntropy_probabilities {s : Shape} (dim : Fin s.rank)
    {α : Type} [Storage α] [Context α]
    (predicted target : Tensor α s) (epsilon : α) :
    Tensor.crossEntropy (.probabilities epsilon) predicted target dim =
      let logClamped := fun x : α =>
        let x := if x > epsilon then x else epsilon
        if (1 : α) - x > epsilon then MathFunctions.log x else Context.log1p (-epsilon)
      let logq := Tensor.map logClamped predicted
      let total := Tensor.sum (Tensor.zipWith Loss.weightedLog target logq)
      Tensor.meanOverAxisSlices (s := s) dim (-total) :=
  rfl

end TorchLeanExamples.BugZoo.StableLoss

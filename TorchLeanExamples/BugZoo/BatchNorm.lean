/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Op.BatchNorm
public import TorchLean.Tensor.Literal
public import TorchLean.Tensor.Tactic.Init
public import TorchLean.Tensor.Layers.Normalization
public import TorchLean.Tensor.Context.Real

/-!
# BugZoo: normalization state and BatchNorm contracts

BatchNorm is a short formula, and library testing has found several bugs in its implementations.
Cross-backend testing found real library bugs around normalization formulas and backend
conventions, among them epsilon placement in BatchNorm. Model-generation testing found
BatchNormalization failures with wrong moving statistics and NaN-producing outputs.

References:
- Pham et al., "CRADLE: Cross-Backend Validation to Detect and Localize Bugs in Deep Learning
  Libraries", ICSE 2019.
- Wang et al., "Deep Learning Library Testing via Effective Model Generation", ESEC/FSE 2020.
- Ioffe and Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal
  Covariate Shift", ICML 2015.

TorchLean addresses this class of bug in two ways. The spec writes the formula out, so epsilon
placement can be read in Lean. Inference-time running statistics are arguments of the spec, so the
train/eval state boundary is part of the checked object and never ambient mutable framework state.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)

namespace TorchLeanExamples.BugZoo.BatchNorm
open TorchLean

noncomputable section

/--
Scalar BatchNorm with epsilon outside the square root, the bug that cross-backend testing
reported. Moving epsilon changes the formula from

$$
\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}
$$

to

$$
\frac{x-\mu}{\sqrt{\sigma^2}+\varepsilon}.
$$

`TorchLeanExamples.BugZoo.BatchNorm.outsideSqrt_ne_insideSqrt` separates the two at zero variance
and epsilon four.
-/
def outsideSqrt (x mean variance gamma beta epsilon : ℝ) : ℝ :=
  ((x - mean) / (Real.sqrt variance + epsilon)) * gamma + beta

/--
The intended scalar BatchNorm expression, which adds epsilon to the variance before the square
root, as the TorchLean normalization spec does.
-/
def insideSqrt (x mean variance gamma beta epsilon : ℝ) : ℝ :=
  ((x - mean) / Real.sqrt (variance + epsilon)) * gamma + beta

/--
With `x = 1`, zero mean, variance and bias, unit scale and epsilon four, the misplaced epsilon gives
`1/4` where the intended formula gives `1/2`.
-/
theorem outsideSqrt_ne_insideSqrt :
    outsideSqrt 1 0 0 1 0 4 ≠ insideSqrt 1 0 0 1 0 4 := by
  have hsqrt : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  simp [outsideSqrt, insideSqrt, hsqrt]

/-- Batch normalization along `dim` of the tensor with every entry `x`, with running mean `mean`,
running variance `variance`, scale `gamma` and bias `beta` in every channel, is a constant tensor.
Its entry is `(x - mean) / sqrt (variance + epsilon) * gamma + beta`. -/
theorem normalize_scalar {s : Shape} (dim : Fin s.rank)
    (x mean variance gamma beta epsilon : ℝ) :
    Tensor.batchNorm (Tensor.full s x) dim (Tensor.full _ gamma) (Tensor.full _ beta)
        (.running (Tensor.full _ mean) (Tensor.full _ variance)) epsilon =
      Tensor.full s
        ((x - mean) / MathFunctions.sqrt (variance + epsilon) * gamma + beta) := by
  apply Tensor.ext
  intro c
  rw [Tensor.batchNorm_running_apply, BatchNorm.runningStd_eq (Context.isFinite_real _)]
  simp

/--
Running statistics, part of the BatchNorm inference contract.

The running mean and variance are arguments to the spec, so a reader can see which state a result
uses. Their type says nothing about whether they are current or came from the intended training
run, and that provenance is a separate obligation.
-/
structure RunningStats (channels : Nat) where
  /-- Inference-time running mean, usually accumulated during training. -/
  mean : Tensor ℝ [channels]
  /-- Inference-time running variance. -/
  variance : Tensor ℝ [channels]

/--
With fixed running statistics, inference-time BatchNorm along any channel axis `dim` is one affine
map: there are `scale` and `bias` tensors such that `Tensor.batchNorm` in `.running` mode sends
every input `x` to `x * scale + bias`.

The witnesses depend only on the running statistics, the affine parameters and epsilon. Folding
inference-time normalization into a neighbouring layer needs this uniform form.
-/
theorem RunningStats.batchNorm_affine {s : Shape} (dim : Fin s.rank)
    (stats : BatchNorm.RunningStats (s.extent dim))
    (gamma beta : Tensor ℝ [s.extent dim])
    (epsilon : ℝ := normalizationEpsilon) :
    ∃ scale bias : Tensor ℝ s,
      ∀ x : Tensor ℝ s,
        Tensor.batchNorm x dim gamma beta (.running stats.mean stats.variance) epsilon =
          (x * scale) + bias := by
  let spread := fun t : Tensor ℝ [s.extent dim] =>
    Tensor.broadcast t s _ (s.broadcastDims_axis dim)
  let std := Tensor.sqrt (spread stats.variance + Tensor.full s epsilon)
  exact ⟨spread gamma / std, spread beta - (spread stats.mean * (spread gamma / std)), fun x =>
    Tensor.batchNorm_running_eq_mul_add x dim stats.mean stats.variance gamma beta epsilon⟩
end

end TorchLeanExamples.BugZoo.BatchNorm

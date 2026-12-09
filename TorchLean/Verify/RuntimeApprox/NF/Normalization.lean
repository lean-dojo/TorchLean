/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.ShapeOps
public import TorchLean.Tensor.Layers.Normalization

/-!
# Rounded Normalization Certificates

This module bounds, in the rounded-real `NF` model, the input less a broadcast mean, divided by
the root of a broadcast variance plus a constant `epsilon`, scaled and shifted: batch normalization
with running statistics (`ApproxTensor.batchNorm_running`). The proof is rank-generic: the mean,
the variance and the affine parameters are certified separately and then supplied as inputs here.

If the exact stabilized variance is at least `η > 0` and its error is below `η`, every rounded
input of the root is positive and the square-root stage is controlled by `1 / sqrt η`. The
division theorem requires square-root error strictly smaller than `sqrt η`, so the rounded
denominator cannot cross zero. The result is a conditional mathematical bound, and
executable certificate checking and native normalization kernels lie outside it.

References:

* J. L. Ba, J. R. Kiros, G. E. Hinton, *Layer Normalization* (2016),
  https://arxiv.org/abs/1607.06450.
* B. Zhang, R. Sennrich, *Root Mean Square Layer Normalization* (2019),
  https://arxiv.org/abs/1910.07467.
* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (2002), Chapters 2-3.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open Robustness

noncomputable section

section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq
open TorchLean.NF

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-- Stage-by-stage infinity-norm budget for an affine normalization.

The fields record the errors after centering, variance stabilization, square root, division,
scaling, and the final shift, as real numbers used in proofs.
-/
structure NF.NormalizationErrorTrace where
  /-- The error after centering. -/
  centered : ℝ
  /-- The error after variance stabilization. -/
  stabilizedError : ℝ
  /-- The error after the square root. -/
  stdError : ℝ
  /-- The error after the division. -/
  normalizedError : ℝ
  /-- The error after scaling. -/
  scaledError : ℝ
  /-- The error after the final shift. -/
  outputError : ℝ

/-- Compositional error trace in the rounded-real model of `xR` less the broadcast `meanR`, divided
by the root of the broadcast `varianceR` plus `epsilonR`, times the broadcast `gammaR`, plus the
broadcast `betaR`. -/
def NF.normalizeErrorTrace
    {s sMean sVar sGamma sBeta : Shape}
    {meanDims : Fin sMean.rank → Fin s.rank} (hMean : sMean.BroadcastDims s meanDims)
    {varDims : Fin sVar.rank → Fin s.rank} (hVar : sVar.BroadcastDims s varDims)
    {gammaDims : Fin sGamma.rank → Fin s.rank} (hGamma : sGamma.BroadcastDims s gammaDims)
    {betaDims : Fin sBeta.rank → Fin s.rank} (hBeta : sBeta.BroadcastDims s betaDims)
    (epsilonR : R)
    (xR : Tensor R s)
    (meanR : Tensor R sMean)
    (varianceR : Tensor R sVar)
    (gammaR : Tensor R sGamma)
    (betaR : Tensor R sBeta)
    (epsX epsMean epsVariance epsGamma epsBeta epsEpsilon η : ℝ) :
    NormalizationErrorTrace :=
  let meanBroadcastR := Tensor.broadcast meanR _ meanDims hMean
  let varianceBroadcastR := Tensor.broadcast varianceR _ varDims hVar
  let gammaBroadcastR := Tensor.broadcast gammaR _ gammaDims hGamma
  let betaBroadcastR := Tensor.broadcast betaR _ betaDims hBeta
  let epsilonFillR := Tensor.full s epsilonR
  let centeredR := xR - meanBroadcastR
  let stabilizedR := varianceBroadcastR + epsilonFillR
  let centeredError :=
    Tensor.maxAbs (subBoundTensor (β := β) (fexp := fexp) epsX epsMean xR meanBroadcastR)
  let stabilizedError :=
    Tensor.maxAbs
      (addBoundTensor (β := β) (fexp := fexp) epsVariance epsEpsilon
        varianceBroadcastR epsilonFillR)
  let stdR := Tensor.sqrt stabilizedR
  let stdError :=
    Tensor.maxAbs
      (sqrtPosBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
        η stabilizedError stabilizedR)
  let normalizedR := centeredR / stdR
  let normalizedError :=
    Tensor.maxAbs
      (divPosBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
        (Real.sqrt η) centeredError stdError centeredR stdR)
  let scaledR := normalizedR * gammaBroadcastR
  let scaledError :=
    Tensor.maxAbs
      (mulBoundTensor (β := β) (fexp := fexp)
        normalizedError epsGamma normalizedR gammaBroadcastR)
  let outputError :=
    Tensor.maxAbs
      (addBoundTensor (β := β) (fexp := fexp)
        scaledError epsBeta scaledR betaBroadcastR)
  { centered := centeredError, stabilizedError, stdError, normalizedError, scaledError,
    outputError }

/-- The rounded-real affine-normalization core approximates its exact real semantics.

The five input tensor hypotheses can come from reductions or earlier graph nodes, and the epsilon
scalar is treated like any other rounded constant. The exact stabilized variance must have the
pointwise lower bound `η`. The theorem keeps two strict error-margin premises about the
noncomputable error trace: the stabilized-variance error below `η` keeps every rounded input of the
root positive, and the square-root error below `sqrt η` keeps the rounded denominator positive.
-/
theorem ApproxTensor.normalize
    {s sMean sVar sGamma sBeta : Shape}
    {meanDims : Fin sMean.rank → Fin s.rank} (hMean : sMean.BroadcastDims s meanDims)
    {varDims : Fin sVar.rank → Fin s.rank} (hVar : sVar.BroadcastDims s varDims)
    {gammaDims : Fin sGamma.rank → Fin s.rank} (hGamma : sGamma.BroadcastDims s gammaDims)
    {betaDims : Fin sBeta.rank → Fin s.rank} (hBeta : sBeta.BroadcastDims s betaDims)
    (epsilonS : ℝ) (epsilonR : R)
    {xS : Tensor ℝ s} {xR : Tensor R s}
    {meanS : Tensor ℝ sMean} {meanR : Tensor R sMean}
    {varianceS : Tensor ℝ sVar} {varianceR : Tensor R sVar}
    {gammaS : Tensor ℝ sGamma} {gammaR : Tensor R sGamma}
    {betaS : Tensor ℝ sBeta} {betaR : Tensor R sBeta}
    {epsX epsMean epsVariance epsGamma epsBeta epsEpsilon η : ℝ}
    (hη : 0 < η)
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal)
      xS xR epsX)
    (hmean : ApproxTensor (α := R) (toSpec := NF.toReal)
      meanS meanR epsMean)
    (hvariance : ApproxTensor (α := R) (toSpec := NF.toReal)
      varianceS varianceR epsVariance)
    (hgamma : ApproxTensor (α := R) (toSpec := NF.toReal)
      gammaS gammaR epsGamma)
    (hbeta : ApproxTensor (α := R) (toSpec := NF.toReal)
      betaS betaR epsBeta)
    (hepsilon :
      |NF.toReal epsilonR - epsilonS| ≤ epsEpsilon)
    (hstabilized :
      Tensor.Forall (fun z : ℝ => η ≤ z)
        (Tensor.broadcast varianceS _ varDims hVar +
            Tensor.full s epsilonS)) :
    let trace := normalizeErrorTrace (β := β) (fexp := fexp) (rnd := rnd)
      hMean hVar hGamma hBeta epsilonR xR meanR varianceR gammaR betaR
      epsX epsMean epsVariance epsGamma epsBeta epsEpsilon η
    trace.stabilizedError < η →
    trace.stdError < Real.sqrt η →
      ApproxTensor (α := R) (toSpec := NF.toReal)
        ((xS - Tensor.broadcast meanS _ meanDims hMean) /
            Tensor.sqrt (Tensor.broadcast varianceS _ varDims hVar + Tensor.full s epsilonS) *
          Tensor.broadcast gammaS _ gammaDims hGamma + Tensor.broadcast betaS _ betaDims hBeta)
        ((xR - Tensor.broadcast meanR _ meanDims hMean) /
            Tensor.sqrt (Tensor.broadcast varianceR _ varDims hVar + Tensor.full s epsilonR) *
          Tensor.broadcast gammaR _ gammaDims hGamma + Tensor.broadcast betaR _ betaDims hBeta)
        trace.outputError := by
  dsimp only
  intro hstabilizedMargin hstdMargin
  -- The exact (`S`) and rounded (`R`) stages and their errors, as `normalizeErrorTrace` has them.
  let meanBroadcastS := Tensor.broadcast meanS _ meanDims hMean
  let meanBroadcastR := Tensor.broadcast meanR _ meanDims hMean
  let varianceBroadcastS := Tensor.broadcast varianceS _ varDims hVar
  let varianceBroadcastR := Tensor.broadcast varianceR _ varDims hVar
  let gammaBroadcastS := Tensor.broadcast gammaS _ gammaDims hGamma
  let gammaBroadcastR := Tensor.broadcast gammaR _ gammaDims hGamma
  let betaBroadcastS := Tensor.broadcast betaS _ betaDims hBeta
  let betaBroadcastR := Tensor.broadcast betaR _ betaDims hBeta
  let epsilonFillS := Tensor.full s epsilonS
  let epsilonFillR := Tensor.full s epsilonR
  let centeredS := xS - meanBroadcastS
  let centeredR := xR - meanBroadcastR
  let stabilizedS := varianceBroadcastS + epsilonFillS
  let stabilizedR := varianceBroadcastR + epsilonFillR
  let centeredError :=
    Tensor.maxAbs (subBoundTensor (β := β) (fexp := fexp) epsX epsMean xR meanBroadcastR)
  let stabilizedError :=
    Tensor.maxAbs
      (addBoundTensor (β := β) (fexp := fexp) epsVariance epsEpsilon
        varianceBroadcastR epsilonFillR)
  let stdS := Tensor.sqrt stabilizedS
  let stdR := Tensor.sqrt stabilizedR
  let stdError :=
    Tensor.maxAbs
      (sqrtPosBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
        η stabilizedError stabilizedR)
  let normalizedS := centeredS / stdS
  let normalizedR := centeredR / stdR
  let normalizedError :=
    Tensor.maxAbs
      (divPosBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
        (Real.sqrt η) centeredError stdError centeredR stdR)
  let scaledS := normalizedS * gammaBroadcastS
  let scaledR := normalizedR * gammaBroadcastR
  let scaledError :=
    Tensor.maxAbs
      (mulBoundTensor (β := β) (fexp := fexp)
        normalizedError epsGamma normalizedR gammaBroadcastR)
  -- Each stage approximates its exact counterpart, in pipeline order.
  have hmeanBroadcast := broadcast
    (toSpec := NF.toReal) meanDims hMean hmean
  have hvarianceBroadcast := broadcast
    (toSpec := NF.toReal) varDims hVar hvariance
  have hgammaBroadcast := broadcast
    (toSpec := NF.toReal) gammaDims hGamma hgamma
  have hbetaBroadcast := broadcast
    (toSpec := NF.toReal) betaDims hBeta hbeta
  have hepsilonFill := full
    (toSpec := NF.toReal) hepsilon (s := s)
  have hcentered := sub
    (β := β) (fexp := fexp) (rnd := rnd) hx hmeanBroadcast
  have hstabilizedApprox := add
    (β := β) (fexp := fexp) (rnd := rnd) hvarianceBroadcast hepsilonFill
  have hstd := sqrt_of_error_lt_lowerBound
    (β := β) (fexp := fexp) (rnd := rnd) η hη
    hstabilizedApprox hstabilizedMargin hstabilized
  -- Division needs the exact denominator at least `√η`.
  have hstdLower : Tensor.Forall (fun z : ℝ => Real.sqrt η ≤ z) stdS := by
    rw [show stdS = _ from Tensor.sqrt_unclamped stabilizedS]
    apply Tensor.forall_map hstabilized
    intro z hz
    exact Real.sqrt_le_sqrt hz
  have hnormalized := div_of_denominatorError_lt_lowerBound
    (β := β) (fexp := fexp) (rnd := rnd) (Real.sqrt η)
    hcentered hstd hstdLower hstdMargin
  have hscaled := mul
    (β := β) (fexp := fexp) (rnd := rnd) hnormalized hgammaBroadcast
  have houtput := add
    (β := β) (fexp := fexp) (rnd := rnd) hscaled hbetaBroadcast
  simpa [normalizeErrorTrace, meanBroadcastS, meanBroadcastR,
    varianceBroadcastS, varianceBroadcastR, gammaBroadcastS, gammaBroadcastR,
    betaBroadcastS, betaBroadcastR, epsilonFillS, epsilonFillR, centeredS, centeredR,
    stabilizedS, stabilizedR, centeredError, stabilizedError, stdS, stdR, stdError,
    normalizedS, normalizedR, normalizedError, scaledS, scaledR, scaledError] using houtput

/-- `ApproxTensor.normalize` along `dim` is the bound of batch normalization with running
statistics (`Tensor.batchNorm_running_eq`). -/
theorem ApproxTensor.batchNorm_running {s : Shape} (dim : Fin s.rank) (epsilonS : ℝ)
    (epsilonR : R) {xS : Tensor ℝ s} {xR : Tensor R s}
    {meanS varianceS gammaS betaS : Tensor ℝ [s.extent dim]}
    {meanR varianceR gammaR betaR : Tensor R [s.extent dim]}
    {epsX epsMean epsVariance epsGamma epsBeta epsEpsilon η : ℝ}
    (hη : 0 < η)
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR epsX)
    (hmean : ApproxTensor (α := R) (toSpec := NF.toReal) meanS meanR epsMean)
    (hvariance : ApproxTensor (α := R) (toSpec := NF.toReal) varianceS varianceR epsVariance)
    (hgamma : ApproxTensor (α := R) (toSpec := NF.toReal) gammaS gammaR epsGamma)
    (hbeta : ApproxTensor (α := R) (toSpec := NF.toReal) betaS betaR epsBeta)
    (hepsilon : |NF.toReal epsilonR - epsilonS| ≤ epsEpsilon)
    (hstabilized :
      Tensor.Forall (fun z : ℝ => η ≤ z)
        (Tensor.broadcast varianceS s _ (s.broadcastDims_axis dim) + Tensor.full s epsilonS)) :
    let trace := normalizeErrorTrace (β := β) (fexp := fexp) (rnd := rnd)
      (s.broadcastDims_axis dim) (s.broadcastDims_axis dim) (s.broadcastDims_axis dim)
      (s.broadcastDims_axis dim) epsilonR xR meanR varianceR gammaR betaR
      epsX epsMean epsVariance epsGamma epsBeta epsEpsilon η
    trace.stabilizedError < η →
    trace.stdError < Real.sqrt η →
      ApproxTensor (α := R) (toSpec := NF.toReal)
        (Tensor.batchNorm xS dim gammaS betaS (.running meanS varianceS) epsilonS)
        (Tensor.batchNorm xR dim gammaR betaR (.running meanR varianceR) epsilonR)
        trace.outputError := by
  rw [Tensor.batchNorm_running_eq _ _ _ _ _ _ _ (fun _ => Context.isFinite_real _)
      fun _ => Context.isFinite_real _,
    Tensor.batchNorm_running_eq _ _ _ _ _ _ _ (fun _ => NF.isFinite_eq_true _)
      fun _ => NF.isFinite_eq_true _]
  exact ApproxTensor.normalize (s.broadcastDims_axis dim) (s.broadcastDims_axis dim)
    (s.broadcastDims_axis dim) (s.broadcastDims_axis dim) epsilonS epsilonR hη hx hmean hvariance
    hgamma hbeta hepsilon hstabilized

end

end
end TorchLean

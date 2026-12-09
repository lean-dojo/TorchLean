/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.Linalg
public import TorchLean.Verify.RuntimeApprox.NF.Softmax

/-!
# Rounded scaled dot-product attention

Forward error bounds for attention in the rounded-real model `NF`, built from the bounds for
transpose, sequential matrix multiplication, coefficient-aware scaling and the stable last-axis
softmax. One theorem, `ApproxTensor.scaledDotProductAttention_of_pivotBounds`, follows

`softmax(c * (Q Kᵀ)) V`,

where the softmax is along the rows under the optional mask, and `c` is normally `1 / sqrt(d)`. The
matrices and `c` may all be approximate, the values may have their own width, and the result is a
single infinity-norm budget, and each row has its own pivot bound and lower bound of the exact
denominator. `ApproxTensor.scaledDotProductAttention` derives both from the bound on the scaled
scores. A native or fused attention kernel is outside these statements.

`NF` keeps the ordinary rounded-real expression. Finite IEEE carriers can also replay scaled
contractions and pullbacks from their original coefficients after range loss or absorption, and
that separate finite-codec execution path is not covered here.

The rounded coefficient error is a hypothesis of the theorems. A caller can obtain it from the
concrete construction of `1 / sqrt(d)` (`approx_canonicalScale`) or from another proved
coefficient bound, and backend metadata alone does not provide it. Hiding the error would treat a
rounded scale as an exact constant.

References:

* A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002.
* PyTorch, `torch.nn.functional.scaled_dot_product_attention`, for the runtime operator and
  last-axis normalization convention.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor
open Robustness
open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

noncomputable section

variable {β : Radix} {fexp : ℤ -> ℤ} [ValidExp fexp]
variable {rnd : ℝ -> ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-! ## The canonical `1 / sqrt(d)` coefficient -/

/-- Half-ULP budget for embedding feature dimension `d + 1` into `NF`. -/
def NF.Attention.dimensionCastError (d : Nat) : ℝ :=
  ulp β fexp (Nat.succ d : ℝ) / 2

/-- Error budget for the rounded square root of the embedded feature dimension. -/
def NF.Attention.dimensionSqrtError (d : Nat) : ℝ :=
  let dR : R := (Nat.succ d : Nat)
  dimensionCastError (β := β) (fexp := fexp) d / Real.sqrt 1 +
    ulp β fexp (Real.sqrt (NF.toReal dR)) / 2

/-- Error budget for constructing `1 / sqrt(d + 1)` in the rounded-real model. -/
def NF.Attention.canonicalScaleErrorBound (d : Nat) : ℝ :=
  let oneR : R := 1
  let dR : R := (Nat.succ d : Nat)
  let sqrtR : R := Numerics.MathFunctions.sqrt dR
  divPosErrorBound (β := β) (fexp := fexp) 1
    (ulp β fexp 1 / 2)
    (dimensionSqrtError (β := β) (fexp := fexp) (rnd := rnd) d)
    (NF.toReal oneR)
    (NF.toReal sqrtR)

/-- The canonical rounded attention scale approximates the exact real `1 / sqrt(d + 1)`.

The hypothesis `hbudget` asks the accumulated square-root error to be below one, the lower bound
on `sqrt(d + 1)` that the division bound uses. It concerns a noncomputable real bound, so the
caller proves it for the format at hand.
-/
theorem NF.Attention.approx_canonicalScale (d : Nat)
    (hbudget : dimensionSqrtError (β := β) (fexp := fexp) (rnd := rnd) d < 1) :
    (fun t => |t|)
        (NF.toReal
            (1 / Attention.scaleDenominator (α := R) (Nat.succ d)) -
          (1 / Attention.scaleDenominator (α := ℝ) (Nat.succ d))) ≤
      canonicalScaleErrorBound (β := β) (fexp := fexp) (rnd := rnd) d := by
  let dS : ℝ := (Nat.succ d : ℝ)
  let dR : R := (Nat.succ d : Nat)
  let epsD := dimensionCastError (β := β) (fexp := fexp) d
  let sqrtR : R := Numerics.MathFunctions.sqrt dR
  let epsSqrt := dimensionSqrtError (β := β) (fexp := fexp) (rnd := rnd) d
  let oneR : R := 1
  let epsOne := ulp β fexp 1 / 2
  have hdLower : (1 : ℝ) ≤ dS := by
    dsimp [dS]
    exact_mod_cast Nat.succ_le_succ (Nat.zero_le d)
  have hcast :
      abs (NF.toReal dR - dS) ≤ epsD := by
    simpa [dR, dS, epsD, dimensionCastError, NF.instNatCast] using
      (approx_ofReal (β := β) (fexp := fexp) (rnd := rnd) dS)
  have hdR0 : 0 ≤ NF.toReal dR := by
    dsimp [dR, NF.toReal, NF.instNatCast,
      NF.ofReal, NF.roundR]
    exact round_nonneg rnd (by positivity)
  have hsqrt :
      abs (NF.toReal sqrtR - Real.sqrt dS) ≤
        epsSqrt := by
    have h := approx_sqrt_of_pos_lowerBound (β := β) (fexp := fexp) (rnd := rnd)
      (x := dS) (xR := dR) (eps := epsD) (η := (1 : ℝ))
      (by norm_num) hdLower hdR0 hcast
    simpa [sqrtR, epsSqrt, dimensionSqrtError, dR, epsD] using h
  have hsqrtLower : (1 : ℝ) ≤ Real.sqrt dS := by
    exact Real.one_le_sqrt.mpr hdLower
  have hone :
      abs (NF.toReal oneR - (1 : ℝ)) ≤ epsOne := by
    have honeEq : oneR =
        NF.ofReal (β := β) (fexp := fexp) (rnd := rnd) (1 : ℝ) := by
      rfl
    rw [honeEq]
    simpa [epsOne] using
      (approx_ofReal (β := β) (fexp := fexp) (rnd := rnd) (1 : ℝ))
  have hdiv := approx_div_of_denominatorError_lt_lowerBound
    (β := β) (fexp := fexp) (rnd := rnd)
    (x := (1 : ℝ)) (y := Real.sqrt dS) (xR := oneR) (yR := sqrtR)
    (epsx := epsOne) (epsy := epsSqrt) (η := (1 : ℝ))
    hsqrtLower (by simpa [epsSqrt] using hbudget) hone hsqrt
  have hscaleR :
      1 / Attention.scaleDenominator (α := R) (Nat.succ d) = oneR / sqrtR := by
    unfold Attention.scaleDenominator
    simp only [ite_eq_right (Nat.succ_ne_zero d)]
    change 1 / Numerics.MathFunctions.sqrt dR = oneR / sqrtR
    rfl
  have hscaleS :
      1 / Attention.scaleDenominator (α := ℝ) (Nat.succ d) = (1 : ℝ) / Real.sqrt dS := by
    unfold Attention.scaleDenominator
    simp only [ite_eq_right (Nat.succ_ne_zero d)]
    change 1 / Numerics.MathFunctions.sqrt dS = (1 : ℝ) / Real.sqrt dS
    rfl
  rw [hscaleR, hscaleS]
  simpa [dR, sqrtR, oneR, epsOne, epsSqrt, canonicalScaleErrorBound,
    dimensionSqrtError] using hdiv

/-- Error after the rounded score product `Q Kᵀ`. -/
def NF.Attention.scoreErrorBound {nQ nK d : Nat} (epsQ epsK : ℝ)
    (qR : Tensor R [nQ, d])
    (kR : Tensor R [nK, d]) : ℝ :=
  Tensor.maxAbs (matmulBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
    (m := nQ) (n := d) (p := nK) epsQ epsK qR
    (Tensor.permute kR (Shape.adjacentSwap [nK, d] 0) [d, nK]))

/-- Error after multiplying scores by an approximate runtime scale. -/
def NF.Attention.scaledScoreErrorBound {nQ nK d : Nat} (epsQ epsK epsScale : ℝ)
    (scaleR : R)
    (qR : Tensor R [nQ, d])
    (kR : Tensor R [nK, d]) : ℝ :=
  let scoresR := Tensor.matmul qR (Tensor.permute kR (Shape.adjacentSwap [nK, d] 0) [d, nK])
  Tensor.maxAbs (scaleApproxBoundTensor (β := β) (fexp := fexp) (rnd := rnd)
    (scoreErrorBound (β := β) (fexp := fexp) (rnd := rnd) epsQ epsK qR kR)
    epsScale scaleR scoresR)

/-- The rounded scaled score matrix `scale * (Q Kᵀ)` is within `NF.Attention.scaledScoreErrorBound`
of the exact one, given bounds on `Q`, `K` and the scale.

Masked and unmasked attention share this prefix. It is also the contract boundary for fused score
kernels: a provider can replace the implementation as long as it proves the same approximation
statement.
-/
theorem ApproxTensor.attentionScores {nQ nK d : Nat}
    {qS : Tensor ℝ [nQ, d]}
    {kS : Tensor ℝ [nK, d]}
    {qR : Tensor R [nQ, d]}
    {kR : Tensor R [nK, d]}
    {scaleS : ℝ} {scaleR : R} {epsQ epsK epsScale : ℝ}
    (hq : ApproxTensor (α := R)
      (toSpec := NF.toReal) qS qR epsQ)
    (hk : ApproxTensor (α := R)
      (toSpec := NF.toReal) kS kR epsK)
    (hscale : |NF.toReal scaleR - scaleS| ≤
      epsScale) :
    ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.scale (Tensor.matmul qS (Tensor.permute kS
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleS)
      (Tensor.scale (Tensor.matmul qR (Tensor.permute kR
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR)
      (NF.Attention.scaledScoreErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        epsQ epsK epsScale scaleR qR kR) := by
  have hkT := permute (σ := Shape.adjacentSwap [nK, d] 0) (out := [d, nK])
    (hout := by tensor_shape) hk
  have hscores := matmul
    (β := β) (fexp := fexp) (rnd := rnd) hq hkT
  have hscaled := scale_of_approx
    (β := β) (fexp := fexp) (rnd := rnd) scaleS scaleR hscores hscale
  simpa [NF.Attention.scaledScoreErrorBound, NF.Attention.scoreErrorBound] using hscaled

/-- End-to-end output error of attention: the error of the row softmax of the rounded scaled scores
`scaledR` under the optional mask, from scores within `eps`, the pivot bound `pivotEps i` and the
lower bound `lower i` of the exact denominator of row `i` (`NF.Softmax.rowsErrorBound`), carried
through the product with the values `vR`, whose error is `epsV`. -/
def NF.Attention.outputErrorBound {m n w : Nat} (eps : ℝ) (scaledR : Tensor R [m, n])
    (mask : Option (Tensor Bool [m, n])) (epsV : ℝ) (vR : Tensor R [n, w])
    (pivotEps : Fin m → ℝ := fun _ => eps) (lower : Fin m → ℝ := fun _ => 1) : ℝ :=
  Tensor.maxAbs (matmulBoundTensor (β := β) (fexp := fexp) (rnd := rnd) (m := m) (n := n) (p := w)
    (NF.Softmax.rowsErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps scaledR mask pivotEps
      lower) epsV
    (Softmax.innermost scaledR mask) vR)

/-- Scaled dot-product attention without batch axes, `softmax(scale * (Q Kᵀ)) V` under the optional
mask, is within `NF.Attention.outputErrorBound` of the exact one, at any scale, any number of keys
and any value width.

The scale bound `hscale`, the pivot bound `pivotEps i` and the lower bound `lower i` of the exact
denominator of row `i` of scaled scores (`hpivot`), and the denominator margin `hdenom` of every
rounded row under its row of the mask (`ApproxTensor.softmax_rows_of_pivotBounds`), are the
numerical evidence attached to the runtime context. The margin of a row without an allowed key is
zero, and its weights are zero in both semantics; causal masks always allow the diagonal. No finite
value stands in for negative infinity. For the canonical scale `1 / sqrt(d + 1)`,
`NF.Attention.approx_canonicalScale` proves `hscale`. The operator is at its default two-pass
schedule; the online schedule needs its own bound.
-/
theorem ApproxTensor.scaledDotProductAttention_of_pivotBounds {nQ nK d w : Nat}
    {qS : Tensor ℝ [nQ, d]} {kS : Tensor ℝ [nK, d]} {vS : Tensor ℝ [nK, w]}
    {qR : Tensor R [nQ, d]} {kR : Tensor R [nK, d]} {vR : Tensor R [nK, w]}
    {scaleS : ℝ} {scaleR : R} {epsQ epsK epsV epsScale : ℝ} {pivotEps lower : Fin nQ → ℝ}
    (mask : Option (Tensor Bool [nQ, nK]))
    (hq : ApproxTensor (α := R) (toSpec := NF.toReal) qS qR epsQ)
    (hk : ApproxTensor (α := R) (toSpec := NF.toReal) kS kR epsK)
    (hv : ApproxTensor (α := R) (toSpec := NF.toReal) vS vR epsV)
    (hscale : |NF.toReal scaleR - scaleS| ≤ epsScale)
    (hpivot : ∀ i : Fin nQ, NF.Softmax.PivotBounds
      ((Tensor.scale (Tensor.matmul qS (Tensor.permute kS
        (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleS).unstack i)
      ((Tensor.scale (Tensor.matmul qR (Tensor.permute kR
        (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR).unstack i)
      (mask.map (Tensor.unstack · i)) (pivotEps i) (lower i))
    (hdenom : ∀ i : Fin nQ,
      NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        (NF.Attention.scaledScoreErrorBound (β := β) (fexp := fexp) (rnd := rnd)
          epsQ epsK epsScale scaleR qR kR)
        ((Tensor.scale (Tensor.matmul qR (Tensor.permute kR
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR).unstack i)
        (mask.map (Tensor.unstack · i)) (pivotEps i) < lower i) :
    ApproxTensor (α := R) (toSpec := NF.toReal)
      (Tensor.scaledDotProductAttention (batch := []) qS kS vS scaleS mask)
      (Tensor.scaledDotProductAttention (batch := []) qR kR vR scaleR mask)
      (NF.Attention.outputErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        (NF.Attention.scaledScoreErrorBound (β := β) (fexp := fexp) (rnd := rnd)
          epsQ epsK epsScale scaleR qR kR)
        (Tensor.scale (Tensor.matmul qR (Tensor.permute kR
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR) mask epsV vR pivotEps lower) := by
  have hcore := matmul (β := β) (fexp := fexp) (rnd := rnd)
    (softmax_rows_of_pivotBounds (β := β) (fexp := fexp) (rnd := rnd)
      (attentionScores (β := β) (fexp := fexp) (rnd := rnd) hq hk hscale) hpivot hdenom) hv
  have hnf : Numeric.QuotientArithmetic.supported (α := R) = false := rfl
  simp only [Tensor.scaledDotProductAttention_unbatched,
    Attention.scaledProductsSlice_one Numeric.QuotientArithmetic.supported_real,
    Attention.scaledProductsSlice_one hnf, Bool.false_eq_true, ↓reduceIte]
  exact hcore

/-- Scaled dot-product attention without batch axes under the optional mask: the instance of
`ApproxTensor.scaledDotProductAttention_of_pivotBounds` whose pivot bound and lower bound `1` on
the exact denominator of every row are derived from the bound on the scaled scores. The remaining
hypothesis is the denominator margin `hdenom`: for every row of rounded scaled scores, the
denominator error bound is below `1`.
-/
theorem ApproxTensor.scaledDotProductAttention {nQ nK d w : Nat}
    {qS : Tensor ℝ [nQ, d]} {kS : Tensor ℝ [nK, d]} {vS : Tensor ℝ [nK, w]}
    {qR : Tensor R [nQ, d]} {kR : Tensor R [nK, d]} {vR : Tensor R [nK, w]}
    {scaleS : ℝ} {scaleR : R} {epsQ epsK epsV epsScale : ℝ}
    (mask : Option (Tensor Bool [nQ, nK]))
    (hq : ApproxTensor (α := R) (toSpec := NF.toReal) qS qR epsQ)
    (hk : ApproxTensor (α := R) (toSpec := NF.toReal) kS kR epsK)
    (hv : ApproxTensor (α := R) (toSpec := NF.toReal) vS vR epsV)
    (hscale : |NF.toReal scaleR - scaleS| ≤ epsScale)
    (hdenom : ∀ i : Fin nQ,
      NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        (NF.Attention.scaledScoreErrorBound (β := β) (fexp := fexp) (rnd := rnd)
          epsQ epsK epsScale scaleR qR kR)
        ((Tensor.scale (Tensor.matmul qR (Tensor.permute kR
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR).unstack i)
        (mask.map (Tensor.unstack · i)) < 1) :
    ApproxTensor (α := R) (toSpec := NF.toReal)
      (Tensor.scaledDotProductAttention (batch := []) qS kS vS scaleS mask)
      (Tensor.scaledDotProductAttention (batch := []) qR kR vR scaleR mask)
      (NF.Attention.outputErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        (NF.Attention.scaledScoreErrorBound (β := β) (fexp := fexp) (rnd := rnd)
          epsQ epsK epsScale scaleR qR kR)
        (Tensor.scale (Tensor.matmul qR (Tensor.permute kR
          (Shape.adjacentSwap [nK, d] 0) [d, nK])) scaleR) mask epsV vR) :=
  scaledDotProductAttention_of_pivotBounds mask hq hk hv hscale
    (fun i => pivotBounds
      (unstack (attentionScores (β := β) (fexp := fexp) (rnd := rnd) hq hk hscale) i) _) hdenom

end

end TorchLean

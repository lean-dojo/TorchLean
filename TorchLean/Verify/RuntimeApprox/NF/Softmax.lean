/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Softmax
public import TorchLean.NN.Softmax.FDeriv
public import TorchLean.Verify.RuntimeApprox.NF.ShapeOps
public import TorchLean.Tensor.Layers.Attention

/-!
# Axis softmax

Forward and backward error bounds for the coupled, vector-valued softmax used in attention, in the
rounded-real `NF` model, with analytic facts about the exact softmax and its JVP. It is separate
from the elementwise NF sigmoid: axis softmax has a shared denominator and a dense Jacobian, while
the sigmoid acts on each tensor entry by itself.

The stable spec implementation is `TorchLean.Softmax.vec`, with an optional mask, and
`TorchLean.NN.Softmax` proves that its entries lie in `[0,1]` and sum to one on a row with an
allowed key. The analytic derivative is `TorchLean.Vec.softmaxJVP`. Its Jacobian is self-adjoint, so
the same formula implements the VJP. The rounded-real forward bounds hold under every mask and
follow the pivot subtraction, exponential, mask, sequential summation, and division, and they take
their denominator-error margins as proof premises. The general bound
`ApproxTensor.softmaxVec_of_pivotBounds` also takes a bound on the rounded pivot and a positive
lower bound on the exact denominator (`NF.Softmax.PivotBounds`), and `ApproxTensor.softmaxVec`
derives both from the input bound.
For configured IEEE formats, `TorchLean.Roundoff.Softmax.vec_mixedError` bounds the same
`Softmax.vec` directly: each output is finite and has a mixed error, and the shifted exponentials
sum to at least one, so it needs no margin on the computed denominator.
The module is noncomputable and contains no executable certificate checker, and a native softmax
kernel needs its own proof. The conservation law `sum_softmaxJVP` concerns the exact real JVP, whose
coordinates sum to zero, and a rounded VJP need not satisfy it exactly.

References:

* A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd ed., 2008, for forward/reverse
  differentiation of coupled maps.
* A. A. Baydin et al., "Automatic Differentiation in Machine Learning: a Survey," JMLR 2018.
* PyTorch `torch.nn.functional.softmax` documentation for the runtime axis convention.
-/

@[expose] public section

namespace TorchLean

open scoped BigOperators

open Vec
open Tensor Softmax
open Robustness
open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

noncomputable section

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-! ## Rounded stable softmax -/

omit [ValidRndToNearest rnd] in
/-- Under one mask, the rounded entry at the rounded pivot is within the input budget of the exact
entry at the exact pivot, though the two pivots may differ: both are the largest allowed entry, and
selecting it performs no arithmetic. -/
theorem ApproxTensor.getScalar_pivot? {n : Nat} {xS : Tensor ℝ [n]} {xR : Tensor R [n]} {eps : ℝ}
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps)
    (mask : Option (Tensor Bool [n])) {pS pR : Fin n}
    (hpS : Softmax.pivot? xS mask = some pS) (hpR : Softmax.pivot? xR mask = some pR) :
    |NF.toReal (xR.getScalar pR) - xS.getScalar pS| ≤ eps := by
  have hpoint (i : Fin n) : |NF.toReal (xR.getScalar i) - xS.getScalar i| ≤ eps := by
    simpa [Tensor.getScalar, Tensor.item, Tensor.unstack_apply] using
      (approxTensor_scalar_item_iff (α := R) (toSpec := NF.toReal)).mp (unstack hx i)
  obtain ⟨hpSAllowed, hmaxS⟩ := Softmax.pivot?_spec id (fun _ _ => Iff.rfl) xS mask hpS
  obtain ⟨hpRAllowed, hmaxR⟩ := Softmax.pivot?_spec NF.toReal (fun _ _ => Iff.rfl) xR mask hpR
  have hS : xS.getScalar pR ≤ xS.getScalar pS := hmaxS pR hpRAllowed
  have hR := hmaxR pS hpSAllowed
  have hpR' := abs_sub_le_iff.mp (hpoint pR)
  have hpS' := abs_sub_le_iff.mp (hpoint pS)
  rw [abs_sub_le_iff]
  constructor <;> linarith [hpR'.1, hpS'.2]

omit [ValidRndToNearest rnd] in
/-- The premises of the general softmax bound on a row, besides the bound of its entries: the
rounded pivot is within `pivotEps` of the exact pivot, and the exact shifted exponentials sum to at
least `lower`. The two pivots may be different keys. -/
structure NF.Softmax.PivotBounds {n : Nat} (xS : Tensor ℝ [n]) (xR : Tensor R [n])
    (mask : Option (Tensor Bool [n])) (pivotEps lower : ℝ) : Prop where
  /-- The rounded pivot is within `pivotEps` of the exact pivot. -/
  approx_pivot : ∀ {pS pR : Fin n}, Softmax.pivot? xS mask = some pS →
    Softmax.pivot? xR mask = some pR → |NF.toReal (xR.getScalar pR) - xS.getScalar pS| ≤ pivotEps
  /-- The exact shifted exponentials sum to at least `lower`. -/
  lower_le_sum : ∀ {pS : Fin n}, Softmax.pivot? xS mask = some pS →
    lower ≤ Tensor.sum (Softmax.shiftedExp xS mask pS)

omit [ValidRndToNearest rnd] in
/-- Entries within `eps` give the premises of the general softmax bound at `pivotEps = eps` and
`lower = 1`: the two pivots are the largest allowed entries of their rows, and the exact shifted
exponentials sum to at least the `exp 0 = 1` of the pivot. -/
theorem ApproxTensor.pivotBounds {n : Nat} {xS : Tensor ℝ [n]} {xR : Tensor R [n]} {eps : ℝ}
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps)
    (mask : Option (Tensor Bool [n])) :
    NF.Softmax.PivotBounds xS xR mask eps 1 where
  approx_pivot hpS hpR := getScalar_pivot? hx mask hpS hpR
  lower_le_sum hpS := (Softmax.sum_shiftedExp_bounds xS mask hpS).1

/-- Error after subtracting the rounded entry at `p` from every logit, for logits within `eps` and
an entry at `p` within `pivotEps` of the exact pivot. -/
def NF.Softmax.shiftErrorBound {n : Nat} (eps : ℝ) (xR : Tensor R [n]) (p : Fin n)
    (pivotEps : ℝ := eps) : ℝ :=
  Tensor.maxAbs
    (subBoundTensor (β := β) (fexp := fexp) eps pivotEps xR (Tensor.full _ (xR.getScalar p)))

/-- Error after exponentiating the logits shifted by the rounded entry at `p`. A mask adds none,
since it only replaces exponentials by exact zeros. -/
def NF.Softmax.exponentErrorBound {n : Nat} (eps : ℝ) (xR : Tensor R [n]) (p : Fin n)
    (pivotEps : ℝ := eps) : ℝ :=
  Tensor.maxAbs
    (expBoundTensor (β := β) (fexp := fexp)
      (shiftErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR p pivotEps)
      (xR - Tensor.full _ (xR.getScalar p)))

/-- Error in the sequentially rounded denominator of the rounded row under the optional mask, at
its pivot, and zero on a row without an allowed key. -/
def NF.Softmax.denominatorErrorBound {n : Nat} (eps : ℝ) (xR : Tensor R [n])
    (mask : Option (Tensor Bool [n]) := none) (pivotEps : ℝ := eps) : ℝ :=
  match Softmax.pivot? xR mask with
  | none => 0
  | some p =>
      sumBound (β := β) (fexp := fexp) (rnd := rnd)
        (exponentErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR p pivotEps)
        (Softmax.shiftedExp xR mask p)

/-- Per-coordinate output budget for stable softmax under the optional mask.

The exact denominator is at least `lower`, and the forward theorem also takes a proof of
`denominatorErrorBound eps xR mask pivotEps < lower`, which keeps the rounded denominator positive.
That premise is a proposition about a real number, proved by the caller. A row without an allowed
key is zero in both semantics.
-/
def NF.Softmax.boundTensor {n : Nat} (eps : ℝ) (xR : Tensor R [n])
    (mask : Option (Tensor Bool [n]) := none) (pivotEps : ℝ := eps) (lower : ℝ := 1) :
    Tensor ℝ [n] :=
  match Softmax.pivot? xR mask with
  | none => Tensor.full _ 0
  | some p =>
      let numerators := Softmax.shiftedExp xR mask p
      let epsNum := exponentErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR p pivotEps
      divPosBoundTensor (β := β) (fexp := fexp) (rnd := rnd) lower epsNum
        (sumBound (β := β) (fexp := fexp) (rnd := rnd) epsNum numerators) numerators
        (Tensor.full _ (Tensor.sum numerators))

/-- Infinity-norm forward-error budget for stable vector softmax under the optional mask. -/
def NF.Softmax.errorBound {n : Nat} (eps : ℝ) (xR : Tensor R [n])
    (mask : Option (Tensor Bool [n]) := none) (pivotEps : ℝ := eps) (lower : ℝ := 1) : ℝ :=
  Tensor.maxAbs (boundTensor (β := β) (fexp := fexp) (rnd := rnd) eps xR mask pivotEps lower)

/-- Without a mask, the shifted exponentials are the staged program the rounded bounds follow:
subtract the entry at `p`, then exponentiate. -/
theorem NF.Softmax.shiftedExp_none {α : Type} [Storage α] [Context α] {n : Nat}
    (t : Tensor α [n]) (p : Fin n) :
    Softmax.shiftedExp t none p = Tensor.exp (t - Tensor.full _ (t.getScalar p)) := by
  ext j
  simp [Softmax.shiftedExp, Tensor.exp, sub_def]

/-- Under a mask, the shifted exponentials are the unmasked ones with the blocked keys set to an
exact zero. -/
theorem NF.Softmax.shiftedExp_some {α : Type} [Storage α] [Context α] {n : Nat}
    (t : Tensor α [n]) (mask : Tensor Bool [n]) (p : Fin n) :
    Softmax.shiftedExp t (some mask) p =
      zipWith (fun x allowed => if allowed then x else 0)
        (Tensor.exp (t - Tensor.full _ (t.getScalar p))) mask := by
  ext j
  simp [Softmax.shiftedExp, Tensor.exp, sub_def]
  -- `simp` leaves the two `Decidable` instances, which agree after unfolding `allowed`.
  rfl

/-- The pivot-shifted `NF` implementation approximates real vector softmax under any mask.

The theorem follows the rounded-real stages: pivot selection, subtraction, exponential, the mask,
sequential sum, and division. Besides the input approximation, it takes a bound `pivotEps` on the
rounded pivot and a lower bound `lower` on the exact denominator (`NF.Softmax.PivotBounds`), and a
proof that the denominator error is below `lower`. The exact and rounded pivots may be different
keys. A row without an allowed key is zero in both semantics.
-/
theorem ApproxTensor.softmaxVec_of_pivotBounds {n : Nat} {xS : Tensor ℝ [n]} {xR : Tensor R [n]}
    {eps pivotEps lower : ℝ} {mask : Option (Tensor Bool [n])}
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps)
    (hpivot : NF.Softmax.PivotBounds xS xR mask pivotEps lower)
    (hdenom : NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR mask
      pivotEps < lower) :
    ApproxTensor (α := R) (toSpec := NF.toReal) (Softmax.vec xS mask) (Softmax.vec xR mask)
      (NF.Softmax.errorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR mask pivotEps lower) := by
  have hblocked : Softmax.pivot? xS mask = none ↔ Softmax.pivot? xR mask = none :=
    (Softmax.pivot?_eq_none xS mask).trans (Softmax.pivot?_eq_none xR mask).symm
  cases hpR : Softmax.pivot? xR mask with
  | none =>
      simp only [Softmax.vec, hpR, hblocked.mpr hpR]
      exact mono (full_zero (β := β) (fexp := fexp) (rnd := rnd)) (Tensor.maxAbs_nonneg _)
  | some pR =>
      obtain ⟨pS, hpS⟩ : ∃ pS, Softmax.pivot? xS mask = some pS := by
        cases hpS : Softmax.pivot? xS mask with
        | none => cases hpR.symm.trans (hblocked.mp hpS)
        | some pS => exact ⟨pS, rfl⟩
      let epsNum :=
        NF.Softmax.exponentErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR pR pivotEps
      have hexp := exp (β := β) (fexp := fexp) (rnd := rnd)
        (sub (β := β) (fexp := fexp) (rnd := rnd) hx
          (full (s := .dim n .scalar) (hpivot.approx_pivot hpS hpR)))
      have hnum : ApproxTensor (α := R) (toSpec := NF.toReal)
          (Softmax.shiftedExp xS mask pS) (Softmax.shiftedExp xR mask pR) epsNum := by
        cases mask with
        | none =>
            rw [NF.Softmax.shiftedExp_none, NF.Softmax.shiftedExp_none]
            exact hexp
        | some mask =>
            rw [NF.Softmax.shiftedExp_some, NF.Softmax.shiftedExp_some]
            exact applyBoolMask (β := β) (fexp := fexp) (rnd := rnd) mask hexp
      have hden := full (s := .dim n .scalar)
        ((approxTensor_scalar_iff (α := R) (toSpec := NF.toReal)).mp
          (sum (β := β) (fexp := fexp) (rnd := rnd) hnum))
      have hmargin : NF.sumBound (β := β) (fexp := fexp) (rnd := rnd) epsNum
          (Softmax.shiftedExp xR mask pR) < lower := by
        simpa only [NF.Softmax.denominatorErrorBound, hpR] using hdenom
      have hout := div_of_denominatorError_lt_lowerBound (β := β) (fexp := fexp)
          (rnd := rnd) lower hnum hden (Tensor.forall_full (hpivot.lower_le_sum hpS)) hmargin
      simp only [Softmax.vec, NF.Softmax.errorBound, NF.Softmax.boundTensor, hpS, hpR]
      rw [Softmax.normalizeWeights_eq_div _ (by rfl), Softmax.normalizeWeights_eq_div _ (by rfl)]
      exact hout

/-- The pivot-shifted `NF` implementation approximates real vector softmax under any mask, with
the pivot bound `eps` and the lower bound `1` on the exact denominator, both derived from the input
bound (`ApproxTensor.pivotBounds`). Besides the input approximation, it requires a proof that the
denominator error is below `1`.
-/
theorem ApproxTensor.softmaxVec {n : Nat} {xS : Tensor ℝ [n]} {xR : Tensor R [n]} {eps : ℝ}
    {mask : Option (Tensor Bool [n])}
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps)
    (hdenom :
      NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR mask < 1) :
    ApproxTensor (α := R) (toSpec := NF.toReal) (Softmax.vec xS mask) (Softmax.vec xR mask)
      (NF.Softmax.errorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR mask) :=
  softmaxVec_of_pivotBounds hx (pivotBounds hx mask) hdenom

/-- Row-wise error tensor for last-axis softmax on a matrix under the optional mask, with the pivot
bound `pivotEps i` and the lower bound `lower i` of the exact denominator of row `i`. -/
def NF.Softmax.rowsBoundTensor {m n : Nat} (eps : ℝ) (xR : Tensor R [m, n])
    (mask : Option (Tensor Bool [m, n]) := none) (pivotEps : Fin m → ℝ := fun _ => eps)
    (lower : Fin m → ℝ := fun _ => 1) : Tensor ℝ [m, n] :=
  Tensor.stackLeading fun i =>
    boundTensor (β := β) (fexp := fexp) (rnd := rnd) eps (xR.unstack i)
      (mask.map (Tensor.unstack · i)) (pivotEps i) (lower i)

/-- Global infinity-norm budget for row-wise last-axis softmax under the optional mask. -/
def NF.Softmax.rowsErrorBound {m n : Nat} (eps : ℝ) (xR : Tensor R [m, n])
    (mask : Option (Tensor Bool [m, n]) := none) (pivotEps : Fin m → ℝ := fun _ => eps)
    (lower : Fin m → ℝ := fun _ => 1) : ℝ :=
  Tensor.maxAbs (rowsBoundTensor (β := β) (fexp := fexp) (rnd := rnd) eps xR mask pivotEps lower)

/-- Matrix-level stable softmax under the optional mask, obtained by applying the general vector
theorem independently to each row with its row of the mask, its pivot bound `pivotEps i` and the
lower bound `lower i` of its exact denominator.

The denominator premise is proved separately for each row, and holds on a row without an allowed
key. The output uses one global infinity-norm budget, as required by the matrix multiplication and
graph composition contracts.
-/
theorem ApproxTensor.softmax_rows_of_pivotBounds {m n : Nat} {xS : Tensor ℝ [m, n]}
    {xR : Tensor R [m, n]} {eps : ℝ} {mask : Option (Tensor Bool [m, n])}
    {pivotEps lower : Fin m → ℝ}
    (hx : ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps)
    (hpivot : ∀ i : Fin m, NF.Softmax.PivotBounds (xS.unstack i) (xR.unstack i)
      (mask.map (Tensor.unstack · i)) (pivotEps i) (lower i))
    (hdenom : ∀ i : Fin m,
      NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps
        (xR.unstack i) (mask.map (Tensor.unstack · i)) (pivotEps i) < lower i) :
    ApproxTensor (α := R) (toSpec := NF.toReal)
      (Softmax.innermost xS mask) (Softmax.innermost xR mask)
      (NF.Softmax.rowsErrorBound (β := β) (fexp := fexp) (rnd := rnd) eps xR mask pivotEps
        lower) := by
  refine approxTensor_dim_of_forall (Tensor.maxAbs_nonneg _) fun i => ?_
  rw [Softmax.unstack_innermost_matrix, Softmax.unstack_innermost_matrix]
  refine mono (softmaxVec_of_pivotBounds (β := β) (fexp := fexp) (rnd := rnd) (unstack hx i)
    (hpivot i) (hdenom i)) ?_
  simpa [NF.Softmax.rowsErrorBound, NF.Softmax.rowsBoundTensor, NF.Softmax.errorBound] using
    Tensor.maxAbs_unstack_le
      (NF.Softmax.rowsBoundTensor (β := β) (fexp := fexp) (rnd := rnd) eps xR mask pivotEps
        lower) i

/-! ## Rounded softmax backward -/

/-- Error in the `dY * softmax(x)` product used by the softmax VJP. -/
def NF.Softmax.vjpProductError {n : Nat} (epsDY epsY : ℝ)
    (dYR yR : Tensor R [Nat.succ n]) : ℝ :=
  Tensor.maxAbs (mulBoundTensor (β := β) (fexp := fexp) epsDY epsY dYR yR)

/-- Error in the rounded dot product `sum (dY * softmax(x))`. -/
def NF.Softmax.vjpDotError {n : Nat} (epsDY epsY : ℝ)
    (dYR yR : Tensor R [Nat.succ n]) : ℝ :=
  let productR := dYR * yR
  sumBound (β := β) (fexp := fexp) (rnd := rnd)
    (vjpProductError (β := β) (fexp := fexp) epsDY epsY dYR yR) productR

/-- Error after subtracting the replicated rounded softmax dot product from `dY`. -/
def NF.Softmax.vjpCenteredError {n : Nat} (epsDY epsY : ℝ)
    (dYR yR : Tensor R [Nat.succ n]) : ℝ :=
  let dotR : R := Tensor.sum (dYR * yR)
  let dotRepR : Tensor R [Nat.succ n] := Tensor.full _ dotR
  Tensor.maxAbs (subBoundTensor (β := β) (fexp := fexp)
    epsDY (vjpDotError (β := β) (fexp := fexp) (rnd := rnd) epsDY epsY dYR yR)
    dYR dotRepR)

/-- End-to-end infinity-norm budget for the rounded softmax VJP.

With `center = some i`, the budget also charges the rounded subtraction of upstream coordinate `i`
from every coordinate before the weighted reduction. Selecting the coordinate adds no rounding, and
both operands of the subtraction carry the upstream budget `epsDY`. The default `none` gives the
uncentered formula for arbitrary supplied weights, and attention uses the centered one.
-/
def NF.Softmax.vjpErrorBound {n : Nat} (epsDY epsY : ℝ)
    (dYR yR : Tensor R [Nat.succ n]) (center : Option (Fin (Nat.succ n)) := none) : ℝ :=
  let uncentered (eps : ℝ) (upstream : Tensor R [Nat.succ n]) :=
    let dotR : R := Tensor.sum (upstream * yR)
    let centeredR := upstream -
      (Tensor.full _ dotR : Tensor R [Nat.succ n])
    Tensor.maxAbs (mulBoundTensor (β := β) (fexp := fexp)
      epsY (vjpCenteredError (β := β) (fexp := fexp) (rnd := rnd) eps epsY upstream yR)
      yR centeredR)
  match center with
  | none => uncentered epsDY dYR
  | some i =>
      let anchor : Tensor R [Nat.succ n] := Tensor.full _ (dYR.getScalar i)
      let centered := dYR - anchor
      let eps := Tensor.maxAbs (subBoundTensor (β := β) (fexp := fexp)
        epsDY epsDY dYR anchor)
      uncentered eps centered

/-- Rounded VJP theorem for any already-certified softmax weight vector.

Ordinary and hard-masked softmax share the formula. Blocked weights are exactly zero, so the
gradient at blocked logits is exactly zero and the masked case needs no finite-sentinel derivative
rule.
-/
theorem ApproxTensor.softmaxBackwardFromWeights {n : Nat}
    {yS dYS : Tensor ℝ [Nat.succ n]}
    {yR dYR : Tensor R [Nat.succ n]} {epsY epsDY : ℝ}
    (hy : ApproxTensor (α := R)
      (toSpec := NF.toReal) yS yR epsY)
    (hdY : ApproxTensor (α := R)
      (toSpec := NF.toReal) dYS dYR epsDY) :
    ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Softmax.backwardFromWeights yS dYS)
      (Softmax.backwardFromWeights yR dYR)
      (NF.Softmax.vjpErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        epsDY epsY dYR yR) := by
  let productS := dYS * yS
  let productR := dYR * yR
  let epsProduct := NF.Softmax.vjpProductError (β := β) (fexp := fexp) epsDY epsY dYR yR
  let dotS : ℝ := Tensor.sum productS
  let dotR : R := Tensor.sum productR
  let epsDot := NF.Softmax.vjpDotError (β := β) (fexp := fexp) (rnd := rnd) epsDY epsY dYR yR
  let dotRepS : Tensor ℝ [Nat.succ n] := Tensor.full _ dotS
  let dotRepR : Tensor R [Nat.succ n] := Tensor.full _ dotR
  let centeredS := dYS - dotRepS
  let centeredR := dYR - dotRepR
  let epsCentered :=
    NF.Softmax.vjpCenteredError (β := β) (fexp := fexp) (rnd := rnd) epsDY epsY dYR yR

  have hproduct : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      productS productR epsProduct := by
    have h := mul (β := β) (fexp := fexp) (rnd := rnd) hdY hy
    simpa [productS, productR, epsProduct, NF.Softmax.vjpProductError] using h
  have hdot : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.scalar dotS) (Tensor.scalar dotR) epsDot := by
    have h := sum (β := β) (fexp := fexp) (rnd := rnd) hproduct
    simpa [dotS, dotR, epsDot, NF.Softmax.vjpDotError, productR, epsProduct] using h
  have hdotRep : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      dotRepS dotRepR epsDot := by
    simpa [dotRepS, dotRepR] using
      (full_item (toSpec := NF.toReal)
        (s := .dim (Nat.succ n) .scalar) hdot)
  have hcentered : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      centeredS centeredR epsCentered := by
    have h := sub (β := β) (fexp := fexp) (rnd := rnd) hdY hdotRep
    simpa [centeredS, centeredR, epsCentered, NF.Softmax.vjpCenteredError, dotRepR, dotR, productR,
      epsDot] using h
  have hout := mul (β := β) (fexp := fexp) (rnd := rnd) hy hcentered
  simpa [Softmax.backwardFromWeights, productS, productR, dotS, dotR,
    dotRepS, dotRepR, centeredS, centeredR, epsCentered, NF.Softmax.vjpErrorBound] using hout

-- Rewrite the unsupported branch abstractly, before instantiating its scalar dictionary with NF.
-- Reducing the concrete dictionary through the complete replay body makes kernel checking costly.
private theorem NF.Softmax.vecBackward_eq_of_unsupported {α : Type} [Storage α] [Context α]
    {n : Nat} (weights gradient : Tensor α [n]) (anchor : α)
    (h : Numeric.QuotientArithmetic.supported (α := α) = false) :
    Softmax.vecBackward weights gradient anchor =
      let centered := gradient - Tensor.full _ anchor
      let mean := Tensor.sum (centered * weights)
      weights * (centered - Tensor.full _ mean) := by
  simp only [Softmax.vecBackward, h, Bool.not_false, ↓reduceIte]

/-- Numerical bound for the centered helper used by attention's JVP and VJP.

The exact row must be normalized or identically zero. The pivot of the rounded weights selects the
anchor, and the exact weights may have their maximum elsewhere. The budget counts the upstream
error of both subtraction operands and the rounding of the subtraction itself, which precedes the
weighted reduction.
-/
theorem ApproxTensor.softmaxBackwardFromWeights_centered {n : Nat}
    {yS dYS : Tensor ℝ [Nat.succ n]}
    {yR dYR : Tensor R [Nat.succ n]} {epsY epsDY : ℝ}
    (hy : ApproxTensor (α := R)
      (toSpec := NF.toReal) yS yR epsY)
    (hdY : ApproxTensor (α := R)
      (toSpec := NF.toReal) dYS dYR epsDY)
    (hmass : (∑ j, yS.getScalar j) = 1 ∨ ∀ j, yS.getScalar j = 0) :
    let center : Fin (Nat.succ n) := Softmax.pivot yR
    ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Softmax.backwardFromWeights yS dYS (center := true))
      (Softmax.backwardFromWeights yR dYR (center := true))
      (NF.Softmax.vjpErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        epsDY epsY dYR yR (center := some center)) := by
  dsimp only
  let center : Fin (Nat.succ n) := Softmax.pivot yR
  have hanchor : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.scalar (dYS.getScalar center)) (Tensor.scalar (dYR.getScalar center)) epsDY := by
    apply approxTensor_scalar_iff.mpr
    have hi := unstack hdY center
    have hscalar := approxTensor_scalar_item_iff.mp hi
    simpa [Tensor.getScalar, Tensor.item, Tensor.unstack_apply] using hscalar
  let anchorS : Tensor ℝ [Nat.succ n] := Tensor.full _ (dYS.getScalar center)
  let anchorR : Tensor R [Nat.succ n] := Tensor.full _ (dYR.getScalar center)
  let shiftedS := dYS - anchorS
  let shiftedR := dYR - anchorR
  let epsShifted := Tensor.maxAbs
    (NF.subBoundTensor (β := β) (fexp := fexp) epsDY epsDY dYR anchorR)
  have hshifted : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      shiftedS shiftedR epsShifted :=
    sub hdY (full (approxTensor_scalar_iff.mp hanchor))
  have hout := softmaxBackwardFromWeights
    (β := β) (fexp := fexp) (rnd := rnd) hy hshifted
  have hruntime : Softmax.backwardFromWeights yR dYR (center := true) =
      Softmax.backwardFromWeights yR shiftedR := by
    change Softmax.vecBackward yR dYR (dYR.getScalar center) = _
    rw [NF.Softmax.vecBackward_eq_of_unsupported _ _ _ (by rfl)]
    rfl
  rw [Softmax.backwardFromWeights_shift yS dYS (dYS.getScalar center) hmass
    (center := true), hruntime]
  exact hout

/-- Error theorem for the rounded-real softmax VJP, including its upstream centering.

It is the training-time companion of `softmaxVec` and takes the same denominator
premise. The anchor is the upstream coordinate at the argmax of the rounded logits, which need not
be the exact argmax. Selecting it adds no rounding, and the budget charges the first subtraction
before `ApproxTensor.softmaxBackwardFromWeights` bounds the weighted reduction.
-/
theorem ApproxTensor.softmaxBackward {n : Nat}
    {xS dYS : Tensor ℝ [Nat.succ n]}
    {xR dYR : Tensor R [Nat.succ n]} {epsX epsDY : ℝ}
    (hx : ApproxTensor (α := R)
      (toSpec := NF.toReal) xS xR epsX)
    (hdY : ApproxTensor (α := R)
      (toSpec := NF.toReal) dYS dYR epsDY)
    (hdenom : NF.Softmax.denominatorErrorBound (β := β) (fexp := fexp) (rnd := rnd) epsX xR < 1) :
    let center : Fin (Nat.succ n) := Softmax.pivot xR
    let yR := Softmax.vec xR
    ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.softmaxBackward xS dYS ⟨0, Nat.one_pos⟩)
      (Tensor.softmaxBackward xR dYR ⟨0, Nat.one_pos⟩)
      (NF.Softmax.vjpErrorBound (β := β) (fexp := fexp) (rnd := rnd)
        epsDY (NF.Softmax.errorBound (β := β) (fexp := fexp) (rnd := rnd) epsX xR)
        dYR yR (center := some center)) := by
  dsimp only
  let center : Fin (Nat.succ n) := Softmax.pivot xR
  let yS := Softmax.vec xS
  let yR := Softmax.vec xR
  let epsY := NF.Softmax.errorBound (β := β) (fexp := fexp) (rnd := rnd) epsX xR
  have hy : ApproxTensor (α := R)
      (toSpec := NF.toReal) yS yR epsY := by
    simpa [yS, yR, epsY] using
      (softmaxVec (β := β) (fexp := fexp) (rnd := rnd) hx hdenom)
  have hanchor : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.scalar (dYS.getScalar center)) (Tensor.scalar (dYR.getScalar center)) epsDY := by
    apply approxTensor_scalar_iff.mpr
    have hi := unstack hdY center
    have hscalar := approxTensor_scalar_item_iff.mp hi
    simpa [Tensor.getScalar, Tensor.item, Tensor.unstack_apply] using hscalar
  let anchorS : Tensor ℝ [Nat.succ n] := Tensor.full _ (dYS.getScalar center)
  let anchorR : Tensor R [Nat.succ n] := Tensor.full _ (dYR.getScalar center)
  let shiftedS := dYS - anchorS
  let shiftedR := dYR - anchorR
  let epsShifted := Tensor.maxAbs
    (NF.subBoundTensor (β := β) (fexp := fexp) epsDY epsDY dYR anchorR)
  have hshifted : ApproxTensor (α := R)
      (toSpec := NF.toReal)
      shiftedS shiftedR epsShifted :=
    sub hdY (full (approxTensor_scalar_iff.mp hanchor))
  have hout := softmaxBackwardFromWeights
    (β := β) (fexp := fexp) (rnd := rnd) hy hshifted
  have hruntime : Tensor.softmaxBackward xR dYR ⟨0, Shape.AxisInBounds.proof⟩ =
      Softmax.backwardFromWeights yR shiftedR := by
    change Softmax.innermostBackward xR dYR none = _
    simp only [Softmax.innermostBackward, Softmax.pivot?_none xR (Nat.succ_pos n)]
    rw [NF.Softmax.vecBackward_eq_of_unsupported _ _ _ (by rfl)]
    rfl
  rw [Tensor.softmaxBackward_eq_backwardFromWeights xS dYS (dYS.getScalar center), hruntime]
  exact hout

/-- A softmax JVP is tangent to the probability simplex: its coordinates sum to zero. -/
theorem Vec.sum_softmaxJVP {n : Nat} (x dx : Vec (Nat.succ n)) :
    (∑ i, softmaxJVP x dx i) = 0 := by
  classical
  let y : Vec (Nat.succ n) := softmax x
  let s : Real := inner ℝ y dx
  have hy : (∑ i, y i) = 1 := sum_softmax x
  have hs : s = ∑ i, y i * dx i := by
    simp [s, inner_eq_sum_mul]
  calc
    (∑ i, softmaxJVP x dx i) = ∑ i, y i * (dx i - s) := by
      simp [softmaxJVP_apply, y, s]
    _ = (∑ i, y i * dx i) - (∑ i, y i) * s := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => mul_sub _ _ _
    _ = 0 := by rw [hy, hs]; ring

/-- Coordinatewise VJP/JVP bound in the infinity norm.

If every upstream coordinate has magnitude at most `G`, then every softmax input gradient has
magnitude at most `2G`. The estimate is dimension-free because softmax weights are nonnegative and
sum to one. It is conservative, and a tighter certificate can keep the factor
`2 * y_i * (1 - y_i)` for each coordinate.
-/
theorem Vec.abs_softmaxJVP_le_two_mul {n : Nat} (x dx : Vec (Nat.succ n)) (G : Real)
    (hdx : ∀ i, abs (dx i) ≤ G) (i : Fin (Nat.succ n)) :
    abs (softmaxJVP x dx i) ≤ 2 * G := by
  classical
  let y : Vec (Nat.succ n) := softmax x
  let s : Real := inner ℝ y dx
  have hyPos : ∀ j, 0 < y j := by
    intro j
    simp only [y, softmax_apply]
    exact div_pos (Real.exp_pos (x j)) (sumExp_pos x)
  have hySum : (∑ j, y j) = 1 := sum_softmax x
  have hs : s = ∑ j, y j * dx j := by
    simp [s, inner_eq_sum_mul]
  have hsAbs : abs s ≤ G := by
    rw [hs]
    calc
      abs (∑ j, y j * dx j) ≤ ∑ j, abs (y j * dx j) :=
        Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j, y j * abs (dx j) := by
        refine Finset.sum_congr rfl ?_
        intro j _
        rw [abs_mul, abs_of_pos (hyPos j)]
      _ ≤ ∑ j, y j * G := by
        refine Finset.sum_le_sum ?_
        intro j _
        exact mul_le_mul_of_nonneg_left (hdx j) (le_of_lt (hyPos j))
      _ = G := by rw [← Finset.sum_mul, hySum, one_mul]
  have hyLeOne : y i ≤ 1 := by
    calc
      y i ≤ ∑ j, y j :=
        Finset.single_le_sum (fun j _ => le_of_lt (hyPos j)) (Finset.mem_univ i)
      _ = 1 := hySum
  have hdiff : abs (dx i - s) ≤ 2 * G := by
    calc
      abs (dx i - s) ≤ abs (dx i) + abs s := abs_sub _ _
      _ ≤ G + G := add_le_add (hdx i) hsAbs
      _ = 2 * G := by ring
  rw [softmaxJVP_apply]
  change abs (y i * (dx i - s)) ≤ 2 * G
  rw [abs_mul, abs_of_pos (hyPos i)]
  calc
    y i * abs (dx i - s) ≤ 1 * abs (dx i - s) :=
      mul_le_mul_of_nonneg_right hyLeOne (abs_nonneg _)
    _ ≤ 1 * (2 * G) := mul_le_mul_of_nonneg_left hdiff zero_le_one
    _ = 2 * G := one_mul _

end

end TorchLean

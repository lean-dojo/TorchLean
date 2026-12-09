/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.Scalar

/-!
# NF Sum Reduction Bounds

Forward-error bounds for rounded sums in a given order. `NF.listSumBoundState` adds the rounded
terms `term i` for the indices `i` of a list, left to right, and pairs the rounded accumulator with
its absolute-error budget: each addition grows the budget by the term's error and half an ULP of the
exact sum of accumulator and term (`NF.accumulationError`). `NF.approx_listSumBoundState` is the
induction, from any starting accumulator and error, and `NF.listSumBoundState_snd` shows that the
starting error passes through unchanged.

Its instances start at an exact zero: the tensor sum `ApproxTensor.sum` over the row-major
coordinates of `Tensor.sum`, the dot products `NF.dotBound` of `NF/Linalg.lean`, whose terms are
rounded products with the budget `NF.productError`, and the convolution and gradient entries of
`NF/Convolution.lean` over their kernel taps. Each instance rounds products and sums separately in
the order of its own fold, so rounded addition is never reassociated. A sum in another reduction
order has the budget of its own tree, `NF.orderSumBoundState` of `NF/ReductionOps.lean`; a native
kernel whose accumulation order is not known to match needs its own bound.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

noncomputable section

open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-- Error budget after one rounded addition of `term`, within `termError` of its ideal value, to
`acc`, within `accError` of its ideal value. -/
def NF.accumulationError (acc term : R) (accError termError : ℝ) : ℝ :=
  accError + termError +
    ulp β fexp
      (NF.toReal acc +
        NF.toReal term) / 2

/-- Error budget after one rounded multiplication of `x` and `y`, within `xError` and `yError` of
their ideal values: the propagated error `|x| * yError + |y| * xError + xError * yError` of
`ApproxScalar.mul` at the decoded operands, plus half an ULP of their exact product. -/
def NF.productError (x y : R) (xError yError : ℝ) : ℝ :=
  |NF.toReal x| * yError + |NF.toReal y| * xError + xError * yError +
    ulp β fexp (NF.toReal x * NF.toReal y) / 2

/-- Add the rounded terms `term index` over `indices`, in order, from `initial`, carrying the
rounded sum and its absolute-error budget. -/
def NF.listSumBoundState {ι : Type} (indices : List ι)
    (term : ι → R) (termError : ι → ℝ) (initial : R × ℝ) : R × ℝ :=
  indices.foldl (fun state index =>
    let value := term index
    (state.1 + value,
      accumulationError (β := β) (fexp := fexp) (rnd := rnd)
        state.1 value state.2 (termError index))) initial

/-- Error budget for a rounded sum beginning at an exact zero. -/
def NF.listSumBound {ι : Type} (indices : List ι)
    (term : ι → R) (termError : ι → ℝ) : ℝ :=
  (listSumBoundState (β := β) (fexp := fexp) (rnd := rnd)
    indices term termError (0, 0)).2

omit [ValidRndToNearest rnd] in
/-- The first component of `listSumBoundState` is the plain rounded fold: the budget changes
neither the values nor the order of the additions. -/
theorem NF.listSumBoundState_fst {ι : Type} (indices : List ι) (term : ι → R)
    (termError : ι → ℝ) (initial : R × ℝ) :
    (listSumBoundState (β := β) (fexp := fexp) (rnd := rnd) indices term termError initial).1 =
      indices.foldl (fun acc index => acc + term index) initial.1 := by
  induction indices generalizing initial with
  | nil => rfl
  | cons head tail ih => exact ih _

omit [ValidRndToNearest rnd] in
/-- The starting error passes through unchanged: the budget from `(acc, accError)` is `accError`
plus the budget from `(acc, 0)`. A start with a larger error, such as a conservative `ulp 0 / 2` for
an exact zero, gives the same bound raised by that error. -/
theorem NF.listSumBoundState_snd {ι : Type} (indices : List ι) (term : ι → R)
    (termError : ι → ℝ) (acc : R) (accError : ℝ) :
    (listSumBoundState (β := β) (fexp := fexp) (rnd := rnd) indices term termError
        (acc, accError)).2 =
      accError + (listSumBoundState (β := β) (fexp := fexp) (rnd := rnd) indices term termError
        (acc, 0)).2 := by
  induction indices generalizing acc accError with
  | nil => simp [listSumBoundState]
  | cons head tail ih =>
      simp only [listSumBoundState, List.foldl_cons] at ih ⊢
      rw [ih (acc + term head), ih (acc + term head)
        (accumulationError (β := β) (fexp := fexp) (rnd := rnd) acc (term head) 0 (termError head))]
      simp only [accumulationError]
      ring

/-- If the starting accumulator is within its error of `idealAcc` and each rounded term within
`termError` of its ideal value, the rounded fold over `indices` is within the budget of
`listSumBoundState` of the ideal fold in the same order. -/
theorem NF.approx_listSumBoundState {ι : Type} (indices : List ι)
    (ideal : ι → ℝ) (rounded : ι → R) (termError : ι → ℝ) :
    ∀ (idealAcc : ℝ) (state : R × ℝ),
      abs (NF.toReal state.1 - idealAcc) ≤ state.2 →
      (∀ index ∈ indices,
        abs (NF.toReal (rounded index) -
          ideal index) ≤ termError index) →
      abs
          (NF.toReal
              (indices.foldl (fun acc index => acc + rounded index) state.1) -
            indices.foldl (fun acc index => acc + ideal index) idealAcc) ≤
        (listSumBoundState (β := β) (fexp := fexp) (rnd := rnd)
          indices rounded termError state).2 := by
  intro idealAcc state hAcc hTerm
  induction indices generalizing idealAcc state with
  | nil => simpa [listSumBoundState] using hAcc
  | cons head tail ih =>
      have hHead := hTerm head (by simp)
      have hNext :
          abs
              (NF.toReal
                  (state.1 + rounded head) -
                (idealAcc + ideal head)) ≤
            accumulationError (β := β) (fexp := fexp) (rnd := rnd)
              state.1 (rounded head) state.2 (termError head) := by
        simpa [accumulationError, add_assoc, add_comm, add_left_comm] using
          (approx_add (β := β) (fexp := fexp) (rnd := rnd)
            (x := idealAcc) (y := ideal head) (xR := state.1) (yR := rounded head)
            (epsx := state.2) (epsy := termError head) hAcc hHead)
      simpa [listSumBoundState] using
        ih (idealAcc + ideal head)
          (state.1 + rounded head,
            accumulationError (β := β) (fexp := fexp) (rnd := rnd)
              state.1 (rounded head) state.2 (termError head))
          hNext (by
            intro index hIndex
            exact hTerm index (by simp [hIndex]))

/-- If each rounded term is within `termError` of its ideal value, the rounded left-to-right sum
from zero is within `listSumBound` of the ideal sum. -/
theorem NF.approx_fold {ι : Type} (indices : List ι)
    (ideal : ι → ℝ) (rounded : ι → R) (termError : ι → ℝ)
    (hTerm : ∀ index ∈ indices,
      abs (NF.toReal (rounded index) -
        ideal index) ≤ termError index) :
    abs
        (NF.toReal
            (indices.foldl (fun acc index => acc + rounded index) 0) -
          indices.foldl (fun acc index => acc + ideal index) 0) ≤
      listSumBound (β := β) (fexp := fexp) (rnd := rnd)
        indices rounded termError := by
  have hZero :
      |NF.toReal (0 : R) - 0| ≤ (0 : ℝ) := by
    simp [NF.toReal_zero (β := β) (fexp := fexp) (rnd := rnd)]
  simpa [listSumBound, listSumBoundState] using
    approx_listSumBoundState (β := β) (fexp := fexp) (rnd := rnd)
      indices ideal rounded termError 0 (0, 0) hZero hTerm

/-- Error budget for a rounded dot product, from an exact zero, whose two factors are approximated
pointwise. -/
def NF.productFoldError {ι : Type} (indices : List ι)
    (left right : ι → R) (leftError rightError : ι → ℝ) : ℝ :=
  listSumBound (β := β) (fexp := fexp) (rnd := rnd) indices
    (fun index => left index * right index)
    (fun index => productError (β := β) (fexp := fexp) (rnd := rnd)
      (left index) (right index) (leftError index) (rightError index))

/-- If both factors are approximated pointwise, the rounded dot product summed in index order is
within `productFoldError` of the ideal one. -/
theorem NF.approx_product_fold {ι : Type} (indices : List ι)
    (leftIdeal rightIdeal : ι → ℝ) (leftRounded rightRounded : ι → R)
    (leftError rightError : ι → ℝ)
    (hLeft : ∀ index ∈ indices,
      abs (NF.toReal (leftRounded index) -
        leftIdeal index) ≤ leftError index)
    (hRight : ∀ index ∈ indices,
      abs (NF.toReal (rightRounded index) -
        rightIdeal index) ≤ rightError index) :
    abs
        (NF.toReal
            (indices.foldl
              (fun acc index => acc + leftRounded index * rightRounded index) 0) -
          indices.foldl
            (fun acc index => acc + leftIdeal index * rightIdeal index) 0) ≤
      productFoldError (β := β) (fexp := fexp) (rnd := rnd)
        indices leftRounded rightRounded leftError rightError := by
  apply approx_fold (β := β) (fexp := fexp) (rnd := rnd)
  intro index hIndex
  simpa [productError] using
    (approx_mul (β := β) (fexp := fexp) (rnd := rnd)
      (x := leftIdeal index) (y := rightIdeal index)
      (xR := leftRounded index) (yR := rightRounded index)
      (epsx := leftError index) (epsy := rightError index)
      (hLeft index hIndex) (hRight index hIndex))

/-- Absolute-error budget for `Tensor.sum` of a tensor whose entries are within `epsElem`: the
`listSumBound` of its entries in row-major order, from an exact zero, as `Tensor.sum` adds them. -/
def NF.sumBound {s : Shape} (epsElem : ℝ) (tR : Tensor R s) : ℝ :=
  listSumBound (β := β) (fexp := fexp) (rnd := rnd) (List.finRange (Shape.size s)) tR.getFlat
    (fun _ => epsElem)

/-- If the inputs are elementwise within `eps`, the rounded and real sums differ by at most
`sumBound eps xR`. -/
theorem ApproxTensor.sum {s : Shape} :
    ∀ {xS : Tensor ℝ s} {xR : Tensor R s} {eps : ℝ},
      ApproxTensor (α := R) (toSpec := NF.toReal) xS xR eps →
        ApproxTensor (α := R) (toSpec := NF.toReal)
          (Tensor.scalar (Tensor.sum (α := ℝ) (s := s) xS))
          (Tensor.scalar (Tensor.sum (α := R) (s := s) xR))
          (NF.sumBound (β := β) (fexp := fexp) (rnd := rnd) (s := s) eps xR) := by
  intro xS xR eps hx
  refine (approxTensor_scalar_iff (α := R) (toSpec := NF.toReal)).2 ?_
  rw [Tensor.sum_eq_foldl, Tensor.sum_eq_foldl, Tensor.foldl_eq_fin_foldl,
    Tensor.foldl_eq_fin_foldl, Fin.foldl_eq_foldl_finRange, Fin.foldl_eq_foldl_finRange]
  exact NF.approx_fold (β := β) (fexp := fexp) (rnd := rnd) _ xS.getFlat xR.getFlat _
    fun index _ => by
      simpa only [Tensor.getFlat_eq_get] using
        ApproxTensor.abs_sub_le hx (Shape.Coord.unlinearize index)

end

end TorchLean

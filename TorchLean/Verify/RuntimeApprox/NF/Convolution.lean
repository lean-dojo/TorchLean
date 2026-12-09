/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Window
public import TorchLean.Verify.RuntimeApprox.NF.Sum

/-!
# Rounded Convolution

Error bounds for `Tensor.conv` and its gradients `Tensor.convBackwardWeight` and
`Tensor.convBackwardInput`, on any layout, spatial rank, stride, padding, dilation and grouping.
Each bound follows the left fold that defines its entry, over its kernel taps, as an instance of
the rounded sums of `NF/Sum.lean` (`NF.listSumBound`, `NF.productFoldError`), and rounds products
and sums separately, so rounded addition is never reassociated. The bias gradient of `Op.conv` is a
sum `Tensor.reduce .sum`, bounded by `NF.approx_reduce_sum` of `NF/ReductionOps.lean`. LibTorch's
convolution kernels are outside the statements, and a replacement implementation must keep the
fold order.
-/

@[expose] public section

namespace TorchLean.NF

open Tensor
open FloatLib FloatLib.Numerics FloatLib.Floats.Formats
open Flocq

noncomputable section

variable {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
variable {rnd : ℝ → ℤ} [ValidRndToNearest rnd]

local notation "R" => NF β fexp rnd

/-! ## Reads -/

/-- The input entry `convInput` reads under a window cell is within the input's error: it is the
input entry itself, or zero on both sides at a padding or input-dilation hole. -/
theorem approx_convInput {s t : Shape} {r : Nat} {ideal : Tensor ℝ s} {rounded : Tensor R s}
    {error : ℝ} (h : ApproxTensor (toSpec := NF.toReal) ideal rounded error)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord)
    (k : (t.convWindow dims).Coord) :
    |NF.toReal (convInput rounded dims stride padLow padHigh inputDilation dilation groups
        batchGroups o k) -
      convInput ideal dims stride padLow padHigh inputDilation dilation groups batchGroups o k| ≤
      error := by
  unfold convInput convSource
  split_ifs
  · exact h.abs_sub_le _
  · simpa [toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using ApproxTensor.eps_nonneg h

/-- `getPositionsOrZero` is within the tensor's error at every index, including out-of-range
indices where both sides read zero. -/
theorem approx_getPositionsOrZero {s : Shape} {ideal : Tensor ℝ s} {rounded : Tensor R s}
    {error : ℝ} (h : ApproxTensor (toSpec := NF.toReal) ideal rounded error) {n : Nat}
    (e : Fin n ≃ Fin s.rank) (index : Fin n → Nat) :
    |NF.toReal (getPositionsOrZero rounded e index) - getPositionsOrZero ideal e index| ≤
      error := by
  unfold getPositionsOrZero Shape.Coord.ofIndices?
  split_ifs
  · exact h.abs_sub_le _
  · simpa [toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using ApproxTensor.eps_nonneg h

/-- `Tensor.getAtOrZero` preserves a uniform tensor approximation at every index, including
out-of-range indices where both sides read zero. -/
theorem approx_getAtOrZero {shape : Shape} {ideal : Tensor ℝ shape}
    {rounded : Tensor R shape} {error : ℝ}
    (h : ApproxTensor
      (toSpec := NF.toReal) ideal rounded error)
    (index : List Nat) :
    abs (NF.toReal
        (getAtOrZero rounded index) - getAtOrZero ideal index) ≤ error := by
  induction shape generalizing index with
  | scalar =>
      cases index with
      | nil =>
          rw [← Tensor.scalar_item ideal, ← Tensor.scalar_item rounded] at h
          simpa [getAtOrZero] using (approxTensor_scalar_iff.mp h)
      | cons _ _ =>
          simpa [getAtOrZero,
            toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using
              ApproxTensor.eps_nonneg h
  | dim n shape ih =>
      cases index with
      | nil =>
          simpa [getAtOrZero,
            toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using
              ApproxTensor.eps_nonneg h
      | cons i tail =>
          by_cases hi : i < n
          · simpa [getAtOrZero, hi] using
              ih (ApproxTensor.unstack h ⟨i, hi⟩) tail
          · simpa [getAtOrZero, hi,
              toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using
                ApproxTensor.eps_nonneg h

/-! ## Convolution -/

/-- Error budget for one entry of `Tensor.conv`: the rounded fold over the kernel's input features
and window of the input entry under each cell times the kernel entry. -/
def convPointError {s t : Shape} {r : Nat} (x : Tensor R s) (w : Tensor R t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (inputError kernelError : ℝ)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) : ℝ :=
  productFoldError (β := β) (fexp := fexp) (rnd := rnd)
    (List.finRange (Shape.size (t.convWindow dims)))
    (fun i => convInput x dims stride padLow padHigh inputDilation dilation groups batchGroups o
      (Shape.Coord.unlinearize i))
    (fun i => w (dims.kernelCoord (dims.outFeature o) (Shape.Coord.unlinearize i)))
    (fun _ => inputError) (fun _ => kernelError)

/-- An entry of the rounded convolution is within `convPointError` of the ideal one, when the
input is within `inputError` and the kernel within `kernelError`. -/
theorem approx_conv {s t : Shape} {r : Nat} {xI : Tensor ℝ s} {xR : Tensor R s}
    {wI : Tensor ℝ t} {wR : Tensor R t} {inputError kernelError : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR inputError)
    (hw : ApproxTensor (toSpec := NF.toReal) wI wR kernelError)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    |NF.toReal ((conv xR wR dims stride padLow padHigh inputDilation dilation groups
        batchGroups valid) o) -
      (conv xI wI dims stride padLow padHigh inputDilation dilation groups batchGroups valid) o| ≤
      convPointError (β := β) (fexp := fexp) (rnd := rnd) xR wR dims stride padLow padHigh
        inputDilation dilation groups batchGroups inputError kernelError o := by
  rw [conv_apply, conv_apply]
  exact approx_product_fold (β := β) (fexp := fexp) (rnd := rnd) _ _ _ _ _ _ _
    (fun _ _ => approx_convInput (β := β) (fexp := fexp) (rnd := rnd) hx dims stride padLow
      padHigh inputDilation dilation groups batchGroups o _)
    (fun _ _ => hw.abs_sub_le _)

/-- Adding a bias broadcast over the output, the forward value of `Op.conv`, costs one more rounded
addition per entry. -/
theorem approx_conv_add_broadcast {s t u : Shape} {r : Nat} {xI : Tensor ℝ s} {xR : Tensor R s}
    {wI : Tensor ℝ t} {wR : Tensor R t} {bI : Tensor ℝ u} {bR : Tensor R u}
    {inputError kernelError biasError : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR inputError)
    (hw : ApproxTensor (toSpec := NF.toReal) wI wR kernelError)
    (hb : ApproxTensor (toSpec := NF.toReal) bI bR biasError)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    (bdims : Fin u.rank →
      Fin (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).rank)
    (hbdims : Shape.BroadcastDims u (s.conv t dims stride padLow padHigh inputDilation dilation
      batchGroups) bdims)
    (o : (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups).Coord) :
    |NF.toReal ((conv xR wR dims stride padLow padHigh inputDilation dilation groups batchGroups
          valid + Tensor.broadcast bR _ bdims hbdims) o) -
      (conv xI wI dims stride padLow padHigh inputDilation dilation groups batchGroups valid +
          Tensor.broadcast bI _ bdims hbdims) o| ≤
      accumulationError (β := β) (fexp := fexp) (rnd := rnd)
        ((conv xR wR dims stride padLow padHigh inputDilation dilation groups batchGroups valid) o)
        (Tensor.broadcast bR _ bdims hbdims o)
        (convPointError (β := β) (fexp := fexp) (rnd := rnd) xR wR dims stride padLow padHigh
          inputDilation dilation groups batchGroups inputError kernelError o)
        biasError := by
  rw [Tensor.add_apply, Tensor.add_apply]
  exact approx_add (β := β) (fexp := fexp) (rnd := rnd)
    (approx_conv (β := β) (fexp := fexp) (rnd := rnd) hx hw dims stride padLow padHigh
      inputDilation dilation groups batchGroups valid o)
    (by simpa only [Tensor.broadcast_apply] using hb.abs_sub_le _)

/-! ## Gradients -/

/-- Error budget for one entry of `Tensor.convBackwardWeight`: the rounded fold over the batch and
output positions of the input entry the kernel cell reads there times the cotangent entry. -/
def convBackwardWeightPointError {s t : Shape} {r : Nat} (x : Tensor R s)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (dy : Tensor R (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (inputError cotangentError : ℝ) (c : t.Coord) : ℝ :=
  productFoldError (β := β) (fexp := fexp) (rnd := rnd)
    (List.finRange (Shape.size (s.convBackwardWeightWindow t dims stride padLow padHigh
      inputDilation dilation batchGroups)))
    (fun i =>
      if dims.backwardWeightAligned stride padLow padHigh inputDilation dilation batchGroups c
          (Shape.Coord.unlinearize i) then
        getPositionsOrZero x dims.input
          (dims.backwardWeightInputIndex stride padLow padHigh inputDilation dilation groups
            batchGroups c (Shape.Coord.unlinearize i))
      else 0)
    (fun i => getPositionsOrZero dy
      (dims.output stride padLow padHigh inputDilation dilation batchGroups)
      (dims.backwardWeightOutputIndex stride padLow padHigh inputDilation dilation batchGroups c
        (Shape.Coord.unlinearize i)))
    (fun _ => inputError) (fun _ => cotangentError)

/-- An entry of the rounded kernel gradient is within `convBackwardWeightPointError` of the ideal
one, when the input is within `inputError` and the cotangent within `cotangentError`. -/
theorem approx_convBackwardWeight {s t : Shape} {r : Nat} {xI : Tensor ℝ s} {xR : Tensor R s}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    {dyI : Tensor ℝ (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)}
    {dyR : Tensor R (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)}
    {inputError cotangentError : ℝ}
    (hx : ApproxTensor (toSpec := NF.toReal) xI xR inputError)
    (hdy : ApproxTensor (toSpec := NF.toReal) dyI dyR cotangentError) (c : t.Coord) :
    |NF.toReal (convBackwardWeight xR dims stride padLow padHigh inputDilation dilation groups
        batchGroups valid dyR c) -
      convBackwardWeight xI dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid dyI c| ≤
      convBackwardWeightPointError (β := β) (fexp := fexp) (rnd := rnd) xR dims stride padLow
        padHigh inputDilation dilation groups batchGroups dyR inputError cotangentError c := by
  rw [convBackwardWeight_apply, convBackwardWeight_apply]
  refine approx_product_fold (β := β) (fexp := fexp) (rnd := rnd) _ _ _ _ _ _ _
    (fun _ _ => ?_)
    (fun _ _ => approx_getPositionsOrZero (β := β) (fexp := fexp) (rnd := rnd) hdy _ _)
  split_ifs
  · exact approx_getPositionsOrZero (β := β) (fexp := fexp) (rnd := rnd) hx _ _
  · simpa [toReal_zero (β := β) (fexp := fexp) (rnd := rnd)] using ApproxTensor.eps_nonneg hx

/-- Error budget for one entry of `Tensor.convBackwardInput`: the rounded fold over the group's
output features and the window of the cotangent entry times the kernel entry at each cell that
lands on an output position, and of an exact zero at every other cell. -/
def convBackwardInputPointError {s t : Shape} {r : Nat} (w : Tensor R t)
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat)
    (dy : Tensor R (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups))
    (kernelError cotangentError : ℝ) (c : s.Coord) : ℝ :=
  listSumBound (β := β) (fexp := fexp) (rnd := rnd)
    (List.finRange (Shape.size (t.convBackwardInputWindow dims groups)))
    (fun i =>
      if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
          (Shape.Coord.unlinearize i) then
        getPositionsOrZero dy (dims.output stride padLow padHigh inputDilation dilation batchGroups)
            (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups
              c (Shape.Coord.unlinearize i)) *
          getPositionsOrZero w dims.kernel
            (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i))
      else 0)
    (fun i =>
      if dims.isBackwardInputAligned stride padLow inputDilation dilation groups batchGroups c
          (Shape.Coord.unlinearize i) then
        productError (β := β) (fexp := fexp) (rnd := rnd)
          (getPositionsOrZero dy
            (dims.output stride padLow padHigh inputDilation dilation batchGroups)
            (dims.backwardInputOutputIndex stride padLow inputDilation dilation groups batchGroups
              c (Shape.Coord.unlinearize i)))
          (getPositionsOrZero w dims.kernel
            (dims.backwardInputKernelIndex groups c (Shape.Coord.unlinearize i)))
          cotangentError kernelError
      else 0)

/-- A fold that adds `f i` where `p i` holds and `z` elsewhere adds the conditional term. -/
private theorem foldl_ite_add {γ ι : Type} [Add γ] (l : List ι) (p : ι → Prop) [DecidablePred p]
    (f : ι → γ) (z init : γ) :
    l.foldl (fun acc i => if p i then acc + f i else acc + z) init =
      l.foldl (fun acc i => acc + if p i then f i else z) init := by
  congr 1
  funext acc i
  split_ifs <;> rfl

/-- An entry of the rounded input gradient is within `convBackwardInputPointError` of the ideal
one, when the kernel is within `kernelError` and the cotangent within `cotangentError`. -/
theorem approx_convBackwardInput {s t : Shape} {r : Nat} {wI : Tensor ℝ t} {wR : Tensor R t}
    (dims : Shape.ConvDims s t r) (stride padLow padHigh inputDilation dilation : Fin r → Nat)
    (groups batchGroups : Nat) (valid : dims.Valid stride inputDilation dilation groups batchGroups)
    {dyI : Tensor ℝ (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)}
    {dyR : Tensor R (s.conv t dims stride padLow padHigh inputDilation dilation batchGroups)}
    {kernelError cotangentError : ℝ}
    (hw : ApproxTensor (toSpec := NF.toReal) wI wR kernelError)
    (hdy : ApproxTensor (toSpec := NF.toReal) dyI dyR cotangentError) (c : s.Coord) :
    |NF.toReal (convBackwardInput wR dims stride padLow padHigh inputDilation dilation groups
        batchGroups valid dyR c) -
      convBackwardInput wI dims stride padLow padHigh inputDilation dilation groups batchGroups
        valid dyI c| ≤
      convBackwardInputPointError (β := β) (fexp := fexp) (rnd := rnd) wR dims stride padLow
        padHigh inputDilation dilation groups batchGroups dyR kernelError cotangentError c := by
  rw [convBackwardInput_apply, convBackwardInput_apply, foldl_ite_add, foldl_ite_add]
  refine approx_fold (β := β) (fexp := fexp) (rnd := rnd) _ _ _ _ fun _ _ => ?_
  split_ifs
  · simpa [productError] using
      approx_mul (β := β) (fexp := fexp) (rnd := rnd)
        (approx_getPositionsOrZero (β := β) (fexp := fexp) (rnd := rnd) hdy _ _)
        (approx_getPositionsOrZero (β := β) (fexp := fexp) (rnd := rnd) hw _ _)
  · simp [toReal_zero (β := β) (fexp := fexp) (rnd := rnd)]

end
end TorchLean.NF

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Verify.RuntimeApprox.NF.Elementwise.Binary -- shake: keep
public import TorchLean.Verify.RuntimeApprox.NF.Elementwise.SafeDivSigmoid -- shake: keep
public import TorchLean.Verify.RuntimeApprox.NF.Elementwise.Unary -- shake: keep
public import TorchLean.Verify.RuntimeApprox.NF.Sum -- shake: keep

/-!
# NF Shape Operators

Approximation lemmas for zero filling and Boolean masking in the rounded-real NF model. Zero is
exact in every format, so a zero fill and the masked entries carry no error, and the kept entries
retain their budgets. Filling with any scalar and broadcasting hold for every runtime scalar
(`ApproxTensor.full`, `ApproxTensor.broadcast`).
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

/-- A tensor filled with runtime zero matches exact zero with error `0`, because zero is exactly
representable in every `NF` format. -/
theorem ApproxTensor.full_zero :
    ∀ {s : Shape},
      ApproxTensor (α := R) (toSpec := NF.toReal)
        (Tensor.full s (0 : ℝ)) (Tensor.full s (0 : R)) 0 := by
  intro s
  exact full (by simp)

/-- Keep a value where the mask allows it, otherwise zero. -/
private def NF.maskValue {α : Type} [Zero α] (value : α) (allowed : Bool) : α :=
  if allowed then value else 0

/-- Applying the same Boolean mask to exact and rounded tensors preserves the error budget.

Masking selects entries without arithmetic: allowed entries are unchanged and blocked entries are
exactly zero in both semantics, so no ULP term appears. A mask with a finite negative sentinel
needs its own bound.
-/
theorem ApproxTensor.applyBoolMask {s : Shape}
    {xS : Tensor ℝ s} {xR : Tensor R s} (mask : Tensor Bool s) {eps : ℝ}
    (hx : ApproxTensor (α := R)
      (toSpec := NF.toReal) xS xR eps) :
    ApproxTensor (α := R)
      (toSpec := NF.toReal)
      (Tensor.zipWith (fun x allowed => if allowed then x else 0) xS mask)
      (Tensor.zipWith (fun x allowed => if allowed then x else 0) xR mask) eps := by
  change ApproxTensor (α := R)
    (toSpec := NF.toReal)
    (Tensor.zipWith NF.maskValue xS mask) (Tensor.zipWith NF.maskValue xR mask) eps
  induction s with
  | scalar =>
      rw [← Tensor.scalar_item xS, ← Tensor.scalar_item xR] at hx
      rw [← Tensor.scalar_item xS, ← Tensor.scalar_item xR,
        ← Tensor.scalar_item mask]
      cases mask.item with
      | false =>
          apply (approxTensor_scalar_iff (α := R)
            (toSpec := NF.toReal)).2
          change (fun t => |t|) (NF.toReal (0 : R) - (0 : ℝ)) ≤ eps
          simpa using eps_nonneg hx
      | true =>
          simpa only [zipWith_scalar, NF.maskValue, ite_true] using hx
  | dim n inner ih =>
      have hε := eps_nonneg hx
      refine approxTensor_dim_of_forall
        (toSpec := NF.toReal)
        (xS := Tensor.zipWith NF.maskValue xS mask)
        (xR := Tensor.zipWith NF.maskValue xR mask)
        (eps := eps) hε ?_
      intro i
      have hlocal :=
        ih (mask.unstack i)
          (unstack (α := R)
            (toSpec := NF.toReal) hx i)
      rw [show
        (Tensor.zipWith NF.maskValue xS mask).unstack i =
          Tensor.zipWith NF.maskValue
            (xS.unstack i) (mask.unstack i) by
              exact (Tensor.zipWith_unstack
                NF.maskValue xS mask i).symm]
      rw [show
        (Tensor.zipWith NF.maskValue xR mask).unstack i =
          Tensor.zipWith NF.maskValue
            (xR.unstack i) (mask.unstack i) by
              exact (Tensor.zipWith_unstack
                NF.maskValue xR mask i).symm]
      exact hlocal

end
end TorchLean

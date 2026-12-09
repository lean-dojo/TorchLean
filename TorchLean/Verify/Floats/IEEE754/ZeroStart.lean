/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.ZeroStart
public import TorchLean.Verify.Floats.IEEE754

/-!
# Ordered sums from a zero start value in IEEE formats

`abs_fold_add_sub_sum_le` is `Tensor.ReduceOrder.abs_fold_sub_sum_le`
(`Tensor/Reduce/ZeroStart.lean`) in every format of FloatLib's configured binary family on an IEEE
descriptor: a finite ordered sum from a start value whose real value is zero, in any order, is
within `((1 + u) ^ d - 1) · ∑ |xᵢ|` of `∑ xᵢ`, where `d` is the depth of the order's tree. The
order need not cover its entries, so the start value may sit at several leaves, as in a kernel
whose lanes or blocks each start from zero.
The local error of IEEE addition is `Model.abs_toReal_add_sub_le_unitRoundoffAt`, with no absolute
term.

## Verifying a kernel

Write the kernel's tree as an order, with `ofTree` if no composition gives it, and the start value
at every leaf where a lane or a block starts from zero. Prove that the kernel computes the order's
fold from zero, and `abs_fold_add_sub_sum_le` bounds it by the depth of that tree, with no coverage
premise.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange
open Tensor (ReduceOrder)

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A finite ordered sum in an IEEE format from a start value whose real value is zero, in any
order, is within `((1 + u) ^ d - 1) · ∑ |xᵢ|` of the sum of the entries, `d` the depth of the
order's tree. -/
theorem abs_fold_add_sub_sum_le [cap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec cap Configured.Spec.add] (order : ReduceOrder) (n : Nat)
    {start : Value} (hstart : (toModel start).toReal = 0) (value : Fin n → Value)
    (hresult : isFinite (order.fold n (· + ·) start value) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (order.fold n (· + ·) start value)).toReal - ∑ i, (toModel (value i)).toReal| ≤
      ((1 + Model.unitRoundoffAt format) ^ (order.tree n).depth - 1) *
        ∑ i, |(toModel (value i)).toReal| := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have h := ReduceOrder.abs_fold_sub_sum_le order n (· + ·) start value
    (fun x => (toModel x).toReal) (isFinite · = true) hu le_rfl hstart
    (fun x y hxy => by
      obtain ⟨hx, hy⟩ := ExecFloat.Binary.isFinite_of_isFinite_add hxy hformat
      refine ⟨hx, hy, ?_⟩
      have hmodel : Model.isFinite (Model.add (toModel x) (toModel y)) = true := by
        unfold ExecFloat.Binary.isFinite at hxy
        rwa [ExecFloat.Binary.toModel_hAdd] at hxy
      rw [ExecFloat.Binary.toModel_hAdd, add_zero]
      exact (Model.abs_toReal_add_sub_le_unitRoundoffAt _ _ hformat hmodel).trans
        (mul_le_mul_of_nonneg_left (abs_add_le _ _) hu))
    hresult
  simpa only [mul_zero, add_zero] using h

end TorchLean.IEEE754

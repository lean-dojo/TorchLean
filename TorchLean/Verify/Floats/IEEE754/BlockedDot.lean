/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Reduce.FusedDot
public import TorchLean.Verify.Floats.IEEE754

/-!
# The rounding error of the blocked dot product with fused multiply-add

FloatLib's `BlockedDot.kernelEntry` with the fused multiply-add `ExecFloat.fma` and the addition
of a format of FloatLib's configured binary family, on an IEEE descriptor, is the entry of the
reproducible matrix product and convolution. `abs_kernelEntry_sub_le` bounds a finite entry over
`K` terms in blocks of width `w` against the exact dot product: with `s` the start value, or `0`
without one, `u = Model.unitRoundoffAt format`, `η = Model.underflowErrorAt format` and
`D = ⌈K / w⌉ + w`, the entry is within

  `((1 + u)^D - 1) · (|s| + Σ |aₖ| |bₖ|) + (K + ⌈K / w⌉) · (1 + u)^D · η`

of `s + Σ aₖ bₖ`. The premises are that the width `w` is positive, since at width `0` the entry
adds no term, and that the entry is finite: a finite fused multiply-add or sum has finite operands,
so every step of the entry is finite, and each step rounds once
(`Model.abs_roundAt_sub_le_unitRoundoffAt`). The term in `η` covers underflow in the steps.

It is `TorchLean.FusedDot.abs_kernelEntry_sub_le` at these operations. That module states the
bound over any carrier for any tree of fused multiply-adds and additions in which no node combines
two pairs still to be multiplied, and shows how to bound the order of another kernel in the same
way.

## Verifying a kernel

A kernel proved to compute `kernelEntry` at a configured IEEE format has the bound of
`abs_kernelEntry_sub_le`. A kernel that chains fused multiply-adds in another order writes its tree
and proves that it computes it, as the section of that name in `TorchLean.FusedDot` shows, and
applies `FusedDot.abs_eval_sub_le` with the local errors used here.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)
open FloatLib.Numerics.BlockedDot (blockCount kernelEntry)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange

variable {format : FloatFormat} {plan : Configured.StoragePlan format} {code : Type}
    [ExecFloat.ModelCodec plan (Model format) code]
    [ExecFloat.Backend.PolicyFor (Configured.Family format code plan)]

local notation "Value" => ExecFloat (Configured.Family format code plan)

/-- A finite blocked dot product with IEEE 754 fused multiply-add and addition in blocks of width
`w`, over `K` terms, is within
`((1 + u)^(⌈K / w⌉ + w) - 1) · (|s| + Σ |aₖ| |bₖ|) + (K + ⌈K / w⌉) · (1 + u)^(⌈K / w⌉ + w) · η`
of the exact `s + Σ aₖ bₖ`, `s` the start value or `0` without one,
`u = Model.unitRoundoffAt format` and `η = Model.underflowErrorAt format`. -/
theorem abs_kernelEntry_sub_le [fmaCap : ExecFloat.Fma (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec fmaCap Configured.Spec.fma]
    [addCap : ExecFloat.Add (Configured.Family format code plan)]
    [ExecFloat.Capability.HasSpec addCap Configured.Spec.add]
    (a b : ℕ → Value) {w : ℕ} (hw : 0 < w) (K : ℕ) (start : Option Value)
    (hresult : isFinite (kernelEntry ExecFloat.fma (· + ·) 0 a b w K start) = true)
    (hformat : format.isIEEE = true := by ieee_format) :
    |(toModel (kernelEntry ExecFloat.fma (· + ·) 0 a b w K start)).toReal -
        ((start.map fun s => (toModel s).toReal).getD 0 +
          ∑ k ∈ Finset.range K, (toModel (a k)).toReal * (toModel (b k)).toReal)| ≤
      ((1 + Model.unitRoundoffAt format) ^ (blockCount w K + w) - 1) *
          ((start.map fun s => |(toModel s).toReal|).getD 0 +
            ∑ k ∈ Finset.range K, |(toModel (a k)).toReal| * |(toModel (b k)).toReal|) +
        (K + blockCount w K) * (1 + Model.unitRoundoffAt format) ^ (blockCount w K + w) *
          Model.underflowErrorAt format := by
  have hu := (Model.unitRoundoffAt_pos format).le
  have hη := (Model.underflowErrorAt_pos format).le
  refine FusedDot.abs_kernelEntry_sub_le ExecFloat.fma (· + ·) 0 a b hw K start
    (fun x => (toModel x).toReal) (isFinite · = true) hu hη ?_ ?_ ExecFloat.Binary.toReal_zero
    hresult
  · intro x y z h
    obtain ⟨hx, hy, hz⟩ := isFinite_of_isFinite_fma h hformat
    refine ⟨hx, hy, hz, ?_⟩
    have hround : (toModel (ExecFloat.fma x y z)).toReal = Model.roundAt format
        ((toModel x).toReal * (toModel y).toReal + (toModel z).toReal) :=
      ExecFloat.Binary.toReal_fma_eq_roundAt h hformat
    rw [hround]
    exact (Model.abs_roundAt_sub_le_unitRoundoffAt format _).trans
      (add_le_add (mul_le_mul_of_nonneg_left (abs_add_le _ _) hu) le_rfl)
  · intro x y h
    obtain ⟨hx, hy⟩ := ExecFloat.Binary.isFinite_of_isFinite_add h hformat
    refine ⟨hx, hy, ?_⟩
    have hmodel : Model.isFinite (Model.add (toModel x) (toModel y)) = true := by
      unfold ExecFloat.Binary.isFinite at h
      rwa [ExecFloat.Binary.toModel_hAdd] at h
    rw [ExecFloat.Binary.toModel_hAdd]
    exact (Model.abs_toReal_add_sub_le_unitRoundoffAt _ _ hformat hmodel).trans
      (le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left (abs_add_le _ _) hu) hη)

end TorchLean.IEEE754

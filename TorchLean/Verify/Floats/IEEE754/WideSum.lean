/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Floats.Formats.BinaryInterchange.Conversion.Cast.Exact
public import TorchLean.Tensor.Reduce.WideSum
public import TorchLean.Verify.Floats.IEEE754

/-!
# Dot products accumulated in a wider IEEE format

A dot product of `n` terms whose products are rounded in a configured IEEE format `narrow`,
converted to a configured IEEE format `wide` that holds every finite value of `narrow`
(`FloatFormat.Extends`, decided by `decide` for two given formats), summed there from zero in any
order and converted back to `narrow` once. `abs_fold_wide_sub_le` bounds it against the exact dot
product: with `u` and `v` the unit roundoffs of `narrow` and `wide`, `η` the underflow error of
`narrow` and `d` the depth of the order's tree, a finite result is within

  `((1 + u)^2 (1 + v)^d - 1) · Σ |aᵢ · bᵢ| + (n (1 + u) (1 + v)^d + 1) · η`

of `Σ aᵢ · bᵢ`. IEEE addition rounds without an absolute error, so the wide format enters only
through `(1 + v)^d`, and the order need not cover the terms: its tree may have the zero at several
leaves, as a kernel whose lanes each start from zero does. The conversions are any functions whose
models are FloatLib's `Model.cast` to nearest, so the bound applies to every implementation of
them.

It is `WideSum.abs_fold_sub_le` with FloatLib's local errors: the rounding of a finite product and
of a finite conversion down (`Model.abs_roundAt_sub_le_unitRoundoffAt`), the exact conversion up
(`Model.cast_exact_of_extends`) and the relative error of a finite sum
(`Model.abs_toReal_add_sub_le_unitRoundoffAt`).

## Verifying a kernel

Write the order in which the kernel adds the widened products as a `ReduceOrder`, with `ofTree` if
no composition gives it and the start value at every leaf where a lane or a block starts from zero.
State the kernel's conversions as `up` and `down` with their equations to `Model.cast` (`hup`,
`hdown`), prove that the kernel computes `down` of the order's fold from zero of `up (a i * b i)`,
and `abs_fold_wide_sub_le` bounds its finite results at the depth of the order's tree.
-/

@[expose] public section

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.ExecFloat.Binary (isFinite toModel)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

namespace TorchLean.IEEE754

open FloatLib.Floats.Formats.BinaryInterchange
open Tensor (ReduceOrder)

variable {narrow wide : FloatFormat} {narrowPlan : Configured.StoragePlan narrow}
    {widePlan : Configured.StoragePlan wide} {narrowCode wideCode : Type}
    [ExecFloat.ModelCodec narrowPlan (Model narrow) narrowCode]
    [ExecFloat.ModelCodec widePlan (Model wide) wideCode]
    [ExecFloat.Backend.PolicyFor (Configured.Family narrow narrowCode narrowPlan)]
    [ExecFloat.Backend.PolicyFor (Configured.Family wide wideCode widePlan)]

local notation "Narrow" => ExecFloat (Configured.Family narrow narrowCode narrowPlan)
local notation "Wide" => ExecFloat (Configured.Family wide wideCode widePlan)

/-- A dot product with products rounded in the IEEE format `narrow`, converted up by `up` to the
IEEE format `wide` that extends it, summed there from zero in any order and converted back by
`down`, is within
`((1 + u)^2 (1 + v)^d - 1) · Σ |aᵢ · bᵢ| + (n (1 + u) (1 + v)^d + 1) · η` of the exact dot
product when it is finite, `u` and `v` the unit roundoffs of the two formats, `η` the underflow
error of `narrow` and `d` the depth of the order's tree. -/
theorem abs_fold_wide_sub_le
    [mulCap : ExecFloat.Mul (Configured.Family narrow narrowCode narrowPlan)]
    [ExecFloat.Capability.HasSpec mulCap Configured.Spec.mul]
    [addCap : ExecFloat.Add (Configured.Family wide wideCode widePlan)]
    [ExecFloat.Capability.HasSpec addCap Configured.Spec.add]
    (up : Narrow → Wide) (down : Wide → Narrow)
    (hup : ∀ x, toModel (up x) = Model.cast narrow wide (toModel x))
    (hdown : ∀ x, toModel (down x) = Model.cast wide narrow (toModel x))
    (hext : narrow.Extends wide) {order : ReduceOrder} {n : ℕ} (a b : Fin n → Narrow)
    (hresult : isFinite (down (order.fold n (· + ·) 0 fun i => up (a i * b i))) = true)
    (hnarrow : narrow.isIEEE = true := by ieee_format)
    (hwide : wide.isIEEE = true := by ieee_format) :
    |(toModel (down (order.fold n (· + ·) 0 fun i => up (a i * b i)))).toReal -
        ∑ i, (toModel (a i)).toReal * (toModel (b i)).toReal| ≤
      ((1 + Model.unitRoundoffAt narrow) ^ 2 *
            (1 + Model.unitRoundoffAt wide) ^ (order.tree n).depth - 1) *
          ∑ i, |(toModel (a i)).toReal * (toModel (b i)).toReal| +
        (n * (1 + Model.unitRoundoffAt narrow) *
            (1 + Model.unitRoundoffAt wide) ^ (order.tree n).depth + 1) *
          Model.underflowErrorAt narrow := by
  have hu := (Model.unitRoundoffAt_pos narrow).le
  have hv := (Model.unitRoundoffAt_pos wide).le
  have h := WideSum.abs_fold_sub_le (· * ·) up (· + ·) down 0 (fun x => (toModel x).toReal)
    (fun x => (toModel x).toReal) (isFinite · = true) (isFinite · = true) hu hv le_rfl
    (fun x y hxy => by
      have hround : (toModel (x * y)).toReal = Model.roundAt narrow
          ((toModel x).toReal * (toModel y).toReal) :=
        ExecFloat.Binary.toReal_mul_eq_roundAt hxy hnarrow
      rw [hround]
      exact Model.abs_roundAt_sub_le_unitRoundoffAt narrow _)
    (fun x hx => by
      have hcast : Model.isFinite (Model.cast narrow wide (toModel x)) = true := by
        unfold ExecFloat.Binary.isFinite at hx
        rwa [hup] at hx
      have hfin := Model.isFinite_of_isFinite_cast hwide hcast
      exact ⟨hfin, by rw [hup]; exact Model.cast_exact_of_extends hext hwide .nearest hfin⟩)
    (fun x y hxy => by
      obtain ⟨hx, hy⟩ := ExecFloat.Binary.isFinite_of_isFinite_add hxy hwide
      refine ⟨hx, hy, ?_⟩
      have hmodel : Model.isFinite (Model.add (toModel x) (toModel y)) = true := by
        unfold ExecFloat.Binary.isFinite at hxy
        rwa [ExecFloat.Binary.toModel_hAdd] at hxy
      rw [ExecFloat.Binary.toModel_hAdd, add_zero]
      exact (Model.abs_toReal_add_sub_le_unitRoundoffAt _ _ hwide hmodel).trans
        (mul_le_mul_of_nonneg_left (abs_add_le _ _) hv))
    (fun x hx => by
      have hcast : Model.isFinite (Model.cast wide narrow (toModel x)) = true := by
        unfold ExecFloat.Binary.isFinite at hx
        rwa [hdown] at hx
      refine ⟨Model.isFinite_of_isFinite_cast hnarrow hcast, ?_⟩
      rw [hdown, Model.cast_eq_roundAt hnarrow _ hcast]
      exact Model.abs_roundAt_sub_le_unitRoundoffAt narrow _)
    ExecFloat.Binary.toReal_zero a b hresult
  simpa only [mul_zero, add_zero] using h

end TorchLean.IEEE754

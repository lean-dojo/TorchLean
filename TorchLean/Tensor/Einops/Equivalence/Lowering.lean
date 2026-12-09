/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Equivalence.Semantics

/-!
# Lowered rearrangement equivalence

Compiler-level congruence theorems connect checked row-major index
certificates to primitive tensor programs.
-/

@[expose] public section

namespace TorchLean.Einops

universe u

open Tensor

namespace Lowering

open Shape (Coord)
open Shape.Coord (linearize_cast_val linearize_cast)

/--
A checked rearrangement takes its value at an output coordinate from any input coordinate whose
flat index is the one `Einops.Rearrangement.linearIndex` computes from the output's flat index.

The pointwise form avoids unfolding grouped coordinate equivalences in downstream correspondence
theorems and applies to arbitrary ranks, grouping, ungrouping, ellipses, and symbolic axis
lengths.
-/
theorem rearrange_apply_of_linearIndex
    {α : Type*} [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape)
    (inputCoordinate : Coord checked.plan.normalized.inputShape)
    (hLinearIndex :
      Rearrangement.linearIndex checked.plan.axisLength
          checked.plan.normalized.inputAxes
          checked.plan.normalized.outputAxes
          (Coord.linearize outputCoordinate).val =
        (Coord.linearize inputCoordinate).val) :
    rearrange checked inputTensor outputCoordinate =
      inputTensor inputCoordinate := by
  rw [rearrange_eq_denoteRearrange, Semantics.denoteRearrange_apply]
  congr 1
  apply Coord.linearize_injective
  apply Fin.ext
  calc
    (Coord.linearize
        (checked.rearrangeEquiv outputCoordinate)).val =
        Rearrangement.linearIndex checked.plan.axisLength
          checked.plan.normalized.inputAxes
          checked.plan.normalized.outputAxes
          (Coord.linearize outputCoordinate).val := by
      simpa only [Coord.unlinearize_linearize] using
        checked.rearrangeEquiv_linearize
          (Coord.linearize outputCoordinate)
    _ = (Coord.linearize inputCoordinate).val := hLinearIndex

/--
Equivalent checked rearrangements compile to equal primitive tensor programs. Proof automation
uses this compiler-level congruence for patterns that are spelled differently but extensionally
equal.
-/
theorem rearrange_congr
    {α : Type u} [Storage α]
    (first second : Transform .rearrange)
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape)
    (hEquivalent :
      first.Equivalent second
        hInputShape hOutputShape)
    (inputTensor : first.InputTensor α) :
    rearrange first inputTensor =
      cast (congrArg (fun shape => Tensor α shape) hOutputShape.symm)
        (rearrange second
          (cast (congrArg (fun shape => Tensor α shape) hInputShape)
            inputTensor)) := by
  rw [rearrange_eq_denoteRearrange, rearrange_eq_denoteRearrange]
  exact Semantics.denoteRearrange_congr first second
    hInputShape hOutputShape hEquivalent inputTensor

/--
Two checked rearrangements compile to the same tensor program when their
compact row-major index maps agree.

Unlike enumerating all concrete coordinates, the premise is a single
arithmetic formula over an arbitrary output index. The `einops` tactic proves such equalities
through `Tensor.pull_eq_of_linearIndex_eq`, which also covers fused chains.
-/
theorem rearrange_eq_of_linearIndex
    {α : Type*} [Storage α]
    (first second : Transform .rearrange)
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape :
      first.plan.outputShape = second.plan.outputShape)
    (hLinearIndex :
      ∀ outputIndex : Fin (Shape.size first.plan.outputShape),
        Rearrangement.linearIndex first.plan.axisLength
            first.plan.normalized.inputAxes
            first.plan.normalized.outputAxes outputIndex.val =
          Rearrangement.linearIndex second.plan.axisLength
            second.plan.normalized.inputAxes
            second.plan.normalized.outputAxes
            (finCongr (congrArg Shape.size hOutputShape)
              outputIndex).val)
    (inputTensor : first.InputTensor α) :
    rearrange first inputTensor =
      cast (congrArg (fun shape => Tensor α shape) hOutputShape.symm)
        (rearrange second
          (cast (congrArg (fun shape => Tensor α shape) hInputShape)
            inputTensor)) := by
  apply rearrange_congr first second
    hInputShape hOutputShape
  intro outputCoordinate
  apply Coord.linearize_injective
  apply Fin.ext
  rw [linearize_cast_val hInputShape]
  rw [← Coord.unlinearize_linearize
    (cast (congrArg Coord hOutputShape) outputCoordinate)]
  rw [← Coord.unlinearize_linearize outputCoordinate]
  rw [Transform.rearrangeEquiv_linearize,
    Transform.rearrangeEquiv_linearize]
  rw [linearize_cast hOutputShape, Coord.linearize_unlinearize]
  exact hLinearIndex (Coord.linearize outputCoordinate)

/--
Two successive checked rearrangements equal one direct rearrangement when the
composite of their compact row-major index maps equals the direct map.

All three plans and all physical-shape transports are arbitrary. The theorem
therefore covers transpositions, grouping and ungrouping, ellipses, and their
compositions without introducing a separate representation of composed
plans.
-/
theorem rearrange_comp_of_linearIndex
    {α : Type*} [Storage α]
    (first second direct : Transform .rearrange)
    (hMiddleShape :
      first.plan.outputShape =
        second.plan.normalized.inputShape)
    (hInputShape :
      first.plan.normalized.inputShape =
        direct.plan.normalized.inputShape)
    (hOutputShape :
      second.plan.outputShape = direct.plan.outputShape)
    (hLinearIndex :
      ∀ outputIndex : Fin (Shape.size second.plan.outputShape),
        Rearrangement.linearIndex first.plan.axisLength
            first.plan.normalized.inputAxes
            first.plan.normalized.outputAxes
            (Rearrangement.linearIndex second.plan.axisLength
              second.plan.normalized.inputAxes
              second.plan.normalized.outputAxes outputIndex.val) =
          Rearrangement.linearIndex direct.plan.axisLength
            direct.plan.normalized.inputAxes
            direct.plan.normalized.outputAxes
            (finCongr (congrArg Shape.size hOutputShape)
              outputIndex).val)
    (inputTensor : first.InputTensor α) :
    rearrange second
        (cast (congrArg (fun shape => Tensor α shape) hMiddleShape)
          (rearrange first inputTensor)) =
      cast (congrArg (fun shape => Tensor α shape) hOutputShape.symm)
        (rearrange direct
          (cast (congrArg (fun shape => Tensor α shape) hInputShape)
            inputTensor)) := by
  rw [rearrange_eq_denoteRearrange, rearrange_eq_denoteRearrange,
    rearrange_eq_denoteRearrange]
  rw [Semantics.denoteRearrange_comp first second
    hMiddleShape inputTensor]
  rw [cast_eq_reindex hInputShape inputTensor]
  rw [cast_eq_reindex hOutputShape.symm]
  ext outputCoordinate
  simp only [Semantics.denoteRearrange, Tensor.reindex_apply]
  apply congrArg inputTensor
  apply Coord.linearize_injective
  apply Fin.ext
  rw [Equiv.cast_apply (congrArg Coord hInputShape.symm), linearize_cast_val hInputShape]
  rw [← Coord.unlinearize_linearize
    (Equiv.cast (congrArg Coord hOutputShape) outputCoordinate)]
  rw [← Coord.unlinearize_linearize outputCoordinate]
  rw [Transform.rearrangeEquiv_linearize]
  rw [Equiv.cast_apply (congrArg Coord hOutputShape), linearize_cast hOutputShape,
    Coord.linearize_unlinearize]
  rw [Coord.unlinearize_linearize]
  simp only [Equiv.trans_apply]
  rw [← Coord.unlinearize_linearize
    (Equiv.cast (congrArg Coord hMiddleShape.symm)
      (second.rearrangeEquiv outputCoordinate))]
  rw [Transform.rearrangeEquiv_linearize]
  rw [Equiv.cast_apply (congrArg Coord hMiddleShape.symm),
    linearize_cast_val hMiddleShape]
  rw [← Coord.unlinearize_linearize outputCoordinate]
  rw [Transform.rearrangeEquiv_linearize]
  simpa only [Coord.linearize_unlinearize] using
    hLinearIndex (Coord.linearize outputCoordinate)

end Lowering

end TorchLean.Einops

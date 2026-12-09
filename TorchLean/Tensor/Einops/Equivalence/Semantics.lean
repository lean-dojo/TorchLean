/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Equivalence.Plan

/-!
# Semantic rearrangement equivalence

Coordinate-equivalent checked rearrangements have equal tensor denotations.
The converse is witnessed by natural-number coordinate tensors.
-/

@[expose] public section

namespace TorchLean.Einops

universe u

open Tensor

section

open Semantics (denoteRearrange)
open Shape (Coord)

/--
Equivalent rearrange coordinate maps produce equal tensors over every scalar
type. The casts only transport tensors across the supplied physical-shape
equalities.
-/
theorem Semantics.denoteRearrange_congr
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
    denoteRearrange first inputTensor =
      cast (congrArg (fun shape => Tensor α shape) hOutputShape.symm)
        (denoteRearrange second
          (cast (congrArg (fun shape => Tensor α shape) hInputShape)
            inputTensor)) := by
  rw [cast_eq_reindex hInputShape inputTensor]
  rw [cast_eq_reindex hOutputShape.symm]
  ext outputCoordinate
  simpa only [denoteRearrange, Tensor.reindex_apply, Equiv.cast_apply] using
    congrArg inputTensor (hEquivalent outputCoordinate)

/--
Natural-number coordinate tensors separate rearrange maps, so equality of the denotations on all
`Nat` tensors is sufficient for extensional pattern equivalence. By
`denoteRearrange_congr` it is also necessary.
-/
theorem Transform.equivalent_of_denoteRearrange
    (first second : Transform .rearrange)
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape)
    (hDenotations :
      ∀ inputTensor : first.InputTensor Nat,
        denoteRearrange first inputTensor =
          cast (congrArg (fun shape => Tensor Nat shape) hOutputShape.symm)
            (denoteRearrange second
              (cast (congrArg (fun shape => Tensor Nat shape) hInputShape)
                inputTensor))) :
    first.Equivalent second
      hInputShape hOutputShape := by
  intro outputCoordinate
  apply Coord.linearize_injective
  apply Fin.ext
  let coordinateTensor : first.InputTensor Nat :=
    Tensor.ofCoordFn fun inputCoordinate => (Coord.linearize inputCoordinate).val
  have hAtCoordinate :=
    congrArg (fun tensor => tensor outputCoordinate)
      (hDenotations coordinateTensor)
  rw [cast_eq_reindex hInputShape coordinateTensor] at hAtCoordinate
  rw [cast_eq_reindex hOutputShape.symm] at hAtCoordinate
  simpa only [denoteRearrange, Tensor.reindex_apply, coordinateTensor,
    Tensor.get_ofCoordFn, Equiv.cast_apply] using hAtCoordinate

/--
For fixed shapes, coordinate equivalence is exactly equality of rearrange
denotations on all natural-number tensors.
-/
theorem Transform.equivalent_iff_denoteRearrange
    {first second : Transform .rearrange}
    {hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape}
    {hOutputShape : first.plan.outputShape = second.plan.outputShape} :
    first.Equivalent second
        hInputShape hOutputShape ↔
      ∀ inputTensor : first.InputTensor Nat,
        denoteRearrange first inputTensor =
          cast (congrArg (fun shape => Tensor Nat shape) hOutputShape.symm)
            (denoteRearrange second
              (cast (congrArg (fun shape => Tensor Nat shape) hInputShape)
                inputTensor)) := by
  constructor
  · intro hEquivalent inputTensor
    exact Semantics.denoteRearrange_congr first second
      hInputShape hOutputShape hEquivalent inputTensor
  · exact equivalent_of_denoteRearrange first second
      hInputShape hOutputShape

/--
Applying a rearrangement after reindexing by its inverse coordinate map
recovers the output tensor. Together with `reindex_symm_denoteRearrange`, this
states both inverse laws at the semantic level.
-/
@[simp] theorem Semantics.denoteRearrange_reindex_symm
    {α : Type u} [Storage α]
    (checked : Transform .rearrange)
    (outputTensor : checked.OutputTensor α) :
    denoteRearrange checked
        (Tensor.reindex
          checked.rearrangeEquiv.symm outputTensor) =
      outputTensor :=
  Tensor.reindex_symm_reindex
    checked.rearrangeEquiv.symm outputTensor

/--
Two successive checked rearrangements equal one reindexing by the composite
coordinate equivalence. The statement casts across the middle shape because checked plans store
their physical shapes as fields, and the two middle shapes are equal only by hypothesis.
-/
theorem Semantics.denoteRearrange_comp
    {α : Type u} [Storage α]
    (first second : Transform .rearrange)
    (hMiddleShape :
      first.plan.outputShape = second.plan.normalized.inputShape)
    (inputTensor : first.InputTensor α) :
    denoteRearrange second
        (cast (congrArg (fun shape => Tensor α shape) hMiddleShape)
          (denoteRearrange first inputTensor)) =
      Tensor.reindex
        (second.rearrangeEquiv.trans <|
          (Equiv.cast (congrArg Coord hMiddleShape.symm)).trans <|
            first.rearrangeEquiv)
        inputTensor := by
  change
    Tensor.reindex second.rearrangeEquiv
        (cast (congrArg (fun shape => Tensor α shape) hMiddleShape)
          (Tensor.reindex
            first.rearrangeEquiv inputTensor)) =
      _
  rw [cast_eq_reindex hMiddleShape
    (Tensor.reindex
      first.rearrangeEquiv inputTensor)]
  rw [Tensor.reindex_trans first.rearrangeEquiv,
    Tensor.reindex_trans]

end

end TorchLean.Einops

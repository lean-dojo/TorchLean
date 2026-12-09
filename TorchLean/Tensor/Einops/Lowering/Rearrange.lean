/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Transform.RearrangeExpand -- shake: keep
public import TorchLean.Tensor.Einops.Semantics.Transform.Reduction -- shake: keep

/-!
# Primitive lowering for rearrange

A checked rearrange lowers to three tensor operations.

1. Reshape physical input groups into elementary input axes.
2. Reindex those axes into output order by `AxisTuple.coordinatePermutationEquiv`, the axis
   permutation through which einsum planning reorders contracted axes.
3. Reshape elementary output axes into physical output groups.

The definitions take their axes, lengths, and validity proofs from the `Transform`.
`rearrange_eq_denoteRearrange` proves that this three-stage tensor program equals the independent
coordinate denotation for every scalar type and every valid checked rearrange.
-/

@[expose] public section

namespace TorchLean.Einops

variable {kind : TransformKind}

universe u

namespace Transform

/-- A checked input shape has the same size as its elementary-axis shape. -/
theorem input_size_eq_elementary (checked : Einops.Transform kind) :
    Shape.size checked.plan.normalized.inputShape =
      Shape.size
        (checked.plan.normalized.inputAxes.map checked.plan.axisLength) :=
  AxisTuple.size_eq_of_groupedShape_eq checked.plan.axisLength
    checked.plan.normalized.inputGroups checked.valid.inferredInput_eq

/-- A checked output shape has the same size as its elementary-axis shape. -/
theorem elementary_output_size_eq (checked : Einops.Transform kind) :
    Shape.size
        (checked.plan.normalized.outputAxes.map checked.plan.axisLength) =
      Shape.size checked.plan.outputShape :=
  (AxisTuple.size_eq_of_groupedShape_eq checked.plan.axisLength
    checked.plan.normalized.outputGroups checked.valid.outputShape_eq.symm).symm

end Transform

namespace AxisTuple

/--
Ungrouping certified tensor axes is row-major reshape followed by conversion
to a named elementary-axis tuple.
-/
theorem groupedCoordEquivOfEq_eq {ι : Type u}
    {shape : Shape} (length : ι → Nat) (groups : List (List ι))
    (hShape : groupedShape length groups = shape) :
    groupedCoordEquivOfEq length groups hShape =
      (Shape.Coord.reshapeEquiv
        (size_eq_of_groupedShape_eq length groups hShape)).symm.trans
          (coordEquiv length groups.flatten) := by
  cases hShape
  ext tensorCoordinate
  rfl

end AxisTuple

section

open Shape (Coord)

/--
Converting an input tensor coordinate to named elementary axes factors through
the row-major reshape used by lowering.
-/
theorem Transform.inputCoordEquiv_eq_reshape (checked : Transform kind) :
    checked.inputCoordEquiv =
      (Coord.reshapeEquiv checked.input_size_eq_elementary).symm.trans
        (AxisTuple.coordEquiv checked.plan.axisLength
          checked.plan.normalized.inputAxes) := by
  simpa [inputCoordEquiv,
    input_size_eq_elementary,
    NormalForm.inputAxes] using
      AxisTuple.groupedCoordEquivOfEq_eq
        checked.plan.axisLength checked.plan.normalized.inputGroups
        checked.valid.inferredInput_eq

/--
Converting an output tensor coordinate to named elementary axes factors
through the row-major reshape used by lowering.
-/
theorem Transform.outputCoordEquiv_eq_reshape (checked : Transform kind) :
    checked.outputCoordEquiv =
      (Coord.reshapeEquiv checked.elementary_output_size_eq).trans
        (AxisTuple.coordEquiv checked.plan.axisLength
          checked.plan.normalized.outputAxes) := by
  have h :=
    AxisTuple.groupedCoordEquivOfEq_eq
      checked.plan.axisLength checked.plan.normalized.outputGroups
      checked.valid.outputShape_eq.symm
  rw [← Coord.reshapeEquiv_symm] at h
  simpa [outputCoordEquiv,
    elementary_output_size_eq,
    NormalForm.outputAxes] using h

namespace Lowering

/-- Execute the explicit reshape, axis permutation, and reshape stages. -/
def rearrange {α : Type u} [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  (Tensor.reindex
      (AxisTuple.coordinatePermutationEquiv checked.plan.axisLength
        checked.plan.valid_normalized.inputAxes_nodup
        checked.outputAxes_perm_of_rearrange) <|
      Tensor.reshape inputTensor _ checked.input_size_eq_elementary).reshape _
    checked.elementary_output_size_eq

/--
Primitive rearrange lowering equals the independent coordinate denotation for every scalar type
and input tensor.
-/
@[grind =, einops =, einops_simps] theorem rearrange_eq_denoteRearrange {α : Type u}
    [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) :
    rearrange checked inputTensor =
      Semantics.denoteRearrange checked inputTensor := by
  unfold rearrange Semantics.denoteRearrange
  rw [Tensor.reshape_eq_reindex, Tensor.reshape_eq_reindex,
    Tensor.reindex_trans, Tensor.reindex_trans]
  congr 1
  rw [Transform.rearrangeEquiv,
    Transform.outputCoordEquiv_eq_reshape,
    Transform.inputCoordEquiv_eq_reshape]
  ext outputTensorCoordinate
  rfl

end Lowering

end

end TorchLean.Einops

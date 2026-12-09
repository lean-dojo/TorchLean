/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Check.Transform
public import TorchLean.Tensor.Rep.Fiber.Mean -- shake: keep
public import TorchLean.Tensor.Rep.Fiber.Product -- shake: keep
public import TorchLean.Tensor.Rep.Fiber.Tie -- shake: keep
public import Mathlib.Algebra.BigOperators.GroupWithZero.Action -- shake: keep

/-!
# Coordinate geometry of checked transformations

The grouped axes of a checked transform give coordinate maps and equivalences
between its input and output tensors, together with the finite fibers of
expand and reduction and their cardinalities. The module defines no tensor
denotation or lowering program.
-/

@[expose] public section

namespace TorchLean.Einops

variable {kind : TransformKind}

open scoped BigOperators

universe u

namespace Transform

open Shape (Coord)

/-- The input tensor type of a checked transformation. -/
abbrev InputTensor (checked : Transform kind) (α : Type u)
    [Storage α] :=
  Tensor α checked.plan.normalized.inputShape

/-- The output tensor type of a checked transformation. -/
abbrev OutputTensor (checked : Transform kind) (α : Type u)
    [Storage α] :=
  Tensor α checked.plan.outputShape

/--
Convert a checked input tensor coordinate to coordinates of its elementary
axes.
-/
def inputCoordEquiv (checked : Transform kind) :
    Coord checked.plan.normalized.inputShape ≃
      AxisTuple checked.plan.axisLength checked.plan.normalized.inputAxes :=
  AxisTuple.groupedCoordEquivOfEq checked.plan.axisLength
    checked.plan.normalized.inputGroups checked.valid.inferredInput_eq

/--
Convert a checked output tensor coordinate to coordinates of its elementary
axes.
-/
def outputCoordEquiv (checked : Transform kind) :
    Coord checked.plan.outputShape ≃
      AxisTuple checked.plan.axisLength checked.plan.normalized.outputAxes :=
  AxisTuple.groupedCoordEquivOfEq checked.plan.axisLength
    checked.plan.normalized.outputGroups checked.valid.outputShape_eq.symm

/--
The coordinate permutation certified by a checked rearrange plan.

Both normalized axis lists are duplicate-free and contain the same axes, so
selection in either direction gives mutually inverse coordinate maps.
-/
def rearrangeEquiv (checked : Transform .rearrange) :
    Coord checked.plan.outputShape ≃
      Coord checked.plan.normalized.inputShape :=
  checked.outputCoordEquiv.trans <|
    (AxisTuple.selectEquiv
      checked.plan.valid_normalized.inputAxes_nodup
      checked.plan.valid_normalized.outputAxes_nodup
      checked.input_subset_of_rearrange
      checked.output_subset_of_rearrange).trans
        checked.inputCoordEquiv.symm

/--
Map an output tensor coordinate to its input coordinate when every input axis
occurs in the output.

For expand it forgets the output axes that the expand adds, and for rearrange
it permutes the same elementary coordinates.
-/
def inputOfOutput (checked : Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes) :
    Coord checked.plan.outputShape →
      Coord checked.plan.normalized.inputShape :=
  fun outputCoordinate =>
    checked.inputCoordEquiv.symm <|
      AxisTuple.select hAxes
        (checked.outputCoordEquiv outputCoordinate)

/--
Map an input tensor coordinate to its output coordinate when every output axis
occurs in the input.

For reduction it forgets the aggregated axes, and for rearrange it gives the
inverse axis permutation.
-/
def outputOfInput (checked : Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.outputAxes →
          axis ∈ checked.plan.normalized.inputAxes) :
    Coord checked.plan.normalized.inputShape →
      Coord checked.plan.outputShape :=
  fun inputCoordinate =>
    checked.outputCoordEquiv.symm <|
      AxisTuple.select hAxes
        (checked.inputCoordEquiv inputCoordinate)

/-- The rearrange equivalence applies the general output-to-input coordinate map. -/
@[simp] theorem rearrangeEquiv_apply (checked : Transform .rearrange)
    (outputCoordinate : Coord checked.plan.outputShape) :
    checked.rearrangeEquiv outputCoordinate =
      checked.inputOfOutput
        checked.input_subset_of_rearrange
        outputCoordinate :=
  rfl

/-- The inverse rearrange equivalence applies the input-to-output coordinate map. -/
@[simp] theorem rearrangeEquiv_symm_apply
    (checked : Transform .rearrange)
    (inputCoordinate : Coord checked.plan.normalized.inputShape) :
    checked.rearrangeEquiv.symm inputCoordinate =
      checked.outputOfInput
        checked.output_subset_of_rearrange
        inputCoordinate :=
  rfl

/-- Mapping an input rearrange coordinate to the output and back is the identity. -/
@[simp] theorem inputOfOutput_outputOfInput
    (checked : Transform .rearrange)
    (inputCoordinate : Coord checked.plan.normalized.inputShape) :
    checked.inputOfOutput
        checked.input_subset_of_rearrange
        (checked.outputOfInput
          checked.output_subset_of_rearrange
          inputCoordinate) =
      inputCoordinate :=
  checked.rearrangeEquiv.apply_symm_apply inputCoordinate

/-- Mapping an output rearrange coordinate to the input and back is the identity. -/
@[simp] theorem outputOfInput_inputOfOutput
    (checked : Transform .rearrange)
    (outputCoordinate : Coord checked.plan.outputShape) :
    checked.outputOfInput
        checked.output_subset_of_rearrange
        (checked.inputOfOutput
          checked.input_subset_of_rearrange
          outputCoordinate) =
      outputCoordinate :=
  checked.rearrangeEquiv.symm_apply_apply outputCoordinate

/-- Rearrangement preserves the total number of tensor entries. -/
theorem rearrange_size_eq (checked : Transform .rearrange) :
    Shape.size checked.plan.outputShape =
      Shape.size checked.plan.normalized.inputShape := by
  calc
    Shape.size checked.plan.outputShape =
        Fintype.card (Coord checked.plan.outputShape) :=
      (Coord.card checked.plan.outputShape).symm
    _ = Fintype.card (Coord checked.plan.normalized.inputShape) :=
      Fintype.card_congr checked.rearrangeEquiv
    _ = Shape.size checked.plan.normalized.inputShape :=
      Coord.card checked.plan.normalized.inputShape

/--
Every input coordinate has exactly one output coordinate under a checked
rearrangement. Thus rearrange neither drops nor duplicates tensor entries,
including for rank-zero and zero-size shapes.
-/
theorem rearrange_fiber_card (checked : Transform .rearrange)
    (inputCoordinate : Coord checked.plan.normalized.inputShape) :
    Fintype.card
        (Tensor.Fiber checked.rearrangeEquiv inputCoordinate) =
      1 :=
  Tensor.Fiber.card_equiv checked.rearrangeEquiv inputCoordinate

/--
Every input coordinate of a checked expand is read by one output coordinate for
each setting of the output axes absent from the input.

The fiber cardinality is therefore the product of those axis lengths. It is one
when the expand adds no axis and zero when an added axis has length zero.
-/
theorem expand_fiber_card (checked : Transform .expand)
    (inputCoordinate : Coord checked.plan.normalized.inputShape) :
    Fintype.card
        (Tensor.Fiber
          (checked.inputOfOutput <|
            checked.input_subset_of_expand)
          inputCoordinate) =
      ((checked.plan.normalized.outputAxes.filter fun axis =>
          !checked.plan.normalized.inputAxes.contains axis).map
        checked.plan.axisLength).prod := by
  let hAxes :=
    checked.input_subset_of_expand
  calc
    Fintype.card
          (Tensor.Fiber (checked.inputOfOutput hAxes) inputCoordinate) =
        Fintype.card
          (Tensor.Fiber (checked.inputCoordEquiv.symm ∘ AxisTuple.select hAxes)
            inputCoordinate) := by
      simpa only [inputOfOutput, Function.comp_def,
        Equiv.apply_symm_apply] using
        Tensor.Fiber.card_comp_equiv checked.outputCoordEquiv
          (checked.inputOfOutput hAxes) inputCoordinate
    _ =
        Fintype.card
          (Tensor.Fiber (AxisTuple.select hAxes)
            (checked.inputCoordEquiv inputCoordinate)) :=
      (Tensor.Fiber.card_target_equiv checked.inputCoordEquiv.symm
        (AxisTuple.select hAxes) inputCoordinate).symm
    _ =
        ((checked.plan.normalized.outputAxes.filter fun axis =>
            !checked.plan.normalized.inputAxes.contains axis).map
          checked.plan.axisLength).prod :=
      AxisTuple.select_fiber_card
        checked.plan.valid_normalized.inputAxes_nodup
        checked.plan.valid_normalized.outputAxes_nodup
        hAxes
        (checked.inputCoordEquiv inputCoordinate)

/-- Input axes removed by a checked reduction, in their original input order. -/
def reducedAxes (checked : Transform kind) : List AxisId :=
  checked.plan.normalized.inputAxes.filter fun axis =>
    !checked.plan.normalized.outputAxes.contains axis

/--
The physical shape traversed inside one reduction fiber.

Its axis order is inherited from the input pattern, so flat indices enumerate
the removed coordinates in the tensor's row-major order.
-/
def reductionShape (checked : Transform kind) : Shape :=
  checked.reducedAxes.map checked.plan.axisLength

/--
The number of input coordinates aggregated into each output coordinate of a
checked reduction.

The value is one when no axis is removed and zero exactly when at least one
removed axis has length zero.
-/
def reductionFiberSize (checked : Transform kind) : Nat :=
  checked.reductionShape.prod

/-- The row-major reduction shape contains exactly one entry per fiber value. -/
@[simp] theorem reductionShape_size (checked : Transform kind) :
    Shape.size checked.reductionShape = checked.reductionFiberSize :=
  Shape.size_eq_prod checked.reductionShape

/--
The fiber of an output coordinate of a checked reduction is equivalent to the
assignments of every input axis removed from the output.

The equivalence holds at every tensor rank, grouping and axis length, with no
separate case for scalar reductions, reductions that remove no axes, or
zero-length dimensions.
-/
noncomputable def reductionFiberEquiv (checked : Transform .reduce)
    (outputCoordinate : Coord checked.plan.outputShape) :
    Tensor.Fiber
        (checked.outputOfInput <|
          checked.output_subset_of_reduce)
        outputCoordinate ≃
      AxisTuple checked.plan.axisLength checked.reducedAxes :=
  AxisTuple.coordFiberEquiv checked.outputCoordEquiv checked.inputCoordEquiv
    checked.plan.valid_normalized.outputAxes_nodup
    checked.plan.valid_normalized.inputAxes_nodup
    checked.output_subset_of_reduce
    outputCoordinate

/-- Every axis removed by a checked reduction occurs in its input axis list. -/
theorem reducedAxes_subset_inputAxes (checked : Transform kind) :
    ∀ ⦃axis⦄,
      axis ∈ checked.reducedAxes →
        axis ∈ checked.plan.normalized.inputAxes :=
  fun _ hAxis => (List.mem_filter.mp hAxis).1

/--
The reduction-fiber equivalence reads the removed axes from the complete
input-axis assignment.
-/
@[simp] theorem reductionFiberEquiv_apply
    (checked : Transform .reduce)
    (outputCoordinate : Coord checked.plan.outputShape)
    (inputCoordinate :
      Tensor.Fiber
        (checked.outputOfInput <|
          checked.output_subset_of_reduce)
        outputCoordinate) :
    checked.reductionFiberEquiv outputCoordinate inputCoordinate =
      AxisTuple.select checked.reducedAxes_subset_inputAxes
        (checked.inputCoordEquiv inputCoordinate.1) :=
  rfl

/--
Every output coordinate of a checked reduction aggregates one input
coordinate for each setting of the removed axes.

The fiber cardinality is the product of the removed-axis lengths, the same at
every output coordinate.
-/
theorem reduce_fiber_card (checked : Transform .reduce)
    (outputCoordinate : Coord checked.plan.outputShape) :
    Fintype.card
        (Tensor.Fiber
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputCoordinate) =
      checked.reductionFiberSize := by
  classical
  calc
    Fintype.card
          (Tensor.Fiber
            (checked.outputOfInput <|
              checked.output_subset_of_reduce)
            outputCoordinate) =
        Fintype.card
          (AxisTuple checked.plan.axisLength checked.reducedAxes) :=
      Fintype.card_congr
        (checked.reductionFiberEquiv outputCoordinate)
    _ = Fintype.card
          (Coord checked.reductionShape) :=
      (Fintype.card_congr
        (AxisTuple.coordEquiv checked.plan.axisLength
          checked.reducedAxes)).symm
    _ = Shape.size checked.reductionShape :=
      Coord.card checked.reductionShape
    _ = checked.reductionShape.prod :=
      Shape.size_eq_prod checked.reductionShape
    _ = checked.reductionFiberSize := rfl

/--
A positive checked reduction-fiber size gives a nonempty coordinate fiber at
every output position.
-/
theorem reduce_fiber_card_pos (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize) :
    ∀ outputCoordinate,
      0 <
        Fintype.card
          (Tensor.Fiber
            (checked.outputOfInput <|
              checked.output_subset_of_reduce)
            outputCoordinate) := by
  intro outputCoordinate
  rw [checked.reduce_fiber_card outputCoordinate]
  exact hPositive

end Transform

end TorchLean.Einops

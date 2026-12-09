/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Lowering.Expand
public import TorchLean.Tensor.Einops.Equivalence.Lowering -- shake: keep

/-!
# Flat-index lowering for fused shape transformations

A chain of rearrangements, expands and arbitrary coordinate pullbacks composes
into one output-to-source coordinate map. The compiler also carries a proof
that a flat-index map selects the same source entries. `Lowering.transformFused`
runs that certified flat map over native tensor storage, so the output loop
never builds multidimensional coordinates.

The kernel is generic in the transform kind, tensor rank, scalar type and
chain length. Its correctness theorem equates the executable flat-index
program with the ordinary coordinate pullback. The index-map certificate is a
hypothesis of that theorem, so the metaprogram that builds the certificate and
any external storage implementation lie outside the proof.
-/

@[expose] public section

namespace TorchLean.Einops

universe u

namespace Lowering

open Shape (Coord)

/--
Certificates that relate flat and coordinate maps compose at every pair of
intermediate shapes.
-/
theorem flatMap_comp {sourceShape inputShape outputShape : Shape}
    (outerMap : Coord inputShape → Coord sourceShape)
    (outerFlatMap :
      Fin (Shape.size inputShape) → Fin (Shape.size sourceShape))
    (hOuterMap :
      ∀ inputIndex,
        outerFlatMap inputIndex =
          Coord.linearize (outerMap (Coord.unlinearize inputIndex)))
    (innerMap : Coord outputShape → Coord inputShape)
    (innerFlatMap :
      Fin (Shape.size outputShape) → Fin (Shape.size inputShape))
    (hInnerMap :
      ∀ outputIndex,
        innerFlatMap outputIndex =
          Coord.linearize (innerMap (Coord.unlinearize outputIndex))) :
    ∀ outputIndex,
      (outerFlatMap ∘ innerFlatMap) outputIndex =
        Coord.linearize
          ((outerMap ∘ innerMap) (Coord.unlinearize outputIndex)) := by
  intro outputIndex
  simp only [Function.comp_apply]
  rw [hOuterMap, hInnerMap]
  simp only [Coord.unlinearize_linearize]

/--
Transporting an intermediate shape equality preserves a certified flat map.

The coordinate and flat transports are both identity operations after
substituting the shape equality, so this theorem keeps dependent shape
alignment out of generated scalar loops.
-/
theorem flatMap_comp_cast
    {sourceShape previousShape inputShape : Shape}
    (hShape : previousShape = inputShape)
    (previousMap : Coord previousShape → Coord sourceShape)
    (previousFlatMap :
      Fin (Shape.size previousShape) → Fin (Shape.size sourceShape))
    (hPreviousMap :
      ∀ previousIndex,
        previousFlatMap previousIndex =
          Coord.linearize
            (previousMap (Coord.unlinearize previousIndex))) :
    ∀ inputIndex,
      (previousFlatMap ∘
          (finCongr (congrArg Shape.size hShape.symm)).toFun)
          inputIndex =
        Coord.linearize
          ((previousMap ∘
            (Equiv.cast (congrArg Coord hShape.symm)).toFun)
            (Coord.unlinearize inputIndex)) := by
  cases hShape
  intro inputIndex
  simpa using hPreviousMap inputIndex

/--
Recover a coordinate projection from an arbitrary row-major flat-index map.

This is the semantic view of a native flat pullback. It lets later consumers
compose directly with an already compiled source-index program without
reconstructing the checked transformation that produced it.
-/
def coordinateMapOfFlatMap {sourceShape outputShape : Shape}
    (flatMap :
      Fin (Shape.size outputShape) → Fin (Shape.size sourceShape)) :
    Coord outputShape → Coord sourceShape :=
  fun outputCoordinate =>
    Coord.unlinearize (flatMap (Coord.linearize outputCoordinate))

/-- Linearizing `coordinateMapOfFlatMap` recovers the original flat map. -/
theorem flatMap_coordinateMapOfFlatMap
    {sourceShape outputShape : Shape}
    (flatMap :
      Fin (Shape.size outputShape) → Fin (Shape.size sourceShape)) :
    ∀ outputIndex,
      flatMap outputIndex =
        Coord.linearize
          (coordinateMapOfFlatMap flatMap
            (Coord.unlinearize outputIndex)) := by
  intro outputIndex
  simp only [coordinateMapOfFlatMap, Coord.linearize_unlinearize]

/--
Primitive rearrangement is a flat-index pullback along any certified
representation of its output-to-input coordinate map.

This theorem lets elaboration replace the generic checked-plan interpreter
with a partially evaluated index program without relying on definitional
equality between the two implementations.
-/
theorem rearrange_eq_pullFlat_of_eq
    {α : Type u} [Storage α] (checked : Transform .rearrange)
    (flatMap :
      Fin (Shape.size checked.plan.outputShape) →
        Fin (Shape.size checked.plan.normalized.inputShape))
    (hFlatMap :
      ∀ outputIndex,
        flatMap outputIndex =
          Coord.linearize
            (checked.inputOfOutput checked.input_subset_of_rearrange
              (Coord.unlinearize outputIndex)))
    (inputTensor : checked.InputTensor α) :
    rearrange checked inputTensor =
      Tensor.pullFlat flatMap inputTensor := by
  rw [rearrange_eq_denoteRearrange]
  symm
  apply Tensor.pullFlat_eq_pull
  intro outputIndex
  simpa only [Transform.rearrangeEquiv_apply] using
    hFlatMap outputIndex

/--
A primitive rearrangement is one flat-index pullback along
`checked.inputFlatIndexOfOutput`.

Downstream fusion passes use this form to consume a rearranged tensor without
allocating its intermediate output buffer.
-/
theorem rearrange_eq_pullFlat
    {α : Type u} [Storage α] (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) :
    rearrange checked inputTensor =
      Tensor.pullFlat
        (checked.inputFlatIndexOfOutput <|
          checked.input_subset_of_rearrange)
        inputTensor := by
  apply rearrange_eq_pullFlat_of_eq
  exact checked.inputFlatIndexOfOutput_eq
    checked.input_subset_of_rearrange

/--
Primitive expand is a flat-index pullback along any certified representation
of its output-to-input coordinate map.
-/
theorem expand_eq_pullFlat_of_eq
    {α : Type u} [Storage α] (checked : Transform .expand)
    (flatMap :
      Fin (Shape.size checked.plan.outputShape) →
        Fin (Shape.size checked.plan.normalized.inputShape))
    (hFlatMap :
      ∀ outputIndex,
        flatMap outputIndex =
          Coord.linearize
            (checked.inputOfOutput checked.input_subset_of_expand
              (Coord.unlinearize outputIndex)))
    (inputTensor : checked.InputTensor α) :
    expand checked inputTensor =
      Tensor.pullFlat flatMap inputTensor := by
  rw [expand_eq_denoteExpand]
  symm
  exact Tensor.pullFlat_eq_pull flatMap _ hFlatMap inputTensor

/--
A primitive expand is one flat-index pullback along
`checked.inputFlatIndexOfOutput`.

The statement holds for every rank, scalar type and number of introduced axes,
so consumer fusion needs no expand-specific execution path.
-/
theorem expand_eq_pullFlat
    {α : Type u} [Storage α] (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) :
    expand checked inputTensor =
      Tensor.pullFlat
        (checked.inputFlatIndexOfOutput <|
          checked.input_subset_of_expand)
        inputTensor := by
  apply expand_eq_pullFlat_of_eq
  exact checked.inputFlatIndexOfOutput_eq
    checked.input_subset_of_expand

end Lowering
end TorchLean.Einops

namespace TorchLean.Tensor
universe u
open TorchLean.Shape (Coord)

/--
An equality with a flat pullback certifies direct reads from the source tensor.

Consumer fusion passes use this pointwise orientation because their generated
loops already hold the source tensor and the logical input index.
-/
theorem getFlat_eq_of_eq_pullFlat
    {α : Type u} [Storage α] {sourceShape inputShape : Shape}
    (inputTensor : Tensor α inputShape)
    (sourceTensor : Tensor α sourceShape)
    (inputFlatMap :
      Fin (Shape.size inputShape) → Fin (Shape.size sourceShape))
    (hTensor :
      inputTensor = Tensor.pullFlat inputFlatMap sourceTensor) :
    ∀ inputIndex,
      sourceTensor.getFlat (inputFlatMap inputIndex) =
        inputTensor.getFlat inputIndex := by
  intro inputIndex
  rw [hTensor]
  simp only [Tensor.getFlat_pullFlat]

end TorchLean.Tensor

namespace TorchLean.Einops
universe u
variable {kind : TransformKind}
namespace Lowering
open Shape (Coord)

/--
Execute a fused shape-only transformation through one certified flat-index
map and one final output allocation.

`inputMap` records the independent coordinate semantics. `inputFlatMap` is
the executable representation of that map, and `hInputMap` is the certificate
linking the two.
-/
def transformFused {α : Type u} [Storage α]
    {sourceShape : Shape}
    (checked : Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (inputMap :
      Coord checked.plan.normalized.inputShape → Coord sourceShape)
    (inputFlatMap :
      Fin (Shape.size checked.plan.normalized.inputShape) →
        Fin (Shape.size sourceShape))
    (_hInputMap :
      ∀ inputIndex,
        inputFlatMap inputIndex =
          Coord.linearize (inputMap (Coord.unlinearize inputIndex)))
    (inputTensor : Tensor α sourceShape) :
    checked.OutputTensor α :=
  Tensor.pullFlat
    (inputFlatMap ∘ checked.inputFlatIndexOfOutput hAxes)
    inputTensor

/--
The native flat-index kernel equals the corresponding composed coordinate
pullback.

This theorem is the compiler correctness boundary for every fused rearrange
or expand chain.
-/
@[grind =, einops =, einops_simps] theorem transformFused_eq_pull
    {α : Type u} [Storage α] {sourceShape : Shape}
    (checked : Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (inputMap :
      Coord checked.plan.normalized.inputShape → Coord sourceShape)
    (inputFlatMap :
      Fin (Shape.size checked.plan.normalized.inputShape) →
        Fin (Shape.size sourceShape))
    (hInputMap :
      ∀ inputIndex,
        inputFlatMap inputIndex =
          Coord.linearize (inputMap (Coord.unlinearize inputIndex)))
    (inputTensor : Tensor α sourceShape) :
    transformFused checked hAxes inputMap inputFlatMap hInputMap
        inputTensor =
      Tensor.pull
        (inputMap ∘ checked.inputOfOutput hAxes)
        inputTensor := by
  apply Tensor.pullFlat_eq_pull
  intro outputIndex
  simp only [Function.comp_apply]
  rw [hInputMap]
  rw [checked.inputFlatIndexOfOutput_eq]
  simp only [Coord.unlinearize_linearize]

/--
Fused flat-index execution of a rearrangement equals the ordinary checked
rearrangement applied after the preceding pullback.
-/
@[grind =, einops =, einops_simps] theorem transformFused_eq_rearrange
    {α : Type u} [Storage α] {sourceShape : Shape}
    (checked : Transform .rearrange)
    (inputMap :
      Coord checked.plan.normalized.inputShape → Coord sourceShape)
    (inputFlatMap :
      Fin (Shape.size checked.plan.normalized.inputShape) →
        Fin (Shape.size sourceShape))
    (hInputMap :
      ∀ inputIndex,
        inputFlatMap inputIndex =
          Coord.linearize (inputMap (Coord.unlinearize inputIndex)))
    (inputTensor : Tensor α sourceShape) :
    transformFused checked
        checked.input_subset_of_rearrange
        inputMap inputFlatMap hInputMap inputTensor =
      rearrange checked
        (Tensor.pull inputMap inputTensor) := by
  rw [transformFused_eq_pull, rearrange_eq_denoteRearrange]
  ext outputCoordinate
  simp only [Tensor.pull_apply, Function.comp_apply,
    Semantics.denoteRearrange_apply]

/--
Fused flat-index execution of an expand equals the ordinary checked expand
applied after the preceding pullback.
-/
@[grind =, einops =, einops_simps] theorem transformFused_eq_expand
    {α : Type u} [Storage α] {sourceShape : Shape}
    (checked : Transform .expand)
    (inputMap :
      Coord checked.plan.normalized.inputShape → Coord sourceShape)
    (inputFlatMap :
      Fin (Shape.size checked.plan.normalized.inputShape) →
        Fin (Shape.size sourceShape))
    (hInputMap :
      ∀ inputIndex,
        inputFlatMap inputIndex =
          Coord.linearize (inputMap (Coord.unlinearize inputIndex)))
    (inputTensor : Tensor α sourceShape) :
    transformFused checked
        checked.input_subset_of_expand
        inputMap inputFlatMap hInputMap inputTensor =
      expand checked
        (Tensor.pull inputMap inputTensor) := by
  rw [transformFused_eq_pull, expand_eq_denoteExpand]
  ext outputCoordinate
  simp only [Tensor.pull_apply, Function.comp_apply,
    Semantics.denoteExpand_apply]

end Lowering

end TorchLean.Einops

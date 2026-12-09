/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Transform.Geometry

/-!
# Rearrange and expand semantics

Independent coordinate denotations and algebraic laws for checked
rearrangements and expansions. Rearrange reindexes its input along the
checked axis permutation, and expand pulls its input back along the
projection that forgets the added output axes. The laws cover inverses,
pointwise maps, total sums and adjoints under the finite tensor pairing.
-/

@[expose] public section

namespace TorchLean.Einops

open scoped BigOperators

universe u v w

namespace Semantics

open Shape (Coord)

/--
Independent rearrange denotation: pull the input tensor along the certified
elementary-axis permutation.
-/
def denoteRearrange {α : Type u} [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  Tensor.reindex checked.rearrangeEquiv inputTensor

/-- Rearrange reads the input entry selected by its output coordinate. -/
@[simp, grind =] theorem denoteRearrange_apply {α : Type u}
    [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    denoteRearrange checked inputTensor outputCoordinate =
      inputTensor
        (checked.inputOfOutput
          checked.input_subset_of_rearrange
          outputCoordinate) :=
  by
    simp [denoteRearrange]

/--
Reindexing a rearranged tensor by the inverse coordinate equivalence recovers
the original tensor.
-/
@[simp, grind =, einops =, einops_simps] theorem reindex_symm_denoteRearrange {α : Type u}
    [Storage α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) :
    Tensor.reindex checked.rearrangeEquiv.symm
        (denoteRearrange checked inputTensor) =
      inputTensor :=
  Tensor.reindex_symm_reindex checked.rearrangeEquiv inputTensor

/-- Rearrange commutes with every pointwise scalar map. -/
@[grind =, einops =, einops_simps] theorem map_denoteRearrange {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (f : α → β) (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) :
    Tensor.map f (denoteRearrange checked inputTensor) =
      denoteRearrange checked (Tensor.map f inputTensor) :=
  Tensor.map_reindex f checked.rearrangeEquiv inputTensor

/--
Rearrange commutes with every pointwise binary operator when both operands
have the same input shape.
-/
@[grind =, einops =, einops_simps]
theorem zipWith_denoteRearrange {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage β] [Storage γ]
    (f : α → β → γ) (checked : Transform .rearrange)
    (leftTensor : checked.InputTensor α)
    (rightTensor : checked.InputTensor β) :
    Tensor.zipWith f
        (denoteRearrange checked leftTensor)
        (denoteRearrange checked rightTensor) =
      denoteRearrange checked
        (Tensor.zipWith f leftTensor rightTensor) :=
  Tensor.zipWith_reindex f checked.rearrangeEquiv
    leftTensor rightTensor

/-- Rearrange preserves the total sum over any additive commutative monoid. -/
@[grind =, einops =, einops_simps] theorem sum_denoteRearrange {α : Type u} [Storage α]
    [AddCommMonoid α]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor α) :
    (∑ outputCoordinate, denoteRearrange checked inputTensor outputCoordinate) =
      ∑ inputCoordinate, inputTensor inputCoordinate :=
  Tensor.sum_reindex checked.rearrangeEquiv inputTensor

/--
The adjoint of a checked rearrangement under the finite tensor pairing is
reindexing by its inverse coordinate equivalence.

The identity is algebraic and forms the pattern-level core of the
inverse-rearrange VJP. Linking it to a differentiability framework is a
separate theorem.
-/
@[grind =, einops =, einops_simps] theorem dot_denoteRearrange {R : Type u} [Storage R]
    [AddCommMonoid R] [Mul R]
    (checked : Transform .rearrange)
    (inputTensor : checked.InputTensor R)
    (outputTensor : checked.OutputTensor R) :
    Tensor.dotProduct (denoteRearrange checked inputTensor) outputTensor =
      Tensor.dotProduct inputTensor
        (Tensor.reindex
          checked.rearrangeEquiv.symm outputTensor) :=
  Tensor.dotProduct_reindex_left
    checked.rearrangeEquiv inputTensor outputTensor

/-- Rearranging both operands preserves their finite tensor pairing. -/
@[grind =, einops =, einops_simps] theorem dot_denoteRearrange_denoteRearrange {R : Type u}
    [Storage R] [AddCommMonoid R] [Mul R]
    (checked : Transform .rearrange)
    (leftTensor rightTensor : checked.InputTensor R) :
    Tensor.dotProduct
        (denoteRearrange checked leftTensor)
        (denoteRearrange checked rightTensor) =
      Tensor.dotProduct leftTensor rightTensor :=
  Tensor.dotProduct_reindex_reindex checked.rearrangeEquiv
    leftTensor rightTensor

/--
Independent expand denotation: pull the input tensor along the projection that
forgets axes introduced on the output side.
-/
def denoteExpand {α : Type u} [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) : checked.OutputTensor α :=
  Tensor.pull
    (checked.inputOfOutput <|
      checked.input_subset_of_expand)
    inputTensor

/-- Expand copies the input entry selected once the added output axes are forgotten. -/
@[simp, grind =] theorem denoteExpand_apply {α : Type u}
    [Storage α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    denoteExpand checked inputTensor outputCoordinate =
      inputTensor
        (checked.inputOfOutput
          checked.input_subset_of_expand
          outputCoordinate) :=
  by
    simp [denoteExpand]

/--
Aggregating an expanded tensor back to its input coordinates multiplies every
entry by the number of settings of the introduced axes.

Natural-number scalar multiplication states the result over any additive
commutative monoid, including the zero-multiplicity case.
-/
@[grind =, einops =, einops_simps] theorem push_denoteExpand {α : Type u} [Storage α]
    [AddCommMonoid α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) :
    Tensor.push
        (checked.inputOfOutput <|
          checked.input_subset_of_expand)
        (denoteExpand checked inputTensor) =
      Tensor.map
        (fun value =>
          ((checked.plan.normalized.outputAxes.filter fun axis =>
              !checked.plan.normalized.inputAxes.contains axis).map
            checked.plan.axisLength).prod • value)
        inputTensor := by
  classical
  ext inputCoordinate
  simp only [Tensor.push_apply, denoteExpand_apply, Tensor.map_apply]
  calc
    _ =
        ∑ _outputCoordinate :
            Tensor.Fiber
              (checked.inputOfOutput <|
                checked.input_subset_of_expand)
              inputCoordinate,
          inputTensor inputCoordinate := by
      apply Finset.sum_congr rfl
      intro outputCoordinate _
      rw [outputCoordinate.property]
    _ = _ := by
      rw [Finset.sum_const, Finset.card_univ,
        checked.expand_fiber_card inputCoordinate]

/--
Expand scales the total additive sum by the product of the introduced axis
lengths.
-/
@[grind =, einops =, einops_simps] theorem sum_denoteExpand {α : Type u} [Storage α]
    [AddCommMonoid α]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor α) :
    (∑ outputCoordinate,
        denoteExpand checked inputTensor outputCoordinate) =
      ((checked.plan.normalized.outputAxes.filter fun axis =>
          !checked.plan.normalized.inputAxes.contains axis).map
        checked.plan.axisLength).prod •
        ∑ inputCoordinate, inputTensor inputCoordinate := by
  let expandProjection :=
    checked.inputOfOutput <|
      checked.input_subset_of_expand
  calc
    (∑ outputCoordinate,
          denoteExpand checked inputTensor outputCoordinate) =
        ∑ inputCoordinate,
          Tensor.push expandProjection
            (denoteExpand checked inputTensor) inputCoordinate :=
      (Tensor.sum_push expandProjection
        (denoteExpand checked inputTensor)).symm
    _ =
        ∑ inputCoordinate,
          Tensor.map
            (fun value =>
              ((checked.plan.normalized.outputAxes.filter fun axis =>
                  !checked.plan.normalized.inputAxes.contains axis).map
                checked.plan.axisLength).prod • value)
            inputTensor inputCoordinate := by
      rw [push_denoteExpand]
    _ =
        ((checked.plan.normalized.outputAxes.filter fun axis =>
            !checked.plan.normalized.inputAxes.contains axis).map
          checked.plan.axisLength).prod •
          ∑ inputCoordinate, inputTensor inputCoordinate := by
      simpa only [Tensor.map_apply] using
        (Finset.smul_sum
          (s := Finset.univ)
          (f := inputTensor)
          (r :=
            ((checked.plan.normalized.outputAxes.filter fun axis =>
              !checked.plan.normalized.inputAxes.contains axis).map
              checked.plan.axisLength).prod)).symm

/--
Fiber aggregation is the adjoint of expand under the finite tensor pairing.

Distributing the input value over each output fiber preserves the order of
the two scalar factors, so multiplication need not commute.
-/
@[grind =, einops =, einops_simps] theorem dot_denoteExpand {R : Type u} [Storage R]
    [NonUnitalNonAssocSemiring R]
    (checked : Transform .expand)
    (inputTensor : checked.InputTensor R)
    (outputTensor : checked.OutputTensor R) :
    Tensor.dotProduct (denoteExpand checked inputTensor) outputTensor =
      Tensor.dotProduct inputTensor
        (Tensor.push
          (checked.inputOfOutput <|
            checked.input_subset_of_expand)
          outputTensor) := by
  classical
  let expandProjection :=
    checked.inputOfOutput <|
      checked.input_subset_of_expand
  simp only [Tensor.dotProduct, denoteExpand_apply, Tensor.push_apply, Finset.mul_sum]
  symm
  calc
    (∑ inputCoordinate, ∑ outputCoordinate : Tensor.Fiber expandProjection inputCoordinate,
        inputTensor inputCoordinate * outputTensor outputCoordinate.1) =
        ∑ inputCoordinate, ∑ outputCoordinate : Tensor.Fiber expandProjection inputCoordinate,
          inputTensor (expandProjection outputCoordinate.1) *
            outputTensor outputCoordinate.1 := by
      apply Finset.sum_congr rfl
      intro inputCoordinate _
      apply Finset.sum_congr rfl
      intro outputCoordinate _
      rw [outputCoordinate.property]
    _ = ∑ outputCoordinate,
        inputTensor (expandProjection outputCoordinate) * outputTensor outputCoordinate :=
      Fintype.sum_fiberwise expandProjection
        (fun outputCoordinate =>
          inputTensor (expandProjection outputCoordinate) * outputTensor outputCoordinate)

end Semantics

end TorchLean.Einops

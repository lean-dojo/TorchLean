/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Equivalence.Index

/-!
# Checked rearrangement equivalence

Extensional equivalence of checked rearrangement plans, an executable comparison that reports a
shape mismatch, the first output coordinate where two plans differ, or their equivalence, and
compact row-major certificates.
-/

@[expose] public section

namespace TorchLean.Einops

variable {kind : TransformKind}

open Shape.Coord

namespace Transform

open Shape (Coord)

/--
Extensional equivalence of two checked rearrangements with equal physical
input and output shapes.

The shape equalities transport the second plan's coordinates into the first
plan's coordinate types. Requiring equality at every output coordinate makes
the definition independent of axis spelling, ellipsis use, and grouping.
-/
def Equivalent
    (first second : Transform .rearrange)
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape) :
    Prop :=
  ∀ outputCoordinate : Coord first.plan.outputShape,
    first.rearrangeEquiv outputCoordinate =
      cast (congrArg Coord hInputShape.symm)
        (second.rearrangeEquiv
          (cast (congrArg Coord hOutputShape) outputCoordinate))

/--
The outcome of comparing two checked rearrangements: their physical input shapes differ, their
output shapes differ, they select different input coordinates at an output coordinate, or they are
`Equivalent`.
-/
inductive RearrangeComparison (first : Transform kind) where
  /-- The physical input shapes differ. -/
  | inputShapeMismatch
  /-- The input shapes agree and the output shapes differ. -/
  | outputShapeMismatch
  /-- The shapes agree, and at `outputCoordinate` the plans select different input coordinates. -/
  | differ (outputCoordinate : Coord first.plan.outputShape)
  /-- The shapes agree and the plans select the same input coordinate everywhere. -/
  | equivalent

/--
Compare two checked rearrangements: their shapes, then their coordinate maps at the output
coordinates in row-major order, stopping at the first one where they differ.

Unlike comparison of parsed syntax, this accepts patterns that use different axis names or
ellipsis spellings but denote the same tensor transformation.
-/
def compareRearrange
    (first second : Transform .rearrange) :
    RearrangeComparison first :=
  if hInputShape :
    first.plan.normalized.inputShape =
        second.plan.normalized.inputShape then
    if hOutputShape : first.plan.outputShape = second.plan.outputShape then
      match Fin.find? fun outputIndex : Fin (Shape.size first.plan.outputShape) =>
          decide
            (first.rearrangeEquiv (Coord.unlinearize outputIndex) ≠
              cast (congrArg Coord hInputShape.symm)
                (second.rearrangeEquiv
                  (cast (congrArg Coord hOutputShape)
                    (Coord.unlinearize outputIndex)))) with
      | some outputIndex => .differ (Coord.unlinearize outputIndex)
      | none => .equivalent
    else
      .outputShapeMismatch
  else
    .inputShapeMismatch

/-- Whether two checked rearrangements have equal shapes and the same coordinate map. -/
def isEquivalent
    (first second : Transform .rearrange) : Bool :=
  first.compareRearrange second matches .equivalent

/--
With common shapes, the comparison reports `equivalent` exactly when the two plans are
`Equivalent`.
-/
theorem compareRearrange_eq_equivalent_iff
    {first second : Transform .rearrange}
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape) :
    first.compareRearrange second = .equivalent ↔
      first.Equivalent second
        hInputShape hOutputShape := by
  simp only [compareRearrange, dite_eq_left hInputShape, dite_eq_left hOutputShape]
  split
  next outputIndex hFound =>
    simp only [reduceCtorEq, false_iff]
    intro hEquivalent
    exact of_decide_eq_true (Fin.find?_eq_some_iff.mp hFound).1
      (hEquivalent (Coord.unlinearize outputIndex))
  next hNone =>
    simp only [true_iff]
    intro outputCoordinate
    simpa using Fin.find?_eq_none_iff.mp hNone (Coord.linearize outputCoordinate)

/--
The comparison reports an input-shape mismatch exactly when the physical input shapes differ.
-/
theorem compareRearrange_eq_inputShapeMismatch_iff
    {first second : Transform .rearrange} :
    first.compareRearrange second = .inputShapeMismatch ↔
      first.plan.normalized.inputShape ≠ second.plan.normalized.inputShape := by
  unfold compareRearrange
  split
  next hInputShape =>
    simp only [hInputShape, ne_eq, not_true_eq_false, iff_false]
    split
    · split <;> simp
    · simp
  next hInputShape => simpa using hInputShape

/--
The comparison reports an output-shape mismatch exactly when the physical input shapes agree and
the output shapes differ.
-/
theorem compareRearrange_eq_outputShapeMismatch_iff
    {first second : Transform .rearrange} :
    first.compareRearrange second = .outputShapeMismatch ↔
      first.plan.normalized.inputShape = second.plan.normalized.inputShape ∧
        first.plan.outputShape ≠ second.plan.outputShape := by
  unfold compareRearrange
  split
  next hInputShape =>
    split
    next hOutputShape =>
      simp only [hInputShape, hOutputShape, ne_eq, not_true_eq_false, and_false, iff_false]
      split <;> simp
    next hOutputShape => simp [hInputShape, hOutputShape]
  next hInputShape => simp [hInputShape]

/--
For fixed equal shapes, the Boolean comparison returns `true` exactly when the two plans are
`Equivalent`.
-/
theorem isEquivalent_iff_of_shapes
    {first second : Transform .rearrange}
    (hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape)
    (hOutputShape : first.plan.outputShape = second.plan.outputShape) :
    first.isEquivalent second = true ↔
      first.Equivalent second
        hInputShape hOutputShape := by
  rw [← compareRearrange_eq_equivalent_iff hInputShape hOutputShape, isEquivalent]
  cases first.compareRearrange second <;> simp

/--
The Boolean comparison succeeds exactly when common input and output shapes
and an extensional coordinate proof exist.
-/
theorem isEquivalent_iff
    {first second : Transform .rearrange} :
    first.isEquivalent second = true ↔
      ∃ hInputShape :
          first.plan.normalized.inputShape =
            second.plan.normalized.inputShape,
        ∃ hOutputShape :
            first.plan.outputShape = second.plan.outputShape,
          first.Equivalent second
            hInputShape hOutputShape := by
  by_cases hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape
  · by_cases hOutputShape :
        first.plan.outputShape = second.plan.outputShape
    · simp only [
        isEquivalent_iff_of_shapes hInputShape hOutputShape]
      constructor
      · intro hEquivalent
        exact ⟨hInputShape, hOutputShape, hEquivalent⟩
      · rintro ⟨otherInputShape, otherOutputShape, hEquivalent⟩
        simpa only [Subsingleton.elim otherInputShape hInputShape,
          Subsingleton.elim otherOutputShape hOutputShape] using hEquivalent
    · simp [isEquivalent, compareRearrange, hInputShape, hOutputShape]
  · simp [isEquivalent, compareRearrange, hInputShape]

/--
A reported difference is sound: at that output coordinate, the two plans select different input
coordinates after shape transport.
-/
theorem compareRearrange_eq_differ
    {first second : Transform .rearrange}
    {outputCoordinate : Coord first.plan.outputShape}
    (hDiffer :
      first.compareRearrange second = .differ outputCoordinate) :
    ∃ hInputShape :
        first.plan.normalized.inputShape =
          second.plan.normalized.inputShape,
      ∃ hOutputShape :
          first.plan.outputShape = second.plan.outputShape,
        first.rearrangeEquiv outputCoordinate ≠
          cast (congrArg Coord hInputShape.symm)
            (second.rearrangeEquiv
              (cast (congrArg Coord hOutputShape) outputCoordinate)) := by
  unfold compareRearrange at hDiffer
  split at hDiffer
  next hInputShape =>
    split at hDiffer
    next hOutputShape =>
      refine ⟨hInputShape, hOutputShape, ?_⟩
      split at hDiffer
      next outputIndex hFound =>
        cases hDiffer
        exact of_decide_eq_true (Fin.find?_eq_some_iff.mp hFound).1
      next => cases hDiffer
    next => cases hDiffer
  next => cases hDiffer

/-- Extensional rearrange equivalence is symmetric. -/
theorem Equivalent.symm
    {first second : Transform .rearrange}
    {hInputShape :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape}
    {hOutputShape : first.plan.outputShape = second.plan.outputShape}
    (hEquivalent :
      first.Equivalent second
        hInputShape hOutputShape) :
    second.Equivalent first
      hInputShape.symm hOutputShape.symm := by
  intro outputCoordinate
  have hTransported :=
    congrArg (cast (congrArg Coord hInputShape))
      (hEquivalent
        (cast (congrArg Coord hOutputShape.symm) outputCoordinate))
  simpa using hTransported.symm

/-- Extensional rearrange equivalence is transitive. -/
theorem Equivalent.trans
    {first second third : Transform .rearrange}
    {hFirstSecondInput :
      first.plan.normalized.inputShape =
        second.plan.normalized.inputShape}
    {hSecondThirdInput :
      second.plan.normalized.inputShape =
        third.plan.normalized.inputShape}
    {hFirstSecondOutput :
      first.plan.outputShape = second.plan.outputShape}
    {hSecondThirdOutput :
      second.plan.outputShape = third.plan.outputShape}
    (hFirstSecond :
      first.Equivalent second
        hFirstSecondInput hFirstSecondOutput)
    (hSecondThird :
      second.Equivalent third
        hSecondThirdInput hSecondThirdOutput) :
    first.Equivalent third
      (hFirstSecondInput.trans hSecondThirdInput)
      (hFirstSecondOutput.trans hSecondThirdOutput) := by
  intro outputCoordinate
  rw [hFirstSecond outputCoordinate,
    hSecondThird
      (cast (congrArg Coord hFirstSecondOutput) outputCoordinate)]
  simp

/--
Linearizing the general checked output-to-input coordinate projection gives
the compact row-major index calculation.

Unlike `rearrangeEquiv_linearize`, this theorem requires only that
every input axis occurs in the output. It therefore covers both permutations
and expands that introduce arbitrarily many new axes.
-/
theorem inputOfOutput_linearize
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    (Coord.linearize
      (checked.inputOfOutput hAxes <|
        Coord.unlinearize outputIndex)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes outputIndex.val := by
  rw [Transform.inputOfOutput,
    outputCoordEquiv_eq_reshape,
    inputCoordEquiv_eq_reshape]
  let elementaryOutputIndex :
      Fin
        (Shape.size
          (checked.plan.normalized.outputAxes.map
            checked.plan.axisLength)) :=
    finCongr checked.elementary_output_size_eq.symm outputIndex
  simp only [Equiv.trans_apply, Equiv.symm_trans_apply,
    Equiv.symm_symm]
  rw [Coord.linearize_reshapeEquiv_val]
  rw [reshapeEquiv_unlinearize]
  simpa only [elementaryOutputIndex, finCongr_apply_coe] using
    Rearrangement.linearize_select checked.plan.axisLength
      checked.plan.normalized.inputAxes
      checked.plan.normalized.outputAxes hAxes elementaryOutputIndex

/--
Linearize the general checked output-to-input projection at an arbitrary
output coordinate.
-/
@[simp] theorem inputOfOutput_linearize_coord
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (Coord.linearize
      (checked.inputOfOutput hAxes outputCoordinate)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes
        (Coord.linearize outputCoordinate).val := by
  simpa only [Coord.unlinearize_linearize] using
    checked.inputOfOutput_linearize hAxes
      (Coord.linearize outputCoordinate)

/--
Compute the checked source flat index selected by an output flat index.

The value is the compact list-and-arithmetic program used by native lowering.
Its bound follows from the independent coordinate semantics.
-/
def inputFlatIndexOfOutput
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    Fin (Shape.size checked.plan.normalized.inputShape) :=
  ⟨Rearrangement.linearIndex checked.plan.axisLength
      checked.plan.normalized.inputAxes
      checked.plan.normalized.outputAxes outputIndex.val,
    by
      rw [← checked.inputOfOutput_linearize hAxes outputIndex]
      exact (Coord.linearize
        (checked.inputOfOutput hAxes <|
          Coord.unlinearize outputIndex)).isLt⟩

/--
The executable checked flat-index projection equals linearization of the
independent coordinate projection.
-/
theorem inputFlatIndexOfOutput_eq
    (checked : Einops.Transform kind)
    (hAxes :
      ∀ ⦃axis⦄,
        axis ∈ checked.plan.normalized.inputAxes →
          axis ∈ checked.plan.normalized.outputAxes)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    checked.inputFlatIndexOfOutput hAxes outputIndex =
      Coord.linearize
        (checked.inputOfOutput hAxes <|
          Coord.unlinearize outputIndex) := by
  apply Fin.ext
  exact (checked.inputOfOutput_linearize hAxes outputIndex).symm

/--
Linearizing the checked rearrangement coordinate map gives the compact
natural-number calculation `Rearrangement.linearIndex`.

This theorem is the trust boundary for proof automation: the tactic may
reduce the compact calculation, while the kernel checks here that it denotes
the independent coordinate semantics.
-/
theorem rearrangeEquiv_linearize
    (checked : Einops.Transform .rearrange)
    (outputIndex : Fin (Shape.size checked.plan.outputShape)) :
    (Coord.linearize
      (checked.rearrangeEquiv <|
        Coord.unlinearize outputIndex)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes outputIndex.val := by
  rw [Transform.rearrangeEquiv_apply]
  exact checked.inputOfOutput_linearize
    checked.input_subset_of_rearrange
    outputIndex

/--
Linearize a checked rearrangement at an arbitrary output coordinate.

The coordinate form composes: repeated rewriting turns a chain of checked equivalences into
nested `Rearrangement.linearIndex` calculations.
-/
theorem rearrangeEquiv_linearize_coord
    (checked : Einops.Transform .rearrange)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (Coord.linearize
      (checked.rearrangeEquiv outputCoordinate)).val =
      Rearrangement.linearIndex checked.plan.axisLength
        checked.plan.normalized.inputAxes
        checked.plan.normalized.outputAxes
        (Coord.linearize outputCoordinate).val := by
  simpa only [Coord.unlinearize_linearize] using
    checked.rearrangeEquiv_linearize
      (Coord.linearize outputCoordinate)

end Transform

end TorchLean.Einops

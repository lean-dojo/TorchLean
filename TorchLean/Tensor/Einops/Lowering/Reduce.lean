/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Lowering.Rearrange -- shake: keep

/-!
# Fused native lowering for reduction

A checked reduction allocates no intermediate tensors. For each output coordinate, the executable
reference takes four steps.

1. It converts the retained output axes to elementary-axis coordinates.
2. It enumerates assignments of the removed axes alone, by their row-major flat index.
3. It reconstructs the corresponding original input coordinate.
4. It reads that scalar through a flat reader, by default the input tensor's own storage, as
   `Reduction.entry`, the one fiber read of every executor.

There are no intermediate reshape, permutation, or reduction tensors. A generic reducer receives a
`Multiset` because its type promises a result independent of coordinate enumeration order, and that
multiset holds exactly one value per removed-axis assignment. The multiset path materializes those
values, and the accumulator path folds them as they are read. The lowering places no bound on
allocation inside a user-supplied reducer.

Each reduction takes an optional flat reader `read` with a pointwise proof `hRead` that it reads
`inputTensor`'s storage. A reduction fused with a preceding shape-only transform reads that
transform's source through it, so the input tensor is never materialized, and every theorem here
holds at every such reader.

The correctness proof uses the abstract reduction-fiber equivalence in the theorem layer alone.
The executable definitions are computable and operate on native `Tensor` storage.
-/

@[expose] public section

namespace TorchLean.Einops

variable {kind : TransformKind}

universe u v w

namespace Lowering

open Shape (Coord)

namespace Reduction

/-- Every input axis is either retained or assigned by the reduction fiber. -/
theorem inputAxes_subset_append
    (checked : Transform kind) :
    ∀ ⦃axis⦄,
      axis ∈ checked.plan.normalized.inputAxes →
        axis ∈
          checked.plan.normalized.outputAxes ++ checked.reducedAxes :=
  AxisTuple.mem_append_filter

/--
Reconstruct one original input coordinate from its retained output axes and
one assignment of all removed axes.
-/
def inputCoord
    (checked : Transform kind)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedCoordinate :
      AxisTuple checked.plan.axisLength checked.reducedAxes) :
    Coord checked.plan.normalized.inputShape :=
  checked.inputCoordEquiv.symm <|
    AxisTuple.merge checked.plan.normalized.outputAxes
      (checked.outputCoordEquiv outputCoordinate) reducedCoordinate

/-- Reconstructed coordinates project back to the requested output coordinate. -/
private theorem outputOfInput_inputCoord
    (checked : Transform .reduce)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedCoordinate :
      AxisTuple checked.plan.axisLength checked.reducedAxes) :
    checked.outputOfInput
        checked.output_subset_of_reduce
        (inputCoord checked outputCoordinate
          reducedCoordinate) =
      outputCoordinate := by
  apply checked.outputCoordEquiv.injective
  simp only [Transform.outputOfInput,
    inputCoord, Equiv.apply_symm_apply]
  exact AxisTuple.select_merge_left
    checked.plan.valid_normalized.outputAxes_nodup
    checked.output_subset_of_reduce
    (checked.outputCoordEquiv outputCoordinate)
    reducedCoordinate

/-- Selecting reduced axes from a reconstructed coordinate recovers their assignment. -/
private theorem select_inputCoord
    (checked : Transform kind)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedCoordinate :
      AxisTuple checked.plan.axisLength checked.reducedAxes) :
    AxisTuple.select checked.reducedAxes_subset_inputAxes
        (checked.inputCoordEquiv
          (inputCoord checked outputCoordinate
            reducedCoordinate)) =
      reducedCoordinate := by
  simp only [inputCoord, Equiv.apply_symm_apply]
  exact AxisTuple.select_merge_right
    checked.plan.valid_normalized.inputAxes_nodup
    (checked.outputCoordEquiv outputCoordinate)
    reducedCoordinate

/--
Compute the row-major input index selected by one output coordinate and one
flat reduced-axis coordinate.
-/
def inputFlatIndex
    (checked : Transform kind)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedFlatIndex : Fin (Shape.size checked.reductionShape)) :
    Fin (Shape.size checked.plan.normalized.inputShape) :=
  Coord.linearize <|
    inputCoord checked outputCoordinate
      (AxisTuple.coordEquiv checked.plan.axisLength checked.reducedAxes <|
        Coord.unlinearize reducedFlatIndex)

/--
The entry of one reduction fiber at a flat removed-axis index, read through a flat scalar reader.

`values`, `foldl` and `foldlNonempty` enumerate a fiber through this one reader, so every
reduction executor reads its input the same way.
-/
abbrev entry {α : Type u}
    (checked : Transform kind)
    (read :
      Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedFlatIndex : Fin (Shape.size checked.reductionShape)) : α :=
  read (inputFlatIndex checked outputCoordinate reducedFlatIndex)

/--
Collect exactly the input values belonging to one output coordinate through a
flat scalar reader.

The executable enumeration uses the row-major flat index of the removed-axis
shape. This avoids constructing the generic `Fintype` instance for a
dependent function tuple at every output coordinate.
-/
def values {α : Type u}
    (checked : Transform kind)
    (read :
      Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape) : Multiset α :=
  (Finset.univ :
      Finset (Fin (Shape.size checked.reductionShape))).val.map
    (entry checked read outputCoordinate)

/--
Fold one reduction fiber without materializing its value multiset.

The traversal is the same row-major enumeration used by `values`.
The enumeration itself keeps an accumulator rather than a collection of
scalars. An arbitrary `step` may still allocate or retain values in that
accumulator.
-/
def foldl {α : Type u} {β : Type v}
    (step : β → α → β) (initial : β)
    (checked : Transform kind)
    (read :
      Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape) : β :=
  Fin.foldl
    (Shape.size checked.reductionShape)
    (fun total reducedFlatIndex =>
      step total <| entry checked read outputCoordinate reducedFlatIndex)
    initial

/--
Fold a nonempty reduction fiber from its first row-major value.

Starting from an actual tensor entry avoids inventing sentinel values for
operations such as minimum and maximum. The remaining entries are visited in
the same order as `foldl`, so a step whose result depends on operand
order still has a fully specified result.
-/
def foldlNonempty {α : Type u}
    (step : α → α → α)
    (checked : Transform kind)
    (hPositive : 0 < checked.reductionFiberSize)
    (read :
      Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape) : α :=
  have hReducedShape : 0 < Shape.size checked.reductionShape := by
    simpa using hPositive
  Fin.foldl (Shape.size checked.reductionShape - 1)
    (fun total reducedFlatIndex =>
      step total <| entry checked read outputCoordinate
        ⟨reducedFlatIndex.val + 1, by omega⟩)
    (entry checked read outputCoordinate ⟨0, hReducedShape⟩)

/--
Direct fiber folding agrees with the order-independent fold of the fiber's value multiset, through
every reader.
-/
private theorem foldl_eq {α : Type u} {β : Type v}
    (step : β → α → β) [RightCommutative step] (initial : β)
    (checked : Transform kind)
    (read :
      Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    foldl step initial checked read outputCoordinate =
      Multiset.foldl step initial (values checked read outputCoordinate) := by
  unfold foldl values
  rw [Fin.foldl_eq_foldl_finRange, Finset.val_univ_fin, Multiset.map_coe,
    Multiset.coe_foldl, List.foldl_map]

/-- Direct reconstruction is the inverse of the semantic fiber equivalence. -/
private theorem inputCoord_eq_symm
    (checked : Transform .reduce)
    (outputCoordinate : Coord checked.plan.outputShape)
    (reducedCoordinate :
      AxisTuple checked.plan.axisLength checked.reducedAxes) :
    inputCoord checked outputCoordinate reducedCoordinate =
      ((checked.reductionFiberEquiv outputCoordinate).symm
        reducedCoordinate).1 := by
  let projection :=
    checked.outputOfInput <|
      checked.output_subset_of_reduce
  let candidate : Tensor.Fiber projection outputCoordinate :=
    ⟨inputCoord checked outputCoordinate reducedCoordinate,
      outputOfInput_inputCoord checked outputCoordinate
        reducedCoordinate⟩
  have hCandidate :
      checked.reductionFiberEquiv outputCoordinate candidate =
        reducedCoordinate := by
    rw [checked.reductionFiberEquiv_apply outputCoordinate]
    exact
      select_inputCoord checked outputCoordinate
        reducedCoordinate
  have hCandidateEq :
      candidate =
        (checked.reductionFiberEquiv outputCoordinate).symm
          reducedCoordinate := by
    apply (checked.reductionFiberEquiv outputCoordinate).injective
    rw [hCandidate]
    simpa [Transform.reducedAxes] using
      ((checked.reductionFiberEquiv outputCoordinate).apply_symm_apply
        reducedCoordinate).symm
  exact congrArg Subtype.val hCandidateEq

/--
Through `inputTensor`'s own storage, the fiber entries listed in row-major order are the
independent ordered fiber list.
-/
private theorem ofFn_entry {α : Type u} [Storage α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    List.ofFn (entry checked inputTensor.getFlat outputCoordinate) =
      Semantics.orderedReductionValues checked inputTensor
        outputCoordinate := by
  unfold Semantics.orderedReductionValues
  rw [List.ofFn_inj]
  funext reducedFlatIndex
  exact congrArg inputTensor <|
    inputCoord_eq_symm checked outputCoordinate _

/--
A fold over every index after zero is the left fold of the tail of `List.ofFn`.

The lemma isolates the finite-index bookkeeping of nonempty reductions and needs no algebraic
property of `step`.
-/
private theorem foldl_ofFn_tail {α : Type u} {n : Nat}
    (step : α → α → α) (value : Fin (n + 1) → α) :
    Fin.foldl n (fun total index => step total (value index.succ)) (value 0) =
      (List.ofFn value).tail.foldl step
        ((List.ofFn value).head (by simp)) := by
  have htail :
      (List.ofFn value).tail =
        List.ofFn (fun index => value index.succ) := by
    rw [List.ofFn_succ]
    rfl
  have hhead :
      (List.ofFn value).head (by simp) = value 0 := by
    rw [List.head_ofFn]
    congr
  rw [htail, hhead, Fin.foldl_eq_foldl_finRange, List.ofFn_eq_map,
    List.foldl_map]

/--
Positive finite ranges are successor ranges, so the tail-fold identity applies
without exposing a predecessor in callers.
-/
private theorem foldl_ofFn_tail_of_pos {α : Type u} {n : Nat}
    (hPositive : 0 < n) (step : α → α → α) (value : Fin n → α) :
    Fin.foldl (n - 1)
        (fun total index =>
          step total (value ⟨index.val + 1, by omega⟩))
        (value ⟨0, hPositive⟩) =
      (List.ofFn value).tail.foldl step
        ((List.ofFn value).head
          (by simpa using Nat.ne_of_gt hPositive)) := by
  obtain ⟨n, rfl⟩ :=
    Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hPositive)
  have hZero : (⟨0, hPositive⟩ : Fin n.succ) = 0 := Fin.ext rfl
  rw [hZero]
  simpa only [Nat.succ_sub_one, Fin.succ] using
    foldl_ofFn_tail step value

/-- Equal nonempty lists have equal first-value left folds. -/
private theorem foldl_tail_head_congr {α : Type u}
    (step : α → α → α) {leftValues rightValues : List α}
    (hValues : leftValues = rightValues)
    (hLeft : leftValues ≠ []) (hRight : rightValues ≠ []) :
    leftValues.tail.foldl step (leftValues.head hLeft) =
      rightValues.tail.foldl step (rightValues.head hRight) := by
  subst rightValues
  rfl

/--
The direct accumulator loop visits the independent ordered fiber list exactly
from left to right.
-/
private theorem foldl_eq_ordered
    {α : Type u} {β : Type v} [Storage α]
    (step : β → α → β) (initial : β)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    foldl step initial checked inputTensor.getFlat outputCoordinate =
      (Semantics.orderedReductionValues checked inputTensor
        outputCoordinate).foldl step initial := by
  unfold foldl
  rw [Fin.foldl_eq_foldl_finRange, ← ofFn_entry checked, List.ofFn_eq_map,
    List.foldl_map]

/--
The nonempty direct loop starts from the first ordered fiber value and folds
the remaining values from left to right.
-/
private theorem foldlNonempty_eq_ordered
    {α : Type u} [Storage α]
    (step : α → α → α)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    foldlNonempty step checked hPositive inputTensor.getFlat outputCoordinate =
      let values :=
        Semantics.orderedReductionValues checked inputTensor
          outputCoordinate
      values.tail.foldl step <|
        values.head <|
          Semantics.orderedReductionValues_ne_nil checked hPositive
            inputTensor outputCoordinate := by
  have hReducedShape : 0 < Shape.size checked.reductionShape := by
    simpa using hPositive
  let value := entry checked inputTensor.getFlat outputCoordinate
  unfold foldlNonempty
  change
    Fin.foldl (Shape.size checked.reductionShape - 1)
        (fun total reducedFlatIndex =>
          step total (value ⟨reducedFlatIndex.val + 1, by omega⟩))
        (value ⟨0, hReducedShape⟩) =
      _
  calc
    _ =
        (List.ofFn value).tail.foldl step
          ((List.ofFn value).head
            (by simpa using Nat.ne_of_gt hReducedShape)) :=
      foldl_ofFn_tail_of_pos hReducedShape step value
    _ = _ :=
      foldl_tail_head_congr step
        (ofFn_entry checked inputTensor outputCoordinate) _ _

/--
The fused removed-axis enumeration gives the same multiset as the independent
semantic input fiber.
-/
private theorem values_eq {α : Type u} [Storage α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    values checked inputTensor.getFlat outputCoordinate =
      Tensor.Fiber.values
        (checked.outputOfInput <|
          checked.output_subset_of_reduce)
        outputCoordinate inputTensor := by
  let reducedShape := checked.reductionShape
  let reducedCoordinateEquiv :
      Fin (Shape.size reducedShape) ≃
        AxisTuple checked.plan.axisLength checked.reducedAxes :=
    (Coord.equivFin reducedShape).symm.trans <|
      AxisTuple.coordEquiv checked.plan.axisLength checked.reducedAxes
  let fiberEquiv :
      Tensor.Fiber
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputCoordinate ≃
        AxisTuple checked.plan.axisLength checked.reducedAxes :=
    checked.reductionFiberEquiv outputCoordinate
  unfold values Tensor.Fiber.values
  calc
    (Finset.univ :
        Finset (Fin (Shape.size reducedShape))).val.map
          (fun reducedFlatIndex =>
            inputTensor
              (inputCoord checked outputCoordinate
                (reducedCoordinateEquiv reducedFlatIndex))) =
        ((Finset.univ :
          Finset (Fin (Shape.size reducedShape))).val.map
            reducedCoordinateEquiv).map
          (fun reducedCoordinate =>
            inputTensor
              (inputCoord checked outputCoordinate
                reducedCoordinate)) := by
      simp only [Multiset.map_map, Function.comp_apply]
    _ =
        (Finset.univ :
          Finset
            (AxisTuple checked.plan.axisLength
              checked.reducedAxes)).val.map
          (fun reducedCoordinate =>
            inputTensor
              (inputCoord checked outputCoordinate
                reducedCoordinate)) := by
      rw [Multiset.map_univ_val_equiv reducedCoordinateEquiv]
    _ =
        (Finset.univ :
          Finset
            (AxisTuple checked.plan.axisLength checked.reducedAxes)).val.map
          (fun reducedCoordinate =>
            inputTensor (fiberEquiv.symm reducedCoordinate).1) := by
      apply Multiset.map_congr rfl
      intro reducedCoordinate _
      rw [inputCoord_eq_symm checked
        outputCoordinate reducedCoordinate]
    _ =
        ((Finset.univ :
          Finset
            (AxisTuple checked.plan.axisLength
              checked.reducedAxes)).val.map fiberEquiv.symm).map
          (fun inputCoordinate => inputTensor inputCoordinate.1) := by
      simp only [Multiset.map_map, Function.comp_apply]
    _ =
        (Finset.univ :
          Finset
            (Tensor.Fiber
              (checked.outputOfInput <|
                checked.output_subset_of_reduce)
              outputCoordinate)).val.map
          (fun inputCoordinate => inputTensor inputCoordinate.1) := by
      rw [Multiset.map_univ_val_equiv fiberEquiv.symm]

end Reduction

open Lowering.Reduction

/--
Execute a checked reduction with one final output allocation.

The aggregate receives one value for every assignment of the removed axes.
Its result type may differ from the input scalar type, and its empty-multiset
value determines empty-fiber behavior. The input is read through `read`, by
default `inputTensor`'s own storage, and `hRead` proves that `read` reads
`inputTensor`.
-/
def reduce {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : Multiset α → β)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α :=
      inputTensor.getFlat)
    (_hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex := by
      intro _; rfl) :
    checked.OutputTensor β :=
  Tensor.ofFlatFn fun flatIndex =>
    aggregate (values checked read (Coord.unlinearize flatIndex))

/--
Fused native reduction equals the independent coordinate-fiber denotation for
every multiset aggregate, checked reduction plan, input tensor and reader.
-/
@[grind =, einops =, einops_simps] theorem reduce_eq_denoteReduce {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : Multiset α → β)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduce aggregate checked inputTensor read hRead =
      Semantics.denoteReduce aggregate checked inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simpa [reduce, Semantics.denoteReduce, Tensor.reduceFibers] using
    congrArg aggregate
      (values_eq checked inputTensor outputCoordinate)

namespace Reduction

/-- The fused reduction enumerates exactly the certified number of fiber values. -/
theorem values_card {α : Type u}
    (checked : Transform kind)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (outputCoordinate : Coord checked.plan.outputShape) :
    (values checked read outputCoordinate).card =
      checked.reductionFiberSize := by
  simp only [values, Multiset.card_map,
    Finset.card_val, Finset.card_univ, Fintype.card_fin,
    checked.reductionShape_size]

end Reduction

/--
Reduce every fiber through one accumulator loop and one scalar finalizer.

The finalizer also receives the certified fiber cardinality, which supports cardinality-dependent
reductions such as the arithmetic mean without a multiset built only to count entries. `read` and
`hRead` are those of `reduce`.
-/
def reduceFold {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) (initial : β)
    (finish : β → Nat → γ)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α :=
      inputTensor.getFlat)
    (_hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex := by
      intro _; rfl) :
    checked.OutputTensor γ :=
  Tensor.ofFlatFn fun flatIndex =>
    finish
      (foldl step initial checked read (Coord.unlinearize flatIndex))
      checked.reductionFiberSize

/--
Reduce every nonempty fiber from its first row-major value.

The executor folds the entries in row-major order and builds no multiset, so it suits ordered
binary operations whose result may depend on traversal order. `read` and `hRead` are those of
`reduce`.
-/
def reduceNonemptyFold {α : Type u} [Storage α]
    (step : α → α → α)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α :=
      inputTensor.getFlat)
    (_hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex := by
      intro _; rfl) :
    checked.OutputTensor α :=
  Tensor.ofFlatFn fun flatIndex =>
    foldlNonempty step checked hPositive read (Coord.unlinearize flatIndex)

/--
A fold reduction does not depend on its reader: through every reader of `inputTensor` it is the
reduction through `inputTensor`'s own storage.
-/
theorem reduceFold_congr
    {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) (initial : β)
    (finish : β → Nat → γ)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold step initial finish checked inputTensor read hRead =
      reduceFold step initial finish checked inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  rfl

/--
The direct accumulator executor implements the independent row-major ordered
reduction denotation for every scalar operation and reader.

In particular, this theorem requires no associativity or commutativity and is
therefore suitable for IEEE floating-point arithmetic.
-/
@[grind =, einops =, einops_simps] theorem reduceFold_eq_denoteOrderedReduce
    {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) (initial : β) (finish : β → Nat → γ)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold step initial finish checked inputTensor read hRead =
      Semantics.denoteOrderedReduce step initial finish checked
        inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simp only [reduceFold, Tensor.get_ofFlatFn,
    Coord.unlinearize_linearize, Semantics.denoteOrderedReduce,
    Tensor.get_ofCoordFn]
  rw [foldl_eq_ordered step initial checked]

/--
The direct first-value executor implements the independent ordered nonempty
reduction denotation for every binary scalar operation and reader.
-/
@[grind =, einops =, einops_simps] theorem reduceNonemptyFold_eq_denoteOrderedReduceNonempty
    {α : Type u} [Storage α]
    (step : α → α → α)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceNonemptyFold step checked hPositive inputTensor read hRead =
      Semantics.denoteOrderedReduceNonempty step checked hPositive
        inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simp only [reduceNonemptyFold, Tensor.get_ofFlatFn,
    Coord.unlinearize_linearize, Semantics.denoteOrderedReduceNonempty,
    Tensor.get_ofCoordFn]
  exact foldlNonempty_eq_ordered step checked
    hPositive inputTensor outputCoordinate

/--
The direct accumulator executor implements any multiset aggregate that
factors through an order-independent left fold and the multiset cardinality.
-/
theorem reduceFold_eq_denoteReduce
    {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) [RightCommutative step] (initial : β)
    (finish : β → Nat → γ) (aggregate : Multiset α → γ)
    (hAggregate :
      ∀ values,
        aggregate values =
          finish (Multiset.foldl step initial values) values.card)
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold step initial finish checked inputTensor read hRead =
      Semantics.denoteReduce aggregate checked inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simp only [reduceFold, Tensor.get_ofFlatFn,
    Coord.unlinearize_linearize, Semantics.denoteReduce, Tensor.reduceFibers,
    Tensor.get_ofCoordFn]
  rw [foldl_eq, ← values_card checked inputTensor.getFlat,
    ← hAggregate]
  exact congrArg aggregate <|
    values_eq checked inputTensor outputCoordinate

/--
The accumulator executor also implements nonempty aggregates that factor
through an order-independent fold and the certified fiber cardinality.
-/
theorem reduceFold_eq_denoteReduceNonempty
    {α : Type u} {β : Type v} {γ : Type w}
    [Storage α] [Storage γ]
    (step : β → α → β) [RightCommutative step] (initial : β)
    (finish : β → Nat → γ)
    (aggregate : (values : Multiset α) → values ≠ 0 → γ)
    (hAggregate :
      ∀ values hValues,
        aggregate values hValues =
          finish (Multiset.foldl step initial values) values.card)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold step initial finish checked inputTensor read hRead =
      Semantics.denoteReduceNonempty aggregate checked hPositive
        inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simp only [reduceFold, Tensor.get_ofFlatFn,
    Coord.unlinearize_linearize, Semantics.denoteReduceNonempty,
    Tensor.reduceFibersNonempty, Tensor.get_ofCoordFn]
  rw [foldl_eq, ← values_card checked inputTensor.getFlat]
  change
    finish
        (Multiset.foldl step initial
          (Lowering.Reduction.values checked inputTensor.getFlat outputCoordinate))
        (Lowering.Reduction.values checked inputTensor.getFlat outputCoordinate).card =
      aggregate
        (Tensor.Fiber.values
          (checked.outputOfInput <|
            checked.output_subset_of_reduce)
          outputCoordinate inputTensor) _
  have hValues :
      Lowering.Reduction.values checked inputTensor.getFlat outputCoordinate ≠ 0 :=
    Multiset.card_pos.mp <| by
      rw [values_card checked inputTensor.getFlat outputCoordinate]
      exact hPositive
  rw [← hAggregate _ hValues]
  exact Tensor.nonemptyAggregate_congr aggregate
    (values_eq checked inputTensor outputCoordinate) _ _

/-- Additive reduction executes as one direct scalar fold per output entry. -/
@[grind =, einops =, einops_simps] theorem reduceFold_sum {α : Type u}
    [Storage α] [AddCommMonoid α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold (· + ·) 0 (fun total _ => total)
        checked inputTensor read hRead =
      Semantics.denoteReduce Multiset.sum checked inputTensor := by
  exact reduceFold_eq_denoteReduce
    (fun total value => total + value) 0
    (fun total _ => total) Multiset.sum
    (fun values => Multiset.sum_eq_foldl values)
    checked inputTensor read hRead

/-- Multiplicative reduction executes as one direct scalar fold per output entry. -/
@[grind =, einops =, einops_simps] theorem reduceFold_prod {α : Type u}
    [Storage α] [CommMonoid α]
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold (· * ·) 1 (fun total _ => total)
        checked inputTensor read hRead =
      Semantics.denoteReduce Multiset.prod checked inputTensor := by
  exact reduceFold_eq_denoteReduce
    (fun total value => total * value) 1
    (fun total _ => total) Multiset.prod
    (fun values => Multiset.prod_eq_foldl values)
    checked inputTensor read hRead

/-- Boolean disjunction reduction executes without constructing a multiset. -/
@[grind =, einops =, einops_simps] theorem reduceFold_any
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor Bool)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → Bool)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold Bool.or false (fun total _ => total)
        checked inputTensor read hRead =
      Semantics.denoteReduce Reduction.any checked inputTensor := by
  exact reduceFold_eq_denoteReduce Bool.or false
    (fun total _ => total) Reduction.any
    (fun values => Multiset.fold_eq_foldl Bool.or false values)
    checked inputTensor read hRead

/-- Boolean conjunction reduction executes without constructing a multiset. -/
@[grind =, einops =, einops_simps] theorem reduceFold_all
    (checked : Transform .reduce)
    (inputTensor : checked.InputTensor Bool)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → Bool)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold Bool.and true (fun total _ => total)
        checked inputTensor read hRead =
      Semantics.denoteReduce Reduction.all checked inputTensor := by
  exact reduceFold_eq_denoteReduce Bool.and true
    (fun total _ => total) Reduction.all
    (fun values => Multiset.fold_eq_foldl Bool.and true values)
    checked inputTensor read hRead

/--
Over nonempty fibers, exact mean reduction accumulates the sum in one fold and divides once by
the certified fiber cardinality.
-/
@[grind =, einops =, einops_simps] theorem reduceFold_mean
    {α : Type u} [Storage α] [DivisionRing α] [CharZero α]
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceFold (· + ·) 0
        (fun total cardinality => total / (cardinality : α))
        checked inputTensor read hRead =
      Semantics.denoteReduceNonempty Reduction.mean checked hPositive
        inputTensor := by
  exact reduceFold_eq_denoteReduceNonempty
    (fun total value => total + value) 0
    (fun total cardinality => total / (cardinality : α))
    Reduction.mean
    (fun values _ => by
      simp only [Reduction.mean, Multiset.sum_eq_foldl])
    checked hPositive inputTensor read hRead

/--
Execute a reduction whose aggregate is defined only for nonempty multisets,
using the same single-allocation fused kernel. `read` and `hRead` are those of `reduce`.
-/
def reduceNonempty {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : (values : Multiset α) → values ≠ 0 → β)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α :=
      inputTensor.getFlat)
    (_hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex := by
      intro _; rfl) :
    checked.OutputTensor β :=
  Tensor.ofFlatFn fun flatIndex =>
    let outputCoordinate := Coord.unlinearize flatIndex
    aggregate (values checked read outputCoordinate) <| Multiset.card_pos.mp <| by
      rw [values_card checked read outputCoordinate]
      exact hPositive

/--
Fused nonempty reduction equals its independent coordinate-fiber denotation for every nonempty
aggregate, checked reduction plan, input tensor and reader.
-/
@[grind =, einops =, einops_simps] theorem reduceNonempty_eq_denoteReduceNonempty
    {α : Type u} {β : Type v}
    [Storage α] [Storage β]
    (aggregate : (values : Multiset α) → values ≠ 0 → β)
    (checked : Transform .reduce)
    (hPositive : 0 < checked.reductionFiberSize)
    (inputTensor : checked.InputTensor α)
    (read : Fin (Shape.size checked.plan.normalized.inputShape) → α)
    (hRead : ∀ inputIndex, read inputIndex = inputTensor.getFlat inputIndex) :
    reduceNonempty aggregate checked hPositive inputTensor read hRead =
      Semantics.denoteReduceNonempty aggregate checked hPositive
        inputTensor := by
  obtain rfl : read = inputTensor.getFlat := funext hRead
  ext outputCoordinate
  simp only [reduceNonempty, Tensor.get_ofFlatFn,
    Coord.unlinearize_linearize, Semantics.denoteReduceNonempty,
    Tensor.reduceFibersNonempty, Tensor.get_ofCoordFn]
  exact Tensor.nonemptyAggregate_congr aggregate
    (values_eq checked inputTensor outputCoordinate) _ _

end Lowering

end TorchLean.Einops

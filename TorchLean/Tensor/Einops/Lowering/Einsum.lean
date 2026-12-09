/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Semantics.Einsum
public import TorchLean.Tensor.Reduce.ReduceOrder

/-!
# Fused native lowering for einsum

A checked einsum allocates no intermediate tensors. For each output entry, the executable
reference takes five steps.

1. It enumerates coordinates of the contracted logical axes alone.
2. It evaluates a precompiled row-major stride plan for each operand.
3. It reads every operand from its storage, with diagonal selection and singleton broadcasting
   already encoded by that plan.
4. It multiplies the operand values in source order.
5. It sums those products into the output entry, or stores the product itself when no axis is
   contracted.

No broadcast, pointwise-product, permutation, or contraction tensor is materialized. The
independent product tensor lives in the semantics module, and the lowering module holds only
the executable flat-index plan and its correctness bridge.

The executable loops need only addition, multiplication, and the scalar
literals zero and one. Their row-major order is part of the program, which
makes the same kernel available to IEEE floating-point types without
installing false algebraic instances. Stronger correctness theorems recover
the order-independent `Tensor.push` fiber sum whenever addition forms a
commutative monoid. Operand products retain their source order. `einsum` takes
a reduction order (`Tensor.ReduceOrder`) as its last argument, the left fold by
default; another order adds the products of an output entry with that order's
tree (`einsum.contraction`).

## References

The broadcast, ordered product, axis permutation, and reduction stages follow
the contraction behavior of einops v0.8.2 at commit
`8e911db71f2e693a0c434b041180388c685ed06f`.
-/

@[expose] public section

namespace TorchLean.Einops

universe u

namespace Einsum
open scoped BigOperators
open TorchLean.Shape (Coord)

/-- Contracted axes inherit duplicate-freedom from the checked global axis list. -/
theorem contractedAxes_nodup (checked : Einsum) :
    checked.contractedAxes.Nodup :=
  checked.globalAxes_nodup.filter _

end Einsum

namespace Lowering
open scoped BigOperators
open Shape (Coord)

/-- No contracted axis occurs in the output. -/
private theorem contractedAxes_disjoint_output
    (checked : Einsum) :
    ∀ ⦃axis⦄,
      axis ∈ checked.contractedAxes →
        axis ∉ checked.outputAxes := by
  intro axis hAxis
  have hAbsent := (List.mem_filter.mp hAxis).2
  simpa using hAbsent

/-!
## Verified flat indexing

The fused kernel compiles each operand's named axes to a short list of ordinary triples. Each
triple holds a flag for whether the coordinate comes from the output or the contraction
coordinate, the position of that logical axis in its source coordinate, and the operand's
physical row-major stride.

Singleton physical dimensions contribute no term, so evaluation performs only coordinate
projection, multiplication, addition, and one array read. The helper theorems prove that this
arithmetic index is the linearization of `inputOfGlobal`, and every shape and
broadcasting proof is erased from generated code.
-/

/-- Read one component of a shape coordinate by its zero-based axis position. -/
def coordinateAt : (shape : Shape) → Coord shape → Nat → Nat
  | [], _, _ => 0
  | _ :: _, coordinate, 0 => coordinate.1.val
  | _ :: tailShape, coordinate, axisPosition + 1 =>
      coordinateAt tailShape coordinate.2 axisPosition

/-- Direct coordinate projection returns the matching named-axis coordinate. -/
private theorem coordinateAt_axisTuple {ι : Type*}
    (length : ι → Nat) :
    ∀ (axes : List ι)
      (coordinate : Coord (axes.map length))
      (axisPosition : Fin axes.length),
      coordinateAt (axes.map length) coordinate axisPosition.val =
        ((AxisTuple.coordEquiv length axes coordinate)
          axisPosition).val := by
  intro axes
  induction axes with
  | nil =>
      intro coordinate axisPosition
      exact Fin.elim0 axisPosition
  | cons axis axes inductionHypothesis =>
      intro coordinate axisPosition
      refine Fin.cases ?_ (fun tailPosition => ?_) axisPosition
      · rfl
      · exact inductionHypothesis coordinate.2 tailPosition

/--
Compile physical operand axes to source-position and input-stride triples.

The plan contains one entry per nonsingleton physical axis. Omitting singleton
dimensions removes their index terms from the scalar loop. Whether plan
construction is shared across output entries depends on the calling executor.
-/
def indexPlan {ι : Type*} [BEq ι] [LawfulBEq ι]
    (outputAxes contractedAxes : List ι) :
    (inputAxes : List ι) → Shape → List (Bool × Nat × Nat)
  | [], _ => []
  | _ :: _, [] => []
  | axis :: inputAxes, physicalLength :: inputShape =>
      let remainingPlan :=
        indexPlan outputAxes contractedAxes inputAxes inputShape
      if physicalLength = 1 then
        remainingPlan
      else if axis ∈ outputAxes then
        (true, outputAxes.idxOf axis, Shape.size inputShape) :: remainingPlan
      else
        (false, contractedAxes.idxOf axis, Shape.size inputShape) :: remainingPlan

/--
Read one logical axis coordinate from the output index or the contracted index
according to whether that axis survives the contraction.
-/
private def plannedCoord {ι : Type*} [BEq ι] [LawfulBEq ι]
    (outputAxes contractedAxes : List ι)
    (length : ι → Nat)
    (outputCoordinate : Coord (outputAxes.map length))
    (contractionCoordinate : Coord (contractedAxes.map length))
    (axis : ι) : Nat :=
  if axis ∈ outputAxes then
    coordinateAt (outputAxes.map length)
      outputCoordinate (outputAxes.idxOf axis)
  else
    coordinateAt (contractedAxes.map length)
      contractionCoordinate (contractedAxes.idxOf axis)

/-- Evaluate one compiled operand plan to its physical row-major array index. -/
def evalPlan
    (outputShape contractedShape : Shape)
    (outputCoordinate : Coord outputShape)
    (contractionCoordinate : Coord contractedShape) :
    List (Bool × Nat × Nat) → Nat
  | [] => 0
  | (fromOutput, sourcePosition, inputStride) :: remainingPlan =>
      let sourceCoordinate :=
        if fromOutput then
          coordinateAt outputShape outputCoordinate sourcePosition
        else
          coordinateAt contractedShape contractionCoordinate sourcePosition
      evalPlan outputShape contractedShape
          outputCoordinate contractionCoordinate remainingPlan +
        inputStride * sourceCoordinate

/--
Proof-only model of physical row-major linearization after singleton
broadcasting.
-/
private def broadcastIndex :
    (physicalShape logicalShape : Shape) → Coord logicalShape → Nat
  | [], _, _ => 0
  | _ :: _, [], _ => 0
  | physicalLength :: physicalShape, _ :: logicalShape, coordinates =>
      broadcastIndex physicalShape logicalShape coordinates.2 +
        if physicalLength = 1 then 0
        else Shape.size physicalShape * coordinates.1.val

/-- Evaluating a compiled index plan agrees with its recursive broadcast model. -/
private theorem evalPlan_eq_broadcastIndex
    {ι : Type*} [BEq ι] [LawfulBEq ι]
    (outputAxes contractedAxes : List ι)
    (length : ι → Nat)
    (outputCoordinate : Coord (outputAxes.map length))
    (contractionCoordinate : Coord (contractedAxes.map length)) :
    ∀ (inputAxes : List ι) (inputShape : Shape)
      (coordinates : Coord (inputAxes.map length)),
      (∀ position,
        plannedCoord outputAxes contractedAxes length
            outputCoordinate contractionCoordinate
            (inputAxes.get position) =
          ((AxisTuple.coordEquiv length inputAxes coordinates)
            position).val) →
      evalPlan
          (outputAxes.map length) (contractedAxes.map length)
          outputCoordinate contractionCoordinate
          (indexPlan outputAxes contractedAxes inputAxes inputShape) =
        broadcastIndex inputShape (inputAxes.map length) coordinates := by
  intro inputAxes
  induction inputAxes with
  | nil =>
      intro inputShape coordinates hCoordinates
      cases inputShape <;> cases coordinates <;> rfl
  | cons axis inputAxes inductionHypothesis =>
      intro inputShape coordinates hCoordinates
      rcases coordinates with ⟨headCoordinate, tailCoordinate⟩
      cases inputShape with
      | scalar =>
          simp [indexPlan, evalPlan,
            broadcastIndex]
      | dim physicalLength inputShape =>
          have hHead :
              plannedCoord outputAxes contractedAxes length
                  outputCoordinate contractionCoordinate axis =
                headCoordinate.val :=
            hCoordinates (0 : Fin (axis :: inputAxes).length)
          have hTail :
              ∀ position,
                plannedCoord outputAxes contractedAxes length
                    outputCoordinate contractionCoordinate
                    (inputAxes.get position) =
                  ((AxisTuple.coordEquiv length inputAxes tailCoordinate)
                    position).val := by
            intro position
            exact hCoordinates position.succ
          have hRemaining :=
            inductionHypothesis inputShape tailCoordinate hTail
          change _ =
            broadcastIndex (physicalLength :: inputShape)
              (length axis :: inputAxes.map length)
              (headCoordinate, tailCoordinate)
          by_cases hSingleton : physicalLength = 1
          · simpa [indexPlan,
              broadcastIndex, hSingleton] using hRemaining
          · by_cases hOutput : axis ∈ outputAxes
            · simpa [indexPlan,
                evalPlan, broadcastIndex, hSingleton,
                hOutput, plannedCoord] using
                congrArg₂ Nat.add hRemaining
                  (congrArg (Shape.size inputShape * ·) hHead)
            · simpa [indexPlan,
                evalPlan, broadcastIndex, hSingleton,
                hOutput, plannedCoord] using
                congrArg₂ Nat.add hRemaining
                  (congrArg (Shape.size inputShape * ·) hHead)

/-- The recursive broadcast model equals linearization after coordinate broadcasting. -/
private theorem broadcastIndex_eq_linearize
    (physicalShape logicalShape : Shape)
    (hShape :
      List.Forall₂
        (fun physicalLength logicalLength =>
          physicalLength = logicalLength ∨ physicalLength = 1)
        physicalShape logicalShape)
    (coordinates : Coord logicalShape) :
    broadcastIndex physicalShape logicalShape coordinates =
      (Coord.linearize (Tensor.broadcastSource _ (Shape.BroadcastDims.sameRank hShape)
        coordinates)).val := by
  induction hShape with
  | nil =>
      cases coordinates
      rfl
  | @cons physicalLength logicalLength physicalShape logicalShape
      hLength hTail inductionHypothesis =>
      rcases coordinates with ⟨headCoordinate, tailCoordinate⟩
      rw [Tensor.broadcastSource_sameRank_cons (.cons hLength hTail)]
      by_cases hSingleton : physicalLength = 1
      · subst physicalLength
        simp [broadcastIndex, inductionHypothesis tailCoordinate]
      · simp [broadcastIndex, hSingleton, inductionHypothesis tailCoordinate]

/-- An axis found in the left list reads its value from the left appended tuple. -/
private theorem append_idxOf_left_val {ι : Type*} [BEq ι] [LawfulBEq ι]
    {length : ι → Nat} {left right : List ι}
    (hLeft : left.Nodup)
    (leftCoordinate : AxisTuple length left)
    (rightCoordinate : AxisTuple length right)
    {axis : ι} (hAxis : axis ∈ left) :
    ((AxisTuple.append left leftCoordinate rightCoordinate)
      ⟨(left ++ right).idxOf axis,
        List.idxOf_lt_length_iff.mpr
          (List.mem_append_left right hAxis)⟩).val =
      (leftCoordinate
        ⟨left.idxOf axis, List.idxOf_lt_length_iff.mpr hAxis⟩).val := by
  let leftIndex : Fin left.length :=
    ⟨left.idxOf axis, List.idxOf_lt_length_iff.mpr hAxis⟩
  have hGet : left.get leftIndex = axis :=
    List.idxOf_get leftIndex.isLt
  let selectedIndex : Fin (left ++ right).length :=
    ⟨(left ++ right).idxOf (left.get leftIndex),
      List.idxOf_lt_length_iff.mpr
        (List.mem_append_left right (List.get_mem left leftIndex))⟩
  let canonicalIndex : Fin (left ++ right).length :=
    ⟨(left ++ right).idxOf axis,
      List.idxOf_lt_length_iff.mpr
        (List.mem_append_left right hAxis)⟩
  have hSelectedIndex : selectedIndex = canonicalIndex := by
    apply Fin.ext
    simp only [selectedIndex, canonicalIndex, hGet]
  have hRecovered :=
    congrArg (fun coordinates => (coordinates leftIndex).val)
      (AxisTuple.select_append_left hLeft leftCoordinate rightCoordinate)
  change
    ((AxisTuple.append left leftCoordinate rightCoordinate)
        selectedIndex).val =
      (leftCoordinate leftIndex).val at hRecovered
  change
    ((AxisTuple.append left leftCoordinate rightCoordinate)
        canonicalIndex).val =
      (leftCoordinate leftIndex).val
  rw [← hSelectedIndex]
  exact hRecovered

/-- A right-only axis reads its value from the right appended tuple. -/
private theorem append_idxOf_right_val {ι : Type*} [BEq ι] [LawfulBEq ι]
    {length : ι → Nat} {left right : List ι}
    (hRight : right.Nodup)
    (hDisjoint : ∀ axis, axis ∈ left → axis ∉ right)
    (leftCoordinate : AxisTuple length left)
    (rightCoordinate : AxisTuple length right)
    {axis : ι} (hAxis : axis ∈ right) :
    ((AxisTuple.append left leftCoordinate rightCoordinate)
      ⟨(left ++ right).idxOf axis,
        List.idxOf_lt_length_iff.mpr
          (List.mem_append_right left hAxis)⟩).val =
      (rightCoordinate
        ⟨right.idxOf axis, List.idxOf_lt_length_iff.mpr hAxis⟩).val := by
  let rightIndex : Fin right.length :=
    ⟨right.idxOf axis, List.idxOf_lt_length_iff.mpr hAxis⟩
  have hGet : right.get rightIndex = axis :=
    List.idxOf_get rightIndex.isLt
  let selectedIndex : Fin (left ++ right).length :=
    ⟨(left ++ right).idxOf (right.get rightIndex),
      List.idxOf_lt_length_iff.mpr
        (List.mem_append_right left (List.get_mem right rightIndex))⟩
  let canonicalIndex : Fin (left ++ right).length :=
    ⟨(left ++ right).idxOf axis,
      List.idxOf_lt_length_iff.mpr
        (List.mem_append_right left hAxis)⟩
  have hSelectedIndex : selectedIndex = canonicalIndex := by
    apply Fin.ext
    simp only [selectedIndex, canonicalIndex, hGet]
  have hRecovered :=
    congrArg (fun coordinates => (coordinates rightIndex).val)
      (AxisTuple.select_append_right hRight hDisjoint
        leftCoordinate rightCoordinate)
  change
    ((AxisTuple.append left leftCoordinate rightCoordinate)
        selectedIndex).val =
      (rightCoordinate rightIndex).val at hRecovered
  change
    ((AxisTuple.append left leftCoordinate rightCoordinate)
        canonicalIndex).val =
      (rightCoordinate rightIndex).val
  rw [← hSelectedIndex]
  exact hRecovered

/-- Planned decoding agrees with selecting from output and contraction coordinates. -/
private theorem plannedCoord_eq_select_append
    {ι : Type*} [BEq ι] [LawfulBEq ι]
    {length : ι → Nat}
    (outputAxes contractedAxes inputAxes : List ι)
    (hOutput : outputAxes.Nodup)
    (hContracted : contractedAxes.Nodup)
    (hDisjoint : ∀ axis, axis ∈ outputAxes → axis ∉ contractedAxes)
    (hInput :
      ∀ axis, axis ∈ inputAxes → axis ∈ outputAxes ++ contractedAxes)
    (outputCoordinate : Coord (outputAxes.map length))
    (contractionCoordinate : Coord (contractedAxes.map length))
    (position : Fin inputAxes.length) :
    plannedCoord outputAxes contractedAxes length
        outputCoordinate contractionCoordinate (inputAxes.get position) =
      ((AxisTuple.select hInput <|
        AxisTuple.append outputAxes
          (AxisTuple.coordEquiv length outputAxes outputCoordinate)
          (AxisTuple.coordEquiv length contractedAxes
            contractionCoordinate)) position).val := by
  let axis := inputAxes.get position
  have hAxisInput : axis ∈ inputAxes :=
    List.get_mem inputAxes position
  have hAxisCanonical : axis ∈ outputAxes ++ contractedAxes :=
    hInput axis hAxisInput
  let outputNamedCoordinate :=
    AxisTuple.coordEquiv length outputAxes outputCoordinate
  let contractionNamedCoordinate :=
    AxisTuple.coordEquiv length contractedAxes contractionCoordinate
  let canonicalCoordinate :=
    AxisTuple.append outputAxes outputNamedCoordinate
      contractionNamedCoordinate
  let selectedCanonicalIndex : Fin (outputAxes ++ contractedAxes).length :=
    ⟨(outputAxes ++ contractedAxes).idxOf axis,
      List.idxOf_lt_length_iff.mpr hAxisCanonical⟩
  have hSelectedCoordinate :
      ((AxisTuple.select hInput canonicalCoordinate) position).val =
        (canonicalCoordinate selectedCanonicalIndex).val := by
    rfl
  by_cases hAxisOutput : axis ∈ outputAxes
  · let sourcePosition : Fin outputAxes.length :=
      ⟨outputAxes.idxOf axis,
        List.idxOf_lt_length_iff.mpr hAxisOutput⟩
    have hDecoded :=
      coordinateAt_axisTuple length outputAxes outputCoordinate
        sourcePosition
    have hAppended :=
      append_idxOf_left_val hOutput outputNamedCoordinate
        contractionNamedCoordinate hAxisOutput
    change
      plannedCoord outputAxes contractedAxes length
          outputCoordinate contractionCoordinate axis =
        ((AxisTuple.select hInput canonicalCoordinate) position).val
    rw [hSelectedCoordinate]
    simp only [plannedCoord, ite_eq_left hAxisOutput]
    exact hDecoded.trans hAppended.symm
  · have hAxisContracted : axis ∈ contractedAxes := by
      rcases List.mem_append.mp hAxisCanonical with hImpossible | hContracted
      · exact False.elim (hAxisOutput hImpossible)
      · exact hContracted
    let sourcePosition : Fin contractedAxes.length :=
      ⟨contractedAxes.idxOf axis,
        List.idxOf_lt_length_iff.mpr hAxisContracted⟩
    have hDecoded :=
      coordinateAt_axisTuple length contractedAxes contractionCoordinate
        sourcePosition
    have hAppended :=
      append_idxOf_right_val hContracted hDisjoint outputNamedCoordinate
        contractionNamedCoordinate hAxisContracted
    change
      plannedCoord outputAxes contractedAxes length
          outputCoordinate contractionCoordinate axis =
        ((AxisTuple.select hInput canonicalCoordinate) position).val
    rw [hSelectedCoordinate]
    simp only [plannedCoord, ite_eq_right hAxisOutput]
    exact hDecoded.trans hAppended.symm

/-- The compiled operand plan computes the certified physical tensor index. -/
private theorem evalPlan_indexPlan
    (checked : Einsum)
    (operand : Fin checked.inputShapes.length)
    (outputCoordinate : Coord checked.outputShape)
    (contractionCoordinate :
      Coord (checked.contractedAxes.map checked.axisLength)) :
    evalPlan
        checked.outputShape
        (checked.contractedAxes.map checked.axisLength)
        outputCoordinate contractionCoordinate
        (indexPlan checked.outputAxes
          checked.contractedAxes
          (checked.operandAxes operand)
          (checked.inputShapes.get operand)) =
      (Coord.linearize
        (checked.inputOfGlobal operand <|
          checked.globalCoord
            outputCoordinate
            (AxisTuple.coordEquiv checked.axisLength
              checked.contractedAxes contractionCoordinate))).val := by
  -- The coordinate on the output axes followed by the contracted axes, and the operand's part.
  let canonicalCoordinate :=
    AxisTuple.append checked.outputAxes
      (checked.outputCoordEquiv outputCoordinate)
      (AxisTuple.coordEquiv checked.axisLength
        checked.contractedAxes contractionCoordinate)
  have hOperandCanonical :
      ∀ axis, axis ∈ checked.operandAxes operand →
        axis ∈ checked.outputAxes ++ checked.contractedAxes := by
    intro axis hAxis
    exact AxisTuple.mem_append_filter axis <|
      checked.operandAxes_subset_globalAxes operand hAxis
  let selectedOperandCoordinate :=
    AxisTuple.select hOperandCanonical canonicalCoordinate
  let logicalOperandCoordinate :=
    (AxisTuple.coordEquiv checked.axisLength
      (checked.operandAxes operand)).symm selectedOperandCoordinate
  -- The plan reads each operand axis at its coordinate in that tuple.
  have hPlannedCoordinates :
      ∀ position,
        plannedCoord checked.outputAxes
            checked.contractedAxes
            checked.axisLength outputCoordinate contractionCoordinate
            ((checked.operandAxes operand).get position) =
          ((AxisTuple.coordEquiv checked.axisLength
              (checked.operandAxes operand) logicalOperandCoordinate)
            position).val := by
    intro position
    rw [show
      AxisTuple.coordEquiv checked.axisLength (checked.operandAxes operand)
          logicalOperandCoordinate =
        selectedOperandCoordinate by
          exact Equiv.apply_symm_apply _ _]
    exact plannedCoord_eq_select_append
      checked.outputAxes checked.contractedAxes
      (checked.operandAxes operand)
      checked.outputAxes_nodup
      (Einsum.contractedAxes_nodup checked)
      (fun axis hOutput hContracted =>
        contractedAxes_disjoint_output checked hContracted hOutput)
      hOperandCanonical outputCoordinate contractionCoordinate position
  -- The plan computes the broadcast index, which is the linearized operand coordinate.
  calc
    evalPlan
          checked.outputShape
          (checked.contractedAxes.map checked.axisLength)
          outputCoordinate contractionCoordinate
          (indexPlan checked.outputAxes
            checked.contractedAxes
            (checked.operandAxes operand)
            (checked.inputShapes.get operand)) =
        broadcastIndex
          (checked.inputShapes.get operand)
          ((checked.operandAxes operand).map checked.axisLength)
          logicalOperandCoordinate :=
      evalPlan_eq_broadcastIndex
        checked.outputAxes checked.contractedAxes
        checked.axisLength outputCoordinate contractionCoordinate
        (checked.operandAxes operand)
        (checked.inputShapes.get operand)
        logicalOperandCoordinate hPlannedCoordinates
    _ =
        (Coord.linearize
          (Tensor.broadcastSource _
            (Shape.BroadcastDims.sameRank (checked.operand_shape_broadcastable operand))
            logicalOperandCoordinate)).val :=
      broadcastIndex_eq_linearize
        (checked.inputShapes.get operand)
        ((checked.operandAxes operand).map checked.axisLength)
        (checked.operand_shape_broadcastable operand)
        logicalOperandCoordinate
    _ =
        (Coord.linearize
          (checked.inputOfGlobal operand <|
            checked.globalCoord
              outputCoordinate
              (AxisTuple.coordEquiv checked.axisLength
                checked.contractedAxes contractionCoordinate))).val := by
      congr 2
      simp only [Einsum.inputOfGlobal,
        Einsum.globalCoord, AxisTuple.merge,
        Equiv.apply_symm_apply]
      rw [AxisTuple.select_comp]
      rfl

/--
The certified physical row-major index read from one einsum operand.

This is the indexing contract shared by the generic kernel and
pattern-specialized elaboration. Its value is ordinary natural-number
arithmetic. The bound proof is erased from executable code.
-/
@[inline] def einsumInputFlatIndex
    (checked : Einsum)
    (operand : Fin checked.inputShapes.length)
    (outputCoordinate : Coord checked.outputShape)
    (contractionCoordinate :
      Coord (checked.contractedAxes.map checked.axisLength)) :
    Fin (Shape.size (checked.inputShapes.get operand)) :=
  let inputIndexValue :=
    evalPlan
      checked.outputShape
      (checked.contractedAxes.map checked.axisLength)
      outputCoordinate contractionCoordinate
      (indexPlan checked.outputAxes
        checked.contractedAxes
        (checked.operandAxes operand)
        (checked.inputShapes.get operand))
  ⟨inputIndexValue, by
    rw [show
      inputIndexValue =
        (Coord.linearize
          (checked.inputOfGlobal operand <|
            checked.globalCoord
              outputCoordinate
              (AxisTuple.coordEquiv checked.axisLength
                checked.contractedAxes contractionCoordinate))).val by
      exact evalPlan_indexPlan
        checked operand outputCoordinate contractionCoordinate]
    exact (Coord.linearize _).isLt⟩

/-!
The general fused kernel folds operands with `Fin.foldl` and contracts with
`Semantics.contraction`, so it constructs no finite sets or operand lists.
Specialized loops are proved equal to this ordered reference. The ordered-fold lemmas connect
the reference to the big-operator semantics, each under the algebraic assumptions it names.
-/

/-- Multiplicative finite folding preserves the source order of the list fold. -/
private theorem fin_foldl_mul_eq_foldl {R : Type u} [Mul R] [OfNat R 1]
    {n : Nat} (values : Fin n → R) :
    Fin.foldl n (fun product index => product * values index) 1 =
      (List.ofFn values).foldl (· * ·) 1 := by
  rw [Fin.foldl_eq_foldl_finRange, ← List.foldl_map,
    ← List.ofFn_eq_map]

end Lowering
end TorchLean.Einops

namespace TorchLean.Shape.Coord
universe u
open scoped BigOperators
open TorchLean.Shape (Coord)

/-- Pointwise-equal scalar kernels have equal multidimensional coordinate sums. -/
theorem foldl_add_congr {R : Type u} [Add R]
    (shape : Shape) (left right : Coord shape → R) (initial : R)
    (h : ∀ coordinate, left coordinate = right coordinate) :
    Coord.foldl shape (fun total coordinate => total + left coordinate) initial =
      Coord.foldl shape (fun total coordinate => total + right coordinate) initial := by
  apply congrArg (fun values : Coord shape → R =>
    Coord.foldl shape (fun total coordinate => total + values coordinate) initial)
  funext coordinate
  exact h coordinate

end TorchLean.Shape.Coord

namespace TorchLean.Einops
universe u

namespace Semantics
open scoped BigOperators
open TorchLean.Shape (Coord)

/-- Pointwise-equal scalar kernels have equal contractions. -/
theorem contraction_congr {R : Type u} [Add R] [OfNat R 0]
    (shape : Shape) (left right : Coord shape → R)
    (h : ∀ coordinate, left coordinate = right coordinate) :
    Semantics.contraction shape left =
      Semantics.contraction shape right :=
  congrArg (Semantics.contraction shape) (funext h)

/--
Every scalar kernel has the same contraction over an empty coordinate space. Einsum elaboration
uses this certificate when a pattern contracts a zero-length axis, since the scalar kernels are
then never evaluated.
-/
theorem contraction_congr_of_isEmpty {R : Type u}
    [Add R] [OfNat R 0] (shape : Shape) [IsEmpty (Coord shape)]
    (left right : Coord shape → R) :
    Semantics.contraction shape left =
      Semantics.contraction shape right :=
  Semantics.contraction_congr shape left right isEmptyElim

end Semantics

namespace Lowering
open scoped BigOperators
open Shape (Coord)

/--
Split an ordered multiplicative fold into three contiguous operand ranges.

The factors keep their source order, and only associativity and the identity laws of a monoid
are used.
-/
theorem foldl_mul_split_three {R : Type u} [Monoid R]
    (left middle right : List R) :
    ((left.foldl (· * ·) 1 * middle.foldl (· * ·) 1) *
        right.foldl (· * ·) 1) =
      ((left ++ middle) ++ right).foldl (· * ·) 1 := by
  simp only [← List.prod_eq_foldl, List.prod_append]

end Lowering

namespace Semantics
open scoped BigOperators
open TorchLean.Shape (Coord)

/--
Move contraction-invariant factors from both ends of a contraction.

Multiplication order is unchanged, so this law applies to noncommutative
semirings as well as ordinary numeric scalar types.
-/
theorem mul_contraction_mul {R : Type u} [Semiring R]
    (shape : Shape) (left right : R) (values : Coord shape → R) :
    left * Semantics.contraction shape values * right =
      Semantics.contraction shape
        (fun coordinate => left * values coordinate * right) := by
  rw [Semantics.contraction_eq_sum,
    Semantics.contraction_eq_sum]
  rw [Finset.mul_sum, Finset.sum_mul]

end Semantics

namespace Lowering
open scoped BigOperators
open Shape (Coord)

/--
The generic scalar product used by `einsum`.

The public elaborator may replace this function by code generated from the
checked literal. Its correctness obligation is pointwise equality with this
reference implementation, so every generated loop reuses the same semantic
bridge.
-/
def einsumInputProduct {R : Type u} [Storage R] [Mul R] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R) :
    Coord checked.outputShape →
      Coord (checked.contractedAxes.map checked.axisLength) → R :=
  let contractedAxes := checked.contractedAxes
  let contractedShape := contractedAxes.map checked.axisLength
  let inputFlatIndexPlans :=
    Array.ofFn fun operand =>
      indexPlan checked.outputAxes contractedAxes
        (checked.operandAxes operand) (checked.inputShapes.get operand)
  fun outputCoordinate contractionCoordinate =>
    Fin.foldl checked.inputShapes.length
      (fun product operand =>
        let operandPlan :=
          inputFlatIndexPlans[operand.val]'(by
            simp [inputFlatIndexPlans])
        let inputIndexValue :=
          evalPlan checked.outputShape contractedShape
            outputCoordinate contractionCoordinate operandPlan
        let certifiedInputIndex :=
          einsumInputFlatIndex checked operand outputCoordinate
            contractionCoordinate
        let inputIndex :
            Fin (Shape.size (checked.inputShapes.get operand)) :=
          ⟨inputIndexValue, by
            simpa [certifiedInputIndex, einsumInputFlatIndex,
              inputIndexValue, operandPlan, inputFlatIndexPlans,
              contractedShape, contractedAxes] using
              certifiedInputIndex.isLt⟩
        product * (inputTensors operand).getFlat inputIndex)
      1

/--
The generic scalar product is the ordered finite fold of the certified input
reads.

Generated kernels use this theorem as their proof boundary: optimized index
arithmetic is certified operand by operand, then the resulting scalar product
is compared with this fold without unfolding `einsumInputProduct` in a client
module.
-/
theorem einsumInputProduct_eq_foldl {R : Type u}
    [Storage R] [Mul R] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R)
    (outputCoordinate : Coord checked.outputShape)
    (contractionCoordinate :
      Coord (checked.contractedAxes.map checked.axisLength)) :
    einsumInputProduct checked inputTensors outputCoordinate
        contractionCoordinate =
      Fin.foldl checked.inputShapes.length
        (fun product operand =>
          product *
            (inputTensors operand).getFlat
              (einsumInputFlatIndex checked operand outputCoordinate
                contractionCoordinate))
        1 := by
  simp only [einsumInputProduct, Array.getElem_ofFn]
  apply congrArg (fun step => Fin.foldl checked.inputShapes.length step 1)
  funext product operand
  congr 2

/--
Evaluate every contracted coordinate for one flat output position.

This reference executor is completely general. Literal syntax specializes its
index arithmetic and may use sequential, tiled, or parallel output traversal.
Those executors must prove the same scalar result and preserve contraction
order unless additional algebraic laws justify a change.
-/
def einsumOutput {R : Type u}
    [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R) :
    Fin (Shape.size checked.outputShape) → R :=
  fun outputIndex =>
    Semantics.contraction
      (checked.contractedAxes.map checked.axisLength)
      (einsumInputProduct checked inputTensors
        (Coord.unlinearize outputIndex))

/-- `Semantics.contraction` in the order `order`, the contraction of `einsum` in that order: with
no axis the single value, otherwise the order's fold from zero over the flat coordinates. -/
def einsum.contraction {R : Type u} [Add R] [OfNat R 0] (order : Tensor.ReduceOrder) :
    (shape : Shape) → (Coord shape → R) → R
  | [], values => values PUnit.unit
  | length :: shape, values =>
    order.fold (Shape.size (length :: shape)) (· + ·) 0 fun i => values (Coord.unlinearize i)

/--
Execute a checked einsum using the general verified output function.

For each output entry, the executor enumerates only contracted-axis coordinates, reads the
corresponding values from every operand, keeps source order during multiplication, and
accumulates the products, in row-major order in the left fold, the default, and with
`einsum.contraction` in another order. With no contracted axis it stores each product unchanged.
-/
@[inline] def einsum {R : Type u}
    [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R)
    (order : Tensor.ReduceOrder := .leftFold) :
    checked.OutputTensor R :=
  match order with
  | .leftFold => Tensor.ofFlatFn (einsumOutput checked inputTensors)
  | order => Tensor.ofFlatFn fun o =>
      einsum.contraction order _ (einsumInputProduct checked inputTensors (Coord.unlinearize o))

/--
Accept a compiler-generated einsum result through an explicit proof boundary.

The elaborator supplies a specialized scalar function and an output tensor,
which may have been assembled sequentially or from certified parallel chunks.
Erased certificates identify both with the general executor. Keeping this
boundary explicit avoids optional-argument wrappers inside generated proof
terms.
-/
@[inline] def einsumKernel {R : Type u}
    [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R)
    (outputValues : Fin (Shape.size checked.outputShape) → R)
    (_hOutputValues :
      ∀ outputIndex,
        outputValues outputIndex =
          einsumOutput checked inputTensors outputIndex)
    (outputTensor : checked.OutputTensor R)
    (_hOutputTensor :
      outputTensor = Tensor.ofFlatFn outputValues) :
    checked.OutputTensor R :=
  outputTensor

/--
The compiler-generated einsum kernel equals the independent contraction
denotation for every checked pattern.

No algebraic laws are required: the theorem compares the exact source-ordered
operand fold and row-major contraction fold executed by both sides.
-/
@[grind =, einops =, einops_simps] theorem einsumKernel_eq_denoteEinsum {R : Type u}
    [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R)
    (outputValues : Fin (Shape.size checked.outputShape) → R)
    (hOutputValues :
      ∀ outputIndex,
        outputValues outputIndex =
          einsumOutput checked inputTensors outputIndex)
    (outputTensor : checked.OutputTensor R)
    (hOutputTensor : outputTensor = Tensor.ofFlatFn outputValues) :
    einsumKernel checked inputTensors outputValues hOutputValues
        outputTensor hOutputTensor =
      Semantics.denoteEinsum checked inputTensors := by
  rw [einsumKernel, hOutputTensor]
  ext outputCoordinate
  simp only [Tensor.get_ofFlatFn]
  rw [hOutputValues]
  simp only [einsumOutput, Coord.unlinearize_linearize,
    Semantics.denoteEinsum, Tensor.get_ofCoordFn]
  apply congrArg
    (Semantics.contraction
      (checked.contractedAxes.map checked.axisLength))
  funext contractionCoordinate
  rw [einsumInputProduct_eq_foldl, fin_foldl_mul_eq_foldl,
    Semantics.einsumProduct_get_ordered]
  apply congrArg
    (fun values : List R => values.foldl (fun left right => left * right) 1)
  rw [List.ofFn_inj]
  funext operand
  change
    (inputTensors operand).getFlat _ =
      (inputTensors operand).getFlat _
  congr 1
  apply Fin.ext
  exact evalPlan_indexPlan checked operand
    outputCoordinate contractionCoordinate

/--
The general einsum executor equals the independent contraction denotation.
-/
@[grind =, einops =, einops_simps] theorem einsum_eq_denoteEinsum {R : Type u}
    [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einsum) (inputTensors : checked.InputTensors R) :
    einsum checked inputTensors =
      Semantics.denoteEinsum checked inputTensors := by
  simpa only [einsum, einsumKernel] using
    einsumKernel_eq_denoteEinsum checked inputTensors
      (einsumOutput checked inputTensors) (fun _ => rfl)
      (Tensor.ofFlatFn (einsumOutput checked inputTensors)) rfl

end Lowering

end TorchLean.Einops

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Check.Diagnostic
public import TorchLean.Tensor.Einops.Check.NormalForm
public import TorchLean.Tensor.Shape.Coord
public import TorchLean.Tensor.Einops.Syntax.Einsum -- shake: keep
public import TorchLean.Tensor.Einops.Syntax.Pack -- shake: keep
public import TorchLean.Tensor.Einops.Syntax.Transform -- shake: keep

/-!
# Einsum plans and executable checking

`EinsumPattern.check` checks a named-axis einsum pattern against finite tensor shapes and returns a
`Einsum`, the data and invariants that tensor semantics and lowering use. The checker
follows the shape behavior of einops v0.8.2:

* an input ellipsis expands to the dimensions that the named labels leave over,
* ellipsis dimensions are right-aligned between operands,
* dimensions attached to the same global label broadcast when either is one,
* repeated labels inside one operand must have equal dimensions, and they denote a diagonal,
* output labels must be distinct and must occur in an input.

The mathematical semantics accepts any finite number of named labels. The solitary name `_` is an
ordinary einsum label here, while `parse_shape` reads it as the wildcard for a skipped axis.

`Einsum` stores the parsed pattern, the input shapes and one total function giving the
length of each logical axis. Its invariants prove that each physical dimension is that resolved
length or a singleton, and that every resolved length other than one is the dimension of some
occurrence of the axis. The einsum elaborator builds the same structure for symbolic `Nat`
dimensions.

## Reference

The surface restrictions follow einops v0.8.2, pinned at commit
`8e911db71f2e693a0c434b041180388c685ed06f`. Its cap of 52 distinct labels comes from
`einops.einops._compactify_pattern_for_einsum`, which encodes labels as ASCII letters. The cap
belongs to that encoding, so nothing here enforces it. The Python front end leaves broadcasting
to the tensor backends, which is why the checker states the broadcast rule itself.
-/

public section

namespace TorchLean.Einops

/--
The identity of one logical einsum dimension after ellipsis expansion, the label of a
transformation axis without the anonymous numeric form.

Named labels preserve the user's full identifier. Ellipsis slots are numbered
from left to right in the common right-aligned ellipsis shape.
-/
abbrev EinsumAxis := AxisLabel false

/-- Whether one top-level position of an einsum expression holds a named label or a bare
ellipsis. -/
@[expose, implicit_reducible]
def CompositeAxis.isEinsumSupported (composite : CompositeAxis) : Bool :=
  match composite.semanticAxes with
  | [axis] =>
      match axis.value with
      | .named _ => true
      | .ellipsis => !composite.parenthesized
      | _ => false
  | _ => false

/--
Whether an einsum expression uses only the axis forms that einops v0.8.2 supports.

Empty expressions represent scalar tensors and are accepted. Every top-level position must hold
one named label or one bare ellipsis, with at most one ellipsis in the expression. Parentheses
around a single named label are harmless, as in the reference parser, but genuine compositions,
unit axes and numeric axes are rejected.
-/
@[expose, implicit_reducible]
def Expression.isEinsumSupported (expression : Expression) : Bool :=
  decide (expression.ellipsisCount ≤ 1) && expression.axes.all CompositeAxis.isEinsumSupported

/-- Whether every input and the output use the supported einsum surface. -/
@[expose, implicit_reducible]
def EinsumPattern.isSupported (pattern : EinsumPattern) : Bool :=
  pattern.inputs.all Expression.isEinsumSupported &&
    Expression.isEinsumSupported pattern.output

/-- The number of non-ellipsis tensor dimensions written in an expression. -/
@[expose, implicit_reducible]
def Expression.explicitRank (expression : Expression) : Nat :=
  expression.axes.length - expression.ellipsisCount

/--
The number of physical dimensions captured by one input ellipsis.

Rank checking proves that the subtraction is exact. For an expression without
an ellipsis the value is zero.
-/
@[expose, implicit_reducible]
def Expression.ellipsisRank (expression : Expression) (inputShape : Shape) : Nat :=
  if expression.ellipsisCount = 0 then
    0
  else
    inputShape.length - explicitRank expression

/--
The common ellipsis rank of an einsum call.

It is the largest rank captured by any operand ellipsis, and shorter ellipses are right-aligned
to it.
-/
@[expose, implicit_reducible]
def EinsumPattern.ellipsisRank (pattern : EinsumPattern) (inputShapes : List Shape) : Nat :=
  ((pattern.inputs.zip inputShapes).map fun input =>
      Expression.ellipsisRank input.1 input.2).foldl Nat.max 0

/--
Expand one supported expression to logical labels.

`ellipsisRank` is the local captured rank for an input and the common rank for the output.
Unsupported composites contribute no labels, a case that `isSupported` excludes for checked
patterns.
-/
@[expose, implicit_reducible]
def Expression.einsumAxes (commonRank ellipsisRank : Nat)
    (expression : Expression) : List EinsumAxis :=
  expression.axes.flatMap fun composite =>
    match composite.semanticAxes with
    | [axis] => Axis.expandEllipsis (AxisLabel.ellipsisSlots commonRank ellipsisRank) axis.value
    | _ => []

/-- Expanded logical labels for every input operand. -/
@[expose, implicit_reducible]
def EinsumPattern.inputAxes (pattern : EinsumPattern)
    (inputShapes : List Shape) : List (List EinsumAxis) :=
  let commonRank := ellipsisRank pattern inputShapes
  (pattern.inputs.zip inputShapes).map fun input =>
    Expression.einsumAxes commonRank
      (Expression.ellipsisRank input.1 input.2) input.1

/-- Expanded logical labels of the output tensor. -/
@[expose, implicit_reducible]
def EinsumPattern.outputAxes (pattern : EinsumPattern)
    (inputShapes : List Shape) : List EinsumAxis :=
  let commonRank := ellipsisRank pattern inputShapes
  Expression.einsumAxes commonRank commonRank pattern.output

/--
All logical labels in first-occurrence order.

Repeated input labels are collapsed here, but remain present in each
operand's expanded list where they impose diagonal indexing.
-/
@[expose, implicit_reducible]
def EinsumPattern.globalAxes (pattern : EinsumPattern)
    (inputShapes : List Shape) : List EinsumAxis :=
  (inputAxes pattern inputShapes).flatten.eraseDups

/--
Every physical dimension of the operands paired with its expanded logical label, over any type
`δ` of dimensions.

This is the one occurrence plan of an einsum call. The checker reads it at `Nat`
(`axisOccurrences`), and the elaborator reads it at the symbolic dimension expressions of the
operand types, so both resolve the same occurrences in the same order.
-/
@[expose, implicit_reducible]
def EinsumPattern.occurrences {δ : Type} (inputAxes : List (List EinsumAxis))
    (inputDimensions : List (List δ)) : List (EinsumAxis × δ) :=
  (inputAxes.zip inputDimensions).flatMap fun input =>
    input.1.zip input.2

/-- The dimensions at which one logical label occurs, in occurrence order. -/
@[expose, implicit_reducible]
def EinsumPattern.axisDimensions {δ : Type} (occurrences : List (EinsumAxis × δ))
    (axis : EinsumAxis) : List δ :=
  occurrences.filterMap fun occurrence =>
    if occurrence.1 == axis then some occurrence.2 else none

/-- Every physical input dimension paired with its expanded logical label. -/
@[expose, implicit_reducible]
def EinsumPattern.axisOccurrences (pattern : EinsumPattern)
    (inputShapes : List Shape) : List (EinsumAxis × Nat) :=
  occurrences (inputAxes pattern inputShapes) inputShapes

/--
The broadcast dimension of one logical label.

The first non-singleton occurrence determines the result, and the result is one when every
occurrence is singleton. Compatibility checking proves that every other occurrence is singleton
or equal to this dimension. A zero dimension next to singleton dimensions therefore resolves to
zero. The elaborator resolves symbolic dimensions by the same rule over the same
`axisDimensions`.
-/
@[expose, implicit_reducible]
def EinsumPattern.axisLength (pattern : EinsumPattern) (inputShapes : List Shape)
    (axis : EinsumAxis) : Nat :=
  ((axisDimensions (axisOccurrences pattern inputShapes) axis).find? (· != 1)).getD 1

/--
Whether repeated occurrences of a label inside one operand have equal
physical dimensions.
-/
@[expose, implicit_reducible]
def EinsumPattern.isRepeatedDimensionAssignmentValid
    (axes : List EinsumAxis) (inputShape : Shape) : Bool :=
  let occurrences := axes.zip inputShape
  occurrences.all fun left =>
    occurrences.all fun right =>
      left.1 != right.1 || left.2 == right.2

/--
The Boolean repeated-label check is exactly pairwise equality of dimensions
for equal labels.
-/
theorem EinsumPattern.isRepeatedDimensionAssignmentValid_iff
    {axes : List EinsumAxis} {inputShape : Shape} :
    isRepeatedDimensionAssignmentValid axes inputShape = true ↔
      ∀ left ∈ axes.zip inputShape, ∀ right ∈ axes.zip inputShape,
        left.1 = right.1 → left.2 = right.2 := by
  simp only [isRepeatedDimensionAssignmentValid, List.all_eq_true, Bool.or_eq_true,
    bne_iff_ne, beq_iff_eq]
  constructor
  · intro h left hLeft right hRight hAxis
    exact
      (h left hLeft right hRight).resolve_left
        (not_ne_iff.mpr hAxis)
  · intro h left hLeft right hRight
    by_cases hAxis : left.1 = right.1
    · exact Or.inr (h left hLeft right hRight hAxis)
    · exact Or.inl hAxis

/--
`List.Forall₂` decided by recursion on both lists. Batteries' instance decides it through
`List.all₂`, whose body is not exposed, so the kernel cannot reduce it in a public declaration of a
module; through this one it decides the `RepeatedDimensions` and `InputDimensions` certificates of
a literal einsum.
-/
instance (priority := high) decidableForall₂ {α β : Type} {R : α → β → Prop}
    [∀ a b, Decidable (R a b)] :
    (left : List α) → (right : List β) → Decidable (List.Forall₂ R left right)
  | [], [] => isTrue .nil
  | a :: left, b :: right =>
      if hHead : R a b then
        match decidableForall₂ left right with
        | isTrue hTail => isTrue (.cons hHead hTail)
        | isFalse hTail => isFalse fun h => hTail (List.forall₂_cons.mp h).2
      else isFalse fun h => hHead (List.forall₂_cons.mp h).1
  | [], _ :: _ => isFalse nofun
  | _ :: _, [] => isFalse nofun

/--
Every physical input dimension is a singleton or the resolved length of its logical axis.
-/
abbrev EinsumPattern.InputDimensions (pattern : EinsumPattern)
    (inputShapes : List Shape) (axisLength : EinsumAxis → Nat) : Prop :=
  List.Forall₂
    (fun inputShape axes =>
      List.Forall₂
        (fun dimension axis =>
          dimension = axisLength axis ∨ dimension = 1)
        inputShape axes)
    inputShapes (inputAxes pattern inputShapes)

/--
Every global axis has resolved length one or the dimension of one of its occurrences.

Together with `InputDimensions`, the check forces length one on an axis whose occurrences
are all singleton, so no larger broadcast result can be invented for it.
-/
@[expose, implicit_reducible]
def EinsumPattern.isAxisLengthAssignmentJustified (pattern : EinsumPattern)
    (inputShapes : List Shape) (axisLength : EinsumAxis → Nat) : Bool :=
  (globalAxes pattern inputShapes).all fun axis =>
    axisLength axis == 1 ||
      (axisOccurrences pattern inputShapes).any fun occurrence =>
        occurrence.1 == axis && occurrence.2 == axisLength axis

/-- The broadcast lengths of `axisLength` are one or the dimension of an occurrence. -/
theorem EinsumPattern.isAxisLengthAssignmentJustified_axisLength (pattern : EinsumPattern)
    (inputShapes : List Shape) :
    isAxisLengthAssignmentJustified pattern inputShapes
        (axisLength pattern inputShapes) = true := by
  simp only [isAxisLengthAssignmentJustified, List.all_eq_true]
  intro axis _
  unfold axisLength
  cases hFind : (axisDimensions (axisOccurrences pattern inputShapes) axis).find? (· != 1) with
  | none => simp
  | some dimension =>
      obtain ⟨occurrence, hOccurrence, hSome⟩ :=
        List.mem_filterMap.mp (List.mem_of_find?_eq_some hFind)
      split at hSome
      · rename_i hAxis
        simp only [Option.some.injEq] at hSome
        simp only [Option.getD_some, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true,
          beq_iff_eq]
        exact Or.inr ⟨occurrence, hOccurrence, beq_iff_eq.mp hAxis, hSome⟩
      · cases hSome

/-- In every operand, repeated labels have equal dimensions. -/
abbrev EinsumPattern.RepeatedDimensions (pattern : EinsumPattern)
    (inputShapes : List Shape) : Prop :=
  List.Forall₂
    (fun inputShape axes =>
      isRepeatedDimensionAssignmentValid axes inputShape = true)
    inputShapes (inputAxes pattern inputShapes)

/-- Removing duplicates under lawful equality always produces a duplicate-free list. -/
private theorem eraseDups_nodup {α : Type*} [BEq α] [LawfulBEq α]
    (items : List α) : items.eraseDups.Nodup := by
  cases items with
  | nil => simp
  | cons item items =>
      rw [List.eraseDups_cons]
      refine List.nodup_cons.mpr ⟨?_, ?_⟩
      · simp
      · exact
          eraseDups_nodup
            (items.filter fun other => !other == item)
termination_by items.length
decreasing_by
  apply Nat.lt_succ_of_le
  exact List.length_filter_le _ _

/--
An einsum call together with the invariants needed by tensor semantics and lowering.

Expanded axes and the output shape are computed from the stored `pattern`, `inputShapes` and
`axisLength`, and the proof fields certify those computations.
-/
structure Einsum where
  /-- Parsed surface pattern accepted by the einsum checker. -/
  pattern : EinsumPattern
  /-- Physical operand shapes in source order. -/
  inputShapes : List Shape
  /-- Resolved length of each logical named or ellipsis axis. -/
  axisLength : EinsumAxis → Nat
  /-- The pattern contains exactly one input expression per operand shape. -/
  inputs_length : pattern.inputs.length = inputShapes.length
  /-- Every input and output expression belongs to the supported einsum grammar. -/
  isSupported_eq_true : EinsumPattern.isSupported pattern = true
  /-- Repeated labels within one operand always index equal-sized dimensions. -/
  repeatedDimensions : EinsumPattern.RepeatedDimensions pattern inputShapes
  /-- Every physical dimension is its logical broadcast length or a singleton. -/
  inputDimensions :
    EinsumPattern.InputDimensions pattern inputShapes axisLength
  /-- Every non-singleton logical length is witnessed by an input occurrence. -/
  isAxisLengthAssignmentJustified_eq_true :
    EinsumPattern.isAxisLengthAssignmentJustified pattern inputShapes axisLength = true
  /-- Output labels are unique after ellipsis expansion. -/
  outputAxes_nodup :
    (EinsumPattern.outputAxes pattern inputShapes).Nodup
  /-- Every output label is supplied by at least one input operand. -/
  isAxisSubset_outputAxes_eq_true :
    isAxisSubset
      (EinsumPattern.outputAxes pattern inputShapes)
      (EinsumPattern.globalAxes pattern inputShapes) = true

namespace Einsum

/-- Expanded logical labels for every checked input tensor. -/
@[expose] def inputAxes (checked : Einsum) : List (List EinsumAxis) :=
  EinsumPattern.inputAxes checked.pattern checked.inputShapes

/-- Expanded logical labels of the checked output tensor. -/
@[expose] def outputAxes (checked : Einsum) : List EinsumAxis :=
  EinsumPattern.outputAxes checked.pattern checked.inputShapes

/-- Distinct logical labels over which a complete assignment ranges. -/
@[expose] def globalAxes (checked : Einsum) : List EinsumAxis :=
  EinsumPattern.globalAxes checked.pattern checked.inputShapes

/-- Global logical axes summed out because they are absent from the output. -/
@[expose] def contractedAxes (checked : Einsum) : List EinsumAxis :=
  checked.globalAxes.filter fun axis =>
    !checked.outputAxes.contains axis

/-- The global logical-axis list contains each label exactly once. -/
theorem globalAxes_nodup (checked : Einsum) :
    checked.globalAxes.Nodup := by
  exact eraseDups_nodup _

/-- The inferred shape of the checked output tensor. -/
@[expose] def outputShape (checked : Einsum) : Shape :=
  checked.outputAxes.map checked.axisLength

/-- Every checked output label belongs to the global input-label list. -/
theorem outputAxes_subset_globalAxes (checked : Einsum) :
    ∀ ⦃axis⦄, axis ∈ checked.outputAxes → axis ∈ checked.globalAxes :=
  isAxisSubset_eq_true_iff.mp checked.isAxisSubset_outputAxes_eq_true

end Einsum

/-- Construct a source-located diagnostic for an unsupported einsum axis form. -/
private def EinsumPattern.unsupportedAxis {α : Type}
    (message : String) (span : Span) : CheckResult α :=
  .error { code := .unsupportedEinsumAxis, message, span }

/-- Run `check` on every item in order. Success gives that `p` holds for all of them. -/
private def EinsumPattern.checkAll {α : Type} {p : α → Bool}
    (check : (item : α) → CheckResult (PLift (p item = true))) :
    (items : List α) → CheckResult (PLift (items.all p = true))
  | [] => .ok ⟨rfl⟩
  | item :: items => do
      let ⟨head⟩ ← check item
      let ⟨rest⟩ ← checkAll check items
      pure ⟨by simp only [List.all_cons, head, rest, Bool.and_self]⟩

/-- Validate the restricted surface form of one physical einsum axis. -/
private def EinsumPattern.checkComposite (composite : CompositeAxis) :
    CheckResult (PLift (composite.isEinsumSupported = true)) :=
  match hAxes : composite.semanticAxes with
  | [] =>
      unsupportedAxis
        "singleton and unit axes are not supported by einops einsum"
        composite.span
  | [axis] =>
      match hValue : axis.value with
      | .named _ => .ok ⟨by simp [CompositeAxis.isEinsumSupported, hAxes, hValue]⟩
      | .ellipsis =>
          if hParenthesized : composite.parenthesized then
            unsupportedAxis
              "an einsum ellipsis must be a bare top-level axis"
              composite.span
          else
            .ok ⟨by simp [CompositeAxis.isEinsumSupported, hAxes, hValue, hParenthesized]⟩
      -- A numeric axis: `semanticAxes` has no unit axis.
      | _ =>
          unsupportedAxis
            "anonymous numeric axes are not supported by einops einsum"
            axis.span
  | _ =>
      unsupportedAxis
        "grouped axes are not supported by einops einsum"
        composite.span

/-- Validate one einsum operand or output expression before shape checking. -/
private def EinsumPattern.checkExpression (expression : Expression) :
    CheckResult (PLift (expression.isEinsumSupported = true)) := do
  if hEllipsis : expression.ellipsisCount ≤ 1 then
    let ⟨hAxes⟩ ← checkAll checkComposite expression.axes
    pure ⟨by simp only [Expression.isEinsumSupported, decide_eq_true hEllipsis, hAxes,
      Bool.and_self]⟩
  else
    .error
      { code := .invalidEllipsis
        message := "an einsum expression may contain only one ellipsis"
        span := expression.span }

/-- Validate every expression in an einsum pattern's surface syntax. -/
private def EinsumPattern.checkSurface (pattern : EinsumPattern) :
    CheckResult (PLift (isSupported pattern = true)) := do
  let ⟨hInputs⟩ ← checkAll checkExpression pattern.inputs
  let ⟨hOutput⟩ ← checkExpression pattern.output
  pure ⟨by simp only [isSupported, hInputs, hOutput, Bool.and_self]⟩

/-- Check each operand expression against its corresponding physical rank. -/
private def EinsumPattern.checkRanks :
    List Expression → List Shape → Nat → CheckResult Unit
  | [], [], _ => .ok ()
  | expression :: expressions, inputShape :: inputShapes, operand => do
      if expression.ellipsisCount = 0 then
        if expression.axes.length = inputShape.length then
          checkRanks expressions inputShapes (operand + 1)
        else
          .error
            { code := .rankMismatch
              message :=
                s!"einsum operand {operand} has rank {inputShape.length}, " ++
                  s!"but its expression names {expression.axes.length} dimensions"
              span := expression.span }
      else if Expression.explicitRank expression ≤ inputShape.length then
        checkRanks expressions inputShapes (operand + 1)
      else
        .error
          { code := .rankMismatch
            message :=
              s!"einsum operand {operand} has rank {inputShape.length}, " ++
                s!"too small for {Expression.explicitRank expression} explicit dimensions"
            span := expression.span }
  | _, _, _ =>
      .error
        { code := .invariantFailed
          message := "einsum rank checking received different operand and shape counts"
          span := ⟨0, 0⟩ }

/--
Find the first repeated label whose two physical occurrences have different
lengths.
-/
private def EinsumPattern.firstRepeatedMismatch? :
    List (EinsumAxis × Nat) → Option (EinsumAxis × Nat × Nat)
  | [] => none
  | occurrence :: occurrences =>
      match occurrences.find? fun other =>
          other.1 == occurrence.1 && other.2 != occurrence.2 with
      | some other => some (occurrence.1, occurrence.2, other.2)
      | none => firstRepeatedMismatch? occurrences

/-- Where `firstRepeatedMismatch?` finds no mismatch, any two occurrences of a label have one
length. -/
private theorem EinsumPattern.agree_of_firstRepeatedMismatch?_eq_none :
    {occurrences : List (EinsumAxis × Nat)} → firstRepeatedMismatch? occurrences = none →
      ∀ left ∈ occurrences, ∀ right ∈ occurrences, left.1 = right.1 → left.2 = right.2
  | [], _ => by simp
  | occurrence :: occurrences, h => by
      unfold firstRepeatedMismatch? at h
      split at h
      · simp at h
      · rename_i hFind
        have hOthers := agree_of_firstRepeatedMismatch?_eq_none h
        have hHead : ∀ other ∈ occurrences, other.1 = occurrence.1 → other.2 = occurrence.2 := by
          intro other hOther hAxis
          have := List.find?_eq_none.mp hFind other hOther
          simpa [hAxis] using this
        intro left hLeft right hRight hAxis
        rcases List.mem_cons.mp hLeft with rfl | hLeftTail <;>
          rcases List.mem_cons.mp hRight with rfl | hRightTail
        · rfl
        · exact (hHead right hRightTail hAxis.symm).symm
        · exact hHead left hLeftTail hAxis
        · exact hOthers left hLeftTail right hRightTail hAxis

/-- Validate repeated-label diagonal dimensions independently for each operand. Success gives
the repeated-label invariant of every operand. -/
private def EinsumPattern.checkRepeatedDimensions :
    List Expression → (axes : List (List EinsumAxis)) → (inputShapes : List Shape) → Nat →
      CheckResult (PLift (List.Forall₂
        (fun inputShape axes =>
            isRepeatedDimensionAssignmentValid axes inputShape = true) inputShapes axes))
  | [], [], [], _ => .ok ⟨.nil⟩
  | expression :: expressions, axes :: remainingAxes,
      inputShape :: inputShapes, operand =>
      match h : firstRepeatedMismatch? (axes.zip inputShape) with
      | some (axis, firstLength, secondLength) =>
          .error
            { code := .repeatedEinsumAxisMismatch
              message :=
                s!"einsum operand {operand} repeats {axis.description} with " ++
                  s!"different lengths {firstLength} and {secondLength}"
              span := expression.span }
      | none => do
          let ⟨rest⟩ ←
            checkRepeatedDimensions expressions remainingAxes inputShapes (operand + 1)
          pure ⟨.cons (isRepeatedDimensionAssignmentValid_iff.mpr
            (agree_of_firstRepeatedMismatch?_eq_none h)) rest⟩
  | _, _, _, _ =>
      .error
        { code := .invariantFailed
          message := "repeated-label checking received inconsistent operand data"
          span := ⟨0, 0⟩ }

/--
Check that each dimension of one operand is singleton or the resolved length of its label,
reporting the first that is neither. Success gives the broadcast invariant of the operand.
-/
private def EinsumPattern.checkBroadcastDimensions (pattern : EinsumPattern)
    (axisLength : EinsumAxis → Nat) :
    (inputShape : Shape) → (axes : List EinsumAxis) →
      CheckResult (PLift (List.Forall₂
        (fun dimension axis => dimension = axisLength axis ∨ dimension = 1) inputShape axes))
  | [], [] => .ok ⟨.nil⟩
  | dimension :: inputShape, axis :: axes =>
      if hDimension : dimension = axisLength axis ∨ dimension = 1 then do
        let ⟨rest⟩ ← checkBroadcastDimensions pattern axisLength inputShape axes
        pure ⟨.cons hDimension rest⟩
      else
        .error
          { code := .incompatibleEinsumBroadcast
            message :=
              s!"{axis.description} has incompatible lengths " ++
                s!"{dimension} and {axisLength axis}; one must be singleton"
            span := pattern.span }
  | _, _ =>
      .error
        { code := .invariantFailed
          message := "einsum broadcast checking received an operand of another rank than its labels"
          span := pattern.span }

/-- Check the dimensions of every operand in turn. Success gives the broadcast invariant. -/
private def EinsumPattern.checkBroadcast (pattern : EinsumPattern)
    (axisLength : EinsumAxis → Nat) :
    (inputShapes : List Shape) → (axes : List (List EinsumAxis)) →
      CheckResult (PLift (List.Forall₂
        (fun inputShape axes =>
          List.Forall₂ (fun dimension axis => dimension = axisLength axis ∨ dimension = 1)
            inputShape axes)
        inputShapes axes))
  | [], [] => .ok ⟨.nil⟩
  | inputShape :: inputShapes, axes :: remainingAxes => do
      let ⟨head⟩ ← checkBroadcastDimensions pattern axisLength inputShape axes
      let ⟨rest⟩ ← checkBroadcast pattern axisLength inputShapes remainingAxes
      pure ⟨.cons head rest⟩
  | _, _ =>
      .error
        { code := .invariantFailed
          message := "einsum broadcast checking received different operand and shape counts"
          span := pattern.span }

/-- Find the first output label absent from every input expression. -/
private def EinsumPattern.firstUnknownOutputAxis? (pattern : EinsumPattern) :
    Option (Located String) :=
  let inputNames :=
    pattern.inputs.flatMap fun expression =>
      expression.namedAxes.map Located.value
  pattern.output.namedAxes.find? fun output =>
    !inputNames.contains output.value

/-- A supported position holds exactly the one axis found in it. -/
private theorem CompositeAxis.semanticAxes_eq_of_isEinsumSupported {composite : CompositeAxis}
    (hSupported : composite.isEinsumSupported = true) {axis : Located Axis}
    (hAxis : axis ∈ composite.semanticAxes) : composite.semanticAxes = [axis] := by
  unfold isEinsumSupported at hSupported
  split at hSupported
  · rename_i only hOnly
    rw [hOnly] at hAxis ⊢
    rw [List.mem_singleton.mp hAxis]
  · simp at hSupported

/-- A supported expression expands each label it names, and has the ellipsis slots of its
ellipsis rank where it holds an ellipsis. -/
private theorem Expression.mem_einsumAxes {expression : Expression}
    (hSupported : expression.isEinsumSupported = true) {axis : Located Axis}
    (hAxis : axis ∈ expression.flatAxes) (commonRank ellipsisRank : Nat) :
    (∀ name, axis.value = .named name →
      AxisLabel.named name ∈ einsumAxes commonRank ellipsisRank expression) ∧
    (axis.value = .ellipsis →
      ∀ slot ∈ AxisLabel.ellipsisSlots commonRank ellipsisRank,
        slot ∈ einsumAxes commonRank ellipsisRank expression) := by
  simp only [isEinsumSupported, Bool.and_eq_true, List.all_eq_true] at hSupported
  obtain ⟨composite, hComposite, hMem⟩ := List.mem_flatMap.mp hAxis
  have hOnly := CompositeAxis.semanticAxes_eq_of_isEinsumSupported
    (hSupported.2 composite hComposite) hMem
  refine ⟨fun name hName => ?_, fun hEllipsis slot hSlot => ?_⟩
  · exact List.mem_flatMap.mpr
      ⟨composite, hComposite, by simp [hOnly, hName, Axis.expandEllipsis]⟩
  · exact List.mem_flatMap.mpr
      ⟨composite, hComposite, by simp [hOnly, hEllipsis, hSlot, Axis.expandEllipsis]⟩

/-- A fold of `Nat.max` returns its initial value or a member of the list. -/
private theorem foldl_max_eq_or_mem :
    (values : List Nat) → (initial : Nat) →
      values.foldl Nat.max initial = initial ∨ values.foldl Nat.max initial ∈ values
  | [], _ => .inl rfl
  | value :: values, initial => by
      rcases foldl_max_eq_or_mem values (Nat.max initial value) with h | h
      · rw [List.foldl_cons, h]
        rcases Nat.le_total initial value with hLe | hLe
        · exact .inr (by simp [Nat.max_eq_right hLe])
        · exact .inl (Nat.max_eq_left hLe)
      · exact .inr (List.mem_cons_of_mem _ h)

/--
With the supported surface and no unknown output label, every expanded output axis is an
expanded input axis. A named label is expanded in an input naming it, and an ellipsis slot
exists only for a positive common rank, which is the rank of an input ellipsis holding every
slot.
-/
private theorem EinsumPattern.axesSubset_outputAxes (pattern : EinsumPattern)
    (inputShapes : List Shape) (hCount : pattern.inputs.length = inputShapes.length)
    (hSurface : isSupported pattern = true) (hKnown : firstUnknownOutputAxis? pattern = none) :
    isAxisSubset (outputAxes pattern inputShapes) (globalAxes pattern inputShapes) = true := by
  simp only [isSupported, Bool.and_eq_true, List.all_eq_true] at hSurface
  rw [isAxisSubset_eq_true_iff]
  intro axis hAxis
  simp only [globalAxes, inputAxes, List.mem_eraseDups, List.mem_flatten, List.mem_map]
  have hPaired :
      ∀ input ∈ pattern.inputs, ∃ shape, (input, shape) ∈ pattern.inputs.zip inputShapes := by
    intro input hInput
    obtain ⟨index, hIndex, rfl⟩ := List.getElem_of_mem hInput
    exact ⟨inputShapes[index]'(hCount ▸ hIndex),
      List.mem_iff_getElem.mpr ⟨index, by simp only [List.length_zip]; omega, by simp⟩⟩
  obtain ⟨composite, hComposite, hMem⟩ := List.mem_flatMap.mp hAxis
  have hOutput := hSurface.2
  simp only [Expression.isEinsumSupported, Bool.and_eq_true, List.all_eq_true] at hOutput
  have hSupported := hOutput.2 composite hComposite
  rcases hSemantic : composite.semanticAxes with _ | ⟨located, _ | ⟨other, rest⟩⟩
  · simp [CompositeAxis.isEinsumSupported, hSemantic] at hSupported
  case cons.nil =>
    have hFlat : located ∈ pattern.output.flatAxes :=
      List.mem_flatMap.mpr ⟨composite, hComposite, by simp [hSemantic]⟩
    rw [hSemantic] at hMem
    dsimp only at hMem
    rcases hLocated : located.value with name | ⟨value, occurrence⟩ | _ | _
    · simp only [hLocated, Axis.expandEllipsis, List.mem_singleton] at hMem
      subst hMem
      have hNamedOutput :
          (⟨name, located.span⟩ : Located String) ∈ pattern.output.namedAxes := by
        simp only [Expression.namedAxes, List.mem_filterMap]
        exact ⟨located, hFlat, by simp [hLocated]⟩
      have hContains := List.find?_eq_none.mp hKnown _ hNamedOutput
      simp only [List.contains_eq_mem, List.mem_flatMap, List.mem_map, Bool.not_eq_eq_eq_not,
        Bool.not_true, Bool.not_eq_false, decide_eq_true_eq] at hContains
      obtain ⟨input, hInput, inputName, hInputName, hValue⟩ := hContains
      simp only [Expression.namedAxes, List.mem_filterMap] at hInputName
      obtain ⟨inputAxis, hInputAxis, hInputValue⟩ := hInputName
      have hInputNamed : inputAxis.value = .named name := by
        split at hInputValue
        · simp only [Option.some.injEq] at hInputValue
          subst hInputValue
          simp_all
        · simp at hInputValue
      obtain ⟨shape, hPair⟩ := hPaired input hInput
      exact ⟨_, ⟨(input, shape), hPair, rfl⟩,
        (Expression.mem_einsumAxes (hSurface.1 input hInput) hInputAxis _ _).1 name hInputNamed⟩
    · simp [hLocated, Axis.expandEllipsis] at hMem
    · simp [hLocated, Axis.expandEllipsis] at hMem
    · simp only [hLocated, Axis.expandEllipsis] at hMem
      have hPositive : 0 < ellipsisRank pattern inputShapes := by
        rcases Nat.eq_zero_or_pos (ellipsisRank pattern inputShapes) with h | h
        · simp [h, AxisLabel.ellipsisSlots] at hMem
        · exact h
      rcases foldl_max_eq_or_mem ((pattern.inputs.zip inputShapes).map fun input =>
          Expression.ellipsisRank input.1 input.2) 0 with hZero | hMax
      · exact absurd hZero (Nat.ne_of_gt hPositive)
      · obtain ⟨⟨input, shape⟩, hPair, hRank⟩ := List.mem_map.mp hMax
        change Expression.ellipsisRank input shape = ellipsisRank pattern inputShapes at hRank
        have hInput := (List.of_mem_zip hPair).1
        have hCountPositive : 0 < input.ellipsisCount := by
          refine Nat.pos_of_ne_zero fun hNone => ?_
          simp only [Expression.ellipsisRank, hNone, ite_true] at hRank
          omega
        obtain ⟨ellipsis, hEllipsis, hIsEllipsis⟩ := List.countP_pos_iff.mp hCountPositive
        refine ⟨_, ⟨(input, shape), hPair, rfl⟩, ?_⟩
        dsimp only
        rw [hRank]
        exact (Expression.mem_einsumAxes (hSurface.1 input hInput) hEllipsis _ _).2
          (by simpa using hIsEllipsis) _ hMem
  · simp [CompositeAxis.isEinsumSupported, hSemantic] at hSupported

/--
Check an einsum pattern against the concrete shapes of all input tensors.

Errors identify operand-count, surface, rank, repeated-label, output-label,
and broadcast failures separately. A successful value carries the facts used
by the independent contraction semantics.
-/
def EinsumPattern.check (pattern : EinsumPattern)
    (inputShapes : List Shape) : CheckResult Einsum := do
  if hCount : pattern.inputs.length = inputShapes.length then
    -- The diagnostic checks, each with its own error.
    let ⟨hSurface⟩ ← checkSurface pattern
    checkRanks pattern.inputs inputShapes 0
    let inputAxes := EinsumPattern.inputAxes pattern inputShapes
    let ⟨hRepeated⟩ ← checkRepeatedDimensions pattern.inputs inputAxes inputShapes 0
    if hDuplicate : ¬(outputAxes pattern inputShapes).Nodup then
      .error
        { code := .duplicateEinsumOutputAxis
          message := "an einsum output label may occur only once"
          span := pattern.output.span }
    else
      match hKnown : firstUnknownOutputAxis? pattern with
      | some unknown =>
          .error
            { code := .unknownEinsumOutputAxis
              message :=
                s!"output axis '{unknown.value}' does not occur in any einsum input"
              span := unknown.span }
      | none =>
          let axisLength := EinsumPattern.axisLength pattern inputShapes
          let ⟨hDimensions⟩ ← checkBroadcast pattern axisLength inputShapes inputAxes
          .ok
            { pattern
              inputShapes
              axisLength
              inputs_length := hCount
              isSupported_eq_true := hSurface
              repeatedDimensions := hRepeated
              inputDimensions := hDimensions
              isAxisLengthAssignmentJustified_eq_true :=
                  isAxisLengthAssignmentJustified_axisLength pattern inputShapes
              outputAxes_nodup := Decidable.of_not_not hDuplicate
              isAxisSubset_outputAxes_eq_true :=
                axesSubset_outputAxes pattern inputShapes hCount hSurface hKnown }
  else
    .error
      { code := .einsumOperandCountMismatch
        message :=
          s!"einsum pattern describes {pattern.inputs.length} operands, " ++
            s!"but {inputShapes.length} tensor shapes were supplied"
        span := pattern.span }

end TorchLean.Einops

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.AxisTuple
public import TorchLean.Tensor.Einops.Check.NormalForm

/-!
# Transformation plans and executable checking

`TransformPattern.check` resolves the elementary-axis lengths of a `rearrange`, `expand`
or `reduce` pattern from its shape equations (`NormalForm.shapeEquations`): each input group
multiplies to its input dimension and, when an expected output shape is given, each output group
to its output dimension. Supplied lengths and anonymous numeric axes seed the solution. Passes over
the equations in order infer the one unknown axis of an equation by exact division until none waits,
so an axis an output dimension determines can resolve an input group with two unknown factors. The
elaborator solves the same equations over `Nat` expressions at symbolic shapes.

`TransformPlan` stores the mathematical data that semantics and lowering
consume: a normalized pattern, a total axis-length function and the physical
output shape. Supplied lengths and partial assignments belong to the concrete
checking algorithm and stay out of the plan, which lets elaborators build plans
from symbolic `Nat` expressions without imitating the concrete inference.

When the known factors of a group multiply to zero and its dimension is zero, the equation holds at
every length of its unknown factor. It waits for another equation to give that length, as an output
dimension can, and the checker rejects the pattern with a diagnostic when none does. The reference
implementation reaches that case only through an accidental integer division by zero.
-/

public section

namespace TorchLean.Einops

/-- User-supplied lengths for named axes. -/
abbrev SupplementaryLengths := List (String × Nat)

namespace SupplementaryLengths

/-- Names in a supplementary-length list, preserving user order. -/
@[expose] def names (lengths : SupplementaryLengths) : List String :=
  lengths.map Prod.fst

end SupplementaryLengths

/-- A possibly incomplete assignment of elementary-axis lengths. -/
abbrev PartialAxisLengths := AxisId → Option Nat

/--
The length of an axis before any shape equation is solved, over any type `δ` of dimensions: an
anonymous numeric axis has its value, read by `ofNat`, and a named axis its supplied length. The
checker seeds its solution with it at `Nat` (`PartialAxisLengths.seed`), and the symbolic
elaborator at dimension expressions.
-/
@[expose] def AxisId.seedLength {δ : Type} (ofNat : Nat → δ)
    (supplementary : List (String × δ)) : AxisId → Option δ
  | .named name => supplementary.lookup name
  | .anonymous value _ => some (ofNat value)
  | .ellipsis _ => none

namespace PartialAxisLengths

/-- Seed an assignment from anonymous literals and named supplementary lengths. -/
@[expose] def seed (supplementary : SupplementaryLengths) : PartialAxisLengths :=
  AxisId.seedLength (fun value => value) supplementary

/-- Update one elementary-axis length. -/
@[expose] def set (lengths : PartialAxisLengths) (axis : AxisId) (length : Nat) :
    PartialAxisLengths :=
  fun candidate => if candidate = axis then some length else lengths candidate

end PartialAxisLengths

/-- Multiply the resolved lengths of a list of elementary axes. -/
def PartialAxisLengths.resolvedProduct (lengths : PartialAxisLengths) :
    List AxisId → Option Nat
  | [] => some 1
  | axis :: axes => do
      let head ← lengths axis
      let tail ← resolvedProduct lengths axes
      pure (head * tail)

/--
The semantic data of a checked transformation.

Axis lengths are total because every resolution obligation is discharged before
a plan is built, so the checker's temporary `Option`-valued assignment never
reaches semantics, lowering or symbolic elaboration.
-/
structure TransformPlan where
  /-- Parsed and ellipsis-expanded transformation with structural proofs. -/
  normalization : CheckedNormalization
  /-- Total length assignment for every logical elementary axis. -/
  axisLength : AxisId → Nat
  /-- Physical output induced by grouped output axes (`Valid.outputShape_eq`). It is stored, not
  computed, so that a symbolic plan carries the output shape the caller's expected type writes. -/
  outputShape : Shape

namespace TransformPlan

/-- The normalized transformation underlying a checked plan. -/
@[expose] def normalized (plan : TransformPlan) : NormalForm :=
  plan.normalization.normalForm

/-- The structural facts of the normalized transformation, which its normalization carries. -/
theorem valid_normalized (plan : TransformPlan) : plan.normalized.Valid :=
  plan.normalization.valid

/-- Input axes followed by output axes, so an axis on both sides appears twice. -/
@[expose] def allAxes (plan : TransformPlan) : List AxisId :=
  plan.normalized.inputAxes ++ plan.normalized.outputAxes

/-- Input dimensions reconstructed from resolved elementary-axis lengths. -/
@[expose] def inferredInput (plan : TransformPlan) : Shape :=
  AxisTuple.groupedShape plan.axisLength plan.normalized.inputGroups

/-- Output dimensions reconstructed from resolved elementary-axis lengths. -/
@[expose] def inferredOutput (plan : TransformPlan) : Shape :=
  AxisTuple.groupedShape plan.axisLength plan.normalized.outputGroups

/-- Whether every anonymous numeric axis keeps its literal length. -/
@[expose] def isLiteralAxisAssignmentValid (plan : TransformPlan) : Bool :=
  plan.allAxes.all fun axis =>
    match axis with
    | .anonymous value _ => plan.axisLength axis == value
    | _ => true

/-- The semantic facts certified for every transformation plan, beyond the structural facts of its
normalization (`valid_normalized`). -/
structure Valid (plan : TransformPlan) : Prop where
  /-- Every anonymous numeric axis retains the length written in the pattern. -/
  isLiteralAxisAssignmentValid_eq_true : plan.isLiteralAxisAssignmentValid = true
  /-- Resolved logical-axis lengths reconstruct the physical input shape. -/
  inferredInput_eq : plan.inferredInput = plan.normalized.inputShape
  /-- The stored output shape is exactly the shape induced by the output groups. -/
  outputShape_eq : plan.outputShape = plan.inferredOutput

end TransformPlan

/-- A transformation of kind `kind` bundled with every invariant required by semantics and
lowering. -/
structure Transform (kind : TransformKind) where
  /-- Total semantic plan produced by shape checking. -/
  plan : TransformPlan
  /-- Proof that all lengths and physical shapes agree with the normalized pattern. -/
  valid : plan.Valid
  /-- The normalized pattern obeys the axis rules of `kind`. -/
  kind_eq : plan.normalized.kind = kind

namespace Transform

/-- Rearrange preserves every input elementary axis in its output. -/
theorem input_subset_of_rearrange (checked : Transform .rearrange) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.inputAxes →
      axis ∈ checked.plan.normalized.outputAxes :=
  checked.plan.valid_normalized.input_subset_of_rearrange checked.kind_eq

/-- Rearrange introduces no output elementary axis absent from its input. -/
theorem output_subset_of_rearrange (checked : Transform .rearrange) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.outputAxes →
      axis ∈ checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.output_subset_of_rearrange checked.kind_eq

/-- The elementary output axes of a rearrange are a permutation of its input axes. -/
theorem outputAxes_perm_of_rearrange (checked : Transform .rearrange) :
    checked.plan.normalized.outputAxes.Perm checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.outputAxes_perm_of_rearrange checked.kind_eq

/-- Expand retains every input elementary axis and may add new output axes. -/
theorem input_subset_of_expand (checked : Transform .expand) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.inputAxes →
      axis ∈ checked.plan.normalized.outputAxes :=
  checked.plan.valid_normalized.input_subset_of_expand checked.kind_eq

/-- Reduce retains only elementary axes already present in its input. -/
theorem output_subset_of_reduce (checked : Transform .reduce) :
    ∀ ⦃axis⦄, axis ∈ checked.plan.normalized.outputAxes →
      axis ∈ checked.plan.normalized.inputAxes :=
  checked.plan.valid_normalized.output_subset_of_reduce checked.kind_eq

end Transform

/-- Whether every supplied name occurs in the normalized pattern. -/
private def supplementaryUsed (normalized : NormalForm)
    (supplementary : SupplementaryLengths) : Bool :=
  let names := (normalized.inputAxes ++ normalized.outputAxes).filterMap fun axis =>
    match axis with
    | .named name => some name
    | _ => none
  supplementary.all fun item => names.contains item.1

namespace PartialAxisLengths

/-- `resolved` keeps every length that `lengths` assigns. -/
def Extends (lengths resolved : PartialAxisLengths) : Prop :=
  ∀ axis length, lengths axis = some length → resolved axis = some length

theorem Extends.trans {lengths middle resolved : PartialAxisLengths}
    (first : Extends lengths middle) (second : Extends middle resolved) :
    Extends lengths resolved :=
  fun axis length h => second axis length (first axis length h)

/-- Setting an unassigned axis keeps every assigned length. -/
theorem extends_set {lengths : PartialAxisLengths} {axis : AxisId} (length : Nat)
    (hNone : lengths axis = none) : Extends lengths (lengths.set axis length) := by
  intro candidate value h
  unfold set
  split
  · subst candidate; simp [hNone] at h
  · exact h

/-- A product resolved under `lengths` is resolved, to the same value, under an extension. -/
theorem resolvedProduct_of_extends {lengths resolved : PartialAxisLengths}
    (hExtends : Extends lengths resolved) :
    {group : List AxisId} → {product : Nat} → resolvedProduct lengths group = some product →
      resolvedProduct resolved group = some product
  | [], _, h => h
  | axis :: group, product, h => by
      simp only [resolvedProduct, Option.bind_eq_bind, Option.pure_def,
        Option.bind_eq_some_iff, Option.some.injEq] at h ⊢
      obtain ⟨head, hHead, tail, hTail, rfl⟩ := h
      exact ⟨head, hExtends _ _ hHead, tail, resolvedProduct_of_extends hExtends hTail, rfl⟩

/-- A resolved product is the product of the lengths, read with default zero. -/
theorem prod_of_resolvedProduct {lengths : PartialAxisLengths} :
    {group : List AxisId} → {product : Nat} → resolvedProduct lengths group = some product →
      (group.map fun axis => (lengths axis).getD 0).prod = product
  | [], _, h => by simpa [resolvedProduct] using h
  | axis :: group, product, h => by
      simp only [resolvedProduct, Option.bind_eq_bind, Option.pure_def,
        Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨head, hHead, tail, hTail, rfl⟩ := h
      simp [hHead, prod_of_resolvedProduct hTail]

/-- A group whose axes are all assigned has a resolved product. -/
theorem resolvedProduct_of_isSome {lengths : PartialAxisLengths} :
    {group : List AxisId} → (∀ axis ∈ group, (lengths axis).isSome) →
      resolvedProduct lengths group = some (group.map fun axis => (lengths axis).getD 0).prod
  | [], _ => rfl
  | axis :: group, h => by
      obtain ⟨head, hHead⟩ := Option.isSome_iff_exists.mp (h axis List.mem_cons_self)
      simp [resolvedProduct, hHead,
        resolvedProduct_of_isSome fun other hOther => h other (List.mem_cons_of_mem _ hOther)]

/-- The one unassigned axis of a group is unassigned. -/
theorem none_of_filter_isNone_eq {lengths : PartialAxisLengths} {group : List AxisId}
    {unknown : AxisId} (hUnknown : group.filter (fun axis => (lengths axis).isNone) = [unknown]) :
    lengths unknown = none := by
  have := (List.mem_filter.mp (hUnknown ▸ List.mem_singleton_self unknown)).2
  simpa using this

/--
Setting the one unassigned axis of a group to `dimension / knownProduct`, where `knownProduct`
is the resolved product of the other axes and divides `dimension`, resolves the group to
`dimension`.
-/
theorem resolvedProduct_set_of_unknown {lengths : PartialAxisLengths} {group : List AxisId}
    {unknown : AxisId} {knownProduct dimension : Nat}
    (hUnknown : group.filter (fun axis => (lengths axis).isNone) = [unknown])
    (hKnown :
      resolvedProduct lengths (group.filter fun axis => axis != unknown) = some knownProduct)
    (hDivides : knownProduct ∣ dimension) :
    resolvedProduct (lengths.set unknown (dimension / knownProduct)) group = some dimension := by
  have hUnknownNone := none_of_filter_isNone_eq hUnknown
  have hCount : group.count unknown = 1 := by
    rw [← List.count_filter (p := fun axis => (lengths axis).isNone) (by simp [hUnknownNone]),
      hUnknown, List.count_singleton_self]
  have hOthers : ∀ axis ∈ group, axis ≠ unknown → (lengths axis).isSome := by
    intro axis hAxis hNe
    by_contra hNone
    have : axis ∈ [unknown] := hUnknown ▸ List.mem_filter.mpr ⟨hAxis, by simpa using hNone⟩
    exact hNe (List.mem_singleton.mp this)
  rw [resolvedProduct_of_isSome (fun axis hAxis => by
    unfold set; split
    · rfl
    · exact hOthers axis hAxis ‹_›)]
  congr 1
  have hSplit : ∀ (axes : List AxisId) (length : AxisId → Nat),
      (axes.map length).prod =
        length unknown ^ axes.count unknown *
          ((axes.filter fun axis => axis != unknown).map length).prod := by
    intro axes length
    induction axes with
    | nil => simp
    | cons axis axes ih =>
        by_cases hAxis : axis = unknown
        · subst hAxis
          simp [ih, Nat.pow_succ, Nat.mul_comm]
          rw [Nat.mul_assoc]
        · simp [hAxis, ih, Nat.mul_left_comm]
  rw [hSplit, hCount, pow_one]
  have hFiltered : ∀ axis ∈ group.filter (fun axis => axis != unknown),
      ((lengths.set unknown (dimension / knownProduct)) axis).getD 0 = (lengths axis).getD 0 := by
    intro axis hAxis
    have hNe : axis ≠ unknown := by simpa using (List.mem_filter.mp hAxis).2
    simp [set, hNe]
  rw [List.map_congr_left hFiltered, prod_of_resolvedProduct hKnown]
  simp [set, Nat.div_mul_cancel hDivides]

/-- Groups that resolve to their dimensions reconstruct the shape from the resolved lengths. -/
theorem groupedShape_of_resolvedProduct {resolved : PartialAxisLengths} :
    {groups : List (List AxisId)} → {dimensions : Shape} →
      List.Forall₂ (fun group dimension => resolvedProduct resolved group = some dimension)
        groups dimensions →
      AxisTuple.groupedShape (fun axis => (resolved axis).getD 0) groups = dimensions
  | _, _, .nil => rfl
  | _, _, .cons hGroup hGroups =>
      congrArg₂ List.cons (prod_of_resolvedProduct hGroup) (groupedShape_of_resolvedProduct hGroups)

end PartialAxisLengths

/-- An extension of the seeded lengths keeps the length of every anonymous numeric axis. -/
theorem TransformPlan.isLiteralAxisAssignmentValid_of_extends {supplementary : SupplementaryLengths}
    {resolved : PartialAxisLengths}
    (hExtends : (PartialAxisLengths.seed supplementary).Extends resolved)
    (plan : TransformPlan) (hLength : plan.axisLength = fun axis => (resolved axis).getD 0) :
    plan.isLiteralAxisAssignmentValid = true := by
  simp only [isLiteralAxisAssignmentValid, List.all_eq_true]
  intro axis _
  cases axis with
  | anonymous value span => simp [hLength, hExtends (.anonymous value span) value rfl]
  | named _ => rfl
  | ellipsis _ => rfl

/--
One equation of the shapes of a transformation, over dimensions of type `δ`: the lengths of the
axes of `group` multiply to `dimension`, a dimension of the input or of the expected output.
-/
structure ShapeEquation (δ : Type) where
  /-- The elementary axes of one group. -/
  group : List AxisId
  /-- The physical dimension the group spans. -/
  dimension : δ
  /-- Whether `dimension` is an input dimension rather than an expected output dimension. -/
  input : Bool

/--
The shape equations of a normalized transformation: one per input group and, rank for rank, one per
output group of the expected output dimensions, which may be empty. `TransformPattern.check` solves
them over `Nat`, and the elaborator over `Nat` expressions of a symbolic shape.
-/
@[expose] def NormalForm.shapeEquations {δ : Type} (normalized : NormalForm)
    (inputDimensions outputDimensions : List δ) : List (ShapeEquation δ) :=
  (normalized.inputGroups.zip inputDimensions).map (fun pair => ⟨pair.1, pair.2, true⟩) ++
    (normalized.outputGroups.zip outputDimensions).map fun pair => ⟨pair.1, pair.2, false⟩

/-- Lengths that satisfy the shape equations resolve each input group to its dimension. -/
theorem NormalForm.forall₂_of_shapeEquations {normalized : NormalForm}
    {inputDimensions outputDimensions : Shape} {resolved : PartialAxisLengths}
    (hLength : normalized.inputGroups.length = inputDimensions.length)
    (hSolved : ∀ equation ∈ normalized.shapeEquations inputDimensions outputDimensions,
      PartialAxisLengths.resolvedProduct resolved equation.group = some equation.dimension) :
    List.Forall₂ (fun group dimension =>
        PartialAxisLengths.resolvedProduct resolved group = some dimension)
      normalized.inputGroups inputDimensions := by
  refine List.forall₂_iff_zip.mpr ⟨hLength, fun hMember => ?_⟩
  exact hSolved ⟨_, _, true⟩ (List.mem_append_left _ (List.mem_map.mpr ⟨_, hMember, rfl⟩))

/--
One pass over shape equations in order. An equation whose axes all have lengths is checked, one with
a single axis of unknown length gives it the quotient of the dimension by the product of the
others, and one with more unknown axes waits. So does one whose single unknown axis stands beside a
zero product of the others in a zero dimension, which every length of that axis satisfies; a
nonzero dimension there is a mismatch. Success gives an extension of `lengths` and the waiting
equations, and the extension satisfies every other equation.
-/
private def solvePass (left right : Span) :
    (equations : List (ShapeEquation Nat)) → (lengths : PartialAxisLengths) →
      CheckResult {result : PartialAxisLengths × List (ShapeEquation Nat) //
        lengths.Extends result.1 ∧ ∀ equation ∈ equations, equation ∈ result.2 ∨
          PartialAxisLengths.resolvedProduct result.1 equation.group = some equation.dimension}
  | [], lengths => .ok ⟨(lengths, []), fun _ _ h => h, by simp⟩
  | equation :: equations, lengths => do
      let span := if equation.input then left else right
      let side := if equation.input then "input" else "output"
      let dimension := equation.dimension
      match hUnknown : equation.group.filter (fun axis => (lengths axis).isNone) with
      | [] =>
          match hResolved : PartialAxisLengths.resolvedProduct lengths equation.group with
          | none =>
              .error
                { code := .invariantFailed
                  message := s!"a resolved {side} group contains an unresolved axis"
                  span }
          | some product =>
              if hProduct : product = dimension then
                let ⟨result, hExtends, hRest⟩ ← solvePass left right equations lengths
                pure ⟨result, hExtends, fun other hOther => by
                  rcases List.mem_cons.mp hOther with rfl | hOther
                  · exact .inr (PartialAxisLengths.resolvedProduct_of_extends hExtends
                      (hResolved.trans (congrArg some hProduct)))
                  · exact hRest other hOther⟩
              else
                .error
                  { code := .dimensionMismatch
                    message :=
                      s!"{side} dimension {dimension} does not equal expected product {product}"
                    span }
      | [unknown] =>
          let knownAxes := equation.group.filter fun axis => axis != unknown
          match hKnown : PartialAxisLengths.resolvedProduct lengths knownAxes with
          | none =>
              .error
                { code := .invariantFailed
                  message := "known factors contain an unresolved axis"
                  span }
          | some knownProduct =>
              if knownProduct = 0 then
                if dimension = 0 then
                  let ⟨result, hExtends, hRest⟩ ← solvePass left right equations lengths
                  pure ⟨(result.1, equation :: result.2), hExtends, fun other hOther => by
                    rcases List.mem_cons.mp hOther with rfl | hOther
                    · exact .inl List.mem_cons_self
                    · exact (hRest other hOther).imp_left (List.mem_cons_of_mem _)⟩
                else
                  .error
                    { code := .dimensionMismatch
                      message := s!"nonzero {side} dimension {dimension} has a zero known product"
                      span }
              else if hDivisible : dimension % knownProduct = 0 then
                let inferred := dimension / knownProduct
                let ⟨result, hExtends, hRest⟩ ←
                  solvePass left right equations (lengths.set unknown inferred)
                pure ⟨result,
                  (PartialAxisLengths.extends_set inferred
                    (PartialAxisLengths.none_of_filter_isNone_eq hUnknown)).trans hExtends,
                  fun other hOther => by
                    rcases List.mem_cons.mp hOther with rfl | hOther
                    · exact .inr (PartialAxisLengths.resolvedProduct_of_extends hExtends
                        (PartialAxisLengths.resolvedProduct_set_of_unknown hUnknown hKnown
                          (Nat.dvd_of_mod_eq_zero hDivisible)))
                    · exact hRest other hOther⟩
              else
                .error
                  { code := .dimensionMismatch
                    message :=
                      s!"{side} dimension {dimension} is not divisible by known product " ++
                        s!"{knownProduct}"
                    span }
      | _ =>
          let ⟨result, hExtends, hRest⟩ ← solvePass left right equations lengths
          pure ⟨(result.1, equation :: result.2), hExtends, fun other hOther => by
            rcases List.mem_cons.mp hOther with rfl | hOther
            · exact .inl List.mem_cons_self
            · exact (hRest other hOther).imp_left (List.mem_cons_of_mem _)⟩

/--
Solve shape equations in passes until none waits. Another pass runs only when fewer equations wait
than were solved, so `fuel`, the number of equations, bounds the passes. When none fewer wait, the
first waiting equation is reported: it has more than one unknown factor, or one beside a zero
product of the others. Success gives an extension of `lengths` that satisfies every equation.
-/
private def solveEquations (left right : Span) :
    (fuel : Nat) → (equations : List (ShapeEquation Nat)) → (lengths : PartialAxisLengths) →
      CheckResult {resolved : PartialAxisLengths // lengths.Extends resolved ∧
        ∀ equation ∈ equations,
          PartialAxisLengths.resolvedProduct resolved equation.group = some equation.dimension}
  | fuel, equations, lengths => do
      let ⟨result, hExtends, hSolved⟩ ← solvePass left right equations lengths
      let unknownFactors (equation : ShapeEquation Nat) : Diagnostic CheckError :=
        { code := .cannotInferAxis
          message :=
            if (equation.group.filter fun axis => (result.1 axis).isNone).length = 1 then
              "a missing factor cannot be inferred from a zero product"
            else
              s!"a composite {if equation.input then "input" else "output"} axis has more " ++
                "than one unknown factor"
          span := if equation.input then left else right }
      match hWaiting : result.2, fuel with
      | [], _ =>
          pure ⟨result.1, hExtends, fun equation hEquation =>
            (hSolved equation hEquation).resolve_left (by simp [hWaiting])⟩
      | first :: waiting, fuel + 1 =>
          if (first :: waiting).length < equations.length then
            let ⟨resolved, hRestExtends, hRest⟩ ←
              solveEquations left right fuel (first :: waiting) result.1
            pure ⟨resolved, hExtends.trans hRestExtends, fun equation hEquation =>
              (hSolved equation hEquation).elim (fun h => hRest equation (hWaiting ▸ h))
                (PartialAxisLengths.resolvedProduct_of_extends hRestExtends)⟩
          else
            .error (unknownFactors first)
      | first :: _, 0 => .error (unknownFactors first)

/-- Explain why a normalized axis has no resolved length. -/
private def missingAxisMessage : AxisId → String
  | .named name => s!"axis '{name}' requires a supplied length"
  | .anonymous value _ => s!"anonymous axis {value} unexpectedly has no literal length"
  | .ellipsis index => s!"ellipsis axis {index} could not be inferred"

/--
Normalize a transformation pattern against a concrete input shape and resolve every axis length from
the shape equations (`NormalForm.shapeEquations`), the supplied named-axis lengths and, when it is
given, the expected output shape.

Each supplied name must occur in the pattern and be given once. Output axes that neither the input
nor the expected output determines need a supplied length.
-/
def TransformPattern.check (kind : TransformKind) (pattern : TransformPattern)
    (inputShape : Shape) (supplementary : SupplementaryLengths := [])
    (expectedOutput : Option Shape := none) : CheckResult (Transform kind) := do
  let ⟨normalization, hKind⟩ ← normalize kind pattern inputShape
  if supplementary.names.Nodup then
    let normalized := normalization.normalForm
    if supplementaryUsed normalized supplementary = true then
      let outputDimensions ←
        match expectedOutput with
        | none => pure []
        | some output =>
            if output.length = normalized.outputGroups.length then
              pure output
            else
              .error
                { code := .dimensionMismatch
                  message :=
                    s!"expected output rank {output.length} does not equal the pattern's " ++
                      s!"output rank {normalized.outputGroups.length}"
                  span := pattern.right.span }
      let equations := normalized.shapeEquations normalized.inputShape outputDimensions
      let ⟨resolved, hExtends, hSolved⟩ ←
        solveEquations pattern.left.span pattern.right.span equations.length equations
          (PartialAxisLengths.seed supplementary)
      match normalized.outputAxes.find? (fun axis => (resolved axis).isNone) with
      | some axis =>
          .error
            { code := .missingAxisLength
              message := missingAxisMessage axis
              span := pattern.right.span }
      | none =>
          let axisLength := fun axis => (resolved axis).getD 0
          let output := AxisTuple.groupedShape axisLength normalized.outputGroups
          let plan : TransformPlan :=
            { normalization
              axisLength
              outputShape := output }
          .ok
            ⟨plan,
              { isLiteralAxisAssignmentValid_eq_true :=
                  TransformPlan.isLiteralAxisAssignmentValid_of_extends hExtends plan rfl
                inferredInput_eq := PartialAxisLengths.groupedShape_of_resolvedProduct
                  (NormalForm.forall₂_of_shapeEquations
                    normalization.valid.inputGroups_length hSolved)
                outputShape_eq := rfl },
              hKind⟩
    else
      .error
        { code := .unusedAxisLength
          message := "a supplied axis length is not used by the transformation"
          span := pattern.span }
  else
    .error
      { code := .duplicateAxisLength
        message := "an axis length was supplied more than once"
        span := pattern.span }

end TorchLean.Einops

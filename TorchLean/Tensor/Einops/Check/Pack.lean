/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Check.Diagnostic
public import TorchLean.Tensor.Shape.Coord
public import TorchLean.Tensor.Einops.Syntax.Einsum -- shake: keep
public import TorchLean.Tensor.Einops.Syntax.Pack -- shake: keep
public import TorchLean.Tensor.Einops.Syntax.Transform -- shake: keep

/-!
# Concrete pack and unpack checking

The packing pattern has a fixed leading region, one `*`, and a fixed trailing
region. Inputs may have different ranks because `*` captures an arbitrary
middle shape. A checked plan records the common fixed shapes and proves that
every component decomposes as

```text
leadingShape ++ starShape ++ trailingShape.
```

The same `Pack` certificate serves both directions. `PackPattern.check` rejects
an empty input family and takes the fixed shapes from its first tensor.
`checkUnpack` takes them from the packed tensor and resolves the requested star
shapes, so it can also certify empty metadata, which needs a packed axis of
length zero.

Requested unpack dimensions are integers so that `-1` can denote one inferred
dimension, and every other dimension must be nonnegative. Resolution rejects
multiple inferred dimensions, non-divisible residual lengths, underdetermined
zero products, and metadata whose segment lengths do not exactly partition
the packed axis.
-/

public section

namespace TorchLean.Einops

/-- The number of fixed axes surrounding `*` in a packing pattern. -/
@[expose] def PackPattern.explicitRank (pattern : PackPattern) : Nat :=
  pattern.before.length + pattern.after.length

/-!
The regions of a component's dimensions are stated once over any type `δ` of dimensions. The
checkers read them at `Nat`, and the pack elaborator reads them at the symbolic dimension
expressions of the component types.
-/

/-- The fixed dimensions written before `*`: the first `pattern.before.length` dimensions. -/
@[expose] def PackPattern.leadingRegion {δ : Type} (pattern : PackPattern)
    (dimensions : List δ) : List δ :=
  dimensions.take pattern.before.length

/-- The fixed dimensions written after `*` in one component: its last `pattern.after.length`
dimensions. -/
@[expose] def PackPattern.trailingRegion {δ : Type} (pattern : PackPattern)
    (dimensions : List δ) : List δ :=
  dimensions.drop (dimensions.length - pattern.after.length)

/-- The fixed dimensions after the packed axis of a packed tensor. -/
@[expose] def PackPattern.packedTrailingRegion {δ : Type} (pattern : PackPattern)
    (dimensions : List δ) : List δ :=
  dimensions.drop (pattern.before.length + 1)

/--
The middle shape captured by `*` in one component.

Checked components have enough dimensions for both fixed regions, so the
subtraction removes exactly those regions.
-/
@[expose] def PackPattern.starShape {δ : Type} (pattern : PackPattern)
    (dimensions : List δ) : List δ :=
  (dimensions.drop pattern.before.length).take
    (dimensions.length - explicitRank pattern)

/--
A pack/unpack shape plan carrying the invariants that the semantics uses.

`leadingShape` and `trailingShape` are stored because strict unpacking may
produce an empty component family, from which the fixed dimensions cannot be
recovered. Component star shapes, segment lengths, metadata, offsets and the
packed output shape are derived from the stored fields.
-/
structure Pack where
  /-- Parsed packing pattern shared by pack and unpack. -/
  pattern : PackPattern
  /-- Shapes of the unpacked components, in segment order. -/
  inputShapes : List Shape
  /-- Fixed dimensions preceding every component's star region. -/
  leadingShape : Shape
  /-- Fixed dimensions following every component's star region. -/
  trailingShape : Shape
  /-- The stored leading shape has the rank written before `*`. -/
  leadingShape_length : leadingShape.length = pattern.before.length
  /-- The stored trailing shape has the rank written after `*`. -/
  trailingShape_length : trailingShape.length = pattern.after.length
  /-- Every component decomposes into the shared prefix, its star region, and suffix. -/
  inputShapes_get :
    ∀ component : Fin inputShapes.length,
      inputShapes.get component =
        leadingShape ++
          PackPattern.starShape pattern (inputShapes.get component) ++
          trailingShape

namespace Pack

/-- The middle shape represented by one checked component. -/
@[expose] def starShape (checked : Pack)
    (component : Fin checked.inputShapes.length) : Shape :=
  PackPattern.starShape checked.pattern (checked.inputShapes.get component)

/-- Pack metadata in component order. -/
@[expose] def starShapes (checked : Pack) : List Shape :=
  checked.inputShapes.map (PackPattern.starShape checked.pattern)

/-- Flattened lengths of all packed middle regions. -/
@[expose] def segmentLengths (checked : Pack) : List Nat :=
  checked.starShapes.map Shape.size

/-- The length of the concatenated packed axis. -/
@[expose] def packedAxisLength (checked : Pack) : Nat :=
  checked.segmentLengths.sum

/-- Shape of the packed tensor. -/
@[expose] def packedShape (checked : Pack) : Shape :=
  checked.leadingShape ++ checked.packedAxisLength :: checked.trailingShape

/-- Pack metadata has one entry for every input component. -/
@[simp] theorem starShapes_length (checked : Pack) :
    checked.starShapes.length = checked.inputShapes.length := by
  simp [starShapes]

/-- Segment lengths have one entry for every input component. -/
@[simp] theorem segmentLengths_length (checked : Pack) :
    checked.segmentLengths.length = checked.inputShapes.length := by
  simp [segmentLengths]

/--
Match each input component with its metadata segment.

The two lists have equal length by construction. Naming this equivalence
keeps the dependent component-to-segment transport identical in checking,
semantics, and lowering.
-/
def segmentEquiv (checked : Pack) :
    Fin checked.inputShapes.length ≃ Fin checked.segmentLengths.length :=
  finCongr checked.segmentLengths_length.symm

/--
Matching a component with its metadata segment preserves its position in the
component list.
-/
@[simp] theorem segmentEquiv_val (checked : Pack)
    (component : Fin checked.inputShapes.length) :
    (checked.segmentEquiv component).val = component.val := by
  rfl

/-- Metadata at a component index is its checked star shape. -/
@[simp] theorem starShapes_get (checked : Pack)
    (component : Fin checked.starShapes.length) :
    checked.starShapes[component.val] =
      checked.starShape
        (Fin.cast checked.starShapes_length component) := by
  simp [starShapes, starShape]
  rfl

/-- A segment length is the row-major size of its metadata shape. -/
@[simp] theorem segmentLengths_get (checked : Pack)
    (segment : Fin checked.segmentLengths.length) :
    checked.segmentLengths[segment.val] =
      Shape.size
        (checked.starShape
          (Fin.cast checked.segmentLengths_length segment)) := by
  simp [segmentLengths, starShapes, starShape]
  rfl

/--
The segment selected by an input component has the row-major size of that
component's star region.
-/
@[simp] theorem getElem_segmentLengths (checked : Pack)
    (component : Fin checked.inputShapes.length) :
    checked.segmentLengths[component.val] =
      Shape.size (checked.starShape component) := by
  simpa using
    checked.segmentLengths_get
      (Fin.cast checked.segmentLengths_length.symm component)

/--
Looking up the metadata segment selected for a component yields the size of
that component's star region.
-/
theorem segmentLengths_segmentEquiv
    (checked : Pack)
    (component : Fin checked.inputShapes.length) :
    checked.segmentLengths.get
        (checked.segmentEquiv component) =
      Shape.size (checked.starShape component) := by
  simp [segmentEquiv]

/--
Pack metadata is exactly the checked star-shape family in input order.

This extensional form is useful when clients consume metadata through finite
component indices rather than list lookup.
-/
theorem starShapes_eq_ofFn (checked : Pack) :
    checked.starShapes =
      List.ofFn fun component : Fin checked.inputShapes.length =>
        checked.starShape component := by
  rw [starShapes, ← List.ofFn_getElem_eq_map]
  rfl

/--
Flattening the star region into one axis preserves every component's number
of scalar entries.
-/
theorem input_size_eq_flattened (checked : Pack)
    (component : Fin checked.inputShapes.length) :
    Shape.size (checked.inputShapes.get component) =
      Shape.size
        (checked.leadingShape ++
          Shape.size (checked.starShape component) ::
          checked.trailingShape) := by
  rw [checked.inputShapes_get component]
  simp [starShape, Shape.size_append]

/--
Reshaping one input component to its checked segment shape preserves the
number of entries.
-/
theorem input_size_eq_segment (checked : Pack)
    (component : Fin checked.inputShapes.length) :
    Shape.size (checked.inputShapes.get component) =
      Shape.size
        (checked.leadingShape ++
          checked.segmentLengths.get
              (checked.segmentEquiv component) ::
            checked.trailingShape) := by
  rw [checked.segmentLengths_segmentEquiv]
  exact checked.input_size_eq_flattened component

end Pack

namespace PackPattern

/--
A component with both fixed regions, whose first and last dimensions are `leadingShape` and
`trailingShape`, is its star shape between them.
-/
theorem eq_append_starShape (pattern : PackPattern) {leadingShape trailingShape inputShape : Shape}
    (hRank : explicitRank pattern ≤ inputShape.length)
    (hLeading : pattern.leadingRegion inputShape = leadingShape)
    (hTrailing : pattern.trailingRegion inputShape = trailingShape) :
    inputShape = leadingShape ++ starShape pattern inputShape ++ trailingShape := by
  subst hLeading hTrailing
  unfold leadingRegion trailingRegion starShape explicitRank at *
  rw [← List.take_add,
    show pattern.before.length +
        (inputShape.length - (pattern.before.length + pattern.after.length)) =
      inputShape.length - pattern.after.length by omega,
    List.take_append_drop]

/--
Validate rank and fixed-prefix/suffix agreement for every component in a pack family. Success
gives each component as its star shape between `leadingShape` and `trailingShape`.
-/
@[expose] def checkComponents (pattern : PackPattern)
    (leadingShape trailingShape : Shape) :
    (inputShapes : List Shape) → Nat →
      CheckResult (PLift (∀ inputShape ∈ inputShapes,
        inputShape = leadingShape ++ starShape pattern inputShape ++ trailingShape))
  | [], _ => .ok ⟨by simp⟩
  | inputShape :: inputShapes, component => do
      if hRank : explicitRank pattern ≤ inputShape.length then
        if hLeading : pattern.leadingRegion inputShape = leadingShape then
          if hTrailing : pattern.trailingRegion inputShape = trailingShape then
            let ⟨rest⟩ ←
              checkComponents pattern leadingShape trailingShape inputShapes (component + 1)
            return ⟨List.forall_mem_cons.mpr
              ⟨eq_append_starShape pattern hRank hLeading hTrailing, rest⟩⟩
          else
            .error
              { code := .packDimensionMismatch
                message :=
                  s!"pack component {component} has trailing dimensions " ++
                    "that disagree with the first component"
                span :=
                  match pattern.after.getLast? with
                  | some axis => axis.span
                  | none => pattern.packed }
        else
          .error
            { code := .packDimensionMismatch
              message :=
                s!"pack component {component} has leading dimensions " ++
                  "that disagree with the first component"
              span :=
                match pattern.before.head? with
                | some axis => axis.span
                | none => pattern.packed }
      else
        .error
          { code := .packRankMismatch
            message :=
              s!"pack component {component} has rank {inputShape.length}, " ++
                s!"but the pattern requires at least {explicitRank pattern} fixed axes"
            span := pattern.span }

/--
Check the components against fixed regions of the pattern's ranks and bundle the decompositions
that `checkComponents` returns into the dependent `Pack` certificate consumed by semantics and
lowering.
-/
@[expose] def certifyComponents (pattern : PackPattern)
    (inputShapes : List Shape) (leadingShape trailingShape : Shape)
    (hLeading : leadingShape.length = pattern.before.length)
    (hTrailing : trailingShape.length = pattern.after.length) :
    CheckResult Pack := do
  let ⟨hInputs⟩ ← checkComponents pattern leadingShape trailingShape inputShapes 0
  pure
    { pattern
      inputShapes
      leadingShape
      trailingShape
      leadingShape_length := hLeading
      trailingShape_length := hTrailing
      inputShapes_get := fun component => hInputs _ (List.get_mem inputShapes component) }

end PackPattern

/--
Check a nonempty family of tensor shapes for packing.

The first component determines fixed leading and trailing dimensions. Every
other component must agree at those positions, while its star region may have
any finite shape, including an empty shape or zero dimensions.
-/
@[expose] def PackPattern.check (pattern : PackPattern)
    (inputShapes : List Shape) : CheckResult Pack := do
  match inputShapes with
  | [] =>
      .error
        { code := .emptyPackInput
          message := "pack requires at least one input tensor"
          span := pattern.packed }
  | firstShape :: _ =>
      if hRank : explicitRank pattern ≤ firstShape.length then
        let leadingShape := pattern.leadingRegion firstShape
        let trailingShape := pattern.trailingRegion firstShape
        certifyComponents
          pattern inputShapes leadingShape trailingShape
          (by
            simp only [leadingShape, leadingRegion, List.length_take]
            unfold explicitRank at hRank; omega)
          (by
            simp only [trailingShape, trailingRegion, List.length_drop]
            unfold explicitRank at hRank; omega)
      else
        .error
          { code := .packRankMismatch
            message :=
              s!"pack component 0 has rank {firstShape.length}, " ++
                s!"but the pattern requires at least {explicitRank pattern} fixed axes"
            span := pattern.span }

/--
Integer star shapes accepted by the public unpack checker, written as in Python: nonnegative
extents, and `-1` for at most one dimension inferred from the packed axis.
-/
abbrev RequestedShapes := List (List Int)

/-- One requested unpack dimension: a known extent, zero included, or the inferred one. -/
inductive RequestedDimension where
  /-- A dimension of the given extent. -/
  | known (extent : Nat)
  /-- The dimension written `-1`, inferred from the packed-axis length. -/
  | inferred
deriving Repr

/--
A decoded unpack request: star shapes whose extents are all known, or star shapes with one
inferred dimension.
-/
inductive UnpackRequest where
  /-- Every extent is known. -/
  | known (shapes : List Shape)
  /-- The star shapes `before`, then `left`, the inferred dimension and `right`, then `after`. -/
  | inferred (before : List Shape) (left right : Shape) (after : List Shape)
deriving Repr

namespace RequestedDimension

/-- The extents of a decoded star shape, or `none` if one is inferred. -/
@[expose] def knownShape? : List RequestedDimension → Option Shape
  | [] => some []
  | .known extent :: dimensions => (knownShape? dimensions).map (extent :: ·)
  | .inferred :: _ => none

/--
Split a decoded star shape at its inferred dimension: `.inl` its extents when all are known,
`.inr (left, right)` the extents around its one inferred dimension, and `none` for two.
-/
@[expose] def split : List RequestedDimension → Option (Shape ⊕ Shape × Shape)
  | [] => some (.inl [])
  | .known extent :: dimensions =>
      (split dimensions).map fun
        | .inl shape => .inl (extent :: shape)
        | .inr (left, right) => .inr (extent :: left, right)
  | .inferred :: dimensions => (knownShape? dimensions).map fun right => .inr ([], right)

end RequestedDimension

/--
Decode the integers of a request, reporting the first below `-1` in component order. An explicit
zero is a known extent.
-/
@[expose] def RequestedShapes.decode (span : Span) (requestedShapes : RequestedShapes) :
    CheckResult (List (List RequestedDimension)) :=
  requestedShapes.mapM fun requestedShape =>
    requestedShape.mapM fun
      | .ofNat extent => .ok (.known extent)
      | .negSucc 0 => .ok .inferred
      | .negSucc (lower + 1) =>
          .error
            { code := .invalidPackedShape
              message :=
                s!"unpack dimensions must be nonnegative or -1, not {Int.negSucc (lower + 1)}"
              span }

/-- Group decoded star shapes into a request, rejecting a second inferred dimension. -/
@[expose] def UnpackRequest.ofDecoded (span : Span) :
    List (List RequestedDimension) → CheckResult UnpackRequest
  | [] => .ok (.known [])
  | shape :: shapes => do
      match RequestedDimension.split shape, ← ofDecoded span shapes with
      | some (.inl shape), .known rest => .ok (.known (shape :: rest))
      | some (.inl shape), .inferred before left right after =>
          .ok (.inferred (shape :: before) left right after)
      | some (.inr (left, right)), .known after => .ok (.inferred [] left right after)
      | _, _ =>
          .error
            { code := .multipleInferredDimensions
              message := "unpack metadata may contain at most one inferred -1 dimension"
              span }

/--
Resolve requested unpack metadata against one concrete packed-axis length.

The result contains only natural-number shapes, whose sizes sum to the packed-axis length. The
checked plan turns that equality into the segment partition used by semantics.
-/
@[expose] def RequestedShapes.resolve (span : Span) (packedAxisLength : Nat)
    (requestedShapes : RequestedShapes) :
    CheckResult {shapes : List Shape // (shapes.map Shape.size).sum = packedAxisLength} := do
  match ← UnpackRequest.ofDecoded span (← decode span requestedShapes) with
  | .known shapes =>
      if hPartition : (shapes.map Shape.size).sum = packedAxisLength then
        .ok ⟨shapes, hPartition⟩
      else
        .error
          { code := .packedAxisMismatch
            message :=
              s!"requested segment lengths sum to " ++
                s!"{(shapes.map Shape.size).sum}, but the packed axis has " ++
                s!"length {packedAxisLength}"
            span }
  | .inferred before left right after =>
      -- The other shapes take `knownTotal`, and the inferred dimension is what remains divided
      -- by the product of the known dimensions of its shape.
      let knownTotal := (before.map Shape.size).sum + (after.map Shape.size).sum
      if hKnown : knownTotal ≤ packedAxisLength then
        let residual := packedAxisLength - knownTotal
        let knownFactor := left.size * right.size
        if knownFactor = 0 then
          .error
            { code := .cannotInferPackedDimension
              message :=
                if residual = 0 then
                  "an inferred unpack dimension is underdetermined by a zero product"
                else
                  "a nonzero packed segment cannot have a zero known product"
              span }
        else if hDivisible : residual % knownFactor = 0 then
          .ok ⟨before ++ (left ++ residual / knownFactor :: right) :: after, by
            have hResidual : residual / knownFactor * (left.size * right.size) = residual :=
              Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hDivisible)
            simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons,
              Shape.size_append, Shape.size_cons]
            rw [Nat.mul_left_comm, hResidual]
            simp only [residual, knownTotal] at hKnown ⊢
            omega⟩
        else
          .error
            { code := .cannotInferPackedDimension
              message :=
                s!"remaining packed length {residual} is not divisible by " ++
                  s!"the known factor {knownFactor}"
              span }
      else
        .error
          { code := .packedAxisMismatch
            message :=
              s!"known unpack segments require length {knownTotal}, " ++
                s!"larger than packed-axis length {packedAxisLength}"
            span }

/-- A star shape between fixed regions of the pattern's ranks is the star shape of the result. -/
theorem PackPattern.starShape_append (pattern : PackPattern) {leadingShape trailingShape : Shape}
    (hLeading : leadingShape.length = pattern.before.length)
    (hTrailing : trailingShape.length = pattern.after.length) (starShape : Shape) :
    pattern.starShape (leadingShape ++ starShape ++ trailingShape) = starShape := by
  unfold PackPattern.starShape explicitRank
  rw [List.append_assoc, List.drop_append_of_le_length (by omega), ← hLeading, List.drop_length,
    List.nil_append, List.length_append, List.length_append, hLeading, hTrailing,
    show pattern.before.length + (starShape.length + pattern.after.length) -
        (pattern.before.length + pattern.after.length) = starShape.length by omega,
    List.take_left]

/--
Check strict unpack metadata against a concrete packed tensor shape.

Every segment bound and reshape size is validated before tensor execution. The
reference implementation leaves these failures to the tensor backend. The components are the
resolved star shapes between the packed tensor's fixed dimensions, whose sizes partition its
packed axis (`packedShape_of_checkUnpack`).
-/
@[expose] def PackPattern.checkUnpack (pattern : PackPattern) (packedShape : Shape)
    (requestedShapes : RequestedShapes) : CheckResult Pack := do
  let expectedRank := pattern.before.length + 1 + pattern.after.length
  if hRank : packedShape.length = expectedRank then
    let packedAxis : Fin packedShape.length :=
      ⟨pattern.before.length, by omega⟩
    let packedAxisLength := packedShape.get packedAxis
    let ⟨resolvedStarShapes, _⟩ ←
      RequestedShapes.resolve pattern.packed packedAxisLength requestedShapes
    let leadingShape := pattern.leadingRegion packedShape
    let trailingShape := pattern.packedTrailingRegion packedShape
    have hLeading : leadingShape.length = pattern.before.length := by
      simp only [leadingShape, leadingRegion, List.length_take]; omega
    have hTrailing : trailingShape.length = pattern.after.length := by
      simp only [trailingShape, packedTrailingRegion, List.length_drop]; omega
    pure
      { pattern
        inputShapes :=
          resolvedStarShapes.map fun starShape => leadingShape ++ starShape ++ trailingShape
        leadingShape
        trailingShape
        leadingShape_length := hLeading
        trailingShape_length := hTrailing
        inputShapes_get := fun component => by
          simp only [List.get_eq_getElem, List.getElem_map,
            starShape_append pattern hLeading hTrailing] }
  else
    .error
      { code := .unpackRankMismatch
        message :=
          s!"unpack input has rank {packedShape.length}, " ++
            s!"but the pattern requires rank {expectedRank}"
        span := pattern.span }

/-- An unpack plan packs back to the shape it was checked against. -/
theorem PackPattern.packedShape_of_checkUnpack {pattern : PackPattern} {packedShape : Shape}
    {requestedShapes : RequestedShapes} {checked : Pack}
    (hChecked : pattern.checkUnpack packedShape requestedShapes = .ok checked) :
    checked.packedShape = packedShape := by
  unfold checkUnpack at hChecked
  dsimp only at hChecked
  split at hChecked
  · rename_i hRank
    generalize RequestedShapes.resolve _ _ requestedShapes = resolved at hChecked
    rcases resolved with _ | ⟨shapes, hPartition⟩
    · cases hChecked
    · cases hChecked
      have hLeading : (pattern.leadingRegion packedShape).length = pattern.before.length := by
        simp only [leadingRegion, List.length_take]; omega
      have hTrailing :
          (pattern.packedTrailingRegion packedShape).length = pattern.after.length := by
        simp only [packedTrailingRegion, List.length_drop]; omega
      simp only [Pack.packedShape, Pack.packedAxisLength, Pack.segmentLengths, Pack.starShapes,
        List.map_map, Function.comp_def, starShape_append pattern hLeading hTrailing, List.map_id',
        hPartition, List.get_eq_getElem]
      unfold leadingRegion packedTrailingRegion
      rw [← List.drop_eq_getElem_cons, List.take_append_drop]
  · cases hChecked

end TorchLean.Einops

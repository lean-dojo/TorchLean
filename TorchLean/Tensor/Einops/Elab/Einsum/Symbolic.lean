/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public meta import TorchLean.Tensor.Einops.Elab
public import TorchLean.Tensor.Einops.Elab

/-!
# Einsum certificates

`checkedEinsumExpr` builds the `Einsum` value over the operands' own dimension expressions.

At literal shapes it rebuilds the executable checker's result: each logical length is the
checker's, written as a dimension expression of that value, and the proof fields are decided.
When tensor dimensions are symbolic `Nat` expressions, the pattern and operand ranks are checked
by computation, and repeated labels, singleton broadcasting, logical-axis sources and the expected
output shape are proved against the original symbolic dimensions.

Both routes read the occurrences of each logical axis from `EinsumPattern.occurrences`, the plan
the checker reads at `Nat`. The resulting certificate feeds one semantic lowering and native
kernel compiler, so the route changes how the checked plan is built and leaves the meaning of the
einsum as it is.
-/

public meta section

namespace TorchLean.Einops.Elab

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

/--
Discharge one symbolic einsum dimension obligation without unfolding the
parser, ellipsis expansion, or complete checked-plan API.
-/
private def certifySymbolicEinsumInvariant
    (description : String) (proposition : Expr) : TermElabM Expr := do
  let tactic ←
    `(tactic|
      simp (config := { zeta := true }) [
        EinsumPattern.isRepeatedDimensionAssignmentValid] <;>
      first
      | assumption
      | rfl
      | omega)
  certifyWithTactic description proposition tactic

/--
Resolve a logical einsum length from all of its physical occurrences.

Definitionally singleton dimensions are ignored. Definitionally equal
symbolic dimensions retain their original expression. Only genuinely
ambiguous symbolic broadcasting introduces a conditional that selects the
first non-singleton occurrence.
-/
private def symbolicBroadcastAxisLength (dimensions : List Expr) :
    MetaM Expr := do
  let one := mkNatLit 1
  let mut nonSingleton : List Expr := []
  for dimension in dimensions do
    unless ← withTransparency .reducible <| isDefEq dimension one do
      nonSingleton := nonSingleton.concat dimension
  let some first := nonSingleton.head?
    | return one
  let mut resolved := first
  for dimension in nonSingleton.drop 1 do
    unless ← withTransparency .reducible <| isDefEq resolved dimension do
      let resolvedIsSingleton ← mkEq resolved one
      resolved ← mkAppM ``ite #[resolvedIsSingleton, dimension, resolved]
  return resolved

/--
Choose the expression of a logical einsum length that the checker resolved to `length`, from the
axis's occurrences paired with their values: the expected output dimension when its value is
`length`, else the first occurrence of that value that is not reducibly the singleton, else the
literal. The value is the checker's, so the length needs no conditional.
-/
private def literalBroadcastAxisLength (dimensions : List (Expr × Nat)) (length : Nat)
    (expected? : Option Expr) : MetaM Expr := do
  if let some expected := expected? then
    if (← concreteNatExpressions? [expected]) == some [length] then
      return expected
  for (dimension, value) in dimensions do
    if value == length then
      unless ← withTransparency .reducible <| isDefEq dimension (mkNatLit 1) do
        return dimension
  return mkNatLit length

/--
Build the dependent axis-length function stored in an einsum certificate.
-/
private def einsumAxisLengthExpr
    (assignments : List (EinsumAxis × Expr)) :
    MetaM Expr := do
  withLocalDeclD `axis (mkConst ``EinsumAxis) fun axis => do
    let mut length := mkNatLit 1
    for assignment in assignments.reverse do
      let axisMatches ← mkEq axis (Lean.toExpr assignment.1)
      length ← mkAppM ``ite #[axisMatches, assignment.2, length]
    mkLambdaFVars #[axis] length

/--
Assemble a `List.Forall₂` certificate from certificates for corresponding
elements.
-/
private def mkForall₂ (leftType rightType relation : Expr)
    (headCertificates : List Expr) : MetaM Expr := do
  let mut certificate ←
    mkAppOptM ``List.Forall₂.nil
      #[some leftType, some rightType, some relation]
  for headCertificate in headCertificates.reverse do
    certificate ←
      mkAppOptM ``List.Forall₂.cons #[
        some leftType, some rightType, some relation,
        none, none, none, none, some headCertificate, some certificate]
  return certificate

/--
Construct the operand-level relation stating that repeated labels select equal
physical dimensions.
-/
private def repeatedDimensionsRelation : MetaM Expr := do
  let shapeType ← mkAppM ``List #[mkConst ``Nat]
  let axesType ←
    mkAppM ``List #[mkConst ``EinsumAxis]
  withLocalDeclD `inputShape shapeType fun inputShape =>
    withLocalDeclD `axes axesType fun axes => do
      let agreement ←
        mkAppM ``EinsumPattern.isRepeatedDimensionAssignmentValid
          #[axes, inputShape]
      let proposition ← mkEq agreement (Lean.toExpr true)
      mkLambdaFVars #[inputShape, axes] proposition

/--
Certify repeated-label agreement independently for each symbolic operand, then
package the results into the checker invariant.
-/
private def certifyRepeatedDimensions
    (pattern inputShapes : Expr)
    (inputAxes : List (List EinsumAxis))
    (inputDimensions : List (List Expr)) : TermElabM Expr := do
  let mut operandCertificates : List Expr := []
  for (axes, dimensions) in inputAxes.zip inputDimensions do
    unless axes.length = dimensions.length do
      throwError
        "internal error: symbolic einsum axes and dimensions have different ranks"
    let axesExpr := Lean.toExpr axes
    let inputShape ← shapeExpr dimensions
    let agreement ←
      mkAppM ``EinsumPattern.isRepeatedDimensionAssignmentValid
        #[axesExpr, inputShape]
    let proposition ← mkEq agreement (Lean.toExpr true)
    let certificate ←
      certifySymbolicEinsumInvariant
        "that repeated labels in one einsum operand have equal dimensions"
        proposition
    operandCertificates := operandCertificates.concat certificate
  let shapeType ← mkAppM ``List #[mkConst ``Nat]
  let axesType ←
    mkAppM ``List #[mkConst ``EinsumAxis]
  let relation ← repeatedDimensionsRelation
  let certificate ←
    mkForall₂ shapeType axesType relation operandCertificates
  let expected ←
    mkAppM ``EinsumPattern.RepeatedDimensions #[pattern, inputShapes]
  let certificateType ← inferType certificate
  unless ← withTransparency .all <| isDefEq certificateType expected do
    throwError
      "internal error: symbolic repeated-dimension proof has type\
        {indentExpr certificateType}\nexpected{indentExpr expected}"
  sealCertificate expected certificate

/--
Construct the per-dimension broadcasting relation: a physical dimension is
either the logical axis length or the singleton length.
-/
private def einsumInputDimensionRelation (axisLength : Expr) :
    MetaM Expr := do
  withLocalDeclD `dimension (mkConst ``Nat) fun dimension =>
    withLocalDeclD `axis (mkConst ``EinsumAxis) fun axis => do
      let resolvedLength := mkApp axisLength axis
      let dimensionMatches ← mkEq dimension resolvedLength
      let singleton ← mkEq dimension (mkNatLit 1)
      let proposition ← mkAppM ``Or #[dimensionMatches, singleton]
      mkLambdaFVars #[dimension, axis] proposition

/--
Certify that every symbolic operand dimension broadcasts to its resolved
logical axis.
-/
private def certifyInputBroadcasting
    (pattern inputShapes axisLength : Expr)
    (inputAxes : List (List EinsumAxis))
    (inputDimensions : List (List Expr)) : TermElabM Expr := do
  let dimensionRelation ← einsumInputDimensionRelation axisLength
  let mut operandCertificates : List Expr := []
  for (axes, dimensions) in inputAxes.zip inputDimensions do
    unless axes.length = dimensions.length do
      throwError
        "internal error: symbolic einsum axes and dimensions have different ranks"
    let mut dimensionCertificates : List Expr := []
    for (axis, dimension) in axes.zip dimensions do
      let resolvedLength := mkApp axisLength (Lean.toExpr axis)
      let dimensionMatches ← mkEq dimension resolvedLength
      let singleton ← mkEq dimension (mkNatLit 1)
      let proposition ← mkAppM ``Or #[dimensionMatches, singleton]
      let certificate ←
        certifySymbolicEinsumInvariant
          "that an einsum input dimension broadcasts to its logical axis"
          proposition
      dimensionCertificates := dimensionCertificates.concat certificate
    let operandCertificate ←
      mkForall₂ (mkConst ``Nat) (mkConst ``EinsumAxis)
        dimensionRelation dimensionCertificates
    operandCertificates := operandCertificates.concat operandCertificate
  let shapeType ← mkAppM ``List #[mkConst ``Nat]
  let axesType ←
    mkAppM ``List #[mkConst ``EinsumAxis]
  let outerRelation ←
    withLocalDeclD `inputShape shapeType fun inputShape =>
      withLocalDeclD `axes axesType fun axes => do
        let proposition ←
          mkAppM ``List.Forall₂
            #[dimensionRelation, inputShape, axes]
        mkLambdaFVars #[inputShape, axes] proposition
  let certificate ←
    mkForall₂ shapeType axesType outerRelation operandCertificates
  let expected ←
    mkAppM ``EinsumPattern.InputDimensions
      #[pattern, inputShapes, axisLength]
  let certificateType ← inferType certificate
  unless ← withTransparency .all <| isDefEq certificateType expected do
    throwError
      "internal error: symbolic broadcasting proof has type\
        {indentExpr certificateType}\nexpected{indentExpr expected}"
  sealCertificate expected certificate

/--
An occurrence `(axis, length)` with `length = axisLength axis` anywhere in the
occurrence list certifies that the logical axis length has an input source.

With the witness outside `List.any`, symbolic elaboration proves only the
dimension equality and never simplifies the earlier occurrences.
-/
theorem axis_source_of_occurrence
    (axisLength : EinsumAxis → Nat)
    (axis : EinsumAxis) (length : Nat)
    (before after : List (EinsumAxis × Nat))
    (hLength : length = axisLength axis) :
    (axisLength axis == 1 ||
        (before ++ (axis, length) :: after).any fun occurrence =>
          occurrence.1 == axis &&
            occurrence.2 == axisLength axis) =
      true := by
  subst length
  simp

/--
Certify that each resolved logical length is either singleton or supplied by
an actual input occurrence.
-/
private def certifyAxisSources
    (pattern inputShapes axisLength : Expr)
    (inputAxes : List (List EinsumAxis))
    (inputDimensions : List (List Expr))
    (globalAxes : List EinsumAxis) : TermElabM Expr := do
  let axisType := Lean.mkConst ``EinsumAxis
  let occurrenceType ←
    mkAppM ``Prod #[axisType, mkConst ``Nat]
  let occurrences := EinsumPattern.occurrences inputAxes inputDimensions
  let occurrenceExpressions ←
    occurrences.mapM fun occurrence =>
      mkAppM ``Prod.mk #[Lean.toExpr occurrence.1, occurrence.2]
  let occurrencesExpr ←
    mkListLit occurrenceType occurrenceExpressions
  let axisPredicate ←
    withLocalDeclD `axis axisType fun axis => do
      let resolvedLength := mkApp axisLength axis
      let isSingleton ←
        mkAppM ``BEq.beq #[resolvedLength, mkNatLit 1]
      let occurrencePredicate ←
        withLocalDeclD `occurrence occurrenceType fun occurrence => do
          let occurrenceAxis ← mkAppM ``Prod.fst #[occurrence]
          let occurrenceLength ← mkAppM ``Prod.snd #[occurrence]
          let sameAxis ← mkAppM ``BEq.beq #[occurrenceAxis, axis]
          let sameLength ←
            mkAppM ``BEq.beq #[occurrenceLength, resolvedLength]
          let suppliesLength ←
            mkAppM ``Bool.and #[sameAxis, sameLength]
          mkLambdaFVars #[occurrence] suppliesLength
      let hasSource ←
        mkAppM ``List.any #[occurrencesExpr, occurrencePredicate]
      let justified ← mkAppM ``Bool.or #[isSingleton, hasSource]
      mkLambdaFVars #[axis] justified
  let sourceLengthTactic ←
    `(tactic|
      simp only [reduceCtorEq, ↓reduceIte] <;>
      first
      | assumption
      | rfl
      | (repeat' split <;> simp_all)
      | omega)
  let rec certifyAxes (axes : List EinsumAxis) : TermElabM Expr := do
    let axesExpression := Lean.toExpr axes
    let directCheck ←
      mkAppM ``List.all #[axesExpression, axisPredicate]
    let expected ← mkEq directCheck (Lean.toExpr true)
    match axes with
    | [] =>
        withTransparency .all <|
          mkExpectedTypeHint (← mkEqRefl (Lean.toExpr true)) expected
    | axis :: remainingAxes =>
        let axisExpression := Lean.toExpr axis
        let axisCheck := mkApp axisPredicate axisExpression
        let axisProposition ← mkEq axisCheck (Lean.toExpr true)
        let resolvedLength := mkApp axisLength axisExpression
        let mut exactCandidates : List
            ((EinsumAxis × Expr) × Nat) := []
        let mut remainingCandidates : List
            ((EinsumAxis × Expr) × Nat) := []
        for candidate in occurrences.zipIdx do
          if candidate.1.1 == axis then
            if ← withTransparency .reducible <|
                isDefEq candidate.1.2 resolvedLength then
              exactCandidates := exactCandidates.concat candidate
            else
              remainingCandidates := remainingCandidates.concat candidate
        let candidates := exactCandidates ++ remainingCandidates
        let mut axisCertificate? : Option Expr := none
        for candidate in candidates do
          if axisCertificate?.isNone then
            let lengthProposition ←
              mkEq candidate.1.2 resolvedLength
            let lengthCertificate? ←
              observing? <|
                certifyWithTactic
                  "that an input occurrence supplies its logical einsum length"
                  lengthProposition sourceLengthTactic
            let lengthCertificate? ←
              match lengthCertificate? with
              | some certificate => pure (some certificate)
              | none =>
                  observing? <|
                    certifySymbolicEinsumInvariant
                      "that an input occurrence supplies its logical einsum length"
                      lengthProposition
            if let some lengthCertificate := lengthCertificate? then
              let before ←
                mkListLit occurrenceType <|
                  occurrenceExpressions.take candidate.2
              let after ←
                mkListLit occurrenceType <|
                  occurrenceExpressions.drop (candidate.2 + 1)
              let certificate ←
                mkAppM ``axis_source_of_occurrence #[
                  axisLength, axisExpression, candidate.1.2,
                  before, after, lengthCertificate]
              let certificateType ← inferType certificate
              unless ← withTransparency .all <|
                  isDefEq certificateType axisProposition do
                throwError
                  "internal error: symbolic axis-source proof has type\
                    {indentExpr certificateType}\nexpected\
                    {indentExpr axisProposition}"
              axisCertificate? := some certificate
        -- A conditional logical length may be supplied by different occurrences
        -- in different branches, or be singleton without a fixed source.
        if axisCertificate?.isNone then
          axisCertificate? ← observing? <|
            certifyWithTactic
              "that a logical einsum length is singleton or supplied by an input occurrence"
              axisProposition
              (← `(tactic|
                simp (config := { zeta := true }) [List.any_cons, List.any_nil] <;>
                (repeat' split <;> simp_all)))
        let some axisCertificate := axisCertificate?
          | throwError
              "could not prove that one logical einsum length is singleton \
                or supplied by an input occurrence:{indentExpr axisProposition}\n\
                Add the shape equality or singleton-broadcasting hypothesis \
                needed by this operation."
        let remainingCertificate ← certifyAxes remainingAxes
        let conjunctionCertificate ←
          mkAppM ``And.intro #[axisCertificate, remainingCertificate]
        let remainingCheck ←
          mkAppM ``List.all #[Lean.toExpr remainingAxes, axisPredicate]
        let conjunctionEquality ←
          mkAppM ``Bool.and_eq_true #[axisCheck, remainingCheck]
        let certificate ←
          mkAppM ``Eq.mpr #[conjunctionEquality, conjunctionCertificate]
        withTransparency .all <|
          mkExpectedTypeHint certificate expected
  let certificate ← certifyAxes globalAxes
  let expectedCheck ←
    mkAppM ``EinsumPattern.isAxisLengthAssignmentJustified
      #[pattern, inputShapes, axisLength]
  let expected ← mkEq expectedCheck (Lean.toExpr true)
  let certificateType ← inferType certificate
  unless ← withTransparency .all <| isDefEq certificateType expected do
    throwError
      "internal error: symbolic axis-length proof has type\
        {indentExpr certificateType}\nexpected{indentExpr expected}"
  sealCertificate expected certificate

/--
Construct a checked einsum over the dimension expressions `inputDimensions`.

The executable checker validates the rank and pattern structure on same-rank
witnesses whose dimensions are all `1`. With `checked? = some checked`, the checker's result at
the literal values of `inputDimensions`, each logical length is the checker's and every
proof-valued field of `Einsum` is decided. Otherwise the actual dimensions fill every proof-valued
field by proof. An expected output tensor shape, when available, names the corresponding logical
output lengths, which must pass the same broadcasting and source-occurrence checks.
-/
def checkedEinsumExpr (source : String)
    (pattern : EinsumPattern)
    (inputDimensions : List (List Expr))
    (expectedType? : Option Expr) (checked? : Option Einsum) :
    TermElabM
      (Expr × List (EinsumAxis × Expr) × Expr × Expr) := do
  let dummyShapes :=
    inputDimensions.map fun dimensions =>
      List.replicate dimensions.length 1
  match EinsumPattern.check pattern dummyShapes with
  | .error diagnostic =>
      throwPatternDiagnostic "einsum" "shape" source
        diagnostic.message diagnostic.span
  | .ok _ => pure ()
  let inputAxes := EinsumPattern.inputAxes pattern dummyShapes
  let outputAxes := EinsumPattern.outputAxes pattern dummyShapes
  let globalAxes := EinsumPattern.globalAxes pattern dummyShapes
  let occurrences := EinsumPattern.occurrences inputAxes inputDimensions
  let mut expectedAssignments : List (EinsumAxis × Expr) := []
  if let some expectedShape ← expectedTensorShape? expectedType? then
    if let some expectedDimensions ← staticListElements? expectedShape then
      if expectedDimensions.length = outputAxes.length then
        for (axis, dimension) in outputAxes.zip expectedDimensions do
          expectedAssignments :=
            appendAxisExpression expectedAssignments axis dimension
  -- Preserve first-input-occurrence order in the generated dependent function.
  -- Expected dimensions may guide the chosen lengths, but they must pass the
  -- broadcasting and source-occurrence proofs below like any other length.
  let mut assignments : List (EinsumAxis × Expr) := []
  for axis in globalAxes do
    let length ←
      match checked? with
      | some checked =>
          let valuedDimensions :=
            (inputDimensions.zip checked.inputShapes).map fun input => input.1.zip input.2
          literalBroadcastAxisLength
            (EinsumPattern.axisDimensions
              (EinsumPattern.occurrences inputAxes valuedDimensions) axis)
            (checked.axisLength axis) (expectedAssignments.lookup axis)
      | none =>
          let inferredLength ←
            symbolicBroadcastAxisLength (EinsumPattern.axisDimensions occurrences axis)
          match expectedAssignments.lookup axis with
          | none => pure inferredLength
          | some expectedLength =>
              if ← withTransparency .reducible <|
                  isDefEq inferredLength expectedLength then
                pure inferredLength
              else
                pure expectedLength
    assignments :=
      appendAxisExpression assignments axis length
  let inputShapeExpressions ←
    inputDimensions.mapM fun dimensions => shapeExpr dimensions
  let inputShapes ← shapesExpr inputShapeExpressions
  let compactOutputDimensions ←
    outputAxes.mapM fun axis =>
      match assignments.lookup axis with
      | some length => pure length
      | none =>
          throwError
            "internal error: a symbolic einsum output axis has no resolved length"
  let compactOutputShape ← shapeExpr compactOutputDimensions
  let patternExpr := Lean.toExpr pattern
  let axisLength ← einsumAxisLengthExpr assignments
  if checked?.isSome then
    let checked ← buildCertificate ``Einsum.mk #[patternExpr, inputShapes, axisLength] #[] 7
    -- Each output dimension is the lookup of its axis in `assignments`, the definition of
    -- `axisLength`, so the kernel checks the agreement by reduction.
    let outputShapeAgreement ←
      mkExpectedTypeHint (← mkEqRefl compactOutputShape)
        (← mkEq (mkApp (mkConst ``Einsum.outputShape) checked) compactOutputShape)
    return (checked, assignments, compactOutputShape, outputShapeAgreement)
  let repeatedDimensions ←
    certifyRepeatedDimensions
      patternExpr inputShapes inputAxes inputDimensions
  let hInputDimensions ←
    certifyInputBroadcasting
      patternExpr inputShapes axisLength inputAxes inputDimensions
  let axisLengths ←
    certifyAxisSources
      patternExpr inputShapes axisLength inputAxes inputDimensions globalAxes
  let patternInputs ←
    mkAppM ``EinsumPattern.inputs #[patternExpr]
  let inputCountProposition ←
    mkEq
      (← mkAppM ``List.length #[patternInputs])
      (← mkAppM ``List.length #[inputShapes])
  let inputCount ←
    mkDecideProof inputCountProposition
  let inputCount ←
    sealCertificate inputCountProposition inputCount
  let surfaceSupportedCheck ←
    mkAppM ``EinsumPattern.isSupported #[patternExpr]
  let surfaceSupportedProposition ←
    mkEq surfaceSupportedCheck (Lean.toExpr true)
  let surfaceSupported ←
    mkDecideProof surfaceSupportedProposition
  let surfaceSupported ←
    sealCertificate surfaceSupportedProposition surfaceSupported
  let outputAxesExpression ←
    mkAppM ``EinsumPattern.outputAxes #[patternExpr, inputShapes]
  let checkedOutputDimensions ←
    mkAppM ``List.map #[axisLength, outputAxesExpression]
  let concreteOutputAxesExpression := Lean.toExpr outputAxes
  let concreteOutputDimensions ←
    mkAppM ``List.map #[axisLength, concreteOutputAxesExpression]
  let concreteOutputAxesNodup ←
    mkAppM ``List.Nodup #[Lean.toExpr outputAxes]
  let outputAxesNodup ← mkDecideProof concreteOutputAxesNodup
  let expectedOutputAxesNodup ←
    mkAppM ``List.Nodup #[outputAxesExpression]
  let outputAxesNodupType ← inferType outputAxesNodup
  unless ← withTransparency .all <|
      isDefEq outputAxesNodupType expectedOutputAxesNodup do
    throwError
      "internal error: expanded einsum output axes disagree with the \
        symbolic checked expression"
  let outputAxesNodup ←
    sealCertificate expectedOutputAxesNodup outputAxesNodup
  let globalAxesExpression ←
    mkAppM ``EinsumPattern.globalAxes #[patternExpr, inputShapes]
  let concreteOutputAxesKnownCheck ←
    mkAppM ``isAxisSubset #[
      Lean.toExpr outputAxes, Lean.toExpr globalAxes]
  let outputAxesKnown ←
    mkDecideProof
      (← mkEq concreteOutputAxesKnownCheck (Lean.toExpr true))
  let expectedOutputAxesKnownCheck ←
    mkAppM ``isAxisSubset #[
      outputAxesExpression, globalAxesExpression]
  let expectedOutputAxesKnown ←
    mkEq expectedOutputAxesKnownCheck (Lean.toExpr true)
  let outputAxesKnownType ← inferType outputAxesKnown
  unless ← withTransparency .all <|
      isDefEq outputAxesKnownType expectedOutputAxesKnown do
    throwError
      "internal error: expanded einsum output axes are not supplied by the \
        symbolic input axes"
  let outputAxesKnown ←
    sealCertificate expectedOutputAxesKnown outputAxesKnown
  -- Each certificate above is checked against its exact field type. Applying
  -- all fields at once avoids unfolding ellipsis expansion once for every
  -- dependent argument of the constructor.
  let constructor := Lean.mkConst ``Einsum.mk
  let checked :=
    mkAppN constructor #[
      patternExpr,
      inputShapes,
      axisLength,
      inputCount,
      surfaceSupported,
      repeatedDimensions,
      hInputDimensions,
      axisLengths,
      outputAxesNodup,
      outputAxesKnown]
  let checkedOutputShape :=
    mkApp (mkConst ``Einsum.outputShape) checked
  let checkedOutputShapeDefinition ←
    withTransparency .all <|
      mkExpectedTypeHint
        (← mkEqRefl checkedOutputShape)
        (← mkEq checkedOutputShape checkedOutputDimensions)
  let checkedOutputDimensionsAgreement ←
    withTransparency .all <|
      mkExpectedTypeHint
        (← mkEqRefl checkedOutputDimensions)
        (← mkEq checkedOutputDimensions concreteOutputDimensions)
  let concreteOutputShapeAgreement ←
    certifySymbolicEinsumInvariant
      "that the symbolic einsum output dimensions match the checked output shape"
      (← mkEq concreteOutputDimensions compactOutputShape)
  let compactOutputShapeAgreement ←
    mkAppM ``Eq.trans #[
      checkedOutputDimensionsAgreement, concreteOutputShapeAgreement]
  let outputShapeAgreement ←
    mkAppM ``Eq.trans #[
      checkedOutputShapeDefinition, compactOutputShapeAgreement]
  return (checked, assignments, compactOutputShape, outputShapeAgreement)

end TorchLean.Einops.Elab

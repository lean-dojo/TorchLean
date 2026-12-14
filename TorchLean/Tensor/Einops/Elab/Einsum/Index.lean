/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Native.Fold
public import TorchLean.Tensor.Einops.Lowering.Einsum.Planning
public import Lean.Meta.Tactic.SplitIf
public meta import TorchLean.Tensor.Einops.Elab.Einsum.Symbolic -- shake: keep
import TorchLean.Tensor.Einops.Elab
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Data.Rat.Cast.Order

/-!
# Reflected einsum index construction

Generated einsum kernels address their operands through coordinate and flat-index
expressions, and these helpers build and certify them. Native `USize` index arithmetic is
restricted to buffer sizes and loop bounds below `2^32`, a range that every Lean target
represents.
-/

public meta section

namespace TorchLean.Einops.Elab

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta
open TorchLean.Shape (Coord)

/-- Build a natural-number product without emitting statically neutral arithmetic. -/
def natMulExpr (left right : Expr) : MetaM Expr := do
  let leftValue? ← getNatValue? left
  let rightValue? ← getNatValue? right
  match leftValue?, rightValue? with
  | some leftValue, some rightValue =>
      pure (mkNatLit (leftValue * rightValue))
  | some 0, _ | _, some 0 => pure (mkNatLit 0)
  | some 1, _ => pure right
  | _, some 1 => pure left
  | _, _ => mkAppM ``Nat.mul #[left, right]

/-- Build a natural-number sum without emitting statically neutral arithmetic. -/
def natAddExpr (left right : Expr) : MetaM Expr := do
  let leftValue? ← getNatValue? left
  let rightValue? ← getNatValue? right
  match leftValue?, rightValue? with
  | some leftValue, some rightValue =>
      pure (mkNatLit (leftValue + rightValue))
  | some 0, _ => pure right
  | _, some 0 => pure left
  | _, _ => mkAppM ``Nat.add #[left, right]

/-- Compute a runtime stride while folding literal and neutral factors. -/
def runtimeShapeSizeExpr : List Expr → MetaM Expr
  | [] => pure (mkNatLit 1)
  | dimension :: dimensions => do
      natMulExpr dimension (← runtimeShapeSizeExpr dimensions)

/--
Decide whether an operand can use native index arithmetic, which requires a concrete buffer
size below `2^32` so that the buffer fits every Lean target. The index certificate covers both
platform widths, so the word size of the elaborating host plays no part. Symbolic sizes and
concrete sizes of at least `2^32` use the general `Nat` kernel.
-/
def supportsNativeInputIndex (dimensions : List Expr) : MetaM Bool := do
  let size ← runtimeShapeSizeExpr dimensions
  match ← getNatValue? size with
  | some size => pure (size < 2 ^ 32)
  | none => pure false

/--
Report whether a reflected shape has a dimension written as the numeral zero. The compiler
uses this only to eliminate dead loops statically, and symbolic dimensions go through the
general lowering.
-/
def hasConcreteZeroDimension (lengths : List Expr) : MetaM Bool := do
  for length in lengths do
    if let some 0 ← getNatValue? length then
      if ← withTransparency .all <| isDefEq length (mkNatLit 0) then
        return true
  return false

/--
Produce a portable native bound for a definitionally concrete loop length.

Every Lean target represents at least `2^32` native indices. Restricting this
optimization to that common range keeps generated code portable across
32-bit and 64-bit targets. The returned equality is erased, while the
literal `USize` survives as the executable loop bound. Symbolic and larger
lengths retain `Fin.foldl`.
-/
def nativeLoopBound? (length : Expr) :
    MetaM (Option (Expr × Expr)) := do
  let reducedLength ← withTransparency .all <| whnf length
  let some lengthValue ← getNatValue? reducedLength
    | return none
  if length.hasFVar then
    return none
  let lengthLiteral := mkNatLit lengthValue
  unless ← withTransparency .all <| isDefEq length lengthLiteral do
    return none
  let portableLimit : Nat := 2 ^ 32
  if portableLimit ≤ lengthValue then
    return none
  let hPortable ←
    mkDecideProof (← mkLT lengthLiteral (mkNatLit portableLimit))
  let bound ← mkNumeral (mkConst ``USize) lengthValue
  let hBound ←
    mkAppM ``USize.toNat_ofNat_of_lt_32 #[hPortable]
  let hBound ←
    withTransparency .all <|
      mkExpectedTypeHint hBound
        (← mkEq (← mkAppM ``USize.toNat #[bound]) length)
  return some (bound, hBound)

/--
Return the operands of a direct or notation-elaborated binary `Nat`
operation.

Metaprogram-generated arithmetic can retain either kernel representation
after proof-producing simplification. Recognizing both keeps later native
lowering independent of that representation choice.
-/
def natOperationOperands?
    (direct heterogeneous : Name) (value : Expr) :
    Option (Expr × Expr) := do
  let value := value.consumeMData
  if value.isAppOfArity direct 2 then
    let arguments := value.getAppArgs
    return (arguments[0]!, arguments[1]!)
  guard <| value.isAppOfArity heterogeneous 6
  let arguments := value.getAppArgs
  guard <| arguments[0]!.consumeMData.isConstOf ``Nat
  guard <| arguments[1]!.consumeMData.isConstOf ``Nat
  guard <| arguments[2]!.consumeMData.isConstOf ``Nat
  return (arguments[4]!, arguments[5]!)

/--
Translate a concrete row-major `Nat` expression to platform-native arithmetic
and report every addition or multiplication that could wrap.

The reported natural-number expressions let callers certify intermediate
smallness from their loop bounds before proving that the complete native
expression has the intended value.
-/
partial def nativeIndexValueWithTerms
    (value : Expr) : MetaM (Expr × List Expr) := do
  let value := value.consumeMData
  if let some literal ← getNatValue? value then
    return (← mkNumeral (mkConst ``USize) literal, [])
  if value.isAppOfArity ``USize.toNat 1 then
    return (value.getAppArgs[0]!, [])
  if let some (left, right) :=
      natOperationOperands? ``Nat.add ``HAdd.hAdd value then
    let (nativeLeft, leftIntermediates) ←
      nativeIndexValueWithTerms left
    let (nativeRight, rightIntermediates) ←
      nativeIndexValueWithTerms right
    let nativeValue ← mkAdd nativeLeft nativeRight
    let intermediates :=
      leftIntermediates ++ rightIntermediates ++ [value]
    return (nativeValue, intermediates)
  if let some (left, right) :=
      natOperationOperands? ``Nat.mul ``HMul.hMul value then
    let (nativeLeft, leftIntermediates) ←
      nativeIndexValueWithTerms left
    let (nativeRight, rightIntermediates) ←
      nativeIndexValueWithTerms right
    let nativeValue ← mkMul nativeLeft nativeRight
    let intermediates :=
      leftIntermediates ++ rightIntermediates ++ [value]
    return (nativeValue, intermediates)
  if let some (left, right) :=
      natOperationOperands? ``Nat.div ``HDiv.hDiv value then
    let (nativeLeft, leftIntermediates) ←
      nativeIndexValueWithTerms left
    let (nativeRight, rightIntermediates) ←
      nativeIndexValueWithTerms right
    let nativeValue ←
      mkAppM ``HDiv.hDiv #[nativeLeft, nativeRight]
    return (nativeValue, leftIntermediates ++ rightIntermediates)
  if let some (left, right) :=
      natOperationOperands? ``Nat.mod ``HMod.hMod value then
    let (nativeLeft, leftIntermediates) ←
      nativeIndexValueWithTerms left
    let (nativeRight, rightIntermediates) ←
      nativeIndexValueWithTerms right
    let nativeValue ←
      mkAppM ``HMod.hMod #[nativeLeft, nativeRight]
    return (nativeValue, leftIntermediates ++ rightIntermediates)
  if let some (left, right) :=
      natOperationOperands? ``Nat.sub ``HSub.hSub value then
    let (nativeLeft, leftIntermediates) ←
      nativeIndexValueWithTerms left
    let (nativeRight, rightIntermediates) ←
      nativeIndexValueWithTerms right
    let nativeValue ←
      mkAppM ``HSub.hSub #[nativeLeft, nativeRight]
    return (nativeValue, leftIntermediates ++ rightIntermediates)
  return (← mkAppM ``Nat.toUSize #[value], [])

/--
Translate a concrete row-major `Nat` expression to platform-native arithmetic.

Literals become native constants, a `USize.toNat` leaf gives back its native word, and
additions and multiplications run as `USize` operations. Every other subterm, including
division, remainder and subtraction, becomes a single `Nat.toUSize` leaf converted at run
time. A separate erased certificate proves that the modular expression has the original
natural-number value.

Ordinary einsum operands use this compact translation. Native operation lowerings that supply
loop invariants use `certifiedNativeIndexValue?`, which certifies a larger arithmetic
vocabulary one operation at a time.
-/
partial def nativeIndexValue (value : Expr) : MetaM Expr := do
  let value := value.consumeMData
  if let some literal ← getNatValue? value then
    return ← mkNumeral (mkConst ``USize) literal
  if value.isAppOfArity ``USize.toNat 1 then
    return value.getAppArgs[0]!
  if let some (left, right) :=
      natOperationOperands? ``Nat.add ``HAdd.hAdd value then
    return ← mkAdd
      (← nativeIndexValue left)
      (← nativeIndexValue right)
  if let some (left, right) :=
      natOperationOperands? ``Nat.mul ``HMul.hMul value then
    return ← mkMul
      (← nativeIndexValue left)
      (← nativeIndexValue right)
  mkAppM ``Nat.toUSize #[value]

/--
Project one axis value from the nested product representation of `Coord`.

Literal einsums use these direct projections inside the generated nested
loops, avoiding division and remainder operations in the scalar kernel.
-/
def coordinateAxisExpr : Nat → Expr → MetaM Expr
  | 0, coordinate => withTransparency .all do
      mkAppM ``Fin.val #[← mkAppM ``Prod.fst #[coordinate]]
  | axisPosition + 1, coordinate => withTransparency .all do
      coordinateAxisExpr axisPosition <|
        ← mkAppM ``Prod.snd #[coordinate]

/-- Rebuild the nested coordinate representation from bounded components. -/
def coordinateFromComponents : List Expr → MetaM Expr
  | [] =>
      pure (mkConst ``PUnit.unit [Level.succ Level.zero])
  | coordinate :: coordinates => do
      mkAppM ``Prod.mk #[
        coordinate, ← coordinateFromComponents coordinates]

/--
Combine componentwise coordinate equalities into equality of nested `Coord`
values.
-/
def coordinateFromComponentsEq :
    List Expr → List Expr → List Expr → MetaM Expr
  | [], [], [] =>
      mkEqRefl (mkConst ``PUnit.unit [Level.succ Level.zero])
  | nativeHead :: nativeTail, semanticHead :: semanticTail,
      hHead :: hTail => do
      let nativeTailCoordinate ← coordinateFromComponents nativeTail
      let hTailCoordinate ←
        coordinateFromComponentsEq nativeTail semanticTail hTail
      let headType ← inferType nativeHead
      let replaceHead ←
        withLocalDeclD `headCoordinate headType fun headCoordinate => do
          let coordinate ←
            mkAppM ``Prod.mk #[headCoordinate, nativeTailCoordinate]
          mkLambdaFVars #[headCoordinate] coordinate
      let hReplaceHead ← mkAppM ``congrArg #[replaceHead, hHead]
      let tailType ← inferType nativeTailCoordinate
      let replaceTail ←
        withLocalDeclD `tailCoordinate tailType fun tailCoordinate => do
          let coordinate ←
            mkAppM ``Prod.mk #[semanticHead, tailCoordinate]
          mkLambdaFVars #[tailCoordinate] coordinate
      let hReplaceTail ←
        mkAppM ``congrArg #[replaceTail, hTailCoordinate]
      mkAppM ``Eq.trans #[hReplaceHead, hReplaceTail]
  | _, _, _ =>
      throwError
        "internal error: generated coordinate components and equalities have \
          different lengths"

/-- The binder name of the generated coordinate of output axis `axisPosition`. -/
def outputAxisName (axisPosition : Nat) : Name :=
  .num `outputAxis axisPosition

/--
`isOutputAxisName name` holds when `name` is an `outputAxisName`, or a name that `Name.appendAfter`
builds from one, as `withFoldInvariantIndices` names the native copy of a coordinate.
-/
def isOutputAxisName : Name → Bool
  | .num `outputAxis _ => true
  | .str parent _ => isOutputAxisName parent
  | _ => false

/-- The binder name of the native index base number `index` shared by a fold. -/
def nativeIndexBaseName (index : Nat) : Name :=
  .num `nativeIndexBase index

/-- `isNativeIndexBaseName name` holds when `name` is a `nativeIndexBaseName`. -/
def isNativeIndexBaseName : Name → Bool
  | .num `nativeIndexBase _ => true
  | _ => false

/--
Introduce generated lets around several results independently.

`mkLetFVars` drops unused let declarations from each result. A contraction-invariant operand
can therefore sit in a scalar factor while coordinate-dependent reads stay only in the middle
product.
-/
def withGeneratedLetResults (bindings : List (Name × Expr))
    (body : List Expr → TermElabM (Array Expr)) :
    TermElabM (Array Expr) := do
  let rec
    /-- Preserve source order while closing each result over only the lets it uses. -/
    visit (remaining : List (Name × Expr))
        (values : List Expr) : TermElabM (Array Expr) := do
      match remaining with
      | [] => body values
      | (name, value) :: remaining =>
          withLetDecl name (← inferType value) value fun localValue => do
            let results ←
              visit remaining (values.concat localValue)
            let mut closedResults := #[]
            for result in results do
              closedResults := closedResults.push <|
                ← mkLetFVars
                  (generalizeNondepLet := false) #[localValue] result
            return closedResults
  visit bindings []

/--
Introduce generated values as ordinary `let` bindings and pass their local variables to the
body in source order. Each of the two returned expressions receives only the bindings it uses,
so an optimized value and its correctness proof can be built together without capturing
unused lets.
-/
def withGeneratedLetPair (bindings : List (Name × Expr))
    (body : List Expr → TermElabM (Expr × Expr)) :
    TermElabM (Expr × Expr) := do
  let results ← withGeneratedLetResults bindings fun values => do
    let (result, correctness) ← body values
    return #[result, correctness]
  return (results[0]!, results[1]!)

/-- Abstract one ordinary local while retaining the body's generated lets. -/
def mkLambdaPreservingLets (localExpr body : Expr) : MetaM Expr := do
  let declaration ← getFVarLocalDecl localExpr
  let body ← body.abstractM #[localExpr]
  return .lam declaration.userName declaration.type body declaration.binderInfo

/--
Expose the leading lets of a generated expression as local declarations.

The optimized expression and its certificate are wrapped in the same lets
after compilation, preserving loop-invariant values outside nested folds.
The continuation also receives the opened locals so a caller can selectively
unfold generated aliases without enabling unrestricted zeta reduction.
-/
def withLeadingLetPair (value : Expr)
    (body : Array Expr → Expr → TermElabM (Expr × Expr)) :
    TermElabM (Expr × Expr) := do
  letTelescope value (preserveNondepLet := false) fun locals remaining => do
    let (result, correctness) ← body locals remaining
    let result ← mkLetFVars (generalizeNondepLet := false) locals result
    let correctness ← mkLetFVars (generalizeNondepLet := false) locals correctness
    return (result, correctness)

/--
A coordinate of `Fin dimension` has value `0` when a local hypothesis says `dimension = 1`.
Taking the dimension equation as a hypothesis lets the generated-kernel certifier simplify
dependent coordinates without first substituting through a whole tensor coordinate.
-/
theorem finVal_eq_zero_of_eq_one
    {dimension : Nat} (coordinate : Fin dimension)
    (hDimension : dimension = 1) :
    coordinate.val = 0 := by
  subst dimension
  exact Fin.val_eq_zero coordinate

/--
Evaluating a conditionally selected operand plan is the same as selecting the
corresponding evaluated index: `apply_ite` at `Lowering.evalPlan`. Rewriting with this lemma
exposes only plan-selection conditions to the certifier, without distributing arbitrary
applications over conditionals.
-/
theorem evalPlan_ite
    {condition : Prop} [Decidable condition]
    {outputShape contractedShape : Shape}
    (outputCoordinate : Coord outputShape)
    (contractionCoordinate : Coord contractedShape)
    (positivePlan negativePlan : List (Bool × Nat × Nat)) :
    Lowering.evalPlan outputShape contractedShape
        outputCoordinate contractionCoordinate
        (if condition then positivePlan else negativePlan) =
      if condition then
        Lowering.evalPlan outputShape contractedShape
          outputCoordinate contractionCoordinate positivePlan
      else
        Lowering.evalPlan outputShape contractedShape
          outputCoordinate contractionCoordinate negativePlan :=
  apply_ite (Lowering.evalPlan outputShape contractedShape outputCoordinate contractionCoordinate)
    condition positivePlan negativePlan

/--
Prove that generated row-major arithmetic agrees with the verified generic
kernel after reducing the statically known pattern and operand family.
-/
def certifyCompiledKernel
    (description : String) (proposition : Expr) :
    TermElabM Expr := do
  unless proposition.isEq do
    throwError "internal error: expected an equality while proving {description}"
  let kernelGoal ← mkFreshExprSyntheticOpaqueMVar proposition
  -- Unfold the plan to row-major arithmetic; `evalPlan_ite` lifts its conditionals for splitting.
  let mut simpTheorems ← getSimpTheorems
  for declaration in #[
      ``Lowering.indexPlan,
      ``Lowering.evalPlan,
      ``Lowering.coordinateAt,
      ``AxisTuple.coordinatePermutationEquiv,
      ``AxisTuple.selectEquiv,
      ``AxisTuple.select,
      ``AxisTuple.coordEquiv] do
    if let some equations ← getEqnsFor? declaration then
      for equation in equations do
        simpTheorems ← simpTheorems.addConst equation
    else
      simpTheorems := simpTheorems.addDeclToUnfoldCore declaration
  simpTheorems ←
    simpTheorems.addConst ``evalPlan_ite (post := false)
  for theoremName in #[
      ``Fin.val_eq_zero,
      ``finVal_eq_zero_of_eq_one,
      ``Equiv.trans_apply,
      ``Equiv.prodCongr_apply,
      ``Fin.consEquiv_apply,
      ``Fin.consEquiv_symm_apply,
      ``Nat.add_assoc, ``Nat.add_comm, ``Nat.add_left_comm] do
    simpTheorems ← simpTheorems.addConst theoremName
  let simpContext ←
    Simp.mkContext
      (config := { zeta := true, failIfUnchanged := false })
      (simpTheorems := #[simpTheorems])
      (congrTheorems := ← getSimpCongrTheorems)
  let simprocs := #[← Simp.getSimprocs]
  let closeLeaf (goal : MVarId) : TermElabM Unit := do
    let (contextGoal?, _) ←
      simpAll goal simpContext (simprocs := simprocs)
    let some contextGoal := contextGoal?
      | return
    let omegaTactic ← `(tactic| omega)
    let remainingGoals ←
      Lean.Elab.Tactic.run contextGoal do
        Lean.Elab.Tactic.evalTactic omegaTactic
    unless remainingGoals.isEmpty do
      let target ← instantiateMVars (← remainingGoals[0]!.getType)
      throwError
        "internal error: could not prove {description}:\
          {indentExpr target}"
  let rec
    /-- Split generated conditionals before simplifying and closing each resulting leaf. -/
    closeGoal (fuel : Nat) (goal : MVarId) : TermElabM Unit := do
    let (remainingGoal?, _) ←
      simpTarget goal simpContext (simprocs := simprocs)
    let some remainingGoal := remainingGoal?
      | return
    match fuel with
    | 0 => closeLeaf remainingGoal
    | fuel + 1 =>
        if let some (positive, negative) ←
            splitIfTarget? remainingGoal (useNewSemantics := true) then
          closeGoal fuel positive.mvarId
          closeGoal fuel negative.mvarId
        else
          closeLeaf remainingGoal
  -- The term size bounds the nesting of conditionals, so it is enough fuel.
  closeGoal proposition.sizeWithoutSharing kernelGoal.mvarId!
  let certificate ← instantiateMVars kernelGoal
  if certificate.hasMVar then
    throwError
      "internal error: the proof of {description} still contains metavariables"
  return certificate

/--
Certify that native word arithmetic has neither wrapped nor changed a
generated concrete input index.

Lean's `USize` has 32 or 64 bits (`System.Platform.numBits_eq`), and splitting on that theorem
lets the simplifier expose the matching modulus before `omega` discharges the coordinate bounds.
-/
def certifyNativeIndex (proposition : Expr) : TermElabM Expr := do
  let tactic ←
    `(tactic|
      rcases System.Platform.numBits_eq with hBits | hBits <;>
      simp_all (config := { zeta := true }) [hBits] <;>
      omega)
  certifyWithTactic
    "that native einsum index arithmetic equals its natural-number reference"
    proposition tactic (clearContext := true)

/-- The value of a closed `Nat` term: a literal, literal arithmetic, or a term that reduces to a
literal, such as `Shape.size [2, 3]`. -/
def closedNatValue? (term : Expr) : MetaM (Option Nat) := do
  let term ← instantiateMVars term
  if term.hasFVar || term.hasMVar then return none
  if let some value ← evalNat term then return some value
  getNatValue? (← withTransparency .all <| whnf term)

/-- The facts `term < b` with a literal `b` among the hypotheses `assumptions`, each with a proof
typed `term < b`: a hypothesis `term < c` or `term ≤ c` with a closed `c`. -/
def strictBoundFacts (assumptions : Array Expr) : MetaM (Array (Expr × Expr × Nat)) := do
  let mut facts := #[]
  for assumption in assumptions do
    let type ← whnfR (← instantiateMVars (← inferType assumption))
    let args := type.getAppArgs
    unless (type.isAppOfArity ``LT.lt 4 || type.isAppOfArity ``LE.le 4) &&
        args[0]!.consumeMData.isConstOf ``Nat do
      continue
    let some bound ← closedNatValue? args[3]! | continue
    let term := args[2]!.consumeMData
    if type.isAppOfArity ``LT.lt 4 then
      facts := facts.push (term, ← mkExpectedTypeHint assumption (← mkLT term (mkNatLit bound)),
        bound)
    else
      let proof ← mkAppM ``Nat.lt_succ_of_le #[assumption]
      facts := facts.push
        (term, ← mkExpectedTypeHint proof (← mkLT term (mkNatLit (bound + 1))), bound + 1)
  return facts

/-- A literal `b` with a proof of `value < b`, from the structure of `value`: a literal `c` is
below `c + 1`; `x % m` is below `m` (or below `x`'s bound); `x / d` is below `⌈b / d⌉` for a
bound `b` of `x`; `x + y` and `x * y` are below the sum and the product of their operands' bounds;
`x - y` is below `x`'s bound; `Fin.val i` is below `i`'s type bound; any other term is below the
bound of one of `facts` (`strictBoundFacts`). `none` when some atom has no bound or a modulus or
divisor is not a positive literal. Every arithmetic side fact is checked by evaluation, so the
proof grows with `value` and needs no search. -/
partial def natStrictBound? (facts : Array (Expr × Expr × Nat)) (value : Expr) :
    MetaM (Option (Nat × Expr)) := do
  let value := value.consumeMData
  let typed (proof : Expr) (bound : Nat) : MetaM (Option (Nat × Expr)) := do
    return some (bound, ← mkExpectedTypeHint proof (← mkLT value (mkNatLit bound)))
  if let some literal ← getNatValue? value then
    return ← typed (← mkAppM ``Nat.lt_succ_self #[mkNatLit literal]) (literal + 1)
  for (term, proof, bound) in facts do
    if term == value then return some (bound, proof)
  if value.isAppOfArity ``Fin.val 2 then
    if let some bound ← closedNatValue? value.appFn!.appArg! then
      return ← typed (← mkAppM ``Fin.isLt #[value.appArg!]) bound
  if let some (left, right) := natOperationOperands? ``Nat.add ``HAdd.hAdd value then
    let some (leftBound, hLeft) ← natStrictBound? facts left | return none
    let some (rightBound, hRight) ← natStrictBound? facts right | return none
    return ← typed (← mkAppM ``Nat.add_lt_add #[hLeft, hRight]) (leftBound + rightBound)
  if let some (left, right) := natOperationOperands? ``Nat.mul ``HMul.hMul value then
    let some (leftBound, hLeft) ← natStrictBound? facts left | return none
    let some (rightBound, hRight) ← natStrictBound? facts right | return none
    return ← typed (← mkAppM ``Nat.mul_lt_mul_of_lt_of_lt #[hLeft, hRight])
      (leftBound * rightBound)
  if let some (left, right) := natOperationOperands? ``Nat.sub ``HSub.hSub value then
    let some (leftBound, hLeft) ← natStrictBound? facts left | return none
    return ← typed (← mkAppM ``Nat.lt_of_le_of_lt #[← mkAppM ``Nat.sub_le #[left, right], hLeft])
      leftBound
  if let some (left, right) := natOperationOperands? ``Nat.mod ``HMod.hMod value then
    if let some (leftBound, hLeft) ← natStrictBound? facts left then
      if let some modulus ← getNatValue? right then
        if modulus == 0 || leftBound ≤ modulus then
          return ← typed
            (← mkAppM ``Nat.lt_of_le_of_lt #[← mkAppM ``Nat.mod_le #[left, right], hLeft])
            leftBound
    let some modulus ← getNatValue? right | return none
    if modulus == 0 then return none
    let positive ← mkDecideProof (← mkLT (mkNatLit 0) right)
    return ← typed (← mkAppM ``Nat.mod_lt #[left, positive]) modulus
  if let some (left, right) := natOperationOperands? ``Nat.div ``HDiv.hDiv value then
    let some divisor ← getNatValue? right | return none
    if divisor == 0 then return none
    let some (leftBound, hLeft) ← natStrictBound? facts left | return none
    let quotient := (leftBound + divisor - 1) / divisor
    let covered ← mkDecideProof (← mkLE (mkNatLit leftBound) (← mkMul right (mkNatLit quotient)))
    let hProduct ← mkAppM ``Nat.lt_of_lt_of_le #[hLeft, covered]
    return ← typed (← mkAppOptM ``Nat.div_lt_of_lt_mul
      #[some left, some right, some (mkNatLit quotient), some hProduct]) quotient
  return none

/-- A proof of `value < USize.size` from `natStrictBound?` and `USize.le_size`, when the bound it
finds is at most `2 ^ 32`. -/
def nativeStrictBound? (value : Expr) (assumptions : Array Expr) : MetaM (Option Expr) := do
  let some (bound, hValue) ← natStrictBound? (← strictBoundFacts assumptions) value
    | return none
  let portable := (← inferType (mkConst ``USize.le_size)).getAppArgs[2]!
  unless bound ≤ 2 ^ 32 do return none
  let fits ← mkDecideProof (← mkLE (mkNatLit bound) portable)
  let proof ← mkAppM ``Nat.lt_of_lt_of_le
    #[hValue, ← mkAppM ``Nat.le_trans #[fits, mkConst ``USize.le_size]]
  mkExpectedTypeHint proof (← mkLT value (mkConst ``USize.size))

/--
Certify that one generated addition or multiplication remains below the
native word modulus under explicit loop-index hypotheses.

The proof is first read off the structure of `value` (`nativeStrictBound?`), which costs time
linear in `value` whatever the number of digits a mixed-radix index has. Only when an atom has no
literal bound does `omega` run, with every assumption in context.
-/
def certifyNativeIntermediateBound
    (value : Expr) (assumptions : Array Expr) : TermElabM Expr := do
  if let some proof ← nativeStrictBound? value assumptions then
    return proof
  let mut proposition ← mkLT value (mkConst ``USize.size)
  for assumption in assumptions.reverse do
    proposition ← mkArrow (← inferType assumption) proposition
  let tactic ←
    `(tactic|
      (intros
       apply Nat.lt_of_lt_of_le ?_ USize.le_size
       simp only [Shape.size, List.prod_cons, List.prod_nil, Nat.mul_one] at *
       omega))
  let certificate ←
    certifyWithTactic
      "that an intermediate native index operation cannot wrap"
      proposition tactic (clearContext := true)
  let mut proof := certificate
  for assumption in assumptions do
    proof := mkApp proof assumption
  return proof

/--
Certify one generated arithmetic side condition under the given loop-index hypotheses.

The sealed certificate abstracts exactly those hypotheses and is applied back to them. Native
subtraction uses it to show that its segment prefix does not exceed the selected packed-axis
position.
-/
def certifyNativeArithmeticFact
    (description : String) (proposition : Expr)
    (assumptions : Array Expr) : TermElabM Expr := do
  let mut closedProposition := proposition
  for assumption in assumptions.reverse do
    closedProposition ← mkArrow (← inferType assumption) closedProposition
  let tactic ←
    `(tactic|
      first
      | (intros; assumption)
      | (intros; omega)
      | (intros; simp_all (config := { zeta := true }) <;> omega))
  let certificate ←
    certifyWithTactic description closedProposition tactic (clearContext := true)
  let mut proof := certificate
  for assumption in assumptions do
    proof := mkApp proof assumption
  return proof

/--
Translate generated `Nat` arithmetic to native words while constructing its
value theorem one operation at a time.

Callers that supply loop invariants take this route, so no single arithmetic tactic has to
rediscover every nested machine-word nonwrapping fact once the whole expression is built.
-/
partial def certifiedNativeIndexValue?
    (value : Expr) (assumptions : Array Expr) :
    TermElabM (Option (Expr × Expr)) := do
  let value := value.consumeMData
  -- Literals and `USize.toNat` are already words. `+` and `*` need a bound so the word does not
  -- wrap, `/` and `%` cannot wrap, and `-` needs the right operand at most the left one.
  if let some literal ← getNatValue? value then
    let some (nativeValue, hValue) ← nativeLoopBound? (mkNatLit literal)
      | return none
    let hValue ←
      withTransparency .all <|
        mkExpectedTypeHint hValue
          (← mkEq (← mkAppM ``USize.toNat #[nativeValue]) value)
    return some (nativeValue, hValue)
  if value.isAppOfArity ``USize.toNat 1 then
    return some (value.getAppArgs[0]!, ← mkEqRefl value)
  if let some (left, right) :=
      natOperationOperands? ``Nat.add ``HAdd.hAdd value then
    let some (nativeLeft, hLeft) ←
        certifiedNativeIndexValue? left assumptions
      | return none
    let some (nativeRight, hRight) ←
        certifiedNativeIndexValue? right assumptions
      | return none
    let nativeValue ← mkAdd nativeLeft nativeRight
    let hBound ← certifyNativeIntermediateBound value assumptions
    let hValue ←
      mkAppM ``Native.toNat_add_of_eq #[
        nativeLeft, nativeRight, left, right, hLeft, hRight, hBound]
    return some (nativeValue, hValue)
  if let some (left, right) :=
      natOperationOperands? ``Nat.mul ``HMul.hMul value then
    let some (nativeLeft, hLeft) ←
        certifiedNativeIndexValue? left assumptions
      | return none
    let some (nativeRight, hRight) ←
        certifiedNativeIndexValue? right assumptions
      | return none
    let nativeValue ← mkMul nativeLeft nativeRight
    let hBound ← certifyNativeIntermediateBound value assumptions
    let hValue ←
      mkAppM ``Native.toNat_mul_of_eq #[
        nativeLeft, nativeRight, left, right, hLeft, hRight, hBound]
    return some (nativeValue, hValue)
  if let some (left, right) :=
      natOperationOperands? ``Nat.div ``HDiv.hDiv value then
    let some (nativeLeft, hLeft) ←
        certifiedNativeIndexValue? left assumptions
      | return none
    let some (nativeRight, hRight) ←
        certifiedNativeIndexValue? right assumptions
      | return none
    let nativeValue ←
      mkAppM ``HDiv.hDiv #[nativeLeft, nativeRight]
    let hValue ←
      mkAppM ``Native.toNat_div_of_eq #[
        nativeLeft, nativeRight, left, right, hLeft, hRight]
    return some (nativeValue, hValue)
  if let some (left, right) :=
      natOperationOperands? ``Nat.mod ``HMod.hMod value then
    let some (nativeLeft, hLeft) ←
        certifiedNativeIndexValue? left assumptions
      | return none
    let some (nativeRight, hRight) ←
        certifiedNativeIndexValue? right assumptions
      | return none
    let nativeValue ←
      mkAppM ``HMod.hMod #[nativeLeft, nativeRight]
    let hValue ←
      mkAppM ``Native.toNat_mod_of_eq #[
        nativeLeft, nativeRight, left, right, hLeft, hRight]
    return some (nativeValue, hValue)
  if let some (left, right) :=
      natOperationOperands? ``Nat.sub ``HSub.hSub value then
    let some (nativeLeft, hLeft) ←
        certifiedNativeIndexValue? left assumptions
      | return none
    let some (nativeRight, hRight) ←
        certifiedNativeIndexValue? right assumptions
      | return none
    let nativeValue ←
      mkAppM ``HSub.hSub #[nativeLeft, nativeRight]
    let hLe ←
      certifyNativeArithmeticFact
        "that a native segment offset does not exceed its packed position"
        (← mkLE right left) assumptions
    let hValue ←
      mkAppM ``Native.toNat_sub_of_eq #[
        nativeLeft, nativeRight, left, right, hLeft, hRight, hLe]
    return some (nativeValue, hValue)
  return none

/--
Prove that a concrete generated row-major index lies inside its input buffer.

The index expression itself supplies every coordinate needed by the proof.
Discarding unrelated ambient locals ensures the erased certificate has the
same loop dependencies as the executable index.
-/
def certifyInputIndexBound (index inputSize : Expr) : TermElabM Expr := do
  let proposition ← mkLT index inputSize
  let tactic ←
    `(tactic|
      simp_all (config := { zeta := true }) [Shape.size] <;>
      omega)
  certifyWithTactic
    "that a generated einsum input index is within its tensor buffer"
    proposition tactic (clearContext := true)

/--
Move leading lets from the final argument of an application around the
application itself.

The generated contraction loops have the form `total + body`. Exposing the leading lets of `body`
lets `Einops.Elab.withFoldInvariantLets` identify which index bases are independent of the current
loop coordinate.
-/
partial def exposeFinalArgumentLets
    (function argument : Expr) : MetaM Expr := do
  match argument with
  | .letE name type assignment body _ =>
      withLetDecl name type assignment fun localValue => do
        let result ←
          exposeFinalArgumentLets function (body.instantiate1 localValue)
        mkLetFVars
          (generalizeNondepLet := false) #[localValue] result
  | _ => pure (mkApp function argument)

/--
Partition a generated leading-let chain around one contraction fold.

Lets independent of the fold move outside it even when they follow a
coordinate-dependent let. A let depending on an earlier dependent local stays
inside as well, so the partition accounts for transitive dependencies while
preserving the original order within both groups.

A value that depends on an outer contraction coordinate moves out of the inner folds and stays
inside the fold that introduces that coordinate. Every rewrite is definitionally equal to its
source.
-/
partial def withFoldInvariantLets
    (body : Expr) (foldLocals : Array Expr)
    (continuation : Expr → MetaM Expr) : MetaM Expr := do
  let dependsOn
      (type assignment : Expr) (locals : Array Expr) : Bool :=
    locals.any fun localValue =>
      let localId := localValue.fvarId!
      type.containsFVar localId || assignment.containsFVar localId
  let rec
    /--
    Open the complete chain before rebuilding it with invariant locals around
    the fold and dependent locals inside the callback.
    -/
    visit (remainingBody : Expr)
        (invariantLocals dependentLocals : Array Expr) : MetaM Expr := do
      match remainingBody with
      | .letE name type assignment letBody _ =>
          let isDependent :=
            dependsOn type assignment foldLocals ||
              dependsOn type assignment dependentLocals
          withLetDecl name type assignment fun localValue => do
            if isDependent then
              visit (letBody.instantiate1 localValue)
                invariantLocals (dependentLocals.push localValue)
            else
              visit (letBody.instantiate1 localValue)
                (invariantLocals.push localValue) dependentLocals
      | _ => do
          let innerBody ←
            mkLetFVars (generalizeNondepLet := false)
              dependentLocals remainingBody
          let result ← continuation innerBody
          mkLetFVars
            (generalizeNondepLet := false) invariantLocals result
  visit body #[] #[]

/--
Hoist maximal native-index fragments that are invariant under the current
contraction fold.

`nativeIndexValue` emits native constants, conversions, and arithmetic.
Lean's C compiler does not always move compound fragments of that tree out of
nested loops. Binding the largest independent fragment once removes repeated
stride arithmetic while preserving definitional equality. Recursing through
dependent let assignments lets an outer fold subsequently hoist the nested
base that is independent of its own coordinate. A bare stride product is not
bound: passing a singleton base through a generated callback is slower than
recomputing it in simple kernels.
-/
partial def withFoldInvariantIndices
    (body : Expr) (foldLocals : Array Expr)
    (continuation : Expr → MetaM Expr) : MetaM Expr := do
  let isUSizeType (type : Expr) : Bool :=
    match type.consumeMData with
    | .const ``USize _ => true
    | _ => false
  let isShareableNativeIndexExpression (value : Expr) : Bool :=
    if value.isAppOfArity ``USize.ofNat 1 then
      true
    else if value.isAppOfArity ``HAdd.hAdd 6 then
      let arguments := value.getAppArgs
      isUSizeType arguments[0]! &&
        isUSizeType arguments[1]! &&
        isUSizeType arguments[2]!
    else
      false
  let isInvariantNativeIndexExpression (value : Expr) : Bool :=
    isShareableNativeIndexExpression value &&
      value.hasFVar &&
      !value.hasLooseBVars &&
      !foldLocals.any fun localValue =>
        value.containsFVar localValue.fvarId!
  let rec
    /-- Collect distinct maximal fragments that are independent of the current fold. -/
    collect (value : Expr)
      (expressions : Array Expr) : Array Expr :=
    let value := value.consumeMData
    if isInvariantNativeIndexExpression value then
      if expressions.any fun expression => expression == value then
        expressions
      else
        expressions.push value
    else
      match value with
      | .forallE _ domain body _ | .lam _ domain body _ =>
          collect body (collect domain expressions)
      | .letE _ type assignment body _ =>
          collect body (collect assignment (collect type expressions))
      | .app function argument =>
          collect argument (collect function expressions)
      | .proj _ _ value =>
          collect value expressions
      | _ => expressions
  let rec
    /-- Bind each shared fragment once and replace all of its occurrences in the body. -/
    bind (nextIndex : Nat) (expressions : List Expr)
      (body : Expr) : MetaM Expr := do
    match expressions with
    | [] => continuation body
    | expression :: expressions =>
        let name ←
          if expression.isAppOfArity ``USize.ofNat 1 then
            let argument := expression.getAppArgs[0]!
            match argument.consumeMData with
            | .fvar _ => do
                let declaration ← getFVarLocalDecl argument
                pure (declaration.userName.appendAfter "Native")
            | _ =>
                pure (nativeIndexBaseName nextIndex)
          else
            pure (nativeIndexBaseName nextIndex)
        withLetDecl name (mkConst ``USize) expression fun nativeValue => do
          let body :=
            body.replace fun candidate =>
              if candidate.consumeMData == expression then
                some nativeValue
              else
                none
          let result ← bind (nextIndex + 1) expressions body
          mkLetFVars
            (generalizeNondepLet := false) #[nativeValue] result
  bind 0 (collect body #[]).toList body

end TorchLean.Einops.Elab

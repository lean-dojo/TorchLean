/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Rep.Reindex -- shake: keep
public import TorchLean.Tensor.Rep.Traversal -- shake: keep

/-!
# Native tensor literals

Lean's bracket syntax builds a list unless its expected type is `TorchLean.Tensor α shape`.
Shape brackets are plain lists, since `TorchLean.Shape` is `List Nat`. For a tensor expected type,
nested brackets construct a tensor and check every dimension during elaboration.

List patterns keep their usual meaning, including empty and nested patterns. The tensor
elaborator builds each literal with `Tensor.ofList` or `Tensor.stackList`, so a literal is an
ordinary tensor in the `Storage` buffer of its element type.

The elaborator checks the entry count against the expected leading dimension itself and elaborates
every entry at the expected entry type, so rows of any count get their tensor type. It never asks
the unifier to evaluate `List.length` of the entries: the literal carries its expected type, and the
kernel checks that type by evaluating the length. The entries form one list of balanced appends of
chunks of at most `literalChunk` entries, so the term's depth grows with the logarithm of the entry
count and neither the elaborator's nor the kernel's recursion limit bounds the size of a literal.
-/

public meta section

namespace TorchLean.Tensor

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

/-- Brackets whose interpretation can be directed by an expected tensor type. -/
syntax (name := bracketLiteralStx) (priority := high)
  "[" withoutPosition(term,*,?) "]" : term

/-- Internal marker carrying the expected type through bracket expansion. -/
syntax (name := literalExpectedTypeStx) "tensor_literal_expected_type%" : term

/--
Keep the contents as Lean's builtin list syntax and mark the surrounding type
ascription for the tensor elaborator. Lean expands macros before collecting
pattern variables: a custom term node at that point would make even `[x]` an
invalid list pattern. A type ascription lets that collector see the ordinary
list constructors while leaving the expected-type decision to elaboration.

The inner node takes the kind of Lean's builtin list syntax, so its expansion keeps
Lean's own handling of long lists and cannot call this macro again.
-/
@[macro bracketLiteralStx]
def expandLiteral : Macro := fun stx => do
  let literal : TSyntax `term := ⟨stx.setKind ``«term[_]»⟩
  `(($literal : tensor_literal_expected_type%))

/-- Entries per chunk of a tensor literal's list (`chunkedList`). A literal with at most this many
entries is a plain list. -/
def literalChunk : Nat := 64

/-- The terms `values` of type `elementType` as one list term in the same order: a plain list of
at most `literalChunk` entries, otherwise `List.append` of the lists of the two halves, the function
itself, so no `HAppend` instance of the caller's context takes part. -/
partial def chunkedList (elementType : Expr) (values : Array Expr) : MetaM Expr := do
  if values.size ≤ literalChunk then
    return ← mkListLit elementType values.toList
  let half := values.size / 2
  mkAppM ``List.append #[← chunkedList elementType (values.extract 0 half),
    ← chunkedList elementType (values.extract half values.size)]

/--
Interpret marked brackets by their expected type. Ordinary lists, including the constructor
expressions produced while elaborating patterns, go straight to Lean's list elaboration.

For a tensor of positive rank, elaborate each entry at the scalar or subtensor type that the
trailing dimensions require, then build the tensor with the usual packed constructors, typed by the
expected type. Brackets that a caller has already macro-expanded are elaborated as a list and
checked against the expected type by unification.
-/
@[term_elab Lean.Parser.Term.typeAscription]
def elabLiteral : TermElab := fun stx expectedType? => withRef stx do
  let `(($literal : tensor_literal_expected_type%)) := stx
    | throwUnsupportedSyntax
  if let some expectedType := expectedType? then
    let expectedType ←
      withTransparency .reducible <| whnf (← instantiateMVars expectedType)
    if expectedType.isAppOfArity ``Tensor 3 then
      let tensorArguments := expectedType.getAppArgs
      let expectedShape ← withTransparency .reducible <| whnf tensorArguments[1]!
      unless expectedShape.isAppOfArity ``List.cons 3 do
        throwError
          "tensor bracket syntax requires a positive-rank tensor, but the expected \
            tensor shape is {expectedShape}"
      let shapeArguments := expectedShape.getAppArgs
      let expectedLength := shapeArguments[1]!
      let innerShape ← withTransparency .reducible <| whnf shapeArguments[2]!
      if literal.raw.isOfKind ``«term[_]» then
        let literalLength := mkNatLit literal.raw[1].getSepArgs.size
        unless ← withTransparency .default <|
            isDefEq expectedLength literalLength do
          throwError
            "tensor literal has leading dimension {literalLength}, but the expected \
              leading dimension is {expectedLength}"
      let scalarType := tensorArguments[0]!
      let storage := tensorArguments[2]!
      let elementType :=
        if innerShape.isAppOfArity ``List.nil 1 then
          scalarType
        else
          mkApp3 expectedType.getAppFn scalarType innerShape storage
      let entries? := if literal.raw.isOfKind ``«term[_]» then
        some literal.raw[1].getSepArgs else none
      let values ← match entries? with
        | some entries =>
          chunkedList elementType (← entries.mapM (elabTermEnsuringType · elementType))
        | none => elabTermEnsuringType literal (← mkAppM ``List #[elementType])
      -- Retain the expected storage even while the scalar's format proofs are pending.
      let result ← if innerShape.isAppOfArity ``List.nil 1 then
        mkAppOptM ``Tensor.ofList
          #[some scalarType, some storage, some values]
      else
        mkAppOptM ``Tensor.stackList
          #[some scalarType, some storage, some innerShape, some values]
      -- The counted entries match the leading dimension, so the kernel's evaluation of
      -- `values.length` confirms the expected type.
      if entries?.isSome then
        return ← mkExpectedTypeHint result expectedType
      return ← ensureHasType (some expectedType) result
  elabTerm literal expectedType?

end TorchLean.Tensor

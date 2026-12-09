/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Lowering.Pack.Index
public meta import TorchLean.Tensor.Einops.Elab

/-!
# Literal layout of a pack component

Native pack and native unpack index one component of a concrete plan through the same literal
metadata: the component's star shape, the trailing shape, the packed-axis length and the
component's offset on that axis. `packComponentLayout` computes it once, each literal with its
certified equality to the term of the checked plan, and both emitters read it.
-/

public meta section

namespace TorchLean.Einops.Elab

open Lean
open Lean.Elab.Term
open Lean.Meta

/-- The literal layout of one component of a concrete pack plan, each literal with its certified
equality to the term of the checked plan. -/
structure PackComponentLayout where
  /-- The component's star shape. -/
  starShape : Expr
  /-- The trailing shape of the plan. -/
  trailingShape : Expr
  /-- The length of the packed axis. -/
  packedAxisLength : Expr
  /-- The component's offset on the packed axis. -/
  offset : Expr
  /-- `starShape = Pack.starShape checked component`. -/
  hStarShape : Expr
  /-- `trailingShape = Pack.trailingShape checked`. -/
  hTrailingShape : Expr
  /-- `packedAxisLength = Pack.packedAxisLength checked`. -/
  hPackedAxisLength : Expr
  /-- `offset = Pack.componentOffset checked component`. -/
  hOffset : Expr

/-- The layout of component `componentIndex` of the concrete plan `checkedValue`, which `checked`
denotes, at the `Fin` term `component`. The offset is certified as the literal sum of the segment
lengths before the component and moved to `Pack.componentOffset` by
`Pack.componentOffset_eq_sum_take`. -/
def packComponentLayout (checked component : Expr) (checkedValue : Pack)
    (componentIndex : Nat) : TermElabM PackComponentLayout := do
  let starShape := Lean.toExpr <|
    PackPattern.starShape checkedValue.pattern checkedValue.inputShapes[componentIndex]!
  let trailingShape := Lean.toExpr checkedValue.trailingShape
  let packedAxisLength := mkNatLit checkedValue.segmentLengths.sum
  let offset := mkNatLit (checkedValue.segmentLengths.take componentIndex).sum
  let hStarShape ←
    certifyGeneratedInvariant "that a pack component has the checked star shape"
      (← mkEq starShape (← mkAppM ``Pack.starShape #[checked, component]))
  let hTrailingShape ←
    certifyGeneratedInvariant "that a pack component uses the checked trailing shape"
      (← mkEq trailingShape (← mkAppM ``Pack.trailingShape #[checked]))
  let hPackedAxisLength ←
    certifyGeneratedInvariant "that a pack component uses the checked packed-axis length"
      (← mkEq packedAxisLength (← mkAppM ``Pack.packedAxisLength #[checked]))
  let checkedPrefixSum ←
    mkAppM ``List.sum #[← mkAppM ``List.take #[
      ← mkAppM ``Fin.val #[component], ← mkAppM ``Pack.segmentLengths #[checked]]]
  let hPrefix ←
    certifyGeneratedInvariant "that a pack component has the checked prefix offset"
      (← mkEq offset checkedPrefixSum)
  let hOffset ←
    mkAppM ``Eq.trans #[hPrefix, ← mkAppM ``Eq.symm #[
      ← mkAppM ``Pack.componentOffset_eq_sum_take #[checked, component]]]
  return { starShape, trailingShape, packedAxisLength, offset,
           hStarShape, hTrailingShape, hPackedAxisLength, hOffset }

end TorchLean.Einops.Elab

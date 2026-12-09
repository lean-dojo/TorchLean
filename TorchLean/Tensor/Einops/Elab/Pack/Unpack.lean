/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

public import TorchLean.Tensor.Einops.Lowering.Pack.Index
public import TorchLean.Tensor.Einops.Lowering.Pack
public meta import TorchLean.Tensor.Einops.Elab.Pull
public import TorchLean.Tensor.Einops.Elab
public import TorchLean.Tensor.Einops.Elab.Pull
public import TorchLean.Tensor.Einops.Elab.Pack.Layout
import TorchLean.Tensor.Einops.Elab.Kernel.Index
import TorchLean.Tensor.Einops.Elab.Index

/-!
# Certified native unpack

Concrete unpack plans compile each component to a native kernel over the packed buffer. We first
try `compileNativeSlices?`, which copies one contiguous block of the packed buffer per leading
coordinate, and use the entry-by-entry `compileNativePullFlat?` when the slice copy does not apply
or its certificate fails. Each kernel is proved equal to its component of `Lowering.unpack`,
and plans with symbolic or nonportable shapes use that lowering directly.
-/

public meta section

namespace TorchLean.Einops.Elab

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

/--
Compile one checked unpack component to a specialized flat-index map.

The returned equality relates the executable map to the operation-level
`Pack.unpackFlat`, which is independently proved equal to the packed
coordinate semantics.
-/
private def compileUnpackFlatMap
    (checked : Expr) (checkedValue : Pack)
    (componentIndex componentCount : Nat) :
    TermElabM (Expr × Expr) := do
  let specializedChecked ← zetaReduce checked
  let component ← finIndexExpr componentCount componentIndex
  let layout ←
    packComponentLayout specializedChecked component checkedValue componentIndex
  let inputShapes ←
    mkAppM ``Pack.inputShapes #[specializedChecked]
  let inputShape ← mkAppM ``List.get #[inputShapes, component]
  let outputShape ←
    mkAppM ``Pack.packedShape #[specializedChecked]
  let inputSize ← mkAppM ``Shape.size #[inputShape]
  let outputSize ← mkAppM ``Shape.size #[outputShape]
  let inputIndexType ← mkAppM ``Fin #[inputSize]
  withLocalDeclD `inputIndex inputIndexType fun inputIndex => do
    let inputValue ← mkAppM ``Fin.val #[inputIndex]
    -- `Pack.packedIndex` on the literal layout, moved to the plan's terms by its equalities.
    let literalDirectIndex ←
      mkAppM ``Pack.packedIndex #[
        layout.starShape, layout.trailingShape,
        layout.packedAxisLength, layout.offset, inputValue]
    let hLiteralChecked ←
      mkAppOptM ``Pack.packedIndex_congr #[
        none, none, none, none, none, none, none, none, some inputValue,
        some layout.hStarShape, some layout.hTrailingShape,
        some layout.hPackedAxisLength, some layout.hOffset]
    -- Compile the literal index, then chain the equalities down to `Pack.unpackFlat`.
    let (compiledValue, hCompiledLiteral) ←
      compileRowMajorIndex literalDirectIndex #[
        ``Pack.packedIndex]
    let hCompiledDirect ←
      mkAppM ``Eq.trans #[hCompiledLiteral, hLiteralChecked]
    let hDirectCompact ←
      mkAppM ``Pack.packedIndex_eq_unpackIndex #[
        specializedChecked, component, inputIndex]
    let hCompiledCompact ←
      mkAppM ``Eq.trans #[hCompiledDirect, hDirectCompact]
    let compactBound ←
      mkAppM ``Pack.unpackIndex_lt #[
        specializedChecked, component, inputIndex]
    let compiledBound ←
      mkAppM ``lt_of_eq_of_lt #[hCompiledCompact, compactBound]
    let compiledIndex ←
      mkAppOptM ``Fin.mk #[
        some outputSize, some compiledValue, some compiledBound]
    let compactFlatIndex ←
      mkAppM ``Pack.unpackFlat #[
        specializedChecked, component, inputIndex]
    let hCompiledIndex ←
      finIndexEquality outputSize compiledIndex compactFlatIndex
        hCompiledCompact
    -- Abstract the input index and state the equality against the unreduced plan.
    let flatMap ← mkLambdaFVars #[inputIndex] compiledIndex
    let hFlatMap ← mkLambdaFVars #[inputIndex] hCompiledIndex
    let originalCompactFlatMap ←
      mkAppM ``Pack.unpackFlat #[
        checked, component]
    let expected ←
      withLocalDeclD `index inputIndexType fun index =>
        mkEq (mkApp flatMap index)
          (mkApp originalCompactFlatMap index) >>= fun equality =>
        mkForallFVars #[index] equality
    let hFlatMap ←
      withTransparency .all <| mkExpectedTypeHint hFlatMap expected
    return (flatMap, hFlatMap)

/--
Compile one unpack component to `compileNativeSlices?` with one contiguous block of the packed
buffer per leading coordinate, starting at the component's segment offset in its packed row.

`simp` and `omega` with the `Pack.packedIndex` lemmas prove that each slice index is the
index the specialized flat map selects.
-/
private def compileNativeUnpackSlices?
    (componentShape packedTensor flatMap : Expr)
    (checkedValue : Pack) (componentIndex : Nat) :
    TermElabM (Option (Expr × Expr)) := do
  let starShape :=
    PackPattern.starShape checkedValue.pattern
      checkedValue.inputShapes[componentIndex]!
  let trailingSize := Shape.size checkedValue.trailingShape
  compileNativeSlices? componentShape packedTensor flatMap
      (Shape.size checkedValue.leadingShape)
      (Shape.size starShape * trailingSize)
      (checkedValue.segmentLengths.sum * trailingSize)
      ((checkedValue.segmentLengths.take componentIndex).sum * trailingSize)
    fun _ _ sourceIndex mappedIndex => do
      -- Rewrite the `finProdFinEquiv` value first: once `simp_all` evaluates the
      -- literal product in its type, the value lemma does not match.
      let tactic ←
        `(tactic|
          simp only [Equiv.toFun_as_coe, Fin.val_cast,
            finProdFinEquiv_apply_val] <;>
          simp_all (config := { zeta := true }) [
            Pack.packedIndex,
            Pack.packedIndex_row_column,
            Shape.size]
          <;> omega)
      certifyWithTactic
        "that contiguous unpack slices implement the checked flat map"
        (← mkEq sourceIndex mappedIndex) tactic

/--
Compile every component of one concrete unpack plan to native flat loops.

The result has the same dependent component family as ordinary `unpack`. Each component is a
`Native.tensorKernel` whose reference is the matching component of `Einops.Lowering.unpack`.
-/
def compileNativeUnpack?
    (scalarType storage checked packedTensor : Expr)
    (checkedValue : Pack) :
    TermElabM (Option Expr) := do
  let componentCount := checkedValue.inputShapes.length
  let packedDimensions := checkedValue.packedShape.map Lean.toExpr
  let mut components : List Expr := []
  for componentIndex in [:componentCount] do
    let component ← finIndexExpr componentCount componentIndex
    let componentShape :=
      Lean.toExpr checkedValue.inputShapes[componentIndex]!
    let (flatMap, hFlatMap) ←
      compileUnpackFlatMap checked checkedValue componentIndex componentCount
    let sliceResult? ←
      observing? <|
        compileNativeUnpackSlices? componentShape packedTensor flatMap
          checkedValue componentIndex
    let some (implementation, hImplementation) ←
        match sliceResult?.join with
        | some result => pure (some result)
        | none =>
            compileNativePullFlat? componentShape packedTensor flatMap
              (nativeSourceDimensions? := some packedDimensions)
      | return none
    let compiled ←
      mkAppOptM ``Tensor.pullFlat #[
        some scalarType, some storage, none, none,
        some flatMap, some packedTensor]
    let compactFlatMap ←
      mkAppM ``Pack.unpackFlat #[
        checked, component]
    let hCompiledCompact ←
      mkAppOptM ``Tensor.pullFlat_congr #[
        some scalarType, some storage, none, none,
        some flatMap, some compactFlatMap, some hFlatMap,
        some packedTensor]
    let unpacked ←
      mkAppOptM ``Lowering.unpack #[
        some scalarType, some storage, some checked, some packedTensor]
    let reference := mkApp unpacked component
    let hReferenceCompact ←
      mkAppOptM
        ``Pack.denoteUnpack_eq_pullFlat #[
          some scalarType, some storage, some checked,
          some packedTensor, some component]
    let hCompiledSemantic ←
      mkAppM ``Eq.trans #[
        hCompiledCompact, ← mkAppM ``Eq.symm #[hReferenceCompact]]
    let hUnpackCorrect ←
      mkAppOptM ``Lowering.unpack_eq_denoteUnpack #[
        some scalarType, some storage, some checked, some packedTensor]
    let hReferenceSemantic ←
      mkAppM ``congrFun #[hUnpackCorrect, component]
    let hCompiledReference ←
      mkAppM ``Eq.trans #[
        hCompiledSemantic, ← mkAppM ``Eq.symm #[hReferenceSemantic]]
    let result ←
      mkAppM ``Native.tensorKernel #[
        reference, compiled, implementation,
        hCompiledReference, hImplementation]
    components := components.concat result
  let componentShapes := checkedValue.inputShapes.map Lean.toExpr
  return some <|
    ← buildTensorFamily scalarType storage componentShapes components

end TorchLean.Einops.Elab

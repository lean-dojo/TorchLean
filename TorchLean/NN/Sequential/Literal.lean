/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Builder.Layer -- shake: keep

/-!
# Sequential Model Literals

TorchLean sequential models are shape-indexed (`Sequential σ τ`), so a model cannot be a plain
`List` of layers the way PyTorch's `nn.Sequential(a, b, c)` holds a list of modules: every element
of a Lean list has the same type. Two list-shaped spellings expand to ordinary composition through
`TorchLean.nn.compose` instead:

- `nn.Sequential![a, b, c]` runs each entry as a monadic layer builder and returns the composed
  model in that monad. It is the spelling used with the seeded builders of
  `TorchLean.NN.Builder`.
- `nn.compose![a, b, c]` composes already-built layers or sequential models without any monad.

Both are scoped syntax in the `TorchLean` namespace, so they become available after
`open TorchLean`. The `!` suffix keeps `nn.Sequential` itself usable as a type name in expressions
such as `nn.Sequential σ τ`.

When adjacent entries have incompatible shapes, the error names both entries by position, as in
`layer 3 expects input shape ..., but layer 2 outputs ...`, and shows the two shapes.

Both literals compose their entries as a balanced tree of `compose`, so the nesting depth of the
expansion is the logarithm of the entry count, and the builders still run in entry order. Since
`Sequential.comp` appends the layer lists, the model is the same list of layers as the chain
`a >>> (b >>> c)`.
-/

public section

namespace TorchLean

/--
`nn.Sequential![a, b, c]` builds a sequential model from monadic layer builders.

Each entry runs in order in the ambient monad and the results are chained with
`TorchLean.nn.compose`, so the output shape of every entry must match the input shape of
the next. A single entry is converted to a `Sequential` model with
`TorchLean.nn.AsSequential.asSequential`. Entries may be layers or sequential models.

Example:
```lean
-- The counterpart of `torch.nn.Sequential(...)`: the entries are builders, they run in order,
-- and adjacent shapes must agree or the model does not elaborate.
def model : nn.Builder (nn.Sequential [2] [1]) :=
  nn.Sequential![
    nn.linear 2 8,
    nn.op .relu,
    nn.linear 8 1
  ]
```
-/
scoped syntax (name := nnSequentialBangStx) "nn.Sequential!" "[" term,+ "]" : term

/--
`nn.compose![a, b, c]` composes already-built layers and sequential models without a monad.

Entries are composed left to right with `TorchLean.nn.compose`, so the output shape of
every entry must match the input shape of the next. A single entry is returned unchanged.

Example:
```lean
-- The same list syntax for models that are already built, without a builder monad.
def stack (first : nn.Sequential [4] [8]) (second : nn.Sequential [8] [2]) :
    nn.Sequential [4] [2] :=
  nn.compose![first, second]
```
-/
scoped syntax (name := nnComposeBangStx) "nn.compose!" "[" term,+ "]" : term

meta section

open Lean Meta Elab Term

-- In `compose left right` the expected type of `right` is `G output result`, where `output` is
-- the shape `left` produces. We read that index only after the check has failed, and get the
-- shape `right` actually accepts through its `AsSequential` instance.
private def shapeMismatch? (expectedType value : Expr) : MetaM (Option (Format × Format)) := do
  let saved ← Meta.saveState
  try
    let .app (.app _ output) _ ← instantiateMVars expectedType | return none
    let model ← mkAppM ``nn.AsSequential.asSequential #[value]
    let type ← instantiateMVars (← whnf (← inferType model))
    unless type.isAppOfArity ``TorchLean.nn.Sequential 2 do
      return none
    let input := type.getAppArgs[0]!
    let output ← instantiateMVars output
    let input ← instantiateMVars input
    if output.hasExprMVar || input.hasExprMVar then
      return none
    if ← isDefEq output input then
      return none
    return some (← ppExpr (← reduce output), ← ppExpr (← reduce input))
  catch _ =>
    return none
  finally
    saved.restore

private def compositionError (literal : String) (index : Nat)
    (expectedType value : Expr) : MetaM MessageData := do
  if let some (output, input) ← shapeMismatch? expectedType value then
    return m!"{literal}: layer {index + 1} expects input shape {input}, \
      but layer {index} outputs {output}.\n\
      Change layer {index + 1}'s input shape or insert a layer that converts \
      {output} to {input}."
  mkTypeMismatchError none value (← inferType value) expectedType

private def withComposition (literal : String) (index : Nat) (nextEntry : Syntax)
    (left right : Term) (continuation : Term → TermElabM Expr) : TermElabM Expr := do
  -- Coercion resolution can be deferred. Both error callbacks run only on failure, so inference
  -- and successful coercions behave as they would without the diagnostic.
  elabToSyntax (ref := nextEntry) (fun expectedType? => do
    let value ← elabTerm right expectedType? (catchExPostpone := false)
    ensureHasTypeWithErrorMsgs expectedType? value
      (fun _ => compositionError literal index)
      (fun _ => compositionError literal index)) fun checkedRight => do
        continuation (← `(TorchLean.nn.compose $left $checkedRight))

-- The entries `[lo, hi)` composed as a balanced tree: `compose` of the two halves, split at `mid`,
-- whose boundary is between layer `mid` and layer `mid + 1` (counting from 1). `node` combines the
-- halves' terms and the composition term; the nesting depth is the logarithm of the entry count,
-- and the entries keep their order. `elabToSyntax` adds the diagnostic hook without another
-- surface syntax.
private partial def expandTree (literal : String) (entries : Array Term) (lo hi : Nat)
    (leaf : Term → TermElabM Term)
    (node : Term → Term → (Term → Term → (Term → TermElabM Expr) → TermElabM Expr) →
      (Term → TermElabM Expr) → TermElabM Expr)
    (continuation : Term → TermElabM Expr) : TermElabM Expr := do
  if hi ≤ lo + 1 then
    return ← continuation (← leaf entries[lo]!)
  let mid := (lo + hi) / 2
  expandTree literal entries lo mid leaf node fun left =>
    expandTree literal entries mid hi leaf node fun right =>
      node left right (withComposition literal mid entries[mid]!) continuation

-- `nn.Sequential!`: each half is a builder; the node runs the left half, then the right half, and
-- composes the two models. One entry alone becomes a `Sequential` model.
private def expandSequential (entries : Array Term) (continuation : Term → TermElabM Expr) :
    TermElabM Expr := do
  if entries.size == 1 then
    return ← continuation (← `(do
      let a ← ($(entries[0]!))
      pure (TorchLean.nn.AsSequential.asSequential a)))
  expandTree "nn.Sequential!" entries 0 entries.size pure
    (fun left right compose continuation => do
      compose (← `(a)) (← `(b)) fun composition => do
        continuation (← `(do
          let a ← ($left)
          let b ← ($right)
          pure $composition)))
    continuation

-- `nn.compose!`: the halves are layer-like values, composed directly.
private def expandCompose (entries : Array Term) (continuation : Term → TermElabM Expr) :
    TermElabM Expr :=
  expandTree "nn.compose!" entries 0 entries.size pure
    (fun left right compose continuation => compose left right continuation) continuation

namespace nn

/-- Elaborator for `nn.Sequential![...]`, which reports a shape mismatch by entry position. -/
@[term_elab TorchLean.nnSequentialBangStx]
def elabSequentialLiteral : TermElab := fun stx expectedType? => do
  let `(nn.Sequential![$entries:term,*]) := stx | throwUnsupportedSyntax
  expandSequential entries.getElems fun expanded =>
    withMacroExpansion stx expanded <| elabTerm expanded expectedType?

/-- Elaborator for `nn.compose![...]`, which reports a shape mismatch by entry position. -/
@[term_elab TorchLean.nnComposeBangStx]
def elabComposeLiteral : TermElab := fun stx expectedType? => do
  let `(nn.compose![$entries:term,*]) := stx | throwUnsupportedSyntax
  expandCompose entries.getElems fun expanded =>
    withMacroExpansion stx expanded <| elabTerm expanded expectedType?

end nn

end

end TorchLean

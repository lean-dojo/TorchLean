/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Selection
public import TorchLean.NN.Autograd.Program

/-!
# Function Transforms

Automatic differentiation transforms for one-argument tensor programs, in the style of
`torch.func`: `autograd.grad`, `autograd.vjp`, `autograd.jacrev`, `autograd.jacfwd` and
`autograd.hessian`. Programs use the differentiable operations throughout, since a value computed
on the host falls outside the recorded graph. Each transform takes the one-argument program
`Program α [σ] τ` at the scalar that it runs: `α` for `grad`, `vjp`, `jacrev` and `jacfwd`, and
`Dual α` for `hessian`, which differentiates a reverse pass over dual scalars. A function written
once for every scalar, an `autograd.TensorFunction`, is passed as it is. The modules under
`TorchLean/NN/Autograd/` make up the public autograd API.
-/

@[expose] public section

namespace TorchLean

namespace autograd

/-- A scalar-polymorphic tensor function written against TorchLean's differentiable operations. At
every scalar type it is, by unfolding `CurriedRef`, the one-argument `Program α [σ] τ` that the
transforms below take, so one function serves every scalar and `hessian` as well. -/
abbrev TensorFunction (σ τ : Shape) :=
  ∀ {α : Type}, [TorchLean.Storage α] → [Context α] → {m : Type → Type} → [Monad m] →
      [Ops (m := m) (α := α)] →
      Ops.Ref (m := m) (α := α) σ →
      m (Ops.Ref (m := m) (α := α) τ)

/--
The Jacobian with output axes followed by input axes whose column along each basis vector of the
flattened input is `column` of that vector, the columns computed in index order. An input with no
entries has no column, and `column` still runs once along zero, so its checks run.
-/
def jacobianOfColumns {σ τ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (column : Tensor α σ → IO (Tensor α τ)) : IO (Tensor α (τ ++ σ)) := do
  if σ.size = 0 then
    let _ ← column (Tensor.zeros σ)
  let columns ← Tensor.stackLeadingM fun (index : Fin σ.size) =>
    column ((Tensor.oneHot (α := α) σ.size (.scalar index)).reshape σ (by simp))
  let matrix := columns.reshape [σ.size, τ.size] (by simp)
  pure <| (Tensor.permute matrix
      (Shape.adjacentSwap [σ.size, τ.size] 0) [τ.size, σ.size]).reshape (τ ++ σ)
    (by simp [Shape.size_append])

/--
Forward-mode Jacobian with output axes followed by input axes, matching `jacrev`. The program is
lowered once, and each input basis vector runs through the checked graph JVP, which applies the
primitive differentiation rules, including stopped gradients and the runtime's choices at
nonsmooth points. PyTorch analogue: `torch.func.jacfwd`.
-/
def jacfwd {σ τ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (f : Program α [σ] τ) (input : Tensor α σ) : IO (Tensor α (τ ++ σ)) := do
  let c ← Program.lowerToTypedGraph (α := α) (paramShapes := ([] : List Shape))
    (inputShapes := [σ]) (τ := τ) f
  jacobianOfColumns (σ := σ) (τ := τ) fun direction => do
    let (_, tangentContext) ← IO.ofExcept <|
      TypedGraph.jvpChecked c.nodes (.cons input .nil) (.cons direction .nil) ()
    pure (TensorPack.getIdx tangentContext c.output)

/--
Hessian of a scalar function, with one copy of the input axes for each derivative. The program is
lowered once at dual scalars, and column `i` is the Hessian-vector product (`TypedGraph.hvp`)
along the `i`-th basis vector of the flattened input. PyTorch analogue: `torch.func.hessian`.
-/
def hessian {σ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (f : Program (Dual α) [σ] []) (input : Tensor α σ) : IO (Tensor α (σ ++ σ)) := do
  let graph ← Program.lowerToTypedGraph (α := Dual α) (paramShapes := ([] : List Shape))
    (inputShapes := [σ]) f
  jacobianOfColumns (σ := σ) (τ := σ) fun direction => do
    let columns ← IO.ofExcept <| graph.hvp (.cons input .nil) (.cons direction .nil)
    pure (TorchLean.Pack.head columns)

/--
Vector-Jacobian product: pull `outputGradient` back through `f` at `input`. PyTorch analogue:
`torch.func.vjp`.
-/
def vjp {σ τ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (f : Program α [σ] τ) (input : Tensor α σ) (outputGradient : Tensor α τ) :
    IO (Tensor α σ) := do
  let emptyState : TorchLean.TensorPack α ([] : List Shape) := TorchLean.Pack.nil
  let (_, inputGradients) ←
    autograd.Program.vjp (α := α)
      (paramShapes := ([] : List Shape)) (inputShapes := [σ])
      (τ := τ)
      f emptyState (TorchLean.Pack.singleton input) outputGradient
  pure (TorchLean.Pack.head inputGradients)

/--
Reverse-mode Jacobian (`jacrev`) of a pure tensor function.

Returns a tensor with output axes followed by input axes, matching `jacfwd`. PyTorch analogue:
`torch.func.jacrev`.
-/
def jacrev {σ τ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (f : Program α [σ] τ) (input : Tensor α σ) :
    IO (Tensor α (τ ++ σ)) := do
  let emptyState : TorchLean.TensorPack α ([] : List Shape) := TorchLean.Pack.nil
  let rows ←
    autograd.Program.jacrev (α := α)
      (paramShapes := ([] : List Shape)) (inputShapes := [σ])
      (τ := τ)
      f emptyState (TorchLean.Pack.singleton input) .inputs
  pure (TorchLean.Pack.head rows)

/--
Differentiate a scalar-valued function with respect to its input.

By default this returns only the gradient, as `torch.func.grad` does. Set `value := true` to
return `(gradient, functionValue)` from the same evaluation, as `torch.func.grad_and_value` does.
-/
def grad {σ : Shape} {α : Type} [TorchLean.Storage α] [Context α]
    (f : Program α [σ] []) (input : Tensor α σ) (value : Bool := false) :
    IO (match value with
      | false => Tensor α σ
      | true => Tensor α σ × Tensor α []) := do
  let result ← autograd.Program.grad (α := α) (paramShapes := ([] : List Shape))
    (inputShapes := [σ]) f TorchLean.Pack.nil (TorchLean.Pack.singleton input) value
  pure <| match value, result with
    | false, (_, inputGradients) => TorchLean.Pack.head inputGradients
    | true, ((_, inputGradients), functionValue) =>
      (TorchLean.Pack.head inputGradients, functionValue)

end autograd

end TorchLean

/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Program
public import TorchLean.NN.Dual
public import TorchLean.NN.ScalarTrainer.Construction
public import TorchLean.NN.ScalarTrainer.GraphOps
public import TorchLean.NN.TypedGraph.WithData

/-!
# Program Transforms

`autograd.Program.grad`, `vjp`, `jvp`, `jacrev` and `hvp` differentiate a program whose arguments
are parameter tensors followed by input tensors, and data tensors after them (`data`, none by
default), which reach the program unchanged and get no gradient or tangent. Each one lowers the
program with `Program.lowerToTypedGraph` to a reusable `TypedGraph` whose data reads are those
tensors, and runs the checked graph passes on it:
`grad`, `vjp` and `jacrev` the reverse pass, `jvp` the forward-mode pass, and `hvp` the reverse
pass over `Dual` scalars (`TypedGraph.hvp`). Each takes the program at the scalar that it runs:
`α` for the first-order transforms and `Dual α` for `hvp`, so a program written for every scalar,
such as `nn.Sequential.forward`, is passed as it is, and a program that captures values of one
scalar is accepted at that scalar. `grad`, `vjp` and `hvp` return a parameter pack and an input
pack, `jacrev` the Jacobians of the arguments that a `Selection` keeps, and `jvp` the output
tangent.
With `value := true`, `grad` and `vjp` also return the output of the evaluation they differentiate.
The function and model transforms of `TorchLean.NN.Autograd.Function` and
`TorchLean.NN.Autograd.Model` pack their arguments into these and project the results.

They are executable runtime transforms, separate from the `fderiv` proof developments.
-/

@[expose] public section

namespace TorchLean

namespace Program

/-- The data references of a program lowered over graph data `Δ`: entry `i` reads entry `i` of the
data pack that `read` takes from the graph's data. -/
def dataReaders {β Δ : Type} [Storage β] : {ss : List Shape} → (Δ → TensorPack β ss) →
    Pack (fun s => Δ → Tensor β s) ss
  | [], _ => .nil
  | _ :: _, read => .cons (fun d => Pack.head (read d)) (dataReaders fun d => Pack.tail (read d))

/--
Lower a TorchLean program at the scalar `α` to a reusable `TypedGraph` over graph data `Δ`.

The program's data tensors are read from the graph's data by `read`; for a program without data
ports `Δ` is `Unit` by default. The graph retains a typed reference to the value returned by the
program, which may be an input or any recorded node. Scalar outputs use the same path with shape
`[]`.
-/
def lowerToTypedGraph {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {τ : Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (f : Program α (paramShapes ++ inputShapes) τ dataSs β) (Δ : Type := Unit)
    (read : Δ → TensorPack β dataSs := by exact fun _ => Pack.nil) :
    IO (TypedGraph α (paramShapes ++ inputShapes) τ Δ) := do
  let Γ : List Shape := paramShapes ++ inputShapes
  let build :
      TypedGraph.GraphM.WithData α Δ Γ (TypedGraph.GraphM.Var τ) := do
    let vs ← TypedGraph.GraphM.inputVars (α := α) (Δ := Δ) (Γ := Γ)
    CurriedRef.uncurry (ss := dataSs) (Ref := fun s => Δ → Tensor β s)
      (CurriedRef.uncurry (ss := Γ)
        (f (m := TypedGraph.GraphM.WithData α Δ Γ)) vs)
      (dataReaders read)
  IO.ofExcept (TypedGraph.lower (α := α) (Δ := Δ) (Γ := Γ)
    (τ := τ) build)

end Program

/-- Hessian-vector product, along `directions`, of a scalar loss lowered at dual scalars, at
`inputs`: one checked reverse pass over the dual values whose primals are `inputs` and whose
tangents are `directions`, keeping the tangents of the gradient, with the graph's data `data`. Each
call reads fresh dual values, so one graph serves every direction. -/
def TypedGraph.hvp {α Δ : Type} [Storage α] [Context α] {Γ : List Shape}
    (graph : TypedGraph (Dual α) Γ Shape.scalar Δ) (inputs directions : TensorPack α Γ)
    (data : Δ := by exact ()) : Except String (TensorPack α Γ) := do
  let (gradients, _) ← graph.vjpChecked (Pack.zipWith DualTensor.withTangents inputs directions)
    data (Tensor.scalar (1 : Dual α))
  pure (Pack.map DualTensor.tangent gradients)

namespace autograd.Program

/-- The arguments of a program that `jacrev` differentiates with respect to: the parameters, the
inputs, all of them in argument order, or the arguments at any positions in any order, counted
over the parameters and then the inputs. -/
inductive Selection (paramShapes inputShapes : List Shape) where
  | params
  | inputs
  | all
  | positions (positions : List (Fin (paramShapes ++ inputShapes).length))
  deriving DecidableEq, Repr

namespace Selection

variable {paramShapes inputShapes : List Shape}

/-- The shapes of the arguments that `selection` keeps. -/
def shapes : Selection paramShapes inputShapes → List Shape
  | .params => paramShapes
  | .inputs => inputShapes
  | .all => paramShapes ++ inputShapes
  | .positions chosen => chosen.map (paramShapes ++ inputShapes).get

/-- The tensors of a pack at `positions`, in the order of `positions`. -/
def gather {α : Type} [Storage α] {shapes : List Shape} (pack : TensorPack α shapes) :
    (positions : List (Fin shapes.length)) → TensorPack α (positions.map shapes.get)
  | [] => .nil
  | position :: rest => .cons (Pack.get pack position) (gather pack rest)

/-- The tensors of the arguments that `selection` keeps, from a parameter pack and an input
pack. -/
def select {α : Type} [Storage α] :
    (selection : Selection paramShapes inputShapes) →
      TensorPack α paramShapes × TensorPack α inputShapes → TensorPack α selection.shapes
  | .params, packs => packs.1
  | .inputs, packs => packs.2
  | .all, packs => Pack.append packs.1 packs.2
  | .positions chosen, packs => gather (Pack.append packs.1 packs.2) chosen

end Selection

/-- Reverse-mode Jacobian of the output with respect to the arguments that `selection` keeps, with
the output axes prepended to each kept tensor. Each output entry costs one reverse pass of the same
compiled graph. -/
def jacrev {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {τ : Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (f : Program α (paramShapes ++ inputShapes) τ dataSs β)
    (params : TensorPack α paramShapes)
    (xs : TensorPack α inputShapes)
    (selection : Selection paramShapes inputShapes)
    (data : TensorPack β dataSs := by exact Pack.nil) :
    IO (TensorPack α (selection.shapes.map (τ ++ ·))) := do
  let c ← Program.lowerToTypedGraph (α := α) (paramShapes := paramShapes)
      (inputShapes := inputShapes)
    (τ := τ) f Unit (fun _ => data)
  let Γ : List Shape := paramShapes ++ inputShapes
  let args : TensorPack α Γ :=
    Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) params xs
  let compiled ← IO.ofExcept <|
    TypedGraph.compileChecked c.nodes args ()
  TensorPack.stackLeadingM τ fun index => do
    let seedOut := (Tensor.oneHot (α := α) τ.size (.scalar index)).reshape τ (by simp)
    let allGradients := ((compiled.saved.backpropFrom c.output seedOut).toPack.split
      (ss₁ := Γ) (ss₂ := c.nodeShapes)).1
    pure (selection.select (Pack.split
      (ss₁ := paramShapes) (ss₂ := inputShapes) allGradients))

/--
Compute a tensor-output VJP with respect to parameters and inputs in one reverse pass. Set
`value := true` to return `(gradients, output)`, with the output of the forward evaluation that the
reverse pass reads.
-/
def vjp {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {τ : Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (f : Program α (paramShapes ++ inputShapes) τ dataSs β)
    (params : TensorPack α paramShapes)
    (xs : TensorPack α inputShapes)
    (seedOut : Tensor α τ) (value : Bool := false)
    (data : TensorPack β dataSs := by exact Pack.nil) :
    IO (match value with
      | false => TensorPack α paramShapes × TensorPack α inputShapes
      | true => (TensorPack α paramShapes × TensorPack α inputShapes) × Tensor α τ) := do
  let c ← Program.lowerToTypedGraph (α := α) (paramShapes := paramShapes)
      (inputShapes := inputShapes)
    (τ := τ) f Unit (fun _ => data)
  let Γ : List Shape := paramShapes ++ inputShapes
  let args : TensorPack α Γ :=
    Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) params xs
  let (gAll, output) ← IO.ofExcept (c.vjpChecked args () seedOut)
  let gradients := Pack.split (ss₁ := paramShapes) (ss₂ := inputShapes) gAll
  pure <| match value with
    | false => gradients
    | true => (gradients, output)

/-- Differentiate a scalar loss with respect to parameters and inputs in one reverse pass, as
`vjp` with a unit scalar seed. Set `value := true` to return `(gradients, loss)` from the same
evaluation. -/
def grad {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (loss : Program α (paramShapes ++ inputShapes) Shape.scalar dataSs β)
    (params : TensorPack α paramShapes)
    (xs : TensorPack α inputShapes) (value : Bool := false)
    (data : TensorPack β dataSs := by exact Pack.nil) :
    IO (match value with
      | false => TensorPack α paramShapes × TensorPack α inputShapes
      | true => (TensorPack α paramShapes × TensorPack α inputShapes) × Tensor α []) :=
  vjp loss params xs (Tensor.scalar (1 : α)) value data

/-- Jacobian-vector product of `f` at `(params, xs)` along `(vparams, vxs)`, in one checked
forward-mode pass. `vxs` is zero by default, which holds the inputs fixed. -/
def jvp {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {τ : Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (f : Program α (paramShapes ++ inputShapes) τ dataSs β)
    (params : TensorPack α paramShapes)
    (xs : TensorPack α inputShapes)
    (vparams : TensorPack α paramShapes)
    (vxs : TensorPack α inputShapes := TensorPack.fill (0 : α) (ss := inputShapes))
    (data : TensorPack β dataSs := by exact Pack.nil) :
    IO (Tensor α τ) := do
  let c ← Program.lowerToTypedGraph (α := α)
    (paramShapes := paramShapes) (inputShapes := inputShapes) f Unit (fun _ => data)
  let Γ : List Shape := paramShapes ++ inputShapes
  let args : TensorPack α Γ :=
    Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) params xs
  let dargs : TensorPack α Γ :=
    Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) vparams vxs
  let (_, tangentContext) ← IO.ofExcept <|
    TypedGraph.jvpChecked c.nodes args dargs ()
  pure (TensorPack.getIdx tangentContext c.output)

/--
Hessian-vector product (HVP) of a scalar loss in its parameters and inputs together.

The result is `d/dε (∇ loss(params + ε*vparams, xs + ε*vxs)) |_{ε=0}`, split into its parameter
and input halves, aligned with `paramShapes` and `inputShapes`. `vxs` is zero by default.

Implementation: the program is lowered at dual scalars (`Dual α`) and `TypedGraph.hvp` runs the
reverse pass over dual values whose tangents are `vparams` and `vxs`. The tangent part of the
resulting gradients is the HVP. Frozen and detached inputs are constants at both orders, since the
graph reads them detached (`TypedGraph.GraphM.ResolvedArgs.read`): for `x * x.detach()` it is `0`.

At a point where the loss is not twice differentiable, such as a ReLU input at zero or a tie in a
maximum, the result is not a Hessian-vector product: each forward rule and each pullback chooses its
branch on the primal value, with the conventions of `Dual` (ReLU's tangent and derivative are zero
at zero, a tie averages the tangents), so the result is the derivative along the directions of the
gradient on the branch chosen at the point. For `x * relu x` at `x = 0` it is `0`, the second
derivative from the left, where that from the right is `2`.
-/
def hvp {α : Type} [Storage α] [Context α]
    {paramShapes inputShapes : List Shape} {dataSs : List Shape} {β : Type} [Storage β]
    (loss : Program (Dual α) (paramShapes ++ inputShapes) Shape.scalar dataSs β)
    (params : TensorPack α paramShapes)
    (xs : TensorPack α inputShapes)
    (vparams : TensorPack α paramShapes)
    (vxs : TensorPack α inputShapes := TensorPack.fill (0 : α) (ss := inputShapes))
    (data : TensorPack β dataSs := by exact Pack.nil) :
    IO (TensorPack α paramShapes × TensorPack α inputShapes) := do
  let graph ← Program.lowerToTypedGraph (α := Dual α)
    (paramShapes := paramShapes) (inputShapes := inputShapes) loss Unit (fun _ => data)
  let gradients ← IO.ofExcept <| graph.hvp
    (Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) params xs)
    (Pack.append (ss₁ := paramShapes) (ss₂ := inputShapes) vparams vxs)
  pure (Pack.split (ss₁ := paramShapes) (ss₂ := inputShapes) gradients)

end autograd.Program

end TorchLean

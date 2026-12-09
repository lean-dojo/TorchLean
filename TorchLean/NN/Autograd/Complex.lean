/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.TensorPack
public import TorchLean.Tensor.Constructors
public import TorchLean.NN.Dual

/-!
# Real losses on complex parameters

An `Objective` returns a real scalar while retaining complex parameter tensors. Forward-mode
seeding differentiates both coordinates, including nonholomorphic operations such as conjugation
and squared magnitude. No complex-linear reverse rule is assumed. The gradient is represented as
`dL/dre + i*dL/dim`, so multiplying it by a real learning rate gives the ordinary Euclidean update
on the two coordinates. In the convention with a factor of one half in Wirtinger derivatives,
this is twice the conjugate Wirtinger derivative.

`autograd.Complex.jvp` computes one directional derivative, and `autograd.Complex.grad` evaluates
two directional passes per complex parameter entry. It is a reference algorithm, suited to small
models and to checking specialized backward implementations. Work with effects, such as reading
data or validating a model, runs once before, and the objective closes over its results. At
nonsmooth points and on complex branch cuts the scalar branch conventions apply.

An objective is evaluated at two scalar types: at `α` for its value and at `Dual α` for each
tangent. The tangent is a derivative of the value only when the objective at `Dual α` lifts the
objective at `α`, computing the same function on the primals through scalar operations whose dual
forms carry their derivatives. This is a hypothesis on the objective, which neither its purity nor
these definitions provide: an objective that branches on a hook whose answer differs between the
two types, such as `Algebraic.detach?`, or that tests a seeded value with `Algebraic.isZero`, can
differentiate one function while `grad` returns another. `grad_value` states only that the value
`grad` returns is the objective at the state.
-/

@[expose] public section

namespace TorchLean.autograd.Complex

open TorchLean (Dual)

/-- A real-valued objective on shape-indexed complex model state, defined at every scalar type.
`jvp` and `grad` read it at `Dual α` as the dual lifting of its value at `α` (module doc). -/
abbrev Objective (shapes : List Shape) :=
  ∀ {α : Type}, [Storage α] → [Context α] → [InverseTrig α] →
    TensorPack (ComplexScalar α) shapes → α

/--
Evaluate a real objective and its directional derivative in one forward-mode pass.

Both coordinates of `direction` are seeded independently, and the result is the primal and the
tangent of the objective at the seeded state, as from PyTorch's `torch.func.jvp`. Where the
objective at `Dual α` lifts the one at `α` (module doc), they are the value at `state` and the real
pairing `sum (dL/dre * direction.re + dL/dim * direction.im)`.
-/
def jvp {shapes : List Shape} (objective : Objective shapes)
    {α : Type} [Context α] [InverseTrig α]
    (state direction : TensorPack (ComplexScalar α) shapes) : α × α :=
  let seeded : TensorPack (ComplexScalar (Dual α)) shapes :=
    state.zipWith (fun parameter tangent =>
      Tensor.zipWith (fun z dz => ⟨⟨z.re, dz.re⟩, ⟨z.im, dz.im⟩⟩) parameter tangent) direction
  let result := objective seeded
  (result.primal, result.tangent)

/--
Differentiate a real objective with respect to every complex parameter coordinate.

Each entry of the returned state has `dL/dre` as its real part and `dL/dim` as its imaginary part,
the convention described in the module doc. The cost is two `jvp` passes per parameter entry.
Set `value := true` to also return the real objective value. Empty tensors stay empty, and the
value form evaluates the objective even when there are no parameters.
-/
def grad {shapes : List Shape} (objective : Objective shapes)
    {α : Type} [Storage α] [Context α] [InverseTrig α]
    (state : TensorPack (ComplexScalar α) shapes) (value : Bool := false) :
    if value then TensorPack (ComplexScalar α) shapes × α else
      TensorPack (ComplexScalar α) shapes :=
  let gradient := (Array.finRange shapes.length).foldl (init := TensorPack.fill 0)
    fun (gradient : TensorPack (ComplexScalar α) shapes) tensorIndex =>
      let shape := shapes.get tensorIndex
      gradient.set tensorIndex <| Tensor.ofFlatFn (s := shape) fun index =>
        let basis : Tensor α shape :=
          (Tensor.oneHot (α := α) shape.size (.scalar index)).reshape shape (by simp)
        let realDirection : TensorPack (ComplexScalar α) shapes :=
          (TensorPack.fill 0).set tensorIndex (basis.map ComplexScalar.ofReal)
        let imagDirection : TensorPack (ComplexScalar α) shapes :=
          (TensorPack.fill 0).set tensorIndex (basis.map fun x => ⟨0, x⟩)
        ⟨(jvp objective state realDirection).2, (jvp objective state imagDirection).2⟩
  match value with
  | true => (gradient, objective state)
  | false => gradient

/-- The value form of `grad` returns the gradient and the objective at the same state. The
gradient is the derivative of that value only under the lifting hypothesis of the module doc. -/
theorem grad_value {shapes : List Shape} (objective : Objective shapes)
    {α : Type} [Storage α] [Context α] [InverseTrig α]
    (state : TensorPack (ComplexScalar α) shapes) :
    grad objective state (value := true) = (grad objective state, objective state) :=
  rfl

end TorchLean.autograd.Complex

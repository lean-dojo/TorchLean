/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Autograd.Model
public import TorchLean.NN.Sequential.Execution
public import TorchLean.NN.Dual.Nested
public import TorchLean.NN.Dual.Ops

/-!
# Differentiating neural fields

Coordinate derivatives of a model remain functions of its parameters.
`autograd.Model.derivative` evaluates them, and `autograd.Model.derivativeBackward` pulls a
cotangent through them, which lets a PDE residual contribute to a training gradient. Directions are
arbitrary tensors of the input shape, so a derivative can follow any combination of input
coordinates. Repeated directions compute higher derivatives, and different directions compute
mixed derivatives.

The implementation nests forward-mode dual scalars around the existing model evaluator and
reverse pass. It does not approximate derivatives by finite differences. Directions and output
cotangents are held constant during differentiation. At nonsmooth points the scalar and graph
rules keep their branch conventions, so the result there follows those conventions and need not
be a classical derivative of any order. Both run on the host CPU over dual scalars and are the
proved specification (`derivative_eq`, `derivativeBackward_eq_adjoint_iteratedFDeriv`).

`autograd.Model.derivativeRef` is the same derivative as operations of any interpreter, through the
forward-mode interpreter `Dual.M`, and `autograd.Model.jetRef` gives every mixed coefficient of
one run: inside a loss program on an eager CUDA session every coefficient is a device tensor, and
the loss's ordinary backward pass gives the state gradient that `derivativeBackward` gives for a
cotangent. Their tangents follow the forward rules of `IR.Tangent.rule`, which are tested against
these transforms and not proved (`Dual.M`).
-/

@[expose] public section

namespace TorchLean.autograd.Model

/--
Evaluate an iterated input-directional derivative of a model in `mode`, evaluation by default.

An empty leading axis evaluates the model itself. For two rows `[v, w]`, the result is
`D_w D_v model(state, input)`, so `[v, v]` gives the second derivative along `v`. State is held
fixed, and all directions are constant vectors. Every direction has the entire input shape, so the
operation also covers vector-valued fields, multiple spatial coordinates, and batched input layouts.
It differentiates the forward evaluation over nested dual numbers, not the registered JVP rules.
Frozen and detached inputs are constants there as in `autograd.jacfwd` and the model VJP, since the
graph reads them detached (`TypedGraph.GraphM.ResolvedArgs.read`), but a tie of three or more
entries in a max or min reduction weights the tangents by their place in the reduction's tree
instead of taking their mean, 1/4, 1/4 and 1/2 for three entries in the default left fold. Over
`ℝ` it is the iterated Fréchet derivative where `derivative_eq` applies, that is where every
recorded operation carries a jet certificate (`Tape.GraphData.PreservesJet`); at a nonsmooth point
each rule takes the branch of the primal value, as `Dual` documents. Over a floating-point scalar
the same dual arithmetic is evaluated with rounding, and `derivative_eq` says nothing about its
error. It evaluates the graph with
`TypedGraph.lowerToTapeChecked`, which runs each node's `NodeData.validate` check before the node,
as `vjp`, `derivativeBackward` and `jacrev` do, and throws the first failure, such as a zero
`smooth_max_pool` beta.
-/
def derivative {σ τ : Shape} {order : Nat} (model : nn.Sequential σ τ)
    {α : Type} [Storage α] [Context α]
    (state : State model α) (input : Tensor α σ)
    (directions : Tensor α (Shape.dim order σ)) (mode : nn.Mode := .eval) : IO (Tensor α τ) := do
  let graph ← nn.Sequential.lowerToTypedGraph model mode (α := Dual.Nested α order)
  let state := state.map (Tensor.map (Dual.Nested.ofPrimal order))
  let input := Dual.Nested.seedTensor (fun i : Fin order => directions[i]) input
  let (_, context) ← IO.ofExcept
    (TypedGraph.lowerToTapeChecked graph.nodes (Pack.append state (Pack.singleton input)) ())
  pure (Dual.Nested.tangentTensor (TensorPack.getIdx context graph.output))

/--
Pull an output cotangent through an iterated input derivative of a model.

Returns `(stateGradient, inputGradient)`: the registered pullbacks of `vjp`, run over nested dual
numbers seeded with `directions` on the input, so the tangents of the gradients of the scalar
pairing of `outputGradient` with the model output. Its state gradient is the contribution of a
PDE residual to a training gradient on the host; a loss program takes the derivative with `jetRef`
instead, which runs on any session, the GPU included, and is differentiated by its backward pass.
The input gradient differentiates the same pairing with respect to collocation coordinates. An
empty leading axis gives the ordinary model VJP. The cotangent and directions are constants, even
when the caller computed them from the current residual or coordinates. The model runs in `mode`,
evaluation by default.

Over `ℝ`, where `derivativeBackward_eq_adjoint_iteratedFDeriv` applies (a jet certificate of the
pullbacks, `FDerivCorrectAt` at every point and a model `C^(order + 1)` in its state and input),
the result is the gradient of the pairing of `outputGradient` with
`derivative model state input directions`. Otherwise it is the output of the registered pullbacks,
evaluated in the scalar's arithmetic: a state entry that the model reads through a frozen port
receives zero, as in `vjp`, although that pairing may depend on it. Batch normalization in
evaluation reads its running statistics so: at scale one and running variance plus `eps` one, the
pairing of its first derivative changes at rate `-1/2` with the running variance, and the running
variance receives zero.
-/
def derivativeBackward {σ τ : Shape} {order : Nat} (model : nn.Sequential σ τ)
    {α : Type} [Storage α] [Context α]
    (state : State model α) (input : Tensor α σ)
    (directions : Tensor α (Shape.dim order σ)) (outputGradient : Tensor α τ)
    (mode : nn.Mode := .eval) :
    IO (State model α × Tensor α σ) := do
  let state := state.map (Tensor.map (Dual.Nested.ofPrimal order))
  let input := Dual.Nested.seedTensor (fun i : Fin order => directions[i]) input
  let outputGradient := Tensor.map (Dual.Nested.ofPrimal order) outputGradient
  let (stateGrad, inputGrad) ← vjp model state input outputGradient mode
  pure (stateGrad.map Dual.Nested.tangentTensor, Dual.Nested.tangentTensor inputGrad)

/-- The arguments of `nn.Sequential.forward model` for `Dual.coefficients`: the state and `input`,
and per direction a pack that holds the state fixed and moves the input along it. The model is
checked first (`nn.Sequential.validate`), and a failed check is reported through `Ops.fail`. -/
def inputSeeds {σ τ : Shape} (model : nn.Sequential σ τ)
    {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (state : Pack (Ops.Ref (m := m) (α := α)) (nn.Sequential.stateShapes model))
    (input : Ops.Ref (m := m) (α := α) σ) (directions : List (Ops.Ref (m := m) (α := α) σ)) :
    m (Pack (Ops.Ref (m := m) (α := α)) (nn.Sequential.stateShapes model ++ [σ]) ×
      List (Pack (fun s => Option (Ops.Ref (m := m) (α := α) s))
        (nn.Sequential.stateShapes model ++ [σ]))) := do
  if let .error message := nn.Sequential.validate model then
    Ops.fail (m := m) (α := α) message
  pure (state.append (.singleton input),
    directions.map fun d => (Pack.fill fun _ => none).append (.singleton (some d)))

/--
Every mixed input derivative of `model` in `mode`, evaluation by default, as operations of the
interpreter `m` (`Dual.coefficients` of `nn.Sequential.forward`): for the input directions
`directions = [d_0, ..., d_(k-1)]`, entry `i` of the `2^k` entries is the derivative of
`model(state, input)` along the directions whose bit is set in `i`, with the state held fixed;
entry `0` is the output, and a zero coefficient is a constant of zeros. One run of the model gives
them all: `[d, d]` gives the output, `D_d` twice and `D_d²`. On an eager session they are recorded
on its tape, on the CUDA device for a CUDA session, so a loss built from them, such as the residual
of a differential equation, differentiates to the state by the session's reverse sweep. The model
is checked first (`nn.Sequential.validate`), and a failed check and an operator without a forward
rule (`IR.Tangent.rule`) are reported through `Ops.fail`. The tangents follow those rules and not
the dual scalar arithmetic of `derivative`, so over a floating-point scalar the two round
differently, and no theorem relates this function to `derivative`.
-/
def jetRef {σ τ : Shape} (model : nn.Sequential σ τ)
    {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (state : Pack (Ops.Ref (m := m) (α := α)) (nn.Sequential.stateShapes model))
    (input : Ops.Ref (m := m) (α := α) σ) (directions : List (Ops.Ref (m := m) (α := α) σ))
    (mode : nn.Mode := .eval) : m (Array (Ops.Ref (m := m) (α := α) τ)) := do
  let (args, packs) ← inputSeeds model state input directions
  (← Dual.coefficients (nn.Sequential.forward model mode) args packs).mapM fun
    | some y => pure y
    | none => Ops.const (m := m) (α := α) (Tensor.zeros τ)

/--
`derivative` of `model` in `mode`, evaluation by default, as operations of the interpreter `m`:
`D_{d_(k-1)} ... D_{d_0} model(state, input)` for the input directions `[d_0, ..., d_(k-1)]`, with
the state held fixed, the last entry of `jetRef` (`Dual.derivative`). No direction is the model's
output, and a direction repeated `k` times gives the `k`-th derivative along it. With the loss
`⟨g, derivativeRef ...⟩` for a fixed `g`, the session's state gradient is the state gradient of
`derivativeBackward` with the cotangent `g`, up to the rounding of the two rule sets (`jetRef`).
-/
def derivativeRef {σ τ : Shape} (model : nn.Sequential σ τ)
    {α : Type} [Storage α] [Context α] {m : Type → Type} [Monad m] [Ops (m := m) (α := α)]
    (state : Pack (Ops.Ref (m := m) (α := α)) (nn.Sequential.stateShapes model))
    (input : Ops.Ref (m := m) (α := α) σ) (directions : List (Ops.Ref (m := m) (α := α) σ))
    (mode : nn.Mode := .eval) : m (Ops.Ref (m := m) (α := α) τ) := do
  let (args, packs) ← inputSeeds model state input directions
  Dual.derivative (nn.Sequential.forward model mode) args packs

end TorchLean.autograd.Model

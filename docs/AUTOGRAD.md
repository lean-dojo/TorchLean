# Automatic differentiation

This is the reference for automatic differentiation in TorchLean: the `autograd` transforms of
`TorchLean/NN/Autograd`, the graph and tape that implement them, the theorems that connect them to
Mathlib's derivatives, and the derivative and convergence tactics of `TorchLean/NN/Tactic`. The
READMEs of those two directories give the short version. The examples of each section read as one
Lean file: a later example uses the imports and `open` lines of the earlier ones.

## Mathematical setting

Let `E` and `F` be finite-dimensional real inner product spaces and let `f : E → F` be
differentiable at `x`, with Fréchet derivative `Df(x) : E → F`. The Jacobian-vector product (JVP)
and the vector-Jacobian product (VJP) of `f` at `x` are

```text
JVP_f(x, v) = Df(x) v      for a tangent v ∈ E,
VJP_f(x, w) = Df(x)* w     for a cotangent w ∈ F,
```

where `Df(x)*` is the adjoint of `Df(x)`, defined by `⟪Df(x) v, w⟫ = ⟪v, Df(x)* w⟫`. For
`f : ℝⁿ → ℝᵐ` with Jacobian matrix `J`, these are `J v` and `Jᵀ w`. The gradient of a scalar loss
`L : E → ℝ` is `∇L(x) = DL(x)* 1`, the VJP with seed `1`.

The chain rule `D(g ∘ f)(x) = Dg(f x) ∘ Df(x)` gives the two composition laws

```text
JVP_{g ∘ f}(x, v) = JVP_g(f x, JVP_f(x, v))
VJP_{g ∘ f}(x, w) = VJP_f(x, VJP_g(f x, w))
```

Forward mode evaluates the first law from the inputs to the output, carrying a tangent next to
each value. Reverse mode evaluates the second from the output back to the inputs, after a forward
pass that saves the intermediate values the VJPs read. When a value is read by several later
operations, its cotangent is the sum of their contributions, because the adjoint of the
duplication `u ↦ (u, u)` is addition. The `n`-th derivative is the continuous multilinear map
`Dⁿf(x)[v₁, …, vₙ]`, symmetric in its arguments when `f` is `n` times continuously
differentiable, and a Hessian-vector product is the JVP of the gradient, `D(∇L)(x) v`.

In Lean, `Df(x)` is Mathlib's `fderiv ℝ f x`, its adjoint is `(fderiv ℝ f x).adjoint`, and
`Dⁿf(x)` is `iteratedFDeriv ℝ n f x`. Real tensors `Tensor ℝ s` carry the Euclidean inner product
`⟪x, y⟫ = ∑ i, x i * y i` (`TorchLean/Tensor/Euclidean.lean`). The graph theorems state their
results on the flattened vectors `Tensor.toVec` and `TensorPack.toVec` in
`EuclideanSpace ℝ (Fin n)`, and `Tensor.toVecₗᵢ` is the corresponding linear isometry. The
structure `HasPullbackAt f D b x` (`TorchLean/NN/FDeriv/Pullback.lean`) packages a derivative with
its adjoint: `f` has Fréchet derivative `D` at `x`, and `⟪D u, δ⟫ = ⟪u, b δ⟫` for all `u` and `δ`.

## Implementation

The transforms are executable programs over any scalar type with `Storage` and `Context`. Proofs
about them are a separate layer, over a commutative semiring for the adjoint law and over `ℝ` for
derivatives, and the theorems below connect that layer to the same executable data.

- **Programs.** `Program α ss τ` (`TorchLean/NN/Program.lean`) is a tensor program written against
  the `Ops` interface (`TorchLean/NN/Ops.lean`), on which the operations of `nn.functional` are
  built, and polymorphic in the monad and in the interpreter. A value computed outside these
  operations is a constant and receives no derivative.
  `autograd.TensorFunction σ τ` is a one-argument program written once for every scalar type.
- **Typed graphs.** `Program.lowerToTypedGraph` (`TorchLean/NN/Autograd/Program.lean`) records a
  program as a `TypedGraph α Γ τ Δ` (`TorchLean/NN/TypedGraph/WithData.lean`): the shapes of its
  SSA nodes, their executable data `Tape.GraphData α Δ Γ nodeShapes`, and a typed reference to
  the output. Each node's `NodeData` (`TorchLean/NN/TypedGraph/Data.lean`) holds the programs
  `forward`, `jvp`, `vjp` and `validate`, the runtime domain check, and optionally `prepare?`, a
  preparation program certified to preserve the dense VJP.
- **Forward mode.** `TypedGraph.jvpChecked` (`TorchLean/NN/TypedGraph.lean`) validates each node
  while it evaluates the primal and tangent contexts together.
- **Reverse mode.** `TypedGraph.vjpChecked` (`TorchLean/NN/TypedGraph/WithData.lean`) runs
  `TypedGraph.compileChecked`, which validates and evaluates each node once and saves its local
  reverse program, then sweeps the saved programs back from the selected output. With storage
  equality and certified compact support the sweep visits only the output's dependencies.
  `TypedGraph.compileChecked_eq` identifies the compiled execution with the checked tape lowering
  `TypedGraph.lowerToTapeChecked`.
- **The tape.** Eager sessions record on the tape of `TorchLean/NN/Tape.lean`, a grow-only array
  of nodes, each with its parents and a local VJP. The reverse sweep walks node ids from last to
  first and sums the contributions that several children send to one parent. The CPU tape stores
  `SomeTensor α` and the CUDA tape `LibTorch.SomeBuffer`.
- **Forward over reverse.** `TypedGraph.hvp` runs the reverse pass of a graph lowered at the dual
  numbers `Dual α` (`TorchLean/NN/Dual.lean`), whose tangents are the direction. The tangents of
  the resulting gradient are the Hessian-vector product.
- **Higher derivatives.** `Dual.Nested α n` (`TorchLean/NN/Dual/Nested.lean`) nests `n` layers of
  dual numbers, one per direction, with the last direction outermost. The coefficient that
  contains every infinitesimal is the mixed derivative.

Executable graphs carry no proofs. The proof-carrying `Tape.LawfulNode` and `Tape.Graph`
(`TorchLean/NN/Tape/Graph.lean`) pair the same `NodeData` with the local adjoint law
`NodeData.IsAdjoint`: `dotProduct (jvp x dx d) δ = dotList dx (vjp x d δ)` for every input,
tangent, environment and cotangent, over any commutative semiring.
`Tape.NodeData.FDerivCorrect` (`TorchLean/NN/Tape/RealGraph/FDeriv.lean`) states over `ℝ` that a
node's JVP is the Fréchet derivative of its forward map. The theorems that relate the two layers:

- The reverse pass of a `Tape.Graph` is the adjoint of its JVP:
  `Tape.Graph.jvpCtx_backpropCtx_adjoint` (`TorchLean/NN/Tape/Graph.lean`).
- Checked forward mode computes `fderiv`, and checked reverse mode its adjoint:
  `TypedGraph.jvpChecked_eq_fderiv` and `TypedGraph.vjpChecked_eq_fderiv`
  (`TorchLean/NN/TypedGraph/WithData/Checked.lean`).
- The recorded node of an operator whose rule carries a derivative certificate at the values it
  reads has its pullback there, and node pullbacks compose to the pullback of the graph:
  `TypedGraph.GraphM.opNode_hasPullbackAt` and
  `TypedGraph.vjp_eq_fderiv_of_hasPullbackAt` (`TorchLean/NN/TypedGraph/GraphM/FDeriv.lean`).
- Nested dual numbers compute `iteratedFDeriv`: `Dual.Nested.tangent_jet` and the `jet_*` rules
  (`TorchLean/NN/Dual/Jet.lean`).
- The checked nested reverse pass computes the higher derivatives of the adjoint derivative:
  `TypedGraph.tangent_vjpChecked_iteratedFDeriv`
  (`TorchLean/NN/TypedGraph/WithData/HigherOrder.lean`).
- The public neural-field transforms compute their derivatives: `autograd.Model.derivative_eq`
  and `autograd.Model.derivativeBackward_eq_adjoint_iteratedFDeriv`
  (`TorchLean/NN/Autograd/Model/Reverse.lean`).

The first holds over any commutative semiring, which floating-point arithmetic is not, and the
others are statements about exact real arithmetic. None of them identifies a floating-point run
with real arithmetic.

## Transforms

### Functions and programs

`TorchLean/NN/Autograd/Function.lean` differentiates a one-argument tensor program, in the style
of `torch.func`:

- `autograd.grad f x` returns the gradient of a scalar function, and `(value := true)` also its
  value from the same evaluation.
- `autograd.vjp f x seed` pulls an output cotangent back to the input.
- `autograd.jacrev f x` and `autograd.jacfwd f x` return the Jacobian with the output axes
  followed by the input axes, `jacrev` with one reverse pass per output entry and `jacfwd` with
  one checked JVP per input basis vector.
- `autograd.hessian f x` returns the Hessian of a scalar function, with one copy of the input
  axes for each derivative. Its columns are Hessian-vector products along the basis vectors.

`TorchLean/NN/Autograd/Program.lean` differentiates a program whose arguments are parameter
tensors followed by input tensors, with optional data tensors after them that get no gradient:
`autograd.Program.grad`, `vjp`, `jvp`, `jacrev` (for the arguments that a `Selection` keeps) and
`hvp`. Each transform takes the program at the scalar it runs: `α` for the first-order transforms
and `Dual α` for `hessian` and `hvp`, so a program written for every scalar is passed unchanged.
At a point where the loss is not twice differentiable, such as a ReLU input at zero or a tie in a
maximum, `hvp` returns the derivative of the gradient on the branch that the primal value selects.
For `x * relu x` at `x = 0` it is `0`, the second derivative from the left; the one from the right
is `2`.

### Model losses

`autograd.Model.State model α` has the same typed tensor layout as the model's state.
Differentiation returns a fresh state-shaped gradient. Tensors have no mutable `.grad` field.

```lean
import TorchLean.NN.Builder
import TorchLean.NN.Autograd.Model
import TorchLean.Tensor.Literal

open TorchLean

def model : nn.Sequential [2] [1] := nn.build 0 (nn.linear 2 1)

#eval show IO Unit from do
  let state : autograd.Model.State model Float := nn.initialState model
  let input : Tensor Float [2] := [0.5, -1.0]
  let target : Tensor Float [1] := [0.25]
  let (gradient, lossValue) ← autograd.Model.grad model
    autograd.Model.Loss.mse state input target (value := true)
  IO.println s!"loss = {lossValue}, gradient = {reprStr gradient}"
```

The model transforms are:

- `grad`: the gradient of a loss with respect to the model state, and with `(value := true)` also
  the loss from the same evaluation.
- `vjp`: the state and input gradients induced by an output cotangent.
- `jacrev`: the Jacobian of the output with respect to the state, one Jacobian per state tensor.
- `jvp`: the directional derivative of a loss along a direction in the state.
- `hvp`: the Hessian-vector product of a loss along a direction in the state.

`Loss.detach loss` stops gradients through the model output. Each transform takes the model's
`mode`, evaluation by default. In `Mode.train` the transform records the model once, so its random
operators read the keys fixed at recording, and buffer updates such as batch normalization's
running statistics are not written.

A loss `autograd.Model.Loss τ target` reads a model output of shape `τ` against a target port. A
`.value shape` target is a tensor in the scalar type. It is the target of `Loss.mse`, of
`Loss.crossEntropy dim` with class weights such as one-hot rows, and of the trainer's objectives.
A `.labels leading trailing classes` target is a tensor of class indices in `Fin classes` whose
shape is that of the logits `leading ++ [classes] ++ trailing` without the class axis. The
transforms pass it as data: it gets no gradient and is never converted to the scalar type.

```lean
def classifier : nn.Sequential [4, 2] [4, 3] := nn.build 0 (nn.linear 2 3 (batchShape := [4]))

-- Four rows of logits over three classes, and one label per row.
def labelLoss : autograd.Model.Loss [4, 3] (.labels [4] [] 3) := .crossEntropy 1

#eval show IO Unit from do
  let state : autograd.Model.State classifier Float := nn.initialState classifier
  let input : Tensor Float [4, 2] := [[0.5, -1.0], [1.0, 0.0], [0.0, 1.0], [-0.5, 0.5]]
  let labels : Tensor (Fin 3) [4] := [2, 0, 1, 1]
  let (gradient, lossValue) ← autograd.Model.grad classifier labelLoss state input labels
    (value := true)
  IO.println s!"loss = {lossValue}, gradient = {reprStr gradient}"
```

`Loss.crossEntropy dim` takes a proof, discharged when the loss is built, that `dim` is the class
axis: an axis of the output for a `.value` target, and `leading.rank` for `.labels`. No loss exists
for an invalid axis.

For an output cotangent:

```lean
-- `seed` has the model's output shape.
def pullBack {σ τ : Shape} (model : nn.Sequential σ τ) (state : autograd.Model.State model Float)
    (input : Tensor Float σ) (seed : Tensor Float τ) : IO Unit := do
  let (gradient, inputGradient) ← autograd.Model.vjp model state input seed
  IO.println s!"state gradient = {reprStr gradient}"
  IO.println s!"input gradient = {reprStr inputGradient}"
```

The loss transforms differentiate the model state, which is what an optimizer updates, and not
the input or the target. Use `vjp` to pull an output gradient back to the input, or define a
scalar tensor function whose argument is the differentiation input. In an eager session, inputs
are recorded without a gradient by default, and model parameters are trainable unless a layer
marks them frozen.

### Neural fields and PDE residuals

`autograd.Model.derivative model state input directions` computes input-directional derivatives
with the parameter state held fixed. The leading axis of `directions` selects the derivative
order: an empty leading axis evaluates the model, `[dx]` computes one derivative, and `[dx, dy]`
computes the mixed derivative `D²u(x)[dx, dy]`. Each row has the model's input shape. Directions
need not be coordinate basis vectors, and the API fixes neither the dimension nor the derivative
order. Evaluation propagates nested dual scalars and uses no finite differences.

To train on a derivative, use `autograd.Model.derivativeBackward` with the same arguments and an
output cotangent. It returns parameter and input gradients. For a squared PDE residual
`(u_xx - f)^2 / 2`, pass `u_xx - f` as that cotangent, and the parameter result is this
residual's contribution to the training gradient. The directions and the cotangent are held
constant in the pullback. Separate boundary terms use the ordinary model VJP.

The derivative transforms run the model in evaluation mode unless `mode` says otherwise.
`autograd.Model.derivative` differentiates the forward evaluation over nested dual numbers
(`derivative_eq`), not the registered JVP rules, so it can differ from `autograd.jacfwd` and the
model VJP at nonsmooth points. At a tie of three or more entries in a max or min reduction, it
weights the tangents by their position in the reduction tree instead of taking their mean: 1/4,
1/4 and 1/2 for three entries in the default left fold. Like the model VJP, it runs each node's
`NodeData.validate` check and throws the first failure. The equation determines how smooth the
model must be: the second derivative of a ReLU MLP is not a useful model of classical curvature.
Each call lowers the model at the required nested scalar type, so high derivative orders can be
expensive.

`scripts/lake.sh exe torchlean pinn` runs a complete Lean-only example. It trains a tanh MLP on
`u'' = -2`, `u(-1) = u(1) = 0` without solution labels. The loss samples the equation residual at
five interior collocation points and the boundary residual at both endpoints, so training proves
nothing about the PDE between those points.

### Real losses on complex parameters

A complex parameter has two real coordinates. For a real loss `L`, the update direction is
`∂L/∂re + i ∂L/∂im`, which also covers conjugation and squared magnitude (neither is complex
analytic). `autograd.Complex.Objective shapes` describes such a loss on
`TensorPack (ComplexScalar α) shapes`. Write the objective polymorphically in the component type
so that it runs with dual numbers as well as ordinary scalars.

`autograd.Complex.grad objective state` returns the state-shaped gradient. Pass `(value := true)`
to also return the real loss. `autograd.Complex.jvp objective state direction` evaluates a chosen
direction in one pass. Both keep real and imaginary components throughout, without converting to
`Float`. An SGD update uses
`nn.sgdStep model (TorchLean.ComplexScalar.ofReal rate) state gradient`, and the model's
frozen-parameter flags apply here too.

The implementation takes two forward directional passes per complex parameter entry, so its cost
grows with the number of parameter entries. It suits small models and gradient checks. The loss
returned with `(value := true)` is the objective at the state (`autograd.Complex.grad_value`), and
the tangents are the objective's at dual numbers. They are its derivatives only when the
objective at `Dual α` computes the same function on the primals through scalar operations. This
is a requirement on the objective: one that branches on `Algebraic.detach?` or tests a seeded
value with `Algebraic.isZero` can differentiate a different function from the loss it returns.
Read data, sample dropout masks or validate the model once before the call, and let the objective
close over the results. Branch cuts and nonsmooth points follow the scalar implementation's
conventions. On the cut of the complex `sqrt`, a negative real part with a zero imaginary part, the
tangent is the derivative `dz / (2 √z)` of the side that the sign of the zero selects.

The component type needs `Storage`, `Context` and `InverseTrig`. `Float` and `Float32` take their
inverse trigonometric functions from the C library, and every configured binary format has an
`InverseTrig` instance (`configuredBinaryInverseTrig`, each function the real one rounded once).
The complex type over each of them has the full `Context`. Checkpoints don't need the angle
operations and store complex components of every width without changing their precision.

`scripts/lake.sh exe torchlean complex_regression` trains complex binary32 weights and bias
against a real squared-residual loss, then prints both components of a held-out prediction.
`--steps N` sets the step count (50 by default) and `--save-checkpoint PATH` saves the complete
state:

```bash
scripts/lake.sh exe torchlean complex_regression \
  --steps 50 --save-checkpoint /tmp/complex-regression.state
```

`Checkpoint.State.load (α := ComplexScalar Float32) (nn.Sequential.stateShapes model) path`
rejects a different component format or tensor layout. The supervised `Trainer` is a real-data
API, so the example threads the state through by hand.

## Correctness proofs

### First-order graph proofs

A run of an autograd transform computes values in its scalar type, usually floating point, and
proves nothing about real-analysis derivatives by itself. The semantic and runtime-correctness
proofs live under `TorchLean/NN`.

For exact-real graphs, `TypedGraph.jvpChecked_eq_fderiv` and `TypedGraph.vjpChecked_eq_fderiv`
connect successful checked execution to Mathlib's `fderiv` of the selected forward output: the
output tangent of `jvpChecked` is `Df(x) v`, and the input gradients of `vjpChecked` are
`Df(x)* seed`. Both require a proof graph (`Tape.Graph`) whose node data equal the executed
graph's (`same`), and derivative-correctness certificates (`Tape.GraphData.FDerivCorrectAt`) at
the input and the intermediate values it reaches. Passing runtime validation does not supply
those certificates.

`GraphData.FDerivCorrect` is the certificate of a graph at every input: the certificate of its
prefix paired with `NodeData.FDerivCorrect` of its last node, so a graph built node by node is
certified by certifying each node. `GraphData.FDerivCorrect.at` specializes it to one input.
`Graph.weakenMiddle` runs a graph over its inputs followed by more inputs that its nodes don't
read, and `GraphData.FDerivCorrect.weakenMiddle` carries its certificate there, so nodes appended
after it can read the added inputs. `GraphData.toTypedGraph` selects an output for the checked
runtime with the same node data, so `TypedGraph.vjpChecked_eq_fderiv` applies with `same := rfl`
and the composed backward pass needs no further proof. A primitive of your own needs its own local
derivative proof, and an arbitrary Lean function doesn't become a certified graph node by itself.
The [autograd deep dive](../TorchLeanExamples/DeepDives/AutogradTransforms.lean) shows this for a
custom squaring operation composed twice, on tensors of any shape.

For an operator of one scalar argument, `custom_op`
([`TorchLean/NN/CustomOp.lean`](../TorchLean/NN/CustomOp.lean)) takes that proof. After `where`,
`derivative x := ...` gives the derivative formula and `hasDerivAt := proof` proves it: the
command states `∀ x : ℝ, HasDerivAt (f (α := ℝ)) (f.derivative x) x` as `f.hasDerivAt`. From this
scalar fact `Tape.LawfulNode.elemwiseFDeriv` builds the certificate of the graph node
`Tape.LawfulNode.elemwise` of `f` and `f.derivative`. The command also declares `f.adjoint`, the
`Tape.AdjointOp` at `ℝ` whose tangent is `dx ↦ f.derivative x * dx`. Without `hasDerivAt`, the
tape uses the declared derivative and nothing checks it against the formula. The
[custom computations example](../home_page/examples/custom-computations/index.md) proves the
derivative of `cube` this way.

### The `autograd` tactic

`autograd` proves a derivative formula from Mathlib's rules. For example:

```lean
import TorchLean.NN.Tactic.Autograd

example (x : ℝ) : HasDerivAt (fun y : ℝ => Real.exp (y * y))
    (2 * x * Real.exp (x * x)) x := by
  autograd
```

`HasDerivAt f d x` says that `f` has derivative `d` at `x`. The tactic composes the derivative
rules, then checks that their result equals the derivative stated in the goal. Arithmetic rules
keep Mathlib's scalar generality, and supported complex functions use Mathlib's complex
derivatives. A complex derivative is not the gradient of a real loss on complex parameters.

For a named function of your own, prove its rule once and mark that theorem `@[autograd]`.
Registered rules can have hypotheses: for logarithms and reciprocals, for instance, the input must
be nonzero. The tactic fails if it cannot discharge those conditions. It does not invent a
derivative at a ReLU kink or turn a runtime implementation into a theorem.

`autograd?` shows the proof script it found. If a function is unsupported, unfold its definition
or supply a proved rule. Ordinary `apply`, `simp` and Mathlib lemmas work alongside the tactic, and
the goals are ordinary Lean terms, with no separate expression language.

For rewriting *inside* an expression, use `@[autograd simp]`. For example, a function built from
existing operations can expose its defining equation to `autograd` without adding it to ordinary
`simp`:

```lean
open FloatLib.Numerics (MathFunctions)

def weightedExp {α : Type} [Mul α] [MathFunctions α] (x : α) : α :=
  x * MathFunctions.exp x

@[autograd simp] theorem weightedExp_eq {α : Type} [Mul α] [MathFunctions α] (x : α) :
    weightedExp x = x * MathFunctions.exp x := rfl
```

Such a rule works inside higher-order scalar expressions, tensor maps and reductions. Unfolding does
not discharge domain conditions: an unfolded reciprocal keeps its nonzero condition.
`@[local autograd simp]` limits a registration to its section. The registered rewrites form the simp
set `autograd_simps`, and `simp only [autograd_simps]` applies them alone for inspection.

A primitive whose implementation should stay hidden can register its proved jet identities with
`@[autograd simp]` and its smoothness theorem with Mathlib's `@[fun_prop]`. As with the built-in
operations, simplifier matching may need both a plain scalar form and a composed-input form of
each rule. Orient jet rules from the mathematical jet to the runtime expression, and keep domain
conditions in the hypotheses. A first-derivative theorem alone does not certify an arbitrary
higher-order implementation.

The same tactic proves a tensor node's derivative certificate:

```lean
open TorchLean TorchLean.Tape

noncomputable example {Γ : List Shape} {s : Shape} (input : Idx Γ s) :
    NodeData.FDerivCorrect
      (LawfulNode.elemwise input (fun x => x * x) (fun x => 2 * x)).toNodeData () := by
  autograd
```

Here `Γ` lists the shapes of the saved tensors, `input` selects one of them and `s` is any tensor
shape. The certificate is about the node's data `toNodeData`, and the trailing `()` is the node's
environment, of type `Unit` for library nodes. `NodeData.FDerivCorrect` states that the node's
forward function has a Fréchet derivative at every point and that its implemented JVP applies
that derivative. The tactic covers every coordinate at once with the elementwise lifting theorem,
and it assembles registered node certificates into graph certificates. For a node built by
`Tape.LawfulNode.ofArm` from an operator arm, it applies the derivative certificate registered for
that operator with `op_cert`.

The [autograd deep dive](../TorchLeanExamples/DeepDives/AutogradTransforms.lean) composes this
operation twice and proves that the checked reverse pass returns the adjoint derivative. These are
first-order graph results over exact reals, and they do not identify floating-point execution with
real arithmetic.

### Backward passes

`op_deriv` proves that a backward pass is the adjoint of the derivative of its forward map. The
goal has the form of an operator certificate:

```lean
import TorchLean.NN.Tactic.OpDeriv

open TorchLean

example {s : Shape} (x δ : Tensor ℝ s) :
    DifferentiableAt ℝ (fun y : Tensor ℝ s => Tensor.map (fun a => Real.log (1 + Real.exp a)) y)
        x ∧
      δ * Tensor.map (fun a => Real.exp a / (1 + Real.exp a)) x =
        (fderiv ℝ (fun y : Tensor ℝ s => Tensor.map (fun a => Real.log (1 + Real.exp a)) y)
          x).adjoint δ := by
  op_deriv
```

The tactic works with `HasPullbackAt f D b x` from `TorchLean/NN/FDeriv/Pullback.lean`: `f` has
the derivative `D` at `x`, and `b` is its adjoint, `⟪D u, δ⟫ = ⟪u, b δ⟫`. Mathlib's `fun_prop`
builds `D` and `b` from the `@[fun_prop]` rules for composition, sums, products, quotients, the
components of an `L²` pair, entrywise maps and the certified operators. `op_deriv` then shows that
the stated backward pass is `b`. A continuous linear map gets its rule from `HasPullbackAt.clm` and
its transpose, and a continuous bilinear map from `HasPullbackAt.bilin` and its two transposes.
The scalar derivatives inside an entrywise map come from the Aesop rule set `OpDeriv`, which holds
Mathlib's `HasDerivAt` lemmas and the derivatives of the activations and pointwise operators of
the library, and then from the rule set `AutogradDeriv` of `autograd`. Side conditions, such as
the nonzero argument of the logarithm above, come from the hypotheses, `ne_of_gt`, `ne_of_lt` and
`positivity`, which also sees that a sum of squares such as `Tensor.sum (x * x)` is nonnegative.
The condition `a ≠ 0 ∨ 1 ≤ p` of a real power `a ^ p` comes from either side, with `norm_num` for
`1 ≤ p`. The rules of the library's functions are in the modules of their operators, so
`op_deriv` uses the rule of `Tensor.mean` only where `TorchLean.NN.Op.Reduce` is imported.

`fun_prop` matches the rules at reducible and instance transparency, so the rule of another
function with the same head fails at once, and neither function is unfolded. A definition with no
rule is unfolded only when it is given in brackets: `op_deriv [e₁, e₂]` also rewrites with the
lemmas or unfolds the definitions `e₁` and `e₂`, in the forward map as well as in the backward
pass, and a failing call names the definitions applied to the variable that have no rule. A `let`
introduced with `intro` is unfolded, including one whose value is an operator's table entry.
`@[op_deriv_simps]` registers a rewrite for every call, such as the real form of an operator's
table entry, and `@[aesop safe apply (rule_sets := [OpDeriv])]` registers a scalar derivative.

The tactic fails on a wrong backward pass, and on the square root, `relu` or `a ^ (1 / 2)`
without the hypothesis that no entry is zero. It also works on programs outside the operator table,
such as the backward pass of a dense layer. Most derivative certificates in `TorchLean/NN/Op` come
from the same rules, through `op_deriv` or `fun_prop`.

### Higher derivatives

Nested dual numbers attach a separate infinitesimal to each direction, and the coefficient
containing all of them is the mixed derivative `Dⁿf(x)[v₁, …, vₙ]`, with no factorial scaling.
`TorchLean.NN.Dual.Jet` proves this against Mathlib's `iteratedFDeriv`
(`Dual.Nested.tangent_jet`) and connects addition, multiplication, negation, constants, linear
input coordinates, subtraction, `exp`, `sin`, `cos`, sigmoid, `tanh`, `sinh` and `cosh` to the
runtime operations at every finite depth. `TorchLean.NN.Dual.Special` does the same for the
special functions of one argument (`jet_special_comp`), where the function is smooth.

Logarithms, square roots and reciprocals have local rules in `TorchLean.NN.Dual.Domain`, and the
quotient rule `jet_div` is in `TorchLean.NN.Dual.Jet`. They require only `ContDiffAt` (smoothness
near the point of evaluation), and the denominator, logarithm argument or square-root argument
must be nonzero at that point. The arithmetic and activation rules also accept local smoothness, so
these operations compose. On negative inputs the real-logarithm theorem follows Mathlib's
convention, while a native floating-point logarithm returns NaN there.

```lean
import TorchLean.NN.Tactic.Autograd

open TorchLean
open FloatLib.Numerics (MathFunctions)

example (n : Nat) (directions : Fin n → ℝ) (x : ℝ) (hx : x ≠ 0) :
    Dual.Nested.tangent (MathFunctions.log (Dual.Nested.seed directions x)) =
      iteratedFDeriv ℝ n Real.log x directions := by
  autograd
```

The proof uses the hypothesis `hx`: without it, `autograd` rejects this arbitrary-order logarithm
claim. The same rule works inside expressions such as `exp(log x)` and `log(a x) / b x`, given the
corresponding nonzero hypotheses.

Square roots compose in the same way. For a smoothed absolute value, the runtime expression
`sqrt(z * z + ε)` agrees with every order of Mathlib's `Real.sqrt (x * x + ε)` wherever
`x * x + ε ≠ 0`, which a positive `ε` guarantees. The exact-real rule also covers negative
square-root arguments: Mathlib and the exact-real runtime both return zero there, so all
positive-order derivatives vanish locally. A native floating-point square root returns NaN on a
negative input, and the rule assumes no smoothness at zero. Tensor maps and reductions reuse the
same rule.

This proves all orders of `exp(x*x)` at once:

```lean
open TorchLean
open FloatLib.Numerics (MathFunctions)

example (n : Nat) (directions : Fin n → ℝ) (x : ℝ) :
    Dual.Nested.tangent (MathFunctions.exp
      (Dual.Nested.seed directions x * Dual.Nested.seed directions x)) =
      iteratedFDeriv ℝ n (fun y : ℝ => Real.exp (y * y)) x directions := by
  autograd
```

The operation theorems need only `n` derivatives, and their input space can be any real normed
space. Directions may repeat and need not be coordinate vectors. The rules apply to ordinary Lean
functions, with no second expression language or polynomial-only evaluator.

Smooth activations compose in the same way. With
`MathFunctions.tanh (MathFunctions.sinh (z * z) - MathFunctions.cosh z)` in place of the expression
above, where `z` is the seeded input, the right side uses the corresponding real expression inside
`iteratedFDeriv`. The `tanh` rule reuses its first-derivative proof and proves that
`(1 - tanh(x) * tanh(x)) * dx` is correct at every level of dual nesting. It applies to tensor
coordinates and graph pullbacks as well as scalars, and it isn't tied to a particular network or
PDE.

The same rules lift to tensors of any shape:

```lean
open TorchLean
open FloatLib.Numerics (MathFunctions)

example {shape : Shape} (n : Nat) (directions : Fin n → Tensor ℝ shape)
    (x : Tensor ℝ shape) :
    Dual.Nested.tangentTensor
      (Tensor.map (fun y => MathFunctions.exp (y * y)) (Dual.Nested.seedTensor directions x)) =
      iteratedFDeriv ℝ n (fun y => Tensor.map (fun z => Real.exp (z * z)) y) x directions := by
  autograd
```

`Dual.Nested α n` is defined in `TorchLean/NN/Dual/Nested.lean` and works over any scalar context.
`autograd.Model.derivative` and `derivativeBackward` use the same tensor seeds and coefficient
extraction. The proof above is over exact reals: continuous-linear coordinate maps connect the
result to the Fréchet derivative in the tensor's Euclidean norm. Fixed coordinate reindexing is
supported too, including repeated reads, so input and output shapes need not agree.

Sums, dot products and matrix multiplication use the same higher-order rules. For example, the
squared norm reduces to a dot product, with both operands depending on the input:

```lean
example {shape : Shape} (n : Nat) (directions : Fin n → Tensor ℝ shape)
    (x : Tensor ℝ shape) :
    Dual.Nested.tangent (Tensor.dot (Dual.Nested.seedTensor directions x)
      (Dual.Nested.seedTensor directions x)) =
      iteratedFDeriv ℝ n (fun y => Tensor.dot y y) x directions := by
  autograd
```

For a custom reduction, use an ordinary `List.foldl`. The sum and product rules keep the order you
supply, allow repeated indices and empty lists, and differentiate the initial accumulator as well
as the entries. Products need no assumption that their factors are nonzero. `Dual.jet_foldl`
extends this to other smooth update rules with a proved pointwise jet law. The traversal must be
fixed while differentiating. These results do not justify an input-dependent sorting or selection
step, and they do not equate different floating-point reduction orders.

Local domain conditions also work for tensor-valued outputs and their reductions. For example,
the sum of elementwise logarithms needs each input entry to be nonzero at the evaluation point:

```lean
example {shape : TorchLean.Shape} (n : Nat) (directions : Fin n → Tensor ℝ shape)
    (x : Tensor ℝ shape) (hx : ∀ i, x i ≠ 0) :
    Dual.Nested.tangent
      (Tensor.sum (Tensor.map MathFunctions.log (Dual.Nested.seedTensor directions x))) =
      iteratedFDeriv ℝ n (fun y => Tensor.sum (Tensor.map Real.log y)) x directions := by
  autograd
```

This example proves the iterated derivative of the whole tensor function, which is more than
separate derivatives of its entries. The same local rules cover binary elementwise maps, dot
products, matrix products and fixed coordinate selections. A selection needs domain conditions
only for the coordinates it reads. For `List.foldl`, membership in the supplied order is available
while proving the update, so unvisited entries need no nonzero assumption.

The tactic carries proved tensor equalities through surrounding calculations with Mathlib's
congruence rules, so sums and dot products can share the same scalar operation proofs. These
examples certify the tensor arithmetic. Recorded-graph execution needs the graph certificates
described next.

`TorchLean.NN.Tape.Lowering.HigherOrder` extends the result to recorded graphs. Each node must
preserve the input derivatives, and `autograd` can discharge that obligation for supported
elementwise operations. The graph theorem propagates the result through all saved intermediates
and identifies any selected output with `iteratedFDeriv`. It works on the executable `GraphData`,
so there is no second graph representation. Fixed model state can be combined with a seeded input
tensor.

The deep dive also records `square` followed by `exp` with the runtime's graph builder. It proves
that recording succeeds and that executing the resulting nested-dual graph gives the iterated
derivative of its real execution, for every shape and finite order. The example therefore checks
the recorder as well as the tensor arithmetic.

`TorchLean.NN.Tape.Lowering.HigherOrderReverse` covers reverse accumulation. It tracks saved
activations, sparse input gradients and contributions added at shared inputs, and the output seed
can itself depend on the input. `autograd` assembles these laws for addition, multiplication and
exponential pullbacks from the same scalar jet rules.

A reverse pass over nested duals has two distinct obligations: each pullback must be the correct
first derivative, and its nested-dual implementation must preserve higher derivatives.
`TorchLean.NN.TypedGraph.WithData.HigherOrder` combines both certificates and proves that
extracting the reverse result gives Mathlib's iterated derivative of the adjoint Fréchet
derivative. A backward routine that is equally wrong over reals and over dual numbers can preserve
jets while failing the first-order obligation. The same module proves `TypedGraph.tangent_vjp`
for the runtime's `vjp` method, assuming that the real and nested runs record the same node shapes
and select the same output.

`TypedGraph.tangent_vjpChecked_eq_fderiv` extends the result to successful checked execution,
including tape lowering and typed gradient recovery. The bookkeeping proof preserves addition
order and requires no semiring laws from the scalar backend.

Training on derivatives also needs the fact that differentiating the reverse pass gives the
reverse pass of the derivative. `FDeriv.Interchange` proves this for every finite order under
`ContDiff ℝ (n + 1) f`, from Mathlib's symmetry of second derivatives and induction, without
requiring analyticity. For real Hilbert spaces:

```lean
example {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F]
    [InnerProductSpace ℝ E] [InnerProductSpace ℝ F] [CompleteSpace E] [CompleteSpace F]
    {n : Nat} (f : E → F) (hf : ContDiff ℝ (n + 1) f)
    (x : E) (directions : Fin n → E) (seed : F) :
    iteratedFDeriv ℝ n (fun y => (fderiv ℝ f y).adjoint seed) x directions =
      (fderiv ℝ (fun y => iteratedFDeriv ℝ n f y directions) x).adjoint seed := by
  autograd
```

Here `seed` is the output cotangent, which selects the linear combination of outputs to
differentiate. The directions and seed stay fixed while the input varies. A varying seed would add
terms, so the tactic rejects that substitution. The interchange theorem without adjoints also
holds over complex normed spaces. The adjoint theorem is stated over reals. It covers a real loss
on a complex space viewed as a real space, and the loss need not be complex-analytic.

`TypedGraph.tangent_vjpChecked_iteratedFDeriv` connects this identity to a successful checked
nested reverse execution. Its directions can involve any context entries, including parameters,
and its conclusion is stated for the selected native tensor gradient. The first-order
certificate, the higher-order jet laws, smoothness and successful execution are all hypotheses.

For the public forward transform, `TorchLean.autograd.Model.derivative_eq` in
`TorchLean.NN.Autograd.Model.Reverse` connects the actual IO call to `iteratedFDeriv`, given
successful lowering and the graph's jet certificate: the call throws the first failed node check
of `TypedGraph.lowerToTapeChecked` and otherwise returns the derivative. It accounts for fixed
state and the whole direction list.

`TorchLean.autograd.Model.derivativeBackward_eq_adjoint_iteratedFDeriv`, in the same module, covers
the public reverse transform. It proves the complete IO return value, including validation, graph
execution, nested coefficient extraction and the separation into state and input gradients. The
directions have zero parameter components, but the final adjoint differentiates with respect to the
parameters too, which is what lets a coordinate derivative contribute to a PINN training gradient.
The seed correspondence is proved for arbitrary state and input shapes, so the caller doesn't supply
it as an assumption. `autograd` can apply the theorem when the lowering result, checked execution,
smoothness and graph certificates are available.

Arbitrary model recording and the higher derivatives of general batched contractions are not
certified automatically. `op_deriv` proves the first-order pullbacks of these contractions with the
rule `HasPullbackAt.contract` of `TorchLean/NN/Op/Matmul.lean`. Other runtime operations, such as
variable-exponent powers, have no higher-order rules, and these results do not cover floating-point
rounding.

The deep dive's `squareModel_derivative` proves a complete public `autograd.Model.derivative` call
for every shape and order, with no assumed lowering result. Its proof covers model validation and
graph recording before using `autograd` for the tensor arithmetic. The recording proof keeps the
scalar backend abstract, and the derivative statement specializes to exact reals.

### Sequential composition

`TorchLean.NN.Sequential.Composition` provides execution equations for ordinary sequential
models. `nn.Sequential.forwardState_comp` preserves state layout and the order of forward calls
and buffer updates in both training and evaluation mode, for any lawful execution monad. It does
not assume that numerical operations are associative or that effects commute. These equations let
model proofs reason about layers before specializing to the graph recorder or eager backend.

## Convergence

`converges` proves convergence of contractive fixed-point iterations and gradient descent from
proved bounds. It can prove a limit or a supported finite-iteration error bound. For example:

```lean
import TorchLean.NN.Tactic.Converges

open Filter TorchLean.optim.GD
open scoped Topology

example {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η μ : ℝ) {L : NNReal} (g : E → E)
    (hmono : StrongMonotone μ g) (hlip : LipschitzWith L g)
    (x xStar : E) (hroot : g xStar = 0)
    (hμ : 0 ≤ μ) (hμL : μ ≤ (L : ℝ)) (hη : 0 < η)
    (hstep : η * (L : ℝ) ^ 2 < 2 * μ) :
    Tendsto (fun n => (step η g)^[n] x) atTop (𝓝 xStar) := by
  converges
```

Here `g` is an operator on any real inner product space. Strong monotonicity and a Lipschitz
bound control how a step changes the distance to the root, and the step-size condition makes that
distance shrink. The tactic applies the geometric error bound, then
`TorchLean.optim.GD.tendsto_iterate_of_contractionFactor_lt_one` turns the bound into convergence.
Because the root is supplied, the result needs no completeness assumption and no proof that a
minimizer exists.

For a contractive map on a complete metric space, the limit comes from Mathlib's fixed-point
theorem, and the tactic also supports its a priori and a posteriori error bounds. Use
`converges?` to get the proof script, and `@[converges]` to register another proved rule.
Missing regularity or step-size hypotheses make the tactic fail. It does not infer strong
convexity from a neural-network definition or prove convergence of arbitrary SGD, Adam or
training runs.

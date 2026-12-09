import Verso
import VersoManual
import VersoBlueprint
import TorchLean.Tensor.Context
import TorchLean.Tensor.Algebra
import TorchLean.Tensor.Euclidean
import TorchLean.NN.Models.Classifier
import TorchLeanExamples.DeepDives.Sequential.MLP
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import TorchLean.NN.IR.OpGraph
import TorchLean.NN.Session.Random
import TorchLean.Tensor.Op.Pointwise.Real

open Verso.Genre
open Verso.Genre.Manual
open Informal

/-! Theorem index: shape-indexed tensors, sequential models and the graph IR. -/

#doc (Manual) "Tensors and Graphs" =>

This part covers the scalar contexts, the tensor type `Tensor α s`, the registered operators, the
sequential model syntax and the operator-graph IR. Shapes appear in the types of tensors and of
operator ports, so most shape agreement is checked during elaboration. The theorems state what
the types alone don't give: reshaping laws, the Euclidean structure on real tensors, adjointness of
the linear contraction, agreement of sequential models with their specifications, and shape
soundness of IR execution.

:::group "tensor_foundations"
Scalar operations, tensor shapes, and the algebra used by model specifications.
:::

:::definition "scalar_context" (parent := "tensor_foundations") (lean := "TorchLean.Context")
`Context α` collects the arithmetic, order, constants, natural-number casts, and transcendental
operations needed by scalar-polymorphic model code. It carries no laws.
:::

:::definition "lawful_context" (parent := "tensor_foundations") (lean := "TorchLean.LawfulContext")
`LawfulContext α` records, for a scalar type that also carries a Mathlib linearly ordered field
structure, that the {uses "scalar_context"}[`Context` dictionary] computes the same addition,
multiplication, subtraction, division, negation, order, maximum, minimum, absolute value, and
natural and rational casts as the field. It also identifies Boolean equality with equality and
requires a positive default epsilon. We prove the instance for `ℝ`. Transcendental constants and
the total power operation stay unconstrained.

Executable scalar types can therefore provide the operations without claiming field laws that
rounded arithmetic doesn't satisfy. A theorem with a `LawfulContext` hypothesis can transfer the
listed operations to Mathlib's field structure, but it must state any hypotheses about logarithms,
exponentials or powers itself.
:::

:::definition "shape_indexed_tensors" (parent := "tensor_foundations") (lean := "TorchLean.Tensor")
`TorchLean.Shape` is `List Nat` (dimensions outermost first), and it indexes `TorchLean.Tensor α s`,
so tensor dimensions are part of the type. A tensor is one row-major buffer together with the field
`size_eq`, which states that the buffer's length equals the shape's element count. `Storage α`
selects packed `FloatArray` storage for `Float`, `ByteArray` for `UInt8`, and ordinary arrays for
other scalars. The first two store unboxed entries; a general array may hold boxed values. Proofs
read the buffer through coordinate lookup, and the storage invariant says nothing about the
correctness of native C or CUDA implementations.
:::

:::definition "shape_well_formedness" (parent := "tensor_foundations") (lean := "TorchLean.Shape.Positive")
`Shape.Positive s` holds when every dimension of `s` is positive.

The empty shape satisfies it (it has one scalar coordinate), and a shape with a zero axis, which
has no elements, does not. Positivity is the usual hypothesis for a mean or a normalization
denominator.
:::

:::definition "broadcast_compatibility" (parent := "tensor_foundations") (lean := "TorchLean.Shape.CanBroadcastTo")
`CanBroadcastTo s₁ s₂` records when values with shape `s₁` can be expanded to shape `s₂`.
:::

:::theorem "well_formed_shape_has_elements" (parent := "tensor_foundations") (lean := "TorchLean.Shape.size_pos_of_positive")
`Shape.size_pos_of_positive`: if `s.Positive`, that is, if `s` is a
{uses "shape_well_formedness"}[well-formed shape], then $`0 < \mathtt{Shape.size}\ s`.
:::

:::proof "well_formed_shape_has_elements"
Induction over the {uses "shape_well_formedness"}[list of dimensions]; the size of `n :: s` is
$`n \cdot \mathtt{Shape.size}\ s`, a product of positive factors.
:::

:::theorem "flatten_round_trip" (parent := "tensor_foundations") (lean := "TorchLean.Tensor.reshape_reshape_self")
`Tensor.reshape_reshape_self`: for a {uses "shape_indexed_tensors"}[tensor] `x : Tensor α s` and a
shape `t` with `s.size = t.size`, reshaping `x` to `t` and then back to `s` returns `x`. Flattening
is the case `t = [s.size]`.
:::

:::proof "flatten_round_trip"
Two reshapes compose to one (`Tensor.reshape_reshape`), and reshaping to the original shape is the
identity (`Tensor.reshape_rfl`). Both laws hold by `rfl`, because `Tensor.reshape` keeps the buffer
and changes only the shape index.
:::

:::definition "tensor_euclidean_structure" (parent := "tensor_foundations") (lean := "TorchLean.Tensor.toEuclidean")
`toEuclidean s` is a linear equivalence between `Tensor ℝ s` and `EuclideanSpace ℝ (Shape.Coord s)`,
the Euclidean space indexed by the coordinates of `s`. The `NormedAddCommGroup` and
`InnerProductSpace ℝ` instances on real {uses "shape_indexed_tensors"}[tensors] are induced along
it, so a real tensor is a finite-dimensional inner-product space without a second representation.

Each tensor entry is the corresponding coordinate of the Euclidean vector (`toEuclidean_apply`), and
the inverse rebuilds the entries from the coordinates. The induced norm is therefore a norm on the
values that tensor operations compute, and analytic statements use Mathlib's normed-space API
directly.
:::

:::theorem "tensor_inner_product_formula" (parent := "tensor_foundations") (lean := "TorchLean.Tensor.inner_eq_sum")
`Tensor.inner_eq_sum`: under the {uses "tensor_euclidean_structure"}[induced structure], for real
tensors `x y : Tensor ℝ s`,

$$`\langle x, y\rangle = \sum_{i} x_i\, y_i,`

the sum over all coordinates `i` of `s`. The pullback lemmas of `TorchLean.NN.FDeriv` compute
inner products through this formula.
:::

:::proof "tensor_inner_product_formula"
The inner product is the Euclidean one transported along
{uses "tensor_euclidean_structure"}[`toEuclidean`] (`inner_eq_inner_toEuclidean`), and
`PiLp.inner_apply` expands it as a coordinate sum.
:::

:::theorem "tensor_linear_adjointness" (parent := "tensor_foundations") (lean := "TorchLean.Tensor.dot_contract_matvec")
`Tensor.dot_contract_matvec`: over a commutative semiring, for
{uses "shape_indexed_tensors"}[typed tensors] `W : Tensor α [m, n]`, `dLdy : Tensor α [m]` and
`dx : Tensor α [n]`,

$$`\langle dLdy,\ W\,dx\rangle = \langle dLdy^{\top} W,\ dx\rangle,`

where the left contraction is the matrix-vector product and the right one the vector-matrix
product. This is the identity behind the input cotangent of the linear layer.
:::

:::proof "tensor_linear_adjointness"
We expand {uses "shape_indexed_tensors"}[the typed tensor operations] into finite double sums and
exchange the order of summation.

The semiring laws justify rearranging exact sums. The identity says nothing about rounded
reductions, whose result depends on the summation order.
:::

:::definition "registered_operators" (parent := "tensor_foundations") (lean := "TorchLean.Op")
`TorchLean.Op ins outs` names one registered operator together with its attributes, indexed by the
lists of its input and output ports. A port is an element sort and a shape: a tensor of the scalar,
a frozen or detached tensor of the scalar, a tensor of indices, a tensor of Booleans, or a tensor
of integer words.
:::

:::definition "registered_operator_rule" (parent := "tensor_foundations") (lean := "TorchLean.Op.rule?")
`Op.rule?` gives each {uses "registered_operators"}[registered operator] its rule at a scalar type
with a {uses "scalar_context"}[scalar context]: the forward map on
{uses "shape_indexed_tensors"}[typed tensors], the dense pullback, and the node a recorder
prepares from the runtime flags of its inputs. An operator whose scalar lacks a capability it
needs has no rule at that scalar.
:::

:::group "graph_representations"
Typed architecture descriptions and the shared runtime graph.
:::

:::definition "sequential_syntax" (parent := "graph_representations") (lean := "TorchLean.nn.Sequential")
A sequential model records its input shape and output shape in its type, and the ordered shapes of
its parameters and buffers as `stateShapes`. Models are built from the identity and from a layer
followed by a model, and each layer carries one forward program over the operation interface.
:::

:::definition "sequential_pure_semantics" (parent := "graph_representations") (lean := "TorchLean.nn.Sequential.functionalCall")
`functionalCall` checks {uses "sequential_syntax"}[a sequential model] and runs its forward program
under the pure interpreter, in a given mode (evaluation by default), on
{uses "shape_indexed_tensors"}[typed parameter and input tensors] passed as arguments, using
{uses "scalar_context"}[scalar-polymorphic operations]. A model that fails its checks returns their
error. For a model that passes, the forward runs under the checked pure interpreter, which fails at
an operator with no rule and at an argument outside an operator's domain. Where every operation
succeeds, the result is the model's meaning `forwardState` under the total pure interpreter, which
returns zeros where an operator has no rule.
:::

:::definition "sequential_runtime_translation" (parent := "graph_representations") (lean := "TorchLean.nn.Sequential.forward")
For {uses "sequential_syntax"}[a sequential model], the forward program is an execution-polymorphic
TorchLean program over {uses "scalar_context"}[the same scalar operations]. Eager execution runs
it, and `nn.Sequential.lowerToTypedGraph` records it as a typed graph.

A value used twice inside a layer is bound once in its program and read by later operations, so
the model syntax needs no separate sharing construct. Typed graphs and the IR below keep explicit
references between nodes.
:::

:::definition "sequential_mlp_model" (parent := "graph_representations") (lean := "TorchLean.MLP.sequential")
`MLP.sequential inDim hidDim outDim activation` is the {uses "sequential_syntax"}[sequential] MLP
made of a linear layer `inDim → hidDim` (weight seed `0`), the activation (ReLU by default) and a
linear layer `hidDim → outDim` (weight seed `1`). Its state shapes fix the order and shapes of both
weights and biases.
:::

:::theorem "sequential_mlp_spec_alignment" (parent := "graph_representations") (lean := "TorchLean.MLP.forwardState_sequential")
`MLP.forwardState_sequential`: at every scalar with `Storage` and `Context`, for every activation
kind `act`, linear layers `l1 : Linear α inDim hidDim` and `l2 : Linear α hidDim outDim`, and input
`x`, the meaning of the {uses "sequential_mlp_model"}[sequential MLP] in evaluation mode on the
state `W₁, b₁, W₂, b₂` of `l1` and `l2` is

$$`\mathtt{Linear.forward}\ l_2\ (\mathit{act}\ (\mathtt{Linear.forward}\ l_1\ x)).`

At ReLU this is the hand-written two-layer MLP specification.

Both sides receive the same parameter tensors and input, so the theorem identifies two
descriptions of one forward computation. It says nothing about training. Initialization is the
separate theorem below.
:::

:::proof "sequential_mlp_spec_alignment"
Under {uses "sequential_pure_semantics"}[the pure interpretation] the linear operator's rule is the
linear specification and an activation operator's rule is `Activation.Kind.apply` of its kind, so
the meaning of {uses "sequential_mlp_model"}[the MLP] unfolds to the two linear layers with the
activation between them (`Activation.Kind.forward_id`).
:::

:::theorem "sequential_mlp_initialization_alignment" (parent := "graph_representations") (lean := "TorchLeanExamples.DeepDives.Sequential.MLP.initState_mlp")
`initState_mlp`: for all dimensions, the initial state of the
{uses "sequential_mlp_model"}[sequential MLP] at ReLU is the initial state of the linear layer
`inDim → hidDim` with weight seed `0` followed by that of the linear layer `hidDim → outDim` with
weight seed `1`.
:::

:::proof "sequential_mlp_initialization_alignment"
By `rfl`: a composed model's initial state appends its layers' initial states in order, and the
activation layer has none. Both linear layers use the default `Linear.Config`, whose bias scheme is
`.zeros`.
:::

:::theorem "sequential_classifier_alignment" (parent := "graph_representations") (lean := "TorchLean.nn.Sequential.forwardState_classifier")
`nn.Sequential.forwardState_classifier`: at every scalar with `Storage` and `Context`, for every
{uses "sequential_syntax"}[sequential feature model] `features : nn.Sequential σ φ`, feature state,
head `head : Linear α φ.size outputSize` and input `x`, the classifier built on `features`, run in
evaluation mode on the feature state followed by the head's weight and bias, returns
`Linear.forward head` applied to the feature output reshaped to a vector.
:::

:::proof "sequential_classifier_alignment"
Evaluation of a composed model is evaluation of its parts in sequence
(`TorchLean.nn.Sequential.forwardState_comp`). The head is a reshape followed by one affine layer,
and under {uses "sequential_pure_semantics"}[the pure interpretation] it is the batched linear
specification at every leading shape (`TorchLean.nn.Sequential.forwardState_classifierHead`), here
at the empty one.
:::

:::definition "ir_shape_validation" (parent := "graph_representations") (lean := "TorchLean.Port.isCompatibleWithSource")
A port is an element sort and a shape, and each registered operator is typed by its input and
output ports, so a graph of registered operators stores no output shape to infer. Shape validation
compares ports: an output can feed an input at the same port, and an output of the model's scalar
can feed an input of the same shape that holds it without a gradient (frozen or detached).
:::

:::definition "ir_structural_predicate" (parent := "graph_representations") (lean := "TorchLean.IR.Graph.WellFormed")
`Graph.WellFormed g` holds when every operator node has one reference per input port (in port
order), each naming an existing output of an earlier node at a port its input
{uses "ir_shape_validation"}[accepts], every operator node passes its operator's check, and every
graph output names an existing output. Graph inputs and constants are always well formed.
:::

:::definition "ir_structural_validation" (parent := "graph_representations") (lean := "TorchLean.IR.Graph.check")
`Graph.check` tests the conditions of the {bpref "ir_structural_predicate"}[structural predicate]
node by node and returns the first failure as an error message.
`TorchLean.IR.Graph.check_ok_iff` proves `g.check = .ok () ↔ g.WellFormed`.
:::

:::definition "ir_denotation" (parent := "graph_representations") (lean := "TorchLean.IR.Graph.run")
`Graph.run` evaluates the nodes in order into a table of each node's outputs at their ports
({uses "shape_indexed_tensors"}[shape-tagged tensor values]). A graph input or a constant from the
supplied payload is read at its port, and an operator is applied to the outputs its references
name, using {uses "scalar_context"}[scalar-polymorphic operations]. The first error stops the run.
:::

:::theorem "ir_shape_soundness" (parent := "graph_representations") (lean := "TorchLean.IR.Graph.run_ports")
`IR.Graph.run_ports`: if {uses "ir_denotation"}[a run] succeeds,
`g.run payload inputs = .ok values`, and node `j` is `n` with table entry `values[j]? = some vs`,
then `vs.map Sigma.fst = n.outs`:
every value in entry `j` has the element sort and shape that node `j` declares. No prior call of
`Graph.check` is needed, because an operator's output ports are part of its type and reading a
graph input or a constant at a port fails unless the value has that port's shape.

The theorem is about successful runs. It doesn't say that a run succeeds for every payload or
input.
:::

:::proof "ir_shape_soundness"
Each node's evaluation returns values at the ports the node declares
(`TorchLean.IR.Node.eval_ports`), and induction over the nodes follows the run as it appends them.
:::

:::theorem "ir_denotation_shape" (parent := "graph_representations") (lean := "TorchLean.IR.Graph.run_size")
`IR.Graph.run_size`: if {uses "ir_denotation"}[a run] succeeds,
`g.run payload inputs = .ok values`, then `values.size = g.nodes.size`.
:::

:::definition "operator_graph" (parent := "graph_representations") (lean := "TorchLean.IR.Graph")
A node of an operator graph is a graph input at a port, a constant of the payload at a port, or a
{uses "registered_operators"}[registered operator] with one reference per input port. A reference
names a node and one of its outputs, so an operator with several outputs is one node, and index,
Boolean and integer values flow between nodes at their ports.
:::

import Verso
import VersoManual
import VersoBlueprint
import TorchLean.NN.Tape.AdjointOp
import TorchLean.NN.Tape.Graph
import TorchLean.NN.Tape.LawfulNode
import TorchLean.NN.Tape.RealGraph.FDeriv
import TorchLean.NN.Tape.Lowering.BackwardGraph
import TorchLean.NN.Tape.Lowering.FDeriv
import TorchLean.NN.Tape.Lowering.BackwardDenseGraph
import TorchLean.NN.Op.Certificates
import TorchLean.NN.Op.Softmax
import TorchLean.NN.Softmax.Correctness
import TorchLean.NN.Attention.HardMask
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax.FDeriv
import TorchLean.NN.Norm.LayerNorm
import TorchLean.NN.Norm.LayerNorm.Adjoint
import TorchLean.NN.Norm.BatchNorm.FDeriv
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.Verify.Certificate.CROWNNode
import TorchLean.Verify.CROWN.Op.Alpha
import TorchLean.Verify.CROWN.Op.BackwardRun
import TorchLean.Verify.CROWN.Op.ExecCert
import TorchLean.Verify.Lyapunov
import TorchLean.NN.Optimizer.GD.Convergence
import TorchLean.NN.LearningTheory.DifferentialPrivacy
import TorchLean.Verify.UniversalApproximation.Rounded
import TorchLean.Verify.UniversalApproximation.Binary
import TorchLean.Verify.UniversalApproximation.BinaryMLP.Error
import TorchLean.Verify.ODE
import TorchLean.Verify.Camera

open Verso.Genre
open Verso.Genre.Manual
open Informal

/-! Theorem index: the proofs from local algebra to the executable checkers. -/

#doc (Manual) "Verification" =>

This part collects the correctness theorems: reverse-mode differentiation, from local adjoint laws
to the executed tape; interval and linear bound propagation (IBP, CROWN and α-CROWN) on graphs of
registered operators; identities between specification kernels and their analytic forms; and a
selection of mathematical results with their assumptions. Where a checker's acceptance theorem
still needs a bridge to the intended graph, the entry states exactly what acceptance establishes.

For gradients, the local pairing law relates a node's JVP to its VJP, and graph induction extends
the law to whole graphs, including inputs shared by several nodes. The hypotheses of each theorem
give its scope: a premise such as `TopologicallySorted G` is a condition on the graph, an
enclosure premise on the seed boxes says where the conclusion applies, and a theorem about
successful runs says nothing about runs that fail.

:::group "autograd_correctness"
Algebraic, executable, and analytic accounts of reverse-mode differentiation.
:::

:::definition "autograd_local_adjoint_contract" (parent := "autograd_correctness") (lean := "TorchLean.Tape.LawfulNode")
Each node in an algebraic proof graph carries forward, JVP, and VJP functions together with the
local dot-product identity

$$`\langle \mathrm{jvp}(x, dx),\ \delta\rangle = \langle dx,\ \mathrm{vjp}(x, \delta)\rangle`

for every input tangent $`dx` and output cotangent $`\delta`. Because the identity holds for every
tangent and cotangent, later proofs can use the node in any surrounding graph.
:::

:::definition "algebraic_autograd_graph_data" (parent := "autograd_correctness") (lean := "TorchLean.Tape.GraphData")
`GraphData α Δ Γ ss` stores a typed sequence of executable forward, JVP, and VJP node operations
without local correctness proofs.

The parameter `Γ` lists the differentiable input shapes, and `Δ` holds auxiliary data that is kept
fixed. A trainable weight must belong to `Γ` for its cotangent to be returned. Storing it only in
`Δ` changes the differentiation problem even when forward evaluation computes the same numbers.
:::

:::definition "algebraic_autograd_graph" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph")
A proof-carrying algebraic graph is a typed sequence of
{uses "autograd_local_adjoint_contract"}[locally correct nodes]. Its output-shape list records each
intermediate added to the graph.
:::

:::definition "autograd_operation_adjoint_contract" (parent := "autograd_correctness") (lean := "TorchLean.Tape.AdjointOp")
`Tape.AdjointOp` packages a unary tensor operation, its JVP, and the local inner-product identity
relating that JVP to the operation's VJP.
:::

:::definition "autograd_operation_node_adapter" (parent := "autograd_correctness") (lean := "TorchLean.Tape.LawfulNode.ofAdjointOp")
The unary-operation adapter places an {uses "autograd_operation_adjoint_contract"}[`Tape.AdjointOp`]
value at a typed input index and produces {uses "autograd_local_adjoint_contract"}[a proof-carrying
graph node].
:::

:::theorem "autograd_algebra_adjoint" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.jvpCtx_backpropCtx_adjoint")
`Tape.Graph.jvpCtx_backpropCtx_adjoint`: for an {uses "algebraic_autograd_graph"}[algebraic graph]
`g` over a commutative semiring, for every input `x`, tangent `dx`, environment `d` and seed,

$$`\mathtt{dotList}(\mathtt{jvpCtx}\ x\ dx\ d,\ \mathit{seed})
  = \mathtt{dotList}(dx,\ \mathtt{backpropCtx}\ x\ d\ \mathit{seed}).`

Reverse accumulation is the adjoint of the graph JVP. The semiring laws are used only to rearrange
finite sums and products; no limits or topology enter. The theorem relates the supplied JVP and
VJP implementations to each other. The analytic theorem below also identifies the JVP with the
derivative of the forward map.
:::

:::proof "autograd_algebra_adjoint"
Graph induction expands the JVP and VJP at each node and closes the inductive step with
{uses "autograd_local_adjoint_contract"}[that node's local adjoint law]. The underlying
`GraphData.jvpCtx_backpropCtx_adjoint` needs the local laws only at the contexts that reach each
node.
:::

:::definition "linear_layer_adjoint_contract" (parent := "autograd_correctness") (lean := "TorchLean.Tape.AdjointOp.linear")
The linear operation satisfies {uses "autograd_operation_adjoint_contract"}[the unary operation
contract] over any commutative semiring. Its correctness field applies
{uses "tensor_linear_adjointness"}[matrix-vector adjointness] and commutativity of the tensor dot
product.
:::

:::theorem "autograd_real_tape_inner_product" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.jvpVec_backpropVec_adjoint")
`Tape.Graph.jvpVec_backpropVec_adjoint`: for an {uses "algebraic_autograd_graph"}[algebraic graph]
over `ℝ` and an environment `d`, for every vectorized input `xV`, tangent `dxV` and seed `seedV`,

$$`\langle \mathtt{jvpVec}\ d\ xV\ dxV,\ seedV\rangle
  = \langle dxV,\ \mathtt{backpropVec}\ d\ xV\ seedV\rangle`

in the Euclidean inner product.
:::

:::proof "autograd_real_tape_inner_product"
`TensorPack.toVec` is a bijection that carries the tensor-list pairing to the Euclidean inner
product, so the statement is {uses "autograd_algebra_adjoint"}[the algebraic adjointness theorem]
at `ℝ`.
:::

:::theorem "autograd_real_graph_adjoint" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.backpropVec_eq_fderiv")
`Tape.Graph.backpropVec_eq_fderiv`: for an {uses "algebraic_autograd_graph"}[algebraic graph] over
`ℝ`, an environment `d` and a point `xV` at which every node has its derivative at the value that
reaches it (`GraphData.FDerivCorrectAt`), reverse accumulation is the adjoint Fréchet derivative:
`backpropVec d xV seedV = (fderiv ℝ (evalVec d) xV).adjoint seedV` for every seed.
:::

:::proof "autograd_real_graph_adjoint"
{uses "autograd_real_tape_inner_product"}[The inner-product identity over `ℝ`] relates
`backpropVec` to the graph JVP. The differentiability hypotheses identify the graph JVP with the
Fréchet derivative, and the adjoint is characterized by its inner products.
:::

:::theorem "autograd_lowered_tape_fderiv" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.backwardDenseFrom_eq_fderiv")
`Tape.Graph.backwardDenseFrom_eq_fderiv`: for a real algebraic graph, inputs `x`, environment `d0`
and seed, under `GraphData.FDerivCorrectAt` at `x`, two things hold. Dense backward on the lowered
tape returns the full reverse context `backpropAllCtx x d0 seed`, and the input block of that
context is the adjoint Fréchet derivative of graph evaluation at `x` applied to the seed.
:::

:::proof "autograd_lowered_tape_fderiv"
{uses "typed_graph_backward_agreement"}[The tape-lowering theorem] gives the full cotangent
context. Its input block is the inputs-only reverse pass, and
{uses "autograd_real_graph_adjoint"}[the analytic graph theorem] for the same graph and environment
identifies that value with the adjoint Fréchet derivative.
:::

:::theorem "lowered_tape_zero_preserving" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.zeroPreserving_toTape")
`Tape.Graph.zeroPreserving_toTape`: over a commutative semiring, the
{uses "runtime_autograd_tape"}[tape] obtained by lowering an
{uses "algebraic_autograd_graph"}[algebraic graph] at any inputs and environment is
`ZeroPreserving`: each lowered node's backward closure sends a zero cotangent to zero contributions
of its parents' shapes.

Over a scalar whose zero is an additive identity, this is a sufficient condition for the executed
sweep `backwardDenseAll` to agree with the proved sweep `backwardDenseFrom`. IEEE floating point is
not such a scalar, since $`(+0) + (-0) = +0` under round-to-nearest (IEEE 754-2019 6.3).
:::

:::proof "lowered_tape_zero_preserving"
A node's {uses "autograd_local_adjoint_contract"}[adjoint law] gives
`dot (jvp x dx d) δ = dotList dx (vjp x d δ)`. With `δ = 0` the left side vanishes for every `dx`,
and nondegeneracy of the tensor pairing over a commutative semiring forces `vjp x d 0 = 0`
(`Tape.LawfulNode.vjp_full_zero`). Leaves emit no contributions.
:::

:::theorem "autograd_executed_backward_link" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.backwardDenseAll_toTape")
`Tape.Graph.backwardDenseAll_toTape`: for an {uses "algebraic_autograd_graph"}[algebraic graph] over
a commutative semiring, inputs `x`, environment `d0`, a typed output index `output` and a seed
tensor of that output's shape, the executed dense sweep `Tape.backwardDenseAll` on the lowered
{uses "runtime_autograd_tape"}[tape] returns
`.ok (erase (backpropAllCtx x d0 (TensorPack.single output seed)))`: graph backpropagation of the
one-hot seed context, converted to the tape's shape-erased array. The eager runtime runs the same
sweep on its session tape, not on a lowered tape, so this theorem does not describe that run.
:::

:::proof "autograd_executed_backward_link"
{uses "lowered_tape_zero_preserving"}[Zero preservation] lets the executed sweep, which skips
unreached nodes, be rewritten as the proved sweep started from the one-hot seed array, and
{uses "typed_graph_backward_agreement"}[the proved-sweep theorem] identifies that sweep with graph
backpropagation.

A one-hot seed context is zero at every graph value except the selected output, where the seed is
an arbitrary tensor. This covers a single output coordinate as well as a weighted combination.
When several later nodes use the same parent, their contributions accumulate at the same parent
entry.
:::

:::theorem "autograd_executed_backward_fderiv" (parent := "autograd_correctness") (lean := "TorchLean.Tape.Graph.backwardDenseAll_eq_fderiv")
`Tape.Graph.backwardDenseAll_eq_fderiv`: for a real {uses "algebraic_autograd_graph"}[algebraic
graph] under `GraphData.FDerivCorrectAt` at the input `x`, seeded at a typed output index, the
executed dense sweep on the lowered tape returns the full reverse context, and the input block of
that context is the adjoint Fréchet derivative of the graph's forward map at `x` applied to the
one-hot seed. The carrier is the exact `ℝ`; `Float` rounding and the CUDA path are outside the
statement.
:::

:::proof "autograd_executed_backward_fderiv"
The first conjunct is {uses "autograd_executed_backward_link"}[the executed-sweep link] and the
second is {uses "autograd_lowered_tape_fderiv"}[the proved-sweep Fréchet theorem] at the one-hot
seed context.
:::

:::definition "registered_operator_certificate" (parent := "autograd_correctness") (lean := "TorchLean.Op.softmax_backward_eq_adjoint")
A certificate of a registered operator is a theorem registered with `op_cert` on the operator's arm
of `Op.rule?`, with a kind that says what it claims: an adjoint pair, a Fréchet derivative, an AD
convention, a prepared pullback or a rounding bound. For softmax, the derivative certificate states,
at every shape and axis, that the arm's forward map has the Fréchet derivative that applies the
softmax derivative to each fiber along the axis, and that the arm's pullback is its adjoint.
:::

:::group "bound_propagation"
Interval and affine certificate soundness on graphs of registered operators.
:::

:::theorem "ibp_local_certificate_sound" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.encloses_of_certFixpoint")
`CROWN.Op.encloses_of_certFixpoint`: over {uses "shape_indexed_tensors"}[shape-indexed tensors] and
{uses "scalar_context"}[the real scalars], let `cert` be locally consistent (`CertFixpoint`), let
`values` be a table of node outputs that is a fixpoint of the graph's node evaluation
(`EvalFixpoint`), and let every seed box enclose the graph input its input node reads. Then every
box `cert[id]` encloses the flat value of node `id` in `values`. There is no premise on the
operators, the parent shapes or the node order.

The checker boxes input and constant nodes, the operators of kind `shared` in the table
`Op.intervalRule`, and tanh, sigmoid, sine and cosine. Every other operator gets no box.
:::

:::proof "ibp_local_certificate_sound"
The checker's rule is sound at every node whose references' boxes enclose the values they read: at
tanh and the sigmoid by their monotone endpoint bounds, at sine and cosine by the clipped midpoint
bounds, and at every other operator because it is the rule of the rounded pass at `ℝ`, which
{uses "ibp_rounded_step_sound"}[the step theorem] covers. Strong induction over node ids finishes
the proof, since a successful node evaluation reads only the nodes before it.
:::

:::theorem "ibp_certificate_computed" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.certFixpoint_certify")
`CROWN.Op.certFixpoint_certify`: if `TopologicallySorted G` (every reference names an earlier node),
then the table `certify G P seeds` that the checker computes node by node satisfies `CertFixpoint`,
the certificate premise of {uses "ibp_local_certificate_sound"}[the local soundness theorem].
:::

:::proof "ibp_certificate_computed"
Each step of the certificate reads only the entries of the nodes its references name, all of which
come earlier, so the computed table is the step's fixpoint.
:::

:::theorem "ibp_certificate_run" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.evalFixpoint_iff_run")
`CROWN.Op.evalFixpoint_iff_run`: at every scalar,
`EvalFixpoint G P inputs values ↔ G.run P inputs = .ok values`. A table of node outputs is a
fixpoint of the graph's node evaluation exactly when it is the result of a successful run. Combined
with {uses "ibp_local_certificate_sound"}[the certificate theorem], every box of a certificate that
the local IBP checker accepts encloses the flat value of its node in every successful real run whose
graph inputs the seed boxes enclose.
:::

:::proof "ibp_certificate_run"
A successful run evaluates each node on the outputs of the nodes before it, which is the node
evaluation there. Conversely, induction over the node prefix shows that the run of a fixpoint
table's first nodes returns that table's first entries.
:::

:::theorem "ibp_engine_matches_certificate" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.runIBP_eq_certify")
`CROWN.Op.runIBP_eq_certify`: on a graph `G` whose every operator has kind `shared` or `unsupported`
in `Op.intervalRule` (`SharedOnly G`), so that the executable pass `runIBP` and the certificate
checker use the same interval rule, `runIBP G P seeds = certify G P seeds` at `ℝ`.

On other graphs the pass's table is in general not a certificate. It has boxes where the checker
has none (at operators of kind `directed`, such as reshape, softmax or layer norm, and at their
consumers), and at tanh, sigmoid, sine and cosine it uses the backend's enclosures.
:::

:::proof "ibp_engine_matches_certificate"
Both tables are computed node by node, with the same step at every shared operator, so they agree
by induction over the node prefix.
:::

:::theorem "ibp_executable_engine_sound" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.runIBP_encloses_of_run")
`CROWN.Op.runIBP_encloses_of_run`: at `ℝ`, on a graph without tanh, sigmoid, sine and cosine
(`NoBackendEnclosure G`), if the seed boxes enclose the graph inputs and
`G.run P inputs = .ok values`, then every box `B` of the certificate `certify G P seeds` is also the
box of `runIBP` at that node, and `B` encloses the node's flat value in `values`. There is no
ordering premise.
:::

:::proof "ibp_executable_engine_sound"
Away from the four backend enclosures, the pass keeps every box of the certificate that `certify`
computes. Each entry of that table is the certificate step on the entries before it, so
{uses "ibp_rounded_step_sound"}[the step theorem], applied to the checker's rule (sound by
{uses "ibp_local_certificate_sound"}[the certificate theorem's proof]), encloses every one of them
by strong induction over node ids.
:::

:::theorem "ibp_rounded_step_sound" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.Directed.step?_encloses")
`CROWN.Op.Directed.step?_encloses`: at a scalar with `LawfulBoundOps`, let `rule` be a sound
interval rule (`RuleEncloses`), let the real payload `Pr` hold the reals of the rounded constants
(`RealPayload Pr P`), let every seed box enclose its graph input, and let
`G.run Pr inputs = .ok values`. For any table of boxes `tbl` and node `id` such that the box of
`tbl` at each reference of `id` to an earlier node encloses the value there, the box
`step? G P rule seeds tbl id` encloses the flat value of `id`.

At a scalar that also has `LawfulNonlinearBoundOps`, the rule of the rounded pass is sound
(`Op.ibp?_encloses`), and every operator it boxes has a kind other than `unsupported` in
`Op.intervalRule` (`supported_of_ibp?`).
:::

:::proof "ibp_rounded_step_sound"
An input node's box is its seed, a constant node's box is the point box of its rounded value, and
an operator node's box is the rule's on the boxes of its references. The rounded pass's rule is
sound by case analysis over the operator rules: copies, pointwise arithmetic and the backend
enclosures, sums and means, the matrix products, pooling, normalization, convolution,
concatenation, and the re-indexings, each from the directed endpoint laws and the scalar enclosure
laws.
:::

:::theorem "ibp_rounded_engine_sound" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.Directed.encloses_of_run")
`CROWN.Op.Directed.encloses_of_run`: at a scalar with `LawfulBoundOps` and
`LawfulNonlinearBoundOps`, if the real payload holds the reals of the rounded constants, every seed
box encloses the graph input its input node reads, and `G.run Pr inputs = .ok values`, then every
box returned by the executable `runIBP G P seeds` encloses the flat value of its node in `values`.
There is no premise on the operators, the parent shapes or the node order, and no intermediate
enclosure hypothesis. Both `ℝ` and the rounded reals `Rounded format` have the required scalar
instances.

The theorem constrains the entries that are present. Operators without an interval rule, invalid
shapes, missing constants and unavailable arithmetic transfers can still give `none`.
:::

:::proof "ibp_rounded_engine_sound"
Strong induction along the node order supplies each reference's enclosure before
{uses "ibp_rounded_step_sound"}[the step theorem] is applied to the prefix of the executable table.
:::

:::theorem "directed_crown_rounded_end_to_end" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.backwardObjectiveBox?_of_run")
`CROWN.Op.backwardObjectiveBox?_of_run`: at a scalar with lawful endpoint operations, let
`G.run Pr inputs = .ok values` with a payload holding the reals of the rounded constants, let the
box `xB` enclose graph input `0`, let `T` be an interval table built from `xB` (by `runIBP`, or by
`crownBoxes` over such a table), and let the objective `obj` have the width of output `i`. If the
backward CROWN query `backwardObjectiveBox? T obj i` returns `.ok result`, then `result` contains
the real objective $`\mathit{obj} \cdot t`, where $`t` is the flat value of the output's node.

Backward propagation, interval fallbacks, McCormick product planes, the ReLU lines, the transposed
convolution and the final affine-bound evaluation are all covered, with no node equation to
assume. The theorem is about a successful `.ok` result; it doesn't say that every query succeeds
or that the bound is tighter than IBP's. `BoundRun.outputBox_encloses_of_run` is the same statement
for the CROWN output box.
:::

:::proof "directed_crown_rounded_end_to_end"
The boxes of the table enclose the run, by induction on how it was built
(`IntervalTable.Built.encloses`, from `runIBP_encloses` and `crownBoxes_encloses`). We take the
real point of the graph and the real equation of every operator node from the run
(`graphPoint_of_run`, `equation_of_run`). Directed backward soundness and the outward-rounded
affine evaluator then enclose the objective.
:::

:::theorem "full_crown_rounded_sound" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.crownBoxes_encloses")
`CROWN.Op.crownBoxes_encloses`: full CROWN (`crownBoxes`) intersects each node's interval box with
its affine bounds evaluated on the input box. At a scalar with lawful endpoint operations, in a
successful real run with a payload holding the reals of the rounded constants, if the seed boxes,
the supplied interval table and the input box `xB` enclose the run's values, then every node that
`crownBoxes` boxes has a flat value and its box encloses it. `runCROWN_encloses` gives the same for
the affine bounds of every node.
:::

:::proof "full_crown_rounded_sound"
Node by node: {uses "ibp_rounded_step_sound"}[the interval step] encloses the run, and so do its
intersections with the supplied box and with the node's affine bounds evaluated on the input box
(`evalOutputAt_encloses`).
:::

:::theorem "alpha_crown_end_to_end" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.Alpha.encloses_of_run")
`CROWN.Op.Alpha.encloses_of_run`: at `ℝ`, let `cert` be a table whose present entries the forward
α-CROWN step `alphaStep?` replays, let the interval table enclose the run's flat values, and let the
designated input node have flat value `x`. Then every affine bound of `cert`, evaluated at `x`,
encloses the flat value of its node in the successful real run. The step covers detach, linear
layers with constant weight and bias, ReLU with slopes or with phases the intervals justify,
left-fold sums over any axes, and reshape. Every other operator except the matrix product and custom
operators takes the constant bounds of its own box.

At a ReLU node the step uses the supplied α vector only when it has one slope in `[0,1]` per
coordinate of the node's box (`ReLU.slopes?`), the admissible slopes of the relaxation, and gives
no bound otherwise. The theorem has no hypothesis on how the slopes were chosen, so an optimizer
can search for tighter bounds without a proof obligation on its candidates.
:::

:::proof "alpha_crown_end_to_end"
Strong induction over node ids applies the one-node rule `alphaRule?_encloses`, whose ReLU case is
the α-CROWN and phase relaxation `reluBounds?_encloses`, with the interval enclosure supplied by
the premise.
:::

:::theorem "phased_crown_end_to_end" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.runAlphaCROWN_encloses")
`CROWN.Op.runAlphaCROWN_encloses`: at `ℝ`, if the interval table encloses the run's flat values and
the designated input node has flat value `x`, then every affine bound computed by
{uses "phased_crown_runner"}[the phased runner] `runAlphaCROWN`, evaluated at `x`, encloses the flat
value of its node in the successful real run. The runner uses the default slopes and the inferred
phases.
:::

:::proof "phased_crown_end_to_end"
We apply the one-node step of {uses "alpha_crown_end_to_end"}[the α-CROWN theorem] node by node
along the runner's table, whose default slopes lie in `[0,1]`.
:::

:::definition "phased_crown_runner" (parent := "bound_propagation") (lean := "TorchLean.CROWN.Op.runAlphaCROWN")
At an ordered field whose context is exact (`LawfulContext`), given IBP bounds, the fixed-relaxation
runner infers stable ReLU phases and runs the phased α-CROWN forward pass. Its caller
`outputBoxAlphaCROWN?` computes the IBP bounds first. Unstable phases are not split, no β
multipliers are optimized, and the runner doesn't implement the branch-and-bound search of the
external alpha-beta-CROWN verifier.
:::

:::definition "crown_node_checker" (parent := "bound_propagation") (lean := "TorchLean.Certificate.CROWNNode.check")
The executable safety verdict parses a FloatLib binary32 node certificate on a graph of registered
operators and decides it with `TorchLean.Certificate.FiniteArtifact.isAccepted`, which checks the
affine entries of the input node and of each `Op.linear` and `Op.relu` node against exact rational
transfers over the input box. For linear and ReLU chains,
`TorchLean.Certificate.FiniteArtifact.isAccepted_graph_sound` proves the requested output
inequalities of an accepted artifact for every real input in the box, and the verdict rejects every
other graph. Agreement with the operator graph's forward α-CROWN pass replayed in binary32, with or
without ReLU phases, is the separate diagnostic `TorchLean.Certificate.CROWNNode.replayDiagnostic`,
which is not a safety verdict. That replay gives no real enclosure, because it rounds to nearest:
after the layers $`h = x + 1` and $`y = h + 2^{-24}` at $`x = -1`, where $`y = 2^{-24}`, the
replayed upper form of $`y` is $`x + 1`, which is $`0` there.
:::

:::theorem "crown_node_replay_agreement" (parent := "bound_propagation") (lean := "TorchLean.Certificate.CROWNNode.replayAgrees_spec")
`Certificate.CROWNNode.replayAgrees_spec`: for a CROWN node certificate `cert`, a trace, a graph
`G`, a binary32 parameter store `P` and an authoritative IBP array, if
`replayAgrees cert trace G P authoritativeIbp = true`, then
`cert.crown = CROWN.Op.tabulate (replayStep G P authoritativeIbp cert trace) G.nodes.size`: the
certificate's affine table is the table of the exact FloatLib binary32 replay step, one optional
entry per node, each the step applied to the replay's own entries for the earlier nodes. The
equality is bitwise. It does not show that any entry is present, and agreement is not a safety
verdict.
:::

:::proof "crown_node_replay_agreement"
The diagnostic compares the affine entry of every node bit for bit with Lean's replay table
(`CROWN.Op.tabulate`), in one traversal over the nodes (`NodeReplay.replayReports`). A node with
no report has its entry equal to Lean's (`CROWNNode.nodeMismatch_eq_none`), and
`NodeReplay.replayAccepts_spec` turns acceptance by `NodeReplay.replayAccepts`, one entry per node
and an empty report list, into an entry equal to Lean's at every node, so the two tables are equal.

The theorem fixes the graph, parameter store, authoritative IBP array, certificate and trace before
the agreement hypothesis, and its conclusion refers to the replay step built from those same
arguments. A successful comparison for one parameter store therefore can't be reused as a proof
about a different checkpoint.
:::

:::group "spec_bridges"
Specification-layer kernels identified with their analytic presentations.
:::

:::theorem "softmax_spec_fderiv" (parent := "spec_bridges") (lean := "TorchLean.Tensor.softmax_apply_vec_softmax")
`Tensor.softmax_apply_vec_softmax`: at every shape, axis `dim` and coordinate `c`, the entry at `c`
of the specification softmax `Tensor.softmax y dim`, which uses the max-shifted form, is the
analytic `Vec.softmax` of the fiber of `y` through `c` along `dim`, at the index of `c`. The smooth
analytic function and its derivative therefore describe the kernel. `Tensor.hasFDerivAt_logSoftmax`
gives the derivative for log-softmax.
:::

:::proof "softmax_spec_fderiv"
We identify the specification kernel coordinatewise with the analytic softmax. Multiplying every
exponential by the same positive factor leaves the normalized quotient unchanged, so the max shift
cancels, also at tied coordinates, and no derivative of the maximum is needed. `HasFDerivAt` then
records the analytic function, its continuous linear derivative and the point where the claim
holds.
:::

:::theorem "softmax_backward_is_vjp" (parent := "spec_bridges") (lean := "TorchLean.Op.softmax_backward_eq_adjoint")
`Op.softmax_backward_eq_adjoint`: at every real tensor `x` and axis `dim`, the forward map of the
`Op.softmax` arm has at `x` the derivative that applies `softmaxDerivCLM` to each fiber along `dim`,
and its stored backward rule `Tensor.softmaxBackward x dY dim` is the adjoint of that derivative,
the vector-Jacobian product at `x`. `Op.logSoftmax_backward_eq_adjoint` is the corresponding result
for log-softmax.
:::

:::proof "softmax_backward_is_vjp"
`Tensor.fiberwise_backward_eq_adjoint` assembles the derivative fiber by fiber from
{uses "softmax_spec_fderiv"}[the fiber identity] and `Vec.hasFDerivAt_softmax`. On each fiber the
backward rule applies `softmaxJVP`, which is self-adjoint, so it is the adjoint of the fiberwise
derivative.
:::

:::theorem "hard_mask_all_true" (parent := "spec_bridges") (lean := "TorchLean.Softmax.innermost_allTrueMask")
`Softmax.innermost_allTrueMask`: at every scalar, for every score matrix of shape `[nQ, nK]`, row
softmax under the all-true mask `Tensor.full [nQ, nK] true` equals row softmax without a mask. The
two code paths of `TorchLean.Tensor.scaledDotProductAttention` therefore agree wherever both apply.
:::

:::proof "hard_mask_all_true"
Row softmax reads its mask only through the test of whether a key is allowed. The all-true mask
allows every key, as the absent mask does, so the pivot, the numerators and the denominators
coincide.
:::

:::theorem "attention_tape_is_spec_vjp" (parent := "spec_bridges") (lean := "TorchLean.Op.scaledDotProductAttention_prod_backward_eq_adjoint")
`Op.scaledDotProductAttention_prod_backward_eq_adjoint`: at every leading shape, optional Boolean
mask, softmax schedule and frozen scale, the registered scaled dot-product attention operator is
differentiable jointly in the query, the key and the value, and its stored backward is the adjoint
of the derivative of its forward pass, `TorchLean.Tensor.scaledDotProductAttention`. A row without
an allowed key has constant zero weights; with every key allowed, the masked path is the unmasked
one by {uses "hard_mask_all_true"}[the hard-mask identity].
:::

:::proof "attention_tape_is_spec_vjp"
The scores are the scaled matrix product of the query and the transposed key, whose pullbacks are
the matrix product's; the row normalization is the hard-masked softmax, whose derivative is
{uses "softmax_spec_fderiv"}[the softmax identity] on the allowed entries; the weighted values are a
matrix product again. Over the reals the online schedule computes the two-pass forward, so both
schedules have the same derivative.
:::

:::theorem "layernorm_graph_is_spec" (parent := "spec_bridges") (lean := "TorchLean.LayerNorm.outputCLM_evalVec_graph")
`LayerNorm.outputCLM_evalVec_graph`: for a positive feature count `n` and every `ε`, the output
block of the proof-carrying LayerNorm graph evaluated on packed inputs equals `forwardVec ε`, the
vectorized `Tensor.layerNorm` of those inputs.
:::

:::proof "layernorm_graph_is_spec"
Both sides reduce to the same closed form for each matrix entry: centered value, inverse
stabilized standard deviation, scale and shift.

Packing puts the input matrix, scale vector and bias vector in one differentiation context, and
the output projection selects the normalized matrix from a context that also contains
intermediates. The equality fixes both the formula and the placement of its arguments before a
derivative theorem is applied to the composed graph.
:::

:::theorem "layernorm_backward_adjoint" (parent := "spec_bridges") (lean := "TorchLean.LayerNorm.jvp_backward_adjoint")
`LayerNorm.jvp_backward_adjoint`: for a positive feature count `n`, every `ε`, inputs
`x : Tensor ℝ [m, n]`, scale and bias, and tangents `tangent`, `dgamma`, `dbeta`, the specification
LayerNorm JVP paired with an output cotangent `gradOutput` equals the sum of the pairings of
`tangent`, `dgamma` and `dbeta` with the input, scale and bias components of
`TorchLean.LayerNorm.backward x gamma gradOutput ε`. The backward rule is the adjoint of the JVP.
:::

:::proof "layernorm_backward_adjoint"
We expand the two pairings into finite sums over matrix entries and match them term by term,
regrouping the row-statistics terms so that each input tangent coordinate meets the corresponding
entry of the specification backward rule.

Scale and bias are shared across rows, so their cotangents sum contributions from every row, while
input cotangents keep the full matrix shape. The adjoint identity holds for every `ε`; identifying
the JVP with an analytic derivative needs the separate condition $`0 < \varepsilon`, which makes the
stabilized denominator differentiable (`LayerNorm.fderiv_forwardVec_eq_jvp`).
:::

:::theorem "batchnorm_fderiv" (parent := "spec_bridges") (lean := "TorchLean.BatchNorm.hasFDerivAt_forwardVec")
`BatchNorm.hasFDerivAt_forwardVec`: for a positive channel-first shape `channels :: sSpatial`, if
the spatial part has a single position or every channel of `x` satisfies
$`\operatorname{var} + \varepsilon \ne 0` (as for every $`0 < \varepsilon`), then the map sending
input, scale and shift to `Tensor.batchNorm` along the leading channel axis with batch statistics is
Fréchet differentiable at `(x, gamma, beta)` on the flattened vectors, with derivative
`closedFormDerivCLM`.
:::

:::proof "batchnorm_fderiv"
BatchNorm flattens the spatial axes to a channel-by-position matrix and normalizes each row. We
compose the derivative of one normalized row entry with the reshaping and affine stages.

Where the stabilized variance of a channel is positive, square root and reciprocal are
differentiated away from their singular points. Where it is negative, the normalized row is zero
before scale and shift near the point, and with a single position every centered entry is zero.
The channel-first shape determines which coordinates form each normalization row.
:::

:::theorem "batchnorm_fderiv_is_jvp" (parent := "spec_bridges") (lean := "TorchLean.BatchNorm.fderiv_forwardVec_eq_jvp")
`BatchNorm.fderiv_forwardVec_eq_jvp`: under the hypotheses of {uses "batchnorm_fderiv"}[the
differentiability theorem], the Fréchet derivative of BatchNorm at `(x, gamma, beta)` applied to a
tangent triple equals the specification `TorchLean.BatchNorm.jvp`.
:::

:::proof "batchnorm_fderiv_is_jvp"
We read {uses "batchnorm_fderiv"}[the derivative] off entrywise and compare it with the closed-form
row differential that defines the JVP.
:::

:::group "proof_applications"
Selected end-to-end mathematical results and their assumptions.
:::

:::definition "lyapunov_certificate_valid" (parent := "proof_applications") (lean := "TorchLean.Lyapunov.Cert.ValidFor")
`cert.ValidFor lyap` holds when, at every point of `cert.region`, the candidate's value $`V` lies
between `cert.valueLower` and `cert.valueUpper` and its orbital derivative $`\dot V` lies between
`cert.derivativeLower` and `cert.derivativeUpper`. The candidate supplies $`\dot V`; nothing derives
it from dynamics.
:::

:::theorem "lyapunov_conditions" (parent := "proof_applications") (lean := "TorchLean.Lyapunov.Cert.sign_conditions")
`Lyapunov.Cert.sign_conditions`: if `cert.ValidFor lyap` ({uses "lyapunov_certificate_valid"}[the
certificate validity predicate]), $`0 < \mathtt{cert.valueLower}` and
$`\mathtt{cert.derivativeUpper} < 0`, then $`V(x) > 0` and $`\dot V(x) < 0` at every point `x` of
`cert.region`.
:::

:::proof "lyapunov_conditions"
We compare the enclosures in {uses "lyapunov_certificate_valid"}[the validity hypothesis] with the
thresholds, which gives the strict sign conditions.

These are the sign conditions of a Lyapunov argument. Using them for stability requires that the
region and the dynamics are the ones of interest and that $`\dot V` is the orbital derivative of
those dynamics. Since $`V > 0` on the whole region, an equilibrium with $`V = 0` lies outside it.
:::

:::theorem "gradient_descent_linear_convergence" (parent := "proof_applications") (lean := "TorchLean.optim.GD.dist_sq_iterate_le_of_contractionFactor_nonneg")
`optim.GD.dist_sq_iterate_le_of_contractionFactor_nonneg`: in a real inner-product space, let $`g`
be $`\mu`-strongly monotone and $`L`-Lipschitz with a root $`x^\star`, let $`\eta \ge 0` be the step
size of $`\operatorname{step}_\eta(g)(x) = x - \eta\, g(x)`, and let
$`q(\eta,\mu,L)=1-2\eta\mu+\eta^2L^2 \ge 0`. Then for every $`x` and every number of steps $`k`,

$$`\left\lVert \operatorname{step}_{\eta}(g)^{\,k}(x)-x^\star\right\rVert^2
\leq q(\eta,\mu,L)^k\left\lVert x-x^\star\right\rVert^2.`

When $`q<1` this is geometric decay; the next theorem gives step-size conditions under which
$`q<1`.
:::

:::proof "gradient_descent_linear_convergence"
Induction on $`k` iterates the one-step contraction `step_dist_sq_le`, and $`q \ge 0` allows
multiplying the induction hypothesis by $`q`.
:::

:::theorem "gradient_descent_step_size" (parent := "proof_applications") (lean := "TorchLean.optim.GD.dist_sq_iterate_le_of_step_size")
`optim.GD.dist_sq_iterate_le_of_step_size`: for a $`\mu`-strongly monotone, $`L`-Lipschitz map $`g`
with root $`x^\star`, if $`0\le\mu\le L`, $`0<\eta` and $`\eta L^2<2\mu`, then the geometric bound
of {uses "gradient_descent_linear_convergence"}[the iterate theorem] holds and $`q(\eta,\mu,L)<1`,
so the squared distance to the root decreases geometrically. The caller checks these step-size
conditions instead of assuming the contraction factor is below one.
:::

:::proof "gradient_descent_step_size"
$`q-1=\eta(\eta L^2-2\mu)` gives $`q<1` from the step-size condition, $`\mu\le L` gives $`q\ge 0`,
and {uses "gradient_descent_linear_convergence"}[the iterate theorem] supplies the bound.
:::

:::theorem "differential_privacy_postprocessing" (parent := "proof_applications") (lean := "TorchLean.LearningTheory.DifferentialPrivacy.postprocess")
`LearningTheory.DifferentialPrivacy.postprocess`: for an adjacency relation `Adj`, a mechanism `M`
and a measurable map `f`, if `M` is $`(\varepsilon,\delta)`-differentially private for `Adj`, then
so is the post-processed mechanism `M.postprocess f`, which pushes each output distribution forward
along `f`.
:::

:::proof "differential_privacy_postprocessing"
The probability of an event $`S` under the mapped output is the probability of the preimage
$`f^{-1}(S)` under the original output, and measurability of `f` makes that preimage an event to
which the privacy inequality of `M` applies.

The map receives only the mechanism's output. A function that also reads the private dataset needs
a different argument.
:::

:::theorem "rounded_relu_approximation" (parent := "proof_applications") (lean := "TorchLean.UniversalApproximation.Rounded.relu_Icc")
`UniversalApproximation.Rounded.relu_Icc`: for each FloatLib format, $`a<b`, $`L>0` and an
$`L`-Lipschitz target $`f` on $`[a,b]`, for every $`\varepsilon>0` there are hinge parameters in
`Rounded format` such that, at every $`x \in [a,b]`, the hinge network evaluated with rounded
arithmetic is within $`\varepsilon` plus its pointwise rounding bound `hingeFunErrorBound` of
$`f(x)`. The parameters are the exact real ones stored in the rounded-real carrier without rounding,
so they need not be representable in the format.
:::

:::proof "rounded_relu_approximation"
The parameters come from the real hinge construction `relu_Icc_hinge`. A fold invariant bounds
the accumulated rounding error with FloatLib's half-ULP theorem at each subtraction, product and
addition, and a triangle inequality adds this evaluation bound to the approximation tolerance.
:::

:::theorem "binary_hinge_approximation" (parent := "proof_applications") (lean := "TorchLean.UniversalApproximation.relu_Icc_binary_bias")
`UniversalApproximation.relu_Icc_binary_bias`: in an IEEE format, for finite executable hinge
parameters and real reference parameters, and for budgets `εApprox` and `εQ`, suppose that at every
finite input in $`[a,b]` the hinge sum and the output are finite, the real hinge network is within
`εApprox` of $`f`, and the real network differs from the one with the decoded executable parameters
by at most `εQ`. Then at every finite input $`x \in [a,b]`, the executable hinge network is within
$`\varepsilon_{\mathrm{Approx}} + \varepsilon_Q` plus the rounding bound `hingeFunErrorBound` of
$`f(x)`.
:::

:::proof "binary_hinge_approximation"
FloatLib's refinement theorems identify each finite executable operation with its rounded-real
counterpart. A fold extends this correspondence to the hinge sum, and the rounded-real error bound
and two triangle inequalities give the total budget.
:::

:::theorem "fp32_relu_approximation_budget" (parent := "proof_applications") (lean := "TorchLean.UniversalApproximation.relu_mlp_binary_three_term")
`UniversalApproximation.relu_mlp_binary_three_term`: for a two-layer ReLU network over a configured
binary format ({uses "executable_binary32"}[binary32] included), a set `D` of executable inputs, a
target $`f`, real layers and executable layers, suppose that on `D` the real network is within
`εApprox` of $`f` (approximation), the real network and the network with the executable parameters
read as reals differ by at most `εQ` (quantization), and the executed output read through `toReal`
is within `εR` of the latter (execution). Then on `D` the executed output is within
$`\varepsilon_{\mathrm{Approx}} + \varepsilon_Q + \varepsilon_R` of $`f`. The execution bound is a
hypothesis about `Model.toReal`, which sends NaN and infinities to `0`, so the caller proves the
rounding and finiteness facts behind it.
:::

:::proof "fp32_relu_approximation_budget"
Two triangle inequalities, through the real network and through the network with the executable
parameters read as reals, split the error into the three assumed budgets.
:::

:::theorem "ode_extended_enclosure" (parent := "proof_applications") (lean := "TorchLean.ODE.extended_solution_of_clamped")
`ODE.extended_solution_of_clamped`: for $`T \ge 0`, let walls $`u_L \le u_U` on $`[0,T]` be
continuous with right derivatives satisfying $`u_L' \le f(t,u_L)` and $`f(t,u_U) \le u_U'` on
$`[0,T)` and $`u_L(0) \le a \le u_U(0)`, extend both walls by constants after $`T` (`freeze T`),
and assume the inward conditions $`0 \le f(T,u_L(T)) \le f(t,u_L(T))` and
$`f(t,u_U(T)) \le f(T,u_U(T)) \le 0` for $`t > T`. If $`u` is continuous on $`[0,\tau]`,
$`u(0) = a`, and $`u` has right derivative $`f(t, \mathrm{clamp}(u(t)))` on $`[0,\tau)`, where
`clampToCorridor` clamps to the frozen walls, then $`u` lies between the frozen walls on
$`[0,\tau]` and has right derivative $`f(t,u(t))` on $`[0,\tau)`: the clamped solution solves
the original ODE.
:::

:::proof "ode_extended_enclosure"
The proof combines the comparison argument on $`[0,T]` with the two constant-extension cases
after $`T`. Once the solution is known to lie between the walls, clamping doesn't change the value
passed to the vector field.
:::

:::theorem "camera_box_checker_sound" (parent := "proof_applications") (lean := "TorchLean.Camera.checkCert_sound")
`Camera.checkCert_sound`: at every scalar with `Storage`, the constants `0` and `1`, the four
arithmetic operations and decidable $`\le` and $`<`, if the 3D box and camera checker accepts a
certificate over {uses "shape_indexed_tensors"}[shape-indexed inputs], `checkCert cert = true`, then
`BoxCameraCert.Valid cert`.
:::

:::proof "camera_box_checker_sound"
The checker is the decision procedure of `BoxCameraCert.Valid`, a conjunction of conditions over
{uses "shape_indexed_tensors"}[the tensor inputs], each decidable when the scalar's comparisons
are, so acceptance gives the proposition by `of_decide_eq_true`.

The fields of `Valid` record positive image dimensions and corner depths, an ordered box inside
the image, projected corners inside the image, and their enclosure by the box with its stated
tolerance. Consequence theorems such as `BoxCameraCert.Valid.positive_image_size` unpack them.
These are properties of the supplied camera artifact.
:::

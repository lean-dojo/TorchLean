import Verso
import VersoManual
import VersoBlueprint
import TorchLean.Verify.LibTorch.TreeSum
import TorchLean.NN.Models.FNO.Block
import TorchLean.NN.Functional.Spectral
import TorchLean.NN.Module.Evaluator
import TorchLean.NN.Module.Instantiation
import TorchLean.NN.Layer.Attention
import TorchLean.NN.Layer.ConvPool
import TorchLean.NN.Layer.Mamba
import TorchLean.NN.Layer.Norm
import TorchLean.NN.Models.Recurrent.Stack
import TorchLean.NN.Sequential
import TorchLean.NN.Models.VQVAE.Autograd
import TorchLean.NN.Tape.Lowering.BackwardGraph
import TorchLean.NN.Tape.Apply.Correctness
import TorchLean.NN.Tape.Lowering.Compiled
import TorchLean.NN.Ops.Tensor
import TorchLean.NN.Session.Random

open Verso.Genre
open Verso.Genre.Manual
open Informal

/-! Theorem index: the dynamic tape, the typed SSA builder and their autograd. -/

#doc (Manual) "Autograd and Execution" =>

This part covers the executable side of reverse-mode differentiation: the operation interface that
programs are written against, the dynamic tape of eager execution, and the typed graphs that are
lowered to it. The theorems are operational equalities. They show that recording, lowering and
compiled execution reproduce the stored backward rules and accumulate the cotangents of a value
used several times at one entry. Whether those rules are the derivatives of the forward maps is
the subject of the verification part.

:::group "autograd_execution"
Programs, tapes, and typed graphs.
:::

:::definition "runtime_ops_program" (parent := "autograd_execution") (lean := "TorchLean.Program")
The operation interface describes programs over
{uses "shape_indexed_tensors"}[shape-indexed tensors] and
{uses "scalar_context"}[scalar operations] without choosing the eager tape or the typed graph
recorder at the call site.
:::

:::definition "runtime_autograd_tape" (parent := "autograd_execution") (lean := "TorchLean.Tape")
The CPU tape is a dynamic computation DAG. It stores shape-erased values and accumulates
reverse-mode gradients by node index.

Shape erasure lets one array hold a vector input, a matrix intermediate and a scalar loss, so
lowering a typed graph has to preserve which index names each value. During reverse accumulation,
all uses of an intermediate add to the same stored cotangent, and the index alignment governs both
reading forward values and adding backward contributions.
:::

:::definition "runtime_tape_apply" (parent := "autograd_execution") (lean := "TorchLean.Tape.apply")
`Tape.apply` records one registered operator of `TorchLean.Op` on the
{uses "runtime_autograd_tape"}[CPU tape] through the operator's rule in `Op.rule?`. It checks the
operator's attributes and the value domain, prepares the rule with the parents' runtime gradient
flags, appends one node for the value output and returns the index and Boolean outputs. On the CUDA
tape, an operator is recorded through its entry in `LibTorch.OpKernel.ofOp` (`LibTorch.Tape.apply`).
:::

:::theorem "tape_apply_backward" (parent := "autograd_execution") (lean := "TorchLean.Tape.apply_backward_eq_filter")
`Tape.apply_backward_eq_filter`: suppose {uses "runtime_tape_apply"}[`Tape.apply`] succeeds on tape
`t` with operator `op`, giving `t'`, that `op.rule? = some rule`, that the arguments read from `t`
as `xs`, and that the rule's forward has a value output. Then for every output cotangent `g`, the
contributions of the recorded node are the emitted pullback of `rule` prepared with every input
flagged, filtered to the parents that require a gradient. The statement covers every registered
operator at once, with or without the alias rule used when two value positions name one node.
`apply_backwardDense`, `apply_backwardDenseAll` and `apply_backwardDenseFrom` conclude that the
three reverse sweeps are unchanged when the recorded node is replaced by the fully flagged one.
:::

:::proof "tape_apply_backward"
A successful `apply` records the prepared node. Preparing with the runtime flags gives the fully
flagged pullback masked by those flags (`prepared_pullback`, from each rule's `prepare_eq`), and
emitting a masked pullback keeps exactly the contributions to parents that need a gradient
(`emit_mask`).
:::

:::definition "runtime_typed_graph_autograd" (parent := "autograd_execution") (lean := "TorchLean.Tape.GraphData.toTape")
`Tape.GraphData.toTape` takes executable typed graph data, its input context and auxiliary data,
and returns a {uses "runtime_autograd_tape"}[runtime tape] together with the typed list of inputs
and intermediate values.
:::

:::theorem "typed_graph_backward_agreement" (parent := "autograd_execution") (lean := "TorchLean.Tape.GraphData.backwardDenseFrom_toTape")
`Tape.GraphData.backwardDenseFrom_toTape`: at every scalar with `Storage` and `Add`, for typed
graph data `g`, inputs `x`, auxiliary data `d0` and every seed context
`seed : TensorPack α (Γ ++ ss)`, dense reverse accumulation on the
{uses "runtime_autograd_tape"}[lowered tape] from the erased seed returns
`.ok (erase (g.backpropAllCtx x d0 seed))`, the proof-level graph backpropagation converted to the
tape's value array. The seed `TensorPack.single output seed` differentiates one typed output
reference, which may be a graph input or an intermediate node as well as the last node.

The equality is with the graph's stored executable backward rules: lowering and accumulation
preserve them, and their derivative formulas are a separate obligation. It keeps the scalar
addition order and uses no commutative-semiring laws, so it holds for rounded carriers without
assuming exact real arithmetic.
:::

:::proof "typed_graph_backward_agreement"
Induction over the typed graph keeps the forward context and tape indices aligned while the reverse
loop accumulates each node's contribution.
:::

:::definition "runtime_typed_graph_compiled" (parent := "autograd_execution") (lean := "TorchLean.TypedGraph.compileChecked")
`compileChecked` validates and evaluates each node once, retaining an indexed primal context and
the local reverse programs in an `Execution`. Checked VJP calls and the reverse-mode Jacobian
transforms call it directly, and the `@[csimp]` lemma
`lowerToTapeChecked_eq_lowerToTapeCheckedFast` makes compiled code that imports
`TorchLean.NN.TypedGraph.Compiled` run checked tape lowering through it.
:::

:::theorem "typed_graph_compiled_forward_agreement" (parent := "autograd_execution") (lean := "TorchLean.TypedGraph.compileChecked_eq")
`TypedGraph.compileChecked_eq`: for every graph, input pack and auxiliary data, mapping a
{uses "runtime_typed_graph_compiled"}[compiled execution] to its materialized tape and its forward
context gives exactly `lowerToTapeChecked graph inputs data`, including the same failures, the
same runtime tape and the same primal context.
:::

:::proof "typed_graph_compiled_forward_agreement"
Each prepared node preserves its forward, validation, and dense VJP programs. Induction over the
checked lowering keeps these programs and the indexed context aligned with the original pack
interface.
:::

:::theorem "typed_graph_compiled_backward_agreement" (parent := "autograd_execution") (lean := "TorchLean.TypedGraph.Execution.backwardDenseFrom_eq_tape")
`TypedGraph.Execution.backwardDenseFrom_eq_tape`: at every scalar with `Storage` and `Add`, if
`compileChecked graph inputs data = .ok compiled`, then for every seed pack,
`.ok (compiled.backwardDenseFrom seed)` equals `Tape.backwardDenseFrom` on the lowered tape from the
erased seed. Like the tape theorem, it keeps the carrier's addition order.
:::

:::proof "typed_graph_compiled_backward_agreement"
Saved backward agrees with graph backpropagation for the complete seed context. Composing this with
{uses "typed_graph_backward_agreement"}[the dense tape agreement] gives the result. Neither equality
is a derivative law for IEEE arithmetic or a statement about GPU kernels.
:::

:::definition "runtime_layer_model" (parent := "autograd_execution") (lean := "TorchLean.nn.Sequential")
Layer definitions carry parameter and buffer initialization, training or evaluation mode, and
shape-checked sequential composition. They build their computations through
{uses "runtime_ops_program"}[the runtime operation interface].
:::

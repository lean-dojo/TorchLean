import Verso
import VersoManual
import VersoBlueprint
import TorchLean.NN.Backend.Graph
import TorchLean.Verify.LibTorch.TreeSum
import TorchLean.NN.Trainer.Session
import TorchLean.NN.Trainer.Scheduler
import TorchLean.NN.PyTorch.Export.IR
import TorchLean.NN.IR.Loaded
import TorchLean.NN.PyTorch.Import.State
import TorchLean.NN.Loss
import TorchLean.NN.Ops.Pure
import TorchLean.NN.Ops.Tensor
import TorchLean.NN.Session.Random
import TorchLean.NN.ScalarTrainer.Loss
import TorchLean.Tensor.Op.Pointwise.Real
import TorchLean.Verify.Trainer

open Verso.Genre
open Verso.Genre.Manual
open Informal

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Theorem index: backend capsules, the contract check and training. -/

#doc (Manual) "Backends and Training" =>

This part covers how a registered operator is bound to an implementation, how models are trained,
and how captured framework graphs and state dicts enter TorchLean. A kernel capsule states the
contracts expected of an implementation (shape, layout, forward value, VJP and numerical policy)
and the evidence offered for each; a backend profile and its assurance policy decide which
evidence is accepted. No capsule proves a native implementation correct. The theorems are about
the parts written in Lean: reducing a native agreement hypothesis to FloatLib's result, the
operator codec, the artifact loader and the state-dict round trip.

:::group "backend_selection"
Kernel contracts, providers, and dispatch.
:::

:::definition "backend_capsule_contracts" (parent := "backend_selection") (lean := "TorchLean.Backend.KernelCapsule")
A kernel capsule records a registered operator (its wire record, attributes included), provider,
device, trust level (`checked` or `trustedExternal`), forward and VJP support, four contract
descriptors (shape, layout, forward value, VJP), and a {uses "backend_numerical_policy"}[numerical
policy]. Each descriptor pairs a structured claim with its evidence: a shared definition, a runtime
guard, a test suite, a named trusted boundary, or `notApplicable`. A capsule states the contract
expected from an implementation; it doesn't prove that implementation. A `KernelContract` holds
the rest of the record without the operator, provider, and device, and `KernelContract.capsule`
builds its capsule for one operator.
:::

:::definition "backend_numerical_policy" (parent := "backend_selection") (lean := "TorchLean.Backend.NumericalPolicy")
A capsule's numerical policy is its reduction order: `fixed order` for a `Tensor.ReduceOrder`, with
`fixed .leftFold` the left fold used by the canonical tensor semantics, `fixedOrExact order` for
that order unless the checked arithmetic selects exact replay, `implementationDefined` for native
and library accumulations, or `notApplicable`. Numerical certificates read this field so that a
range trace computed for the left fold isn't reused for an implementation-defined schedule.
Rounding mode, subnormal handling and multiply-add contraction aren't recorded.

Two implementations with the same matrix dimensions can still differ here: a different
accumulation tree performs a different sequence of rounded additions, and no shape proof replaces
the numerical-policy match.
:::

:::definition "backend_contract_check" (parent := "backend_selection") (lean := "TorchLean.Backend.KernelPlan.checkContracts")
The contract check reads every obligation of a plan audit and rejects those whose evidence the
assurance policy doesn't accept. Shared definitions, runtime guards, test suites, and
`notApplicable` pass under the `checked` policy, and only the `external` policy admits a trusted
boundary. The check returns a `Contract.Check`: either `accepted` or `rejected` with the failing
obligation reports.
:::

:::definition "backend_accepted_kernel" (parent := "backend_selection") (lean := "TorchLean.Backend.AcceptedKernel")
An accepted kernel is a planned operation whose
{uses "backend_capsule_contracts"}[capsule] passed the complete kernel-policy gate, including the
{uses "backend_contract_check"}[evidence check]. Its proof field states
`PlannedKernel.isAcceptable policy = true`: operation identity, forward support, contract alignment,
trust, provider, device, and VJP mode must also agree. `AcceptedGraphKernelPlan` carries the
corresponding check for groups derived from its stored graph plan.
:::

:::definition "cuda_native_boundary" (parent := "backend_selection") (lean := "TorchLean.LibTorch.Buffer")
`LibTorch.Buffer` is an opaque handle to a contiguous buffer that retains its dtype: binary32,
binary64, binary16 or bfloat16. In a CUDA build an ATen tensor sits behind the handle, while the
default build reports `.notLinked` and rejects buffer operations. Lean code can't inspect the native
representation. TorchLean owns the differentiation tape and calls ATen with LibTorch autograd
recording disabled.

A typed shape supplies a logical element count, and runtime validation compares it with the
handle's reported length. Gradient seeds and accumulated contributions must also keep the node's
dtype. These are checks of observable interface conditions; the storage is never exposed as a Lean
array, and its contents don't follow from the type.
:::

:::definition "backend_profile" (parent := "backend_selection") (lean := "TorchLean.Backend.Profile")
A backend profile stores a name, a kernel policy (device, provider preference, assurance policy,
and VJP mode), the devices and providers declared available, and the implementation tables that
offer its capsules. Planning operators or a graph validates those tables for duplicate names.

The maintained CPU profile, `checkedCPU`, uses checked assurance. On CUDA the default profile,
`libTorchCUDA`, uses the `external` assurance policy and so admits recorded LibTorch implementation
assumptions as well as retained numerical comparisons, while `checkedCUDA` rejects operations
without admissible checked evidence. Neither profile proves the native implementation correct.
:::

:::definition "backend_provider_catalog" (parent := "backend_selection") (lean := "TorchLean.Backend.Registry.maintained")
The maintained registry consists of two implementation tables, each offering a
{uses "backend_capsule_contracts"}[contract capsule] per registered operator. The LibTorch CUDA
table offers the capsule of each `LibTorch.OpKernel.ofOp` entry's contract (every entry except
`detach`, which has no contract), and the reference CPU table offers the capsule of each operator
with a reference contract. These capsules are planning metadata, not executable handlers. Build
availability filters the CUDA table out of CPU-only profiles.
:::

:::definition "checked_cpu_backend_profile" (parent := "backend_selection") (lean := "TorchLean.Backend.Profile.checkedCPU")
The checked CPU profile instantiates {uses "backend_profile"}[the profile record] with
{uses "backend_provider_catalog"}[the maintained implementation tables], CPU-only availability,
and the checked assurance policy.
:::

:::definition "backend_executable_binding" (parent := "backend_selection") (lean := "TorchLean.Backend.KernelCapsule.isImplementationOf")
A CUDA entry runs a {uses "backend_capsule_contracts"}[selected capsule] only when its own capsule
names the same operator, provider, and device. A reference CPU capsule runs the operator's rule
(which carries no capsule). The check doesn't strengthen the selected capsule's evidence.

For instance, the reference CPU matmul doesn't run under the LibTorch CUDA matmul capsule, although
both declare matmul. Dispatch compares these labels and doesn't inspect the implementation's code.
:::

:::definition "backend_planning_and_gating" (parent := "backend_selection") (lean := "TorchLean.IR.Graph.accept")
Under a {uses "backend_profile"}[backend profile], `IR.Graph.accept` validates the profile's
implementation tables, checks the operator graph (`TorchLean.IR.Graph.check`) and selects a capsule
for the registered operator of each node that needs a kernel. It then groups those choices and runs
the {uses "backend_contract_check"}[contract check] under the profile's assurance policy, returning
an {uses "backend_accepted_kernel"}[accepted graph plan] or the rejected obligations.
:::

:::definition "backend_eager_dispatch" (parent := "backend_selection") (lean := "TorchLean.Session.apply")
For one eager operator, the session selects an admitted capsule for that operator, attributes
included, and records the operator on its tape: with the operator's rule on the CPU tape, or with
its `LibTorch.OpKernel.ofOp` entry on the CUDA tape after {uses "backend_executable_binding"}[the
identity check]. That rule or entry records the forward value and the VJP.

Each call selects under the session's profile, which stays fixed, and the first acceptance of each
capsule name is kept for reports. The session caches no tensor results or cotangents: later calls
execute on their current inputs, and the operator records the dependencies on those inputs.
:::

:::definition "cuda_autograd_tape" (parent := "backend_selection") (lean := "TorchLean.Tape")
On CUDA the tape stores {uses "cuda_native_boundary"}[device buffers], parent ids, and local VJP
closures in evaluation order; it is the CPU tape over another value type. `requireValue`,
`SomeBuffer.validateAt`, and backward accumulation check shape tags and native buffer lengths.
Dense backward returns one buffer per node, while sparse backward keeps owned buffers only for
selected node ids and requires the caller to release them.
:::

:::theorem "cuda_execution_contracts" (parent := "backend_selection") (lean := "TorchLean.LibTorch.Contract.Agreement.eq_of_isFinite")
`LibTorch.Contract.Agreement.eq_of_isFinite`: in any format of the configured binary family, let
`native` be a native function that agrees with FloatLib's operation `operation` up to NaN encodings
on every operand triple (`Agreement operation native`). If `native x y z` is finite, then
`native x y z = reference operation x y z`, FloatLib's result
({uses "executable_binary32"}[`ExecFloat.add`] for binary32 addition). The agreement hypothesis
and the finiteness condition are both arguments of the theorem; nothing here proves the external
kernel from its source.
:::

:::proof "cuda_execution_contracts"
The agreement at `x y z` says that the two results are equal or are both NaNs, whose encodings
may differ. Finiteness of the native result rules out the second case, which leaves equality with
{uses "executable_binary32"}[the executable result], and so equal bits.

`Agreement.abs_toReal_sub_le` in the same module gives the real-valued error bound: in an IEEE
format, on the operation's `Domain`, a finite native result lies within half an ulp of the exact
result.
:::

:::group "training_runtime"
Scalar objectives and stateful supervised updates.
:::

:::definition "runtime_module_training" (parent := "training_runtime") (lean := "TorchLean.nn.ObjectiveModule")
`nn.ObjectiveModule` is a scalar trainer that keeps the runtime options it was created with. It
owns a shape-indexed mutable parameter pack and runs its scalar-loss
{uses "runtime_ops_program"}[program] through {uses "backend_eager_dispatch"}[eager execution].
Gradients are returned to callers, and generic optimizer state is passed to and returned from the
update methods rather than stored here.

State shapes include persistent model buffers as well as trainable parameters. Differentiability
flags determine which entries receive gradients, so a state tensor is not by itself an
optimization variable.
:::

:::definition "supervised_training_state" (parent := "training_runtime") (lean := "TorchLean.Trainer.Session")
`Session` owns a supervised update action and step counter. `step` updates from one sample, and
`step samples (batch := true)` averages a nonempty array's gradients before one update. Both return
`Unit` unless `(loss := true)` requests the pre-update loss. `steps` reads the counter, prediction
and loss use evaluation mode, and `finish` takes an independent snapshot as a trained result.

A batch update and an evaluation may use the same parameters with different mode-dependent behavior
(dropout, for example). The step counter counts updates, not the forward calls made for prediction
or loss inspection.
:::

:::definition "supervised_training_constructor" (parent := "training_runtime") (lean := "TorchLean.Trainer.«open»")
`Trainer.open` builds {uses "supervised_training_state"}[the stateful training loop] around
{uses "runtime_module_training"}[a scalar module]. It selects the trainer's optimizer, applies an
optional learning-rate schedule, and refreshes mode-dependent model buffers before each update.
:::

:::group "external_graph_bridges"
Checked import of captured PyTorch graph artifacts and state dicts, and the operation wire format.
:::

:::definition "pytorch_op_wire_format" (parent := "external_graph_bridges") (lean := "TorchLean.Op.encode")
A registered operator (`TorchLean.Op`) is written to an artifact as its codec record:
`TorchLean.Op.encode` gives the operator's tag and its implicit shapes and attributes, and
`TorchLean.Op.decode` reads a record back into an operator and rejects a malformed record. The
PyTorch, JAX and ONNX captures of `python/torchlean` write the same records, with the record
version and the operator codes of the op table `TorchLean.IR.opTable`.
:::

:::theorem "pytorch_op_wire_round_trip" (parent := "external_graph_bridges") (lean := "TorchLean.Op.decode_encode")
`Op.decode_encode`: for every {uses "pytorch_op_wire_format"}[registered operator]
`op : Σ ins outs, Op ins outs`, `Op.decode (Op.encode op) = some op`. In particular, no two
operators have the same record, and equality of erased operators is decided by comparing records.

The statement is about the codec. Parsing JSON, checking an operator's ports against the graph,
and the operator's meaning are separate.
:::

:::proof "pytorch_op_wire_round_trip"
Case analysis over the {uses "pytorch_op_wire_format"}[operator constructors]. Most cases close
by `rfl`. A constructor whose decoder reads back a checked value (an axis, a proposition, a mask,
a list of axes or a function name) uses its own round-trip lemma, and so does a constructor with an
enumerated argument, whose lemma splits that argument before `rfl`.
:::

:::definition "pytorch_graph_import" (parent := "external_graph_bridges") (lean := "TorchLean.IR.load")
`IR.load` reads the `"artifact"` of a capture document, a typed artifact of format `torchlean.ir`.
It decodes each record into a {uses "pytorch_op_wire_format"}[registered operator], checks each
reference against the port of the input that reads it, the element type of each step and the
outputs, and builds the payload of the constants under the reference runtime. It then requires the
program to give each value listed in the document's `declared_types` its declared element type and
shape, and refuses a document that names a frontend but has no `declared_types`. A document without
an artifact is refused.
:::

:::theorem "pytorch_graph_import_well_shaped" (parent := "external_graph_bridges") (lean := "TorchLean.IR.load_ok")
`IR.load_ok`: if {uses "pytorch_graph_import"}[the loader] returns `.ok (p, P)` for a document,
then `p.check .reference = .ok ()` (the structural check `TorchLean.IR.Program.check` under the
reference runtime) and `P.check p = .ok ()` (`TorchLean.IR.Program.Payload.check`).

Downstream code can therefore rely on the shape equations of an accepted program. Numerical
agreement with the captured Python model is not part of the statement: it also requires a correct
lowering of each operation and matching parameter payloads, and two different activations satisfy
the same shape check.
:::

:::proof "pytorch_graph_import_well_shaped"
The loader returns a program only after `TorchLean.IR.Artifact.load` checks it:
`TorchLean.IR.load_eq_ok` unfolds {uses "pytorch_graph_import"}[the loader] and rules out the
document without an artifact, and `TorchLean.IR.Artifact.load_ok` gives the two checks.
:::

:::theorem "pytorch_graph_import_declared" (parent := "external_graph_bridges") (lean := "TorchLean.IR.load_declared")
`IR.load_declared`: if {uses "pytorch_graph_import"}[the loader] returns `.ok (p, P)` for a
document, then the document's `declared_types` parse to a list `declared` and `p.Declares e` holds
for every `e` in it: the program gives each declared value the element type and shape declared
there. The declarations come from the capture, so the theorem detects a lowering that disagrees
with the framework's metadata, not a wrong or missing declaration.
:::

:::proof "pytorch_graph_import_declared"
`TorchLean.IR.load_eq_ok` gives the successful `TorchLean.IR.checkDeclared` of the program as
its one block, and `TorchLean.IR.checkDeclared_ok` turns it into the property of each declared
value.
:::

:::definition "pytorch_state_import" (parent := "external_graph_bridges") (lean := "TorchLean.PyTorch.readState")
The state importer reads a `torchlean.state` document, which `python/torchlean/state.py` writes
from a module's `state_dict()`, against a signature: a list of PyTorch names, each with a shape and
a scalar type, such as the float32 weights and the int64 counter of a batch norm. Tensor `i` comes
from the entry under the `i`-th name. The entries must be exactly the names, which must not repeat,
each with the dtype of its scalar type, its shape and one word per element, and every word must
decode under the scalar type's `Checkpoint.Encoding`. `TorchLean.PyTorch.loadStateDict` is the
importer at one scalar type, into the `TensorPack` of a TorchLean model.
:::

:::theorem "pytorch_state_round_trip" (parent := "external_graph_bridges") (lean := "TorchLean.PyTorch.readState_writeState")
`PyTorch.readState_writeState`: for a signature whose names have no repeats and whose every entry
is exact (decoding the encoding of every scalar returns it), and for every state `s`,
`writeState signature s >>= readState signature = .ok s`: {uses "pytorch_state_import"}[the
importer] reads back the document that `TorchLean.PyTorch.writeState` writes. The writer refuses a
signature that repeats a name, and `TorchLean.PyTorch.stateDict`, the writer at one scalar type,
also refuses a list of names whose length differs from the state's.
`TorchLean.PyTorch.loadStateDict_stateDict` is the round trip at one scalar type, and
`TorchLean.PyTorch.loadStateDict_stateDict_scalar` discharges its decoding condition for every
`TorchLean.Kernel.Scalar`.
:::

:::proof "pytorch_state_round_trip"
The writer's keys are the distinct names, so each lookup of
{uses "pytorch_state_import"}[the importer] returns the entry written under that name, and each
entry decodes back to its tensor in row-major order.
:::

# TorchLean Trust Boundaries

Throughout TorchLean we distinguish between what we've proved in Lean, what we've checked on
particular inputs and what we assume about external tools and runtimes. Lean's kernel checks the
definitions and proofs. Below we describe the assumptions we make for each part of the library and
the tests we run against other implementations.

## Levels of assurance

| Layer | Example | Assurance |
| --- | --- | --- |
| Lean theorem | graph semantics, IR shape soundness, lowered-tape backward pass | proved: checked by Lean's kernel |
| Executable checker | certificate parser, backend contract check | checked: a Lean program decides it; proved sound only where a soundness theorem is named |
| Prop-valued contract | agreement between two independent semantics | assumed: a hypothesis the caller supplies |
| FFI/native runtime | LibTorch ATen, CUDA and HIP libraries, host tensor kernels | trusted: not proved; regression suites test parts of it |
| External producer | Python, Julia, alpha-beta-CROWN | untrusted: produces artifacts Lean may check |

The last column uses these words in one sense each. A result is *proved* when a Lean theorem states
it and `#print axioms` shows no axiom beyond `propext`, `Classical.choice` and `Quot.sound`. It is
*checked* when an executable Lean procedure decided it on the given data, and *tested* when a
regression test compared outputs on fixtures. It is *assumed* when it is the hypothesis of a theorem
and *trusted* when no Lean statement covers it. An *untrusted* producer's output enters a claim only
through a Lean check. A successful command, an accepted artifact and a proof are different results,
so a correctness claim cites the applicable theorem and its hypotheses, the checker predicate, or
the native validation evidence.

### Graph semantics and control flow

Two theorem families anchor the first row. `Graph.run_ports` in `TorchLean/NN/IR/Eval.lean` proves
that entry `j` of a successful run of a graph of registered operators (`Graph.run`) is at the ports
of node `j`, so every value has the element sort and shape its node declares. It needs no
shape-check premise, because each operator is typed by its ports and `Node.eval` reads a graph input
or constant at its node's port. `Node.eval_ports` is the per-node fact behind it. These graphs are
the graph IR (`IR.Graph`, run by `Graph.run` and `Graph.eval`). Results about them are forward
statements, and the autograd theorems are about the proof-layer `Graph`. The branches and loops over
them (`IR.Flow` in `TorchLean/NN/IR/Flow.lean`) are total, with the fuel of a `while` loop a
parameter of `Flow.eval`, and their theorems are forward statements too: a `scan` of `n` equals its
body unrolled `n` times in every language, and in every language whose blocks only succeed or fail
(`Except String`), as graphs' does, `cond` equals the evaluation of every branch wherever all
branches are defined, and a `while` that stops after `k` iterations equals its body unrolled `k`
times when `k` is at most its fuel. The checker runs flows of typed programs, which also merge
conversion flags, and for them only the `scan` theorem is proved. The JAX importer decides at
capture what it can, a `scan` and a `cond` or `while` that reads only values known at capture, and
lowers it to straight-line steps, so its flows are a `cond` or `while` that it does not decide,
and a `scan` that holds one where every iteration would be imported alike, as one `Flow.scan`;
the PyTorch importer writes flows for `torch.cond`, `while_loop` and a `map` whose body does not
draw from TorchLean's generator (it unrolls one that does). Both drop what gives no
value the program returns before they write a flow (`_flow.prune`). Nothing proves either to be a
translation of the frameworks'. A flow's tangent or roundoff bound is its run in a dual language,
and `Flow.Follows.eval` in `TorchLean/NN/IR/Flow/Follows.lean` proves for every flow that wherever
that run succeeds, it tracks the flow along a filter, given that the blocks, indices and tests of
the two languages are related (`Flow.Follows`). Only the real-arithmetic language `Flow.Reals` is
proved to satisfy that: with tangents near a point (`Flow.Reals.dual_follows`), and with error
bounds under every rounding `rnd` with `|rnd z - z| ≤ err z` (`Flow.Reals.rounded_follows`), so its
flows are the ones with derivatives and roundoff bounds. FloatLib's `roundAt` is such a rounding; it
has no largest exponent, so these bounds do not cover overflow. Flows of IR graphs have neither,
because no theorem relates `Graph.tangent` or `Op.Rule.jvp?` to a derivative and none bounds the
rounding error of `Graph.eval`. `#roundoff_coverage` analyzes registered operators and tape
constructors, so it has no rows for flow nodes.

### Forward mode over an interpreter

`Dual.M` (`TorchLean/NN/Dual/Ops.lean`) runs a program over dual tensors of any interpreter, and
`autograd.Model.jetRef`, `derivativeRef` and `Dual.coefficients` give the input derivatives of a
model or program through it, the derivatives a training loss takes on an eager session, CUDA
included. Each operator's tangent is its forward rule in `IR.Tangent.rule`, the rules of
`Graph.tangent`, replayed through the interpreter (`IR.Replay.run`). No theorem relates a run of
`Dual.M` to a derivative: `TorchLean/NN/IR/TangentEval.lean` proves the nodes of single rules, and
`TorchLeanTest/Models/InputDerivatives.lean` and the PINN checks of
`TorchLeanTest/Examples/Operators.lean` compare the results with the proved host transforms
(`autograd.Model.derivative_eq`, `derivativeBackward_eq_adjoint_iteratedFDeriv`) in binary128 on
the CPU and binary64 on CUDA. On CUDA the native execution of the replayed operators is trusted as
for every other CUDA operator.

### Tape lowering and backward passes

`GraphData.toTape` in `TorchLean/NN/TypedGraph.lean` lowers a proof-carrying `Graph` to the
executable tape, with forward and backward correspondence theorems in
`TorchLean/NN/Tape/Lowering.lean` and `TorchLean/NN/Tape/Lowering/`. The backward chain ends in
`Graph.backwardDenseAll_eq_fderiv` in `TorchLean/NN/Tape/Lowering/BackwardDenseGraph.lean`:
`Tape.backwardDenseAll` on the lowered tape succeeds and returns `backpropAllCtx` of the one-hot
seed. Over `ℝ`, given a correct derivative of every node at the values the forward pass reaches
(`GraphData.FDerivCorrectAt`), the input block of that context is the adjoint of the Fréchet
derivative of the forward map. No runtime path sweeps a lowered tape. The CPU eager tape that
`Tape.apply` records is linked per node (`TorchLean/NN/Tape/Apply/Correctness.lean`) and, for
layer normalization of a matrix, by `LayerNorm.eager_backward_eq_fderiv` in
`TorchLean/NN/Norm/LayerNorm/Eager.lean`. The checked typed-graph pullback is covered end to end
by `vjpChecked_eq_fderiv` in `TorchLean/NN/TypedGraph/WithData/Checked.lean`. Both families are
about the exact tape and spec models at the given carrier. Neither says anything about `Float`
rounding, compiled code or CUDA.

### Local derivative certificates

The local rules carry certificates over `ℝ`, which `@[op_cert]` registers and `#op_certs` lists. A
`derivative` certificate says that, at the points its hypotheses name, the stored backward is the
adjoint of the Fréchet derivative of the forward in all the value inputs together.
For `igamma` and `igammac` (`Op.special`) the hypotheses hold where both arguments are positive, for
`betainc` at `(a, b, x)` with `a` and `b` positive and `x ∈ (0, 1)`, and for `zeta` at `(s, q)` with
`s > 1` and `q > 0`.
`cat` has `Op.cat_backward_eq_adjoint`, and the pullback that a custom operation supplies claims
no derivative. At kinks, `convention` certificates state the stored backward at every input.
At the samples of the attributes, `scripts/checks/Library.lean` fails when a gradient of a value
input has no `derivative` certificate, unless the operator's rule says its backward is a chosen
surrogate (`Op.Rule.surrogate`), as that of `straightThrough` does. The check takes
the exponent of `pow` frozen and live, and a live exponent is a value input too
(`Op.pow_live_backward_eq_adjoint`). For that kind, the attribute checks the statement against one
proposition, `TorchLean.DerivCert f x δ v`: the operator's forward `f` in the listed inputs is
differentiable at the point `x`, and `v`, the stored backward of `δ`, is the adjoint of its
derivative. Meta code in `TorchLean/Tensor/Op/Cert.lean` builds that proposition from the
operator's rule, and the kernel checks that the statement is it.
Every other variable of the statement must be an argument of the operator or a proposition. The
attribute rejects a proposition, a proof the operator takes included, that mentions `δ`, is `False`,
is an equation with a varying input as one side or mentions no variable, and propositions that
`simp_all` or `omega` refutes together. No theorem shows that the other premises can hold, and a
premise from which such an equation follows without being one passes. The library check counts a
certificate as covering a gradient only when it leaves every argument of the operator a distinct
variable. For the other kinds the attribute checks only that the statement mentions the operator's
rule. `op_deriv` in `TorchLean/NN/Tactic/OpDeriv.lean` proves statements of the same form for
programs outside the table. Its proofs go through Lean's kernel, so the tactic can fail on a true
goal but cannot prove a false one. No theorem bounds the rounding of a stored backward in `Float` or
`Float32`.

### Kernel capsules and backend selection

The backend planner and capsule vocabulary are documented in the
[Installation guide](https://lean-dojo.github.io/TorchLean/installation/#from-a-model-to-a-kernel).
A kernel capsule (`TorchLean.Backend.KernelCapsule`) names one registered operator (its
`Op.encode` record, attributes included), a provider and a device. It states a trust level
(`checked` or `trustedExternal`), a VJP mode and a reduction-order policy, and it carries four
contract descriptors: shape, layout, value and VJP. Each descriptor pairs a structured claim with
its evidence: a shared canonical definition, a runtime guard, a regression suite, a named trusted
boundary or not applicable. The planner selects a capsule only when its device, provider
preference, VJP mode and trust level fit the profile and each descriptor states the claim its field
advertises. The contract check (`checkContracts` in `TorchLean/NN/Backend/ContractCheck.lean`,
returning a `Contract.Check`) then confirms that no selected descriptor rests on a trusted boundary
unless the profile's assurance policy allows trusted-boundary evidence. Implementation tables may
extend a backend profile, but every capsule they offer passes through the same selection and
contract check.

The eager runtime (`Session.apply`) runs an operator's CUDA entry in `LibTorch.OpKernel.ofOp` under
a selected capsule only when the entry's own capsule names the same operator, provider and device
(`KernelCapsule.isImplementationOf`). Under a reference CPU capsule it runs the operator's rule
`Op.rule?` on the CPU tape. A backend report therefore cannot name one provider while its dispatch
branch runs another. The check compares those labels only. The entry's arithmetic, FFI code,
compiler output, driver and hardware rest on the evidence and trust level the capsule states. CUDA
primitives are registered under `Provider.libTorch`, with names such as `libtorch.matmul`. GPU
multi-head attention has one implementation, `libtorch.multihead_attention`, which composes the
forward pass and the local VJP in Lean over LibTorch numerical primitives. Scaled dot-product
attention is recorded as the scaled score product, reading the key transposed, followed by the
rest of attention (row softmax, an optional multiplier and the product with the values) under
`libtorch.attention`.

The default `libTorchCUDA` profile prefers LibTorch and keeps TorchLean's global tape. It admits
the recorded LibTorch trust boundaries of operations without CUDA parity checks. The strict
`checkedCUDA` profile rejects those untested capsules and requires runtime guards and named
regression evidence. A `checked` classification does not put LibTorch inside Lean's proof
kernel. Likewise, `KernelPlan.isUsingTrustedExternal = false` means no capsule has the
`trustedExternal` classification. It does not mean that no foreign code runs. A descriptor that
names a regression suite records which validation is required. It is neither a proof nor the stored
result of a particular test run.

### GPU admission runs

`Backend.Admission.runs` (`TorchLean/NN/Backend/Admission.lean`) records the runs of the checks of
`gpu_checks list`, one per backend, a backend being the GPU runtime with its release, such as
`HIP 7.2`, and the torch release, as the bridge reports them. There are two. On CUDA 13.0 with torch
2.13.0, an NVIDIA A100-SXM4-80GB passed 38 of 38 checks. On HIP 7.2 with torch 2.13.0, an AMD
Instinct MI355X (gfx950, ROCm 7.2.4) passed 36 of 37: the failed `numerics` check found that ROCm's
cross-entropy (`libtorch.cross_entropy`) returns zero where TorchLean's semantics give the least
subnormal number. That run refuses nothing, so ATen's cross-entropy runs on AMD GPUs, and its loss
there agrees with TorchLean's semantics only outside that subnormal tail. A run can refuse
capsules: a CUDA session (an AMD GPU is a `cuda` device too) adds its backend's refusals when it
opens, and selection doesn't use a refused capsule (`Availability.admitsCapsule`), so its operator
runs on TorchLean's generated entry (`LibTorch.OpKernel.generated`) or fails to select, with the
refusal in the message. A backend with no
run of its own warns once and takes the refusals of the runs of its runtime, `CUDA` or `HIP`. A run
records the counts of its checks and the capsules they refuse, not the capsules that passed, so a
capsule added after the run is admitted too, and admission is no record that a capsule passed.

## Lean axioms and hidden implementations

TorchLean declares no custom Lean axioms. The CUDA handle type `Buffer` is the carrier of
`TorchLean.LibTorch.BufferPointed`, an opaque `NonemptyType` in
`TorchLean/CUDA/LibTorch/Trusted.lean`, so its `Nonempty` instance comes from that value
with no asserted proposition. The instance lets compiled extern functions return buffers. It
allocates nothing and proves nothing about native memory.

Opaque definitions and executable replacements are not axioms, but an audit has to find them too.
The command below finds axioms, opaque definitions, both kinds of unchecked executable
replacement (`@[implemented_by]` and `@[extern]`) and the checked ones (`@[csimp]`):

```bash
rg -n "\\bopaque\\b|\\baxiom\\b|@\\[implemented_by|\\bextern \"|@\\[csimp" -g'*.lean' \
  TorchLean TorchLeanExamples TorchLeanTest
```

For any theorem used in a claim, `#print axioms theoremName` reports its transitive logical
dependencies. `scripts/lake.sh lint` runs the same check on every theorem of the modules under
`TorchLean/`, `TorchLeanExamples/` and `TorchLeanTest/`, private and generated theorems included,
and fails unless each depends on at most `propext`, `Classical.choice` and `Quot.sound`. The file
that runs it, `scripts/checks/Library.lean`, leaves out the root modules of the executables.

A `roundoff theorem` or `roundoff mixed theorem` declaration states the bound that the analysis
infers from the code, so its statement appears nowhere in the source, and `#check` prints it. Lean
checks the proof, but the build doesn't compare the bound with an earlier one: a change to the code
or to FloatLib's rules can loosen it without failing the build. The lint does not compare bounds
with earlier ones either.

`#roundoff_coverage` records the outcome of each route's analysis: proved, conditional, unsupported
or failed. A reference that branches on a comparison of computed scalars depends on the rounded
computation, so its outcome carries a caveat. The coverage check of `scripts/lake.sh lint` counts
the outcomes and fails on none of them, so a lower status, a larger budget or another premise or
caveat does not fail the lint.

## Prop-valued contracts

Some contracts are declared as `class ... : Prop`, `structure ... : Prop` or `def ... : Prop`. They
are not axioms, and by themselves they add no kernel assumption: a theorem that uses one holds only
when the caller supplies the fields. We count them in the trust model anyway, because public theorem
names and docs should make those assumptions visible.

The main examples:

- The CROWN passes on graphs of registered operators (`TorchLean.CROWN.Op`) are proved at any
  scalar whose endpoint operations are lawful (`LawfulBoundOps`, `LawfulNonlinearBoundOps`):
  `Op.Directed.encloses_of_run` for interval propagation and
  `CROWN.BoundRun.outputBox_encloses_of_run` for the backward CROWN output box. The forward α-CROWN
  pass is proved over `ℝ` only, by `Op.Alpha.encloses_of_run`. A backend scalar without those
  instances needs its own proof of them. The executable output-box APIs seed propagation with the
  requested input region. The forward pass `Op.outputBoxAlphaCROWN?` reassociates affine
  coefficients in the scalar's own arithmetic, so it asks for an ordered field with the evidence
  `LawfulContext α` and runs at no rounded scalar. The verification API rejects a request for
  `alphaCROWN` with an error. An exact-real transfer theorem
  alone does not justify such reassociation in binary32. The node-certificate verdict
  `TorchLean.Certificate.CROWNNode.check` decides by `FiniteArtifact.isAccepted`, and for
  linear/ReLU chains `TorchLean.Certificate.FiniteArtifact.isAccepted_graph_sound` proves the
  requested output inequalities of an artifact it accepts. The diagnostic
  `CROWNNode.replayDiagnostic` replays the forward α-CROWN pass in binary32, rounded to nearest,
  so a certificate that agrees with the replay need not enclose the graph, and agreement is not a
  safety verdict. The [Safety Verdicts](VERIFY.md#safety-verdicts) section of `docs/VERIFY.md`
  lists every public verdict and whether a theorem over `ℝ` backs it.
- `TorchLean.Lyapunov.Cert.ValidFor` is a substantive application contract: parsing endpoint
  values does not prove that they enclose the named Lyapunov function and orbital
  derivative.

## Executable replacements

`@[implemented_by]` gives a definition one logical body, which proofs and reduction see, and a
different compiled body for performance. Lean theorems are about the logical body, and applying them
to compiled results needs an argument that the two bodies agree.

The `Storage` instances of the packed `Float` and `UInt8` buffers in `TorchLean/Tensor/Storage.lean`
are built from core's `FloatArray` and `ByteArray` operations, and Lean proves the `Storage` laws
about them from core's definitions (for `FloatArray` through a private
`import all Init.Data.FloatArray.Basic`). The folds are proved equal to the array fold by
`FloatArray.foldlM_eq_foldlM_data` and `ByteArray.foldlM_eq_foldlM_data`, and the byte slice is one
`ByteArray.copySlice` call on the clamped interval, proved for all natural bounds by
`data_byteBufferAppendSlice`. What Lean does not check here is core's runtime: the C primitives
behind `FloatArray` and `ByteArray` and core's `implemented_by` loop for `foldlM`. Packed `Float`
slices and transposes run the C kernels described under [Native host tensors](#native-host-tensors),
and the regressions in `TorchLeanTest/Tensor/Storage.lean` exercise packed reads, updates, and
slices.

A `@[csimp]` theorem `@f = @fFast` also makes compiled code run `fFast`, but Lean checks that
equality, so theorems about `f` need no further agreement argument. The core tensor operations in
`TorchLean/Tensor/Rep/Pointwise.lean` take this form: the native loops and slice copies of the
constant tensor, stacking, `map`, `zipWith`, `zipWith3` and `unstack` are proved equal to their
logical definitions. The buffer operations they call on packed storage are those of the `Storage`
instances for `Float` and `UInt8` in `TorchLean/Tensor/Storage.lean`.
`TorchLean/Tensor/Factorization.lean` takes the same form: compiled code runs array functions for
Cholesky columns, the Cholesky solve and the ridge solve, and the `@[csimp]` theorems
`choleskyColumns_eq_choleskyColumnsFast`, `choleskySolve_eq_choleskySolveFast` and
`solveRidge_eq_solveRidgeFast` prove each equal to its logical definition on every scalar type with
a `Context` instance, `Float` and `Float32` included. The slot binder of generated kernels
(`Var.slot_eq_slotFast` and `Var.skip_eq_skipFast` in `TorchLean/CUDA/Kernel/Expr.lean`) and the
random draws (`sampleNat_eq_sampleNatFast` and `normal_eq_normalFast` in
`TorchLean/Tensor/Random.lean`) are `@[csimp]` theorems too, and so are the compiled paths of the
plain Lean runtime that read each input once: the bucketed scatter and its pullbacks
(`scatter_eq_scatterFast`, `scatterBackwardUpdates_eq_fast`, `scatterProdBackward_eq_fast` and
`scatterExtremumBackward_eq_fast` in `TorchLean/Tensor/Scatter.lean`, over the positions grouped by
`scatterBuckets` in a `Std.HashMap`), the one-level maps over leading axes
(`mapEach_eq_mapEachFast`, `mapLeading_eq_mapLeadingFast` and `zipEach_eq_zipEachFast` in
`TorchLean/Tensor/Fiber.lean`), the batched attention products
(`scaledProducts_eq_scaledProductsFast`), and the gather positions of the CUDA entries
(`gatherBases_eq_gatherBasesFast` in `TorchLean/NN/LibTorch/Indexing.lean`). Each is an
unconditional equality for every scalar, shape and index tensor. A `csimp` theorem acts only on
code compiled where it is in scope, so a module that calls `mapEach`, `mapLeading` or `zipEach`
without importing `TorchLean.Tensor.Fiber`, or `gatherBases` without
`TorchLean.NN.LibTorch.Indexing`, runs the logical definition: the same values at the earlier cost.
`Storage.ofFn_eq_ofFnLoop` in `TorchLean/Tensor/Storage.lean` goes the other way: `Storage.ofFn` is
the list of the values, which the kernel evaluates in one step per entry, and compiled code runs
the loop of `push` that fills a buffer of each storage, for every scalar type and length. It is
in the module that defines `Storage.ofFn`, so every caller compiles to the loop.
`TensorPack.getIdx_eq_getIdxFast` in `TorchLean/NN/TypedGraph/Idx.lean` makes compiled code read
a typed index of a tensor pack (the context of a typed graph) with `getIdxFast`, which walks the
pack's cells, where `getIdx` reads the shape list beside the pack; the two are proved equal for
every pack and index. It is in the module that defines `getIdx`, so every caller compiles to the
walk.

## Native host tensors

The public `TorchLean.Tensor` type has one row-major buffer with a certified length. `Float` uses
Lean's unboxed `FloatArray`, `UInt8` uses `ByteArray`, and other scalar types use `Array α`, whose
entries may be boxed. A flat buffer therefore does not guarantee contiguous, unboxed scalar values.
Proofs observe these representations through the ordinary `Storage.toArray` laws.

`csrc/cpu/torchlean_tensor.c` implements selected host operations:

- packed Float contiguous slices, rank-two transpose, and entrywise addition, subtraction,
  multiplication, and division in one kernel that selects the operation once per call
- the same four operations between packed `UInt8` entries, converted exactly to `Float`, and
  packed `Float` entries, in `byteFloatBufferBinary` and `floatByteBufferBinary` for the two
  operand orders
- rank-two transpose for ordinary `Array α` storage
- the rounding of every entry of a `FloatArray` to binary32 into a new array of boxed `Float32`
  values (`TensorTransfer.float32Array`, `torchlean_float32_array_of_float_array`), which
  `TensorTransfer.float32OfFloat` and so every host conversion of a binary32 session's inputs and
  datasets runs (a configured CUDA session's step uploads its inputs from binary64 instead, below).
  Its Lean model is `values.data.map Float.toFloat32`; the C loop rounds with `(float)x`, the
  conversion Lean's runtime itself uses for `Float.toFloat32`, and boxes each value with
  `lean_box_float32`. Entries with the same binary32 bits may share one box: a 256-slot table local
  to the call remembers the latest box of each slot, and an entry equal to its slot's value takes a
  reference to it. Boxes are immutable, so sharing changes no value a reader sees
- the widening of every boxed `Float32` entry of an array to binary64 into a new `FloatArray`
  (`TensorTransfer.float32Values`, `torchlean_float_array_of_float32_array`), which
  `TensorTransfer.flattenFloat32` runs, and with it the binary32 uploads that go through the
  device cache of constants and the host optimizer's reads of its state (other binary32 uploads
  read the boxes directly, below). Its Lean model is the fold that pushes `Float32.toFloat` of each
  entry; the C loop widens with `(double)x`, the conversion Lean's runtime uses for
  `Float32.toFloat`
- a bounded table of the position arrays that the CUDA index entries derive from host index data
  (`Shape.Positions.memo`, `torchlean_positions_memo`). Its Lean model is `compute ()`. The table
  returns a kept array, without running `compute`, only for an equal key, a matching owner and an
  equal `compute` closure. An owner matches when it is the same object as the owner the array was
  computed for, or an array of scalars with the same entries. A closure is equal when
  `torchlean_memo_same_value` finds the same code pointer, arity and fixed arguments, compared as
  runtime objects: constructors by tag, fields and scalar bytes, arrays, scalar arrays, strings and
  big numbers by contents, other objects by identity. Past 2^22 compared pairs the answer is
  "different", and `compute` runs. Trusted: that compiled pure code computes equal results from the
  same code and equal argument representations, and the comparison itself; the key and the owner
  only sort the table,
  so a caller's key cannot make it return another derivation's array. It holds a reference to
  every owner, key, closure and array it keeps, so none of them changes or is freed while kept
  (Lean copies a shared object before writing it). The table keeps 256 entries and 2^27 positions,
  least recently used first out

Each operation has a proof-visible Lean model, the slices and transposes in
`TorchLean/Tensor/Storage.lean` and the entrywise kernels in
`TorchLean/Tensor/Native/Pointwise.lean`.
Coordinate and buffer theorems establish the model's public tensor semantics. Compiled execution
uses `@[extern]`, so those theorems do not prove the C implementation,
Lean compiler, or machine instructions. The C code checks sizes and allocation overflow at the
FFI boundary. Regression tests compare Float exceptional cases at the bit level and stress
ordinary-array ownership with repeated rational and complex transposes.

The ordinary-array transpose consumes its input according to Lean's generated calling convention. It
transposes a uniquely owned square array in place, transfers elements from a uniquely owned
rectangular array without changing their reference counts, and retains elements when the array is
shared. Correct reference counting in those branches is part of the native runtime boundary. The C
compiler auto-vectorizes the packed Float pointwise loops. Each scalar operation stays independent,
and vectorization gives no license to reassociate reductions.

The same file implements `Checkpoint.syncPath`, the `fsync` of a file or directory by path, which
`Checkpoint.writeAtomically` runs on a checkpoint before renaming it over its destination and on
the directory after the rename. With `skipUnreadable` the sync passes over a path that the process
may not open for reading (`EACCES`, `EPERM` from `open`). `Checkpoint.readLink?` reads the target
of a symbolic link (`readlink`; none on Windows, and an `EILSEQ` error for a target that is not
UTF-8). `Checkpoint.createDirAll` runs the sync with `skipUnreadable` on the parent of every
directory of the path it is given, existing or created, and, through a symbolic link on the path,
on the parents of the link's target, which `readLink?` reads. Each is an `IO` action with no Lean
model: that a completed write survives a power loss rests on the operating system and the storage
device keeping what `fsync` reports as written. A file system that cannot sync a file of that kind
is not an error, and Windows builds sync nothing, so there a completed write promises nothing about
a power loss.

## Native host allocation

On Linux, `scripts/lean_allocator.py` builds a private mimalloc 3.4.5 object for TorchLean's
native executables and shared libraries. It checks the source archive and Lean SDK header by
SHA-256, then compiles position-independent code with initial-exec thread-local storage. This
supports both native link modes without replacing the installed Lean runtime or the allocator
used by the Lean compiler and `#eval`.

The local patch addresses a lost global purge wakeup in mimalloc 3.4.5: a collector finishing its
scan can erase a deadline that another thread publishes during the scan. With the patch, publishing
an arena deadline completes an acquire-release atomic read-modify-write even when a global deadline
is already pending. The collector consumes that global timer with an acquire-release exchange before
taking its arena snapshot. Later publications survive scan completion, and retry publication
preserves the earliest pending deadline, so expired work left by the purge budget stays eligible.
Zero is reserved for the absence of a wakeup.

Per-arena timer, purge-bitmap, and free-range operations retain their upstream ordering. Controlled
regressions exercise collection/free interleavings and check page release through ordinary
collection. Those observations and the global memory-order argument do not constitute a Lean proof
or a complete concurrency proof of mimalloc, its compiler output, or operating-system behavior.

## LibTorch GPU runtime

The native bridge is built against a CUDA torch (`-K cuda=true`) or against a ROCm torch on AMD GPUs
(`-K rocm=true`). In both builds torch's `cuda` device is the GPU, so the CUDA names below
(`TorchLean/CUDA/`, CUDA buffers and sessions) cover AMD GPUs too, and where the two runtimes differ
the text names the HIP runtime and hipRTC. Established model primitives cross the LibTorch ATen
bridge. TorchLean keeps graph recording, tape traversal, gradient accumulation policy and the
selection of local VJPs. Native forward and backward calls run with gradient recording disabled, so
they create no second LibTorch autograd graph, local or global. `VJPMode.backend` means that a
bridge routine evaluates the selected local reverse rule. It does not hand differentiation to
LibTorch. Attention advertises `VJPMode.torchLeanTape` because Lean composes its local reverse rule
as well as traversing the tape. Spectral model composition likewise stays in Lean: FFT, frequency
mixing, and inverse FFT call the library's numerical primitives.

### Buffers, ownership and calling conventions

- `csrc/libtorch/` contains the native tensor operations. The Lean boundary is under
  `TorchLean/CUDA/LibTorch/`, and its CUDA names identify the execution device and FFI ABI.
  LibTorch, its CUDA or ROCm dependencies, the compiler and the driver are outside Lean's proof
  kernel. [LibTorch Stable ABI](#libtorch-stable-abi) lists each ATen operator schema, C shim and
  other torch symbol the native library calls.
- Shape-erased tape values must match their native tensor element counts. Dimensions, indices and
  output sizes must fit the `UInt32` FFI ABI. Native guards must also check dtype, device and
  layout. The identity check `KernelCapsule.isImplementationOf` compares operator, provider and
  device, and it proves neither those native guards nor the arithmetic correct.
- Native eager CUDA buffers hold contiguous row-major LibTorch tensors in binary32, binary64,
  binary16 or bfloat16. Custom configured-binary arithmetic uses byte tensors carrying complete
  scalar encodings, including saved values and gradients on the same tape. Native model operators do
  not accept those encoded formats. Native handles and views follow LibTorch ownership: Lean
  finalizers release their tensor owners, and LibTorch decides when the device memory is freed.
  Borrowed Lean arguments use `@&`, and native calls must respect that calling convention. Both
  native and encoded interfaces must preserve their dtype and buffer-layout requirements.
- Uploads and downloads of binary32 and binary64 values and of index vectors convert on the host
  in plain loops of `csrc/libtorch/buffer.cpp` (`stage`, `download`), not ATen host copies: a
  binary64 value cast to binary32 with C's conversion, which rounds to nearest, ties to even, as
  ATen's copy kernel does, a binary32 value widened exactly, index vectors copied as 64-bit
  integers. The 16-bit formats keep ATen's rounding (`narrowed`).
- Native buffer operations are marked `@[never_extract]` where resource behavior prevents commoning
  or deletion. Effectful constructors and release calls sequence allocation and destruction. A
  `Buffer` is a copyable reference and not a linear capability, so releasing one can invalidate raw
  aliases. LibTorch tensor ownership does not prove TorchLean's handle lifetimes.
- Sparse backward and optimizer paths retain their ownership obligations for seeds, saved values,
  gradient buffers, and parameter mirrors. Lifetime and numerical regressions must exercise the
  linked LibTorch implementation under the settings used by the application.

### Conventions the bridge preserves

- The bridge must preserve TorchLean's selected local VJP conventions. These include the clamp
  derivative at the endpoints, zero at `ties = .interior` (`hardtanh_backward`), one at `.closed`
  (PyTorch 2.13's `clamp_backward`) and one half at `.split` (PyTorch 2.14's at tensor bounds;
  `Tensor.ClampTies` lists each version's rule), a totalized
  square root (`Op.sqrt .clampNegative`) whose VJP multiplies the cotangent by zero on nonpositive
  inputs, equal splitting at eager elementwise min/max ties, and the smooth logarithm surrogate
  `log(softplus(x) + epsilon)`. Delegating arithmetic does not authorize replacing those rules with
  the derivative chosen by a similarly named library operation. Piecewise differentiability theorems
  retain their domain and no-tie hypotheses.
- The CUDA entries of `Op.maximum`, `Op.minimum` and `Op.clamp` build IEEE 754-2019 maximum and
  minimum from ATen's `maximum` and `minimum`, which propagate a NaN, and settle a pair of zeros by
  a sum. Their CPU rules compute the same values. The CUDA tests compare the `maximum` and `minimum`
  pullbacks with the CPU rules bit for bit at ties, infinities, signed zeros and NaN operands. They
  compare the forward values on the finite nonzero inputs of a composite test, so the values at a
  NaN or a signed zero rest on the adapter's construction. `Op.fmax`, `Op.fmin` and `Op.remainder`
  have no CUDA entry.
- The CUDA entries of `Op.slice`, `Op.pad` and `Op.cat` (`TorchLean.NN.LibTorch.Layout`) copy words
  (ATen's `slice` and `copy_`), so their values and input pullbacks are the CPU rules' bit for bit;
  the pullback of `pad`'s value is ATen's sum, in its own order. The starts and steps they pass to
  the native calls are clamped to the axis extents, which keeps every position read. The entry of
  `Op.scatter .replace` (`LibTorch.OpKernel.scatterReplace`) copies with ATen's gather from the base
  followed by the updates, at positions the host computes from the indices, and the entry of
  `Op.cumsum` in the left fold (`LibTorch.OpKernel.cumsum`) adds one index at a time with ATen's
  `add` from `+0`, in the rule's order, so both have the CPU rules' bits, the second where ATen's
  CUDA addition rounds once to nearest; `TorchLeanTest.CUDA.Indexing` and
  `TorchLeanTest.CUDA.Layout` compare them with the CPU rules. `Op.contract`'s entry
  (`LibTorch.OpKernel.contraction`) is one batched product of the operands with their axes
  moved, adding in the product kernel's order, not the rule's left fold. `Op.pow`'s entries take
  ATen's `pow` and `log` and the ordinary pullbacks of `Numeric.powBackwardBase` and
  `Numeric.powerExponentBackward` without their range recovery, so a pullback whose intermediate
  overflows or vanishes differs from the CPU rule's there. `Op.erf` and the exact `Op.gelu` take the
  device's `erf` (CUDA's `erff` and `erf`, within two units in the last place by CUDA's
  documentation), not FloatLib's `Model.erf` of the CPU rule, which is correctly rounded where
  `Model.erfCertified` holds and within `u |erf x| + 2η` at every finite input.
  `TorchLeanTest.CUDA.Layout` compares each with the CPU rule, or for `erf` with tables, on the
  device it runs on.
- The comparisons `eq ne lt le gt ge`, the predicates `isNaN isInf isFinite` and the Boolean
  operators `logicalNot logicalAnd logicalOr logicalXor` at the scalar element run on the CUDA tape
  (`LibTorch.OpKernel.booleanEntry`) and keep their output as a node holding `1` and `0` in the
  operands' dtype (`SomeBuffer.bool`), which `select`, `maskedSoftmax`, `cast .bool` and the mask
  input of the attention operators read from the tape. They call
  the exports `torchlean_cuda_buffer_{eq,ne,lt,le,gt,ge,isnan,isinf,isfinite}` (ATen `eq.Tensor`,
  `ne.Tensor`, `lt.Tensor`, `le.Tensor`, `gt.Tensor`, `ge.Tensor`, `isnan`, `isinf`, `isfinite`,
  then `to.dtype`) and, for the Boolean operators, `eq` against zeros, the product, the maximum and
  `ne` of buffers of `1` and `0`. They rely on ATen's comparisons and classifications following IEEE
  754 (a NaN compares false, `-0` equals `+0`) in each floating-point dtype, and host operands are
  uploaded only where the upload is exact (the node's dtype, else binary64 with the node widened);
  `TorchLeanTest.CUDA.TapeData` and `TorchLeanTest.CUDA.DataOnly` compare them with the CPU session.
- A data movement at Boolean elements (`gather`, `select`, `reshape`, `permute`, `broadcast`,
  `flip`, `slice`, `cat`) runs the CUDA entry of its scalar form (`Op.scalarForm?`,
  `LibTorch.OpKernel.onBool`) on the Boolean nodes' buffers of `1` and `0` and keeps its output as a
  Boolean node. It relies on each of those entries moving the entries of its input without
  arithmetic, so that `1` and `0` reach the output unchanged; `TorchLeanTest.CUDA.TapeData`
  compares reshaped, sliced and concatenated masks with the CPU session.
- An operator whose ports are all frozen, index, Boolean or integer data and that has no device
  entry (the bitwise and integer operators, `argmax`, `argmin`, the index codecs, the comparisons
  of integer words, the data movements of words, and those of Booleans whose scalar form has no
  CUDA entry: `pad`, `sort`, a replacing `scatter`) runs on the CUDA tape through
  `LibTorch.OpKernel.dataOnly?`: its rule over binary64 on its inputs read to the host (a frozen or
  Boolean node of the tape downloaded), with no native call and no node, its outputs host data,
  since index and integer data have no device form on the CUDA tape. It relies on a session's
  frozen entries reaching the entry as the binary64 values of their binary16, bfloat16, binary32 or
  binary64 entries (`TensorTransfer.readFloatTensor`, `Buffer.toFloatArrayIO`), so a comparison
  gives the session scalar's result; `TorchLeanTest.CUDA.DataOnly` compares the outputs with the
  CPU session.
- `Op.cast` of index and integer data on the CUDA tape computes each entry on the host and uploads
  it in the session's dtype (`LibTorch.OpKernel.castUploadValue`). In binary32, binary16 and
  bfloat16 the magnitude is first rounded to odd at 53 or 24 bits, so that the upload rounds the
  integer once to the dtype, as the rule does at a scalar of that format. This relies on the upload
  rounding binary64 to binary32, binary16 and bfloat16 once, to nearest with ties to even (for the
  16-bit formats through a binary32 value rounded to odd, `narrowed` in `csrc/libtorch/buffer.cpp`),
  and on the fact that a rounding to odd with at least two more bits than the target leaves the
  second rounding equal to that of the integer (Boldo and Melquiond, 2008), which no Lean theorem
  here states;
  `TorchLeanTest.CUDA.Layout` checks integers next to ties of each dtype.
- Max pooling skips padded cells and sends each output cotangent to the first maximum in row-major
  order at ties, `0` counting above `-0` as in the IEEE 754-2019 `maximum`. NaNs propagate, with
  the last encountered NaN selected by both forward and backward (`Tensor.pool.isWinner` and
  `Tensor.poolIndices` in `TorchLean/Tensor/Window.lean`). Average pooling adds padded cells as
  zero and divides by the window cells inside the padded input when `countIncludePad` is set, and
  by those inside the input otherwise (`poolCount`). Implementation-defined accumulation order does
  not permit changing these selection or padding conventions.
- Seeded random operations must preserve the documented seeded-runtime contract or reject an
  unsupported request. Using a library RNG is not itself evidence of agreement with TorchLean's
  seed-to-value mapping.
- ATen chooses the implementations of matrix products, convolutions, reductions, FFTs, scans and
  pooling. Their capsules advertise `implementationDefined` numerical ordering. Deterministic
  execution settings are runtime requests. They establish neither the reference left fold, nor a
  particular multiply-add contraction schedule, nor bit agreement with FloatLib. Unsupported
  requests must be reported, so that none passes silently as fulfilled.

### Kernels and host steps outside ATen

- CUDA kernels written in `csrc/libtorch/torchlean.cpp`, not ATen, compute some operations:
  `axpy`, `a + b·c` rounded once by `fma`, for `Buffer.axpy` and the Adam step;
  `ordered_segments`, which folds each column of a segment in row order from its initial value in
  one thread (its kernel, `exact::segments`, is in `csrc/libtorch/exact.cpp`, in the four native
  dtypes), by addition or by the IEEE maximum or minimum of `Context.maximum` and
  `Context.minimum` (`extremum_source`), for the ordered column sums, binary16 and bfloat16 row
  scatters, scatter extrema and scan gradients; `ordered_scatter`, which folds the updates of one
  position, grouped in update order by a stable sort of the positions (`argsort.stable`), from the
  position's entry in one thread, by addition or by the same maximum or minimum, for the binary32
  and binary64 scatter-adds with deterministic reductions (`Buffer.scatterAddOuter`) and the scatter
  extrema with them (`Buffer.scatterExtremumOuter`); `scatter_extremum_outer`'s compare-and-swap
  loop, which folds each update into its entry by the same maximum or minimum when deterministic
  reductions are off; and the normalization row kernels (`batch_norm_rows`, its pullback
  `batch_norm_rows_bwd`, and `layer_norm_rows`), one block of threads a row of a batch, group,
  instance or layer normalization, whose row sums run in a fixed tree of their own (not ATen's
  order, which is implementation-defined as well; the sums of a binary32 row, forward and in the
  pullback, accumulate in binary64 and are rounded to binary32 once) and whose other operations are
  the IEEE
  operations of ATen's composite of the same normalization, rounded to the dtype after each one as
  ATen rounds
  (binary16 and bfloat16 through binary32, with the conversions written in the kernel source).
  `csrc/libtorch/kernels.cpp` compiles them with NVRTC, as it compiles the kernels of [Custom
  Tensor Computations](#custom-tensor-computations), and launches them through the CUDA driver API
  on torch's current stream. It also takes the device count, the device's free and total memory,
  its compute capability and grid limit, and device and stream synchronization from the driver.
  Their source, NVRTC, the driver and the device arithmetic are trusted. A bridge built with
  `-K rocm=true` against a ROCm torch uses hipRTC and the HIP runtime in their place, through the
  same calls (`csrc/libtorch/gpu.h`, `csrc/libtorch/compiler.h`), and they are trusted the same way.
  `TorchLeanTest/CUDA/Numerics.lean` tests both kernels on binary32 and binary64 cases whose
  results change when the product rounds first or the fold runs in another order.
- Sigmoid's value and the pullbacks of sigmoid and tanh on binary32 and binary64 CUDA buffers
  (`stable_sigmoid` and `activation_backward` in `csrc/libtorch/torchlean.cpp`) are one kernel
  each, written there (`activation_kernel`) and compiled and launched the same way: each thread
  runs, on its entry, the ATen operations of the composition that binary16, bfloat16 and host
  tensors still take, in their order and with their selections, the range repair of
  `Numeric.sigmoidTanhSlope` included. The kernel source, NVRTC and the device `exp`, `sqrt`,
  `nextafter` and `copysign`, trusted to be the functions ATen's kernels call, are trusted.
  `fused_activation_regressions` in `csrc/libtorch/tests/elementwise/regression.cpp` compares the
  words of the three with that composition, written with ATen's operators, at every pair of
  special inputs and gradients and at 65,536 seeded pairs in both formats.
- SOAP's basis order on the device (`Buffer.eigenOrder`, the export
  `torchlean_cuda_buffer_eigen_order` in `csrc/libtorch/torchlean.cpp`) is one kernel generated
  there: it folds each column's eigenvalue estimate from zero over the products
  `basis[i, j] * product[i, j]` and sorts the indices as `List.mergeSort` does with
  `fun i j => !(estimate j > estimate i)` (largest first; ties and NaNs where the merge sort leaves
  them), and that order selects the columns of SOAP's basis (`Session.soapRefreshCUDA`). The kernel
  source, NVRTC and the device arithmetic are trusted; `checkEigenOrder` in
  `TorchLeanTest/CUDA/Steps.lean` compares its order with `List.mergeSort` on estimates with ties,
  both zeros and NaNs, in binary32 and binary64. That it computes the specification's order is not
  proved.
- The range guards of the scaled batched product, attention's values pullback, `mul_div`, the
  tangent of `mul_div` and its pullback to the divisor run on the device, in kernels written in
  `csrc/libtorch/exact.cpp` and compiled and launched the same way: the flags of a scaled product
  and of the values pullback, each computed as ATen's operations of the same computation compute
  them, and
  the exact recovery of a flagged entry, its exact value over the rationals rounded once to the
  buffer's format, through binary64 intervals with directed rounding where both ends round alike and
  otherwise a fixed-point integer wide enough for every product of the format and the bundled
  rounding of `csrc/libtorch/binary.h`. No flag is read on the host. Their source, NVRTC, the driver
  and the device arithmetic are trusted; the recovered entries are tested bit for bit against the
  specification's exact replays (`Attention.replayProducts?`, `Attention.replayWeightedProducts?`,
  `Attention.replayWeightedValues?`, `Attention.replayVecBackwardCoefficientsRow?`) in binary32,
  binary64, binary16 and bfloat16, and so are the pointwise ones against `Context.mulDiv`,
  `Context.mulDivTangent` and `Context.mulDivTangentBackwardDivisor` at the host scalar
  (`TorchLeanTest/CUDA/Attention.lean`). Batch normalization's fallbacks for entries that are not
  finite (the rescaled steps of a channel row with batch statistics, along any axis, the halved
  quotient with running statistics) are kernels of the same file, decided per row or entry on the
  device; they are tested bit for bit against `Normalization.normalizedRows`, `Tensor.batchNorm`
  and `BatchNorm.runningNormalized` at the host scalar in the four formats (same file). So is the
  rescaled retry of the batch mean and variance that update the running statistics
  (`Buffer.rescaledMoments`, one kernel per update, decided per row on the device), tested bit for
  bit against the CPU session's `BatchNorm.runningStatistics` in binary32 and binary16
  (`TorchLeanTest/CUDA/Normalization.lean`).
  `TorchLeanTest/CUDA/Normalization.lean` compares the normalization kernels with the CPU rule in
  binary64 and with binary64 in the narrower dtypes, along every axis.
- The deterministic reductions and the extrema run in kernels of `csrc/libtorch/exact.cpp` too,
  compiled and launched the same way: each pass of the flat sum `Buffer.reduceSum` with
  deterministic algorithms (`exact::tree_pass`, one launch a pass of `LibTorch.reduceSumTree`'s
  schedule), the sums of `Buffer.reduceSumAxis` with deterministic algorithms (`exact::ordered`,
  the fold in order along the axis, read in place), the sums of `ordered_segments`
  (`exact::segments`), and the row maxima of `Buffer.reduceMaxByRow` and `Buffer.isMaxAbsNonfinite`
  and the extrema of `Buffer.extremumAxis` (`exact::extremum`). The extrema compare entries by a
  key of their words that increases with the value, `+0` above `-0`; a NaN counts as `-∞` in a row
  maximum and is the result of `Buffer.extremumAxis`, the NaN word with the largest bits as it is
  (not the specification's first NaN, quieted), so an extremum is one word whatever the order of
  the comparisons. A group of 32 threads exchanges its partial extrema by a shuffle, of width 32 on
  ROCm's 64-wide waves. Each sum step is ATen's sum of two values of the format (binary16 and bfloat16
  in binary32, rounded to the dtype). Their source, NVRTC, the driver and the device arithmetic are
  trusted. `TorchLeanTest/CUDA/ReduceTree.lean` checks the flat sum against `reduceSumTree` on
  fixtures, and against the schedule in the host's binary32 arithmetic on an input longer than a
  pass's 65535 blocks; `TorchLeanTest/CUDA/Numerics.lean` checks the axis sums, the column sums of
  `Buffer.broadcastToBackward`, the row maxima and the extrema along an axis on fixtures in the four
  dtypes. That they compute these specifications is not proved.
- The profiler's device marks, native-call records and counters (`TorchLean.LibTorch.Timing` and
  `nativeCounter` in `TorchLean/CUDA/LibTorch/Controls.lean`; `csrc/libtorch/controls.cpp`) are
  trusted native code and measurements, and nothing about them is proved. A mark is a timed event
  that the driver (or the HIP runtime) records on torch's current stream of a device. Its time is
  trusted to be the host clock reading `host` of the device's reference event plus the runtime's
  elapsed time from that reference to the mark, scaled by the rate of the device clock against
  the host clock: the reference is recorded with the stream synchronized, between two readings of
  `std::chrono::steady_clock`, which is trusted to be the clock of `IO.monoNanosNow`, and when
  the marks are resolved a closing reference is recorded on the device's current stream the same
  way, synchronized first; the rate is the host time between the two references over their elapsed
  time. The error a
  reading carries is the larger of the two references' windows plus, for each of its two binary32
  elapsed times in milliseconds, one unit in the last place (about two microseconds at twenty
  seconds from the reference) and the timer's documented resolution (`gpu::timer_resolution_ns`:
  about half a microsecond for CUDA's event timer, about one for HIP's). A reading without a
  closing reference is timed from its reference alone, leaves the drift out of its error and is
  flagged (`Reading.corrected`), and the profiler reports it (`Issue.uncorrected`). Trusted as
  well: that the runtime's elapsed time is the device's within that resolution, that the device
  clock runs at a constant rate against the host clock between a reference and the closing one
  (the two clocks do drift apart: about 5 parts per million on the A100 the tests run on, which
  without the rate put device intervals 15 µs before their spans about 3 s after the
  reference), and that marks on one stream complete in the order they were recorded. While a
  device has marks outstanding, each closing reference becomes its reference for the marks taken
  after it, so a reading's elapsed times run from the device's latest resolution, and a mark of
  the replaced reference that the device reached before the new one is timed on the line between
  the two, so the readings lie on one line through consecutive references. A reference is
  taken again whenever `Timing.mark` marks a device with none of its marks outstanding, and never
  for a native call, which is dropped then; each thread of a profiler capture holds one mark per
  device it anchored, taken in a span of its own, for the whole capture. No mark is taken
  inside a replay region or while the stream captures. A native call is timed from the first
  buffer its export reads to its end, so host work of the export between the two marks counts as
  device time when the stream is idle. Each thread keeps the calls it records, and `Timing.calls`
  orders those of several threads by the `std::chrono::steady_clock` reading at each call's end,
  one clock for every thread, which gives the order they ended. The counters (`Counts` in
  `csrc/libtorch/torchlean_libtorch.h`) are the calling thread's: kernels compiled and the
  compiler's time and cache hits (`kernels.cpp`), launches of generated kernels, exports run, and
  bytes copied between host and device through the bridge's copies (`host_copy`, `device_copy`,
  `copy_from_host` and the uploads of `buffer.cpp` and `torchlean.cpp`); copies that ATen makes on
  its own and single values read with `item` are not counted.
- The host optimizer steps (`Buffer.axpyHost`, `Buffer.adamStepHost`,
  `TorchLean/CUDA/LibTorch/Host.lean`) run the native code of `Buffer.axpy` and `Buffer.adamStep`
  on host tensors: the same ATen operations, run by ATen's CPU kernels, but for `axpy`, for which
  the host takes the C library's `fma` in place of the generated kernel, and the square roots of
  the Adam step, for which it takes the C library's `sqrt` (ATen 2.13's CPU `sqrt` gave a binary32
  root one unit in the last place below the correctly rounded one, which CUDA's is). The steps, as
  every native export, set the calling thread to rounding to nearest even with every exception
  masked and, on x86, subnormals kept (on other architectures the flush-to-zero controls stay the
  caller's), and restore its environment after, exception flags included. The elementwise C ABI
  harness (`csrc/libtorch/tests/elementwise`) checks the steps' words and the controls given back
  from each rounding mode with MXCSR's FTZ and DAZ bits clear and set. That they give
  the CUDA steps' words at every entry whose device word is not a NaN, and a NaN where it is one, is
  trusted: it holds when ATen's CPU and CUDA kernels round each remaining elementwise operation the
  same way (on ATen's CPU threads in their default floating-point environment), and the C library's
  `fma` and `sqrt` round once. A NaN result need not have the device's sign or payload.
  `TorchLeanTest/CUDA/HostOptimizer.lean` compares both on fixtures in the four native dtypes
  (signed zeros, subnormals, values near the largest, infinities, NaNs, and values of every scale).
- The entrywise optimizer rules on the device (`optim.Lanes.buffer`,
  `TorchLean/NN/LibTorch/Lanes.lean`): SGD, momentum SGD, AdaGrad, RMSProp, Adadelta and any
  `optim.Lanes.Rule` run the step their host update runs (`optim.Lanes.tensor`, the same Lean
  definition), with every tensor operation performed by one buffer operation in the host's order
  (`Buffer.add`, `sub`, `mul`, `div`, `scale`, `sqrt` at `.clampNegative`, and `Buffer.select` on
  the host's tests). That the device update then has the host update's words is trusted: it holds
  when each of those ATen operations rounds as IEEE 754 does in the dtype (binary16 and bfloat16
  through binary32, which rounds as the format for these operations), and when the range recovery
  of `normalizedUpdate`, the exact quotient through binary64 at the entries that the host's flags
  mark, rounds once as the host's rational recovery does. Binary64 has no wider device format, and
  a binary64 entry that loses range there takes the exact quotient of the device's exact kernel
  (`Buffer.quotientAt`, `exact::quotient` in `csrc/libtorch/exact.cpp`), trusted to round once as
  the host's recovery does. A NaN need not have the
  host's sign or payload. The eager trainer runs a rule on batches of parameters laid out as one
  flat buffer (`Buffer.flatten`, `Buffer.unflatten`, `TorchLean/CUDA/LibTorch/Flat.lean`, native
  code in `csrc/libtorch/torchlean.cpp` with the layout of `Buffer.meanUpdates`); that an
  elementwise ATen operation on the flat buffer computes at each parameter what it computes on that
  parameter alone is trusted too. `TorchLeanTest/CUDA/EntrywiseOptimizer.lean` compares both over
  three steps on fixtures in the four native dtypes, and the trainer's flat steps with the host
  update of its gradients.
- The same flat-batch runner (`Session.entrywiseBatches`) runs a stateless rule from one parameter
  list onto another (`ParamList.update`, `TorchLean/NN/Module/Auxiliary.lean`), such as Polyak
  averaging (`optim.Polyak.rule`: `p * tau + t * (1 - tau)`), which the RL agents use for their
  target networks. `RL.DQN.polyakRule_tensor` proves that the rule's host step is
  `RL.DQN.updateTarget` at every entry; that the device step has the host step's words is trusted
  on the same terms as above (the products `p * tau` and `t * (1 - tau)` and their sum, each one
  ATen operation in the dtype). `TorchLeanTest/CUDA/Auxiliary.lean` compares two updates in
  binary64 and binary32.
- Device predictors (`nn.Model.predictor`, `nn.Sequential.predictor`) evaluate a model's forward on
  a tape-free CUDA session over live parameters; they are the CUDA forward of the eager runtime and
  carry its trust, with no assumption of their own. An evaluation there and one by the host
  interpreter (`nn.Sequential.functionalCall`) agree only to the rounding of the operations each
  backend runs (reduction orders of matrix products differ); `TorchLeanTest/CUDA/Auxiliary.lean`
  checks agreement to `1e-12` in binary64 for an MLP and AlphaZero's two networks, and to `1e-9`
  in the losses of Double DQN on a convolutional Q-network.

### Runtime evidence, settings and errors

- Runtime numerical evidence must identify the LibTorch/CUDA build, device, dtype, and relevant
  precision and determinism settings. Capsule reduction metadata alone does not record those
  choices. Bit-level agreement requires evidence for the executed operations and their rounding
  sequence.
- Runtime setting and allocator memory-fraction getters return checked `IO` results across the
  native boundary, as do configuration requests. Unknown setting IDs return errors. In `IO`
  operations the bridge maps caught native out-of-memory and allocation exceptions to
  `IO.Error.resourceExhausted`, and other caught standard exceptions become IO errors. A torch
  error reaches the bridge through the Stable ABI's C shims, which keep its message and drop its
  type, so `stable.h` tells an out-of-memory error by its message: the forms of every
  `c10::OutOfMemoryError` that torch 2.13, 2.14 and 2.15 construct (in `libc10_cuda.so`, the native
  caching allocator and the `cudaMallocAsync` one, and in `libtorch_cuda.so`, a cuDNN convolution's
  workspace) and a host allocation failure. A form that a later release adds becomes a plain IO
  error. A pure buffer operation that fails ends the process with Lean's internal panic, which
  prints the message. Successful readback records runtime state and says nothing about numerical
  agreement. Builds without LibTorch (`csrc/libtorch/unavailable.c`, generated from `abi.h`) read
  zero for the device, memory, replay and profiler counters, the known settings and the memory
  fraction, take no profiler mark and record no native call, reject unknown setting IDs and every
  other IO action, configuration requests among them, and end the process at a pure buffer
  operation.

### Attention

- Attention's mathematical definition is in `TorchLean/Tensor/Layers/Attention.lean`.
  `Buffer.attention` composes matrix products and softmax in Lean and returns output plus
  probabilities. `Buffer.attentionBackward` uses Q/K/V, saved probabilities and the output cotangent
  to compose the softmax VJP and matrix products for `dQ`, `dK` and `dV`. The tape owns the saved
  buffers. There is no native attention context or fused-provider selection. Full score and
  probability matrices use quadratic memory in sequence length. Boolean masks keep zero
  contributions at blocked coordinates and zero fully blocked rows. Finite additive attention biases
  are a separate semantic operation. Lean composition depends on the numerical primitive boundary,
  and the specification theorem does not prove those native calls correct.
- Batched attention folds batch and head axes for execution and sums shared parameter cotangents
  over the batch. Its specification and typed-graph proofs describe the mathematical operation.
  Applying those results to the LibTorch execution requires the backend agreement boundary and
  numerical evidence.

### Streams, devices and 16-bit formats

- Stream ordering, asynchronous errors, synchronization and allocator behavior belong to the native
  bridge and LibTorch runtime. They need runtime validation, and neither capsule selection nor the
  Lean tape theorem establishes them.
- The CUDA bridge's `@[extern]` symbols for the 16-bit formats, the reproducible product and the
  replay are trusted native code like the rest: buffers (`torchlean_cuda_buffer_zeros_like_io`, in
  `csrc/libtorch/buffer.cpp`), arithmetic (`cast`, `mean_updates`, `reindex`, `largest_nonfinite`
  and `householder_q`, which calls ATen's `geqrf` and `linalg_householder_product`, in
  `torchlean.cpp`; PyTorch's CUDA build loads the library of these kernels on the process's first
  call of one of them, and two threads making that call at once fail, so the first `householder_q`
  call of a process factors a `1 × 1` matrix while every other caller waits), runtime controls
  (`torchlean_libtorch_compute_capability` and `torchlean_libtorch_reset_peak_memory`, which
  restarts the allocator's peak counters on every device, in `controls.cpp`), the profiler
  (`torchlean_profiler_mark`, `resolve`, `calls`, `scope` and `counter`, in `controls.cpp`) and the
  replay
  (`torchlean_replay_new`, `begin`, `finish`, `cancel`, `stats`, `launches`, `misses` and
  `set_check`, in `replay_launch.cpp`). Their Lean declarations are in
  `TorchLean/CUDA/LibTorch/Buffer.lean`, `Kernels.lean`, `Controls.lean` and `Replay.lean`.
- Devices are trusted native code too. `torchlean_libtorch_set_thread_device` (`controls.cpp`)
  selects a device for the calling thread, `torchlean_cuda_buffer_full_like` and
  `torchlean_cuda_buffer_full_like_io` (`buffer.cpp`) make a constant in a buffer's dtype on that
  buffer's device, as `torchlean_cuda_buffer_zeros_like` does, `torchlean_cuda_buffer_device` and
  `torchlean_cuda_buffer_to_device` (`buffer.cpp`) read a buffer's device and copy it to another
  with the driver's copy on a stream of the target kept for the two devices
  (`copy_between_devices` in `kernels.cpp`), which events order after the work queued on the
  source's device and before the later work of both, and every export runs on the device of the
  buffers it reads and fails on buffers of two devices (`torchlean::Operation`); a replay logs each
  call with the device selected when it was made, captures each device's calls on a stream of its
  own, and runs a copy between devices as an island. The CUDA tests compare copies byte for byte,
  check a copy's order with the work of both devices, and compare operations, a two-stage pipeline,
  training and concurrent threads on a second device with the first, every optimizer's steps on
  parameters of both devices (`TorchLeanTest/CUDA/DeviceOptimizers.lean`) with the same steps on the
  first, SOAP's steps on four threads of two devices at once with the same steps on the first device
  alone (`TorchLeanTest/CUDA/LinalgLoad.lean`, which `gpu_checks LinalgLoad.run` runs from the first
  QR factorization of its process), and a replay region on both devices with its calls run one by
  one; nothing here is proved.
- The 16-bit scalars are FloatLib's native carriers `FloatLib.Floats.Native.Half` and
  `FloatLib.Floats.Native.BFloat16`: interchange words with a proof that the word is not a NaN word
  other than the quiet NaN, so no value of either type lies outside its format. FloatLib proves
  their rounding from binary32 and binary64 words and their widening equal to its reference cast
  (`Carrier.ofFloat_eq_spec`, `Carrier.ofFloat32_eq_spec`, `Carrier.val_eq_spec`).
  `TorchLean/Tensor/HalfPrecision.lean` adds TorchLean's scalar instances, once for every layout.
  The arithmetic computes in Lean's `Float32`, whose native operations are opaque to Lean's logic,
  and rounds the result once more; that this is the correctly rounded result is not proved.
  FloatLib's tests compare it with its software formats on sampled operands, and
  `TorchLeanTest/Floats/HalfPrecision.lean` trains on the CPU in both arithmetics to the same bits.
  On CUDA these scalars are ATen `float16` and `bfloat16` tensors, whose arithmetic is
  ATen's; a device NaN of any payload reads back as the one NaN.

### Shared storage, replay and reproducible products

- A copy of a buffer that spans its whole storage shares that storage instead of cloning it (`share`
  in `csrc/libtorch/buffer.cpp`, behind `Buffer.copy` and `duplicate`), and so does a broadcast of
  such a buffer to as many entries that keeps its axes in order (`Buffer.broadcastTo`); a cast to
  the buffer's own dtype (`Buffer.cast`) returns the buffer.
  This is sound because no native operation writes into a buffer it is given: every export writes
  only tensors it allocates, pinned staging memory and error records; generated kernels take their
  inputs as `const` pointers and store only to their output; and a replay writes only into its own
  copies of outside buffers and into its value tensors, which it overwrites only when their tensor
  and storage reference counts show that no handle on them is alive. No check enforces this: it
  rests on reading each export, and an added export must keep the rule.
- The device cache of constants and masks (`constant_cache` in `csrc/libtorch/buffer.cpp`, behind
  `Buffer.ofConstantIO`, `Buffer.ofMask`, `Session.const` and `LibTorch.uploadMask`) returns, for a
  host array it has uploaded before in the same dtype on the same device, a new handle on that
  device tensor instead of uploading again. It finds an array by its address while it holds a
  reference to it, or by its entries (a hash, then a comparison of every entry). That the address
  names the entries rests on Lean's runtime: an array with more than one reference is copied, not
  changed, when it is updated, and the cache's reference keeps it from being freed and its address
  reused. Sharing the tensor is sound by the rule above. Inside a replay region the cache is not
  used: a replay stages each call's array as it stages every upload (below). Bounded at 512 entries
  and 256 MiB, least recently used first out, except that the newest entry stays even above
  256 MiB; a dropped entry is uploaded again at its next call.
- Index vectors (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`) and masks reach the device as
  host uploads of a Lean `Array` of small naturals or Booleans (`upload_naturals`), both vectors of
  an outer sum through the device cache of constants above (`cached_naturals`), which a replay
  stages as it stages the values of a `FloatArray` (`replay::staging`), so these
  exports read no index on the host and are replayable. Positions derived from index data that do
  not change are the same array at every call (`Shape.Positions.memo`), which the cache finds by
  its address. The one exception, a binary16 or bfloat16
  scatter-add with deterministic reductions, reads the positions on the host and refuses the
  region.
- A replay fills an upload's staging tensor from the call's host array at each replay, except
  when the staging copies words without floating-point arithmetic (binary32 boxes into binary32,
  a `FloatArray` into binary64, naturals into 64-bit integers; `exact_staging`) and the array is
  the one whose words the staging holds (`Upload::staged` in `replay_log.h`): the replay keeps a
  reference to that array, so by the same rule of Lean's runtime the array has not changed. A
  bound dataset's sample is then copied to the device from the staging tensor at every replay, but
  read on the host again only when another array has been staged in its place, or after a capture,
  which drops the reference. The reference is marked for sharing when the replay is shared between
  threads or persistent, and Lean's traversals of the replay visit it. The wait for the previous
  replay before the uploads is kept either way.
  Binary32 tensors that are not constants are uploaded from their boxed values
  (`Buffer.ofBinary32ArrayIO`, `upload_binary32`, a third kind of host array in the staging), read
  with `lean_unbox_float32`; a binary32 buffer gets the words an upload of the widened `FloatArray`
  gets, signaling NaNs quieted as that round trip quiets them, and other dtypes round the widening.
  The equality holds in the default floating-point environment (round to nearest, no flushing of
  subnormals, NaNs propagated rather than replaced by the default NaN); a caller that changes the
  host's controls can see the widened path differ: on x86 a DAZ the caller set applies to the
  widening that a constant upload does in Lean code before the export's `HostFloatMode` clears it,
  and on AArch64 `HostFloatMode` does not reset FZ or DN. A replay stages its uploads in the host
  floating-point environment of an export (`HostFloatMode`), as an eager upload does.
- A configured CUDA session hands the samples of `Trainer.Session.step` to the trainer's step in
  binary64 (`Trainer.Runner.Batch.binary64`, `ScalarTrainer.Inputs.binary64`), and the step uploads
  each value input from its binary64 values (`TensorTransfer.toSomeBufferOfBinary64`,
  `Session.inputBinary64`): for a scalar with `TensorTransfer.deferredInitial` (binary32, binary64)
  and no other compute dtype with `Buffer.ofFloatArrayIO`, which rounds each value once to the
  scalar's dtype, and otherwise through the host conversion (`TensorTransfer.ofFloatTensor`) as
  before. That this gives the words of uploading the conversion is the trusted claim
  `deferredInitial` states, the one the initial values of parameters (`Param.Residency.source`)
  already rest on: tested (`TorchLeanTest/CUDA/Replay.lean` `checkBinary64Uploads`, NaN payloads,
  signed zeros, subnormals, ties and overflow; `TorchLeanTest/CUDA/BatchStep.lean`
  `checkBinary64Batch`, the losses and parameters of three steps), not proved, in the default
  floating-point environment: the upload rounds under `HostFloatMode`, the host conversion in the
  caller's environment. A bound dataset (`Session.bind`) is converted to the scalar once and its
  samples are uploaded from that tensor as before, so its uploads keep the staging shortcut of
  replays above; a replay is kept per form of the value inputs (`ScalarTrainer.Replays`).
- With `replay := true` in `Session.Config` (off by default), a CUDA training step after the first
  of its batch size replays the native calls of its samples and their mean as CUDA graphs, or HIP
  graphs in a ROCm build (`TorchLean/CUDA/LibTorch/Replay.lean`; `csrc/libtorch/replay.cpp`,
  `replay_capture.cpp`, `replay_launch.cpp`), one replay per batch size, per whether the loss is
  read and per form of the samples' value inputs, at most `ScalarTrainer.Replays.capacity` of them
  kept, and after each step only as many as hold at most `Session.Config.replayBytes?` bytes of
  device memory together, the step's own replay
  excepted (`ScalarTrainer.step`, `Replay.Stats.deviceBytes`). A replayed region is trusted to
  compute what its logged calls compute: each captured kernel must compute, on inputs with the same
  bits, dtypes, sizes and storage, what it computes when launched alone, and each export marked
  replayable, the bridge's or a downstream library's, must meet the rules in
  `csrc/libtorch/torchlean_libtorch.h`. A step whose replay's guards miss records its samples again,
  so host effects of a forward can repeat. Buffer updates (`Ops.updateBuffers?`) do not repeat:
  inside a region each write is noted with its undo (`Session.regionWrites`), and when the
  region's results do not stand the writes are undone, the last first, before the step records
  again (`Session.endRegionWrites`); an update handed to a buffer sink inside a region stops the
  recording, and the step runs again without one (`Session.noteBufferUpdate`). The CUDA tests compare replays with the same calls run
  one by one, `Replay.setCheck` (or `TORCHLEAN_REPLAY_CHECK=1`) checks the first replay of every
  capture that way at run time, and `TORCHLEAN_REPLAY=0` turns replays off. Nothing about the replay
  is proved.
- The reproducible matrix product (`Session.Config.reproducibleMatmul`,
  `LibTorch.setReproducibleMatmul`) is a process-wide switch, read once by each recording of a
  CUDA tape node and each CUDA optimizer step and passed to `Buffer.bmm`, so that a node's
  pullback uses the product of its recording. Its kernels are generated in Lean and
  proved to write `FloatLib.Numerics.BlockedDot.kernelEntry` under the contracts of the
  emitted source; that the device computes each fused multiply-add and addition as IEEE 754
  rounds them is trusted and tested, and the sign and payload of a NaN entry are not fixed.
- Convolutions as matrix products of their windows (`Session.Config.reproducibleConv`,
  `LibTorch.setReproducibleConv`, `TorchLean.LibTorch.ConvWindows`) are a process-wide switch too,
  read when a convolution is recorded.
  The entry they are meant to compute is `TorchLean.Tensor.conv` in the schedule `.reproducible`,
  `kernelEntry` on a window and a kernel row, and `TorchLean.Tensor.conv_reproducible_eq` proves
  it the convolution over a commutative semiring.
  That `Buffer.convWindows` copies the windows, that the products are the reproducible product
  on them, and that `Buffer.convWindowsBackward` adds the windows' cotangents to the input in the
  order of the kernel offsets, is native code, tested word for word against the host
  (`TorchLeanTest/CUDA/ConvWindows.lean`), not proved. The bias gradient is ATen's sum.
- OCP MX tensors (`TorchLean.LibTorch.MX`) are decoded and converted by native code that looks up
  tables Lean computes from FloatLib's `OCP.MX.Standard`: the value of each element code and scale
  code, and `Element.quantize` at each breakpoint and between each two, for each sign bit. That for
  one sign bit the conversion is constant between the breakpoints isn't proved. The byte layout, the scale selection of the
  specification's §6.3 and the NaN block are native code. Both operations are compared with FloatLib
  on every code and at every breakpoint (`TorchLeanTest/CUDA/MX.lean`).
- `Trainer.Session.forOptimizerValues` (`TorchLean/NN/Trainer/Session.lean`) reads the state of an
  optimizer that updates on a GPU back from its native buffers (`LibTorch.Buffer.toFloatArrayIO`),
  each value widened to binary64, and the step counts as binary64 values, exact below `2 ^ 53`.
  That these are the values the next update reads is trusted as the download is; no theorem is
  about this reader.

## LibTorch Stable ABI

The native bridge reaches torch through the LibTorch Stable ABI of torch 2.13, except for one file.
Every source but `unstable.cpp` is compiled with `TORCH_TARGET_VERSION` set to 2.13 and includes
from torch only the Stable ABI's headers. They call
each ATen operator through `torch_call_dispatcher` by its schema: `aten<"name.overload">(...)` in
`stable.h` reads the operator's schema from the generated table `schemas.h` at compile time and
boxes the arguments that schema declares. Everything else they need from torch goes through C shims.
`unstable.cpp` is compiled against torch's C++ API and holds what the Stable ABI cannot express: the
process-wide backend settings, the CUDA caching allocator's statistics, limits, stream records and
capture pools, and the identity of tensors and storages that a replay checks. Python is not
an option for them, because the Lean executables load the bridge without an interpreter. The
Dispatcher Schemas, C Shims and Unstable Remainder lists record exactly what the built library
names in torch. Operators Behind C Shims lists the operators that those shims run in turn.

- Minimum version: torch 2.13 for every entry. The build refuses an older LibTorch, and the library
  imports C shims first present in torch 2.13. The generated operator headers of torch 2.13, 2.14
  and 2.15 declare every schema below verbatim, and these releases export every C shim and unstable
  symbol below. A library built against torch 2.13 has run the CUDA tests against the torch 2.13 and
  2.15 runtimes without a rebuild (`csrc/libtorch/README.md` says which), and against torch 2.14
  only these static checks have run.
- `scripts/checks/libtorch_abi.py` checks the lists. `scripts/lake.sh lint` checks that the sources'
  operator keys are the table's, the table is the schema list, the one call of the dispatcher is
  `call` in `stable.h`, with the names of an operator key, every C shim the stable sources name is
  in the shim list, and they include only Stable ABI headers. The build also checks that the
  generated operator headers of the LibTorch it builds against declare each schema under Dispatcher
  Schemas and Operators Behind C Shims verbatim (`--torch`), that the built library names exactly
  the table's operators and no other `aten::` operator, imports exactly the listed C shims, imports
  from torch nothing else but the unstable remainder, apart from functions of the C++ standard
  library (next item), and does not link the CUDA runtime (`--library`), and that the LibTorch
  defines every torch symbol the library imports (both options). `--torch` and `--library` on a
  later release's package check that release.
- The library imports five functions of the C++ standard library without a symbol version:
  `std::__cxx11::basic_stringbuf::str` (both overloads), the default constructors of
  `std::__cxx11::basic_stringstream` and `std::__cxx11::basic_ostringstream`, and
  `std::__throw_bad_array_new_length`. `libtorch.so` of torch 2.13, 2.14 and 2.15 exports its own
  copies of them besides `libstdc++.so.6`, and comes first among the library's dependencies, so they
  bind to torch's copies, which are the standard library's code as torch's compiler built it.
- A CUDA build of the library does not link the CUDA runtime, and calls one of its functions without
  an import: after a capture that an operation refused, `replay_capture.cpp` looks
  `cudaGetLastError` up with `dlsym` in the dependencies of torch's `libc10_cuda.so` and calls it,
  to clear the error torch's own runtime calls left, which torch's check after its next kernel
  launch would otherwise report. `libtorch_abi.py` does not see this call. A ROCm build calls
  `hipGetLastError` of the HIP runtime it links instead (`take_runtime_error` in
  `csrc/libtorch/gpu.h`).
- A scalar operand is a CPU 0-dim tensor of type `scalar_operand`, which ATen's CUDA kernel of an
  operator with a device check rejects beside CUDA tensors. `stable.h` accepts it only as an
  argument of an operator in the table's list `no_device_check`, which `libtorch_abi.py --write`
  generates from the operators under Dispatcher Schemas and Operators Behind C Shims that
  torchgen's declarations mark `device_check: NoCheck`, so passing one to any other operator does
  not compile. Nor does passing one at a parameter with an alias annotation (`Tensor(a)`,
  `Tensor(a!)`), which the operator writes or returns a view of. A thread keeps every scalar operand
  it makes, by the bits of its value and its dtype, and passes the same tensor to its later calls
  with that value and dtype (`detail::kept_operand`, at most 256 at a time per thread). That relies
  on no call writing an operand: the alias rule keeps operators from it, and the four calls that
  take an operand's tensor out of its type (`conv_pool.cpp`, `torchlean.cpp`) pass it to
  `eq.Tensor`, which only reads it. `add` and `sub` pass theirs to `subtract.Tensor`, which calls
  `sub.Tensor`, and `stable.h` asserts that the list holds `sub.Tensor`. With a pip package, which
  has those declarations beside it, `--torch` checks the list against the release's. An SDK
  without them leaves the list unchecked.
- The Stable ABI of torch 2.13 to 2.15 has no C shim that reads whether a tensor requires gradients.
  No tensor the bridge makes does: no listed schema or C shim takes `requires_grad` or sets the
  flag, and every entry point that Lean calls computes with grad mode off.
  `torchlean_cuda_buffer_of_handle`, which only the native tests call, computes with the caller's
  grad mode, so a native test checks that a tensor it boxes doesn't require gradients.

### Dispatcher Schemas

Each ATen operator schema the bridge calls through the dispatcher, exactly as torch's generated
operator headers declare it.

- `empty.memory_format(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`,
  `empty_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None,
  bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`, `zeros(SymInt[] size, *,
  ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) ->
  Tensor`, `zeros_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`, `ones(SymInt[]
  size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None)
  -> Tensor`, `ones_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor`,
  `fill_.Tensor(Tensor(a!) self, Tensor value) -> Tensor(a!)`, `zero_(Tensor(a!) self) ->
  Tensor(a!)`: new tensors and fills, for results, scratch space, constants and masks.
- `clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor`, `contiguous(Tensor(a) self,
  *, MemoryFormat memory_format=contiguous_format) -> Tensor(a)`, `copy_(Tensor(a!) self, Tensor
  src, bool non_blocking=False) -> Tensor(a!)`, `to.dtype(Tensor(a) self, ScalarType dtype, bool
  non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`,
  `to.dtype_layout(Tensor(a) self, *, ScalarType? dtype=None, Layout? layout=None, Device?
  device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat?
  memory_format=None) -> Tensor(a)`: owned contiguous copies of results and views, copies into a
  given buffer, dtype conversions, and transfers between the host and the selected device.
- `expand(Tensor(a) self, SymInt[] size, *, bool implicit=False) -> Tensor(a)`, `expand_as(Tensor(a)
  self, Tensor other) -> Tensor(a)`, `narrow(Tensor(a) self, int dim, SymInt start, SymInt length)
  -> Tensor(a)`, `permute(Tensor(a) self, int[] dims) -> Tensor(a)`, `reshape(Tensor(a) self,
  SymInt[] shape) -> Tensor(a)`, `select.int(Tensor(a) self, int dim, SymInt index) -> Tensor(a)`,
  `slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) ->
  Tensor(a)`, `squeeze.dim(Tensor(a) self, int dim) -> Tensor(a)`, `transpose.int(Tensor(a) self,
  int dim0, int dim1) -> Tensor(a)`, `unsqueeze(Tensor(a) self, int dim) -> Tensor(a)`,
  `view(Tensor(a) self, SymInt[] size) -> Tensor(a)`: views that give a flat row-major buffer the
  shape an operation needs, for broadcasts, permuted and transposed axes, sub-ranges (strided
  along every axis in `Buffer.stridedSlice` and `Buffer.stridedEmbed`, the entries of `Op.slice`,
  `Op.pad` and `Op.cat`), single entries, and unit axes added or removed.
- `as_strided(Tensor(a) self, SymInt[] size, SymInt[] stride, SymInt? storage_offset=None) ->
  Tensor(a)`, `diagonal(Tensor(a) self, int offset=0, int dim1=0, int dim2=1) -> Tensor(a)`,
  `unfold(Tensor(a) self, int dimension, int size, int step) -> Tensor(a)`, `view.dtype(Tensor(a)
  self, ScalarType dtype) -> Tensor(a)`, `resolve_neg(Tensor(a) self) -> Tensor(a)`: views for a run
  of a storage by its offset (the buffers of one storage that running means update together), the
  diagonal of a triangular factor, the windows of a convolution, the bits of a tensor as integers or
  bytes (the round-to-odd step of conversions to the 16-bit formats, and a replay's first check),
  and a tensor without lazy negation.
- `geqrf(Tensor self) -> (Tensor a, Tensor tau)`, `linalg_householder_product(Tensor input,
  Tensor tau) -> Tensor`: the Householder QR factorization of SOAP's preconditioner bases, in the
  two steps of `linalg_qr`, whose `str` mode the dispatcher call cannot pass.
- `logical_and_(Tensor(a!) self, Tensor other) -> Tensor(a!)`: the in-place conjunction of the
  masks a running mean's update selects its form by.
- `cat(Tensor[] tensors, int dim=0) -> Tensor`, `stack(Tensor[] tensors, int dim=0) -> Tensor`,
  `flip(Tensor self, int[] dims) -> Tensor`, `repeat_interleave.Tensor(Tensor repeats, *, SymInt?
  output_size=None) -> Tensor`: joining buffers along an axis, reversing axes (`Op.flip`'s entry,
  `Buffer.flip`, and the reverse scans of backward passes) and repeating entries by counts (the
  frontier of tree expansion).
- `searchsorted.Tensor(Tensor sorted_sequence, Tensor self, *, bool out_int32=False, bool
  right=False, str? side=None, Tensor? sorter=None) -> Tensor`: the place of each scaled element of
  an OCP MX conversion among the breakpoints of the element format.
- `index_select(Tensor self, int dim, Tensor index) -> Tensor`, `index_copy_(Tensor(a!) self, int
  dim, Tensor index, Tensor source) -> Tensor(a!)`, `gather(Tensor self, int dim, Tensor index, *,
  bool sparse_grad=False) -> Tensor`, `scatter.src(Tensor self, int dim, Tensor index, Tensor src)
  -> Tensor`, `scatter_.src(Tensor(a!) self, int dim, Tensor index, Tensor src) -> Tensor(a!)`,
  `scatter_add_(Tensor(a!) self, int dim, Tensor index, Tensor src) -> Tensor(a!)`,
  `masked_fill.Tensor(Tensor self, Tensor mask, Tensor value) -> Tensor`, `where.self(Tensor
  condition, Tensor self, Tensor other) -> Tensor`, `argsort.stable(Tensor self, *, bool stable,
  int dim=-1, bool descending=False) -> Tensor`: selection by index tensors and masks, for
  gathers and scatters at the positions `base[i] + rest[j]` that the device forms from two uploaded
  vectors (`Buffer.gatherOuter`, `Buffer.scatterAddOuter`), with accumulation for repeated
  positions (with deterministic reductions, a stable sort of the positions groups each position's
  updates in update order for an ordered fold), the top-k mask (the first k positions of the
  stable ascending sort of the negated row, NaN last and ties in index order), the tie counts of the scatter extremum pullback
  (`Buffer.scatterExtremumOuterBackward`), one-hot rows, masked fills and the elementwise choice
  between two tensors.
- `abs(Tensor self) -> Tensor`, `cos(Tensor self) -> Tensor`, `cosh(Tensor self) -> Tensor`,
  `erf(Tensor self) -> Tensor`,
  `exp(Tensor self) -> Tensor`, `expm1(Tensor self) -> Tensor`, `log(Tensor self) -> Tensor`,
  `log1p(Tensor self) -> Tensor`, `neg(Tensor self) -> Tensor`, `reciprocal(Tensor self) ->
  Tensor`, `sin(Tensor self) -> Tensor`, `sinh(Tensor self) -> Tensor`, `sqrt(Tensor self) ->
  Tensor`, `tanh(Tensor self) -> Tensor`:
  unary elementwise functions, both the buffer API's elementwise operations and parts of the
  activations, losses, normalizations and optimizer steps the bridge composes (`erf` is the
  device's error function, not FloatLib's `Model.erf` of the CPU rule, and so is the exact GELU
  composed from it).
- `mul.Tensor(Tensor self, Tensor other) -> Tensor`, `mul_.Tensor(Tensor(a!) self, Tensor other) ->
  Tensor(a!)`, `div.Tensor(Tensor self, Tensor other) -> Tensor`, `pow.Tensor_Tensor(Tensor self,
  Tensor exponent) -> Tensor`, `maximum(Tensor self, Tensor other) -> Tensor`, `maximum.out(Tensor
  self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)`, `minimum(Tensor self, Tensor other) ->
  Tensor`, `minimum.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)`, `fmax(Tensor
  self, Tensor other) -> Tensor`, `fmin(Tensor self, Tensor other) -> Tensor`,
  `copysign.Tensor(Tensor self, Tensor other) -> Tensor`, `nextafter(Tensor self, Tensor other) ->
  Tensor`, `frexp.Tensor(Tensor self) -> (Tensor mantissa, Tensor exponent)`, `ldexp.Tensor(Tensor
  self, Tensor other) -> Tensor`: elementwise arithmetic of two tensors, a scalar operand being a
  0-dim CPU tensor as a `Scalar` overload's wrapped number is, with in-place and `out=` forms that
  update fresh workspaces, `pow` for the buffer API's power, and `frexp`, `ldexp`, `nextafter` and
  `copysign` for exact power-of-two scaling and the last-place and sign repairs of the optimizer and
  activation rules.
- `eq.Tensor(Tensor self, Tensor other) -> Tensor`, `ge.Tensor(Tensor self, Tensor other) ->
  Tensor`, `gt.Tensor(Tensor self, Tensor other) -> Tensor`, `le.Tensor(Tensor self, Tensor other)
  -> Tensor`, `lt.Tensor(Tensor self, Tensor other) -> Tensor`, `ne.Tensor(Tensor self, Tensor
  other) -> Tensor`, `isfinite(Tensor self) -> Tensor`, `isinf(Tensor self) -> Tensor`,
  `isnan(Tensor self) -> Tensor`, `signbit(Tensor self) -> Tensor`, `logical_and(Tensor self, Tensor
  other) -> Tensor`, `logical_not(Tensor self) -> Tensor`, `logical_or(Tensor self, Tensor other) ->
  Tensor`: comparisons, IEEE 754 class tests and Boolean logic, for the masks of piecewise rules and
  their derivatives, for NaN, infinities and signed zeros, and for the buffer API's `lt`, `le`,
  `gt` and `ge`.
- `bitwise_and.Tensor(Tensor self, Tensor other) -> Tensor`, `bitwise_right_shift.Tensor(Tensor
  self, Tensor other) -> Tensor`, `bitwise_xor.Tensor(Tensor self, Tensor other) -> Tensor`: the
  64-bit SplitMix mixing behind the seeded random operations (`uniform`, `bernoulli` and `dropout`).
- `sum(Tensor self, *, ScalarType? dtype=None) -> Tensor`, `sum.dim_IntList(Tensor self, int[1]?
  dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor`, `amax(Tensor self, int[1] dim=[],
  bool keepdim=False) -> Tensor`,
  `all(Tensor self) -> Tensor`, `any(Tensor self) -> Tensor`, `any.dim(Tensor self, int dim, bool
  keepdim=False) -> Tensor`, `argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor`,
  `cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor`, `softmax.int(Tensor self, int
  dim, ScalarType? dtype=None) -> Tensor`: reductions of a tensor or along an axis (sums, the
  largest of the integer tie counts that `count_bound` reads, Boolean tests and the index of a
  maximum), prefix sums, and softmax along rows.
- `bmm(Tensor self, Tensor mat2) -> Tensor`, `convolution(Tensor input, Tensor weight, Tensor? bias,
  SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding,
  SymInt groups) -> Tensor`, `convolution_backward(Tensor grad_output, Tensor input, Tensor weight,
  SymInt[]? bias_sizes, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed,
  SymInt[] output_padding, SymInt groups, bool[3] output_mask) -> (Tensor, Tensor, Tensor)`,
  `avg_pool2d(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, bool
  ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor`,
  `avg_pool2d_backward(Tensor grad_output, Tensor self, int[2] kernel_size, int[2] stride, int[2]
  padding, bool ceil_mode, bool count_include_pad, int? divisor_override) -> Tensor`,
  `avg_pool3d(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0, bool
  ceil_mode=False, bool count_include_pad=True, int? divisor_override=None) -> Tensor`,
  `avg_pool3d_backward(Tensor grad_output, Tensor self, int[3] kernel_size, int[3] stride, int[3]
  padding, bool ceil_mode, bool count_include_pad, int? divisor_override) -> Tensor`,
  `max_pool2d_with_indices(Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0,
  int[2] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)`,
  `max_pool2d_with_indices_backward(Tensor grad_output, Tensor self, int[2] kernel_size, int[2]
  stride, int[2] padding, int[2] dilation, bool ceil_mode, Tensor indices) -> Tensor`,
  `max_pool3d_with_indices(Tensor self, int[3] kernel_size, int[3] stride=[], int[3] padding=0,
  int[3] dilation=1, bool ceil_mode=False) -> (Tensor, Tensor)`,
  `max_pool3d_with_indices_backward(Tensor grad_output, Tensor self, int[3] kernel_size, int[3]
  stride, int[3] padding, int[3] dilation, bool ceil_mode, Tensor indices) -> Tensor`: ATen's
  kernels for batched matrix products, for convolutions forward, transposed and backward, and for
  2-D and 3-D average and max pooling and their backward passes.
- `fft_rfft(Tensor self, SymInt? n=None, int dim=-1, str? norm=None) -> Tensor`,
  `view_as_real(Tensor(a) self) -> Tensor(a)`, `view_as_complex(Tensor(a) self) -> Tensor(a)`,
  `imag(Tensor(a) self) -> Tensor(a)`, `_fft_c2r(Tensor self, int[] dim, int normalization, SymInt
  last_dim_size) -> Tensor`: the real FFT and its inverse. `_fft_c2r` is the operator inside
  `fft_irfft`, called directly because `fft_irfft` takes its normalization as a `str`, which the
  torch 2.13 dispatcher leaks. `libtorch_abi.py --torch` checks a release's operator headers for a
  change to its schema.

### C Shims

Each C function of torch's shim headers that the library imports: `torch/csrc/stable/c/shim.h`,
`torch/csrc/inductor/aoti_torch/c/shim.h` and its generated
`torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h`. `stable.h` and the sources name some, and
the inline code of torch's stable headers calls the rest. `torch_call_dispatcher`, the list
functions, `torch_get_const_data_ptr`, `torch_get_mutable_data_ptr` and
`aoti_torch_aten_subtract_Tensor` are present from torch 2.10, `torch_dtype_float8_e8m0fnu` and
`torch_dtype_float4_e2m1fn_x2` from 2.11, `torch_new_stable_ivalue`, `torch_delete_stable_ivalue`
and the two message functions from 2.13, and the others in earlier releases.

- `torch_call_dispatcher`, `torch_new_stable_ivalue`, `torch_delete_stable_ivalue`,
  `torch_new_list_reserve_size`, `torch_list_push_back`, `torch_list_size`, `torch_list_get_item`,
  `torch_delete_list`: the boxed call of every schema above, with torch-allocated payloads for
  present optional arguments and lists for list arguments, which the dispatcher takes over.
  `stable.h` frees them itself when a later argument of the call fails to box.
- `torch_exception_get_what`, `torch_exception_get_what_without_backtrace`: the message of a failed
  C call, which `stable.h` throws without the backtrace and torch's inline error check also prints,
  with the backtrace, to standard error.
- `aoti_torch_new_tensor_handle`, `aoti_torch_delete_tensor_object`, `aoti_torch_is_defined`,
  `aoti_torch_get_dim`, `aoti_torch_get_numel`, `aoti_torch_get_size`, `aoti_torch_get_sizes`,
  `aoti_torch_get_dtype`, `aoti_torch_dtype_element_size`, `aoti_torch_get_device_type`,
  `aoti_torch_get_device_index`, `aoti_torch_is_contiguous`, `torch_get_const_data_ptr`,
  `torch_get_mutable_data_ptr`: the ownership of a tensor handle, the metadata the bridge's guards
  check, and the data pointers of uploads, downloads and kernel launches, as `torch::stable::Tensor`
  reads them.
- `aoti_torch_dtype_bfloat16`, `aoti_torch_dtype_bool`, `aoti_torch_dtype_complex128`,
  `aoti_torch_dtype_complex32`, `aoti_torch_dtype_complex64`, `aoti_torch_dtype_float16`,
  `aoti_torch_dtype_float32`, `aoti_torch_dtype_float64`, `aoti_torch_dtype_float8_e4m3fn`,
  `aoti_torch_dtype_float8_e4m3fnuz`, `aoti_torch_dtype_float8_e5m2`,
  `aoti_torch_dtype_float8_e5m2fnuz`, `aoti_torch_dtype_int16`, `aoti_torch_dtype_int32`,
  `aoti_torch_dtype_int64`, `aoti_torch_dtype_int8`, `aoti_torch_dtype_uint16`,
  `aoti_torch_dtype_uint32`, `aoti_torch_dtype_uint64`, `aoti_torch_dtype_uint8`,
  `torch_dtype_float8_e8m0fnu`, `torch_dtype_float4_e2m1fn_x2`, `aoti_torch_device_type_cpu`,
  `aoti_torch_device_type_cuda`, `aoti_torch_device_type_meta`, `aoti_torch_device_type_mps`,
  `aoti_torch_device_type_privateuse1`, `aoti_torch_device_type_xpu`,
  `aoti_torch_memory_format_contiguous_format`: the runtime's codes for every dtype and device type
  and for the contiguous memory format, which torch's conversions of `ScalarType`, `DeviceType` and
  `MemoryFormat` values switch over.
- `aoti_torch_create_tensor_from_blob`, `aoti_torch_scalar_to_tensor_float64`,
  `aoti_torch_scalar_to_tensor_int64`, `aoti_torch_item_bool`, `aoti_torch_item_int64`: host views
  of Lean-owned memory for uploads and downloads, the 0-dim CPU tensors that stand for scalar
  operands, and the values of one-element tensors.
- `aoti_torch_aten_subtract_Tensor`, `aoti_torch_aten_pad`: floating-point addition and subtraction
  (`subtract.Tensor`, whose `alpha` is a `Scalar`, which the dispatcher rejects) and zero padding
  (`constant_pad_nd` takes a `Scalar` value, and `pad` a `str` mode), through torch's generated C
  shims, which take those arguments as C values.
- `aoti_torch_create_cuda_guard`, `aoti_torch_delete_cuda_guard`,
  `aoti_torch_get_current_cuda_stream`, `aoti_torch_grad_mode_is_enabled`,
  `aoti_torch_grad_mode_set_enabled`: the CUDA device guard around calls on the selected device,
  torch's current stream, on which the generated kernels launch, and the grad mode that every entry
  point running a torch operation turns off; the entry points that read or set only the bridge's
  own state (a buffer's dtype and device, the thread's device, a setting) run none.
- `aoti_torch_cuda_guard_set_index`: the device of a running operation, which the first buffer it
  reads moves its guard to.
- `aoti_torch_get_storage_size`, `aoti_torch_get_storage_offset`, `aoti_torch_get_strides`,
  `aoti_torch_get_data_ptr`: the bytes of a tensor's storage and where a tensor lies in it, by which
  a copy shares a buffer that spans its whole storage, running means find the buffers of one
  storage, and a replay accepts an outside buffer.
- `aoti_torch__reinterpret_tensor`: the view of a contiguous tensor at other sizes with contiguous
  strides, the view `reshape` returns for it, made without a call of the dispatcher
  (`torchlean::reshape` in `stable.h`); a tensor that is not contiguous goes to `reshape`.
- `aoti_torch_empty_strided_pinned`: pinned host memory for uploads that do not block the host and
  for a replay's staged inputs.
- `aoti_torch_create_cuda_stream_guard`, `aoti_torch_delete_cuda_stream_guard`,
  `torch_get_current_cuda_blas_handle`: a replay's own stream of each device as torch's current
  stream there while a region is captured, and the cuBLAS handle torch makes for each, made before
  the capture. A copy between devices makes its own stream current the same way while it allocates
  its result.
- `aoti_torch_abi_version`: the release of the loaded torch runtime, which
  `TorchLean.LibTorch.version` reports and the allocator calls of `unstable.cpp` check.

### Operators Behind C Shims

Each ATen operator that a listed C shim runs for the bridge, exactly as torch's generated operator
headers declare it, read off the shims' code and the functions it calls in torch 2.13, 2.14 and
2.15, which run the same operators. `libtorch_abi.py --torch` checks each schema against a release's
operator headers and reads its device check from torchgen's declarations, but it does not follow the
shims' code again.

- `subtract.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`: floating-point addition
  and subtraction, through `aoti_torch_aten_subtract_Tensor`. It is a composite operator, so it has
  no device check of its own.
- `sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`: the operator
  `subtract.Tensor` calls, which receives the CPU 0-dim operand of `add` and `sub` in `stable.h`
  beside a CUDA tensor. `stable.h` checks at compile time that torch declares it without a device
  check.
- `pad(Tensor self, SymInt[] pad, str mode="constant", float? value=None) -> Tensor`: zero padding,
  through `aoti_torch_aten_pad`.
- `item(Tensor self) -> Scalar`: the value of a one-element tensor, through `aoti_torch_item_bool`
  and `aoti_torch_item_int64`.
- `scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None,
  bool? pin_memory=None) -> Tensor`: the CPU 0-dim tensor of a scalar operand, through
  `aoti_torch_scalar_to_tensor_float64` and `aoti_torch_scalar_to_tensor_int64`.
- `clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor`: the copy the shims of
  `subtract.Tensor` and `pad` make of an input whose conjugate or negative bit is set. No tensor of
  the bridge has either bit, since no operator it calls sets the conjugate bit, and `imag`, the one
  that can set the negative bit, sets it only on a conjugate input.
- `empty_strided(SymInt[] size, SymInt[] stride, *, ScalarType? dtype=None, Layout? layout=None,
  Device? device=None, bool? pin_memory=None) -> Tensor`: the tensor
  `aoti_torch_create_tensor_from_blob` makes for a null data pointer, which `host_view` passes for
  an empty buffer. With no elements, it and a view of the buffer agree.

### Unstable Remainder

Each other torch symbol the library imports, all from `unstable.cpp`, demangled and without
parameters. Each is defined out of line, in `libtorch_cpu.so`, `libtorch_cuda.so`, `libc10.so` or
`libc10_cuda.so`, so the library binds it by name. The settings and the allocator entry have the
same mangled name in torch 2.13, 2.14 and 2.15. The entries for the fill setting, stream records,
peer access, a replay's capture, the cuBLAS workspaces and tensor identity are checked against torch
2.13 only.

- `at::globalContext`, `at::Context::allowTF32CuBLAS`, `at::Context::setAllowTF32CuBLAS`,
  `at::Context::allowTF32CuDNN`, `at::Context::setAllowTF32CuDNN`,
  `at::Context::deterministicAlgorithms`, `at::Context::deterministicAlgorithmsWarnOnly`,
  `at::Context::setDeterministicAlgorithms`, `at::Context::setDeterministicCuDNN`,
  `at::Context::benchmarkCuDNN`, `at::Context::setBenchmarkCuDNN`,
  `at::Context::userEnabledFlashSDP`, `at::Context::setSDPUseFlash`,
  `at::Context::userEnabledMemEfficientSDP`, `at::Context::setSDPUseMemEfficient`,
  `at::Context::userEnabledMathSDP`, `at::Context::setSDPUseMath`,
  `at::Context::userEnabledCuDNNSDP`, `at::Context::setSDPUseCuDNN`,
  `at::Context::userEnabledCuDNN`, `at::Context::setUserEnabledCuDNN`,
  `at::Context::setFloat32MatmulPrecision`, `at::Context::setAllowFP16ReductionCuBLAS`,
  `at::Context::setAllowBF16ReductionCuBLAS`, `at::Context::setAllowFP16BF16ReductionMathSDP`:
  process-wide backend settings, which no C shim reads or sets, for the bridge's initial policy
  (full-precision float32 matrix products and convolutions, no reduced-precision reductions, no
  cuDNN benchmarking, deterministic algorithms on request) and the runtime settings of
  `TorchLean.LibTorch`, IDs 0 to 8.
- `at::Context::setDeterministicFillUninitializedMemory`: part of the initial policy, which turns
  off the fill of fresh allocations that deterministic mode adds, one launch each.
- `at::_ops::record_stream::call`, `c10::cuda::getStreamFromExternal`: `Tensor::record_stream`,
  whose `Stream` parameter the dispatcher call cannot pass, for the inputs of a generated kernel
  launched without waiting: the allocator keeps their memory until the launch has run. A copy
  between devices records its source on its copy stream and its result on the target's current
  stream the same way.
- `at::cuda::get_p2p_access`: a copy between devices gives its device direct access to the memory
  of the source's device by the call ATen's copies between devices make, which also tells the
  caching allocator.
- `at::cuda::MemPool::graph_pool_handle`, `at::getHostAllocator`, `c10::cuda::CUDAStream::stream`,
  `c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::parseArgs`,
  `c10::utils::get_env[abi:cxx11]`: a replay's capture, which routes its device and pinned host
  allocations to a private pool of the allocators, as torch's own CUDA graphs do, and refuses the
  allocator configurations graphs do not support (the configuration's inline accessor parses
  `PYTORCH_CUDA_ALLOC_CONF`).
- `at::cuda::getCurrentCUDABlasLtHandle`, `at::cuda::getCUDABlasLtWorkspace`,
  `at::cuda::clearCublasWorkspacesForStream`: the cuBLASLt workspace of each of a replay's
  streams, made before the capture and freed before the stream is destroyed.
- `at::cuda::cublas_handle_stream_to_workspace`, `at::cuda::cublaslt_handle_stream_to_workspace`:
  the workspaces cuBLAS and cuBLASLt keep for each handle and stream, by whose addresses a replay
  finds the segments of its streams that hold its matrix products' workspaces
  (`Replay.Stats.deviceBytes`). The maps come back in the layout of the headers'
  `WorkspaceMapWithMutex`, so they are read, with the allocator's snapshot below, only when the
  runtime is the headers' release.
- `c10::UndefinedTensorImpl::_singleton`, `c10::TensorImpl::throw_storage_access_error`: what the
  inline accessors of `at::Tensor` import, for the identity and reference counts of a tensor and its
  storage and its lazy negation and conjugation bits, which a replay checks of outside buffers and
  of the tensors of its last run. These accessors read `TensorImpl` and `StorageImpl` at the offsets
  of the headers the library is built against, with no release check.
- `c10::cuda::CUDACachingAllocator::allocator`: the CUDA caching allocator's statistics,
  `emptyCache`, memory fraction, peak reset and capture pools, which no C shim exposes. The calls go
  through its virtual functions at the slots of the headers the library is built against, and throw
  unless the loaded runtime is torch 2.13, 2.14 or 2.15, which have the same slots. The check reads
  only the runtime's release, so it guards the slots only for a library built against one of these
  releases. The allocator's snapshot, from which a replay counts the segments of its pool and those
  of its stream that hold its islands' results or its workspaces, not those of an earlier pool whose
  values are still held (`Replay.Stats.deviceBytes`), comes back in the layout of the headers'
  `SnapshotInfo`, checked against torch 2.13 only, so it is read only when the runtime is the
  headers' release; on another, a replay counts the storages of the values its graphs keep in their
  place.

## Custom tensor computations

### Generated kernels

`TorchLean.NN.Kernel.Function` applies scalar functions to tensors on CPU or compiles supported
native and configured binary calculations to CUDA. The field `Program.evalAt_eq_reference` and the
theorems `Program.eval_targetLower_eq_reference` and `Program.eval_emitLower_eq_reference` prove
source correspondence through the expression and statement representations.
`Kernel.CUDA.denotes_emit` connects emitted source semantics under supplied arithmetic and reader
contracts. The runtime compiler (NVRTC, or hipRTC in a ROCm build), the GPU driver, hardware
arithmetic, concurrent error recording and foreign memory are outside these theorems. The native
bridge reads back each kernel's error record, so a read outside an input becomes an IO error, keeps
input owners alive until completion, and bounds its caches of loaded modules and compiled programs.
It borrows the input array a launch is given and takes no reference of its own to an input buffer
(`lean_array_get_core`), so a launch keeps no input alive after it returns. A launch whose
expression reads every input only at the output index (`Expr.readsAt 0`, `Launch.pointwise`;
`Expr.eval_eq_of_readsAt` states what that means for the expression's value) over inputs of the
output's size, which the bridge checks before it launches, cannot read outside an input: it runs
without the error record, the bridge records its inputs on the stream instead of waiting, and a
replay region captures it. That the emitted source reads where its expression does is the
emitter's correspondence above. The reproducible matrix product is another exception: its kernel reads directly after a guard of its
extents, which `TorchLean.Kernel.Matmul.fits` and its tiled and staged companions prove keeps every
read inside inputs of those extents, and the bridge records its inputs on the stream instead of
waiting. Those checks are native implementation obligations.

Configured binary arithmetic uses complete encoded words in CUDA buffers, including saved values
and gradients on the autograd tape. The generated arithmetic is compared with FloatLib, and Lean's
kernel does not verify it. The format descriptor, byte transfer, slicing, concatenation and zero
allocation are additional native implementation obligations. Encoded buffers cannot be used as
native optimizer checkpoints or passed to unsupported ATen operations.

A `Scalar` instance is checked against the format the device computes in: its words are as wide as
the format, and decoding them in the format carries the instance's arithmetic to the format's
(`Scalar.isHom_arithmetic`), so no instance can certify a kernel in an arithmetic other than the
one CUDA is asked to compute. A kernel certificate is stated in that arithmetic
(`Program.evalAt_eq_reference`). `Program.of` checks that the source arithmetic agrees with the
instance's, and rejects overridden operations for GPU compilation. That the GPU computes the
format's arithmetic, `ScalarFormat.arithmetic`, is trusted. The configured template has no fused
multiply-add (`ScalarFormat.supportsFma`): it refuses a kernel with one rather than round twice, and
`Program.run` computes such a kernel on CPU with a diagnostic.

### Recorded programs

Automatic recording adds a kernel-checked theorem that the recorded program, run by the pure
interpreter `TorchLean.instOpsId` (named, never an `Ops Id` instance found in scope), computes the
source function. Every recorded operation must compute what its operator computes in the recording's
element context, instance included, so neither the table from source functions to recorded operators
nor the operand wiring is trusted. That context is the one `Function.run` finds by instance search,
local instances included. The gradient is the backward of the operators' rules in it, and the
derivative laws are proved over `ℝ`, so in a context whose arithmetic is not the scalar's the
gradient need not be the derivative of the source. A function that only the elementwise fallback
records has the theorem at shape `[]` only, and no theorem covers its lift to the input's shape. The
theorem does not cover the eager tape, which runs the same program on another interpreter, or the
GPU kernels. Scalar branches record only the selected path and synchronize to Lean for the decision.
Fixed-parameter recurrences record their ordered steps. These source equalities do not establish
differentiability at branch boundaries or turn floating-point VJPs into exact real derivatives. The
derivative laws apply only under their domain assumptions.

CPU evaluates the original scalar function. CPU-only carriers keep their type through a reported
fallback, and unsupported source for a GPU-capable carrier is an error. The graph IR stores a custom
node's checked body separately from its shape signature. A source proof supplies neither a
real-enclosure rule nor a derivative: IBP/CROWN, forward-only lowering and PyTorch export reject
unsupported custom paths. The [custom-computation reference](KERNEL.md) lists
the supported frontend and the precision limits.

### Custom operators

`custom_op` (`TorchLean/NN/CustomOp.lean`) puts these pieces behind one declaration of an operator
from its formula on one scalar, and each part keeps its own assurance. `f.kernel α` is the GPU
program with the proof that it computes `f` at `α` (`Kernel.Elementwise`), or the reason there is
none, and the gradient and tangent kernels of its program are `Program.gradient` and
`Program.tangent`. Without derivatives after `where`, the tape records the operators of the body
with their own rules. With them, the tape sends `∂f/∂x * g` to each argument `x` from the
derivative given after `where`, and nothing checks that derivative against the formula: only
`hasDerivAt := proof`, for a formula of one argument, proves that it is the derivative of `f` over
`ℝ` (`f.hasDerivAt`). Where the operator is declared with
`TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp` imported, `f.mixedError` is a
`roundoff mixed theorem` of the formula, and a formula outside the analysis has none.

`Program.tangent` and `Program.gradient` derive the derivative programs of a custom operation from
its expression. Over `ℝ`, `Expr.hasFDerivAt_evalAt_tangent` and `Expr.gradient_eq_adjoint`
prove that they compute the Fréchet derivative and its adjoint where the evaluation is regular: no
division it reaches has a zero divisor, and no comparison has equal operands unless both are
constants. `Expr.map_gradient_eq_adjoint` carries this to programs over a scalar type whose
reading as reals keeps zero and one, as the IEEE binary formats and Lean's `Float32` and `Float`
do. No theorem bounds the rounding of a run, and in a binary format one infinite or NaN partial
derivative makes every entry of the gradient NaN.

### Tree kernels and the tiled matrix product

The tree kernels of [`TorchLean/CUDA/Tree`](../TorchLean/CUDA/Tree/README.md) prove that the level
schedule of a fold computes its Lean function (`Fold.eval_encode`, `Step.schedule_eq`) and that the
CUDA text of a row kernel computes its expression for the native formats (`Row.denotes_emit`,
`Step.denotes_source`), in the arithmetic of the step, any `Kernel.Arithmetic`. A device run takes a
`Scalar` instance of that arithmetic, and is trusted: the runtime compiler (NVRTC, or hipRTC in a
ROCm build), the launches in `csrc/libtorch/tree.cpp`, the bytes, and that the device computes the
arithmetic of the format, `ScalarFormat.arithmetic`, which the class `Scalar` relates to
`Scalar.arithmetic`. The CUDA text of the configured formats is tested only. The certificates of
hylomorphisms and unfolds give partial correctness, and a run past its capacity computes on the
host. A kernel table of a unary function (`TorchLean/CUDA/Kernel/Table.lean`) gives the function at
every input by `Table.check_sound`, and its device run is trusted in the same way.

The tiled and staged kernels of the reproducible matrix product (`TorchLean.Kernel.Matmul.Tiled` and
`TorchLean.Kernel.Matmul.Staged`) are thread and block kernels, whose text gets its meaning from
`TorchLean.Kernel.CUDA.Thread.Denotes` and `TorchLean.Kernel.CUDA.Block.Denotes` (in
`TorchLean/CUDA/Kernel/Emit/Thread.lean` and `TorchLean/CUDA/Kernel/Emit/Block.lean`). Those
relations take as contracts what CUDA does: the physical buffers, launch coordinates and NVIDIA
compilation, as for `Kernel.CUDA.Source`, and for a block kernel also the launch shape
(one-dimensional, blocks of `lanes × 1 × 1` threads for the lanes its guard requires), the shared
arrays (the block's own, keeping their values between barriers) and the barriers (`__syncthreads()`
makes every thread of the block wait until all have reached it, with their shared stores visible to
all). The source carries its lanes (`Kernel.CUDA.Source.lanes`, 256 for the staged product), and the
native bridge launches it with that shape (`run_kernel` in `csrc/libtorch/kernels.cpp`, which
refuses a width the device and the compiled kernel do not allow). That the threads store every
output entry exactly once is a certificate each source takes
(`TorchLean.Kernel.Thread.Program.Owns`, `TorchLean.Kernel.Block.Program.Owns`; `Matmul.Tiled.owns`,
`Matmul.Staged.owns`), and the launch carries the output entries and the inputs' extents
(`Matmul.Launch.count`, `Matmul.Launch.need`), which `rgemm` checks before it launches into an
uninitialized output, since a guard that refuses the inputs stores nothing. That a staged program
reads only the shared slots it has written is a theorem about the program
(`Matmul.Staged.reads_apply_blockWrites`), not part of the semantics.

## Executable floating point

### Formats and native arithmetic

- FloatLib supplies the executable floating-point formats, software arithmetic, rounding theory and
  interval semantics. `lakefile.lean` requires FloatLib's `main` branch, and
  `lake-manifest.json` locks it at FloatLib 4.5.0's Lean 4.37 commit. Lean and mathlib use 4.37.0.
  TorchLean's runtime and certificate interfaces use `ExecFloat.Binary 8 23`. The typed
  tensor/model API supports FloatLib's configured binary family, including custom precision with
  valid widths, bias and storage plans. It does not supply tensor `Context` instances for FloatLib's
  posit, fixed-point or decimal families. Higher-precision training uses typed state, graphs and
  `nn.sgdStep` on CPU, or a supervised session opened with `trainer.open (.cpu Scalar)`. Typed
  sessions keep `Scalar` through inputs, state, predictions, losses, reports and model-state
  checkpoints, and `finish` takes an independent snapshot. They reject non-CPU devices and custom
  backend profiles, and their results do not provide a verifier. Seeded initialization and
  optimizer/scheduler coefficients start from `Float`, so supply typed initial state when those
  extra digits matter. The ordinary `trainer.open` interface keeps `Float` input/result boundaries
  and uses `arithmetic := .ieee` to select FloatLib's software format of the run's `precision`
  internally: binary32 by default, binary64, binary16 or bfloat16. Native GPU dtype support does
  not provide execution of arbitrary FloatLib formats.
- Lean defines ordinary `Float32` addition, subtraction, multiplication, division, negation,
  absolute value, square root, bit conversion, comparison and classification through the canonical
  `Float32.Model` visible to the kernel. Compiled programs run native `@[extern]` implementations,
  which are a deployment boundary, and Lean's transcendental `Float32` functions are opaque and
  outside the core model bridge. FloatLib's public `FloatLib.Floats.Formats.IEEE754` import supplies
  native conversions and operation-specific correspondence theorems. Configured division
  has its own all-input software-model refinement, which does not prove agreement with arbitrary
  native `Float32` division. The binary64 interfaces use `ofFloat` and `toFloat`, and the binary32
  theorems are these:
  - `ExecFloat.Binary.toFloat32_ofFloat32` proves the exact native round trip for every value.
  - `ExecFloat.Binary.ofFloat32_add_of_isFinite` and `ofFloat32_sub_of_isFinite` require both
    operands to be finite, including signed zeros and subnormals. Their results may overflow.
  - `ExecFloat.Binary.toFloat32_sqrt` covers every configured input through native export, which
    canonicalizes NaNs. It does not preserve arbitrary NaN payloads.
- Core's `Float.fma` and `Float32.fma` back TorchLean's `FMA Float` and `FMA Float32` instances
  (`TorchLean/Tensor/Context.lean`), so they are `Op.fma`'s rule at those scalars. The kernel sees
  their models in `Float.Model` and `Float32.Model`, each `x * y + z` rounded once, and compiled
  programs run C's `fma` and `fmaf` (C99 7.12.13.1) through `@[extern]`. No theorem here relates
  either to FloatLib's `ExecFloat.fma`, so compiled `Op.fma` at `Float` or `Float32` trusts the C
  library's fused multiply-add. The Jaxpr capture emits `Op.fma` for `lax.fma` and the StableHLO
  importer for `stablehlo.fma`; the other frontends do not.
- `TorchLean/Verify/` checks graph-wide interval traces in any binary format of FloatLib
  (binary32 in the examples) against a graph of registered operators (`IR.Graph`). It rebuilds
  every range and trusts no claimed endpoint, rejects non-finite replay values and re-runs backend
  planning before accepting the embedded execution audit. A `NumericalCertificate.Checked` stores
  the profile and the exact graph checked, with the equations of its reconstruction from them and
  the artifact's source assumptions, and `execute` can replay only that stored graph. The replay is
  FloatLib reference execution and does not rerun the selected LibTorch kernels. The
  certificate's provider/capsule identities must match the recomputed audit. The audit is
  planning data and does not show which implementation produced an imported tensor.

### The configured binary context

`TorchLean/Tensor/ConfiguredBinary.lean` supplies a `Context` for FloatLib's configured
binary values. The exponent and fraction widths are part of the scalar type and can exceed
binary64's widths. Tensor storage keeps these values in `Array α`, and integer and rational
constants are rounded directly in the selected format. A value constructed through a native `Float`
first keeps that earlier rounding, whatever the destination precision.

The context makes the shared tensor and model specifications executable with software arithmetic.
It does not supply a CUDA storage representation, a trainer/checkpoint encoding or an ordered field
law for floating-point operations. Typed sessions obtain their checkpoint encoding separately from
`Checkpoint.Encoding`. For an IEEE descriptor its `exp`, `log`, `log1p`, `expm1`, `expm1x` and
`expMul` are FloatLib's correctly rounded functions, and `ConfiguredBinary.exp_of_isIEEE` and its
siblings prove that the dictionary selects them. Its `tan`, `exp2`, `log2`, `log10`, `asinh`,
`acosh` and `atanh` round the real function once on every descriptor, with C99's special values
(`TorchLean.Tensor.ConfiguredBinary.Elementary`), and
`TorchLean.Verify.RuntimeApprox.Elementary` proves the rounding for an IEEE descriptor. Its `sin`,
`cos`, `sinh`, `cosh` and `tanh`, and its `exp`, `log`, `log1p`, `expm1` and `expm1x` for other
descriptors, are FloatLib's deterministic approximations or compensated formulas, which have no
general error or correct-rounding guarantee. A proof about those functions must supply the bounds
it uses.

The context's default safeguard is the rounded rational `1/1000000`. If that rounds to zero in a
coarse format, the context uses its smallest positive subnormal instead. The fallback keeps the
default nonzero, but it can substantially change a guarded formula. The safeguard is neither machine
epsilon nor an accuracy bound, and tolerances belong to the model's numerical specification.

Normalization has a separate default, the exact rational `1/100000` rounded once in the selected
scalar. It stays nonzero in binary16 but can round to zero in a coarser format. The normalization
default has no minimum-subnormal fallback, so callers must supply a positive, representable
normalization epsilon when the default is too small. Validation of a rational model configuration
checks positivity before scalar conversion and does not establish positivity after rounding.

### Reduction orders

Kernel capsules record one numerical choice, the reduction order (`NumericalPolicy.reduction`):
`fixed order` or `fixedOrExact order` with a `Tensor.ReduceOrder`, `implementationDefined` or
`notApplicable`. It is contract data for the audit and carries no proof. The certificate checker
reads it as an `Except` precondition: the `rangeTransfer?` entry of a transfer that folds a
reduction from the left names the policy it requires, `fixed .leftFold` or, for the scaled matrix
contraction, `fixedOrExact .leftFold`, and `policyGuard` in
`TorchLean/Verify/NumericalCertificate/Contracts.lean` rejects the node when the one kernel the
plan has for it advertises another (`kernelIndex` refuses a plan with two kernels for a node). A
sum, mean, matrix product, scaled matrix product, or sum or average pool in an order other than
the left fold has no range transfer; a maximum or minimum, reduced or pooled, has one in every
order, since its result is one of its entries. Rounding mode, subnormal
handling, and multiply-add contraction are not recorded. A certificate that depends on them must
state the assumption itself.
Portable reference accumulations advertise the operator's order, the left fold for an operator
that takes none, except that `scaledMatmul` advertises `fixedOrExact` in its order, `softmax`,
`maskedSoftmax` and `distillLoss` advertise `fixedOrExact .leftFold` and the reference attention
operators advertise `implementationDefined`.
LibTorch matrix products, convolutions, normalizations, pooling operations,
FFT/FNO paths, scans and attention advertise implementation-dependent reductions, so the fixed-left
graph certificate refuses to reuse its transfer for those accelerated paths. A theorem about such a
path needs a backend-specific schedule or an applicable order-independent enclosure from
`TorchLean/Verify/Floats/IEEE754/Reductions.lean`. That enclosure has its own operation and
finiteness hypotheses, and its generic forms also take local-error bounds as hypotheses. The
binary32 corollaries use FloatLib's tree-local unit-roundoff result. The dot-product corollary
bounds the sum of rounded products, so multiplication errors are a separate obligation.
None of these theorems covers an arbitrary ATen algorithm.

Sums, products, maxima, minima, means, contractions, sum and average pools, cumulative sums and
products, running maxima and minima and `einsum` take an explicit order as their last argument, a
`Tensor.ReduceOrder` tree over the start value and the reduced entries
(`TorchLean/Tensor/Reduce/ReduceOrder.lean`). In the order `leftFold`, the default, each folds its
entries from the left, and `TorchLean/Tensor/Reduce/Order.lean` and
`TorchLean/Tensor/Einops/Lowering/Einsum/Order.lean` prove that over the reals every order that
covers each entry once gives the same value, and for running maxima and minima the same indices.
`TorchLean/Verify/Floats/IEEE754/Order.lean` bounds a finite ordered sum in an IEEE format by
`((1 + u) ^ d - 1)` times the sum of the absolute values, with `d` the depth of the order's tree, at
most `⌈log₂ (n + 1)⌉` for `pairwise`. These theorems are about the stated order.
`TorchLean/Verify/LibTorch/TreeSum.lean` proves that the deterministic CUDA sum's schedule
`reduceSumTree` is the sum in the order `LibTorch.sumOrder` for every input list
(`reduceSumTree_eq_fold`). That a native sum agrees with the schedule is checked on fixtures by
`TorchLeanTest/CUDA/ReduceTree.lean`, not proved. Nothing proves that any other backend kernel uses
a given order. The operator table's `reduce`, `mean`, `contract`, `matmul`, `pool`, `cumsum`,
`cumprod`, `cummax` and `cummin` carry an order, the left fold by default, and the reference rule's
forward folds in it. Its pullback is the left fold's in every order. At a configured binary format
the running maxima and minima of every order that covers the axis are the left fold's, bit for bit
(`TorchLean/Tensor/ConfiguredBinary/Order.lean`); the other operators in another order can round
differently. The CROWN bounds and the
numerical certificates give these operators no bound in another order, and their derivative
certificates hold over the reals in every order that covers the count reduced. The roundoff rules of
`TorchLean/Verify/RuntimeApprox/Roundoff/Rules/ReduceOrder.lean` bound a sum of the reference rule
in such an order at the depth of its tree, and a product with the left fold's relative error and the
absolute error from underflow that its tree accumulates, and read a maximum or minimum on finite
entries as the left fold, which has the same real value. A running maximum or minimum in such an
order reads the input at the index the order selects. The coverage rows of these operators in the
pairwise, blocked and given-tree orders use them. They are about the reference rule, not a native
kernel.

### Checked replays and real enclosures

For a checked replay, interval validity proves that each endpoint is finite and ordered. The replay
also checks every computed entry for finiteness, and `execute` returns a `CheckedExecution`, which
keeps the payload, the inputs and the equation of the run, only when every FloatLib node value in
the certificate's format lies inside its checked range. That is the whole of
what the checker proves. It does not prove that the exact-real denotation of the graph lies in those
ranges. That statement is the structure `NumericalCertificate.RealEnclosure` in
`TorchLean/Verify/NumericalCertificate.lean`. Its fields require a real payload and inputs, the
complete real node trace, a proof that the trace is the graph's real denotation, and a pointwise
proof that each real value lies in its checked interval. The caller must supply this structure, and
nothing in the repository constructs one. Given both, the theorem `CheckedExecution.errorTrace`
yields the pointwise interval-width error bound for every intermediate. It is a theorem about the
FloatLib replay in the certificate's format. Transporting it to Lean runtime `Float32`, CUDA,
LibTorch, cuBLAS or cuDNN requires the agreement recorded by that backend's capsule.

### Rounding bounds for graphs, transformer blocks and ODEs

The reverse-graph theorems bound the rounded forward and reverse passes of a reverse graph whose
nodes carry local error certificates, and such a graph erases to executable autograd `GraphData`. No
model or `TorchLean.IR.Graph` is lowered to a reverse graph, so the caller builds the graph. One
optimizer contract carries those gradient bounds through SGD, momentum SGD and AdamW. For AdamW, the
assumptions of each step include a lower bound on the complete denominator and an error margin for
it. These are Lean theorems about the `NF` rounded-real scalar model.

`Arithmetic.sqrt_sum_sq_block_sub_le` in `TorchLean/Verify/RuntimeApprox/TransformerBlock.lean`
bounds `Arithmetic.block`, the rounding schedule of the op-table pre-normalization transformer
block. `nearest_block_eq_forward` in `TransformerBlock/Ops.lean` proves that the op-table block run
with the two-pass softmax at `Rounded format` reads as `Arithmetic.block` under nearest rounding in
that format, given that every token has a key, that `ε` is on the grid and that the activation
operation rounds the activation once. `Rounded format` rounds onto the real grid of the format,
which has no upper exponent bound, so this covers an executed block that does not overflow. The
GPT-2 small evaluation (`TorchLeanExamples/Models/Sequence/GPT2BlockBound.lean`) holds in
`binary32` and `binary64`. Native floats and CUDA kernels round onto a bounded grid in their own
summation orders, and on configured IEEE floats the score and weight products replay a dot
product exactly and round it once; the theorem describes none of them.
`TorchLeanTest.Verification.BlockRounding` runs the block in native `Float32`, `Float` and on CUDA
at GPT-2 small widths and checks the observed error against the bound.

The ODE corridor theorems in `TorchLean/Verify/ODE.lean` require
continuity, derivative identities, and corridor inequalities for a real interpretation. Discrete
samples of a floating-point trajectory reach them only through a real-valued interpolant. Sample
values and boxes alone do not establish the clamped-ODE derivative identity of that interpolant.
A directly decoded trajectory of a configured binary format, such as binary32, has finite range.
`TorchLean.ODE.decoded_eq_of_continuousOn` in the same module proves
that when its decoded real values are continuous on `Icc a b`, they are equal at any two points of
`Icc a b`.

### Which layer to cite

Use the float layers as follows:

| Claim | Layer to cite |
| --- | --- |
| executable configured binary behavior inside Lean | FloatLib's `ExecFloat.Binary` and `BinaryInterchange` refinement theorems |
| TorchLean binary32 certificate representation | FloatLib's `ExecFloat.Binary 8 23` |
| finite rounded-real float32 error bound | `TorchLean/Verify/Floats/Rounded.lean` |
| precision-parametric rounding theorem | `FloatLib.Floats.Formats.Flocq` |
| endpoint interval enclosure | FloatLib's `BinaryInterchange.IntervalSemantics` |
| meaning of Lean `Float32` core arithmetic | Lean's `Float32.Model` definitions |
| native logical import/export and arithmetic correspondence | FloatLib's `IEEE754.Native` proof modules, with each operation's stated hypotheses |
| compiled `Float`/`Float32`, CUDA, or LibTorch behavior | provider bridge or boundary statement |

## Profiler Measurements

The profiler (`TorchLean/NN/Profiler/`) proves how it adds its readings up, for every capture and
every list of events: spans nest (`Thread.wellNested`), self time is a span's length minus its
children's and the self times add up to the recorded time (`Thread.childTime_eq`,
`Thread.sum_self`), the runtime's log is the pure recorder (`Log.toThread_foldl`), rows conserve
every additive column and do not depend on the order of events (`sum_rows`, `rows_perm`), shares
sum to 10000 basis points (`sum_shares`), schedules save the steps they say (`Schedule.saved_run`),
and the comparison's classification has the laws of `TorchLean/NN/Profiler/Compare.lean`. The
readings themselves are measurements, and what they mean is trusted:

- Host time is `IO.monoNanosNow`, trusted to be a monotonic clock read on the calling thread. The
  recorder needs no monotonicity for its theorems: it clamps a reading behind the last one and
  reports the clamp. A duration is the time between two readings of one thread, and includes the
  profiler's own work at the span's ends.
- Heartbeats are `IO.getNumHeartbeats`, trusted to count the small allocations of the calling
  thread. With TorchLean's pinned allocator the count is the same for the same code, inputs and
  build, and it differs with the shared Lean runtime, which a summary cannot tell apart. Native and
  FFI work allocates no heartbeats.
- Device time, the anchors and their error, native-call intervals and the native counters are the
  installed device's (`Profiler.Device`, whose hooks a library supplies; TorchLean installs the
  bridge's, `Profiler.libTorch`), with the trust stated under
  [LibTorch GPU runtime](#libtorch-gpu-runtime). That the wait for an anchor is in the
  self time of no span but the profiler's `anchor` spans rests on the hooks: on `Device.current` naming the device of the
  thread's next mark, and on the bridge anchoring a device only when it is marked with none of its
  marks outstanding and never for a native call. The early take of native calls counts them by
  `Device.callsRun`, trusted to grow by at least one per recorded call (for the bridge, the
  thread's exports run). A span's
  device interval runs from the mark after its start reading to the mark before its stop reading
  on torch's current stream, so when the stream waits for the host it holds the host's launch gaps,
  and when the host waits for the device it holds that wait; the table flags rows whose device
  total time is within 10% of their host total time `tracks-host`, which says that the device
  interval follows the host's and is not kernel time, not which side waited. The check that device
  intervals start after their spans (within the largest reading error) and nest in their parents'
  reports what it finds and proves nothing about the device.
- Counter readings over a span include those of the spans inside it; rows hold self readings,
  a span's additive readings less those of its stored children (`selfCounters`), and the readings
  of whole spans as `total_` columns. That a reading over a parent covers its children's is a fact
  about the counters (deltas of one thread's counts, or of process-wide ones, read around nested
  spans), not proved.
- Allocator figures are `LibTorch.MemoryStats.readAllocator`, the three allocator fields of
  `LibTorch.MemoryStats.read` read one at a time, so a delta can mix two moments. The peak is the
  process's, not the span's, because the profiler never resets it.
- A thread is identified by `Profiler.threadId`, the value of `IO.getTID` read once per thread and
  cached in thread-local storage by `csrc/cpu/profiler_thread.c`, trusted to be that thread's id;
  a child created by `fork` keeps its parent's, and Lean runs no Lean code in a child before
  `exec`. The thread that starts a capture keeps its recorder in a thread-local cell of the same
  file (`Profiler.Local.take` and `Profiler.Local.put`), trusted to hand back what that thread put
  there and to own it. The cell is untyped C storage: only these two declarations use it, both at
  `Option Recorder`. What a thread leaves there when it exits is not released.
- Whether a capture is in progress anywhere is one atomic word of `csrc/cpu/profiler_thread.c`,
  read by `Profiler.anyActive` (`torchlean_profiler_active`) at every recorded operator and
  backward span and moved by `Profiler.countActive` (`torchlean_profiler_count`), both `BaseIO`
  exports without a world argument. Trusted: that the word counts the captures the registry holds,
  which holds because `Capture.start` adds one after it registers a capture and `Capture.stop`
  takes one away only after its registry update removed that capture, so a second stop of one
  capture leaves the count alone. When the word reads zero the recording hooks run their action
  without recording, so a count below the captures in progress would hide their spans.
- Process figures (user and system CPU time, peak resident set) are `getrusage` of the process,
  read when a capture starts and stops.
- FLOPs, transcendentals and bytes are the static model `Op.work`
  (`TorchLean/Tensor/Op/Work.lean`). `Op.isSome_flops` proves that every operator but `custom` has
  FLOPs. No theorem ties the model to what a kernel executes. The contraction formulas are tested
  against those of `torch.utils.flop_counter`, and the other operators' constants are definitions.
- `Tape.Sweep.run_around` proves, in a state model, that a wrapper around a sweep's pullbacks that
  changes only its own state leaves the sweep's result unchanged. The profiler's IO wrapper writes
  a thread's reference, and the tests check that profiled and unprofiled trainings give bit-equal
  parameters on the examples they run. The wrapper gets each pullback as a thunk and applies it
  inside its span through `IO.lazyPure` (`Profiler.backwardOf`); that Lean's compiler does not move
  the work of a thunk's body out of the closure that applies it is trusted, and a test checks the
  heartbeats of a pure pullback inside its span.
- The profiler's own cost is a measurement of one workload, the quickstart MLP's batch step, on one
  shared A100 machine (`TorchLeanExamples/Profiler/Overhead.lean`, the Overhead section of the
  Profiling guide; six repetitions interleaved with torch.profiler 2.13's). Each block of 200 steps
  is compared with its repetition's unprofiled block, and the figures are medians over the blocks of
  a configuration with their range. With the defaults, the median time added to a CPU step is 801 µs
  (666 to 2,338 µs over the 30 pooled CPU blocks), against a median unprofiled step of 2,156 µs; the
  median per-block percentage is 38.8%, and the median per event 2.1 µs. On CUDA the median time
  added is 3,825 µs (3,342 to 4,351 µs over six blocks), against a median unprofiled step of
  34,988 µs; the median per-block percentage is 11.1%, and the median per event 10.8 µs. End to end,
  with the rows and the trace written, an event costs 21.6 µs on the CPU and 40.5 µs on CUDA. On the
  same step torch's events cost 1.2 to 1.3 µs on the CPU and 1.9 µs on CUDA. Durations include the
  profiler's work at each span's ends, and nothing bounds that cost for other programs.

## External numeric oracles

- PyTorch import/export scripts and training helpers are external producers of weights, examples, or
  JSON artifacts. TorchLean can parse and replay those artifacts, but PyTorch training itself is not
  part of Lean's trusted kernel. The operator records of the `torchlean.ir` artifacts of that
  exchange have a round-trip theorem in Lean (`Op.decode_encode` in
  `TorchLean/Tensor/Op/Codec.lean`), and `TorchLean.IR.load_ok` proves that a loaded artifact's
  program passes `Program.check` and its payload `Payload.check`. `TorchLean.IR.load_declared`
  proves that the program gives every value in the document's `declared_types` the element type and
  shape the capture recorded. Those declarations come from the same producer, so they catch a
  lowering that disagrees with the framework's own metadata, not a wrong declaration. The Python
  side that emits them remains a producer.
- The StableHLO importer (`python/torchlean/stablehlo.py`) is a producer too, for modules from any
  framework, such as JAX, TensorFlow or PyTorch through torch_xla. It reads each operation as the
  `jax.lax` calls whose semantics coincide with the spec's, traces them with `jax.make_jaxpr` and
  imports the trace with the Jaxpr capture. It parses with JAX's MLIR bindings and reads a few names
  of JAX's private modules, checked with JAX 0.12.1. Lean checks and runs the document like any
  other, and nothing proves the import a translation of the module. The recorded modules of
  `scripts/checks/stablehlo/` are compared word for word with their producers' outputs on XLA's CPU
  backend, at their recorded arguments only, and the check is skipped without JAX or a built
  `verify` executable.
- The optional Julia wrapper `TorchLeanExamples/Verification/Splines/Julia.lean` follows the same
  pattern. It resolves `TORCHLEAN_JULIA` when set, otherwise falls back to `julia` on `PATH`, and
  does not require Julia at compile time. It supports "untrusted producer, Lean checker" workflows
  such as the piecewise-polynomial spline certificate workflow (the producer script and bundled
  fixtures under `TorchLeanExamples/Verification/Splines/`).
- A Julia-produced spline artifact or a Python-produced PINN artifact is trusted only after a Lean
  checker validates the small certificate data it needs: for example cell domains, polynomial
  coefficients, interval bounds, and claimed residual inequalities. A successful exit doesn't make
  the producer's fitting process, optimizer, GPU use, or floating-point arithmetic trusted.
- A revealed summation order (`TorchLean/Verify/Reveal/`) is a record of what a kernel did on the
  probe inputs, for one result of one call shape, on the build, device, dtype and settings the
  record lists. The reveal is proved for folds in Lean (`reveal_eq_canon`, `reveal_fold`,
  `Binary.reveal_fold`), and `isTreeOf_of_reveal` gives that the record of a fold in an order has
  that order's tree; `Record.abs_fold_sub_le` then bounds the fold at the record's depth. For a
  native kernel, or a program behind `Kernel.withProcess`, the record is evidence, not proof: using
  its order in a bound assumes that the kernel adds in that order on every input of the recorded
  shape. Kernels choose their order by the count, the shape of a call, the dtype, the alignment of
  the inputs, the device or its load, so a record holds for what it records. A reveal checks every
  probe result against the tree it found (`Probe.check`), so a kernel whose probe results are those
  of no tree gets no record. No probe sees a term that adds zero, such as the start value or the
  padding of a block, so a kernel may run a deeper tree than its record shows; a fold in the
  record's order has the same sum when those terms are zeros. A node of more than two children is
  listed in the record, whose `covers` column is then false.

import VersoManual
-- Everything the live blocks evaluate: the tensor type with its literal notation,
-- the backend report and the profile table, the LibTorch contracts and CUDA implementation table,
-- the reference CPU contracts the CUDA ones get compared against, and the two softmax
-- specifications the masking section contrasts.
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.LinearAlgebra
import TorchLean.NN.Backend.Report
import TorchLean.NN.Backend.LibTorch
import TorchLean.NN.Backend.Reference
import TorchLean.CUDA.LibTorch.Buffer
import TorchLean.CUDA.LibTorch.Controls
import TorchLean.Tensor.Layers.Activation
import TorchLean.Tensor.Layers.Attention
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- `Tensor` and its list literals live under `TorchLean`, and capsules, profiles, and reports live
-- under `TorchLean.Backend`. Opening both keeps the code blocks inside Verso's column width, and
-- the printed output still names every capsule and profile in full.
open TorchLean
open Backend

-- The plan report prints wider than this file's 100-column limit, so its `leanOutput` block asks
-- for `whitespace := lax` and is wrapped in the source. The rendered page shows each line exactly
-- as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: GPU execution on NVIDIA and AMD devices. -/

#doc (Manual) "GPU Execution" =>
%%%
tag := "gpu-and-cuda"
file := "GPU-Execution"
%%%

TorchLean runs tensor programs on NVIDIA GPUs through CUDA and on AMD GPUs through ROCm, and it
reaches the device by two routes. Registered model operations such as matrix multiplication,
convolution and attention run through LibTorch: TorchLean's C++ adapter calls ATen operators (ATen
is the tensor library that ships with LibTorch), and ATen selects the vendor kernels. Several
pointwise operators that have no LibTorch entry, or whose LibTorch capsule a recorded device check
refuses, and the scalar functions of {ref "custom-computations"}[Custom Tensor Computations] run on
kernels that TorchLean generates from their Lean definitions. The emitter renders CUDA or HIP
source, and NVRTC on NVIDIA or hipRTC on AMD compiles it at run time.

Both routes use the same differentiation infrastructure as the CPU. TorchLean's tape records each
operation, retains its operands, selects its local vector-Jacobian product (VJP) and accumulates
the resulting gradients. Calling an ATen backward operator doesn't create a LibTorch autograd
graph.

The two routes come with different guarantees. For a generated kernel, `denotes_emit` proves that
the emitted source denotes the Lean expression it came from when its input reads are bounds-checked
loads, under a semantics of the emitted text that covers only what the emitter produces. Physical
buffers, launch coordinates, the runtime compiler, the driver and the GPU remain outside that proof.
For an ATen kernel there is no such theorem. The runtime selects the implementation of a registered
operator through a *kernel capsule*: a record of its shape, layout, value and VJP obligations, each
paired with its evidence (a runtime guard, a test suite, a shared definition or an explicit trusted
boundary). {ref "backend-selection"}[Backend Selection] describes how the planner chooses among
capsules.

# Building for NVIDIA and AMD GPUs

A plain build links a stub for the unavailable backend and needs no LibTorch SDK. It imports the
same Lean modules as a GPU build, but it can't open a GPU session. A GPU build needs a LibTorch SDK
of torch 2.13 or later:

```terminal
scripts/lake.sh -Kcuda=true \
  -Klibtorch_home=/path/to/libtorch build
```

Run this command from the repository root, replacing the path with the SDK directory that contains
`include`, `lib`, and `share/cmake/Torch/TorchConfig.cmake`. Setting `TORCHLEAN_LIBTORCH_HOME` has
the same effect, and without either setting the builder looks for `libtorch/` in the repository.
For AMD GPUs, `-Krocm=true` in place of `-Kcuda=true` builds the same backend against a ROCm build
of torch: the bridge's own device calls go to the HIP runtime, and generated kernels compile with
hipRTC. A ROCm torch names its devices `cuda`, so the `cuda` device and its settings keep their
meaning on AMD GPUs. {src "scripts/README.md"}[`scripts/README.md`] lists the ROCm settings.

In Lean, `backend := .maintained .cuda` selects the GPU, and on the command line `--device gpu` and
`--device cuda` both do. For a scalar type with native GPU tensors, an unavailable runtime is an
error. A model session over a scalar type without native tensor support runs on the CPU tape with a
diagnostic, without converting its values to a narrower type. Custom computations go further: they
run configured binary formats on the GPU, binary128 included, and record their gradients on the
same GPU tape ({ref "custom-computations"}[Custom Tensor Computations] lists the operations they
can record). Types outside the custom GPU interface use the CPU with a diagnostic. Neither path
hides a compilation or execution error behind a CPU fallback, and a build without these flags
still runs on the CPU.

A GPU build compiles TorchLean's C++ adapter and takes compiler flags, the C++ ABI and library
dependencies from the selected SDK's CMake package. ATen supplies the model-operation kernels.
Generated kernels also need the CUDA toolkit's NVRTC and driver libraries, or, in a ROCm build, the
hipRTC and HIP runtime that the torch wheel bundles. Keep the same SDK selection on later `build`,
`exe`, and `env` commands. The build helper records the SDK and compiler inputs, so a changed native
configuration can't silently reuse an incompatible adapter. The adapter calls torch only through
the LibTorch Stable ABI of torch 2.13, apart from one file for the backend settings and the CUDA
allocator. The tensor operations run with later torch runtimes too, while the allocator statistics
and controls support torch 2.13 through 2.15. `docs/TRUST_BOUNDARIES.md` lists every ATen operator
schema the adapter calls.

Compiling the adapter and opening a session are separate steps. A linked adapter still needs a
visible, supported GPU to open a GPU session, and a CPU build never executes the adapter, so a
successful CPU build is no evidence about the GPU backend.

To run two optimizer steps and print the selected kernel contracts:

```terminal
scripts/lake.sh -Kcuda=true \
  -Klibtorch_home=/path/to/libtorch exe torchlean quickstart_mlp \
  --device cuda --steps 2 --seed 2026 --show-backend
```

The report names the capsules `libtorch.linear`, `libtorch.relu` and `libtorch.mse_loss` and the
evidence for their contracts. Each of the model's two linear layers is one `linear` operation, the
affine map `W x + b`. A capsule describes the implementation selected for an operation, so the
report is not a trace of native calls or kernel launches. Its numerical field is the reduction
policy: a native accumulation is marked implementation-defined so that a certificate for a
fixed-left reduction can't be applied to it.

Both linear layers select the same `libtorch.linear` capsule, which the report lists once, and one
operation can launch several ATen kernels, so the number of report rows counts neither layers nor
launches. To measure speed, time the workload and record its SDK, shapes, device and runtime
settings.

# Executing a Linear Layer

A linear layer computes

$$`y=W x+b.`

For an unbatched input `x : [2]` and a weight `W : [8,2]`, the eager GPU path is roughly:

```
typed Tensor α [2]
    ↓ upload / existing CUDA handle
opaque contiguous buffer retaining its binary32, binary64, binary16 or bfloat16 dtype
    ↓ libtorch.linear: the native product W x
    ↓ plus the bias [8]
typed runtime Tensor α [8]
```

The product maps the two input coordinates to eight outputs, and the bias adds one value per
output. For a batch `x : [B,2]`, the same capsule computes `x Wᵀ` and broadcasts the bias over the
`B` rows. The Lean wrapper knows the logical shapes and element counts, but the device buffer is
opaque: no theorem reduces its contents. Before each FFI call, the wrappers check what they can
observe:

- the session targets the GPU
- the selected capsule implements the requested operation
- flat lengths match the logical shapes
- every shape axis, runtime index and element count fits the `UInt32` ABI of the adapter
- ranks, axes, strides and operation-specific dimensions are supported

Shape-erased values, output seeds and supplied gradients pass through `SomeBuffer.validate` before
any shape-derived indexing. Convolution and pooling also check their spatial products
independently, so a zero channel dimension can't hide an overflowing spatial shape, and their
forward wrappers validate the native output length as soon as the FFI call returns, before storing
the result on the tape.

These checks rule out many ABI and memory errors. They don't prove that ATen and its compiled
kernels compute the right arithmetic expression.

The backward pass divides the work the same way. For an output cotangent `δ : [8]`, the input
cotangent is `Wᵀδ` of shape `[2]`, the weight cotangent has shape `[8,2]` with entry
`δ[i] * x[j]`, and the bias cotangent is `δ` itself. These formulas determine which operands
backward must retain. A buffer of the right length is necessary for all three, but its length
can't show that the right operands or transpose flags were used.

For one row with weights `[1, 2]`, input `[0.25, -0.75]` and bias `0.1`, the preactivation is
`-1.15`. With cotangent one, the row contributes `[1, 2]` to the input gradient and
`[0.25, -0.75]` to the weight gradient. If ReLU follows, the negative preactivation makes the
incoming cotangent zero, and the tape has to compose the local rules in that order to obtain the
model's gradient.

# Kernel Capsules

A `KernelCapsule` is the audit record of one operator under one provider:

```
-- The record keeps dispatch identity separate from the
-- evidence for each obligation.
structure KernelCapsule where
  name             : String
  op               : Op.Wire
  provider         : Provider
  device           : Device
  trustLevel       : TrustLevel
  supportsForward  : Bool
  vjpMode          : VJPMode
  shapeContract    : Contract.Descriptor
  layoutContract   : Contract.Descriptor
  valueContract    : Contract.Descriptor
  vjpContract      : Contract.Descriptor
  numericalPolicy  : NumericalPolicy
```

In the source, two fields have defaults that this listing omits: `supportsForward` defaults to
`true` and `vjpMode` to `.none`. A capsule that keeps both defaults claims forward execution and no
backward support, and it still needs evidence for the forward claim.

The `op` field is the wire record of a registered operator, attributes included. The GPU capsules
are built from contracts. A `KernelContract` holds every capsule field except `op`, `provider` and
`device`, with each contract field reduced to its explanation and evidence, and a
`LibTorch.OpKernel.ofOp` entry carries one in its `contract?` field. `KernelContract.capsule` builds
the capsule of a contract for an operator, and `LibTorch.implementation.capsule? op` returns the
capsule of the contract of the entry for `op`.

Shape, storage layout, forward values and backward values each have their own descriptor. For a
`[2,3]` by `[3,4]` matrix product, the LibTorch capsule records:

```lean (name := gpuCapsuleRecord)
-- The evidence attached to each obligation.
def gpuMatmul :
    Op [.value [2, 3], .value [3, 4]] [.value [2, 4]] :=
  Op.matmul (m := 2) (n := 3) (p := 4) false false
    (fun h => nomatch h) (fun h => nomatch h)
    (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])

#eval do
  let cuda := LibTorch.implementation
  let some c := cuda.capsule? gpuMatmul
    | IO.println "no CUDA capsule"
  IO.println c.name
  IO.println s!"shape: {c.shapeContract.evidence.label}"
  IO.println s!"layout: {c.layoutContract.evidence.label}"
  IO.println s!"value: {c.valueContract.evidence.label}"
  IO.println s!"vjp: {c.vjpContract.evidence.label}"
```

```leanOutput gpuCapsuleRecord (whitespace := lax)
libtorch.matmul
shape: guarded at runtime by LibTorch bridge size/rank checks at the Lean/native boundary
layout: guarded at runtime by LibTorch bridge dtype, device, contiguity, and element-count checks
value: covered by test suite TorchLeanTest.CUDA.Graph
vjp: covered by test suite TorchLeanTest.CUDA.Graph
```

Shape and layout name the runtime check at the boundary, and value and VJP name the test suite
`TorchLeanTest.CUDA.Graph`. These are different kinds of assurance: a guard checks the current
call, while a test suite compares results on its selected cases. Printing a suite's name doesn't
run it or certify that a particular build passed it. No entry claims a theorem that ATen refines
the specification, and the `implementationDefined` reduction policy further limits which
arithmetic certificates apply.

## Contract Fields

The shape contract of matrix multiplication requires the inner dimensions to agree and determines
the result shape. Lean-side runtime guards and shape-indexed source objects usually discharge it. In
the `[8,2] × [2]` linear-layer example, the result has shape `[8]`.

The layout contract states how dimensions map to storage. In contiguous row-major storage, `[m,n]`
means the last axis varies fastest: the first `n` elements form the first row. The wrapper and the
native kernel must use the same convention, since a correct matrix formula applied to a transposed
native layout computes a different function.

For the `[8,2]` weight, row `i` occupies flat positions `2*i` and `2*i+1`. A column-major reading
would group values from different output neurons. Both readings use sixteen scalars, which is why
shape and layout have separate descriptors. Reshaping a view can preserve storage, whereas changing
the layout convention may require different strides or a physical copy.

The value contract names the mathematical function the forward result should refine. Its evidence
is a shared canonical definition, a runtime guard, a test suite, an explicit trusted boundary, or
`notApplicable`. There is no evidence variant for a Lean proof about the native code. Reports print
the evidence variant, so a reader can tell a checked input condition from a tested numerical
result.

The VJP contract records who owns the backward computation and which derivative specification it
implements. A capsule marked `backend-vjp` calls a backend derivative kernel inside TorchLean's tape
structure, and a capsule marked `torchLeanTape` composes its local VJP from TorchLean runtime
operations. A profile requesting `torchLeanTape` admits both kinds of capsule, since TorchLean owns
the graph and the reverse traversal in either case.

`LibTorch.OpKernel.ofOp op` is the CUDA implementation of the
{ref "registered-operators"}[registered operator] `op`, attributes included, or `none` where
LibTorch has none, and `LibTorch.Tape.apply` records an operator on the GPU tape
`Tape SomeBuffer` through its entry. An entry holds what the operator needs on the device: the
LibTorch kernel calls, the checks of shapes against the `UInt32` ABI, the node with its parents and
gradient flag, the workspace the node keeps for its backward (released with the tape), and the
release of every temporary buffer. An operator without an entry is an error on the GPU tape.

Every entry of `LibTorch.OpKernel.ofOp` except `detach`'s carries a contract from
`Backend.LibTorch`, and the entry's own capsule is that contract's capsule for the entry's
operator. `Session.apply` runs an entry only when `KernelCapsule.isImplementationOf` holds, that
is, when the entry's capsule and the selected one name the same operator, provider and device.
Under a reference CPU capsule, the operator's rule runs on the CPU tape. `detach` selects no
capsule: on the GPU it records its entry directly, and that entry carries no contract, so the CUDA
table offers no capsule for it.

```
-- The labels compared before an entry runs.
def isImplementationOf (entry selected : KernelCapsule) : Bool :=
  entry.op == selected.op && entry.provider == selected.provider &&
    entry.device == selected.device
```

The check compares labels and doesn't inspect the entry's code, so an entry with a false capsule
would only be caught by source review and execution checks. Numerical correctness rests on the
guard, test or trusted-boundary evidence.

To isolate the identity check, compare the LibTorch and reference capsules of the same matrix
product:

```lean (name := gpuHandlerIdentity)
-- Same operation, different provider and device.
#eval do
  let cuda := LibTorch.implementation
  let some selected := cuda.capsule? gpuMatmul
    | IO.println "no CUDA capsule"
  let entry :=
    (Reference.contract gpuMatmul).capsule .reference .cpu
      gpuMatmul
  let shown (c : KernelCapsule) : String :=
    s!"{c.name} @ {c.device.cliName}"
  IO.println s!"selected: {shown selected}"
  IO.println s!"entry   : {shown entry}"
  IO.println
    s!"runs    : {entry.isImplementationOf selected}"
```

```leanOutput gpuHandlerIdentity (whitespace := lax)
selected: libtorch.matmul @ cuda
entry   : reference.matmul @ cpu
runs    : false
```

Both capsules name the same operation, but their providers and devices differ, so the reference
implementation doesn't run under the CUDA capsule.

`KernelCapsule.isContractAligned` checks that each of the four contract fields holds a descriptor
of its own obligation. A value-refinement descriptor names a different obligation from a shape
descriptor, so moving it into the shape field makes the capsule inadmissible even though the
descriptor itself is unchanged:

```lean (name := gpuMisplacedEvidence)
-- Valid value evidence in the wrong field.
#eval do
  let cuda := LibTorch.implementation
  let some good := cuda.capsule? gpuMatmul
    | IO.println "no CUDA capsule"
  let moved :=
    { good with shapeContract := good.valueContract }
  let policy := Profile.checkedCUDA.policy
  IO.println s!"as registered : {good.isContractAligned}"
  IO.println s!"evidence moved: {moved.isContractAligned}"
  let ok := KernelCapsule.isAdmissible policy moved
  IO.println s!"planner admits: {ok}"
```

```leanOutput gpuMisplacedEvidence (whitespace := lax)
as registered : true
evidence moved: false
planner admits: false
```

`KernelCapsule.isAdmissible` calls `isContractAligned`, which is why the planner rejects the
modified capsule.

# Kernels Generated From Operator Rules

`LibTorch.OpKernel.generated op` is a second CUDA table, under the provider `torchLean`. Its
entries run kernels that `Kernel.Program.of` builds from the scalar functions of the operator's
rule in `Op.rule?`, at binary32 and binary64, and the emitter turns them into CUDA or HIP source
when an entry first runs. The table covers `reciprocal`, `leakyReLU`, `elu`, `softplus` with its
linear tail, `clamp` with frozen or tensor bounds on either side or both, `sign`, `safeInv`,
`safeDiv`, `addcmul`, `addcdiv`, `fma` and `lerp`, plus an entry that uploads the cast of a Boolean
condition.

Each kernel's expression evaluates to the function it was built from
(`Kernel.Program.evalAt_eq_reference`), and the emitted statements keep its order of operations
(`Kernel.Program.eval_emitLower_eq_reference`). The theorems of
{src "TorchLean/NN/LibTorch/Generated.lean"}[`Generated.lean`] state that the kernels' functions are
the rules' scalar functions. The kernels compile with floating-point contraction off and correctly
rounded division, so the device rounds each operation of a kernel as the CPU tape does. The
device's arithmetic, the runtime compiler and the buffers each entry passes to its kernels are not
covered by these proofs, and `TorchLeanTest.CUDA.Generated` compares every entry's values and
gradients with the CPU tape. A few pieces come from outside the generated code: ELU's exponential
and the exponential, `log1p` and sigmoid of softplus come from the vendor math library, and
`addcdiv`'s pullbacks, `lerp`'s magnitude of the weight and the values of `clamp` come from the
bridge's buffer operations, as in LibTorch's own entries. The entries' contracts record this.

The planner prefers LibTorch's entry. It takes the generated one where LibTorch has none, or where
the recorded device checks refused LibTorch's capsule on the linked backend (`Backend.Admission`,
described with the device tests below). An operator whose rule needs a function the kernel
language doesn't express, such as a transcendental function, a square root, rounding to an integer,
a NaN test or ReLU's NaN-propagating maximum, has no generated entry. The test checks that the
pointwise operators with a tensor result and neither entry are exactly the ones it lists, each with
its reason.

# Planning, Selection and Execution

Selection goes from descriptions to an executable call:

```
implementation tables
  the capsule each table offers per operator
       ↓ profile + availability + contract check
accepted plan
  capsules allowed under this policy
       ↓ implementation with the same identity
implementation entry
  operator/provider/device identities agree
       ↓ provider-aware runtime dispatch
executed operation
  the native symbol actually called
```

At the first step, `TorchLean.IR.Graph.accept` returns an `AcceptedGraphKernelPlan` only after
planning, grouping and the contract check have accepted every obligation. Execution then applies
the `KernelCapsule.isImplementationOf` identity check. Neither step probes the hardware. A
profile's `Availability` declares which devices and providers planning may consider, while GPU
session creation calls `LibTorch.requireNativeRuntime` to distinguish a working native runtime, a
native build with no visible GPU, and a build without LibTorch.

Profile metadata can be inspected on a machine with no GPU. The default profiles are:

```lean (name := gpuProfiles)
-- Forward assurance and ownership of the backward
-- traversal.
#eval do
  IO.println Profile.checkedCPU.summary
  IO.println Profile.libTorchCUDA.summary
```

```leanOutput gpuProfiles (whitespace := lax)
profile=checked_cpu device=cpu assurance=checked vjp=torchlean-tape
profile=libtorch_cuda device=cuda assurance=external vjp=torchlean-tape
```

Both profiles keep TorchLean's tape. The default GPU profile `libtorch_cuda` admits the explicitly
recorded LibTorch trust boundaries of operations without a retained GPU comparison, while tested
operations name their comparison. `Profile.checkedCUDA` rejects those trusted boundaries, for runs
that should use only tested operations.

The profile states who assembles and traverses the whole backward computation, and each capsule
records how one node computes its contribution. Lean composes matmul's local derivative from two
matrix products, so both entries say `vjp=torchlean-tape`. Convolution uses `vjp=backend-vjp`,
because its local rule calls a native backward primitive.

`Profile.checkedCUDA.planReport` prints the CUDA matmul plan, even in this CPU build:

```lean (name := gpuPlanReport)
-- Plan one CUDA operation from metadata. Printing the plan
-- does not launch it.
#eval do
  let p := Profile.checkedCUDA
  match p.planReport #[⟨_, _, gpuMatmul⟩] with
  | .ok report => IO.println report
  | .error e => IO.println s!"planning failed: {e}"
```

```leanOutput gpuPlanReport (whitespace := lax)
profile=checked_cuda device=cuda assurance=checked vjp=torchlean-tape
trusted-external capsules: none
  matmul: libtorch.matmul provider=libtorch trust=checked vjp=torchlean-tape
    reduction=implementation-defined
    shape: shape safety for matmul; guarded at runtime by LibTorch bridge size/rank checks at the
    Lean/native boundary
    layout: libtorch-cuda-view layout compatibility for matmul; guarded at runtime by LibTorch
    bridge dtype, device, contiguity, and element-count checks
    value: matmul forward refines its TorchLean semantics; covered by test suite
    TorchLeanTest.CUDA.Graph
    vjp: matmul torchlean-tape VJP refines its TorchLean semantics; covered by test suite
    TorchLeanTest.CUDA.Graph
```

The report names two runtime guards and one test suite for both the value and the VJP contract.
Its `checked` label has to be read together with those fields: it does not mean that matmul's
native implementation has been proved correct. The line `trusted-external capsules: none` says that
no selected capsule has the `trustedExternal` trust level, and it does not enumerate foreign code:
the `checked` LibTorch capsule still calls ATen. ATen, its dependencies and the compiled kernels
remain outside the Lean proof.

Availability and dispatch are checked at different points:

1. a plan rejects providers marked unavailable in its availability metadata
2. provider-aware wrappers reject a selected provider they don't implement

The GPU wrappers run only the LibTorch and generated providers, and attention only the LibTorch one.
If a profile selects another provider, execution fails with an error. There is no hidden CPU
fallback for an unsupported GPU operation, because moving a tensor between devices behind the user's
back would change both the performance and the execution claim.

# Unavailable Runtimes

A build without the native backend rejects a GPU request:

```terminal
# Show that a build without LibTorch rejects a requested
# CUDA session.
scripts/lake.sh build
scripts/lake.sh exe torchlean quickstart_mlp --device cuda --steps 1
```

Session initialization rejects the request. The CLI's `Device.cuda` value names the requested
target, while `LibTorch.requireNativeRuntime` checks whether this build can execute it.

The profile lookup is pure, so it names the CUDA profile even in this CPU-only guide build:

```lean (name := gpuDeviceTable)
-- A recognized device name and its maintained profile.
#eval do
  for d in [Device.cpu, .cuda] do
    let profile := Profile.maintainedForDevice d
    IO.println s!"{d.cliName}: {profile.name}"
```

```leanOutput gpuDeviceTable (whitespace := lax)
cpu: checked_cpu
cuda: libtorch_cuda
```

Every device has a maintained profile, so `Profile.maintainedForDevice` always returns one. Whether
the build can execute it is checked when a session opens, and an unavailable runtime is an error,
not a CPU run.

# ATen and Vendor Libraries

For the maintained model operations, the GPU provider is LibTorch. TorchLean's adapter calls ATen,
and ATen dispatches to implementations by tensor shape, dtype, device and runtime settings. Vendor
libraries such as cuBLAS, cuDNN and cuFFT sit below that interface on NVIDIA GPUs.

This layering locates the boundary. The Lean wrapper states the operation, the C++ adapter
expresses it through ATen, and the loaded torch runtime supplies the kernels. One ATen operator may
launch several kernels, and one TorchLean operation may need several ATen operators. A capsule
identifies the provider and the contract, not the exact kernel schedule or its speed.

# Operator Coverage

The eager GPU tape covers elementwise arithmetic and activations, reductions and broadcasting,
shape transforms, gather and scatter, dense and batched matrix multiplication, normalization and
softmax, one-, two- and three-dimensional convolution and transposed convolution, max, average and
smooth-max pooling, attention, spectral convolution and selective scan. Backward rules are recorded
as tape nodes. Differentiable real FFT and inverse real FFT have ATen routes too, with generic
differentiable reference implementations for interpreters that don't provide these runtime hooks.

Layer normalization and tanh-approximate GELU show the difference between semantics and
scheduling. Each is one operation on the TorchLean tape, with a local forward rule and VJP, and the
adapter can call an upstream operation or compose the formula from tensor operations without
changing who walks the tape. Matrix derivatives work the same way: TorchLean selects products such
as $`A^\mathsf{T}B` and $`AB^\mathsf{T}`, and ATen evaluates them. Calling those products doesn't
ask LibTorch autograd to reconstruct the model's graph.

Convolution, transposed convolution, max pooling and average pooling follow LibTorch's one-, two-
and three-dimensional operator families. The adapter handles TorchLean's typed shapes and tape ABI
and delegates the numerical work and the explicit backward operation to ATen. It doesn't emulate
higher-dimensional kernels or repair ATen's selection rules. A pooling window that ATen's pools
don't take, padding that differs between the two sides of an axis or an average with dilation,
runs one strided step per kernel offset in row-major order, so its sums and maxima fold in the
order of `Tensor.poolSum` and `Tensor.poolSelect`. Smooth-max pooling is a deliberate composition
too, because PyTorch has no corresponding primitive. It has the same one-to-three spatial-rank
limit and accepts any finite nonzero $`\beta` in the input dtype, negative values included.

Batch normalization with batch statistics, which group and instance normalization lower to, and
each pass of layer normalization run in generated row kernels, one block of threads a channel or
a row, along any axis without moving it. Their elementwise steps are the IEEE operations of the
formula in the dtype, and their row sums run in a fixed order of their own, as ATen's sums run in
an order of ATen's.

Not every TorchLean operation has a GPU implementation. Provider-aware wrappers reject unsupported
capsules and shapes, and they don't copy a tensor to the CPU and continue silently. The native
source map on `TorchLean.CUDA.LibTorch.Trusted` identifies the Lean declarations and the
corresponding implementation boundary, and the adapter sources live under `csrc/libtorch`.

For `Op.maximum`, `Op.minimum` and `Op.clamp`, the GPU entries compute the CPU tape's values. Both
tapes use the IEEE 754-2019 maximum and minimum: ATen's `maximum` and `minimum` propagate a NaN,
and at a pair of zeros the adapter takes the larger or the smaller one by a sum, so `+0` is above
`-0`. Thus `max(NaN, 1)` is NaN on both tapes, `max(+0, -0)` is `+0`, and `clamp` (which is
`minimum (maximum x lo) hi`) gives `+0` for `-0` between `+0` and `1`. The gradients agree as well.
`maximum` and `minimum` give each operand half of the cotangent at a tie or an unordered pair.
`clamp` has coefficient 1 strictly inside its bounds and 0 elsewhere at `ties = .interior`, its
default and `hardtanh_backward`'s convention, 1 on the closed interval at `.closed`, as in
PyTorch 2.13's `clamp_backward`, and 1/2 at an ordinary tie at `.split`, PyTorch 2.14's rule at
tensor bounds. Bounds at tensor ports receive the rest of the cotangent; which rule matches which
PyTorch version is documented at `Tensor.ClampTies`. `Op.fmax`, `Op.fmin` and `Op.remainder` have
no GPU entry in either table.

The CUDA table is a function of the operator, so we query it one operator at a time. Three of these
capsules register no VJP, and the table has no capsule for the last operator:

```lean (name := gpuCudaRegistry)
-- The capsule and VJP mode the CUDA table gives each
-- operator.
#eval do
  let cuda := LibTorch.implementation
  let ops : List (Σ ins outs, Op ins outs) :=
    [⟨_, _, gpuMatmul⟩, ⟨_, _, Op.relu (s := [4])⟩,
     ⟨_, _, Op.topkMask (s := [4]) ⟨0, by decide⟩ 2⟩,
     ⟨_, _, Op.rand (s := [4]) 7⟩,
     ⟨_, _, Op.bernoulli (s := [4]) 7⟩,
     ⟨_, _, Op.fmax (s := [4])⟩]
  for e in ops do
    let tag := (Op.encode e).tag
    match cuda.capsule? e.2.2 with
    | some c =>
      IO.println s!"{tag}: {c.name} vjp={c.vjpMode.label}"
    | none => IO.println s!"{tag}: no capsule"
```

```leanOutput gpuCudaRegistry (whitespace := lax)
matmul: libtorch.matmul vjp=torchlean-tape
relu: libtorch.relu vjp=backend-vjp
topkMask: libtorch.top_k_mask vjp=none
rand: libtorch.rand_uniform vjp=none
bernoulli: libtorch.bernoulli_mask vjp=none
fmax: no capsule
```

`Op.fmax` has no CUDA entry, so the maintained GPU profiles can't plan it.

Two of the forward-only entries create uniform random buffers and Bernoulli masks from a seed and
have no differentiable tensor inputs. The third is the top-k mask that routes tokens in a mixture of
experts. It is piecewise constant, so its derivative is zero wherever it exists, and the gradient
reaches the router through the kept probabilities instead.

Selective scan has a backward recurrence for its coefficients, inputs and initial state, and when
coefficients are shared across tokens, their gradients accumulate over time. On the eager GPU path
one native tape node runs that recurrence as its backward, and the CPU tape runs the pullback of the
operator's rule, `Tensor.selectiveScanBackward`.

A diagonal scan step has the form `h[t] = A[t] * h[t-1] + B[t] * x[t]`, with coordinatewise
products. Backward must account for both an input's immediate contribution and its effect on later
states. If `A[t]` or `B[t]` came from an input projection, returning their cotangents lets the
surrounding tape continue through that projection. Treating them as constants would keep the
forward recurrence but drop part of the model's derivative.

The Fourier route raises a different issue. A real input of length `n` stores only `n / 2 + 1`
complex bins, represented by a final real/imaginary axis of length two, so the inverse takes `n` as
an argument: lengths four and five both store three bins. Normalization and conjugate completion
are part of the operation, so its adjoint includes their scaling. Over the reals, the imaginary DC
coordinate (and the imaginary Nyquist coordinate for even lengths) has zero contribution and zero
derivative. Generic execution evaluates `Tensor.rfft` and `Tensor.irfft`, whose sums still multiply
those coordinates by zero coefficients and therefore propagate NaN and infinity, while the GPU
route uses ATen's Fourier operators. Agreement on the real-valued operation doesn't fix the
floating-point order or the behavior on nonfinite values.

Spectral layers compose these transforms with frequency selection and learned channel mixing in
Lean, then apply the inverse transform. LibTorch supplies the FFT and tensor primitives, and
TorchLean keeps the model composition, the local reverse computation and the buffers its tape
needs.

In the public API, `nn.functional.rfft` and `nn.functional.irfft` transform the last axis and keep
any leading batch dimensions. A real tensor of shape `[2, 3, 5]` produces packed coefficients of
shape `[2, 3, 3, 2]`: six independent length-five transforms, each storing three complex bins. Pass
`batch := [2, 3]` and the positive-length witness, and `n := 5` to the inverse. Both operations
accept `path := .denseReference` for the dense computation. An empty batch is allowed, but the
transform length must be positive.

# Batched Attention

A transformer block receives a tensor of shape `(batch, tokens, modelDim)`, and the same attention
layer, with shared projection matrices, applies to every batch entry. The specification and the
typed graph express exactly that: each sample goes through the existing attention node, so its
forward map, JVP and VJP are the definitions used for unbatched attention.

The eager GPU runtime schedules the work differently. It flattens `(batch, tokens)` for the four
shared projections and folds `(batch, head)` into the batch axis of the matrix multiplications.
LibTorch supplies the native tensor computations, while TorchLean keeps the hard-mask semantics
and sums the four projection-matrix gradients over the whole batch.

The verifier lowers batched attention to the per-sample graph, while the GPU executes one
batch-aware tape node. Regression tests compare the batched forward value, input gradient and
shared weight gradients with repeated single-sample attention. That comparison is runtime
evidence, and the ATen calls and native floating-point behavior stay under the capsule's stated
boundary.

Because the weights are shared, the comparison has to check parameter gradients as well as output
values. Every batch entry contributes to the same projection matrix, and a backward implementation
that kept only the last sample's contribution could still produce correct forward values and input
gradients. The layer sums those contributions. Any division by the batch size belongs to the
surrounding loss reduction and must not be applied a second time inside attention.

# Attention Forward and Backward

GPU multi-head attention has the contract `Backend.LibTorch.multiheadAttentionContract`
(`libtorch.multihead_attention`), and its tape node is composed in
{src "TorchLean/NN/LibTorch/Kernel.lean"}[`Kernel.lean`] from the buffer operations of
{src "TorchLean/NN/LibTorch/Attention.lean"}[`Attention.lean`]. For Q, K and V of shape
`(batch, n, d)`, `Buffer.attention` takes an optional support mask, the dimensions and a scale,
forms the scores, computes the probabilities P and multiplies P by V. Its `Except` result contains
both the output and P, and the tape retains Q, K, V and P for backward.

Given the output cotangent G, `Buffer.attentionBackward` composes the local rule in Lean:

$$`
\mathrm dP = GV^\mathsf{T},\qquad
\mathrm dS = P \odot \left(\mathrm dP -
  \operatorname{rowsum}(P \odot \mathrm dP)\right),
`

$$`
\mathrm dQ = \mathrm{scale}\,\mathrm dS K,\qquad
\mathrm dK = \mathrm{scale}\,\mathrm dS^\mathsf{T} Q,\qquad
\mathrm dV = P^\mathsf{T}G.
`

The row sum is broadcast across each row. Masked positions contribute zero, and fully blocked rows
have zero cotangents. Because the forward probabilities are kept, backward uses the same softmax
values as forward. LibTorch executes the matrix products and numerical primitives with gradient
recording disabled, and the tape owns and releases the saved buffers.

The scaled products keep the scale inside each contraction. A matrix whose product may have lost
range (a tiny or zero entry from a nonzero row and column, a product of extreme magnitudes, a
nonfinite intermediate) is flagged, and every entry of it is recomputed exactly: its exact value
over the rationals, rounded once to the buffer's format. The flags and the recomputation run on
the device, in kernels of
{src "csrc/libtorch/exact.cpp"}[`exact.cpp`], so neither pass reads a value back to the host.

Composed this way, attention materializes the full score and probability matrices. With B batch
entries, H heads and n tokens, P alone holds $`BHn^2` values ($`4BHn^2` bytes for `Float32`,
$`8BHn^2` bytes for `Float`). Scores, backward temporaries, projections and a mask add more, and
doubling the sequence length quadruples the probability storage. No fused attention kernel is
selected and no tiled-memory bound is guaranteed. The Lean composition still needs value and VJP
evidence for its native primitives.

# Hard Attention Masks

TorchLean's Boolean attention mask means:

```
true  = this key participates
false = this key has exactly zero softmax numerator
```

A fully blocked row has zero weights. The GPU path broadcasts the Boolean support mask over the
folded batch-head axis and applies hard-masked softmax to the score rows. Like the two-pass CPU
reference, it multiplies those zero weights by the values and the cotangents, so the row and its
gradients are zero at finite entries and NaN at an infinite or NaN entry.

Replacing blocked logits by a finite sentinel such as $`-1000` fails when the surviving logits are
smaller than the sentinel. With an allowed logit of $`-5000` and a blocked one set to $`-1000`, the
blocked entry is the largest score in the row and takes almost all the weight:

```lean (name := gpuSentinel)
-- Normalization over a finite sentinel against removal of
-- a blocked key.
#eval do
  let scores : Tensor Float [2] := [-5000.0, -1000.0]
  let mask : Tensor Bool [2] := [true, false]
  let sentinel := Tensor.softmax scores ⟨0, Nat.one_pos⟩
  let hard := Softmax.innermost scores (some mask)
  IO.println s!"finite sentinel : {sentinel}"
  IO.println s!"hard mask       : {hard}"
```

```leanOutput gpuSentinel (whitespace := lax)
finite sentinel : [0.000000, 1.000000]
hard mask       : [1.000000, 0.000000]
```

Only position $`0` may participate. The hard mask removes the other entry from the normalization
and leaves weight one on the allowed key, while the sentinel version keeps both scores in the
softmax, where their difference lets the blocked key dominate (the allowed weight prints as zero).
Negative infinity expresses a hard support restriction, with a separate convention needed for
fully blocked rows, and a finite additive bias approximates that restriction only when the
remaining score differences make the blocked weights negligible. PyTorch's attention interface
supports both Boolean masks and floating-point additive masks {Informal.citep pytorch2019}[].
{ref "backend-selection"}[Backend Selection] gives the general specification of the mask and the
theorem that makes the blocked weights exactly zero over the reals.

For a row where no key participates, the specification defines the result too:

```lean (name := gpuBlockedRows)
-- An ordinary masked row and the all-blocked case.
#eval do
  let row : Tensor Float [3] := [1.0, 2.0, 3.0]
  let scores : Tensor Float [2, 3] := [row, row]
  let mask : Tensor Bool [2, 3] :=
    [[true, true, false], [false, false, false]]
  IO.println s!"{Softmax.innermost scores (some mask)}"
```

```leanOutput gpuBlockedRows (whitespace := lax)
[[0.268941, 0.731059, 0.000000], [0.000000, 0.000000, 0.000000]]
```

The first row renormalizes over its two surviving keys, with weights in the ratio `1 : exp(1)`,
about `0.269` and `0.731`, and the blocked entry is exactly $`0`. The second row has no surviving
keys and returns zeros without dividing by zero. Returning zero is a convention we chose; rejecting
fully blocked rows would be another possible API. `Softmax.vec` records the convention in its
docstring, and the attention regression cases compare the runtime routes with that definition.
Attention's VJP holds the Boolean mask fixed while differentiating the numerical inputs, the
all-blocked case included.

The attention regression suite covers masked forward values, $`\mathrm dQ`, $`\mathrm dK`,
$`\mathrm dV` and fully blocked rows, on concrete cases. FlashAttention's online schedule is
`Tensor.scaledDotProductAttention` with `schedule := .online blocks`: online softmax over blocks
of keys of any size, for score matrices with any leading batch axes. Over the reals it computes the
two-pass value for every block size (`Tensor.scaledDotProductAttention_online_eq`), and
`TorchLean.Verify.RuntimeApprox.OnlineSoftmax` bounds the rounding error of its one-query iterator
in every IEEE format. GPU attention composes LibTorch primitives and doesn't run this schedule.
On the CUDA tape, two-pass attention keeps the softmax probabilities, which its pullback reads, and
not the scaled scores, which only its forward reads, so a recorded attention holds one
`[rows, keys]` matrix per head.

# Reduction Order

Every capsule carries the `NumericalPolicy` of its contract, and its reduction field is the part
that certificates consume. Compare the CPU reference contract of matrix multiplication with the
CUDA one:

```lean (name := gpuReduction)
-- The reduction-order field of one operation under two
-- providers.
#eval do
  let line (c : KernelContract) : String :=
    let p := c.numericalPolicy.reduction.label
    s!"{c.name}: reduction={p}"
  IO.println (line (Reference.contract gpuMatmul))
  let entry := LibTorch.OpKernel.ofOp gpuMatmul
  let some cuda := entry.bind (·.contract?)
    | IO.println "no CUDA contract"
  IO.println (line cuda)
```

```leanOutput gpuReduction (whitespace := lax)
reference.matmul: reduction=fixed-left
libtorch.matmul: reduction=implementation-defined
```

`fixed-left` says that the reference sums in one fixed order, so its result is reproducible and a
proof may quantify over that fold. `implementation-defined` leaves the GPU reduction tree, with its
block and warp geometry, to the implementation. A certificate for a fixed-left fold can't assume
that this kernel performs the same sequence of rounded additions.

Reduction order is one of several choices that affect native floating-point values:

- Hardware operations usually round to nearest-even, subject to instruction and library choices.
- Subnormal inputs may be preserved or flushed, depending on the hardware mode and the kernel.
- Multiplication and addition may be contracted into FMA.
- Parallel reductions can use a tree different from the pure interpreter's order.

Input and accumulator precision matter too. With the LibTorch controls in `Controls.lean`, a run
can permit TF32 for matrix products or cuDNN convolutions, or request IEEE input precision. Those
settings constrain the eligible implementations, but they don't specify every intermediate rounding
or the reduction tree. A native result's repeatability, its accuracy and its relationship to the
real-valued specification are separate questions.

Where the bits of a matrix product should not depend on the library's schedule,
`Session.Config.reproducibleMatmul` computes CUDA matrix products with the reproducible kernel
`FloatLib.Numerics.BlockedDot.kernelEntry` instead of cuBLAS, in binary32 and binary64. That
kernel sums fixed-width blocks of fused multiply-adds and adds the block partials from left to
right, so a finite or infinite entry has the same bits whatever the shape of the call, on devices
whose fused multiply-add and addition are IEEE 754's. `Session.Config.reproducibleConv` computes
convolutions the same way, as reproducible matrix products of their windows and kernels, instead
of calling cuDNN's convolution, and requires `reproducibleMatmul`.

The tree matters because floating-point addition isn't associative:

$$`(a+b)+c \ne a+(b+c).`

With three decimal literals, moving the parentheses changes the stored result, although the
default printer shows the same decimal text:

```lean (name := gpuAssoc)
-- Stored values and bits after the decimal printer has
-- hidden the difference.
#eval do
  let left := (0.1 + 0.2) + 0.3
  let right := 0.1 + (0.2 + 0.3)
  IO.println s!"left  = {left}"
  IO.println s!"right = {right}"
  IO.println s!"equal = {left == right}"
  IO.println s!"apart = {left.toBits - right.toBits} ulp"
```

```leanOutput gpuAssoc (whitespace := lax)
left  = 0.600000
right = 0.600000
equal = false
apart = 1 ulp
```

The two sums are one ULP apart, a difference that six printed digits hide
{Informal.citep goldberg1991}[]. FloatLib defines the formats and rounding operations, and
{ref "fp32-soundness"}[Float32 Soundness] explains how those values connect to rounded-real error
analysis.

This example uses Lean `Float`, so it shows binary64 rounding rather than a binary32 GPU kernel,
but both formats need the evaluation order specified. Here the two results are positive, finite
and adjacent, so subtracting their bit patterns counts ULPs. That subtraction isn't a general
distance for arbitrary signed values, infinities or NaNs.

A numerical certificate that should hold for several reduction trees needs an error model that
allows their different rounding steps, or a policy that fixes the steps it assumes.

# Runtime Precision and Determinism

The controls in {src "TorchLean/CUDA/LibTorch/Controls.lean"}[`LibTorch`] configure the linked SDK.
Set them before starting concurrent work, and record their readbacks with a numerical experiment.
This definition configures a run when it is called, and elaborating it doesn't touch a GPU:

```lean (name := gpuConfigure)
open TorchLean.LibTorch in
def gpuConfigure : IO Unit := do
  setMatmulPrecision .ieee
  setConvPrecision .ieee
  setDeterministic true
  IO.println (← version)
  IO.println s!"deterministic: {← getDeterministic}"
```

The adapter starts with IEEE precision requested for matrix multiplication and cuDNN convolution,
and `setMatmulPrecision .tf32` and `setConvPrecision .tf32` permit TF32 for the corresponding
binary32 operations. These are runtime permissions, not changes to a tensor's stored dtype:
binary64 buffers stay binary64. Neither `.ieee` nor `.tf32` establishes agreement with a FloatLib
evaluation or fixes every intermediate rounding step. Arbitrary FloatLib formats remain available
to the numerical specifications and interpreters, but these controls don't make GPU tensors
arbitrary-precision.

`setDeterministic true` requests strict deterministic algorithms and disables cuDNN benchmarking.
An operation without a deterministic implementation then reports an error instead of proceeding
with a warning. Strict determinism doesn't impose the reference left fold, guarantee equal bits
across SDK versions or GPU models, or make seeded randomness unnecessary. `setCuDNNBenchmark true`
is rejected while strict determinism is on, and `setCuDNNEnabled` separately controls whether the
native context may use cuDNN.

Repeatability and accuracy are different properties, even for a deterministic implementation. A sum
repeated in one order can reproduce the same bits every time and still differ from a sum in higher
precision. To measure both, keep the input tensor and index map fixed, repeat the operation and
collect the result bits (not rounded decimal strings), then compare them with a reference over the
same stored inputs at a stated precision. The number of distinct outputs measures repeatability,
and the error against the reference measures accuracy. Neither says anything about speed.

## Attention Controls and Runtime State

`setSDPEnabled` takes `.flash`, `.efficient`, `.math` or `.cuDNN` and a Boolean permission. These
SDK permissions don't select an implementation for TorchLean's composed attention: despite its
name, `libtorch.multihead_attention` runs the Lean composition of matrix products and softmax, and
its capsule reports `torchLeanTape` for the local VJP.

The tape saves ordinary Q, K, V and probability buffers, and backward receives those buffers and the
output cotangent explicitly. No native attention context holds a paired forward and backward
kernel. Configure precision and determinism before the workload, so that its numerical primitives
run under the intended settings.

A runtime setting must be read at the point where the program depends on it. The public controls
live in `IO`: run the setter, then the getter, in one sequence, as `gpuConfigure` does. Boolean
setters also check the readback, so a rejected request can't be reported as a successful
configuration.

Memory reporting follows the same rule: `LibTorch.MemoryStats.read` observes the native counters
when the action runs. Device selection is effectful as well. `deviceCount` reports the visible
devices, `currentDevice` reads the index selected for the calling thread, `setDevice` selects the
process's device, and `withDevice` selects one for the calling thread while an action runs. The
selection decides where uploads, random tensors and constants made from a value alone
(`Buffer.full`) are created; a constant made for a buffer (`Buffer.fullLike`, `zerosLike`) is
created on that buffer's device. A buffer stays on the
device it was created on, every operation runs on the device of its buffers and fails on buffers
from two devices, and `Buffer.toDevice` copies a buffer to another device. The copy waits for the
work that made the buffer and for nothing queued on the target, so a busy target does not hold up
the source's device. No selection migrates tensors. Without LibTorch, `version` reports
`unavailable`, `deviceCount` returns zero and `currentDevice` returns the stub index zero, but that
index doesn't indicate availability: the setters fail.

`deviceInfo` in {src "TorchLean/CUDA/LibTorch/DeviceInfo.lean"}[`LibTorch`] names a visible device
by index: its name, architecture, compute capability, multiprocessor count, clocks, memory bus
width, total memory and the release of the CUDA driver or, in a bridge built for ROCm, of the HIP
runtime, read in one native call. `currentDeviceInfo` reads the selected device, and
`DeviceInfo.format` gives one line for a benchmark header, so that runtime numerical evidence
records the device it was taken on. An index outside the visible count fails, and without LibTorch
every query fails.

# Memory Usage

The LibTorch allocator owns device storage and its reuse policy. TorchLean's counters report
something related but different: which logical payloads and Lean buffer wrappers are still owned.
The allocator statistics and controls require a torch runtime from 2.13 to 2.15, and other
versions return an error. Read both levels at the point in the workload whose memory matters:

```lean (name := gpuMemory)
def gpuPrintMemory : IO Unit := do
  let memory ← LibTorch.MemoryStats.read
  IO.println memory.format
```

`liveBytes` and `peakBytes` count logical payloads owned by TorchLean handles. A view can share
storage with another handle, so these counts can include the same storage twice, and an ATen
temporary or library workspace can own storage without any TorchLean handle. `allocCount` and
`freeCount` count payload lifetimes, not calls to the CUDA allocator. The wrapper counters also
include empty and explicitly released objects until Lean finalizes their wrappers. These ownership
counters are process-wide.

`allocatedBytes` and `reservedBytes` come from the LibTorch allocator for the selected device.
Allocations include library workspaces, such as a cuBLAS workspace, that can outlive every TorchLean
handle, so zero ownership counters need not mean zero allocated bytes. `peakAllocatedBytes` and
`peakReservedBytes` are the corresponding peaks. Reserved memory includes storage kept for reuse,
but reserved minus allocated is not a promise of immediately reclaimable memory. `deviceFreeBytes`
and `deviceTotalBytes` report the driver's view of the same device, and without LibTorch these
device counters are zero. Each field is read separately, so concurrent activity can make the report
differ from an atomic snapshot.

For example, retiring a temporary tensor can lower allocated bytes and leave reserved bytes
unchanged, because the allocator keeps the storage for another operation. An attention tape node
retains Q, K, V and the probabilities for backward, so dropping an unrelated local handle doesn't
free those saved buffers. Free device memory alone conflates allocator reuse with values the tape
still needs.

An application can set the selected device's allocation limit and later release unused cache:

```lean (name := gpuMemoryControls)
def gpuLimitMemory : IO Unit :=
  LibTorch.setPerProcessMemoryFraction 0.8

def gpuReleaseUnusedMemory : IO Unit :=
  LibTorch.emptyCache
```

The fraction must be finite and lie in `(0, 1]`. It sets the upstream allocator's limit, and it is
neither a cache-only allowance nor a reservation against other processes. Read it back with
`getPerProcessMemoryFraction`, allowing for native byte granularity. Setting the fraction doesn't
release live tensors.

`emptyCache` releases unused allocator blocks. Live parameters, optimizer state, saved forward
state and library workspaces stay allocated, so both allocated and reserved bytes may remain after
the call, and calling it after every operation throws away useful reuse. To time a completed phase,
`LibTorch.synchronize` waits for the selected device's work; record whether a measurement includes
that synchronization.

# Device Tests

Build against the SDK selected for the run, then run the maintained device checks:

```terminal
export TORCHLEAN_LIBTORCH_HOME=/path/to/libtorch
scripts/lake.sh -Kcuda=true build
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
scripts/lake.sh -Kcuda=true lint
```

The GPU suite compares GPU results with CPU execution and with reference values. It covers
numerical primitives, tape wiring, buffer ownership, transfers, shape validation, softmax,
attention, selective scan, FFTs, parameter sharing, the generated kernels, and training runs.
Attention checks inspect forward values and input cotangents, hard masks and fully blocked rows
included. Convolution (grouped, dilated and padded, value and the three pullbacks, against the CPU
rule of `Op.conv`), max, average and smooth-max pooling over a minibatch, batch normalization with
batch or running statistics, and gather and scatter all have retained comparisons with the CPU
tape. Each check covers its specific inputs and configuration, so the SDK's kernels are tested on
the exercised cases only.

`Backend.Admission.runs` records the checked runs of `gpu_checks list`, the subset of these checks
that runs one per process on a GPU node. On an NVIDIA A100 with CUDA 13.0 and torch 2.13.0, all 38
checks passed. On an AMD Instinct MI355X with HIP 7.2 and torch 2.13.0+rocm7.2, 36 of 37 passed.
The one failure is the `numerics` check: ROCm's ATen cross-entropy returns zero for a loss that
TorchLean's semantics compute as the least subnormal number. That run refuses no capsule, because
refusing cross-entropy over an error that small would block too many models. On AMD GPUs ATen's
kernel therefore runs it, and its result can differ from TorchLean's semantics in that subnormal
tail. A capsule that
a recorded run does refuse is not selected on that backend, and its operator runs on a generated
entry or fails to select, with the refusal in the message.

A capsule names its test source but doesn't store a passing result for the current build. To
assess a run, keep its complete test output with the revision, SDK, driver, GPU and relevant
settings. The planner blocks and scalar calculations on this page establish only what those
examples evaluate.

Passing device checks shows that their cases worked on the recorded configuration. A claim that
ATen, its dependencies, the compiler and the GPU refine every TorchLean specification would need a
further argument. Those components remain part of the implementation boundary described in
`docs/TRUST_BOUNDARIES.md` and in the capsule records.

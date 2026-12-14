import VersoManual
import TorchLean.NN.Sequential.Literal
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.Optimizer.Constructor
import TorchLean.NN.Session.Selection
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Sequential.Execution
import TorchLean.Verify.CROWN.Arithmetic
import TorchLean.NN.Backend.Graph
import TorchLean.NN.Backend.LibTorch
import TorchLean.CUDA.LibTorch.Controls
import TorchLean.NN.IR.CustomRule
import TorchLean.NN.IR.Tangent
import TorchLean.NN.IR.Program
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax
import TorchLean.NN.Attention.CausalMask
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.IR.OpGraph
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Tensor.Op.Pointwise.Real

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean Backend.Device
open Backend Contract
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

/-! Guide page: how the backend planner chooses an implementation for an operation. -/

#doc (Manual) "Backend Selection" =>
%%%
tag := "backend-selection"
file := "Backend-Selection"
%%%

The backend planner decides which implementation runs each registered operator. A model or a
graph asks for matrix multiplication, attention or a reduction without naming an implementation,
and the planner chooses one under a *profile*, which fixes the device, the provider preference, the
required VJP mode and the assurance policy. It either returns an accepted plan or explains why it
couldn't make one.

A device name alone doesn't identify an implementation. TorchLean's GPU attention, for instance,
composes matrix products and softmax in Lean over ATen primitives, and its intermediate storage,
backward rule and supporting evidence all belong to the choice. The planner therefore works with
kernel capsules, records that keep these contracts as data.

The maintained registry has three implementation tables, in preference order. The LibTorch table
offers GPU capsules backed by ATen, on NVIDIA or AMD devices. The generated table offers GPU
capsules for kernels that TorchLean generates from operator rules ({ref "gpu-and-cuda"}[GPU
Execution] describes both). The reference table offers CPU capsules that run each operator's rule on
the CPU tape. A table may decline an operator, or decline it at some attributes. When no admissible
capsule covers an operator, planning fails with an error that names the operator and the device, and
the planner never substitutes a capsule of another device. The one substitution happens within the
GPU: an operator whose LibTorch capsule is missing, or refused on the linked backend by a recorded
device check (`Backend.Admission`), takes its generated capsule if it has one.

Selection proceeds in these steps:

$$`
\text{operation}+\text{profile}+\text{available providers}
\longrightarrow \text{capsule}
\longrightarrow \text{audit}
\longrightarrow \text{contract check}
\longrightarrow \text{accepted kernel}
\longrightarrow \text{implementation}.
`

Planning is a pure function, so in the examples below it runs during elaboration, before any
kernel executes and without a GPU.

Each device has a maintained profile:

```lean (name := bsDevices)
-- Inspect maintained policy defaults without probing a
-- device or launching a kernel.
#eval do
  for d in [Device.cpu, .cuda] do
    let profile := Profile.maintainedForDevice d
    IO.println s!"{d.cliName}: {profile.name}"
```
```leanOutput bsDevices
cpu: checked_cpu
cuda: libtorch_cuda
```

A run that needs other implementations or evidence supplies a complete profile instead
(`backend := .supplied profile`) and runs on the device that profile's policy names.

The two lines name maintained profiles; they are not the results of hardware probes. The CPU
default uses checked assurance. The GPU default admits the explicitly recorded LibTorch trust
boundaries of operations without a retained numerical comparison, and `Profile.checkedCUDA`
rejects those operations instead. Because planning doesn't probe the hardware, a tool can inspect a
GPU plan on a machine that can't execute it, and missing coverage shows up before any data transfer
or training.

A profile's provider preference is `auto`, `prefer p` or `only p`. Under `auto` and `only p` the
planner takes the first admissible capsule in table order, and `only p` admits no other provider.
Under `prefer p` it first looks for an admissible capsule of provider `p` and otherwise takes the
first admissible one; `Profile.checkedCUDA` prefers LibTorch this way. An eager session has three
handlers: the reference provider on the CPU, and the LibTorch and generated providers on the GPU.
It rejects a capsule of any other provider or device before it runs, so a new provider also needs
an implementation in the runtime.

# Kernel Capsules

Take scaled dot-product attention. Its GPU capsule describes a Lean composition of matrix products
and softmax, with an explicit local VJP over saved probabilities. LibTorch supplies the numerical
primitives, and TorchLean owns the tape, the saved buffers and the parameter gradients. The
capsule's contract covers this composition; it doesn't select a fused attention implementation or
record a LibTorch autograd graph.

A `KernelCapsule` records these properties:

```
-- These fields describe an implementation contract before
-- any implementation runs.
structure KernelCapsule where
  name : String
  op : Op.Wire
  provider : Provider
  device : Device
  trustLevel : TrustLevel
  supportsForward : Bool
  vjpMode : VJPMode
  shapeContract : Contract.Descriptor
  layoutContract : Contract.Descriptor
  valueContract : Contract.Descriptor
  vjpContract : Contract.Descriptor
  numericalPolicy : NumericalPolicy
```

The `op` field is the wire record of a registered operator of `TorchLean.Op`: the constructor name
in `tag`, such as `matmul`, and the shapes and attributes the operator was built with. A capsule
therefore describes one operator at one set of attributes.

A `KernelContract` is a capsule without its operator, provider and device: name, trust level,
forward and VJP support, layout, the explanation and evidence of the four contract fields, and the
numerical policy. `KernelContract.capsule` builds the capsule of one operator for a provider and a
device, and every claim in it names that operator's record. `Reference.contract op` is such a
contract, and so is the `contract?` of a `LibTorch.OpKernel.ofOp` entry. The planner selects a
capsule only when its device, provider, VJP mode and trust level fit the requested profile.

An `Implementation` is a named table that maps each registered operator to the capsule it offers,
or to `none`. The LibTorch table offers the capsule of the contract of each `LibTorch.OpKernel.ofOp`
entry (every entry except `detach`'s carries one), the generated table the capsule of each
`LibTorch.OpKernel.generated` entry, and the reference table the capsule of each operator with a
reference contract. Attention has no table of its own: `multiheadAttention` is an ordinary operator
in the LibTorch and reference tables. A downstream provider can put another table ahead of these
with `Profile.withImplementations`, without a new model class or a new branch in the graph walker.
Either way the model lowers to registered operators, and the planner finds an admissible capsule
for each operator or reports the one it couldn't cover.

Registry validation rejects duplicate implementation names:

```lean (name := bsModules)
-- Duplicate implementation names are an error even if each
-- table offers valid capsules.
#eval Registry.validate
  #[Reference.implementation, Reference.implementation]

#eval Registry.validate Registry.maintained
```
```leanOutput bsModules
Except.error "duplicate backend implementation `reference`"
```
```leanOutput bsModules
Except.ok ()
```

A table answers for an operator together with its attributes, so it can offer a capsule at some
attributes and decline others. The LibTorch table, for example, offers `cat` of two parts along any
axis but not of three, and `topkMask` only along the last axis. All maintained profiles share the
three tables, and the device filter applies when a plan is made, not when a table is registered.
Distinct tables can offer the same operator, and the profile's preference and the table order
decide between them.

{src "TorchLean/NN/Backend/Capsule.lean"}[`Capsule.lean`] defines the record and the tables, and
{src "TorchLean/NN/Backend/Registry.lean"}[`Registry.lean`] the maintained list. The installation
guide has an [overview from a model to a
kernel](https://lean-dojo.github.io/TorchLean/installation/#from-a-model-to-a-kernel).

# Contracts and Evidence

Two implementations can accept matrices of the same shape and still differ in memory layout,
computed value or backward support. A capsule's contract records these obligations beside the shape
check.

Each claim is one of shape safety, compatibility with a named tensor layout, refinement of a
forward specification, refinement of a VJP specification, or `vjpUnavailable` for a forward-only
capsule. Before planning, TorchLean checks that each descriptor has the right obligation kind and
operation, and that a VJP descriptor names the capsule's declared VJP mode.

Moving a value test into the shape field of the portable attention capsule, for example, makes the
descriptor disagree with its assigned obligation:

```lean (name := bsMisfiled)
-- Keep the value claim intact but deliberately assign it to
-- the wrong obligation. Scores [3, 3], values [3, 2], no
-- mask.
def bsAttend :=
  Op.attentionFromScores (batch := []) (rows := 3)
    (keys := 3) (width := 2) .unmasked

def bsPortable : KernelCapsule :=
  (Reference.contract bsAttend).capsule .reference .cpu
    bsAttend

def bsMisfiled : KernelCapsule :=
  { bsPortable with
    name := "demo.misfiled"
    shapeContract :=
      Descriptor.tested
        (.valueRefinement bsPortable.op)
        "value test filed as shape evidence" "demo suite" }

#eval (bsPortable.isContractAligned,
  bsMisfiled.isContractAligned)
```
```leanOutput bsMisfiled
(true, false)
```

A misaligned capsule is not just reported. `KernelCapsule.isAdmissible` requires
`isContractAligned`, so the planner never selects it. Here `Implementation.single` builds a table
that offers only that capsule for its operator:

```lean (name := bsMisfiledPlan)
-- The malformed descriptor must prevent selection, not
-- merely appear in a warning.
#eval planOp Profile.checkedCPU.policy
    #[Implementation.single "demo" bsMisfiled] bsAttend
  |>.map fun k => k.capsule.name
```
```leanOutput bsMisfiledPlan (whitespace := lax)
Except.error "no admissible kernel capsule for op
  attentionFromScores on device cpu"
```

A value test in the shape field is rejected rather than counted as shape evidence, and in the same
way a forward-only capsule can't present `.none` as a VJP refinement.

`Contract.Evidence` has five kinds of evidence:

- `sharedDefinition names` records that the implementation calls the named canonical definitions
  directly, which is shared code rather than a separate floating-point accuracy guarantee
- `runtimeGuard name` records validation performed at an execution boundary
- `testSuite name` records a regression or differential test suite
- `trustedBoundary reason` names code whose correctness is assumed for the claim
- `notApplicable` records an obligation that the capsule intentionally does not provide.

There is no "proved" evidence variant, because no descriptor carries a Lean proof that a native
implementation is correct. A capsule states which canonical definitions it calls, which guards and
tests stand behind it, or that it delegates to code TorchLean doesn't check. In proof-carrying code
{Informal.citep necula1997}[], a producer ships a checkable certificate with its binary. A capsule
carries a weaker record, a classified claim with the source of its evidence, so the checker verifies
the classification against the caller's policy and doesn't verify the kernel.

`NumericalPolicy` has one field, `reduction : ReductionPolicy`, whose values are `fixed order` and
`fixedOrExact order` for a `Tensor.ReduceOrder`, `implementationDefined`, and `notApplicable`.
Among the portable capsules, the matrix product records its own order, by default the left fold of
the tensor semantics (`fixed .leftFold`), and the scaled matrix product records
`fixedOrExact order`: its own order unless its checked arithmetic selects exact replay. Every
LibTorch GPU capsule of a reduction or accumulation records an implementation-defined reduction,
so a fixed-left range trace can't be reused for an ATen schedule merely because both capsules
implement `matmul`. The runtime has precision and deterministic-algorithm controls, but the capsule
doesn't audit their readbacks or specify every rounding, subnormal and multiply-add choice.

Trust has two levels, `checked` and `trustedExternal`. Both maintained profiles accept `checked`
capsules whose evidence is shared definitions, guards and tests. A capsule whose value contract
rests on a trusted boundary is admitted only under the `external` policy, even when the capsule
itself is labelled `checked`, because the contract check reads the evidence and not the label.

Alignment checks that each claim sits in its assigned field. Whether a named test adequately covers
the claim is a separate question about the test and the implementation.

For a matrix product, layout and numerical policy answer different questions. Layout determines
which stored elements are read as each row and column, and the reduction policy determines the order
in which the products are added. Two implementations can agree on every address and still differ
in the last bits because of their summation orders. A shape check catches incompatible matrix
dimensions but establishes neither numerical relationship, which is why a capsule carries several
obligations instead of one correctness label.

# Kernel Plans

Planning is a pure function from a profile and a list of operators to a plan or an error message,
so a plan can be printed. Each operator is passed with its ports, as `⟨_, _, op⟩`. This helper
prints one block per selected capsule:

```lean (name := bsPlan)
-- Print the selected implementation and the evidence
-- relevant to its forward values.
def bsRows (profile : Profile)
    (ops : Array (Σ ins outs, Op ins outs)) : IO Unit := do
  match profile.planOps ops with
  | .error e => IO.println s!"planning failed: {e}"
  | .ok plan =>
    for k in plan.kernels do
      IO.println s!"{k.op.tag} -> {k.capsule.name}"
      IO.println s!"  provider {k.capsule.provider.label}, \
        trust {k.capsule.trustLevel.label}"
      IO.println s!"  reduction \
        {k.capsule.numericalPolicy.reduction.label}"
      let value := k.capsule.valueContract.evidence.label
      IO.println s!"  value: {value}"

-- A [2, 3] by [3, 4] matrix product.
def bsMatmul :
    Op [.value [2, 3], .value [3, 4]] [.value [2, 4]] :=
  Op.matmul (m := 2) (n := 3) (p := 4) false false
    (fun h => nomatch h) (fun h => nomatch h)
    (Shape.CanBroadcastTo.refl [])
    (Shape.CanBroadcastTo.refl [])

#eval bsRows Profile.checkedCPU
  #[⟨_, _, bsMatmul⟩, ⟨_, _, Op.relu (s := [2])⟩]
```
```leanOutput bsPlan
matmul -> reference.matmul
  provider reference, trust checked
  reduction fixed-left
  value: uses canonical definition TorchLean.Op.rule? directly
relu -> reference.relu
  provider reference, trust checked
  reduction n/a
  value: uses canonical definition TorchLean.Op.rule? directly
```

The portable matrix product commits to a fixed left fold, and `relu` reports `n/a` because a
pointwise operation performs no reduction. These are the labels a range trace or a benchmark record
should quote, and {ref "runtime-approximation"}[Runtime Approximation] explains how the summation
order enters the error analysis.

A plan is an ordinary value computed before any kernel launches, and operators with dedicated GPU
kernels plan on the CPU too:

```lean (name := bsGap)
-- A scan along the first axis of [5, 2] and a real FFT of
-- length 8. Both have rules, so the reference table has a
-- capsule for each.
#eval do
  let ops : List (Σ ins outs, Op ins outs) :=
    [⟨_, _, Op.selectiveScan (s := [5, 2])
        ⟨0, by decide⟩ false false⟩,
     ⟨_, _, Op.rfft (s := [2, 8]) ⟨1, by decide⟩ 8
        (by decide)⟩]
  for op in ops do
    match Profile.checkedCPU.planOps #[op] with
    | .ok plan => IO.println s!"{plan.capsuleNames}"
    | .error e => IO.println e
```
```leanOutput bsGap
#[reference.selectiveScan]
#[reference.rfft]
```

The LibTorch table offers native capsules for `selectiveScan` and `rfft`, and the reference table
offers one for every operator with a rule in `Op.rule?` except `detach`, so the CPU profile plans
both, and its tape runs each operator's rule.

The `reference.matmul` and `reference.relu` rows show how to read a successful plan: the name
identifies the implementation family, the provider identifies its owner, and the value-evidence line
names the evidence source. Printing the report doesn't run any test suite, since the planner's
input is the registered evidence record. A benchmark that stores only `checked_cpu` loses these
per-operation choices, while storing the selected capsules keeps later changes in preference or
registry order visible.

## Attention on the GPU

Selecting `libtorch.multihead_attention` selects TorchLean's Lean-composed attention. ATen chooses
the implementations of its numerical primitives, and no fused attention provider is selected. The
public controls in {src "TorchLean/CUDA/LibTorch/Controls.lean"}[`LibTorch`] still expose the SDK's
flash, efficient, math and cuDNN attention permissions.

This definition changes the SDK's flash permission when called, and leaves TorchLean's attention
composition unchanged:

```lean (name := bsSDPControl)
def bsDisableFlash : IO Unit :=
  LibTorch.setSDPEnabled .flash false
```

`getSDPEnabled` reads the permission back. TorchLean's attention calls matrix-product and softmax
primitives directly, so these permissions don't govern its forward or backward execution.

The planner can inspect and reject the capsule before any data transfer, but an accepted plan
doesn't establish that the request fits in device memory: attention materializes the full score
matrix and saves the probabilities, which takes memory quadratic in the sequence length.
{ref "gpu-and-cuda"}[GPU Execution] follows those buffers through forward and backward.

# The Online Attention Theorem

TorchLean's specification of FlashAttention is the online schedule of
`Tensor.scaledDotProductAttention`, and its theorem is a precise target for refinement:

```lean (name := bsFlash)
-- The tiled schedule against the two-pass schedule,
-- over the reals.
#check @Tensor.scaledDotProductAttention_online_eq
```
```leanOutput bsFlash (whitespace := lax)
@Tensor.scaledDotProductAttention_online_eq : ∀ {batch : Shape} {rows keys depth width : ℕ}
  (query : Tensor ℝ (batch ++ [rows, depth])) (key : Tensor ℝ (batch ++ [keys, depth]))
  (value : Tensor ℝ (batch ++ [keys, width])) (scale : ℝ)
  (mask : Option (Tensor Bool [rows, keys]))
  (weights : Option (Tensor ℝ (batch ++ [rows, keys]))) (blocks : Softmax.BlockPartition),
  query.scaledDotProductAttention key value scale mask weights (Softmax.Schedule.online blocks) =
    query.scaledDotProductAttention key value scale mask weights
```

With `schedule := .online blocks`, `Tensor.scaledDotProductAttention` folds the blocks of each
score row from a running maximum, keeping a normalizer and a weighted sum that are rescaled whenever
a block raises the maximum, and divides them at the end. The theorem says that over the reals the
result is two-pass attention for every block partition, mask and multiplier
{Informal.citep flashattention2022}[], so the tile sizes don't change the denotation. This is what
justifies a semantic graph rewrite, and it is the statement a fused implementation can be asked to
refine. `Softmax.Online.onlineAverage_error` bounds the rounding error of the one-query iterator,
and no memory-traffic model is defined. The axiom audit of the theorem gives:

```lean (name := bsAxioms)
-- Inspect logical dependencies of the specification
-- theorem, not native-kernel evidence.
#print axioms
  Tensor.scaledDotProductAttention_online_eq
```
```leanOutput bsAxioms (whitespace := lax)
'TorchLean.Tensor.scaledDotProductAttention_online_eq' depends on
  axioms: [propext, Classical.choice, Quot.sound]
```

The audit lists the three standard Lean axioms and no `sorryAx`. The theorem is in
{src "TorchLean/Verify/RuntimeApprox/OnlineSoftmax/Real.lean"}[`OnlineSoftmax/Real.lean`].

The theorem is about a Lean specification over the reals and doesn't compare CPU and GPU
arithmetic. The LibTorch attention capsule records the runtime guards, regression tests and
`checked` trust level of the actual implementation, which composes matrix products and a softmax
rather than the online schedule. Connecting PTX or a library call to the specification would take a
further refinement argument over Float32 arithmetic, layout, the compiler and the hardware, and no
capsule field can stand in for it.

# VJP Modes

Inference needs a forward value. Training also needs the value to stay connected to the derivative
rule the optimizer uses. `VJPMode` has three values:

- `none`: the capsule supplies no reverse rule, and a profile asking for it requests forward
  execution only
- `torchLeanTape`: the capsule composes its local VJP from TorchLean runtime operations
- `backend` (printed `backend-vjp`): the capsule supplies its local VJP through a native bridge
  routine, without recording an autograd graph.

A profile requesting `torchLeanTape` admits either kind of local VJP and keeps TorchLean's tape and
backward traversal. A profile requesting `backend` requires the native local rule. Attention's
capsule uses `torchLeanTape`: Lean computes its matrix products and the explicit softmax VJP over
tape-owned probabilities, then adds the input cotangents to the contributions of the surrounding
graph. There is no LibTorch autograd graph to traverse, and the reverse accumulation is the
classical construction {Informal.citep baydin2018}[].

On the GPU, attention always goes through LibTorch, and there is no separate composed-attention
provider to select. Its registered contract `Backend.LibTorch.multiheadAttentionContract`
(`libtorch.multihead_attention`) records the shape checks, the hard-mask convention, the local VJP
and the implementation-defined reduction order.

No-grad sessions request `none` automatically, and during training a differentiable operation can't
select a forward-only capsule. Seeded random sources are the deliberate exception: they create
non-differentiable values and need no local VJP of their own.

Keep the selected capsule names with an experiment. A preference alone doesn't identify what ran,
and `libtorch.multihead_attention` leaves the implementation choices of its numerical primitives to
the SDK.

# Boolean Attention Masks

TorchLean gives Boolean attention masks one semantics across specifications and runtimes: a blocked
entry contributes exactly zero to the softmax numerator, as if its score were negative infinity. On
the GPU, the composition forms zero numerators for blocked entries and handles fully blocked rows
explicitly. Additive score biases are a separate operation. {ref "modern-models"}[Modern Models]
runs the mask against PyTorch and states the theorem that makes the blocked weights exactly zero
over the reals.

Replacing blocked scores by a large negative sentinel and calling an ordinary softmax computes a
different function. The original transformer paper writes the mask as $`-\infty` before the
softmax {Informal.citep transformer2017}[], and $`\exp(-\infty)=0` exactly, but a sentinel is
finite and its exponential isn't zero. TorchLean therefore builds the softmax numerators directly:
an allowed entry contributes $`\exp(\text{score}-m)`, where $`m` is the largest allowed score, and
a blocked entry contributes exactly `0`. In the three-token causal example below, rows are queries
and columns are keys. A query may attend to its own position and earlier ones, so the entries above
the diagonal are blocked:

```lean (name := bsMaskHard)
-- Each row is a query, and the causal mask excludes keys
-- strictly to its right.
def bsScores : Tensor Float [3, 3] :=
  [[1.0, 2.0, 3.0],
   [0.5, 0.0, -0.5],
   [2.0, 2.0, 2.0]]

def bsHard : Tensor Float [3, 3] :=
  Softmax.innermost bsScores (some (Attention.causalMask 3))

#eval bsHard
```
```leanOutput bsMaskHard (whitespace := lax)
[[1.000000, 0.000000, 0.000000], [0.622459, 0.377541, 0.000000], [0.333333, 0.333333, 0.333333]]
```

Every entry above the diagonal is `0.000000`. In the real specification each nonempty row sums to
one, and the printed Float entries approximate those weights. The first query has one allowed key,
which receives all the mass. The second row normalizes its first two scores, and the third is
uniform because all three keys are allowed and their scores are equal.

In row two, the allowed weights are in the ratio $`\exp(0.5)/\exp(0)`, so the first key receives
about `0.622459` and the second `0.377541`. The third key receives no mass, although its score is
finite. A provider that accepts a Boolean mask must preserve this contract. Multiplying the weights
by the value vectors then keeps the blocked value from contributing through that attention edge.
Causality of a whole model also depends on its other paths, such as convolutions and any unmasked
attention layers.

## Finite Sentinels

The same scores, with a sentinel substituted and an ordinary softmax applied, give a small weight to
a position the query may not see. The first number is scaled by $`10^{12}` because `Repr Float`
prints six decimals and the leak is smaller than that:

```lean (name := bsMaskLeak)
-- Scale the tiny blocked weight so six-decimal formatting
-- cannot hide the leak.
def bsSentinel (m : Float) : Tensor Float [3, 3] :=
  Tensor.softmax
    (Tensor.zipWith (fun s ok => if ok then s else m)
      bsScores (Attention.causalMask 3)) ⟨1, Nat.one_lt_two⟩

#eval (Tensor.get2 (bsSentinel (-30.0)) 0 2 * 1.0e12,
  Tensor.get2 (bsSentinel (-1.0e30)) 0 2,
  Tensor.get2 bsHard 0 2)
```
```leanOutput bsMaskLeak
(0.034425, 0.000000, 0.000000)
```

With a sentinel of $`-30`, the future token still receives about $`3.4\times10^{-14}` of the
attention mass, and a comparison with a larger tolerance would miss it. Because the weight is
nonzero, the output is not exactly independent of the future value, so a theorem claiming that
independence would need extra hypotheses or a different masking definition. With a sentinel of
$`-10^{30}` the exponential underflows and the leak is exactly zero in this evaluation, but that
depends on the floating-point format and the scores, whereas the hard-mask definition sets blocked
numerators to zero directly.

## Fully Blocked Rows

Padding can produce a query row in which every key is blocked. Subtracting the row maximum from
equal sentinel values then leaves zeros, whose exponentials don't underflow. Hard masking defines
the row to be zero:

```lean (name := bsMaskEmpty)
-- A fully blocked row distinguishes hard masking from equal
-- finite sentinels.
#eval Softmax.innermost bsScores
  (some (Tensor.full [3, 3] false))

#eval Tensor.softmax
  (Tensor.zipWith (fun s ok => if ok then s else -1.0e30)
    bsScores (Tensor.full [3, 3] false))
  ⟨1, Nat.one_lt_two⟩
```
```leanOutput bsMaskEmpty (whitespace := lax)
[[0.000000, 0.000000, 0.000000], [0.000000, 0.000000, 0.000000], [0.000000, 0.000000, 0.000000]]
```
```leanOutput bsMaskEmpty (whitespace := lax)
[[0.333333, 0.333333, 0.333333], [0.333333, 0.333333, 0.333333], [0.333333, 0.333333, 0.333333]]
```

The second result spreads attention uniformly over three forbidden keys: every sentinel equals the
row maximum, every shifted exponent is $`\exp(0)=1`, and normalization divides by three. The
weights are ordinary finite numbers, so a check for NaN or infinity wouldn't detect the error.

The all-false case exercises a different part of the definition from the causal triangle. A causal
row always has its diagonal entry available, while a fully blocked row has no mass to normalize.
Defining its result as zero gives padding and empty visibility a specified behavior, instead of
treating three equally forbidden keys as three equally plausible ones. A parity test should include
this case, because triangular examples don't expose the uniform rows of the sentinel version.

## Exact Zero over the Reals

The evaluations above use one score matrix and one dtype. The general specification states that
every strict-future coordinate of a causal attention matrix is zero, over the reals, where
$`\exp` has its usual laws:

```lean (name := bsMaskThm)
-- Instantiate the general future-zero theorem at three
-- tokens and a zero score tensor.
open Softmax in
example (i j : Fin 3) (hij : i.val < j.val) :
    Tensor.get2 (Softmax.innermost
      (α := ℝ) 0 (some (Attention.causalMask 3))) i j = 0 :=
  innermost_causalMask_eq_zero 0 i j hij
```

`innermost_causalMask_eq_zero` in
{src "TorchLean/NN/Attention/CausalMask.lean"}[`CausalMask.lean`] holds for every sequence
length, every score tensor and every strict-future pair, so the instance above is just its
application. The proof applies the general blocked-coordinate lemma to the causal mask; that lemma
handles the empty-row branch and simplifies the zero numerator through real division, without any
appeal to an exponential underflowing. A capsule on any provider is measured against this
specification, not against another implementation's tolerance.

# Contract Checks

Planning and acceptance are separate steps. Planning finds capsules for the operations, auditing
turns their contract fields into obligation reports, and the evidence check classifies those
reports under an `AssurancePolicy`. Acceptance for execution also rechecks the full `KernelPolicy`.

The steps in the implementation are:

1. `Availability` states the devices and providers declared for planning, and drops capsules that
   a recorded device check refuses on the linked backend (`Availability.admitsCapsule`). Eager
   execution performs the separate linked-library and hardware probes before launching a
   kernel.
2. `Registry` supplies the implementation tables, and `Planner` chooses one `PlannedKernel` for
   each operator among the capsules the tables offer for it. These choices form a
   `KernelPlan`. For a graph, `IR.Graph.plan` plans one capsule for the operator of each
   runtime-relevant node, and `Grouping` coalesces adjacent nodes served by the same capsule.
3. `Audit` reads the four contract descriptors of each selected capsule off the plan
   (`PlannedKernel.contracts`) and reports whether any of them is trusted external
   (`KernelPlan.isUsingTrustedExternal`).
4. `KernelPlan.checkContracts policy` filters the obligations whose evidence the policy does not
   accept. Its result is a `Check`: `accepted`, or `rejected` with the failing
   `KernelObligation`s. The complete acceptance gate also checks policy compatibility. Eager
   execution receives an `AcceptedKernel` for each operation, and graph planning produces an
   `AcceptedGraphKernelPlan` that a graph executor could consume. Nothing in the runtime executes
   from this graph metadata.
5. An eager session runs the selected capsule with the implementation of its provider and device:
   the operator's rule on the CPU tape for a reference CPU capsule, or, on the GPU tape, the
   operator's `LibTorch.OpKernel.ofOp` entry for a LibTorch capsule and its
   `LibTorch.OpKernel.generated` entry for a generated one. The entry's own capsule must name the
   same operator, provider and device (`KernelCapsule.isImplementationOf`). For any other capsule,
   execution fails before entering a different provider's code.
6. `Report` renders providers, trust levels, VJP modes, reduction policies, and per-obligation
   evidence for logs and benchmark records.

To isolate the evidence check, take a capsule whose forward-value evidence is an assumption and
whose other descriptors come from the LibTorch capsule of `bsMatmul`. This is a constructed
diagnostic plan, not a new provider or an executable selection:

```lean (name := bsCheck)
-- Change one evidence field, then hold the plan fixed.
#eval do
  let cuda := LibTorch.implementation
  let some base := cuda.capsule? bsMatmul
    | IO.println "no CUDA capsule"
  let cap : KernelCapsule :=
    { base with
      name := "demo.assumed_matmul"
      valueContract :=
        { base.valueContract with
          evidence :=
            .trustedBoundary "demonstration assumption" } }
  let plan : KernelPlan :=
    { kernels := #[{ op := cap.op, capsule := cap }] }
  let policies : List AssurancePolicy :=
    [AssurancePolicy.checked, AssurancePolicy.external]
  policies.forM fun (policy : AssurancePolicy) => do
    match KernelPlan.checkContracts policy plan with
    | .accepted => IO.println s!"{policy.label}: accepted"
    | .rejected reports =>
      for r in reports do
        IO.println s!"{policy.label}: rejected \
          {r.capsuleName} {r.obligation.label}"
        IO.println s!"  {r.evidence.label}"
```
```leanOutput bsCheck
checked: rejected demo.assumed_matmul value
  trusted boundary: demonstration assumption
external: accepted
```

One obligation out of four fails, and the report names it: the forward value. Shape and layout
still have runtime guards, and the VJP still names its regression suite, so the `external` policy
accepts the assumption while keeping the other obligations. The real contract of the matmul entry
of `LibTorch.OpKernel.ofOp` has test-suite evidence for its forward value; the example changes that
field to expose the policy boundary. Neither result is a numerical comparison, since the example
only checks which evidence classes the policy permits.

Before running an implementation, the eager runtime selects an accepted capsule for each operator
it records and keeps the first acceptance of each capsule name for its report. It then runs the
implementation of the selected provider and device, or fails if none is linked, so a reported
selection is not a record of completed calls. Inspection tools can also keep rejected graph plans
and explain why they failed.

`AcceptedKernel` carries a proof that `PlannedKernel.isAcceptable policy = true`. This gate checks
operation identity, forward support, contract alignment, trust, provider, device, VJP mode and
evidence, and `AcceptedGraphKernelPlan` carries the corresponding result for the groups derived from
its stored graph plan. A diagnostic plan alone doesn't authorize execution, since these accepted
values require the complete gate to succeed.

`AssurancePolicy` has one field, `allowTrustedExternal`. The `checked` policy leaves it false and
admits shared definitions, runtime guards, test suites and `notApplicable`. The `external` policy
sets it true and also admits trusted boundaries. This one record decides both which capsules the
planner may select (by trust level) and which evidence the selected capsules may rely on (by
evidence kind), and `IR.Graph.accept` uses the profile's policy for both. Diagnostic checks such as
`bsCheck` compare policies without producing an executable accepted value. Provider preference
chooses among admissible implementations, and the evidence check is a separate filter: asking for a
provider can't override an obligation's rejected evidence.

The evidence check accepts exactly when the list of rejected obligations is empty. It establishes
that every selected capsule rests on evidence classes the caller agreed to. It doesn't establish the
numerical correctness of any kernel, and no registered capsule claims a proof. The sources are
{src "TorchLean/NN/Backend/Audit.lean"}[`Audit.lean`] and
{src "TorchLean/NN/Backend/ContractCheck.lean"}[`Check.lean`].

At the FFI boundary, the maintained GPU wrappers also perform concrete checks. Convolution and
pooling validate rank and dimension conversion, nonzero strides, representable element counts,
buffer lengths and operation-specific domains, such as a finite nonzero smooth-max $`\beta` after
conversion to Float32, and the C++ adapter repeats the critical size and overflow checks. These
guards prevent malformed calls. They complement a mathematical value-refinement argument and don't
replace it.

Capsules record reduction order and layout but have no scalar-type field. Which arithmetic and
buffer format actually execute is determined by the runtime configuration and the native conversion
checks, and a capsule label alone doesn't certify how they relate.

# The Device in the Model API

The model API doesn't depend on these implementation details. Every device uses the same builder,
and the device is an ordinary argument:

```lean (name := bsRuntime)
-- Changing the device does not alter the builder's input
-- and output shapes.
def bsModel : nn.Builder (nn.Sequential [4] [1]) :=
  nn.Sequential![nn.linear 4 8, nn.op .relu, nn.linear 8 1]

def bsTrainer (device : Backend.Device) :=
  Trainer.create bsModel
    { objective := .mse
      optimizer := optim.adam { lr := 0.01 }
      backend := .maintained device }

#check bsTrainer cuda
```
```leanOutput bsRuntime (whitespace := lax)
bsTrainer cuda : Trainer [4] [1]
  { backend := Selection.maintained cuda,
    optimizer := optim.adam { lr := 1e-2 },
    objective := autograd.Model.Loss.mse }.target
```

The type's third index is the trainer's target, which Lean prints as the `target` field of the
configuration. On every device that field keeps its default, `.value [1]`, a target tensor of the
output's shape, which is also the default of the index. The trainer's type is therefore
`Trainer [4] [1]` on every device: the device isn't part of the model's interface, and switching
it can't change which inputs the model accepts. The same holds for a bare runtime configuration:

```lean (name := bsConfig)
-- Reading a configuration's device performs no runtime
-- compatibility check.
#eval ({ backend := .maintained cuda :
    Session.Config }).device.cliName
```
```leanOutput bsConfig
"cuda"
```

This block reads the configuration's device without validating or executing it. A build without
LibTorch rejects the request when the session opens.

# Planning a Graph

The earlier examples planned a flat list of operators. Graph planning (`IR.Graph.plan`) plans the
registered operator of each node and records the source node identities, since some nodes need no
kernel and adjacent selections of the same capsule can share one audit row. Each planned kernel
names its node and the wire record of its operator, printed below by its tag. Here the model is
lowered to the graph IR and its plan inspected. The plan is diagnostic, since eager execution
selects an implementation per operator.

```lean (name := bsGraphPlan)
-- Retain source node ids so each selected capsule can be
-- traced to the lowered model.
def bsBuilt : nn.Sequential [4] [1] :=
  nn.build 2026 bsModel

def bsGraph : Except String IR.Graph :=
  (IR.lowerForward
    (nn.Sequential.forward bsBuilt (α := Float))
    (nn.initialState bsBuilt)).map (·.graph)

#eval show IO Unit from do
  let g ← IO.ofExcept bsGraph
  let plan ← IO.ofExcept
    (g.plan Profile.checkedCPU.policy
      Profile.checkedCPU.availability
      Profile.checkedCPU.implementations)
  IO.println s!"nodes {g.nodes.size}, \
    planned {plan.kernels.size}"
  for k in plan.kernels do
    IO.println s!"  {k.nodeId} {k.op.tag} \
      -> {k.capsule.name}"
```
```leanOutput bsGraphPlan (whitespace := lax)
nodes 8, planned 3
  3 linear -> reference.linear
  4 relu -> reference.relu
  7 linear -> reference.linear
```

The plan has three kernels for eight nodes. The five other nodes are the input and the four weight
and bias constants: `input` and `const` nodes plan nothing, and neither does a `detach` node, which
`Graph.check` has checked against its parent. A constant weight tensor is data the executor already
holds, and it needs no kernel.

Every kernel here comes from the `reference.*` family, because `Profile.checkedCPU` declares CPU
availability and the reference table is the only one with CPU capsules. Under a GPU profile the
same graph selects LibTorch capsules for the same operations; the audit rows change and the graph
doesn't.

Each `nn.linear` is one `linear` node, reading its weight, its bias and its input, and one kernel of
the plan, at any leading shape of the input. The four constants hold the model's two weight
matrices and two biases. Reading the plan at this level locates a provider gap without touching the
model's shape interface.

## Kernel Groups

Adjacent nodes that selected the same capsule for the same operation form one `KernelGroup`. The
lowered MLP graph has no such adjacent pair:

```lean (name := bsGroups)
-- Count audit groups separately from the kernels
-- represented by those groups.
#eval show IO Unit from do
  let g ← IO.ofExcept bsGraph
  let plan ← IO.ofExcept
    (g.plan Profile.checkedCPU.policy
      Profile.checkedCPU.availability
      Profile.checkedCPU.implementations)
  let grouped := plan.toCoalescedGroups
  IO.println s!"kernels {plan.kernels.size}, \
    groups {grouped.groups.size}"
  for gr in grouped.groups do
    IO.println s!"  {gr.nodeIds} {gr.op.tag}"
```
```leanOutput bsGroups (whitespace := lax)
kernels 3, groups 3
  #[3] linear
  #[4] relu
  #[7] linear
```

The two `linear` kernels select the same capsule, but the ReLU between them keeps them apart, so
no two neighbours agree on an operation. Grouping matters for a graph that repeats one operation,
such as this one written by hand:

```lean (name := bsChain)
-- Consecutive identical ReLU contracts can share an audit
-- row while retaining three nodes.
def bsChain : IR.Graph :=
  { nodes :=
      #[.input 0 (.value [4]),
        .op ⟨_, _, TorchLean.Op.relu (s := [4])⟩ #[⟨0, 0⟩],
        .op ⟨_, _, TorchLean.Op.relu (s := [4])⟩ #[⟨1, 0⟩],
        .op ⟨_, _, TorchLean.Op.relu (s := [4])⟩ #[⟨2, 0⟩]]
    outputs := #[⟨3, 0⟩] }

#eval show IO Unit from do
  let plan ← IO.ofExcept
    (bsChain.plan Profile.checkedCPU.policy
      Profile.checkedCPU.availability
      Profile.checkedCPU.implementations)
  let grouped := plan.toCoalescedGroups
  IO.println s!"kernels {plan.kernels.size}, \
    groups {grouped.groups.size}"
  for gr in grouped.groups do
    IO.println s!"  {gr.nodeIds} {gr.op.tag} \
      {gr.capsule.name}"
```
```leanOutput bsChain (whitespace := lax)
kernels 3, groups 1
  #[1, 2, 3] relu reference.relu
```

Three ReLU nodes give three planned kernels and one audit row, and the row says that nodes `1`,
`2` and `3` rest on the same evidence. As the module docstring of
{src "TorchLean/NN/Backend/Grouping.lean"}[`Grouping.lean`] puts it, grouping "does not translate
graph semantics, fuse operations, or claim that a group executes as one kernel launch." The three
ReLU nodes still run as three operations. Fusing them would be a semantic rewrite, which needs a
theorem of the kind {name}`Tensor.scaledDotProductAttention_online_eq` provides, not a grouping
pass.

## Accepted Plans

Checking the contracts of a graph plan returns the accepted record with its policy check:

```lean (name := bsAcceptGraph)
-- Only the accepted branch carries evidence of the complete
-- policy gate.
#eval show IO Unit from do
  let g ← IO.ofExcept bsGraph
  match g.accept Profile.checkedCPU with
  | .error e => IO.println s!"planning failed: {e}"
  | .ok (.accepted accepted) =>
    IO.println s!"accepted under \
      {accepted.policy.assurance.label}"
    IO.println s!"{accepted.capsuleNames.size} rows, \
      distinct capsules:"
    for n in accepted.capsuleNames.toList.eraseDups do
      IO.println s!"  {n}"
  | .ok (.rejected _ failures) =>
    for failure in failures do
      IO.println s!"rejected: {failure.message}"
```
```leanOutput bsAcceptGraph (whitespace := lax)
accepted under checked
3 rows, distinct capsules:
  reference.linear
  reference.relu
```

The `.accepted` constructor holds a proof of `groupedPlan.isAcceptable policy = true`, which
rechecks operation identity, forward support, contract alignment, trust, provider, device, VJP
ownership and contract evidence for every grouped kernel. A graph executor can therefore require an
`AcceptedGraphKernelPlan` and get that check from its argument. The runtime doesn't execute from
this record, though: graph planning and auditing are diagnostic, and eager execution selects and
runs an implementation per operation.

The accepted report has three rows but two distinct capsule names. A repeated name means that one
implementation contract serves several nodes, not that the nodes share a result or a launch.
Grouping compares complete capsule records, evidence and numerical policy included, so capsules
with the same name and different obligations can't share an audit group. Because the source node
identifiers are stored, a diagnostic can trace a rejected contract back to the graph operations
that depend on it.

# What a Backend Report Establishes

These statements have different strengths:

- "the example ran on the GPU" reports an execution path
- "the GPU matched the CPU reference on this test suite" reports finite parity evidence
- "the fused attention spec equals standard attention" cites a Lean semantic theorem
- "the Lean composition over ATen primitives implements the attention spec" requires an
  implementation refinement argument
- "this LibTorch build passed the attention tests" reports the tested cases and configuration,
  while the foreign implementation remains outside the Lean proof.

A backend report records the selected providers and their declared evidence. Kept beside a
benchmark, with the execution results, the SDK version and the runtime settings, it identifies the
intended implementations. On its own it doesn't establish that those implementations ran.

A shape guard, for example, can't justify a claim about attention's numerical result. Follow the
selected capsule's value obligation to its cited test or trusted boundary, then check what that
evidence covers. The retained GPU comparison of `maximum` and `minimum`, for instance, checks their
pullbacks bit for bit at ties, infinities, signed zeros and NaN operands, but their values on
finite nonzero inputs only. At a NaN or a signed zero, the GPU values rest on the adapter's
construction of the IEEE 754-2019 maximum and minimum, not on that comparison.

{ref "run-configuration"}[Run Configuration] documents the runtime API, and
{ref "gpu-and-cuda"}[GPU Execution] the native implementation.
{ref "runtime-approximation"}[Runtime Approximation] relates reduction order and Float32 rounding
to real-valued specifications. The
[Installation page](https://lean-dojo.github.io/TorchLean/installation/) lists the platform
commands and the profiles wired into the repository.

# References

The framework whose tensor library supplies GPU execution is {Informal.citet pytorch2019}[], the
fused attention algorithm is {Informal.citet flashattention2022}[], reverse-mode accumulation is
surveyed by {Informal.citet baydin2018}[], and the proof-carrying-code approach used for comparison
is {Informal.citet necula1997}[].

- PyTorch, [C++ and LibTorch API](https://docs.pytorch.org/cppdocs/), and the
  [`torch.nn.attention`](https://docs.pytorch.org/docs/stable/nn.attention.html) backend selector
  for the SDK permissions exposed by the controls above.
- NVIDIA, [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/).
- Lean, [validating proofs](https://lean-lang.org/doc/reference/latest/ValidatingProofs/), for what
  `#print axioms` is checking.

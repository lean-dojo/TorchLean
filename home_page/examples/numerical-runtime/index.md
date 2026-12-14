---
title: Numerical Runtime Certificates
---

We use both graph certificates and roundoff proofs to study the numerical error in a computation.
A graph certificate assigns an enclosure to every intermediate tensor of a `TorchLean.IR.Graph`
and is checked against one concrete execution in TorchLean's bit-level semantics of the
certificate's FloatLib binary format (binary32 in the example below). A roundoff theorem, which
`roundoff` generates from the Lean code of an operation, bounds the floating-point error of that
operation for every input that satisfies its premises. Both depend on the order in which sums are
reduced, which gets its own section, and the last section composes forward, backward and optimizer
bounds over a training step.

## Graph certificates

Our example is a small two-layer MLP:

```text
input [1,2]
  -> matmul [2,3]
  -> add bias [1,3]
  -> ReLU
  -> matmul [3,1]
  -> add bias [1,1]
```

Its graph is a `TorchLean.IR.Graph`, a graph of registered operators and their dependencies.
Weights and biases are ordinary constant nodes, and no `MLP` tag reaches the checker, which sees ten
IR nodes: the input, four constants, two matrix multiplications, two additions and a ReLU. Each
supported operation, such as matrix multiplication or ReLU, has a range rule, so the same checker
applies to any graph assembled from supported operations.

The source is `TorchLeanExamples/DeepDives/Floats/GraphNumericalCertificate.lean`, where
`MLP.graph`, `MLP.sources`, `MLP.payload`, `MLP.certificate` and `MLP.replay` define the graph, the
inputs, the certificate and the replay used below. The example also defines a corrupted range for
the checker to reject. It builds with the other examples, from the TorchLean repository:

```bash
scripts/lake.sh build TorchLeanExamples
```

The checker runs in five steps.

### 1. Operation coverage

`rangeTransfer?` gives each supported operator, by its constructor of `TorchLean.Op`, a rule that
computes its output range from its input ranges. TorchLean checks coverage before propagation
starts. If a rule is missing, it reports the node id and the operation name and stops.

### 2. Range propagation

We supply binary32 intervals for the input and each parameter tensor. These intervals are the
assumed ranges of their values. Matrix multiplication uses outward-rounded products and a declared
accumulation order, addition uses directed endpoints, and ReLU restores the nonnegative lower bound
of the hidden activation.

The resulting range trace has one row per node, recording the node id, the operation, the input
enclosures and the derived output enclosure.

### 3. Kernel plans

For each operation, the kernel planner selects a kernel capsule (a description of an
implementation) and records its provider, device, layout requirements, forward and reverse-mode
ownership, reduction policy and trust classification. We use the checked portable CPU profile,
because its fixed left-to-right matrix accumulation matches the canonical tensor semantics.

A range rule must support the selected numerical policy. For example, a rule for left-to-right
accumulation can't be used for a provider that advertises a different reduction order. The audit
records the selected plan, but it doesn't prove that native kernels executed it.

Scaled matrix products have a separate rule, because multiplying by the scale only after the dot
product can overflow before a small scale brings the result back into range. During replay, the
scale (a scalar graph operand) is checked against its source range. The reference policy allows
the ordinary left fold or recovery from the original finite coefficients, and an
implementation-defined native reduction doesn't satisfy it. As with the other rules, real
enclosure evidence and the concrete binary32 replay are separate checks.

### 4. Certificate checking

`generateChecked` generates a certificate and checks it immediately. It recomputes the ranges and
the kernel plan from the supplied graph and source assumptions and reads the certificate off that
reconstruction, so the two agree by construction. An imported certificate goes through `check`,
which runs the same reconstruction and compares the profile name, the ranges and the kernel audit
with the certificate, rejecting any mismatch. The returned checked value also stores the profile
and the graph used for these calculations.

These are consistency checks, not a unique fingerprint of the graph or of the range transfers. A
change that leaves all the comparisons unchanged need not be rejected.

### 5. Binary32 replay

`execute` evaluates the stored graph in TorchLean's bit-level semantics of the certificate's
format, binary32 here. Every intermediate tensor must be finite and lie in the enclosure
regenerated for its node. The run rejects NaN, infinity, malformed payloads, missing constants and
out-of-range intermediates.

A successful replay means that this concrete binary32 execution passed the stored graph
certificate. It doesn't, by itself, turn an interval endpoint calculation into a theorem about
every real input. A `NumericalCertificate.RealEnclosure` supplies inclusion evidence for one real
execution of the same graph, with its own input, payload and node trace. Paired with the checked
replay, it yields pointwise error bounds from the shared interval widths. A guarantee over an entire
source region would need this evidence for every admissible real input, and this example doesn't
construct it.

The certificate covers the forward graph only. Reverse graphs, whose nodes carry proofs of forward
and gradient error bounds, are a separate representation (see [Training-step
bounds](#training-step-bounds)), and the certificate example doesn't construct those proofs.

### Other architectures

For another model, we build it as a graph of registered operators and check that every operation
has a range rule. No architecture-specific wrapper is needed:

```lean
let _ <- TorchLean.NumericalCertificate.requireCoverage graph
```

A node counts as covered when its operator has a range rule and it has one output of scalars, and
the error names the nodes that aren't.

Covered graphs use the same certificate and replay APIs, subject to the shape, finite-range,
payload and backend-policy checks above. If an operation is missing, add its executable transfer to
`rangeTransfer?` and prove the corresponding exact-real enclosure rule. The transfer extends range
generation, and the enclosure rule is needed before the generated range can support
`NumericalCertificate.RealEnclosure`. If execution needs another provider, give it an
`Implementation` that offers a `KernelCapsule` for each operator it runs (for example with
`Implementation.ofContracts` and a `KernelContract` per operator), and add it to the profile with
`Profile.withImplementations`. The planner then offers that implementation, under the profile's
availability and assurance policy, to every architecture that uses those operators.

## Roundoff bounds

`roundoff` builds numerical-error proofs from the existing Lean computation. The analysis is
FloatLib's, and `TorchLean.Verify.RuntimeApprox.Roundoff` registers TorchLean's tensors with it: it
follows tensor operations and reductions into their scalar arithmetic and composes the errors with
FloatLib's proved numerical rules. Here it is applied to the backward function of an autograd
operation:

```lean
import TorchLean.Verify.RuntimeApprox.Roundoff
import TorchLean.NN.VJPOp
import TorchLean.Tensor.ConfiguredBinary

open TorchLean
open FloatLib.Floats

roundoff theorem gradient_error :=
  fun {shape : TorchLean.Shape} (input upstream : Tensor Binary32 shape) (index : shape.Coord) =>
    ExecFloat.Binary.toReal
      (((Tensor.full shape (2 : Binary32) * input) * upstream : Tensor Binary32 shape) index)
```

The declaration generates a conditional theorem for every coordinate of the tensor. Its statement
contains the real reference, the error budget and the conditions the proof needs: computed values
that are finite and inputs within range. Applying it requires proving those conditions. The
operation code stays polymorphic over the scalar type, and the numerical laws keep their format
parameters. Here we choose binary32, and the underlying IEEE rules state their format and
finiteness assumptions.

The same works for a function of our own. We write it once over any scalar `α`, the way TorchLean's
operators are written, and a `roundoff mixed theorem` states its bound for every IEEE format at
once, with the conditions it needs as premises. FloatLib's `#roundoff_check` then evaluates that
theorem at chosen inputs to measure how tight it is. For the squared distance between
`[0.1, 0.2, 0.3]` and `[0.3, 0.1, 0.25]` in binary32, the error is `3.874e-9` and the bound
`1.788e-8`, a factor of 4.62 (a report at those inputs, not a proof). The
[runtime-approximation README](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/RuntimeApprox/README.md#using-roundoff-on-your-own-function)
has the whole example. An operator declared with
[`custom_op`]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
gets its bound this way too, as `f.mixedError`, in a file that imports
`TorchLean.Verify.RuntimeApprox.Roundoff.CustomOp`.

### Absolute and mixed error

`roundoff theorem` states an absolute bound, `|computed - reference| ≤ budget`.
`roundoff mixed theorem` states instead that the computed value is finite and has a mixed error
`MixedError computed reference r a` (that is, `|computed - reference| ≤ r * |reference| + a`)
against the exact computation on the decoded inputs. Where it can, the analysis derives the
finiteness of intermediate values from range conditions on the inputs and budgets, and those
conditions become the theorem's premises.

The distinction matters for small values. A gradient of about $2\times10^{-9}$ can be replaced by
zero and still pass an absolute-error tolerance of $10^{-7}$. A mixed bound keeps the leading
digits of a small exact value whenever `a` is much smaller than `|reference|`. Sums of terms of one
sign keep a relative error weighted by their magnitudes, and exact operations (such as a finite
`x - x` or a dot product with a one-hot vector) add no error at all. Cancellation, however, leaves
an absolute error.

In `TorchLean/Verify/RuntimeApprox/Roundoff/Operators.lean`, the log-softmax theorems show the
difference at a single input. For logits $[0,-20]$ and upstream gradient $[1,0]$, the stable
backward code keeps a gradient of about $2.06\times10^{-9}$ where the conventional subtraction
returns zero. We compare the public backward operation with the real gradient at the original
logits, $\exp(-20)/(1+\exp(-20))$. In binary32 the stable result has absolute error at most
$10^{-16}$ and relative error at most $10^{-7}$, and is strictly positive. Lean evaluates the
binary32 result exactly, and FloatLib's exponential enclosure supplies the real-number bounds.

### Elementary functions

On an IEEE format the exponential, the logarithm, `expm1`, `log1p` and `Context.expMul` are
FloatLib's correctly rounded functions. Each call rounds its real result once (half an ulp), and
the conditions keep that result below the overflow threshold. Sine, cosine and the hyperbolic
functions use FloatLib's rational enclosures instead, so their budget contains the distance from
the computed value to the enclosure and is known only once the value is computed. The configured
`asin`, `acos`, `atan` and `atan2` are correctly rounded too. In a file that imports
`TorchLean.Verify.RuntimeApprox.Roundoff.Rules.InverseTrigonometric`, the analysis bounds each of
them on exact operands (inputs, say) as the real function rounded once: `asin` and `acos` on
`[-1, 1]`, and `atan2` where `y` is nonzero or `x` is positive (otherwise the answer can depend on
the sign of a zero, which the real operands don't carry).

### Softmax, cross-entropy and variance

In `TorchLean/Verify/RuntimeApprox/Roundoff/Softmax.lean`, `roundoff` infers mixed bounds for the
stable softmax, the stable log-softmax and its VJP, for every IEEE format and every vector length,
and the theorems there discharge the conditions of the last two in binary32 and bfloat16. At the
logits $[9,-9,-9]$ the VJP keeps the small target gradient with a relative error of a few units of
roundoff, so the computed gradient is not zero.
`TorchLeanExamples/DeepDives/Floats/RoundingBugs/SoftmaxSign.lean` proves, for every length and
under conditions on the forward computation, that the cross-entropy gradient of a one-hot target
is negative at the target and nonnegative elsewhere.

Cross-entropy also uses a second shift when the individual tail exponentials underflow but their
combined mass can still be represented. For example, binary16 logits $[9,-9,-9]$ keep a target
gradient of $-2^{-24}$, where the one-level formula returns zero. The CPU result is checked by a
Lean theorem, and the CUDA implementation has separate runtime checks in binary32 and binary64.

If the inner sum in the configured two-level formula overflows, it retries with the terms divided
by powers of two. `Tensor.var` uses the same helper when its two-pass result is not finite. For
binary16 inputs $[181,-1447/8]$, this recovers a population variance of $32768$ from an overflowing
sum of squares. Both operations leave every already finite result unchanged. Their roundoff rules
currently carry the bounds of the unscaled computation under its finiteness conditions, and the
recovered cases have separate checked examples in `RoundingBugs.lean` and
`RoundingBugs/SoftmaxSign.lean`.

The same analysis applies to formulas taken from other libraries.
[`LibraryBugs.lean`](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/DeepDives/Floats/LibraryBugs.lean),
`ProbBugs/SurvivalComplement.lean` and `LossBugs/FocalPower.lean` (all under
`TorchLeanExamples/DeepDives/Floats/`) take formulas from PyTorch, JAX and other ML libraries,
check a failing input of each with Lean's kernel, and for most of them state mixed bounds for a
stable formula with the same real value. These are checks on the formulas as we wrote them in Lean,
not on what an installed library executes. The [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }})
collects these and the other bugs we've checked.

### Functions, shapes and layers

An operator may take a function, such as the fields of the specifications that
`TorchLean.VJPOp.compose` composes. Its routes are analyzed under a contract for that function, a
hypothesis stated like a generated theorem: at finite arguments in a domain, the function's
result is finite with mixed error `(u, η)` against a real model. `roundoff` uses such a hypothesis
as it uses a generated theorem, and the result holds for every function that meets its contract.

Softmax, log-softmax and the log-softmax VJP along any axis are read as their vector kernels on the
fiber through a coordinate, so their theorems hold at every shape and axis
(`TorchLean/Verify/RuntimeApprox/Roundoff/SoftmaxAxes.lean`). The online schedule of softmax and
attention, FlashAttention's pass over blocks of keys, is read through the hand-proved bounds that
`TorchLean/Verify/RuntimeApprox/Roundoff/Rules/OnlineSoftmax.lean` registers as rules. The guide
chapter [Rounding Error In
Attention]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Rounding-Error-In-Attention/' | relative_url }})
explains the schedule and its bounds.

The general data-movement operators `broadcast`, `permute`, `reshape`, `slice`, `pad`, `cat`,
`flip` and `gather` are read through the input coordinate each output coordinate selects, at any
axes, and add no error. Reductions and contractions use the order recorded by the operator, and
scatter updates follow their specified fold. Log-sum-exp, the variance and the cosine loss over any
axes, cross-entropy of probabilities and of logits, and layer, RMS and batch normalization over
their axes are analyzed the same way, by the coverage theorems of
`TorchLean/Verify/Coverage/TensorComposites/` (`Softmax.lean`, `Loss.lean` and
`Normalization.lean`).

Convolution and pooling are analyzed for any spatial rank, kernel, stride, padding and dilation,
and max pooling is exact (`TorchLean/Verify/RuntimeApprox/Roundoff/Convolution.lean`). The
cross-entropy gradient with mean reduction has a mixed bound against the exact gradient, the
softmax minus the one-hot target (`TorchLean/Verify/RuntimeApprox/Roundoff/CrossEntropy.lean`).
The distillation gradient is exactly zero at equal student and teacher logits, for every IEEE
format, shape and axis, when the logits, the softmax weights and the mean scale are finite
(`TorchLean/Verify/RuntimeApprox/Roundoff/Distillation.lean`). `roundoff` also derives conditional
bounds for scaled vector normalization and the public RMSNorm and LayerNorm forward functions,
keeping their reduction order and precision conversions.

## Reduction orders

### Choosing a reduction order

In binary32, every integer up to $2^{24}$ is representable, and above that adjacent values are two
apart. Adding three ones to $2^{24}$ therefore gives a result that depends on the order of the
additions:

```lean
import TorchLean.Tensor.ConfiguredBinary
import TorchLean.Tensor.Reduce.Order

open TorchLean FloatLib.Floats

def samples : Tensor Binary32 [4] :=
  Tensor.ofArray #[16777216, 1, 1, 1] (by decide)

#eval ExecFloat.Binary.toRat? (Tensor.sum samples)                        -- some 16777216
#eval ExecFloat.Binary.toRat? (Tensor.sum samples (order := .blocked 2)) -- some 16777218
#eval ExecFloat.Binary.toRat? (Tensor.sum samples (order := .pairwise))  -- some 16777220
```

The exact sum is $16{,}777{,}219$. The left fold loses each one to rounding. The blocked sum adds
the last two ones together. The pairwise tree adds the three ones before combining them with
$2^{24}$, so the final tie rounds to $16{,}777{,}220$. The ordered-sum bounds use the tree's depth,
along with premises on the IEEE format and finite results; see [the ordered-sum
theorems](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/RuntimeApprox/Roundoff/Rules/ReduceOrder.lean).

Kernels rarely use one of these orders as it is. A GPU sum usually splits the entries into blocks,
adds inside each block and then combines the blocks, and a vectorized CPU loop keeps a few running
sums, each taking every eighth entry. So orders compose. `split w inner outer` cuts the entries
into blocks of `w`, adds each block in the order `inner` and the block results in the order
`outer`, and `stride l inner outer` gives each of `l` lanes the entries `l` apart. `halving` adds
entries half the count apart, and `reverse` runs an order backwards. On the same four values:

```lean
#eval ExecFloat.Binary.toRat? (Tensor.sum samples (order := .reverse .leftFold))           -- some 16777220
#eval ExecFloat.Binary.toRat? (Tensor.sum samples (order := .stride 2 .leftFold .leftFold)) -- some 16777218
```

Every composition reads each entry exactly once, and its depth follows from the depths of its
parts, so the ordered-sum bound applies to all of them without a new proof. `#reduce_order` shows
what an order does:

```lean
import TorchLean.Tensor.Tactic.ReduceOrder

open TorchLean.Tensor.ReduceOrder

#reduce_order (split 4 leftFold pairwise) 8
```

```
(split 4 leftFold pairwise) over 8 entries
tree: (s ∘ ((((x₀ ∘ x₁) ∘ x₂) ∘ x₃) ∘ (((x₄ ∘ x₅) ∘ x₆) ∘ x₇)))
depth: 5, depthBound: 5
covers: yes
(1 + u)^5 - 1, rounded up:
  binary16 (u = 2^-11): 2.45e-3
  bfloat16 (u = 2^-8): 1.97e-2
  binary32 (u = 2^-24): 2.99e-7
  binary64 (u = 2^-53): 5.56e-16
```

Over 1,024 entries the left fold has depth 1,024 and a binary32 factor of $6.11 \cdot 10^{-5}$,
while `pairwise` has depth 11 and $6.56 \cdot 10^{-7}$, about ninety times smaller. The tactic
`reduce_order` proves coverage and depth bounds for a concrete composition, e.g.
`((split 32 leftFold pairwise).tree 1000).depth ≤ 37`.

### Recovering the order of a native sum {#which-order-does-a-native-sum-use}

None of PyTorch, cuBLAS and NumPy documents the exact order (NumPy says it often uses partial
pairwise summation), but the order can be measured. `TorchLean.Reveal` follows the method of FPRev
([Xie, Gao, Wang and Xue](https://arxiv.org/abs/2411.00442)): put a large value and its negation at
two entries and ones everywhere else. The ones inside the smallest subtree holding both entries are
absorbed and cancel, so the result counts the ones outside it. Asking this for pairs of entries
recovers the tree. `reveal_eq_canon` proves that on any function that really adds along a binary
tree, the method returns that tree, and every probe is checked against a fold in the revealed tree
before a record is written. The method only needs a function it can call, so it works the same way
on a Lean function, a C function behind a binding, or a framework's kernel.

Here is what it records on our machine (PyTorch 2.13 on an A100 and a Xeon 8275CL, NumPy 2.5), for
one sum of 1,024 entries:

| Implementation | Format | Depth |
|---|---|---:|
| Lean `List.foldl` | binary32 | 1,023 |
| cuBLAS matrix product, one entry | binary32 | 36 |
| TorchLean's reproducible matrix product | binary32 | 62, exactly `blocked 32` |
| `torch.sum` on the GPU | binary32 | 11 |
| `torch.sum` on the CPU | float32 | 26 |
| `numpy.sum` | float32 | 21 |
| cuBLAS matrix product, one entry | binary16, bfloat16 | no binary tree |

The two left-fold depths differ by the start value: the `leftFold` order above adds the seed
first, so its longest path has 1,024 additions, while Reveal records the 1,023 additions among the
entries and puts its zero seed beside a shallow leaf.

A record describes the inputs probed on that build. It is evidence about the kernel, not a proof
that it always adds that way. With it, the ordered-sum bound applies at the revealed depth through
`ofTree`. The last row is the interesting one: at half precision the A100's results fit a step that
adds eight products to the running sum at once, which no binary tree describes, so none of these
bounds covers that kernel. [Fasi, Higham, Mikaitis and Pranesh](https://doi.org/10.7717/peerj-cs.330)
measured the same behaviour. The
[records](https://github.com/lean-dojo/TorchLean/blob/main/TorchLeanExamples/Reveal/orders.tsv)
list every count from 1 to 64 and 1,024, with the settings of each run.

### Reduction orders in the IR

The IR records the order too. A reduction record can end in `{"order": "pairwise"}`,
and an explicit tree has to use the start value and every reduced entry exactly once. Imports from
PyTorch, JAX, StableHLO and ONNX use left folds for these operators. Before applying a bound for a
particular order to a native run, check the backend's arithmetic schedule. See [the IR operator
reference](https://github.com/lean-dojo/TorchLean/blob/main/docs/IR.md#one-shape-rule-per-operation).

## Coverage and assumptions

`scripts/lake.sh lint` fails unless every theorem of the modules under `TorchLean/`,
`TorchLeanExamples/` and `TorchLeanTest/`, the runtime-approximation proofs among them, depends on
at most `propext`, `Classical.choice` and `Quot.sound`. The file that runs the check,
`scripts/checks/Library.lean`, leaves out the root modules of the executables.

`#roundoff_coverage` records the outcome of `roundoff` on every route of every registered
declaration. An operator of the operator table `TorchLean.Op` has the routes of its arm of
`Op.rule?`: the forward value at each output, the forward-mode tangent at each output unless
another route computes it, the gradient of each value input, and the prepared pullback where it
is other code. The other declarations are the remaining operator specifications with their forward
map and pullback, the CPU tape builders with their forward value and parent gradients, the sum that
accumulates gradients, and the general tensor operators with their value. Each route is analyzed
for a configured scalar of an arbitrary IEEE format in both modes, and once each for native
`Float32` and for the rounded reals `Rounded .binary32`.

A route is `proved` when its theorem has no premise and its reference and budget decode only
inputs, `conditional` when it has premises or caveats, `unsupported` when the analysis met an
operation without a numerical rule, and `failed` when it stopped otherwise. Failed and unsupported
routes supply no error bound. The premises are counted by class. Most current failures are analyses
that exceed the heartbeat budget, and
[docs/ROUNDOFF.md](https://github.com/lean-dojo/TorchLean/blob/main/docs/ROUNDOFF.md) lists them.

A caveat marks a budget or reference that decodes computed values, such as a reference that
branches on a comparison of computed scalars, or a proof that uses an enclosure in place of a
rounding theorem. The theorem holds, but it is not an a priori bound. Graph lowerings, which
build whole tapes from the graph they are given, and the LibTorch tape builders, which run device
kernels, are not analyzed. The coverage check of `scripts/lake.sh lint` fails unless every public
operator specification and tape constructor under `TorchLean/` is registered with
`#roundoff_coverage`, every operator of the table with a rule has its equation lemma and, when one
of its ports holds the scalar, a route analyzed for the configured scalar, and every `op_cert`
certificate speaks about a route of its operator. It doesn't fail on the outcomes themselves. Its
message counts by status the routes analyzed for the configured scalar.

A route whose analysis exceeds the heartbeat budget of one declaration is analyzed once more with
the generated theorems of the operations it calls as rules, each stated against real references
for its inputs, so that the route's bound is a chain of its parts' bounds. Its outcome names the
theorems it was composed from. The two-pass forward of `Op.scaledDotProductAttention` gets its
theorem this way. The guide chapter
[Registered Operators]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/' | relative_url }})
lists the operators of the table by family, with their CUDA entries, certificates and bound
propagations.

These are proofs about the Lean computations and their selected scalar implementations. The
analysis reads a tensor entry through TorchLean's `Storage` class only with laws that give each
method of the class a defining equality through the array observation `Storage.toArray`, such as
`Storage.get_eq_toArray_getElem`. The laws do not show that a generated reference agrees with a
separately written specification, and assumptions about storage types and index data remain.
FloatLib states them in the trust assumptions of `FloatLib/Tactic/Roundoff.lean`. Real derivative
theorems establish what the backward formula differentiates. Correspondence with a native kernel
needs its own evidence. A missing numerical rule stops the analyzer, and its error names the
expression it stopped at.

## Training-step bounds

To compose forward, backward and optimizer bounds across a graph, we use the theorems for reverse
graphs (`SnocGraph`s of `RuntimeApprox.RevNode`s). Each node carries:

- the executable nodes (`Tape.NodeData`) of its operation at `ℝ` and at the rounded scalar, with
  the exact and rounded forward functions and vector–Jacobian products (VJPs), which propagate
  output gradients to inputs
- a forward error transformer and its proof
- a VJP error transformer and its proof

`RuntimeApprox.eval_approx` composes the forward bounds. `RuntimeApprox.backprop_approx` traverses
the same graph in reverse and includes rounding from gradient accumulation.
`RuntimeApprox.GraphRuns` reads these bounds on the executable autograd graphs (`Tape.GraphData`)
of a program recorded at `ℝ` and at the rounded scalar, when they are the executable graphs of the
reverse graph, node by node. A parameter gradient can then be passed to any `optim.Contract`:

```lean
import TorchLean.Verify.RuntimeApprox.NF.EndToEnd

#check TorchLean.RuntimeApprox.GraphRuns.eval_approx
#check TorchLean.NF.backprop_approx_graphData
#check TorchLean.NF.update_approx_graphData
#check TorchLean.NF.traceTrainingStep
```

SGD, momentum SGD and AdamW use that one optimizer interface. AdamW contributes error budgets for
bias correction and a lower bound for the complete denominator, including epsilon. Its square-root
estimate remains valid when the second moment is zero. `traceTrainingStep` collects the forward,
backward, parameter-gradient, parameter-update and optimizer-state budgets in a noncomputable
report, while the preceding theorems prove the error bounds.

The MLP example above checks the forward computation. `roundoff` can also analyze typed-graph
forward and VJP computations from their Lean code (the regressions check this on a graph with a
single addition node). The end-to-end optimizer theorems use a supplied reverse graph with proved
local VJPs and error bounds. A `TorchLean.IR.Graph` is checked by its forward replay, but nothing
constructs that proof-bearing reverse graph from it automatically.

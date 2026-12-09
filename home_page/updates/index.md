---
title: Updates
---

<nav class="timeline-nav" aria-label="TorchLean update timeline">
  <a href="#december-2026-release">AMD GPUs and StableHLO</a>
  <a href="#november-2026-lean-436">Lean 4.36 and Python graph import</a>
  <a href="#november-2026-proved-gradients">Proved gradients and trees</a>
  <a href="#november-2026-operator-table">One operator table</a>
  <a href="#october-2026-one-tape">One tape and MoE</a>
  <a href="#october-2026-lean-435">Lean 4.35 and numerical fixes</a>
  <a href="#october-2026-custom-computations">Custom computations</a>
  <a href="#september-2026-libtorch">LibTorch backend</a>
  <a href="#september-2026-floatlib">FloatLib and precision</a>
</nav>

<div class="updates-timeline">

<article class="update-card" id="december-2026-release" markdown="1">
  <div class="update-date">December 2026</div>
  <div class="update-body" markdown="1">

## AMD GPUs, StableHLO, Custom Operators and Reduction Orders

This release adds AMD GPU support, a StableHLO importer, user-defined operators and composable
reduction orders. TorchLean now uses Lean 4.36 and FloatLib 4.3.0, and its public names are fixed.

- **AMD GPUs.** Building with `-Krocm=true` against a ROCm build of torch runs the GPU backend on
  AMD GPUs. Model operators call ATen from that torch, and TorchLean's generated kernels are
  compiled by hipRTC. ROCm's torch also calls its devices `cuda`, so `--device cuda` selects an
  AMD GPU without changes. On an AMD Instinct MI355X with ROCm 7.2, 36 of the 37 GPU checks we ran
  pass. The exception is cross-entropy at logits whose loss is the least subnormal number, where
  ROCm's ATen kernel returns zero and TorchLean's semantics keep the subnormal. Sessions on AMD GPUs
  still use that kernel; the [GPU page]({{ '/cuda/#amd-gpus' | relative_url }}) states where its
  result can differ.
- **CUDA 12.6 to 13.5.** TorchLean builds and passes its GPU tests with the CUDA toolkits 13.5,
  13.4, 13.0, 12.9 and 12.6 and pip torch 2.13 to 2.15 on an NVIDIA A100.
  [NVIDIA CUDA]({{ '/installation/#nvidia-cuda' | relative_url }})
- **StableHLO import.** JAX, TensorFlow and PyTorch (through torch_xla) all produce StableHLO, so
  `torchlean.stablehlo` also imports programs that were never a Jaxpr. It reads a module, as text or
  bytecode, into TorchLean's IR. An operation it cannot map is refused with its name, never
  dropped. The tests run small modules produced by JAX 0.12.1, TensorFlow 2.22 and PyTorch 2.8 with
  torch_xla 2.8 in Lean and compare the results bit for bit with the producer's outputs. The
  [package README](https://github.com/lean-dojo/TorchLean/blob/main/python/README.md#stablehlo)
  lists every operation of the specification with its IR translation or the reason it is refused.
  [From StableHLO]({{ '/examples/jaxpr/#from-stablehlo' | relative_url }})
- **User-defined operators.** `custom_op gate (x y : α) : α := x * y + x` declares an operator with
  the same parts as the built-in ones: the formula at every scalar type, its tensor forms, a layer,
  tape recording and an IR operator. When the body uses only `+`, `-`, `*`, `/`, `fma`, comparisons
  and `if`, the operator also gets a GPU kernel with a proof that the kernel computes the formula,
  and derived gradient and tangent kernels. One more import registers its roundoff bound.
  Derivatives can be declared after `where`; a formula of one argument can also prove its
  derivative there.
  [Custom operators]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }})
- **Roundoff bounds for user code.** `roundoff` reads a function written over any scalar type and
  proves its rounding bound for every IEEE format at once. `#roundoff_check` prints that bound next
  to the actual error at chosen inputs.
  [Using `roundoff` on your own function](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/RuntimeApprox/README.md#using-roundoff-on-your-own-function)
- **Composable reduction orders.** Besides the left fold, pairwise and blocked sums and explicit
  trees, a reduction order can split its entries into blocks (`split`), distribute them over lanes
  (`stride`), combine entries half the count apart (`halving`) or run in reverse (`reverse`), nested
  freely. A composed order gets the ordered-sum bound through its tree (`ofTree`), at a depth of
  at most `ReduceOrder.depthBound`; the coverage premise holds by `rfl` when every outer order of
  the composition is built in. `#reduce_order` prints the tree, the depth and the error factor in
  four formats, and the `reduce_order` tactic proves coverage and a depth bound for a concrete
  composition, for example `((split 32 leftFold pairwise).tree 1000).depth ≤ 37`.
  [Choosing a reduction order]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }})
- **Revealed reduction orders.** `TorchLean.Reveal` recovers the tree along which a native sum or
  matrix product adds, by the method of FPRev. We prove that for any computation that adds along a
  binary tree it returns that tree, up to swapping two children. At 1,024 entries, one binary32
  entry of a cuBLAS matrix product is a tree of depth 36, and TorchLean's reproducible product is
  exactly `blocked 32`. At half precision the A100's matrix product gives nodes of eight or nine
  children: its results fit a step that adds eight products to the running sum at once, which no
  binary tree describes.
  [Revealed orders]({{ '/examples/numerical-runtime/#which-order-does-a-native-sum-use' | relative_url }})
- **Error bound for the reproducible matrix product.** Its fused multiply-add blocks are covered by
  a proved bound, as are products rounded in one format and summed in a wider one.
- **GPU memory.** A linear layer reads its weight in place through the kernel's transpose flags
  instead of keeping a copy of `Wᵀ`, and the matrix product keeps no copy it doesn't need. Results
  are unchanged bit for bit on the CPU and with the reproducible product. cuBLAS orders its
  additions differently when it reads the transposed weight in place, so its results can differ in
  the last bits.
- **Failed training steps.** A training step that fails, in the forward pass, in its update or
  after it, restores the trainer's parameters, buffers, random counter and optimizer state without
  copying a tensor.
- **Division gradients.** The gradient of `x / y` with respect to `y`, `-g · x / y²`, is formed
  without the quotient `x / y`: it divides by `y` twice, choosing the factors of each quotient to
  keep it in range. PyTorch's `-(g · ((x / y) / y))` can underflow or overflow although the exact
  gradient is finite. The GPU computes it in the CPU tape's order. Entries where a quotient or
  product would be subnormal or not finite are computed on the host, rounded once from the exact
  value, as on the CPU.
- **Tests.** The test suite keeps the checks that no proof covers: GPU kernels against the CPU
  semantics, native floats against FloatLib, file formats written by other tools, fixed bugs, and
  one short run per model family.
- **Names.** Declarations follow one naming convention: Boolean predicates are named `isX`, an
  acronym is one word (`relu`, `leakyReLU`, `parseCIFAR`), and helpers live in the namespace of what
  they are about. Public names are now fixed: new declarations follow the convention, and
  existing ones won't be renamed.

Thanks to Nicolas Rouquette, whose pull requests are in this release: tape recording in linear time
(128,000 additions went from 63.8 s to 0.159 s), NaN-ignoring `fmax`/`fmin`, powers and ordered
comparisons on device buffers, a kernel conditional in an `else` branch, and the `log1p` guard for
the cross-entropy's smallest tails.

  </div>
</article>



<article class="update-card" id="november-2026-lean-436" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## Lean 4.36 and Python Graph Import

TorchLean moves to Lean 4.36 and FloatLib 4.1.0. Imported graphs can keep supported branches and
loops and record the order of a reduction. Captures in the previous wire format must be regenerated
for operator-record version 5.

- **Control flow.** Supported PyTorch structured control flow and JAX `lax` control flow stay in
  the captured IR and run on the supplied inputs.
  [Branches and loops]({{ '/examples/verify/#branches-and-loops' | relative_url }})
- **Reduction order.** An imported reduction can store a left fold, a blocked or pairwise sum, or an
  explicit tree. Four binary32 values give a short example of why the choice matters.
  [Choosing a reduction order]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }})
- **Linear algebra.** JAX capture handles Cholesky and its updates, triangular and tridiagonal
  solves, Householder products and LU pivot permutations. The Lean library also has mathematical
  specifications and existence theorems for factorizations such as the SVD and the real Schur form.
  Connecting an imported computation to one of those specifications is a separate proof.
  [Linear algebra]({{ '/examples/jaxpr/#linear-algebra' | relative_url }})
- **PyTorch operators.** Capture covers more indexing and sorting on integer and Boolean tensors,
  transposed convolution, and convolution weights and normalization parameters computed inside the
  graph. [PyTorch operator coverage](https://github.com/lean-dojo/TorchLean/blob/main/docs/PYTORCH.md#captured-operators)

PyTorch graphs can move and convert the four supported float8 formats, and JAX captures can also
compute in those formats for supported operations. JAX complex captures keep paired real and
imaginary components through supported FFTs and elementary functions. Special functions such as
`igamma` and `betainc` have real-valued specifications and derivative proofs on stated domains.
They have no binary execution rule, so a binary reference run refuses a step that reaches one. The
[operator table]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/' | relative_url }})
lists the rules, CUDA entries and certificates of each operator.

At IEEE scalar types, LayerNorm, RMSNorm, GroupNorm and BatchNorm take the raw square root in their
normalization denominator, so a negative argument produces NaN, as in PyTorch.

Policy KL divergence uses an `expm1x` formulation adapted from Section 4.1 of
[Amos (2026)](https://arxiv.org/abs/2611.18511). Over $\mathbb{R}$, `klFromLogits` is proved equal
to the usual categorical KL. Floating-point tests cover close policies, widely separated policies
and underflowing old-policy probabilities. The
[implementation notes](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/NN/RL/PolicyGradient.lean)
state its range caveats and remaining rounding limits. `klFromLogits` no longer takes an `epsilon`
argument.

The [numerical-runtime walkthrough]({{ '/examples/numerical-runtime/' | relative_url }}) lists the
computations that have roundoff bounds, their assumptions, and what happens when an analysis cannot
produce a bound.

  </div>
</article>

<article class="update-card" id="november-2026-proved-gradients" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## Proved Operator Gradients and Recursion over Trees

Over the reals, the gradient of each value input of the operators with a fixed number of inputs has
a certificate: at the points its hypotheses name, the stored backward is the adjoint of the Fréchet
derivative of the forward in all value inputs together. `cat` has `cat_backward_eq_adjoint`. At
kinks, such as `relu` at zero or `max` at a tie, a `convention` certificate states the stored
backward. The `op_deriv` tactic proves the same statement for a hand-written backward pass:
`fun_prop` composes the operators' pullbacks, and a wrong backward fails with the equations the
tactic couldn't close. For a custom computation, `Program.tangent` and `Program.gradient` derive
tangent and gradient programs that run on the CPU and the GPU; over the reals they compute the
derivative and its adjoint wherever the evaluation is regular. None of these theorems bounds
rounding. The [autograd proofs
chapter]({{ '/blueprint/Automatic-Differentiation/Autograd-Proofs/' | relative_url }}) runs the
tactic on softplus.

Recursive functions over user-defined inductive types run on the GPU. A type that derives
`Sig.Inductive` is stored by levels, and `Fold.of` turns a structurally recursive function into a
fold that launches one kernel per level, with a proof that the fold computes the function.
Hylomorphisms expand their calls on the GPU, and unfolds build trees in device memory. Inside
kernels, checked tables give FloatLib's correctly rounded `exp`, `expMinus1`, `log` and `logPlus1`
in formats of at most 20 bits. The [custom computations
example]({{ '/examples/custom-computations/' | relative_url }}) folds a tree and reports
measurements with their conditions.

  </div>
</article>

<article class="update-card" id="november-2026-operator-table" markdown="1">
  <div class="update-date">November 2026</div>
  <div class="update-body" markdown="1">

## One Operator Table, Attention Rounding and Library Formulas

CPU tensors and CUDA buffers share one autograd tape. Both record operators from `TorchLean.Op`,
the same table used by the verifier's graph lowering. It covers elementwise functions, gathers,
scatters, sorts, convolution, normalization, attention and losses. Every operator carries its
attributes and typed ports. For the supported scalar capabilities, `Op.rule?` supplies the forward
map, pullback and prepared node. Each recorder has its own entry point: `Tape.apply` for CPU
tensors, `LibTorch.Tape.apply` through the operator's entry in `LibTorch.OpKernel.ofOp` for CUDA
buffers, and `IR.record` in the lowering. On the CPU, a node's pullback computes contributions only
for the parents that need a gradient. A CUDA entry calls LibTorch kernels, and no theorem relates
them to the rule. No theorem relates the recorded graph to the program it was recorded from either.

Ports also carry indices and Booleans, so `sort`, `topk`, `argmax` and the comparisons return them,
and `gather`, `scatter` and `select` take them. Configured formats compute the inverse
trigonometric functions correctly rounded. Both importers, the `torch.export` capture and the Jaxpr
importer, map a framework operator to a registered one for the attributes, element types and
inputs the capture accepts; a configuration the capture refuses fails at capture time. The
[operator table
chapter]({{ '/blueprint/Mathematical-Semantics-of-ML-Operators/Registered-Operators/' | relative_url }})
lists the operators by family, with the framework operators the importers refuse, and the
[PyTorch interop notes](https://github.com/lean-dojo/TorchLean/blob/main/docs/PYTORCH.md) record,
operator by operator, where the import follows a framework kernel and where it differs from eager
PyTorch.

Every operation node of `IR.Graph` holds a registered operator, and a node can have several outputs.
The graph also records its inputs and constants. The `torch.export` capture and the Jaxpr importer
write typed programs over these operators in one JSON format, `torchlean.ir`, which `IR.loadFlow`
checks and loads (`IR.load` handles artifacts without control flow). Interval propagation runs on
these graphs. For scalars with lawful endpoint operations, `TorchLean.CROWN.Op.runIBP_encloses`
proves that its boxes enclose a successful real run of the graph, not a native run. The [IR
chapter]({{ '/blueprint/Intermediate-Representations-and-Compilers/Graph-IR/' | relative_url }})
defines the graph and its evaluation.

FloatLib's `roundoff` tactic applies an operator's proved bound wherever that operator occurs, so a
composite computation such as two-pass attention gets its bound as a chain of its operators'
bounds. It reads tensor entries through checked storage laws. Native `Float32` has no numerical
rule in that analysis.

Attention also has a direct analysis. Over the reals, FlashAttention's online softmax gives the
two-pass result for every block partition and mask, and `onlineAverage_error` bounds its rounding
in every IEEE format, with gradual underflow. The bound takes the scores as inputs, so it leaves
out the rounding of the score product. At 4096 keys in blocks of 128, with binary32 precision,
scores of magnitude at most $2^{23}$ and values of magnitude at most one, the output is within
`2.9e-5` of the softmax average. For a pre-normalization transformer block at GPT-2-small sizes, a
theorem bounds the block in binary32 or binary64 within `0.589` of the exact block per token in
Euclidean norm. Its hypotheses are bounds on the exact stages and the weights, and its stores are
unrounded. It covers the op-table block run on the rounded-real carrier of the format, whose
rounding has no upper exponent bound, so nothing overflows. The
[numerical runtime example]({{ '/examples/numerical-runtime/' | relative_url }}) shows the
`roundoff` theorems.

Fifteen formulas from PyTorch, JAX, Transformers, TRL, Stable-Baselines3, diffusers, PyTorch
Geometric, TensorFlow Probability, torchvision and xLSTM are now written with TorchLean's scalar
operations. Each comes with an input on which the kernel checks that it fails in an IEEE format,
and with a stable formula that doesn't fail there. They check the formulas as written in Lean, not
the installed libraries. The [Bug Zoo]({{ '/examples/bug-zoo/' | relative_url }}) links to them.

  </div>
</article>

<article class="update-card" id="october-2026-one-tape" markdown="1">
  <div class="update-date">October 20, 2026</div>
  <div class="update-body" markdown="1">

## One Tape, One Training Path and Mixture of Experts

CPU and CUDA use the same autograd tape structure and dense backward traversal. CUDA training also
has a sparse traversal that releases intermediate gradients as it goes. Trainers record on the
device selected by `device`; the `autograd` transforms record typed graphs for gradients, JVPs,
VJPs and HVPs.

`Trainer.RunConfig` extends `Session.Config`, so a parsed runtime configuration can supply the
device and seed when a trainer is created:

```lean
def trainer (model : nn.Sequential [2] [1]) (runtime : Trainer.RunConfig) : Trainer [2] [1] :=
  Trainer.create model
    { runtime with optimizer := optim.adam { lr := 0.03 }, objective := .mse }
```

Learning-rate schedules live in `Trainer.Schedule`, and training logs record the run's settings as
an `ExperimentLog`. The [run-configuration chapter]({{ '/blueprint/Machine-Learning-and-Training/Run-Configuration/' | relative_url }})
documents device selection, arithmetic and train/evaluation mode.

Mixture of experts is new: `nn.moe` and `nn.moeMLP`, a `topkMask` IR operation with CPU and native
CUDA implementations, and PyTorch MoE import. Configured-precision GPU arithmetic does not support
the mask operation. The specification, `TorchLean.MoE`, comes with a proof that over `ℝ` the dense
layer equals Mixtral's sparse block.

Routing follows the same backend selection and audit as other operations. PyTorch captures retain
finite-score and strict-cutoff-gap assumptions as unchecked metadata for partial top-k selection;
a sample comparison does not prove those assumptions for other inputs.

`CROWNNode.check` checks node certificates with optional ReLU phases. The phased α-CROWN runner
uses those phases without β multipliers or branch-and-bound search. The verifier's default method
is `crown`, which runs directed CROWN on a rounded scalar. The
[verification example]({{ '/examples/verification/' | relative_url }}) gives the commands and the
certificate assumptions.

  </div>
</article>

<article class="update-card" id="october-2026-lean-435" markdown="1">
  <div class="update-date">October 2026</div>
  <div class="update-body" markdown="1">

## Lean 4.35 and Numerical Fixes

TorchLean, Mathlib and the documentation tools move to Lean 4.35. This release fixes computations
near zero, at very large magnitudes and across the CPU/GPU boundary. Softplus keeps small
negative-tail values, log-cosh stays finite for large residuals, and the log and reciprocal
gradients avoid unnecessary overflow in intermediate expressions. Integer-to-binary casts report
overflow even when directed rounding returns a finite value, using FloatLib's status classifier.

Power derivatives keep the original inputs when an intermediate overflows or underflows. For a
positive base, this includes derivatives where both the base and the exponent vary. The recovery
uses FloatLib enclosures and accepts a result only when both bounds round to the same value,
including every coefficient of a nested dual. It has a bounded refinement budget; unsupported
domains and inconclusive bounds keep the ordinary result.

Attention backward keeps the original contractions through softmax, including the biased and
dropout paths, instead of trying to recover a finite gradient from an already infinite tensor. The
compound operation has real-valued derivative and JVP/VJP adjoint proofs. Native recovery can
transfer finite operands to the CPU; these proofs do not verify the external GPU kernels.

Numerical certificates now cover the reference scaled matrix product, including recovery when the
unscaled contraction overflows. The scale is a checked scalar operand. The range rule has a
real-enclosure proof, and binary32 replay checks the concrete execution separately. The rule still
rejects native implementation-defined reduction policies.

Typed graphs now count random draws rather than tensor nodes, matching the eager seed stream. This
changes the masks of earlier seeded typed-graph runs. Verifier IR lowering rejects random draws
instead of substituting a different mask; eager and typed-graph dropout remain available.

Rounded CROWN uses directed bounds and starts propagation from the requested input box. ODE
corridor endpoints and time bounds round outward. Eager single-output backward passes skip
unreached nodes, so an unused singular computation cannot contaminate a gradient. Reached nodes
still run their backward rules, even when their cotangent is zero.

New proofs include binary32 reduction bounds over the tree's own representable operands, an AdamW
denominator margin that admits a zero-gradient first step, and replay-buffer theorems about stored
contents and FIFO order. ODE corridor theorems require a real-valued interpretation with stated
enclosure and differential-equation hypotheses; discrete binary32 samples do not establish those
hypotheses.

The dense backward sweep over a tape lowered from a proof-carrying graph (`Tape.GraphData.toTape`)
has a Fréchet-derivative theorem over ℝ: `Tape.Graph.backwardDenseAll_eq_fderiv` connects the
lowered tape's result to the derivative of the graph's real semantics. No runtime path sweeps a
lowered tape. The CPU eager tape is linked node by node
(`TorchLean/NN/Tape/Apply/Correctness.lean`). The IR shape soundness and CROWN enclosure theorems
are about their respective Lean models. Applying these results to rounded arithmetic or LibTorch
execution also requires the numerical and native-runtime assumptions in the
[proof-systems chapter]({{ '/blueprint/Formal-Verification-and-Certificates/Proof-Systems/' | relative_url }}).

  </div>
</article>

<article class="update-card" id="october-2026-custom-computations" markdown="1">
  <div class="update-date">October 2026</div>
  <div class="update-body" markdown="1">

## Custom Tensor Computations

Tensor computations written as ordinary Lean functions now run on the CPU or a GPU without a CUDA
implementation. The device is chosen when the function is run:

```lean
import TorchLean.NN.Kernel.Function
import TorchLean.Tensor.Literal
open TorchLean

def square := fun (x : Float32) => x * x
def input : Tensor Float32 [3] := [1, 2, 3]

#eval square.run input
-- [1.000000, 4.000000, 9.000000]

def onGpu := square.run input (device := .cuda)
```

The CPU is the default and evaluates the original Lean function. The GPU supports native FP32/FP64
and FloatLib's configured binary formats, including binary128. Where hardware arithmetic matches
the format, it is used. Wider or custom formats store each number in several integers and do the
arithmetic on the GPU, keeping the extra precision.

Functions can take parameters, branch on a value, or combine two tensors with `f.zipWith`. For
computations such as row sums and repeated updates, `Program.of` reads tensor entries and writes
ordered loops. It also recognizes recursive functions whose parameters stay fixed and whose step
count decreases by one. Scalar types or formats that only the CPU supports keep their precision on
the CPU, with a diagnostic. Unsupported code for a GPU-capable type and execution failures return
errors.

Lean checks that the compiled expression agrees with the function as written. For native
FP32/FP64, we also prove that lowering and source generation preserve that expression, assuming the
stated arithmetic and memory behavior. That proof doesn't verify NVIDIA's compiler or hardware. For
configured formats, GPU results are compared against FloatLib; the CUDA implementation of that
arithmetic is not proved correct. Standard model operations use LibTorch.

### Gradients

The same function records on the tape when it is called with `grad := true`:

```lean
#eval do
  let result ← square.run input (grad := true)
  IO.println result.value
  IO.println (← result.backward)
-- [1.000000, 4.000000, 9.000000]
-- [2.000000, 4.000000, 6.000000]
```

Whole-tensor functions such as sums and rank-two matrix products use the same call. Shapes and
storage come from the input; tensors captured by the function stay constant. The frontend checks
that the recorded expression matches the function.

The GPU tape keeps binary32 for `Float32` and binary64 for `Float`, including saved values,
gradients, optimizer state and checkpoints. Configured binary arithmetic records on the same tape,
keeping complete words for saved values and gradients. Addition, subtraction, multiplication,
division, negation and scalar traversal can be recorded, including in binary128. Native model
operators and optimizer checkpoints require their native dtypes.

Scalar conditionals record the chosen branch, and fixed-parameter recurrences record each step.
GPU branch decisions synchronize to Lean; arithmetic and backward computations stay on the GPU.
Recording keeps the intermediate values needed for the backward pass and launches operations per
step; forward-only execution can use one compiled loop instead. The step count must not depend on
the input being differentiated. At a branch boundary, the recorded gradient need not be a
derivative. Arbitrary indexed programs need their own backward computation.

The [custom computations example]({{ '/examples/custom-computations/' | relative_url }}) covers
gradients, parameters, row sums, recursive updates and binary128 arithmetic. The
[guide chapter]({{ '/blueprint/GPU-Execution-and-Kernel-Generation/Custom-Tensor-Computations/' | relative_url }})
explains the precision choices and proofs.

  </div>
</article>

<article class="update-card" id="september-2026-libtorch" markdown="1">
  <div class="update-date">September 2026</div>
  <div class="update-body" markdown="1">

## CUDA Through LibTorch

The CUDA backend calls LibTorch for tensor operations from C++, while the model definitions and the
autograd tape stay in Lean. Matrix products, convolutions, pooling and reductions call ATen through
`csrc/libtorch/torchlean.cpp` and `csrc/libtorch/conv_pool.cpp` under a no-grad guard. TorchLean
owns differentiation and the saved buffers used by its local reverse rules.

Attention composes matrix products and softmax in Lean, including its local VJP, and the tape owns
Q/K/V and the saved probabilities. Full score matrices use memory quadratic in the sequence length.
Spectral models likewise compose FFT, frequency mixing and inverse FFT through the numerical
primitives. LibTorch, its compiler, the CUDA libraries and the hardware remain outside Lean's proof
kernel.

Select the SDK with `-Klibtorch_home=PATH` or `TORCHLEAN_LIBTORCH_HOME`; a CUDA-enabled pip PyTorch
installation works as the SDK root. The [SDK notes](https://github.com/lean-dojo/TorchLean/blob/main/csrc/libtorch/README.md#torch-versions)
record the tested versions and GPU checks; other SDK versions need their own CUDA suite results.
Build with `-Kcuda=true`, then select `--device cuda` or `--device gpu`. An unavailable GPU is an
error. The default CPU build needs no SDK or toolkit.

The backend reports name the CUDA comparisons kept in the test suite. Other GPU operations rely on
LibTorch's implementation. The default GPU profile allows that assumption; the strict checked
profile rejects it. The [installation guide]({{ '/installation/' | relative_url }}) lists platform
requirements and backend selection.

  </div>
</article>

<article class="update-card" id="september-2026-floatlib" markdown="1">
  <div class="update-date">September 2026</div>
  <div class="update-body" markdown="1">

## Scalar Precision with FloatLib

Precision is now a parameter of tensors and models. FloatLib supplies the scalar arithmetic and
rounding theory. `ExecFloat.Binary 8 23` gives binary32 and `ExecFloat.Binary 15 112` gives
binary128; valid custom widths use the same API.

A wider type matters only if the extra digits reach the computation. For example, binary128 can
represent $1+2^{-100}$, while binary64 rounds it to 1. The
[tensor chapter]({{ '/blueprint/Tensor-Programming/Tensors/' | relative_url }})
constructs that parameter directly from a rational, keeps it through a typed affine model, and
compares its forward value, input derivatives and `nn.sgdStep` update with an elementary
calculation. This uses software arithmetic on the typed CPU path. `trainer.open (.cpu α)` also
keeps the chosen scalar in supervised samples, predictions, loss, reports and checkpoints. These
typed sessions run on the CPU and reject custom backend profiles. Their results carry no lowered
model, so `Result.verify` on them raises an error. Initialization and optimizer settings enter
through `Float`. The ordinary trainer's `ieee` option selects binary32.

The numerical proofs distinguish rounded trees from exact accumulation followed by one final
rounding. Their intermediate values can differ, so an error theorem for one does not justify the
other. FloatLib's native Float32 addition and subtraction theorems require finite operands; its
square-root theorem covers every input through NaN-canonicalizing native export. These logical
results remain separate from compiler and hardware conformance.

FloatLib also supplies interval, affine-quantization and reduction-tree mathematics. Users can
choose the grouping and input order of a reduction tree, use a real quantization scale with their
own rounding rule, or construct interval bounds with binary, decimal or posit endpoints. TorchLean
supplies the tensor lifts and backend contracts. Its numerical graph certificates use binary32
endpoints.

The [floating-point chapter]({{ '/blueprint/Floating-Point-Arithmetic-and-Numerical-Analysis/Floating-Point-Semantics/' | relative_url }})
documents the scalar API and numerical proofs, including `interval` bounds for real powers,
`Real.logb` and inverse hyperbolic functions.

  </div>
</article>

</div>

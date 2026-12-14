import VersoManual
import FloatLib.Floats.Formats.IEEE754
import TorchLean.NN.LoRA
import TorchLean.NN.Autograd.Function
import TorchLean.NN.Autograd.Frontend
import TorchLean.NN.Autograd.Differential
import TorchLean.NN.Autograd.Complex
import TorchLean.NN.CLI.Training.Command
import TorchLean.NN.Data.CausalLM
import TorchLean.NN.Models.KAN
import TorchLean.NN.Models.CNN
import TorchLean.NN.Models.ResNet
import TorchLean.NN.Models.UNet
import TorchLean.NN.Models.Recurrent
import TorchLean.NN.Models.CausalTransformer.LanguageModel
import TorchLean.NN.Models.Mamba
import TorchLean.NN.Models.MaskedPatchReconstructor
import TorchLean.NN.Models.Diffusion.NoisePredictor
import TorchLean.NN.Models.FNO
import TorchLean.NN.Models.PPO
import TorchLean.NN.Builder.MoE
import TorchLean.NN.Sequential.Training
import TorchLean.NN.RL.CLI
import TorchLean.NN.RL.PPO.ActorCritic
import TorchLean.NN.SelfSupervised
import TorchLean.NN.Text.Vocabulary
import TorchLean.NN.Text.GPT2BPE
import TorchLean.NN.Text.Generation
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
import TorchLean.NN.Data.Image
import TorchLeanExamples.BugZoo.Broadcasting
import TorchLeanExamples.BugZoo.StableLoss
import TorchLeanExamples.BugZoo.IgnoredLabel
import TorchLeanExamples.BugZoo.AutogradDomain
import TorchLean.Verify.CROWN.Arithmetic
import TorchLeanExamples.BugZoo.BatchNorm
import TorchLeanExamples.BugZoo.LayerNormAxis
import TorchLeanExamples.BugZoo.ConstantSlice
import TorchLeanExamples.BugZoo.KVCache
import TorchLeanExamples.BugZoo.RoPEPosition
import TorchLeanExamples.BugZoo.Tokenizer
import TorchLean.Verify.Camera
import TorchLean.NN.Attention.CausalMask
import TorchLean.NN.Softmax.Correctness
import TorchLean.NN.Loss.Cosine
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles
import TorchLean.NN.Loss
import TorchLean.NN.Session.Random
import TorchLean.Verify.Trainer

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open TorchLean
open TorchLeanExamples.BugZoo
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)
open FloatLib.Numerics (MathFunctions)

/-! Guide page: the BugZoo catalog, organized by class of ML software bug. -/

#doc (Manual) "BugZoo Catalog" =>
%%%
tag := "bugzoo-catalog"
%%%

Many failures in ML software return a result of the right shape. A causal-attention kernel with a
flipped mask lets a token attend to the future, a loss evaluated through `log (softmax x)` returns
infinities for finite logits, and an off-by-one cache write puts the right number of entries in the
wrong slots. The property that fails is a statement about values, and expressing it requires a
formal specification of the intended computation.

BugZoo, in {srcDir "TorchLeanExamples/BugZoo"}[TorchLeanExamples/BugZoo], collects failures of this
kind from frameworks, compilers, deployment tools and serving systems. For each one we state the
intended behavior as a TorchLean definition or theorem. Once a computation is a typed TorchLean
specification, shape changes, masks, token bounds, precision choices, normalization state and
backend semantics are named objects that Lean can check. These failure classes have been studied
empirically: compiler fuzzing found silent wrong-code bugs across TVM, TensorRT, ONNXRuntime and
PyTorch {Informal.citep nnsmith2023}[], coverage-guided fuzzing found rare numerical failures in
trained models {Informal.citep tensorfuzz2019}[], and masked attention, introduced with the original
architecture {Informal.citep transformer2017}[], is prone to polarity and layout mistakes.

The page is organized by class of bug: shapes and broadcasting, numerical stability, masking and
undefined values, normalization, inference and serving, compilation, and camera geometry. Some
entries are motivated by a specific public report or documented framework behavior, which we link.
The others are synthetic examples of a failure class documented in empirical bug studies; the table
in {ref "bugzoo-anatomy"}[Anatomy of an Entry] says which is which.

The calculations use small inputs that isolate one cause: identical attention scores make the mask
the only reason two rows differ, a one-feature normalization axis makes the centered activation
exactly zero, and rational camera coordinates make the projection arithmetic exact. Each calculation
is a checked example about those inputs. The theorem beside it is the general statement, with its
hypotheses, that another implementation must preserve.

# Building The Catalog

{src "TorchLeanExamples/BugZoo/README.md"}[TorchLeanExamples/BugZoo/README.md] lists the entries.
The `TorchLeanExamples` library globs every module under `TorchLeanExamples/`, so a new module in
`TorchLeanExamples/BugZoo/` joins the catalog build without further registration:

```terminal
# Elaborate the maintained catalog with the other examples.
scripts/lake.sh build TorchLeanExamples
```

A successful build means every definition and theorem in the catalog elaborated. It doesn't mean
that any external framework implementation satisfies those contracts.

This page imports each entry except the attention entry, which also states $`\exp(-\infty)=0` in
`EReal`. The attention calculation here uses the real-valued hard-mask theorem
{lean}`Softmax.innermost_causalMask_eq_zero`, which needs no extended reals.

To inspect the declarations interactively, create `BugZooAudit.lean`:

```
-- Compare the exact mask contract with explicit
-- shape-changing operations.
import TorchLeanExamples.BugZoo.AttentionMask
import TorchLeanExamples.BugZoo.Broadcasting

#check TorchLeanExamples.BugZoo.AttentionMask.exp_logit_false
#check TorchLean.Tensor.repeatLeading
#check TorchLeanExamples.BugZoo.Broadcasting.broadcast_first
```

In the Lean infoview, the two shape declarations show that inserting a singleton batch dimension
and broadcasting with evidence are different operations. The PyTorch snippets in the entries'
source comments describe each bug class; they aren't imported or checked.

# Anatomy of an Entry
%%%
tag := "bugzoo-anatomy"
%%%

Each entry has four parts:

- the framework pattern that goes wrong, with its source;
- the TorchLean object that names the intended behavior;
- the theorem, structure or definition that is checked;
- what stays outside the checked claim, as an external conformance obligation or an unsupported
  case.

Schematically:

$$`\text{bug pattern}
\;\leadsto\;
\text{TorchLean object}
\;\leadsto\;
\text{checked claim}`

The table gives the checked condition for each entry, grouped by class, and the source of the
failure class. A public report is an upstream issue, and documented behavior is a framework's own
documentation; for these the entry states the intended behavior and doesn't re-run the upstream
code. A bug study means the entry is a synthetic example of a class described in the cited
empirical work. The remaining entries are degenerate cases of a formula or standard numerical
analysis.

:::table +header
*
  * Entry
  * Contract
  * Source
*
  * Shape and broadcast
  * `+` takes equal shapes; broadcasting is an explicit operation with evidence
  * bug studies ([SFData](https://doi.org/10.1145/3533767.3534383),
    [numerical bugs](https://doi.org/10.1145/3551349.3559561))
*
  * Stable loss
  * logits path uses log-softmax semantics
  * bug studies ({Informal.citet tensorfuzz2019}[]); related
    [Optax report](https://github.com/google-deepmind/optax/issues/896)
*
  * Float boundary
  * native import/export, finite-input add/sub, and total square-root export agree with FloatLib
  * numerical analysis ({Informal.citet jiarinard2020}[])
*
  * Ignored labels
  * inactive labels contribute zero
  * public report ([PyTorch #75181](https://github.com/pytorch/pytorch/issues/75181))
*
  * Autograd domain
  * the denominator is shifted before division, then masked
  * documented behavior ([PyTorch autograd
    notes](https://docs.pytorch.org/docs/main/notes/autograd.html#division-by-zero-in-autograd))
*
  * Attention mask
  * $`j>i\Rightarrow A_{ij}=0`
  * public reports ([PyTorch #99282](https://github.com/pytorch/pytorch/issues/99282),
    [#160064](https://github.com/pytorch/pytorch/issues/160064))
*
  * BatchNorm
  * epsilon inside the square root; inference is affine for fixed running statistics
  * bug studies (CRADLE, LEMON)
*
  * LayerNorm degenerate axis
  * a one-feature axis outputs the bias and has zero scale gradient
  * degenerate case of the formula
*
  * Constant normalization slice
  * a constant slice with zero running variance outputs the bias
  * degenerate case of the formula
*
  * Batch invariance
  * $`\operatorname{unstack}(\operatorname{mapBatch}(f,X),i)=f(X_i)`
  * bug study ([LLM inference engine bugs](https://arxiv.org/abs/2506.09713)) and
    [inference
    nondeterminism](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
*
  * KV cache
  * appended key and value appear at the final slot
  * bug study ([LLM inference engine bugs](https://arxiv.org/abs/2506.09713))
*
  * RoPE position
  * the appended position is the supplied one, by default the old length
  * bug study ([LLM inference engine bugs](https://arxiv.org/abs/2506.09713))
*
  * Tokenizer boundary
  * token ids inhabit `Fin vocabularySize`
  * bug study ([LLM inference engine bugs](https://arxiv.org/abs/2506.09713))
*
  * Compiler boundary
  * lowered graph output equals recorded graph output
  * bug studies ({Informal.citet nnsmith2023}[])
*
  * 3D projection
  * an accepted certificate implies the projection lies inside the claimed box
  * public reports on camera conventions (PyTorch3D, Detectron2)
:::

# Shapes and Broadcasting

## Shape And Broadcast

{src "TorchLeanExamples/BugZoo/Broadcasting.lean"}[Broadcasting.lean] reduces a matrix to its
column totals and adds them back. The broadcast has to place one total under each column, repeated
across the rows. TorchLean's `+` takes operands of equal shape, so that placement is a separate
broadcast operation that carries evidence for it.

Summing a two by three matrix over its leading axis removes that dimension:

```lean (name := bzMatDef)
/-- A small matrix for the reduce then broadcast walk. -/
def bzMat : Tensor Float [2, 3] :=
  [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

/-- Sum the leading axis to get three column totals. -/
def bzRow : Tensor Float [3] :=
  Tensor.castShape
    (Tensor.reduce .sum bzMat [⟨0, by decide⟩] false)
    (Shape.reduce_singleton _ _)

#eval bzRow
```
```leanOutput bzMatDef (whitespace := lax)
[5.000000, 7.000000, 9.000000]
```

The sum has shape `[3]`. Adding it back to the matrix with an implicit broadcast would give
`[[6, 9, 12], [9, 12, 15]]`, and nothing in that result says whether the broadcast was intended.
TorchLean's `+` requires the operand shapes to agree, so it rejects the implicit broadcast:

```lean (name := bzBadAdd) +error -keep
/--
Elementwise addition requires an explicit broadcast of the
reduced row.
-/
def bzBadAdd : Tensor Float [2, 3] :=
  bzMat + bzRow
```
```leanOutput bzBadAdd (whitespace := lax)
failed to synthesize instance of type class
  HAdd (Tensor Float [2, 3]) (Tensor Float [3]) ?m.11

Hint: Type class instance resolution failures can be inspected with the
`set_option trace.Meta.synthInstance true` command.
```

If the broadcast was intended, it has to be written down:

```lean (name := bzBroadcast)
-- Expand the reduced row explicitly across both rows of the
-- original matrix.
#eval Tensor.broadcast bzRow [2, 3]
  Broadcasting.row_broadcast.dims
  Broadcasting.row_broadcast.broadcastDims
```
```leanOutput bzBroadcast (whitespace := lax)
[[5.000000, 7.000000, 9.000000], [5.000000, 7.000000, 9.000000]]
```

The values agree with PyTorch's implicit expansion. Because the expansion is written out, a change
that adds or removes it shows up in a diff.

Lean can also infer the broadcast evidence. Both spellings use the same tensor operation, and the
catalog proves that they agree:

```lean (name := bzInferred)
-- Check that inferred broadcast evidence selects the same
-- tensor operation.
example :
    Tensor.broadcast bzRow [2, 3]
        Broadcasting.inferred_broadcast.dims
        Broadcasting.inferred_broadcast.broadcastDims =
      Tensor.broadcast bzRow [2, 3]
        Broadcasting.row_broadcast.dims
        Broadcasting.row_broadcast.broadcastDims :=
  Broadcasting.broadcast_infer_eq bzRow
```

For an image, `Tensor.repeatLeading 1` inserts the singleton batch dimension. It is the general
tensor operation, not an image-specific wrapper, and the result type records the shape change:

```lean (name := bzBatchSig)
-- Read the inserted leading batch dimension in the result
-- type.
example {α : Type} [Storage α]
    (image : Tensor α [100, 100, 3]) :
    Tensor α [1, 100, 100, 3] :=
  Tensor.repeatLeading 1 image
```

In PyTorch, `m.unsqueeze(0) + m` also succeeds, because the rank-two operand broadcasts against the
rank-three operand, so a successful run doesn't distinguish an intentional singleton batch from an
accidental extra dimension.

The bug class is documented in tensor shape fault studies such as
[SFData](https://doi.org/10.1145/3533767.3534383), and [numerical bug
studies](https://doi.org/10.1145/3551349.3559561) found bad reductions and accidental broadcasting
in real deep learning programs.

The intended and the accidental computation both return six numbers, so the output shape can't
show whether the reduction axis was right. The type error locates the missing operation, and the
broadcast theorem shows that two explicit spellings of it agree. Neither decides which computation
the author intended.

# Numerical Stability

## Stable Loss

{src "TorchLeanExamples/BugZoo/StableLoss.lean"}[StableLoss.lean] covers losses that are harmless
over the reals and fail in floating point. The standard example is `softmax` followed by `log`: if
a probability rounds to zero, the logarithm returns $`-\infty` and later arithmetic can produce
NaN. TorchLean's cross-entropy names the kind of input it receives: `crossEntropy .logits` keeps
the original logits and evaluates log-softmax, and `crossEntropy (.probabilities epsilon)` clips
probability inputs. The entry is motivated by
[TensorFuzz](https://proceedings.mlr.press/v97/odena19a.html), which targeted rare numerical
failures, and by [empirical studies of numerical bugs](https://doi.org/10.1145/3551349.3559561)
involving `log`, `sqrt`, division, `exp` and reductions.

### Log-softmax and cross-entropy

For the logits below, two of the three probabilities underflow in binary64. Log-softmax evaluated
directly keeps finite log-probabilities:

```lean (name := bzLogSoftmax)
/-- Logits far enough apart that the softmax underflows. -/
def bzLogits : Tensor Float [3] :=
  [-800.0, -1600.0, 0.0]

#eval Tensor.logSoftmax bzLogits ⟨0, Nat.one_pos⟩
```
```leanOutput bzLogSoftmax (whitespace := lax)
[-800.000000, -1600.000000, 0.000000]
```

Computing the probabilities first loses that information before the logarithm:

```lean (name := bzLogOfSoftmax)
-- Taking log after underflow cannot recover the discarded
-- log-probabilities.
#eval Tensor.log (Tensor.softmax bzLogits ⟨0, Nat.one_pos⟩)
```
```leanOutput bzLogOfSoftmax (whitespace := lax)
[-inf, -inf, 0.000000]
```

For finite real logits the two formulas define the same function. Here the probability path has
already rounded two entries to zero, the logarithm gives $`-\infty`, and multiplying such an entry
by a zero target can produce NaN. A log-probability near `-1600` is an ordinary finite number even
though its exponential is below the format's range, but once the probability is zero no later
logarithm can recover it. Keeping the logits until log-softmax avoids that loss.

Log-softmax has its own finite-range limit: the difference between two finite logits can overflow,
even when a zero or small target would make the weighted contribution representable. For those
entries we keep the original logits and weight each operand before subtracting. Ordinary finite
log-probabilities use the usual multiplication:

```lean (name := bzExtremeCE)
/-- Finite logits with an overflowing class difference. -/
def bzExtremeLogits : Tensor Float32 [3] :=
  [3e38, 3e38, -3e38]

#eval (Tensor.crossEntropy .logits bzExtremeLogits
  (Tensor.from (#[1, 0, 0] : Array Float32))
  ⟨0, by decide⟩).toFloat
```
```leanOutput bzExtremeCE (whitespace := lax)
0.693147
```

The loss is about $`\log 2`, not NaN. A zero-target mask could produce the right loss while
discarding a valid derivative with respect to that target weight, so we retain both pullbacks:

```lean
open TorchLean.Loss.CrossEntropy in
#check logits_eq_dot
open TorchLean.Loss.CrossEntropy in
#check hasFDerivAt_logits
open TorchLean.Loss.CrossEntropy in
#check hasFDerivAt_target
```

These theorems state the real formula and its derivatives in the logits and in the target weights
for class vectors, without assuming that the weights sum to one. The final reduction is part of the
statement: it fixes how target-weighted log-probabilities become a scalar, so replacing the sum by a
mean would change the loss contract even if every log-probability were correct. The theorems don't
assert bitwise equivalence with the usual floating-point expression or prove ATen's execution, and
overflowing reductions and nonfinite inputs need separate treatment. Related zero-weight failures
have been [reported in Optax](https://github.com/google-deepmind/optax/issues/896).

Probability-based binary cross-entropy can lose a nonzero loss before the logarithm. With target
zero the term is $`-\log(1-p)`, and a small enough positive $`p` makes `1 - p` round to one.
`Loss.BinaryCrossEntropy.term` evaluates `log1p (-p)` inside the clipping interval to keep that
term. The upper clamp has the same problem in the other term. A certain prediction is clamped to
`1 - epsilon`, whose loss $`-\log(1-\epsilon)` is about epsilon, and rounding `1 - epsilon` first
loses it: in bfloat16 at the default epsilon, and in binary32 at `epsilon = 1e-8`, the loss comes
out zero. Both `Loss.BinaryCrossEntropy.term` and `crossEntropy (.probabilities epsilon)` evaluate
that logarithm as `log1p (-epsilon)`, and the binary loss keeps epsilon as the complementary
probability. The clipping thresholds, the real loss and the selected gradients are unchanged, but
epsilon must still be positive and suitable for the chosen format.
`TorchLeanExamples.DeepDives.Floats.RoundingBugs.Clamp` checks the standard and the stable losses
in bfloat16, binary32 and binary64 with the kernel.

### Normalizers and derivatives

Subtracting the maximum logit prevents a large exponential, but not every rounding failure. For
binary32 logits `[9, -9, -9]`, the two small exponentials are representable, adding them to `1`
loses them, and a direct `log` of the rounded normalizer returns zero. Our log-softmax sums the
non-pivot exponentials separately and applies `log1p`. Its backward rule keeps the small complement
instead of subtracting a rounded probability from one.

Long rows can exhaust the denominator's precision. Adding `1` repeatedly in binary16 stops changing
the sum at `2048`, so a left-fold softmax over `4096` equal logits would return twice the correct
probability, and a format with a small exponent range can overflow the sum even earlier.
TorchLean's masked and unmasked specifications share a normalizer that detects range loss or a
swallowed nonzero term, then reconstructs the sum and quotients from the finite input coefficients
before rounding the outputs. It can't recover an exponential that was already rounded to zero.
These summation limits, discussed by [Blanchard, Higham and
Higham](https://arxiv.org/abs/1909.03469), are separate from cancellation in the backward pass.

Distillation has its own cancellation problem: subtracting independently rounded student and
teacher probabilities can erase a small gradient. `TorchLean.Loss.distill` takes their logits,
holds the teacher fixed, and computes the student gradient from logit differences. These issues and
the logit-difference formulation are discussed in [A Fix for Softmax and
Cross-Entropy](https://arxiv.org/abs/2610.31642). The shared specification supports configurable
scalar precision, while the native CUDA tape uses binary32 or binary64. At every shape, class axis
and reduction, `Op.distillLoss_backward_eq_adjoint` is the real derivative theorem: the stored
student gradient is the adjoint of the loss's derivative. It doesn't assert a rounding-error bound
for every format or verify ATen's execution.

Activation derivatives need the same care, so we keep their inputs available. Sigmoid uses a
decaying exponential ratio, and tanh squares a scaled reciprocal cosh instead of subtracting the
square of its rounded output from one. GELU's tanh-approximation derivative evaluates its gate as an
equivalent sigmoid, and ELU uses `expm1` near zero. SiLU splits its negative exponential into two
factors and multiplies by the input before the second factor, so the product can remain
representable even when the sigmoid alone underflows. GRUs compute complementary update gates as
`sigmoid (-x)` instead of `1 - sigmoid x`, so rounding the update gate to one need not erase the
candidate contribution. These rewrites preserve the real functions and their proved derivatives
while keeping small floating-point results that direct subtraction can lose.

The incoming gradient matters too. In binary32 the derivative of `tanh 60` rounds to zero on its
own, but multiplying the exact derivative by an incoming gradient of `1e30` gives about
$`3.067 \times 10^{-22}`, which is representable, and forming the rounded slope first loses that
answer. Our sigmoid and tanh pullbacks keep the incoming gradient inside their range repair, and
the CPU tape, forward-mode rules and recurrent gates share those pullbacks. Standalone slope
functions use the same repair without inserting a multiplication by one, and native GPU calls use
scaled exponentials for the same purpose. Configured precision moves these boundaries but doesn't
remove them.

Near zero, differentiating an exponential quotient can also subtract nearly equal terms, even when
none of them underflows. Nested floating-point derivatives use reciprocal cosh identities instead
(their odd coefficients retain the small input through `sinh`), and they check the input,
hyperbolic factor and slope for range loss. A factor rounded to one also requires a complete
enclosure, and a product of small directions can vanish even at a zero input. When an intermediate
loses range, scalar and CPU pullbacks can enclose the complete expression from the original finite
inputs. A cheap exponential bound first checks whether every coefficient must underflow. Otherwise
they refine the working precision and approximation degree, accepting only matching finite rounded
coefficient bounds. Each candidate carries a Lean proof of real containment for every coefficient.
Final codec rounding and correspondence with each caller's derivative remain separate obligations,
and an inconclusive search keeps the staged calculation. This path doesn't verify the GPU
implementation or assert correct rounding for every transcendental call.

### Squaring before scaling

Cosine loss compares directions. Multiplying a nonzero vector by a positive scalar doesn't change
its angle, but squaring large coordinates can overflow before normalization. TorchLean scales
before squaring and normalizes each tensor. The epsilon floor is scaled too, and it still clips the
norm instead of adding to its square. When both norms are positive and above their floors, for any
epsilon including zero, the loss is half the squared distance between the two unit vectors. That
equals one minus their dot product, but for nearly aligned vectors subtracting the dot product from
one cancels, and the loss can round to zero.
`TorchLeanExamples.DeepDives.Floats.RoundingBugs.Cancellation` and `CosineGuard` check both
formulas with the kernel (the second at `epsilon = 0`).

```lean (name := bzCosine)
def bzLargeVector : Tensor Float32 [2] := [3e20, 4e20]

#eval (Tensor.cosineLoss bzLargeVector
  (Tensor.from (#[1, 0] : Array Float32))
  [⟨0, by decide⟩] false
  Algebraic.defaultEpsilon ()).toFloat
```
```leanOutput bzCosine (whitespace := lax)
0.400000
```

Computing the raw squares first would give a loss of `1` for this input, not `0.4`. The pullback
also uses normalized coordinates and separate divisions, because a product of large norms can
overflow and erase a representable gradient even when the forward loss looks reasonable. The real
identities cover any tensor shape and preserve the clipped branch, including at its epsilon floor:

```lean
open Tensor in
#check cosineLoss_eq
open TorchLean.Loss.Cosine in
#check fiberLossDeriv_eq
```

Normalizing before the dot product is established practice, and PyTorch explains the same issue in
its [source](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/Distance.cpp).
Scaling the norm calculation also keeps large coordinates from being squared directly. These real
identities aren't a bound on all floating-point errors or a proof of external kernels.

Huber's quadratic branch has a smaller ordering trap. A binary32 residual of $`2^{64}` has a
representable half-square, $`2^{127}`, although its square overflows, so we compute `(x / 2) * x`,
not `(x * x) / 2`. The linear branch also keeps the prediction and target available: if their
difference overflows, a small positive `delta` can still make the weighted loss representable, so
we weight each operand before subtracting and then retain the quadratic offset. The branch
condition, mean reduction and selected gradient are unchanged. Genuine result overflow and
overflowing reductions still need separate treatment.

### Correcting an optimizer moment

Adam averages squared gradients and then corrects the initial bias of that average. Both steps can
overflow even when the update is representable. Take a single binary32 gradient of $`2^{68}` and
set both decay coefficients to $`1-2^{-10}`:

```lean (name := bzAdamRange)
#eval do
  let parameters : Tensor Float32 [1] := [0]
  let g : Float32 := Rat.cast (2^68 : Rat)
  let gradients := Tensor.full [1] g
  let beta : Float32 := Rat.cast (1023/1024 : Rat)
  let state := optim.Adam.init 1 beta beta 1 parameters
  let next := optim.Adam.update state parameters gradients
  return (next.parameters.getScalar ⟨0, by decide⟩).toFloat
```
```leanOutput bzAdamRange (whitespace := lax)
-1.000000
```

The square of the gradient, $`2^{136}`, doesn't fit, but its weighted contribution, $`2^{126}`,
does, so we apply the weight before squaring. Bias correction would restore the unrepresentable
$`2^{136}`, but the update only needs its square root, $`2^{68}`. In that case we divide the square
root of the stored moment by the square root of its correction denominator. If a correction
reciprocal itself overflows, we divide the moment directly instead.

Small learning rates raise a different problem. In binary16, a gradient of $`256`, the same decay
coefficients, epsilon $`1` and learning rate $`2^{-19}` should produce a nonzero update, but
dividing the learning rate by the corrected RMS first rounds that factor to zero. Adam, RMSProp
and AdaGrad normalize the moment or gradient before applying the learning rate. If the supported
scalar's checked operations detect range loss, the CPU update replays that weighted quotient from
its finite input coefficients and rounds it in the selected format. The replay also handles the
opposite case, where the unscaled quotient overflows before a small rate is applied. It can't
restore information lost before those inputs were formed.

These are changes to the evaluation order of the [Adam equations](https://arxiv.org/abs/1412.6980),
not a different optimizer. RMSProp and Adadelta share the weighted-square calculation. Our
rounded-real AdamW theorem follows the actual normalized-moment calculation, with a parameter-error
budget for division followed by learning-rate scaling. That model has no upper exponent limit, and
its scalar context doesn't enable finite-coefficient replay. The theorem doesn't establish the
external GPU adapter's execution. Stored moments, parameter updates and their sums can still
overflow, and this example doesn't guarantee that every finite gradient produces a finite optimizer
state.

### Numerical Range And Cancellation Failures In Other Libraries

The same failure classes occur in formulas taken from other ML libraries.
`TorchLeanExamples.DeepDives.Floats.LibraryBugs`,
`TorchLeanExamples.DeepDives.Floats.ProbBugs.SurvivalComplement` and
`TorchLeanExamples.DeepDives.Floats.LossBugs.FocalPower` write fifteen such formulas with
TorchLean's scalar operations. For each one the kernel checks an input on which the formula fails
in an IEEE format, and the module gives a formula with the same real value (for `TanhSquash`, the
value without the library's epsilon) that doesn't fail there. Every section except `EMAStall` also
states mixed roundoff bounds, in every IEEE format, for the computation in which the two formulas
differ. These results concern the scalar formulas as written in Lean; they don't show
that the installed library kernels execute exactly these operations.

## Float Boundary

Real and binary32 arithmetic support different claims. Finite precision, exceptional values,
fused operations, subnormal behavior and changed reduction order can invalidate a property proved
only over the reals {Informal.citep jiarinard2020}[]. Goldberg describes the underlying rounding
effects {Informal.citep goldberg1991}[], while Flocq {Informal.citep flocq2011}[] and the Coq
treatment of numerical programs {Informal.citep boldo2015}[] develop mechanized ways to reason
about them.

Lean gives ordinary `Float32` core arithmetic a logical definition through `Float32.Model`.
FloatLib's `ExecFloat.Binary 8 23` supplies configured binary32 arithmetic and its connections to
the native model. Adding a tenth to a fifth compares the two results at the bit level:

```lean (name := bzBits)
open FloatLib.Floats in
/-- Lean's own binary32 add next to the executable model. -/
def bzBits (a b : Float32) : UInt32 × UInt32 :=
  ((a + b).toBits,
    ExecFloat.Binary.toBits32
      ((ExecFloat.Binary.ofFloat32 a :
          FloatLib.Floats.Binary32) +
        ExecFloat.Binary.ofFloat32 b))

#eval bzBits 0.1 0.2
```
```leanOutput bzBits (whitespace := lax)
(1050253722, 1050253722)
```

The bit patterns are identical, which identifies the rounded result even where a decimal printer
hides low-order bits, and the comparison is of stored bits, not a tolerance chosen after printing.
This one addition is a checked example. The following proofs state the general relation for
addition and subtraction, with its finite-input hypotheses:

```lean (name := bzAddThm)
open FloatLib.Floats in
example (a b : Float32)
    (ha : a.isFinite = true) (hb : b.isFinite = true) :
    (ExecFloat.Binary.ofFloat32 (a + b) :
      FloatLib.Floats.Binary32) =
        ExecFloat.Binary.ofFloat32 a +
          ExecFloat.Binary.ofFloat32 b ∧
      (ExecFloat.Binary.ofFloat32 (a - b) :
        FloatLib.Floats.Binary32) =
        ExecFloat.Binary.ofFloat32 a -
          ExecFloat.Binary.ofFloat32 b :=
  ⟨ExecFloat.Binary.ofFloat32_add_of_isFinite a b ha hb,
    ExecFloat.Binary.ofFloat32_sub_of_isFinite a b ha hb⟩
```

The inputs may be signed zeros or subnormals, and the result may overflow to infinity. NaN and
infinite inputs are outside these two statements, and the finiteness hypotheses are part of the
conclusion, not an optional runtime check. FloatLib's square-root export theorem has a different
domain: it covers every configured input, with NaNs canonicalized when exported to Lean. That
export has its own NaN policy, since payload and sign distinctions can be lost when Lean's canonical
NaN is constructed, and a property about payload preservation would need a more precise relation.
Configured division refines its software model by `ExecFloat.Binary.toModel_div`, which doesn't
assert agreement with native `Float32` division. A compiled CPU instruction or CUDA kernel is a
separate execution boundary, and none of these theorems establishes conformance of a particular
vectorized kernel. A theorem about one addition also doesn't fix the order in which a long
reduction performs many additions: that order belongs to the surrounding computation.

### Conversions, initialization and ties

Conversion into a scalar type matters too. A uniform draw of $`2^{30}/2^{32}` is just $`1/4`, but
casting its numerator and denominator separately to binary16 gives infinity divided by infinity,
and that NaN can turn a valid dropout keep decision into a dropped entry. `Random.sampleUnit` forms
the exact rational fraction first and uses the scalar context's cast. It keeps the same integer
generator, seed and counter, while the chosen precision rounds the resulting fraction, which can
still round up to $`1` at the top of the grid.

Parameter initialization has a related range boundary. Two finite uniform bounds can have an
infinite difference; the interval from minus the largest binary64 value to that value is one
example. `TorchLean.Init.sampleAt` keeps the ordinary affine formula when the width is finite in
binary64, and if the width overflows it forms the convex combination of the two finite endpoints
instead, avoiding the intermediate infinity. CUDA parameters hold these binary64 samples, rounded
once to the device dtype.

Xavier and He bounds can lose range in the fan count rather than in the root. Casting an enormous
count to infinity makes $`\sqrt{6/\mathrm{fan}}` zero, even when the bound is representable. Their
shared initializer keeps the ordinary formula for nonzero bounds, and otherwise asks FloatLib to
round the square root of the exact rational ratio. That fallback also handles bounds in the
binary64 subnormal range without first rounding the ratio to zero.

At a minimum or maximum tie, TorchLean selects an equal split between the inputs, so its JVP
averages their supplied tangents. Halving two smallest subnormal values separately would give zero,
although their average is still representable. Dual numbers and typed graphs use the same checked
average: if halving loses range, they combine the finite coefficients before rounding the result.
We cast the half constant from an exact rational, so the rule also works in configured formats that
can't represent `2`. Reverse mode still rounds the cotangents of distinct input nodes separately,
and a half that is itself unrepresentable can't be stored in that scalar type. When both arguments
refer to the same tape node, the checked CPU path and the native GPU path combine its contributions
before graph accumulation. This retains a smallest-subnormal gradient for $`\max(x,x)` or
$`\min(x,x)`, and it fixes the accumulation convention: we add the combined contribution once
instead of adding two separately rounded halves. Unsupported coefficient carriers accumulate the two
contributions separately.

### Square roots, angles and powers

Square-root gradients need the upstream value too. Forming $`1/(2\sqrt{x})` first can lose range
before multiplication by that value, and some configured formats can't represent `2` at all. Dual
numbers, typed graphs and the CPU tape share a weighted quotient that replays finite coefficients
when a checked intermediate loses range. That quotient uses the root already rounded by the forward
arithmetic, and it doesn't guarantee correctly rounded evaluation of the unrounded analytic
derivative. The clamped rule and the CUDA bridge divide by twice the root in one rounding. Outside
the positive region both multiply a zero factor by the upstream value, which gives `-0` for a
negative value and NaN for an infinite one.

The angle of a complex logarithm has a related cancellation. A radial move leaves the angle
unchanged, but scaling tiny coordinates can make both tangent terms infinite and turn their zero
difference into NaN. TorchLean's dual angle rule checks the scaled calculation and, after range
loss or cancellation, reconstructs the whole finite quotient from the original coordinates and
direction, leaving the primal angle and the origin's selected zero tangent unchanged. A principal
angle still has a branch cut, and this rule doesn't make it differentiable across the cut. For the
{src "TorchLean/NN/Dual/Domain.lean"}[real-valued derivative proof], we use Mathlib's derivative of
the complex logarithm away from the cut.

Powers have a domain issue as well: applying the logarithmic derivative formula to $`x^2` at zero
or at a negative input evaluates a logarithm or quotient that the polynomial doesn't need. When the
exponent tangent is identically zero, the dual rule uses $`yx^{y-1}x'`. Its zero tests inspect
every nested coefficient, so an active mixed derivative doesn't disappear just because its primal
is zero, and the same test guards the captured-exponent VJP. The
{src "TorchLean/NN/Dual/Domain.lean"}[constant-power derivative theorem] checks the actual dual
rule over the reals. It isn't a theorem about floating-point accuracy: a staged power or slope can
still lose range before multiplication by the incoming derivative. For example, with $`x=2^{100}`
and incoming derivative $`2^{-100}`, the cubic's weighted derivative is the finite binary32 number
$`3\cdot 2^{100}`, although the local factor $`3x^2` overflows.

Both the dual rule and the captured-exponent VJP check these intermediates. For a constant
exponent, they can refine the whole weighted expression from its original inputs using FloatLib's
logarithm and exponential enclosures. With a varying exponent and a positive base, recovery instead
encloses the complete expression $`\exp(y\log x)(y'\log x+yx'/x)`. Keeping both terms together
matters, because an overflowing quotient can be multiplied by an underflowed power even when the
final derivative fits. Recovery requires every lower and upper derivative coefficient to round
alike, including the mixed coefficients of nested duals. Refinement has a bounded work budget based
on the input encodings, and it declines oversized exponential arguments before evaluating them.
Nonfinite inputs, unsupported domains and inconclusive bounds keep the ordinary result. On positive
bases the real-valued derivative theorem checks the varying-exponent rule, but neither it nor the
recovery routine verifies native power evaluation.

### Accumulation precision

A mean also requires a choice of accumulation precision. A left-to-right sum of 65,536 binary16
ones loses increments, and the binary16 conversion of the element count overflows, so the
same-precision mean returns zero although the exact mean is one. TorchLean keeps this scalar policy
explicit: a step function passed to {src "TorchLean/Tensor/Rep.lean"}[`Tensor.foldl`] can convert
each entry into a wider accumulator without allocating a second tensor, and converting the tensor
before calling `mean` is another option. Both give one for this example with a binary32
accumulator, but neither promises exact arithmetic or prevents overflow for every input. `mean`
itself keeps its reference definition and doesn't silently promote the scalar type.

# Masking and Undefined Values

## Ignored Labels

[PyTorch issue #75181](https://github.com/pytorch/pytorch/issues/75181) reports
`CrossEntropyLoss(ignore_index=...)` returning `nan` when every target in a batch is ignored. Each
ignored label contributes zero, and the mean then divides a zero total by a zero count, so the loss
needs an explicit convention for an empty batch.
{src "TorchLeanExamples/BugZoo/IgnoredLabel.lean"}[IgnoredLabel.lean] states one. TorchLean's
cross-entropy losses take no ignore mask, so the entry defines each label's contribution through
an active flag:

```lean (name := bzIgnored)
-- An inactive label contributes zero even when its supplied
-- loss is nonzero.
#eval IgnoredLabel.contribution false 2.5
```
```leanOutput bzIgnored (whitespace := lax)
0.000000
```

```lean (name := bzActive)
-- Activating the same label restores its supplied
-- contribution.
#eval IgnoredLabel.contribution true 2.5
```
```leanOutput bzActive (whitespace := lax)
2.500000
```

The flag selects a branch:

$$`\operatorname{contribution}(active,loss)
=
\begin{cases}
loss, & active\\
0, & \neg active
\end{cases}`

The false branch is zero at any element type with a zero:

```lean (name := bzIgnoredThm)
-- The ignored-label equation is independent of the chosen
-- scalar loss value.
#check @IgnoredLabel.contribution_false
```
```leanOutput bzIgnoredThm (whitespace := lax)
@IgnoredLabel.contribution_false :
  ∀ {α : Type} [inst : Zero α] (loss : α),
  IgnoredLabel.contribution false loss = 0
```

The reduction must also say what happens when the active count is zero, since dividing the zero
total by that count is undefined. The entry adds epsilon to the denominator, and on an empty active
set this policy gives:

```lean (name := bzMaskedMean)
-- Evaluate the chosen denominator policy when both the
-- total and count are zero.
#eval IgnoredLabel.mean 0.0 0.0
```
```leanOutput bzMaskedMean (whitespace := lax)
0.000000
```

Returning zero for a fully ignored batch is a modeling choice. A training loop could instead skip
the step, keep a running average or report an error. Adding epsilon also changes nonempty means:
with one active label, the real-valued result is scaled by $`1/(1+\varepsilon)`.
`Algebraic.defaultEpsilon` at `Float` is $`10^{-6}`.

The two contribution outputs separate exclusion from a small numerical weight. The reduction must
count the same set of active labels, or the numerator and denominator describe different batches.
In this helper `activeCount` has the scalar type, so its type doesn't force a nonnegative integer
count. The empty-set computation uses the intended count zero, and a caller passing external counts
must establish what they mean before relying on the denominator policy.

## Autograd Domain

{src "TorchLeanExamples/BugZoo/AutogradDomain.lean"}[AutogradDomain.lean] follows [PyTorch's
autograd note on division by
zero](https://docs.pytorch.org/docs/main/notes/autograd.html#division-by-zero-in-autograd). If a
graph computes $`x/0` and masks the bad value afterward, the forward result can look clean while
the backward graph still contains the undefined operation.

The entry defines two orders: dividing and then masking, and shifting the denominator, dividing and
then masking. Both are evaluated at a masked-out element whose denominator is zero:

```lean (name := bzSafeDiv)
-- Shift the zero denominator before division, then apply
-- the zero mask.
#eval AutogradDomain.maskAfterSafeDiv
  (Tensor.full [1] 0.0) (Tensor.full [1] 1.0)
  (Tensor.full [1] 0.0)
```
```leanOutput bzSafeDiv (whitespace := lax)
[0.000000]
```

```lean (name := bzUnsafeDiv)
-- This expression divides by zero before multiplying by the
-- mask.
#eval AutogradDomain.maskAfterDiv
  (Tensor.full [1] 0.0) (Tensor.full [1] 1.0)
  (Tensor.full [1] 0.0)
```
```leanOutput bzUnsafeDiv (whitespace := lax)
[NaN]
```

The unsafe form already produces `NaN` in the forward direction here, because the mask multiplies
zero by an infinity. The derivative of the division also depends on the zero denominator, and
masking the final value doesn't remove the division from the computation being differentiated.

The unfolding lemma fixes where epsilon enters the reference expression. A fused kernel needs
separate conformance evidence that it computes this formula:

```lean (name := bzSafeDivThm)
-- Inspect the exact denominator shift that distinguishes
-- the guarded expression.
open AutogradDomain in
#check @maskAfterSafeDiv_eq
```
```leanOutput bzSafeDivThm (whitespace := lax)
@maskAfterSafeDiv_eq :
  ∀ {s : Shape} {α : Type} [inst : Storage α]
    [inst_1 : Context α]
    (mask numerator denominator : Tensor α s),
  maskAfterSafeDiv mask numerator denominator =
    mask * Tensor.zipWith
        (fun a b => a / (b + Algebraic.defaultEpsilon)) numerator
        denominator
```

Adding epsilon shifts the denominator; it doesn't clamp it away from zero, and the shifted
denominator is zero when the original one is $`-\varepsilon`. The entry checks the displayed
zero-denominator case and unfolds the formula, but it doesn't prove finite values or gradients for
arbitrary inputs.

Masking interacts with differentiation because the graph records how a value was computed: a zero
at the output doesn't remove an earlier division node or its local derivative. The reference
examples keep the unsafe expression beside the guarded one, with the zero denominator used before
masking in the first and shifted before division in the second, instead of checking only that the
selected forward entries are finite. A gradient comparison should observe the numerator and
denominator cotangents as well as the loss, and a derivative argument has to follow the guarded
forward formula that the unfolding theorem specifies.

## Attention Mask

{src "TorchLeanExamples/BugZoo/AttentionMask.lean"}[AttentionMask.lean] states the semantics of a
causal mask. Attention masks fail by polarity, layout, finite stand-ins for negative infinity,
fully masked rows and interactions with API flags. PyTorch has had reports for
`MultiheadAttention` of [`is_causal=True` being ignored when
`need_weights=True`](https://github.com/pytorch/pytorch/issues/99282) and of [fully masked heads
producing NaNs](https://github.com/pytorch/pytorch/issues/160064) when weights are requested.

TorchLean's causal mask for three tokens has queries as rows and keys as columns:

```lean (name := bzCausalMask)
-- Rows are queries, and true entries mark keys visible to
-- that query.
#eval Attention.causalMask 3
```
```leanOutput bzCausalMask (whitespace := lax)
[[true, false, false], [true, true, false], [true, true, true]]
```

A `true` entry makes a key visible to a query: the first query sees only its own key, and each
later query also sees the preceding keys. With identical score rows, the mask is the only reason
the weight rows differ:

```lean (name := bzMaskedSoftmax)
/-- Three query rows with identical scores. -/
def bzScores : Tensor Float [3, 3] :=
  [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]

#eval Softmax.innermost bzScores
  (some (Attention.causalMask 3))
```
```leanOutput bzMaskedSoftmax (whitespace := lax)
[[1.000000, 0.000000, 0.000000],
 [0.268941, 0.731059, 0.000000],
 [0.090031, 0.244728, 0.665241]]
```

Every strict-future weight is zero. The PyTorch pattern quoted in the entry's source comment fills
`-inf` where `torch.triu(..., diagonal=1) == False`, which flips the polarity: each query sees
only strictly later keys. On the same scores:

```lean (name := bzFlippedSoftmax)
/-- The flipped mask: each query sees only strictly
later keys. -/
def bzFlippedMask : Tensor Bool [3, 3] :=
  [[false, true, true], [false, false, true],
   [false, false, false]]

#eval Softmax.innermost bzScores (some bzFlippedMask)
```
```leanOutput bzFlippedSoftmax (whitespace := lax)
[[0.000000, 0.268941, 0.731059],
 [0.000000, 0.000000, 1.000000],
 [0.000000, 0.000000, 0.000000]]
```

The output has the same shape, but query 0 puts weight `0.731059` on key 2, a concrete
counterexample to $`j>i\Rightarrow A_{ij}=0`. The flip also blocks every key of the last query. A
direct softmax over a row of negative infinities has a zero normalizer, and max-subtraction meets
the undefined difference $`-\infty-(-\infty)`. TorchLean's hard-mask specification assigns blocked
positions zero weight, including fully blocked rows, so the last row is zero. Our Lean composition
over CUDA primitives preserves that choice in forward evaluation and in its local VJP.

The theorem quantifies over every key past the diagonal, at every number of queries and keys:

```lean (name := bzCausalThm)
-- The theorem quantifies over all sequence lengths and
-- strict-future coordinates.
open Softmax in
#check @innermost_causalMask_eq_zero
```
```leanOutput bzCausalThm (whitespace := lax)
@innermost_causalMask_eq_zero :
  ∀ {nQ nK diagonal : ℕ} (scores : Tensor ℝ [nQ, nK]) (i : Fin nQ) (j : Fin nK),
  ↑i + diagonal < ↑j →
  (innermost scores (some (Attention.causalMask nQ nK diagonal))).get2 i j = 0
```

It rules out direct attention to a strict-future value. Causality of a complete model also
requires its other operations to preserve that restriction. The connection to a negative-infinity
logit is stated in `EReal`, since `ℝ` has no negative infinity:

```
-- Exact negative infinity gives a zero numerator in the
-- extended-real presentation.
theorem exp_logit_false (score : ℝ) :
    EReal.exp (logit score false) = 0 := by
  simp [logit]
```

TorchLean's attention specification uses a hard-masked numerator: a blocked entry contributes zero
before normalization, so the real-valued theorem needs no extended reals, and a fully blocked row is
defined to be zero.

Each causal row checks something different. Row zero has one allowed key, so its weight is one.
Row one compares two allowed scores and forces the third entry to zero. The last row allows all
three scores and recovers ordinary softmax. Together they separate mask polarity from score scaling
and normalization, and a fully blocked row adds the zero-denominator case. Spelling that case out
matters when comparing APIs that share a Boolean mask type but make different choices for rows with
no visible key.

### Scores in finite precision

A dot product can overflow before division by $`\sqrt{d}`, even when the scaled score fits.
Pre-scaling the queries avoids some overflows, but can instead round a tiny query to zero before it
meets a large key. Our reference attention calculation keeps the ordinary order and, when checked
operations lose range or absorb a nonzero term, reconstructs the complete scaled contraction from
its original finite coefficients. The registered `Op.scaledMatmul` (which a model calls through
`Ops.apply`) takes a fixed scale, so biased and dropout attention can keep that scale inside the
score contraction too. Its IR node and backend audit distinguish this calculation from an ordinary
fixed-left matrix product followed by a multiplication.

On the GPU, the native contraction uses a conservative range flag, and a flagged call can download
the original finite operands and run the same coefficient recovery on the CPU before returning a GPU
buffer. The buffer interface keeps its binary64 scale even for binary32 operands, because narrowing
$`10^{-46}` first would turn it into zero before large inputs could amplify it. Reading the flag
synchronizes the device, and exact-zero and orthogonal products can also take this recovery path.
Original nonfinite inputs keep the native result without this transfer. This recovery isn't a proof
of ATen or of correctly rounded softmax: later native exponential, division and aggregation stages
still round.

The grouped IR operation has a separate numerical range rule. Its scale is an ordinary scalar
parent, so source-range and payload checks bind it just like a weight. The rule encloses the
exact-real contraction and includes the finite staged interval when available. Its reference policy
records the choice between fixed-left arithmetic and exact coefficient replay, and it doesn't accept
an implementation-defined native reduction. Concrete binary32 execution must still pass the
node-by-node interval replay.

Even the denominator needs care: binary16 can't represent $`65536`, but its square root is
$`256`, and casting first would give infinity and erase the score scale. `Context.sqrtNat` keeps
the ordinary calculation when the cast of the count doesn't overflow, and otherwise asks FloatLib to
round the exact rational root directly in the chosen format. Dual and complex contexts lift this
constant construction from their component scalar type.

### The backward pass

TorchLean centers the incoming gradient before the weighted softmax reduction, so a dominant
probability rounded to one need not erase its logit gradient. Both attention derivatives use that
calculation, including with Boolean masks. Fully blocked rows and rows with one allowed key have
zero key derivative over the reals. If large finite incoming gradients overflow during centering,
supported CPU scalars replay the complete weighted calculation from finite coefficients. That
replay still uses the supplied weights, so it can't reconstruct a probability already rounded to
zero. Our rounded-real error bound includes the centering subtraction, but native GPU execution
remains a separate boundary.

The product $`dO\,V^\top` can overflow before the softmax pullback cancels it. A fully blocked row
should have zero gradient, and a singleton softmax should have zero score tangent. Our fused
reference pullback keeps the original contractions instead of trying to recover them from an
already infinite intermediate tensor. That repair reuses the scalar coefficient interface,
including configured binary precisions and nested duals. Biased attention without a score bias
or probability dropout records `Op.scaledDotProductAttention`, whose pullback is that boundary with
the multiplier one, and with a score bias it applies `Op.attentionFromScores` to the biased scores,
whose multiplier can carry gradients too.

Probability dropout at a nonzero rate in training (`nn.functional.attentionFromScores`) applies
`Op.dropout` to the probabilities themselves. A kept probability is divided by `1 - p` with one
rounding, and `p = 1` gives zero even for NaN probabilities. Its value product is an ordinary
`matmul`, whose pullback doesn't retain the original contraction. A fully blocked row passes it no
cotangent (the row is selected against a detached copy), and the sampled mask follows the usual
stop-gradient convention.

Both the JVP and the VJP of `Op.attentionFromScores` keep the original contraction terms, so
recovery can also handle cancellation between large tangent terms or a tiny intermediate amplified
later. The real-valued proofs in
{src "TorchLean/NN/Attention/HardMask/FDeriv.lean"}[`HardMaskedAttention`] show that the JVP and
backward rule of this forward function are adjoint for a fixed optional mask, including fully
blocked rows, and {src "TorchLean/NN/Op/Attention.lean"}[the attention certificates] differentiate
it. {src "TorchLean/NN/Attention/Adjoint.lean"}[`Attention`] proves the same pairing for
`Tensor.scaledDotProductAttentionJVP` and `Tensor.scaledDotProductAttentionBackward` in the query,
key, value and multiplier tangents together, over any leading batch axes. On the GPU, the native
backward checks the contraction and centered pullback, and when recovery is needed it can bring the
original finite coefficients to the CPU and return the recovered gradient to the GPU. This includes
the native attention adapter, but it doesn't prove the ATen kernels or a numerical error bound for
every native execution. Fully blocked rows discard their incoming cotangent, and the reference rule
checks all scalar metadata before treating a weight row as zero.

# Normalization

## Normalization State

{src "TorchLeanExamples/BugZoo/BatchNorm.lean"}[BatchNorm.lean] covers BatchNorm bugs in which the
formula or the state is wrong but the layer still returns a tensor {Informal.citep batchnorm2015}[].
[CRADLE](https://www.cs.purdue.edu/homes/lintan/publications/cradle-icse19.pdf) reported a BatchNorm
epsilon placement issue across backends, and
[LEMON](https://lingming.cs.illinois.edu/courses/cs598ast-f20/paper-dnn-lib-testing.pdf) found
moving-statistics bugs and BatchNorm layers that produce NaNs.

Putting epsilon inside or outside the square root changes the normalization formula. The following
binary64 computations use a fixed mean of zero and variance of zero, with incoming value 2. Fixed
statistics like these need not equal the mean and variance of the incoming batch:

```lean (name := bzEpsIn)
/-- Epsilon inside the root, the way the spec has it. -/
def bzEpsInside (x mean variance gamma beta eps : Float) :
    Float :=
  ((x - mean) / (variance + eps).sqrt) * gamma + beta

#eval bzEpsInside 2 0 0 1 0 1e-5
```
```leanOutput bzEpsIn (whitespace := lax)
632.455532
```

```lean (name := bzEpsOut)
/-- Epsilon outside the square root, the classic slip. -/
def bzEpsOutside (x mean variance gamma beta eps : Float) :
    Float :=
  ((x - mean) / (variance.sqrt + eps)) * gamma + beta

#eval bzEpsOutside 2 0 0 1 0 1e-5
```
```leanOutput bzEpsOut (whitespace := lax)
200000.000000
```

The second result is about 316 times the first. Both computations use Lean's binary64 `Float`, so
the difference comes from the placement of epsilon alone. Comparing this reference with a native
binary32 implementation also requires accounting for the change of precision.

The specification states the placement as an equation over the reals, where there is no rounding:

```lean (name := bzEpsThm)
-- On constant inputs batch normalization is the scalar
-- formula with epsilon inside the guarded square root.
open TorchLeanExamples.BugZoo.BatchNorm in
#check @normalize_scalar
```
```leanOutput bzEpsThm (whitespace := lax)
@normalize_scalar :
  ∀ {s : Shape} (dim : Fin s.rank) (x mean variance gamma beta epsilon : ℝ),
  (Tensor.full s x).batchNorm dim (Tensor.full [s.extent dim] gamma)
      (Tensor.full [s.extent dim] beta)
      (BatchNorm.Stats.running (Tensor.full [s.extent dim] mean)
        (Tensor.full [s.extent dim] variance))
      epsilon =
    Tensor.full s
      ((x - mean) / MathFunctions.sqrt (variance + epsilon) * gamma + beta)
```

The formula takes the square root of the running variance plus epsilon as it stands, as PyTorch
does. Over the reals that root is zero below zero, and in IEEE formats it is NaN there.

BatchNorm inference also depends on its running statistics. Passing them as arguments lets the
reference theorem fix that state and show that inference is affine in the input, along any channel
axis:

```lean (name := bzAffine)
-- The scale and bias are chosen before the input is
-- quantified.
open TorchLeanExamples.BugZoo.BatchNorm RunningStats in
#check @batchNorm_affine
```
```leanOutput bzAffine (whitespace := lax)
@batchNorm_affine :
  ∀ {s : Shape} (dim : Fin s.rank)
    (stats : RunningStats (s.extent dim))
    (gamma beta : Tensor ℝ [s.extent dim])
    (epsilon : optParam ℝ normalizationEpsilon),
  ∃ scale bias,
    ∀ (x : Tensor ℝ s),
      x.batchNorm dim gamma beta
          (BatchNorm.Stats.running stats.mean stats.variance) epsilon =
        x * scale + bias
```

The existential witnesses precede the input quantifier, so the same scale and bias work for every
input. That order makes this an affine-map statement rather than an equality whose witnesses could
change with each input. Once the running statistics are fixed, downstream interval bounds and
Lipschitz arguments can use the common affine representation.

The fixed inference statistics explain the large value above: with an incoming value of two and a
supplied running mean and variance of zero, the numerator is nonzero and the small denominator
amplifies it. In a one-feature LayerNorm, by contrast, the mean is computed from that same feature
and the centered numerator vanishes, so the two entries have different outputs even with identical
epsilon values. The affine theorem concerns fixed statistics. Changing them during training
changes the affine map and requires a statement about the state update as well.

Normalization also needs care before the square root. In binary32, squaring `[3e20, 4e20]`
overflows even though its normalized entries are ordinary numbers. RMSNorm and regularized L2
normalization scale the input before squaring and divide epsilon by the same scale twice, because
scaling only the input would change the model's epsilon. We detach the scale, since it cancels from
the real function, and the tape records the remaining operations as usual. `Tensor.normalizeL2_eq`
checks that real identity, including the mean-square variant, at every epsilon, but it isn't a
floating-point error bound.

Safe norm scaling is established numerical analysis, not a new failure mechanism; see [Algorithm
978](https://doi.org/10.1145/3061665) and [PyTorch's
notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html). The chosen format still
limits the reduction and gradients, and nonfinite inputs can propagate NaN differently from the
unscaled formula.

## LayerNorm Degenerate Axis

{src "TorchLeanExamples/BugZoo/LayerNormAxis.lean"}[LayerNormAxis.lean] covers LayerNorm over an
axis of length one, `normalized_shape=(1,)` in PyTorch's terms. The mean of a single feature is the
feature itself, so the centered value $`x-x` is zero and so is the variance. Over the reals the
output is the bias and the input and scale gradients are zero; the bias gradient is the upstream
cotangent and doesn't vanish in general. The entry evaluates this case at a large input
($`x=10^6`), with weight 2, bias 3 and epsilon $`10^{-5}`:

```lean (name := bzLnFwd)
-- A one-feature normalized value should leave only the
-- affine bias.
#eval LayerNormAxis.forward
```
```leanOutput bzLnFwd (whitespace := lax)
3.000000
```

```lean (name := bzLnDw)
-- The scale gradient multiplies the zero centered
-- activation.
#eval LayerNormAxis.backward.scale[0]
```
```leanOutput bzLnDw (whitespace := lax)
0.000000
```

```lean (name := bzLnDx)
-- The input gradient cancels when the normalization axis
-- has one feature.
#eval
  let dx := LayerNormAxis.backward.input
  dx[((0 : Fin 1), (0 : Fin 1))]
```
```leanOutput bzLnDx (whitespace := lax)
0.000000
```

The evaluations return the bias and two zero gradients. The scale-gradient theorem quantifies over
real inputs and every epsilon:

```lean (name := bzLnThm)
-- Inspect the real-valued scale-gradient contract behind
-- the numerical probe.
open LayerNormAxis in
#check @scaleGrad_eq_zero
```
```leanOutput bzLnThm (whitespace := lax)
@scaleGrad_eq_zero :
  ∀ {seqLen : ℕ} (x : Tensor ℝ [seqLen, 1])
    (gamma : Tensor ℝ [1]) (dy : Tensor ℝ [seqLen, 1])
    (epsilon : ℝ),
  (LayerNorm.backward x gamma dy epsilon).scale = 0
```

The source proves the forward and input-gradient statements as well (`affine_eq_bias` and
`inputGrad_eq_zero`). The forward value and the two gradients are kept as separate outputs so that
agreement in one can't hide disagreement in another: the bias survives normalization, and the scale
multiplies a zero normalized activation. These outputs don't measure native-framework residuals or
training accuracy.

## Constant Normalization Slice

{src "TorchLeanExamples/BugZoo/ConstantSlice.lean"}[ConstantSlice.lean] covers a whole slice with
zero variance. Constant rows or channel slices appear in padding-heavy batches, masked tokens,
uniform images and clipped signals. An implementation that assumes positive variance can divide by
zero, produce `NaN` or take a backend-specific branch on such a slice.

The contract passes the mean `x` and the variance zero as running statistics. Its forward and
scale-gradient statements cover the same degeneracy as the one-feature case:

```lean (name := bzConstSlice)
-- This theorem assumes the constant-slice mean and variance
-- have their stated values.
open ConstantSlice in
#check @scaleGrad_eq_zero
```
```leanOutput bzConstSlice (whitespace := lax)
@scaleGrad_eq_zero :
  ∀ {s : Shape} (dim : Fin s.rank) (x epsilon : ℝ)
    (gamma : Tensor ℝ [s.extent dim]) (dy : Tensor ℝ s),
  (BatchNorm.runningBackward (Tensor.full s x) dim gamma
        (Tensor.full [s.extent dim] x) (Tensor.full [s.extent dim] 0)
        epsilon dy).scale =
    0
```

The one-feature theorem above is a statement about `LayerNorm.backward`, and
`ConstantSlice.scaleGrad_eq_zero` is a statement about `BatchNorm.runningBackward`. The companion
`normalize_const` states that batch normalization of a constant input, with that constant as
running mean and zero as running variance, outputs the bias.

The theorem starts after the statistics have been supplied. Every entry of its input and running
mean is `x` and every entry of its running variance is zero, but it doesn't prove that a reduction
kernel computes those statistics exactly. That matters for longer constant slices, where summation
and division introduce their own rounding. The same contract applies to several normalization
layers that use different axes; to apply it to a complete layer, identify the slice and connect the
layer's statistics to the values in the statement.

# Inference and Serving

## Batch Invariance

Serving systems can change an output depending on which other requests share its batch, through
dynamic batching, kernel selection, reduction order and scheduling, even with sampling randomness
off. Recent LLM serving work documents this: [Thinking Machines on inference
nondeterminism](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and an
[LLM inference engine bug study](https://arxiv.org/abs/2506.09713).

The reference semantics is `Tensor.mapLeading [batch]`, which applies the same function to each
row independently. The second row of a batched squaring:

```lean (name := bzBatchMap)
-- Square each batch row independently, then select the
-- second output row.
#eval (Tensor.mapLeading [2]
  (fun r => r * r) bzMat).unstack 1
```
```leanOutput bzBatchMap (whitespace := lax)
[16.000000, 25.000000, 36.000000]
```

The same row computed on its own:

```lean (name := bzBatchOne)
-- Compare with squaring that same row outside the batch
-- map.
#eval (bzMat.unstack 1 * bzMat.unstack 1)
```
```leanOutput bzBatchOne (whitespace := lax)
[16.000000, 25.000000, 36.000000]
```

The general equality follows from the definition of `mapLeading`:

```lean (name := bzBatchThm)
-- The map/unstack equality states row independence for an
-- arbitrary function.
open TorchLean.Tensor in
#check @unstack_mapLeading
```
```leanOutput bzBatchThm (whitespace := lax)
@unstack_mapLeading :
  ∀ {α : Type} [inst : Storage α] {batch : ℕ}
    {inShape outShape : Shape} (f : Tensor α inShape → Tensor α outShape)
    (xs : Tensor α (Shape.dim batch inShape)) (i : Fin batch),
  (mapLeading [batch] f xs).unstack i = f (xs.unstack i)
```

Batch independence is a property of the chosen reference computation. A function passed to
`mapLeading` receives one row, so it can't inspect neighboring requests through that input. An
operation that intentionally computes statistics across the batch has a different interface and
shouldn't satisfy this rowwise equation.

A native implementation raises a further question: whether evaluating a row alone produces the same
bits as evaluating it inside a larger batch, since different matrix shapes can select different
reduction orders. To test the native path, compare the same row and weights at both batch sizes
with dropout disabled. Applying the reference theorem to that execution requires a conformance
result or a numerical error bound, and a small observed discrepancy supplies neither.

## KV Cache

{src "TorchLeanExamples/BugZoo/KVCache.lean"}[KVCache.lean] covers the cache update of a decoder,
which appends a key and a value for each new token. The [LLM inference engine bug
study](https://arxiv.org/abs/2506.09713) reports cache-shift bugs among others. An off-by-one
write, for instance, keeps the cache the right shape and puts the wrong value where attention reads
it, so the entry states the append rule at the level of entries. Appending a key and a value to a
one-token cache:

```lean (name := bzKV)
/-- A one token cache holding a zero key and value. -/
def bzCache : KVCache Float 1 [2] :=
  { keys := Tensor.full [1, 2] 0.0
    values := Tensor.full [1, 2] 0.0 }

#eval (KVCache.append bzCache [1.0, 2.0] [3.0, 4.0]).keys
```
```leanOutput bzKV (whitespace := lax)
[[0.000000, 0.000000], [1.000000, 2.000000]]
```

The new key is in the last slot and the old row comes first. The result type records the new length
(two) but not the row contents. The final-slot theorem says where the appended key appears:

```lean (name := bzKVThm)
-- Check which cache slot contains the key after appending
-- one token.
open KVCache in
#check @append_last_key
```
```leanOutput bzKVThm (whitespace := lax)
@append_last_key :
  ∀ {α : Type} [inst : Storage α] {seqLen : ℕ} {tokenShape : Shape}
    (cache : KVCache α seqLen tokenShape)
    (newKey newValue : Tensor α tokenShape),
  (cache.append newKey newValue).keys[seqLen] = newKey
```

`append_past` covers the earlier slots: below `seqLen`, the appended keys and values read as the
cached ones. `append` uses the library's one-entry append `Tensor.snoc`, and the two theorems are
instances of its lemmas `Tensor.unstack_snoc_last` and `Tensor.unstack_snoc_castSucc`. The RoPE
schedule below appends with `Tensor.snoc` too.

The two axes have separate roles: the sequence length counts stored token positions and the head
dimension counts coordinates of each key or value. The general cache accepts any token shape, and
appending increases the sequence length while preserving that shape. Checking only the final key
would miss a value written to the wrong slot, so the source also proves the final-value theorem
`append_last_value`. Full cached decoding needs more than these append facts: the query must read
the matching key and value prefix with the same mask and positions as full-sequence attention.
These local contracts are pieces of that comparison, which the library proves for the attention
core in {src "TorchLean/NN/Attention/KVCache.lean"}[`NN/Attention/KVCache.lean`]:
`Attention.scaledDotProductAttention_step` states that the attention of the new query rows over
the cached keys and values equals the matching rows of the causal attention of the whole sequence,
at every scalar type.

## RoPE Position

{src "TorchLeanExamples/BugZoo/RoPEPosition.lean"}[RoPEPosition.lean] covers the position assigned
to the next cache slot for its rotary embedding, another class in the [LLM inference engine bug
study](https://arxiv.org/abs/2506.09713). If the position is off by one, the shapes still agree and
generation continues. The entry keeps the positions in a tensor: appending grows its length by one,
and the default position is the old sequence length:

```lean (name := bzRope)
/-- Positions already issued for two decoded tokens. -/
def bzSchedule : Tensor Nat [2] := [0, 1]

#eval RoPEPosition.append bzSchedule
```
```leanOutput bzRope (whitespace := lax)
[0, 1, 2]
```

```lean (name := bzRopeThm)
-- The appended position follows the zero-based
-- sequence-length convention.
open RoPEPosition in
#check @append_last
```
```leanOutput bzRopeThm (whitespace := lax)
@append_last :
  ∀ {seqLen : ℕ} (schedule : Tensor ℕ [seqLen])
    (position : optParam ℕ seqLen),
  (append schedule position)[seqLen] = position
```

The appended position is the old sequence length, not the previous position plus one. A cache that
uses an offset or nonconsecutive positions passes the next position as an argument:

```lean (name := bzRopeOffset)
#eval RoPEPosition.append bzSchedule (position := 12)
```
```leanOutput bzRopeOffset (whitespace := lax)
[0, 1, 12]
```

A position schedule separates a token's storage slot from the position its embedding uses. They
coincide in the `[0, 1, 2]` example, but not after a window has been shifted or a prefix has been
given an offset. The theorem covers whichever position is supplied, and the default is `seqLen`
regardless of the last stored position. No rotation is evaluated here: the entry checks the
bookkeeping that supplies positions to a rotation implementation.

## Tokenizer Boundary

{src "TorchLeanExamples/BugZoo/Tokenizer.lean"}[Tokenizer.lean] covers the boundary between a
tokenizer and a model, where the [LLM inference engine bug study](https://arxiv.org/abs/2506.09713)
reports configuration mismatches. A model can have eight vocabulary entries while the tokenizer
emits id eight. Giving every id an index type bounded by the vocabulary rules that out before an
embedding lookup, and naming the padding and end-of-sequence ids lets them be compared with the
model configuration. A contract is a vocabulary size plus the special ids, each carrying its own
bound:

```lean (name := bzTok)
/-- A tiny tokenizer configuration with eight ids. -/
def bzTokenizer : Tokenizer :=
  { vocabularySize := 8
    paddingTokenId := ⟨0, by decide⟩
    endOfSequenceTokenId := ⟨7, by decide⟩ }

#eval (bzTokenizer.paddingTokenId.val,
  bzTokenizer.endOfSequenceTokenId.val)
```
```leanOutput bzTok (whitespace := lax)
(0, 7)
```

An end-of-sequence id of `⟨8, by decide⟩` would require a proof of $`8<8`, so it fails to
elaborate. The following theorem extracts the bound already carried by each id:

```lean (name := bzTokThm)
-- Recover the vocabulary bound carried by every token in
-- the sequence.
open Tokenizer in
#check @token_lt_vocabulary
```
```leanOutput bzTokThm (whitespace := lax)
@token_lt_vocabulary :
  ∀ {vocabularySize sequenceLength : ℕ}
    (sequence : Tensor (Fin vocabularySize) [sequenceLength])
    (position : Fin sequenceLength),
  ↑sequence[position] < vocabularySize
```

Every token id constructed at this type is in range, and `padding_lt_vocabulary` gives the
corresponding bound for padding. An importer or tokenizer bridge must establish the bound when it
converts external data, and that is why the theorem is useful even though `Fin` already carries the
information: an external integer must cross this boundary before it can index the typed sequence.
Afterwards ordinary tensor code can rely on the bound.

The type doesn't require the two special ids to be distinct, and it says nothing about the
embedding vector of either id. Nor do the bounds establish that two tokenizers assign the same text
or special-token meaning to an id. Those are separate agreements between tokenizer and model, for
an importer contract to handle.

# Compilation

## Compiler Boundary

Optimized graphs can run and return tensors while computing a different function from the source
program. [NNSmith](https://arxiv.org/abs/2207.13066) found compiler bugs across TVM, TensorRT,
ONNXRuntime and PyTorch, [FreeFuzz](https://arxiv.org/abs/2201.06589) found framework and API bugs
by mining real snippets, and a recent [PyTorch compiler correctness
study](https://arxiv.org/abs/2604.08720) focuses on silent `torch.compile` wrong outputs.

The translation a verifier depends on is the lowering of a TorchLean forward program to the IR
graph it bounds. `IR.lowerForward` records the program as a typed graph and builds its operator
graph. On every input, the lowered graph returns the recorded graph's value at its output
({src "TorchLean/NN/IR/Lowering.lean"}[`IR.lowerForward_eq_ok`]). The comparison includes the
parameters: lowering stores them in the graph's payload, and a different constant or parameter
tensor would describe a different computation. No theorem relates the recorded graph to the source
program, so a wrong recording is outside the theorem. The compared functions are Lean denotations,
and generated machine code and external kernels require separate conformance evidence.

# Camera Geometry

## Geometry 3D Projection

{src "TorchLean/Verify/Camera.lean"}[TorchLean.Camera] checks a camera projection. Vision and
robotics pipelines use a camera matrix to project 3D points to image coordinates:

$$`(u,v)=\left(\frac{x}{z},\frac{y}{z}\right)`

up to intrinsics and coordinate conventions. Projection fails when depth is zero or has the wrong
sign, when coordinate frames are swapped, or when the denominator convention is implicit, and a
tensor is still returned. Public reports on camera conventions and projected boxes, such as
[PyTorch3D #522](https://github.com/facebookresearch/pytorch3d/issues/522) and
[Detectron2 #2402](https://github.com/facebookresearch/detectron2/issues/2402), motivate the entry;
the {src "TorchLeanExamples/BugZoo/README.md"}[BugZoo README] lists the others.

The camera certificate check is decidable. The example camera has focal length 100 and principal
point at the image centre:

```lean (name := bzCam)
open Camera in
/-- A pinhole camera, focal length 100, centre at 50. -/
def bzCamera : CameraMatrix ℚ :=
  [[100, 0, 50, 0], [0, 100, 50, 0], [0, 0, 1, 0]]

/-- Eight cube corners, four to six units away. -/
def bzCorners : Tensor ℚ [8, 3] :=
  [[-1, -1, 4], [1, -1, 4], [1, 1, 4], [-1, 1, 4],
   [-1, -1, 6], [1, -1, 6], [1, 1, 6], [-1, 1, 6]]

#check bzCorners
```
```leanOutput bzCam (whitespace := lax)
bzCorners : Tensor ℚ [8, 3]
```

At the near face, depth is 4, so the corners project to $`100\cdot(\pm 1)/4+50`, giving 25 and 75.
The far face has depth 6 and projects to $`50\pm 100/6`, inside that range. So the enclosing image
box is $`[25,25,75,75]`. Rationals keep these calculations exact:

```lean (name := bzCert)
open Camera in
/-- A detector box that does enclose the projection. -/
def bzCert : BoxCameraCert ℚ :=
  { width := 100, height := 100, tol := 0
    camera := bzCamera, corners := bzCorners
    bbox := [25, 25, 75, 75] }

#eval Camera.checkCert bzCert
```
```leanOutput bzCert (whitespace := lax)
true
```

Shrinking the claimed box by five pixels on each side excludes the projected near-face corners,
and the same checker rejects it:

```lean (name := bzCertTight)
open Camera in
/-- The same scene, with a box five pixels too tight. -/
def bzCertTight : BoxCameraCert ℚ :=
  { bzCert with bbox := [30, 30, 70, 70] }

#eval Camera.checkCert bzCertTight
```
```leanOutput bzCertTight (whitespace := lax)
false
```

Changing only the claimed box tests the enclosure condition with the camera and corners fixed. The
pair doesn't test every conjunct independently: `checkCert` decides all of `BoxCameraCert.Valid`,
which also requires a positive image size, an ordered box inside the image, positive depths and a
projection inside the image.

The soundness theorem connects acceptance to the geometric predicate:

```lean (name := bzGeoThm)
-- Connect Boolean certificate acceptance to all fields of
-- the geometric predicate.
open Camera in
#check @checkCert_sound
```
```leanOutput bzGeoThm (whitespace := lax)
@checkCert_sound :
  ∀ {α : Type} [inst : Storage α] [inst_1 : OfNat α 0]
    [inst_2 : OfNat α 1] [inst_3 : Add α] [inst_4 : Sub α]
    [inst_5 : Mul α] [inst_6 : Div α] [inst_7 : LE α]
    [inst_8 : LT α]
    [inst_9 : DecidableRel fun x1 x2 => x1 ≤ x2]
    [inst_10 : DecidableRel fun x1 x2 => x1 < x2]
    {cert : BoxCameraCert α},
  checkCert cert = true → cert.Valid
```

The typeclasses provide storage for tensor entries, arithmetic operations and decidable
comparisons. At `ℚ` those operations compute the projection exactly, so acceptance establishes the
rational geometric claim. At `Float` the same theorem establishes a predicate about rounded float
computations, but it doesn't bound their distance from the exact real projection. The companion
`ofHomogeneous_inside_bbox` instead assumes nonnegative enclosing intervals for the homogeneous
numerators and a depth interval bounded away from zero. Applying it to a float executor requires
showing that the executor's intervals enclose both the geometric uncertainty and the rounding
error.

The certificate carries its own `pointCount` (eight is the default used by this cuboid example).
Its point tensor has shape `[pointCount, 3]`, and the depth and containment conditions quantify
over those points, so a different count describes the same projection problem for another finite
point set. With zero points the pointwise conditions are vacuous, while the image and box checks
still apply. Acceptance doesn't establish that the points are the corners of a cuboid or that a
detector found the right object.

# Checking an Optimization Against the Catalog

Suppose an optimization rewrites causal attention, for example as a fused kernel
{Informal.citep flashattention2022}[]. The strict-future theorem is the reference condition, and a
runtime comparison should cover visible keys, strict-future keys and fully blocked rows. The
flipped-mask calculation above shows why: a polarity flip preserves the output shape while changing
all three cases, since the current key becomes blocked, future keys become visible and the last row
becomes fully blocked. Comparing the resulting weights shows which condition fails.

A layout change must also preserve which axis holds queries and which holds keys, and a fused
implementation must preserve the chosen mask and normalization semantics. If a separate loss
optimization combines softmax and logarithm, the stable-loss equation specifies its reference
expression. For compiler lowering, the theorem above covers the step from the recorded typed graph
to the IR. For binary32 execution, a numerical conformance argument must also account for rounding
and the selected kernels.

# Verification Scope

Our theorems describe TorchLean reference objects. A numerical comparison measures a particular
implementation under its selected dtype, device and execution policy, and a deployment guarantee
requires connecting that runtime to the reference object and the theorem's hypotheses. The
remaining obligations and scope distinctions are:

- The KV cache theorems of this file cover one append: the final slot (`append_last_key`,
  `append_last_value`) and every earlier slot (`append_past`). Agreement of cached attention with
  full-sequence causal attention is proved for the attention core
  (`Attention.scaledDotProductAttention_step`); the library's cached decoding of whole Transformer
  stacks is compared with the full forward pass by a test, not a theorem.
- The one-feature LayerNorm scale-gradient theorem concerns the `scale` field of
  `LayerNorm.backward`, and the constant-slice theorem concerns the `scale` field of
  `BatchNorm.runningBackward`. They are separate propositions.
- The masked-mean epsilon is a policy choice. With one active label it multiplies the real-valued
  mean by $`1/(1+\varepsilon)`, a relative shrinkage of $`\varepsilon/(1+\varepsilon)`. Another
  policy for fully ignored batches needs its own definition.
- FloatLib's native add/sub proofs require finite operands. Its square-root export theorem covers
  all configured inputs through NaN canonicalization. Compiled CPU instructions, vectorized
  reductions and CUDA kernels are separate boundaries with no theorem here.
- The 3D projection check is exact at `ℚ`. At `Float` the same theorem still establishes
  `BoxCameraCert.Valid` for the float-valued predicate. Exact real containment needs the interval
  statement described above and an argument that the float executor's intervals enclose the
  projection.

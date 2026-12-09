import Verso
import VersoManual
import VersoBlueprint
import FloatLib.Floats
import FloatLib.Floats.Formats.BinaryInterchange
import FloatLib.Floats.Formats.Flocq.Theory.Rounding.Affine
import TorchLean.Verify.Floats.IEEE754
import TorchLean.Verify.NumericalCertificate
import TorchLean.Verify.RuntimeApprox.NF.Attention
import TorchLean.Verify.RuntimeApprox.NF.Convolution
import TorchLean.Verify.RuntimeApprox.NF.EndToEnd
import TorchLean.Verify.RuntimeApprox.NF.Normalization
import TorchLean.Verify.RuntimeApprox.NF.Optimizers
import TorchLean.Verify.RuntimeApprox.NF.ReductionOps
import TorchLean.Verify.RuntimeApprox.OptimizerContract
import TorchLean.Verify.RuntimeApprox.InverseTrigonometric
import TorchLean.Verify.RuntimeApprox.OnlineSoftmax
import TorchLean.Verify.RuntimeApprox.TransformerBlock

open Verso.Genre
open Verso.Genre.Manual
open Informal

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Theorem index: FloatLib's formats, the executable scalars and the binary32 models. -/

#doc (Manual) "Floating-Point Numerics" =>

This part covers FloatLib's generic rounding theory and the two accounts of IEEE 754 arithmetic
that TorchLean uses: the rounded-real model `Rounded format`, which has no overflow and no special
values, and the executable bit-level formats `ExecFloat.Binary`, which have signed zeros,
infinities and NaNs. Refinement theorems connect the second to the first on finite results. The
last group carries scalar error bounds through graphs, optimizer updates, softmax, a transformer
block and checked numerical certificates.

:::group "generic_numerics"
Generic formats, rounding, and quantization.
:::

:::definition "radix_float_values" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.FloatRep")
`FloatRep` stores an integer mantissa and exponent at a chosen radix. Its real interpretation is the
exact value of that pair.
:::

:::definition "representable_float_grid" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.GenericRepresentable")
`GenericRepresentable` says when a real number belongs to the grid selected by a radix and a valid
exponent policy. Fixed, unbounded, and gradual-underflow formats are instances of this setup.
:::

:::definition "nearest_integer_rounding" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.ValidRndToNearest")
`ValidRndToNearest rnd` is the contract on an integer rounding rule `rnd : ℝ → ℤ`: it is monotone,
fixes every integer, and satisfies $`|\mathtt{rnd}(x) - x| \le 1/2` for every real `x`.
:::

:::definition "generic_grid_rounding" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.round")
`round` scales its input at the canonical exponent, applies the supplied integer rounding rule, and
maps the resulting {uses "radix_float_values"}[mantissa/exponent pair] back to a real value.
Nearestness and tie handling come from that rule.

The exponent is chosen from the magnitude of the input before integer rounding. The same format
therefore supports nearest and directed modes, but a nearest-error theorem doesn't transfer to a
directed mode just because the two have the same representable values.
:::

:::theorem "nearest_rounding_error" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.error_bound_ulp")
`Flocq.error_bound_ulp`: if the integer rule `rnd` satisfies {uses "nearest_integer_rounding"}[the
nearest-rounding contract], then for every real `x`, {uses "generic_grid_rounding"}[generic grid
rounding] satisfies

$$`|\mathtt{round}(x) - x| \le \mathtt{ulp}(x)/2.`
:::

:::proof "nearest_rounding_error"
We apply {uses "nearest_integer_rounding"}[the half-integer error bound] to the scaled mantissa,
then rescale at the exponent used by {uses "generic_grid_rounding"}[the grid rounder].
:::

:::definition "affine_quantizer" (parent := "generic_numerics") (lean := "FloatLib.Numerics.Quantization.RealAffineQuantizer")
A bounded affine quantizer records its positive scale, zero point, and nonempty integer code range
`[qmin, qmax]`. Its `quantize` operation takes the integer rounding rule as a separate argument.
:::

:::theorem "affine_quantization_accuracy" (parent := "generic_numerics") (lean := "FloatLib.Floats.Formats.Flocq.affine_dequantize_quantize_error_le_half")
`Flocq.affine_dequantize_quantize_error_le_half`: for an {uses "affine_quantizer"}[affine quantizer]
`q`, an integer rule satisfying {uses "nearest_integer_rounding"}[the nearest-rounding contract] and
a real `x` whose unclipped code lies in the code range,
$`\mathtt{q.qmin} \le \mathtt{q.rawCode}\ \mathit{rnd}\ x \le \mathtt{q.qmax}`, the reconstruction
satisfies $`|\mathtt{q.roundedValue}\ \mathit{rnd}\ x - x| \le \mathtt{q.scale}/2`.

The range hypothesis is needed: when the code saturates, the error can exceed half a step.
:::

:::proof "affine_quantization_accuracy"
We apply {uses "nearest_integer_rounding"}[the half-integer error bound] to the scaled input and
multiply by the positive scale of {uses "affine_quantizer"}[the quantizer].
:::

:::group "binary32_semantics"
Proof-oriented and executable accounts of IEEE 754 binary32.
:::

:::definition "rounded_real_fp32" (parent := "binary32_semantics") (lean := "TorchLean.Rounded")
`Rounded format` specializes {uses "representable_float_grid"}[the generic format theory] to
nearest-even rounding on the grid of `format`, as a type of real values. It has no NaNs, no
infinities and no upper exponent bound, so statements about those cases use the executable
formats of FloatLib.
:::

:::theorem "fp32_rounding_accuracy" (parent := "binary32_semantics") (lean := "FloatLib.Floats.Formats.BinaryInterchange.Model.abs_roundAt_sub_le")
`Model.abs_roundAt_sub_le`: for every format `fmt` (binary32 included) and every real `x`,
nearest-even rounding in the {uses "rounded_real_fp32"}[rounded-real model] satisfies
$`|\mathtt{roundAt}\ \mathit{fmt}\ x - x| \le \mathtt{halfUlpAt}\ \mathit{fmt}\ x`. The bound
`halfUlpAt` follows the subnormal grid near zero, where no uniform relative-error bound holds.
:::

:::proof "fp32_rounding_accuracy"
Unfolding {uses "rounded_real_fp32"}[the format's rounding] exposes the generic real-valued
rounder with the format's exponent policy and nearest-even integer rounding, and
{uses "nearest_rounding_error"}[the generic half-ULP theorem] gives the bound.
:::

:::definition "executable_binary32" (parent := "binary32_semantics") (lean := "FloatLib.Floats.ExecFloat.Binary")
`ExecFloat.Binary e m` is FloatLib's configured binary format with `e` exponent bits and `m`
fraction bits; binary32 is `ExecFloat.Binary 8 23`, and wider and custom formats use the same
interface. Operations act on encodings: addition, multiplication, division, fused multiply-add and
square root, with explicit rounding modes and operation-specific exception status.
:::

:::theorem "finite_ieee_refinement" (parent := "binary32_semantics") (lean := "FloatLib.Floats.ExecFloat.Binary.toReal_add_eq_roundAt")
`ExecFloat.Binary.toReal_add_eq_roundAt`: in an IEEE format, if the
{uses "executable_binary32"}[executable sum] of `left` and `right` is finite, then

$$`\mathtt{toReal}(\mathit{left} + \mathit{right})
  = \mathtt{roundAt}(\mathtt{toReal}\ \mathit{left} + \mathtt{toReal}\ \mathit{right}),`

the {uses "rounded_real_fp32"}[nearest-even rounding] of the exact sum. The theorems
`toReal_sub_eq_roundAt`, `toReal_mul_eq_roundAt`, `toReal_fma_eq_roundAt`, `toReal_div_eq_roundAt`
(which also asks for a finite divisor) and `toReal_sqrt_eq_roundAt` (for a finite zero or positive
operand) state the same for the other operations.
:::

:::proof "finite_ieee_refinement"
We decode {uses "executable_binary32"}[the finite operands] to dyadics and identify the bit-level
result with {uses "rounded_real_fp32"}[nearest-even real rounding].

For a composed expression, each intermediate operation must satisfy the hypothesis of its own
theorem. Finite inputs don't suffice, since a sum or product of finite operands can overflow before
the final output is formed.
:::

:::theorem "directed_addition_lower_bound" (parent := "binary32_semantics") (lean := "FloatLib.Floats.Formats.BinaryInterchange.Model.toEReal_add_down_le")
`Model.toEReal_add_down_le`: in an IEEE format (binary32 included), for finite operands `x` and `y`,
downward-rounded {uses "executable_binary32"}[addition] (`mode := .down`), read in the extended
reals, is at most the exact sum $`\mathtt{toReal}\ x + \mathtt{toReal}\ y`. Overflow to negative
infinity is covered.
:::

:::proof "directed_addition_lower_bound"
We decode the finite {uses "executable_binary32"}[operands] to dyadics, compute their exact dyadic
sum, and apply soundness of downward rounding in the extended reals. At exact cancellation the
result is a signed zero, which denotes zero.
:::

:::theorem "directed_addition_upper_bound" (parent := "binary32_semantics") (lean := "FloatLib.Floats.Formats.BinaryInterchange.Model.le_toEReal_add_up")
`Model.le_toEReal_add_up`: in an IEEE format (binary32 included), for finite operands `x` and `y`,
the exact sum $`\mathtt{toReal}\ x + \mathtt{toReal}\ y` is at most upward-rounded
{uses "executable_binary32"}[addition] (`mode := .up`), read in the extended reals. Overflow to
positive infinity is covered.
:::

:::proof "directed_addition_upper_bound"
Decoding the finite {uses "executable_binary32"}[operands] gives their exact dyadic sum, and
soundness of upward rounding in the extended reals finishes the proof.

The two directed theorems need no finite-result hypothesis. An infinite endpoint is still a valid
one-sided bound, although it may be too wide for a later verification step. The refinement theorem
above, whose conclusion is an equation between real numbers, does need its finite-result
hypothesis.
:::

:::theorem "correctly_rounded_inverse_trigonometric" (parent := "binary32_semantics") (lean := "TorchLean.ConfiguredBinary.InverseTrigonometric.toReal_atan")
`ConfiguredBinary.InverseTrigonometric.toReal_atan`: in every IEEE format, for a finite input `x`,
`toReal (atan x) = roundAt fmt (Real.arctan (toReal x))`, so TorchLean's `atan` is correctly
rounded; `isFinite_atan` shows that the result is finite. `toReal_asin` and `toReal_acos` state the
same for inputs with $`|\mathtt{toReal}\ x| \le 1`, and `toReal_atan2` for finite operands other
than the origin, with the principal argument as the exact value and the sign of a zero `y` taken
into account. These functions form the `InverseTrig` capability of every configured format,
including {uses "executable_binary32"}[binary32].
:::

:::proof "correctly_rounded_inverse_trigonometric"
FloatLib's exact comparisons of the inverse functions with rational boundaries decide the rounding
through {uses "generic_grid_rounding"}[the format's rounding]. The exact result is at most $`\pi`
in magnitude, below the overflow threshold of every IEEE format, so its rounding is finite.
:::

:::group "runtime_error_bounds"
Operator bounds composed across programs.
:::

:::theorem "compositional_forward_approximation" (parent := "runtime_error_bounds") (lean := "TorchLean.RuntimeApprox.eval_approx")
`RuntimeApprox.eval_approx`: let `g` be a forward graph whose nodes pair a real specification with a
runtime implementation and carry a local approximation theorem. If every runtime input tensor in
`xR` is within its bound in `epsIn` of the matching specification tensor in `xS`
(`ApproxCtx toSpec xS xR epsIn`, over {uses "shape_indexed_tensors"}[typed tensors]) and the premise
of every node holds (`evalPremises g epsIn xR`), then the context computed by the runtime graph is
within the bounds `evalBounds g epsIn xR` of the context computed by the specification graph.
:::

:::proof "compositional_forward_approximation"
Induction over the graph (`approxCtx_evalTrace`). Each step applies the node's local theorem
`RuntimeApprox.FwdNode.sound` and extends the approximation of
{uses "shape_indexed_tensors"}[the typed context] with `RuntimeApprox.ApproxCtx.snoc`.
:::

:::theorem "compositional_reverse_approximation" (parent := "runtime_error_bounds") (lean := "TorchLean.RuntimeApprox.backprop_approx")
`RuntimeApprox.backprop_approx`: for a graph whose nodes carry local forward and VJP approximation
theorems, suppose the runtime inputs approximate the specification inputs within `epsIn`, the
runtime cotangent seeds approximate the specification seeds within `epsSeed`, the forward and
reverse premises hold (`evalPremises`, `backpropPremises`), and `addSound` proves that `addBound`
bounds the error of a context-wise sum. Then the reverse pass `GraphData.backpropCtx` of the runtime
graph approximates that of the specification graph within
`backpropBounds g epsIn xR epsSeed seedR addBound`, for every gradient entry.
:::

:::proof "compositional_reverse_approximation"
Reverse graph induction reuses {uses "compositional_forward_approximation"}[forward composition]
and threads the local VJP bounds through the accumulated cotangent context.

Accumulation enters as the hypothesis `addSound`: when two paths reach one variable, their
cotangents are added, and for a rounding model that addition has its own error. For exact reals
`addSound` is elementary. The theorem compares two VJP computations; identifying the
specification VJP with the derivative of the forward map is a separate theorem.
:::

:::definition "nf_positive_division_bound" (parent := "runtime_error_bounds") (lean := "TorchLean.NF.divPosErrorBound")
`divPosErrorBound η epsx epsy xhat yhat` is an upper bound for a rounded division's forward error
(`xhat` and `yhat` are the approximate operands interpreted as reals). The exact denominator is at
least `η`, and the approximate denominator is within $`\mathtt{epsy} < \eta` of it. The bound is the
sum of three terms: the numerator error divided by the effective margin $`\eta - \mathtt{epsy}`, the
denominator error times $`|\mathtt{xhat}| + \mathtt{epsx}` divided by the squared margin, and half
an ULP of the quotient $`\mathtt{xhat} / \mathtt{yhat}` under {uses "generic_grid_rounding"}[grid
rounding]. `NF.approx_div_of_denominatorError_lt_lowerBound` proves the bound, and the sigmoid,
softmax and attention bounds are built on it.
:::

:::theorem "nf_sigmoid_bound_regression" (parent := "runtime_error_bounds") (lean := "TorchLean.NF.reciprocalSigmoidBoundScalar_le_one")
`NF.reciprocalSigmoidBoundScalar_le_one`: for $`0 \le \mathit{eps}`, if the half ULP `oneEps` at `1`
is at most `1/16`, the error of the rounded denominator $`1+\exp(-x)` is at most `1/16`, and the ULP
at the quotient of the rounded `1` by the rounded denominator is at most `1/2`, then the error
budget for the sequence $`1/(1+\exp(-x))`, derived from
{uses "nf_positive_division_bound"}[the positive-division bound], is at most `1`. The theorem keeps
the budget from becoming vacuous under a change of its definition.

On positive inputs the public sigmoid evaluates this sequence, and otherwise
$`\exp(x)/(1+\exp(x))`. Its theorem `NF.approx_sigmoid` selects the error budget of the branch
that was evaluated. The two branches agree as real functions, so the exact and rounded inputs may
fall on opposite sides of zero, but their budgets follow different rounded operation sequences
(the nonpositive branch also rounds the numerator exponential).
:::

:::proof "nf_sigmoid_bound_regression"
Each of the three terms of {uses "nf_positive_division_bound"}[the division bound] is estimated
from the hypotheses, and the estimates are summed.
:::

:::definition "numerical_optimizer_contract" (parent := "runtime_error_bounds") (lean := "TorchLean.optim.Contract")
`optim.Contract R toSpec` packages exact and runtime optimizer states, their approximation relation
`stateApprox`, the domain conditions `assumptionsHold` of one step, the exact and runtime updates,
the error propagation `nextError`, and the field `update_sound`: if the state, parameters and
gradients are within their bounds and the step's assumptions hold, the updated state and parameters
are within the bounds that `nextError` computes.
:::

:::theorem "end_to_end_runtime_error_bounds" (parent := "runtime_error_bounds") (lean := "TorchLean.NF.update_approx_graphData")
`NF.update_approx_graphData`: fix an already constructed typed reverse graph in an `NF` rounding
model, an index `i` of its differentiable inputs and a
{uses "numerical_optimizer_contract"}[numerical optimizer contract]. Given the hypotheses of
{uses "compositional_reverse_approximation"}[the reverse approximation theorem] (input and seed
bounds, forward and reverse premises, with the context-addition bound `ctxAddBound`), parameter
tensors within `paramsError`, optimizer states related by `stateApprox`, and the contract's step
assumptions at the resulting gradient bound, the runtime update of the parameters and the state is
within the contract's `nextError` bounds of the exact update.
:::

:::proof "end_to_end_runtime_error_bounds"
From {uses "compositional_reverse_approximation"}[reverse composition] the proof obtains the bound
on gradient `i`, then applies the field `update_sound` of
{uses "numerical_optimizer_contract"}[the supplied optimizer contract].

The updated parameter tensors are arguments separate from the graph context, and the theorem
doesn't require them to equal context entry `i`. A caller who claims an update at the
differentiated parameter proves that identification, and a model with several parameter tensors
applies the theorem once per index.
:::

:::theorem "online_softmax_real_value" (parent := "runtime_error_bounds") (lean := "TorchLean.Tensor.scaledDotProductAttention_online_eq")
`Tensor.scaledDotProductAttention_online_eq`: over the reals, for every leading shape, block
partition, Boolean mask, scale and optional multiplier, attention computed with the online schedule
of FlashAttention (one pass over blocks of keys with a running maximum and a rescaled normalizer)
equals attention computed with the two-pass schedule. `Tensor.softmax_online_eq` states the same for
softmax at every axis and rank.
:::

:::proof "online_softmax_real_value"
After any prefix of blocks with running maximum $`M`, the state holds the normalizer and the
weighted sum shifted by $`M`, so the rescalings cancel and the quotient is the softmax average.
:::

:::theorem "online_softmax_rounding" (parent := "runtime_error_bounds") (lean := "TorchLean.Softmax.Online.onlineAverage_error")
`Softmax.Online.onlineAverage_error` bounds the online softmax average of one query in every IEEE
format, with gradual underflow. The hypotheses: the keys are partitioned into $`T` blocks of at most
$`B` keys; scores and values are finite, with scores bounded by $`K` where
$`2K \le \mathtt{maxFinite}` and values bounded by $`V`; the starting maximum is finite and bounded
by $`K`; the weight rounding `round` has relative error `uL` and absolute error `ηL` on $`[0,1]`;
and range conditions keep the normalizer and weighted sum below `maxFinite`, with $`E_l < S`. Then
the computed average is finite and

$$`\left|\widehat{\mathrm{avg}} - \frac{O}{S}\right|
  \le (1+u)\,\frac{E_o + |O/S|\,E_l}{S - E_l} + u\left|\frac{O}{S}\right| + \eta,`

where $`O/S` is the exact softmax average. In $`E_l`, a key with score $`s` receives the relative
allowance $`\exp(u(M-s)+u(B+3T-1))-1` for the final maximum $`M`; $`E_o` uses $`B+3T` units and
`uL`, and both add underflow residuals.
:::

:::proof "online_softmax_rounding"
An invariant over the keys seen so far carries one aggregate error inequality through the fold.
The roundings of the shifts against the running maximum add up to $`u(M-s)`, because the maximum
only grows.
:::

:::theorem "transformer_block_rounding" (parent := "runtime_error_bounds") (lean := "TorchLean.Roundoff.TransformerBlock.Arithmetic.sqrt_sum_sq_block_sub_le")
`Roundoff.TransformerBlock.Arithmetic.sqrt_sum_sq_block_sub_le`: let `A` be an arithmetic whose
scalar operations, products, stores, sums, exponential and activation satisfy the mixed
relative/absolute error contract `A.Contract act`. For a pre-normalization transformer block with
layer-norm constant $`\varepsilon > 0` and attention scale $`\tau \ge 0`, in which each token takes
its keys along a list without repeats, given bounds on the norms of the exact stages,
`LinearBound`s on the weights, and one inequality per stage relating its error to the errors of the
stages before it, every token of the block evaluated in `A` is within Euclidean distance `ey` of the
exact block.

`TorchLeanExamples.Models.Sequence.GPT2BlockBound.sqrt_sum_sq_block_sub_le` instantiates it for a
GPT-2-small block (width 768, 12 heads of width 64, hidden width 3072, at most 1024 keys per token)
in any format whose unit roundoff and underflow allowance are at most those of binary32, with
unrounded stores: under stated bounds on the exact stages and weights, each token is within `0.589`
of the exact block.
:::

:::proof "transformer_block_rounding"
Each stage lemma bounds that stage's error from the errors of the stages before it. Layer
normalization and softmax are Lipschitz in the needed norms, with constants
$`2G/\sqrt{\operatorname{var}(x)+\varepsilon}` for layer normalization and $`2\tanh(t/2)` in
$`\ell^1` for softmax scores that move by at most $`t`.
:::

:::definition "checked_numerical_certificate" (parent := "runtime_error_bounds") (lean := "TorchLean.NumericalCertificate.Checked")
A checked numerical certificate retains the backend profile, the graph and the submitted artifact
together with the canonical source ranges, node-range trace and accepted kernel plan, the equations
that reconstruct each of them from the profile, the graph and the artifact's source assumptions, and
proofs that the artifact names the profile and that the recomputed trace and audit match it.

Checking establishes that the submitted data is consistent with the range transfers. That each
interval encloses the real value of its node is a separate statement, which needs the real
denotation of the operations.
:::

:::definition "proved_real_enclosure_trace" (parent := "runtime_error_bounds") (lean := "TorchLean.NumericalCertificate.RealEnclosure")
For one {uses "checked_numerical_certificate"}[checked certificate],
`NumericalCertificate.RealEnclosure` stores a real payload and input, the complete
{uses "ir_denotation"}[IR execution trace], and a proof that each real node value lies in its
checked interval.
:::

:::theorem "checked_numerical_execution" (parent := "runtime_error_bounds") (lean := "TorchLean.NumericalCertificate.CheckedExecution.errorTrace")
`NumericalCertificate.CheckedExecution.errorTrace`: a checked execution in the format (range-checked
values with their payload, inputs and run equation) and a {uses "proved_real_enclosure_trace"}[real
enclosure] of the same {uses "checked_numerical_certificate"}[certificate] give an `ErrorTrace` over
the whole graph: at each node, the distance between the two values is at most the width of the
node's checked interval. The bound holds whatever the payloads and inputs of the two runs are, and
it records nothing about which native kernels ran.
:::

:::proof "checked_numerical_execution"
Node by node, the range check of the execution and
{uses "proved_real_enclosure_trace"}[the real enclosure] put both values between the same
endpoints, so their distance is at most the interval width.

The statement is pointwise in the two supplied executions. A statement for every input in a
region needs enclosure and execution evidence quantified over that region.
:::

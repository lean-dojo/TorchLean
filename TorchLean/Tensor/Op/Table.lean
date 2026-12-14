/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.Tensor.Op.Capability
public import TorchLean.Tensor.Op.Rule
public import TorchLean.Tensor.Elementwise
public import TorchLean.Tensor.Random
public import TorchLean.Tensor.Arithmetic
public import TorchLean.Tensor.Word
public import TorchLean.Tensor.Cumulative
public import TorchLean.Tensor.Scatter
public import TorchLean.Tensor.Sort
public import TorchLean.Tensor.Layers.Attention
public import TorchLean.Tensor.Layers.Attention.Order
public import TorchLean.Tensor.Layers.Linear
public import TorchLean.Tensor.Layers.RealFFT
public import TorchLean.Tensor.Layers.StateSpace
public import TorchLean.Tensor.Layers.MoE
public import TorchLean.Tensor.Layers.Loss
public import TorchLean.Tensor.Layers.Loss.Axis
public import TorchLean.Tensor.Layers.Activation
public import TorchLean.Tensor.Layers.Dropout
public import TorchLean.Tensor.Layers.Embedding
public import TorchLean.Tensor.Layers.Normalization.LayerNorm
public import TorchLean.Tensor.Layers.Normalization.BatchNorm
public import TorchLean.Tensor.Layers.Normalization
public import TorchLean.Tensor.Window
public import TorchLean.Tensor.Contract
public import TorchLean.Tensor.Movement
public import TorchLean.Tensor.Reduce
public import TorchLean.Tensor.Reduce.Order
public import TorchLean.Tensor.Op.Pointwise

/-!
# Registered operators

`TorchLean.Op ins outs` names a registered operator together with its attributes, indexed by its
input and output ports, one constructor per operator. The table holds the elementwise operators and
activations, `detach` (a detached input), `straightThrough` (a value input whose cotangent passes
to another), the comparisons and predicates (Boolean outputs, frozen
inputs), `select` (a Boolean input) and the cumulative operators. `sort`, `topk`, `cummax`,
`cummin`, `argmax` and `argmin` have index outputs, and `gather` (over any axes, with batch
dimensions) and `scatter` take an index-tuple input. The data movements are `broadcastedIota`,
`reshape`, `permute`, `broadcast`, `flip`, `slice`, `indexAt` (one index of an axis, the axis
removed) and `cat` (any number of inputs). `matmul` and `scaledMatmul` broadcast their batch
prefixes. The layer operators are `linear` (over leading axes), `conv`, `convTranspose`, `pool`,
`smoothMaxPool`, `layerNorm` (over trailing axes, folded into the columns of the matrix rule, the
leading axes into its rows) and the batch normalizations along any axis, `batchNorm` with batch
statistics and `batchNormRunning` with frozen running statistics. The table also holds the losses,
`dropout` with a uniform input, `scaledDotProductAttention`, `attentionFromScores` (its weighted
stage after the score product) and the fused `multiheadAttention` (over any leading axes). The
reductions are `reduce` (a sum, product, maximum or minimum over any axes) and `mean`, and
`maskedSoftmax` is the softmax of the entries a Boolean mask input allows. `topkMask` and
`bernoulli` are masks of the scalar with no gradient, `rfft` and `irfft` are real Fourier transforms
along any axis, and `selectiveScan` is a diagonal scan along any axis. `rand` and `randn` are keyed.
`custom` has no table rule; its checked node program supplies node-local semantics. Operators
whose per-frontend definitions differ in their numerical policy are separate constructors, named for
the policy (`maximum` and `fmax`). An attribute of a constructor may fix its ports, as the
exponent's role does those of `pow` and the input's kind those of `crossEntropy`, which reads
logits or clamped probabilities. Scalar attributes and captured operands are frozen inputs.

The logical operators `logicalAnd`, `logicalOr` and `logicalXor` take and return Boolean tensors,
`cast` converts Boolean or index entries to scalars, `pad` pads with a scalar input along every
axis, and `contract` adds products over any paired axes, with batch pairs. The bitwise operators,
the shifts, `populationCount`, `countLeadingZeros` and `mulhi` take and return integer words,
computed with `BitVec`'s operators and the functions of `Word`. `bitcast` reinterprets each entry's
bit representation as another type of the same width. `cbrt` and `nextafter` use the scalar's
`Cbrt` and `NextAfter` instances, `special` its `SpecialFunctions`, `frexp` its `Frexp`, returning
the exponents as `int32` words, `fma` its `FMA`, and `complexUnary` and `complexPow` its
`ComplexFunctions` on complex tensors stored as pairs of parts (`Tensor.ofPairs`). `encodeIndex`
and `decodeIndex` convert index tuples to and from integer words in the IR's layout
(`Port.irShape`). Encoding fails at a component the integer type
cannot hold and decoding at a component outside its bound. `decodeIndex` carries the proof that its
output has a value (every bound positive, or no entry).

`Op.check` checks the attributes a type does not (a pooling window, distinct reduction axes). A
recorder runs it before reading any input, and the wire decoder does not.

The element argument of `reshape`, `permute`, `broadcast`, `flip`, `slice`, `pad`, `cat`, `gather`,
`scatter`, `select` and `sort` (`Op.Element`: a numeric element or Booleans) and of the arithmetic
operators and comparisons (`Op.NumericElement`, which has no Booleans) defaults to `.scalar`, the
model's scalar, whose ports take the role (`Port.Role`) the operator gives. At `.bool` or
`.integer signed width` the operator moves Booleans or integer words as it moves scalars, or
computes PyTorch's integer meaning with `BitVec` and `Word` (wrapping `+`, `-`, `*` and negation,
the order of the type), without gradients. An integer division or remainder fails its value check at
a zero divisor, an integer true division (`div .none`) has no rule, a Boolean scatter only replaces,
and a Boolean sort puts `false` before `true`.

Elementwise operators take equal shapes and leave broadcasting to the separate operator `broadcast`.

The reductions `reduce` and `mean`, the contractions `contract`, `matmul` and `scaledMatmul`,
`pool`, the scans `cumsum` and `cumprod` and the running selections `cummax` and `cummin` take a
`Tensor.ReduceOrder` last, the left fold by default. The forward of the rule is the operator's
`Tensor` function at that order (`Tensor.reduce`, ...), which takes the order last too. At every
order the pullbacks are those of the left fold, and so are the tangents of the nonlinear ones and of
`scaledMatmul`, whose tangent evaluates both product-rule terms in one contraction. `Op.check`
rejects an order that does not cover a count it reduces (`Tensor.ReduceOrder.Covers`).

`Op.rule?` in `TorchLean.Tensor.Op.Table.Rule` gives each operator its rule. The equation lemmas of
its arms are in one module per operator family: `TorchLean.Tensor.Op.Table.Elementwise`,
`TorchLean.Tensor.Op.Table.Compare`, `TorchLean.Tensor.Op.Table.Word`,
`TorchLean.Tensor.Op.Table.Reduce`, `TorchLean.Tensor.Op.Table.Movement`,
`TorchLean.Tensor.Op.Table.Linear`, `TorchLean.Tensor.Op.Table.Conv`,
`TorchLean.Tensor.Op.Table.Normalization`, `TorchLean.Tensor.Op.Table.Attention`,
`TorchLean.Tensor.Op.Table.Loss` and `TorchLean.Tensor.Op.Table.Random`.

Each arm of `Op.rule?` pairs the operator's `Tensor` function with its pullback and tangent. Scalar
functions such as `Activation.reluDeriv` and `Context.sign` fix the value at a kink or a NaN. The
notes on the activations, `abs`, `clamp`, `cumsum`, `mseLoss` and `scatter` compare those choices
with PyTorch 2.8.0's rules in `tools/autograd/derivatives.yaml` and
`torch/csrc/autograd/FunctionsManual.cpp`, and its CPU results in binary64. Over ℝ, the certificates
under `TorchLean/NN/Op/Pointwise/` and in `TorchLean.NN.Op.Softmax` prove that the pullbacks of
those activations, `abs` and `clamp` are the adjoints of their derivatives
(`Op.softplus_backward_eq_adjoint`, `Op.relu_backward_eq_adjoint` away from zero,
`Op.softmax_backward_eq_adjoint`), except at the kinks that `TorchLean.NN.Op.Pointwise.Basic` lists.
`scatter`'s torch test is named in its docstring. The certificates in `TorchLean.NN.Op.Reduce` and
`TorchLean.NN.Op.Loss` also prove the pullbacks of `cumsum` and `mseLoss` over the reals.
-/

@[expose] public section

open FloatLib.Numerics (MathFunctions)
open TorchLean.Shape (size size_nil)

namespace TorchLean

open TorchLean.Tensor

/-- What `Op.cast` converts to the scalar: Booleans, or indices below `bound`. -/
inductive Op.CastSource where
  /-- Booleans: `true` is `1` and `false` is `0`. -/
  | bool
  /-- Indices below `bound`, each as its natural number. -/
  | index (bound : Nat)
  /-- Words of an integer type of `width` bits, signed when `signed`, each as its value
  (`Word.toInteger`). -/
  | integer (signed : Bool) (width : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- The input port of `Op.cast` from `source` at the shape `s`. -/
abbrev Op.CastSource.port : Op.CastSource → Shape → Port
  | .bool, s => .bool s
  | .index bound, s => .index [bound] s
  | .integer signed width, s => .integer signed width s

/-- What `Op.bitcast` reads or writes: the scalar's interchange word, or an integer word. -/
inductive Op.BitcastSide where
  /-- The scalar's word, through its `Bits`. -/
  | scalar
  /-- A word of an integer type, two's complement when `signed`. -/
  | integer (signed : Bool)
  deriving DecidableEq, Repr, Inhabited

/-- The input port of `Op.bitcast` from `word` at `width` bits and the shape `s`: a frozen scalar,
as the input receives no gradient, or an integer. -/
abbrev Op.BitcastSide.inputPort : Op.BitcastSide → Nat → Shape → Port
  | .scalar, _, s => .frozen s
  | .integer signed, width, s => .integer signed width s

/-- The output port of `Op.bitcast` to `word` at `width` bits and the shape `s`. -/
abbrev Op.BitcastSide.outputPort : Op.BitcastSide → Nat → Shape → Port
  | .scalar, _, s => .value s
  | .integer signed, width, s => .integer signed width s

/-- The element type of an arithmetic operator or a comparison: the model's scalar, or words of
`width` bits of an integer type, two's complement when `signed`. -/
inductive Op.NumericElement where
  /-- The model's scalar, at the port's role. -/
  | scalar
  /-- Words of `width` bits of an integer type, two's complement when `signed`. -/
  | integer (signed : Bool) (width : Nat)
  deriving DecidableEq, Hashable, Repr, Inhabited

/-- The element type of the data ports of a generalized operator (the movements, `select`, `gather`,
`scatter`, `pad` and `sort`): a numeric element, or Booleans, on which there is no arithmetic. -/
inductive Op.Element where
  /-- The model's scalar or an integer type. -/
  | numeric (e : Op.NumericElement)
  /-- Booleans. -/
  | bool
  deriving DecidableEq, Hashable, Repr, Inhabited

/-- The model's scalar, at the port's role. -/
@[match_pattern] abbrev Op.Element.scalar : Op.Element := .numeric .scalar

/-- Words of `width` bits of an integer type, two's complement when `signed`. -/
@[match_pattern] abbrev Op.Element.integer (signed : Bool) (width : Nat) : Op.Element :=
  .numeric (.integer signed width)

/-- The element of a numeric element. -/
abbrev Op.NumericElement.toElement : Op.NumericElement → Op.Element := .numeric

/-- The numeric element of an element, and `none` at Booleans. -/
def Op.Element.numeric? : Op.Element → Option Op.NumericElement
  | .numeric e => some e
  | .bool => none

/-- The port of an operand of numeric element `e` at the shape `s`: the scalar at the port's
`role`, or the native integer port, which has no gradient. -/
abbrev Op.NumericElement.port (role : Port.Role) : Op.NumericElement → Shape → Port
  | .scalar, s => ⟨.scalar role, s⟩
  | .integer signed width, s => .integer signed width s

/-- The port of an operand of element `e` at the shape `s`: the port of a numeric element at
`role`, or the native Boolean port, which has no gradient. -/
abbrev Op.Element.port (role : Port.Role) : Op.Element → Shape → Port
  | .numeric e, s => e.port role s
  | .bool, s => .bool s

/-- Whether an attention operator takes a mask of allowed score entries: none, or one at a Boolean
input port after its other inputs (`Op.maskPorts`). It is a role attribute, as `Op.PowExponent` is:
the input ports depend on it. -/
inductive Op.Masking where
  /-- No mask: every score entry is allowed. -/
  | unmasked
  /-- A mask at a Boolean input: a mask recorded on a tape reaches the operator at its node, and a
  fixed mask is constant data at the port. -/
  | masked
  deriving DecidableEq, Repr, Inhabited

/-- `.masked` when there is a mask, `.unmasked` otherwise. -/
abbrev Op.Masking.of {β : Type} : Option β → Op.Masking
  | some _ => .masked
  | none => .unmasked

/-- The input ports of the mask of shape `s` that `masking` takes: one Boolean port when it is
`.masked`, none otherwise. -/
abbrev Op.maskPorts : Op.Masking → Shape → List Port
  | .masked, s => [.bool s]
  | .unmasked, _ => []

/-- Whether attention after its scores (`Op.attentionFromScores`) takes a multiplier of its
probabilities: one at a value input port after the value (`Op.weightPorts`), or none, the
multiplier one. It is a role attribute, as `Op.Masking` is: the input ports depend on it. -/
inductive Op.Weighting where
  /-- A multiplier at a value input, which receives a gradient. -/
  | weighted
  /-- No multiplier: the probabilities times one, which are the probabilities. -/
  | unweighted
  deriving DecidableEq, Repr, Inhabited

/-- The input ports `rest` after a multiplier of shape `s` when `weighting` is `.weighted`, and
`rest` alone otherwise. -/
abbrev Op.weightPorts : Op.Weighting → Shape → List Port → List Port
  | .weighted, s, rest => .value s :: rest
  | .unweighted, _, rest => rest

/-- The role of the exponent of `Op.pow`: frozen, without a gradient, or live, a value input that
receives the pullback of the power in the exponent. -/
inductive Op.PowExponent where
  /-- An exponent read without a gradient: an attribute, or a value the power does not
  differentiate in. -/
  | frozen
  /-- An exponent that receives a gradient, as the exponent of `torch.pow` on two tensors does. -/
  | live
  deriving DecidableEq, Repr, Inhabited

/-- The role of the exponent's port at the scalar: `.frozen`, or `.value` for a live exponent. -/
abbrev Op.PowExponent.role : Op.PowExponent → Port.Role
  | .frozen => .frozen
  | .live => .value

/-- The tail of `Op.softplus`: smooth at every input, or linear above a threshold, as
`torch.nn.functional.softplus` is. -/
inductive Op.SoftplusTail where
  /-- No threshold: `log (1 + exp (x * beta)) / beta` at every input. -/
  | smooth
  /-- A frozen scalar threshold: `x` where `x * beta` is above it. -/
  | linear
  deriving DecidableEq, Repr, Inhabited

/-- The ports of `Op.softplus` after its input and `beta`: none at the smooth tail, the frozen
scalar threshold at the linear one. -/
abbrev Op.SoftplusTail.ports : Op.SoftplusTail → List Port
  | .smooth => []
  | .linear => [.frozen []]

/-- The bounds of `Op.clamp`: a lower bound, an upper bound, or both. -/
inductive Op.ClampBounds where
  /-- A lower bound only: the IEEE `maximum` of the input and the bound (`torch.clamp_min`). -/
  | below
  /-- An upper bound only: the IEEE `minimum` of the input and the bound (`torch.clamp_max`). -/
  | above
  /-- Both bounds: `minimum (maximum x lo) hi` (`Context.clamp`). -/
  | both
  deriving DecidableEq, Repr, Inhabited

/-- How `Op.clamp` takes its bounds: as frozen scalars, or as tensors of the input's shape that
receive gradients (a broadcast bound is broadcast to that shape first). -/
inductive Op.ClampBound where
  /-- Frozen scalars, without gradients. -/
  | frozen
  /-- Values of the input's shape. -/
  | tensor
  deriving DecidableEq, Repr, Inhabited

/-- The port of a bound of `Op.clamp` on an input of shape `s`. -/
abbrev Op.ClampBound.port (s : Shape) : Op.ClampBound → Port
  | .frozen => .frozen []
  | .tensor => .value s

/-- The ports of the bounds of `Op.clamp`, each at `port`: one for a lower or an upper bound, two
(lower, then upper) for both. -/
abbrev Op.ClampBounds.ports (port : Port) : Op.ClampBounds → List Port
  | .below => [port]
  | .above => [port]
  | .both => [port, port]

/-- What `Op.crossEntropy` reads along the class axis, which fixes its inputs: logits against a
live target, or probabilities against a live target with a frozen scalar clamp epsilon. -/
inductive Op.CrossEntropyInput where
  /-- Logits, normalized by log-softmax (`Loss.CrossEntropy.InputKind.logits`). -/
  | logits
  /-- Probabilities, clamped by the third input (`Loss.CrossEntropy.InputKind.probabilities`). -/
  | probabilities
  deriving DecidableEq, Repr, Inhabited

/-- The input ports of `Op.crossEntropy` at the shape `s`: the logits and their target, or the
probabilities, their target and the frozen scalar epsilon. -/
abbrev Op.CrossEntropyInput.ports : Op.CrossEntropyInput → Shape → List Port
  | .logits, s => [.value s, .value s]
  | .probabilities, s => [.value s, .value s, .frozen []]

/-- The operators of the table, indexed by their input and output ports. -/
inductive Op : List Port → List Port → Type where
  /-- Elementwise ReLU, `max x 0`. At `-0` we return `+0`, where `torch.relu` keeps `-0`. The
  pullback takes torch's subgradient `0` at the kink. At a NaN our slope `Activation.reluDeriv` is
  `0` and we send `0 * g`, where torch's `threshold_backward` passes `g` through. To match the
  `+0`, `TorchLean.PyTorch.emit` writes `torch.relu(x) + 0.0`, and
  `TorchLeanTest.Interop.IRPyTorch` compares its bit representation with ours at `±0`, `±1`, `±∞`
  and a NaN. -/
  | relu {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise logistic sigmoid. -/
  | sigmoid {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise hyperbolic tangent. -/
  | tanh {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise exponential. -/
  | exp {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise absolute value, with subgradient zero at the origin. The pullback is
  `Tensor.sign x * g`, and `Context.sign` keeps a zero's sign and a NaN, so seed `1` sends `-0` at
  `x = -0` and a NaN at a NaN, where torch's `grad * self.sgn()` sends `+0` at both. -/
  | abs {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise square root under `policy`: at `.unclamped` the scalar's square root, IEEE 754
  `squareRoot` in an IEEE format, and at `.clampNegative` the root of `max x 0`. The unclamped root
  is `-0` at `-0` and a NaN below zero; the clamped root is a NaN at a NaN `x`. At `.unclamped` the
  pullback is `g / (2 |y|)` at the root `y`, so `+∞ · g` at `±0`. At `.clampNegative` it is
  `g / (2 y)` where `x > 0` and `0 * g` where `x > 0` is false, which at a NaN `x` is a zero with
  the sign of a finite `g` and a NaN at an infinite or NaN `g`. -/
  | sqrt {s : Shape} (policy : Tensor.SqrtPolicy) : Op [.value s] [.value s]
  /-- Elementwise sine. -/
  | sin {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise cosine. -/
  | cos {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise negation. -/
  | neg {s : Shape} (e : Op.NumericElement := .scalar) : Op [e.port .value s] [e.port .value s]
  /-- Elementwise addition. -/
  | add {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Elementwise multiplication. -/
  | mul {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Elementwise IEEE 754-2019 `maximum`: a NaN where either operand is one, and `+0` above `-0`.
  The larger operand receives `g` and gives the tangent, and the other receives `+0` at every `g`.
  Where they are equal (`+0` and `-0` included) each receives half of `g` and the tangent is the
  average of theirs, by convention also where one is a NaN (`torch.maximum` gives `g` to both
  there). `maximum x x` receives `g` once, by the alias rule, which is enabled where
  `Numeric.QuotientArithmetic` is supported. -/
  | maximum {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Elementwise natural logarithm, with pullback `g / x`. An IEEE format gives `log 0 = -∞` and
  a NaN below zero, while over ℝ it is `Real.log`, with `log 0 = 0` and `log x = log |x|`
  (`Real.log_zero`, `Real.log_abs`). -/
  | log {s : Shape} : Op [.value s] [.value s]
  /-- `Tensor.detach`: the input, with the differentiation metadata of a scalar that carries any
  cleared (`Algebraic.detach?`). The input is detached, so it receives no gradient, and the
  tangent is zero. -/
  | detach {s : Shape} : Op [.detached s] [.value s]
  /-- The straight-through boundary of a VQ-VAE (van den Oord et al. 2017, Section 3.2): the value
  is `Tensor.straightThrough encoded selected`, which is `selected` bit for bit at a scalar without
  differentiation metadata, the pullback sends the cotangent to `encoded` and none to the detached
  `selected`, and the tangent is `encoded`'s. The rule is a surrogate, not a derivative of the
  selection, and says so (`Op.Rule.surrogate`). -/
  | straightThrough {s : Shape} : Op [.value s, .detached s] [.value s]
  /-- Elementwise softplus at the frozen scalar `beta` (`Activation.softplusWith`): over ℝ
  `softplus (x * beta) / beta`, and at the `.linear` tail `x` where `x * beta` is above the frozen
  scalar threshold. At the linear tail this is `torch.nn.functional.softplus(x, beta, threshold)`
  (PyTorch 2.13 docs, `threshold = 20` by default), and at the smooth tail its formula without a
  threshold.

  The two tails and torch differ in floating point. At `beta = 1` and `x = 21` the smooth tail
  returns `21.000000000758256` with slope `0.9999999992417439` in binary64, where the linear tail at
  threshold `20` and torch return `21` with slope `1`. Torch computes
  `log1p (exp (x * beta)) / beta` below the threshold, and `Activation.softplusWith` computes
  `x + log1p (exp (-y)) / beta` at a positive `y = x * beta`, so in binary32 at `beta = 1` and
  threshold `100`, `95` gives `95` where torch's `exp` overflows to `∞`, and in binary64 at
  `beta = 2` the input `2 ^ 1023` gives itself where `y` overflows.

  The pullback is `sigmoid (x * beta) * g`, and `1 * g` above the threshold. At `beta = 0` it is
  `0 * g` below the threshold, the slope of the real forward, which is the constant `0`, where
  torch's slope is `1 / 2`. Over ℝ the pullback is the adjoint of the derivative at the smooth
  tail, and at the linear tail where `beta = 0` or `x * beta` is not the threshold
  (`Op.softplus_backward_eq_adjoint`, `Op.softplus_linear_backward_eq_adjoint`). -/
  | softplus {s : Shape} (tail : Op.SoftplusTail := .smooth) :
      Op (.value s :: .frozen [] :: tail.ports) [.value s]
  /-- Elementwise SiLU, `x * sigmoid x`. It's the Sigmoid Linear Unit of Hendrycks and Gimpel (2016,
  arXiv:1606.08415, Section 2) and of `torch.nn.functional.silu` (PyTorch 2.13 docs), except at
  `±∞`, where we return the limits and torch gives a NaN at `-∞` and NaN slopes at both.
  `TorchLean.PyTorch.emit` selects the limits with `torch.where`, and
  `TorchLeanTest.Interop.IRPyTorch` checks the emitted values and slopes at both infinities. -/
  | silu {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise square `x * x` (`Algebraic.square`). The pullback and the tangent are `2 x g`,
  rounded once at finite `x` and `g` in an IEEE format (`Tensor.squareBackward`), and the forward
  at dual numbers carries that tangent (`Op.dualTangent_square`). -/
  | square {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise reciprocal. -/
  | reciprocal {s : Shape} : Op [.value s] [.value s]
  /-- Elementwise subtraction. -/
  | sub {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Elementwise division, with the quotient rounded as `torch.div`'s `rounding_mode`: true
  division at `.none`, flooring division (`Tensor.floorDivide`) at `.floor`, and at `.trunc` the
  flooring division of `|a|` by `|b|` with the sign of `a / b` (`trunc (a / b)` over the reals,
  `Tensor.copysign_floorDivide_abs_real`). In a binary format `.trunc` gives a NaN where `a / b` is
  one, `a / b` where that is infinite, and a zero with the sign of `a / b` where `|a| < |b|`, as in
  PyTorch, and `9` at `(1, 0.1)`, where PyTorch truncates the rounded quotient to `10`. -/
  | div {s : Shape} (roundingMode : DivRounding) (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Elementwise IEEE 754-2019 `minimum`: a NaN where either operand is one, and `-0` below `+0`.
  The smaller operand receives `g` and gives the tangent, and the other receives `+0` at every `g`.
  Where they are equal (`+0` and `-0` included) each receives half of `g` and the tangent is the
  average of theirs, by convention also where one is a NaN (`torch.minimum` gives `g` to both
  there). `minimum x x` receives `g` once, by the alias rule, which is enabled where
  `Numeric.QuotientArithmetic` is supported. -/
  | minimum {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- Cumulative sum along `dim`, each prefix added in the order `order` (`Tensor.cumsum`). The
  pullback is torch's `cumsum_backward`, the cumulative sum of `g` from the last index down
  (`Tensor.cumsumBackward`), computed as for the left fold at every order: `cumsum [1, 2, 3]` with
  upstream `[0.5, -1, 2]` sends `[1.5, 1, 2]`. The tangent is the cumulative sum of the tangent in
  the order `order`, torch's linear forward rule. -/
  | cumsum {s : Shape} (dim : Fin s.rank) (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value s]
  /-- `log (softplus x + ε)`, with `ε` a frozen scalar input. -/
  | safeLogSoftplus {s : Shape} : Op [.value s, .frozen []] [.value s]
  /-- Clamp to `bounds`, a lower bound, an upper bound or both (lower, then upper), each a frozen
  scalar or, at `bound = .tensor`, a value of the input's shape. The value is `Context.clamp`, that
  is `minimum (maximum x lo) hi` with the IEEE `maximum` and `minimum`, or one of the two, the
  formula `torch.clamp` documents. So a NaN input or bound gives a NaN, `lo > hi` gives `hi`, and
  `x = -0` against a lower bound `+0` gives `+0`, where eager PyTorch keeps `-0` for a scalar
  bound.

  The pullback sends `mask * g` to the input, with the mask of `ties` (`Tensor.clampDerivative`,
  `clampBelowDerivative`, `clampAboveDerivative`). At `.interior` the mask is one strictly between
  the bounds and at `.closed` on the closed interval; it is zero at a NaN input. At `.split` it is
  zero where `x < lo` or `x > hi` holds, one half at an ordinary tie, and one elsewhere: inside the
  bounds, at `x = lo = hi` and at a NaN operand unless `x < lo` or `x > hi` holds. So
  at `x = lo < hi` with seed `1` the input receives `1` at `.closed`, `0` at `.interior` and `1/2`
  at `.split`. Which rule a framework's clamp follows depends on the framework, the operator and
  the PyTorch version (`Tensor.ClampTies`): `hardtanh_backward` is `.interior` (at a NaN input
  `.interior` gives `0`, PyTorch's value since 2.16; up to 2.15 its CPU kernel gives the seed in
  the scalar loop and `0` in the vectorized one), `torch.clamp` at
  number bounds is `.closed` up to PyTorch 2.13 and `.interior` since 2.14.0, and at tensor bounds
  `.closed` up to 2.13 (except at `x < lo = hi`, below) and `.split` since 2.14.0. At `.interior`
  and `.closed` tensor bounds receive the rest of the seed, by the chain rule through the two
  extrema with the same tie rule. With both bounds, the lower one receives it where `x ≤ lo < hi`
  at `.interior` and where `x < lo ≤ hi` at `.closed` (`clampLowerDerivative`), and the upper one
  where it wins the minimum (`clampUpperDerivative`), so where `lo > hi` the upper bound receives
  the seed. With one bound, that bound receives it where `x` lies strictly beyond it, and also at a
  tie at `.interior`. At `.split` the masks are PyTorch 2.14's comparison for comparison: a tied
  bound receives the other half, `x < lo = hi` gives the lower bound the seed, and at a NaN operand
  the input receives it unless `x < lo` or `x > hi` holds. With one bound the bound receives it at
  a NaN too. With two, no operand receives it at `x` beyond one bound with the other NaN (`(x, lo,
  hi) = (2, NaN, 1)`), and the upper bound receives it with the input at a NaN `x` with `lo > hi`.
  Over `ℝ` the input and the tensor bounds
  receive weights that
  sum to one (`Tensor.clampDerivative_add_lower_add_upper_real` and the one-bound forms), also at
  `lo = hi`, so translating all three by `t` moves the tangent by `t`; away from a NaN, the
  comparisons behind a binary format's masks order values as the reals do. At `.closed` the masks of
  the bounds are those of PyTorch 2.13's `clamp_backward_min_max` except at `x < lo = hi`, where
  PyTorch 2.13 gives neither bound the seed, and with a NaN `x` or `lo`, where 2.13's upper bound
  receives it if `hi < x` or `hi < lo`.

  The tangent is the sum of the masks times the tangents, so an infinite tangent of an operand
  whose mask is zero makes it a NaN: at `x = 1/2` between `lo = 0` and `hi = 1` the tangents `1`,
  `∞` and `0` give a NaN where the input's tangent is `1`. Likewise the seed `∞` sends a NaN to the
  lower bound there, where torch's `where` sends `0`. The forward is computed by
  `Tensor.clampSelect`, `clampBelowSelect` or `clampAboveSelect`, which test the masks' comparisons
  in their order, so dual-number execution carries the tangent of the operand whose mask is one,
  and at a tie of `.split` the IEEE clamp's own, which averages the tied tangents (no theorem
  states it). -/
  | clamp {s : Shape} (bounds : Op.ClampBounds := .both) (bound : Op.ClampBound := .frozen)
      (ties : Tensor.ClampTies := .interior) :
      Op (.value s :: bounds.ports (bound.port s)) [.value s]
  /-- Multiply by a frozen scalar input. -/
  | scale {s : Shape} : Op [.value s, .frozen []] [.value s]
  /-- ELU with the frozen scalars `alpha`, `scale` and `input_scale` of `torch.nn.functional.elu`
  and `aten.elu`: `x * scale` above 0 and `expm1 (x * input_scale) * (alpha * scale)` elsewhere,
  which gives SELU and CELU too. At the kink we take the left slope
  `alpha * scale * input_scale`, as torch's `elu_backward` does, so with `alpha = 0.5`, the
  scales `1` and seed `1` both send `0.5` at `x = 0`. -/
  | elu {s : Shape} : Op [.value s, .frozen [], .frozen [], .frozen []] [.value s]
  /-- Leaky ReLU with a frozen scalar negative slope. As in torch's `leaky_relu_backward`, the
  pullback takes the negative slope wherever `x > 0` fails, `x = 0` and a NaN included
  (`Activation.leakyReLUDeriv`). -/
  | leakyReLU {s : Shape} : Op [.value s, .frozen []] [.value s]
  /-- Softmax along `dim`. The Jacobian `diag y - y yᵀ` is symmetric, so one map is both the
  pullback and the forward-mode rule. `Tensor.softmaxBackward` recomputes `y` from the logits and
  centers `g` at a maximal logit first (`Softmax.pivot`), where torch's `_softmax_backward_data`
  reads the saved output. -/
  | softmax {s : Shape} (dim : Fin s.rank) : Op [.value s] [.value s]
  /-- Log-softmax along `dim`. The pullback and the tangent read the output `y`, as torch's
  `_log_softmax_backward_data` reads its saved result, and the prepared node computes `y` once for
  its value and its pullback. -/
  | logSoftmax {s : Shape} (dim : Fin s.rank) : Op [.value s] [.value s]
  /-- The affine map `W x + b` at every index of the leading shape `lead`, with the weight, bias
  and input as ports, in that order, with one rule at every leading shape (`Linear.batchForward`
  and its gradients). At `lead = []` it is the rule of one sample: the weight gradient is the outer
  product `g ⊗ x` and the bias gradient is `g`. At a leading shape of positive rank (possibly with
  zero extents) the weight and bias gradients sum over the flattened leading indices from zero, so
  an empty leading axis gives zero parameter gradients. -/
  | linear {lead : Shape} {inDim outDim : Nat} :
      Op [.value [outDim, inDim], .value [outDim], .value (lead ++ [inDim])]
        [.value (lead ++ [outDim])]
  /-- `matmul (softmax scores * multiplier) value` over the last two axes. The inputs are the
  scores, the value and, when `weighting` is `.weighted`, the multiplier (`Op.weightPorts`; with
  `.unweighted` the multiplier is one and the probabilities enter the product themselves), then,
  when `masking` is `.masked`, the mask of allowed score entries at a Boolean port
  (`Op.maskPorts`). -/
  | attentionFromScores {batch : Shape} {rows keys width : Nat}
      (masking : Op.Masking := .unmasked) (weighting : Op.Weighting := .weighted) :
      Op (.value (batch ++ [rows, keys]) :: .value (batch ++ [keys, width]) ::
        Op.weightPorts weighting (batch ++ [rows, keys]) (Op.maskPorts masking [rows, keys]))
        [.value (batch ++ [rows, width])]
  /-- Stable sort along `dim`: the sorted values and the index each came from. Booleans sort with
  `false` first and integer words by their values, signed or unsigned. -/
  | sort {s : Shape} (dim : Fin s.rank) (descending : Bool) (e : Op.Element := .scalar) :
      Op [e.port .value s] [e.port .value s, .index [s.extent dim] s]
  /-- The `k` largest, or smallest, entries along `dim` and their indices. -/
  | topk {s : Shape} (k : Nat) (dim : Fin s.rank) (h : k ≤ s.extent dim) (largest : Bool := true) :
      Op [.value s]
        [.value (s.slice [dim] [0] [k] [1]), .index [s.extent dim] (s.slice [dim] [0] [k] [1])]
  /-- Read `x` at the index tuples of the second input along the axes `dims`, and along each
  batch pair `(a, b)` of `batchDims` at the index tensor's coordinate along `b`. The result has the
  index tensor's axes followed by the other axes of `x`. The pullback adds each upstream entry into
  its source entry of `x`, in row-major order of the index tensor. -/
  | gather {s t : Shape} (dims : List (Fin s.rank)) (batchDims : List (Fin s.rank × Fin t.rank))
      (h : Shape.GatherValid s t dims batchDims) (e : Op.Element := .scalar) :
      Op [e.port .value s, .index (dims.map s.extent) t]
        [e.port .value (t ++ s.eraseAxes (dims ++ batchDims.map Prod.fst))]
  /-- `Random.uniform` from `key`: each entry is the exact `u / 2^32` of a 32-bit `u` rounded
  once into the scalar, in `[0, 1)` over ℝ (`TorchLean.Random.uniform_mem_Ico`) and in binary64,
  which holds it exactly. At a binary precision `p ≤ 31` rounding to nearest gives `1` for the
  `2^(31 - p)` largest `u`, with probability `2^-25` in binary32, `2^-12` in binary16 and `2^-9`
  in bfloat16. -/
  | rand {s : Shape} (key : UInt64) : Op [] [.value s]
  /-- Deterministic approximate standard-normal tensor from `key`, evaluated in the scalar's
  arithmetic (`Random.normal`). -/
  | randn {s : Shape} (key : UInt64) : Op [] [.value s]
  /-- `1` above zero, `-1` below, and the input at a zero or a NaN: a zero keeps its sign and a
  NaN stays a NaN, as `jax.lax.sign` computes it (`torch.sign` gives `0` at `-0` and at a NaN).
  The pullback is zero, as in PyTorch. -/
  | sign {s : Shape} : Op [.value s] [.value s]
  /-- The largest integer not above the input, with a zero pullback. Needs `Rounding`. -/
  | floor {s : Shape} : Op [.value s] [.value s]
  /-- The smallest integer not below the input, with a zero pullback. Needs `Rounding`. -/
  | ceil {s : Shape} : Op [.value s] [.value s]
  /-- The nearest integer (ties to even), with a zero pullback. Needs `Rounding`. -/
  | round {s : Shape} : Op [.value s] [.value s]
  /-- The input rounded toward zero, with a zero pullback. Needs `Rounding`. -/
  | trunc {s : Shape} : Op [.value s] [.value s]
  /-- The input minus its truncation, with pullback `g`. Needs `Rounding`. -/
  | frac {s : Shape} : Op [.value s] [.value s]
  /-- `1 / √x`, rounded twice in a binary format, so binary64's `rsqrt 3` is one ulp above the
  correctly rounded `rSqrt 3`. The pullback and the tangent are `-(1/2) g y / x` at the result
  `y`, which is `-(1/2) g y³` over ℝ, as `-(Algebraic.mulDiv g (y / 2) x)`: rounding `y³` first
  overflows or underflows at some normal `x` and `g` with a normal result. -/
  | rsqrt {s : Shape} : Op [.value s] [.value s]
  /-- `2ˣ`, with pullback `g · 2ˣ · log 2`. -/
  | exp2 {s : Shape} : Op [.value s] [.value s]
  /-- `exp x - 1`, which `Float` and `Float32` round twice at `|x| ≥ 1`, so `Float`'s `expm1 1` is
  one ulp below the correctly rounded value. The pullback is `g exp x`. -/
  | expm1 {s : Shape} : Op [.value s] [.value s]
  /-- The base-2 logarithm, with pullback `g / (x log 2)`. -/
  | log2 {s : Shape} : Op [.value s] [.value s]
  /-- The base-10 logarithm, with pullback `g / (x log 10)`. -/
  | log10 {s : Shape} : Op [.value s] [.value s]
  /-- `log (1 + x)`, with pullback `g / (x + 1)`. -/
  | log1p {s : Shape} : Op [.value s] [.value s]
  /-- The tangent, with pullback `g (1 + y²)` at the result `y`. -/
  | tan {s : Shape} : Op [.value s] [.value s]
  /-- The inverse hyperbolic sine, with pullback `g / √(x² + 1)`. -/
  | asinh {s : Shape} : Op [.value s] [.value s]
  /-- The inverse hyperbolic cosine, with pullback `g / (√(x - 1) √(x + 1))`, which is
  `g / √(x² - 1)` above one. -/
  | acosh {s : Shape} : Op [.value s] [.value s]
  /-- The inverse hyperbolic tangent, with pullback `g / (1 - x²)`. -/
  | atanh {s : Shape} : Op [.value s] [.value s]
  /-- The arctangent, with pullback `g / (x² + 1)`. Needs `InverseTrig`. -/
  | atan {s : Shape} : Op [.value s] [.value s]
  /-- The arcsine, with pullback `g / √(1 - x²)`. Needs `InverseTrig`. -/
  | asin {s : Shape} : Op [.value s] [.value s]
  /-- The arccosine, with pullback `-g / √(1 - x²)`. Needs `InverseTrig`. -/
  | acos {s : Shape} : Op [.value s] [.value s]
  /-- The error function, with pullback `2 / √π · exp (-x²) · g`. Needs `Erf`. -/
  | erf {s : Shape} : Op [.value s] [.value s]
  /-- The angle of `(x, y)` for inputs `y` and `x`, with pullbacks `g x / (y² + x²)` and
  `-g y / (y² + x²)`. At the origin and at an infinite coordinate each pullback is the zero slope
  times the seed. Needs `InverseTrig`. -/
  | atan2 {s : Shape} : Op [.value s, .value s] [.value s]
  /-- C's truncating remainder, with pullbacks `g` and `-g n` for `n = Context.fmodQuotient a b`,
  the truncated exact quotient while `|n| < 2 ^ (p - 2)` at precision `p` (PyTorch truncates the
  rounded one). Needs `Rounding`. -/
  | fmod {s : Shape} : Op [.value s, .value s] [.value s]
  /-- Python's `%`, with pullbacks `g` and `-g q` for `q = Context.remainderQuotient a b`, the
  floored exact quotient where `Context.fmodQuotient` is exact and a NaN where `fmod a b` is one.
  Needs `Rounding`. -/
  | remainder {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .value s, e.port .value s] [e.port .value s]
  /-- `√(a² + b²)`, with pullbacks `g a / h` and `g b / h` at the result `h`. At the origin both
  pullbacks are `0 * g`. -/
  | hypot {s : Shape} : Op [.value s, .value s] [.value s]
  /-- The magnitude of `a` with the sign of `b`. As in PyTorch, `b` receives a zero gradient. -/
  | copysign {s : Shape} : Op [.value s, .value s] [.value s]
  /-- The NaN-ignoring maximum. The gradient goes to the operand it returns
  (`Context.isFmaxFirst`): to `a` where `b` is a NaN, or neither is a NaN and `a` is not below
  `b` with `+0` above `-0`, and to `b` elsewhere. -/
  | fmax {s : Shape} : Op [.value s, .value s] [.value s]
  /-- The NaN-ignoring minimum. The gradient goes to the operand it returns
  (`Context.isFminFirst`): to `a` where `b` is a NaN, or neither is a NaN and `a` is not above
  `b` with `-0` below `+0`, and to `b` elsewhere. -/
  | fmin {s : Shape} : Op [.value s, .value s] [.value s]
  /-- NaN, `+∞` and `-∞` replaced by three frozen scalar inputs. As in PyTorch, the pullback is the
  upstream gradient at a finite entry and `0` elsewhere. -/
  | nanToNum {s : Shape} : Op [.value s, .frozen [], .frozen [], .frozen []] [.value s]
  /-- `select cond x y` (PyTorch's `where`) with a Boolean condition input: `x` receives the
  gradient where the condition holds and `y` elsewhere, zeros at the other entries. -/
  | select {s : Shape} (e : Op.Element := .scalar) :
      Op [.bool s, e.port .value s, e.port .value s] [e.port .value s]
  /-- `Context.lerp a b w`: `a + w (b - a)` when `|w| < 1/2`, else `b - (b - a) (1 - w)`, with
  pullbacks `g (1 - w)`, `g w` and `g (b - a)`. -/
  | lerp {s : Shape} : Op [.value s, .value s, .value s] [.value s]
  /-- `x + value · a · b` for a frozen scalar input `value`, with pullbacks `g`, `g b value` and
  `g a value`. -/
  | addcmul {s : Shape} : Op [.value s, .value s, .value s, .frozen []] [.value s]
  /-- `x + value · a / b` for a frozen scalar input `value`, with pullbacks `g`, `g value / b` and
  `-g value a / b²`. -/
  | addcdiv {s : Shape} : Op [.value s, .value s, .value s, .frozen []] [.value s]
  /-- `Algebraic.mulDiv a b c`, `a b / c` in two roundings, with the factors in the order that
  keeps the quotient in range where `a`, `b`, `c` and the exact `a b / c` are normal and at most the
  largest finite value `M`. In an IEEE format, where `a`, `b` and `c` are finite, `c` is nonzero,
  and the quotient or the product is subnormal or not finite or rounds a nonzero value to zero, the
  exact `a b / c` is rounded once instead (`Numeric.mulDiv`). So the result is finite where that
  rounding is: in binary64 it is `M` at `a = M` and `b = c = 3`, where `M / 3 * 3` overflows, and
  `Algebraic.mulDiv M 2 1` is an infinity.

  The pullbacks are `mulDiv g b c`, `mulDiv g a c` and `-(Context.mulDivSquare g a b c)`. The last
  is formed from `a`, `b` and `c` directly, so it is `-2^-200` at `a = b = 2^-600`, `c = 1` and
  `g = 2^1000` in binary64, where `a b / c` underflows to zero. The JVP is
  `Context.mulDivTangent`. Over the reals the pullbacks are the adjoint of the derivative where no
  entry of `c` is zero (`Op.mulDiv_backward_eq_adjoint`).

  It is the divisor term of the tangent of `div` in tangent graphs (`TorchLean.IR.Graph.tangent`)
  and the terms of the weighted mean of `Loss.mse`. Its LibTorch entry runs `Buffer.mulDiv`. No
  frontend maps a framework operator to it. -/
  | mulDiv {s : Shape} : Op [.value s, .value s, .value s] [.value s]
  /-- `Context.mulDivTangent a b c da db dc`, the tangent of `a b / c` along `da`, `db` and `dc`:
  `mulDiv da b c + mulDiv a db c - mulDivSquare dc a b c`, rounded once from the exact tangent
  where the checked sum of the terms loses range.

  With `T` the operator, the pullbacks of `g` to `a` and `b` are `T g b c 0 db dc` and
  `T g a c 0 da dc`, to `c` it is `Context.mulDivTangentBackwardDivisor g a b c da db dc`, and to
  `da`, `db` and `dc` they are `mulDiv g b c`, `mulDiv g a c` and `-(mulDivSquare g a b c)`. The
  JVP is `Context.mulDivTangentJVP`. The pullback to `c` and the JVP are each one rational
  expression in checked arithmetic, rounded once from its exact value where a step loses range: the
  pullback to `c` is `2^-199` at `a = b = 2^-600`, `c = 1`, `da = db = 0`, `dc = 1` and
  `g = 2^1000` in binary64, where `a b` underflows.

  It is the tangent of `mulDiv` in tangent graphs (`TorchLean.IR.Graph.tangent`). They give the
  tangent of a `mulDivTangent` node by `mulDivTangent` and `mulDiv` nodes, and with
  `(jets := true)` as one `mulDivJet 2` node at a scalar with checked arithmetic. Its LibTorch
  entry runs `Buffer.mulDivTangent`. No frontend maps a framework operator to it. -/
  | mulDivTangent {s : Shape} :
      Op [.value s, .value s, .value s, .value s, .value s, .value s] [.value s]
  /-- `Context.mulDivJet k`, the mixed derivative of order `k ≥ 2` of `a b / c` from the
  coefficients of `a`, `b` and `c` in `k` square-zero variables: input `3 j + v` is the coefficient
  at monomial `j` of `a`, `b` and `c` for `v = 0, 1, 2`. It is rounded once from its exact value
  where the checked tree expression loses range. An entry costs `O(3^k)` operations.
  `mulDivJet 2` is `Context.mulDivTangentJVP` on its inputs.

  The JVP of `mulDivJet k` is `mulDivJet (k + 1)` on the inputs followed by their tangents, and the
  pullback of `g` to input `i` is `mulDivJet (k + 1)` on the inputs followed by `g` at `i` and zero
  elsewhere, since the top coefficient is linear in the coefficients of the new direction. A
  pullback costs `3 * 2^k` jets of order `k + 1`.

  `mulDivJet 2` is the tangent of a `mulDivTangent` node in tangent graphs with `(jets := true)`
  (`TorchLean.IR.Graph.tangent`). LibTorch has no entry for it, and interval propagation and the
  PyTorch exporter do not support it. No frontend maps a framework operator to it. -/
  | mulDivJet {s : Shape} (k : Nat) (hk : 2 ≤ k) :
      Op (List.replicate (3 * 2 ^ k) (.value s)) [.value s]
  /-- GELU with `torch.nn.functional.gelu`'s `approximate`: the tanh formula at `.tanh` and the
  exact `x Φ(x)` at `.none` (`Tensor.gelu`), each with the pullback of its derivative
  (`Tensor.geluBackward` at the same `approximate`). The exact form needs `Erf`.
  `TorchLeanTest.Interop.IRPyTorch` compares both forms, as `TorchLean.PyTorch.emit` writes them,
  with ours at `±∞`, `±0`, a NaN and four finite points. The operator has no default, so every node
  states its formula; the PyTorch capture reads a missing `approximate` as torch's default `'none'`
  (PyTorch 2.13 docs, `python/torchlean/_pointwise.py`). -/
  | gelu {s : Shape} (approximate : GELUApproximation) : Op [.value s] [.value s]
  /-- The hyperbolic sine, whose pullback multiplies by `cosh`. -/
  | sinh {s : Shape} : Op [.value s] [.value s]
  /-- The hyperbolic cosine, whose pullback multiplies by `sinh`. -/
  | cosh {s : Shape} : Op [.value s] [.value s]
  /-- `1 / (x + ε)` with the scalar's default `ε`. The pullback and the tangent divide the negated
  seed by `x + ε` twice, as `reciprocal`'s, so they are within a few roundings of `-g / (x + ε)²`
  where the seed, `x + ε` and that value are normal and in range. Multiplying the seed by the
  rounded square of `1 / (x + ε)` gives `-0` for `-2^-200` at `x + ε = 2^600` and seed `2^1000`. -/
  | safeInv {s : Shape} : Op [.value s] [.value s]
  /-- `Activation.smoothAbs x ε` with a frozen scalar `ε`, which is `√(x² + ε)` over ℝ
  (`TorchLean.Activation.smoothAbs_eq_sqrt`). The pullback multiplies by
  `x / Activation.smoothAbs x ε`. -/
  | smoothAbs {s : Shape} : Op [.value s, .frozen []] [.value s]
  /-- `x / (d + ε)` for a frozen divisor `d` and the scalar's default `ε`, with pullback
  `g / (d + ε)`. -/
  | safeDiv {s : Shape} : Op [.value s, .frozen s] [.value s]
  /-- The power `x ^ y` of a base and an exponent tensor, the exponent frozen or live (`exponent`).
  At an integer element both roles compute the integer power, whose ports carry no gradient.

  The pullback to the base is `y x ^ (y - 1) g`, the weighted derivative that
  `Numeric.powBackwardBase` computes with range checks. The pullback to a live exponent is
  `g (x ^ y log x)`, zero in place of `x ^ y log x` where the base is zero and the exponent is not
  negative (`Numeric.powerExponentBackward`, PyTorch's `pow_backward_exponent`). Both pullbacks
  are formed from the base, the exponent and the seed where an intermediate leaves the range. The
  tangent adds the exponent's pullback at its direction where the direction is nonzero, so that a
  zero direction, such as that of a constant, adds nothing where `log x` is a NaN. The two terms
  are rounded before they are added, so they can overflow with opposite signs: at `x = y = 2` with
  the directions `2^1023` and `-2^1023` they are `∞` and `-∞` and the tangent is a NaN, where the
  dual-number power (`Numeric.powJVP`) gives the finite `4 (1 - log 2) 2^1023`. -/
  | pow {s : Shape} (e : Op.NumericElement := .scalar) (exponent : Op.PowExponent := .frozen) :
      Op [e.port .value s, e.port exponent.role s] [e.port .value s]
  /-- Cumulative product along `dim`. The pullback at an entry adds, over the prefixes that contain
  it, the upstream gradient at the prefix's last entry multiplied in turn by the other entries of
  the prefix. The prefixes are multiplied in the order `order` (`Tensor.cumprod`), and the pullback
  and the tangent are those of the left fold. -/
  | cumprod {s : Shape} (dim : Fin s.rank) (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value s]
  /-- Running maxima along `dim`, each with the index it comes from. The pullback adds the upstream
  gradient at that index. The indices of a prefix are folded in the order `order`
  (`Tensor.cummax`), and the pullback and the tangent route along the indices of that order. -/
  | cummax {s : Shape} (dim : Fin s.rank) (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value s, .index [s.extent dim] s]
  /-- Running minima along `dim`, each with the index it comes from. The pullback adds the upstream
  gradient at that index. The indices of a prefix are folded in the order `order`
  (`Tensor.cummin`), and the pullback and the tangent route along the indices of that order. -/
  | cummin {s : Shape} (dim : Fin s.rank) (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value s, .index [s.extent dim] s]
  /-- The squared error of a prediction and a target, both differentiable, averaged at `.mean`
  and summed at `.sum`: `torch.nn.functional.mse_loss` with its `reduction` (PyTorch 2.13 docs). On
  an empty input the mean is `0` (`meanDenominator` divides by one there), where torch's is a NaN.
  The target receives the negated prediction gradient, as in torch's `derivatives.yaml`, which uses
  `mse_loss_backward` with the arguments swapped.

  At `.sum` the pullback of a seed `g` at a difference `d` is `(d + d) * g`, and the tangent is the
  sum of `(d + d) * Δ` for the difference `Δ` of the input tangents (`Tensor.mseLossBackward`).
  The doubling comes first, as in torch's `mse_loss_backward`, which computes `2 * (x - y) * g`.
  For finite `d` and `g` in an IEEE binary format with rounding to nearest even, gradual underflow
  and overflow to signed infinity (`ExecFloat.Binary` at the encoding `.ieee`), `d + d` is `2 d`
  exactly unless `|d| ≥ 2 ^ emax`, where it overflows. If `emax ≥ 1`, as in binary16, binary32
  and binary64, `d * d` overflows there too, so wherever the loss is finite the pullback is `2 d g`
  rounded once. Multiplying first, `g * d + g * d`, rounds `g d` and then adds the rounded product
  to itself. Where `|g d| ≥ 2 ^ emin` that sum is `2 d g` rounded once as well, overflow included.
  So apart from an overflowing `d + d`, the two differ only where `g d` is below the normal range:
  in binary64, `d = 0.5` and `g = 2 ^ -1074` give `2 ^ -1074` here and `0` there. Without these
  assumptions a finite loss can come with another pullback. With `emax = 0`, as in
  `ExecFloat.Binary 2 1 (bias := 2)`, `d = 1` doubles to `+∞` while the loss is `1`. The
  saturating `ExecFloat.Binary 2 1 (encoding := .finite) (bias := 1)` takes `d = 4` and `g = 0.5`
  to the loss `6` and the pullback `3`, where `2 d g` is `4`. -/
  | mseLoss {s : Shape} (reduction : Loss.Reduction) :
      Op [.value s, .value s] [.value .scalar]
  /-- The absolute error against a frozen target, averaged at `.mean` and summed at `.sum`. Its
  gradient, `Tensor.l1LossBackward`, is `+0` at a zero or a NaN difference, so a NaN target gives
  `+0` where the loss is NaN. -/
  | l1Loss {s : Shape} (reduction : Loss.Reduction) : Op [.value s, .frozen s] [.value .scalar]
  /-- The Huber loss against a frozen target, with its threshold a frozen scalar input: the mean of
  the elementwise losses at `.mean`, their sum at `.sum`. -/
  | huberLoss {s : Shape} (reduction : Loss.Reduction) :
      Op [.value s, .frozen s, .frozen []] [.value .scalar]
  /-- The hinge loss against a frozen target of signs, averaged at `.mean` and summed at `.sum`. -/
  | hingeLoss {s : Shape} (reduction : Loss.Reduction) : Op [.value s, .frozen s] [.value .scalar]
  /-- The Poisson negative log-likelihood of log-rates against a frozen target, averaged at `.mean`
  and summed at `.sum`. -/
  | poissonNLLLoss {s : Shape} (reduction : Loss.Reduction) :
      Op [.value s, .frozen s] [.value .scalar]
  /-- The `log cosh` of the difference from a frozen target, averaged at `.mean` and summed at
  `.sum`. -/
  | logCoshLoss {s : Shape} (reduction : Loss.Reduction) :
      Op [.value s, .frozen s] [.value .scalar]
  /-- The binary cross-entropy of probabilities against a frozen target, clamped by a frozen scalar
  epsilon, averaged at `.mean` and summed at `.sum`. -/
  | binaryCrossEntropy {s : Shape} (reduction : Loss.Reduction) :
      Op [.value s, .frozen s, .frozen []] [.value .scalar]
  /-- The binary cross-entropy of logits against a target, entry by entry and unreduced
  (`Tensor.binaryCrossEntropyWithLogits`): `y softplus (-x) + (1 - y) softplus x`, with a term of
  zero weight dropped, so a correct infinite logit costs zero. The logits receive
  `g ((1 - y) σ(x) - y σ(-x))` and the target `-(x g)`. -/
  | binaryCrossEntropyWithLogits {s : Shape} : Op [.value s, .value s] [.value s]
  /-- One minus the cosine similarity of each fiber over the axes `dims` against the same fiber of a
  frozen target, with a frozen scalar epsilon guarding the norms (`Tensor.cosineLoss`); the output
  drops the axes `dims`, or keeps them with extent one when `keepdim`, and `Op.check` rejects a
  repeated axis. Each fiber of the prediction receives its cotangent times
  `Loss.Cosine.fiberLossDeriv` of the fiber (`Tensor.cosineLossBackward`). -/
  | cosineLoss {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool) :
      Op [.value s, .frozen s, .frozen []] [.value (s.reduce dims keepdim)]
  /-- The cross-entropy of `input` against a target along `dim`, averaged over the other axes
  (divided by the number of fibers along `dim`) at `.mean` and summed at `.sum`. Of logits, each
  fiber receives `softmax x * sum target - target` (`softmax x - target` for a distribution),
  divided by the fiber count at `.mean`, and the target its own gradient. Of probabilities, clamped
  by the frozen scalar epsilon, the probabilities receive `-target / x` inside the clamp window and
  the target minus the logarithm of the clamped probabilities. -/
  | crossEntropy {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction)
      (input : Op.CrossEntropyInput) : Op (input.ports s) [.value .scalar]
  /-- The cross-entropy of a student's logits against a teacher's along `dim`
  (`Tensor.distillLoss`), averaged over the other axes at `.mean` and summed at `.sum`. The teacher
  is a detached input, a recorded parent read without a gradient. -/
  | distillLoss {s : Shape} (dim : Fin s.rank) (reduction : Loss.Reduction) :
      Op [.value s, .detached s] [.value .scalar]
  /-- The same entries at another shape of equal size, with a pullback that reshapes the gradient
  back. -/
  | reshape {s t : Shape} (h : s.size = t.size) (e : Op.Element := .scalar) :
      Op [e.port .value s] [e.port .value t]
  /-- The axes reordered into `out`, axis `i` of the result being axis `perm i` of the input. The
  pullback permutes the gradient back. -/
  | permute {s : Shape} (perm : Equiv.Perm (Fin s.rank)) (out : Shape)
      (hout : out = s.permute perm) (e : Op.Element := .scalar) :
      Op [e.port .value s] [e.port .value out]
  /-- The input broadcast to `t`, axis `i` of the input placed at axis `dims i`. The pullback sums
  the gradient over the other axes and over each axis of extent one that is repeated
  (`Tensor.broadcastBackward`). PyTorch's `broadcast_to` is the right-aligned placement
  `Shape.CanBroadcastTo.dims`. -/
  | broadcast {s t : Shape} (dims : Fin s.rank → Fin t.rank) (h : Shape.BroadcastDims s t dims)
      (e : Op.Element := .scalar) : Op [e.port .value s] [e.port .value t]
  /-- A tensor of the input's shape filled with a frozen scalar input, so the input receives a zero
  gradient. -/
  | fullLike {s : Shape} : Op [.value s, .frozen []] [.value s]
  /-- Inverted dropout with a detached uniform sample `u` on `[0, 1]` (rounding in binary32 can
  produce the endpoint `1`) and a frozen drop probability `p`. An entry is kept iff `u ≥ p`
  (`Op.ge`'s function), with probability `1 - p` for a uniform `u`. Every entry is kept at `p = 0`
  and none at a NaN `p`. A kept entry is `x / (1 - p)` with one division, a dropped one is `x * 0`
  (NaN at `±∞` and NaN, `-0` at a negative `x`), and every entry is `+0` when `p ≥ 1`. The pullback
  and the forward-mode rule are the same map. The layers reject a NaN `p` and one outside
  `[0, 1]`. -/
  | dropout {s : Shape} : Op [.value s, .detached s, .frozen []] [.value s]
  /-- The rows of a table at an index input, with the row width appended to the index shape. The
  pullback adds each upstream row into its table row, in row-major index order. -/
  | embedding {num dim : Nat} {t : Shape} :
      Op [.value [num, dim], .index [num] t] [.value (t ++ [dim])]
  /-- The matrix product over the last two axes with both batch prefixes broadcast to `batch`. With
  `lv` the left operand is a vector, read as a one-row matrix, and with `rv` the right operand is a
  vector, read as a one-column matrix; the result leaves out the axis of each
  (`Shape.matmulLeft`, `Shape.matmulRight`, `Shape.matmulOut`). Each entry adds its products in the
  order `order` (`Tensor.batchMatmul`), as does the tangent. The pullbacks are the products with
  the transposed other operand, summed over broadcast axes, in the left fold at every order, and a
  vector's gradient is that of its matrix view. -/
  | matmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool) (hl : lv = true → m = 1)
      (hr : rv = true → p = 1) (broadcastA : Shape.CanBroadcastTo batchA batch)
      (broadcastB : Shape.CanBroadcastTo batchB batch)
      (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p)]
        [.value (Shape.matmulOut lv rv batch m p)]
  /-- The matrix product with a frozen scalar scale kept inside each contraction, broadcast and with
  vector operands as in `matmul`. The pullbacks keep the same scale in each product. Each entry adds
  its products in the order `order` (`Attention.scaledMatmul`), and the pullbacks and the tangent
  are those of the left fold. -/
  | scaledMatmul {batchA batchB batch : Shape} {m n p : Nat} (lv rv : Bool)
      (hl : lv = true → m = 1) (hr : rv = true → p = 1)
      (broadcastA : Shape.CanBroadcastTo batchA batch)
      (broadcastB : Shape.CanBroadcastTo batchB batch)
      (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value (Shape.matmulLeft lv batchA m n), .value (Shape.matmulRight rv batchB n p),
          .frozen []] [.value (Shape.matmulOut lv rv batch m p)]
  /-- Convolution with a kernel input, a bias of one entry per output feature and the input, with
  the dimension numbers `dims`, per-axis stride, padding before and after, kernel dilation and
  feature groups, at a valid geometry `valid` (`Shape.ConvDims.Valid`, with unit input dilation and
  one batch group): positive kernel extents, strides and dilations, positive groups dividing the
  kernel's output-feature extent `k.extent (dims.kernel 0)`, and the input's feature extent
  `s.extent (dims.input 1)` equal to `groups * k.extent (dims.kernel 1)`. A builder of the operator
  decides it with a message (`Shape.ConvDims.check`). The batch axis `dims.input 0` of `s` stands
  for the axes of `lead`, folded row-major. The input `x` is `s` with that axis replaced in place by
  `lead`, and the result `y` the output with its batch axis replaced likewise (`Shape.expandAxis`).
  With `lead` the batch extent alone, `x` is `s`. The rule is the one-batch rule on the folded
  tensors. Its bias gradient sums the folded output gradient over every axis but the feature axis,
  in that rule's order, cast to the bias shape by `Shape.reduce_conv_otherAxes`. -/
  | conv {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
      (stride padLow padHigh dilation : Fin r → Nat) (groups : Nat) {lead x y : Shape}
      (hlead : s.extent (dims.input ⟨0, by omega⟩) = lead.size)
      (hx : x = s.expandAxis (dims.input ⟨0, by omega⟩) lead)
      (hy : y = (s.conv k dims stride padLow padHigh (fun _ => 1) dilation 1).expandAxis
        (dims.output stride padLow padHigh (fun _ => 1) dilation 1 ⟨0, by omega⟩) lead)
      (valid : dims.Valid stride (fun _ => 1) dilation groups 1) :
      Op [.value k, .value [k.extent (dims.kernel ⟨0, by omega⟩)], .value x] [.value y]
  /-- Pooling with the reduction `op` (sum, maximum, minimum or average) and the window `window`,
  which gives every axis its kernel, stride, padding before and after and dilation, and ceil mode.
  An axis with the unit window is kept. `Op.check` rejects an ill-formed window before any input is
  read. A sum or average adds its window in the order `order` (`Tensor.pool`), and the pullback and
  the tangent are those of the left fold. -/
  | pool {s : Shape} (op : PoolOp) (window : Shape.Window s.rank) (ceilMode : Bool)
      (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value (s.pool window ceilMode)]
  /-- The log-sum-exp surrogate of max pooling with a frozen finite nonzero `beta` and the window
  `window`. `validate` rejects a zero or nonfinite `beta`. A recorder reports a window that is the
  unit window on every axis or an ill-formed window first, then a failed read of the input, then the
  value of `beta`. -/
  | smoothMaxPool {s : Shape} (window : Shape.Window s.rank) (ceilMode : Bool) :
      Op [.value s, .frozen []] [.value (s.pool window ceilMode)]
  /-- Layer normalization of `x`, the axes `lead` followed by the axes `normalized`, over the axes
  of `normalized`, with scale and bias inputs of shape `normalized` and a frozen scalar epsilon
  (PyTorch's `F.layer_norm(x, normalized)`). The axes of `lead` fold row-major into the
  `seqLen = lead.size` rows and those of `normalized` into the `embedDim = normalized.size` columns
  of a `(seqLen, embedDim)` matrix, and the rule is the matrix rule on that view of the input, of
  the scale and bias and of the output gradient (`rule?_layerNorm`). With `lead` the rows alone
  and `normalized` the columns, `x` is that matrix and the rule is the matrix rule itself
  (`rule?_layerNorm_matrix`). Every extent is allowed: an empty input has an empty output, and
  with no rows the scale and bias gradients are zero. -/
  | layerNorm {seqLen embedDim : Nat} {lead normalized x : Shape} (hlead : seqLen = lead.size)
      (hnormalized : embedDim = normalized.size) (hx : x = lead ++ normalized) :
      Op [.value x, .value normalized, .value normalized, .frozen []] [.value x]
  /-- Batch normalization along `dim` with batch statistics, scale and bias inputs and a frozen
  scalar epsilon (PyTorch's `F.batch_norm(x, None, None, weight, bias, training=True)` with the
  channels at `dim`): each index of `dim` is normalized by the mean and variance of its entries
  over every other axis. The rule moves `dim` first with the other axes in their order
  (`BatchNorm.toChannelFirst`), applies the channel-first forward `Tensor.batchNorm x 0`,
  `BatchNorm.backward` and `BatchNorm.jvp`, and moves the axis back (`BatchNorm.ofChannelFirst`).
  Every extent is allowed: an empty input has an empty output, and with no entries per channel the
  scale and bias gradients are zero. -/
  | batchNorm {s : Shape} (dim : Fin s.rank) :
      Op [.value s, .value [s.extent dim], .value [s.extent dim], .frozen []] [.value s]
  /-- Batch normalization along `dim` with scale and bias inputs and frozen running mean, running
  variance and scalar epsilon, `Tensor.batchNorm x dim gamma beta (.running mean var) epsilon`. The
  statistics and epsilon receive no gradient (`BatchNorm.runningBackward`) and no tangent. -/
  | batchNormRunning {s : Shape} (dim : Fin s.rank) :
      Op [.value s, .value [s.extent dim], .value [s.extent dim], .frozen [s.extent dim],
          .frozen [s.extent dim], .frozen []] [.value s]
  /-- Multi-head self-attention of every `(n, dModel)` sequence along the leading axes `batch`, with
  query, key, value and output projection inputs shared by the sequences, each `[out, in]` as a
  linear map's weight, and, when `masking` is `.masked`, a mask of allowed score entries at a
  Boolean port after the input (`Op.maskPorts`), recorded as one fused node. Each sequence's value
  and input gradient are those of the sequence alone, and the projection gradients of the sequences
  are added in row-major order of `batch` (`rule?_multiheadAttention_single`,
  `multiheadAttention_forward_dim`, `multiheadAttention_backward_dim`). It emits the input's
  gradient before the four projections', as the tape node does (`order`). -/
  | multiheadAttention {batch : Shape} {n numHeads dModel headDim : Nat} (h1 : n ≠ 0)
      (masking : Op.Masking := .unmasked) :
      Op (.value [numHeads * headDim, dModel] :: .value [numHeads * headDim, dModel] ::
        .value [numHeads * headDim, dModel] :: .value [dModel, numHeads * headDim] ::
        .value (batch ++ [n, dModel]) :: Op.maskPorts masking [n, n])
        [.value (batch ++ [n, dModel])]
  /-- Transposed convolution with a kernel input in PyTorch's `(inC, outC / groups, kernel...)`
  layout, a bias of one entry per output feature and the input, with per-axis stride, padding,
  output padding, kernel dilation and groups. `Op.check` requires positive kernel extents, strides
  and dilations (`Shape.ConvDims.window`), and positive groups dividing the input's feature extent
  `inC = s.extent (dims.input 1)`, with `k.extent (dims.kernel 1) = inC`. The bias gradient is cast
  to the bias shape by `Shape.reduce_convTranspose_otherAxes`. -/
  | convTranspose {s k : Shape} {r : Nat} (dims : Shape.ConvDims s k r)
      (stride padLow padHigh outputPadding dilation : Fin r → Nat) (groups : Nat) :
      Op [.value k, .value [groups * k.extent (dims.kernel ⟨0, by omega⟩)],
          .value s] [.value
          (s.convTranspose k dims stride padLow padHigh outputPadding dilation groups)]
  /-- Whether corresponding entries are equal, as the scalar's `==` decides. The inputs are frozen,
  since a comparison has no gradient. -/
  | eq {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether corresponding entries differ, with frozen inputs. -/
  | ne {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether each entry of the first input is below the second's, with frozen inputs. -/
  | lt {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether each entry of the first input is at most the second's, with frozen inputs. -/
  | le {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether each entry of the first input is above the second's, with frozen inputs. -/
  | gt {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether each entry of the first input is at least the second's, with frozen inputs. -/
  | ge {s : Shape} (e : Op.NumericElement := .scalar) :
      Op [e.port .frozen s, e.port .frozen s] [.bool s]
  /-- Whether each entry of the frozen input is a NaN. -/
  | isNaN {s : Shape} : Op [.frozen s] [.bool s]
  /-- Whether each entry of the frozen input is an infinity. -/
  | isInf {s : Shape} : Op [.frozen s] [.bool s]
  /-- Whether each entry of the frozen input is neither a NaN nor an infinity. -/
  | isFinite {s : Shape} : Op [.frozen s] [.bool s]
  /-- The negation of a Boolean tensor. -/
  | logicalNot {s : Shape} : Op [.bool s] [.bool s]
  /-- The conjunction of two Boolean tensors. -/
  | logicalAnd {s : Shape} : Op [.bool s, .bool s] [.bool s]
  /-- The disjunction of two Boolean tensors. -/
  | logicalOr {s : Shape} : Op [.bool s, .bool s] [.bool s]
  /-- The exclusive disjunction of two Boolean tensors. -/
  | logicalXor {s : Shape} : Op [.bool s, .bool s] [.bool s]
  /-- Bitwise and of integer words (`torch.bitwise_and`, `lax.bitwise_and`). -/
  | bitwiseAnd {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- Bitwise or of integer words (`torch.bitwise_or`, `lax.bitwise_or`). -/
  | bitwiseOr {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- Bitwise exclusive or of integer words (`torch.bitwise_xor`, `lax.bitwise_xor`). -/
  | bitwiseXor {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- Bitwise complement of integer words (`torch.bitwise_not`, `lax.bitwise_not`). -/
  | bitwiseNot {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s] [.integer signed width s]
  /-- The first input shifted left by the second (`Word.shiftLeft`,
  `torch.bitwise_left_shift`, `lax.shift_left`). -/
  | bitwiseLeftShift {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- The first input shifted right by the second, filled with its top bit when `arithmetic` and
  with zeros otherwise (`Word.shiftRight`, `lax.shift_right_arithmetic`,
  `lax.shift_right_logical`). -/
  | shiftRight {signed : Bool} {width : Nat} {s : Shape} (arithmetic : Bool) :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- The number of one bits of each word, encoded as a word of the same type (`BitVec.cpop`,
  `lax.population_count`). At a signed width of one, a count of one reads as `-1`. -/
  | populationCount {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s] [.integer signed width s]
  /-- The number of zero bits above the highest one bit of each word, the width at zero, encoded
  as a word of the same type (`BitVec.clz`, `lax.clz`). At a signed width of two, `clz 0` reads
  as `-2`. -/
  | countLeadingZeros {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s] [.integer signed width s]
  /-- The upper half of the exact product of two words, of their signed values when `signed`
  (`Word.mulhi`, `lax.mulhi`). -/
  | mulhi {signed : Bool} {width : Nat} {s : Shape} :
      Op [.integer signed width s, .integer signed width s] [.integer signed width s]
  /-- Reinterprets each entry's `width`-bit representation as another type, keeping every bit
  (`lax.bitcast_convert_type`, and `Tensor.view(dtype)` between types of equal width). A scalar side
  uses the scalar's `Bits` and has a rule only where its bit representation has `width` bits. The
  input receives no gradient. Every rule, the identity from a type to itself included, is marked as
  a bit reinterpretation rather than a numerical computation (`Op.Rule.numerical` is `false`). -/
  | bitcast {s : Shape} (width : Nat) (source target : Op.BitcastSide) :
      Op [source.inputPort width s] [target.outputPort width s]
  /-- The cube root (`lax.cbrt`), the scalar's `Cbrt`. The pullback computes
  `g * (1/3 * (1 / (y * y)))` at the output `y`, JAX's order, with `1/3` rounded once. Over the
  reals that is the derivative at `x ≠ 0`, though the `Cbrt` class carries no proof of it. -/
  | cbrt {s : Shape} : Op [.value s] [.value s]
  /-- The partial derivative of orders `orders` of the special function `f` of `orders.length`
  arguments (`torch.special`, `jax.lax`, `SpecialFn`), the scalar's
  `SpecialFunctions.deriv f orders.get`, of order `orders.get i` in input `i`. Orders all `0` are
  the function itself, `torch.special.polygamma n` is `digamma` at orders `[n]`, `lax.igamma_grad_a`
  is `igamma` at orders `[1, 0]`, and `lax.betainc` is `betainc`, the regularized incomplete beta
  function `I_x(a, b)` (DLMF 8.17.1 and 8.17.2), with inputs `a`, `b` and `x` in that order. The
  pullback to input `i` multiplies the seed by orders `orders.get + Pi.single i 1`. Over the reals
  that is the adjoint of the derivative of the forward, jointly in the inputs, wherever `f` is
  smooth at every tuple of entries (`Op.special_backward_eq_adjoint_of_contDiffAt`). -/
  | special (orders : List ℕ) (f : SpecialFn orders.length) {s : Shape} :
      Op (orders.map fun _ => .value s) [.value s]
  /-- C's `nextafter` (`torch.nextafter`, `lax.nextafter`), the scalar's `NextAfter`. The inputs are
  frozen, since TorchLean gives it no derivative (PyTorch implements none). -/
  | nextafter {s : Shape} : Op [.frozen s, .frozen s] [.value s]
  /-- C's `frexp` (`torch.frexp`, `jnp.frexp`), the scalar's `Frexp`: the mantissa of each entry
  and its exponent as a word of `int32`, which wraps an exponent outside that range. Where the
  exponents fit, as at binary64, the word and the mantissa rebuild the input
  (`ConfiguredBinary.toReal_frexp_mul_toInt`, `Op.frexp_forward_reconstruct`). The pullback of
  the mantissa is `ldexp g (-e)`, `g 2⁻ᵉ` at the exponent `e` of the input, rounded once; over the
  reals that is the derivative away from zero and the powers of two (`hasDerivAt_frexpMantissa`).
  The exponent has no gradient. -/
  | frexp {s : Shape} : Op [.value s] [.value s, .integer true 32 s]
  /-- The fused multiply-add `x × y + z` of each triple of entries, rounded once: IEEE 754-2019
  `fusedMultiplyAdd` (5.4.1), the scalar's `FMA`. The pullbacks are `g y`, `g x` and `g`, and over
  the reals they are the adjoint of the derivative (`Op.fma_backward_eq_adjoint`).

  In FloatLib's configured formats it is FloatLib's selected kernel `ExecFloat.fma`, which computes
  the correctly rounded `Configured.Spec.fma` (`ConfiguredBinary.toReal_fma`), and at `Float` and
  `Float32` it is core's `Float.fma` and `Float32.fma`, C's `fma` and `fmaf`. It is meant for
  TorchLean programs and fused kernels, as the CUDA kernel of `Buffer.axpy` calls `fmaf` in
  binary32, and it has no LibTorch entry. No frontend maps a framework operator to it, `addcmul` or
  `a * b + c` included. -/
  | fma {s : Shape} : Op [.value s, .value s, .value s] [.value s]
  /-- The complex function `f` (`ComplexFn`, a `jax.lax` primitive on complex arrays) of each pair
  of a complex tensor of shape `s`, stored with the real part at index `0` of the last axis and the
  imaginary part at `1`: the scalar's `ComplexFunctions.apply f`. The tangent is the complex
  derivative `D` times the tangent and the pullback the conjugate `conj D` times the seed, the
  adjoint of multiplication by `D` on the pairs. Over the reals that is the adjoint of the
  derivative of the forward wherever `f` is complex differentiable at every pair
  (`Op.complexUnary_backward_eq_adjoint`). In FloatLib's configured formats the forward is
  FloatLib's `ExecComplex` function. In an IEEE format, at a finite argument, each of its parts is
  the part of an exact result rounded once, and that exact result is the function's value up to the
  branch-cut conventions listed in `TorchLean/Tensor/ConfiguredBinary/Complex.lean`. -/
  | complexUnary (f : ComplexFn) {s : Shape} : Op [.value (s ++ [2])] [.value (s ++ [2])]
  /-- The principal power `z ^ w` (`lax.pow` on complex arrays) of each pair of entries of two
  complex tensors of shape `s`, the base first, stored as for `complexUnary`: the scalar's
  `ComplexFunctions.pow`, `exp (w log z)` with the cut of `log` on the negative real axis of the
  base. The tangent is `A dz + B dw` and the pullbacks `conj A` and `conj B` times the seed, for
  the partial complex derivatives `A` and `B` in the base and the exponent
  (`ComplexFunctions.powDeriv`). Over the reals, where every base is off the closed negative real
  axis, that is the adjoint of the derivative of the forward in both inputs
  (`Op.complexPow_backward_eq_adjoint`). In FloatLib's configured formats the forward is FloatLib's
  `ExecComplex.pow`, C23's `cpow`, whose parts are those of the exact result rounded once where
  FloatLib certifies the result (`TorchLean/Tensor/ConfiguredBinary/Complex.lean`). -/
  | complexPow {s : Shape} : Op [.value (s ++ [2]), .value (s ++ [2])] [.value (s ++ [2])]
  /-- The index of the first largest entry along `dim`, or of the first NaN where there is one
  (`Tensor.argmax`), the axis kept with extent one when `keepdim`. The input is frozen, since an
  index has no gradient. -/
  | argmax {s : Shape} (dim : Fin s.rank) (keepdim : Bool) (h : 0 < s.extent dim) :
      Op [.frozen s] [.index [s.extent dim] (s.reduce [dim] keepdim)]
  /-- The index of the first smallest entry along `dim`, or of the first NaN where there is one
  (`Tensor.argmin`), the axis kept with extent one when `keepdim`. The input is frozen. -/
  | argmin {s : Shape} (dim : Fin s.rank) (keepdim : Bool) (h : 0 < s.extent dim) :
      Op [.frozen s] [.index [s.extent dim] (s.reduce [dim] keepdim)]
  /-- The entries reversed along each axis of `dims`. The pullback flips the upstream gradient
  along the same axes, and the forward-mode rule flips the input tangent. -/
  | flip {s : Shape} (dims : List (Fin s.rank)) (e : Op.Element := .scalar) :
      Op [e.port .value s] [e.port .value s]
  /-- The index of each coordinate along `dim`, a tensor of shape `s` with no inputs
  (JAX's `iota`). -/
  | broadcastedIota (s : Shape) (dim : Fin s.rank) : Op [] [.index [s.extent dim] s]
  /-- The entries of a Boolean, index or integer input as scalars (PyTorch's `Tensor.to`): `1`
  for `true`, `0` for `false`, an index as its natural number and an integer word as its value,
  each converted once by the scalar's cast of naturals and its negation. The input has no
  gradient. -/
  | cast {s : Shape} (source : Op.CastSource) : Op [source.port s] [.value s]
  /-- The index tuples of `s` as words of `width` bits of an integer type, signed when `signed`, in
  the layout of `Port.irShape`, the IR's form of an index result. Component `k` of the tuple at flat
  position `j` is the word at `j * bounds.length + k`. Its value check fails at a component the type
  cannot hold, though a bound the type cannot hold is no failure by itself. -/
  | encodeIndex {s : Shape} (bounds : List Nat) (signed : Bool) (width : Nat) :
      Op [.index bounds s] [.integer signed width (Port.irShape ⟨.index bounds, s⟩)]
  /-- The index tuples of `s` held by words of `width` bits in the layout of `Port.irShape`, each
  word read as its value at the integer type, signed when `signed`: the IR's form of an index
  operand. Its value check fails at a component outside `[0, bound)`. It carries the proof `h`
  that every bound is positive or `s` has no entry, the condition for its output to have a value. -/
  | decodeIndex {s : Shape} (bounds : List Nat) (signed : Bool) (width : Nat)
      (h : (∀ b ∈ bounds, 0 < b) ∨ s.size = 0) :
      Op [.integer signed width (Port.irShape ⟨.index bounds, s⟩)] [.index bounds s]
  /-- Scaled dot-product attention `softmax (scale · q kᵀ) v` over any leading batch axes, with a
  schedule, a frozen scalar scale and, when `masking` is `.masked`, a mask of allowed score entries
  at a Boolean port after it (`Op.maskPorts`). The pullbacks to the query, key and value are those
  of `Tensor.scaledDotProductAttentionBackward`. The weighted form with a multiplier is
  `attentionFromScores` after the score product. -/
  | scaledDotProductAttention {batch : Shape} {rows keys depth width : Nat} (masking : Op.Masking)
      (schedule : Softmax.Schedule) :
      Op (.value (batch ++ [rows, depth]) :: .value (batch ++ [keys, depth]) ::
        .value (batch ++ [keys, width]) :: .frozen [] :: Op.maskPorts masking [rows, keys])
        [.value (batch ++ [rows, width])]
  /-- The reduction `op` over the axes `dims` (`Tensor.reduce`: `torch.sum`, `torch.prod`,
  `torch.amax`, `torch.amin`), each fiber folded in the order `order`, the axes kept with extent
  one when `keepdim`. A maximum or minimum needs every listed axis nonempty, and `Op.check` rejects
  a repeated axis. At every order the pullback and the tangent are those of the left fold, except
  the tangent of a sum, which is the sum of the tangent in `order`. The pullback of a maximum or
  minimum splits the upstream gradient evenly among the entries equal to the extremum (by the
  scalar's `==`, a NaN equal to a NaN extremum), and its tangent is the mean of their tangents
  (`Tensor.reduceJVP`). -/
  | reduce {s : Shape} (op : Tensor.ReduceOp) (dims : List (Fin s.rank)) (keepdim : Bool)
      (h : op = .max ∨ op = .min → ∀ d ∈ dims, 0 < s.extent d)
      (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value (s.reduce dims keepdim)]
  /-- The mean over the axes `dims` (`torch.mean`): each fiber's sum, added in the order `order`
  (`Tensor.mean`), divided by its number of entries, and by one for an empty fiber (TorchLean's
  totalized mean). `Op.check` rejects a repeated axis. The pullback divides each entry's upstream
  gradient once by the same count, and the tangent is added in the order `order` as well. -/
  | mean {s : Shape} (dims : List (Fin s.rank)) (keepdim : Bool)
      (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s] [.value (s.reduce dims keepdim)]
  /-- The contraction of the paired axes `dims` with the batch pairs `batchDims`
  (`Tensor.contract`): each output entry adds the products of the paired entries from zero in
  the order `order`, as does the tangent. Each pullback contracts the upstream gradient with the
  other input over that input's other axes in the left fold (`Tensor.contractBackwardLeft`,
  `Tensor.contractBackwardRight`). -/
  | contract {s t : Shape} (dims batchDims : List (Fin s.rank × Fin t.rank))
      (h : Shape.ContractValid s t dims batchDims) (order : Tensor.ReduceOrder := .leftFold) :
      Op [.value s, .value t] [.value (s.contract t dims batchDims)]
  /-- Softmax along `dim` of the entries a Boolean mask input allows (`Tensor.softmax` with the
  mask): a blocked entry has a zero numerator, so weight zero where the fiber's allowed scores are
  finite, and a fiber without an allowed entry is zero. The pullback is the hard-masked vector
  pullback of each fiber, zero on a fiber without an allowed entry, and the mask receives no
  gradient. -/
  | maskedSoftmax {s : Shape} (dim : Fin s.rank) : Op [.value s, .bool s] [.value s]
  /-- Along `dims[k]` the indices `starts[k], starts[k] + steps[k], ...` below `stops[k]`
  (`x[a:b:c]`), the other axes whole. The pullback writes the upstream gradient back where the
  slice read it and zero elsewhere. -/
  | slice {s : Shape} (dims : List (Fin s.rank)) (starts stops steps : List Nat)
      (h : Shape.SliceValid s dims starts stops steps) (e : Op.Element := .scalar) :
      Op [e.port .value s] [e.port .value (s.slice dims starts stops steps)]
  /-- The input padded with a scalar input `value` (`Tensor.pad`): along axis `d`, `low d` entries
  before the input, `high d` after it and `interior d` between consecutive entries. The input's
  pullback reads the upstream gradient at the entries that hold the input (`Tensor.padBackward`).
  The pullback to `value` is `Tensor.sum` of the upstream gradient with those entries replaced by
  zero (`Tensor.select`), added from zero in row-major order. -/
  | pad {s : Shape} (low high interior : Fin s.rank → Nat) (e : Op.Element := .scalar) :
      Op [e.port .value s, e.port .value []] [e.port .value (s.pad low high interior)]
  /-- The entries at `index` along `dim`, the axis removed (`torch.select(x, dim, index)`). The
  pullback copies the upstream gradient to `index` along `dim` and writes zero at the other
  indices. -/
  | indexAt {s : Shape} (dim : Fin s.rank) (index : Fin (s.extent dim)) :
      Op [.value s] [.value (s.eraseIdx dim)]
  /-- The inputs concatenated along `dim` in order (`torch.cat`), input `i` of extent `sizes[i]`
  along `dim` and of the extents of `s` elsewhere. Each input's gradient is its block of the
  upstream gradient. -/
  | cat {s : Shape} (dim : Fin s.rank) (sizes : List Nat) (e : Op.Element := .scalar) :
      Op (sizes.map fun n => e.port .value (s.set dim n))
        [e.port .value (s.set dim sizes.sum)]
  /-- The updates written into `base` at the index tuples of the second input along `dims`, the
  other axes whole, by `reduce` in row-major order of the index tensor (`Tensor.scatter`). A sum
  adds, a replacement keeps the last, a product multiplies, and `max` and `min` take the scalar's
  maximum and minimum, IEEE's in a binary format. A reduction with `includeSelf := false` leaves out
  the base entries that some update lands on (torch's `include_self=False`).

  In the pullback of a sum or a replacement, `base` receives the upstream gradient, zero where a
  replacement overwrote it or a reduction left it out, and an update reads the upstream gradient
  where it lands, for a replacement only the last update to land there
  (`Tensor.scatterBackwardUpdates`). For a product,
  each participant receives the upstream gradient multiplied in turn by the other participants, with
  no division (`Tensor.scatterProdBackward`). For a maximum or minimum, the participants that tie
  the result (equal, or both NaN) share the upstream gradient evenly
  (`Tensor.scatterExtremumBackward`), a convention, since the extremum has no derivative at a tie.
  Without the base, the updates tied at the result share it, where torch also counts a base entry
  equal to the result and sends it nothing. Torch finds ties with `==`, so at a NaN result it sends
  a NaN to every participant, where we split `g` among the NaN ones. `TorchLeanTest.OpTable` checks
  the product, maximum and minimum pullbacks against torch autograd's gradients of
  `scatter_reduce`, where a three-way tie at a maximum with upstream `1` sends `1/3` to each
  participant. -/
  | scatter {s t : Shape} (reduce : Tensor.ScatterOp) (dims : List (Fin s.rank))
      (h : dims.Nodup) (e : Op.Element := .scalar) :
      Op [e.port .value s, .index (dims.map s.extent) t, e.port .value (t ++ s.eraseAxes dims)]
        [e.port .value s]
  /-- One for the entries of each fiber along `dim` that the pairwise comparison of
  `MoE.topkMask` ranks among the first `k`, zero for the others: on a fiber without NaN the `k`
  largest, ties to the lower index. The input is detached, a recorded parent that receives no
  contribution, and the mask has no gradient. -/
  | topkMask {s : Shape} (dim : Fin s.rank) (k : Nat) : Op [.detached s] [.value s]
  /-- A keep mask of `s` drawn from `key`: one with the frozen scalar keep probability and zero
  otherwise (`Random.bernoulli`). The mask has no gradient. -/
  | bernoulli {s : Shape} (key : UInt64) : Op [.frozen []] [.value s]
  /-- The real Fourier transform of the input along `dim` at length `n` (`Tensor.rfft`,
  unnormalized), the axis first trimmed at its end or padded there with zeros to `n`: the
  `n / 2 + 1` stored frequencies along `dim` and their (real, imaginary) parts on an appended last
  axis. The pullback applies the transposed matrix and fits back (`Tensor.rfftBackward`). -/
  | rfft {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n) :
      Op [.value s] [.value (s.set dim (n / 2 + 1) ++ [2])]
  /-- The normalized inverse real Fourier transform of the packed spectrum `s ++ [2]` along `dim`
  with output length `n` (`Tensor.irfft`), the bins first trimmed at the end or padded there with
  zeros to `n / 2 + 1`. The pullback applies the transposed matrix and fits back
  (`Tensor.irfftBackward`). -/
  | irfft {s : Shape} (dim : Fin s.rank) (n : Nat) (hn : 0 < n) :
      Op [.value (s ++ [2])] [.value (s.set dim n)]
  /-- The diagonal selective scan along `dim` (`Tensor.selectiveScan`): every state
  `h t = a t * h (t - 1) + b t * x t` from the initial state, with the coefficients `a` and `b`
  each shared over the steps or one per step. The inputs are `a`, `b`, `x` and the initial state.
  The pullback is the adjoint recurrence (`Tensor.selectiveScanBackward`) and the tangent the
  tangent recurrence (`Tensor.selectiveScanJVP`). -/
  | selectiveScan {s : Shape} (dim : Fin s.rank) (sharedA sharedB : Bool) :
      Op [.value (Tensor.scanCoefficientShape s dim sharedA),
        .value (Tensor.scanCoefficientShape s dim sharedB), .value s, .value (s.eraseIdx dim)]
        [.value s]
  /-- A checked scalar program named `name`, one evaluation per output entry. -/
  | custom (name : String) (inputs : List Shape) (output : Shape) :
      Op (inputs.map .value) [.value output]

namespace Op

/-- Specializes the operator `o`, stated at the model's scalar, to the element type `e`. At the
scalar it returns `o` itself (`Op.atElement_scalar`), and it returns `o` unchanged if `o` has no
value, frozen or detached port (the logical, word and index operators). Otherwise it is `o` at `e`
if `o` takes an element argument (`Op.Element`, or `Op.NumericElement` for the arithmetic operators
and comparisons, which have no Boolean form), and `none` for every other operator. -/
def atElement (e : Op.Element) (o : Σ ins outs, Op ins outs) :
    Option (Σ ins outs, Op ins outs) :=
  if e = .scalar then some o else
  match o with
  | ⟨_, _, .neg (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .neg (s := s) e⟩
  | ⟨_, _, .add (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .add (s := s) e⟩
  | ⟨_, _, .mul (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .mul (s := s) e⟩
  | ⟨_, _, .maximum (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .maximum (s := s) e⟩
  | ⟨_, _, .sub (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .sub (s := s) e⟩
  | ⟨_, _, .div (s := s) r .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .div (s := s) r e⟩
  | ⟨_, _, .minimum (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .minimum (s := s) e⟩
  | ⟨_, _, .remainder (s := s) .scalar⟩ =>
      e.numeric?.map fun e => ⟨_, _, .remainder (s := s) e⟩
  | ⟨_, _, .pow (s := s) .scalar exponent⟩ =>
      e.numeric?.map fun e => ⟨_, _, .pow (s := s) e exponent⟩
  | ⟨_, _, .eq (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .eq (s := s) e⟩
  | ⟨_, _, .ne (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .ne (s := s) e⟩
  | ⟨_, _, .lt (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .lt (s := s) e⟩
  | ⟨_, _, .le (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .le (s := s) e⟩
  | ⟨_, _, .gt (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .gt (s := s) e⟩
  | ⟨_, _, .ge (s := s) .scalar⟩ => e.numeric?.map fun e => ⟨_, _, .ge (s := s) e⟩
  | ⟨_, _, .gather dims batchDims h .scalar⟩ => some ⟨_, _, .gather dims batchDims h e⟩
  | ⟨_, _, .select (s := s) .scalar⟩ => some ⟨_, _, .select (s := s) e⟩
  | ⟨_, _, .reshape h .scalar⟩ => some ⟨_, _, .reshape h e⟩
  | ⟨_, _, .permute perm out h .scalar⟩ => some ⟨_, _, .permute perm out h e⟩
  | ⟨_, _, .broadcast dims h .scalar⟩ => some ⟨_, _, .broadcast dims h e⟩
  | ⟨_, _, .flip dims .scalar⟩ => some ⟨_, _, .flip dims e⟩
  | ⟨_, _, .slice dims starts stops steps h .scalar⟩ =>
      some ⟨_, _, .slice dims starts stops steps h e⟩
  | ⟨_, _, .pad low high interior .scalar⟩ => some ⟨_, _, .pad low high interior e⟩
  | ⟨_, _, .cat dim sizes .scalar⟩ => some ⟨_, _, .cat dim sizes e⟩
  | ⟨_, _, .scatter (t := t) rule dims h .scalar⟩ => some ⟨_, _, .scatter (t := t) rule dims h e⟩
  | ⟨_, _, .sort (s := s) dim descending .scalar⟩ => some ⟨_, _, .sort (s := s) dim descending e⟩
  | o => if (o.1 ++ o.2.1).any (·.kind.isScalar) then none else some o

/-- The mask among the arguments at the ports `maskPorts masking s` of an interpreter whose data
is `Data`, when `masking` is `.masked`: the Boolean tensor of a rule's input values, a tape node or
host data on a tape, a reference while recording. -/
def maskArg? {Ref Frozen : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}
    {s : Shape} : (masking : Op.Masking) →
      List.TProd (Port.Slot Ref Frozen Ref Data) (maskPorts masking s) → Option (Data Bool s)
  | .masked, (mask, ()) => some mask
  | .unmasked, () => none

/-- The mask among the input values `xs` of a rule at the ports `maskPorts masking s`: `maskArg?` at
the values family, so that the mask has the type `Option (Tensor Bool s)` the attention maps take.
It is irreducible, so that an analysis that unfolds a rule, such as `#roundoff_coverage`, reads the
mask as one term at every `masking`, as it reads a mask attribute; `dsimp [Op.maskOf]` unfolds
it. -/
@[irreducible] def maskOf {β : Type} [Storage β] {s : Shape} (masking : Op.Masking)
    (xs : Port.Values β (maskPorts masking s)) : Option (Tensor Bool s) :=
  maskArg? (Ref := fun s => Tensor β s) (Frozen := fun s => Tensor β s)
    (Data := fun γ _ s => Tensor γ s) masking xs

/-- The tangents at the ports `maskPorts masking s`, which carry none. -/
def maskTangents {β : Type} [Storage β] {s : Shape} :
    (masking : Op.Masking) → Port.Tangents β (maskPorts masking s)
  | .masked => ((), ())
  | .unmasked => ()

/-- The arguments at the ports `maskPorts (Op.Masking.of mask) s` of an interpreter whose data is
`Data`: the mask when there is one, which `maskArg?` reads back. -/
def maskArgs {Ref Frozen : Shape → Type} {Data : (β : Type) → [Storage β] → Shape → Type}
    {s : Shape} : (mask : Option (Data Bool s)) →
      List.TProd (Port.Slot Ref Frozen Ref Data) (maskPorts (Op.Masking.of mask) s)
  | some mask => (mask, ())
  | none => ()

/-- The input values at the ports `maskPorts (Op.Masking.of mask) s` of a rule: `maskArgs` at the
values family, which `maskOf` reads back. -/
abbrev maskValues {β : Type} [Storage β] {s : Shape} (mask : Option (Tensor Bool s)) :
    Port.Values β (maskPorts (Op.Masking.of mask) s) :=
  maskArgs (Ref := fun s => Tensor β s) (Frozen := fun s => Tensor β s)
    (Data := fun γ _ s => Tensor γ s) mask

/-- `maskOf` reads back the mask that `maskValues` writes: every `Option (Tensor Bool s)` is the
mask of its own values, so `maskOf` is onto the masks. -/
theorem maskOf_maskValues {β : Type} [Storage β] {s : Shape} (mask : Option (Tensor Bool s)) :
    maskOf (β := β) (Op.Masking.of mask) (maskValues mask) = mask := by
  unfold maskOf
  cases mask <;> rfl

/-- At the scalar element, `atElement` returns every operator unchanged. -/
theorem atElement_scalar (o : Σ ins outs, Op ins outs) : atElement .scalar o = some o :=
  ite_eq_left rfl

/-- An operator at the scalar element whose ports become the ports `bins` and `bouts` under
`Port.atBool` (`scalarForm?`). -/
structure ScalarForm (bins bouts : List Port) where
  /-- The input ports at the scalar element. -/
  ins : List Port
  /-- The output ports at the scalar element. -/
  outs : List Port
  /-- The operator at the scalar element. -/
  op : Op ins outs
  /-- Its input ports at Booleans are `bins`. -/
  ins_eq : bins = ins.map Port.atBool
  /-- Its output ports at Booleans are `bouts`. -/
  outs_eq : bouts = outs.map Port.atBool

/-- The scalar form of a data movement at Boolean elements: the same operator, with the same
attributes, at the scalar element, whose value ports become the movement's Boolean ports under
`Port.atBool` (an index or Boolean port stays). Every operator that `atElement .bool` gives and that
has a rule at Booleans moves entries without arithmetic (`gather`, `select`, `reshape`, `permute`,
`broadcast`, `flip`, `slice`, `pad`, `cat`, a replacing `scatter` and `sort`), so its scalar form
moves the entries `1` and `0` of a Boolean buffer to the same places. `none` for every other
operator, a Boolean `scatter` by a reduction included, which has no rule. -/
def scalarForm? {ins outs : List Port} : Op ins outs → Option (ScalarForm ins outs)
  | .gather dims batchDims h .bool => some ⟨_, _, .gather dims batchDims h .scalar, rfl, rfl⟩
  | .select .bool => some ⟨_, _, .select .scalar, rfl, rfl⟩
  | .reshape h .bool => some ⟨_, _, .reshape h .scalar, rfl, rfl⟩
  | .permute perm out h .bool => some ⟨_, _, .permute perm out h .scalar, rfl, rfl⟩
  | .broadcast dims h .bool => some ⟨_, _, .broadcast dims h .scalar, rfl, rfl⟩
  | .flip dims .bool => some ⟨_, _, .flip dims .scalar, rfl, rfl⟩
  | .slice dims starts stops steps h .bool =>
      some ⟨_, _, .slice dims starts stops steps h .scalar, rfl, rfl⟩
  | .pad low high interior .bool => some ⟨_, _, .pad low high interior .scalar, rfl, rfl⟩
  | .cat dim sizes .bool => some ⟨_, _, .cat dim sizes .scalar, by rw [List.map_map]; rfl, rfl⟩
  | .scatter .replace dims h .bool => some ⟨_, _, .scatter .replace dims h .scalar, rfl, rfl⟩
  | .sort dim descending .bool => some ⟨_, _, .sort dim descending .scalar, rfl, rfl⟩
  | _ => none

end Op

/-- Checks that the order `order` of a reduction covers the `count` entries it reduces
(`Tensor.ReduceOrder.Covers`), with the test `Tensor.ReduceOrder.isCover` (`Op.checkOrder_eq_ok`).
Every order built from the left fold, the pairwise and halving orders, the blocked orders, `split`,
`stride` and `reverse` passes at every count, so only given trees (`ofTree`) are actually
checked. -/
def Op.checkOrder (label : String) : Tensor.ReduceOrder → Nat → Except String Unit
  | order, count =>
      if order.isCover count then .ok ()
      else throw s!"{label}: the order does not cover the {count} reduced entries"

theorem Op.checkOrder_eq_ok (label : String) (order : Tensor.ReduceOrder) (count : Nat) :
    Op.checkOrder label order count = .ok () ↔ order.Covers count := by
  rw [← Tensor.ReduceOrder.isCover_iff]
  by_cases h : order.isCover count = true
  · exact iff_of_true (by simp [Op.checkOrder, h]) h
  · exact iff_of_false (by simp [Op.checkOrder, h, throw, throwThe, MonadExceptOf.throw]) h
/-- Checks the attributes of an operator that its type does not enforce. It checks the window of a
pooling (and an axis without the unit window for the smooth max pool) and of the spatial axes of a
transposed convolution (`Op.checkWindow`), with positive groups dividing the input's feature extent
and a kernel with that input-feature extent. A convolution's geometry is valid by its type
(`Op.conv`). It also checks distinct axes for a reduction or a mean, a positive word width for
`encodeIndex` and `decodeIndex`, a rounding for an integer division and the replacement rule for a
Boolean scatter. The order of `reduce`, `mean`, `contract`, `matmul`, `scaledMatmul`, `pool`,
`cumsum`, `cumprod`, `cummax` and `cummin` must cover the entries each output entry folds
(`Op.checkOrder`): the reduced fiber, the contracted coordinates, the window, or the axis of a scan
or a running selection, whose prefixes are smaller counts (`Tensor.ReduceOrder.Covers.mono`). A
recorder runs it before reading any input, and decoding a wire record does not. -/
def Op.check : {ins outs : List Port} → Op ins outs → Except String Unit
  | _, _, .pool (s := s) op window _ order => do
      let label := match op with
        | .sum => "sum_pool"
        | .max => "max_pool"
        | .min => "min_pool"
        | .avg _ => "avg_pool"
      Op.checkWindow label window
      Op.checkOrder label order (Shape.size (s.poolWindow window))
  | _, _, .smoothMaxPool (s := s) window _ => do
      if (List.finRange s.rank).all window.isUnitAt then
        throw "autograd: smooth_max_pool requires an axis without the unit window"
      Op.checkWindow "smooth_max_pool" window
  | _, _, .convTranspose (s := s) (k := k) dims stride padLow padHigh _ dilation groups => do
      Op.checkWindow "conv_transpose" (dims.window stride padLow padHigh dilation)
      unless 0 < groups do throw "conv_transpose: groups must be positive"
      unless groups ∣ s.extent (dims.input ⟨1, by omega⟩) do
        throw "conv_transpose: groups must divide the input's features"
      unless k.extent (dims.kernel ⟨1, by omega⟩) = s.extent (dims.input ⟨1, by omega⟩) do
        throw "conv_transpose: the kernel's input features must equal the input's features"
  | _, _, .reduce (s := s) _ dims _ _ order => do
      unless dims.Nodup do throw "reduce requires distinct axes"
      Op.checkOrder "reduce" order (Shape.size (s.selectAxes dims))
  | _, _, .mean (s := s) dims _ order => do
      unless dims.Nodup do throw "mean requires distinct axes"
      Op.checkOrder "mean" order (Shape.size (s.selectAxes dims))
  | _, _, .cosineLoss dims _ =>
      unless dims.Nodup do throw "cosine_loss requires distinct axes"
  | _, _, .contract (s := s) dims _ _ order =>
      Op.checkOrder "contract" order (Shape.size ((dims.map Prod.fst).map s.extent))
  | _, _, .matmul (n := n) _ _ _ _ _ _ order => Op.checkOrder "matmul" order n
  | _, _, .scaledMatmul (n := n) _ _ _ _ _ _ order => Op.checkOrder "scaledMatmul" order n
  | _, _, .cumsum (s := s) dim order => Op.checkOrder "cumsum" order (s.extent dim)
  | _, _, .cumprod (s := s) dim order => Op.checkOrder "cumprod" order (s.extent dim)
  | _, _, .cummax (s := s) dim order => Op.checkOrder "cummax" order (s.extent dim)
  | _, _, .cummin (s := s) dim order => Op.checkOrder "cummin" order (s.extent dim)
  | _, _, .encodeIndex _ _ width | _, _, .decodeIndex _ _ width _ =>
      unless 0 < width do throw "an index adapter requires a positive width"
  | _, _, .div .none (.integer _ _) =>
      throw "div: true division of integers has no integer result; insert casts"
  | _, _, .scatter rule _ _ .bool =>
      unless rule = .replace do throw "scatter: Boolean tensors scatter only with replace"
  -- The other elements of `div` and `scatter` are named, so that the match has equation lemmas.
  | _, _, .div _ .scalar | _, _, .div _ (.integer _ _) | _, _, .scatter _ _ _ .scalar
  | _, _, .scatter _ _ _ (.integer _ _) => .ok ()
  | _, _, _ => .ok ()

/-- The sum over every axis passes the attribute check of `Op.reduce`. -/
theorem Op.check_reduce_sum_finRange (shape : Shape) :
    (Op.reduce (s := shape) .sum (List.finRange shape.rank) false
      (fun h => absurd h (by decide))).check = .ok () := by
  simp [Op.check, Op.checkOrder, List.nodup_finRange]

end TorchLean
